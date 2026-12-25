//! Regression checks for the M0/M1 review findings.
use crate::enrollment::{
    certificate_params,
    tests::{enrolled, setup},
};
use crate::*;
#[cfg(unix)]
use std::io::Write;
use std::time::Instant;

#[test]
fn authorization_is_read_only_under_database_contention() {
    let (_temp, path, authority, _) = setup();
    let connection = rusqlite::Connection::open(path.join("enrollment.sqlite")).unwrap();
    connection
        .execute_batch("BEGIN; SELECT * FROM clock;")
        .unwrap();
    let before = authority.access.lock().unwrap().database.total_changes();
    for _ in 0..1000 {
        authority
            .access
            .lock()
            .unwrap()
            .credential(&authority.identity.member)
            .unwrap();
    }
    assert_eq!(
        authority.access.lock().unwrap().database.total_changes(),
        before
    );
    // Force an actual busy checkpoint; existing credentials remain valid afterwards.
    let start = Instant::now();
    authority.access.checkpoint(true).unwrap();
    assert!(start.elapsed() < std::time::Duration::from_secs(1));
    authority
        .access
        .lock()
        .unwrap()
        .credential(&authority.identity.member)
        .unwrap();
    connection.execute_batch("ROLLBACK").unwrap();
}

#[test]
fn expired_coordinator_recovers_locally_but_expired_peer_tls_is_refused() {
    let (_temp, path, mut authority, files) = setup();
    let ca = std::fs::read(path.join("authority.json")).unwrap();
    let mut device = enrolled(&mut authority, &files, Role::Worker, "device");
    let age = |identity: &mut Identity, authority: &Authority| {
        let mut params = certificate_params(&identity.member).unwrap();
        params.not_before = time::OffsetDateTime::now_utc() - time::Duration::seconds(30);
        params.not_after = time::OffsetDateTime::now_utc() - time::Duration::seconds(1);
        identity.member.certificate = params
            .signed_by(&identity.key, &authority.issuer)
            .unwrap()
            .der()
            .to_vec();
    };
    age(&mut device, &authority);
    assert!(
        crate::transport::verify_issued(
            &device.member,
            &authority.trust().unwrap().ca,
            &device.key
        )
        .is_err()
    );
    let mut coordinator = Identity::load(&authority.directory, "coordinator.json").unwrap();
    age(&mut coordinator, &authority);
    coordinator
        .replace_file(&authority.directory, "coordinator.json")
        .unwrap();
    authority
        .access
        .lock()
        .unwrap()
        .database
        .execute(
            "UPDATE members SET record=?2 WHERE node=?1",
            (
                coordinator.node().to_string(),
                serde_json::to_vec(&coordinator.member).unwrap(),
            ),
        )
        .unwrap();
    let pin = coordinator.request_fingerprint();
    drop(authority);
    let recovered = Authority::open(&path).unwrap();
    assert_eq!(recovered.identity().request_fingerprint(), pin);
    assert!(
        recovered
            .identity()
            .certificate_seconds_remaining()
            .unwrap()
            > 6 * 86400
    );
    assert_eq!(std::fs::read(path.join("authority.json")).unwrap(), ca);
}

/// The rows and a certificate's dates are kept decoded between checks (#200), and what they decide is
/// decided at each: a kept certificate is refused once its time is over, though no row changed, and
/// what another connection commits holds from the next check on.
#[test]
fn a_kept_certificate_ends_at_its_time_and_a_revocation_holds_at_once() {
    let (_temp, path, mut authority, files) = setup();
    let mut worker = enrolled(&mut authority, &files, Role::Worker, "worker").member;
    let other = rusqlite::Connection::open(path.join("enrollment.sqlite")).unwrap();
    let store = |member: &crate::enrollment::Member| {
        let sql = "UPDATE members SET record=?2 WHERE node=?1";
        let record = serde_json::to_vec(member).unwrap();
        let changed = other.execute(sql, (member.node.to_string(), record));
        assert_eq!(changed.unwrap(), 1);
    };
    let mut params = certificate_params(&worker).unwrap();
    params.not_after = time::OffsetDateTime::now_utc() + time::Duration::seconds(3);
    let key = rcgen::KeyPair::generate().unwrap();
    worker.certificate = (params.signed_by(&key, &authority.issuer).unwrap().der()).to_vec();
    store(&worker);
    let kept = || {
        let state = authority.access.lock().unwrap();
        (state.credential(&worker), state.kept_dates())
    };
    assert_eq!(kept(), (Ok(()), 1));
    let started = Instant::now();
    while kept().0.is_ok() {
        assert!(started.elapsed() < std::time::Duration::from_secs(6));
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert_eq!(kept(), (Err(Error::Expired), 1));
    assert!(started.elapsed() > std::time::Duration::from_secs(1));

    let me = authority.identity.member.clone();
    let check = || authority.access.lock().unwrap().credential(&me);
    assert_eq!((check(), check()), (Ok(()), Ok(())));
    let revoke = "INSERT INTO revoked VALUES (?1)";
    other.execute(revoke, [me.node.to_string()]).unwrap();
    assert_eq!(check(), Err(Error::Denied));
}

#[test]
fn drain_refuses_library_enrollment_and_invites() {
    let (_temp, _, mut authority, files) = setup();
    authority.drain().unwrap();
    assert_eq!(
        authority.invite(
            &files,
            "refused",
            "127.0.0.1:9741".parse().unwrap(),
            Role::Worker
        ),
        Err(Error::Denied)
    );
}

#[cfg(unix)]
#[test]
fn cleanup_uses_original_directory_after_profile_rename() {
    let temp = crate::private_tempdir().unwrap();
    let original = temp.path().join("profile");
    let moved = temp.path().join("moved");
    let lock = StateLock::acquire(&original).unwrap();
    lock.directory()
        .create("admin.cap")
        .unwrap()
        .write_all(b"first")
        .unwrap();
    std::fs::rename(&original, &moved).unwrap();
    let replacement = PrivateDir::ensure(&original).unwrap();
    replacement
        .create("admin.cap")
        .unwrap()
        .write_all(b"second")
        .unwrap();
    lock.cleanup_admin().unwrap();
    assert!(!moved.join("admin.cap").exists());
    assert_eq!(
        std::fs::read(original.join("admin.cap")).unwrap(),
        b"second"
    );
}

#[test]
fn private_state_tampering_and_invitation_caps_are_refused() {
    let (_temp, path, mut authority, files) = setup();
    authority
        .invite(
            &files,
            "first",
            "127.0.0.1:9741".parse().unwrap(),
            Role::Worker,
        )
        .unwrap();
    {
        // Seed occupied slots in one transaction; repeated durable file creation
        // adds no coverage to this capacity boundary (and is costly on Windows).
        let state = authority.access.lock().unwrap();
        let template: String = state
            .database
            .query_row("SELECT hash FROM invitations", [], |r| r.get(0))
            .unwrap();
        let transaction = state.database.unchecked_transaction().unwrap();
        for n in 0..126 {
            transaction
                .execute(
                    "INSERT INTO invitations SELECT ?1,expires,role FROM invitations WHERE hash=?2",
                    (format!("{n:064x}"), &template),
                )
                .unwrap();
        }
        transaction.commit().unwrap();
    }
    authority
        .invite(
            &files,
            "last",
            "127.0.0.1:9741".parse().unwrap(),
            Role::Worker,
        )
        .unwrap();
    assert_eq!(
        authority.invite(
            &files,
            "overflow",
            "127.0.0.1:9741".parse().unwrap(),
            Role::Worker
        ),
        Err(Error::Capacity)
    );
    authority
        .access
        .lock()
        .unwrap()
        .database
        .execute(
            "INSERT INTO settings VALUES ('coordinator','../outside')",
            [],
        )
        .unwrap();
    drop(authority);
    assert!(Authority::open(&path).is_err());
}

/// Where a kernel names an ordinary user's new files through /proc alone and /proc is not there,
/// it is said as that; every other failure to save says nothing of its cause.
#[test]
fn a_missing_proc_is_told_apart_from_other_failures_to_save() {
    let commit = |capability| private_fs::Error::AtomicCommit {
        may_have_published: false,
        source: Box::new(private_fs::Error::UnsupportedFilesystem { capability }),
    };
    assert_eq!(
        Error::from(commit(private_fs::LINK_THROUGH_PROC)),
        Error::ProcMissing
    );
    assert_eq!(Error::from(commit("persistent ACLs")), Error::Storage);
    let missing = std::io::Error::from(std::io::ErrorKind::NotFound);
    assert_eq!(
        Error::from(private_fs::Error::AtomicCommit {
            may_have_published: false,
            source: Box::new(private_fs::Error::Io(missing)),
        }),
        Error::Storage
    );
}
