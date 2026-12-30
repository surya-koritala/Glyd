use std::{
    fs,
    io::{Read, Seek},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output},
    thread,
    time::{Duration, Instant},
};
const BIN: &str = env!("CARGO_BIN_EXE_starlings");
#[cfg(feature = "test-backend")]
thread_local! {
    static CLI_START_ALLOWED: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}
#[cfg(windows)]
static CLI_PROCESS: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn directed_probe_is_background_authenticated_and_expires_on_drain_and_revoke() {
    directed_probe(false);
}
/// A TLS client for the enrolment port that checks nothing (the tests' silent enrolments: they
/// complete the handshake, then send nothing).
#[cfg(target_os = "linux")]
#[derive(Debug)]
struct AnyServer(std::sync::Arc<rustls::crypto::CryptoProvider>);
#[cfg(target_os = "linux")]
impl rustls::client::danger::ServerCertVerifier for AnyServer {
    fn verify_server_cert(
        &self,
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &[rustls::pki_types::CertificateDer<'_>],
        _: &rustls::pki_types::ServerName<'_>,
        _: &[u8],
        _: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &rustls::pki_types::CertificateDer<'_>,
        _: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.3 only".into()))
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }
    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// #1192, the re-check: eight addresses keep opening enrolments that complete their TLS handshake
/// and then send nothing, and keep them open, while an approved machine joins: the join completes.
/// (An enrolment has one second for its handshake and request together, and where every place is
/// taken a new one closes the oldest in its way.) Linux only: 127.0.0.2 to .9 are the addresses.
#[cfg(target_os = "linux")]
#[test]
fn silent_enrolments_from_eight_addresses_do_not_stop_an_approved_join() {
    silent_enrolments_while_machines_join(8, 1, None, Duration::from_millis(100));
}

/// #1192, the second re-check: a flood from twelve addresses (more than the budget's sixteen places
/// hold at two each, so newcomers keep asking for a place to be closed) while approved machines
/// join one after another over a link of 100 ms each way, so that each honest enrolment is in
/// flight for about 400 ms: none of them is closed, and each join completes.
#[cfg(all(target_os = "linux", feature = "test-backend"))]
#[test]
fn a_flood_of_enrolments_does_not_close_an_honest_join() {
    silent_enrolments_while_machines_join(
        12,
        3,
        Some(Duration::from_millis(100)),
        Duration::from_millis(100),
    );
}

/// #1192, the last re-check: eighteen addresses each holding about one place (a silent enrolment
/// a second, each cut after 1 s), so no client holds two beyond a newcomer's: approved machines
/// joining over a link of 25 ms each way (about 0.1 s to their request) still complete (the oldest
/// unauthenticated place of another client is closed for them).
#[cfg(all(target_os = "linux", feature = "test-backend"))]
#[test]
fn a_crowd_holding_one_place_each_does_not_starve_a_join() {
    silent_enrolments_while_machines_join(
        18,
        3,
        Some(Duration::from_millis(25)),
        Duration::from_millis(1000),
    );
}

/// `addresses` loopback addresses (127.0.0.2 on) keep opening enrolments that complete their TLS
/// handshake and then send nothing, while `joins` approved machines join one after another (through
/// a relay that holds each byte for `link`, where given).
#[cfg(target_os = "linux")]
fn silent_enrolments_while_machines_join(
    addresses: u8,
    joins: usize,
    link: Option<Duration>,
    every: Duration,
) {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let temp = crate::private_tempdir().unwrap();
    fs::set_permissions(
        temp.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .unwrap();
    let root = temp.path().canonicalize().unwrap();
    let co = root.join("coordinator");
    ok(&co, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let authority = Daemon::start(&co);
    let invite = co.join("worker.json");
    invitation_once(&authority.state, "worker", &invite);
    let invitation: serde_json::Value =
        serde_json::from_slice(&fs::read(&invite).unwrap()).unwrap();
    let endpoint: std::net::SocketAddr = invitation["endpoint"].as_str().unwrap().parse().unwrap();
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let mut config = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_protocol_versions(&[&rustls::version::TLS13])
        .unwrap()
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(AnyServer(provider)))
        .with_no_client_auth();
    config.alpn_protocols = vec![b"starlings-enroll/1".to_vec()];
    let config = Arc::new(config);
    let stop = Arc::new(AtomicBool::new(false));
    let completed = Arc::new(AtomicUsize::new(0));
    let silent: Vec<_> = (2..2 + addresses)
        .map(|n| {
            let (stop, completed, config) = (stop.clone(), completed.clone(), config.clone());
            thread::spawn(move || {
                let mut held = Vec::new();
                while !stop.load(Ordering::Relaxed) && held.len() < 80 {
                    let socket =
                        socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)
                            .unwrap();
                    socket
                        .bind(&std::net::SocketAddr::from(([127, 0, 0, n], 0)).into())
                        .unwrap();
                    if socket
                        .connect_timeout(&endpoint.into(), Duration::from_millis(500))
                        .is_ok()
                    {
                        let mut stream: TcpStream = socket.into();
                        stream
                            .set_read_timeout(Some(Duration::from_millis(900)))
                            .unwrap();
                        let name =
                            rustls::pki_types::ServerName::try_from("enroll.invalid").unwrap();
                        let mut tls = rustls::ClientConnection::new(config.clone(), name).unwrap();
                        while tls.is_handshaking() {
                            if tls.complete_io(&mut stream).is_err() {
                                break;
                            }
                        }
                        if !tls.is_handshaking() {
                            completed.fetch_add(1, Ordering::Relaxed);
                        }
                        held.push((stream, tls));
                    }
                    thread::sleep(every);
                }
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(50));
                }
                drop(held);
            })
        })
        .collect();
    thread::sleep(Duration::from_millis(2500));
    let mut refused = Vec::new();
    for j in 0..joins {
        let invite = if j == 0 {
            invite.clone()
        } else {
            let file = co.join(format!("worker-{j}.json"));
            invitation_once(&authority.state, "worker", &file);
            file
        };
        let device = root.join(format!("worker-{j}"));
        let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
        authority.admin(&[
            "cluster",
            "approve",
            &value(&prepared, "node="),
            &value(&prepared, "fingerprint="),
        ]);
        thread::sleep(Duration::from_millis(220));
        #[cfg(feature = "test-backend")]
        let via = link.map(|one_way| delay_proxy(endpoint, one_way).to_string());
        #[cfg(not(feature = "test-backend"))]
        let via: Option<String> = link.map(|_| unreachable!("a link needs the test backend"));
        let mut words = vec!["cluster", "join", invite.to_str().unwrap()];
        if let Some(via) = &via {
            words.extend(["--via", via.as_str()]);
        }
        let joined = command(&device, &words);
        if !joined.status.success() {
            refused.push(String::from_utf8_lossy(&joined.stderr).into_owned());
        }
    }
    stop.store(true, Ordering::Relaxed);
    for s in silent {
        s.join().unwrap();
    }
    assert!(
        completed.load(Ordering::Relaxed) >= 16.min(usize::from(addresses) * 2),
        "the silent enrolments did not complete their handshakes ({})",
        completed.load(Ordering::Relaxed)
    );
    assert!(
        refused.is_empty(),
        "approved joins refused while enrolments sat silent: {refused:?}"
    );
}

/// #1192: connections that send part of a TLS hello and stop, from several addresses, kept up while an approved machine joins: the join
/// completes (enrolment handshakes have a budget of their own with a share for each address, and one that stalls is cut after a second).
/// Linux only: the loopback addresses 127.0.0.2 and up are the several addresses.
#[cfg(target_os = "linux")]
#[test]
fn stalled_enrolment_handshakes_from_several_addresses_do_not_stop_an_approved_join() {
    use std::io::Write;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let temp = crate::private_tempdir().unwrap();
    // (private whatever the umask: a state directory's parent may not be group-writable)
    fs::set_permissions(
        temp.path(),
        std::os::unix::fs::PermissionsExt::from_mode(0o700),
    )
    .unwrap();
    let root = temp.path().canonicalize().unwrap();
    let co = root.join("coordinator");
    ok(&co, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let authority = Daemon::start(&co);
    let invite = co.join("worker.json");
    invitation_once(&authority.state, "worker", &invite);
    let invitation: serde_json::Value =
        serde_json::from_slice(&fs::read(&invite).unwrap()).unwrap();
    let endpoint: std::net::SocketAddr = invitation["endpoint"].as_str().unwrap().parse().unwrap();
    // six addresses, each opening connections that send a TLS record header and part of a hello, then nothing
    let stop = Arc::new(AtomicBool::new(false));
    let opened = Arc::new(AtomicUsize::new(0));
    let stallers: Vec<_> = (2..8u8)
        .map(|n| {
            let (stop, opened) = (stop.clone(), opened.clone());
            thread::spawn(move || {
                // (every connection is kept until the join is done: four a second from each address)
                let mut held = Vec::new();
                while !stop.load(Ordering::Relaxed) && held.len() < 60 {
                    let socket =
                        socket2::Socket::new(socket2::Domain::IPV4, socket2::Type::STREAM, None)
                            .unwrap();
                    socket
                        .bind(&std::net::SocketAddr::from(([127, 0, 0, n], 0)).into())
                        .unwrap();
                    if socket
                        .connect_timeout(&endpoint.into(), Duration::from_millis(500))
                        .is_ok()
                    {
                        let mut stream: TcpStream = socket.into();
                        if stream.write_all(&[22, 3, 1, 0, 200, 1, 0, 0]).is_ok() {
                            opened.fetch_add(1, Ordering::Relaxed);
                            held.push(stream);
                        }
                    }
                    thread::sleep(Duration::from_millis(250));
                }
                while !stop.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(50));
                }
                drop(held);
            })
        })
        .collect();
    thread::sleep(Duration::from_millis(1500));
    let device = root.join("worker");
    let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
    authority.admin(&[
        "cluster",
        "approve",
        &value(&prepared, "node="),
        &value(&prepared, "fingerprint="),
    ]);
    thread::sleep(Duration::from_millis(220));
    let joined = command(&device, &["cluster", "join", invite.to_str().unwrap()]);
    stop.store(true, Ordering::Relaxed);
    for s in stallers {
        s.join().unwrap();
    }
    assert!(
        opened.load(Ordering::Relaxed) >= 24,
        "the stalled connections were not made"
    );
    assert!(
        joined.status.success(),
        "an approved join was refused while handshakes stalled: {}",
        String::from_utf8_lossy(&joined.stderr)
    );
    // a stalled enrolment handshake is cut after about a second: its place is free again while its socket is still open
    let mut stalled = TcpStream::connect(endpoint).unwrap();
    stalled.write_all(&[22, 3, 1, 0, 200, 1, 0, 0]).unwrap();
    let enrolments = || {
        value(&authority.admin(&["cluster", "status"]), "enrolments=")
            .parse::<usize>()
            .unwrap()
    };
    let start = Instant::now();
    while enrolments() == 0 {
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "the stalled connection was not admitted"
        );
        thread::sleep(Duration::from_millis(150));
    }
    let admitted = Instant::now();
    while enrolments() != 0 {
        assert!(
            admitted.elapsed() < Duration::from_secs(3),
            "a stalled enrolment handshake kept its place"
        );
        thread::sleep(Duration::from_millis(150));
    }
    drop(stalled);
}

#[test]
fn token_link_profile_exports_one_private_snapshot_without_placement_or_native_authority() {
    directed_probe(true);
}
fn directed_probe(token_profile: bool) {
    use starlings_protocol::content_hash;
    use starlings_security::PrivateDir;
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let co = root.join("coordinator");
    ok(&co, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let mut authority = Daemon::start(&co);
    let invite = co.join("probe-worker.json");
    invitation_once(&authority.state, "worker", &invite);
    let device = root.join("worker");
    let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
    let node = value(&prepared, "node=");
    authority.admin(&[
        "cluster",
        "approve",
        &node,
        &value(&prepared, "fingerprint="),
    ]);
    thread::sleep(Duration::from_millis(220));
    ok(&device, &["cluster", "join", invite.to_str().unwrap()]);
    let mut worker = Daemon::start(&device);
    wait_status(&worker, "registry=online");
    let mut limits = serde_json::json!({"version":1,"payload_bytes":16384,"ping_samples":3,"inter_ping_gap_ms":0,"minimum_interval_ms":30000});
    if token_profile {
        limits["ping_samples"] = 5.into();
        limits["inter_ping_gap_ms"] = 20.into();
        limits["token_profile"] =
            serde_json::json!({"gap_basis":"start_to_start","keepalive_ms":null});
    }
    let server = serde_json::json!({"version":1,"listen":"127.0.0.1:0","limits":limits});
    let files = PrivateDir::open(&co).unwrap();
    files
        .write_atomic_durable("probe-server.json", &serde_json::to_vec(&server).unwrap())
        .unwrap();
    assert_eq!(
        ok(
            &co,
            &[
                "cluster",
                "probe-digest",
                co.join("probe-server.json").to_str().unwrap()
            ]
        )
        .trim(),
        content_hash(&server).unwrap().as_str()
    );
    assert!(
        !command(
            &co,
            &[
                "cluster",
                "probe-listen",
                co.join("probe-server.json").to_str().unwrap(),
                "--approve",
                &"0".repeat(64)
            ]
        )
        .status
        .success()
    );
    let response = authority.admin(&[
        "cluster",
        "probe-listen",
        co.join("probe-server.json").to_str().unwrap(),
        "--approve",
        content_hash(&server).unwrap().as_str(),
    ]);
    let endpoint = response.strip_prefix("PROBE_LISTENING: ").unwrap().trim();
    let route = serde_json::json!({"version":1,"destination":endpoint,"source":"127.0.0.1:0","limits":limits});
    let device_files = PrivateDir::open(&device).unwrap();
    device_files
        .write_atomic_durable("probe-route.json", &serde_json::to_vec(&route).unwrap())
        .unwrap();
    let before = Instant::now();
    assert!(
        worker
            .admin(&[
                "cluster",
                "probe",
                device.join("probe-route.json").to_str().unwrap(),
                "--approve",
                content_hash(&route).unwrap().as_str()
            ])
            .contains("PROBE_STARTED")
    );
    assert!(
        before.elapsed() < Duration::from_secs(3),
        "probe I/O cannot occupy admin response"
    );
    let until = Instant::now() + Duration::from_secs(8);
    let measurement = loop {
        let text = worker.admin(&["cluster", "links", &node]);
        let view: serde_json::Value =
            serde_json::from_str(text.strip_prefix("LINKS: ").unwrap().trim()).unwrap();
        if view["state"]
            == if token_profile {
                "profile_complete"
            } else {
                "measured"
            }
        {
            break view;
        }
        assert!(view["state"] != "failed", "probe failed: {view}");
        assert!(Instant::now() < until, "no measured probe: {view}");
    };
    if token_profile {
        assert!(measurement["measurement"].is_null());
        assert!(measurement["placement_inputs"].is_null());
        let attempt = &measurement["profile_attempt"];
        assert_eq!(attempt["report"]["token_profile"]["completed_samples"], 5);
        assert_eq!(attempt["admission"], false);
        let output = device.join("profile.jsonl");
        assert!(
            ok(
                &device,
                &["cluster", "links-record", &node, output.to_str().unwrap()]
            )
            .contains("PROFILE_SNAPSHOT_SAVED")
        );
        let bytes = fs::read(&output).unwrap();
        assert_eq!(bytes.iter().filter(|b| **b == b'\n').count(), 1);
        let record: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(record["qualification"], "not_assessed");
        assert_eq!(
            record["snapshot"]["profile_attempt"]["report"]["id"],
            attempt["report"]["id"]
        );
        assert_eq!(
            record["snapshot"]["profile_attempt"]["report"]["token_profile"]["native_qualified"],
            false
        );
        assert!(
            !command(
                &device,
                &["cluster", "links-record", &node, output.to_str().unwrap()]
            )
            .status
            .success()
        );
        assert_eq!(fs::read(&output).unwrap(), bytes);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&output).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
    } else {
        assert_eq!(
            measurement["measurement"]["report"]["transfers"][0]["source_node"],
            node
        );
        assert_eq!(
            measurement["measurement"]["report"]["application_payload_bytes"],
            "32768"
        );
        let id = measurement["measurement"]["report"]["id"].clone();
        let inputs = measurement["placement_inputs"].as_array().unwrap();
        assert_eq!(inputs.len(), 2);
        for (index, input) in inputs.iter().enumerate() {
            let transfer = &measurement["measurement"]["report"]["transfers"][index];
            assert_eq!(input["sample_id"], id);
            assert_eq!(input["source"], transfer["source_node"]);
            assert_eq!(input["destination"], transfer["destination_node"]);
            assert_eq!(
                input["acknowledged_bytes_per_second"],
                transfer["acknowledged_bytes_per_second"]
            );
            assert_eq!(
                input["authority_epoch"],
                measurement["measurement"]["report"]["epoch"]["number"]
            );
            assert_eq!(
                input["authority_incarnation"],
                measurement["measurement"]["report"]["epoch"]["incarnation"]
            );
            assert_eq!(input["fixture"], false);
        }
        let age = measurement["measurement"]["age_ms"].as_u64().unwrap();
        let again = worker.admin(&["cluster", "links", &node]);
        let again: serde_json::Value =
            serde_json::from_str(again.strip_prefix("LINKS: ").unwrap().trim()).unwrap();
        assert_eq!(again["measurement"]["report"]["id"], id);
        assert!(again["measurement"]["age_ms"].as_u64().unwrap() > age);
        assert_eq!(
            again["placement_inputs"][0]["age_ms"],
            again["measurement"]["age_ms"]
        );
        assert!(
            authority
                .admin(&["cluster", "links", &node])
                .contains("measured")
        );
    }
    assert!(
        worker
            .admin(&["cluster", "status"])
            .contains("registry=online")
    );
    drain_once(&worker);
    let drained = worker.admin(&["cluster", "links", &node]);
    let drained: serde_json::Value =
        serde_json::from_str(drained.strip_prefix("LINKS: ").unwrap().trim()).unwrap();
    assert!(drained["placement_inputs"].is_null());
    if token_profile {
        assert_eq!(
            drained["profile_attempt"]["report"]["id"],
            measurement["profile_attempt"]["report"]["id"]
        );
        let output = device.join("drained-profile.jsonl");
        ok(
            &device,
            &["cluster", "links-record", &node, output.to_str().unwrap()],
        );
        let record: serde_json::Value = serde_json::from_slice(&fs::read(output).unwrap()).unwrap();
        assert_eq!(record["snapshot"]["state"], "unavailable");
        assert_eq!(record["snapshot"]["profile_attempt"]["admission"], false);
    }
    assert!(
        worker
            .admin(&["cluster", "links", &node])
            .contains("unavailable")
    );
    authority.admin(&["cluster", "revoke", &node]);
    assert!(
        authority
            .admin(&["cluster", "links", &node])
            .contains("unavailable")
    );
    mutation_once(&worker.state, &["cluster", "stop"]);
    worker.wait();
    mutation_once(&authority.state, &["cluster", "stop"]);
    authority.wait();
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_production_route_counts_relays_reuses_slot_and_revokes_client_tokens() {
    // Windows' hosted filesystem/IPC cannot sustain all scenarios concurrently.
    // Keep its serialized production matrix without relaxing deadlines.
    #[cfg(windows)]
    for mode in [
        "normal",
        "crash",
        "partial",
        "disconnect",
        "backpressure",
        "busy-idle",
        "pressure",
        "two",
        "registry-loss",
    ] {
        let started = Instant::now();
        println!("PRODUCTION_MODE_START mode={mode}");
        production_route(mode);
        println!(
            "PRODUCTION_MODE_DONE mode={mode} elapsed_ms={}",
            started.elapsed().as_millis()
        );
    }
    #[cfg(not(windows))]
    production_route("normal");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_two_workers_run_concurrently_through_the_coordinator() {
    production_route("two");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_crashed_backend_retains_ownership_without_restart() {
    production_route("crash");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_revoked_stream_retains_unqualified_ownership() {
    production_route("partial");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_disconnected_stream_cancels_without_replay_or_releasing_ownership() {
    production_route("disconnect");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_slow_reader_cancels_without_replay_or_releasing_ownership() {
    production_route("backpressure");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_busy_slot_cannot_claim_request_drain() {
    production_route("busy-idle");
}

#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_registry_loss_survives_cleanup_and_reconnect_without_restart() {
    production_route("registry-loss");
}

#[cfg(all(feature = "test-backend", unix))]
#[test]
fn catalog_service_qualified_recovery_fences_old_work_and_allows_fresh_restart() {
    production_route("qualified");
}
#[cfg(all(feature = "test-backend", not(windows)))]
#[test]
fn catalog_service_pressure_withdraws_output_and_retains_unqualified_ownership() {
    production_route("pressure");
}

#[cfg(feature = "test-backend")]
fn start_execution(
    device: &Path,
    route: &starlings_cli::routes::WorkerRoute,
) -> (Daemon, std::net::SocketAddr) {
    let files = starlings_security::PrivateDir::open(device).unwrap();
    let digest = starlings_protocol::content_hash(route).unwrap();
    files
        .write_atomic_durable("execution.json", &serde_json::to_vec(route).unwrap())
        .unwrap();
    let mut process = Command::new(BIN);
    process
        .args(["daemon", "--execute"])
        .arg(device.join("execution.json"))
        .args(["--approve", digest.as_str()]);
    let worker = Daemon::launch_with_arguments(device, process);
    let deadline = Instant::now() + Duration::from_secs(12);
    let mut observed_text = worker.admin(&["cluster", "service"]);
    let endpoint = loop {
        let text = &observed_text;
        let report: serde_json::Value =
            serde_json::from_str(text.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
        if report["state"] == "ready" {
            assert_eq!(report["fixture"], true);
            assert_eq!(report["inference_qualified"], false);
            assert_eq!(report["startup_phase"], "complete");
            assert!(report["startup_error"].is_null());
            break report["endpoint"].as_str().unwrap().parse().unwrap();
        }
        assert!(
            report["state"] != "failed_pins_retained" && report["state"] != "failed_cleanup_proven",
            "service startup failed: {report}"
        );
        assert!(
            Instant::now() < deadline,
            "{}: service not ready: {report}; registry: {}; topology: {}",
            route.service.environment["COMPUTE_FIXTURE_MODE"],
            worker.admin(&["cluster", "status"]),
            worker.admin(&["cluster", "topology"])
        );
        observed_text = worker.observe(&["cluster", "service"]);
    };
    (worker, endpoint)
}

#[cfg(feature = "test-backend")]
fn production_route(mode: &str) {
    use starlings_adapters::service::{ServiceConfig, executable_digest};
    use starlings_cli::routes::{CoordinatorRoute, Qualification, WorkerRoute};
    use starlings_core::routing::WarmReplica;
    use starlings_protocol::*;
    use starlings_security::{
        Action, ClientToken, PrivateDir, Scope,
        catalog::{Catalog, seal},
    };
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    let mut authority = Daemon::start(&coordinator);
    let mut nodes = Vec::new();
    let mut members = vec![("worker", "worker"), ("client", "client")];
    if mode == "two" {
        members.push(("worker", "worker2"));
    }
    for (role, name) in members {
        let state = root.join(name);
        let invite = coordinator.join(format!("{name}.json"));
        invitation_once(&authority.state, role, &invite);
        let prepared = ok(&state, &["cluster", "prepare", invite.to_str().unwrap()]);
        let node = value(&prepared, "node=");
        authority.admin(&[
            "cluster",
            "approve",
            &node,
            &value(&prepared, "fingerprint="),
        ]);
        thread::sleep(Duration::from_millis(220));
        ok(&state, &["cluster", "join", invite.to_str().unwrap()]);
        nodes.push(node);
    }
    let device = root.join("worker");
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(coordinator.join("config.json")).unwrap()).unwrap();
    let cluster: ClusterId = saved["cluster"].as_str().unwrap().parse().unwrap();
    let source = PrivateDir::ensure(device.join("source")).unwrap();
    let mut draft: ModelManifest = decode(
        include_bytes!("../../../examples/model-manifest.json"),
        FixtureMode::Simulation,
    )
    .unwrap();
    draft.fixture = false;
    draft.source.revision = "a".repeat(40);
    for asset in &mut draft.assets {
        source
            .write_atomic_durable(&asset.path, asset.path.as_bytes())
            .unwrap();
        asset.size_bytes.0 = asset.path.len() as u64;
    }
    let manifest = seal(&serde_json::to_vec(&draft).unwrap(), &source).unwrap();
    drop(source);
    let cache = device.join("cache/models");
    let mut catalog = Catalog::open(&cache).unwrap();
    catalog
        .register(&encode(&manifest, FixtureMode::Reject).unwrap())
        .unwrap();
    catalog.approve(&manifest.manifest_digest, false).unwrap();
    catalog
        .import_directory(&manifest.manifest_digest, &device.join("source"))
        .unwrap();
    let weight = catalog
        .asset_path(&manifest.manifest_digest, "weights.safetensors")
        .unwrap();
    drop(catalog);
    let executable = PathBuf::from(BIN).canonicalize().unwrap();
    let mut service = ServiceConfig {
        executable_sha256: executable_digest(&executable).unwrap(),
        executable,
        arguments: vec!["fixture-service".into(), weight.to_str().unwrap().into()],
        directory: root.clone(),
        environment: [
            (
                "COMPUTE_FIXTURE_MODE".into(),
                match mode {
                    "normal" | "two" | "registry-loss" => "loading",
                    "pressure" => "partial",
                    "qualified" => "partial",
                    "disconnect" => "partial",
                    _ => mode,
                }
                .into(),
            ),
            (
                "COMPUTE_FIXTURE_STARTED".into(),
                root.join("started").to_str().unwrap().into(),
            ),
        ]
        .into(),
        key_environment: "COMPUTE_FIXTURE_KEY".into(),
        endpoint: "127.0.0.1:1".parse().unwrap(),
        backend_version: "synthetic-v1".into(),
        properties: None,
        api: Default::default(),
        glyd_identity: None,
        manifest_digest: manifest.manifest_digest.clone(),
        execution_profile: manifest.execution_profile.clone(),
        backend_model: "synthetic-backend".into(),
        reasoning_content: true,
        request_timeout_ms: if matches!(mode, "disconnect" | "backpressure") {
            // Cancellation must beat both the fixture's stall and its request timeout.
            30_000
        } else if mode == "two" {
            10_000
        } else {
            1000
        },
    };
    if let Some(system) = std::env::var_os("SystemRoot") {
        service
            .environment
            .insert("SYSTEMROOT".into(), system.to_string_lossy().into_owned());
    }
    if mode == "two" {
        service.environment.insert(
            "COMPUTE_FIXTURE_RELEASE".into(),
            root.join("release").to_str().unwrap().into(),
        );
    }
    if mode == "normal" {
        service.properties = Some(starlings_adapters::service::ExpectedProperties {
            build_info: "synthetic-v1".into(),
            context_tokens: 512,
        });
    }
    if mode == "pressure" {
        service.environment.insert(
            "COMPUTE_FIXTURE_PRESSURE".into(),
            root.join("pressure").to_string_lossy().into_owned(),
        );
    }
    let mut plan: PlacementPlan = decode(
        include_bytes!("../../../examples/placement-plan.json"),
        FixtureMode::Simulation,
    )
    .unwrap();
    plan.fixture = false;
    plan.cluster_id = cluster;
    plan.mode = PlacementPlanMode::WholeRequest;
    plan.manifest_digest = manifest.manifest_digest.clone();
    plan.execution_profile = manifest.execution_profile.clone();
    plan.context_limit = BoundedU32::new(8).unwrap();
    plan.stages.truncate(1);
    plan.stages[0].layer_end_exclusive = plan.model_layer_count;
    plan.stages[0].owns_final_norm_and_head = true;
    plan.stages[0].node_id = nodes[0].parse().unwrap();
    plan.stages[0].backend_id = "cpu-service".into();
    plan.stages[0].device_id = "cpu".into();
    plan.stages[0].backend_build_digest = service.executable_sha256.clone();
    plan.stages[0].memory_pool_id = "host".into();
    plan.plan_digest =
        canonical_digest(&serde_json::to_value(&plan).unwrap(), "plan_digest").unwrap();
    let qualification = Qualification {
        version: Version,
        fixture: true,
        os: std::env::consts::OS.into(),
        architecture: std::env::consts::ARCH.into(),
        device_kind: "cpu".into(),
        target: starlings_adapters::resources::HostSnapshot::collect_memory()
            .qualification_target()
            .unwrap(),
        loading_bytes: Decimal(plan.stages[0].reserved_bytes().unwrap() * 2),
        model_layer_count: manifest.layers.len() as u32,
        boundary_profile: manifest.required_boundary_profile.clone(),
        request_drain_profile: "slots-idle-v1".into(),
        configuration: service.digest().unwrap(),
        replica: WarmReplica {
            node: nodes[0].parse().unwrap(),
            manifest: manifest.manifest_digest.clone(),
            profile: manifest.execution_profile.clone(),
            backend: "cpu-service".into(),
            build: service.executable_sha256.clone(),
            pool: "host".into(),
            evidence: byte_digest(b"synthetic qualification; no native proof"),
            request_bytes: plan.stages[0].reserved_bytes().unwrap(),
            measured_request_ms: 1,
            context_limit: plan.context_limit.get(),
            max_sessions: 1,
            accepting: true,
        },
        max_output_tokens: 6,
        memory_qualified: true,
        exact_count_qualified: true,
        request_drain_qualified: true,
        cpu_threads: (mode == "pressure").then_some(1),
    };
    let worker_route = WorkerRoute {
        version: Version,
        listen: "127.0.0.1:0".parse().unwrap(),
        service,
        qualification: qualification.clone(),
        contribution: (mode == "pressure").then(|| starlings_cli::contribution::CpuContribution {
            version: Version,
            max_host_bytes: Decimal(
                qualification.loading_bytes.0 + qualification.replica.request_bytes,
            ),
            min_free_host_bytes: Decimal(0),
            max_cpu_threads: 1,
            max_temperature_c: None,
        }),
        cleanup: if mode == "qualified" {
            Some(starlings_cli::routes::CleanupQualification {
                version: Version,
                configuration: qualification.configuration.clone(),
                target: qualification.target.clone(),
                evidence: byte_digest(b"synthetic CPU/no-escape cleanup policy; no native claim"),
                scope: "posix-cpu-group-v1".into(),
                no_device_work_reviewed: true,
                no_escaped_children_reviewed: true,
            })
        } else {
            None
        },
    };
    let worker_digest = content_hash(&worker_route).unwrap();
    if mode == "normal" {
        worker_route.validate(&worker_digest).unwrap();
        let mut undersized = worker_route.clone();
        undersized
            .service
            .properties
            .as_mut()
            .unwrap()
            .context_tokens = 7;
        undersized.qualification.configuration = undersized.service.digest().unwrap();
        assert!(
            undersized
                .validate(&content_hash(&undersized).unwrap())
                .is_err()
        );
    }
    if mode != "pressure" {
        assert!(
            serde_json::to_value(&worker_route)
                .unwrap()
                .get("contribution")
                .is_none()
        );
    }
    worker_route.validate(&worker_digest).unwrap();
    let mut refused = worker_route.clone();
    refused.qualification.memory_qualified = false;
    assert!(refused.validate(&content_hash(&refused).unwrap()).is_err());
    refused = worker_route.clone();
    refused.qualification.configuration = byte_digest(b"another configuration");
    assert!(refused.validate(&content_hash(&refused).unwrap()).is_err());
    // Complete slow policy/token publication before starting lease-fenced services.
    let cfiles = PrivateDir::open(&coordinator).unwrap();
    for (node, action) in [
        (saved["node"].as_str().unwrap(), Action::Control),
        (nodes[0].as_str(), Action::Infer),
        (nodes[1].as_str(), Action::Infer),
    ] {
        cfiles
            .write_atomic_durable(
                "scopes.json",
                &serde_json::to_vec(&vec![Scope {
                    model: manifest.manifest_digest.clone(),
                    action,
                }])
                .unwrap(),
            )
            .unwrap();
        permissions_once(&authority, node, &coordinator.join("scopes.json"));
    }
    if mode == "two" {
        permissions_once(&authority, &nodes[2], &coordinator.join("scopes.json"));
    }
    let token_file = coordinator.join("token.json");
    token_once(
        &authority.state,
        &nodes[1],
        &coordinator.join("scopes.json"),
        &token_file,
    );
    let token = ClientToken::load(&cfiles, "token.json").unwrap();
    let duplicate = command(
        &coordinator,
        &[
            "cluster",
            "token",
            &nodes[1],
            coordinator.join("scopes.json").to_str().unwrap(),
            "300",
            token_file.to_str().unwrap(),
        ],
    );
    assert!(!duplicate.status.success());
    assert_eq!(
        rusqlite::Connection::open(coordinator.join("enrollment.sqlite"))
            .unwrap()
            .query_row("SELECT count(*) FROM tokens", [], |row| row
                .get::<_, i64>(0))
            .unwrap(),
        1,
        "failed token-file publication must revoke the newly issued token"
    );
    let (mut worker, endpoint) = start_execution(&device, &worker_route);
    let mut secondary = None;
    let mut replicas = vec![];
    if mode == "two" {
        let other = root.join("worker2");
        let mut catalog = Catalog::open(&other.join("cache/models")).unwrap();
        catalog
            .register(&encode(&manifest, FixtureMode::Reject).unwrap())
            .unwrap();
        catalog.approve(&manifest.manifest_digest, false).unwrap();
        catalog
            .import_directory(&manifest.manifest_digest, &device.join("source"))
            .unwrap();
        let weight = catalog
            .asset_path(&manifest.manifest_digest, "weights.safetensors")
            .unwrap();
        drop(catalog);
        let mut second = worker_route.clone();
        second.service.arguments[1] = weight.to_str().unwrap().into();
        second.service.environment.insert(
            "COMPUTE_FIXTURE_STARTED".into(),
            root.join("started2").to_str().unwrap().into(),
        );
        second.qualification.configuration = second.service.digest().unwrap();
        second.qualification.replica.node = nodes[2].parse().unwrap();
        second.qualification.replica.measured_request_ms = 2;
        let (process, endpoint) = start_execution(&other, &second);
        let mut second_plan = plan.clone();
        second_plan.stages[0].node_id = nodes[2].parse().unwrap();
        second_plan.plan_digest =
            canonical_digest(&serde_json::to_value(&second_plan).unwrap(), "plan_digest").unwrap();
        replicas.push(starlings_cli::routes::CoordinatorReplica {
            worker_endpoint: endpoint,
            plan: second_plan,
            qualification: second.qualification,
        });
        secondary = Some(process);
    }
    let coordinator_route = CoordinatorRoute {
        replicas,
        version: Version,
        listen: "127.0.0.1:0".parse().unwrap(),
        worker_endpoint: endpoint,
        plan,
        qualification,
    };
    let route_digest = content_hash(&coordinator_route).unwrap();
    coordinator_route.validate(&route_digest).unwrap();
    cfiles
        .write_atomic_durable(
            "route.json",
            &serde_json::to_vec(&coordinator_route).unwrap(),
        )
        .unwrap();
    authority.admin(&[
        "cluster",
        "route",
        coordinator.join("route.json").to_str().unwrap(),
        "--approve",
        route_digest.as_str(),
    ]);
    wait_status(&worker, "registry=online");
    let address = value(&authority.admin(&["cluster", "status"]), "inference=");
    let mut chat: ChatRequest = decode(
        include_bytes!("../../../examples/chat-request.json"),
        FixtureMode::Reject,
    )
    .unwrap();
    chat.model = manifest.manifest_digest.to_string();
    chat.max_tokens = BoundedU32::new(4).unwrap();
    chat.stream = Some(false);
    let open = |body: &serde_json::Value| {
        thread::sleep(Duration::from_millis(130));
        let body = serde_json::to_vec(body).unwrap();
        let mut socket = TcpStream::connect(&address).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(8)))
            .unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", token.bearer(), body.len()).unwrap();
        socket.write_all(&body).unwrap();
        socket
    };
    let send = |body: &serde_json::Value| {
        let mut socket = open(body);
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        reply
    };
    let request = |chat: &ChatRequest| send(&serde_json::to_value(chat).unwrap());
    // Wait for a fresh qualified-ready sample, rather than guessing network convergence.
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut observed_text = authority.admin(&["cluster", "resources", &nodes[0]]);
    loop {
        let view = &observed_text;
        let view: serde_json::Value =
            serde_json::from_str(view.strip_prefix("RESOURCES: ").unwrap().trim()).unwrap();
        if view["sample"]["capabilities"]["state"] == "ready" {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "{mode}: no ready sample: {view}; worker: {}",
            worker.admin(&["cluster", "service"])
        );
        observed_text = authority.observe(&["cluster", "resources", &nodes[0]]);
    }
    if mode == "registry-loss" {
        // Crash only this owned fixture: graceful stop can send Draining before expiry.
        authority.child.kill().unwrap();
        authority.child.wait().unwrap();
        wait_status(&worker, "registry=offline");
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut observed_text = worker.admin(&["cluster", "service"]);
        let failed = loop {
            let text = &observed_text;
            let report: serde_json::Value =
                serde_json::from_str(text.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
            if report["state"] == "failed_pins_retained"
                || report["state"] == "stopped_pins_retained"
            {
                break report;
            }
            assert!(
                Instant::now() < deadline,
                "registry loss not observed: {report}"
            );
            observed_text = worker.observe(&["cluster", "service"]);
        };
        assert_eq!(failed["error"], "REGISTRY_LOST", "{failed}");
        assert_eq!(failed["state"], "failed_pins_retained");
        assert_eq!(failed["registry_failure"], "offline", "{failed}");
        assert_eq!(failed["reserved_bytes"], "0");
        assert_eq!(failed["cleanup_proven"], false);
        #[cfg(windows)]
        assert_eq!(failed["process_group_absent"], false);
        assert!(
            !root.join("started").exists(),
            "no generation was requested"
        );
        authority = Daemon::start(&coordinator);
        wait_status(&worker, "registry=online");
        let text = worker.admin(&["cluster", "service"]);
        let report: serde_json::Value =
            serde_json::from_str(text.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
        assert_eq!(
            report, failed,
            "reconnect must not revive or relabel the service"
        );
        let text = authority.admin(&["cluster", "resources", &nodes[0]]);
        let view: serde_json::Value =
            serde_json::from_str(text.strip_prefix("RESOURCES: ").unwrap().trim()).unwrap();
        assert!(view["age_ms"].as_u64().unwrap() < 5000);
        assert_eq!(view["sample"]["capabilities"]["state"], "unavailable");
        assert_eq!(
            view["sample"]["capabilities"]["backends"],
            serde_json::json!([])
        );
        assert_eq!(
            view["sample"]["capabilities"]["control_endpoint"],
            "unavailable"
        );
        mutation_once(&worker.state, &["cluster", "stop"]);
        worker.wait();
        let mut catalog = Catalog::open(&cache).unwrap();
        assert!(catalog.ensure_no_service().is_err());
        assert_eq!(catalog.gc().unwrap(), 0);
        assert!(cache.join("service-start.json").exists());
        mutation_once(&authority.state, &["cluster", "stop"]);
        authority.wait();
        return;
    }
    if mode == "two" {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut observed_text = authority.admin(&["cluster", "resources", &nodes[2]]);
        loop {
            let text = &observed_text;
            let view: serde_json::Value =
                serde_json::from_str(text.strip_prefix("RESOURCES: ").unwrap().trim()).unwrap();
            if view["sample"]["capabilities"]["state"] == "ready" {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "{mode}: secondary capability never ready: {view}; worker: {}",
                secondary.as_ref().unwrap().admin(&["cluster", "service"])
            );
            observed_text = authority.observe(&["cluster", "resources", &nodes[2]]);
        }
        let body = serde_json::to_value(&chat).unwrap();
        // A held backend request must not depend on another OS process starting.
        CLI_START_ALLOWED.set(false);
        let mut first = open(&body);
        let mut second = open(&body);
        let deadline = Instant::now() + Duration::from_secs(3);
        while !root.join("started").exists() || !root.join("started2").exists() {
            assert!(
                Instant::now() < deadline,
                "both actual worker backends must start before release; primary_started={} secondary_started={}",
                root.join("started").exists(),
                root.join("started2").exists(),
            );
            thread::sleep(Duration::from_millis(5));
        }
        let body_bytes = serde_json::to_vec(&chat).unwrap().len();
        let retained_bytes = (10 * body_bytes).to_string();
        let queue_started = Instant::now();
        let mut deadline = queue_started + Duration::from_secs(3);
        let mut abandoned = Vec::new();
        for queued in 1..=8 {
            // Writes are not admission: confirm queue entry before the next paced
            // connection consumes an unauthenticated slot. Share the same 3s
            // observation budget, excluding the existing connection-opening time.
            let opening = Instant::now();
            abandoned.push(open(&body));
            deadline += opening.elapsed();
            let submitted = Instant::now();
            let mut observed_text = authority.query(&["cluster", "status"]);
            loop {
                let route: serde_json::Value =
                    serde_json::from_str(&value(&observed_text, "routing=")).unwrap();
                if route["queued"] == queued {
                    assert_eq!(route["active"], 2);
                    assert_eq!(route["retained_requests"], queued + 2);
                    assert_eq!(
                        route["retained_bytes"],
                        ((queued + 2) * body_bytes).to_string()
                    );
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "queue admission {queued} never completed: {route}; since_submit_ms={} queue_phase_ms={} observation_budget_overrun_ms={}",
                    submitted.elapsed().as_millis(),
                    queue_started.elapsed().as_millis(),
                    Instant::now()
                        .saturating_duration_since(deadline)
                        .as_millis(),
                );
                observed_text = authority.observe(&["cluster", "status"]);
            }
        }
        let refused = request(&chat);
        assert!(refused.starts_with("HTTP/1.1 503"), "{refused}");
        let error: WireError = decode(
            refused.split_once("\r\n\r\n").unwrap().1.as_bytes(),
            FixtureMode::Reject,
        )
        .unwrap();
        assert_eq!(error.error.code, ErrorDetailCode::CapacityUnavailable);
        assert!(!error.error.retryable);
        let status = authority.observe(&["cluster", "status"]);
        let route: serde_json::Value = serde_json::from_str(&value(&status, "routing=")).unwrap();
        assert_eq!(route["queued"], 8);
        assert_eq!(route["active"], 2);
        assert_eq!(route["retained_requests"], 10);
        assert_eq!(route["retained_bytes"], retained_bytes);
        drop(abandoned);
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut observed_text = authority.observe(&["cluster", "status"]);
        loop {
            let status = &observed_text;
            let route: serde_json::Value =
                serde_json::from_str(&value(status, "routing=")).unwrap();
            if route["queued"] == 0 && route["retained_requests"] == 2 {
                assert_eq!(route["active"], 2);
                assert_eq!(
                    route["retained_bytes"],
                    (2 * serde_json::to_vec(&chat).unwrap().len()).to_string()
                );
                break;
            }
            assert!(
                Instant::now() < deadline,
                "queued disconnect did not discard unclaimed work: {route}"
            );
            observed_text = authority.observe(&["cluster", "status"]);
        }
        let mut queued = open(&body);
        fs::write(root.join("release"), b"release synthetic fixtures").unwrap();
        CLI_START_ALLOWED.set(true);
        for socket in [&mut first, &mut second, &mut queued] {
            let mut reply = String::new();
            socket.read_to_string(&mut reply).unwrap();
            assert!(
                reply.starts_with("HTTP/1.1 200"),
                "two-worker request failed: {reply}; primary: {}; secondary: {}",
                worker.admin(&["cluster", "service"]),
                secondary.as_ref().unwrap().admin(&["cluster", "service"])
            );
            assert!(reply.contains("synthetic answer"));
            assert!(reply.contains("\"total_tokens\":4"));
        }
        assert_eq!(
            fs::read_to_string(root.join("started"))
                .unwrap()
                .lines()
                .count()
                + fs::read_to_string(root.join("started2"))
                    .unwrap()
                    .lines()
                    .count(),
            3,
            "abandoned and refused requests must never invoke a backend"
        );
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut observed_text = authority.admin(&["cluster", "status"]);
        loop {
            let status = &observed_text;
            let route: serde_json::Value =
                serde_json::from_str(&value(status, "routing=")).unwrap();
            if route["retained_requests"] == 0 {
                assert_eq!(route["queued"], 0);
                assert_eq!(route["active"], 0);
                assert_eq!(route["retained_bytes"], "0");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "trusted completion did not release reservations: {route}"
            );
            observed_text = authority.observe(&["cluster", "status"]);
        }
        for worker in [&mut worker, secondary.as_mut().unwrap()] {
            mutation_once(&worker.state, &["cluster", "stop"]);
            worker.wait();
        }
        mutation_once(&authority.state, &["cluster", "stop"]);
        authority.wait();
        return;
    }
    let mut blocked_client = None;
    if mode != "normal" {
        if mode == "crash" || mode == "busy-idle" {
            assert!(request(&chat).starts_with("HTTP/1.1 503"));
        } else {
            chat.stream = Some(true);
            let body = serde_json::to_vec(&chat).unwrap();
            let mut socket = if mode == "backpressure" {
                let peer: std::net::SocketAddr = address.parse().unwrap();
                let socket = socket2::Socket::new(
                    socket2::Domain::for_address(peer),
                    socket2::Type::STREAM,
                    None,
                )
                .unwrap();
                // Negotiate the small receive window during connect, not afterward.
                socket.set_recv_buffer_size(1024).unwrap();
                socket.connect(&peer.into()).unwrap();
                TcpStream::from(socket)
            } else {
                TcpStream::connect(&address).unwrap()
            };
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", token.bearer(), body.len()).unwrap();
            socket.write_all(&body).unwrap();
            let mut bytes = Vec::new();
            let deadline = Instant::now() + Duration::from_secs(5);
            while !String::from_utf8_lossy(&bytes).contains("partial") {
                let mut part = [0; 4096];
                let n = socket.read(&mut part).unwrap();
                assert!(n > 0 && Instant::now() < deadline);
                bytes.extend_from_slice(&part[..n]);
            }
            assert!(String::from_utf8_lossy(&bytes).contains("X-Compute-Session-Id:"));
            assert!(!String::from_utf8_lossy(&bytes).contains("data: [DONE]"));
            if mode == "backpressure" {
                // Keep the sink connected and unread until worker cancellation is observed.
                blocked_client = Some(socket);
            } else if mode == "disconnect" {
                socket.shutdown(std::net::Shutdown::Both).unwrap();
                drop(socket);
            } else {
                if mode == "pressure" {
                    fs::write(
                        root.join("pressure"),
                        b"synthetic policy pressure, not native telemetry",
                    )
                    .unwrap();
                } else {
                    mutation_once(
                        &authority.state,
                        &["cluster", "revoke-token", token_file.to_str().unwrap()],
                    );
                    assert!(request(&chat).starts_with("HTTP/1.1 401"));
                }
                socket.read_to_end(&mut bytes).unwrap();
                assert!(!String::from_utf8_lossy(&bytes).contains("data: [DONE]"));
            }
        }
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut observed_text = worker.admin(&["cluster", "service"]);
        loop {
            let report = &observed_text;
            let report: serde_json::Value =
                serde_json::from_str(report.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
            let expected = if mode == "qualified" {
                "failed_cleanup_proven"
            } else {
                "failed_pins_retained"
            };
            if report["state"] == expected {
                let reserved = report["reserved_bytes"]
                    .as_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap();
                if mode == "qualified" {
                    assert_eq!(reserved, 0);
                    assert_eq!(report["cleanup_proven"], true);
                } else {
                    assert!(
                        reserved > 0,
                        "unqualified failure must retain its runtime/reservation: {report}"
                    );
                }
                break;
            }
            assert!(Instant::now() < deadline, "failure not observed: {report}");
            observed_text = worker.observe(&["cluster", "service"]);
        }
        let status = worker.admin(&["cluster", "status"]);
        assert!(status.contains("role=worker"));
        if mode == "backpressure" {
            assert!(
                status.contains("registry=online"),
                "registry expiry cannot satisfy backpressure: {status}"
            );
        }
        drop(blocked_client);
        if matches!(mode, "disconnect" | "backpressure") {
            let status = authority.admin(&["cluster", "status"]);
            assert!(status.contains("role=coordinator"));
            let route: serde_json::Value =
                serde_json::from_str(&value(&status, "routing=")).unwrap();
            assert_eq!(route["queued"], 0);
            assert_eq!(route["active"], 1);
            assert_eq!(route["retained_requests"], 1);
            assert!(
                route["retained_bytes"]
                    .as_str()
                    .unwrap()
                    .parse::<u64>()
                    .unwrap()
                    > 0
            );
        }
        #[cfg(unix)]
        if mode == "qualified" {
            let info = worker.admin(&["cluster", "service"]);
            let info: serde_json::Value =
                serde_json::from_str(info.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
            let pin = info["pin"].as_str().unwrap();
            let configuration = worker_route.qualification.configuration.as_str();
            assert!(
                !command(
                    &device,
                    &[
                        "cluster",
                        "recover-service",
                        "00000000-0000-4000-8000-000000000999",
                        configuration
                    ]
                )
                .status
                .success()
            );
            assert!(
                worker
                    .admin(&["cluster", "recover-service", pin, configuration])
                    .contains("repeated=false")
            );
            assert!(
                worker
                    .admin(&["cluster", "recover-service", pin, configuration])
                    .contains("repeated=true")
            );
            assert!(worker.admin(&["cluster", "service"]).contains("recovered"));
            mutation_once(&worker.state, &["cluster", "stop"]);
            worker.wait();
            Catalog::open(&cache).unwrap().ensure_no_service().unwrap();
            let mut process = Command::new(BIN);
            process
                .args(["daemon", "--execute"])
                .arg(device.join("execution.json"))
                .args(["--approve", worker_digest.as_str()]);
            let mut restarted = Daemon::launch_with_arguments(&device, process);
            let until = Instant::now() + Duration::from_secs(12);
            let next = loop {
                let info = restarted.admin(&["cluster", "service"]);
                let info: serde_json::Value =
                    serde_json::from_str(info.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
                if info["state"] == "ready" {
                    break info["pin"].as_str().unwrap().to_owned();
                }
                assert!(
                    Instant::now() < until,
                    "recovered worker did not restart: {info}"
                );
            };
            assert_ne!(next, pin);
            mutation_once(&restarted.state, &["cluster", "stop"]);
            restarted.wait();
            assert!(
                !command(&device, &["model", "recover-service", pin, configuration])
                    .status
                    .success()
            );
            assert!(
                ok(&device, &["model", "recover-service", &next, configuration])
                    .contains("service_recovered")
            );
            let mut catalog = Catalog::open(&cache).unwrap();
            catalog.ensure_no_service().unwrap();
            assert_eq!(catalog.gc().unwrap(), manifest.assets.len() as u64);
            mutation_once(&authority.state, &["cluster", "stop"]);
            authority.wait();
            return;
        }
        assert_eq!(
            fs::read_to_string(root.join("started"))
                .unwrap()
                .lines()
                .count(),
            1,
            "an ambiguous generation must never restart its backend"
        );
        mutation_once(&worker.state, &["cluster", "stop"]);
        let deadline = Instant::now() + Duration::from_secs(12);
        loop {
            if let Some(status) = worker.child.try_wait().unwrap() {
                assert!(
                    !status.success(),
                    "unqualified failure drain must be explicit"
                );
                assert!(log_text(&worker.log).contains("DRAIN_INCOMPLETE"));
                break;
            }
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(20));
        }
        mutation_once(&authority.state, &["cluster", "stop"]);
        authority.wait();
        assert!(cache.join("service-start.json").exists());
        return;
    }
    let slow_handshake = TcpStream::connect(endpoint).unwrap_or_else(|error| {
        panic!(
            "{mode}: worker endpoint refused: {error}; {}",
            worker.admin(&["cluster", "service"])
        )
    });
    for streaming in [false, false, true] {
        chat.stream = Some(streaming);
        let reply = request(&chat);
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        if streaming {
            assert!(
                reply.contains("X-Compute-Session-Id:") && reply.contains("data: [DONE]"),
                "{reply}"
            )
        } else {
            let payload = reply.split_once("\r\n\r\n").unwrap().1;
            let body = parse_json(payload.as_bytes()).unwrap();
            assert_eq!(body["usage"]["prompt_tokens"], 3);
            assert_eq!(body["choices"][0]["message"]["content"], "synthetic answer");
            assert_eq!(
                body["choices"][0]["message"]["reasoning_content"],
                "synthetic reasoning"
            );
        }
    }
    chat.stream = Some(false);
    chat.max_tokens = BoundedU32::new(6).unwrap();
    assert!(
        request(&chat).starts_with("HTTP/1.1 400"),
        "exact count plus output must fit context"
    );
    chat.max_tokens = BoundedU32::new(4).unwrap();
    assert!(
        request(&chat).starts_with("HTTP/1.1 200"),
        "a rejected context must leave the service usable"
    );
    chat.max_tokens = BoundedU32::new(7).unwrap();
    assert!(request(&chat).starts_with("HTTP/1.1 400"));
    chat.max_tokens = BoundedU32::new(4).unwrap();
    let mut unsupported = serde_json::to_value(&chat).unwrap();
    unsupported["tools"] = serde_json::json!([]);
    let refused = send(&unsupported);
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    // (#1316: the refusal names the field)
    assert!(
        refused.contains("`tools` is not taken by this cluster"),
        "{refused}"
    );
    let mut wrong_model = chat.clone();
    wrong_model.model = byte_digest(b"different model").to_string();
    let refused = request(&wrong_model);
    assert!(refused.starts_with("HTTP/1.1 403"), "{refused}");
    assert!(refused.contains("`model` must be "), "{refused}");
    let mut no_seed = serde_json::to_value(&chat).unwrap();
    no_seed.as_object_mut().unwrap().remove("seed");
    let refused = send(&no_seed);
    assert!(refused.starts_with("HTTP/1.1 400"), "{refused}");
    assert!(refused.contains("`seed` is required here"), "{refused}");
    mutation_once(
        &authority.state,
        &["cluster", "revoke-token", token_file.to_str().unwrap()],
    );
    assert!(request(&chat).starts_with("HTTP/1.1 401"));
    assert!(
        authority
            .admin(&["cluster", "status"])
            .contains("role=coordinator")
    );
    drop(slow_handshake);
    assert!(
        !command(
            &device,
            &[
                "cluster",
                "recover-service",
                "00000000-0000-4000-8000-000000000999",
                worker_route.qualification.configuration.as_str()
            ]
        )
        .status
        .success()
    );
    mutation_once(&worker.state, &["cluster", "stop"]);
    worker.wait();
    mutation_once(&authority.state, &["cluster", "stop"]);
    authority.wait();
    assert!(
        cache.join("service-start.json").exists(),
        "unqualified service cleanup must retain its quarantine"
    );
}
fn command(state: &Path, args: &[&str]) -> Output {
    command_with_init_trace(state, args, true)
}
fn command_with_init_trace(state: &Path, args: &[&str], trace_init: bool) -> Output {
    #[cfg(feature = "test-backend")]
    assert!(
        CLI_START_ALLOWED.get(),
        "CLI process startup while backend requests are held: {args:?}"
    );
    // Independent Windows CLI startups contend for hosted filesystem/crypto resources.
    // Daemons, sockets, requests and every scenario remain concurrent; only test clients serialize.
    #[cfg(windows)]
    let _process = CLI_PROCESS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // Files avoid blocking a child or timeout reporting on a full/inherited pipe.
    let mut stdout = tempfile::tempfile().unwrap();
    let mut stderr = tempfile::tempfile().unwrap();
    let mut process = Command::new(BIN);
    process
        .arg("--state-dir")
        .arg(state)
        .args(args)
        .stdout(stdout.try_clone().unwrap())
        .stderr(stderr.try_clone().unwrap());
    if trace_init
        && cfg!(any(debug_assertions, feature = "test-backend"))
        && args.starts_with(&["cluster", "init"])
    {
        process.env("STARLINGS_TEST_INIT_EXIT_PHASE", "1");
    } else {
        process.env_remove("STARLINGS_TEST_INIT_EXIT_PHASE");
    }
    let mut child = process.spawn().unwrap();
    let start = Instant::now();
    let mut timed_out = false;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if start.elapsed() > Duration::from_secs(12) {
            child.kill().unwrap();
            timed_out = true;
            break child.wait().unwrap();
        }
        thread::sleep(Duration::from_millis(10));
    };
    stdout.rewind().unwrap();
    stderr.rewind().unwrap();
    let mut out = Vec::new();
    let mut err = Vec::new();
    stdout.read_to_end(&mut out).unwrap();
    stderr.read_to_end(&mut err).unwrap();
    assert!(
        !timed_out,
        "CLI command {args:?} exceeded deadline; stdout: {}; stderr: {}",
        String::from_utf8_lossy(&out),
        String::from_utf8_lossy(&err)
    );
    Output {
        status,
        stdout: out,
        stderr: err,
    }
}

fn mutation_reply_allows_observation(succeeded: bool, stderr: &str) -> bool {
    succeeded || stderr.trim() == "REFUSED: CONTROL_UNAVAILABLE: outcome unknown; check status"
}

#[cfg(any(debug_assertions, feature = "test-backend"))]
#[test]
fn catalog_service_initialization_collisions_report_bounded_phases_and_preserve_state() {
    for collision in ["lock", "enrollment.sqlite", "cache", "authority.json"] {
        eprintln!("INIT_COLLISION_CASE={collision}");
        let temp = crate::private_tempdir().unwrap();
        let state = temp.path().canonicalize().unwrap().join("init-collision");
        let mut lock = Some(starlings_security::StateLock::acquire(&state).unwrap());
        let retained = b"retained authority fixture";
        if collision != "lock" {
            let mut file = lock
                .as_ref()
                .unwrap()
                .directory()
                .create(collision)
                .unwrap();
            std::io::Write::write_all(&mut file, retained).unwrap();
            drop(file);
            drop(lock.take());
        }
        let output = command(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr)
            .unwrap()
            .replace("\r\n", "\n");
        let prefix = match collision {
            "lock" => "INIT_START_PHASE=entry\nINIT_START_PHASE=state_lock\nPROFILE_IN_USE:",
            "cache" => {
                "INIT_START_PHASE=entry\nINIT_START_PHASE=state_lock\nINIT_START_PHASE=cache\nPRIVATE_STATE_REQUIRED:"
            }
            "enrollment.sqlite" => concat!(
                "INIT_START_PHASE=entry\nINIT_START_PHASE=state_lock\n",
                "INIT_START_PHASE=cache\nINIT_START_PHASE=authority_create\n",
                "INIT_AUTHORITY_PHASE=directory_open\nINIT_AUTHORITY_PHASE=enrollment_create\nSECURITY_"
            ),
            "authority.json" => concat!(
                "INIT_START_PHASE=entry\nINIT_START_PHASE=state_lock\n",
                "INIT_START_PHASE=cache\nINIT_START_PHASE=authority_create\n",
                "INIT_AUTHORITY_PHASE=directory_open\nINIT_AUTHORITY_PHASE=enrollment_create\n",
                "INIT_AUTHORITY_PHASE=root_key\n",
                "INIT_AUTHORITY_PHASE=root_certificate\nINIT_AUTHORITY_PHASE=authority_publish\nSECURITY_"
            ),
            _ => unreachable!(),
        };
        assert!(
            stderr.starts_with(prefix),
            "unexpected init diagnostic: {stderr}"
        );
        assert!(!stderr.contains(state.to_str().unwrap()));
        assert!(!stderr.contains(std::str::from_utf8(retained).unwrap()));
        assert!(!stderr.contains("INIT_EXIT_PHASE="));
        for name in [
            "config.json",
            "authority.json",
            "coordinator.json",
            "ready.json",
            "identity.json",
        ] {
            if name != collision {
                assert!(!state.join(name).exists(), "refused init published {name}");
            }
        }
        if collision != "lock" {
            assert_eq!(fs::read(state.join(collision)).unwrap(), retained);
            // Refusal must release ownership without deleting the persistent lock file.
            assert!(state.join("daemon.lock").is_file());
            drop(starlings_security::StateLock::acquire(&state).unwrap());
        }
        if collision == "authority.json" {
            assert_eq!(
                fs::metadata(state.join("enrollment.sqlite")).unwrap().len(),
                0
            );
        }
        if collision == "cache" {
            assert!(!state.join("enrollment.sqlite").exists());
            fs::remove_file(state.join("cache")).unwrap();
            eprintln!("INIT_COLLISION_CASE=cache_recovery");
            ok(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
            assert!(state.join("cache").is_dir());
            assert!(state.join("config.json").is_file());
            drop(starlings_security::StateLock::acquire(&state).unwrap());
        }
    }
}

#[test]
fn catalog_service_initialization_without_trace_remains_silent() {
    let temp = crate::private_tempdir().unwrap();
    let state = temp.path().canonicalize().unwrap().join("untraced-init");
    let output = command_with_init_trace(
        &state,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
        false,
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stderr.is_empty());
    assert!(
        String::from_utf8(output.stdout)
            .unwrap()
            .starts_with("INITIALIZED:")
    );
    assert!(state.join("config.json").exists());
}

#[cfg(all(windows, feature = "test-backend"))]
#[test]
fn catalog_service_cli_lock_poison_cannot_mask_later_command_results() {
    // This mutex stores no state; a failed client must not mask the next result.
    assert!(
        std::panic::catch_unwind(|| {
            let _guard = CLI_PROCESS
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            panic!("controlled test-client failure");
        })
        .is_err()
    );
    let temp = crate::private_tempdir().unwrap();
    let state = temp.path().canonicalize().unwrap().join("lock-poison");
    let output = command(&state, &["cluster", "status"]);
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .starts_with("DAEMON_UNAVAILABLE:")
    );
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_memory_collection_cannot_block_registry_contact() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let co = root.join("coordinator");
    let device = root.join("worker");
    ok(&co, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let mut coordinator = Daemon::start(&co);
    let invite = co.join("worker.json");
    invitation_once(&coordinator.state, "worker", &invite);
    let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
    let node = value(&prepared, "node=");
    coordinator.admin(&[
        "cluster",
        "approve",
        &node,
        &value(&prepared, "fingerprint="),
    ]);
    ok(&device, &["cluster", "join", invite.to_str().unwrap()]);
    let release = device.join("memory.release");
    let mut process = Command::new(BIN);
    process.env("STARLINGS_TEST_MEMORY_RELEASE", &release);
    let mut worker = Daemon::launch(&device, process);
    let until = Instant::now() + Duration::from_secs(3);
    while !release.with_extension("entered").exists() {
        assert!(Instant::now() < until, "memory collector did not enter");
        thread::sleep(Duration::from_millis(20));
    }
    wait_status(&worker, "registry=online");
    // Remain online beyond the unchanged six-second fence with no memory result.
    let until = Instant::now() + starlings_security::REGISTRY_TTL + Duration::from_millis(250);
    while Instant::now() < until {
        assert!(
            worker
                .observe(&["cluster", "status"])
                .contains("registry=online")
        );
        assert_eq!(
            coordinator.observe(&["cluster", "resources", &node]).trim(),
            "RESOURCES: null"
        );
    }
    assert!(!release.exists());
    assert!(
        !release.with_extension("expired").exists(),
        "pause expired before release"
    );
    fs::write(&release, b"").unwrap();
    let until = Instant::now() + Duration::from_secs(9);
    loop {
        let text = coordinator.observe(&["cluster", "resources", &node]);
        let view: serde_json::Value =
            serde_json::from_str(text.trim().strip_prefix("RESOURCES: ").unwrap()).unwrap();
        if !view.is_null() {
            assert!(view["age_ms"].as_u64().unwrap() < 5000);
            assert_eq!(view["sample"]["capabilities"]["state"], "unavailable");
            assert_eq!(
                view["sample"]["capabilities"]["backends"],
                serde_json::json!([])
            );
            break;
        }
        assert!(
            Instant::now() < until,
            "collector did not publish after release"
        );
    }
    fs::remove_file(&release).unwrap();
    // A cached capture cannot renew its five-second freshness while collection is paused again.
    let until = Instant::now() + Duration::from_secs(9);
    loop {
        assert!(
            worker
                .observe(&["cluster", "status"])
                .contains("registry=online")
        );
        if coordinator.observe(&["cluster", "resources", &node]).trim() == "RESOURCES: null" {
            break;
        }
        assert!(
            Instant::now() < until,
            "cached memory was refreshed without collection"
        );
    }
    assert!(!release.with_extension("expired").exists());
    fs::write(&release, b"").unwrap();
    mutation_once(&worker.state, &["cluster", "stop"]);
    worker.wait();
    mutation_once(&coordinator.state, &["cluster", "stop"]);
    coordinator.wait();
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_observation_paths_match_and_record_paired_latency() {
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let state = temp.path().canonicalize().unwrap().join("observation");
    ok(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let mut daemon = Daemon::start(&state);
    let mut samples = Vec::new();
    for index in 0..5 {
        let mut pair = serde_json::json!({});
        let mut records = Vec::new();
        // Alternate order to expose drift; pacing is the same and excluded from latency.
        for cli in if index % 2 == 0 {
            [true, false]
        } else {
            [false, true]
        } {
            thread::sleep(Duration::from_millis(220));
            let start = Instant::now();
            let text = if cli {
                ok(&state, &["cluster", "status"])
            } else {
                daemon.query(&["cluster", "status"])
            };
            pair[if cli { "cli_us" } else { "ipc_us" }] =
                serde_json::json!(start.elapsed().as_micros());
            let mut stable: Vec<_> = [
                "role=",
                "node=",
                "cluster=",
                "enrollment=",
                "inference=",
                "registry=",
                "epoch=",
            ]
            .iter()
            .map(|field| value(&text, field))
            .collect();
            stable.push(text.split_once(": ").unwrap().0.into());
            records.push(stable);
        }
        assert_eq!(
            records[0], records[1],
            "observation path changed stable status"
        );
        samples.push(pair);
    }
    writeln!(std::io::stdout().lock(),
        "OBSERVATION_TIMING: {}",
        serde_json::json!({"os":std::env::consts::OS,"architecture":std::env::consts::ARCH,"pairs":samples})
    ).unwrap();
    let context = daemon.failure_context();
    assert!(context.contains("\"status\", Ok(("));
    assert!(context.contains("\"service\", Ok(("));
    assert!(context.contains("\"topology\", Ok(("));
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
    let context = daemon.failure_context();
    assert_eq!(context.matches("Err(Storage)").count(), 3);
    assert!(context.ends_with(&fs::read_to_string(&daemon.log).unwrap()));
    let failed: Result<(), _> = std::panic::catch_unwind(move || {
        let _owned = daemon;
        panic!("controlled daemon unwind");
    });
    assert_eq!(
        failed.unwrap_err().downcast_ref::<&str>(),
        Some(&"controlled daemon unwind")
    );
}

fn fixture_request<T>(
    deadline: Instant,
    mut receive: impl FnMut() -> Result<Option<T>, starlings_security::Error>,
    client_finished: impl Fn() -> bool,
) -> Result<T, &'static str> {
    loop {
        if Instant::now() >= deadline {
            return Err("FIXTURE_REQUEST_DEADLINE");
        }
        if let Some(request) = receive().map_err(|_| "FIXTURE_ACCEPT_FAILED")? {
            return Ok(request);
        }
        if client_finished() {
            return Err("FIXTURE_CLIENT_FINISHED_WITHOUT_REQUEST");
        }
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn catalog_service_fixture_wait_stops_at_client_exit_deadline_and_accept_error() {
    let future = Instant::now() + Duration::from_secs(12);
    assert_eq!(
        fixture_request::<()>(future, || Ok(None), || true),
        Err("FIXTURE_CLIENT_FINISHED_WITHOUT_REQUEST")
    );
    assert_eq!(
        fixture_request::<()>(
            Instant::now(),
            || panic!("expired wait tried to accept"),
            || false
        ),
        Err("FIXTURE_REQUEST_DEADLINE")
    );
    assert_eq!(
        fixture_request::<()>(future, || Err(starlings_security::Error::Storage), || false),
        Err("FIXTURE_ACCEPT_FAILED")
    );
    // An already queued request must not be lost merely because its client finished.
    assert_eq!(fixture_request(future, || Ok(Some(7)), || true), Ok(7));
    let mut attempts = 0;
    assert_eq!(
        fixture_request(
            future,
            || {
                attempts += 1;
                Ok((attempts == 2).then_some(9))
            },
            || false
        ),
        Ok(9)
    );
    assert_eq!(attempts, 2);
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_admin_reply_loss_is_unknown_after_one_authenticated_command() {
    let temp = crate::private_tempdir().unwrap();
    let state = temp.path().canonicalize().unwrap().join("admin-reply-loss");
    starlings_security::PrivateDir::ensure(&state).unwrap();
    let listener = starlings_security::AdminListener::bind(
        &state,
        starlings_security::ListenerBudget::default(),
    )
    .unwrap();
    thread::scope(|threads| {
        let client = threads.spawn(|| command(&state, &["cluster", "leave"]));
        let received: serde_json::Value = fixture_request(
            Instant::now() + Duration::from_secs(12),
            || listener.try_accept(),
            || client.is_finished(),
        )
        .unwrap()
        .receive()
        .unwrap();
        assert_eq!(received, serde_json::json!({"command":"leave"}));
        // receive() closes this one authenticated connection without delivering a reply.
        let output = client.join().unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            stderr.trim(),
            "REFUSED: CONTROL_UNAVAILABLE: outcome unknown; check status"
        );
        assert!(mutation_reply_allows_observation(false, &stderr));
        assert!(
            !state.join("daemon.lock").exists(),
            "unknown leave attempted offline mutation"
        );
        assert!(
            listener.try_accept().unwrap().is_none(),
            "mutation was retried"
        );
    });
    thread::scope(|threads| {
        let client = threads.spawn(|| mutation_once(&state, &["cluster", "stop"]));
        let received: serde_json::Value = fixture_request(
            Instant::now() + Duration::from_secs(12),
            || listener.try_accept(),
            || client.is_finished(),
        )
        .unwrap()
        .receive()
        .unwrap();
        assert_eq!(received, serde_json::json!({"command":"stop"}));
        client
            .join()
            .expect("a lost stop reply permits observation, not a retry");
        assert!(!state.join("daemon.lock").exists());
        assert!(listener.try_accept().unwrap().is_none(), "stop was retried");
    });
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_mutation_reply_requires_success_or_started_unknown() {
    assert!(mutation_reply_allows_observation(true, ""));
    assert!(mutation_reply_allows_observation(
        false,
        "REFUSED: CONTROL_UNAVAILABLE: outcome unknown; check status\n"
    ));
    for refused in [
        "REFUSED: CONTROL_UNAVAILABLE: not executed",
        "REFUSED: PRIVATE_POLICY_UNAVAILABLE",
        "other failure: outcome unknown; check status",
    ] {
        assert!(!mutation_reply_allows_observation(false, refused));
    }
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_publication_reply_loss_requires_active_observation_without_retry() {
    use std::io::Write;
    for (token, active) in [(false, true), (false, false), (true, true), (true, false)] {
        let temp = crate::private_tempdir().unwrap();
        let state = temp
            .path()
            .canonicalize()
            .unwrap()
            .join("publication-reply-loss");
        let files = starlings_security::PrivateDir::ensure(&state).unwrap();
        let scopes = serde_json::json!([{
            "model": starlings_protocol::byte_digest(b"synthetic reply-loss scope"), "action":"infer"
        }]);
        if token {
            files
                .create("scopes.json")
                .unwrap()
                .write_all(&serde_json::to_vec(&scopes).unwrap())
                .unwrap();
        }
        let scopes_file = state.join("scopes.json");
        let node = "00000000-0000-4000-8000-000000000001";
        let listener = starlings_security::AdminListener::bind(
            &state,
            starlings_security::ListenerBudget::default(),
        )
        .unwrap();
        let file = state.join("credential.json");
        thread::scope(|threads| {
            let client = threads.spawn(|| {
                std::panic::catch_unwind(|| {
                    if token {
                        token_once(&state, node, &scopes_file, &file);
                    } else {
                        invitation_once(&state, "worker", &file);
                    }
                })
            });
            eprintln!("PUBLICATION_REPLY_LOSS token={token} active={active} phase=await_mutation");
            let received: serde_json::Value = fixture_request(
                Instant::now() + Duration::from_secs(12),
                || listener.try_accept(),
                || client.is_finished(),
            )
            .unwrap()
            .receive()
            .unwrap();
            assert_eq!(
                received,
                if token {
                    serde_json::json!({"command":"token","node":node,"scopes":scopes,"lifetime":300,"output":file})
                } else {
                    serde_json::json!({"command":"invite","role":"worker","output":file,"via":null})
                }
            );
            eprintln!(
                "PUBLICATION_REPLY_LOSS token={token} active={active} phase=received_mutation"
            );
            // Drop the reply after one authenticated mutation. File presence is no proof.
            files
                .create("credential.json")
                .unwrap()
                .write_all(b"synthetic uncommitted publication")
                .unwrap();
            eprintln!(
                "PUBLICATION_REPLY_LOSS token={token} active={active} phase=await_observation"
            );
            fixture_request(
                Instant::now() + Duration::from_secs(12),
                || listener.try_accept(),
                || client.is_finished(),
            )
            .unwrap()
            .respond(|request: serde_json::Value| {
                assert_eq!(
                    request,
                    if token {
                        serde_json::json!({"command":"token_status","input":file})
                    } else {
                        serde_json::json!({"command":"invite_status","file":file})
                    }
                );
                starlings_cli::AdminReply::ok(
                    if token {
                        "TOKEN_STATUS"
                    } else {
                        "INVITATION_STATUS"
                    },
                    format!("active={active}"),
                )
            })
            .unwrap();
            eprintln!("PUBLICATION_REPLY_LOSS token={token} active={active} phase=response_sent");
            assert_eq!(client.join().unwrap().is_ok(), active);
            eprintln!("PUBLICATION_REPLY_LOSS token={token} active={active} phase=client_joined");
            assert!(
                listener.try_accept().unwrap().is_none(),
                "credential mutation was retried"
            );
        });
    }
}

fn mutation_once(state: &Path, args: &[&str]) {
    thread::sleep(Duration::from_millis(220));
    let outcome = command(state, args);
    // A started mutation can outlive its reply wait. Never resend it.
    assert!(
        mutation_reply_allows_observation(
            outcome.status.success(),
            &String::from_utf8_lossy(&outcome.stderr)
        ),
        "mutation {args:?} failed: {}",
        String::from_utf8_lossy(&outcome.stderr)
    );
}

fn drain_once(daemon: &Daemon) {
    mutation_once(&daemon.state, &["cluster", "drain"]);
    let status = wait_status(daemon, "admission=closed");
    assert!(status.starts_with("DRAINING:"), "{status}");
}

fn invitation_once(state: &Path, role: &str, file: &Path) {
    mutation_once(state, &["cluster", "invite", role, file.to_str().unwrap()]);
    observe_active(
        state,
        serde_json::json!({"command":"invite_status","file":file}),
        "INVITATION_STATUS",
    );
}

#[cfg(feature = "test-backend")]
fn token_once(state: &Path, node: &str, scopes: &Path, file: &Path) {
    assert!(
        !file.try_exists().unwrap(),
        "token helper requires a fresh output file"
    );
    mutation_once(
        state,
        &[
            "cluster",
            "token",
            node,
            scopes.to_str().unwrap(),
            "300",
            file.to_str().unwrap(),
        ],
    );
    observe_active(
        state,
        serde_json::json!({"command":"token_status","input":file}),
        "TOKEN_STATUS",
    );
}

fn observe_active(state: &Path, request: serde_json::Value, expected: &str) {
    thread::sleep(Duration::from_millis(220));
    // One authenticated observation proves activation; file presence cannot.
    let reply: starlings_cli::AdminReply = starlings_security::admin_call(state, &request).unwrap();
    assert!(reply.ok, "{}: {}", reply.code, reply.message);
    assert_eq!(reply.code, expected);
    assert_eq!(
        reply.message, "active=true",
        "{expected} not committed/active"
    );
}

#[cfg(feature = "test-backend")]
fn permissions_once(daemon: &Daemon, node: &str, file: &Path) {
    mutation_once(
        &daemon.state,
        &["cluster", "permissions", node, file.to_str().unwrap()],
    );
    let observation = daemon.admin(&["cluster", "permissions-status", node]);
    let actual: Vec<starlings_security::Scope> = serde_json::from_str(
        observation
            .strip_prefix("PERMISSIONS_STATUS: ")
            .unwrap()
            .trim(),
    )
    .unwrap();
    let expected: Vec<starlings_security::Scope> =
        serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
    assert_eq!(
        actual, expected,
        "read-only inspection must confirm the full committed allowlist"
    );
}

fn ok(state: &Path, args: &[&str]) -> String {
    let output = command(state, args);
    assert!(
        output.status.success(),
        "command {args:?}: {}; daemon log: {}",
        String::from_utf8_lossy(&output.stderr),
        log_text(state.join("test-daemon.log"))
    );
    let expected = if cfg!(any(debug_assertions, feature = "test-backend"))
        && args.starts_with(&["cluster", "init"])
    {
        concat!(
            "INIT_START_PHASE=entry\nINIT_START_PHASE=state_lock\n",
            "INIT_START_PHASE=cache\nINIT_START_PHASE=authority_create\n",
            "INIT_AUTHORITY_PHASE=directory_open\nINIT_AUTHORITY_PHASE=enrollment_create\n",
            "INIT_AUTHORITY_PHASE=root_key\n",
            "INIT_AUTHORITY_PHASE=root_certificate\nINIT_AUTHORITY_PHASE=authority_publish\n",
            "INIT_AUTHORITY_PHASE=identity_key\nINIT_AUTHORITY_PHASE=coordinator_certificate\n",
            "INIT_AUTHORITY_PHASE=coordinator_publish\nINIT_AUTHORITY_PHASE=database_open\n",
            "INIT_AUTHORITY_PHASE=database_schema\nINIT_AUTHORITY_PHASE=member_insert\n",
            "INIT_AUTHORITY_PHASE=ready_publish\nINIT_AUTHORITY_PHASE=database_close\n",
            "INIT_AUTHORITY_PHASE=access_open\nINIT_AUTHORITY_PHASE=finished\n",
            "INIT_START_PHASE=config_publish\nINIT_EXIT_PHASE=authority_drop\n",
            "INIT_EXIT_PHASE=state_lock_drop\nINIT_EXIT_PHASE=resources_closed\n"
        )
    } else {
        ""
    };
    assert_eq!(
        String::from_utf8_lossy(&output.stderr).replace("\r\n", "\n"),
        expected
    );
    String::from_utf8(output.stdout).unwrap()
}
/// A daemon's log as far as its last whole line: a line still being written (a daemon writes
/// while a test reads) is left out until its newline is there. Every read of a log here goes
/// through this, so no test parses half a line (#1371: a report read at its 979th byte).
#[cfg_attr(not(feature = "test-backend"), allow(dead_code))]
fn log_text(path: impl AsRef<Path>) -> String {
    whole_lines(&fs::read_to_string(path).unwrap_or_default()).to_owned()
}
/// `text` up to and with its last newline.
fn whole_lines(text: &str) -> &str {
    text.rfind('\n').map_or("", |end| &text[..=end])
}
/// The JSON records after `marker` in a log's whole lines (anywhere in a line: another thread's
/// line may have begun before it). A whole line whose record does not parse is read again, every
/// 20 ms, for up to 10 s, then the test fails naming it.
#[cfg_attr(not(feature = "test-backend"), allow(dead_code))]
fn log_records(path: impl AsRef<Path>, marker: &str) -> Vec<serde_json::Value> {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let text = log_text(&path);
        let parsed: Result<Vec<serde_json::Value>, String> = text
            .lines()
            .filter_map(|l| l.split_once(marker).map(|(_, r)| r))
            .map(|r| serde_json::from_str(r).map_err(|e| format!("{e}: {r}")))
            .collect();
        match parsed {
            Ok(records) => return records,
            Err(e) if Instant::now() >= deadline => {
                panic!("a record in the log does not parse: {e}")
            }
            Err(_) => thread::sleep(Duration::from_millis(20)),
        }
    }
}

/// #1371: a writer that pauses in the middle of a record's line (at the byte the gate's run read
/// it at): the reader takes nothing of that line until its newline is written, then the whole
/// record. A whole line whose record is broken is read again and, still broken, named.
#[test]
fn a_log_line_is_read_only_when_whole() {
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let path = temp.path().join("daemon.log");
    let record =
        serde_json::json!({"id": "x", "stages": [{"tokens": 16}], "pad": "p".repeat(2000)});
    let line = format!("PIPELINE_REPORT {record}\n");
    let mut file = fs::File::create(&path).unwrap();
    file.write_all(b"DAEMON_READY: role=coordinator\n").unwrap();
    let (first, rest) = line.split_at(979);
    let rest = rest.to_owned();
    file.write_all(first.as_bytes()).unwrap();
    file.flush().unwrap();
    // (half the line is on disk: neither the text nor the records hold any of it)
    assert_eq!(log_text(&path), "DAEMON_READY: role=coordinator\n");
    assert!(log_records(&path, "PIPELINE_REPORT ").is_empty());
    let writer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(300));
        file.write_all(rest.as_bytes()).unwrap();
        file.flush().unwrap();
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    let records = loop {
        let records = log_records(&path, "PIPELINE_REPORT ");
        if !records.is_empty() || Instant::now() > deadline {
            break records;
        }
        thread::sleep(Duration::from_millis(10));
    };
    writer.join().unwrap();
    assert_eq!(records, vec![record]);
    fs::write(&path, "PIPELINE_REPORT {\"id\": DAEMON_READY\n").unwrap();
    let broken = std::panic::catch_unwind(|| log_records(&path, "PIPELINE_REPORT "));
    assert!(broken.is_err());
}

fn value(text: &str, field: &str) -> String {
    text.split_whitespace()
        .find_map(|word| word.strip_prefix(field))
        .unwrap()
        .trim_end_matches(';')
        .to_owned()
}
struct Daemon {
    child: Child,
    state: PathBuf,
    log: PathBuf,
}
impl Daemon {
    fn start(state: &Path) -> Self {
        Self::launch(state, Command::new(BIN))
    }
    fn launch(state: &Path, mut process: Command) -> Self {
        process.arg("daemon");
        Self::launch_with_arguments(state, process)
    }
    fn launch_with_arguments(state: &Path, mut process: Command) -> Self {
        #[cfg(feature = "test-backend")]
        process
            .env("STARLINGS_TEST_CLIENT_GATE_TRACE", "1")
            .env("STARLINGS_TEST_REGISTRY_TRACE", "1")
            .env("STARLINGS_TEST_GENERATION_GATE_TRACE", "1");
        let log = state.join("test-daemon.log");
        let out = fs::File::create(&log).unwrap();
        let child = process
            .arg("--state-dir")
            .arg(state)
            .stdout(out.try_clone().unwrap())
            .stderr(out)
            .spawn()
            .unwrap();
        let mut daemon = Self {
            child,
            state: state.into(),
            log,
        };
        let start = Instant::now();
        loop {
            let text = log_text(&daemon.log);
            if state.join("admin.cap").exists()
                && command(state, &["cluster", "status"]).status.success()
            {
                break;
            }
            assert!(daemon.child.try_wait().unwrap().is_none(), "{text}");
            assert!(
                start.elapsed() < Duration::from_secs(8),
                "daemon readiness timed out"
            );
            thread::sleep(Duration::from_millis(20));
        }
        daemon
    }
    fn admin(&self, args: &[&str]) -> String {
        // Stay below the intentional 8 admissions/second local bucket; mutations are never retried.
        thread::sleep(Duration::from_millis(220));
        ok(&self.state, args)
    }
    #[cfg(feature = "test-backend")]
    fn observe(&self, args: &[&str]) -> String {
        thread::sleep(Duration::from_millis(220));
        self.query(args)
    }
    #[cfg(feature = "test-backend")]
    fn query(&self, args: &[&str]) -> String {
        let request = match args {
            ["cluster", kind @ ("status" | "service")] => serde_json::json!({"command": kind}),
            ["cluster", "resources", node] => {
                let node: starlings_protocol::NodeId = node.parse().unwrap();
                serde_json::json!({"command": "resources", "node": node})
            }
            _ => panic!("only read-only fixture observation is allowed: {args:?}"),
        };
        let reply: starlings_cli::AdminReply =
            starlings_security::admin_call(&self.state, &request).unwrap();
        assert!(reply.ok, "{}: {}", reply.code, reply.message);
        format!("{}: {}\n", reply.code, reply.message)
    }
    fn failure_context(&self) -> String {
        let reports = ["status", "service", "topology"].map(|command| {
            let reply: Result<starlings_cli::AdminReply, _> = starlings_security::admin_call(
                &self.state,
                &serde_json::json!({"command":command}),
            );
            (command, reply.map(|reply| (reply.code, reply.message)))
        });
        format!("reports={reports:?}; log={}", log_text(&self.log))
    }
    fn wait(&mut self) {
        let start = Instant::now();
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "{}", log_text(&self.log));
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(12),
                "shutdown timed out"
            );
            thread::sleep(Duration::from_millis(20));
        }
        assert!(!self.state.join("admin.cap").exists());
        #[cfg(unix)]
        assert!(!self.state.join("admin.sock").exists());
        assert!(self.state.join("config.json").exists());
    }
}
impl Drop for Daemon {
    fn drop(&mut self) {
        if thread::panicking() {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "DAEMON_FAILURE_CONTEXT {}",
                self.failure_context()
            );
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// #591: `invite`, `join` with an invitation file and `approve` refuse two releases. The
/// invitation names the coordinator's release and the join request the joiner's; `join` compares
/// the invitation's with its own and the coordinator compares the request's when it approves,
/// both named in each refusal. Same release: joined. An invitation of an older or a newer release:
/// refused by `join`. One with no release (made by an older program): refused as that. One whose
/// release was changed to the joiner's (another release than the coordinator's): `join` goes on,
/// and the coordinator refuses the request at its approval, naming both.
#[cfg(feature = "test-backend")]
#[test]
fn the_lower_level_commands_refuse_two_releases() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    let daemon = Daemon::start(&coordinator);
    let ours = env!("CARGO_PKG_VERSION");
    // (a CLI run as a program of `release`, where one is given)
    let run = |device: &Path, args: &[&str], release: Option<&str>| -> (bool, String) {
        let mut process = Command::new(BIN);
        process.arg("--state-dir").arg(device).args(args);
        match release {
            Some(r) => process.env("STARLINGS_TEST_RELEASE", r),
            None => process.env_remove("STARLINGS_TEST_RELEASE"),
        };
        let out = process.output().unwrap();
        (
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned()
                + &String::from_utf8_lossy(&out.stderr),
        )
    };
    let edit = |file: &Path, release: Option<&str>| {
        let mut v: serde_json::Value = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
        assert_eq!(
            v["release"], ours,
            "the invitation names the coordinator's release"
        );
        match release {
            Some(r) => v["release"] = r.into(),
            None => {
                v.as_object_mut().unwrap().remove("release");
            }
        }
        fs::write(file, serde_json::to_vec(&v).unwrap()).unwrap();
    };
    let enrolled = |name: &str, file_release: Option<Option<&str>>, joiner: Option<&str>| {
        let invite = coordinator.join(format!("invite-{name}.json"));
        invitation_once(&daemon.state, "worker", &invite);
        if let Some(release) = file_release {
            edit(&invite, release);
        }
        let device = root.join(name);
        let (prepared_ok, prepared) = run(
            &device,
            &["cluster", "prepare", invite.to_str().unwrap()],
            joiner,
        );
        assert!(prepared_ok, "{prepared}");
        let (node, fingerprint) = (value(&prepared, "node="), value(&prepared, "fingerprint="));
        daemon.admin(&["cluster", "approve", &node, &fingerprint]);
        run(
            &device,
            &["cluster", "join", invite.to_str().unwrap()],
            joiner,
        )
    };
    let (joined, said) = enrolled("same", None, None);
    assert!(joined, "{said}");
    for other in ["0.0.1", "99.0.0"] {
        let (joined, said) = enrolled(&format!("other-{other}"), Some(Some(other)), None);
        assert!(!joined, "{said}");
        assert!(
            said.contains(&format!(
                "this machine runs Glyd {ours} and the invitation's coordinator Glyd {other}"
            )),
            "{said}"
        );
    }
    let (joined, said) = enrolled("missing", Some(None), None);
    assert!(!joined, "{said}");
    assert!(
        said.contains(
            "the invitation's coordinator was made by an older glyd, which names no release"
        ),
        "{said}"
    );
    // The invitation's release changed to the joiner's: refused where the coordinator approves.
    let (joined, said) = enrolled("changed", Some(Some("99.0.0")), Some("99.0.0"));
    assert!(!joined, "{said}");
    let log = log_text(&daemon.log);
    assert!(
        log.contains(&format!(
            "this machine runs Glyd {ours} and the joining machine Glyd 99.0.0"
        )),
        "{log}"
    );
    assert!(log.contains("ENROLLMENT_REFUSED"), "{log}");
}

#[test]
fn real_processes_enroll_roles_drain_leave_restart_and_preserve_data() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    assert!(!command(&coordinator, &["cluster", "init"]).status.success());
    let identity = fs::read(coordinator.join("coordinator.json")).unwrap();
    fs::write(
        coordinator.join("cache/retained-model-data"),
        b"retained fixture bytes",
    )
    .unwrap();
    let mut daemon = Daemon::start(&coordinator);
    let duplicate = command(&coordinator, &["daemon"]);
    assert!(!duplicate.status.success());
    assert!(String::from_utf8_lossy(&duplicate.stderr).contains("PROFILE_IN_USE"));
    let ready = log_text(&daemon.log);
    let endpoint = value(&ready, "enrollment=");
    let slow = TcpStream::connect(&endpoint).unwrap();
    let start = Instant::now();
    assert!(
        daemon
            .admin(&["cluster", "status"])
            .contains("role=coordinator")
    );
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "idle network sender blocked local control"
    );
    drop(slow);
    let diagnostic = daemon.admin(&["cluster", "diagnostics"]);
    let bundle: serde_json::Value = serde_json::from_str(&diagnostic).unwrap();
    assert_eq!(bundle["daemon"]["status"], "available");
    assert_eq!(bundle["daemon"]["data"]["role"], "coordinator");
    assert_eq!(bundle["members"]["data"]["workers"], 0);
    assert_eq!(bundle["service"]["status"], "available");
    assert!(bundle["service"]["data"].is_null());
    assert_eq!(bundle["qualification"], "not_assessed");
    assert!(!diagnostic.contains(&endpoint));
    assert!(!diagnostic.contains(&value(&ready, "node=")));
    for role in ["worker", "client"] {
        let invite = coordinator.join(format!("invite-{role}.json"));
        invitation_once(&daemon.state, role, &invite);
        let device = root.join(role);
        assert!(
            !command(&device, &["cluster", "join", invite.to_str().unwrap()])
                .status
                .success()
        );
        let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
        let node = value(&prepared, "node=");
        let fingerprint = value(&prepared, "fingerprint=");
        if role == "worker" {
            daemon.admin(&["cluster", "approve", &node, &"0".repeat(64)]);
            assert!(
                !command(&device, &["cluster", "join", invite.to_str().unwrap()])
                    .status
                    .success()
            );
        }
        daemon.admin(&["cluster", "approve", &node, &fingerprint]);
        thread::sleep(Duration::from_millis(220));
        let joined = ok(&device, &["cluster", "join", invite.to_str().unwrap()]);
        assert!(joined.contains(&format!("role={role}")));
        assert_eq!(
            daemon
                .admin(&["cluster", "invite-status", invite.to_str().unwrap()])
                .trim(),
            "INVITATION_STATUS: active=false"
        );
        let saved = fs::read(device.join("identity.json")).unwrap();
        let mut local = Daemon::start(&device);
        let refused = command(
            &device,
            &["cluster", "invite-status", invite.to_str().unwrap()],
        );
        assert!(!refused.status.success());
        assert!(String::from_utf8_lossy(&refused.stderr).contains("COORDINATOR_REQUIRED"));
        assert!(
            local
                .admin(&["cluster", "status"])
                .contains("inference=unavailable")
        );
        assert!(
            !command(&device, &["cluster", "approve", &node, &fingerprint])
                .status
                .success()
        );
        local.admin(&["cluster", "leave"]);
        local.wait();
        assert_eq!(fs::read(device.join("identity.json")).unwrap(), saved);
        let left = command(&device, &["daemon"]);
        assert!(!left.status.success());
        assert!(String::from_utf8_lossy(&left.stderr).contains("LEFT_LOCAL"));
        daemon.admin(&["cluster", "revoke", &node]);
    }
    drain_once(&daemon);
    // The shared port remains available for authenticated drain/revocation heartbeats.
    assert!(TcpStream::connect(&endpoint).is_ok());
    let invite = coordinator.join("denied.json");
    assert!(
        !command(
            &coordinator,
            &["cluster", "invite", "worker", invite.to_str().unwrap()]
        )
        .status
        .success()
    );
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
    assert_eq!(
        fs::read(coordinator.join("coordinator.json")).unwrap(),
        identity
    );
    let mut restarted = Daemon::start(&coordinator);
    // Abrupt death leaves transient endpoints; exclusive restart must recover only those names.
    restarted.child.kill().unwrap();
    restarted.child.wait().unwrap();
    let mut recovered = Daemon::start(&coordinator);
    mutation_once(&recovered.state, &["cluster", "stop"]);
    recovered.wait();
    assert_eq!(
        fs::read(coordinator.join("coordinator.json")).unwrap(),
        identity
    );
    assert_eq!(
        fs::read(coordinator.join("cache/retained-model-data")).unwrap(),
        b"retained fixture bytes"
    );
}

#[test]
fn invalid_configuration_and_endpoint_collision_fail_without_deleting_data() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let state = root.join("invalid");
    assert!(
        !command(&state, &["cluster", "init", "--listen", "0.0.0.0:9741"])
            .status
            .success()
    );
    ok(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let config_path = state.join("config.json");
    let config = fs::read(&config_path).unwrap();
    // Preserve the protected inode/ACL while injecting an unknown field.
    let mut value: serde_json::Value = serde_json::from_slice(&config).unwrap();
    value["surprise"] = true.into();
    fs::write(&config_path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(!command(&state, &["daemon"]).status.success());
    fs::write(&config_path, &config).unwrap();
    #[cfg(unix)]
    {
        fs::write(state.join("admin.sock"), b"not a socket").unwrap();
        assert!(!command(&state, &["daemon"]).status.success());
        assert_eq!(fs::read(state.join("admin.sock")).unwrap(), b"not a socket");
        fs::remove_file(state.join("admin.sock")).unwrap();
    }
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut value: serde_json::Value = serde_json::from_slice(&config).unwrap();
    value["listen"] = listener.local_addr().unwrap().to_string().into();
    fs::write(&config_path, serde_json::to_vec(&value).unwrap()).unwrap();
    assert!(!command(&state, &["daemon"]).status.success());
    assert!(!state.join("admin.cap").exists());
    assert!(state.join("coordinator.json").exists());
}

#[cfg(unix)]
#[test]
fn termination_signal_uses_ordered_cleanup() {
    let temp = crate::private_tempdir().unwrap();
    let state = temp.path().canonicalize().unwrap().join("signal");
    ok(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    for signal in ["-TERM", "-INT", "-HUP"] {
        let mut daemon = Daemon::start(&state);
        assert!(
            Command::new("kill")
                .args([signal, &daemon.child.id().to_string()])
                .status()
                .unwrap()
                .success()
        );
        daemon.wait();
        assert!(!state.join("admin.cap").exists());
        assert!(state.join("coordinator.json").exists());
    }
    let mut detached = Command::new("sh");
    detached.args(["-c", "trap '' HUP INT; exec \"$@\" 1>&-", "detached", BIN]);
    let mut daemon = Daemon::launch(&state, detached);
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
    assert!(!state.join("admin.cap").exists());
}

fn wait_status(daemon: &Daemon, expected: &str) -> String {
    let start = Instant::now();
    loop {
        let status = daemon.admin(&["cluster", "status"]);
        if status.contains(expected) {
            return status;
        }
        assert!(
            start.elapsed() < Duration::from_secs(9),
            "expected {expected}: {status}"
        );
        thread::sleep(Duration::from_millis(150));
    }
}

#[cfg(windows)]
#[test]
fn windows_console_events_preserve_ordered_cleanup() {
    use std::os::windows::process::CommandExt;
    let temp = crate::private_tempdir().unwrap();
    if std::env::var_os("STARLINGS_TEST_CONSOLE_READY").is_none() {
        let log = temp.path().join("console-launch.log");
        let output = fs::File::create(&log).unwrap();
        let mut launcher = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                include_str!("windows-console-launch.ps1"),
            ])
            .env(
                "STARLINGS_TEST_EXECUTABLE",
                std::env::current_exe().unwrap(),
            )
            .stdout(output.try_clone().unwrap())
            .stderr(output)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(75);
        loop {
            if let Some(status) = launcher.try_wait().unwrap() {
                assert!(status.success(), "{}", log_text(&log));
                return;
            }
            if Instant::now() >= deadline {
                launcher.kill().unwrap();
                launcher.wait().unwrap();
                panic!("console launcher timed out: {}", log_text(&log));
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
    let state = temp.path().canonicalize().unwrap().join("console");
    ok(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    for signal in [0, 1] {
        // Native CTRL_C and CTRL_BREAK, not process termination.
        let mut process = Command::new(BIN);
        process.creation_flags(0x00000010); // CREATE_NEW_CONSOLE isolates the test signal.
        let mut daemon = Daemon::launch(&state, process);
        assert!(
            daemon
                .admin(&["cluster", "status"])
                .contains("registry=active")
        );
        let log = temp.path().join("console-helper.log");
        let output = fs::File::create(&log).unwrap();
        let mut helper = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                include_str!("windows-console.ps1"),
            ])
            .env("STARLINGS_TEST_STATE", &state)
            .env("STARLINGS_TEST_PID", daemon.child.id().to_string())
            .env("STARLINGS_TEST_SIGNAL", signal.to_string())
            .stdout(output.try_clone().unwrap())
            .stderr(output)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        let status = loop {
            if let Some(status) = helper.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                helper.kill().unwrap();
                helper.wait().unwrap();
                panic!("console helper exceeded deadline: {}", log_text(&log));
            }
            thread::sleep(Duration::from_millis(20));
        };
        assert!(status.success(), "{}", log_text(&log));
        eprintln!("waiting for ordered shutdown after native console signal {signal}");
        daemon.wait();
        assert!(!state.join("admin.cap").exists());
        assert!(state.join("coordinator.json").exists());
    }
}
fn wait_node(daemon: &Daemon, node: &str, status: &str) {
    let start = Instant::now();
    loop {
        let reply = daemon.admin(&["cluster", "nodes"]);
        let records: serde_json::Value =
            serde_json::from_str(reply.trim().strip_prefix("NODES: ").unwrap()).unwrap();
        if let Some(record) = records
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["node"] == node && r["status"] == status)
        {
            assert_eq!(
                record["schedulable"], false,
                "host-memory observation does not install a qualified backend"
            );
            assert_eq!(record["fresh_links"], 0);
            return;
        }
        assert!(
            start.elapsed() < Duration::from_secs(9),
            "expected {node} {status}: {reply}"
        );
        thread::sleep(Duration::from_millis(150));
    }
}
/// What a coordinator says of a machine, each a process of its own, whose program is stopped for a
/// while (busy: it is waited for longer, and is there again at once), killed (its system closed
/// the connection), started again (back once it has stayed) and ended in order (it said so); and
/// of a machine that was there all the time while the coordinator itself stood still.
#[cfg(unix)]
#[test]
fn a_busy_a_killed_and_a_stopped_machine_are_told_apart_and_a_standstill_blames_nobody() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let (coordinator, device) = (root.join("coordinator"), root.join("worker"));
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    let mut command = Command::new(BIN);
    // (14 s for a machine that is away, 24 for a busy one)
    command.env("STARLINGS_TEST_REPLAN_SECONDS", "8");
    let daemon = Daemon::launch(&coordinator, command);
    let invite = coordinator.join("worker.json");
    invitation_once(&daemon.state, "worker", &invite);
    let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
    let node = value(&prepared, "node=");
    let fingerprint = value(&prepared, "fingerprint=");
    daemon.admin(&["cluster", "approve", &node, &fingerprint]);
    ok(&device, &["cluster", "join", invite.to_str().unwrap()]);
    let presence = || -> starlings_security::Presence {
        let reply = daemon.admin(&["cluster", "nodes"]);
        let nodes: serde_json::Value =
            serde_json::from_str(reply.trim().strip_prefix("NODES: ").unwrap()).unwrap();
        serde_json::from_value(nodes[0]["presence"].clone()).unwrap()
    };
    // (`state why` within `most` seconds, and how long it took)
    let becomes = |state: &str, most: u64| {
        let began = Instant::now();
        loop {
            let p = presence();
            let why = p.why.map(|w| format!(" {w:?}")).unwrap_or_default();
            let now = format!("{:?}{why}", p.state).to_lowercase();
            if now == state {
                return began.elapsed().as_secs();
            }
            let waited = began.elapsed();
            assert!(waited < Duration::from_secs(most), "{state}, not {now}");
        }
    };
    let signal = |name: &str, child: &Child| {
        let sent = Command::new("kill")
            .args([name, &child.id().to_string()])
            .status();
        assert!(sent.unwrap().success());
    };
    becomes("quiet unheard", 5);
    let worker = Daemon::start(&device);
    becomes("here", 20);

    signal("-STOP", &worker.child);
    becomes("quiet busy", 12);
    // (another program that is not heard is gone by now)
    thread::sleep(Duration::from_secs(9));
    becomes("quiet busy", 1);
    signal("-CONT", &worker.child);
    becomes("here", 10);
    // (long enough for that to be forgotten)
    thread::sleep(Duration::from_secs(9));

    signal("-KILL", &worker.child);
    drop(worker);
    becomes("quiet ended", 12);
    becomes("gone ended", 15);
    let mut worker = Daemon::start(&device);
    becomes("returning", 10);
    becomes("here", 20);

    // The coordinator stands still for longer than any machine may be silent.
    signal("-STOP", &daemon.child);
    thread::sleep(Duration::from_secs(12));
    signal("-CONT", &daemon.child);
    let began = Instant::now();
    while began.elapsed() < Duration::from_secs(5) {
        let p = presence();
        assert_eq!(p.state, starlings_security::PresenceState::Here, "{p:?}");
    }

    signal("-TERM", &worker.child);
    worker.wait();
    becomes("quiet left", 5);
    becomes("gone left", 20);
}
#[test]
fn registry_process_restart_partition_drain_and_revocation() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    let device = root.join("worker");
    ok(
        &coordinator,
        &[
            "cluster",
            "init",
            "--listen",
            "127.0.0.1:0",
            "--listen",
            "[::1]:0",
        ],
    );
    let mut daemon = Daemon::start(&coordinator);
    let invite = coordinator.join("worker.json");
    invitation_once(&daemon.state, "worker", &invite);
    let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
    let node = value(&prepared, "node=");
    daemon.admin(&[
        "cluster",
        "approve",
        &node,
        &value(&prepared, "fingerprint="),
    ]);
    ok(&device, &["cluster", "join", invite.to_str().unwrap()]);
    wait_node(&daemon, &node, "offline");
    let mut worker = Daemon::start(&device);
    let initial = wait_status(&worker, "registry=online");
    assert_eq!(value(&initial, "epoch="), "1");
    wait_node(&daemon, &node, "online");
    let resource = daemon.admin(&["cluster", "resources", &node]);
    let view: serde_json::Value =
        serde_json::from_str(resource.trim().strip_prefix("RESOURCES: ").unwrap()).unwrap();
    assert!(view["age_ms"].as_u64().unwrap() < 5000);
    let capabilities = &view["sample"]["capabilities"];
    assert_eq!(capabilities["node_id"], node);
    assert_eq!(capabilities["fixture"], false);
    assert_eq!(capabilities["state"], "unavailable");
    assert_eq!(capabilities["backends"].as_array().unwrap().len(), 0);
    assert_eq!(capabilities["memory_pools"].as_array().unwrap().len(), 1);
    let pool = &capabilities["memory_pools"][0];
    assert!(
        pool["total_bytes"]
            .as_str()
            .unwrap()
            .parse::<u64>()
            .unwrap()
            > 0
    );
    assert!(
        pool["available_bytes"]
            .as_str()
            .unwrap()
            .parse::<u64>()
            .unwrap()
            <= pool["total_bytes"]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap()
    );
    // Keep both anonymous TLS buckets occupied through worker/coordinator restart,
    // status, drain, revoke and stop. The same source IP also carries legitimate traffic.
    use std::{
        io::Write,
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        },
    };
    struct Flood(Arc<AtomicBool>, Option<thread::JoinHandle<()>>);
    impl Drop for Flood {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
            self.1.take().unwrap().join().unwrap();
        }
    }
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(coordinator.join("config.json")).unwrap()).unwrap();
    let addresses: Vec<std::net::SocketAddr> = [
        saved["listen"].as_str().unwrap(),
        saved["additional_listen"][0].as_str().unwrap(),
    ]
    .into_iter()
    .map(|s| s.parse().unwrap())
    .collect();
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = stopped.clone();
    let _flood = Flood(
        stopped,
        Some(thread::spawn(move || {
            let mut sockets = Vec::new();
            while !flag.load(Ordering::Relaxed) {
                sockets
                    .retain(|(_, at): &(TcpStream, Instant)| at.elapsed() < Duration::from_secs(4));
                for address in &addresses {
                    if let Ok(mut socket) =
                        TcpStream::connect_timeout(address, Duration::from_millis(100))
                    {
                        socket
                            .set_write_timeout(Some(Duration::from_millis(100)))
                            .unwrap();
                        if socket.write_all(&[22]).is_ok() {
                            sockets.push((socket, Instant::now()));
                        }
                    }
                }
                thread::sleep(Duration::from_millis(150));
            }
        })),
    );
    // (the flood's connections are enrolment handshakes: each client's share of their budget fills)
    let start = Instant::now();
    while value(&daemon.admin(&["cluster", "status"]), "enrolments=")
        .parse::<usize>()
        .unwrap()
        < 2
    {
        assert!(
            start.elapsed() < Duration::from_secs(9),
            "the flood did not fill the enrolment shares"
        );
        thread::sleep(Duration::from_millis(150));
    }
    worker.child.kill().unwrap();
    worker.child.wait().unwrap();
    let mut worker = Daemon::start(&device);
    let restarted = wait_status(&worker, "registry=online");
    // (nothing was given in the first epoch: the worker's new program comes into it)
    assert_eq!(value(&restarted, "epoch="), "1");
    assert!(daemon.admin(&["cluster", "status"]).contains("epoch=1"));
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
    wait_status(&worker, "registry=offline");
    let mut daemon = Daemon::start(&coordinator);
    assert!(daemon.admin(&["cluster", "status"]).contains("epoch=2"));
    let rejoined = wait_status(&worker, "registry=online");
    assert_eq!(value(&rejoined, "epoch="), "2");
    wait_node(&daemon, &node, "online");
    drain_once(&worker);
    wait_node(&daemon, &node, "draining");
    daemon.admin(&["cluster", "revoke", &node]);
    wait_status(&worker, "registry=revoked");
    wait_node(&daemon, &node, "revoked");
    mutation_once(&worker.state, &["cluster", "stop"]);
    worker.wait();
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
    assert!(device.join("identity.json").exists());
    assert!(device.join("registry-fence.json").exists());
}

#[test]
fn multiple_listeners_explicit_routes_and_topology_work_without_multicast() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let state = root.join("coordinator");
    ok(
        &state,
        &[
            "cluster",
            "init",
            "--listen",
            "127.0.0.1:0",
            "--listen",
            "127.0.0.1:0",
        ],
    );
    let mut coordinator = Daemon::start(&state);
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(state.join("config.json")).unwrap()).unwrap();
    let a = saved["listen"].as_str().unwrap().to_owned();
    let b = saved["additional_listen"][0].as_str().unwrap().to_owned();
    let topology = coordinator.admin(&["cluster", "topology"]);
    let record: serde_json::Value =
        serde_json::from_str(topology.trim().strip_prefix("TOPOLOGY: ").unwrap()).unwrap();
    assert_eq!(record["listeners"], serde_json::json!([a, b]));
    assert!(record["mdns_interface"].is_null());
    assert_eq!(record["reverse_reachability"], "unknown");
    assert_eq!(record["discovery_confers_trust"], false);
    let invite = state.join("invite.json");
    assert!(
        !command(
            &state,
            &[
                "cluster",
                "invite",
                "worker",
                invite.to_str().unwrap(),
                "--via",
                "127.0.0.1:1"
            ]
        )
        .status
        .success()
    );
    coordinator.admin(&[
        "cluster",
        "invite",
        "worker",
        invite.to_str().unwrap(),
        "--via",
        &b,
    ]);
    let device = root.join("worker");
    let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
    coordinator.admin(&[
        "cluster",
        "approve",
        &value(&prepared, "node="),
        &value(&prepared, "fingerprint="),
    ]);
    // Explicit alternate enrollment address keeps the invitation's trust.
    ok(
        &device,
        &["cluster", "join", invite.to_str().unwrap(), "--via", &a],
    );
    assert!(
        !command(&device, &["cluster", "routes", "8.8.8.8:9741"])
            .status
            .success()
    );
    let unused = TcpListener::bind("127.0.0.1:0").unwrap();
    let unavailable = unused.local_addr().unwrap().to_string();
    drop(unused);
    ok(
        &device,
        &[
            "cluster",
            "routes",
            &unavailable,
            &b,
            "--source",
            "127.0.0.1:0",
        ],
    );
    let mut worker = Daemon::start(&device);
    wait_status(&worker, "registry=online");
    let topology = worker.admin(&["cluster", "topology"]);
    let record: serde_json::Value =
        serde_json::from_str(topology.trim().strip_prefix("TOPOLOGY: ").unwrap()).unwrap();
    assert_eq!(record["routes"][0]["authenticated"], false);
    assert_eq!(record["routes"][1]["authenticated"], true);
    assert_eq!(record["routes"][1]["destination"], b);
    assert!(record["routes"][1]["selected_interface"]["name"].is_string());
    assert!(
        !command(&device, &["cluster", "routes", &a])
            .status
            .success(),
        "running configuration must be locked"
    );
    mutation_once(&worker.state, &["cluster", "stop"]);
    worker.wait();
    mutation_once(&coordinator.state, &["cluster", "stop"]);
    coordinator.wait();
}

#[test]
fn offline_leave_and_global_option_forms_preserve_identity() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    let mut daemon = Daemon::start(&coordinator);
    let invite = coordinator.join("invite.json");
    invitation_once(&daemon.state, "client", &invite);
    let state = root.join("offline");
    let prepared = ok(&state, &["cluster", "prepare", invite.to_str().unwrap()]);
    daemon.admin(&[
        "cluster",
        "approve",
        &value(&prepared, "node="),
        &value(&prepared, "fingerprint="),
    ]);
    ok(&state, &["cluster", "join", invite.to_str().unwrap()]);
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
    let identity = fs::read(state.join("identity.json")).unwrap();
    let left = Command::new(BIN)
        .args(["cluster", "leave"])
        .arg(format!("--state-dir={}", state.display()))
        .output()
        .unwrap();
    assert!(
        left.status.success(),
        "{}",
        String::from_utf8_lossy(&left.stderr)
    );
    assert!(String::from_utf8_lossy(&left.stdout).contains("LEFT_LOCAL"));
    assert_eq!(fs::read(state.join("identity.json")).unwrap(), identity);
    let missing = temp.path().join("mistyped");
    let error = command(&missing, &["daemon"]);
    assert!(String::from_utf8_lossy(&error.stderr).contains("STATE_DIR_NOT_FOUND"));
    assert!(!missing.exists());
}

#[test]
fn resets_busy_database_and_broken_stdout_do_not_stop_the_daemon() {
    let temp = crate::private_tempdir().unwrap();
    let state = temp.path().canonicalize().unwrap().join("resilience");
    ok(&state, &["cluster", "init", "--listen", "127.0.0.1:0"]);
    let log = state.join("test-daemon.log");
    let mut child = Command::new(BIN)
        .arg("--state-dir")
        .arg(&state)
        .arg("daemon")
        .stdout(std::process::Stdio::piped())
        .stderr(fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    // An actual broken pipe survives process startup; a closed descriptor may be reopened as /dev/null.
    drop(child.stdout.take());
    let mut daemon = Daemon {
        child,
        state: state.clone(),
        log,
    };
    let start = Instant::now();
    while !command(&state, &["cluster", "status"]).status.success() {
        assert!(daemon.child.try_wait().unwrap().is_none());
        assert!(start.elapsed() < Duration::from_secs(8));
        thread::sleep(Duration::from_millis(50));
    }
    let status = daemon.admin(&["cluster", "status"]);
    let endpoint = value(&status, "enrollment=");
    for _ in 0..64 {
        let socket = TcpStream::connect(&endpoint).unwrap();
        socket2::SockRef::from(&socket)
            .set_linger(Some(Duration::ZERO))
            .unwrap();
        drop(socket);
        thread::sleep(Duration::from_millis(5));
    }
    let db = rusqlite::Connection::open(state.join("enrollment.sqlite")).unwrap();
    db.execute_batch("BEGIN EXCLUSIVE").unwrap();
    thread::sleep(Duration::from_millis(2500));
    assert!(
        daemon.child.try_wait().unwrap().is_none(),
        "busy database stopped daemon"
    );
    db.execute_batch("ROLLBACK").unwrap();
    assert!(
        daemon
            .admin(&["cluster", "status"])
            .contains("role=coordinator")
    );
    mutation_once(&daemon.state, &["cluster", "stop"]);
    daemon.wait();
}

#[cfg(feature = "test-backend")]
#[test]
fn catalog_service_survives_failure_and_retains_pins_on_drain_and_restart() {
    use starlings_adapters::service::{ServiceConfig, executable_digest};
    use starlings_protocol::{FixtureMode, ModelManifest, decode, encode};
    use starlings_security::{
        PrivateDir,
        catalog::{Catalog, seal},
    };
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    let mut authority = Daemon::start(&coordinator);
    for mode in [
        "normal",
        "startup-crash",
        "unapproved",
        "wrong-path",
        "wrong-profile",
        "wrong-executable",
        "registry-loss",
    ] {
        let device = root.join(mode);
        let invite = coordinator.join(format!("invite-{mode}.json"));
        invitation_once(&authority.state, "worker", &invite);
        let prepared = ok(&device, &["cluster", "prepare", invite.to_str().unwrap()]);
        authority.admin(&[
            "cluster",
            "approve",
            &value(&prepared, "node="),
            &value(&prepared, "fingerprint="),
        ]);
        thread::sleep(Duration::from_millis(220));
        ok(&device, &["cluster", "join", invite.to_str().unwrap()]);
        let source = PrivateDir::ensure(device.join("source")).unwrap();
        let mut draft: ModelManifest = decode(
            include_bytes!("../../../examples/model-manifest.json"),
            FixtureMode::Simulation,
        )
        .unwrap();
        draft.fixture = false;
        draft.source.revision = "a".repeat(40);
        for asset in &mut draft.assets {
            source
                .write_atomic_durable(&asset.path, asset.path.as_bytes())
                .unwrap();
            asset.size_bytes.0 = asset.path.len() as u64;
        }
        let manifest = seal(&serde_json::to_vec(&draft).unwrap(), &source).unwrap();
        drop(source);
        let cache = device.join("cache/models");
        let mut catalog = Catalog::open(&cache).unwrap();
        catalog
            .register(&encode(&manifest, FixtureMode::Reject).unwrap())
            .unwrap();
        catalog.approve(&manifest.manifest_digest, false).unwrap();
        catalog
            .import_directory(&manifest.manifest_digest, &device.join("source"))
            .unwrap();
        let weight = catalog
            .asset_path(&manifest.manifest_digest, "weights.safetensors")
            .unwrap();
        drop(catalog);
        let executable = PathBuf::from(BIN).canonicalize().unwrap();
        let mut config = ServiceConfig {
            executable_sha256: executable_digest(&executable).unwrap(),
            executable,
            arguments: vec!["fixture-service".into(), weight.to_str().unwrap().into()],
            directory: root.clone(),
            environment: [("COMPUTE_FIXTURE_MODE".into(), mode.into())].into(),
            key_environment: "COMPUTE_FIXTURE_KEY".into(),
            endpoint: "127.0.0.1:1".parse().unwrap(),
            backend_version: "synthetic-v1".into(),
            properties: None,
            api: Default::default(),
            glyd_identity: None,
            manifest_digest: manifest.manifest_digest.clone(),
            execution_profile: manifest.execution_profile.clone(),
            backend_model: "synthetic-backend".into(),
            reasoning_content: false,
            request_timeout_ms: 1000,
        };
        if let Some(root) = std::env::var_os("SystemRoot") {
            config
                .environment
                .insert("SYSTEMROOT".into(), root.to_string_lossy().into_owned());
        }
        if mode == "wrong-path" {
            config.arguments[1] = device
                .join("source/weights.safetensors")
                .to_str()
                .unwrap()
                .into();
        }
        if mode == "wrong-profile" {
            config.execution_profile = "another-profile".into();
        }
        if matches!(mode, "normal" | "registry-loss") {
            config.properties = Some(starlings_adapters::service::ExpectedProperties {
                build_info: "synthetic-v1".into(),
                context_tokens: 512,
            });
        }
        if matches!(mode, "wrong-path" | "wrong-profile" | "wrong-executable") {
            // Wrong bindings refuse first; a valid binding still requires the digest check.
            config.executable_sha256 = "0".repeat(64).try_into().unwrap();
        }
        let approved = if mode == "unapproved" {
            "0".repeat(64)
        } else {
            config.digest().unwrap().as_str().into()
        };
        let directory = PrivateDir::open(&device).unwrap();
        directory
            .write_atomic_durable("service.json", &serde_json::to_vec(&config).unwrap())
            .unwrap();
        let start = || {
            // State-directory normalization preserves the service option order.
            let mut process = Command::new(BIN);
            process
                .args(["daemon", "--service"])
                .arg(device.join("service.json"))
                .args(["--approve", &approved]);
            Daemon::launch_with_arguments(&device, process)
        };
        let mut worker = start();
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut observed = loop {
            let value = worker.admin(&["cluster", "service"]);
            let report: serde_json::Value =
                serde_json::from_str(value.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
            if report["state"] == "ready_unqualified" || report["state"] == "failed_pins_retained" {
                break report;
            }
            assert!(
                Instant::now() < deadline,
                "{mode}: service stalled: {report}"
            );
        };
        assert_eq!(observed["inference_qualified"], false);
        assert_eq!(observed["fixture"], true);
        if mode == "registry-loss" {
            assert_eq!(observed["state"], "ready_unqualified");
            mutation_once(
                &authority.state,
                &["cluster", "revoke", &value(&prepared, "node=")],
            );
            let deadline = Instant::now() + Duration::from_secs(8);
            observed = loop {
                let text = worker.admin(&["cluster", "service"]);
                let report: serde_json::Value =
                    serde_json::from_str(text.strip_prefix("SERVICE: ").unwrap().trim()).unwrap();
                if report["state"] == "failed_pins_retained"
                    || report["state"] == "stopped_pins_retained"
                {
                    break report;
                }
                assert!(
                    Instant::now() < deadline,
                    "warm registry loss not observed: {report}"
                );
            };
            assert_eq!(observed["error"], "REGISTRY_LOST", "{observed}");
            assert_eq!(observed["registry_failure"], "revoked", "{observed}");
            assert_eq!(observed["cleanup_proven"], false);
        }
        if mode == "startup-crash" {
            assert!(
                observed["startup_error"]
                    .as_str()
                    .is_some_and(|error| error.starts_with("BACKEND_")),
                "startup reason must survive cleanup reporting: {observed}"
            );
        }
        let expected = match mode {
            "unapproved" | "wrong-executable" => Some("Unapproved"),
            "wrong-path" => Some("SERVICE_WEIGHTS_NOT_BOUND"),
            "wrong-profile" => Some("SERVICE_PROFILE_MISMATCH"),
            _ => None,
        };
        if let Some(expected) = expected {
            assert!(
                observed["error"].as_str().unwrap().contains(expected),
                "{observed}"
            );
            assert!(observed["pin"].is_null());
            assert_eq!(
                observed["startup_phase"],
                match mode {
                    "unapproved" => "configuration_approval",
                    "wrong-path" => "asset_binding",
                    "wrong-profile" => "profile_binding",
                    "wrong-executable" => "executable_digest",
                    _ => unreachable!(),
                }
            );
        }
        assert!(
            worker
                .admin(&["cluster", "status"])
                .contains("inference=unavailable")
        );
        if mode == "normal" {
            assert_eq!(observed["state"], "ready_unqualified");
            assert_eq!(observed["backend_version_declared"], "synthetic-v1");
            assert_eq!(
                observed["execution_profile_declared"],
                manifest.execution_profile
            );
            assert_eq!(observed["startup_properties"]["build_info"], "synthetic-v1");
            assert_eq!(observed["startup_properties"]["context_tokens"], 512);
            assert!(!observed["inference_qualified"].as_bool().unwrap());
            assert!(!observed.to_string().contains("not-retained"));
            assert!(
                Catalog::open(&cache).is_err(),
                "active service must retain exclusive catalog ownership"
            );
            drain_once(&worker);
            let deadline = Instant::now() + Duration::from_secs(8);
            loop {
                let state = worker.admin(&["cluster", "service"]);
                if state.contains("stopped_pins_retained") || state.contains("failed_pins_retained")
                {
                    break;
                }
                assert!(Instant::now() < deadline, "drain stalled: {state}");
            }
        } else {
            assert_eq!(observed["state"], "failed_pins_retained");
        }
        mutation_once(&worker.state, &["cluster", "stop"]);
        worker.wait();
        let mut catalog = Catalog::open(&cache).unwrap();
        if matches!(mode, "normal" | "startup-crash" | "registry-loss") {
            assert!(catalog.ensure_no_service().is_err());
            assert_eq!(catalog.gc().unwrap(), 0);
            assert!(weight.exists());
            drop(catalog);
            if mode == "registry-loss" {
                // Revocation prevents registry admission before any catalog restart check.
                continue;
            }
            let mut restarted = start();
            let deadline = Instant::now() + Duration::from_secs(8);
            loop {
                let state = restarted.admin(&["cluster", "service"]);
                if state.contains("SERVICE_CLEANUP_REQUIRED") {
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "restart not quarantined: {state}"
                );
            }
            mutation_once(&restarted.state, &["cluster", "stop"]);
            restarted.wait();
        } else {
            catalog.ensure_no_service().unwrap();
            assert_eq!(catalog.gc().unwrap(), manifest.assets.len() as u64);
        }
    }
    mutation_once(&authority.state, &["cluster", "stop"]);
    authority.wait();
}

/// The ports `up` and `join` of up to five machines use from their base: every machine's own, and
/// its data ports, one a session (`up::data_port`).
#[cfg(all(feature = "test-backend", unix))]
const UP_PORTS: u32 = 100 + 5 * 16;
/// ... and those of two machines that run one model more, whose data ports come after eight
/// machines' of the first.
#[cfg(feature = "test-backend")]
const BESIDE_PORTS: u32 = 100 + (8 + 2) * 16;
/// Loopback ports for daemons to listen on, chosen now and bound many seconds later. Nothing
/// holds a port in between, so it must come from where no one else allocates: the range sits
/// below every OS default for ephemeral ports (Linux 32768, macOS and Windows 49152), and each
/// test binary takes a block of it of its own. A binary claims its block by holding the block's
/// first port for as long as it runs, so binaries running at the same time (CI jobs side by side
/// on one machine) never hand out the same port; within the block, ports go out in turn. Returns
/// the first of `count` consecutive ports that are all free now.
#[cfg(feature = "test-backend")]
fn test_ports(count: u32) -> u16 {
    use std::sync::{
        OnceLock,
        atomic::{AtomicU32, Ordering},
    };
    const FIRST: u32 = 12_000;
    const BLOCK: u32 = 2_000;
    const BLOCKS: u32 = 10; // 12000..32000
    const MOST: u32 = BESIDE_PORTS;
    assert!((1..=MOST).contains(&count));
    static CLAIM: OnceLock<(u32, TcpListener)> = OnceLock::new();
    static NEXT: AtomicU32 = AtomicU32::new(0);
    // Every block held by other test processes (more of them at once than BLOCKS, on a shared
    // machine): this one waits for a block to be given back, for up to 20 minutes, rather than
    // failing at once. A first loop of a test run 8 at once beside another loop of 8 failed 196
    // of 200 so in milliseconds, which is not the test's own outcome.
    let (block, _held) = CLAIM.get_or_init(|| {
        let start = std::process::id() % BLOCKS;
        let until = std::time::Instant::now() + Duration::from_secs(1200);
        loop {
            let claimed = (0..BLOCKS).map(|i| (start + i) % BLOCKS).find_map(|b| {
                TcpListener::bind(("127.0.0.1", (FIRST + b * BLOCK) as u16))
                    .ok()
                    .map(|claim| (b, claim))
            });
            match claimed {
                Some(claim) => break claim,
                None if std::time::Instant::now() < until => {
                    thread::sleep(Duration::from_millis(250 + u64::from(start) * 20))
                }
                None => {
                    panic!("every block of test ports was held by other processes for 20 minutes")
                }
            }
        }
    });
    for _ in 0..BLOCK {
        let first = FIRST
            + block * BLOCK
            + 1
            + NEXT.fetch_add(count, Ordering::Relaxed) % (BLOCK - 1 - MOST);
        let free = (first..first + count)
            .map_while(|p| TcpListener::bind(("127.0.0.1", p as u16)).ok())
            .count();
        if free == count as usize {
            return first as u16;
        }
    }
    panic!("no free ports in this binary's block");
}

/// #1308: what `pipeline_cluster`'s plan has each stage hold for every session (6 GiB resident,
/// a 256 MiB state budget and a 512 MiB safety reserve), placed once for the stage; each request
/// reserves its 64 MiB scratch beside it.
#[cfg(feature = "test-backend")]
const STAGE_HELD: u64 = (6 << 30) + (256 << 20) + (512 << 20);

/// A loopback address for a stage to listen on (see `test_ports`).
#[cfg(feature = "test-backend")]
fn stage_port() -> std::net::SocketAddr {
    std::net::SocketAddr::from(([127, 0, 0, 1], test_ports(1)))
}

/// One stage route per layer range; the operator approves each stage's actual `describe`
/// (it loads nothing). Returns the routes, the model digest and the model's layer count.
#[cfg(feature = "test-backend")]
fn pipeline_stages(
    engine: &Path,
    model: &Path,
    environment: &std::collections::BTreeMap<String, String>,
    ranges: &[[u32; 2]],
    workload: (u32, u32, u32, u32),
) -> (
    Vec<starlings_cli::routes::StageRoute>,
    starlings_protocol::Digest,
    u32,
) {
    pipeline_stages_with(engine, model, environment, ranges, workload, 1)
}
/// As `pipeline_stages`, each stage serving `sessions` requests at once (GLY-190).
#[cfg(feature = "test-backend")]
fn pipeline_stages_with(
    engine: &Path,
    model: &Path,
    environment: &std::collections::BTreeMap<String, String>,
    ranges: &[[u32; 2]],
    (context, chunk, max_prompt, max_output): (u32, u32, u32, u32),
    sessions: u32,
) -> (
    Vec<starlings_cli::routes::StageRoute>,
    starlings_protocol::Digest,
    u32,
) {
    use starlings_adapters::partial::glyd;
    let model = if engine == PathBuf::from(BIN).canonicalize().unwrap() {
        let fixture = model.join("fixture-model");
        fs::create_dir_all(&fixture).unwrap();
        for (name, bytes) in [
            ("config.json", "{}"),
            ("tokenizer.json", "{}"),
            ("model.safetensors", "synthetic weights"),
        ] {
            // (a test of two models has given the second one weights of its own)
            if !fixture.join(name).exists() {
                fs::write(fixture.join(name), bytes).unwrap();
            }
        }
        fixture
    } else {
        model.to_path_buf()
    };
    let manifest = starlings_cli::model_files::digest(&model).unwrap();
    let build = starlings_adapters::service::executable_digest(engine).unwrap();
    let gpu = environment
        .get("GLYD_GPU_LIB")
        .map(|lib| starlings_adapters::service::executable_digest(Path::new(lib)).unwrap());
    let port = stage_port;
    let private = std::env::temp_dir().join("starlings-describe-engine");
    let mut descriptors = Vec::new();
    let stages = ranges
        .iter()
        .copied()
        .map(|layers| {
            let mut stage = starlings_cli::routes::StageRoute {
                version: starlings_protocol::Version,
                listen: port(),
                data_listen: port(),
                executable: engine.into(),
                executable_sha256: build.clone(),
                model: model.clone(),
                model_files_sha256: manifest.clone(),
                layers,
                context_tokens: context,
                chunk_tokens: chunk,
                max_prompt_tokens: max_prompt,
                max_output_tokens: max_output,
                descriptor: starlings_protocol::byte_digest(b"replaced below"),
                execution_profile: "glyd-range".into(),
                boundary_profile: "qwen35-residual-mlp-bf16".into(),
                backend_id: "glyd-rangeworker".into(),
                device_id: "cuda:0".into(),
                engine_bytes_limit: starlings_protocol::Decimal(15 << 30),
                // #1308: the plan stage's figure but its scratch (`pipeline_cluster`'s plan), held
                // once for the stage
                stage_bytes: starlings_protocol::Decimal(STAGE_HELD),
                environment: environment.clone(),
                gpu_library_sha256: gpu.clone(),
                // Room for drafted steps on the last stage (GLY-360).
                head_rows: starlings_protocol::MAX_DECODE_ROWS.min(chunk),
                sessions,
                more_data_listen: (1..sessions).map(|_| port()).collect(),
                // #200: STARLINGS_RANGE_LAYOUT, the level every stage loads (i6 kestrel, i5
                // linnet, i4 wren, mma or mma12 penguin); STARLINGS_RANGE_FP8_CODED=1, an FP8
                // release's matrices coded. The whole-model reference takes the same.
                layout: std::env::var("STARLINGS_RANGE_LAYOUT").unwrap_or_default(),
                fp8_coded: std::env::var("STARLINGS_RANGE_FP8_CODED").is_ok_and(|v| v == "1"),
                residual: std::env::var("STARLINGS_RANGE_BOUNDARY").is_ok_and(|v| v == "residual"),
                kept: None,
                plan: None,
                reach: vec![],
            };
            let (process, mut stdout, mut stdin) = glyd::RangeProcess::spawn(
                engine,
                &build,
                &stage.arguments(),
                environment,
                gpu.as_ref(),
                &private,
            )
            .unwrap();
            let d = glyd::describe(&mut stdout, &mut stdin).unwrap();
            process.stop();
            // (the engine says it loads the layout asked)
            if !stage.layout.is_empty() {
                assert_eq!(
                    d["model"]["weights"]["layout"],
                    stage.layout.as_str(),
                    "{d}"
                );
            }
            stage.descriptor = glyd::descriptor_digest(&d).unwrap();
            descriptors.push(d);
            stage
        })
        .collect();
    let layers = descriptors[0]["model"]["layers"].as_u64().unwrap() as u32;
    (stages, manifest, layers)
}

#[cfg(feature = "test-backend")]
struct PipelineCluster {
    _temp: tempfile::TempDir,
    authority: Daemon,
    workers: Vec<Daemon>,
    nodes: Vec<String>,
    token: starlings_security::ClientToken,
    manifest: starlings_protocol::Digest,
    address: String,
    /// Where the cluster's other machines ask the coordinator.
    members: std::net::SocketAddr,
    /// The coordinator's web UI (GLY-364): its address and this launch's secret.
    ui: (String, String),
}
/// A coordinator, two stage workers and a client, enrolled through the CLI. The coordinator
/// restarts with the pipeline route, then both stage daemons start and advertise.
#[cfg(feature = "test-backend")]
fn pipeline_cluster(
    stages: &[starlings_cli::routes::StageRoute],
    manifest: &starlings_protocol::Digest,
    layers: u32,
    lifetime_ms: u32,
    stop_tokens: Vec<u32>,
    link: Option<Duration>,
    draft_tokens: u32,
) -> PipelineCluster {
    use starlings_cli::routes::{PipelineFront, PipelineRoute, PipelineStage};
    use starlings_protocol::*;
    use starlings_security::{ClientToken, PrivateDir};
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let coordinator = root.join("coordinator");
    ok(
        &coordinator,
        &["cluster", "init", "--listen", "127.0.0.1:0"],
    );
    let mut authority = Daemon::start(&coordinator);
    let mut nodes = Vec::new();
    // one worker a stage, then the client (nodes[stages.len()])
    let names: Vec<(&str, String)> = (0..stages.len())
        .map(|i| ("worker", format!("stage{i}")))
        .chain([("client", "client".to_owned())])
        .collect();
    let client = stages.len();
    for (role, name) in &names {
        let (role, name) = (*role, name.as_str());
        let state = root.join(name);
        let invite = coordinator.join(format!("{name}.json"));
        invitation_once(&authority.state, role, &invite);
        let prepared = ok(&state, &["cluster", "prepare", invite.to_str().unwrap()]);
        let node = value(&prepared, "node=");
        authority.admin(&[
            "cluster",
            "approve",
            &node,
            &value(&prepared, "fingerprint="),
        ]);
        thread::sleep(Duration::from_millis(220));
        ok(&state, &["cluster", "join", invite.to_str().unwrap()]);
        nodes.push(node);
    }
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(coordinator.join("config.json")).unwrap()).unwrap();
    let files = PrivateDir::open(&coordinator).unwrap();
    let scoped: Vec<(&str, &str)> = std::iter::once((saved["node"].as_str().unwrap(), "control"))
        .chain(nodes.iter().map(|n| (n.as_str(), "infer")))
        .collect();
    for (node, action) in scoped {
        files
            .write_atomic_durable(
                "scopes.json",
                &serde_json::to_vec(&serde_json::json!([{"model": manifest, "action": action}]))
                    .unwrap(),
            )
            .unwrap();
        mutation_once(
            &authority.state,
            &[
                "cluster",
                "permissions",
                node,
                coordinator.join("scopes.json").to_str().unwrap(),
            ],
        );
    }
    let token_file = coordinator.join("token.json");
    mutation_once(
        &coordinator,
        &[
            "cluster",
            "token",
            &nodes[client],
            coordinator.join("scopes.json").to_str().unwrap(),
            "900",
            token_file.to_str().unwrap(),
        ],
    );
    observe_active(
        &coordinator,
        serde_json::json!({"command":"token_status","input":token_file}),
        "TOKEN_STATUS",
    );
    let token = ClientToken::load(&files, "token.json").unwrap();
    mutation_once(&coordinator, &["cluster", "stop"]);
    authority.wait();

    let mut plan: PlacementPlan = decode(
        include_bytes!("../../../examples/placement-plan.json"),
        FixtureMode::Simulation,
    )
    .unwrap();
    plan.fixture = false;
    plan.cluster_id = saved["cluster"].as_str().unwrap().parse().unwrap();
    plan.manifest_digest = manifest.clone();
    plan.execution_profile = "glyd-range".into();
    plan.boundary_profile = "qwen35-residual-mlp-bf16".into();
    plan.context_limit = BoundedU32::new(stages[0].context_tokens).unwrap();
    plan.model_layer_count = BoundedU32::new(layers).unwrap();
    // one plan stage a route stage (the example has two)
    let template = plan.stages[0].clone();
    plan.stages = (0..stages.len())
        .map(|i| {
            let mut stage = template.clone();
            stage.index = BoundedU32::new(i as u32).unwrap();
            stage.owns_embedding = i == 0;
            stage.owns_final_norm_and_head = i + 1 == stages.len();
            stage
        })
        .collect();
    for (i, stage) in plan.stages.iter_mut().enumerate() {
        stage.node_id = nodes[i].parse().unwrap();
        stage.device_id = "cuda:0".into();
        stage.memory_pool_id = "cuda:0".into();
        stage.backend_id = "glyd-rangeworker".into();
        stage.backend_build_digest = stages[i].executable_sha256.clone();
        stage.layer_start = BoundedU32::new(stages[i].layers[0]).unwrap();
        stage.layer_end_exclusive = BoundedU32::new(stages[i].layers[1]).unwrap();
        stage.resident_bytes = Decimal(6 << 30);
        stage.state_budget_bytes = Decimal(256 << 20);
        stage.scratch_budget_bytes = Decimal(64 << 20);
        stage.safety_reserve_bytes = Decimal(512 << 20);
    }
    plan.plan_digest =
        canonical_digest(&serde_json::to_value(&plan).unwrap(), "plan_digest").unwrap();
    let members = std::net::SocketAddr::from(([127, 0, 0, 1], test_ports(1)));
    let pipeline = PipelineRoute {
        version: Version,
        listen: "127.0.0.1:0".parse().unwrap(),
        members: Some(members),
        plan,
        stages: stages
            .iter()
            .map(|s| PipelineStage {
                endpoint: s.listen,
                data: link.map_or(s.data_listen, |one_way| delay_proxy(s.data_listen, one_way)),
                more_data: s
                    .more_data_listen
                    .iter()
                    .map(|&a| link.map_or(a, |one_way| delay_proxy(a, one_way)))
                    .collect(),
            })
            .collect(),
        chunk_tokens: stages[0].chunk_tokens,
        max_output_tokens: stages[0].max_output_tokens,
        lifetime_ms,
        stop_tokens,
        draft_tokens,
        stage_profiles: vec![],
        resume_seconds: 0,
        front: Some(PipelineFront {
            name: "stand-in".into(),
            level: "penguin".into(),
            words: byte_digest(b"what a machine reads of the model"),
            vocabulary: 64,
        }),
    };
    let launch = |state: &Path, flag: &str, record: serde_json::Value, more: &[&str]| {
        PrivateDir::open(state)
            .unwrap()
            .write_atomic_durable("launch.json", &serde_json::to_vec(&record).unwrap())
            .unwrap();
        let mut process = Command::new(BIN);
        process
            .env("STARLINGS_TEST_LOST_AT_THE_GRANTS", state.join("lost"))
            .args(["daemon", flag])
            .arg(state.join("launch.json"))
            .args(["--approve", content_hash(&record).unwrap().as_str()])
            .args(more);
        Daemon::launch_with_arguments(state, process)
    };
    // The coordinator also serves its web UI, whose chat acts as the client.
    let authority = launch(
        &coordinator,
        "--pipeline",
        serde_json::to_value(&pipeline).unwrap(),
        &["--ui", "127.0.0.1:0", "--ui-client", &nodes[client]],
    );
    let workers: Vec<Daemon> = stages
        .iter()
        .enumerate()
        .map(|(i, stage)| {
            launch(
                &root.join(format!("stage{i}")),
                "--stage",
                serde_json::to_value(stage).unwrap(),
                &[],
            )
        })
        .collect();
    for (worker, node) in workers.iter().zip(&nodes) {
        let deadline = Instant::now() + Duration::from_secs(120);
        while stage_state(worker)["state"] != "ready" {
            assert!(
                Instant::now() < deadline,
                "stage not ready: {}",
                stage_state(worker)
            );
            thread::sleep(Duration::from_millis(500));
        }
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            let view = authority.admin(&["cluster", "resources", node]);
            let view: serde_json::Value =
                serde_json::from_str(view.strip_prefix("RESOURCES: ").unwrap().trim()).unwrap();
            if view["sample"]["capabilities"]["state"] == "ready" {
                break;
            }
            assert!(Instant::now() < deadline, "no ready sample: {view}");
        }
    }
    let address = value(&authority.admin(&["cluster", "status"]), "inference=");
    let ui = log_text(&authority.log)
        .lines()
        .find_map(|l| l.strip_prefix("UI_READY: http://"))
        .and_then(|l| l.split_once("/#k="))
        .map(|(address, key)| (address.to_owned(), key.to_owned()))
        .expect("UI_READY line");
    PipelineCluster {
        _temp: temp,
        authority,
        workers,
        nodes,
        token,
        manifest: manifest.clone(),
        address,
        members,
        ui,
    }
}
/// A TCP relay to `target` that holds every byte for `one_way` in each direction: a link with
/// that latency (and no bandwidth limit) for the stages' data connections.
#[cfg(feature = "test-backend")]
fn delay_proxy(target: std::net::SocketAddr, one_way: Duration) -> std::net::SocketAddr {
    use std::io::Write;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    thread::spawn(move || {
        for client in listener.incoming() {
            let (Ok(client), Ok(server)) = (client, TcpStream::connect(target)) else {
                continue;
            };
            for socket in [&client, &server] {
                socket.set_nodelay(true).unwrap();
            }
            let pairs = [
                (client.try_clone().unwrap(), server.try_clone().unwrap()),
                (server, client),
            ];
            for (mut from, mut to) in pairs {
                let (queue, queued) = std::sync::mpsc::channel::<(Instant, Vec<u8>)>();
                thread::spawn(move || {
                    let mut buffer = vec![0; 64 << 10];
                    while let Ok(n @ 1..) = from.read(&mut buffer) {
                        if queue
                            .send((Instant::now() + one_way, buffer[..n].to_vec()))
                            .is_err()
                        {
                            break;
                        }
                    }
                });
                thread::spawn(move || {
                    for (due, bytes) in queued {
                        thread::sleep(due.saturating_duration_since(Instant::now()));
                        if to.write_all(&bytes).is_err() {
                            break;
                        }
                    }
                    let _ = to.shutdown(std::net::Shutdown::Write);
                });
            }
        }
    });
    address
}
/// STARLINGS_RANGE_LINK_MS: a round trip added to the stages' data connections (for the
/// real-engine pipeline test, Unix only).
#[cfg(all(feature = "test-backend", unix))]
fn link_delay() -> Option<Duration> {
    let ms: u64 = std::env::var("STARLINGS_RANGE_LINK_MS")
        .ok()?
        .parse()
        .unwrap();
    Some(Duration::from_micros(ms * 500))
}
#[cfg(feature = "test-backend")]
fn stage_state(worker: &Daemon) -> serde_json::Value {
    let reply = worker.admin(&["cluster", "service"]);
    serde_json::from_str(reply.strip_prefix("SERVICE: ").unwrap().trim()).unwrap()
}
#[cfg(feature = "test-backend")]
impl PipelineCluster {
    /// One chat request of one user message; the whole reply (headers and body) and its time.
    fn chat(
        &self,
        text: &str,
        max_tokens: u32,
        sampling: (f64, f64, u32),
        stream: bool,
    ) -> (String, Duration) {
        let messages = serde_json::json!([{"role": "user", "content": text}]);
        self.chat_turns(messages, max_tokens, sampling, stream)
    }
    /// One chat request of these turns.
    fn chat_turns(
        &self,
        messages: serde_json::Value,
        max_tokens: u32,
        sampling: (f64, f64, u32),
        stream: bool,
    ) -> (String, Duration) {
        let (temperature, top_p, seed) = sampling;
        let body = serde_json::json!({
            "model": self.manifest, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature, "top_p": top_p, "seed": seed,
            "stream": stream,
        });
        self.asks(&self.token, &body)
    }
    /// One chat request with this body, by the holder of `token`.
    fn asks(
        &self,
        token: &starlings_security::ClientToken,
        body: &serde_json::Value,
    ) -> (String, Duration) {
        let (reply, took, _) = self.asks_timed(token, body);
        (reply, took)
    }
    /// `asks`, and when each event of a streamed answer came.
    fn asks_timed(
        &self,
        token: &starlings_security::ClientToken,
        body: &serde_json::Value,
    ) -> (String, Duration, Vec<Duration>) {
        use std::io::Write;
        let body = serde_json::to_vec(body).unwrap();
        let address = &self.address;
        let mut socket = TcpStream::connect(address).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", token.bearer(), body.len()).unwrap();
        socket.write_all(&body).unwrap();
        let started = Instant::now();
        let (mut reply, mut piece) = (Vec::new(), [0; 4096]);
        let mut came = Vec::new();
        loop {
            let n = socket.read(&mut piece).unwrap();
            if n == 0 {
                break;
            }
            reply.extend_from_slice(&piece[..n]);
            let events = reply.windows(7).filter(|w| w == b"\ndata: ").count();
            came.resize(events, started.elapsed());
        }
        (String::from_utf8(reply).unwrap(), started.elapsed(), came)
    }
    /// Another token of the client's machine, good for `seconds`, in the coordinator's `file`.
    fn token(&self, file: &str, seconds: u32) -> starlings_security::ClientToken {
        let state = &self.authority.state;
        let (scopes, path) = (state.join("scopes.json"), state.join(file));
        let (client, seconds) = (self.nodes.last().unwrap(), seconds.to_string());
        mutation_once(
            state,
            &[
                "cluster",
                "token",
                client,
                scopes.to_str().unwrap(),
                &seconds,
                path.to_str().unwrap(),
            ],
        );
        observe_active(
            state,
            serde_json::json!({"command":"token_status","input":path}),
            "TOKEN_STATUS",
        );
        let files = starlings_security::PrivateDir::open(state).unwrap();
        starlings_security::ClientToken::load(&files, file).unwrap()
    }
    /// Every daemon's log (the stages', then the coordinator's), for failure messages.
    fn logs(&self) -> String {
        self.workers
            .iter()
            .chain(std::iter::once(&self.authority))
            .map(|w| log_text(&w.log))
            .collect::<Vec<_>>()
            .join("\n---\n")
    }
    fn reports(&self) -> Vec<serde_json::Value> {
        log_records(&self.authority.log, "PIPELINE_REPORT ")
    }
    /// Stop every daemon; each must exit.
    fn stop(self) {
        for daemon in self.workers.iter().chain(std::iter::once(&self.authority)) {
            mutation_once(&daemon.state, &["cluster", "stop"]);
        }
        for mut daemon in self
            .workers
            .into_iter()
            .chain(std::iter::once(self.authority))
        {
            daemon.wait();
        }
    }
}
/// A request that failed: after some text an error event in its stream, before any an error
/// status of its own (#1316: a stream's head goes with its first text).
#[cfg(feature = "test-backend")]
fn failed_before_or_after_text(reply: &str) -> bool {
    !reply.trim_end().ends_with("data: [DONE]")
        && (reply.contains("event: error")
            || (reply.starts_with("HTTP/1.1 5") && reply.contains(r#""error":{"#)))
}
#[cfg(feature = "test-backend")]
fn sse_text(sse: &str) -> String {
    sse.lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|l| *l != "[DONE]")
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter_map(|e| {
            e["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

/// The tokens of the stand-in's "REPEAT" prompt of `text`.
#[cfg(feature = "test-backend")]
fn repeat_prompt(text: &str) -> Vec<u32> {
    [1, 0]
        .into_iter()
        .chain(text.bytes().map(|b| u32::from(b) % 60 + 2))
        .collect()
}
/// A cluster asked in tokens, as the machine that answers its client's API asks it: the same
/// tokens as the chat's own text, wherever the reply is cut into runs and whatever its length; to
/// the request's own ends; and every request that does not fit what the coordinator serves refused
/// in words, with nothing run for it.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_runs_a_request_given_in_tokens() {
    use starlings_security::{
        PrivateDir,
        tokens::{Coordinator, Ended, Fault, PassedTokens, Why},
    };
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (256, 4, 32, 40),
    );
    for drafts in [0, 4] {
        let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, drafts);
        // (as a machine of the cluster: here the first stage's)
        let machine = PrivateDir::open(&cluster.workers[0].state).unwrap();
        let coordinator = Coordinator {
            state: &machine,
            address: cluster.members,
        };
        let bearer = cluster.token.bearer();
        // (the coordinator takes 8 connections a second from one machine: past them it is asked
        // again, as the machine's own API does)
        fn patient<T>(mut ask: impl FnMut() -> Result<T, Fault>) -> Result<T, Fault> {
            loop {
                match ask() {
                    Err(fault) if fault.why == Why::Unreachable => {
                        thread::sleep(Duration::from_millis(300))
                    }
                    answer => return answer,
                }
            }
        }
        let serves = |token: Option<&[u8]>| patient(|| coordinator.serves(token));
        let served = serves(Some(bearer.as_bytes())).unwrap();
        assert_eq!(
            (&served.model, served.context, served.vocabulary),
            (&manifest, 256, 64)
        );
        assert_eq!(served.waits, None);
        assert_eq!(serves(None).unwrap(), served);
        let ask = PassedTokens {
            release: served.release.clone(),
            model: manifest.clone(),
            words: served.words.clone(),
            id: "msg_1".into(),
            prompt: repeat_prompt("REPEAT abc abd").into(),
            made: vec![].into(),
            most: 30,
            ends: vec![],
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 7,
            cache_salt: None,
        };
        let gone = std::sync::atomic::AtomicBool::new(false);
        let kept = std::sync::atomic::AtomicU32::new(0);
        let run = |ask: &PassedTokens| -> (Vec<u32>, Result<Ended, Fault>) {
            let mut got = Vec::new();
            let end = patient(|| {
                coordinator.run(bearer.as_bytes(), ask, &gone, &kept, &mut |id| {
                    got.push(id);
                    true
                })
            });
            (got, end)
        };
        let (made, end) = run(&ask);
        assert_eq!(end, Ok(Ended::Length), "{}", cluster.logs());
        let (chat, _) = cluster.chat("REPEAT abc abd", 30, (0.0, 1.0, 1), true);
        // (the stand-in writes a token as the character that reads as it: after the prompt's two marks)
        assert_eq!(
            (made.len(), &made[..]),
            (30, &repeat_prompt(&sse_text(&chat))[2..])
        );
        // goes on after the tokens it is given, wherever that is: the same reply
        for cut in [1, 2, 17, 29] {
            let mut on = ask.clone();
            (on.made, on.most) = (made[..cut].into(), 30 - cut as u32);
            assert_eq!(run(&on).0, made[cut..], "cut at {cut}");
        }
        // a reply longer than one run makes (40), of as many runs as it takes
        let mut long = ask.clone();
        (long.id, long.most) = ("chatcmpl-long".into(), 200);
        let traced = |id: &str| -> serde_json::Value {
            let path = format!("{}/{id}", starlings_security::tokens::TRACES_PATH);
            let asked = patient(|| coordinator.record(&path, Some(bearer.as_bytes())));
            serde_json::from_slice(&asked.unwrap()).unwrap()
        };
        let mut whole = Vec::new();
        let mut runs = 0;
        while whole.len() < 200 {
            (long.made, long.most) = (whole[..].into(), 200 - whole.len() as u32);
            let (got, end) = run(&long);
            assert_eq!(end, Ok(Ended::Length), "{}", cluster.logs());
            whole.extend(got);
            runs += 1;
            let trace = traced(&long.id);
            let end = if runs < 5 { "goes_on" } else { "length" };
            assert_eq!(trace["end"], end, "{trace}");
            assert_eq!(trace["tokens"], whole.len(), "{trace}");
        }
        assert_eq!((runs, whole.len(), &whole[..30]), (5, 200, &made[..]));
        // its trace is one, and has every step of both stages at a time that fits its run's
        let trace = traced(&long.id);
        assert_eq!(trace["prompt_tokens"], ask.prompt.len());
        let ms = |v: &serde_json::Value| v.as_f64().unwrap();
        for (k, of) in trace["runs"].as_array().unwrap().iter().enumerate() {
            assert_eq!(
                (&of["before"], &of["tokens"]),
                (&(40 * k).into(), &40.into())
            );
            let end =
                ms(&of["from_ms"]) + ms(&of["waited_ms"]) + ms(&of["setup_ms"]) + ms(&of["ran_ms"]);
            for (stage, layers) in of["stages"]
                .as_array()
                .unwrap()
                .iter()
                .zip([[0, 1], [1, 2]])
            {
                assert_eq!(stage["layers"], serde_json::json!(layers));
                let steps = stage["steps"].clone();
                let steps: starlings_protocol::TokenIds = serde_json::from_value(steps).unwrap();
                // (steps, from, and four times of ten microseconds each)
                let entries: Vec<_> = steps.chunks(6).collect();
                let all: u32 = entries.iter().map(|e| e[0]).sum();
                let prompt = stage["prompt_steps"].as_u64().unwrap() as u32;
                if drafts == 0 {
                    assert_eq!(all, prompt + 39, "{stage}");
                }
                assert!(prompt > 0 && all > prompt, "{stage}");
                assert!(
                    entries.iter().all(|e| e[4] > 0),
                    "a step without a pass: {stage}"
                );
                let last = entries.last().unwrap();
                let (from, off) = (ms(&stage["from_ms"]), ms(&stage["off_ms"]));
                let whole = f64::from(last[1..].iter().sum::<u32>()) / 100.0;
                assert!(
                    from + off >= ms(&of["from_ms"]) && from - off + whole <= end,
                    "{of}"
                );
            }
        }
        assert_eq!(traced("chatcmpl-none"), serde_json::Value::Null);
        // to an end of the request's own, which is the run's last token
        let mut ends = ask.clone();
        ends.ends = vec![made[9]];
        let first = made.iter().position(|t| *t == made[9]).unwrap();
        assert_eq!(run(&ends), (made[..=first].to_vec(), Ok(Ended::Stop)));
        // what does not fit is refused in words
        let refused = |change: &dyn Fn(&mut PassedTokens)| {
            let mut other = ask.clone();
            change(&mut other);
            let (got, end) = run(&other);
            assert!(got.is_empty(), "{got:?}");
            end.unwrap_err()
        };
        let other = starlings_protocol::byte_digest(b"another revision");
        for (change, why, words) in [
            (
                &(|a: &mut PassedTokens| a.release = "0.0.1".into()) as &dyn Fn(&mut _),
                Why::Differs,
                format!("Glyd 0.0.1 and the coordinator Glyd {}", served.release),
            ),
            (
                &|a: &mut PassedTokens| a.words = other.clone(),
                Why::Differs,
                "tokenizer".into(),
            ),
            (
                &|a: &mut PassedTokens| a.model = other.clone(),
                Why::Differs,
                "files of the model".into(),
            ),
            (
                &|a: &mut PassedTokens| a.prompt = vec![1, 64].into(),
                Why::Invalid,
                "token 64 is not one".into(),
            ),
            (
                &|a: &mut PassedTokens| a.most = 300,
                Why::Invalid,
                "context of 256".into(),
            ),
        ] {
            let fault = refused(change);
            assert_eq!(fault.why, why, "{}", fault.words);
            assert!(fault.words.contains(&words), "{}", fault.words);
        }
        // A prompt past the chat's own bound (32 tokens): the chat is refused before any of it is
        // read, the same prompt in tokens is held to the context, with the reply it asks for.
        let words = "REPEAT abcdefghijklmnopqrstuvwxyzabcdefghij";
        let mut past = ask.clone();
        past.prompt = repeat_prompt(words).into();
        assert!((33..256 - 30).contains(&past.prompt.len()));
        let (chat, _) = cluster.chat(words, 30, (0.0, 1.0, 1), true);
        assert!(chat.starts_with("HTTP/1.1 503"), "{chat}");
        assert!(chat.contains("CAPACITY_UNAVAILABLE") && !chat.contains("data:"));
        let (got, end) = run(&past);
        assert_eq!((got.len(), end), (30, Ok(Ended::Length)));
        past.most = 257 - past.prompt.len() as u32;
        let fault = run(&past).1.unwrap_err();
        assert_eq!(fault.why, Why::Invalid, "{}", fault.words);
        let mut nobodys = bearer.clone();
        nobodys.replace_range(..2, if bearer.starts_with("00") { "11" } else { "00" });
        for end in [
            patient(|| coordinator.run(nobodys.as_bytes(), &ask, &gone, &kept, &mut |_| true))
                .unwrap_err(),
            serves(Some(nobodys.as_bytes())).unwrap_err(),
        ] {
            assert_eq!(end.why, Why::Denied, "{}", end.words);
        }
        // a client that leaves ends its run, and the next one runs
        let mut few = 0;
        let mut leaves = ask.clone();
        leaves.id = "msg_left".into();
        let end = patient(|| {
            coordinator.run(bearer.as_bytes(), &leaves, &gone, &kept, &mut |_| {
                few += 1;
                few < 5
            })
        });
        assert_eq!((end, few), (Ok(Ended::Gone), 5));
        let next = run(&ask);
        assert_eq!(next.1, Ok(Ended::Length), "{}", cluster.logs());
        assert_eq!(next.0, made);
        // (none of these has a `cache_salt`: what was held is told to none)
        assert_eq!(kept.load(std::sync::atomic::Ordering::Relaxed), 0);
        // (it may have had all its tokens by then)
        let left = traced("msg_left");
        assert!(left["end"] == "left" || left["tokens"] == 30, "{left}");
        cluster.stop();
    }
}

/// Two clients of one machine, which asks the coordinator in tokens for both: what a request leaves
/// on the stages is found by its own token's requests with its `cache_salt` alone, and the machine
/// is told how much was found only where there is a salt.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_the_clients_of_one_machine_have_a_scope_each() {
    use starlings_security::{
        ClientToken, PrivateDir,
        tokens::{Coordinator, Ended, PassedTokens, Why},
    };
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 40, 40),
        6,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let machine = PrivateDir::open(&cluster.workers[0].state).unwrap();
    let coordinator = Coordinator {
        state: &machine,
        address: cluster.members,
    };
    let served = loop {
        match coordinator.serves(None) {
            Err(fault) if fault.why == Why::Unreachable => {
                thread::sleep(Duration::from_millis(300))
            }
            served => break served.unwrap(),
        }
    };
    let gone = std::sync::atomic::AtomicBool::new(false);
    // The tokens the stages held for a request, by their own report, and what its machine is told.
    let ask = |token: &ClientToken, salt: Option<&str>| {
        let ask = PassedTokens {
            release: served.release.clone(),
            model: manifest.clone(),
            words: served.words.clone(),
            id: "chatcmpl-same".into(),
            prompt: repeat_prompt("REPEAT abcdefghabcd").into(),
            made: vec![].into(),
            most: 6,
            ends: vec![],
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 1,
            cache_salt: salt.map(str::to_owned),
        };
        let (before, told) = (
            cluster.reports().len(),
            std::sync::atomic::AtomicU32::new(0),
        );
        let end = loop {
            let bearer = token.bearer();
            match coordinator.run(bearer.as_bytes(), &ask, &gone, &told, &mut |_| true) {
                Err(fault) if fault.why == Why::Unreachable => {
                    thread::sleep(Duration::from_millis(300))
                }
                end => break end,
            }
        };
        assert_eq!(end, Ok(Ended::Length), "{}", cluster.logs());
        let deadline = Instant::now() + Duration::from_secs(5);
        while cluster.reports().len() == before {
            assert!(Instant::now() < deadline, "no report");
            thread::sleep(Duration::from_millis(20));
        }
        let report = cluster.reports().pop().unwrap();
        let kept = report["kept_tokens"].as_u64().unwrap();
        (kept, u64::from(told.into_inner()))
    };
    let (one, two) = (&cluster.token, &cluster.token("second.json", 900));
    assert_eq!(ask(one, None), (0, 0));
    let (held, told) = ask(one, None);
    assert!(held > 0, "the same token's own is not found");
    assert_eq!(told, 0, "a request without a salt is told what it found");
    assert_eq!(ask(two, None), (0, 0), "a second token finds the first's");
    assert_eq!(ask(one, Some("a")), (0, 0), "a salt finds what none left");
    assert_eq!(ask(one, Some("b")), (0, 0), "a salt finds another's");
    assert_eq!(ask(one, Some("a")), (held, held), "its own salt");
    assert_eq!(ask(two, Some("a")), (0, 0), "the salt of another token");
    assert_eq!(ask(two, None), (held, 0));
    // Each token is told of its own requests, though one client holds both.
    let path = starlings_security::tokens::TRACES_PATH;
    let count = |record: &[u8]| -> usize {
        let traces: Vec<serde_json::Value> = serde_json::from_slice(record).unwrap();
        traces.len()
    };
    let told = |token: &ClientToken| -> usize {
        let bearer = token.bearer();
        loop {
            match coordinator.record(path, Some(bearer.as_bytes())) {
                Err(fault) if fault.why == Why::Unreachable => {
                    thread::sleep(Duration::from_millis(300))
                }
                record => break count(&record.unwrap()),
            }
        }
    };
    assert_eq!((told(one), told(two)), (5, 3));
    // A machine that joined is told of none by itself, by the list or by an id...
    for path in [path.to_owned(), format!("{path}/chatcmpl-same")] {
        assert!(coordinator.record(&path, None).is_err(), "{path}");
    }
    // ...and the operator of the machine that coordinates of all.
    let all = Command::new(BIN)
        .arg("--state-dir")
        .arg(cluster.authority.state.parent().unwrap())
        .args(["trace", "--json"])
        .output()
        .unwrap();
    assert!(all.status.success(), "{all:?}");
    assert_eq!(count(&all.stdout), 8);
    cluster.stop();
}

/// GLY-360 with the stand-in engine's history model ("REPEAT"): drafted decode gives the same
/// tokens as plain decode, some drafts hold and some miss (each miss rewinds both stages), and
/// both stages stop at the same token.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_drafts_give_the_plain_answer() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
    );
    let mut answers = Vec::new();
    for drafts in [0, 4] {
        let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, drafts);
        let (sse, _) = cluster.chat("REPEAT abc abd", 30, (0.0, 1.0, 1), true);
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while cluster.reports().is_empty() {
            assert!(Instant::now() < deadline, "no report");
            thread::sleep(Duration::from_millis(20));
        }
        let report = cluster.reports().pop().unwrap();
        let [head, tail] = [&report["stages"][0], &report["stages"][1]];
        assert_eq!(head["tokens"], 30);
        assert_eq!(head["tokens_sha256"], tail["tokens_sha256"]);
        assert_eq!(head["ended_tokens"], tail["ended_tokens"]);
        assert_eq!(
            (&head["drafted"], &head["accepted"]),
            (&tail["drafted"], &tail["accepted"])
        );
        let (drafted, accepted) = (
            head["drafted"].as_u64().unwrap(),
            head["accepted"].as_u64().unwrap(),
        );
        eprintln!(
            "DRAFTS drafts={drafts} decode_steps={} drafted={drafted} accepted={accepted}",
            head["decode_steps"]
        );
        if drafts > 0 {
            assert!(
                accepted > 0 && accepted < drafted,
                "{drafted} drafted, {accepted} held"
            );
            assert!(head["decode_steps"].as_u64().unwrap() < 29);
        }
        answers.push((sse_text(&sse), head["tokens_sha256"].clone()));
        if drafts == 0 {
            // GLY-361: a system prompt and history go through the model's template too, and
            // the history changes the answer.
            let turns = serde_json::json!([
                {"role": "system", "content": "REPEAT"},
                {"role": "user", "content": "ab"},
                {"role": "assistant", "content": "cd"},
                {"role": "user", "content": "abc abd"},
            ]);
            let (sse, _) = cluster.chat_turns(turns, 30, (0.0, 1.0, 1), true);
            assert!(
                sse.trim_end().ends_with("data: [DONE]"),
                "{sse}\n{}",
                cluster.logs()
            );
            assert_ne!(sse_text(&sse), answers[0].0);
            // The last turn must be the user's.
            let turns = serde_json::json!([
                {"role": "user", "content": "REPEAT"},
                {"role": "assistant", "content": "an answer"},
            ]);
            let (refused, _) = cluster.chat_turns(turns, 30, (0.0, 1.0, 1), true);
            assert!(!refused.trim_end().ends_with("data: [DONE]"), "{refused}");
            thread::sleep(Duration::from_secs(6));
        }
        cluster.stop();
    }
    assert_eq!(answers[0], answers[1]);
}

/// Middle stages (#200): the stand-in model of four layers through three and four stages gives
/// the same answer, token for token, as through two; every middle stage ran the prompt's chunks
/// and one row a decode step, and saw no tokens. A first stage that stalls in its prompt
/// leaves the middle stage waiting for data that does not come: the request fails within its
/// lease and the stages serve the next one.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_three_and_four_stages_answer_as_two() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let environment: std::collections::BTreeMap<String, String> =
        [("COMPUTE_FIXTURE_LAYERS".to_owned(), "4".to_owned())].into();
    let mut answers = Vec::new();
    let splits: [&[[u32; 2]]; 3] = [
        &[[0, 2], [2, 4]],
        &[[0, 1], [1, 3], [3, 4]],
        &[[0, 1], [1, 2], [2, 3], [3, 4]],
    ];
    for split in splits {
        let (stages, manifest, layers) =
            pipeline_stages(&engine, &model, &environment, split, (64, 4, 32, 16));
        assert_eq!(layers, 4);
        let lifetime_ms = 5000;
        let cluster = pipeline_cluster(&stages, &manifest, layers, lifetime_ms, vec![], None, 0);
        let (sse, _) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{} stages: {sse}\n{}",
            split.len(),
            cluster.logs()
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while cluster.reports().is_empty() {
            assert!(Instant::now() < deadline, "no report");
            thread::sleep(Duration::from_millis(20));
        }
        let report = cluster.reports().pop().unwrap();
        let reports = report["stages"].as_array().unwrap();
        assert_eq!(reports.len(), split.len());
        let (head, tail) = (&reports[0], &reports[split.len() - 1]);
        assert_eq!(head["tokens"], 12);
        assert_eq!(head["tokens_sha256"], tail["tokens_sha256"]);
        for middle in &reports[1..split.len() - 1] {
            assert_eq!(
                (&middle["first"], &middle["last"]),
                (&false.into(), &false.into())
            );
            assert_eq!(middle["tokens"], 0, "{middle}");
            assert_eq!(middle["prefill_steps"], head["prefill_steps"], "{middle}");
            assert_eq!(middle["decode_steps"], tail["decode_steps"], "{middle}");
            assert_eq!(middle["rows"], tail["rows"], "{middle}");
            assert_eq!(middle["session_idle"], true);
        }
        answers.push((sse_text(&sse), head["tokens_sha256"].clone()));
        if split.len() == 3 {
            // the first stage stalls inside its prompt chunk: the middle stage's wait for it ends
            thread::sleep(Duration::from_millis(200));
            let (failed, elapsed) = cluster.chat("SLOW", 8, (0.0, 1.0, 1), true);
            assert!(failed_before_or_after_text(&failed), "{failed}");
            assert!(
                elapsed < Duration::from_millis(u64::from(lifetime_ms) + 3000),
                "failed after {elapsed:?}"
            );
            thread::sleep(Duration::from_secs(6));
            let (again, _) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
            assert!(
                again.trim_end().ends_with("data: [DONE]"),
                "{again}\n{}",
                cluster.logs()
            );
            assert_eq!(sse_text(&again), answers[1].0);
        }
        cluster.stop();
    }
    assert_eq!(answers[0], answers[1]);
    assert_eq!(answers[0], answers[2]);
}

/// #200: a layout whose boundary is other tensors than Qwen3.5's pair (three, 8, 4 and 16
/// wide: the stand-in engine's COMPUTE_FIXTURE_BOUNDARY) goes through two and three stages as
/// real processes with mutual TLS over loopback, every step's [rows, 28] boundary admitted
/// exactly, and answers as the pair does.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_boundary_of_other_tensors_answers_as_the_pair() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let mut answers = Vec::new();
    for (boundary, split) in [
        (None, &[[0, 2], [2, 4]][..]),
        (Some("8,4,16"), &[[0, 2], [2, 4]][..]),
        (Some("8,4,16"), &[[0, 1], [1, 3], [3, 4]][..]),
    ] {
        let mut environment: std::collections::BTreeMap<String, String> =
            [("COMPUTE_FIXTURE_LAYERS".to_owned(), "4".to_owned())].into();
        if let Some(b) = boundary {
            environment.insert("COMPUTE_FIXTURE_BOUNDARY".to_owned(), b.to_owned());
        }
        let (stages, manifest, layers) =
            pipeline_stages(&engine, &model, &environment, split, (64, 4, 32, 16));
        let cluster = pipeline_cluster(&stages, &manifest, layers, 5000, vec![], None, 0);
        let (sse, _) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{boundary:?} {} stages: {sse}\n{}",
            split.len(),
            cluster.logs()
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while cluster.reports().is_empty() {
            assert!(Instant::now() < deadline, "no report");
            thread::sleep(Duration::from_millis(20));
        }
        let report = cluster.reports().pop().unwrap();
        let reports = report["stages"].as_array().unwrap();
        assert_eq!(reports.len(), split.len());
        for stage in reports {
            assert_eq!(stage["rows"], reports[0]["rows"], "{stage}");
            assert_eq!(stage["session_idle"], true, "{stage}");
        }
        answers.push((sse_text(&sse), reports[0]["tokens_sha256"].clone()));
        cluster.stop();
    }
    assert_eq!(answers[0], answers[1]);
    assert_eq!(answers[0], answers[2]);
}

/// GLY-364: the coordinator's web UI over the stand-in pipeline. Its state shows the layer split
/// and both stages' samples; chat through it answers as the client API does for the same prompt,
/// and its last chunk carries that request's report; a wrong Host or secret is refused.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_web_ui_shows_the_split_and_chats_like_the_api() {
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 4);
    let (address, key) = cluster.ui.clone();
    let ui = |request: &str, host: &str, secret: Option<&str>, body: &str| {
        let mut socket = TcpStream::connect(&address).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        let secret = secret.map_or(String::new(), |k| format!("X-Starlings-UI: {k}\r\n"));
        write!(socket, "{request} HTTP/1.1\r\nHost: {host}\r\n{secret}Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        reply
    };
    let port = address.rsplit_once(':').unwrap().1;
    for (host, secret, status) in [
        ("attacker.example", Some(key.as_str()), "403"),
        (address.as_str(), None, "401"),
        (address.as_str(), Some("0".repeat(64).as_str()), "401"),
    ] {
        let reply = ui("GET /ui/v1/state", host, secret, "");
        assert!(reply.starts_with(&format!("HTTP/1.1 {status}")), "{reply}");
    }
    let page = ui("GET /", &format!("localhost:{port}"), None, "");
    assert!(page.starts_with("HTTP/1.1 200 OK") && page.contains("<title>Glyd cluster</title>"));

    let state = |reply: String| -> serde_json::Value {
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    // The control loop refreshes the snapshot once a second: wait for both stages' ready samples.
    let deadline = Instant::now() + Duration::from_secs(10);
    let view = loop {
        let view = state(ui("GET /ui/v1/state", &address, Some(&key), ""));
        let ready = view["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|n| n["resources"]["sample"]["capabilities"]["state"] == "ready");
        if ready.count() == 2 {
            break view;
        }
        assert!(Instant::now() < deadline, "{view}");
        thread::sleep(Duration::from_millis(200));
    };
    let route = &view["route"];
    assert_eq!(view["chat"], true);
    assert_eq!(route["model"], manifest.as_str());
    assert_eq!(route["draft_tokens"], 4);
    assert_eq!(route["listen"], cluster.address.as_str());
    for (i, stage) in route["stages"].as_array().unwrap().iter().enumerate() {
        assert_eq!(stage["node"], cluster.nodes[i].as_str());
        assert_eq!(
            [&stage["layer_start"], &stage["layer_end"]],
            stages[i].layers.map(serde_json::Value::from).each_ref()
        );
        assert_eq!(
            (stage["embedding"] == true, stage["head"] == true),
            (i == 0, i == 1)
        );
        let node = view["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|n| n["node"] == stage["node"])
            .unwrap();
        assert_eq!(node["status"], "online");
        let sample = &node["resources"]["sample"]["capabilities"];
        assert_eq!(sample["state"], "ready", "{view}");
        assert!(
            sample["memory_pools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|p| p["kind"] == "device")
        );
    }
    assert_eq!(
        view["join"]["state_dir"].as_str().map(PathBuf::from),
        Some(cluster.authority.state.clone())
    );
    // the same for people: which layers lie on which machine, and that the model runs
    let seen = &view["view"];
    let model = &seen["models"][0];
    assert_eq!(model["phase"]["state"], "ready", "{seen}");
    assert_eq!(model["layers"], stages[1].layers[1]);
    for (part, (stage, node)) in std::iter::zip(
        model["parts"].as_array().unwrap(),
        std::iter::zip(&stages, &cluster.nodes),
    ) {
        assert_eq!(part["layers"], serde_json::json!(stage.layers));
        assert_eq!(
            (&part["node"], &part["ready"]),
            (&node.as_str().into(), &true.into())
        );
        let machine = &seen["machines"][part["machine"].as_u64().unwrap() as usize];
        assert!(machine["nodes"].as_array().unwrap().contains(&part["node"]));
        assert_eq!(machine["state"], "alive");
    }

    let prompt = "REPEAT abc abd";
    let (api, _) = cluster.chat(prompt, 30, (0.0, 1.0, 1), true);
    let body = serde_json::json!({"messages": [{"role": "user", "content": prompt}],
        "max_tokens": 30, "temperature": 0.0, "seed": 1});
    let sse = ui("POST /ui/v1/chat", &address, Some(&key), &body.to_string());
    assert!(
        sse.starts_with("HTTP/1.1 200 OK"),
        "{sse}\n{}",
        cluster.logs()
    );
    assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    assert_eq!(sse_text(&sse), sse_text(&api));
    assert_eq!(sse_text(&sse).len(), 30);
    let last: serde_json::Value = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .find(|e| e["choices"][0]["finish_reason"].is_string())
        .unwrap();
    let report = &last["starlings"];
    assert_eq!(report["id"], last["id"]);
    assert_eq!(report["stages"][0]["tokens"], 30);
    assert_eq!(
        report["stages"][0]["tokens_sha256"],
        report["stages"][1]["tokens_sha256"]
    );
    assert!(report["first_text_ms"].as_f64().unwrap() > 0.0);
    assert!(report["stages"][0]["drafted"].as_u64().unwrap() > 0);
    // Both answers are in the state's reports, the UI's last.
    let view = state(ui("GET /ui/v1/state", &address, Some(&key), ""));
    let reports = view["reports"].as_array().unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!(reports[1]["id"], last["id"]);
    assert_eq!(
        reports[0]["stages"][0]["tokens_sha256"],
        reports[1]["stages"][0]["tokens_sha256"]
    );
    cluster.stop();
}

/// GLY-190 with the stand-in engine: stages with two sessions serve two requests at once, each
/// in its own engine session and data slot, and each answer equals the same prompt run alone.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_serves_two_requests_at_once() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        2,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 4);
    let prompts = ["REPEAT abc abd", "REPEAT xyz xya"];
    let together: Vec<String> = thread::scope(|threads| {
        let cluster = &cluster;
        let runs: Vec<_> = prompts
            .iter()
            .map(|prompt| threads.spawn(move || cluster.chat(prompt, 30, (0.0, 1.0, 1), true).0))
            .collect();
        runs.into_iter().map(|run| run.join().unwrap()).collect()
    });
    for sse in &together {
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
    }
    for (prompt, sse) in prompts.iter().zip(&together) {
        thread::sleep(Duration::from_millis(200));
        let (alone, _) = cluster.chat(prompt, 30, (0.0, 1.0, 1), true);
        assert!(
            alone.trim_end().ends_with("data: [DONE]"),
            "{alone}\n{}",
            cluster.logs()
        );
        assert_eq!(sse_text(sse), sse_text(&alone), "{prompt}");
        assert_eq!(sse_text(sse).len(), 30);
    }
    assert_ne!(sse_text(&together[0]), sse_text(&together[1]));
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(
            (&state["requests"], &state["failed_requests"]),
            (&4.into(), &0.into()),
            "{state}"
        );
    }
    cluster.stop();
}

/// Short requests one after another in one session, each of which makes a connection of its own to
/// every stage: all 40 are answered, and no stage counts one as failed, however many of them come
/// within a second (the test says how many did; `a_data_port_takes_its_peer_forty_times_a_second`
/// is the one that holds a second still).
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_many_short_requests_one_after_another_are_all_answered() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        1,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 2);
    let begun = Instant::now();
    let mut ended = Vec::new();
    let mut first = None;
    for n in 1..=40 {
        let reply = cluster.chat("REPEAT abc abd", 1, (0.0, 1.0, 1), true).0;
        assert!(
            reply.trim_end().ends_with("data: [DONE]"),
            "short request {n} of 40 is not answered: {reply}\n{}",
            cluster.logs()
        );
        let text = sse_text(&reply);
        assert_eq!(&text, first.get_or_insert_with(|| text.clone()), "{n}");
        ended.push(begun.elapsed());
    }
    let within = |from: &Duration| {
        let second = *from..*from + Duration::from_secs(1);
        ended.iter().filter(|e| second.contains(*e)).count()
    };
    println!(
        "SHORT_REQUESTS most_within_a_second={}",
        ended.iter().map(within).max().unwrap()
    );
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(
            (&state["requests"], &state["failed_requests"]),
            (&40.into(), &0.into()),
            "{state}"
        );
    }
    cluster.stop();
}

/// #200 with the stand-in engine, whose pass takes one time for however many rows: eight requests at
/// once share their passes on both stages, and each answer is the one it gets alone, where every
/// pass has its one row; two clients that leave in the middle take no one else's answer with them,
/// their places are taken by two that waited, and eight more are answered at once after.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_eight_requests_share_their_passes() {
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let pass = model.join("pass-ms");
    let environment = [(
        "COMPUTE_FIXTURE_PASS".to_owned(),
        pass.to_str().unwrap().to_owned(),
    )]
    .into();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &environment,
        &[[0, 1], [1, 2]],
        (128, 4, 40, 80),
        8,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let prompts: Vec<String> = (0..8u8)
        .map(|i| format!("REPEAT {}b", (b'c' + i) as char))
        .collect();
    let whole = |sse: &str| {
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
        sse_text(sse)
    };
    let greedy = (0.0, 1.0, 1);
    let one_by_one = |tokens: u32| -> Vec<String> {
        let ask = |p: &String| whole(&cluster.chat(p, tokens, greedy, true).0);
        prompts.iter().map(ask).collect()
    };
    // (the long answers for the rows a pass has, of which few are then the first's and the last's)
    let started = Instant::now();
    let long = one_by_one(80);
    // A token's way from a stage to the next, where no pass takes any time.
    let hop = started.elapsed() / (8 * 80 * 2);
    let alone = one_by_one(30);
    let distinct: std::collections::BTreeSet<_> = alone.iter().collect();
    assert_eq!(distinct.len(), 8, "{alone:?}");
    assert_eq!(rows_a_pass(&cluster.reports()), [1.0, 1.0]);
    let at_once = |cluster: &PipelineCluster, tokens: u32| -> Vec<String> {
        thread::scope(|threads| {
            let ask = |p| threads.spawn(move || cluster.chat(p, tokens, greedy, true).0);
            let runs: Vec<_> = prompts.iter().map(String::as_str).map(ask).collect();
            runs.into_iter().map(|run| run.join().unwrap()).collect()
        })
    };
    // A pass is ten hops, as between machines a GPU's pass is many (a hop is slow in this build).
    let time = (10 * hop.as_millis()).clamp(20, 120).to_string();
    fs::write(&pass, &time).unwrap();
    let together = at_once(&cluster, 80);
    for (sse, long) in together.iter().zip(&long) {
        assert_eq!(whole(sse), *long);
    }
    // (four rows at best over two stages. How near a run comes hangs on the machine's load; that
    // the passes fill is held in `pipeline/turns.rs`, in a time of its own)
    let rows = rows_a_pass(&reports_for(&cluster, &together));
    println!(
        "ROWS_A_PASS {rows:.2?} pass_ms={time} hop_ms={:.1}",
        hop.as_secs_f64() * 1e3
    );
    assert!(rows.iter().all(|&rows| rows > 1.0), "{rows:?}");
    fs::write(&pass, "10").unwrap();
    // Two clients that leave, six that stay and two that wait for the places of the two.
    let leaving: Vec<TcpStream> = prompts[..2]
        .iter()
        .map(|text| {
            let body = serde_json::to_vec(&serde_json::json!({
                "model": cluster.manifest, "messages": [{"role": "user", "content": text}],
                "max_tokens": 40, "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": true,
            }))
            .unwrap();
            let address = &cluster.address;
            let mut socket = TcpStream::connect(address).unwrap();
            write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", cluster.token.bearer(), body.len()).unwrap();
            socket.write_all(&body).unwrap();
            socket
        })
        .collect();
    thread::sleep(Duration::from_millis(100));
    let answers: Vec<String> = thread::scope(|threads| {
        let cluster = &cluster;
        let ask = |p| threads.spawn(move || cluster.chat(p, 30, greedy, true).0);
        let runs: Vec<_> = prompts.iter().map(String::as_str).map(ask).collect();
        thread::sleep(Duration::from_millis(300));
        drop(leaving);
        runs.into_iter().map(|run| run.join().unwrap()).collect()
    });
    for (sse, alone) in answers.iter().zip(&alone) {
        assert_eq!(whole(sse), *alone);
    }
    // Both places come back: the session free the longest is given next, so eight requests at once
    // have all eight, but for one still on its way back; one that is lost is in no round.
    let mut sessions = std::collections::BTreeSet::new();
    for _ in 0..5 {
        let after = at_once(&cluster, 30);
        for (sse, alone) in after.iter().zip(&alone) {
            assert_eq!(whole(sse), *alone);
        }
        let reports = reports_for(&cluster, &after);
        sessions.extend(reports.iter().map(|r| r["session"].as_u64().unwrap()));
        if sessions.len() == 8 {
            break;
        }
    }
    assert_eq!(sessions, (0..8).collect());
    cluster.stop();
}

/// Sends a daemon's process a signal, as `kill` does.
#[cfg(all(feature = "test-backend", unix))]
fn signal(daemon: &Daemon, name: &str) {
    let id = daemon.child.id().to_string();
    let sent = Command::new("kill").args([name, &id]).status().unwrap();
    assert!(sent.success(), "{name} {id}");
}
/// The log's lines that begin with `line`.
#[cfg(all(feature = "test-backend", unix))]
fn lines_of(daemon: &Daemon, line: &str) -> usize {
    let log = log_text(&daemon.log);
    log.lines().filter(|l| l.starts_with(line)).count()
}
/// How long until the daemon's log has another line that begins with `line`, while `stopped`, a
/// process of the cluster, is stopped (`kill -STOP`): its connections stay open and nothing comes
/// from them, as after a cable is pulled. It goes on afterwards.
#[cfg(all(feature = "test-backend", unix))]
fn until_said(stopped: &Daemon, daemon: &Daemon, line: &str) -> Option<Duration> {
    let before = lines_of(daemon, line);
    signal(stopped, "-STOP");
    let from = Instant::now();
    let mut said = None;
    while said.is_none() && from.elapsed() < Duration::from_secs(40) {
        thread::sleep(Duration::from_millis(20));
        said = (lines_of(daemon, line) > before).then(|| from.elapsed());
    }
    signal(stopped, "-CONT");
    said
}

/// #200 with the stand-in engine: what a stage waits for may take long, and a machine that falls
/// silent without closing its connections ends the wait soon. The control first: one pass of twelve
/// seconds on the first stage, for which the last waits, with one request's data and with the next
/// command of another, whose prompt the first stage cannot count before; both answers are whole.
/// Then the last stage's process is stopped in an answer: the first gives the request up. Then the
/// coordinator's, while the last stage has a request's place and waits for its next command: it
/// gives the place back. Both go on, and the cluster answers as before.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_a_silent_machine_ends_the_waits_for_it() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let pass = model.join("pass-ms");
    let environment = [(
        "COMPUTE_FIXTURE_PASS".to_owned(),
        pass.to_str().unwrap().to_owned(),
    )]
    .into();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &environment,
        &[[0, 1], [1, 2]],
        (128, 4, 40, 40),
        2,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 60_000, vec![], None, 0);
    let ask = |text: &str, tokens| cluster.chat(text, tokens, (0.0, 1.0, 1), true);
    let whole = |sse: &str| {
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
        sse_text(sse)
    };
    let (one, two) = ("REPEAT abc abd", "REPEAT xyz xyw");
    let alone = [whole(&ask(one, 8).0), whole(&ask(two, 8).0)];
    let long = whole(&ask(one, 40).0);
    // A request whose second token takes a pass of `ms`, and, once that pass runs, `then`.
    let in_a_pass = |ms: u32, then: &(dyn Fn() -> String + Sync)| {
        fs::write(&pass, format!("{ms} 10")).unwrap();
        thread::scope(|threads| {
            let first = threads.spawn(|| ask(one, 8));
            let begun = Instant::now();
            while fs::read_to_string(&pass).unwrap() != "10" {
                assert!(begun.elapsed() < Duration::from_secs(60), "no pass");
                thread::sleep(Duration::from_millis(5));
            }
            let after = then();
            (first.join().unwrap(), after)
        })
    };
    let from = std::sync::Mutex::new(Duration::ZERO);
    let ((first, took), second) = in_a_pass(12_000, &|| {
        let (sse, took) = ask(two, 8);
        *from.lock().unwrap() = took;
        sse
    });
    assert_eq!([whole(&first), whole(&second)], alone);
    let waited = [took, *from.lock().unwrap()];
    assert!(
        waited.iter().all(|w| *w > Duration::from_secs(11)),
        "{waited:?}"
    );

    // (a machine that was stopped is out of the cluster until it has been heard again)
    let until_answered = || {
        fs::write(&pass, "10").unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let (sse, _) = ask(two, 8);
            if sse.trim_end().ends_with("data: [DONE]") {
                return sse_text(&sse);
            }
            assert!(Instant::now() < deadline, "{sse}\n{}", cluster.logs());
            thread::sleep(Duration::from_millis(500));
        }
    };
    let [head, tail] = [&cluster.workers[0], &cluster.workers[1]];
    fs::write(&pass, "100").unwrap();
    let (stage, answer) = thread::scope(|threads| {
        let answer = threads.spawn(|| ask(one, 40).0);
        let begun = Instant::now();
        while stage_state(tail)["state"] != "serving" {
            assert!(begun.elapsed() < Duration::from_secs(30), "not serving");
            thread::sleep(Duration::from_millis(20));
        }
        thread::sleep(Duration::from_millis(1_000));
        let said = until_said(tail, head, "PIPELINE_STEP_FAILED step=steps");
        (said, answer.join().unwrap())
    });
    assert_eq!(until_answered(), alone[1]);
    let coordinator = std::sync::Mutex::new(None);
    in_a_pass(15_000, &|| {
        thread::scope(|threads| {
            let second = threads.spawn(|| ask(two, 8).0);
            thread::sleep(Duration::from_millis(1_500));
            let said = until_said(&cluster.authority, tail, "PIPELINE_STEP_FAILED step=setup");
            *coordinator.lock().unwrap() = said;
            second.join().unwrap()
        })
    });
    let coordinator = *coordinator.lock().unwrap();
    println!(
        "SILENT control={waited:.1?} stage={stage:.2?} coordinator={coordinator:.2?} \
         the answer's end: {:?}",
        answer.trim_end().lines().last()
    );
    // (two seconds each: until the coordinator gives up on the stage, and until the other's grant
    // ends; and until the stage gives up on the coordinator, which had spoken within the last one.
    // The rest is for a machine with more work than processors)
    for (who, said) in [("stage", stage), ("coordinator", coordinator)] {
        let said = said.unwrap_or_else(|| panic!("no end of the wait: {who}\n{}", cluster.logs()));
        assert!(said > Duration::from_millis(900), "{who}: {said:?}");
        assert!(said < Duration::from_secs(9), "{who}: {said:?}");
    }
    // The answer the stage stopped in goes on where it was (#200), or ends in an error; no other end.
    if answer.trim_end().ends_with("data: [DONE]") {
        assert_eq!(sse_text(&answer), long);
    } else {
        assert!(failed_before_or_after_text(&answer), "{answer}");
    }
    assert_eq!(until_answered(), alone[1]);
    cluster.stop();
}

/// #200 with the stand-in engine: an answer that takes longer than its request's lease (8 s, of
/// which the last 2 are kept) pauses at a token and goes on in another run after the tokens it
/// has: the client gets the one answer, whole, as with a lease that is long enough.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_an_answer_longer_than_its_lease_goes_on_in_another() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    // (three stages: the middle one hears the pause as the last does)
    let pass = model.join("pass-ms");
    fs::write(&pass, "80").unwrap();
    let environment = [
        (
            "COMPUTE_FIXTURE_PASS".to_owned(),
            pass.to_str().unwrap().to_owned(),
        ),
        ("COMPUTE_FIXTURE_LAYERS".to_owned(), "4".to_owned()),
    ]
    .into();
    let answer = |lifetime: u32| {
        let (stages, manifest, layers) = pipeline_stages_with(
            &engine,
            &model,
            &environment,
            &[[0, 1], [1, 3], [3, 4]],
            (128, 4, 32, 40),
            2,
        );
        let cluster = pipeline_cluster(&stages, &manifest, layers, lifetime, vec![], None, 0);
        let (sse, _) = cluster.chat("REPEAT abc abd", 40, (0.0, 1.0, 1), true);
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
        let ends: Vec<(String, u64)> = reports_for(&cluster, std::slice::from_ref(&sse))
            .iter()
            .map(|r| {
                let finish = r["finish"].as_str().unwrap().to_owned();
                (finish, r["tokens_before"].as_u64().unwrap())
            })
            .collect();
        for worker in &cluster.workers {
            let state = stage_state(worker);
            assert_eq!(state["failed_requests"], 0, "{state}");
        }
        cluster.stop();
        (sse_text(&sse), ends)
    };
    let (whole, once) = answer(60_000);
    assert_eq!(once, [("length".to_owned(), 0)]);
    assert_eq!(whole.len(), 40);
    let (parts, runs) = answer(8_000);
    assert_eq!(parts, whole);
    assert!(runs.len() >= 2, "{runs:?}");
    let (last, paused) = runs.split_last().unwrap();
    assert_eq!(last.0, "length");
    assert!(
        paused.iter().all(|(finish, _)| finish == "paused"),
        "{runs:?}"
    );
    assert!(runs.windows(2).all(|w| w[0].1 < w[1].1), "{runs:?}");
}

/// An answer to these turns, and what its run says: the prompt's tokens, and how many the
/// stages held.
#[cfg(feature = "test-backend")]
fn ask_turns(cluster: &PipelineCluster, turns: &[&str]) -> (String, u64, u64) {
    let role = |i: usize| {
        if i.is_multiple_of(2) {
            "user"
        } else {
            "assistant"
        }
    };
    let turns: Vec<_> = (turns.iter().enumerate())
        .map(|(i, text)| serde_json::json!({"role": role(i), "content": text}))
        .collect();
    let (sse, _) = cluster.chat_turns(turns.into(), 20, (0.0, 1.0, 1), true);
    assert!(
        sse.trim_end().ends_with("data: [DONE]"),
        "{sse}\n{}",
        cluster.logs()
    );
    let report = &reports_for(cluster, std::slice::from_ref(&sse))[0];
    let kept = report["kept_tokens"].as_u64().unwrap();
    for stage in report["stages"].as_array().unwrap() {
        assert_eq!(stage["start"], kept, "{stage}");
        assert_eq!(stage["session_idle"], true, "{stage}");
    }
    // (no `cache_salt`: what was held is the stages' to say, not the answer's)
    assert!(!sse.contains("cached_tokens"), "{sse}");
    let prompt = report["prompt_tokens"].as_u64().unwrap();
    (sse_text(&sse), prompt, kept)
}

/// Conversations found again, with the stand-in engine: a turn goes on from the tokens every stage
/// holds of the turns before, also where the client changed an answer, each conversation in its
/// place; its answers are those of a cluster that reads each turn's prompt from its first token
/// (the control). A stage that cannot go back makes the turn begin anew on all of them; one that
/// keeps another token than it says gives another answer (the planted fault).
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_conversations_next_turn_goes_on_from_the_last() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let environment = [("COMPUTE_FIXTURE_LAYERS".to_owned(), "4".to_owned())].into();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &environment,
        &[[0, 1], [1, 3], [3, 4]],
        (256, 4, 120, 40),
        3,
    );
    let start = || pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let cluster = start();
    let ask = ask_turns;
    // Two conversations, a turn each in turn.
    let (a, b) = ("REPEAT abcdefghabcdefgh", "REPEAT stuvqrpostuvqrpo");
    let (a1, a1_prompt, kept) = ask(&cluster, &[a]);
    assert_eq!((a1.len(), kept), (20, 0));
    let (b1, b1_prompt, kept) = ask(&cluster, &[b]);
    // (they share "REPEAT ": no conversation is used up for that)
    assert_eq!(kept, 0);
    // (all but the answer's last token, which no stage has run)
    let (a2, _, kept) = ask(&cluster, &[a, &a1, "q"]);
    assert_eq!(kept, a1_prompt + 19);
    let (b2, b2_prompt, kept) = ask(&cluster, &[b, &b1, "q"]);
    assert_eq!(kept, b1_prompt + 19);
    // A turn with another answer in it than was given: from the last token they share.
    let mut changed = a1.clone();
    changed.replace_range(12..13, if &a1[12..13] == "k" { "l" } else { "k" });
    let (a3, a3_prompt, kept) = ask(&cluster, &[a, &changed, "q"]);
    assert_eq!(kept, a1_prompt + 12);
    let (a4, _, kept) = ask(&cluster, &[a, &changed, "q", &a3, "w"]);
    assert_eq!(kept, a3_prompt + 19);
    // The last stage's model cannot go back inside what it holds: it goes on at the end alone.
    let forgets = stages[2].model.join("fixture-forgets-3");
    fs::write(&forgets, "").unwrap();
    let (b3, _, kept) = ask(&cluster, &[b, &b1, "p"]);
    assert_eq!(kept, 0, "every stage begins anew where one has to");
    let (b4, _, kept) = ask(&cluster, &[b, &b1, "p", &b3, "q"]);
    assert_eq!(kept, b2_prompt + 19);
    fs::remove_file(&forgets).unwrap();
    // The planted fault, last here: the stand-in's last kept token is not the one it had.
    let mistakes = stages[2].model.join("fixture-mistakes-3");
    fs::write(&mistakes, "").unwrap();
    let wrong = ask(&cluster, &[b, &b1, "p", &b3, "q", &b4, "s"]);
    assert!(wrong.2 > 0);
    fs::remove_file(&mistakes).unwrap();
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(state["failed_requests"], 0, "{state}");
    }
    cluster.stop();
    // The control: each of those turns to a cluster that goes on from nothing. Its last stage
    // goes on at a session's end alone, and no turn here begins with all of one before it.
    let last: &[&str] = &[b, &b1, "p", &b3, "q", &b4, "s"];
    let turns: [(&[&str], &str); 6] = [
        (&[a, &changed, "q", &a3, "w"], &a4),
        (&[a, &changed, "q"], &a3),
        (&[a, &a1, "q"], &a2),
        (&[b, &b1, "p", &b3, "q"], &b4),
        (&[b, &b1, "p"], &b3),
        (&[b, &b1, "q"], &b2),
    ];
    let control = start();
    fs::write(&forgets, "").unwrap();
    let anew = |turns: &[&str]| {
        let (text, _, kept) = ask(&control, turns);
        assert_eq!(kept, 0, "{turns:?}");
        text
    };
    let last = anew(last);
    for (turns, answer) in turns {
        assert_eq!(anew(turns), *answer, "{turns:?}");
    }
    assert_ne!(wrong.0, last, "the planted fault does not show");
    control.stop();
}

/// A model whose last stage has recurrent states: a turn that does not begin with the whole of the
/// one before it goes on from the copy that was made near that one's prompt's end, every stage
/// from the same place, and one that parts before the copy begins anew; the answers are those of
/// a cluster that goes on from nothing.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_model_with_states_goes_back_to_near_its_prompts_end() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let environment = [("COMPUTE_FIXTURE_LAYERS".to_owned(), "4".to_owned())].into();
    let folder = model.join("fixture-model");
    fs::create_dir_all(&folder).unwrap();
    let start = || {
        let (stages, manifest, layers) = pipeline_stages_with(
            &engine,
            &model,
            &environment,
            &[[0, 1], [1, 3], [3, 4]],
            (256, 4, 120, 40),
            3,
        );
        pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0)
    };
    let states = folder.join("fixture-states-3");
    fs::write(&states, "").unwrap();
    let cluster = start();
    let ask = |turns: &[&str]| ask_turns(&cluster, turns);
    // (49 tokens: the copy is after 32)
    let a = "REPEAT abcdefghabcdefghabcdefghabcdefghabcdefgh";
    let (a1, prompt, kept) = ask(&[a]);
    assert_eq!((a1.len(), prompt, kept), (20, 49, 0));
    // Another answer in it than was given: from the copy, and with its own after 48.
    let mut changed = a1.clone();
    changed.replace_range(12..13, if &a1[12..13] == "k" { "l" } else { "k" });
    let (a2, prompt, kept) = ask(&[a, &changed, "q"]);
    assert_eq!((prompt, kept), (70, 32));
    // The answer left out: a prompt too short for a copy past that one, which stays.
    let other = if a1.starts_with('k') { "ll" } else { "kk" };
    let (a3, prompt, kept) = ask(&[a, other, "w"]);
    assert_eq!((prompt, kept), (52, 48));
    // All of it: from its end, and the copy stays.
    let (a4, prompt, kept) = ask(&[a, other, "w", &a3, "v"]);
    assert_eq!((prompt, kept), (73, 52 + 19));
    let (a5, _, kept) = ask(&[a, other, "u"]);
    assert_eq!(kept, 48);
    // The first question alone again: its last token is read, after the copy.
    let (again, prompt, kept) = ask(&[a]);
    assert_eq!((again.as_str(), prompt, kept), (a1.as_str(), 49, 48));
    // The planted fault: the last token before the copy is not the one the stage had.
    let mistakes = folder.join("fixture-mistakes-3");
    fs::write(&mistakes, "").unwrap();
    let (wrong, _, kept) = ask(&[a]);
    assert_eq!(kept, 48);
    assert_ne!(wrong, a1, "the planted fault does not show");
    fs::remove_file(&mistakes).unwrap();
    // The question in other words, which parts from it before the copy: anew.
    let words = a.replacen("efgh", "hgfe", 1);
    let (a6, _, kept) = ask(&[&words]);
    assert_eq!(kept, 0);
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(state["failed_requests"], 0, "{state}");
    }
    cluster.stop();
    // The control: each of those turns to a cluster that goes on from nothing. Its last stage
    // goes on at a session's end alone, and no turn here begins with all of one before it.
    fs::remove_file(&states).unwrap();
    let control = start();
    fs::write(folder.join("fixture-forgets-3"), "").unwrap();
    let turns: [(&[&str], &str); 6] = [
        (&[a, other, "w", &a3, "v"], &a4),
        (&[a, other, "w"], &a3),
        (&[a, other, "u"], &a5),
        (&[a, &changed, "q"], &a2),
        (&[a], &a1),
        (&[&words], &a6),
    ];
    for (turns, answer) in turns {
        let (text, _, kept) = ask_turns(&control, turns);
        assert_eq!((text.as_str(), kept), (answer, 0), "{turns:?}");
    }
    control.stop();
}

/// What a request leaves on the stages is found by requests of the same token and the same
/// `cache_salt` alone, and a request is told how much it found only where it has a salt. It ends
/// on every stage once its token is withdrawn, or runs out.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_what_a_request_leaves_is_for_its_token_and_salt_alone() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 40, 40),
        6,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let body = |more: serde_json::Value| {
        let mut body = serde_json::json!({
            "model": cluster.manifest, "max_tokens": 6, "temperature": 0.0, "top_p": 1.0,
            "seed": 1, "stream": true,
            "messages": [{"role": "user", "content": "REPEAT abcdefghabcd"}],
        });
        body.as_object_mut()
            .unwrap()
            .extend(more.as_object().unwrap().clone());
        body
    };
    // The tokens the stages held for a request, by their own report, and what its answer says.
    let ask = |token: &starlings_security::ClientToken, more: serde_json::Value| {
        let (sse, _) = cluster.asks(token, &body(more));
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
        let report = &reports_for(&cluster, std::slice::from_ref(&sse))[0];
        let kept = report["kept_tokens"].as_u64().unwrap();
        let said = (sse.lines().filter_map(|l| l.strip_prefix("data: ")))
            .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
            .find_map(|e| e["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64());
        assert_eq!(said.is_some(), sse.contains("cached_tokens"), "{sse}");
        (kept, said)
    };
    let (none, salt) = (
        serde_json::json!({}),
        |s: &str| serde_json::json!({"cache_salt": s}),
    );
    let (one, two) = (&cluster.token, &cluster.token("second.json", 900));
    assert_eq!(ask(one, none.clone()), (0, None));
    let (held, said) = ask(one, none.clone());
    assert!(held > 0, "the same token's own is not found");
    assert_eq!(
        said, None,
        "a request without a salt is told of what it found"
    );
    let other = ask(two, none.clone());
    assert_eq!(other, (0, None), "a second token finds what the first left");
    assert_eq!(
        ask(one, salt("a")),
        (0, None),
        "a salt finds what none left"
    );
    assert_eq!(ask(one, salt("b")), (0, None), "a salt finds another's");
    assert_eq!(ask(one, salt("a")), (held, Some(held)), "its own salt");
    assert_eq!(ask(two, salt("a")), (0, None), "the salt of another token");
    // (null is none)
    let null = serde_json::json!({"cache_salt": null});
    assert_eq!(ask(one, null), (held, None));
    for (wrong, words) in [
        (salt(""), "`cache_salt` must be a string that is not empty"),
        (
            serde_json::json!({"cache_salt": 7}),
            "`cache_salt` must be a string that is not empty",
        ),
        (serde_json::json!({"user": "x"}), "`user` is not taken"),
    ] {
        let (refused, _) = cluster.asks(one, &body(wrong));
        assert!(refused.starts_with("HTTP/1.1 4"), "{refused}");
        assert!(refused.contains(words), "{refused}");
    }
    // The second token's two sessions end on every stage once it is withdrawn, and only those.
    let ended = |worker: &Daemon| -> usize {
        (log_text(&worker.log).lines())
            .filter_map(|l| l.strip_prefix("STAGE_KEPT_ENDED sessions="))
            .map(|n| n.parse::<usize>().unwrap())
            .sum()
    };
    let all_ended = |sessions: usize, why: &str| {
        let deadline = Instant::now() + Duration::from_secs(30);
        while cluster.workers.iter().any(|w| ended(w) < sessions) {
            assert!(
                Instant::now() < deadline,
                "still kept after its token {why}\n{}",
                cluster.logs()
            );
            thread::sleep(Duration::from_millis(100));
        }
        for worker in &cluster.workers {
            assert_eq!(ended(worker), sessions, "{}", cluster.logs());
        }
    };
    all_ended(0, "");
    let file = cluster.authority.state.join("second.json");
    let revoke = ["cluster", "revoke-token", file.to_str().unwrap()];
    mutation_once(&cluster.authority.state, &revoke);
    all_ended(2, "was withdrawn");
    // A third runs out.
    let third = cluster.token("third.json", 10);
    assert_eq!(ask(&third, none.clone()), (0, None));
    all_ended(3, "ran out");
    assert_eq!(ask(one, salt("a")), (held, Some(held)));
    assert_eq!(ask(one, none), (held, None));
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(state["failed_requests"], 0, "{state}");
    }
    cluster.stop();
}

/// The coordinator is lost to every stage right after it began a run that goes on from a kept
/// session, before the run's grants, as often as the stages have places: each kept session ends
/// there, so that afterwards as many requests at once have their answers as before.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_kept_session_ends_where_its_next_run_never_begins() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    const PLACES: usize = 3;
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 40, 40),
        PLACES as u32,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let ask = |text: &str| cluster.chat(text, 8, (0.0, 1.0, 1), true).0;
    let done = |sse: &str| sse.trim_end().ends_with("data: [DONE]");
    let texts = ["REPEAT abcabc", "REPEAT defdef", "REPEAT ghighi"];
    let together = || -> Vec<String> {
        thread::scope(|threads| {
            let runs = texts.map(|text| threads.spawn(move || ask(text)));
            runs.into_iter().map(|run| run.join().unwrap()).collect()
        })
    };
    let before = together();
    for sse in &before {
        assert!(done(sse), "{sse}\n{}", cluster.logs());
    }
    let lost = cluster.authority.state.join("lost");
    let left = || fs::read_to_string(&lost).unwrap();
    fs::write(&lost, PLACES.to_string()).unwrap();
    // Each of these prompts goes on from the session the first round left, and is lost. Where two
    // requests of that round came one after the other they left one session between them: a prompt
    // that finds none has its answer, and leaves the one that the next is lost on.
    for text in texts.iter().cycle().take(2 * PLACES) {
        let was = left();
        if was == "0" {
            break;
        }
        let sse = ask(text);
        assert_eq!(done(&sse), left() == was, "{sse}\n{}", cluster.logs());
    }
    assert_eq!(left(), "0", "{}", cluster.logs());
    let after = together();
    let whole = after.iter().filter(|sse| done(sse)).count();
    assert_eq!(
        whole,
        PLACES,
        "a stage serves {whole} of {PLACES} requests at once: {after:?}\n{}",
        cluster.logs()
    );
    for (before, after) in before.iter().zip(&after) {
        assert_eq!(sse_text(before), sse_text(after));
    }
    cluster.stop();
}

/// A prompt that takes longer to read than its request's lease, with the stand-in engine: the run
/// pauses between two of its chunks and the next goes on from there; the client gets the answer
/// it gets where the lease is long enough.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_prompt_longer_than_its_lease_is_read_in_several_runs() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let chunk = model.join("chunk-ms");
    let environment = [
        (
            "COMPUTE_FIXTURE_CHUNK".to_owned(),
            chunk.to_str().unwrap().to_owned(),
        ),
        ("COMPUTE_FIXTURE_LAYERS".to_owned(), "4".to_owned()),
    ]
    .into();
    let answer = |lifetime: u32| {
        let (stages, manifest, layers) = pipeline_stages_with(
            &engine,
            &model,
            &environment,
            &[[0, 1], [1, 3], [3, 4]],
            (128, 4, 48, 40),
            2,
        );
        let cluster = pipeline_cluster(&stages, &manifest, layers, lifetime, vec![], None, 0);
        // (42 tokens, eleven chunks of a second each on the slowest stage: more than the 6 s that
        // a lease of 8 has for them)
        let text = "REPEAT abcdefghijklmnopqrstuvwabcdefghij";
        let (sse, _) = cluster.chat(text, 12, (0.0, 1.0, 1), true);
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
        let runs: Vec<(String, u64, u64)> = reports_for(&cluster, std::slice::from_ref(&sse))
            .iter()
            .map(|r| {
                let number = |v: &serde_json::Value| v.as_u64().unwrap();
                let finish = r["finish"].as_str().unwrap().to_owned();
                let held = number(&r["stages"][0]["ended_tokens"]);
                (finish, number(&r["kept_tokens"]), held)
            })
            .collect();
        for worker in &cluster.workers {
            let state = stage_state(worker);
            assert_eq!(state["failed_requests"], 0, "{state}");
        }
        cluster.stop();
        (sse_text(&sse), runs)
    };
    let (whole, once) = answer(60_000);
    assert_eq!((once.len(), once[0].1), (1, 0));
    fs::write(&chunk, "1000").unwrap();
    let (parts, runs) = answer(8_000);
    assert_eq!(parts, whole);
    let (last, paused) = runs.split_last().unwrap();
    assert!(!paused.is_empty(), "{runs:?}");
    assert_eq!(last.0, "length");
    assert!(paused.iter().all(|r| r.0 == "paused"), "{runs:?}");
    // Each run begins where the one before it ended.
    assert!(runs.windows(2).all(|w| w[1].1 == w[0].2), "{runs:?}");
}

/// #1308 with the stand-in engine: stages of two sessions on machines that each have 10 GiB for
/// them, where the plan has each stage hold 6.75 GiB for both sessions (more than half), serve two
/// requests at once: the stage's memory is held once, each request holds only its own. Before,
/// each request reserved the whole stage again and the second one failed (`WORKER_LOST`). Over a
/// link of 40 ms a round trip each answer takes over a second, and the two reports overlap in
/// time: both held their stages at once; each answer is the answer alone.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_stage_of_more_than_half_its_memory_serves_two_at_once() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (mut stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        2,
    );
    let limit = 10u64 << 30;
    assert!(STAGE_HELD > limit / 2);
    for stage in &mut stages {
        stage.engine_bytes_limit = starlings_protocol::Decimal(limit);
    }
    let link = Some(Duration::from_millis(20));
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], link, 0);
    let prompts = ["REPEAT abc abd", "REPEAT xyz xya"];
    let together: Vec<String> = thread::scope(|threads| {
        let cluster = &cluster;
        let runs: Vec<_> = prompts
            .iter()
            .map(|prompt| threads.spawn(move || cluster.chat(prompt, 30, (0.0, 1.0, 1), true).0))
            .collect();
        runs.into_iter().map(|run| run.join().unwrap()).collect()
    });
    for sse in &together {
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
    }
    // (each report's span: its end, less its time; a report is logged just after its answer)
    let deadline = Instant::now() + Duration::from_secs(5);
    while cluster.reports().len() < 2 {
        assert!(Instant::now() < deadline, "no reports: {}", cluster.logs());
        thread::sleep(Duration::from_millis(20));
    }
    let spans: Vec<(f64, f64)> = cluster
        .reports()
        .iter()
        .map(|r| {
            let end = r["at"].as_f64().unwrap();
            (end - r["ms"].as_f64().unwrap(), end)
        })
        .collect();
    assert_eq!(spans.len(), 2);
    assert!(
        spans[0].0.max(spans[1].0) < spans[0].1.min(spans[1].1),
        "the two answers did not overlap: {spans:?}"
    );
    for (prompt, sse) in prompts.iter().zip(&together) {
        let (alone, _) = cluster.chat(prompt, 30, (0.0, 1.0, 1), true);
        assert!(
            alone.trim_end().ends_with("data: [DONE]"),
            "{alone}\n{}",
            cluster.logs()
        );
        assert_eq!(sse_text(sse), sse_text(&alone), "{prompt}");
        assert_eq!(sse_text(sse).len(), 30);
    }
    assert_ne!(sse_text(&together[0]), sse_text(&together[1]));
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(
            (&state["requests"], &state["failed_requests"]),
            (&4.into(), &0.into()),
            "{state}"
        );
    }
    cluster.stop();
}

/// #1308 with the stand-in engine, stages of one session: a request that comes while the session
/// is taken waits its turn and is answered (it is not refused); a client that leaves in the middle
/// of its answer, or while it waits, gives its session or its place back, and the next request is
/// answered as alone.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_request_past_the_sessions_waits_and_a_client_that_leaves_gives_its_back()
{
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        1,
    );
    // (over a link of 40 ms a round trip, an answer of 40 tokens takes more than a second)
    let link = Some(Duration::from_millis(20));
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], link, 0);
    let (alone, by_itself) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
    assert!(alone.trim_end().ends_with("data: [DONE]"), "{alone}");
    // N + 1 requests with N = 1 session: the second waits for the first's slow chunk (6.5 s).
    let (first, second) = thread::scope(|threads| {
        let cluster = &cluster;
        let first = threads.spawn(move || cluster.chat("SLOW", 8, (0.0, 1.0, 1), true));
        thread::sleep(Duration::from_millis(500));
        let second = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
        (first.join().unwrap(), second)
    });
    for (sse, _) in [&first, &second] {
        assert!(
            sse.trim_end().ends_with("data: [DONE]"),
            "{sse}\n{}",
            cluster.logs()
        );
    }
    assert_eq!(sse_text(&second.0), sse_text(&alone));
    assert!(
        second.1 > Duration::from_secs(4),
        "it waited: {:?}",
        second.1
    );
    // A client that leaves in the middle of its answer, and one that leaves while it waits.
    // (Not in a slow chunk: a call that runs on well past the longest so far once its request
    // has ended gets the shared engine killed, as before.)
    let open = |text: &str| {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": cluster.manifest, "messages": [{"role": "user", "content": text}],
            "max_tokens": 40, "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": true,
        }))
        .unwrap();
        let address = &cluster.address;
        let mut socket = TcpStream::connect(address).unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", cluster.token.bearer(), body.len()).unwrap();
        socket.write_all(&body).unwrap();
        socket
    };
    let running = open("REPEAT xyz xya");
    thread::sleep(Duration::from_millis(500));
    let waiting = open("REPEAT abc abd");
    thread::sleep(Duration::from_millis(300));
    drop(waiting);
    drop(running);
    let (next, waited) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
    assert!(
        next.trim_end().ends_with("data: [DONE]"),
        "{next}\n{}",
        cluster.logs()
    );
    assert_eq!(sse_text(&next), sse_text(&alone));
    assert!(waited < Duration::from_secs(30), "{waited:?}");
    // and again at once: nothing is left holding the session
    thread::sleep(Duration::from_millis(200));
    let (again, waited) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
    assert_eq!(sse_text(&again), sse_text(&alone));
    // (against the same request alone, for a busy machine takes seconds for that one too)
    assert!(
        waited < by_itself + Duration::from_secs(3),
        "{waited:?}, and {by_itself:?} alone"
    );
    cluster.stop();
}

/// #1316 with the stand-in engine: a client that leaves 0.1 s, 3 s or 6 s into a long engine
/// call (a prompt's chunk of 10 s) ends only its own request. The call is let finish and its
/// session given back; the engine is never killed for it, and the next request, another
/// client's, is answered as alone.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_client_that_leaves_a_long_call_ends_only_its_own_request() {
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        1,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let (alone, _) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
    assert!(alone.trim_end().ends_with("data: [DONE]"), "{alone}");
    let open = |text: &str| {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": cluster.manifest, "messages": [{"role": "user", "content": text}],
            "max_tokens": 8, "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": true,
        }))
        .unwrap();
        let address = &cluster.address;
        let mut socket = TcpStream::connect(address).unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", cluster.token.bearer(), body.len()).unwrap();
        socket.write_all(&body).unwrap();
        socket
    };
    for leave in [100, 3_000, 6_000] {
        let leaving = open("LONG");
        thread::sleep(Duration::from_millis(leave));
        drop(leaving);
        let (next, waited) = cluster.chat("REPEAT abc abd", 12, (0.0, 1.0, 1), true);
        let logs = cluster.logs();
        assert!(
            next.trim_end().ends_with("data: [DONE]"),
            "left at {leave} ms: {next}\n{logs}"
        );
        assert_eq!(sse_text(&next), sse_text(&alone), "left at {leave} ms");
        assert!(
            waited < Duration::from_secs(20),
            "left at {leave} ms: {waited:?}"
        );
        assert!(
            !logs.contains("engine_killed"),
            "left at {leave} ms: the engine was killed\n{logs}"
        );
    }
    cluster.stop();
}

/// #1310 with the stand-in engine: each stage tries where its requests connect (the next
/// stage's data listeners) and says in its samples, which the first machine reads before it
/// says READY, the places it has not reached: here the second stage's is a closed port, named
/// until something listens there; the first stage's, the second stage's listener, is reached.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_stage_says_which_place_it_cannot_reach() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (mut stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        1,
    );
    let closed = stage_port();
    stages[0].reach = vec![stages[1].data_listen];
    stages[1].reach = vec![closed];
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let says = |i: usize| -> Vec<String> {
        let view = cluster
            .authority
            .admin(&["cluster", "resources", &cluster.nodes[i]]);
        let view: serde_json::Value =
            serde_json::from_str(view.strip_prefix("RESOURCES: ").unwrap().trim()).unwrap();
        view["sample"]["capabilities"]["backends"][0]["execution_profiles"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|p| p.as_str())
            .filter(|p| p.starts_with("glyd-reach") || p.starts_with("glyd-unreached"))
            .map(str::to_owned)
            .collect()
    };
    let until = |i: usize, word: &str| {
        let deadline = Instant::now() + Duration::from_secs(30);
        while says(i) != [word] {
            assert!(
                Instant::now() < deadline,
                "stage {i} says {:?}, not {word}\n{}",
                says(i),
                cluster.logs()
            );
            thread::sleep(Duration::from_millis(200));
        }
    };
    until(0, "glyd-reach:ok");
    until(1, &format!("glyd-unreached:{closed}"));
    // (it keeps trying: once something listens there, it says so)
    let listener = TcpListener::bind(closed).unwrap();
    until(1, "glyd-reach:ok");
    drop(listener);
    cluster.stop();
}

/// The stages' data connections over a 40 ms round trip (a relay that delays every byte): each
/// decode step crosses the link once each way, so a token costs one round trip plus engine time.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_decodes_at_one_round_trip_a_token() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
    );
    let rtt = Duration::from_millis(40);
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], Some(rtt / 2), 0);
    let tokens = 40;
    let body = serde_json::json!({
        "model": cluster.manifest, "messages": [{"role": "user", "content": "hello pipeline"}],
        "max_tokens": tokens, "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": true,
    });
    // The quickest stretch of ten tokens. Other work on the machine only ever makes a stretch
    // longer, so a second round trip a token cannot hide, and one stretch with little such work
    // shows that there is none: up to eight answers are asked for it.
    // The limit lies between one round trip with the programs' own work and two round trips.
    let (limit, mut quickest) = (rtt.mul_f64(1.75), Duration::MAX);
    for answer in 0..8 {
        let (reply, _, came) = cluster.asks_timed(&cluster.token, &body);
        assert!(
            reply.starts_with("HTTP/1.1 200") && reply.trim_end().ends_with("data: [DONE]"),
            "{reply}\n{}",
            cluster.logs()
        );
        if answer == 0 {
            let report = &reports_for(&cluster, std::slice::from_ref(&reply))[0];
            assert_eq!(report["stages"][0]["tokens"], tokens);
        }
        // (a letter a token; tokens that are ready together come in one event)
        let events = reply.split("\ndata: ").skip(1).zip(&came);
        let came: Vec<Duration> = events
            .flat_map(|(e, at)| vec![*at; sse_text(&format!("data: {e}")).len()])
            .collect();
        assert_eq!(came.len(), tokens, "{reply}");
        // (no stretch begins with a token that waited for the next)
        let stretches = came.windows(11).filter(|w| w[0] != w[1]);
        let stretch = stretches.map(|w| (w[10] - w[0]) / 10).min();
        let stretch = stretch.unwrap_or(Duration::MAX);
        quickest = quickest.min(stretch);
        eprintln!("LINK answer={answer} between_tokens={stretch:.1?} rtt={rtt:?}");
        if quickest < limit {
            break;
        }
    }
    // Checked on Linux only: a hosted macOS runner measured 249 ms a token here (its sleeps
    // overshoot and the runner is shared).
    if cfg!(target_os = "linux") {
        assert!(
            quickest < limit,
            "{quickest:.1?} from token to token over a round trip of {rtt:?}"
        );
    }
    cluster.stop();
}

/// `cluster COMMAND FILE --approve DIGEST` to a daemon that runs: whether it took the record, and
/// what it said.
#[cfg(feature = "test-backend")]
fn approve_running(
    state: &Path,
    what: &str,
    record: &impl serde::Serialize,
    more: &[&str],
) -> (bool, String) {
    starlings_security::PrivateDir::open(state)
        .unwrap()
        .write_atomic_durable("running.json", &serde_json::to_vec(record).unwrap())
        .unwrap();
    let digest = starlings_protocol::content_hash(record).unwrap();
    let file = state.join("running.json");
    let mut words = vec!["cluster", what, file.to_str().unwrap()];
    words.extend(["--approve", digest.as_str()]);
    words.extend(more);
    let out = command(state, &words);
    let said = [out.stdout, out.stderr].concat();
    (
        out.status.success(),
        String::from_utf8_lossy(&said).into_owned(),
    )
}

/// #200: one coordinator serves two models, each asked by its name with one token, and stops one.
/// A reply that runs then, and a request that waits for its turn, end at once and say so; a
/// request that comes after is answered as for a model that was never there; the first serves on.
/// A token's holder hears the same of a model it may not ask and of one that does not exist.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_one_coordinator_serves_two_models_and_stops_one() {
    use std::io::Write;
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let ranges = [[0, 1], [1, 2]];
    let (first, second) = (root.join("first"), root.join("second"));
    fs::create_dir_all(&first).unwrap();
    fs::create_dir_all(second.join("fixture-model")).unwrap();
    fs::write(second.join("fixture-model/model.safetensors"), "others").unwrap();
    let workload = (128, 4, 32, 90);
    let (stages, manifest, layers) =
        pipeline_stages(&engine, &first, &Default::default(), &ranges, workload);
    let (others, other, _) =
        pipeline_stages(&engine, &second, &Default::default(), &ranges, workload);
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let coordinator = &cluster.authority.state;
    let files = starlings_security::PrivateDir::open(coordinator).unwrap();

    // The same plan for the other model, whose tokens take 0.1 s each.
    let launch = fs::read(coordinator.join("launch.json")).unwrap();
    let mut route: starlings_cli::routes::PipelineRoute = serde_json::from_slice(&launch).unwrap();
    route.plan.manifest_digest = other.clone();
    let plan = serde_json::to_value(&route.plan).unwrap();
    route.plan.plan_digest = starlings_protocol::canonical_digest(&plan, "plan_digest").unwrap();
    for (stage, there) in route.stages.iter_mut().zip(&others) {
        stage.endpoint = there.listen;
        stage.data = delay_proxy(there.data_listen, Duration::from_millis(50));
    }
    // (a lost stage would be waited for)
    route.resume_seconds = 60;

    // Both models for every member; and a token for both, beside the one for the first.
    let scopes = |action: &str| {
        let scope = |model| serde_json::json!({"model": model, "action": action});
        let both = serde_json::json!([scope(&manifest), scope(&other)]);
        files
            .write_atomic_durable("scopes.json", &serde_json::to_vec(&both).unwrap())
            .unwrap();
        coordinator.join("scopes.json")
    };
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(coordinator.join("config.json")).unwrap()).unwrap();
    let members = std::iter::once((saved["node"].as_str().unwrap(), "control"))
        .chain(cluster.nodes.iter().map(|n| (n.as_str(), "infer")));
    for (node, action) in members {
        let file = scopes(action);
        let words = ["cluster", "permissions", node, file.to_str().unwrap()];
        mutation_once(coordinator, &words);
    }
    let (file, saved) = (scopes("infer"), coordinator.join("both.json"));
    let client = cluster.nodes.last().unwrap();
    let words = [file.to_str().unwrap(), "900", saved.to_str().unwrap()];
    mutation_once(
        coordinator,
        &[&["cluster", "token", client][..], &words].concat(),
    );
    observe_active(
        coordinator,
        serde_json::json!({"command": "token_status", "input": saved}),
        "TOKEN_STATUS",
    );
    let both = starlings_security::ClientToken::load(&files, "both.json").unwrap();

    let ask = |token: &starlings_security::ClientToken, model: &str, tokens: u32, stream: bool| {
        let body = serde_json::to_vec(&serde_json::json!({
            "model": model, "messages": [{"role": "user", "content": "hello pipeline"}],
            "max_tokens": tokens, "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": stream,
        }))
        .unwrap();
        let address = &cluster.address;
        let mut socket = TcpStream::connect(address).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", token.bearer(), body.len()).unwrap();
        socket.write_all(&body).unwrap();
        socket
    };
    let rest = |mut socket: TcpStream| {
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        reply
    };
    // An answer without what is the request's own.
    let refused = |token: &starlings_security::ClientToken, model: &str| {
        let reply = rest(ask(token, model, 4, false));
        let (head, body) = reply.split_once("\r\n\r\n").unwrap();
        let mut body: serde_json::Value = serde_json::from_str(body).unwrap();
        body["error"]["request_id"].take();
        (head.lines().next().unwrap().to_owned(), body.to_string())
    };
    let nowhere = starlings_protocol::byte_digest(b"a model that nobody has");
    let served = || {
        let reply = cluster.authority.admin(&["cluster", "pipelines"]);
        let all: Vec<serde_json::Value> =
            serde_json::from_str(reply.trim().strip_prefix("PIPELINES: ").unwrap()).unwrap();
        all
    };
    let becomes = |what: &str, is: &dyn Fn() -> bool| {
        let until = Instant::now() + Duration::from_secs(20);
        while !is() {
            assert!(Instant::now() < until, "{what}\n{}", cluster.logs());
            thread::sleep(Duration::from_millis(100));
        }
    };

    let (taken, said) = approve_running(coordinator, "pipeline", &route, &[]);
    assert!(!taken && said.contains("PIPELINE_REFUSED"), "{said}");
    for streams in [true, false] {
        for (machine, stage) in others.iter().enumerate() {
            let state = &cluster.workers[machine].state;
            becomes("the stage is taken", &|| {
                approve_running(state, "stage", stage, &[]).0
            });
        }
        let (taken, said) = approve_running(coordinator, "pipeline", &route, &["--beside"]);
        assert!(taken, "{said}");
        assert_eq!(served().len(), 2);
        becomes("the second model answers", &|| {
            rest(ask(&both, other.as_str(), 2, false)).starts_with("HTTP/1.1 200")
        });
        assert!(rest(ask(&both, manifest.as_str(), 4, false)).starts_with("HTTP/1.1 200"));

        // The second is served, and one who may not ask it does not learn that.
        let hidden = refused(&cluster.token, other.as_str());
        assert!(hidden.0.starts_with("HTTP/1.1 4"), "{hidden:?}");
        assert_eq!(hidden, refused(&cluster.token, nowhere.as_str()));

        let mut runs = ask(&both, other.as_str(), 90, streams);
        let mut begun = vec![0; if streams { 12 } else { 0 }];
        runs.read_exact(&mut begun).unwrap();
        let of = |what: &str| {
            let all = served();
            let row = all.iter().find(|m| m["model"] == other.as_str()).unwrap();
            row[what].as_u64().unwrap()
        };
        becomes("it runs", &|| of("running") == 1);
        let waits = ask(&both, other.as_str(), 4, false);
        becomes("the next one waits", &|| of("waiting") == 1);
        thread::sleep(Duration::from_millis(500));

        let stopped = Instant::now();
        cluster
            .authority
            .admin(&["cluster", "pipeline-end", other.as_str()]);
        for worker in &cluster.workers {
            worker.admin(&["cluster", "stage-end", other.as_str()]);
        }
        let (runs, waits) = (rest(runs), rest(waits));
        let took = stopped.elapsed();
        const WORDS: &str = "The model was stopped on this cluster";
        assert!(took < Duration::from_secs(4), "{took:?}");
        if streams {
            assert!(
                runs.contains("event: error") && runs.contains(WORDS) && !runs.contains("[DONE]"),
                "{runs}"
            );
        } else {
            assert!(
                runs.starts_with("HTTP/1.1 503") && runs.contains(WORDS),
                "{runs}"
            );
        }
        assert!(
            waits.starts_with("HTTP/1.1 503") && waits.contains(WORDS),
            "{waits}"
        );
        // A moment later it is as one that was never there, and the first serves on.
        assert_eq!(
            refused(&both, other.as_str()),
            refused(&both, nowhere.as_str())
        );
        assert_eq!(served().len(), 1);
        assert!(rest(ask(&both, manifest.as_str(), 4, false)).starts_with("HTTP/1.1 200"));
    }
    cluster.stop();
}

/// #200: the machines of a cluster that serves take a second model while an answer of the first
/// streams: nothing of the first is loaded again, each model has its own place in the machine's
/// sample, a model or a port that is there already is refused in words, and the second goes
/// again without a trace.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_a_machine_takes_a_second_model_beside_the_first() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let ranges = [[0, 1], [1, 2]];
    let (first, second) = (root.join("first"), root.join("second"));
    fs::create_dir_all(&first).unwrap();
    fs::create_dir_all(second.join("fixture-model")).unwrap();
    fs::write(second.join("fixture-model/model.safetensors"), "others").unwrap();
    let workload = (128, 4, 32, 90);
    let (stages, manifest, layers) =
        pipeline_stages(&engine, &first, &Default::default(), &ranges, workload);
    let (others, other, _) =
        pipeline_stages(&engine, &second, &Default::default(), &ranges, workload);
    assert_ne!(manifest, other);
    let rtt = Duration::from_millis(20);
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], Some(rtt), 0);
    let held = |machine: usize| -> Vec<serde_json::Value> {
        let reply = cluster.workers[machine].admin(&["cluster", "stages"]);
        serde_json::from_str(reply.trim().strip_prefix("STAGES: ").unwrap()).unwrap()
    };
    let approve = |machine: usize, route: &starlings_cli::routes::StageRoute| {
        approve_running(&cluster.workers[machine].state, "stage", route, &[])
    };
    let becomes = |machine: usize, what: &str, is: &dyn Fn(&[serde_json::Value]) -> bool| {
        let until = Instant::now() + Duration::from_secs(20);
        while !is(&held(machine)) {
            assert!(Instant::now() < until, "{what}: {:?}", held(machine));
            thread::sleep(Duration::from_millis(150));
        }
    };
    let whole = thread::scope(|threads| {
        let streams = threads.spawn(|| cluster.chat("hello pipeline", 90, (0.0, 1.0, 1), true).0);
        thread::sleep(Duration::from_millis(400));
        for (machine, route) in others.iter().enumerate() {
            let said = approve(machine, route);
            assert!(said.0, "{}", said.1);
        }
        for machine in 0..2 {
            becomes(machine, "both ready", &|all| {
                all.len() == 2
                    && all
                        .iter()
                        .all(|s| s["state"] == "ready" || s["state"] == "serving")
            });
        }
        streams.join().unwrap()
    });
    assert!(
        whole.contains("[DONE]"),
        "the first model's answer was cut: {whole}"
    );
    // (what a machine of one stage says is still the first's)
    let service = cluster.workers[0].admin(&["cluster", "service"]);
    assert!(service.contains("\"requests\":1"), "{service}");
    for (machine, node) in cluster.nodes.iter().take(2).enumerate() {
        let sample = cluster.authority.admin(&["cluster", "resources", node]);
        assert!(
            sample.contains("\"glyd-rangeworker\"") && sample.contains("\"glyd-rangeworker-2\""),
            "machine {machine}: {sample}"
        );
    }
    let (taken, said) = approve(0, &others[0]);
    assert!(!taken && said.contains("STAGE_HELD"), "{said}");
    let third = {
        let mut route = others[0].clone();
        route.model_files_sha256 = starlings_protocol::byte_digest(b"a third model");
        route
    };
    let (taken, said) = approve(0, &third);
    assert!(!taken && said.contains("STAGE_PORT"), "{said}");
    // It goes, and its ports with it; the first one serves on.
    for (machine, route) in others.iter().enumerate() {
        cluster.workers[machine].admin(&["cluster", "stage-end", other.as_str()]);
        becomes(machine, "the second is gone", &|all| all.len() == 1);
        assert_eq!(held(machine)[0]["model"], manifest.as_str());
        assert!(TcpListener::bind(route.listen).is_ok());
    }
    let said = approve(0, &others[0]);
    assert!(said.0, "it may come back: {}", said.1);
    let (reply, _) = cluster.chat("hello pipeline", 4, (0.0, 1.0, 1), false);
    assert!(
        reply.starts_with("HTTP/1.1 200"),
        "{reply}\n{}",
        cluster.logs()
    );
    cluster.stop();
}

/// GLY-188 with a stand-in engine (`starlings rangeworker` in test-backend builds): a request
/// streams through both stage daemons; a chunk that outlives the lease is cancelled and the
/// stage keeps serving; a request whose first stage hangs inside run_chunk fails within its
/// lease, the hung engine is killed once it is silent past the bound of an engine call (75 s),
/// the stage starts a new one by itself (#1316) and serves the next request, and every daemon
/// still stops.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_streams_then_a_hung_stage_fails_within_its_lease() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (64, 4, 32, 16),
    );
    let lifetime_ms = 5000;
    let cluster = pipeline_cluster(&stages, &manifest, layers, lifetime_ms, vec![], None, 0);
    let (sse, _) = cluster.chat("hello pipeline", 8, (0.0, 1.0, 1), true);
    assert!(sse.starts_with("HTTP/1.1 200"), "{sse}");
    assert!(
        sse.trim_end().ends_with("data: [DONE]"),
        "{sse}\n{}",
        cluster.logs()
    );
    assert_eq!(
        sse_text(&sse),
        "ffffffff",
        "eight copies of the fixture's token 5"
    );
    // (its report is logged after the answer has gone out: wait for it, bounded)
    let deadline = Instant::now() + Duration::from_secs(10);
    while cluster.reports().is_empty() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    let report = &cluster.reports()[0];
    let [head, tail] = [&report["stages"][0], &report["stages"][1]];
    assert_eq!(report["finish"], "length");
    // "hello pipeline" is 15 ids; both stages ran the prompt in chunks of 4 and 7 decodes.
    for stage in [head, tail] {
        assert_eq!(stage["prefill_steps"], 4, "{stage}");
        assert_eq!(stage["decode_steps"], 7, "{stage}");
        assert_eq!(stage["rows"], 22, "{stage}");
        assert_eq!(stage["ended_tokens"], 22, "{stage}");
        assert_eq!(stage["session_idle"], true);
        assert_eq!(stage["tokens"], 8);
    }
    assert_eq!(head["tokens_sha256"], tail["tokens_sha256"]);

    // A first-stage chunk outlives the lease: the request fails in time, the chunk is
    // cancelled rather than killed, and the warm stage serves the next request.
    thread::sleep(Duration::from_millis(200));
    let (failed, elapsed) = cluster.chat("SLOW", 8, (0.0, 1.0, 1), true);
    assert!(failed_before_or_after_text(&failed), "{failed}");
    assert!(
        elapsed < Duration::from_millis(u64::from(lifetime_ms) + 3000),
        "failed after {elapsed:?}"
    );
    // The coordinator holds its slot for the stages' teardown after a failure.
    thread::sleep(Duration::from_secs(6));
    assert_eq!(
        stage_state(&cluster.workers[0])["state"],
        "ready",
        "{}",
        cluster.logs()
    );
    let (again, _) = cluster.chat("hello again", 8, (0.0, 1.0, 1), true);
    assert!(
        again.trim_end().ends_with("data: [DONE]"),
        "{again}\n{}",
        cluster.logs()
    );
    assert_eq!(sse_text(&again), "ffffffff");

    // The first stage's engine hangs in its prompt chunk.
    thread::sleep(Duration::from_millis(200));
    let (failed, elapsed) = cluster.chat("HANG", 8, (0.0, 1.0, 1), true);
    assert!(failed_before_or_after_text(&failed), "{failed}");
    assert!(
        elapsed < Duration::from_millis(u64::from(lifetime_ms) + 3000),
        "failed after {elapsed:?}"
    );
    // Silent past the bound of an engine call, the hung engine is killed and the stage starts a
    // new one by itself; the next request is served with no daemon restarted.
    let deadline = Instant::now() + Duration::from_secs(120);
    while !cluster.logs().contains("STAGE_ENGINE_RESTART layers=0..1")
        || stage_state(&cluster.workers[0])["state"] != "ready"
    {
        assert!(
            Instant::now() < deadline,
            "{}\n{}",
            stage_state(&cluster.workers[0]),
            cluster.logs()
        );
        thread::sleep(Duration::from_millis(250));
    }
    assert!(cluster.logs().contains("step=engine_killed"));
    thread::sleep(Duration::from_secs(1));
    let (after, _) = cluster.chat("hello after", 8, (0.0, 1.0, 1), true);
    assert!(
        after.trim_end().ends_with("data: [DONE]"),
        "{after}\n{}",
        cluster.logs()
    );
    assert_eq!(sse_text(&after), "ffffffff");
    cluster.stop();
}

/// GLY-188 on real hardware: a coordinator and two stage daemons (or more: STARLINGS_RANGE_CUTS)
/// serve one chat request through `glyd-engine rangeworker` stages, then the whole model runs the same prompt directly and
/// must give the same tokens. Runs only with STARLINGS_RANGE_ENGINE and STARLINGS_RANGE_MODEL
/// (GLYD_GPU_LIB is passed to the engine); the caller holds the GPU lock. Token digests are in
/// the coordinator's log only in test-backend builds. Unix only, as its whole-model reference
/// (`whole_model_reference`) is: the engine runs here on Linux and macOS.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn real_pipeline_daemons_generate_through_two_stages_like_the_whole_model() {
    use starlings_protocol::*;
    let (Ok(engine), Ok(model)) = (
        std::env::var("STARLINGS_RANGE_ENGINE"),
        std::env::var("STARLINGS_RANGE_MODEL"),
    ) else {
        return;
    };
    let new: u32 = std::env::var("STARLINGS_RANGE_NEW").map_or(48, |v| v.parse().unwrap());
    // A nonzero temperature draws on the last stage from (seed, step, logits), so the whole
    // model with the same settings must still give the same tokens.
    let temperature: f64 =
        std::env::var("STARLINGS_RANGE_TEMPERATURE").map_or(0.0, |v| v.parse().unwrap());
    let (top_p, seed) = (if temperature == 0.0 { 1.0 } else { 0.9 }, 7);
    let text = std::env::var("STARLINGS_RANGE_TEXT")
        .unwrap_or_else(|_| "Explain in three sentences why the sky is blue.".into());
    let engine = PathBuf::from(engine).canonicalize().unwrap();
    let model = PathBuf::from(model).canonicalize().unwrap();
    let environment: std::collections::BTreeMap<String, String> = std::env::var("GLYD_GPU_LIB")
        .into_iter()
        .map(|lib| ("GLYD_GPU_LIB".to_owned(), lib))
        .collect();
    let (context, chunk, max_prompt, max_output) = (1024, 32, 768, 256);
    // STARLINGS_RANGE_CUTS: where the model is cut, "16" (two stages of the 9B, the default) or
    // "2,4" (three stages of a six-layer model); STARLINGS_RANGE_LAYERS: its layers (32).
    let cuts: Vec<u32> = std::env::var("STARLINGS_RANGE_CUTS")
        .unwrap_or_else(|_| "16".into())
        .split(',')
        .map(|c| c.parse().unwrap())
        .collect();
    let total: u32 = std::env::var("STARLINGS_RANGE_LAYERS").map_or(32, |v| v.parse().unwrap());
    let bounds: Vec<u32> = std::iter::once(0).chain(cuts).chain([total]).collect();
    let ranges: Vec<[u32; 2]> = bounds.windows(2).map(|w| [w[0], w[1]]).collect();
    // STARLINGS_RANGE_SESSIONS=N: each stage serves N requests at once (GLY-190, #200).
    let sessions: u32 = std::env::var("STARLINGS_RANGE_SESSIONS").map_or(1, |v| v.parse().unwrap());
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &environment,
        &ranges,
        (context, chunk, max_prompt, max_output),
        sessions,
    );
    assert_eq!(
        layers,
        ranges.last().unwrap()[1],
        "STARLINGS_RANGE_CUTS is for a model of another layer count"
    );
    // STARLINGS_RANGE_SHARDED=1 (#1316): each stage on its own copy of the model in the Hub
    // cache's layout, a file a layer, a byte changed in a file of another stage's layers on every
    // copy; each stage reads and verifies the files of its layers alone, its engine opens no
    // other, and the answer is still the whole model's (from the model as made). Then a byte
    // changed in a stage's own file: that stage refuses to start.
    let reference_stage = stages[0].clone();
    // (Linux alone: elsewhere a blob's name is never taken, and every stage reads every file)
    let sharded = cfg!(target_os = "linux")
        && std::env::var("STARLINGS_RANGE_SHARDED").is_ok_and(|v| v == "1");
    let shard_root = private_tempdir().unwrap();
    let (stages, manifest) = match sharded {
        true => sharded_stages(&engine, &model, stages, shard_root.path()),
        false => (stages, manifest),
    };
    let build = stages[0].executable_sha256.clone();
    // The model's end-of-text and end-of-turn IDs end an answer.
    let config: serde_json::Value =
        serde_json::from_slice(&fs::read(model.join("config.json")).unwrap()).unwrap();
    // (a small random model of another layout made by the engine may have no tokenizer_config.json)
    let tokenizer: serde_json::Value = fs::read(model.join("tokenizer_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default();
    // (a small random model made by the engine has no added_tokens_decoder: its generation
    // config names its end)
    let none = serde_json::Map::new();
    let mut stop_tokens: Vec<u32> = tokenizer["added_tokens_decoder"]
        .as_object()
        .unwrap_or(&none)
        .iter()
        .filter(|(_, t)| ["<|endoftext|>", "<|im_end|>"].contains(&t["content"].as_str().unwrap()))
        .map(|(id, _)| id.parse().unwrap())
        .collect();
    // (a number or a list, in the config's text_config or at its top)
    for eos in [
        &config["text_config"]["eos_token_id"],
        &config["eos_token_id"],
    ] {
        let ids = eos.as_array().cloned().unwrap_or_else(|| vec![eos.clone()]);
        stop_tokens.extend(ids.iter().filter_map(|t| t.as_u64()).map(|t| t as u32));
    }
    if let Some(eos) = fs::read(model.join("generation_config.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|g| g["eos_token_id"].as_u64())
    {
        stop_tokens.push(eos as u32);
    }
    stop_tokens.sort_unstable();
    stop_tokens.dedup();

    let cluster = pipeline_cluster(
        &stages,
        &manifest,
        layers,
        60_000,
        stop_tokens.clone(),
        link_delay(),
        std::env::var("STARLINGS_RANGE_DRAFTS").map_or(0, |v| v.parse().unwrap()),
    );
    let (sse, elapsed) = cluster.chat(&text, new, (temperature, top_p, seed), true);
    assert!(sse.starts_with("HTTP/1.1 200"), "{sse}");
    assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
    let answer = sse_text(&sse);
    // The same prompt again, its answer not streamed: it goes on from the sessions of the first.
    thread::sleep(Duration::from_millis(200));
    let (json, _) = cluster.chat(&text, new, (temperature, top_p, seed), false);
    let body: serde_json::Value =
        serde_json::from_str(json.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    // (the coordinator logs a request's report after its answer has gone out: a fast answer can
    // be read here before its line is written, as glm(2) on an L4 was; wait for it, bounded)
    let deadline = Instant::now() + Duration::from_secs(10);
    while cluster.reports().len() < 2 && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    let reports = cluster.reports();
    assert_eq!(reports.len(), 2, "{reports:?}");
    let report = reports[0].clone();
    let all = report["stages"].as_array().unwrap();
    assert_eq!(all.len(), ranges.len());
    let (head, tail) = (&all[0], &all[ranges.len() - 1]);
    for (stage, layers) in all.iter().zip(&ranges) {
        assert_eq!(stage["layers"], serde_json::json!(layers));
        assert_eq!(stage["session_idle"], true, "{stage}");
        assert_eq!(stage["refused_connections"], 0, "{stage}");
        assert!(stage["rows"].as_u64().unwrap() > 0);
        // every stage held the same positions (a middle stage too)
        assert_eq!(stage["rows"], head["rows"], "{stage}");
    }
    assert_eq!(head["first"], true);
    assert_eq!(tail["last"], true);
    assert_eq!(head["tokens_sha256"], tail["tokens_sha256"]);
    let tokens = head["tokens"].as_u64().unwrap() as u32;
    let prompt_len = head["prompt_tokens"].as_u64().unwrap() as u32;
    // Both stages ran the prompt, then each decode step's token and its drafts (GLY-360).
    let number = |v: &serde_json::Value| v.as_u64().unwrap();
    let (rows, ended) = (number(&head["rows"]), number(&head["ended_tokens"]));
    let drafted = number(&head["drafted"]);
    assert_eq!(
        rows,
        u64::from(prompt_len) + number(&head["decode_steps"]) + drafted
    );
    assert_eq!(
        (&tail["rows"], &tail["ended_tokens"]),
        (&head["rows"], &head["ended_tokens"])
    );
    if drafted == 0 {
        // Every answer token but the last, and the ended session held exactly those.
        assert_eq!(rows, u64::from(prompt_len + tokens - 1));
        assert_eq!(ended, rows);
    } else {
        // The ended session held the kept positions and the last step's rows past them.
        assert!((u64::from(prompt_len + tokens - 1)..=rows).contains(&ended));
    }
    // (the same tokens are the same text, and others may be too; that they are the whole model's
    // that goes on so: below)
    let again = reports[1]["stages"][0]["tokens_sha256"].clone();
    let content = &body["choices"][0]["message"]["content"];
    if again == head["tokens_sha256"] {
        assert_eq!(content, answer.as_str());
    }
    // Where the stages copy the model's recurrent states: as far as the place of the copy in the
    // first prompt (none of it where it has none). Else all of the prompt but its last token, or
    // none of it where the model goes on at a session's end alone.
    let copies = copies_states(&reference_stage);
    let copied = u64::from(starlings_cli::pipeline::copy_after(prompt_len, 0, 0, chunk));
    let kept = number(&reports[1]["kept_tokens"]);
    println!("REAL kept={kept} of {prompt_len}, states copied: {copies}");
    match copies {
        true => assert_eq!(kept, copied),
        false => assert!([0, u64::from(prompt_len) - 1].contains(&kept), "{kept}"),
    }
    for worker in &cluster.workers {
        let state = stage_state(worker);
        assert_eq!(state["requests"], 2, "{state}");
        assert_eq!(state["failed_requests"], 0, "{state}");
    }
    // Several requests at once: each answer is the same prompt's alone afterwards (and the whole
    // model's, below). Each has a salt of its own, so that all of them read their whole prompts.
    let asks_anew = |salt: String| {
        let cluster = &cluster;
        move |p: &str| {
            let body = serde_json::json!({
                "model": cluster.manifest, "messages": [{"role": "user", "content": p}],
                "max_tokens": new, "stream": true, "temperature": temperature, "top_p": top_p,
                "seed": seed, "cache_salt": format!("{salt} {}", p.len()),
            });
            cluster.asks(&cluster.token, &body).0
        }
    };
    let mut together = serde_json::Value::Null;
    let texts = texts_of(&text, sessions);
    if sessions > 1 {
        let started = Instant::now();
        let at_once = all_at_once(&texts, asks_anew("at once".into()));
        let at_once_ms = started.elapsed().as_secs_f64() * 1e3;
        let reports = reports_of(&cluster, 2 + texts.len());
        let rows = rows_a_pass(&reports[2..]);
        let started = Instant::now();
        let ask = asks_anew("alone".into());
        let alone: Vec<String> = texts.iter().map(|p| ask(p)).collect();
        let one_by_one_ms = started.elapsed().as_secs_f64() * 1e3;
        for (b, a) in at_once.iter().zip(&alone) {
            assert!(
                b.trim_end().ends_with("data: [DONE]"),
                "{b}\n{}",
                cluster.logs()
            );
            assert_eq!(sse_text(b), sse_text(a));
        }
        // (by their tokens: a random model's text can be empty)
        let reports = reports_of(&cluster, 2 + 2 * texts.len());
        let (among, alone) = reports[2..].split_at(texts.len());
        for head in alone.iter().map(|r| &r["stages"][0]) {
            let beside = tokens_of(among, head["prompt_sha256"].as_str().unwrap());
            assert_eq!(beside, [head["tokens_sha256"].as_str().unwrap()], "{head}");
        }
        eprintln!(
            "AT_ONCE users={sessions} ms={at_once_ms:.0} one_by_one_ms={one_by_one_ms:.0} \
             rows_a_pass={rows:?}"
        );
        together = serde_json::json!({"users": sessions, "at_once_ms": at_once_ms,
            "one_by_one_ms": one_by_one_ms, "rows_a_pass": rows, "answers_equal": true});
    }
    // (these alone: the first of the prompts was asked before them too, and gone on from)
    let every = &reports_of(&cluster, 2 + if sessions > 1 { 2 * texts.len() } else { 0 })[2..];
    assert!(every.iter().all(|r| r["kept_tokens"] == 0), "{every:?}");
    // That conversation's next turn goes on from what the stages hold of it; under a salt of its own
    // it reads all of the prompt (the control). Each answer is the whole model's that runs so (below).
    let ask = |turns: serde_json::Value, salt: &str| {
        let body = serde_json::json!({
            "model": cluster.manifest, "messages": turns, "max_tokens": new, "stream": true,
            "temperature": temperature, "top_p": top_p, "seed": seed, "cache_salt": salt,
        });
        let started = Instant::now();
        let (sse, _) = cluster.asks(&cluster.token, &body);
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let ended = sse.trim_end().ends_with("data: [DONE]");
        assert!(ended, "{sse}\n{}", cluster.logs());
        let report = &reports_for(&cluster, std::slice::from_ref(&sse))[0];
        let (kept, prompt) = (number(&report["kept_tokens"]), &report["prompt_tokens"]);
        let tokens = &report["stages"][0]["tokens_sha256"];
        let run = serde_json::json!({
            "kept": kept, "prompt_tokens": prompt, "ms": ms, "tokens_sha256": tokens,
        });
        (sse_text(&sse), kept, run)
    };
    let mut turns = vec![serde_json::json!({"role": "user", "content": text})];
    let (first, _, _) = ask(turns.clone().into(), "one");
    assert_eq!(first, answer);
    turns.push(serde_json::json!({"role": "assistant", "content": answer}));
    turns.push(serde_json::json!({"role": "user", "content": "And at night?"}));
    let (next, found, on) = ask(turns.clone().into(), "one");
    let (control, none, anew) = ask(turns.into(), "another");
    println!("REAL next turn {on}, read anew {anew}");
    assert_eq!(none, 0, "another salt finds nothing");
    // (a model that can go back inside a conversation, as the same prompt again showed, does here)
    assert!(kept == 0 || found > 0, "{on}");
    // (with recurrent states: at the first turn's end, or at its copy where the next prompt parts
    // from its answer)
    assert!(!copies || [copied, ended].contains(&found), "{on}");
    // Free the GPU before the whole-model reference.
    cluster.stop();

    // The whole model, the same requests in the same order: the prompt, the prompt again, and the
    // next turn after the first answer, each going on where the stages did; then that turn anew.
    let first_turn = vec![("user", text.as_str())];
    let next_turn = vec![
        ("user", text.as_str()),
        ("assistant", answer.as_str()),
        ("user", "And at night?"),
    ];
    let asked = [
        (first_turn.clone(), 0),
        (first_turn.clone(), kept as u32),
        (first_turn, 0),
        (next_turn.clone(), found as u32),
        (next_turn, 0),
    ];
    let sampled = (temperature, top_p, seed);
    let wholes = whole_model_replies(&reference_stage, layers, &asked, new, sampled, &stop_tokens);
    let (prompt, reference, whole_ms) = wholes[0].clone();
    let digest =
        |ids: &[u32]| byte_digest(&ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>());
    assert_eq!(head["prompt_sha256"], serde_json::json!(digest(&prompt)));
    let equal = head["tokens_sha256"] == serde_json::json!(digest(&reference))
        && tokens as usize == reference.len();
    for (what, got, i) in [
        ("the same prompt again", &again, 1),
        ("the next turn", &on["tokens_sha256"], 3),
        ("the next turn, read anew", &anew["tokens_sha256"], 4),
    ] {
        let same = *got == serde_json::json!(digest(&wholes[i].1));
        println!("REAL {what}: the whole model's that runs so: {same}");
        assert!(same, "{what}: not the whole model's tokens that runs so");
    }
    // Each of the several prompts: its answer among the others, and the one alone, are the whole
    // model's tokens.
    let mut whole_equal = 0;
    for text in texts.iter().filter(|_| sessions > 1) {
        let (prompt, reference, _) = whole_model_reference(
            &reference_stage,
            layers,
            text,
            new,
            (temperature, top_p, seed),
            &stop_tokens,
        );
        let runs = tokens_of(every, &digest(&prompt).to_string());
        assert_eq!(runs.len(), 2, "{text}");
        whole_equal += u32::from(runs.iter().all(|t| *t == digest(&reference).to_string()));
    }
    let equal = equal && (sessions == 1 || whole_equal == sessions);
    let record = serde_json::json!({
        "test": "real_pipeline_daemons_generate_through_two_stages_like_the_whole_model",
        "engine_sha256": build,
        "model": model,
        "layout": stages[0].layout,
        "fp8_coded": stages[0].fp8_coded,
        "ranges": ranges,
        "sessions": sessions,
        "manifest": manifest,
        "prompt_text": text,
        "prompt_tokens": prompt_len,
        "chunk_tokens": chunk,
        "max_tokens": new,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        "stop_tokens": stop_tokens,
        "pipeline_tokens": tokens,
        "pipeline_tokens_sha256": head["tokens_sha256"],
        "whole_tokens": reference.len(),
        "whole_tokens_sha256": digest(&reference),
        "tokens_equal": equal,
        "answer": answer,
        "client_stream_ms": elapsed.as_secs_f64() * 1e3,
        "whole_model_ms": whole_ms,
        "pipeline_reports": reports,
        "at_once": together,
        "at_once_equal_to_whole": whole_equal,
        "next_turn": {"on": on, "anew": anew, "same_text": next == control},
        "sharded": sharded,
    });
    println!("{record}");
    if let Ok(path) = std::env::var("STARLINGS_RANGE_RECORD") {
        fs::write(path, serde_json::to_vec_pretty(&record).unwrap()).unwrap();
    }
    assert!(equal, "pipeline tokens differ from the whole model");
    if sharded {
        // (a byte of a stage's own file changed on its machine: refused before it loads)
        for (k, stage) in stages.iter().enumerate() {
            let own = format!("model-layer-{}.safetensors", stage.layers[0]);
            change_blob(&stage.model, &own);
            let state = shard_root.path().join(format!("launch{k}"));
            fs::create_dir_all(&state).unwrap();
            let stop = std::sync::atomic::AtomicBool::new(false);
            let started =
                starlings_cli::pipeline::Warm::launch(stage, &state.join("engine"), &state, &stop)
                    .map(|warm| warm.stop_engine());
            assert!(
                started.is_err(),
                "stage {k} started with its own file changed"
            );
            change_blob(&stage.model, &own);
        }
        println!(
            "{}",
            serde_json::json!({"test": "own_file_changed", "refused": stages.len()})
        );
    }
}

/// #1316: `stages` each on its own copy of `model` (one file, as the engine's random models are)
/// under `root`, in the Hub cache's layout: a file a layer (`model-layer-N.safetensors`, by
/// `layers.N.` in a tensor's name) and one of the rest, each a blob named by its SHA-256, and an
/// index. On each copy a byte changed in a file the stage's engine withholds (another stage's), where
/// it withholds one (a stage of a small model may read every file: its layers, the two either side
/// and the first; and a model whose stages' loader reads every layer, the plain dense kind's, reads
/// every file on every stage). The stages, described again, and the copies' digest (as made).
#[cfg(all(feature = "test-backend", unix))]
fn sharded_stages(
    engine: &Path,
    model: &Path,
    stages: Vec<starlings_cli::routes::StageRoute>,
    root: &Path,
) -> (
    Vec<starlings_cli::routes::StageRoute>,
    starlings_protocol::Digest,
) {
    use starlings_adapters::partial::glyd;
    let bytes = fs::read(model.join("model.safetensors")).unwrap();
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let data = &bytes[8 + n..];
    let mut shards: std::collections::BTreeMap<String, Vec<(&String, &serde_json::Value)>> =
        Default::default();
    for (name, t) in header.iter().filter(|(k, _)| *k != "__metadata__") {
        let layer = name
            .split_once("layers.")
            .and_then(|(_, r)| r.split('.').next()?.parse::<u32>().ok());
        let file = layer.map_or("model-rest.safetensors".into(), |l| {
            format!("model-layer-{l}.safetensors")
        });
        shards.entry(file).or_default().push((name, t));
    }
    let copy = |at: &Path| -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let (blobs, snapshot) = (at.join("blobs"), at.join("snapshots/rev"));
        fs::create_dir_all(&blobs).unwrap();
        fs::set_permissions(&blobs, fs::Permissions::from_mode(0o755)).unwrap();
        fs::create_dir_all(&snapshot).unwrap();
        for e in fs::read_dir(model).unwrap() {
            let e = e.unwrap();
            let name = e.file_name().into_string().unwrap();
            if e.file_type().unwrap().is_file() && !name.ends_with(".safetensors") {
                fs::copy(e.path(), snapshot.join(&name)).unwrap();
            }
        }
        let mut map = serde_json::Map::new();
        for (file, tensors) in &shards {
            let (mut head, mut body) = (serde_json::Map::new(), Vec::new());
            for (name, t) in tensors {
                let o = t["data_offsets"].as_array().unwrap();
                let (a, b) = (
                    o[0].as_u64().unwrap() as usize,
                    o[1].as_u64().unwrap() as usize,
                );
                let mut t = (*t).clone();
                t["data_offsets"] = serde_json::json!([body.len(), body.len() + b - a]);
                body.extend_from_slice(&data[a..b]);
                head.insert((*name).clone(), t);
                map.insert((*name).clone(), file.as_str().into());
            }
            let head = serde_json::to_vec(&head).unwrap();
            let mut out = (head.len() as u64).to_le_bytes().to_vec();
            out.extend(head);
            out.extend(body);
            let sha = starlings_protocol::byte_digest(&out);
            fs::write(blobs.join(sha.as_str()), out).unwrap();
            fs::set_permissions(blobs.join(sha.as_str()), fs::Permissions::from_mode(0o644))
                .unwrap();
            std::os::unix::fs::symlink(
                format!("../../blobs/{}", sha.as_str()),
                snapshot.join(file),
            )
            .unwrap();
        }
        fs::write(
            snapshot.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": map})).unwrap(),
        )
        .unwrap();
        snapshot
    };
    let copies: Vec<PathBuf> = (0..stages.len())
        .map(|k| copy(&root.join(format!("machine{k}"))))
        .collect();
    let manifest = starlings_cli::model_files::digest(&copies[0]).unwrap();
    let private = root.join("describe");
    let mut withholding = 0;
    let stages: Vec<_> = stages
        .into_iter()
        .zip(&copies)
        .map(|(mut stage, copy)| {
            stage.model = copy.clone();
            stage.model_files_sha256 = manifest.clone();
            let (process, mut stdout, mut stdin) = glyd::RangeProcess::spawn(
                engine,
                &stage.executable_sha256,
                &stage.arguments(),
                &stage.environment,
                stage.gpu_library_sha256.as_ref(),
                &private,
            )
            .unwrap();
            let d = glyd::describe(&mut stdout, &mut stdin).unwrap();
            process.stop();
            let withheld = d["files"]["withheld"].as_array().unwrap();
            assert_eq!(d["files"]["all"], withheld.is_empty(), "{d}");
            if let Some(file) = withheld.first() {
                change_blob(copy, file.as_str().unwrap());
                withholding += 1;
            }
            stage.descriptor = glyd::descriptor_digest(&d).unwrap();
            stage
        })
        .collect();
    println!(
        "{}",
        serde_json::json!({"test": "sharded_stages", "withholding": withholding})
    );
    (stages, manifest)
}

/// The prompts of `n` requests that run at once: `text`, and the same with more after it, each of
/// a length of its own.
#[cfg(all(feature = "test-backend", unix))]
fn texts_of(text: &str, n: u32) -> Vec<String> {
    (0..n as usize)
        .map(|i| {
            let more = " Then name a river and a fact about it.".repeat(i);
            format!("{text}{more}")
        })
        .collect()
}

/// Every one of `texts` asked at once: the replies, in their order.
#[cfg(all(feature = "test-backend", unix))]
fn all_at_once(texts: &[String], ask: impl Fn(&str) -> String + Sync) -> Vec<String> {
    thread::scope(|threads| {
        let ask = &ask;
        let runs: Vec<_> = texts
            .iter()
            .map(|text| threads.spawn(move || ask(text)))
            .collect();
        runs.into_iter().map(|run| run.join().unwrap()).collect()
    })
}

/// The coordinator's reports once there are `n` (each is logged after its answer has gone out).
#[cfg(all(feature = "test-backend", unix))]
fn reports_of(cluster: &PipelineCluster, n: usize) -> Vec<serde_json::Value> {
    let deadline = Instant::now() + Duration::from_secs(10);
    while cluster.reports().len() < n && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(20));
    }
    let reports = cluster.reports();
    assert_eq!(reports.len(), n, "{reports:?}");
    reports
}

/// The reports of `answers` (streams as the clients got them), once the last of each is there: it
/// is logged after its answer has gone out.
#[cfg(feature = "test-backend")]
fn reports_for(cluster: &PipelineCluster, answers: &[String]) -> Vec<serde_json::Value> {
    let id = |sse: &String| -> serde_json::Value {
        let first = sse.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
        serde_json::from_str::<serde_json::Value>(first).unwrap()["id"].clone()
    };
    let ids: Vec<_> = answers.iter().map(id).collect();
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let mut reports = cluster.reports();
        reports.retain(|report| ids.contains(&report["id"]));
        let ended = reports.iter().filter(|r| r["finish"] != "paused").count();
        if ended == ids.len() {
            return reports;
        }
        assert!(Instant::now() < deadline, "{ended} of {ids:?}: {reports:?}");
        thread::sleep(Duration::from_millis(20));
    }
}

/// The mean rows of a pass of next tokens on each stage while the requests of `reports` ran.
#[cfg(feature = "test-backend")]
fn rows_a_pass(reports: &[serde_json::Value]) -> Vec<f64> {
    let stages = reports[0]["stages"].as_array().unwrap().len();
    (0..stages)
        .map(|stage| {
            let sum = |key: &str| -> f64 {
                let each = reports.iter().map(|r| r["stages"][stage][key].as_f64());
                each.map(Option::unwrap).sum()
            };
            sum("pass_rows") / sum("passes")
        })
        .collect()
}

/// The digest of the answer's tokens of every request in `reports` with this prompt.
#[cfg(all(feature = "test-backend", unix))]
fn tokens_of(reports: &[serde_json::Value], prompt_sha256: &str) -> Vec<String> {
    let heads = reports.iter().map(|r| &r["stages"][0]);
    heads
        .filter(|head| head["prompt_sha256"] == prompt_sha256)
        .map(|head| head["tokens_sha256"].as_str().unwrap().to_owned())
        .collect()
}

/// The whole model's tokens for `text` in one process: one session of `stage`'s engine over all
/// `layers` (the cluster's stages' reference), greedy or sampled as given, ending at a stop
/// token or `new` tokens. Also the prompt's ids and the run's milliseconds.
#[cfg(all(feature = "test-backend", unix))]
fn whole_model_reference(
    stage: &starlings_cli::routes::StageRoute,
    layers: u32,
    text: &str,
    new: u32,
    sampling: (f64, f64, u32),
    stop_tokens: &[u32],
) -> (Vec<u32>, Vec<u32>, f64) {
    let asked = [(vec![("user", text)], 0)];
    whole_model_replies(stage, layers, &asked, new, sampling, stop_tokens).remove(0)
}

/// Whether the engine of `stage` copies its model's recurrent states aside in a prompt, for a run
/// that goes back there: by its own description, which loads nothing.
#[cfg(all(feature = "test-backend", unix))]
fn copies_states(stage: &starlings_cli::routes::StageRoute) -> bool {
    use starlings_adapters::partial::glyd;
    let (process, mut stdout, mut stdin) = glyd::RangeProcess::spawn(
        &stage.executable,
        &stage.executable_sha256,
        &stage.arguments(),
        &stage.environment,
        stage.gpu_library_sha256.as_ref(),
        &std::env::temp_dir().join("starlings-described-engine"),
    )
    .unwrap();
    let described = glyd::describe(&mut stdout, &mut stdin).unwrap();
    process.stop();
    described["state"]["marks"] == true
}

/// The whole model in one process, one request after another: each one's prompt and reply, and
/// the milliseconds it ran. A
/// request is its turns and how many of the tokens before it goes on after, as a stage does (0:
/// it is read from its first token). So a reply is compared with that of the same rows in the
/// same chunks: a last token read by itself may differ in its last bits from one read among others.
#[cfg(all(feature = "test-backend", unix))]
fn whole_model_replies(
    stage: &starlings_cli::routes::StageRoute,
    layers: u32,
    asked: &[(Vec<(&str, &str)>, u32)],
    new: u32,
    (temperature, top_p, seed): (f64, f64, u32),
    stop_tokens: &[u32],
) -> Vec<(Vec<u32>, Vec<u32>, f64)> {
    use starlings_adapters::partial::glyd::{self, Event, Output};
    use starlings_protocol::*;
    let (engine, build) = (&stage.executable, &stage.executable_sha256);
    let (context, chunk, max_prompt, max_output) = (
        stage.context_tokens,
        stage.chunk_tokens,
        stage.max_prompt_tokens,
        stage.max_output_tokens,
    );
    let mut whole = stage.clone();
    whole.layers = [0, layers];
    // The reference is one session of the whole model.
    (whole.sessions, whole.more_data_listen) = (1, vec![]);
    let (process, mut stdout, mut stdin) = glyd::RangeProcess::spawn(
        engine,
        build,
        &whole.arguments(),
        &whole.environment,
        whole.gpu_library_sha256.as_ref(),
        &std::env::temp_dir().join("starlings-reference-engine"),
    )
    .unwrap();
    let d = glyd::describe(&mut stdout, &mut stdin).unwrap();
    let copies = d["state"]["marks"] == true;
    let workload = ProfileWorkload {
        context_tokens: BoundedU32::new(context).unwrap(),
        prompt_tokens: BoundedU32::new(max_prompt).unwrap(),
        output_tokens: BoundedU32::new(max_output).unwrap(),
        prefill_chunk_tokens: BoundedU32::new(chunk).unwrap(),
        sessions: BoundedU32::new(1).unwrap(),
    };
    let (contract, first, last, vocabulary) = glyd::range_boundary(
        &d,
        build,
        "glyd-range",
        "qwen35-residual-mlp-bf16",
        workload,
    )
    .unwrap();
    assert!(first && last);
    let mut worker = glyd::Worker::new(
        stdout,
        stdin,
        glyd::Approval {
            descriptor: glyd::descriptor_digest(&d).unwrap(),
            boundary: contract.clone(),
            engine_bytes_limit: 15 << 30,
            payload_bytes_limit: 128 << 20,
            first,
            last,
            vocabulary,
        },
        FixtureMode::Reject,
    )
    .unwrap();
    worker.describe().unwrap();
    assert!(matches!(worker.receive().unwrap(), Event::Described));
    worker.prepare().unwrap();
    assert!(matches!(worker.receive().unwrap(), Event::Prepared(_)));
    worker.commit().unwrap();
    assert!(matches!(worker.receive().unwrap(), Event::Committed));
    let mut template: TensorHeader = decode(
        include_bytes!("../../../examples/tensor-header.json"),
        FixtureMode::Simulation,
    )
    .unwrap();
    template.plan_digest = byte_digest(b"whole-model reference run");
    let mut open: Option<String> = None;
    // The tokens after which the open session's recurrent states were copied (0: none).
    let mut copied = 0;
    let mut replies = Vec::new();
    for (turns, kept) in asked {
        worker.tokenize_chat(turns).unwrap();
        let Event::Tokens(prompt) = worker.receive().unwrap() else {
            panic!("tokenize");
        };
        template.generation_id = uuid::Uuid::new_v4().to_string().parse().unwrap();
        let bounds = (prompt.len() as u32, new);
        let sampling = Some(Sampling {
            profile: "sample-v1".into(),
            temperature,
            top_p,
            seed: BoundedU32::new(seed).unwrap(),
            top_k: None,
            min_p: None,
        });
        let session = match open.take() {
            Some(before) if *kept > 0 => {
                worker.go_back(&before, *kept).unwrap();
                let Event::Back { session, tokens } = worker.receive().unwrap() else {
                    panic!("go_back")
                };
                assert_eq!(tokens, *kept);
                worker
                    .adopt(
                        &session,
                        (&template).into(),
                        bounds.0,
                        bounds.1,
                        sampling,
                        0,
                    )
                    .unwrap();
                session
            }
            before => {
                assert_eq!(*kept, 0, "nothing to go on from");
                if let Some(before) = before {
                    worker.end_session(&before).unwrap();
                    assert!(matches!(worker.receive().unwrap(), Event::Ended { .. }));
                }
                worker
                    .begin_session((&template).into(), bounds.0, bounds.1, sampling)
                    .unwrap();
                let Event::Begun(session) = worker.receive().unwrap() else {
                    panic!("begin_session")
                };
                session
            }
        };
        // (the states are copied where the stages copy them, and a chunk ends there as theirs do)
        copied = if (1..=*kept).contains(&copied) {
            copied
        } else {
            0
        };
        let mark = match copies {
            true => starlings_cli::pipeline::copy_after(prompt.len() as u32, *kept, copied, chunk),
            false => 0,
        };
        worker.mark(&session, mark).unwrap();
        let mut step = 0;
        let mut run = |start: u32, ids: &[u32], head: bool| {
            let mut scope = DataScope::from(&template);
            scope.invocation_id = uuid::Uuid::new_v4().to_string().parse().unwrap();
            scope.sequence = Decimal(step);
            step += 1;
            let rows = BoundedU32::new(ids.len() as u32).unwrap();
            let call = starlings_adapters::partial::RunChunk {
                version: Version,
                inputs: contract.layouts(rows.get(), 128 << 20).unwrap().0,
                step: starlings_adapters::partial::StepIdentity {
                    scope,
                    phase: if start < prompt.len() as u32 {
                        TensorHeaderPhase::Prefill
                    } else {
                        TensorHeaderPhase::Decode
                    },
                    position_start: BoundedU32::new(start).unwrap(),
                    token_count: rows,
                },
            };
            let bytes: Vec<u8> = ids.iter().flat_map(|t| t.to_le_bytes()).collect();
            worker
                .run_chunk(&session, &call, &call.step, &[bytes], head, false)
                .unwrap();
            match worker.receive().unwrap() {
                Event::Chunk { output, .. } => output.map(|o| match o {
                    Output::Token { token, .. } => token,
                    other => panic!("{other:?}"),
                }),
                other => panic!("{other:?}"),
            }
        };
        let started = Instant::now();
        let mut reply = Vec::new();
        let mut start = *kept as usize;
        let (to_mark, after) = prompt[start..].split_at((mark as usize).saturating_sub(start));
        let chunks = |ids: &'_ [u32]| {
            ids.chunks(chunk as usize)
                .map(<[u32]>::to_vec)
                .collect::<Vec<_>>()
        };
        for ids in chunks(to_mark).iter().chain(&chunks(after)) {
            let head = start + ids.len() == prompt.len();
            if let Some(token) = run(start as u32, ids, head) {
                reply.push(token);
            }
            start += ids.len();
        }
        while (reply.len() as u32) < new && !stop_tokens.contains(reply.last().unwrap()) {
            let start = prompt.len() as u32 + reply.len() as u32 - 1;
            let token = run(start, &[*reply.last().unwrap()], true).unwrap();
            reply.push(token);
        }
        copied = copied.max(mark);
        open = Some(session);
        replies.push((prompt, reply, started.elapsed().as_secs_f64() * 1e3));
    }
    process.stop();
    replies
}

/// GLY-366: a stage that dies mid-request. Two requests decode through a 50 ms relay (40 tokens,
/// about 2 s each) when the second stage's daemon is killed: both fail within their lease.
/// Restarted from its approved launch, the stage serves again. Then its engine is killed
/// mid-request: that request fails, and the stage starts a new engine by itself (#1316: the
/// dead one is never used again) and serves the next request with no restart of its daemon.
/// The first stage serves throughout.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_a_killed_stage_or_engine_fails_its_requests_and_serves_after_restart() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        2,
    );
    let lifetime_ms = 5000;
    let mut cluster = pipeline_cluster(
        &stages,
        &manifest,
        layers,
        lifetime_ms,
        vec![],
        Some(Duration::from_millis(25)),
        0,
    );
    let kill = |pid: u32| {
        assert!(
            Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status()
                .unwrap()
                .success()
        );
    };
    let failed_in_time = |(reply, elapsed): &(String, Duration)| {
        assert!(
            !reply.trim_end().ends_with("data: [DONE]"),
            "a request through a dead stage finished: {reply}"
        );
        assert!(
            *elapsed < Duration::from_millis(u64::from(lifetime_ms) + 3000),
            "failed after {elapsed:?}"
        );
    };
    let restart = |cluster: &mut PipelineCluster| {
        relaunch(&mut cluster.workers[1], "--stage", &[]);
        wait_stage_ready(cluster, 1);
    };

    // The second stage's daemon dies with two requests in flight.
    let daemon = cluster.workers[1].child.id();
    let replies: Vec<(String, Duration)> = thread::scope(|threads| {
        let c = &cluster;
        let runs: Vec<_> = ["hello one", "hello two"]
            .into_iter()
            .map(|prompt| {
                let run = threads.spawn(move || c.chat(prompt, 40, (0.0, 1.0, 1), true));
                thread::sleep(Duration::from_millis(300));
                run
            })
            .collect();
        thread::sleep(Duration::from_millis(500));
        kill(daemon);
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });
    replies.iter().for_each(failed_in_time);
    restart(&mut cluster);
    thread::sleep(Duration::from_secs(4));
    let (again, _) = cluster.chat("hello again", 8, (0.0, 1.0, 1), true);
    assert!(
        again.trim_end().ends_with("data: [DONE]"),
        "{again}\n{}",
        cluster.logs()
    );

    // Now its engine dies mid-request.
    let pids = Command::new("pgrep")
        .args(["-P", &cluster.workers[1].child.id().to_string()])
        .output()
        .unwrap();
    let engine: u32 = String::from_utf8_lossy(&pids.stdout)
        .lines()
        .next()
        .expect("the stage's engine")
        .trim()
        .parse()
        .unwrap();
    let reply = thread::scope(|threads| {
        let c = &cluster;
        let run = threads.spawn(move || c.chat("hello three", 40, (0.0, 1.0, 1), true));
        thread::sleep(Duration::from_millis(800));
        kill(engine);
        run.join().unwrap()
    });
    failed_in_time(&reply);
    // The dead engine is never used again: the stage starts another by itself, and its daemon
    // is not restarted.
    let daemon = cluster.workers[1].child.id();
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let pids = Command::new("pgrep")
            .args(["-P", &daemon.to_string()])
            .output()
            .unwrap();
        let now: Vec<u32> = String::from_utf8_lossy(&pids.stdout)
            .lines()
            .filter_map(|l| l.trim().parse().ok())
            .collect();
        if !now.is_empty()
            && !now.contains(&engine)
            && stage_state(&cluster.workers[1])["state"] == "ready"
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "the stage did not start a new engine\n{}",
            cluster.logs()
        );
        thread::sleep(Duration::from_millis(200));
    }
    assert!(cluster.logs().contains("STAGE_ENGINE_RESTART layers=1..2"));
    assert_eq!(cluster.workers[1].child.id(), daemon);
    thread::sleep(Duration::from_secs(1));
    let (last, _) = cluster.chat("hello at last", 8, (0.0, 1.0, 1), true);
    assert!(
        last.trim_end().ends_with("data: [DONE]"),
        "{last}\n{}",
        cluster.logs()
    );
    assert_eq!(sse_text(&last), "ffffffff");
    assert_eq!(stage_state(&cluster.workers[0])["state"], "ready");
    cluster.stop();
}

/// #1316: a stage's engine killed while the stage is idle, as on three machines: the stage starts
/// a new one by itself, which takes longer to load than a connection's handshake waits (12 s
/// here; a release's layers take that and more). A request asked at once, and every 0.5 s after,
/// is refused as not ready (503, to be tried again) within moments, never lost after the
/// handshake's 10 s (WORKER_LOST, as the run found); once the new engine has loaded the next is
/// served, the stage's daemon never restarted and no launch reported as failed. (The stand-in
/// that loads at once, and tests that asked only once the stage said "ready", did not show it.)
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_a_request_while_a_stage_loads_again_is_refused_as_not_ready_then_served() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let load = Duration::from_secs(12);
    // (in the directory the stand-in's model is made in)
    fs::create_dir_all(model.join("fixture-model")).unwrap();
    fs::write(
        model.join("fixture-model/fixture-prepare-ms"),
        load.as_millis().to_string(),
    )
    .unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        1,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 5000, vec![], None, 0);
    let (first, _) = cluster.chat("hello one", 8, (0.0, 1.0, 1), true);
    assert!(
        first.trim_end().ends_with("data: [DONE]"),
        "{first}\n{}",
        cluster.logs()
    );
    let daemon = cluster.workers[1].child.id();
    let children = || -> Vec<u32> {
        let pids = Command::new("pgrep")
            .args(["-P", &daemon.to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&pids.stdout)
            .lines()
            .filter_map(|l| l.trim().parse().ok())
            .collect()
    };
    let engine = children()[0];
    assert!(
        Command::new("kill")
            .args(["-9", &engine.to_string()])
            .status()
            .unwrap()
            .success()
    );
    let killed = Instant::now();
    let mut refused = 0;
    let served = loop {
        let (reply, elapsed) = cluster.chat("hello again", 8, (0.0, 1.0, 1), true);
        if reply.trim_end().ends_with("data: [DONE]") {
            break reply;
        }
        assert!(
            reply.starts_with("HTTP/1.1 503") && reply.contains(r#""retryable":true"#),
            "a request while the stage loads again: {reply}\n{}",
            cluster.logs()
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "refused after {elapsed:?}: {reply}"
        );
        refused += 1;
        assert!(
            killed.elapsed() < load + Duration::from_secs(30),
            "not served after the restart\n{}",
            cluster.logs()
        );
        thread::sleep(Duration::from_millis(500));
    };
    assert_eq!(sse_text(&served), "ffffffff");
    assert!(refused > 0, "served while the engine loaded");
    assert!(killed.elapsed() >= load);
    let logs = cluster.logs();
    assert!(logs.contains("STAGE_ENGINE_RESTART layers=1..2"), "{logs}");
    assert!(!logs.contains("STAGE_LAUNCH"), "{logs}");
    assert_eq!(cluster.workers[1].child.id(), daemon);
    assert!(!children().contains(&engine));
    cluster.stop();
}

/// #1316, the third run: the first request right after a stage's engine was killed while the
/// stage was idle got `WORKER_LOST` (not to be tried again) in 3 of 4 kills. A killed engine on a
/// GPU lingers for seconds after its pipes close (the driver gives back the card's memory), so
/// the stage still took the request and learnt of the kill only at its first engine call. Here
/// the stand-in ends so at the second stage's next session call (its pipes closed, the process
/// gone 3 s later), and its new engine takes seconds to load: the request that finds it is
/// refused as not ready (503, to be tried again) like the ones after it, and once the new engine
/// has loaded the next is served, the stage's daemon never restarted.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_the_first_request_after_an_idle_engine_stops_is_refused_as_not_ready() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let load = Duration::from_secs(5);
    fs::create_dir_all(model.join("fixture-model")).unwrap();
    fs::write(
        model.join("fixture-model/fixture-prepare-ms"),
        load.as_millis().to_string(),
    )
    .unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        2,
    );
    let cluster = pipeline_cluster(&stages, &manifest, layers, 5000, vec![], None, 0);
    let (first, _) = cluster.chat("hello one", 8, (0.0, 1.0, 1), true);
    assert!(
        first.trim_end().ends_with("data: [DONE]"),
        "{first}\n{}",
        cluster.logs()
    );
    let daemon = cluster.workers[1].child.id();
    // (the second stage's engine, idle, ends at its next call)
    fs::write(model.join("fixture-model/fixture-hang-up-1"), "3000").unwrap();
    let stopped = Instant::now();
    let mut refused = Vec::new();
    let served = loop {
        let (reply, elapsed) = cluster.chat("hello again", 8, (0.0, 1.0, 1), true);
        if reply.trim_end().ends_with("data: [DONE]") {
            break reply;
        }
        assert!(
            reply.starts_with("HTTP/1.1 503")
                && reply.contains(r#""retryable":true"#)
                && reply.contains("Not ready: a stage of the cluster does not serve its plan yet"),
            "request {} after the engine stopped: {reply}\n{}",
            refused.len() + 1,
            cluster.logs()
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "refused after {elapsed:?}: {reply}"
        );
        refused.push(elapsed);
        assert!(
            stopped.elapsed() < load + Duration::from_secs(40),
            "not served after the restart\n{}",
            cluster.logs()
        );
        thread::sleep(Duration::from_millis(500));
    };
    assert_eq!(sse_text(&served), "ffffffff");
    assert!(!refused.is_empty(), "served by the engine that stopped");
    assert!(!model.join("fixture-model/fixture-hang-up-1").exists());
    let logs = cluster.logs();
    assert!(logs.contains("STAGE_ENGINE_RESTART layers=1..2"), "{logs}");
    assert!(!logs.contains("STAGE_LAUNCH"), "{logs}");
    assert_eq!(cluster.workers[1].child.id(), daemon);
    cluster.stop();
}

/// Machine-local checkpoint paths do not change the shared model identity.
#[cfg(feature = "test-backend")]
#[test]
fn pipeline_fake_engine_identical_checkpoints_work_at_different_paths() {
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (mut stages, manifest, layers) = pipeline_stages(
        &engine,
        &root.join("first"),
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 8),
    );
    let (other, other_manifest, _) = pipeline_stages(
        &engine,
        &root.join("second"),
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 8),
    );
    assert_eq!(manifest, other_manifest);
    stages[1] = other[1].clone();
    assert_ne!(stages[0].model, stages[1].model);
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let (reply, _) = cluster.chat("different paths", 8, (0.0, 1.0, 1), true);
    assert!(
        reply.trim_end().ends_with("data: [DONE]"),
        "{reply}\n{}",
        cluster.logs()
    );
    assert_eq!(sse_text(&reply), "ffffffff");
    cluster.stop();
}

/// One release in the Hugging Face cache's layout under `root` (`blobs/` named by each weight
/// file's SHA-256, `snapshots/rev/` linking to them): two layers, a file each, and a file of what
/// no layer holds, named by an index as a release's shards are. The snapshot folder. The blobs and
/// their folder only this account may write, whatever the umask (a blob's name is taken only
/// there, and only on Linux).
#[cfg(all(feature = "test-backend", target_os = "linux"))]
fn hub_release(root: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let (blobs, snapshot) = (root.join("blobs"), root.join("snapshots/rev"));
    fs::create_dir_all(&blobs).unwrap();
    fs::set_permissions(&blobs, fs::Permissions::from_mode(0o755)).unwrap();
    fs::create_dir_all(&snapshot).unwrap();
    fs::write(snapshot.join("config.json"), "{}").unwrap();
    fs::write(snapshot.join("tokenizer.json"), "{}").unwrap();
    fs::write(
        snapshot.join("model.safetensors.index.json"),
        r#"{"weight_map": {"model.embed_tokens.weight": "model-rest.safetensors",
            "model.layers.0.mlp.weight": "model-layer-0.safetensors",
            "model.layers.1.mlp.weight": "model-layer-1.safetensors"}}"#,
    )
    .unwrap();
    for name in [
        "model-layer-0.safetensors",
        "model-layer-1.safetensors",
        "model-rest.safetensors",
    ] {
        let bytes = format!("the weights of {name}");
        let sha = starlings_protocol::byte_digest(bytes.as_bytes());
        fs::write(blobs.join(sha.as_str()), bytes).unwrap();
        fs::set_permissions(blobs.join(sha.as_str()), fs::Permissions::from_mode(0o644)).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{}", sha.as_str()), snapshot.join(name))
            .unwrap();
    }
    snapshot
}

/// A byte changed in the blob that `name` of the snapshot `model` links to (its last: a tensor's
/// byte; its name and length kept: a file corrupted, or altered, on that machine).
#[cfg(all(feature = "test-backend", unix))]
fn change_blob(model: &Path, name: &str) {
    let blob = fs::canonicalize(model.join(name)).unwrap();
    let mut bytes = fs::read(&blob).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&blob, bytes).unwrap();
}

/// #1316: each machine of a cluster reads the weight files of its own layers alone, once the
/// plan is known. Two machines, each with its own copy of one release in the Hub cache's layout
/// (a file a layer and one of what no layer holds), and the stand-in engine naming the files of
/// its stage's layers as the engine does:
/// - a byte changed in machine 0's copy of the file of layer 1 (stage 1's): stage 0 does not
///   read it, and the cluster answers as before;
/// - the same in machine 1's copy: stage 1 reads it, and refuses before its engine loads (caught
///   there); stage 0 still starts;
/// - a byte changed in machine 0's copy of its own file (layer 0): stage 0 refuses (caught here).
#[cfg(all(feature = "test-backend", target_os = "linux"))]
#[test]
fn pipeline_fake_engine_each_stage_reads_only_the_files_of_its_layers() {
    use starlings_adapters::partial::glyd;
    let temp = crate::private_tempdir().unwrap();
    let root = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, _, layers) = pipeline_stages(
        &engine,
        &root.join("first"),
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 8),
    );
    let models: Vec<PathBuf> = (0..2)
        .map(|k| hub_release(&root.join(format!("machine{k}"))))
        .collect();
    let manifest = starlings_cli::model_files::digest(&models[0]).unwrap();
    assert_eq!(
        starlings_cli::model_files::digest(&models[1]).unwrap(),
        manifest
    );
    let private = root.join("describe");
    let stages: Vec<starlings_cli::routes::StageRoute> = stages
        .into_iter()
        .zip(&models)
        .map(|(mut stage, model)| {
            stage.model = model.clone();
            stage.model_files_sha256 = manifest.clone();
            let (process, mut stdout, mut stdin) = glyd::RangeProcess::spawn(
                &engine,
                &stage.executable_sha256,
                &stage.arguments(),
                &stage.environment,
                None,
                &private,
            )
            .unwrap();
            let d = glyd::describe(&mut stdout, &mut stdin).unwrap();
            process.stop();
            let read: Vec<&str> = d["files"]["read"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f["name"].as_str().unwrap())
                .collect();
            let own = format!("model-layer-{}.safetensors", stage.layers[0]);
            assert_eq!(read, [own.as_str(), "model-rest.safetensors"], "{d}");
            stage.descriptor = glyd::descriptor_digest(&d).unwrap();
            stage
        })
        .collect();
    // (a stage started alone, as its daemon starts it; Ok where it loaded)
    let launch = |k: usize| {
        let state = root.join(format!("launch{k}-{}", uuid::Uuid::new_v4().simple()));
        fs::create_dir_all(&state).unwrap();
        let stop = std::sync::atomic::AtomicBool::new(false);
        starlings_cli::pipeline::Warm::launch(&stages[k], &state.join("engine"), &state, &stop)
            .map(|warm| warm.stop_engine())
    };
    change_blob(&models[0], "model-layer-1.safetensors");
    assert!(starlings_cli::model_files::verify(&models[0], &manifest).is_err());
    let cluster = pipeline_cluster(&stages, &manifest, layers, 30_000, vec![], None, 0);
    let (reply, _) = cluster.chat("own layers", 8, (0.0, 1.0, 1), true);
    assert!(
        reply.trim_end().ends_with("data: [DONE]"),
        "{reply}\n{}",
        cluster.logs()
    );
    assert_eq!(sse_text(&reply), "ffffffff");
    cluster.stop();
    change_blob(&models[1], "model-layer-1.safetensors");
    assert!(
        launch(1).is_err(),
        "stage 1 loaded a file changed on its machine"
    );
    assert!(launch(0).is_ok());
    change_blob(&models[0], "model-layer-0.safetensors");
    assert!(launch(0).is_err(), "stage 0 loaded its own file changed");
    change_blob(&models[0], "model-layer-0.safetensors");
    change_blob(&models[1], "model-layer-1.safetensors");
    assert!(launch(0).is_ok() && launch(1).is_ok());
}

/// Full phase matrix is opt-in so ordinary CI retains the smaller restart regressions. A quarter
/// of it a test, so that they run side by side.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit local or integration qualification; four process-failure cases"]
fn pipeline_fake_engine_phase_fault_matrix_first_stage() {
    phase_faults(1, 0);
}
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit local or integration qualification; four process-failure cases"]
fn pipeline_fake_engine_phase_fault_matrix_last_stage() {
    phase_faults(1, 1);
}
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit local or integration qualification; four process-failure cases"]
fn pipeline_fake_engine_phase_fault_matrix_first_stage_two_sessions() {
    phase_faults(2, 0);
}
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit local or integration qualification; four process-failure cases"]
fn pipeline_fake_engine_phase_fault_matrix_last_stage_two_sessions() {
    phase_faults(2, 1);
}
#[cfg(all(feature = "test-backend", unix))]
fn phase_faults(sessions: u32, stage: usize) {
    for target_engine in [false, true] {
        for phase in ["prefill", "decode"] {
            eprintln!(
                "FAULT_CASE sessions={sessions} stage={stage} engine={target_engine} phase={phase}"
            );
            let temp = crate::private_tempdir().unwrap();
            let root = temp.path().canonicalize().unwrap();
            let engine = PathBuf::from(BIN).canonicalize().unwrap();
            let (mut stages, manifest, layers) = pipeline_stages_with(
                &engine,
                &root,
                &Default::default(),
                &[[0, 1], [1, 2]],
                (128, 4, 32, 40),
                sessions,
            );
            let gate = root.join("gate");
            fs::create_dir(&gate).unwrap();
            stages[stage].environment.insert(
                "STARLINGS_TEST_PHASE_GATE".into(),
                gate.to_str().unwrap().into(),
            );
            let mut cluster = pipeline_cluster(&stages, &manifest, layers, 5000, vec![], None, 0);
            fs::write(gate.join("arm"), phase).unwrap();
            let engine_pid = thread::scope(|threads| {
                let c = &cluster;
                let clients: Vec<_> = (0..sessions)
                    .map(|_| {
                        threads.spawn(move || c.chat("fault barrier", 40, (0.0, 1.0, 1), true))
                    })
                    .collect();
                let deadline = Instant::now() + Duration::from_secs(4);
                let engine_pid: u32 = loop {
                    if let Ok(pid) = fs::read_to_string(gate.join("reached"))
                        && let Ok(pid) = pid.parse()
                    {
                        break pid;
                    }
                    assert!(Instant::now() < deadline, "phase not reached\n{}", c.logs());
                    thread::sleep(Duration::from_millis(10));
                };
                let pid = if target_engine {
                    engine_pid
                } else {
                    c.workers[stage].child.id()
                };
                assert!(
                    Command::new("kill")
                        .args(["-9", &pid.to_string()])
                        .status()
                        .unwrap()
                        .success()
                );
                // Let an orphaned stand-in observe its closed pipes. Native device cleanup
                // after daemon SIGKILL requires its separate hardware qualification.
                fs::remove_file(gate.join("arm")).unwrap();
                for client in clients {
                    let (reply, elapsed) = client.join().unwrap();
                    assert!(!reply.trim_end().ends_with("data: [DONE]"), "{reply}");
                    assert!(elapsed < Duration::from_secs(8), "{elapsed:?}");
                }
                engine_pid
            });
            if target_engine {
                // (#1316: its stage starts another by itself; the daemon goes on)
                let daemon = cluster.workers[stage].child.id().to_string();
                let deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    let children = Command::new("pgrep")
                        .args(["-P", &daemon])
                        .output()
                        .unwrap();
                    let children = String::from_utf8_lossy(&children.stdout).into_owned();
                    let mut pids = children.lines().map(|l| l.trim().parse::<u32>().unwrap());
                    if pids.next().is_some_and(|now| now != engine_pid)
                        && stage_state(&cluster.workers[stage])["state"] == "ready"
                    {
                        break;
                    }
                    assert!(Instant::now() < deadline, "no new engine: {children:?}");
                    thread::sleep(Duration::from_millis(100));
                }
            } else {
                relaunch(&mut cluster.workers[stage], "--stage", &[]);
                wait_stage_ready(&cluster, stage);
            }
            thread::sleep(Duration::from_secs(4));
            let (reply, _) = cluster.chat("after restart", 8, (0.0, 1.0, 1), true);
            assert!(
                reply.trim_end().ends_with("data: [DONE]"),
                "{reply}\n{}",
                cluster.logs()
            );
            assert_eq!(sse_text(&reply), "ffffffff");
            // A departed stand-in must not remain alive after recovery.
            let gone = Command::new("kill")
                .args(["-0", &engine_pid.to_string()])
                .output()
                .unwrap();
            assert!(
                !gone.status.success(),
                "old stand-in engine remains: {engine_pid}"
            );
            cluster.stop();
        }
    }
}

/// The actual `up` entry point, with synthetic checkpoint files and GPU inventory.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_up_chats_restarts_and_refuses_changed_saved_setup() {
    onboarding(1);
}

#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes and saved restart"]
fn pipeline_fake_engine_two_machine_up_join_and_saved_restart() {
    onboarding(2);
}

/// #200: two machines that serve sixteen sessions, where every session's request begins at one moment,
/// at either machine.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes"]
fn pipeline_fake_engine_sixteen_requests_that_begin_together_are_all_answered() {
    onboarding_with(2, Tamper::Together);
}

/// #200: another model on the machines of a running cluster: each starts its stage of the plan the
/// first machine made, it answers beside the cluster's own, and it is stopped.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes"]
fn pipeline_fake_engine_another_model_runs_beside_the_clusters_own() {
    onboarding_with(2, Tamper::Beside);
}

/// Three machines (#200): `up --machines 3` and two `join`s, each pasting its own join code (the
/// plan comes over the cluster's channel, #582); the stand-in engine's plan cuts the model in
/// three.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; three interactive processes and saved restart"]
fn pipeline_fake_engine_three_machine_up_join_and_saved_restart() {
    onboarding(3);
}

/// #1297: a plan changed on its way to one machine. Its level changed: that machine plans and
/// loads the other level, and the first machine refuses to serve, both plans named, before any
/// request (it served at mixed levels before). Its layers changed: `join` refuses at once, both
/// named (every request failed with no cause before).
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes"]
fn pipeline_fake_engine_a_changed_plan_is_refused_with_both_named() {
    onboarding_with(2, Tamper::Level);
    onboarding_with(2, Tamper::Ranges);
}

/// #1297: after READY, the other machine's stage restarts alone with another plan (its saved
/// level and plan check changed). The coordinator's registry would schedule it, but the
/// coordinator does not issue it: every request through the API and the web UI is refused as not
/// ready, no stage reached. With its own plan back, the next request is served.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes"]
fn pipeline_fake_engine_a_stage_restarted_alone_with_another_plan_is_not_scheduled() {
    onboarding_with(2, Tamper::LoneRestart);
}

/// #1310: a plan that names another first machine than the one this machine joined (where the
/// last stage would connect): `join` refuses it, both addresses named, before its stage is
/// launched, so nothing is tried at the address the plan chose.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes"]
fn pipeline_fake_engine_a_plan_naming_another_first_machine_is_refused() {
    onboarding_with(2, Tamper::Unreached);
}

/// #450: a machine that has none of the model's files takes them from the first machine, beside one
/// that has its own; started again, it serves from what it took.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; three interactive processes and saved restart"]
fn pipeline_fake_engine_a_machine_takes_the_model_from_the_first() {
    onboarding_with(3, Tamper::Takes);
}

/// #200, #582: one of three machines is killed while the cluster serves: the two left are planned
/// again and answer, with the API and its token as they were; the lost one, started again, waits
/// out of the plan until it is planned with again; and a coordinator that is killed is started
/// again by the first machine, the stages still loaded.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; three interactive processes"]
fn pipeline_fake_engine_a_lost_machine_is_planned_without_and_with_again() {
    onboarding_with(3, Tamper::Lost);
}

/// #200: a machine that comes back under another address is told from its key and planned with
/// there; and the others find the first machine where it has another one.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; three interactive processes"]
fn pipeline_fake_engine_a_machine_under_another_address_is_found_and_served_with() {
    onboarding_with(3, Tamper::Moves);
}

/// #200: a saved cluster of three starts again, the last machine 45 s after the others, which is
/// longer than one whose program ended is waited for, and then it loads for 45 s. Until it starts
/// the second one is ready and reaches none of its eight places. All three serve, and each loads
/// its layers once.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; three interactive processes"]
fn pipeline_fake_engine_a_machine_that_starts_later_serves_with_the_others() {
    onboarding_with(3, Tamper::Later);
}

/// #582: the machine that runs `up` is killed: its standby, machine 2, coordinates in its place,
/// with the API and its token as they were. The first machine, started again, gives no answer of
/// its own: it follows, is planned with again, and stands by; and coordinates again where machine
/// 2 is killed in its turn.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; three interactive processes"]
fn pipeline_fake_engine_a_standby_coordinates_where_the_first_machine_is_lost() {
    onboarding_with(3, Tamper::Standby);
}

/// #582: any of five machines may coordinate: the first is killed, then the one that went on.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; five interactive processes"]
fn pipeline_fake_engine_any_machine_coordinates_where_two_are_lost_in_turn() {
    onboarding_with(5, Tamper::Any);
}

/// Kills, at once, every process whose command line names `dir` as its state directory.
#[cfg(all(feature = "test-backend", unix))]
fn kill_all_of(dir: &Path) {
    signal_all_of(dir, "-KILL");
}
#[cfg(all(feature = "test-backend", unix))]
fn signal_all_of(dir: &Path, signal: &str) {
    let listed = Command::new("ps")
        .args(["-eo", "pid=,args="])
        .output()
        .unwrap();
    for line in String::from_utf8_lossy(&listed.stdout).lines() {
        let (pid, words) = line.trim().split_once(' ').unwrap_or_default();
        if words.split(' ').any(|w| Path::new(w).starts_with(dir)) {
            let _ = Command::new("kill").args([signal, pid]).output();
        }
    }
}

/// Where a test stops machine 2's stand-in engine (`STARLINGS_TEST_PHASE_GATE`), beside `up`'s
/// state.
#[cfg(all(feature = "test-backend", unix))]
fn gate_of(state: &Path) -> PathBuf {
    state.with_file_name("gate")
}

/// A stream's usage and the reason it ended.
#[cfg(all(feature = "test-backend", unix))]
fn usage(sse: &str) -> (serde_json::Value, serde_json::Value) {
    let last = sse.lines().rev().find(|l| l.contains("\"usage\""));
    let last = last.and_then(|l| l.strip_prefix("data: "));
    let last: serde_json::Value = serde_json::from_str(last.unwrap_or("null")).unwrap();
    (
        last["usage"].clone(),
        last["choices"][0]["finish_reason"].clone(),
    )
}

/// `Tamper::Lost`'s part once three machines serve: `join` starts machine 2 again.
#[cfg(all(feature = "test-backend", unix))]
fn lose_a_machine<P>(
    peers: &mut [(P, PathBuf)],
    state: &Path,
    lost: &Path,
    up_log: &Path,
    chat: impl Fn(&str, u32) -> String + Sync,
    join: impl Fn(&Path) -> P,
) {
    let ask = || chat("hello", 8);
    let said = |log: &Path, words: &str, times: usize| {
        let deadline = Instant::now() + Duration::from_secs(120);
        while log_text(log).matches(words).count() < times {
            assert!(
                Instant::now() < deadline,
                "never said {words:?} {times} times: {}\n== machine 3\n{}",
                log_text(log),
                log_text(state.join("../join2.log"))
            );
            thread::sleep(Duration::from_millis(100));
        }
    };
    let places = || {
        let saved: serde_json::Value =
            serde_json::from_slice(&fs::read(state.join("up.json")).unwrap()).unwrap();
        saved["places"].clone()
    };
    // Machine 2's worker says nothing for longer than any lost machine is waited for, over a
    // connection that is open: it is busy, and nothing is planned again.
    // (`up` says so at its third look, 5 s apart, after the 6 s its last word counts for: 14 to
    // 21 s after the stop, and it is waited for 24 s here)
    let stopped = Instant::now();
    signal_all_of(&lost.join("stage"), "-STOP");
    let busy = "the machine is there, and busy or stuck";
    while stopped.elapsed() < Duration::from_secs(17) || !log_text(up_log).contains(busy) {
        assert!(
            stopped.elapsed() < Duration::from_secs(23),
            "FAIL a-busy-machine-is-said-to-be-busy: {}",
            log_text(up_log)
        );
        thread::sleep(Duration::from_millis(100));
    }
    signal_all_of(&lost.join("stage"), "-CONT");
    println!("a busy machine goes on after {:?}", stopped.elapsed());
    let log = log_text(up_log);
    assert!(
        !log.contains("PLANNING AGAIN"),
        "FAIL a-busy-machine-keeps-its-layers: {log}"
    );
    said(up_log, "BACK: machine 2 ", 1);
    assert_eq!(sse_text(&ask()), "ffffffff", "a busy one is back");
    // A request that streams as the machine is lost: the machine's engine stops at the answer's
    // eighth token, and is killed there. Its client gets the rest from the two left, the whole
    // answer the same as without the loss (each token of the stand-in's "REPEAT" answer follows
    // from all those before it).
    let long = || chat("REPEAT abc abd", 30);
    let whole = long();
    let prompt = usage(&whole).0["prompt_tokens"].as_u64().unwrap();
    assert!(sse_text(&whole).len() > 12, "{whole}");
    let gate = gate_of(state);
    fs::write(gate.join("arm"), format!("decode {}", prompt + 7)).unwrap();
    let broken = thread::scope(|threads| {
        let running = threads.spawn(long);
        let deadline = Instant::now() + Duration::from_secs(9);
        while !gate.join("reached").exists() {
            assert!(Instant::now() < deadline, "the answer never got there");
            thread::sleep(Duration::from_millis(5));
        }
        kill_all_of(lost);
        fs::remove_file(gate.join("arm")).unwrap();
        running.join().unwrap()
    });
    let log = log_text(state.join("coordinator/daemon.log"));
    assert_eq!(sse_text(&broken), sse_text(&whole), "{broken}\n{log}");
    assert_eq!(usage(&broken), usage(&whole), "{broken}");
    assert!(broken.contains(": waiting\n\n"), "{broken}");
    assert!(broken.trim_end().ends_with("data: [DONE]"), "{broken}");
    assert!(log.contains("PIPELINE_WAITS reason="), "{log}");
    assert!(log.contains("\"resumed\":1"), "{log}");
    said(up_log, "PLANNING AGAIN with this machine, machine 3 ", 1);
    let log = log_text(up_log);
    let why = log.lines().find(|l| l.starts_with("LOST: machine 2 "));
    assert!(
        why.unwrap_or(&log).contains(": its program ended, "),
        "{log}"
    );
    said(up_log, "READY again.", 1);
    assert_eq!(places(), serde_json::json!([0, 2]));
    assert_eq!(sse_text(&ask()), "ffffffff", "two machines left");
    let (_, log) = &peers[0];
    let log = log.clone();
    peers[0].0 = join(&log);
    said(&log, "This machine is not in the cluster's plan now", 1);
    said(up_log, "PLANNING AGAIN with this machine, machine 2 ", 1);
    said(up_log, "READY again.", 2);
    let log = log_text(up_log);
    assert_eq!(places(), serde_json::json!([0, 1, 2]), "{log}");
    assert_eq!(sse_text(&ask()), "ffffffff", "three again");
    kill_all_of(&state.join("coordinator"));
    said(up_log, "The coordinator in ", 1);
    said(up_log, "the web UI's link is a new one: http", 1);
    // (its stages stay loaded and take its new epoch with their next heartbeats)
    let deadline = Instant::now() + Duration::from_secs(60);
    while sse_text(&ask()) != "ffffffff" {
        assert!(Instant::now() < deadline, "not served again: {}", ask());
        thread::sleep(Duration::from_millis(500));
    }
}

/// `Tamper::Moves`'s part once three machines serve: `second` starts machine 2 at an address,
/// `first` the first one in place of the one that runs.
#[cfg(all(feature = "test-backend", unix))]
fn move_machines<P>(
    peers: &mut [(P, PathBuf)],
    up: P,
    (state, lost): (&Path, &Path),
    up_log: &Path,
    chat: impl Fn(&str, u32) -> String,
    daemons: impl Fn() -> String,
    (second, first): (impl Fn(&Path, &str) -> P, impl Fn(P, &'static str) -> P),
) {
    let logs = [up_log.to_owned(), peers[0].1.clone(), peers[1].1.clone()];
    let said = |machine: usize, words: &str| {
        let deadline = Instant::now() + Duration::from_secs(90);
        while !log_text(&logs[machine]).contains(words) {
            assert!(
                Instant::now() < deadline,
                "machine {} never said {words:?}\n{}",
                machine + 1,
                logs.each_ref().map(log_text).join("\n== next\n")
            );
            thread::sleep(Duration::from_millis(100));
        }
    };
    let saved = || -> serde_json::Value {
        serde_json::from_slice(&fs::read(state.join("up.json")).unwrap()).unwrap()
    };
    let answers = |why: &str| {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let reply = chat("hello", 8);
            if sse_text(&reply) == "ffffffff" {
                break;
            }
            assert!(Instant::now() < deadline, "{why}: {reply}\n{}", daemons());
            thread::sleep(Duration::from_millis(300));
        }
    };
    // Machine 2 has another address: the plan has it there, and nobody was planned without.
    kill_all_of(lost);
    peers[0].0 = second(&logs[1], "127.0.0.2");
    said(
        1,
        "this machine was at 127.0.0.1: the one that coordinates is told",
    );
    said(
        0,
        "MOVED: machine 2 was at 127.0.0.1, and is at 127.0.0.2 now.",
    );
    said(0, "READY again.");
    // (on a loaded computer it may be planned without while it starts: it is back after a while)
    let deadline = Instant::now() + Duration::from_secs(90);
    loop {
        let now = saved();
        assert_eq!(now["roster"][1]["remote"]["host"], "127.0.0.2", "{now}");
        if now["places"] == serde_json::json!([0, 1, 2]) {
            break;
        }
        assert!(Instant::now() < deadline, "{now}\n{}", log_text(up_log));
        thread::sleep(Duration::from_millis(300));
    }
    answers("machine 2 moved");
    // The first machine has another one: the others, which nobody tells, find it, hold it to its
    // key, and serve on.
    let up = first(up, "127.0.0.3");
    said(0, "this machine was at 127.0.0.1, and is at 127.0.0.3 now");
    for machine in [1, 2] {
        said(
            machine,
            "FOUND: the machine that coordinates the cluster is at 127.0.0.3:",
        );
    }
    said(0, "READY: open ");
    let now = saved();
    assert_eq!(
        (&now["host"], &now["moved"]),
        (&"127.0.0.3".into(), &true.into())
    );
    answers("the first machine moved");
    drop(up);
}

/// The machines of a test whose coordinator is lost: each one's state directory and what it said,
/// and `ask(front, words, tokens)`, which asks a machine's API at its port.
#[cfg(all(feature = "test-backend", unix))]
struct Machines<'a, A> {
    states: &'a [PathBuf],
    logs: &'a [PathBuf],
    ask: &'a A,
}
#[cfg(all(feature = "test-backend", unix))]
impl<A: Fn(u16, &str, u32) -> String> Machines<'_, A> {
    /// The end of everything any of them logged.
    fn told(&self) -> String {
        let each = self.states.iter().zip(self.logs).flat_map(|(dir, log)| {
            ["coordinator", "stage0", "stage"]
                .map(|d| dir.join(d).join("daemon.log"))
                .into_iter()
                .chain([log.clone()])
        });
        each.map(|l| {
            let text = log_text(&l);
            let tail: Vec<&str> = text.lines().rev().take(25).collect();
            let tail: Vec<&str> = tail.into_iter().rev().collect();
            format!("== {}\n{}", l.display(), tail.join("\n"))
        })
        .collect::<Vec<_>>()
        .join("\n")
    }
    /// Waits until one of `machines` has said `words` as often as `times`: which.
    fn one(&self, machines: &[usize], words: &str, times: usize) -> usize {
        let deadline = Instant::now() + Duration::from_secs(90);
        loop {
            let said = |k: &usize| log_text(&self.logs[*k]).matches(words).count() >= times;
            if let Some(k) = machines.iter().copied().find(|k| said(k)) {
                return k;
            }
            assert!(
                Instant::now() < deadline,
                "none of the machines {machines:?} (from 0) said {words:?} {times} times\n{}",
                self.told()
            );
            thread::sleep(Duration::from_millis(100));
        }
    }
    fn said(&self, machine: usize, words: &str, times: usize) {
        self.one(&[machine], words, times);
    }
    /// All machines run one release here: none may name another one as the reason of a wait.
    fn of_one_release(&self) {
        let named = |log: &&PathBuf| log_text(log).contains("another release");
        assert_eq!(self.logs.iter().find(named), None, "{}", self.told());
    }
    fn served(&self, front: u16) {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let reply = (self.ask)(front, "hello", 8);
            if sse_text(&reply) == "ffffffff" {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "not served: {reply}\n{}",
                self.told()
            );
            thread::sleep(Duration::from_millis(300));
        }
    }
    /// What each machine does beside its stage, as the coordinator of `machine` lists it.
    fn duties(&self, machine: usize) -> Vec<serde_json::Value> {
        let nodes = Command::new(BIN)
            .arg("--state-dir")
            .arg(self.states[machine].join("coordinator"))
            .args(["cluster", "nodes"])
            .output()
            .unwrap();
        let nodes = String::from_utf8_lossy(&nodes.stdout).into_owned();
        let nodes: serde_json::Value =
            serde_json::from_str(nodes.strip_prefix("NODES: ").unwrap_or_default().trim())
                .unwrap_or_default();
        let duty = |(k, state): (usize, &PathBuf)| {
            let stage = if k == 0 { "stage0" } else { "stage" };
            let config = fs::read(state.join(stage).join("config.json")).unwrap();
            let config: serde_json::Value = serde_json::from_slice(&config).unwrap();
            let mut own = nodes.as_array().unwrap().iter();
            let own = own.find(|n| n["node"] == config["node"]).unwrap();
            own["duty"].clone()
        };
        self.states.iter().enumerate().map(duty).collect()
    }
    /// Waits until the standby of `machine` holds what the coordinator of `of` is now, the token
    /// `up` made last included.
    fn copied(&self, machine: usize, of: usize) {
        let written = |file: PathBuf| fs::metadata(file).and_then(|m| m.modified()).ok();
        let token = written(self.states[of].join("coordinator/token.json"));
        let stage = if machine == 0 { "stage0" } else { "stage" };
        let copy = self.states[machine]
            .join(stage)
            .join("coordinator-copy.json");
        let deadline = Instant::now() + Duration::from_secs(20);
        while written(copy.clone()) <= token {
            assert!(
                Instant::now() < deadline,
                "machine {machine} (from 0) was given no copy with the token\n{}",
                self.told()
            );
            thread::sleep(Duration::from_millis(100));
        }
    }
}

/// `Tamper::Any`'s part once five machines serve, each of which may coordinate: the first is
/// lost, then the one that went on; each time one of the others goes on, above the one before it.
/// The first, started again, follows, and stands by.
#[cfg(all(feature = "test-backend", unix))]
fn stand_in_turns<P>(
    states: &[PathBuf],
    logs: &[PathBuf],
    fronts: &[u16],
    ask: impl Fn(u16, &str, u32) -> String,
    start: impl Fn() -> P,
) {
    let all = Machines {
        states,
        logs,
        ask: &ask,
    };
    let count = |machine: usize, duty: &str| {
        let duties = all.duties(machine);
        duties.iter().filter(|d| **d == duty).count()
    };
    // How often a machine's worker started, and how often it was given another plan.
    let starts = |machine: usize| {
        let worker = log_text(states[machine].join("stage/daemon.log"));
        assert!(!worker.contains("waits its turn"), "{}", all.told());
        let own = log_text(&logs[machine]);
        (
            worker.matches("DAEMON_READY").count(),
            own.matches("The cluster is planned again.").count(),
        )
    };
    let mut left: Vec<usize> = (0..states.len()).collect();
    let (mut leads, mut epoch) = (0, 0);
    for lost in 1..=2 {
        for &k in left.iter().filter(|k| **k != leads) {
            all.said(k, "STANDING BY to coordinate the cluster", 1);
            all.copied(k, 0);
        }
        // (what each holds is told with its next heartbeat, and to the others with theirs)
        thread::sleep(Duration::from_secs(8));
        assert_eq!(
            (count(leads, "coordinator"), count(leads, "standby")),
            (1, 4)
        );
        let before: Vec<_> = (0..states.len())
            .map(|k| match k {
                0 => (0, 0),
                _ => starts(k),
            })
            .collect();
        kill_all_of(&states[leads]);
        let since = Instant::now();
        left.retain(|k| *k != leads);
        leads = all.one(&left, "TAKING OVER: ", 1);
        eprintln!(
            "machine {} took over after {:?}",
            leads + 1,
            since.elapsed()
        );
        all.said(leads, "READY: open ", 1);
        left.iter().for_each(|&k| all.served(fronts[k]));
        eprintln!("served again after {:?}", since.elapsed());
        for &k in left.iter().filter(|k| **k != leads) {
            let now = starts(k);
            let (started, plans) = (now.0 - before[k].0, now.1 - before[k].1);
            assert!(plans > 0 && started == plans, "{k}: {started} {plans}");
        }
        let took = |k: &&usize| log_text(&logs[**k]).contains("TAKING OVER: ");
        assert_eq!(left.iter().filter(took).count(), 1, "{}", all.told());
        let log = log_text(states[leads].join("coordinator/daemon.log"));
        let next = log.split("TOOK_OVER epoch=").nth(1).unwrap_or_default();
        let next: u64 = next.lines().next().unwrap_or_default().parse().unwrap();
        assert!(next > epoch, "loss {lost}: {next} after {epoch}");
        epoch = next;
    }
    let first = start();
    all.said(0, "Another machine coordinates the cluster now", 1);
    all.said(0, "STANDING BY to coordinate the cluster", 1);
    all.said(leads, "READY again.", 1);
    all.served(fronts[0]);
    all.served(fronts[leads]);
    all.of_one_release();
    drop(first);
}

/// `Tamper::Standby`'s part once three machines serve. `states` and `logs`: each machine's;
/// `start` starts one again; `ask(front, words, tokens)` asks a machine's API, each at a port of its
/// own, with the token `up` gave.
#[cfg(all(feature = "test-backend", unix))]
fn stand_in<P>(
    states: &[PathBuf],
    logs: &[PathBuf],
    fronts: [u16; 3],
    ask: impl Fn(u16, &str, u32) -> String + Sync,
    start: impl Fn(usize, &Path) -> P,
) {
    let all = Machines {
        states,
        logs,
        ask: &ask,
    };
    let said = |machine, words: &str, times| all.said(machine, words, times);
    let (served, duties) = (|front| all.served(front), |machine| all.duties(machine));
    said(1, "STANDING BY to coordinate the cluster", 1);
    assert_eq!(
        duties(0),
        [
            "coordinator".into(),
            "standby".into(),
            serde_json::Value::Null
        ]
    );
    // (what the coordinator holds is copied with the standby's next heartbeat, the token `up` made
    // last too)
    all.copied(1, 0);
    thread::sleep(Duration::from_millis(500));
    // (machine 3 answers the cluster's API too, whichever machine coordinates)
    said(2, "The cluster's API is on this machine too", 1);
    served(fronts[2]);
    // Every request is shown on the machine that coordinates, and on no other: neither the standby
    // nor, later, the one that coordinated and stands by.
    let shown_on = |coordinates: usize| {
        for (machine, state) in states.iter().enumerate() {
            let all = Command::new(BIN)
                .arg("--state-dir")
                .arg(state)
                .args(["trace", "--json"])
                .output()
                .unwrap();
            let text = String::from_utf8_lossy(&all.stdout);
            if machine == coordinates {
                assert!(text.contains("chatcmpl-"), "machine {machine}: {all:?}");
            } else {
                let why = String::from_utf8_lossy(&all.stderr);
                assert!(!all.status.success() && text.is_empty(), "{all:?}");
                assert!(why.contains("the machine that coordinates"), "{why}");
            }
        }
    };
    shown_on(0);
    // Two answers are in flight at the machines that stay as the first is lost: machine 3's
    // client has the first tokens of its own (machine 2's engine stops at the eighth), the
    // standby's client has none yet, or some. Both get the whole answer, as without the loss.
    let long = |front: u16| ask(front, "REPEAT abc abd", 30);
    let whole = long(fronts[2]);
    assert!(sse_text(&whole).len() > 12, "{whole}");
    assert!(!whole.contains(": made"), "{whole}");
    let prompt = usage(&whole).0["prompt_tokens"].as_u64().unwrap();
    let gate = gate_of(&states[0]);
    fs::write(gate.join("arm"), format!("decode {}", prompt + 7)).unwrap();
    let lost = thread::scope(|threads| {
        let third = threads.spawn(|| long(fronts[2]));
        let deadline = Instant::now() + Duration::from_secs(9);
        while !gate.join("reached").exists() {
            assert!(Instant::now() < deadline, "the answer never got there");
            thread::sleep(Duration::from_millis(5));
        }
        let second = threads.spawn(|| long(fronts[1]));
        thread::sleep(Duration::from_millis(300));
        kill_all_of(&states[0]);
        let lost = Instant::now();
        fs::remove_file(gate.join("arm")).unwrap();
        for (asked, waited) in [(third, true), (second, false)] {
            let reply = asked.join().unwrap();
            assert_eq!(sse_text(&reply), sse_text(&whole), "{reply}");
            assert_eq!(usage(&reply), usage(&whole), "{reply}");
            assert!(!waited || reply.contains(": waiting\n\n"), "{reply}");
            assert_eq!(reply.matches("HTTP/1.1 200").count(), 1, "{reply}");
            assert_eq!(
                reply.matches("\"role\":\"assistant\"").count(),
                1,
                "{reply}"
            );
            assert!(!reply.contains(": made"), "{reply}");
            assert!(reply.trim_end().ends_with("data: [DONE]"), "{reply}");
        }
        eprintln!("both answers whole after {:?}", lost.elapsed());
        lost
    });
    let log = log_text(states[1].join("coordinator/daemon.log"));
    assert!(log.contains("PIPELINE_TAKES_OVER tokens="), "{log}");
    said(1, "TAKING OVER: ", 1);
    eprintln!("took over after {:?}", lost.elapsed());
    said(1, "PLANNING AGAIN with this machine, machine 3 ", 1);
    said(1, "READY: open ", 1);
    served(fronts[1]);
    eprintln!("served again after {:?}", lost.elapsed());
    served(fronts[2]);
    // The first machine is back, and starts as it stopped: as the coordinator.
    let first = start(0, &logs[0]);
    let deadline = Instant::now() + Duration::from_secs(60);
    while !log_text(&logs[0]).contains("Another machine coordinates the cluster now") {
        let reply = ask(fronts[0], "hello", 8);
        // (it answers there again once it follows: the one it follows does)
        assert!(
            !reply.contains("data: ")
                || log_text(&logs[0]).contains("Another machine coordinates the cluster now"),
            "two coordinators: {reply}"
        );
        assert!(
            Instant::now() < deadline,
            "it does not follow: {}",
            log_text(&logs[0])
        );
        thread::sleep(Duration::from_millis(100));
    }
    said(0, "STANDING BY to coordinate the cluster", 1);
    said(
        1,
        "PLANNING AGAIN with machine 1 (127.0.0.1), this machine, machine 3 ",
        1,
    );
    said(1, "READY again.", 1);
    fronts.iter().for_each(|&front| served(front));
    shown_on(1);
    assert_eq!(
        duties(1),
        [
            "standby".into(),
            "coordinator".into(),
            serde_json::Value::Null
        ]
    );
    kill_all_of(&states[1]);
    said(0, "TAKING OVER: ", 1);
    said(0, "READY: open ", 1);
    served(fronts[0]);
    served(fronts[2]);
    // (started again, it goes on as what it is now: machine 2 follows)
    let second = start(1, &logs[1]);
    said(1, "Another machine coordinates the cluster now", 1);
    said(1, "STANDING BY to coordinate the cluster", 1);
    all.of_one_release();
    drop((first, second));
}

#[cfg(all(feature = "test-backend", unix))]
#[derive(Clone, Copy, PartialEq)]
enum Tamper {
    None,
    /// #582: the coordinator's machine is killed, which has a standby.
    Standby,
    /// #582: two coordinators' machines are killed in turn, of five that may all coordinate.
    Any,
    /// #200: a machine is killed, and started again.
    Lost,
    /// #200: a machine comes back under another address, then the first one does.
    Moves,
    Level,
    Ranges,
    LoneRestart,
    /// #1310: the last machine is told another address for the first machine.
    Unreached,
    /// #450: machine 2 has none of the model's files, and takes them from the first.
    Takes,
    /// #200: the others find the first machine by themselves, name no model, and are let in by a
    /// yes on both screens.
    Finds,
    /// #200: a machine that stands between the two, and others that do not fit this cluster.
    Between,
    /// #200: nothing is changed; sixteen sessions, and requests that begin together at both machines.
    Together,
    /// #200: another model is started beside the cluster's own, answers, and is stopped.
    Beside,
    /// #200: a saved cluster starts again, and its last machine does so later than the others and
    /// loads for longer.
    Later,
    /// The other machine leaves the cluster while it serves, and joins a new one.
    Leaves,
}

/// The check words a program shows last, and how many times it showed any.
#[cfg(all(feature = "test-backend", unix))]
fn check_words(log: &Path) -> (String, usize) {
    let text = log_text(log);
    let words: Vec<&str> = text
        .lines()
        .filter_map(|l| l.trim().strip_prefix("check words: "))
        .collect();
    let last = words.last().map_or(String::new(), |w| (*w).to_owned());
    (last, words.len())
}
/// Both screens show the same check words.
#[cfg(all(feature = "test-backend", unix))]
fn same_words(up: &Path, join: &Path) -> Result<(), String> {
    let (first, other) = (check_words(up).0, check_words(join).0);
    match !first.is_empty() && first == other {
        true => Ok(()),
        false => Err(format!(
            "FAIL check-words: the first machine shows \"{first}\", the other one \"{other}\""
        )),
    }
}
/// A machine with a key of its own at a free port of this one's: it says that it is the cluster at
/// `first`, and passes on all that the machine that asks says.
#[cfg(all(feature = "test-backend", unix))]
fn between(first: std::net::SocketAddr) -> (std::net::SocketAddr, thread::JoinHandle<()>) {
    use starlings_security::pairing::{Asked, Door, Say};
    let offer = Asked::reach(first, Duration::from_secs(5))
        .unwrap()
        .offer()
        .clone();
    let here = "127.0.0.1:0".parse().unwrap();
    let door = Door::open(here, &offer.name, &offer.release, offer.cluster).unwrap();
    let at = door.local_addr().unwrap();
    let relay = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut guest = loop {
            match door.try_accept().unwrap() {
                Some(arrival) => break arrival.hear().unwrap(),
                None => thread::sleep(Duration::from_millis(20)),
            }
            assert!(Instant::now() < deadline, "none asked the machine between");
        };
        let mut asked = Asked::reach(first, Duration::from_secs(5)).unwrap();
        asked.knock(guest.machine().clone()).unwrap();
        loop {
            match asked.hear(Duration::from_secs(1)).unwrap() {
                Some(Say::Number(_)) => break,
                None => assert!(Instant::now() < deadline, "the first machine asked nothing"),
                other => panic!("{other:?}"),
            }
        }
        guest.words().unwrap();
        while !guest.gone() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(100));
        }
    });
    (at, relay)
}

/// #1297: a client that asks every 0.2 s while it runs, through the coordinator's web UI (once
/// its log says where) and its API (with a token it makes itself), and keeps every answer.
#[cfg(all(feature = "test-backend", unix))]
struct Asker {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<thread::JoinHandle<Vec<(&'static str, String)>>>,
}
#[cfg(all(feature = "test-backend", unix))]
impl Asker {
    fn start(coordinator: PathBuf, api: String, own: PathBuf) -> Self {
        use std::sync::atomic::Ordering::Relaxed;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let thread = thread::spawn(move || {
            let mut answers = Vec::new();
            let mut ui: Option<(String, String)> = None;
            let mut bearer: Option<(String, serde_json::Value)> = None;
            while !flag.load(Relaxed) {
                thread::sleep(Duration::from_millis(200));
                if ui.is_none() {
                    ui = log_text(coordinator.join("daemon.log"))
                        .lines()
                        .rev()
                        .find_map(|l| l.strip_prefix("UI_READY: http://"))
                        .and_then(|l| l.split_once("/#k="))
                        .map(|(a, k)| (a.to_owned(), k.to_owned()));
                }
                let Some((address, key)) = &ui else { continue };
                let head = format!(
                    "Host: {address}\r\nX-Starlings-UI: {key}\r\nContent-Type: application/json\r\n"
                );
                let body = serde_json::json!({"messages": [{"role": "user", "content": "hello"}],
                    "max_tokens": 8, "temperature": 0.0, "seed": 1});
                if let Some(reply) = ask(address, "POST /ui/v1/chat", &head, &body.to_string()) {
                    answers.push(("ui", reply));
                }
                if bearer.is_none() {
                    bearer = asker_token(&coordinator, &own, address, &head);
                }
                if let Some((bearer, model)) = &bearer {
                    let body = serde_json::json!({"model": model,
                        "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8,
                        "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": true});
                    let head = format!(
                        "Host: {api}\r\nAuthorization: Bearer {bearer}\r\nContent-Type: application/json\r\n"
                    );
                    if let Some(reply) =
                        ask(&api, "POST /v1/chat/completions", &head, &body.to_string())
                    {
                        answers.push(("api", reply));
                    }
                }
            }
            answers
        });
        Self {
            stop,
            thread: Some(thread),
        }
    }
    fn finish(mut self) -> Vec<(&'static str, String)> {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        self.thread.take().unwrap().join().unwrap()
    }
}
#[cfg(all(feature = "test-backend", unix))]
impl Drop for Asker {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}
/// One HTTP request; the whole reply, or None where nothing answered.
#[cfg(all(feature = "test-backend", unix))]
fn ask(address: &str, request: &str, head: &str, body: &str) -> Option<String> {
    use std::io::Write;
    let mut socket = TcpStream::connect(address).ok()?;
    socket
        .set_read_timeout(Some(Duration::from_secs(30)))
        .ok()?;
    write!(
        socket,
        "{request} HTTP/1.1\r\n{head}Content-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .ok()?;
    let mut reply = String::new();
    let _ = socket.read_to_string(&mut reply);
    (!reply.is_empty()).then_some(reply)
}
/// An API token for the cluster's client node (the UI's state names it and the model), made as
/// `up` makes its own; None until the coordinator answers.
#[cfg(all(feature = "test-backend", unix))]
fn asker_token(
    coordinator: &Path,
    own: &Path,
    ui: &str,
    head: &str,
) -> Option<(String, serde_json::Value)> {
    let state = ask(ui, "GET /ui/v1/state", head, "")?;
    let state: serde_json::Value = serde_json::from_str(state.split_once("\r\n\r\n")?.1).ok()?;
    let model = state["route"]["model"].clone();
    let client = state["nodes"]
        .as_array()?
        .iter()
        .find(|n| n["role"] == "controller")?["node"]
        .as_str()?
        .to_owned();
    let files = starlings_security::PrivateDir::open(own).ok()?;
    files
        .write_atomic_durable(
            "scopes.json",
            &serde_json::to_vec(&serde_json::json!([{"model": model, "action": "infer"}])).ok()?,
        )
        .ok()?;
    let _ = fs::remove_file(own.join("token.json"));
    let made = Command::new(BIN)
        .arg("--state-dir")
        .arg(coordinator)
        .args(["cluster", "token", &client])
        .arg(own.join("scopes.json"))
        .arg("600")
        .arg(own.join("token.json"))
        .output()
        .ok()?;
    if !made.status.success() {
        return None;
    }
    let token = starlings_security::ClientToken::load(&files, "token.json").ok()?;
    Some((token.bearer(), model))
}
/// #1297: the last other machine's stage restarts alone with another plan (its saved level and
/// plan check changed, as an honest machine given another plan would hold them): its
/// registry standing comes back, and still no request is issued to it. Then with its own plan
/// again: served.
#[cfg(all(feature = "test-backend", unix))]
fn lone_restart<P>(
    peers: &mut Vec<(P, PathBuf)>,
    peer_state: &Path,
    coordinator: &Path,
    own: &Path,
    api: &str,
    spawn: impl Fn(&Path) -> P,
) {
    let (peer, log) = peers.pop().unwrap();
    drop(peer);
    let files = starlings_security::PrivateDir::open(peer_state).unwrap();
    let saved = fs::read(peer_state.join("join.json")).unwrap();
    let mut other: serde_json::Value = serde_json::from_slice(&saved).unwrap();
    other["form"] = serde_json::json!({"level": "kestrel", "layout": "i6"});
    other["plan"] = serde_json::json!("ab".repeat(32));
    files
        .write_atomic_durable("join.json", &serde_json::to_vec(&other).unwrap())
        .unwrap();
    // (every worker online with a ready sample: the registry would schedule it)
    let schedulable = || {
        thread::sleep(Duration::from_millis(250));
        let out = Command::new(BIN)
            .arg("--state-dir")
            .arg(coordinator)
            .args(["cluster", "nodes"])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let nodes: serde_json::Value = text
            .strip_prefix("NODES: ")
            .and_then(|v| serde_json::from_str(v.trim()).ok())
            .unwrap_or_default();
        let workers: Vec<&serde_json::Value> = nodes
            .as_array()
            .map(|n| n.iter().filter(|n| n["role"] == "worker").collect())
            .unwrap_or_default();
        workers.len() >= 2 && workers.iter().all(|n| n["schedulable"] == true)
    };
    let wait = |what: &str| {
        let deadline = Instant::now() + Duration::from_secs(120);
        while !schedulable() {
            assert!(
                Instant::now() < deadline,
                "{what}: not schedulable: {}",
                log_text(&log)
            );
        }
    };
    let peer = spawn(&log);
    wait("restarted with another plan");
    let asker = Asker::start(coordinator.into(), api.into(), own.into());
    thread::sleep(Duration::from_secs(8));
    let answers = asker.finish();
    none_served(&answers);
    // (held out by its plan, not by its absence)
    assert!(schedulable());
    drop(peer);
    files.write_atomic_durable("join.json", &saved).unwrap();
    let peer = spawn(&log);
    wait("restarted with its own plan");
    let asker = Asker::start(coordinator.into(), api.into(), own.into());
    thread::sleep(Duration::from_secs(12));
    let answers = asker.finish();
    for via in ["ui", "api"] {
        assert!(
            answers
                .iter()
                .any(|(v, r)| *v == via && sse_text(r) == "ffffffff"),
            "{via} not served with its own plan back: {answers:?}"
        );
    }
    drop(peer);
}
/// What the asker got: no token from any stage on either way in, and each way refused in words
/// as not ready at least once.
#[cfg(all(feature = "test-backend", unix))]
fn none_served(answers: &[(&str, String)]) {
    for (via, reply) in answers {
        assert!(
            sse_text(reply).is_empty() && !reply.contains("[DONE]"),
            "{via} was answered: {reply}"
        );
    }
    for via in ["ui", "api"] {
        assert!(
            answers.iter().any(|(v, r)| *v == via
                && r.contains("503")
                && r.contains("Not ready: a stage of the cluster does not serve its plan yet")),
            "{via} never refused as not ready: {answers:?}"
        );
    }
}

/// The first machine at `door`, asked by machines that do not fit it and through one that stands
/// between: `join` is the command of the other machine, without where it asks.
#[cfg(all(feature = "test-backend", unix))]
fn between_the_two(
    up: &mut Option<impl std::ops::DerefMut<Target = Child>>,
    up_log: &Path,
    door: std::net::SocketAddr,
    cluster: &str,
    join: &mut dyn FnMut() -> Command,
) {
    use std::io::Write;
    let up = up.as_mut().unwrap();
    let deadline = Instant::now() + Duration::from_secs(60);
    while TcpStream::connect(door).is_err() {
        assert!(Instant::now() < deadline, "{}", log_text(up_log));
        thread::sleep(Duration::from_millis(100));
    }
    let at = door.to_string();
    let refused = |mut cmd: Command| {
        let out = cmd.stdin(std::process::Stdio::null()).output().unwrap();
        assert!(!out.status.success());
        String::from_utf8(out.stderr).unwrap()
    };
    let mut other = join();
    other
        .env("STARLINGS_TEST_RELEASE", "9.9.9")
        .args(["--at", &at]);
    let said = refused(other);
    assert!(
        said.contains(cluster) && said.contains("this machine 9.9.9: a cluster runs one release"),
        "{said}"
    );
    let mut other = join();
    other.args(["--at", &at, "--cluster", "lab"]);
    let said = refused(other);
    assert!(said.contains("another cluster than lab"), "{said}");
    // (one whose GPU holds the model whole needs no cluster. Where the first machine is a Mac, that
    // is asked with the approval code)
    if cfg!(not(target_os = "macos")) {
        let programs = tempfile::tempdir_in("/tmp").unwrap();
        let wrote = Command::new("/bin/sh")
        .arg("-c")
        .arg(r#"printf '#!/bin/sh\necho "Big GPU, 8.9, 1048576, 1048000, 580.0"\n' > "$1" && chmod 755 "$1""#)
        .arg("sh")
        .arg(programs.path().join("nvidia-smi"))
        .status()
        .unwrap();
        assert!(wrote.success());
        let path = std::env::join_paths(
            std::iter::once(programs.path().to_path_buf())
                .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
        )
        .unwrap();
        let mut other = join();
        other.env("PATH", path).args(["--at", &at]);
        let said = refused(other);
        assert!(
            said.contains("this machine's GPU holds the model whole"),
            "{said}"
        );
        let words = log_text(up_log);
        assert!(
            words.contains("is not let in: the model fits one of these GPUs whole (Big GPU)"),
            "{words}"
        );
    }
    // (none was a question here)
    assert_eq!(check_words(up_log).1, 0);

    // The same check, first with nothing between the two, then with a machine there: only then
    // does it fail, by its name.
    let log = up_log.with_file_name("between.log");
    let mut words = |at: &str, asked: usize| {
        let file = fs::File::create(&log).unwrap();
        let mut asks = join()
            .args(["--at", at])
            .stdin(std::process::Stdio::piped())
            .stdout(file.try_clone().unwrap())
            .stderr(file)
            .spawn()
            .unwrap();
        let mut seen = false;
        while check_words(up_log).1 < asked || check_words(&log).1 < 1 {
            // (the machine asked about before went: the next question is put once a line is typed)
            // (`log_text` is of whole lines, and a question's own has no end)
            let screen = String::from_utf8_lossy(&fs::read(up_log).unwrap()).into_owned();
            if !seen && screen.contains("Another machine asks to join: press Enter") {
                seen = true;
                assert_eq!(check_words(up_log).1, asked - 1);
                writeln!(up.stdin.as_mut().unwrap()).unwrap();
            }
            let logs = format!("{}\n== {}", log_text(up_log), log_text(&log));
            assert!(Instant::now() < deadline, "no words: {logs}");
            thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(seen, asked > 1);
        let same = same_words(up_log, &log);
        thread::sleep(Duration::from_millis(1200));
        writeln!(asks.stdin.as_mut().unwrap(), "n").unwrap();
        assert!(!asks.wait().unwrap().success());
        let said = log_text(&log);
        assert!(
            said.contains("another machine stands between them"),
            "{said}"
        );
        same
    };
    assert_eq!(words(&at, 1), Ok(()));
    // (an address has one place in the line: the next asks once the first is seen to be gone)
    let deadline = Instant::now() + Duration::from_secs(60);
    while !log_text(up_log).contains(" asks no longer.") {
        assert!(Instant::now() < deadline, "{}", log_text(up_log));
        thread::sleep(Duration::from_millis(100));
    }
    let (relay_at, relay) = between(door);
    let failed = words(&relay_at.to_string(), 2).unwrap_err();
    assert!(failed.starts_with("FAIL check-words: "), "{failed}");
    println!("{failed}");
    relay.join().unwrap();
    // (and the first machine waits on, with none let in)
    assert!(up.try_wait().unwrap().is_none(), "{}", log_text(up_log));
}

/// #200: `join` with no model, no address and no code: the machines find the first one, all show
/// the same words, one yes on each screen lets each in, and the cluster answers; then it is no
/// longer asked, and `join` alone serves each one's stage again.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_machines_find_the_first_and_are_let_in() {
    onboarding_with(3, Tamper::Finds);
}

/// #200: with a machine between the two that has a key of its own, the screens show other words;
/// a machine of another release or with another cluster's name is told so in words.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_a_machine_between_the_two_shows_other_words() {
    onboarding_with(2, Tamper::Between);
}

/// `Tamper::Together`'s part once two machines serve sixteen sessions: sixteen clients that ask at the same moment, at the machine
/// that coordinates and at the one that passes its requests on, three times each. Every one has the answer it gets alone.
#[cfg(all(feature = "test-backend", unix))]
fn begin_together(
    coordinator: &Path,
    fronts: [u16; 2],
    ask_at: impl Fn(u16, &str, u32) -> String + Sync,
    logs: impl Fn() -> String,
) {
    let until = Instant::now() + Duration::from_secs(20);
    while TcpStream::connect(("127.0.0.1", fronts[1])).is_err() {
        assert!(Instant::now() < until, "machine 2 has no API: {}", logs());
        thread::sleep(Duration::from_millis(50));
    }
    let mut unanswered = Vec::new();
    for wave in 0..3 {
        for (machine, front) in (1..).zip(fronts) {
            // (each time in a second of its own)
            thread::sleep(Duration::from_millis(1100));
            let begin = std::sync::Barrier::new(16);
            let ask = |_| {
                begin.wait();
                ask_at(front, "hello", 8)
            };
            let replies: Vec<String> = thread::scope(|threads| {
                let asked: Vec<_> = (0..16).map(|n| threads.spawn(move || ask(n))).collect();
                asked.into_iter().map(|a| a.join().unwrap()).collect()
            });
            for reply in replies {
                if !reply.trim_end().ends_with("data: [DONE]") || sse_text(&reply) != "ffffffff" {
                    unanswered.push(format!("at machine {machine}, time {wave}: {reply}"));
                }
            }
        }
    }
    let reports = log_records(coordinator.join("daemon.log"), "PIPELINE_REPORT ");
    let sessions: std::collections::BTreeSet<_> = reports
        .iter()
        .filter_map(|r| r["session"].as_u64())
        .collect();
    println!("TOGETHER sessions_used={}", sessions.len());
    assert!(
        unanswered.is_empty(),
        "{} of 96 requests that began together have no whole answer: {}\n{}",
        unanswered.len(),
        unanswered.join("\n"),
        logs()
    );
}

/// `glyd cluster leave` on a machine that joined needs no option, ends its `join`, and is told to the
/// machine that coordinates, whose words name the command that takes it out; `join` afterwards makes a
/// new key, which is approved anew, with the model's files that stayed.
#[cfg(all(feature = "test-backend", unix))]
#[test]
#[ignore = "explicit onboarding qualification; two interactive processes, twice"]
fn pipeline_fake_engine_a_machine_leaves_and_joins_a_new_cluster() {
    onboarding_with(2, Tamper::Leaves);
}

/// `Tamper::Leaves`'s part once two machines serve: `up` and `join` start a new first machine and the
/// one that left, each at a state directory with its output in a file.
#[cfg(all(feature = "test-backend", unix))]
fn leave_and_join_again<P: std::ops::DerefMut<Target = Child>>(
    (first, first_log, state): (P, &Path, &Path),
    ((mut second, second_log), second_state): ((P, PathBuf), &Path),
    root: &Path,
    up: impl Fn(&Path, &Path) -> P,
    join: impl Fn(&Path, &Path) -> P,
) {
    use std::io::Write;
    let run = |state: &Path, words: &[&str]| {
        let out = Command::new(BIN)
            .arg("--state-dir")
            .arg(state)
            .args(words)
            .output()
            .unwrap();
        let text = [out.stdout, out.stderr].map(|o| String::from_utf8(o).unwrap());
        (out.status.success(), text.concat())
    };
    let node = |state: &Path| {
        let config = fs::read(state.join("stage/config.json")).unwrap();
        let config: serde_json::Value = serde_json::from_slice(&config).unwrap();
        config["node"].as_str().unwrap().to_owned()
    };
    let until = |what: &str, seconds: u64, ready: &mut dyn FnMut() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(seconds);
        while !ready() {
            assert!(
                Instant::now() < deadline,
                "{what}: {}\n== the other\n{}",
                log_text(first_log),
                log_text(&second_log)
            );
            thread::sleep(Duration::from_millis(100));
        }
    };
    let (done, said) = run(state, &["cluster", "leave"]);
    assert!(!done && said.contains("this machine coordinates"), "{said}");
    let (done, said) = run(&root.join("nowhere"), &["cluster", "leave"]);
    assert!(!done && said.contains("has joined no cluster"), "{said}");

    let old = node(second_state);
    let revoke = format!("starlings cluster revoke {old}");
    let (done, said) = run(second_state, &["cluster", "leave"]);
    assert!(done, "{said}");
    assert!(
        said.contains("This machine has left the cluster."),
        "{said}"
    );
    assert!(said.contains(&revoke), "{said}");
    assert!(said.contains("The model's files stay here, "), "{said}");
    assert!(!said.contains("is not told"), "{said}");
    until("the join did not end", 30, &mut || {
        second.try_wait().unwrap().is_some()
    });
    let words = log_text(&second_log);
    assert!(second.wait().unwrap().success(), "{words}");
    assert!(
        words.ends_with("This machine has left the cluster.\n"),
        "{words}"
    );
    assert!(!words.contains("starting it again"), "{words}");
    let told = "LEFT: machine 2 (127.0.0.1) left the cluster.";
    until("the first machine says nothing", 30, &mut || {
        log_text(first_log).contains(&format!("{revoke} --state-dir '"))
    });
    let words = log_text(first_log);
    assert_eq!(words.matches(told).count(), 1, "{words}");
    let (done, said) = run(second_state, &["cluster", "leave"]);
    assert!(done && said.contains("left the cluster before"), "{said}");
    let (done, said) = run(state, &["cluster", "revoke", &old]);
    assert!(done, "{said}");
    drop(first);

    let (new_state, new_log) = (root.join("new/state"), root.join("new.log"));
    let again_log = root.join("again.log");
    let mut new = up(&new_state, &new_log);
    let code_file = new_state.join("join-code-1.json");
    let logs = || format!("{}\n== {}", log_text(&new_log), log_text(&again_log));
    let deadline = Instant::now() + Duration::from_secs(120);
    let wait = |ready: &mut dyn FnMut() -> bool| {
        while !ready() {
            assert!(Instant::now() < deadline, "{}", logs());
            thread::sleep(Duration::from_millis(100));
        }
    };
    wait(&mut || code_file.exists());
    let code: String = serde_json::from_slice(&fs::read(&code_file).unwrap()).unwrap();
    let mut again = join(second_state, &again_log);
    writeln!(again.stdin.as_mut().unwrap(), "{code}").unwrap();
    let shown = "It then asks for this check; type it there: ";
    wait(&mut || log_text(&again_log).contains(shown));
    let text = log_text(&again_log);
    let check = text.lines().find_map(|l| l.strip_prefix(shown)).unwrap();
    let pasted = text.split("Paste this on the first machine:").nth(1);
    let approval = pasted.unwrap().split_whitespace().next().unwrap();
    writeln!(new.stdin.as_mut().unwrap(), "{approval}\n{check}").unwrap();
    wait(&mut || log_text(&new_log).contains("READY: open "));
    let text = log_text(&again_log);
    assert!(text.contains("it begins anew, with a new key"), "{text}");
    assert!(!text.contains("Serve the saved stage again"), "{text}");
    assert_ne!(node(second_state), old);
}

#[cfg(all(feature = "test-backend", unix))]
fn onboarding(machines: u32) {
    onboarding_with(machines, Tamper::None);
}

#[cfg(all(feature = "test-backend", unix))]
fn onboarding_with(machines: u32, tamper: Tamper) {
    use std::io::Write;
    static PORTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    // `up` uses fixed operator ports. (Free as well after a test that failed with them.)
    let _ports = PORTS.lock().unwrap_or_else(|e| e.into_inner());
    // ... at offsets (`UP_PORTS`) from a base a test build moves: this binary's own ports, so that
    // jobs running side by side on one machine do not meet on 9741
    let ports = match tamper {
        Tamper::Beside => BESIDE_PORTS,
        _ => UP_PORTS,
    };
    let base = test_ports(ports).to_string();
    // (`Tamper::Standby`: the API's port on the last machine, which shares this one's loopback)
    // (the API of each other machine, on one test machine)
    let fronts: Vec<u16> = (1..machines).map(|_| test_ports(2)).collect();
    // Nested state paths must still fit the Unix socket path bound on macOS.
    // A new cluster makes some thirty synced writes before it asks for others and more with each
    // of them, and a disk that others keep busy takes most of a second for each: no wait below is
    // for the disk, so the state is in memory where this machine has it.
    let temp = tempfile::tempdir_in("/dev/shm")
        .or_else(|_| tempfile::tempdir_in("/tmp"))
        .unwrap();
    let root = temp.path().canonicalize().unwrap();
    // (a container's /dev/shm runs no program)
    let programs = tempfile::tempdir_in("/tmp").unwrap();
    let cache = root.join("hub");
    let repo = cache.join("models--fixture--model");
    let revision = "a".repeat(40);
    let model = repo.join("snapshots").join(&revision);
    fs::create_dir_all(&model).unwrap();
    fs::create_dir(repo.join("refs")).unwrap();
    fs::write(repo.join("refs/main"), revision).unwrap();
    // (the stand-in engine describes and plans the layers config.json says)
    let layer_count = machines.max(2);
    fs::write(
        model.join("config.json"),
        // (#194: three machines keep a mixture's experts, each its own layers' in its memory)
        format!(
            r#"{{"num_hidden_layers":{layer_count},"num_key_value_heads":1,"head_dim":4,"num_experts":{}}}"#,
            if machines == 3 { 8 } else { 0 }
        ),
    )
    .unwrap();
    fs::write(model.join("tokenizer.json"), b"{}").unwrap();
    let header = serde_json::to_vec(&serde_json::json!({
        "model.embed_tokens.weight": {"data_offsets": [0, 1]},
        "model.layers.0.weight": {"data_offsets": [1, 2]},
        "model.layers.1.weight": {"data_offsets": [2, 3]},
        "lm_head.weight": {"data_offsets": [3, 4]}}))
    .unwrap();
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header);
    weights.extend([0; 4]);
    fs::write(model.join("model.safetensors"), weights).unwrap();
    let driver = programs.path().join("nvidia-smi");
    // Written by a child shell, not here: a file this process holds open for writing can be
    // inherited by a child another test thread forks at that moment, and executing the file
    // while that child lives fails with "Text file busy" (ETXTBSY).
    let wrote = Command::new("/bin/sh")
        .arg("-c")
        .arg(r#"printf '#!/bin/sh\nprintf "Fake GPU, 8.9, 16384, 16384, 580.0\\n"\n' > "$1" && chmod 755 "$1""#)
        .arg("sh")
        .arg(&driver)
        .status()
        .unwrap();
    assert!(wrote.success());
    assert_eq!(
        fs::read_to_string(&driver).unwrap(),
        "#!/bin/sh\nprintf \"Fake GPU, 8.9, 16384, 16384, 580.0\\n\"\n"
    );
    let path = std::env::join_paths(
        std::iter::once(programs.path().to_path_buf())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    let state = root.join("missing/parents/state");
    let peer_state = |k: u32| root.join(format!("peer{k}/state"));
    // (the asking client's own files: its scopes and token)
    let own = root.join("asker");
    fs::create_dir(&own).unwrap();
    fs::set_permissions(&own, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
    // #200: three machines at a level the first names (the second names it too, the third
    // takes it from the plan); the others at the planner's choice
    let (named, joined): (&str, &[&str]) = if machines == 3 {
        (
            "fixture/model:wren",
            &["fixture/model:wren", "fixture/model"],
        )
    } else {
        ("fixture/model", &["fixture/model"; 7])
    };
    let level = if machines == 3 {
        "level wren (four-bit codes; experts in each machine's memory)"
    } else {
        "level penguin"
    };
    // (no other test's cluster has this name, and no other computer hears of it)
    let finds = tamper == Tamper::Finds;
    let cluster = format!("den-{base}");
    let announce = match tamper {
        Tamper::Finds | Tamper::Moves => "127.0.0.1",
        _ => "none",
    };
    let host = std::cell::Cell::new("127.0.0.1");
    let door = std::net::SocketAddr::from(([127, 0, 0, 1], base.parse::<u16>().unwrap() + 2));
    let command = || {
        let mut cmd = Command::new(BIN);
        cmd.env("PATH", &path)
            .env("STARLINGS_TEST_ANNOUNCE_ON", announce)
            .env("HF_HUB_CACHE", &cache)
            .env("STARLINGS_TEST_PORT_BASE", &base)
            .args(["--state-dir"])
            .arg(&state)
            // The stand-in has no fetch command: this succeeds only by reusing the cached pin.
            .args(["up", "--model", named])
            .args(["--machines", &machines.to_string(), "--host", host.get()])
            .args(["--engine", BIN, "--ctx", "128", "--drafts", "0", "--yes"])
            .args(["--cluster", &cluster]);
        let standby = match tamper {
            Tamper::Standby => Some("2"),
            Tamper::Any => Some("any"),
            _ => None,
        };
        if standby.is_some() || matches!(tamper, Tamper::Lost | Tamper::Moves) {
            cmd.env("STARLINGS_TEST_REPLAN_SECONDS", "8");
        }
        if let Some(standby) = standby {
            cmd.args(["--standby", standby]);
        }
        if tamper == Tamper::Together {
            cmd.args(["--sessions", "16"]);
        }
        if tamper == Tamper::Later {
            cmd.args(["--sessions", "8"]);
        }
        cmd
    };
    struct Up(Child);
    impl std::ops::Deref for Up {
        type Target = Child;
        fn deref(&self) -> &Child {
            &self.0
        }
    }
    impl std::ops::DerefMut for Up {
        fn deref_mut(&mut self) -> &mut Child {
            &mut self.0
        }
    }
    impl Drop for Up {
        fn drop(&mut self) {
            let _ = Command::new("kill")
                .args(["-INT", &self.0.id().to_string()])
                .output();
            let deadline = Instant::now() + Duration::from_secs(30);
            while self.0.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(100));
            }
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    for _ in 0..2 {
        let log_path = root.join("up.log");
        let spawn_up = || {
            let log = fs::File::create(&log_path).unwrap();
            Up(command()
                .stdin(std::process::Stdio::piped())
                .stdout(log.try_clone().unwrap())
                .stderr(log)
                .spawn()
                .unwrap())
        };
        // Each other machine: its join code, then its approval code and check typed into `up`,
        // which then sends every machine the plan.
        let fresh = machines > 1 && !peer_state(1).join("join.json").exists();
        // (#1297: on the saved restart of two, the other starts first and waits longer than the
        // fixed 15 s its stage once gave the first machine's registry, which failed it; a saved
        // cluster's machines start in any order. Three restart together, as before.)
        let late = machines == 2 && !fresh;
        if tamper == Tamper::Later && !fresh {
            fs::create_dir(model.join("fixture")).unwrap();
            fs::write(model.join("fixture/prepare-ms-2"), "45000").unwrap();
        }
        let mut up = (!late).then(spawn_up);
        let mut peers = Vec::new();
        for k in 1..machines {
            if tamper == Tamper::Later && !fresh && k + 1 == machines {
                // (longer than a machine whose program ended is waited for)
                thread::sleep(Duration::from_secs(45));
            }
            let code_file = state.join(format!("join-code-{k}.json"));
            if fresh {
                let deadline = Instant::now() + Duration::from_secs(30);
                while !code_file.exists() {
                    assert!(
                        up.as_mut().unwrap().0.try_wait().unwrap().is_none(),
                        "{}",
                        log_text(&log_path)
                    );
                    assert!(
                        Instant::now() < deadline,
                        "join code not published: {}",
                        log_text(&log_path)
                    );
                    thread::sleep(Duration::from_millis(100));
                }
            }
            let peer_log_path = root.join(format!("join{k}.log"));
            let peer_log = fs::File::create(&peer_log_path).unwrap();
            let mut joining = Command::new(BIN);
            // (the last machine's plan changed on its way, where the test says so)
            let change = match tamper {
                Tamper::None
                | Tamper::LoneRestart
                | Tamper::Lost
                | Tamper::Moves
                | Tamper::Standby
                | Tamper::Any
                | Tamper::Finds
                | Tamper::Between
                | Tamper::Takes
                | Tamper::Together
                | Tamper::Beside
                | Tamper::Later
                | Tamper::Leaves => None,
                Tamper::Level => {
                    Some(serde_json::json!({"/form": {"level": "kestrel", "layout": "i6"}}))
                }
                Tamper::Ranges => Some(serde_json::json!({"/ranges": [[0, 2], [2, 2]]})),
                Tamper::Unreached => Some(serde_json::json!({"/hosts/0": "127.0.0.2"})),
            };
            if matches!(tamper, Tamper::Lost | Tamper::Standby) && k == 1 {
                fs::create_dir_all(gate_of(&state)).unwrap();
                joining.env("STARLINGS_TEST_PHASE_GATE", gate_of(&state));
            }
            if matches!(tamper, Tamper::Standby | Tamper::Any) {
                joining.env("STARLINGS_TEST_REPLAN_SECONDS", "8");
            }
            if matches!(tamper, Tamper::Standby | Tamper::Any | Tamper::Together) {
                let own = fronts[k as usize - 1];
                joining.env("STARLINGS_TEST_FRONT_PORT", own.to_string());
            }
            if let Some(change) = change.filter(|_| k + 1 == machines) {
                joining.env("STARLINGS_TEST_PLAN_CHANGE", change.to_string());
            }
            let takes = matches!(tamper, Tamper::Takes | Tamper::Leaves) && k == 1;
            let (hub, model): (_, &[&str]) = match takes {
                true => (root.join("no-hub"), &["join", "--from-first"]),
                false if finds && fresh => (cache.clone(), &["join", "--cluster", &cluster]),
                false if finds => (cache.clone(), &["join"]),
                false => (cache.clone(), &["join", "--model", joined[k as usize - 1]]),
            };
            if tamper == Tamper::Between {
                between_the_two(&mut up, &log_path, door, &cluster, &mut || {
                    let mut join = Command::new(BIN);
                    join.env("PATH", &path)
                        .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
                        .env("HF_HUB_CACHE", &cache)
                        .arg("--state-dir")
                        .arg(peer_state(k))
                        .args(["join", "--engine", BIN, "--host", "127.0.0.1", "--yes"]);
                    join
                });
                return;
            }
            let mut peer = Up(joining
                .env("PATH", &path)
                .env("STARLINGS_TEST_ANNOUNCE_ON", announce)
                .env("STARLINGS_TEST_PORT_BASE", &base)
                .env("HF_HUB_CACHE", &hub)
                .arg("--state-dir")
                .arg(peer_state(k))
                .args(model)
                .args(["--engine", BIN, "--host", "127.0.0.1", "--yes"])
                .stdin(std::process::Stdio::piped())
                .stdout(peer_log.try_clone().unwrap())
                .stderr(peer_log)
                .spawn()
                .unwrap());
            if fresh && !finds {
                let code: String = serde_json::from_slice(&fs::read(&code_file).unwrap()).unwrap();
                writeln!(peer.0.stdin.as_mut().unwrap(), "{code}").unwrap();
            }
            peers.push((peer, peer_log_path));
        }
        if late {
            let deadline = Instant::now() + Duration::from_secs(60);
            for k in 1..machines {
                let log = peer_state(k).join("stage/daemon.log");
                while log_text(&log).matches("DAEMON_READY").count() < 2 {
                    assert!(
                        Instant::now() < deadline,
                        "machine {k}'s stage did not start"
                    );
                    thread::sleep(Duration::from_millis(100));
                }
            }
            thread::sleep(Duration::from_secs(16));
            up = Some(spawn_up());
        }
        let mut up = up.unwrap();
        let said = |command: &str| {
            let out = Command::new(BIN)
                .arg("--state-dir")
                .arg(&state)
                .args(["cluster", command])
                .output()
                .unwrap();
            [out.stdout, out.stderr].map(|o| String::from_utf8(o).unwrap())
        };
        // (whether machines may ask to join: a sentence in the plain form, a field of each entry
        // in the list that programs read, both of whose outputs are that list and nothing else)
        let joining = |word: &str| {
            let [status, _] = said("status");
            assert!(status.contains(&format!("\nJOINING: {word}: ")), "{status}");
            // (the table has the sentence only while they may)
            let table = Command::new(BIN)
                .arg("--state-dir")
                .arg(&state)
                .arg("status")
                .output()
                .unwrap();
            let table = String::from_utf8(table.stdout).unwrap();
            assert!(table.contains("MACHINE"), "{table}");
            assert_eq!(
                table.contains("\njoining is open: "),
                word == "open",
                "{table}"
            );
            let list = said("nodes").concat();
            let nodes: Vec<serde_json::Value> =
                serde_json::from_str(list.strip_prefix("NODES: ").unwrap().trim()).expect(&list);
            assert!(!nodes.is_empty(), "{list}");
            assert!(nodes.iter().all(|n| n["joining"] == word), "{list}");
        };
        if fresh && finds {
            // (both ask from one address: the second waits for the first to be answered, and asks
            // again by itself)
            for n in 1..machines as usize {
                let deadline = Instant::now() + Duration::from_secs(60);
                let logs = || {
                    let all = peers.iter().map(|p| log_text(&p.1)).collect::<Vec<_>>();
                    format!("{}\n== {}", log_text(&log_path), all.join("\n== "))
                };
                while check_words(&log_path).1 < n {
                    assert!(Instant::now() < deadline, "none asks: {}", logs());
                    thread::sleep(Duration::from_millis(100));
                }
                joining("open");
                // (the one that shows them, within a moment)
                let asks = loop {
                    let shows = |p: &(Up, PathBuf)| same_words(&log_path, &p.1).is_ok();
                    if let Some(k) = peers.iter().position(shows) {
                        break k;
                    }
                    assert!(Instant::now() < deadline, "FAIL check-words: {}", logs());
                    thread::sleep(Duration::from_millis(100));
                };
                // (a line typed as the question comes is no answer to it)
                thread::sleep(Duration::from_millis(1200));
                writeln!(peers[asks].0.0.stdin.as_mut().unwrap(), "y").unwrap();
                writeln!(up.0.stdin.as_mut().unwrap(), "y").unwrap();
            }
        } else if fresh {
            // (the approval codes in reverse order: each says its own place)
            for (peer, peer_log_path) in peers.iter_mut().rev() {
                let deadline = Instant::now() + Duration::from_secs(30);
                loop {
                    let text = log_text(&*peer_log_path);
                    if let Some(check) = text.lines().find_map(|l| {
                        l.strip_prefix("It then asks for this check; type it there: ")
                    }) {
                        let code = text
                            .split("Paste this on the first machine:")
                            .nth(1)
                            .unwrap()
                            .split_whitespace()
                            .next()
                            .unwrap();
                        writeln!(up.0.stdin.as_mut().unwrap(), "{code}\n{check}").unwrap();
                        break;
                    }
                    assert!(peer.0.try_wait().unwrap().is_none(), "{text}");
                    assert!(
                        Instant::now() < deadline,
                        "peer approval not published: {text}"
                    );
                    thread::sleep(Duration::from_millis(100));
                }
            }
            let last = peers.len() - 1;
            let peer_logs: Vec<std::path::PathBuf> = peers.iter().map(|p| p.1.clone()).collect();
            // (#1297: a client asks every 0.2 s from the moment the coordinator runs)
            let asker = (tamper == Tamper::Level).then(|| {
                Asker::start(
                    state.join("coordinator"),
                    format!("127.0.0.1:{}", base.parse::<u16>().unwrap() + 9),
                    own.clone(),
                )
            });
            if matches!(tamper, Tamper::Level | Tamper::Ranges | Tamper::Unreached) {
                let (process, log, words): (&mut Up, &std::path::Path, &[&str]) = match tamper {
                    Tamper::Unreached => (
                        &mut peers[last].0,
                        &peer_logs[last],
                        &[
                            "the plan names 127.0.0.2 as the first machine, which this machine \
                             joined at 127.0.0.1: it is not this cluster's plan",
                        ],
                    ),
                    Tamper::Level => (
                        &mut up,
                        &log_path,
                        &[
                            "machine 2 (127.0.0.1) serves another plan than this machine's: it \
                             loaded layers 1..2:i6 (plan check ",
                            "this machine planned layers 1..2 there at penguin",
                        ],
                    ),
                    _ => (
                        &mut peers[last].0,
                        &peer_logs[last],
                        &[
                            "machine 1 (127.0.0.1) planned layers 0..2, 2..2 for the stages, and \
                           this machine's engine plans 0..1, 1..2 for the same machines",
                        ],
                    ),
                };
                let deadline = Instant::now() + Duration::from_secs(90);
                while process.0.try_wait().unwrap().is_none() {
                    assert!(Instant::now() < deadline, "not refused: {}", log_text(log));
                    thread::sleep(Duration::from_millis(100));
                }
                let said = log_text(log);
                for w in words {
                    assert!(said.contains(w), "{said}");
                }
                // (nothing was served: no token for a client, and no answer to one that asked)
                assert!(!state.join("coordinator/token.json").exists());
                if let Some(asker) = asker {
                    none_served(&asker.finish());
                }
                return;
            }
        }
        // (one machine's part starts again at a time, six seconds apart)
        let long = 45 + 10 * (machines as u64).saturating_sub(2);
        let loads = if tamper == Tamper::Later { 75 } else { 0 };
        let begun = Instant::now();
        let deadline = begun + Duration::from_secs(long + loads);
        loop {
            let text = log_text(&log_path);
            if text.contains("READY: open ") {
                if tamper == Tamper::Later && !fresh {
                    // (what this case is about: the late machine is slow to load as well)
                    let loaded = begun.elapsed();
                    println!("the late machine served after {loaded:?}");
                    assert!(
                        loaded > Duration::from_secs(40),
                        "it loaded no 45 s: {text}"
                    );
                }
                if finds {
                    // (all are here: no other is heard)
                    joining("closed");
                    assert!(TcpStream::connect(door).is_err());
                }
                // (every machine says the level it loads)
                assert!(text.contains(level), "{text}");
                for (_, peer_log) in &peers {
                    let said = log_text(peer_log);
                    assert!(said.contains(level), "{said}");
                }
                // (#194: each machine that joins says its links, with the rate it measured)
                let own = "GPU on PCIe 4 x16; fix0 25.0 Gb/s, RDMA";
                let measured = |words: &str| {
                    words.contains(own) && words.ends_with(" there and back (measured)")
                };
                if fresh {
                    let mut lines = text.lines().skip_while(|l| *l != "Links:").skip(1);
                    let first = lines.next().unwrap_or_default();
                    assert!(first.ends_with(own), "{text}");
                    for (k, (_, peer_log)) in peers.iter().enumerate() {
                        let line = lines.next().unwrap_or_default();
                        let name = format!("  machine {} (127.0.0.1): ", k + 2);
                        assert!(line.starts_with(&name) && measured(line), "{text}");
                        let said = log_text(peer_log);
                        let mut said = said.lines();
                        let line = said.find(|l| l.starts_with("  this machine's links: "));
                        assert!(line.is_some_and(measured), "{line:?}");
                    }
                }
                if tamper == Tamper::Takes {
                    let said = log_text(&peers[0].1);
                    let took = said.contains("all here, each held to its SHA-256: ");
                    // (what it took once is not asked for again)
                    assert_eq!(took, fresh, "{said}");
                    assert!(!root.join("no-hub").exists());
                    let up = text.contains("machine 2 (127.0.0.1) has the model's files.");
                    assert_eq!(up, fresh, "{text}");
                }
                break;
            }
            assert!(up.0.try_wait().unwrap().is_none(), "{text}");
            assert!(
                Instant::now() < deadline,
                "up did not become ready: {text}\n{}\n{}",
                peers
                    .iter()
                    .map(|(_, l)| fs::read_to_string(l).unwrap_or_default())
                    .collect::<Vec<_>>()
                    .join("\n== another machine\n"),
                (1..machines)
                    .map(|k| peer_state(k).join("stage"))
                    .chain([state.join("coordinator"), state.join("stage0")])
                    .map(|d| format!("== {}\n{}", d.display(), log_text(d.join("daemon.log"))))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
            thread::sleep(Duration::from_millis(100));
        }
        let coordinator = state.join("coordinator");
        let token = starlings_security::ClientToken::load(
            &starlings_security::PrivateDir::open(&coordinator).unwrap(),
            "token.json",
        )
        .unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&fs::read(state.join("up.json")).unwrap()).unwrap();
        let front = base.parse::<u16>().unwrap() + 9;
        let ask_of = |model: &serde_json::Value, front: u16, content: &str, tokens: u32| {
            let chat = format!("127.0.0.1:{front}");
            let body = serde_json::to_vec(&serde_json::json!({"model": model,
                "messages": [{"role": "user", "content": content}], "max_tokens": tokens,
                "temperature": 0.0, "top_p": 1.0, "seed": 1, "stream": true}))
            .unwrap();
            let mut reply = String::new();
            let Ok(mut socket) = TcpStream::connect(&chat) else {
                return reply;
            };
            socket
                // (an answer that waits for the next coordinator before its first text is silent)
                .set_read_timeout(Some(Duration::from_secs(90)))
                .unwrap();
            write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {chat}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", token.bearer(), body.len()).unwrap();
            socket.write_all(&body).unwrap();
            // (where the coordinator is killed as it answers, the connection ends as it may)
            let _ = socket.read_to_string(&mut reply);
            reply
        };
        let ask_at = |front: u16, content: &str, tokens: u32| {
            ask_of(&saved["manifest"], front, content, tokens)
        };
        let ask = |content: &str, tokens: u32| ask_at(front, content, tokens);
        let reply = ask("hello", 8);
        // (the daemons' logs, where the answer is not whole)
        let logs = || {
            let mut dirs = vec![
                coordinator.clone(),
                state.join("stage0"),
                state.join("stage1"),
            ];
            dirs.extend((1..machines).map(|k| peer_state(k).join("stage")));
            dirs.iter()
                .map(|d| {
                    let log = log_text(d.join("daemon.log"));
                    let tail: Vec<&str> = log.lines().rev().take(30).collect();
                    format!(
                        "== {}\n{}",
                        d.display(),
                        tail.into_iter().rev().collect::<Vec<_>>().join("\n")
                    )
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(
            reply.trim_end().ends_with("data: [DONE]"),
            "{reply}\n{}",
            logs()
        );
        assert_eq!(sse_text(&reply), "ffffffff");
        let planned: serde_json::Value =
            serde_json::from_slice(&fs::read(state.join("up.json")).unwrap()).unwrap();
        let stages = machines.max(2) as usize;
        assert_eq!(
            planned["ranges"].as_array().unwrap().len(),
            stages,
            "{planned}"
        );
        assert_eq!(planned["ranges"][stages - 1][1], layer_count, "{planned}");
        if tamper == Tamper::Later && !fresh {
            // (until the late one was heard for a minute and counts like the others)
            let deadline = Instant::now() + Duration::from_secs(90);
            loop {
                let text = log_text(&log_path);
                assert!(
                    !text.contains("LOST: ") && !text.contains("PLANNING AGAIN"),
                    "FAIL a-late-machine-serves-with-the-others: {text}"
                );
                let nodes = said("nodes").concat();
                let list = nodes.trim().strip_prefix("NODES: ").unwrap_or("null");
                let list: serde_json::Value = serde_json::from_str(list).unwrap_or_default();
                let steady = list.as_array().is_some_and(|all| {
                    let workers = all.iter().filter(|n| n["role"] == "worker");
                    let steady = |n: &serde_json::Value| {
                        n["presence"]["state"] == "here" && n["presence"]["away_ms"] == "0"
                    };
                    workers.clone().count() == machines as usize && workers.clone().all(steady)
                });
                if steady {
                    break;
                }
                assert!(Instant::now() < deadline, "{nodes}\n{}", logs());
                thread::sleep(Duration::from_secs(1));
            }
            let text = log_text(&log_path);
            assert_eq!(text.matches("Loading the model...").count(), 1, "{text}");
            for (_, log) in &peers {
                let text = log_text(log);
                assert_eq!(text.matches("Loading layers ").count(), 1, "{text}");
            }
            let reply = ask("hello", 8);
            assert_eq!(sse_text(&reply), "ffffffff", "{reply}\n{}", logs());
            return;
        }
        if tamper == Tamper::Together {
            begin_together(&coordinator, [front, fronts[0]], ask_at, logs);
            return;
        }
        if tamper == Tamper::Beside {
            let second = cache.join("models--fixture--second");
            let at = second.join("snapshots").join("b".repeat(40));
            fs::create_dir_all(&at).unwrap();
            fs::create_dir(second.join("refs")).unwrap();
            fs::write(second.join("refs/main"), "b".repeat(40)).unwrap();
            for file in ["config.json", "tokenizer.json", "model.safetensors"] {
                fs::copy(model.join(file), at.join(file)).unwrap();
            }
            // (another model: its last byte)
            change_blob(&at, "model.safetensors");
            let word = |words: &[&str]| {
                let out = Command::new(BIN)
                    .env("HF_HUB_CACHE", &cache)
                    .arg("--state-dir")
                    .arg(&state)
                    .arg("cluster")
                    .args(words)
                    .output()
                    .unwrap();
                let said = String::from_utf8_lossy(&out.stdout).into_owned();
                let err = String::from_utf8_lossy(&out.stderr).into_owned();
                (out.status.success(), said, err)
            };
            let stands = |state: Option<&str>| {
                let deadline = Instant::now() + Duration::from_secs(60);
                loop {
                    let (_, said, err) = word(&["ps", "--json"]);
                    let all: serde_json::Value = serde_json::from_str(&said).unwrap_or_default();
                    let models = all["models"].as_array().cloned().unwrap_or_default();
                    let mut here = models.iter().filter(|m| m["model"] == "fixture/second");
                    let here = here.next().cloned();
                    if !models.is_empty()
                        && here.as_ref().and_then(|m| m["state"].as_str()) == state
                    {
                        return here;
                    }
                    assert!(
                        Instant::now() < deadline,
                        "not {state:?}: {said}{err}\n{}\n{}",
                        log_text(&log_path),
                        logs()
                    );
                    thread::sleep(Duration::from_millis(300));
                }
            };
            let args = ["--ctx", "128", "--drafts", "0", "--on", "1,2"];
            let (ok, said, err) = word(&[&["run", "fixture/second"], &args[..]].concat());
            assert!(ok, "{said}{err}");
            let files = stands(Some("ready")).unwrap()["files"].clone();
            assert_ne!(files, saved["manifest"]);
            for model in [&files, &saved["manifest"]] {
                let reply = ask_of(model, front, "hello", 8);
                assert_eq!(sse_text(&reply), "ffffffff", "{reply}\n{}", logs());
            }
            let (ok, said, err) = word(&["stop", "fixture/second"]);
            assert!(ok, "{said}{err}");
            stands(None);
            let reply = ask("hello", 8);
            assert_eq!(sse_text(&reply), "ffffffff", "{reply}\n{}", logs());
            return;
        }
        if tamper == Tamper::Lost {
            lose_a_machine(
                &mut peers,
                &state,
                &peer_state(1),
                &log_path,
                ask,
                |log: &Path| {
                    let peer_log = fs::File::create(log).unwrap();
                    Up(Command::new(BIN)
                        .env("PATH", &path)
                        .env("STARLINGS_TEST_PORT_BASE", &base)
                        .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
                        .env("HF_HUB_CACHE", &cache)
                        .arg("--state-dir")
                        .arg(peer_state(1))
                        .args(["join", "--model", joined[0], "--engine", BIN])
                        .args(["--host", "127.0.0.1", "--yes"])
                        .stdin(std::process::Stdio::piped())
                        .stdout(peer_log.try_clone().unwrap())
                        .stderr(peer_log)
                        .spawn()
                        .unwrap())
                },
            );
            return;
        }
        if tamper == Tamper::Moves {
            let second = |log: &Path, host: &str| {
                let out = fs::File::create(log).unwrap();
                Up(Command::new(BIN)
                    .env("PATH", &path)
                    .env("STARLINGS_TEST_PORT_BASE", &base)
                    .env("STARLINGS_TEST_ANNOUNCE_ON", announce)
                    .env("HF_HUB_CACHE", &cache)
                    .arg("--state-dir")
                    .arg(peer_state(1))
                    .args(["join", "--engine", BIN, "--host", host, "--yes"])
                    .stdin(std::process::Stdio::piped())
                    .stdout(out.try_clone().unwrap())
                    .stderr(out)
                    .spawn()
                    .unwrap())
            };
            let first = |old: Up, at: &'static str| {
                drop(old);
                host.set(at);
                spawn_up()
            };
            let states = (state.as_path(), &*peer_state(1));
            move_machines(
                &mut peers,
                up,
                states,
                &log_path,
                ask,
                logs,
                (second, first),
            );
            return;
        }
        if tamper == Tamper::Any {
            let states: Vec<PathBuf> = std::iter::once(state.clone())
                .chain((1..machines).map(peer_state))
                .collect();
            let logs: Vec<PathBuf> = std::iter::once(log_path.clone())
                .chain(peers.iter().map(|p| p.1.clone()))
                .collect();
            let fronts: Vec<u16> = std::iter::once(front).chain(fronts).collect();
            stand_in_turns(&states, &logs, &fronts, ask_at, || {
                let out = fs::File::create(&log_path).unwrap();
                Up(command()
                    .env("STARLINGS_TEST_FRONT_PORT", front.to_string())
                    .stdin(std::process::Stdio::piped())
                    .stdout(out.try_clone().unwrap())
                    .stderr(out)
                    .spawn()
                    .unwrap())
            });
            return;
        }
        if tamper == Tamper::Standby {
            let states = [state.clone(), peer_state(1), peer_state(2)];
            let logs = [log_path.clone(), peers[0].1.clone(), peers[1].1.clone()];
            stand_in(
                &states,
                &logs,
                [front, fronts[0], fronts[1]],
                ask_at,
                |machine, log| {
                    let out = fs::File::create(log).unwrap();
                    let mut again = if machine == 0 {
                        let mut again = command();
                        again.env("STARLINGS_TEST_FRONT_PORT", front.to_string());
                        again
                    } else {
                        let mut again = Command::new(BIN);
                        again
                            .env("STARLINGS_TEST_FRONT_PORT", fronts[0].to_string())
                            .env("PATH", &path)
                            .env("STARLINGS_TEST_PORT_BASE", &base)
                            .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
                            .env("STARLINGS_TEST_REPLAN_SECONDS", "8")
                            .env("HF_HUB_CACHE", &cache)
                            .arg("--state-dir")
                            .arg(peer_state(machine as u32))
                            .args(["join", "--model", joined[machine - 1], "--engine", BIN])
                            .args(["--yes"]);
                        again
                    };
                    Up(again
                        .stdin(std::process::Stdio::piped())
                        .stdout(out.try_clone().unwrap())
                        .stderr(out)
                        .spawn()
                        .unwrap())
                },
            );
            return;
        }
        if tamper == Tamper::Leaves {
            let again = |mut cmd: Command, state: &Path, log: &Path, words: &[&str]| {
                let out = fs::File::create(log).unwrap();
                Up(cmd
                    .env("PATH", &path)
                    .env("STARLINGS_TEST_PORT_BASE", &base)
                    .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
                    .arg("--state-dir")
                    .arg(state)
                    .args(words)
                    .args(["--engine", BIN, "--host", "127.0.0.1", "--yes"])
                    .stdin(std::process::Stdio::piped())
                    .stdout(out.try_clone().unwrap())
                    .stderr(out)
                    .spawn()
                    .unwrap())
            };
            let up_words = ["up", "--model", named, "--machines", "2", "--ctx", "128"];
            leave_and_join_again(
                (up, &log_path, &state),
                (peers.remove(0), &peer_state(1)),
                &root,
                |state, log| {
                    let mut cmd = Command::new(BIN);
                    cmd.env("HF_HUB_CACHE", &cache);
                    again(cmd, state, log, &up_words)
                },
                |state, log| {
                    let mut cmd = Command::new(BIN);
                    cmd.env("HF_HUB_CACHE", root.join("no-hub"));
                    again(cmd, state, log, &["join"])
                },
            );
            return;
        }
        if tamper == Tamper::LoneRestart {
            lone_restart(
                &mut peers,
                &peer_state(1),
                &coordinator,
                &own,
                &format!("127.0.0.1:{}", base.parse::<u16>().unwrap() + 9),
                |log: &Path| {
                    let peer_log = fs::File::create(log).unwrap();
                    Up(Command::new(BIN)
                        .env("PATH", &path)
                        .env("STARLINGS_TEST_PORT_BASE", &base)
                        .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
                        .env("HF_HUB_CACHE", &cache)
                        .arg("--state-dir")
                        .arg(peer_state(1))
                        .args(["join", "--model", joined[0], "--engine", BIN])
                        .args(["--host", "127.0.0.1", "--yes"])
                        .stdin(std::process::Stdio::piped())
                        .stdout(peer_log.try_clone().unwrap())
                        .stderr(peer_log)
                        .spawn()
                        .unwrap())
                },
            );
            return;
        }
        drop(peers);
        drop(up);
        let names: &[&str] = if machines == 1 {
            &["coordinator", "stage0", "stage1"]
        } else {
            &["coordinator", "stage0"]
        };
        for name in names {
            assert!(!state.join(name).join("admin.cap").exists());
            assert!(state.join(name).join("config.json").exists());
        }
        for k in 1..machines {
            assert!(!peer_state(k).join("stage/admin.cap").exists());
            assert!(peer_state(k).join("stage/config.json").exists());
        }
    }
    let original = fs::read(model.join("model.safetensors")).unwrap();
    let mut changed = original.clone();
    *changed.last_mut().unwrap() = 1;
    fs::write(model.join("model.safetensors"), changed).unwrap();
    let refused = command().output().unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("saved setup does not match"));
    fs::write(model.join("model.safetensors"), original).unwrap();
    let mut saved: serde_json::Value =
        serde_json::from_slice(&fs::read(state.join("up.json")).unwrap()).unwrap();
    saved["ranges"][0] = serde_json::json!([0, 99]);
    fs::write(state.join("up.json"), serde_json::to_vec(&saved).unwrap()).unwrap();
    let refused = command().output().unwrap();
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("saved split is outside"));
}

/// A disk whose synced writes a test counts, slows, or cuts the power at: a library that stands
/// before the C library's `fsync` and `fdatasync` in every process of an `up`. A private file saved
/// whole is synced through it (`fsync`), and then its directory by a system call of its own: that
/// one is counted, and waited for, with the file's.
#[cfg(all(feature = "test-backend", target_os = "linux"))]
struct TestDisk {
    root: PathBuf,
    path: std::ffi::OsString,
    /// Keeps the programs, out of a folder that runs none.
    programs: tempfile::TempDir,
    _state: tempfile::TempDir,
}
#[cfg(all(feature = "test-backend", target_os = "linux"))]
impl TestDisk {
    const LIBRARY: &str = r##"
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
static int synced(int fd, long call, int whole) {
    char link[64], name[4096];
    struct stat log;
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link, name, sizeof name - 1);
    name[n > 0 ? n : 0] = 0;
    /* (a file made without a name is "#INODE" here, one made with one is private-fs's own) */
    int writes = whole && (strstr(name, "/.private-fs-") || strstr(name, "/#")) ? 2 : 1;
    int to = open(getenv("TEST_DISK_LOG"), O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
    if (to < 0 || write(to, "++", writes) != writes || fstat(to, &log)) abort();
    close(to);
    const char *cut = getenv("TEST_DISK_CUT"), *us = getenv("TEST_DISK_US");
    if (cut && log.st_size >= atol(cut)) kill(getpid(), SIGKILL);
    if (us) usleep(atol(us) * writes);
    return syscall(call, fd);
}
int fsync(int fd) { return synced(fd, SYS_fsync, 1); }
int fdatasync(int fd) { return synced(fd, SYS_fdatasync, 0); }
"##;
    fn new() -> Self {
        let state = tempfile::tempdir_in("/dev/shm")
            .or_else(|_| tempfile::tempdir_in("/tmp"))
            .unwrap();
        let root = state.path().canonicalize().unwrap();
        let programs = tempfile::tempdir_in("/tmp").unwrap();
        let repo = root.join("hub/models--fixture--model");
        let revision = "a".repeat(40);
        let model = repo.join("snapshots").join(&revision);
        fs::create_dir_all(&model).unwrap();
        fs::create_dir(repo.join("refs")).unwrap();
        fs::write(repo.join("refs/main"), revision).unwrap();
        fs::write(
            model.join("config.json"),
            br#"{"num_hidden_layers":2,"num_key_value_heads":1,"head_dim":4,"num_experts":0}"#,
        )
        .unwrap();
        fs::write(model.join("tokenizer.json"), b"{}").unwrap();
        let header = br#"{"model.embed_tokens.weight":{"data_offsets":[0,1]},"model.layers.0.weight":{"data_offsets":[1,2]},"model.layers.1.weight":{"data_offsets":[2,3]},"lm_head.weight":{"data_offsets":[3,4]}}"#;
        let mut weights = (header.len() as u64).to_le_bytes().to_vec();
        weights.extend(header);
        weights.extend([0; 4]);
        fs::write(model.join("model.safetensors"), weights).unwrap();
        fs::write(programs.path().join("disk.c"), Self::LIBRARY).unwrap();
        // (written by a child shell: see `onboarding_with`)
        let made = Command::new("/bin/sh")
            .arg("-c")
            .arg(r#"cd "$1" && cc -shared -fPIC -o disk.so disk.c && printf '#!/bin/sh\nprintf "Fake GPU, 8.9, 16384, 16384, 580.0\\n"\n' > nvidia-smi && chmod 755 nvidia-smi"#)
            .arg("sh")
            .arg(programs.path())
            .status()
            .unwrap();
        assert!(made.success());
        let path = std::env::join_paths(
            std::iter::once(programs.path().to_path_buf())
                .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
        )
        .unwrap();
        Self {
            root,
            path,
            programs,
            _state: state,
        }
    }
    fn state(&self) -> PathBuf {
        self.root.join("up/state")
    }
    fn log(&self) -> String {
        log_text(self.root.join("up.log"))
    }
    /// The synced writes of the last `up` until now.
    fn writes(&self) -> u64 {
        fs::metadata(self.root.join("writes")).map_or(0, |m| m.len())
    }
    /// `up` of two machines, on this disk.
    fn up(&self, disk: &[(&str, &str)]) -> Child {
        let _ = fs::remove_file(self.root.join("writes"));
        let log = fs::File::create(self.root.join("up.log")).unwrap();
        Command::new(BIN)
            .env("PATH", &self.path)
            .env("LD_PRELOAD", self.programs.path().join("disk.so"))
            .env("TEST_DISK_LOG", self.root.join("writes"))
            .envs(disk.iter().copied())
            .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
            .env("STARLINGS_TEST_PORT_BASE", test_ports(UP_PORTS).to_string())
            .env("HF_HUB_CACHE", self.root.join("hub"))
            .arg("--state-dir")
            .arg(self.state())
            .args(["up", "--model", "fixture/model", "--machines", "2"])
            .args(["--host", "127.0.0.1", "--engine", BIN, "--ctx", "128"])
            .args(["--drafts", "0", "--yes"])
            .stdin(std::process::Stdio::piped())
            .stdout(log.try_clone().unwrap())
            .stderr(log)
            .spawn()
            .unwrap()
    }
    /// The synced writes until the join code is out.
    fn code(&self, up: &mut Child) -> u64 {
        let deadline = Instant::now() + Duration::from_secs(60);
        while !self.state().join("join-code-1.json").exists() {
            assert!(up.try_wait().unwrap().is_none(), "{}", self.log());
            assert!(Instant::now() < deadline, "no join code: {}", self.log());
            thread::sleep(Duration::from_millis(5));
        }
        self.writes()
    }
    fn stop(&self, mut up: Child) {
        kill_all_of(&self.state());
        let _ = up.kill();
        up.wait().unwrap();
    }
}

/// #1866: a new cluster's join code waits for few synced writes, and a disk that takes long for
/// each of them (the times are a seventh of a disk's of 0.7 s, on which a daemon does not say in
/// time that a permission or an invitation is saved) delays the code and does not lose it.
#[cfg(all(feature = "test-backend", target_os = "linux"))]
#[test]
fn pipeline_fake_engine_up_on_a_slow_disk_gives_its_join_code() {
    let disk = TestDisk::new();
    let mut up = disk.up(&[]);
    let writes = disk.code(&mut up);
    disk.stop(up);
    eprintln!("synced writes before the join code: {writes}");
    assert!((20..=36).contains(&writes), "{writes}");
    assert!(!disk.log().contains("disk is slow"), "{}", disk.log());

    fs::remove_dir_all(disk.state()).unwrap();
    let mut up = disk.up(&[
        ("TEST_DISK_US", "100000"),
        ("STARLINGS_TEST_CONTROL_WAIT_MS", "430"),
    ]);
    disk.code(&mut up);
    let coordinator = disk.state().join("coordinator");
    let daemon = log_text(coordinator.join("daemon.log"));
    assert!(daemon.contains("CONTROL_WAIT_EXPIRED"), "{daemon}");
    let invitation = coordinator.join("stage1.json");
    let words = ["cluster", "invite-status", invitation.to_str().unwrap()];
    let active = ok(&coordinator, &words);
    assert!(active.contains("active=true"), "{active}");
    let said = disk.log();
    disk.stop(up);
    assert_eq!(said.matches("disk is slow now").count(), 1, "{said}");
}

/// #1866: `up` ended at each of the writes that make the cluster, the next start in the same state
/// directory each time: none is refused, until the cluster is made; from then on what is there is
/// not touched, and the start says what to do.
#[cfg(all(feature = "test-backend", target_os = "linux"))]
#[test]
fn pipeline_fake_engine_up_cut_short_as_it_makes_the_cluster_begins_anew() {
    use std::os::unix::process::ExitStatusExt;
    let disk = TestDisk::new();
    let coordinator = disk.state().join("coordinator");
    let mut cuts = 0;
    while !coordinator.join("config.json").exists() {
        cuts += 1;
        assert!(cuts < 40);
        let began_anew = coordinator.exists();
        let ended = disk.up(&[("TEST_DISK_CUT", &cuts.to_string())]).wait();
        let said = disk.log();
        if !coordinator.join("config.json").exists() {
            assert_eq!(ended.unwrap().signal(), Some(9), "{said}");
        }
        assert_eq!(said.contains("they are made anew"), began_anew, "{said}");
    }
    eprintln!("cut short at {cuts} writes");
    assert!(cuts > 10, "{cuts}");
    let key = fs::read(coordinator.join("authority.json")).unwrap();
    let mut up = disk.up(&[]);
    assert!(!up.wait().unwrap().success());
    let said = disk.log();
    assert!(said.contains("unfinished setup: remove it"), "{said}");
    assert_eq!(fs::read(coordinator.join("authority.json")).unwrap(), key);
    // the last cut before the cluster was made, and a whole start after it
    fs::remove_dir_all(disk.state()).unwrap();
    let cut = (cuts - 1).to_string();
    let ended = disk.up(&[("TEST_DISK_CUT", &cut)]).wait().unwrap();
    assert_eq!(ended.signal(), Some(9), "{}", disk.log());
    let mut up = disk.up(&[]);
    disk.code(&mut up);
    disk.stop(up);
}

/// #200: `up` refuses before it starts anything, in words: a GPU report past what a GPU has (a
/// machine's numbers are bounded before the planner), a plan the engine's planner refuses (its
/// own words), and a model one GPU holds whole.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn up_refuses_absurd_gpus_and_plans_the_cluster_does_not_run() {
    let temp = tempfile::tempdir_in("/tmp").unwrap();
    let root = temp.path().canonicalize().unwrap();
    let model = root.join("model");
    fs::create_dir(&model).unwrap();
    fs::write(model.join("config.json"), br#"{"num_hidden_layers":4}"#).unwrap();
    fs::write(model.join("tokenizer.json"), b"{}").unwrap();
    let header =
        br#"{"model.embed_tokens.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header);
    weights.push(0);
    fs::write(model.join("model.safetensors"), weights).unwrap();
    for (k, (gpus, words)) in [
        (
            "Fake GPU, 8.9, 16384, 99999999, 580.0",
            "outside what a GPU has",
        ),
        (
            "Fake GPU, 8.9, 18446744073709551615, 1024, 580.0",
            "unreadable",
        ),
        (
            "Fake\u{1b}[2J, 8.9, 16384, 16384, 580.0",
            "outside what a GPU has",
        ),
        (
            "Fake GPU, 8.9, 16384, 1024, 580.0",
            "the engine's planner refuses it: it does not fit these GPUs",
        ),
        (
            "Fake GPU, 8.9, 1048576, 1048000, 580.0\nFake GPU, 8.9, 1048576, 1048000, 580.0",
            "fits one of these GPUs whole",
        ),
        // #200: a level a stage does not load; this machine's files a pack of another level
        (
            "Fake GPU, 8.9, 16384, 8000, 580.0|:hummingbird",
            "hummingbird is not served across machines",
        ),
        (
            "Fake GPU, 8.9, 16384, 8000, 580.0|:kestrel|linnet",
            "the plan is kestrel (six-bit codes), and this machine's engine would load its files \
             (a glyd-v7 pack at linnet) at linnet",
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut parts = gpus.split('|');
        let gpus = parts.next().unwrap();
        let (tag, pack) = (parts.next().unwrap_or(""), parts.next());
        let dir = root.join(format!("gpu{k}"));
        fs::create_dir(&dir).unwrap();
        fs::write(dir.join("lines"), format!("{gpus}\n")).unwrap();
        let wrote = Command::new("/bin/sh")
            .arg("-c")
            .arg(r#"printf '#!/bin/sh\ncat "%s"\n' "$2" > "$1" && chmod 755 "$1""#)
            .arg("sh")
            .arg(dir.join("nvidia-smi"))
            .arg(dir.join("lines"))
            .status()
            .unwrap();
        assert!(wrote.success());
        let path = std::env::join_paths(
            std::iter::once(dir.clone())
                .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
        )
        .unwrap();
        // (a saved pack of `pack`'s level: the model's files and its glyd.json)
        let model = match pack {
            Some(level) => {
                let packed = root.join(format!("pack{k}"));
                fs::create_dir(&packed).unwrap();
                for f in ["config.json", "tokenizer.json", "model.safetensors"] {
                    fs::copy(model.join(f), packed.join(f)).unwrap();
                }
                fs::write(
                    packed.join("glyd.json"),
                    format!(r#"{{"format": "glyd-v7", "level": "{level}"}}"#),
                )
                .unwrap();
                packed
            }
            None => model.clone(),
        };
        let mut tagged = model.into_os_string();
        tagged.push(tag);
        let out = Command::new(BIN)
            .env("PATH", path)
            .arg("--state-dir")
            .arg(root.join(format!("s{k}/state")))
            .args(["up", "--model"])
            .arg(&tagged)
            .args(["--engine", BIN, "--ctx", "128", "--drafts", "0", "--yes"])
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{k}: {said}");
        assert!(said.contains(words), "{k}: {said}");
        assert!(!said.contains('\u{1b}'), "{k}: {said}");
        // (nothing was started: no coordinator)
        assert!(
            !root.join(format!("s{k}/state/coordinator")).exists(),
            "{k}"
        );
    }
}

/// `up` of several machines for a model that one of its GPUs holds ends before it asks for a
/// download (a name on the Hub) or starts a cluster (files that are here).
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn up_makes_no_cluster_of_machines_for_a_model_one_gpu_holds() {
    let temp = tempfile::tempdir_in("/tmp").unwrap();
    let root = temp.path().canonicalize().unwrap();
    let hub = root.join("hub");
    let snapshot = hub
        .join("models--here--model/snapshots")
        .join("a".repeat(40));
    fs::create_dir_all(&snapshot).unwrap();
    let refs = hub.join("models--here--model/refs");
    fs::create_dir(&refs).unwrap();
    fs::write(refs.join("main"), "a".repeat(40)).unwrap();
    fs::write(snapshot.join("config.json"), br#"{"num_hidden_layers":4}"#).unwrap();
    fs::write(snapshot.join("tokenizer.json"), b"{}").unwrap();
    let header =
        br#"{"model.embed_tokens.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header);
    weights.push(0);
    fs::write(snapshot.join("model.safetensors"), weights).unwrap();
    let wrote = Command::new("/bin/sh")
        .arg("-c")
        .arg(r#"printf '#!/bin/sh\necho "Fake GPU, 8.9, 1048576, 1048000, 580.0"\n' > "$1" && chmod 755 "$1""#)
        .arg("sh")
        .arg(root.join("nvidia-smi"))
        .status()
        .unwrap();
    assert!(wrote.success());
    let path = std::env::join_paths(
        std::iter::once(root.clone())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    for model in ["away/model", "here/model"] {
        let state = root.join(model).join("state");
        let out = Command::new(BIN)
            .env("PATH", &path)
            .env("HF_HUB_CACHE", &hub)
            .env("STARLINGS_TEST_PORT_BASE", test_ports(UP_PORTS).to_string())
            .arg("--state-dir")
            .arg(&state)
            .args([
                "up",
                "--model",
                model,
                "--machines",
                "2",
                "--host",
                "127.0.0.1",
            ])
            .args(["--engine", BIN, "--ctx", "128", "--drafts", "0"])
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        let said = [out.stdout, out.stderr].map(|o| String::from_utf8(o).unwrap());
        let said = said.concat();
        assert!(!out.status.success(), "{said}");
        assert!(
            said.contains("fits one of these GPUs whole (Fake GPU)"),
            "{said}"
        );
        assert!(!said.contains("[y/N]"), "{said}");
        assert!(!state.join("coordinator").exists(), "{said}");
    }
}

/// A stage whose engine refuses to load (on real machines: an allocation the GPU did not have) is
/// named with the engine's own words, escaped, in `up`'s refusal and in the stage's log, where
/// before `up` said only "did not load; see its daemon.log" and the log said nothing. One that ends
/// without a reply is named with the last lines it wrote.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn up_says_in_the_engines_words_why_a_stage_did_not_load() {
    let temp = tempfile::tempdir_in("/tmp").unwrap();
    let root = temp.path().canonicalize().unwrap();
    let model = root.join("model");
    fs::create_dir(&model).unwrap();
    fs::write(model.join("config.json"), br#"{"num_hidden_layers":4}"#).unwrap();
    fs::write(model.join("tokenizer.json"), b"{}").unwrap();
    let header =
        br#"{"model.embed_tokens.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header);
    weights.push(0);
    fs::write(model.join("model.safetensors"), weights).unwrap();
    let words = "cuMemAlloc of 5376 MiB (2528 MiB of the GPU's 22614 MiB free): out of memory (2)";
    fs::write(root.join("lines"), "Fake GPU, 8.9, 16384, 8000, 580.0\n").unwrap();
    let wrote = Command::new("/bin/sh")
        .arg("-c")
        .arg(r#"printf '#!/bin/sh\ncat "%s"\n' "$2" > "$1" && chmod 755 "$1""#)
        .arg("sh")
        .arg(root.join("nvidia-smi"))
        .arg(root.join("lines"))
        .status()
        .unwrap();
    assert!(wrote.success());
    let path = std::env::join_paths(
        std::iter::once(root.clone())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    // `up` with the engine that a file of the model makes fail in `words`: its state and what it said.
    let up = |file: &str, words: &str| {
        fs::write(model.join(file), format!("{words}\u{1b}[2J")).unwrap();
        let state = root.join(file).join("state");
        let out = Command::new(BIN)
            .env("PATH", &path)
            .env("STARLINGS_TEST_PORT_BASE", test_ports(UP_PORTS).to_string())
            .arg("--state-dir")
            .arg(&state)
            .args(["up", "--model"])
            .arg(&model)
            .args(["--engine", BIN, "--ctx", "128", "--drafts", "0", "--yes"])
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        fs::remove_file(model.join(file)).unwrap();
        (state, out)
    };
    // An engine that is gone has no reply to refuse in: what it wrote last is said, before
    // anything is started where it goes already as it is asked for its description.
    let gone = "glyd: no CUDA driver (libcuda.so.1: cannot open shared object file)";
    let (state, out) = up("fixture-dies-describe", gone);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{said}");
    let want = format!("the engine does not describe the model: {gone}\\u{{1b}}[2J");
    assert!(said.contains(&want), "{said}");
    assert!(!state.join("coordinator").exists());
    let (_, out) = up("fixture-dies-prepare", gone);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{said}");
    let want = format!("did not load (the engine ended: {gone}\\u{{1b}}[2J)");
    assert!(said.contains(&want), "{said}");

    let (state, out) = up("fixture-prepare-error", words);
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "{said}");
    assert!(said.contains("did not load (step=prepare error="), "{said}");
    assert!(said.contains(words), "{said}");
    assert!(
        !said.contains('\u{1b}') && said.contains("\\u{1b}"),
        "{said}"
    );
    let log =
        log_text(state.join("stage0/daemon.log")) + &log_text(state.join("stage1/daemon.log"));
    assert!(log.contains("STAGE_ENGINE_REFUSED step=prepare"), "{log}");
    assert!(log.contains("STAGE_LAUNCH: Transport"), "{log}");
}

/// The release's program has no GPU kernels inside: the installer, or the first model, fetches the
/// ones this computer's GPU takes into the user's cache. A stage starts without the user's
/// environment, so it looked for them in the folder its daemon ran in, fetched them there again
/// unseen, and did not load without a network. Now it is told where they are, and `up` fetches
/// the ones that are not here yet, with the user's network settings and on the screen; no stage is
/// given a token, a proxy or anything else of the user's (the names it has are all here).
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn a_stage_finds_the_kernels_a_default_installation_fetched() {
    // (no wait below is for the disk: the state is in memory where this machine has it, and the
    // program that stands for nvidia-smi is not, since a container's /dev/shm runs none)
    let temp = tempfile::tempdir_in("/dev/shm")
        .or_else(|_| tempfile::tempdir_in("/tmp"))
        .unwrap();
    let programs = tempfile::tempdir_in("/tmp").unwrap();
    let root = temp.path().canonicalize().unwrap();
    let model = root.join("model");
    fs::create_dir(&model).unwrap();
    fs::write(model.join("config.json"), br#"{"num_hidden_layers":4}"#).unwrap();
    fs::write(model.join("tokenizer.json"), b"{}").unwrap();
    let header =
        br#"{"model.embed_tokens.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
    let mut weights = (header.len() as u64).to_le_bytes().to_vec();
    weights.extend(header);
    weights.push(0);
    fs::write(model.join("model.safetensors"), weights).unwrap();
    fs::write(model.join("fixture-kernels"), "fixture-ada.fatbin").unwrap();
    fs::write(root.join("lines"), "Fake GPU, 8.9, 16384, 8000, 580.0\n").unwrap();
    let wrote = Command::new("/bin/sh")
        .arg("-c")
        .arg(r#"printf '#!/bin/sh\ncat "%s"\n' "$2" > "$1" && chmod 755 "$1""#)
        .arg("sh")
        .arg(programs.path().join("nvidia-smi"))
        .arg(root.join("lines"))
        .status()
        .unwrap();
    assert!(wrote.success());
    let path = std::env::join_paths(
        std::iter::once(programs.path().to_path_buf())
            .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
    )
    .unwrap();
    // `up` in an empty folder, by a user with a home of its own, until it is ready or ends: what
    // it said. The folder is empty afterwards too.
    let up = |home: &Path, more: &[(&str, &str)]| {
        let (folder, log) = (home.join("folder"), home.join("up.log"));
        fs::create_dir_all(&folder).unwrap();
        let out = fs::File::create(&log).unwrap();
        let mut command = Command::new(BIN);
        for name in [
            "GLYD_CACHE",
            "XDG_CACHE_HOME",
            "GLYD_BACKENDS",
            "HF_HUB_OFFLINE",
        ] {
            command.env_remove(name);
        }
        let mut up = command
            .current_dir(&folder)
            .env("PATH", &path)
            .env("HOME", home)
            .env("HF_TOKEN", "hf_a_secret")
            .env("HTTPS_PROXY", "http://127.0.0.1:9")
            .envs(more.iter().copied())
            .env("STARLINGS_TEST_PORT_BASE", test_ports(40).to_string())
            .arg("--state-dir")
            .arg(home.join("s/state"))
            .args(["up", "--model"])
            .arg(&model)
            .args(["--engine", BIN, "--ctx", "128", "--drafts", "0", "--yes"])
            .stdin(std::process::Stdio::null())
            .stdout(out.try_clone().unwrap())
            .stderr(out)
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(90);
        while !log_text(&log).contains("READY: open ")
            && up.try_wait().unwrap().is_none()
            && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(100));
        }
        let _ = Command::new("kill")
            .args(["-INT", &up.id().to_string()])
            .output();
        let end = Instant::now() + Duration::from_secs(30);
        while up.try_wait().unwrap().is_none() && Instant::now() < end {
            thread::sleep(Duration::from_millis(100));
        }
        let _ = up.kill();
        let _ = up.wait();
        let left: Vec<_> = fs::read_dir(&folder)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        let said = log_text(&log);
        assert!(left.is_empty(), "{left:?}: {said}");
        said
    };
    let names = |file: PathBuf| -> Vec<String> {
        let text = fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
        let mut names: Vec<String> = text.lines().map(str::to_owned).collect();
        // (macOS adds one of its own to some processes)
        names.retain(|n| !n.starts_with("__CF"));
        names.sort();
        names
    };
    let kernels = |home: &Path| home.join(".cache/glyd/backends");

    // The kernels are here, and nothing may be downloaded.
    let home = root.join("installed");
    fs::create_dir_all(kernels(&home)).unwrap();
    fs::write(kernels(&home).join("fixture-ada.fatbin"), b"").unwrap();
    let said = up(&home, &[("HF_HUB_OFFLINE", "1")]);
    assert!(said.contains("READY: open "), "{said}");
    assert_eq!(
        names(kernels(&home).join("fixture-ada.given")),
        [
            "CUDA_DEVICE_ORDER",
            "CUDA_VISIBLE_DEVICES",
            "GLYD_CACHE",
            "GLYD_OFFLINE"
        ]
    );
    // (a Mac's kernels are in the program)
    if cfg!(target_os = "macos") {
        return;
    }
    // They are not: `up` fetches them, with the user's proxy and without the token.
    let needs = ("COMPUTE_FIXTURE_KERNELS", "fixture-ada.fatbin");
    let home = root.join("fetches");
    let said = up(&home, &[needs]);
    assert!(said.contains("READY: open "), "{said}");
    assert!(
        said.contains("Fetching this GPU's kernels: fixture-ada.fatbin"),
        "{said}"
    );
    let fetched_with = names(kernels(&home).join("fixture-ada.fatbin"));
    assert!(
        fetched_with.iter().any(|n| n == "HTTPS_PROXY"),
        "{fetched_with:?}"
    );
    assert!(
        !fetched_with.iter().any(|n| n == "HF_TOKEN"),
        "{fetched_with:?}"
    );
    // They are not, and may not be downloaded: both the reason and the stage's words are said.
    let said = up(&root.join("offline"), &[needs, ("HF_HUB_OFFLINE", "1")]);
    assert!(!said.contains("READY: open "), "{said}");
    assert!(
        said.contains("could not be fetched: nothing is downloaded offline"),
        "{said}"
    );
    assert!(
        said.contains("did not load (step=prepare error=\"the kernels "),
        "{said}"
    );
}

/// #200: `up --machines 3` and two `join`s with the real engine, as three processes on loopback
/// (one GPU stands for three machines: each process's nvidia-smi gives the sizes at which the
/// engine's planner cuts the model in three, found here with `fit --machine`). The plan's stages
/// are the cuts `fit --machine` gives for the machines the coordinator described, and the answer's
/// tokens are the whole model's in one process. Runs where STARLINGS_UP_ENGINE and
/// STARLINGS_UP_MODEL are set (CI's GPU job), and prints its record: `"tokens_equal":true`.
/// STARLINGS_UP_MACHINES: 2 or 3 (3); STARLINGS_UP_LEVEL: the level `--model DIR:LEVEL` names
/// (penguin), or `auto`: none named, the planner's choice, which every machine prints and loads.
/// STARLINGS_UP_SESSIONS=N (1): `--sessions N`, and N requests at once besides, each answer the
/// whole model's tokens.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn real_up_three_machines_plan_as_fit_and_answer_as_the_whole_model() {
    use std::io::Write;
    let (Ok(engine), Ok(model)) = (
        std::env::var("STARLINGS_UP_ENGINE"),
        std::env::var("STARLINGS_UP_MODEL"),
    ) else {
        return;
    };
    let engine = PathBuf::from(engine).canonicalize().unwrap();
    let model = PathBuf::from(model).canonicalize().unwrap();
    let new: u32 = std::env::var("STARLINGS_UP_NEW").map_or(16, |v| v.parse().unwrap());
    let machines: usize = std::env::var("STARLINGS_UP_MACHINES").map_or(3, |v| v.parse().unwrap());
    assert!((2..=3).contains(&machines));
    let level = std::env::var("STARLINGS_UP_LEVEL").unwrap_or_else(|_| "penguin".into());
    let sessions: u32 = std::env::var("STARLINGS_UP_SESSIONS").map_or(1, |v| v.parse().unwrap());
    let users = sessions.to_string();
    // (the model as `up`, `join` and `fit` are given it: tagged with the level, or not at all)
    let tagged = if level == "auto" {
        model.display().to_string()
    } else {
        format!("{}:{level}", model.display())
    };
    let text = "Explain in three sentences why the sky is blue.";
    let context = 1024;
    let temp = tempfile::tempdir_in("/tmp").unwrap();
    let root = temp.path().canonicalize().unwrap();
    // (this computer's free memory, as `up` describes each machine's)
    let ram_gib = fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|m| {
            m.lines()
                .find_map(|l| l.strip_prefix("MemAvailable:"))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<f64>().ok())
        })
        .map_or(16.0, |kib| kib / f64::from(1u32 << 20));
    // The engine's plan of `frees` (MiB) GPUs of 24 GiB: its answer, where it gives a plan.
    let machine_file = root.join("search.json");
    let fit = |machine: &Path| -> Option<serde_json::Value> {
        let out = Command::new(&engine)
            .arg("fit")
            .arg(&tagged)
            .arg("--machine")
            .arg(machine)
            .args([
                "--json",
                "--context",
                &context.to_string(),
                "--users",
                &users,
            ])
            .env("GLYD_NO_PROBE", "1")
            .stderr(std::process::Stdio::null())
            .output()
            .unwrap();
        let j: serde_json::Value = serde_json::from_slice(&out.stdout).ok()?;
        out.status.success().then_some(j)
    };
    let plan_of = |frees: &[u64]| {
        let gpus: Vec<_> = frees
            .iter()
            .map(|f| {
                serde_json::json!({"name": "NVIDIA L4", "vendor": "nvidia", "cc": [8, 9],
                "total_gib": 24.0, "free_gib": *f as f64 / 1024.0, "cublas": true})
            })
            .collect();
        fs::write(
            &machine_file,
            serde_json::to_vec(&serde_json::json!({"name": "search", "peer": false,
                "ram_free_gib": ram_gib, "gpus": gpus}))
            .unwrap(),
        )
        .unwrap();
        fit(&machine_file)
    };
    // The least free memory one GPU holds the model whole in, then three sizes below it at which
    // the plan has three stages of layers each.
    let (mut lo, mut hi) = (256u64, 65536u64);
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if plan_of(&[mid]).is_some() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let whole = hi;
    let staged = |j: &serde_json::Value| {
        let cuts: Vec<u64> = j["spread"]["cuts"]
            .as_array()
            .map(|c| c.iter().filter_map(|c| c.as_u64()).collect())
            .unwrap_or_default();
        j["spread"]["devices"] == serde_json::json!((0..machines).collect::<Vec<_>>())
            && cuts.len() == machines - 1
            && cuts[0] > 0
            && cuts.windows(2).all(|w| w[0] < w[1])
    };
    // (the first GPU somewhat larger than the middle ones, the last nearly whole; else all alike,
    // where a level's stages need about the same room each)
    let frees = (0..=256)
        .step_by(16)
        .flat_map(|d| (1..60).map(move |i| (d, i)))
        .map(|(d, i)| {
            let a = whole.saturating_sub(4 * i - 3);
            let mut f = vec![a + d];
            f.extend(vec![a; machines - 2]);
            f.push(whole - 1);
            f
        })
        .chain((1..256).map(|i| vec![whole.saturating_sub(2 * i); machines]))
        .find(|f| plan_of(f).is_some_and(|j| staged(&j)))
        .expect("no sizes at which the engine plans a stage a machine of this model");

    // Each process's GPU, as its nvidia-smi says.
    let paths: Vec<std::ffi::OsString> = frees
        .iter()
        .enumerate()
        .map(|(k, free)| {
            let dir = root.join(format!("gpu{k}"));
            fs::create_dir(&dir).unwrap();
            let smi = dir.join("nvidia-smi");
            let wrote = Command::new("/bin/sh")
                .arg("-c")
                .arg(format!(
                    r#"printf '#!/bin/sh\nprintf "NVIDIA L4, 8.9, 24576, {free}, 580.0\\n"\n' > "$1" && chmod 755 "$1""#
                ))
                .arg("sh")
                .arg(&smi)
                .status()
                .unwrap();
            assert!(wrote.success());
            std::env::join_paths(
                std::iter::once(dir)
                    .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
            )
            .unwrap()
        })
        .collect();
    static PORTS: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _ports = PORTS.lock().unwrap();
    let base = test_ports(UP_PORTS).to_string();
    let state = root.join("up/state");
    let lib: Vec<String> = std::env::var("GLYD_GPU_LIB")
        .map(|l| vec!["--gpu-lib".to_owned(), l])
        .unwrap_or_default();
    let command = |k: usize, words: &[&str], dir: &Path| {
        let mut cmd = Command::new(BIN);
        cmd.env("PATH", &paths[k])
            .env("STARLINGS_TEST_PORT_BASE", &base)
            .env("STARLINGS_TEST_ANNOUNCE_ON", "none")
            .arg("--state-dir")
            .arg(dir)
            .args(words)
            .arg("--model")
            .arg(&tagged)
            .arg("--engine")
            .arg(&engine)
            .args(&lib)
            .args(["--host", "127.0.0.1", "--yes"])
            .stdin(std::process::Stdio::piped());
        cmd
    };
    struct Run(Child);
    impl Drop for Run {
        fn drop(&mut self) {
            let _ = Command::new("kill")
                .args(["-INT", &self.0.id().to_string()])
                .output();
            let deadline = Instant::now() + Duration::from_secs(30);
            while self.0.try_wait().ok().flatten().is_none() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(100));
            }
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let spawn = |mut cmd: Command, log: &Path| {
        let file = fs::File::create(log).unwrap();
        Run(cmd
            .stdout(file.try_clone().unwrap())
            .stderr(file)
            .spawn()
            .unwrap())
    };
    let up_log = root.join("up.log");
    let mut up = spawn(
        command(
            0,
            &[
                "up",
                "--machines",
                &machines.to_string(),
                "--ctx",
                &context.to_string(),
                "--sessions",
                &users,
            ],
            &state,
        ),
        &up_log,
    );
    let wait_for =
        |log: &Path, run: &mut Run, what: &str, seconds: u64, done: &dyn Fn(&str) -> bool| {
            let deadline = Instant::now() + Duration::from_secs(seconds);
            loop {
                let text = log_text(log);
                if done(&text) {
                    return text;
                }
                assert!(run.0.try_wait().unwrap().is_none(), "{what}: {text}");
                assert!(Instant::now() < deadline, "{what}: {text}");
                thread::sleep(Duration::from_millis(200));
            }
        };
    let mut joins = Vec::new();
    for k in 1..machines {
        let code_file = state.join(format!("join-code-{k}.json"));
        wait_for(&up_log, &mut up, "join code", 120, &|_| code_file.exists());
        let code: String = serde_json::from_slice(&fs::read(&code_file).unwrap()).unwrap();
        let log = root.join(format!("join{k}.log"));
        let mut join = spawn(
            command(k, &["join"], &root.join(format!("m{k}/state"))),
            &log,
        );
        writeln!(join.0.stdin.as_mut().unwrap(), "{code}").unwrap();
        joins.push((join, log));
    }
    for (join, log) in &mut joins {
        let text = wait_for(log, join, "approval code", 120, &|t| {
            t.contains("It then asks for this check")
        });
        let check = text
            .lines()
            .find_map(|l| l.strip_prefix("It then asks for this check; type it there: "))
            .unwrap();
        let code = text
            .split("Paste this on the first machine:")
            .nth(1)
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap();
        writeln!(up.0.stdin.as_mut().unwrap(), "{code}\n{check}").unwrap();
    }
    wait_for(&up_log, &mut up, "ready", 900, &|t| {
        t.contains("READY: open ")
    });

    // The plan's stages are the cuts `fit --machine` gives for the machines `up` described.
    let saved: serde_json::Value =
        serde_json::from_slice(&fs::read(state.join("up.json")).unwrap()).unwrap();
    let ranges: Vec<[u32; 2]> = serde_json::from_value(saved["ranges"].clone()).unwrap();
    let fitted = fit(&state.join("plan/machine.json")).expect("fit of up's machines");
    let cuts: Vec<u32> = ranges[1..].iter().map(|r| r[0]).collect();
    assert_eq!(serde_json::json!(cuts), fitted["spread"]["cuts"], "{saved}");
    // (the level the planner gave is the one every machine saved, printed and loads)
    assert_eq!(saved["form"]["level"], fitted["level"], "{saved}");
    if level != "auto" {
        assert_eq!(saved["form"]["level"], level.as_str(), "{saved}");
    }
    let words = format!("level {}", fitted["level"].as_str().unwrap());
    assert!(log_text(&up_log).contains(&words));
    for (_, log) in &joins {
        assert!(log_text(log).contains(&words), "{log:?}");
    }
    let layers = ranges.last().unwrap()[1];

    // One answer through the three processes, then `sessions` at once.
    let coordinator = state.join("coordinator");
    let token = starlings_security::ClientToken::load(
        &starlings_security::PrivateDir::open(&coordinator).unwrap(),
        "token.json",
    )
    .unwrap();
    // (each prompt under a salt of its own: every one is read from its first token, as the whole
    // model reads it below)
    let ask = |text: &str, salt: &str| -> String {
        let body = serde_json::to_vec(&serde_json::json!({"model": saved["manifest"],
            "messages": [{"role": "user", "content": text}], "max_tokens": new,
            "temperature": 0.0, "top_p": 1.0, "seed": 7, "stream": true, "cache_salt": salt}))
        .unwrap();
        let chat = format!("127.0.0.1:{}", base.parse::<u16>().unwrap() + 9);
        let mut socket = TcpStream::connect(&chat).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(socket, "POST /v1/chat/completions HTTP/1.1\r\nHost: {chat}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n", token.bearer(), body.len()).unwrap();
        socket.write_all(&body).unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        assert!(
            reply.trim_end().ends_with("data: [DONE]"),
            "{reply}\n{}",
            log_text(coordinator.join("daemon.log"))
        );
        reply
    };
    let reply = ask(text, "first");
    let texts = texts_of(text, if sessions > 1 { sessions } else { 0 });
    let started = Instant::now();
    all_at_once(&texts, |text| ask(text, &format!("at once {}", text.len())));
    let at_once_ms = started.elapsed().as_secs_f64() * 1e3;
    // (each report is logged after its answer has gone out)
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut reports = log_records(coordinator.join("daemon.log"), "PIPELINE_REPORT ");
    while reports.len() < 1 + texts.len() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(50));
        reports = log_records(coordinator.join("daemon.log"), "PIPELINE_REPORT ");
    }
    assert_eq!(reports.len(), 1 + texts.len(), "{reports:?}");
    let anew = reports.iter().all(|r| r["kept_tokens"] == 0);
    assert!(anew, "{reports:?}");
    let head = reports[0]["stages"][0].clone();
    let rows = (sessions > 1).then(|| rows_a_pass(&reports[1..]));
    let stage: starlings_cli::routes::StageRoute =
        serde_json::from_slice(&fs::read(state.join("stage0/launch.json")).unwrap()).unwrap();
    let pipeline: serde_json::Value =
        serde_json::from_slice(&fs::read(coordinator.join("launch.json")).unwrap()).unwrap();
    let stop_tokens: Vec<u32> = serde_json::from_value(pipeline["stop_tokens"].clone()).unwrap();
    // Free the GPU before the whole-model reference.
    drop(joins);
    drop(up);
    let (prompt, reference, _) =
        whole_model_reference(&stage, layers, text, new, (0.0, 1.0, 7), &stop_tokens);
    let digest = |ids: &[u32]| {
        starlings_protocol::byte_digest(
            &ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>(),
        )
    };
    let equal = head["prompt_sha256"] == serde_json::json!(digest(&prompt))
        && head["tokens_sha256"] == serde_json::json!(digest(&reference))
        && head["tokens"].as_u64() == Some(reference.len() as u64);
    let mut whole_equal = 0;
    for text in &texts {
        let (prompt, reference, _) =
            whole_model_reference(&stage, layers, text, new, (0.0, 1.0, 7), &stop_tokens);
        let runs = tokens_of(&reports[1..], &digest(&prompt).to_string());
        assert_eq!(runs.len(), 1, "{text}");
        whole_equal += usize::from(runs[0] == digest(&reference).to_string());
    }
    let equal = equal && whole_equal == texts.len();
    let record = serde_json::json!({
        "test": "real_up_three_machines_plan_as_fit_and_answer_as_the_whole_model",
        "model": model, "frees_mib": frees, "whole_mib": whole, "ranges": ranges,
        "level_named": level, "form": saved["form"], "stage_layout": stage.layout,
        "fit_cuts": fitted["spread"]["cuts"], "answer": sse_text(&reply),
        "pipeline_tokens": head["tokens"], "whole_tokens": reference.len(),
        "sessions": sessions, "at_once_ms": at_once_ms, "rows_a_pass": rows,
        "at_once_equal_to_whole": whole_equal, "tokens_equal": equal,
    });
    println!("{record}");
    assert!(
        equal,
        "the cluster's tokens differ from the whole model's: {record}"
    );
}

/// Starts a killed or stopped daemon again from its approved launch record.
#[cfg(all(feature = "test-backend", unix))]
fn relaunch(daemon: &mut Daemon, flag: &str, extra: &[&str]) {
    let state = daemon.state.clone();
    let _ = daemon.child.wait();
    let record: serde_json::Value =
        serde_json::from_slice(&fs::read(state.join("launch.json")).unwrap()).unwrap();
    let mut process = Command::new(BIN);
    process
        .args(["daemon", flag])
        .arg(state.join("launch.json"))
        .args([
            "--approve",
            starlings_protocol::content_hash(&record).unwrap().as_str(),
        ])
        .args(extra);
    *daemon = Daemon::launch_with_arguments(&state, process);
}
/// Until stage `i` is ready and the coordinator holds its ready sample.
#[cfg(all(feature = "test-backend", unix))]
fn wait_stage_ready(cluster: &PipelineCluster, i: usize) {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let view = cluster
            .authority
            .admin(&["cluster", "resources", &cluster.nodes[i]]);
        let ready = view
            .strip_prefix("RESOURCES: ")
            .and_then(|v| serde_json::from_str::<serde_json::Value>(v.trim()).ok())
            .is_some_and(|v| v["sample"]["capabilities"]["state"] == "ready");
        if ready && stage_state(&cluster.workers[i])["state"] == "ready" {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "stage {i} not ready after a restart"
        );
        thread::sleep(Duration::from_millis(500));
    }
}

/// GLY-366: the first stage's daemon, then the coordinator, killed with two requests decoding
/// through a 50 ms relay. Each time both requests end within their lease, and the daemon started
/// again from its approved launch serves.
#[cfg(all(feature = "test-backend", unix))]
#[test]
fn pipeline_fake_engine_a_killed_first_stage_or_coordinator_recovers_after_restart() {
    let temp = crate::private_tempdir().unwrap();
    let model = temp.path().canonicalize().unwrap();
    let engine = PathBuf::from(BIN).canonicalize().unwrap();
    let (stages, manifest, layers) = pipeline_stages_with(
        &engine,
        &model,
        &Default::default(),
        &[[0, 1], [1, 2]],
        (128, 4, 32, 40),
        2,
    );
    let lifetime_ms = 5000;
    let mut cluster = pipeline_cluster(
        &stages,
        &manifest,
        layers,
        lifetime_ms,
        vec![],
        Some(Duration::from_millis(25)),
        0,
    );
    let kill = |pid: u32| {
        assert!(
            Command::new("kill")
                .args(["-9", &pid.to_string()])
                .status()
                .unwrap()
                .success()
        );
    };
    // Two requests in flight when `pid` dies; each client gets an error or a closed connection
    // within its lease (a dead coordinator cannot answer at all).
    let both_end = |cluster: &PipelineCluster, pid: u32| {
        let ended: Vec<_> = thread::scope(|threads| {
            let runs: Vec<_> = ["hello one", "hello two"]
                .into_iter()
                .map(|prompt| {
                    let run = threads.spawn(move || {
                        let started = Instant::now();
                        let reply = std::panic::catch_unwind(|| {
                            cluster.chat(prompt, 40, (0.0, 1.0, 1), true).0
                        })
                        .unwrap_or_default();
                        (reply, started.elapsed())
                    });
                    thread::sleep(Duration::from_millis(300));
                    run
                })
                .collect();
            thread::sleep(Duration::from_millis(500));
            kill(pid);
            runs.into_iter().map(|r| r.join().unwrap()).collect()
        });
        for (reply, elapsed) in ended {
            assert!(
                !reply.trim_end().ends_with("data: [DONE]"),
                "a request through a dead daemon finished: {reply}"
            );
            assert!(
                elapsed < Duration::from_millis(u64::from(lifetime_ms) + 3000),
                "ended after {elapsed:?}"
            );
        }
    };
    let serves = |cluster: &PipelineCluster| {
        let (reply, _) = cluster.chat("hello again", 8, (0.0, 1.0, 1), true);
        assert!(
            reply.trim_end().ends_with("data: [DONE]"),
            "{reply}\n{}",
            cluster.logs()
        );
        assert_eq!(sse_text(&reply), "ffffffff");
    };

    both_end(&cluster, cluster.workers[0].child.id());
    relaunch(&mut cluster.workers[0], "--stage", &[]);
    wait_stage_ready(&cluster, 0);
    thread::sleep(Duration::from_secs(4));
    serves(&cluster);

    both_end(&cluster, cluster.authority.child.id());
    let client = cluster.nodes[2].clone();
    relaunch(
        &mut cluster.authority,
        "--pipeline",
        &["--ui", "127.0.0.1:0", "--ui-client", &client],
    );
    // The test's client API port is ephemeral; the restarted coordinator says its new one.
    cluster.address = value(
        &cluster.authority.admin(&["cluster", "status"]),
        "inference=",
    );
    // The stages unwind their requests when the leases run out, then take the new epoch's.
    thread::sleep(Duration::from_secs(6));
    wait_stage_ready(&cluster, 0);
    wait_stage_ready(&cluster, 1);
    serves(&cluster);
    cluster.stop();
}

/// A temporary directory that only its owner can write, whatever the umask: a state directory's checks refuse a group-writable parent, and
/// `tempfile::tempdir()` makes one under an umask of 002 (a desktop Linux user's default).
/// On Linux it is made in memory (`memory_dir`) where that can be had: every state directory,
/// registry and log of these tests is written durably (each write synced), and on a disk other
/// jobs keep busy one sync waited past 12 s, so a `cluster join` ran out its time in the
/// kernel's journal commit and its coordinator dropped the others' enrolments (#1316: 9 of 200
/// runs of one test, the same that turned main red). What the tests check is the cluster's
/// logic, not the disk's speed.
fn private_tempdir() -> std::io::Result<tempfile::TempDir> {
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = tempfile::Builder::new();
    #[cfg(unix)]
    builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
    #[cfg(target_os = "linux")]
    if let Some(memory) = memory_dir() {
        return builder.tempdir_in(memory);
    }
    builder.tempdir()
}
/// `/dev/shm` where it is a memory filesystem with at least 2 GiB free and this account may make
/// a folder in it, unless STARLINGS_TEST_ON_DISK is set (then the temporary folder, as before).
/// Decided once a process.
#[cfg(target_os = "linux")]
fn memory_dir() -> Option<&'static Path> {
    static DIR: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    DIR.get_or_init(|| {
        const TMPFS: u64 = 0x0102_1994;
        let dir = PathBuf::from("/dev/shm");
        if std::env::var_os("STARLINGS_TEST_ON_DISK").is_some() {
            return None;
        }
        let kind = rustix::fs::statfs(&dir).ok()?.f_type as u64;
        let space = rustix::fs::statvfs(&dir).ok()?;
        let free = space.f_bavail.saturating_mul(space.f_frsize);
        (kind == TMPFS && free >= 2 << 30 && tempfile::tempdir_in(&dir).is_ok()).then_some(dir)
    })
    .as_deref()
}
