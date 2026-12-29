//! The keys of a cluster's API (#200).
//!
//! `up` writes one each time it starts, for whoever runs the cluster. In a cluster made with this
//! release it is for every model the cluster runs, from its first day. One that an older release
//! made has a key for its one model, and keeps it so until the operator widens it (`widen-key`): no
//! key can do more than it could when it was handed out unless the operator says so here.
//!
//! `key MODEL` makes one for a single model, to give to others. `up` keeps these good beside its
//! own for as long as it runs.
use super::*;
use starlings_security::{Action, Scope, every_model};
use std::collections::BTreeSet;
use std::ffi::OsString;

/// The most keys of one model there are at once: each renewal is a write to the disk.
const MOST_KEYS: usize = 64;
const USAGE: &str = "use key MODEL|ID, or widen-key [--yes]";

/// `key` and `widen-key` with their `args`, at the coordinator's part `coordinator`: None where it
/// is neither.
pub(crate) fn command(coordinator: &Path, args: &[OsString]) -> Option<Result<()>> {
    let words: Vec<&str> = args.iter().map(|a| a.to_str()).collect::<Option<_>>()?;
    Some(match &words[..] {
        ["key", model] if !model.starts_with('-') => make(coordinator, model),
        ["widen-key"] => widen(coordinator, false),
        ["widen-key", "--yes"] => widen(coordinator, true),
        ["key" | "widen-key", ..] => Err(USAGE.into()),
        _ => return None,
    })
}
/// A command of this program as it is typed.
fn typed(words: &str) -> String {
    format!("`{}`", crate::app::typed(words))
}
/// The node that `up`'s API answers its clients as.
fn client(coordinator: &Path) -> Result<String> {
    let up = coordinator.parent().map(|state| state.join("up.json"));
    let nodes = up.map(|file| read_json(&file)["nodes"].take());
    let last = nodes.as_ref().and_then(|n| n.as_array()?.last()?.as_str());
    last.map(str::to_owned).ok_or_else(|| {
        "this machine coordinates no cluster of `up`: ask on the first one, or on the one that went \
         on in its place"
            .into()
    })
}
/// What that node may ask for, whatever each of its keys was made for.
fn granted(coordinator: &Path, client: &str) -> Result<Vec<Scope>> {
    scopes(&cli(
        coordinator,
        &["cluster", "permissions-status", client],
    )?)
}
/// The scopes in what `permissions-status` prints.
fn scopes(said: &str) -> Result<Vec<Scope>> {
    let mut lines = said.lines();
    let list = lines.find_map(|l| l.strip_prefix("PERMISSIONS_STATUS: "));
    let list = list.ok_or("no answer to permissions-status")?;
    serde_json::from_str(list).map_err(|e| format!("permissions-status: {e}"))
}
/// Whether `up`'s key is for every model of the cluster.
pub(super) fn wide(coordinator: &Path) -> Result<bool> {
    Ok(granted(coordinator, &client(coordinator)?)?.contains(&every_model()))
}
/// What a new cluster's client may ask for.
pub(super) fn permit_client(coordinator: &Path, node: &str, manifest: &Digest) -> Result<()> {
    permit_all(coordinator, node, [manifest, &every_model().model], "infer").map(drop)
}

/// A new key for `scopes`, in files of the owner's alone: `token` as this program takes it, and
/// `plain` as a client's setting does, where this program serves clients that have one.
fn issue(
    coordinator: &Path,
    client: &str,
    scopes: &[Scope],
    (token, plain): (&str, &str),
) -> Result<PathBuf> {
    // (a file of its own: `up` and a command may each write one now)
    let asked = write(coordinator, &format!("scopes-{token}"), &scopes)?;
    let _ = fs::remove_file(coordinator.join(token));
    let made = cli(
        coordinator,
        &[
            "cluster",
            "token",
            client,
            &asked.to_string_lossy(),
            &key_seconds().to_string(),
            &coordinator.join(token).to_string_lossy(),
        ],
    );
    let _ = fs::remove_file(asked);
    made?;
    if !crate::api::front::whole_api() {
        return Ok(coordinator.join(token));
    }
    let own = private(coordinator)?;
    let key = starlings_security::ClientToken::load(&own, token)
        .map_err(|e| format!("{token}: {e:?}"))?
        .bearer();
    own.write_atomic_durable(plain, key.as_bytes())
        .map_err(|e| format!("{plain}: {e:?}"))?;
    Ok(coordinator.join(plain))
}
/// `up`'s own key, a new one: for every model where the cluster's is, else for `manifest` alone.
pub(super) fn own(coordinator: &Path, client: &str, manifest: &Digest) -> Result<()> {
    let mut scopes = vec![of(manifest.clone())];
    if granted(coordinator, client)?.contains(&every_model()) {
        scopes.push(every_model());
    }
    issue(coordinator, client, &scopes, ("token.json", "api-key")).map(drop)
}
fn of(model: Digest) -> Scope {
    Scope {
        model,
        action: Action::Infer,
    }
}

/// The names of the keys of one model that are here.
fn made(coordinator: &Path) -> Result<BTreeSet<String>> {
    let files = fs::read_dir(coordinator).map_err(|e| e.to_string())?;
    let names = files.filter_map(|f| f.ok()?.file_name().into_string().ok());
    let key = |name: String| Some(name.strip_suffix(".json")?.to_owned());
    Ok((names.filter(|n| n.starts_with("key-")).filter_map(key)).collect())
}
/// The model's name as a part of a file's.
fn label(model: &str) -> String {
    let last = model.rsplit(['/', '\\']).next().unwrap_or_default();
    let plain = |c: char| match c.is_ascii_alphanumeric() || c == '.' {
        true => c.to_ascii_lowercase(),
        false => '-',
    };
    last.chars().map(plain).take(40).collect()
}
fn make(coordinator: &Path, model: &str) -> Result<()> {
    let client = client(coordinator)?;
    let (name, files) = crate::asks::files_of(coordinator, model)?;
    if made(coordinator)?.len() >= MOST_KEYS {
        return Err(format!(
            "there are {MOST_KEYS} keys of one model already: take one back with {}",
            typed("revoke-token FILE.json")
        ));
    }
    // The client is allowed the model; its other keys stay for what each was made for.
    let mut may = granted(coordinator, &client)?;
    let scope = of(files);
    if !may.contains(&scope) && !may.contains(&every_model()) {
        may.push(scope.clone());
        let file = write(coordinator, "scopes-key.json", &may)?;
        let done = cli(
            coordinator,
            &["cluster", "permissions", &client, &file.to_string_lossy()],
        );
        let _ = fs::remove_file(file);
        done?;
    }
    let drawn = uuid::Uuid::new_v4().simple().to_string();
    let key = format!("key-{}-{}", label(&name), &drawn[..8]);
    let token = format!("{key}.json");
    let file = issue(coordinator, &client, &[scope], (&token, &key))?;
    println!(
        "A key for {name} and no other model of this cluster: {}",
        file.display()
    );
    println!(
        "It is good while `up` runs here. {} takes it back.",
        typed(&format!(
            "revoke-token {}",
            coordinator.join(token).display()
        ))
    );
    Ok(())
}
fn widen(coordinator: &Path, yes: bool) -> Result<()> {
    if wide(coordinator)? {
        println!("The API's key is for every model of this cluster already.");
        return Ok(());
    }
    let token = coordinator.join("token.json");
    if !token.exists() {
        return Err("`up` has written no key here yet: it does once the cluster serves".into());
    }
    if !yes {
        println!(
            "Whoever has the API's key may then ask every model that this cluster runs, now and \
             later. {} makes one for a single model instead.",
            typed("key MODEL")
        );
        console::prompt("Widen the key? [y/N] ")?;
        if !console::yes(&console::line()) {
            return Err("the key stays as it is".into());
        }
    }
    cli(
        coordinator,
        &["cluster", "widen-token", &token.to_string_lossy()],
    )?;
    println!("WIDENED: the API's key is for every model of this cluster from now on.");
    Ok(())
}

/// When a key was last made good, by the clock of the wall (`Key`), and when it is next.
struct Kept {
    good: SystemTime,
    next: SystemTime,
}
/// The keys of one model, each kept good while `up` runs.
#[derive(Default)]
pub(super) struct Others(BTreeMap<String, Kept>);
impl Others {
    pub fn keep(&mut self, coordinator: &Path) {
        let Ok(names) = made(coordinator) else {
            return;
        };
        let now = SystemTime::now();
        let renew = |name: &str| {
            let token = coordinator.join(format!("{name}.json"));
            let seconds = key_seconds().to_string();
            let words = ["cluster", "renew-token", &token.to_string_lossy(), &seconds];
            cli(coordinator, &words).is_ok()
        };
        for name in self.pass(names, now, renew) {
            for file in [format!("{name}.json"), name.clone()] {
                let _ = fs::remove_file(coordinator.join(file));
            }
            println!("The key {name} has ended, or was taken back.");
        }
    }
    /// Renews each of `names` as it is due: a third of its time after the last renewal, a tenth
    /// after one that failed. Gives those that were good for the last time a whole time ago.
    fn pass(
        &mut self,
        names: BTreeSet<String>,
        now: SystemTime,
        mut renew: impl FnMut(&str) -> bool,
    ) -> Vec<String> {
        let whole = Duration::from_secs(key_seconds().into());
        self.0.retain(|name, _| names.contains(name));
        for name in names {
            let new = Kept {
                good: now,
                next: now,
            };
            let key = self.0.entry(name.clone()).or_insert(new);
            // (or the clock was set back)
            if now < key.next && key.next < now + whole {
                continue;
            }
            key.next = match renew(&name) {
                true => {
                    key.good = now;
                    now + whole / 3
                }
                false => now + whole / 10,
            };
        }
        let over = |key: &Kept| now.duration_since(key.good).is_ok_and(|d| d >= whole);
        let ended: Vec<String> = (self.0.iter())
            .filter(|(_, key)| over(key))
            .map(|(name, _)| name.clone())
            .collect();
        self.0.retain(|name, _| !ended.contains(name));
        ended
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_a_client_may_ask_for_is_read_as_the_program_prints_it() {
        let all = [every_model()];
        // (as `cluster::run` prints a reply: its code, then what it says)
        let line = format!(
            "PERMISSIONS_STATUS: {}\n",
            serde_json::to_string(&all).unwrap()
        );
        assert!(scopes(&line).unwrap().contains(&every_model()));
        assert!(scopes("PERMISSIONS_STATUS: []\n").unwrap().is_empty());
        assert!(scopes("COORDINATOR_REQUIRED\n").is_err());
    }

    #[test]
    fn a_key_of_one_model_is_renewed_until_it_cannot_be() {
        let from = SystemTime::now();
        let at = |s: u64| from + Duration::from_secs(s);
        let names = |all: &[&str]| all.iter().map(|n| (*n).to_owned()).collect::<BTreeSet<_>>();
        let whole = u64::from(KEY_SECONDS);
        let mut keys = Others::default();
        let mut renewed = Vec::new();
        // (looked at every five seconds for three times as long as a key is good; the second was
        // taken back, and every sixth renewal of the first does not go through)
        let mut ended = Vec::new();
        for t in (0..3 * whole).step_by(5) {
            let mut there = names(&["key-a", "key-b"]);
            there.retain(|name| !ended.iter().any(|(e, _)| e == name));
            let gone = keys.pass(there, at(t), |name| {
                if name == "key-a" {
                    renewed.push(t);
                }
                name == "key-a" && renewed.len() % 6 != 0
            });
            ended.extend(gone.into_iter().map(|name| (name, t)));
        }
        assert_eq!(ended, [("key-b".to_owned(), whole)]);
        assert!(renewed.windows(2).all(|w| w[1] - w[0] <= whole / 3 + 5));
        assert!(renewed.len() < 20, "{renewed:?}");
        // a clock that was set back by a day renews at once
        let mut asked = 0;
        keys.pass(
            names(&["key-a"]),
            from - Duration::from_secs(86_400),
            |_| {
                asked += 1;
                true
            },
        );
        assert_eq!(asked, 1);
    }

    #[test]
    fn a_model_s_name_makes_a_plain_file_s() {
        for (model, file) in [
            ("Qwen/Qwen3.6-27B", "qwen3.6-27b"),
            ("/models/a b;c", "a-b-c"),
            ("..", ".."),
            ("x/", ""),
        ] {
            assert_eq!(label(model), file);
        }
        assert_eq!(label(&"n".repeat(300)).len(), 40);
    }
}
