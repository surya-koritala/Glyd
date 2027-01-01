//! What the Hub says while it is looked at what runs on this computer (`glyd` and `glyd code` with no model yet, and Glyd Code's list of models): kept for a day, so that the next look, and
//! each plan of one, which is a process of its own, asks nothing again. The Hub gives an address so many answers in five minutes, and a person waits for each.
//!
//! What was kept is a day old at most, and may be older than what the Hub has: it says which model is offered and how large it is, and nothing else. A look's `Hub` is of another type than
//! the one that downloads, loads and checks (`Answers`), and what it lists is of that type too: no such function takes it. What is kept
//! - is in this account's own folder, for its eyes alone, and a link in its place is not followed;
//! - is of the token that asked: another one, or none, asks for itself;
//! - is an answer of the Hub's own. A refusal is kept nowhere: access may be given a minute later, and which of Glyd's ready-made downloads there are is in the catalog.

use super::*;

/// What the Hub said within the day, in a folder. (None is made outside this file: `Hub::for_a_look`.)
#[derive(Clone, Debug, PartialEq)]
pub struct Day(PathBuf);

/// Set for a plan that is made at a look (`plan_of_a_look`): what `glyd fit` is asked by the person is asked of the Hub now.
pub const LOOKS: &str = "GLYD_LOOKS";

impl Day {
    const GOOD_FOR: Duration = Duration::from_secs(24 * 3600);
    /// The longest text that is kept.
    const MOST: usize = 4 << 20;

    fn young(m: &std::fs::Metadata) -> bool {
        // (one of tomorrow is of a clock that was set since)
        m.is_file() && m.modified().is_ok_and(|t| t.elapsed().is_ok_and(|e| e < Day::GOOD_FOR))
    }

    fn at(&self, key: &str) -> PathBuf {
        self.0.join(crate::service::hex(&Sha256::digest(key)))
    }

    fn kept(&self, key: &str) -> Option<String> {
        let at = self.at(key);
        let young = std::fs::symlink_metadata(&at).is_ok_and(|m| Day::young(&m));
        young.then(|| std::fs::read_to_string(at).ok()).flatten()
    }

    /// (One that cannot be kept is asked for again.)
    fn keep(&self, key: &str, text: &str) {
        static CLEARED: std::sync::Once = std::sync::Once::new();
        CLEARED.call_once(|| self.clear());
        if text.len() <= Day::MOST {
            let at = self.at(key);
            // (what stands in its place and is no file of this is not written through, nor are its rights taken over)
            if std::fs::symlink_metadata(&at).is_ok() {
                let _ = std::fs::remove_file(&at);
            }
            let _ = crate::own_settings::write(&at, text);
        }
    }

    /// Yesterday's are taken away.
    fn clear(&self) {
        for f in std::fs::read_dir(&self.0).into_iter().flatten().flatten() {
            if !std::fs::symlink_metadata(f.path()).is_ok_and(|m| Day::young(&m)) {
                let _ = std::fs::remove_file(f.path());
            }
        }
    }
}

/// What this process was told, too: several at once want the same, and one asks.
static TOLD: Said = Said::new();

impl Answers for Day {
    fn answer(&self, key: &str, ask: &mut dyn FnMut() -> Res<(String, bool)>) -> Res<String> {
        TOLD.get(&format!("{} {key}", self.0.display()), || {
            if let Some(text) = self.kept(key) {
                return Ok((text, true));
            }
            // (while the Hub refuses it refuses this too, and counts it)
            if let Some(s) = busy() {
                return Err(HubError::Busy(s));
            }
            let (text, own) = ask()?;
            if own {
                self.keep(key, &text);
            }
            Ok((text, own))
        })
    }
}

impl Hub<Day> {
    /// The Hub as the environment names it, for a look: what it said within the day is not asked again, and a question that has no answer after 10 seconds is given up.
    pub fn for_a_look() -> Hub<Day> {
        Hub::of_the_environment(Day(crate::service::state_dir().join("looks")), SOON)
    }

    /// The text of `repo`'s file `path` as `remote` lists it. None: it lists none, and none is asked for.
    pub fn text_of(&self, remote: &Remote<Day>, path: &str) -> Res<Option<String>> {
        let there = remote.files.iter().any(|e| e.path == path);
        there.then(|| self.text(&remote.repo, &remote.commit, path)).transpose()
    }
}

/// The release `repo` as the planner is given it: its config.json and the sizes of its tensors, and nothing by which it could be downloaded. None: it is no plain release, and is planned by
/// what a run makes of it (GGUF files, numbers that are decoded first, a ready-made download).
fn given(hub: &Hub<Day>, repo: &str) -> Res<Option<crate::plan::Given>> {
    let remote = hub.list(repo, "main")?;
    if remote.files.iter().any(|e| e.path == "glyd.json") || !matches!(crate::quantized::on_the_hub(hub, repo), Ok(None)) {
        return Ok(None);
    }
    let Some(config) = hub.text_of(&remote, "config.json")? else { return Ok(None) };
    // (without the tensors the plan is the config's estimate, as ever)
    let table = crate::sizes::Table::from_hub(hub, &remote).ok();
    Ok(Some(crate::plan::Given { model: repo.to_string(), config, table, machine: None, packs: None }))
}

/// Whether this process makes a plan at a look (`LOOKS`).
pub fn at_one() -> bool {
    env_on(LOOKS) && !offline()
}

/// Whether, at a look, the listing says that `repo` is no repo of GGUF files.
pub fn has_no_gguf(repo: &str) -> bool {
    let ends = |r: &Remote<Day>, x: &str| r.files.iter().any(|e| e.path.ends_with(x));
    at_one() && Hub::for_a_look().list(repo, "main").is_ok_and(|r| ends(&r, ".safetensors") || !ends(&r, ".gguf"))
}

/// For `glyd fit` at a look (`LOOKS`): the release that `a` names, given to the planner for as long as this is held. None: it is asked for as ever. Err: the Hub gives nothing of it.
pub fn plan_of_a_look(a: &crate::args::Args) -> Res<Option<crate::plan::GivenFor>> {
    let Some(repo) = a.pos.get(1).filter(|_| a.pos[0] == "fit" && at_one()) else { return Ok(None) };
    let repo = crate::levels::split_tag(repo).0;
    if !crate::store::looks_like_repo(repo) || Path::new(repo).exists() {
        return Ok(None);
    }
    Ok(given(&Hub::for_a_look(), repo)?.map(crate::plan::GivenFor::new))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{mock, mock_with, Mock, REFUSING};
    use super::*;

    /// A look by the Hub in miniature `m`, with `token`, that keeps in `dir`.
    fn look(m: &Mock, dir: &Path, token: Option<&str>) -> Hub<Day> {
        Hub::that_answers(Day(dir.to_path_buf()), SOON, &format!("http://127.0.0.1:{}", m.port), token.map(str::to_string), dir.join("cache"), 1024, 2)
    }

    /// The next process: it has nothing but the folder.
    fn another_process(dir: &Path) {
        let of = dir.display().to_string();
        TOLD.0.lock().unwrap().retain(|k, _| !k.starts_with(&of));
    }

    fn asked(m: &Mock) -> usize {
        std::mem::take(&mut *m.log.lock().unwrap()).len()
    }

    /// The listing and a small file are asked for once a day by all that look, however many processes they are; what downloads asks each time.
    #[test]
    fn what_was_said_at_a_look_is_asked_once_a_day_and_a_download_asks_now() {
        let _one = REFUSING.lock().unwrap_or_else(|e| e.into_inner());
        let (m, now, dir) = mock();
        let kept = dir.join("looks");
        for n in [1, 0, 0] {
            another_process(&kept);
            let l = look(&m, &kept, None);
            let listed = l.list("org/model", "main").unwrap();
            assert_eq!((listed.files.len(), listed.commit.len()), (3, 40));
            assert_eq!(asked(&m), n);
            // (a file is an answer of the Hub's and one of its storage's)
            assert_eq!(l.text_of(&listed, "config.json").unwrap().as_deref(), Some("{\"a\": 1}"));
            assert_eq!(asked(&m), 2 * n);
            assert_eq!(l.text_of(&listed, "chat_template.jinja").unwrap(), None);
            assert_eq!(asked(&m), 0, "what the listing has not is not asked for");
        }
        for _ in 0..2 {
            now.list("org/model", "main").unwrap();
            assert_eq!(asked(&m), 1);
        }
        // the repo has changed: a look says what it said, and what downloads has the new one
        *m.about.lock().unwrap() = ",\"gated\":\"manual\"".into();
        let (old, new) = (look(&m, &kept, None).list("org/model", "main").unwrap(), now.list("org/model", "main").unwrap());
        assert_eq!((old.gated, new.gated.as_deref()), (None, Some("manual")));
        // yesterday's is asked for again, and so is one that says it is of tomorrow; and what is old is cleared away
        for (at, n) in [(-86_460, 1), (0, 0), (600, 1)] {
            let t = std::time::SystemTime::now();
            let t = if at < 0 { t - Duration::from_secs(86_460) } else { t + Duration::from_secs(at as u64) };
            for f in std::fs::read_dir(&kept).unwrap().flatten().filter(|_| at != 0) {
                std::fs::File::options().write(true).open(f.path()).unwrap().set_modified(t).unwrap();
            }
            another_process(&kept);
            asked(&m);
            assert!(look(&m, &kept, None).list("org/model", "main").is_ok());
            assert_eq!(asked(&m), n, "{at}");
        }
        assert_eq!(std::fs::read_dir(&kept).unwrap().count(), 2);
        Day(kept.clone()).clear();
        assert_eq!(std::fs::read_dir(&kept).unwrap().count(), 1, "the file of the repo, which nobody asked for since, is of another day");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A refusal is no answer to keep, whoever it is from: access may be there a minute later. Nor is what is not the Hub's own word.
    #[test]
    fn only_the_hubs_own_answers_are_kept() {
        let _one = REFUSING.lock().unwrap_or_else(|e| e.into_inner());
        let (m, _, dir) = mock();
        let kept = dir.join("looks");
        let list = |repo: &str| {
            another_process(&kept);
            look(&m, &kept, None).list(repo, "main")
        };
        for _ in 0..2 {
            assert!(matches!(list("org/other"), Err(HubError::Denied(404))));
            assert_eq!(asked(&m), 1);
        }
        for (code, says) in [
            ("401 Unauthorized", "Content-Type: application/json\r\n"),
            ("403 Forbidden", "Content-Type: application/json\r\n"),
            ("429 Too Many Requests", ""),
            ("503 Service Unavailable", ""),
            // (a network's page to sign in on, and a proxy that says something in JSON)
            ("200 OK", "Content-Type: text/html\r\n"),
            ("200 OK", "Content-Type: application/json\r\n"),
        ] {
            *m.instead.lock().unwrap() = Some((code, says));
            for _ in 0..2 {
                REFUSES.store(0, Ordering::Relaxed);
                assert!(list("org/model").is_err(), "{code}");
                assert_eq!(asked(&m), 1, "{code} {says}");
            }
            assert!(std::fs::read_dir(&kept).map_or(true, |d| d.count() == 0), "{code} {says}");
        }
        // while it refuses for a time a look asks nothing more, of any repo, and what was kept is there all the same
        *m.instead.lock().unwrap() = Some(("429 Too Many Requests", "RateLimit: \"api\";r=0;t=171\r\n"));
        assert!(matches!(list("org/model"), Err(HubError::Busy(171))));
        assert!(matches!(list("org/other"), Err(HubError::Busy(1..=171))));
        assert_eq!(asked(&m), 1);
        REFUSES.store(0, Ordering::Relaxed);
        *m.instead.lock().unwrap() = None;
        assert!(list("org/model").is_ok());
        REFUSES.store(now() + 100, Ordering::Relaxed);
        assert!(list("org/model").is_ok());
        REFUSES.store(0, Ordering::Relaxed);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What one account was told is not said to another: not to another token of this person's, nor to another person of this computer.
    #[cfg(unix)]
    #[test]
    fn what_is_kept_is_of_one_token_and_for_one_persons_eyes() {
        let _one = REFUSING.lock().unwrap_or_else(|e| e.into_inner());
        use std::os::unix::fs::PermissionsExt;
        let (m, _, dir) = mock();
        let kept = dir.join("looks");
        for (token, n) in [(None, 1), (Some("a"), 1), (Some("b"), 1), (None, 0), (Some("a"), 0)] {
            another_process(&kept);
            look(&m, &kept, token).list("org/model", "main").unwrap();
            assert_eq!(asked(&m), n, "{token:?}");
        }
        let files: Vec<PathBuf> = std::fs::read_dir(&kept).unwrap().flatten().map(|f| f.path()).collect();
        assert_eq!(files.len(), 3);
        for f in &files {
            assert_eq!(std::fs::metadata(f).unwrap().permissions().mode() & 0o777, 0o600);
            assert!(!f.to_string_lossy().contains("org"), "a name says nothing of what was asked");
        }
        // a link that somebody put in its place is not read, and what it leads to is not written
        let (theirs, at) = (dir.join("theirs"), Day(kept.clone()).at("a key"));
        std::fs::write(&theirs, "theirs").unwrap();
        std::fs::set_permissions(&theirs, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::os::unix::fs::symlink(&theirs, &at).unwrap();
        let day = Day(kept.clone());
        assert_eq!(day.kept("a key"), None);
        day.keep("a key", "ours");
        assert_eq!((std::fs::read_to_string(&theirs).unwrap().as_str(), day.kept("a key").as_deref()), ("theirs", Some("ours")));
        let m = std::fs::symlink_metadata(&at).unwrap();
        assert!(m.is_file() && m.permissions().mode() & 0o777 == 0o600, "nor are its rights taken over: {:o}", m.permissions().mode());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The planner is given a plain release, also one with a few numbers of another type among its files, and a quantized checkpoint is planned by what a run makes of it.
    #[test]
    fn a_plain_release_is_given_to_the_planner_and_a_quantized_one_is_not() {
        let _one = REFUSING.lock().unwrap_or_else(|e| e.into_inner());
        let quantized = r#"{"a": 1, "quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false}}"#;
        for (config, plain) in [(r#"{"a": 1}"#, true), (quantized, false)] {
            let parameters = (".parameters".to_string(), br#"{"BF16":100,"I32":4}"#.to_vec());
            let (m, _, dir) = mock_with(vec![("config.json".to_string(), config.into()), ("model.safetensors".to_string(), vec![7; 100]), parameters]);
            let kept = dir.join("looks");
            for _ in 0..2 {
                another_process(&kept);
                let it = given(&look(&m, &kept, None), "org/model").unwrap();
                assert_eq!(it.map(|g| g.config), plain.then(|| config.to_string()));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Where nothing can be kept, a look asks as ever.
    #[test]
    fn a_folder_that_cannot_be_written_costs_the_questions_and_nothing_else() {
        let _one = REFUSING.lock().unwrap_or_else(|e| e.into_inner());
        let (m, _, dir) = mock();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a file"), "").unwrap();
        let kept = dir.join("a file").join("looks");
        for _ in 0..2 {
            another_process(&kept);
            assert!(look(&m, &kept, None).list("org/model", "main").is_ok());
            assert_eq!(asked(&m), 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
