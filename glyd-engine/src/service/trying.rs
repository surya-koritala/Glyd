//! "Find the best for this computer" on Glyd Code's screens: the service runs `glyd tune` for them, as a program of its own, and the screen asks how far it is. `glyd tune` shows what
//! each choice writes, takes the person's answer and writes that list itself (src/tune.rs); here is only what goes between it and the screen.

use super::settings::No;
use super::*;
use serde_json::{json, Value};
use std::io::{BufRead, Write};
use std::process::{Child, ChildStdin, Command, Stdio};

/// A run of `glyd tune` for a screen.
pub(super) struct Trying {
    model: String,
    child: Child,
    answers: Option<ChildStdin>,
    /// What it says of its progress, and what it answers: a line of JSON, then what came of the choice.
    told: Arc<Mutex<Vec<String>>>,
    said: Arc<Mutex<Vec<String>>>,
}

impl Drop for Trying {
    /// It ends with its screen's word, and with the service; the server that it had up ends with it.
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The lines of `from`, as they come.
fn kept(from: impl std::io::Read + Send + 'static) -> Arc<Mutex<Vec<String>>> {
    let lines = Arc::new(Mutex::new(Vec::new()));
    let to = lines.clone();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(from).lines().map_while(Result::ok) {
            to.lock().unwrap_or_else(|e| e.into_inner()).push(line);
        }
    });
    lines
}

fn all(lines: &Mutex<Vec<String>>) -> Vec<String> {
    lines.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The words that name the settings file `place` to `glyd tune`. None where it is not there yet: a file that is named has to be, and the usual one is made by the first who writes to it.
pub(super) fn file_named(place: Option<&Path>) -> Vec<std::ffi::OsString> {
    place.filter(|p| p.exists()).map(|p| vec!["--config".into(), p.into()]).unwrap_or_default()
}

impl Trying {
    /// Starts `command`, which is `glyd tune` for `model` (a test's stands in for it).
    pub(super) fn start(model: &str, mut command: Command) -> Result<Trying, String> {
        let mut child = command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("glyd tune: {e}"))?;
        let (told, said) = (child.stderr.take().map(kept).unwrap_or_default(), child.stdout.take().map(kept).unwrap_or_default());
        Ok(Trying { model: model.into(), answers: child.stdin.take(), child, told, said })
    }

    fn found(&self) -> Option<Value> {
        serde_json::from_str(all(&self.said).first()?).ok()
    }

    fn over(&mut self) -> bool {
        !matches!(self.child.try_wait(), Ok(None))
    }

    /// How far it is: that it runs with its last words, or what it found with the choices there are.
    pub(super) fn state(&mut self) -> Value {
        let over = self.over();
        let line = |l: &String| l.trim().trim_start_matches("glyd: ").trim_end_matches(crate::tune::STOPS).to_string();
        let told: Vec<String> = all(&self.told).iter().map(line).filter(|l| !l.is_empty()).collect();
        let Some(found) = self.found() else {
            // (it ended with nothing to choose: its words say why)
            let words = match all(&self.said) {
                said if over && !said.is_empty() => said,
                _ if over && told.is_empty() => vec!["It ended without saying why.".into()],
                _ if over => told.iter().map(|l| sentence(l)).collect(),
                _ => told,
            };
            return json!({"object": "glyd.settings.try", "model": self.model, "running": !over, "found": false, "words": words, "choices": []});
        };
        let mut choices: Vec<Value> =
            found["choices"].as_array().into_iter().flatten().map(|c| json!({"when": c["n"].to_string(), "label": c["label"]})).collect();
        // (a screen has its first answer selected: where nothing is better at no cost, that is to keep what there is)
        if found["changes"] == false && !choices.is_empty() {
            choices.insert(0, json!({"when": "stop", "label": "Keep my settings"}));
        }
        json!({"object": "glyd.settings.try", "model": self.model, "running": false, "found": true, "words": [found["text"]], "choices": choices})
    }

    /// The text of the settings file at `place` once the choice `n` is written into `text`.
    fn would_write(&self, n: u64, place: &Path, text: String) -> Result<String, String> {
        let found = self.found().unwrap_or_default();
        let none = || "that isn't one of the choices".to_string();
        let choice = found["choices"].as_array().into_iter().flatten().find(|c| c["n"] == n).ok_or_else(none)?;
        let sets: Option<Vec<(&str, Option<&str>)>> =
            choice["sets"].as_array().map(Vec::as_slice).unwrap_or_default().iter().map(|s| Some((s[0].as_str()?, Some(s[1].as_str()?)))).collect();
        let made = crate::config::changed_from(place, text, found["section"].as_str(), &sets.ok_or_else(none)?)?;
        Ok(made.texts().1.to_string())
    }

    /// The person's choice `n`: written by `glyd tune`, whose words come back. Err: why nothing was.
    fn take(&mut self, n: u64) -> Result<String, String> {
        let there = self.found().is_some_and(|f| f["choices"].as_array().into_iter().flatten().any(|c| c["n"] == n));
        let to = self.answers.take().filter(|_| there).ok_or("that isn't one of the choices")?;
        let sent = { to }.write_all(format!("{n}\n").as_bytes());
        sent.map_err(|e| format!("glyd tune didn't take the answer: {e}"))?;
        // (it has only the file to write; the request that brought the answer waits longer than this)
        let until = Instant::now() + Duration::from_secs(600);
        while !self.over() {
            if Instant::now() > until {
                return Err("glyd tune took the answer but didn't finish".into());
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        // (the last of what it said is still on its way for a moment)
        std::thread::sleep(Duration::from_millis(100));
        match (self.child.wait().is_ok_and(|s| s.success()), all(&self.said).into_iter().nth(1)) {
            (true, Some(words)) => Ok(words),
            _ => Err(all(&self.told).last().map_or("nothing was saved".into(), |l| l.trim().trim_start_matches("glyd: ").to_string())),
        }
    }
}

impl Server {
    /// `{"do": "try", "model": NAME}`: how far it is; `"begin": true` begins it, `"answer"` ends it: a choice's number, or `"stop"`.
    pub(super) fn try_settings(&self, v: &Value) -> Result<Value, No> {
        let no = |code: u16, why: &str| No::new(code, why);
        let name = v["model"].as_str().unwrap_or("");
        let mut held = self.trying.lock().unwrap_or_else(|e| e.into_inner());
        if held.as_ref().is_some_and(|t| t.model != name) {
            return Err(no(409, "Glyd is trying settings for another model right now."));
        }
        // (one that is done and that no screen answered is begun anew)
        if v["begin"] == true && held.as_mut().is_none_or(|t| t.state()["running"] != true) {
            *held = None;
        }
        match (&v["answer"], held.as_mut()) {
            (Value::Null, Some(t)) => Ok(t.state()),
            (Value::Null, None) if v["begin"] == true => {
                let command = self.tune_command(name)?;
                let mut t = Trying::start(name, command)?;
                let state = t.state();
                *held = Some(t);
                Ok(state)
            }
            (Value::String(s), _) if s == "stop" => {
                let was = held.take().is_some();
                Ok(
                    json!({"object": "glyd.settings.try", "model": name, "running": false, "found": false, "words": "Your settings didn't change.", "choices": [], "stopped": was}),
                )
            }
            (Value::String(s), Some(t)) => {
                let n = s.parse::<u64>().map_err(|_| no(400, "\"answer\": a choice's number, or stop"))?;
                let _one = self.saving.lock().unwrap_or_else(|e| e.into_inner());
                let (text, kept) = self.the_file_is_known(v)?;
                let place = self.models().place.clone().unwrap_or_default();
                let wrote = t.would_write(n, &place, text)?;
                let words = t.take(n);
                *held = None;
                self.read_again(v, &words?, &wrote, kept)
            }
            _ => Err(no(409, "Nothing is being tried.")),
        }
    }

    /// `glyd tune` for the model `name`, asked by a screen, with the chat length and the requests that this service loads the model with where nothing sets them.
    fn tune_command(&self, name: &str) -> Result<Command, No> {
        let models = self.models();
        let spec = self.spec_now(&models, name)?;
        if models.place.is_none() {
            return Err(No::new(409, "Glyd was started without a settings file (--config none), so nothing can be saved."));
        }
        if self.pool.in_flight(&spec.arg) > 0 || self.pool.status(&spec.arg) == "loading" {
            return Err(No::new(409, "The model is busy. Try again when it's done answering."));
        }
        let usual = self.usual(&spec);
        let exe = std::env::current_exe().map_err(|e| No::new(500, &format!("glyd: {e}")))?;
        let mut c = Command::new(exe);
        c.args(["tune", &models.whose(name, &self.manifest), "--for", "code", "--json", "--minutes", "4"]).args(file_named(models.place.as_deref()));
        // (the person asks for it on their screen: this is not the agent's shell, whose key the service may have in its environment)
        c.env_remove(crate::code::WAY_KEY).env(crate::tune::ASKED, usual.to_string()).env("GLYD_SERVICE_PORT", self.port.to_string());
        Ok(c)
    }
}

/// A line that a command says of itself (`glyd: it is busy`), as a screen says it.
fn sentence(l: &str) -> String {
    let mut all = l.chars();
    let begun: String = all.next().into_iter().flat_map(char::to_uppercase).chain(all).collect();
    if begun.ends_with(char::is_alphanumeric) {
        begun + "."
    } else {
        begun
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whoever has set nothing yet has no settings file: it is not named, and the command does not stop for want of it.
    #[test]
    fn a_settings_file_that_is_not_there_yet_is_not_named() {
        let here = std::env::temp_dir().join(format!("glyd-tune-{}-{}.toml", std::process::id(), random_hex(6)));
        assert!(file_named(Some(&here)).is_empty() && file_named(None).is_empty());
        std::fs::write(&here, "").unwrap();
        assert_eq!(file_named(Some(&here)), ["--config".into(), here.clone().into_os_string()]);
        let _ = std::fs::remove_file(&here);
    }

    /// A program that stands in for `glyd tune`: it says two lines, what it found, and what it was answered.
    #[cfg(unix)]
    fn stand_in(more: &str) -> Command {
        let mut c = Command::new("sh");
        c.args(["-c", more]);
        c
    }

    #[cfg(unix)]
    fn until(t: &mut Trying, well: impl Fn(&Value) -> bool) -> Value {
        for _ in 0..200 {
            let v = t.state();
            if well(&v) {
                return v;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        panic!("{}", t.state());
    }

    #[test]
    #[cfg(unix)]
    fn a_choice_goes_to_the_program_that_showed_it() {
        let found = r#"{"text": "1  305 tokens a second", "choices": [{"n": 1, "label": "drafting on"}]}"#;
        let run = format!("echo 'Trying 2 setups' >&2; sleep 0.2; echo '{found}'; read n; [ \"$n\" = 1 ] && echo \"Written: $n\"");
        let mut t = Trying::start("a/x", stand_in(&run)).unwrap();
        let v = until(&mut t, |v| v["words"][0] == "Trying 2 setups");
        assert_eq!((&v["running"], &v["found"]), (&json!(true), &json!(false)));
        let v = until(&mut t, |v| v["found"] == true);
        assert_eq!((v["words"][0].as_str(), &v["choices"]), (Some("1  305 tokens a second"), &json!([{"when": "1", "label": "drafting on"}])));
        assert_eq!(t.take(1), Ok("Written: 1".into()));
        // (nothing better at no cost: the first answer, which a screen has selected, keeps what there is)
        let same = found.replace("{\"text\"", "{\"changes\": false, \"text\"");
        let mut kept = Trying::start("a/x", stand_in(&format!("echo '{same}'; read n"))).unwrap();
        let v = until(&mut kept, |v| v["found"] == true);
        assert_eq!(v["choices"], json!([{"when": "stop", "label": "Keep my settings"}, {"when": "1", "label": "drafting on"}]));
        // (once)
        assert!(t.take(1).is_err());
    }

    #[test]
    #[cfg(unix)]
    fn what_is_not_there_is_not_written_and_a_refusal_is_said() {
        let mut t = Trying::start("a/x", stand_in("echo '{\"choices\": []}'; read n; echo wrote")).unwrap();
        until(&mut t, |v| v["found"] == true);
        assert!(t.take(1).unwrap_err().contains("isn't one of the choices"));
        let mut t = Trying::start("a/x", stand_in("echo 'glyd: something else keeps the graphics card busy' >&2; exit 1")).unwrap();
        let v = until(&mut t, |v| v["running"] == false && v["words"][0] != "It ended without saying why.");
        assert_eq!((v["words"][0].as_str(), &v["found"]), (Some("Something else keeps the graphics card busy."), &json!(false)));
        let mut t = Trying::start("a/x", stand_in("echo '{\"choices\": [{\"n\": 1}]}'; read n; echo 'glyd: Your settings file changed meanwhile' >&2; exit 1"))
            .unwrap();
        until(&mut t, |v| v["found"] == true);
        assert_eq!(t.take(1), Err("Your settings file changed meanwhile".into()));
    }

    /// Stopped, or with the service gone, the program does not go on.
    #[test]
    #[cfg(unix)]
    fn it_ends_with_the_screens_word() {
        let t = Trying::start("a/x", stand_in("exec sleep 600")).unwrap();
        let id = t.child.id() as i32;
        drop(t);
        assert_ne!(unsafe { libc::kill(id, 0) }, 0);
    }
}
