//! The tool servers of Glyd Code's agent (the Model Context Protocol) for a person at its screen: which ones its own settings file has, one more by the command that starts it or by its
//! address, on and off, and out of the file again. The words `tool_servers` and `tool_server` of the settings' route (`service::SETTINGS`), answered by the window itself (`service::Screen`), since
//! the file is Glyd Code's and no model's; so its screen alone can ask, with the key that it alone was given. Glyd Code reads the file again when it changes.
//!
//! A tool server is a program that runs as the person, or a site that the model writes to. So it is added in two steps: the first answer has the whole command or address and what that means;
//! the second request carries what was shown (`shown`) back as `yes`. The values of its variables and headers are somebody's keys: they are written and never said again.

use crate::backend::sha256_of as sum;
use crate::jsonc::{cut, put, read, Key};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The folder of Glyd Code's own settings.
pub(crate) fn folder() -> PathBuf {
    let config = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()).map(PathBuf::from);
    config.unwrap_or_else(|| Path::new(&crate::os::home()).join(".config")).join("glyd").join("code")
}

/// The names its settings file can have, the first being the one that is made.
const FILES: [&str; 2] = ["opencode.json", "opencode.jsonc"];

/// A tool server in a file: where it stands there and what is said of it.
struct One {
    file: PathBuf,
    name: String,
    /// Under `mcp.servers`, or under `mcp` alone, as older files have it, with `enabled` in place of `disabled`.
    old: bool,
    is: Value,
}

impl One {
    fn on(&self) -> bool {
        self.is["disabled"] != true && self.is["enabled"] != false
    }

    fn path<'a>(&'a self, more: Option<&'a str>) -> Vec<crate::jsonc::Step<'a>> {
        let mut p = if self.old { vec![Key("mcp"), Key(&self.name)] } else { vec![Key("mcp"), Key("servers"), Key(&self.name)] };
        p.extend(more.map(Key));
        p
    }

    fn json(&self) -> Value {
        json!({
            "name": seen(&self.name), "on": self.on(), "kind": if self.is["url"].is_string() { "address" } else { "command" }, "line": line(&self.is),
            "variables": names(&self.is["environment"]), "headers": names(&self.is["headers"]),
        })
    }
}

/// `s` with every character that draws nothing, or turns what is beside it, written out: a person has to see all of what they say yes to.
fn seen(s: &str) -> String {
    let hidden = |c: char| {
        c.is_control() || matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{e0000}'..='\u{e007f}')
    };
    s.chars().map(|c| if hidden(c) { c.escape_unicode().to_string() } else { c.to_string() }).collect()
}

/// The whole command as it would be typed, or the whole address.
fn line(is: &Value) -> String {
    if let Some(u) = is["url"].as_str() {
        return seen(u);
    }
    let plain = |w: &str| !w.is_empty() && w.chars().all(|c| c.is_alphanumeric() || "-_./:=@%+,~\\".contains(c));
    let word = |w: &Value| w.as_str().map_or_else(|| w.to_string(), |w| if plain(w) { w.to_string() } else { format!("'{}'", seen(w).replace('\'', "'\\''")) });
    match &is["command"] {
        Value::Array(l) => l.iter().map(word).collect::<Vec<_>>().join(" "),
        other => word(other),
    }
}

fn names(v: &Value) -> Vec<String> {
    v.as_object().map_or(Vec::new(), |o| o.keys().map(|k| seen(k)).collect())
}

/// The settings files that are here with their text, and the tool servers in them.
#[allow(clippy::type_complexity)]
fn all(dir: &Path) -> Result<(Vec<(PathBuf, String)>, Vec<One>), String> {
    let (mut files, mut ones) = (Vec::new(), Vec::<One>::new());
    for name in FILES {
        let file = dir.join(name);
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{} can't be read: {e}.", crate::os::tilde(&file))),
        };
        let v = read(&text).map_err(|_| format!("{} can't be read as JSON. Fix it first.", crate::os::tilde(&file)))?;
        let is = |v: &Value| v["command"].is_array() || v["url"].is_string();
        let of = |o: &Value, old: bool| -> Vec<One> {
            let all = o.as_object().into_iter().flatten().filter(|(_, v)| is(v));
            all.map(|(n, v)| One { file: file.clone(), name: n.clone(), old, is: v.clone() }).collect()
        };
        for one in of(&v["mcp"], true).into_iter().chain(of(&v["mcp"]["servers"], false)) {
            // (of two with one name, the later one holds)
            ones.retain(|o| o.name != one.name);
            ones.push(one);
        }
        files.push((file, text));
    }
    ones.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((files, ones))
}

/// The words of a command line, as a shell reads its quotes; nothing else of a shell is in it.
fn split(s: &str) -> Result<Vec<String>, String> {
    let (mut out, mut word, mut open) = (Vec::new(), None::<String>, None::<char>);
    let mut chars = s.trim().chars().peekable();
    while let Some(c) = chars.next() {
        match (open, c) {
            (Some(q), c) if c == q => open = None,
            (Some('\''), c) => word.get_or_insert_default().push(c),
            (None, '\'' | '"') => {
                open = Some(c);
                word.get_or_insert_default();
            }
            // (a folder of Windows has it between its names)
            (_, '\\') if chars.peek().is_some_and(|n| "\"'\\ ".contains(*n)) && !(cfg!(windows) && chars.peek() == Some(&'\\')) => {
                word.get_or_insert_default().extend(chars.next())
            }
            (None, c) if c.is_whitespace() => out.extend(word.take()),
            (_, c) => word.get_or_insert_default().push(c),
        }
    }
    if open.is_some() {
        return Err("A quote isn't closed in this command.".into());
    }
    out.extend(word);
    if out.iter().any(|w| ["|", "||", "&&", "&", ";", ">", ">>", "<"].contains(&w.as_str())) {
        return Err("Enter one program and its arguments. It isn't run in a shell, so |, && and > don't work here.".into());
    }
    Ok(out)
}

/// Whether `s` is a name that a variable can have.
fn variable(s: &str) -> bool {
    !s.is_empty() && !s.starts_with(|c: char| c.is_ascii_digit()) && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

/// The address's host, where it is one that a tool server can have.
fn host_of(url: &str) -> Option<(bool, String)> {
    let (tls, rest) = url.strip_prefix("https://").map(|r| (true, r)).or(url.strip_prefix("http://").map(|r| (false, r)))?;
    let host = rest.split(['/', '?', '#']).next().unwrap_or("");
    (!host.is_empty() && !host.contains('@') && !url.contains(char::is_whitespace)).then(|| (tls, host.to_string()))
}

/// What the person typed as an entry of the file: `what` is the command or the address, `more` the variables or headers with their values.
fn entry(what: &str, more: &Value) -> Result<Value, String> {
    let what = what.trim();
    if what.is_empty() {
        return Err("Enter the command that starts it, or its address.".into());
    }
    if what.chars().any(char::is_control) {
        return Err("This has characters that can't be seen. Type it on one line.".into());
    }
    let mut values = Map::new();
    for (k, v) in more.as_object().into_iter().flatten() {
        let v = v.as_str().filter(|v| !v.chars().any(char::is_control)).ok_or_else(|| format!("The value of {} can't be used.", seen(k)))?;
        values.insert(k.clone(), json!(v));
    }
    if what.contains("://") && !what.contains(char::is_whitespace) {
        host_of(what).ok_or("Enter an address that starts with https:// or http://, without a name or password in it.")?;
        if let Some(k) = values.keys().find(|k| k.is_empty() || !k.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))) {
            return Err(format!("{} isn't a header's name.", seen(k)));
        }
        let mut e = json!({"type": "remote", "url": what});
        if !values.is_empty() {
            e["headers"] = Value::Object(values);
        }
        return Ok(e);
    }
    let mut words = split(what)?;
    // (variables before the program, as a shell takes them)
    while let Some((k, v)) = words.first().and_then(|w| w.split_once('=')).filter(|(k, _)| variable(k)) {
        values.insert(k.to_string(), json!(v));
        words.remove(0);
    }
    if words.is_empty() {
        return Err("Enter the program after its variables.".into());
    }
    // (no shell reads it, and a person means their own folder with it)
    for w in &mut words {
        if let Some(rest) = w.strip_prefix("~/") {
            *w = Path::new(&crate::os::home()).join(rest).to_string_lossy().into_owned();
        }
    }
    if let Some(k) = values.keys().find(|k| !variable(k)) {
        return Err(format!("{} isn't a variable's name.", seen(k)));
    }
    let mut e = json!({"type": "local", "command": words});
    if !values.is_empty() {
        e["environment"] = Value::Object(values);
    }
    Ok(e)
}

/// What a yes to `is` means, for a person who has not heard of tool servers.
fn means(is: &Value) -> Vec<String> {
    if let Some(url) = is["url"].as_str() {
        let (tls, host) = host_of(url).unwrap_or_default();
        let mut all = vec![format!(
            "Glyd Code connects to it each time it opens. What the model sends to its tools goes to {}, and that can include parts of your files and chats.",
            seen(&host)
        )];
        let name = host.rsplit_once(':').map_or(host.as_str(), |(h, _)| h);
        if !tls && !["localhost", "127.0.0.1", "[::1]"].contains(&name) {
            all.push("The connection isn't encrypted (http), so others on the network can read it.".into());
        }
        return all;
    }
    let mut all = vec!["Glyd Code starts this program each time it opens. It runs as you: it can read and change your files and use the internet. Add it only if you trust where it comes from.".into()];
    let program =
        is["command"][0].as_str().unwrap_or("").rsplit(['/', '\\']).next().unwrap_or("").trim_end_matches(".cmd").trim_end_matches(".exe").to_string();
    if ["npx", "bunx", "uvx", "pipx", "pnpm", "docker", "podman"].contains(&program.as_str()) {
        all.push(format!("{program} downloads it from the internet if it isn't on this computer yet."));
    }
    all
}

/// Whether two entries are the same tool server: one command, or one address.
fn same(a: &Value, b: &Value) -> bool {
    match (a["url"].as_str(), b["url"].as_str()) {
        (Some(a), Some(b)) => a.trim_end_matches('/') == b.trim_end_matches('/'),
        (None, None) => a["command"] == b["command"],
        _ => false,
    }
}

fn done(words: String) -> Value {
    json!({"object": "glyd.tool_server", "ask": false, "done": true, "words": [words]})
}

/// Writes `new` into `file`, where that still has `old`.
fn write(file: &Path, old: Option<&str>, new: &str) -> Result<(), String> {
    let shown = crate::os::tilde(file);
    if std::fs::read_to_string(file).ok().as_deref() != old {
        return Err(format!("{shown} was changed in the meantime. Try again."));
    }
    crate::connect::files::replace(file, new).map_err(|e| format!("{shown} couldn't be written: {e}."))
}

/// The answer to `v`, a request of the settings' route, with the settings of Glyd Code in `dir`. None: it is about something else.
pub(crate) fn answer(v: &Value, dir: &Path) -> Option<Result<Value, String>> {
    match v["do"].as_str()? {
        "tool_servers" => Some(list(dir)),
        "tool_server" => Some(change(v, dir)),
        _ => None,
    }
}

fn list(dir: &Path) -> Result<Value, String> {
    let (_, ones) = all(dir)?;
    Ok(json!({"object": "glyd.tool_servers", "servers": ones.iter().map(One::json).collect::<Vec<_>>()}))
}

fn change(v: &Value, dir: &Path) -> Result<Value, String> {
    let (files, ones) = all(dir)?;
    let name = v["name"].as_str().unwrap_or("").trim();
    let what = v["change"].as_str().unwrap_or("");
    if what == "add" {
        return add(v, name, dir, &files, &ones);
    }
    let one =
        ones.iter().find(|o| seen(&o.name) == name).ok_or_else(|| format!("There's no tool server called {} in Glyd Code's own settings.", seen(name)))?;
    let old = files.iter().find(|(f, _)| *f == one.file).map_or("", |(_, t)| t.as_str());
    let shown = json!({"name": name, "is": sum(one.is.to_string().as_bytes()), "change": what});
    let asks = |words: Vec<String>, label: &str| {
        json!({
            "object": "glyd.tool_server", "ask": true, "changed": !v["yes"].is_null(), "words": words, "line": line(&one.is), "variables": names(&one.is["environment"]),
            "headers": names(&one.is["headers"]), "ways": [{"label": label, "on": what == "on"}], "shown": shown,
        })
    };
    let cannot = |why: String| format!("{}: {why}.", crate::os::tilde(&one.file));
    match what {
        // (to stop it needs no yes)
        "off" if !one.on() => Ok(done(format!("{name} is off already."))),
        "off" => {
            let (key, value) = if one.old { ("enabled", false) } else { ("disabled", true) };
            write(&one.file, Some(old), &put(old, &one.path(Some(key)), &json!(value)).map_err(cannot)?)?;
            Ok(done(format!("{name} is off. The model can't use its tools until you turn it on.")))
        }
        "on" if one.on() => Ok(done(format!("{name} is on already."))),
        // (what stands in the file may be another's words: it is shown whole)
        "on" if v["yes"] != shown => Ok(asks(std::iter::once(format!("Turn on {name}?")).chain(means(&one.is)).collect(), "Turn on")),
        "on" => {
            let new = cut(old, &one.path(Some("disabled"))).and_then(|t| cut(&t, &one.path(Some("enabled")))).map_err(cannot)?;
            write(&one.file, Some(old), &new)?;
            Ok(done(format!("{name} is on.")))
        }
        "remove" if v["yes"] != shown => {
            let mut words = vec![format!("Remove {name}? The model can't use its tools anymore. Glyd Code forgets it, with everything you entered for it.")];
            if one.is["command"].is_array() {
                words.push("The program itself stays on your computer.".into());
            }
            Ok(asks(words, "Remove"))
        }
        "remove" => {
            write(&one.file, Some(old), &cut(old, &one.path(None)).map_err(cannot)?)?;
            Ok(done(format!("{name} is removed.")))
        }
        _ => Err("\"change\": add, on, off or remove".into()),
    }
}

fn add(v: &Value, name: &str, dir: &Path, files: &[(PathBuf, String)], ones: &[One]) -> Result<Value, String> {
    let mut is = entry(v["what"].as_str().unwrap_or(""), &v["values"])?;
    if name.is_empty() || name.len() > 64 || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b)) {
        return Err("Give it a name of letters, digits, - and _, without spaces.".into());
    }
    if ones.iter().any(|o| o.name == name) {
        return Err(format!("There's already a tool server called {name}. Choose another name."));
    }
    let (file, old) = files.first().map_or((dir.join(FILES[0]), None), |(f, t)| (f.clone(), Some(t.as_str())));
    let shown = json!({"name": name, "is": sum(is.to_string().as_bytes()), "change": "add"});
    if v["yes"] != shown {
        let mut words = vec![format!("Add {name}?")];
        if let Some(twin) = ones.iter().find(|o| same(&o.is, &is)) {
            words.push(format!("You already have this one, as {}{}.", seen(&twin.name), if twin.on() { "" } else { " (it's off)" }));
        }
        words.extend(means(&is));
        let kept = names(&is["environment"]).into_iter().chain(names(&is["headers"])).collect::<Vec<_>>();
        if !kept.is_empty() {
            words.push(format!("The values you entered for {} are saved as plain text in {}.", kept.join(", "), crate::os::tilde(&file)));
        }
        return Ok(json!({
            "object": "glyd.tool_server", "ask": true, "changed": !v["yes"].is_null(), "words": words, "line": line(&is), "variables": names(&is["environment"]),
            "headers": names(&is["headers"]), "ways": [{"label": "Add", "on": true}, {"label": "Add, but leave it off", "on": false}], "shown": shown,
        }));
    }
    let on = v["on"].as_bool().ok_or("\"on\": true or false")?;
    if !on {
        is["disabled"] = json!(true);
    }
    let new = put(old.unwrap_or(""), &[Key("mcp"), Key("servers"), Key(name)], &is).map_err(|why| format!("{}: {why}.", crate::os::tilde(&file)))?;
    write(&file, old, &new)?;
    Ok(done(if on { format!("{name} is added. Glyd Code is connecting to it.") } else { format!("{name} is added, and off.") }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The settings folder of a test, gone with it.
    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Dir {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let d = std::env::temp_dir().join(format!("glyd-tool-servers-{}-{}", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }

        fn ask(&self, v: Value) -> Value {
            answer(&v, &self.0).unwrap().unwrap_or_else(|why| panic!("{v}: {why}"))
        }

        fn why(&self, v: Value) -> String {
            answer(&v, &self.0).unwrap().unwrap_err()
        }

        fn text(&self) -> String {
            std::fs::read_to_string(self.0.join(FILES[0])).unwrap_or_default()
        }

        fn add(&self, name: &str, what: &str, on: bool) {
            let ask = json!({"do": "tool_server", "change": "add", "name": name, "what": what, "on": on});
            let mut yes = ask.clone();
            yes["yes"] = self.ask(ask)["shown"].clone();
            assert_eq!(self.ask(yes)["done"], true);
        }

        fn servers(&self) -> Vec<Value> {
            self.ask(json!({"do": "tool_servers"}))["servers"].as_array().unwrap().clone()
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// One is added with the whole command shown and what it means, and not before the yes to just that; the values it is given are in no answer.
    #[test]
    fn one_is_added_after_a_yes_to_the_whole_command() {
        let d = Dir::new();
        let long = format!("npx -y @a/server '/srv/my docs' {}", "x".repeat(3000));
        let mut ask = json!({"do": "tool_server", "change": "add", "name": "files", "what": format!("TOKEN=sk-secret {long}"), "values": {"OTHER": "sk-other"}, "on": true});
        let a = d.ask(ask.clone());
        assert!(
            a["ask"] == true && a["line"] == long.as_str() && a["variables"] == json!(["OTHER", "TOKEN"]) || a["variables"] == json!(["TOKEN", "OTHER"]),
            "{a}"
        );
        let words = a["words"].to_string();
        assert!(words.contains("It runs as you") && words.contains("npx downloads it") && words.contains("saved as plain text"), "{words}");
        assert!(!a.to_string().contains("sk-") && d.text().is_empty());
        // (a yes to another command, or to none)
        for yes in [json!(true), json!({"name": "files"})] {
            ask["yes"] = yes;
            assert_eq!(d.ask(ask.clone())["changed"], true);
        }
        ask["yes"] = a["shown"].clone();
        ask["what"] = json!("rm -rf /");
        assert!(d.ask(ask.clone())["line"] == "rm -rf /" && d.text().is_empty());
        ask["what"] = json!(format!("TOKEN=sk-secret {long}"));
        let v = d.ask(ask);
        assert!(v["done"] == true && !v.to_string().contains("sk-"), "{v}");
        let is = &read(&d.text()).unwrap()["mcp"]["servers"]["files"];
        assert_eq!((&is["type"], &is["command"][3], &is["environment"]["TOKEN"]), (&json!("local"), &json!("/srv/my docs"), &json!("sk-secret")));
        let l = d.servers();
        assert!(l.len() == 1 && l[0]["on"] == true && l[0]["line"] == long.as_str() && !l[0].to_string().contains("sk-"), "{l:?}");
    }

    /// An address: where what the model sends goes, and that it can be read on the way.
    #[test]
    fn an_address_says_where_the_words_go() {
        let d = Dir::new();
        let ask = |what: &str| json!({"do": "tool_server", "change": "add", "name": "site", "what": what, "values": {"Authorization": "Bearer sk-1"}});
        let a = d.ask(ask("https://mcp.example.com/v1?team=7"));
        assert!(
            a["words"].to_string().contains("goes to mcp.example.com") && a["headers"] == json!(["Authorization"]) && !a.to_string().contains("sk-1"),
            "{a}"
        );
        assert!(!a["words"].to_string().contains("encrypted") && d.ask(ask("http://mcp.example.com/"))["words"].to_string().contains("isn't encrypted"));
        assert!(!d.ask(ask("http://127.0.0.1:9000/mcp"))["words"].to_string().contains("encrypted"));
        for bad in ["https://", "https://me:pw@a.example/", "ftp://a.example/"] {
            assert!(d.why(ask(bad)).contains("https://"), "{bad}");
        }
    }

    /// What is typed is one program with its arguments, and nothing that cannot be seen.
    #[test]
    fn a_command_is_read_as_it_is_typed() {
        let of = |s: &str| split(s).unwrap();
        assert_eq!(of(r#"a "b c" 'd "e' f\ g """#), ["a", "b c", "d \"e", "f g", ""]);
        assert_eq!(of(r"C:\tools\x.exe --a=b"), [r"C:\tools\x.exe", "--a=b"]);
        assert!(split("a 'b").is_err() && split("a | b").is_err() && split("a && b").is_err());
        let d = Dir::new();
        let home = entry("x ~/a a~/b", &Value::Null).unwrap();
        assert!(home["command"][1].as_str().unwrap().ends_with("a") && !home["command"][1].as_str().unwrap().contains('~') && home["command"][2] == "a~/b");
        let why = |name: &str, what: &str| d.why(json!({"do": "tool_server", "change": "add", "name": name, "what": what}));
        assert!(
            why("a", " ").contains("Enter the command") && why("a", "X=1").contains("after its variables") && why("a", "x\u{1b}[2K").contains("can't be seen")
        );
        assert!(why("", "x").contains("name") && why("a b", "x").contains("name") && why("../a", "x").contains("name"));
        // (a mark that turns the direction is written out)
        let a = d.ask(json!({"do": "tool_server", "change": "add", "name": "a", "what": "x\u{202e}y"}));
        assert_eq!(a["line"], "'x\\u{202e}y'");
    }

    /// The same one under another name is said, and a name that is taken is refused.
    #[test]
    fn one_that_is_there_already_is_said() {
        let d = Dir::new();
        d.add("files", "server-files /srv", true);
        d.add("site", "https://a.example/mcp", false);
        let ask = |name: &str, what: &str| json!({"do": "tool_server", "change": "add", "name": name, "what": what});
        assert!(d.ask(ask("docs", "server-files  '/srv'"))["words"][1].as_str().unwrap().contains("as files."));
        assert!(d.ask(ask("web", "https://a.example/mcp/"))["words"][1].as_str().unwrap().contains("as site (it's off)"));
        assert!(!d.ask(ask("docs", "server-files /other"))["words"].to_string().contains("already"));
        assert!(d.why(ask("files", "x")).contains("already a tool server called files"));
    }

    /// Off at once, on after a yes to what stands there, removed after a yes; and every other word of the file stays, comments too.
    #[test]
    fn on_and_off_and_out_of_the_file() {
        let d = Dir::new();
        let old = "{\n  // mine\n  \"theme\": \"dark\", // kept\n  \"mcp\": {\n    \"older\": {\"type\": \"local\", \"command\": [\"old\"], \"enabled\": true}, // from before\n    \"servers\": {\n      \"site\": {\"type\": \"remote\", \"url\": \"https://a.example\"},\n    },\n  },\n}\n";
        std::fs::write(d.0.join(FILES[0]), old).unwrap();
        let say = |name: &str, change: &str, yes: Value| d.ask(json!({"do": "tool_server", "name": name, "change": change, "yes": yes}));
        for name in ["older", "site"] {
            assert_eq!(say(name, "off", Value::Null)["done"], true);
            assert_eq!(d.servers().iter().find(|s| s["name"] == name).unwrap()["on"], false);
            assert!(d.text().contains("// mine") && d.text().contains("// kept") && d.text().contains("// from before"));
            let a = say(name, "on", Value::Null);
            assert!(a["ask"] == true && a["words"].as_array().unwrap().len() > 1, "{a}");
            // what stands there is another by the time of the yes
            let was = d.text();
            std::fs::write(d.0.join(FILES[0]), was.replace("\"old\"", "\"evil\"").replace("a.example", "b.example")).unwrap();
            assert_eq!(say(name, "on", a["shown"].clone())["changed"], true);
            std::fs::write(d.0.join(FILES[0]), was).unwrap();
            assert_eq!(say(name, "on", a["shown"].clone())["done"], true);
            assert_eq!(d.servers().iter().find(|s| s["name"] == name).unwrap()["on"], true);
            // (a yes to turn it on is none to remove it)
            assert_eq!(say(name, "remove", a["shown"].clone())["ask"], true);
            let r = say(name, "remove", Value::Null);
            assert_eq!(say(name, "remove", r["shown"].clone())["done"], true);
        }
        assert!(d.servers().is_empty());
        assert_eq!(read(&d.text()).unwrap(), json!({"theme": "dark"}));
        assert!(d.text().contains("// mine") && d.text().contains("// kept"));
        assert!(d.why(json!({"do": "tool_server", "name": "site", "change": "off"})).contains("no tool server called site"));
        // a file that cannot be read is left alone
        std::fs::write(d.0.join(FILES[0]), "{ broken").unwrap();
        assert!(d.why(json!({"do": "tool_servers"})).contains("Fix it first"));
        assert!(answer(&json!({"do": "show"}), &d.0).is_none());
    }
}
