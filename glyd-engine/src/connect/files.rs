//! `glyd connect TOOL --write`: the settings of a tool put into the tool's own file, where a person would put them. A tool that reads a file beside the
//! person's own gets one of Glyd's (Codex a profile, Goose a provider); in a file that is there already, Glyd's entry is added or renewed and every other
//! word of it stays as it is, comments and order too; a default the person has chosen is theirs. The change is shown, the file as it was is kept beside it, and no
//! key is ever in it, only the name of the variable that has one.

use super::Found;
use crate::backend::sha256_of as sum;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// The variable that has the server's key.
pub(super) const KEY: &str = "GLYD_API_KEY";

/// The name Glyd has in a tool's list of providers.
const NAME: &str = "Glyd (this computer)";

/// The tools whose file `--write` writes.
pub const WRITES: &[&str] = &["codex", "opencode", "kilo", "pi", "qwen-code", "goose", "continue", "hermes"];

/// What `--write` does for a tool.
#[derive(Debug, PartialEq)]
pub struct Plan {
    /// The tool's file.
    pub path: PathBuf,
    /// Its text as it is; none where there is no file.
    pub old: Option<String>,
    /// Its text with Glyd in it.
    pub text: String,
    /// What starts the tool on Glyd's model.
    pub start: String,
}

/// A place in a JSON file: a member by its name, or the one element of a list whose member has a value.
#[derive(Clone, Copy)]
enum Step<'a> {
    Key(&'a str),
    With(&'a str, &'a str),
}
use Step::{Key, With};

/// The folder that `var` names, where it is set, else `or` in the home folder.
fn folder(home: &Path, var: &str, or: &str) -> PathBuf {
    std::env::var_os(var).filter(|v| !v.is_empty()).map_or_else(|| or.split('/').fold(home.to_path_buf(), |p, w| p.join(w)), PathBuf::from)
}

/// The file of `tool` that `--write` writes.
pub fn path_of(tool: &str, home: &Path) -> Option<PathBuf> {
    let config = || folder(home, "XDG_CONFIG_HOME", ".config");
    // (OpenCode and its kin read NAME.jsonc too: the one that is there is the person's)
    let either = |dir: PathBuf, name: &str| {
        let c = dir.join(format!("{name}.jsonc"));
        if c.exists() {
            c
        } else {
            dir.join(format!("{name}.json"))
        }
    };
    Some(match tool {
        "codex" => folder(home, "CODEX_HOME", ".codex").join("glyd.config.toml"),
        "opencode" => either(config().join("opencode"), "opencode"),
        "kilo" => either(config().join("kilo"), "kilo"),
        "pi" => folder(home, "PI_CODING_AGENT_DIR", ".pi/agent").join("models.json"),
        "qwen-code" => home.join(".qwen").join("settings.json"),
        // (Goose keeps its settings where Windows keeps a program's)
        "goose" if cfg!(windows) => {
            folder(home, "APPDATA", "AppData/Roaming").join("Block").join("goose").join("config").join("custom_providers").join("glyd.json")
        }
        "goose" => config().join("goose").join("custom_providers").join("glyd.json"),
        "continue" => home.join(".continue").join("config.yaml"),
        "hermes" => folder(home, "HERMES_HOME", ".hermes").join("config.yaml"),
        _ => return None,
    })
}

/// The text of `tool`'s file with Glyd in it, over `old`, what the file has now ("" where there is none), and what starts the tool on Glyd's model. `key`: the
/// server has a key. Err: why the file is left as it is, in words.
pub fn text_of(tool: &str, old: &str, f: &Found, key: bool) -> Result<(String, String), String> {
    let base = f.base();
    let window = f.window.unwrap_or(32_768);
    let room = crate::code::reply_share(window);
    let model = f.model.as_str();
    let named = format!("glyd/{model}");
    // (a default model that the person has chosen stays theirs)
    let free = |v: &Value| v.get("model").is_none_or(|m| m.as_str().is_some_and(|m| m.starts_with("glyd/")));
    match tool {
        "codex" => {
            // (a file of Glyd's own, which Codex lays over the person's where it is told to: `--profile glyd`)
            let mut t = format!("# Written by `glyd connect codex --write`: codex --profile glyd\nmodel = {}\nmodel_provider = \"glyd\"\n", quoted(model));
            t += &format!("model_context_window = {window}\nweb_search = \"disabled\"\n\n[model_providers.glyd]\nname = {}\n", quoted(NAME));
            t += &format!("base_url = {}\nwire_api = \"responses\"\n", quoted(&format!("{base}/v1")));
            if key {
                t += &format!("env_key = \"{KEY}\"\n");
            }
            Ok((t, "codex --profile glyd".into()))
        }
        "opencode" => {
            let given = crate::code::Given { name: model, base: &base, window, images: false, thinks: None, key: key.then_some(KEY), room: None };
            let ours = crate::code::settings(&given);
            let mut t = put(old, &[Key("providers"), Key("glyd")], &ours["providers"]["glyd"])?;
            if free(&read(old)?) {
                t = put(&t, &[Key("model")], &json!(named))?;
            }
            Ok((t, format!("opencode --model {named}")))
        }
        "kilo" => {
            let mut to = json!({"baseURL": format!("{base}/v1")});
            to["apiKey"] = json!(if key { format!("{{env:{KEY}}}") } else { "none".into() });
            let one = json!({"name": model, "limit": {"context": window, "output": room}});
            let ours = json!({"npm": "@ai-sdk/openai-compatible", "name": NAME, "options": to, "models": {(model): one}});
            let mut t = put(old, &[Key("provider"), Key("glyd")], &ours)?;
            if free(&read(old)?) {
                t = put(&t, &[Key("model")], &json!(named))?;
            }
            Ok((t, format!("kilo --model {named}")))
        }
        "pi" => {
            let k = if key { format!("${KEY}") } else { "none".into() };
            let one = json!({"id": model, "name": model, "contextWindow": window, "maxTokens": room});
            let ours = json!({"baseUrl": format!("{base}/v1"), "api": "openai-completions", "apiKey": k, "models": [one]});
            Ok((put(old, &[Key("providers"), Key("glyd")], &ours)?, format!("pi --provider glyd --model {model}")))
        }
        "qwen-code" => {
            let was = read(old)?;
            let ours = json!({"id": model, "name": NAME, "baseUrl": format!("{base}/v1"), "envKey": KEY, "generationConfig": {"contextWindowSize": window}});
            let mut t = put(old, &[Key("modelProviders"), Key("openai"), With("name", NAME)], &ours)?;
            // (the model of an earlier `--write` is Glyd's too, by the list it is in)
            let listed = |m: &Value| {
                let l = was.pointer("/modelProviders/openai").and_then(Value::as_array);
                l.is_some_and(|l| l.iter().any(|x| x["id"] == *m && x["name"] == NAME))
            };
            if was.pointer("/security/auth/selectedType").is_none_or(|k| k == "openai") && was.pointer("/model/name").is_none_or(listed) {
                t = put(&t, &[Key("security"), Key("auth"), Key("selectedType")], &json!("openai"))?;
                t = put(&t, &[Key("model"), Key("name")], &json!(model))?;
            }
            let var = if key { String::new() } else { format!("{KEY}=none ") };
            Ok((t, format!("{var}qwen --auth-type openai --model {model}")))
        }
        "goose" => {
            let ours = json!({
                "name": "glyd", "engine": "openai", "display_name": NAME, "description": "The model that Glyd runs on this computer",
                "api_key_env": if key { KEY } else { "" }, "requires_auth": key, "base_url": format!("{base}/v1/chat/completions"),
                "models": [{"name": model, "context_limit": window}], "supports_streaming": true,
            });
            Ok((pretty(&ours, 0) + "\n", format!("GOOSE_PROVIDER=glyd GOOSE_MODEL={model} goose session")))
        }
        // (YAML is not edited here: a file that is there is the person's to change, with the lines that `glyd connect TOOL` prints)
        "continue" | "hermes" if !old.trim().is_empty() && !old.starts_with(OURS) => {
            Err(format!("it has settings of yours, and Glyd does not change a YAML file: glyd connect {tool} prints the lines to add"))
        }
        "continue" | "hermes" if key => Err(format!(
            "the key would have to stand in it, and Glyd writes none into a file: glyd connect {tool} prints the lines, with the place for the key"
        )),
        "continue" => Ok((format!("{OURS} continue --write`\n{}", continue_yaml(f, "none")), "cn".into())),
        "hermes" => Ok((format!("{OURS} hermes --write`\n{}", hermes_yaml(f, "none")), "hermes".into())),
        _ => Err(format!("glyd connect {tool} prints what it needs; --write has the file of {}", WRITES.join(", "))),
    }
}

/// What a tool's file has of Glyd: the server's address, the model, and the context the tool takes it for.
#[derive(Debug, PartialEq)]
pub struct Entry {
    pub base: String,
    pub model: String,
    pub window: Option<usize>,
}

/// The entry that `text_of` put into `old`. None: there is none, or it is no longer one that can be read.
pub fn entry(tool: &str, old: &str) -> Option<Entry> {
    let words = |v: &Value| v.as_str().map(str::to_string);
    let size = |v: &Value| v.as_u64().map(|n| n as usize);
    let of = |base: Option<String>, model: Option<String>, window: Option<usize>| {
        let base = base?;
        let base = base.strip_suffix("/v1/chat/completions").or(base.strip_suffix("/v1")).unwrap_or(&base).to_string();
        Some(Entry { base, model: model?, window })
    };
    // (providers that name their models as members of an object: Glyd's has one)
    let first = |v: &Value| v.as_object().and_then(|o| o.iter().next().map(|(k, v)| (k.clone(), size(&v["limit"]["context"]))));
    match tool {
        "codex" => {
            let v: Value = toml::from_str::<toml::Table>(old).ok().and_then(|t| serde_json::to_value(t).ok())?;
            of(words(&v["model_providers"]["glyd"]["base_url"]), words(&v["model"]), size(&v["model_context_window"]))
        }
        "opencode" => {
            let v = &read(old).ok()?["providers"]["glyd"];
            let (model, window) = first(&v["models"])?;
            of(words(&v["settings"]["baseURL"]), Some(model), window)
        }
        "kilo" => {
            let v = &read(old).ok()?["provider"]["glyd"];
            let (model, window) = first(&v["models"])?;
            of(words(&v["options"]["baseURL"]), Some(model), window)
        }
        "pi" => {
            let v = &read(old).ok()?["providers"]["glyd"];
            of(words(&v["baseUrl"]), words(&v["models"][0]["id"]), size(&v["models"][0]["contextWindow"]))
        }
        "qwen-code" => {
            let v = read(old).ok()?;
            let one = v.pointer("/modelProviders/openai")?.as_array()?.iter().find(|x| x["name"] == NAME)?;
            of(words(&one["baseUrl"]), words(&one["id"]), size(&one["generationConfig"]["contextWindowSize"]))
        }
        "goose" => {
            let v = read(old).ok()?;
            of(words(&v["base_url"]), words(&v["models"][0]["name"]), size(&v["models"][0]["context_limit"]))
        }
        "continue" | "hermes" if old.starts_with(OURS) => {
            let after = |key: &str| old.lines().find_map(|l| l.trim_start().strip_prefix(key).map(|v| v.trim().to_string())).filter(|v| !v.is_empty());
            let (base, model) = if tool == "hermes" { ("base_url:", "default:") } else { ("apiBase:", "model:") };
            of(after(base), after(model), after("context_length:").and_then(|n| n.parse().ok()))
        }
        _ => None,
    }
}

/// `old`, the file of `tool`, without what Glyd put into it. `None`: all of it is Glyd's, and it goes. Err: nothing of Glyd's is in it, or it cannot be taken out.
pub fn without(tool: &str, old: &str) -> Result<Option<String>, String> {
    let e = entry(tool, old).ok_or("nothing in it was put there by Glyd")?;
    if ["codex", "goose", "continue", "hermes"].contains(&tool) {
        return Ok(None);
    }
    let v = read(old)?;
    let list = if tool == "kilo" { "provider" } else { "providers" };
    let mut t = match tool {
        "qwen-code" => cut(old, &[Key("modelProviders"), Key("openai"), With("name", NAME)])?,
        _ => cut(old, &[Key(list), Key("glyd")])?,
    };
    // (the default model, where it is Glyd's)
    if v["model"].as_str().is_some_and(|m| m.starts_with("glyd/")) {
        t = cut(&t, &[Key("model")])?;
    }
    if tool == "qwen-code" && v.pointer("/model/name").is_some_and(|m| *m == e.model) {
        t = cut(&t, &[Key("model"), Key("name")])?;
        // (and the kind of sign-in that this model needed, where no other is left that does)
        if read(&t)?.pointer("/modelProviders/openai").is_none() {
            t = cut(&t, &[Key("security"), Key("auth"), Key("selectedType")])?;
        }
    }
    Ok(Some(t))
}

/// The first words of a YAML file that is all Glyd's.
const OURS: &str = "# Written by `glyd connect";

/// Continue's `config.yaml` with the server's model as its one model.
pub fn continue_yaml(f: &Found, key: &str) -> String {
    let (base, model) = (f.base(), f.named());
    format!(
        "name: Glyd\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: Glyd\n    provider: openai\n    model: {model}\n    apiBase: {base}/v1\n    apiKey: {key}\n    roles: [chat, edit, apply]\n    capabilities: [tool_use]\n  - name: Glyd autocomplete\n    provider: ollama\n    model: {model}\n    apiBase: {base}\n    roles: [autocomplete]\n"
    )
}

/// Hermes Agent's `config.yaml` with the server as its provider.
pub fn hermes_yaml(f: &Found, key: &str) -> String {
    let window = f.window.unwrap_or(65_536);
    format!(
        "model:\n  provider: custom\n  default: {}\n  base_url: {}/v1\n  api_key: {key}\n  context_length: {window}\n  max_tokens: {}\n",
        f.named(),
        f.base(),
        crate::code::reply_share(window)
    )
}

/// `s` as a TOML string (a JSON string is one: the same quotes, the same escapes).
fn quoted(s: &str) -> String {
    json!(s).to_string()
}

// ---- JSON as people write it: with comments, commas after the last member, and an order of their own --------------------------------------------------------

/// The members of an object or the elements of a list, each as (its key, where its value begins and ends), and where the bracket that closes it is.
struct Inside {
    parts: Vec<(String, usize, usize)>,
    end: usize,
}

/// The next place at or after `i` that is neither white space nor a comment.
fn next(b: &[u8], mut i: usize) -> usize {
    loop {
        match b.get(i) {
            Some(b' ' | b'\t' | b'\r' | b'\n') => i += 1,
            Some(b'/') if b.get(i + 1) == Some(&b'/') => i = b[i..].iter().position(|c| *c == b'\n').map_or(b.len(), |n| i + n),
            Some(b'/') if b.get(i + 1) == Some(&b'*') => i = b[i + 2..].windows(2).position(|w| w == b"*/").map_or(b.len(), |n| i + n + 4),
            _ => return i,
        }
    }
}

/// Where the value that begins at `i` ends.
fn end_of(b: &[u8], i: usize) -> Option<usize> {
    match b.get(i)? {
        b'"' => {
            let mut j = i + 1;
            while *b.get(j)? != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            Some(j + 1)
        }
        b'{' | b'[' => inside(b, i).map(|x| x.end + 1),
        _ => Some(b[i..].iter().position(|c| b",]}/ \t\r\n".contains(c)).map_or(b.len(), |n| i + n)).filter(|e| *e > i),
    }
}

/// What the object or list that begins at `i` holds. `None`: it is not one, or it is broken.
fn inside(b: &[u8], i: usize) -> Option<Inside> {
    let close = match b.get(i)? {
        b'{' => b'}',
        b'[' => b']',
        _ => return None,
    };
    let (mut parts, mut j) = (Vec::new(), next(b, i + 1));
    while *b.get(j)? != close {
        let mut key = String::new();
        if close == b'}' {
            let e = end_of(b, j).filter(|_| b[j] == b'"')?;
            key = serde_json::from_slice(&b[j..e]).ok()?;
            j = next(b, e);
            if *b.get(j)? != b':' {
                return None;
            }
            j = next(b, j + 1);
        }
        let e = end_of(b, j)?;
        parts.push((key, j, e));
        j = next(b, e);
        match b.get(j)? {
            b',' => j = next(b, j + 1),
            c if *c == close => {}
            _ => return None,
        }
    }
    Some(Inside { parts, end: j })
}

/// `text` read as JSON with comments and commas after the last member; nothing at all is an empty object.
fn read(text: &str) -> Result<Value, String> {
    fn value(b: &[u8], i: usize) -> Option<Value> {
        match b.get(i)? {
            b'{' => inside(b, i)?.parts.into_iter().map(|(k, at, _)| Some((k, value(b, at)?))).collect::<Option<serde_json::Map<_, _>>>().map(Value::Object),
            b'[' => inside(b, i)?.parts.into_iter().map(|(_, at, _)| value(b, at)).collect::<Option<Vec<_>>>().map(Value::Array),
            _ => serde_json::from_slice(&b[i..end_of(b, i)?]).ok(),
        }
    }
    let b = text.trim_start_matches('\u{feff}').as_bytes();
    let i = next(b, 0);
    if i >= b.len() {
        return Ok(json!({}));
    }
    let whole = end_of(b, i).is_some_and(|e| next(b, e) >= b.len());
    value(b, i).filter(|v| whole && v.is_object()).ok_or_else(|| "it cannot be read as JSON: mend it first".to_string())
}

/// `v` as indented JSON whose first line stands `depth` steps in.
fn pretty(v: &Value, depth: usize) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default().replace('\n', &format!("\n{}", "  ".repeat(depth)))
}

/// Whether the part of an object or a list with this key, whose value begins at `s`, is the one that `step` means.
fn is_at(b: &[u8], step: &Step, key: &str, s: usize) -> bool {
    match step {
        Key(name) => key == *name,
        With(name, is) => {
            inside(b, s).is_some_and(|o| o.parts.iter().any(|(n, s, e)| n == name && serde_json::from_slice::<Value>(&b[*s..*e]).ok() == Some(json!(is))))
        }
    }
}

/// `text` with `value` at `path`: what is there is replaced, what is not is added as the last of its place, and all the rest stays letter for letter. The result
/// is read again and compared with the change made to the values themselves: a text that does not come out as that is not given back.
fn put(text: &str, path: &[Step], value: &Value) -> Result<String, String> {
    let mut want = read(text)?;
    set(&mut want, path, value)?;
    let mut out = if next(text.as_bytes(), 0) >= text.len() { format!("{text}{{}}\n") } else { text.to_string() };
    let (mut at, mut k) = (next(out.trim_start_matches('\u{feff}').as_bytes(), 0) + if out.starts_with('\u{feff}') { 3 } else { 0 }, 0);
    let broken = || "it cannot be read as JSON: mend it first".to_string();
    let (from, to, new) = loop {
        let b = out.as_bytes();
        let here = inside(b, at).ok_or_else(broken)?;
        let found = here.parts.iter().find(|(key, s, _)| is_at(b, &path[k], key, *s));
        match found {
            Some((_, s, e)) if k + 1 == path.len() => break (*s, *e, pretty(value, k + 1)),
            Some((_, s, _)) => (at, k) = (*s, k + 1),
            None => {
                // (the rest of the path is new: its members around the value)
                let rest = path[k + 1..].iter().rev().fold(value.clone(), |v, s| match s {
                    Key(name) => json!({(*name): v}),
                    With(..) => json!([v]),
                });
                let word = match path[k] {
                    Key(name) => format!("{}: {}", json!(name), pretty(&rest, k + 1)),
                    With(..) => pretty(&rest, k + 1),
                };
                let (inner, outer) = ("  ".repeat(k + 1), "  ".repeat(k));
                break match here.parts.last() {
                    None => (at + 1, here.end, format!("\n{inner}{word}\n{outer}")),
                    Some((_, _, e)) => {
                        // (after a comma that is there already, else with one; and after what the person says of the member before it on its line)
                        let c = next(b, *e);
                        let (comma, after) = if b[c] == b',' { ("", c + 1) } else { (",", *e) };
                        let line = b[after..here.end].iter().position(|c| b"\r\n".contains(c)).map(|n| after + n);
                        let to = line.filter(|l| next(b, after) >= *l).unwrap_or(after);
                        (*e, to, format!("{}{comma}{}\n{inner}{word}", &out[*e..after], &out[after..to]))
                    }
                };
            }
        }
    };
    out.replace_range(from..to, &new);
    match read(&out) {
        Ok(got) if got == want => Ok(out),
        _ => Err("Glyd's lines cannot be put into it as it is written".into()),
    }
}

/// `text` without what is at `path`, and without the objects and lists around it that hold nothing then; all the rest stays letter for letter. Where nothing is there, `text`.
/// The result is read again and compared, as `put`'s is.
fn cut(text: &str, path: &[Step]) -> Result<String, String> {
    let broken = || "it cannot be read as JSON: mend it first".to_string();
    let mut want = read(text)?;
    let depth = unset(&mut want, path);
    if depth == 0 {
        return Ok(text.to_string());
    }
    let mut out = text.to_string();
    let b = text.as_bytes();
    let mut at = next(text.trim_start_matches('\u{feff}').as_bytes(), 0) + if text.starts_with('\u{feff}') { 3 } else { 0 };
    for (k, step) in path[..depth].iter().enumerate() {
        let here = inside(b, at).ok_or_else(broken)?;
        let i = here.parts.iter().position(|(key, s, _)| is_at(b, step, key, *s)).ok_or_else(broken)?;
        let (_, s, e) = here.parts[i];
        if k + 1 < depth {
            at = s;
            continue;
        }
        // (from its key: after the comma before it, or after the bracket)
        let before = i.checked_sub(1).map(|j| here.parts[j].2);
        let comma = before.map(|e| next(b, e));
        let from = next(b, comma.map_or(at, |c| c) + 1);
        let after = next(b, e);
        let (mut from, mut to) = match (b[after] == b',', comma) {
            (true, _) => (from, after + 1),
            // (the last one: the comma before it goes too, where it is all there is between the two)
            (false, Some(c)) if text[c + 1..from].trim().is_empty() => (c, e),
            (false, _) => (from, e),
        };
        // (its line goes with it where nothing else is on it)
        let line = text[..from].rfind('\n').map_or(0, |n| n + 1);
        let end = text[to..].find('\n').map_or(text.len(), |n| to + n + 1);
        if text[line..from].trim().is_empty() && text[to..end].trim().is_empty() && b[from] != b',' {
            (from, to) = (line, end);
        }
        out.replace_range(from..to, "");
    }
    match read(&out) {
        Ok(got) if got == want => Ok(out),
        _ => Err("Glyd's lines cannot be taken out of it as it is written".into()),
    }
}

/// `cut` on the values themselves: how much of `path` it is whose last step goes. 0: nothing is there.
fn unset(v: &mut Value, path: &[Step]) -> usize {
    let Some((step, rest)) = path.split_first() else { return 0 };
    let below = |v: &mut Value| if rest.is_empty() { 0 } else { unset(v, rest) };
    // (what is above goes too where it held nothing else)
    let empty = |v: &Value| v.as_object().is_some_and(|o| o.is_empty()) || v.as_array().is_some_and(|l| l.is_empty());
    match step {
        Key(name) => {
            let Some(one) = v.get_mut(*name) else { return 0 };
            let n = below(one);
            if !rest.is_empty() && !(n == 1 && empty(one)) {
                return if n == 0 { 0 } else { n + 1 };
            }
            v.as_object_mut().and_then(|o| o.remove(*name));
        }
        With(name, is) => {
            let Some(l) = v.as_array_mut() else { return 0 };
            let Some(i) = l.iter().position(|x| x[*name] == *is) else { return 0 };
            let n = below(&mut l[i]);
            if !rest.is_empty() && !(n == 1 && empty(&l[i])) {
                return if n == 0 { 0 } else { n + 1 };
            }
            l.remove(i);
        }
    }
    1
}

/// `put` on the values themselves.
fn set(v: &mut Value, path: &[Step], value: &Value) -> Result<(), String> {
    let Some(step) = path.first() else {
        *v = value.clone();
        return Ok(());
    };
    match step {
        Key(name) => {
            let o = v.as_object_mut().ok_or_else(|| format!("what holds \"{name}\" in it is not an object"))?;
            set(o.entry(*name).or_insert(if matches!(path.get(1), Some(With(..))) { json!([]) } else { json!({}) }), &path[1..], value)
        }
        With(name, is) => {
            let l = v.as_array_mut().ok_or("a list was expected in it, and something else is there")?;
            match l.iter().position(|x| x[*name] == *is) {
                Some(i) => set(&mut l[i], &path[1..], value),
                None => {
                    l.push(json!({}));
                    set(l.last_mut().expect("just pushed"), &path[1..], value)
                }
            }
        }
    }
}

// ---- the file on the disk -----------------------------------------------------------------------------------------------------------------------------------

/// What `--write` does for `tool` with the files as they are now. Err: why it does nothing.
pub fn plan(tool: &str, f: &Found, key: bool, home: &Path) -> Result<Plan, String> {
    if home.as_os_str().is_empty() {
        return Err("no home folder is known here (HOME is not set)".into());
    }
    let path = path_of(tool, home).ok_or_else(|| text_of(tool, "", f, key).err().unwrap_or_default())?;
    let old = match std::fs::read_to_string(&path) {
        Ok(t) => Some(t),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("{}: {e}", crate::os::tilde(&path))),
    };
    let new = text_of(tool, old.as_deref().unwrap_or(""), f, key);
    let (text, start) = new.map_err(|e| format!("{} is left as it is: {e}", crate::os::tilde(&path)))?;
    Ok(Plan { path, old, text, start })
}

/// The lines of `new` that `old` has not and those of `old` that `new` has not, marked `+` and `-`, between what the two begin and end with.
pub fn change(old: &str, new: &str) -> String {
    let (a, b): (Vec<&str>, Vec<&str>) = (old.lines().collect(), new.lines().collect());
    let head = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let tail = a[head..].iter().rev().zip(b[head..].iter().rev()).take_while(|(x, y)| x == y).count();
    let some = |mark: &str, l: &[&str]| l.iter().map(|x| format!("{mark} {x}\n")).collect::<String>();
    some("-", &a[head..a.len() - tail]) + &some("+", &b[head..b.len() - tail])
}

/// The file that `path` is: what a link leads to is changed, and the link stays one.
fn real(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// A copy of `path` beside it (`NAME.before-glyd`, with a number where that is taken).
fn copy_beside(path: &Path) -> std::io::Result<PathBuf> {
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    let to = (1..).map(|n| path.with_file_name(if n == 1 { format!("{name}.before-glyd") } else { format!("{name}.before-glyd-{n}") })).find(|t| !t.exists());
    let to = to.ok_or(std::io::ErrorKind::AlreadyExists)?;
    std::fs::copy(path, &to)?;
    Ok(to)
}

/// Puts `text` into `path` in one step.
fn replace(path: &Path, text: &str) -> std::io::Result<()> {
    let dir = path.parent().ok_or(std::io::ErrorKind::InvalidInput)?;
    std::fs::create_dir_all(dir)?;
    let new = dir.join(format!(".{}.glyd-{}", path.file_name().unwrap_or_default().to_string_lossy(), std::process::id()));
    // (who may read it is settled before anything is in it)
    let put = || {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&new)?;
        if let Ok(m) = std::fs::metadata(path) {
            std::fs::set_permissions(&new, m.permissions())?;
        }
        std::io::Write::write_all(&mut f, text.as_bytes())?;
        std::fs::rename(&new, path)
    };
    put().inspect_err(|_| {
        let _ = std::fs::remove_file(&new);
    })
}

/// What Glyd did to a tool's file: what it was before, and what it was once Glyd had written it. It is kept among this account's own files (`state`), so that the file can be given
/// back as it was.
#[derive(Clone, Debug, PartialEq)]
struct Done {
    file: PathBuf,
    wrote: String,
    before: Before,
}

#[derive(Clone, Debug, PartialEq)]
enum Before {
    /// There was no file.
    Nothing,
    /// The copy that has it, and what is in that.
    Copy(PathBuf, String),
    /// A file that had something of Glyd's in it already: there is none without it.
    Mixed,
}

fn list(state: &Path) -> Value {
    std::fs::read(state.join("connected.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).filter(Value::is_object).unwrap_or(json!({}))
}

fn done(tool: &str, state: &Path) -> Option<Done> {
    let v = &list(state)[tool];
    let path = |v: &Value| v.as_str().map(PathBuf::from);
    let before = match &v["before"] {
        Value::Null => Before::Nothing,
        Value::Object(o) => Before::Copy(path(o.get("file")?)?, o.get("sum")?.as_str()?.to_string()),
        _ => Before::Mixed,
    };
    Some(Done { file: path(&v["file"])?, wrote: v["wrote"].as_str()?.to_string(), before })
}

fn note(tool: &str, state: &Path, d: Option<&Done>) -> std::io::Result<()> {
    let mut v = list(state);
    v[tool] = d.map_or(Value::Null, |d| {
        let before = match &d.before {
            Before::Nothing => Value::Null,
            Before::Copy(p, sum) => json!({"file": p, "sum": sum}),
            Before::Mixed => json!("mixed"),
        };
        json!({"file": d.file, "wrote": d.wrote, "before": before})
    });
    replace(&state.join("connected.json"), &format!("{v:#}\n"))
}

/// Writes `p` into the file of `tool`: the file as it was is copied beside it first, and the new one takes its place in one step. The copy's path, where there was a file. One that
/// is still as Glyd left it is not copied again: the copy of before that is the person's. A file that is no longer what `p` was made from is left alone.
pub fn write(p: &Plan, tool: &str, state: &Path) -> std::io::Result<Option<PathBuf>> {
    let path = real(&p.path);
    let old = match std::fs::read(&path) {
        Ok(b) => Some(b),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    if old.as_deref() != p.old.as_deref().map(str::as_bytes) {
        return Err(std::io::Error::other("it was changed in the meantime"));
    }
    let last = done(tool, state).filter(|d| d.file == path && old.as_deref().is_some_and(|b| sum(b) == d.wrote));
    let before = match (last, &old) {
        (Some(d), _) => d.before,
        (None, None) => Before::Nothing,
        (None, Some(b)) => {
            let copy = copy_beside(&path)?;
            match entry(tool, &String::from_utf8_lossy(b)) {
                Some(_) => {
                    replace(&path, &p.text)?;
                    note(tool, state, Some(&Done { file: path, wrote: sum(p.text.as_bytes()), before: Before::Mixed }))?;
                    return Ok(Some(copy));
                }
                None => Before::Copy(copy, sum(b)),
            }
        }
    };
    replace(&path, &p.text)?;
    note(tool, state, Some(&Done { file: path, wrote: sum(p.text.as_bytes()), before: before.clone() }))?;
    Ok(match before {
        Before::Copy(p, _) => Some(p),
        _ => None,
    })
}

/// What taking Glyd out of a tool's file again does.
#[derive(Debug, PartialEq)]
pub struct Back {
    pub path: PathBuf,
    /// The file as it is, and as it is then: none, where it goes.
    pub old: String,
    pub new: Option<String>,
    /// It is as Glyd left it, so it is given back as it was before that, letter for letter; else what the person has written since stays, and a copy is kept.
    pub whole: bool,
    copy: Option<PathBuf>,
}

/// `Back` for `tool` with its file as it is now. Err: why nothing can be taken out of it.
pub fn back(tool: &str, home: &Path, state: &Path) -> Result<Back, String> {
    let path = real(&path_of(tool, home).ok_or("Glyd writes no file for it")?);
    let shown = crate::os::tilde_in(&path, home);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(format!("{shown} is not there")),
        Err(e) => return Err(format!("{shown}: {e}")),
    };
    let old = String::from_utf8(bytes).map_err(|_| format!("{shown} is not text"))?;
    match done(tool, state).filter(|d| d.file == path && d.wrote == sum(old.as_bytes())).map(|d| d.before) {
        Some(Before::Nothing) => return Ok(Back { path, old, new: None, whole: true, copy: None }),
        Some(Before::Copy(copy, is)) => {
            if let Some(new) = std::fs::read(&copy).ok().filter(|b| sum(b) == is).and_then(|b| String::from_utf8(b).ok()) {
                return Ok(Back { path, old, new: Some(new), whole: true, copy: Some(copy) });
            }
        }
        _ => {}
    }
    let new = without(tool, &old).map_err(|why| format!("{shown} is left as it is: {why}"))?;
    Ok(Back { path, old, new, whole: false, copy: None })
}

/// Does what `b` says, where the file is still the one it was made from. The copy of the file as it was until now, where the person had written in it.
pub fn take_back(b: &Back, tool: &str, state: &Path) -> std::io::Result<Option<PathBuf>> {
    if std::fs::read(&b.path)? != b.old.as_bytes() {
        return Err(std::io::Error::other("it was changed in the meantime"));
    }
    let kept = if b.whole { None } else { Some(copy_beside(&b.path)?) };
    match (&b.copy, &b.new) {
        // (the very file that was kept)
        (Some(copy), _) => std::fs::rename(copy, &b.path)?,
        (None, Some(new)) => replace(&b.path, new)?,
        (None, None) => std::fs::remove_file(&b.path)?,
    }
    note(tool, state, None)?;
    Ok(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found() -> Found {
        Found { host: "127.0.0.1".into(), port: 8001, tls_ca: None, model: "Qwen/Qwen4-35B-A3B:wren".into(), window: Some(65_536) }
    }

    /// A folder of this test's own, gone with it.
    struct Dir(PathBuf);
    impl Dir {
        fn new() -> Dir {
            static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let d = std::env::temp_dir().join(format!("glyd-connect-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            Dir(d)
        }
    }
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// A file as a person has it, comments, order and commas of its own: each word of it is there after Glyd's entry is in, and a second time changes nothing.
    #[test]
    fn a_file_with_settings_keeps_them() {
        let old = "// mine\n{\n  \"theme\": \"dark\", /* the one */\n  \"providers\": {\n    \"work\": {\"url\": \"https://x/{a}\"}, // not a brace: }\n  },\n  \"model\": \"work/big\",\n}\n";
        let (new, start) = text_of("opencode", old, &found(), false).unwrap();
        for line in old.lines() {
            assert!(new.lines().any(|l| l == line), "{line}\n{new}");
        }
        let v = read(&new).unwrap();
        assert_eq!(v["providers"]["glyd"]["settings"]["baseURL"], "http://127.0.0.1:8001/v1");
        assert_eq!((&v["model"], &v["theme"]), (&json!("work/big"), &json!("dark")), "the person's default stays");
        assert_eq!(start, "opencode --model glyd/Qwen/Qwen4-35B-A3B:wren");
        assert_eq!(text_of("opencode", &new, &found(), false).unwrap().0, new);
        // another model later: the entry is renewed, and Glyd's own default with it
        let (first, _) = text_of("opencode", "", &found(), false).unwrap();
        assert_eq!(read(&first).unwrap()["model"], "glyd/Qwen/Qwen4-35B-A3B:wren");
        let other = Found { model: "a/b".into(), ..found() };
        let v = read(&text_of("opencode", &first, &other, false).unwrap().0).unwrap();
        assert_eq!((&v["model"], v["providers"]["glyd"]["models"].as_object().unwrap().len()), (&json!("glyd/a/b"), 1));
    }

    #[test]
    fn a_place_in_json_is_put_and_the_rest_left() {
        let p = |t: &str, path: &[Step], v: Value| put(t, path, &v);
        assert_eq!(p("", &[Key("a"), Key("b")], json!(1)).unwrap(), "{\n  \"a\": {\n    \"b\": 1\n  }\n}\n");
        assert_eq!(p("{\"a\":[1,2]}", &[Key("b")], json!("x")).unwrap(), "{\"a\":[1,2],\n  \"b\": \"x\"}");
        assert_eq!(p("{\"a\": 1,}", &[Key("a")], json!(2)).unwrap(), "{\"a\": 2,}");
        // the one element of a list, by a member of it
        let l = p("{\"l\": [{\"name\": \"other\"}]}", &[Key("l"), With("name", "G")], json!({"name": "G", "id": 1})).unwrap();
        let l = p(&l, &[Key("l"), With("name", "G")], json!({"name": "G", "id": 2})).unwrap();
        assert_eq!(read(&l).unwrap(), json!({"l": [{"name": "other"}, {"name": "G", "id": 2}]}));
        // what is not JSON, or is of another shape, is not touched
        for bad in ["{\"a\": ", "[1]", "{\"a\": 1} x", "{a: 1}", "{\"b\": 3 \"c\": 4}"] {
            assert!(p(bad, &[Key("b")], json!(1)).is_err(), "{bad}");
        }
        assert!(p("{\"a\": 1}", &[Key("a"), Key("b")], json!(1)).is_err());
        assert!(p("{\"a\": {}}", &[Key("a"), With("name", "G")], json!(1)).is_err());
    }

    /// Each tool's file is one its format's reader takes, has the server's address and the model, and names the key's variable, never a key.
    #[test]
    fn every_tools_file() {
        let home = Path::new("/home/u");
        for tool in WRITES {
            assert!(path_of(tool, home).is_some(), "{tool}");
            let (t, start) = text_of(tool, "", &found(), false).unwrap();
            assert!(t.contains("http://127.0.0.1:8001") && t.contains("Qwen/Qwen4-35B-A3B:wren") && !start.is_empty(), "{tool}: {t}");
            match *tool {
                "codex" => {
                    let v: toml::Table = toml::from_str(&t).unwrap();
                    assert_eq!(v["model_provider"].as_str(), Some("glyd"));
                    assert_eq!(v["model_providers"]["glyd"]["base_url"].as_str(), Some("http://127.0.0.1:8001/v1"));
                    assert!(text_of(tool, "", &found(), true).unwrap().0.contains("env_key = \"GLYD_API_KEY\""));
                }
                "continue" | "hermes" => {
                    // a file of the person's own is left, and so is one that would need the key in it; one of Glyd's is written again
                    assert!(text_of(tool, "models: []\n", &found(), false).is_err() && text_of(tool, "", &found(), true).is_err());
                    assert_eq!(text_of(tool, &t, &found(), false).unwrap().0, t);
                }
                _ => {
                    read(&t).unwrap();
                    assert!(text_of(tool, "", &found(), true).unwrap().0.contains("GLYD_API_KEY"), "{tool}");
                }
            }
        }
        let e = text_of("vim", "", &found(), false).unwrap_err();
        assert!(e.contains("codex"), "{e}");
    }

    #[test]
    fn a_person_s_qwen_code_keeps_its_model() {
        let (t, _) = text_of("qwen-code", "{\"model\": {\"name\": \"mine\"}}", &found(), false).unwrap();
        let v = read(&t).unwrap();
        assert_eq!((&v["model"]["name"], v["security"].is_null()), (&json!("mine"), true));
        let (t, _) = text_of("qwen-code", "", &found(), false).unwrap();
        let (t, _) = text_of("qwen-code", &t, &Found { model: "a/b".into(), ..found() }, false).unwrap();
        let v = read(&t).unwrap();
        assert_eq!((&v["model"]["name"], v["modelProviders"]["openai"].as_array().unwrap().len()), (&json!("a/b"), 1), "{t}");
    }

    #[test]
    fn the_file_as_it_was_is_kept() {
        let d = Dir::new();
        let state = d.0.join("state");
        let p = Plan { path: d.0.join("sub").join("s.json"), old: None, text: "new\n".into(), start: String::new() };
        let write = |p: &Plan| {
            write(&Plan { old: std::fs::read_to_string(&p.path).ok(), path: p.path.clone(), text: p.text.clone(), start: String::new() }, "pi", &state)
        };
        assert_eq!(write(&p).unwrap(), None);
        std::fs::write(&p.path, "mine\n").unwrap();
        let first = write(&p).unwrap().unwrap();
        assert_eq!((std::fs::read_to_string(&first).unwrap(), std::fs::read_to_string(&p.path).unwrap()), ("mine\n".into(), "new\n".into()));
        // (a plan of a file that was another then)
        assert!(super::write(&p, "pi", &state).unwrap_err().to_string().contains("changed in the meantime"));
        // (as Glyd left it, it is not kept again; with a word of the person's in it, it is)
        assert_eq!(write(&p).unwrap().as_ref(), Some(&first));
        std::fs::write(&p.path, "mine, later\n").unwrap();
        let second = write(&p).unwrap().unwrap();
        assert!(first != second && std::fs::read_to_string(&first).unwrap() == "mine\n" && std::fs::read_to_string(&second).unwrap() == "mine, later\n");
        assert_eq!(std::fs::read_dir(d.0.join("sub")).unwrap().count(), 3, "nothing else is left there");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&p.path, std::fs::Permissions::from_mode(0o600)).unwrap();
            write(&p).unwrap();
            assert_eq!(std::fs::metadata(&p.path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        assert_eq!(change("a\nb\nc\n", "a\nx\nc\n"), "- b\n+ x\n");
        assert_eq!(change("a\n", "a\n"), "");
    }

    /// Files as people write them: with comments, commas after the last member, an order and an indent of their own, on one line, empty, or with nothing in them.
    const OWN: &[&str] = &[
        "",
        "{}",
        "{\n}\n",
        "// mine\n{\n  \"theme\": \"dark\", /* the one */\n  // and this\n  \"tabs\": 4\n}\n",
        "{\"theme\":\"dark\",\"list\":[1,2,]}",
        "{\r\n\t\"theme\": \"dark\",\r\n}\r\n",
        "{\n  \"model\": \"work/big\",\n  \"providers\": {\"work\": {\"a\": 1}},\n  \"provider\": {\"work\": {\"a\": 1}}\n}\n",
        "{\n  \"modelProviders\": {\"openai\": [{\"name\": \"other\", \"id\": \"x\"}]},\n  \"security\": {\"auth\": {\"selectedType\": \"openai\"}}\n}\n",
    ];

    const JSON: &[&str] = &["opencode", "kilo", "pi", "qwen-code"];

    /// What Glyd puts into a file goes out of it again, and what the person has in it stays as it was: the values, and each of their lines.
    #[test]
    fn glyds_entries_go_out_of_every_file() {
        for tool in JSON {
            for old in OWN {
                let (with, _) = text_of(tool, old, &found(), false).unwrap();
                let less = without(tool, &with).unwrap().unwrap();
                assert_eq!(read(&less).unwrap(), read(old).unwrap(), "{tool}: {old:?}: {less}");
                assert!(entry(tool, &less).is_none() && !less.to_lowercase().contains("glyd"), "{tool}: {less}");
                for line in old.lines().filter(|l| l.contains("//") || l.contains("/*")) {
                    assert!(less.contains(line.trim_end_matches(',')), "{tool}: {line}: {less}");
                }
                assert!(without(tool, old).is_err(), "{tool}: nothing of Glyd's is in {old:?}");
            }
            // with a word of the person's put in after it, and a default model that they have chosen since
            let (with, _) = text_of(tool, "{\n  \"theme\": \"dark\"\n}\n", &found(), false).unwrap();
            let later = put(&with, &[Key("later")], &json!(true)).unwrap();
            let less = without(tool, &later).unwrap().unwrap();
            assert_eq!(read(&less).unwrap(), json!({"theme": "dark", "later": true}), "{tool}: {less}");
        }
        let (with, _) = text_of("opencode", "", &found(), false).unwrap();
        let mine = put(&with, &[Key("model")], &json!("work/big")).unwrap();
        assert_eq!(read(&without("opencode", &mine).unwrap().unwrap()).unwrap(), json!({"model": "work/big"}));
        // a file that is all Glyd's goes
        for tool in ["codex", "goose", "continue", "hermes"] {
            assert_eq!(without(tool, &text_of(tool, "", &found(), false).unwrap().0).unwrap(), None);
        }
        assert!(without("continue", "models: []\n").is_err());
    }

    /// Taking it back gives the person's file back byte for byte, after an update of Glyd's entry too, and leaves nothing beside it.
    #[test]
    fn a_file_is_given_back_byte_for_byte() {
        let other = Found { model: "a/b".into(), window: Some(32_768), ..found() };
        for old in OWN.iter().filter(|o| !o.is_empty()) {
            let d = Dir::new();
            let (home, state) = (d.0.join("home"), d.0.join("state"));
            let path = path_of("qwen-code", &home).unwrap();
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, old).unwrap();
            for f in [found(), other.clone()] {
                write(&plan("qwen-code", &f, false, &home).unwrap(), "qwen-code", &state).unwrap();
            }
            assert_ne!(std::fs::read_to_string(&path).unwrap(), *old);
            let b = back("qwen-code", &home, &state).unwrap();
            assert!(b.whole && b.new.as_deref() == Some(*old), "{b:?}");
            assert_eq!(take_back(&b, "qwen-code", &state).unwrap(), None);
            assert_eq!(std::fs::read(&path).unwrap(), old.as_bytes());
            assert_eq!(std::fs::read_dir(path.parent().unwrap()).unwrap().count(), 1, "nothing else is left there");
            assert!(back("qwen-code", &home, &state).is_err());
        }
    }

    /// A file that was not there goes again. One that the person has written in since keeps what they wrote, and a copy of it is made.
    #[test]
    fn what_the_person_wrote_since_stays() {
        let d = Dir::new();
        let (home, state) = (d.0.join("home"), d.0.join("state"));
        let write = |tool: &str| write(&plan(tool, &found(), false, &home).unwrap(), tool, &state).unwrap();
        for tool in ["qwen-code", "continue"] {
            let path = path_of(tool, &home).unwrap();
            assert!(back(tool, &home, &state).unwrap_err().ends_with("is not there"));
            write(tool);
            let b = back(tool, &home, &state).unwrap();
            assert!(b.whole && b.new.is_none());
            take_back(&b, tool, &state).unwrap();
            assert!(!path.exists() && std::fs::read_dir(path.parent().unwrap()).unwrap().count() == 0);
        }
        let path = path_of("qwen-code", &home).unwrap();
        std::fs::write(&path, "{\n  \"theme\": \"dark\"\n}\n").unwrap();
        write("qwen-code");
        let since = put(&std::fs::read_to_string(&path).unwrap(), &[Key("later")], &json!(true)).unwrap();
        std::fs::write(&path, &since).unwrap();
        // (and an update after that is of a file that has Glyd's entry already: no copy of it is one without)
        write("qwen-code");
        let b = back("qwen-code", &home, &state).unwrap();
        assert!(!b.whole && read(b.new.as_deref().unwrap()).unwrap() == json!({"theme": "dark", "later": true}), "{b:?}");
        let kept = take_back(&b, "qwen-code", &state).unwrap().unwrap();
        assert_eq!(std::fs::read_to_string(kept).unwrap(), since);
        assert_eq!(read(&std::fs::read_to_string(&path).unwrap()).unwrap(), json!({"theme": "dark", "later": true}));
        // the copy of before that is gone or is another: Glyd's entries alone go
        write("qwen-code");
        let copy = std::fs::read_dir(path.parent().unwrap()).unwrap().flatten().map(|e| e.path()).filter(|p| *p != path).collect::<Vec<_>>();
        copy.iter().for_each(|p| std::fs::write(p, "{}").unwrap());
        let b = back("qwen-code", &home, &state).unwrap();
        assert!(!b.whole && read(b.new.as_deref().unwrap()).unwrap()["theme"] == "dark");
    }
}
