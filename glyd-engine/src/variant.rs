//! Model variants (#565): a name that carries a base model and what a request to it gets where it says nothing itself: a system prompt, messages before the
//! conversation, sampling defaults, and for the server that runs it a chat template, a context and a number of users. A variant holds no weights: it is a small
//! file in Glyd's store (`variants/NAME.json`, and `NAME.jinja` beside it where it has a template), made by `glyd create NAME -f Modelfile`, `glyd cp`, or the
//! service's `/api/create` and `/api/copy` (which carry the account's secret; `glyd serve` takes the same two, with the same secret, for a variant over the model it runs), and served over its base: `glyd serve NAME` serves the base with the variant's settings, and `glyd service` passes a request for it to the base's
//! server with the variant's defaults written into the request, so two variants of one base load the base once (one that sets a context, users or a template
//! needs a server of its own).
//!
//! Ollama's Modelfile is read so that the files people have work (`FROM`, `PARAMETER`, `SYSTEM`, `MESSAGE`, `TEMPLATE` in Jinja, `LICENSE`, `ADAPTER`: a
//! PEFT LoRA adapter's directory or Hub id, served over the base under the variant's name, src/lora.rs); what Glyd does not take is refused by its name (a
//! Go template, a GGUF adapter, a parameter it has no field for). The stored form is Glyd's own JSON.

use crate::models::Manifest;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

/// The stored form's name and version.
pub const FORMAT: &str = "glyd-variant/1";

/// The parameters a variant takes: Ollama's name in a Modelfile, the request field it is (the name the server's requests take it by), and whether it is a whole
/// number. `stop` is a list; `num_ctx` and `users` are the server's (`context`, `users`), not a request's.
const PARAMS: &[(&str, &str, bool)] = &[
    ("temperature", "temperature", false),
    ("top_p", "top_p", false),
    ("top_k", "top_k", true),
    ("min_p", "min_p", false),
    ("seed", "seed", true),
    ("num_predict", "max_tokens", true),
    ("repeat_penalty", "repetition_penalty", false),
    ("presence_penalty", "presence_penalty", false),
    ("frequency_penalty", "frequency_penalty", false),
    ("repeat_last_n", "repeat_last_n", true),
    ("typical_p", "typical_p", false),
    ("mirostat", "mirostat", true),
    ("mirostat_tau", "mirostat_tau", false),
    ("mirostat_eta", "mirostat_eta", false),
];

/// A variant: its name, the base model as it was named, and what it gives a request and its server.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Variant {
    pub name: String,
    /// The base model: a name (`qwen3:8b`, `gemma4:12b:wren`) or a Hub id (`Qwen/Qwen3-8B:linnet`), never a path.
    pub from: String,
    pub system: Option<String>,
    /// Messages put before a conversation's own: (role, content).
    pub messages: Vec<(String, String)>,
    /// Sampling defaults by the request field each is (`PARAMS`' second name; `stop` a list).
    pub params: Vec<(String, Value)>,
    /// A Jinja chat template in place of the base's.
    pub template: Option<String>,
    pub context: Option<usize>,
    pub users: Option<usize>,
    pub license: Option<String>,
    /// A LoRA adapter served over the base for this variant (`ADAPTER`): a PEFT adapter's directory (absolute) or its Hub id (src/lora.rs).
    pub adapter: Option<String>,
}

/// Where the variants are kept: `variants/` in Glyd's cache (`store::cache_root`).
pub fn dir() -> PathBuf {
    crate::store::cache_root().join("variants")
}

/// A variant's name as it is kept: letters, digits, `.`, `_` and `-` (Ollama's `:latest` taken off); never a model's short name, a Hub id or a path. Err: why not.
pub fn clean_name(name: &str, manifest: &Manifest) -> Result<String, String> {
    let n = name.trim();
    let n = n.strip_suffix(":latest").unwrap_or(n);
    let ok = !n.is_empty()
        && n.len() <= 64
        && n.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        && n.as_bytes()[0].is_ascii_alphanumeric();
    if !ok {
        return Err(format!("{name}: a variant's name is letters, digits, '.', '_' and '-' (64 at most, the first a letter or a digit), with no ':' or '/'"));
    }
    if crate::models::resolve(n, manifest).is_ok_and(|r| r.is_some()) {
        return Err(format!("{n} is a model's name: a variant has a name of its own"));
    }
    Ok(n.to_string())
}

/// The value of a parameter as its field takes it: a number (a whole one where `int`), or Err in words.
fn param_value(key: &str, v: &Value, int: bool) -> Result<Value, String> {
    let n = match v {
        Value::Number(_) => v.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    };
    match n {
        Some(x) if int && x.fract() == 0.0 && x.abs() < 1e15 => Ok(Value::from(x as i64)),
        Some(x) if !int && x.is_finite() => Ok(Value::from(x)),
        _ => Err(format!("PARAMETER {key}: {v} is not {}", if int { "a whole number" } else { "a number" })),
    }
}

impl Variant {
    /// A parameter set, by Ollama's name or the request field's (`num_ctx` and `users` are the server's context and users); a value of `stop` is added to the list.
    /// Err: a parameter Glyd's variants do not take, named, or a value that is not one.
    pub fn set(&mut self, key: &str, v: &Value) -> Result<(), String> {
        let key = key.trim();
        match key {
            "num_ctx" | "context" => {
                self.context = Some(param_value(key, v, true)?.as_u64().filter(|&n| n > 0).ok_or(format!("PARAMETER {key}: above 0"))? as usize)
            }
            "users" => self.users = Some(param_value(key, v, true)?.as_u64().filter(|&n| n > 0).ok_or(format!("PARAMETER {key}: above 0"))? as usize),
            "stop" => {
                let words: Vec<Value> = match v {
                    Value::Array(a) => a.clone(),
                    Value::String(_) => vec![v.clone()],
                    _ => return Err(format!("PARAMETER stop: {v} is not a string")),
                };
                for w in words {
                    let Value::String(_) = w else { return Err(format!("PARAMETER stop: {w} is not a string")) };
                    match self.params.iter_mut().find(|(k, _)| k == "stop") {
                        Some((_, Value::Array(list))) => list.push(w),
                        _ => self.params.push(("stop".into(), Value::Array(vec![w]))),
                    }
                }
            }
            _ => {
                let Some(&(_, field, int)) = PARAMS.iter().find(|(o, f, _)| *o == key || *f == key) else {
                    let names: Vec<&str> = PARAMS.iter().map(|p| p.0).chain(["stop", "num_ctx", "users"]).collect();
                    return Err(format!("PARAMETER {key}: a parameter Glyd's variants do not take (they take {})", names.join(", ")));
                };
                // (Ollama's num_predict of -1 or -2 is no bound: nothing is set)
                if field == "max_tokens" && param_value(key, v, true)?.as_i64().is_some_and(|n| n <= 0) {
                    return Ok(());
                }
                let x = param_value(key, v, int)?;
                self.params.retain(|(k, _)| k != field);
                self.params.push((field.to_string(), x));
            }
        }
        Ok(())
    }

    /// Whether a server that runs this variant differs from its base's: it sets a context, users, a chat template or an adapter (the system prompt, the
    /// messages and the sampling defaults are a request's, and go into each one).
    pub fn own_server(&self) -> bool {
        self.context.is_some() || self.users.is_some() || self.template.is_some() || self.adapter.is_some()
    }

    /// `--lora`'s value that serves the variant's adapter under its name (`serve_args`, the service's server of its own), where it has one.
    pub fn lora_flag(&self) -> Option<String> {
        self.adapter.as_ref().map(|a| format!("{}={a}", self.name))
    }

    /// The variant as Glyd keeps it.
    pub fn to_json(&self) -> Value {
        let params: Map<String, Value> = self.params.iter().cloned().collect();
        json!({
            "format": FORMAT, "name": self.name, "from": self.from, "system": self.system,
            "messages": self.messages.iter().map(|(r, c)| json!({"role": r, "content": c})).collect::<Vec<_>>(),
            "parameters": params, "template": self.template, "context": self.context, "users": self.users, "license": self.license,
            "adapter": self.adapter,
        })
    }

    /// A variant from Glyd's stored form. Err: a file that is not one.
    pub fn from_json(v: &Value) -> Result<Variant, String> {
        if v["format"] != FORMAT {
            return Err(format!("not a variant of {FORMAT}"));
        }
        let text = |k: &str| v[k].as_str().map(str::to_string);
        let mut out = Variant {
            name: text("name").ok_or("no name")?,
            from: text("from").ok_or("no from")?,
            system: text("system"),
            template: text("template"),
            license: text("license"),
            adapter: text("adapter"),
            context: v["context"].as_u64().map(|n| n as usize),
            users: v["users"].as_u64().map(|n| n as usize),
            ..Variant::default()
        };
        for m in v["messages"].as_array().into_iter().flatten() {
            out.messages.push((m["role"].as_str().unwrap_or("user").to_string(), m["content"].as_str().unwrap_or("").to_string()));
        }
        for (k, x) in v["parameters"].as_object().into_iter().flatten() {
            out.params.push((k.clone(), x.clone()));
        }
        Ok(out)
    }

    /// The variant as a Modelfile (`glyd show`, `/api/show`'s `modelfile`): read back by `parse_modelfile`, it is the same variant.
    pub fn modelfile(&self) -> String {
        let quote = |t: &str| if t.contains('\n') || t.contains('"') || t.trim() != t || t.is_empty() { format!("\"\"\"{t}\"\"\"") } else { t.to_string() };
        let mut s = format!("# Modelfile of the variant {} (glyd show)\nFROM {}\n", self.name, self.from);
        for (field, v) in &self.params {
            let name = PARAMS.iter().find(|p| p.1 == field).map_or(field.as_str(), |p| p.0);
            match v {
                Value::Array(list) => list.iter().filter_map(Value::as_str).for_each(|w| s.push_str(&format!("PARAMETER {name} {}\n", Value::from(w)))),
                v => s.push_str(&format!("PARAMETER {name} {v}\n")),
            }
        }
        if let Some(n) = self.context {
            s.push_str(&format!("PARAMETER num_ctx {n}\n"));
        }
        if let Some(n) = self.users {
            s.push_str(&format!("PARAMETER users {n}\n"));
        }
        if let Some(t) = &self.system {
            s.push_str(&format!("SYSTEM {}\n", quote(t)));
        }
        for (role, content) in &self.messages {
            s.push_str(&format!("MESSAGE {role} {}\n", quote(content)));
        }
        if let Some(t) = &self.template {
            s.push_str(&format!("TEMPLATE {}\n", quote(t)));
        }
        if let Some(t) = &self.license {
            s.push_str(&format!("LICENSE {}\n", quote(t)));
        }
        if let Some(a) = &self.adapter {
            s.push_str(&format!("ADAPTER {a}\n"));
        }
        s
    }

    /// The sampling defaults as Ollama's `parameters` text has them (`/api/show`): a line a parameter, its name padded to thirty columns.
    pub fn parameters_text(&self) -> String {
        let mut lines = Vec::new();
        for (field, v) in &self.params {
            let name = PARAMS.iter().find(|p| p.1 == field).map_or(field.as_str(), |p| p.0);
            match v {
                Value::Array(list) => list.iter().for_each(|w| lines.push(format!("{name:<30} {w}"))),
                v => lines.push(format!("{name:<30} {v}")),
            }
        }
        if let Some(n) = self.context {
            lines.push(format!("{:<30} {n}", "num_ctx"));
        }
        lines.join("\n")
    }

    /// A request's body with what the variant gives it where the request says nothing itself, for the API its `path` is: the system prompt where it has none
    /// (`/v1/chat/completions` and `/api/chat` a first system message, `/api/generate` and `/v1/messages` their `system`, `/v1/responses` its `instructions`), the
    /// variant's messages before the conversation's, and each sampling default the request does not set (as a field, or in `options` for Ollama's). A body that is
    /// not a JSON object, and a path that is none of these, is left as it is.
    pub fn apply(&self, path: &str, body: &[u8]) -> Vec<u8> {
        let Ok(Value::Object(mut v)) = serde_json::from_slice::<Value>(body) else { return body.to_vec() };
        let unset = |m: &Map<String, Value>, k: &str| m.get(k).is_none_or(Value::is_null);
        let examples = |roles: &[&str]| -> Vec<Value> {
            self.messages.iter().filter(|(r, _)| roles.contains(&r.as_str())).map(|(r, c)| json!({"role": r, "content": c})).collect()
        };
        let with_messages = |v: &mut Map<String, Value>, system_role: bool| {
            let list = v.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
            let has_system = list.iter().any(|m| matches!(m["role"].as_str(), Some("system" | "developer")));
            let mut out = Vec::new();
            if let (Some(s), false, true) = (&self.system, has_system, system_role) {
                out.push(json!({"role": "system", "content": s}));
            }
            out.extend(examples(if system_role { &["system", "user", "assistant", "tool"] } else { &["user", "assistant"] }));
            out.extend(list);
            v.insert("messages".into(), Value::Array(out));
        };
        let fields = |v: &mut Map<String, Value>, allowed: &[&str], rename: &dyn Fn(&str) -> String| {
            for (field, x) in &self.params {
                if allowed.is_empty() || allowed.contains(&field.as_str()) {
                    let k = rename(field);
                    if unset(v, &k) {
                        v.insert(k, x.clone());
                    }
                }
            }
        };
        let same = |f: &str| f.to_string();
        match path {
            "/v1/chat/completions" => {
                with_messages(&mut v, true);
                fields(&mut v, &[], &same);
            }
            "/v1/completions" => fields(&mut v, &[], &same),
            "/api/chat" | "/api/generate" => {
                if path == "/api/chat" {
                    with_messages(&mut v, true);
                } else if let (Some(s), true, false) = (&self.system, unset(&v, "system"), v.get("raw").and_then(Value::as_bool) == Some(true)) {
                    v.insert("system".into(), Value::from(s.as_str()));
                }
                let mut options = v.get("options").and_then(Value::as_object).cloned().unwrap_or_default();
                let ollama = |f: &str| PARAMS.iter().find(|p| p.1 == f).map_or(f.to_string(), |p| p.0.to_string());
                fields(&mut options, &[], &ollama);
                v.insert("options".into(), Value::Object(options));
            }
            "/v1/messages" => {
                if let (Some(s), true) = (&self.system, unset(&v, "system")) {
                    v.insert("system".into(), Value::from(s.as_str()));
                }
                with_messages(&mut v, false);
                let anthropic = |f: &str| if f == "stop" { "stop_sequences".to_string() } else { f.to_string() };
                fields(&mut v, &["temperature", "top_p", "top_k", "stop"], &anthropic);
            }
            "/v1/responses" => {
                if let (Some(s), true) = (&self.system, unset(&v, "instructions")) {
                    v.insert("instructions".into(), Value::from(s.as_str()));
                }
                let responses = |f: &str| if f == "max_tokens" { "max_output_tokens".to_string() } else { f.to_string() };
                fields(&mut v, &["temperature", "top_p", "max_tokens"], &responses);
            }
            _ => return body.to_vec(),
        }
        Value::Object(v).to_string().into_bytes()
    }
}

/// An `ADAPTER` line's value as a variant keeps it: a PEFT LoRA adapter's directory (as written: `glyd create` makes a relative one the Modelfile's) or its
/// Hub id. Err: a GGUF adapter (llama.cpp's form, not read), or nothing.
fn adapter_of(value: &str) -> Result<String, String> {
    if value.is_empty() {
        return Err("ADAPTER: the adapter's directory or Hub id".into());
    }
    if value.to_ascii_lowercase().ends_with(".gguf") {
        return Err(format!(
            "ADAPTER {value}: a GGUF adapter, which Glyd does not read: give the PEFT adapter's directory (adapter_config.json and adapter_model.safetensors) or its Hub id"
        ));
    }
    Ok(value.to_string())
}

/// Whether a template is Go's (Ollama's own: `{{ .Prompt }}`, `{{ if .System }}`, `{{ range .Messages }}`), which Glyd does not run, and not Jinja.
fn go_template(t: &str) -> bool {
    let words = [
        "{{ .",
        "{{- .",
        "{{.",
        "{{ if .",
        "{{- if .",
        "{{if .",
        "{{ range .",
        "{{- range .",
        "{{range .",
        "{{ end }}",
        "{{- end }}",
        "{{end}}",
        "{{ template ",
    ];
    !t.contains("{%") && words.iter().any(|w| t.contains(w))
}

/// The value of an instruction: a `"""` block (over lines), a `"` string, or the rest of the line; and the text after it.
fn value_of(rest: &str) -> Result<(String, &str), String> {
    let r = rest.trim_start_matches([' ', '\t']);
    if let Some(body) = r.strip_prefix("\"\"\"") {
        let end = body.find("\"\"\"").ok_or("a \"\"\" block that is not closed")?;
        return Ok((body[..end].to_string(), &body[end + 3..]));
    }
    let (line, after) = r.split_once('\n').unwrap_or((r, ""));
    let line = line.trim_end_matches('\r').trim_end();
    if let Some(q) = line.strip_prefix('"').and_then(|l| l.strip_suffix('"')) {
        return Ok((q.replace("\\\"", "\"").replace("\\n", "\n"), after));
    }
    Ok((line.to_string(), after))
}

/// A variant from an Ollama Modelfile's text (its name is the caller's): `FROM` (a model's name or a Hub id, never a path), `PARAMETER NAME VALUE`, `SYSTEM`,
/// `MESSAGE ROLE TEXT`, `TEMPLATE` (Jinja; a Go template is refused with why), `LICENSE`. Err: what Glyd does not take, named, with its line.
pub fn parse_modelfile(text: &str) -> Result<Variant, String> {
    let mut v = Variant::default();
    let mut rest = text;
    let mut line = 1usize;
    loop {
        let trimmed = rest.trim_start_matches([' ', '\t', '\r']);
        if trimmed.is_empty() {
            break;
        }
        if let Some(after) = trimmed.strip_prefix('\n') {
            line += 1;
            rest = after;
            continue;
        }
        if trimmed.starts_with('#') {
            rest = trimmed.split_once('\n').map_or("", |x| x.1);
            line += 1;
            continue;
        }
        let word_end = trimmed.find([' ', '\t', '\n']).unwrap_or(trimmed.len());
        let word = trimmed[..word_end].to_ascii_uppercase();
        let at = |e: String| format!("line {line}: {e}");
        // (PARAMETER and MESSAGE have a word before their value: the parameter's name, the role)
        let args = &trimmed[word_end..];
        let (head, body) = if matches!(word.as_str(), "PARAMETER" | "MESSAGE") {
            let s = args.trim_start_matches([' ', '\t']);
            let e = s.find([' ', '\t', '\n', '\r']).unwrap_or(s.len());
            (&s[..e], &s[e..])
        } else {
            ("", args)
        };
        let (value, after) = value_of(body).map_err(|e| at(format!("{word}: {e}")))?;
        let used = &trimmed[..trimmed.len() - after.len()];
        match word.as_str() {
            "FROM" => {
                let from = value.trim();
                if from.is_empty() || from.starts_with(['/', '.', '~']) || from.contains('\\') || from.to_ascii_lowercase().ends_with(".gguf") || from.matches('/').count() > 1 {
                    return Err(at(format!("FROM {from}: a variant is over a model by its name (qwen3:8b) or its Hub id (ORG/NAME), not a file")));
                }
                v.from = from.to_string();
            }
            "PARAMETER" if head.is_empty() || value.trim().is_empty() => return Err(at(format!("PARAMETER {head}: a name and a value"))),
            "PARAMETER" => v.set(head, &Value::from(value.trim())).map_err(at)?,
            "SYSTEM" => v.system = Some(value),
            "MESSAGE" => {
                if !["system", "user", "assistant"].contains(&head) {
                    return Err(at(format!("MESSAGE {head}: the role is system, user or assistant, then its text")));
                }
                v.messages.push((head.to_string(), value));
            }
            "TEMPLATE" if go_template(&value) => {
                return Err(at(
                    "TEMPLATE is a Go template, which Glyd does not run: a variant's template is Jinja, as a model's tokenizer_config.json has its chat_template ({% for message in messages %}...)".into(),
                ))
            }
            "TEMPLATE" => v.template = Some(value),
            "LICENSE" => v.license = Some(value),
            "ADAPTER" => v.adapter = Some(adapter_of(value.trim()).map_err(at)?),
            other => return Err(at(format!("{other}: not an instruction Glyd's variants take (FROM, PARAMETER, SYSTEM, MESSAGE, TEMPLATE, LICENSE, ADAPTER)"))),
        }
        line += used.matches('\n').count();
        rest = after;
    }
    if v.from.is_empty() {
        return Err("the Modelfile has no FROM: the model the variant is over".into());
    }
    Ok(v)
}

/// A variant from the fields of Ollama's `/api/create` (`from`, `system`, `template`, `parameters`, `messages`, `license`; or an older client's `modelfile`
/// text). Err: a field Glyd does not take (`files`, `adapters`, `quantize`), named, or what is wrong in one.
pub fn from_create(body: &Value) -> Result<Variant, String> {
    const TAKEN: &[&str] = &["model", "name", "from", "system", "template", "parameters", "messages", "license", "modelfile", "stream", "quantize"];
    if let Some(o) = body.as_object() {
        if let Some(k) = o.keys().find(|k| !TAKEN.contains(&k.as_str())) {
            return Err(format!("{k}: a field Glyd's /api/create does not take (a variant is over a downloaded model; it holds no files or adapters)"));
        }
    }
    if body.get("quantize").is_some_and(|q| !q.is_null()) {
        return Err("quantize: Glyd makes a model's levels itself (glyd pull NAME:LEVEL), not a variant".into());
    }
    if let Some(text) = body["modelfile"].as_str() {
        return parse_modelfile(text);
    }
    let from = body["from"].as_str().ok_or("from: the model the variant is over (a name or a Hub id)")?;
    let mut v = parse_modelfile(&format!("FROM {from}\n"))?;
    v.system = body["system"].as_str().map(str::to_string);
    if let Some(t) = body["template"].as_str() {
        if go_template(t) {
            return Err("template is a Go template, which Glyd does not run: a variant's template is Jinja".into());
        }
        v.template = Some(t.to_string());
    }
    v.license = match &body["license"] {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => Some(a.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("\n")),
        _ => None,
    };
    for (k, x) in body["parameters"].as_object().into_iter().flatten() {
        v.set(k, x)?;
    }
    for m in body["messages"].as_array().into_iter().flatten() {
        let role = m["role"].as_str().unwrap_or("");
        if !["system", "user", "assistant"].contains(&role) {
            return Err(format!("messages: the role {role:?} is system, user or assistant"));
        }
        v.messages.push((role.to_string(), m["content"].as_str().unwrap_or("").to_string()));
    }
    Ok(v)
}

// ---- the store ----------------------------------------------------------------------------------------------------------------------------------------------

fn file_of(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.json"))
}

/// The file of a variant's chat template, which its server is started with (`--chat-template`).
pub fn template_file(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.jinja"))
}

/// The variant `name` in `dir`, where there is one (a name that is no variant's, or not one at all, is none).
pub fn load_in(dir: &Path, name: &str, manifest: &Manifest) -> Option<Variant> {
    let n = clean_name(name, manifest).ok()?;
    let text = std::fs::read_to_string(file_of(dir, &n)).ok()?;
    Variant::from_json(&serde_json::from_str(&text).ok()?).ok()
}

/// The variant kept in `dir` under its name (and its template beside it), in place of one of that name. Its base is checked to be a model's name or Hub id and
/// its template to parse. Err: why not.
pub fn save_in(dir: &Path, v: &Variant, manifest: &Manifest) -> Result<(), String> {
    let name = clean_name(&v.name, manifest)?;
    crate::service::hub_model(&v.from, manifest).map_err(|(_, why)| format!("FROM {why}"))?;
    if v.from.split(':').next() == Some(name.as_str()) {
        return Err(format!("{name} cannot be over itself"));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let tpl = template_file(dir, &name);
    match &v.template {
        Some(t) => {
            std::fs::write(&tpl, t).map_err(|e| format!("{}: {e}", tpl.display()))?;
            if let Err(e) = crate::chat::Chat::from_file(&tpl, None) {
                let _ = std::fs::remove_file(&tpl);
                return Err(format!("TEMPLATE: {}", e.msg));
            }
        }
        None => {
            let _ = std::fs::remove_file(&tpl);
        }
    }
    // (an adapter by a directory that holds one, by its whole path, or by a Hub id: read when the variant is served)
    if let Some(a) = &v.adapter {
        let p = Path::new(a);
        let hub_id = a.split('/').count() == 2 && !a.starts_with(['.', '/', '~']);
        if !(p.is_absolute() && p.join(crate::lora::CONFIG).is_file()) && !hub_id {
            return Err(format!("ADAPTER {a}: no {} there; an adapter is a PEFT adapter's directory or its Hub id (ORG/NAME)", crate::lora::CONFIG));
        }
    }
    let mut kept = v.clone();
    kept.name = name.clone();
    let path = file_of(dir, &name);
    std::fs::write(&path, kept.to_json().to_string()).map_err(|e| format!("{}: {e}", path.display()))
}

/// The variants in `dir`, by name.
pub fn list_in(dir: &Path, manifest: &Manifest) -> Vec<Variant> {
    let mut out: Vec<Variant> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| e.file_name().to_string_lossy().strip_suffix(".json").and_then(|n| load_in(dir, n, manifest)))
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

/// The variant `name` taken out of `dir` (its file and its template): false where there is none.
pub fn remove_in(dir: &Path, name: &str, manifest: &Manifest) -> bool {
    let Ok(n) = clean_name(name, manifest) else { return false };
    let gone = std::fs::remove_file(file_of(dir, &n)).is_ok();
    let _ = std::fs::remove_file(template_file(dir, &n));
    gone
}

/// `/api/copy` and `glyd cp SOURCE DEST`: a variant of `source`'s under the name `dest`: a copy of it where `source` is a variant, else a variant over the model
/// `source` names with nothing of its own (a second name for it). Err: why not.
pub fn copy_in(dir: &Path, source: &str, dest: &str, manifest: &Manifest) -> Result<Variant, String> {
    let mut v = match load_in(dir, source, manifest) {
        Some(v) => v,
        None => Variant { from: source.to_string(), ..Variant::default() },
    };
    v.name = clean_name(dest, manifest)?;
    save_in(dir, &v, manifest)?;
    Ok(v)
}

// ---- `glyd serve VARIANT` ------------------------------------------------------------------------------------------------------------------------------------

static SERVED: std::sync::OnceLock<Variant> = std::sync::OnceLock::new();

/// The variant this process serves (`glyd serve NAME`), whose defaults go into every request.
pub fn served() -> Option<&'static Variant> {
    SERVED.get()
}

/// The variant this process serves from now on (`served`): once, at `glyd serve NAME`'s start.
pub fn set_served(v: Variant) {
    let _ = SERVED.set(v);
}

/// `glyd serve NAME` where NAME is a variant in `dir`: the arguments that serve its base with its settings (each a flag the command line did not give: the
/// context, the users, the template, the sampling defaults that are flags), and the variant, for the process to serve (`set_served`). None where NAME is no
/// variant.
pub fn serve_args(a: &crate::args::Args, dir: &Path, manifest: &Manifest) -> Option<(crate::args::Args, Variant)> {
    let v = load_in(dir, a.pos.get(1)?, manifest)?;
    let mut b = a.clone();
    b.pos[1] = v.from.clone();
    let mut give = |flag: &str, value: String| {
        let names = crate::cmdtable::flag(flag).map_or(vec![flag], |f| std::iter::once(f.name).chain(f.also.iter().copied()).collect());
        if !names.iter().any(|n| b.has(n)) {
            b.flags.push((flag.to_string(), Some(value)));
        }
    };
    if let Some(n) = v.context {
        give("context", n.to_string());
    }
    if let Some(n) = v.users {
        give("users", n.to_string());
    }
    if v.template.is_some() {
        give("chat-template", template_file(dir, &v.name).to_string_lossy().into_owned());
    }
    for (field, x) in &v.params {
        let flag = field.replace('_', "-");
        if crate::cmdtable::flag(&flag).is_some() && !matches!(x, Value::Array(_)) {
            give(&flag, x.to_string());
        }
    }
    // (its adapter, under its own name: a request to the variant runs with it, src/lora.rs)
    if let Some(l) = v.lora_flag() {
        b.flags.push(("lora".to_string(), Some(l)));
    }
    Some((b, v))
}

// ---- the commands -------------------------------------------------------------------------------------------------------------------------------------------

/// `glyd create NAME -f FILE` (or `--file FILE`): the variant NAME from an Ollama Modelfile.
pub fn create_cmd(a: &crate::args::Args) -> i32 {
    let m = Manifest::load();
    let Some(name) = a.pos.get(1).filter(|n| *n != "-f") else {
        eprintln!("glyd create: NAME -f MODELFILE (a variant: a base model with a system prompt, sampling defaults, a template; docs/service.md)");
        return 1;
    };
    let file = a.flag("file").map(str::to_string).or_else(|| a.pos.iter().position(|w| w == "-f").and_then(|i| a.pos.get(i + 1).cloned()));
    let Some(file) = file else {
        eprintln!("glyd create: the Modelfile: -f FILE");
        return 1;
    };
    let made = std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}")).and_then(|t| parse_modelfile(&t).map_err(|e| format!("{file}: {e}")));
    // (an adapter's directory written relative to the Modelfile, as Ollama reads it, kept by its whole path)
    let made = made.map(|mut v| {
        if let Some(a) = v.adapter.clone().filter(|a| !Path::new(a).is_absolute()) {
            let p = Path::new(&file).parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf).join(a);
            if p.exists() {
                v.adapter = Some(std::fs::canonicalize(&p).unwrap_or(p).to_string_lossy().into_owned());
            }
        }
        v
    });
    let saved = made.and_then(|mut v| {
        v.name = name.clone();
        save_in(&dir(), &v, &m).map(|_| v)
    });
    match saved {
        Ok(v) => {
            println!("Made the variant {} over {} (glyd show {} says what it holds; glyd serve {} serves it)", v.name, v.from, v.name, v.name);
            0
        }
        Err(e) => {
            eprintln!("glyd create: {e}");
            1
        }
    }
}

/// `glyd cp SOURCE DEST`: `copy_in`.
pub fn cp_cmd(a: &crate::args::Args) -> i32 {
    let (Some(src), Some(dst)) = (a.pos.get(1), a.pos.get(2)) else {
        eprintln!("glyd cp: SOURCE DEST (a variant, or a model, under a second name)");
        return 1;
    };
    match copy_in(&dir(), src, dst, &Manifest::load()) {
        Ok(v) => {
            println!("Copied {src} to {} (over {})", v.name, v.from);
            0
        }
        Err(e) => {
            eprintln!("glyd cp: {e}");
            1
        }
    }
}

/// `glyd show NAME`: a variant's Modelfile, or what a model's name stands for (its repo and level, and whether it is downloaded).
pub fn show_cmd(a: &crate::args::Args) -> i32 {
    let m = Manifest::load();
    let Some(name) = a.pos.get(1) else {
        eprintln!("glyd show: a variant's or a model's name");
        return 1;
    };
    if let Some(v) = load_in(&dir(), name, &m) {
        print!("{}", v.modelfile());
        return 0;
    }
    match crate::service::hub_model(name, &m) {
        Ok((repo, level)) => {
            let here = crate::models::scan(&crate::hub::hub_cache(), &m).iter().any(|l| l.repo == repo && l.part.is_none());
            println!(
                "{name}: the model {repo}{}, {}",
                level.map(|l| format!(" at level {l}")).unwrap_or_default(),
                if here { "downloaded" } else { "not downloaded (glyd pull downloads it)" }
            );
            // (a repo of GGUF files in a converter's merged form: said, with where the release is)
            let at = crate::hub::hub_cache().join(format!("models--{}", repo.replace('/', "--")));
            if let Some(m) = crate::models::gguf_merged(&at) {
                println!("{name}: {}", crate::gguf::merged_words(m));
            }
            0
        }
        Err((_, why)) => {
            eprintln!("glyd show: {why}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "# a helper\nFROM qwen3:8b\nPARAMETER temperature 0.2\nPARAMETER stop \"<|im_end|>\"\nPARAMETER stop END\nPARAMETER num_ctx 8192\n\
                        PARAMETER num_predict -1\nPARAMETER repeat_penalty 1.1\nSYSTEM \"\"\"You answer in French.\nBriefly.\"\"\"\nMESSAGE user Hi\nMESSAGE assistant \"Bonjour.\"\n";

    /// An Ollama Modelfile read as a variant: its base, its parameters by the request fields they are (num_ctx the server's context, num_predict -1 nothing),
    /// its system prompt over lines and its messages; written back as a Modelfile it reads as the same variant, and kept as JSON it is the same too. What Glyd
    /// does not take is named, with its line.
    #[test]
    fn a_modelfile_is_read_and_what_glyd_does_not_take_is_named() {
        let v = parse_modelfile(FILE).unwrap();
        assert_eq!(v.from, "qwen3:8b");
        assert_eq!(
            v.params,
            vec![("temperature".to_string(), json!(0.2)), ("stop".to_string(), json!(["<|im_end|>", "END"])), ("repetition_penalty".to_string(), json!(1.1))]
        );
        assert_eq!((v.context, v.system.as_deref()), (Some(8192), Some("You answer in French.\nBriefly.")));
        assert_eq!(v.messages, vec![("user".to_string(), "Hi".to_string()), ("assistant".to_string(), "Bonjour.".to_string())]);
        let named = Variant { name: "fr".into(), ..v.clone() };
        assert_eq!(Variant { name: "fr".into(), ..parse_modelfile(&named.modelfile()).unwrap() }, named);
        assert_eq!(Variant::from_json(&named.to_json()).unwrap(), named);
        for (text, says) in [
            ("FROM qwen3\nTEMPLATE \"\"\"{{ if .System }}{{ .System }}{{ end }}{{ .Prompt }}\"\"\"\n", "line 2: TEMPLATE is a Go template"),
            ("FROM qwen3\nADAPTER ./lora.gguf\n", "line 2: ADAPTER ./lora.gguf: a GGUF adapter"),
            ("FROM qwen3\n\nPARAMETER num_gpu 1\n", "line 3: PARAMETER num_gpu: a parameter Glyd's variants do not take"),
            ("FROM qwen3\nPARAMETER temperature hot\n", "PARAMETER temperature: \"hot\" is not a number"),
            ("FROM ./model.gguf\n", "line 1: FROM ./model.gguf: a variant is over a model"),
            ("FROM qwen3\nREQUIRES 0.9\n", "line 2: REQUIRES: not an instruction"),
            ("FROM qwen3\nMESSAGE robot hi\n", "MESSAGE robot"),
            ("PARAMETER top_k 4\n", "no FROM"),
            ("FROM qwen3\nSYSTEM \"\"\"open\n", "not closed"),
        ] {
            let e = parse_modelfile(text).unwrap_err();
            assert!(e.contains(says), "{text:?}: {e}");
        }
        // a Jinja template is taken
        assert!(parse_modelfile("FROM qwen3\nTEMPLATE \"\"\"{% for m in messages %}{{ m.content }}{% endfor %}\"\"\"\n").unwrap().template.is_some());
        // an adapter: kept as written, written back, and its server is its own
        let ad = Variant { name: "sql".into(), ..parse_modelfile("FROM qwen3\nADAPTER org/sql-lora\n").unwrap() };
        assert_eq!((ad.adapter.as_deref(), ad.own_server(), ad.lora_flag().as_deref()), (Some("org/sql-lora"), true, Some("sql=org/sql-lora")));
        assert_eq!(Variant { name: "sql".into(), ..parse_modelfile(&ad.modelfile()).unwrap() }, ad);
        assert_eq!(Variant::from_json(&ad.to_json()).unwrap(), ad);
        // Ollama's /api/create: its fields, a field it does not take named
        let c = from_create(&json!({"model": "x", "from": "qwen3:8b", "system": "S", "parameters": {"temperature": 0.5, "stop": ["a", "b"], "num_ctx": 4096}}))
            .unwrap();
        assert_eq!((c.system.as_deref(), c.context, c.params.len()), (Some("S"), Some(4096), 2));
        assert!(from_create(&json!({"model": "x", "from": "qwen3", "files": {"a.gguf": "sha256:0"}})).unwrap_err().starts_with("files:"));
        assert!(from_create(&json!({"model": "x", "from": "qwen3", "adapters": {}})).unwrap_err().starts_with("adapters:"));
        assert_eq!(from_create(&json!({"modelfile": "FROM qwen3:8b\nSYSTEM hi\n"})).unwrap().system.as_deref(), Some("hi"));
    }

    /// The variant's defaults go into a request where it says nothing itself, for each API: a system prompt where it has none, the messages before its own,
    /// each sampling default it does not set (Ollama's in `options`, by Ollama's names).
    #[test]
    fn a_variant_s_defaults_go_into_a_request_that_does_not_set_them() {
        let v = Variant { name: "fr".into(), ..parse_modelfile(FILE).unwrap() };
        let go = |path: &str, body: Value| -> Value { serde_json::from_slice(&v.apply(path, body.to_string().as_bytes())).unwrap() };
        let chat = go("/v1/chat/completions", json!({"messages": [{"role": "user", "content": "q"}], "temperature": 0.9}));
        assert_eq!(chat["messages"][0], json!({"role": "system", "content": "You answer in French.\nBriefly."}));
        assert_eq!((chat["messages"][1]["content"].clone(), chat["messages"][3]["content"].clone()), (json!("Hi"), json!("q")));
        assert_eq!(
            (chat["temperature"].clone(), chat["stop"].clone(), chat["repetition_penalty"].clone()),
            (json!(0.9), json!(["<|im_end|>", "END"]), json!(1.1))
        );
        // the request's own system prompt stays, and is the only one
        let own = go("/v1/chat/completions", json!({"messages": [{"role": "system", "content": "mine"}, {"role": "user", "content": "q"}]}));
        assert_eq!(own["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "system").count(), 1);
        let ollama = go("/api/chat", json!({"messages": [{"role": "user", "content": "q"}], "options": {"temperature": 0}}));
        assert_eq!((ollama["options"]["temperature"].clone(), ollama["options"]["repeat_penalty"].clone()), (json!(0), json!(1.1)));
        assert_eq!(go("/api/generate", json!({"prompt": "q"}))["system"], json!("You answer in French.\nBriefly."));
        let anthropic = go("/v1/messages", json!({"max_tokens": 9, "messages": [{"role": "user", "content": "q"}]}));
        assert_eq!(
            (anthropic["system"].as_str().is_some(), anthropic["stop_sequences"].clone(), anthropic.get("repetition_penalty")),
            (true, json!(["<|im_end|>", "END"]), None)
        );
        assert_eq!(anthropic["messages"].as_array().unwrap().len(), 3);
        assert_eq!(go("/v1/responses", json!({"input": "q"}))["instructions"], json!("You answer in French.\nBriefly."));
        assert_eq!(v.apply("/tokenize", b"{\"prompt\":\"q\"}"), b"{\"prompt\":\"q\"}");
        assert_eq!(v.apply("/v1/chat/completions", b"not json"), b"not json");
    }

    /// The store: a variant kept under its name (with its template beside it), listed, copied (a model copied is a variant over it), taken out; a name that is a
    /// model's, a path or nothing is refused, and so is a base that is a path.
    #[test]
    fn variants_are_kept_copied_and_taken_out_of_a_store() {
        let m = Manifest::load();
        let d = std::env::temp_dir().join(format!("glyd-variants-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        let v =
            Variant { name: "fr:latest".into(), template: Some("{% for m in messages %}{{ m.content }}{% endfor %}".into()), ..parse_modelfile(FILE).unwrap() };
        save_in(&d, &v, &m).unwrap();
        assert!(template_file(&d, "fr").is_file());
        let back = load_in(&d, "fr:latest", &m).unwrap();
        assert_eq!((back.name.as_str(), back.from.as_str(), back.context), ("fr", "qwen3:8b", Some(8192)));
        assert!(back.own_server());
        assert_eq!(copy_in(&d, "fr", "fr2", &m).unwrap().system, v.system);
        let alias = copy_in(&d, "qwen3:8b", "mine", &m).unwrap();
        assert_eq!((alias.from.as_str(), alias.own_server()), ("qwen3:8b", false));
        assert_eq!(list_in(&d, &m).iter().map(|v| v.name.as_str()).collect::<Vec<_>>(), ["fr", "fr2", "mine"]);
        for bad in ["qwen3", "a/b", "../x", "", "x:y", ".x"] {
            assert!(save_in(&d, &Variant { name: bad.into(), from: "qwen3".into(), ..Variant::default() }, &m).is_err(), "{bad}");
        }
        assert!(save_in(&d, &Variant { name: "p".into(), from: "/etc/passwd".into(), ..Variant::default() }, &m).is_err());
        assert!(save_in(&d, &Variant { name: "t".into(), from: "qwen3".into(), template: Some("{% if %}".into()), ..Variant::default() }, &m).is_err());
        // (an adapter by a directory that holds none, or by a relative path, is refused; by a Hub id it is kept, and `glyd serve` serves it under the variant's name)
        for bad in ["./lora", "/nonexistent/lora"] {
            let v = Variant { name: "a".into(), from: "qwen3".into(), adapter: Some(bad.into()), ..Variant::default() };
            assert!(save_in(&d, &v, &m).unwrap_err().contains("ADAPTER"), "{bad}");
        }
        save_in(&d, &Variant { name: "sql".into(), from: "qwen3:8b".into(), adapter: Some("org/sql-lora".into()), ..Variant::default() }, &m).unwrap();
        let (b, _) = serve_args(&crate::args::Args::from(["serve", "sql"].map(String::from)), &d, &m).unwrap();
        assert_eq!((b.pos[1].as_str(), b.flag("lora")), ("qwen3:8b", Some("sql=org/sql-lora")));
        assert!(remove_in(&d, "fr", &m) && !remove_in(&d, "fr", &m) && !template_file(&d, "fr").exists());
        // `glyd serve NAME`: the base, with the variant's settings as flags the command line did not give
        let a = crate::args::Args::from(["serve", "fr2", "--context", "1024"].map(String::from));
        let (b, served) = serve_args(&a, &d, &m).unwrap();
        assert_eq!(served.name, "fr2");
        assert_eq!((b.pos[1].as_str(), b.flag("context"), b.flag("temperature")), ("qwen3:8b", Some("1024"), Some("0.2")));
        assert!(b.flag("chat-template").is_some_and(|f| Path::new(f) == template_file(&d, "fr2")));
        let _ = std::fs::remove_dir_all(&d);
    }
}
