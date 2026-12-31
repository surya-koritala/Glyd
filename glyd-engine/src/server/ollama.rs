//! Ollama's REST API, for the programs that talk to Ollama (Open WebUI, Continue, LangChain, `ollama` libraries): `POST /api/chat` and `/api/generate` (a stream of JSON lines, or one object where `stream` is false),
//! `GET /api/tags`, `/api/ps`, `/api/version`, `POST /api/show`, `/api/pull`, `DELETE /api/delete`. A request is turned into the chat (or plain) request it is the same as (`chat_of`, `generate_of`: the `options` as
//! the fields they are, `format` the response format, `think` the template's thinking), made ready and run as any chat request is (`start_as`: its refusals, its grammar, its tools, its window), and the reply is written in
//! Ollama's form. The server holds one model: a request that names another is answered by it, as the OpenAI endpoints do, and the model list is that one.

use super::*;
use tools::obj;

/// A body of one JSON object, as Ollama's server reads it.
fn parse_body(req: &Req) -> std::result::Result<Value, String> {
    // (a compressed body inflated, as the other APIs'; any Content-Type, as Ollama takes it)
    let body = super::body_of(req).map_err(|e| e.1)?;
    let blank = body.iter().all(u8::is_ascii_whitespace);
    let v = super::read_json(req, body);
    match v {
        Some(v @ Value::Object(_)) => Ok(v),
        _ if blank => Ok(Value::Object(vec![])),
        _ => Err("invalid JSON".to_string()),
    }
}

/// `{"error": "..."}`, as Ollama says what went wrong.
fn fail(s: &mut dyn Conn, cors: &str, code: u16, msg: &str) {
    respond_with(s, code, "application/json; charset=utf-8", &super::retry_headers(cors, code, msg), format!("{{\"error\":{}}}", jstr(msg)).as_bytes());
}

fn ok(s: &mut dyn Conn, cors: &str, body: &str) {
    respond_with(s, 200, "application/json; charset=utf-8", cors, body.as_bytes());
}

/// A time as Ollama stamps it (`created_at`: RFC 3339 with the fraction).
fn stamp() -> String {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    let t = rfc3339(d.as_secs());
    format!("{}.{:06}Z", &t[..t.len() - 1], d.subsec_micros())
}

/// The manifest of the model names (`models.json`, `glyd pull`'s), read once.
fn manifest() -> &'static crate::models::Manifest {
    static M: std::sync::OnceLock<crate::models::Manifest> = std::sync::OnceLock::new();
    M.get_or_init(crate::models::Manifest::load)
}

/// A name with its separators as `/`: a Windows path (`C:\Users\me\models\Qwen3-8B`) is one the same as a Unix one.
fn unix(name: &str) -> String {
    name.replace('\\', "/")
}

/// Whether a name is a path (written with `/`): rooted, relative with a dot, under `~`, or a Windows drive's (`C:/`).
fn is_path(name: &str) -> bool {
    let b = name.as_bytes();
    name.starts_with(['/', '~'])
        || name.starts_with("./")
        || name.starts_with("../")
        || (b.len() > 2 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'/')
}

/// The last name of a path (a trailing separator ignored).
fn last_name(name: &str) -> &str {
    name.trim_end_matches('/').rsplit('/').next().unwrap_or(name)
}

/// The Hub repo (`ORG/NAME`) a served model's name is: the repo of a Hub cache's directory, or a name that is one (a level's tag, `:linnet`, cut); None for a path or a name that is neither.
fn repo_of(name: &str) -> Option<String> {
    let name = &unix(name);
    if let Some(repo) = name.split('/').find_map(|p| p.strip_prefix("models--")) {
        return Some(repo.replace("--", "/"));
    }
    let base = name.split(':').next().unwrap_or(name);
    (base.matches('/').count() == 1 && !base.starts_with(['/', '.', '~']) && !base.ends_with('/')).then(|| base.to_string())
}

/// The folder of the cache a model served by the name it was given stands for (a GGUF's, a quantized checkpoint's: `plan::note_folder`), else the name:
/// Ollama's names, digests and details are made from the folder, as they were before the server named the model as given.
fn folder_of(name: &str) -> String {
    crate::plan::folder_for(name).unwrap_or_else(|| name.to_string())
}

/// The GGUF a served directory was made from (`gguf::materialize` writes `gguf-source.json` beside the config, with the file's name): the model's name without its file's `.gguf`, a split's part count and a quantization
/// tag (`Qwen3-8B-BF16.gguf` is `Qwen3-8B`), and that tag lowercased (`bf16`). None where the name is not such a directory (a level's `:linnet` after it is not part of the directory).
fn gguf_of(name: &str) -> Option<(String, Option<String>)> {
    let name = folder_of(name);
    let name = name.as_str();
    static CACHE: std::sync::Mutex<Vec<(String, Option<(String, Option<String>)>)>> = std::sync::Mutex::new(Vec::new());
    if let Some((_, hit)) = CACHE.lock().ok()?.iter().find(|(n, _)| n == name) {
        return hit.clone();
    }
    let dir = std::path::Path::new(name);
    let dir = if dir.is_dir() { dir } else { std::path::Path::new(name.rsplit_once(':').map_or(name, |(d, _)| d)) };
    let found = std::fs::read_to_string(dir.join("gguf-source.json"))
        .ok()
        .and_then(|t| json::parse(&t).ok())
        .and_then(|v| v.get("file").and_then(Value::as_str).map(str::to_string))
        .map(|file| {
            let file = file.split(" (").next().unwrap_or(&file);
            let stem = file.strip_suffix(".gguf").or_else(|| file.strip_suffix(".GGUF")).unwrap_or(file);
            // (the file's quantization is its last words: `-BF16`, `.F16`, `-Q4_K_M`)
            match crate::gguf::quant_of(file) {
                Some(q) if stem.len() > q.len() + 1 => (stem[..stem.len() - q.len() - 1].to_string(), Some(q)),
                _ => (stem.to_string(), None),
            }
        });
    if let Ok(mut c) = CACHE.lock() {
        if c.len() < 16 {
            c.push((name.to_string(), found.clone()));
        }
    }
    found
}

/// The short name the manifest has for a model by its repo's own name (`Qwen3-8B` of `Qwen/Qwen3-8B`): `qwen3:8b`.
fn short_by_repo_name(model: &str) -> Option<String> {
    manifest().families.iter().find_map(|f| {
        f.models.iter().find(|e| e.repo.rsplit('/').next().is_some_and(|n| n.eq_ignore_ascii_case(model))).map(|e| format!("{}:{}", f.name, e.size))
    })
}

/// The name the model has in the list: its short name in the manifest as Ollama writes one (`qwen3:8b`), else the repo (`Qwen/Qwen3-8B`) of a Hub cache's directory or the last name of a path, with a tag
/// (`:latest`) where it has none, as Ollama's names all have one.
pub(super) fn listed_name(name: &str) -> String {
    let name = folder_of(name);
    let name = name.as_str();
    // a GGUF served as a checkpoint: by its file's name, its short name in the manifest where it is a model's, and its quantization as the tag (`qwen3:8b-bf16`, `my-model:f16`)
    if let Some((model, quant)) = gguf_of(name) {
        return match (short_by_repo_name(&model), quant) {
            (Some(short), Some(q)) => format!("{short}-{q}"),
            (Some(short), None) => short,
            (None, Some(q)) => format!("{}:{q}", model.to_ascii_lowercase()),
            (None, None) => format!("{}:latest", model.to_ascii_lowercase()),
        };
    }
    let path = unix(name);
    if let Some(repo) = repo_of(name) {
        let found =
            manifest().families.iter().find_map(|f| f.models.iter().find(|e| e.repo.eq_ignore_ascii_case(&repo)).map(|e| format!("{}:{}", f.name, e.size)));
        if let Some(short) = found {
            return short;
        }
    }
    let base = match repo_of(name) {
        Some(repo) if !name.contains(':') || is_path(&path) => repo,
        _ if is_path(&path) => last_name(&path).to_string(),
        _ => name.to_string(),
    };
    if base.contains(':') {
        base
    } else {
        format!("{base}:latest")
    }
}

/// The model's family by its name (what `details.family` and the keys of `model_info` say): the ones Glyd serves, else `glyd`.
fn family(name: &str) -> &'static str {
    let n = name.to_ascii_lowercase();
    [("qwen", "qwen3"), ("gemma", "gemma"), ("glm", "glm"), ("kimi", "kimi"), ("deepseek", "deepseek"), ("muse", "muse"), ("nemotron", "nemotron")]
        .into_iter()
        .find(|(k, _)| n.contains(k))
        .map_or("glyd", |(_, f)| f)
}

/// The size in the name (`8B`, `0.6B`, `27b`) as Ollama writes it (`8B`), or empty.
fn parameter_size(name: &str) -> String {
    let n = listed_name(name);
    let b = n.as_bytes();
    for i in 0..b.len() {
        if b[i].eq_ignore_ascii_case(&b'b') && i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).map_or(true, |c| !c.is_ascii_alphanumeric()) {
            let start = (0..i).rev().take_while(|&j| b[j].is_ascii_digit() || b[j] == b'.').last().unwrap_or(i);
            if !(start > 0 && b[start - 1].is_ascii_alphabetic()) {
                return format!("{}B", &n[start..i]);
            }
        }
    }
    String::new()
}

/// Whether a name asks for the model that is served: the same repo, with a tag or without, in any case, a name that ends the served one's, or a short name of the manifest (`qwen3:8b`, `qwen3`) that is its repo.
fn is_served(asked: &str, name: &str) -> bool {
    // (the name the model is served by, as it was given)
    if asked.eq_ignore_ascii_case(name) {
        return true;
    }
    let name = folder_of(name);
    let name = name.as_str();
    let norm = |n: &str| repo_of(n).unwrap_or_else(|| last_name(&unix(n)).trim_end_matches(":latest").to_string()).to_ascii_lowercase();
    let (a, b) = (norm(asked), norm(name));
    if a == b || b.rsplit('/').next() == Some(a.as_str()) {
        return true;
    }
    // a GGUF: its listed name, the same without its quantization (`qwen3:8b` for `qwen3:8b-bf16`), the file's own model name, and a short name of the manifest that is the model's
    if let Some((model, quant)) = gguf_of(name) {
        let (listed, asked) = (listed_name(name).to_ascii_lowercase(), asked.to_ascii_lowercase());
        let asked = asked.trim_end_matches(":latest");
        let short = short_by_repo_name(&model);
        return asked == listed
            || listed.starts_with(&format!("{asked}-"))
            || asked.rsplit('/').next() == Some(model.to_ascii_lowercase().as_str())
            || quant.is_some_and(|q| asked.rsplit('/').next() == Some(format!("{}-{q}", model.to_ascii_lowercase()).as_str()))
            || short.is_some_and(|s| s == asked || crate::models::resolve(asked, manifest()).ok().flatten().is_some_and(|r| r.name == s));
    }
    match (crate::models::resolve(asked, manifest()), repo_of(name)) {
        (Ok(Some(r)), Some(served)) => r.repo.eq_ignore_ascii_case(&served),
        _ => false,
    }
}

fn digest(name: &str) -> String {
    let name = folder_of(name);
    let name = name.as_str();
    use sha2::{Digest, Sha256};
    Sha256::digest(name.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// A model's details as the list and the show give them.
fn details(name: &str) -> String {
    let fam = family(name);
    let gguf = gguf_of(name);
    format!(
        "{{\"parent_model\":\"\",\"format\":\"{}\",\"family\":\"{fam}\",\"families\":[\"{fam}\"],\"parameter_size\":{},\"quantization_level\":{}}}",
        if gguf.is_some() { "gguf" } else { "glyd" },
        jstr(&parameter_size(name)),
        jstr(&gguf.and_then(|(_, q)| q).map_or(String::new(), |q| q.to_ascii_uppercase()))
    )
}

/// The model as `/api/tags` and `/api/ps` list it.
fn model_entry(sh: &Shared, extra: &str) -> String {
    let name = listed_name(&sh.name);
    let size = sh.rt.info.get().and_then(|i| i.held.as_ref()).map_or(0, |h| h.weights);
    format!(
        "{{\"name\":{0},\"model\":{0},\"modified_at\":\"{1}\",\"size\":{size},\"digest\":\"{2}\",\"details\":{3}{extra}}}",
        jstr(&name),
        stamp(),
        digest(&sh.name),
        details(&sh.name)
    )
}

/// What a model that writes text can do by its chat template.
fn of_template(chat: &Chat) -> Vec<&'static str> {
    let mut c = vec!["completion"];
    // (a template that takes tools and writes calls the server reads: by a row of the table, or one derived from it)
    if chat.mentions("tools") && chat.tools_refused().is_none() {
        c.push("tools");
    }
    if chat.mentions("enable_thinking") || chat.mentions("<think>") {
        c.push("thinking");
    }
    c
}

/// What the model can do, as `/api/show` says (and the clients read to offer tools, thinking or images): from its template and what the server loaded.
pub(super) fn capabilities(sh: &Shared) -> Vec<&'static str> {
    // (an embedding model gives vectors alone, and a reranker scores alone: no Ollama capability names it, and its clients offer it nothing else)
    match sh.rt.embedding.get() {
        Some(e) if e.rank.is_some() => return vec!["rerank"],
        Some(_) => return vec!["embedding"],
        None => {}
    }
    let mut c = sh.chat.as_ref().map_or(vec!["completion"], of_template);
    if crate::vision::PREP.get().is_some() {
        c.push("vision");
    }
    if crate::audio::PREP.get().is_some() {
        c.push("audio");
    }
    if super::fim_tokens(&sh.tok).is_some() {
        c.push("insert");
    }
    c
}

/// The server's defaults as Ollama's `parameters` text has a model's: a line a parameter, its name padded to thirty columns, then its value (the context, and the
/// sampling a request that sets none gets).
fn parameters(sh: &Shared) -> String {
    let d = &sh.defaults;
    let mut lines = vec![("num_ctx", sh.window.to_string()), ("temperature", d.temperature.to_string()), ("top_p", d.top_p.to_string())];
    if d.top_k > 0 {
        lines.push(("top_k", d.top_k.to_string()));
    }
    if d.min_p > 0.0 {
        lines.push(("min_p", d.min_p.to_string()));
    }
    lines.push(("repeat_penalty", d.repetition_penalty.to_string()));
    lines.iter().map(|(k, v)| format!("{k:<30} {v}")).collect::<Vec<_>>().join("\n")
}

/// `/api/show`'s answer: what `/v1/glyd/info` says of the model (#574), in Ollama's shape: its `capabilities` (the same list), its `parameters` (the defaults), its
/// context, and the chat template's own text as `model_info` has a GGUF's, under `tokenizer.chat_template` (`template` is Ollama's Go template, which this server has
/// none of: a prompt is written by the model's own template).
fn show(sh: &Shared) -> String {
    let (name, fam) = (listed_name(&sh.name), family(&sh.name));
    let caps: Vec<String> = capabilities(sh).iter().map(|c| format!("\"{c}\"")).collect();
    let template = sh.chat.as_ref().map_or(String::new(), |c| format!(",\"tokenizer.chat_template\":{}", jstr(c.source())));
    format!(
        "{{\"license\":\"\",\"modelfile\":{},\"parameters\":{},\"template\":\"{{{{ .Prompt }}}}\",\"details\":{},\"model_info\":{{\"general.architecture\":\"{fam}\",\"general.basename\":{},\"{fam}.context_length\":{},\"glyd.vocabulary_size\":{}{template}}},\"capabilities\":[{}],\"modified_at\":\"{}\"}}",
        jstr(&format!("# Modelfile generated by glyd\nFROM {name}\n")),
        jstr(&parameters(sh)),
        details(&sh.name),
        jstr(&name),
        sh.window,
        sh.vocab,
        caps.join(","),
        stamp()
    )
}

/// `/api/show`'s answer for a model that is not loaded, from its files in `dir`: what it can do by its chat template, and the context that it was made for. Ollama says it so
/// too, and its clients ask it of every model they list: a model is not loaded to be described. None: the files do not say it (a model with no chat template, as an embedding model).
pub(crate) fn show_of_files(name: &str, dir: &std::path::Path) -> Option<String> {
    // (a GGUF says it all itself: the files of a repo of them are one model at several sizes)
    let ends = |p: &std::path::PathBuf| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    let gguf = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(ends).min();
    let (template, context) = if let Some(file) = gguf {
        let f = crate::gguf::File::open(&file).ok()?;
        let arch = f.gguf.str("general.architecture")?.to_string();
        let context = f.gguf.get(&format!("{arch}.context_length")).and_then(crate::gguf::Value::as_u64);
        (Chat::from_template(f.gguf.str("tokenizer.chat_template")?).ok()?, context)
    } else {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).ok()?).ok()?;
        let context = [&v["text_config"], &v].iter().find_map(|c| c["max_position_embeddings"].as_u64());
        (Chat::load(dir).ok()??, context)
    };
    let (name, fam) = (listed_name(name), family(name));
    let caps: Vec<String> = of_template(&template).iter().map(|c| format!("\"{c}\"")).collect();
    let context = context.map_or(String::new(), |n| format!(",\"{fam}.context_length\":{n}"));
    Some(format!(
        "{{\"license\":\"\",\"modelfile\":{},\"parameters\":\"\",\"template\":\"{{{{ .Prompt }}}}\",\"details\":{},\"model_info\":{{\"general.architecture\":\"{fam}\",\"general.basename\":{}{context},\"tokenizer.chat_template\":{}}},\"capabilities\":[{}],\"modified_at\":\"{}\"}}",
        jstr(&format!("# Modelfile generated by glyd\nFROM {name}\n")),
        details(&name),
        jstr(&name),
        jstr(template.source()),
        caps.join(","),
        stamp()
    ))
}

/// An `options` number as the field of the chat request that has it.
fn set_options(o: &mut Vec<(&'static str, Value)>, opts: Option<&Value>) -> std::result::Result<(), String> {
    let Some(opts) = opts.filter(|v| **v != Value::Null) else { return Ok(()) };
    if !matches!(opts, Value::Object(_)) {
        return Err("options must be an object".to_string());
    }
    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("seed", "seed"),
        ("repeat_penalty", "repetition_penalty"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("stop", "stop"),
        // (the later samplers, by the names Ollama's options and llama.cpp's fields share)
        ("repeat_last_n", "repeat_last_n"),
        ("typical_p", "typical_p"),
        ("mirostat", "mirostat"),
        ("mirostat_tau", "mirostat_tau"),
        ("mirostat_eta", "mirostat_eta"),
        ("top_n_sigma", "top_n_sigma"),
        ("xtc_probability", "xtc_probability"),
        ("xtc_threshold", "xtc_threshold"),
        ("dry_multiplier", "dry_multiplier"),
        ("dry_base", "dry_base"),
        ("dry_allowed_length", "dry_allowed_length"),
        ("dry_penalty_last_n", "dry_penalty_last_n"),
        ("dry_sequence_breakers", "dry_sequence_breakers"),
        ("dynatemp_range", "dynatemp_range"),
        ("dynatemp_exponent", "dynatemp_exponent"),
        ("adaptive_target", "adaptive_target"),
        ("adaptive_decay", "adaptive_decay"),
        ("samplers", "samplers"),
        // (the prompt's tokens a shift keeps: llama.cpp's `n_keep`, `overflow::kept`)
        ("num_keep", "n_keep"),
    ] {
        if let Some(x) = opts.get(from).filter(|x| **x != Value::Null) {
            o.push((to, x.clone()));
        }
    }
    // (`num_predict`: -1 is no limit and -2 fills the context; 0 is no limit here too)
    if let Some(n) = opts.get("num_predict").and_then(Value::as_i64).filter(|&n| n > 0) {
        o.push(("max_tokens", Value::from(n as u64)));
    }
    // (`num_ctx`: the context the request is held to, up to the server's own (`server::window_of`); the model is not loaded again for it)
    if let Some(n) = opts.get("num_ctx").and_then(Value::as_i64) {
        o.push(("num_ctx", Value::Number(n.to_string())));
    }
    Ok(())
}

/// What the reply says of a `num_ctx` past the server's context (`,"num_ctx":{"asked":A,"used":C}`): the model is not loaded again for it, as Ollama's would be,
/// and the request had the server's context. Nothing where the request asked for none, or for one the server's holds.
fn wider(sh: &Shared, o: &Value) -> String {
    match super::num_ctx_of(o).filter(|&n| n > sh.window) {
        Some(n) => format!(",\"num_ctx\":{{\"asked\":{n},\"used\":{}}}", sh.window),
        None => String::new(),
    }
}

/// `format` as a response format: `"json"` any JSON object, a JSON schema that schema; an empty one nothing.
fn set_format(o: &mut Vec<(&'static str, Value)>, f: Option<&Value>) -> std::result::Result<(), String> {
    match f {
        None | Some(Value::Null) => {}
        Some(Value::String(t)) if t.is_empty() => {}
        Some(Value::String(t)) if t == "json" => o.push(("response_format", obj(vec![("type", Value::from("json_object"))]))),
        Some(sch @ Value::Object(_)) => o.push((
            "response_format",
            obj(vec![("type", Value::from("json_schema")), ("json_schema", obj(vec![("name", Value::from("format")), ("schema", sch.clone())]))]),
        )),
        Some(_) => return Err("invalid format: expected \"json\" or a JSON schema".to_string()),
    }
    Ok(())
}

/// `think`: true or false, or a level (`low`, `medium`, `high`) for the models that take one.
fn set_think(o: &mut Vec<(&'static str, Value)>, think: Option<&Value>) {
    match think {
        Some(Value::Bool(b)) => o.push(("chat_template_kwargs", obj(vec![("enable_thinking", Value::Bool(*b))]))),
        Some(Value::String(l)) if !l.is_empty() => o.push(("reasoning_effort", Value::from(l.as_str()))),
        _ => {}
    }
}

/// `truncate` and `shift`, as Ollama's requests have them: a prompt too long for the context loses its oldest turns unless `truncate` is false (the chat form's
/// `truncate_prompt_tokens` -1), and a reply goes on past the context's end where `shift` is true (`overflow::drive_shifting`; off unless asked for).
fn set_overflow(o: &mut Vec<(&'static str, Value)>, v: &Value) {
    if v.get("truncate").and_then(Value::as_bool) != Some(false) {
        o.push(("truncate_prompt_tokens", Value::Number("-1".to_string())));
    }
    if v.get("shift").and_then(Value::as_bool) == Some(true) {
        o.push(("shift", Value::Bool(true)));
    }
    // (not Ollama's: llama.cpp's `return_progress`, a line with `prompt_progress` while the prompt is read; and vLLM's `priority`, read where the server serves
    // by priority)
    for k in ["return_progress", "priority"] {
        if let Some(x) = v.get(k) {
            o.push((k, x.clone()));
        }
    }
    // (not Ollama's either: llama.cpp's `n_keep` and `n_discard`, what a shift keeps and drops; `options.num_keep` is Ollama's `n_keep`)
    for k in ["n_keep", "n_discard"] {
        if let Some(x) = v.get(k).filter(|x| **x != Value::Null) {
            o.retain(|(n, _)| *n != k);
            o.push((k, x.clone()));
        }
    }
}

/// The images of a message (base64, as the Ollama libraries send them) as image parts after its text. Ollama sends a clip of audio in the same list, told
/// apart by its bytes (`audio::sniff`: a WAV or MP3 file, as Ollama's `DetectMediaKind` tells them): such an entry is an `input_audio` part.
fn with_images(text: &str, images: Option<&Value>) -> Value {
    let list = images.and_then(Value::as_array).unwrap_or(&[]);
    if list.is_empty() {
        return Value::from(text);
    }
    let mut parts = vec![obj(vec![("type", Value::from("text")), ("text", Value::from(text))])];
    for i in list.iter().filter_map(Value::as_str) {
        // (the first bytes of bare base64 say what it is: 24 characters are 18 bytes)
        let head = i.get(..i.len().min(24)).map_or(Vec::new(), |h| crate::vision::base64_within(h, 64, "a blob").unwrap_or_default());
        if i.starts_with("data:audio/") || (!i.starts_with("data:") && !i.starts_with("http") && crate::audio::sniff(&head).is_some()) {
            parts.push(obj(vec![("type", Value::from("input_audio")), ("input_audio", obj(vec![("data", Value::from(i))]))]));
            continue;
        }
        let url = if i.starts_with("data:") || i.starts_with("http") { i.to_string() } else { format!("data:image/png;base64,{i}") };
        parts.push(obj(vec![("type", Value::from("image_url")), ("image_url", obj(vec![("url", Value::String(url))]))]));
    }
    Value::Array(parts)
}

/// `/api/chat`'s request as the chat request it is.
pub(super) fn chat_of(v: &Value) -> std::result::Result<Value, String> {
    let list = v.get("messages").and_then(Value::as_array).ok_or("messages: Field required")?;
    let mut msgs = Vec::new();
    // (the ids of the calls the assistant made, by name, in order: the tool messages that answer them carry them)
    let (mut ids, mut next): (Vec<(String, String)>, usize) = (Vec::new(), 0);
    for m in list {
        let role = m.get("role").and_then(Value::as_str).ok_or("a message with no role")?;
        if !["system", "user", "assistant", "tool"].contains(&role) {
            return Err(format!("a message with the role `{role}`: system, user, assistant or tool"));
        }
        let text = m.get("content").and_then(Value::as_str).unwrap_or("");
        let mut o = vec![("role", Value::from(role)), ("content", with_images(text, m.get("images")))];
        if let (Some(Value::Array(calls)), "assistant") = (m.get("tool_calls"), role) {
            let mut out = Vec::new();
            for c in calls {
                let f = c.get("function").ok_or("a tool call with no function")?;
                let name = f.get("name").and_then(Value::as_str).ok_or("a tool call with no name")?;
                let id = c.get("id").and_then(Value::as_str).map_or_else(|| format!("call_{}", ids.len()), str::to_string);
                ids.push((name.to_string(), id.clone()));
                let args = match f.get("arguments") {
                    Some(a @ Value::Object(_)) => a.clone(),
                    Some(Value::String(t)) => json::parse(t).unwrap_or(Value::Object(vec![])),
                    _ => Value::Object(vec![]),
                };
                out.push(obj(vec![
                    ("id", Value::from(id.as_str())),
                    ("type", Value::from("function")),
                    ("function", obj(vec![("name", Value::from(name)), ("arguments", args)])),
                ]));
            }
            if !out.is_empty() {
                o.push(("tool_calls", Value::Array(out)));
            }
        }
        if role == "tool" {
            let named = m.get("tool_name").and_then(Value::as_str);
            let id = ids.iter().find(|(n, _)| Some(n.as_str()) == named).or_else(|| ids.get(next)).map(|(_, id)| id.clone());
            next += 1;
            if let Some(id) = id {
                o.push(("tool_call_id", Value::String(id)));
            }
        }
        msgs.push(obj(o));
    }
    let mut o = vec![("messages", Value::Array(msgs))];
    if let Some(t @ Value::Array(_)) = v.get("tools").filter(|t| t.as_array().is_some_and(|a| !a.is_empty())) {
        o.push(("tools", t.clone()));
    }
    set_options(&mut o, v.get("options"))?;
    set_format(&mut o, v.get("format"))?;
    set_think(&mut o, v.get("think"));
    set_overflow(&mut o, v);
    Ok(obj(o))
}

/// `/api/generate`'s request as a chat request (the prompt a user message, `system` before it), or, where `raw`, a plain completion with the prompt as it is (and `suffix`).
pub(super) fn generate_of(v: &Value) -> std::result::Result<(Value, bool), String> {
    let prompt = v.get("prompt").and_then(Value::as_str).unwrap_or("");
    let suffix = v.get("suffix").and_then(Value::as_str).filter(|t| !t.is_empty());
    // (a prompt that is not wrapped in the chat template: `raw`, or a `suffix`, which is the model's fill in the middle of the prompt and what follows)
    let raw = v.get("raw").and_then(Value::as_bool) == Some(true) || suffix.is_some();
    let mut o = Vec::new();
    if raw {
        o.push(("prompt", Value::from(prompt)));
        if let Some(sfx) = suffix {
            o.push(("suffix", Value::from(sfx)));
        }
    } else {
        let mut msgs = Vec::new();
        if let Some(sys) = v.get("system").and_then(Value::as_str).filter(|t| !t.is_empty()) {
            msgs.push(obj(vec![("role", Value::from("system")), ("content", Value::from(sys))]));
        }
        msgs.push(obj(vec![("role", Value::from("user")), ("content", with_images(prompt, v.get("images")))]));
        o.push(("messages", Value::Array(msgs)));
    }
    set_options(&mut o, v.get("options"))?;
    set_format(&mut o, v.get("format"))?;
    set_think(&mut o, v.get("think"));
    set_overflow(&mut o, v);
    Ok((obj(o), !raw))
}

/// A call as Ollama has it: the function's name and its arguments as an object (the whole of it: Ollama sends a call at once, not in pieces).
fn call_json(index: usize, id: &str, name: &str, arguments: &str) -> String {
    let args = json::parse(arguments).ok().filter(|x| matches!(x, Value::Object(_))).unwrap_or(Value::Object(vec![]));
    format!("{{\"id\":{},\"function\":{{\"index\":{index},\"name\":{},\"arguments\":{}}}}}", jstr(id), jstr(name), json::to_compact(&args))
}

/// The durations and counts that end a reply (nanoseconds, as Ollama counts them).
fn stats(done: &Done, prompt_tokens: usize, begun: std::time::Instant, first: Option<std::time::Duration>) -> String {
    let total = begun.elapsed();
    let first = first.unwrap_or(total);
    format!(
        ",\"done\":true,\"done_reason\":\"{}\",\"total_duration\":{},\"load_duration\":0,\"prompt_eval_count\":{prompt_tokens},\"prompt_eval_duration\":{},\"eval_count\":{},\"eval_duration\":{}",
        done.finish_reason,
        total.as_nanos(),
        first.as_nanos(),
        done.tokens,
        total.saturating_sub(first).as_nanos()
    )
}

/// A line of a stream of JSON lines, as one chunk of the chunked body.
fn line(s: &mut dyn Conn, text: &str) -> bool {
    let l = format!("{text}\n");
    s.write_all(format!("{:x}\r\n{l}\r\n", l.len()).as_bytes()).and_then(|_| s.flush()).is_ok()
}

fn start_lines(s: &mut dyn Conn, cors: &str) -> bool {
    s.write_all(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\n{cors}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        )
        .as_bytes(),
    )
    .is_ok()
}

/// A model's reply as a message (`/api/chat`) or a response (`/api/generate`): `text`, the thinking, and the calls.
struct Shape {
    chat: bool,
    model: String,
}

impl Shape {
    fn piece(&self, text: &str, think: &str, calls: &[String], done: Option<&str>) -> String {
        let t = if think.is_empty() { String::new() } else { format!(",\"thinking\":{}", jstr(think)) };
        let c = if calls.is_empty() { String::new() } else { format!(",\"tool_calls\":[{}]", calls.join(",")) };
        let head = format!("{{\"model\":{},\"created_at\":\"{}\"", jstr(&self.model), stamp());
        let body = if self.chat {
            format!(",\"message\":{{\"role\":\"assistant\",\"content\":{}{t}{c}}}", jstr(text))
        } else {
            format!(",\"response\":{}{t}", jstr(text))
        };
        format!("{head}{body}{}", done.unwrap_or(",\"done\":false"))
    }
}

/// `/api/chat` and `/api/generate`.
pub(super) fn generate(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, chat: bool) {
    let cors = req.cors.as_str();
    let v = match parse_body(req) {
        Ok(v) => v,
        Err(m) => return fail(s, cors, 400, &m),
    };
    // (the reply names the adapter it ran with as its model where the request named one, as chat's reply does (`reply_name`); else the model as Ollama lists it)
    let model = match super::reply_name(sh, &v) {
        adapter if adapter != sh.name => adapter,
        _ => listed_name(&sh.name),
    };
    let shape = Shape { chat, model };
    let stream = v.get("stream").and_then(Value::as_bool) != Some(false);
    // (an empty prompt or no messages loads the model, or with `keep_alive: 0` unloads it: one is always loaded here)
    let empty = if chat {
        v.get("messages").and_then(Value::as_array).is_some_and(<[Value]>::is_empty)
    } else {
        // (an empty suffix is none: `ollama stop` and `ollama rm` send `"suffix": ""`)
        ["prompt", "suffix"].into_iter().all(|k| v.get(k).and_then(Value::as_str).is_none_or(str::is_empty))
    };
    if empty {
        let unload = v.get("keep_alive").is_some_and(|k| k.as_i64() == Some(0) || k.as_str().is_some_and(|k| k == "0" || k == "0s"));
        let reason = if unload { "unload" } else { "load" };
        let done = format!(",\"done\":true,\"done_reason\":\"{reason}\"");
        let body = shape.piece("", "", &[], Some(&done));
        return respond_with(s, 200, "application/x-ndjson", cors, format!("{body}}}\n").as_bytes());
    }
    let (o, as_chat) = if chat { (chat_of(&v), true) } else { generate_of(&v).map(|(o, c)| (Ok(o), c)).unwrap_or_else(|e| (Err(e), true)) };
    let o = match o {
        Ok(o) => super::with_model(o, &v),
        Err(m) => return fail(s, cors, 400, &m),
    };
    // (the stream the engine is asked for is the reply's, text as it comes: where there are tools it is the whole reply, read for its calls, and sent at once)
    let tools = o.get("tools").is_some();
    let live = stream && !tools;
    let mut o = o;
    if let Value::Object(m) = &mut o {
        m.push(("stream".to_string(), Value::Bool(live)));
    }
    let begun = std::time::Instant::now();
    // (the request named for its status and its cancel, `/v1/glyd/requests/ID`: `ollama-` and its `request_id`, which is not Ollama's field, else 128
    // random bits of its own; Ollama's replies carry no id. Either is found by its own key alone: `Track`)
    let rid = match v.get("request_id").and_then(Value::as_str).filter(|r| !r.is_empty()) {
        Some(r) => format!("ollama-{r}"),
        None => format!("ollama-{}", crate::service::random_hex(16)),
    };
    let Some(tracked) = super::Tracked::begin(&sh.rt, &rid) else { return fail(s, cors, 400, &format!("a request with the id {rid} is running")) };
    let Started { h, cfg, prompt_tokens, api, truncated, again, window } = match start_as(sh, tx, &o, as_chat, false) {
        Ok(st) => st,
        Err((code, m)) => {
            tracked.failed(&m);
            return fail(s, cors, if code == 500 { 500 } else { 400 }, &m);
        }
    };
    tracked.seq(&h.abort);
    let abort = h.abort.clone();
    // (a stream's head: the CORS headers, a proxy told not to hold the lines back, and the timings known as it begins)
    let lines_cors = format!("{cors}{}", super::stream_headers(req, prompt_tokens));
    let (out_tx, out_rx) = std::sync::mpsc::channel::<Out>();
    // (the tokens a shift dropped, and those it read again that the cache did not hold: the reply and its prompt count say them)
    let (shifted, ran) = (std::sync::atomic::AtomicUsize::new(0), std::sync::atomic::AtomicUsize::new(0));
    let report = |prompt_tokens: usize| {
        let mut t = truncated.unwrap_or_default();
        t.shifted = shifted.load(Ordering::Relaxed);
        (prompt_tokens + ran.load(Ordering::Relaxed), super::overflow::Truncated::field(Some(t)))
    };
    std::thread::scope(|sc| {
        let (tok, pace) = (&sh.tok, api.pace());
        let counts = (&shifted, &ran);
        let remote = Remote { tx: tx.clone(), window };
        sc.spawn(move || match again {
            Some(a) => super::overflow::drive_shifting(h, Choice::new(cfg), tok, pace, out_tx, a, remote, counts),
            None => drive(0, h, Choice::new(cfg), tok, pace, out_tx, None, &[]),
        });
        let (mut first, mut started) = (None, false);
        loop {
            match out_rx.recv_timeout(WAIT_TICK) {
                Err(RecvTimeoutError::Timeout) if client_gone(s) => {
                    tracked.gone();
                    abort.store(true, Ordering::Relaxed);
                    return;
                }
                Err(RecvTimeoutError::Timeout) => {}
                // (how far the prompt is read, where the request asked: a line with no words and `prompt_progress`)
                Ok(Out::Progress(_, p)) => {
                    if live {
                        started = started || start_lines(s, &lines_cors);
                        let piece = shape.piece("", "", &[], None);
                        if !(started && line(s, &format!("{piece},\"prompt_progress\":{}}}", super::progress_json(0, &p, begun)))) {
                            tracked.gone();
                            abort.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
                Ok(Out::Delta(_, d)) => {
                    first.get_or_insert_with(|| begun.elapsed());
                    if live {
                        started = started || start_lines(s, &lines_cors);
                        if !(started
                            && (d.content.is_empty() && d.reasoning.is_empty() || line(s, &format!("{}}}", shape.piece(&d.content, &d.reasoning, &[], None)))))
                        {
                            tracked.gone();
                            abort.store(true, Ordering::Relaxed);
                            return;
                        }
                    }
                }
                Ok(Out::Done { last, done, thinking, .. }) => {
                    // (the prompt's tokens as they ran, those a shift read again among them, and what was dropped)
                    let (prompt_tokens, cut) = report(prompt_tokens);
                    let end = stats(&done, prompt_tokens, begun, first) + &cut + &wider(sh, &o);
                    if live {
                        started = started || start_lines(s, &lines_cors);
                        let more = last.content.is_empty() && last.reasoning.is_empty()
                            || line(s, &format!("{}}}", shape.piece(&last.content, &last.reasoning, &[], None)));
                        let _ = started && more && line(s, &format!("{}}}", shape.piece("", "", &[], Some(&end)))) && s.write_all(b"0\r\n\r\n").is_ok();
                        return;
                    }
                    // the whole reply: its text, its thinking, its calls
                    let calls: Vec<String> =
                        done.calls.iter().enumerate().map(|(i, c)| call_json(i, &format!("call_{}", &tools::new_id()[14..]), &c.name, &c.arguments)).collect();
                    let text = done.content.as_deref().unwrap_or("");
                    let think = thinking.unwrap_or_default();
                    if stream {
                        // (a stream with tools: the reply in one line, then the end)
                        let _ = start_lines(s, &lines_cors)
                            && line(s, &format!("{}}}", shape.piece(text, &think, &calls, None)))
                            && line(s, &format!("{}}}", shape.piece("", "", &[], Some(&end))))
                            && s.write_all(b"0\r\n\r\n").is_ok();
                    } else {
                        respond_with(
                            s,
                            200,
                            "application/json; charset=utf-8",
                            cors,
                            format!("{}}}", shape.piece(text, &think, &calls, Some(&end))).as_bytes(),
                        );
                    }
                    return;
                }
                Ok(Out::Failed(e, status)) => {
                    eprintln!("glyd: a request failed: {e}");
                    tracked.failed(&e);
                    if started {
                        let _ = line(s, &format!("{{\"error\":{}}}", jstr(&e))) && s.write_all(b"0\r\n\r\n").is_ok();
                    } else {
                        fail(s, cors, status, &e);
                    }
                    return;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    tracked.failed("the engine stopped");
                    return fail(s, cors, 500, "the engine stopped");
                }
            }
        }
    });
}

/// `/api/pull`: the model served is there; another is not one this server can fetch (the server holds one model: `glyd pull NAME`, then `glyd serve NAME`).
fn pull(sh: &Shared, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let v = match parse_body(req) {
        Ok(v) => v,
        Err(m) => return fail(s, cors, 400, &m),
    };
    let Some(asked) = v.get("model").or_else(|| v.get("name")).and_then(Value::as_str).filter(|m| !m.is_empty()) else {
        return fail(s, cors, 400, "model is required");
    };
    if !is_served(asked, &sh.name) {
        return fail(
            s,
            cors,
            404,
            &format!("this server runs one model, {}: `glyd pull {asked}` fetches another, and `glyd serve {asked}` runs it", listed_name(&sh.name)),
        );
    }
    if v.get("stream").and_then(Value::as_bool) == Some(false) {
        return ok(s, cors, "{\"status\":\"success\"}");
    }
    let _ = start_lines(s, cors) && line(s, "{\"status\":\"pulling manifest\"}") && line(s, "{\"status\":\"success\"}") && s.write_all(b"0\r\n\r\n").is_ok();
}

/// `/api/delete`: a model that is served is not removed under its server, and no other is (this server writes nothing in the store: `glyd rm`, or the service
/// with the account's secret).
fn delete(sh: &Shared, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let v = match parse_body(req) {
        Ok(v) => v,
        Err(m) => return fail(s, cors, 400, &m),
    };
    let Some(asked) = v.get("model").or_else(|| v.get("name")).and_then(Value::as_str).filter(|m| !m.is_empty()) else {
        return fail(s, cors, 400, "model is required");
    };
    if is_served(asked, &sh.name) {
        fail(s, cors, 400, &format!("{} is being served: stop the server, then `glyd rm {asked}`", listed_name(&sh.name)));
    } else {
        fail(s, cors, 404, &format!("model '{asked}' not found"));
    }
}

/// Where `/api/create` and `/api/copy` keep a variant: the store's own folder (a test's server keeps its own, apart from the user's).
#[cfg(not(test))]
fn variants_dir() -> std::path::PathBuf {
    crate::variant::dir()
}

#[cfg(test)]
fn variants_dir() -> std::path::PathBuf {
    std::env::temp_dir().join(format!("glyd-serve-variants-{}", std::process::id()))
}

/// `POST /api/create` and `POST /api/copy` on `glyd serve` (#565): a variant over the one model this server runs, kept in the model store as `glyd create` and
/// `glyd cp` keep it and as `glyd service` answers the same two requests. It is a request that manages the server, held as the service holds its own: from this
/// computer's own address, with the account's secret in `X-Glyd-Auth` (`service::manage_check_of`), which the server's key does not stand in for. The variant
/// is in the store from then on; this server goes on serving what it was started with, and `glyd serve NAME` or the service runs the variant.
pub(super) fn store(s: &mut dyn Conn, req: &Req, port: u16, served: &str, path: &str) {
    let cors = req.cors.as_str();
    if let Err(why) =
        crate::service::manage_check_of("a request that writes the model store", req.peer, port, "POST", path, &req.body.get(), req.control.as_deref())
    {
        return fail(s, cors, 403, &why);
    }
    // (the body as it inflates, where it came compressed; the secret's MAC is over the bytes as they came)
    let body = match super::body_of(req) {
        Ok(b) => b,
        Err((code, why)) => return fail(s, cors, code, &why),
    };
    let asked = match serde_json::from_slice::<serde_json::Value>(&body) {
        Ok(v) if v.is_object() => v,
        _ => return fail(s, cors, 400, "invalid JSON"),
    };
    match store_in(&variants_dir(), &crate::models::Manifest::load(), served, path, &asked) {
        Ok(_) if path == "/api/copy" => ok(s, cors, "{}"),
        Ok(_) if asked.get("stream").and_then(|b| b.as_bool()) == Some(false) => ok(s, cors, "{\"status\":\"success\"}"),
        Ok(x) => {
            let said = serde_json::json!({ "status": format!("the variant {} over {}: glyd serve {} runs it", x.name, x.from, x.name) }).to_string();
            let _ = start_lines(s, cors) && line(s, &said) && line(s, "{\"status\":\"success\"}") && s.write_all(b"0\r\n\r\n").is_ok();
        }
        Err((code, why)) => fail(s, cors, code, &why),
    }
}

/// The variant `/api/create` (its body's fields, `variant::from_create`) or `/api/copy` (`source`, `destination`) asks for, kept in `dir`, where it is over the
/// model `served`: this server runs one model, and a variant over another is `glyd create`'s or the service's to make. Err: the status and why.
fn store_in(
    dir: &std::path::Path,
    manifest: &crate::models::Manifest,
    served: &str,
    path: &str,
    body: &serde_json::Value,
) -> std::result::Result<crate::variant::Variant, (u16, String)> {
    // (the model a name stands for is the one served: as it is written, or as the manifest reads it)
    let here = |from: &str| is_served(from, served) || crate::service::hub_model(from, manifest).is_ok_and(|(repo, _)| is_served(&repo, served));
    let other = |from: &str| {
        (
            404,
            format!(
                "this server runs one model, {}, and {from} is another: `glyd create` or `glyd cp` makes a variant over it, as glyd service does",
                listed_name(served)
            ),
        )
    };
    if path == "/api/copy" {
        let (Some(src), Some(dst)) = (body["source"].as_str(), body["destination"].as_str()) else {
            return Err((400, "source and destination are required".into()));
        };
        // (the source: the model served, or a variant over it)
        let base = crate::variant::load_in(dir, src, manifest).map_or(src.to_string(), |x| x.from);
        if !here(&base) {
            return Err(other(&base));
        }
        return crate::variant::copy_in(dir, src, dst, manifest).map_err(|e| (400, e));
    }
    let mut x = crate::variant::from_create(body).map_err(|e| (400, e))?;
    x.name = body.get("model").or_else(|| body.get("name")).and_then(|m| m.as_str()).unwrap_or("").to_string();
    if !here(&x.from) {
        return Err(other(&x.from));
    }
    crate::variant::save_in(dir, &x, manifest).map_err(|e| (400, e))?;
    Ok(x)
}

/// `show`'s answer of a variant this server serves (`glyd serve NAME`): its Modelfile, its parameters, its system prompt and its base as `parent_model`.
fn show_served(text: String) -> String {
    let Some(v) = crate::variant::served() else { return text };
    let Ok(mut j) = serde_json::from_str::<serde_json::Value>(&text) else { return text };
    j["modelfile"] = v.modelfile().into();
    j["parameters"] = v.parameters_text().into();
    j["system"] = v.system.clone().into();
    j["details"]["parent_model"] = v.from.clone().into();
    j.to_string()
}

/// The Ollama version the API follows (what the clients check against): its own, and Glyd's in `glyd_version`.
pub const VERSION: &str = "0.12.6";

/// `GET /api/version`'s answer, glyd serve's and the service's: the Ollama version it answers as, and Glyd's.
pub fn version_json() -> String {
    format!("{{\"version\":\"{VERSION}\",\"glyd_version\":\"{}\"}}", env!("CARGO_PKG_VERSION"))
}

/// One request of Ollama's API on `s` (`POST /api/chat`, `/api/generate`, `/api/show`, `/api/pull`; `GET /api/tags`, `/api/ps`, `/api/version`; `DELETE /api/delete`).
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let path = req.path.split('?').next().unwrap_or("");
    match (req.method.as_str(), path) {
        ("POST", "/api/chat") => generate(sh, tx, s, req, true),
        ("POST", "/api/generate") => generate(sh, tx, s, req, false),
        ("GET" | "HEAD", "/api/tags") => ok(s, cors, &format!("{{\"models\":[{}]}}", model_entry(sh, ""))),
        ("GET" | "HEAD", "/api/ps") => {
            let size = sh.rt.info.get().and_then(|i| i.held.as_ref()).map_or(0, |h| h.weights);
            ok(
                s,
                cors,
                &format!(
                    "{{\"models\":[{}]}}",
                    model_entry(sh, &format!(",\"expires_at\":\"0001-01-01T00:00:00Z\",\"size_vram\":{size},\"context_length\":{}", sh.window))
                ),
            )
        }
        ("GET" | "HEAD", "/api/version") => ok(s, cors, &version_json()),
        ("POST", "/api/show") => match parse_body(req) {
            Ok(v) => match v.get("model").or_else(|| v.get("name")).and_then(Value::as_str) {
                Some(m) if !m.is_empty() && !is_served(m, &sh.name) => fail(s, cors, 404, &format!("model '{m}' not found")),
                _ => ok(s, cors, &show_served(show(sh))),
            },
            Err(m) => fail(s, cors, 400, &m),
        },
        ("POST", "/api/pull") => pull(sh, s, req),
        ("DELETE", "/api/delete") => delete(sh, s, req),
        ("POST", "/api/embed") => super::embeddings::ollama(sh, tx, s, req, false),
        ("POST", "/api/embeddings") => super::embeddings::ollama(sh, tx, s, req, true),
        ("POST", "/api/push") | ("HEAD", "/api/blobs") => fail(
            s,
            cors,
            501,
            "this server runs the model it was started with: `glyd pull`, `glyd ls` and `glyd rm` manage the models, `glyd create` the variants",
        ),
        (
            _,
            "/api/chat" | "/api/generate" | "/api/tags" | "/api/ps" | "/api/version" | "/api/show" | "/api/pull" | "/api/delete" | "/api/embed"
            | "/api/embeddings",
        ) => fail(s, cors, 405, "method not allowed"),
        _ => fail(s, cors, 404, &format!("not found: {path}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tests::{at, qwen3_template, serve_fake_with, serve_script, serve_script_named, Fake};
    use std::io::Read;

    const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    const THINK: &str = "<think>\nsecret thought\n</think>\n\nthe answer";

    fn parse(t: &str) -> Value {
        json::parse(t).unwrap()
    }

    /// A request and its whole answer: (status, headers, the body with a chunked one put together).
    fn http(addr: std::net::SocketAddr, method: &str, path: &str, headers: &str, body: &str) -> (u16, String, String) {
        let mut c = TcpStream::connect(addr).unwrap();
        c.write_all(format!("{method} {path} HTTP/1.1\r\nHost: x\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        let mut raw = Vec::new();
        c.read_to_end(&mut raw).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        if !head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            return (status, head.to_string(), rest.to_string());
        }
        let (mut out, mut at) = (String::new(), rest);
        loop {
            let (size, tail) = at.split_once("\r\n").unwrap();
            let n = usize::from_str_radix(size.trim(), 16).unwrap();
            if n == 0 {
                break;
            }
            out.push_str(&tail[..n]);
            at = &tail[n + 2..];
        }
        (status, head.to_string(), out)
    }

    fn post(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String, String) {
        http(addr, "POST", path, "", body)
    }

    fn lines(body: &str) -> Vec<Value> {
        body.lines().filter(|l| !l.is_empty()).map(parse).collect()
    }

    /// What the Ollama libraries send: `options` as the fields they are, `format`, `think`, images, a call and its result linked by name.
    #[test]
    fn ollama_requests_as_chat_ones() {
        let o = chat_of(&parse(
            r#"{"model":"llama3.2","stream":false,"keep_alive":"5m","think":false,"format":"json",
            "options":{"temperature":0.2,"top_p":0.9,"top_k":40,"seed":7,"num_predict":50,"num_ctx":8192,"stop":["END"],"repeat_penalty":1.1,"mirostat":2},
            "tools":[{"type":"function","function":{"name":"get_weather","description":"w","parameters":{"type":"object"}}}],
            "messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi","images":["QUJD"]},
              {"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"Paris"}}}]},
              {"role":"tool","tool_name":"get_weather","content":"18 C"}]}"#,
        ))
        .unwrap();
        let g = |p: &[&str]| at(&o, p).clone();
        assert_eq!(
            (g(&["temperature"]).as_u64(), g(&["top_k"]).as_u64(), g(&["seed"]).as_u64(), g(&["max_tokens"]).as_u64()),
            (None, Some(40), Some(7), Some(50))
        );
        assert_eq!((g(&["repetition_penalty"]).as_u64(), g(&["stop", "0"]).as_str()), (None, Some("END")));
        assert!(g(&["num_ctx"]).as_u64() == Some(8192) && o.get("keep_alive").is_none() && o.get("model").is_none());
        // (#571: the later samplers' options reach the request as its fields of the same names)
        assert_eq!(g(&["mirostat"]).as_u64(), Some(2));
        assert_eq!(g(&["response_format", "type"]).as_str(), Some("json_object"));
        assert_eq!(g(&["chat_template_kwargs", "enable_thinking"]).as_bool(), Some(false));
        assert_eq!(g(&["messages", "1", "content", "1", "image_url", "url"]).as_str(), Some("data:image/png;base64,QUJD"));
        // (the call the assistant made has an id, and the tool's answer carries it)
        assert_eq!(g(&["messages", "2", "tool_calls", "0", "id"]).as_str(), g(&["messages", "3", "tool_call_id"]).as_str());
        assert_eq!(g(&["messages", "2", "tool_calls", "0", "function", "arguments", "city"]).as_str(), Some("Paris"));
        let mut seen = tools::Media { sees: true, ..Default::default() };
        assert!(tools::template_messages_with(&o, Some(&mut seen)).is_ok() && tools::tools_of(&o).unwrap().is_some());
        // a JSON schema as `format`; a level as `think`; `num_predict` -1 is no limit
        let o = chat_of(&parse(r#"{"messages":[{"role":"user","content":"x"}],"format":{"type":"object","properties":{"a":{"type":"string"}}},"think":"high","options":{"num_predict":-1}}"#)).unwrap();
        assert_eq!(
            (at(&o, &["response_format", "json_schema", "schema", "type"]).as_str(), at(&o, &["reasoning_effort"]).as_str(), o.get("max_tokens")),
            (Some("object"), Some("high"), None)
        );
        assert!(constraint_spec(&o).unwrap().is_some());
        for (bad, want) in [
            (r#"{}"#, "messages: Field required"),
            (r#"{"messages":[{"content":"x"}]}"#, "no role"),
            (r#"{"messages":[{"role":"robot","content":"x"}]}"#, "the role `robot`"),
            (r#"{"messages":[],"format":"xml"}"#, "invalid format"),
            (r#"{"messages":[],"options":5}"#, "options must be an object"),
        ] {
            let e = chat_of(&parse(bad)).unwrap_err();
            assert!(e.contains(want), "{bad}: {e}");
        }
        // generate: the prompt a user message after the system's; raw or a suffix a plain prompt
        let (o, chat) = generate_of(&parse(r#"{"prompt":"hi","system":"Be brief.","images":["QUJD"]}"#)).unwrap();
        assert!(
            chat && at(&o, &["messages", "0", "role"]).as_str() == Some("system")
                && at(&o, &["messages", "1", "content", "1", "type"]).as_str() == Some("image_url")
        );
        // (a clip in the same list, told by its bytes as Ollama tells it: a WAV file's base64 begins "UklGR" and has WAVE at its ninth byte; an MP3's
        // ID3 tag "SUQz"; a data: URL of audio; a picture stays an image)
        let wav = "UklGRiQAAABXQVZFZm10IBAAAAABAAEA";
        let (o, _) =
            generate_of(&parse(&format!(r#"{{"prompt":"hi","images":["{wav}","SUQzBAAAAAAA","data:audio/wav;base64,{wav}","iVBORw0KGgo="]}}"#))).unwrap();
        let kinds: Vec<&str> = (1..5).map(|k| at(&o, &["messages", "0", "content", &k.to_string(), "type"]).as_str().unwrap_or("")).collect();
        assert_eq!(kinds, ["input_audio", "input_audio", "input_audio", "image_url"]);
        assert_eq!(at(&o, &["messages", "0", "content", "1", "input_audio", "data"]).as_str(), Some(wav));
        let (o, chat) = generate_of(&parse(r#"{"prompt":"def f(","suffix":"return 1","options":{"temperature":0}}"#)).unwrap();
        assert!(!chat && at(&o, &["prompt"]).as_str() == Some("def f(") && at(&o, &["suffix"]).as_str() == Some("return 1"));
        let (o, chat) = generate_of(&parse(r#"{"prompt":"<|im_start|>x","raw":true}"#)).unwrap();
        assert!(!chat && o.get("suffix").is_none());
    }

    #[test]
    fn the_names_the_clients_see() {
        // a model the manifest has is listed by its short name, as Ollama writes one; another by its repo or its directory's name with a tag
        assert_eq!(listed_name("Qwen/Qwen3-8B"), "qwen3:8b");
        assert_eq!(listed_name("qwen/qwen3-8b"), "qwen3:8b");
        assert_eq!(listed_name("Qwen/Qwen3.5-9B:linnet"), "qwen3.5:9b");
        assert_eq!(listed_name("/home/u/glyd-demo/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d"), "qwen3:8b");
        assert_eq!(listed_name("acme/Thing-1B"), "acme/Thing-1B:latest");
        assert_eq!(listed_name("acme/Thing-1B:linnet"), "acme/Thing-1B:linnet");
        assert_eq!(listed_name("/home/u/models--acme--Thing-1B/snapshots/abc"), "acme/Thing-1B:latest");
        assert_eq!(listed_name("/models/Qwen3-0.6B/"), "Qwen3-0.6B:latest");
        assert_eq!(
            (parameter_size("Qwen/Qwen3-8B"), parameter_size("Qwen3-0.6B"), parameter_size("x/Gemma-27b-it"), parameter_size("Kimi-K3")),
            ("8B".into(), "0.6B".into(), "27B".into(), String::new())
        );
        assert!(
            is_served("qwen3:8b", "Qwen/Qwen3-8B")
                && is_served("qwen3", "Qwen/Qwen3-8B")
                && is_served("Qwen-3:8B", "Qwen/Qwen3-8B")
                && is_served("qwen3:8b", "/x/models--Qwen--Qwen3-8B/snapshots/abc")
        );
        assert!(!is_served("qwen3:32b", "Qwen/Qwen3-8B") && !is_served("qwen3.5:9b", "Qwen/Qwen3-8B") && !is_served("nosuchmodel:1b", "Qwen/Qwen3-8B"));
        assert_eq!(family("Qwen/Qwen3-8B"), "qwen3");
        assert_eq!(family("zai/GLM-5.3"), "glm");
        assert_eq!(family("acme/thing"), "glyd");
        assert!(is_served("Qwen/Qwen3-8B", "Qwen/Qwen3-8B") && is_served("qwen/qwen3-8b:latest", "Qwen/Qwen3-8B") && is_served("Qwen3-8B", "Qwen/Qwen3-8B"));
        assert!(!is_served("llama3.2", "Qwen/Qwen3-8B") && !is_served("Qwen/Qwen3-4B", "Qwen/Qwen3-8B"));
        assert_eq!(digest("a").len(), 64);
    }

    /// A GGUF served as a checkpoint (the directory `gguf::materialize` makes: `STEM-KEY` with a `gguf-source.json` that names the file): listed by the file's name, by its short name in the manifest where it is a model's, its
    /// quantization the tag; asked for by the same names, by the model's name without the tag, and by the manifest's name.
    #[test]
    fn a_gguf_is_named_by_its_file_and_the_manifest() {
        let made = |label: &str, file: &str| {
            let d = std::env::temp_dir().join(format!("glyd-ollama-gguf-{}-{label}", std::process::id()));
            std::fs::create_dir_all(&d).unwrap();
            std::fs::write(d.join("gguf-source.json"), format!("{{\"file\": {}, \"size\": 1, \"files\": \"x\"}}", jstr(file))).unwrap();
            d.display().to_string()
        };
        let q = made("q", "Qwen3-8B-BF16.gguf");
        assert_eq!(listed_name(&q), "qwen3:8b-bf16");
        // (a level's tag after the directory is not part of it)
        assert_eq!(listed_name(&format!("{q}:linnet")), "qwen3:8b-bf16");
        for asked in ["qwen3:8b-bf16", "qwen3:8b", "qwen3", "Qwen3-8B", "Qwen/Qwen3-8B", "qwen3:8b-BF16", "Qwen3-8B-BF16"] {
            assert!(is_served(asked, &q), "{asked}");
        }
        for asked in ["qwen3:32b", "qwen3:8b-f16", "gemma4:12b", "other"] {
            assert!(!is_served(asked, &q), "{asked}");
        }
        let d = details(&q);
        assert!(d.contains("\"format\":\"gguf\"") && d.contains("\"quantization_level\":\"BF16\"") && d.contains("\"parameter_size\":\"8B\""), "{d}");
        // a model the manifest does not have: its own name, lowercased, the quantization the tag; a file with none; a split
        let m = made("m", "My-Model-3B-F16.gguf");
        assert_eq!((listed_name(&m).as_str(), parameter_size(&m).as_str()), ("my-model-3b:f16", "3B"));
        assert!(is_served("my-model-3b", &m) && is_served("my-model-3b:f16", &m) && !is_served("my-model-3b:bf16", &m));
        assert_eq!(listed_name(&made("p", "Plain.gguf")), "plain:latest");
        assert_eq!(listed_name(&made("s", "Big-Model-F32.gguf (3 parts)")), "big-model:f32");
        // a quantized file is named by its quantization, as Ollama's tags are
        let k = made("k", "My-Model-3B-Q4_K_M.gguf");
        assert_eq!(listed_name(&k), "my-model-3b:q4_k_m");
        assert!(is_served("my-model-3b:q4_k_m", &k) && details(&k).contains("\"quantization_level\":\"Q4_K_M\""), "{}", details(&k));
        assert_eq!(listed_name(&made("k8", "Qwen3-8B.Q8_0.gguf")), "qwen3:8b-q8_0");
        // a Windows path is a path as a Unix one is: its last name (not the whole path), and the repo of a Hub cache's directory
        let win = "C:\\Users\\RUNNER~1\\AppData\\Local\\Temp\\glyd-ollama-none-1772";
        assert_eq!(listed_name(win), "glyd-ollama-none-1772:latest");
        assert_eq!(listed_name("C:/models/Qwen3-0.6B/"), "Qwen3-0.6B:latest");
        assert_eq!(listed_name("C:\\hub\\models--Qwen--Qwen3-8B\\snapshots\\abc"), "qwen3:8b");
        assert_eq!(listed_name("D:\\hub\\models--acme--Thing-1B\\snapshots\\abc"), "acme/Thing-1B:latest");
        assert!(is_served("glyd-ollama-none-1772", win) && is_served("qwen3:8b", "C:\\hub\\models--Qwen--Qwen3-8B\\snapshots\\abc"));
        // a directory with no such file is the name it had
        let none = std::env::temp_dir().join(format!("glyd-ollama-none-{}", std::process::id()));
        std::fs::create_dir_all(&none).unwrap();
        assert_eq!(listed_name(&none.display().to_string()), format!("{}:latest", none.file_name().unwrap().to_string_lossy()));
    }

    /// A GGUF repo's file and a quantized checkpoint served by the names they were given (`cli::served_as_given`): the OpenAI routes answer with that name,
    /// and Ollama's names, made from the folder of the cache that stands for each, are what they were where the folder was the name.
    #[test]
    fn a_model_served_as_given_keeps_its_ollama_name() {
        let root = std::env::temp_dir().join(format!("glyd-ollama-given-{}", std::process::id()));
        let gguf = root.join("gguf").join("Served-3B-Q4_K_M-0123456789ab");
        std::fs::create_dir_all(&gguf).unwrap();
        std::fs::write(gguf.join("gguf-source.json"), r#"{"file": "Served-3B-Q4_K_M.gguf", "size": 1, "files": "x"}"#).unwrap();
        let quantized = root.join("quantized").join("models--served-org--Served-4B-AWQ").join("bf258ae18e83");
        std::fs::create_dir_all(&quantized).unwrap();
        for (folder, given, ollama) in
            [(&gguf, "served-org/Served-3B-GGUF:Q4_K_M", "served-3b:q4_k_m"), (&quantized, "served-org/Served-4B-AWQ", "served-org/Served-4B-AWQ:latest")]
        {
            let folder = folder.display().to_string();
            let before = (listed_name(&folder), digest(&folder), details(&folder));
            assert_eq!(before.0, ollama);
            crate::plan::note_folder(&folder, given);
            assert_eq!((listed_name(given), digest(given), details(given)), before, "{given}");
            assert!(is_served(ollama, given) && is_served(given, given), "{given}");
            let addr = serve_script_named("the answer", &qwen3_template(), "<|im_end|>", given);
            let (st, _, b) = http(addr, "GET", "/v1/models", "", "");
            assert!(st == 200 && at(&parse(&b), &["data", "0", "id"]).as_str() == Some(given), "{b}");
            let (st, _, b) = post(addr, "/v1/chat/completions", r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#);
            assert!(st == 200 && at(&parse(&b), &["model"]).as_str() == Some(given) && !b.contains(&folder), "{b}");
            let (st, _, b) = http(addr, "GET", "/api/tags", "", "");
            assert!(st == 200 && at(&parse(&b), &["models", "0", "name"]).as_str() == Some(ollama) && !b.contains(&folder), "{b}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A chat as `ollama-python` and Open WebUI read it: one object where `stream` is false; else JSON lines, the pieces of the reply, then the end with its durations and counts.
    #[test]
    fn a_chat_whole_and_streamed() {
        let addr = serve_script(THINK);
        let q =
            |extra: &str| format!(r#"{{"model":"x","messages":[{{"role":"user","content":"hi"}}],"options":{{"temperature":0,"num_predict":200}}{extra}}}"#);
        let (st, head, body) = post(addr, "/api/chat", &q(r#","stream":false"#));
        assert_eq!(st, 200, "{body}");
        assert!(head.to_ascii_lowercase().contains("content-type: application/json"), "{head}");
        let d = parse(&body);
        assert_eq!(
            (at(&d, &["model"]).as_str(), at(&d, &["done"]).as_bool(), at(&d, &["done_reason"]).as_str()),
            (Some("fake:latest"), Some(true), Some("stop")),
            "{body}"
        );
        assert!(at(&d, &["created_at"]).as_str().is_some_and(|t| t.len() > 20 && t.ends_with('Z') && t.contains('.')));
        assert_eq!(
            (
                at(&d, &["message", "role"]).as_str(),
                at(&d, &["message", "content"]).as_str().map(str::trim),
                at(&d, &["message", "thinking"]).as_str().map(str::trim)
            ),
            (Some("assistant"), Some("the answer"), Some("secret thought")),
            "{body}"
        );
        assert!(at(&d, &["prompt_eval_count"]).as_u64().unwrap() > 0 && at(&d, &["eval_count"]).as_u64().unwrap() > 0);
        assert!(
            at(&d, &["total_duration"]).as_u64().unwrap() > 0
                && at(&d, &["load_duration"]).as_u64().is_some()
                && at(&d, &["eval_duration"]).as_u64().is_some()
                && at(&d, &["prompt_eval_duration"]).as_u64().is_some()
        );
        // streamed (the default): lines, the last the end
        let (st, head, body) = post(addr, "/api/chat", &q(""));
        assert_eq!(st, 200);
        assert!(head.to_ascii_lowercase().contains("content-type: application/x-ndjson"), "{head}");
        let ls = lines(&body);
        let (last, rest) = ls.split_last().unwrap();
        assert!(
            rest.len() > 3 && rest.iter().all(|l| at(l, &["done"]).as_bool() == Some(false) && at(l, &["message", "role"]).as_str() == Some("assistant")),
            "{body}"
        );
        let text: String = rest.iter().filter_map(|l| l.get("message").and_then(|m| m.get("content")).and_then(Value::as_str)).collect();
        let think: String = rest.iter().filter_map(|l| l.get("message").and_then(|m| m.get("thinking")).and_then(Value::as_str)).collect();
        assert_eq!((text.trim(), think.trim()), ("the answer", "secret thought"));
        assert_eq!(
            (at(last, &["done"]).as_bool(), at(last, &["done_reason"]).as_str(), at(last, &["message", "content"]).as_str()),
            (Some(true), Some("stop"), Some(""))
        );
        assert!(at(last, &["eval_count"]).as_u64().unwrap() > 0 && at(last, &["prompt_eval_count"]).as_u64().unwrap() > 0);
        // think: false asks for no thinking in the template; cut at the length: `length`
        let (_, _, body) = post(addr, "/api/chat", &q(r#","stream":false,"think":false"#).replace("\"num_predict\":200", "\"num_predict\":3"));
        assert_eq!(at(&parse(&body), &["done_reason"]).as_str(), Some("length"), "{body}");
    }

    /// A call of a tool as Ollama sends it: whole, in a message of its own, its arguments an object; the stream has it in one line and ends as any.
    #[test]
    fn tool_calls() {
        let addr = serve_script(CALL);
        let q = |extra: &str| {
            format!(
                r#"{{"messages":[{{"role":"user","content":"weather in Paris?"}}],"tools":[{{"type":"function","function":{{"name":"get_weather","description":"w","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}}}}}}}}}}],"options":{{"temperature":0,"num_predict":200}}{extra}}}"#
            )
        };
        let (st, _, body) = post(addr, "/api/chat", &q(r#","stream":false"#));
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        assert_eq!(
            (
                at(&d, &["message", "tool_calls", "0", "function", "name"]).as_str(),
                at(&d, &["message", "tool_calls", "0", "function", "arguments", "city"]).as_str()
            ),
            (Some("get_weather"), Some("Paris")),
            "{body}"
        );
        assert!(at(&d, &["message", "content"]).as_str().unwrap().trim().is_empty());
        let (_, _, body) = post(addr, "/api/chat", &q(""));
        let ls = lines(&body);
        assert_eq!(ls.len(), 2, "{body}");
        assert_eq!(
            (at(&ls[0], &["message", "tool_calls", "0", "function", "name"]).as_str(), at(&ls[0], &["done"]).as_bool(), at(&ls[1], &["done"]).as_bool()),
            (Some("get_weather"), Some(false), Some(true))
        );
    }

    /// /api/generate: the prompt in the chat template, or raw; its `response`; the empty prompt that loads the model.
    #[test]
    fn generate_and_load() {
        let addr = serve_script(THINK);
        let (st, _, body) = post(addr, "/api/generate", r#"{"prompt":"hi","stream":false,"options":{"temperature":0,"num_predict":200}}"#);
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        assert_eq!(
            (at(&d, &["response"]).as_str().map(str::trim), at(&d, &["thinking"]).as_str().map(str::trim), at(&d, &["done"]).as_bool()),
            (Some("the answer"), Some("secret thought"), Some(true)),
            "{body}"
        );
        let (_, _, body) = post(addr, "/api/generate", r#"{"prompt":"hi","options":{"temperature":0,"num_predict":200}}"#);
        let ls = lines(&body);
        let text: String = ls.iter().filter_map(|l| l.get("response").and_then(Value::as_str)).collect();
        assert!(text.contains("the answer") && at(ls.last().unwrap(), &["done"]).as_bool() == Some(true), "{body}");
        // raw: the prompt as it is
        let (st, _, body) = post(addr, "/api/generate", r#"{"prompt":"hi","raw":true,"stream":false,"options":{"temperature":0,"num_predict":4}}"#);
        assert_eq!(st, 200, "{body}");
        assert!(at(&parse(&body), &["eval_count"]).as_u64().unwrap() > 0);
        // an empty prompt loads the model, and keep_alive 0 unloads it: nothing runs
        let (_, _, body) = post(addr, "/api/generate", r#"{"model":"m"}"#);
        let d = parse(body.trim());
        assert_eq!((at(&d, &["done"]).as_bool(), at(&d, &["done_reason"]).as_str(), at(&d, &["response"]).as_str()), (Some(true), Some("load"), Some("")));
        let (_, _, body) = post(addr, "/api/chat", r#"{"model":"m","messages":[],"keep_alive":0}"#);
        assert_eq!(at(&parse(body.trim()), &["done_reason"]).as_str(), Some("unload"));
        // (`ollama stop` and `ollama rm` as the Ollama CLI sends them: every string field there and empty, the keep-alive "0s")
        let stop = r#"{"model":"m","prompt":"","suffix":"","system":"","template":"","keep_alive":"0s","options":null}"#;
        let (_, _, body) = post(addr, "/api/generate", stop);
        assert_eq!(at(&parse(body.trim()), &["done_reason"]).as_str(), Some("unload"), "{body}");
        // refused: in Ollama's `{"error": "..."}`
        let (st, _, body) = post(addr, "/api/generate", r#"{"prompt":"hi","format":"xml"}"#);
        assert_eq!(st, 400);
        assert!(at(&parse(&body), &["error"]).as_str().unwrap().contains("invalid format"), "{body}");
        let (st, _, _) = post(addr, "/api/chat", "nope");
        assert_eq!(st, 400);
    }

    /// The rest of the API: the list, what is running, the version, what the model can do, the pulls and deletes of a server of one model.
    #[test]
    fn the_models_and_the_rest() {
        let addr = serve_script(THINK);
        let get = |p: &str| {
            let (st, _, b) = http(addr, "GET", p, "", "");
            (st, parse(&b))
        };
        let (st, tags) = get("/api/tags");
        assert_eq!(st, 200);
        let m = at(&tags, &["models", "0"]);
        assert_eq!((at(m, &["name"]).as_str(), at(m, &["model"]).as_str()), (Some("fake:latest"), Some("fake:latest")));
        assert!(
            at(m, &["digest"]).as_str().is_some_and(|d| d.len() == 64) && at(m, &["modified_at"]).as_str().is_some() && at(m, &["size"]).as_u64().is_some()
        );
        assert!(
            at(m, &["details", "family"]).as_str().is_some()
                && at(m, &["details", "families"]).as_array().is_some()
                && at(m, &["details", "parameter_size"]).as_str().is_some()
        );
        let (_, ps) = get("/api/ps");
        assert_eq!(at(&ps, &["models", "0", "name"]).as_str(), Some("fake:latest"));
        assert!(at(&ps, &["models", "0", "expires_at"]).as_str().is_some() && at(&ps, &["models", "0", "size_vram"]).as_u64().is_some());
        let (_, v) = get("/api/version");
        assert_eq!(at(&v, &["version"]).as_str(), Some(VERSION));
        let (st, show) = {
            let (st, _, b) = post(addr, "/api/show", r#"{"model":"fake"}"#);
            (st, parse(&b))
        };
        assert_eq!(st, 200);
        let caps: Vec<&str> = at(&show, &["capabilities"]).as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert!(caps.contains(&"completion") && caps.contains(&"tools") && caps.contains(&"thinking"), "{caps:?}");
        assert!(at(&show, &["model_info"]).as_object().unwrap().iter().any(|(k, v)| k.ends_with(".context_length") && v.as_u64() == Some(1024)), "{show:?}");
        assert!(at(&show, &["details", "format"]).as_str().is_some() && at(&show, &["modelfile"]).as_str().unwrap().contains("FROM fake:latest"));
        let (st, _, b) = post(addr, "/api/show", r#"{"model":"llama3.2"}"#);
        assert!(st == 404 && at(&parse(&b), &["error"]).as_str().unwrap().contains("not found"), "{b}");
        // pull: the model served is there (a stream of statuses, or one), another is not one this server fetches
        let (st, _, b) = post(addr, "/api/pull", r#"{"model":"fake"}"#);
        assert_eq!(st, 200);
        assert_eq!(lines(&b).last().map(|l| at(l, &["status"]).as_str().map(str::to_string)), Some(Some("success".to_string())), "{b}");
        let (_, _, b) = post(addr, "/api/pull", r#"{"model":"fake:latest","stream":false}"#);
        assert_eq!(at(&parse(&b), &["status"]).as_str(), Some("success"));
        let (st, _, b) = post(addr, "/api/pull", r#"{"model":"llama3.2"}"#);
        assert!(st == 404 && at(&parse(&b), &["error"]).as_str().unwrap().contains("glyd pull llama3.2"), "{b}");
        let (st, _, b) = http(addr, "DELETE", "/api/delete", "", r#"{"model":"fake"}"#);
        assert!(st == 400 && at(&parse(&b), &["error"]).as_str().unwrap().contains("is being served"), "{b}");
        let (st, _, _) = http(addr, "DELETE", "/api/delete", "", r#"{"model":"other"}"#);
        assert_eq!(st, 404);
        // (a model that writes text gives no vectors: refused in words, src/server/embeddings.rs)
        let (st, _, b) = post(addr, "/api/embed", r#"{"model":"fake","input":"x"}"#);
        assert!(st == 400 && at(&parse(&b), &["error"]).as_str().is_some_and(|m| m.contains("not an embedding model")), "{b}");
        // (#565) /api/create and /api/copy write the model store: held as the service holds them, by the account's secret for this port, this path and
        // this body in X-Glyd-Auth, and never 501
        let mac = |path: &str, b: &str, port: u16| {
            format!("X-Glyd-Auth: {}\r\n", crate::service::control_auth(crate::service::tests::SECRET, port, "POST", path, b, crate::service::now_secs()))
        };
        for (p, body) in [("/api/create", r#"{"model":"mine","from":"other/model"}"#), ("/api/copy", r#"{"source":"other/model","destination":"mine"}"#)] {
            for wrong in [
                String::new(),
                "X-Glyd-Auth: 1.00\r\n".to_string(),
                mac(p, "{}", addr.port()),
                mac(p, body, addr.port() + 1),
                mac("/api/delete", body, addr.port()),
            ] {
                let (st, _, b) = http(addr, "POST", p, &wrong, body);
                assert!(st == 403 && b.contains("secret"), "{p} {wrong:?}: {st} {b}");
            }
            // (with it, the request is read: a variant over a model this server does not run is the store's other commands' to make)
            let (st, _, b) = http(addr, "POST", p, &mac(p, body, addr.port()), body);
            assert!(st == 404 && b.contains("this server runs one model, fake") && b.contains("glyd create"), "{p}: {st} {b}");
        }
        assert!(!variants_dir().exists(), "a refused request wrote the store");
        // (and the requests that are right, over HTTP, are answered as Ollama answers them and kept in the store `glyd create` and `glyd cp` write: on a server that
        // runs a model of a Hub id, a variant over it made from Ollama's fields, once whole and once streamed; a copy of it; and a copy of the model itself, which is a
        // second name for it)
        let served = serve_script_named(THINK, &qwen3_template(), "<|im_end|>", "acme/fake");
        let manifest = crate::models::Manifest::load();
        let signed = |p: &str, body: &str| http(served, "POST", p, &mac(p, body, served.port()), body);
        let (st, _, b) =
            signed("/api/create", r#"{"model":"fr","from":"acme/fake","system":"Answer in French.","parameters":{"temperature":0.2},"stream":false}"#);
        assert!(st == 200 && at(&parse(&b), &["status"]).as_str() == Some("success"), "{st} {b}");
        let (st, head, b) = signed("/api/create", r#"{"model":"de","from":"acme/fake","system":"Answer in German."}"#);
        let said = lines(&b);
        assert!(st == 200 && head.contains("chunked") && said.len() == 2, "{st} {head} {b}");
        assert!(at(&said[0], &["status"]).as_str().is_some_and(|t| t.contains("the variant de over acme/fake") && t.contains("glyd serve de")), "{b}");
        assert_eq!(at(&said[1], &["status"]).as_str(), Some("success"), "{b}");
        let (st, _, b) = signed("/api/copy", r#"{"source":"fr","destination":"fr2"}"#);
        assert_eq!((st, b.trim()), (200, "{}"), "Ollama's copy answers with nothing to read");
        let (st, _, b) = signed("/api/copy", r#"{"source":"acme/fake","destination":"second"}"#);
        assert_eq!((st, b.trim()), (200, "{}"));
        let kept = |name: &str| crate::variant::load_in(&variants_dir(), name, &manifest).unwrap_or_else(|| panic!("{name} is not in the store"));
        let (fr, fr2, de, second) = (kept("fr"), kept("fr2"), kept("de"), kept("second"));
        assert_eq!((fr.from.as_str(), fr.system.as_deref()), ("acme/fake", Some("Answer in French.")));
        assert_eq!(de.system.as_deref(), Some("Answer in German."));
        assert_eq!((fr2.from.as_str(), fr2.system.as_deref()), ("acme/fake", Some("Answer in French.")), "a copy of a variant has its settings and its base");
        assert_eq!((second.from.as_str(), second.system.as_deref()), ("acme/fake", None), "a copy of the model is a variant of it with nothing of its own");
        assert_eq!(crate::variant::list_in(&variants_dir(), &manifest).len(), 4);
        // (a source that is neither the model nor a variant over it is another model's: refused, and nothing is kept)
        let (st, _, b) = signed("/api/copy", r#"{"source":"other/model","destination":"third"}"#);
        assert!(st == 404 && b.contains("this server runs one model, acme/fake"), "{st} {b}");
        assert_eq!(crate::variant::list_in(&variants_dir(), &manifest).len(), 4, "a refused copy kept nothing");
        std::fs::remove_dir_all(variants_dir()).unwrap();
        let (st, _, _) = http(addr, "GET", "/api/chat", "", "");
        assert_eq!(st, 405);
        let (st, _, _) = http(addr, "GET", "/api/nothing", "", "");
        assert_eq!(st, 404);
    }

    /// #565: `glyd serve` keeps a variant over the model it runs, as `glyd create` and `glyd cp` do: `/api/create` by Ollama's fields, `/api/copy` of the model
    /// or of a variant over it. A variant over another model, a field Glyd does not take and a name that is no variant's are refused in words, and nothing is kept.
    #[test]
    fn a_variant_is_kept_over_the_model_served_and_over_no_other() {
        let dir = std::env::temp_dir().join(format!("glyd-serve-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let m = crate::models::Manifest::parse(include_str!("../../models.json")).unwrap();
        let j = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
        let made = store_in(&dir, &m, "a/x", "/api/create", &j(r#"{"model":"fr","from":"a/x","system":"Answer in French.","parameters":{"temperature":0.2}}"#))
            .unwrap();
        assert_eq!((made.name.as_str(), made.from.as_str(), made.system.as_deref()), ("fr", "a/x", Some("Answer in French.")));
        let kept = crate::variant::load_in(&dir, "fr", &m).unwrap();
        assert_eq!((kept.from.as_str(), kept.system.as_deref()), ("a/x", Some("Answer in French.")));
        // a copy of the model (a second name for it) and of a variant over it (its settings with it)
        assert_eq!(store_in(&dir, &m, "a/x", "/api/copy", &j(r#"{"source":"a/x","destination":"second"}"#)).unwrap().from, "a/x");
        let copy = store_in(&dir, &m, "a/x", "/api/copy", &j(r#"{"source":"fr","destination":"fr2"}"#)).unwrap();
        assert_eq!((copy.name.as_str(), copy.system.as_deref()), ("fr2", Some("Answer in French.")));
        assert_eq!(crate::variant::list_in(&dir, &m).len(), 3);
        // another model's: 404 with what makes it; what Glyd does not take, a name that is none and a body without its fields: 400
        for (path, body, code, word) in [
            ("/api/create", r#"{"model":"de","from":"b/y"}"#, 404, "this server runs one model, a/x:latest, and b/y is another"),
            ("/api/copy", r#"{"source":"b/y","destination":"de"}"#, 404, "b/y is another"),
            ("/api/create", r#"{"model":"de","from":"a/x","adapters":{}}"#, 400, "adapters"),
            ("/api/create", r#"{"model":"de"}"#, 400, "from"),
            ("/api/create", r#"{"model":"../de","from":"a/x"}"#, 400, ""),
            ("/api/copy", r#"{"source":"a/x"}"#, 400, "source and destination are required"),
        ] {
            let (c, why) = store_in(&dir, &m, "a/x", path, &j(body)).map(|_| ()).unwrap_err();
            assert!(c == code && why.contains(word), "{path} {body}: {c} {why}");
        }
        assert_eq!(crate::variant::list_in(&dir, &m).len(), 3, "a refused request kept a variant");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The key guards /api as it guards /v1.
    #[test]
    fn the_key_guards_the_api() {
        let addr = serve_fake_with(Fake::new(64, 32), None, 2, false, Some("k"), &[]);
        for (m, p) in
            [("GET", "/api/tags"), ("GET", "/api/version"), ("POST", "/api/show"), ("POST", "/api/chat"), ("POST", "/api/create"), ("POST", "/api/copy")]
        {
            let (st, _, b) = http(addr, m, p, "", "{}");
            assert!(st == 401 && b.contains("\"error\""), "{p}: {st} {b}");
            let (st, _, _) = http(addr, m, p, "Authorization: Bearer wrong\r\n", "{}");
            assert_eq!(st, 401, "{p}");
        }
        let (st, _, b) = http(addr, "GET", "/api/tags", "Authorization: Bearer k\r\n", "");
        assert_eq!(st, 200, "{b}");
        let (st, _, b) = post(addr, "/api/chat", r#"{"messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"num_predict":2}}"#);
        assert_eq!(st, 401, "{b}");
        let (st, _, b) = http(
            addr,
            "POST",
            "/api/chat",
            "Authorization: Bearer k\r\n",
            r#"{"messages":[{"role":"user","content":"hi"}],"stream":false,"options":{"num_predict":2}}"#,
        );
        assert_eq!(st, 200, "{b}");
    }

    /// A model that is not loaded is described by its files: what its template can do, and the context it was made for. One with no template says nothing, and is asked itself.
    #[test]
    fn a_model_is_described_by_its_files() {
        let dir = std::env::temp_dir().join(format!("glyd-show-of-files-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(show_of_files("org/Tiny-8B", &dir).is_none());
        std::fs::write(dir.join("config.json"), r#"{"model_type":"x","text_config":{"max_position_embeddings":131072},"max_position_embeddings":2048}"#)
            .unwrap();
        assert!(show_of_files("org/Tiny-8B", &dir).is_none(), "no template");
        std::fs::write(dir.join("chat_template.jinja"), include_str!("../../tests/fixtures/chat_glm53_tools.jinja")).unwrap();
        let v: serde_json::Value = serde_json::from_str(&show_of_files("org/Tiny-8B", &dir).unwrap()).unwrap();
        let caps: Vec<&str> = v["capabilities"].as_array().unwrap().iter().map(|c| c.as_str().unwrap()).collect();
        assert!(caps[0] == "completion" && caps.contains(&"tools"), "{caps:?}");
        assert_eq!((&v["model_info"]["glyd.context_length"], &v["details"]["parameter_size"]), (&131_072.into(), &"8B".into()));
        assert!(v["model_info"]["tokenizer.chat_template"].as_str().is_some_and(|t| t.contains("tools")) && v["parameters"] == "");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
