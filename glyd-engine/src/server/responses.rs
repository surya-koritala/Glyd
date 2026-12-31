//! OpenAI's Responses API: `POST /v1/responses`. A request is turned into the chat request it is the same as (`chat_of`: the instructions a system message, the input items messages, a function call and its output
//! an assistant's tool call and a tool message, `text.format` the `response_format`), made ready and run as any chat request is (`start_chat`: its refusals, its grammar, its tools, its window), and the reply is
//! written as a response object, or as the events of a stream: `response.created` ... `response.completed`, one output item at a time (the thinking as a `reasoning` item, the answer as a `message`, each tool call as a
//! `function_call`). A finished response is kept (`super::stored`) unless the request says `store: false`, and `previous_response_id` goes on from one: the turns it
//! went on from, its input and its output come before the new input, one chat request (its instructions are not carried, as OpenAI's are not), and the KV prefix cache
//! finds the earlier turns' blocks as it finds any prompt's. `by_id` answers `GET` and `DELETE /v1/responses/{id}`, its `input_items` and its cancel. A request
//! with `background: true` (vLLM's) is answered at once with its response `queued`, and runs on with no client: it is read by its id as it stands, and its
//! cancel stops it. `conversation` and `item_reference` are refused in words.

use super::*;
use tools::obj;

fn fail(s: &mut dyn Conn, cors: &str, code: u16, msg: &str) {
    respond_with(s, code, "application/json", &super::retry_headers(cors, code, msg), error_body(msg, code).as_bytes());
}

/// One message of the chat request as it is made: calls of the assistant join the message before them.
struct Msg {
    role: String,
    content: Value,
    calls: Vec<Value>,
    call_id: Option<Value>,
}

/// A message's content: a string as it is, a list of parts as chat parts (`input_text`, `output_text` and `text` are text, `input_image` an image).
fn parts_of(c: &Value) -> std::result::Result<Value, String> {
    let list = match c {
        Value::String(_) => return Ok(c.clone()),
        Value::Array(l) => l,
        _ => return Err("a message whose content is neither text nor a list of parts".to_string()),
    };
    let mut out = Vec::new();
    for p in list {
        match p.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text" | "text") => {
                out.push(obj(vec![("type", Value::from("text")), ("text", p.get("text").cloned().unwrap_or(Value::from("")))]))
            }
            Some("input_image") => {
                let url = p
                    .get("image_url")
                    .and_then(|u| u.as_str().or_else(|| u.get("url").and_then(Value::as_str)))
                    .ok_or("an input_image part with no image_url (a file_id is not read here)")?;
                out.push(obj(vec![("type", Value::from("image_url")), ("image_url", obj(vec![("url", Value::from(url))]))]));
            }
            Some("refusal") => {}
            Some(t) => return Err(format!("a content part of type `{t}` is not supported: input_text, output_text and input_image are")),
            None => return Err("a content part with no type".to_string()),
        }
    }
    Ok(Value::Array(out))
}

/// What is said of a tool that is not a function: what the other kinds do, a search or a code run, happens at OpenAI's end, which this server is not.
fn not_run(kind: Option<&str>) -> String {
    let kind = kind.unwrap_or("(none)");
    let hint = if kind.starts_with("web_search") { " (Codex leaves its search out with web_search = \"disabled\" in its config.toml)" } else { "" };
    format!("a tool of type `{kind}` is not supported: this server takes `function` tools, alone or in a `namespace`{hint}")
}

/// The text of a function call's output (a string, or a list of text parts).
fn output_text(o: Option<&Value>) -> String {
    match o {
        Some(Value::String(t)) => t.clone(),
        Some(Value::Array(l)) => l.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join("\n"),
        Some(Value::Null) | None => String::new(),
        Some(other) => json::to_compact(other),
    }
}

/// A function of a namespace (`{"type": "namespace", "name", "tools": [...]}`, as Codex groups its own): the name the model is told, which is the
/// namespace's and its own joined, so that two namespaces may hold functions of one name; the namespace's; and its own.
struct Spaced {
    joined: String,
    space: String,
    name: String,
}

fn joined(space: &str, name: &str) -> String {
    format!("{space}{}{name}", if space.ends_with("__") { "" } else { "__" })
}

/// The functions in the namespaces of the request's tools: what a call of the model's is told apart by, and named to the client as it named it.
fn spaces_of(v: &Value) -> Vec<Spaced> {
    let mut all = Vec::new();
    for t in v.get("tools").and_then(Value::as_array).unwrap_or(&[]) {
        let Some(space) = t.get("name").and_then(Value::as_str).filter(|_| t.get("type").and_then(Value::as_str) == Some("namespace")) else { continue };
        for f in t.get("tools").and_then(Value::as_array).unwrap_or(&[]) {
            let name = f.get("name").and_then(Value::as_str).unwrap_or("");
            all.push(Spaced { joined: joined(space, name), space: space.to_string(), name: name.to_string() });
        }
    }
    all
}

/// The name of a call or a choice of tool as the model is told it: its namespace's before it, where it names one.
fn told_name(item: &Value) -> Value {
    match (item.get("namespace").and_then(Value::as_str).filter(|n| !n.is_empty()), item.get("name").and_then(Value::as_str)) {
        (Some(space), Some(name)) => Value::String(joined(space, name)),
        _ => item.get("name").cloned().unwrap_or(Value::Null),
    }
}

/// A function of the request's tools as the chat form has it, under `name`.
fn function_of(t: &Value, name: Value) -> Value {
    let get = |k: &str| t.get(k).cloned().unwrap_or(Value::Null);
    let mut f = vec![("name", name), ("description", get("description")), ("parameters", get("parameters"))];
    if let Some(b @ Value::Bool(_)) = t.get("strict") {
        f.push(("strict", b.clone()));
    }
    obj(vec![("type", Value::from("function")), ("function", obj(f))])
}

/// The Responses request `v` as the chat request it asks for, or what is wrong with it. Its `previous_response_id` is not read here: `handle` puts the stored
/// turns in its input first.
pub(super) fn chat_of(v: &Value) -> std::result::Result<Value, String> {
    let set = |k: &str| v.get(k).filter(|x| **x != Value::Null);
    if set("conversation").is_some() {
        return Err("conversation is not supported: previous_response_id goes on from a stored response, or send the whole input each time".to_string());
    }
    let mut msgs: Vec<Msg> = Vec::new();
    if let Some(Value::String(t)) = set("instructions").filter(|t| t.as_str().is_some_and(|t| !t.is_empty())) {
        msgs.push(Msg { role: "system".into(), content: Value::String(t.clone()), calls: Vec::new(), call_id: None });
    }
    match set("input") {
        Some(Value::String(t)) => msgs.push(Msg { role: "user".into(), content: Value::String(t.clone()), calls: Vec::new(), call_id: None }),
        Some(Value::Array(items)) => {
            for item in items {
                let ty = item.get("type").and_then(Value::as_str).unwrap_or(if item.get("role").is_some() { "message" } else { "" });
                match ty {
                    "message" => {
                        let role = match item.get("role").and_then(Value::as_str) {
                            Some("developer") => "system",
                            Some(r @ ("user" | "assistant" | "system")) => r,
                            Some(r) => return Err(format!("a message with the role `{r}`: user, assistant, system and developer are")),
                            None => return Err("a message with no role".to_string()),
                        };
                        let content = parts_of(item.get("content").ok_or("a message with no content")?)?;
                        msgs.push(Msg { role: role.into(), content, calls: Vec::new(), call_id: None });
                    }
                    "function_call" => {
                        let get = |k: &str| item.get(k).cloned().unwrap_or(Value::Null);
                        let args = match item.get("arguments") {
                            Some(a @ Value::String(_)) => a.clone(),
                            Some(Value::Null) | None => Value::from("{}"),
                            Some(other) => Value::String(json::to_compact(other)),
                        };
                        let call = obj(vec![
                            ("id", get("call_id")),
                            ("type", Value::from("function")),
                            ("function", obj(vec![("name", told_name(item)), ("arguments", args)])),
                        ]);
                        match msgs.last_mut().filter(|m| m.role == "assistant" && m.call_id.is_none()) {
                            Some(m) => m.calls.push(call),
                            None => msgs.push(Msg { role: "assistant".into(), content: Value::from(""), calls: vec![call], call_id: None }),
                        }
                    }
                    "function_call_output" => msgs.push(Msg {
                        role: "tool".into(),
                        content: Value::String(output_text(item.get("output"))),
                        calls: Vec::new(),
                        call_id: Some(item.get("call_id").cloned().unwrap_or(Value::Null)),
                    }),
                    // (what an earlier reply of the model's carried: the model reads its answers, not the thinking it made for them)
                    "reasoning" => {}
                    "item_reference" => {
                        return Err(
                            "item_reference is not supported: send the items themselves, or previous_response_id to go on from a stored response".to_string()
                        )
                    }
                    "" => return Err("an input item with no type".to_string()),
                    t => return Err(format!("an input item of type `{t}` is not supported: message, function_call and function_call_output are")),
                }
            }
        }
        _ => return Err("input: Field required (a string, or a list of items)".to_string()),
    }
    if msgs.iter().all(|m| m.role == "system") {
        return Err("input: no message to answer".to_string());
    }
    let messages: Vec<Value> = msgs
        .into_iter()
        .map(|m| {
            let mut o = vec![("role", Value::String(m.role)), ("content", m.content)];
            if !m.calls.is_empty() {
                o.push(("tool_calls", Value::Array(m.calls)));
            }
            if let Some(id) = m.call_id {
                o.push(("tool_call_id", id));
            }
            obj(o)
        })
        .collect();
    let mut o = vec![("messages", Value::Array(messages))];
    // the tools: functions, alone or in namespaces
    if let Some(Value::Array(list)) = set("tools") {
        let mut tools = Vec::new();
        for t in list {
            match t.get("type").and_then(Value::as_str) {
                Some("function") => tools.push(function_of(t, t.get("name").cloned().unwrap_or(Value::Null))),
                Some("namespace") => {
                    let space = t.get("name").and_then(Value::as_str).filter(|n| !n.is_empty()).ok_or("a namespace of tools with no name")?;
                    for f in t.get("tools").and_then(Value::as_array).ok_or_else(|| format!("the namespace `{space}` has no list of tools"))? {
                        match (f.get("type").and_then(Value::as_str), f.get("name").and_then(Value::as_str)) {
                            (Some("function"), Some(name)) => tools.push(function_of(f, Value::String(joined(space, name)))),
                            (Some("function"), None) => return Err(format!("a function of the namespace `{space}` has no name")),
                            (ty, _) => return Err(not_run(ty)),
                        }
                    }
                }
                other => return Err(not_run(other)),
            }
        }
        // (a call is given back by its name: a function in a namespace may not be told by the name of another tool)
        let name_of = |t: &Value| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).map(str::to_string);
        for x in spaces_of(v) {
            if tools.iter().filter(|t| name_of(t).as_deref() == Some(x.joined.as_str())).count() > 1 {
                return Err(format!("two tools are called `{}`", x.joined));
            }
        }
        if !tools.is_empty() {
            o.push(("tools", Value::Array(tools)));
        }
    }
    match set("tool_choice") {
        None => {}
        Some(c @ Value::String(_)) => o.push(("tool_choice", c.clone())),
        Some(c) => match (c.get("type").and_then(Value::as_str), c.get("name")) {
            (Some("function"), Some(_)) => {
                o.push(("tool_choice", obj(vec![("type", Value::from("function")), ("function", obj(vec![("name", told_name(c))]))])))
            }
            _ => return Err("tool_choice must be none, auto, required or {\"type\": \"function\", \"name\": ...}".to_string()),
        },
    }
    // the form of the text: a JSON schema holds the reply to it, as `response_format` does
    if let Some(f) = v.get("text").and_then(|t| t.get("format")).filter(|f| **f != Value::Null) {
        match f.get("type").and_then(Value::as_str) {
            Some("text") | None => {}
            Some("json_object") => o.push(("response_format", obj(vec![("type", Value::from("json_object"))]))),
            Some("json_schema") => {
                let get = |k: &str| f.get(k).cloned();
                let mut js =
                    vec![("name", get("name").unwrap_or(Value::from("response"))), ("schema", get("schema").ok_or("text.format json_schema: no schema")?)];
                if let Some(b) = get("strict") {
                    js.push(("strict", b));
                }
                o.push(("response_format", obj(vec![("type", Value::from("json_schema")), ("json_schema", obj(js))])));
            }
            Some(t) => return Err(format!("text.format of type `{t}` is not supported: text, json_object and json_schema are")),
        }
    }
    for (from, to) in [
        ("max_output_tokens", "max_tokens"),
        // (the engine's own, as the chat's)
        ("fit_max_tokens", "fit_max_tokens"),
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("seed", "seed"),
        // (the thinking's budget, as vLLM's Responses request takes it)
        ("thinking_token_budget", "thinking_token_budget"),
        ("parallel_tool_calls", "parallel_tool_calls"),
        ("stream", "stream"),
        ("cache_salt", "cache_salt"),
        // (vLLM's: the lower is served first, read where the server serves by priority)
        ("priority", "priority"),
    ] {
        if let Some(x) = set(from) {
            o.push((to, x.clone()));
        }
    }
    // (`truncation: "auto"`: an input too long for the context loses its oldest turns, as the chat form's `truncate_prompt_tokens` -1; else it is refused)
    match set("truncation").map(|t| t.as_str()) {
        None | Some(Some("disabled")) => {}
        Some(Some("auto")) => o.push(("truncate_prompt_tokens", Value::Number("-1".to_string()))),
        Some(_) => return Err("truncation must be auto or disabled".to_string()),
    }
    if let Some(e) = v.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str) {
        // (`minimal` is as little as the model's template has: none)
        o.push(("reasoning_effort", Value::from(if e == "minimal" { "none" } else { e })));
    }
    Ok(obj(o))
}

/// The tools as a response repeats them: each function with its description, its parameters and `strict` (false where the request gave none: this server does not hold arguments to the schema of a tool, only a forced call's).
fn tools_echo(v: &Value) -> Value {
    let list = v.get("tools").and_then(Value::as_array).unwrap_or(&[]);
    Value::Array(
        list.iter()
            .map(|t| {
                let get = |k: &str, or: Value| t.get(k).filter(|x| **x != Value::Null).cloned().unwrap_or(or);
                if t.get("type").and_then(Value::as_str) == Some("mcp") {
                    return obj(vec![
                        ("type", Value::from("mcp")),
                        ("server_label", get("server_label", Value::Null)),
                        ("allowed_tools", get("allowed_tools", Value::Null)),
                        ("require_approval", Value::from("never")),
                    ]);
                }
                if t.get("type").and_then(Value::as_str) == Some("namespace") {
                    let own = ("tools", tools_echo(t));
                    return obj(vec![
                        ("type", Value::from("namespace")),
                        ("name", get("name", Value::from(""))),
                        ("description", get("description", Value::Null)),
                        own,
                    ]);
                }
                obj(vec![
                    ("type", get("type", Value::from("function"))),
                    ("name", get("name", Value::from(""))),
                    ("description", get("description", Value::Null)),
                    ("parameters", get("parameters", Value::Null)),
                    ("strict", get("strict", Value::Bool(false))),
                ])
            })
            .collect(),
    )
}

/// What a response says besides its output: the request's own settings as the API repeats them.
struct Ctx {
    id: String,
    created: u64,
    model: String,
    /// The server's `system_fingerprint` as JSON (`super::fingerprint_json`: null where the operator said none), which every response object carries, and the
    /// version of the weights after it where they may be replaced (`super::weights::field`).
    fingerprint: String,
    echo: Vec<(&'static str, Value)>,
}

impl Ctx {
    /// The context of a response to `v`, which is kept where `store` (`super::stored`), and runs in the background where `background`.
    fn new(v: &Value, model: &str, fingerprint: String, store: bool, background: bool) -> Ctx {
        let get = |k: &str, or: Value| v.get(k).filter(|x| **x != Value::Null).cloned().unwrap_or(or);
        let echo = vec![
            ("background", Value::Bool(background)),
            ("error", Value::Null),
            ("instructions", get("instructions", Value::Null)),
            ("max_output_tokens", get("max_output_tokens", Value::Null)),
            ("metadata", get("metadata", Value::Object(vec![]))),
            ("parallel_tool_calls", get("parallel_tool_calls", Value::Bool(true))),
            ("previous_response_id", get("previous_response_id", Value::Null)),
            // (`minimal` is run as none, and said so)
            (
                "reasoning",
                obj(vec![
                    (
                        "effort",
                        v.get("reasoning").and_then(|r| r.get("effort")).map_or(Value::Null, |e| {
                            if e.as_str() == Some("minimal") {
                                Value::from("none")
                            } else {
                                e.clone()
                            }
                        }),
                    ),
                    ("summary", Value::Null),
                ]),
            ),
            ("store", Value::Bool(store)),
            ("temperature", get("temperature", Value::from(1u64))),
            ("text", obj(vec![("format", v.get("text").and_then(|t| t.get("format")).cloned().unwrap_or_else(|| obj(vec![("type", Value::from("text"))])))])),
            ("tool_choice", get("tool_choice", Value::from("auto"))),
            ("tools", tools_echo(v)),
            ("top_p", get("top_p", Value::from(1u64))),
            // (what the specification's response has beside: the penalties asked for, no tool-call limit, the one tier, and the keys of a request, null where it sent none)
            ("presence_penalty", get("presence_penalty", Value::from(0u64))),
            ("frequency_penalty", get("frequency_penalty", Value::from(0u64))),
            ("top_logprobs", Value::from(0u64)),
            ("max_tool_calls", get("max_tool_calls", Value::Null)),
            ("service_tier", Value::from("default")),
            ("safety_identifier", get("safety_identifier", Value::Null)),
            ("prompt_cache_key", get("prompt_cache_key", Value::Null)),
            ("truncation", Value::from(if v.get("truncation").and_then(Value::as_str) == Some("auto") { "auto" } else { "disabled" })),
            ("user", get("user", Value::Null)),
        ];
        // (its id, 128 random bits from the system's source: what finds a stored response, so not one a caller could guess from another's)
        Ctx { id: format!("resp_{}", crate::service::random_hex(16)), created: now(), model: model.to_string(), fingerprint, echo }
    }

    /// The response object: its `status` (`queued`, `in_progress`, `completed`, `incomplete`, `failed`), its output items (JSON each), and its usage once it
    /// is known.
    fn response(&self, status: &str, reason: Option<&str>, output: &[String], usage: Option<(usize, usize, usize, usize)>, error: Option<&str>) -> String {
        let mut f = vec![
            format!("\"id\":{}", jstr(&self.id)),
            "\"object\":\"response\"".to_string(),
            format!("\"created_at\":{}", self.created),
            // (when it was completed, where it was: not before, and not for one that failed)
            format!("\"completed_at\":{}", if matches!(status, "completed" | "incomplete") { now().to_string() } else { "null".to_string() }),
            format!("\"status\":\"{status}\""),
            format!("\"model\":{}", jstr(&self.model)),
            format!("\"system_fingerprint\":{}", self.fingerprint),
            format!("\"output\":[{}]", output.join(",")),
            format!("\"incomplete_details\":{}", reason.map_or("null".to_string(), |r| format!("{{\"reason\":\"{r}\"}}"))),
        ];
        for (k, x) in &self.echo {
            if *k == "error" {
                f.push(format!("\"error\":{}", error.map_or("null".to_string(), |m| format!("{{\"code\":\"server_error\",\"message\":{}}}", jstr(m)))));
            } else {
                f.push(format!("\"{k}\":{}", json::to_compact(x)));
            }
        }
        f.push(format!(
            "\"usage\":{}",
            // (input, output, the input tokens found in the cache, which are among the input's, and the thinking's tokens, which are among the output's)
            usage.map_or("null".to_string(), |(i, o, cached, thought)| format!(
                "{{\"input_tokens\":{i},\"input_tokens_details\":{{\"cached_tokens\":{cached}}},\"output_tokens\":{o},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\"total_tokens\":{}}}",
                thought.min(o),
                i + o
            ))
        ));
        format!("{{{}}}", f.join(","))
    }
}

/// A new id for an item of the output: `msg_`, `rs_`, `fc_` and 16 hex digits.
fn item_id(prefix: &str) -> String {
    format!("{prefix}_{:016x}", crate::sampler::fresh_seed())
}

fn message_item(id: &str, status: &str, text: Option<&str>) -> String {
    let content = text.map_or(String::new(), |t| format!("{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}", jstr(t)));
    format!("{{\"id\":\"{id}\",\"type\":\"message\",\"status\":\"{status}\",\"role\":\"assistant\",\"content\":[{content}]}}")
}

fn reasoning_item(id: &str, text: &str) -> String {
    format!("{{\"id\":\"{id}\",\"type\":\"reasoning\",\"summary\":[],\"content\":[{{\"type\":\"reasoning_text\",\"text\":{}}}]}}", jstr(text))
}

/// A call the model made by `name`, named as the request named it: a function of a namespace by its own name, beside its namespace's.
fn call_item(spaces: &[Spaced], id: &str, call_id: &str, name: &str, args: &str, status: &str) -> String {
    let of = spaces.iter().find(|x| x.joined == name);
    format!(
        "{{\"id\":\"{id}\",\"type\":\"function_call\",\"status\":\"{status}\",\"call_id\":{},\"name\":{}{},\"arguments\":{}}}",
        jstr(call_id),
        jstr(of.map_or(name, |x| &x.name)),
        of.map_or(String::new(), |x| format!(",\"namespace\":{}", jstr(&x.space))),
        jstr(args)
    )
}

/// `incomplete` where the reply was cut at its length.
fn status_of(finish: &str) -> (&'static str, Option<&'static str>) {
    if finish == "length" {
        ("incomplete", Some("max_output_tokens"))
    } else {
        ("completed", None)
    }
}

/// The item of the output that is being written.
enum Cur {
    Think { id: String, text: String },
    Text { id: String, text: String },
    Call { id: String, call_id: String, name: String, args: String },
}

/// The events of a streamed response, each with its number in the order they go: one output item is open at a time, its events sent as the deltas come.
struct Events<'a> {
    s: &'a mut dyn Conn,
    seq: u64,
    /// The items that are done, as JSON (the response's output where it ends).
    done: Vec<String>,
    cur: Option<Cur>,
    /// The request's functions that are in namespaces.
    spaces: &'a [Spaced],
}

impl Events<'_> {
    /// An event: its type, its number, and `fields`.
    fn send(&mut self, kind: &str, fields: Vec<(&str, Value)>) -> bool {
        let mut o = vec![("type", Value::from(kind)), ("sequence_number", Value::from(self.seq))];
        o.extend(fields);
        self.seq += 1;
        let ev = format!("event: {kind}\ndata: {}\n\n", json::to_compact(&obj(o)));
        self.s.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes()).and_then(|_| self.s.flush()).is_ok()
    }

    fn raw(&mut self, kind: &str, key: &str, json: &str) -> bool {
        let v = json::parse(json).unwrap_or(Value::Null);
        self.send(kind, vec![(key, v)])
    }

    fn index(&self) -> Value {
        Value::from(self.done.len() as u64)
    }

    /// The open item ends: its closing events, and it is among the done.
    fn close(&mut self) -> bool {
        let Some(cur) = self.cur.take() else { return true };
        let (index, mut ok) = (self.index(), true);
        let item = match cur {
            Cur::Think { id, text } => {
                ok &= self.send(
                    "response.reasoning_text.done",
                    vec![
                        ("item_id", Value::from(id.as_str())),
                        ("output_index", index.clone()),
                        ("content_index", Value::from(0u64)),
                        ("text", Value::from(text.as_str())),
                    ],
                );
                reasoning_item(&id, &text)
            }
            Cur::Text { id, text } => {
                let part = format!("{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}", jstr(&text));
                ok &= self.send(
                    "response.output_text.done",
                    vec![
                        ("item_id", Value::from(id.as_str())),
                        ("output_index", index.clone()),
                        ("content_index", Value::from(0u64)),
                        ("text", Value::from(text.as_str())),
                        ("logprobs", Value::Array(vec![])),
                    ],
                );
                ok &= self.send(
                    "response.content_part.done",
                    vec![
                        ("item_id", Value::from(id.as_str())),
                        ("output_index", index.clone()),
                        ("content_index", Value::from(0u64)),
                        ("part", json::parse(&part).unwrap_or(Value::Null)),
                    ],
                );
                message_item(&id, "completed", Some(&text))
            }
            Cur::Call { id, call_id, name, args } => {
                ok &= self.send(
                    "response.function_call_arguments.done",
                    vec![
                        ("item_id", Value::from(id.as_str())),
                        ("output_index", index.clone()),
                        ("name", Value::from(self.spaces.iter().find(|x| x.joined == name).map_or(name.as_str(), |x| x.name.as_str()))),
                        ("arguments", Value::from(args.as_str())),
                    ],
                );
                call_item(self.spaces, &id, &call_id, &name, &args, "completed")
            }
        };
        ok &= self.raw_item("response.output_item.done", &item);
        self.done.push(item);
        ok
    }

    fn raw_item(&mut self, kind: &str, item: &str) -> bool {
        let index = self.index();
        let v = json::parse(item).unwrap_or(Value::Null);
        self.send(kind, vec![("output_index", index), ("item", v)])
    }

    /// A message item opened with its (empty) text part: `output_item.added` and `content_part.added`, as the text's own events then refer to them (a client that keeps the response as the events build it needs the part to be there).
    fn open_text(&mut self) -> bool {
        let id = item_id("msg");
        let mut ok = self.raw_item("response.output_item.added", &message_item(&id, "in_progress", None));
        let index = self.index();
        ok &= self.send(
            "response.content_part.added",
            vec![
                ("item_id", Value::from(id.as_str())),
                ("output_index", index),
                ("content_index", Value::from(0u64)),
                ("part", json::parse("{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[],\"logprobs\":[]}").unwrap_or(Value::Null)),
            ],
        );
        self.cur = Some(Cur::Text { id, text: String::new() });
        ok
    }

    /// What a delta adds: thinking, answer text, and calls, each in an item of its own kind (a change of kind ends the open item and begins another).
    fn delta(&mut self, d: &Delta) -> bool {
        let mut ok = true;
        if !d.reasoning.is_empty() {
            if !matches!(self.cur, Some(Cur::Think { .. })) {
                ok &= self.close();
                let id = item_id("rs");
                ok &= self.raw_item("response.output_item.added", &format!("{{\"id\":\"{id}\",\"type\":\"reasoning\",\"summary\":[],\"content\":[]}}"));
                self.cur = Some(Cur::Think { id, text: String::new() });
            }
            if let Some(Cur::Think { id, text }) = &mut self.cur {
                text.push_str(&d.reasoning);
                let (id, index) = (id.clone(), Value::from(self.done.len() as u64));
                ok &= self.send(
                    "response.reasoning_text.delta",
                    vec![
                        ("item_id", Value::from(id.as_str())),
                        ("output_index", index),
                        ("content_index", Value::from(0u64)),
                        ("delta", Value::from(d.reasoning.as_str())),
                    ],
                );
            }
        }
        if !d.content.is_empty() {
            if !matches!(self.cur, Some(Cur::Text { .. })) {
                ok &= self.close();
                ok &= self.open_text();
            }
            if let Some(Cur::Text { id, text }) = &mut self.cur {
                text.push_str(&d.content);
                let (id, index) = (id.clone(), Value::from(self.done.len() as u64));
                ok &= self.send(
                    "response.output_text.delta",
                    vec![
                        ("item_id", Value::from(id.as_str())),
                        ("output_index", index),
                        ("content_index", Value::from(0u64)),
                        ("delta", Value::from(d.content.as_str())),
                        ("logprobs", Value::Array(vec![])),
                    ],
                );
            }
        }
        for c in &d.calls {
            match c {
                ToolEv::Start { id: call_id, name, .. } => {
                    ok &= self.close();
                    let id = item_id("fc");
                    ok &= self.raw_item("response.output_item.added", &call_item(self.spaces, &id, call_id, name, "", "in_progress"));
                    self.cur = Some(Cur::Call { id, call_id: call_id.clone(), name: name.clone(), args: String::new() });
                }
                ToolEv::Args { args, .. } => {
                    if let Some(Cur::Call { id, args: all, .. }) = &mut self.cur {
                        all.push_str(args);
                        let (id, index) = (id.clone(), Value::from(self.done.len() as u64));
                        ok &= self.send(
                            "response.function_call_arguments.delta",
                            vec![("item_id", Value::from(id.as_str())), ("output_index", index), ("delta", Value::from(args.as_str()))],
                        );
                    }
                }
                ToolEv::Content(_) => {}
            }
        }
        ok
    }
}

/// The calls this server runs, as a streamed response tells them: each an `mcp_call` item, opened as its call begins and done as it ends. No item is open
/// beside them (a round's last is closed before its calls run).
struct StreamUi<'a, 'b> {
    ev: &'a mut Events<'b>,
    asked: &'a dyn Fn() -> bool,
    /// The item that is open, and when something was last sent.
    open: Option<String>,
    quiet: std::time::Instant,
}

impl super::toolrun::Ui for StreamUi<'_, '_> {
    fn begins(&mut self, c: &super::toolrun::Ran) -> bool {
        let id = item_id("mcp");
        let index = self.ev.index();
        let at = || vec![("item_id", Value::from(id.as_str())), ("output_index", index.clone())];
        let args = |k: &'static str| at().into_iter().chain([(k, Value::from(c.args.as_str()))]).collect::<Vec<_>>();
        let ok = self.ev.raw_item("response.output_item.added", &super::toolrun::item(&id, c))
            && self.ev.send("response.mcp_call.in_progress", at())
            && self.ev.send("response.mcp_call_arguments.delta", args("delta"))
            && self.ev.send("response.mcp_call_arguments.done", args("arguments"));
        (self.open, self.quiet) = (Some(id), std::time::Instant::now());
        ok
    }

    fn ends(&mut self, c: &super::toolrun::Ran) -> bool {
        self.quiet = std::time::Instant::now();
        let mut ok = true;
        // (a call that is not run is an item all the same, begun and done at once)
        let id = self.open.take().unwrap_or_else(|| {
            let id = item_id("mcp");
            ok = self.ev.raw_item("response.output_item.added", &super::toolrun::item(&id, c));
            id
        });
        let kind = if c.status == "completed" { "response.mcp_call.completed" } else { "response.mcp_call.failed" };
        let (index, item) = (self.ev.index(), super::toolrun::item(&id, c));
        ok = ok
            && self.ev.send(kind, vec![("item_id", Value::from(id.as_str())), ("output_index", index)])
            && self.ev.raw_item("response.output_item.done", &item);
        self.ev.done.push(item);
        ok
    }

    fn waits(&mut self) -> bool {
        if self.quiet.elapsed() >= WAIT_TICK {
            self.quiet = std::time::Instant::now();
            if !sse_comment(self.ev.s) {
                return false;
            }
        }
        !client_gone(self.ev.s) && !(self.asked)()
    }
}

/// The calls this server runs, for a response that is not streamed: its items so far, and whether it is still wanted.
struct WholeUi<'a> {
    items: &'a mut Vec<String>,
    wanted: &'a dyn Fn() -> bool,
}

impl super::toolrun::Ui for WholeUi<'_> {
    fn begins(&mut self, _: &super::toolrun::Ran) -> bool {
        true
    }

    fn ends(&mut self, c: &super::toolrun::Ran) -> bool {
        self.items.push(super::toolrun::item(&item_id("mcp"), c));
        true
    }

    fn waits(&mut self) -> bool {
        (self.wanted)()
    }
}

/// What a response's rounds have come to: the prompts' and the replies' tokens, and each round's counts and stop flag.
struct Tally {
    prompt: usize,
    tokens: usize,
    found: Vec<Arc<AtomicU32>>,
    thought: Vec<Arc<AtomicU32>>,
    aborts: Vec<Arc<AtomicBool>>,
}

impl Tally {
    fn usage(&self) -> Option<(usize, usize, usize, usize)> {
        let sum = |l: &[Arc<AtomicU32>]| l.iter().map(|t| t.load(Ordering::Relaxed) as usize).sum();
        Some((self.prompt, self.tokens, sum(&self.found), sum(&self.thought)))
    }

    fn stop(&self) {
        self.aborts.iter().for_each(|a| a.store(true, Ordering::Relaxed));
    }

    /// A round's calls run and the next round begun (`Run::work`): where its reply comes, or why there is none.
    #[allow(clippy::too_many_arguments)]
    fn onward<'s, 'e>(
        &mut self,
        sc: &'s std::thread::Scope<'s, 'e>,
        sh: &'e Shared,
        tx: &Sender<Job>,
        run: &mut super::toolrun::Run,
        ui: &mut dyn super::toolrun::Ui,
        tracked: &super::Tracked,
        pace: Pace,
    ) -> std::result::Result<Receiver<Out>, super::toolrun::Stop> {
        let st = run.work(sh, tx, &tracked.id, ui)?;
        let (rx, m) = super::toolrun::go(sc, sh, st, pace).map_err(|(e, code)| super::toolrun::Stop::Failed(e, code))?;
        tracked.seq(&m.abort);
        self.prompt += m.prompt;
        self.found.push(m.cached);
        self.thought.extend(m.thought);
        self.aborts.push(m.abort);
        Ok(rx)
    }
}

/// Why a response is incomplete whose calls a bound of the operator's ended.
fn bound_of(run: &super::toolrun::Run) -> &'static str {
    if run.status == "max_tokens" {
        "max_output_tokens"
    } else {
        run.status
    }
}

/// The items of a round of a response that is not streamed, before its calls: its thinking, where it is shown, and its message, where it has text.
fn round_items(run: &super::toolrun::Run, hide_reasoning: bool) -> Vec<String> {
    let (said, thought) = run.said();
    let think = (!thought.is_empty() && !hide_reasoning).then(|| reasoning_item(&item_id("rs"), thought));
    think.into_iter().chain((!said.is_empty()).then(|| message_item(&item_id("msg"), "completed", Some(said)))).collect()
}

/// What a 404 of response `id` adds where a bound of the store let it go in `scope` (else nothing: deleted, never kept, or another key's, which a caller
/// cannot tell apart).
fn why_gone(store: &super::stored::Responses, id: &str, scope: &[u8; 32]) -> String {
    use super::stored::Gone;
    match store.why_gone(id, scope) {
        Some(Gone::Idle) => {
            let idle = store.bounds().idle.map_or(0, |d| d.as_secs());
            let time = if idle >= 60 && idle % 60 == 0 { format!("{} minutes", idle / 60) } else { format!("{idle} seconds") };
            format!(" It was let go after {time} unused (--responses-store-ttl).")
        }
        Some(Gone::Room) => " It was let go for the room of newer responses (--responses-store, --responses-store-bytes).".to_string(),
        None => String::new(),
    }
}

/// `body` (a response object) with its status `cancelled`.
fn cancelled(body: &str) -> String {
    match json::parse(body) {
        Ok(v) => json::to_compact(&with(&v, "status", Value::from("cancelled"))),
        Err(_) => body.to_string(),
    }
}

/// A stored response by its id (`rest`: `ID`, `ID/input_items` or `ID/cancel`), in the scope of the request's key (`super::key_scope`): `GET` the response
/// object as it was answered (one that runs in the background, as it stands); `DELETE` it let go (OpenAI's `{"id", "object": "response", "deleted": true}`;
/// one that runs is stopped); `GET .../input_items` its own input items in OpenAI's list (`limit` 1 to 100, 20 where not given; `order` `desc`, the
/// default, or `asc`; `after`, an item's id: the items after it); `POST .../cancel` stops one that runs in the background and answers it `cancelled`, and
/// for one that does not run is vLLM's 400. One that is not kept, or is another key's, is 404 in vLLM's words, with why where a bound let it go.
pub(super) fn by_id(s: &mut dyn Conn, req: &Req, rt: &crate::runtime::context::Context, method: &str, rest: &str) {
    let cors = req.cors.as_str();
    let (id, sub) = rest.split_once('/').unwrap_or((rest, ""));
    let (store, scope) = (&rt.responses, super::key_scope(req.auth.as_deref()));
    let missing = |s: &mut dyn Conn| fail(s, cors, 404, &format!("Response with id '{id}' not found.{}", why_gone(store, id, &scope)));
    match (method, sub) {
        ("GET", "") => match store.get(id, &scope) {
            Some(k) => respond_with(s, 200, "application/json", cors, k.body.as_bytes()),
            None => missing(s),
        },
        ("DELETE", "") => {
            if !store.remove(id, &scope) {
                return missing(s);
            }
            // (one that ran in the background: its request said to end, as /v1/glyd/requests/ID says it)
            super::track_cancel(rt, id, &scope, "asked");
            respond_with(s, 200, "application/json", cors, format!("{{\"id\":{},\"object\":\"response\",\"deleted\":true}}", jstr(id)).as_bytes())
        }
        ("POST", "cancel") => match store.cancel(id, &scope, cancelled) {
            super::stored::Cancel::Cancelled(body) => {
                super::track_cancel(rt, id, &scope, "asked");
                respond_with(s, 200, "application/json", cors, body.as_bytes())
            }
            super::stored::Cancel::NotRunning => fail(s, cors, 400, "Cannot cancel a synchronous response."),
            super::stored::Cancel::Missing => missing(s),
        },
        ("GET", "input_items") => {
            let Some(k) = store.get(id, &scope) else { return missing(s) };
            let q = req.path.split_once('?').map_or("", |x| x.1);
            let arg = |name: &str| q.split('&').find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='));
            let Some(limit) = arg("limit").map_or(Some(20), |l| l.parse::<usize>().ok().filter(|n| (1..=100).contains(n))) else {
                return fail(s, cors, 400, "limit must be an integer from 1 to 100");
            };
            let asc = match arg("order") {
                None | Some("desc") => false,
                Some("asc") => true,
                Some(_) => return fail(s, cors, 400, "order must be asc or desc"),
            };
            let mut items = match json::parse(&k.input) {
                Ok(Value::Array(l)) => l,
                _ => Vec::new(),
            };
            if !asc {
                items.reverse();
            }
            let item_of = |i: &Value| i.get("id").and_then(Value::as_str).map(str::to_string);
            let from = arg("after").map_or(0, |a| items.iter().position(|i| item_of(i).as_deref() == Some(a)).map_or(items.len(), |p| p + 1));
            let page: Vec<Value> = items.iter().skip(from).take(limit).cloned().collect();
            let more = from + page.len() < items.len();
            let edge = |i: Option<&Value>| i.and_then(item_of).map_or(Value::Null, Value::String);
            let body = obj(vec![
                ("object", Value::from("list")),
                ("first_id", edge(page.first())),
                ("last_id", edge(page.last())),
                ("has_more", Value::Bool(more)),
                ("data", Value::Array(page)),
            ]);
            respond_with(s, 200, "application/json", cors, json::to_compact(&body).as_bytes())
        }
        (_, "" | "cancel" | "input_items") => fail(s, cors, 405, "method not allowed"),
        _ => fail(s, cors, 404, &format!("Invalid URL ({method} {})", req.path.split('?').next().unwrap_or(""))),
    }
}

/// A new id for an input item that came without one (the store lists them by id, as OpenAI's `input_items` does): its kind's prefix (`item_id`).
fn input_id(item: &Value) -> String {
    let prefix = match item.get("type").and_then(Value::as_str) {
        Some("function_call") => "fc",
        Some("function_call_output") => "fco",
        Some("reasoning") => "rs",
        Some("message") | None => "msg",
        Some(_) => "item",
    };
    item_id(prefix)
}

/// The request's own input as the items the store keeps (`input_items`): a string a user's message of one `input_text` part, a message given by its role alone
/// a `message`, and each item that has no `id` one of its own.
fn input_items(v: &Value) -> Vec<Value> {
    let items = match v.get("input") {
        Some(Value::String(t)) => vec![obj(vec![
            ("type", Value::from("message")),
            ("role", Value::from("user")),
            ("content", Value::Array(vec![obj(vec![("type", Value::from("input_text")), ("text", Value::String(t.clone()))])])),
        ])],
        Some(Value::Array(l)) => l.clone(),
        _ => Vec::new(),
    };
    items
        .into_iter()
        .map(|mut item| {
            if let Value::Object(fields) = &mut item {
                if !fields.iter().any(|(k, _)| k == "type") && fields.iter().any(|(k, _)| k == "role") {
                    fields.insert(0, ("type".to_string(), Value::from("message")));
                }
                if !fields.iter().any(|(k, x)| k == "id" && x.as_str().is_some_and(|i| !i.is_empty())) {
                    let id = input_id(&Value::Object(fields.clone()));
                    fields.retain(|(k, _)| k != "id");
                    fields.insert(0, ("id".to_string(), Value::String(id)));
                }
            }
            item
        })
        .collect()
}

/// `v` with `key` set to `x` (in its place where it is there, else last).
fn with(v: &Value, key: &str, x: Value) -> Value {
    let mut fields = v.as_object().map(<[(String, Value)]>::to_vec).unwrap_or_default();
    match fields.iter_mut().find(|(k, _)| k == key) {
        Some(f) => f.1 = x,
        None => fields.push((key.to_string(), x)),
    }
    Value::Object(fields)
}

/// The turns the request goes on from (`previous_response_id`; `[]` where it names none): the stored text itself, shared with the store, not a copy. A chain past
/// what this server goes on from is refused before it is read.
pub(super) fn prior_of(sh: &Shared, req: &Req, v: &Value) -> std::result::Result<Arc<str>, Refused> {
    let (store, scope) = (&sh.rt.responses, super::key_scope(req.auth.as_deref()));
    Ok(match v.get("previous_response_id") {
        None | Some(Value::Null) => Arc::from("[]"),
        Some(Value::String(p)) => match store.get(p, &scope) {
            // (one that runs in the background, or ended cancelled or failed, has no turns to go on from)
            Some(k) if k.turns.is_empty() => {
                let status = json::parse(&k.body).ok().and_then(|b| b.get("status").and_then(Value::as_str).map(str::to_string)).unwrap_or_default();
                return Err((400, format!("Previous response with id '{p}' cannot be continued: its status is {status}")));
            }
            Some(k) if k.turns.len() > chain_bytes(sh.window) => {
                let (has, most) = (k.turns.len(), chain_bytes(sh.window));
                return Err((
                    400,
                    format!("Previous response with id '{p}' holds {has} bytes of turns, more than the {most} this server goes on from ({CHAIN_BYTES_PER_TOKEN} a token of its context): send the turns that matter as input"),
                ));
            }
            Some(k) => k.turns,
            None => {
                let off = if store.on() { why_gone(store, p, &scope) } else { " (this server keeps no responses: --responses-store 0)".to_string() };
                return Err((404, format!("Previous response with id '{p}' not found.{off}")));
            }
        },
        Some(_) => return Err((400, "previous_response_id must be a string".to_string())),
    })
}

/// The chat request of the whole conversation: the turns `prior` holds, then the request's own input.
pub(super) fn whole_of(v: &Value, prior: &str) -> std::result::Result<Value, Refused> {
    let mut items: Vec<Value> = match json::parse(prior) {
        // (a call this server ran for an earlier response is read as the model saw it)
        Ok(Value::Array(turns)) => super::toolrun::plain(turns),
        _ => Vec::new(),
    };
    let o = if items.is_empty() {
        chat_of(v)
    } else {
        items.extend(input_items(v));
        chat_of(&with(v, "input", Value::Array(items)))
    };
    o.map(|o| super::with_model(o, v)).map_err(|m| (400, m))
}

/// One Responses request on `s`.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req) {
    let cors = req.cors.as_str();
    let body = match super::json_body(req) {
        Ok(b) => b,
        Err((code, m)) => return fail(s, cors, code, &m),
    };
    // (the body's size, as it came or as it inflated, for what a run in the background is counted to hold: the body itself is let go once read)
    let body_bytes = req.body.get().len().max(body.len());
    let Some(v) = super::read_json(req, body).filter(|v| matches!(v, Value::Object(_))) else {
        return fail(s, cors, 400, "the body is not a JSON object");
    };
    // (the store: a request goes on from a response its key stored, and what it answers is kept unless it says `store: false`, OpenAI's default being true)
    let (store, scope) = (&sh.rt.responses, super::key_scope(req.auth.as_deref()));
    let keep = store.on() && v.get("store").and_then(Value::as_bool) != Some(false);
    // (run in the background: answered at once, read back by its id, so only where it is kept; a stream of it is not kept here to be read again)
    let background = v.get("background").and_then(Value::as_bool) == Some(true);
    if background && !keep {
        let why = if store.on() { "store is false" } else { "this server keeps no responses (--responses-store 0)" };
        return fail(s, cors, 400, &format!("background needs the response to be stored, to be read by its id when it has run, and {why}"));
    }
    if background && v.get("stream").and_then(Value::as_bool) == Some(true) {
        return fail(s, cors, 400, "background with stream is not supported: send it without stream, and read the response by its id (GET /v1/responses/ID)");
    }
    let prior = match prior_of(sh, req, &v) {
        Ok(prior) => prior,
        Err((code, why)) => return fail(s, cors, code, &why),
    };
    let input_json = json::to_compact(&Value::Array(input_items(&v)));
    // (who a response in the background is counted for: the key the server verified, where it has one, and the client's address (the caller `glyd service`
    // verified, where it passed the request on: `Req::caller`); and what its run holds
    // besides what is kept: the request as it came and as it was read, and the turns it goes on from, which is refused here, before anything is read or
    // run for it, where the running ones leave it no room)
    let client = super::stored::Client { key: req.key_verified.then_some(scope), address: req.caller().map(super::conns::address_of) };
    let held_before_prompt = 2 * body_bytes + prior.len() + input_json.len();
    if background {
        if let Err((code, why)) = store.may_begin(client, held_before_prompt) {
            return fail(s, cors, code, &why);
        }
    }
    // (the operator's tool servers, where there are any: which of their tools the request takes, src/server/toolrun.rs)
    let picked = match if s.counts() { Ok(None) } else { super::toolrun::of_response(sh, &v) } {
        Ok(p) => p,
        Err((code, m)) => return fail(s, cors, code, &m),
    };
    // (the stored turns, then this input: read once to make the prompt and let go of once it is made)
    let mut o = match whole_of(picked.as_ref().map_or(&v, |p| &p.0), &prior) {
        Ok(o) => o,
        Err((code, m)) => return fail(s, cors, code, &m),
    };
    // what is kept of a finished response: the response object, its input, and the turns a request that goes on from it begins with (the turns it went on
    // from, its input and its output, joined as text: nothing of them is read again)
    let kept_of = |body: &str, output: &[String]| super::stored::Kept {
        body: body.into(),
        input: input_json.as_str().into(),
        turns: concat_arrays(&[&prior, &input_json, &format!("[{}]", output.join(","))]).into(),
    };
    let put = |id: &str, body: &str, output: &[String]| {
        if keep {
            store.put(id, scope, kept_of(body, output));
        }
    };
    // (the response's id names the request for its status and its cancel, as a completion's does: `/v1/glyd/requests/ID`)
    // (the response names the adapter it ran with as its model, as chat's reply does: `reply_name`)
    let mut ctx = Ctx::new(&v, &super::reply_name(sh, &v), super::fingerprint_json(sh) + &super::weights::field(&sh.rt), keep, background);
    let Some(tracked) = super::Tracked::begin(&sh.rt, &ctx.id) else { return fail(s, cors, 400, &format!("a request with the id {} is running", ctx.id)) };
    let mut run = picked.and_then(|(_, pick)| super::toolrun::Run::of(sh, &mut o, &pick, false));
    let started = start_chat(sh, tx, &o, false);
    let spaces = spaces_of(&v);
    // (the request read and its chat request: let go of now that the prompt is made, so a run holds none of them)
    drop((o, v));
    let Started { h, cfg, prompt_tokens, api, truncated, .. } = match started {
        Ok(st) => st,
        Err((code, m)) => {
            tracked.failed(&m);
            return fail(s, cors, code, &m);
        }
    };
    tracked.seq(&h.abort);
    let abort = h.abort.clone();
    let mut tally = Tally {
        prompt: prompt_tokens,
        tokens: 0,
        found: vec![h.cached.clone()],
        thought: h.thought.clone().into_iter().collect(),
        aborts: vec![abort.clone()],
    };
    // (what was dropped from the input to fit, where the request asked for that: `truncation: "auto"`)
    if let Some(t) = truncated.filter(|t| *t != super::overflow::Truncated::default()) {
        ctx.echo.push(("truncated", obj(vec![("messages", Value::from(t.messages as u64)), ("tokens", Value::from(t.tokens as u64))])));
    }
    // (however the run's thread leaves, a response in the background leaves the running ones: `finish` below, or this guard, made as it begins, where the
    // run's thread is not made or unwinds)
    struct Running<'a>(&'a super::stored::Responses, String);
    impl Drop for Running<'_> {
        fn drop(&mut self) {
            self.0.abandon(&self.1);
        }
    }
    let mut _running = None;
    if background {
        // (kept as it stands before it is answered, with its stop flag: a cancel that comes as the client reads the answer finds it)
        let queued = ctx.response("queued", None, &[], None, None);
        let at_start = super::stored::Kept { body: queued.as_str().into(), input: input_json.as_str().into(), turns: "".into() };
        // (what the run holds beside what is kept: the request as it came and as it was read, the turns it goes on from, its prompt's tokens)
        let held = held_before_prompt + 4 * prompt_tokens;
        if let Err((code, why)) = store.begin(&ctx.id, scope, client, abort.clone(), at_start, held) {
            abort.store(true, Ordering::Relaxed);
            tracked.failed(&why);
            return fail(s, cors, code, &why);
        }
        _running = Some(Running(store, ctx.id.clone()));
        respond_with(s, 200, "application/json", cors, queued.as_bytes());
        // (the client has its answer: the connection is let go, a client that reads to its end too, and the run goes on with none)
        s.end();
    }
    let (out_tx, out_rx) = std::sync::mpsc::channel::<Out>();
    // (a reply that is not streamed sends no delta: its first token is told apart, for a response in the background to stand `in_progress` from it)
    let (first_tx, first_rx) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|sc| {
        let (tok, pace) = (&sh.tok, api.pace());
        let mut out_rx = out_rx;
        // (whether the request was asked to end: where it has rounds, by its id, for a round's own flag is set where a stop of the reply's ends it too)
        let rounds = run.is_some();
        let stopped = || if rounds { tracked.asked() } else { abort.load(Ordering::Relaxed) };
        // (the output items of the rounds before the last, where the response is not streamed)
        let mut before: Vec<String> = Vec::new();
        let first = background.then_some(first_tx);
        // (the thread that reads the engine's events: where the system will not make it, the request ends failed, and a response in the background is kept
        // `failed` and leaves the running ones)
        let made = if store.refuse_spawn() {
            Err(std::io::Error::other("no thread"))
        } else {
            std::thread::Builder::new().name("glyd-reply".into()).spawn_scoped(sc, move || drive(0, h, Choice::new(cfg), tok, pace, out_tx, first, &[]))
        };
        if let Err(e) = made {
            let why = format!("the server cannot start another thread for this request ({e}): try again");
            abort.store(true, Ordering::Relaxed);
            tracked.failed(&why);
            if background {
                store.finish(&ctx.id, super::stored::Kept { turns: "".into(), ..kept_of(&ctx.response("failed", None, &[], None, Some(&why)), &[]) });
                return;
            }
            return respond_with(s, 503, "application/json", &format!("{cors}Retry-After: 1\r\n"), error_body(&why, 503).as_bytes());
        }
        if background {
            // the run with no client: it stands `in_progress` from its first token, and is kept as it ends, `cancelled` where its stop flag was set (a
            // cancel by its id, or by /v1/glyd/requests/ID/cancel); a cancel or a delete that came first keeps what it made of it (`stored::finish`)
            let mut begun = false;
            let ended = loop {
                if !begun && first_rx.try_recv().is_ok() {
                    begun = true;
                    store.update(&ctx.id, ctx.response("in_progress", None, &[], None, None));
                }
                match out_rx.recv_timeout(Duration::from_millis(100)) {
                    Err(RecvTimeoutError::Timeout) | Ok(Out::Delta(..) | Out::Progress(..)) => {}
                    Ok(Out::Done { mut done, mut thinking, .. }) => {
                        tally.tokens += done.tokens;
                        let mut bound = None;
                        if let Some(r) = run.as_mut().and_then(|r| r.round(&mut done, &mut thinking, stopped()).then_some(r)) {
                            before.extend(round_items(r, api.hide_reasoning));
                            let mut ui = WholeUi { items: &mut before, wanted: &|| !stopped() };
                            match tally.onward(sc, sh, tx, r, &mut ui, &tracked, pace) {
                                Ok(rx) => {
                                    out_rx = rx;
                                    continue;
                                }
                                Err(super::toolrun::Stop::Bound) => bound = Some(bound_of(r)),
                                Err(super::toolrun::Stop::Left) => {}
                                Err(super::toolrun::Stop::Failed(e, _)) => {
                                    tracked.failed(&e);
                                    break super::stored::Kept { turns: "".into(), ..kept_of(&ctx.response("failed", None, &before, None, Some(&e)), &[]) };
                                }
                            }
                            (done.content, thinking) = (None, None);
                        }
                        let (output, status, reason) = after_rounds(&mut before, bound, whole_output(&done, thinking, api.hide_reasoning, &spaces));
                        let usage = tally.usage();
                        if stopped() {
                            break super::stored::Kept { turns: "".into(), ..kept_of(&cancelled(&ctx.response(status, reason, &output, usage, None)), &[]) };
                        }
                        let body = ctx.response(status, reason, &output, usage, None);
                        break kept_of(&body, &output);
                    }
                    // (stopped by its flag: cancelled, whatever the engine said of it)
                    Ok(Out::Failed(..)) if stopped() => {
                        break super::stored::Kept { turns: "".into(), ..kept_of(&cancelled(&ctx.response("in_progress", None, &[], None, None)), &[]) };
                    }
                    Ok(Out::Failed(e, _)) => {
                        tracked.failed(&e);
                        break super::stored::Kept { turns: "".into(), ..kept_of(&ctx.response("failed", None, &[], None, Some(&e)), &[]) };
                    }
                    Err(RecvTimeoutError::Disconnected) => {
                        tracked.failed("the engine stopped");
                        break super::stored::Kept { turns: "".into(), ..kept_of(&ctx.response("failed", None, &[], None, Some("the engine stopped")), &[]) };
                    }
                }
            };
            // (stopped by its flag: its request is said to end cancelled, whoever set it, before its end is told)
            if stopped() {
                super::track_cancel(&sh.rt, &ctx.id, &scope, "asked");
            }
            store.finish(&ctx.id, ended);
            return;
        }
        if api.stream {
            let mut early = super::afar::at_first(&sh.rt, &out_rx);
            if let Some(Out::Failed(e, status)) = &early {
                eprintln!("glyd: a request failed: {e}");
                tracked.failed(e);
                return fail(s, cors, *status, e);
            }
            let more = super::stream_headers(req, prompt_tokens);
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n{cors}{more}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
            let mut ev = Events { s, seq: 0, done: Vec::new(), cur: None, spaces: &spaces };
            let begun = ev.s.write_all(head.as_bytes()).is_ok()
                && ev.raw("response.created", "response", &ctx.response("in_progress", None, &[], None, None))
                && ev.raw("response.in_progress", "response", &ctx.response("in_progress", None, &[], None, None));
            let mut ok = begun;
            while ok {
                match early.take().map_or_else(|| out_rx.recv_timeout(WAIT_TICK), Ok) {
                    Err(RecvTimeoutError::Timeout) => ok = sse_comment(ev.s) && !client_gone(ev.s),
                    Ok(Out::Delta(_, d)) => {
                        let d = match run.as_mut() {
                            Some(r) => r.delta(d),
                            None => d,
                        };
                        ok = ev.delta(&d);
                    }
                    // (the Responses API has no event for how far the prompt is read: none is asked for here)
                    Ok(Out::Progress(..)) => {}
                    Ok(Out::Done { mut last, mut done, mut thinking, .. }) => {
                        tally.tokens += done.tokens;
                        if let Some(r) = run.as_mut() {
                            last = r.delta(last);
                        }
                        let mut fine = ev.delta(&last) && ev.close();
                        let mut bound = None;
                        if let Some(r) = run.as_mut().and_then(|r| r.round(&mut done, &mut thinking, stopped()).then_some(r)) {
                            if !fine {
                                break;
                            }
                            let mut ui = StreamUi { ev: &mut ev, asked: &stopped, open: None, quiet: std::time::Instant::now() };
                            match tally.onward(sc, sh, tx, r, &mut ui, &tracked, pace) {
                                Ok(rx) => {
                                    out_rx = rx;
                                    continue;
                                }
                                Err(super::toolrun::Stop::Bound) => bound = Some(bound_of(r)),
                                Err(super::toolrun::Stop::Left) if stopped() => {}
                                Err(super::toolrun::Stop::Left) => break,
                                Err(super::toolrun::Stop::Failed(e, _)) => {
                                    early = Some(Out::Failed(e, 500));
                                    continue;
                                }
                            }
                        }
                        if ev.done.is_empty() {
                            // (a reply with no words: the message is there, empty, as OpenAI's is)
                            fine = fine && ev.open_text() && ev.close();
                        }
                        let (status, reason) =
                            status_of(if ev.done.iter().any(|i| i.contains("\"type\":\"function_call\"")) { "tool_calls" } else { done.finish_reason });
                        let (status, reason) = bound.map_or((status, reason), |b| ("incomplete", Some(b)));
                        let kind = if status == "completed" { "response.completed" } else { "response.incomplete" };
                        let body = ctx.response(status, reason, &ev.done, tally.usage(), None);
                        // (kept before the last event goes: a client's next turn, sent as it reads it, finds it)
                        put(&ctx.id, &body, &ev.done);
                        let _ = fine && ev.raw(kind, "response", &body) && ev.s.write_all(b"0\r\n\r\n").is_ok();
                        return;
                    }
                    Ok(Out::Failed(e, _)) => {
                        eprintln!("glyd: a request failed: {e}");
                        tracked.failed(&e);
                        let body = ctx.response("failed", None, &ev.done, None, Some(&e));
                        let _ = ev.raw("response.failed", "response", &body) && ev.s.write_all(b"0\r\n\r\n").is_ok();
                        return;
                    }
                    Err(RecvTimeoutError::Disconnected) => return tracked.failed("the engine stopped"),
                }
            }
            // (the client went away: the engine stops after the pass it is in)
            tracked.gone();
            tally.stop();
            return;
        }
        loop {
            match out_rx.recv_timeout(WAIT_TICK) {
                Err(RecvTimeoutError::Timeout) if client_gone(s) => {
                    tracked.gone();
                    tally.stop();
                    return;
                }
                Err(RecvTimeoutError::Timeout) | Ok(Out::Delta(..) | Out::Progress(..)) => {}
                Ok(Out::Done { mut done, mut thinking, .. }) => {
                    tally.tokens += done.tokens;
                    let mut bound = None;
                    if let Some(r) = run.as_mut().and_then(|r| r.round(&mut done, &mut thinking, stopped()).then_some(r)) {
                        before.extend(round_items(r, api.hide_reasoning));
                        let mut ui = WholeUi { items: &mut before, wanted: &|| !client_gone(&*s) && !stopped() };
                        match tally.onward(sc, sh, tx, r, &mut ui, &tracked, pace) {
                            Ok(rx) => {
                                out_rx = rx;
                                continue;
                            }
                            Err(super::toolrun::Stop::Bound) => bound = Some(bound_of(r)),
                            Err(super::toolrun::Stop::Left) if stopped() => {}
                            Err(super::toolrun::Stop::Left) => return tracked.gone(),
                            Err(super::toolrun::Stop::Failed(e, status)) => {
                                tracked.failed(&e);
                                return fail(s, cors, status, &e);
                            }
                        }
                        (done.content, thinking) = (None, None);
                    }
                    let (output, status, reason) = after_rounds(&mut before, bound, whole_output(&done, thinking, api.hide_reasoning, &spaces));
                    let body = ctx.response(status, reason, &output, tally.usage(), None);
                    put(&ctx.id, &body, &output);
                    return respond_with(s, 200, "application/json", cors, body.as_bytes());
                }
                Ok(Out::Failed(e, status)) => {
                    tracked.failed(&e);
                    return fail(s, cors, status, &e);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    tracked.failed("the engine stopped");
                    return fail(s, cors, 500, "the engine stopped");
                }
            }
        }
    });
}

/// The bytes of turns a request may go on from (`previous_response_id`): `CHAIN_BYTES_PER_TOKEN` a token of the context, and never under 64 KiB. A chain
/// longer than the context can hold is cut to fit anyway (`truncation: "auto"`) or refused; past this it is refused before it is read, so that no
/// request (and no run in the background) holds megabytes of turns its prompt cannot take.
pub(super) const CHAIN_BYTES_PER_TOKEN: usize = 32;

fn chain_bytes(window: usize) -> usize {
    (window * CHAIN_BYTES_PER_TOKEN).max(64 << 10)
}

/// JSON arrays (each `[...]`, compact) as one: their items in order, joined as text.
fn concat_arrays(parts: &[&str]) -> String {
    let mut o = String::with_capacity(parts.iter().map(|p| p.len()).sum::<usize>() + 2);
    o.push('[');
    for p in parts {
        let inner = p.trim().strip_prefix('[').and_then(|x| x.strip_suffix(']')).unwrap_or("").trim();
        if inner.is_empty() {
            continue;
        }
        if o.len() > 1 {
            o.push(',');
        }
        o.push_str(inner);
    }
    o.push(']');
    o
}

/// `last`, a reply's output items with its status and why it is incomplete, after the items of the rounds before it (`before`); where a bound ended the calls,
/// those are all there is, and the bound is why.
fn after_rounds(
    before: &mut Vec<String>,
    bound: Option<&'static str>,
    last: (Vec<String>, &'static str, Option<&'static str>),
) -> (Vec<String>, &'static str, Option<&'static str>) {
    let mut all = std::mem::take(before);
    if let Some(b) = bound {
        return (all, "incomplete", Some(b));
    }
    all.extend(last.0);
    (all, last.1, last.2)
}

/// The output items of a reply that came whole (its thinking, unless it is hidden; its message, where it has text or no call; its calls), its status and why
/// it is incomplete.
fn whole_output(
    done: &crate::choice::Done,
    thinking: Option<String>,
    hide_reasoning: bool,
    spaces: &[Spaced],
) -> (Vec<String>, &'static str, Option<&'static str>) {
    let mut output = Vec::new();
    if let Some(t) = thinking.filter(|t| !t.is_empty() && !hide_reasoning) {
        output.push(reasoning_item(&item_id("rs"), &t));
    }
    let text = done.content.as_deref().filter(|t| !t.is_empty());
    if text.is_some() || done.calls.is_empty() {
        output.push(message_item(&item_id("msg"), "completed", Some(text.unwrap_or(""))));
    }
    for c in &done.calls {
        output.push(call_item(spaces, &item_id("fc"), &tools::new_id(), &c.name, &c.arguments, "completed"));
    }
    let (status, reason) = status_of(if done.calls.is_empty() { done.finish_reason } else { "tool_calls" });
    (output, status, reason)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tests::{at, call, serve_script};

    /// The JSON of each event of a stream (its `data:` line).
    fn events(body: &str) -> Vec<Value> {
        body.lines().filter_map(|l| l.strip_prefix("data: ")).map(|d| json::parse(d).unwrap()).collect()
    }

    /// P5e: the input tokens a response found in the cache are in its usage (`input_tokens_details.cached_tokens`, among `input_tokens`): none the first time a prompt is
    /// seen in its cache scope (`cache_salt`), and none told to a request with no scope.
    #[test]
    fn the_usage_counts_the_input_tokens_found_in_the_cache() {
        let addr = serve_script("the answer");
        let q = |salt: &str| {
            format!(r#"{{"model":"m","max_output_tokens":20,"temperature":0{salt},"input":"LONG"}}"#).replace("LONG", "the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills")
        };
        let cached = |body: &str| {
            let d = parse(body);
            (at(&d, &["usage", "input_tokens"]).as_u64().unwrap(), at(&d, &["usage", "input_tokens_details", "cached_tokens"]).as_u64().unwrap())
        };
        let a = r#","cache_salt":"tenant-a""#;
        let (st, first) = call(addr, "/v1/responses", &q(a));
        assert_eq!(st, 200, "{first}");
        let (input, none) = cached(&first);
        assert_eq!(none, 0);
        let (again, found) = cached(&call(addr, "/v1/responses", &q(a)).1);
        assert!(again == input && found >= 32 && found < input && found % crate::kv::PAGE as u64 == 0, "{found} of {input}");
        // no scope: nothing told, twice
        assert_eq!((cached(&call(addr, "/v1/responses", &q("")).1).1, cached(&call(addr, "/v1/responses", &q("")).1).1), (0, 0));
    }

    const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    const WEATHER: &str = r#"{"type":"function","name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true}"#;

    fn parse(t: &str) -> Value {
        json::parse(t).unwrap()
    }

    /// The request shapes the official SDK sends (`client.responses.create`): a string input with instructions; a list of items with messages of every role, a call and its output; a JSON schema in `text.format`.
    #[test]
    fn a_responses_request_as_the_chat_one() {
        let o = chat_of(&parse(r#"{"model":"m","input":"hi","instructions":"Be brief.","max_output_tokens":50,"temperature":0.2,"top_p":0.9,"store":false,"stream":true,"metadata":{"a":"b"}}"#)).unwrap();
        let roles: Vec<&str> = at(&o, &["messages"]).as_array().unwrap().iter().filter_map(|m| m.get("role").and_then(Value::as_str)).collect();
        assert_eq!(roles, ["system", "user"]);
        assert_eq!(at(&o, &["messages", "0", "content"]).as_str(), Some("Be brief."));
        assert_eq!((at(&o, &["max_tokens"]).as_u64(), at(&o, &["stream"]).as_bool()), (Some(50), Some(true)));
        assert!(o.get("store").is_none() && o.get("metadata").is_none() && o.get("model").is_none());

        let items = format!(
            r#"{{"input":[{{"role":"developer","content":"Rules."}},{{"type":"message","role":"user","content":[{{"type":"input_text","text":"What is it?"}},{{"type":"input_image","image_url":"data:image/png;base64,AAAA"}}]}},
            {{"type":"message","role":"assistant","content":[{{"type":"output_text","text":"Let me look.","annotations":[]}}]}},
            {{"type":"reasoning","id":"rs_1","summary":[]}},
            {{"type":"function_call","call_id":"call_1","name":"get_weather","arguments":"{{\"city\":\"Paris\"}}"}},
            {{"type":"function_call_output","call_id":"call_1","output":"sunny"}}],
            "tools":[{WEATHER}],"tool_choice":{{"type":"function","name":"get_weather"}},"parallel_tool_calls":false,
            "text":{{"format":{{"type":"json_schema","name":"w","schema":{{"type":"object"}},"strict":true}}}},"reasoning":{{"effort":"minimal"}}}}"#
        );
        let o = chat_of(&parse(&items)).unwrap();
        let m = at(&o, &["messages"]).as_array().unwrap();
        let roles: Vec<&str> = m.iter().filter_map(|m| m.get("role").and_then(Value::as_str)).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool"], "{o:?}");
        // (the call joins the assistant's message before it)
        assert_eq!(at(&m[2], &["tool_calls", "0", "function", "name"]).as_str(), Some("get_weather"));
        assert_eq!(at(&m[2], &["tool_calls", "0", "id"]).as_str(), Some("call_1"));
        assert_eq!((at(&m[3], &["tool_call_id"]).as_str(), at(&m[3], &["content"]).as_str()), (Some("call_1"), Some("sunny")));
        assert_eq!(at(&m[1], &["content", "1", "type"]).as_str(), Some("image_url"));
        assert_eq!(at(&o, &["tools", "0", "function", "name"]).as_str(), Some("get_weather"));
        assert_eq!(at(&o, &["tools", "0", "function", "strict"]).as_bool(), Some(true));
        assert_eq!(at(&o, &["tool_choice", "function", "name"]).as_str(), Some("get_weather"));
        assert_eq!(at(&o, &["response_format", "json_schema", "schema", "type"]).as_str(), Some("object"));
        assert_eq!((at(&o, &["parallel_tool_calls"]).as_bool(), at(&o, &["reasoning_effort"]).as_str()), (Some(false), Some("none")));
        // (what the chat path reads from it)
        assert!(tools::template_messages_with(&o, Some(&mut tools::Media { sees: true, ..Default::default() })).is_ok());
        assert!(tools::tools_of(&o).unwrap().is_some());
        assert!(constraint_spec(&o).unwrap().is_some());

        for (bad, want) in [
            (r#"{"input":"x","conversation":"conv_1"}"#, "conversation is not supported"),
            (r#"{"input":"x","tools":[{"type":"web_search_preview"}]}"#, "tool of type `web_search_preview` is not supported"),
            (r#"{"input":[{"type":"item_reference","id":"msg_1"}]}"#, "item_reference is not supported"),
            (r#"{"input":[{"type":"computer_call"}]}"#, "`computer_call` is not supported"),
            (r#"{"input":"x","text":{"format":{"type":"xml"}}}"#, "text.format of type `xml`"),
            (r#"{}"#, "input: Field required"),
            (r#"{"input":[],"instructions":"only"}"#, "no message to answer"),
        ] {
            let e = chat_of(&parse(bad)).unwrap_err();
            assert!(e.contains(want), "{bad}: {e}");
        }
    }

    fn ask(addr: std::net::SocketAddr, body: &str) -> (u16, String) {
        call(addr, "/v1/responses", body)
    }

    /// A request with `method` and the bearer `key` (none: no Authorization), and its answer (one with a Content-Length).
    fn send(addr: std::net::SocketAddr, method: &str, path: &str, key: Option<&str>, body: &str) -> (u16, String) {
        use std::io::{Read, Write};
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
        let head = format!(
            "{method} {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        c.write_all(format!("{head}{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), rest.to_string())
    }

    /// The text of a response's message.
    fn said(d: &Value) -> String {
        let out = d.get("output").and_then(Value::as_array).unwrap();
        out.iter().find(|i| at(i, &["type"]).as_str() == Some("message")).map(|m| at(m, &["content", "0", "text"]).as_str().unwrap().to_string()).unwrap()
    }

    /// The store (OpenAI's `store`, true where a request does not say): `previous_response_id` goes on from a kept response exactly as sending its turns does (the
    /// same input tokens and, at temperature 0, the same reply), a streamed response is kept too, `GET`, `input_items` (its own input) and `DELETE` answer in
    /// OpenAI's shapes and the cancel of one that did not run in the background is refused as vLLM refuses it; `store: false` keeps nothing, and a request with
    /// another key finds nothing.
    #[test]
    fn a_stored_response_goes_on_and_is_read_and_deleted_by_its_id() {
        let rt = crate::runtime::context::Context::new();
        rt.responses.set_bounds(super::super::stored::Bounds { count: 1024, ..Default::default() });
        let template = crate::server::tests::qwen3_template();
        let addr = crate::server::tests::serve_fake_in(crate::sched::tests::Fake::new(64, 32), Some(&template), 2, false, None, &[], rt);
        let post = |key: &str, body: &str| {
            let (st, b) = send(addr, "POST", "/v1/responses", Some(key), body);
            assert_eq!(st, 200, "{b}");
            parse(&b)
        };
        let first = post("a", r#"{"input":"w1 w2","max_output_tokens":5,"temperature":0}"#);
        let id = at(&first, &["id"]).as_str().unwrap().to_string();
        assert!(id.len() == 37 && id[5..].bytes().all(|c| c.is_ascii_hexdigit()) && at(&first, &["store"]).as_bool() == Some(true), "{id}");
        // going on from it is sending its turns
        let next = post("a", &format!(r#"{{"input":"w3","previous_response_id":"{id}","max_output_tokens":5,"temperature":0}}"#));
        let turns = format!(
            r#"[{{"role":"user","content":[{{"type":"input_text","text":"w1 w2"}}]}},{{"type":"message","role":"assistant","content":[{{"type":"output_text","text":{}}}]}},{{"role":"user","content":[{{"type":"input_text","text":"w3"}}]}}]"#,
            jstr(&said(&first))
        );
        let whole = post("a", &format!(r#"{{"input":{turns},"store":false,"max_output_tokens":5,"temperature":0}}"#));
        assert_eq!(at(&next, &["usage", "input_tokens"]), at(&whole, &["usage", "input_tokens"]));
        assert!(at(&next, &["usage", "input_tokens"]).as_u64() > at(&first, &["usage", "input_tokens"]).as_u64());
        assert_eq!((said(&next), at(&next, &["previous_response_id"]).as_str()), (said(&whole), Some(id.as_str())));
        let (next_id, whole_id) = (at(&next, &["id"]).as_str().unwrap(), at(&whole, &["id"]).as_str().unwrap());
        // another key finds nothing, and goes on from nothing
        assert_eq!(send(addr, "GET", &format!("/v1/responses/{id}"), Some("b"), "").0, 404);
        let (st, b) = send(addr, "POST", "/v1/responses", Some("b"), &format!(r#"{{"input":"w3","previous_response_id":"{id}"}}"#));
        assert!(st == 404 && b.contains(&format!("Previous response with id '{id}' not found.")), "{st} {b}");
        // read back as it was answered; its input items, its own (the next's are its own input, not the turns it went on from)
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{id}"), Some("a"), "");
        assert_eq!((st, parse(&b)), (200, first.clone()));
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{next_id}/input_items"), Some("a"), "");
        let items = parse(&b);
        assert_eq!((st, at(&items, &["object"]).as_str(), at(&items, &["has_more"]).as_bool()), (200, Some("list"), Some(false)), "{b}");
        assert_eq!(at(&items, &["data"]).as_array().map(<[Value]>::len), Some(1));
        assert_eq!((at(&items, &["data", "0", "role"]).as_str(), at(&items, &["data", "0", "content", "0", "text"]).as_str()), (Some("user"), Some("w3")));
        assert!(at(&items, &["first_id"]).as_str().is_some_and(|i| i.starts_with("msg_")) && at(&items, &["first_id"]) == at(&items, &["last_id"]));
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{whole_id}/input_items?order=asc&limit=2"), Some("a"), "");
        assert!(st == 404 && b.contains("not found"), "store false keeps nothing: {st} {b}");
        // (vLLM's cancel of a response that did not run in the background)
        let (st, b) = send(addr, "POST", &format!("/v1/responses/{id}/cancel"), Some("a"), "");
        assert!(st == 400 && b.contains("Cannot cancel a synchronous response."), "{st} {b}");
        let (st, b) = send(addr, "DELETE", &format!("/v1/responses/{id}"), Some("a"), "");
        assert_eq!((st, parse(&b)), (200, parse(&format!(r#"{{"id":"{id}","object":"response","deleted":true}}"#))));
        assert_eq!(send(addr, "GET", &format!("/v1/responses/{id}"), Some("a"), "").0, 404);
        assert_eq!(send(addr, "DELETE", &format!("/v1/responses/{id}"), Some("a"), "").0, 404);
        // a streamed response is kept as its last event says it, here with no key
        let (st, body) = call(addr, "/v1/responses", r#"{"input":"w4","stream":true,"max_output_tokens":3,"temperature":0}"#);
        let last = events(&body).pop().unwrap();
        assert_eq!((st, at(&last, &["response", "store"]).as_bool()), (200, Some(true)), "{body}");
        let streamed = at(&last, &["response", "id"]).as_str().unwrap();
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{streamed}"), None, "");
        assert_eq!((st, &parse(&b)), (200, at(&last, &["response"])));
    }

    /// `f` true within thirty seconds, checked every 10 ms.
    fn until(what: &str, mut f: impl FnMut() -> bool) {
        for _ in 0..3000 {
            if f() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("{what}: not within thirty seconds");
    }

    /// A server of the fake model on its own runtime context, its decode steps `delay` apart.
    fn fake_server(delay: u64) -> (std::net::SocketAddr, Arc<crate::runtime::context::Context>) {
        let rt = crate::runtime::context::Context::new();
        rt.responses.set_bounds(super::super::stored::Bounds { count: 1024, ..Default::default() });
        let mut f = crate::sched::tests::Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(delay);
        let template = crate::server::tests::qwen3_template();
        (crate::server::tests::serve_fake_in(f, Some(&template), 2, false, None, &[], rt.clone()), rt)
    }

    /// A server of the fake model with its own runtime context and its own life (what a drain stops and counts in flight), its decode steps `delay` apart.
    fn fake_server_life(delay: u64) -> (std::net::SocketAddr, Arc<crate::runtime::context::Context>, Arc<crate::ops::Life>) {
        let rt = crate::runtime::context::Context::new();
        rt.responses.set_bounds(super::super::stored::Bounds { count: 1024, ..Default::default() });
        let life = Arc::new(crate::ops::Life::default());
        let mut f = crate::sched::tests::Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(delay);
        let window = f.store.len() * crate::kv::PAGE;
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let shared = Arc::new(Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: Some(Chat::from_template(&crate::server::tests::qwen3_template()).unwrap()),
            name: "fake".to_string(),
            defaults: Params { temperature: 1.0, ..Params::default() },
            window,
            vocab: 2048,
            operator: Operator::default(),
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let addr = listen_in("127.0.0.1:0", "fake", window, None, false, tx.clone(), Arc::new(AtomicBool::new(false)), life.clone(), rt.clone()).unwrap();
        std::thread::spawn(move || work_with(&mut crate::sched::Sched::new(f, 2), shared, &rx, &tx));
        (addr, rt, life)
    }

    /// A response in the background holds what its run holds until it ends: its place among the requests in flight, and its bytes (its response and input
    /// items, and its request as it came, twice) within `--responses-store-bytes`, so that queuing them does not take memory past the bound: a second whose
    /// bytes would pass it is refused (503). Each way out gives them back: its end, its cancel, its delete, a cancel by its request's id; and a drain takes no
    /// new one and waits for the one that runs, whose place and bytes are then given back.
    #[test]
    fn a_background_response_holds_its_request_until_it_ends() {
        use super::super::stored::Bounds;
        let (addr, rt, life) = fake_server_life(50);
        rt.responses.set_bounds(Bounds { count: 16, bytes: 12_000, idle: None });
        // (a request of some 2,000 bytes: its run holds some 7,000 of the bound, with its response as it stands)
        let pad = "x".repeat(2000);
        let start = |tokens: usize| {
            let body = format!(r#"{{"input":"w1 w2","max_output_tokens":{tokens},"temperature":0,"background":true,"metadata":{{"pad":"{pad}"}}}}"#);
            let (st, b) = send(addr, "POST", "/v1/responses", None, &body);
            (st, parse(&b))
        };
        let running = || rt.responses.figures().running;
        let bytes = || rt.responses.figures().bytes;
        let (st, one) = start(400);
        assert_eq!(st, 200, "{one:?}");
        let one = at(&one, &["id"]).as_str().unwrap().to_string();
        assert!(bytes() > 6000 && life.inflight() == 1, "{} bytes, {} in flight", bytes(), life.inflight());
        let (st, two) = start(400);
        assert!(st == 503 && json::to_compact(&two).contains("--responses-store-bytes"), "{st} {two:?}");
        assert_eq!((running(), life.inflight()), (1, 1), "the refused one holds nothing");
        // its cancel gives the bytes back, its end gives its place back; then another is taken
        assert_eq!(send(addr, "POST", &format!("/v1/responses/{one}/cancel"), None, "").0, 200);
        assert_eq!(running(), 0);
        until("its place in flight is given back", || life.inflight() == 0);
        let kept = bytes();
        // a delete, the same
        let (_, d) = start(400);
        let del = at(&d, &["id"]).as_str().unwrap().to_string();
        assert_eq!(send(addr, "DELETE", &format!("/v1/responses/{del}"), None, "").0, 200);
        assert_eq!((running(), bytes()), (0, kept));
        until("the deleted one's place is given back", || life.inflight() == 0);
        // a cancel by its request's id (the cancel of every request, or one by its id): its run ends, as cancelled, and gives them back
        let (_, c) = start(400);
        let cid = at(&c, &["id"]).as_str().unwrap().to_string();
        until("it runs", || at(&parse(&send(addr, "GET", &format!("/v1/glyd/requests/{cid}"), None, "").1), &["state"]).as_str() == Some("running"));
        assert_eq!(send(addr, "POST", &format!("/v1/glyd/requests/{cid}/cancel"), None, "").0, 200);
        until("the aborted one leaves the running ones", || running() == 0 && life.inflight() == 0);
        assert_eq!(at(&parse(&send(addr, "GET", &format!("/v1/responses/{cid}"), None, "").1), &["status"]).as_str(), Some("cancelled"));
        // its end
        let (_, e) = start(3);
        let eid = at(&e, &["id"]).as_str().unwrap().to_string();
        until("it ends", || running() == 0 && life.inflight() == 0);
        assert_eq!(at(&parse(&send(addr, "GET", &format!("/v1/responses/{eid}"), None, "").1), &["status"]).as_str(), Some("incomplete"));
        // a drain: no new one, and the one that runs is waited for and gives its place and its bytes back as it ends
        let (_, f) = start(20);
        let fid = at(&f, &["id"]).as_str().unwrap().to_string();
        life.begin_drain();
        assert_eq!(start(3).0, 503, "a drain takes no new one");
        assert_eq!(life.wait_idle(std::time::Duration::from_secs(30)), 0, "the drain waits for the one that runs");
        assert_eq!(running(), 0);
        assert_eq!(at(&parse(&send(addr, "GET", &format!("/v1/responses/{fid}"), None, "").1), &["status"]).as_str(), Some("incomplete"));
    }

    /// The store is off unless the operator turns it on: a response says `store: false`, its id finds nothing, and `background` is refused, each saying so.
    #[test]
    fn the_store_is_off_unless_the_operator_turns_it_on() {
        let addr = crate::server::tests::serve_fake_in(
            crate::sched::tests::Fake::new(64, 32),
            Some(&crate::server::tests::qwen3_template()),
            1,
            false,
            None,
            &[],
            crate::runtime::context::Context::new(),
        );
        let (st, b) = send(addr, "POST", "/v1/responses", None, r#"{"input":"w1","max_output_tokens":2}"#);
        let d = parse(&b);
        assert_eq!((st, at(&d, &["store"]).as_bool()), (200, Some(false)), "{b}");
        let id = at(&d, &["id"]).as_str().unwrap();
        assert_eq!(send(addr, "GET", &format!("/v1/responses/{id}"), None, "").0, 404);
        let (st, b) = send(addr, "POST", "/v1/responses", None, &format!(r#"{{"input":"w2","previous_response_id":"{id}"}}"#));
        assert!(st == 404 && b.contains("--responses-store 0"), "{st} {b}");
        let (st, b) = send(addr, "POST", "/v1/responses", None, r#"{"input":"w1","background":true}"#);
        assert!(st == 400 && b.contains("--responses-store 0"), "{st} {b}");
    }

    /// A response in the background that goes on from a stored one holds the turns it goes on from, and they are counted with it toward
    /// `--responses-store-bytes` from before it is run: three continuations of a response of some 50 KB of turns count three times those turns beside the
    /// stored response (before, a run counted only its own request, a few hundred bytes); a request is refused (503) where the running ones would pass the
    /// bound with it (`stored` holds that refusal). A chain longer than the server goes on from (32 bytes a token of its context, at least 64 KiB) is
    /// refused before it is read (400).
    #[test]
    fn a_continuation_counts_the_turns_it_goes_on_from_and_a_long_chain_is_refused() {
        let (addr, rt) = fake_server(50);
        let post = |body: String| {
            let (st, b) = send(addr, "POST", "/v1/responses", None, &body);
            (st, parse(&b))
        };
        // (turns of 100 words, a user's and an assistant's in turn, the last a user's: an input the context holds the end of, its oldest turns cut)
        let turns = |n: usize| -> String {
            let items: Vec<String> = (0..n)
                .map(|k| {
                    let words: String = (0..100).map(|i| format!("w{} ", (k * 100 + i) % 1000 + 1)).collect();
                    format!(r#"{{"role":"{}","content":"{words}"}}"#, if k % 2 == 0 { "user" } else { "assistant" })
                })
                .collect();
            format!("[{}]", items.join(","))
        };
        let words = turns(101);
        let (st, first) = post(format!(r#"{{"input":{words},"truncation":"auto","max_output_tokens":2}}"#));
        assert_eq!(st, 200, "{first:?}");
        let id = at(&first, &["id"]).as_str().unwrap().to_string();
        let (stored, chain) = (rt.responses.figures().bytes, words.len());
        let mut runs = Vec::new();
        for _ in 0..3 {
            let (st, d) = post(format!(r#"{{"input":"w1","previous_response_id":"{id}","truncation":"auto","max_output_tokens":400,"background":true}}"#));
            assert_eq!(st, 200, "{d:?}");
            runs.push(at(&d, &["id"]).as_str().unwrap().to_string());
        }
        let held = rt.responses.figures().bytes;
        assert!(held >= stored + 3 * chain, "three runs count the turns they go on from: {held} bytes, {stored} stored, {chain} of turns");
        for r in &runs {
            assert_eq!(send(addr, "POST", &format!("/v1/responses/{r}/cancel"), None, "").0, 200);
        }
        assert!(rt.responses.figures().bytes < stored + 3 * chain, "given back");
        // a chain past 64 KiB (this server's context is 1,024 tokens): refused before it is read
        let long = turns(161);
        let (st, d) = post(format!(r#"{{"input":{long},"truncation":"auto","max_output_tokens":2}}"#));
        assert_eq!(st, 200, "{d:?}");
        let lid = at(&d, &["id"]).as_str().unwrap().to_string();
        let (st, d) = post(format!(r#"{{"input":"w1","previous_response_id":"{lid}","truncation":"auto","max_output_tokens":2}}"#));
        assert!(st == 400 && json::to_compact(&d).contains("more than the 65536 this server goes on from"), "{st} {d:?}");
    }

    /// The shares of the places in the background are keyed by what the server verified: on a server with a key, one address takes 16 of the key's 64 and
    /// another address gets its own; on a server with none, a token the client chose is no key, and its caller is its address, which takes 16 whatever
    /// tokens it sends.
    #[test]
    fn the_shares_of_background_places_are_keyed_by_what_the_server_verified() {
        let start = |addr: std::net::SocketAddr, key: &str| {
            send(addr, "POST", "/v1/responses", Some(key), r#"{"input":"w1","max_output_tokens":400,"background":true}"#)
        };
        // (no key on the server: every token a client sends is its own choice)
        let (open, _rt) = fake_server(50);
        for i in 0..super::super::stored::BACKGROUND_PER_ADDRESS {
            assert_eq!(start(open, &format!("chosen-{i}")).0, 200, "{i}");
        }
        let (st, b) = start(open, "chosen-new");
        assert!(st == 429 && b.contains("for this address"), "a new token is no new share: {st} {b}");
        // (a key on the server: the address's 16 of the key's places)
        let rt = crate::runtime::context::Context::new();
        rt.responses.set_bounds(super::super::stored::Bounds { count: 1024, ..Default::default() });
        let mut f = crate::sched::tests::Fake::new(64, 32);
        f.decode_delay = std::time::Duration::from_millis(50);
        let keyed = crate::server::tests::serve_fake_in(f, Some(&crate::server::tests::qwen3_template()), 2, false, Some("k"), &[], rt.clone());
        for _ in 0..super::super::stored::BACKGROUND_PER_ADDRESS {
            assert_eq!(start(keyed, "k").0, 200);
        }
        let (st, b) = start(keyed, "k");
        assert!(st == 429 && b.contains("for this address"), "{st} {b}");
        assert_eq!(rt.responses.figures().running, super::super::stored::BACKGROUND_PER_ADDRESS);
    }

    /// Where the thread that reads the engine's events cannot be made, the request ends failed and its place is given back: a response in the background is
    /// kept `failed` and leaves the running ones; one answered whole is 503.
    #[test]
    fn a_run_whose_thread_cannot_be_made_gives_its_place_back() {
        let (addr, rt) = fake_server(0);
        rt.responses.fail_spawn.store(true, Ordering::Relaxed);
        let (st, b) = send(addr, "POST", "/v1/responses", None, r#"{"input":"w1","max_output_tokens":4,"background":true}"#);
        assert_eq!(st, 200, "{b}");
        let id = at(&parse(&b), &["id"]).as_str().unwrap().to_string();
        // (answered `queued` before its run's thread is asked for: read until it has ended)
        let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
        let b = loop {
            let (_, b) = send(addr, "GET", &format!("/v1/responses/{id}"), None, "");
            if at(&parse(&b), &["status"]).as_str() != Some("queued") || std::time::Instant::now() > until {
                break b;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(at(&parse(&b), &["status"]).as_str() == Some("failed") && b.contains("cannot start another thread"), "{b}");
        assert_eq!((rt.responses.figures().running, rt.responses.figures().bytes > 0), (0, true), "its place given back, the failed one kept");
        rt.responses.fail_spawn.store(true, Ordering::Relaxed);
        let (st, b) = send(addr, "POST", "/v1/responses", None, r#"{"input":"w1","max_output_tokens":4}"#);
        assert!(st == 503 && b.contains("cannot start another thread"), "{st} {b}");
        assert_eq!(send(addr, "POST", "/v1/responses", None, r#"{"input":"w1","max_output_tokens":4}"#).0, 200, "the next is answered");
    }

    /// One key never reads, lists, cancels, deletes or goes on from another key's response, nor one of no key's (and no key, one of a key's): each is 404 in
    /// the words of one never kept, and the response is as it was. One in the background is not stopped by another key's cancel or delete.
    #[test]
    fn another_key_can_neither_read_cancel_delete_nor_continue_a_response() {
        let (addr, _rt) = fake_server(50);
        let post = |key: Option<&str>, body: &str| {
            let (st, b) = send(addr, "POST", "/v1/responses", key, body);
            assert_eq!(st, 200, "{b}");
            parse(&b)
        };
        let kept = post(Some("a"), r#"{"input":"w1 w2","max_output_tokens":3,"temperature":0}"#);
        let running = post(Some("a"), r#"{"input":"w1 w2","max_output_tokens":400,"temperature":0,"background":true}"#);
        // the one in the background: not cancelled nor deleted by another key or none, and cancelled by its own (400 tokens at 50 ms a step: it runs)
        let rid = at(&running, &["id"]).as_str().unwrap();
        for other in [Some("b"), None] {
            assert_eq!(send(addr, "POST", &format!("/v1/responses/{rid}/cancel"), other, "").0, 404);
            assert_eq!(send(addr, "DELETE", &format!("/v1/responses/{rid}"), other, "").0, 404);
        }
        let (_, b) = send(addr, "GET", &format!("/v1/responses/{rid}"), Some("a"), "");
        assert!(matches!(at(&parse(&b), &["status"]).as_str(), Some("queued" | "in_progress")), "{b}");
        let (st, b) = send(addr, "POST", &format!("/v1/responses/{rid}/cancel"), Some("a"), "");
        assert_eq!((st, at(&parse(&b), &["status"]).as_str()), (200, Some("cancelled")), "{b}");
        let none = post(None, r#"{"input":"w1 w2","max_output_tokens":3,"temperature":0}"#);
        for (d, owner) in [(&kept, Some("a")), (&running, Some("a")), (&none, None)] {
            let id = at(d, &["id"]).as_str().unwrap();
            for other in [Some("b"), None, Some("a")].into_iter().filter(|k| *k != owner) {
                let missing = format!("\"Response with id '{id}' not found.\"");
                for (method, path) in [
                    ("GET", format!("/v1/responses/{id}")),
                    ("GET", format!("/v1/responses/{id}/input_items")),
                    ("POST", format!("/v1/responses/{id}/cancel")),
                    ("DELETE", format!("/v1/responses/{id}")),
                ] {
                    let (st, b) = send(addr, method, &path, other, "");
                    assert!(st == 404 && b.contains(&missing), "{other:?} {method} {path}: {st} {b}");
                }
                let (st, b) = send(addr, "POST", "/v1/responses", other, &format!(r#"{{"input":"w3","previous_response_id":"{id}"}}"#));
                assert!(st == 404 && b.contains(&format!("\"Previous response with id '{id}' not found.\"")), "{other:?}: {st} {b}");
            }
        }
        // each as it was: the kept one the same object, the cancelled one cancelled
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{}", at(&kept, &["id"]).as_str().unwrap()), Some("a"), "");
        assert_eq!((st, parse(&b)), (200, kept.clone()));
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{rid}"), Some("a"), "");
        assert_eq!((st, at(&parse(&b), &["status"]).as_str()), (200, Some("cancelled")), "{b}");
        // (a server with a key takes that key alone: another is refused before the store is asked)
        let keyed = crate::server::tests::serve_fake_with(crate::sched::tests::Fake::new(64, 32), None, 1, false, Some("k"), &[]);
        assert_eq!(send(keyed, "GET", "/v1/responses/resp_00000000000000000000000000000000", Some("x"), "").0, 401);
    }

    /// `background: true` (vLLM's): answered at once `queued`, read by its id as it stands (`in_progress` from its first token) and as it ended, gone on from
    /// once it has; a cancel stops one that runs (its request ends `cancelled`, the response is kept `cancelled`, cannot be gone on from, and a second cancel
    /// is vLLM's 400); a delete stops one too. Refused: with `store: false`, with `stream`, on a server that keeps none. /metrics counts those that run.
    #[test]
    fn a_background_response_runs_on_and_is_cancelled() {
        let (addr, rt) = fake_server(50);
        let status = |id: &str| {
            let (st, b) = send(addr, "GET", &format!("/v1/responses/{id}"), None, "");
            assert_eq!(st, 200, "{b}");
            parse(&b)
        };
        let start = |tokens: usize| {
            let (st, b) =
                send(addr, "POST", "/v1/responses", None, &format!(r#"{{"input":"w1 w2","max_output_tokens":{tokens},"temperature":0,"background":true}}"#));
            assert_eq!(st, 200, "{b}");
            parse(&b)
        };
        // one that runs to its end
        let d = start(3);
        let id = at(&d, &["id"]).as_str().unwrap().to_string();
        assert_eq!(
            (at(&d, &["status"]).as_str(), at(&d, &["background"]).as_bool(), at(&d, &["completed_at"])),
            (Some("queued"), Some(true), &Value::Null),
            "{d:?}"
        );
        until("the response ends", || at(&status(&id), &["status"]).as_str() == Some("incomplete"));
        let done = status(&id);
        assert!(
            at(&done, &["usage", "output_tokens"]).as_u64() == Some(3)
                && at(&done, &["output"]).as_array().is_some_and(|o| !o.is_empty())
                && at(&done, &["completed_at"]).as_u64().is_some(),
            "{done:?}"
        );
        let (st, b) = send(addr, "POST", "/v1/responses", None, &format!(r#"{{"input":"w3","previous_response_id":"{id}","max_output_tokens":3}}"#));
        assert!(st == 200 && at(&parse(&b), &["usage", "input_tokens"]).as_u64() > at(&done, &["usage", "input_tokens"]).as_u64(), "{st} {b}");
        let (st, b) = send(addr, "POST", &format!("/v1/responses/{id}/cancel"), None, "");
        assert!(st == 400 && b.contains("Cannot cancel a synchronous response."), "an ended one: {st} {b}");
        // one cancelled as it runs (400 tokens at 50 ms a step: twenty seconds were it not)
        let long = at(&start(400), &["id"]).as_str().unwrap().to_string();
        until("the response runs", || at(&status(&long), &["status"]).as_str() == Some("in_progress"));
        let metrics = || send(addr, "GET", "/metrics", None, "").1;
        assert!(metrics().contains("\nglyd_responses_background 1\n"), "{}", metrics());
        let (st, b) = send(addr, "POST", &format!("/v1/responses/{long}/cancel"), None, "");
        assert_eq!((st, at(&parse(&b), &["status"]).as_str(), at(&parse(&b), &["id"]).as_str()), (200, Some("cancelled"), Some(long.as_str())), "{b}");
        let request = |id: &str| parse(&send(addr, "GET", &format!("/v1/glyd/requests/{id}"), None, "").1);
        until("its request ends cancelled", || at(&request(&long), &["how"]).as_str() == Some("cancelled"));
        assert_eq!(at(&status(&long), &["status"]).as_str(), Some("cancelled"));
        let (st, b) = send(addr, "POST", &format!("/v1/responses/{long}/cancel"), None, "");
        assert!(st == 400 && b.contains("Cannot cancel a synchronous response."), "{st} {b}");
        let (st, b) = send(addr, "POST", "/v1/responses", None, &format!(r#"{{"input":"w3","previous_response_id":"{long}"}}"#));
        assert!(st == 400 && b.contains("cannot be continued: its status is cancelled"), "{st} {b}");
        // one deleted as it runs: stopped, and nothing kept
        let gone = at(&start(400), &["id"]).as_str().unwrap().to_string();
        assert_eq!(send(addr, "DELETE", &format!("/v1/responses/{gone}"), None, "").0, 200);
        until("the deleted one's request ends", || at(&request(&gone), &["how"]).as_str() == Some("cancelled"));
        assert_eq!(send(addr, "GET", &format!("/v1/responses/{gone}"), None, "").0, 404);
        assert!(metrics().contains("\nglyd_responses_background 0\n"), "{}", metrics());
        // refused: not kept, streamed, or a server that keeps none
        for (body, want) in [
            (r#"{"input":"x","background":true,"store":false}"#, "background needs the response to be stored"),
            (r#"{"input":"x","background":true,"stream":true}"#, "background with stream is not supported"),
        ] {
            let (st, b) = send(addr, "POST", "/v1/responses", None, body);
            assert!(st == 400 && b.contains(want), "{body}: {st} {b}");
        }
        rt.responses.set_bounds(super::super::stored::Bounds { count: 0, ..Default::default() });
        let (st, b) = send(addr, "POST", "/v1/responses", None, r#"{"input":"x","background":true}"#);
        assert!(st == 400 && b.contains("--responses-store 0"), "{st} {b}");
    }

    /// An id a bound of the store let go is 404 with why, to a read and to `previous_response_id`: for the room of newer ones, or after its idle time; /metrics
    /// counts each, and what is held.
    #[test]
    fn a_response_let_go_by_a_bound_says_why() {
        use super::super::stored::Bounds;
        let (addr, rt) = fake_server(0);
        rt.responses.set_bounds(Bounds { count: 1, bytes: 1 << 20, idle: None });
        let post = || parse(&send(addr, "POST", "/v1/responses", Some("a"), r#"{"input":"w1 w2","max_output_tokens":3,"temperature":0}"#).1);
        let (one, two) = (post(), post());
        let (one, two) = (at(&one, &["id"]).as_str().unwrap(), at(&two, &["id"]).as_str().unwrap());
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{one}"), Some("a"), "");
        let room = "It was let go for the room of newer responses (--responses-store, --responses-store-bytes).";
        assert!(st == 404 && b.contains(&format!("Response with id '{one}' not found. {room}")), "{st} {b}");
        let (st, b) = send(addr, "POST", "/v1/responses", Some("a"), &format!(r#"{{"input":"w3","previous_response_id":"{one}"}}"#));
        assert!(st == 404 && b.contains(&format!("Previous response with id '{one}' not found. {room}")), "{st} {b}");
        // (another key is told nothing of it)
        let (_, b) = send(addr, "GET", &format!("/v1/responses/{one}"), Some("b"), "");
        assert!(b.contains(&format!("\"Response with id '{one}' not found.\"")), "{b}");
        let metrics = send(addr, "GET", "/metrics", None, "").1;
        assert!(metrics.contains("\nglyd_responses_stored 1\n") && metrics.contains("glyd_responses_evicted_total{why=\"room\"} 1\n"), "{metrics}");
        rt.responses.set_bounds(Bounds { count: 1, bytes: 1 << 20, idle: Some(std::time::Duration::ZERO) });
        let (st, b) = send(addr, "GET", &format!("/v1/responses/{two}"), Some("a"), "");
        assert!(st == 404 && b.contains("It was let go after 0 seconds unused (--responses-store-ttl)."), "{st} {b}");
        let metrics = send(addr, "GET", "/metrics", None, "").1;
        assert!(metrics.contains("\nglyd_responses_stored 0\n") && metrics.contains("glyd_responses_evicted_total{why=\"idle\"} 1\n"), "{metrics}");
    }

    /// What goes on from a stored response reuses of it through the prefix cache: in the same `cache_salt`, the second turn finds the first turn's prompt
    /// (its whole blocks) and is told so in its usage.
    #[test]
    fn a_continued_response_finds_the_earlier_turns_in_the_prefix_cache() {
        let rt = crate::runtime::context::Context::new();
        rt.responses.set_bounds(super::super::stored::Bounds { count: 1024, ..Default::default() });
        let addr = crate::server::tests::serve_script_in("the answer", rt);
        let long = "the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills ".repeat(3);
        let (st, b) = call(addr, "/v1/responses", &format!(r#"{{"input":"{long}","max_output_tokens":20,"temperature":0,"cache_salt":"s"}}"#));
        assert_eq!(st, 200, "{b}");
        let first = parse(&b);
        let id = at(&first, &["id"]).as_str().unwrap();
        let (st, b) = call(
            addr,
            "/v1/responses",
            &format!(r#"{{"input":"and then?","previous_response_id":"{id}","max_output_tokens":20,"temperature":0,"cache_salt":"s"}}"#),
        );
        assert_eq!(st, 200, "{b}");
        let next = parse(&b);
        let (input, found) =
            (at(&first, &["usage", "input_tokens"]).as_u64().unwrap(), at(&next, &["usage", "input_tokens_details", "cached_tokens"]).as_u64().unwrap());
        let page = crate::kv::PAGE as u64;
        assert!(
            found >= input / page * page && found < at(&next, &["usage", "input_tokens"]).as_u64().unwrap(),
            "found {found} of the first turn's {input}: {b}"
        );
        eprintln!("first turn's input {input}, output {:?}; the next found {found}", at(&first, &["usage", "output_tokens"]).as_u64());
    }

    /// A response as the SDK reads it: the object with its status, its output (the thinking, then the answer), its usage, and the request's settings repeated.
    #[test]
    fn a_response_whole() {
        let addr = serve_script("<think>\nsecret thought\n</think>\n\nthe answer");
        let (st, body) =
            ask(addr, r#"{"model":"m","input":"hi","instructions":"Be brief.","max_output_tokens":200,"temperature":0,"metadata":{"k":"v"},"user":"u1"}"#);
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        assert_eq!(
            (at(&d, &["object"]).as_str(), at(&d, &["status"]).as_str(), at(&d, &["model"]).as_str()),
            (Some("response"), Some("completed"), Some("fake"))
        );
        assert!(
            at(&d, &["id"]).as_str().is_some_and(|i| i.starts_with("resp_")) && at(&d, &["created_at"]).as_u64().is_some_and(|t| t > 1_700_000_000),
            "{body}"
        );
        assert_eq!(
            (at(&d, &["output", "0", "type"]).as_str(), at(&d, &["output", "0", "content", "0", "type"]).as_str()),
            (Some("reasoning"), Some("reasoning_text"))
        );
        assert_eq!(at(&d, &["output", "0", "content", "0", "text"]).as_str().map(str::trim), Some("secret thought"));
        assert_eq!(
            (at(&d, &["output", "1", "type"]).as_str(), at(&d, &["output", "1", "role"]).as_str(), at(&d, &["output", "1", "status"]).as_str()),
            (Some("message"), Some("assistant"), Some("completed"))
        );
        assert_eq!(at(&d, &["output", "1", "content", "0", "type"]).as_str(), Some("output_text"));
        assert_eq!(at(&d, &["output", "1", "content", "0", "text"]).as_str().map(str::trim), Some("the answer"));
        assert!(at(&d, &["output", "1", "content", "0", "annotations"]).as_array().is_some_and(<[Value]>::is_empty));
        let (i, o, t) = (
            at(&d, &["usage", "input_tokens"]).as_u64().unwrap(),
            at(&d, &["usage", "output_tokens"]).as_u64().unwrap(),
            at(&d, &["usage", "total_tokens"]).as_u64().unwrap(),
        );
        assert!(i > 0 && o > 0 && t == i + o, "{body}");
        assert_eq!(at(&d, &["usage", "output_tokens_details", "reasoning_tokens"]).as_u64(), Some(0));
        assert_eq!(
            (at(&d, &["instructions"]).as_str(), at(&d, &["max_output_tokens"]).as_u64(), at(&d, &["user"]).as_str(), at(&d, &["metadata", "k"]).as_str()),
            (Some("Be brief."), Some(200), Some("u1"), Some("v"))
        );
        assert_eq!(
            (at(&d, &["store"]).as_bool(), at(&d, &["parallel_tool_calls"]).as_bool(), at(&d, &["error"]), at(&d, &["incomplete_details"])),
            (Some(false), Some(true), &Value::Null, &Value::Null)
        );
        assert_eq!(at(&d, &["text", "format", "type"]).as_str(), Some("text"));
        // cut at the length asked for: incomplete, and why
        let (st, body) = ask(addr, r#"{"input":"hi","max_output_tokens":3}"#);
        let d = parse(&body);
        assert_eq!(
            (st, at(&d, &["status"]).as_str(), at(&d, &["incomplete_details", "reason"]).as_str()),
            (200, Some("incomplete"), Some("max_output_tokens")),
            "{body}"
        );
    }

    /// A thought that a family with a reader of its own (Gemma 4) writes after its answer has begun is an item between two messages, in the events and in the
    /// response they end with.
    #[test]
    fn a_thought_within_the_answer_is_an_item_of_its_own() {
        let reply = "Let me look.\n<|channel>thought\nIs it a string?<channel|>It is mended.<turn|>";
        let addr = crate::server::tests::serve_script_marked(reply, crate::server::tests::gemma_template(), "<turn|>");
        let (st, body) = ask(addr, r#"{"input":"hi","stream":true,"max_output_tokens":200,"temperature":0}"#);
        assert!(st == 200 && !body.contains("think>"), "{body}");
        let evs = events(&body);
        let done = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("response.completed")).unwrap();
        let items = at(done, &["response", "output"]).as_array().unwrap();
        let said: Vec<(&str, &str)> = items.iter().map(|i| (at(i, &["type"]).as_str().unwrap(), at(i, &["content", "0", "text"]).as_str().unwrap())).collect();
        assert_eq!(said, [("message", "Let me look.\n"), ("reasoning", "Is it a string?"), ("message", "It is mended.")], "{body}");
    }

    /// The stream the SDK reads: `response.created` first, each item opened, its deltas, closed, and `response.completed` last with the whole response; every event numbered in order, and the output the deltas make the output the response has.
    #[test]
    fn a_response_streamed() {
        let addr = serve_script("<think>\nsecret thought\n</think>\n\nthe answer");
        let (st, body) = ask(addr, r#"{"input":"hi","stream":true,"max_output_tokens":200,"temperature":0}"#);
        assert_eq!(st, 200, "{body}");
        // (each event has its `event:` line, the type of its data)
        for e in body.split("\n\n").filter(|e| e.starts_with("event: ")) {
            let (head, data) = e.split_once("\ndata: ").unwrap();
            assert_eq!(&head["event: ".len()..], parse(data).get("type").and_then(Value::as_str).unwrap(), "{e}");
        }
        let evs = events(&body);
        let kinds: Vec<&str> = evs.iter().map(|e| at(e, &["type"]).as_str().unwrap()).collect();
        let mut seen = kinds.clone();
        seen.dedup();
        assert_eq!(
            seen,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed"
            ],
            "{body}"
        );
        for (n, e) in evs.iter().enumerate() {
            assert_eq!(at(e, &["sequence_number"]).as_u64(), Some(n as u64), "{body}");
        }
        assert_eq!(at(&evs[0], &["response", "status"]).as_str(), Some("in_progress"));
        let (mut think, mut text) = (String::new(), String::new());
        for e in &evs {
            match at(e, &["type"]).as_str() {
                Some("response.reasoning_text.delta") => think.push_str(at(e, &["delta"]).as_str().unwrap()),
                Some("response.output_text.delta") => {
                    assert_eq!((at(e, &["output_index"]).as_u64(), at(e, &["content_index"]).as_u64()), (Some(1), Some(0)));
                    text.push_str(at(e, &["delta"]).as_str().unwrap())
                }
                _ => {}
            }
        }
        let last = evs.last().unwrap();
        let d = at(last, &["response"]);
        assert_eq!((think.trim(), text.trim()), ("secret thought", "the answer"));
        assert_eq!(at(d, &["status"]).as_str(), Some("completed"));
        assert_eq!(at(d, &["output", "0", "content", "0", "text"]).as_str(), Some(think.as_str()));
        assert_eq!(at(d, &["output", "1", "content", "0", "text"]).as_str(), Some(text.as_str()));
        assert!(at(d, &["usage", "output_tokens"]).as_u64().is_some_and(|n| n > 0));
        // the item the first event named is the one the last holds
        let added = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("response.output_item.added")).unwrap();
        assert_eq!(at(added, &["item", "id"]).as_str(), at(d, &["output", "0", "id"]).as_str());
        // a stream cut at its length ends `response.incomplete`
        let (_, body) = ask(addr, r#"{"input":"hi","stream":true,"max_output_tokens":3}"#);
        let evs = events(&body);
        let last = evs.last().unwrap();
        assert_eq!(
            (at(last, &["type"]).as_str(), at(last, &["response", "incomplete_details", "reason"]).as_str()),
            (Some("response.incomplete"), Some("max_output_tokens")),
            "{body}"
        );
    }

    /// A reply with no words still has its message, with the text part opened before the text's events refer to it: a client that builds the response from the events (the SDK's stream helper) indexes the part.
    #[test]
    fn an_empty_reply_opens_its_text_part() {
        let addr = serve_script("<|im_end|>");
        let (st, body) = ask(addr, r#"{"input":"hi","stream":true,"max_output_tokens":50,"reasoning":{"effort":"none"}}"#);
        assert_eq!(st, 200, "{body}");
        let kinds: Vec<String> = events(&body).iter().map(|e| at(e, &["type"]).as_str().unwrap().to_string()).collect();
        let pos = |k: &str| kinds.iter().position(|x| x == k).unwrap_or_else(|| panic!("no {k} in {kinds:?}"));
        assert!(
            pos("response.output_item.added") < pos("response.content_part.added") && pos("response.content_part.added") < pos("response.output_text.done"),
            "{kinds:?}"
        );
        assert!(
            pos("response.output_text.done") < pos("response.content_part.done") && pos("response.content_part.done") < pos("response.output_item.done"),
            "{kinds:?}"
        );
        let last = events(&body).pop().unwrap();
        assert_eq!(at(&last, &["response", "output", "0", "content", "0", "type"]).as_str(), Some("output_text"), "{body}");
    }

    /// A call of a function: a `function_call` item with the call's id, the function's name and its arguments as the string they are, in the whole response and in the stream (the arguments in deltas, then whole).
    #[test]
    fn a_function_call() {
        let addr = serve_script(CALL);
        let q = |extra: &str| format!(r#"{{"input":"weather in Paris?","tools":[{WEATHER}],"max_output_tokens":200,"temperature":0{extra}}}"#);
        let (st, body) = ask(addr, &q(""));
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        let call = d
            .get("output")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .find(|i| at(i, &["type"]).as_str() == Some("function_call"))
            .unwrap_or_else(|| panic!("{body}"));
        assert_eq!((at(call, &["name"]).as_str(), at(call, &["status"]).as_str()), (Some("get_weather"), Some("completed")));
        assert!(at(call, &["call_id"]).as_str().is_some_and(|c| !c.is_empty()) && at(call, &["id"]).as_str().is_some_and(|c| c.starts_with("fc_")));
        assert_eq!(parse(at(call, &["arguments"]).as_str().unwrap()), parse(r#"{"city":"Paris"}"#));
        assert_eq!(at(&d, &["status"]).as_str(), Some("completed"));
        assert_eq!(at(&d, &["tools", "0", "name"]).as_str(), Some("get_weather"));

        let (_, body) = ask(addr, &q(",\"stream\":true"));
        let evs = events(&body);
        let kinds: Vec<&str> = evs.iter().map(|e| at(e, &["type"]).as_str().unwrap()).collect();
        assert!(kinds.contains(&"response.function_call_arguments.delta") && kinds.contains(&"response.function_call_arguments.done"), "{body}");
        let args: String = evs
            .iter()
            .filter(|e| at(e, &["type"]).as_str() == Some("response.function_call_arguments.delta"))
            .map(|e| at(e, &["delta"]).as_str().unwrap().to_string())
            .collect();
        assert_eq!(parse(&args), parse(r#"{"city":"Paris"}"#), "{body}");
        let done = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("response.function_call_arguments.done")).unwrap();
        assert_eq!((at(done, &["name"]).as_str(), parse(at(done, &["arguments"]).as_str().unwrap())), (Some("get_weather"), parse(r#"{"city":"Paris"}"#)));
        let item = evs
            .iter()
            .find(|e| at(e, &["type"]).as_str() == Some("response.output_item.added") && at(e, &["item", "type"]).as_str() == Some("function_call"))
            .unwrap();
        assert_eq!((at(item, &["item", "status"]).as_str(), at(item, &["item", "name"]).as_str()), (Some("in_progress"), Some("get_weather")));
        let last = at(evs.last().unwrap(), &["response"]);
        let n = at(last, &["output"]).as_array().unwrap().len();
        assert_eq!(at(last, &["output", &(n - 1).to_string(), "type"]).as_str(), Some("function_call"), "{body}");
    }

    /// Tools in a namespace, as Codex sends its own: each function goes to the model under the namespace's name and its own joined, and a call of one comes back
    /// by its own name beside the namespace's, whole and streamed; an earlier call is told to the model by the joined name again. Two tools of one name are refused.
    #[test]
    fn tools_in_a_namespace() {
        let ns = format!(r#"{{"type":"namespace","name":"geo","description":"Places.","tools":[{WEATHER}]}}"#);
        let o = chat_of(&parse(&format!(
            r#"{{"input":[{{"role":"user","content":"hi"}},{{"type":"function_call","call_id":"c","name":"get_weather","namespace":"geo","arguments":"{{}}"}},
            {{"type":"function_call_output","call_id":"c","output":"sunny"}}],"tools":[{WEATHER},{ns}],"tool_choice":{{"type":"function","name":"get_weather","namespace":"geo"}}}}"#
        )))
        .unwrap();
        assert_eq!(at(&o, &["tools", "0", "function", "name"]).as_str(), Some("get_weather"));
        assert_eq!(at(&o, &["tools", "1", "function", "name"]).as_str(), Some("geo__get_weather"));
        assert_eq!(at(&o, &["messages", "1", "tool_calls", "0", "function", "name"]).as_str(), Some("geo__get_weather"));
        assert_eq!(at(&o, &["tool_choice", "function", "name"]).as_str(), Some("geo__get_weather"));
        assert_eq!(joined("mcp__files__", "read"), "mcp__files__read");
        let e = chat_of(&parse(&format!(r#"{{"input":"x","tools":[{ns},{ns}]}}"#))).unwrap_err();
        assert!(e.contains("two tools are called `geo__get_weather`"), "{e}");
        let e = chat_of(&parse(r#"{"input":"x","tools":[{"type":"namespace","name":"n","tools":[{"type":"custom","name":"c"}]}]}"#)).unwrap_err();
        assert!(e.contains("tool of type `custom` is not supported"), "{e}");

        let addr = serve_script(&CALL.replace("get_weather", "geo__get_weather"));
        let q = |extra: &str| format!(r#"{{"input":"weather in Paris?","tools":[{ns}],"max_output_tokens":200,"temperature":0{extra}}}"#);
        let named = |i: &Value| (at(i, &["name"]).as_str().map(str::to_string), at(i, &["namespace"]).as_str().map(str::to_string));
        let want = (Some("get_weather".to_string()), Some("geo".to_string()));
        let (st, body) = ask(addr, &q(""));
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        let out = at(&d, &["output"]).as_array().unwrap();
        assert_eq!(named(out.last().unwrap()), want, "{body}");
        assert_eq!(at(&d, &["tools", "0", "type"]).as_str(), Some("namespace"));
        assert_eq!(at(&d, &["tools", "0", "tools", "0", "name"]).as_str(), Some("get_weather"));
        let (_, body) = ask(addr, &q(",\"stream\":true"));
        let evs = events(&body);
        for kind in ["response.output_item.added", "response.output_item.done"] {
            let e = evs.iter().find(|e| at(e, &["type"]).as_str() == Some(kind) && at(e, &["item", "type"]).as_str() == Some("function_call")).unwrap();
            assert_eq!(named(at(e, &["item"])), want, "{body}");
        }
    }

    /// A JSON schema in `text.format` reaches the grammar the chat path holds a reply to (the toy model has no end token, which a grammar needs: the refusal is the grammar's own), and the refusals come in OpenAI's error form with its status.
    #[test]
    fn a_schema_and_the_errors() {
        let addr = serve_script("{\"city\":\"Paris\"}");
        let (st, body) = ask(
            addr,
            r#"{"input":"hi","max_output_tokens":100,"temperature":0,"text":{"format":{"type":"json_schema","name":"w","strict":true,"schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}}"#,
        );
        assert!(st == 400 && body.contains("constrained decoding is not available for this model"), "{st} {body}");
        for (body, status, kind) in [
            (r#"{"input":"x","previous_response_id":"resp_1"}"#, 404, "invalid_request_error"),
            (r#"{"input":"x","temperature":"hot"}"#, 400, "invalid_request_error"),
            (r#"not json"#, 400, "invalid_request_error"),
            (r#"[1]"#, 400, "invalid_request_error"),
        ] {
            let (st, b) = ask(addr, body);
            let d = parse(&b);
            assert_eq!((st, at(&d, &["error", "type"]).as_str(), at(&d, &["error", "param"])), (status, Some(kind), &Value::Null), "{body}: {b}");
            assert!(at(&d, &["error", "message"]).as_str().is_some_and(|m| !m.is_empty()) && d.get("error").and_then(|e| e.get("code")).is_some(), "{b}");
        }
        // a prompt past the window is the context length's error, by the code the SDKs' users look for
        let long = "word ".repeat(40_000);
        let (st, b) = ask(addr, &format!(r#"{{"input":"{long}"}}"#));
        assert_eq!((st, at(&parse(&b), &["error", "code"]).as_str()), (400, Some("context_length_exceeded")), "{b}");
    }
}
