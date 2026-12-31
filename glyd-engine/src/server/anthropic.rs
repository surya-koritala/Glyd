//! Anthropic's Messages API: `POST /v1/messages` and `/v1/messages/count_tokens`. A request is turned into the chat request it is the same as (`openai_of`: the system prompt a message of its own, an assistant's `tool_use`
//! blocks its tool calls, a `tool_result` block a tool message, the tools as functions, `stop_sequences` as `stop`, `thinking` the template's `enable_thinking`), made ready and run as any chat request is (`start_chat`:
//! its refusals, its grammar, its tools, its window), and the reply is written as a message, or as the events of a stream: `message_start`, `ping`, the content blocks (`text`, `tool_use`, `thinking`) with their
//! `content_block_start`, `content_block_delta` and `content_block_stop`, `message_delta` and `message_stop`. Errors are Anthropic's: `{"type": "error", "error": {"type", "message"}}`.
//!
//! Prompt caching (`cache_control`, P5e): what a request finds of its prompt in the cache it finds whatever it marks; a request with a marker has what it leaves held
//! before others' for the marker's time (5 minutes, an hour with `ttl: "1h"`: `sched::Submit::pin`); and the usage says how many tokens were found
//! that way (`cache_read_input_tokens`, with `input_tokens` the rest; in a stream, in `message_delta`, since `message_start` is sent before the engine has looked). A thinking block carries no signature (this server cannot make one): it is empty.

use super::*;
use tools::obj;

/// An Anthropic Messages request in the OpenAI form the rest of the server reads: the system prompt a message of its own, an assistant's tool_use blocks its tool calls, a tool_result block a tool message, the tools
/// as functions (the tools Anthropic runs, `web_search` and the like, are not the model's to call here: left out), `tool_choice` as OpenAI names it, `stop_sequences` as `stop`, and `thinking` the template's
/// enable_thinking (off unless it is enabled).
pub fn openai_of(v: &Value) -> std::result::Result<Value, String> {
    openai_of_with(v, crate::vision::PREP.get().is_some())
}

/// `openai_of` for the model served. Where its template has no place for a system message after the first turn (`Chat::later_system`), the text goes to the end of the user's turn before it, or is
/// a user's turn after a tool's result. It stays where it was said: put into the system prompt, it would change the prompt's beginning, and nothing read before would be found in the cache.
pub(super) fn chat_of(chat: Option<&Chat>, v: &Value) -> std::result::Result<Value, String> {
    let o = openai_of(v)?;
    let later = o.get("messages").and_then(Value::as_array).is_some_and(|m| m.iter().skip(1).any(|m| is_from(m, "system")));
    let fields = match o {
        Value::Object(fields) if later && chat.is_some_and(|c| !c.later_system()) => fields,
        o => return Ok(o),
    };
    let fields = fields.into_iter().map(|(k, x)| match x {
        Value::Array(list) if k == "messages" => (k, Value::Array(in_turn(list))),
        x => (k, x),
    });
    Ok(Value::Object(fields.collect()))
}

/// The messages with each system message after the first put into the user's turn before it, or, after anything else, a user's turn of its own (`chat_of`).
fn in_turn(list: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::with_capacity(list.len());
    for m in list {
        let text = match m.get("content").and_then(Value::as_str) {
            Some(t) if !out.is_empty() && is_from(&m, "system") => t.to_string(),
            _ => {
                out.push(m);
                continue;
            }
        };
        let said = out.last_mut().filter(|u| is_from(u, "user")).and_then(|u| match u {
            Value::Object(fields) => fields.iter_mut().find(|(k, _)| k == "content"),
            _ => None,
        });
        match said {
            Some((_, Value::String(said))) => said.extend(["\n\n", text.as_str()]),
            Some((_, Value::Array(parts))) => parts.push(obj(vec![("type", Value::from("text")), ("text", Value::String(format!("\n\n{text}")))])),
            _ => out.push(obj(vec![("role", Value::from("user")), ("content", Value::String(text))])),
        }
    }
    out
}

fn is_from(m: &Value, role: &str) -> bool {
    m.get("role").and_then(Value::as_str) == Some(role)
}

/// The system messages of a request's list, read in their order (`text`). As the Messages API has them: an instruction from there on, which stands after a user's turn (or an assistant's that ends in the
/// result of a tool run by the server) and before an assistant's or at the end; several side by side are judged together. The list is walked once, however many there are.
struct LaterSystem<'a> {
    list: &'a [Value],
    last_user: Option<usize>,
    /// Whether the run of system messages that is being read stands where one may.
    stands: bool,
}

impl<'a> LaterSystem<'a> {
    fn of(list: &'a [Value]) -> LaterSystem<'a> {
        LaterSystem { list, last_user: list.iter().rposition(|m| is_from(m, "user")), stands: false }
    }

    /// The text of the message at `at`, a system's; None where there is none to write. One with nothing in it, which sets `output_config.effort` (not read here, as at the top), may stand anywhere. With
    /// `clear_at: "next_user_message"` the text is there only until a user's message follows. A change of the tools (`tool_addition`, `tool_removal`) is refused by name: left out, the model would be
    /// offered a tool that was withdrawn, or not told of a new one.
    fn text(&mut self, at: usize) -> std::result::Result<Option<String>, String> {
        let before = at.checked_sub(1).map(|i| &self.list[i]);
        if !before.is_some_and(|m| is_from(m, "system")) {
            let ran_here = |m: &Value| {
                let last = m.get("content").and_then(Value::as_array).and_then(|b| b.last());
                is_from(m, "assistant") && last.and_then(|b| b.get("type")).and_then(Value::as_str).is_some_and(|t| t.ends_with("_tool_result"))
            };
            let after = self.list[at..].iter().find(|m| !is_from(m, "system"));
            self.stands = before.is_some_and(|m| is_from(m, "user") || ran_here(m)) && after.map_or(true, |m| is_from(m, "assistant"));
        }
        let m = &self.list[at];
        let texts = match m.get("content") {
            Some(Value::String(t)) => vec![t.clone()],
            Some(Value::Array(blocks)) => {
                let text = |b: &Value| match b.get("type").and_then(Value::as_str) {
                    Some("text") => Ok(b.get("text").and_then(Value::as_str).unwrap_or("").to_string()),
                    kind => Err(format!("messages.{at}: a content block of type {:?} in a system message: this server reads text there", kind.unwrap_or(""))),
                };
                blocks.iter().map(text).collect::<std::result::Result<_, _>>()?
            }
            _ => return Err("messages: a system message whose content is neither text nor a list of blocks".to_string()),
        };
        let text = texts.join("\n");
        if text.is_empty() {
            return Ok(None);
        }
        if !self.stands {
            return Err(format!(
                "messages.{at}: a system message stands after a user's turn, and before an assistant's or at the end; what holds from the start goes in `system`"
            ));
        }
        match m.get("clear_at").map(|c| c.as_str()) {
            None | Some(Some("never")) => Ok(Some(text)),
            Some(Some("next_user_message")) => Ok(self.last_user.map_or(true, |u| u < at).then_some(text)),
            Some(_) => Err(format!("messages.{at}.clear_at: Input should be 'next_user_message' or 'never'")),
        }
    }
}

/// The longest time a request's `cache_control` markers ask for (on a system block, a tool, a block of a message): 300 seconds, or 3,600 with `ttl: "1h"`. None: no marker.
/// The marker's place is not read: the server keeps the whole of what a request leaves, and a later request finds as much of it as it begins with.
fn cache_pin(v: &Value) -> Option<u64> {
    let marked = |x: &Value| {
        x.get("cache_control").filter(|c| c.as_object().is_some()).map(|c| if c.get("ttl").and_then(Value::as_str) == Some("1h") { 3600u64 } else { 300 })
    };
    let blocks = |x: Option<&Value>| x.and_then(Value::as_array).into_iter().flatten().filter_map(marked).max();
    let of_messages = v.get("messages").and_then(Value::as_array).into_iter().flatten().filter_map(|m| blocks(m.get("content"))).max();
    [blocks(v.get("system")), blocks(v.get("tools")), of_messages].into_iter().flatten().max()
}

/// What a request with an image block is refused with where the model reads text alone (400), as the other routes refuse an image part.
const TEXT_ONLY: &str = "a content block of type \"image\": this model reads text only";

/// `openai_of`, its image blocks image_url parts where `images` (the model reads them), else refused (`TEXT_ONLY`).
pub fn openai_of_with(v: &Value, images: bool) -> std::result::Result<Value, String> {
    let text_of = |c: &Value| -> String {
        match c {
            Value::String(t) => t.clone(),
            Value::Array(b) => b
                .iter()
                .filter(|x| x.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|x| x.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    };
    let mut msgs = Vec::new();
    if let Some(sys) = v.get("system").map(text_of).filter(|t| !t.is_empty()) {
        msgs.push(obj(vec![("role", Value::from("system")), ("content", Value::String(sys))]));
    }
    let list = v.get("messages").and_then(Value::as_array).ok_or("messages: Field required")?;
    if list.is_empty() {
        return Err("messages: at least one message is required".to_string());
    }
    let mut later = LaterSystem::of(list);
    for (at, m) in list.iter().enumerate() {
        let role = m.get("role").and_then(Value::as_str).ok_or("messages: a message with no role")?;
        if role == "system" {
            msgs.extend(later.text(at)?.map(|t| obj(vec![("role", Value::from("system")), ("content", Value::String(t))])));
            continue;
        }
        if role != "user" && role != "assistant" {
            return Err(format!("messages: a message with the role `{role}`: Input should be 'user', 'assistant' or 'system'"));
        }
        let blocks = match m.get("content") {
            Some(Value::Array(b)) => b.as_slice(),
            Some(c @ Value::String(_)) => {
                msgs.push(obj(vec![("role", Value::from(role)), ("content", c.clone())]));
                continue;
            }
            _ => return Err(format!("messages: a {role} message whose content is neither text nor a list of blocks")),
        };
        let (mut text, mut calls) = (String::new(), Vec::new());
        // (an image block: an image_url part, the message's content then the list of its text and image parts in order)
        let mut parts: Vec<Value> = Vec::new();
        for b in blocks {
            let get = |k: &str| b.get(k).cloned().unwrap_or(Value::Null);
            match b.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let t = b.get("text").and_then(Value::as_str).unwrap_or("");
                    text.push_str(t);
                    parts.push(obj(vec![("type", Value::from("text")), ("text", Value::from(t))]));
                }
                // (a text model's server refuses an image in words, as the chat, Responses and Ollama routes do: left out, the model answered
                // about a picture it was never given)
                Some("image") if !images => return Err(format!("{TEXT_ONLY}{}", crate::dynamic::media_off_note())),
                Some("image") => {
                    let src = b.get("source");
                    let field = |k: &str| src.and_then(|s| s.get(k)).and_then(Value::as_str).unwrap_or("");
                    let url = match field("type") {
                        "base64" => format!("data:{};base64,{}", field("media_type"), field("data")),
                        "url" => field("url").to_string(),
                        t => return Err(format!("an image block whose source is of type {t:?}: base64 or url")),
                    };
                    parts.push(obj(vec![("type", Value::from("image_url")), ("image_url", obj(vec![("url", Value::String(url))]))]));
                }
                Some("tool_use") => calls.push(obj(vec![
                    ("id", get("id")),
                    ("type", Value::from("function")),
                    ("function", obj(vec![("name", get("name")), ("arguments", b.get("input").cloned().unwrap_or(Value::Object(vec![])))])),
                ])),
                Some("tool_result") => {
                    let mut content = b.get("content").map(text_of).unwrap_or_default();
                    if b.get("is_error").and_then(Value::as_bool) == Some(true) && !content.is_empty() {
                        content = format!("Error: {content}");
                    }
                    msgs.push(obj(vec![("role", Value::from("tool")), ("tool_call_id", get("tool_use_id")), ("content", Value::String(content))]))
                }
                // (`thinking` and `redacted_thinking` blocks of an earlier turn: the model reads its answers, not the thinking behind them; documents and the rest are not read)
                _ => {}
            }
        }
        let has_image = parts.iter().any(|p| p.get("type").and_then(Value::as_str) == Some("image_url"));
        if !text.is_empty() || !calls.is_empty() || has_image {
            let mut o = vec![("role", Value::from(role)), ("content", if has_image { Value::Array(parts) } else { Value::String(text) })];
            if !calls.is_empty() {
                o.push(("tool_calls", Value::Array(calls)));
            }
            msgs.push(obj(o));
        }
    }
    let mut o = vec![("messages", Value::Array(msgs))];
    let tools: Vec<Value> = v
        .get("tools")
        .and_then(Value::as_array)
        .unwrap_or(&[])
        .iter()
        // (a custom tool has a name and a schema; the ones Anthropic runs have a versioned type, `web_search_20250305`: they are not here)
        .filter(|t| t.get("name").is_some() && t.get("type").and_then(Value::as_str).map_or(true, |ty| ty == "custom"))
        .map(|t| {
            let get = |k: &str, or: Value| t.get(k).cloned().unwrap_or(or);
            obj(vec![
                ("type", Value::from("function")),
                (
                    "function",
                    obj(vec![
                        ("name", get("name", Value::Null)),
                        ("description", get("description", Value::from(""))),
                        ("parameters", get("input_schema", Value::Object(vec![]))),
                    ]),
                ),
            ])
        })
        .collect();
    if !tools.is_empty() {
        o.push(("tools", Value::Array(tools)));
        let choice = v.get("tool_choice");
        let named = choice.and_then(|c| c.get("name")).cloned();
        match choice.and_then(|c| c.get("type")).and_then(Value::as_str) {
            Some("any") => o.push(("tool_choice", Value::from("required"))),
            Some("none") => o.push(("tool_choice", Value::from("none"))),
            Some("tool") if named.is_some() => {
                o.push(("tool_choice", obj(vec![("type", Value::from("function")), ("function", obj(vec![("name", named.unwrap_or(Value::Null))]))])))
            }
            _ => {}
        }
        if choice.and_then(|c| c.get("disable_parallel_tool_use")).and_then(Value::as_bool) == Some(true) {
            o.push(("parallel_tool_calls", Value::Bool(false)));
        }
    }
    // (a prompt too long for the context: refused unless the request asks for its oldest turns to be dropped, as the OpenAI API's request does)
    // (and vLLM's `priority`, which the Messages API has not: a server that serves by priority reads it here too)
    for k in [
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stream",
        "cache_salt",
        "truncate_prompt_tokens",
        "truncation_side",
        "fit_max_tokens",
        "return_progress",
        "priority",
    ] {
        if let Some(x) = v.get(k) {
            o.push((k, x.clone()));
        }
    }
    // (prompt caching: what this request leaves in the cache is held, before others', for the longest time a `cache_control` of its asks)
    if let Some(secs) = cache_pin(v) {
        o.push(("cache_pin_seconds", Value::from(secs)));
    }
    if let Some(x) = v.get("stop_sequences") {
        o.push(("stop", x.clone()));
    }
    o.push(("chat_template_kwargs", obj(vec![("enable_thinking", Value::Bool(thinking_on(v)))])));
    // (`thinking.budget_tokens`: the most tokens the thinking may be, as the chat form's `thinking_token_budget`)
    if let Some(b @ Value::Number(_)) =
        v.get("thinking").filter(|t| t.get("type").and_then(Value::as_str) == Some("enabled")).and_then(|t| t.get("budget_tokens"))
    {
        o.push(("thinking_token_budget", b.clone()));
    }
    Ok(obj(o))
}

/// Whether the request asks for the model's thinking (`thinking: {"type": "enabled" | "adaptive"}`).
fn thinking_on(v: &Value) -> bool {
    matches!(v.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str), Some("enabled" | "adaptive"))
}

/// An error as Anthropic's API writes it, by the status: `{"type": "error", "error": {"type", "message"}}`.
pub(super) fn anthropic_body(code: u16, msg: &str) -> String {
    let kind = match code {
        400 | 405 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        _ => "api_error",
    };
    format!("{{\"type\":\"error\",\"error\":{{\"type\":\"{kind}\",\"message\":{}}}}}", jstr(msg))
}

fn fail(s: &mut dyn Conn, cors: &str, code: u16, msg: &str) {
    respond_with(s, code, "application/json", &super::retry_headers(cors, code, msg), anthropic_body(code, msg).as_bytes());
}

/// An event of a streamed Messages reply, as one chunk of the chunked body.
fn event(s: &mut dyn Conn, kind: &str, fields: &str) -> bool {
    let ev = format!("event: {kind}\ndata: {{\"type\":\"{kind}\"{}{fields}}}\n\n", if fields.is_empty() { "" } else { "," });
    s.write_all(format!("{:x}\r\n{ev}\r\n", ev.len()).as_bytes()).and_then(|_| s.flush()).is_ok()
}

/// A tool call's id as Anthropic's are: `toolu_` and the id's digits.
fn tool_id(id: &str) -> String {
    format!("toolu_{}", id.strip_prefix("chatcmpl-tool-").unwrap_or(id))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Open {
    Text,
    Thinking,
    Tool,
}

/// The content blocks of a streamed Messages reply as its deltas come: the thinking (where the request asks for it) in a thinking block, text in a text block, each tool call a tool_use block of its own, its
/// arguments as `input_json_delta`s. A block of another kind ends the open one.
#[derive(Default)]
struct Blocks {
    next: usize,
    open: Option<Open>,
    /// A tool_use block was sent (the reply's stop_reason is then tool_use, a named tool's too, as Anthropic's API has it).
    called: bool,
}

impl Blocks {
    fn close(&mut self, s: &mut dyn Conn) -> bool {
        let Some(open) = self.open.take() else { return true };
        // (a thinking block ends with its signature, which this server has no way to make: empty)
        let signed = open != Open::Thinking
            || event(s, "content_block_delta", &format!("\"index\":{},\"delta\":{{\"type\":\"signature_delta\",\"signature\":\"\"}}", self.next));
        self.next += 1;
        signed && event(s, "content_block_stop", &format!("\"index\":{}", self.next - 1))
    }

    fn begin(&mut self, s: &mut dyn Conn, kind: Open, block: &str) -> bool {
        if self.open == Some(kind) {
            return true;
        }
        let ok = self.close(s) && event(s, "content_block_start", &format!("\"index\":{},\"content_block\":{block}", self.next));
        self.open = Some(kind);
        ok
    }

    fn delta(&mut self, s: &mut dyn Conn, d: &Delta) -> bool {
        let mut ok = true;
        if !d.reasoning.is_empty() {
            ok &= self.begin(s, Open::Thinking, "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}");
            ok &= event(
                s,
                "content_block_delta",
                &format!("\"index\":{},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":{}}}", self.next, jstr(&d.reasoning)),
            );
        }
        if !d.content.is_empty() {
            ok &= self.begin(s, Open::Text, "{\"type\":\"text\",\"text\":\"\"}");
            ok &= event(s, "content_block_delta", &format!("\"index\":{},\"delta\":{{\"type\":\"text_delta\",\"text\":{}}}", self.next, jstr(&d.content)));
        }
        for c in &d.calls {
            match c {
                ToolEv::Start { id, name, .. } => {
                    // (every call is a block of its own, even where one follows another)
                    ok &= self.close(s)
                        && event(
                            s,
                            "content_block_start",
                            &format!(
                                "\"index\":{},\"content_block\":{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{{}}}}",
                                self.next,
                                jstr(&tool_id(id)),
                                jstr(name)
                            ),
                        );
                    self.open = Some(Open::Tool);
                    self.called = true;
                }
                ToolEv::Args { args, .. } if self.open == Some(Open::Tool) => {
                    ok &= event(
                        s,
                        "content_block_delta",
                        &format!("\"index\":{},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":{}}}", self.next, jstr(args)),
                    );
                }
                _ => {}
            }
        }
        ok
    }
}

/// How the reply ended as Anthropic names it: the stop string that did it, a call, the length, or the end of the turn.
fn stop_reason(done: &Done, called: bool) -> &'static str {
    if called {
        "tool_use"
    } else if done.stop.is_some() {
        "stop_sequence"
    } else if done.finish_reason == "length" {
        "max_tokens"
    } else {
        "end_turn"
    }
}

/// A usage object as Anthropic's API has it: `cached` of the prompt's `input` tokens were found in the cache and not run again (`cache_read_input_tokens`); a request
/// with a cache marker left `created` more findable in it (`cache_creation_input_tokens`: the cache keeps every prompt's blocks, at no price; what is reported is what
/// a request with the same start would find); `input_tokens` is the rest.
fn usage(input: usize, output: usize, cached: usize, created: usize) -> String {
    let cached = cached.min(input);
    let created = created.min(input - cached);
    format!(
        "{{\"input_tokens\":{},\"output_tokens\":{output},\"cache_creation_input_tokens\":{created},\"cache_read_input_tokens\":{cached}}}",
        input - cached - created
    )
}

/// `max_tokens` as Anthropic's API wants it: there, and a whole number of at least 1.
fn max_tokens_ok(v: &Value) -> std::result::Result<(), String> {
    match v.get("max_tokens") {
        None | Some(Value::Null) => Err("max_tokens: Field required".to_string()),
        Some(Value::Number(n)) if n.parse::<i64>().is_ok_and(|n| n >= 1) => Ok(()),
        Some(_) => Err("max_tokens: Input should be a valid integer, at least 1".to_string()),
    }
}

/// One Messages request on `s`: the request read as the OpenAI one it is the same as, one choice made as a chat completion's, the reply in Anthropic's form.
pub(super) fn handle(sh: &Shared, tx: &Sender<Job>, s: &mut dyn Conn, req: &Req, count: bool) {
    let cors = req.cors.as_str();
    let body = match super::json_body(req) {
        Ok(b) => b,
        Err((code, m)) => return fail(s, cors, code, &m),
    };
    let Some(v) = super::read_json(req, body).filter(|v| matches!(v, Value::Object(_))) else {
        return fail(s, cors, 400, "Request body must be a valid JSON object");
    };
    if let Some(m) = (!count).then(|| max_tokens_ok(&v).err()).flatten() {
        return fail(s, cors, 400, &m);
    }
    let o = match chat_of(sh.chat.as_ref(), &v) {
        Ok(o) => super::with_model(o, &v),
        Err(m) => return fail(s, cors, 400, &m),
    };
    let (thinking, began) = (thinking_on(&v), std::time::Instant::now());
    if count {
        return match prepare(sh, &o) {
            Ok(p) => respond_with(s, 200, "application/json", cors, format!("{{\"input_tokens\":{}}}", p.pr.ids.len()).as_bytes()),
            Err((code, m)) => fail(s, cors, code, &m),
        };
    }
    // (the message's id names the request for its status and its cancel, as a completion's does: `/v1/glyd/requests/ID`; 128 random bits, found by
    // its own key alone: `Track`)
    let mid = format!("msg_{}", crate::service::random_hex(16));
    let Some(tracked) = super::Tracked::begin(&sh.rt, &mid) else { return fail(s, cors, 400, &format!("a request with the id {mid} is running")) };
    let Started { h, cfg, prompt_tokens, api, truncated, .. } = match start_chat(sh, tx, &o, !thinking) {
        Ok(st) => st,
        Err((code, m)) => {
            tracked.failed(&m);
            return fail(s, cors, code, &m);
        }
    };
    tracked.seq(&h.abort);
    let (abort, found, made) = (h.abort.clone(), h.cached.clone(), h.created.clone());
    // (the message names the adapter it ran with as its model, as chat's reply does: `reply_name`)
    let (name, n_in) = (jstr(&super::reply_name(sh, &v)), prompt_tokens);
    // (what was dropped from the prompt to fit, where the request asked for that: in the message)
    let cut = super::overflow::Truncated::field(truncated);
    let (out_tx, out_rx) = std::sync::mpsc::channel::<Out>();
    std::thread::scope(|sc| {
        let (tok, pace) = (&sh.tok, api.pace());
        sc.spawn(move || drive(0, h, Choice::new(cfg), tok, pace, out_tx, None, &[]));
        if api.stream {
            let mut early = super::afar::at_first(&sh.rt, &out_rx);
            if let Some(Out::Failed(e, status)) = &early {
                eprintln!("glyd: a request failed: {e}");
                tracked.failed(e);
                return fail(s, cors, *status, e);
            }
            let more = super::stream_headers(req, n_in);
            let head = format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\n{cors}{more}Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n");
            let mut ok = s.write_all(head.as_bytes()).is_ok()
                && event(s, "message_start", &format!("\"message\":{{\"id\":\"{mid}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":{name},\"content\":[],\"stop_reason\":null,\"stop_sequence\":null{cut},\"usage\":{}}}", usage(n_in, 1, 0, 0)))
                && event(s, "ping", "");
            let mut blocks = Blocks::default();
            // (a reply to a request for thinking begins with its thinking block, as Anthropic's API has it, empty where the model wrote none: a client reads it
            // first; a model that closes its thinking at once, or writes only what the reader holds back, left a reply with no block at all)
            if thinking {
                ok &= blocks.begin(s, Open::Thinking, "{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}");
            }
            while ok {
                match early.take().map_or_else(|| out_rx.recv_timeout(WAIT_TICK), Ok) {
                    // (waiting for its turn or its prompt: a ping, as Anthropic's API sends them, and a look at the client)
                    Err(RecvTimeoutError::Timeout) => ok = event(s, "ping", "") && !client_gone(s),
                    // (how far the prompt is read, where the request asked: an event of its own, which a client that does not know it passes over as a ping)
                    Ok(Out::Progress(_, p)) => ok = event(s, "prompt_progress", &format!("\"prompt_progress\":{}", super::progress_json(0, &p, began))),
                    Ok(Out::Delta(_, d)) => ok = blocks.delta(s, &d),
                    Ok(Out::Done { last, done, .. }) => {
                        let _ = blocks.delta(s, &last)
                            && blocks.close(s)
                            && event(
                                s,
                                "message_delta",
                                &format!(
                                    // (the usage is the whole message's, as the API's is: what message_start could not know, the prompt tokens found in the cache, is here)
                                    "\"delta\":{{\"stop_reason\":\"{}\",\"stop_sequence\":{}}},\"usage\":{}",
                                    stop_reason(&done, blocks.called),
                                    done.stop.as_deref().map_or("null".to_string(), jstr),
                                    usage(n_in, done.tokens, found.load(Ordering::Relaxed) as usize, made.load(Ordering::Relaxed) as usize)
                                ),
                            )
                            && event(s, "message_stop", "")
                            && s.write_all(b"0\r\n\r\n").is_ok();
                        return;
                    }
                    Ok(Out::Failed(e, _)) => {
                        eprintln!("glyd: a request failed: {e}");
                        tracked.failed(&e);
                        let _ =
                            event(s, "error", &format!("\"error\":{{\"type\":\"api_error\",\"message\":{}}}", jstr(&e))) && s.write_all(b"0\r\n\r\n").is_ok();
                        return;
                    }
                    Err(RecvTimeoutError::Disconnected) => return tracked.failed("the engine stopped"),
                }
            }
            // (the client went away: the engine stops after the pass it is in, or skips the reply where its turn has not come)
            tracked.gone();
            abort.store(true, Ordering::Relaxed);
            return;
        }
        loop {
            match out_rx.recv_timeout(WAIT_TICK) {
                Err(RecvTimeoutError::Timeout) if client_gone(s) => {
                    tracked.gone();
                    abort.store(true, Ordering::Relaxed);
                    return;
                }
                Err(RecvTimeoutError::Timeout) | Ok(Out::Delta(..) | Out::Progress(..)) => {}
                Ok(Out::Done { done, thinking: reasoning, .. }) => {
                    let mut content: Vec<String> = Vec::new();
                    // (the thinking block first wherever thinking was asked for, empty where the model wrote none, as the stream's)
                    if thinking {
                        content.push(format!("{{\"type\":\"thinking\",\"thinking\":{},\"signature\":\"\"}}", jstr(&reasoning.unwrap_or_default())));
                    }
                    content.extend(done.content.iter().filter(|t| !t.is_empty()).map(|t| format!("{{\"type\":\"text\",\"text\":{}}}", jstr(t))));
                    for c in &done.calls {
                        let input = json::parse(&c.arguments).ok().filter(|x| matches!(x, Value::Object(_))).unwrap_or(Value::Object(vec![]));
                        content.push(format!(
                            "{{\"type\":\"tool_use\",\"id\":{},\"name\":{},\"input\":{}}}",
                            jstr(&tool_id(&tools::new_id())),
                            jstr(&c.name),
                            json::to_compact(&input)
                        ));
                    }
                    let body = format!(
                        "{{\"id\":\"{mid}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":{name},\"content\":[{}],\"stop_reason\":\"{}\",\"stop_sequence\":{}{cut},\"usage\":{}}}",
                        content.join(","),
                        stop_reason(&done, !done.calls.is_empty()),
                        done.stop.as_deref().map_or("null".to_string(), jstr),
                        usage(n_in, done.tokens, found.load(Ordering::Relaxed) as usize, made.load(Ordering::Relaxed) as usize)
                    );
                    return respond_with(s, 200, "application/json", cors, body.as_bytes());
                }
                // (the server's doing: 500; the request's own, a prompt the cache does not hold: 400)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::tests::{at, call, gemma_template, serve_fake_with, serve_script, serve_script_with, Fake};
    use std::io::Read;

    #[test]
    fn an_anthropic_request_as_the_openai_one() {
        let v = json::parse(r#"{"system":[{"type":"text","text":"Be brief."}],"max_tokens":50,"stop_sequences":["END"],"tool_choice":{"type":"any"},
            "tools":[{"name":"ls","description":"list","input_schema":{"type":"object"}}],
            "messages":[{"role":"user","content":"list"},{"role":"assistant","content":[{"type":"text","text":"Sure."},{"type":"tool_use","id":"t1","name":"ls","input":{"dir":"."}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":[{"type":"text","text":"a.txt"}]}]}]}"#).unwrap();
        let o = openai_of(&v).unwrap();
        let roles: Vec<&str> = o.get("messages").and_then(Value::as_array).unwrap().iter().filter_map(|m| m.get("role").and_then(Value::as_str)).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool"]);
        let m = o.get("messages").and_then(Value::as_array).unwrap();
        assert_eq!(
            m[2].get("tool_calls").and_then(Value::as_array).unwrap()[0].get("function").and_then(|f| f.get("name")).and_then(Value::as_str),
            Some("ls")
        );
        assert_eq!(m[3].get("content").and_then(Value::as_str), Some("a.txt"));
        assert_eq!(o.get("tool_choice").and_then(Value::as_str), Some("required"));
        assert_eq!(o.get("stop").and_then(Value::as_array).map(|a| a.len()), Some(1));
        assert_eq!(o.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")).and_then(Value::as_bool), Some(false));
        // (the messages the template reads)
        assert!(tools::template_messages(&o).is_ok());
        // an image block: refused in words where the model reads text alone, as the chat route refuses an image part (left out, a text model answered
        // about a picture it was never given: the audit of 2026-12-09); where it reads images, an image_url part beside the text, in order
        let v = json::parse(r#"{"max_tokens":9,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},{"type":"text","text":"What is it?"},{"type":"image","source":{"type":"url","url":"https://x/y.jpg"}}]}]}"#).unwrap();
        assert_eq!(openai_of_with(&v, false).unwrap_err(), TEXT_ONLY);
        // (an image alone, too: before, the message was left with nothing and the request refused as having no messages)
        let alone =
            json::parse(r#"{"max_tokens":9,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"url","url":"https://x/y.jpg"}}]}]}"#)
                .unwrap();
        assert_eq!(openai_of_with(&alone, false).unwrap_err(), TEXT_ONLY);
        let o = openai_of_with(&v, true).unwrap();
        let mut urls = tools::Media { sees: true, ..Default::default() };
        let m = tools::template_messages_with(&o, Some(&mut urls)).unwrap();
        assert_eq!(urls.images, ["data:image/png;base64,AAAA", "https://x/y.jpg"]);
        assert_eq!(m[0].get("content").and_then(Value::as_str), Some(format!("{0}What is it?{0}", tools::IMAGE_PLACE).as_str()));
    }

    fn parse(t: &str) -> Value {
        json::parse(t).unwrap()
    }

    /// The string at `path` where there is one (an event of another kind has no such field).
    fn sv<'a>(v: &'a Value, path: &[&str]) -> Option<&'a str> {
        path.iter().try_fold(v, |v, k| v.get(k)).and_then(Value::as_str)
    }

    /// The JSON of each event of a stream (its `data:` line), and each event's name (its `event:` line) that is the data's `type`.
    fn events(body: &str) -> Vec<Value> {
        let mut out = Vec::new();
        for e in body.split("\n\n").filter(|e| e.starts_with("event: ")) {
            let (head, data) = e.split_once("\ndata: ").unwrap_or_else(|| panic!("{e}"));
            let v = parse(data);
            assert_eq!(&head["event: ".len()..], at(&v, &["type"]).as_str().unwrap(), "{e}");
            out.push(v);
        }
        out
    }

    fn ask(addr: std::net::SocketAddr, body: &str) -> (u16, String) {
        call(addr, "/v1/messages", body)
    }

    /// What the SDKs send that the server reads as chat: the system prompt as blocks, a tool call and its result with an error, the tools Anthropic runs left out, `thinking`, `stop_sequences`.
    #[test]
    fn the_requests_of_the_sdks_and_claude_code() {
        let v = parse(
            r#"{"model":"claude-sonnet-4-5","max_tokens":64,"stream":true,"metadata":{"user_id":"u"},
            "system":[{"type":"text","text":"You are Claude Code.","cache_control":{"type":"ephemeral"}},{"type":"text","text":"Be brief."}],
            "thinking":{"type":"enabled","budget_tokens":1024},
            "tools":[{"name":"Bash","description":"run","input_schema":{"type":"object","properties":{"cmd":{"type":"string"}}},"cache_control":{"type":"ephemeral"}},
                     {"type":"web_search_20250305","name":"web_search","max_uses":3},{"type":"custom","name":"Read","input_schema":{"type":"object"}}],
            "tool_choice":{"type":"auto","disable_parallel_tool_use":true},
            "messages":[{"role":"user","content":[{"type":"text","text":"run ls","cache_control":{"type":"ephemeral"}}]},
              {"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":"x"},{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"cmd":"ls"}}]},
              {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","is_error":true,"content":[{"type":"text","text":"denied"}]},{"type":"text","text":"try again"}]}]}"#,
        );
        let o = openai_of(&v).unwrap();
        assert_eq!(at(&o, &["messages", "0", "content"]).as_str(), Some("You are Claude Code.\nBe brief."));
        let roles: Vec<&str> = at(&o, &["messages"]).as_array().unwrap().iter().filter_map(|m| m.get("role").and_then(Value::as_str)).collect();
        assert_eq!(roles, ["system", "user", "assistant", "tool", "user"]);
        assert_eq!(at(&o, &["messages", "3", "content"]).as_str(), Some("Error: denied"));
        assert_eq!(at(&o, &["messages", "4", "content"]).as_str(), Some("try again"));
        let names: Vec<&str> = at(&o, &["tools"]).as_array().unwrap().iter().filter_map(|t| at(t, &["function", "name"]).as_str()).collect();
        assert_eq!(names, ["Bash", "Read"]);
        assert_eq!((at(&o, &["parallel_tool_calls"]).as_bool(), at(&o, &["chat_template_kwargs", "enable_thinking"]).as_bool()), (Some(false), Some(true)));
        assert!(tools::template_messages(&o).is_ok() && tools::tools_of(&o).unwrap().is_some());
        assert_eq!(
            at(
                &openai_of(&parse(r#"{"max_tokens":9,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"x"}]}"#)).unwrap(),
                &["chat_template_kwargs", "enable_thinking"]
            )
            .as_bool(),
            Some(false)
        );
        for (bad, want) in [
            (r#"{"max_tokens":9}"#, "messages: Field required"),
            (r#"{"max_tokens":9,"messages":[]}"#, "at least one message"),
            (r#"{"max_tokens":9,"messages":[{"role":"tool","content":"x"}]}"#, "Input should be 'user', 'assistant' or 'system'"),
            (r#"{"max_tokens":9,"messages":[{"role":"user","content":5}]}"#, "neither text nor a list of blocks"),
        ] {
            let e = openai_of(&parse(bad)).unwrap_err();
            assert!(e.contains(want), "{bad}: {e}");
        }
        assert_eq!(tool_id("chatcmpl-tool-00ff"), "toolu_00ff");
        assert!(
            anthropic_body(401, "no").contains("\"type\":\"authentication_error\"")
                && anthropic_body(404, "no").contains("not_found_error")
                && anthropic_body(503, "no").contains("overloaded_error")
        );
    }

    /// P5e: a prompt the server has run before is found in its cache, and the usage says so as Anthropic's does: `cache_read_input_tokens` the tokens found, `input_tokens`
    /// the rest, the two together the prompt. Whole and streamed (in a stream, in `message_delta`: `message_start` goes out before the engine has looked). For a request with
    /// a cache scope (`cache_salt`): a request with none is told nothing.
    #[test]
    fn the_usage_counts_the_prompt_tokens_found_in_the_cache() {
        let addr = serve_script("the answer");
        let q = |stream: bool, salt: &str| {
            format!(r#"{{"model":"claude-x","max_tokens":20,"temperature":0,"stream":{stream}{salt},"messages":[{{"role":"user","content":"LONG"}}]}}"#).replace("LONG", "the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills the quick brown fox jumps over the lazy dog and keeps on running through the field until the sun goes down behind the hills")
        };
        let usage = |d: &Value, k: &str| at(d, &["usage", k]).as_u64().unwrap();
        let a = r#","cache_salt":"tenant-a""#;
        let first = parse(&ask(addr, &q(false, a)).1);
        assert_eq!((usage(&first, "cache_read_input_tokens"), usage(&first, "cache_creation_input_tokens")), (0, 0));
        let prompt = usage(&first, "input_tokens");
        // again: the same prompt in the same scope
        let second = parse(&ask(addr, &q(false, a)).1);
        let found = usage(&second, "cache_read_input_tokens");
        assert!(found >= 32 && found < prompt && found % crate::kv::PAGE as u64 == 0, "{found} of {prompt}");
        assert_eq!(usage(&second, "input_tokens") + found, prompt);
        assert_eq!(usage(&second, "output_tokens"), usage(&first, "output_tokens"));
        // with no scope: nothing of the scope's is found, and what its own second request finds is not told
        for _ in 0..2 {
            let d = parse(&ask(addr, &q(false, "")).1);
            assert_eq!((usage(&d, "cache_read_input_tokens"), usage(&d, "input_tokens")), (0, prompt));
        }
        // streamed: message_start has the prompt, message_delta what was found
        let (st, body) = ask(addr, &q(true, a));
        assert_eq!(st, 200, "{body}");
        let evs: Vec<Value> = body.lines().filter_map(|l| l.strip_prefix("data: ")).map(parse).collect();
        let delta = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("message_delta")).expect("message_delta");
        assert_eq!((usage(delta, "cache_read_input_tokens"), usage(delta, "input_tokens")), (found, prompt - found), "{body}");
        assert_eq!(at(&evs[0], &["message", "usage", "input_tokens"]).as_u64(), Some(prompt));
    }

    /// P5e: requests as Claude Code sends them: the system prompt in blocks with `cache_control` markers, the same in every request of every session, and the
    /// conversation after it. A second session's first request finds the system prompt in the cache though its own message is another; the conversation's next turn
    /// finds the turn before as well; and each usage says what was found (`cache_read_input_tokens`, with `input_tokens` the rest).
    #[test]
    fn claude_codes_repeated_system_prompt_is_found_by_the_next_session() {
        let addr = serve_script("done");
        let system = r#"[{"type":"text","text":"You are Claude Code, a command line tool for software engineering.","cache_control":{"type":"ephemeral"}},{"type":"text","text":"Follow the conventions of the repository you are in. Read a file before you change it. Run the tests after a change and say plainly what failed. Never commit unless you are asked to.","cache_control":{"type":"ephemeral","ttl":"1h"}}]"#;
        let q = |messages: &str| {
            format!(r#"{{"model":"claude-x","max_tokens":12,"temperature":0,"cache_salt":"one-user","system":{system},"messages":{messages}}}"#)
        };
        let usage = |d: &Value, k: &str| at(d, &["usage", k]).as_u64().unwrap();
        let user = |text: &str| format!(r#"{{"role":"user","content":[{{"type":"text","text":"{text}","cache_control":{{"type":"ephemeral"}}}}]}}"#);
        // the first session's first request: nothing to find
        let a = parse(&ask(addr, &q(&format!("[{}]", user("list the files in src and tell me which is the largest")))).1);
        assert_eq!(usage(&a, "cache_read_input_tokens"), 0);
        // a second session, another question: the system prompt is found, and no more than it (the two part at the question)
        let first = user(
            "why does the build fail on the second step when the cache is cold and pass when it is warm and what in the build script decides which of the two it is and where is that written down",
        );
        let b = parse(&ask(addr, &q(&format!("[{first}]"))).1);
        let (found, rest) = (usage(&b, "cache_read_input_tokens"), usage(&b, "input_tokens"));
        assert!(found >= 48 && found % crate::kv::PAGE as u64 == 0 && rest >= 8, "{found} found, {rest} run");
        // its next turn: the turn before is found too
        let reply = at(&b, &["content"]).as_array().and_then(|c| c.iter().find_map(|x| at(x, &["text"]).as_str().map(str::to_string))).expect("a text block");
        let next = format!(r#"[{first},{{"role":"assistant","content":"{reply}"}},{}]"#, user("and on the third"));
        let c = parse(&ask(addr, &q(&next)).1);
        assert!(usage(&c, "cache_read_input_tokens") > found, "{} found at the next turn, {found} at the first", usage(&c, "cache_read_input_tokens"));
        assert_eq!(usage(&c, "cache_creation_input_tokens"), 0);
    }

    /// A request as Claude Code 2.1.358 sends it at its first turn, and at its second (recorded; the words are ours): what it says of its surroundings is a system message behind the user's words,
    /// a block of text at first and a string after.
    fn coder(turn: usize, extra: &str) -> String {
        let surroundings = "# Environment\\nThe folder is /w and the shell is bash. Read a file before you change it, and say what you changed.";
        let (then, next) = match turn {
            1 => (format!(r#"[{{"type":"text","text":"{surroundings}","cache_control":{{"type":"ephemeral"}}}}]"#), ""),
            _ => (
                format!(r#""{surroundings}""#),
                r#",{"role":"assistant","content":[{"type":"text","text":"donea514"}]},{"role":"user","content":[{"type":"text","text":"Say it once more.","cache_control":{"type":"ephemeral"}}]}"#,
            ),
        };
        format!(
            r#"{{"model":"claude-x","max_tokens":4,"temperature":0,"metadata":{{"user_id":"u"}},"output_config":{{"effort":"high"}},"context_management":{{"edits":[{{"type":"clear_thinking_20251015","keep":"all"}}]}},
            "system":[{{"type":"text","text":"x-anthropic-billing-header: cc_version=2.1.358.71e; cc_entrypoint=sdk-cli;"}},{{"type":"text","text":"You are an agent for software work.","cache_control":{{"type":"ephemeral"}}}}],
            "messages":[{{"role":"user","content":[{{"type":"text","text":"Answer in one line. "}},{{"type":"text","text":"What is the word in notes.txt?"}}]}},{{"role":"system","content":{then},"output_config":{{"effort":"medium"}}}}{next}]{extra}}}"#
        )
    }

    fn roles(o: &Value) -> Vec<&str> {
        at(o, &["messages"]).as_array().unwrap().iter().filter_map(|m| m.get("role").and_then(Value::as_str)).collect()
    }

    /// A system message in the conversation is taken where the Messages API has one, reads the same as a block and as a string, and is refused with its place or its block named elsewhere;
    /// one that ends with its turn (`clear_at`) is gone once the user has said more.
    #[test]
    fn a_system_message_in_a_conversation_is_an_instruction_from_there_on() {
        let of = |body: &str| openai_of(&parse(body)).unwrap();
        let (one, two) = (of(&coder(1, "")), of(&coder(2, "")));
        assert_eq!((roles(&one), roles(&two)), (vec!["system", "user", "system"], vec!["system", "user", "system", "assistant", "user"]));
        assert_eq!(at(&two, &["messages"]).as_array().unwrap()[..3], *at(&one, &["messages"]).as_array().unwrap());
        assert!(at(&one, &["messages", "2", "content"]).as_str().unwrap().starts_with("# Environment\nThe folder is /w"));
        // (what each message says, the system's marked)
        let says = |messages: &str| -> std::result::Result<String, String> {
            let o = openai_of(&parse(&format!(r#"{{"max_tokens":9,"messages":[{messages}]}}"#)))?;
            let all = at(&o, &["messages"]).as_array().unwrap().iter();
            Ok(all
                .map(|m| {
                    format!(
                        "{}{}",
                        if m.get("role").and_then(Value::as_str) == Some("system") { "!" } else { "" },
                        m.get("content").and_then(Value::as_str).unwrap_or("")
                    )
                })
                .collect::<Vec<_>>()
                .join(" "))
        };
        const ASK: &str = r#"{"role":"user","content":"a"}"#;
        const SAID: &str = r#"{"role":"assistant","content":"b"}"#;
        let sys = |more: &str| format!(r#"{{"role":"system","content":"s"{more}}}"#);
        let (s, once) = (sys(""), sys(r#","clear_at":"next_user_message""#));
        const EFFORT: &str = r#"{"role":"system","content":[],"output_config":{"effort":"low"}}"#;
        const RESULT: &str = r#"{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":"r"}]}"#;
        const SEARCHED: &str =
            r#"{"role":"assistant","content":[{"type":"text","text":"f"},{"type":"web_search_tool_result","tool_use_id":"w","content":[]}]}"#;
        for (messages, want) in [
            (format!("{ASK},{s}"), "a !s"),
            (format!("{ASK},{s},{s},{SAID},{ASK}"), "a !s !s b a"),
            (format!("{ASK},{SAID},{RESULT},{s}"), "a b r !s"),
            (format!("{ASK},{SEARCHED},{s}"), "a f !s"),
            (format!(r#"{ASK},{{"role":"system","content":[{{"type":"text","text":"s"}},{{"type":"text","text":"t"}}]}}"#), "a !s\nt"),
            // (one with nothing in it writes nothing, wherever it is)
            (format!("{EFFORT},{ASK},{SAID},{EFFORT},{ASK}"), "a b a"),
            (format!("{ASK},{},{SAID},{ASK}", sys(r#","clear_at":"never""#)), "a !s b a"),
            (format!("{ASK},{once},{once}"), "a !s !s"),
            (format!("{ASK},{once},{SAID},{RESULT},{once}"), "a b r !s"),
        ] {
            assert_eq!(says(&messages).as_deref(), Ok(want), "{messages}");
        }
        for (messages, want) in [
            (format!("{s},{ASK}"), "messages.0: a system message stands after a user's turn"),
            (format!("{ASK},{s},{ASK}"), "messages.1: a system message stands after"),
            (format!("{ASK},{SAID},{s}"), "messages.2: a system message stands after"),
            (format!("{ASK},{SAID},{EFFORT},{s}"), "messages.3: a system message stands after"),
            (format!("{ASK},{once},{ASK}"), "messages.1: a system message stands after"),
            (format!("{ASK},{}", sys(r#","clear_at":"soon""#)), "messages.1.clear_at: Input should be"),
            (format!("{ASK},{}", sys(r#","clear_at":5"#)), "messages.1.clear_at: Input should be"),
            (
                format!(r#"{ASK},{{"role":"system","content":[{{"type":"tool_removal","tool":{{"type":"tool_reference","name":"x"}}}}]}}"#),
                "\"tool_removal\" in a system message",
            ),
            (format!(r#"{ASK},{{"role":"system"}}"#), "neither text nor a list of blocks"),
        ] {
            let e = says(&messages).unwrap_err();
            assert!(e.contains(want), "{messages}: {e}");
        }
    }

    /// With each chat template the repository holds, a system message in the conversation is in the prompt, behind the user's words and before the answer: by the template where it has a place
    /// for one, else in the user's turn. A next turn's prompt begins with the last one's in both, so it is found in the cache.
    #[test]
    fn a_system_message_in_a_conversation_reaches_every_template() {
        let chat =
            |name: &str| Chat::from_template(&std::fs::read_to_string(format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()).unwrap();
        let text = |c: &Chat, o: &Value, reply: bool| c.render_json(at(o, &["messages"]), &crate::chat::Options::new(reply));
        let (mut own, mut folded) = (Vec::new(), Vec::new());
        for file in std::fs::read_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures")).unwrap() {
            let name = file.unwrap().file_name().into_string().unwrap();
            if !(name.starts_with("chat_") && name.ends_with(".jinja")) {
                continue;
            }
            let c = chat(&name);
            let two = parse(&coder(2, ""));
            // (a template that does not write even the same conversation without the message says nothing of it)
            let bare = openai_of(&parse(&coder(2, "").replace(r#""role":"system","content":"#, r#""role":"system","content":[],"was":"#))).unwrap();
            assert_eq!(roles(&bare), ["system", "user", "assistant", "user"]);
            if !text(&c, &bare, true).is_ok_and(|t| t.contains("notes.txt") && t.contains("donea514")) {
                continue;
            }
            let o = chat_of(Some(&c), &two).unwrap();
            let t = text(&c, &o, true).unwrap_or_else(|e| panic!("{name}: {e}"));
            let at: Vec<Option<usize>> = ["agent for software", "notes.txt", "The folder is /w", "donea514", "once more"].iter().map(|w| t.find(w)).collect();
            assert!(at.iter().all(Option::is_some) && at.is_sorted(), "{name}: {at:?} in {t}");
            assert_eq!(t.matches("The folder is /w").count(), 1, "{name}");
            match c.later_system() {
                true => own.push(name),
                false => folded.push(name),
            }
        }
        assert!(own.len() + folded.len() >= 20 && !own.is_empty() && !folded.is_empty(), "written in place by {own:?}, in the user's turn by {folded:?}");
        for (c, places) in [(Chat::from_template(&crate::server::tests::qwen3_template()).unwrap(), true), (chat("chat_qwen35_tools.jinja"), false)] {
            assert_eq!(c.later_system(), places);
            let of = |turn| chat_of(Some(&c), &parse(&coder(turn, ""))).unwrap();
            let (one, two) = (text(&c, &of(1), false).unwrap(), text(&c, &of(2), false).unwrap());
            assert!(two.starts_with(&one), "{one}\n--\n{two}");
        }
        // (after a tool's result it is a turn of its own, and an image stays where it was)
        let image = r#"{"type":"image_url","image_url":{"url":"u"}}"#;
        let list = parse(&format!(
            r#"[{{"role":"system","content":"p"}},{{"role":"user","content":[{image}]}},{{"role":"system","content":"s"}},{{"role":"assistant","content":"b"}},{{"role":"tool","content":"r"}},{{"role":"system","content":"t"}},{{"role":"system","content":"u"}}]"#
        ));
        let want = format!(
            r#"[{{"role":"system","content":"p"}},{{"role":"user","content":[{image},{{"type":"text","text":"\n\ns"}}]}},{{"role":"assistant","content":"b"}},{{"role":"tool","content":"r"}},{{"role":"user","content":"t\n\nu"}}]"#
        );
        assert_eq!(Value::Array(in_turn(list.as_array().unwrap().to_vec())), parse(&want));
    }

    /// The server itself takes Claude Code's first request as it is sent, with a template that has a place for its system message and with one that has none; the second turn finds the first in the
    /// cache, and `count_tokens` counts what is read.
    #[test]
    fn claude_codes_first_request_is_taken_and_its_next_turn_found() {
        let refuses = include_str!("../../tests/fixtures/chat_qwen35_tools.jinja");
        for template in [crate::server::tests::qwen3_template(), refuses.to_string()] {
            let addr = serve_script_with("donea514", &template);
            let usage = |body: &str| {
                let (st, b) = ask(addr, body);
                assert_eq!(st, 200, "{b}");
                let d = parse(&b);
                let of = |k: &str| at(&d, &["usage", k]).as_u64().unwrap();
                let (counted, count) = call(addr, "/v1/messages/count_tokens", body);
                let (found, new) = (of("cache_read_input_tokens"), of("input_tokens"));
                assert_eq!((counted, at(&parse(&count), &["input_tokens"]).as_u64()), (200, Some(found + new)));
                (found, found + new)
            };
            let salt = r#","cache_salt":"one""#;
            let (none, first) = usage(&coder(1, salt));
            let bare = usage(&coder(1, r#","cache_salt":"two""#).replace(r#""role":"system","content":"#, r#""role":"system","content":[],"was":"#)).1;
            assert!(none == 0 && first > bare + 10, "{first} tokens, {bare} without the message");
            let (found, _) = usage(&coder(2, salt));
            assert!(found + 2 * crate::kv::PAGE as u64 > first, "the next turn found {found} of {first}");
        }
    }

    /// Claude Code writes a line before its system prompt that is another in each session, and in some releases in each request (`tools::without_client_line`). A second session finds the
    /// agent's instructions in the cache all the same, and a next turn the turn before, on this route in each form of the line and on chat completions from a gateway; the prompt has as
    /// many tokens as with no line at all, and `count_tokens` says as many. The control: a line that is not of the known form is part of the prompt, and there next to nothing is found.
    #[test]
    fn a_clients_own_line_does_not_lose_what_was_read() {
        const SYSTEM: &str = "You are a command line tool for software engineering. Follow the conventions of the repository you are in. Read a file before you change it, and say what you changed. Ask before you delete anything, and keep an answer to what was asked.";
        const ASKED: &str = "list the files in src and tell me which of them is the largest and which one was changed last";
        // (a session's line, and a request's: what changes is a word the server's small tokenizer knows, a piece of its reply, and then one it does not)
        const REPLY: &str = "donea514";
        const NEW: [&str; 2] = ["a514", "b7c2"];
        let session = |n: usize| format!("x-anthropic-billing-header: cc_version=2.1.358.{}; cc_entrypoint=sdk-cli;", NEW[n - 1]);
        let line = |turn: usize| format!("x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch={};", NEW[turn - 1]);
        let turns = |turns: usize| {
            let mut m = format!(r#"{{"role":"user","content":"{ASKED}"}}"#);
            for _ in 1..turns {
                m.push_str(&format!(r#",{{"role":"assistant","content":"{REPLY}"}},{{"role":"user","content":"and the smallest"}}"#));
            }
            m
        };
        let sessions = |n: usize| format!(r#"{{"role":"user","content":"{}"}}"#, [ASKED, "why does the second test fail when the first is left out"][n - 1]);
        // (the forms: the request's system prompt at a turn)
        type System = fn(&str) -> String;
        let joined: System = |line| format!(r#""{line}{SYSTEM}""#);
        let next_line: System = |line| match line {
            "" => format!(r#""{SYSTEM}""#),
            _ => format!(r#""{line}\n{SYSTEM}""#),
        };
        let block: System = |line| match line {
            "" => format!(r#"[{{"type":"text","text":"{SYSTEM}"}}]"#),
            _ => format!(r#"[{{"type":"text","text":"{line}"}},{{"type":"text","text":"{SYSTEM}","cache_control":{{"type":"ephemeral"}}}}]"#),
        };
        let addr = serve_script(REPLY);
        let usage = |route: &str, body: &str| {
            let (st, b) = call(addr, route, body);
            assert_eq!(st, 200, "{b}");
            let d = parse(&b);
            let of = |keys: &[&str]| keys.iter().try_fold(&d, |d, k| d.get(k)).and_then(Value::as_u64).unwrap_or(0);
            match route {
                "/v1/messages" => {
                    let found = of(&["usage", "cache_read_input_tokens"]);
                    (found, found + of(&["usage", "input_tokens"]))
                }
                "/v1/messages/count_tokens" => (0, of(&["input_tokens"])),
                _ => (of(&["usage", "prompt_tokens_details", "cached_tokens"]), of(&["usage", "prompt_tokens"])),
            }
        };
        let mut scope = 0;
        // two requests, each with its own line and messages: (what the second found, the first's prompt, the second's prompt)
        let mut two = |route: &str, form: System, line: &dyn Fn(usize) -> String, says: &dyn Fn(usize) -> String| {
            scope += 1;
            let ask = |n: usize| {
                let (system, said) = (form(&line(n)), says(n));
                match route {
                    "/v1/chat/completions" => {
                        format!(
                            r#"{{"model":"m","max_tokens":4,"temperature":0,"cache_salt":"{scope}","messages":[{{"role":"system","content":{system}}},{said}]}}"#
                        )
                    }
                    _ => format!(r#"{{"model":"m","max_tokens":4,"temperature":0,"cache_salt":"{scope}","system":{system},"messages":[{said}]}}"#),
                }
            };
            let ((nothing, first), (found, second)) = (usage(route, &ask(1)), usage(route, &ask(2)));
            assert_eq!(nothing, 0);
            if route == "/v1/messages" {
                assert_eq!((usage("/v1/messages/count_tokens", &ask(1)).1, usage("/v1/messages/count_tokens", &ask(2)).1), (first, second));
            }
            (found, first, second)
        };
        for route in ["/v1/messages", "/v1/chat/completions"] {
            for (name, form) in [("the prompt right behind it", joined), ("on the next line", next_line), ("a block of its own", block)] {
                for (says, line) in [(&turns as &dyn Fn(usize) -> String, &line as &dyn Fn(usize) -> String), (&sessions, &session)] {
                    let none = two(route, form, &|_| String::new(), says);
                    let some = two(route, form, line, says);
                    assert_eq!(some, none, "{route}, {name}: another prompt than with no line");
                    let kept = two(route, form, &|n| format!("{} user=me;", line(n)), says);
                    assert!(2 * kept.0 < some.0 && kept.1 > some.1, "{route}, {name}, a line that is not the client's: {kept:?}, and {some:?} without it");
                }
                // (of a turn, all but its last pages, which the template ends in another way than it goes on)
                let turn = two(route, form, &line, &turns);
                assert!(turn.0 + 2 * crate::kv::PAGE as u64 > turn.1, "{route}, {name}: the next turn found {} of the {} tokens read before", turn.0, turn.1);
            }
        }
    }

    /// `cache_control` asks for what the request leaves to be held: 5 minutes, an hour with `ttl: "1h"`, the longest of a request's markers, wherever they are (a system
    /// block, a tool, a block of a message); a request with none asks for nothing, and a property of a tool's schema that happens to bear the name is no marker.
    #[test]
    fn cache_control_is_a_time_to_hold_what_the_request_leaves() {
        let pin = |body: &str| openai_of(&parse(body)).unwrap().get("cache_pin_seconds").and_then(Value::as_u64);
        let msg = r#""max_tokens":5,"messages":[{"role":"user","content":"hi"}]"#;
        assert_eq!(pin(&format!("{{{msg}}}")), None);
        assert_eq!(pin(&format!(r#"{{{msg},"system":[{{"type":"text","text":"s","cache_control":{{"type":"ephemeral"}}}}]}}"#)), Some(300));
        assert_eq!(
            pin(&format!(r#"{{{msg},"tools":[{{"name":"t","input_schema":{{"type":"object"}},"cache_control":{{"type":"ephemeral","ttl":"1h"}}}}]}}"#)),
            Some(3600)
        );
        assert_eq!(
            pin(
                r#"{"max_tokens":5,"system":[{"type":"text","text":"s","cache_control":{"type":"ephemeral","ttl":"1h"}}],"messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral","ttl":"5m"}}]}]}"#
            ),
            Some(3600)
        );
        assert_eq!(
            pin(&format!(r#"{{{msg},"tools":[{{"name":"t","input_schema":{{"type":"object","properties":{{"cache_control":{{"type":"string"}}}}}}}}]}}"#)),
            None
        );
    }

    /// A message as the SDK parses it: the thinking block only where the request asked for it, the answer's text, the usage, a stop reason by how it ended, and `stop_sequence` the string that did it.
    #[test]
    fn a_message_whole() {
        let addr = serve_script("<think>\nsecret thought\n</think>\n\nthe answer");
        let q = |extra: &str| format!(r#"{{"model":"claude-x","max_tokens":200,"temperature":0,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
        let (st, body) = ask(addr, &q(""));
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        assert_eq!(
            (at(&d, &["type"]).as_str(), at(&d, &["role"]).as_str(), at(&d, &["model"]).as_str(), at(&d, &["stop_reason"]).as_str()),
            (Some("message"), Some("assistant"), Some("fake"), Some("end_turn")),
            "{body}"
        );
        assert!(at(&d, &["id"]).as_str().is_some_and(|i| i.starts_with("msg_")));
        assert_eq!(at(&d, &["content"]).as_array().unwrap().len(), 1, "{body}");
        assert_eq!((at(&d, &["content", "0", "type"]).as_str(), at(&d, &["content", "0", "text"]).as_str().map(str::trim)), (Some("text"), Some("the answer")));
        assert!(!body.contains("secret"), "{body}");
        assert_eq!(at(&d, &["stop_sequence"]), &Value::Null);
        assert!(at(&d, &["usage", "input_tokens"]).as_u64().unwrap() > 0 && at(&d, &["usage", "output_tokens"]).as_u64().unwrap() > 0);
        assert_eq!((at(&d, &["usage", "cache_read_input_tokens"]).as_u64(), at(&d, &["usage", "cache_creation_input_tokens"]).as_u64()), (Some(0), Some(0)));
        // thinking asked for: its block first, with the signature field the SDK's type has
        let (_, body) = ask(addr, &q(r#","thinking":{"type":"enabled","budget_tokens":1024}"#));
        let d = parse(&body);
        assert_eq!(
            (
                at(&d, &["content", "0", "type"]).as_str(),
                at(&d, &["content", "0", "thinking"]).as_str().map(str::trim),
                at(&d, &["content", "0", "signature"]).as_str()
            ),
            (Some("thinking"), Some("secret thought"), Some("")),
            "{body}"
        );
        assert_eq!(at(&d, &["content", "1", "type"]).as_str(), Some("text"));
        // a stop sequence ends the reply and is named
        let (_, body) = ask(addr, &q(r#","stop_sequences":["swer"]"#));
        let d = parse(&body);
        assert_eq!(
            (at(&d, &["stop_reason"]).as_str(), at(&d, &["stop_sequence"]).as_str(), at(&d, &["content", "0", "text"]).as_str().map(str::trim)),
            (Some("stop_sequence"), Some("swer"), Some("the an")),
            "{body}"
        );
        // cut at max_tokens
        let (_, body) = ask(addr, &q("").replace("\"max_tokens\":200", "\"max_tokens\":3"));
        assert_eq!(at(&parse(&body), &["stop_reason"]).as_str(), Some("max_tokens"), "{body}");
    }

    /// A thought that a family with a reader of its own (Gemma 4) writes after its answer has begun is a thinking block between two of text, and no text where no
    /// thinking was asked for; a channel with nothing in it leaves no block and no mark.
    #[test]
    fn a_thought_within_the_answer_is_a_block_of_its_own() {
        let ask_of = |reply: &str, extra: &str| {
            let addr = crate::server::tests::serve_script_marked(reply, crate::server::tests::gemma_template(), "<turn|>");
            let q = r#"{"max_tokens":200,"temperature":0,"stream":true,"messages":[{"role":"user","content":"hi"}]"#;
            let (st, body) = ask(addr, &format!("{q}{extra}}}"));
            assert!(st == 200 && !body.contains("think>") && !body.contains("channel"), "{body}");
            let mut blocks: Vec<(String, String)> = Vec::new();
            for e in events(&body) {
                match at(&e, &["type"]).as_str() {
                    Some("content_block_start") => blocks.push((sv(&e, &["content_block", "type"]).unwrap().to_string(), String::new())),
                    Some("content_block_delta") => {
                        let said = sv(&e, &["delta", "text"]).or_else(|| sv(&e, &["delta", "thinking"])).unwrap_or_default();
                        blocks.last_mut().unwrap().1.push_str(said);
                    }
                    _ => {}
                }
            }
            blocks
        };
        let block = |kind: &str, text: &str| (kind.to_string(), text.to_string());
        let think = r#","thinking":{"type":"enabled","budget_tokens":1024}"#;
        let reply = "Let me look.\n<|channel>thought\nIs it a string?<channel|>It is mended.<turn|>";
        // (a reply to a request for thinking begins with a thinking block, empty where the model wrote none first)
        let first = block("thinking", "");
        let said = [first.clone(), block("text", "Let me look.\n"), block("thinking", "Is it a string?"), block("text", "It is mended.")];
        assert_eq!(ask_of(reply, think), said);
        assert_eq!(ask_of(reply, ""), [block("text", "Let me look.\nIt is mended.")]);
        let empty = "Let me look.\n<|channel>thought\n<channel|>It is mended.<turn|>";
        assert_eq!(ask_of(empty, think), [first, block("text", "Let me look.\nIt is mended.")]);
    }

    /// The stream as the SDK reads it: `message_start`, a `ping`, each block started, its deltas, stopped, then `message_delta` with the stop reason and the usage, and `message_stop`; every event's name is its type.
    #[test]
    fn a_message_streamed() {
        let addr = serve_script("<think>\nsecret thought\n</think>\n\nthe answer");
        let q = |extra: &str| format!(r#"{{"max_tokens":200,"temperature":0,"stream":true,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
        let (st, body) = ask(addr, &q(""));
        assert_eq!(st, 200, "{body}");
        let evs = events(&body);
        let kinds: Vec<&str> = evs.iter().map(|e| at(e, &["type"]).as_str().unwrap()).collect();
        let mut seen = kinds.clone();
        seen.dedup();
        assert_eq!(
            seen,
            ["message_start", "ping", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"],
            "{body}"
        );
        assert_eq!(at(&evs[0], &["message", "usage", "input_tokens"]).as_u64().map(|n| n > 0), Some(true));
        assert_eq!((at(&evs[0], &["message", "role"]).as_str(), at(&evs[0], &["message", "stop_reason"])), (Some("assistant"), &Value::Null));
        let text: String = evs
            .iter()
            .filter(|e| at(e, &["type"]).as_str() == Some("content_block_delta"))
            .map(|e| {
                assert_eq!((at(e, &["index"]).as_u64(), sv(e, &["delta", "type"])), (Some(0), Some("text_delta")));
                at(e, &["delta", "text"]).as_str().unwrap().to_string()
            })
            .collect();
        assert_eq!(text.trim(), "the answer");
        let md = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("message_delta")).unwrap();
        assert_eq!((at(md, &["delta", "stop_reason"]).as_str(), at(md, &["delta", "stop_sequence"])), (Some("end_turn"), &Value::Null));
        assert!(at(md, &["usage", "output_tokens"]).as_u64().unwrap() > 0);
        // with thinking: a thinking block (its deltas, then its signature), then the text block
        let (_, body) = ask(addr, &q(r#","thinking":{"type":"enabled","budget_tokens":1024}"#));
        let evs = events(&body);
        let starts: Vec<(u64, &str)> = evs
            .iter()
            .filter(|e| at(e, &["type"]).as_str() == Some("content_block_start"))
            .map(|e| (at(e, &["index"]).as_u64().unwrap(), sv(e, &["content_block", "type"]).unwrap()))
            .collect();
        assert_eq!(starts, [(0, "thinking"), (1, "text")], "{body}");
        let think: String = evs
            .iter()
            .filter(|e| sv(e, &["delta", "type"]) == Some("thinking_delta"))
            .map(|e| at(e, &["delta", "thinking"]).as_str().unwrap().to_string())
            .collect();
        assert_eq!(think.trim(), "secret thought");
        let sig = evs.iter().position(|e| sv(e, &["delta", "type"]) == Some("signature_delta")).expect("a signature");
        assert_eq!(at(&evs[sig + 1], &["type"]).as_str(), Some("content_block_stop"), "{body}");
        // a stop sequence
        let (_, body) = ask(addr, &q(r#","stop_sequences":["swer"]"#));
        let evs = events(&body);
        let md = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("message_delta")).unwrap();
        assert_eq!((at(md, &["delta", "stop_reason"]).as_str(), at(md, &["delta", "stop_sequence"]).as_str()), (Some("stop_sequence"), Some("swer")), "{body}");
    }

    const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    const TOOL: &str = r#"{"name":"get_weather","description":"Get the weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}"#;

    /// A tool call: a `tool_use` block with its id (`toolu_`), the function's name and its input as an object; streamed as a block whose input comes as `input_json_delta`s that make the same object; the stop reason `tool_use`; the
    /// result sent back as a `tool_result` block is read.
    #[test]
    fn tool_use() {
        let addr = serve_script(CALL);
        let q = |extra: &str| {
            format!(r#"{{"max_tokens":200,"temperature":0,"tools":[{TOOL}],"messages":[{{"role":"user","content":"weather in Paris?"}}]{extra}}}"#)
        };
        let (st, body) = ask(addr, &q(""));
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        let tu = d
            .get("content")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .find(|b| at(b, &["type"]).as_str() == Some("tool_use"))
            .unwrap_or_else(|| panic!("{body}"));
        assert_eq!(at(tu, &["name"]).as_str(), Some("get_weather"));
        assert!(at(tu, &["id"]).as_str().is_some_and(|i| i.starts_with("toolu_")));
        assert_eq!(at(tu, &["input"]), &parse(r#"{"city":"Paris"}"#));
        assert_eq!(at(&d, &["stop_reason"]).as_str(), Some("tool_use"));

        let (_, body) = ask(addr, &q(r#","stream":true"#));
        let evs = events(&body);
        let start = evs.iter().find(|e| sv(e, &["content_block", "type"]) == Some("tool_use")).unwrap_or_else(|| panic!("{body}"));
        assert!(at(start, &["content_block", "id"]).as_str().is_some_and(|i| i.starts_with("toolu_")));
        assert_eq!((at(start, &["content_block", "name"]).as_str(), at(start, &["content_block", "input"])), (Some("get_weather"), &parse("{}")));
        let json: String = evs
            .iter()
            .filter(|e| sv(e, &["delta", "type"]) == Some("input_json_delta"))
            .map(|e| at(e, &["delta", "partial_json"]).as_str().unwrap().to_string())
            .collect();
        assert_eq!(parse(&json), parse(r#"{"city":"Paris"}"#), "{body}");
        let md = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("message_delta")).unwrap();
        assert_eq!(at(md, &["delta", "stop_reason"]).as_str(), Some("tool_use"));

        // the result goes back
        let back = r#","messages":[{"role":"user","content":"weather in Paris?"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"18 C"}]}]"#;
        let body = q("").replace(r#","messages":[{"role":"user","content":"weather in Paris?"}]"#, back);
        let (st, b) = ask(addr, &body);
        assert_eq!(st, 200, "{b}");
        // no tool is called where the choice is none
        let (st, b) = ask(addr, &q(r#","tool_choice":{"type":"none"}"#));
        assert_eq!(st, 200, "{b}");
        assert!(!b.contains("\"tool_use\""), "{b}");
    }

    /// A family whose markup is its own (Gemma 4's): a tool call is a `tool_use` block and the thought channel a `thinking` block, whole and streamed.
    #[test]
    fn gemma_4_through_the_messages_api() {
        let q = |extra: &str| format!(r#"{{"max_tokens":200,"tools":[{TOOL}],"messages":[{{"role":"user","content":"weather in Paris?"}}]{extra}}}"#);
        let addr = serve_script_with("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", gemma_template());
        let (st, body) = ask(addr, &q(""));
        assert_eq!(st, 200, "{body}");
        let d = parse(&body);
        let tu = d
            .get("content")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .find(|b| at(b, &["type"]).as_str() == Some("tool_use"))
            .unwrap_or_else(|| panic!("{body}"));
        assert_eq!((at(tu, &["name"]).as_str(), at(tu, &["input"])), (Some("get_weather"), &parse(r#"{"city":"Paris"}"#)));
        assert_eq!(at(&d, &["stop_reason"]).as_str(), Some("tool_use"));
        let (_, body) = ask(addr, &q(r#","stream":true"#));
        let evs = events(&body);
        let json: String = evs
            .iter()
            .filter(|e| sv(e, &["delta", "type"]) == Some("input_json_delta"))
            .map(|e| at(e, &["delta", "partial_json"]).as_str().unwrap().to_string())
            .collect();
        assert_eq!(parse(&json), parse(r#"{"city":"Paris"}"#), "{body}");
        let md = evs.iter().find(|e| at(e, &["type"]).as_str() == Some("message_delta")).unwrap();
        assert_eq!(at(md, &["delta", "stop_reason"]).as_str(), Some("tool_use"));
        // a tool_choice that names the function: the call opened by the prompt
        let named = serve_script_with("city:<|\"|>Paris<|\"|>}<tool_call|>", gemma_template());
        let (_, body) = ask(named, &q(r#","tool_choice":{"type":"tool","name":"get_weather"}"#));
        let tu = parse(&body)
            .get("content")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .find(|b| at(b, &["type"]).as_str() == Some("tool_use"))
            .cloned()
            .unwrap_or_else(|| panic!("{body}"));
        assert_eq!(at(&tu, &["input"]), &parse(r#"{"city":"Paris"}"#));
        // the thinking
        let addr = serve_script_with("<|channel>thought\nLet me look.\n<channel|>The answer.", gemma_template());
        let think = r#","thinking":{"type":"enabled","budget_tokens":1024}"#;
        let plain = |extra: &str| format!(r#"{{"max_tokens":200,"messages":[{{"role":"user","content":"hi"}}]{extra}}}"#);
        let (_, body) = ask(addr, &plain(think));
        let d = parse(&body);
        assert_eq!(
            (
                at(&d, &["content", "0", "type"]).as_str(),
                at(&d, &["content", "0", "thinking"]).as_str().map(str::trim),
                at(&d, &["content", "1", "text"]).as_str().map(str::trim)
            ),
            (Some("thinking"), Some("Let me look."), Some("The answer.")),
            "{body}"
        );
        let (_, body) = ask(addr, &plain(""));
        assert!(!body.contains("Let me look") && !body.contains("channel"), "{body}");
        let (_, body) = ask(addr, &plain(&format!("{think},\"stream\":true")));
        let evs = events(&body);
        let t: String = evs
            .iter()
            .filter(|e| sv(e, &["delta", "type"]) == Some("thinking_delta"))
            .map(|e| at(e, &["delta", "thinking"]).as_str().unwrap().to_string())
            .collect();
        assert_eq!(t.trim(), "Let me look.", "{body}");
    }

    /// The counts, the refusals in Anthropic's error form, and the key: `x-api-key` as the SDKs send it, or a bearer token.
    #[test]
    fn counts_errors_and_the_key() {
        let addr = serve_fake_with(Fake::new(64, 32), None, 2, false, Some("k"), &[]);
        let send = |path: &str, headers: &str, body: &str| {
            let mut c = std::net::TcpStream::connect(addr).unwrap();
            c.write_all(format!("POST {path} HTTP/1.1\r\nHost: x\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).unwrap();
            let (head, body) = out.split_once("\r\n\r\n").unwrap();
            (head.split_whitespace().nth(1).unwrap().parse::<u16>().unwrap(), parse(body))
        };
        let ok = r#"{"max_tokens":4,"messages":[{"role":"user","content":"hello there"}]}"#;
        let shape = |b: &Value, kind: &str| {
            assert_eq!((at(b, &["type"]).as_str(), at(b, &["error", "type"]).as_str()), (Some("error"), Some(kind)), "{b:?}");
            assert!(at(b, &["error", "message"]).as_str().is_some_and(|m| !m.is_empty()));
        };
        let (st, b) = send("/v1/messages", "", ok);
        assert_eq!(st, 401);
        shape(&b, "authentication_error");
        let (st, b) = send("/v1/messages", "x-api-key: wrong\r\n", ok);
        assert_eq!(st, 401);
        shape(&b, "authentication_error");
        for h in ["x-api-key: k\r\n", "Authorization: Bearer k\r\n", "X-Api-Key: k\r\nanthropic-version: 2023-06-01\r\n"] {
            let (st, b) = send("/v1/messages?beta=true", h, ok);
            assert_eq!(st, 200, "{h}: {b:?}");
            assert_eq!(at(&b, &["type"]).as_str(), Some("message"));
        }
        let key = "x-api-key: k\r\n";
        let (st, b) = send("/v1/messages/count_tokens", key, r#"{"messages":[{"role":"user","content":"hello there"}]}"#);
        assert_eq!(st, 200, "{b:?}");
        assert!(at(&b, &["input_tokens"]).as_u64().is_some_and(|n| n > 0));
        for (body, want) in [
            (r#"{"messages":[{"role":"user","content":"hi"}]}"#, "max_tokens: Field required"),
            (r#"{"max_tokens":0,"messages":[{"role":"user","content":"hi"}]}"#, "max_tokens: Input should be a valid integer"),
            (r#"{"max_tokens":5}"#, "messages: Field required"),
            (r#"{"max_tokens":5,"messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#, "temperature"),
            ("nope", "valid JSON"),
        ] {
            let (st, b) = send("/v1/messages", key, body);
            assert_eq!(st, 400, "{body}: {b:?}");
            shape(&b, "invalid_request_error");
            assert!(at(&b, &["error", "message"]).as_str().unwrap().contains(want), "{body}: {b:?}");
        }
        let (st, b) = send("/v1/messages", key, &format!(r#"{{"max_tokens":5,"messages":[{{"role":"user","content":"{}"}}]}}"#, "word ".repeat(40_000)));
        assert_eq!(st, 400);
        shape(&b, "invalid_request_error");
        // the method a path does not take
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        c.write_all(b"GET /v1/messages HTTP/1.1\r\nHost: x\r\nx-api-key: k\r\n\r\n").unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        assert!(out.starts_with("HTTP/1.1 405") && out.contains("\"type\":\"error\""), "{out}");
    }
}
