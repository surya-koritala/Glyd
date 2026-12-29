//! A model's calls of the operator's own tools, run by the server inside the request that made them (the config file's `[mcp]`, src/mcp.rs): the tools are
//! offered to the model beside the client's (`Run::of`); where a reply calls one, the call is run, its result goes back to the model as a tool's message, and the
//! model goes on (`Run::work`), until a reply calls none of them or a bound of the operator's is reached. Each round is a chat request made ready and run as any is
//! (`start_with`), so the client's own tools, the sampling and the prompt cache are what they are for a request that a client sends round by round itself.
//!
//! A call of a tool of the client's own goes back to the client, as with no tool server; where a reply calls both kinds, the server's are not run: the reply ends
//! there for the client to answer its own. With no tool server, or one with no tool allowed, there is no `Run` and nothing here is reached.

use super::*;
use crate::mcp::{Fault, Offered};
use std::time::Instant;
use tools::obj;

/// What a request asks of the tools it is offered: the servers it names, each with the tools of it that it takes (None: all that are allowed), and the most calls
/// it wants run. With no server named, every one is offered.
#[derive(Default)]
pub(super) struct Pick {
    servers: Vec<(String, Option<Vec<String>>)>,
    most: Option<usize>,
}

impl Pick {
    fn takes(&self, o: &Offered) -> bool {
        let named = |l: &Option<Vec<String>>| l.as_ref().is_none_or(|l| l.contains(&o.tool.name));
        self.servers.is_empty() || self.servers.iter().any(|(s, l)| *s == o.server.cfg.name && named(l))
    }
}

/// A call of a server's tool: what it is asked and what it gave.
pub(super) struct Ran {
    /// The id the model's message and the tool's name it by.
    pub id: String,
    pub server: String,
    pub tool: String,
    pub args: String,
    /// `in_progress`, `completed`, `failed`, or `not_run` where a bound was reached first.
    pub status: &'static str,
    pub output: Option<String>,
}

impl Ran {
    /// The call as a chat reply says it.
    fn json(&self) -> String {
        let output = self.output.as_ref().map_or(String::new(), |t| format!(",\"output\":{}", jstr(t)));
        format!(
            "{{\"id\":{},\"server\":{},\"name\":{},\"arguments\":{},\"status\":\"{}\"{output}}}",
            jstr(&self.id),
            jstr(&self.server),
            jstr(&self.tool),
            jstr(&self.args),
            self.status
        )
    }
}

/// Whom a call's progress is told, and who says whether it is still wanted (each false: it is not).
pub(super) trait Ui {
    fn begins(&mut self, c: &Ran) -> bool;
    fn ends(&mut self, c: &Ran) -> bool;
    fn waits(&mut self) -> bool;
}

/// Why a round is not followed by another.
pub(super) enum Stop {
    /// A bound was reached: `Run::status` says which.
    Bound,
    /// The client has gone, or the request was asked to end.
    Left,
    Failed(String, u16),
}

/// A call of this round's reply: the name the model was told, and its arguments as the model wrote them.
struct Asked {
    id: String,
    told: String,
    args: String,
}

/// Where a streamed call's pieces go: to the server's calls of the round (its place), or to the client under this index.
#[derive(Clone, Copy)]
enum Whose {
    Ours(usize),
    Client(usize),
}

pub(super) struct Run {
    set: Arc<crate::mcp::Set>,
    offered: Vec<Offered>,
    /// The request, as the rounds so far have made it.
    o: Value,
    /// The rounds' text is one text to the client (a chat's), not an item each (a response's).
    joined: bool,
    began: Instant,
    most: usize,
    /// The tokens the request lets the reply have in all, where it says.
    tokens: Option<usize>,
    used: usize,
    calls: usize,
    bytes: usize,
    /// This round: the server's calls, where each streamed call goes, the client's calls so far, and what the reply says.
    asked: Vec<Asked>,
    whose: Vec<(usize, Whose)>,
    clients: usize,
    said: String,
    thought: String,
    /// The rounds before it, joined.
    said_before: String,
    thought_before: String,
    pub made: Vec<Ran>,
    /// `completed`, or the bound that ended the calls: `max_tool_calls`, `max_tool_seconds`, `max_tool_bytes`, `max_tokens`, `max_context`.
    pub status: &'static str,
}

const BETWEEN: &str = "\n\n";

fn after(before: &str, now: &str) -> String {
    let gap = if before.is_empty() || now.is_empty() { "" } else { BETWEEN };
    format!("{before}{gap}{now}")
}

fn set_field(o: &mut Value, key: &str, x: Option<Value>) {
    let Value::Object(f) = o else { return };
    match (f.iter().position(|(k, _)| k == key), x) {
        (Some(i), Some(x)) => f[i].1 = x,
        (Some(i), None) => drop(f.remove(i)),
        (None, Some(x)) => f.push((key.to_string(), x)),
        (None, None) => {}
    }
}

/// `t`, a tool server's text, with the marks of the model's own tokenizer in it broken by a space: what a tool says is read as text, and no part of it as the end
/// of its message or the beginning of another's, a call or a picture's place.
fn as_text(tok: &Tok, t: &str) -> String {
    let mut t = t.to_string();
    for (_, mark, special) in tok.added_tokens() {
        let shaped = special || mark.contains(['|', '\u{ff5c}', '_']) || mark.contains("think") || mark.contains("tool");
        let first = mark.chars().next().map_or(0, char::len_utf8);
        if shaped && mark.trim() == mark && mark.chars().count() > 2 && t.contains(&mark) {
            t = t.replace(&mark, &format!("{} {}", &mark[..first], &mark[first..]));
        }
    }
    t
}

impl Run {
    /// The tools of the operator's servers put beside the request's own in `o`, a chat request, and what runs them; None, and `o` as it was, where there are none
    /// to offer or the request cannot call any: it says `tool_choice: "none"`, asks for more than one reply or goes on with one, holds the reply to a form, or
    /// the model's calls cannot be read. A tool of the client's under the name of one of the server's is the client's.
    pub fn of(sh: &Shared, o: &mut Value, pick: &Pick, joined: bool) -> Option<Run> {
        let set = sh.rt.tools.get()?.clone();
        let number = |k: &str| int_field(o, k).ok().flatten();
        let none = o.get("tool_choice").and_then(Value::as_str) == Some("none");
        if none || number("n").is_some_and(|n| n != 1) || o.get(RESUME).is_some_and(|r| *r != Value::Null) || !matches!(constraint_spec(o), Ok(None)) {
            return None;
        }
        sh.chat.as_ref().and_then(call_reader)?;
        if sh.refused.iter().any(|(k, _)| *k == "tools") {
            return None;
        }
        let mut all: Vec<Value> = match o.get("tools") {
            None | Some(Value::Null) => Vec::new(),
            // (an empty list, or what is no list, is refused as it is with no tool server)
            Some(Value::Array(l)) if !l.is_empty() => l.clone(),
            Some(_) => return None,
        };
        let theirs: Vec<String> =
            all.iter().filter_map(|t| t.get("function").and_then(|f| f.get("name")).and_then(Value::as_str).map(str::to_string)).collect();
        let offered: Vec<Offered> = set.offered().into_iter().filter(|x| pick.takes(x) && !theirs.contains(&x.tool.told)).collect();
        if offered.is_empty() {
            return None;
        }
        for x in &offered {
            let f = vec![
                ("name", Value::from(x.tool.told.as_str())),
                ("description", Value::String(as_text(&sh.tok, &x.tool.description))),
                ("parameters", x.tool.schema.clone()),
            ];
            all.push(obj(vec![("type", Value::from("function")), ("function", obj(f))]));
        }
        let tokens = number("max_completion_tokens").or_else(|| number("max_tokens")).filter(|&n| n > 0).map(|n| n as usize);
        set_field(o, "tools", Some(Value::Array(all)));
        Some(Run {
            most: pick.most.map_or(set.max_calls, |n| n.min(set.max_calls)),
            set,
            offered,
            o: o.clone(),
            joined,
            began: Instant::now(),
            tokens,
            used: 0,
            calls: 0,
            bytes: 0,
            asked: Vec::new(),
            whose: Vec::new(),
            clients: 0,
            said: String::new(),
            thought: String::new(),
            said_before: String::new(),
            thought_before: String::new(),
            made: Vec::new(),
            status: "completed",
        })
    }

    fn ours(&self, told: &str) -> bool {
        self.offered.iter().any(|x| x.tool.told == told)
    }

    /// A delta as the client is sent it: the calls of the server's tools kept back, the client's own numbered as if there were no others, and a round's first
    /// text put after the rounds' before it.
    pub fn delta(&mut self, mut d: Delta) -> Delta {
        d.made += self.used;
        for ev in std::mem::take(&mut d.calls) {
            match ev {
                ToolEv::Start { index, id, name } if self.ours(&name) => {
                    self.whose.push((index, Whose::Ours(self.asked.len())));
                    self.asked.push(Asked { id, told: name, args: String::new() });
                }
                ToolEv::Start { index, id, name } => {
                    self.whose.push((index, Whose::Client(self.clients)));
                    d.calls.push(ToolEv::Start { index: self.clients, id, name });
                    self.clients += 1;
                }
                ToolEv::Args { index, args } => match self.whose.iter().rev().find(|(i, _)| *i == index).map(|x| x.1) {
                    Some(Whose::Ours(k)) => self.asked[k].args.push_str(&args),
                    Some(Whose::Client(index)) => d.calls.push(ToolEv::Args { index, args }),
                    None => {}
                },
                ToolEv::Content(_) => d.calls.push(ev),
            }
        }
        for (new, now, before) in [(&mut d.content, &mut self.said, &self.said_before), (&mut d.reasoning, &mut self.thought, &self.thought_before)] {
            if self.joined && !new.is_empty() && now.is_empty() && !before.is_empty() {
                now.push_str(new);
                new.insert_str(0, BETWEEN);
            } else {
                now.push_str(new);
            }
        }
        d
    }

    /// A round's reply ended (`thinking`: its thinking where it is not streamed): whether it has calls for this server to run (`work`). The server's calls are
    /// taken out of `done`. `stopped`: the request was asked to end, so nothing more is run for it.
    pub fn round(&mut self, done: &mut Done, thinking: &mut Option<String>, stopped: bool) -> bool {
        self.used += done.tokens;
        if let Some(t) = thinking {
            (self.said, self.thought) = (done.content.clone().unwrap_or_default(), t.clone());
            let (ours, theirs): (Vec<_>, Vec<_>) = std::mem::take(&mut done.calls).into_iter().partition(|c| self.ours(&c.name));
            self.asked = ours.into_iter().map(|c| Asked { id: tools::new_id(), told: c.name, args: c.arguments }).collect();
            (self.clients, done.calls) = (theirs.len(), theirs);
        }
        if self.asked.is_empty() {
            return false;
        }
        if stopped || self.clients > 0 {
            for a in std::mem::take(&mut self.asked) {
                let c = self.call_of(&a, "not_run").0;
                self.made.push(c);
            }
            if self.clients == 0 {
                done.finish_reason = "cancelled";
            }
            return false;
        }
        true
    }

    /// The rounds' text and thinking put together in a chat's reply that is not streamed.
    pub fn finish(&self, done: &mut Done, thinking: &mut Option<String>) {
        if let (true, Some(t)) = (self.joined, thinking) {
            *t = after(&self.thought_before, &self.thought);
            let said = after(&self.said_before, &self.said);
            // (a reply with no text has none still, null or empty, as it came)
            if !said.is_empty() {
                done.content = Some(said);
            }
        }
    }

    /// What this round's reply said and thought.
    pub fn said(&self) -> (&str, &str) {
        (&self.said, &self.thought)
    }

    /// `,"server_tools":{...}` for a chat's reply: how the calls ended and how many were run, and where `whole` each of them; nothing where there was none.
    pub fn field(&self, whole: bool) -> String {
        if self.made.is_empty() {
            return String::new();
        }
        let calls = if whole { format!(",\"calls\":[{}]", self.made.iter().map(Ran::json).collect::<Vec<_>>().join(",")) } else { String::new() };
        format!(",\"server_tools\":{{\"status\":\"{}\",\"run\":{}{calls}}}", self.status, self.calls)
    }

    fn call_of(&self, a: &Asked, status: &'static str) -> (Ran, Option<Offered>) {
        let x = self.offered.iter().find(|x| x.tool.told == a.told).cloned();
        let (server, tool) = x.as_ref().map_or((String::new(), a.told.clone()), |x| (x.server.cfg.name.clone(), x.tool.name.clone()));
        (Ran { id: a.id.clone(), server, tool, args: a.args.clone(), status, output: None }, x)
    }

    /// One call run, its time held to `until`: what the model is told of it, and whether it failed. Err: it is not wanted any more, or the request's time for its
    /// tools is over.
    fn one(&self, x: &Offered, a: &Asked, who: &str, until: Instant, ui: &mut dyn Ui) -> std::result::Result<(String, bool), Option<Stop>> {
        let t0 = Instant::now();
        let raw = if a.args.trim().is_empty() { "{}" } else { a.args.trim() };
        let mut why = String::new();
        let (text, failed) = match json::parse(raw).ok().filter(|v| matches!(v, Value::Object(_))) {
            None => ("error: the arguments are not a JSON object".to_string(), true),
            Some(args) => match x.server.call(&x.tool.name, &args, until, &mut || ui.waits()) {
                Ok(r) => (r.text, r.failed),
                Err(Fault::Stopped) => return Err(Some(Stop::Left)),
                Err(Fault::Late) if Instant::now() >= until => return Err(None),
                Err(Fault::Late) => (format!("error: the tool did not answer within {} seconds", x.server.cfg.timeout.as_secs()), true),
                Err(Fault::Said(e)) => (format!("error: {e}"), true),
                // (what is wrong with the server is the operator's to read)
                Err(f @ (Fault::Down(_) | Fault::Session)) => {
                    why = if let Fault::Down(e) = f { format!(" ({})", crate::mcp::shown(&e)) } else { String::new() };
                    ("error: the tool's server is not running".to_string(), true)
                }
            },
        };
        let how = if failed { "failed" } else { "ok" };
        eprintln!(
            "glyd: {who}: tool {} of {}: {how} in {} ms, {} bytes{why}",
            crate::mcp::shown(&x.tool.name),
            x.server.cfg.name,
            t0.elapsed().as_millis(),
            text.len()
        );
        Ok((text, failed))
    }

    /// The round's calls run in their order, and the next round started with what they gave; or why there is none (`Stop`).
    pub fn work(&mut self, sh: &Shared, tx: &Sender<Job>, who: &str, ui: &mut dyn Ui) -> std::result::Result<Started, Stop> {
        let asked = std::mem::take(&mut self.asked);
        let until = self.began + self.set.max_time;
        let left = self.tokens.map(|n| n.saturating_sub(self.used));
        // (a reply with no token left to it is not gone on with: a call would be run for nobody to read)
        let mut bound = (left == Some(0)).then_some("max_tokens");
        let mut messages = Vec::new();
        for a in &asked {
            if bound.is_none() && self.calls >= self.most {
                bound = Some("max_tool_calls");
            }
            if bound.is_none() && Instant::now() >= until {
                bound = Some("max_tool_seconds");
            }
            let (mut c, x) = self.call_of(a, if bound.is_some() { "not_run" } else { "in_progress" });
            if let (None, Some(x)) = (bound, &x) {
                if !ui.begins(&c) {
                    return Err(Stop::Left);
                }
                self.calls += 1;
                let (text, failed) = match self.one(x, a, who, until, ui) {
                    Ok(r) => r,
                    Err(Some(stop)) => return Err(stop),
                    Err(None) => {
                        bound = Some("max_tool_seconds");
                        ("error: the time for this request's tools is over".to_string(), true)
                    }
                };
                c.status = if failed { "failed" } else { "completed" };
                self.bytes = self.bytes.saturating_add(text.len());
                if self.bytes > self.set.max_bytes {
                    // (a result past the bound is not kept, whole or in part)
                    bound = Some("max_tool_bytes");
                    c.status = "failed";
                } else {
                    messages.push(obj(vec![
                        ("role", Value::from("tool")),
                        ("tool_call_id", Value::from(a.id.as_str())),
                        ("name", Value::from(a.told.as_str())),
                        ("content", Value::String(as_text(&sh.tok, &text))),
                    ]));
                    c.output = Some(text);
                }
            }
            let told = ui.ends(&c);
            self.made.push(c);
            if !told {
                return Err(Stop::Left);
            }
        }
        if let Some(b) = bound {
            self.status = b;
            return Err(Stop::Bound);
        }
        self.next(&asked, messages, left);
        match start_with(sh, tx, &self.o, true, false, self.joined) {
            Ok(st) => {
                (self.said_before, self.thought_before) = (after(&self.said_before, &self.said), after(&self.thought_before, &self.thought));
                (self.said, self.thought, self.whose, self.clients) = Default::default();
                Ok(st)
            }
            Err((400, m)) if m.contains("maximum context length") => {
                self.status = "max_context";
                Err(Stop::Bound)
            }
            Err((code, m)) => Err(Stop::Failed(m, code)),
        }
    }

    /// The request of the next round: the reply and its calls' results after its messages, a choice of tool made once, and the tokens that are left.
    fn next(&mut self, asked: &[Asked], results: Vec<Value>, left: Option<usize>) {
        let calls = asked.iter().map(|a| {
            let f = obj(vec![("name", Value::from(a.told.as_str())), ("arguments", Value::from(a.args.as_str()))]);
            obj(vec![("id", Value::from(a.id.as_str())), ("type", Value::from("function")), ("function", f)])
        });
        let mut m = vec![("role", Value::from("assistant")), ("content", Value::from(self.said.as_str())), ("tool_calls", Value::Array(calls.collect()))];
        if !self.thought.is_empty() {
            m.push(("reasoning_content", Value::from(self.thought.as_str())));
        }
        if let Value::Object(f) = &mut self.o {
            if let Some(Value::Array(l)) = f.iter_mut().find(|(k, _)| k == "messages").map(|x| &mut x.1) {
                l.push(obj(m));
                l.extend(results);
            }
        }
        for k in ["tool_choice", "continue_final_message", "add_generation_prompt"] {
            set_field(&mut self.o, k, None);
        }
        for k in ["max_completion_tokens", "max_tokens"] {
            if let (Some(n), true) = (left, self.o.get(k).is_some_and(|x| *x != Value::Null)) {
                set_field(&mut self.o, k, Some(Value::from(n as u64)));
            }
        }
    }
}

/// What a round's sequence is counted and stopped by.
pub(super) struct Meta {
    pub abort: Arc<AtomicBool>,
    pub cached: Arc<AtomicU32>,
    pub thought: Option<Arc<AtomicU32>>,
    pub prompt: usize,
}

/// A round's reply read on a thread of `sc`: what it says comes on the channel, as the first round's did.
pub(super) fn go<'s, 'e>(
    sc: &'s std::thread::Scope<'s, 'e>,
    sh: &'e Shared,
    st: Started,
    pace: Pace,
) -> std::result::Result<(Receiver<Out>, Meta), (String, u16)> {
    let Started { h, cfg, prompt_tokens, .. } = st;
    let m = Meta { abort: h.abort.clone(), cached: h.cached.clone(), thought: h.thought.clone(), prompt: prompt_tokens };
    let (tx, rx) = std::sync::mpsc::channel::<Out>();
    let made = std::thread::Builder::new().name("glyd-reply".into()).spawn_scoped(sc, move || drive(0, h, Choice::new(cfg), &sh.tok, pace, tx, None, &[]));
    match made {
        Ok(_) => Ok((rx, m)),
        Err(e) => {
            m.abort.store(true, Ordering::Relaxed);
            Err((format!("the server cannot start another thread for this request ({e}): try again"), 503))
        }
    }
}

/// A chat completions request's client: each call's beginning and end a chunk of its stream (`server_tool_call`, its choice's delta empty), and a comment after
/// each `keep_alive` of silence while a call runs. A reply that is not streamed says them all at its end (`Run::field`).
pub(super) struct ChatUi<'a> {
    pub s: &'a mut dyn Conn,
    pub started: &'a mut bool,
    pub head: &'a str,
    pub api: &'a Api,
    pub cors: &'a str,
    pub keep_alive: Option<Duration>,
    pub quiet: Instant,
    /// The reply's tokens so far.
    pub made: usize,
    pub asked: &'a dyn Fn() -> bool,
}

impl ChatUi<'_> {
    fn chunk(&mut self, c: &Ran) -> bool {
        if !self.api.stream {
            return true;
        }
        self.quiet = Instant::now();
        let head = format!("{},\"server_tool_call\":{}", self.head, c.json());
        if !std::mem::replace(self.started, true) && !start_stream(self.s, self.head, true, self.api, self.cors) {
            return false;
        }
        let choice = "{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":null}";
        sse(self.s, &format!("{head},\"choices\":[{choice}]{}}}", self.api.chunk_usage(0, self.made))).is_ok()
    }
}

impl Ui for ChatUi<'_> {
    fn begins(&mut self, c: &Ran) -> bool {
        self.chunk(c)
    }

    fn ends(&mut self, c: &Ran) -> bool {
        self.chunk(c)
    }

    fn waits(&mut self) -> bool {
        if self.api.stream && *self.started && self.keep_alive.is_some_and(|k| self.quiet.elapsed() >= k) {
            self.quiet = Instant::now();
            if !sse_comment(self.s) {
                return false;
            }
        }
        !client_gone(self.s) && !(self.asked)()
    }
}

// ---- the Responses API's own ----------------------------------------------------------------------------------------------------------------------------

/// A Responses request as it is read where the operator has tool servers: its `mcp` tools, each one server by its `server_label` and, in `allowed_tools`, the
/// tools of it to offer, taken out of its `tools`; its `mcp_call` items, an earlier response's, turned into the messages they were. None where there is no tool
/// server: the request is then read as it always was. Err: the status and why, where it names a server that is not configured or brings an address, a header or a
/// key of its own.
pub(super) fn of_response(sh: &Shared, v: &Value) -> std::result::Result<Option<(Value, Pick)>, Refused> {
    let Some(set) = sh.rt.tools.get() else { return Ok(None) };
    let bad = |m: String| (400u16, m);
    let mut pick = Pick { servers: Vec::new(), most: int_field(v, "max_tool_calls").map_err(bad)?.map(|n| n.max(0) as usize) };
    let mut v = v.clone();
    if let Some(Value::Array(list)) = v.get("tools") {
        let (mcp, rest): (Vec<Value>, Vec<Value>) = list.iter().cloned().partition(|t| t.get("type").and_then(Value::as_str) == Some("mcp"));
        for t in &mcp {
            let label = t.get("server_label").and_then(Value::as_str).unwrap_or("");
            let given = |k: &str| t.get(k).filter(|x| **x != Value::Null);
            for k in ["server_url", "connector_id", "authorization", "headers"] {
                if given(k).is_some() {
                    return Err(bad(format!(
                        "an mcp tool's `{k}` is not taken: `server_label` names one of the tool servers this server's operator has configured"
                    )));
                }
            }
            if given("require_approval").is_some_and(|a| a.as_str() != Some("never")) {
                return Err(bad(
                    "an mcp tool's `require_approval` other than \"never\" is not supported: the operator says which tools may be called".to_string()
                ));
            }
            if !set.servers.iter().any(|s| s.cfg.name == label) {
                return Err(bad(format!("no tool server is called {label:?} here")));
            }
            let names = given("allowed_tools").map(|a| a.get("tool_names").unwrap_or(a));
            let names = names.map(|l| {
                let l = l.as_array().map(|l| l.iter().map(|x| x.as_str().map(str::to_string)).collect::<Option<Vec<_>>>());
                l.flatten().ok_or_else(|| bad("an mcp tool's `allowed_tools` is a list of names".to_string()))
            });
            pick.servers.push((label.to_string(), names.transpose()?));
        }
        for (label, _) in &pick.servers {
            if !set.offered().iter().any(|x| x.server.cfg.name == *label && pick.takes(x)) {
                return Err((503, format!("the tool server {label:?} has none of these tools to offer now")));
            }
        }
        if !mcp.is_empty() {
            set_field(&mut v, "tools", Some(Value::Array(rest)));
        }
    }
    if let Some(Value::Array(items)) = v.get("input") {
        let items = plain(items.clone());
        set_field(&mut v, "input", Some(Value::Array(items)));
    }
    Ok(Some((v, pick)))
}

/// Input items with each `mcp_call`, a call this server ran for an earlier response, as the function's call and output that the model saw.
pub(super) fn plain(items: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(items.len());
    for i in items {
        if i.get("type").and_then(Value::as_str) != Some("mcp_call") {
            out.push(i);
            continue;
        }
        let s = |k: &str| i.get(k).and_then(Value::as_str);
        let id = Value::from(s("id").unwrap_or(""));
        let name = crate::mcp::told(s("server_label").unwrap_or(""), s("name").unwrap_or(""));
        out.push(obj(vec![
            ("type", Value::from("function_call")),
            ("call_id", id.clone()),
            ("name", Value::from(name.as_str())),
            ("arguments", Value::from(s("arguments").unwrap_or("{}"))),
        ]));
        let output = s("output").or_else(|| s("error")).unwrap_or("error: the call was not run");
        out.push(obj(vec![("type", Value::from("function_call_output")), ("call_id", id), ("output", Value::from(output))]));
    }
    out
}

/// A call as an output item of a response.
pub(super) fn item(id: &str, c: &Ran) -> String {
    let text = c.output.as_deref().map_or("null".to_string(), jstr);
    let (output, error) = match c.status {
        "failed" => ("null".to_string(), if c.output.is_some() { text } else { jstr("the result is past the operator's bound") }),
        "not_run" => ("null".to_string(), jstr("the call was not run")),
        _ => (text, "null".to_string()),
    };
    let status = if c.status == "not_run" { "incomplete" } else { c.status };
    format!(
        "{{\"id\":\"{id}\",\"type\":\"mcp_call\",\"status\":\"{status}\",\"server_label\":{},\"name\":{},\"arguments\":{},\"output\":{output},\"error\":{error},\"approval_request_id\":null}}",
        jstr(&c.server),
        jstr(&c.tool),
        jstr(&c.args)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mcp::tests::{program, ready};
    use crate::server::tests::{at, call, events, serve_rounds};

    const ADD: &str = "<tool_call>\n{\"name\": \"small__add\", \"arguments\": {\"a\": 2, \"b\": 3}}\n</tool_call>";
    const AGAIN: &str = "<tool_call>\n{\"name\": \"small__add\", \"arguments\": {\"a\": 5, \"b\": 7}}\n</tool_call>";
    const OWN: &str =
        r#""tools":[{"type":"function","function":{"name":"get_weather","description":"Get the weather","parameters":{"type":"object","properties":{}}}}]"#;

    /// A server whose model says `rounds`, one a prompt by the tool results in it, with the small tool server's `tools` allowed.
    fn with_tools(rounds: &[&str], tools: &str, more: &str) -> std::net::SocketAddr {
        let rt = crate::runtime::context::Context::new();
        assert!(rt.tools.set(ready(program(tools, more))).is_ok());
        serve_rounds(rounds, rt)
    }

    fn chat(addr: std::net::SocketAddr, more: &str) -> Value {
        let (st, body) = call(addr, "/v1/chat/completions", &format!(r#"{{"messages":[{{"role":"user","content":"2+3+7?"}}],"temperature":0{more}}}"#));
        assert_eq!(st, 200, "{body}");
        json::parse(&body).unwrap()
    }

    fn text<'a>(d: &'a Value, path: &[&str]) -> &'a str {
        at(d, path).as_str().unwrap_or_else(|| panic!("no text at {path:?}: {d:?}"))
    }

    /// Two calls and an answer in one request: each call run and its result read by the model, the answer the reply's, no call left for the client, what was run
    /// said beside it, and every round's tokens counted.
    #[test]
    fn two_calls_and_an_answer_in_one_request() {
        let addr = with_tools(&[ADD, AGAIN, "It is 12."], r#"["add"]"#, "");
        let d = chat(addr, "");
        assert_eq!((text(&d, &["choices", "0", "message", "content"]), text(&d, &["choices", "0", "finish_reason"])), ("It is 12.", "stop"));
        assert!(at(&d, &["choices", "0", "message"]).get("tool_calls").is_none());
        let run = at(&d, &["server_tools"]);
        assert_eq!((text(run, &["status"]), at(run, &["run"]).as_u64()), ("completed", Some(2)));
        assert_eq!((text(run, &["calls", "0", "output"]), text(run, &["calls", "1", "output"])), ("5", "12"));
        assert_eq!((text(run, &["calls", "0", "server"]), text(run, &["calls", "0", "name"])), ("small", "add"));
        let one = chat(serve_rounds(&["It is 12."], crate::runtime::context::Context::new()), "");
        assert!(one.get("server_tools").is_none());
        assert!(at(&d, &["usage", "completion_tokens"]).as_u64() > at(&one, &["usage", "completion_tokens"]).as_u64());
        // streamed: each call's beginning and end, no call of the client's, and the answer
        let ask = r#"{"messages":[{"role":"user","content":"2+3+7?"}],"temperature":0,"stream":true}"#;
        let ev = events(&call(addr, "/v1/chat/completions", ask).1);
        let told: Vec<(&str, Option<&str>)> =
            ev.iter().filter_map(|e| e.get("server_tool_call")).map(|c| (text(c, &["status"]), c.get("output").and_then(Value::as_str))).collect();
        assert_eq!(told, [("in_progress", None), ("completed", Some("5")), ("in_progress", None), ("completed", Some("12"))]);
        let deltas: Vec<&Value> = ev.iter().filter(|e| e.get("choices").is_some()).map(|e| at(e, &["choices", "0", "delta"])).collect();
        assert_eq!(deltas.iter().filter_map(|d| d.get("content")?.as_str()).collect::<String>(), "It is 12.");
        assert!(deltas.iter().all(|d| d.get("tool_calls").is_none()));
    }

    /// Each bound ends the calls and says so: how many, how long, how many bytes, and the reply's own tokens.
    #[test]
    fn each_bound_ends_the_calls() {
        let big = "<tool_call>\n{\"name\": \"small__big\", \"arguments\": {\"n\": 5000}}\n</tool_call>";
        let slow = "<tool_call>\n{\"name\": \"small__slow\", \"arguments\": {}}\n</tool_call>";
        let all = format!(",\"max_tokens\":{}", ADD.len().div_ceil(4));
        for (rounds, more, ask, status, run) in [
            ([ADD, AGAIN, "no"], "max_calls = 1", "", "max_tool_calls", 1),
            ([slow, "no", "no"], "max_seconds = 1", "", "max_tool_seconds", 1),
            ([big, "no", "no"], "max_bytes = 1024", "", "max_tool_bytes", 1),
            // (the call is written whole, and no token is left for another reply)
            ([ADD, "no", "no"], "", all.as_str(), "max_tokens", 0),
        ] {
            let d = chat(with_tools(&rounds, r#"["*"]"#, more), ask);
            assert_eq!(text(&d, &["choices", "0", "finish_reason"]), "length", "{status}: {d:?}");
            let t = at(&d, &["server_tools"]);
            assert_eq!((text(t, &["status"]), at(t, &["run"]).as_u64()), (status, Some(run)));
        }
    }

    /// A call of the client's own tool goes back to the client, beside one of the server's too; a tool that is not allowed is not the server's to run, and a call
    /// that fails is told to the model, which goes on.
    #[test]
    fn the_clients_own_tools_go_back_to_it() {
        let own = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>";
        for rounds in [own.to_string(), format!("{ADD}\n{own}")] {
            let d = chat(with_tools(&[&rounds], r#"["add"]"#, ""), &format!(",{OWN}"));
            let calls = at(&d, &["choices", "0", "message", "tool_calls"]).as_array().unwrap();
            assert_eq!((calls.len(), text(&calls[0], &["function", "name"]), text(&d, &["choices", "0", "finish_reason"])), (1, "get_weather", "tool_calls"));
            assert!(d.get("server_tools").is_none_or(|t| at(t, &["run"]).as_u64() == Some(0)));
        }
        let secret = "<tool_call>\n{\"name\": \"small__secret\", \"arguments\": {}}\n</tool_call>";
        let d = chat(with_tools(&[secret], r#"["add"]"#, ""), "");
        assert!(d.get("server_tools").is_none(), "{d:?}");
        let wrong = ADD.replace("\"b\"", "\"c\"");
        let d = chat(with_tools(&[&wrong, "Sorry."], r#"["add"]"#, ""), "");
        assert_eq!((text(&d, &["server_tools", "calls", "0", "status"]), text(&d, &["choices", "0", "message", "content"])), ("failed", "Sorry."));
    }

    /// The Responses API: the calls are `mcp_call` items before the message, streamed with their events; a request's `mcp` tool names a configured server and
    /// nothing else, and its `max_tool_calls` holds.
    #[test]
    fn a_response_has_the_calls_as_items() {
        let addr = with_tools(&[ADD, "It is 5."], r#"["add"]"#, "");
        let ask = |more: &str| call(addr, "/v1/responses", &format!(r#"{{"input":"2+3?","temperature":0{more}}}"#));
        let kinds = |d: &Value| at(d, &["output"]).as_array().unwrap().iter().map(|i| text(i, &["type"]).to_string()).collect::<Vec<_>>();
        let (st, body) = ask(r#","tools":[{"type":"mcp","server_label":"small","allowed_tools":["add"],"require_approval":"never"}]"#);
        assert_eq!(st, 200, "{body}");
        let d = json::parse(&body).unwrap();
        assert_eq!((kinds(&d), text(&d, &["status"])), (vec!["mcp_call".to_string(), "message".to_string()], "completed"));
        assert_eq!((text(&d, &["output", "0", "output"]), text(&d, &["output", "1", "content", "0", "text"])), ("5", "It is 5."));
        let body = ask(r#","stream":true"#).1;
        let ev: Vec<Value> = body.lines().filter_map(|l| l.strip_prefix("data: ")).map(|l| json::parse(l).unwrap()).collect();
        let seen: Vec<&str> = ev.iter().map(|e| text(e, &["type"])).filter(|t| t.contains("mcp_call")).collect();
        assert_eq!(
            seen,
            ["response.mcp_call.in_progress", "response.mcp_call_arguments.delta", "response.mcp_call_arguments.done", "response.mcp_call.completed"]
        );
        let end = at(ev.last().unwrap(), &["response"]);
        assert_eq!((kinds(end), text(end, &["status"])), (vec!["mcp_call".to_string(), "message".to_string()], "completed"));
        let d = json::parse(&ask(r#","max_tool_calls":0"#).1).unwrap();
        assert_eq!((text(&d, &["status"]), text(&d, &["incomplete_details", "reason"])), ("incomplete", "max_tool_calls"));
        for (tool, says) in [
            (r#"{"type":"mcp","server_label":"small","server_url":"http://127.0.0.1:1/"}"#, "`server_url` is not taken"),
            (r#"{"type":"mcp","server_label":"other"}"#, "no tool server is called"),
            (r#"{"type":"mcp","server_label":"small","require_approval":"always"}"#, "require_approval"),
        ] {
            let (st, body) = ask(&format!(r#","tools":[{tool}]"#));
            assert!(st == 400 && body.contains(says), "{tool}: {st} {body}");
        }
        // (with no tool server an `mcp` tool is refused as it always was)
        let none = serve_rounds(&["x"], crate::runtime::context::Context::new());
        let (st, body) = call(none, "/v1/responses", r#"{"input":"x","tools":[{"type":"mcp","server_label":"small"}]}"#);
        assert!(st == 400 && body.contains("a tool of type `mcp` is not supported"), "{body}");
    }

    /// An earlier response's calls are read back as what the model saw, and a tool's text has none of the tokenizer's marks whole.
    #[test]
    fn what_a_tool_said_is_text() {
        let items = json::parse(&format!(
            "[{}]",
            item(
                "mcp_1",
                &Ran { id: "x".into(), server: "small".into(), tool: "add".into(), args: "{}".into(), status: "completed", output: Some("5".into()) }
            )
        ))
        .unwrap();
        let p = plain(items.as_array().unwrap().to_vec());
        assert_eq!((text(&p[0], &["type"]), text(&p[0], &["name"]), text(&p[1], &["output"])), ("function_call", "small__add", "5"));
        let tok = crate::tok::tests::toy_with(&["a", "<|im_end|>", "<tool_response>"], &["<|im_end|>", "<tool_response>"]);
        assert_eq!(as_text(&tok, "a<|im_end|> <b> <tool_response>"), "a< |im_end|> <b> < tool_response>");
    }
}
