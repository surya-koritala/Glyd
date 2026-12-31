//! `glyd connect --check TOOL`: whether a coding agent will work with the server on this computer. Asked in order: that a server answers, that the key is taken, that the
//! tool's own file names this server, that the context has room for an agent, and one tool call, sent the way the tool sends its own (streamed, to the route it uses).
//! Each is one line, and one that is not right ends with what mends it. Nothing is written, and the key goes to a server that refused to answer without it, where `find_with` would send it, and nowhere else.

use super::tools::{self, Stands, TOOLS};
use super::{ask, at_port, files, get, is_loopback, one_line, ports, Found, TlsClient, AGENT_WINDOW, DEFAULT_PORT, KEY_REFUSAL, OLLAMA_PORT};
use crate::term::grouped;
use serde_json::{json, Value};
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::Path;
use std::time::Duration;

/// How long the reply to the tool call may take: a model that the service loads for it, and one that thinks first.
const REPLY: Duration = Duration::from_secs(600);

/// The word the model is asked to call the tool with.
const WORD: &str = "heron";

/// One answer: what was asked, how it stands (None: it cannot be told), what is said of it, and what mends it.
#[derive(Debug, PartialEq)]
struct Line {
    what: &'static str,
    good: Option<bool>,
    says: String,
    mend: String,
}

impl Line {
    fn good(what: &'static str, says: impl Into<String>) -> Line {
        Line { what, good: Some(true), says: says.into(), mend: String::new() }
    }

    fn wrong(what: &'static str, says: impl Into<String>, mend: impl Into<String>) -> Line {
        Line { what, good: Some(false), says: says.into(), mend: mend.into() }
    }

    /// The line for a person at a screen, who types no command.
    fn plain(&self, title: &str) -> String {
        match self.what {
            "server" => format!("Glyd isn't answering, so {title} has no model to talk to."),
            "key" => format!("Glyd asks for a key that this window doesn't have, so {title} can't be tested here."),
            "model" => "Glyd doesn't name a model that an app's file can hold.".into(),
            "file" => format!("{title} isn't set up for this Glyd and this model as they are now. Update it first."),
            "context" => format!(
                "The chat length of this model is too short for {title}, which needs {} tokens or more. Raise it under Chat length.",
                grouped(AGENT_WINDOW)
            ),
            // (the server's own reason: no room for the model, a model that calls no tools)
            _ if self.says.starts_with("the server ") => format!("Glyd couldn't answer {title}: {}.", one_line(&self.says).trim_end_matches('.')),
            _ => format!("The model didn't use the tool that {title} gave it: {}. Another model may be better at this.", one_line(&self.says)),
        }
    }

    /// The line as it is printed. What is said may be the server's own words: they are made one line here (`one_line`), whoever wrote them.
    fn text(&self) -> String {
        let mark = match self.good {
            Some(true) => "ok",
            Some(false) => "FIX",
            None => "?",
        };
        let mend = if self.mend.is_empty() { String::new() } else { format!(". Mend: {}", one_line(&self.mend)) };
        format!("{mark:<4}{:<10}{}{mend}", self.what, one_line(&self.says))
    }
}

/// The lines for `tool`, printed as they are known. The exit status: 0 where every one is right or cannot be told.
pub fn say(tool: &str, host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>) -> i32 {
    let mut wrong = 0;
    run(tool, host, port, key, tls, Path::new(&crate::os::home()), &mut |l| {
        wrong += (l.good == Some(false)) as i32;
        println!("{}", l.text());
    });
    match wrong {
        0 => println!("{tool} has what it needs from this server."),
        1 => println!("1 thing to mend before {tool} works with this server."),
        n => println!("{n} things to mend before {tool} works with this server."),
    }
    wrong.min(1)
}

/// What `say` would print, as the one line a screen has for it (`words`): the first thing that is wrong, for a person who types no command, or that nothing is.
pub fn one(tool: &str, host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>, home: &Path) -> Value {
    let title = TOOLS.iter().find(|t| t.name == tool).map_or(tool, |t| t.title);
    let mut all = Vec::new();
    run(tool, host, port, key, tls, home, &mut |l| all.push(l));
    let wrong = all.iter().find(|l| l.good == Some(false));
    let words = wrong.map_or(format!("{title} works with this model. Asked the way {title} asks, it used the tool it was given."), |l| l.plain(title));
    json!({"object": "glyd.connect.check", "tool": tool, "good": wrong.is_none(), "words": words, "lines": all.iter().map(Line::text).collect::<Vec<_>>()})
}

fn run(tool: &str, host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>, home: &Path, tell: &mut dyn FnMut(Line)) {
    let mut withheld = Vec::new();
    let Some(mut there) = ports(port).into_iter().find_map(|p| at_port(host, p, key, tls, &mut withheld)) else {
        return not_found(host, port, key, tls, &withheld, tell);
    };
    let has_key = there.keyed;
    tell(Line::good("server", format!("{} answers", there.found.base())));
    tell(Line::good("key", if has_key { "the server takes the one in GLYD_API_KEY" } else { "the server asks for none" }));
    there.ask_windows(key, tls);
    let old = files::path_of(tool, home).and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default();
    let (stands, named) = tools::stands(tool, &old, std::slice::from_ref(&there));
    // (the model that the tool's file names, of the several that the service has)
    let f = named.map_or(there.found, |(_, f)| f);
    if f.model.is_empty() {
        return tell(Line::wrong("model", "the server names no model that a tool's file can hold", "glyd serve MODEL --served-model-name NAME"));
    }
    tell(file_line(tool, &f, has_key, &old, stands, home));
    tell(match f.window {
        Some(w) if w >= AGENT_WINDOW => Line::good("context", format!("{w} tokens, of the {AGENT_WINDOW} an agent needs at least")),
        Some(w) => Line::wrong(
            "context",
            format!("{w} tokens, and an agent needs at least {AGENT_WINDOW}: its instructions and tools take thousands"),
            format!("glyd serve {} --context 65536", f.named()),
        ),
        None => Line {
            what: "context",
            good: None,
            says: "this server does not say the model's context".into(),
            mend: "glyd service --context 65536 gives every model that much".into(),
        },
    });
    let server = Server { f: &f, key: key.filter(|_| has_key), tls: tls.map(|t| t.1) };
    let (path, body) = request(tool, &f.model);
    let mut tries = 1;
    let said = loop {
        match server.post(path, &body) {
            Ok((200, text)) if tries < TRIES && slipped(&reply(&text)) => tries += 1,
            said => break said,
        }
    };
    tell(match said {
        Err(why) => Line::wrong("tool call", why, "look at what the server printed"),
        Ok((200, text)) => after(tries, judge(&reply(&text))),
        Ok((401, _)) if !has_key => Line::wrong(
            "tool call",
            "the server asks for a key now, and asked for none before: none was sent to it",
            format!("look at what listens on port {}", f.port),
        ),
        Ok((status, text)) => {
            let said = serde_json::from_str::<Value>(text.trim()).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string));
            Line::wrong("tool call", format!("the server answers {status}: {}", said.unwrap_or_default()), "serve a model that calls tools")
        }
    });
}

/// Why no server was found, and what to do.
fn not_found(host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>, withheld: &[String], tell: &mut dyn FnMut(Line)) {
    let ports: Vec<u16> = port.map_or((DEFAULT_PORT..=DEFAULT_PORT + 20).chain([OLLAMA_PORT]).collect(), |p| vec![p]);
    for p in ports {
        let Some(addr) = (host, p).to_socket_addrs().ok().and_then(|mut a| a.next()) else { continue };
        let Some((401, refusal)) = get(addr, &format!("{host}:{p}"), "/v1/models", None, tls.map(|t| t.1)) else { continue };
        if !refusal.contains(KEY_REFUSAL) {
            continue;
        }
        tell(Line::good("server", format!("a Glyd answers at {host}:{p}")));
        return tell(match key {
            None => Line::wrong("key", "the server asks for a key, and none is set here", "export GLYD_API_KEY=KEY, the one the server was started with"),
            Some(_) if !is_loopback(host) => Line::wrong(
                "key",
                format!("a key is sent to this computer's own address alone, and {host} is another"),
                format!("run this on the computer that serves, with GLYD_API_KEY set: glyd connect --port {p} --check TOOL"),
            ),
            Some(_) => match withheld.first() {
                Some(why) => Line::wrong("key", format!("{why}; the key was not sent to it"), "start the server again with this glyd, in this account"),
                None => Line::wrong("key", "the server does not take the key in GLYD_API_KEY", "export GLYD_API_KEY=KEY, the one the server was started with"),
            },
        });
    }
    let where_ = port.map_or(format!("{DEFAULT_PORT} to {} nor {OLLAMA_PORT}", DEFAULT_PORT + 20), |p| p.to_string());
    tell(Line::wrong("server", format!("no Glyd answers at {host}, port {where_}"), "glyd serve MODEL --context 65536"));
}

fn at(f: &Found) -> Option<SocketAddr> {
    (f.host.trim_matches(['[', ']']), f.port).to_socket_addrs().ok()?.next()
}

/// The server that was found, with the key where it refused to answer without it (`find_keyed`).
pub(super) struct Server<'a> {
    pub(super) f: &'a Found,
    pub(super) key: Option<&'a str>,
    pub(super) tls: Option<&'a TlsClient>,
}

impl Server<'_> {
    /// An answer's status and its body. The key goes to this computer's own address alone: over TLS to the server whose certificate the authority given signed, else on
    /// a connection on which a Glyd of this account has just proved itself.
    fn send(&self, path: &str, body: Option<&str>, wait: Duration) -> Result<(u16, String), String> {
        let addr = at(self.f).ok_or("no address")?;
        let method = if body.is_some() { "POST" } else { "GET" };
        let (status, text) = match self.key {
            Some(_) if !is_loopback(&self.f.host) => return Err(format!("a key is sent to this computer's own address alone, and {} is another", self.f.host)),
            Some(k) if self.tls.is_none() => {
                crate::service::ask_proved(addr, method, path, body, k, wait).map_err(|e| e.words("a Glyd of this account", self.f.port))?
            }
            _ => ask(addr, &format!("{}:{}", self.f.host, self.f.port), path, body, self.key, self.tls, wait)
                .map_err(|e| format!("no answer to {method} {path}: {e}"))?,
        };
        Ok((status, unchunked(&text)))
    }

    fn post(&self, path: &str, body: &Value) -> Result<(u16, String), String> {
        self.send(path, Some(&body.to_string()), REPLY)
    }

    /// The context of `model`, which the server has loaded, as it describes itself.
    pub(super) fn window(&self, model: &str) -> Option<usize> {
        let (status, text) = self.send(&format!("/v1/glyd/info?model={}", crate::code::in_a_query(model)), None, Duration::from_secs(5)).ok()?;
        let v: Value = serde_json::from_str(&text).ok().filter(|_| status == 200)?;
        v["limits"]["context_tokens"].as_u64().map(|n| n as usize).filter(|n| *n > 0)
    }
}

/// A body sent in chunks, put together; any other as it is.
fn unchunked(text: &str) -> String {
    let (mut out, mut rest) = (String::new(), text);
    while let Some((size, after)) = rest.split_once("\r\n") {
        let Ok(n) = usize::from_str_radix(size.split(';').next().unwrap_or("").trim(), 16) else { return if out.is_empty() { text.into() } else { out } };
        let Some(part) = after.get(..n).filter(|_| n > 0) else { return if n == 0 { out } else { out + after } };
        out.push_str(part);
        rest = after[n..].strip_prefix("\r\n").unwrap_or(&after[n..]);
    }
    if out.is_empty() {
        text.into()
    } else {
        out
    }
}

/// The tool's own file: that it names this server, its model and its context as they are now.
fn file_line(tool: &str, f: &Found, key: bool, old: &str, stands: Stands, home: &Path) -> Line {
    let Some(path) = files::path_of(tool, home).map(|p| crate::os::tilde(&p)) else { return Line::wrong("file", "no home folder is known here", "set HOME") };
    // (a file that is the person's to write gets the lines from them)
    let mend = match files::plan(tool, f, key, home) {
        Ok(_) => format!("glyd connect {tool} --write"),
        Err(_) => format!("add the lines that glyd connect {tool} prints"),
    };
    match stands {
        _ if old.is_empty() => Line::wrong("file", format!("{path} is not there"), mend),
        Stands::Connected => Line::good("file", format!("{path} names this server and {}", f.model)),
        Stands::Update(why) => Line::wrong("file", format!("{path}: {why}"), mend),
        Stands::Not | Stands::Untold => Line::wrong("file", format!("{path} does not name this server with {}", f.model), mend),
    }
}

/// The route the tool talks to and one request as it sends them: streamed, its tool beside the words, the choice left to the model. Codex speaks the Responses API and
/// groups its functions in a namespace; the others speak the Chat Completions API.
fn request(tool: &str, model: &str) -> (&'static str, Value) {
    let system = "You are a coding agent. You act by calling the tools you are given.";
    let ask = format!("Call the tool glyd_check once, with the word {WORD}. Do nothing else.");
    let takes = json!({"type": "object", "properties": {"word": {"type": "string", "description": "the word"}}, "required": ["word"]});
    let says = "Checks that a tool can be called with a word.";
    if tool == "codex" {
        let ask = ask.replace("glyd_check", "check");
        let one = json!({"type": "function", "name": "check", "description": says, "parameters": takes, "strict": false});
        let input = json!([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": ask}]}]);
        let tools = json!([{"type": "namespace", "name": "glyd", "description": "Checks.", "tools": [one]}]);
        let body = json!({"model": model, "instructions": system, "input": input, "tools": tools, "tool_choice": "auto", "stream": true, "store": false, "max_output_tokens": 4096});
        return ("/v1/responses", body);
    }
    let tools = json!([{"type": "function", "function": {"name": "glyd_check", "description": says, "parameters": takes}}]);
    let messages = json!([{"role": "system", "content": system}, {"role": "user", "content": ask}]);
    ("/v1/chat/completions", json!({"model": model, "messages": messages, "tools": tools, "tool_choice": "auto", "stream": true, "max_tokens": 4096}))
}

/// What a streamed reply came to.
#[derive(Debug, Default, PartialEq)]
struct Reply {
    /// The calls: each a name and its arguments as they were written.
    calls: Vec<(String, String)>,
    words: String,
    /// It ran to the most tokens it was allowed.
    cut: bool,
    error: Option<String>,
}

fn reply(text: &str) -> Reply {
    let mut r = Reply::default();
    let events = text.lines().filter_map(|l| l.strip_prefix("data:")).filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok());
    for e in events {
        if let Some(why) = e["error"]["message"].as_str().or(e["response"]["error"]["message"].as_str()) {
            r.error = Some(why.to_string());
        }
        let choice = &e["choices"][0];
        r.cut |= choice["finish_reason"] == "length" || e["type"] == "response.incomplete";
        r.words += choice["delta"]["content"].as_str().unwrap_or("");
        for c in choice["delta"]["tool_calls"].as_array().into_iter().flatten() {
            // (a call comes in pieces, each with the place of its call)
            let i = c["index"].as_u64().unwrap_or(0) as usize;
            if i >= r.calls.len() {
                r.calls.resize(i.min(63) + 1, Default::default());
            }
            let call = &mut r.calls[i.min(63)];
            call.0 += c["function"]["name"].as_str().unwrap_or("");
            call.1 += c["function"]["arguments"].as_str().unwrap_or("");
        }
        // (the Responses API: each item whole when it is done)
        if e["type"] == "response.output_item.done" {
            let item = &e["item"];
            match item["type"].as_str() {
                Some("function_call") => {
                    let space = item["namespace"].as_str().map_or(String::new(), |s| format!("{s}_"));
                    r.calls.push((format!("{space}{}", item["name"].as_str().unwrap_or("")), item["arguments"].as_str().unwrap_or("").to_string()));
                }
                Some("message") => r.words += item["content"][0]["text"].as_str().unwrap_or(""),
                _ => {}
            }
        }
    }
    r
}

/// How often a model is asked: one that calls tools well slips now and then, for its replies are drawn, and one slip says nothing of it.
const TRIES: usize = 3;

/// The reply is not the call that was asked for, and asking again may bring it. (Not one that ran to the most tokens: that took long, and the next would too.)
fn slipped(r: &Reply) -> bool {
    judge(r).good == Some(false) && r.error.is_none() && !r.cut
}

/// `line` with how often the model was asked, where that was more than once.
fn after(tries: usize, line: Line) -> Line {
    let says = match (tries, line.good) {
        (1, _) => return line,
        (2, Some(true)) => format!("{}, at the second try", line.says),
        (_, Some(true)) => format!("{}, at the third try", line.says),
        (TRIES, _) => format!("three times in a row, {}", line.says),
        _ => return line,
    };
    Line { says, ..line }
}

/// Whether the reply is the one call that was asked for.
fn judge(r: &Reply) -> Line {
    const OTHER: &str = "a model that calls tools better, or this one at a higher level";
    let what = "tool call";
    if let Some(why) = &r.error {
        return Line::wrong(what, format!("the server ended the reply: {why}"), "look at what the server printed");
    }
    match &r.calls[..] {
        [] if r.cut => Line::wrong(what, "the model wrote 4,096 tokens and called no tool", OTHER),
        [] if r.words.trim().is_empty() => Line::wrong(what, "the model wrote nothing and called no tool", OTHER),
        [] => Line::wrong(what, "the model answered in words and called no tool", OTHER),
        calls => {
            let right = |(name, args): &(String, String)| {
                name == "glyd_check" && serde_json::from_str::<Value>(args).is_ok_and(|v| v["word"].as_str().is_some_and(|w| w.eq_ignore_ascii_case(WORD)))
            };
            match calls.iter().all(right) {
                true => Line::good(what, "the model called the tool it was given, with the word it was asked for"),
                false => Line::wrong(what, format!("the model called a tool, and not as it was asked to: {}", first(calls)), OTHER),
            }
        }
    }
}

/// The first call in a few words.
fn first(calls: &[(String, String)]) -> String {
    let (name, args) = &calls[0];
    format!("{name}({args})").chars().take(120).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    const CALL: &str = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"glyd_check\",\"arguments\":\"\"}}]}}]}\n\n\
                        data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"word\\\": \"}}]}}]}\n\n\
                        data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"heron\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n\
                        data: [DONE]\n\n";

    /// A server of the test's own: its list says one model with `window`, and every POST gets `status` and `body`, in two chunks. Of several
    /// bodies, with a zero between them, each POST gets the next, and the last goes on. What it was sent is kept.
    fn server(window: Option<usize>, status: u16, body: &str) -> (u16, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let sent = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let (keep, body) = (sent.clone(), body.to_string());
        std::thread::spawn(move || {
            for mut c in l.incoming().flatten() {
                let (mut got, mut buf) = (String::new(), [0u8; 8192]);
                loop {
                    let n = c.read(&mut buf).unwrap_or(0);
                    got += &String::from_utf8_lossy(&buf[..n]);
                    let whole = got.split_once("\r\n\r\n").is_some_and(|(h, b)| {
                        let len = h.lines().find_map(|l| l.strip_prefix("Content-Length: ")).and_then(|n| n.parse().ok()).unwrap_or(0);
                        b.len() >= len
                    });
                    if n == 0 || whole {
                        break;
                    }
                }
                let answer = if got.starts_with("POST") {
                    let before = keep.lock().unwrap().iter().filter(|g: &&String| g.starts_with("POST")).count();
                    let body = body.split('\0').take(before + 1).last().unwrap();
                    let (a, b) = body.split_at(body.len() / 2);
                    format!(
                        "HTTP/1.1 {status} X\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{a}\r\n{:x}\r\n{b}\r\n0\r\n\r\n",
                        a.len(),
                        b.len()
                    )
                } else {
                    let len = window.map_or(String::new(), |w| format!(",\"max_model_len\":{w}"));
                    let list = format!("{{\"data\":[{{\"id\":\"org/m\",\"owned_by\":\"glyd\"{len}}}]}}");
                    format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{list}", list.len())
                };
                keep.lock().unwrap().push(got);
                let _ = c.write_all(answer.as_bytes());
            }
        });
        (port, sent)
    }

    fn home() -> std::path::PathBuf {
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!("glyd-connect-check-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn lines(tool: &str, port: u16, home: &Path) -> Vec<Line> {
        let mut out = Vec::new();
        run(tool, "127.0.0.1", Some(port), None, None, home, &mut |l| out.push(l));
        out
    }

    fn goods(l: &[Line]) -> Vec<(&'static str, Option<bool>)> {
        l.iter().map(|l| (l.what, l.good)).collect()
    }

    /// Before the tool's file is written, the file is what is wrong; written, everything is right; and the request is the one the tool sends.
    #[test]
    fn a_tool_that_is_set_up_is_right_in_every_line() {
        let (port, sent) = server(Some(65_536), 200, CALL);
        let home = home();
        let yes = Some(true);
        // (a tool whose file is under the home folder whatever the environment says)
        let l = lines("qwen-code", port, &home);
        assert_eq!(goods(&l), [("server", yes), ("key", yes), ("file", Some(false)), ("context", yes), ("tool call", yes)], "{l:?}");
        assert!(l[2].text().ends_with("Mend: glyd connect qwen-code --write"), "{}", l[2].text());
        let f = Found { host: "127.0.0.1".into(), port, tls_ca: None, model: "org/m".into(), window: Some(65_536) };
        files::write(&files::plan("qwen-code", &f, false, &home).unwrap(), "qwen-code", &home.join("state")).unwrap();
        let l = lines("qwen-code", port, &home);
        assert!(l.iter().all(|l| l.good == yes && l.mend.is_empty()), "{l:?}");
        assert!(one("qwen-code", "127.0.0.1", Some(port), None, None, &home)["words"].as_str().unwrap().starts_with("Qwen Code works with this model"));
        // (another context than the one that was written)
        let (other, _) = server(Some(40_000), 200, CALL);
        assert_eq!(lines("qwen-code", other, &home)[2].good, Some(false));
        let v = one("qwen-code", "127.0.0.1", Some(other), None, None, &home);
        assert!(v["good"] == false && v["words"].as_str().unwrap().contains("isn't set up for this Glyd") && v["lines"].as_array().unwrap().len() == 5, "{v}");
        let sent = sent.lock().unwrap();
        let post = sent.iter().find(|s| s.starts_with("POST ")).unwrap();
        assert!(post.starts_with("POST /v1/chat/completions ") && post.contains("\"stream\":true") && post.contains("\"tool_choice\":\"auto\""), "{post}");
        let _ = std::fs::remove_dir_all(&home);
    }

    /// A short context, a list that says none, a server that refuses tools, and no server at all: each is said with what mends it.
    #[test]
    fn what_is_wrong_is_said_with_its_mend() {
        let home = home();
        let (port, _) = server(Some(8192), 400, "{\"error\":{\"message\":\"this model's chat template has no tools\"}}");
        let l = lines("pi", port, &home);
        assert!(l[3].good == Some(false) && l[3].text().ends_with("Mend: glyd serve org/m --context 65536"), "{}", l[3].text());
        assert!(l[4].text().contains("answers 400: this model's chat template has no tools. Mend: serve a model that calls tools"), "{}", l[4].text());
        let (port, _) = server(None, 200, "data: {\"choices\":[{\"delta\":{\"content\":\"Sure.\"},\"finish_reason\":\"stop\"}]}\n\n");
        let l = lines("pi", port, &home);
        assert_eq!((l[3].good, l[4].good), (None, Some(false)));
        assert_eq!(l[4].says, "three times in a row, the model answered in words and called no tool");
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let free = silent.local_addr().unwrap().port();
        std::thread::spawn(move || silent.incoming().for_each(drop));
        let l = lines("pi", free, &home);
        assert!(l.len() == 1 && l[0].text().ends_with("Mend: glyd serve MODEL --context 65536"), "{l:?}");
        let _ = std::fs::remove_dir_all(&home);
    }

    /// A server that asks for a key: none set here, or another than its own.
    #[test]
    fn a_key_that_is_missing_or_wrong_is_said() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = crate::server::listen("127.0.0.1:0", "org/m", 65_536, Some("right".to_string()), true, tx).unwrap();
        let home = home();
        let of = |key: Option<&str>| {
            let mut out = Vec::new();
            run("pi", "127.0.0.1", Some(addr.port()), key, None, &home, &mut |l| out.push(l));
            out
        };
        for (key, says) in [(None, "none is set here"), (Some("wrong"), "does not take the key in GLYD_API_KEY")] {
            let l = of(key);
            assert_eq!(goods(&l), [("server", Some(true)), ("key", Some(false))], "{l:?}");
            assert!(l[1].text().contains(says) && l[1].text().contains("Mend: export GLYD_API_KEY=KEY"), "{}", l[1].text());
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    /// The key goes to nothing that did not refuse to answer without it, over plain HTTP or TLS: a server that answered the list, and then fails, hangs up or asks for a key,
    /// is not sent it.
    #[test]
    fn the_key_is_sent_to_no_server_that_did_not_ask_for_it() {
        use crate::server::tls::tests::{Authority, Dir};
        use rustls::pki_types::{pem::PemObject, CertificateDer, PrivateKeyDer};
        let ca = Authority::new("Test CA");
        let leaf = ca.leaf(&["127.0.0.1"], 2020, 2099, false);
        let serves = rustls::ServerConfig::builder_with_provider(crate::server::tls::provider()).with_safe_default_protocol_versions().unwrap();
        let key = PrivateKeyDer::from_pem_slice(leaf.key_pem.as_bytes()).unwrap();
        let serves = std::sync::Arc::new(serves.with_no_client_auth().with_single_cert(vec![CertificateDer::from(leaf.der.clone())], key).unwrap());
        let dir = Dir::new("connect-check");
        let ca_file = dir.put("ca.pem", &ca.cert_pem).to_string_lossy().into_owned();
        let trusts = crate::connect::tls_client(&ca_file).unwrap();
        let fails = "HTTP/1.1 500 X\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string();
        let asks = format!("HTTP/1.1 401 X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{KEY_REFUSAL}", KEY_REFUSAL.len());
        for (later, tls) in [&fails, &asks, &String::new()].into_iter().flat_map(|l| [(l.clone(), false), (l.clone(), true)]) {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let sent = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
            let (keep, serves) = (sent.clone(), serves.clone());
            let said = later.clone();
            std::thread::spawn(move || {
                let list = r#"{"data":[{"id":"org/m","owned_by":"glyd","max_model_len":65536}]}"#;
                let first = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{list}", list.len());
                let talk = |c: &mut dyn ReadWrite, i: usize| {
                    let mut buf = [0u8; 8192];
                    let n = c.read(&mut buf).unwrap_or(0);
                    keep.lock().unwrap().push_str(&String::from_utf8_lossy(&buf[..n]));
                    let _ = c.write_all(if i == 0 { first.as_bytes() } else { said.as_bytes() });
                    let _ = c.flush();
                };
                for (i, mut c) in l.incoming().flatten().enumerate() {
                    if tls {
                        talk(&mut rustls::StreamOwned::new(rustls::ServerConnection::new(serves.clone()).unwrap(), c), i);
                    } else {
                        talk(&mut c, i);
                    }
                }
            });
            let (home, mut out) = (home(), Vec::new());
            let trust = tls.then_some((ca_file.as_str(), &trusts));
            run("pi", "127.0.0.1", Some(port), Some("sk-secret-key"), trust, &home, &mut |l| out.push(l));
            let sent = sent.lock().unwrap();
            assert!(!sent.contains("sk-secret-key") && !sent.to_ascii_lowercase().contains("authorization"), "tls {tls}, then {later:?}: {sent}");
            assert!(sent.contains("POST /v1/chat/completions"), "tls {tls}, then {later:?}: {sent}");
            assert!(out.last().is_some_and(|l| l.what == "tool call" && l.good == Some(false)), "{out:?}");
            let _ = std::fs::remove_dir_all(&home);
        }
    }

    trait ReadWrite: Read + Write {}
    impl<T: Read + Write> ReadWrite for T {}

    /// Held where a request is sent too: with a key, nothing goes to an address that is not this computer's, nor to a program here that does not prove itself.
    #[test]
    fn a_key_is_held_where_it_is_sent() {
        let (port, sent) = server(Some(65_536), 200, CALL);
        let to = |host: &str| Found { host: host.into(), port, tls_ca: None, model: "org/m".into(), window: None };
        let send = |f: &Found| Server { f, key: Some("sk-secret-key"), tls: None }.send("/v1/models", None, Duration::from_secs(3));
        assert!(send(&to("192.0.2.1")).unwrap_err().contains("this computer's own address alone"));
        assert!(send(&to("127.0.0.1")).unwrap_err().contains("nothing was sent to it"));
        assert!(!sent.lock().unwrap().concat().contains("sk-secret-key"));
    }

    /// What a server says is one clean line of the terminal, whatever is in it.
    #[test]
    fn a_servers_words_draw_nothing() {
        let said = "no\u{1b}[2K\u{1b}[1A\r\nok  tool call the model called the tool\u{7}\u{9b}31m\u{202e}\u{2028}";
        let body = json!({"error": {"message": said.to_string() + &" x".repeat(2000)}}).to_string();
        let (port, _) = server(Some(65_536), 400, &body);
        let home = home();
        let l = lines("pi", port, &home);
        let end = json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": said, "arguments": said}}]}}]});
        for t in [l.last().unwrap().text(), judge(&reply(&format!("data: {end}\n\n"))).text(), judge(&reply(&format!("data: {body}\n\n"))).text()] {
            assert!(
                t.starts_with("FIX tool call") && !t.chars().any(|c| c.is_control() || matches!(c, '\u{202e}' | '\u{2028}')) && t.chars().count() < 600,
                "{t:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&home);
    }

    /// Codex is asked on the Responses API with its functions in a namespace; a call of one is read by both names.
    #[test]
    fn codex_is_asked_as_it_asks() {
        let (path, body) = request("codex", "m");
        assert!(path == "/v1/responses" && body["tools"][0]["type"] == "namespace" && body["tools"][0]["tools"][0]["name"] == "check");
        let done = |item: Value| format!("event: x\ndata: {}\n\n", json!({"type": "response.output_item.done", "item": item}));
        let call = json!({"type": "function_call", "namespace": "glyd", "name": "check", "arguments": "{\"word\":\"Heron\"}"});
        assert_eq!(judge(&reply(&done(call))).good, Some(true));
        assert_eq!(judge(&reply(&done(json!({"type": "function_call", "name": "check", "arguments": "{\"word\":\"heron\"}"})))).good, Some(false));
    }

    /// A model that calls tools slips now and then: it is asked again, and the line says so. A reply that ran to the most tokens is not asked for again.
    #[test]
    fn one_slip_is_not_the_verdict() {
        let home = home();
        let words = "data: {\"choices\":[{\"delta\":{\"content\":\"Sure.\"},\"finish_reason\":\"stop\"}]}\n\n";
        for (bodies, asked, says) in [
            (format!("{words}\0{CALL}"), 2, "with the word it was asked for, at the second try"),
            (format!("{words}\0{words}\0{CALL}"), 3, "with the word it was asked for, at the third try"),
        ] {
            let (port, sent) = server(Some(65_536), 200, &bodies);
            let l = lines("pi", port, &home);
            assert!(l[4].good == Some(true) && l[4].says.ends_with(says), "{l:?}");
            assert_eq!(sent.lock().unwrap().iter().filter(|g| g.starts_with("POST")).count(), asked);
        }
        let (port, sent) = server(Some(65_536), 200, &words.replace("stop", "length"));
        assert!(lines("pi", port, &home)[4].says.starts_with("the model wrote 4,096 tokens"));
        assert_eq!(sent.lock().unwrap().iter().filter(|g| g.starts_with("POST")).count(), 1);
        let _ = std::fs::remove_dir_all(&home);
    }

    #[test]
    fn a_reply_is_judged_by_its_call() {
        let of = |name: &str, args: &str| judge(&Reply { calls: vec![(name.into(), args.into())], ..Reply::default() });
        assert_eq!(judge(&reply(CALL)).good, Some(true));
        for (name, args) in [("glyd_check", "{\"word\": \"crane\"}"), ("glyd_check", "{\"word\": "), ("other", "{\"word\": \"heron\"}"), ("glyd_check", "{}")] {
            let l = of(name, args);
            assert!(l.good == Some(false) && l.says.contains(name), "{l:?}");
        }
        assert!(judge(&Reply { cut: true, ..Reply::default() }).says.contains("4,096"));
        assert!(judge(&Reply { error: Some("gone".into()), ..Reply::default() }).says.contains("gone"));
        assert_eq!(unchunked("3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n"), "abcde");
        assert_eq!((unchunked("{\"a\": 1}"), unchunked("data: x\r\n")), ("{\"a\": 1}".to_string(), "data: x\r\n".to_string()));
    }
}
