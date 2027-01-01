//! `glyd mcp`: Glyd as a tool server of the Model Context Protocol, for a coding agent or a desktop app that starts it as a program and speaks JSON-RPC with it,
//! a line at a time, on its standard input and output. Its tools say which models are on this computer and run, ask one, embed texts, plan a model and, where the
//! operator allows it, start and stop one. It runs no model itself: a request goes to this account's `glyd serve` or background service, once that has proved to
//! be this account's (`service::proved_conn`).
//!
//! Two forms of the protocol are answered. In 2026-07-28 every request says its version and stands alone; in the ones before it a client begins with
//! `initialize`. The messages, the bound of a line and its reader are the client's (src/mcp.rs).
//!
//! What a caller cannot do: reach another address, download, read a file outside the folder of `--images`, or load or unload a model without `--allow-start`.
//! Nothing but the protocol is written on the standard output (`own_output`). Every argument, answer and wait is bounded.
//!
//! No listener is opened here. `Session` knows nothing of pipes, so that the protocol's streamable HTTP can be put before it.

use super::{held, lines, message, reply, shown, ANSWER_MOST, TICK};
use crate::args::Args;
use crate::code::{self, Asker};
use crate::conv::Part;
use crate::models::{self, Local, Manifest};
use crate::service::{self, Role};
use crate::tools::obj;
use glyd_gpu::json::{self, Value};
use serde_json::json as js;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The version whose requests stand alone, and those that begin with `initialize`, the newest first.
const MODERN: &str = "2026-07-28";
const LEGACY: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

/// The keys of a request's and a result's `_meta`.
const META_VERSION: &str = "io.modelcontextprotocol/protocolVersion";
const META_CLIENT: &str = "io.modelcontextprotocol/clientCapabilities";
const META_SERVER: &str = "io.modelcontextprotocol/serverInfo";

/// How long a client may keep the list of tools, in milliseconds: it does not change while this program runs.
const KEEP_MS: u64 = 3_600_000;

/// The most calls that run at once, and the longest id of a request.
const CALLS_MOST: usize = 16;
const ID_MOST: usize = 256;

/// The most bytes of the texts of one call, of an image file, of a model's answer, and of any result.
const TEXT_MOST: usize = 1 << 20;
const IMAGE_MOST: u64 = 10 << 20;
const REPLY_MOST: usize = 1 << 20;
const RESULT_MOST: usize = 4 << 20;

/// The most texts of one `embed`, models of one list, and tokens of one answer; the tokens where the call says nothing.
const EMBED_MOST: usize = 64;
const LIST_MOST: usize = 500;
const TOKENS_MOST: u64 = 32_768;
const TOKENS: u64 = 2048;

/// How long an answer, vectors or a plan, and a load may take.
const ASK: Duration = Duration::from_secs(600);
const SHORT: Duration = Duration::from_secs(120);
const LOAD: Duration = Duration::from_secs(1800);

/// How often a call that has a progress token is told of.
const TELL: Duration = Duration::from_secs(1);

/// How long the calls that run are given to end once the client has closed the input.
const LEAVE: Duration = Duration::from_millis(1500);

const INSTRUCTIONS: &str = "Glyd runs language models on this computer. Call models first: it lists the models that are here and those that run. ask sends one prompt to a model that runs; it keeps no conversation. Nothing is downloaded: where a model is missing, the error has the command for the person to run.";

// ---- the tools --------------------------------------------------------------------------------------------------------------------------------------------

const MODEL: &str = r#"{"type":"string","maxLength":200,"description":"A model's name as the models tool lists it"}"#;

/// The tools of `host`, in an order that does not change. `start` and `stop`, and an image for `ask`, are there only where the operator allowed them.
fn tools(host: &Host) -> Value {
    let hints = |read: bool, destroys: bool, again: bool| {
        format!(r#"{{"readOnlyHint":{read},"destructiveHint":{destroys},"idempotentHint":{again},"openWorldHint":false}}"#)
    };
    let tool = |name: &str, title: &str, text: &str, fields: &str, required: &str, hints: String| {
        format!(
            r#"{{"name":"{name}","title":"{title}","description":"{text}","inputSchema":{{"type":"object","properties":{{{fields}}},"required":[{required}],"additionalProperties":false}},"annotations":{hints}}}"#
        )
    };
    let loads = if host.manage { "The background service loads the model first where it is not in memory." } else { "The model must be running already." };
    let image = match host.images {
        Some(_) => {
            r#","image":{"type":"string","maxLength":4096,"description":"A PNG or JPEG file in the folder the operator allowed, for a model that reads images"}"#
        }
        None => "",
    };
    // (a question that can load a model changes what is in memory, and may put another one out)
    let asks = || hints(!host.manage, false, false);
    let mut all = vec![
        tool(
            "models",
            "List models",
            "The language models downloaded on this computer, and those that run now with their context window and what they can do.",
            "",
            "",
            hints(true, false, true),
        ),
        tool(
            "ask",
            "Ask a model",
            &format!("One prompt answered by a model on this computer. {loads} No conversation is kept between calls."),
            &format!(
                r#""prompt":{{"type":"string","description":"What to ask"}},"system":{{"type":"string","description":"Instructions the model follows"}},"model":{MODEL},"max_tokens":{{"type":"integer","minimum":1,"maximum":{TOKENS_MOST},"description":"The most tokens of the answer, its thinking among them ({TOKENS})"}},"think":{{"type":"boolean","description":"false: no thinking before the answer, where the model can leave it out"}}{image}"#
            ),
            r#""prompt""#,
            asks(),
        ),
        tool(
            "embed",
            "Embed texts",
            &format!("A vector for each text, from an embedding model on this computer. {loads}"),
            &format!(
                r#""texts":{{"type":"array","items":{{"type":"string"}},"minItems":1,"maxItems":{EMBED_MOST}}},"model":{MODEL},"dimensions":{{"type":"integer","minimum":1,"maximum":65536,"description":"Shorter vectors, where the model has them"}}"#
            ),
            r#""texts""#,
            asks(),
        ),
        tool(
            "plan",
            "Plan a model",
            "How a downloaded model would run on this computer: the level, the memory it takes, the context, and whether it fits. Nothing is loaded.",
            &format!(
                r#""model":{MODEL},"context":{{"type":"integer","minimum":1,"maximum":16777216,"description":"The context window to plan for, in tokens"}},"users":{{"type":"integer","minimum":1,"maximum":4096,"description":"How many requests run at once"}}"#
            ),
            r#""model""#,
            hints(true, false, true),
        ),
    ];
    if host.manage {
        all.push(tool(
            "start",
            "Start a model",
            "A downloaded model loaded into memory by the background service. The answer comes when it is ready, which can take minutes. Idle models may be unloaded to make room.",
            &format!(r#""model":{MODEL}"#),
            r#""model""#,
            hints(false, false, true),
        ));
        all.push(tool(
            "stop",
            "Stop a model",
            "A model of the background service unloaded from memory. One that is answering a request is left as it is.",
            &format!(r#""model":{MODEL}"#),
            r#""model""#,
            hints(false, true, true),
        ));
    }
    json::parse(&format!("[{}]", all.join(","))).unwrap_or(Value::Array(Vec::new()))
}

/// What a tool gives: its texts, or why there is none, for the model that called it.
type Given = Result<Vec<String>, String>;

/// `args` hold these fields and no other, each of the kind `is` says.
fn fields(args: &Value, known: &[&str]) -> Result<(), String> {
    match args.as_object().unwrap_or(&[]).iter().find(|(k, _)| !known.contains(&k.as_str())) {
        Some((k, _)) if known.is_empty() => Err(format!("{}: this tool takes no arguments", shown(k))),
        Some((k, _)) => Err(format!("{}: not an argument of this tool. It takes {}", shown(k), known.join(", "))),
        None => Ok(()),
    }
}

fn text<'a>(args: &'a Value, key: &str) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.len() > TEXT_MOST => Err(format!("{key}: more than {TEXT_MOST} bytes of text")),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(format!("{key}: it is a string")),
    }
}

fn whole(args: &Value, key: &str, most: u64) -> Result<Option<u64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v.as_u64().filter(|n| (1..=most).contains(n)).map(Some).ok_or_else(|| format!("{key}: it is a whole number from 1 to {most}")),
    }
}

/// A model's name, of the characters one has: it is said again in commands for the person, and is a word of the plan's own program.
fn named(args: &Value) -> Result<Option<&str>, String> {
    let Some(m) = text(args, "model")? else { return Ok(None) };
    match crate::connect::plain_name(m) && m.starts_with(|c: char| c.is_ascii_alphanumeric()) {
        true => Ok(Some(m)),
        false => Err("model: a name as the models tool lists it, or ORG/NAME".to_string()),
    }
}

/// `named`, which the tool cannot do without.
fn needed(args: &Value) -> Result<&str, String> {
    named(args)?.ok_or_else(|| "model: it is needed. The models tool lists them".to_string())
}

// ---- a call that runs -------------------------------------------------------------------------------------------------------------------------------------

/// One call of a tool while it runs: whether the client still wants it, until when it may take, and where its progress is told.
struct Call<'a> {
    stop: Arc<AtomicBool>,
    until: Instant,
    tell: Option<&'a (dyn Fn(&str) + Sync)>,
}

impl Call<'_> {
    fn on(&self) -> bool {
        !self.stop.load(Ordering::Relaxed) && Instant::now() < self.until
    }

    /// Why a call that is no longer `on` has no answer.
    fn ended(&self) -> String {
        if self.stop.load(Ordering::Relaxed) { "the call was cancelled" } else { "no answer in the time a call may take" }.to_string()
    }

    /// `work` done on the connection `s`, which is closed under it once the call is no longer `on`; what goes on is told meanwhile in the words of `now`.
    fn over<T>(&self, s: &TcpStream, now: &(dyn Fn() -> String + Sync), work: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        let s = crate::os::another(s).map_err(|e| e.to_string())?;
        let cut = AtomicBool::new(false);
        let r = std::thread::scope(|t| {
            let (_done, ended) = std::sync::mpsc::channel::<()>();
            let cut = &cut;
            t.spawn(move || {
                let mut told = Instant::now();
                // (`_done` let go of: the work is over)
                while matches!(ended.recv_timeout(TICK), Err(std::sync::mpsc::RecvTimeoutError::Timeout)) {
                    if !self.on() {
                        cut.store(true, Ordering::Relaxed);
                        let _ = s.shutdown(Shutdown::Both);
                        return;
                    }
                    if let Some(tell) = self.tell.filter(|_| told.elapsed() >= TELL) {
                        told = Instant::now();
                        tell(&now());
                    }
                }
            });
            let r = work();
            drop(_done);
            r
        });
        if cut.load(Ordering::Relaxed) {
            Err(self.ended())
        } else {
            r
        }
    }
}

// ---- what is on this computer -----------------------------------------------------------------------------------------------------------------------------

/// A `glyd serve` of this account's that runs, as it says of itself.
struct Server {
    port: u16,
    name: String,
    level: Option<String>,
    context: Option<u64>,
    can: Vec<String>,
}

/// Where a request goes: a server or the service, and the name of the model there.
struct Place {
    role: Role,
    port: u16,
    name: String,
    /// The service has it in memory (a server always has).
    loaded: bool,
}

/// What a plan is asked for: the model as `glyd fit` takes it, a context, a number of users.
struct Fit<'a> {
    model: &'a str,
    context: Option<u64>,
    users: Option<u64>,
}

type Planner = dyn Fn(&Fit, &Call) -> Result<String, String> + Send + Sync;

/// This computer as the tools see it: whom they ask, and what the operator allowed.
struct Host {
    asker: Asker,
    /// The ports a `glyd serve` is looked for on, and the background service's (None: it is not asked, GLYD_SERVICE=0).
    ports: Vec<u16>,
    service: Option<u16>,
    /// The folder `ask` may read an image from (`--images`), in full.
    images: Option<PathBuf>,
    /// Whether a model may be loaded and unloaded (`--allow-start`).
    manage: bool,
    manifest: Manifest,
    here: Box<dyn Fn() -> Vec<Local> + Send + Sync>,
    fit: Box<Planner>,
}

fn is_in(list: &serde_json::Value, what: &str) -> bool {
    list.as_array().is_some_and(|l| l.iter().any(|x| x == what))
}

impl Host {
    /// This account's servers that run; what is wrong with one that does not answer goes to `notes`.
    fn servers(&self, notes: &mut Vec<String>) -> Vec<Server> {
        let mut all = Vec::new();
        for (port, there) in code::servers_at(&self.asker.secret, &self.ports) {
            if !matches!(there, code::There::Ours) {
                notes.push(format!("a server on port {port} does not prove that it is this account's: it is not used"));
                continue;
            }
            let ask = |path: &str| self.asker.ask(Role::Serve, port, path, None, code::ANSWER);
            let (list, info) = match ask("/v1/models").and_then(|l| Ok((l, ask("/v1/glyd/info")?))) {
                Ok(both) => both,
                Err(e) => {
                    notes.push(e);
                    continue;
                }
            };
            let Some(name) = list["data"][0]["id"].as_str() else { continue };
            all.push(Server {
                port,
                name: name.to_string(),
                level: info["level"]["effective"].as_str().map(str::to_string),
                context: info["limits"]["context_tokens"].as_u64(),
                can: info["capabilities"].as_array().into_iter().flatten().filter_map(|c| c.as_str().map(str::to_string)).collect(),
            });
        }
        all
    }

    /// The service's models with their states. None: no service runs here; what is wrong with one that does is in `notes`.
    fn service_list(&self, notes: &mut Vec<String>) -> Option<(u16, serde_json::Value)> {
        let port = self.service?;
        match service::proved_conn(("127.0.0.1", port), &self.asker.secret, Role::Service) {
            Ok(_) => {}
            Err(service::NotSent::Silent(_)) => return None,
            Err(e) => {
                notes.push(e.words("the background service", port));
                return None;
            }
        }
        self.asker.ask(Role::Service, port, "/v1/models", None, code::ANSWER).map_err(|e| notes.push(e)).ok().map(|v| (port, v))
    }

    /// `model` as a Hub id with its level: itself, or what a short name of the manifest stands for. None: it is neither. No file is looked for: a caller's word is a
    /// name here, never a path.
    fn full(&self, model: &str) -> Option<String> {
        if model.contains('/') {
            return Some(model.to_string());
        }
        models::resolve_with(model, &self.manifest, &|_| false).ok().flatten().map(|r| r.model())
    }

    /// The downloaded model that `model` names. Err: there is none, with the command that gets it.
    fn spec(&self, model: &str, here: &[Local]) -> Result<service::Spec, String> {
        let full = self.full(model).ok_or_else(|| format!("{model}: no model has this name. The models tool lists those that are here"))?;
        service::spec_of(&full, &self.manifest, here).map_err(|(_, why)| why)
    }

    /// The name under which the service has `model`: as it lists it, or as another name of a model it lists. Err: it is not on this computer, and the command that gets it.
    fn on_service(&self, list: &serde_json::Value, model: &str) -> Result<String, String> {
        if list["data"].as_array().into_iter().flatten().any(|m| m["id"] == model) {
            return Ok(model.to_string());
        }
        let here = (self.here)();
        let spec = self.spec(model, &here)?;
        Ok(code::listed_as(&spec, &self.manifest, &here).unwrap_or(spec.name))
    }

    /// Where `model` (None: the first that can) answers a request that needs it to be able to do all of `can`.
    fn place(&self, model: Option<&str>, can: &[&str]) -> Result<Place, String> {
        let mut notes = Vec::new();
        let lacks = |name: &str| match can.last() {
            Some(&"embedding") => format!("{name} is not an embedding model"),
            Some(&"vision") => format!("{name} does not read images"),
            _ => format!("{name} does not write text"),
        };
        let full = model.and_then(|m| self.full(m));
        for s in self.servers(&mut notes) {
            let is = |m: &str| m == s.name || full.as_deref().is_some_and(|f| code::same_model(f, &s.name, s.level.as_deref()));
            let able = can.iter().all(|c| s.can.iter().any(|x| x == c));
            match model {
                Some(m) if !is(m) => {}
                Some(_) if !able => return Err(lacks(&s.name)),
                None if !able => {}
                _ => return Ok(Place { role: Role::Serve, port: s.port, name: s.name, loaded: true }),
            }
        }
        if let Some((port, list)) = self.service_list(&mut notes) {
            let all = || list["data"].as_array().into_iter().flatten();
            let loaded = |name: &str| all().any(|m| m["id"] == name && m["status"] == "loaded");
            let place = |name: &str, loaded: bool| Place { role: Role::Service, port, name: name.to_string(), loaded };
            let able = |name: &str| {
                let path = format!("/v1/glyd/info?model={}&autoload=false", code::in_a_query(name));
                self.asker.ask(Role::Service, port, &path, None, code::ANSWER).map(|v| can.iter().all(|c| is_in(&v["capabilities"], c)))
            };
            match model {
                Some(m) => {
                    let name = self.on_service(&list, m)?;
                    if loaded(&name) {
                        return if able(&name)? { Ok(place(&name, true)) } else { Err(lacks(&name)) };
                    }
                    if self.manage {
                        return Ok(place(&name, false));
                    }
                }
                None => {
                    for name in all().filter(|m| m["status"] == "loaded").filter_map(|m| m["id"].as_str()) {
                        if able(name).unwrap_or(false) {
                            return Ok(place(name, true));
                        }
                    }
                    // (the config file's default model, which a request that names none is for)
                    let default = all().find(|m| m["default"] == true).and_then(|m| m["id"].as_str());
                    if let Some(name) = default.filter(|_| self.manage && can == ["completion"]) {
                        return Ok(place(name, false));
                    }
                }
            }
        }
        // (one that is not here is said to be so, with the command that gets it)
        if let Some(m) = model {
            self.spec(m, &(self.here)())?;
        }
        let which = model.unwrap_or("MODEL");
        let mut why = match model {
            Some(m) => format!("{m} is on this computer and is not running."),
            None => format!("no model that can do this is running ({}).", can.join(", ")),
        };
        why.push_str(&format!(" The person at this computer can start one in a terminal: glyd serve {which}"));
        if !self.manage {
            why.push_str(". Started with --allow-start, glyd mcp can have the background service load it");
        }
        for n in notes {
            why.push_str(&format!("\n{n}"));
        }
        Err(why)
    }

    /// A connection to `place`, once it has proved to be this account's.
    fn conn(&self, role: Role, port: u16) -> Result<TcpStream, String> {
        let what = if role == Role::Service { "the background service" } else { "the server" };
        service::proved_conn(("127.0.0.1", port), &self.asker.secret, role).map_err(|e| match e {
            service::NotSent::Silent(_) if role == Role::Service => {
                format!("the background service is not running on port {port}. The person at this computer can start it: glyd service install")
            }
            e => e.words(what, port),
        })
    }

    /// `body` posted to `path`, and the answer read. `signed`: a request that manages the service, which carries the proof that it is this account's.
    fn post(
        &self,
        role: Role,
        port: u16,
        path: &str,
        body: &str,
        signed: bool,
        call: &Call,
        now: &(dyn Fn() -> String + Sync),
    ) -> Result<serde_json::Value, String> {
        let mut s = self.conn(role, port)?;
        let at = s.peer_addr().map_err(|e| e.to_string())?;
        let auth = signed.then(|| service::control_auth(&self.asker.secret, port, "POST", path, body, service::now_secs()));
        let same = crate::os::another(&s).map_err(|e| e.to_string())?;
        let (code, text) =
            call.over(&same, now, || service::send_on(&mut s, at, "POST", path, Some(body), self.asker.key.as_deref(), auth.as_deref(), call.until))?;
        let v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        match code {
            200 => Ok(v),
            _ => Err(refused(&format!("answered {code}: {}", v["error"]["message"].as_str().or(v["error"].as_str()).unwrap_or("no reason given")))),
        }
    }

    // ---- the tools' work ------------------------------------------------------------------------------------------------------------------------------------

    /// How long a call of `tool` may take. None: there is no such tool here.
    fn time(&self, tool: &str) -> Option<Duration> {
        Some(match tool {
            "models" | "plan" => SHORT,
            // (with a load before it)
            "ask" | "embed" if self.manage => LOAD,
            "ask" => ASK,
            "embed" => SHORT,
            "start" | "stop" if self.manage => LOAD,
            _ => return None,
        })
    }

    fn run(&self, tool: &str, args: &Value, call: &Call) -> Given {
        match tool {
            "models" => fields(args, &[]).and_then(|_| self.models()),
            "ask" => self.ask(args, call),
            "embed" => self.embed(args, call),
            "plan" => self.plan(args, call),
            "start" => self.start(args, call),
            _ => self.stop(args, call),
        }
    }

    fn models(&self) -> Given {
        let mut notes = Vec::new();
        let mut running: Vec<_> = self
            .servers(&mut notes)
            .into_iter()
            .map(|s| js!({"model": s.name, "level": s.level, "context": s.context, "can": s.can, "by": "glyd serve", "port": s.port}))
            .collect();
        let service = self.service_list(&mut notes);
        for m in service.iter().flat_map(|(_, l)| l["data"].as_array().into_iter().flatten()) {
            if let Some(state) = m["status"].as_str().filter(|s| *s != "unloaded") {
                running.push(js!({"model": m["id"], "state": state, "by": "the background service"}));
            }
        }
        let all = (self.here)();
        if all.len() > LIST_MOST {
            notes.push(format!("the first {LIST_MOST} of {} models are listed", all.len()));
        }
        let here: Vec<_> =
            all.iter().take(LIST_MOST).map(|l| js!({"model": service::local_id(l), "repo": l.repo, "level": l.level, "bytes": l.bytes})).collect();
        let v = js!({
            "running": running, "on_this_computer": here, "background_service": service.is_some(), "notes": notes,
            "to_get_another": "the person at this computer runs: glyd pull MODEL (glyd ls --all lists some to choose from)",
        });
        Ok(vec![v.to_string()])
    }

    fn ask(&self, args: &Value, call: &Call) -> Given {
        let mut known = vec!["prompt", "system", "model", "max_tokens", "think"];
        known.extend(self.images.is_some().then_some("image"));
        fields(args, &known)?;
        let prompt = text(args, "prompt")?.filter(|p| !p.trim().is_empty()).ok_or("prompt: it is needed")?;
        let system = text(args, "system")?.filter(|p| !p.is_empty());
        let most = whole(args, "max_tokens", TOKENS_MOST)?.unwrap_or(TOKENS);
        let think = match args.get("think") {
            None | Some(Value::Null) => true,
            Some(v) => v.as_bool().ok_or("think: it is true or false")?,
        };
        let model = named(args)?;
        let image = match (text(args, "image")?, &self.images) {
            (Some(p), Some(folder)) => Some(image(folder, p)?),
            _ => None,
        };
        let place = self.place(model, if image.is_some() { &["completion", "vision"] } else { &["completion"] })?;
        let content = match image {
            Some(url) => js!([{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": prompt}]),
            None => js!(prompt),
        };
        let mut messages: Vec<_> = system.map(|s| js!({"role": "system", "content": s})).into_iter().collect();
        messages.push(js!({"role": "user", "content": content}));
        // (`tool_choice`: the operator's own tool servers are not run for a caller of this one)
        let mut body = js!({"model": place.name, "messages": messages, "max_tokens": most, "stream": true, "tool_choice": "none"});
        match think {
            true => body["thinking_token_budget"] = js!((most / 2).max(1)),
            false => body["chat_template_kwargs"] = js!({"enable_thinking": false}),
        }
        let s = self.conn(place.role, place.port)?;
        let same = crate::os::another(&s).map_err(|e| e.to_string())?;
        let (made, begun) = (AtomicUsize::new(0), Instant::now());
        let now = || match made.load(Ordering::Relaxed) {
            0 if !place.loaded => format!("{} is loading or reads the prompt, {} s", place.name, begun.elapsed().as_secs()),
            0 => format!("{} reads the prompt, {} s", place.name, begun.elapsed().as_secs()),
            n => format!("{} has written {n} bytes", place.name),
        };
        let (mut answer, mut over) = (String::new(), false);
        let got = call.over(&same, &now, || {
            service::chat_stream(s, place.port, self.query(place.role), &body.to_string(), self.asker.key.as_deref(), &mut |part, t| {
                made.fetch_add(t.len(), Ordering::Relaxed);
                if part == Part::Content && !over {
                    answer.push_str(t);
                    if answer.len() > REPLY_MOST {
                        over = true;
                        let _ = same.shutdown(Shutdown::Both);
                    }
                }
            })
        });
        if over {
            return Err(format!("the answer is longer than {REPLY_MOST} bytes: ask for less, or give max_tokens"));
        }
        let end = got.map_err(|e| refused(&e))?;
        match (answer.trim().is_empty(), end.length) {
            (true, true) => {
                Err(format!("the model thought for all of its {most} tokens and gave no answer: a larger max_tokens, or think: false, leaves room for one"))
            }
            (_, true) => Ok(vec![answer, format!("(cut at max_tokens, {most})")]),
            _ => Ok(vec![answer]),
        }
    }

    /// What follows a route so that the service answers with a model that is in memory, or not at all.
    fn query(&self, role: Role) -> &'static str {
        if role == Role::Service && !self.manage {
            "?autoload=false"
        } else {
            ""
        }
    }

    fn embed(&self, args: &Value, call: &Call) -> Given {
        fields(args, &["texts", "model", "dimensions"])?;
        let texts: Option<Vec<&str>> = args.get("texts").and_then(Value::as_array).map(|a| a.iter().map(Value::as_str).collect::<Option<_>>()).unwrap_or(None);
        let texts = texts.filter(|t| (1..=EMBED_MOST).contains(&t.len())).ok_or_else(|| format!("texts: it is a list of 1 to {EMBED_MOST} strings"))?;
        if texts.iter().any(|t| t.is_empty()) || texts.iter().map(|t| t.len()).sum::<usize>() > TEXT_MOST {
            return Err(format!("texts: none of them is empty, and together they are at most {TEXT_MOST} bytes"));
        }
        let place = self.place(named(args)?, &["embedding"])?;
        let mut body = js!({"model": place.name, "input": texts, "encoding_format": "float"});
        if let Some(n) = whole(args, "dimensions", 65_536)? {
            body["dimensions"] = js!(n);
        }
        let now = || format!("{} reads the texts", place.name);
        let path = format!("/v1/embeddings{}", self.query(place.role));
        let v = self.post(place.role, place.port, &path, &body.to_string(), false, call, &now)?;
        let vectors: Vec<&serde_json::Value> = v["data"].as_array().into_iter().flatten().map(|d| &d["embedding"]).collect();
        if vectors.len() != texts.len() {
            return Err(format!("{} vectors came back for {} texts", vectors.len(), texts.len()));
        }
        let out = js!({"model": place.name, "dimensions": vectors[0].as_array().map_or(0, Vec::len), "embeddings": vectors}).to_string();
        if out.len() > RESULT_MOST {
            return Err(format!("the vectors are more than {RESULT_MOST} bytes: give fewer texts at a time, or dimensions"));
        }
        Ok(vec![out])
    }

    fn plan(&self, args: &Value, call: &Call) -> Given {
        fields(args, &["model", "context", "users"])?;
        let (model, context, users) = (needed(args)?, whole(args, "context", 1 << 24)?, whole(args, "users", 4096)?);
        // (a model that is here alone: a plan of another would ask the Hub for its files' sizes)
        let spec = self.spec(model, &(self.here)()).map_err(|why| format!("{why}\nIts plan before a download, in a terminal: glyd fit {model}"))?;
        (self.fit)(&Fit { model: &spec.arg, context, users }, call).map(|t| vec![t])
    }

    fn start(&self, args: &Value, call: &Call) -> Given {
        fields(args, &["model"])?;
        let model = needed(args)?;
        let (port, name) = self.managed(model)?;
        let begun = Instant::now();
        let now = || format!("{name} is loading, {} s", begun.elapsed().as_secs());
        self.post(Role::Service, port, "/v1/glyd/load", &js!({"model": name}).to_string(), true, call, &now)?;
        Ok(vec![js!({"model": name, "loaded": true, "seconds": begun.elapsed().as_secs()}).to_string()])
    }

    fn stop(&self, args: &Value, call: &Call) -> Given {
        fields(args, &["model"])?;
        let model = needed(args)?;
        let (port, name) = self.managed(model)?;
        // (as `glyd stop` asks: the name it is listed by, and the model it stands for)
        let full = self.full(&name).unwrap_or_else(|| name.clone());
        let body = js!({"model": full, "name": name}).to_string();
        let v = self.post(Role::Service, port, "/v1/glyd/unload", &body, true, call, &|| format!("{name} is unloading"))?;
        match v["unloaded"].as_u64() {
            Some(n) if n > 0 => Ok(vec![js!({"model": name, "unloaded": true}).to_string()]),
            _ => Err(format!("the background service unloaded nothing: {name} is not in its memory, or it is answering a request. A model of a glyd serve is stopped where that was started")),
        }
    }

    /// The service's port and its name for `model`, for a request that loads or unloads it.
    fn managed(&self, model: &str) -> Result<(u16, String), String> {
        let port = self.service.ok_or("the background service is not used here (GLYD_SERVICE=0)")?;
        drop(self.conn(Role::Service, port)?);
        let mut notes = Vec::new();
        let (_, list) = self.service_list(&mut notes).ok_or_else(|| notes.join("\n"))?;
        Ok((port, self.on_service(&list, model)?))
    }
}

/// The words of a server that refused a request, with what to do where it wants its key.
fn refused(e: &str) -> String {
    let key = if e.contains("answered 401") { ". Set GLYD_API_KEY to its key in the environment that glyd mcp is started with" } else { "" };
    format!("{}{key}", e.chars().take(2000).collect::<String>())
}

/// The names that lead from `folder` (in full, as `canonicalize` writes it) to `path`, read from its words alone: no file is looked at. `path` is written from the
/// folder, or in full with the folder's own beginning. None: any other path.
fn inside<'a>(folder: &Path, path: &'a str) -> Option<Vec<&'a str>> {
    // (on Windows a folder is written `C:\in` or `\\?\C:\in`, a share in two ways as well, and in capitals or not)
    let same = |own: Component, given: Component| match (own, given) {
        (Component::Prefix(a), Component::Prefix(b)) => match (a.kind(), b.kind()) {
            (Prefix::Disk(a) | Prefix::VerbatimDisk(a), Prefix::Disk(b) | Prefix::VerbatimDisk(b)) => a.eq_ignore_ascii_case(&b),
            (Prefix::UNC(a, x) | Prefix::VerbatimUNC(a, x), Prefix::UNC(b, y) | Prefix::VerbatimUNC(b, y)) => {
                a.eq_ignore_ascii_case(b) && x.eq_ignore_ascii_case(y)
            }
            _ => false,
        },
        (Component::RootDir, Component::RootDir) => true,
        (Component::Normal(a), Component::Normal(b)) => a == b || (cfg!(windows) && a.eq_ignore_ascii_case(b)),
        _ => false,
    };
    let mut parts = Path::new(path).components().peekable();
    let whole = matches!(parts.peek(), Some(Component::Prefix(_) | Component::RootDir));
    if whole && !folder.components().all(|own| parts.next().is_some_and(|given| same(own, given))) {
        return None;
    }
    let mut names = Vec::new();
    for part in parts {
        match part {
            Component::Normal(n) => {
                // (a name is one name: no drive, stream or separator within it)
                let n = n.to_str().filter(|n| !cfg!(windows) || !n.contains([':', '/', '\\']))?;
                names.push(n);
            }
            Component::CurDir if !whole => {}
            _ => return None,
        }
    }
    (!names.is_empty()).then_some(names)
}

/// The image file `path` as a `data:` address: a PNG or JPEG in `folder` or in one below it (`inside`), reached through no link.
fn image(folder: &Path, path: &str) -> Result<String, String> {
    // (one answer for a file that is not there and one that is elsewhere)
    let no = || format!("image: no such file in {}", folder.display());
    let mut at = folder.to_path_buf();
    for name in inside(folder, path).ok_or_else(no)? {
        at.push(name);
        // (what the name itself is: a link is not followed)
        if at.symlink_metadata().map_or(true, |m| m.file_type().is_symlink()) {
            return Err(no());
        }
    }
    let full = at.canonicalize().map_err(|_| no())?;
    if !full.starts_with(folder) || !full.is_file() {
        return Err(no());
    }
    let mut bytes = Vec::new();
    let f = std::fs::File::open(&full).map_err(|_| no())?;
    f.take(IMAGE_MOST + 1).read_to_end(&mut bytes).map_err(|e| format!("image: {e}"))?;
    if bytes.len() as u64 > IMAGE_MOST {
        return Err(format!("image: the file is over {} MiB", IMAGE_MOST >> 20));
    }
    let kind = match () {
        _ if bytes.starts_with(b"\x89PNG\r\n\x1a\n") => "png",
        _ if bytes.starts_with(b"\xff\xd8\xff") => "jpeg",
        _ => return Err("image: the file is not a PNG or a JPEG".to_string()),
    };
    Ok(format!("data:image/{kind};base64,{}", code::base64(&bytes)))
}

/// `glyd fit` run for a plan as a program of its own, ended with the call. It asks nothing of the network and measures nothing on the GPU.
fn fit_here(f: &Fit, call: &Call) -> Result<String, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut c = crate::ops::beside(exe);
    c.args(["fit", f.model, "--json", "--offline"]);
    for (flag, n) in [("--context", f.context), ("--users", f.users)] {
        c.args(n.map(|n| [flag.to_string(), n.to_string()]).into_iter().flatten());
    }
    // (a name is not taken for a folder of the place this was started in)
    let cache = crate::hub::hub_cache();
    if cache.is_dir() {
        c.current_dir(cache);
    }
    c.env("GLYD_SERVICE", "0").env("GLYD_NO_PROBE", "1").env("HF_HUB_OFFLINE", "1");
    let piped = std::process::Stdio::piped;
    let mut child = c.stdin(std::process::Stdio::null()).stdout(piped()).stderr(piped()).spawn().map_err(|e| format!("glyd fit: {e}"))?;
    let (out, errors) = (child.stdout.take(), child.stderr.take());
    let read = |r: Option<Box<dyn Read + Send>>| {
        std::thread::spawn(move || {
            let mut b = Vec::new();
            if let Some(mut r) = r {
                let _ = r.by_ref().take(RESULT_MOST as u64 / 4).read_to_end(&mut b);
                // (what is past the bound is read and let go, so that the program can end)
                let _ = std::io::copy(&mut r, &mut std::io::sink());
            }
            String::from_utf8_lossy(&b).into_owned()
        })
    };
    let (out, errors) = (read(out.map(|o| Box::new(o) as _)), read(errors.map(|o| Box::new(o) as _)));
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if call.on() => std::thread::sleep(TICK),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(call.ended());
            }
        }
    };
    let (out, errors) = (out.join().unwrap_or_default(), errors.join().unwrap_or_default());
    plan_of(&out, &errors, status.success())
}

/// What `glyd fit` said: its plan with whether the model loads so, and why not. Err: there is no plan, in its words.
fn plan_of(out: &str, errors: &str, loads: bool) -> Result<String, String> {
    let line = out.lines().rev().find(|l| l.trim_start().starts_with('{'));
    let why: String = errors.trim().chars().take(4000).collect();
    match line.and_then(|l| serde_json::from_str::<serde_json::Value>(l).ok()) {
        Some(plan) if loads => Ok(js!({"loads": true, "plan": plan}).to_string()),
        Some(plan) => Ok(js!({"loads": false, "why": why, "plan": plan}).to_string()),
        None if why.is_empty() => Err("glyd fit gave no plan".to_string()),
        None => Err(why),
    }
}

// ---- the session ------------------------------------------------------------------------------------------------------------------------------------------

/// Where the messages go, and the calls that run, under one lock: nothing follows on a call once it is cancelled.
struct Out<W> {
    to: W,
    calls: HashMap<String, Arc<AtomicBool>>,
}

impl<W: Write> Out<W> {
    /// Whether it was written.
    fn send(&mut self, m: &str) -> bool {
        self.to.write_all(m.as_bytes()).and_then(|_| self.to.write_all(b"\n")).and_then(|_| self.to.flush()).is_ok()
    }
}

struct Session<W> {
    host: Host,
    tools: Value,
    out: Mutex<Out<W>>,
    /// The calls that run, those among them that are cancelled and have not ended yet.
    busy: AtomicUsize,
    /// The client began with `initialize`.
    begun: AtomicBool,
}

type Fail = (i32, String, Option<Value>);

fn fail(code: i32, words: &str) -> Fail {
    (code, words.to_string(), None)
}

fn server_info() -> Value {
    obj(vec![("name", Value::from("glyd")), ("title", Value::from("Glyd")), ("version", Value::from(env!("CARGO_PKG_VERSION")))])
}

fn capabilities() -> Value {
    obj(vec![("tools", Value::Object(Vec::new()))])
}

/// `r` as an answer of the version whose requests stand alone: it says that it is whole and who gives it, and with `keeps` how long it holds.
fn modern(r: Value, keeps: bool) -> Value {
    let mut o = match r {
        Value::Object(o) => o,
        r => return r,
    };
    o.insert(0, ("resultType".to_string(), Value::from("complete")));
    if keeps {
        o.push(("ttlMs".to_string(), Value::from(KEEP_MS)));
        o.push(("cacheScope".to_string(), Value::from("private")));
    }
    o.push(("_meta".to_string(), obj(vec![(META_SERVER, server_info())])));
    Value::Object(o)
}

/// Whether `v` can be a request's id: a string, or a whole number.
fn is_id(v: &Value) -> bool {
    match v {
        Value::String(s) => s.len() <= ID_MOST,
        Value::Number(n) => n.len() <= ID_MOST && n.strip_prefix('-').unwrap_or(n).bytes().all(|b| b.is_ascii_digit()),
        _ => false,
    }
}

impl<W: Write + Send + 'static> Session<W> {
    fn new(host: Host, to: W) -> Arc<Session<W>> {
        let tools = tools(&host);
        Arc::new(Session { host, tools, out: Mutex::new(Out { to, calls: HashMap::new() }), busy: AtomicUsize::new(0), begun: AtomicBool::new(false) })
    }

    fn answer(&self, id: Option<&Value>, r: Result<Value, Fail>) {
        held(&self.out).send(&reply(id, r));
    }

    /// One line of the input. None: a line past the bound.
    fn line(self: &Arc<Self>, line: Option<&[u8]>) {
        let Some(line) = line else {
            return self.answer(None, Err(fail(-32600, &format!("a message of more than {ANSWER_MOST} bytes"))));
        };
        if line.iter().all(u8::is_ascii_whitespace) {
            return;
        }
        match std::str::from_utf8(line).ok().and_then(|l| json::parse(l).ok()) {
            None => self.answer(None, Err(fail(-32700, "a line that is not JSON"))),
            // (several messages in one, as the version 2025-03-26 allowed: each is answered by itself)
            Some(Value::Array(all)) if !all.is_empty() => all.iter().for_each(|m| self.message(m)),
            Some(m) => self.message(&m),
        }
    }

    fn message(self: &Arc<Self>, m: &Value) {
        let id = m.get("id");
        let known = id.filter(|i| is_id(i));
        let method = m.get("method").and_then(Value::as_str);
        if m.get("jsonrpc").and_then(Value::as_str) != Some("2.0") || (id.is_some() && known.is_none()) {
            return self.answer(known, Err(fail(-32600, "not a message of JSON-RPC 2.0 with a string or a whole number as its id")));
        }
        let none = Value::Object(Vec::new());
        let params = m.get("params").unwrap_or(&none);
        match (method, known) {
            (Some("notifications/cancelled"), None) => {
                if let Some(which) = params.get("requestId") {
                    if let Some(stop) = held(&self.out).calls.remove(&json::to_compact(which)) {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            }
            (Some(_), None) => {}
            (Some(method), Some(id)) => {
                if let Some(r) = self.request(id, method, params).transpose() {
                    self.answer(Some(id), r);
                }
            }
            // (an answer to a request: none was made)
            (None, _) if m.get("result").is_some() || m.get("error").is_some() => {}
            (None, id) => self.answer(id, Err(fail(-32600, "a message with no method"))),
        }
    }

    /// The answer to a request. None: a call that was started, which answers when it ends.
    fn request(self: &Arc<Self>, id: &Value, method: &str, params: &Value) -> Result<Option<Value>, Fail> {
        if !matches!(params, Value::Object(_)) {
            return Err(fail(-32602, "params: it is an object"));
        }
        if method == "initialize" {
            let asked = params.get("protocolVersion").and_then(Value::as_str).ok_or_else(|| fail(-32602, "initialize: protocolVersion is needed"))?;
            self.begun.store(true, Ordering::Relaxed);
            let version = LEGACY.into_iter().find(|v| *v == asked).unwrap_or(LEGACY[0]);
            return Ok(Some(obj(vec![
                ("protocolVersion", Value::from(version)),
                ("capabilities", capabilities()),
                ("serverInfo", server_info()),
                ("instructions", Value::from(INSTRUCTIONS)),
            ])));
        }
        let meta = params.get("_meta");
        let alone = match meta.and_then(|m| m.get(META_VERSION)) {
            Some(v) if v.as_str() != Some(MODERN) => {
                let supported = Value::Array(vec![Value::from(MODERN)]);
                return Err((
                    -32022,
                    "the protocol's version is not one this server speaks".to_string(),
                    Some(obj(vec![("supported", supported), ("requested", v.clone())])),
                ));
            }
            Some(_) if !meta.and_then(|m| m.get(META_CLIENT)).is_some_and(|c| matches!(c, Value::Object(_))) => {
                return Err(fail(-32602, &format!("_meta: {META_CLIENT} is needed")));
            }
            Some(_) => true,
            None if !self.begun.load(Ordering::Relaxed) && method != "ping" => {
                return Err(fail(-32602, &format!("_meta: {META_VERSION} is needed, or initialize before this request")));
            }
            None => false,
        };
        let whole = |r: Value, keeps: bool| Ok(Some(if alone { modern(r, keeps) } else { r }));
        match method {
            "server/discover" if alone => whole(
                obj(vec![
                    ("supportedVersions", Value::Array(vec![Value::from(MODERN)])),
                    ("capabilities", capabilities()),
                    ("instructions", Value::from(INSTRUCTIONS)),
                ]),
                true,
            ),
            "ping" if !alone => whole(Value::Object(Vec::new()), false),
            "tools/list" if params.get("cursor").is_some_and(|c| *c != Value::Null) => Err(fail(-32602, "cursor: the list has one page")),
            "tools/list" => whole(obj(vec![("tools", self.tools.clone())]), true),
            "tools/call" => self.call(id, params, alone).map(|_| None),
            m => Err(fail(-32601, &format!("{}: not a method of this server", shown(m)))),
        }
    }

    /// A tool's call begun on a thread of its own.
    fn call(self: &Arc<Self>, id: &Value, params: &Value, alone: bool) -> Result<(), Fail> {
        let name = params.get("name").and_then(Value::as_str).ok_or_else(|| fail(-32602, "name: the tool's name is needed"))?;
        let time = self.host.time(name).ok_or_else(|| fail(-32602, &format!("{}: not a tool of this server", shown(name))))?;
        let args = match params.get("arguments") {
            None => Value::Object(Vec::new()),
            Some(a @ Value::Object(_)) => a.clone(),
            Some(_) => return Err(fail(-32602, "arguments: it is an object")),
        };
        let token = params.get("_meta").and_then(|m| m.get("progressToken")).filter(|t| is_id(t)).cloned();
        let (key, stop) = (json::to_compact(id), Arc::new(AtomicBool::new(false)));
        {
            let mut out = held(&self.out);
            if out.calls.contains_key(&key) {
                // (said with no id: an answer with it would be taken for the first call's)
                out.send(&reply(None, Err(fail(-32600, "a request with the id of one that still runs"))));
                return Ok(());
            }
            if self.busy.load(Ordering::Relaxed) >= CALLS_MOST {
                return Err(fail(-32603, &format!("{CALLS_MOST} calls run already: try again when one has ended")));
            }
            self.busy.fetch_add(1, Ordering::Relaxed);
            out.calls.insert(key.clone(), stop.clone());
        }
        let (me, name, id) = (self.clone(), name.to_string(), id.clone());
        std::thread::spawn(move || {
            let told = AtomicUsize::new(0);
            let tell = |words: &str| {
                let Some(token) = &token else { return };
                let n = told.fetch_add(1, Ordering::Relaxed) as u64 + 1;
                let m = message(
                    None,
                    "notifications/progress",
                    obj(vec![("progressToken", token.clone()), ("progress", Value::from(n)), ("message", Value::from(words))]),
                );
                let mut out = held(&me.out);
                if out.calls.contains_key(&key) && !stop.load(Ordering::Relaxed) {
                    out.send(&m);
                }
            };
            let call = Call { stop: stop.clone(), until: Instant::now() + time, tell: token.is_some().then_some(&tell) };
            let work = std::panic::AssertUnwindSafe(|| me.host.run(&name, &args, &call));
            let r = std::panic::catch_unwind(work).unwrap_or_else(|_| Err("the tool failed: glyd mcp's standard error has why".to_string()));
            let bad = r.is_err();
            let part = |t: &String| obj(vec![("type", Value::from("text")), ("text", Value::from(t.as_str()))]);
            let content = Value::Array(r.unwrap_or_else(|e| vec![e]).iter().map(part).collect());
            let r = obj(vec![("content", content), ("isError", Value::Bool(bad))]);
            let m = reply(Some(&id), Ok(if alone { modern(r, false) } else { r }));
            {
                let mut out = held(&me.out);
                // (a cancelled call was taken out, and its id may be another's by now)
                if !stop.load(Ordering::Relaxed) && out.calls.remove(&key).is_some() {
                    out.send(&m);
                }
            }
            me.busy.fetch_sub(1, Ordering::Relaxed);
        });
        Ok(())
    }

    /// Every call that runs told to end, and waited for a moment.
    fn leave(&self) {
        for (_, stop) in held(&self.out).calls.drain() {
            stop.store(true, Ordering::Relaxed);
        }
        let until = Instant::now() + LEAVE;
        while self.busy.load(Ordering::Relaxed) > 0 && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// The messages of `input` answered on `to`, to the input's end; `ended` is called there, before the calls that still run are told to end.
fn run_on<W: Write + Send + 'static>(input: impl Read, to: W, host: Host, ended: impl FnOnce()) {
    let s = Session::new(host, to);
    lines(input, |l| s.line(l));
    ended();
    s.leave();
}

/// The standard output for the protocol alone: a handle of its own, and what else is printed by this program goes to the standard error.
fn own_output() -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::os::fd::AsFd;
        extern "C" {
            fn dup2(from: i32, to: i32) -> i32;
        }
        let own = std::io::stdout().as_fd().try_clone_to_owned()?;
        // SAFETY: dup2 takes two numbers of open files, which std holds open for the whole run of a program, and touches no memory.
        match unsafe { dup2(2, 1) } {
            1 => Ok(std::fs::File::from(own)),
            _ => Err(std::io::Error::last_os_error()),
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::AsHandle;
        extern "system" {
            fn GetStdHandle(which: u32) -> *mut std::ffi::c_void;
            fn SetStdHandle(which: u32, handle: *mut std::ffi::c_void) -> i32;
        }
        const OUTPUT: u32 = -11i32 as u32;
        const ERROR: u32 = -12i32 as u32;
        let own = std::io::stdout().as_handle().try_clone_to_owned()?;
        // SAFETY: the two calls read and set this process's own table of standard handles; the handle set is the one it holds for its standard error.
        match unsafe { SetStdHandle(OUTPUT, GetStdHandle(ERROR)) } {
            0 => Err(std::io::Error::last_os_error()),
            _ => Ok(std::fs::File::from(own)),
        }
    }
    #[cfg(not(any(unix, windows)))]
    Err(std::io::Error::from(std::io::ErrorKind::Unsupported))
}

/// This computer, as the command's flags and the environment have it.
fn host_of(a: &Args) -> Result<Host, String> {
    if let Some(w) = a.pos.get(1) {
        return Err(format!("{w}: it takes no words, only flags (glyd help mcp)"));
    }
    let images = match a.flag("images") {
        None => None,
        Some(f) => {
            let full = Path::new(f).canonicalize().ok().filter(|p| !f.is_empty() && p.is_dir());
            Some(full.ok_or_else(|| format!("--images {f}: not a folder"))?)
        }
    };
    let service = match std::env::var("GLYD_SERVICE").as_deref() {
        Ok("0") => None,
        _ => Some(service::port_of(a)?),
    };
    let first = crate::connect::DEFAULT_PORT;
    Ok(Host {
        asker: Asker { secret: service::ensure_secret()?, key: service::api_key(), least: 0 },
        ports: (first..=first + 20).collect(),
        service,
        images,
        manage: a.has("allow-start"),
        manifest: Manifest::load(),
        here: Box::new(|| {
            // (an adapter is no model by itself)
            let cache = crate::hub::hub_cache();
            let mut all = crate::others::with_them(models::scan(&cache, &Manifest::load()));
            all.retain(|l| l.part.is_none() && models::adapter_base(&cache.join(models::dir_of_repo(&l.repo))).is_none());
            all
        }),
        fit: Box::new(fit_here),
    })
}

/// `glyd mcp [--images FOLDER] [--allow-start] [--port N]`: the tool server on this program's standard input and output, to the input's end.
pub fn cmd(a: &Args) -> i32 {
    let made = host_of(a).and_then(|h| Ok((h, own_output().map_err(|e| format!("the standard output: {e}"))?)));
    let (host, out) = match made {
        Ok(both) => both,
        Err(e) => {
            eprintln!("glyd mcp: {e}");
            return 1;
        }
    };
    if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
        eprintln!("glyd mcp: a tool server for a coding agent or a desktop app, which starts it itself (glyd help mcp). It reads messages of the Model Context Protocol here; Ctrl-D ends it.");
    }
    // (a client that has gone and reads nothing more does not hold this program: a write to it may never end)
    run_on(std::io::stdin(), out, host, || {
        std::thread::spawn(|| {
            std::thread::sleep(LEAVE * 2);
            std::process::exit(0);
        });
    });
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{channel, Receiver, Sender};

    const SECRET: &str = "mine";
    const NAME: &str = "ORG/Small-1B";

    /// What a test writes to the tool server, as it comes.
    struct Feed(Receiver<Vec<u8>>, Vec<u8>);

    impl Read for Feed {
        fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
            if self.1.is_empty() {
                self.1 = self.0.recv().unwrap_or_default();
            }
            let n = self.1.len().min(b.len());
            b[..n].copy_from_slice(&self.1[..n]);
            self.1.drain(..n);
            Ok(n)
        }
    }

    /// What it writes, a line at a time: each is a message, or the test fails.
    struct Told(Sender<Value>, Vec<u8>);

    impl Write for Told {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.1.extend_from_slice(b);
            while let Some(i) = self.1.iter().position(|c| *c == b'\n') {
                let line: Vec<u8> = self.1.drain(..=i).collect();
                let v = json::parse(std::str::from_utf8(&line).unwrap()).expect("a line that is not JSON");
                assert_eq!(v.get("jsonrpc").and_then(Value::as_str), Some("2.0"));
                let _ = self.0.send(v);
            }
            Ok(b.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    struct Client {
        to: Option<Sender<Vec<u8>>>,
        from: Receiver<Value>,
        run: Option<std::thread::JoinHandle<()>>,
    }

    impl Client {
        fn of(host: Host) -> Client {
            let (to, feed) = channel();
            let (told, from) = channel();
            let run = std::thread::spawn(move || run_on(Feed(feed, Vec::new()), Told(told, Vec::new()), host, || {}));
            Client { to: Some(to), from, run: Some(run) }
        }

        /// One that has said `initialize`.
        fn begun(host: Host) -> Client {
            let c = Client::of(host);
            let v = c.ask(r#"{"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{}}}"#);
            assert_eq!(at(&v, &["result", "protocolVersion"]).as_str(), Some("2025-06-18"));
            c.send(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#);
            c
        }

        fn send(&self, m: &str) {
            self.to.as_ref().unwrap().send(format!("{m}\n").into_bytes()).unwrap();
        }

        fn next(&self) -> Value {
            self.from.recv_timeout(Duration::from_secs(20)).expect("no message came")
        }

        fn ask(&self, m: &str) -> Value {
            self.send(m);
            self.next()
        }

        /// A tool called: its text, and whether that is an error.
        fn call(&self, tool: &str, args: &str) -> (String, bool) {
            let v = self.ask(&format!(r#"{{"jsonrpc":"2.0","id":"c","method":"tools/call","params":{{"name":"{tool}","arguments":{args}}}}}"#));
            let r = at(&v, &["result"]);
            let parts: Vec<&str> = r.get("content").unwrap().as_array().unwrap().iter().map(|p| p.get("text").unwrap().as_str().unwrap()).collect();
            (parts.join("\n"), r.get("isError").unwrap().as_bool().unwrap())
        }

        /// The input closed: it ends, and nothing more was written.
        fn close(mut self) {
            drop(self.to.take());
            self.run.take().unwrap().join().unwrap();
            assert!(self.from.try_recv().is_err());
        }
    }

    fn at<'a>(v: &'a Value, path: &[&str]) -> &'a Value {
        path.iter().fold(v, |v, k| v.get(k).unwrap_or_else(|| panic!("no {k} in {}", json::to_compact(v))))
    }

    fn code(v: &Value) -> i64 {
        at(v, &["error", "code"]).as_i64().unwrap()
    }

    /// A stand-in for this account's `glyd serve` or background service (`role`), whose model can do `can`. Its port, and the requests it was sent. A prompt that
    /// says "slow" is not answered for a minute.
    fn server(role: Role, can: &'static [&'static str]) -> (u16, Arc<Mutex<Vec<String>>>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let all = seen.clone();
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let all = all.clone();
                std::thread::spawn(move || loop {
                    let (mut got, mut b) = (Vec::new(), [0u8; 4096]);
                    let head = loop {
                        match s.read(&mut b) {
                            Ok(n) if n > 0 => got.extend_from_slice(&b[..n]),
                            _ => return,
                        }
                        if let Some(i) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&got[..i]).into_owned();
                            let n: usize = head.lines().find_map(|l| l.strip_prefix("Content-Length: ")).map_or(0, |n| n.parse().unwrap());
                            while got.len() < i + 4 + n {
                                match s.read(&mut b) {
                                    Ok(k) if k > 0 => got.extend_from_slice(&b[..k]),
                                    _ => return,
                                }
                            }
                            break head;
                        }
                    };
                    let whole = String::from_utf8_lossy(&got).into_owned();
                    let path = head.split(' ').nth(1).unwrap();
                    if let Some(c) = path.strip_prefix("/health?challenge=").and_then(|q| q.split('&').next()) {
                        let b = js!({"proof": service::proof_of(role, SECRET, "127.0.0.1".parse().unwrap(), port, c)}).to_string();
                        let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{b}", b.len()).as_bytes());
                        continue;
                    }
                    all.lock().unwrap().push(whole.clone());
                    let b = match path.split('?').next().unwrap() {
                        "/v1/models" => js!({"data": [{"id": NAME, "status": "loaded"}]}).to_string(),
                        "/v1/glyd/info" => js!({"level": {"effective": "wren"}, "limits": {"context_tokens": 8192}, "capabilities": can}).to_string(),
                        "/v1/chat/completions" if whole.contains("slow") => {
                            std::thread::sleep(Duration::from_secs(60));
                            return;
                        }
                        "/v1/chat/completions" => {
                            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"hm\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".into()
                        }
                        "/v1/embeddings" => js!({"data": [{"embedding": [0.5, 1.0]}]}).to_string(),
                        "/v1/glyd/load" => js!({"loaded": true}).to_string(),
                        "/v1/glyd/unload" => js!({"unloaded": 1}).to_string(),
                        _ => "{}".to_string(),
                    };
                    let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes());
                    return;
                });
            }
        });
        (port, seen)
    }

    fn host(ports: Vec<u16>, service: Option<u16>) -> Host {
        Host {
            asker: Asker { secret: SECRET.into(), key: Some("k".into()), least: 0 },
            ports,
            service,
            images: None,
            manage: false,
            manifest: Manifest::load(),
            here: Box::new(|| vec![Local { repo: NAME.into(), bytes: 7, level: "penguin".into(), name: None, license: None, part: None, kept_by: None }]),
            fit: Box::new(|f, _| Ok(format!("{} {:?} {:?}", f.model, f.context, f.users))),
        }
    }

    fn names(v: &Value) -> Vec<&str> {
        at(v, &["result", "tools"]).as_array().unwrap().iter().map(|t| t.get("name").unwrap().as_str().unwrap()).collect()
    }

    #[test]
    fn a_client_begins_with_initialize_or_says_the_version_in_each_request() {
        // the earlier form: nothing but a ping before `initialize`, and an unknown version is answered with the newest of that form
        let c = Client::of(host(vec![], None));
        assert_eq!(code(&c.ask(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#)), -32602);
        assert!(c.ask(r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#).get("result").is_some());
        let v = c.ask(r#"{"jsonrpc":"2.0","id":"a","method":"initialize","params":{"protocolVersion":"1999-01-01","capabilities":{}}}"#);
        assert_eq!((at(&v, &["id"]).as_str(), at(&v, &["result", "protocolVersion"]).as_str()), (Some("a"), Some(LEGACY[0])));
        let v = c.ask(r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#);
        assert_eq!(names(&v), ["models", "ask", "embed", "plan"]);
        assert!(at(&v, &["result"]).get("resultType").is_none());
        for t in at(&v, &["result", "tools"]).as_array().unwrap() {
            assert_eq!(at(t, &["inputSchema", "type"]).as_str(), Some("object"));
            assert_eq!(at(t, &["annotations", "readOnlyHint"]).as_bool(), Some(true));
        }
        c.close();
        // the one whose requests stand alone
        let c = Client::of(host(vec![], None));
        let meta = |v: &str| format!(r#"{{"_meta":{{"{META_VERSION}":"{v}","{META_CLIENT}":{{}}}}}}"#);
        let ask = |method: &str, params: &str| c.ask(&format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{params}}}"#));
        let v = ask("server/discover", &meta(MODERN));
        assert_eq!(at(&v, &["result", "supportedVersions"]).as_array().unwrap(), [Value::from(MODERN)]);
        assert_eq!(at(&v, &["result", "_meta", META_SERVER, "name"]).as_str(), Some("glyd"));
        let v = ask("tools/list", &meta(MODERN));
        assert_eq!((at(&v, &["result", "resultType"]).as_str(), at(&v, &["result", "cacheScope"]).as_str()), (Some("complete"), Some("private")));
        let v = ask("tools/list", &meta("2099-01-01"));
        assert_eq!((code(&v), at(&v, &["error", "data", "requested"]).as_str()), (-32022, Some("2099-01-01")));
        assert_eq!(code(&ask("tools/list", &format!(r#"{{"_meta":{{"{META_VERSION}":"{MODERN}"}}}}"#))), -32602);
        c.close();
    }

    #[test]
    fn each_tool_does_its_work() {
        let (port, seen) = server(Role::Serve, &["completion"]);
        let c = Client::begun(host(vec![port], None));
        let (t, bad) = c.call("models", "{}");
        let v: serde_json::Value = serde_json::from_str(&t).unwrap();
        assert!(!bad && v["running"][0]["model"] == NAME && v["running"][0]["context"] == 8192 && v["on_this_computer"][0]["bytes"] == 7, "{t}");
        // the answer alone, without the thinking; the server is told to run no tool of its own
        assert_eq!(c.call("ask", r#"{"prompt":"Hi","system":"Be short"}"#), ("Hello".to_string(), false));
        let sent = seen.lock().unwrap().iter().find(|r| r.contains("/v1/chat/completions")).cloned().unwrap();
        assert!(sent.contains(r#""tool_choice":"none""#) && sent.contains("Be short") && sent.contains("Bearer k"), "{sent}");
        let (t, bad) = c.call("embed", r#"{"texts":["a"]}"#);
        assert!(bad && t.contains("no model that can do this is running"), "{t}");
        assert_eq!(c.call("plan", &format!(r#"{{"model":"{NAME}","context":4096}}"#)), (format!("{NAME} Some(4096) None"), false));
        // a model that is not here: the command that gets it, and nothing is fetched
        for tool in ["plan", "ask"] {
            let (t, bad) = c.call(tool, &format!(r#"{{"model":"ORG/Other"{}}}"#, if tool == "ask" { r#","prompt":"Hi""# } else { "" }));
            assert!(bad && t.contains("glyd pull ORG/Other"), "{t}");
        }
        c.close();
        let (port, _) = server(Role::Serve, &["embedding"]);
        let c = Client::begun(host(vec![port], None));
        let (t, bad) = c.call("embed", r#"{"texts":["a"]}"#);
        assert!(!bad && t.contains(r#""dimensions":2"#), "{t}");
        c.close();
    }

    #[test]
    fn a_model_is_started_and_stopped_only_where_the_operator_allows_it() {
        let (port, seen) = server(Role::Service, &["completion"]);
        let c = Client::begun(host(vec![], Some(port)));
        for tool in ["start", "stop"] {
            assert_eq!(
                code(&c.ask(&format!(r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{tool}","arguments":{{"model":"{NAME}"}}}}}}"#))),
                -32602
            );
        }
        // (and a question loads nothing)
        assert_eq!(c.call("ask", r#"{"prompt":"Hi"}"#).0, "Hello");
        assert!(seen.lock().unwrap().iter().any(|r| r.starts_with("POST /v1/chat/completions?autoload=false ")));
        c.close();
        let c = Client::begun(Host { manage: true, ..host(vec![], Some(port)) });
        let v = c.ask(r#"{"jsonrpc":"2.0","id":1,"method":"tools/list"}"#);
        assert_eq!(names(&v), ["models", "ask", "embed", "plan", "start", "stop"]);
        let hint = |i: usize, k: &str| at(&at(&v, &["result", "tools"]).as_array().unwrap()[i], &["annotations", k]).as_bool().unwrap();
        assert!(!hint(1, "readOnlyHint") && hint(3, "readOnlyHint") && !hint(4, "readOnlyHint") && !hint(4, "destructiveHint") && hint(5, "destructiveHint"));
        for (tool, says) in [("start", r#""loaded":true"#), ("stop", r#""unloaded":true"#)] {
            let (t, bad) = c.call(tool, &format!(r#"{{"model":"{NAME}"}}"#));
            assert!(!bad && t.contains(says), "{t}");
        }
        assert!(seen.lock().unwrap().iter().any(|r| r.starts_with("POST /v1/glyd/unload ") && r.contains("X-Glyd-Auth: ")));
        c.close();
    }

    #[test]
    fn damaged_and_oversized_input_is_refused_and_the_session_goes_on() {
        let c = Client::begun(host(vec![], None));
        c.send("");
        let v = c.ask("{\"jsonrpc\":");
        assert!(code(&v) == -32700 && v.get("id").is_none());
        assert_eq!(code(&c.ask(&"[".repeat(5000))), -32700);
        assert_eq!(code(&c.ask(&"x".repeat(ANSWER_MOST + 2))), -32600);
        c.to.as_ref().unwrap().send(b"\xff\xfe\n".to_vec()).unwrap();
        assert_eq!(code(&c.next()), -32700);
        for m in [
            "[]",
            "1",
            r#"{"id":1,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":null,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":1.5,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":1}"#,
        ] {
            assert_eq!(code(&c.ask(m)), -32600, "{m}");
        }
        assert_eq!(code(&c.ask(r#"{"jsonrpc":"2.0","id":1,"method":"resources/list"}"#)), -32601);
        assert_eq!(code(&c.ask(r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"shell"}}"#)), -32602);
        // an argument that is wrong is told to the model that called
        let long = format!(r#"{{"prompt":"{}"}}"#, "a".repeat(TEXT_MOST + 1));
        for (tool, args, says) in [
            ("ask", "{}", "prompt: it is needed"),
            ("ask", long.as_str(), "more than"),
            ("ask", r#"{"prompt":"a","max_tokens":0}"#, "from 1 to"),
            ("ask", r#"{"prompt":"a","image":"/etc/hosts"}"#, "not an argument"),
            ("embed", r#"{"texts":[1]}"#, "a list of"),
            ("plan", r#"{"model":"--help"}"#, "a name"),
            ("plan", r#"{"model":"a; b"}"#, "a name"),
        ] {
            let (t, bad) = c.call(tool, args);
            assert!(bad && t.contains(says), "{tool}: {t}");
        }
        c.close();
    }

    #[test]
    fn a_cancelled_call_ends_and_nothing_follows() {
        let (port, _) = server(Role::Serve, &["completion"]);
        let c = Client::begun(host(vec![port], None));
        let ask = |id: u64| {
            format!(
                r#"{{"jsonrpc":"2.0","id":{id},"method":"tools/call","params":{{"name":"ask","arguments":{{"prompt":"slow"}},"_meta":{{"progressToken":"p"}}}}}}"#
            )
        };
        c.send(&ask(7));
        // it is told of while it waits, each time with more
        for n in 1..=2 {
            let v = c.next();
            assert_eq!((at(&v, &["params", "progressToken"]).as_str(), at(&v, &["params", "progress"]).as_u64()), (Some("p"), Some(n)));
        }
        let v = c.ask(&ask(7));
        assert!(code(&v) == -32600 && v.get("id").is_none());
        c.send(r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}"#);
        assert!(c.ask(r#"{"jsonrpc":"2.0","id":8,"method":"ping"}"#).get("result").is_some());
        assert!(c.from.recv_timeout(Duration::from_millis(1500)).is_err());
        // the end of the input ends a call too, at once
        c.send(&ask(9));
        std::thread::sleep(Duration::from_millis(300));
        let t = Instant::now();
        c.close();
        assert!(t.elapsed() < Duration::from_secs(10));
    }

    #[test]
    fn an_image_is_read_from_the_operators_folder_alone() {
        let top = std::env::temp_dir().join(format!("glyd-mcp-{}", std::process::id()));
        let folder = top.join("in");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("a.png"), b"\x89PNG\r\n\x1a\nxyz").unwrap();
        std::fs::write(folder.join("a.txt"), b"words").unwrap();
        std::fs::write(top.join("b.png"), b"\x89PNG\r\n\x1a\nxyz").unwrap();
        let folder = folder.canonicalize().unwrap();
        assert!(image(&folder, "a.png").unwrap().starts_with("data:image/png;base64,iVBORw0KGgp4eXo="));
        assert!(image(&folder, "a.txt").unwrap_err().contains("not a PNG"));
        let mut outside = vec!["../b.png".to_string(), top.join("b.png").to_string_lossy().into_owned(), "none.png".into(), ".".into()];
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(top.join("b.png"), folder.join("link.png")).unwrap();
            outside.push("link.png".into());
        }
        outside.retain(|p| !image(&folder, p).is_err_and(|e| e.contains("no such file")));
        let _ = std::fs::remove_dir_all(&top);
        assert!(outside.is_empty(), "{outside:?}");
    }

    #[cfg(unix)]
    #[test]
    fn a_path_is_judged_by_its_words() {
        let of = |p: &str| inside(Path::new("/srv/in"), p).map(|n| n.join("|"));
        for (path, names) in [("a.png", "a.png"), ("./b/a.png", "b|a.png"), ("/srv/in/b/a.png", "b|a.png"), ("..a.png", "..a.png")] {
            assert_eq!(of(path).as_deref(), Some(names), "{path}");
        }
        for path in ["", ".", "..", "../in/a.png", "b/../a.png", "/", "/srv/in", "/srv/inner/a.png", "/srv/in/../in/a.png", "//host/share/a.png", "/etc/hosts"]
        {
            assert_eq!(of(path), None, "{path}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_path_is_judged_by_its_words() {
        let of = |folder: &str, p: &str| inside(Path::new(folder), p).map(|n| n.join("|"));
        let disk = r"\\?\C:\srv\in";
        for path in ["a.png", r".\a.png", "./a.png", r"C:\srv\in\a.png", "c:/Srv/In/a.png", r"\\?\C:\srv\in\a.png"] {
            assert_eq!(of(disk, path).as_deref(), Some("a.png"), "{path}");
        }
        for path in [
            "",
            r"..\a.png",
            r"b\..\a.png",
            r"\a.png",
            "/a.png",
            "C:a.png",
            r"D:\srv\in\a.png",
            r"\\host\share\a.png",
            "//host/share/a.png",
            r"\\?\UNC\host\share\a.png",
            r"\\.\C:\srv\in\a.png",
            r"\\.\pipe\a",
            r"\\?\pipe\a",
            r"\\?\C:\srv\in\b/../a.png",
            r"b\D:a.png",
            "a.png:other",
        ] {
            assert_eq!(of(disk, path), None, "{path}");
        }
        let share = r"\\?\UNC\host\share\in";
        for path in ["a.png", r"\\host\share\in\a.png", r"\\?\UNC\Host\share\in\a.png"] {
            assert_eq!(of(share, path).as_deref(), Some("a.png"), "{path}");
        }
        for path in [r"\\other\share\in\a.png", r"\\host\other\in\a.png", r"C:\in\a.png"] {
            assert_eq!(of(share, path), None, "{path}");
        }
    }

    /// A caller's word for a model is a name: one that is also a file here is no more than a word.
    #[test]
    fn a_models_name_is_not_a_path() {
        let h = host(vec![], None);
        assert!(Path::new("Cargo.toml").exists());
        let why = |m: &str| h.spec(m, &(h.here)()).err().unwrap_or_default().replace(m, "NAME");
        assert_eq!(why("Cargo.toml"), why("Cargo.none"));
        assert_eq!(why("Z:x"), why("Cargo.none"));
        assert_eq!(h.full(NAME).as_deref(), Some(NAME));
    }

    #[test]
    fn what_a_plan_says_is_kept() {
        assert_eq!(plan_of("note\n{\"level\":\"wren\"}\n", "", true).unwrap(), r#"{"loads":true,"plan":{"level":"wren"}}"#);
        assert!(plan_of("{\"level\":null}", "too large", false).unwrap().contains(r#""why":"too large""#));
        assert_eq!(plan_of("", "unknown\n", false), Err("unknown".to_string()));
    }

    /// Not a test by itself: what the next one runs as a program, whose standard output it reads.
    #[test]
    fn a_program_that_prints_beside_the_protocol() {
        if std::env::var_os("GLYD_TEST_MCP_OUTPUT").is_none() {
            return;
        }
        let mut own = own_output().unwrap();
        writeln!(std::io::stdout(), "a stray line").unwrap();
        writeln!(own, "the protocol").unwrap();
        std::process::exit(0);
    }

    #[test]
    fn only_the_protocol_is_on_the_standard_output() {
        let mut c = std::process::Command::new(std::env::current_exe().unwrap());
        let name = "mcp::serve::tests::a_program_that_prints_beside_the_protocol";
        let o = c.args([name, "--exact", "--nocapture", "--test-threads=1"]).env("GLYD_TEST_MCP_OUTPUT", "1").output().unwrap();
        let (out, errors) = (String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        assert!(out.contains("the protocol") && !out.contains("a stray line") && errors.contains("a stray line"), "{out}\n{errors}");
    }
}
