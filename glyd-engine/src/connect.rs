//! `glyd connect [TOOL]`: what to give a program so that it talks to the Glyd server on this computer, with the server's real port and model where one runs. A program that takes a base URL (the OpenAI and Anthropic SDKs,
//! Claude Code, LangChain, aider), one that talks to Ollama (Open WebUI, Continue, the `ollama` libraries), a coding agent with a file of its own and a web UI in a container each get the lines that set them up, ready
//! to paste; nothing is written or changed, but with `--write`, which puts them into the tool's file (`files`). `--check` asks the server what the tool will ask it (`check`). The key is never printed or written: where the server has one (`GLYD_API_KEY` is set here), the lines
//! say `$GLYD_API_KEY`.

pub(crate) mod check;
pub mod files;
pub mod tools;

use crate::args::Args;
use crate::service::{read_answer_from, Held};
use std::io::Write;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};
use tools::{Model, There, TOOLS};

/// The client side of TLS that `--tls-ca` makes (none on WebAssembly, where nothing connects).
#[cfg(not(target_arch = "wasm32"))]
pub type TlsClient = std::sync::Arc<rustls::ClientConfig>;
#[cfg(target_arch = "wasm32")]
pub type TlsClient = ();

/// The port `glyd serve` listens on where it is not told another: 8000, or the next free one up to 8020 (`cli::listen`).
pub const DEFAULT_PORT: u16 = 8000;

/// Ollama's own port, where the background service listens (and `glyd serve --ollama-port` can): looked at after the ports `serve` moves through.
pub const OLLAMA_PORT: u16 = 11434;

/// The server that was found: where it listens, and the model it serves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found {
    pub host: String,
    pub port: u16,
    /// Found over TLS (`--tls-ca`): the file of the authority that signed the server's certificate, which the lines name for the programs to trust.
    pub tls_ca: Option<String>,
    pub model: String,
    /// The model's context window, where the server says it: the background service does of a model that is loaded.
    pub window: Option<usize>,
}

impl Found {
    /// The server's address as a URL.
    pub fn base(&self) -> String {
        format!("{}://{}:{}", if self.tls_ca.is_some() { "https" } else { "http" }, self.host, self.port)
    }

    /// The model's name, or the word that stands for one where no server was found.
    pub fn named(&self) -> &str {
        if self.model.is_empty() {
            "MODEL"
        } else {
            &self.model
        }
    }
}

/// The context below which a coding agent forgets its task: its instructions and tools alone are thousands of tokens.
pub(crate) const AGENT_WINDOW: usize = 32_768;

/// The tools that send an agent's instructions and tools with each request.
const AGENTS: &[&str] = &["anthropic", "continue", "opencode", "codex", "qwen-code", "kilo", "cline", "goose", "pi", "hermes"];

/// What is said of a server whose context is short for an agent: how to start it with more.
fn short_window(tool: &str, f: &Found) -> Option<String> {
    let w = f.window.filter(|w| *w < AGENT_WINDOW && AGENTS.contains(&tool))?;
    Some(format!(
        "the server has {w} tokens of context, and an agent needs at least {AGENT_WINDOW}: its instructions and tools take thousands before your first word. Start the server again with: glyd serve {} --context 65536",
        f.named()
    ))
}

/// A request's answer: (the status, the body).
fn get(addr: SocketAddr, host: &str, path: &str, key: Option<&str>, tls: Option<&TlsClient>) -> Option<(u16, String)> {
    ask(addr, host, path, None, key, tls, Duration::from_secs(3)).ok()
}

/// `get`, or a POST of the JSON `body`: the whole of it, from the request to the answer's last byte, takes `wait` at most, and an answer over `service::ANSWER_MOST` bytes is
/// none. Err: why there is no answer, in words.
fn ask(
    addr: SocketAddr,
    host: &str,
    path: &str,
    body: Option<&str>,
    key: Option<&str>,
    tls: Option<&TlsClient>,
    wait: Duration,
) -> Result<(u16, String), String> {
    ask_most(addr, host, path, body, key, tls, wait, crate::service::ANSWER_MOST)
}

#[allow(clippy::too_many_arguments)]
fn ask_most(
    addr: SocketAddr,
    host: &str,
    path: &str,
    body: Option<&str>,
    key: Option<&str>,
    tls: Option<&TlsClient>,
    wait: Duration,
    most: usize,
) -> Result<(u16, String), String> {
    let until = Instant::now() + wait;
    let s = TcpStream::connect_timeout(&addr, Duration::from_millis(400)).map_err(|e| e.to_string())?;
    let mut s = Held { s: &s, until };
    let auth = key.map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
    let req = match body {
        None => format!("GET {path} HTTP/1.1\r\nHost: {host}\r\n{auth}Connection: close\r\n\r\n"),
        Some(b) => format!(
            "POST {path} HTTP/1.1\r\nHost: {host}\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        ),
    };
    let answer = match tls {
        None => {
            s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
            read_answer_from(&mut s, until, most)
        }
        #[cfg(target_arch = "wasm32")]
        Some(()) => return Err("no TLS here".into()),
        #[cfg(not(target_arch = "wasm32"))]
        Some(cfg) => {
            // (the server's certificate checked against the authority given, for the name or address asked: never less)
            // (`host` is the Host header's `name:port`: the name alone, an IPv6 address out of its brackets)
            let bare = host.rsplit_once(':').map_or(host, |(h, _)| h).trim_start_matches('[').trim_end_matches(']');
            let name = rustls::pki_types::ServerName::try_from(bare.to_string()).map_err(|e| e.to_string())?;
            let mut t = rustls::StreamOwned::new(rustls::ClientConnection::new(cfg.clone(), name).map_err(|e| e.to_string())?, s);
            t.write_all(req.as_bytes()).and_then(|()| t.flush()).map_err(|e| e.to_string())?;
            // (a server that closes without TLS's close_notify still gave its whole answer: Connection: close)
            read_answer_from(&mut t, until, most)
        }
    };
    answer.map(|(status, body, _)| (status, body))
}

/// Whether what answers on `port` of this computer says it is a Glyd: by its list of models, or, where it has a key, by its refusal. Any program can say either.
pub(crate) fn says_it_is_glyd(port: u16) -> bool {
    let owner = |body: &str| Some(glyd_gpu::json::parse(body).ok()?.get("data")?.as_array()?.first()?.get("owned_by")?.as_str()? == "glyd");
    match get(SocketAddr::from(([127, 0, 0, 1], port)), &format!("127.0.0.1:{port}"), "/v1/models", None, None) {
        Some((200, body)) => owner(&body) == Some(true),
        Some((401, refusal)) => refusal.contains(KEY_REFUSAL),
        _ => false,
    }
}

/// The client side of TLS for `--tls-ca FILE`: the authorities in FILE (PEM) and no other, so a server is found over HTTPS only where its certificate is one
/// of theirs for the name asked. Err: why the file does not do, in words.
#[cfg(not(target_arch = "wasm32"))]
pub fn tls_client(file: &str) -> Result<TlsClient, String> {
    use rustls::pki_types::{pem::PemObject, CertificateDer};
    let mut roots = rustls::RootCertStore::empty();
    let certs: Vec<CertificateDer<'static>> =
        CertificateDer::pem_file_iter(file).and_then(|i| i.collect::<Result<_, _>>()).map_err(|e| format!("--tls-ca {file}: {e}"))?;
    for c in certs {
        roots.add(c).map_err(|e| format!("--tls-ca {file}: {e}"))?;
    }
    if roots.is_empty() {
        return Err(format!("--tls-ca {file}: no certificate in it (PEM)"));
    }
    let cfg = rustls::ClientConfig::builder_with_provider(crate::server::tls::provider())
        .with_safe_default_protocol_versions()
        .map_err(|e| e.to_string())?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(std::sync::Arc::new(cfg))
}

#[cfg(target_arch = "wasm32")]
pub fn tls_client(file: &str) -> Result<TlsClient, String> {
    Err(format!("--tls-ca {file}: no TLS here"))
}

/// What the server's refusal of a missing key says (`server::error_body`'s 401): the mark of a Glyd server among the programs on these ports.
pub(crate) const KEY_REFUSAL: &str = "the server's key is needed as";

/// Words that may hold what a server said, as one line of a terminal: no control character, white space of any kind as one space, 400 characters at most.
fn one_line(words: &str) -> String {
    // (nor a mark that has no width or turns the direction of what follows it)
    let hidden = |c: char| matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}');
    let line = crate::ui::clean(words).replace(hidden, "").split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(400) {
        Some((i, _)) => format!("{}...", &line[..i]),
        None => line,
    }
}

/// Whether `host` is this computer's own (the only place a key is sent).
fn is_loopback(host: &str) -> bool {
    ["127.0.0.1", "localhost", "::1", "[::1]"].contains(&host)
}

/// A model name that is safe to write into a shell line: letters, digits and `. _ : / - @ +` (a repo's or a path's name); else it is not used.
pub(crate) fn plain_name(s: &str) -> bool {
    !s.is_empty() && s.len() <= 200 && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._:/-@+".contains(&b))
}

/// The server on `host`: at `port`, or where none is given at the first of 8000 to 8020, then 11434, that answers as Glyd does (`/v1/models` with `owned_by` glyd). `None` where there is none. Each port is asked without
/// the key first, and the key goes only to a port whose refusal is a Glyd server's, on this computer's own address, and that proves this account's secret
/// (a `glyd serve` or the service; over TLS, its certificate): another program on these ports is never sent it.
pub fn find(host: &str, port: Option<u16>, key: Option<&str>) -> Option<Found> {
    find_with(host, port, key, None)
}

/// `find`, over TLS where `tls` is given (`--tls-ca`: its file and its client side), else plain HTTP.
pub fn find_with(host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>) -> Option<Found> {
    let mut withheld = Vec::new();
    let found = find_keyed(host, port, key, tls, &mut withheld);
    withheld.iter().for_each(|why| eprintln!("glyd: {why}; the key was not sent to it"));
    found.map(|(f, _)| f)
}

/// `find_with`, and whether the server refused to answer without its key and took this one: nothing else counts as asking for it.
/// `withheld`: why the key was not sent to a server that asked for it, each in a line's words.
fn find_keyed(host: &str, port: Option<u16>, key: Option<&str>, tls: Option<(&str, &TlsClient)>, withheld: &mut Vec<String>) -> Option<(Found, bool)> {
    let mut t = ports(port).into_iter().find_map(|p| at_port(host, p, key, tls, withheld))?;
    t.ask_windows(key, tls);
    Some((t.found, t.keyed))
}

/// The ports a server is looked for at: the one that is named, else those `glyd serve` moves through, then Ollama's and the one that the background service was given.
fn ports(named: Option<u16>) -> Vec<u16> {
    let given = || crate::service::port_of(&Args::from(vec!["service".to_string()])).ok();
    named.map_or_else(|| with_the_services(given()), |p| vec![p])
}

fn with_the_services(given: Option<u16>) -> Vec<u16> {
    let mut all: Vec<u16> = (DEFAULT_PORT..=DEFAULT_PORT + 20).chain([OLLAMA_PORT]).collect();
    all.extend(given.filter(|p| *p != 0 && !all.contains(p)).into_iter().collect::<Vec<_>>());
    all
}

/// The model of a server's list that a tool is given where nobody names one: the one that is loaded, or being loaded, else the default, else the one that the person worked on last in Glyd
/// Code (`last`), else the first.
fn the_one<'a>(list: &'a [serde_json::Value], last: Option<&str>) -> Option<&'a serde_json::Value> {
    let with = |status: &str| list.iter().find(|m| m["status"] == status);
    let worked_on = || list.iter().find(|m| last.is_some_and(|l| m["id"].as_str().is_some_and(|id| crate::code::same_model(l, id, None))));
    with("loaded").or_else(|| with("loading")).or_else(|| list.iter().find(|m| m["default"] == true)).or_else(worked_on).or(list.first())
}

/// The Glyd server at `port` of `host`, by its list of models.
fn at_port(host: &str, port: u16, key: Option<&str>, tls: Option<(&str, &TlsClient)>, withheld: &mut Vec<String>) -> Option<There> {
    let cfg = tls.map(|t| t.1);
    let addr = (host, port).to_socket_addrs().ok()?.next()?;
    let at = format!("{host}:{port}");
    let (body, keyed) = match get(addr, &at, "/v1/models", None, cfg)? {
        (200, body) => (body, false),
        // (a refusal's words prove nothing, any program can say them: over plain HTTP the key goes only on a connection on which a Glyd of this
        // account proved its secret for this address and port (#1295); over TLS on a connection whose certificate the authority given signed)
        (401, refusal) if refusal.contains(KEY_REFUSAL) && is_loopback(host) && key.is_some() => {
            let k = key.unwrap_or_default();
            let answer = match cfg {
                Some(_) => get(addr, &at, "/v1/models", Some(k), cfg).ok_or_else(|| "no answer".to_string()),
                None => crate::service::get_proved(addr, "/v1/models", k, Duration::from_secs(3)).map_err(|e| e.words("a Glyd of this account", port)),
            };
            match answer {
                Ok((200, body)) => (body, true),
                Ok(_) => return None,
                Err(why) => {
                    withheld.push(one_line(&why));
                    return None;
                }
            }
        }
        _ => return None,
    };
    let v: serde_json::Value = serde_json::from_str(&body).ok()?;
    let list = v["data"].as_array().filter(|l| l.first().is_some_and(|m| m["owned_by"] == "glyd"))?;
    // (the background service has a model's state beside its name, and several models)
    let service = list[0].get("status").is_some();
    let first = the_one(list, crate::code::worked_on_last().filter(|_| service).as_deref())?;
    let window = |m: &serde_json::Value| m["max_model_len"].as_u64().map(|n| n as usize).filter(|n| *n > 0);
    // (a name that is not plain is the server's to say, not a shell's to read: the lines then say MODEL)
    let named = |m: &serde_json::Value| m["id"].as_str().filter(|n| plain_name(n)).map(str::to_string);
    let found = Found { host: host.to_string(), port, tls_ca: tls.map(|t| t.0.to_string()), model: named(first).unwrap_or_default(), window: window(first) };
    let models = list.iter().filter_map(|m| Some(Model { name: named(m)?, window: window(m), loaded: !service || m["status"] == "loaded" })).collect();
    Some(There { found, keyed, service, models })
}

/// The context that the background service gives a tool with `f`'s model, as it says itself. `connected`: the tool's file names it since just now. None: `f` is no such service, or an
/// older one.
fn given_by(f: &Found, key: Option<&str>, connected: bool) -> Option<usize> {
    let secret = crate::service::account_secret().filter(|_| is_loopback(&f.host) && f.tls_ca.is_none())?;
    let body = serde_json::json!({"do": "context", "model": f.model, "connected": connected}).to_string();
    let a = crate::code::Asker { secret, key: key.map(str::to_string), least: 0 };
    let v = a.ask(crate::service::Role::Service, f.port, crate::service::SETTINGS, Some(&body), Duration::from_secs(60)).ok()?;
    v["context"].as_u64().map(|n| n as usize)
}

/// The lines for `tool` against `f` (the server found, or the default address where none runs). `key`: the server has a key (the lines name the variable, never the key); `linux`: Docker on Linux, whose containers
/// do not reach a server on this computer's own address except on the host's network.
pub fn settings(tool: &str, f: &Found, key: bool, linux: bool) -> Option<String> {
    let scheme = if f.tls_ca.is_some() { "https" } else { "http" };
    let base = f.base();
    // (over TLS: the programs trust the authority's file; a path that is not plain is the user's to give, as FILE)
    let ca = f.tls_ca.as_deref().map(|c| if plain_name(c) { c } else { "FILE" });
    let trust = ca.map_or(String::new(), |c| {
        format!("# the server's certificate is signed by the authority in {c}: Python (httpx, requests) and curl read SSL_CERT_FILE, Node NODE_EXTRA_CA_CERTS\nexport SSL_CERT_FILE={c}\n")
    });
    let k = if key { "$GLYD_API_KEY" } else { "none" };
    let model = f.named();
    let name = model.rsplit('/').next().unwrap_or(model);
    let window = f.window.map_or(String::new(), |w| format!("export CLAUDE_CODE_MAX_CONTEXT_TOKENS={w}\n"));
    Some(match tool {
        "openai" => format!(
            "# OpenAI SDKs, LangChain (ChatOpenAI), aider, and the rest that read these:\n{trust}export OPENAI_BASE_URL={base}/v1\nexport OPENAI_API_KEY={k}\n# the model name is any: the server answers with the one it runs ({model})\n# Python:  OpenAI(base_url=\"{base}/v1\", api_key=\"{k}\")\n"
        ),
        // (Claude Code takes the context of a model it does not know for 1M tokens unless it is told)
        "anthropic" => format!(
            "# Claude Code and the Anthropic SDKs:\n{trust}export ANTHROPIC_BASE_URL={base}\nexport ANTHROPIC_API_KEY={k}\nexport ANTHROPIC_MODEL={name}\nexport ANTHROPIC_SMALL_FAST_MODEL={name}\n{window}claude\n# to keep its own model and have this computer's as tools:  claude mcp add glyd -- glyd mcp\n# Python:  Anthropic(base_url=\"{base}\", api_key=\"{k}\")\n"
        ),
        "ollama" => format!(
            "# the ollama libraries and programs that read OLLAMA_HOST:\n{trust}export OLLAMA_HOST={base}\n# Python:  ollama.Client(host=\"{base}\"{})\n# LangChain: ChatOllama(base_url=\"{base}\", model=\"{model}\")\n# (a program that wants Ollama's own port: glyd serve ... --ollama-port 11434)\n",
            if key { ", headers={\"Authorization\": \"Bearer \" + os.environ[\"GLYD_API_KEY\"]}" } else { "" }
        ),
        "open-webui" => {
            let keys = if key { " -e OPENAI_API_KEY=$GLYD_API_KEY" } else { "" };
            if linux {
                // (a server on this computer's own address is reached from a container on the host's network, where it is `localhost`)
                format!(
                    "# Open WebUI at http://localhost:3000, on the host's network (the server listens on this computer's own address):\ndocker run -d --network=host -e PORT=3000 -e OLLAMA_BASE_URL={base} -e OPENAI_API_BASE_URL={base}/v1{keys} -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main\n"
                )
            } else {
                format!(
                    "# Open WebUI at http://localhost:3000 (Docker Desktop reaches this computer's own address as host.docker.internal):\ndocker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway -e OLLAMA_BASE_URL={scheme}://host.docker.internal:{p} -e OPENAI_API_BASE_URL={scheme}://host.docker.internal:{p}/v1{keys} -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main\n",
                    p = f.port
                )
            }
        }
        "continue" => {
            // (where there is a file already, what stands under `models:` is what it is given)
            format!("# ~/.continue/config.yaml (where you have one: add the two models under its models:)\n{}", files::continue_yaml(f, if key { "YOUR_GLYD_API_KEY" } else { "none" }))
        }
        "hermes" => format!(
            "{trust}# ~/.hermes/config.yaml (where you have one: its model: section)\n{}",
            files::hermes_yaml(f, if key { "YOUR_GLYD_API_KEY" } else { "none" })
        ),
        // (aider shortens the history of a model it does not know from 1024 tokens on, with a request of its own each time)
        "aider" => format!(
            "{trust}# aider: it reads the server from these, and is told which files to work on\nexport OPENAI_API_BASE={base}/v1\nexport OPENAI_API_KEY={k}\naider --model openai/{model} --max-chat-history-tokens {}\n",
            (f.window.unwrap_or(32_768) / 8).clamp(1024, 8192)
        ),
        // (Cline keeps its provider and its key in a file of its own, which its `auth` command writes)
        "cline" => format!("{trust}# Cline: its own command keeps the server in its settings\ncline auth --provider openai --apikey {k} --modelid {model} --baseurl {base}/v1\ncline\n"),
        "opencode" | "codex" | "qwen-code" | "kilo" | "goose" | "pi" => {
            let home = std::path::PathBuf::from(crate::os::home());
            let shown = Found { model: model.to_string(), ..f.clone() };
            let (text, start) = files::text_of(tool, "", &shown, key).ok()?;
            let own = ["codex", "goose"].contains(&tool);
            let mut say = format!("{trust}# {}", files::path_of(tool, &home).map_or(String::new(), |p| crate::os::tilde(&p)));
            say += if own { " (a file of its own)" } else { " (where you have one: these entries beside yours)" };
            if f.window.is_none() {
                say += "\n# the context is the server's window: set it to your model's";
            }
            format!("{say}\n{}\n# then:\n{start}\n", text.trim_end())
        }
        "curl" => format!(
            "curl -s{} {base}/v1/chat/completions -H 'Content-Type: application/json'{} -d '{{\"model\":\"{name}\",\"messages\":[{{\"role\":\"user\",\"content\":\"Say hi\"}}]}}'\n",
            ca.map_or(String::new(), |c| format!(" --cacert {c}")),
            if key { " -H \"Authorization: Bearer $GLYD_API_KEY\"" } else { "" }
        ),
        _ => return None,
    })
}

/// `glyd connect [TOOL] [--port N] [--host H]`: how each tool stands with the servers that run on this computer (`tools`), or the lines of TOOL where one is named.
pub fn connect(a: &Args) -> i32 {
    let host = a.flag("host").unwrap_or("127.0.0.1").to_string();
    if host.is_empty() || !host.bytes().all(|b| b.is_ascii_alphanumeric() || b".-:[]".contains(&b)) {
        eprintln!("glyd: --host {host}: not an address");
        return 1;
    }
    let port = match a.flag("port").map(str::parse::<u16>) {
        None => None,
        Some(Ok(p)) => Some(p),
        Some(Err(_)) => {
            eprintln!("glyd: --port {}: not a port", a.flag("port").unwrap_or(""));
            return 1;
        }
    };
    let key = std::env::var("GLYD_API_KEY").ok().filter(|k| !k.is_empty()).or_else(|| std::env::var("VLLM_API_KEY").ok().filter(|k| !k.is_empty()));
    let tool = a.pos.get(1).map(String::as_str);
    if let Some(t) = tool.filter(|t| !TOOLS.iter().any(|k| k.name == *t) && !["claude", "claude-code", "langchain", "openwebui", "qwen"].contains(t)) {
        eprintln!("glyd: connect {t}: not a tool it knows. The ones it does:");
        for t in TOOLS {
            eprintln!("  {:<11} {}: {}", t.name, t.title, t.what);
        }
        return 1;
    }
    let tool = tool.map(|t| match t {
        "claude" | "claude-code" => "anthropic",
        "langchain" => "openai",
        "qwen" => "qwen-code",
        "openwebui" => "open-webui",
        t => t,
    });
    let (to_file, out) = (a.has("write"), a.has("disconnect"));
    let word = if out { "--disconnect" } else { "--write" };
    // (a tool's file is the person's, as Glyd's settings are)
    if let Some(why) = agents(word, std::env::var_os(crate::code::WAY_KEY)).filter(|_| to_file || out) {
        eprintln!("{why}");
        return 1;
    }
    if (to_file || out) && tool.is_none() {
        eprintln!("glyd: connect {word}: name the tool whose file it is: {}", files::WRITES.join(", "));
        return 1;
    }
    if to_file && out {
        eprintln!("glyd: connect: --write puts Glyd into the file and --disconnect takes it out: give one of them");
        return 1;
    }
    if let Some(t) = tool.filter(|_| out) {
        return disconnect(t);
    }
    let tls = match a.flag("tls-ca").map(|f| (f, tls_client(f))) {
        None => None,
        Some((f, Ok(cfg))) => Some((f.to_string(), cfg)),
        Some((_, Err(e))) => {
            eprintln!("glyd: connect {e}");
            return 1;
        }
    };
    let trust = tls.as_ref().map(|(f, c)| (f.as_str(), c));
    if a.has("check") && !to_file {
        let Some(t) = tool.filter(|t| files::WRITES.contains(t)) else {
            eprintln!("glyd: connect --check: name the tool to check for: {}", files::WRITES.join(", "));
            return 1;
        };
        if a.has("json") {
            let v = check::one(t, &host, port, key.as_deref(), trust, std::path::Path::new(&crate::os::home()));
            println!("{v:#}");
            return (v["good"] != true) as i32;
        }
        return check::say(t, &host, port, key.as_deref(), trust);
    }
    // (every tool, or as data the one that is named)
    let Some(tool) = tool.filter(|_| to_file || !a.has("json")) else {
        return tools::say(&tools::Around::here(), &tools::servers(&host, port, key.as_deref(), trust), tool, a.has("json"));
    };
    let found = find_with(&host, port, key.as_deref(), trust);
    let f = match &found {
        Some(f) => f.clone(),
        None => {
            // (no server answered: the lines are for where `glyd serve` would put it)
            eprintln!(
                "glyd: no Glyd server answers at {host}:{} (start one: glyd serve MODEL). The lines below are for that address.",
                port.map_or(format!("{DEFAULT_PORT}-{} or {OLLAMA_PORT}", DEFAULT_PORT + 20), |p| p.to_string())
            );
            if tls.is_none() {
                eprintln!(
                    "glyd: a server with --tls-cert does not answer plain HTTP: give glyd connect --tls-ca FILE, the authority that signed its certificate"
                );
            }
            Found { host, port: port.unwrap_or(DEFAULT_PORT), tls_ca: tls.as_ref().map(|t| t.0.clone()), model: String::new(), window: None }
        }
    };
    if found.is_some() {
        eprintln!("glyd: the server at {}://{}:{} serves {}", if f.tls_ca.is_some() { "https" } else { "http" }, f.host, f.port, f.model);
    }
    if to_file {
        if f.model.is_empty() {
            eprintln!("glyd: nothing is written: the tool's file needs the model's name, which a running server says");
            return 1;
        }
        let f = Found { window: given_by(&f, key.as_deref(), false).or(f.window), ..f };
        let wrote = write_file(tool, &f, key.is_some());
        if wrote == 0 {
            // (it loads the model for the tool from now on)
            given_by(&f, key.as_deref(), true);
        }
        return if wrote == 0 && a.has("check") { check::say(tool, &f.host, Some(f.port), key.as_deref(), trust) } else { wrote };
    }
    if let Some(text) = settings(tool, &f, key.is_some(), cfg!(target_os = "linux")) {
        println!("{text}");
    }
    if let Some(say) = short_window(tool, &f) {
        eprintln!("glyd: {say}");
    }
    0
}

/// Why `glyd connect WORD` does not change a tool's file in a shell of Glyd Code's agent, where `key` is what the environment has for it.
fn agents(word: &str, key: Option<std::ffi::OsString>) -> Option<String> {
    key.filter(|k| !k.is_empty()).map(|_| {
        format!(
            "glyd connect {word}: this is a shell of Glyd Code's agent, and the settings of a person's tools are theirs to change, in a terminal of their own"
        )
    })
}

/// `--disconnect`: Glyd out of the tool's file again. What changes is shown, then done.
fn disconnect(tool: &str) -> i32 {
    let (home, state) = (std::path::PathBuf::from(crate::os::home()), crate::service::state_dir());
    let b = match files::back(tool, &home, &state) {
        Ok(b) => b,
        Err(why) => {
            eprintln!("glyd: connect {tool} --disconnect: {why}");
            return 1;
        }
    };
    let name = crate::os::tilde(&b.path);
    println!("{name}:\n{}", files::change(&b.old, b.new.as_deref().unwrap_or("")));
    match (files::take_back(&b, tool, &state), b.whole, b.new.is_some()) {
        (Err(e), ..) => {
            eprintln!("glyd: {name} could not be written: {e}");
            return 1;
        }
        (Ok(_), true, true) => println!("The file is as it was before Glyd changed it."),
        (Ok(_), true, false) => println!("The file is gone: Glyd made it."),
        (Ok(kept), false, _) => {
            println!("Glyd is out of it. The file as it was until now: {}", kept.map_or(String::new(), |k| crate::os::tilde(&k)));
        }
    }
    0
}

/// `--write`: the tool's file with the server in it. What changes is shown, then written, the file as it was kept beside it.
fn write_file(tool: &str, f: &Found, key: bool) -> i32 {
    let home = std::path::PathBuf::from(crate::os::home());
    let p = match files::plan(tool, f, key, &home) {
        Ok(p) => p,
        Err(why) => {
            eprintln!("glyd: connect {tool} --write: {why}");
            return 1;
        }
    };
    let name = crate::os::tilde(&p.path);
    let change = files::change(p.old.as_deref().unwrap_or(""), &p.text);
    if change.is_empty() {
        println!("{name} has this server already.");
    } else {
        println!("{name}:\n{change}");
        match files::write(&p, tool, &crate::service::state_dir()) {
            Ok(Some(kept)) => println!("Written. The file as it was: {}", crate::os::tilde(&kept)),
            Ok(None) => println!("Written."),
            Err(e) => {
                eprintln!("glyd: {name} could not be written: {e}");
                return 1;
            }
        }
    }
    println!("Start it with: {}", p.start);
    if key {
        println!("(the server's key is read from GLYD_API_KEY, which has to be set where the tool is started)");
    }
    if let Some(ca) = &f.tls_ca {
        println!(
            "(the server's certificate is signed by the authority in {ca}: SSL_CERT_FILE or, for a Node program, NODE_EXTRA_CA_CERTS has to name that file)"
        );
    }
    if let Some(say) = short_window(tool, f) {
        eprintln!("glyd: {say}");
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    fn found() -> Found {
        Found { host: "127.0.0.1".into(), port: 8001, tls_ca: None, model: "Qwen/Qwen3-8B".into(), window: Some(40_960) }
    }

    #[test]
    fn what_each_tool_is_given() {
        let f = found();
        let s = |t: &str, key: bool, linux: bool| settings(t, &f, key, linux).unwrap();
        assert!(s("openai", false, true).contains("OPENAI_BASE_URL=http://127.0.0.1:8001/v1") && s("openai", false, true).contains("OPENAI_API_KEY=none"));
        assert!(s("openai", true, true).contains("OPENAI_API_KEY=$GLYD_API_KEY"));
        let a = s("anthropic", false, true);
        // (the window as the server says it; none is made up where it does not)
        assert!(a.contains("export CLAUDE_CODE_MAX_CONTEXT_TOKENS=40960\nclaude\n"), "{a}");
        let unsaid = settings("anthropic", &Found { window: None, ..f.clone() }, false, true).unwrap();
        assert!(!unsaid.contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS"), "{unsaid}");
        assert!(a.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:8001\n") && a.contains("ANTHROPIC_MODEL=Qwen3-8B"), "{a}");
        assert!(s("ollama", false, true).contains("OLLAMA_HOST=http://127.0.0.1:8001") && s("ollama", true, true).contains("headers="));
        // Open WebUI: on Linux the host's network (the server is on this computer's own address), elsewhere Docker Desktop's name for it
        let l = s("open-webui", true, true);
        assert!(
            l.contains("--network=host")
                && l.contains("OLLAMA_BASE_URL=http://127.0.0.1:8001")
                && l.contains("OPENAI_API_BASE_URL=http://127.0.0.1:8001/v1")
                && l.contains("OPENAI_API_KEY=$GLYD_API_KEY"),
            "{l}"
        );
        let d = s("open-webui", false, false);
        assert!(d.contains("-p 3000:8080") && d.contains("OLLAMA_BASE_URL=http://host.docker.internal:8001") && !d.contains("OPENAI_API_KEY"), "{d}");
        let c = s("continue", false, true);
        assert!(c.contains("apiBase: http://127.0.0.1:8001/v1") && c.contains("provider: ollama") && c.contains("roles: [autocomplete]"), "{c}");
        assert!(s("curl", true, true).contains("Authorization: Bearer $GLYD_API_KEY"));
        // OpenCode: its settings as a file of its own reads them, the key by its variable's name, the window as the server says it
        let o = s("opencode", true, true);
        let v: serde_json::Value = serde_json::from_str(&o[o.find('{').unwrap()..=o.rfind('}').unwrap()]).unwrap();
        assert_eq!(v["model"], "glyd/Qwen/Qwen3-8B");
        assert_eq!(v["providers"]["glyd"]["settings"]["baseURL"], "http://127.0.0.1:8001/v1");
        assert_eq!(v["providers"]["glyd"]["settings"]["apiKey"], "{env:GLYD_API_KEY}");
        assert_eq!(v["providers"]["glyd"]["models"]["Qwen/Qwen3-8B"]["limit"]["context"], 40_960);
        assert!(
            !s("opencode", false, true).contains("apiKey") && !o.contains("set it to your model's") && o.contains("opencode --model glyd/Qwen/Qwen3-8B"),
            "{o}"
        );
        // aider: as much of the history as the window has room for, the window as the server says it
        assert!(s("aider", false, true).contains("aider --model openai/Qwen/Qwen3-8B --max-chat-history-tokens 5120\n"), "{}", s("aider", false, true));
        // the key itself is in none of them
        for t in TOOLS.iter().map(|t| t.name) {
            assert!(!settings(t, &f, true, true).unwrap().contains("sk-"), "{t}");
        }
        assert!(settings("vim", &f, false, true).is_none());
        // no model known: a placeholder
        let none = Found { model: String::new(), ..found() };
        assert!(settings("continue", &none, false, true).unwrap().contains("model: MODEL"));
    }

    #[test]
    fn a_tool_is_given_the_model_that_the_person_works_with() {
        let m = |id: &str, status: &str, default: bool| serde_json::json!({"id": id, "status": status, "default": default});
        let of = |list: &[serde_json::Value], last: Option<&str>| the_one(list, last).unwrap()["id"].as_str().unwrap().to_string();
        let all = [m("a/first", "unloaded", false), m("a/usual", "unloaded", true), m("a/last:wren", "unloaded", false), m("a/here", "loaded", false)];
        assert_eq!(of(&all, Some("a/last")), "a/here");
        assert_eq!(of(&all[..3], Some("a/last")), "a/usual");
        let none = [all[0].clone(), all[2].clone()];
        assert_eq!((of(&none, Some("a/last")), of(&none, Some("a/gone")), of(&none, None)), ("a/last:wren".into(), "a/first".into(), "a/first".into()));
        assert!(the_one(&[], None).is_none());
    }

    #[test]
    fn the_background_services_own_port_is_looked_at_too() {
        let usual = with_the_services(Some(OLLAMA_PORT));
        assert!(usual.len() == 22 && usual == with_the_services(None) && usual == with_the_services(Some(8003)) && usual == with_the_services(Some(0)));
        assert_eq!(with_the_services(Some(11_600)).last(), Some(&11_600));
    }

    /// In a shell of the agent's the files of a person's tools are looked at and not changed.
    #[test]
    fn the_agents_shell_changes_no_tools_file() {
        for word in ["--write", "--disconnect"] {
            let why = agents(word, Some("sk-way".into())).unwrap();
            assert!(why.starts_with(&format!("glyd connect {word}: ")) && !why.contains("sk-way"), "{why}");
            assert_eq!((agents(word, None), agents(word, Some("".into()))), (None, None));
        }
    }

    #[test]
    fn a_server_is_found_by_its_models_answer() {
        // a listener of the server's own answers /v1/models without an engine: `owned_by` glyd is what marks it
        let (tx, _rx) = std::sync::mpsc::channel();
        let addr = crate::server::listen("127.0.0.1:0", "Qwen/Qwen3-8B", 4096, Some("k".to_string()), true, tx).unwrap();
        assert_eq!(
            find("127.0.0.1", Some(addr.port()), Some("k")),
            Some(Found { host: "127.0.0.1".into(), port: addr.port(), tls_ca: None, model: "Qwen/Qwen3-8B".into(), window: Some(4096) })
        );
        // wrong key, none given, or nothing there: none
        assert_eq!(find("127.0.0.1", Some(addr.port()), Some("wrong")), None);
        assert_eq!(find("127.0.0.1", Some(addr.port()), None), None);
        // (a port held by a listener of the test's own that answers nothing, so that no other program can take its number meanwhile)
        let silent = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let free = silent.local_addr().unwrap().port();
        std::thread::spawn(move || silent.incoming().for_each(drop));
        assert_eq!(find("127.0.0.1", Some(free), None), None);
    }

    /// The key goes only to a server that says it is Glyd's: a program on a port `connect` looks at that answers with another refusal (or any answer) never sees it.
    #[test]
    fn the_key_is_not_sent_to_another_program() {
        let other = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = other.local_addr().unwrap().port();
        let seen = std::thread::spawn(move || {
            let mut all = String::new();
            for _ in 0..3 {
                let Ok((mut c, _)) = other.accept() else { break };
                let mut buf = [0u8; 2048];
                let n = c.read(&mut buf).unwrap_or(0);
                all.push_str(&String::from_utf8_lossy(&buf[..n]));
                let _ = c.write_all(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 12\r\nConnection: close\r\n\r\nUnauthorized");
            }
            all
        });
        assert_eq!(find("127.0.0.1", Some(port), Some("sk-secret-key")), None);
        // (a connection that ends the accepting loop)
        let _ = std::net::TcpStream::connect(("127.0.0.1", port));
        let _ = std::net::TcpStream::connect(("127.0.0.1", port));
        let all = seen.join().unwrap();
        assert!(all.contains("GET /v1/models") && !all.contains("sk-secret-key") && !all.to_ascii_lowercase().contains("authorization"), "{all}");
    }

    /// A program that copies a Glyd server's refusal word for word, and answers the challenge with a 200 of its own, is not sent the key (#1295): only a
    /// server that proves this account's secret is.
    #[test]
    fn the_key_is_not_sent_to_a_program_that_copies_glyds_refusal() {
        let other = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = other.local_addr().unwrap().port();
        let seen = std::thread::spawn(move || {
            let mut all = String::new();
            for _ in 0..4 {
                let Ok((mut c, _)) = other.accept() else { break };
                let mut buf = [0u8; 4096];
                let n = c.read(&mut buf).unwrap_or(0);
                let got = String::from_utf8_lossy(&buf[..n]).to_string();
                all.push_str(&got);
                let body = if got.starts_with("GET /health") {
                    r#"{"status":"ok","proof":"0000000000000000000000000000000000000000000000000000000000000000"}"#.to_string()
                } else {
                    format!(r#"{{"error":{{"message":"{KEY_REFUSAL} Authorization: Bearer KEY"}}}}"#)
                };
                let code = if got.starts_with("GET /health") { "200 OK" } else { "401 Unauthorized" };
                let _ = c.write_all(format!("HTTP/1.1 {code}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
            }
            all
        });
        assert_eq!(find("127.0.0.1", Some(port), Some("sk-secret-key")), None);
        for _ in 0..4 {
            let _ = std::net::TcpStream::connect(("127.0.0.1", port));
        }
        let all = seen.join().unwrap();
        assert!(all.contains("GET /v1/models") && all.contains("GET /health?challenge="), "{all}");
        assert!(!all.contains("sk-secret-key") && !all.to_ascii_lowercase().contains("authorization"), "{all}");
    }

    /// A program that answers the proof as this account's Glyd would (here it knows the tests' secret: a stand-in for a relay of the real server's
    /// proof), and hands the port to another program for every connection after: the key goes on the proved connection alone, and the other program
    /// receives nothing (#1295). Before, the key went on a new connection after the proof.
    #[test]
    fn the_key_goes_on_the_connection_that_proved_the_secret() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (proved, other) = (std::sync::Arc::new(std::sync::Mutex::new(String::new())), std::sync::Arc::new(std::sync::Mutex::new(String::new())));
        let (p2, o2) = (proved.clone(), other.clone());
        std::thread::spawn(move || {
            let read = |c: &mut std::net::TcpStream| {
                let mut buf = [0u8; 4096];
                let n = c.read(&mut buf).unwrap_or(0);
                String::from_utf8_lossy(&buf[..n]).to_string()
            };
            for (i, c) in l.incoming().flatten().enumerate().take(4) {
                let mut c = c;
                let got = read(&mut c);
                if i == 0 {
                    let body = format!(r#"{{"error":{{"message":"{KEY_REFUSAL} Authorization: Bearer KEY"}}}}"#);
                    let _ = c.write_all(format!("HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes());
                } else if let Some(ch) =
                    got.split("challenge=").nth(1).filter(|_| got.contains("&port=")).map(|r| r.split('&').next().unwrap_or("").to_string())
                {
                    let body = format!(r#"{{"status":"ok","proof":"{}"}}"#, crate::service::tests::serve_proof_for_test(port, &ch));
                    let _ = c.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len()).as_bytes());
                    let after = read(&mut c);
                    p2.lock().unwrap().push_str(&after);
                    let models = r#"{"object":"list","data":[{"id":"m","object":"model","owned_by":"glyd"}]}"#;
                    let _ = c.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{models}", models.len()).as_bytes());
                } else {
                    o2.lock().unwrap().push_str(&got);
                }
            }
        });
        let found = find("127.0.0.1", Some(port), Some("sk-secret-key"));
        let _ = std::net::TcpStream::connect(("127.0.0.1", port));
        let _ = std::net::TcpStream::connect(("127.0.0.1", port));
        assert_eq!(found.map(|f| f.model), Some("m".to_string()));
        assert!(proved.lock().unwrap().contains("sk-secret-key"), "the key on the proved connection");
        assert!(!other.lock().unwrap().contains("sk-secret-key"), "{}", other.lock().unwrap());
    }

    /// One time holds for a whole answer and one size: a program on the port that sends a byte now and then, or without end, is let go, over plain HTTP as over TLS (whose
    /// first message such a program never ends).
    #[test]
    fn an_answer_has_one_deadline_and_a_most() {
        let sends = |first: &'static [u8], each: &'static [u8], pause: u64, times: usize| {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = l.local_addr().unwrap();
            std::thread::spawn(move || {
                let Ok((mut c, _)) = l.accept() else { return };
                // (a socket closed with the request unread takes back what it sent)
                let _ = c.read(&mut [0u8; 8192]);
                let _ = c.write_all(first);
                for _ in 0..times {
                    if c.write_all(each).is_err() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(pause));
                }
            });
            addr
        };
        let head = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n";
        let wait = Duration::from_millis(400);
        let dir = crate::server::tls::tests::Dir::new("connect-drip");
        let ca = dir.put("ca.pem", &crate::server::tls::tests::Authority::new("Test CA").cert_pem);
        let cfg = tls_client(&ca.to_string_lossy()).unwrap();
        // (over TLS: the head of a handshake message of 16,384 bytes, then a byte of it at a time)
        for (first, tls) in [(&head[..], None), (&b"\x16\x03\x03\x40\x00"[..], Some(&cfg))] {
            let addr = sends(first, b"x", 20, 250);
            let t = Instant::now();
            let got = ask_most(addr, &addr.to_string(), "/v1/models", None, None, tls, wait, 1 << 20);
            assert!(got.is_err() && t.elapsed() < Duration::from_secs(3), "tls {}: {got:?} after {:?}", tls.is_some(), t.elapsed());
        }
        let addr = sends(head, &[b'x'; 65536], 0, 64);
        let got = ask_most(addr, &addr.to_string(), "/v1/models", None, None, None, Duration::from_secs(20), 256 << 10).map(|(s, b)| (s, b.len()));
        assert!(got.as_ref().is_err_and(|e| e.contains("more than")), "{got:?}");
        // (one that ends in time and within the most is read whole)
        let addr = sends(head, b"abc", 0, 2);
        assert_eq!(ask_most(addr, &addr.to_string(), "/", None, None, None, Duration::from_secs(20), 256 << 10), Ok((200, "abcabc".into())));
    }

    #[test]
    fn only_plain_names_reach_a_shell_line() {
        for ok in ["Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B:linnet", "/home/u/models/Qwen3-8B", "a_b@c+d"] {
            assert!(plain_name(ok), "{ok}");
        }
        for bad in ["", "x'; rm -rf ~ #", "a b", "$(id)", "`id`", "a\nb", "x\"y", "a;b", "a|b", "a&b", "a>b"] {
            assert!(!plain_name(bad), "{bad:?}");
        }
        assert!(is_loopback("127.0.0.1") && is_loopback("localhost") && !is_loopback("192.168.1.5") && !is_loopback("example.com"));
    }
}
