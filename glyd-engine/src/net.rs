//! Every request the engine makes of another computer goes out by the rules of glyd-net/src/net.rs (the proxy the environment names, the certificate
//! authorities a connection trusts, the offline switch: docs/guide/src/corporate-networks.md), the one set of rules of the repository's programs: Starlings
//! asks through the `glyd-net` crate, and the store carries a copy of the file. The engine takes the file by its path (`shared`), as it takes the table of
//! commands, and puts its own name on its requests: no other file of the engine builds a `ureq` agent (glyd-net's tests/one_client.rs reads the sources of
//! every crate for it).

/// glyd-net/src/net.rs, the file itself: one code for every program.
#[path = "../../glyd-net/src/net.rs"]
pub mod shared;

pub use shared::{
    agent, direct, folder, no_proxy, offline, offline_by, parts, proxy_vars, roots, roots_with, route, route_with, set_offline, shown, why, Builder, Env,
    Roots, Via, CA_VARS,
};
use std::io::{Read, Write};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use ureq::unversioned::transport;

const NAME: &str = concat!("glyd-engine/", env!("CARGO_PKG_VERSION"));

/// The settings every connection of the engine starts from: glyd-net's (the roots, the proxy `via`) and the engine's name.
pub fn base(via: Option<&Via>) -> Builder {
    shared::base(via).user_agent(NAME)
}

/// What a request is made with (glyd-net's client), under the engine's name, and the key each request carries, where there is one.
pub struct Client(Way, Option<String>);

/// How a request leaves: by glyd-net's rules, or to one program of this computer, on connections that it has proved itself on (`service::OwnGlyd`).
enum Way {
    Shared(shared::Client),
    Own(ureq::Agent),
}

/// Every connection of `Client::own`: one the program proved this account's secret on, whatever address the request names.
#[derive(Debug)]
struct Proved(std::sync::Arc<crate::service::OwnGlyd>);

impl transport::Connector<()> for Proved {
    type Out = ProvedConn;

    fn connect(&self, details: &transport::ConnectionDetails, _: Option<()>) -> Result<Option<ProvedConn>, ureq::Error> {
        let stream = self.0.connect().map_err(|why| ureq::Error::Io(std::io::Error::other(why)))?;
        let buffers = transport::LazyBuffers::new(details.config.input_buffer_size(), details.config.output_buffer_size());
        Ok(Some(ProvedConn { stream, buffers }))
    }
}

/// Such a connection, for one request.
struct ProvedConn {
    stream: std::net::TcpStream,
    buffers: transport::LazyBuffers,
}

impl std::fmt::Debug for ProvedConn {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a proved connection")
    }
}

/// A read or a write that took longer than `within`, as ureq says it.
fn timed(e: std::io::Error, within: &transport::NextTimeout) -> ureq::Error {
    match e.kind() {
        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut => ureq::Error::Timeout(within.reason),
        _ => e.into(),
    }
}

impl transport::Transport for ProvedConn {
    fn buffers(&mut self) -> &mut dyn transport::Buffers {
        &mut self.buffers
    }

    fn transmit_output(&mut self, amount: usize, within: transport::NextTimeout) -> Result<(), ureq::Error> {
        use transport::Buffers;
        self.stream.set_write_timeout(within.not_zero().map(|t| *t))?;
        self.stream.write_all(&self.buffers.output()[..amount]).map_err(|e| timed(e, &within))
    }

    fn await_input(&mut self, within: transport::NextTimeout) -> Result<bool, ureq::Error> {
        use transport::Buffers;
        let until = within.not_zero().map(|t| Instant::now() + *t);
        loop {
            let left = until.map(|u| u.saturating_duration_since(Instant::now()).max(Duration::from_millis(1)));
            // (macOS refuses it on a connection the other side has closed, whose answer may still be read)
            let _ = self.stream.set_read_timeout(left);
            match self.stream.read(self.buffers.input_append_buf()) {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(timed(e, &within)),
                Ok(n) => {
                    self.buffers.input_appended(n);
                    return Ok(n > 0);
                }
            }
        }
    }

    /// Never kept for another request: that one's connection is proved anew.
    fn is_open(&mut self) -> bool {
        false
    }
}

impl Client {
    pub fn new(tune: impl Fn(Builder) -> Builder + Send + Sync + 'static) -> Client {
        Client(Way::Shared(shared::Client::new(move |b| tune(b.user_agent(NAME)))), None)
    }

    /// A client of `own` alone, each request with `key`: the key is sent to a program that has proved itself on that connection. No redirect is followed.
    pub fn own(own: std::sync::Arc<crate::service::OwnGlyd>, key: &str, tune: impl Fn(Builder) -> Builder) -> Client {
        let config = tune(base(None)).max_redirects(0).build();
        let resolver = ureq::unversioned::resolver::DefaultResolver::default();
        Client(Way::Own(ureq::Agent::with_parts(config, Proved(own), resolver)), None).with_key(Some(key.into()))
    }

    /// The same, each request with `key` as its bearer token.
    pub fn with_key(self, key: Option<String>) -> Client {
        Client(self.0, key.map(|k| format!("Bearer {k}")))
    }

    /// The way to `url`: direct, or through the proxy the environment names for it.
    pub fn route(&self, url: &str) -> Result<Option<Via>, String> {
        match &self.0 {
            Way::Shared(c) => c.route(url),
            Way::Own(_) => Ok(None),
        }
    }

    /// The agent of a route.
    pub fn agent(&self, via: Option<&Via>) -> ureq::Agent {
        match &self.0 {
            Way::Shared(c) => c.agent(via),
            Way::Own(a) => a.clone(),
        }
    }

    pub fn get(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>, ureq::Error> {
        let r = match &self.0 {
            Way::Shared(c) => c.get(url)?,
            Way::Own(a) => a.get(url),
        };
        Ok(self.keyed(r))
    }

    pub fn post(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithBody>, ureq::Error> {
        let r = match &self.0 {
            Way::Shared(c) => c.post(url)?,
            Way::Own(a) => a.post(url),
        };
        Ok(self.keyed(r))
    }

    fn keyed<B>(&self, r: ureq::RequestBuilder<B>) -> ureq::RequestBuilder<B> {
        match &self.1 {
            Some(bearer) => r.header("Authorization", bearer),
            None => r,
        }
    }
}

/// A client with no settings of its own, one for the process.
fn plain() -> &'static Client {
    static PLAIN: OnceLock<Client> = OnceLock::new();
    PLAIN.get_or_init(|| Client::new(|b| b))
}

/// A GET with the default settings.
pub fn get(url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>, ureq::Error> {
    plain().get(url)
}

/// A POST with the default settings.
pub fn post(url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithBody>, ureq::Error> {
    plain().post(url)
}
