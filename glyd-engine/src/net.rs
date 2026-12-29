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
use std::sync::OnceLock;

const NAME: &str = concat!("glyd-engine/", env!("CARGO_PKG_VERSION"));

/// The settings every connection of the engine starts from: glyd-net's (the roots, the proxy `via`) and the engine's name.
pub fn base(via: Option<&Via>) -> Builder {
    shared::base(via).user_agent(NAME)
}

/// What a request is made with (glyd-net's client), under the engine's name.
pub struct Client(shared::Client);

impl Client {
    pub fn new(tune: impl Fn(Builder) -> Builder + Send + Sync + 'static) -> Client {
        Client(shared::Client::new(move |b| tune(b.user_agent(NAME))))
    }

    /// The way to `url`: direct, or through the proxy the environment names for it.
    pub fn route(&self, url: &str) -> Result<Option<Via>, String> {
        self.0.route(url)
    }

    /// The agent of a route.
    pub fn agent(&self, via: Option<&Via>) -> ureq::Agent {
        self.0.agent(via)
    }

    pub fn get(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>, ureq::Error> {
        self.0.get(url)
    }

    pub fn post(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithBody>, ureq::Error> {
        self.0.post(url)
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
