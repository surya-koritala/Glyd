// A copy of glyd-net/src/net.rs, which glyd-net/tests/one_client.rs holds equal to it from the next line on: edit that file, then copy it here.
//! Every request a program of this repository makes of another computer goes out by the rules of this file, for a network that has a proxy, its own
//! certificate authority, a mirror, or no way out at all (docs/guide/src/corporate-networks.md). The engine (glyd-engine/src/net.rs), the store's S3 client
//! (glyd-store/src/s3.rs) and Starlings' Hub client (starlings-security) all ask through it, so the rules are the same in each:
//!
//! - the proxy (`route`): HTTPS_PROXY for an https address and HTTP_PROXY for an http one, then ALL_PROXY, each in capitals first and then in small letters;
//!   NO_PROXY's hosts go direct, and so does this computer itself (localhost, 127.0.0.0/8, ::1), always. A proxy's user and password are read from its address
//!   and are in no message (`shown`);
//! - the authorities a connection trusts (`roots`): the built-in ones, the operating system's store, and every certificate of the files and folders that
//!   SSL_CERT_FILE, SSL_CERT_DIR, REQUESTS_CA_BUNDLE and CURL_CA_BUNDLE name, together. A file that cannot be read, or holds no certificate, is said;
//! - offline (`offline`): `--offline`, GLYD_OFFLINE=1 or HF_HUB_OFFLINE=1: nothing is asked of the Hub or of the release's list of names;
//! - `direct`: the settings of a request to a process of this computer or to a machine of the same cluster by its address, in plain http: never through a
//!   proxy, whatever the environment says, and never stopped by `offline`.
//!
//! A `Client` (or `direct`) is the only maker of connections: no other crate builds a `ureq` agent (tests/one_client.rs reads the sources for it).

use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use ureq::tls::{Certificate, PemItem, RootCerts, TlsConfig};

/// The environment as a function, so that a test gives its own.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

fn process_env(k: &str) -> Option<String> {
    std::env::var(k).ok()
}

// ---- offline ---------------------------------------------------------------------------------------------------------------------------------------------

static OFFLINE_FLAG: AtomicBool = AtomicBool::new(false);

/// `--offline` was given.
pub fn set_offline() {
    OFFLINE_FLAG.store(true, Ordering::Relaxed);
}

/// Whether a variable is switched on: 1, true, yes or on, in any case (the Hub's own tools read theirs so).
fn env_on(v: Option<String>) -> bool {
    v.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
}

/// What asked for no network, where anything did: the flag, then GLYD_OFFLINE, then HF_HUB_OFFLINE.
pub fn offline_by(flag: bool, env: Env) -> Option<&'static str> {
    if flag {
        return Some("--offline");
    }
    ["GLYD_OFFLINE", "HF_HUB_OFFLINE"].into_iter().find(|k| env_on(env(k)))
}

/// `offline_by` of this process.
pub fn offline() -> Option<&'static str> {
    offline_by(OFFLINE_FLAG.load(Ordering::Relaxed), &process_env)
}

// ---- addresses -------------------------------------------------------------------------------------------------------------------------------------------

/// An http(s) address in parts: whether it is https, its host in small letters (an IPv6 address without its brackets) and its port (the scheme's where it names none).
pub fn parts(url: &str) -> Option<(bool, String, u16)> {
    let (scheme, rest) = url.split_once("://")?;
    let https = match scheme.to_ascii_lowercase().as_str() {
        "https" => true,
        "http" => false,
        _ => return None,
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let default = if https { 443 } else { 80 };
    let (host, port) = if let Some(h) = hostport.strip_prefix('[') {
        let (h, p) = h.split_once(']')?;
        (h, p.strip_prefix(':').map_or(Some(default), |p| p.parse().ok())?)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        (h, p.parse().ok()?)
    } else {
        (hostport, default)
    };
    (!host.is_empty()).then(|| (https, host.to_ascii_lowercase(), port))
}

/// An address with the user and password before its host taken out (`http://user:pw@proxy:3128` is `http://proxy:3128`): the only form a message or `doctor` shows.
pub fn shown(url: &str) -> String {
    let (head, rest) = url.split_once("://").map_or(("", url), |(s, r)| (&url[..s.len() + 3], r));
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    format!("{head}{}{}", authority.rsplit_once('@').map_or(authority, |(_, h)| h), &rest[end..])
}

/// The folder an address names, where it names one: `file:///DIR`, and on Windows also a folder as it is written there (`C:\dir`, `\\server\share`).
pub fn folder(address: &str) -> Option<PathBuf> {
    folder_on(address, cfg!(windows))
}

/// `folder` on Windows, or on another system.
fn folder_on(address: &str, windows: bool) -> Option<PathBuf> {
    let drive = |p: &str| matches!(p.as_bytes(), [d, b':', b'\\' | b'/', ..] if d.is_ascii_alphabetic());
    if let Some(p) = address.strip_prefix("file://") {
        // (file:///C:/dir on Windows is the folder C:/dir)
        return Some(PathBuf::from(p.strip_prefix('/').filter(|p| windows && drive(p)).unwrap_or(p)));
    }
    (windows && (drive(address) || address.starts_with(r"\\"))).then(|| PathBuf::from(address))
}

/// This computer itself by name or address: never asked of a proxy.
fn loopback(host: &str) -> bool {
    host == "localhost" || host.ends_with(".localhost") || host.parse::<IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Whether NO_PROXY's list `list` takes `host` (small letters) at `port`. An entry is `*` (every host), a host (itself and every name under it: `example.com` takes
/// `hub.example.com`; a leading `.` or `*.` says the same), an address, or a block of addresses (`10.0.0.0/8`); each may end with `:PORT` for that port alone.
/// Entries are apart by commas, with any spaces around them.
pub fn no_proxy(list: &str, host: &str, port: u16) -> bool {
    let ip = host.parse::<IpAddr>().ok();
    list.split(',').map(str::trim).filter(|e| !e.is_empty()).any(|entry| {
        if entry == "*" {
            return true;
        }
        let entry = entry.to_ascii_lowercase();
        // (a block of addresses: no port)
        if let (Some((net, bits)), Some(ip)) = (entry.split_once('/'), ip) {
            return match (net.parse::<IpAddr>(), bits.parse::<u32>()) {
                (Ok(net), Ok(bits)) => in_block(ip, net, bits),
                _ => false,
            };
        }
        // (`[::1]:8080`, `::1`, `host:8080`, `host`)
        let (name, want) = if let Some(rest) = entry.strip_prefix('[') {
            match rest.split_once(']') {
                Some((h, p)) => (h.to_string(), p.strip_prefix(':').map(str::to_string)),
                None => return false,
            }
        } else if entry.parse::<IpAddr>().is_ok() {
            (entry.clone(), None)
        } else {
            match entry.rsplit_once(':') {
                Some((h, p)) => (h.to_string(), Some(p.to_string())),
                None => (entry.clone(), None),
            }
        };
        if want.is_some_and(|p| p.parse() != Ok(port)) {
            return false;
        }
        let name = name.trim_start_matches("*.").trim_start_matches('.');
        !name.is_empty() && (host == name || (ip.is_none() && host.ends_with(&format!(".{name}"))))
    })
}

fn in_block(ip: IpAddr, net: IpAddr, bits: u32) -> bool {
    let same = |a: u128, b: u128, width: u32| bits <= width && (bits == 0 || (a ^ b) >> (width - bits) == 0);
    match (ip, net) {
        (IpAddr::V4(a), IpAddr::V4(b)) => same(u32::from(a) as u128, u32::from(b) as u128, 32),
        (IpAddr::V6(a), IpAddr::V6(b)) => same(u128::from(a), u128::from(b), 128),
        _ => false,
    }
}

// ---- the proxy -------------------------------------------------------------------------------------------------------------------------------------------

/// The proxy a request goes through.
#[derive(Clone)]
pub struct Via {
    /// The variable that named it.
    pub var: &'static str,
    /// Its address as a message may show it: no user, no password.
    pub shown: String,
    proxy: ureq::Proxy,
}

impl std::fmt::Debug for Via {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({})", self.shown, self.var)
    }
}

/// The variables that name the proxy of an https (or an http) address, in the order they are read.
pub fn proxy_vars(https: bool) -> [&'static str; 4] {
    if https {
        ["HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"]
    } else {
        ["HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"]
    }
}

/// The proxy the environment names for `url`, or None where it goes direct: this computer itself, a host of NO_PROXY, or no proxy named. Err, in words that hold
/// the variable's name and never its value, where the variable holds no proxy's address.
pub fn route_with(url: &str, env: Env) -> Result<Option<Via>, String> {
    let Some((https, host, port)) = parts(url) else { return Ok(None) };
    if loopback(&host) {
        return Ok(None);
    }
    let set = |k: &str| env(k).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
    if ["NO_PROXY", "no_proxy"].into_iter().find_map(set).is_some_and(|list| no_proxy(&list, &host, port)) {
        return Ok(None);
    }
    let Some((var, value)) = proxy_vars(https).into_iter().find_map(|k| set(k).map(|v| (k, v))) else { return Ok(None) };
    let bad = || format!("{var} does not hold a proxy's address (http://HOST:PORT, or http://USER:PASSWORD@HOST:PORT; socks5://HOST:PORT for a SOCKS proxy)");
    // (a host is asked for: `http://` alone or a path is no proxy)
    let proxy = ureq::Proxy::new(&value).map_err(|_| bad())?;
    if proxy.host().is_empty() {
        return Err(bad());
    }
    let scheme = value.split_once("://").map_or("http", |(s, _)| s).to_ascii_lowercase();
    Ok(Some(Via { var, shown: format!("{scheme}://{}:{}", proxy.host(), proxy.port()), proxy }))
}

/// `route_with` of this process's environment.
pub fn route(url: &str) -> Result<Option<Via>, String> {
    route_with(url, &process_env)
}

// ---- the authorities -------------------------------------------------------------------------------------------------------------------------------------

/// The variables that name more certificate authorities, in the order they are read. Each adds to what is trusted; none takes anything away.
pub const CA_VARS: [&str; 4] = ["SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"];

/// The certificate authorities a connection trusts, and where each came from.
pub struct Roots {
    certs: Arc<Vec<Certificate<'static>>>,
    /// Each source in words with the certificates it gave ("built in", "the system's store", "SSL_CERT_FILE /etc/corp/ca.pem").
    pub sources: Vec<(String, usize)>,
    /// What was named and could not be used, each a sentence.
    pub problems: Vec<String>,
}

impl Roots {
    /// The built-in authorities and the certificates `extra` (DER): no system's store and no file, for a test.
    pub fn built_in_and(extra: &[Vec<u8>]) -> Roots {
        let mut certs: Vec<Certificate<'static>> =
            webpki_root_certs::TLS_SERVER_ROOT_CERTS.iter().map(|c| Certificate::from_der(c.as_ref()).to_owned()).collect();
        let built_in = certs.len();
        certs.extend(extra.iter().map(|d| Certificate::from_der(d).to_owned()));
        Roots { certs: Arc::new(certs), sources: vec![("built in".to_string(), built_in), ("given".to_string(), extra.len())], problems: Vec::new() }
    }
}

/// The certificates of a file's bytes: every CERTIFICATE of a PEM file, or the one certificate of a DER file. Err: why it holds none.
fn certs_of(bytes: &[u8]) -> Result<Vec<Certificate<'static>>, String> {
    if !bytes.windows(10).any(|w| w == b"-----BEGIN") {
        // (DER: a SEQUENCE with a long-form length, as every certificate is)
        return if bytes.len() > 4 && bytes[0] == 0x30 && bytes[1] & 0x80 != 0 {
            Ok(vec![Certificate::from_der(bytes).to_owned()])
        } else {
            Err("holds no certificate (a PEM file with BEGIN CERTIFICATE blocks, or one DER certificate, is read)".into())
        };
    }
    let mut out = Vec::new();
    for item in ureq::tls::parse_pem(bytes) {
        match item {
            Ok(PemItem::Certificate(c)) => out.push(c),
            Ok(_) => {}
            Err(e) => return Err(format!("is not read as PEM ({e})")),
        }
    }
    if out.is_empty() {
        return Err("holds no certificate (its PEM blocks are of another kind)".into());
    }
    Ok(out)
}

/// The certificates of a folder's files (OpenSSL's hashed folder, or any folder of PEM files): a file in it that holds none is passed over, since such a folder
/// holds other files too. Err where the folder cannot be listed.
fn certs_in(dir: &Path) -> Result<Vec<Certificate<'static>>, String> {
    let mut files: Vec<PathBuf> =
        std::fs::read_dir(dir).map_err(|e| format!("cannot be listed ({e})"))?.flatten().map(|e| e.path()).filter(|p| p.is_file()).collect();
    files.sort();
    let mut out: Vec<Certificate<'static>> = Vec::new();
    for f in files {
        for c in std::fs::read(&f).ok().and_then(|b| certs_of(&b).ok()).unwrap_or_default() {
            // (a hashed folder links one certificate under several names)
            if !out.iter().any(|o| o.der() == c.der()) {
                out.push(c);
            }
        }
    }
    if out.is_empty() {
        return Err("holds no certificate file".into());
    }
    Ok(out)
}

/// The roots from their three kinds of source: the built-in ones, the system's store as `system` reads it (its certificates in DER, and what it could not read),
/// and the files and folders the environment names.
pub fn roots_with(env: Env, system: &dyn Fn() -> (Vec<Vec<u8>>, Vec<String>)) -> Roots {
    let mut certs: Vec<Certificate<'static>> = webpki_root_certs::TLS_SERVER_ROOT_CERTS.iter().map(|c| Certificate::from_der(c.as_ref()).to_owned()).collect();
    let mut sources = vec![("built in".to_string(), certs.len())];
    let mut problems = Vec::new();
    // (where SSL_CERT_FILE or SSL_CERT_DIR is set they stand in the system's store's place, as OpenSSL reads them and as the store's reader does: the store
    // is not asked, and they are read below, where what is wrong with them is said once)
    match ["SSL_CERT_FILE", "SSL_CERT_DIR"].into_iter().find(|k| env(k).is_some_and(|v| !v.trim().is_empty())) {
        Some(var) => sources.push((format!("the system's store is not read: {var} stands in its place"), 0)),
        None => {
            let (os, os_problems) = system();
            sources.push(("the system's store".to_string(), os.len()));
            problems.extend(os_problems.into_iter().map(|p| format!("the system's certificate store: {p}")));
            certs.extend(os.iter().map(|d| Certificate::from_der(d).to_owned()));
        }
    }
    for var in CA_VARS {
        let Some(value) = env(var).filter(|v| !v.trim().is_empty()) else { continue };
        // (SSL_CERT_DIR is a list of folders, apart as PATH's are; the others name one file, or a folder)
        let paths: Vec<PathBuf> =
            if var == "SSL_CERT_DIR" { std::env::split_paths(&value).filter(|p| !p.as_os_str().is_empty()).collect() } else { vec![PathBuf::from(&value)] };
        for path in paths {
            let read = if path.is_dir() {
                certs_in(&path)
            } else if var == "SSL_CERT_DIR" {
                Err("is not a folder".to_string())
            } else {
                std::fs::read(&path).map_err(|e| format!("cannot be read ({e})")).and_then(|b| certs_of(&b))
            };
            match read {
                Ok(found) => {
                    sources.push((format!("{var} {}", path.display()), found.len()));
                    certs.extend(found);
                }
                Err(why) => problems.push(format!("{var} names {}, which {why}: it adds no certificate authority", path.display())),
            }
        }
    }
    Roots { certs: Arc::new(certs), sources, problems }
}

/// The operating system's store: Windows' and macOS's own, a Linux distribution's bundle. (This reader takes SSL_CERT_FILE and SSL_CERT_DIR in the store's
/// place where they are set, so `roots_with` does not ask it then.)
#[cfg(not(target_arch = "wasm32"))]
fn system_store() -> (Vec<Vec<u8>>, Vec<String>) {
    let r = rustls_native_certs::load_native_certs();
    (r.certs.iter().map(|c| c.as_ref().to_vec()).collect(), r.errors.iter().map(|e| e.to_string()).collect())
}

/// (WebAssembly has no system store: the built-in roots and the files the environment names alone)
#[cfg(target_arch = "wasm32")]
fn system_store() -> (Vec<Vec<u8>>, Vec<String>) {
    (Vec::new(), Vec::new())
}

/// The roots of this process, read once; what could not be used is said then, on the standard error.
pub fn roots() -> &'static Roots {
    static ROOTS: OnceLock<Roots> = OnceLock::new();
    ROOTS.get_or_init(|| {
        let r = roots_with(&process_env, &system_store);
        for p in &r.problems {
            eprintln!("glyd: {p}");
        }
        r
    })
}

// ---- the client ------------------------------------------------------------------------------------------------------------------------------------------

pub type Builder = ureq::config::ConfigBuilder<ureq::typestate::AgentScope>;

/// The settings every connection starts from: the roots of this process (`roots`) and the proxy `via` (ureq's own reading of the environment is not used: it
/// takes one proxy for every address and reads NO_PROXY more narrowly).
pub fn base(via: Option<&Via>) -> Builder {
    base_with(roots(), via)
}

/// `base` with the authorities `roots` (a test's).
pub fn base_with(roots: &Roots, via: Option<&Via>) -> Builder {
    ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().root_certs(RootCerts::Specific(roots.certs.clone())).build())
        .proxy(via.map(|v| v.proxy.clone()))
}

/// The settings of a request in plain http to a process of this computer, or to a machine of the same cluster by its address: never through a proxy,
/// whatever the environment says (a proxy cannot reach either, and neither is the proxy's to see), and `offline` does not stop it. Not for https: the
/// certificate authorities of `roots` are not read here, so that a program that only talks to its own children starts without reading them.
pub fn direct() -> Builder {
    ureq::Agent::config_builder().proxy(None)
}

/// The agent of `settings` (`direct`'s, with a caller's timeouts).
pub fn agent(settings: Builder) -> ureq::Agent {
    ureq::Agent::new_with_config(settings.build())
}

/// How a client finds the proxy of an address: `route` (the environment's), or a test's.
pub type Router = Box<dyn Fn(&str) -> Result<Option<Via>, String> + Send + Sync>;

/// What a request is made with: connections of one kind of settings (`tune`: its timeouts, whether a failing status is an error), direct or through the proxy of
/// each address (`route`). The connections to one place are kept and used again.
pub struct Client {
    tune: Box<dyn Fn(Builder) -> Builder + Send + Sync>,
    certs: Arc<Vec<Certificate<'static>>>,
    router: Router,
    direct: ureq::Agent,
    /// One agent for each proxy met, by its address as ureq compares them.
    proxied: Mutex<Vec<(ureq::Proxy, ureq::Agent)>>,
}

impl Client {
    /// A client of this process's authorities and the environment's proxies.
    pub fn new(tune: impl Fn(Builder) -> Builder + Send + Sync + 'static) -> Client {
        Client::with(roots(), Box::new(route), tune)
    }

    /// A client of the authorities `roots` that finds its proxies by `router`: a test's, which sets nothing in the process's environment.
    pub fn with(roots: &Roots, router: Router, tune: impl Fn(Builder) -> Builder + Send + Sync + 'static) -> Client {
        let direct = ureq::Agent::new_with_config(tune(base_with(roots, None)).build());
        Client { tune: Box::new(tune), certs: roots.certs.clone(), router, direct, proxied: Mutex::new(Vec::new()) }
    }

    /// The proxy `url` is asked through (None: directly); Err where the variable that names it holds no proxy's address.
    pub fn route(&self, url: &str) -> Result<Option<Via>, String> {
        (self.router)(url)
    }

    /// The agent of a route.
    pub fn agent(&self, via: Option<&Via>) -> ureq::Agent {
        let Some(v) = via else { return self.direct.clone() };
        let mut held = self.proxied.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, a)) = held.iter().find(|(p, _)| *p == v.proxy) {
            return a.clone();
        }
        let roots = Roots { certs: self.certs.clone(), sources: Vec::new(), problems: Vec::new() };
        let a = ureq::Agent::new_with_config((self.tune)(base_with(&roots, Some(v))).build());
        held.push((v.proxy.clone(), a.clone()));
        a
    }

    /// The agent `url` is asked through; an error where the environment's proxy is no proxy's address.
    pub fn to(&self, url: &str) -> Result<ureq::Agent, ureq::Error> {
        let via = self.route(url).map_err(|e| ureq::Error::Io(std::io::Error::other(e)))?;
        Ok(self.agent(via.as_ref()))
    }

    pub fn get(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>, ureq::Error> {
        Ok(self.to(url)?.get(url))
    }

    pub fn post(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithBody>, ureq::Error> {
        Ok(self.to(url)?.post(url))
    }
}

/// A failed request in words a user of a corporate network can act on: a certificate signed by an authority that is not trusted names the variables that add
/// one; a proxy that asks for a password, or refuses, is named (its address without the user and password). Anything else is the error's own text.
pub fn why(e: &ureq::Error, url: &str, via: Option<&Via>) -> String {
    let text = e.to_string();
    let host = parts(url).map_or_else(|| shown(url), |(_, h, _)| h);
    let through = via.map_or(String::new(), |v| format!(" through the proxy {} ({})", v.shown, v.var));
    if text.contains("UnknownIssuer") {
        return format!(
            "the certificate {host} answered with{through} is signed by an authority this computer does not trust (a proxy that inspects TLS signs with its \
             company's own): put that authority's certificate file (PEM) in SSL_CERT_FILE, or add it to the system's store"
        );
    }
    if let (ureq::Error::ConnectProxyFailed(reason), Some(v)) = (e, via) {
        return if reason.contains("407") {
            format!("the proxy {} asks for a user and a password (407): give them in its address, {}=http://USER:PASSWORD@HOST:PORT", v.shown, v.var)
        } else {
            format!("the proxy {} ({}) would not connect to {host}: {reason}", v.shown, v.var)
        };
    }
    format!("{text}{through}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env_of(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| pairs.iter().find(|(n, _)| *n == k).map(|(_, v)| v.to_string())
    }

    #[test]
    fn offline_is_the_flag_then_glyds_variable_then_the_hubs() {
        assert_eq!(offline_by(false, &env_of(&[])), None);
        assert_eq!(offline_by(true, &env_of(&[("GLYD_OFFLINE", "1")])), Some("--offline"));
        assert_eq!(offline_by(false, &env_of(&[("GLYD_OFFLINE", "true"), ("HF_HUB_OFFLINE", "1")])), Some("GLYD_OFFLINE"));
        assert_eq!(offline_by(false, &env_of(&[("HF_HUB_OFFLINE", "YES")])), Some("HF_HUB_OFFLINE"));
        for off in ["0", "", "false", "no"] {
            let e = move |k: &str| (k == "GLYD_OFFLINE").then(|| off.to_string());
            assert_eq!(offline_by(false, &e), None, "{off:?}");
        }
    }

    #[test]
    fn an_address_in_parts_and_without_its_credentials() {
        assert_eq!(parts("https://huggingface.co/api/x"), Some((true, "huggingface.co".into(), 443)));
        assert_eq!(parts("HTTP://Mirror.Corp:8080"), Some((false, "mirror.corp".into(), 8080)));
        assert_eq!(parts("http://u:p@[::1]:9/x?y"), Some((false, "::1".into(), 9)));
        assert_eq!(parts("https://[2001:db8::1]/"), Some((true, "2001:db8::1".into(), 443)));
        assert_eq!((parts("ftp://x"), parts("nothing"), parts("http:///x")), (None, None, None));
        assert_eq!(shown("http://user:p%40ss@proxy.corp:3128"), "http://proxy.corp:3128");
        assert_eq!(shown("https://tok@mirror.corp/hf?x=1"), "https://mirror.corp/hf?x=1");
        assert_eq!(shown("user:pw@proxy:8080"), "proxy:8080");
        assert_eq!(shown("https://huggingface.co"), "https://huggingface.co");
    }

    /// A folder by its file address on every system, and as Windows writes one on Windows alone; no web address, name or relative path is one.
    #[test]
    fn an_address_that_names_a_folder() {
        let of = |a: &str, windows: bool| folder_on(a, windows).map(|p| p.to_string_lossy().into_owned());
        assert_eq!(of("file:///media/usb/glyd", false).as_deref(), Some("/media/usb/glyd"));
        assert_eq!(of("file:///C:/glyd", true).as_deref(), Some("C:/glyd"));
        for p in [r"C:\glyd files", "e:/glyd", r"C:\", r"\\server\share\glyd"] {
            assert_eq!((of(p, true).as_deref(), of(p, false)), (Some(p), None));
        }
        for no in ["https://mirror.corp/glyd", "http://C:80/x", "C:glyd", "glyd", r"..\glyd", "/glyd", "ftp://x", "", "1:\\x"] {
            assert_eq!((of(no, true), of(no, false)), (None, None), "{no}");
        }
    }

    #[test]
    fn no_proxy_takes_hosts_suffixes_addresses_and_the_star() {
        let l = "localhost, .corp.example ,*.lab.example,git.example:8443,10.0.0.0/8,192.168.1.7,fd00::/8,[fd12::1]:443";
        for (host, port, direct) in [
            ("hub.corp.example", 443, true),
            ("corp.example", 443, true),
            ("notcorp.example", 443, false),
            ("a.b.lab.example", 80, true),
            ("git.example", 8443, true),
            ("git.example", 443, false),
            ("10.20.30.40", 443, true),
            ("11.0.0.1", 443, false),
            ("192.168.1.7", 80, true),
            ("192.168.1.70", 80, false),
            ("fd12::1", 443, true),
            ("fe80::1", 443, false),
            ("huggingface.co", 443, false),
        ] {
            assert_eq!(no_proxy(l, host, port), direct, "{host}:{port}");
        }
        assert!(no_proxy("*", "huggingface.co", 443));
        assert!(no_proxy("example.com", "cdn.example.com", 443)); // (a host takes the names under it, as curl reads it)
        assert!(!no_proxy("", "huggingface.co", 443));
        assert!(!no_proxy("10.0.0.0/40,x/8,[::1", "10.1.1.1", 80)); // (an entry that is no block is no match)
    }

    #[test]
    fn the_proxy_of_an_address_by_its_scheme() {
        const E: &[(&str, &str)] = &[
            ("HTTPS_PROXY", "http://alice:s3cr3t@proxy.corp:3128"),
            ("https_proxy", "http://other:1"),
            ("HTTP_PROXY", "plain.corp:8080"),
            ("ALL_PROXY", "socks5://all.corp"),
            ("NO_PROXY", "mirror.corp,.internal"),
        ];
        let e = env_of(E);
        let v = route_with("https://huggingface.co/x", &e).unwrap().unwrap();
        assert_eq!((v.var, v.shown.as_str()), ("HTTPS_PROXY", "http://proxy.corp:3128"));
        assert!(!format!("{v:?}").contains("s3cr3t") && !format!("{v:?}").contains("alice"));
        // (a proxy with no scheme is an http one; its port as written)
        let v = route_with("http://example.org/", &e).unwrap().unwrap();
        assert_eq!((v.var, v.shown.as_str()), ("HTTP_PROXY", "http://plain.corp:8080"));
        // (NO_PROXY's hosts, and this computer always)
        for direct in
            ["https://mirror.corp/x", "https://a.internal/", "http://localhost:8000/v1", "http://127.0.0.1:11434", "http://[::1]:8000/", "https://x.localhost/"]
        {
            assert!(route_with(direct, &e).unwrap().is_none(), "{direct}");
        }
        // (ALL_PROXY where the scheme's own is not set; small letters after capitals)
        const A: &[(&str, &str)] = &[("all_proxy", "socks5h://u:p@all.corp"), ("no_proxy", "")];
        let v = route_with("https://huggingface.co", &env_of(A)).unwrap().unwrap();
        assert_eq!((v.var, v.shown.as_str()), ("all_proxy", "socks5h://all.corp:1080"));
        assert!(route_with("https://huggingface.co", &env_of(&[])).unwrap().is_none());
        assert!(route_with("https://huggingface.co", &env_of(&[("NO_PROXY", "*"), ("HTTPS_PROXY", "http://p:1")])).unwrap().is_none());
    }

    /// A variable that holds no proxy's address is an error that names the variable and holds none of its value.
    #[test]
    fn a_proxy_that_is_no_address_is_said_without_its_value() {
        for bad in ["gopher://bob:hunter2@proxy", "http://bob:hunter2@", "socks9://bob:hunter2@proxy:1"] {
            let e = move |k: &str| (k == "HTTPS_PROXY").then(|| bad.to_string());
            let err = route_with("https://huggingface.co", &e).unwrap_err();
            assert!(err.starts_with("HTTPS_PROXY does not hold"), "{bad}: {err}");
            assert!(!err.contains("hunter2") && !err.contains("bob"), "{err}");
        }
    }

    /// `direct` names no proxy, whatever the environment holds: a request to this computer's own process or to a cluster's own address is never a proxy's.
    #[test]
    fn direct_settings_name_no_proxy() {
        assert!(direct().build().proxy().is_none());
        assert!(direct().timeout_global(Some(std::time::Duration::from_secs(1))).build().proxy().is_none());
    }

    fn pem(der: &[u8]) -> String {
        const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::new();
        for c in der.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
                b64.push(if i <= c.len() { T[(n >> shift & 63) as usize] as char } else { '=' });
            }
        }
        let lines: Vec<&str> = b64.as_bytes().chunks(64).map(|l| std::str::from_utf8(l).unwrap()).collect();
        format!("-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n", lines.join("\n"))
    }

    /// The roots are the built-in ones, the system's and every file and folder the four variables name, together; what cannot be read or holds no certificate
    /// is said with the variable and the path, and takes nothing else away.
    #[test]
    fn the_roots_are_every_source_together_and_a_bad_file_is_said() {
        let d = std::env::temp_dir().join(format!("glyd-net-roots-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("dir")).unwrap();
        let built: Vec<&[u8]> = webpki_root_certs::TLS_SERVER_ROOT_CERTS.iter().map(|c| c.as_ref()).collect();
        let n = built.len();
        std::fs::write(d.join("two.pem"), format!("# the company's\n{}{}", pem(built[0]), pem(built[1]))).unwrap();
        std::fs::write(d.join("one.der"), built[2]).unwrap();
        std::fs::write(d.join("dir").join("a.pem"), pem(built[3])).unwrap();
        std::fs::write(d.join("dir").join("a-again.0"), pem(built[3])).unwrap();
        std::fs::write(d.join("dir").join("README"), "not a certificate").unwrap();
        std::fs::write(d.join("key.pem"), "-----BEGIN PRIVATE KEY-----\nAAAA\n-----END PRIVATE KEY-----\n").unwrap();
        std::fs::write(d.join("text.pem"), "hello").unwrap();
        let system = || (vec![built[4].to_vec()], vec!["one entry was not read".to_string()]);
        let p = |n: &str| d.join(n).to_string_lossy().into_owned();
        let dirs = std::env::join_paths([d.join("dir"), d.join("no-such-dir")]).unwrap().to_string_lossy().into_owned();
        let vars = [("SSL_CERT_FILE", p("two.pem")), ("SSL_CERT_DIR", dirs), ("REQUESTS_CA_BUNDLE", p("one.der")), ("CURL_CA_BUNDLE", p("missing.pem"))];
        let r = roots_with(&|k| vars.iter().find(|(n, _)| *n == k).map(|(_, v)| v.clone()), &system);
        // (SSL_CERT_FILE and SSL_CERT_DIR stand in the system's store's place: it is not read, and says so)
        assert_eq!(r.certs.len(), n + 2 + 1 + 1);
        let counts: Vec<usize> = r.sources.iter().map(|s| s.1).collect();
        assert_eq!(counts, [n, 0, 2, 1, 1], "{:?}", r.sources);
        assert_eq!(r.sources[1].0, "the system's store is not read: SSL_CERT_FILE stands in its place");
        assert!(
            r.sources[2].0.starts_with("SSL_CERT_FILE ") && r.sources[3].0.starts_with("SSL_CERT_DIR ") && r.sources[4].0.starts_with("REQUESTS_CA_BUNDLE ")
        );
        assert_eq!(r.problems.len(), 2, "{:?}", r.problems);
        assert!(r.problems[0].starts_with("SSL_CERT_DIR names ") && r.problems[0].contains("no-such-dir") && r.problems[0].contains("is not a folder"));
        assert!(r.problems[1].starts_with("CURL_CA_BUNDLE names ") && r.problems[1].contains("cannot be read"), "{}", r.problems[1]);
        // (the other two variables add to the system's store, which is read, and what it could not read is said)
        let bundle = p("one.der");
        let r = roots_with(&|k| (k == "REQUESTS_CA_BUNDLE").then(|| bundle.clone()), &system);
        assert_eq!(r.sources.iter().map(|s| s.1).collect::<Vec<_>>(), [n, 1, 1], "{:?}", r.sources);
        assert_eq!(r.problems, ["the system's certificate store: one entry was not read"]);
        // (a file with no certificate in it: a key, plain text; a variable that is set and empty names nothing)
        for (file, why) in [("key.pem", "holds no certificate"), ("text.pem", "holds no certificate")] {
            let path = p(file);
            let r = roots_with(&|k| (k == "SSL_CERT_FILE").then(|| path.clone()).or_else(|| (k == "CURL_CA_BUNDLE").then(String::new)), &|| {
                (Vec::new(), Vec::new())
            });
            assert_eq!((r.certs.len(), r.problems.len()), (n, 1), "{file}");
            assert!(r.problems[0].contains(why) && r.problems[0].contains(file), "{}", r.problems[0]);
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_failure_says_what_to_set_and_never_the_proxys_password() {
        let e = |k: &str| (k == "HTTPS_PROXY").then(|| "http://alice:s3cr3t@proxy.corp:3128".to_string());
        let via = route_with("https://huggingface.co/x", &e).unwrap();
        let tls = ureq::Error::Io(std::io::Error::other("invalid peer certificate: UnknownIssuer"));
        let m = why(&tls, "https://huggingface.co/x", via.as_ref());
        assert!(m.contains("huggingface.co") && m.contains("SSL_CERT_FILE") && m.contains("http://proxy.corp:3128 (HTTPS_PROXY)"), "{m}");
        let auth = ureq::Error::ConnectProxyFailed("proxy server responded 407/Proxy Authentication Required".into());
        let m407 = why(&auth, "https://huggingface.co/x", via.as_ref());
        assert!(m407.contains("407") && m407.contains("HTTPS_PROXY=http://USER:PASSWORD@HOST:PORT"), "{m407}");
        let refused = why(&ureq::Error::ConnectProxyFailed("proxy server responded 403/Forbidden".into()), "https://huggingface.co/x", via.as_ref());
        assert!(refused.contains("would not connect to huggingface.co"), "{refused}");
        let other = why(&ureq::Error::HostNotFound, "https://huggingface.co/x", via.as_ref());
        for m in [m, m407, refused, other] {
            assert!(!m.contains("s3cr3t") && !m.contains("alice"), "{m}");
        }
        assert_eq!(why(&ureq::Error::HostNotFound, "https://huggingface.co/x", None), ureq::Error::HostNotFound.to_string());
    }
}
