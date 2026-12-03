//! A corporate network for tests, with nothing of the process's environment set and nothing asked of a real network: a proxy that inspects TLS (it takes
//! CONNECT, answers the client itself with a certificate its own authority signed for the hosts it was made for, and passes each request on to one server on
//! this computer), the authority made on the spot. A test gives a `Client` the proxy's `router` and its `roots` (`Client::with`), or the built-in roots alone to
//! see the proxy's certificate refused.

use crate::{route_with, Roots, Router};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

pub fn base64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for (i, shift) in [18, 12, 6, 0].into_iter().enumerate() {
            out.push(if i <= c.len() { T[(n >> shift & 63) as usize] as char } else { '=' });
        }
    }
    out
}

/// A certificate (DER) as a PEM file's text.
pub fn pem(der: &[u8]) -> String {
    let b64 = base64(der);
    let lines: Vec<&str> = b64.as_bytes().chunks(64).map(|l| std::str::from_utf8(l).unwrap()).collect();
    format!("-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n", lines.join("\n"))
}

/// One request's (or answer's) head off a connection: its first line and its headers (names in small letters). None at the connection's end.
pub fn head(r: &mut impl BufRead) -> Option<(String, Vec<(String, String)>)> {
    let mut first = String::new();
    if r.read_line(&mut first).ok()? == 0 {
        return None;
    }
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        if r.read_line(&mut line).ok()? == 0 {
            return None;
        }
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    Some((first.trim_end().to_string(), headers))
}

pub fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// The proxy: where it listens, its authority's certificate, and what it was asked.
pub struct Proxy {
    pub port: u16,
    /// The authority's certificate (DER): what a client must trust.
    pub authority: Vec<u8>,
    pub connections: Arc<AtomicUsize>,
    /// Each CONNECT's target (`host:port`) and the Proxy-Authorization it came with.
    pub connects: Arc<Mutex<Vec<(String, Option<String>)>>>,
    login: Option<(String, String)>,
}

impl Proxy {
    /// The proxy's address as a variable holds it, with its user and password where it has them.
    pub fn address(&self) -> String {
        match &self.login {
            Some((user, password)) => format!("http://{user}:{password}@127.0.0.1:{}", self.port),
            None => format!("http://127.0.0.1:{}", self.port),
        }
    }

    /// A router that sends every address but this computer's own through the proxy, as HTTPS_PROXY and HTTP_PROXY set to `address` do; `no_proxy`: NO_PROXY's
    /// list.
    pub fn router(&self, address: String, no_proxy: &'static str) -> Router {
        Box::new(move |url| {
            route_with(url, &|k| match k {
                "HTTPS_PROXY" | "HTTP_PROXY" => Some(address.clone()),
                "NO_PROXY" => Some(no_proxy.to_string()),
                _ => None,
            })
        })
    }

    /// The built-in authorities and the proxy's own: what a computer of this network trusts once its variable names the authority.
    pub fn roots(&self) -> Roots {
        Roots::built_in_and(std::slice::from_ref(&self.authority))
    }
}

/// A proxy that inspects TLS for `hosts` and passes every request to the server at 127.0.0.1:`upstream`, whatever host it names; a CONNECT to a port other
/// than 443 is passed on in plain. `login`: the user and password it asks for (407 without them).
pub fn proxy(upstream: u16, hosts: &[&str], login: Option<(&str, &str)>) -> Proxy {
    use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair, KeyUsagePurpose};
    let ca_key = KeyPair::generate().unwrap();
    let mut ca = CertificateParams::new(Vec::<String>::new()).unwrap();
    ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::DigitalSignature, KeyUsagePurpose::CrlSign];
    ca.distinguished_name.push(DnType::CommonName, "The test company's inspecting proxy");
    let authority = ca.self_signed(&ca_key).unwrap().der().to_vec();
    let issuer = Issuer::new(ca, ca_key);
    let leaf_key = KeyPair::generate().unwrap();
    let leaf = CertificateParams::new(hosts.iter().map(|h| h.to_string()).collect::<Vec<_>>()).unwrap().signed_by(&leaf_key, &issuer).unwrap().der().to_vec();
    let key = rustls::pki_types::PrivateKeyDer::Pkcs8(rustls::pki_types::PrivatePkcs8KeyDer::from(leaf_key.serialize_der()));
    let tls = Arc::new(
        rustls::ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(vec![rustls::pki_types::CertificateDer::from(leaf)], key)
            .unwrap(),
    );
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let login = login.map(|(u, p)| (u.to_string(), p.to_string()));
    let p = Proxy {
        port: listener.local_addr().unwrap().port(),
        authority,
        connections: Arc::new(AtomicUsize::new(0)),
        connects: Arc::new(Mutex::new(Vec::new())),
        login: login.clone(),
    };
    let (connections, connects) = (p.connections.clone(), p.connects.clone());
    let wanted = login.map(|(u, p)| format!("Basic {}", base64(format!("{u}:{p}").as_bytes())));
    std::thread::spawn(move || {
        for mut s in listener.incoming().flatten() {
            connections.fetch_add(1, Ordering::SeqCst);
            let (connects, tls, wanted) = (connects.clone(), tls.clone(), wanted.clone());
            std::thread::spawn(move || {
                let Some((first, headers)) = head(&mut BufReader::new(s.try_clone().unwrap())) else { return };
                let target = first.split_whitespace().nth(1).unwrap_or("").to_string();
                let auth = header(&headers, "proxy-authorization").map(str::to_string);
                connects.lock().unwrap().push((target.clone(), auth.clone()));
                if wanted.is_some() && auth != wanted {
                    let _ = s.write_all(b"HTTP/1.1 407 Proxy Authentication Required\r\nContent-Length: 0\r\n\r\n");
                    return;
                }
                if !first.starts_with("CONNECT ") || s.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n").is_err() {
                    return;
                }
                if target.ends_with(":443") {
                    let Ok(conn) = rustls::ServerConnection::new(tls) else { return };
                    relay(rustls::StreamOwned::new(conn, s), upstream);
                } else {
                    relay(s, upstream);
                }
            });
        }
    });
    p
}

/// The requests of one client connection passed to the server, one at a time, each answer passed back whole. A request that asks for `100 Continue` is told
/// to go on by the proxy itself.
fn relay(client: impl Read + Write, upstream: u16) {
    /// A reader over a stream that cannot be split in two (TLS).
    struct Shared<S>(Arc<Mutex<S>>);
    impl<S: Read> Read for Shared<S> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().read(buf)
        }
    }
    let length = |headers: &[(String, String)]| header(headers, "content-length").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let client = Arc::new(Mutex::new(client));
    let mut from_client = BufReader::new(Shared(client.clone()));
    let Ok(mut up) = TcpStream::connect(("127.0.0.1", upstream)) else { return };
    let mut from_up = BufReader::new(up.try_clone().unwrap());
    while let Some((first, headers)) = head(&mut from_client) {
        if header(&headers, "expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
            let mut c = client.lock().unwrap();
            if c.write_all(b"HTTP/1.1 100 Continue\r\n\r\n").and_then(|()| c.flush()).is_err() {
                return;
            }
        }
        let mut body = vec![0u8; length(&headers)];
        if from_client.read_exact(&mut body).is_err() {
            return;
        }
        let mut request = format!("{first}\r\n");
        for (k, v) in headers.iter().filter(|(k, _)| k != "expect") {
            request += &format!("{k}: {v}\r\n");
        }
        if up.write_all((request + "\r\n").as_bytes()).and_then(|()| up.write_all(&body)).is_err() {
            return;
        }
        let Some((status, headers)) = head(&mut from_up) else { return };
        let mut body = vec![0u8; if first.starts_with("HEAD ") { 0 } else { length(&headers) }];
        if from_up.read_exact(&mut body).is_err() {
            return;
        }
        let mut answer = format!("{status}\r\n");
        for (k, v) in &headers {
            answer += &format!("{k}: {v}\r\n");
        }
        let mut c = client.lock().unwrap();
        if c.write_all((answer + "\r\n").as_bytes()).and_then(|()| c.write_all(&body)).and_then(|()| c.flush()).is_err() {
            return;
        }
    }
}

/// A request a test's server was sent.
#[derive(Clone, Debug)]
pub struct Asked {
    pub method: String,
    /// The path with its query, as the request line holds it.
    pub target: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Asked {
    pub fn header(&self, name: &str) -> Option<&str> {
        header(&self.headers, name)
    }
}

/// A server in plain http on this computer, the far side of a `proxy`: what it was sent, and how many connections it took.
pub struct Server {
    pub port: u16,
    pub connections: Arc<AtomicUsize>,
    pub asked: Arc<Mutex<Vec<Asked>>>,
}

/// A server that answers each request with what `answer` makes of it: (the status line's end, as in `200 OK`; headers; the body). Content-Length is added.
pub fn server(answer: impl Fn(&Asked) -> (String, Vec<(String, String)>, Vec<u8>) + Send + Sync + 'static) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let s = Server { port: listener.local_addr().unwrap().port(), connections: Arc::new(AtomicUsize::new(0)), asked: Arc::new(Mutex::new(Vec::new())) };
    let (connections, asked, answer) = (s.connections.clone(), s.asked.clone(), Arc::new(answer));
    std::thread::spawn(move || {
        for mut c in listener.incoming().flatten() {
            connections.fetch_add(1, Ordering::SeqCst);
            let (asked, answer) = (asked.clone(), answer.clone());
            std::thread::spawn(move || {
                let mut r = BufReader::new(c.try_clone().unwrap());
                while let Some((first, headers)) = head(&mut r) {
                    let mut words = first.split_whitespace();
                    let (method, target) = (words.next().unwrap_or("").to_string(), words.next().unwrap_or("").to_string());
                    let mut body = vec![0u8; header(&headers, "content-length").and_then(|v| v.parse().ok()).unwrap_or(0)];
                    if r.read_exact(&mut body).is_err() {
                        return;
                    }
                    let request = Asked { method, target, headers, body };
                    let (status, headers, body) = answer(&request);
                    let head_only = request.method == "HEAD";
                    asked.lock().unwrap().push(request);
                    let mut out = format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n", body.len());
                    for (k, v) in headers {
                        out += &format!("{k}: {v}\r\n");
                    }
                    if c.write_all((out + "\r\n").as_bytes()).and_then(|()| if head_only { Ok(()) } else { c.write_all(&body) }).is_err() {
                        return;
                    }
                }
            });
        }
    });
    s
}
