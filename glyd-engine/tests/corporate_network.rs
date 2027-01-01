//! A corporate network, made here (#252): a proxy that inspects TLS (it takes CONNECT, answers the client itself with a certificate its own authority signed for
//! the host asked for, and passes the requests on) in front of a Hub in miniature, with `glyd-engine pull` run against them as a user of such a network runs
//! it. The authority is made in the test. What is held: a pull through the proxy fails in words that say what to set while the proxy's authority is not
//! trusted, and comes through whole once any of the variables names it; NO_PROXY's hosts are asked past the proxy; the proxy's user and password, and the Hub's
//! token, are in nothing the program prints; the token does not go in plain http through a proxy; and offline nothing connects anywhere, and a model that is
//! not on the computer is refused with what to copy where.

use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

const REPO: &str = "google/gemma-4-12B-it";
const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
/// The Hub as the client names it: a name no DNS answers, which the proxy takes for the Hub in miniature.
const HUB_HOST: &str = "hub.test";
const USER: &str = "alice";
const PASSWORD: &str = "s3cr3t-Pw0rd";
const TOKEN: &str = "hf_AbCdEfGhIjKlMnOpQrStUvWxYz012345";

fn base64(bytes: &[u8]) -> String {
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

fn pem(der: &[u8]) -> String {
    let b64 = base64(der);
    let lines: Vec<&str> = b64.as_bytes().chunks(64).map(|l| std::str::from_utf8(l).unwrap()).collect();
    format!("-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n", lines.join("\n"))
}

/// One request's head off a connection: its first line and its headers (names in small letters). None at the connection's end.
fn head(r: &mut impl BufRead) -> Option<(String, Vec<(String, String)>)> {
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

fn header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

// ---- the Hub in miniature ------------------------------------------------------------------------------------------------------------------------------------

/// A Hub that holds one repo, in plain http on this computer: its listing and its files (by ranges too). It counts its connections and notes each request's path
/// and the Authorization it came with.
struct Hub {
    port: u16,
    connections: Arc<AtomicUsize>,
    asked: Arc<Mutex<Vec<(String, Option<String>)>>>,
    files: Arc<Vec<(&'static str, Vec<u8>)>>,
}

fn hub() -> Hub {
    let config = std::fs::read(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gemma4_12b_config.json")).unwrap();
    let weights: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
    let files = Arc::new(vec![("config.json", config), ("tokenizer.json", b"{\"version\":\"1.0\"}".to_vec()), ("model.safetensors", weights)]);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let h = Hub { port: listener.local_addr().unwrap().port(), connections: Arc::new(AtomicUsize::new(0)), asked: Arc::new(Mutex::new(Vec::new())), files };
    let (connections, asked, files) = (h.connections.clone(), h.asked.clone(), h.files.clone());
    std::thread::spawn(move || {
        for s in listener.incoming().flatten() {
            connections.fetch_add(1, Ordering::SeqCst);
            let (asked, files) = (asked.clone(), files.clone());
            std::thread::spawn(move || answer(s, &asked, &files));
        }
    });
    h
}

fn answer(mut s: TcpStream, asked: &Mutex<Vec<(String, Option<String>)>>, files: &[(&'static str, Vec<u8>)]) {
    let mut r = BufReader::new(glyd_engine::os::another(&s).unwrap());
    while let Some((first, headers)) = head(&mut r) {
        let path = first.split_whitespace().nth(1).unwrap_or("").to_string();
        asked.lock().unwrap().push((path.clone(), header(&headers, "authorization").map(str::to_string)));
        let mut send = |status: &str, extra: &str, body: &[u8]| {
            let _ = s.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra}\r\n", body.len()).as_bytes());
            let _ = s.write_all(body);
        };
        if path == format!("/api/models/{REPO}/revision/main?blobs=true") {
            let siblings: Vec<String> = files
                .iter()
                .map(|(name, bytes)| {
                    let sha: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
                    if name.ends_with(".safetensors") {
                        format!("{{\"rfilename\":\"{name}\",\"size\":{0},\"lfs\":{{\"sha256\":\"{sha}\",\"size\":{0}}}}}", bytes.len())
                    } else {
                        format!("{{\"rfilename\":\"{name}\",\"size\":{},\"blobId\":\"{}\"}}", bytes.len(), &sha[..40])
                    }
                })
                .collect();
            send("200 OK", "Content-Type: application/json\r\n", format!("{{\"sha\":\"{COMMIT}\",\"siblings\":[{}]}}", siblings.join(",")).as_bytes());
            continue;
        }
        let file =
            path.strip_prefix(&format!("/{REPO}/resolve/")).and_then(|rest| rest.split_once('/')).and_then(|(_, name)| files.iter().find(|(n, _)| *n == name));
        match (file, header(&headers, "range").and_then(|v| v.strip_prefix("bytes=")).and_then(|v| v.split_once('-'))) {
            (None, _) => send("404 Not Found", "", b""),
            (Some((_, bytes)), None) => send("200 OK", "", bytes),
            (Some((_, bytes)), Some((a, b))) => {
                let a: usize = a.parse().unwrap();
                let b: usize = b.parse::<usize>().unwrap().min(bytes.len() - 1);
                send("206 Partial Content", &format!("Content-Range: bytes {a}-{b}/{}\r\n", bytes.len()), &bytes[a..=b]);
            }
        }
    }
}

// ---- the proxy -----------------------------------------------------------------------------------------------------------------------------------------------

/// A proxy that inspects TLS: a CONNECT to port 443 is answered with a certificate its own authority signs for the host asked for, and the requests inside are
/// passed to `upstream` (the Hub in miniature) whatever host they name; a CONNECT to another port is passed on as it is, in plain. It counts its connections
/// and notes each CONNECT's target and the Proxy-Authorization it came with.
struct Proxy {
    port: u16,
    /// The authority's certificate (DER): what a client must trust.
    authority: Vec<u8>,
    connections: Arc<AtomicUsize>,
    connects: Arc<Mutex<Vec<(String, Option<String>)>>>,
}

fn proxy(upstream: u16) -> Proxy {
    use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair, KeyUsagePurpose};
    let ca_key = KeyPair::generate().unwrap();
    let mut ca = CertificateParams::new(Vec::<String>::new()).unwrap();
    ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    ca.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::DigitalSignature, KeyUsagePurpose::CrlSign];
    ca.distinguished_name.push(DnType::CommonName, "The test company's inspecting proxy");
    let authority = ca.self_signed(&ca_key).unwrap().der().to_vec();
    let issuer = Issuer::new(ca, ca_key);
    // (the one host this network's clients ask for)
    let leaf_key = KeyPair::generate().unwrap();
    let leaf = CertificateParams::new(vec![HUB_HOST.to_string()]).unwrap().signed_by(&leaf_key, &issuer).unwrap().der().to_vec();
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
    let p = Proxy {
        port: listener.local_addr().unwrap().port(),
        authority,
        connections: Arc::new(AtomicUsize::new(0)),
        connects: Arc::new(Mutex::new(Vec::new())),
    };
    let (connections, connects) = (p.connections.clone(), p.connects.clone());
    std::thread::spawn(move || {
        for mut s in listener.incoming().flatten() {
            connections.fetch_add(1, Ordering::SeqCst);
            let (connects, tls) = (connects.clone(), tls.clone());
            std::thread::spawn(move || {
                let Some((first, headers)) = head(&mut BufReader::new(glyd_engine::os::another(&s).unwrap())) else { return };
                let target = first.split_whitespace().nth(1).unwrap_or("").to_string();
                let auth = header(&headers, "proxy-authorization").map(str::to_string);
                connects.lock().unwrap().push((target.clone(), auth.clone()));
                // (this proxy knows one user)
                if auth.as_deref() != Some(&format!("Basic {}", base64(format!("{USER}:{PASSWORD}").as_bytes()))) {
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

/// The requests of one client connection passed to the Hub in miniature, one at a time, each answer passed back whole.
fn relay(client: impl Read + Write, upstream: u16) {
    /// A reader and a writer over one stream that cannot be split in two (TLS).
    struct Shared<S>(Arc<Mutex<S>>);
    impl<S: Read> Read for Shared<S> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().read(buf)
        }
    }
    let client = Arc::new(Mutex::new(client));
    let mut from_client = BufReader::new(Shared(client.clone()));
    let Ok(mut up) = TcpStream::connect(("127.0.0.1", upstream)) else { return };
    let mut from_up = BufReader::new(glyd_engine::os::another(&up).unwrap());
    while let Some((first, headers)) = head(&mut from_client) {
        let mut request = format!("{first}\r\n");
        for (k, v) in &headers {
            request += &format!("{k}: {v}\r\n");
        }
        if up.write_all((request + "\r\n").as_bytes()).is_err() {
            return;
        }
        let Some((status, headers)) = head(&mut from_up) else { return };
        let mut body = vec![0u8; header(&headers, "content-length").and_then(|v| v.parse().ok()).unwrap_or(0)];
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

// ---- the program ---------------------------------------------------------------------------------------------------------------------------------------------

/// A folder for one test: the Hub's cache and the program's own, and nothing of the account that runs the tests.
fn world(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("glyd-corporate-network-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `glyd-engine ARGS` with `env` and nothing else that names a proxy, an authority, a Hub or a token: (whether it succeeded, everything it printed).
fn glyd(d: &Path, args: &[&str], env: &[(&str, String)]) -> (bool, String) {
    let mut c = Command::new(env!("CARGO_BIN_EXE_glyd-engine"));
    c.args(args);
    for k in [
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "HF_ENDPOINT",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "HF_TOKEN_PATH",
        "HF_HUB_OFFLINE",
        "GLYD_OFFLINE",
        "GLYD_MODELS",
    ] {
        c.env_remove(k);
    }
    c.env("HF_HOME", d.join("hf"))
        .env("HF_HUB_CACHE", d.join("hub"))
        .env("GLYD_CACHE", d.join("cache"))
        .env("GLYD_NO_REFRESH", "1")
        .env("GLYD_NO_UPDATE_CHECK", "1")
        .env("GLYD_NO_PROBE", "1")
        .env("GLYD_IPV4", "1");
    for (k, v) in env {
        c.env(k, v);
    }
    let o = c.output().unwrap();
    (o.status.success(), format!("{}{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr)))
}

fn proxy_address(p: &Proxy) -> String {
    format!("http://{USER}:{PASSWORD}@127.0.0.1:{}", p.port)
}

/// Nothing the program printed holds the proxy's user or password, the token, or the proxy's credentials as the CONNECT carries them.
fn no_secrets(printed: &str) {
    for secret in [USER, PASSWORD, TOKEN, &base64(format!("{USER}:{PASSWORD}").as_bytes())] {
        assert!(!printed.contains(secret), "{secret} is in what the program printed:\n{printed}");
    }
}

fn snapshot(d: &Path) -> PathBuf {
    d.join("hub").join(format!("models--{}", REPO.replace('/', "--"))).join("snapshots").join(COMMIT)
}

#[test]
fn a_pull_through_an_inspecting_proxy_needs_its_authority_and_then_comes_through() {
    let h = hub();
    let p = proxy(h.port);
    let d = world("pull");
    let ca = d.join("company-ca.pem");
    std::fs::write(&ca, pem(&p.authority)).unwrap();
    let through = vec![("HTTPS_PROXY", proxy_address(&p)), ("HF_ENDPOINT", format!("https://{HUB_HOST}")), ("HF_TOKEN", TOKEN.to_string())];

    // the built-in roots and the system's alone: the proxy's certificate is refused, in words that say what to set
    let (ok, printed) = glyd(&d, &["pull", REPO], &through);
    assert!(!ok, "{printed}");
    assert!(printed.contains("signed by an authority this computer does not trust") && printed.contains("SSL_CERT_FILE"), "{printed}");
    assert!(printed.contains(&format!("through the proxy http://127.0.0.1:{} (HTTPS_PROXY)", p.port)), "{printed}");
    no_secrets(&printed);
    assert!(
        p.connections.load(Ordering::SeqCst) > 0 && h.asked.lock().unwrap().is_empty(),
        "nothing was asked of the Hub over a connection that was not trusted"
    );
    assert!(!snapshot(&d).join("model.safetensors").exists());

    // the authority named by each of the variables in turn: the pull comes through whole, the proxy was given its user and password, the Hub its token
    let folder = d.join("company-certs");
    std::fs::create_dir_all(&folder).unwrap();
    std::fs::write(folder.join("ca.crt"), pem(&p.authority)).unwrap();
    let der = d.join("company-ca.der");
    std::fs::write(&der, &p.authority).unwrap();
    for (var, value) in [("SSL_CERT_FILE", &ca), ("SSL_CERT_DIR", &folder), ("REQUESTS_CA_BUNDLE", &ca), ("CURL_CA_BUNDLE", &der)] {
        let _ = std::fs::remove_dir_all(d.join("hub"));
        h.asked.lock().unwrap().clear();
        let mut env = through.clone();
        env.push((var, value.to_string_lossy().into_owned()));
        let (ok, printed) = glyd(&d, &["pull", REPO], &env);
        assert!(ok, "{var}: {printed}");
        no_secrets(&printed);
        for (name, bytes) in h.files.iter() {
            assert_eq!(&std::fs::read(snapshot(&d).join(name)).unwrap(), bytes, "{var}: {name}");
        }
        let asked = h.asked.lock().unwrap();
        assert!(asked.iter().any(|(path, _)| path.ends_with("/model.safetensors")), "{var}: {asked:?}");
        assert!(asked.iter().all(|(_, auth)| auth.as_deref() == Some(&format!("Bearer {TOKEN}"))), "{var}: the token goes to the Hub over TLS: {asked:?}");
    }
    let connects = p.connects.lock().unwrap();
    assert!(connects.iter().all(|(target, auth)| target == &format!("{HUB_HOST}:443") && auth.is_some()), "{connects:?}");
    drop(connects);

    // a proxy that is given no user and password says 407, and the program says where they go
    let mut bare = through.clone();
    bare[0].1 = format!("http://127.0.0.1:{}", p.port);
    bare.push(("SSL_CERT_FILE", ca.to_string_lossy().into_owned()));
    let _ = std::fs::remove_dir_all(d.join("hub"));
    let (ok, printed) = glyd(&d, &["pull", REPO], &bare);
    assert!(!ok && printed.contains("asks for a user and a password (407)") && printed.contains("HTTPS_PROXY=http://USER:PASSWORD@HOST:PORT"), "{printed}");
    no_secrets(&printed);

    // a file that is named and is not there is said, and adds nothing
    let mut missing = through.clone();
    missing.push(("SSL_CERT_FILE", d.join("no-such-file.pem").to_string_lossy().into_owned()));
    let (ok, printed) = glyd(&d, &["pull", REPO], &missing);
    assert!(!ok && printed.contains("SSL_CERT_FILE names ") && printed.contains("no-such-file.pem") && printed.contains("cannot be read"), "{printed}");
    no_secrets(&printed);

    // the model that came through the proxy runs offline with nothing asked of anyone
    let _ = std::fs::remove_dir_all(d.join("hub"));
    let mut env = through.clone();
    env.push(("SSL_CERT_FILE", ca.to_string_lossy().into_owned()));
    assert!(glyd(&d, &["pull", REPO], &env).0);
    let (hub_before, proxy_before) = (h.connections.load(Ordering::SeqCst), p.connections.load(Ordering::SeqCst));
    let (ok, printed) = glyd(&d, &["fit", REPO, "--machine", "rtx4090", "--offline"], &env);
    assert!(ok, "{printed}");
    assert_eq!(
        (h.connections.load(Ordering::SeqCst), p.connections.load(Ordering::SeqCst)),
        (hub_before, proxy_before),
        "offline, something connected: {printed}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn no_proxy_goes_past_the_proxy() {
    let h = hub();
    let p = proxy(h.port);
    let d = world("no-proxy");
    let ca = d.join("company-ca.pem");
    std::fs::write(&ca, pem(&p.authority)).unwrap();
    let env = |no_proxy: &str| {
        vec![
            ("HTTPS_PROXY", proxy_address(&p)),
            ("HF_ENDPOINT", format!("https://{HUB_HOST}")),
            ("SSL_CERT_FILE", ca.to_string_lossy().into_owned()),
            ("NO_PROXY", no_proxy.to_string()),
        ]
    };
    // (the Hub's host by name, by the domain it is under, and every host: asked directly, where no DNS answers the name, and the proxy hears nothing)
    for list in [HUB_HOST, "localhost, .test", "*"] {
        let (ok, printed) = glyd(&d, &["pull", REPO], &env(list));
        assert!(!ok, "NO_PROXY={list}: {printed}");
        assert_eq!(p.connections.load(Ordering::SeqCst), 0, "NO_PROXY={list}: the proxy was asked: {printed}");
        assert!(!printed.contains("through the proxy"), "{printed}");
        no_secrets(&printed);
    }
    // (a list that does not name it: through the proxy, and the pull comes through)
    let (ok, printed) = glyd(&d, &["pull", REPO], &env("example.com,.internal"));
    assert!(ok && p.connections.load(Ordering::SeqCst) > 0, "{printed}");
    // (this computer itself is never asked through a proxy: the Hub in miniature at its own address, in plain, with every proxy variable set)
    let asked = p.connections.load(Ordering::SeqCst);
    let _ = std::fs::remove_dir_all(d.join("hub"));
    let direct = vec![("HTTP_PROXY", proxy_address(&p)), ("ALL_PROXY", proxy_address(&p)), ("HF_ENDPOINT", format!("http://127.0.0.1:{}", h.port))];
    let (ok, printed) = glyd(&d, &["pull", REPO], &direct);
    assert!(ok, "{printed}");
    assert_eq!(p.connections.load(Ordering::SeqCst), asked);
    let _ = std::fs::remove_dir_all(&d);
}

/// A mirror in plain http, asked through a proxy: the pull works (HTTP_PROXY is the proxy of an http address), and the token is not sent, which the program says.
#[test]
fn the_token_does_not_go_in_plain_http_through_a_proxy() {
    let h = hub();
    let p = proxy(h.port);
    let d = world("plain");
    let env = vec![("HTTP_PROXY", proxy_address(&p)), ("HF_ENDPOINT", format!("http://{HUB_HOST}")), ("HF_TOKEN", TOKEN.to_string())];
    let (ok, printed) = glyd(&d, &["pull", REPO], &env);
    assert!(ok, "{printed}");
    assert!(printed.contains("the token is not sent to"), "{printed}");
    no_secrets(&printed);
    let asked = h.asked.lock().unwrap();
    assert!(!asked.is_empty() && asked.iter().all(|(_, auth)| auth.is_none()), "{asked:?}");
    assert!(p.connects.lock().unwrap().iter().all(|(target, _)| target == &format!("{HUB_HOST}:80")));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn offline_nothing_connects_and_a_model_that_is_not_here_is_refused_with_what_to_copy() {
    let h = hub();
    let p = proxy(h.port);
    let d = world("offline");
    let reachable = vec![("HF_ENDPOINT", format!("http://127.0.0.1:{}", h.port)), ("HTTPS_PROXY", proxy_address(&p)), ("HTTP_PROXY", proxy_address(&p))];
    for (args, var) in [
        (vec!["pull", REPO, "--offline"], None),
        (vec!["pull", REPO], Some("GLYD_OFFLINE")),
        (vec!["pull", REPO], Some("HF_HUB_OFFLINE")),
        (vec!["fit", REPO, "--machine", "rtx4090"], Some("GLYD_OFFLINE")),
    ] {
        let mut env = reachable.clone();
        if let Some(v) = var {
            env.push((v, "1".to_string()));
        }
        let (ok, printed) = glyd(&d, &args, &env);
        assert!(!ok, "{args:?} {var:?}: {printed}");
        if args[0] == "pull" {
            let by = var.unwrap_or("--offline");
            assert!(printed.contains(&format!("{REPO} is not on this computer, and nothing is downloaded offline ({by})")), "{printed}");
            let cache = d.join("hub");
            assert!(
                printed.contains(&format!("glyd pull {REPO}"))
                    && printed.contains("copy its folder models--google--gemma-4-12B-it")
                    && printed.contains(&*cache.to_string_lossy()),
                "{printed}"
            );
        }
        no_secrets(&printed);
    }
    assert_eq!((h.connections.load(Ordering::SeqCst), p.connections.load(Ordering::SeqCst)), (0, 0), "offline, something connected");
    // (the same model, not offline: it is there to be had)
    assert!(glyd(&d, &["pull", REPO], &reachable).0);
    let asked = h.connections.load(Ordering::SeqCst);
    assert!(asked > 0);
    // (here now: a pull offline has nothing to fetch and says so; with a file of the folder gone, the file is named and the command that fetches it)
    let (ok, printed) = glyd(&d, &["pull", REPO, "--offline"], &reachable);
    assert!(ok && printed.contains(&format!("{REPO} is on this computer already")), "{printed}");
    let snapshots = d.join("hub").join("models--google--gemma-4-12B-it").join("snapshots");
    let snapshot = std::fs::read_dir(&snapshots).unwrap().next().unwrap().unwrap().path();
    std::fs::remove_file(snapshot.join("config.json")).unwrap();
    for args in [vec!["pull", REPO, "--offline"], vec!["fit", REPO, "--machine", "rtx4090", "--offline"]] {
        let (ok, printed) = glyd(&d, &args, &reachable);
        assert!(!ok && printed.contains(&format!("{REPO} isn't fully downloaded: ")) && printed.contains("config.json is missing in"), "{args:?}: {printed}");
        let rest = format!("To download the rest: glyd pull {REPO} (--offline keeps this command off the network)");
        assert!(printed.contains(&rest) && !printed.contains("not a model on"), "{args:?}: {printed}");
    }
    assert_eq!(h.connections.load(Ordering::SeqCst), asked, "offline, something connected");
    // (and that command fetches it)
    assert!(glyd(&d, &["pull", REPO], &reachable).0 && snapshot.join("config.json").exists());
    let _ = std::fs::remove_dir_all(&d);
}
