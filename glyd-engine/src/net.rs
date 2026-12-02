//! Every connection this program makes to another computer trusts the same certificate authorities (`roots`): the built-in ones, the operating system's
//! store, and every certificate of the files and folders that SSL_CERT_FILE, SSL_CERT_DIR, REQUESTS_CA_BUNDLE and CURL_CA_BUNDLE name, together, for a
//! network whose proxy answers with certificates of its company's own authority. A file that cannot be read, or holds no certificate, is said.
//!
//! A `Client` is the only maker of connections: no other file builds a `ureq` agent (a test of this file reads the sources for it).

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use ureq::tls::{Certificate, PemItem, RootCerts, TlsConfig};

/// The environment as a function, so that a test gives its own.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

fn process_env(k: &str) -> Option<String> {
    std::env::var(k).ok()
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
    let (os, os_problems) = system();
    sources.push(("the system's store".to_string(), os.len()));
    problems.extend(os_problems.into_iter().map(|p| format!("the system's certificate store: {p}")));
    certs.extend(os.iter().map(|d| Certificate::from_der(d).to_owned()));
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

/// The operating system's store: Windows' and macOS's own, a Linux distribution's bundle. (Where SSL_CERT_FILE or SSL_CERT_DIR is set this reads those in the
/// store's place, as OpenSSL does; they are read by `roots_with` either way, and the built-in roots are always there.)
fn system_store() -> (Vec<Vec<u8>>, Vec<String>) {
    let r = rustls_native_certs::load_native_certs();
    (r.certs.iter().map(|c| c.as_ref().to_vec()).collect(), r.errors.iter().map(|e| e.to_string()).collect())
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

/// The settings every connection starts from: the roots of `roots` and the program's name.
pub fn base() -> Builder {
    ureq::Agent::config_builder()
        .tls_config(TlsConfig::builder().root_certs(RootCerts::Specific(roots().certs.clone())).build())
        .user_agent(concat!("glyd-engine/", env!("CARGO_PKG_VERSION")))
}

/// What a request is made with: connections of one kind of settings (`tune`: its timeouts, whether a failing status is an error), kept and used again.
pub struct Client {
    agent: ureq::Agent,
}

impl Client {
    pub fn new(tune: impl Fn(Builder) -> Builder) -> Client {
        Client { agent: ureq::Agent::new_with_config(tune(base()).build()) }
    }

    pub fn agent(&self) -> ureq::Agent {
        self.agent.clone()
    }

    pub fn get(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithoutBody>, ureq::Error> {
        Ok(self.agent.get(url))
    }

    pub fn post(&self, url: &str) -> Result<ureq::RequestBuilder<ureq::typestate::WithBody>, ureq::Error> {
        Ok(self.agent.post(url))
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

/// A failed request in words a user of a corporate network can act on: a certificate signed by an authority that is not trusted names the variable that adds
/// one. Anything else is the error's own text.
pub fn why(e: &ureq::Error, url: &str) -> String {
    let text = e.to_string();
    if text.contains("UnknownIssuer") {
        let host = parts(url).map_or_else(|| shown(url), |(_, h, _)| h);
        return format!(
            "the certificate {host} answered with is signed by an authority this computer does not trust (a proxy that inspects TLS signs with its \
             company's own): put that authority's certificate file (PEM) in SSL_CERT_FILE, or add it to the system's store"
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(r.certs.len(), n + 1 + 2 + 1 + 1);
        let counts: Vec<usize> = r.sources.iter().map(|s| s.1).collect();
        assert_eq!(counts, [n, 1, 2, 1, 1], "{:?}", r.sources);
        assert!(
            r.sources[2].0.starts_with("SSL_CERT_FILE ") && r.sources[3].0.starts_with("SSL_CERT_DIR ") && r.sources[4].0.starts_with("REQUESTS_CA_BUNDLE ")
        );
        assert_eq!(r.problems.len(), 3, "{:?}", r.problems);
        assert!(r.problems[0].starts_with("the system's certificate store: one entry"));
        assert!(r.problems[1].starts_with("SSL_CERT_DIR names ") && r.problems[1].contains("no-such-dir") && r.problems[1].contains("is not a folder"));
        assert!(r.problems[2].starts_with("CURL_CA_BUNDLE names ") && r.problems[2].contains("cannot be read"), "{}", r.problems[2]);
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
    fn a_certificate_of_an_authority_that_is_not_trusted_says_what_to_set() {
        let tls = ureq::Error::Io(std::io::Error::other("invalid peer certificate: UnknownIssuer"));
        let m = why(&tls, "https://huggingface.co/x");
        assert!(m.contains("huggingface.co") && m.contains("SSL_CERT_FILE"), "{m}");
        assert_eq!(why(&ureq::Error::HostNotFound, "https://huggingface.co/x"), ureq::Error::HostNotFound.to_string());
    }

    /// No file but this one makes a `ureq` agent or asks by ureq's own functions: a request made past `Client` would trust the
    /// built-in roots alone. (`with_parts` is the image fetcher's, src/vision.rs, whose settings are `base`'s.)
    #[test]
    fn every_connection_is_made_here() {
        fn files(d: &Path, out: &mut Vec<PathBuf>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    files(&p, out);
                } else if p.extension().is_some_and(|x| x == "rs") && !p.ends_with("net.rs") {
                    out.push(p);
                }
            }
        }
        let mut all = Vec::new();
        files(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut all);
        let banned = [
            "ureq::get(",
            "ureq::post(",
            "ureq::agent(",
            "Agent::new_with_config",
            "Agent::new_with_defaults",
            "config_builder(",
            "ureq::config::Config::builder(",
        ];
        let mut found = Vec::new();
        for f in all {
            let text = std::fs::read_to_string(&f).unwrap();
            for b in banned {
                if text.contains(b) {
                    found.push(format!("{}: {b}", f.display()));
                }
            }
        }
        assert!(found.is_empty(), "made past net::Client: {found:?}");
    }
}
