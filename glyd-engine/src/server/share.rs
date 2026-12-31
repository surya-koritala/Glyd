//! A model's files given to other machines that load it (#450, `serve --share-weights`): `GET /v1/glyd/weights/PATH`, by ranges, for the small files and the
//! weight files of the model this server runs. The bytes a GPU holds as the file has them are read from there (src/held.rs), the rest from the file (or, where
//! this server streamed the model itself, from where it did). `GET /v1/glyd/weights` says what is shared, and how much was given from where.
//!
//! What reads it is another machine's `--load-mode stream` (src/stream.rs): it holds every piece to the SHA-256 in the model's own list of its pieces, which
//! it has from the model's publisher and not from here. This server registers with the broker it is told of (src/broker.rs) while it serves.
//!
//! A model's weights are not what an API key is for: the route takes a key of its own, `GLYD_WEIGHTS_KEY`, and not the server's. Who asks proves it and does not send it, and so does
//! this server back (src/weights_key.rs), for an address of its own alone. Without a key the server shares with this computer alone.

use super::{error_body, jstr, respond_with, response_head, Req};
use crate::args::Args;
use crate::conn::Conn;
use crate::hub::{Entry, Remote};
use crate::os::FileExt;
use crate::ui::{gb, Done, Refusal};
use crate::weights_key::{self, Asked, Gate, Key, Pass};
use std::collections::BTreeMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

pub(crate) const PATH: &str = "/v1/glyd/weights";
/// The environment's name of the key a sharing server, its broker and the machines that read from it have in common.
pub const KEY: &str = "GLYD_WEIGHTS_KEY";
/// A range of a weight file that is longer than this is held to the model's list of its pieces, where it has one, and not to the answer's proof.
const LISTED: u64 = 1 << 20;
/// What is read and written at once of a range.
const STEP: u64 = 8 << 20;

/// A file of the model: where it is, and its bytes.
struct File {
    path: PathBuf,
    size: u64,
}

struct Shared {
    files: BTreeMap<String, File>,
    /// Bytes given from the GPUs, and from files.
    gpu: AtomicU64,
    disk: AtomicU64,
}

static SHARED: OnceLock<Shared> = OnceLock::new();
/// The key this server's weights are shared under, and the addresses it was told are its own (`--weights-address`).
static GUARD: OnceLock<(Key, Vec<String>)> = OnceLock::new();

/// The key weights are shared under, where the environment has one; refused where it is one that could be found by trying.
pub fn key() -> Done<Option<String>> {
    std::env::var(KEY).ok().filter(|k| !k.is_empty()).map(weights_key::long_enough).transpose()
}

/// The addresses that `--weights-address` says: one, or several with commas between them, the first of which a broker is told.
pub(crate) fn addresses(a: &Args) -> Vec<String> {
    a.flag("weights-address")
        .into_iter()
        .flat_map(|all| all.split(','))
        .map(|at| at.trim().trim_end_matches('/').to_string())
        .filter(|at| !at.is_empty())
        .collect()
}

/// `addresses`, each held to be one.
pub(crate) fn own_addresses(a: &Args) -> Done<Vec<String>> {
    let told = addresses(a);
    match told.iter().find(|at| !crate::broker::is_address(at)) {
        None => Ok(told),
        Some(at) => Err(Refusal::new(
            format!("--weights-address {at}: not the address of a server"),
            "Give http://HOST:PORT, as another computer reaches this one, or several with commas between them",
        )),
    }
}

/// `--share-weights`: what is uploaded is noted from here on, before the model loads. Refused on an address others reach where there is no key, and with a
/// broker where the address to tell it is not known.
pub fn begin(a: &Args) -> Done<()> {
    let host = a.flag("host").unwrap_or("127.0.0.1");
    // (what the listener itself goes by: a socket's path given empty is no socket)
    let uds = crate::cli::uds_of(a).is_some();
    let local = uds || super::is_loopback_addr(host);
    let told = own_addresses(a)?;
    if a.has("with") {
        return Err(Refusal::new("--share-weights gives the files of one model, and --with serves two", "Leave out one of the two"));
    }
    if a.has("weights-broker") && told.is_empty() && (uds || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|i| i.is_unspecified())) {
        return Err(Refusal::new(
            "--weights-broker is told where this server is reached, and it listens on every address of this computer",
            "Add --weights-address http://HOST:PORT, as another computer reaches this server",
        ));
    }
    match key()? {
        Some(k) => drop(GUARD.set((Key::of(&k), told))),
        None if !local => {
            return Err(Refusal::new(
                format!("--share-weights on an address other computers reach needs a key in {KEY}: whoever reaches it could read the model's files"),
                format!("{KEY}=KEY glyd serve MODEL --share-weights --host ADDRESS (the machines that load from it are given the same)"),
            ))
        }
        None => {}
    }
    crate::held::keep();
    Ok(())
}

/// The model's files in `dir` that a machine loading it reads (`hub::wanted`), by their paths there.
fn files_of(dir: &Path) -> BTreeMap<String, File> {
    let mut all: BTreeMap<String, File> = BTreeMap::new();
    let mut add = |name: String, path: &Path| {
        let Ok(path) = path.canonicalize() else { return };
        // (a file whose weights are elsewhere holds its header alone here)
        let size = glyd_gpu::safetensors::away(&path).map(|x| x.size).or_else(|| path.metadata().ok().filter(|m| m.is_file()).map(|m| m.len()));
        if let Some(size) = size {
            all.insert(name, File { path, size });
        }
    };
    let list = |d: &Path| std::fs::read_dir(d).into_iter().flatten().flatten().filter_map(|e| Some((e.file_name().into_string().ok()?, e.path()))).collect();
    let top: Vec<(String, PathBuf)> = list(dir);
    for (name, path) in top {
        if path.is_dir() {
            let inner: Vec<(String, PathBuf)> = list(&path);
            inner.iter().for_each(|(n, p)| add(format!("{name}/{n}"), p));
        } else {
            add(name, &path);
        }
    }
    let files = all.iter().map(|(p, f)| Entry { path: p.clone(), size: f.size, blob: String::new(), sha256: None }).collect();
    let remote =
        Remote { repo: String::new(), revision: String::new(), commit: String::new(), files, dtypes: Vec::new(), license: Default::default(), gated: None };
    let wanted: std::collections::HashSet<String> = crate::hub::wanted(&remote).into_iter().map(|e| e.path).collect();
    all.retain(|p, _| wanted.contains(p));
    all
}

/// The model in `dir` is loaded: with `--share-weights` its files are given from here on, and a broker is told once the server listens. The lines that say so.
pub fn loaded(a: &Args, dir: &Path) -> Vec<String> {
    if !a.has("share-weights") {
        return Vec::new();
    }
    let shared = SHARED.get_or_init(|| Shared { files: files_of(dir), gpu: AtomicU64::new(0), disk: AtomicU64::new(0) });
    let total: u64 = shared.files.values().map(|f| f.size).sum();
    let mut lines =
        vec![format!("Its files are shared at {PATH}: {} of {} from the GPU's memory, the rest from the files.", gb(crate::held::bytes()), gb(total))];
    let Some(broker) = a.flag("weights-broker").filter(|b| !b.is_empty()).map(str::to_string) else { return lines };
    let Ok(list) = std::fs::read(dir.join(crate::chunks::FILE)) else {
        lines.push(format!("The broker is not told of them: the model has no {}, the list a reader holds their pieces to.", crate::chunks::FILE));
        return lines;
    };
    let pack: String = crate::chunks::hash(&list).iter().map(|b| format!("{b:02x}")).collect();
    let given = addresses(a).into_iter().next();
    let told = std::thread::Builder::new().name("glyd-share".into()).spawn(move || {
        // (the port is known once the server listens on it)
        let at = loop {
            match crate::cli::listening() {
                Some(at) => break at,
                None => std::thread::sleep(std::time::Duration::from_millis(100)),
            }
        };
        let scheme = if super::tls::current().is_some() { "https" } else { "http" };
        crate::broker::register(broker, key().ok().flatten(), pack, given.unwrap_or_else(|| format!("{scheme}://{at}")));
    });
    if told.is_err() {
        lines.push("The broker is not told of them: this computer starts no more threads.".to_string());
    }
    lines
}

pub(crate) fn is_path(path: &str) -> bool {
    path == PATH || path.strip_prefix(PATH).is_some_and(|p| p.starts_with('/'))
}

/// Whether `path` is the weights' and they have a key of their own, which a request proves (`gate`): the server's key is not asked for there.
pub(crate) fn keyed(path: &str) -> bool {
    GUARD.get().is_some() && is_path(path)
}

/// Whether the request for `target` with these headers may be answered: with what its answer is proved, None where there is nothing to prove (no key, another route, or an older glyd
/// that sent the key itself). Err: the status, the headers that say how to ask, and why.
pub(crate) fn gate(method: &str, target: &str, range: Option<&str>, auth: Option<&str>) -> Result<Option<Pass>, (u16, String, String)> {
    let Some((key, _)) = GUARD.get().filter(|_| is_path(target.split('?').next().unwrap_or(""))) else { return Ok(None) };
    match key.gate(auth, &Asked { method, target, range: range.unwrap_or(""), body: b"" }, weights_key::now()) {
        Gate::In(pass) => Ok(Some(pass)),
        Gate::Old => Ok(None),
        Gate::Out(code, how, why) => Err((code, how, why)),
    }
}

/// The bytes of a file of `size` a Range header asks for: the first and how many. Err where it has none of them; a header of another form asks for the whole
/// file, as a server may take it.
fn range(header: Option<&str>, size: u64) -> Result<Option<(u64, u64)>, ()> {
    let Some((a, b)) = header.and_then(|h| h.trim().strip_prefix("bytes=")).and_then(|r| r.split_once('-')) else { return Ok(None) };
    let Ok(a) = a.trim().parse::<u64>() else { return Ok(None) };
    let last = match b.trim() {
        "" => u64::MAX,
        b => match b.parse::<u64>() {
            Ok(b) if b >= a => b,
            _ => return Ok(None),
        },
    };
    if a >= size {
        return Err(());
    }
    Ok(Some((a, last.min(size - 1) - a + 1)))
}

/// A path as it is in an address, its %XX read.
fn plain(path: &str) -> Option<String> {
    let (mut out, b, mut i) = (Vec::new(), path.as_bytes(), 0);
    while i < b.len() {
        match b[i] {
            b'%' => {
                out.push(u8::from_str_radix(std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?, 16).ok()?);
                i += 3;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8(out).ok()
}

impl Shared {
    /// `fetch`, counted as given.
    fn read(&self, f: &File, a: u64, out: &mut [u8]) -> std::io::Result<()> {
        let from_disk = self.fetch(f, a, out)?;
        self.disk.fetch_add(from_disk, Ordering::Relaxed);
        self.gpu.fetch_add(out.len() as u64 - from_disk, Ordering::Relaxed);
        Ok(())
    }

    /// Bytes `a ..` of `f` into `out`: from the GPUs what they hold, the rest from the file; how many of them.
    fn fetch(&self, f: &File, a: u64, out: &mut [u8]) -> std::io::Result<u64> {
        let rest = crate::held::read(&f.path, a, out).map_err(|e| std::io::Error::other(e.to_string()))?;
        let from_disk: u64 = rest.iter().map(|r| r.1).sum();
        if !rest.is_empty() {
            let away = glyd_gpu::safetensors::away(&f.path);
            let file = if away.is_none() { Some(std::fs::File::open(&f.path)?) } else { None };
            for (at, n) in rest {
                let part = &mut out[(at - a) as usize..(at - a + n) as usize];
                match (&away, &file) {
                    (Some(x), _) => (x.read)(at, part)?,
                    (_, Some(file)) => file.read_exact_at(part, at)?,
                    _ => {}
                }
            }
        }
        Ok(from_disk)
    }

    fn about(&self) -> String {
        let files: Vec<String> = self.files.iter().map(|(p, f)| format!("{{\"path\":{},\"bytes\":{}}}", jstr(p), f.size)).collect();
        format!(
            "{{\"files\":[{}],\"on_gpu_bytes\":{},\"given_from_gpu_bytes\":{},\"given_from_files_bytes\":{}}}",
            files.join(","),
            crate::held::bytes(),
            self.gpu.load(Ordering::Relaxed),
            self.disk.load(Ordering::Relaxed)
        )
    }
}

/// `GET /v1/glyd/weights` and `/v1/glyd/weights/PATH`, answered on a thread of the request's own. `port`: this server's; `pass`: `gate`'s.
pub(crate) fn answer(s: &mut dyn Conn, req: &Req, port: u16, pass: Option<Pass>) {
    answer_from(s, req, port, pass, SHARED.get(), GUARD.get().map_or(&[], |g| &g.1))
}

/// `answer` of what is `shared`, by a server that was `told` these addresses of its own. Each answer to a proof is proved back, and its bytes held to that by their SHA-256, but the
/// large pieces of a model that has a list of them, which holds them.
fn answer_from(s: &mut dyn Conn, req: &Req, port: u16, pass: Option<Pass>, shared: Option<&Shared>, told: &[String]) {
    let path = req.path.split('?').next().unwrap_or("");
    let head =
        |code: u16, range: &str, bytes: Option<&[u8; 32]>| format!("{}{}", req.cors, pass.as_ref().map_or(String::new(), |p| p.header(code, range, bytes)));
    let short = |s: &mut dyn Conn, code: u16, range: &str, body: &[u8]| {
        let said = if range.is_empty() { String::new() } else { format!("Content-Range: {range}\r\n") };
        respond_with(s, code, "application/json", &format!("{}{said}", head(code, range, Some(&crate::chunks::hash(body)))), body)
    };
    let no = |s: &mut dyn Conn, code: u16, why: &str| short(s, code, "", error_body(why, code).as_bytes());
    match &pass {
        // (one that was dialled at another address may have been passed on by what is there now)
        Some(p) if !weights_key::own(&p.at, told, req.local, port) => return no(s, weights_key::ELSEWHERE, &elsewhere(&p.at, told)),
        Some(_) => {}
        None if keyed(path) => {
            weights_key::old_asks(req.peer, "reads this server's weights");
        }
        None => {}
    }
    let Some(shared) = shared else { return no(s, 404, "this server does not share its model's files (glyd serve --share-weights does)") };
    if path == PATH {
        return short(s, 200, "", shared.about().as_bytes());
    }
    // (a name of the model's files, and nothing else of this computer)
    let name = plain(&path[PATH.len() + 1..]);
    let Some(f) = name.as_ref().and_then(|p| shared.files.get(p)) else { return no(s, 404, "not a file of the model this server shares") };
    let (code, (a, n), said) = match range(req.range.as_deref(), f.size) {
        Err(()) => return short(s, 416, &format!("bytes */{}", f.size), error_body("the file ends before that range", 416).as_bytes()),
        Ok(None) => (200, (0, f.size), String::new()),
        Ok(Some((a, n))) => (206, (a, n), format!("bytes {a}-{}/{}", a + n - 1, f.size)),
    };
    let unread = |s: &mut dyn Conn, e: std::io::Error| {
        eprintln!("glyd: a shared file was not read: {}: {e}", f.path.display());
        no(s, 500, "the file could not be read")
    };
    let mut buf = vec![0u8; n.min(STEP) as usize];
    // (the first bytes are read before the head is written, so that a file that cannot be read is an answer that says so)
    if let Err(e) = shared.read(f, a, &mut buf) {
        return unread(s, e);
    }
    let listed = n > LISTED && shared.files.contains_key(crate::chunks::FILE) && name.is_some_and(|p| p.ends_with(".safetensors"));
    let bytes = match &pass {
        Some(_) if !listed => match hash_of(&buf, a, n, |at, out| shared.fetch(f, at, out).map(|_| ())) {
            Ok(h) => Some(h),
            Err(e) => return unread(s, e),
        },
        _ => None,
    };
    let range_line = if said.is_empty() { String::new() } else { format!("Content-Range: {said}\r\n") };
    let extra = format!("{}Accept-Ranges: bytes\r\n{range_line}", head(code, &said, bytes.as_ref()));
    if s.write_all(response_head(code, "application/octet-stream", &extra, n as usize).as_bytes()).is_err() {
        return;
    }
    let mut at = 0;
    loop {
        // (an answer that cannot go on is cut short, which its length says to the reader)
        if s.write_all(&buf).is_err() || s.gone() {
            return;
        }
        at += buf.len() as u64;
        if at == n {
            return;
        }
        buf.resize((n - at).min(STEP) as usize, 0);
        if let Err(e) = shared.read(f, a + at, &mut buf) {
            eprintln!("glyd: a shared file was not read: {}: {e}", f.path.display());
            return;
        }
    }
}

/// The SHA-256 of `n` bytes from `a` on, the `first` of which are read; `read` gives the rest.
fn hash_of(first: &[u8], a: u64, n: u64, read: impl Fn(u64, &mut [u8]) -> std::io::Result<()>) -> std::io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(first);
    let (mut at, mut buf) = (first.len() as u64, Vec::new());
    while at < n {
        buf.resize((n - at).min(STEP) as usize, 0);
        read(a + at, &mut buf)?;
        h.update(&buf);
        at += buf.len() as u64;
    }
    Ok(h.finalize().into())
}

/// What a server says that was asked at the address `at`, which is none of its own.
fn elsewhere(at: &str, told: &[String]) -> String {
    let scheme = if super::tls::current().is_some() { "https" } else { "http" };
    let value: Vec<String> = told.iter().cloned().chain([format!("{scheme}://{at}")]).collect();
    format!("this server was asked at {at}, which it does not know as its own address, and gives no weights there. Where others reach it so, start it with --weights-address {}", value.join(","))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// A server that shares files, by the code of its route: its port, all that was sent to it, and what it gave.
    pub(crate) struct Serving {
        pub(crate) port: u16,
        pub(crate) heard: Arc<Mutex<String>>,
        shared: Arc<Shared>,
        dir: PathBuf,
    }

    impl Serving {
        pub(crate) fn heard(&self) -> String {
            self.heard.lock().unwrap().clone()
        }

        pub(crate) fn gave(&self) -> u64 {
            self.shared.disk.load(Ordering::Relaxed)
        }
    }

    impl Drop for Serving {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// This process's servers share under `key`, for a test of the server's own front.
    pub(crate) fn guard(key: &str) {
        let _ = GUARD.set((Key::of(key), Vec::new()));
    }

    /// What a client sent on `s`: its head, as text.
    pub(crate) fn head_of(s: &std::net::TcpStream) -> String {
        let (mut got, mut b) = (Vec::new(), [0u8; 1]);
        while !got.ends_with(b"\r\n\r\n") && (&*s).read_exact(&mut b).is_ok() {
            got.push(b[0]);
        }
        String::from_utf8_lossy(&got).into_owned()
    }

    use std::io::Read;

    /// A server that shares `files` under `key`, with `told` as its own addresses and a clock that is `ahead` seconds before this computer's.
    pub(crate) fn serving(files: &[(String, Vec<u8>)], key: &str, told: &[&str], ahead: i64) -> Serving {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let dir = std::env::temp_dir().join(format!("glyd-serving-{}-{port}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        files.iter().for_each(|(name, bytes)| std::fs::write(dir.join(name), bytes).unwrap());
        let shared = Arc::new(Shared { files: files_of(&dir), gpu: AtomicU64::new(0), disk: AtomicU64::new(0) });
        let (heard, all, key) = (Arc::new(Mutex::new(String::new())), shared.clone(), Key::of(key));
        let (log, told) = (heard.clone(), told.iter().map(|t| t.to_string()).collect::<Vec<_>>());
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let (log, all, key, told) = (log.clone(), all.clone(), key.clone(), told.clone());
                std::thread::spawn(move || {
                    let text = head_of(&s);
                    log.lock().unwrap().push_str(&text);
                    let Ok(Some(h)) = super::super::read_head(&mut text.as_bytes()) else { return };
                    let mut req = super::super::req_of(h, Vec::new());
                    (req.peer, req.local) = (s.peer_addr().ok().map(|a| a.ip()), s.local_addr().ok().map(|a| a.ip()));
                    let now = (weights_key::now() + 10_000).checked_add_signed(ahead).unwrap();
                    let asked = Asked { method: &req.method, target: &req.path, range: req.range.as_deref().unwrap_or(""), body: b"" };
                    match key.gate(req.auth.as_deref(), &asked, now) {
                        Gate::Out(code, how, why) => respond_with(&mut s, code, "application/json", &how, error_body(&why, code).as_bytes()),
                        Gate::Old => answer_from(&mut s, &req, port, None, Some(&all), &told),
                        Gate::In(pass) => answer_from(&mut s, &req, port, Some(pass), Some(&all), &told),
                    }
                });
            }
        });
        Serving { port, heard, shared, dir }
    }

    /// What `text` is answered with by the program on `port`.
    pub(crate) fn said(port: u16, text: &str) -> String {
        String::from_utf8_lossy(&answered(port, text.as_bytes())).into_owned()
    }

    fn answered(port: u16, asks: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(asks).unwrap();
        let mut got = Vec::new();
        let _ = s.read_to_end(&mut got);
        got
    }

    /// What stands between a client and the programs on the ports `to`, each connection the next one's: they are asked what `asks` makes of a request, and the client is given what
    /// `gives` makes of the answer to it. Its address.
    pub(crate) fn between(
        l: std::net::TcpListener,
        to: Vec<u16>,
        asks: impl Fn(String) -> String + Send + 'static,
        gives: impl Fn(&str, Vec<u8>) -> Vec<u8> + Send + 'static,
    ) -> String {
        use std::io::Write;
        let at = format!("http://{}", l.local_addr().unwrap());
        std::thread::spawn(move || {
            for (i, mut s) in l.incoming().flatten().enumerate() {
                let mut text = head_of(&s);
                let n = text.lines().find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length: ").and_then(|n| n.parse::<usize>().ok()));
                let mut body = vec![0u8; n.unwrap_or(0)];
                let _ = s.read_exact(&mut body);
                text.push_str(&String::from_utf8_lossy(&body));
                let got = gives(&text, answered(to[i % to.len()], asks(text.clone()).as_bytes()));
                let _ = s.write_all(&got);
            }
        });
        at
    }

    /// A glyd older than the proof sends the key itself, and is served as it was by this version, which says so once for each computer; a wrong key is refused with the way to ask.
    #[test]
    fn an_older_reader_is_served_as_it_was() {
        let files = [("config.json".to_string(), b"{}".to_vec()), ("model.safetensors".to_string(), vec![7u8; 64])];
        let s = serving(&files, "a key of the tests, long", &[], 0);
        let ask = |key: &str| said(s.port, &format!("GET {PATH}/config.json HTTP/1.1\r\nHost: gpu-1:9\r\nAuthorization: Bearer {key}\r\n\r\n"));
        let right = ask("a key of the tests, long");
        assert!(right.starts_with("HTTP/1.1 200") && right.ends_with("{}") && !right.contains(weights_key::PROOF), "{right}");
        let wrong = ask("another");
        assert!(wrong.starts_with("HTTP/1.1 401") && wrong.contains("WWW-Authenticate: Glyd-Weights number=\"") && wrong.contains("again=\"yes\""), "{wrong}");
        assert!(ask("a key of the tests, long").starts_with("HTTP/1.1 200"));
        let who = Some(IpAddr::from([203, 0, 113, 7]));
        assert_eq!([who, who, None, who].map(|w| weights_key::old_asks(w, "is a test and asks")), [true, false, true, false]);
    }

    /// What `--weights-address` may say, and what is told to one that asks elsewhere.
    #[test]
    fn a_servers_own_addresses() {
        let of = |v: &str| addresses(&Args::from(vec!["serve".to_string(), "--weights-address".into(), v.into()]));
        assert_eq!(of("http://10.0.0.4:8000/, http://glyd.models:8000,"), ["http://10.0.0.4:8000", "http://glyd.models:8000"]);
        assert!(of("").is_empty());
        let why = elsewhere("gpu-1:9000", &["http://10.0.0.4:8000".to_string()]);
        assert!(why.ends_with("--weights-address http://10.0.0.4:8000,http://gpu-1:9000"), "{why}");
    }

    #[test]
    fn a_range_is_read_as_a_web_server_reads_it() {
        assert_eq!(range(None, 10), Ok(None));
        assert_eq!(range(Some("bytes=0-0"), 10), Ok(Some((0, 1))));
        assert_eq!(range(Some("bytes=3-"), 10), Ok(Some((3, 7))));
        assert_eq!(range(Some("bytes=3-99"), 10), Ok(Some((3, 7))));
        assert_eq!(range(Some("bytes=10-12"), 10), Err(()));
        assert_eq!(range(Some("bytes=0-0"), 0), Err(()));
        for other in ["bytes=-5", "bytes=5-3", "bytes=0-1,4-5", "lines=0-1", "bytes=x-1"] {
            assert_eq!(range(Some(other), 10), Ok(None), "{other}");
        }
    }

    /// The files given are the model's own, by name: no other file of its directory, none out of it, and a path in an address read once.
    #[test]
    fn only_the_models_files_are_given() {
        let dir = std::env::temp_dir().join(format!("glyd-share-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("draft")).unwrap();
        for f in ["config.json", "model.safetensors", "draft/model.safetensors", "notes.md", ".env", "secret.key", "tokenizer.json"] {
            std::fs::write(dir.join(f), f).unwrap();
        }
        let files = files_of(&dir);
        assert_eq!(files.keys().map(String::as_str).collect::<Vec<_>>(), ["config.json", "draft/model.safetensors", "model.safetensors", "tokenizer.json"]);
        assert_eq!(files["config.json"].size, 11);
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(plain("a%20b/c.json").as_deref(), Some("a b/c.json"));
        assert!(plain("a%2").is_none() && plain("%zz").is_none());
        assert!(is_path("/v1/glyd/weights") && is_path("/v1/glyd/weights/x") && !is_path("/v1/glyd/weightsx"));
    }
}
