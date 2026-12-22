//! A model's files given to other machines that load it (#450, `serve --share-weights`): `GET /v1/glyd/weights/PATH`, by ranges, for the small files and the
//! weight files of the model this server runs. The bytes a GPU holds as the file has them are read from there (src/held.rs), the rest from the file (or, where
//! this server streamed the model itself, from where it did). `GET /v1/glyd/weights` says what is shared, and how much was given from where.
//!
//! What reads it is another machine's `--load-mode stream` (src/stream.rs): it holds every piece to the SHA-256 in the model's own list of its pieces, which
//! it has from the model's publisher and not from here. This server registers with the broker it is told of (src/broker.rs) while it serves.
//!
//! A model's weights are not what an API key is for: the route takes a key of its own, `GLYD_WEIGHTS_KEY`, and not the server's. Without one the server shares
//! with this computer alone.

use super::{error_body, jstr, key_digest, key_matches, respond_with, response_head, Req};
use crate::args::Args;
use crate::conn::Conn;
use crate::hub::{Entry, Remote};
use crate::os::FileExt;
use crate::ui::{gb, Done, Refusal};
use std::collections::BTreeMap;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

pub(crate) const PATH: &str = "/v1/glyd/weights";
/// The environment's name of the key a sharing server, its broker and the machines that read from it have in common.
pub const KEY: &str = "GLYD_WEIGHTS_KEY";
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
static DIGEST: OnceLock<[u8; 32]> = OnceLock::new();

/// The key weights are shared under, where the environment has one.
pub fn key() -> Option<String> {
    std::env::var(KEY).ok().filter(|k| !k.is_empty())
}

/// `--share-weights`: what is uploaded is noted from here on, before the model loads. Refused on an address others reach where there is no key, and with a
/// broker where the address to tell it is not known.
pub fn begin(a: &Args) -> Done<()> {
    let host = a.flag("host").unwrap_or("127.0.0.1");
    // (what the listener itself goes by: a socket's path given empty is no socket)
    let uds = crate::cli::uds_of(a).is_some();
    let local = uds || super::is_loopback_addr(host);
    if let Some(at) = a.flag("weights-address").filter(|at| !crate::broker::is_address(at.trim_end_matches('/'))) {
        return Err(Refusal::new(
            format!("--weights-address {at}: not the address of a server"),
            "Give http://HOST:PORT, as another computer reaches this server",
        ));
    }
    if a.has("with") {
        return Err(Refusal::new("--share-weights gives the files of one model, and --with serves two", "Leave out one of the two"));
    }
    if a.has("weights-broker") && !a.has("weights-address") && (uds || host.trim_matches(['[', ']']).parse::<IpAddr>().is_ok_and(|i| i.is_unspecified())) {
        return Err(Refusal::new(
            "--weights-broker is told where this server is reached, and it listens on every address of this computer",
            "Add --weights-address http://HOST:PORT, as another computer reaches this server",
        ));
    }
    match key() {
        Some(k) => drop(DIGEST.set(key_digest(&k))),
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
    let given = a.flag("weights-address").map(|at| at.trim_end_matches('/').to_string());
    let told = std::thread::Builder::new().name("glyd-share".into()).spawn(move || {
        // (the port is known once the server listens on it)
        let at = loop {
            match crate::cli::listening() {
                Some(at) => break at,
                None => std::thread::sleep(std::time::Duration::from_millis(100)),
            }
        };
        let scheme = if super::tls::current().is_some() { "https" } else { "http" };
        crate::broker::register(broker, key(), pack, given.unwrap_or_else(|| format!("{scheme}://{at}")));
    });
    if told.is_err() {
        lines.push("The broker is not told of them: this computer starts no more threads.".to_string());
    }
    lines
}

pub(crate) fn is_path(path: &str) -> bool {
    path == PATH || path.strip_prefix(PATH).is_some_and(|p| p.starts_with('/'))
}

/// The key a request for `path` is held to: the weights' own on their route, the server's on any other.
pub(crate) fn key_for<'a>(path: &str, server: Option<&'a [u8; 32]>) -> Option<&'a [u8; 32]> {
    match DIGEST.get() {
        Some(own) if is_path(path) => Some(own),
        _ => server,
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
    /// Bytes `a ..` of `f` into `out`: from the GPUs what they hold, the rest from the file.
    fn read(&self, f: &File, a: u64, out: &mut [u8]) -> std::io::Result<()> {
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
        self.disk.fetch_add(from_disk, Ordering::Relaxed);
        self.gpu.fetch_add(out.len() as u64 - from_disk, Ordering::Relaxed);
        Ok(())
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

/// Whether the request's key is the weights' (`before_the_body` and `dispatch` hold it to `key_for`; this for a route that asks again).
pub(crate) fn allowed(auth: Option<&str>) -> bool {
    DIGEST.get().is_none_or(|d| key_matches(d, auth))
}

/// `GET /v1/glyd/weights` and `/v1/glyd/weights/PATH`, answered on a thread of the request's own.
pub(crate) fn answer(s: &mut dyn Conn, req: &Req) {
    let path = req.path.split('?').next().unwrap_or("");
    let no = |s: &mut dyn Conn, code: u16, why: &str| respond_with(s, code, "application/json", &req.cors, error_body(why, code).as_bytes());
    let Some(shared) = SHARED.get() else { return no(s, 404, "this server does not share its model's files (glyd serve --share-weights does)") };
    if !allowed(req.auth.as_deref()) {
        return no(s, 401, "the key of the shared weights is needed as `Authorization: Bearer <key>`");
    }
    if path == PATH {
        return respond_with(s, 200, "application/json", &req.cors, shared.about().as_bytes());
    }
    // (a name of the model's files, and nothing else of this computer)
    let Some(f) = plain(&path[PATH.len() + 1..]).and_then(|p| shared.files.get(&p)) else { return no(s, 404, "not a file of the model this server shares") };
    let (code, (a, n), extra) = match range(req.range.as_deref(), f.size) {
        Err(()) => {
            return respond_with(
                s,
                416,
                "application/json",
                &format!("{}Content-Range: bytes */{}\r\n", req.cors, f.size),
                error_body("the file ends before that range", 416).as_bytes(),
            )
        }
        Ok(None) => (200, (0, f.size), "Accept-Ranges: bytes\r\n".to_string()),
        Ok(Some((a, n))) => (206, (a, n), format!("Accept-Ranges: bytes\r\nContent-Range: bytes {a}-{}/{}\r\n", a + n - 1, f.size)),
    };
    let mut buf = vec![0u8; n.min(STEP) as usize];
    // (the first bytes are read before the head is written, so that a file that cannot be read is an answer that says so)
    if let Err(e) = shared.read(f, a, &mut buf) {
        eprintln!("glyd: a shared file was not read: {}: {e}", f.path.display());
        return no(s, 500, "the file could not be read");
    }
    if s.write_all(response_head(code, "application/octet-stream", &format!("{}{extra}", req.cors), n as usize).as_bytes()).is_err() {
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

#[cfg(test)]
mod tests {
    use super::*;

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
