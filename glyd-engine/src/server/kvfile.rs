//! A conversation's KV blocks saved to a file and restored from it (#594): llama.cpp's slot save (`--slot-save-path`, `POST /slots/{id}?action=save|restore`)
//! and mlx-lm's prompt-cache file, in this engine's forms. What is saved is a chain of named blocks (`kv::block_names`: 16 tokens each, from the scope's
//! root, a request's `cache_salt`), each as the host tier of KV pages holds it (src/kv_host.rs: bf16 pages as their bytes, lossless 12-bit pages as they
//! are, a recurrent model's states at the block's end where they are kept), with the token ids they hold; a restore puts them in the host tier under their
//! names, so that a request that begins with those tokens has them copied back instead of run again.
//!
//! The file (`.glydkv`, version 1), all numbers little-endian:
//!
//! ```text
//! "GLYDKV\r\n"                  8 bytes
//! version                       u32 (1)
//! header length, header         u32, that many bytes of JSON: model, revision, level, engine (the engine's fingerprint of its blocks' form: its description,
//!                               its rings' groups and forms, its 12-bit tables, its states' sizes), form, block_tokens (16), scope (the chain's root,
//!                               32 hex digits; not the salt itself), saved_at (Unix seconds)
//! token count, tokens           u32, that many u32 (block_tokens per block)
//! block count, blocks           u32, each: name u128, bytes' length u32 and bytes, states' length u32 (0xFFFFFFFF: none) and states
//! SHA-256                       32 bytes, of everything before it
//! ```
//!
//! `read` takes no length from the file past what the file holds, and refuses anything else in words: it is a fuzz target (fuzz/fuzz_targets/kv_file.rs).
//! A file is written owner-only and whole (a new file of a random name in the directory, then renamed over the name: a reader never sees half of one, and a
//! link at the name is replaced, not followed), and read only where its name is a plain file (a link is refused).

use glyd_gpu::json::{self, Value};

pub const MAGIC: &[u8; 8] = b"GLYDKV\r\n";
pub const VERSION: u32 = 1;
/// A file's ending: a save's name is the file's name without it.
pub const EXT: &str = "glydkv";
/// The most bytes of a header, and of tokens a file holds (a million tokens: past any context this engine serves).
const MAX_HEADER: usize = 64 << 10;
pub const MAX_TOKENS: usize = 1 << 20;
const NO_STATES: u32 = u32::MAX;

/// What a file says of the blocks it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// The model as the server that saved it names it (/v1/glyd/info's `model.id`), its revision (`model.revision`: the release's commit) and its level
    /// (`level.effective`).
    pub model: String,
    pub revision: String,
    pub level: String,
    /// The engine's fingerprint of its blocks' form, 32 hex digits (the 16 bytes every block of the host tier begins with after its mark).
    pub engine: String,
    /// `bf16` or `lossless12`.
    pub form: String,
    pub block_tokens: u32,
    /// The chain's root (`kv::block_root` of the scope), 32 hex digits.
    pub scope: String,
    pub saved_at: u64,
}

/// One block: its name and its bytes and states as the host tier holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub key: u128,
    pub bytes: Vec<u8>,
    pub states: Option<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvFile {
    pub header: Header,
    pub tokens: Vec<u32>,
    pub blocks: Vec<Block>,
}

fn sha256(b: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(b).into()
}

impl Header {
    pub(super) fn json(&self) -> String {
        let s = |x: &str| Value::String(x.to_string());
        json::to_compact(&Value::Object(vec![
            ("model".into(), s(&self.model)),
            ("revision".into(), s(&self.revision)),
            ("level".into(), s(&self.level)),
            ("engine".into(), s(&self.engine)),
            ("form".into(), s(&self.form)),
            ("block_tokens".into(), Value::from(self.block_tokens as u64)),
            ("scope".into(), s(&self.scope)),
            ("saved_at".into(), Value::from(self.saved_at)),
        ]))
    }

    pub(super) fn of(text: &str) -> Result<Header, String> {
        let v = json::parse(text).map_err(|e| format!("the header is not JSON: {e}"))?;
        let s = |k: &str| v.get(k).and_then(Value::as_str).map(str::to_string).ok_or_else(|| format!("the header has no {k}"));
        let n = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| format!("the header has no {k}"));
        let block_tokens = u32::try_from(n("block_tokens")?).map_err(|_| "the header's block_tokens is past 32 bits".to_string())?;
        Ok(Header {
            model: s("model")?,
            revision: s("revision")?,
            level: s("level")?,
            engine: s("engine")?,
            form: s("form")?,
            block_tokens,
            scope: s("scope")?,
            saved_at: n("saved_at")?,
        })
    }
}

/// The file's bytes.
pub fn write_bytes(f: &KvFile) -> Vec<u8> {
    let header = f.header.json();
    let size: usize = f.blocks.iter().map(|b| 24 + b.bytes.len() + b.states.as_ref().map_or(0, Vec::len)).sum();
    let mut o = Vec::with_capacity(64 + header.len() + 4 * f.tokens.len() + size);
    o.extend_from_slice(MAGIC);
    o.extend_from_slice(&VERSION.to_le_bytes());
    o.extend_from_slice(&(header.len() as u32).to_le_bytes());
    o.extend_from_slice(header.as_bytes());
    o.extend_from_slice(&(f.tokens.len() as u32).to_le_bytes());
    for t in &f.tokens {
        o.extend_from_slice(&t.to_le_bytes());
    }
    o.extend_from_slice(&(f.blocks.len() as u32).to_le_bytes());
    for b in &f.blocks {
        o.extend_from_slice(&b.key.to_le_bytes());
        o.extend_from_slice(&(b.bytes.len() as u32).to_le_bytes());
        o.extend_from_slice(&b.bytes);
        match &b.states {
            Some(s) => {
                o.extend_from_slice(&(s.len() as u32).to_le_bytes());
                o.extend_from_slice(s);
            }
            None => o.extend_from_slice(&NO_STATES.to_le_bytes()),
        }
    }
    let sum = sha256(&o);
    o.extend_from_slice(&sum);
    o
}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(|| format!("the file ends inside {what}"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self, what: &str) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4, what)?.try_into().expect("4 bytes")))
    }
}

/// A file's bytes read whole: its mark, version and checksum, its header, its tokens and its blocks, every length within what the file holds; the blocks are
/// as many as the tokens' full blocks of `block_tokens`. Anything else is refused in words.
pub fn read(bytes: &[u8]) -> Result<KvFile, String> {
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not a KV file of this engine's (no GLYDKV mark)".into());
    }
    if bytes.len() < MAGIC.len() + 4 + 32 {
        return Err("the file is too short to be a KV file".into());
    }
    let (body, sum) = bytes.split_at(bytes.len() - 32);
    let mut r = Reader { b: body, at: MAGIC.len() };
    let version = r.u32("the version")?;
    if version != VERSION {
        return Err(format!("the file is of version {version}; this engine reads version {VERSION}"));
    }
    if sha256(body) != *sum {
        return Err("the file's checksum does not match its bytes: it is damaged or cut short".into());
    }
    let hlen = r.u32("the header's length")? as usize;
    if hlen > MAX_HEADER {
        return Err(format!("the header is {hlen} bytes, past {MAX_HEADER}"));
    }
    let header = Header::of(std::str::from_utf8(r.take(hlen, "the header")?).map_err(|_| "the header is not UTF-8".to_string())?)?;
    if header.block_tokens == 0 {
        return Err("the header's block_tokens is 0".into());
    }
    let n = r.u32("the token count")? as usize;
    if n > MAX_TOKENS {
        return Err(format!("the file holds {n} tokens, past {MAX_TOKENS}"));
    }
    let raw = r.take(n.checked_mul(4).ok_or("the token count overflows")?, "the tokens")?;
    let tokens: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().expect("4 bytes"))).collect();
    let count = r.u32("the block count")? as usize;
    if count != n / header.block_tokens as usize || n % header.block_tokens as usize != 0 {
        return Err(format!("the file holds {count} blocks for {n} tokens: a block is {} tokens", header.block_tokens));
    }
    let mut blocks = Vec::with_capacity(count.min(body.len() / 24));
    for i in 0..count {
        let key = u128::from_le_bytes(r.take(16, "a block's name")?.try_into().expect("16 bytes"));
        let len = r.u32("a block's length")? as usize;
        let bytes = r.take(len, &format!("block {i}"))?.to_vec();
        let states = match r.u32("a block's states' length")? {
            NO_STATES => None,
            len => Some(r.take(len as usize, &format!("block {i}'s states"))?.to_vec()),
        };
        blocks.push(Block { key, bytes, states });
    }
    if r.at != body.len() {
        return Err(format!("{} bytes past the last block", body.len() - r.at));
    }
    Ok(KvFile { header, tokens, blocks })
}

/// Whether `name` may name a saved file: 1 to 64 letters, digits, `.`, `_` and `-`, beginning with a letter or a digit. A name is a file's name in the
/// directory the operator gave and nothing else: no separator, no `..`, no leading dot, so no request's name reaches outside it; and none of Windows'
/// device names (`CON`, `NUL`, `AUX`, `PRN`, `COM1`..`COM9`, `LPT1`..`LPT9`, before a dot or not, any case), which name a device there and no file.
pub fn valid_name(name: &str) -> bool {
    let b = name.as_bytes();
    let stem = name.split('.').next().unwrap_or("").to_ascii_uppercase();
    let device = matches!(stem.as_str(), "CON" | "NUL" | "AUX" | "PRN")
        || (stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT")) && stem.as_bytes()[3].is_ascii_digit());
    (1..=64).contains(&b.len())
        && b[0].is_ascii_alphanumeric()
        && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
        && !name.contains("..")
        && !device
}

/// The path of save `name` in `dir`.
pub fn path_of(dir: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    valid_name(name).then(|| dir.join(format!("{name}.{EXT}")))
}

/// `bytes` written to `path` whole and readable by this account alone: a new file of a random name beside it (made new: one there already, or a link, is
/// not opened), synced, then renamed over `path` (a link at `path` is replaced, not followed).
pub fn write_file(path: &std::path::Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let dir = path.parent().ok_or_else(|| std::io::Error::other("no directory"))?;
    let tmp = dir.join(format!(".{}.{}.tmp", path.file_name().and_then(|n| n.to_str()).unwrap_or("kv"), crate::service::random_hex(8)));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let mut f = o.open(&tmp)?;
    let done = f.write_all(bytes).and_then(|()| f.sync_all()).and_then(|()| std::fs::rename(&tmp, path));
    if done.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    done
}

/// The file at `path` read whole where it is a plain file of at most `most` bytes (a link, a directory or a larger file is refused, and so is a file that
/// changed between the look and the open).
pub fn read_file(path: &std::path::Path, most: u64) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let refuse = |why: &str| std::io::Error::other(why.to_string());
    let seen = std::fs::symlink_metadata(path)?;
    if !seen.file_type().is_file() {
        return Err(refuse("not a plain file (a link or a directory is not read)"));
    }
    if seen.len() > most {
        return Err(refuse(&format!("{} bytes, past the {most} a KV file may be", seen.len())));
    }
    let f = std::fs::File::open(path)?;
    let opened = f.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if (opened.dev(), opened.ino()) != (seen.dev(), seen.ino()) {
            return Err(refuse("the file changed as it was opened"));
        }
    }
    if !opened.is_file() {
        return Err(refuse("not a plain file"));
    }
    let mut b = Vec::with_capacity(opened.len().min(most) as usize);
    f.take(most + 1).read_to_end(&mut b)?;
    if b.len() as u64 > most {
        return Err(refuse("the file grew past its bound as it was read"));
    }
    Ok(b)
}

/// A save's or a restore's work on the engine's thread, between the scheduler's rounds (`Sched::kv_save`, `Sched::kv_restore`).
pub enum KvJob {
    /// The longest start of `tokens` in the scope `scope` that the engine holds by name, as the host tier holds it: its form and its blocks.
    Save {
        tokens: Vec<u32>,
        scope: u64,
        out: std::sync::mpsc::Sender<crate::ffi::Result<(String, Vec<(u128, crate::kv_host::HostBlock)>)>>,
    },
    /// A file's blocks put in the host tier: how many it holds.
    Restore {
        form: String,
        blocks: Vec<(u128, crate::kv_host::HostBlock)>,
        out: std::sync::mpsc::Sender<std::result::Result<usize, (u16, String)>>,
    },
    /// At most `most` of a prompt's blocks from the block `from` on, for the engine that writes its answer (`super::apart`): as `Save` gives them.
    Read {
        tokens: std::sync::Arc<Vec<u32>>,
        scope: u64,
        from: usize,
        most: usize,
        out: std::sync::mpsc::Sender<crate::ffi::Result<(String, Vec<(u128, crate::kv_host::HostBlock)>)>>,
    },
    /// Room for the blocks of a prompt another engine reads (`Sched::kv_reserve`), given back when the answer is dropped.
    Reserve {
        tokens: std::sync::Arc<Vec<u32>>,
        scope: u64,
        least: usize,
        /// The request's priority and key.
        who: (i32, u64),
        out: std::sync::mpsc::Sender<Result<Option<super::apart::Held>, String>>,
    },
    /// Those blocks put in the room kept for them (`Sched::kv_fill`).
    Fill {
        room: u64,
        form: String,
        blocks: Vec<(u128, crate::kv_host::HostBlock)>,
        out: std::sync::mpsc::Sender<Result<(), String>>,
    },
    /// The request the room was kept for, sent with it (`Sched::kv_handed`), or the room given back (`Sched::kv_release`).
    Handed {
        room: u64,
        sub: Box<crate::sched::Submit>,
    },
    Release {
        room: u64,
    },
}

/// The model, its revision and its level as /v1/glyd/info says them (the server's name, and nothing, where it has no description). Weights loaded while the server
/// ran are a revision of their own: a conversation's blocks are restored only where the weights that made them are served.
pub(super) fn identity(sh: &super::Shared) -> (String, String, String) {
    let about = |k: &str, f: &str| {
        sh.rt.info.get().and_then(|i| i.about.iter().find(|x| x.0 == k)).and_then(|x| x.1.get(f)).and_then(Value::as_str).map(str::to_string)
    };
    let mut revision = about("model", "revision").unwrap_or_default();
    if let Some(m) = sh.rt.weights.mark() {
        revision = format!("{revision}+{m}");
    }
    (about("model", "id").unwrap_or_else(|| sh.name.clone()), revision, about("level", "effective").unwrap_or_default())
}

/// The tokens a save names: a chat's `messages` as the chat route would run them (its template, the turn after them opened), or `prompt` as a completion's
/// (text, or token ids), one prompt with no image; at most the context.
fn tokens_of(sh: &super::Shared, v: &Value) -> Result<Vec<u32>, String> {
    let chat = v.get("messages").is_some();
    if !chat && v.get("prompt").is_none() {
        return Err("a save names its conversation: messages (as a chat request has them) or prompt (text or token ids, as a completion has it)".into());
    }
    let api = super::api_of(v, chat, sh.vocab)?;
    let r = super::request_with(v, sh.window, &sh.defaults, &sh.operator.for_template(sh.chat.as_ref()));
    let prompts = super::prompts_of(sh, v, chat, &api, &r).map_err(|e| e.to_string())?;
    let [p] = &prompts[..] else { return Err("a save names one prompt".into()) };
    if !p.images.is_empty() {
        return Err("a conversation with images is not saved: its blocks are named by its images' bytes too".into());
    }
    if p.ids.len() > sh.window.min(MAX_TOKENS) {
        return Err(format!("the conversation has {} tokens, more than the context's {}", p.ids.len(), sh.window));
    }
    Ok(p.ids.clone())
}

/// `POST /v1/glyd/kv/save` and `POST /v1/glyd/kv/restore` (#594), on the request's own thread; `dispatch` made the management check (this computer's own
/// address, the account's secret in X-Glyd-Auth). A save: `name` and the conversation (`tokens_of`), with its `cache_salt` where it has one; the file
/// `NAME.glydkv` in the directory `--kv-file-dir` gives, holding the longest start of it the engine holds. A restore: `name`; the file's blocks in the host
/// tier, refused where it is another model's, revision's or level's (said by name), or its blocks are another engine's form.
pub(super) fn handle(sh: &super::Shared, tx: &std::sync::mpsc::Sender<super::Job>, s: &mut dyn super::Conn, req: &super::Req, restore: bool) {
    let cors = req.cors.as_str();
    let answer = |s: &mut dyn super::Conn, code: u16, body: String| super::respond_with(s, code, "application/json", cors, body.as_bytes());
    let fail = |s: &mut dyn super::Conn, code: u16, why: &str| answer(s, code, super::error_body(why, code));
    let Some(dir) = sh.rt.kv_files.get() else {
        return fail(s, 404, "KV files are off: glyd serve --kv-file-dir DIR names the directory they are kept in");
    };
    let v = match super::json_body(req).map(|b| super::read_json(req, b)) {
        Ok(Some(v @ Value::Object(_))) => v,
        Ok(_) => return fail(s, 400, "the body is not a JSON object"),
        Err((code, why)) => return fail(s, code, &why),
    };
    let name = v.get("name").and_then(Value::as_str).unwrap_or("");
    let Some(path) = path_of(dir, name) else {
        return fail(s, 400, "name: 1 to 64 letters, digits, '.', '_' and '-', beginning with a letter or a digit (the file's name in the directory)");
    };
    let (model, revision, level) = identity(sh);
    let engine = |job: super::Job| tx.send(job).map_err(|_| "the engine is not running".to_string());
    if !restore {
        let tokens = match tokens_of(sh, &v) {
            Ok(t) => t,
            Err(why) => return fail(s, 400, &why),
        };
        let scope = super::salt_of(&v);
        let (out, back) = std::sync::mpsc::channel();
        let saved = engine(super::Job::Kv(KvJob::Save { tokens: tokens.clone(), scope, out }))
            .and_then(|()| back.recv().map_err(|_| "the engine stopped".to_string()))
            .and_then(|r| r.map_err(|e| e.to_string()));
        let (form, blocks) = match saved {
            Ok(x) => x,
            Err(why) => return fail(s, 409, &why),
        };
        if blocks.is_empty() {
            return fail(
                s,
                404,
                "the server holds none of this conversation's KV blocks (its first 16 tokens' block, in its cache_salt's scope): run it first",
            );
        }
        let n = blocks.len();
        let kind = match blocks[0].1.form {
            crate::kv_host::Form::Bf16 => "bf16",
            crate::kv_host::Form::Lossless12 => "lossless12",
        };
        let file = KvFile {
            header: Header {
                model,
                revision,
                level,
                engine: form,
                form: kind.into(),
                block_tokens: crate::kv::PAGE as u32,
                scope: format!("{:032x}", crate::kv::block_root(scope)),
                saved_at: crate::service::now_secs(),
            },
            tokens: tokens[..n * crate::kv::PAGE].to_vec(),
            blocks: blocks.into_iter().map(|(key, b)| Block { key, bytes: b.bytes, states: b.states }).collect(),
        };
        let bytes = write_bytes(&file);
        if let Err(e) = write_file(&path, &bytes) {
            return fail(s, 500, &format!("the KV file {name} could not be written: {e}"));
        }
        let held = n * crate::kv::PAGE;
        return answer(
            s,
            200,
            format!(
                "{{\"name\":{},\"tokens\":{held},\"of_tokens\":{},\"blocks\":{n},\"bytes\":{},\"form\":\"{kind}\"}}",
                super::jstr(name),
                tokens.len(),
                bytes.len()
            ),
        );
    }
    // (a file is read whole: at most what the host tier holds, with its tokens and header beside)
    let most = sh.rt.figures.kv_host.limit.load(std::sync::atomic::Ordering::Relaxed);
    if most == 0 {
        return fail(s, 409, "KV blocks are restored into the host tier of KV pages, which is off (--kv-host-memory)");
    }
    let bytes = match read_file(&path, most + (MAX_TOKENS * 4 + MAX_HEADER) as u64) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return fail(s, 404, &format!("no KV file is named {name}")),
        Err(e) => return fail(s, 400, &format!("the KV file {name} is not read: {e}")),
    };
    let f = match read(&bytes) {
        Ok(f) => f,
        Err(why) => return fail(s, 400, &format!("the KV file {name} is not read: {why}")),
    };
    let h = &f.header;
    if (h.model.as_str(), h.revision.as_str(), h.level.as_str()) != (model.as_str(), revision.as_str(), level.as_str()) {
        let said = |m: &str, r: &str, l: &str| {
            format!("{m}{} at level {}", if r.is_empty() { String::new() } else { format!(" (revision {r})") }, if l.is_empty() { "(none said)" } else { l })
        };
        return fail(
            s,
            409,
            &format!("the KV file {name} holds {}; this server serves {}", said(&h.model, &h.revision, &h.level), said(&model, &revision, &level)),
        );
    }
    let root = u128::from_str_radix(&h.scope, 16).ok().filter(|_| h.block_tokens as usize == crate::kv::PAGE);
    let names = root.map(|r| crate::kv::block_names(r, &f.tokens, &[]));
    if names.as_deref() != Some(&f.blocks.iter().map(|b| b.key).collect::<Vec<_>>()[..]) {
        return fail(s, 400, &format!("the KV file {name}'s blocks are not named by its tokens (in blocks of {} in its scope)", crate::kv::PAGE));
    }
    let form = if h.form == "lossless12" { crate::kv_host::Form::Lossless12 } else { crate::kv_host::Form::Bf16 };
    let blocks = f.blocks.into_iter().map(|b| (b.key, crate::kv_host::HostBlock { form, bytes: b.bytes, states: b.states })).collect();
    let (out, back) = std::sync::mpsc::channel();
    let restored = engine(super::Job::Kv(KvJob::Restore { form: h.engine.clone(), blocks, out }))
        .map_err(|why| (503, why))
        .and_then(|()| back.recv().map_err(|_| (503, "the engine stopped".to_string())))
        .and_then(|r| r);
    match restored {
        Ok(n) => answer(s, 200, format!("{{\"name\":{},\"tokens\":{},\"blocks\":{n}}}", super::jstr(name), n * crate::kv::PAGE)),
        Err((code, why)) => fail(s, code, &format!("the KV file {name} is not restored: {why}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> KvFile {
        KvFile {
            header: Header {
                model: "m".into(),
                revision: "073a2132".into(),
                level: "bf16".into(),
                engine: "00112233445566778899aabbccddeeff".into(),
                form: "bf16".into(),
                block_tokens: 2,
                scope: format!("{:032x}", 7u128),
                saved_at: 1,
            },
            tokens: vec![1, 2, 3, 4],
            blocks: vec![Block { key: 9, bytes: vec![1, 2, 3], states: None }, Block { key: 10, bytes: vec![], states: Some(vec![5; 7]) }],
        }
    }

    /// The format read back as written; every byte that changes is refused (the checksum, or what the mark and version say before it); a file cut short, one
    /// with blocks that are not its tokens' and one past its bounds are refused in words.
    #[test]
    fn a_kv_file_reads_back_as_written_and_refuses_damage() {
        let f = sample();
        let b = write_bytes(&f);
        assert_eq!(read(&b), Ok(f.clone()));
        for i in 0..b.len() {
            let mut d = b.clone();
            d[i] ^= 0x40;
            assert!(read(&d).is_err(), "byte {i} changed and read");
        }
        assert!(read(&b[..b.len() - 1]).is_err() && read(b"").is_err() && read(MAGIC).is_err());
        let mut odd = f.clone();
        odd.blocks.pop();
        assert!(read(&write_bytes(&odd)).unwrap_err().contains("1 blocks for 4 tokens"));
        let mut big = f;
        big.header.block_tokens = 0;
        assert!(read(&write_bytes(&big)).unwrap_err().contains("block_tokens is 0"));
    }

    /// A save's name is a plain file name in the directory: nothing with a separator, `..`, a leading dot or past 64 characters.
    #[test]
    fn a_name_stays_in_its_directory() {
        for good in ["conv1", "a.b_c-d", "0"] {
            assert!(valid_name(good), "{good}");
        }
        for bad in ["", "../x", "a/b", "a\\b", ".hidden", "a..b", "x\0", &"a".repeat(65), "é", "NUL", "con", "Com1", "lpt9.x", "aux.glydkv"] {
            assert!(!valid_name(bad), "{bad:?}");
        }
        assert_eq!(path_of(std::path::Path::new("/d"), "c1"), Some(std::path::PathBuf::from("/d/c1.glydkv")));
    }

    /// A file is written whole and owner-only, over a link at its name without following it, and read only where it is a plain file within its bound.
    #[test]
    fn a_kv_file_is_written_owner_only_and_no_link_is_followed() {
        let dir = std::env::temp_dir().join(format!("glyd-kvfile-{}", crate::service::random_hex(8)));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.glydkv");
        write_file(&path, b"one").unwrap();
        assert_eq!(read_file(&path, 10).unwrap(), b"one");
        assert!(read_file(&path, 2).is_err(), "past its bound");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
            // a link at the name: read refuses it; a write replaces the link and leaves what it pointed at alone
            let target = dir.join("elsewhere");
            std::fs::write(&target, b"keep").unwrap();
            let link = dir.join("l.glydkv");
            std::os::unix::fs::symlink(&target, &link).unwrap();
            assert!(read_file(&link, 10).is_err());
            write_file(&link, b"new").unwrap();
            assert_eq!((std::fs::read(&target).unwrap(), std::fs::read(&link).unwrap()), (b"keep".to_vec(), b"new".to_vec()));
            assert!(!std::fs::symlink_metadata(&link).unwrap().file_type().is_symlink());
        }
        // (no file of the write is left beside it)
        assert!(std::fs::read_dir(&dir).unwrap().all(|e| !e.unwrap().file_name().to_string_lossy().ends_with(".tmp")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A server of the fake model with the host tier on and its KV files in `dir`: its address.
    fn serve(dir: &std::path::Path) -> std::net::SocketAddr {
        serve_on(dir, "127.0.0.1:0")
    }

    /// `serve` on the address `at` (`[::1]:0`: the other loopback family).
    fn serve_on(dir: &std::path::Path, at: &str) -> std::net::SocketAddr {
        use crate::sched::{tests::Fake, Sched};
        let rt = crate::runtime::context::Context::new();
        let _ = rt.kv_files.set(super::super::kv_file_dir(dir.to_str().unwrap()).unwrap());
        let f = Fake::new(64, 32);
        let window = f.store.len() * crate::kv::PAGE;
        let words: Vec<String> = (1..=1100).map(|i| format!(" w{i}")).collect();
        let refs: Vec<&str> = words.iter().map(String::as_str).collect();
        let shared = std::sync::Arc::new(super::super::Shared {
            tok: crate::tok::tests::toy(&refs),
            chat: None,
            name: "fake".to_string(),
            defaults: crate::sampler::Params { temperature: 1.0, ..Default::default() },
            window,
            vocab: 2048,
            operator: Default::default(),
            refused: &[],
            rt: rt.clone(),
        });
        let (tx, rx) = std::sync::mpsc::channel();
        let loading = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let addr = super::super::listen_in(at, "fake", window, None, false, tx.clone(), loading, crate::ops::Life::global(), rt.clone()).unwrap();
        std::thread::spawn(move || super::super::work_with(&mut Sched::new(f, 1).in_context(rt).host_tier(1 << 20), shared, &rx, &tx));
        addr
    }

    /// A POST with the account's secret for it in X-Glyd-Auth (`auth`) or none: its status and body.
    fn post(addr: std::net::SocketAddr, path: &str, body: &str, auth: bool) -> (u16, String) {
        use std::io::{Read, Write};
        let mac = crate::service::control_auth(crate::service::tests::SECRET, addr.port(), "POST", path, body, crate::service::now_secs());
        let auth = if auth { format!("X-Glyd-Auth: {mac}\r\n") } else { String::new() };
        let mut c = std::net::TcpStream::connect(addr).unwrap();
        let head =
            format!("POST {path} HTTP/1.1\r\nHost: x\r\n{auth}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
        c.write_all(format!("{head}{body}").as_bytes()).unwrap();
        let mut raw = String::new();
        c.read_to_string(&mut raw).unwrap();
        let (head, rest) = raw.split_once("\r\n\r\n").unwrap();
        (head.split_whitespace().nth(1).unwrap().parse().unwrap(), rest.to_string())
    }

    /// `glyd kv` against a real `glyd serve` (#594, the review of #1276): the server answers the challenge with its proof of the account's secret for the
    /// address and port dialled, so the command's request goes and is answered; that proof is not the service's (`glyd stop`, `ps` and `run` do not take a
    /// serve for it); no proof is given on /v1/health (a path the service passes on), to a request that came through the service, or for another port.
    #[test]
    fn glyd_kv_is_answered_by_a_real_server_that_proves_the_secret() {
        let dir = std::env::temp_dir().join(format!("glyd-kvproof-{}", crate::service::random_hex(8)));
        std::fs::create_dir_all(&dir).unwrap();
        let addr = serve(&dir);
        let (st, b) = crate::service::tests::kv_send_for_test(addr.port(), "/v1/glyd/kv/restore", r#"{"name":"none-such"}"#).unwrap();
        assert!(st == 404 && b.contains("no KV file is named none-such"), "{st} {b}");
        assert!(!crate::service::tests::verified_for_test(addr.port()), "a serve's proof is not the service's");
        assert!(crate::service::tests::proof_kept_for_test(addr.port(), true), "the request goes on the connection the proof came on (#1295)");
        let health = |path: &str, extra: &str| {
            use std::io::{Read, Write};
            let mut c = std::net::TcpStream::connect(addr).unwrap();
            c.write_all(format!("GET {path} HTTP/1.1\r\nHost: x\r\n{extra}Connection: close\r\n\r\n").as_bytes()).unwrap();
            let mut raw = String::new();
            c.read_to_string(&mut raw).unwrap();
            raw
        };
        let p = addr.port();
        assert!(health(&format!("/health?challenge=abc&port={p}"), "").contains("\"proof\""), "the server's own port: a proof");
        for (path, extra) in [
            (format!("/v1/health?challenge=abc&port={p}"), ""),
            (format!("/health?challenge=abc&port={}", p ^ 1), ""),
            ("/health?challenge=abc".to_string(), ""),
            (format!("/health?challenge=abc&port={p}"), "X-Glyd-Caller: 127.0.0.1 - 1 00\r\n"),
        ] {
            let raw = health(&path, extra);
            assert!(raw.contains("200 OK") && !raw.contains("proof"), "{path} {extra}: {raw}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A program that holds the port `glyd kv` dials and passes everything on to the real server elsewhere (another port; the other loopback family on the
    /// same port, where both can be held): the proof that comes back is for the real server's address and port, not the dialled ones, so the command is
    /// refused, and the relay sees the challenge alone, neither the key nor the conversation.
    #[test]
    fn glyd_kv_refuses_a_relay_to_the_real_server() {
        let dir = std::env::temp_dir().join(format!("glyd-kvrelay-{}", crate::service::random_hex(8)));
        std::fs::create_dir_all(&dir).unwrap();
        let relay = |listener: std::net::TcpListener, to: std::net::SocketAddr| {
            let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
            let back = std::sync::Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
            let got = seen.clone();
            let answered = back.clone();
            std::thread::spawn(move || {
                for c in listener.incoming().flatten() {
                    let Ok(up) = std::net::TcpStream::connect(to) else { continue };
                    let (mut c2, mut up2) = (crate::os::another(&c).unwrap(), crate::os::another(&up).unwrap());
                    let answered = answered.clone();
                    std::thread::spawn(move || {
                        use std::io::Read;
                        // (passed on as it comes: a server that keeps the connection for a request after its proof sends no end)
                        let mut buf = [0u8; 4096];
                        while let Ok(n @ 1..) = up2.read(&mut buf) {
                            answered.lock().unwrap().extend_from_slice(&buf[..n]);
                            if std::io::Write::write_all(&mut c2, &buf[..n]).is_err() {
                                break;
                            }
                        }
                        let _ = c2.shutdown(std::net::Shutdown::Write);
                    });
                    let (mut c, mut up) = (c, up);
                    let mut buf = [0u8; 4096];
                    loop {
                        use std::io::{Read, Write};
                        match c.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                got.lock().unwrap().extend_from_slice(&buf[..n]);
                                if up.write_all(&buf[..n]).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                    let _ = up.shutdown(std::net::Shutdown::Write);
                }
            });
            (seen, back)
        };
        let body = r#"{"name":"c1","prompt":"my private conversation"}"#;
        type Seen = std::sync::Arc<std::sync::Mutex<Vec<u8>>>;
        let check = |port: u16, (seen, back): &(Seen, Seen), proved: bool| {
            let e = crate::service::tests::kv_send_for_test(port, "/v1/glyd/kv/save", body).unwrap_err();
            assert!(e.contains("does not prove this account's secret"), "{e}");
            let got = String::from_utf8_lossy(&seen.lock().unwrap()).to_string();
            assert!(got.starts_with("GET /health?challenge="), "{got}");
            for secret in ["sk-test", "my private conversation", "kv/save"] {
                assert!(!got.contains(secret), "{secret} reached the relay: {got}");
            }
            // (across families the real server did answer with its proof: for the address it was reached on, not the one dialled)
            let back = String::from_utf8_lossy(&back.lock().unwrap()).to_string();
            assert_eq!(back.contains("\"proof\""), proved, "{back}");
        };
        // another port
        let real = serve(&dir);
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let p = l.local_addr().unwrap().port();
        let seen = relay(l, real);
        check(p, &seen, false);
        // the same port in the other family: the real server on [::1]:P, the relay on 127.0.0.1:P (where IPv6 is there). The server binds port 0 and
        // is started again where 127.0.0.1 at its port is another's (`beside`); the first such clash is forced here, so the test meets it every run.
        if std::net::TcpListener::bind("[::1]:0").is_ok() {
            let held = std::sync::Mutex::new(Vec::new());
            let (real6, (), l, starts) =
                crate::server::tests::beside("127.0.0.1", || (serve_on(&dir, "[::1]:0"), ()), crate::server::tests::clash_once("127.0.0.1", &held));
            assert!(starts >= 2, "the forced clash was met");
            let seen = relay(l, real6);
            check(real6.port(), &seen, true);
        } else {
            eprintln!("no IPv6 loopback here: the same-port relay across families was not run");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The routes end to end on the fake model: a conversation run, saved (the account's secret needed), the server restarted (another server, the same
    /// directory), restored, and run again: the same reply, its saved start found and not run again. The file is owner-only; a name that would leave the
    /// directory, a file not there, a file of another model (said by name) and one damaged are refused, and nothing is written outside the directory.
    #[test]
    fn a_saved_conversation_is_restored_by_a_new_server_and_goes_on_the_same() {
        let dir = std::env::temp_dir().join(format!("glyd-kvroutes-{}", crate::service::random_hex(8)));
        std::fs::create_dir_all(&dir).unwrap();
        let prompt: String = (1..=50).map(|i| format!(" w{i}")).collect();
        let ask = format!(r#"{{"prompt":"{prompt}","max_tokens":8,"temperature":0,"cache_salt":"conv"}}"#);
        let first = serve(&dir);
        let (st, a) = crate::server::tests::call(first, "/v1/completions", &ask);
        assert_eq!(st, 200, "{a}");
        let save = format!(r#"{{"name":"conv-1","prompt":"{prompt}","cache_salt":"conv"}}"#);
        let (st, b) = post(first, "/v1/glyd/kv/save", &save, false);
        assert!(st == 403 && b.contains("X-Glyd-Auth"), "no secret: {st} {b}");
        let (st, b) = post(first, "/v1/glyd/kv/save", &save, true);
        assert_eq!(st, 200, "{b}");
        let said = json::parse(&b).unwrap();
        let held = said.get("tokens").and_then(Value::as_u64).unwrap();
        assert!(held >= 48 && said.get("blocks").and_then(Value::as_u64) == Some(held / 16), "{b}");
        let path = dir.join("conv-1.glydkv");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(std::fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);
        }
        // a new server: restored, and the same request is the same reply, its saved start found (counted in its usage: it has a cache_salt)
        let second = serve(&dir);
        let (st, b) = post(second, "/v1/glyd/kv/restore", r#"{"name":"conv-1"}"#, true);
        assert_eq!((st, json::parse(&b).unwrap().get("tokens").and_then(Value::as_u64)), (200, Some(held)), "{b}");
        let (st, again) = crate::server::tests::call(second, "/v1/completions", &ask);
        let text = |b: &str| {
            json::parse(b)
                .unwrap()
                .get("choices")
                .and_then(Value::as_array)
                .and_then(|c| c.first())
                .and_then(|c| c.get("text"))
                .and_then(Value::as_str)
                .map(str::to_string)
        };
        let found = |b: &str| {
            json::parse(b).unwrap().get("usage").and_then(|u| u.get("prompt_tokens_details")).and_then(|d| d.get("cached_tokens")).and_then(Value::as_u64)
        };
        assert_eq!((st, text(&again)), (200, text(&a)), "{again}");
        assert_eq!(found(&again), Some(held), "{again}");
        // refused: a name that leaves the directory, a file not there, no secret
        for (body, code, want) in [
            (r#"{"name":"../conv-1"}"#, 400, "name: 1 to 64"),
            (r#"{"name":"/etc/passwd"}"#, 400, "name: 1 to 64"),
            (r#"{"name":"none-such"}"#, 404, "no KV file is named none-such"),
        ] {
            let (st, b) = post(second, "/v1/glyd/kv/restore", body, true);
            assert!(st == code && b.contains(want), "{body}: {st} {b}");
        }
        assert_eq!(post(second, "/v1/glyd/kv/restore", r#"{"name":"conv-1"}"#, false).0, 403);
        // another model's file, said by name; a damaged one
        let mut f = read(&std::fs::read(&path).unwrap()).unwrap();
        f.header.model = "org/other".into();
        f.header.level = "linnet".into();
        write_file(&dir.join("other.glydkv"), &write_bytes(&f)).unwrap();
        let (st, b) = post(second, "/v1/glyd/kv/restore", r#"{"name":"other"}"#, true);
        assert!(st == 409 && b.contains("holds org/other at level linnet; this server serves fake at level (none said)"), "{st} {b}");
        // a file whose checksum holds but one of whose blocks this engine cannot read: refused whole, nothing kept
        let mut g = read(&std::fs::read(&path).unwrap()).unwrap();
        g.blocks[1].bytes.pop();
        write_file(&dir.join("badblock.glydkv"), &write_bytes(&g)).unwrap();
        let (st, b) = post(second, "/v1/glyd/kv/restore", r#"{"name":"badblock"}"#, true);
        assert!(st == 400 && b.contains("block 1 of the file is not one this engine reads"), "{st} {b}");
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[40] ^= 1;
        write_file(&dir.join("bad.glydkv"), &bytes).unwrap();
        let (st, b) = post(second, "/v1/glyd/kv/restore", r#"{"name":"bad"}"#, true);
        assert!(st == 400 && b.contains("not read"), "{st} {b}");
        // (what the directory holds: the three files written, nothing else)
        let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        names.sort();
        assert_eq!(names, ["bad.glydkv", "badblock.glydkv", "conv-1.glydkv", "other.glydkv"]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
