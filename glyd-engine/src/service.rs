//! The background service: `glyd service` owns the API port, loads a model on the first request that names it and unloads it when it has been idle for the keep-alive,
//! with several models held at once (the least recently used idle one makes room).
//!
//! It is a supervisor, not a second server: each model is `glyd serve MODEL` as a child process on a loopback port of its own (the server's code, constrained decoding and
//! all, runs unchanged), and the service passes the request through to it and streams the answer back. A model leaves the GPU by its process ending, which frees all of its
//! memory. The service answers `/health`, `/v1/models`, `/v1/glyd/service` (what `glyd ps` shows) and `/v1/glyd/unload` (`glyd stop`) itself, and manages the models over
//! HTTP (#563): a pull with its progress (`/api/pull`), a delete (`/api/delete`), a load beside the unload, and a stream of status events (`/v1/glyd/events`).
//!
//! Secure by default: it listens on 127.0.0.1 and refuses a Host that is not a loopback name and an Origin that is not its own (as `glyd serve` does); `--host` is the user's
//! word to open it (with the same warning); the API key (GLYD_API_KEY) guards /v1; and it loads only models that are downloaded already. A request that pulls, deletes,
//! loads or unloads a model carries the account's secret (`control_auth`, as `glyd stop` does) and comes from this computer's own address unless the operator said
//! otherwise (`--allow-remote-manage`); a pull is off unless the operator turned it on (`--allow-pull`), and names a Hub model, never a path; a delete takes out only
//! what the store holds under the name it knows.

use crate::args::Args;
use crate::conv::Part;
use crate::models::{self, Manifest};
use crate::store;
use crate::term::{self, Line};
use std::collections::HashSet;
use std::io::{BufRead, IsTerminal, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The port the service has unless it is told another: fixed, so that a client and `glyd run` find it (11434 is also where Ollama's clients look). A port in use is an error that
/// names the program, never a move to another port.
pub const DEFAULT_PORT: u16 = 11434;
/// How long a model stays loaded after its last request.
pub const DEFAULT_KEEP_ALIVE: Duration = Duration::from_secs(300);
/// How many models the service holds at once (the least recently used idle one is unloaded to make room).
pub const DEFAULT_MAX_LOADED: usize = 2;
/// The ceiling where the GPU's memory can be read (models are then held by memory, and this only stops a runaway).
pub const MAX_LOADED_BY_MEMORY: usize = 16;
/// How long a request waits for a place where every loaded model is in use.
const DEFAULT_WAIT_FOR_ROOM: Duration = Duration::from_secs(30);
/// How long a model may take to load before the request that waits for it is answered with a refusal (a 100 GB model on a slow disk takes long).
const LOAD_TIMEOUT: Duration = Duration::from_secs(1800);
/// The largest request body the service takes (images go in as base64).
const MAX_BODY: usize = 128 << 20;
const MAX_HEAD: usize = 64 << 10;

// ---- small pure pieces ---------------------------------------------------------------------------------------------------------------------------------------

/// `5m`, `90s`, `2h`, `1h30m`, `0` (unload as soon as the request is done), a bare number (seconds); `never` or `-1`: None (kept until the service stops).
pub fn parse_duration(s: &str) -> Result<Option<Duration>, String> {
    let t = s.trim().to_ascii_lowercase();
    if t == "never" || t == "-1" || t == "inf" {
        return Ok(None);
    }
    let bad = || format!("{s}: a time as 90s, 5m, 2h or 1h30m, 0 (unload at once) or never");
    if t.is_empty() {
        return Err(bad());
    }
    if let Ok(n) = t.parse::<u64>() {
        return Ok(Some(Duration::from_secs(n)));
    }
    let (mut total, mut num) = (0u64, String::new());
    for c in t.chars() {
        if c.is_ascii_digit() {
            num.push(c);
            continue;
        }
        let n: u64 = num.parse().map_err(|_| bad())?;
        num.clear();
        total += n * match c {
            's' => 1,
            'm' => 60,
            'h' => 3600,
            _ => return Err(bad()),
        };
    }
    if !num.is_empty() {
        return Err(bad());
    }
    Ok(Some(Duration::from_secs(total)))
}

/// A time for a person: `4m12s`, `3h`.
fn human(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..=59 => format!("{s}s"),
        60..=3599 => format!("{}m{:02}s", s / 60, s % 60),
        _ => format!("{}h{:02}m", s / 3600, s % 3600 / 60),
    }
}

/// The program named in `lsof -Fpc` output (`p1234\ncollama\n`).
pub fn parse_lsof(out: &str) -> Option<String> {
    let (mut pid, mut name) = (None, None);
    for l in out.lines() {
        match l.split_at_checked(1) {
            Some(("p", r)) if pid.is_none() => pid = Some(r.to_string()),
            Some(("c", r)) if name.is_none() => name = Some(r.to_string()),
            _ => {}
        }
    }
    Some(format!("{} (pid {})", name?, pid?))
}

/// The program named in `ss -ltnpH` output (`LISTEN 0 4096 127.0.0.1:11434 0.0.0.0:* users:(("ollama",pid=812,fd=3))`).
pub fn parse_ss(out: &str) -> Option<String> {
    let u = out.lines().find_map(|l| l.split_once("users:((\"")?.1.into())?;
    let (name, rest) = u.split_once('"')?;
    let pid: String = rest.split_once("pid=")?.1.chars().take_while(char::is_ascii_digit).collect();
    Some(format!("{name} (pid {pid})"))
}

/// The program that listens on `port`, where the system says (lsof, else ss; Windows: netstat and tasklist).
pub fn port_owner(port: u16) -> Option<String> {
    let run = |prog: &str, args: &[&str]| {
        std::process::Command::new(prog)
            .args(args)
            .stderr(std::process::Stdio::null())
            .output()
            .ok()
            .filter(|o| o.status.success() || !o.stdout.is_empty())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
    };
    if cfg!(windows) {
        let net = run("netstat", &["-ano", "-p", "TCP"])?;
        let pid = net
            .lines()
            .find(|l| l.contains("LISTENING") && l.split_whitespace().nth(1).is_some_and(|a| a.ends_with(&format!(":{port}"))))?
            .split_whitespace()
            .last()?
            .to_string();
        let t = run("tasklist", &["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])?;
        let name = t.split(',').next()?.trim_matches(['"', ' ', '\r', '\n']).to_string();
        return Some(format!("{name} (pid {pid})"));
    }
    run("lsof", &["-nP", &format!("-iTCP:{port}"), "-sTCP:LISTEN", "-Fpc"])
        .and_then(|o| parse_lsof(&o))
        .or_else(|| run("ss", &["-ltnpH", "sport", "=", &format!(":{port}")]).and_then(|o| parse_ss(&o)))
}

/// Where this account's own files of the running programs are: the secret, the logs.
pub(crate) fn state_dir() -> PathBuf {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("XDG_STATE_HOME").unwrap_or_else(|| Path::new(&crate::os::home()).join(".local").join("state")).join("glyd")
}

/// Where the service's logs are (a model's worker writes one file each).
pub fn log_dir() -> PathBuf {
    state_dir().join("logs")
}

pub(crate) fn api_key() -> Option<String> {
    ["GLYD_API_KEY", "VLLM_API_KEY"].iter().find_map(|k| std::env::var(k).ok()).filter(|k| !k.is_empty())
}

fn key_ok(key: &Option<String>, auth: Option<&str>) -> bool {
    use sha2::{Digest, Sha256};
    let Some(key) = key else { return true };
    let Some((scheme, token)) = auth.and_then(|a| a.split_once(' ')) else { return false };
    let (got, want): ([u8; 32], [u8; 32]) = (Sha256::digest(token.as_bytes()).into(), Sha256::digest(key.as_bytes()).into());
    scheme.eq_ignore_ascii_case("bearer") && got.iter().zip(&want).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0
}

// ---- who is the service: a secret of this account's --------------------------------------------------------------------------------------------------------

/// Where the service keeps this account's secret (a file only this account can read): the service proves it has it, and a command that would send a key, or stop the service,
/// first asks for the proof. A program that took the port before the service did cannot give it, and a user of the computer who is not this account cannot ask for a stop.
pub(crate) fn secret_path() -> PathBuf {
    state_dir().join("service.secret")
}

pub(crate) fn random_hex(bytes: usize) -> String {
    let mut b = vec![0u8; bytes];
    #[cfg(unix)]
    let got = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_ok();
    #[cfg(windows)]
    let got = {
        // (the system's own source, BCryptGenRandom with the system-preferred generator)
        #[link(name = "bcrypt")]
        extern "system" {
            fn BCryptGenRandom(algorithm: *mut std::ffi::c_void, buffer: *mut u8, count: u32, flags: u32) -> i32;
        }
        // SAFETY: the buffer is `b`'s own bytes, and the count is its length.
        unsafe { BCryptGenRandom(std::ptr::null_mut(), b.as_mut_ptr(), b.len() as u32, 2) == 0 }
    };
    #[cfg(not(any(unix, windows)))]
    let got = false;
    if !got {
        // (no system source: the keys of std's hasher, which the system seeds, one for each eight bytes)
        use std::hash::{BuildHasher, Hasher};
        for (i, c) in b.chunks_mut(8).enumerate() {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_usize(i);
            c.copy_from_slice(&h.finish().to_le_bytes()[..c.len()]);
        }
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The account's secret, made (mode 0600) where there is none yet: by the service, `glyd code`, and a machine of a cluster for its API
/// (`server::afar`).
pub(crate) fn ensure_secret() -> Result<String, String> {
    secret_at(&secret_path())
}

/// `ensure_secret` at `path`. The file is written whole under a name of its own and then given its name, which only one of several programs that start at once can do: the
/// others take that one's secret, so that all of them prove the same.
fn secret_at(path: &Path) -> Result<String, String> {
    if let Some(s) = read_secret_at(path) {
        return Ok(s);
    }
    if let Some(d) = path.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let secret = random_hex(32);
    let own = path.with_extension(format!("{}.new", random_hex(8)));
    let mut o = std::fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    let kept = o.open(&own).and_then(|mut f| f.write_all(secret.as_bytes())).and_then(|()| match std::fs::hard_link(&own, path) {
        Ok(()) => Ok(secret),
        Err(e) => match read_secret_at(path) {
            Some(first) => Ok(first),
            // (a file that is there and holds no secret, or a file system without links)
            None => std::fs::rename(&own, path).map(|()| secret).map_err(|_| e),
        },
    });
    let _ = std::fs::remove_file(&own);
    kept.map_err(|e| format!("{}: {e}", path.display()))
}

fn read_secret() -> Option<String> {
    read_secret_at(&secret_path())
}
fn read_secret_at(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string()).filter(|s| s.len() >= 32)
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha_hex(s: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex(&Sha256::digest(s))
}

/// HMAC-SHA256 (RFC 2104).
pub(crate) fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let (mut ipad, mut opad) = ([0x36u8; 64], [0x5cu8; 64]);
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let inner = Sha256::new().chain_update(ipad).chain_update(msg).finalize();
    Sha256::new().chain_update(opad).chain_update(inner).finalize().into()
}

/// What a service older than this glyd answered to a challenge: over the port alone, not the address its connection reached. Read only to tell such a
/// service, which is refused in words (`Answer::Older`), never taken.
fn old_service_proof(secret: &str, port: u16, challenge: &str) -> String {
    hex(&hmac_sha256(secret.as_bytes(), format!("glyd-health\0{port}\0{challenge}").as_bytes()))
}

/// The proof of the account's secret a Glyd on this computer gives to a challenge (#594, #1295), one code path for both roles: under a key derived from
/// the secret for the role (never the secret itself), over the role, the address the connection reached (the accepted socket's own, canonical), the port
/// and the challenge. A service's proof never passes for a server's nor the other way round, and a proof given on another address or port (to a program
/// that holds the dialled one and passed the challenge on) is not the one asked for.
pub(crate) fn proof_of(role: Role, secret: &str, local: std::net::IpAddr, port: u16, challenge: &str) -> String {
    let name = match role {
        Role::Service => "glyd-service-health",
        Role::Serve => "glyd-serve-health",
    };
    let derived = hmac_sha256(secret.as_bytes(), format!("{name}-key").as_bytes());
    hex(&hmac_sha256(&derived, format!("{name}\0{}\0{port}\0{challenge}", local.to_canonical()).as_bytes()))
}

/// What a Glyd of `role` on `port` puts in its `/health` answer for a request whose query is `query`: its proof (`proof_of`) for the challenge it names.
/// Only for a request from this computer's own address (`peer`), that reached it on `local`, that names its own port (`port=`), and that did not come
/// through the service (`via_service`: it carried a caller line). None otherwise, or with no challenge.
fn proof_for(
    role: Role,
    secret: &str,
    port: u16,
    query: &str,
    peer: Option<std::net::IpAddr>,
    local: Option<std::net::IpAddr>,
    via_service: bool,
) -> Option<String> {
    let c = challenge_of(query)?;
    let asked: u16 = query.split('&').find_map(|kv| kv.strip_prefix("port="))?.parse().ok()?;
    if asked != port || via_service || !peer.is_some_and(|ip| ip.to_canonical().is_loopback()) {
        return None;
    }
    Some(proof_of(role, secret, local?, port, c))
}

pub(crate) fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// The header value that authorizes one control request (`stop`, `unload`) to the service on `port`: a MAC of the request and the time, which the secret itself is never sent for and
/// which is good for a minute and for this request alone.
pub(crate) fn control_auth(secret: &str, port: u16, method: &str, path: &str, body: &str, ts: u64) -> String {
    let msg = format!("glyd-control\0{port}\0{method}\0{path}\0{ts}\0{}", sha_hex(body.as_bytes()));
    format!("{ts}.{}", hex(&hmac_sha256(secret.as_bytes(), msg.as_bytes())))
}

/// Whether `header` (an `X-Glyd-Auth` value) is the MAC of `secret` for this port, this request and a time within a minute (`control_auth`).
fn mac_ok(secret: &str, port: u16, method: &str, path: &str, body: &[u8], header: Option<&str>) -> bool {
    let Some((ts, mac)) = header.and_then(|h| h.split_once('.')) else { return false };
    let Ok(t) = ts.parse::<u64>() else { return false };
    if now_secs().abs_diff(t) > 60 {
        return false;
    }
    let want = control_auth(secret, port, method, path, &String::from_utf8_lossy(body), t);
    let got = format!("{ts}.{mac}");
    got.len() == want.len() && got.bytes().zip(want.bytes()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0
}

/// The key two `glyd serve` of this account prove themselves to each other by before a prompt is handed over (src/server/apart.rs): made of the account's
/// secret for that alone, so that no proof of one use is another's.
pub(crate) fn handover_key() -> Result<[u8; 32], String> {
    #[cfg(not(test))]
    let secret = ensure_secret()?;
    #[cfg(test)]
    let secret = tests::SECRET.to_string();
    Ok(hmac_sha256(secret.as_bytes(), b"glyd-handover-key"))
}

/// The account's secret as `glyd serve` reads it for a request that manages it (a test's server has one of its own).
#[cfg(not(test))]
pub(crate) fn account_secret() -> Option<String> {
    read_secret()
}

#[cfg(test)]
pub(crate) fn account_secret() -> Option<String> {
    Some(tests::SECRET.to_string())
}

/// Whether `glyd serve` on `port` takes a request that manages it (`POST /abort_request` with no id, which ends every request): the rules the service's own
/// management requests have, `glyd stop`'s. It comes from this computer's own address (`peer`), and carries in `X-Glyd-Auth` (`header`) the MAC of this
/// account's secret for this port, this request and a time within a minute (`control_auth`). Err: why not, in words.
pub(crate) fn manage_check(peer: Option<std::net::IpAddr>, port: u16, method: &str, path: &str, body: &[u8], header: Option<&str>) -> Result<(), String> {
    manage_check_of("a request that ends every request", peer, port, method, path, body, header)
}

/// `manage_check` for another request that manages the server, `what` in the refusal's words (`glyd serve`'s `/api/create` and `/api/copy`, which write the
/// model store: "a request that writes the model store").
pub(crate) fn manage_check_of(
    what: &str,
    peer: Option<std::net::IpAddr>,
    port: u16,
    method: &str,
    path: &str,
    body: &[u8],
    header: Option<&str>,
) -> Result<(), String> {
    if !peer.is_some_and(|ip| ip.to_canonical().is_loopback()) {
        return Err(format!("{what} is taken from this computer's own address only{}", peer.map_or(String::new(), |ip| format!(", not from {ip}"))));
    }
    let Some(secret) = account_secret() else {
        return Err(format!("{what} carries this account's secret in X-Glyd-Auth (docs/service.md), and this account has none yet: glyd service makes it"));
    };
    if !mac_ok(&secret, port, method, path, body, header) {
        return Err(format!(
            "this is for the account that runs the server: {what} carries the account's secret in X-Glyd-Auth, as glyd stop does (docs/service.md)"
        ));
    }
    Ok(())
}

/// The header in which the service tells a model's server who the caller of a request it passes on is (#1130): the caller's address as the shares count it
/// (`conns::address_of`), the key it matched (`ops::key_id`, `-` for none), a time, and the MAC of this account's secret over them, the model's port and the
/// request's id. A model's server reads it only from this computer's own address and with a good MAC (`caller_check`); the service drops any its own callers
/// send (`forward`).
pub(crate) const CALLER_HEADER: &str = "X-Glyd-Caller";

/// The longest `CALLER_HEADER` value a model's server reads: an IPv6 address, a key, a time and a MAC fit in well under it.
const CALLER_MOST: usize = 256;

/// The MAC of a caller's line (`CALLER_HEADER`), under a key of its own derived from the account's secret (an HMAC of a fixed label), never the secret itself.
fn caller_mac(secret: &str, port: u16, addr: &str, key: &str, rid: &str, ts: &str) -> String {
    let derived = hmac_sha256(secret.as_bytes(), b"glyd-caller-key");
    hex(&hmac_sha256(&derived, format!("glyd-caller\0{port}\0{addr}\0{key}\0{rid}\0{ts}").as_bytes()))
}

/// The value of `CALLER_HEADER` for a request passed on to the model's server on `port`: from `addr` (as the shares count it), with the key it matched, and
/// the id it carries (`X-Request-Id`), at `ts`.
pub(crate) fn caller_value(secret: &str, port: u16, addr: std::net::IpAddr, key: Option<u64>, rid: &str, ts: u64) -> String {
    let addr = crate::server::conns::address_of(addr).to_string();
    let key = key.map_or("-".to_string(), |k| format!("{k:016x}"));
    let ts = ts.to_string();
    let mac = caller_mac(secret, port, &addr, &key, rid, &ts);
    format!("{addr} {key} {ts} {mac}")
}

/// The caller of a request to a model's server on `port`, as `glyd service` verified it (#1130): the address in its `CALLER_HEADER` (`value`), where the
/// request came from this computer's own address (`peer`), the header's MAC is this account's secret's for this port, the request's id (`rid`), and a time
/// within a minute, and the key it names, where it names one, is the one the request carries (`auth`). None otherwise: the request is its connection's, as
/// any other (a forged or replayed header, one from another address, or one sent by a program on this computer that has not the secret, changes nothing).
pub(crate) fn caller_check(peer: Option<std::net::IpAddr>, port: u16, value: Option<&str>, rid: Option<&str>, auth: Option<&str>) -> Option<std::net::IpAddr> {
    let value = value.filter(|v| v.len() <= CALLER_MOST)?;
    if !peer.is_some_and(|ip| ip.to_canonical().is_loopback()) {
        return None;
    }
    let mut parts = value.split(' ');
    let (addr, key, ts, mac) = (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
    if parts.next().is_some() || mac.len() != 64 {
        return None;
    }
    let ip: std::net::IpAddr = addr.parse().ok()?;
    let t: u64 = ts.parse().ok()?;
    if now_secs().abs_diff(t) > 60 {
        return None;
    }
    if key != "-" && u64::from_str_radix(key, 16).ok()? != crate::server::caller_of(auth) {
        return None;
    }
    let want = caller_mac(&caller_secret()?, port, addr, key, rid.unwrap_or("-"), ts);
    (mac.bytes().zip(want.bytes()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0).then_some(ip)
}

/// This account's secret as a model's server reads it for `caller_check`: read once it is there (the service makes it before it starts a model).
#[cfg(not(test))]
fn caller_secret() -> Option<String> {
    static KEPT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if let Some(s) = KEPT.get() {
        return Some(s.clone());
    }
    let s = read_secret()?;
    Some(KEPT.get_or_init(|| s).clone())
}

#[cfg(test)]
fn caller_secret() -> Option<String> {
    account_secret()
}

/// The header by which the door of Glyd Code (`Way`) puts a request into the cache scope of this account's Glyd Code: what it leaves in the cache is found by that alone, and its usage says how much of
/// it was found, which a request with no scope is not told (`server::told`). The body goes on as the program sent it.
pub(crate) const SCOPE_HEADER: &str = "X-Glyd-Scope";

/// The longest `SCOPE_HEADER` value that is read: a scope, a time and a MAC fit in well under it.
const SCOPE_MOST: usize = 256;

/// The cache scope of this account's Glyd Code, made of its secret for that alone.
fn code_scope(secret: &str) -> [u8; 32] {
    hmac_sha256(secret.as_bytes(), b"glyd-code-scope")
}

/// The value of `SCOPE_HEADER` that puts one request to the server on `port` into `scope`: the scope, the time, and the MAC of this account's secret (under a key of its own) over both, the port, the
/// method, the path as it is sent and the length of the body.
pub(crate) fn scope_value(secret: &str, port: u16, method: &str, path: &str, len: usize, scope: &[u8; 32], ts: u64) -> String {
    let (derived, scope) = (hmac_sha256(secret.as_bytes(), b"glyd-scope-key"), hex(scope));
    let mac = hmac_sha256(&derived, format!("glyd-scope\0{port}\0{method}\0{path}\0{len}\0{scope}\0{ts}").as_bytes());
    format!("{scope}.{ts}.{}", hex(&mac))
}

/// The scope that a request to the server on `port` was put into by its line `value` (`scope_value`), where that was signed within a minute for this port, method, path and length. `len`: the length
/// that its head says; None: it says none (a body in chunks). None otherwise: the request is as any other.
pub(crate) fn scope_check(port: u16, method: &str, path: &str, len: Option<usize>, value: Option<&str>) -> Option<[u8; 32]> {
    let value = value.filter(|v| v.len() <= SCOPE_MOST)?;
    let mut parts = value.split('.');
    let (said, ts) = (parts.next().filter(|s| s.len() == 64 && s.is_ascii())?, parts.next()?.parse::<u64>().ok()?);
    if now_secs().abs_diff(ts) > 60 {
        return None;
    }
    let mut scope = [0u8; 32];
    for (i, b) in scope.iter_mut().enumerate() {
        *b = u8::from_str_radix(&said[2 * i..2 * i + 2], 16).ok()?;
    }
    let want = scope_value(&caller_secret()?, port, method, path, len?, &scope, ts);
    (value.len() == want.len() && value.bytes().zip(want.bytes()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0).then_some(scope)
}

/// The challenge in a `/health` request's query (`challenge=...`), where it has one of a sane length.
fn challenge_of(query: &str) -> Option<&str> {
    query.split('&').find_map(|kv| kv.strip_prefix("challenge=")).filter(|c| !c.is_empty() && c.len() <= 128)
}

/// The proof `glyd serve` gives (#594), in a domain of its own: under a key derived from the account's secret (never the secret itself), over the role, the
/// address the connection reached and the port, so that a server's proof never passes for the service's (`proof`) nor the other way round, and a proof
/// the real server gave on another address or port (to a program that holds the dialled one and passed the challenge on) is not the one asked for.
#[cfg(test)]
pub(crate) fn serve_proof_of(secret: &str, local: std::net::IpAddr, port: u16, challenge: &str) -> String {
    proof_of(Role::Serve, secret, local, port, challenge)
}

/// What `glyd serve` on `port` puts in its `/health` answer for a request whose query is `query` (#594): its proof (`serve_proof_of`) for the challenge
/// it names, so that `glyd kv` sends its key and its text to this account's own server alone. Only for a request from this computer's own address (`peer`),
/// that reached the server on `local`, that names the server's own port (`port=`), and that did not come through the service (`via_service`: it carried a
/// caller line). None otherwise, or with no challenge or no secret.
pub(crate) fn serve_proof(port: u16, query: &str, peer: Option<std::net::IpAddr>, local: Option<std::net::IpAddr>, via_service: bool) -> Option<String> {
    proof_for(Role::Serve, &caller_secret()?, port, query, peer, local, via_service)
}

/// Whose proof a challenge asks for: the service's (`proof`) or a `glyd serve`'s (`serve_proof_of`); each is taken for its own alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Role {
    Service,
    Serve,
}

/// What answers on a port to a challenge made now.
enum Answer {
    /// It proved the account's secret, in the role asked for, for the address and port dialled; with the connection it proved it on, kept open for the
    /// request that follows (#1295: nothing can take the port between the check and the request), or None where the program closed it (a glyd older than
    /// this one: the request then goes on a connection of its own).
    Proved(Option<TcpStream>),
    /// Something answered, without that proof (another program, another account's glyd, a glyd of the other role, or one older than the challenge).
    Unproved,
    /// Nothing answered: why.
    Silent(String),
    /// A service older than this glyd answered, with a proof over its port alone (not the address reached): refused, never taken.
    Older,
}

/// How long a challenge may take, its connection and its whole answer each.
const CHALLENGE_TIME: Duration = Duration::from_secs(3);

/// The most of a challenge's answer that is read (a proof is 64 hex digits in a short JSON object).
const CHALLENGE_MOST: usize = 64 << 10;

/// The most of any answer a command reads from a program on this computer (#1295): a listener that sends without end is cut here, not read into memory.
pub const ANSWER_MOST: usize = 64 << 20;

/// An answer read from `s` before `until` (the whole answer, not each read: a listener that sends one byte at a time is cut at the deadline), of at most
/// `most` bytes in all: (status, body, whether the connection may carry another request: the answer said `Connection: keep-alive` and a length, and the
/// body of that length is read, nothing past it). Err in words.
pub(crate) fn read_answer(s: &mut TcpStream, until: Instant, most: usize) -> Result<(u16, String, bool), String> {
    read_answer_from(&mut Held { s, until }, until, most)
}

/// A connection whose every read and write ends at one time, whatever is made of them above it (a TLS record that comes a byte at a time is many reads).
pub(crate) struct Held<'a> {
    pub s: &'a TcpStream,
    pub until: Instant,
}

impl Held<'_> {
    fn left(&self) -> std::io::Result<Duration> {
        let left = self.until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            Err(std::io::ErrorKind::TimedOut.into())
        } else {
            Ok(left)
        }
    }
}

impl Read for Held<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.s.set_read_timeout(Some(self.left()?)).ok();
        self.s.read(buf)
    }
}

impl Write for Held<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.s.set_write_timeout(Some(self.left()?)).ok();
        self.s.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.s.flush()
    }
}

/// `read_answer` from anything whose reads end at `until` (`Held`, or TLS over one). An end with no word of it (TLS's close_notify) is an end.
pub(crate) fn read_answer_from(s: &mut impl Read, until: Instant, most: usize) -> Result<(u16, String, bool), String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    // (where the head ends, the body's length, and whether the connection is kept)
    let mut framing: Option<(usize, Option<usize>, bool)> = None;
    let whole = loop {
        if let Some((h, Some(n), _)) = framing {
            // (h + n is at most twice `most`: the length was held to `most` as it was read)
            if h.checked_add(n).is_some_and(|end| buf.len() >= end) {
                buf.truncate(h + n);
                break true;
            }
        }
        if Instant::now() >= until {
            return Err("no whole answer in time".into());
        }
        match s.read(&mut chunk) {
            Ok(0) => break false,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break false,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => return Err("no whole answer in time".into()),
            Err(e) => return Err(e.to_string()),
        }
        if buf.len() > most {
            return Err(format!("an answer of more than {most} bytes"));
        }
        if framing.is_none() {
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..p]).to_ascii_lowercase();
                let header = |name: &str| head.split("\r\n").skip(1).find_map(|l| l.strip_prefix(name).map(|v| v.trim().to_string()));
                let chunked = header("transfer-encoding:").is_some_and(|v| v.contains("chunked"));
                // (a length is a number of digits within the answer's bound, refused otherwise before anything is added to it or cut by it; a chunked
                // body is read to its end within the same bound)
                let len = match header("content-length:").filter(|_| !chunked) {
                    None => None,
                    Some(v) => match v.parse::<u64>() {
                        Ok(n) if n <= most as u64 => Some(n as usize),
                        Ok(n) => return Err(format!("an answer that says it is {n} bytes, past the {most} read")),
                        Err(_) => return Err(format!("an answer whose Content-Length is not a length: {}", v.chars().take(40).collect::<String>())),
                    },
                };
                framing = Some((p + 4, len, header("connection:").is_some_and(|v| v == "keep-alive")));
            }
        }
    };
    let (h, len, keep) = framing.ok_or("no answer")?;
    let head = String::from_utf8_lossy(&buf[..h]);
    let code = head.split(' ').nth(1).and_then(|c| c.parse().ok()).ok_or("no status")?;
    Ok((code, String::from_utf8_lossy(&buf[h..]).into_owned(), whole && keep && len.is_some()))
}

/// What is written on `s` goes out as it is written. A socket else holds a small write back while an earlier one is not acknowledged, and the other side puts that
/// off (40 ms on Linux, 200 on Windows) once the connection has carried an answer: each request that follows a proof would wait that long. Said where a
/// connection is opened or taken, so that nothing that writes on it has to know.
pub(crate) fn at_once(s: &TcpStream) {
    s.set_nodelay(true).ok();
}

/// `head` and `body` on `s`: in one write where the body is short, so that they go out together. (A long one is not copied for it.)
fn write_both(s: &mut impl Write, head: &str, body: &[u8]) -> std::io::Result<()> {
    if body.len() > 64 << 10 {
        return s.write_all(head.as_bytes()).and_then(|()| s.write_all(body));
    }
    s.write_all(&[head.as_bytes(), body].concat())
}

/// Asks what answers on `addr` (an IP address and a port) for the proof of `secret` in `role` for a challenge made now: nothing but `GET /health?...` is sent,
/// on a connection asked to be kept for the request that follows it.
fn challenge(addr: (&str, u16), secret: &str, role: Role) -> Answer {
    let c = random_hex(16);
    let Ok(ip) = addr.0.parse::<std::net::IpAddr>() else { return Answer::Silent(format!("{}: not an address", addr.0)) };
    let (path, want) = (format!("/health?challenge={c}&port={}", addr.1), proof_of(role, secret, ip, addr.1, &c));
    let same = |p: &str, want: &str| p.len() == want.len() && p.bytes().zip(want.bytes()).fold(0u8, |d, (a, b)| d | (a ^ b)) == 0;
    let a = match addr.to_socket_addrs().map(|mut i| i.next()) {
        Ok(Some(a)) => a,
        Ok(None) => return Answer::Silent("no address".into()),
        Err(e) => return Answer::Silent(e.to_string()),
    };
    let mut s = match TcpStream::connect_timeout(&a, CHALLENGE_TIME) {
        Ok(s) => s,
        Err(e) => return Answer::Silent(e.to_string()),
    };
    at_once(&s);
    s.set_write_timeout(Some(CHALLENGE_TIME)).ok();
    if let Err(e) = s.write_all(format!("GET {path} HTTP/1.1\r\nHost: {a}\r\nConnection: keep-alive\r\n\r\n").as_bytes()) {
        return Answer::Silent(e.to_string());
    }
    match read_answer(&mut s, Instant::now() + CHALLENGE_TIME, CHALLENGE_MOST) {
        Ok((200, body, kept)) => match serde_json::from_str::<serde_json::Value>(&body) {
            Ok(v) if v["proof"].as_str().is_some_and(|p| same(p, &want)) => Answer::Proved(kept.then_some(s)),
            Ok(v) if matches!(role, Role::Service) && v["proof"].as_str().is_some_and(|p| same(p, &old_service_proof(secret, addr.1, &c))) => Answer::Older,
            _ => Answer::Unproved,
        },
        Ok(_) => Answer::Unproved,
        Err(e) => Answer::Silent(e),
    }
}

/// Why a request to a program on this computer was not answered (`send_proved`).
#[derive(Debug)]
pub(crate) enum NotSent {
    /// Something answers on the port without the proof: nothing but the challenge was sent to it.
    Unproved,
    /// Nothing answered the challenge: why.
    Silent(String),
    /// It proved the secret and closed the connection after (a glyd older than this one): nothing was sent to it, as nothing proves a new connection.
    Closed,
    /// A service older than this glyd, whose proof does not cover the address reached: nothing was sent to it.
    Older,
    /// It proved the secret, and the request then failed: why.
    Failed(String),
}

impl NotSent {
    /// In words, for the program on `port` (`what` it was asked to be).
    pub(crate) fn words(&self, what: &str, port: u16) -> String {
        match self {
            NotSent::Unproved => format!("something answers on port {port}, but it does not prove this account's secret as {what}: nothing was sent to it"),
            NotSent::Silent(e) => format!("nothing answers on port {port} as {what} ({e})"),
            NotSent::Older => format!(
                "{what} on port {port} is a glyd service older than this glyd (its proof does not cover the address reached): nothing was sent to it; restart the service with this glyd (glyd service stop, then glyd service install or glyd service)"
            ),
            NotSent::Closed => format!("{what} on port {port} proved this account's secret and closed the connection, as a glyd older than this one does: nothing was sent to it (restart it with this glyd)"),
            NotSent::Failed(e) => format!("the request to {what} on port {port} failed: {e}"),
        }
    }
}

/// What `glyd ps`, `glyd stop` and `glyd service pin` say of a service on `port` that proved the secret the way a glyd older than this one does (#1329): it is
/// running, it is older, and it must be restarted with this glyd (nothing was sent to it).
pub(crate) fn older_words(port: u16) -> String {
    format!(
        "the service on port {port} is running, but it is a glyd service older than this glyd, which this glyd sends nothing to: restart it with this glyd (glyd service stop, then glyd service install, or glyd service)"
    )
}

/// What `glyd ps`, `glyd stop` and `glyd service pin|unpin` (`cmd`) say where their request to the service on `port` was not sent, or failed (`e`): an older
/// service is running and must be restarted (`older_words`), not "not running".
fn unsent_words(cmd: &str, port: u16, e: &NotSent) -> String {
    match e {
        NotSent::Older | NotSent::Closed => format!("{cmd}: {}", older_words(port)),
        NotSent::Failed(e) => format!("{cmd}: {e}"),
        NotSent::Unproved => format!(
            "{cmd}: something answers on port {port}, but it is not the glyd service of this account (it does not prove the secret in {}): {}",
            secret_path().display(),
            port_owner(port).unwrap_or_else(|| "another program".into())
        ),
        NotSent::Silent(_) => {
            let how = if installed() { "glyd service start starts it" } else { "glyd service install starts it at login (glyd service runs it here)" };
            format!("{cmd}: the service is not running on port {port}. {how}.")
        }
    }
}

/// The connection to `addr` on which what listens proved `secret` in `role` for a challenge made now, kept for the request that follows on it (#1295):
/// the one way a key, a MAC, a prompt or a caller line goes to a program on this computer. A program that closes the connection after its proof (a glyd
/// older than this one) is sent nothing: a new connection is proved by nothing.
pub(crate) fn proved_conn(addr: (&str, u16), secret: &str, role: Role) -> Result<TcpStream, NotSent> {
    match challenge(addr, secret, role) {
        Answer::Proved(Some(s)) => {
            // (the challenge's deadlines let go: the request's own are set by whoever sends it)
            s.set_read_timeout(None).ok();
            s.set_write_timeout(None).ok();
            Ok(s)
        }
        Answer::Proved(None) => Err(NotSent::Closed),
        Answer::Older => Err(NotSent::Older),
        Answer::Unproved => Err(NotSent::Unproved),
        Answer::Silent(e) => Err(NotSent::Silent(e)),
    }
}

/// The connection to the `glyd serve` of a model on `port` that the service started, proved for this account's secret on it (`proved_conn`).
fn proved_child(port: u16) -> Result<TcpStream, NotSent> {
    let secret = account_secret().ok_or_else(|| NotSent::Silent("the account's secret is not there".into()))?;
    proved_conn(("127.0.0.1", port), &secret, Role::Serve)
}

/// A Glyd of this account on this computer that many requests are made of (`glyd bench --own-glyd`): each connection to it is one it has proved the secret on
/// (`proved_conn`). The first that is not proved is the last one made.
pub struct OwnGlyd {
    addr: SocketAddr,
    secret: String,
    role: Role,
    refused: std::sync::OnceLock<String>,
}

impl std::fmt::Debug for OwnGlyd {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "a Glyd of this account on {}", self.addr)
    }
}

impl OwnGlyd {
    /// The `glyd serve` or the service of this account that listens on `addr`. Err: why it is none, in words.
    pub(crate) fn at(addr: SocketAddr) -> Result<OwnGlyd, String> {
        let words = |e: NotSent| e.words("a Glyd of this account", addr.port());
        let secret = account_secret().ok_or_else(|| words(NotSent::Silent("the account's secret is not there".into())))?;
        let ip = addr.ip().to_canonical();
        let own = |role| OwnGlyd { addr, secret: secret.clone(), role, refused: std::sync::OnceLock::new() };
        let proves = |role| proved_conn((&ip.to_string(), addr.port()), &secret, role);
        match proves(Role::Serve) {
            Ok(_) => Ok(own(Role::Serve)),
            // (as `get_proved`: the service listens on 127.0.0.1 alone)
            Err(NotSent::Unproved) if ip == std::net::IpAddr::from([127, 0, 0, 1]) => proves(Role::Service).map(|_| own(Role::Service)).map_err(words),
            Err(e) => Err(words(e)),
        }
    }

    /// A connection it has just proved itself on, for the request that follows. Err: why not, in words; from then on no connection is made.
    pub(crate) fn connect(&self) -> Result<TcpStream, String> {
        if let Some(why) = self.refused() {
            return Err(why.into());
        }
        let ip = self.addr.ip().to_canonical().to_string();
        proved_conn((&ip, self.addr.port()), &self.secret, self.role).map_err(|e| {
            let why = e.words("a Glyd of this account", self.addr.port());
            self.refused.get_or_init(|| why).clone()
        })
    }

    /// Why no connection is made to it any more, where that is so.
    pub(crate) fn refused(&self) -> Option<&str> {
        self.refused.get().map(String::as_str)
    }
}

/// `send_as` to the program on `addr` once it proved `secret` in `role`, on the connection it proved it on (`proved_conn`, #1295): the key, the MAC and
/// the body go to nothing that has not proved the secret on that connection, and nothing can take the port between the check and the request.
#[allow(clippy::too_many_arguments)]
pub(crate) fn send_proved(
    addr: (&str, u16),
    secret: &str,
    role: Role,
    method: &str,
    path: &str,
    body: Option<&str>,
    key: Option<&str>,
    auth: Option<&str>,
    timeout: Duration,
) -> Result<(u16, String), NotSent> {
    let mut s = proved_conn(addr, secret, role)?;
    let a = s.peer_addr().map_err(|e| NotSent::Failed(e.to_string()))?;
    send_on(&mut s, a, method, path, body, key, auth, Instant::now() + timeout).map_err(NotSent::Failed)
}

/// A connection to the service of this account on `port` that has proved its secret on it, kept for the request that follows (`run`'s stream). Err:
/// why not (`proved_conn`).
fn proved_service(port: u16, secret: &str) -> Result<TcpStream, NotSent> {
    proved_conn(("127.0.0.1", port), secret, Role::Service)
}

/// The connection by which one more window of `glyd code` holds that command's service on `port` open (`code::Windows`): the service runs on for as long as it is
/// there. Err: it is not such a service, or it is ending.
pub(crate) fn held_for_a_window(port: u16, secret: &str, key: Option<&str>) -> Result<TcpStream, NotSent> {
    let mut s = proved_service(port, secret)?;
    let a = s.peer_addr().map_err(|e| NotSent::Failed(e.to_string()))?;
    let auth = control_auth(secret, port, "POST", WINDOW, "{}", now_secs());
    match send_on(&mut s, a, "POST", WINDOW, Some("{}"), key, Some(&auth), Instant::now() + Duration::from_secs(10)) {
        Ok((200, _)) => Ok(s),
        Ok((_, why)) | Err(why) => Err(NotSent::Failed(why)),
    }
}

/// `GET path` with the API key `key` to the Glyd of this account on `addr` (this computer's own address: a `glyd serve` or the service), on the
/// connection it proved the secret on (`glyd connect`, #1295). Err: why nothing was sent, or the request failed.
pub(crate) fn get_proved(addr: SocketAddr, path: &str, key: &str, timeout: Duration) -> Result<(u16, String), NotSent> {
    ask_proved(addr, "GET", path, None, key, timeout)
}

/// `get_proved` for any request (`glyd connect --check` posts one).
pub(crate) fn ask_proved(addr: SocketAddr, method: &str, path: &str, body: Option<&str>, key: &str, timeout: Duration) -> Result<(u16, String), NotSent> {
    let secret = account_secret().ok_or_else(|| NotSent::Silent("the account's secret is not there".into()))?;
    let ip = addr.ip().to_canonical().to_string();
    // (the service is asked for its proof only where it listens, this computer's 127.0.0.1)
    match send_proved((&ip, addr.port()), &secret, Role::Serve, method, path, body, Some(key), None, timeout) {
        Err(NotSent::Unproved) if addr.ip().to_canonical() == std::net::IpAddr::from([127, 0, 0, 1]) => {
            send_proved((&ip, addr.port()), &secret, Role::Service, method, path, body, Some(key), None, timeout)
        }
        r => r,
    }
}

/// Whether what answers on `addr` is the service of the account that has `secret`: it is asked for the service's proof of a challenge made now.
fn verified_with(addr: (&str, u16), secret: &str) -> bool {
    matches!(challenge(addr, secret, Role::Service), Answer::Proved(_))
}

/// Whether the service of this account answers on `port`.
pub fn verified(port: u16) -> bool {
    read_secret().is_some_and(|s| verified_with(("127.0.0.1", port), &s))
}

// ---- the models the service can serve -----------------------------------------------------------------------------------------------------------------------

/// What a request's `model` came to: the repo and level as `glyd serve` takes them, and the name the service shows for it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Spec {
    /// `Qwen/Qwen3.5-9B` or `Qwen/Qwen3.5-9B:linnet`: the model word of `glyd serve`, and the key of the loaded model (a variant with a server of its own:
    /// its base's, `@` and its name).
    pub arg: String,
    /// The name `glyd ps` shows.
    pub name: String,
    /// What is this model's own (the config file's section for it, under the service's flags): how its server is started and how the service holds it.
    pub own: Own,
    /// The variant the request names (#565), whose defaults go into the request: its server is its base's, or one of its own where it sets a context, users or
    /// a template.
    pub variant: Option<crate::variant::Variant>,
    /// The model word of the server where it is not `arg` (a variant's own server: its base's).
    pub serve: Option<String>,
    /// The name that `own` was looked up by: the request's, with the level that its section gives. (`arg` finds no section where it is a pack's own repo.)
    pub asked: String,
}

/// What a model has of its own by the settings as they are now, by its name (`Models::own`).
type OwnNow = Arc<dyn Fn(&str) -> Own + Send + Sync>;

impl Spec {
    fn asked_name(&self) -> &str {
        if self.asked.is_empty() {
            &self.arg
        } else {
            &self.asked
        }
    }
}

/// What one model has of its own in the service: the flags its `glyd serve` is started with beside the model and the port, how long it stays loaded when idle where
/// its section says (None: the service's `--keep-alive`), and whether it is kept until it is named to `glyd stop` (`pin`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Own {
    pub flags: Vec<(String, Option<String>)>,
    /// Those of the flags that the settings file gives: somebody saved them once, and did not ask for them with this start.
    pub saved: Vec<Saved>,
    /// What the file gives besides, and is left out because a model's server would not start with it (`Models::leave_out`).
    pub left: Vec<LeftOut>,
    pub keep_alive: Option<Option<Duration>>,
    pub pin: bool,
    /// The servers of the model the service runs (`replicas` in its section; #257): 0 or 1, one. Each is a server of its own on its own GPUs
    /// (`replica_of`), and a request goes to the one with the fewest requests in flight (`Pool::replica_for`).
    pub replicas: usize,
}

/// A setting as the settings file has it: the flag, the section (`[global]`, `[model."NAME"]`) and the value.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Saved {
    pub flag: String,
    pub at: String,
    pub value: crate::config::Val,
}

/// A saved setting that a model is started without, and why: a model's server refused to start with it. Glyd Code opens all the same (`code::ForAgent`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LeftOut {
    pub saved: Saved,
    pub why: String,
}

impl LeftOut {
    /// It for the person, by its name on the settings screen.
    pub(crate) fn words(&self) -> String {
        let key = self.saved.flag.replace('-', "_");
        let why = self.why.lines().next().unwrap_or_default().trim_start_matches("glyd: ").trim_end_matches('.');
        format!("{} ({key} in your settings) isn't in use: {why}", settings::title_of(&key).unwrap_or("A setting"))
    }
}

/// Of the saved settings in `own`, the one that the refusal `why` of a model's server names first. None: it names none of them, or the memory is short, which a shorter chat helps
/// (`STEP_DOWNS`).
pub(crate) fn refused_by<'o>(why: &str, own: &'o Own) -> Option<&'o Saved> {
    if for_memory(why) {
        return None;
    }
    let named = |flag: &str| {
        let f = crate::cmdtable::flag(flag);
        let names = std::iter::once(flag).chain(f.into_iter().flat_map(|f| f.also.iter().copied()));
        names
            .filter_map(|n| {
                let word = format!("--{n}");
                why.match_indices(&word).map(|(at, _)| at).find(|at| !why[at + word.len()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '-'))
            })
            .min()
    };
    own.saved.iter().filter(|s| own.flags.iter().any(|(f, _)| *f == s.flag)).filter_map(|s| Some((named(&s.flag)?, s))).min_by_key(|x| x.0).map(|x| x.1)
}

/// The files of 1 MiB or more in `dir`, links followed, each once, with its bytes: a model's weight files.
pub fn weights_in(dir: &Path) -> Vec<(PathBuf, u64)> {
    let real = |e: std::fs::DirEntry| {
        let real = std::fs::canonicalize(e.path()).ok()?;
        let m = std::fs::metadata(&real).ok().filter(|m| m.is_file() && m.len() >= 1 << 20)?;
        Some((real, m.len()))
    };
    let mut out: Vec<(PathBuf, u64)> = std::fs::read_dir(dir).map(|rd| rd.flatten().filter_map(real).collect()).unwrap_or_default();
    out.sort();
    out.dedup();
    out
}

/// The weight files of `spec`'s model on this computer (`model_dir`); files of a megabyte or more, each once, with their sizes.
pub fn weight_files(cache: &Path, packed: &Path, spec: &Spec) -> Vec<(PathBuf, u64)> {
    model_dir(cache, packed, spec).map(|dir| weights_in(&dir)).unwrap_or_default()
}

/// The folder of `spec`'s model on this computer: that of its packed copy at its level where it has one (what its server loads), else that of its release in the Hub's cache `cache` (the
/// newest snapshot's).
fn model_dir(cache: &Path, packed: &Path, spec: &Spec) -> Option<PathBuf> {
    let key = model_key(spec.serve.as_deref().unwrap_or(&spec.arg));
    let (repo, level) = crate::levels::split_tag(key.split('@').next().unwrap_or(key));
    let layout = level.as_deref().and_then(crate::levels::by_name).and_then(|l| l.layout);
    let copy = models::packed_of(packed, repo).into_iter().map(|(dir, _)| dir).find(|dir| {
        let name = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        layout.is_some_and(|l| crate::levels::layout_of(store::layout_word(name.rsplit('-').next().unwrap_or(""))) == Some(l))
    });
    if copy.is_some() {
        return copy;
    }
    let snapshots = cache.join(format!("models--{}", repo.replace('/', "--"))).join("snapshots");
    let all = std::fs::read_dir(&snapshots).ok()?.flatten().filter(|e| e.path().is_dir());
    all.max_by_key(|e| e.metadata().and_then(|m| m.modified()).ok()).map(|e| e.path())
}

/// A model that sleeps (`Pool::with_sleep`): unloaded from the GPU, its weight files held in the computer's memory until it is asked for again.
struct Sleeper {
    key: String,
    name: String,
    files: Vec<crate::os::HeldFile>,
    bytes: u64,
    since: Instant,
}

/// The most servers of one model (`replicas`).
pub const MAX_REPLICAS: usize = 16;

/// What follows a model's key in the key of one of its replicas, before the replica's number (`replica_of`): no model's name and no variant's holds it.
const REPLICA_MARK: &str = "@#";

/// The key of the model a loaded server is of: a replica's is its model's, another's its own.
fn model_key(key: &str) -> &str {
    key.split_once(REPLICA_MARK).map_or(key, |(model, _)| model)
}

/// Replica `i` (from 0) of the `n` of `spec`: the same model served by a server of its own, held by the service as a loaded model of its own (its key
/// the model's, `@#` and its number), on its own GPUs. Which GPUs: where the model's `devices` lists `n` GPUs or a multiple of it, its share of them in
/// order (`0,1,2,3` and two replicas: `0,1` and `2,3`); where it lists none, GPU `i` as the driver numbers them; else the list as it is, for every replica.
pub fn replica_of(spec: &Spec, i: usize, n: usize) -> Spec {
    let mut r = spec.clone();
    r.serve = Some(spec.serve.clone().unwrap_or_else(|| spec.arg.clone()));
    r.arg = format!("{}{REPLICA_MARK}{}", spec.arg, i + 1);
    r.name = format!("{} (replica {} of {n})", spec.name, i + 1);
    r.own.replicas = 1;
    let listed: Vec<String> = spec
        .own
        .flags
        .iter()
        .rev()
        .find(|(f, _)| f == "devices")
        .and_then(|(_, v)| v.as_deref())
        .map(|v| v.split(',').map(|d| d.trim().to_string()).filter(|d| !d.is_empty()).collect())
        .unwrap_or_default();
    let mine = if listed.is_empty() {
        Some(i.to_string())
    } else if listed.len() % n == 0 {
        let each = listed.len() / n;
        Some(listed[i * each..(i + 1) * each].join(","))
    } else {
        None
    };
    if let Some(devices) = mine {
        r.own.flags.retain(|(f, _)| f != "devices");
        r.own.flags.push(("devices".to_string(), Some(devices)));
    }
    r
}

/// What the service was started with for its models: the config file (its sections for the models) and the flags a command line or the environment set for every
/// model, which go over the file's.
#[derive(Default, Clone)]
pub struct Models {
    pub file: crate::config::File,
    /// Where that file is, or would be made. None: the service was started with none.
    pub place: Option<PathBuf>,
    /// What a flag or the environment set at the start, by the flag's name: nothing the file says goes over it.
    pub started: Vec<(String, crate::config::Val, crate::config::Source)>,
    /// The service is one that `glyd code` started, whose models are loaded for an agent.
    pub agent: bool,
    /// How many models are held where nothing says it.
    pub usual_max: usize,
    /// The flags of every model's server that a flag or an environment variable of the service set.
    pub fixed: Vec<(String, Option<String>)>,
    /// What the file gives and no model is started with, for as long as it stands there as it is (`leave_out`).
    pub left: Vec<LeftOut>,
    /// Whether a flag or the environment set the service's keep-alive (it then holds for every model, over a section's).
    pub keep_alive_fixed: bool,
    /// Where the variants are (`variant::dir`; none: a test's service with no variants).
    pub variants: Option<PathBuf>,
}

impl Models {
    /// From the service's settings as they were merged at its start (`config::resolve`); with none (a test's service), from the flags of `a` alone.
    pub fn of(merged: Option<&crate::config::Resolved>, a: &Args) -> Models {
        let variants = Some(crate::variant::dir());
        match merged {
            None => Models { fixed: worker_flags(a), keep_alive_fixed: a.has("keep-alive"), variants, ..Models::default() },
            Some(r) => Models {
                file: r.file.clone(),
                place: r.file.path.clone().or_else(|| crate::config::path_of(a.flag("config"))),
                started: r
                    .settings
                    .iter()
                    .filter(|s| matches!(s.source, crate::config::Source::Flag | crate::config::Source::Env(_)))
                    .map(|s| (s.flag.name.to_string(), s.value.clone(), s.source.clone()))
                    .collect(),
                fixed: worker_table()
                    .filter_map(|f| {
                        r.fixed(f.name).filter(|s| s.value.is_some()).map(|s| (f.name.to_string(), if f.value.is_empty() { None } else { s.value.clone() }))
                    })
                    .collect(),
                keep_alive_fixed: r.fixed("keep-alive").is_some(),
                variants,
                ..Models::default()
            },
        }
    }

    /// These with another state of the config file.
    fn with_file(&self, file: crate::config::File) -> Models {
        let mut new = Models { file, ..self.clone() };
        crate::own_folder::of_the_file(&mut new.file);
        new
    }

    /// The service that `glyd code` starts is there for one model at first: it loads none of those that a service of every day begins with.
    fn for_an_agent(&mut self) {
        self.agent = true;
        self.file.models.iter_mut().for_each(|m| m.load_on_startup = None);
    }

    /// What the service's own flag `name` holds: what it was started with, else `[global]`'s.
    fn of_the_service(&self, name: &str) -> Option<&str> {
        let started = self.started.iter().find(|(n, ..)| n == name).map(|(_, v, _)| v);
        started.or_else(|| self.file.global.iter().rev().find(|(n, _)| *n == name).map(|(_, v)| v))?.as_deref()
    }

    /// How long an idle model stays where it has no time of its own. (In `glyd code`'s service, until its room is needed.)
    fn keep_alive(&self) -> Option<Duration> {
        let usual = if self.agent { None } else { Some(DEFAULT_KEEP_ALIVE) };
        self.of_the_service("keep-alive").and_then(|v| parse_duration(v).ok()).unwrap_or(usual)
    }

    /// How many models are held at once.
    fn max_loaded(&self) -> usize {
        self.of_the_service("max-loaded").and_then(|v| v.parse().ok()).unwrap_or(self.usual_max)
    }

    /// The variant `name` names, where there is one.
    pub fn variant(&self, name: &str, manifest: &Manifest) -> Option<crate::variant::Variant> {
        crate::variant::load_in(self.variants.as_deref()?, name, manifest)
    }

    /// Whose settings in the file are those of the model `name`: its own, and for one of the person's own over another (`variant`) that other's, whose server it runs on.
    pub fn whose(&self, name: &str, manifest: &Manifest) -> String {
        self.variant(name, manifest).map_or(name.to_string(), |v| v.from)
    }

    /// The model a request names, as the service can serve it (`spec_of`), at the level its section of the config file gives it where the name gives none, and
    /// with what is its own. A variant is its base's (the same server, which a request for the base loads), with the variant carried for its defaults; one
    /// that sets a context, users or a template has a server of its own, its base started with them.
    pub fn spec(&self, name: &str, manifest: &Manifest, local: &[models::Local], ident: crate::config::Ident) -> Result<Spec, (u16, String)> {
        if let Some(v) = self.variant(name, manifest) {
            let mut base = Models { variants: None, ..self.clone() }.spec(&v.from, manifest, local, ident)?;
            if v.own_server() {
                let mut set = |flag: &str, value: String| {
                    base.own.flags.retain(|(f, _)| f != flag);
                    base.own.flags.push((flag.to_string(), Some(value)));
                };
                if let Some(n) = v.context {
                    set("context", n.to_string());
                }
                if let Some(n) = v.users {
                    set("users", n.to_string());
                }
                if let (Some(_), Some(dir)) = (&v.template, &self.variants) {
                    set("chat-template", crate::variant::template_file(dir, &v.name).to_string_lossy().into_owned());
                }
                // (its adapter under its own name: the request, which names the variant, runs with it on that server; src/lora.rs)
                if let Some(l) = v.lora_flag() {
                    set("lora", l);
                }
                base.serve = Some(base.arg.clone());
                base.arg = format!("{}@{}", base.arg, v.name);
                base.name = v.name.clone();
            }
            base.variant = Some(v);
            return Ok(base);
        }
        let name = if name.is_empty() { String::new() } else { self.file.with_level(name, ident) };
        let mut spec = spec_of(&name, manifest, local)?;
        spec.own = self.own(&name, ident);
        spec.asked = name;
        Ok(spec)
    }

    /// What every model's section of the file would be refused for when its server starts, found at the service's start: a chat template file that does not parse
    /// or render (with its line), a default for the template or the sampling that is not one, a keep-alive that is no time. Err: the section, and why.
    pub fn check(&self, ident: crate::config::Ident) -> Result<(), String> {
        if self.agent {
            let a = Args { pos: vec!["serve".to_string()], flags: self.own("", ident).flags };
            crate::cli::template_check(&a).map_err(|r| r.what)?;
        }
        for section in &self.file.models {
            let label = format!("[model.{}]", serde_json::Value::from(section.name.as_str()));
            let own = self.own(&section.name, ident);
            let as_serve = Args { pos: vec!["serve".to_string(), section.name.clone()], flags: own.flags };
            crate::cli::template_check(&as_serve).map_err(|r| format!("the config file's {label}: {}", r.what))?;
            if let Some((_, Some(k))) = section.set.iter().rev().find(|(n, _)| *n == "keep-alive") {
                parse_duration(k).map_err(|e| format!("the config file's {label}: keep_alive {e}"))?;
            }
        }
        Ok(())
    }

    /// Glyd Code's own service starts whatever was saved: a setting that no server of a model would start with (a template whose file is gone) is left out, each found by itself. What a
    /// flag or a variable of this start gives is not: that one is refused, as `check` does.
    pub fn leave_out(&mut self, ident: crate::config::Ident) {
        let why = |m: &Models, name: &str| {
            let a = Args { pos: vec!["serve".to_string(), name.to_string()], flags: m.own(name, ident).flags };
            crate::cli::template_check(&a).err().map(|r| r.what)
        };
        for name in std::iter::once(String::new()).chain(self.file.models.iter().map(|s| s.name.clone()).collect::<Vec<_>>()) {
            while let Some(now) = why(self, &name) {
                let without = self.own(&name, ident).saved.into_iter().find_map(|saved| {
                    let mut m = self.clone();
                    m.left.push(LeftOut { saved, why: now.clone() });
                    (why(&m, &name).as_ref() != Some(&now)).then_some(m.left)
                });
                let Some(left) = without else { break };
                self.left = left;
            }
        }
    }

    /// What `model` (as a request names it) has of its own: each of its server's flags from the service's command line or environment, else from its section of
    /// the file, else from `[global]`; its keep-alive from its section, unless the service's was set by a flag or the environment; `pin` from its section.
    pub fn own(&self, model: &str, ident: crate::config::Ident) -> Own {
        let mut own = Own { pin: self.file.pinned(model, ident), ..Own::default() };
        // (one server is no replica: 0, as a model with no section has)
        own.replicas = Some(self.file.replicas(model, ident)).filter(|&n| n > 1).unwrap_or(0);
        for f in worker_table() {
            if let Some((_, v)) = self.fixed.iter().find(|(n, _)| n == f.name) {
                own.flags.push((f.name.to_string(), v.clone()));
            } else if let Some((Some(v), at)) = self.file.value(f, Some(model), ident) {
                let saved = Saved { flag: f.name.to_string(), at, value: Some(v.clone()) };
                if let Some(left) = self.left.iter().find(|l| l.saved == saved) {
                    own.left.push(left.clone());
                    continue;
                }
                own.saved.push(saved);
                own.flags.push((f.name.to_string(), if f.value.is_empty() { None } else { Some(v) }));
            }
        }
        if !self.keep_alive_fixed {
            let keep = crate::cmdtable::flag("keep-alive").and_then(|f| self.file.value(f, Some(model), ident));
            // (a section's alone: `[global]`'s is the service's own, read at its start)
            if let Some((Some(v), _)) = keep.filter(|(_, section)| section != "[global]") {
                // (a time that is none was refused at the service's start: `check`)
                own.keep_alive = parse_duration(&v).ok();
            }
        }
        own
    }
}

/// The model a request names, as the service can serve it: a short name or a Hub id that is downloaded. Err: (status, message) for the client.
pub fn spec_of(name: &str, manifest: &Manifest, local: &[models::Local]) -> Result<Spec, (u16, String)> {
    let not_found = |m: String| (404u16, m);
    if name.is_empty() {
        return Err(not_found("the request names no model (\"model\": a name from /v1/models)".into()));
    }
    let (repo, level, shown) = match models::resolve(name, manifest) {
        Ok(Some(r)) => (r.repo.clone(), r.level.clone(), r.name),
        Ok(None) => {
            let (repo, tag) = crate::levels::split_tag(name);
            if !store::looks_like_repo(repo) {
                return Err(not_found(format!(
                    "{name}: the service serves models by name (qwen3.5:9b) or Hub id (ORG/NAME), not by path: glyd serve DIR does that"
                )));
            }
            (repo.to_string(), tag, name.to_string())
        }
        Err(e) => return Err(not_found(e)),
    };
    if let Some(l) = &level {
        if crate::levels::by_name(l).is_none() {
            return Err(not_found(format!("{name}: :{l} is not a level. The levels: {}", crate::levels::names_now().join(", "))));
        }
    }
    // downloaded: the repo itself (a level of it is packed here), or, where that is not here, its pre-packed repo at the level, which is then the model served (by its own name: it is what is here)
    let packed = level.as_deref().and_then(crate::levels::by_name).filter(|l| l.layout.is_some()).map(|l| crate::levels::packed_repo(&repo, l.name));
    let here = |r: &str| local.iter().any(|m| m.repo == r && m.part.is_none());
    let part = |r: &str| local.iter().filter(|m| m.repo == r).find_map(|m| m.part.as_ref());
    let arg = if here(&repo) {
        match &level {
            Some(l) => format!("{repo}:{l}"),
            None => repo,
        }
    } else if let Some(p) = packed.clone().filter(|p| here(p)) {
        p
    } else if let Some(p) = part(&repo).or_else(|| packed.and_then(|p| part(&p))) {
        // (a name that says which of a repo's files or which level is the command's as it is)
        let said = level.is_some() || crate::gguf::split_quant(name).1.is_some();
        let rest = if said { Some(name.to_string()) } else { p.rest.clone() };
        let way = rest.map_or(crate::hub::AGAIN.to_string(), |n| format!("glyd pull {n}"));
        return Err(not_found(format!("{name} isn't fully downloaded. To download the rest: {way}")));
    } else {
        return Err(not_found(format!("{name} is not downloaded: glyd pull {name}")));
    };
    Ok(Spec { arg, name: shown, ..Spec::default() })
}

// ---- the workers -----------------------------------------------------------------------------------------------------------------------------------------------

/// A loaded model: a program that serves it on a loopback port.
pub trait Handle: Send {
    fn port(&self) -> u16;
    /// Whether the program is still there.
    fn alive(&mut self) -> bool;
    /// Ends the program (its memory is the GPU's again when it has).
    fn stop(&mut self);
    /// The saved settings that it was started without, because it would not start with them.
    fn left_out(&self) -> Vec<LeftOut> {
        Vec::new()
    }
}

/// How a model is loaded: the real one starts `glyd serve`; a test's starts a stand-in. (Not a `runtime::Backend`, which is a vendor's layer kinds: docs/design/runtime.md, decision 1.)
pub trait Launcher: Send + Sync {
    fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String>;
    /// What `spec`'s server would take of the GPU, before it is loaded, were `room` bytes of the GPU's memory free: the plan its `glyd serve` would make,
    /// made by `glyd fit` in a short-lived program that allocates nothing (llama.cpp's router measures a model the same way before its first load). None:
    /// no plan (a family the planner only estimates, a computer with no GPU, a stand-in that has none).
    fn plan(&self, _spec: &Spec, _room: u64) -> Option<Need> {
        None
    }
    /// What `glyd fit --json` says of `spec` as `start` would load it, with `room` bytes of the GPU's memory free (none: what is). None: no plan.
    fn says(&self, _spec: &Spec, _room: Option<u64>) -> Option<serde_json::Value> {
        None
    }
    /// `says` of `spec` as it would be loaded for an agent (`for_agents`).
    fn says_for_an_agent(&self, spec: &Spec, room: Option<u64>) -> Option<serde_json::Value> {
        self.says(spec, room)
    }
    /// An agent's models are loaded with a chat of `tokens` from now on, where that costs nothing else: a project whose instructions are long needs it (`code::instructions`).
    fn needs(&self, _tokens: usize) {}
    /// What was said of that, the longest of it. 0: nothing.
    fn least(&self) -> usize {
        0
    }
    /// The weight files `spec`'s server reads when it loads, with their sizes: what the service holds in the computer's memory while the model sleeps
    /// (`Pool::with_sleep`). None of them where they are not known.
    fn files(&self, _spec: &Spec) -> Vec<(PathBuf, u64)> {
        Vec::new()
    }
    /// What the model's server on `port` says of its load now (`Seen`), for the choice among a model's replicas. None: it says nothing (it does not
    /// answer in time, or it is a stand-in that has none); the choice then goes by the requests the service has in flight to it.
    fn seen(&self, _port: u16) -> Option<Seen> {
        None
    }
}

/// What a replica's server says of its load (`GET /v1/glyd/status`): the sequences it runs and those that wait in it, and the share of its KV cache in use.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Seen {
    pub running: u64,
    pub waiting: u64,
    pub kv_usage: f64,
}

/// How long what a replica said of its load is taken as its load (vLLM's engines say theirs every 100 ms).
pub const SEEN_FOR: Duration = Duration::from_millis(250);

/// A replica's load as the choice among replicas weighs it: vLLM's replica front end's score. The requests the service has in flight to it, or the
/// sequences it says it runs and holds waiting where that is more; and its waiting ones again, six times over for each whole of its KV cache in use
/// past half (a queue on a replica whose cache is nearly full counts up to four times). The lowest is chosen.
pub fn replica_score(in_flight: usize, seen: Option<Seen>) -> f64 {
    let s = seen.unwrap_or_default();
    (in_flight as u64).max(s.waiting + s.running) as f64 + s.waiting as f64 * 6.0 * (s.kv_usage - 0.5).max(0.0)
}

/// `Seen` of a status answer's JSON (`monitor::json`).
pub fn seen_of(status: &serde_json::Value) -> Option<Seen> {
    let kv = &status["capacity"]["kv_cache"];
    let kv_usage = match (kv["bytes"].as_f64(), kv["planned_bytes"].as_f64()) {
        (Some(now), Some(planned)) if planned > 0.0 => (now / planned).clamp(0.0, 1.0),
        _ => 0.0,
    };
    Some(Seen { running: status["running"].as_u64()?, waiting: status["waiting"].as_u64()?, kv_usage })
}

/// What a model's server plans to take of the GPU before it is loaded (`Launcher::plan`): the bytes (the plan's GPU memory less the share the planner keeps
/// free, which the service's margin stands for) and the context the plan gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Need {
    pub bytes: u64,
    pub context: usize,
    /// What the plan keeps in the computer's memory (the weights it does not put on a GPU, experts or dense layers, and a stage's host share): models
    /// that sleep give their memory back where a load needs it (`sleepers_to_go`).
    pub host: u64,
}

/// What a load is to find free of the computer's memory beside what its plan keeps there, before models that sleep are let go for it.
pub const HOST_ROOM_MARGIN: u64 = 2 << 30;

/// The models that sleep to let go for a load that plans `need` bytes of the computer's memory, of which `free` are free now: the longest asleep
/// first (`sleeping`: each one's key and bytes, in that order), until the need and `HOST_ROOM_MARGIN` are free, never the model that is loading
/// (`key`: its own files are what its server is about to read). Their places in `sleeping`. None go where the plan keeps nothing there or it fits.
pub fn sleepers_to_go(sleeping: &[(&str, u64)], key: &str, need: u64, free: u64) -> Vec<usize> {
    let mut out = Vec::new();
    let mut free = free;
    for (i, (k, bytes)) in sleeping.iter().enumerate() {
        if need == 0 || free >= need.saturating_add(HOST_ROOM_MARGIN) {
            break;
        }
        if *k != key {
            out.push(i);
            free = free.saturating_add(*bytes);
        }
    }
    out
}

/// The variable a `glyd fit` the service starts (`Launcher::plan`) reads: the bytes of GPU memory to plan for on the GPU with the most free (more than is free
/// now where the service will unload idle models first). Read by `plan::Machine::probe`; nothing else sets it.
pub const PLAN_ROOM: &str = "GLYD_PLAN_ROOM";

/// The flags of a model's own (`Own::flags`) that `glyd fit` takes too: what its plan depends on.
const PLAN_FLAGS: &[&str] = &["context", "users", "device", "devices", "load-mode", "host-margin", "host-memory", "kv", "kv-host-memory", "no-draft"];

/// The need `glyd fit --json` says (`Launcher::plan`): the plan's GPU memory less its reserve, and its context; None where the plan has no figure of the GPU's memory
/// (the planner's estimate of a family no loader sizes, or nothing fits).
pub fn need_of_fit(json: &str) -> Option<Need> {
    let v: serde_json::Value = serde_json::from_str(json).ok()?;
    let total = v["gpu_total_bytes"].as_u64()?;
    let context = v["context"].as_u64()? as usize;
    // (in the computer's memory: the weights that are not on a GPU, and what the stages keep there)
    let off_gpu = v["weights_bytes"].as_u64().unwrap_or(0).saturating_sub(v["weights_on_gpu_bytes"].as_u64().unwrap_or(u64::MAX));
    let host = off_gpu.max(v["spread"]["host_bytes"].as_u64().unwrap_or(0));
    Some(Need { bytes: total.saturating_sub(v["reserve_bytes"].as_u64().unwrap_or(0)), context, host })
}

/// Whether a load's failure is for want of GPU memory (the worker's words, or the driver's): a load a smaller context may fit. A plan's ladder that needs
/// the operator's word (dense layers or experts in the computer's memory, a lower level) is one: each of its steps is for memory the GPU does not have.
pub fn for_memory(why: &str) -> bool {
    let w = why.to_lowercase();
    ["out of memory", "does not fit", "nothing fits", "holds more than the gpu", "gpu has", "gpu memory", crate::cli::NEED_YOUR_WORD]
        .iter()
        .any(|k| w.contains(k))
}

/// The shortest context a load is stepped down to after it failed for memory (`Pool::acquire`): the planner's own least (`plan::MIN_CTX`).
pub const STEP_DOWN_LEAST: usize = crate::plan::MIN_CTX;
/// The most times a load that failed for memory is tried again at half the context.
pub const STEP_DOWNS: usize = 3;
/// The context a load that failed for memory is stepped down from where no plan said one and the model's flags give none: the planner's aim.
pub const STEP_DOWN_FROM: usize = crate::plan::TARGET_CTX;

/// `spec` with its server's context set to `ctx` (over any its flags give).
pub fn with_context(spec: &Spec, ctx: usize) -> Spec {
    let mut s = spec.clone();
    s.own.flags.retain(|(f, _)| f != "context");
    s.own.flags.push(("context".to_string(), Some(ctx.to_string())));
    s
}

/// The context `spec`'s flags give its server, where they give one.
pub fn context_of(spec: &Spec) -> Option<usize> {
    spec.own.flags.iter().rev().find(|(f, _)| f == "context").and_then(|(_, v)| v.as_deref()?.trim().parse().ok())
}

/// The settings of `[global]` alone that are not the service's own but every model's server's, each started with the same: what a plan may take of the computer's memory, and what
/// the server that answers a request writes down of it and lets one address send it (it has the caller's address from the service: `caller_value`).
const EVERY_SERVERS: &[&str] = &[
    "access-log",
    "collectives",
    "enable-log-outputs",
    "enable-log-requests",
    "host-margin",
    "host-memory",
    "max-body-bytes-per-address",
    "max-log-len",
    "yes",
];

/// Whether `f` is a setting that a model's server is started with: what a model's section of the config file may set (the context, the users, the chat template's file and defaults,
/// the sampling defaults), but the keep-alive, which is the service's own, and `EVERY_SERVERS`.
pub(crate) fn of_a_models_server(f: &crate::cmdtable::Flag) -> bool {
    f.on.contains(&"serve") && (f.scope == crate::cmdtable::Scope::Model || EVERY_SERVERS.contains(&f.name))
}

/// The flags of `glyd service` that are each model's `glyd serve`'s (`of_a_models_server`).
pub fn worker_table() -> impl Iterator<Item = &'static crate::cmdtable::Flag> {
    crate::cmdtable::file_flags(false).filter(|f| of_a_models_server(f))
}

/// The variable of a process whose words go to a person who gave it no flag: a model's server that a service or `glyd code` starts, and a plan that one of them has made. What helps is
/// then said as a change of the settings file, which they read, and not as a flag.
pub(crate) const BY_SETTINGS: &str = "GLYD_BY_SETTINGS";

/// `BY_SETTINGS` of this process.
pub(crate) fn by_settings() -> bool {
    std::env::var_os(BY_SETTINGS).is_some_and(|v| !v.is_empty())
}

/// `BY_SETTINGS` where a service starts the server: every request that somebody makes comes to it from the service, which says who asked.
const SERVICE: &str = "service";

/// Whether this process is a model's server that a service started.
pub(crate) fn by_a_service() -> bool {
    std::env::var_os(BY_SETTINGS).is_some_and(|v| v == SERVICE)
}

/// The flags of `a` that each model's `glyd serve` is started with (`worker_table`, under any of a flag's names): the flag's name, and its value where it takes one.
pub fn worker_flags(a: &Args) -> Vec<(String, Option<String>)> {
    worker_table()
        .filter_map(|f| {
            let given = std::iter::once(f.name).chain(f.also.iter().copied()).find(|n| a.has(n))?;
            Some((f.name.to_string(), if f.value.is_empty() { None } else { a.flag(given).map(str::to_string) }))
        })
        .collect()
}

/// `glyd serve MODEL` as a child process, started with what is the model's own (`Own::flags`). `stop`: how long an unloaded model's program is given to end
/// on its own (it drains on SIGTERM) before it is killed (`--stop-timeout`, llama.cpp's router's; zero: killed at once).
pub struct Processes {
    pub stop: Duration,
    /// Whether each of them ends with this service in whatever way that ends (`code::when_starter_ends`).
    pub held: bool,
    /// The value of GLYD_DEGRADE that they are started with. None: this service's own.
    pub degrade: Option<&'static str>,
}

impl Processes {
    /// The words after `glyd` that start a model's server: `serve MODEL --port 0`, no config file (the service has read it: what it gives this model is in the
    /// flags), and the model's own flags.
    pub fn words(spec: &Spec) -> Vec<String> {
        let model = spec.serve.as_deref().unwrap_or(&spec.arg);
        let mut w: Vec<String> = ["serve", model, "--port", "0", "--config", "none"].map(String::from).to_vec();
        for (flag, v) in &spec.own.flags {
            w.push(format!("--{flag}"));
            w.extend(v.clone());
        }
        w
    }

    /// The words after `glyd` that plan a model's server as `glyd serve` would (`Launcher::plan`): `fit MODEL --json`, the users a server runs (its flags',
    /// else `serve`'s 4), and the model's own flags that `fit` takes.
    pub fn fit_words(spec: &Spec) -> Vec<String> {
        let model = spec.serve.as_deref().unwrap_or(&spec.arg);
        let mut w: Vec<String> = ["fit", model, "--json"].map(String::from).to_vec();
        if !spec.own.flags.iter().any(|(f, _)| f == "users") {
            w.extend(["--users".to_string(), "4".to_string()]);
        }
        for (flag, v) in spec.own.flags.iter().filter(|(f, _)| PLAN_FLAGS.contains(&f.as_str())) {
            w.push(format!("--{flag}"));
            w.extend(v.clone());
        }
        w
    }
}

/// The plan in what `glyd fit --json` printed: its last line that is one.
pub(crate) fn said_plan(out: &str) -> Option<serde_json::Value> {
    out.lines().rev().find(|l| l.trim_start().starts_with('{')).and_then(|l| serde_json::from_str(l).ok())
}

/// How long a plan made before a load may take (`Processes::plan`): past it the load goes ahead as if there were none.
const PLAN_TIMEOUT: Duration = Duration::from_secs(60);

impl Processes {
    /// What `glyd fit --json` says of `spec` with `room` bytes of the GPU's memory free (none: what is).
    pub(crate) fn run_fit(spec: &Spec, room: Option<u64>) -> Option<String> {
        let exe = std::env::current_exe().ok()?;
        let mut cmd = crate::ops::beside(&exe);
        cmd.args(Processes::fit_words(spec));
        for f in crate::cmdtable::FLAGS.iter() {
            cmd.env_remove(f.env());
        }
        // (no rates measured on the GPU for it: the memory is what is asked; and nothing downloaded)
        cmd.env("GLYD_SERVICE", "0").env("GLYD_NO_PROBE", "1").env("HF_HUB_OFFLINE", "1").envs(room.map(|r| (PLAN_ROOM, r.to_string())));
        let mut child = cmd.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::null()).spawn().ok()?;
        let mut out = child.stdout.take()?;
        let reader = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = std::io::Read::read_to_string(&mut out, &mut s);
            s
        });
        let t0 = Instant::now();
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if t0.elapsed() < PLAN_TIMEOUT => std::thread::sleep(Duration::from_millis(50)),
                _ => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }
        reader.join().ok()
    }
}

struct Child {
    child: std::process::Child,
    port: u16,
    /// How long it is given to end on its own when it is stopped (`Processes::stop`).
    grace: Duration,
}

/// Asks a child to end (SIGTERM: a model's server drains and exits); false where it cannot be asked (Windows: it is killed).
pub(crate) fn ask_to_end(child: &std::process::Child) -> bool {
    #[cfg(unix)]
    {
        extern "C" {
            fn kill(pid: i32, sig: i32) -> i32;
        }
        // SAFETY: kill sends a signal to the child's own process id; it reads no memory of ours.
        unsafe { kill(child.id() as i32, 15) == 0 }
    }
    #[cfg(not(unix))]
    {
        let _ = child;
        false
    }
}

impl Handle for Child {
    fn port(&self) -> u16 {
        self.port
    }
    fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
    fn stop(&mut self) {
        // (given its grace to end on its own where there is one, as llama.cpp's router waits its stop-timeout; then killed)
        if !self.grace.is_zero() && matches!(self.child.try_wait(), Ok(None)) && ask_to_end(&self.child) {
            let until = Instant::now() + self.grace;
            while Instant::now() < until {
                if !matches!(self.child.try_wait(), Ok(None)) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The port a worker says it serves on (`NAME is served at http://127.0.0.1:41233: the chat page ...`): the worker binds port 0 itself, so no other program can have taken the port between a
/// choice and its bind.
pub fn served_port(log: &str) -> Option<u16> {
    let rest = log.lines().find_map(|l| l.split_once(" is served at http://127.0.0.1:").map(|(_, r)| r))?;
    rest.chars().take_while(char::is_ascii_digit).collect::<String>().parse().ok().filter(|p| *p != 0)
}

/// The last lines of a worker's log, for the refusal that says why it did not come up.
fn tail(path: &Path, lines: usize) -> String {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let v: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    v[v.len().saturating_sub(lines)..].join("\n")
}

/// Why a model's server did not start, in one line, of `start_with`'s error: how its process ended where that says it (a signal), else the last line of its log that
/// is an error's, else how it ended.
fn why_in_a_line(why: &str) -> String {
    let ended =
        why.lines().next().and_then(|l| l.split_once(" ended (")?.1.split_once(") before it was ready")).map(|(how, _)| format!("its process ended: {how}"));
    match &ended {
        Some(how) if how.contains("signal") => return how.clone(),
        _ => {}
    }
    let said = why.lines().skip(1).filter(|l| l.starts_with("glyd: ") || l.starts_with("error")).last().map(str::to_string);
    said.or(ended).unwrap_or_else(|| why.lines().next().unwrap_or_default().to_string())
}

impl Launcher for Processes {
    fn says(&self, spec: &Spec, room: Option<u64>) -> Option<serde_json::Value> {
        said_plan(&Processes::run_fit(spec, room)?)
    }

    fn files(&self, spec: &Spec) -> Vec<(PathBuf, u64)> {
        weight_files(&crate::hub::hub_cache(), &store::packed_root(), spec)
    }

    fn seen(&self, port: u16) -> Option<Seen> {
        let mut s = proved_child(port).ok()?;
        let a = s.peer_addr().ok()?;
        let (code, body) = send_on(&mut s, a, "GET", "/v1/glyd/status", None, api_key().as_deref(), None, Instant::now() + Duration::from_millis(200)).ok()?;
        seen_of(&serde_json::from_str(&body).ok().filter(|_| code == 200)?)
    }

    /// The model's server started with this program and the kernels its GPU takes. One that does not load (for another reason than memory) is started again with
    /// what it last loaded with, where that is something else: this version's other package of kernels, or the program the last `glyd update` replaced (#160). That
    /// older program is started only where none of this one's kernels run on the GPU at all, which the packages themselves are asked, not the failure's words: a
    /// model this version refuses is never handed to a version that did not. What it gave way to is kept, said in the log and by `glyd backend list`, and used at
    /// once from then on, until the next version or `glyd backend retry`.
    fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String> {
        use crate::backend::Again;
        // (a model's server downloads nothing: where this program carries no kernels, the GPU's are fetched here first)
        crate::backend::ready().map_err(|e| e.msg)?;
        let may = |to: &Again| matches!(to, Again::Backend(_)) || crate::backend::none_run();
        if let Some(to) = crate::backend::stands_back(&spec.arg).filter(&may) {
            if let Ok(h) = self.start_with(spec, Some(&to)) {
                return Ok(h);
            }
        }
        let started = self.start_with(spec, None);
        let now = crate::backend::now_chosen();
        let why = match started {
            Ok(h) => {
                if let Some(b) = &now {
                    crate::backend::worked(&spec.arg, b);
                }
                return Ok(h);
            }
            Err(e) if for_memory(&e) => return Err(e),
            Err(e) => e,
        };
        let Some(to) = crate::backend::again(&spec.arg, now.as_deref()) else { return Err(why) };
        if let (false, Again::Program { version, .. }) = (may(&to), &to) {
            return Err(format!(
                "{why}\n(it loaded with Glyd {version}, before the last update: glyd update {version} puts that version back, with no download)"
            ));
        }
        let with = match &to {
            Again::Backend(b) => format!("the kernels {b}"),
            Again::Program { version, .. } => format!("Glyd {version}, which the last update replaced"),
        };
        eprintln!("glyd service: {} did not load ({}): it is started with {with}, which loaded it last", spec.arg, why.lines().next().unwrap_or_default());
        match self.start_with(spec, Some(&to)) {
            Ok(h) => {
                crate::backend::gave_way(&spec.arg, &to, &why_in_a_line(&why));
                Ok(h)
            }
            Err(_) => Err(why),
        }
    }

    fn plan(&self, spec: &Spec, room: u64) -> Option<Need> {
        need_of_fit(Processes::run_fit(spec, Some(room))?.lines().rev().find(|l| l.trim_start().starts_with('{'))?)
    }
}

impl Processes {
    /// `Launcher::start`, with this program or with what `to` says.
    fn start_with(&self, spec: &Spec, to: Option<&crate::backend::Again>) -> Result<Box<dyn Handle>, String> {
        let exe = match to {
            Some(crate::backend::Again::Program { exe, .. }) => exe.clone(),
            _ => std::env::current_exe().map_err(|e| e.to_string())?,
        };
        let dir = log_dir();
        let _ = std::fs::create_dir_all(&dir);
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let log = dir.join(format!("service-{}-{stamp}.log", spec.arg.replace(['/', ':'], "-")));
        // (the log is the worker's alone: the port is read from it)
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
        let out = o.open(&log).map_err(|e| format!("{}: {e}", log.display()))?;
        let mut cmd = crate::ops::beside(&exe);
        cmd.args(Processes::words(spec));
        // (and no setting from the service's environment: the service has read the variables, and what they set for a model is in the flags; its own address
        // and port are not a model's)
        for f in crate::cmdtable::FLAGS.iter().filter(|f| f.name != "api-key") {
            cmd.env_remove(f.env());
        }
        // (the worker never attaches to a service, or starts one)
        // (the worker downloads nothing: what a request may load is what `glyd pull` fetched)
        // (and its log's place: a crash record of the worker holds the log's last lines, src/crash.rs)
        if let Some(crate::backend::Again::Backend(b)) = to {
            cmd.env("GLYD_BACKEND", b);
        }
        cmd.env("GLYD_SERVICE", "0")
            .env("GLYD_WORKER_LOG", &log)
            .env(BY_SETTINGS, SERVICE)
            .env("HF_HUB_OFFLINE", "1")
            .stdin(std::process::Stdio::null())
            .stdout(out.try_clone().map_err(|e| e.to_string())?)
            .stderr(out);
        // (a pipe that nothing is written to: it closes when this process ends, and the worker ends then)
        if self.held {
            cmd.env(crate::code::LIFELINE, "1").stdin(std::process::Stdio::piped());
        }
        cmd.envs(self.degrade.map(|v| ("GLYD_DEGRADE", v)));
        // (the tool servers are not flags: the model's server reads them from the file itself)
        cmd.env_remove(crate::mcp::FROM_FILE);
        cmd.envs(crate::config::current().filter(|r| r.file.mcp.is_some()).and_then(|r| r.file.path.clone()).map(|p| (crate::mcp::FROM_FILE, p)));
        let mut child = Child { child: cmd.spawn().map_err(|e| format!("{}: {e}", exe.display()))?, port: 0, grace: self.stop };
        let t0 = Instant::now();
        loop {
            if let Ok(Some(status)) = child.child.try_wait() {
                return Err(format!("the worker for {} ended ({status}) before it was ready; its log, {}:\n{}", spec.arg, log.display(), tail(&log, 8)));
            }
            // (the worker opens its port when its model is loaded, and says which in its log; the port is taken only once what answers there proves this
            // account's secret as a glyd serve for that port (#1295): the key, the signed caller lines and the aborts go to nothing else. While the
            // worker lives it holds the port; a lease is given only while it lives, `Handle::alive`)
            if let Some(port) = served_port(&std::fs::read_to_string(&log).unwrap_or_default()) {
                let secret = account_secret().ok_or("the account's secret is not there: the service makes it before it starts a model")?;
                match challenge(("127.0.0.1", port), &secret, Role::Serve) {
                    Answer::Proved(_) => {
                        child.port = port;
                        return Ok(Box::new(child));
                    }
                    Answer::Unproved | Answer::Older => {
                        child.stop();
                        return Err(format!(
                            "the worker for {} said it serves on port {port}, and what answers there does not prove this account's secret: nothing was sent to it",
                            spec.arg
                        ));
                    }
                    Answer::Silent(_) => {}
                }
            }
            if t0.elapsed() > LOAD_TIMEOUT {
                child.stop();
                return Err(format!("{} did not load in {}; its log: {}", spec.arg, human(LOAD_TIMEOUT), log.display()));
            }
            std::thread::sleep(Duration::from_millis(250));
        }
    }
}

// ---- the status events -------------------------------------------------------------------------------------------------------------------------------------

/// The most watchers of the status events at once (each holds a connection and a thread while it watches).
const MAX_WATCHERS: usize = 32;
/// How often a watcher with nothing new is sent a comment line, by which a watcher that left is found and let go.
const WATCH_BEAT: Duration = Duration::from_secs(15);

/// The service's status events (`GET /v1/glyd/events`): each change of a model's state (`loading`, `ready`, `load_failed`, `unloaded`, `evicted`) and of
/// the store (`pulling`, `pulled`, `pull_failed`, `pull_cancelled`, `deleted`, and `created` for a variant), each a JSON object sent to every watcher as it happens.
#[derive(Default)]
pub struct Events {
    watchers: Mutex<Vec<std::sync::mpsc::Sender<String>>>,
}

impl Events {
    /// An event to every watcher: `event`, the model's `name` (as `glyd ps` shows it) and `model` (its key: the repo and level its server runs), the time, and the
    /// fields of `more` (an object). A watcher that has left is let go.
    pub fn emit(&self, event: &str, name: &str, model: &str, more: serde_json::Value) {
        let mut v = serde_json::json!({"event": event, "name": name, "model": model, "time": crate::server::rfc3339(now_secs())});
        if let (Some(o), serde_json::Value::Object(m)) = (v.as_object_mut(), more) {
            o.extend(m);
        }
        let line = v.to_string();
        self.watchers.lock().unwrap_or_else(|e| e.into_inner()).retain(|w| w.send(line.clone()).is_ok());
    }

    /// A new watcher's end of the events, or None where `MAX_WATCHERS` watch already.
    fn watch(&self) -> Option<std::sync::mpsc::Receiver<String>> {
        let mut w = self.watchers.lock().unwrap_or_else(|e| e.into_inner());
        if w.len() >= MAX_WATCHERS {
            return None;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        w.push(tx);
        Some(rx)
    }
}

// ---- the pool --------------------------------------------------------------------------------------------------------------------------------------------------

struct Entry {
    spec: Spec,
    handle: Box<dyn Handle>,
    started: Instant,
    last_used: Instant,
    in_flight: usize,
    requests: u64,
    /// The keep-alive its last request set (`keep_alive`; None: the model's own, `Pool::keep_alive_of`): how long it stays loaded when idle (None: no end).
    keep: Option<Option<Duration>>,
    /// The requests it serves now, each by its lease's number with when it began: it has been busy since the oldest's start (`Config::busy_timeout`).
    open: Vec<(u64, Instant)>,
    /// Where its load failed for want of memory and it loaded at a shorter context (`STEP_DOWNS`): the context it was to have and the one it has.
    reduced: Option<(usize, usize)>,
    /// What was free before its load and the pool's moves then (`Pool::moves`), until its first request is done: its footprint is measured again then, once
    /// what its first request made is in it, where no model loaded or left meanwhile.
    warm: Option<(u64, u64)>,
    /// It was loaded for an agent (`for_agents`), or has all that an agent would be given.
    agents: bool,
}

#[derive(Default)]
struct State {
    entries: Vec<Entry>,
    /// What each model took of the GPU's memory when it loaded, in bytes, measured again once its first request is done (kept when it is unloaded: the next load
    /// makes room for as much).
    footprints: std::collections::HashMap<String, u64>,
    /// What each model not loaded before was planned to take before its first load (`Launcher::plan`): room is made for it as for a footprint.
    planned: std::collections::HashMap<String, Need>,
    /// Models being loaded now: a second request for one waits for the first's load.
    loading: HashSet<String>,
    /// Pins set while the service runs (`glyd service pin`, `/v1/glyd/pin`), by the model's key: over its section's `pin`, for as long as the service runs.
    pins: std::collections::HashMap<String, bool>,
    /// The repos whose files are being deleted: no model of them is loaded meanwhile (`Pool::hold_out`).
    held_out: HashSet<String>,
    /// The requests waiting for their model: for its load, or for room (`Config::max_queue`); and the number the next lease takes.
    pending: usize,
    leases: u64,
    /// The models that sleep, the longest asleep first (`Pool::with_sleep`).
    sleeping: Vec<Sleeper>,
    /// The loads of a model that slept (its wakes): how many, the seconds they took in all, and the last one's (#451: `/metrics`, `glyd ps`).
    wakes: u64,
    wake_secs: f64,
    wake_last: Option<f64>,
    /// The models that are unloaded once their replies have ended, by their keys, to be loaded again with other settings (`Pool::take_settings`).
    stale: HashSet<String>,
    /// The settings as they are now, and the models, by their keys, that were loaded when they were changed: a request that came before the change loads one of those with these.
    fresh: Option<(HashSet<String>, OwnNow)>,
    /// How long each model took to load the last time, in seconds.
    load_secs: std::collections::HashMap<String, f64>,
    /// What each replica's server last said of its load, and when (`Pool::replica_for`), by its key.
    seen: std::collections::HashMap<String, (Instant, Seen)>,
}

/// The repo of a loaded model's key (`Qwen/Qwen3.5-9B:linnet`: `Qwen/Qwen3.5-9B`; a pre-packed repo is its own; a variant's own server, `BASE@NAME`, its base's).
fn repo_of_key(key: &str) -> &str {
    crate::levels::split_tag(key.split('@').next().unwrap_or(key)).0
}

/// How much of the GPU's memory is free, where the system says: the service holds models by memory (each one's footprint is measured when it loads) and keeps `max_loaded` as a ceiling.
pub trait Probe: Send + Sync {
    fn free_bytes(&self) -> Option<u64>;
}

/// No reading of the GPU's memory (a Mac, an AMD GPU, no driver): models are held by count alone.
pub struct NoProbe;

impl Probe for NoProbe {
    fn free_bytes(&self) -> Option<u64> {
        None
    }
}

/// `nvidia-smi`'s reading: the most memory free on any GPU (a model is put on the GPU with the most free, as a run does), in bytes.
pub struct NvidiaSmi;

/// The most free MiB of the lines `nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits` prints, in bytes.
pub fn parse_free_mib(out: &str) -> Option<u64> {
    out.lines().filter_map(|l| l.trim().parse::<u64>().ok()).max().map(|mib| mib << 20)
}

impl Probe for NvidiaSmi {
    fn free_bytes(&self) -> Option<u64> {
        let o = crate::ops::beside("nvidia-smi")
            .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        o.status.success().then(|| parse_free_mib(&String::from_utf8_lossy(&o.stdout))).flatten()
    }
}

/// The memory a loaded model's GPU must keep free beside it (the driver's and the other programs' share).
pub const DEFAULT_MARGIN: u64 = 768 << 20;

/// How long the service waits after an unload for the driver to say the memory is free (`Pool::freed`), and how often it looks.
pub const FREED_WAIT: Duration = Duration::from_secs(10);
pub const FREED_EVERY: Duration = Duration::from_millis(250);

pub struct Config {
    pub keep_alive: Option<Duration>,
    pub max_loaded: usize,
    /// The free memory left after a model is loaded, which a load makes room for.
    pub margin: u64,
    /// How long a request waits for a place where every loaded model is in use, before it is answered 503.
    pub wait_for_room: Duration,
    /// Whether a request for a model that is not loaded loads it (llama.cpp's router: `--no-models-autoload` says not, and a request's `?autoload=` goes over it).
    pub autoload: bool,
    /// The most requests that wait for their model, to be loaded or for room (Ollama's `OLLAMA_MAX_QUEUE`, `--max-queue`): the next is answered 503 at once in
    /// Ollama's words. None: no bound.
    pub max_queue: Option<usize>,
    /// A model whose oldest request in flight has run this long is ended (LocalAI's busy timeout, `--busy-timeout`), its requests' answers cut: a model that
    /// is stuck frees its memory, and the next request loads it again. None: never.
    pub busy_timeout: Option<Duration>,
}

/// Ollama's words for a request past the bound of those that wait (`Config::max_queue`), answered 503.
pub const MAX_QUEUE: &str = "server busy, please try again.  maximum pending requests exceeded";

/// A model held for a request: its port, until it is released.
pub struct Lease {
    pub port: u16,
    key: String,
    /// Its number among the model's requests (`Entry::open`).
    id: u64,
}

pub struct Pool {
    launcher: Box<dyn Launcher>,
    probe: Box<dyn Probe>,
    state: Mutex<State>,
    changed: Condvar,
    cfg: Config,
    /// `Config::keep_alive` and `Config::max_loaded` as they are now (`Pool::set_limits`).
    limits: Mutex<(Option<Duration>, usize)>,
    started: Instant,
    /// Each change of a model's state is said here (`GET /v1/glyd/events`).
    pub events: Arc<Events>,
    /// The loads and unloads so far: a footprint measured after a first request is kept only where none came between (`Entry::warm`).
    moves: std::sync::atomic::AtomicU64,
    /// The computer's memory that holds the weight files of models that sleep (`--sleep-memory`; 0: none sleeps).
    sleep_budget: u64,
    /// The models that agents work on (the background service's alone).
    agents: Arc<for_agents::Agents>,
}

/// The index of the entry to unload to make room: the least recently used one nothing is using.
fn victim(entries: &[(Instant, usize)]) -> Option<usize> {
    entries.iter().enumerate().filter(|(_, (_, in_flight))| *in_flight == 0).min_by_key(|(_, (t, _))| *t).map(|(i, _)| i)
}

/// The loaded models as `victim` reads them: when each was last used and the requests it runs; a pinned model reads as one in use, so it is never the one unloaded.
fn view(st: &State) -> Vec<(Instant, usize)> {
    st.entries.iter().map(|e| (e.last_used, if st.pinned(e) { e.in_flight.max(1) } else { e.in_flight })).collect()
}

impl State {
    /// Whether a loaded model is pinned: by `glyd service pin` while the service runs, else by its section of the config file.
    fn pinned(&self, e: &Entry) -> bool {
        // (a replica is pinned as its model is)
        self.pins.get(&e.spec.arg).or_else(|| self.pins.get(model_key(&e.spec.arg))).copied().unwrap_or(e.spec.own.pin)
    }
}

/// What a request says of its model's keep-alive (Ollama's `keep_alive`): nothing (a read of the model's own info), the model's own (a request with no
/// `keep_alive`), or a time it stays loaded when idle (None: no end; 0: it is unloaded when the request is done).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Keep {
    Leave,
    Own,
    For(Option<Duration>),
}

impl Pool {
    pub fn new(launcher: Box<dyn Launcher>, probe: Box<dyn Probe>, cfg: Config) -> Pool {
        Pool {
            launcher,
            probe,
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
            limits: Mutex::new((cfg.keep_alive, cfg.max_loaded)),
            cfg,
            started: Instant::now(),
            events: Arc::default(),
            moves: Default::default(),
            sleep_budget: 0,
            agents: Arc::default(),
        }
    }

    /// The pool of the background service, whose launcher goes by `agents` too.
    fn with_agents(mut self, agents: Arc<for_agents::Agents>) -> Pool {
        self.agents = agents;
        self
    }

    /// Whether `e` stays however long it is idle: a pinned model, and one that an open window of Glyd Code works on.
    fn stays(&self, st: &State, e: &Entry) -> bool {
        st.pinned(e) || self.agents.hold(&e.spec.arg)
    }

    /// Whether the model with this key is loaded, and not for an agent.
    fn loaded_plain(&self, key: &str) -> bool {
        self.lock().entries.iter().any(|e| e.spec.arg == key && !e.agents)
    }

    fn is_the_agents(&self, key: &str) {
        self.lock().entries.iter_mut().filter(|e| e.spec.arg == key).for_each(|e| e.agents = true);
    }

    /// The models with these keys were in use until now: the time that they stay when idle begins.
    fn let_go_of(&self, keys: &HashSet<String>) {
        let now = Instant::now();
        self.lock().entries.iter_mut().filter(|e| keys.contains(model_key(&e.spec.arg))).for_each(|e| e.last_used = now);
    }

    /// The pool with `bytes` of the computer's memory for models that sleep (#451, vLLM's sleep level 1 as a service of processes has it): a model
    /// unloaded because it was idle keeps its weight files in memory, within this budget (the longest asleep gives way), so that the request that asks
    /// for it again loads it from memory and not from the disk. 0: a model that is unloaded holds nothing.
    pub fn with_sleep(mut self, bytes: u64) -> Pool {
        self.sleep_budget = bytes;
        self
    }

    /// `spec`'s model, just unloaded for being idle, put to sleep where the budget holds its files: the files are read into memory here, on the
    /// thread that unloaded it (the reaper's), and the longest asleep are let go until all fit.
    fn put_to_sleep(&self, spec: &Spec) {
        let files = self.launcher.files(spec);
        let bytes: u64 = files.iter().map(|(_, n)| n).sum();
        if self.sleep_budget == 0 || bytes == 0 || bytes > self.sleep_budget {
            return;
        }
        // (room first, so that the memory held never passes the budget while the files are read in)
        let let_go: Vec<Sleeper> = {
            let mut st = self.lock();
            let mut out = Vec::new();
            st.sleeping.retain(|s| s.key != spec.arg);
            while st.sleeping.iter().map(|s| s.bytes).sum::<u64>() + bytes > self.sleep_budget && !st.sleeping.is_empty() {
                out.push(st.sleeping.remove(0));
            }
            out
        };
        for s in let_go {
            self.events.emit("woken", &s.name, &s.key, serde_json::json!({"reason": "sleep_memory"}));
        }
        let t0 = Instant::now();
        let held: Vec<crate::os::HeldFile> = files.iter().filter_map(|(p, _)| crate::os::hold_file(p).ok()).collect();
        if held.len() != files.len() {
            return;
        }
        let locked = held.iter().all(crate::os::HeldFile::locked);
        self.lock().sleeping.push(Sleeper { key: spec.arg.clone(), name: spec.name.clone(), files: held, bytes, since: Instant::now() });
        self.events.emit("asleep", &spec.name, &spec.arg, serde_json::json!({"bytes": bytes, "locked": locked, "read_secs": t0.elapsed().as_secs_f64()}));
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Models that left the pool stopped, each said as an event (`unloaded` for `reason`, or `evicted` to make room for `for_model`).
    fn stop_all(&self, gone: Vec<Entry>, event: &str, more: serde_json::Value) {
        if !gone.is_empty() {
            self.moves.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        for mut e in gone {
            e.handle.stop();
            self.events.emit(event, &e.spec.name, &e.spec.arg, more.clone());
            // (a model that went for being idle sleeps; one that was stopped, deleted, stuck or ended holds nothing)
            if matches!(more["reason"].as_str(), Some("idle" | "keep_alive" | "sleep")) {
                self.put_to_sleep(&e.spec);
            }
        }
    }

    /// The model for a request, loaded if it is not (one load at a time per model; the least recently used idle model is unloaded where `max_loaded` is held). Err: (status, why).
    pub fn acquire(&self, spec: &Spec) -> Result<Lease, (u16, String)> {
        self.acquire_asked(spec, Some(true))
    }

    /// `acquire` for a request that names its model: loaded where it is not only where the service loads on request (`Config::autoload`), or the request says
    /// so (`asked`, its `?autoload=`); else a model that is not loaded (nor being loaded) is refused 400 in llama.cpp's words.
    pub fn acquire_asked(&self, spec: &Spec, asked: Option<bool>) -> Result<Lease, (u16, String)> {
        let load = asked.unwrap_or(self.cfg.autoload);
        match spec.own.replicas.min(MAX_REPLICAS) {
            0 | 1 => self.acquire_as(spec, load),
            n => self.acquire_as(&replica_of(spec, self.replica_for(spec, n, load), n), load),
        }
    }

    /// The replica of `spec` (of `n`) a request goes to (#257). A loaded one that is idle; else one not loaded, which the request then loads (`load`; a
    /// replica that is loading is waited for only where every other is loaded and busy); else the loaded one of the lowest load score (`replica_score`,
    /// vLLM's replica front end's: the requests in flight to it or the sequences it says it runs and holds waiting, and its waiting ones weighed again
    /// where its KV cache is past half full). The scan starts at another replica each time, so equal ones take turns.
    fn replica_for(&self, spec: &Spec, n: usize, load: bool) -> usize {
        let key_of = |i: usize| format!("{}{REPLICA_MARK}{}", spec.arg, i + 1);
        // (the replicas in use, in the scan's order: which, its port, the requests in flight to it, and what it said of its load where that is still fresh)
        let (start, mut busy, stale) = {
            let st = self.lock();
            let start = (st.leases as usize) % n;
            let now = Instant::now();
            let (mut idle, mut unloaded, mut loading): (Option<usize>, Option<usize>, Option<usize>) = (None, None, None);
            let mut busy: Vec<(usize, u16, usize, Option<Seen>)> = Vec::new();
            let mut stale = Vec::new();
            for i in (0..n).map(|k| (start + k) % n) {
                let key = key_of(i);
                match st.entries.iter().find(|e| e.spec.arg == key) {
                    Some(e) if e.in_flight == 0 => idle = idle.or(Some(i)),
                    Some(e) => {
                        let seen = st.seen.get(&key).filter(|(at, _)| now.saturating_duration_since(*at) < SEEN_FOR).map(|(_, s)| *s);
                        if seen.is_none() {
                            stale.push(busy.len());
                        }
                        busy.push((i, e.handle.port(), e.in_flight, seen));
                    }
                    None if st.loading.contains(&key) => loading = loading.or(Some(i)),
                    None => unloaded = unloaded.or(Some(i)),
                }
            }
            if let Some(i) = idle.or(unloaded.filter(|_| load)) {
                return i;
            }
            if busy.is_empty() {
                return loading.or(unloaded).unwrap_or(start);
            }
            (start, busy, stale)
        };
        // (each replica that has not said its load lately is asked, with no lock held: a request waits for the answers of the busy replicas at most)
        if !stale.is_empty() {
            let now = Instant::now();
            for &k in &stale {
                busy[k].3 = self.launcher.seen(busy[k].1);
            }
            let mut st = self.lock();
            for &k in &stale {
                if let Some(seen) = busy[k].3 {
                    st.seen.insert(key_of(busy[k].0), (now, seen));
                }
            }
            // (what was said of replicas that are gone is not kept)
            let State { seen, entries, .. } = &mut *st;
            seen.retain(|key, _| entries.iter().any(|e| &e.spec.arg == key));
        }
        // (the lowest score; the scan's order breaks a tie, and it starts at another replica each time)
        busy.iter().min_by(|a, b| replica_score(a.2, a.3).total_cmp(&replica_score(b.2, b.3))).map_or(start, |b| b.0)
    }

    fn acquire_as(&self, spec: &Spec, load: bool) -> Result<Lease, (u16, String)> {
        let key = spec.arg.clone();
        let mut own = spec.clone();
        let mut st = self.lock();
        // (whether this request is counted among those that wait for their model: `Config::max_queue`)
        let mut queued = false;
        loop {
            if st.held_out.contains(repo_of_key(&key)) {
                st.pending -= queued as usize;
                return Err((409, format!("{} is being deleted", spec.name)));
            }
            if st.stale.contains(&key) {
                // (it goes with its last reply: this request is for the model as it is loaded then)
                if st.entries.iter_mut().any(|e| e.spec.arg == key && e.handle.alive()) {
                    st = self.changed.wait_timeout(st, Duration::from_millis(500)).unwrap_or_else(|e| e.into_inner()).0;
                    continue;
                }
                st.stale.remove(&key);
            }
            if let Some(i) = st.entries.iter().position(|e| e.spec.arg == key) {
                if st.entries[i].handle.alive() {
                    st.pending -= queued as usize;
                    st.leases += 1;
                    let id = st.leases;
                    let e = &mut st.entries[i];
                    e.in_flight += 1;
                    e.last_used = Instant::now();
                    e.open.push((id, e.last_used));
                    return Ok(Lease { port: e.handle.port(), key, id });
                }
                let dead = st.entries.remove(i);
                // (it ended by itself: the next request loads it again)
                self.stop_all(vec![dead], "unloaded", serde_json::json!({"reason": "ended"}));
                continue;
            }
            if !load && !st.loading.contains(&key) {
                st.pending -= queued as usize;
                return Err((400, "model is not loaded".to_string()));
            }
            // (it waits for its model from here: past the bound of those that wait, it is refused at once, as Ollama's pending queue refuses)
            if !queued {
                if self.cfg.max_queue.is_some_and(|n| st.pending >= n) {
                    return Err((503, MAX_QUEUE.to_string()));
                }
                st.pending += 1;
                queued = true;
            }
            if st.loading.contains(&key) {
                st = self.changed.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            st.loading.insert(key.clone());
            break;
        }
        if let Some((_, now)) = st.fresh.as_ref().filter(|(keys, _)| keys.contains(&key)) {
            own.own = now(own.asked_name());
        }
        let spec = &own;
        // room: the least recently used idle models out while the pool is full
        let mut stopped = Vec::new();
        let wait_until = Instant::now() + self.cfg.wait_for_room;
        // (models being loaded count too: two different models that arrive together must not both pass for the last place)
        while st.entries.len() + st.loading.len() > self.limits().1.max(1) {
            let view = view(&st);
            match victim(&view) {
                Some(i) => stopped.push(st.entries.remove(i)),
                // (every place is a model in use or one that is loading: wait for one to be done, then look again, for a while)
                None if Instant::now() < wait_until => {
                    st = self.changed.wait_timeout(st, wait_until - Instant::now()).unwrap_or_else(|e| e.into_inner()).0;
                }
                None => {
                    st.loading.remove(&key);
                    st.pending -= 1;
                    self.changed.notify_all();
                    return Err((503, format!("{} models are loaded and all are busy: try again when one has finished", st.entries.len())));
                }
            }
        }
        // memory: what this model takes, its footprint where it has been loaded before, else what its plan says before its first load (made for the room the idle
        // models would leave: `Launcher::plan`); the least recently used idle models go until it fits beside what is free (and the margin)
        let free_now = self.probe.free_bytes();
        let need = match (st.footprints.get(&key).copied(), free_now) {
            (Some(b), _) => Some(b),
            (None, None) => None,
            (None, Some(free)) => {
                let idle: u64 =
                    view(&st).iter().zip(&st.entries).filter(|((_, n), _)| *n == 0).map(|(_, e)| st.footprints.get(&e.spec.arg).copied().unwrap_or(0)).sum();
                // (the plan is a short program's: asked outside the lock)
                drop(st);
                let plan = self.launcher.plan(spec, free + idle);
                st = self.lock();
                if let Some(p) = plan {
                    eprintln!(
                        "glyd service: {} is planned to take {:.1} GiB of the GPU at {} tokens of context before its first load",
                        spec.name,
                        p.bytes as f64 / (1u64 << 30) as f64,
                        p.context
                    );
                    st.planned.insert(key.clone(), p);
                }
                plan.map(|p| p.bytes)
            }
        };
        let mut gone = 0u64;
        if let (Some(need), Some(free)) = (need, free_now) {
            let mut projected = free;
            while projected < need + self.cfg.margin {
                let view = view(&st);
                let Some(i) = victim(&view) else { break };
                let e = st.entries.remove(i);
                let size = st.footprints.get(&e.spec.arg).copied().unwrap_or(0);
                (projected, gone) = (projected + size, gone + size);
                stopped.push(e);
            }
        }
        // (the computer's memory: where the plan keeps weights there and they do not fit beside what is free, the models that sleep give theirs
        // back, the longest asleep first, so that sleeping never takes memory a load needs: #451)
        let host_need = st.planned.get(&key).map_or(0, |p| p.host);
        let let_go: Vec<Sleeper> = match (host_need > 0 && !st.sleeping.is_empty()).then(crate::offload::host_memory).flatten() {
            Some(free) => {
                let asleep: Vec<(&str, u64)> = st.sleeping.iter().map(|s| (s.key.as_str(), s.bytes)).collect();
                let go = sleepers_to_go(&asleep, &key, host_need, free);
                go.into_iter().rev().map(|i| st.sleeping.remove(i)).collect()
            }
            None => Vec::new(),
        };
        drop(st);
        for s in let_go {
            self.events.emit("woken", &s.name, &s.key, serde_json::json!({"reason": "host_memory", "for": spec.name}));
        }
        let evicted = !stopped.is_empty();
        let room_for = serde_json::json!({"for": spec.name});
        self.stop_all(stopped, "evicted", room_for.clone());
        // (what is free is read after the models that made room have ended and the driver has their memory back: a footprint is the memory a load took)
        let mut free_before = if evicted { self.freed(free_now, gone) } else { free_now };
        let t0 = Instant::now();
        self.events.emit("loading", &spec.name, &key, serde_json::json!({}));
        let mut result = self.launcher.start(spec);
        if result.is_err() {
            // (a load that fails may be for want of memory: the idle models go, and it is tried once more)
            let idle: Vec<Entry> = {
                let mut st = self.lock();
                let mut out = Vec::new();
                while let Some(i) = victim(&view(&st)) {
                    out.push(st.entries.remove(i));
                }
                out
            };
            if !idle.is_empty() {
                let size: u64 = {
                    let st = self.lock();
                    idle.iter().map(|e| st.footprints.get(&e.spec.arg).copied().unwrap_or(0)).sum()
                };
                let before = self.probe.free_bytes();
                self.stop_all(idle, "evicted", room_for);
                free_before = self.freed(before, size); // (the footprint is what the load that worked took)
                result = self.launcher.start(spec);
            }
        }
        // (a load that still fails for want of memory: tried again at half the context, down to the planner's least, as an automatic context is stepped
        // down; `glyd ps` says so)
        let mut reduced = None;
        if result.as_ref().err().is_some_and(|why| for_memory(why)) {
            let planned = self.lock().planned.get(&key).map(|p| p.context);
            let from = context_of(spec).or(planned).unwrap_or(STEP_DOWN_FROM);
            let mut ctx = from;
            for _ in 0..STEP_DOWNS {
                let next = (ctx / 2).max(STEP_DOWN_LEAST);
                if next >= ctx {
                    break;
                }
                ctx = next;
                eprintln!("glyd service: {} did not load for want of GPU memory: tried again with a context of {ctx} tokens", spec.name);
                free_before = self.probe.free_bytes();
                result = self.launcher.start(&with_context(spec, ctx));
                match &result {
                    Ok(_) => {
                        reduced = Some((from, ctx));
                        break;
                    }
                    Err(why) if !for_memory(why) => break,
                    Err(_) => {}
                }
            }
        }
        let free_after = self.probe.free_bytes();
        let mut st = self.lock();
        st.loading.remove(&key);
        st.pending -= 1;
        let moves = self.moves.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        let out = match result {
            Ok(handle) => {
                let port = handle.port();
                let now = Instant::now();
                if let (Some(b), Some(a)) = (free_before, free_after) {
                    if b > a {
                        st.footprints.insert(key.clone(), b - a);
                    }
                }
                st.load_secs.insert(key.clone(), t0.elapsed().as_secs_f64());
                st.leases += 1;
                let id = st.leases;
                let warm = free_before.map(|b| (b, moves));
                st.entries.push(Entry {
                    spec: spec.clone(),
                    handle,
                    started: now,
                    last_used: now,
                    in_flight: 1,
                    requests: 0,
                    keep: None,
                    open: vec![(id, now)],
                    reduced,
                    warm,
                    agents: self.agents.want(&key),
                });
                let gpu = st.footprints.get(&key).copied();
                let ctx = reduced.map(|(from, to)| serde_json::json!({"from": from, "to": to}));
                // (a model that slept is awake: its server holds the weights now, and the memory that held its files is given back)
                let slept = st.sleeping.iter().position(|s| s.key == key).map(|i| st.sleeping.remove(i));
                if slept.is_some() {
                    let took = t0.elapsed().as_secs_f64();
                    (st.wakes, st.wake_secs, st.wake_last) = (st.wakes + 1, st.wake_secs + took, Some(took));
                }
                self.events.emit(
                    "ready",
                    &spec.name,
                    &key,
                    serde_json::json!({
                        "load_secs": t0.elapsed().as_secs_f64(), "gpu_bytes": gpu, "context_reduced": ctx,
                        "slept_secs": slept.as_ref().map(|s| s.since.elapsed().as_secs()),
                    }),
                );
                Ok(Lease { port, key, id })
            }
            Err(why) => {
                self.events.emit("load_failed", &spec.name, &key, serde_json::json!({"error": why}));
                Err((503, why))
            }
        };
        self.changed.notify_all();
        out
    }

    /// What is free on the GPU once the driver has the memory of the models just unloaded back (`gone` bytes of footprints, `before` free before they were):
    /// read every FREED_EVERY until three quarters of it is free again, for FREED_WAIT at most (Ollama waits for a runner's memory the same way). A process
    /// that has ended has not always given its memory back yet, and a load measured or planned before it has would see less than is there.
    fn freed(&self, before: Option<u64>, gone: u64) -> Option<u64> {
        let Some(before) = before else { return self.probe.free_bytes() };
        let want = before + gone / 4 * 3;
        let t0 = Instant::now();
        loop {
            let now = self.probe.free_bytes();
            if now.is_none_or(|f| f >= want) || t0.elapsed() >= FREED_WAIT {
                return now;
            }
            std::thread::sleep(FREED_EVERY);
        }
    }

    /// Every loaded model of the repos `repos` unloaded, and none of them loaded again until `let_in` (their files are being deleted). Err, and nothing changes,
    /// where one of them is in use or being loaded: what the request is told.
    pub fn hold_out(&self, repos: &[String]) -> Result<usize, String> {
        let gone: Vec<Entry> = {
            let mut st = self.lock();
            let of = |key: &str| repos.iter().any(|r| r == repo_of_key(key));
            if let Some(e) = st.entries.iter().find(|e| of(&e.spec.arg) && e.in_flight > 0) {
                return Err(format!("{} is in use: it is deleted once its requests are done and it is asked again", e.spec.name));
            }
            if let Some(k) = st.loading.iter().find(|k| of(k)) {
                return Err(format!("{k} is being loaded"));
            }
            if let Some(r) = repos.iter().find(|r| st.held_out.contains(*r)) {
                return Err(format!("{r} is being deleted already"));
            }
            st.held_out.extend(repos.iter().cloned());
            // (a model whose files are deleted does not sleep on them)
            st.sleeping.retain(|s| !of(&s.key));
            let (gone, kept): (Vec<Entry>, Vec<Entry>) = std::mem::take(&mut st.entries).into_iter().partition(|e| of(&e.spec.arg));
            st.entries = kept;
            gone
        };
        let n = gone.len();
        self.stop_all(gone, "unloaded", serde_json::json!({"reason": "deleted"}));
        self.changed.notify_all();
        Ok(n)
    }

    /// The repos `hold_out` held out may be loaded again.
    pub fn let_in(&self, repos: &[String]) {
        let mut st = self.lock();
        for r in repos {
            st.held_out.remove(r);
        }
        self.changed.notify_all();
    }

    /// The request is done with its model.
    pub fn release(&self, lease: Lease) {
        self.release_with(lease, Keep::Leave);
    }

    /// `release`, with what the request said of its model's keep-alive (`Keep`): it holds for the model from now on, until a request says another. A model a
    /// request with a keep-alive of 0 leaves idle is unloaded at once (a pinned one stays).
    pub fn release_with(&self, lease: Lease, keep: Keep) {
        let mut warm = None;
        let gone = {
            let mut st = self.lock();
            let mut gone = None;
            let (moves, loading) = (self.moves.load(std::sync::atomic::Ordering::SeqCst), !st.loading.is_empty());
            // (a model that was loaded again since is another entry, which has not this request)
            if let Some(i) = st.entries.iter().position(|e| e.spec.arg == lease.key && e.open.iter().any(|x| x.0 == lease.id)) {
                let e = &mut st.entries[i];
                e.in_flight = e.in_flight.saturating_sub(1);
                e.open.retain(|x| x.0 != lease.id);
                e.last_used = Instant::now();
                e.requests += 1;
                // (its first request done: what it holds now, with what that request made, is its footprint, where no model loaded or left since it did)
                if let Some((before, at)) = e.warm.take() {
                    if at == moves && !loading {
                        warm = Some((before, at));
                    }
                }
                match keep {
                    Keep::Leave => {}
                    Keep::Own => e.keep = None,
                    Keep::For(k) => e.keep = Some(k),
                }
                // (a request that says 0 has its model unloaded as it ends; a keep-alive of 0 from elsewhere is the reaper's, at its next look)
                let now_out = keep == Keep::For(Some(Duration::ZERO)) && st.entries[i].in_flight == 0 && !self.stays(&st, &st.entries[i]);
                let stale = st.entries[i].in_flight == 0 && st.stale.remove(&lease.key);
                if now_out || stale {
                    gone = Some(st.entries.remove(i));
                }
                if stale {
                    drop(st);
                    self.go_for_good(gone.take());
                    return;
                }
            }
            self.changed.notify_all();
            gone
        };
        if let (Some((before, at)), None) = (warm, &gone) {
            self.remeasure(&lease.key, before, at);
        }
        self.stop_all(gone.into_iter().collect(), "unloaded", serde_json::json!({"reason": "keep_alive"}));
    }

    /// The footprint of the model `key` measured again after its first request (`Entry::warm`): what was free before its load less what is free now, kept where
    /// no model loaded or left meanwhile (`Pool::moves` still `at`).
    fn remeasure(&self, key: &str, before: u64, at: u64) {
        let Some(now) = self.probe.free_bytes() else { return };
        let mut st = self.lock();
        if self.moves.load(std::sync::atomic::Ordering::SeqCst) == at && st.loading.is_empty() && before > now {
            st.footprints.insert(key.to_string(), before - now);
        }
    }

    fn limits(&self) -> (Option<Duration>, usize) {
        *self.limits.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The keep-alive of a model with none of its own, and how many are held at once, from now on.
    fn set_limits(&self, keep_alive: Option<Duration>, max_loaded: usize) {
        *self.limits.lock().unwrap_or_else(|e| e.into_inner()) = (keep_alive, max_loaded);
        self.changed.notify_all();
    }

    /// A model that left the pool to be loaded again with other settings, stopped: what it took of the memory says nothing of the next load.
    fn go_for_good(&self, gone: Option<Entry>) {
        let Some(e) = gone else { return self.changed.notify_all() };
        let key = e.spec.arg.clone();
        {
            let mut st = self.lock();
            // (a request for it waits until it has ended)
            st.loading.insert(key.clone());
            st.footprints.remove(&key);
            st.planned.remove(&key);
        }
        self.stop_all(vec![e], "unloaded", serde_json::json!({"reason": "settings"}));
        self.lock().loading.remove(&key);
        self.changed.notify_all();
    }

    /// The settings have changed: `own_of` says what a model has of its own now, by its key. What needs no load holds for the loaded ones at once; the one named in
    /// `again` is unloaded, when its replies have ended or now, and the next request for it loads it with the new ones.
    fn take_settings(&self, own_of: OwnNow, again: Option<(&str, settings::Moment)>) {
        let gone = {
            let mut st = self.lock();
            // (a variant's own server and a replica have more in their flags than a section says: they keep them until they are loaded again)
            let mut keys = st.fresh.take().map_or(HashSet::new(), |f| f.0);
            for e in st.entries.iter_mut().filter(|e| !e.spec.arg.contains('@')) {
                let own = own_of(e.spec.asked_name());
                (e.spec.own.keep_alive, e.spec.own.pin) = (own.keep_alive, own.pin);
                keys.insert(e.spec.arg.clone());
            }
            st.fresh = Some((keys, own_of));
            let at = again.and_then(|(key, when)| Some((st.entries.iter().position(|e| e.spec.arg == key)?, when)));
            // (a sleeping model holds files alone, which stay as they are)
            match at {
                Some((i, when)) if st.entries[i].in_flight == 0 || when == settings::Moment::Now => Some(st.entries.remove(i)),
                Some((i, _)) => {
                    let key = st.entries[i].spec.arg.clone();
                    st.stale.insert(key);
                    None
                }
                None => None,
            }
        };
        self.go_for_good(gone);
    }

    /// The port of the loaded model with this key.
    fn port_of(&self, key: &str) -> Option<u16> {
        self.lock().entries.iter().find(|e| e.spec.arg == key).map(|e| e.handle.port())
    }

    fn in_flight(&self, key: &str) -> usize {
        self.lock().entries.iter().filter(|e| e.spec.arg == key).map(|e| e.in_flight).sum()
    }

    /// The seconds that the model with this key took to load the last time, where it was loaded here since the service began.
    fn last_load(&self, key: &str) -> Option<f64> {
        self.lock().load_secs.get(key).copied()
    }

    /// `glyd service pin`'s word on the model with this key, where there is one.
    fn pin_set(&self, key: &str) -> Option<bool> {
        self.lock().pins.get(key).copied()
    }

    fn pin_unset(&self, key: &str) {
        self.lock().pins.remove(key);
        self.changed.notify_all();
    }

    /// The bytes of the GPU's memory that a load of the model with this key finds: what is free, what it holds itself, and what the idle models give back. None: a
    /// computer whose GPU is not read.
    fn room_without_idle(&self, key: &str) -> Option<u64> {
        let free = self.probe.free_bytes()?;
        let st = self.lock();
        let gives = view(&st).into_iter().zip(&st.entries).filter(|((_, busy), e)| *busy == 0 || e.spec.arg == key);
        Some(free + gives.map(|(_, e)| st.footprints.get(&e.spec.arg).copied().unwrap_or(0)).sum::<u64>())
    }

    /// How long a loaded model stays when idle (None: no end): what its last request set (`keep_alive`), else its section of the config file's, else the service's.
    /// A pinned model has no end (`State::pinned`), whatever this says.
    fn keep_alive_of(&self, e: &Entry) -> Option<Duration> {
        e.keep.unwrap_or_else(|| e.spec.own.keep_alive.unwrap_or(self.limits().0))
    }

    /// Pins a model (`on`) or unpins it, by its key (`Spec::arg`), for as long as the service runs: a pinned model is not unloaded when idle, nor to make room
    /// (`glyd stop` still unloads it). It holds for the model whether it is loaded now or later.
    pub fn pin(&self, key: &str, on: bool) {
        self.lock().pins.insert(key.to_string(), on);
        self.changed.notify_all();
    }

    /// Whether the model with this key is loaded now.
    /// The saved settings that the loaded model `key` runs without (`LeftOut`).
    pub(crate) fn left_out(&self, key: &str) -> Vec<LeftOut> {
        let st = self.lock();
        let found = st.entries.iter().find(|e| e.spec.arg == key || model_key(&e.spec.arg) == key);
        found.map(|e| e.spec.own.left.iter().cloned().chain(e.handle.left_out()).collect()).unwrap_or_default()
    }

    pub fn is_loaded(&self, key: &str) -> bool {
        // (a model with replicas is loaded where one of them is)
        self.lock().entries.iter().any(|e| e.spec.arg == key || model_key(&e.spec.arg) == key)
    }

    /// How the model with this key stands, as mistral.rs's model list says it: `loaded`, `loading` (its program is starting) or `unloaded`.
    pub fn status(&self, key: &str) -> &'static str {
        let st = self.lock();
        if st.entries.iter().any(|e| e.spec.arg == key || model_key(&e.spec.arg) == key) {
            "loaded"
        } else if st.loading.iter().any(|l| l == key || model_key(l) == key) {
            "loading"
        } else if st.sleeping.iter().any(|s| s.key == key || model_key(&s.key) == key) {
            "sleeping"
        } else {
            "unloaded"
        }
    }

    /// The models idle for the keep-alive are unloaded, and those busy past the busy timeout ended (`Config::busy_timeout`); how many.
    pub fn reap(&self) -> usize {
        let stuck: Vec<Entry> = match self.cfg.busy_timeout {
            None => Vec::new(),
            Some(t) => {
                let mut st = self.lock();
                let now = Instant::now();
                let (stuck, kept): (Vec<Entry>, Vec<Entry>) = std::mem::take(&mut st.entries)
                    .into_iter()
                    .partition(|e| e.open.iter().map(|x| x.1).min().is_some_and(|since| now.duration_since(since) >= t));
                st.entries = kept;
                stuck
            }
        };
        let busy = stuck.len();
        for e in &stuck {
            eprintln!("glyd service: {} has been busy past the busy timeout: it is ended (its requests' answers are cut)", e.spec.name);
        }
        self.stop_all(stuck, "unloaded", serde_json::json!({"reason": "busy"}));
        busy + self.reap_idle()
    }

    /// The models idle for the keep-alive unloaded; how many.
    fn reap_idle(&self) -> usize {
        let gone: Vec<Entry> = {
            let mut st = self.lock();
            let now = Instant::now();
            // (each model by its own keep-alive: its last request's, else its section's, else the service's; a pinned model stays, and one that an open window works on)
            let idle = |e: &Entry, pinned: bool| {
                let keep = if pinned { None } else { self.keep_alive_of(e) };
                keep.is_some_and(|keep| e.in_flight == 0 && now.duration_since(e.last_used) >= keep)
            };
            let out: Vec<bool> = st.entries.iter().map(|e| idle(e, self.stays(&st, e))).collect();
            let mut out = out.into_iter();
            let (gone, kept): (Vec<Entry>, Vec<Entry>) = std::mem::take(&mut st.entries).into_iter().partition(|_| out.next().unwrap_or(false));
            st.entries = kept;
            gone
        };
        let n = gone.len();
        self.stop_all(gone, "unloaded", serde_json::json!({"reason": "idle"}));
        n
    }

    /// Unloads the model with this key (or name), or every idle one (`None`); how many went. A model in use is left.
    pub fn unload(&self, which: Option<&str>) -> usize {
        let gone: Vec<Entry> = {
            let mut st = self.lock();
            let (gone, kept): (Vec<Entry>, Vec<Entry>) = std::mem::take(&mut st.entries).into_iter().partition(|e| {
                // (a model's key or name unloads every idle replica of it)
                e.in_flight == 0 && which.map_or(true, |w| e.spec.arg == w || e.spec.name == w || model_key(&e.spec.arg) == w)
            });
            st.entries = kept;
            gone
        };
        let n = gone.len();
        self.stop_all(gone, "unloaded", serde_json::json!({"reason": "stop"}));
        n
    }

    /// Ends every model's program (the service is stopping).
    pub fn shutdown(&self) {
        let all: Vec<Entry> = std::mem::take(&mut self.lock().entries);
        self.stop_all(all, "unloaded", serde_json::json!({"reason": "shutdown"}));
    }

    pub fn status_json(&self, port: u16) -> String {
        // (what each model's own server says of GPU memory other programs took while it serves: asked outside the lock, briefly)
        // (side by side, within MODEL_ASK in all: a server that does not answer is listed as such, and holds nobody's answer)
        let ports: Vec<(String, u16)> = self.lock().entries.iter().map(|e| (e.spec.arg.clone(), e.handle.port())).collect();
        let asked = ask_side_by_side(ports, MODEL_ASK, model_pressure);
        let st = self.lock();
        let now = Instant::now();
        let models: Vec<serde_json::Value> = st
            .entries
            .iter()
            .map(|e| {
                let idle = now.duration_since(e.last_used);
                let (pinned, keep) = (st.pinned(e), self.keep_alive_of(e));
                // (when it is unloaded: its keep-alive after its last request, once it is idle; none for a pinned model, one with no end, or one in use)
                let unload_in = keep.filter(|_| !self.stays(&st, e) && e.in_flight == 0).map(|k| k.saturating_sub(idle));
                serde_json::json!({
                    "name": e.spec.name, "model": e.spec.arg, "loaded_secs": now.duration_since(e.started).as_secs(), "idle_secs": idle.as_secs(),
                    "in_flight": e.in_flight, "requests": e.requests, "gpu_bytes": st.footprints.get(&e.spec.arg),
                    "pinned": pinned, "keep_alive_secs": keep.filter(|_| !pinned).map(|k| k.as_secs()),
                    "unload_in_secs": unload_in.map(|d| d.as_secs()),
                    "expires_at": unload_in.map(|d| crate::server::rfc3339(now_secs() + d.as_secs())),
                    "gpu_pressure": asked.get(&e.spec.arg).and_then(|a| a.clone().ok().flatten()),
                    "answering": asked.get(&e.spec.arg).is_some_and(|a| a.is_ok()),
                    "context_reduced": e.reduced.map(|(from, to)| serde_json::json!({"from": from, "to": to})),
                })
            })
            .collect();
        serde_json::json!({
            "service": "glyd", "version": env!("CARGO_PKG_VERSION"), "port": port, "up_secs": self.started.elapsed().as_secs(),
            "keep_alive_secs": self.limits().0.map(|k| k.as_secs()), "max_loaded": self.limits().1, "gpu_free_bytes": self.probe.free_bytes(), "models": models,
            "sleep_memory_bytes": self.sleep_budget,
            "wakes": st.wakes, "wake_secs_total": st.wake_secs, "last_wake_secs": st.wake_last,
            "sleeping": st.sleeping.iter().map(|s| serde_json::json!({
                "name": s.name, "model": s.key, "bytes": s.bytes, "asleep_secs": now.duration_since(s.since).as_secs(),
                "locked": s.files.iter().all(crate::os::HeldFile::locked),
            })).collect::<Vec<_>>(),
        })
        .to_string()
    }

    /// Each loaded model's name and the key it is loaded under.
    fn loaded_as(&self) -> Vec<(String, String)> {
        self.lock().entries.iter().map(|e| (e.spec.name.clone(), e.spec.arg.clone())).collect()
    }

    fn loaded_keys(&self) -> Vec<String> {
        self.lock().entries.iter().map(|e| e.spec.arg.clone()).collect()
    }

    pub fn loaded(&self) -> Vec<String> {
        self.lock().entries.iter().map(|e| e.spec.name.clone()).collect()
    }

    /// The models that sleep and what they hold of the computer's memory, the budget they sleep within, and their wakes (how many, the seconds
    /// they took in all, the last one's): the service's metrics.
    pub fn sleep_figures(&self) -> SleepFigures {
        let st = self.lock();
        SleepFigures {
            sleeping: st.sleeping.len(),
            bytes: st.sleeping.iter().map(|s| s.bytes).sum(),
            budget: self.sleep_budget,
            wakes: st.wakes,
            wake_secs: st.wake_secs,
            wake_last: st.wake_last,
        }
    }

    /// A request's word to unload the model with this key now (`keep_alive: 0` and no prompt): Some(true) where it was unloaded, Some(false) where it stays (a
    /// pinned model, or one in use, which then goes when its last request is done), None where it is not loaded.
    pub fn unload_now(&self, key: &str) -> Option<bool> {
        let gone = {
            let mut st = self.lock();
            let i = st.entries.iter().position(|e| e.spec.arg == key)?;
            if st.pinned(&st.entries[i]) {
                return Some(false);
            }
            if st.entries[i].in_flight > 0 {
                st.entries[i].keep = Some(Some(Duration::ZERO));
                return Some(false);
            }
            st.entries.remove(i)
        };
        self.stop_all(vec![gone], "unloaded", serde_json::json!({"reason": "keep_alive"}));
        self.changed.notify_all();
        Some(true)
    }

    /// The model with this key put to sleep now (`glyd service sleep MODEL`, `POST /v1/glyd/sleep`): its server ends, the GPU is free and its files
    /// are held in the computer's memory, as when it goes for being idle. Ok(true) where it sleeps now, Ok(false) where it slept already. Err, in
    /// words: the service has no memory to sleep in, the model is not loaded, it is pinned or in use, or its files do not fit the budget.
    pub fn sleep_now(&self, key: &str) -> std::result::Result<bool, (u16, String)> {
        if self.sleep_budget == 0 {
            return Err((409, "models do not sleep here: the service was started without --sleep-memory GIB".to_string()));
        }
        let gone = {
            let mut st = self.lock();
            if st.sleeping.iter().any(|s| s.key == key) {
                return Ok(false);
            }
            let Some(i) = st.entries.iter().position(|e| e.spec.arg == key) else {
                return Err((404, "the model is not loaded: a model sleeps from loaded (glyd ps shows what is)".to_string()));
            };
            if st.pinned(&st.entries[i]) {
                return Err((409, "the model is pinned: glyd service unpin lets it go".to_string()));
            }
            if st.entries[i].in_flight > 0 {
                return Err((409, format!("the model is in use ({} requests): it sleeps when they are done and it is asked again", st.entries[i].in_flight)));
            }
            st.entries.remove(i)
        };
        self.stop_all(vec![gone], "unloaded", serde_json::json!({"reason": "sleep"}));
        self.changed.notify_all();
        match self.lock().sleeping.iter().any(|s| s.key == key) {
            true => Ok(true),
            false => Err((507, "the model is unloaded, and does not sleep: its files do not fit --sleep-memory, or could not be held".to_string())),
        }
    }

    /// `GET /api/ps` as Ollama's API has it: each loaded model with its own expiry (`expires_at`, when it is unloaded if no request comes; for a pinned model, or
    /// one with no end, the far time Ollama writes for no end), its memory where it is known (`size_vram`), and whether it is pinned (`pinned`, Glyd's own).
    pub fn ollama_ps(&self) -> String {
        /// Ollama's longest keep-alive, in seconds: what it writes for one with no end.
        const NO_END: u64 = 9_223_372_036;
        let st = self.lock();
        let now = Instant::now();
        let models: Vec<serde_json::Value> = st
            .entries
            .iter()
            .map(|e| {
                let pinned = st.pinned(e);
                let left = self.keep_alive_of(e).filter(|_| !self.stays(&st, e)).map(|k| {
                    if e.in_flight > 0 {
                        k
                    } else {
                        k.saturating_sub(now.duration_since(e.last_used))
                    }
                });
                let size = st.footprints.get(&e.spec.arg).copied().unwrap_or(0);
                serde_json::json!({
                    "name": e.spec.name, "model": e.spec.name, "size": size, "digest": "",
                    "details": {"parent_model": "", "format": "glyd", "family": "", "families": null, "parameter_size": "", "quantization_level": ""},
                    "expires_at": crate::server::rfc3339(now_secs() + left.map_or(NO_END, |d| d.as_secs())), "size_vram": size, "pinned": pinned,
                })
            })
            .collect();
        serde_json::json!({ "models": models }).to_string()
    }
}

/// What the model's server on `port` says of GPU memory other programs took while it serves (`/v1/glyd/info`'s `memory.pressure`); None where it does not answer
/// soon or says nothing of it.
fn model_pressure(port: u16) -> Result<Option<serde_json::Value>, ()> {
    let mut s = proved_child(port).map_err(|_| ())?;
    let a = s.peer_addr().map_err(|_| ())?;
    let (code, body) =
        send_on(&mut s, a, "GET", "/v1/glyd/info", None, api_key().as_deref(), None, Instant::now() + Duration::from_millis(500)).map_err(|_| ())?;
    let v: serde_json::Value = serde_json::from_str(&body).ok().filter(|_| code == 200).ok_or(())?;
    Ok(Some(v["memory"]["pressure"].clone()).filter(|p| p.is_object()))
}

/// How long the service's status waits for its model servers' answers, all of them asked at once (`glyd ps` waits 3 s for the status).
const MODEL_ASK: Duration = Duration::from_millis(1500);

/// `ask` of each `(key, port)` run side by side, a thread each, and the answers that came within `within`: Err(()) for a server that failed or did not answer
/// by then (its thread ends by its own deadline). One server that hangs holds no other's answer, and the whole is bounded by `within`.
fn ask_side_by_side<T: Send + 'static>(
    ports: Vec<(String, u16)>,
    within: Duration,
    ask: fn(u16) -> Result<T, ()>,
) -> std::collections::HashMap<String, Result<T, ()>> {
    let until = Instant::now() + within;
    let (tx, rx) = std::sync::mpsc::channel();
    let mut out: std::collections::HashMap<String, Result<T, ()>> = ports.iter().map(|(k, _)| (k.clone(), Err(()))).collect();
    let mut waiting = 0;
    for (key, port) in ports {
        let tx = tx.clone();
        if std::thread::Builder::new().name("glyd-ps-ask".into()).spawn(move || drop(tx.send((key, ask(port))))).is_ok() {
            waiting += 1;
        }
    }
    drop(tx);
    while waiting > 0 {
        match rx.recv_timeout(until.saturating_duration_since(Instant::now())) {
            Ok((key, r)) => {
                out.insert(key, r);
                waiting -= 1;
            }
            Err(_) => break,
        }
    }
    out
}

/// A request's `keep_alive` (Ollama's field, in any request that names a model): how long its model stays loaded when idle from this request on. A time as a
/// string (`"10m"`, `"1h30m"`, `"90s"`; `"-1"`, `"never"` or any negative: no end; `"0"`: unloaded when the request is done) or a number of seconds (negative: no
/// end); none, the model's own (`Keep::Own`). Err in words for what is not a time.
pub fn keep_of(body: &[u8]) -> Result<Keep, String> {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    match v.get("keep_alive") {
        None | Some(serde_json::Value::Null) => Ok(Keep::Own),
        Some(serde_json::Value::Number(n)) => match n.as_f64() {
            Some(x) if x < 0.0 => Ok(Keep::For(None)),
            Some(x) if x.is_finite() => Ok(Keep::For(Some(Duration::from_secs_f64(x)))),
            _ => Err(format!("keep_alive {n}: not a time")),
        },
        Some(serde_json::Value::String(t)) if t.trim().starts_with('-') => Ok(Keep::For(None)),
        Some(serde_json::Value::String(t)) => parse_duration(t).map(Keep::For).map_err(|e| format!("keep_alive {e}")),
        Some(other) => Err(format!("keep_alive {other}: a time as a string (\"5m\") or a number of seconds")),
    }
}

/// Whether an Ollama request has no prompt (`/api/chat` with no messages, `/api/generate` with no prompt and no suffix, or empty ones): it loads its model, or with `keep_alive: 0`
/// unloads it, and runs nothing.
fn no_prompt(path: &str, body: &[u8]) -> bool {
    let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    match path {
        "/api/chat" => v.get("messages").and_then(|m| m.as_array()).is_some_and(|m| m.is_empty()),
        // (an empty suffix is none: the Ollama CLI's `ollama stop` and `ollama rm` send `"suffix": ""` with the keep-alive of 0)
        "/api/generate" => ["prompt", "suffix"].into_iter().all(|k| v.get(k).and_then(|p| p.as_str()).is_none_or(str::is_empty)),
        _ => false,
    }
}

// ---- HTTP --------------------------------------------------------------------------------------------------------------------------------------------------------

/// A connection the service answers: its socket, or the TLS stream over it where the service serves TLS (`--tls-cert`; the handshake is made as the
/// request is first read, within the time of its head).
pub(crate) enum Stream {
    Plain(TcpStream),
    #[cfg(not(target_arch = "wasm32"))]
    Tls(Box<crate::server::tls::Blocking>),
}

impl Stream {
    /// The socket under it.
    fn tcp(&self) -> &TcpStream {
        match self {
            Stream::Plain(s) => s,
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tls(t) => t.sock(),
        }
    }

    fn peer_addr(&self) -> std::io::Result<SocketAddr> {
        self.tcp().peer_addr()
    }

    fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.tcp().local_addr()
    }

    fn set_write_timeout(&self, d: Option<Duration>) -> std::io::Result<()> {
        self.tcp().set_write_timeout(d)
    }

    /// Whether it came over TLS (the page's own origin is then `https://`).
    fn is_tls(&self) -> bool {
        !matches!(self, Stream::Plain(_))
    }

    /// A read within `until`, the whole of it: one socket read given what is left (`server::read_until_deadline`), or over TLS each of the socket's reads the
    /// read makes given what is left then (`tls::Blocking::read_until`), so that a client that spaces its bytes cannot hold the connection past `until`.
    fn read_until(&mut self, until: Instant, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Plain(s) => crate::server::read_until_deadline(s, until, buf),
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tls(t) => t.read_until(Some(until), buf),
        }
    }
}

impl crate::conn::Conn for Stream {
    fn gone(&self) -> bool {
        self.tcp().gone()
    }
}

impl Read for Stream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Plain(s) => s.read(buf),
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tls(t) => t.read(buf),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::Plain(s) => s.write(buf),
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tls(t) => t.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::Plain(s) => s.flush(),
            #[cfg(not(target_arch = "wasm32"))]
            Stream::Tls(t) => t.flush(),
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // (TLS's close goes out before the socket's: a client reads the end of an answer that has no length as an end, not as a cut)
        #[cfg(not(target_arch = "wasm32"))]
        if let Stream::Tls(t) = self {
            t.close();
        }
    }
}

struct Request {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// The cache scope it was put into (`scope_check`).
    scope: Option<[u8; 32]>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }

    /// The header `name` where it came once; one that came twice is none.
    fn once(&self, name: &str) -> Option<&str> {
        let mut all = self.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(name));
        all.next().filter(|_| all.next().is_none()).map(|(_, v)| v.as_str())
    }
}

/// Whether a request's head (without its blank line) is lines ended by CRLF, none holding another CR, LF or NUL, and no header line folded onto the last
/// (beginning with a space or a tab).
fn head_ok(head: &[u8]) -> bool {
    let (mut rest, mut first) = (head, true);
    loop {
        let (line, next) = match rest.windows(2).position(|w| w == b"\r\n") {
            Some(p) => (&rest[..p], Some(&rest[p + 2..])),
            None => (rest, None),
        };
        if line.iter().any(|&b| matches!(b, b'\r' | b'\n' | 0)) || (!first && matches!(line.first(), Some(b' ' | b'\t'))) {
            return false;
        }
        first = false;
        match next {
            Some(n) => rest = n,
            None => return true,
        }
    }
}

/// A request read from `s`: its head (capped), and its body by Content-Length or in chunks (capped).
fn read_request(s: &mut Stream, times: &crate::server::Times) -> Result<Request, (u16, String)> {
    // (the head within its time (HEAD_TIMEOUT) and the body within its time (BODY_TIMEOUT) after it, each the whole: a client that sends a byte a minute, in plain or
    // over TLS, does not hold the connection; a write waits WRITE_TIMEOUT)
    s.set_write_timeout(Some(crate::server::WRITE_TIMEOUT)).ok();
    let head_until = std::time::Instant::now() + times.head;
    let mut buf = Vec::new();
    let mut byte = [0u8; 4096];
    let end = loop {
        if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break p;
        }
        if buf.len() > MAX_HEAD {
            return Err((431, "the request's head is too long".into()));
        }
        match s.read_until(head_until, &mut byte) {
            Ok(0) => return Err((400, "the connection closed before the request was whole".into())),
            Ok(n) => buf.extend_from_slice(&byte[..n]),
            Err(e) => return Err(crate::server::read_failure(&e)),
        }
    };
    // (a CR, LF or NUL inside the request line or a header line, or a line folded onto the last, is refused: passed on, a bare LF would be a header line of
    // its own at the model's server, one the service drops or sets itself, #1130)
    if !head_ok(&buf[..end]) {
        return Err((400, "a CR, LF or NUL inside the request line or a header, or a header line folded onto the last, is not taken".into()));
    }
    let head = String::from_utf8_lossy(&buf[..end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or("").split(' ');
    let (method, path) = (first.next().unwrap_or("").to_string(), first.next().unwrap_or("").to_string());
    let version = first.next().unwrap_or("");
    if method.is_empty() || !path.starts_with('/') {
        return Err((400, "not an HTTP request".into()));
    }
    let headers: Vec<(String, String)> = lines.filter_map(|l| l.split_once(':').map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))).collect();
    let mut req = Request { method, path, headers, body: Vec::new(), scope: None };
    // (as the model's server reads it: `chunked`, once and alone, with no Content-Length beside it, in HTTP/1.1; what is passed on has a length)
    let codings: Vec<&str> = req.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("transfer-encoding")).map(|(_, v)| v.as_str()).collect();
    if !codings.is_empty()
        && (codings.len() > 1 || !codings[0].eq_ignore_ascii_case("chunked") || version != "HTTP/1.1" || req.header("content-length").is_some())
    {
        return Err((400, "of a request's Transfer-Encoding only `chunked` is taken, said once, in HTTP/1.1 and with no Content-Length".into()));
    }
    let chunked = !codings.is_empty();
    let len: usize = req.header("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
    // (curl sends this for a body over a kilobyte and waits a second for the answer)
    if req.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) && (len > 0 || chunked) {
        let _ = s.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
    }
    if len > MAX_BODY {
        return Err((413, format!("the request body is over {} MB", MAX_BODY >> 20)));
    }
    let mut body = buf[end + 4..].to_vec();
    let body_until = std::time::Instant::now() + times.body;
    let mut chunks = chunked.then(crate::server::chunked::Chunked::new);
    loop {
        // (a body in chunks is put together as it comes, `body` holding what is not read of it)
        let whole = match chunks.as_mut() {
            Some(c) => c.take(&mut body, &mut req.body, MAX_BODY)?,
            None => body.len() >= len,
        };
        if whole {
            break;
        }
        let n = s.read_until(body_until, &mut byte).map_err(|e| crate::server::read_failure(&e))?;
        if n == 0 {
            return Err((400, "the connection closed before the body was whole".into()));
        }
        body.extend_from_slice(&byte[..n]);
    }
    if !chunked {
        body.truncate(len);
        req.body = body;
    }
    Ok(req)
}

fn reason(code: u16) -> &'static str {
    match code {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        409 => "Conflict",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        421 => "Misdirected Request",
        422 => "Unprocessable Content",
        431 => "Request Header Fields Too Large",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        507 => "Insufficient Storage",
        _ => "Error",
    }
}

/// An error as Ollama's API says one (`{"error": "..."}`): the answer to its own routes (`error_for`).
fn ollama_error(s: &mut Stream, code: u16, why: &str) {
    respond(s, code, "application/json; charset=utf-8", &serde_json::json!({ "error": why }).to_string());
}

/// An error in the shape of the API `path` is: Ollama's `{"error": "..."}` for its own routes (`/api/...`), which its clients read, OpenAI's for the rest.
fn error_for(s: &mut Stream, path: &str, code: u16, why: &str) {
    if path.starts_with("/api/") {
        ollama_error(s, code, why);
    } else {
        error(s, code, why);
    }
}

thread_local! {
    /// The id of the request this thread answers (a connection's thread: the service answers one request a connection), which its answer carries.
    static ANSWER_ID: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
    /// The CORS lines of the answer to the request this thread answers (`server::cors_headers`): none but for a page the user let in, or the service's own.
    static ANSWER_CORS: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// The status of the service's own answer to it, once that has begun. None: the answer is a model's server's.
    static ANSWERED: std::cell::Cell<Option<u16>> = const { std::cell::Cell::new(None) };
    /// The port of this computer that its connection came to: the service's, or the one it listens on besides (`--ollama-port`).
    static CAME_TO: std::cell::Cell<Option<u16>> = const { std::cell::Cell::new(None) };
}

/// The access line of one request that the service answers itself (`--access-log`), written when the answer has ended: a model's server writes the line of one that was passed to it,
/// with its tokens.
struct AccessLine {
    peer: Option<std::net::IpAddr>,
    method: String,
    path: String,
    id: String,
    began: Instant,
}

impl Drop for AccessLine {
    fn drop(&mut self) {
        if let Some(code) = ANSWERED.with(std::cell::Cell::take) {
            eprintln!("{}", crate::server::access_line(self.peer, &self.method, &self.path, Some(code), self.began.elapsed(), &self.id, None));
        }
    }
}

/// The id the request this thread answers is known by (`X-Request-Id`): the client's where it is one to echo (`server::request_id_of`), else the service's own,
/// `svc-` and 128 random bits (#1130: the model's server names the request's reply after it, `chatcmpl-svc-...`, and a reply's id is not to be guessed by
/// another caller); the same is passed to the model's server, which echoes it, and every answer of the service's own carries it.
fn answer_id(client: Option<&str>) -> String {
    ANSWER_ID.with(|a| {
        let mut a = a.borrow_mut();
        if let Some(id) = client.and_then(crate::server::request_id_of) {
            *a = Some(id);
        }
        a.get_or_insert_with(|| format!("svc-{}", random_hex(16))).clone()
    })
}

/// The header line of the id an answer of the service's own carries.
fn id_line() -> String {
    format!("X-Request-Id: {}\r\n", answer_id(None))
}

/// The header lines every answer of the service's own carries: its id, and the CORS lines of the page that asked.
fn own_lines() -> String {
    ANSWERED.with(|a| a.set(a.get().or(Some(200))));
    format!("{}{}", id_line(), ANSWER_CORS.with(|c| c.borrow().clone()))
}

fn respond(s: &mut Stream, code: u16, ctype: &str, body: &str) {
    respond_kept(s, code, ctype, body, false)
}

/// `respond`, the connection kept for another request where `kept`.
fn respond_kept(s: &mut Stream, code: u16, ctype: &str, body: &str, kept: bool) {
    // (a 503 is the service's refusal of a request it has no room for now: a client and a load balancer try again, #578)
    let retry = if code == 503 { "Retry-After: 1\r\n" } else { "" };
    let head = format!(
        "HTTP/1.1 {code} {}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n{retry}{}Connection: {}\r\n\r\n",
        reason(code),
        body.len(),
        own_lines(),
        if kept { "keep-alive" } else { "close" }
    );
    ANSWERED.with(|a| a.set(Some(code)));
    let _ = write_both(s, &head, body.as_bytes());
    let _ = s.flush();
}

/// An OpenAI-style error answer.
fn error(s: &mut Stream, code: u16, why: &str) {
    let kind = match code {
        401 => "authentication_error",
        404 => "invalid_request_error",
        503 => "service_unavailable",
        _ => "invalid_request_error",
    };
    respond(s, code, "application/json", &serde_json::json!({"error": {"message": why, "type": kind, "code": code}}).to_string());
}

/// A GET to `addr` (the answer read to its end): (status, body).
pub fn get(addr: impl ToSocketAddrs, path: &str, key: Option<&str>, timeout: Duration) -> Result<(u16, String), String> {
    send(addr, "GET", path, None, key, timeout)
}

/// One request and its whole answer (the service and its workers close the connection after one).
pub fn send(addr: impl ToSocketAddrs, method: &str, path: &str, body: Option<&str>, key: Option<&str>, timeout: Duration) -> Result<(u16, String), String> {
    send_as(addr, method, path, body, key, None, timeout)
}

/// `send`, with a control request's authorization (`control_auth`) in a header. `timeout` bounds the connection and the whole answer, which is read to
/// at most `ANSWER_MOST` bytes.
pub fn send_as(
    addr: impl ToSocketAddrs,
    method: &str,
    path: &str,
    body: Option<&str>,
    key: Option<&str>,
    auth: Option<&str>,
    timeout: Duration,
) -> Result<(u16, String), String> {
    let a: SocketAddr = addr.to_socket_addrs().map_err(|e| e.to_string())?.next().ok_or("no address")?;
    let mut s = TcpStream::connect_timeout(&a, timeout).map_err(|e| e.to_string())?;
    at_once(&s);
    send_on(&mut s, a, method, path, body, key, auth, Instant::now() + timeout)
}

/// One request on `s` (connected to `a`) and its whole answer before `until`, of at most `ANSWER_MOST` bytes (#1295: a listener that sends a byte at a
/// time, or without end, is cut, not waited on or read into memory).
#[allow(clippy::too_many_arguments)]
pub(crate) fn send_on(
    s: &mut TcpStream,
    a: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
    key: Option<&str>,
    auth: Option<&str>,
    until: Instant,
) -> Result<(u16, String), String> {
    s.set_write_timeout(Some(until.saturating_duration_since(Instant::now()).max(Duration::from_millis(1)))).ok();
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {a}\r\nConnection: close\r\n");
    if let Some(k) = key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    if let Some(x) = auth {
        req.push_str(&format!("X-Glyd-Auth: {x}\r\n"));
    }
    match body {
        Some(b) => req.push_str(&format!("Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len())),
        None => req.push_str("\r\n"),
    }
    s.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
    read_answer(s, until, ANSWER_MOST).map(|(code, body, _)| (code, body))
}

/// Where the service's models are kept, and the Hub a pull fetches from.
pub struct Store {
    /// The Hub's cache (`hub::hub_cache`): what `glyd pull` fetched, and a pull over HTTP fetches into.
    pub cache: PathBuf,
    /// The engine's packed copies (`store::packed_root`), which a delete takes out with their model.
    pub packed: PathBuf,
    /// The Hub a pull asks (the environment's, whose cache is `cache`; a test's made-up one). Err: why there is none (HF_HUB_OFFLINE).
    pub hub: Box<dyn Fn() -> Result<crate::hub::Hub, String> + Send + Sync>,
    /// What `glyd fit` says of a model (`MODEL[:LEVEL]`) on this computer, said before a pull fetches it (`fit_here`; a test's made-up one).
    pub fit: Box<dyn Fn(&str) -> Fit + Send + Sync>,
}

impl Store {
    /// The store of this account: the Hub's cache, the engine's packed copies, the Hub the environment names, `glyd fit` of this computer.
    pub fn of_env() -> Store {
        Store {
            cache: crate::hub::hub_cache(),
            packed: store::packed_root(),
            hub: Box::new(|| {
                if let Some(by) = crate::net::offline() {
                    Err(format!("the service is offline ({by}): it fetches nothing"))
                } else {
                    Ok(crate::hub::Hub::from_env())
                }
            }),
            fit: Box::new(fit_here),
        }
    }
}

/// What `glyd fit` says of a model on this computer, before a pull fetches it: the level `glyd run` would load and its context, or why nothing loads, or
/// why it could not be told (`fits` None). A pull goes on whatever it says.
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub fits: Option<bool>,
    pub level: Option<String>,
    pub context: Option<usize>,
    /// The line a pull says first: `glyd fit`'s verdict in words.
    pub said: String,
}

impl Fit {
    /// The first line of a pull's progress: Ollama's clients show `status`; `glyd.fit` has the verdict's fields.
    fn line(&self) -> serde_json::Value {
        serde_json::json!({"status": self.said, "glyd": {"fit": {"fits": self.fits, "level": self.level, "context": self.context}}})
    }
}

/// `glyd fit MODEL` on this computer (`plan::planned`, the plan `glyd run` loads): the level chosen, or the refusal `run` would give. The pull of the model
/// is not refused for it. The look at the GPUs it takes holds a context on each, let go after it: the service runs nothing on a GPU itself, and a model
/// it unloads gives all of the GPU's memory back (it kept 186 MiB of an L4's after the first pull).
pub fn fit_here(model: &str) -> Fit {
    let a = Args::from(["fit".to_string(), model.to_string()]);
    let planned = crate::plan::planned(&a);
    crate::dev::Dev::release_looks();
    match planned {
        Ok(p) => match (&p.refusal, &p.plan.chosen) {
            (None, Some(c)) => Fit {
                fits: Some(true),
                level: Some(c.level.to_string()),
                context: Some(c.context),
                said: format!("glyd fit: {} loads on this machine at {}, {} tokens of context", p.name, c.level, c.context),
            },
            (r, _) => {
                let why = r.as_ref().map_or_else(|| "nothing fits this machine".to_string(), |r| r.what.clone());
                Fit { fits: Some(false), level: None, context: None, said: format!("glyd fit: {} does not load on this machine: {why}", p.name) }
            }
        },
        Err(r) => Fit { fits: None, level: None, context: None, said: format!("glyd fit: could not tell for {model}: {}", r.what) },
    }
}

/// What the operator allows of a request that manages the models (#563): the store it works on, whether a pull may fetch from the Hub (`--allow-pull`), and
/// whether such a request may come from an address that is not this computer's own (`--allow-remote-manage`). It carries the account's secret either way.
pub struct Admin {
    pub store: Store,
    pub allow_pull: bool,
    pub remote: bool,
    /// `--allow-unsigned-local`: Ollama's own management routes (`/api/pull`, `DELETE /api/delete`, `/api/create`, `/api/copy`) are taken without the
    /// account's secret from this computer's own address, as Ollama takes them (its clients cannot sign). From another address the secret is needed still.
    pub unsigned_local: bool,
}

/// Ollama's own routes that manage the models: the ones an unmodified Ollama client sends (`ollama pull`, `rm`, `create`, `cp`).
fn ollama_manage_route(method: &str, path: &str) -> bool {
    matches!((method, path), ("POST", "/api/pull" | "/api/create" | "/api/copy") | ("DELETE", "/api/delete"))
}

/// Whether a request that manages the models may go without the account's secret: `--allow-unsigned-local` given, one of Ollama's own routes, from this
/// computer's own address (`peer`), and no `X-Glyd-Auth` sent (a signature that is sent is checked).
fn unsigned_ok(unsigned_local: bool, method: &str, path: &str, peer: Option<std::net::IpAddr>, signed: bool) -> bool {
    unsigned_local && !signed && ollama_manage_route(method, path) && peer.is_some_and(|ip| ip.to_canonical().is_loopback())
}

/// What the operator lets be seen of the requests.
struct Said {
    /// A line for each that the service answers itself (`--access-log`).
    access: bool,
    /// `/metrics` without the key (`--metrics-no-auth`).
    metrics: bool,
}

/// What the proxy knows about itself.
struct Server {
    /// Set once at the start. None: neither.
    said: std::sync::OnceLock<Said>,
    pool: Pool,
    manifest: Manifest,
    /// The models downloaded (the Hub's cache; a test's are given).
    local: Box<dyn Fn() -> Vec<models::Local> + Send + Sync>,
    key: Option<String>,
    /// What the service has for its models: the config file's sections, under its own flags. Another once a setting was changed (`settings`).
    models: std::sync::RwLock<Arc<Models>>,
    /// Held while a setting is changed.
    saving: Mutex<()>,
    /// `glyd tune` at work for a screen (`trying`).
    trying: Mutex<Option<trying::Trying>>,
    health: Mutex<health::Health>,
    connecting: Mutex<connecting::Connecting>,
    /// This account's secret: what proves the service, and what a command to stop or unload carries.
    secret: String,
    local_only: bool,
    port: u16,
    stop: Arc<std::sync::atomic::AtomicBool>,
    /// Draining (SIGTERM) and the requests for a model in flight.
    life: Arc<crate::ops::Life>,
    /// The store and what the operator allows of a request that manages it.
    admin: Admin,
    /// The repos a pull or a delete works on now: another pull or delete of one is refused while it runs.
    busy: Mutex<HashSet<String>>,
    /// The times a connection is given: its TLS handshake, its request's head and body (`server::Times`; a test's are short).
    times: crate::server::Times,
    /// The connections answered at once, each on a thread, with a share for one address (`server::conns`).
    conns: Arc<crate::server::conns::Conns>,
    /// The windows of `glyd code` that hold the service open, where it is that command's own.
    windows: std::sync::OnceLock<Arc<crate::code::Windows>>,
}

/// Where a window of `glyd code` holds that command's service open (POST), and what is asked how many do (GET).
pub(crate) const WINDOW: &str = "/v1/glyd/window";

mod connecting;
pub(crate) mod for_agents;
mod health;
mod holdings;
mod settings;
mod trying;
pub(crate) use settings::PATH as SETTINGS;

/// Whether a request is one that manages the models or the service (#563): a pull, a delete, a load, an unload, a pin, a stop. It carries the account's secret, and
/// comes from this computer's own address unless the operator allowed others.
fn manage_route(method: &str, path: &str) -> bool {
    matches!(
        (method, path),
        (
            "POST",
            "/v1/glyd/unload"
                | "/v1/glyd/shutdown"
                | "/v1/glyd/pin"
                | "/v1/glyd/sleep"
                | "/v1/glyd/wake"
                | "/v1/glyd/load"
                | "/v1/glyd/pull"
                | "/v1/glyd/delete"
                | WINDOW
                | SETTINGS
                | "/api/pull"
                | "/api/create"
                | "/api/copy"
        ) | ("DELETE", "/api/delete")
    )
}

/// Why the service answers `path`, another server's route, 501 (`server::not_here`); and those that put a server to sleep or wake it, which a model's own
/// server has (`server::sleep`): the service holds several models, and sleeps one by its name.
fn not_served(path: &str) -> Option<&'static str> {
    crate::server::not_here(path).or_else(|| {
        crate::server::sleep_of_others(path).then_some(
            "the service puts a model to sleep by its name: POST /v1/glyd/sleep and /v1/glyd/wake with {\"model\": NAME}, or glyd service sleep NAME (docs/service.md)",
        )
    })
}

/// The request with another body (a variant's defaults written into it).
fn with_body(req: &Request, body: Vec<u8>) -> Request {
    Request { method: req.method.clone(), path: req.path.clone(), headers: req.headers.clone(), body, scope: req.scope }
}

/// Why a request that manages the models is refused for where it comes from (`peer`, its address where it is known): an address that is not this computer's own,
/// unless the operator allowed that (`remote`). None: it goes on to the check of the secret.
pub fn manage_refusal(peer: Option<std::net::IpAddr>, remote: bool) -> Option<String> {
    if remote || peer.is_some_and(|ip| ip.to_canonical().is_loopback()) {
        return None;
    }
    Some(format!(
        "a request that pulls, deletes, loads or unloads a model is taken from this computer's own address only{}: the service was not started with --allow-remote-manage",
        peer.map_or(String::new(), |ip| format!(", not from {ip}"))
    ))
}

/// A model a pull or a delete names, as the store has it: its Hub repo and the level it names, from a short name (`qwen3.5:9b:linnet`) or a Hub id
/// (`Qwen/Qwen3.5-9B:linnet`). Never a path: a name that is neither is refused. Err: (status, why).
pub fn hub_model(name: &str, manifest: &Manifest) -> Result<(String, Option<String>), (u16, String)> {
    let bad = || (400u16, format!("{name}: a model by its name (qwen3.5:9b) or its Hub id (ORG/NAME), never a path"));
    if name.is_empty() {
        return Err((400, "\"model\": a model's name (qwen3.5:9b) or Hub id (ORG/NAME)".into()));
    }
    // (a path is refused before any lookup: a word with a separator other than one `/`, or one that starts as a path does)
    if name.contains('\\') || name.starts_with(['/', '.', '~']) || name.contains("..") {
        return Err(bad());
    }
    let (repo, level) = match models::resolve(name, manifest) {
        Ok(Some(r)) => (r.repo, r.level),
        Ok(None) => {
            let (repo, tag) = crate::levels::split_tag(name);
            (repo.to_string(), tag)
        }
        Err(e) => return Err((404, e)),
    };
    let part_ok = |p: &str| !p.starts_with(['.', '-']);
    if !store::looks_like_repo(&repo) || !repo.split('/').all(part_ok) {
        return Err(bad());
    }
    if let Some(l) = &level {
        if crate::levels::by_name(l).is_none() {
            return Err((400, format!("{name}: :{l} is not a level. The levels: {}", crate::levels::names_now().join(", "))));
        }
    }
    Ok((repo, level))
}

/// Whether the client on `s` has closed the connection: a look at what it sent past its request, which finds its end where it left and nothing yet where it
/// waits (a request that came after the pull's, on the same connection, is not read: the service closes each connection after its answer).
fn client_left(s: &mut Stream) -> bool {
    let tcp = s.tcp();
    if tcp.set_nonblocking(true).is_err() {
        return false;
    }
    let left = match tcp.peek(&mut [0u8; 1]) {
        Ok(0) => true,
        // (over TLS what came may be the client's close_notify: TLS reads it, and a close is an end)
        #[cfg(not(target_arch = "wasm32"))]
        Ok(_) if matches!(s, Stream::Tls(_)) => {
            let mut one = [0u8; 1];
            match s.read(&mut one) {
                Ok(0) => true,
                Ok(_) => false,
                Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
            }
        }
        Ok(_) => false,
        Err(e) => !matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted),
    };
    let _ = s.tcp().set_nonblocking(false);
    left
}

/// The name a downloaded model is listed by (`/v1/models`, `/api/tags`): its manifest name, with its level where it is not penguin, else its repo.
pub(crate) fn local_id(l: &models::Local) -> String {
    l.name.clone().map(|n| if l.level == "penguin" { n } else { format!("{n}:{}", l.level) }).unwrap_or_else(|| l.repo.clone())
}

/// The names of the service's list: of each downloaded model, and of each loaded one (`loaded`: its name and its key) that is none of these. One loaded at a level
/// that was packed here is such a one: its name with the level, since the name alone is the download's. (`key_of`: the key a name is loaded under.)
fn listed(local: &[models::Local], loaded: &[(String, String)], key_of: &dyn Fn(&str) -> Option<String>) -> Vec<String> {
    let mut ids: Vec<String> = Vec::new();
    for id in local.iter().filter(|l| l.part.is_none()).map(local_id) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    for (name, key) in loaded {
        let is = |id: &str| key_of(id).is_some_and(|k| k == model_key(key));
        if ids.iter().any(|id| is(id)) {
            continue;
        }
        let at_level = crate::levels::split_tag(model_key(key)).1.map(|l| format!("{name}:{l}")).filter(|id| is(id));
        let id = at_level.unwrap_or_else(|| name.clone());
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    ids
}

/// The license a downloaded model's card states, as the listings give it (`License::json`: `name` null where the card states none); null where no card
/// of it is here (#243).
fn local_license(l: &models::Local) -> serde_json::Value {
    l.license.as_ref().map_or(serde_json::Value::Null, |x| x.json(&l.repo, &crate::hub::Address::of_the_environment()))
}

/// A line of a pull's progress, as Ollama's clients read one: a status, and for a file its digest, its size and the bytes of it that are here.
fn progress_line(status: &str, file: Option<(&crate::hub::Entry, u64)>) -> serde_json::Value {
    let mut v = serde_json::json!({ "status": status });
    if let Some((e, done)) = file {
        v["digest"] = serde_json::Value::from(e.sha256.as_ref().map_or_else(|| format!("git:{}", e.blob), |s| format!("sha256:{s}")));
        v["total"] = e.size.into();
        v["completed"] = done.min(e.size).into();
    }
    v
}

/// What a pull fetches: the repo (a lossy level's pre-packed repo where the Hub has one, else the model's own, as `glyd pull` takes them), its files and the Hub.
#[allow(clippy::type_complexity)]
pub(crate) fn pull_plan<S: crate::hub::Answers>(
    hub_of: &dyn Fn() -> Result<crate::hub::Hub<S>, String>,
    repo: &str,
    level: Option<&str>,
) -> Result<(crate::hub::Hub<S>, crate::hub::Remote<S>, Vec<crate::hub::Entry<S>>, bool), (u16, String)> {
    // (a gated model the token cannot reach is refused 403, in words that say how to get access: #243)
    let said = |r: crate::ui::Refusal| {
        let code = match r.code {
            3 => 422,
            _ if store::is_gated(&r) => 403,
            _ => 502,
        };
        (code, if r.fix.is_empty() { r.what } else { format!("{}. {}", r.what, r.fix) })
    };
    let lossy = level.and_then(crate::levels::by_name).filter(|l| l.layout.is_some());
    if let Some(l) = lossy {
        let packed = crate::levels::packed_repo(repo, l.name);
        if let Some((hub, remote, wanted)) = store::packed_plan_on(hub_of().map_err(|e| (503, e))?, &packed, l.name).map_err(said)? {
            return Ok((hub, remote, wanted, true));
        }
    }
    // (the model's own weights: a lossy level is packed from them by the first run, as `glyd pull` leaves it)
    let (hub, remote, wanted) = store::plan_on(hub_of().map_err(|e| (503, e))?, repo, true).map_err(said)?;
    let config = hub.text(repo, &remote.commit, "config.json").map_err(|e| match e {
        crate::hub::HubError::Denied(_) => said(store::refused(&hub, repo, Some(&remote))),
        e => (502, format!("cannot read {repo}'s config.json from the Hugging Face Hub ({e})")),
    })?;
    let name = crate::levels::short_name(repo);
    let c = crate::cli::with_files_of(&config, crate::cli::model_config_of(&config, &name).map_err(said)?, repo, &|| crate::sizes::Table::of(&hub, &remote));
    // (a family of the dynamic route runs its release as it is; any other is held to what the engine runs, and to bf16 weights, before anything is downloaded)
    if crate::dynamic::split::family_in(&c).is_none() {
        crate::cli::supported_in(&name, &c).map_err(said)?;
        let weights: u64 = wanted.iter().filter(|e| e.path.ends_with(".safetensors")).map(|e| e.size).sum();
        let parsed = || serde_json::from_str(&config).ok();
        if let Some(r) = store::dtypes_refused(repo, weights, &remote.dtypes, remote.files.iter().any(|e| e.path == "glyd.json"), parsed) {
            return Err(said(r));
        }
    }
    Ok((hub, remote, wanted, false))
}

const PAGE: &str = "<!doctype html><meta charset=utf-8><title>glyd</title><body style=\"font:16px system-ui;max-width:40em;margin:3em auto\"><h1>glyd</h1><p>The service is up. It loads a model when a request names one and unloads it when it is idle.</p><p><a href=\"/chat\">Chat with a model</a></p><p>Models: <a href=\"/v1/models\">/v1/models</a> &middot; what is loaded: <a href=\"/v1/glyd/service\">/v1/glyd/service</a>. Download one with <code>glyd pull qwen3</code>.</p>";

/// A query value as it was typed: `%2F` and `%3A` (a model's name has a slash, and a level's tag a colon) and the other percent escapes read back.
fn unescape(v: &str) -> String {
    let (b, mut out, mut i) = (v.as_bytes(), Vec::with_capacity(v.len()), 0);
    while i < b.len() {
        let hex = (b[i] == b'%').then(|| v.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())).flatten();
        match hex {
            Some(c) => {
                out.push(c);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The `model` of a request body (JSON).
fn model_of(body: &[u8]) -> Option<String> {
    serde_json::from_slice::<serde_json::Value>(body).ok()?.get("model")?.as_str().map(str::to_string)
}

/// A body's `name` (Ollama's earlier field for the model of `/api/show`, `/api/pull` and `/api/delete`), where it has one that is not empty.
fn name_of(body: &[u8]) -> Option<String> {
    serde_json::from_slice::<serde_json::Value>(body).ok()?.get("name")?.as_str().filter(|n| !n.is_empty()).map(str::to_string)
}

/// The model a pull, a delete or a create names: its `model`, else its `name` (the Ollama CLI sends `{"model": "", "name": NAME}`); empty where neither.
fn asked_name(body: &[u8]) -> String {
    model_of(body).filter(|m| !m.is_empty()).or_else(|| name_of(body)).unwrap_or_default()
}

/// `Pool::sleep_figures`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SleepFigures {
    pub sleeping: usize,
    pub bytes: u64,
    pub budget: u64,
    pub wakes: u64,
    pub wake_secs: f64,
    pub wake_last: Option<f64>,
}

impl SleepFigures {
    /// The figures as Prometheus text: the models asleep and the memory that holds them, the budget, the wakes counted and their seconds (a summary's
    /// `_count` and `_sum`: the mean wake is one over the other), and the last wake's seconds once there was one.
    pub fn metrics(&self) -> String {
        let one = |name: &str, help: &str, value: String| format!("# HELP {name} {help}\n# TYPE {name} gauge\n{name} {value}\n");
        let mut o = String::new();
        o.push_str(&one(
            "glyd_service_models_sleeping",
            "Models that sleep: unloaded from the GPU, their weights held in the computer's memory.",
            self.sleeping.to_string(),
        ));
        o.push_str(&one("glyd_service_sleep_bytes", "Bytes of the computer's memory that hold the sleeping models' weights.", self.bytes.to_string()));
        o.push_str(&one(
            "glyd_service_sleep_memory_bytes",
            "The memory models may sleep in (--sleep-memory); 0: models do not sleep.",
            self.budget.to_string(),
        ));
        o.push_str(
            "# HELP glyd_service_wake_seconds The loads of models that slept: how many and the seconds they took.\n# TYPE glyd_service_wake_seconds summary\n",
        );
        o.push_str(&format!("glyd_service_wake_seconds_count {}\nglyd_service_wake_seconds_sum {}\n", self.wakes, self.wake_secs));
        if let Some(last) = self.wake_last {
            o.push_str(&one("glyd_service_last_wake_seconds", "The seconds the last load of a model that slept took.", last.to_string()));
        }
        o
    }
}

impl Server {
    /// The service's metrics: its own state (what is loaded, draining, the requests in flight and refused); a model's tokens and latencies are on that model's own server.
    fn metrics(&self) -> String {
        let mut o = crate::ops::render(&crate::ops::State { model: "", ready: true, life: &self.life, engine: false });
        o.push_str(&format!(
            "# HELP glyd_service_models_loaded Models the service holds loaded now.\n# TYPE glyd_service_models_loaded gauge\nglyd_service_models_loaded {}\n",
            self.pool.loaded().len()
        ));
        o.push_str(&self.pool.sleep_figures().metrics());
        o
    }

    /// The settings of the models as they are now.
    fn models(&self) -> Arc<Models> {
        self.models.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Whether a control request carries the MAC of this account's secret, for this port, this request and a time within a minute.
    fn control_ok(&self, req: &Request, path: &str) -> bool {
        mac_ok(&self.secret, self.here(), &req.method, path, &req.body, req.header("x-glyd-auth"))
    }

    /// The port that the request this thread answers came to.
    fn here(&self) -> u16 {
        CAME_TO.with(std::cell::Cell::get).unwrap_or(self.port)
    }

    /// The bytes of the one download that `req` is, where the person said yes to it on Glyd Code's screen (`Screen::chosen`): of `/v1/glyd/pull` alone, and only as the account's
    /// secret has signed it.
    fn chosen(&self, req: &Request, path: &str) -> Option<u64> {
        if (req.method.as_str(), path) != ("POST", "/v1/glyd/pull") || !self.control_ok(req, path) {
            return None;
        }
        serde_json::from_slice::<serde_json::Value>(&req.body).ok()?["chosen"].as_u64()
    }

    fn models_json(&self) -> String {
        let local = (self.local)();
        let loaded = self.pool.loaded();
        // (each model's state: loaded, loading or unloaded, by the key the service loads it under; a variant's is its own server's, its base's where it has none)
        let status = |id: &str| match self.models().spec(id, &self.manifest, &local, &crate::config::ident) {
            Ok(sp) => self.pool.status(&sp.arg),
            Err(_) if loaded.iter().any(|n| n == id) => "loaded",
            Err(_) => "unloaded",
        };
        let key_of = |id: &str| self.models().spec(id, &self.manifest, &local, &crate::config::ident).ok().map(|s| s.arg);
        let ids = listed(&local, &self.pool.loaded_as(), &key_of);
        // (each downloaded model with the license its card states, #243: null where no card of it is here, or for a model that is not one of the store's)
        let license = |id: &str| local.iter().find(|l| local_id(l) == id).map_or(serde_json::Value::Null, local_license);
        // (the room for an answer that the person set for Glyd Code, which goes by it while it runs; null: none)
        let models = self.models();
        let room = |id: &str| models.file.value_of("reply-room", &models.whose(id, &self.manifest), &crate::config::ident).and_then(|n| n.parse::<u64>().ok());
        let mut data: Vec<serde_json::Value> = ids
            .iter()
            .map(|id| serde_json::json!({"id": id, "object": "model", "created": 0, "owned_by": "glyd", "status": status(id), "license": license(id), "reply_room": room(id)}))
            .collect();
        // (the variants, each marked as one, with the model it is over as its `parent`, as an adapter's is in vLLM's list)
        for v in self.variants() {
            data.push(serde_json::json!({"id": v.name, "object": "model", "created": 0, "owned_by": "glyd", "parent": v.from, "variant": true, "status": status(&v.name)}));
        }
        // (the config file's `default_model`, which a request that names none gets: said on its line, under whichever of its names the line has)
        if let Some(name) = &self.models().file.default_model {
            let arg = |n: &str| self.models().spec(n, &self.manifest, &local, &crate::config::ident).ok().map(|s| (s.arg, s.variant.map(|v| v.name)));
            let want = arg(name);
            if let Some(d) = data.iter_mut().find(|d| want.is_some() && d["id"].as_str().and_then(arg) == want) {
                d["default"] = true.into();
            }
        }
        serde_json::json!({"object": "list", "data": data}).to_string()
    }

    /// The variants the service has (none where it keeps none).
    fn variants(&self) -> Vec<crate::variant::Variant> {
        self.models().variants.as_deref().map_or(Vec::new(), |d| crate::variant::list_in(d, &self.manifest))
    }

    /// `GET /api/tags` as Ollama's API has it: the downloaded models by the names a request takes, and the variants, each with its base as `parent_model` and
    /// `variant` true.
    fn ollama_tags(&self) -> String {
        let entry = |name: &str, size: u64, parent: &str, variant: bool, license: serde_json::Value| {
            serde_json::json!({
                "name": name, "model": name, "modified_at": crate::server::rfc3339(now_secs()), "size": size, "digest": sha_hex(name.as_bytes()),
                "details": {"parent_model": parent, "format": "glyd", "family": "", "families": null, "parameter_size": "", "quantization_level": ""},
                "variant": variant, "license": license,
            })
        };
        let mut models: Vec<serde_json::Value> =
            (self.local)().iter().filter(|l| l.part.is_none()).map(|l| entry(&local_id(l), l.bytes, "", false, local_license(l))).collect();
        models.extend(self.variants().iter().map(|v| entry(&format!("{}:latest", v.name), 0, &v.from, true, serde_json::Value::Null)));
        serde_json::json!({ "models": models }).to_string()
    }

    /// `POST /api/create` (`{"model": NAME, "from": BASE, "system", "template", "parameters", "messages", "license"}`, or an older client's `modelfile`): the
    /// variant NAME kept, over a model that is downloaded. A field Glyd does not take is named in the refusal.
    fn create(&self, s: &mut Stream, req: &Request) {
        let Some(dir) = self.models().variants.clone() else { return ollama_error(s, 501, "this service keeps no variants") };
        let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
        let name = asked_name(&req.body);
        let made = crate::variant::from_create(&v).map_err(|e| (400, e)).and_then(|mut x| {
            x.name = name.clone();
            // (over a model that is here, as Ollama's create is: a request for the variant then loads it)
            let local = (self.local)();
            Models { variants: None, ..(*self.models()).clone() }.spec(&x.from, &self.manifest, &local, &crate::config::ident)?;
            crate::variant::save_in(&dir, &x, &self.manifest).map_err(|e| (400, e))?;
            Ok(x)
        });
        match made {
            Ok(x) => {
                self.pool.events.emit("created", &x.name, &x.from, serde_json::json!({}));
                let lines = if v.get("stream").and_then(|b| b.as_bool()) == Some(false) {
                    "{\"status\":\"success\"}".to_string()
                } else {
                    format!("{}\n{{\"status\":\"success\"}}\n", serde_json::json!({ "status": format!("the variant {} over {}", x.name, x.from) }))
                };
                respond(s, 200, "application/json", &lines);
            }
            Err((code, why)) => ollama_error(s, code, &why),
        }
    }

    /// `POST /api/copy` (`{"source": A, "destination": B}`): `variant::copy_in`, a copy of a variant or a variant over a model with nothing of its own.
    fn copy(&self, s: &mut Stream, req: &Request) {
        let Some(dir) = self.models().variants.clone() else { return ollama_error(s, 501, "this service keeps no variants") };
        let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
        let (Some(src), Some(dst)) = (v["source"].as_str(), v["destination"].as_str()) else {
            return ollama_error(s, 400, "source and destination are required");
        };
        if self.variant_or_local(src).is_none() {
            return ollama_error(s, 404, &format!("model '{src}' not found"));
        }
        match crate::variant::copy_in(&dir, src, dst, &self.manifest) {
            Ok(x) => {
                self.pool.events.emit("created", &x.name, &x.from, serde_json::json!({}));
                respond(s, 200, "application/json", "{}");
            }
            Err(e) => ollama_error(s, 400, &e),
        }
    }

    /// The variant or the downloaded model a name stands for (None: neither).
    fn variant_or_local(&self, name: &str) -> Option<Spec> {
        self.models().spec(name, &self.manifest, &(self.local)(), &crate::config::ident).ok()
    }

    /// `POST /api/show` of a model that is not loaded, from its files (`ollama::show_of_files`): it is not loaded to be described. None: it is loaded, and says it itself, or its files do not
    /// say it.
    fn show_of_files(&self, spec: &Spec) -> Option<String> {
        if self.pool.is_loaded(&spec.arg) {
            return None;
        }
        let dir = model_dir(&crate::hub::hub_cache(), &store::packed_root(), spec)?;
        crate::server::ollama::show_of_files(spec.serve.as_deref().unwrap_or(&spec.arg), &dir)
    }

    /// `POST /api/show` of a variant: its base's answer, with the variant's Modelfile, its parameters, its system prompt and its base as `parent_model`.
    fn show_variant(&self, s: &mut Stream, spec: &Spec, v: &crate::variant::Variant, autoload: Option<bool>) {
        if let Some(said) = self.show_of_files(spec) {
            return shown_as(s, serde_json::from_str(&said).unwrap_or_default(), v);
        }
        let lease = match self.lease(spec, autoload, false) {
            Ok(l) => l,
            Err((code, why)) => return ollama_error(s, code, &why),
        };
        let asked = serde_json::json!({ "model": spec.serve.as_deref().unwrap_or(&spec.arg) }).to_string();
        let got = send_proved(
            ("127.0.0.1", lease.port),
            &self.secret,
            Role::Serve,
            "POST",
            "/api/show",
            Some(&asked),
            self.key.as_deref(),
            None,
            Duration::from_secs(60),
        )
        .map_err(|e| e.words("the model's server", lease.port));
        self.pool.release(lease);
        match got {
            Ok((200, body)) => shown_as(s, serde_json::from_str(&body).unwrap_or_default(), v),
            Ok((code, body)) => respond(s, code, "application/json", &body),
            Err(e) => ollama_error(s, 503, &e),
        }
    }

    /// The repos a pull or a delete works on, taken for it: false (and none taken) where another pull or delete works on one of them now.
    fn claim(&self, repos: &[String]) -> bool {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        if repos.iter().any(|r| busy.contains(r)) {
            return false;
        }
        busy.extend(repos.iter().cloned());
        true
    }

    /// `claim` for the pull that `s` asks for, which waits for one that is ending: a person stops a download and goes on with it at once, and the service sees that the first one's client
    /// left with its next look only. Another that goes on refuses this one, after that while.
    fn claim_soon(&self, repos: &[String], s: &mut Stream) -> bool {
        let until = Instant::now() + Duration::from_secs(15);
        while !self.claim(repos) {
            if Instant::now() >= until || client_left(s) {
                return false;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        true
    }

    fn unclaim(&self, repos: &[String]) {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        for r in repos {
            busy.remove(r);
        }
    }

    /// `GET /v1/glyd/events`: the service's state as it is now (event `status`: what `/v1/glyd/service` says), then each event as it happens (`Events`), as
    /// server-sent events (`data: {...}`), until the watcher leaves; a comment line every `WATCH_BEAT` finds one that left.
    fn watch(&self, s: &mut Stream) {
        let Some(rx) = self.pool.events.watch() else { return error(s, 503, &format!("{MAX_WATCHERS} watchers follow the events already")) };
        let mut now: serde_json::Value = serde_json::from_str(&self.pool.status_json(self.port)).unwrap_or_default();
        now["event"] = "status".into();
        let send = |s: &mut Stream, t: &str| s.write_all(t.as_bytes()).and_then(|_| s.flush()).is_ok();
        let head = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n{}Connection: close\r\n\r\n",
            own_lines()
        );
        if !send(s, &head) || !send(s, &format!("data: {now}\n\n")) {
            return;
        }
        loop {
            let text = match rx.recv_timeout(WATCH_BEAT) {
                Ok(line) => format!("data: {line}\n\n"),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => ": beat\n\n".to_string(),
                Err(_) => return,
            };
            if self.stop.load(std::sync::atomic::Ordering::SeqCst) || !send(s, &text) {
                return;
            }
        }
    }

    /// `POST /api/pull` and `/v1/glyd/pull` (`{"model": NAME, "stream": true}`): the model fetched from the Hub into the store, its size and the disk's room said
    /// before a byte of it is fetched, then each file's progress as Ollama's clients read it (`digest`, `total`, `completed`), as JSON lines ending in
    /// `{"status": "success"}` or `{"error": ...}` (one object where `stream` is false). A file that is here already is not fetched again, and one that a pull
    /// that was cut off left in part goes on from where it stopped. A client that leaves stops the pull, as Ollama's does (an `ollama pull` stopped with Ctrl-C):
    /// what it fetched stays for the next. The events say it too (`pulling`, `pulled`, `pull_failed`, `pull_cancelled`).
    fn pull(&self, s: &mut Stream, req: &Request, ollama: bool) {
        let fail = |s: &mut Stream, code: u16, why: &str| if ollama { ollama_error(s, code, why) } else { error(s, code, why) };
        let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
        let name = asked_name(&req.body);
        let stream = v.get("stream").and_then(|x| x.as_bool()) != Some(false);
        let (repo, level) = match hub_model(&name, &self.manifest) {
            Ok(x) => x,
            Err((code, why)) => return fail(s, code, &why),
        };
        // (what `glyd fit` says of it here, said first and not a refusal: the level that will load, or that nothing does; asked before anything is held, a
        // streamed pull's alone)
        let fit = stream.then(|| (self.admin.store.fit)(&level.as_ref().map_or_else(|| repo.clone(), |l| format!("{repo}:{l}"))));
        // (no delete of any copy of the model while it is pulled, nor a second pull of it)
        let claimed = models::repos_of(&repo, None).unwrap_or_else(|_| vec![repo.clone()]);
        if !self.claim_soon(&claimed, s) {
            return fail(s, 409, &format!("{name} is being downloaded or deleted right now. Try again once that's done."));
        }
        let mut alive = !stream
            || s
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\n{}Connection: close\r\n\r\n",
                        own_lines()
                    )
                    .as_bytes(),
                )
                .is_ok();
        // (a client that left stops the pull, as Ollama's does: seen as each line of progress is said, by the write where the pull streams and by the
        // connection's end where it does not; what it fetched is kept, and the next pull goes on from it)
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(!alive));
        let mut say = |s: &mut Stream, line: serde_json::Value| {
            if stream && alive {
                alive = s.write_all(format!("{line}\n").as_bytes()).and_then(|_| s.flush()).is_ok();
            }
            if !alive || client_left(s) {
                stop.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        };
        if let Some(f) = &fit {
            say(s, f.line());
        }
        let most = self.chosen(req, if ollama { "/api/pull" } else { "/v1/glyd/pull" });
        let result = self.fetch(&name, &repo, level.as_deref(), most, &stop, &mut |line| say(s, line));
        self.unclaim(&claimed);
        if result.is_err() && stop.load(std::sync::atomic::Ordering::SeqCst) {
            self.pool.events.emit("pull_cancelled", &name, &repo, serde_json::json!({}));
            return;
        }
        match result {
            Ok((fetched, license)) => {
                self.pool.events.emit("pulled", &name, &fetched, serde_json::json!({ "license": license }));
                if stream {
                    say(s, progress_line("success", None));
                } else {
                    respond(s, 200, "application/json", &progress_line("success", None).to_string());
                }
            }
            Err((code, why)) => {
                self.pool.events.emit("pull_failed", &name, &repo, serde_json::json!({ "error": why }));
                if stream {
                    say(s, serde_json::json!({ "error": why }));
                } else {
                    fail(s, code, &why);
                }
            }
        }
    }

    /// A pull's work: `repo` at `level` planned (`pull_plan`), its size and the disk's room said and checked, its license as the Hub states it said (#243), then
    /// each file fetched with its progress said; the repo fetched, and its license as the answers give it (`License::json`). `most`: the bytes that the person was shown and said yes
    /// to; it is no larger download than that. Err: (status, why).
    fn fetch(
        &self,
        name: &str,
        repo: &str,
        level: Option<&str>,
        most: Option<u64>,
        stop: &Arc<std::sync::atomic::AtomicBool>,
        say: &mut dyn FnMut(serde_json::Value),
    ) -> Result<(String, serde_json::Value), (u16, String)> {
        say(progress_line("pulling manifest", None));
        let (hub, remote, wanted, packed) = pull_plan(&*self.admin.store.hub, repo, level)?;
        let hub = hub.stop_on(stop.clone());
        let license = remote.license.json(&remote.repo, &hub.address());
        let total: u64 = wanted.iter().map(|e| e.size).sum();
        let missing = hub.missing(&remote, &wanted);
        if let Some(shown) = most.filter(|&shown| missing > shown) {
            let [now, shown] = [missing, shown].map(crate::ui::gb);
            return Err((409, format!("{name} is a {now} download now, and you were shown {shown}. Look at it again, then say yes.")));
        }
        let free = crate::hub::disk_free(&store::existing_ancestor(hub.cache()));
        let gb = crate::ui::gb;
        let mut line = progress_line(
            &format!(
                "{}: {} in {} files, {} to download{}",
                remote.repo,
                gb(total),
                wanted.len(),
                gb(missing),
                free.map_or(String::new(), |f| format!(", {} free on the disk", gb(f)))
            ),
            None,
        );
        line["glyd"] = serde_json::json!({"repo": remote.repo, "level": level, "pre_packed": packed, "total": total, "missing": missing, "disk_free": free,
            "license": license, "gated": remote.gated});
        say(line);
        // (the license in one line, as `glyd pull` says it: an Ollama client shows the status)
        let mut said = progress_line(&crate::license::line(&remote.repo, &remote.license, &hub.address()), None);
        said["glyd"] = serde_json::json!({ "license": license });
        say(said);
        let ev = &self.pool.events;
        ev.emit("pulling", name, &remote.repo, serde_json::json!({"completed": total - missing, "total": total, "license": license}));
        if let Some(f) = free.filter(|&f| missing > 0 && f < missing + (1 << 30)) {
            return Err((
                507,
                format!(
                    "the disk holding {} has {} left, and the download needs {}: free up some space, or keep your models on another drive (HF_HOME)",
                    hub.cache().display(),
                    gb(f),
                    gb(missing)
                ),
            ));
        }
        let say = std::cell::RefCell::new(say);
        let mut before = 0u64;
        for e in &wanted {
            let one = std::slice::from_ref(e);
            let here = if hub.missing(&remote, one) == 0 { e.size } else { 0 };
            (say.borrow_mut())(progress_line(&format!("pulling {}", e.path), Some((e, here))));
            if here < e.size {
                let shown = |done: u64, _: u64| {
                    (say.borrow_mut())(progress_line(&format!("pulling {}", e.path), Some((e, done))));
                    ev.emit("pulling", name, &remote.repo, serde_json::json!({"file": e.path, "completed": before + done, "total": total}));
                };
                hub.fetch(&remote, one, &shown).map_err(|err| match err {
                    crate::hub::HubError::Denied(_) => {
                        let r = store::refused(&hub, &remote.repo, Some(&remote));
                        (403, format!("{}. {}", r.what, r.fix))
                    }
                    e @ (crate::hub::HubError::Network(_) | crate::hub::HubError::Busy(_)) => {
                        (502, format!("the download of {} stopped ({e}): start it again, and it picks up where it left off", remote.repo))
                    }
                    crate::hub::HubError::Other(m) => (500, m),
                })?;
                (say.borrow_mut())(progress_line(&format!("pulling {}", e.path), Some((e, e.size))));
            }
            before += e.size;
        }
        // (each large file was checked against the Hub's SHA-256 as it came in; the name points at the commit once every file is here)
        (say.borrow_mut())(progress_line("verifying sha256 digest", None));
        hub.pin(&remote).map_err(|e| (500, e.to_string()))?;
        (say.borrow_mut())(progress_line("writing manifest", None));
        Ok((remote.repo, license))
    }

    /// `DELETE /api/delete` and `POST /v1/glyd/delete` (`{"model": NAME}`): the model's files taken out of the store (`models::remove_in`: the Hub cache's
    /// directories of its repos and their packed copies, by the names the store knows them by, never a path the request gives). A model that is loaded and idle is
    /// unloaded first; one that is in use, being loaded, pulled or deleted is not removed (409), and none of its copies is loaded while its files go.
    fn delete(&self, s: &mut Stream, req: &Request, ollama: bool) {
        match self.removed(&asked_name(&req.body)) {
            // (Ollama's answer is a 200 with nothing to read; Glyd's says what went)
            Ok(_) if ollama => respond(s, 200, "application/json", "{}"),
            Ok(v) => respond(s, 200, "application/json", &v.to_string()),
            Err((code, why)) if ollama => ollama_error(s, code, &why),
            Err((code, why)) => error(s, code, &why),
        }
    }

    /// `delete` of the model `name`: what went. Err: the status and why not.
    fn removed(&self, name: &str) -> Result<serde_json::Value, (u16, String)> {
        // (a variant holds no weights: its file goes, and its base stays; a server of its own that is idle goes with it)
        if let Some(dir) = &self.models().variants {
            if let Some(x) = crate::variant::load_in(dir, name, &self.manifest) {
                self.pool.unload(Some(&x.name));
                crate::variant::remove_in(dir, name, &self.manifest);
                self.pool.events.emit("deleted", &x.name, &x.from, serde_json::json!({ "freed_bytes": 0 }));
                return Ok(serde_json::json!({"model": x.name, "removed": [], "freed_bytes": 0}));
            }
        }
        let (repo, level) = hub_model(name, &self.manifest)?;
        let repos = models::repos_of(&repo, level.as_deref()).map_err(|why| (400, why))?;
        if !self.claim(&repos) {
            return Err((409, format!("{name} is being downloaded or deleted right now. Try again once that's done.")));
        }
        if let Err(why) = self.pool.hold_out(&repos) {
            self.unclaim(&repos);
            return Err((409, why));
        }
        let arg = level.as_ref().map_or_else(|| repo.clone(), |l| format!("{repo}:{l}"));
        let result = models::remove_in(&arg, &self.manifest, &self.admin.store.cache, &self.admin.store.packed);
        self.pool.let_in(&repos);
        self.unclaim(&repos);
        let gone = result.map_err(|why| (404, why))?;
        let freed: u64 = gone.iter().map(|g| g.bytes).sum();
        self.pool.events.emit("deleted", name, &repo, serde_json::json!({ "freed_bytes": freed }));
        let removed: Vec<serde_json::Value> =
            gone.iter().map(|g| serde_json::json!({"repo": g.repo, "packed_copy": g.packed, "decoded_copy": g.decoded, "bytes": g.bytes})).collect();
        Ok(serde_json::json!({"model": name, "removed": removed, "freed_bytes": freed}))
    }

    /// `POST /abort_request` passed to every loaded model, and the requests they asked to end added up. An abort of every request (`all`) passed the service's
    /// checks of a request that manages it; each model is sent it with the account's secret for its own port, as `glyd serve` holds such a request.
    fn abort(&self, s: &mut Stream, req: &Request, all: bool) {
        let body = String::from_utf8_lossy(&req.body).into_owned();
        let mut n = 0;
        for name in self.pool.loaded() {
            let local = (self.local)();
            let Some(lease) = spec_of(&name, &self.manifest, &local).ok().and_then(|sp| self.pool.acquire(&sp).ok()) else { continue };
            let auth = all.then(|| control_auth(&self.secret, lease.port, "POST", "/abort_request", &body, now_secs()));
            let said = send_proved(
                ("127.0.0.1", lease.port),
                &self.secret,
                Role::Serve,
                "POST",
                "/abort_request",
                Some(&body),
                self.key.as_deref(),
                auth.as_deref(),
                Duration::from_secs(10),
            );
            self.pool.release(lease);
            match said {
                Ok((200, b)) => n += serde_json::from_str::<serde_json::Value>(&b).ok().and_then(|v| v["aborted"].as_u64()).unwrap_or(0),
                Ok((code, b)) if code < 500 => return respond(s, code, "application/json", &b),
                _ => {}
            }
        }
        respond(s, 200, "application/json", &serde_json::json!({"aborted": n}).to_string());
    }

    /// `req` passed to the model's server on `port` (`forward`), with the caller the service verified: the client's address (an IPv6 one by its prefix, as the
    /// shares count it) and the key it matched, signed with this account's secret for that port and this request's id (`caller_value`), so that the model's
    /// server keeps its shares for each caller and not one for all (#1130).
    fn pass(&self, s: &mut Stream, req: &Request, port: u16) {
        let key = self.key.as_ref().filter(|_| key_ok(&self.key, req.header("authorization"))).map(|k| crate::ops::key_id(k));
        let caller = s.peer_addr().ok().map(|a| caller_value(&self.secret, port, a.ip(), key, &answer_id(None), now_secs()));
        forward(s, req, port, caller.as_deref());
    }

    /// `pass` for a streamed chat of a model with replicas (#583): the reply is passed an event at a time, and where its replica ends before the reply
    /// does (its program died, or was ended at its drain time), another replica is asked to go on from the text sent so far, and its events follow on the
    /// same stream under the reply's id: no event twice and none missing. At most `MAX_RESENDS` times a request; a reply that cannot go on (it carried a
    /// tool call or reasoning text) ends as it did before. Greedy replies go on as one replica would have written them; a sampled one goes on from the
    /// same text with draws of its own. The lease that is held when it returns is given back.
    fn pass_continuing(&self, s: &mut Stream, req: &Request, spec: &Spec, body: &serde_json::Value, mut lease: Lease, autoload: Option<bool>) -> Lease {
        // (the replica is asked for the reply's token ids, which a continuation goes on from; the client sees them only if it asked)
        let (first, client_asked) = with_token_ids(body);
        let mut r = Relayed { strip: !client_asked, ..Relayed::default() };
        let mut resends = 0;
        // (tries of a replica that did not take the request at all: its program has just ended and the pool has not seen it yet)
        let mut refused = 0;
        let mut asked = first.to_string().into_bytes();
        let cors = ANSWER_CORS.with(|c| c.borrow().clone());
        loop {
            let key = self.key.as_ref().filter(|_| key_ok(&self.key, req.header("authorization"))).map(|k| crate::ops::key_id(k));
            let caller = s.peer_addr().ok().map(|a| caller_value(&self.secret, lease.port, a.ip(), key, &answer_id(None), now_secs()));
            let end = match send_up(&with_body(req, asked.clone()), lease.port, caller.as_deref()) {
                Ok(mut up) => {
                    // (the head is the first replica's, once)
                    let lines = if r.head_sent { String::new() } else { cors.clone() };
                    let end = relay_events(&mut up, &mut Lined { to: s, lines, line: Vec::new() }, &mut r, resends > 0);
                    let _ = up.shutdown(Shutdown::Both);
                    end
                }
                // (a replica that takes no connection sent nothing: the request goes to another, or to this one loaded again once the pool sees its
                // program has ended, without that counting as a resend; for a few seconds at most)
                Err(why) => {
                    refused += 1;
                    if refused > REFUSED_TRIES {
                        if !r.head_sent {
                            error(s, 503, why);
                        }
                        return lease;
                    }
                    std::thread::sleep(REFUSED_PAUSE);
                    match self.pool.acquire_asked(spec, autoload) {
                        Ok(next) => self.pool.release(std::mem::replace(&mut lease, next)),
                        Err((code, why)) => {
                            if !r.head_sent {
                                error(s, code, &why);
                            }
                            return lease;
                        }
                    }
                    continue;
                }
            };
            match end {
                RelayEnd::Whole | RelayEnd::ClientGone => return lease,
                RelayEnd::Other(bytes) => {
                    // (an answer that is no stream: the first replica's is the client's answer; a later one's ends the stream where it stood)
                    if !r.head_sent {
                        let _ = Lined { to: s, lines: cors, line: Vec::new() }.write_all(&bytes);
                    }
                    return lease;
                }
                RelayEnd::Lost => {}
            }
            // (a reply whose parts came without their tokens goes on from its text, where its request can: else it ends as it stood)
            if r.no_ids && !continues_by_text(body) {
                r.opaque = true;
            }
            if r.done || r.opaque || resends == MAX_RESENDS {
                if !r.head_sent {
                    error(s, 503, "the model's program is not answering");
                }
                return lease;
            }
            // (another replica, taken while the lost one is still held, so that the choice does not fall on it again)
            let next = match self.pool.acquire_asked(spec, autoload) {
                Ok(next) => next,
                Err((code, why)) => {
                    if !r.head_sent {
                        error(s, code, &why);
                    }
                    return lease;
                }
            };
            self.pool.release(std::mem::replace(&mut lease, next));
            resends += 1;
            self.pool.events.emit("continued", &spec.name, &spec.arg, serde_json::json!({"resend": resends, "events_sent": r.events}));
            // (a reply that had said how it ended lacks only its last lines: nothing more is written for it)
            // (a reply that had said how it ended lacks only its last lines: by its tokens, the stream's last line is written here and it is whole;
            // by its text, a token more is asked for, for the replica's own last lines)
            if r.finished && !r.no_ids {
                let done = "data: [DONE]\n\n";
                let _ = s.write_all(format!("{:x}\r\n{done}\r\n0\r\n\r\n", done.len()).as_bytes()).and_then(|()| s.flush());
                return lease;
            }
            let mut go_on = continuation(body, &r);
            if r.finished {
                go_on["max_tokens"] = 1.into();
            }
            asked = go_on.to_string().into_bytes();
        }
    }

    fn handle(&self, s: Stream) {
        self.handle_on(s, true)
    }

    /// One request on `s`; `first`: it is the connection's first, after which a challenge's answer may keep the connection for one request more (#1295).
    fn handle_on(&self, mut s: Stream, first: bool) {
        let peer = s.peer_addr().ok().map(|a| a.ip());
        let mut req = match read_request(&mut s, &self.times) {
            Ok(r) => r,
            Err((code, why)) => return error(&mut s, code, &why),
        };
        req.scope = scope_check(self.port, &req.method, &req.path, req.header("content-length").and_then(|n| n.parse().ok()), req.once(SCOPE_HEADER));
        // (the request's id: its answer carries it, and the model's server is given it)
        let id = answer_id(req.header("x-request-id"));
        ANSWERED.with(|a| a.set(None));
        CAME_TO.with(|c| c.set(s.local_addr().ok().map(|a| a.port())));
        let _line = self.said.get().is_some_and(|s| s.access).then(|| AccessLine {
            peer,
            method: req.method.clone(),
            path: req.path.split('?').next().unwrap_or_default().to_string(),
            id,
            began: Instant::now(),
        });
        let (origin, tls) = (req.header("origin").unwrap_or("").to_string(), s.is_tls());
        ANSWER_CORS.with(|c| *c.borrow_mut() = crate::server::cors_headers(self.local_only, self.here(), &origin, tls));
        let (path, query) = req.path.split_once('?').map_or((req.path.as_str(), ""), |(p, q)| (p, q));
        let path = path.to_string();
        // a name that DNS points at this computer, and another web page's script, are refused as `glyd serve` refuses them (an address the user chose with --host turns this off)
        if let Some((code, why)) = crate::server::refusal(req.header("host").unwrap_or(""), req.header("origin").unwrap_or(""), self.local_only, s.is_tls()) {
            return error_for(&mut s, &path, code, &why);
        }
        // (a browser's question before a page's request: answered as `glyd serve` answers it)
        if let Some(asked) = req.header("access-control-request-method").filter(|_| req.method == "OPTIONS" && !origin.is_empty()) {
            return crate::server::preflight(&mut s, self.local_only, self.here(), &origin, tls, asked, req.header("access-control-request-headers"));
        }
        // (the token endpoints under other servers' names are a model's own, as /v1's are: behind the key, and passed to the model the body names)
        let tokens = matches!(path.as_str(), "/tokenize" | "/detokenize" | "/apply-template");
        // (the description under other servers' names is a model's, as /v1/glyd/info is)
        let info = crate::server::INFO_PATHS.contains(&path.as_str());
        // (the routes outside /v1 that other servers' clients call: behind the key, as glyd serve has them)
        let other = crate::server::OTHER_GUARDED.contains(&path.as_str())
            || crate::server::RANK_PATHS.contains(&path.as_str())
            || path == crate::server::COHERE_EMBED
            || crate::server::POOLED_PATHS.contains(&path.as_str())
            || path == crate::server::GENERATE
            || not_served(&path).is_some();
        let is_api = path.starts_with("/v1/") || path.starts_with("/api/") || path == "/metrics" || path == "/props" || tokens || info || other;
        // (a program that watches the service reads its figures without the key where the operator said so: they hold no text of a request)
        let open = path == "/metrics" && self.said.get().is_some_and(|s| s.metrics);
        if is_api && !open && !key_ok(&self.key, req.header("authorization")) {
            // (in the words by which `glyd connect` knows a Glyd that has a key)
            return error_for(&mut s, &path, 401, &format!("an API key is needed: {} Authorization: Bearer KEY", crate::connect::KEY_REFUSAL));
        }
        // (pulling, deleting, loading and unloading a model, pinning one and stopping the service are this account's to do: from this computer's own address unless the
        // operator allowed others, a pull only where the operator turned pulls on, and each carrying the account's secret; another user of the computer who reaches the
        // port is refused)
        // (an abort with no request's id ends every model's requests: a request that manages the service)
        let abort_all = (req.method.as_str(), path.as_str()) == ("POST", "/abort_request") && crate::server::abort_of(&req.body).is_ok_and(|r| r.is_none());
        if manage_route(&req.method, &path) || abort_all {
            let ollama = path.starts_with("/api/");
            let say = |s: &mut Stream, why: &str| if ollama { ollama_error(s, 403, why) } else { error(s, 403, why) };
            // (the settings are changed from this computer, whatever else the operator allowed others)
            if let Some(why) = manage_refusal(peer, self.admin.remote && path != SETTINGS) {
                return say(&mut s, &why);
            }
            // (one that the person said yes to on Glyd Code's screen is theirs, as `glyd pull` in their terminal is)
            if matches!(path.as_str(), "/api/pull" | "/v1/glyd/pull") && !self.admin.allow_pull && self.chosen(&req, &path).is_none() {
                return say(
                    &mut s,
                    "pulling a model over HTTP is off: start the service with --allow-pull (GLYD_ALLOW_PULL=1, or allow_pull = true in the config file's [global]); a pull then carries the account's secret, as glyd stop does (docs/service.md). Or run glyd pull NAME on this computer",
                );
            }
            // (an Ollama client cannot sign: with --allow-unsigned-local its own routes are taken unsigned from this computer's own address, as Ollama takes
            // them; never from another address)
            let signed = req.header("x-glyd-auth").is_some();
            if !unsigned_ok(self.admin.unsigned_local, &req.method, &path, peer, signed) && !self.control_ok(&req, &path) {
                let why = if ollama_manage_route(&req.method, &path) && !signed {
                    "this is for the account that runs the service: a request that manages the models carries the account's secret in X-Glyd-Auth, as glyd stop does (docs/service.md). For an Ollama client (ollama pull, ollama rm) on this computer, which cannot send it, start the service with --allow-unsigned-local (GLYD_ALLOW_UNSIGNED_LOCAL=1, or allow_unsigned_local = true in the config file's [global])"
                } else {
                    "this is for the account that runs the service: glyd stop and glyd service stop carry its secret, and a request that manages the models carries it in X-Glyd-Auth (docs/service.md)"
                };
                return say(&mut s, why);
            }
        }
        match (req.method.as_str(), path.as_str()) {
            ("GET", "/health") => {
                // (a challenge is answered with the proof of the secret: `glyd ps`, `stop` and `run` ask before they send a key or a prompt)
                // (one code path with glyd serve's: for this computer's own address, the port named its own, over the address the connection reached)
                let local = s.local_addr().ok().map(|a| a.ip());
                let proof = proof_for(Role::Service, &self.secret, self.here(), query, peer, local, false);
                // (its connections: `full` where this one took the last place; past it a connection is answered 503 `too many connections`)
                let (open, most) = (self.conns.open(), self.conns.limits().open);
                let conns = serde_json::json!({"open": open, "most": most, "full": open >= most});
                let body = serde_json::json!({"status": "ok", "service": "glyd", "proof": proof, "connections": conns}).to_string();
                // (a challenge asked on a connection to be kept, from this computer's own address: the request it proves the service for goes on the same
                // connection (#1295), so nothing can take the port between the check and the request; one request more, then the connection ends)
                let kept = first
                    && proof.is_some()
                    && peer.is_some_and(|ip| ip.to_canonical().is_loopback())
                    && req.header("connection").is_some_and(|v| v.eq_ignore_ascii_case("keep-alive"));
                respond_kept(&mut s, 200, "application/json", &body, kept);
                if kept {
                    return self.handle_on(s, false);
                }
            }
            // (SageMaker's health check: the service is up, as /health says)
            ("GET" | "POST", "/ping") => respond(&mut s, 200, "application/json", "{\"status\":\"ok\",\"service\":\"glyd\"}"),
            // (vLLM's count of the requests being answered: the service's own, every model's)
            ("GET", "/load") => respond(&mut s, 200, "application/json", &format!("{{\"server_load\":{}}}", self.life.inflight())),
            ("POST", "/abort_request") => self.abort(&mut s, &req, abort_all),
            ("GET", "/") => respond(&mut s, 200, "text/html; charset=utf-8", PAGE),
            // (the chat page of glyd serve, which asks /v1/models what there is to choose from: the default model first, else one that is loaded)
            ("GET" | "HEAD", "/chat") => {
                let page = crate::server::page_for(req.header("host").unwrap_or(""), crate::server::over_ssh());
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{}Connection: close\r\n\r\n",
                    page.len(),
                    crate::server::PAGE_HEADERS
                );
                let _ = write_both(&mut s, &head, if req.method == "GET" { page.as_bytes() } else { b"" });
                let _ = s.flush();
            }
            // (the chat page's letters)
            ("GET", p) if crate::server::font(p).is_some() => {
                let _ = s.write_all(&crate::server::response_bytes(200, "font/woff2", "", crate::server::font(p).unwrap_or_default()));
                let _ = s.flush();
            }
            // (Ollama's clients ask HEAD / first, whether a server is up: `ollama pull` and `ollama rm` stop on anything but a 200)
            ("HEAD", "/") => respond(&mut s, 200, "text/html; charset=utf-8", ""),
            // (the build's version, with no key: the service's own, which is the build of every model it starts)
            ("GET", "/version") => respond(&mut s, 200, "application/json", &crate::server::version_json()),
            // (ready: the service takes requests, it loads a model when one asks; not while it drains)
            ("GET" | "HEAD", "/ready") if self.life.leaving() => respond(&mut s, 503, "application/json", "{\"status\":\"draining\"}"),
            ("GET" | "HEAD", "/ready") => respond(&mut s, 200, "application/json", "{\"status\":\"ready\"}"),
            // (KServe's v2 protocol: live, ready as /ready (a false is 400, as the protocol has it), the server's metadata)
            ("GET", "/v2/health/live") => respond(&mut s, 200, "text/plain; charset=utf-8", ""),
            ("GET", "/v2/health/ready") => respond(&mut s, if self.life.leaving() { 400 } else { 200 }, "text/plain; charset=utf-8", ""),
            ("GET", "/v2") => respond(&mut s, 200, "application/json", &crate::server::kserve_metadata()),
            ("GET", "/metrics") => respond(&mut s, 200, crate::ops::CONTENT_TYPE, &self.metrics()),
            ("GET", "/v1/models") => respond(&mut s, 200, "application/json", &self.models_json()),
            ("GET", "/v1/glyd/service") => respond(&mut s, 200, "application/json", &self.pool.status_json(self.port)),
            ("GET", "/v1/glyd/events") => self.watch(&mut s),
            ("GET" | "HEAD", "/api/tags") => respond(&mut s, 200, "application/json", &self.ollama_tags()),
            // (the server's version, as glyd serve answers it: Ollama's clients ask it to tell an Ollama server, `ollama --version` and Open WebUI among them)
            ("GET" | "HEAD", "/api/version") => respond(&mut s, 200, "application/json", &crate::server::ollama_version_json()),
            ("POST", "/api/create") => self.create(&mut s, &req),
            ("POST", "/api/copy") => self.copy(&mut s, &req),
            ("POST", "/api/pull" | "/v1/glyd/pull") => self.pull(&mut s, &req, path == "/api/pull"),
            ("DELETE", "/api/delete") | ("POST", "/v1/glyd/delete") => self.delete(&mut s, &req, path == "/api/delete"),
            ("POST", "/v1/glyd/sleep") => {
                // (a loaded model put to sleep now: `glyd service sleep MODEL`)
                let local = (self.local)();
                let spec = match self.models().spec(&model_of(&req.body).unwrap_or_default(), &self.manifest, &local, &crate::config::ident) {
                    Ok(sp) => sp,
                    Err((code, why)) => return error(&mut s, code, &why),
                };
                match self.pool.sleep_now(&spec.arg) {
                    Ok(now) => {
                        let body = serde_json::json!({"name": spec.name, "model": spec.arg, "sleeping": true, "was_asleep": !now});
                        respond(&mut s, 200, "application/json", &body.to_string());
                    }
                    Err((code, why)) => error(&mut s, code, &why),
                }
            }
            ("POST", "/v1/glyd/load" | "/v1/glyd/wake") => {
                // (a model loaded now, the answer when it is ready: the load `glyd stop`'s unload is the other half of; a model that sleeps is woken so)
                let keep = match keep_of(&req.body) {
                    Ok(k) => k,
                    Err(why) => return error(&mut s, 400, &why),
                };
                let local = (self.local)();
                let spec = match self.models().spec(&model_of(&req.body).unwrap_or_default(), &self.manifest, &local, &crate::config::ident) {
                    Ok(sp) => sp,
                    Err((code, why)) => return error(&mut s, code, &why),
                };
                let (t0, slept) = (Instant::now(), self.pool.status(&spec.arg) == "sleeping");
                let body = serde_json::from_slice::<serde_json::Value>(&req.body).unwrap_or_default();
                let window = from_a_window(&req) || body["window"] == true;
                if let Some(n) = body["at_least"].as_u64().filter(|n| *n > 0) {
                    self.longer_for_a_project(&spec, n as usize);
                }
                match self.lease(&spec, Some(true), window) {
                    Ok(lease) => {
                        self.pool.release_with(lease, keep);
                        let body = serde_json::json!({"name": spec.name, "model": spec.arg, "loaded": true, "secs": t0.elapsed().as_secs_f64(), "slept": slept,
                                "left_out": self.pool.left_out(&spec.arg).iter().map(LeftOut::words).collect::<Vec<_>>()});
                        respond(&mut s, 200, "application/json", &body.to_string());
                    }
                    Err((code, why)) => error(&mut s, code, &why),
                }
            }
            ("POST", "/v1/glyd/unload") => {
                let which = model_of(&req.body);
                let alt = serde_json::from_slice::<serde_json::Value>(&req.body).ok().and_then(|v| v.get("name")?.as_str().map(str::to_string));
                let all = serde_json::from_slice::<serde_json::Value>(&req.body).ok().and_then(|v| v.get("all")?.as_bool()).unwrap_or(false);
                if which.is_none() && !all {
                    return error(&mut s, 400, "\"model\": a loaded model's name, or \"all\": true");
                }
                let n = if all {
                    self.pool.unload(None)
                } else {
                    self.pool.unload(which.as_deref()) + alt.filter(|a| Some(a) != which.as_ref()).map_or(0, |a| self.pool.unload(Some(&a)))
                };
                respond(&mut s, 200, "application/json", &serde_json::json!({"unloaded": n}).to_string());
            }
            ("POST", "/v1/glyd/shutdown") => {
                respond(&mut s, 200, "application/json", "{\"stopping\":true}");
                self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            // (the background service: a window holds the models it works on, and no more than that)
            ("POST", WINDOW) if self.windows.get().is_none() => self.held_by_a_window(&mut s),
            (method @ ("GET" | "POST"), WINDOW) => match self.windows.get() {
                None => error(&mut s, 404, "this service is not one that glyd code started"),
                Some(w) if method == "GET" => respond(&mut s, 200, "application/json", &w.json().to_string()),
                Some(w) if !w.joined() => error(&mut s, 503, "the last window of glyd code has closed, and this service ends"),
                Some(w) => {
                    respond_kept(&mut s, 200, "application/json", "{\"held\":true}", true);
                    until_closed(&mut s);
                    w.left();
                }
            },
            ("POST", SETTINGS) => self.settings(&mut s, &req.body),
            ("POST", "/v1/glyd/pin") => {
                // (a model pinned, or unpinned, while the service runs: `glyd service pin MODEL`, `glyd service unpin MODEL`)
                let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
                let (Some(name), Some(on)) = (v.get("model").and_then(|m| m.as_str()), v.get("pin").and_then(|p| p.as_bool())) else {
                    return error(&mut s, 400, "\"model\": a downloaded model's name, and \"pin\": true or false");
                };
                let local = (self.local)();
                match self.models().spec(name, &self.manifest, &local, &crate::config::ident) {
                    Ok(sp) => {
                        self.pool.pin(&sp.arg, on);
                        let body = serde_json::json!({"model": sp.name, "pinned": on, "loaded": self.pool.is_loaded(&sp.arg)});
                        respond(&mut s, 200, "application/json", &body.to_string());
                    }
                    Err((code, why)) => error(&mut s, code, &why),
                }
            }
            // (another server's route that Glyd has not: what to use instead, before a model is loaded for it)
            (_, p) if not_served(p).is_some() => error_for(&mut s, p, 501, not_served(p).unwrap_or("")),
            // (what Ollama's clients ask of the service itself: the models loaded, each with its own expiry)
            ("GET" | "HEAD", "/api/ps") => respond(&mut s, 200, "application/json", &self.pool.ollama_ps()),
            ("POST", p)
                if (p.starts_with("/v1/") && (!p.starts_with("/v1/responses/") || crate::server::renders(p)))
                    || p.starts_with("/api/")
                    || tokens
                    || crate::server::RANK_PATHS.contains(&p)
                    || p == crate::server::COHERE_EMBED
                    || crate::server::POOLED_PATHS.contains(&p)
                    || p == crate::server::GENERATE
                    || matches!(p, "/invocations" | "/chat_tokenize" | "/parse_function_call" | "/separate_reasoning") =>
            {
                // (a request for a model is in flight until its answer ends, and is not taken while the service drains)
                crate::ops::request(p);
                let Some(_inflight) = self.life.enter() else {
                    crate::ops::refused_for(503, "draining");
                    return error_for(&mut s, p, 503, "the service is shutting down: it takes no new requests");
                };
                // (how long the model stays loaded from this request on: its `keep_alive`, else the model's own)
                let keep = match keep_of(&req.body) {
                    Ok(k) => k,
                    Err(why) => return error_for(&mut s, p, 400, &why),
                };
                // (`/api/show` names its model as `model`, or as `name`, the field Ollama's earlier clients send: `glyd serve` reads both)
                let name = model_of(&req.body).filter(|m| !m.is_empty()).or_else(|| (p == "/api/show").then(|| name_of(&req.body)).flatten());
                // (a transcription's form names it in its field `model`)
                let name = name.or_else(|| {
                    let of = || crate::server::speech::model_of(req.header("content-type").unwrap_or(""), &req.body);
                    crate::server::speech::PATHS.contains(&p).then(of).flatten().filter(|m| !m.is_empty())
                });
                // (a request that names none is the default model's, where the config file has one)
                let name = name.or_else(|| self.models().file.default_model.clone()).unwrap_or_default();
                let local = (self.local)();
                let spec = match self.models().spec(&name, &self.manifest, &local, &crate::config::ident) {
                    Ok(sp) => sp,
                    Err((code, why)) => return error_for(&mut s, p, code, &why),
                };
                // (no prompt and a keep-alive of 0: Ollama's word to unload the model, which is not loaded for it; a pinned model stays)
                if keep == Keep::For(Some(Duration::ZERO)) && no_prompt(p, &req.body) {
                    let reason = if self.pool.unload_now(&spec.arg) == Some(false) { "load" } else { "unload" };
                    let mut line =
                        serde_json::json!({"model": spec.name, "created_at": crate::server::rfc3339(now_secs()), "done": true, "done_reason": reason});
                    match p {
                        "/api/chat" => line["message"] = serde_json::json!({"role": "assistant", "content": ""}),
                        _ => line["response"] = serde_json::json!(""),
                    }
                    return respond(&mut s, 200, "application/json", &line.to_string());
                }
                // (a variant: what Ollama's show says of it is its own; a request for it has its defaults written in where it says nothing itself)
                if let (Some(v), "/api/show") = (&spec.variant, p) {
                    return self.show_variant(&mut s, &spec, v, autoload_of(query));
                }
                if let Some(said) = (p == "/api/show").then(|| self.show_of_files(&spec)).flatten() {
                    return respond(&mut s, 200, "application/json", &said);
                }
                match self.lease(&spec, autoload_of(query), from_a_window(&req)) {
                    Ok(mut lease) => {
                        let sent = match &spec.variant {
                            Some(v) => with_body(&req, v.apply(p, &req.body)),
                            None => with_body(&req, req.body.clone()),
                        };
                        // (#583: a streamed chat of a model with replicas goes on from another where its replica ends before the reply)
                        let chat = (spec.own.replicas > 1 && p == "/v1/chat/completions")
                            .then(|| serde_json::from_slice::<serde_json::Value>(&sent.body).ok())
                            .flatten()
                            .filter(continues);
                        match chat {
                            Some(body) => lease = self.pass_continuing(&mut s, &sent, &spec, &body, lease, autoload_of(query)),
                            None => self.pass(&mut s, &sent, lease.port),
                        }
                        self.pool.release_with(lease, keep);
                    }
                    Err((code, why)) => error_for(&mut s, p, code, &why),
                }
            }
            (m, p)
                if (m == "GET" && (p.starts_with("/v1/") || p == "/props" || info || matches!(p, "/health_generate" | "/tokenizer_info")))
                    || (matches!(m, "DELETE" | "POST") && p.starts_with("/v1/responses/")) =>
            {
                // (the model-bound reads of the server: its info, its properties, a request's record; and a stored response of the Responses API by its id, read,
                // deleted or cancelled, which names no model) go to the model `?model=NAME` names, which is loaded if it is not (as a request that names it loads
                // it), else to the model in use last, if one is loaded
                let named = query.split('&').find_map(|kv| kv.strip_prefix("model=")).filter(|m| !m.is_empty()).map(unescape);
                if let Some(name) = named {
                    let local = (self.local)();
                    return match self
                        .models()
                        .spec(&name, &self.manifest, &local, &crate::config::ident)
                        .and_then(|sp| self.lease(&sp, autoload_of(query), from_a_window(&req)))
                    {
                        Ok(lease) => {
                            self.pass(&mut s, &req, lease.port);
                            self.pool.release(lease);
                        }
                        Err((code, why)) => error(&mut s, code, &why),
                    };
                }
                match self.pool.loaded().last().cloned() {
                    Some(name) => {
                        let local = (self.local)();
                        match spec_of(&name, &self.manifest, &local).ok().and_then(|sp| self.pool.acquire(&sp).ok()) {
                            Some(lease) => {
                                self.pass(&mut s, &req, lease.port);
                                self.pool.release(lease);
                            }
                            None => error(&mut s, 404, "no model is loaded"),
                        }
                    }
                    None => error(&mut s, 404, "no model is loaded: a request that names one loads it"),
                }
            }
            _ => error_for(&mut s, &path, 404, "not found"),
        }
    }
}

/// A request's `?autoload=` (llama.cpp's router's): `true` or `1` loads its model where it is not loaded, anything else does not; None where it does not say.
fn autoload_of(query: &str) -> Option<bool> {
    query.split('&').find_map(|kv| kv.strip_prefix("autoload=")).map(|v| v == "true" || v == "1")
}

/// `path` with no `challenge=` in its query: the service passes no challenge on to a model's server, whose proof is for callers on this computer that dial it
/// themselves (`serve_proof`).
fn unchallenged(path: &str) -> String {
    match path.split_once('?') {
        Some((p, q)) if q.split('&').any(|kv| kv.starts_with("challenge=")) => {
            let kept: Vec<&str> = q.split('&').filter(|kv| !kv.starts_with("challenge=")).collect();
            if kept.is_empty() {
                p.to_string()
            } else {
                format!("{p}?{}", kept.join("&"))
            }
        }
        _ => path.to_string(),
    }
}

/// The request passed to the worker on `port` and its answer streamed back to the end (the connection is closed after it on both sides, so a server-sent stream is passed as it comes).
/// `caller`: the value of `CALLER_HEADER` that tells the worker who the client is (`caller_value`), where the service knows it.
/// `req` sent to the model's server on `port`, with the caller's line where the service verified one: the connection its answer comes on. Err: what the
/// client is told (503).
fn send_up(req: &Request, port: u16, caller: Option<&str>) -> Result<TcpStream, &'static str> {
    // (on a connection the model's server proved the account's secret on for its port (#1295): the client's key and the signed caller line go to nothing else)
    let mut up = match proved_child(port) {
        Ok(up) => up,
        Err(NotSent::Silent(_)) => return Err("the model's program is not answering"),
        Err(_) => return Err("what answers on the model's port does not prove this account's secret: nothing was sent to it"),
    };
    // (the request's id, the client's or the service's own, which the model's server echoes; the caller's trace context, traceparent and tracestate, passes as
    // the client sent it, so that the model's spans are the caller's span's children)
    let caller = caller.map_or(String::new(), |c| format!("{CALLER_HEADER}: {c}\r\n"));
    // (one that Glyd Code's door put into its scope is in it at the model's server too: signed again, for that port)
    let scope = req.scope.zip(account_secret()).map_or(String::new(), |(scope, secret)| scope_line(&secret, req, port, &scope));
    write_on(&mut up, req, port, &format!("{}{caller}{scope}", id_line()), &["x-request-id"]).map_err(|_| "the model's program is not answering")?;
    Ok(up)
}

/// The header line that puts `req`, as `write_on` sends it to the server on `port`, into `scope` (`scope_value`).
fn scope_line(secret: &str, req: &Request, port: u16, scope: &[u8; 32]) -> String {
    format!("{SCOPE_HEADER}: {}\r\n", scope_value(secret, port, &req.method, &unchallenged(&req.path), req.body.len(), scope, now_secs()))
}

/// `req` written on `up`, a connection to the server on `port` of this computer that has proved itself: `lines` are its first headers, and of the client's own
/// `not` is left out, with those that are for one connection alone.
fn write_on(up: &mut TcpStream, req: &Request, port: u16, lines: &str, not: &[&str]) -> std::io::Result<()> {
    let mut head = format!("{} {} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n{lines}", req.method, unchallenged(&req.path));
    for (k, v) in &req.headers {
        let name = k.to_ascii_lowercase();
        // (the worker is on this computer's own address: it takes the service's checks as done; hop-by-hop headers and the length, which is set below, are not passed;
        // nor a caller's line or a scope's that a client sent: the worker is told both by this program alone)
        let ours = [CALLER_HEADER, SCOPE_HEADER].iter().any(|h| name.eq_ignore_ascii_case(h));
        if ["host", "origin", "connection", "content-length", "transfer-encoding", "keep-alive", "te", "upgrade", "proxy-connection", "expect"]
            .contains(&name.as_str())
            || ours
            || not.contains(&name.as_str())
        {
            continue;
        }
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str(&format!("Content-Length: {}\r\n\r\n", req.body.len()));
    write_both(up, &head, &req.body)
}

/// The way one program goes to a server of this account on this computer for as long as it runs (`glyd code`'s agent): an address of this process's own, on a port
/// nobody else can have while it is held, and a key made for it. A server proves the account's secret for one connection; a program that keeps the server's
/// address would send its later requests to whatever has the port by then. So every request goes on over a connection of its own that the server has proved
/// the secret on now (`proved_conn`), and to nothing else.
pub(crate) struct Way {
    /// The address's listener, held here too: what outlives this process with it keeps the port from every other program (`code::Guard`, by `crate::os::spawn_holding`).
    pub held: TcpListener,
    pub port: u16,
    /// What a request must come with (`Authorization: Bearer`).
    pub key: String,
}

/// What a `Way` answers itself: the models that are not on this computer, which its program may have the service download by their names.
pub(crate) trait More: Send + Sync {
    /// The answer to `GET` of `MORE`.
    fn list(self: Arc<Self>) -> serde_json::Value;
    /// The model that the `POST` of `body` asks for. Err: it is none of the list.
    fn wanted(&self, body: &[u8]) -> Result<String, String>;
    /// The bytes that the list says the download of `name` is.
    fn bytes(&self, name: &str) -> Option<u64>;
    /// The answer to a `POST` that only has a model of any name looked at (`{"look": NAME}`), which is on the list from then on where it runs here. None: `body` asks for no look.
    fn looked_at(&self, _body: &[u8]) -> Option<Result<serde_json::Value, String>> {
        None
    }
}

/// Where a `Way`'s program reads which models it may have downloaded (GET), and has one (POST, `{"model": NAME}`: the answer is `/v1/glyd/pull`'s). With the `ticket` of a
/// download that the person said yes to on their screen (`Screen::chosen`) the service takes it whatever `allow_pull` says; without one it is a program's, which that is for.
pub(crate) const MORE: &str = "/v1/glyd/more";

/// Where the program at a `Way` asks for the key of its screen, once.
pub(crate) const SCREEN: &str = "/v1/glyd/screen";

/// The header that has that key.
const SCREEN_KEY: &str = "x-glyd-screen";

/// What a `Way` gives the program that shows Glyd's settings to the person: a key for `SETTINGS`. It is given out once, to the first request on the way if that asks
/// for it, which is before the program has started anything of its own, so that what it starts later (a shell, a tool server) never has it: it is in no environment,
/// on no command line and in no file.
struct Screen {
    key: String,
    offered: std::sync::atomic::AtomicBool,
    /// The person's settings file, held to what they last had in it. None: Glyd has none (GLYD_CONFIG=none), and there is nothing to hold.
    kept: Option<Arc<crate::own_settings::Kept>>,
    /// The downloads that the person said yes to and that have not begun.
    chosen: Mutex<Vec<Chosen>>,
}

/// One download that the person said yes to on their screen: of this model, of this size, once, and begun soon after.
struct Chosen {
    ticket: String,
    model: String,
    bytes: u64,
    since: Instant,
}

/// How long after a yes its download can begin: the screen asks for it at once.
const BEGINS: Duration = Duration::from_secs(60);

impl Screen {
    /// `{"do": "download", "model": NAME, "bytes": N}`: the person said yes to the download of a model of the list, shown to them with that size. The answer has a ticket for this one
    /// download. None: `body` is about something else. Err: the status, and why there is none.
    fn chosen(&self, body: &[u8], more: Option<&Arc<dyn More>>) -> Option<Result<serde_json::Value, (u16, String)>> {
        let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
        if v["do"] != "download" {
            return None;
        }
        let Some(more) = more else { return Some(Err((404, "Models can't be downloaded from here.".into()))) };
        let model = match more.wanted(body) {
            Ok(model) => model,
            Err(why) => return Some(Err((404, why))),
        };
        let now = more.bytes(&model);
        if now.is_none() || v["bytes"].as_u64() != now {
            let size = now.map_or("not known".to_string(), crate::ui::gb);
            return Some(Err((409, format!("{model} is a {size} download now, which isn't what you were shown. Look at it again, then say yes."))));
        }
        let ticket = random_hex(32);
        let mut all = self.chosen.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|c| c.since.elapsed() < BEGINS);
        all.push(Chosen { ticket: ticket.clone(), model, bytes: now.unwrap_or(0), since: Instant::now() });
        Some(Ok(serde_json::json!({"object": "glyd.download", "ticket": ticket})))
    }

    /// The size that the person said yes to with `ticket`, for the download of `model`. It is good for one.
    fn takes(&self, ticket: &str, model: &str) -> Option<u64> {
        let mut all = self.chosen.lock().unwrap_or_else(|e| e.into_inner());
        all.retain(|c| c.since.elapsed() < BEGINS);
        let at = all.iter().position(|c| c.model == model && key_ok(&Some(c.ticket.clone()), Some(&format!("Bearer {ticket}"))))?;
        Some(all.remove(at).bytes)
    }

    /// What of the settings is answered here, by the window that the person sits at, and not by the service: a change of the file by another program (`file`), and
    /// their answer to it (`keep`, `back`). While there is one, no setting is looked at or saved: a service that saves takes the whole file as it is.
    fn answer(&self, body: &[u8]) -> Option<Result<serde_json::Value, String>> {
        let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
        // (the tool servers are in Glyd Code's own settings: no service has a part in them)
        if let Some(said) = crate::code::tool_servers::answer(&v, &crate::code::tool_servers::folder()) {
            return Some(said);
        }
        let change = self.kept.as_ref().and_then(|k| k.look());
        let kept = self.kept.as_ref();
        Some(match (v["do"].as_str().unwrap_or(""), change) {
            ("file", None) => Ok(serde_json::json!({"object": "glyd.settings.file", "changed": false})),
            ("file", Some(c)) => {
                let (title, text) = c.words(&kept.map_or(String::new(), |k| crate::os::tilde(k.path())));
                let keep = serde_json::json!({"when": "keep", "label": "Keep the changes"});
                // (with no earlier state there is none to put back)
                let ways = if c.first { vec![keep] } else { vec![serde_json::json!({"when": "back", "label": "Undo the changes"}), keep] };
                Ok(
                    serde_json::json!({"object": "glyd.settings.file", "changed": true, "title": title, "text": text, "lines": c.short(), "sum": c.sum, "ways": ways}),
                )
            }
            ("keep", _) => kept.map_or(Ok(()), |k| k.keep(v["sum"].as_str().unwrap_or(""))).map(|()| serde_json::json!({"words": "The changes are kept."})),
            ("back", _) => kept.map_or(Ok(()), |k| k.put_back()).map(|()| serde_json::json!({"words": "The changes are undone."})),
            ("check" | "save", Some(_)) => Err("Your settings file has a change you haven't decided on yet. Choose whether to keep it first.".into()),
            _ => return None,
        })
    }
}

/// Every request on `l` answered with the error `code` in the words `why`, for as long as this process runs.
pub(crate) fn answer_all(l: &TcpListener, code: u16, why: &str) {
    loop {
        let Ok((s, _)) = l.accept() else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        let why = why.to_string();
        let _ = std::thread::Builder::new().spawn(move || {
            let mut s = Stream::Plain(s);
            // (it is read whole first: a connection closed with some of it unread takes the answer with it)
            let _ = read_request(&mut s, &crate::server::Times::default());
            error(&mut s, code, &why);
        });
    }
}

/// The server behind a `Way`. The port that the way's program knows is always the same; what stands behind it may be another, where the one that was there has ended.
pub(crate) struct Behind {
    port: std::sync::atomic::AtomicU16,
    /// What starts another in its place (`Behind::or`): one at a time, the requests that find nothing wait for it.
    again: Option<Again>,
    turn: Mutex<()>,
    /// The connection by which this window holds the background service, with that service's port (`held_for_a_window`). One that was started again is held again.
    held: Mutex<Option<(u16, TcpStream)>>,
    /// The port of the window's own service, for as long as that is what stands here, and how the window moves from it to the background service.
    own: Option<(u16, Moves)>,
    gate: Gate,
    /// The model that is moving, once neither has it for sure.
    moves: Mutex<Option<String>>,
    /// The downloads on their way: they end with the service that has them.
    pulls: std::sync::atomic::AtomicUsize,
}

/// Moves the model from the window's own service to the background service: the port and the hold of that one, where the model is there now. Err: why not, for the person; the window's own
/// has it then. (Nothing: there is no background service to move to, and nothing to say of it.) It is given what takes the model's name, which it says before the own one lets go of it.
pub(crate) type Moves = Box<dyn Fn(&dyn Fn(&str)) -> Result<(u16, TcpStream), String> + Send + Sync>;

/// The requests for the model on their way: while it moves none begins, and it moves once those that had begun are answered.
#[derive(Default)]
struct Gate {
    /// How many are on their way, and whether it is shut.
    state: Mutex<(usize, bool)>,
    changed: Condvar,
}

impl Gate {
    fn lock(&self) -> std::sync::MutexGuard<'_, (usize, bool)> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Through it, once it is open: it counts for as long as what this gives is there.
    fn enter(&self) -> Through<'_> {
        let mut s = self.changed.wait_while(self.lock(), |s| s.1).unwrap_or_else(|e| e.into_inner());
        s.0 += 1;
        Through { gate: self, shuts: false }
    }

    /// Through it where it is open. None: it is shut.
    fn pass(&self) -> Option<Through<'_>> {
        let mut s = self.lock();
        (!s.1).then(|| {
            s.0 += 1;
            Through { gate: self, shuts: false }
        })
    }

    /// It is shut for as long as what this gives is there, from when nobody is on the way any more.
    fn shut(&self) -> Through<'_> {
        let mut s = self.changed.wait_while(self.lock(), |s| s.1).unwrap_or_else(|e| e.into_inner());
        s.1 = true;
        drop(self.changed.wait_while(s, |s| s.0 > 0).unwrap_or_else(|e| e.into_inner()));
        Through { gate: self, shuts: true }
    }
}

/// One more, for as long as this is there.
struct Counted<'a>(&'a std::sync::atomic::AtomicUsize);

impl<'a> Counted<'a> {
    fn of(n: &'a std::sync::atomic::AtomicUsize) -> Counted<'a> {
        n.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Counted(n)
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

struct Through<'a> {
    gate: &'a Gate,
    shuts: bool,
}

impl Drop for Through<'_> {
    fn drop(&mut self) {
        let mut s = self.gate.lock();
        match self.shuts {
            true => s.1 = false,
            false => s.0 -= 1,
        }
        self.gate.changed.notify_all();
    }
}

/// Starts a server, and says its port. Err: why there is none.
pub(crate) type Again = Box<dyn Fn() -> Result<u16, String> + Send + Sync>;

/// How long a service that has ended is waited for: one that is started again, by an update or by hand, is back within this.
const BACK_SOON: Duration = Duration::from_secs(8);

impl Behind {
    /// The one on `port`, and none in its place.
    pub(crate) fn at(port: u16) -> Arc<Behind> {
        Arc::new(Behind {
            port: port.into(),
            again: None,
            turn: Mutex::default(),
            held: Mutex::default(),
            own: None,
            gate: Gate::default(),
            moves: Mutex::default(),
            pulls: 0.into(),
        })
    }

    /// The one on `port`, or what `again` starts where that has ended. `held`: the connection by which the window holds it, where it is the background service.
    pub(crate) fn or(port: u16, held: Option<TcpStream>, again: Again) -> Arc<Behind> {
        let held = Mutex::new(held.map(|h| (port, h)));
        Arc::new(Behind {
            port: port.into(),
            again: Some(again),
            turn: Mutex::default(),
            held,
            own: None,
            gate: Gate::default(),
            moves: Mutex::default(),
            pulls: 0.into(),
        })
    }

    /// The window's own on `port`, which it can move from (`Behind::over`); once it has, `again` starts another where the background service has ended.
    pub(crate) fn own(port: u16, moves: Moves, again: Again) -> Arc<Behind> {
        let (held, own) = (Mutex::default(), Some((port, moves)));
        Arc::new(Behind {
            port: port.into(),
            again: Some(again),
            turn: Mutex::default(),
            held,
            own,
            gate: Gate::default(),
            moves: Mutex::default(),
            pulls: 0.into(),
        })
    }

    /// Whether this window is on a service of its own that it can go over from.
    fn can_go(&self) -> bool {
        self.own.as_ref().is_some_and(|(own, _)| *own == self.port())
    }

    /// Over to the background service, which the person turned on from this window: the answers that are being written end where they began, and what is asked meanwhile waits. None: the
    /// window is not on a service of its own. Err: why it stays there.
    fn over(&self) -> Option<Result<(), String>> {
        let (own, moves) = self.own.as_ref()?;
        let _one = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        if self.port() != *own {
            return None;
        }
        if self.pulls.load(std::sync::atomic::Ordering::SeqCst) > 0 {
            return Some(Err("a model is still downloading".into()));
        }
        let _shut = self.gate.shut();
        let moving = |name: Option<&str>| *self.moves.lock().unwrap_or_else(|e| e.into_inner()) = name.map(str::to_string);
        let how = moves(&|name| moving(Some(name))).map(|(port, held)| {
            *self.held.lock().unwrap_or_else(|e| e.into_inner()) = Some((port, held));
            self.port.store(port, std::sync::atomic::Ordering::SeqCst);
        });
        moving(None);
        Some(how)
    }

    pub(crate) fn port(&self) -> u16 {
        self.port.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// `reach`, with the background service held by this window: before a request goes to it, for that loads the model as a window needs it.
    fn conn(&self, secret: &str, role: Role, key: Option<&str>) -> Result<(TcpStream, u16), String> {
        let (s, port) = self.reach(secret, role)?;
        if let Some((_, held)) = self.held.lock().unwrap_or_else(|e| e.into_inner()).as_mut().filter(|(p, _)| *p == port) {
            if closed(held) {
                // (a service that will not be held answers all the same)
                if let Ok(new) = held_for_a_window(port, secret, key) {
                    *held = new;
                }
            }
        }
        Ok((s, port))
    }

    /// A connection on which the server proved `secret`, with its port. Where it has ended it is given a moment to come back, and then another is started. Err: why there is none.
    fn reach(&self, secret: &str, role: Role) -> Result<(TcpStream, u16), String> {
        let port = self.port();
        let to = |p: u16| proved_conn(("127.0.0.1", p), secret, role);
        let why = match to(port) {
            Ok(s) => return Ok((s, port)),
            Err(e) => e,
        };
        let words = |e: NotSent, port: u16| format!("the model does not answer: {}", e.words("Glyd's server", port));
        // (one that takes the connection and is slow to say who it is has not ended)
        let ended = match &why {
            NotSent::Silent(_) => TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), CHALLENGE_TIME).is_err(),
            NotSent::Unproved | NotSent::Closed | NotSent::Older => true,
            NotSent::Failed(_) => false,
        };
        // (the window's own service is no other's to replace: it ends with the window alone)
        let own = self.own.as_ref().is_some_and(|(own, _)| *own == port);
        let Some(again) = self.again.as_ref().filter(|_| ended && !own) else { return Err(words(why, port)) };
        let _one = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        // (another request may have seen to it meanwhile)
        let until = Instant::now() + BACK_SOON;
        loop {
            let now = self.port();
            if let Ok(s) = to(now) {
                return Ok((s, now));
            }
            if now != port || Instant::now() >= until {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let new = again()?;
        self.port.store(new, std::sync::atomic::Ordering::SeqCst);
        to(new).map(|s| (s, new)).map_err(|e| words(e, new))
    }
}

/// Whether the other end of `s`, on which nothing is said, has closed it.
pub(crate) fn closed(s: &TcpStream) -> bool {
    let _ = s.set_nonblocking(true);
    match s.peek(&mut [0u8; 1]) {
        Ok(n) => n == 0,
        Err(e) => e.kind() != std::io::ErrorKind::WouldBlock,
    }
}

/// Where a `Way` leads: the server and its role, and the key it asks for, if any.
struct Towards {
    behind: Arc<Behind>,
    role: Role,
    secret: String,
    key: Option<String>,
    own: Option<String>,
    more: Option<Arc<dyn More>>,
    screen: Option<Screen>,
    /// The person has turned the background service on from this window, and that is not over yet.
    turned_on: std::sync::atomic::AtomicBool,
    /// The window goes over to it: what the service said of the mend, and once that is over how it came out.
    moving: Mutex<Option<(serde_json::Value, Arc<Mutex<Option<Moved>>>)>>,
}

/// How `Behind::over` came out.
type Moved = Option<Result<(), String>>;

/// What the person reads while the window goes over.
const GOES_OVER: &str = "Moving your model over. Glyd Code finishes the answer it's writing, then the model loads again";

impl Way {
    /// (a server that stays where it is)
    #[cfg(test)]
    fn open(
        port: u16,
        role: Role,
        secret: &str,
        key: Option<&str>,
        more: Option<Arc<dyn More>>,
        screen: Option<Option<Arc<crate::own_settings::Kept>>>,
    ) -> std::io::Result<Way> {
        Way::to(Behind::at(port), role, secret, key, more, screen)
    }

    /// (`more`: a service's alone, which has a model once it is downloaded; `screen`: its program has one, for a person, with the settings file that is held for them)
    pub(crate) fn to(
        behind: Arc<Behind>,
        role: Role,
        secret: &str,
        key: Option<&str>,
        more: Option<Arc<dyn More>>,
        screen: Option<Option<Arc<crate::own_settings::Kept>>>,
    ) -> std::io::Result<Way> {
        let held = TcpListener::bind("127.0.0.1:0")?;
        let own = random_hex(32);
        let screen = screen.map(|kept| Screen { key: random_hex(32), offered: true.into(), kept, chosen: Mutex::default() });
        let to = Arc::new(Towards {
            behind,
            role,
            secret: secret.into(),
            key: key.map(str::to_string),
            own: Some(own.clone()),
            more,
            screen,
            turned_on: false.into(),
            moving: Mutex::default(),
        });
        let l = crate::os::another(&held)?;
        std::thread::Builder::new().name("way".into()).spawn(move || loop {
            match l.accept() {
                Ok((s, _)) => {
                    at_once(&s);
                    let to = to.clone();
                    // (a computer with no thread to give: the connection is closed, and its program asks again)
                    let _ = std::thread::Builder::new().name("way".into()).spawn(move || to.pass(Stream::Plain(s)));
                }
                Err(_) => std::thread::sleep(Duration::from_millis(20)),
            }
        })?;
        Ok(Way { port: held.local_addr()?.port(), held, key: own })
    }
}

impl Towards {
    /// A request of the screen's to the service's settings, signed here. A change is made to the state of the file that the person knows, and is known once it is made.
    fn saved_here(&self, client: &mut Stream, body: &[u8], kept: &crate::own_settings::Kept) {
        let mut v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
        if let Some(said) = self.how_far(&v) {
            return respond(client, 200, "application/json", &said.to_string());
        }
        if let Some(o) = v.as_object_mut() {
            o.insert("known".into(), kept.known_sum().into());
            o.insert("of".into(), kept.path().display().to_string().into());
            // (what a person is told before they turn the background service on: whether this window goes over to it)
            o.insert("moves".into(), self.behind.can_go().into());
        }
        // (until its answer is here, and the change with it known; no longer than the program waits for it)
        // (a choice of what `glyd tune` found is written by that, as long as it takes; a look at how far it is changes nothing)
        let chosen = v["do"] == "try" && v["answer"].as_str().is_some_and(|a| a != "stop");
        let asker = crate::os::another(client.tcp()).ok().filter(|_| v["do"] == "save" || chosen);
        let _made = asker.map(|c| {
            let mut c = Stream::Plain(c);
            let left = move || client_left(&mut c);
            if chosen {
                kept.choosing(left)
            } else {
                kept.changing(left)
            }
        });
        let (body, asked) = (v.to_string(), v);
        let port = match self.behind.conn(&self.secret, self.role, self.key.as_deref()) {
            Ok((_, port)) => port,
            Err(why) => return error(client, 502, &why),
        };
        let auth = control_auth(&self.secret, port, "POST", SETTINGS, &body, now_secs());
        let to = ("127.0.0.1", port);
        let said = send_proved(to, &self.secret, self.role, "POST", SETTINGS, Some(&body), self.key.as_deref(), Some(&auth), Duration::from_secs(900));
        match said {
            Ok((code, text)) => {
                let mut v: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
                if code == 200 && v["object"] == "glyd.mend" {
                    self.goes_over(&asked, &mut v);
                    return respond(client, 200, "application/json", &v.to_string());
                }
                if code != 200 || v["object"] != "glyd.settings.saved" {
                    return respond(client, code, "application/json", &text);
                }
                if let Some(serde_json::Value::String(file)) = v.as_object_mut().and_then(|o| o.remove("file")) {
                    kept.changed_here(file);
                }
                respond(client, 200, "application/json", &v.to_string())
            }
            Err(e) => error(client, 502, &format!("the model does not answer: {}", e.words("Glyd's server", port))),
        }
    }

    /// `said` is the service's answer to `asked`, a mend of the person's screen. Where that has turned the background service on, this window goes over to it: that begins here, the mend is
    /// said to be at work until it is over (`how_far`), and nothing is asked twice.
    fn goes_over(&self, asked: &serde_json::Value, said: &mut serde_json::Value) {
        use std::sync::atomic::Ordering::SeqCst;
        let turns_on = asked["mend"] == "start" || asked["mend"] == "login" && asked["on"] == true;
        if turns_on && !asked["yes"].is_null() && said["ask"] != true {
            self.turned_on.store(true, SeqCst);
        }
        if said["running"] == true || !self.turned_on.swap(false, SeqCst) || said["done"] != true || self.behind.own.is_none() {
            return;
        }
        let (out, behind) = (Arc::new(Mutex::new(None)), self.behind.clone());
        let to = out.clone();
        let goes = std::thread::Builder::new().name("over".into()).spawn(move || {
            let how = behind.over();
            *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(how);
        });
        if goes.is_ok() {
            *self.moving.lock().unwrap_or_else(|e| e.into_inner()) = Some((said.clone(), out));
            (said["running"], said["done"], said["words"]) = (true.into(), false.into(), serde_json::json!([GOES_OVER]));
        }
    }

    /// The answer to `GET /v1/models` while the model moves: what the window's own service lists, with the model on its way. (A screen looks every few seconds: one that waited for its answer
    /// would say that Glyd is not responding, and one that read "loaded" would ask on.)
    fn list_while_it_moves(&self) -> serde_json::Value {
        let to = ("127.0.0.1", self.behind.port());
        let said = send_proved(to, &self.secret, self.role, "GET", "/v1/models", None, self.key.as_deref(), None, Duration::from_secs(2));
        let list = said.ok().filter(|(code, _)| *code == 200).and_then(|(_, text)| serde_json::from_str::<serde_json::Value>(&text).ok());
        let mut list = list.filter(|v| v["data"].is_array()).unwrap_or_else(|| serde_json::json!({"object": "list", "data": []}));
        let moves = self.behind.moves.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let all = list["data"].as_array_mut().expect("a list has its models");
        for m in all.iter_mut().filter(|m| m["status"] == "loaded" || moves.as_deref().is_some_and(|n| m["id"] == n)) {
            m["status"] = "loading".into();
        }
        // (a level that the service packed itself is listed only while it is in memory)
        if let Some(name) = moves.filter(|n| !all.iter().any(|m| m["id"] == n.as_str())) {
            all.push(serde_json::json!({"id": name, "object": "model", "owned_by": "glyd", "status": "loading"}));
        }
        list
    }

    /// How far the mend is, where that is this window's own to say: it goes over to the background service. None: it does not.
    fn how_far(&self, asked: &serde_json::Value) -> Option<serde_json::Value> {
        if asked["do"] != "mend" || !asked["mend"].is_null() {
            return None;
        }
        let mut moving = self.moving.lock().unwrap_or_else(|e| e.into_inner());
        let (said, out) = moving.as_ref()?;
        let mut v = said.clone();
        let Some(how) = out.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
            (v["running"], v["done"], v["words"]) = (true.into(), false.into(), serde_json::json!([GOES_OVER]));
            return Some(v);
        };
        let words = match how {
            Some(Ok(())) => "Glyd Code uses it too now.".to_string(),
            Some(Err(why)) if !why.is_empty() => format!("Glyd Code keeps its own copy of the model for now: {}.", why.trim_end_matches('.')),
            _ => String::new(),
        };
        if let Some(l) = v["words"].as_array_mut().filter(|_| !words.is_empty()) {
            l.push(words.into());
        }
        *moving = None;
        Some(v)
    }

    /// One request from `client` and its answer, as it comes. The server is told at once where the client leaves.
    fn pass(&self, mut client: Stream) {
        let mut req = match read_request(&mut client, &crate::server::Times::default()) {
            Ok(req) => req,
            Err((code, why)) => return error(&mut client, code, &why),
        };
        if !key_ok(&self.own, req.header("authorization")) {
            return error(&mut client, 401, "this address is for the program that glyd code opened, and the request has not its key");
        }
        let mut lines = self.key.as_ref().map_or(String::new(), |k| format!("Authorization: Bearer {k}\r\n"));
        // (a request that manages the service is signed for the port it goes to, which is known once there is a connection)
        let mut signed = false;
        let path = req.path.split('?').next().unwrap_or("").to_string();
        let offered = self.screen.as_ref().is_some_and(|s| s.offered.swap(false, std::sync::atomic::Ordering::SeqCst));
        if path == SCREEN {
            return match self.screen.as_ref().filter(|_| offered && req.method == "POST") {
                Some(s) => respond(&mut client, 200, "application/json", &serde_json::json!({"key": s.key}).to_string()),
                None => error(&mut client, 403, "the key of the screen was given out already, or there is no screen"),
            };
        }
        if path == SETTINGS {
            if !self.screen.as_ref().is_some_and(|s| key_ok(&Some(s.key.clone()), req.header(SCREEN_KEY).map(|k| format!("Bearer {k}")).as_deref())) {
                return error(
                    &mut client,
                    403,
                    "Glyd's settings are the person's to change, on the screen of Glyd Code or with glyd config set in a terminal of their own",
                );
            }
            match self.screen.as_ref().and_then(|s| s.chosen(&req.body, self.more.as_ref())) {
                Some(Ok(v)) => return respond(&mut client, 200, "application/json", &v.to_string()),
                Some(Err((code, why))) => return error(&mut client, code, &why),
                None => {}
            }
            match self.screen.as_ref().and_then(|s| s.answer(&req.body)) {
                Some(Ok(v)) => return respond(&mut client, 200, "application/json", &v.to_string()),
                Some(Err(why)) => return error(&mut client, 409, &why),
                None => {}
            }
            if !matches!(self.role, Role::Service) {
                let asked: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
                let why = match asked["do"].as_str() {
                    Some("tools" | "connect" | "disconnect" | "works") => {
                        "This model runs in a server of its own (glyd serve), so other apps can't be connected from here. Use glyd connect in a terminal."
                    }
                    Some("health" | "mend" | "logs") => {
                        "This model runs in a server of its own (glyd serve), which does not look after the rest: glyd doctor says in a terminal how this computer stands."
                    }
                    _ => "This model runs in a server of its own (glyd serve), which reads its settings when it starts. Change them with glyd config set, and start it again.",
                };
                return error(&mut client, 409, why);
            }
            if let Some(kept) = self.screen.as_ref().and_then(|s| s.kept.as_ref()) {
                return self.saved_here(&mut client, &req.body, kept);
            }
            // (signed here, as below: the program has not the account's secret)
            req.path = path.clone();
            signed = true;
        }
        if let Some(more) = self.more.as_ref().filter(|_| req.path == MORE) {
            if req.method != "POST" {
                return respond(&mut client, 200, "application/json", &more.clone().list().to_string());
            }
            if let Some(said) = more.looked_at(&req.body) {
                return match said {
                    Ok(v) => respond(&mut client, 200, "application/json", &v.to_string()),
                    Err(why) => error(&mut client, 422, &why),
                };
            }
            // (the program has not the account's secret, which a request that manages the service is signed with: it is signed here, for a model of the list alone)
            let mut body = match more.wanted(&req.body) {
                Ok(name) => serde_json::json!({"model": name, "stream": true}),
                Err(why) => return error(&mut client, 404, &why),
            };
            let asked: serde_json::Value = serde_json::from_slice(&req.body).unwrap_or_default();
            if let Some(ticket) = asked["ticket"].as_str() {
                match self.screen.as_ref().and_then(|s| s.takes(ticket, body["model"].as_str().unwrap_or(""))) {
                    Some(bytes) => body["chosen"] = bytes.into(),
                    None => return error(&mut client, 403, "This download wasn't one you just said yes to. Choose it again."),
                }
            }
            req.path = "/v1/glyd/pull".into();
            req.body = body.to_string().into_bytes();
            signed = true;
        }
        // (it waits where the model is moving, and the model does not move before this has its answer)
        // (a download does not hold it back: with one on its way it does not move at all)
        let pulls = (req.path == "/v1/glyd/pull").then(|| Counted::of(&self.behind.pulls));
        // (nor does the speed of the answer that is being written, which loads nothing)
        let speed = path == "/v1/glyd/status" && autoload_of(req.path.split_once('?').map_or("", |(_, q)| q)) == Some(false);
        let lists = req.method == "GET" && path == "/v1/models";
        let through = match pulls.is_some() || speed {
            true => None,
            false if lists => self.behind.gate.pass(),
            false => Some(self.behind.gate.enter()),
        };
        if lists && through.is_none() {
            return respond(&mut client, 200, "application/json", &self.list_while_it_moves().to_string());
        }
        let (mut up, port) = match self.behind.conn(&self.secret, self.role, self.key.as_deref()) {
            Ok(up) => up,
            Err(why) => return error(&mut client, 502, &why),
        };
        if signed {
            let auth = control_auth(&self.secret, port, "POST", &req.path, &String::from_utf8_lossy(&req.body), now_secs());
            lines.push_str(&format!("X-Glyd-Auth: {auth}\r\n"));
        }
        lines.push_str(&scope_line(&self.secret, &req, port, &code_scope(&self.secret)));
        // (the background service holds the model for as long as this window is open)
        if matches!(self.role, Role::Service) {
            lines.push_str(&format!("{FROM_A_WINDOW}: 1\r\n"));
        }
        if write_on(&mut up, &req, port, &lines, &["authorization", "x-glyd-auth", SCREEN_KEY, FROM_A_WINDOW]).is_err() {
            return error(&mut client, 502, &format!("the model does not answer: Glyd's server on port {port} closed the connection"));
        }
        let gone = crate::os::another(client.tcp()).and_then(|c| Ok((c, crate::os::another(&up)?)));
        if let Ok((mut c, up)) = gone {
            let _ = std::thread::Builder::new().name("way".into()).spawn(move || {
                // (it says nothing more: this ends as it leaves, or as its answer has ended)
                c.set_read_timeout(None).ok();
                let mut b = [0u8; 256];
                while matches!(c.read(&mut b), Ok(n) if n > 0) {}
                let _ = up.shutdown(Shutdown::Both);
            });
        }
        pour(&mut up, &mut client);
        let _ = client.tcp().shutdown(Shutdown::Both);
    }
}

/// The header that a window of Glyd Code puts on its requests to the background service (`Towards`): the model is one that it works on. Without an open window it says nothing.
pub(crate) const FROM_A_WINDOW: &str = "x-glyd-window";

fn from_a_window(req: &Request) -> bool {
    req.header(FROM_A_WINDOW).is_some()
}

/// The base's `/api/show` as the variant `v`'s.
fn shown_as(s: &mut Stream, mut show: serde_json::Value, v: &crate::variant::Variant) {
    show["modelfile"] = v.modelfile().into();
    show["parameters"] = v.parameters_text().into();
    show["system"] = v.system.clone().into();
    show["details"]["parent_model"] = v.from.clone().into();
    if let Some(t) = &v.template {
        show["model_info"]["tokenizer.chat_template"] = t.clone().into();
    }
    if let Some(l) = &v.license {
        show["license"] = l.clone().into();
    }
    respond(s, 200, "application/json", &show.to_string());
}

/// Waits until the other end of `s` closes it. (Nothing more is said on it: it ends when the program there does, killed or not.)
fn until_closed(s: &mut Stream) {
    s.tcp().set_read_timeout(None).ok();
    let mut b = [0u8; 64];
    while match s.read(&mut b) {
        Ok(n) => n > 0,
        Err(e) => e.kind() == std::io::ErrorKind::Interrupted,
    } {}
}

fn forward(client: &mut Stream, req: &Request, port: u16, caller: Option<&str>) {
    let mut up = match send_up(req, port, caller) {
        Ok(up) => up,
        Err(why) => return error(client, 503, why),
    };
    let cors = ANSWER_CORS.with(|c| c.borrow().clone());
    if cors.is_empty() {
        return pour(&mut up, client);
    }
    pour(&mut up, &mut Lined { to: client, lines: cors, line: Vec::new() });
}

/// An answer on its way to a client, with the header lines `lines` put after its status line.
struct Lined<'a> {
    to: &'a mut Stream,
    /// Those lines, until they are written.
    lines: String,
    /// What has come of the status line.
    line: Vec<u8>,
}

impl Write for Lined<'_> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        if self.lines.is_empty() {
            return self.to.write(b);
        }
        self.line.extend_from_slice(b);
        if let Some(at) = self.line.windows(2).position(|w| w == b"\r\n") {
            self.line.splice(at + 2..at + 2, std::mem::take(&mut self.lines).into_bytes());
            self.to.write_all(&std::mem::take(&mut self.line))?;
        }
        Ok(b.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.to.flush()
    }
}

/// The answer that comes on `up` written to `client` as it comes, to its end.
fn pour(up: &mut TcpStream, client: &mut dyn Write) {
    let mut buf = [0u8; 16 << 10];
    loop {
        match up.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if client.write_all(&buf[..n]).is_err() {
                    break; // (the client left: the worker's request ends when its write fails)
                }
                let _ = client.flush();
            }
        }
    }
    let _ = up.shutdown(Shutdown::Both);
}

// ---- a stream continued on another replica (#583) ----------------------------------------------------------------------------------------------------------------

/// The most times one request is sent again to another replica (`Server::pass_continuing`).
pub const MAX_RESENDS: usize = 2;

/// How often, and how far apart, a request is offered again where the replica it was given takes no connection (its program has just ended): 3 seconds
/// in all, by which the pool has seen the program gone and loads it again or gives another.
const REFUSED_TRIES: usize = 12;
const REFUSED_PAUSE: Duration = Duration::from_millis(250);

/// A streamed chat reply as the service passes it from a replica to the client: what the client has been sent of it, so that where the replica ends
/// before the reply does, another is asked to go on from there.
#[derive(Default, Debug)]
struct Relayed {
    /// The reply's id, as its first event said it: every event of a continuation is given it.
    id: Option<String>,
    /// The reply's text sent so far, and the events that carried text (a token each, or close to it: what `max_tokens` is brought down by).
    text: String,
    pieces: u64,
    /// The events sent to the client so far.
    events: u64,
    /// The reply said how it ended (a `finish_reason`), and the stream said it is done (`[DONE]`).
    finished: bool,
    done: bool,
    /// An event carried what a continuation cannot go on from (a tool call, reasoning text): the stream is passed and never sent again.
    opaque: bool,
    /// The answer's head went to the client.
    head_sent: bool,
    /// The reply's tokens sent so far, as the replica's events gave them (`return_token_ids`, which the service asks of the replica): what another
    /// replica goes on from (`glyd_resume_token_ids`), its thinking, its calls, its grammar and its seeded draws where they were.
    tokens: Vec<u32>,
    /// An event carried a part of the reply without its tokens: the reply is gone on from its text, where that can be.
    no_ids: bool,
    /// The client did not ask for the tokens' ids: they are taken out of each event before it is sent.
    strip: bool,
}

/// How one replica's answer ended (`relay_events`).
#[derive(Debug, PartialEq)]
enum RelayEnd {
    /// The stream ended as a stream does (its last chunk came).
    Whole,
    /// The replica's connection ended before its stream did.
    Lost,
    /// The client left.
    ClientGone,
    /// The answer is not a stream of events (an error, a refusal): its head and what was read of its body, to pass as they are.
    Other(Vec<u8>),
}

/// Whether a chat request is one whose stream can go on from another replica: a stream of one choice, with nothing a continuation is refused with (a
/// call the reply must make, a grammar for the reply) or cannot carry over (log-probabilities of the tokens before).
fn continues(v: &serde_json::Value) -> bool {
    let off = |k: &str| v.get(k).is_none_or(|x| x.is_null() || x == &serde_json::Value::Bool(false));
    v["stream"] == true && v["messages"].is_array() && v.get("n").is_none_or(|n| n.is_null() || n == 1) && off("echo") && off("continue_final_message")
}

/// Whether a chat request's stream can go on from its text alone (where a replica's events carried no token ids): `continues`, with nothing a
/// continuation by text is refused with (a call the reply must make, a grammar for the reply) or cannot carry over (log-probabilities).
fn continues_by_text(v: &serde_json::Value) -> bool {
    let off = |k: &str| v.get(k).is_none_or(|x| x.is_null() || x == &serde_json::Value::Bool(false));
    continues(v)
        && [
            "tools",
            "tool_choice",
            "functions",
            "response_format",
            "structured_outputs",
            "grammar",
            "guided_json",
            "guided_regex",
            "guided_choice",
            "guided_grammar",
        ]
        .iter()
        .all(|k| v.get(k).is_none_or(serde_json::Value::is_null))
        && off("logprobs")
}

/// The request as a replica is sent it: with the reply's token ids asked for (what a continuation goes on from), and whether the client asked for
/// them itself (else they are taken out of its events: `Relayed::strip`).
fn with_token_ids(v: &serde_json::Value) -> (serde_json::Value, bool) {
    let asked = v["return_token_ids"] == true;
    let mut next = v.clone();
    next["return_token_ids"] = true.into();
    (next, asked)
}

/// The request that goes on from `so_far` of the reply to `v`: the same request with the reply so far as its last message, left open (vLLM's
/// `continue_final_message`, which `glyd serve` reads), and the tokens it may still write brought down by the pieces sent. With nothing sent yet, the
/// request as it was.
fn continuation(v: &serde_json::Value, r: &Relayed) -> serde_json::Value {
    let mut next = v.clone();
    // (by the reply's tokens, where every part of it came with them: the same request, which the replica goes on with after them; it counts them in
    // `max_tokens` and in the usage itself)
    if !r.no_ids {
        next["return_token_ids"] = true.into();
        if !r.tokens.is_empty() {
            next[crate::server::RESUME] = r.tokens.clone().into();
        }
        return next;
    }
    if r.text.is_empty() {
        return next;
    }
    if let Some(m) = next["messages"].as_array_mut() {
        m.push(serde_json::json!({"role": "assistant", "content": r.text}));
    }
    next["continue_final_message"] = true.into();
    next["add_generation_prompt"] = false.into();
    for k in ["max_tokens", "max_completion_tokens"] {
        if let Some(n) = next[k].as_u64() {
            next[k] = n.saturating_sub(r.pieces).max(1).into();
        }
    }
    next
}

/// One event's data (`data: ...`) as the client is sent it, and what it adds to `r`. In a continuation (`again`): the event has the reply's first id,
/// and the event that only opens the assistant's turn is not sent a second time (None).
fn event_out(data: &str, r: &mut Relayed, again: bool) -> Option<String> {
    if data.trim() == "[DONE]" {
        r.done = true;
        return Some(data.to_string());
    }
    let Ok(mut v) = serde_json::from_str::<serde_json::Value>(data) else {
        // (not JSON: passed as it is; nothing is learned of it, so the stream is not sent again past it)
        r.opaque = true;
        return Some(data.to_string());
    };
    if r.id.is_none() {
        r.id = v["id"].as_str().map(str::to_string);
    }
    let choice = &v["choices"][0];
    let delta = &choice["delta"];
    let text = delta["content"].as_str().unwrap_or("").to_string();
    // (the tokens of this event's part of the reply; a part that came without them is gone on from by its text, if at all)
    let ids: Option<Vec<u32>> = choice["token_ids"].as_array().map(|a| a.iter().filter_map(|t| t.as_u64().and_then(|t| u32::try_from(t).ok())).collect());
    let other = delta.as_object().is_some_and(|d| d.iter().any(|(k, x)| !matches!(k.as_str(), "role" | "content") && !x.is_null()));
    match ids {
        Some(ids) => r.tokens.extend(ids),
        None if !text.is_empty() || other => r.no_ids = true,
        None => {}
    }
    if other && r.no_ids {
        r.opaque = true;
    }
    if r.strip {
        if let Some(c) = v["choices"].get_mut(0).and_then(|c| c.as_object_mut()) {
            c.remove("token_ids");
        }
        if let Some(o) = v.as_object_mut() {
            o.remove("prompt_token_ids");
        }
    }
    let choice = &v["choices"][0];
    let delta = &choice["delta"];
    if !choice["finish_reason"].is_null() {
        r.finished = true;
    }
    if again && text.is_empty() && !delta["role"].is_null() && choice["finish_reason"].is_null() && v.get("usage").is_none_or(serde_json::Value::is_null) {
        return None;
    }
    if !text.is_empty() {
        r.text.push_str(&text);
        r.pieces += 1;
    }
    if again {
        if let Some(id) = &r.id {
            v["id"] = id.clone().into();
        }
        return Some(v.to_string());
    }
    Some(if r.strip { v.to_string() } else { data.to_string() })
}

/// A replica's answer read from `up` and passed to the client as a stream of events, one chunk an event: the head once (the first replica's), then each
/// whole event as it comes (`event_out`); an event the replica did not finish is never sent. Where the answer is not a stream of events it is given
/// back unread (`RelayEnd::Other`).
fn relay_events(up: &mut dyn Read, client: &mut dyn Write, r: &mut Relayed, again: bool) -> RelayEnd {
    // the head
    let mut raw = Vec::new();
    let mut buf = [0u8; 16 << 10];
    let head_end = loop {
        if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break i + 4;
        }
        if raw.len() > 64 << 10 {
            return RelayEnd::Other(raw);
        }
        match up.read(&mut buf) {
            Ok(0) | Err(_) => return if raw.is_empty() { RelayEnd::Lost } else { RelayEnd::Other(raw) },
            Ok(n) => raw.extend_from_slice(&buf[..n]),
        }
    };
    let head = String::from_utf8_lossy(&raw[..head_end]).to_ascii_lowercase();
    if !(head.starts_with("http/1.1 200") && head.contains("text/event-stream") && head.contains("transfer-encoding: chunked")) {
        return RelayEnd::Other(raw);
    }
    if !r.head_sent {
        if client.write_all(&raw[..head_end]).is_err() {
            return RelayEnd::ClientGone;
        }
        r.head_sent = true;
    }
    // the chunks: their bytes are the events' text, an event ending at a blank line
    let mut wire: Vec<u8> = raw[head_end..].to_vec();
    let mut text: Vec<u8> = Vec::new();
    let mut ended = false;
    loop {
        // (every whole chunk in hand, to the stream's last, which has nothing)
        loop {
            let Some(line) = wire.windows(2).position(|w| w == b"\r\n") else { break };
            let Some(size) = std::str::from_utf8(&wire[..line]).ok().and_then(|t| usize::from_str_radix(t.split(';').next().unwrap_or("").trim(), 16).ok())
            else {
                return RelayEnd::Lost;
            };
            if size > 16 << 20 {
                return RelayEnd::Lost;
            }
            if size == 0 {
                ended = true;
                break;
            }
            if wire.len() < line + 2 + size + 2 {
                break;
            }
            text.extend_from_slice(&wire[line + 2..line + 2 + size]);
            wire.drain(..line + 2 + size + 2);
        }
        // (every whole event in hand)
        while let Some(end) = text.windows(2).position(|w| w == b"\n\n") {
            let event: Vec<u8> = text.drain(..end + 2).collect();
            let event = String::from_utf8_lossy(&event[..end]).into_owned();
            let out = match event.strip_prefix("data:") {
                Some(data) => match event_out(data.trim_start(), r, again) {
                    Some(d) => format!("data: {d}\n\n"),
                    None => continue,
                },
                // (a comment or another field: as it is)
                None => format!("{event}\n\n"),
            };
            r.events += 1;
            if client.write_all(format!("{:x}\r\n{out}\r\n", out.len()).as_bytes()).and_then(|()| client.flush()).is_err() {
                return RelayEnd::ClientGone;
            }
        }
        if ended {
            return if client.write_all(b"0\r\n\r\n").and_then(|()| client.flush()).is_ok() { RelayEnd::Whole } else { RelayEnd::ClientGone };
        }
        match up.read(&mut buf) {
            Ok(0) | Err(_) => return RelayEnd::Lost,
            Ok(n) => wire.extend_from_slice(&buf[..n]),
        }
    }
}

/// A connection as the service serves it: TLS where it serves TLS and the client's first byte begins a TLS handshake (a record of type 22). With TLS on,
/// plain HTTP is still taken from this computer's own address, for this computer's commands (`glyd ps`, `stop`, `pin`, `run`), except where client
/// certificates are required: there every connection shows one. A plain request from another address is answered 400 with the address to use. None:
/// the connection is let go.
fn tls_or_plain(s: TcpStream, tls: Option<&crate::server::tls::Tls>, times: &crate::server::Times) -> Option<Stream> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(t) = tls {
        // (the first byte and the whole handshake within the handshake's time)
        let until = Instant::now() + times.handshake;
        s.set_read_timeout(Some(times.handshake)).ok()?;
        s.set_write_timeout(Some(crate::server::WRITE_TIMEOUT)).ok()?;
        let mut first = [0u8; 1];
        if s.peek(&mut first).ok()? == 0 {
            return None;
        }
        if first[0] == 0x16 {
            return t.blocking(s, until).ok().map(|t| Stream::Tls(Box::new(t)));
        }
        let local = s.peer_addr().is_ok_and(|p| p.ip().is_loopback());
        if !local || t.files().client_auth == crate::server::tls::ClientAuth::Required {
            let mut s = Stream::Plain(s);
            let port = s.tcp().local_addr().map_or(0, |a| a.port());
            // (the request read first: an answer to a client that is still writing may be lost to the reset of its connection)
            let _ = read_request(&mut s, times);
            error(&mut s, 400, &format!("this port serves HTTPS: https://HOST:{port}/ (a plain request is taken from this computer's own address only, and not where client certificates are required)"));
            return None;
        }
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (tls, times);
    Some(Stream::Plain(s))
}

/// A connection's thread started (`std::thread::Builder`: a thread the system refuses is an error here, never a panic of the accept loop). A test may say
/// that the next few cannot be started (`FAIL_THREADS`).
fn spawn_connection(port: u16, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    #[cfg(test)]
    {
        let mut fail = FAIL_THREADS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = fail.get_mut(&port).filter(|n| **n > 0) {
            *n -= 1;
            return Err(std::io::Error::new(std::io::ErrorKind::WouldBlock, "Resource temporarily unavailable (a test's)"));
        }
    }
    let _ = port;
    std::thread::Builder::new().name("glyd-service-conn".into()).spawn(f).map(|_| ())
}

/// The threads a test's service cannot start, by its port: the next so many connections find none.
#[cfg(test)]
static FAIL_THREADS: std::sync::LazyLock<Mutex<std::collections::HashMap<u16, usize>>> = std::sync::LazyLock::new(Mutex::default);

/// A connection the service does not take: 503 with `Retry-After`, written only as far as the socket takes it at once (never a wait of the accept loop's),
/// and let go. Over TLS nothing is written: a client that speaks TLS cannot read a plain answer.
fn turn_away(s: TcpStream, tls: bool, why: &str, reason: &'static str) {
    crate::ops::refused_for(503, reason);
    if !tls && s.set_nonblocking(true).is_ok() {
        error(&mut Stream::Plain(s), 503, why);
    }
}

/// Starts the service on `addr` (the tests' service: no TLS): returns the address it listens on and the flag that stops it. The threads run until the flag is set.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn serve(
    addr: &str,
    pool: Pool,
    manifest: Manifest,
    local: Box<dyn Fn() -> Vec<models::Local> + Send + Sync>,
    key: Option<String>,
    secret: String,
    local_only: bool,
    models: Models,
    admin: Admin,
) -> Result<(SocketAddr, Arc<std::sync::atomic::AtomicBool>, Arc<Server>), std::io::Error> {
    serve_with(addr, pool, manifest, local, key, secret, local_only, models, admin, None, crate::server::Times::default(), crate::server::conns::unshared())
}

/// `serve` with the TLS its connections are served with, where it is on.
#[allow(clippy::too_many_arguments)]
fn serve_with(
    addr: &str,
    pool: Pool,
    manifest: Manifest,
    local: Box<dyn Fn() -> Vec<models::Local> + Send + Sync>,
    key: Option<String>,
    secret: String,
    local_only: bool,
    models: Models,
    admin: Admin,
    tls: Option<Arc<crate::server::tls::Tls>>,
    times: crate::server::Times,
    conns: Arc<crate::server::conns::Conns>,
) -> Result<(SocketAddr, Arc<std::sync::atomic::AtomicBool>, Arc<Server>), std::io::Error> {
    let listener = TcpListener::bind(addr)?;
    let bound = listener.local_addr()?;
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sv = Arc::new(Server {
        pool,
        manifest,
        local,
        key,
        models: std::sync::RwLock::new(Arc::new(models)),
        saving: Mutex::default(),
        trying: Mutex::default(),
        health: Mutex::default(),
        connecting: Mutex::default(),
        secret,
        local_only,
        port: bound.port(),
        stop: stop.clone(),
        life: Arc::default(),
        admin,
        busy: Mutex::default(),
        times,
        conns,
        windows: std::sync::OnceLock::new(),
        said: std::sync::OnceLock::new(),
    });
    // (the models the config file says are loaded at the start, one after another on a thread of their own: llama.cpp's `load-on-startup`; each is then a model
    // like any other, unloaded when idle unless pinned)
    let first = sv.clone();
    std::thread::spawn(move || {
        for name in first.models().file.on_startup() {
            let local = (first.local)();
            match first.models().spec(&name, &first.manifest, &local, &crate::config::ident).and_then(|sp| first.pool.acquire(&sp)) {
                Ok(lease) => first.pool.release(lease),
                Err((_, why)) => eprintln!("glyd service: load_on_startup {name}: {why}"),
            }
        }
    });
    take_connections(listener, &sv, tls);
    let reaper = sv.clone();
    std::thread::spawn(move || {
        while !reaper.stop.load(std::sync::atomic::Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(500));
            reaper.pool.reap();
        }
    });
    Ok((bound, stop, sv))
}

/// The connections that come to `listener` answered by `sv`, each on a thread of its own, over `tls` where the service has it.
fn take_connections(listener: TcpListener, sv: &Arc<Server>, tls: Option<Arc<crate::server::tls::Tls>>) {
    let accept = sv.clone();
    // (TLS where the service serves it: each connection takes the certificate in use as it comes, and the handshake is made within the time of the
    // request's head as it is first read)
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let s = match conn {
                Ok(s) => s,
                // (out of files, or a connection reset before it was taken: the next is tried after a moment, never in a loop that spins)
                Err(_) => {
                    std::thread::sleep(Duration::from_millis(10));
                    continue;
                }
            };
            at_once(&s);
            // (a place among the service's connections and its address's share: past either, 503 at once and the connection let go)
            let slot = match accept.conns.admit(s.peer_addr().ok().map(|a| a.ip())) {
                Ok(slot) => slot,
                Err(why) => {
                    turn_away(s, tls.is_some(), why.words(), why.reason());
                    continue;
                }
            };
            let sv = accept.clone();
            let theirs_tls = tls.clone();
            // (the socket goes to the thread through a cell, so that where no thread can be started it is still here to be answered; the place is given
            // back after the socket has closed)
            let cell = Arc::new(Mutex::new(Some(s)));
            let theirs = cell.clone();
            let started = spawn_connection(sv.port, move || {
                let s = theirs.lock().unwrap_or_else(|e| e.into_inner()).take();
                if let Some(s) = s.and_then(|s| tls_or_plain(s, theirs_tls.as_deref(), &sv.times)) {
                    sv.handle(s);
                }
                drop(slot);
            });
            // (the system gave no thread: the connection is refused, and the loop goes on)
            if let Err(e) = started {
                if let Some(s) = cell.lock().unwrap_or_else(|e| e.into_inner()).take() {
                    turn_away(s, tls.is_some(), "the service has no thread to answer on now: try again", "threads");
                }
                eprintln!("glyd service: no thread for a connection ({e}): it was answered 503");
            }
        }
    });
}

/// `--ollama-port PORT`: the service also listens there, for the programs that look for Ollama at its port, where that is another than its own (`own`) and is free. The address, the
/// key and the checks are the same.
fn also_on_ollamas_port(a: &Args, host: &str, own: u16, sv: &Arc<Server>, tls: Option<Arc<crate::server::tls::Tls>>) {
    let Some(p) = a.flag("ollama-port") else { return };
    let Some(port) = p.trim().parse::<u16>().ok().filter(|&p| p > 0) else {
        return eprintln!("glyd service: --ollama-port {p}: not a port (Ollama's is 11434)");
    };
    if port == own {
        return;
    }
    match TcpListener::bind(format!("{host}:{port}")) {
        Ok(l) => {
            take_connections(l, sv, tls);
            eprintln!("glyd service: also listening on port {port}, for programs that look for Ollama there");
        }
        Err(e) => eprintln!("glyd service: port {port}: {e}: programs that look for Ollama there do not find Glyd"),
    }
}

// ---- the commands ----------------------------------------------------------------------------------------------------------------------------------------------

/// The port the service commands look at: --port, else GLYD_SERVICE_PORT, else the config file's (`[global]`'s `port`, which the service starts on), else the default.
pub(crate) fn port_of(a: &Args) -> Result<u16, String> {
    let env = |k: &str| std::env::var(k).ok();
    match a.flag("port") {
        Some(p) => p.parse().map_err(|_| format!("--port {p}: not a port")),
        None => match std::env::var("GLYD_SERVICE_PORT").ok().filter(|v| !v.is_empty()) {
            Some(p) => p.parse().map_err(|_| format!("GLYD_SERVICE_PORT={p}: not a port")),
            None => match crate::config::File::load(a, &env)?.global.iter().rev().find(|(n, _)| *n == "port") {
                Some((_, Some(p))) => p.parse().map_err(|_| format!("the config file's port, {p}: not a port")),
                _ => Ok(DEFAULT_PORT),
            },
        },
    }
}

/// Why the words `pos` of a `glyd service` are refused in a shell of the agent's, where `key` is what the environment has for it: they change what runs in the background, or
/// what starts at login. None: they look at it alone, or this is no such shell.
fn agents(pos: &[String], key: Option<std::ffi::OsString>) -> Option<String> {
    let word = pos.get(1)?.as_str();
    let changes = matches!(word, "install" | "uninstall" | "start" | "stop" | "restart") || word == "login" && pos.len() > 2;
    changes.then(|| crate::cmdtable::for_the_person(&format!("glyd service {word}"), key)).flatten()
}

/// `glyd service [--port N] [--host H] [--keep-alive 5m|never] [--max-loaded N] [--context N] [--users N]`: the service, in the foreground (what the user unit runs).
pub fn run(a: &Args) -> i32 {
    if let Some(why) = agents(&a.pos, std::env::var_os(crate::code::WAY_KEY)) {
        eprintln!("{why}");
        return 1;
    }
    // (an `install`, `uninstall`, `status` or `stop` is a word after the command)
    match a.pos.get(1).map(String::as_str) {
        Some("install") => return install(a),
        Some("uninstall") => return uninstall(a),
        Some("status") => return ps(a),
        Some("stop") => return stop_service(a),
        Some("start") => return start_service(a, false),
        Some("restart") => return start_service(a, true),
        Some("login") => return login(a),
        Some("pin") => return pin(a, true),
        Some("unpin") => return pin(a, false),
        Some("sleep") => return sleep_or_wake(a, true),
        Some("wake") => return sleep_or_wake(a, false),
        Some(other) => {
            eprintln!(
                "glyd service: {other}: install, uninstall, status, start, stop, restart, login on, login off, pin MODEL, unpin MODEL, sleep MODEL or wake MODEL (no word: run the service here)"
            );
            return 1;
        }
        None => {}
    }
    // (`glyd code`'s own service, which ends when that does)
    let for_agent = crate::code::has_starter();
    // started by the scheduled task of Windows: no console window of its own to keep
    #[cfg(windows)]
    if a.has("background") {
        extern "system" {
            fn FreeConsole() -> i32;
        }
        // SAFETY: FreeConsole takes no argument and only detaches this process from its console.
        unsafe {
            FreeConsole();
        }
    }
    let usual_max = if NvidiaSmi.free_bytes().is_some() { MAX_LOADED_BY_MEMORY } else { DEFAULT_MAX_LOADED };
    // (a model that an agent works on stays until its room is needed)
    let usual_keep = if for_agent { None } else { Some(DEFAULT_KEEP_ALIVE) };
    let (keep_alive, max_loaded) = match (a.flag("keep-alive").map_or(Ok(usual_keep), parse_duration), a.num("max-loaded", usual_max)) {
        (Ok(k), Ok(m)) => (k, m),
        (Err(e), _) => {
            eprintln!("glyd service: --keep-alive {e}");
            return 1;
        }
        (_, Err(e)) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    let port = match port_of(a) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    let host = a.flag("host").unwrap_or("127.0.0.1").to_string();
    // (the checks of Host and Origin stay on for any address of this computer's own, a loopback one the user names included: an address that is not is the user's word to open it)
    let local_only = crate::server::is_loopback_addr(&host);
    let key = api_key();
    if let Some(why) = crate::server::bind_refusal(&host, key.is_some(), a.has("insecure-no-auth")) {
        eprintln!("glyd service: {why}");
        return 1;
    }
    // (the config file's tool servers, which each model's server connects to: what would stop those at their start stops this one)
    if let Some(m) = crate::config::current().and_then(|r| r.file.mcp.as_ref()) {
        if let Some(why) = m.refusal(&host, key.is_some()).or_else(|| m.check(&|k| std::env::var(k).ok()).err()) {
            eprintln!("glyd service: {why}");
            return 1;
        }
    }
    match crate::server::parse_access(a.flag("allowed-origins"), a.flag("allowed-hosts")) {
        Ok(x) => crate::server::set_access(x),
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    }
    // (TLS on the service's own listener: the files checked here, before anything loads; renewed files are loaded on SIGHUP and when they change)
    let tls = match crate::server::tls::configure(&|k| a.flag(k).map(str::to_string), "glyd service") {
        Ok(on) => on,
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    let scheme = if tls { "https" } else { "http" };
    // (what every model's server would refuse at its start is refused here, once: a chat template file that does not parse, a default for it that is not one)
    // (Glyd Code's own service leaves out what was saved and is refused: `leave_out`, below)
    if let Err(r) = crate::cli::template_check(a).or_else(|r| if for_agent { Ok(()) } else { Err(r) }) {
        eprintln!("glyd service: {}{}", r.what, if r.fix.is_empty() { String::new() } else { format!(". {}", r.fix) });
        return 1;
    }
    // (and each model's section of the config file, for the same)
    let mut models = Models::of(crate::config::current(), a);
    crate::own_folder::of_the_file(&mut models.file);
    models.usual_max = usual_max;
    if for_agent {
        models.for_an_agent();
        models.leave_out(&crate::config::ident);
        models.left.iter().for_each(|l| eprintln!("glyd service: {}", l.words()));
    }
    if let Err(why) = models.check(&crate::config::ident) {
        eprintln!("glyd service: {why}");
        return 1;
    }
    // (llama.cpp's router's: the memory a load leaves free, how long an unloaded model's program is given to end, whether a request loads its model)
    let (margin, stop_grace, autoload) = match router_options(a) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    // (Ollama's bound of the requests that wait for their model, and LocalAI's busy timeout)
    let (max_queue, busy_timeout) = match queue_options(a) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    // (the wait for a place among the loaded models is the models' own wait for their turn, `--waiting-timeout`, where it is given: #578)
    let wait_for_room = match wait_for_room_of(a) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    let sleep_memory = match a.flag("sleep-memory").map_or(Ok(0.0), |t| t.trim().parse::<f64>().map_err(|_| t.to_string())) {
        Ok(gib) if (0.0..=4096.0).contains(&gib) => (gib * (1u64 << 30) as f64) as u64,
        Ok(_) | Err(_) => {
            eprintln!("glyd service: --sleep-memory {}: a number of GiB, 0 or more", a.flag("sleep-memory").unwrap_or(""));
            return 1;
        }
    };
    let agents: Arc<for_agents::Agents> = Arc::default();
    let launcher: Box<dyn Launcher> = match for_agent {
        true => Box::new(crate::code::ForAgent::new(stop_grace)),
        false => {
            // (they end with this service however it ends: one that was killed left them behind, with the memory of the graphics card)
            let plain = Processes { stop: stop_grace, held: true, degrade: None };
            Box::new(for_agents::ByWho { plain: Box::new(plain), agent: Box::new(crate::code::ForAgent::new(stop_grace)), agents: agents.clone() })
        }
    };
    let pool = Pool::new(launcher, Box::new(NvidiaSmi), Config { keep_alive, max_loaded, margin, wait_for_room, autoload, max_queue, busy_timeout })
        .with_sleep(sleep_memory)
        .with_agents(agents);
    let secret = match ensure_secret() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("glyd service: no secret for this account's commands: {e}");
            return 1;
        }
    };
    // (one address's share of the connections, where the operator gives one: --max-connections-per-address)
    match a.flag("max-connections-per-address").map(|_| a.num::<usize>("max-connections-per-address", 0)).transpose() {
        Ok(per) => crate::server::conns::set_shares(per, None),
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    }
    // (one client address as the shares count it: an IPv6 client by its prefix)
    match crate::cli::v6_prefix_of(a) {
        Ok(bits) => crate::server::conns::set_v6_prefix(bits),
        Err(r) => {
            eprintln!("glyd service: {}", r.what);
            return 1;
        }
    }
    let manifest = Manifest::load();
    let scan_with = manifest.clone();
    let local = Box::new(move || models::scan(&crate::hub::hub_cache(), &scan_with));
    let admin =
        Admin { store: Store::of_env(), allow_pull: a.has("allow-pull"), remote: a.has("allow-remote-manage"), unsigned_local: a.has("allow-unsigned-local") };
    let (allow_pull, remote, unsigned_local) = (admin.allow_pull, admin.remote, admin.unsigned_local);
    // (how long a slow reader of an answer is waited for: the answers go to their readers from here)
    if let Err(r) = crate::cli::write_rule(a) {
        eprintln!("glyd service: {}. {}", r.what, r.fix);
        return 1;
    }
    let (bound, stop, sv) = match serve_with(
        &format!("{host}:{port}"),
        pool,
        manifest,
        local,
        key.clone(),
        secret,
        local_only,
        models,
        admin,
        crate::server::tls::current(),
        crate::server::Times::default(),
        crate::server::conns::Conns::new(crate::server::conns::service_limits("glyd service")),
    ) {
        Ok(x) => x,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            let who = port_owner(port).map_or("another program".to_string(), |w| w);
            eprintln!("glyd service: port {port} is in use by {who}. Stop it, or give the service another port: glyd service --port N (glyd ps, stop and run take --port N or GLYD_SERVICE_PORT=N too).");
            return 1;
        }
        Err(e) => {
            eprintln!("glyd service: {host}:{port}: {e}");
            return 1;
        }
    };
    let _ = sv.said.set(Said { access: a.has("access-log"), metrics: a.has("metrics-no-auth") });
    also_on_ollamas_port(a, &host, bound.port(), &sv, crate::server::tls::current());
    if let Some(h) = a.flag("host").filter(|h| !local_only && !h.is_empty()) {
        eprintln!(
            "glyd service: listening on {h}: anyone who can reach this computer's network address can send the models prompts{} {}",
            if tls {
                ", over TLS (--tls-cert)."
            } else {
                ", and the traffic is plain HTTP, not encrypted (serve TLS with --tls-cert and --tls-key, or use a VPN or an SSH tunnel)."
            },
            if key.is_some() {
                "The API key guards /v1 only."
            } else {
                "There is NO API key (--insecure-no-auth): set one with GLYD_API_KEY=KEY (in the environment, not on the command line)."
            }
        );
    }
    eprintln!(
        "glyd service: listening on {scheme}://{bound} (models load on request, unload after {} idle, up to {max_loaded} held; log of each: {})",
        keep_alive.map_or("never".to_string(), human),
        crate::os::tilde(&log_dir())
    );
    if allow_pull || remote {
        eprintln!(
            "glyd service: {}{} ({})",
            if allow_pull { "a request may pull a model from the Hub" } else { "" },
            match (allow_pull, remote) {
                (true, true) => ", and requests that manage the models are taken from other computers",
                (false, true) => "requests that manage the models are taken from other computers",
                _ => "",
            },
            if unsigned_local {
                "Ollama's own routes from this computer need no secret, every other such request carries it"
            } else {
                "each such request carries this account's secret"
            }
        );
    }
    if unsigned_local {
        eprintln!(
            "glyd service: Ollama's clients on this computer may pull, delete, create and copy models without the account's secret (--allow-unsigned-local): any program or user of this computer that reaches the port can; from another computer the secret is still needed"
        );
    }
    if for_agent {
        let windows = crate::code::Windows::new(stop.clone());
        let _ = sv.windows.set(windows.clone());
        crate::code::when_starter_ends(move || windows.starter_left());
    }
    // SIGTERM: no new requests, the ones in flight finish (up to --drain-timeout seconds), the models are unloaded, the process ends
    let drain_bound = match a.num("drain-timeout", crate::ops::DRAIN_SECONDS) {
        Ok(n) => Duration::from_secs(n),
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    let held = sv.clone();
    let drain_delay = match a.num("drain-delay", 0u64) {
        Ok(n) => Duration::from_secs(n),
        Err(e) => {
            eprintln!("glyd service: {e}");
            return 1;
        }
    };
    crate::ops::drain_on_sigterm(sv.life.clone(), drain_delay, drain_bound, move |_| held.pool.shutdown());
    while !stop.load(std::sync::atomic::Ordering::SeqCst) {
        std::thread::sleep(Duration::from_millis(200));
    }
    std::thread::sleep(Duration::from_millis(200)); // (the answer to the stop request goes out first)
    sv.pool.shutdown();
    0
}

/// The service's options of llama.cpp's router: `--models-memory-margin MIB` (the memory a load leaves free beside a model: 768 MiB where not given),
/// `--stop-timeout SECS` (how long an unloaded model's program is given to end on its own before it is killed: none where not given) and
/// `--no-models-autoload` (a request does not load its model; `?autoload=true` on it does). Err: the refusal, in words.
fn router_options(a: &Args) -> Result<(u64, Duration, bool), String> {
    let margin = match a.flag("models-memory-margin") {
        None => DEFAULT_MARGIN,
        Some(t) => t.trim().parse::<u64>().map(|mib| mib << 20).map_err(|_| format!("--models-memory-margin {t}: not a number of MiB"))?,
    };
    let stop = match a.flag("stop-timeout") {
        None => Duration::ZERO,
        Some(t) => Duration::from_secs(t.trim().parse::<u64>().map_err(|_| format!("--stop-timeout {t}: not a number of seconds"))?),
    };
    Ok((margin, stop, !a.has("no-models-autoload")))
}

/// `--max-queue N` (Ollama's `OLLAMA_MAX_QUEUE`: the most requests that wait for their model; none where not given) and `--busy-timeout SECS` (LocalAI's: a
/// model busy with a request that long is ended; none where not given, or 0). Err: the refusal, in words.
/// How long a request waits for a place where every loaded model is in use (`Config::wait_for_room`): the operator's `--waiting-timeout SECS`, the same bound
/// a model's server holds a request to while it waits for its turn (0: no bound), else 30 seconds.
fn wait_for_room_of(a: &Args) -> Result<Duration, String> {
    match a.flag("waiting-timeout") {
        None => Ok(DEFAULT_WAIT_FOR_ROOM),
        Some(t) => match t.trim().parse::<u64>() {
            Ok(0) => Ok(NO_END),
            Ok(n) => Ok(Duration::from_secs(n)),
            Err(_) => Err(format!("--waiting-timeout {t}: not a number of seconds")),
        },
    }
}

/// A wait with no bound, as a time a wait can be given (a year).
const NO_END: Duration = Duration::from_secs(365 * 24 * 3600);

fn queue_options(a: &Args) -> Result<(Option<usize>, Option<Duration>), String> {
    let queue = match a.flag("max-queue") {
        None => None,
        Some(t) => Some(t.trim().parse::<usize>().ok().filter(|&n| n >= 1).ok_or(format!("--max-queue {t}: not a number of requests, 1 or more"))?),
    };
    let busy = match a.flag("busy-timeout") {
        None => None,
        Some(t) => {
            Some(t.trim().parse::<u64>().map_err(|_| format!("--busy-timeout {t}: not a number of seconds"))?).filter(|&n| n > 0).map(Duration::from_secs)
        }
    };
    Ok((queue, busy))
}

fn service_key(a: &Args) -> Option<String> {
    let _ = a;
    api_key()
}

/// `glyd ps [--port N] [--json]`: what the service holds.
/// `glyd ps`'s lines for the models that sleep (the service's status, `sleeping`): each one's name, how long it has slept and the memory that holds
/// it (and where that memory is not locked, so the system may page it out); then the wakes so far and the last one's time. None where none sleeps
/// and none woke.
fn sleeping_lines(v: &serde_json::Value) -> Vec<String> {
    let mut out = Vec::new();
    let gib = |b: u64| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64);
    let sleeping = v["sleeping"].as_array().cloned().unwrap_or_default();
    if !sleeping.is_empty() {
        let total: u64 = sleeping.iter().filter_map(|s| s["bytes"].as_u64()).sum();
        let budget = v["sleep_memory_bytes"].as_u64().map_or(String::new(), |b| format!(" of {}", gib(b)));
        out.push(format!("Asleep (off the GPU, their weights held in the computer's memory: {}{budget}):", gib(total)));
        for s in &sleeping {
            out.push(format!(
                "  {}  asleep {}  {}{}",
                s["name"].as_str().unwrap_or(""),
                human(Duration::from_secs(s["asleep_secs"].as_u64().unwrap_or(0))),
                gib(s["bytes"].as_u64().unwrap_or(0)),
                if s["locked"] == serde_json::Value::Bool(false) { "  (not locked: the system may page it out)" } else { "" }
            ));
        }
    }
    if let (Some(n), Some(last)) = (v["wakes"].as_u64().filter(|&n| n > 0), v["last_wake_secs"].as_f64()) {
        out.push(format!("Woken {n} time{}: the last load from sleep took {last:.1} s.", if n == 1 { "" } else { "s" }));
    }
    out
}

pub fn ps(a: &Args) -> i32 {
    let port = match port_of(a) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("glyd ps: {e}");
            return 1;
        }
    };
    // (the key goes on the connection the service proved the secret on: nothing can take the port between the check and the request)
    let sent = match read_secret() {
        Some(secret) => {
            send_proved(("127.0.0.1", port), &secret, Role::Service, "GET", "/v1/glyd/service", None, service_key(a).as_deref(), None, Duration::from_secs(3))
        }
        None => Err(match get(("127.0.0.1", port), "/health", None, Duration::from_millis(800)) {
            Ok(_) => NotSent::Unproved,
            Err(e) => NotSent::Silent(e),
        }),
    };
    let (code, body) = match sent {
        Ok(x) => x,
        Err(NotSent::Failed(e)) => {
            eprintln!("glyd ps: {e}");
            return 1;
        }
        Err(e) => {
            eprintln!("{}", unsent_words("glyd ps", port, &e));
            if let Some(l) = crate::update_check::staged_line() {
                eprintln!("{l}");
            }
            return 1;
        }
    };
    if code != 200 {
        eprintln!("glyd ps: the service answered {code}: {}", body.trim());
        return 1;
    }
    if a.has("json") {
        println!("{body}");
        return 0;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&body) else {
        eprintln!("glyd ps: port {port} is not a glyd service");
        return 1;
    };
    let secs = |x: Option<&serde_json::Value>| x.and_then(|x| x.as_u64()).map(|s| human(Duration::from_secs(s)));
    let models = v["models"].as_array().cloned().unwrap_or_default();
    println!(
        "glyd service on port {port}, up {}; models unload after {} idle, {} held at most",
        secs(v.get("up_secs")).unwrap_or_default(),
        secs(v.get("keep_alive_secs")).unwrap_or("never".into()),
        v["max_loaded"]
    );
    // (a release downloaded and checked beside this install, which glyd update puts in place: src/update_check.rs)
    if let Some(l) = crate::update_check::staged_line() {
        println!("{l}");
    }
    let asleep = sleeping_lines(&v);
    if models.is_empty() {
        println!("No model is loaded: the first request that names one loads it.");
        asleep.iter().for_each(|l| println!("{l}"));
        return 0;
    }
    let w = models.iter().map(|m| m["name"].as_str().unwrap_or("").len()).max().unwrap_or(4).max(4);
    println!("{:<w$}  {:>8}  {:>8}  {:>8}  {:>6}  {:>9}  UNLOADS IN", "NAME", "LOADED", "IDLE", "REQUESTS", "ACTIVE", "GPU");
    for m in &models {
        println!(
            "{:<w$}  {:>8}  {:>8}  {:>8}  {:>6}  {:>9}  {}",
            m["name"].as_str().unwrap_or(""),
            secs(m.get("loaded_secs")).unwrap_or_default(),
            secs(m.get("idle_secs")).unwrap_or_default(),
            m["requests"].to_string(),
            m["in_flight"].to_string(),
            m["gpu_bytes"].as_u64().map_or("-".to_string(), |b| format!("{:.1} GiB", b as f64 / (1u64 << 30) as f64)),
            match (m["pinned"].as_bool(), secs(m.get("unload_in_secs")), m["keep_alive_secs"].is_null(), m["in_flight"].as_u64()) {
                (Some(true), ..) => "pinned".to_string(),
                (_, Some(t), ..) => t,
                (_, None, true, Some(0)) => "never".to_string(),
                _ => "-".to_string(),
            }
        );
    }
    asleep.iter().for_each(|l| println!("{l}"));
    // (GPU memory another program took while a model is served, as its server says it; and a model loaded at a shorter context than it was to have)
    for m in &models {
        if m["answering"] == serde_json::Value::Bool(false) {
            println!("{}: its server did not answer the service within {:.1} s (busy, or stuck)", m["name"].as_str().unwrap_or(""), MODEL_ASK.as_secs_f64());
        }
        if let Some(w) = m["gpu_pressure"]["words"].as_str() {
            println!("{}: {w}", m["name"].as_str().unwrap_or(""));
        }
        if let Some(w) = reduced_words(&m["context_reduced"]) {
            println!("{}: {w}", m["name"].as_str().unwrap_or(""));
        }
    }
    0
}

/// What `glyd ps` says of a model loaded at a shorter context than it was to have (the status's `context_reduced`): None where it was not.
pub fn reduced_words(v: &serde_json::Value) -> Option<String> {
    let (from, to) = (v["from"].as_u64()?, v["to"].as_u64()?);
    Some(format!("context reduced from {from} to {to} tokens: its load at {from} found too little GPU memory"))
}

/// `glyd stop MODEL | --all [--port N]`: the model unloaded now (the service stays).
pub fn stop(a: &Args) -> i32 {
    let port = match port_of(a) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("glyd stop: {e}");
            return 1;
        }
    };
    let body = match (a.pos.get(1), a.has("all")) {
        (Some(m), false) => {
            // (the name `glyd ps` shows, or a short name or a Hub id, which is the loaded model's `model`)
            let given = models::resolve(m, &Manifest::load()).ok().flatten().map_or(m.clone(), |r| r.model());
            serde_json::json!({"model": given, "name": m}).to_string()
        }
        (None, true) => "{\"all\":true}".to_string(),
        _ => {
            eprintln!("glyd stop: a model's name (glyd ps shows them), or --all. glyd service stop ends the service itself.");
            return 1;
        }
    };
    let Some(secret) = read_secret() else {
        eprintln!("glyd stop: the service of this account is not running on port {port}");
        return 1;
    };
    let auth = control_auth(&secret, port, "POST", "/v1/glyd/unload", &body, now_secs());
    match send_proved(
        ("127.0.0.1", port),
        &secret,
        Role::Service,
        "POST",
        "/v1/glyd/unload",
        Some(&body),
        service_key(a).as_deref(),
        Some(&auth),
        Duration::from_secs(60),
    ) {
        Ok((200, b)) => {
            let n = serde_json::from_str::<serde_json::Value>(&b).ok().and_then(|v| v["unloaded"].as_u64()).unwrap_or(0);
            if n == 0 {
                eprintln!("glyd stop: no idle model of that name is loaded (glyd ps shows what is; one in use is left until it is done)");
                return 1;
            }
            println!("Unloaded {n} model{}", if n == 1 { "" } else { "s" });
            0
        }
        Ok((code, b)) => {
            eprintln!("glyd stop: the service answered {code}: {}", b.trim());
            1
        }
        Err(e) => {
            eprintln!("{}", unsent_words("glyd stop", port, &e));
            1
        }
    }
}

/// The service of this account asked something of its models (`glyd tune`): its answer, or None where it does not run or refuses.
fn asked(a: &Args, method: &str, path: &str, body: Option<&str>, wait: Duration) -> Option<serde_json::Value> {
    let (port, secret) = (port_of(a).ok()?, read_secret()?);
    let auth = body.map(|b| control_auth(&secret, port, method, path, b, now_secs()));
    let sent = send_proved(("127.0.0.1", port), &secret, Role::Service, method, path, body, service_key(a).as_deref(), auth.as_deref(), wait);
    sent.ok().filter(|(code, _)| *code == 200).and_then(|(_, b)| serde_json::from_str(&b).ok())
}

/// The idle models that this account's service holds on the card, unloaded: their names, for `bring_back`. A request that names one meanwhile loads it again, as ever.
pub(crate) fn make_way(a: &Args) -> Vec<String> {
    let Some(v) = asked(a, "GET", "/v1/glyd/service", None, Duration::from_secs(3)) else { return Vec::new() };
    let idle = v["models"].as_array().into_iter().flatten().filter(|m| m["in_flight"].as_u64() == Some(0)).filter_map(|m| m["model"].as_str());
    let unload =
        |m: &&str| asked(a, "POST", "/v1/glyd/unload", Some(&serde_json::json!({"model": m, "name": m}).to_string()), Duration::from_secs(60)).is_some();
    idle.filter(unload).map(str::to_string).collect()
}

/// The models `make_way` unloaded, loaded again.
pub(crate) fn bring_back(a: &Args, models: &[String]) {
    for m in models {
        let _ = asked(a, "POST", "/v1/glyd/load", Some(&serde_json::json!({"model": m}).to_string()), Duration::from_secs(1800));
    }
}

/// The port `glyd serve` answers on where `--port` does not say another: its own default (the KV files' routes are a model server's, not the service's).
const SERVE_PORT: u16 = 8000;

/// `glyd kv save NAME` and `glyd kv restore NAME` (#594): the path and the JSON body of the request to `glyd serve`'s KV files' routes. A save names its
/// conversation as the routes take it: `--prompt TEXT` (the completions route's prompt), or `--messages FILE` (a JSON array of chat messages, `-` the
/// standard input), with `--cache-salt S` where its requests had one. Err: what is missing, in words.
fn kv_request(a: &Args, read: &dyn Fn(&str) -> std::io::Result<String>) -> Result<(&'static str, String), String> {
    let (word, name) = match (a.pos.get(1).map(String::as_str), a.pos.get(2)) {
        (Some(w @ ("save" | "restore")), Some(n)) => (w, n),
        _ => return Err("save NAME or restore NAME (the file NAME.glydkv in the directory glyd serve --kv-file-dir names)".into()),
    };
    let mut body = serde_json::json!({ "name": name });
    if word == "restore" {
        if a.has("prompt") || a.has("messages") || a.has("cache-salt") {
            return Err("restore takes a name only: the file says its conversation and its scope".into());
        }
        return Ok(("/v1/glyd/kv/restore", body.to_string()));
    }
    match (a.flag("prompt"), a.flag("messages")) {
        (Some(p), None) => body["prompt"] = p.into(),
        (None, Some(f)) => {
            let text = read(f).map_err(|e| format!("--messages {f}: {e}"))?;
            let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("--messages {f}: not JSON: {e}"))?;
            // (a file of the chat route's whole request is taken too: its messages)
            let m = if v.is_array() { v } else { v.get("messages").cloned().unwrap_or(serde_json::Value::Null) };
            if !m.is_array() {
                return Err(format!("--messages {f}: a JSON array of chat messages (or a chat request with \"messages\")"));
            }
            body["messages"] = m;
        }
        _ => {
            return Err(
                "save names its conversation: --prompt TEXT, or --messages FILE (a JSON array of chat messages; - reads them from the standard input)".into()
            )
        }
    }
    if let Some(salt) = a.flag("cache-salt") {
        body["cache_salt"] = salt.into();
    }
    Ok(("/v1/glyd/kv/save", body.to_string()))
}

/// `glyd kv save NAME` and `glyd kv restore NAME [--port N]`: a conversation's KV blocks saved by `glyd serve` on this computer to its `--kv-file-dir`, or
/// restored from there into its host tier (docs/serve-api.md, A conversation's KV blocks in a file). The request carries this account's secret, as
/// `glyd stop`'s.
pub fn kv(a: &Args) -> i32 {
    let read = |f: &str| if f == "-" { std::io::read_to_string(std::io::stdin()) } else { std::fs::read_to_string(f) };
    let (path, body) = match kv_request(a, &read) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("glyd kv: {e}");
            return 1;
        }
    };
    let port = match a.flag("port") {
        Some(p) => match p.parse::<u16>() {
            Ok(p) => p,
            Err(_) => {
                eprintln!("glyd kv: --port {p}: not a port");
                return 1;
            }
        },
        None => SERVE_PORT,
    };
    let Some(secret) = read_secret() else {
        eprintln!("glyd kv: this account has no secret yet (glyd service makes it); the KV files' routes are the account's own");
        return 1;
    };
    match kv_send(port, &secret, api_key().as_deref(), path, &body) {
        Ok((200, b)) => {
            let v: serde_json::Value = serde_json::from_str(&b).unwrap_or_default();
            let n = |k: &str| v[k].as_u64().unwrap_or(0);
            if path.ends_with("save") {
                println!(
                    "Saved {} of the conversation's {} tokens ({} blocks, {} bytes, {}) as {}",
                    n("tokens"),
                    n("of_tokens"),
                    n("blocks"),
                    n("bytes"),
                    v["form"].as_str().unwrap_or("?"),
                    v["name"].as_str().unwrap_or("?")
                );
            } else {
                println!(
                    "Restored {} tokens ({} blocks) from {}: a request that begins with them finds them",
                    n("tokens"),
                    n("blocks"),
                    v["name"].as_str().unwrap_or("?")
                );
            }
            0
        }
        Ok((code, b)) => {
            eprintln!("glyd kv: the server answered {code}: {}", b.trim());
            1
        }
        Err(e) => {
            eprintln!("glyd kv: {e}");
            1
        }
    }
}

/// `glyd kv`'s request (`path`, `body`) to `glyd serve` on `port`, with the API key `key` and the MAC of `secret`: sent only once the program on the port has
/// proved this account's secret as a `glyd serve` for 127.0.0.1 and that port (`challenge`); until then nothing but the challenge goes to it. Err: why nothing was sent, or the request
/// failed, in words.
fn kv_send(port: u16, secret: &str, key: Option<&str>, path: &str, body: &str) -> Result<(u16, String), String> {
    // (the request goes on the connection the proof came on: nothing can take the port between them)
    let auth = control_auth(secret, port, "POST", path, body, now_secs());
    send_proved(("127.0.0.1", port), secret, Role::Serve, "POST", path, Some(body), key, Some(&auth), Duration::from_secs(600)).map_err(|e| match e {
        NotSent::Unproved => format!(
            "something answers on port {port}, but it does not prove this account's secret ({}): a glyd serve of another account, a glyd serve older than this glyd (restart it with this one), or another program. Nothing was sent to it",
            secret_path().display()
        ),
        NotSent::Silent(e) => format!("no glyd serve answered on port {port} ({e}); --port N names another"),
        e => e.words("glyd serve", port),
    })
}

/// `glyd service pin MODEL` and `glyd service unpin MODEL [--port N]`: the model kept loaded once it is loaded (not unloaded when idle, nor to make room), or let go
/// of again, for as long as the service runs; the config file's `pin` is what holds from its start. The request carries this account's secret, as `glyd stop`'s.
/// `glyd service sleep MODEL` and `glyd service wake MODEL`: a loaded model put to sleep now (off the GPU, its weights held in the computer's memory,
/// within `--sleep-memory`), and a model loaded again (from sleep, in the time its weights take from memory to the GPU). They carry this account's
/// secret, as `glyd service pin` does.
fn sleep_or_wake(a: &Args, sleep: bool) -> i32 {
    let (word, path) = if sleep { ("sleep", "/v1/glyd/sleep") } else { ("wake", "/v1/glyd/wake") };
    let Some(m) = a.pos.get(2) else {
        eprintln!("glyd service {word}: a model's name (glyd ps shows the loaded and the sleeping ones)");
        return 1;
    };
    let port = match port_of(a) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("glyd service {word}: {e}");
            return 1;
        }
    };
    let Some(secret) = read_secret() else {
        eprintln!("glyd service {word}: the service of this account is not running on port {port}");
        return 1;
    };
    let body = serde_json::json!({"model": m}).to_string();
    let auth = control_auth(&secret, port, "POST", path, &body, now_secs());
    // (a wake is a load: it answers when the model is ready)
    let wait = if sleep { Duration::from_secs(120) } else { Duration::from_secs(1800) };
    match send_proved(("127.0.0.1", port), &secret, Role::Service, "POST", path, Some(&body), service_key(a).as_deref(), Some(&auth), wait) {
        Ok((200, b)) => {
            let v = serde_json::from_str::<serde_json::Value>(&b).unwrap_or_default();
            match (sleep, v["was_asleep"].as_bool(), v["slept"].as_bool(), v["secs"].as_f64()) {
                (true, Some(true), ..) => println!("{m} was asleep already"),
                (true, ..) => {
                    println!("{m} sleeps: it is off the GPU, and its weights are held in the computer's memory until a request or glyd service wake {m}")
                }
                (false, _, Some(true), Some(t)) => println!("{m} is awake: loaded from sleep in {t:.1} s"),
                (false, _, _, Some(t)) => println!("{m} is loaded ({t:.1} s; it was not asleep)"),
                (false, ..) => println!("{m} is loaded"),
            }
            0
        }
        Ok((code, b)) => {
            let why = serde_json::from_str::<serde_json::Value>(&b).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string));
            eprintln!("glyd service {word}: {}", why.unwrap_or_else(|| format!("the service answered {code}: {}", b.trim())));
            1
        }
        Err(e) => {
            eprintln!("{}", unsent_words(&format!("glyd service {word}"), port, &e));
            1
        }
    }
}

fn pin(a: &Args, on: bool) -> i32 {
    let word = if on { "pin" } else { "unpin" };
    let Some(m) = a.pos.get(2) else {
        eprintln!("glyd service {word}: a model's name (glyd ls shows the downloaded ones)");
        return 1;
    };
    let port = match port_of(a) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("glyd service {word}: {e}");
            return 1;
        }
    };
    let Some(secret) = read_secret() else {
        eprintln!("glyd service {word}: the service of this account is not running on port {port}");
        return 1;
    };
    let body = serde_json::json!({"model": m, "pin": on}).to_string();
    let auth = control_auth(&secret, port, "POST", "/v1/glyd/pin", &body, now_secs());
    match send_proved(
        ("127.0.0.1", port),
        &secret,
        Role::Service,
        "POST",
        "/v1/glyd/pin",
        Some(&body),
        service_key(a).as_deref(),
        Some(&auth),
        Duration::from_secs(10),
    ) {
        Ok((200, b)) => {
            let loaded = serde_json::from_str::<serde_json::Value>(&b).ok().and_then(|v| v["loaded"].as_bool()).unwrap_or(false);
            match (on, loaded) {
                (true, true) => println!("{m} is pinned: it stays loaded until glyd stop names it or glyd service unpin {m}"),
                (true, false) => println!("{m} is pinned: once a request loads it, it stays loaded until glyd stop names it or glyd service unpin {m}"),
                (false, _) => println!("{m} is unpinned: it is unloaded when it has been idle for its keep-alive"),
            }
            0
        }
        Ok((code, b)) => {
            eprintln!("glyd service {word}: the service answered {code}: {}", b.trim());
            1
        }
        Err(e) => {
            eprintln!("{}", unsent_words(&format!("glyd service {word}"), port, &e));
            1
        }
    }
}

/// Whether nothing of this account's answers on `port`, looked at for up to `wait`. A service that was told to end answers until its models' servers have ended.
fn silent(port: u16, wait: Duration) -> bool {
    let until = Instant::now() + wait;
    while verified(port) {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    true
}

/// `glyd service stop`: the service ends (the models with it): through the user unit where there is one, else by asking it. It returns once the service is gone, so
/// that what comes next (a start, an update) does not meet the one that is ending.
fn stop_service(a: &Args) -> i32 {
    let port = port_of(a).unwrap_or(DEFAULT_PORT);
    // (one that still answers was not started by the service manager: it is asked, as where there is no unit)
    if installed() && manager_stop() && silent(port, Duration::from_secs(5)) {
        println!("The service is stopped (glyd service start starts it again)");
        return 0;
    }
    let Some(secret) = read_secret() else {
        eprintln!("glyd service stop: no service of this account is running on port {port}");
        return 1;
    };
    match shut_down(port, &secret, service_key(a).as_deref()) {
        Some(200) => {
            println!("{}", if silent(port, Duration::from_secs(60)) { "The service is stopped" } else { "The service is stopping: it still answers" });
            0
        }
        _ => {
            eprintln!("glyd service stop: no service is running on port {port}");
            1
        }
    }
}

// ---- the user-level service of each OS --------------------------------------------------------------------------------------------------------------------------

/// A word of a systemd unit's command line, quoted where it needs it.
pub fn systemd_quote(s: &str) -> String {
    if s.chars().any(|c| c.is_whitespace() || matches!(c, '"' | '\\' | '$' | '%')) {
        format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"").replace('%', "%%").replace('$', "$$"))
    } else {
        s.to_string()
    }
}

/// The user unit for systemd (`~/.config/systemd/user/glyd.service`).
pub fn systemd_unit(exe: &str, args: &[String]) -> String {
    let cmd: Vec<String> = std::iter::once(exe.to_string()).chain(["service".to_string()]).chain(args.iter().cloned()).map(|w| systemd_quote(&w)).collect();
    format!(
        "[Unit]\nDescription=Glyd: models loaded on request, unloaded when idle\nAfter=network.target\n\n[Service]\nExecStart={}\nRestart=on-failure\nRestartSec=3\n\n[Install]\nWantedBy=default.target\n",
        cmd.join(" ")
    )
}

fn xml(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// The launchd agent (`~/Library/LaunchAgents/com.getglyd.glyd.plist`).
/// `ProcessType` Interactive: someone waits for its answers. Without it launchd holds an agent back as housekeeping: its short sleeps last longer, and with
/// them every step of a model, which is waited for in such sleeps.
pub fn launchd_plist(exe: &str, args: &[String], log: &str) -> String {
    let words: String = std::iter::once(exe.to_string())
        .chain(["service".to_string()])
        .chain(args.iter().cloned())
        .map(|w| format!("    <string>{}</string>\n", xml(&w)))
        .collect();
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n  <key>Label</key>\n  <string>com.getglyd.glyd</string>\n  <key>ProgramArguments</key>\n  <array>\n{words}  </array>\n  <key>RunAtLoad</key>\n  <true/>\n  <key>KeepAlive</key>\n  <true/>\n  <key>ProcessType</key>\n  <string>Interactive</string>\n  <key>StandardOutPath</key>\n  <string>{log}</string>\n  <key>StandardErrorPath</key>\n  <string>{log}</string>\n</dict>\n</plist>\n",
        log = xml(log)
    )
}

fn unit_path() -> PathBuf {
    let home = PathBuf::from(crate::os::home());
    if cfg!(target_os = "macos") {
        home.join("Library/LaunchAgents/com.getglyd.glyd.plist")
    } else {
        std::env::var_os("XDG_CONFIG_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".config"))
            .join("systemd/user/glyd.service")
    }
}

/// The scheduled task that is the service on Windows: a task of this user alone, run at this user's logon with the user's own rights. `schtasks /SC ONLOGON`
/// makes a task for the logon of any user, which Task Scheduler takes from an administrator only (#904); a task given as XML whose logon trigger and principal
/// are this user is the user's own to make, from a standard account or an administrator's window that is not elevated.
const TASK: &str = "GlydService";

/// Where the service is started at logon when Task Scheduler refuses this user a task (a policy can): the value `GlydService` of this user's own Run key, which
/// no administrator is needed for either. Nothing stops or restarts it but the service itself (`glyd service stop` asks it).
const RUN_KEY: &str = "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run";

/// The command a task runs: the program and the service's flags, each quoted where it has a space (`--background` lets the service let go of the console it is started with).
pub fn task_command(exe: &str, flags: &[String]) -> String {
    std::iter::once(quoted(exe)).chain([task_arguments(flags)]).collect::<Vec<_>>().join(" ")
}

/// A word of a Windows command line as the program's C runtime reads it back (CommandLineToArgvW's rules): as it is where it has no space, tab or quote,
/// else between quotes, a quote in it after a backslash, and the backslashes before a quote or the end doubled (a JSON value of a flag has quotes).
pub fn quoted(w: &str) -> String {
    if !w.is_empty() && !w.contains([' ', '\t', '"']) {
        return w.to_string();
    }
    let (mut out, mut slashes) = (String::from("\""), 0);
    for c in w.chars() {
        match c {
            '\\' => slashes += 1,
            '"' => {
                out.push_str(&"\\".repeat(2 * slashes + 1));
                out.push('"');
                slashes = 0;
            }
            c => {
                out.push_str(&"\\".repeat(slashes));
                out.push(c);
                slashes = 0;
            }
        }
    }
    out.push_str(&"\\".repeat(2 * slashes));
    out.push('"');
    out
}

/// The task's arguments after the program: `service --background` and the service's flags.
fn task_arguments(flags: &[String]) -> String {
    ["service".to_string(), "--background".to_string()].into_iter().chain(flags.iter().map(|f| quoted(f))).collect::<Vec<_>>().join(" ")
}

/// Text in an XML element.
fn xml_text(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&apos;")
}

/// The task as Task Scheduler's XML: a logon trigger for `user` (its identifier, or DOMAIN\\NAME) alone, run as `user` with the token of the logon (InteractiveToken) and no
/// elevation (LeastPrivilege). Not what `schtasks /SC ONLOGON` leaves as it is: no limit on its time (Task Scheduler ends a task after 72 hours by default), started
/// and kept on batteries (by default a laptop on its battery neither starts it nor keeps it), and at a normal priority (7, below normal, by default).
pub fn task_xml(user: &str, exe: &str, flags: &[String]) -> String {
    let user = xml_text(user);
    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-16\"?>\r\n\
         <Task version=\"1.2\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\r\n\
         \x20 <RegistrationInfo>\r\n\
         \x20   <Description>Glyd's background service: models loaded on request, unloaded when idle (glyd service install; glyd service uninstall removes it)</Description>\r\n\
         \x20 </RegistrationInfo>\r\n\
         \x20 <Triggers>\r\n\
         \x20   <LogonTrigger>\r\n\
         \x20     <Enabled>true</Enabled>\r\n\
         \x20     <UserId>{user}</UserId>\r\n\
         \x20   </LogonTrigger>\r\n\
         \x20 </Triggers>\r\n\
         \x20 <Principals>\r\n\
         \x20   <Principal id=\"Author\">\r\n\
         \x20     <UserId>{user}</UserId>\r\n\
         \x20     <LogonType>InteractiveToken</LogonType>\r\n\
         \x20     <RunLevel>LeastPrivilege</RunLevel>\r\n\
         \x20   </Principal>\r\n\
         \x20 </Principals>\r\n\
         \x20 <Settings>\r\n\
         \x20   <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>\r\n\
         \x20   <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>\r\n\
         \x20   <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>\r\n\
         \x20   <AllowHardTerminate>true</AllowHardTerminate>\r\n\
         \x20   <AllowStartOnDemand>true</AllowStartOnDemand>\r\n\
         \x20   <Enabled>true</Enabled>\r\n\
         \x20   <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>\r\n\
         \x20   <Priority>5</Priority>\r\n\
         \x20 </Settings>\r\n\
         \x20 <Actions Context=\"Author\">\r\n\
         \x20   <Exec>\r\n\
         \x20     <Command>{}</Command>\r\n\
         \x20     <Arguments>{}</Arguments>\r\n\
         \x20   </Exec>\r\n\
         \x20 </Actions>\r\n\
         </Task>\r\n",
        xml_text(exe),
        xml_text(&task_arguments(flags))
    )
}

/// Text as UTF-16 (little-endian, after its byte-order mark), the encoding `schtasks /XML` reads a task's file in.
pub fn utf16_file(text: &str) -> Vec<u8> {
    [0xFF, 0xFE].into_iter().chain(text.encode_utf16().flat_map(u16::to_le_bytes)).collect()
}

/// The arguments of `schtasks` that make task `name` from the XML file `xml` (replacing one of that name).
pub fn schtasks_create_args(name: &str, xml: &str) -> Vec<String> {
    ["/Create", "/F", "/TN", name, "/XML", xml].iter().map(|s| s.to_string()).collect()
}

/// The arguments of `reg` that set this user's Run key's value `name` to `command`.
pub fn run_key_args(name: &str, command: &str) -> Vec<String> {
    ["add", RUN_KEY, "/v", name, "/t", "REG_SZ", "/d", command, "/f"].iter().map(|s| s.to_string()).collect()
}

/// This account as Task Scheduler is told it: its security identifier (S-1-5-21-...), which is the account whatever it is called (a name with letters of another
/// alphabet, a company's or a Microsoft account). DOMAIN\\NAME from the environment where `whoami` does not say it: over SSH the environment's domain is the
/// workgroup, a name Task Scheduler knows no account by.
fn this_user() -> String {
    let asked = crate::ops::beside("whoami").args(["/user", "/fo", "csv", "/nh"]).output().ok().filter(|o| o.status.success());
    if let Some(sid) = asked.and_then(|o| sid_in(&String::from_utf8_lossy(&o.stdout))) {
        return sid;
    }
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    match (var("USERDOMAIN"), var("USERNAME")) {
        (Some(d), Some(u)) => format!("{d}\\{u}"),
        (_, u) => u.unwrap_or_default(),
    }
}

/// The account's identifier in what `whoami /user /fo csv /nh` prints (`"pc\\name","S-1-5-21-..."`): the last field, where it is one.
fn sid_in(csv: &str) -> Option<String> {
    let sid = csv.trim().rsplit(',').next()?.trim_matches('"');
    (sid.starts_with("S-1-") && sid[4..].split('-').all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))).then(|| sid.to_string())
}

fn task_exists(name: &str) -> bool {
    sh("schtasks", &["/Query", "/TN", name])
}

/// The task's XML as Task Scheduler has it now; None where there is no such task. (Read by `schtasks`, which answers in tens of milliseconds: PowerShell's own
/// first start can take half a minute. What it writes is one byte or two a character by its version: the tags are ASCII either way.)
fn task_text(name: &str) -> Option<String> {
    let out = crate::ops::beside("schtasks").args(["/Query", "/TN", name, "/XML"]).output().ok().filter(|o| o.status.success())?;
    Some(out.stdout.iter().filter(|&&b| b != 0).map(|&b| char::from(b)).collect())
}

/// Whether a task's XML has a logon trigger that is not off (one that does not say is on).
fn starts_at_logon(xml: &str) -> bool {
    xml.split("<LogonTrigger").skip(1).any(|t| !t.split("</LogonTrigger>").next().unwrap_or_default().contains("<Enabled>false</Enabled>"))
}

/// A task's XML with its logon triggers on or off, the rest of it as it is; None where it has none, or where a letter is not plain ASCII, which `task_text`
/// does not read back as it was (a user's name, a path: `?` is what `schtasks` writes for a letter its code page lacks).
fn with_start_at_logon(xml: &str, on: bool) -> Option<String> {
    let xml = xml.trim_start_matches(['\u{ff}', '\u{fe}']);
    let body = xml.split_once("?>").map_or(xml, |(_, body)| body);
    if !xml.chars().all(|c| matches!(c, ' '..='~' | '\r' | '\n' | '\t')) || body.contains('?') {
        return None;
    }
    let mut parts = xml.split("<LogonTrigger>");
    let mut out = parts.next()?.to_string();
    let mut any = false;
    for part in parts {
        let (trigger, rest) = part.split_once("</LogonTrigger>")?;
        let trigger = trigger.replace("<Enabled>true</Enabled>", "").replace("<Enabled>false</Enabled>", "");
        // (the schema has it first)
        out += &format!("<LogonTrigger><Enabled>{on}</Enabled>{trigger}</LogonTrigger>{rest}");
        any = true;
    }
    any.then_some(out)
}

/// The task made from its XML.
fn task_create(name: &str, exe: &str, flags: &[String]) -> Result<(), String> {
    task_from(name, &task_xml(&this_user(), exe, flags))
}

/// A task made, or the one of that name changed, from XML written to a file of its own for `schtasks` to read and removed after; what `schtasks` said where it
/// refused. One that runs goes on.
fn task_from(name: &str, xml: &str) -> Result<(), String> {
    let file = std::env::temp_dir().join(format!("glyd-task-{}-{}.xml", std::process::id(), random_hex(4)));
    std::fs::write(&file, utf16_file(xml)).map_err(|e| format!("{}: {e}", file.display()))?;
    let args = schtasks_create_args(name, &file.to_string_lossy());
    let out = crate::ops::beside("schtasks").args(&args).output();
    let _ = std::fs::remove_file(&file);
    match out {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => Err(String::from_utf8_lossy(if o.stderr.is_empty() { &o.stdout } else { &o.stderr }).trim().to_string()),
        Err(e) => Err(format!("schtasks: {e}")),
    }
}

/// What PowerShell is told, for the service's task to be started by this program: `exe` (this program, never a path read from the task) with the arguments of the
/// task. Only where the task is the one `task_create` makes: in the scheduler's own folder (a name alone finds a task of any folder), one, this account's, and of
/// this program. (Read by PowerShell, whose words are not in a code page: `task_text`.)
fn task_run_script(exe: &str) -> String {
    let exe = exe.replace('\'', "''");
    [
        "$ErrorActionPreference = 'Stop'".to_string(),
        format!("$t = @(Get-ScheduledTask -TaskPath '\\' -TaskName '{TASK}'); if ($t.Count -ne 1) {{ exit 1 }}"),
        "$u = $t[0].Principal.UserId".to_string(),
        "if ($u -notlike 'S-1-*') { $u = (New-Object Security.Principal.NTAccount $u).Translate([Security.Principal.SecurityIdentifier]).Value }".to_string(),
        "if ($u -ne [Security.Principal.WindowsIdentity]::GetCurrent().User.Value) { exit 1 }".to_string(),
        format!("$a = @($t[0].Actions); if ($a.Count -ne 1 -or $a[0].Execute.Trim('\"') -ne '{exe}') {{ exit 1 }}"),
        format!("Start-Process -WindowStyle Hidden -FilePath '{exe}' -ArgumentList $a[0].Arguments"),
    ]
    .join("; ")
}

/// The service started by this program and not by Task Scheduler: with the flags `known` where this command has just made the task, else with the task's own. Never
/// with an administrator's rights, which it would keep until it is stopped and which the task does not have: said, with the command that runs it here on purpose.
fn run_from_here(known: Option<(&str, &[String])>) -> bool {
    if elevated() {
        eprintln!("Nobody is logged on at the desktop, so Task Scheduler starts nothing, and this window is an administrator's, whose rights the installed service does not get. It starts at the next logon; glyd service runs it in this window until then");
        return false;
    }
    match known {
        Some((exe, flags)) => start_detached(exe, flags),
        None => std::env::current_exe().is_ok_and(|exe| powershell(&task_run_script(&exe.to_string_lossy()))),
    }
}

/// Whether this program runs with an administrator's rights, or may (where `whoami` says nothing): its integrity level as `whoami /groups` lists it, high
/// (S-1-16-12288) or the system's (S-1-16-16384).
fn elevated() -> bool {
    match crate::ops::beside("whoami").args(["/groups", "/fo", "csv", "/nh"]).output() {
        Ok(o) if o.status.success() => high_integrity(&String::from_utf8_lossy(&o.stdout)),
        _ => true,
    }
}

fn high_integrity(groups: &str) -> bool {
    groups.contains("S-1-16-12288") || groups.contains("S-1-16-16384")
}

/// The port in the arguments of an installed service (its task's XML, its Run key's value): the one it was installed on, where that is not the default.
fn port_in(text: &str) -> Option<u16> {
    let digits: String = text.split("--port ").nth(1)?.chars().take_while(char::is_ascii_digit).collect();
    digits.parse().ok()
}

/// The task ended where it runs and removed.
fn task_delete(name: &str) -> bool {
    let _ = sh("schtasks", &["/End", "/TN", name]);
    sh("schtasks", &["/Delete", "/F", "/TN", name])
}

fn run_entry_exists(name: &str) -> bool {
    sh("reg", &["query", RUN_KEY, "/v", name])
}

fn run_entry_set(name: &str, command: &str) -> bool {
    let args = run_key_args(name, command);
    sh("reg", &args.iter().map(String::as_str).collect::<Vec<_>>())
}

fn run_entry_delete(name: &str) -> bool {
    sh("reg", &["delete", RUN_KEY, "/v", name, "/f"])
}

/// The service started now as the Run key starts it at logon: a process of its own, with no console, that outlives this command.
#[cfg(windows)]
fn start_detached(exe: &str, flags: &[String]) -> bool {
    use std::os::windows::process::CommandExt;
    // (DETACHED_PROCESS, CREATE_NEW_PROCESS_GROUP: no console, and no Ctrl-C of this one's; and not this one's pipes either, or a caller
    // reading this command's output to its end waits for the service)
    crate::os::win::without_inherited_std(|| {
        std::process::Command::new(exe)
            .args(["service", "--background"])
            .args(flags)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .creation_flags(0x0000_0008 | 0x0000_0200)
            .spawn()
            .is_ok()
    })
}

#[cfg(not(windows))]
fn start_detached(_exe: &str, _flags: &[String]) -> bool {
    false
}

fn installed() -> bool {
    if cfg!(windows) {
        task_exists(TASK) || run_entry_exists(TASK)
    } else {
        unit_path().is_file() || parked_unit().is_file()
    }
}

/// Where launchd's agent is while the service does not start at login (`glyd service login off`).
fn parked_unit() -> PathBuf {
    if cfg!(target_os = "macos") {
        log_dir().join("com.getglyd.glyd.plist")
    } else {
        unit_path()
    }
}

fn sh(prog: &str, args: &[&str]) -> bool {
    std::process::Command::new(prog).args(args).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status().is_ok_and(|s| s.success())
}

#[cfg(unix)]
fn uid() -> String {
    std::process::Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|u| !u.is_empty())
        .unwrap_or_else(|| "501".into())
}

#[cfg(not(unix))]
fn uid() -> String {
    String::new()
}

fn manager_stop() -> bool {
    if cfg!(windows) {
        sh("schtasks", &["/End", "/TN", TASK])
    } else if cfg!(target_os = "macos") {
        // (bootout may return before the program has ended, and until then a bootstrap of the same label is refused)
        let label = format!("gui/{}/com.getglyd.glyd", uid());
        let told = sh("launchctl", &["bootout", &label]);
        let until = Instant::now() + Duration::from_secs(60);
        while sh("launchctl", &["print", &label]) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(100));
        }
        told
    } else {
        sh("systemctl", &["--user", "stop", "glyd.service"])
    }
}

/// The installed service started as it was installed.
fn manager_start() -> bool {
    if cfg!(windows) {
        if task_exists(TASK) {
            return sh("schtasks", &["/Run", "/TN", TASK]);
        }
        // (the Run key's own command, as the logon would run it)
        let start = format!("Start-Process -WindowStyle Hidden cmd -ArgumentList '/c', (Get-ItemProperty '{}').{TASK}", RUN_KEY.replacen("HKCU", "HKCU:", 1));
        return powershell(&start);
    }
    if cfg!(target_os = "macos") {
        let unit = if unit_path().is_file() { unit_path() } else { parked_unit() };
        return sh("launchctl", &["bootstrap", &format!("gui/{}", uid()), &unit.to_string_lossy()]);
    }
    sh("systemctl", &["--user", "start", "glyd.service"])
}

/// The flags of this command that the service is started with.
fn service_flags(a: &Args) -> Vec<String> {
    let mut v = Vec::new();
    // (the port too where only GLYD_SERVICE_PORT names it: the unit does not have this shell's environment)
    if !a.has("port") {
        if let Ok(p) = port_of(a).map(|p| p.to_string()) {
            if p != DEFAULT_PORT.to_string() {
                v.extend(["--port".to_string(), p]);
            }
        }
    }
    for f in ["port", "host", "keep-alive", "max-loaded"] {
        if let Some(x) = a.flag(f) {
            v.push(format!("--{f}"));
            v.push(x.to_string());
        }
    }
    for f in ["allow-pull", "allow-remote-manage", "allow-unsigned-local"] {
        if a.has(f) {
            v.push(format!("--{f}"));
        }
    }
    // (a config file named here is the unit's too, by its whole path; the default one is found by the unit itself)
    if let Some(c) = a.flag("config") {
        v.extend([
            "--config".to_string(),
            if c == "none" { c.to_string() } else { std::path::absolute(c).map_or(c.to_string(), |p| p.to_string_lossy().into_owned()) },
        ]);
    }
    // (and what it passes on to each model's server)
    for (f, x) in worker_flags(a) {
        v.push(format!("--{f}"));
        // (a file's path as the unit finds it: the unit does not start in this directory)
        let file = f == "chat-template";
        v.extend(x.map(|x| if file { std::path::absolute(&x).map_or(x.clone(), |p| p.to_string_lossy().into_owned()) } else { x }));
    }
    v
}

/// `glyd service install [--port N] [--keep-alive T] ...`: the user-level service of this OS, started now and at every login. No administrator rights: it is the user's own unit.
fn install(a: &Args) -> i32 {
    let exe = match std::env::current_exe() {
        Ok(e) => e.to_string_lossy().into_owned(),
        Err(e) => {
            eprintln!("glyd service install: {e}");
            return 1;
        }
    };
    // (a unit has no API key: it is for this computer's own address; an address the user chose is run by hand, with GLYD_API_KEY in that shell's environment)
    if a.flag("host").is_some_and(|h| !crate::server::is_loopback_addr(h)) {
        eprintln!("glyd service install: not on {}: a unit started at login has no API key, and anyone who can reach that address could send the models prompts. Run it by hand there: GLYD_API_KEY=KEY glyd service --host ...", a.flag("host").unwrap_or(""));
        return 1;
    }
    let flags = service_flags(a);
    let path = unit_path();
    let _ = std::fs::create_dir_all(log_dir());
    if !cfg!(windows) {
        let text =
            if cfg!(target_os = "macos") { launchd_plist(&exe, &flags, &log_dir().join("service.log").to_string_lossy()) } else { systemd_unit(&exe, &flags) };
        if let Some(d) = path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Err(e) = std::fs::write(&path, text) {
            eprintln!("glyd service install: {}: {e}", path.display());
            return 1;
        }
    }
    let port = port_of(a).unwrap_or(DEFAULT_PORT);
    // (on Windows: whether the service was started from the Run key, so the messages below name the right way to look at it)
    let mut from_run_key = false;
    let ok = if cfg!(windows) {
        // (a scheduled task of this user, at this user's logon, and started now; where Task Scheduler refuses it, this user's Run key and a process started now)
        match task_create(TASK, &exe, &flags) {
            Ok(()) => {
                if run_entry_exists(TASK) {
                    run_entry_delete(TASK);
                }
                sh("schtasks", &["/Run", "/TN", TASK])
            }
            Err(why) => {
                println!(
                    "Task Scheduler would not make the task {TASK} for this account ({why}): the service starts at logon from this account's Run key ({RUN_KEY}, value {TASK}) instead"
                );
                if task_exists(TASK) {
                    println!("Note: a task {TASK} made by an administrator is there too and starts a second copy at logon: remove it from an administrator's window: schtasks /Delete /TN {TASK} /F");
                }
                if !run_entry_set(TASK, &task_command(&exe, &flags)) {
                    eprintln!(
                        "glyd service install: reg would not set the value {TASK} of {RUN_KEY}. Run the service by hand: glyd service{}",
                        flags.iter().map(|f| format!(" {f}")).collect::<String>()
                    );
                    return 1;
                }
                from_run_key = true;
                start_detached(&exe, &flags)
            }
        }
    } else if cfg!(target_os = "macos") {
        let domain = format!("gui/{}", uid());
        manager_stop();
        let _ = std::fs::remove_file(parked_unit());
        sh("launchctl", &["bootstrap", &domain, &path.to_string_lossy()])
    } else {
        sh("systemctl", &["--user", "daemon-reload"])
            && sh("systemctl", &["--user", "enable", "glyd.service"])
            && sh("systemctl", &["--user", "restart", "glyd.service"])
    };
    if !ok {
        eprintln!(
            "glyd service install: {} is written, but the system's service manager would not start it (no systemd user session here?). Run it with: glyd service{}",
            if from_run_key {
                format!("the value {TASK} of {RUN_KEY}")
            } else if cfg!(windows) {
                format!("the scheduled task {TASK}")
            } else {
                path.display().to_string()
            },
            flags.iter().map(|f| format!(" {f}")).collect::<String>()
        );
        return 1;
    }
    if came_up("install", port, from_run_key, Some((&exe, &flags))) {
        println!(
            "The service is running: http://127.0.0.1:{port} (models load on request and unload when idle; glyd ps shows them). It starts at login{}.",
            if cfg!(target_os = "linux") { "; loginctl enable-linger $USER makes it start at boot" } else { "" }
        );
        return 0;
    }
    1
}

/// Whether `is` comes true within `most`, looked at again every `pause`: by the clock and not by a count of looks, as Windows takes two seconds to say that
/// nothing listens on a port, and twenty looks of a quarter second each took 47.
fn within(most: Duration, pause: Duration, mut is: impl FnMut() -> bool) -> bool {
    let end = std::time::Instant::now() + most;
    loop {
        if is() {
            return true;
        }
        if std::time::Instant::now() + pause >= end {
            return false;
        }
        std::thread::sleep(pause);
    }
}

/// Whether the service that was just started answers on `port`; where it does not within five seconds, why, as far as the system says.
fn came_up(word: &str, port: u16, from_run_key: bool, known: Option<(&str, &[String])>) -> bool {
    let answers = |secs: u64| within(Duration::from_secs(secs), Duration::from_millis(250), || verified(port));
    if answers(5) {
        return true;
    }
    // (Windows, where nobody is logged on at the desktop, a computer reached over SSH: Task Scheduler says it ran the task and starts nothing, as the task has the
    // logon's own token. The service is started from here, and by the task from the next logon on. Just after a boot that has taken 13 s, and once more than 15)
    if cfg!(windows) && !from_run_key && port_owner(port).is_none() && run_from_here(known) && answers(40) {
        return true;
    }
    match port_owner(port) {
        Some(who) if !who.contains("glyd") => eprintln!("glyd service {word}: the service did not come up: port {port} is in use by {who}. Stop it, or install on another port: glyd service install --port N"),
        _ => eprintln!(
            "glyd service {word}: the service did not answer on port {port} yet: {}",
            if from_run_key {
                format!("its log is in {} (glyd service runs it here instead)", crate::os::tilde(&log_dir()))
            } else if cfg!(windows) {
                "schtasks /Query /TN GlydService /V /FO LIST".to_string()
            } else if cfg!(target_os = "macos") {
                "launchctl print gui/$(id -u)/com.getglyd.glyd".to_string()
            } else {
                "systemctl --user status glyd.service".to_string()
            }
        ),
    }
    false
}

/// `glyd service start` and `glyd service restart`: the installed service started with the flags it was installed with (stopped first, where `again`).
fn start_service(a: &Args, again: bool) -> i32 {
    let (word, port) = (if again { "restart" } else { "start" }, port_of(a).unwrap_or(DEFAULT_PORT));
    if !installed() {
        eprintln!("glyd service {word}: the service is not installed: glyd service install makes it one of this account's, started now and at login; glyd service runs it here");
        return 1;
    }
    if verified(port) {
        if !again {
            println!("The service is running: http://127.0.0.1:{port}");
            return 0;
        }
        if stop_service(a) != 0 {
            return 1;
        }
    }
    let from_run_key = cfg!(windows) && !task_exists(TASK);
    if !manager_start() {
        eprintln!("glyd service {word}: the system's service manager would not start it (no user session here?). glyd service runs it here");
        return 1;
    }
    if came_up(word, port, from_run_key, None) {
        println!("The service is running: http://127.0.0.1:{port}");
        return 0;
    }
    1
}

/// `glyd service login [on | off]`: whether the installed service starts at this account's login, and that it does or does not from now on; the one that runs goes
/// on running either way.
fn login(a: &Args) -> i32 {
    let Some(now) = at_login() else {
        println!("not installed");
        return i32::from(a.pos.len() > 2);
    };
    let want = match a.pos.get(2).map(String::as_str) {
        None => {
            println!("{}", if now { "on" } else { "off" });
            return 0;
        }
        Some("on") => true,
        Some("off") => false,
        Some(other) => {
            eprintln!("glyd service login: {other}: on or off");
            return 1;
        }
    };
    if want != now {
        if let Err(why) = set_at_login(want) {
            eprintln!("glyd service login: {why}");
            return 1;
        }
    }
    println!("{}", if want { "The service starts at login" } else { "The service does not start at login (glyd service start starts it)" });
    0
}

/// Whether the installed service starts at login; None where it is not installed.
pub(crate) fn at_login() -> Option<bool> {
    if !installed() {
        return None;
    }
    Some(if cfg!(windows) {
        // (no task: the Run key's entry, which is for the start at logon alone)
        task_text(TASK).is_none_or(|xml| starts_at_logon(&xml))
    } else if cfg!(target_os = "macos") {
        unit_path().is_file()
    } else {
        sh("systemctl", &["--user", "is-enabled", "--quiet", "glyd.service"])
    })
}

fn set_at_login(on: bool) -> Result<(), String> {
    let refused = |ok: bool, who: &str| if ok { Ok(()) } else { Err(format!("{who} would not change it")) };
    if cfg!(windows) {
        if !task_exists(TASK) {
            return Err(format!(
                "the service starts from this account's Run key ({RUN_KEY}), which is for its start at logon alone: glyd service uninstall takes it out"
            ));
        }
        // (the task is left as it is but for its trigger: one that runs goes on, and it can still be run by hand; by `schtasks`, as PowerShell's commands for
        // tasks can take over a minute to start)
        if let Some(xml) = task_text(TASK).and_then(|xml| with_start_at_logon(&xml, on)) {
            return task_from(TASK, &xml);
        }
        let flag = if on { "$true" } else { "$false" };
        let change = format!(
            "$ErrorActionPreference = 'Stop'; $t = Get-ScheduledTask -TaskName '{TASK}'; $t.Triggers | ForEach-Object {{ $_.Enabled = {flag} }}; Set-ScheduledTask -InputObject $t | Out-Null"
        );
        return refused(powershell(&change), "Task Scheduler");
    }
    if cfg!(target_os = "macos") {
        // (launchd starts every agent in ~/Library/LaunchAgents at login: one that is not to start is kept beside the service's logs, and started from there)
        let (from, to) = if on { (parked_unit(), unit_path()) } else { (unit_path(), parked_unit()) };
        if let Some(d) = to.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        return std::fs::rename(&from, &to).map_err(|e| format!("{}: {e}", to.display()));
    }
    refused(sh("systemctl", &["--user", if on { "enable" } else { "disable" }, "glyd.service"]), "systemd")
}

fn powershell(script: &str) -> bool {
    sh("powershell", &["-NoProfile", "-NonInteractive", "-Command", script])
}

/// The service at `port` asked to end, with the proof that this account asks; what it answers, None where nothing does.
fn shut_down(port: u16, secret: &str, key: Option<&str>) -> Option<u16> {
    let auth = control_auth(secret, port, "POST", "/v1/glyd/shutdown", "{}", now_secs());
    let sent = send_proved(("127.0.0.1", port), secret, Role::Service, "POST", "/v1/glyd/shutdown", Some("{}"), key, Some(&auth), Duration::from_secs(10));
    sent.ok().map(|r| r.0)
}

fn uninstall(a: &Args) -> i32 {
    if cfg!(windows) {
        let (task, entry) = (task_exists(TASK), run_entry_exists(TASK));
        if !task && !entry {
            println!("The service is not installed");
            return 0;
        }
        let value = || crate::ops::beside("reg").args(["query", RUN_KEY, "/v", TASK]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        let on = a.flag("port").is_none().then(|| task_text(TASK).or_else(value).and_then(|t| port_in(&t))).flatten();
        if task && !task_delete(TASK) {
            eprintln!("glyd service uninstall: schtasks would not remove the task {TASK}");
            return 1;
        }
        if entry {
            if !run_entry_delete(TASK) {
                eprintln!("glyd service uninstall: reg would not remove the value {TASK} of {RUN_KEY}");
                return 1;
            }
        }
        // (nothing ends a service that Task Scheduler did not start but the service itself: the Run key's, and a task's that this program started where nobody is
        // logged on, which `schtasks /End` leaves running. It is asked, where it is this account's)
        let port = on.unwrap_or_else(|| port_of(a).unwrap_or(DEFAULT_PORT));
        if let Some(secret) = read_secret() {
            let asked = shut_down(port, &secret, service_key(a).as_deref()) == Some(200);
            if !silent(port, Duration::from_secs(if asked { 60 } else { 5 })) {
                eprintln!("glyd service uninstall: it starts at no logon any more, but port {port} still answers: end that glyd.exe in the Task Manager");
                return 1;
            }
        }
        println!(
            "The service is stopped and removed ({})",
            match (task, entry) {
                (true, true) => format!("the scheduled task {TASK} and the value {TASK} of {RUN_KEY}"),
                (true, false) => format!("the scheduled task {TASK}"),
                _ => format!("the value {TASK} of {RUN_KEY}"),
            }
        );
        return 0;
    }
    if !installed() {
        println!("The service is not installed");
        return 0;
    }
    let path = if unit_path().is_file() { unit_path() } else { parked_unit() };
    if cfg!(target_os = "macos") {
        manager_stop();
    } else {
        sh("systemctl", &["--user", "disable", "--now", "glyd.service"]);
    }
    let _ = std::fs::remove_file(&path);
    if !cfg!(target_os = "macos") {
        sh("systemctl", &["--user", "daemon-reload"]);
    }
    println!("The service is stopped and removed ({})", path.display());
    0
}

// ---- `glyd run` attached to the service ------------------------------------------------------------------------------------------------------------------------

/// The flags of `glyd run` that are one process's own (its context, its GPU, its address): a run with one of them is not the service's.
const OWN_FLAGS: [&str; 17] = [
    "reasoning-budget",
    "context",
    "ctx",
    "users",
    "host",
    "port",
    "layout",
    "expert-cache",
    "host-memory",
    "load-mode",
    "kv-host-memory",
    "cpu-threads",
    "chat-template",
    "chat-template-file",
    "chat-template-kwargs",
    "default-chat-template-kwargs",
    "reasoning-effort-map",
];

/// Whether this account's glyd service answers on `port`.
pub fn running(port: u16) -> bool {
    verified(port) // (a key or a prompt is sent only to the account's own service: a program that took the port is not it)
}

/// `glyd run MODEL` where the service is running: the chat goes through it (so the model it holds is the one used, and no second copy takes the GPU). None where there is no service, or
/// the run asks for what only a process of its own has (--context, --port, ...), or GLYD_SERVICE=0.
pub fn attach(a: &Args, opening: &crate::cli::Opening) -> Option<i32> {
    if std::env::var("GLYD_SERVICE").is_ok_and(|v| v == "0") || OWN_FLAGS.iter().any(|f| a.has(f)) || a.has("lossy") {
        return None;
    }
    let port = port_of(a).ok()?;
    if !running(port) {
        return None;
    }
    let model = a.pos.get(1)?.clone();
    // (a model that is not downloaded is the run's own to download: it is not asked of the service, which loads only what is there)
    let manifest = Manifest::load();
    spec_of(&model, &manifest, &models::scan(&crate::hub::hub_cache(), &manifest)).ok()?;
    let name = model.clone();
    eprintln!("glyd run: {name} through the service on port {port} (GLYD_SERVICE=0: a copy of its own)");
    // (its page is the service's own, opened on this model)
    if crate::cli::has_a_page(a) {
        let page = format!("http://127.0.0.1:{port}/chat?model={}", crate::code::in_a_query(&name));
        eprintln!("{}", crate::cli::chat_line(Some(&page)));
        opening.opened();
        if opening.opens(a) {
            std::thread::spawn(move || crate::code::open_the_page(&page));
        }
    }
    let key = api_key();
    let mut messages: Vec<serde_json::Value> = Vec::new();
    let one_shot = a.flag("prompt").map(str::to_string);
    let once = match one_shot.as_ref().map(|_| crate::cli::once_of(a)).transpose() {
        Ok(b) => b,
        Err(r) => {
            eprintln!("glyd run: {r}");
            return Some(1);
        }
    };
    let mut think = !a.has("no-think");
    let mut speed = false;
    let stdin = std::io::stdin();
    let read = |prompt: &str| -> Option<String> {
        eprint!("{prompt}");
        let mut l = String::new();
        matches!(stdin.lock().read_line(&mut l), Ok(n) if n > 0).then_some(l)
    };
    // (one answer: the thinking on stderr, the answer on stdout; the chat: both on stdout, as the chat of a run of its own shows them)
    let styled = term::styled(if one_shot.is_some() { std::io::stderr().is_terminal() } else { std::io::stdout().is_terminal() });
    loop {
        let text = match &one_shot {
            Some(p) if messages.is_empty() => p.clone(),
            Some(_) => return Some(0),
            None => {
                let Some(typed) = read("> ") else {
                    eprintln!();
                    return Some(0);
                };
                match term::line(&typed) {
                    Line::Empty => continue,
                    Line::Leave => return Some(0),
                    Line::Clear => {
                        messages.clear();
                        eprintln!("Started a new chat.");
                        continue;
                    }
                    Line::Think => {
                        think = !think;
                        eprintln!("Thinking {}.", if think { "on" } else { "off" });
                        continue;
                    }
                    Line::Speed => {
                        speed = !speed;
                        eprintln!("The speed under each answer: {}.", if speed { "shown" } else { "hidden" });
                        continue;
                    }
                    Line::Help => {
                        eprintln!("{}", term::HELP);
                        continue;
                    }
                    Line::Unknown(word) => {
                        eprintln!("Unknown command {word}. /? lists them.");
                        continue;
                    }
                    Line::Open(first) => match term::several(&first, &mut || read(". ")) {
                        Some(t) if t.is_empty() => continue,
                        Some(t) => t,
                        None => return Some(0),
                    },
                    Line::Say(t) => t,
                }
            }
        };
        if text.is_empty() {
            continue;
        }
        messages.push(serde_json::json!({"role": "user", "content": text}));
        let mut body = serde_json::json!({"model": model, "messages": messages, "stream": true, "stream_options": {"include_usage": true}});
        if !think {
            body["chat_template_kwargs"] = serde_json::json!({"enable_thinking": false});
        }
        // (a prompt answered once: the reply's bounds as a run of its own has them, `cli::Once`, the thinking's half of the room where nothing was said)
        if let Some(b) = once {
            body["max_tokens"] = serde_json::json!(b.max_new);
            if let Some(budget) = b.thinking.budget(b.max_new).filter(|_| think) {
                body["thinking_token_budget"] = serde_json::json!(budget);
            }
        }
        // (proved again for each request, on the connection the request then goes on: the program on the port is the account's own service when its
        // prompt and its key go, and nothing can take the port between the two)
        let conn = match read_secret().map(|secret| proved_service(port, &secret)) {
            Some(Ok(c)) => c,
            Some(Err(e @ NotSent::Closed)) => {
                eprintln!("glyd run: {}", e.words("the service", port));
                return Some(1);
            }
            _ => {
                eprintln!("glyd run: the service on port {port} is gone or is not this account's: nothing was sent to it");
                return Some(1);
            }
        };
        let mut answer = term::Show::new(std::io::stdout(), styled);
        let mut thinking = term::Show::new(std::io::stderr(), styled);
        let apart = one_shot.is_some();
        let t0 = Instant::now();
        let sent = chat_stream(conn, port, "", &body.to_string(), key.as_deref(), &mut |part, t| match part {
            Part::Reasoning if apart => thinking.part(part, t),
            Part::Content if apart => {
                thinking.close();
                answer.part(part, t)
            }
            _ => answer.part(part, t),
        });
        thinking.close();
        answer.end();
        let said = std::mem::take(&mut answer.answer);
        match sent {
            Ok(end) if !said.trim().is_empty() => {
                messages.push(serde_json::json!({"role": "assistant", "content": said.trim()}));
                if let Some(line) = term::speed(end.made, t0.elapsed().as_secs_f64(), false).filter(|_| speed) {
                    eprintln!("{line}");
                }
                // (the service does not say the model's window: a cut-off answer is said, a window nearly used is not)
                if let Some(note) = term::after(end.used, 0, end.length) {
                    eprintln!("{note}");
                }
            }
            Ok(end) => {
                messages.pop();
                eprintln!("{}", if end.length { term::still_thinking(0) } else { "The model sent no answer".to_string() });
                if one_shot.is_some() {
                    return Some(1);
                }
            }
            Err(e) if one_shot.is_none() && e.contains("maximum context length") => {
                messages.pop();
                eprintln!("{}", term::full(0));
            }
            Err(e) => {
                eprintln!("glyd run: {}", crate::ui::clean(&e));
                return Some(1);
            }
        }
    }
}

/// How a streamed answer ended: at its length (`finish_reason` "length"), the tokens of the conversation with it, and those of the answer (0 where the server sent no usage).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct StreamEnd {
    pub(crate) length: bool,
    used: usize,
    made: usize,
}

/// The `data:` lines of a streamed chat answer (`lines`: the body, a chunked one's size lines among them), each delta's thinking (`reasoning_content`, or
/// `reasoning`) and text given to `each` as it comes. An error where the server says one in the stream, or the stream ends before a finish reason or [DONE].
fn read_stream(lines: &mut dyn Iterator<Item = String>, each: &mut dyn FnMut(Part, &str)) -> Result<StreamEnd, String> {
    let (mut end, mut ended) = (StreamEnd::default(), false);
    for line in lines {
        // (a chunked body's size lines are skipped: the data lines are what is read)
        let Some(data) = line.trim().strip_prefix("data:") else { continue };
        let data = data.trim();
        if data == "[DONE]" {
            ended = true;
            break;
        }
        let v: serde_json::Value = serde_json::from_str(data).map_err(|_| "the service's answer arrived cut in two".to_string())?;
        if !v["error"].is_null() {
            return Err(v["error"]["message"].as_str().map_or_else(|| v["error"].to_string(), str::to_string));
        }
        if let Some(n) = v["usage"]["total_tokens"].as_u64() {
            end.used = n as usize;
        }
        if let Some(n) = v["usage"]["completion_tokens"].as_u64() {
            end.made = n as usize;
        }
        for c in v["choices"].as_array().into_iter().flatten() {
            let d = &c["delta"];
            if let Some(t) = d["reasoning_content"].as_str().or(d["reasoning"].as_str()).filter(|t| !t.is_empty()) {
                each(Part::Reasoning, t);
            }
            if let Some(t) = d["content"].as_str().filter(|t| !t.is_empty()) {
                each(Part::Content, t);
            }
            if let Some(f) = c["finish_reason"].as_str() {
                ended = true;
                end.length = f == "length";
            }
        }
    }
    if ended {
        Ok(end)
    } else {
        Err("the service stopped answering in the middle of the answer".to_string())
    }
}

/// A streamed chat answer from the service, or from a `glyd serve`, on `port`, its pieces given to `each` as they come; how it ended. `query`: what follows
/// the route (`?autoload=false`), or nothing.
pub(crate) fn chat_stream(
    mut s: TcpStream,
    port: u16,
    query: &str,
    body: &str,
    key: Option<&str>,
    each: &mut dyn FnMut(Part, &str),
) -> Result<StreamEnd, String> {
    // (a stream's reads wait for the model's tokens: no deadline for the whole, as the connection was made before)
    s.set_read_timeout(None).ok();
    let mut req = format!(
        "POST /v1/chat/completions{query} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(k) = key {
        req.push_str(&format!("Authorization: Bearer {k}\r\n"));
    }
    req.push_str("\r\n");
    s.write_all(req.as_bytes()).and_then(|_| s.write_all(body.as_bytes())).map_err(|e| e.to_string())?;
    let mut r = std::io::BufReader::new(s);
    let mut status = String::new();
    r.read_line(&mut status).map_err(|e| e.to_string())?;
    let code: u16 = status.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0);
    // (the head, then the body)
    loop {
        let mut l = String::new();
        if r.read_line(&mut l).map_err(|e| e.to_string())? == 0 || l.trim().is_empty() {
            break;
        }
    }
    if code != 200 {
        let mut rest = String::new();
        r.read_to_string(&mut rest).ok();
        let why = serde_json::from_str::<serde_json::Value>(rest.trim()).ok().and_then(|v| v["error"]["message"].as_str().map(str::to_string)).unwrap_or(rest);
        return Err(format!("the service answered {code}: {}", why.trim()));
    }
    read_stream(&mut r.lines().map_while(Result::ok), each)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// `glyd kv` (#594): the request each word makes, signed as the server checks it, and what is refused before anything is sent.
    #[test]
    fn glyd_kv_makes_the_routes_requests() {
        let args = |s: &str| Args::from(s.split(' ').map(String::from));
        let no_file = |_: &str| Err(std::io::Error::from(std::io::ErrorKind::NotFound));
        let (path, body) = kv_request(&args("kv save chat1 --prompt hello --cache-salt s1"), &no_file).unwrap();
        assert_eq!(path, "/v1/glyd/kv/save");
        assert_eq!(serde_json::from_str::<serde_json::Value>(&body).unwrap(), serde_json::json!({"name": "chat1", "prompt": "hello", "cache_salt": "s1"}));
        let msgs = |_: &str| Ok(r#"{"model": "m", "messages": [{"role": "user", "content": "hi"}]}"#.to_string());
        let (_, body) = kv_request(&args("kv save chat1 --messages m.json"), &msgs).unwrap();
        assert_eq!(serde_json::from_str::<serde_json::Value>(&body).unwrap()["messages"][0]["content"], "hi");
        let (path, body) = kv_request(&args("kv restore chat1"), &no_file).unwrap();
        assert_eq!((path, body.as_str()), ("/v1/glyd/kv/restore", r#"{"name":"chat1"}"#));
        // (the MAC the command sends is the one the routes' check takes)
        let auth = control_auth(SECRET, 8000, "POST", path, &body, now_secs());
        assert!(mac_ok(SECRET, 8000, "POST", path, body.as_bytes(), Some(&auth)));
        assert!(!mac_ok(SECRET, 8001, "POST", path, body.as_bytes(), Some(&auth)), "for its port alone");
        for (line, why) in [
            ("kv save chat1", "--prompt TEXT"),
            ("kv save", "save NAME"),
            ("kv load chat1", "save NAME"),
            ("kv restore chat1 --prompt x", "a name only"),
            ("kv save chat1 --messages m.json", "--messages m.json"),
        ] {
            let e = kv_request(&args(line), &no_file).unwrap_err();
            assert!(e.contains(why), "{line}: {e}");
        }
        let not_list = |_: &str| Ok(r#"{"prompt": "x"}"#.to_string());
        assert!(kv_request(&args("kv save c --messages m.json"), &not_list).unwrap_err().contains("array of chat messages"));
    }

    /// `glyd kv` sends its key and its conversation only to a program that proved the account's secret for the port (the review of #1276): a stand-in on the
    /// port (one that answers /health as an older glyd serve does, and one that answers with another account's proof) gets the challenge and nothing else.
    #[test]
    fn glyd_kv_sends_nothing_but_the_challenge_to_another_program() {
        // what the stand-ins answer to a challenge: as an older glyd serve; another account's proof; this account's SERVICE's proof (a proof of another role)
        let answers: [fn(&str, u16) -> String; 3] = [
            |_, _| r#"{"status":"ok"}"#.to_string(),
            |c, p| format!(r#"{{"status":"ok","proof":"{}"}}"#, serve_proof_of("another-accounts-secret-another-accounts", "127.0.0.1".parse().unwrap(), p, c)),
            |c, p| format!(r#"{{"status":"ok","service":"glyd","proof":"{}"}}"#, proof_of(Role::Service, SECRET, "127.0.0.1".parse().unwrap(), p, c)),
        ];
        for answer in answers {
            let squat = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = squat.local_addr().unwrap().port();
            let got = Arc::new(Mutex::new(Vec::<u8>::new()));
            let seen = got.clone();
            std::thread::spawn(move || {
                for c in squat.incoming().flatten() {
                    let mut c = Stream::Plain(c);
                    let mut body = String::from("{}");
                    if let Ok(r) = read_request(&mut c, &crate::server::Times::default()) {
                        let mut g = seen.lock().unwrap();
                        g.extend_from_slice(format!("{} {} {:?}\n", r.method, r.path, r.headers).as_bytes());
                        g.extend_from_slice(&r.body);
                        let q = r.path.split_once('?').map_or("", |(_, q)| q).to_string();
                        body = answer(challenge_of(&q).unwrap_or(""), port);
                    }
                    respond(&mut c, 200, "application/json", &body);
                }
            });
            let text = r#"{"name":"c1","prompt":"my private conversation"}"#;
            let e = kv_send(port, SECRET, Some("sk-key-of-this-account"), "/v1/glyd/kv/save", text).unwrap_err();
            assert!(e.contains("does not prove this account's secret") && e.contains("Nothing was sent"), "{e}");
            let got = String::from_utf8_lossy(&got.lock().unwrap()).to_string();
            assert!(got.starts_with("GET /health?challenge="), "{got}");
            for secret in ["sk-key-of-this-account", "my private conversation", "/v1/glyd/kv", SECRET] {
                assert!(!got.contains(secret), "{secret} reached the stand-in: {got}");
            }
            assert!(!got.to_ascii_lowercase().contains("x-glyd-auth") && !got.to_ascii_lowercase().contains("authorization"), "{got}");
        }
        // nothing on the port: said so, and nothing to send to
        let e = kv_send(silent_port().unwrap(), SECRET, None, "/v1/glyd/kv/save", "{}").unwrap_err();
        assert!(e.contains("no glyd serve answered"), "{e}");
        // the server's proof: to this computer's own address alone, for its own port named, not through the service, and never the service's
        let lo: Option<std::net::IpAddr> = Some("127.0.0.1".parse().unwrap());
        let mine = Some(serve_proof_of(SECRET, "127.0.0.1".parse().unwrap(), 9, "abc"));
        assert_eq!(serve_proof(9, "challenge=abc&port=9", lo, lo, false), mine);
        assert_eq!(serve_proof(9, "challenge=abc&port=9", Some("::ffff:127.0.0.1".parse().unwrap()), lo, false), mine);
        assert_eq!(serve_proof(9, "challenge=abc&port=9", Some("192.168.1.2".parse().unwrap()), lo, false), None);
        assert_eq!(serve_proof(9, "challenge=abc&port=9", None, lo, false), None);
        assert_eq!(serve_proof(9, "challenge=abc&port=9", lo, lo, true), None, "through the service");
        assert_eq!(serve_proof(9, "challenge=abc&port=8", lo, lo, false), None, "another port");
        assert_eq!(serve_proof(9, "challenge=abc", lo, lo, false), None);
        assert_eq!(serve_proof(9, "x=1&port=9", lo, lo, false), None);
        assert_ne!(mine, Some(proof_of(Role::Service, SECRET, "127.0.0.1".parse().unwrap(), 9, "abc")), "a server's proof is not the service's");
        assert_ne!(mine, Some(serve_proof_of(SECRET, "::1".parse().unwrap(), 9, "abc")), "for the address reached");
        // the service passes no challenge on
        assert_eq!(unchallenged("/v1/health?challenge=abc&port=9"), "/v1/health?port=9");
        assert_eq!(unchallenged("/v1/health?challenge=abc"), "/v1/health");
        assert_eq!(unchallenged("/v1/models?x=1"), "/v1/models?x=1");
    }
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn a_streamed_answer_is_read_with_its_thinking_and_its_end() {
        let read = |body: &str| {
            let mut got = Vec::new();
            let end = read_stream(&mut body.lines().map(str::to_string), &mut |p, t| got.push((p, t.to_string())));
            (got, end)
        };
        let delta = |d: &str| format!("data: {{\"choices\":[{{\"delta\":{d},\"finish_reason\":null}}],\"usage\":null}}\n");
        // (a chunked body's size lines and blank lines are among the data lines)
        let body = format!(
            "5a\r\n{}\r\n{}{}{}data: {{\"choices\":[{{\"delta\":{{}},\"finish_reason\":\"length\"}}]}}\ndata: {{\"choices\":[],\"usage\":{{\"completion_tokens\":9,\"total_tokens\":41}}}}\ndata: [DONE]\n",
            delta("{\"role\":\"assistant\",\"content\":\"\"}"),
            delta("{\"reasoning_content\":\"two and two\"}"),
            delta("{\"content\":\"Four\"}"),
            delta("{\"content\":\".\"}"),
        );
        let (got, end) = read(&body);
        assert_eq!(got, [(Part::Reasoning, "two and two".to_string()), (Part::Content, "Four".to_string()), (Part::Content, ".".to_string())]);
        assert_eq!(end, Ok(StreamEnd { length: true, used: 41, made: 9 }));
        // an error said in the stream is the answer's; a stream that ends with no finish did not finish
        let (got, end) = read(&format!("{}data: {{\"error\":{{\"message\":\"the GPU is gone\",\"type\":\"server_error\"}}}}\n", delta("{\"content\":\"Fo\"}")));
        assert_eq!((got.len(), end), (1, Err("the GPU is gone".to_string())));
        assert!(read(&delta("{\"content\":\"Fo\"}")).1.unwrap_err().contains("in the middle of the answer"));
        assert!(read("data: {\"choices\":[{\"delta\n").1.unwrap_err().contains("cut in two"));
    }

    #[test]
    fn times_are_read_as_a_person_writes_them() {
        let d = |s: &str| parse_duration(s).unwrap();
        assert_eq!(d("5m"), Some(Duration::from_secs(300)));
        assert_eq!(d("90s"), Some(Duration::from_secs(90)));
        assert_eq!(d("1h30m"), Some(Duration::from_secs(5400)));
        assert_eq!(d("2H"), Some(Duration::from_secs(7200)));
        assert_eq!(d("0"), Some(Duration::ZERO));
        assert_eq!(d("45"), Some(Duration::from_secs(45)));
        assert_eq!((d("never"), d("-1")), (None, None));
        for bad in ["", "m", "5x", "5m3", "abc"] {
            assert!(parse_duration(bad).is_err(), "{bad}");
        }
        assert_eq!(
            (human(Duration::from_secs(9)), human(Duration::from_secs(252)), human(Duration::from_secs(10800))),
            ("9s".into(), "4m12s".into(), "3h00m".into())
        );
    }

    #[test]
    fn the_program_on_a_port_is_named_from_what_the_system_prints() {
        assert_eq!(parse_lsof("p812\ncollama\n").as_deref(), Some("ollama (pid 812)"));
        assert_eq!(parse_lsof("p812\n"), None);
        assert_eq!(parse_ss("LISTEN 0 4096 127.0.0.1:11434 0.0.0.0:* users:((\"ollama\",pid=812,fd=3))\n").as_deref(), Some("ollama (pid 812)"));
        assert_eq!(parse_ss("LISTEN 0 4096 127.0.0.1:11434 0.0.0.0:*\n"), None);
    }

    #[test]
    fn the_units_are_the_users_own_and_quote_what_needs_it() {
        let u = systemd_unit("/home/a b/.local/share/glyd/cli/glyd", &["--port".into(), "11435".into(), "--keep-alive".into(), "10m".into()]);
        assert!(u.contains("ExecStart=\"/home/a b/.local/share/glyd/cli/glyd\" service --port 11435 --keep-alive 10m\n"), "{u}");
        assert!(u.contains("WantedBy=default.target") && u.contains("Restart=on-failure") && !u.contains("User="), "{u}");
        let p = launchd_plist("/Users/a&b/glyd", &["--port".into(), "1".into()], "/tmp/x.log");
        assert!(
            p.contains("<string>/Users/a&amp;b/glyd</string>")
                && p.contains("<string>service</string>")
                && p.contains("<key>RunAtLoad</key>")
                && p.contains("<key>ProcessType</key>\n  <string>Interactive</string>")
                && p.contains("com.getglyd.glyd"),
            "{p}"
        );
    }

    #[test]
    fn a_request_names_a_downloaded_model_or_is_refused_with_what_to_do() {
        let m = Manifest::load();
        let local = |repos: &[&str]| -> Vec<models::Local> {
            repos.iter().map(|r| models::Local { repo: r.to_string(), bytes: 1, level: "penguin".into(), name: None, license: None, part: None }).collect()
        };
        let have = local(&["Qwen/Qwen3-8B", "glyd/Qwen3-8B-linnet", "someone/else"]);
        let ok = |n: &str| spec_of(n, &m, &have).unwrap();
        assert_eq!(ok("qwen3"), Spec { arg: "Qwen/Qwen3-8B".into(), name: "qwen3:8b".into(), ..Spec::default() });
        assert_eq!(ok("qwen3:8b:linnet").arg, "Qwen/Qwen3-8B:linnet");
        assert_eq!(ok("Qwen/Qwen3-8B").arg, "Qwen/Qwen3-8B");
        assert_eq!(ok("someone/else").arg, "someone/else");
        let (c, why) = spec_of("qwen3:32b", &m, &have).unwrap_err();
        assert!(c == 404 && why.contains("is not downloaded: glyd pull qwen3:32b"), "{why}");
        // no path is loaded, no name that is not one, no level that is none
        for bad in ["/etc", "./m", "~/m", "model.gguf", "nonsense", "", "qwen3:8b:fast"] {
            assert_eq!(spec_of(bad, &m, &have).unwrap_err().0, 404, "{bad}");
        }
        assert!(spec_of("Qwen/Qwen3-8B:linnet", &m, &local(&[])).is_err());
        // the pre-packed repo of a level alone is enough
        assert_eq!(spec_of("qwen3:linnet", &m, &local(&["glyd/Qwen3-8B-linnet"])).unwrap().arg, "glyd/Qwen3-8B-linnet");
        assert_eq!(spec_of("Qwen/Qwen3-8B:linnet", &m, &local(&["glyd/Qwen3-8B-linnet"])).unwrap().arg, "glyd/Qwen3-8B-linnet");
        // a pre-packed repo given by its own name is what it is
        assert_eq!(spec_of("glyd/Qwen3-8B-linnet", &m, &local(&["glyd/Qwen3-8B-linnet"])).unwrap().arg, "glyd/Qwen3-8B-linnet");
    }

    #[test]
    fn the_victim_is_the_least_recently_used_idle_model() {
        let t = Instant::now();
        let at = |s: u64| t + Duration::from_secs(s);
        assert_eq!(victim(&[(at(5), 0), (at(1), 0), (at(3), 0)]), Some(1));
        assert_eq!(victim(&[(at(5), 0), (at(1), 2), (at(3), 0)]), Some(2));
        assert_eq!(victim(&[(at(1), 1)]), None);
        assert_eq!(victim(&[]), None);
    }

    #[test]
    fn a_workers_port_is_read_from_what_it_says() {
        assert_eq!(
            served_port("Qwen3-0.6B is served at http://127.0.0.1:41233: the chat page at /, the API at /v1 (OpenAI-compatible). Ctrl-C stops it."),
            Some(41233)
        );
        assert_eq!(served_port("Loading...\nx is served at http://127.0.0.1:8000: y"), Some(8000));
        assert_eq!(served_port("x is served at http://127.0.0.1:0: y"), None);
        assert_eq!(served_port("Packing..."), None);
    }

    #[test]
    fn the_key_is_checked_as_the_server_does() {
        let k = Some("secret".to_string());
        assert!(key_ok(&None, None));
        assert!(key_ok(&k, Some("Bearer secret")) && key_ok(&k, Some("bearer secret")));
        assert!(!key_ok(&k, None) && !key_ok(&k, Some("Bearer wrong")) && !key_ok(&k, Some("Basic secret")) && !key_ok(&k, Some("secret")));
    }

    // ---- the pool and the proxy, with workers that are threads -----------------------------------------------------------------------------------------------

    /// A worker that is a thread: it answers /health, and a POST with a stream of three events (or what it was told to say).
    struct Fake {
        port: u16,
        up: Arc<std::sync::atomic::AtomicBool>,
        name: String,
        log: Arc<Mutex<Vec<String>>>,
        live: Arc<AtomicUsize>,
    }

    impl Handle for Fake {
        fn port(&self) -> u16 {
            self.port
        }
        fn alive(&mut self) -> bool {
            self.up.load(Ordering::SeqCst)
        }
        fn stop(&mut self) {
            if self.up.swap(false, Ordering::SeqCst) {
                self.live.fetch_sub(1, Ordering::SeqCst);
            }
            self.log.lock().unwrap().push(format!("stop {}", self.name));
            let _ = TcpStream::connect(("127.0.0.1", self.port)); // (wakes its accept)
        }
    }

    pub(super) struct Fakes {
        /// The tokens that all of a model's requests at once have room for (`Launcher::says`); none: no plan.
        pub(super) room: AtomicUsize,
        pub(super) log: Arc<Mutex<Vec<String>>>,
        /// The repos that are downloaded beside `a/x`, `a/y` and `a/z`.
        pub(super) here: Mutex<Vec<String>>,
        starts: AtomicUsize,
        fail_when_more_than: Option<usize>,
        live: Arc<AtomicUsize>,
        delay: Duration,
    }

    impl Fakes {
        pub(super) fn new() -> Arc<Fakes> {
            Arc::new(Fakes {
                room: AtomicUsize::new(0),
                log: Arc::default(),
                here: Mutex::default(),
                starts: AtomicUsize::new(0),
                fail_when_more_than: None,
                live: Arc::default(),
                delay: Duration::ZERO,
            })
        }
    }

    impl Launcher for Arc<Fakes> {
        /// A model that reads 65,536 tokens, and as many of them as there is room for.
        fn says(&self, spec: &Spec, _room: Option<u64>) -> Option<serde_json::Value> {
            let users = spec.own.flags.iter().find(|(f, _)| f == "users").and_then(|(_, v)| v.as_deref()?.parse().ok()).unwrap_or(1);
            let wanted = context_of(spec).unwrap_or(8192);
            let room = Some(self.room.load(Ordering::SeqCst)).filter(|r| *r > 0 && wanted <= 65_536)?;
            let context = wanted.min(room / users);
            // (compressed, a token of the chats takes three quarters; for two requests hardly less than it did, and for one alone not less)
            let asked = spec.own.flags.iter().any(|(f, v)| f == "kv" && v.as_deref() == Some("lossless"));
            let packs = asked && users > 1;
            let why = (!packs)
                .then(|| format!("with a chat length of {} tokens and one request at a time it saves no memory", crate::term::grouped(context as usize)));
            Some(serde_json::json!({
                "model_context": 65_536, "degrade": {"loads": context >= 512, "context": context, "steps": []}, "context": context, "level": "wren",
                "kv_bytes": context * users * match (packs, users) { (true, 2) => 9_800, (true, _) => 7_500, _ => 10_000 }, "kv_lossless": asked.then(|| serde_json::json!({"taken": packs, "why": why})),
            }))
        }
        fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String> {
            std::thread::sleep(self.delay);
            // (a load that would not fit: it fails while more than this many are loaded)
            if self.fail_when_more_than.is_some_and(|n| self.live.load(Ordering::SeqCst) >= n) {
                return Err("out of memory".into());
            }
            self.starts.fetch_add(1, Ordering::SeqCst);
            self.log.lock().unwrap().push(format!("start {}", spec.arg));
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = listener.local_addr().unwrap().port();
            let up = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let (u2, name) = (up.clone(), spec.arg.clone());
            self.live.fetch_add(1, Ordering::SeqCst);
            std::thread::spawn(move || {
                for conn in listener.incoming() {
                    if !u2.load(Ordering::SeqCst) {
                        break;
                    }
                    let Ok(s) = conn else { continue };
                    let mut s = Stream::Plain(s);
                    let req = read_after_proof(&mut s, port);
                    match req {
                        Ok(r) if r.path == "/health" => respond(&mut s, 200, "application/json", "{\"status\":\"ok\"}"),
                        // (an abort: one request asked to end where it carries the account's secret for this port)
                        Ok(r) if r.path == "/abort_request" => {
                            let signed = mac_ok(SECRET, port, "POST", "/abort_request", &r.body, r.header("x-glyd-auth"));
                            respond(&mut s, 200, "application/json", &format!("{{\"aborted\":{}}}", u8::from(signed)))
                        }
                        Ok(r) => {
                            // an event stream, a piece at a time
                            let host = r.header("host").unwrap_or("").to_string();
                            let origin = r.header("origin").is_some();
                            let passed = serde_json::json!({
                                "rid": r.header("x-request-id"),
                                "traceparent": r.header("traceparent"),
                                "tracestate": r.header("tracestate"),
                            });
                            // (every caller's line it was given: the service's own alone)
                            let callers: Vec<&str> = r.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(CALLER_HEADER)).map(|(_, v)| v.as_str()).collect();
                            let callers = serde_json::json!(callers);
                            // (and of every scope's line, whether it is good here)
                            let scopes = r.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(SCOPE_HEADER));
                            let scopes: Vec<Option<String>> =
                                scopes.map(|(_, v)| scope_check(port, &r.method, &r.path, Some(r.body.len()), Some(v)).map(|s| hex(&s))).collect();
                            let scopes = serde_json::json!(scopes);
                            let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n");
                            for piece in [
                                format!(
                                    "data: {{\"id\":\"{name}\",\"host\":\"{host}\",\"origin\":{origin},\"passed\":{passed},\"callers\":{callers},\"scopes\":{scopes},\"body\":{}}}\n\n",
                                    serde_json::Value::String(String::from_utf8_lossy(&r.body).into_owned())
                                ),
                                "data: [DONE]\n\n".to_string(),
                            ] {
                                let _ = s.write_all(piece.as_bytes());
                                let _ = s.flush();
                                std::thread::sleep(Duration::from_millis(20));
                            }
                        }
                        Err(_) => {}
                    }
                }
            });
            Ok(Box::new(Fake { port, up, name: spec.arg.clone(), log: self.log.clone(), live: self.live.clone() }))
        }
    }

    /// #567: what the operator sets for the chat template is each model's server's: the service starts every model with the flags it was given for it, beside the
    /// context and the users, and with none where it was given none.
    #[test]
    fn the_service_passes_the_template_settings_to_each_model() {
        let a = Args::from(
            [
                "service",
                "--port",
                "9",
                "--context",
                "4096",
                "--chat-template",
                "/t/x.jinja",
                "--chat-template-kwargs",
                r#"{"lang":"fr"}"#,
                "--no-think",
                "--keep-alive",
                "5m",
            ]
            .map(String::from),
        );
        // (the service's own flags go to every model's server, by the flag's first name whichever it was given under; the config file is the service's to read)
        let models = Models::of(None, &a);
        let none = |n: &str| (n.to_string(), None);
        assert_eq!(
            Processes::words(&Spec { own: models.own("org/m:wren", &none), ..spec("org/m:wren") }),
            [
                "serve",
                "org/m:wren",
                "--port",
                "0",
                "--config",
                "none",
                "--chat-template",
                "/t/x.jinja",
                "--chat-template-kwargs",
                r#"{"lang":"fr"}"#,
                "--context",
                "4096",
                "--no-think"
            ]
        );
        assert_eq!(Processes::words(&spec("m")), ["serve", "m", "--port", "0", "--config", "none"]);
        // (the unit of `glyd service install` carries them too)
        let unit = service_flags(&a);
        assert!(
            unit.windows(2).any(|w| w[0] == "--chat-template" && std::path::Path::new(&w[1]).ends_with("t/x.jinja"))
                && unit.contains(&"--no-think".to_string())
                && unit.contains(&"5m".to_string()),
            "{unit:?}"
        );
    }

    fn spec(arg: &str) -> Spec {
        Spec { arg: arg.into(), name: arg.into(), ..Spec::default() }
    }

    /// `--exact-replies` on the service (issue 206): its flag or `GLYD_EXACT_REPLIES` starts every model's server with the flag; the file's `[global]` does for
    /// every model but one whose section says false, and a section alone for its model. (A variable that says off leaves the file's sections as they are: a
    /// switch a flag or the environment turns off is not passed, as `--no-think` is not.)
    #[test]
    fn the_service_starts_each_models_server_with_exact_replies() {
        let id = |n: &str| {
            let (rest, tag) = crate::levels::split_tag(n);
            (rest.to_string(), tag)
        };
        let args = |w: &[&str]| Args::from(w.iter().map(|x| x.to_string()));
        let none = |_: &str| None;
        let var = |k: &str| (k == "GLYD_EXACT_REPLIES").then(|| "1".to_string());
        let off = |k: &str| (k == "GLYD_EXACT_REPLIES").then(|| "0".to_string());
        let parsed = |text: &str| crate::config::File::parse(text, Path::new("/c/config.toml")).unwrap();
        let started = |a: &[&str], file: &str, env: &dyn Fn(&str) -> Option<String>, model: &str| -> bool {
            let r = crate::config::resolve_with(&args(a), parsed(file), env, &id).unwrap();
            let models = Models { variants: None, ..Models::of(Some(&r), &r.args) };
            Processes::words(&Spec { own: models.own(model, &id), ..spec(model) }).contains(&"--exact-replies".to_string())
        };
        assert!(!started(&["service"], "", &none, "a/x"));
        assert!(started(&["service", "--exact-replies"], "", &none, "a/x"));
        assert!(started(&["service"], "", &var, "a/x"));
        let sections = "[global]\nexact_replies = true\n[model.\"a/y\"]\nexact_replies = false\n";
        assert!(started(&["service"], sections, &none, "a/x") && !started(&["service"], sections, &none, "a/y"));
        let only = "[model.\"a/y\"]\nexact_replies = true\n";
        assert!(!started(&["service"], only, &none, "a/x") && started(&["service"], only, &none, "a/y"));
        // the flag and the variable go over a section that says false
        assert!(started(&["service", "--exact-replies"], sections, &none, "a/y") && started(&["service"], sections, &var, "a/y"));
        // a variable that says off is not passed: the sections stand
        assert!(started(&["service"], only, &off, "a/y") && !started(&["service"], only, &off, "a/x"));
        // (with no merged settings, a test's service: from its flags alone)
        assert!(worker_flags(&args(&["service", "--exact-replies"])).contains(&("exact-replies".to_string(), None)));
    }

    /// #566: the service starts each model with its section of the config file over `[global]`, and a flag or an environment variable of the service over both; a
    /// model's `level` is the one a request that names none gets, its `keep_alive` and `pin` how the service holds it.
    #[test]
    fn each_model_is_started_with_its_section_of_the_config_file() {
        let text = "[global]\ncontext = 8192\nkeep_alive = \"10m\"\nno_think = true\n\n[model.\"a/x\"]\nlevel = \"wren\"\ncontext = 16384\nusers = 2\nkeep_alive = \"1h\"\npin = true\n\
                    no_think = false\ntemperature = 0.7\nchat_template_kwargs = { lang = \"fr\" }\n\n[model.\"a/y\"]\nkeep_alive = 0\n";
        let file = crate::config::File::parse(text, Path::new("/c/config.toml")).unwrap();
        let id = |n: &str| {
            let (rest, tag) = crate::levels::split_tag(n);
            (rest.to_string(), tag)
        };
        let models = Models { file: file.clone(), ..Models::default() };
        let x = models.own("a/x:wren", &id);
        assert_eq!(
            Processes::words(&Spec { own: x.clone(), ..spec("a/x:wren") })[6..],
            ["--chat-template-kwargs", r#"{"lang":"fr"}"#, "--context", "16384", "--temperature", "0.7", "--users", "2"]
        );
        assert_eq!((x.keep_alive, x.pin), (Some(Some(Duration::from_secs(3600))), true));
        // a model with a section of two keys, and one with none: `[global]`'s for the rest (its keep-alive is the service's own, read at its start)
        let y = models.own("a/y", &id);
        assert_eq!(
            (y.flags.clone(), y.keep_alive, y.pin),
            (vec![("context".to_string(), Some("8192".to_string())), ("no-think".to_string(), None)], Some(Some(Duration::ZERO)), false)
        );
        let z = models.own("a/z", &id);
        assert_eq!((&z.flags, z.keep_alive, z.pin, z.replicas, z.left.len()), (&y.flags, None, false, 0, 0));
        assert!(z.saved.iter().all(|s| s.at == "[global]") && z.saved.len() == z.flags.len(), "{:?}", z.saved);
        // the service's own flag, or its variable, goes over the file for every model
        let fixed = Models { file, fixed: vec![("context".to_string(), Some("4096".to_string()))], keep_alive_fixed: true, ..Models::default() };
        let x = fixed.own("a/x:wren", &id);
        let context = x.flags.iter().find(|f| f.0 == "context").cloned();
        assert_eq!((context, x.keep_alive, x.pin), (Some(("context".to_string(), Some("4096".to_string()))), None, true));
        // a request that names no level is for the level its section gives; one that names a level keeps it
        let have = [models::Local { repo: "a/x".to_string(), bytes: 1, level: "penguin".into(), name: None, license: None, part: None }];
        let m = Manifest::load();
        assert_eq!(models.spec("a/x", &m, &have, &id).map(|s| (s.arg, s.own.pin)), Ok(("a/x:wren".to_string(), true)));
        assert_eq!(models.spec("a/x:linnet", &m, &have, &id).map(|s| s.arg), Ok("a/x:linnet".to_string()));
        assert_eq!(Models::default().spec("a/x", &m, &have, &id).map(|s| (s.arg, s.own)), Ok(("a/x".to_string(), Own::default())));
        assert_eq!(models.spec("", &m, &have, &id).unwrap_err().0, 404);
        // what a model's server would refuse at its start is found at the service's: its template file's line, a default that is not one, a time that is none
        assert_eq!(models.check(&id), Ok(()));
        let dir = std::env::temp_dir().join(format!("glyd-service-sections-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("bad.jinja"), "one\n{% if %}\n").unwrap();
        for (section, says) in [
            ("chat_template = \"bad.jinja\"", "bad.jinja: line 2: the template does not parse"),
            ("reasoning_effort_map = { extreme = \"high\" }", "extreme is not a reasoning effort"),
            ("keep_alive = \"soon\"", "keep_alive"),
        ] {
            let file = crate::config::File::parse(&format!("[model.\"a/x\"]\n{section}\n"), &dir.join("config.toml")).unwrap();
            let e = Models { file, ..Models::default() }.check(&id).unwrap_err();
            assert!(e.starts_with("the config file's [model.\"a/x\"]: ") && e.contains(says), "{section}: {e}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #566: a model with a keep-alive of its own is unloaded by it and not by the service's, and a pinned model is not unloaded when idle nor to make room for
    /// another; `glyd stop` still unloads it.
    #[test]
    fn a_models_own_keep_alive_and_a_pinned_model() {
        let f = Fakes::new();
        let p = pool(&f, Some(Duration::from_millis(100)), 2);
        let own = |keep_alive, pin| Own { keep_alive, pin, ..Own::default() };
        let long = Spec { own: own(Some(Some(Duration::from_secs(60))), false), ..spec("a/long") };
        let pinned = Spec { own: own(None, true), ..spec("a/pinned") };
        for sp in [&long, &pinned] {
            let l = p.acquire(sp).unwrap();
            p.release(l);
        }
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!((p.reap(), p.loaded()), (0, vec!["a/long".to_string(), "a/pinned".to_string()]), "neither goes by the service's keep-alive");
        let st: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
        assert_eq!((st["models"][0]["unload_in_secs"].as_u64().map(|s| s > 50), st["models"][1]["unload_in_secs"].is_null()), (Some(true), true));
        // a third model: the pool holds two, and the one that goes is not the pinned one, though it was used first
        let l = p.acquire(&long).unwrap();
        p.release(l);
        let l = p.acquire(&spec("a/third")).unwrap();
        p.release(l);
        assert_eq!(p.loaded(), ["a/pinned", "a/third"]);
        // a model whose own keep-alive is 0 goes at once, whatever the service's
        let now = Spec { own: own(Some(Some(Duration::ZERO)), false), ..spec("a/now") };
        assert_eq!(p.unload(Some("a/third")), 1);
        let l = p.acquire(&now).unwrap();
        p.release(l);
        assert_eq!((p.reap(), p.loaded()), (1, vec!["a/pinned".to_string()]));
        assert_eq!((p.unload(Some("a/pinned")), p.loaded().len()), (1, 0), "named to glyd stop, a pinned model is unloaded");
        p.shutdown();
    }

    /// #564: a request's `keep_alive` is its model's from then on: two models told different times unload at their own, one told no end stays, a request that
    /// names none gives the model its own again, and one that says 0 has its model unloaded as it ends. What the service says of each model is that model's own:
    /// its keep-alive, when it unloads and whether it is pinned. A model pinned while the service runs stays through the idle check, through a load that needs its
    /// place, and through a request's 0; unpinned, it goes by its keep-alive again.
    #[test]
    fn each_model_unloads_at_the_time_its_requests_set_and_a_pinned_one_stays() {
        let f = Fakes::new();
        let p = pool(&f, Some(Duration::from_secs(3600)), 3);
        let ask = |m: &str, keep: Keep| {
            let l = p.acquire(&spec(m)).unwrap();
            p.release_with(l, keep);
        };
        ask("a/short", Keep::For(Some(Duration::from_millis(100))));
        ask("a/long", Keep::For(Some(Duration::from_secs(600))));
        ask("a/ever", Keep::For(None));
        let st: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
        let of = |i: usize, k: &str| st["models"][i][k].clone();
        assert_eq!((of(0, "keep_alive_secs"), of(1, "keep_alive_secs"), of(2, "keep_alive_secs")), (0.into(), 600.into(), serde_json::Value::Null));
        assert!(of(1, "expires_at").as_str().is_some_and(|t| t.ends_with('Z')) && of(2, "expires_at").is_null() && of(2, "pinned") == false, "{st}");
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!((p.reap(), p.loaded()), (1, vec!["a/long".to_string(), "a/ever".to_string()]), "the short one goes at its own time");
        // a request with no keep_alive: the model's own again (the service's hour); one that says 0: unloaded as it ends
        ask("a/ever", Keep::Own);
        assert_eq!(serde_json::from_str::<serde_json::Value>(&p.status_json(1)).unwrap()["models"][1]["keep_alive_secs"], 3600);
        ask("a/long", Keep::For(Some(Duration::ZERO)));
        assert_eq!(p.loaded(), ["a/ever"]);
        // pinned while the service runs: through a request's 0, the idle check, and a load that needs a place
        p.pin("a/ever", true);
        ask("a/ever", Keep::For(Some(Duration::ZERO)));
        assert_eq!((p.unload_now("a/ever"), p.reap(), p.loaded()), (Some(false), 0, vec!["a/ever".to_string()]));
        for m in ["a/x", "a/y", "a/z"] {
            ask(m, Keep::Own);
        }
        assert!(p.loaded().contains(&"a/ever".to_string()), "{:?}", p.loaded());
        let ps: serde_json::Value = serde_json::from_str(&p.ollama_ps()).unwrap();
        let ever = ps["models"].as_array().unwrap().iter().find(|m| m["name"] == "a/ever").unwrap().clone();
        assert!(ever["pinned"] == true && ever["expires_at"].as_str().is_some_and(|t| t.starts_with("23")), "{ps}");
        // unpinned: its keep-alive (0, the last request's) holds again at the next look
        p.pin("a/ever", false);
        assert_eq!((p.reap(), p.loaded().contains(&"a/ever".to_string())), (1, false));
        p.shutdown();
    }

    /// #564: Ollama's requests through the service: `keep_alive` is read from the body (a time, a number of seconds, a negative for no end; what is not a time is
    /// refused); a chat with no messages loads its model and runs nothing, and with `keep_alive: 0` unloads it without loading it; `/api/ps` lists what is loaded
    /// with each one's expiry; a pin needs the account's secret.
    #[test]
    fn an_empty_chat_loads_its_model_and_keep_alive_0_unloads_it() {
        assert_eq!(keep_of(br#"{"keep_alive":"10m"}"#), Ok(Keep::For(Some(Duration::from_secs(600)))));
        assert_eq!(keep_of(br#"{"keep_alive":30}"#), Ok(Keep::For(Some(Duration::from_secs(30)))));
        assert_eq!((keep_of(br#"{"keep_alive":-1}"#), keep_of(br#"{"keep_alive":"-5m"}"#)), (Ok(Keep::For(None)), Ok(Keep::For(None))));
        assert_eq!(keep_of(br#"{"model":"m"}"#), Ok(Keep::Own));
        assert!(keep_of(br#"{"keep_alive":"soon"}"#).unwrap_err().contains("keep_alive"));
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, Some(Duration::from_secs(3600)), None, true);
        let (c, _) = http(addr, "POST", "/api/chat", &[], r#"{"model":"a/x","messages":[],"keep_alive":"10m"}"#);
        assert_eq!((c, sv.pool.loaded()), (200, vec!["a/x".to_string()]), "an empty chat loads its model");
        let ps: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/api/ps", &[], "").1).unwrap();
        assert!(ps["models"][0]["name"] == "a/x" && ps["models"][0]["expires_at"].as_str().is_some_and(|t| t.ends_with('Z')), "{ps}");
        assert_eq!(serde_json::from_str::<serde_json::Value>(&sv.pool.status_json(1)).unwrap()["models"][0]["keep_alive_secs"], 600);
        let (c, b) = http(addr, "POST", "/api/chat", &[], r#"{"model":"a/x","messages":[],"keep_alive":0}"#);
        assert!(c == 200 && b.contains("\"done_reason\":\"unload\"") && sv.pool.loaded().is_empty(), "{b}");
        let (c, _) = http(addr, "POST", "/api/generate", &[], r#"{"model":"a/y","keep_alive":0}"#);
        assert_eq!((c, f.starts.load(Ordering::SeqCst)), (200, 1), "a model that is not loaded is not loaded to be unloaded");
        assert_eq!(http(addr, "POST", "/api/chat", &[], r#"{"model":"a/x","messages":[],"keep_alive":"soon"}"#).0, 400);
        assert_eq!(http(addr, "POST", "/v1/glyd/pin", &[], r#"{"model":"a/x","pin":true}"#).0, 403);
        sv.pool.shutdown();
    }

    fn pool(f: &Arc<Fakes>, keep: Option<Duration>, max: usize) -> Pool {
        Pool::new(
            Box::new(f.clone()),
            Box::new(NoProbe),
            Config { keep_alive: keep, max_loaded: max, margin: 0, wait_for_room: Duration::ZERO, autoload: true, max_queue: None, busy_timeout: None },
        )
    }

    /// #583: a streamed chat goes on from another replica. The first replica's stream is passed an event at a time and cut where its connection ends,
    /// mid-event; the request that goes on carries the text sent so far as an open last message; the second replica's events follow under the first's
    /// id, its opening event left out; the client's stream is whole, with no event twice and none missing.
    #[test]
    fn a_stream_cut_at_a_replica_goes_on_from_another_with_no_gap_and_no_repeat() {
        let chunk = |event: &str| format!("{:x}\r\n{event}\r\n", event.len());
        let ev = |id: &str, delta: serde_json::Value, finish: Option<&str>| {
            format!(
                "data: {}\n\n",
                serde_json::json!({"id": id, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
            )
        };
        let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
        let role = serde_json::json!({"role": "assistant", "content": ""});
        let say = |t: &str| serde_json::json!({"content": t});
        // the first replica: three whole events, then half of one, then its connection ends
        let half = chunk(&ev("a1", say(" lost"), None));
        let first = format!(
            "{head}{}{}{}{}",
            chunk(&ev("a1", role.clone(), None)),
            chunk(&ev("a1", say("One"), None)),
            chunk(&ev("a1", say(" two"), None)),
            &half[..half.len() / 2]
        );
        let mut r = Relayed::default();
        let mut out = Vec::new();
        assert_eq!(relay_events(&mut first.as_bytes(), &mut out, &mut r, false), RelayEnd::Lost);
        assert_eq!((r.text.as_str(), r.pieces, r.events, r.id.as_deref(), r.finished, r.done), ("One two", 2, 3, Some("a1"), false, false));
        // what is asked of the next replica
        let asked = serde_json::json!({"model": "m", "stream": true, "max_tokens": 10, "messages": [{"role": "user", "content": "count"}]});
        assert!(continues(&asked));
        let next = continuation(&asked, &r);
        assert_eq!(next["messages"][1], serde_json::json!({"role": "assistant", "content": "One two"}));
        assert_eq!(
            (next["continue_final_message"].clone(), next["add_generation_prompt"].clone(), next["max_tokens"].clone()),
            (true.into(), false.into(), 8.into())
        );
        let mut as_it_was = asked.clone();
        as_it_was["return_token_ids"] = true.into();
        assert_eq!(continuation(&asked, &Relayed::default()), as_it_was, "nothing sent yet: the request as it was, its tokens' ids asked for");
        // the second replica: its own id and opening event, the rest of the reply, its end
        let second = format!(
            "{head}{}{}{}{}0\r\n\r\n",
            chunk(&ev("b7", role, None)),
            chunk(&ev("b7", say(" three"), None)),
            chunk(&ev("b7", serde_json::json!({}), Some("stop"))),
            chunk("data: [DONE]\n\n")
        );
        assert_eq!(relay_events(&mut second.as_bytes(), &mut out, &mut r, true), RelayEnd::Whole);
        assert!(r.finished && r.done && r.text == "One two three", "{r:?}");
        // the client's stream: one head, then whole events only, every one under the first id, the text once and in order
        let got = String::from_utf8(out).unwrap();
        assert_eq!(got.matches("HTTP/1.1 200").count(), 1);
        let (_, body) = got.split_once("\r\n\r\n").unwrap();
        let mut events = Vec::new();
        let mut rest = body;
        while let Some((size, after)) = rest.split_once("\r\n") {
            let n = usize::from_str_radix(size, 16).unwrap();
            if n == 0 {
                break;
            }
            events.push(after[..n].to_string());
            rest = &after[n + 2..];
        }
        let datas: Vec<&str> = events.iter().map(|e| e.strip_prefix("data: ").unwrap().trim_end()).collect();
        assert_eq!(datas.last(), Some(&"[DONE]"));
        let parsed: Vec<serde_json::Value> = datas[..datas.len() - 1].iter().map(|d| serde_json::from_str(d).unwrap()).collect();
        assert!(parsed.iter().all(|v| v["id"] == "a1"), "{got}");
        let text: String = parsed.iter().filter_map(|v| v["choices"][0]["delta"]["content"].as_str()).collect();
        assert_eq!(text, "One two three");
        assert_eq!(parsed.iter().filter(|v| !v["choices"][0]["delta"]["role"].is_null()).count(), 1, "the turn is opened once");
        assert_eq!(parsed.last().unwrap()["choices"][0]["finish_reason"], "stop");
        // what is not continued, and what is not a stream
        for no in [
            serde_json::json!({"stream": false, "messages": []}),
            serde_json::json!({"stream": true, "messages": [], "n": 2}),
            serde_json::json!({"stream": true, "messages": [], "tools": [{}]}),
            serde_json::json!({"stream": true, "messages": [], "response_format": {"type": "json_object"}}),
            serde_json::json!({"stream": true, "messages": [], "logprobs": true}),
            serde_json::json!({"stream": true, "prompt": "x"}),
        ] {
            assert!(!continues_by_text(&no), "{no}");
        }
        // (by its tokens a reply with tools, a grammar or log-probabilities goes on too; one of several choices, or not streamed, does not)
        assert!(continues(&serde_json::json!({"stream": true, "messages": [], "tools": [{}], "response_format": {"type": "json_object"}, "logprobs": true})));
        assert!(!continues(&serde_json::json!({"stream": true, "messages": [], "n": 2})) && !continues(&serde_json::json!({"stream": false, "messages": []})));
        // a replica whose events carry their tokens: a reply with thinking and a call goes on from them; the client that did not ask for the ids
        // does not see them, the one that asked does
        for client_asked in [false, true] {
            let evt = |delta: serde_json::Value, ids: &[u32]| {
                let v = serde_json::json!({"id": "a1", "prompt_token_ids": [9, 9], "choices": [{"index": 0, "delta": delta, "finish_reason": null, "token_ids": ids}]});
                format!("data: {v}\n\n")
            };
            let half = chunk(&evt(say(" lost"), &[77]));
            let first = format!(
                "{head}{}{}{}{}",
                chunk(&evt(serde_json::json!({"role": "assistant", "content": ""}), &[])),
                chunk(&evt(serde_json::json!({"reasoning_content": "hm"}), &[5, 6])),
                chunk(&evt(serde_json::json!({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{"}}]}), &[7])),
                &half[..half.len() / 2]
            );
            let asked =
                serde_json::json!({"model": "m", "stream": true, "max_tokens": 10, "seed": 3, "tools": [{}], "messages": [], "return_token_ids": client_asked});
            let (sent, was_asked) = with_token_ids(&asked);
            assert_eq!((sent["return_token_ids"].clone(), was_asked), (true.into(), client_asked));
            let mut r = Relayed { strip: !was_asked, ..Relayed::default() };
            let mut out = Vec::new();
            assert_eq!(relay_events(&mut first.as_bytes(), &mut out, &mut r, false), RelayEnd::Lost);
            assert_eq!((r.tokens.clone(), r.no_ids, r.opaque, r.events), (vec![5, 6, 7], false, false, 3), "{r:?}");
            let next = continuation(&asked, &r);
            assert_eq!(next[crate::server::RESUME], serde_json::json!([5, 6, 7]));
            assert_eq!(
                (next["max_tokens"].clone(), next["seed"].clone(), next["messages"].clone()),
                (10.into(), 3.into(), serde_json::json!([])),
                "the same request"
            );
            assert!(next.get("continue_final_message").is_none() && next["return_token_ids"] == true);
            let got = String::from_utf8(out).unwrap();
            assert_eq!(got.contains("token_ids"), client_asked, "{got}");
            assert!(got.contains("reasoning_content") && got.contains("tool_calls") && !got.contains("lost"), "{got}");
        }
        let mut r = Relayed::default();
        let call = ev("c", serde_json::json!({"tool_calls": [{"index": 0}]}), None);
        let _ = relay_events(&mut format!("{head}{}", chunk(&call)).as_bytes(), &mut Vec::new(), &mut r, false);
        assert!(r.opaque, "a reply with a tool call is not gone on from");
        let refusal = "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 2\r\n\r\n{}";
        let mut out = Vec::new();
        assert_eq!(relay_events(&mut refusal.as_bytes(), &mut out, &mut Relayed::default(), false), RelayEnd::Other(refusal.as_bytes().to_vec()));
        assert!(out.is_empty());
        assert_eq!(relay_events(&mut &b""[..], &mut out, &mut Relayed::default(), false), RelayEnd::Lost);
    }

    /// #451: a model unloaded for being idle sleeps: its weight files are held in the computer's memory within the budget, the longest asleep giving
    /// way; the model list says `sleeping`; the request that asks for it again wakes it, and the memory is given back; a model that is stopped or
    /// deleted holds nothing; and with no budget nothing sleeps.
    #[cfg(unix)] // (files are held in memory on Linux and macOS: on Windows nothing sleeps, `os::hold_file`)
    #[test]
    fn a_model_unloaded_for_being_idle_sleeps_on_its_files_within_the_budget() {
        struct Filed(Arc<Fakes>, PathBuf);
        impl Launcher for Filed {
            fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String> {
                self.0.start(spec)
            }
            fn files(&self, spec: &Spec) -> Vec<(PathBuf, u64)> {
                let p = self.1.join(spec.arg.replace('/', "-"));
                std::fs::metadata(&p).map(|m| vec![(p, m.len())]).unwrap_or_default()
            }
        }
        let dir = std::env::temp_dir().join(format!("glyd-sleep-{}-{}", std::process::id(), random_hex(4)));
        std::fs::create_dir_all(&dir).unwrap();
        for name in ["a-x", "a-y", "a-z"] {
            std::fs::write(dir.join(name), vec![7u8; 3 << 20]).unwrap();
        }
        let made = |budget: u64| {
            let f = Fakes::new();
            let p = Pool::new(
                Box::new(Filed(f.clone(), dir.clone())),
                Box::new(NoProbe),
                Config {
                    keep_alive: Some(Duration::ZERO),
                    max_loaded: 8,
                    margin: 0,
                    wait_for_room: Duration::ZERO,
                    autoload: true,
                    max_queue: None,
                    busy_timeout: None,
                },
            )
            .with_sleep(budget);
            (f, p)
        };
        let sleeping = |p: &Pool| -> Vec<String> {
            let v: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
            v["sleeping"].as_array().unwrap().iter().map(|s| s["model"].as_str().unwrap().to_string()).collect()
        };
        let used = |p: &Pool, m: &str| {
            let l = p.acquire(&spec(m)).unwrap();
            p.release(l);
            p.reap();
        };
        // room for two models' files of 3 MiB each
        let (f, p) = made(7 << 20);
        used(&p, "a/x");
        assert_eq!((sleeping(&p), p.status("a/x"), p.is_loaded("a/x")), (vec!["a/x".to_string()], "sleeping", false));
        // (#451: the figures the service's /metrics and `glyd ps` say of it)
        let fig = p.sleep_figures();
        assert_eq!((fig.sleeping, fig.wakes, fig.wake_last), (1, 0, None), "{fig:?}");
        assert!(fig.bytes > 0 && fig.budget > 0, "{fig:?}");
        let text = fig.metrics();
        assert!(
            text.contains("glyd_service_models_sleeping 1\n")
                && text.contains("glyd_service_wake_seconds_count 0\n")
                && !text.contains("glyd_service_last_wake_seconds "),
            "{text}"
        );
        let lines = sleeping_lines(&serde_json::from_str(&p.status_json(0)).unwrap());
        assert!(lines.len() == 2 && lines[0].starts_with("Asleep (off the GPU") && lines[1].contains("a/x") && lines[1].contains("asleep"), "{lines:?}");
        used(&p, "a/y");
        assert_eq!(sleeping(&p), ["a/x", "a/y"]);
        used(&p, "a/z");
        assert_eq!(sleeping(&p), ["a/y", "a/z"], "the longest asleep gives way");
        // asked for again: awake while it is loaded, and asleep again when it is idle
        let l = p.acquire(&spec("a/y")).unwrap();
        assert_eq!((sleeping(&p), p.status("a/y")), (vec!["a/z".to_string()], "loaded"));
        // (#451: asked to sleep by name: one that sleeps already, one that is not loaded, one in use; then the loaded one, which sleeps at once)
        assert_eq!(p.sleep_now("a/z"), Ok(false));
        assert_eq!(p.sleep_now("a/none-loaded").unwrap_err().0, 404);
        assert_eq!(p.sleep_now("a/y").unwrap_err().0, 409, "in use");
        // (a load of a model that slept is a wake, counted and timed)
        let fig = p.sleep_figures();
        assert!(fig.wakes == 1 && fig.wake_last.is_some(), "{fig:?}");
        assert!(
            fig.metrics().contains("glyd_service_wake_seconds_count 1\n") && fig.metrics().contains("glyd_service_last_wake_seconds "),
            "{}",
            fig.metrics()
        );
        let woke = sleeping_lines(&serde_json::from_str(&p.status_json(0)).unwrap());
        assert!(woke.last().is_some_and(|l| l.starts_with("Woken 1 time: the last load from sleep took")), "{woke:?}");
        p.release(l);
        assert_eq!((p.sleep_now("a/y"), p.status("a/y"), p.is_loaded("a/y")), (Ok(true), "sleeping", false), "asked to sleep, not waited for");
        p.reap();
        assert_eq!(sleeping(&p), ["a/z", "a/y"]);
        // deleted: it holds nothing; a model with no files known does not sleep
        p.hold_out(&["a/z".to_string()]).unwrap();
        assert_eq!(sleeping(&p), ["a/y"]);
        used(&p, "a/none");
        assert_eq!(sleeping(&p), ["a/y"]);
        assert!(f.starts.load(Ordering::SeqCst) >= 5);
        p.shutdown();
        // a model larger than the budget, and no budget: nothing sleeps
        for budget in [1 << 20, 0] {
            let (_, p) = made(budget);
            used(&p, "a/x");
            assert!(sleeping(&p).is_empty() && p.status("a/x") == "unloaded");
            if budget == 0 {
                assert_eq!(p.sleep_now("a/x").unwrap_err().0, 409, "no memory to sleep in");
            }
            p.shutdown();
        }
        // the file held: its bytes, and given back when dropped
        assert_eq!(crate::os::hold_file(&dir.join("a-x")).unwrap().len(), 3 << 20);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #257: among busy replicas a request goes to the one of the lowest load score, by what each says of its load (vLLM's replica front end's rule): a
    /// replica that says it holds sequences waiting with its KV cache nearly full is passed over for one that says it has room, whatever the scan's start,
    /// and what a replica said is asked again once it is no longer fresh.
    #[test]
    fn a_request_goes_to_the_replica_that_says_it_has_the_least_load() {
        struct Said(Arc<Fakes>, Arc<Mutex<std::collections::HashMap<u16, Seen>>>, Arc<AtomicUsize>);
        impl Launcher for Said {
            fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String> {
                self.0.start(spec)
            }
            fn seen(&self, port: u16) -> Option<Seen> {
                self.2.fetch_add(1, Ordering::SeqCst);
                self.1.lock().unwrap().get(&port).copied()
            }
        }
        let f = Fakes::new();
        let (said, asked) = (Arc::new(Mutex::new(std::collections::HashMap::new())), Arc::new(AtomicUsize::new(0)));
        let p = Pool::new(
            Box::new(Said(f.clone(), said.clone(), asked.clone())),
            Box::new(NoProbe),
            Config { keep_alive: None, max_loaded: 8, margin: 0, wait_for_room: Duration::ZERO, autoload: true, max_queue: None, busy_timeout: None },
        );
        let mut m = spec("a/x");
        m.own.replicas = 2;
        // both replicas loaded and busy with one request each
        let (a, b) = (p.acquire(&m).unwrap(), p.acquire(&m).unwrap());
        assert_ne!(a.port, b.port);
        // the first says it holds a queue with its cache nearly full; the second that it runs one sequence
        said.lock().unwrap().insert(a.port, Seen { running: 4, waiting: 5, kv_usage: 0.9 });
        said.lock().unwrap().insert(b.port, Seen { running: 1, waiting: 0, kv_usage: 0.2 });
        let mut more = Vec::new();
        for _ in 0..4 {
            let l = p.acquire(&m).unwrap();
            assert_eq!(l.port, b.port, "the replica with room, wherever the scan starts");
            more.push(l);
        }
        // (what each said is kept for a moment, not asked for every request; and asked again after it)
        let first = asked.load(Ordering::SeqCst);
        assert!((2..=8).contains(&first), "{first}");
        std::thread::sleep(SEEN_FOR + Duration::from_millis(50));
        said.lock().unwrap().insert(a.port, Seen::default());
        let l = p.acquire(&m).unwrap();
        assert_eq!(l.port, a.port, "said again: the first has the fewest in flight now");
        assert!(asked.load(Ordering::SeqCst) > first);
        for l in more.into_iter().chain([a, b, l]) {
            p.release(l);
        }
        p.shutdown();
    }

    /// #257: a model with `replicas` is as many servers, each on its own GPUs, and a request goes to an idle one, loads the next where the loaded ones are
    /// busy, and past the last goes to the one with the fewest in flight; a model's key says whether one is loaded, unloads them all and pins them all.
    #[test]
    fn a_models_replicas_share_its_requests_and_load_as_they_are_needed() {
        let f = Fakes::new();
        let p = pool(&f, None, 8);
        let mut m = spec("a/x");
        m.own.replicas = 3;
        let started = || f.log.lock().unwrap().iter().filter(|l| l.starts_with("start ")).cloned().collect::<Vec<_>>();
        // one request at a time: one replica serves them all, and no other is loaded
        for _ in 0..4 {
            let l = p.acquire(&m).unwrap();
            p.release(l);
        }
        assert_eq!(started().len(), 1);
        assert!(p.is_loaded("a/x") && p.status("a/x") == "loaded");
        // requests at once: each takes an idle replica or loads the next, then the fourth goes to one already busy
        let held: Vec<Lease> = (0..4).map(|_| p.acquire(&m).unwrap()).collect();
        let mut ports: Vec<u16> = held.iter().map(|l| l.port).collect();
        ports.sort_unstable();
        ports.dedup();
        assert_eq!(ports.len(), 3, "three replicas serve four requests at once");
        let mut all = started();
        all.sort();
        assert_eq!(all, ["start a/x@#1", "start a/x@#2", "start a/x@#3"]);
        // six more: each replica ends with as many as the others (the fewest in flight first)
        let more: Vec<Lease> = (0..5).map(|_| p.acquire(&m).unwrap()).collect();
        let count = |port: u16| held.iter().chain(&more).filter(|l| l.port == port).count();
        assert_eq!(ports.iter().map(|&q| count(q)).collect::<Vec<_>>(), [3, 3, 3]);
        for l in held.into_iter().chain(more) {
            p.release(l);
        }
        // the load score (vLLM's): the requests in flight or the sequences said, and waiting ones weighed again past half the KV cache
        assert_eq!(replica_score(3, None), 3.0);
        assert_eq!(replica_score(1, Some(Seen { running: 4, waiting: 2, kv_usage: 0.4 })), 6.0);
        assert_eq!(replica_score(1, Some(Seen { running: 4, waiting: 2, kv_usage: 1.0 })), 12.0);
        assert_eq!(replica_score(9, Some(Seen { running: 1, waiting: 0, kv_usage: 0.9 })), 9.0);
        let said = serde_json::json!({"running": 2, "waiting": 1, "capacity": {"kv_cache": {"bytes": 750, "planned_bytes": 1000}}});
        assert_eq!(seen_of(&said), Some(Seen { running: 2, waiting: 1, kv_usage: 0.75 }));
        assert_eq!(seen_of(&serde_json::json!({"running": 2, "waiting": 0, "capacity": null})), Some(Seen { running: 2, waiting: 0, kv_usage: 0.0 }));
        assert_eq!(seen_of(&serde_json::json!({"state": "loading"})), None);
        // a pin of the model is every replica's, and its key unloads them all
        p.pin("a/x", true);
        assert_eq!(p.unload_now("a/x@#1"), Some(false));
        p.pin("a/x", false);
        assert_eq!(p.unload(Some("a/x")), 3);
        assert!(!p.is_loaded("a/x"));
        // with no load on request, a model whose replicas are not loaded is refused as any other
        let quiet = Pool::new(
            Box::new(f.clone()),
            Box::new(NoProbe),
            Config { keep_alive: None, max_loaded: 8, margin: 0, wait_for_room: Duration::ZERO, autoload: false, max_queue: None, busy_timeout: None },
        );
        assert_eq!(quiet.acquire_asked(&m, None).err(), Some((400, "model is not loaded".to_string())));
        p.shutdown();
        // each replica's GPUs: its share of the model's devices, else the GPU of its number, else the list as it is
        let devices = |spec: &Spec| spec.own.flags.iter().find(|(f, _)| f == "devices").and_then(|(_, v)| v.clone());
        assert_eq!((0..3).map(|i| devices(&replica_of(&m, i, 3))).collect::<Vec<_>>(), [Some("0".into()), Some("1".into()), Some("2".into())]);
        m.own.flags = vec![("devices".into(), Some("4, 5,6,7".into())), ("context".into(), Some("8192".into()))];
        m.own.replicas = 2;
        let r = replica_of(&m, 1, 2);
        assert_eq!((devices(&r), r.arg.as_str(), r.serve.as_deref(), r.name.as_str()), (Some("6,7".into()), "a/x@#2", Some("a/x"), "a/x (replica 2 of 2)"));
        assert!(r.own.flags.contains(&("context".to_string(), Some("8192".to_string()))) && r.own.replicas == 1);
        assert_eq!(devices(&replica_of(&m, 0, 3)), Some("4, 5,6,7".into()), "a list that does not divide is every replica's");
        assert_eq!((model_key("a/x@#2"), model_key("a/x@v"), repo_of_key("a/x:linnet@#2")), ("a/x", "a/x@v", "a/x"));
    }

    /// llama.cpp's router's options: `--no-models-autoload` (a request for a model that is not loaded is refused 400 in its words, unless its `?autoload=true`
    /// says to load it; one that is loaded is served), the memory margin in MiB, and `--stop-timeout` (an unloaded model's program asked to end, and killed only
    /// past its grace).
    #[test]
    fn the_routers_options_load_on_request_margin_and_stop() {
        let f = Fakes::new();
        let p = Pool::new(
            Box::new(f.clone()),
            Box::new(NoProbe),
            Config { keep_alive: None, max_loaded: 2, margin: 0, wait_for_room: Duration::ZERO, autoload: false, max_queue: None, busy_timeout: None },
        );
        assert_eq!(p.acquire_asked(&spec("a/x"), None).err(), Some((400, "model is not loaded".to_string())));
        assert_eq!(f.starts.load(Ordering::SeqCst), 0);
        let l = p.acquire_asked(&spec("a/x"), Some(true)).unwrap();
        p.release(l);
        let l = p.acquire_asked(&spec("a/x"), None).unwrap();
        p.release(l);
        assert_eq!((f.starts.load(Ordering::SeqCst), p.acquire_asked(&spec("a/y"), Some(false)).is_err()), (1, true));
        p.shutdown();
        assert_eq!((autoload_of("model=m&autoload=false"), autoload_of("autoload=1"), autoload_of("model=m")), (Some(false), Some(true), None));
        let opts = |w: &[&str]| router_options(&Args::from(["service"].iter().chain(w).map(|x| x.to_string())));
        assert_eq!(opts(&[]), Ok((DEFAULT_MARGIN, Duration::ZERO, true)));
        assert_eq!(opts(&["--models-memory-margin", "1024", "--stop-timeout", "10", "--no-models-autoload"]), Ok((1 << 30, Duration::from_secs(10), false)));
        assert!(opts(&["--stop-timeout", "soon"]).unwrap_err().contains("not a number of seconds"));
        // (a program asked to end ends of the signal within its grace; with none it is killed)
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            for (grace, signal) in [(Duration::from_secs(60), 15), (Duration::ZERO, 9)] {
                let mut c = Child { child: std::process::Command::new("sleep").arg("600").spawn().unwrap(), port: 0, grace };
                c.stop();
                assert_eq!(c.child.try_wait().unwrap().and_then(|s| s.signal()), Some(signal), "{grace:?}");
            }
        }
    }

    /// Ollama's bound of the requests that wait for their model (one waits for a load, and the next for another model is refused 503 at once, in Ollama's
    /// words), and LocalAI's busy timeout (a model with a request open past it is ended; an idle one is not, and the late request's release is no fault).
    #[test]
    fn the_requests_that_wait_are_bounded_and_a_stuck_model_is_ended() {
        let f = Arc::new(Fakes { delay: Duration::from_secs(1), ..Arc::try_unwrap(Fakes::new()).ok().unwrap() });
        let cfg = |max_queue, busy_timeout| Config {
            keep_alive: None,
            max_loaded: 4,
            margin: 0,
            wait_for_room: Duration::ZERO,
            autoload: true,
            max_queue,
            busy_timeout,
        };
        let p = Arc::new(Pool::new(Box::new(f.clone()), Box::new(NoProbe), cfg(Some(1), None)));
        let p2 = p.clone();
        let first = std::thread::spawn(move || p2.acquire(&spec("a/x")).map(|l| p2.release(l)));
        let t = Instant::now();
        while p.status("a/x") != "loading" {
            assert!(t.elapsed() < Duration::from_secs(10), "the first load did not begin");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(p.acquire(&spec("a/y")).err(), Some((503, MAX_QUEUE.to_string())));
        first.join().unwrap().unwrap();
        // (a model that is loaded is served whatever waits)
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release(l);
        p.shutdown();
        let f = Fakes::new();
        let p = Pool::new(Box::new(f.clone()), Box::new(NoProbe), cfg(None, Some(Duration::from_millis(1))));
        let idle = p.acquire(&spec("a/y")).unwrap();
        p.release(idle);
        let stuck = p.acquire(&spec("a/x")).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        assert_eq!((p.reap(), p.loaded()), (1, vec!["a/y".to_string()]));
        p.release(stuck);
        assert_eq!(p.loaded(), ["a/y"]);
        let opts = |w: &[&str]| queue_options(&Args::from(["service"].iter().chain(w).map(|x| x.to_string())));
        assert_eq!(opts(&["--max-queue", "512", "--busy-timeout", "300"]), Ok((Some(512), Some(Duration::from_secs(300)))));
        assert_eq!(opts(&["--busy-timeout", "0"]), Ok((None, None)));
        assert!(opts(&["--max-queue", "0"]).unwrap_err().contains("1 or more"));
        p.shutdown();
    }

    /// llama.cpp's `load-on-startup`: a model whose section says `load_on_startup = true` is loaded when the service starts, before any request names it; the
    /// others are not; a key of another kind is refused at the start.
    #[test]
    fn a_model_the_file_says_is_loaded_when_the_service_starts() {
        let text = "[model.\"a/x\"]\nload_on_startup = true\n\n[model.\"a/y\"]\nload_on_startup = false\n";
        let file = crate::config::File::parse(text, Path::new("/c/config.toml")).unwrap();
        assert_eq!(file.on_startup(), ["a/x"]);
        let bad = crate::config::File::parse("[model.\"a/x\"]\nload_on_startup = \"yes\"\n", Path::new("/c/config.toml")).unwrap_err();
        assert!(bad.contains("load_on_startup: it holds true or false"), "{bad}");
        let f = Fakes::new();
        let (_addr, sv) = live_with(&f, None, None, true, Models { file, ..Models::default() });
        let t = Instant::now();
        while sv.pool.loaded().is_empty() {
            assert!(t.elapsed() < Duration::from_secs(10), "nothing was loaded at the start");
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!((sv.pool.loaded(), f.starts.load(Ordering::SeqCst)), (vec!["a/x".to_string()], 1));
        sv.pool.shutdown();
    }

    #[test]
    fn a_model_loads_on_its_first_request_and_is_reused() {
        let f = Fakes::new();
        let p = pool(&f, None, 2);
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release(l);
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release(l);
        assert_eq!(f.starts.load(Ordering::SeqCst), 1);
        assert_eq!(p.loaded(), ["a/x"]);
        let st: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
        assert_eq!((st["models"][0]["requests"].as_u64(), st["models"][0]["in_flight"].as_u64(), st["service"].as_str()), (Some(2), Some(0), Some("glyd")));
        p.shutdown();
    }

    #[test]
    fn requests_for_one_model_that_come_together_load_it_once() {
        let f = Arc::new(Fakes { delay: Duration::from_millis(200), ..Arc::try_unwrap(Fakes::new()).ok().unwrap() });
        let p = Arc::new(pool(&f, None, 2));
        let ts: Vec<_> = (0..4)
            .map(|_| {
                let p = p.clone();
                std::thread::spawn(move || {
                    let l = p.acquire(&spec("a/x")).unwrap();
                    std::thread::sleep(Duration::from_millis(30));
                    p.release(l);
                })
            })
            .collect();
        for t in ts {
            t.join().unwrap();
        }
        assert_eq!(f.starts.load(Ordering::SeqCst), 1);
        p.shutdown();
    }

    #[test]
    fn an_idle_model_is_unloaded_after_the_keep_alive_and_a_busy_one_is_not() {
        let f = Fakes::new();
        let p = pool(&f, Some(Duration::from_millis(100)), 2);
        let busy = p.acquire(&spec("a/busy")).unwrap();
        let l = p.acquire(&spec("a/idle")).unwrap();
        p.release(l);
        assert_eq!(p.reap(), 0, "not yet idle for the keep-alive");
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(p.reap(), 1);
        assert_eq!(p.loaded(), ["a/busy"]);
        assert!(f.log.lock().unwrap().contains(&"stop a/idle".to_string()));
        p.release(busy);
        std::thread::sleep(Duration::from_millis(150));
        assert_eq!(p.reap(), 1);
        assert!(p.loaded().is_empty());
        // and loads again on the next request
        let l = p.acquire(&spec("a/idle")).unwrap();
        p.release(l);
        assert_eq!(f.starts.load(Ordering::SeqCst), 3);
        p.shutdown();
        // never: nothing is unloaded by time
        let p = pool(&f, None, 2);
        let l = p.acquire(&spec("a/y")).unwrap();
        p.release(l);
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(p.reap(), 0);
        p.shutdown();
    }

    #[test]
    fn the_least_recently_used_idle_model_makes_room_and_a_pool_of_busy_ones_refuses() {
        let f = Fakes::new();
        let p = pool(&f, None, 2);
        let a = p.acquire(&spec("a/a")).unwrap();
        p.release(a);
        std::thread::sleep(Duration::from_millis(10));
        let b = p.acquire(&spec("a/b")).unwrap();
        p.release(b);
        let c = p.acquire(&spec("a/c")).unwrap(); // (a is the least recently used)
        assert_eq!(p.loaded(), ["a/b", "a/c"]);
        let b = p.acquire(&spec("a/b")).unwrap();
        let err = p.acquire(&spec("a/d")).err().expect("both are in use");
        assert_eq!(err.0, 503, "{}", err.1);
        assert!(err.1.contains("busy"), "{}", err.1);
        p.release(b);
        p.release(c);
        p.shutdown();
    }

    #[test]
    fn two_different_models_that_arrive_together_do_not_both_take_the_last_place() {
        let f = Arc::new(Fakes { delay: Duration::from_millis(150), ..Arc::try_unwrap(Fakes::new()).ok().unwrap() });
        let p = Arc::new(Pool::new(
            Box::new(f.clone()),
            Box::new(NoProbe),
            Config { keep_alive: None, max_loaded: 1, margin: 0, wait_for_room: Duration::from_secs(5), autoload: true, max_queue: None, busy_timeout: None },
        ));
        let ts: Vec<_> = ["a/a", "a/b"]
            .iter()
            .map(|n| {
                let (p, n) = (p.clone(), n.to_string());
                std::thread::spawn(move || {
                    let l = p.acquire(&spec(&n)).expect("one waits for the other's load, then takes its place");
                    std::thread::sleep(Duration::from_millis(20));
                    p.release(l);
                })
            })
            .collect();
        for t in ts {
            t.join().unwrap();
        }
        assert_eq!(p.loaded().len(), 1, "never more than the limit: {:?}", p.loaded());
        assert_eq!(f.starts.load(Ordering::SeqCst), 2);
        p.shutdown();
    }

    #[test]
    fn a_load_that_fails_for_want_of_memory_is_tried_again_with_the_idle_models_unloaded() {
        let f = Arc::new(Fakes { fail_when_more_than: Some(1), ..Arc::try_unwrap(Fakes::new()).ok().unwrap() });
        let p = pool(&f, None, 3);
        let l = p.acquire(&spec("a/small")).unwrap();
        p.release(l);
        let l = p.acquire(&spec("a/big")).unwrap(); // (does not fit beside small: small goes, big loads)
        assert_eq!(p.loaded(), ["a/big"]);
        // a model in use is not taken out for it
        let err = p.acquire(&spec("a/other")).err().expect("no room");
        assert_eq!(err.0, 503);
        assert!(err.1.contains("out of memory"), "{}", err.1);
        assert_eq!(p.loaded(), ["a/big"]);
        p.release(l);
        p.shutdown();
    }

    /// #563: what Ollama's routes get wrong they answer in Ollama's shape, `{"error": "..."}` with the words in a string, as its clients read it (an error that is an
    /// object with a `message` is OpenAI's): a model that fails to load (`/api/show`, `/api/chat`), a name that is not downloaded, a keep-alive that is no time, a key
    /// that is missing, a route that is not there. The same failures of an OpenAI route stay OpenAI's.
    #[test]
    fn ollamas_routes_answer_their_errors_in_ollamas_shape() {
        let f = Arc::new(Fakes { fail_when_more_than: Some(0), ..Arc::try_unwrap(Fakes::new()).ok().unwrap() });
        let (addr, _sv) = live_service(&f, None, Some("k"), true);
        let auth = [("Authorization", "Bearer k")];
        let ollama = |c: u16, b: &str, code: u16, words: &str| {
            let v: serde_json::Value = serde_json::from_str(b).unwrap_or_default();
            assert!(c == code && v["error"].as_str().is_some_and(|e| e.contains(words)) && v.as_object().is_some_and(|o| o.len() == 1), "{c}: {b}");
        };
        let openai = |c: u16, b: &str, code: u16, words: &str| {
            let v: serde_json::Value = serde_json::from_str(b).unwrap_or_default();
            assert!(c == code && v["error"]["message"].as_str().is_some_and(|e| e.contains(words)), "{c}: {b}");
        };
        let show = r#"{"model":"a/x"}"#;
        let chat = r#"{"model":"a/x","messages":[{"role":"user","content":"hi"}]}"#;
        // the model fails to load (the fake has no room for any): Ollama's routes say so as Ollama does; OpenAI's as OpenAI does
        let (c, b) = http(addr, "POST", "/api/show", &auth, show);
        ollama(c, &b, 503, "out of memory");
        let (c, b) = http(addr, "POST", "/api/chat", &auth, chat);
        ollama(c, &b, 503, "out of memory");
        let (c, b) = http(addr, "POST", "/api/generate", &auth, r#"{"model":"a/x","prompt":"hi"}"#);
        ollama(c, &b, 503, "out of memory");
        let (c, b) = http(addr, "POST", "/v1/chat/completions", &auth, chat);
        openai(c, &b, 503, "out of memory");
        // a name that is not downloaded, a keep-alive that is no time
        let (c, b) = http(addr, "POST", "/api/show", &auth, r#"{"model":"b/nothere"}"#);
        ollama(c, &b, 404, "is not downloaded: glyd pull b/nothere");
        let (c, b) = http(addr, "POST", "/api/chat", &auth, r#"{"model":"a/x","messages":[],"keep_alive":"soon"}"#);
        ollama(c, &b, 400, "keep_alive");
        let (c, b) = http(addr, "POST", "/v1/chat/completions", &auth, r#"{"model":"b/nothere"}"#);
        openai(c, &b, 404, "is not downloaded");
        // no key, a route that is not there, a host that is not this computer's
        let (c, b) = http(addr, "POST", "/api/show", &[], show);
        ollama(c, &b, 401, "API key");
        let (c, b) = http(addr, "GET", "/v1/models", &[], "");
        openai(c, &b, 401, "API key");
        let (c, b) = http(addr, "GET", "/api/nothing", &auth, "");
        ollama(c, &b, 404, "not found");
        let (c, b) = http(addr, "GET", "/api/tags", &[("Authorization", "Bearer k"), ("Host", "evil.example:11434")], "");
        assert_eq!(c, 421, "{b}");
        ollama(c, &b, 421, "");
        assert_eq!(f.starts.load(Ordering::SeqCst), 0, "no model was started by these");
    }

    #[test]
    fn a_model_loaded_at_a_level_packed_here_is_in_the_list_by_the_name_it_was_asked_for() {
        let m = Manifest::load();
        let entry = |name: &str| models::resolve(name, &m).unwrap().unwrap();
        let of = |repo: String, name: Option<&str>| models::Local {
            repo,
            bytes: 1,
            level: "penguin".into(),
            name: name.map(str::to_string),
            license: None,
            part: None,
        };
        let local = [of(entry("qwen3.8:27b").repo, Some("qwen3.8:27b")), of("org/other".into(), None)];
        let key_of = |id: &str| spec_of(id, &m, &local).ok().map(|s| s.arg);
        let loaded = |names: &[&str]| -> Vec<(String, String)> { names.iter().map(|n| spec_of(n, &m, &local).unwrap()).map(|s| (s.name, s.arg)).collect() };
        let list = |names: &[&str]| listed(&local, &loaded(names), &key_of);
        let here = ["qwen3.8:27b", "org/other"];
        assert_eq!(list(&[]), here);
        assert_eq!(list(&here), here);
        // at a level the name has it, and what is asked about by that name is what is loaded
        assert_eq!(list(&["qwen3.8:27b:linnet", "org/other:linnet"]), [here[0], here[1], "qwen3.8:27b:linnet", "org/other:linnet"]);
        assert_eq!(key_of("qwen3.8:27b:linnet"), Some(loaded(&["qwen3.8:27b:linnet"])[0].1.clone()));
        // a replica's key is its model's, and a server of a variant's own has the variant's name
        assert_eq!(listed(&local, &[("org/other".into(), format!("org/other{REPLICA_MARK}2"))], &key_of), here);
        assert_eq!(listed(&local, &[("mine".into(), "org/other@mine".into())], &key_of), [here[0], here[1], "mine"]);
    }

    /// The service's chat page (`/chat`): the page of `glyd serve` with its headers (no script but its own, no other host asked), behind the same Host rule as
    /// everything here; `/v1/models` marks the config file's `default_model`, under the name its line has, and a request that names no model is the default's.
    #[test]
    fn the_chat_page_opens_with_the_default_model_and_a_request_that_names_none_is_its() {
        let f = Fakes::new();
        let named = |m: &str| Models { file: crate::config::File { default_model: Some(m.to_string()), ..Default::default() }, ..Models::default() };
        let (addr, sv) = live_with(&f, None, Some("k"), true, named("a/y"));
        let auth = [("Authorization", "Bearer k")];
        let mut c = TcpStream::connect(addr).unwrap();
        write!(c, "GET /chat?model=a%2Fx HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
        let mut page = String::new();
        c.read_to_string(&mut page).unwrap();
        let (head, body) = page.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200") && head.contains("default-src 'none'") && head.contains("frame-ancestors 'none'"), "{head}");
        assert_eq!(body, crate::server::page_for("127.0.0.1", crate::server::over_ssh()));
        assert_eq!(http(addr, "GET", "/chat", &[("Host", "evil.example")], "").0, 421);
        assert!(http(addr, "GET", "/", &[], "").1.contains("href=\"/chat\""));
        // (its letters come from the service too: every file that the page names, with no key)
        let fonts: Vec<&str> = body.split("url(").skip(1).filter_map(|s| s.split(')').next()).filter(|s| s.starts_with('/')).collect();
        assert_eq!(fonts.len(), 2, "{fonts:?}");
        for f in fonts {
            let mut c = TcpStream::connect(addr).unwrap();
            write!(c, "GET {f} HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n").unwrap();
            let mut got = Vec::new();
            c.read_to_end(&mut got).unwrap();
            assert!(
                got.starts_with(b"HTTP/1.1 200") && got.ends_with(crate::server::font(f).unwrap()),
                "{f}: {}",
                String::from_utf8_lossy(&got[..got.len().min(200)])
            );
        }
        let list: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/v1/models", &auth, "").1).unwrap();
        let marked: Vec<_> =
            list["data"].as_array().unwrap().iter().filter(|m| !m["default"].is_null()).map(|m| (m["id"].clone(), m["default"].clone())).collect();
        assert_eq!(marked, [("a/y".into(), true.into())]);
        // no model named, or an empty name: the default's, which is loaded for it; a request that names one is that one's
        for body in [r#"{"messages":[]}"#, r#"{"model":"","messages":[]}"#] {
            assert_eq!(http(addr, "POST", "/v1/chat/completions", &auth, body).0, 200);
        }
        assert_eq!(sv.pool.loaded(), ["a/y"]);
        assert_eq!(http(addr, "POST", "/v1/chat/completions", &auth, r#"{"model":"a/x","messages":[]}"#).0, 200);
        assert_eq!(sv.pool.loaded().len(), 2);
        // one that is not downloaded is marked nowhere, and refused in words as one that is asked for
        let (addr, _sv) = live_with(&f, None, None, true, named("b/nothere"));
        assert!(!http(addr, "GET", "/v1/models", &[], "").1.contains("\"default\""));
        let (c, b) = http(addr, "POST", "/v1/chat/completions", &[], r#"{"messages":[]}"#);
        assert!(c == 404 && b.contains("glyd pull b/nothere"), "{b}");
    }

    /// The icon's program (glyd-tray) has the two MACs written out for itself: for the same words they are the service's (`the_macs_are_the_services` there).
    #[test]
    fn the_icons_macs_are_the_services() {
        let secret = "0123456789abcdef".repeat(4);
        let proof = proof_of(Role::Service, &secret, [127, 0, 0, 1].into(), 11434, "00ff");
        assert_eq!(proof, "5cb3b80d8e38dad07e2f7792b0126b370cd7b46ec098b6fcb7c78c52152628da");
        let auth = control_auth(&secret, 11434, "POST", "/v1/glyd/load", "{}", 1_800_000_000);
        assert_eq!(auth, "1800000000.e77eee6374a17932201f709cd5af18bc71039be68f31d2c5471dcc7548020bcf");
    }

    #[test]
    fn a_worker_that_ended_is_started_again() {
        let f = Fakes::new();
        let p = pool(&f, None, 2);
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release(l);
        p.lock().entries[0].handle.stop(); // (it crashed)
        let l = p.acquire(&spec("a/x")).unwrap();
        p.release(l);
        assert_eq!(f.starts.load(Ordering::SeqCst), 2);
        p.shutdown();
    }

    #[test]
    fn unload_takes_a_named_model_or_all_the_idle_ones() {
        let f = Fakes::new();
        let p = pool(&f, None, 3);
        for n in ["a/a", "a/b", "a/c"] {
            let l = p.acquire(&spec(n)).unwrap();
            p.release(l);
        }
        let busy = p.acquire(&spec("a/c")).unwrap();
        assert_eq!(p.unload(Some("a/a")), 1);
        assert_eq!(p.unload(Some("a/zzz")), 0);
        assert_eq!(p.unload(None), 1, "b: c is in use");
        assert_eq!(p.loaded(), ["a/c"]);
        p.release(busy);
        p.shutdown();
    }

    /// A service on a free loopback port, with fake workers and `a/x` and `a/y` downloaded.
    fn live_service(f: &Arc<Fakes>, keep: Option<Duration>, key: Option<&str>, local_only: bool) -> (SocketAddr, Arc<Server>) {
        live_with(f, keep, key, local_only, Models::default())
    }

    /// `live_service` with what it serves its models with (`models`: the config file's sections, the variants).
    pub(super) fn live_with(f: &Arc<Fakes>, keep: Option<Duration>, key: Option<&str>, local_only: bool, models: Models) -> (SocketAddr, Arc<Server>) {
        live_tls(f, keep, key, local_only, models, None, crate::server::Times::default())
    }

    /// `live_with` serving `tls` where it is given.
    fn live_tls(
        f: &Arc<Fakes>,
        keep: Option<Duration>,
        key: Option<&str>,
        local_only: bool,
        models: Models,
        tls: Option<Arc<crate::server::tls::Tls>>,
        times: crate::server::Times,
    ) -> (SocketAddr, Arc<Server>) {
        live_in(f, keep, key, local_only, models, tls, times, crate::server::conns::unshared())
    }

    /// `metrics_no_auth` opens the figures alone, and `ollama_port` has the service answer at a second port as at its own: it proves itself there, and a request that manages the
    /// models is signed for the port that it goes to.
    #[test]
    fn the_figures_are_opened_and_a_second_port_is_the_services_too() {
        let (addr, sv) = live_with(&Fakes::new(), None, Some("sesame"), true, Models::default());
        let asked = |addr: SocketAddr, path: &str, key: Option<&str>| get(addr, path, key, Duration::from_secs(5)).unwrap();
        assert_eq!([asked(addr, "/metrics", None).0, asked(addr, "/metrics", Some("sesame")).0], [401, 200]);
        let _ = sv.said.set(Said { access: true, metrics: true });
        assert_eq!([asked(addr, "/metrics", None).0, asked(addr, "/v1/models", None).0, asked(addr, "/api/tags", None).0], [200, 401, 401]);
        let free = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let given = |port: u16| Args { pos: vec!["service".into()], flags: vec![("ollama-port".into(), Some(port.to_string()))] };
        // (its own port is one listener, not two)
        also_on_ollamas_port(&given(addr.port()), "127.0.0.1", addr.port(), &sv, None);
        also_on_ollamas_port(&given(free), "127.0.0.1", addr.port(), &sv, None);
        let there = SocketAddr::from(([127, 0, 0, 1], free));
        assert_eq!([asked(there, "/api/tags", Some("sesame")).0, asked(there, "/api/tags", None).0], [200, 401]);
        proved_conn(("127.0.0.1", free), SECRET, Role::Service).unwrap_or_else(|_| panic!("it does not prove itself at its second port"));
        let body = "{\"all\":true}";
        for (at, signed, code) in [(there, there, 200), (there, addr, 403), (addr, there, 403), (addr, addr, 200)] {
            let auth = control_auth(SECRET, signed.port(), "POST", "/v1/glyd/unload", body, now_secs());
            let got = send_as(at, "POST", "/v1/glyd/unload", Some(body), Some("sesame"), Some(&auth), Duration::from_secs(5)).unwrap();
            assert_eq!(got.0, code, "{at} signed for {signed}: {}", got.1);
        }
    }

    /// `live_tls` with its connections held to `conns`.
    #[allow(clippy::too_many_arguments)]
    fn live_in(
        f: &Arc<Fakes>,
        keep: Option<Duration>,
        key: Option<&str>,
        local_only: bool,
        models: Models,
        tls: Option<Arc<crate::server::tls::Tls>>,
        times: crate::server::Times,
        conns: Arc<crate::server::conns::Conns>,
    ) -> (SocketAddr, Arc<Server>) {
        let more = f.clone();
        let have = move || {
            let all = ["a/x", "a/y", "a/z"].map(String::from).into_iter().chain(more.here.lock().unwrap().clone());
            all.map(|repo| models::Local { repo, bytes: 1, level: "penguin".into(), name: None, license: None, part: None }).collect()
        };
        let none = Store {
            cache: PathBuf::from("no-cache"),
            packed: PathBuf::from("no-packed"),
            hub: Box::new(|| Err("no Hub in this test".to_string())),
            fit: Box::new(made_up_fit),
        };
        let admin = Admin { store: none, allow_pull: false, remote: false, unsigned_local: false };
        let (addr, _stop, sv) = serve_with(
            "127.0.0.1:0",
            pool(f, keep, 2),
            Manifest::load(),
            Box::new(have),
            key.map(str::to_string),
            SECRET.to_string(),
            local_only,
            models,
            admin,
            tls,
            times,
            conns,
        )
        .unwrap();
        (addr, sv)
    }

    /// A service whose connections are held to `limits`, with fake workers.
    fn bounded(limits: crate::server::conns::Limits) -> (SocketAddr, Arc<Server>) {
        live_in(&Fakes::new(), None, None, true, Models::default(), None, crate::server::Times::default(), crate::server::conns::Conns::new(limits))
    }

    /// What the service answered on `s` (a request written to it, or none): its status and all it sent, read to its end.
    fn answered(s: &mut TcpStream) -> (u16, String) {
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        (out.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0), out)
    }

    /// Waits up to 20 s for `what` to hold.
    fn until(what: impl Fn() -> bool, why: &str) {
        let t = Instant::now();
        while !what() {
            assert!(t.elapsed() < Duration::from_secs(20), "{why}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A burst of connections past the service's bound (#1115): those past it are answered 503 at once and let go, the accept loop goes on, and when the
    /// burst ends the service answers as before; its health says how many connections it holds, and `full` where the last place is taken.
    #[test]
    fn a_burst_past_the_bound_is_refused_and_the_service_goes_on() {
        let (addr, sv) = bounded(crate::server::conns::Limits { open: 4, per_address: 0, body_per_address: 0 });
        // (three that send nothing hold their threads, waiting for a request)
        let idle: Vec<TcpStream> = (0..3).map(|_| TcpStream::connect(addr).unwrap()).collect();
        until(|| sv.conns.open() == 3, "the three taken");
        // (the fourth place: the health says it is the last)
        let (st, body) = http(addr, "GET", "/health", &[], "");
        assert_eq!(st, 200, "{body}");
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            (v["connections"]["open"].as_u64(), v["connections"]["most"].as_u64(), v["connections"]["full"].as_bool()),
            (Some(4), Some(4), Some(true)),
            "{body}"
        );
        until(|| sv.conns.open() == 3, "the health's place given back");
        let mut last = TcpStream::connect(addr).unwrap();
        until(|| sv.conns.open() == 4, "the fourth taken");
        // (a burst past the bound: each answered 503 at once)
        for _ in 0..20 {
            let mut over = TcpStream::connect(addr).unwrap();
            let (st, out) = answered(&mut over);
            assert!(st == 503 && out.contains("too many connections") && out.contains("Retry-After: 1"), "{out}");
        }
        last.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        assert_eq!(answered(&mut last).0, 200, "the connections taken are answered");
        drop(idle);
        until(|| sv.conns.open() == 0, "the places given back as the connections close");
        let (st, body) = http(addr, "GET", "/health", &[], "");
        assert!(st == 200 && body.contains("\"full\":false"), "{body}");
    }

    /// A connection's thread that the system will not start (#1115): the connection is answered 503 and the accept loop goes on; the next is served.
    #[test]
    fn a_thread_that_cannot_be_started_is_refused_and_the_loop_goes_on() {
        let (addr, sv) = bounded(crate::server::conns::Limits { open: 64, per_address: 0, body_per_address: 0 });
        FAIL_THREADS.lock().unwrap().insert(addr.port(), 3);
        for _ in 0..3 {
            let mut c = TcpStream::connect(addr).unwrap();
            let (st, out) = answered(&mut c);
            assert!(st == 503 && out.contains("no thread to answer on"), "{out}");
        }
        assert_eq!(http(addr, "GET", "/health", &[], "").0, 200, "the accept loop went on");
        until(|| sv.conns.open() == 0, "the refused gave their places back");
    }

    /// One address holds its share of the service's connections (#1115): past it, 503 at once, while another address is served.
    #[test]
    fn one_address_holds_its_share_of_the_service() {
        let (addr, sv) = bounded(crate::server::conns::Limits { open: 64, per_address: 2, body_per_address: 0 });
        let lo: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let held: Vec<TcpStream> = (0..2).map(|_| TcpStream::connect(addr).unwrap()).collect();
        until(|| sv.conns.of(lo) == 2, "the two taken");
        let mut over = TcpStream::connect(addr).unwrap();
        let (st, out) = answered(&mut over);
        assert!(st == 503 && out.contains("from this address"), "{out}");
        #[cfg(unix)]
        if let Some(mut other) = crate::server::tls::tests::connect_from(std::net::Ipv4Addr::new(127, 0, 0, 2), addr) {
            other.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
            assert_eq!(answered(&mut other).0, 200, "another address is served");
        }
        drop(held);
        until(|| sv.conns.of(lo) == 0, "the places given back");
        assert_eq!(http(addr, "GET", "/health", &[], "").0, 200);
    }

    /// The service serves TLS on its own listener: a request over HTTPS is answered (the model list, a reply passed from its model's worker, /health); plain
    /// HTTP is still taken from this computer's own address (its commands': `glyd ps`, `stop`) where client certificates are not required. Where they are,
    /// a client without one is refused at the handshake, and a plain request is answered 400 with the address to use.
    #[test]
    fn the_service_serves_tls_and_plain_only_from_this_computer() {
        use crate::server::tls::{tests as t, ClientAuth, Tls};
        let ca = t::Authority::new("Test CA");
        let clients = t::Authority::new("Clients CA");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let mine = clients.leaf(&["client-a"], 2020, 2099, true);
        let dir = t::Dir::new("service");
        let f = Fakes::new();
        let tls = Arc::new(Tls::new(t::files(&dir, &leaf, None, ClientAuth::Off)).unwrap());
        let (addr, sv) = live_tls(&f, None, None, true, Models::default(), Some(tls), crate::server::Times::default());
        let c = t::client(&ca, None);
        let (code, list) = t::https(addr, &c, "GET", "/v1/models", "").unwrap();
        assert!(code == 200 && list.contains("a/x"), "{list}");
        let (code, reply) = t::https(addr, &c, "POST", "/v1/chat/completions", r#"{"model":"a/x","messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert!(code == 200 && reply.contains("data: [DONE]"), "{reply}");
        assert_eq!(t::https(addr, &c, "GET", "/health", "").unwrap().0, 200);
        assert_eq!(http(addr, "GET", "/health", &[], "").0, 200, "plain from this computer's own address");
        sv.pool.shutdown();
        let tls = Arc::new(Tls::new(t::files(&dir, &leaf, Some(&clients), ClientAuth::Required)).unwrap());
        let (addr, sv) = live_tls(&f, None, None, true, Models::default(), Some(tls), crate::server::Times::default());
        assert!(t::https(addr, &c, "GET", "/health", "").is_err(), "no client certificate");
        assert_eq!(t::https(addr, &t::client(&ca, Some(&mine)), "GET", "/health", "").unwrap().0, 200);
        let (code, said) = http(addr, "GET", "/health", &[], "");
        assert!(code == 400 && said.contains("serves HTTPS"), "{code} {said}");
        sv.pool.shutdown();
    }

    /// Every answer of the service carries a request id (`X-Request-Id`): the client's where it is one to echo, else the service's own; a request passed to a
    /// model's server is given the same id (which that server echoes and logs) and the caller's trace context as it came, so that the model's spans are the
    /// caller's span's children.
    #[test]
    fn the_service_says_a_request_id_and_passes_it_and_the_trace_context_on() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        let head_id = |headers: &[(&str, &str)], path: &str| {
            let mut s = TcpStream::connect(addr).unwrap();
            let mut req = format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n");
            for (k, v) in headers {
                req.push_str(&format!("{k}: {v}\r\n"));
            }
            s.write_all(format!("{req}\r\n").as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out.split("\r\nX-Request-Id: ").nth(1).and_then(|t| t.split("\r\n").next()).unwrap_or("").to_string()
        };
        assert_eq!(head_id(&[("X-Request-Id", "job-9")], "/health"), "job-9");
        // (the service's own id is 128 random bits, never a count another caller could guess the next of, #1130)
        let (one, two) = (head_id(&[], "/health"), head_id(&[], "/health"));
        for id in [&one, &two] {
            assert!(id.len() == 36 && id.starts_with("svc-") && id[4..].bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
        }
        assert_ne!(one, two);
        assert!(head_id(&[("X-Request-Id", "a b")], "/v1/models").starts_with("svc-"), "an id that is not one to echo");
        assert!(head_id(&[], "/no-such-route").starts_with("svc-"), "an error carries one too");
        let tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
        let (c, b) = http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Content-Type", "application/json"), ("X-Request-Id", "job-10"), ("traceparent", tp), ("tracestate", "congo=t61rcWkgMzE")],
            r#"{"model":"a/x","stream":true}"#,
        );
        assert_eq!(c, 200, "{b}");
        assert!(
            b.contains("\"passed\":{\"rid\":\"job-10\",\"traceparent\":\"00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01\",\"tracestate\":\"congo=t61rcWkgMzE\"}"),
            "{b}"
        );
        // (with no id of the client's, the model's server is given the service's own)
        let (_, b) = http(addr, "POST", "/v1/chat/completions", &[("Content-Type", "application/json")], r#"{"model":"a/x","stream":true}"#);
        assert!(b.contains("\"rid\":\"svc-"), "{b}");
        sv.pool.shutdown();
    }

    /// The caller's line (#1130): read only from this computer's own address, with this account's secret's MAC for this port, this request's id and a time
    /// within a minute, and with the key it names being the request's; anything else is no caller (a forged, replayed, moved, stale, doubled or oversized
    /// line, or one from another address, changes nothing).
    #[test]
    fn a_callers_line_is_read_from_this_computer_with_the_secret_alone() {
        let (lo, far, now) = (Some("127.0.0.1".parse().unwrap()), "203.0.113.7".parse::<std::net::IpAddr>().unwrap(), now_secs());
        let good = caller_value(SECRET, 8001, far, None, "r1", now);
        assert_eq!(caller_check(lo, 8001, Some(&good), Some("r1"), None), Some(far));
        assert_eq!(caller_check(Some("::1".parse().unwrap()), 8001, Some(&good), Some("r1"), None), Some(far), "IPv6's loopback");
        assert_eq!(caller_check(Some("::ffff:127.0.0.1".parse().unwrap()), 8001, Some(&good), Some("r1"), None), Some(far), "mapped loopback");
        // (from another address, with the very same line)
        for other in ["192.168.1.20", "203.0.113.7", "::ffff:10.0.0.1", "2001:db8::1"] {
            assert_eq!(caller_check(Some(other.parse().unwrap()), 8001, Some(&good), Some("r1"), None), None, "{other}");
        }
        assert_eq!(caller_check(None, 8001, Some(&good), Some("r1"), None), None);
        // (another port, another request's id, no id, another secret, a stale or future time, a changed address, extra words, doubled, oversized)
        assert_eq!(caller_check(lo, 8002, Some(&good), Some("r1"), None), None);
        assert_eq!(caller_check(lo, 8001, Some(&good), Some("r2"), None), None);
        assert_eq!(caller_check(lo, 8001, Some(&good), None, None), None);
        assert_eq!(caller_check(lo, 8001, Some(&caller_value("not-the-secret-not-the-secret-xx", 8001, far, None, "r1", now)), Some("r1"), None), None);
        for t in [now - 120, now + 120] {
            assert_eq!(caller_check(lo, 8001, Some(&caller_value(SECRET, 8001, far, None, "r1", t)), Some("r1"), None), None, "{t}");
        }
        assert_eq!(caller_check(lo, 8001, Some(&good.replacen("203.0.113.7", "203.0.113.8", 1)), Some("r1"), None), None);
        assert_eq!(caller_check(lo, 8001, Some(&format!("{good} x")), Some("r1"), None), None);
        assert_eq!(caller_check(lo, 8001, Some(""), Some("r1"), None), None, "a line sent twice is read as empty");
        assert_eq!(caller_check(lo, 8001, Some(&format!("{good}{}", " ".repeat(300))), Some("r1"), None), None);
        assert_eq!(caller_check(lo, 8001, None, Some("r1"), None), None);
        // (the key it names is the request's own, or the line is not read)
        let k = crate::ops::key_id("sesame");
        let keyed = caller_value(SECRET, 8001, far, Some(k), "r1", now);
        assert_eq!(caller_check(lo, 8001, Some(&keyed), Some("r1"), Some("Bearer sesame")), Some(far));
        assert_eq!(caller_check(lo, 8001, Some(&keyed), Some("r1"), Some("Bearer other")), None);
        assert_eq!(caller_check(lo, 8001, Some(&keyed), Some("r1"), None), None);
        // (an IPv6 caller is said by its prefix, as the shares count it)
        let v6 = caller_value(SECRET, 8001, "2001:db8:1:2:3:4:5:6".parse().unwrap(), None, "r1", now);
        assert!(v6.starts_with("2001:db8:1:2:: - "), "{v6}");
        assert_eq!(caller_check(lo, 8001, Some(&v6), Some("r1"), None), Some("2001:db8:1:2::".parse().unwrap()));
        // (no secret, no key, no line in the words a log or an error could show: the MAC alone)
        assert!(!good.contains(SECRET));
    }

    /// A scope's line is good for the request that it was signed for, for a minute, with this account's secret alone, and for the scope it says.
    #[test]
    fn a_scopes_line_is_good_for_its_request_alone() {
        let (path, now, scope) = ("/v1/chat/completions", now_secs(), code_scope(SECRET));
        let good = scope_value(SECRET, 8001, "POST", path, 700, &scope, now);
        let said = |port, method: &str, path: &str, len, line: &str| scope_check(port, method, path, len, Some(line));
        assert_eq!(said(8001, "POST", path, Some(700), &good), Some(scope));
        assert_eq!(said(8001, "POST", path, Some(700), &scope_value(SECRET, 8001, "POST", path, 700, &[7; 32], now - 50)), Some([7; 32]));
        for bad in [
            said(8002, "POST", path, Some(700), &good),
            said(8001, "PUT", path, Some(700), &good),
            said(8001, "POST", "/v1/completions", Some(700), &good),
            said(8001, "POST", path, Some(701), &good),
            said(8001, "POST", path, None, &good),
            scope_check(8001, "POST", path, Some(700), None),
        ] {
            assert_eq!(bad, None);
        }
        let other = |t: u64, secret: &str| scope_value(secret, 8001, "POST", path, 700, &scope, t);
        let caller = caller_value(SECRET, 8001, "127.0.0.1".parse().unwrap(), None, "r1", now);
        let swapped = good.replacen(&hex(&scope), &hex(&[7; 32]), 1);
        let wide = format!("{}{}", "\u{e9}".repeat(32), &good[64..]);
        for bad in [
            "",
            ".",
            "..",
            &good[1..],
            &good[..good.len() - 1],
            &swapped,
            &wide,
            &format!("{good}.x"),
            &other(now - 120, SECRET),
            &other(now + 120, SECRET),
            &other(now, "another"),
            &caller,
        ] {
            assert_eq!(said(8001, "POST", path, Some(700), bad), None, "{bad}");
        }
        assert!(!good.contains(SECRET) && code_scope(SECRET) != code_scope("another"));
    }

    /// A request in Glyd Code's scope is in it at the model's server too: the service, which took its line, signs again for that port. A line that it did not take is not passed on.
    #[test]
    fn a_scoped_request_is_one_at_the_models_server_too() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        for stream in [true, false] {
            let body = format!(r#"{{"model":"a/x","stream":{stream}}}"#);
            let scopes = |lines: &[(&str, &str)]| {
                let (c, b) = http(addr, "POST", "/v1/chat/completions", &[&[("Content-Type", "application/json")], lines].concat(), &body);
                assert_eq!(c, 200, "{b}");
                let line = b.lines().find(|l| l.contains("\"scopes\"")).unwrap_or_default();
                serde_json::from_str::<serde_json::Value>(line.trim_start_matches("data: ")).unwrap()["scopes"].clone()
            };
            let scope = code_scope(SECRET);
            let value = |port: u16| scope_value(SECRET, port, "POST", "/v1/chat/completions", body.len(), &scope, now_secs());
            let (good, other) = (value(addr.port()), value(addr.port() ^ 1));
            assert_eq!((scopes(&[]), scopes(&[("X-Glyd-Scope", &good)])), (serde_json::json!([]), serde_json::json!([hex(&scope)])), "{stream}");
            for bad in [&[("X-Glyd-Scope", other.as_str())][..], &[("x-glyd-scope", "1.00")], &[("X-Glyd-Scope", &good), ("X-Glyd-Scope", &good)]] {
                assert_eq!(scopes(bad), serde_json::json!([]), "{stream}");
            }
        }
        sv.pool.shutdown();
    }

    /// The service passes its own caller's line, and drops one its client sent (#1130).
    #[test]
    fn the_service_drops_a_callers_line_its_client_sends_and_passes_its_own() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        let (c, b) = http(
            addr,
            "POST",
            "/v1/chat/completions",
            &[("Content-Type", "application/json"), ("X-Glyd-Caller", "203.0.113.9 - 1 00"), ("x-glyd-caller", "203.0.113.10 - 1 00")],
            r#"{"model":"a/x","stream":true}"#,
        );
        assert_eq!(c, 200, "{b}");
        let line = b.lines().find(|l| l.contains("\"callers\"")).unwrap_or_default();
        let v: serde_json::Value = serde_json::from_str(line.trim_start_matches("data: ")).unwrap();
        let callers = v["callers"].as_array().unwrap();
        assert_eq!(callers.len(), 1, "{line}");
        assert!(callers[0].as_str().unwrap().starts_with("127.0.0.1 - "), "{line}");
        sv.pool.shutdown();
    }

    /// A CR, LF or NUL inside a header or the request line, or a folded header line, is refused 400 by the service (#1130): passed on, a bare LF would make
    /// a header line of its own at the model's server (another request id, Host or caller line); nothing of such a request reaches the model's server.
    #[test]
    fn the_service_refuses_a_bare_line_break_or_nul_in_a_head() {
        for (h, ok) in [
            (&b"GET / HTTP/1.1\r\nHost: x\r\nX-A: b"[..], true),
            (b"GET / HTTP/1.1\r\nX-Foo: a\nX-Request-Id: injected\r\nHost: x", false),
            (b"GET / HTTP/1.1\r\nX-Foo: a\rX-Request-Id: injected", false),
            (b"GET / HTTP/1.1\r\nX-Foo: a\0b", false),
            (b"GET /\n HTTP/1.1\r\nHost: x", false),
            (b"GET / HTTP/1.1\r\nX-Foo: a\r\n X-Request-Id: folded", false),
            (b"GET / HTTP/1.1\r\nX-Foo: a\r\n\tfolded", false),
        ] {
            assert_eq!(head_ok(h), ok, "{}", String::from_utf8_lossy(h));
        }
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        let starts = f.starts.load(Ordering::SeqCst);
        for inject in ["X-Foo: a\nX-Request-Id: injected-zzz", "X-Foo: a\nHost: evil.example", "X-Foo: a\nX-Glyd-Caller: junk", "X-Foo: a\0b"] {
            let body = r#"{"model":"a/x","stream":true}"#;
            let mut c = TcpStream::connect(addr).unwrap();
            c.write_all(
                format!("POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{inject}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                    .as_bytes(),
            )
            .unwrap();
            let (st, out) = answered(&mut c);
            assert!(st == 400 && !out.contains("X-Request-Id: injected"), "{inject:?}: {out}");
        }
        assert_eq!(f.starts.load(Ordering::SeqCst), starts, "no model was loaded for them");
        sv.pool.shutdown();
    }

    /// A body sent in chunks is read whole by the service, which passes it on with a length (`send_up`); one whose end another reader could take elsewhere is
    /// refused, its Transfer-Encoding beside a Content-Length among them.
    #[test]
    fn the_service_reads_a_body_in_chunks() {
        let read = |sent: String| {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let mut c = TcpStream::connect(l.local_addr().unwrap()).unwrap();
            c.write_all(sent.as_bytes()).unwrap();
            drop(c);
            let mut s = Stream::Plain(l.accept().unwrap().0);
            read_request(&mut s, &crate::server::Times::default()).map(|r| String::from_utf8(r.body).unwrap()).map_err(|e| e.0)
        };
        let body = r#"{"model":"a/x","prompt":"hello"}"#;
        for by in [1, 9, body.len()] {
            let cut: String = body.as_bytes().chunks(by).map(|c| format!("{:X}\r\n{}\r\n", c.len(), std::str::from_utf8(c).unwrap())).collect();
            assert_eq!(read(format!("POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n{cut}0\r\n\r\n")).as_deref(), Ok(body));
        }
        for (framing, sent) in [
            ("Transfer-Encoding: chunked\r\nContent-Length: 5", "0\r\n\r\n"),
            ("Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked", "0\r\n\r\n"),
            ("Transfer-Encoding: gzip, chunked", "0\r\n\r\n"),
            ("Transfer-Encoding: gzip", ""),
            ("Transfer-Encoding: chunked", "{}"),
            ("Transfer-Encoding: chunked", "5\r\nhel"),
        ] {
            assert_eq!(read(format!("POST /v1/completions HTTP/1.1\r\nHost: x\r\n{framing}\r\n\r\n{sent}")), Err(400), "{framing} {sent:?}");
        }
    }

    /// Model servers that are real front ends (`server::frontend`) on this computer, each held to `conns`; their engines' queues are kept and never read, so
    /// a completion waits, holding its connection.
    struct Fronts {
        conns: Arc<crate::server::conns::Conns>,
        queues: Mutex<Vec<std::sync::mpsc::Receiver<crate::server::Job>>>,
    }

    struct Front(u16);

    impl Handle for Front {
        fn port(&self) -> u16 {
            self.0
        }
        fn alive(&mut self) -> bool {
            true
        }
        fn stop(&mut self) {}
    }

    impl Launcher for Arc<Fronts> {
        fn start(&self, _spec: &Spec) -> Result<Box<dyn Handle>, String> {
            let (addr, rx) = crate::server::tests::listen_bounded(self.conns.clone(), None);
            self.queues.lock().unwrap().push(rx);
            Ok(Box::new(Front(addr.port())))
        }
    }

    /// Two callers through the service (#1130): one fills its share of the model's server's connections, and the other is still served; the model's server
    /// counts each by the address the service saw, not the service's own. A program on this computer that reaches the model's server without the service is
    /// one client, as before (`server::tests::a_callers_line_counts_only_from_this_computer_with_the_secret`). (Where this computer has no second loopback address to send from, as macOS has not by default, it is not run.)
    #[test]
    fn two_callers_through_the_service_each_have_their_own_share_at_the_model() {
        use crate::server::tls::tests::connect_from;
        let (a, b) = (std::net::Ipv4Addr::new(127, 0, 0, 2), std::net::Ipv4Addr::new(127, 0, 0, 3));
        let conns = crate::server::conns::Conns::new(crate::server::conns::Limits { open: 64, per_address: 2, body_per_address: 0 });
        let fronts = Arc::new(Fronts { conns: conns.clone(), queues: Mutex::default() });
        let have = || vec![models::Local { repo: "a/x".to_string(), bytes: 1, level: "penguin".into(), name: None, license: None, part: None }];
        let none = Store {
            cache: PathBuf::from("no-cache"),
            packed: PathBuf::from("no-packed"),
            hub: Box::new(|| Err("no Hub in this test".to_string())),
            fit: Box::new(made_up_fit),
        };
        let admin = Admin { store: none, allow_pull: false, remote: false, unsigned_local: false };
        let config = Config { keep_alive: None, max_loaded: 2, margin: 0, wait_for_room: Duration::ZERO, autoload: true, max_queue: None, busy_timeout: None };
        let (addr, _stop, sv) = serve_with(
            "127.0.0.1:0",
            Pool::new(Box::new(fronts.clone()), Box::new(NoProbe), config),
            Manifest::load(),
            Box::new(have),
            None,
            SECRET.to_string(),
            true,
            Models::default(),
            admin,
            None,
            crate::server::Times::default(),
            crate::server::conns::unshared(),
        )
        .unwrap();
        let ask = |from: std::net::Ipv4Addr, request: &str| -> Option<TcpStream> {
            let mut c = connect_from(from, addr)?;
            c.write_all(request.as_bytes()).unwrap();
            Some(c)
        };
        let chat = |from| {
            let body = r#"{"model":"a/x","messages":[{"role":"user","content":"hi"}]}"#;
            ask(
                from,
                &format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };
        let info = |from| ask(from, "GET /v1/glyd/info?model=a/x HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
        let read_before = crate::server::conns::CALLER_LINES[0].load(Ordering::SeqCst);
        let Some(first) = chat(a) else { return sv.pool.shutdown() };
        let second = chat(a).unwrap();
        until(|| conns.of(a.into()) == 2, "the first caller's two completions held at the model's server, as that caller's");
        assert_eq!(conns.of("127.0.0.1".parse().unwrap()), 0, "none counted as the service's own address");
        let (st, out) = answered(&mut info(a).unwrap());
        assert!(st == 503 && out.contains("from this address"), "the first caller is held to its share: {out}");
        // (the test's model server has no description to give: its 404 is its answer, past the shares)
        let (st, out) = answered(&mut info(b).unwrap());
        assert!(st == 404 && !out.contains("from this address"), "the other caller is served: {out}");
        assert_eq!(fronts.queues.lock().unwrap().len(), 1, "one model's server");
        assert!(crate::server::conns::CALLER_LINES[0].load(Ordering::SeqCst) >= read_before + 4, "the lines read are counted (glyd_caller_lines_total)");
        drop((first, second));
        sv.pool.shutdown();
    }

    /// The service's slow TLS peers (`tls::tests::slow_peers_are_let_go_at_their_time`): a handshake that stalls or drips is let go at the handshake's time, a
    /// request dripped inside one TLS record at the head's (each read of the socket is given what is left of the time, not the whole of it again), and a slow
    /// honest client is answered.
    #[test]
    fn the_service_lets_slow_tls_peers_go_at_their_time() {
        use crate::server::tls::{tests as t, ClientAuth, Tls};
        let ca = t::Authority::new("Test CA");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let dir = t::Dir::new("service-slow");
        let tls = Arc::new(Tls::new(t::files(&dir, &leaf, None, ClientAuth::Off)).unwrap());
        let (addr, sv) = live_tls(&Fakes::new(), None, None, true, Models::default(), Some(tls), t::short_times());
        t::slow_peers_are_let_go_at_their_time(addr, &ca);
        sv.pool.shutdown();
    }

    /// Every request that writes or removes something in the store of variants (a create, a copy, a delete) is refused without the account's secret, or with a
    /// secret's MAC of another request, and changes nothing on disk.
    #[test]
    fn a_create_copy_or_delete_without_the_secret_changes_nothing_in_the_store() {
        let m = Manifest::load();
        let dir = std::env::temp_dir().join(format!("glyd-service-unsigned-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::variant::save_in(&dir, &crate::variant::Variant { name: "kept".into(), from: "a/x".into(), ..Default::default() }, &m).unwrap();
        let on_disk = || {
            let mut files: Vec<(String, Vec<u8>)> =
                std::fs::read_dir(&dir).unwrap().flatten().map(|e| (e.file_name().to_string_lossy().into_owned(), std::fs::read(e.path()).unwrap())).collect();
            files.sort();
            files
        };
        let before = on_disk();
        let (addr, _sv) = live_with(&Fakes::new(), None, None, true, Models { variants: Some(dir.clone()), ..Models::default() });
        let wrong = control_auth(SECRET, addr.port(), "POST", "/v1/glyd/unload", "{}", now_secs());
        for (method, path, body) in [
            ("POST", "/api/create", r#"{"model":"new","from":"a/x","stream":false}"#),
            ("POST", "/api/copy", r#"{"source":"kept","destination":"copied"}"#),
            ("DELETE", "/api/delete", r#"{"model":"kept"}"#),
        ] {
            for headers in [vec![], vec![("X-Glyd-Auth", wrong.as_str())]] {
                let (c, b) = http(addr, method, path, &headers, body);
                assert!(c == 403 && b.contains("secret"), "{path} {headers:?}: {c} {b}");
            }
        }
        assert_eq!(on_disk(), before, "nothing was written or removed");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// #565: two variants of one base load the base once, and each request has its own variant's defaults written in; a variant that sets a context has a
    /// server of its own, started with it. The variants are listed by /v1/models and /api/tags, marked; /api/create (a field Glyd does not take, and a Go
    /// template, named) and /api/copy carry the account's secret; /api/show says the variant's Modelfile and its base; /api/delete takes a variant out alone.
    #[test]
    fn two_variants_of_one_base_load_it_once_and_each_request_has_its_own_defaults() {
        let m = Manifest::load();
        let dir = std::env::temp_dir().join(format!("glyd-service-variants-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let make = |name: &str, system: &str| crate::variant::Variant {
            name: name.into(),
            from: "a/x".into(),
            system: Some(system.into()),
            params: vec![("temperature".into(), serde_json::json!(0.25))],
            ..Default::default()
        };
        crate::variant::save_in(&dir, &make("fr", "Answer in French."), &m).unwrap();
        crate::variant::save_in(&dir, &make("terse", "Be terse."), &m).unwrap();
        let f = Fakes::new();
        let (addr, sv) = live_with(&f, None, None, true, Models { variants: Some(dir.clone()), ..Models::default() });
        let ask = |model: &str| {
            http(addr, "POST", "/v1/chat/completions", &[], &format!("{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"q\"}}]}}"))
        };
        let (c, fr) = ask("fr");
        let (_, terse) = ask("terse");
        assert!(c == 200 && fr.contains("Answer in French.") && fr.contains("0.25") && !fr.contains("Be terse."), "{fr}");
        assert!(terse.contains("Be terse.") && !terse.contains("Answer in French."), "{terse}");
        assert_eq!((f.starts.load(Ordering::SeqCst), sv.pool.loaded()), (1, vec!["a/x".to_string()]), "one load of the base for both");
        let list: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/v1/models", &[], "").1).unwrap();
        let fr_model = list["data"].as_array().unwrap().iter().find(|d| d["id"] == "fr").unwrap().clone();
        assert!(fr_model["parent"] == "a/x" && fr_model["variant"] == true, "{list}");
        let tags: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/api/tags", &[], "").1).unwrap();
        let fr_tag = tags["models"].as_array().unwrap().iter().find(|t| t["name"] == "fr:latest").unwrap().clone();
        assert!(fr_tag["variant"] == true && fr_tag["details"]["parent_model"] == "a/x", "{tags}");
        let signed = |path: &str, body: &str| {
            let auth = control_auth(SECRET, addr.port(), "POST", path, body, now_secs());
            http(addr, "POST", path, &[("X-Glyd-Auth", &auth)], body)
        };
        // a variant made over HTTP that sets a context: a server of its own, its base with that context
        let long = r#"{"model":"long","from":"a/x","system":"Long.","parameters":{"num_ctx":2048},"stream":false}"#;
        assert_eq!(http(addr, "POST", "/api/create", &[], long).0, 403, "no secret, no variant");
        assert_eq!(signed("/api/create", long), (200, "{\"status\":\"success\"}".to_string()));
        assert_eq!(ask("long").0, 200);
        assert_eq!(f.starts.load(Ordering::SeqCst), 2);
        assert!(f.log.lock().unwrap().contains(&"start a/x@long".to_string()));
        let spec = sv.models().spec("long", &m, &(sv.local)(), &crate::config::ident).unwrap();
        assert_eq!(Processes::words(&spec)[1..], ["a/x", "--port", "0", "--config", "none", "--context", "2048"]);
        for (body, says) in [
            (r#"{"model":"b","from":"a/x","files":{"m.gguf":"sha256:00"}}"#, "files:"),
            (r#"{"model":"b","from":"a/x","template":"{{ .Prompt }}"}"#, "Go template"),
            (r#"{"model":"b","from":"b/nothere"}"#, "is not downloaded"),
        ] {
            let (c, b) = signed("/api/create", body);
            assert!(c >= 400 && b.contains(says), "{body}: {c} {b}");
        }
        assert_eq!(signed("/api/copy", r#"{"source":"fr","destination":"fr2"}"#).0, 200);
        assert_eq!(crate::variant::load_in(&dir, "fr2", &m).unwrap().system.as_deref(), Some("Answer in French."));
        let (c, show) = http(addr, "POST", "/api/show", &[], r#"{"model":"fr"}"#);
        let show: serde_json::Value = serde_json::from_str(&show).unwrap();
        assert!(c == 200 && show["modelfile"].as_str().is_some_and(|t| t.contains("FROM a/x")) && show["details"]["parent_model"] == "a/x", "{show}");
        let del = r#"{"model":"fr2"}"#;
        let auth = control_auth(SECRET, addr.port(), "DELETE", "/api/delete", del, now_secs());
        assert_eq!(http(addr, "DELETE", "/api/delete", &[("X-Glyd-Auth", &auth)], del), (200, "{}".to_string()));
        assert!(crate::variant::load_in(&dir, "fr2", &m).is_none() && crate::variant::load_in(&dir, "fr", &m).is_some());
        sv.pool.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn http(addr: SocketAddr, method: &str, path: &str, headers: &[(&str, &str)], body: &str) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: {}\r\nConnection: close\r\n",
            headers.iter().find(|(k, _)| *k == "Host").map_or(addr.to_string(), |(_, v)| v.to_string())
        );
        for (k, v) in headers.iter().filter(|(k, _)| *k != "Host") {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str(&format!("Content-Length: {}\r\n\r\n{body}", body.len()));
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        let (head, body) = out.split_once("\r\n\r\n").unwrap_or((&out, ""));
        (head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0), body.to_string())
    }

    #[test]
    fn the_service_answers_for_itself_refuses_what_serve_refuses_and_guards_v1_with_the_key() {
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, Some("k"), true);
        assert_eq!(http(addr, "GET", "/health", &[], "").0, 200);
        assert_eq!(http(addr, "GET", "/", &[], "").0, 200);
        // the build's version: open, as /health is
        let (c, b) = http(addr, "GET", "/version", &[], "");
        assert!(c == 200 && b.contains(&format!("\"version\":\"{}\"", env!("CARGO_PKG_VERSION"))), "{b}");
        // v1 needs the key; the page and the health check do not
        assert_eq!(http(addr, "GET", "/v1/models", &[], "").0, 401);
        let auth = [("Authorization", "Bearer k")];
        let (c, b) = http(addr, "GET", "/v1/models", &auth, "");
        assert!(c == 200 && b.contains("\"id\":\"a/x\""), "{b}");
        let (c, b) = http(addr, "GET", "/v1/glyd/service", &auth, "");
        assert!(c == 200 && b.contains("\"service\":\"glyd\"") && b.contains("\"models\":[]"), "{b}");
        // a name that DNS points here, and another page's script
        assert_eq!(http(addr, "GET", "/health", &[("Host", "evil.example:11434")], "").0, 421);
        assert_eq!(http(addr, "GET", "/health", &[("Origin", "http://evil.example")], "").0, 403);
        // no model named, a path, a name that is not downloaded
        let (c, b) = http(addr, "POST", "/v1/chat/completions", &auth, "{\"messages\":[]}");
        assert!(c == 404 && b.contains("names no model"), "{b}");
        let (c, b) = http(addr, "POST", "/v1/chat/completions", &auth, "{\"model\":\"/etc/passwd\"}");
        assert!(c == 404 && b.contains("not by path"), "{b}");
        let (c, b) = http(addr, "POST", "/v1/chat/completions", &auth, "{\"model\":\"b/nothere\"}");
        assert!(c == 404 && b.contains("is not downloaded: glyd pull b/nothere"), "{b}");
        assert_eq!(f.starts.load(Ordering::SeqCst), 0, "nothing was loaded for a refusal");
        assert_eq!(http(addr, "GET", "/nothing", &[], "").0, 404);
        // the token endpoints under other servers' names: behind the key, and the model's own to answer (the body names it)
        for path in ["/tokenize", "/detokenize", "/apply-template"] {
            assert_eq!(http(addr, "POST", path, &[], "{\"model\":\"a/x\"}").0, 401, "{path}");
            let (c, b) = http(addr, "POST", path, &auth, "{\"model\":\"a/x\",\"tokens\":[1]}");
            assert!(c == 200 && b.contains("\"id\":\"a/x\"") && b.contains("tokens"), "{path}: {c} {b}");
        }
        assert_eq!(
            http(addr, "POST", "/v1/glyd/unload", &[("Authorization", "Bearer k"), ("X-Glyd-Auth", &auth_for(addr, "/v1/glyd/unload", "{}"))], "{}").0,
            400
        );
    }

    /// A port of 127.0.0.1 nothing answers on: held by a listener of the test's own that closes each connection at once, for as long as the process
    /// runs, so that no other program can take the number between the test's look and its use.
    fn silent_port() -> std::io::Result<u16> {
        let l = TcpListener::bind("127.0.0.1:0")?;
        let port = l.local_addr()?.port();
        std::thread::spawn(move || l.incoming().for_each(drop));
        Ok(port)
    }

    pub(crate) const SECRET: &str = "s3cret-s3cret-s3cret-s3cret-s3cret-s3cret";

    /// `kv_send` with the tests' secret and a key, for the KV routes' own tests (src/server/kvfile.rs).
    pub(crate) fn kv_send_for_test(port: u16, path: &str, body: &str) -> Result<(u16, String), String> {
        kv_send(port, SECRET, Some("sk-test"), path, body)
    }

    /// `verified_with` with the tests' secret.
    pub(crate) fn verified_for_test(port: u16) -> bool {
        verified_with(("127.0.0.1", port), SECRET)
    }

    /// A stand-in model server's request on `s`: a challenge for its `port` answered with a `glyd serve`'s proof of the tests' secret, the connection kept,
    /// and the request after it read (the service sends a model's server nothing but on a connection proved so, #1295).
    fn read_after_proof(s: &mut Stream, port: u16) -> Result<Request, (u16, String)> {
        let r = read_request(s, &crate::server::Times::default())?;
        let (path, q) = r.path.split_once('?').unwrap_or((r.path.as_str(), ""));
        match (path, challenge_of(q)) {
            ("/health", Some(c)) => {
                let body = serde_json::json!({"status": "ok", "proof": serve_proof_of(SECRET, "127.0.0.1".parse().unwrap(), port, c)}).to_string();
                respond_kept(s, 200, "application/json", &body, true);
                read_request(s, &crate::server::Times::default())
            }
            _ => Ok(r),
        }
    }

    /// A `glyd serve`'s proof of the tests' secret for 127.0.0.1 and `port` (a stand-in's answer in other modules' tests).
    pub(crate) fn serve_proof_for_test(port: u16, challenge: &str) -> String {
        serve_proof_of(SECRET, "127.0.0.1".parse().unwrap(), port, challenge)
    }

    /// Whether the program on `port` proves the tests' secret as a `glyd serve` (`serve`) or the service, and keeps the connection for the request after.
    pub(crate) fn proof_kept_for_test(port: u16, serve: bool) -> bool {
        matches!(challenge(("127.0.0.1", port), SECRET, if serve { Role::Serve } else { Role::Service }), Answer::Proved(Some(_)))
    }

    /// The service keeps the connection a challenge came on for the one request after it (#1295): the request is answered on it, as any, and the
    /// connection then ends; a challenge that asks to close, or a second one on the kept connection, is answered `Connection: close`.
    #[test]
    fn the_request_goes_on_the_connection_the_service_proved_its_secret_on() {
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, Some("sk-k"), true);
        let Answer::Proved(Some(mut c)) = challenge(("127.0.0.1", addr.port()), SECRET, Role::Service) else { panic!("no kept proof") };
        let (code, body) = send_on(&mut c, addr, "GET", "/v1/glyd/service", None, Some("sk-k"), None, Instant::now() + Duration::from_secs(10)).unwrap();
        assert!(code == 200 && body.contains("\"models\""), "{code} {body}");
        let (code, _) =
            send_proved(("127.0.0.1", addr.port()), SECRET, Role::Service, "GET", "/v1/glyd/service", None, Some("sk-k"), None, Duration::from_secs(10))
                .unwrap();
        assert_eq!(code, 200);
        // (a challenge with no keep-alive asked: closed after it; a second challenge on a kept connection: closed after it)
        let raw = |c: &mut TcpStream, keep: &str| {
            c.write_all(format!("GET /health?challenge=abc&port={} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: {keep}\r\n\r\n", addr.port()).as_bytes())
                .unwrap();
            read_answer(c, Instant::now() + Duration::from_secs(10), CHALLENGE_MOST).unwrap()
        };
        let mut c = TcpStream::connect(addr).unwrap();
        assert!(!raw(&mut c, "close").2);
        let mut c = TcpStream::connect(addr).unwrap();
        let (_, first, kept) = raw(&mut c, "keep-alive");
        assert!(kept && first.contains("\"proof\""), "{first}");
        let (_, _, again) = raw(&mut c, "keep-alive");
        assert!(!again, "one request more, then the connection ends");
        // (another program's answer is never kept for a request: nothing but the challenge went to it)
        assert!(matches!(
            send_proved(("127.0.0.1", silent_port().unwrap()), SECRET, Role::Service, "GET", "/", None, None, None, Duration::from_secs(1)),
            Err(NotSent::Silent(_))
        ));
    }

    /// A request that follows a proof, and the answer to it, do not wait for the other side's acknowledgement of what was written before: on a connection
    /// that has carried an answer the other side puts it off (40 ms on Linux, 200 on Windows). The least of five of each is held to 20 ms, so that a
    /// computer with much else to do does not decide it.
    #[test]
    fn a_request_after_a_proof_does_not_wait_for_an_acknowledgement() {
        const WAIT: Duration = Duration::from_millis(20);
        // (what the service passes on to a model's server: from the first byte of the request to the last of its body)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (tell, told) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for s in l.incoming().flatten().take(5) {
                let mut s = Stream::Plain(s);
                let challenged = read_request(&mut s, &crate::server::Times::default()).unwrap();
                let c = challenge_of(challenged.path.split_once('?').unwrap().1).unwrap();
                respond_kept(&mut s, 200, "application/json", &serde_json::json!({"proof": serve_proof_for_test(port, c)}).to_string(), true);
                s.read_exact(&mut [0]).unwrap();
                let first = Instant::now();
                let mut got = Vec::new();
                while !got.ends_with(b"the words") {
                    let mut b = [0; 4096];
                    let n = s.read(&mut b).unwrap();
                    assert!(n > 0, "{}", String::from_utf8_lossy(&got));
                    got.extend_from_slice(&b[..n]);
                }
                tell.send(first.elapsed()).unwrap();
            }
        });
        let headers = vec![("Content-Type".to_string(), "application/json".to_string())];
        let req = Request { method: "POST".into(), path: "/v1/chat/completions".into(), headers, body: b"the words".to_vec(), scope: None };
        let passed: Vec<Duration> = (0..5)
            .map(|_| {
                let up = send_up(&req, port, None).unwrap();
                let took = told.recv_timeout(Duration::from_secs(30)).unwrap();
                drop(up);
                took
            })
            .collect();
        // (what a command asks the service: from the request to the end of the answer)
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, Some("sk-k"), true);
        let asked: Vec<Duration> = (0..5)
            .map(|_| {
                let mut c = proved_service(addr.port(), SECRET).unwrap();
                let t = Instant::now();
                let (code, _) = send_on(&mut c, addr, "GET", "/v1/glyd/service", None, Some("sk-k"), None, t + Duration::from_secs(30)).unwrap();
                assert_eq!(code, 200);
                t.elapsed()
            })
            .collect();
        let late = |t: &[Duration]| t.iter().min().unwrap() >= &WAIT;
        assert!(!late(&passed) && !late(&asked), "a request's body after its head: {passed:?}; a command's whole answer: {asked:?}");
    }

    /// A command's answer from a program on this computer is bounded (#1295): one that sends a byte at a time is cut at the request's deadline, for the
    /// whole answer and not each read, and one that sends without end is cut at `ANSWER_MOST` bytes, not read into memory.
    #[test]
    fn a_commands_answer_is_bounded_in_time_and_size() {
        let drip = TcpListener::bind("127.0.0.1:0").unwrap();
        let dp = drip.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut c, _)) = drip.accept() {
                let mut b = [0u8; 1024];
                let _ = c.read(&mut b);
                for x in b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\n\r\n".iter().cycle().take(400) {
                    if c.write_all(&[*x]).is_err() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        });
        let t = Instant::now();
        let e = send_as(("127.0.0.1", dp), "GET", "/v1/glyd/service", None, None, None, Duration::from_secs(1)).unwrap_err();
        assert!(e.contains("no whole answer in time") && t.elapsed() < Duration::from_secs(4), "{e} after {:?}", t.elapsed());
        let flood = TcpListener::bind("127.0.0.1:0").unwrap();
        let fp = flood.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut c, _)) = flood.accept() {
                let mut b = [0u8; 1024];
                let _ = c.read(&mut b);
                let _ = c.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
                let chunk = vec![b'x'; 1 << 20];
                while c.write_all(&chunk).is_ok() {}
            }
        });
        let e = send_as(("127.0.0.1", fp), "GET", "/v1/glyd/service", None, None, None, Duration::from_secs(60)).unwrap_err();
        assert!(e.contains(&format!("more than {ANSWER_MOST} bytes")), "{e}");
    }

    /// An answer's `Content-Length` is held to the answer's bound before anything is added to it or cut by it (#1295): 2^64 - 1, 2^63, one past the bound
    /// and a negative one are each refused in words, never a panic or a wrap; a length within it reads that many bytes.
    #[test]
    fn an_answers_length_past_its_bound_is_refused() {
        let answer = |len: &str| {
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {len}\r\n\r\nhello");
            std::thread::spawn(move || {
                if let Ok((mut c, _)) = l.accept() {
                    let _ = c.write_all(head.as_bytes());
                    std::thread::sleep(Duration::from_millis(300));
                }
            });
            let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
            read_answer(&mut c, Instant::now() + Duration::from_secs(5), 1024)
        };
        for len in [u64::MAX.to_string(), (1u64 << 63).to_string(), "1025".to_string(), "-5".to_string(), "12abc".to_string()] {
            let e = answer(&len).unwrap_err();
            assert!(e.contains("past the 1024 read") || e.contains("not a length"), "{len}: {e}");
        }
        assert_eq!(answer("5").unwrap().1, "hello");
        assert_eq!(answer("3").unwrap().1, "hel", "nothing past the length is read");
    }

    /// A program that relays the service's proof from another port of 127.0.0.1, or from another loopback address on the service's own port, gets no
    /// key and no MAC (#1295): the service's proof covers the address its connection reached and the port, as a model's server's does, and the service's
    /// role is asked only at 127.0.0.1. A service older than this glyd (its proof over the port alone) is refused in words.
    #[test]
    fn a_relay_of_the_services_proof_gets_nothing() {
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, Some("sk-k"), true);
        // (a relay on `l` to the service at `addr`)
        let relay_to = |l: TcpListener, addr: SocketAddr| {
            let seen = Arc::new(Mutex::new(Vec::<u8>::new()));
            let got = seen.clone();
            std::thread::spawn(move || {
                for c in l.incoming().flatten() {
                    let Ok(up) = TcpStream::connect(addr) else { continue };
                    let (mut back, mut up2) = (crate::os::another(&c).unwrap(), crate::os::another(&up).unwrap());
                    std::thread::spawn(move || {
                        let mut b = [0u8; 4096];
                        while let Ok(n @ 1..) = up2.read(&mut b) {
                            if back.write_all(&b[..n]).is_err() {
                                break;
                            }
                        }
                    });
                    let (mut c, mut up) = (c, up);
                    let mut b = [0u8; 4096];
                    while let Ok(n @ 1..) = c.read(&mut b) {
                        // (the port named is put right for the service, as a relay that knows it would)
                        let t = String::from_utf8_lossy(&b[..n]).replace(&format!("port={}", l_port(&c)), &format!("port={}", addr.port()));
                        got.lock().unwrap().extend_from_slice(t.as_bytes());
                        if up.write_all(t.as_bytes()).is_err() {
                            break;
                        }
                    }
                }
            });
            seen
        };
        let relay = |l: TcpListener| relay_to(l, addr);
        fn l_port(c: &TcpStream) -> u16 {
            c.local_addr().map_or(0, |a| a.port())
        }
        let check = |host: &str, port: u16, seen: &Arc<Mutex<Vec<u8>>>| {
            let r = send_proved(
                (host, port),
                SECRET,
                Role::Service,
                "POST",
                "/v1/glyd/shutdown",
                Some("{}"),
                Some("sk-k"),
                Some("mac-of-it"),
                Duration::from_secs(3),
            );
            assert!(matches!(r, Err(NotSent::Unproved)), "{host}:{port}: {r:?}");
            let a: SocketAddr = format!("{host}:{port}").parse().unwrap();
            assert!(get_proved(a, "/v1/models", "sk-k", Duration::from_secs(3)).is_err());
            let got = String::from_utf8_lossy(&seen.lock().unwrap()).to_string();
            assert!(got.contains("GET /health?challenge=") && !got.contains("sk-k") && !got.contains("mac-of-it"), "{host}:{port}: {got}");
        };
        // (another port of 127.0.0.1)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let p = l.local_addr().unwrap().port();
        check("127.0.0.1", p, &relay(l));
        // (another loopback address on the service's own port, where the system lets both be held)
        // (a service of its own for it, started again where 127.0.0.2 at its port is another's: `beside`, its first clash forced)
        #[cfg(target_os = "linux")]
        {
            let held = std::sync::Mutex::new(Vec::new());
            let (at, _sv2, l, starts) =
                crate::server::tests::beside("127.0.0.2", || live_service(&f, None, Some("sk-k"), true), crate::server::tests::clash_once("127.0.0.2", &held));
            assert!(starts >= 2, "the forced clash was met");
            check("127.0.0.2", at.port(), &relay_to(l, at));
        }
        // (the real service, dialled where it listens: proved)
        assert!(
            send_proved(("127.0.0.1", addr.port()), SECRET, Role::Service, "GET", "/v1/glyd/service", None, Some("sk-k"), None, Duration::from_secs(5)).is_ok()
        );
        // (an older service: its proof over the port alone is told apart and refused in words)
        let old = TcpListener::bind("127.0.0.1:0").unwrap();
        let op = old.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for c in old.incoming().flatten() {
                let mut c = Stream::Plain(c);
                if let Ok(r) = read_request(&mut c, &crate::server::Times::default()) {
                    let q = r.path.split_once('?').map_or("", |x| x.1).to_string();
                    let body = format!(r#"{{"status":"ok","service":"glyd","proof":"{}"}}"#, old_service_proof(SECRET, op, challenge_of(&q).unwrap_or("")));
                    respond(&mut c, 200, "application/json", &body);
                }
            }
        });
        let e = send_proved(("127.0.0.1", op), SECRET, Role::Service, "GET", "/v1/glyd/service", None, Some("sk-k"), None, Duration::from_secs(3)).unwrap_err();
        assert!(matches!(e, NotSent::Older) && e.words("the service", op).contains("older than this glyd"), "{e:?}");
        // (what glyd ps, glyd stop and glyd service pin say of it, and of one that proves the secret and closes the connection: running, older, to be
        // restarted; never "not running")
        for e in [e, NotSent::Closed] {
            for cmd in ["glyd ps", "glyd stop", "glyd service pin"] {
                let said = unsent_words(cmd, op, &e);
                assert!(
                    said.starts_with(&format!("{cmd}: the service on port {op} is running, but it is a glyd service older than this glyd"))
                        && said.contains("restart it with this glyd")
                        && !said.contains("not running"),
                    "{said}"
                );
            }
        }
        let gone = unsent_words("glyd stop", op, &NotSent::Silent("refused".into()));
        assert!(gone.starts_with(&format!("glyd stop: the service is not running on port {op}")), "{gone}");
    }

    /// `glyd ps`'s status asks the model servers side by side (#1329): one that hangs is listed as not answering once the bound has passed, the others are
    /// answered, and the whole takes the bound, not a bound a server.
    #[test]
    fn the_model_servers_are_asked_side_by_side_and_one_that_hangs_is_listed_as_such() {
        fn ask(port: u16) -> Result<u16, ()> {
            match port {
                1 | 2 => std::thread::sleep(Duration::from_secs(6)),
                3 => return Err(()),
                _ => {}
            }
            Ok(port * 10)
        }
        let ports: Vec<(String, u16)> = (1..=6).map(|p| (format!("m{p}"), p)).collect();
        let t = Instant::now();
        let got = ask_side_by_side(ports, Duration::from_secs(2), ask);
        let took = t.elapsed();
        assert!(took >= Duration::from_secs(2) && took < Duration::from_secs(5), "{took:?}");
        assert_eq!(got.len(), 6);
        for p in 1..=3 {
            assert!(got[&format!("m{p}")].is_err(), "m{p}");
        }
        for p in 4..=6 {
            assert_eq!(got[&format!("m{p}")], Ok(p * 10));
        }
        // (none asked: at once)
        let t = Instant::now();
        assert!(ask_side_by_side(Vec::new(), Duration::from_secs(2), ask).is_empty());
        assert!(t.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn the_service_proves_it_has_the_secret_and_another_listener_cannot() {
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, None, true);
        assert!(verified_with(("127.0.0.1", addr.port()), SECRET));
        assert!(!verified_with(("127.0.0.1", addr.port()), "another-accounts-secret-another-accounts"));
        // a program that took the port: it answers /health the same, and has no proof
        let squat = TcpListener::bind("127.0.0.1:0").unwrap();
        let sp = squat.local_addr().unwrap().port();
        std::thread::spawn(move || {
            for c in squat.incoming().flatten() {
                let mut c = Stream::Plain(c);
                let _ = read_request(&mut c, &crate::server::Times::default());
                respond(&mut c, 200, "application/json", "{\"status\":\"ok\",\"service\":\"glyd\",\"proof\":\"0000\"}");
            }
        });
        assert!(!verified_with(("127.0.0.1", sp), SECRET));
        assert!(!verified_with(("127.0.0.1", silent_port().unwrap()), SECRET), "nothing listens");
        // the secret is only ever a hash on the wire
        let lo: std::net::IpAddr = "127.0.0.1".parse().unwrap();
        let (_, body) = http(addr, "GET", &format!("/health?challenge=abc&port={}", addr.port()), &[], "");
        assert!(!body.contains(SECRET) && body.contains(&proof_of(Role::Service, SECRET, lo, addr.port(), "abc")), "{body}");
        // (no proof without the port named, or for another port)
        for q in ["challenge=abc".to_string(), format!("challenge=abc&port={}", addr.port() ^ 1)] {
            let (_, body) = http(addr, "GET", &format!("/health?{q}"), &[], "");
            assert!(body.contains("\"proof\":null"), "{q}: {body}");
        }
        // an answer is for the port and the address that gave it
        assert_ne!(proof_of(Role::Service, SECRET, lo, 1, "abc"), proof_of(Role::Service, SECRET, lo, 2, "abc"));
        assert_ne!(proof_of(Role::Service, SECRET, lo, 1, "abc"), proof_of(Role::Service, SECRET, "::1".parse().unwrap(), 1, "abc"));
        assert_ne!(random_hex(16), random_hex(16));
    }

    /// Programs that start at once find one secret for the account, whole and theirs alone to read; one that holds none is made anew, and a kept one stays.
    #[test]
    fn programs_that_start_at_once_make_one_secret() {
        let dir = std::env::temp_dir().join(format!("glyd-secret-{}", random_hex(8)));
        let path = dir.join("state").join("service.secret");
        for held in [None, Some("too short")] {
            if let Some(held) = held {
                std::fs::write(&path, held).unwrap();
                assert_eq!(read_secret_at(&path), None);
                assert_eq!(secret_at(&path).unwrap().len(), 64);
                continue;
            }
            let start = std::sync::Barrier::new(16);
            let made: HashSet<String> = std::thread::scope(|threads| {
                let each: Vec<_> = (0..16)
                    .map(|_| {
                        threads.spawn(|| {
                            start.wait();
                            secret_at(&path).unwrap()
                        })
                    })
                    .collect();
                each.into_iter().map(|t| t.join().unwrap()).collect()
            });
            assert_eq!(made.len(), 1, "{made:?}");
            assert_eq!(read_secret_at(&path).as_ref(), made.iter().next());
            assert_eq!(secret_at(&path).unwrap(), *made.iter().next().unwrap());
        }
        #[cfg(unix)]
        assert_eq!(std::os::unix::fs::PermissionsExt::mode(&std::fs::metadata(&path).unwrap().permissions()) & 0o777, 0o600);
        let left: Vec<_> = std::fs::read_dir(path.parent().unwrap()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert_eq!(left, ["service.secret"], "what was written on the way is gone");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The control header of a request to the test service, as `glyd stop` makes it.
    fn auth_for(addr: SocketAddr, path: &str, body: &str) -> String {
        control_auth(SECRET, addr.port(), "POST", path, body, now_secs())
    }

    /// A window of `glyd code` that joined the service another one started holds it open for as long as it is there, and the last to go ends it (`code::Windows`).
    #[test]
    fn the_windows_of_glyd_code_hold_their_service_open_and_the_last_ends_it() {
        let (addr, sv) = live_service(&Fakes::new(), None, None, true);
        let port = addr.port();
        let join = || held_for_a_window(port, SECRET, None);
        // (the background service is held for its models alone: it has no windows that it ends with)
        assert_eq!((http(addr, "POST", WINDOW, &[], "{}").0, http(addr, "GET", WINDOW, &[], "").0), (403, 404));
        drop(join().unwrap());
        let ends = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let windows = crate::code::Windows::new(ends.clone());
        let _ = sv.windows.set(windows.clone());
        assert_eq!(http(addr, "POST", WINDOW, &[], "{}").0, 403, "nobody joins without the account's secret");
        let (first, second) = (join().unwrap(), join().unwrap());
        let open = || serde_json::from_str::<serde_json::Value>(&http(addr, "GET", WINDOW, &[], "").1).unwrap();
        assert_eq!(open(), serde_json::json!({"starter": true, "joined": 2}));
        let ended = || ends.load(Ordering::SeqCst);
        let soon = |what: &str, is: &dyn Fn() -> bool| {
            let t0 = Instant::now();
            while !is() {
                assert!(t0.elapsed() < Duration::from_secs(20), "{what}");
                std::thread::sleep(Duration::from_millis(5));
            }
        };
        windows.starter_left();
        drop(first);
        soon("a window that has gone is not counted", &|| open() == serde_json::json!({"starter": false, "joined": 1}));
        assert!(!ended(), "one is there still");
        drop(second);
        soon("the last window ends the service", &ended);
        assert!(matches!(join(), Err(NotSent::Failed(why)) if why.contains("ends")), "one that comes too late starts its own");
        sv.pool.shutdown();
    }

    /// The routes outside /v1 of other servers' clients: /ping open; /load the service's requests in flight; /abort_request behind the key and passed to every
    /// loaded model, and with no id (every request) a request that manages the service, which each model is sent with the secret's MAC for its own port.
    #[test]
    fn the_service_answers_ping_load_and_passes_an_abort_to_every_model() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, Some("k"), true);
        let key = ("Authorization", "Bearer k");
        assert_eq!(http(addr, "GET", "/ping", &[], "").0, 200);
        // (KServe's health and metadata: open, as /health is)
        assert_eq!((http(addr, "GET", "/v2/health/live", &[], "").0, http(addr, "GET", "/v2/health/ready", &[], "").0), (200, 200));
        assert!(http(addr, "GET", "/v2", &[], "").1.starts_with("{\"name\":\"glyd\""));
        // (another server's route that Glyd has not: 501, and no model loaded for it)
        let (c, b) = http(addr, "POST", "/generative_scoring", &[key], "{\"model\":\"a/x\",\"input\":\"hi\"}");
        assert!(c == 501 && b.contains("no generative scoring route of this name") && f.starts.load(Ordering::SeqCst) == 0, "{c} {b}");
        assert_eq!(http(addr, "GET", "/load", &[], "").0, 401);
        assert_eq!(http(addr, "GET", "/load", &[key], ""), (200, "{\"server_load\":0}".to_string()));
        // (the model list says which are loaded: none yet)
        let status = || -> Vec<(String, String)> {
            let v: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/v1/models", &[key], "").1).unwrap();
            v["data"].as_array().unwrap().iter().map(|d| (d["id"].as_str().unwrap().to_string(), d["status"].as_str().unwrap().to_string())).collect()
        };
        assert!(status().iter().all(|(_, s)| s == "unloaded"), "{:?}", status());
        for m in ["a/x", "a/y"] {
            assert_eq!(http(addr, "POST", "/v1/chat/completions", &[key], &format!("{{\"model\":\"{m}\"}}")).0, 200);
        }
        let now = status();
        assert!(now.contains(&("a/x".into(), "loaded".into())) && now.contains(&("a/z".into(), "unloaded".into())), "{now:?}");
        assert_eq!(http(addr, "POST", "/abort_request", &[], r#"{"rid":"x"}"#).0, 401);
        assert_eq!(http(addr, "POST", "/abort_request", &[key], r#"{"rid":"x"}"#), (200, "{\"aborted\":0}".to_string()));
        let all = r#"{"abort_all":true}"#;
        let (c, b) = http(addr, "POST", "/abort_request", &[key], all);
        assert!(c == 403 && b.contains("secret"), "{c} {b}");
        let signed = auth_for(addr, "/abort_request", all);
        assert_eq!(http(addr, "POST", "/abort_request", &[key, ("X-Glyd-Auth", &signed)], all), (200, "{\"aborted\":2}".to_string()));
        sv.pool.shutdown();
    }

    /// #563: a request that manages the models comes from this computer's own address unless the operator allowed others; it names a Hub model by its name or
    /// its Hub id, never a path.
    #[test]
    fn a_management_request_is_from_here_and_names_a_hub_model() {
        let ip = |s: &str| Some(s.parse::<std::net::IpAddr>().unwrap());
        for here in ["127.0.0.1", "::1", "::ffff:127.0.0.1"] {
            assert_eq!(manage_refusal(ip(here), false), None, "{here}");
        }
        let e = manage_refusal(ip("192.168.1.5"), false).unwrap();
        assert!(e.contains("not from 192.168.1.5") && e.contains("--allow-remote-manage"), "{e}");
        assert!(manage_refusal(None, false).is_some());
        assert_eq!((manage_refusal(ip("192.168.1.5"), true), manage_refusal(None, true)), (None, None));
        let m = Manifest::load();
        assert_eq!(hub_model("qwen3:8b", &m), Ok(("Qwen/Qwen3-8B".to_string(), None)));
        assert_eq!(hub_model("org/model:linnet", &m), Ok(("org/model".to_string(), Some("linnet".to_string()))));
        for bad in ["", "/etc/passwd", "./m", "../x/y", "~/m", "C:\\m", "a/b/c", ".x/y", "x/..", "x/.y", "-a/b", "model.gguf"] {
            assert_eq!(hub_model(bad, &m).map_err(|e| e.0), Err(400), "{bad}");
        }
        assert!(hub_model("org/model:fast", &m).is_err() && hub_model("qwem9", &m).is_err());
        // (the flags the operator turns these on with are the service's own, and its unit's)
        let a = Args::from(["service", "--allow-pull", "--allow-remote-manage", "--port", "9"].map(String::from));
        let unit = service_flags(&a);
        assert!(unit.contains(&"--allow-pull".to_string()) && unit.contains(&"--allow-remote-manage".to_string()), "{unit:?}");
    }

    /// The data lines of a server-sent stream, as they come, read on a thread of their own.
    fn watch_events(addr: SocketAddr) -> std::sync::mpsc::Receiver<serde_json::Value> {
        let mut s = TcpStream::connect(addr).unwrap();
        s.write_all(format!("GET /v1/glyd/events HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes()).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for l in std::io::BufReader::new(s).lines().map_while(Result::ok) {
                if let Some(v) = l.strip_prefix("data: ").and_then(|d| serde_json::from_str(d).ok()) {
                    if tx.send(v).is_err() {
                        return;
                    }
                }
            }
        });
        rx
    }

    /// The events of `rx` up to the first `last` (within 20 s): their names, and the models they are of.
    fn events_until(rx: &std::sync::mpsc::Receiver<serde_json::Value>, last: &str) -> Vec<(String, String)> {
        let mut out = Vec::new();
        while let Ok(v) = rx.recv_timeout(Duration::from_secs(20)) {
            let e = (v["event"].as_str().unwrap_or("").to_string(), v["model"].as_str().unwrap_or("").to_string());
            let done = e.0 == last;
            out.push(e);
            if done {
                return out;
            }
        }
        panic!("no {last} event: {out:?}");
    }

    /// #563: a model pulled through the service from a made-up Hub into a store of the test's own, with its size and the disk's room said first and each file's
    /// progress as Ollama's clients read it; loaded and unloaded by request; deleted, which a model in use refuses; and every change said on the events. Each needs
    /// the account's secret; a pull is off unless the operator turned it on, and the refusal says how.
    #[test]
    fn a_model_is_pulled_loaded_and_deleted_through_the_service_and_each_change_is_an_event() {
        let tiny = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 1,
"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 4096,
"tie_word_embeddings": true, "hidden_act": "silu"}"#;
        // (the made-up Hub's repo org/model: bf16 weights of 1,000 parameters, in two ranges of its 1 KiB)
        let weights: Vec<u8> = (0..2000u32).map(|i| (i * 7 % 251) as u8).collect();
        let files = vec![("config.json".to_string(), tiny.as_bytes().to_vec()), ("model.safetensors".to_string(), weights.clone())];
        let (mock, hub, cache) = crate::hub::tests::mock_with(files);
        let _ = std::fs::remove_dir_all(&cache);
        let packed = cache.with_extension("packed");
        let (endpoint, at) = (hub.endpoint().to_string(), cache.clone());
        let store = Store {
            cache: cache.clone(),
            packed: packed.clone(),
            hub: Box::new(move || Ok(crate::hub::Hub::new(&endpoint, None, at.clone(), 1024, 2))),
            fit: Box::new(made_up_fit),
        };
        let f = Fakes::new();
        let scan_at = cache.clone();
        let (addr, _stop, sv) = serve(
            "127.0.0.1:0",
            pool(&f, None, 2),
            Manifest::load(),
            Box::new(move || models::scan(&scan_at, &Manifest::load())),
            None,
            SECRET.to_string(),
            true,
            Models::default(),
            Admin { store, allow_pull: true, remote: false, unsigned_local: false },
        )
        .unwrap();
        let send = |method: &str, path: &str, body: &str| {
            let auth = control_auth(SECRET, addr.port(), method, path, body, now_secs());
            http(addr, method, path, &[("X-Glyd-Auth", &auth)], body)
        };
        let events = watch_events(addr);
        assert_eq!(events.recv_timeout(Duration::from_secs(10)).unwrap()["event"], "status", "a watcher is told the state first");
        // no secret, no pull; a path is no model
        let pull = r#"{"model":"org/model"}"#;
        let (c, b) = http(addr, "POST", "/api/pull", &[], pull);
        assert!(c == 403 && b.starts_with("{\"error\":\"") && b.contains("secret"), "{b}");
        assert_eq!(send("POST", "/api/pull", r#"{"model":"../../etc"}"#).0, 400);
        // the pull: the manifest, the size and the room on the disk, each file's progress to its whole, success
        let (c, b) = send("POST", "/api/pull", pull);
        assert_eq!(c, 200, "{b}");
        let lines: Vec<serde_json::Value> = b.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        // (first what glyd fit says of it here, then the manifest)
        assert!(lines[0]["status"].as_str().is_some_and(|t| t.starts_with("glyd fit: org/model loads")) && lines[0]["glyd"]["fit"]["fits"] == true, "{b}");
        assert_eq!((lines[1]["status"].as_str(), lines.last().unwrap()["status"].as_str()), (Some("pulling manifest"), Some("success")), "{b}");
        let size = &lines[2];
        assert!(
            size["status"].as_str().is_some_and(|t| t.starts_with("org/model: ") && t.contains("2 files"))
                && size["glyd"]["total"] == tiny.len() + 2000
                && size["glyd"]["missing"] == tiny.len() + 2000,
            "{size}"
        );
        for (file, n) in [("config.json", tiny.len()), ("model.safetensors", 2000)] {
            let last = lines.iter().rev().find(|l| l["status"] == format!("pulling {file}")).unwrap();
            assert!(last["digest"].as_str().is_some_and(|d| !d.is_empty()) && last["total"] == n && last["completed"] == n, "{last}");
        }
        assert!(lines.iter().all(|l| l["completed"].as_u64() <= l["total"].as_u64()), "{b}");
        let snap = cache.join("models--org--model").join("snapshots").join("c".repeat(40));
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), weights);
        let seen = events_until(&events, "pulled");
        assert!(seen.iter().any(|(e, m)| e == "pulling" && m == "org/model"), "{seen:?}");
        // a second pull fetches nothing (a file that is here is not asked for again), and says it is all here
        let fetched = || mock.log.lock().unwrap().iter().filter(|(p, _, _)| p == "/store/model.safetensors").count();
        let n = fetched();
        let (_, b) = send("POST", "/v1/glyd/pull", r#"{"model":"org/model","stream":false}"#);
        assert_eq!((b.as_str(), fetched()), ("{\"status\":\"success\"}", n));
        // loaded by request, the answer when it is ready; the events say loading and ready
        let (c, b) = send("POST", "/v1/glyd/load", r#"{"model":"org/model"}"#);
        assert!(c == 200 && b.contains("\"loaded\":true"), "{b}");
        let seen = events_until(&events, "ready");
        assert!(seen.ends_with(&[("loading".into(), "org/model".into()), ("ready".into(), "org/model".into())]), "{seen:?}");
        // a model in use is not deleted; once it is idle it is unloaded, then deleted, from the store alone
        let lease = sv.pool.acquire(&spec("org/model")).unwrap();
        let del = r#"{"model":"org/model"}"#;
        let (c, b) = send("DELETE", "/api/delete", del);
        assert!(c == 409 && b.contains("in use"), "{b}");
        assert!(snap.join("model.safetensors").exists());
        sv.pool.release(lease);
        assert_eq!(http(addr, "DELETE", "/api/delete", &[], del).0, 403, "no secret, no delete");
        let (c, b) = send("DELETE", "/api/delete", del);
        assert_eq!((c, b.as_str()), (200, "{}"));
        assert!(!cache.join("models--org--model").exists() && sv.pool.loaded().is_empty());
        let seen = events_until(&events, "deleted");
        assert!(seen.contains(&("unloaded".into(), "org/model".into())), "{seen:?}");
        let (c, b) = send("POST", "/v1/glyd/delete", del);
        assert!(c == 404 && b.contains("is not downloaded"), "{b}");
        assert_eq!(send("POST", "/v1/glyd/delete", r#"{"model":"/etc"}"#).0, 400);
        // the operator's word: with pulls off (the default) a pull is refused, and the answer says how to turn it on
        let (addr2, _sv2) = live_service(&Fakes::new(), None, None, true);
        let auth = control_auth(SECRET, addr2.port(), "POST", "/api/pull", pull, now_secs());
        let (c, b) = http(addr2, "POST", "/api/pull", &[("X-Glyd-Auth", &auth)], pull);
        assert!(c == 403 && b.contains("--allow-pull") && b.contains("allow_pull = true"), "{b}");
        sv.pool.shutdown();
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// The whole way of a download from Glyd Code's screen, through the real service with pulls off, as `glyd code` has it: one that the person said yes to on their screen is
    /// fetched; it is that one, of the size they were shown, and once. Whatever comes without their yes is refused: a program of theirs or the agent's shell, which have the way's
    /// key and not the screen's, a word of their own in the request, a ticket that was used, another route.
    #[test]
    fn a_download_that_the_person_said_yes_to_is_fetched_and_no_other() {
        struct List(std::sync::atomic::AtomicU64);
        impl More for List {
            fn list(self: Arc<Self>) -> serde_json::Value {
                serde_json::json!({"data": [{"id": "org/model", "bytes": self.0.load(Ordering::SeqCst)}]})
            }
            fn wanted(&self, body: &[u8]) -> Result<String, String> {
                let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
                v["model"].as_str().filter(|m| *m == "org/model").map(str::to_string).ok_or_else(|| "none of the list".into())
            }
            fn bytes(&self, _name: &str) -> Option<u64> {
                Some(self.0.load(Ordering::SeqCst))
            }
        }
        let config = br#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 1,
"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 4096,
"tie_word_embeddings": true, "hidden_act": "silu"}"#
            .to_vec();
        let weights: Vec<u8> = (0..2000u32).map(|i| (i * 7 % 251) as u8).collect();
        let whole = (config.len() + weights.len()) as u64;
        let (_mock, hub, cache) = crate::hub::tests::mock_with(vec![("config.json".to_string(), config), ("model.safetensors".to_string(), weights.clone())]);
        let _ = std::fs::remove_dir_all(&cache);
        let (endpoint, at) = (hub.endpoint().to_string(), cache.clone());
        let store = Store {
            cache: cache.clone(),
            packed: cache.with_extension("packed"),
            hub: Box::new(move || Ok(crate::hub::Hub::new(&endpoint, None, at.clone(), 1024, 2))),
            fit: Box::new(made_up_fit),
        };
        let scan_at = cache.clone();
        // (Ollama's own routes are taken unsigned here: a pull is off for them all the same)
        let (addr, _stop, sv) = serve(
            "127.0.0.1:0",
            pool(&Fakes::new(), None, 2),
            Manifest::load(),
            Box::new(move || models::scan(&scan_at, &Manifest::load())),
            None,
            SECRET.to_string(),
            true,
            Models::default(),
            Admin { store, allow_pull: false, remote: false, unsigned_local: true },
        )
        .unwrap();
        let list = Arc::new(List(whole.into()));
        let way = Way::open(addr.port(), Role::Service, SECRET, None, Some(list.clone()), Some(None)).unwrap();
        let (to, pass) = (SocketAddr::from(([127, 0, 0, 1], way.port)), format!("Bearer {}", way.key));
        let post = |path: &str, screen: &str, body: serde_json::Value| {
            let (code, text) = http(to, "POST", path, &[("Authorization", &pass), ("X-Glyd-Screen", screen)], &body.to_string());
            (code, text.lines().last().unwrap_or("").to_string())
        };
        let key = serde_json::from_str::<serde_json::Value>(&post(SCREEN, "", serde_json::json!({})).1).unwrap()["key"].as_str().unwrap().to_string();
        let model = "org/model";
        let yes = |screen: &str, model: &str, bytes: u64| post(SETTINGS, screen, serde_json::json!({"do": "download", "model": model, "bytes": bytes}));
        let ticket = |bytes: u64| {
            let (code, said) = yes(&key, model, bytes);
            assert_eq!(code, 200, "{said}");
            serde_json::from_str::<serde_json::Value>(&said).unwrap()["ticket"].as_str().unwrap().to_string()
        };
        let begin = |ticket: &str| post(MORE, "", serde_json::json!({"model": model, "ticket": ticket}));
        let is_off = |(code, why): (u16, String)| assert!(code == 403 && why.contains("--allow-pull"), "{code} {why}");
        let nothing = || !cache.join("models--org--model").exists();
        // without the person's yes: as the agent's shell asks, with a word of its own, with the screen's key in the wrong place
        is_off(post(MORE, "", serde_json::json!({"model": model})));
        is_off(post(MORE, "", serde_json::json!({"model": model, "chosen": whole})));
        is_off(post(MORE, &key, serde_json::json!({"model": model})));
        let (code, why) = begin("a guess");
        assert!(code == 403 && why.contains("Choose it again"), "{why}");
        // the yes itself is said on the screen alone, for a model of the list and the size that was shown
        assert_eq!((yes("", model, whole).0, yes(&way.key, model, whole).0, yes(&key, "org/another", whole).0), (403, 403, 404));
        let (code, why) = yes(&key, model, whole - 1);
        assert!(code == 409 && why.contains("isn't what you were shown"), "{why}");
        assert!(nothing());
        // said yes to: fetched, and that was it
        let one = ticket(whole);
        let (code, last) = begin(&one);
        assert!(code == 200 && last.contains("success"), "{code} {last}");
        let file = cache.join("models--org--model").join("snapshots").join("c".repeat(40)).join("model.safetensors");
        assert_eq!(std::fs::read(&file).unwrap(), weights);
        assert_eq!(begin(&one).0, 403, "a ticket is good for one download");
        is_off(post(MORE, "", serde_json::json!({"model": model})));
        // one that was stopped goes on with a new yes, to what was shown, of which part is here
        std::fs::remove_file(std::fs::canonicalize(&file).unwrap()).unwrap();
        is_off(post(MORE, "", serde_json::json!({"model": model})));
        let (code, last) = begin(&ticket(whole));
        assert!(code == 200 && last.contains("success") && std::fs::read(&file).unwrap() == weights, "{code} {last}");
        // larger than what was shown by the time it begins: nothing of it is fetched
        std::fs::remove_dir_all(cache.join("models--org--model")).unwrap();
        list.0.store(100, Ordering::SeqCst);
        let (_, last) = begin(&ticket(100));
        assert!(last.contains("error") && last.contains("were shown") && !file.exists(), "{last}");
        // the mark that `glyd code` signs is good at this one route, and signed alone
        let marked = serde_json::json!({"model": model, "stream": false, "chosen": whole}).to_string();
        let signed = |path: &str| control_auth(SECRET, addr.port(), "POST", path, &marked, now_secs());
        is_off(http(addr, "POST", "/api/pull", &[("X-Glyd-Auth", &signed("/api/pull"))], &marked));
        is_off(http(addr, "POST", "/api/pull", &[], &marked));
        is_off(http(addr, "POST", "/v1/glyd/pull", &[], &marked));
        is_off(http(addr, "POST", "/v1/glyd/pull", &[("X-Glyd-Auth", &signed("/api/pull"))], &marked));
        assert!(!file.exists());
        sv.pool.shutdown();
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// Waits until the service has said a pull's progress twice (it says it every 200 ms while the pull runs, whether or not a byte came in) to a watcher that joins now:
    /// each time it says it, it looks whether the pull's client is still there, and the second time was begun after this call, so after whoever was to leave had left.
    fn wait_for_two_looks(addr: SocketAddr) {
        let rx = watch_events(addr);
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)).unwrap()["event"], "status", "a watcher is told the state first");
        let mut said = 0;
        while said < 2 {
            let v = rx.recv_timeout(Duration::from_secs(20)).expect("the pull said no more of its progress");
            said += (v["event"] == "pulling" && v["file"] == "model.safetensors") as u32;
        }
    }

    /// #563: a pull whose client leaves (an `ollama pull` stopped with Ctrl-C) stops, as Ollama's does, whether it streams or not: the events say
    /// `pull_cancelled`, the Hub is asked for nothing more, the model may be pulled again at once, and that pull goes on from what the first one fetched.
    ///
    /// No clock in it: the storage answers the weights' first 25 ranges and holds the others, so the pull waits, its connections held in the ranges after
    /// those, until the client has left and the service has looked at it again; then the storage lets go, and the ranges it held are cut short, whenever the
    /// workers were scheduled: the same 25 ranges are kept every time.
    #[test]
    fn a_pull_whose_client_leaves_stops_and_the_next_goes_on_from_there() {
        let tiny = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 1,
"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 4096,
"tie_word_embeddings": true, "hidden_act": "silu"}"#;
        // (bf16 weights of 1,000 parameters, fetched in 100 ranges of 20 bytes on two connections: more than the 25 the storage answers and the most connections a
        // download opens (66) together, so that some are never asked for however its workers are timed; config.json's 18 ranges are all before the byte held from)
        let weights: Vec<u8> = (0..2000u32).map(|i| (i * 11 % 251) as u8).collect();
        let files = vec![("config.json".to_string(), tiny.as_bytes().to_vec()), ("model.safetensors".to_string(), weights.clone())];
        let held_from = 25 * 20;
        assert!(tiny.len() < held_from, "config.json comes before the ranges the storage holds");
        let (mock, hub, cache) = crate::hub::tests::mock_with(files);
        let _ = std::fs::remove_dir_all(&cache);
        let (endpoint, at) = (hub.endpoint().to_string(), cache.clone());
        let store = Store {
            cache: cache.clone(),
            packed: cache.with_extension("packed"),
            hub: Box::new(move || Ok(crate::hub::Hub::new(&endpoint, None, at.clone(), 20, 2))),
            fit: Box::new(made_up_fit),
        };
        let f = Fakes::new();
        let scan_at = cache.clone();
        let (addr, _stop, sv) = serve(
            "127.0.0.1:0",
            pool(&f, None, 2),
            Manifest::load(),
            Box::new(move || models::scan(&scan_at, &Manifest::load())),
            None,
            SECRET.to_string(),
            true,
            Models::default(),
            Admin { store, allow_pull: true, remote: false, unsigned_local: true },
        )
        .unwrap();
        let events = watch_events(addr);
        assert_eq!(events.recv_timeout(Duration::from_secs(10)).unwrap()["event"], "status");
        let ranges =
            || mock.log.lock().unwrap().iter().filter(|(p, r, _)| p == "/store/model.safetensors" && r.as_deref().is_some_and(|r| r != "bytes=0-0")).count();
        let blobs = cache.join("models--org--model").join("blobs");
        let kept = || {
            let part = std::fs::read_dir(&blobs).unwrap().flatten().find(|e| e.path().to_string_lossy().ends_with(".ranges")).unwrap().path();
            std::fs::metadata(&part).unwrap().len() as usize / 4
        };
        let open = |body: &str| {
            let mut s = TcpStream::connect(addr).unwrap();
            let req = format!("POST /api/pull HTTP/1.1\r\nHost: {addr}\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            s.write_all(req.as_bytes()).unwrap();
            s
        };
        // a streamed pull, left once the 25 ranges the storage answers are in (its line of progress says so)
        mock.hold_from(held_from);
        let s = open(r#"{"model":"org/model"}"#);
        let reached = std::io::BufReader::new(crate::os::another(&s).unwrap()).lines().map_while(Result::ok).any(|l| {
            let v: serde_json::Value = serde_json::from_str(&l).unwrap_or_default();
            v["status"] == "pulling model.safetensors" && v["completed"].as_u64().is_some_and(|n| n >= held_from as u64)
        });
        assert!(reached, "the weights' first ranges never came in");
        drop(s);
        // (the pull is held where it is: it stops when the service looks at its client, and the storage lets go of the held ranges after that)
        wait_for_two_looks(addr);
        mock.open();
        let seen = events_until(&events, "pull_cancelled");
        assert!(!seen.iter().any(|(e, _)| e == "pulled" || e == "pull_failed"), "{seen:?}");
        let asked = ranges();
        assert!(asked < 100, "{asked} of the 100 ranges asked for: the pull went on");
        let kept_now = kept();
        assert_eq!(kept_now, 25, "{kept_now} ranges kept, of the 25 the storage answered: a range it held was fetched after the pull stopped");
        // pulled again at once (not refused as running): it asks for the ranges that are not kept, and the model is whole
        mock.log.lock().unwrap().clear();
        let (c, b) = http(addr, "POST", "/api/pull", &[], r#"{"model":"org/model","stream":false}"#);
        assert_eq!((c, b.as_str(), ranges()), (200, "{\"status\":\"success\"}", 100 - kept_now));
        let snap = cache.join("models--org--model").join("snapshots").join("c".repeat(40));
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), weights);
        let _ = events_until(&events, "pulled");
        // a pull that does not stream, whose client leaves while it waits for the one answer, stops too (no line says what is in: the events do, with the bytes
        // of config.json before the weights')
        assert_eq!(http(addr, "DELETE", "/api/delete", &[], r#"{"model":"org/model"}"#).0, 200);
        mock.hold_from(held_from);
        mock.log.lock().unwrap().clear();
        let s = open(r#"{"model":"org/model","stream":false}"#);
        let want = (tiny.len() + held_from) as u64;
        let reached = std::iter::from_fn(|| events.recv_timeout(Duration::from_secs(20)).ok())
            .any(|v| v["event"] == "pulling" && v["file"] == "model.safetensors" && v["completed"].as_u64().is_some_and(|n| n >= want));
        assert!(reached, "the weights' first ranges never came in");
        drop(s);
        wait_for_two_looks(addr);
        mock.open();
        let seen = events_until(&events, "pull_cancelled");
        assert!(!seen.iter().any(|(e, _)| e == "pulled"), "{seen:?}");
        let asked = ranges();
        assert!(asked < 100, "{asked} of the 100 ranges asked for: the pull went on");
        let kept_now = kept();
        assert_eq!(kept_now, 25, "{kept_now} ranges kept, of the 25 the storage answered: a range it held was fetched after the pull stopped");
        // gone on with before the service has seen that the client left: the next one waits for the first one's end, and is not refused
        mock.hold_from(held_from);
        let s = open(r#"{"model":"org/model"}"#);
        let begun =
            std::iter::from_fn(|| events.recv_timeout(Duration::from_secs(20)).ok()).any(|v| v["event"] == "pulling" && v["file"] == "model.safetensors");
        assert!(begun, "the third pull never began with the weights");
        drop(s);
        let next = std::thread::spawn(move || http(addr, "POST", "/api/pull", &[], r#"{"model":"org/model","stream":false}"#));
        std::thread::sleep(Duration::from_millis(300));
        mock.open();
        assert_eq!(next.join().unwrap(), (200, "{\"status\":\"success\"}".to_string()));
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), weights);
        sv.pool.shutdown();
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// #243 and #563: a pull over HTTP follows the Hub's gate and says the license. A gated model the operator's token cannot reach is refused 403
    /// before anything is fetched, in words that say it is gated and how to get access (whether the pull streams or not); one it may reach is pulled,
    /// its license said in a line of its own, as `glyd pull` says it, and given in the size line, the events and the listings (`/v1/models`,
    /// `/api/tags`), with its license files downloaded beside its weights.
    #[test]
    fn a_pull_follows_the_hubs_gate_and_says_the_license_which_the_listings_give() {
        let tiny = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 1,
"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 4096,
"tie_word_embeddings": true, "hidden_act": "silu"}"#;
        let weights: Vec<u8> = (0..2000u32).map(|i| (i * 5 % 251) as u8).collect();
        let files = vec![
            ("config.json".to_string(), tiny.as_bytes().to_vec()),
            ("model.safetensors".to_string(), weights),
            ("LICENSE".to_string(), b"the terms".to_vec()),
            ("README.md".to_string(), b"---\nlicense: other\nlicense_name: open-model-license\n---\n".to_vec()),
        ];
        let (mock, hub, cache) = crate::hub::tests::mock_with(files);
        let _ = std::fs::remove_dir_all(&cache);
        *mock.about.lock().unwrap() = r#","gated":"auto","cardData":{"license":"other","license_name":"open-model-license"}"#.to_string();
        *mock.closed.lock().unwrap() = true;
        // (a Hub whose address has a name and a password in it, as a company's own may: no answer, line or event says them)
        let (endpoint, at, scan_at) = (hub.endpoint().replace("://", "://somebody:their-password@"), cache.clone(), cache.clone());
        let silent = |b: &str| assert!(!b.contains("their-password") && !b.contains("somebody"), "{b}");
        let store = Store {
            cache: cache.clone(),
            packed: cache.with_extension("packed"),
            hub: Box::new(move || Ok(crate::hub::Hub::new(&endpoint, None, at.clone(), 1024, 2))),
            fit: Box::new(made_up_fit),
        };
        let (addr, _stop, sv) = serve(
            "127.0.0.1:0",
            pool(&Fakes::new(), None, 2),
            Manifest::load(),
            Box::new(move || models::scan(&scan_at, &Manifest::load())),
            None,
            SECRET.to_string(),
            true,
            Models::default(),
            Admin { store, allow_pull: true, remote: false, unsigned_local: true },
        )
        .unwrap();
        let events = watch_events(addr);
        assert_eq!(events.recv_timeout(Duration::from_secs(10)).unwrap()["event"], "status");
        // the gate closed to the operator's token (none here): refused 403, saying it is gated and how to get access; streamed, the last line says it
        let (c, b) = http(addr, "POST", "/api/pull", &[], r#"{"model":"org/model","stream":false}"#);
        silent(&b);
        let e: serde_json::Value = serde_json::from_str(&b).unwrap();
        let words = e["error"].as_str().unwrap_or_default().to_string();
        assert!(words.contains(&format!("{}/org/model", hub.endpoint())), "{words}");
        assert!(c == 403 && words.contains(store::GATED) && words.contains("Accept its terms on its page") && words.contains("glyd login"), "{c} {b}");
        let (c, b) = http(addr, "POST", "/api/pull", &[], r#"{"model":"org/model"}"#);
        let last: serde_json::Value = serde_json::from_str(b.lines().last().unwrap_or("{}")).unwrap();
        assert!(c == 200 && last["error"].as_str().is_some_and(|t| t.contains(store::GATED)), "{b}");
        assert!(mock.log.lock().unwrap().iter().all(|(p, _, _)| !p.starts_with("/store/")), "nothing fetched");
        assert!(events_until(&events, "pull_failed").iter().all(|(e, _)| e != "pulled"));
        // the gate open: pulled, the license said in its own line and given in the size line and the events
        *mock.closed.lock().unwrap() = false;
        let (c, b) = http(addr, "POST", "/api/pull", &[], r#"{"model":"org/model"}"#);
        assert_eq!(c, 200, "{b}");
        silent(&b);
        let lines: Vec<serde_json::Value> = b.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        let card = format!("{}/org/model", hub.endpoint());
        let said = lines.iter().find(|l| l["status"].as_str().is_some_and(|t| t.starts_with("License: "))).unwrap_or_else(|| panic!("{b}"));
        assert_eq!(said["status"].as_str().unwrap(), format!("License: open-model-license. Model card: {card}"));
        let size = lines.iter().find(|l| l["glyd"]["total"].is_u64()).unwrap();
        assert_eq!((size["glyd"]["license"]["name"].as_str(), size["glyd"]["gated"].as_str()), (Some("open-model-license"), Some("auto")), "{size}");
        assert_eq!(size["glyd"]["license"]["card"].as_str(), Some(card.as_str()));
        assert_eq!(lines.last().unwrap()["status"], "success");
        let pulled = loop {
            let v = events.recv_timeout(Duration::from_secs(20)).unwrap();
            if v["event"] == "pulled" {
                break v;
            }
        };
        assert_eq!(pulled["license"]["name"], "open-model-license", "{pulled}");
        silent(&pulled.to_string());
        let snap = cache.join("models--org--model").join("snapshots").join("c".repeat(40));
        assert_eq!(std::fs::read(snap.join("LICENSE")).unwrap(), b"the terms");
        // the listings give it, as the downloaded card states it
        let list: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/v1/models", &[], "").1).unwrap();
        let m = list["data"].as_array().unwrap().iter().find(|m| m["id"] == "org/model").unwrap().clone();
        assert_eq!((m["license"]["name"].as_str(), m["license"]["id"].as_str()), (Some("open-model-license"), Some("other")), "{m}");
        let tags: serde_json::Value = serde_json::from_str(&http(addr, "GET", "/api/tags", &[], "").1).unwrap();
        assert_eq!(tags["models"][0]["license"]["name"], "open-model-license", "{tags}");
        sv.pool.shutdown();
        let _ = std::fs::remove_dir_all(&cache);
    }

    /// What `glyd fit` says in the tests: org/model loads at penguin, a model named `big` loads nowhere.
    fn made_up_fit(model: &str) -> Fit {
        if model.contains("big") {
            Fit { fits: Some(false), level: None, context: None, said: format!("glyd fit: {model} does not load on this machine: nothing fits this machine") }
        } else {
            Fit {
                fits: Some(true),
                level: Some("penguin".into()),
                context: Some(4096),
                said: format!("glyd fit: {model} loads on this machine at penguin, 4096 tokens of context"),
            }
        }
    }

    /// One request as the Ollama CLI's Go client writes it (api/client.go: `do` and `stream`): its headers, no `Connection: close` (Go keeps the connection),
    /// no `X-Glyd-Auth`; the answer read until the service closes it. (status, head, body)
    fn as_ollama_cli(addr: SocketAddr, method: &str, path: &str, body: Option<&str>, accept: &str) -> (u16, String, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nUser-Agent: ollama/0.13.1 (arm64 darwin) Go/go1.24.1\r\n");
        if let Some(b) = body {
            req.push_str(&format!("Content-Length: {}\r\n", b.len()));
        }
        req.push_str(&format!("Accept: {accept}\r\nContent-Type: application/json\r\nAccept-Encoding: gzip\r\n\r\n{}", body.unwrap_or("")));
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        let (head, body) = out.split_once("\r\n\r\n").unwrap_or((&out, ""));
        (head.split(' ').nth(1).and_then(|c| c.parse().ok()).unwrap_or(0), head.to_string(), body.to_string())
    }

    /// #563: `ollama pull` and `ollama rm` as an unmodified Ollama client makes them (`OLLAMA_HOST` at the service), replayed byte for byte from the CLI's source
    /// (cmd/cmd.go PullHandler, DeleteHandler; api/client.go): HEAD / first, then the pull's body with the name in its deprecated `name` and `model` empty, its
    /// progress read line by line as `ProgressResponse` (an `error` field ends it), and for rm a show, a generate with `keep_alive` "0s" (the unload) and the
    /// delete. With `--allow-unsigned-local` they go unsigned from this computer's own address; the first line of the pull is what `glyd fit` says, and a
    /// model that fits nowhere is pulled all the same. Without the flag the refusal says how to allow it; Glyd's own routes need the secret either way.
    #[test]
    fn an_unmodified_ollama_client_pulls_and_deletes_through_the_service_from_here() {
        let tiny = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 1,
"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 64, "vocab_size": 128, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0, "max_position_embeddings": 4096,
"tie_word_embeddings": true, "hidden_act": "silu"}"#;
        let weights: Vec<u8> = (0..2000u32).map(|i| (i * 3 % 251) as u8).collect();
        let files = vec![("config.json".to_string(), tiny.as_bytes().to_vec()), ("model.safetensors".to_string(), weights.clone())];
        let (_mock, hub, cache) = crate::hub::tests::mock_with(files);
        let _ = std::fs::remove_dir_all(&cache);
        let start = |unsigned_local: bool, fit: fn(&str) -> Fit| {
            let (endpoint, at, scan_at) = (hub.endpoint().to_string(), cache.clone(), cache.clone());
            let store = Store {
                cache: cache.clone(),
                packed: cache.with_extension("packed"),
                hub: Box::new(move || Ok(crate::hub::Hub::new(&endpoint, None, at.clone(), 1024, 2))),
                fit: Box::new(fit),
            };
            let (addr, _stop, sv) = serve(
                "127.0.0.1:0",
                pool(&Fakes::new(), None, 2),
                Manifest::load(),
                Box::new(move || models::scan(&scan_at, &Manifest::load())),
                None,
                SECRET.to_string(),
                true,
                Models::default(),
                Admin { store, allow_pull: true, remote: false, unsigned_local },
            )
            .unwrap();
            (addr, sv)
        };
        let (pull, rm) = (r#"{"model":"","username":"","password":"","name":"org/model"}"#, r#"{"model":"","name":"org/model"}"#);
        let nd = "application/x-ndjson";
        // without --allow-unsigned-local: the server is up (HEAD /), and the pull and the delete are refused in Ollama's error shape, saying how to allow them
        let (addr, sv) = start(false, made_up_fit);
        assert_eq!(as_ollama_cli(addr, "HEAD", "/", None, "application/json").0, 200);
        // (`ollama --version` and Open WebUI ask the server's version first: the service answers it itself, as glyd serve does, with no model loaded)
        let (c, _, b) = as_ollama_cli(addr, "GET", "/api/version", None, "application/json");
        let v: serde_json::Value = serde_json::from_str(&b).unwrap_or_default();
        assert!(c == 200 && v["version"].is_string() && v["glyd_version"] == env!("CARGO_PKG_VERSION"), "{c} {b}");
        for (m, p, b, acc) in [("POST", "/api/pull", pull, nd), ("DELETE", "/api/delete", rm, "application/json")] {
            let (c, _, b) = as_ollama_cli(addr, m, p, Some(b), acc);
            let e: serde_json::Value = serde_json::from_str(&b).unwrap();
            assert!(c == 403 && e["error"].as_str().is_some_and(|t| t.contains("--allow-unsigned-local")), "{p}: {c} {b}");
        }
        assert!(!cache.join("models--org--model").exists());
        sv.pool.shutdown();
        // with it: `ollama pull org/model`, the model fitting nowhere here (the pull is not refused for it)
        let (addr, sv) = start(true, |m| made_up_fit(&format!("{m} big")));
        let (c, head, _) = as_ollama_cli(addr, "HEAD", "/", None, "application/json");
        assert!(c == 200 && head.contains("Content-Length: 0"), "{head}");
        let (c, head, b) = as_ollama_cli(addr, "POST", "/api/pull", Some(pull), nd);
        assert!(c == 200 && head.contains("application/x-ndjson"), "{head}");
        let lines: Vec<serde_json::Value> = b.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert!(lines[0]["status"].as_str().is_some_and(|t| t.contains("does not load on this machine")) && lines[0]["glyd"]["fit"]["fits"] == false, "{b}");
        assert_eq!(lines[1]["status"], "pulling manifest");
        for l in &lines {
            // (the Go client stops at a line with an `error`; a line with a digest is a bar, its total and completed whole numbers)
            assert!(l.get("error").is_none() && l["status"].is_string(), "{l}");
            if l.get("digest").is_some() {
                assert!(l["total"].is_u64() && l["completed"].as_u64().unwrap_or(0) <= l["total"].as_u64().unwrap(), "{l}");
            }
        }
        let last_bar = lines.iter().rev().find(|l| l["status"] == "pulling model.safetensors").unwrap();
        assert!(last_bar["total"] == 2000 && last_bar["completed"] == 2000, "{last_bar}");
        assert_eq!(lines.last().unwrap()["status"], "success");
        let snap = cache.join("models--org--model").join("snapshots").join("c".repeat(40));
        assert_eq!(std::fs::read(snap.join("model.safetensors")).unwrap(), weights);
        // `ollama rm org/model`: HEAD /, the show, the generate that unloads it, the delete; it prints deleted 'org/model' on a 200
        assert_eq!(as_ollama_cli(addr, "HEAD", "/", None, "application/json").0, 200);
        let show = r#"{"model":"org/model","system":"","template":"","verbose":false,"options":null,"name":""}"#;
        assert_eq!(as_ollama_cli(addr, "POST", "/api/show", Some(show), "application/json").0, 200);
        let unload = r#"{"model":"org/model","prompt":"","suffix":"","system":"","template":"","keep_alive":"0s","options":null}"#;
        let (c, _, b) = as_ollama_cli(addr, "POST", "/api/generate", Some(unload), nd);
        assert!(c == 200 && b.contains("\"done\":true") && b.contains("\"done_reason\":\"unload\""), "{c} {b}");
        let (c, _, b) = as_ollama_cli(addr, "DELETE", "/api/delete", Some(rm), "application/json");
        assert_eq!((c, b.as_str()), (200, "{}"));
        assert!(!cache.join("models--org--model").exists() && sv.pool.loaded().is_empty());
        let (c, _, b) = as_ollama_cli(addr, "DELETE", "/api/delete", Some(rm), "application/json");
        assert!(c == 404 && b.starts_with("{\"error\":"), "{b}");
        // a signature that is sent is checked; Glyd's own routes, and an unload or a stop, carry the secret still
        let (c, _, _) = {
            let mut s = TcpStream::connect(addr).unwrap();
            let r = format!("DELETE /api/delete HTTP/1.1\r\nHost: {addr}\r\nX-Glyd-Auth: 1.00\r\nContent-Length: {}\r\n\r\n{rm}", rm.len());
            s.write_all(r.as_bytes()).unwrap();
            let mut out = String::new();
            let _ = s.read_to_string(&mut out);
            (out.split(' ').nth(1).and_then(|c| c.parse::<u16>().ok()).unwrap_or(0), (), ())
        };
        assert_eq!(c, 403, "a wrong signature");
        for (p, b) in [
            ("/v1/glyd/pull", r#"{"model":"org/model"}"#),
            ("/v1/glyd/delete", r#"{"model":"org/model"}"#),
            ("/v1/glyd/unload", r#"{"all":true}"#),
            ("/v1/glyd/shutdown", "{}"),
        ] {
            assert_eq!(http(addr, "POST", p, &[], b).0, 403, "{p}");
        }
        sv.pool.shutdown();
        let _ = std::fs::remove_dir_all(&cache);
        // (unsigned is for Ollama's routes, from this computer's own address, with the flag, and no signature sent)
        let ip = |s: &str| Some(s.parse::<std::net::IpAddr>().unwrap());
        assert!(unsigned_ok(true, "POST", "/api/pull", ip("::ffff:127.0.0.1"), false) && unsigned_ok(true, "DELETE", "/api/delete", ip("::1"), false));
        assert!(!unsigned_ok(true, "POST", "/api/pull", ip("192.168.1.5"), false), "another computer's address");
        assert!(!unsigned_ok(true, "POST", "/api/pull", None, false) && !unsigned_ok(false, "POST", "/api/pull", ip("127.0.0.1"), false));
        assert!(!unsigned_ok(true, "POST", "/api/pull", ip("127.0.0.1"), true), "a signature sent is checked");
        assert!(!unsigned_ok(true, "POST", "/v1/glyd/unload", ip("127.0.0.1"), false) && !unsigned_ok(true, "GET", "/api/delete", ip("127.0.0.1"), false));
    }

    #[test]
    fn hmac_is_hmac() {
        // RFC 4231, test case 2
        assert_eq!(hex(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
        // a key longer than a block
        assert_eq!(
            hex(&hmac_sha256(&[0xaa; 131], b"Test Using Larger Than Block-Size Key - Hash Key First")),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    /// The service's own page's address stands for a page the user let in: both are let in by `server::cors_allowed`. The service's own answers, a model's that it
    /// passes on and a browser's question before them say so; a request that names no page is answered with no such line.
    #[test]
    fn a_page_that_is_let_in_reads_the_services_answers_and_a_models() {
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, None, true);
        let page = format!("http://{addr}");
        let ask = |method: &str, path: &str, more: &str, body: &str| {
            let mut s = TcpStream::connect(addr).unwrap();
            s.write_all(
                format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n{more}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes(),
            )
            .unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            let (head, body) = out.split_once("\r\n\r\n").unwrap();
            (head.to_lowercase(), body.to_string())
        };
        let (from, line) = (format!("Origin: {page}\r\n"), format!("\r\naccess-control-allow-origin: {page}"));
        for stream in ["true", "false"] {
            let (head, body) = ask("POST", "/v1/chat/completions", &from, &format!("{{\"model\":\"a/x\",\"stream\":{stream}}}"));
            assert!(head.starts_with("http/1.1 200") && head.matches(&line).count() == 1 && body.contains("a/x"), "{head}\n{body}");
        }
        for path in ["/v1/models", "/health"] {
            let (head, _) = ask("GET", path, &from, "");
            assert_eq!(head.matches(&line).count(), 1, "{path}: {head}");
            assert!(!ask("GET", path, "", "").0.contains("access-control"), "{path}");
        }
        let (head, body) = ask("OPTIONS", "/v1/chat/completions", &format!("{from}Access-Control-Request-Method: POST\r\n"), "");
        assert!(head.starts_with("http/1.1 200") && head.contains(&line) && head.contains("access-control-allow-methods") && body == "OK", "{head}\n{body}");
        assert!(ask("GET", "/v1/models", "Origin: http://other.example\r\n", "").0.starts_with("http/1.1 403"));
    }

    #[test]
    fn stopping_and_unloading_are_the_accounts_own() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        let l = sv.pool.acquire(&spec("a/x")).unwrap();
        sv.pool.release(l);
        let body = "{\"model\":\"a/x\"}";
        let u = "/v1/glyd/unload";
        assert_eq!(http(addr, "POST", u, &[], body).0, 403);
        assert_eq!(http(addr, "POST", u, &[("X-Glyd-Auth", "1.00")], body).0, 403);
        assert_eq!(http(addr, "POST", "/v1/glyd/shutdown", &[], "{}").0, 403);
        // another secret, another port's, another request's, a stale one: none is good
        let other = control_auth("another-accounts-secret-another-accounts", addr.port(), "POST", u, body, now_secs());
        assert_eq!(http(addr, "POST", u, &[("X-Glyd-Auth", &other)], body).0, 403);
        let elsewhere = control_auth(SECRET, addr.port() ^ 1, "POST", u, body, now_secs());
        assert_eq!(http(addr, "POST", u, &[("X-Glyd-Auth", &elsewhere)], body).0, 403);
        assert_eq!(http(addr, "POST", u, &[("X-Glyd-Auth", &auth_for(addr, u, "{\"all\":true}"))], body).0, 403, "a MAC of another body");
        assert_eq!(http(addr, "POST", "/v1/glyd/shutdown", &[("X-Glyd-Auth", &auth_for(addr, u, body))], "{}").0, 403, "a MAC of another path");
        let stale = control_auth(SECRET, addr.port(), "POST", u, body, now_secs() - 120);
        assert_eq!(http(addr, "POST", u, &[("X-Glyd-Auth", &stale)], body).0, 403);
        assert_eq!(sv.pool.loaded(), ["a/x"], "nothing was unloaded for them");
        let (c, b) = http(addr, "POST", u, &[("X-Glyd-Auth", &auth_for(addr, u, body))], body);
        assert!(c == 200 && b.contains("\"unloaded\":1"), "{b}");
        sv.pool.shutdown();
    }

    /// What `glyd service uninstall` and `stop` ask a service that its manager did not start: it ends for its own account's secret, and only then is it said to.
    #[test]
    fn a_service_ends_for_the_secret_of_its_account_and_for_no_other() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        assert_eq!(shut_down(addr.port(), "another-accounts-secret-another-accounts", None), None);
        assert_eq!(http(addr, "GET", "/health", &[], "").0, 200, "it goes on");
        assert_eq!(shut_down(addr.port(), SECRET, None), Some(200));
        sv.pool.shutdown();
        // (a port where nothing listens: no answer, and no error of its own. Port 1, which the system gives to no server that asks for any port: one that was free a moment ago may be
        // the server's of a test beside this one, which has the same secret and would end)
        assert_eq!(shut_down(1, SECRET, None), None);
    }

    #[test]
    fn an_address_the_user_chose_takes_any_host() {
        let f = Fakes::new();
        let (addr, _sv) = live_service(&f, None, None, false);
        assert_eq!(http(addr, "GET", "/health", &[("Host", "192.168.1.5:11434")], "").0, 200);
    }

    #[test]
    fn a_request_loads_its_model_streams_the_answer_and_the_model_is_unloaded_when_idle() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, Some(Duration::from_millis(300)), None, true);
        let ask = |model: &str| {
            http(
                addr,
                "POST",
                "/v1/chat/completions",
                &[("Origin", &format!("http://{addr}")), ("Content-Type", "application/json")],
                &format!("{{\"model\":\"{model}\",\"stream\":true}}"),
            )
        };
        let (c, b) = ask("a/x");
        assert_eq!(c, 200, "{b}");
        // the worker saw its own address as Host, no Origin (the service's checks were the ones that counted), and the body as it was sent
        assert!(
            b.contains("\"host\":\"127.0.0.1:")
                && b.contains("\"origin\":false")
                && b.contains("\\\"model\\\":\\\"a/x\\\"")
                && b.trim_end().ends_with("data: [DONE]"),
            "{b}"
        );
        assert_eq!(ask("a/x").0, 200);
        assert_eq!(f.starts.load(Ordering::SeqCst), 1, "loaded once, used twice");
        let (_, st) = http(addr, "GET", "/v1/glyd/service", &[], "");
        assert!(st.contains("\"name\":\"a/x\"") && st.contains("\"requests\":2"), "{st}");
        // idle for the keep-alive: the service takes it out (its reaper runs twice a second)
        let t0 = Instant::now();
        while !sv.pool.loaded().is_empty() && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(sv.pool.loaded().is_empty(), "still loaded after the keep-alive");
        assert_eq!(ask("a/x").0, 200);
        assert_eq!(f.starts.load(Ordering::SeqCst), 2, "loaded again on the next request");
        // glyd stop: unload by name
        let (c, b) =
            http(addr, "POST", "/v1/glyd/unload", &[("X-Glyd-Auth", &auth_for(addr, "/v1/glyd/unload", "{\"model\":\"a/x\"}"))], "{\"model\":\"a/x\"}");
        assert!(c == 200 && b.contains("\"unloaded\":1"), "{b}");
        sv.pool.shutdown();
    }

    /// #574: a model's own reads (its info, its properties) go to the model `?model=NAME` names, loaded if it is not; with no name, to a loaded model, as
    /// before; a name that is not downloaded is refused as a request for it is. Ollama's `/api/show` goes to the model its body names, by `model` or `name`.
    #[test]
    fn a_models_info_and_properties_are_read_by_its_name() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, Some("k"), true);
        let auth = [("Authorization", "Bearer k")];
        assert_eq!(http(addr, "GET", "/props?model=a/x", &[], "").0, 401);
        assert_eq!(http(addr, "GET", "/props", &auth, "").0, 404, "no model is loaded and none is named");
        for (path, model) in [("/v1/glyd/info?model=a/x", "a/x"), ("/props?model=a%2Fy", "a/y"), ("/v1/glyd/info?model=a/x", "a/x"), ("/props", "a/y")] {
            let (c, b) = http(addr, "GET", path, &auth, "");
            assert!(c == 200 && b.contains(&format!("\"id\":\"{model}\"")), "{path}: {c} {b}");
        }
        assert_eq!((sv.pool.loaded(), f.starts.load(Ordering::SeqCst)), (vec!["a/x".to_string(), "a/y".to_string()], 2));
        let (c, b) = http(addr, "GET", "/v1/glyd/info?model=b/nothere", &auth, "");
        assert!(c == 404 && b.contains("is not downloaded"), "{b}");
        // Ollama's `/api/show` is the named model's server's answer too, the model named as `model` or as `name` (the field earlier clients send)
        for (body, model) in [(r#"{"model":"a/y"}"#, "a/y"), (r#"{"name":"a/x"}"#, "a/x"), (r#"{"model":"","name":"a/y"}"#, "a/y")] {
            let (c, b) = http(addr, "POST", "/api/show", &auth, body);
            assert!(c == 200 && b.contains(&format!("\"id\":\"{model}\"")), "{body}: {c} {b}");
        }
        assert_eq!(f.starts.load(Ordering::SeqCst), 2, "the models were loaded already");
        assert_eq!(unescape("a%2Fx%3Alinnet%zz%2"), "a/x:linnet%zz%2");
        sv.pool.shutdown();
    }

    /// The wait for a service that was just started ends by the clock, however long each look takes, and looks once at least.
    #[test]
    fn the_wait_for_the_service_is_by_the_clock() {
        let ms = Duration::from_millis;
        let (t, mut looks) = (std::time::Instant::now(), 0);
        let slow = || {
            looks += 1;
            std::thread::sleep(ms(100));
            false
        };
        assert!(!within(ms(300), ms(10), slow));
        assert!((1..=3).contains(&looks) && t.elapsed() < ms(3000), "{looks} looks in {:?}", t.elapsed());
        assert!(within(ms(0), ms(10), || true) && !within(ms(0), ms(10), || false));
        let mut n = 0;
        assert!(within(Duration::from_secs(20), ms(1), || {
            n += 1;
            n == 4
        }));
    }

    #[test]
    fn two_models_are_held_and_a_third_makes_the_oldest_idle_one_leave() {
        let f = Fakes::new();
        let (addr, sv) = live_service(&f, None, None, true);
        let ask = |model: &str| http(addr, "POST", "/v1/chat/completions", &[], &format!("{{\"model\":\"{model}\"}}")).0;
        assert_eq!((ask("a/x"), ask("a/y")), (200, 200));
        assert_eq!(sv.pool.loaded(), ["a/x", "a/y"]);
        assert_eq!(ask("a/z"), 200);
        assert_eq!(sv.pool.loaded(), ["a/y", "a/z"]);
        sv.pool.shutdown();
    }

    // ---- models held by the GPU's memory ----------------------------------------------------------------------------------------------------------------------

    /// A GPU of `total` units, and what each model takes of it.
    struct Gpu {
        free: std::sync::atomic::AtomicU64,
        sizes: Vec<(&'static str, u64)>,
        failed_loads: AtomicUsize,
        /// Bytes a model takes more at the planner's aim of context (STEP_DOWN_FROM), in proportion at another (its keys and values): what `--context` changes.
        kv: Vec<(&'static str, u64)>,
        /// Whether the launcher plans a model before its load (`Launcher::plan`), and the plans asked for: the model and the room.
        plans: bool,
        asked: Mutex<Vec<(String, u64)>>,
        /// How long a stopped model's memory takes to be free again (the driver's lag after a process ends).
        lag: Duration,
    }

    impl Gpu {
        fn new(total: u64, sizes: &[(&'static str, u64)]) -> Gpu {
            Gpu {
                free: total.into(),
                sizes: sizes.to_vec(),
                failed_loads: AtomicUsize::new(0),
                kv: Vec::new(),
                plans: false,
                asked: Mutex::default(),
                lag: Duration::ZERO,
            }
        }

        /// What `spec`'s load takes: its size, and its keys and values at its context.
        fn size_of(&self, spec: &Spec) -> u64 {
            let base = self.sizes.iter().find(|(n, _)| *n == spec.arg).map_or(0, |(_, b)| *b);
            let kv = self.kv.iter().find(|(n, _)| *n == spec.arg).map_or(0, |(_, b)| *b);
            base + kv * context_of(spec).unwrap_or(STEP_DOWN_FROM) as u64 / STEP_DOWN_FROM as u64
        }
    }

    impl Probe for Arc<Gpu> {
        fn free_bytes(&self) -> Option<u64> {
            Some(self.free.load(Ordering::SeqCst))
        }
    }

    struct OnGpu {
        inner: Arc<Fakes>,
        gpu: Arc<Gpu>,
    }

    struct Held {
        inner: Box<dyn Handle>,
        gpu: Arc<Gpu>,
        size: u64,
        held: bool,
    }

    impl Handle for Held {
        fn port(&self) -> u16 {
            self.inner.port()
        }
        fn alive(&mut self) -> bool {
            self.inner.alive()
        }
        fn stop(&mut self) {
            if std::mem::replace(&mut self.held, false) {
                let (gpu, size) = (self.gpu.clone(), self.size);
                if gpu.lag.is_zero() {
                    gpu.free.fetch_add(size, Ordering::SeqCst);
                } else {
                    // (the driver has the memory back a while after the process ended)
                    std::thread::spawn(move || {
                        std::thread::sleep(gpu.lag);
                        gpu.free.fetch_add(size, Ordering::SeqCst);
                    });
                }
            }
            self.inner.stop();
        }
    }

    impl Launcher for OnGpu {
        fn start(&self, spec: &Spec) -> Result<Box<dyn Handle>, String> {
            let size = self.gpu.size_of(spec);
            if self.gpu.free.load(Ordering::SeqCst) < size {
                self.gpu.failed_loads.fetch_add(1, Ordering::SeqCst);
                return Err("out of memory".into());
            }
            self.gpu.free.fetch_sub(size, Ordering::SeqCst);
            Ok(Box::new(Held { inner: self.inner.start(spec)?, gpu: self.gpu.clone(), size, held: true }))
        }
        fn plan(&self, spec: &Spec, room: u64) -> Option<Need> {
            self.gpu.asked.lock().unwrap().push((spec.arg.clone(), room));
            self.gpu.plans.then(|| Need { bytes: self.gpu.size_of(spec), context: context_of(spec).unwrap_or(STEP_DOWN_FROM), host: 0 })
        }
    }

    fn gpu_pool(total: u64, sizes: &[(&'static str, u64)], max: usize) -> (Pool, Arc<Gpu>) {
        gpu_pool_on(Gpu::new(total, sizes), max)
    }

    fn gpu_pool_on(gpu: Gpu, max: usize) -> (Pool, Arc<Gpu>) {
        let gpu = Arc::new(gpu);
        let pool = Pool::new(
            Box::new(OnGpu { inner: Fakes::new(), gpu: gpu.clone() }),
            Box::new(gpu.clone()),
            Config { keep_alive: None, max_loaded: max, margin: 0, wait_for_room: Duration::ZERO, autoload: true, max_queue: None, busy_timeout: None },
        );
        (pool, gpu)
    }

    #[test]
    fn models_that_fit_the_gpu_together_are_all_held_and_each_footprint_is_measured() {
        let (p, gpu) = gpu_pool(10, &[("a/a", 3), ("a/b", 3), ("a/c", 3)], 16);
        for n in ["a/a", "a/b", "a/c"] {
            let l = p.acquire(&spec(n)).unwrap();
            p.release(l);
        }
        assert_eq!(p.loaded(), ["a/a", "a/b", "a/c"], "by memory three fit; the count would have been the limit");
        assert_eq!(gpu.free.load(Ordering::SeqCst), 1);
        let st: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
        assert_eq!((st["models"][0]["gpu_bytes"].as_u64(), st["gpu_free_bytes"].as_u64()), (Some(3), Some(1)));
        p.shutdown();
    }

    #[test]
    fn a_model_that_was_loaded_before_makes_room_before_its_load_not_after_a_failed_one() {
        let (p, gpu) = gpu_pool(10, &[("a/a", 4), ("a/b", 4), ("a/c", 4)], 16);
        for n in ["a/a", "a/b"] {
            let l = p.acquire(&spec(n)).unwrap();
            p.release(l);
            std::thread::sleep(Duration::from_millis(5));
        }
        // c has no footprint yet: its load fails for want of room, the idle models go and it is tried again (the retry)
        let l = p.acquire(&spec("a/c")).unwrap();
        p.release(l);
        assert_eq!(p.loaded(), ["a/c"]);
        assert_eq!(gpu.failed_loads.load(Ordering::SeqCst), 1);
        // a and b are known now: bringing b back needs 4, 6 are free; then a needs 4 and 2 are free: the least recently used idle model (c) goes first, with no failed load
        let l = p.acquire(&spec("a/b")).unwrap();
        p.release(l);
        let l = p.acquire(&spec("a/a")).unwrap();
        p.release(l);
        assert_eq!(gpu.failed_loads.load(Ordering::SeqCst), 1, "no load failed after the footprints were known");
        assert_eq!(p.loaded(), ["a/b", "a/a"]);
        assert_eq!(gpu.free.load(Ordering::SeqCst), 2);
        p.shutdown();
        assert_eq!(gpu.free.load(Ordering::SeqCst), 10);
    }

    /// #247: the three-model case on one GPU. A model's need is known from its plan before its first load (`Launcher::plan`, made for the room the idle models
    /// would leave): the least recently used idle model makes room before the load, no load fails for want of memory, and the model in use stays. Before, a
    /// model's footprint was learned at its first load, which failed first.
    #[test]
    fn a_models_need_is_planned_before_its_first_load_and_the_idle_model_makes_room_while_the_busy_one_stays() {
        let (p, gpu) = gpu_pool_on(Gpu { plans: true, ..Gpu::new(10, &[("a/a", 4), ("a/b", 4), ("a/c", 4)]) }, 16);
        let busy = p.acquire(&spec("a/a")).unwrap();
        let l = p.acquire(&spec("a/b")).unwrap();
        p.release(l);
        let c = p.acquire(&spec("a/c")).unwrap();
        assert_eq!(gpu.failed_loads.load(Ordering::SeqCst), 0, "no load failed: c's need was known before it loaded");
        assert_eq!(p.loaded(), ["a/a", "a/c"], "b, idle, went; a, in use, stayed");
        // (c's plan was made for what is free and what the idle b holds: 2 and 4)
        assert!(gpu.asked.lock().unwrap().contains(&("a/c".to_string(), 6)), "{:?}", gpu.asked.lock().unwrap());
        assert_eq!(p.lock().planned.get("a/c").map(|n| n.bytes), Some(4));
        p.release(c);
        p.release(busy);
        p.shutdown();
        assert_eq!(gpu.free.load(Ordering::SeqCst), 10);
    }

    /// #247: a model that ended has not always given its memory back yet; the load after an unload waits (FREED_WAIT at most) until the driver says the
    /// memory is free, as Ollama waits for a runner's. Before, the retry was made at once and failed for the same want of memory.
    #[test]
    fn after_an_unload_the_next_load_waits_until_the_memory_is_free() {
        let (p, gpu) = gpu_pool_on(Gpu { lag: Duration::from_millis(300), ..Gpu::new(10, &[("a/a", 6), ("a/b", 6)]) }, 16);
        let l = p.acquire(&spec("a/a")).unwrap();
        p.release(l);
        // (b has no footprint and no plan: its load fails, a goes, and the retry waits for a's memory)
        let t0 = Instant::now();
        let l = p.acquire(&spec("a/b")).unwrap();
        assert!(t0.elapsed() >= Duration::from_millis(250), "{:?}", t0.elapsed());
        assert_eq!(p.loaded(), ["a/b"]);
        assert_eq!(gpu.failed_loads.load(Ordering::SeqCst), 1);
        p.release(l);
        // and a model whose need is known: room made before its load, the load after the memory is back
        let l = p.acquire(&spec("a/a")).unwrap();
        assert_eq!((p.loaded(), gpu.failed_loads.load(Ordering::SeqCst)), (vec!["a/a".to_string()], 1));
        p.release(l);
        p.shutdown();
    }

    /// #247: a load that fails for want of memory, with nothing idle to unload, is tried again at half its context, down to the planner's least; `glyd ps`
    /// and the status say the context was reduced, from what to what. Before, it was refused 503.
    #[test]
    fn a_load_that_fails_for_memory_is_tried_at_a_shorter_context_and_ps_says_so() {
        let gpu = Gpu { plans: true, kv: vec![("a/b", 8)], ..Gpu::new(10, &[("a/a", 4), ("a/b", 2)]) };
        let (p, gpu) = gpu_pool_on(gpu, 16);
        let busy = p.acquire(&spec("a/a")).unwrap();
        let l = p.acquire(&spec("a/b")).expect("b loads at a shorter context");
        assert_eq!(p.loaded(), ["a/a", "a/b"]);
        assert_eq!(gpu.free.load(Ordering::SeqCst), 0, "b at 16384 tokens: 2 and 4 of keys and values");
        let st: serde_json::Value = serde_json::from_str(&p.status_json(1)).unwrap();
        let b = &st["models"][1];
        assert_eq!(b["context_reduced"], serde_json::json!({"from": 32768, "to": 16384}), "{b}");
        assert_eq!(st["models"][0]["context_reduced"], serde_json::Value::Null);
        assert_eq!(reduced_words(&b["context_reduced"]).unwrap(), "context reduced from 32768 to 16384 tokens: its load at 32768 found too little GPU memory");
        p.release(l);
        p.release(busy);
        // a failure that is not for memory is not stepped down
        assert!(for_memory("out of memory") && for_memory("gemma does not fit this GPU: it needs about 14.2 GiB") && !for_memory("no such file"));
        assert!(for_memory("glyd: LFM3-1.7B loads at the penguin level on this machine only with the steps above, which need your word."));
        p.shutdown();
    }

    /// #247: a model's footprint is measured again once its first request is done, with what that request made on the GPU in it, where no model loaded or
    /// left meanwhile. Before, the footprint was the load's alone.
    #[test]
    fn the_footprint_is_measured_again_after_the_first_request() {
        let (p, gpu) = gpu_pool(10, &[("a/a", 4), ("a/b", 2)], 16);
        let l = p.acquire(&spec("a/a")).unwrap();
        gpu.free.fetch_sub(1, Ordering::SeqCst); // (its first request's warm-up took 1 more)
        p.release(l);
        assert_eq!(p.lock().footprints.get("a/a"), Some(&5));
        // a second model's first request, with a third loaded meanwhile: not measured again (the free memory is not its alone)
        let l = p.acquire(&spec("a/b")).unwrap();
        gpu.free.fetch_sub(1, Ordering::SeqCst);
        let other = p.acquire(&spec("a/c")).unwrap();
        p.release(l);
        assert_eq!(p.lock().footprints.get("a/b"), Some(&2));
        p.release(other);
        p.shutdown();
    }

    /// The words `glyd fit` is run with to plan a model before its load (`Processes::fit_words`): the model, the users a server runs, and its own flags that
    /// plan; and what its JSON gives (`need_of_fit`).
    #[test]
    fn a_plan_before_a_load_is_fits_with_the_models_own_flags() {
        let mut s = spec("a/x");
        s.own.flags = vec![("context".into(), Some("8192".into())), ("chat-template".into(), Some("t.jinja".into())), ("device".into(), Some("1".into()))];
        assert_eq!(Processes::fit_words(&s), ["fit", "a/x", "--json", "--users", "4", "--context", "8192", "--device", "1"]);
        s.own.flags.push(("users".into(), Some("2".into())));
        assert_eq!(Processes::fit_words(&s)[3..], ["--context", "8192", "--device", "1", "--users", "2"]);
        assert_eq!(context_of(&s), Some(8192));
        assert_eq!(context_of(&with_context(&s, 4096)), Some(4096));
        assert_eq!(
            need_of_fit(r#"{"schema":"glyd-plan/1","context":16384,"gpu_total_bytes":9000,"reserve_bytes":1000}"#),
            Some(Need { bytes: 8000, context: 16384, host: 0 })
        );
        // (#451: what the plan keeps in the computer's memory: the weights not on a GPU, or its stages' share where that is more)
        let fit =
            r#"{"context":8192,"gpu_total_bytes":9000,"reserve_bytes":1000,"weights_bytes":50000,"weights_on_gpu_bytes":20000,"spread":{"host_bytes":1000}}"#;
        assert_eq!(need_of_fit(fit).map(|n| n.host), Some(30000));
        // models that sleep go for a load that needs the memory, the longest asleep first, never the one loading, and none where it fits
        let g = 1u64 << 30;
        let asleep = [("a", 8 * g), ("b", 4 * g), ("c", 6 * g)];
        assert_eq!(sleepers_to_go(&asleep, "z", 20 * g, 12 * g), [0, 1], "22 GiB are needed with the margin: a and b give 12 more");
        assert_eq!(sleepers_to_go(&asleep, "a", 20 * g, 12 * g), [1, 2], "the model that loads keeps its own files");
        assert!(sleepers_to_go(&asleep, "z", 20 * g, 22 * g).is_empty() && sleepers_to_go(&asleep, "z", 0, 0).is_empty());
        assert_eq!(sleepers_to_go(&asleep, "z", 100 * g, 0), [0, 1, 2], "all of them where all are not enough");
        assert_eq!(need_of_fit(r#"{"plan":null}"#), None);
    }

    #[test]
    fn a_model_in_use_is_not_unloaded_for_memory() {
        let (p, gpu) = gpu_pool(10, &[("a/a", 6), ("a/b", 6)], 16);
        let a = p.acquire(&spec("a/a")).unwrap(); // (in use)
        let err = p.acquire(&spec("a/b")).err().expect("b does not fit beside a, which is in use");
        assert_eq!(err.0, 503);
        assert!(err.1.contains("out of memory"), "{}", err.1);
        assert_eq!(p.loaded(), ["a/a"]);
        assert_eq!(gpu.free.load(Ordering::SeqCst), 4);
        p.release(a);
        p.shutdown();
    }

    #[test]
    fn the_free_memory_is_the_most_any_gpu_has() {
        assert_eq!(parse_free_mib("1024\n15000\n300\n"), Some(15000 << 20));
        assert_eq!(parse_free_mib(""), None);
        assert_eq!(parse_free_mib("No devices were found\n"), None);
    }

    /// The task is this user's alone (#904): a logon trigger and a principal that name the user, the logon's own token, no elevation, made from XML by `schtasks
    /// /XML` (not `/SC ONLOGON`, which is any user's logon and an administrator's to make); no limit on its time, kept on batteries, a normal priority; the
    /// program and its flags as the C runtime reads them back, in XML's escapes.
    #[test]
    fn the_windows_task_is_this_users_alone_and_needs_no_administrator() {
        let flags = vec!["--port".to_string(), "11435".to_string(), "--keep-alive".to_string(), "10m".to_string()];
        assert_eq!(task_command("C:\\Users\\a b\\glyd.exe", &flags), "\"C:\\Users\\a b\\glyd.exe\" service --background --port 11435 --keep-alive 10m");
        assert_eq!(task_command("glyd.exe", &[]), "glyd.exe service --background");
        // (a flag's value with spaces and quotes, a path that ends in a backslash: what CommandLineToArgvW reads back as the word given)
        assert_eq!(quoted(r#"{"enable_thinking": false}"#), r#""{\"enable_thinking\": false}""#);
        assert_eq!(quoted("C:\\a b\\"), "\"C:\\a b\\\\\"");
        assert_eq!(quoted("a\\\"b c"), "\"a\\\\\\\"b c\"");
        assert_eq!(quoted(""), "\"\"");
        assert_eq!(quoted("C:\\g\\glyd.exe"), "C:\\g\\glyd.exe");
        let xml = task_xml("PC\\R&D <a>", "C:\\Program Files\\Glyd\\glyd.exe", &["--chat-template".to_string(), "C:\\t & x\\a.jinja".to_string()]);
        let one = |tag: &str| {
            let (open, close) = (format!("<{tag}>"), format!("</{tag}>"));
            assert_eq!(xml.matches(&open).count(), xml.matches(&close).count(), "{tag}");
            xml.split(&open).skip(1).map(|r| r.split(&close).next().unwrap().to_string()).collect::<Vec<_>>()
        };
        assert_eq!(one("UserId"), ["PC\\R&amp;D &lt;a&gt;", "PC\\R&amp;D &lt;a&gt;"], "the trigger's user and the principal: this user, in XML's escapes");
        assert!(xml.contains("<LogonTrigger>") && !xml.contains("<BootTrigger>"));
        assert_eq!(one("LogonType"), ["InteractiveToken"]);
        assert_eq!(one("RunLevel"), ["LeastPrivilege"], "no elevation");
        assert_eq!(one("ExecutionTimeLimit"), ["PT0S"], "no limit on its time (Task Scheduler's default ends it after 72 hours)");
        assert_eq!((one("DisallowStartIfOnBatteries"), one("StopIfGoingOnBatteries")), (vec!["false".to_string()], vec!["false".to_string()]));
        assert_eq!(one("Priority"), ["5"]);
        assert_eq!(one("Command"), ["C:\\Program Files\\Glyd\\glyd.exe"]);
        assert_eq!(one("Arguments"), ["service --background --chat-template &quot;C:\\t &amp; x\\a.jinja&quot;"]);
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-16\"?>") && xml.trim_end().ends_with("</Task>"));
        // (its start at login, read back: the trigger's own word, not the task's; a trigger that says nothing is on)
        let trigger = "<LogonTrigger>\r\n      <Enabled>true</Enabled>";
        assert!(starts_at_logon(&xml) && xml.contains(trigger));
        assert!(!starts_at_logon(&xml.replace(trigger, "<LogonTrigger>\r\n      <Enabled>false</Enabled>")));
        assert!(starts_at_logon(&xml.replace(trigger, "<LogonTrigger>")));
        assert!(!starts_at_logon("<Task><Triggers /></Task>"));
        // (off and on again: the trigger alone, whether it said so before or not)
        let off = with_start_at_logon(&xml, false).unwrap();
        assert!(!starts_at_logon(&off) && starts_at_logon(&with_start_at_logon(&off, true).unwrap()));
        assert_eq!(with_start_at_logon(&off, true).unwrap(), with_start_at_logon(&xml, true).unwrap());
        assert_eq!(off.matches("<Enabled>").count(), xml.matches("<Enabled>").count());
        assert!(!starts_at_logon(&with_start_at_logon("<Task><LogonTrigger><UserId>PC\\a</UserId></LogonTrigger></Task>", false).unwrap()));
        assert_eq!(with_start_at_logon("<Task><Triggers /></Task>", true), None);
        for user in ["Jos\u{e9}", "Jos?", "\u{1}_"] {
            assert_eq!(with_start_at_logon(&xml.replace("<LogonTrigger>", &format!("<LogonTrigger><UserId>{user}</UserId>")), false), None, "{user}");
        }
        // (in the encoding the XML says: UTF-16 after its byte-order mark, a character past the first plane as two units)
        let bytes = utf16_file("<a>é😀</a>");
        assert_eq!(&bytes[..4], [0xFF, 0xFE, b'<', 0]);
        let units: Vec<u16> = bytes[2..].chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "<a>é😀</a>");
        let args = schtasks_create_args("GlydService", "C:\\Temp\\glyd-task.xml");
        assert_eq!(args, ["/Create", "/F", "/TN", "GlydService", "/XML", "C:\\Temp\\glyd-task.xml"]);
        assert!(
            !args.iter().any(|a| matches!(a.as_str(), "/SC" | "ONLOGON" | "/RU" | "/RL" | "HIGHEST")),
            "no trigger of every user's logon, no other account, no elevation"
        );
        // (started from here where the scheduler starts nothing: this program and no path a task names, and only for this account's one task in the scheduler's own
        // folder; a path's quote ends no string)
        let script = task_run_script(r"C:\Users\O'Neil\glyd.exe");
        assert!(script.contains(r"-FilePath 'C:\Users\O''Neil\glyd.exe'") && !script.contains("-FilePath $"), "{script}");
        assert!(script.contains(r"-TaskPath '\' ") && script.contains("$t.Count -ne 1") && script.contains("GetCurrent().User.Value"), "{script}");
        let xml = task_xml("S-1-5-21-1", "glyd.exe", &["--port".to_string(), "8123".to_string(), "--keep-alive".to_string(), "5m".to_string()]);
        assert_eq!((port_in(&xml), port_in("REG_SZ  glyd.exe service --background"), port_in("--port x")), (Some(8123), None, None));
        assert!(high_integrity("\"x\",\"Label\",\"S-1-16-12288\",\"\"") && !high_integrity("\"x\",\"Label\",\"S-1-16-8192\",\"\""));
        // (the account by its identifier, whatever its name is and whatever `whoami` made of the name's letters)
        assert_eq!(
            sid_in("\"pc\\\\jos\u{fffd}, a\",\"S-1-5-21-1004336348-1177238915-682003330-500\"\r\n").as_deref(),
            Some("S-1-5-21-1004336348-1177238915-682003330-500")
        );
        for no in ["", "\"pc\\\\a\"", "pc\\\\a", "\"pc\\\\a\",\"S-1-5-\"", "\"pc\\\\a\",\"S-1-<x>\""] {
            assert_eq!(sid_in(no), None, "{no}");
        }
        // (where Task Scheduler refuses it: this user's own Run key, which no administrator is needed for either)
        assert_eq!(
            run_key_args("GlydService", "glyd.exe service --background"),
            [
                "add",
                "HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run",
                "/v",
                "GlydService",
                "/t",
                "REG_SZ",
                "/d",
                "glyd.exe service --background",
                "/f"
            ]
        );
    }

    /// On a Windows runner, as the account the job runs as (the project's runners: a standard account, not elevated; GitHub's: elevated): the task is made,
    /// found and removed by the calls `glyd service install` and `uninstall` make, and so is the Run key's value they fall back on, its command as given.
    /// Neither is run: the program here is the test's.
    #[cfg(windows)]
    #[test]
    fn the_windows_task_is_made_found_and_removed() {
        // (said on the console itself, which libtest does not keep for a test that passes: the account and whether it is elevated, `whoami /groups`'
        // integrity level, high S-1-16-12288 or system S-1-16-16384 where it is, medium for a standard user or an administrator's unelevated window)
        use std::io::Write;
        let groups = std::process::Command::new("whoami").arg("/groups").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
        let elevated = high_integrity(&groups);
        let level =
            ["S-1-16-4096", "S-1-16-8192", "S-1-16-8448", "S-1-16-12288", "S-1-16-16384"].into_iter().find(|l| groups.contains(*l)).unwrap_or("unknown");
        let _ = writeln!(
            std::io::stderr(),
            "\nservice::tests::the_windows_task_is_made_found_and_removed: as {} ({}, integrity level {level})",
            this_user(),
            if elevated { "elevated" } else { "not elevated" }
        );
        let name = format!("GlydServiceTest{}", std::process::id());
        let exe = std::env::current_exe().unwrap().to_string_lossy().into_owned();
        let flags = ["--port".to_string(), "11999".to_string(), "--chat-template-kwargs".to_string(), r#"{"enable_thinking": false}"#.to_string()];
        assert!(!task_exists(&name));
        if let Err(why) = task_create(&name, &exe, &flags) {
            panic!("schtasks /Create /XML, as this account ({}): {why}", this_user());
        }
        assert!(task_exists(&name), "schtasks /Query");
        assert!(task_text(&name).is_some_and(|xml| starts_at_logon(&xml)), "schtasks /Query /XML: {:?}", task_text(&name));
        // (its start at logon off and on again, the program and its flags as they were)
        let action = |xml: &str| xml.split_once("<Exec>").map(|(_, a)| a.split("</Exec>").next().unwrap_or_default().to_string());
        let was = task_text(&name).unwrap();
        for on in [false, true] {
            let xml = with_start_at_logon(&task_text(&name).unwrap(), on).expect("a task of plain letters");
            task_from(&name, &xml).unwrap_or_else(|why| panic!("schtasks /Create /XML, its own XML with the trigger {on}: {why}"));
            let now = task_text(&name).unwrap();
            assert_eq!((starts_at_logon(&now), action(&now)), (on, action(&was)));
        }
        assert!(task_delete(&name), "schtasks /Delete");
        assert!(!task_exists(&name));
        let command = task_command(&exe, &flags);
        assert!(!run_entry_exists(&name));
        assert!(run_entry_set(&name, &command), "reg add");
        assert!(run_entry_exists(&name), "reg query");
        let got = std::process::Command::new("reg").args(["query", RUN_KEY, "/v", &name]).output().unwrap();
        let got = String::from_utf8_lossy(&got.stdout);
        assert!(got.contains(&command), "the Run key's value is the command as given: {got}");
        assert!(run_entry_delete(&name), "reg delete");
        assert!(!run_entry_exists(&name));
    }

    /// The one line of why a server did not start: a signal's, the log's last error, and never a line of the plan or of progress.
    #[test]
    fn why_a_server_did_not_start_is_said_in_one_line() {
        let of = |how: &str, log: &str| format!("the worker for org/m:penguin ended ({how}) before it was ready; its log, /x/y.log:\n{log}");
        let plan = "Plan: penguin level, 25792 tokens of context";
        assert_eq!(why_in_a_line(&of("signal: 6 (SIGABRT) (core dumped)", plan)), "its process ended: signal: 6 (SIGABRT) (core dumped)");
        assert_eq!(why_in_a_line(&of("exit status: 3", &format!("glyd: no kernels run on Tesla T4\n{plan}"))), "glyd: no kernels run on Tesla T4");
        assert_eq!(why_in_a_line(&of("exit code: 0xc0000005", plan)), "its process ended: exit code: 0xc0000005");
        assert_eq!(why_in_a_line("no such file"), "no such file");
    }
}

#[cfg(test)]
mod way_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::{channel, Receiver};

    /// A `glyd serve` of the account that has `secret`: it proves itself on each connection, and gives the connection and its request to `then`. Its port, and what it
    /// was asked for besides the proof.
    fn proving(secret: &'static str, then: impl Fn(TcpStream, Request) + Send + Sync + 'static) -> (u16, Arc<Mutex<Vec<String>>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let (asked, then) = (Arc::new(Mutex::new(Vec::new())), Arc::new(then));
        let all = asked.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (all, then) = (all.clone(), then.clone());
                std::thread::spawn(move || {
                    let mut s = Stream::Plain(s);
                    while let Ok(req) = read_request(&mut s, &crate::server::Times::default()) {
                        if let Some(c) = req.path.split_once('?').and_then(|(_, q)| challenge_of(q)) {
                            let body = format!("{{\"proof\":\"{}\"}}", serve_proof_of(secret, "127.0.0.1".parse().unwrap(), port, c));
                            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n", body.len());
                            s.write_all((head + &body).as_bytes()).unwrap();
                            continue;
                        }
                        // (in Glyd Code's scope, by one line for this very request)
                        let lines: Vec<&str> = req.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case(SCOPE_HEADER)).map(|(_, v)| v.as_str()).collect();
                        let ts = lines[0].split('.').nth(1).unwrap().parse().unwrap();
                        assert_eq!(lines, [scope_value(secret, port, &req.method, &req.path, req.body.len(), &code_scope(secret), ts)]);
                        let own: Vec<String> = req.headers.iter().filter(|(k, _)| k != "Host" && k != SCOPE_HEADER).map(|(k, v)| format!("{k}: {v}")).collect();
                        all.lock().unwrap().push(format!("{} {} {}", req.method, req.path, own.join(" ")));
                        return then(crate::os::another(s.tcp()).unwrap(), req);
                    }
                });
            }
        });
        (port, asked)
    }

    /// `words` as a request on `way` with the key `key`.
    fn ask(way: &Way, key: &str, words: &[u8]) -> TcpStream {
        let mut s = TcpStream::connect(("127.0.0.1", way.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let head = format!("POST /v1/chat/completions?x=1 HTTP/1.1\r\nHost: here\r\nAuthorization: Bearer {key}\r\nX-Of-Its-Own: 7\r\n");
        s.write_all(format!("{head}Content-Length: {}\r\nConnection: keep-alive\r\n\r\n", words.len()).as_bytes()).unwrap();
        s.write_all(words).unwrap();
        s
    }

    fn all_of(mut s: TcpStream) -> Vec<u8> {
        let mut said = Vec::new();
        s.read_to_end(&mut said).unwrap();
        said
    }

    fn text_of(s: TcpStream) -> String {
        String::from_utf8(all_of(s)).unwrap()
    }

    const OK: &[u8] = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n";

    #[test]
    fn a_way_takes_its_own_key_alone_and_gives_the_server_the_servers() {
        let (port, asked) = proving("mine", |mut s, req| s.write_all(&[OK, &req.body].concat()).unwrap());
        let way = Way::open(port, Role::Serve, "mine", Some("sk-server"), None, None).unwrap();
        assert!(way.port != port && way.key.len() == 64);
        assert!(text_of(ask(&way, &way.key, b"words")).ends_with("\r\n\r\nwords"));
        // the server is given its own key and not the way's, and the program's other headers as they are
        let one = "POST /v1/chat/completions?x=1 Connection: close Authorization: Bearer sk-server X-Of-Its-Own: 7 Content-Length: 5";
        assert_eq!(*asked.lock().unwrap(), [one]);
        // the body goes on byte for byte, one that is no text and says so in its headers too, and no scope's line of the program's own does
        let mut s = TcpStream::connect(("127.0.0.1", way.port)).unwrap();
        let bytes: Vec<u8> = b"\x1f\x8b\0{\"cache_salt\":\"x\"}".iter().copied().chain(0..=255).collect();
        let lines = format!("Content-Encoding: gzip\r\nx-glyd-scope: {}\r\n", "0".repeat(64));
        s.write_all(
            format!("POST /v1/chat/completions HTTP/1.1\r\nHost: here\r\nAuthorization: Bearer {}\r\n{lines}Content-Length: {}\r\n\r\n", way.key, bytes.len())
                .as_bytes(),
        )
        .unwrap();
        s.write_all(&bytes).unwrap();
        assert!(all_of(s).ends_with(&[b"\r\n\r\n", &bytes[..]].concat()));
        assert!(asked.lock().unwrap().remove(1).contains("Content-Encoding: gzip"));
        // any other key, the server's too, and none: refused, and the server is not asked
        for key in ["sk-server", "", &way.key[1..], &way.key.to_uppercase()] {
            let said = text_of(ask(&way, key, b"words"));
            assert!(said.starts_with("HTTP/1.1 401 ") && !said.contains(&way.key), "{key}: {said}");
        }
        assert_eq!(asked.lock().unwrap().len(), 1);
        // a server that asks for no key is given none
        let (port, asked) = proving("mine", |mut s, _| s.write_all(OK).unwrap());
        let way = Way::open(port, Role::Serve, "mine", None, None, None).unwrap();
        text_of(ask(&way, &way.key, b""));
        assert!(!asked.lock().unwrap()[0].contains("Authorization"), "{:?}", asked.lock().unwrap());
    }

    /// `body` posted to `path` of the way, with the key `screen` of its screen: the whole answer.
    fn to(way: &Way, path: &str, screen: &str, body: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", way.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let head = format!("POST {path} HTTP/1.1\r\nHost: here\r\nAuthorization: Bearer {}\r\nX-Glyd-Screen: {screen}\r\n", way.key);
        s.write_all(format!("{head}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
        text_of(s)
    }

    /// A service of the account that proves itself on `l`, from `begins` on, answers a request by its own `name`, and writes down whether each was signed for it.
    fn serves(l: TcpListener, name: &'static str, begins: Instant) -> Arc<Mutex<Vec<String>>> {
        serves_when(l, name, begins, Arc::new(true.into()))
    }

    /// `serves`, with each answer once `go` says so.
    fn serves_when(l: TcpListener, name: &'static str, begins: Instant, go: Arc<std::sync::atomic::AtomicBool>) -> Arc<Mutex<Vec<String>>> {
        let (port, asked) = (l.local_addr().unwrap().port(), Arc::new(Mutex::new(Vec::new())));
        let all = asked.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (all, go) = (all.clone(), go.clone());
                std::thread::spawn(move || {
                    let mut s = Stream::Plain(s);
                    while let Ok(req) = read_request(&mut s, &crate::server::Times::default()) {
                        if let Some(c) = req.path.split_once('?').and_then(|(_, q)| challenge_of(q)) {
                            let secret = if Instant::now() < begins { "another's" } else { "mine" };
                            let body = format!("{{\"proof\":\"{}\"}}", proof_of(Role::Service, secret, "127.0.0.1".parse().unwrap(), port, c));
                            let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n", body.len());
                            s.write_all((head + &body).as_bytes()).unwrap();
                            continue;
                        }
                        let signed = mac_ok("mine", port, &req.method, &req.path, &req.body, req.header("x-glyd-auth"));
                        all.lock().unwrap().push(format!("{} {signed} {}", req.path, req.header(FROM_A_WINDOW).is_some()));
                        if req.path == WINDOW {
                            respond_kept(&mut s, 200, "application/json", "{\"held\":true}", true);
                            return until_closed(&mut s);
                        }
                        while !go.load(Ordering::SeqCst) {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        return s.write_all(&[OK, name.as_bytes()].concat()).unwrap();
                    }
                });
            }
        });
        asked
    }

    /// The service behind a window ends: the next request finds one of the window's own, which is started once however many ask, and the address that the agent knows stays. What manages
    /// the service is signed for the one that it goes to.
    #[test]
    fn a_way_goes_on_with_another_service_where_its_own_has_ended() {
        let starts = Arc::new(AtomicUsize::new(0));
        let new = Arc::new(Mutex::new(Vec::new()));
        let (n, all) = (starts.clone(), new.clone());
        let again: Again = Box::new(move || {
            n.fetch_add(1, Ordering::SeqCst);
            let l = TcpListener::bind("127.0.0.1:0").unwrap();
            let port = l.local_addr().unwrap().port();
            all.lock().unwrap().push(serves(l, "the new one", Instant::now()));
            Ok(port)
        });
        // (port 1: nobody listens there, and the system gives it to no other test)
        let behind = Behind::or(1, None, again);
        let way = Way::to(behind.clone(), Role::Service, "mine", None, None, Some(None)).unwrap();
        let key = {
            let said = to(&way, SCREEN, "", "{}");
            serde_json::from_str::<serde_json::Value>(said.split("\r\n\r\n").nth(1).unwrap()).unwrap()["key"].as_str().unwrap().to_string()
        };
        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..3 {
                s.spawn(|| assert!(text_of(ask(&way, &way.key, b"words")).ends_with("the new one")));
            }
        });
        assert!(t0.elapsed() >= BACK_SOON && starts.load(Ordering::SeqCst) == 1, "it is waited for first, and one is started");
        assert!(behind.port() != 1);
        // (the next one goes there at once)
        let t0 = Instant::now();
        assert!(text_of(ask(&way, &way.key, b"words")).ends_with("the new one") && t0.elapsed() < Duration::from_secs(3));
        assert!(to(&way, SETTINGS, &key, "{\"do\":\"show\"}").ends_with("the new one"));
        let asked = new.lock().unwrap()[0].lock().unwrap().clone();
        assert_eq!(asked.len(), 5);
        assert!(asked[..4].iter().all(|a| a == "/v1/chat/completions?x=1 false true") && asked[4] == format!("{SETTINGS} true true"), "{asked:?}");
    }

    /// One that is back in a moment, as after an update, is the one that is gone on with; and one that is only slow has not ended.
    #[test]
    fn a_service_that_comes_back_or_is_slow_is_not_replaced() {
        let none = || -> Again { Box::new(|| panic!("another one was started")) };
        // (its port is another program's until it is back)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        serves(l, "the same one", Instant::now() + Duration::from_millis(1200));
        let way = Way::to(Behind::or(port, None, none()), Role::Service, "mine", None, None, None).unwrap();
        assert!(text_of(ask(&way, &way.key, b"words")).ends_with("the same one"));
        // (it takes the connection and says nothing)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let way = Way::to(Behind::or(l.local_addr().unwrap().port(), None, none()), Role::Service, "mine", None, None, None).unwrap();
        assert!(text_of(ask(&way, &way.key, b"words")).starts_with("HTTP/1.1 502 "));
    }

    /// A background service that was started again between two messages is held again before the next one goes to it, and once.
    #[test]
    fn a_service_that_was_started_again_is_held_again_before_the_request() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let asked = serves(l, "it", Instant::now());
        // (the hold of the one that was there before: its other end is gone)
        let gone = TcpListener::bind("127.0.0.1:0").unwrap();
        let held = TcpStream::connect(gone.local_addr().unwrap()).unwrap();
        drop(gone.accept().unwrap());
        let way = Way::to(Behind::or(port, Some(held), Box::new(|| panic!("another one was started"))), Role::Service, "mine", None, None, None).unwrap();
        for _ in 0..2 {
            assert!(text_of(ask(&way, &way.key, b"words")).ends_with("it"));
        }
        let asked = asked.lock().unwrap().clone();
        assert_eq!(asked.iter().filter(|a| a.starts_with(WINDOW)).count(), 1, "{asked:?}");
        assert!(asked[0] == format!("{WINDOW} true false"), "{asked:?}");
    }

    /// A window goes over from its own service to the background one: what is on its way there ends there, what comes meanwhile waits and goes to the other, at the same address; it goes over
    /// once, and with the hold of the new one.
    #[test]
    fn a_window_goes_over_between_two_answers() {
        // (its own service answers a request once it is told to)
        let go = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let old = l.local_addr().unwrap().port();
        let slow = serves_when(l, "the old one", Instant::now(), go.clone());
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let new = l.local_addr().unwrap().port();
        let asked = serves(l, "the new one", Instant::now());
        let (moves, done) = (Arc::new(AtomicUsize::new(0)), slow.clone());
        let n = moves.clone();
        let looked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = looked.clone();
        let behind = Behind::own(
            old,
            Box::new(move |moves: &dyn Fn(&str)| {
                n.fetch_add(1, Ordering::SeqCst);
                let asked = done.lock().unwrap().iter().filter(|a| !a.starts_with("/v1/models")).count();
                assert_eq!(asked, 1, "the answer that was on its way has ended, and none has begun since");
                moves("org/m");
                let t0 = Instant::now();
                while !seen.load(Ordering::SeqCst) && t0.elapsed() < Duration::from_secs(20) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                held_for_a_window(new, "mine", None).map(|h| (new, h)).map_err(|e| e.words("it", new))
            }),
            Box::new(|| panic!("another one was started")),
        );
        let way = Way::to(behind.clone(), Role::Service, "mine", None, None, None).unwrap();
        std::thread::scope(|s| {
            let first = s.spawn(|| text_of(ask(&way, &way.key, b"words")));
            while slow.lock().unwrap().is_empty() {
                std::thread::sleep(Duration::from_millis(5));
            }
            let over = s.spawn(|| behind.over());
            std::thread::sleep(Duration::from_millis(200));
            let second = s.spawn(|| text_of(ask(&way, &way.key, b"words")));
            std::thread::sleep(Duration::from_millis(200));
            assert!(!over.is_finished() && !second.is_finished() && moves.load(Ordering::SeqCst) == 0, "it waits for the answer that is being written");
            // (a look at the list does not wait, neither for that answer nor for the model)
            let list = || {
                let mut s = TcpStream::connect(("127.0.0.1", way.port)).unwrap();
                s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
                s.write_all(format!("GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {}\r\nConnection: close\r\n\r\n", way.key).as_bytes())
                    .unwrap();
                let mut said = String::new();
                s.read_to_string(&mut said).unwrap();
                serde_json::from_str::<serde_json::Value>(said.split_once("\r\n\r\n").unwrap().1).unwrap()
            };
            assert_eq!(list()["object"], "list");
            go.store(true, Ordering::SeqCst);
            assert!(first.join().unwrap().ends_with("the old one"));
            let until = Instant::now() + Duration::from_secs(20);
            while list()["data"][0]["status"] != "loading" {
                assert!(Instant::now() < until, "{}", list());
            }
            assert_eq!(list()["data"][0]["id"], "org/m");
            looked.store(true, Ordering::SeqCst);
            assert_eq!(over.join().unwrap(), Some(Ok(())));
            assert!(second.join().unwrap().ends_with("the new one"));
        });
        assert_eq!((behind.port(), behind.can_go(), behind.over(), moves.load(Ordering::SeqCst)), (new, false, None, 1));
        assert_eq!(asked.lock().unwrap().iter().filter(|a| a.starts_with(WINDOW)).count(), 1);
    }

    /// Where the model cannot move the window goes on with its own service, and nothing stays shut. With a download on its way it does not try.
    #[test]
    fn a_window_that_cannot_go_over_stays_where_it_is() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        serves(l, "the old one", Instant::now());
        let behind = Behind::own(port, Box::new(|_: &dyn Fn(&str)| Err("no room for it there".into())), Box::new(|| panic!("another one was started")));
        let way = Way::to(behind.clone(), Role::Service, "mine", None, None, None).unwrap();
        assert!(behind.can_go() && !Behind::at(port).can_go());
        assert_eq!(behind.over(), Some(Err("no room for it there".into())));
        assert!(text_of(ask(&way, &way.key, b"words")).ends_with("the old one"));
        let one = Counted::of(&behind.pulls);
        assert_eq!(behind.over(), Some(Err("a model is still downloading".into())));
        drop(one);
        assert_eq!(behind.over(), Some(Err("no room for it there".into())));
        // (a window that is on the background service already has nowhere to go)
        assert_eq!(Behind::at(port).over(), None);
    }

    /// Where no other can be started the person reads why.
    #[test]
    fn why_no_other_service_is_there_is_said() {
        let way = Way::to(Behind::or(1, None, Box::new(|| Err("no room for it".into()))), Role::Service, "mine", None, None, None).unwrap();
        let said = text_of(ask(&way, &way.key, b"words"));
        assert!(said.starts_with("HTTP/1.1 502 ") && said.contains("no room for it"), "{said}");
    }

    /// The models that are not here: the way answers for them itself, and has the service download one of its list and nothing else.
    #[test]
    fn a_way_has_the_service_download_a_model_of_its_list_alone() {
        struct Two;
        impl More for Two {
            fn list(self: Arc<Self>) -> serde_json::Value {
                serde_json::json!({"data": [{"id": "one:8b:linnet"}]})
            }
            fn wanted(&self, body: &[u8]) -> Result<String, String> {
                let v: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
                v["model"].as_str().filter(|m| *m == "one:8b:linnet").map(str::to_string).ok_or_else(|| "none of the list".into())
            }
            fn bytes(&self, _name: &str) -> Option<u64> {
                None
            }
        }
        // (a stand-in for the service: the proof of its role)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let asked = Arc::new(Mutex::new(Vec::new()));
        let all = asked.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = Stream::Plain(s);
                while let Ok(req) = read_request(&mut s, &crate::server::Times::default()) {
                    if let Some(c) = req.path.split_once('?').and_then(|(_, q)| challenge_of(q)) {
                        let body = format!("{{\"proof\":\"{}\"}}", proof_of(Role::Service, "mine", "127.0.0.1".parse().unwrap(), port, c));
                        let head = format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n", body.len());
                        s.write_all((head + &body).as_bytes()).unwrap();
                        continue;
                    }
                    let signed = mac_ok("mine", port, &req.method, &req.path, &req.body, req.header("x-glyd-auth"));
                    all.lock().unwrap().push(format!("{} {} {signed} {}", req.method, req.path, String::from_utf8_lossy(&req.body)));
                    s.write_all(&[OK, b"{\"status\":\"success\"}\n"].concat()).unwrap();
                    let _ = s.tcp().shutdown(Shutdown::Both);
                    break;
                }
            }
        });
        let to = |way: &Way, key: &str, method: &str, body: &str| {
            let mut s = TcpStream::connect(("127.0.0.1", way.port)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            let head = format!("{method} {MORE} HTTP/1.1\r\nHost: here\r\nAuthorization: Bearer {key}\r\nX-Glyd-Auth: 1.of-its-own\r\n");
            s.write_all(format!("{head}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
            text_of(s)
        };
        let way = Way::open(port, Role::Service, "mine", None, Some(Arc::new(Two)), None).unwrap();
        assert!(to(&way, &way.key, "GET", "").ends_with(r#"{"data":[{"id":"one:8b:linnet"}]}"#));
        let refused = to(&way, &way.key, "POST", r#"{"model":"two:70b"}"#);
        assert!(refused.starts_with("HTTP/1.1 404 ") && refused.contains("none of the list"), "{refused}");
        assert!(to(&way, "another", "POST", r#"{"model":"one:8b:linnet"}"#).starts_with("HTTP/1.1 401 "));
        assert!(asked.lock().unwrap().is_empty(), "{:?}", asked.lock().unwrap());
        // one of the list: the service's own pull, signed, and its lines as they come
        assert!(to(&way, &way.key, "POST", r#"{"model":"one:8b:linnet","from":"elsewhere"}"#).ends_with("{\"status\":\"success\"}\n"));
        assert_eq!(*asked.lock().unwrap(), [r#"POST /v1/glyd/pull true {"model":"one:8b:linnet","stream":true}"#]);
        // with no list of its own the request is the server's to answer
        let way = Way::open(port, Role::Service, "mine", None, None, None).unwrap();
        to(&way, &way.key, "GET", "");
        assert_eq!(asked.lock().unwrap()[1], format!("GET {MORE} false "));
    }

    /// The key of the screen: given out once, to the first request on a way whose program has a screen, if that asks for it; and Glyd's settings to who has it.
    #[test]
    fn a_way_gives_its_screens_key_once_and_to_the_first() {
        let (port, asked) = proving("mine", |mut s, _| s.write_all(OK).unwrap());
        let way = Way::open(port, Role::Serve, "mine", None, None, Some(None)).unwrap();
        let said = to(&way, SCREEN, "", "{}");
        let v: serde_json::Value = serde_json::from_str(said.rsplit("\r\n\r\n").next().unwrap()).unwrap();
        let key = v["key"].as_str().unwrap().to_string();
        assert!(key.len() == 64 && key != way.key);
        for _ in 0..2 {
            let again = to(&way, SCREEN, "", "{}");
            assert!(again.starts_with("HTTP/1.1 403 ") && !again.contains(&key), "{again}");
        }
        for wrong in ["", &way.key, &key[1..]] {
            for body in [
                "{}",
                "{\"do\":\"health\"}",
                "{\"do\":\"mend\",\"mend\":\"start\"}",
                "{\"do\":\"logs\"}",
                "{\"do\":\"tools\"}",
                "{\"do\":\"tool_servers\"}",
                "{\"do\":\"connect\",\"tool\":\"codex\"}",
                "{\"do\":\"disconnect\",\"tool\":\"codex\"}",
            ] {
                assert!(to(&way, SETTINGS, wrong, body).starts_with("HTTP/1.1 403 "), "{wrong} {body}");
            }
        }
        // (a server of one model has read its settings as it started)
        assert!(to(&way, SETTINGS, &key, "{}").starts_with("HTTP/1.1 409 "));
        assert!(asked.lock().unwrap().is_empty());
        // a program that asked for something else first, and one that has no screen, are given none
        let late = Way::open(port, Role::Serve, "mine", None, None, Some(None)).unwrap();
        to(&late, "/v1/chat/completions", "", "{}");
        assert!(to(&late, SCREEN, "", "{}").starts_with("HTTP/1.1 403 "));
        let none = Way::open(port, Role::Serve, "mine", None, None, None).unwrap();
        assert!(to(&none, SCREEN, "", "{}").starts_with("HTTP/1.1 403 ") && to(&none, SETTINGS, "", "{}").starts_with("HTTP/1.1 403 "));
    }

    /// A change that the person saves on their screen is in the file before the service answers: what looks at the file in between does not ask them about it, and what another program wrote
    /// in the meantime is asked about after it. Where the service breaks off, or the program that asked has gone while it hangs, the file is looked at again.
    #[test]
    fn a_saved_change_is_not_asked_about_while_it_is_made() {
        silent_while_it_is_made(serde_json::json!({"do": "save"}));
    }

    /// The same of the button that finds the best settings: `glyd tune` writes what the person chose, and it is theirs once the answer is here.
    #[test]
    fn a_choice_of_what_was_tried_is_not_asked_about_while_it_is_made() {
        silent_while_it_is_made(serde_json::json!({"do": "try", "model": "a/x", "answer": "1"}));
    }

    fn silent_while_it_is_made(asked: serde_json::Value) {
        let d = std::env::temp_dir().join(format!("glyd-way-{}-{}", std::process::id(), random_hex(6)));
        std::fs::create_dir_all(&d).unwrap();
        let (file, l) = (d.join("config.toml"), TcpListener::bind("127.0.0.1:0").unwrap());
        let port = l.local_addr().unwrap().port();
        // (a stand-in for the service: it writes what is asked for, and does then as it is told: the answer's body, or None: it breaks off)
        let (wrote, written) = channel::<()>();
        let (go, told) = channel::<Option<String>>();
        let at = file.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let mut s = Stream::Plain(s);
                while let Ok(req) = read_request(&mut s, &crate::server::Times::default()) {
                    if let Some(c) = req.path.split_once('?').and_then(|(_, q)| challenge_of(q)) {
                        let body = format!("{{\"proof\":\"{}\"}}", proof_of(Role::Service, "mine", "127.0.0.1".parse().unwrap(), port, c));
                        s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
                        continue;
                    }
                    let v: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    std::fs::write(&at, v["value"].as_str().unwrap()).unwrap();
                    wrote.send(()).unwrap();
                    if let Ok(Some(body)) = told.recv() {
                        s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
                    }
                    let _ = s.tcp().shutdown(Shutdown::Both);
                    break;
                }
            }
        });
        let kept = Arc::new(crate::own_settings::Kept::noted_at(file.clone(), d.join("note"), "mine").unwrap());
        let way = Way::open(port, Role::Service, "mine", None, None, Some(Some(kept))).unwrap();
        let (to, own) = (way.port, way.key.clone());
        let send = move |path: &str, screen: &str, body: &str| {
            let mut s = TcpStream::connect(("127.0.0.1", to)).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            let head = format!("POST {path} HTTP/1.1\r\nHost: here\r\nAuthorization: Bearer {own}\r\nX-Glyd-Screen: {screen}\r\n");
            s.write_all(format!("{head}Content-Length: {}\r\n\r\n{body}", body.len()).as_bytes()).unwrap();
            s
        };
        let said = |s: TcpStream| serde_json::from_str::<serde_json::Value>(text_of(s).rsplit("\r\n\r\n").next().unwrap()).unwrap_or_default();
        let key = said(send(SCREEN, "", "{}"))["key"].as_str().unwrap().to_string();
        let save = |text: &str| {
            let mut v = asked.clone();
            v["value"] = text.into();
            send(SETTINGS, &key, &v.to_string())
        };
        let look = || {
            let v = said(send(SETTINGS, &key, "{\"do\":\"file\"}"));
            (v["changed"].as_bool().unwrap(), v["lines"].clone())
        };
        let wait = || written.recv_timeout(Duration::from_secs(20)).unwrap();
        let saved = |text: &str| Some(serde_json::json!({"object": "glyd.settings.saved", "file": text, "words": "Saved."}).to_string());
        // saved: not asked about before the answer, nor after it; another program's line is
        let s = save("a = 1\n");
        wait();
        assert_eq!(look(), (false, serde_json::Value::Null), "before the answer");
        std::fs::write(&file, "a = 1\nb = 2\n").unwrap();
        go.send(saved("a = 1\n")).unwrap();
        assert_eq!(said(s)["words"], "Saved.");
        assert_eq!(look(), (true, serde_json::json!(["+ b = 2"])));
        std::fs::write(&file, "a = 1\n").unwrap();
        assert!(!look().0);
        // the service breaks off: what is in the file is nobody's
        let s = save("a = 3\n");
        wait();
        go.send(None).unwrap();
        assert!(text_of(s).starts_with("HTTP/1.1 502 "));
        assert_eq!(look(), (true, serde_json::json!(["- a = 1", "+ a = 3"])));
        std::fs::write(&file, "a = 1\n").unwrap();
        // it hangs, and the program that asked goes
        let s = save("a = 4\n");
        wait();
        assert!(!look().0);
        drop(s);
        let since = Instant::now();
        while !look().0 {
            assert!(since.elapsed() < Duration::from_secs(10), "it stays silent");
            std::thread::sleep(Duration::from_millis(20));
        }
        go.send(None).unwrap();
        let _ = std::fs::remove_dir_all(&d);
    }

    /// In a shell of Glyd Code's agent the service is looked at and not changed.
    #[test]
    fn the_agents_shell_does_not_change_the_service() {
        let said = |words: &str, key: Option<&str>| agents(&words.split(' ').map(str::to_string).collect::<Vec<_>>(), key.map(Into::into));
        for words in ["service install", "service uninstall", "service start", "service stop", "service restart", "service login on", "service login off"] {
            let why = said(words, Some("sk-way")).unwrap();
            assert!(why.starts_with("glyd service ") && why.contains("for the person to do") && why.contains("Health") && !why.contains("sk-way"), "{why}");
            assert_eq!((said(words, None), said(words, Some(""))), (None, None));
        }
        for words in ["service", "service status", "service login", "service pin a/x"] {
            assert_eq!(said(words, Some("sk-way")), None, "{words}");
        }
    }

    /// Where `glyd code` has ended, whatever is sent to its address has the one answer.
    #[test]
    fn an_address_whose_way_has_ended_has_one_answer() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = l.local_addr().unwrap();
        std::thread::spawn(move || answer_all(&l, 502, "it has ended"));
        let sent: [&[u8]; 5] = [
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nwords",
            b"GET /health?challenge=00&port=1 HTTP/1.1\r\nHost: x\r\n\r\n",
            b"CONNECT 127.0.0.1:1 HTTP/1.1\r\nHost: x\r\n\r\n",
            b"\x16\x03\x01\x02\x00\x01\x00 no request at all \r\n\r\n",
            b"",
        ];
        for words in sent {
            let mut s = TcpStream::connect(at).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            s.write_all(words).unwrap();
            s.shutdown(std::net::Shutdown::Write).unwrap();
            let said = text_of(s);
            assert!(said.starts_with("HTTP/1.1 502 ") && said.contains("it has ended"), "{words:?}: {said}");
        }
    }

    #[test]
    fn a_way_leads_to_nothing_that_has_not_proved_itself() {
        // another account's Glyd; the proof of the other role; a program that answers everything the same
        let (theirs, asked) = proving("another account's", |mut s, _| s.write_all(OK).unwrap());
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let (any, got) = (l.local_addr().unwrap().port(), Arc::new(Mutex::new(String::new())));
        let all = got.clone();
        std::thread::spawn(move || {
            for mut s in l.incoming().flatten() {
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap_or(0);
                all.lock().unwrap().push_str(&String::from_utf8_lossy(&buf[..n]));
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 14\r\nConnection: keep-alive\r\n\r\n{\"proof\":\"00\"}");
            }
        });
        for (port, role, secret) in [(theirs, Role::Serve, "mine"), (theirs, Role::Service, "another account's"), (any, Role::Serve, "mine")] {
            let way = Way::open(port, role, secret, Some("sk-server"), None, None).unwrap();
            let said = text_of(ask(&way, &way.key, b"my words"));
            assert!(said.starts_with("HTTP/1.1 502 ") && said.contains("does not prove this account's secret"), "{said}");
        }
        assert!(asked.lock().unwrap().is_empty());
        let got = got.lock().unwrap().clone();
        assert!(got.starts_with("GET /health?challenge=") && !got.contains("my words") && !got.contains("sk-server"), "{got}");
        // nothing there at all (port 1: the system gives it to no server that asks for any port, as the way itself does)
        let way = Way::open(1, Role::Serve, "mine", None, None, None).unwrap();
        let said = text_of(ask(&way, &way.key, b"my words"));
        assert!(said.starts_with("HTTP/1.1 502 ") && said.contains("the model does not answer"), "{said}");
    }

    #[test]
    fn an_answer_comes_through_a_way_as_it_is_written() {
        let (seen, was_seen) = channel::<()>();
        let was_seen = Mutex::new(was_seen);
        // (the second part is written once the first is read: an answer that is kept back comes never)
        let (port, _) = proving("mine", move |mut s, _| {
            s.write_all(&[OK, b"data: one\n\n"].concat()).unwrap();
            let read: &Receiver<()> = &was_seen.lock().unwrap();
            read.recv_timeout(Duration::from_secs(20)).expect("the first part did not come while the second was not written");
            s.write_all(b"data: two\n\n").unwrap();
        });
        let way = Way::open(port, Role::Serve, "mine", None, None, None).unwrap();
        let mut s = ask(&way, &way.key, b"words");
        let (mut said, mut buf) = (Vec::new(), [0u8; 256]);
        while !said.ends_with(b"one\n\n") {
            let n = s.read(&mut buf).unwrap();
            assert!(n > 0, "{}", String::from_utf8_lossy(&said));
            said.extend_from_slice(&buf[..n]);
        }
        seen.send(()).unwrap();
        assert_eq!(text_of(s), "data: two\n\n");
    }

    #[test]
    fn a_server_sees_at_once_that_the_program_on_a_way_has_left() {
        let (told, left) = channel();
        let (come, there) = channel();
        // (it writes nothing, as a server that still reads the prompt: only the connection itself can say it)
        let (port, _) = proving("mine", move |mut s, _| {
            s.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
            come.send(()).unwrap();
            told.send(matches!(s.read(&mut [0u8; 1]), Ok(0))).unwrap();
        });
        let way = Way::open(port, Role::Serve, "mine", None, None, None).unwrap();
        let s = ask(&way, &way.key, b"words");
        there.recv_timeout(Duration::from_secs(20)).unwrap();
        assert!(left.recv_timeout(Duration::from_millis(200)).is_err(), "the server was left while the program waited");
        drop(s);
        assert!(left.recv_timeout(Duration::from_secs(5)).expect("the server was not told"));
    }

    #[test]
    fn pictures_and_long_answers_come_through_a_way_whole() {
        let picture: Vec<u8> = (0..20u32 << 20).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        // (the answer: what came, twice)
        let (port, _) = proving("mine", |mut s, req| s.write_all(&[OK, &req.body, &req.body].concat()).unwrap());
        let way = Way::open(port, Role::Serve, "mine", None, None, None).unwrap();
        let said = all_of(ask(&way, &way.key, &picture));
        assert!(said[OK.len()..] == [&picture[..], &picture[..]].concat(), "{} bytes of {}", said.len() - OK.len(), 2 * picture.len());
        // and several at once, each its own
        std::thread::scope(|sc| {
            for i in 0..8 {
                let way = &way;
                sc.spawn(move || {
                    let words = vec![b'a' + i; 100_000 + i as usize];
                    assert!(all_of(ask(way, &way.key, &words)).ends_with(&[&words[..], &words[..]].concat()));
                });
            }
        });
    }
}
