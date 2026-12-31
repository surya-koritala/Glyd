//! TLS on the server's own listener (`--tls-cert`, `--tls-key`), client certificates checked against an authority (`--tls-client-ca`,
//! `--tls-client-auth`), and a renewed certificate taken without a restart: the files are read again on SIGHUP and when what they hold changes, and the
//! connections that come after are served with the new ones while those that are open keep the ones they began with (vLLM's `--ssl-*` flags and
//! `--enable-ssl-refresh`, SGLang's). Both `glyd serve` (its front end's connections are tasks: `Tls::accept` and `Stream`) and `glyd service` (a thread a
//! connection: `Tls::blocking`) take it.
//!
//! What is checked at the start, and on each reload (where a check fails at a reload the certificate in use is kept and the reason is said): the files read,
//! a certificate and a private key in them, the key the certificate's, the certificate valid now (not expired, not yet to come), and an authority in the
//! client CA file. The certificates of clients are verified by rustls' WebPKI verifier against that authority; nothing here verifies less.

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::{ServerConfig, WebPkiClientVerifier};
use rustls::RootCertStore;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

/// Whether clients show a certificate (`--tls-client-auth`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClientAuth {
    /// None is asked for.
    Off,
    /// One is asked for and verified where it is shown; a client with none is served.
    Optional,
    /// A client without a certificate that the authority signed is refused at the handshake.
    Required,
}

impl ClientAuth {
    fn parse(v: &str) -> Result<ClientAuth, String> {
        match v.trim() {
            "off" => Ok(ClientAuth::Off),
            "optional" => Ok(ClientAuth::Optional),
            "required" => Ok(ClientAuth::Required),
            other => Err(format!("--tls-client-auth {other}: off, optional or required")),
        }
    }
}

/// The files the listener's TLS is made of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Files {
    pub cert: PathBuf,
    pub key: PathBuf,
    pub client_ca: Option<PathBuf>,
    pub client_auth: ClientAuth,
    /// The most handshakes in flight from one address (`--tls-handshakes-per-address`; 0: no such bound).
    pub per_address: usize,
}

impl Files {
    /// The files the flags name (`flag` reads one: the command line, the environment or the config file), or None where TLS is not asked for. Err: the
    /// refusal, in words.
    pub fn of(flag: &dyn Fn(&str) -> Option<String>) -> Result<Option<Files>, String> {
        let given = |k: &str| flag(k).filter(|v| !v.trim().is_empty());
        let (cert, key, ca, auth) = (given("tls-cert"), given("tls-key"), given("tls-client-ca"), given("tls-client-auth"));
        let auth = auth.as_deref().map(ClientAuth::parse).transpose()?;
        let (cert, key) = match (cert, key) {
            (None, None) => {
                return match (&ca, auth) {
                    (None, None | Some(ClientAuth::Off)) => Ok(None),
                    _ => Err("--tls-client-ca and --tls-client-auth need the server's own certificate: --tls-cert FILE --tls-key FILE".to_string()),
                }
            }
            (Some(_), None) => return Err("--tls-cert needs --tls-key: the certificate's private key (PEM)".to_string()),
            (None, Some(_)) => return Err("--tls-key needs --tls-cert: the certificate (PEM) the key is of".to_string()),
            (Some(c), Some(k)) => (PathBuf::from(c), PathBuf::from(k)),
        };
        // (an authority given and no mode said: clients are required to show a certificate it signed)
        let client_auth = match (&ca, auth) {
            (None, Some(ClientAuth::Optional | ClientAuth::Required)) => {
                return Err(
                    "--tls-client-auth optional or required needs --tls-client-ca FILE: the authority (PEM) the clients' certificates are checked against"
                        .to_string(),
                )
            }
            (Some(_), None) => ClientAuth::Required,
            (_, a) => a.unwrap_or(ClientAuth::Off),
        };
        let per_address = match given("tls-handshakes-per-address") {
            None => PER_ADDRESS,
            Some(n) => n.trim().parse::<usize>().map_err(|_| {
                format!("--tls-handshakes-per-address {n}: not a number of handshakes (0: no bound of an address's, as behind a proxy that passes TLS through)")
            })?,
        };
        Ok(Some(Files { cert, key, client_ca: ca.map(PathBuf::from), client_auth, per_address }))
    }
}

/// The most bytes a certificate, key or authority file may be: a chain is a few KiB, a bundle of authorities a few hundred.
const MOST: u64 = 4 << 20;

fn read(what: &str, path: &Path) -> Result<Vec<u8>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("{what} {}: {e}", path.display()))?;
    if meta.len() > MOST {
        return Err(format!("{what} {}: over {} MiB, not a PEM file of certificates or a key", path.display(), MOST >> 20));
    }
    std::fs::read(path).map_err(|e| format!("{what} {}: {e}", path.display()))
}

/// What a load made: the config for the connections that come after it, and what it says of the certificate.
struct Loaded {
    config: Arc<ServerConfig>,
    /// The server certificate's last second (seconds since 1970), and the digest of the files it was made from.
    not_after: i64,
    digest: [u8; 32],
}

/// The digest of what the files hold now: a change of any is a renewal to load (their contents, not their times: a file written twice in a second, or
/// swapped by a link as Kubernetes swaps a secret's, is seen all the same).
fn digest(files: &Files) -> Option<[u8; 32]> {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    for p in [Some(&files.cert), Some(&files.key), files.client_ca.as_ref()].into_iter().flatten() {
        let b = std::fs::read(p).ok()?;
        h.update((b.len() as u64).to_le_bytes());
        h.update(&b);
    }
    Some(h.finalize().into())
}

pub(crate) fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// The config the files make, checked as the start and a reload check them (`now`: seconds since 1970).
fn load(files: &Files, now: i64) -> Result<Loaded, String> {
    // (what the files held as they were read for this load: a write between the reading and the digest is seen at the next look)
    let digest = digest(files).unwrap_or([0; 32]);
    let pem = read("--tls-cert", &files.cert)?;
    let chain: Vec<CertificateDer<'static>> = CertificateDer::pem_slice_iter(&pem)
        .collect::<Result<_, _>>()
        .map_err(|e| format!("--tls-cert {}: not a PEM file of certificates ({e:?})", files.cert.display()))?;
    let Some(leaf) = chain.first() else {
        return Err(format!("--tls-cert {}: no certificate in it (a PEM file holds each between BEGIN CERTIFICATE and END CERTIFICATE)", files.cert.display()));
    };
    let (not_before, not_after) =
        validity(leaf).ok_or_else(|| format!("--tls-cert {}: its first certificate is not an X.509 certificate that can be read", files.cert.display()))?;
    if now > not_after {
        return Err(format!("--tls-cert {}: the certificate expired at {}: renew it", files.cert.display(), when(not_after)));
    }
    if now < not_before {
        return Err(format!(
            "--tls-cert {}: the certificate is not valid until {} (this computer's clock says {})",
            files.cert.display(),
            when(not_before),
            when(now)
        ));
    }
    let key_pem = read("--tls-key", &files.key)?;
    let key = PrivateKeyDer::from_pem_slice(&key_pem).map_err(|_| {
        format!("--tls-key {}: no private key in it (PEM: BEGIN PRIVATE KEY, BEGIN RSA PRIVATE KEY or BEGIN EC PRIVATE KEY)", files.key.display())
    })?;
    let verifier = match (&files.client_ca, files.client_auth) {
        (Some(ca), ClientAuth::Optional | ClientAuth::Required) => {
            let pem = read("--tls-client-ca", ca)?;
            let mut roots = RootCertStore::empty();
            let mut n = 0;
            for c in CertificateDer::pem_slice_iter(&pem) {
                let c = c.map_err(|e| format!("--tls-client-ca {}: not a PEM file of certificates ({e:?})", ca.display()))?;
                roots.add(c).map_err(|e| format!("--tls-client-ca {}: a certificate in it is not an authority's: {e}", ca.display()))?;
                n += 1;
            }
            if n == 0 {
                return Err(format!(
                    "--tls-client-ca {}: no certificate in it: the authority (PEM) the clients' certificates are checked against",
                    ca.display()
                ));
            }
            let b = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider());
            let b = if files.client_auth == ClientAuth::Optional { b.allow_unauthenticated() } else { b };
            Some(b.build().map_err(|e| format!("--tls-client-ca {}: {e}", ca.display()))?)
        }
        _ => None,
    };
    let builder = ServerConfig::builder_with_provider(provider()).with_safe_default_protocol_versions().map_err(|e| format!("TLS: {e}"))?;
    let builder = match verifier {
        Some(v) => builder.with_client_cert_verifier(v),
        None => builder.with_no_client_auth(),
    };
    // (rustls checks that the key is the certificate's: a key of another certificate is refused here)
    let mut config = builder.with_single_cert(chain, key).map_err(|e| match e {
        rustls::Error::InconsistentKeys(_) => {
            format!("--tls-key {} is not the private key of the certificate in --tls-cert {}", files.key.display(), files.cert.display())
        }
        e => format!("--tls-cert {} with --tls-key {}: {e}", files.cert.display(), files.key.display()),
    })?;
    // (HTTP/1.1 is what the server speaks; a client that offers HTTP/2 offers it too)
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Loaded { config: Arc::new(config), not_after, digest })
}

/// What a look at the files found (`Tls::check`).
#[derive(Debug, PartialEq, Eq)]
pub enum Reload {
    /// The files hold what was loaded last: nothing to do.
    Same,
    /// The renewed files are loaded: the connections from now on get them.
    Loaded,
    /// The files changed and do not make a config: the one in use is kept, and this is why.
    Kept(String),
}

/// The listener's TLS: its files and the config made of them, swapped whole when they are renewed.
pub struct Tls {
    files: Files,
    now: fn() -> i64,
    current: RwLock<Arc<ServerConfig>>,
    /// The digest of the files at the last look, and the certificate in use's last second.
    seen: Mutex<([u8; 32], i64)>,
    loads: AtomicU64,
    /// The handshakes in flight on the listeners this TLS serves, and their bounds.
    shakes: Handshakes,
}

/// Seconds since 1970 by this computer's clock.
fn clock() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs() as i64)
}

impl Tls {
    /// The files loaded and checked: Err says why they cannot be served, in words.
    pub fn new(files: Files) -> Result<Tls, String> {
        Tls::with_clock(files, clock)
    }

    /// `new` with the clock the checks of validity read.
    pub fn with_clock(files: Files, now: fn() -> i64) -> Result<Tls, String> {
        let l = load(&files, now())?;
        let shakes = Handshakes::new(MAX_HANDSHAKES, files.per_address);
        Ok(Tls { files, now, current: RwLock::new(l.config), seen: Mutex::new((l.digest, l.not_after)), loads: AtomicU64::new(1), shakes })
    }

    /// The handshakes in flight (`Handshakes`).
    pub fn handshakes(&self) -> &Handshakes {
        &self.shakes
    }

    /// The config a connection that comes now is served with.
    pub fn config(&self) -> Arc<ServerConfig> {
        self.current.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn files(&self) -> &Files {
        &self.files
    }

    /// The last second of the certificate in use (seconds since 1970).
    pub fn not_after(&self) -> i64 {
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).1
    }

    /// How many times the files were loaded (the start's is the first).
    pub fn loads(&self) -> u64 {
        self.loads.load(Ordering::Relaxed)
    }

    /// The files loaded again whatever they hold (SIGHUP): Loaded, or Kept with why where they do not make a config.
    pub fn reload(&self) -> Reload {
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        match load(&self.files, (self.now)()) {
            Ok(l) => {
                *self.current.write().unwrap_or_else(|e| e.into_inner()) = l.config;
                *seen = (l.digest, l.not_after);
                self.loads.fetch_add(1, Ordering::Relaxed);
                Reload::Loaded
            }
            Err(why) => {
                // (what was tried is not tried again until the files change once more: a renewal that writes the certificate and then the key is loaded at
                // the second write)
                if let Some(d) = digest(&self.files) {
                    seen.0 = d;
                }
                Reload::Kept(why)
            }
        }
    }

    /// A look at the files: loaded again where what they hold has changed since the last look.
    pub fn check(&self) -> Reload {
        let changed = digest(&self.files).is_some_and(|d| d != self.seen.lock().unwrap_or_else(|e| e.into_inner()).0);
        if changed {
            self.reload()
        } else {
            Reload::Same
        }
    }

    /// A connection of the front end (`glyd serve`): its handshake, the whole of it within `within` (`server::Times::handshake`), in a place among the
    /// handshakes in flight (`Handshakes::place`: none where its address has its bound of them; at the bound of all, the oldest is let go for it); then the
    /// stream it is read and written through.
    pub async fn accept(&self, sock: tokio::net::TcpStream, within: Duration) -> io::Result<Stream> {
        self.accept_with(sock, within, self.config()).await
    }

    /// `accept` for the gRPC listener (src/server/grpc.rs), which speaks HTTP/2 alone: the same certificate and checks, and `h2` the protocol agreed on.
    pub async fn accept_h2(&self, sock: tokio::net::TcpStream, within: Duration) -> io::Result<Stream> {
        let mut config = (*self.config()).clone();
        config.alpn_protocols = vec![b"h2".to_vec()];
        self.accept_with(sock, within, Arc::new(config)).await
    }

    async fn accept_with(&self, sock: tokio::net::TcpStream, within: Duration, config: Arc<ServerConfig>) -> io::Result<Stream> {
        let place = self.shakes.place(sock.peer_addr().ok().map(|a| a.ip()), None).ok_or_else(|| io::Error::other(BUSY))?;
        let conn = rustls::ServerConnection::new(config).map_err(io::Error::other)?;
        let mut s = Stream { io: sock, tls: conn, closing: false };
        tokio::select! {
            r = tokio::time::timeout(within, s.handshake()) => match r {
                Ok(r) => r.map(|()| s),
                Err(_) => Err(io::Error::new(io::ErrorKind::TimedOut, "the TLS handshake was not done in time")),
            },
            _ = place.stop.notify.notified() => Err(io::Error::other(LET_GO)),
        }
    }

    /// A connection of `glyd service` (a thread a connection): its handshake made now, the whole of it within `until` (each read of the socket is given what is
    /// left, so a client that sends its handshake a byte at a time is let go at `until`), in a place among the handshakes in flight (`Handshakes::place`); then
    /// the stream it is read and written through.
    pub fn blocking(&self, sock: std::net::TcpStream, until: Instant) -> io::Result<Blocking> {
        let place = self.shakes.place(sock.peer_addr().ok().map(|a| a.ip()), crate::os::another(&sock).ok()).ok_or_else(|| io::Error::other(BUSY))?;
        let mut b = Blocking { tls: rustls::ServerConnection::new(self.config()).map_err(io::Error::other)?, sock };
        let r = b.handshake(until);
        if place.stop.stopped.load(Ordering::SeqCst) {
            return Err(io::Error::other(LET_GO));
        }
        r.map(|()| b)
    }
}

/// The most TLS handshakes in flight at once on a process's listeners (they share one TLS): at the bound, the oldest handshake in flight is let go for the one
/// that comes. An honest handshake is done in a round trip or two, so the oldest is a stalled one's; a crowd of addresses that stall theirs holds each place
/// only until newer connections come, and an honest client still gets one.
pub const MAX_HANDSHAKES: usize = 1024;

/// The most TLS handshakes in flight at once from one address where `--tls-handshakes-per-address` does not say (0: no such bound): one address that stalls
/// its handshakes holds this many places, no more. Clients behind one NAT open their connections' handshakes a round trip each, far fewer than this at once;
/// a proxy or load balancer that passes TLS through to the server is one address for all its clients, and is given a higher bound, or none.
pub const PER_ADDRESS: usize = 32;

const BUSY: &str = "too many TLS handshakes at once from this address";
const LET_GO: &str = "the oldest TLS handshake in flight, let go for a newer one at the bound of handshakes";

/// How a handshake in flight is stopped where a newer one takes its place: the front end's waits on `notify`; the service's socket (a thread's blocking read)
/// is shut.
#[derive(Default)]
pub struct Stop {
    notify: tokio::sync::Notify,
    stopped: std::sync::atomic::AtomicBool,
    sock: Mutex<Option<std::net::TcpStream>>,
}

impl Stop {
    fn stop(&self) {
        self.stopped.store(true, Ordering::SeqCst);
        self.notify.notify_one();
        if let Some(s) = self.sock.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = s.shutdown(std::net::Shutdown::Both);
        }
    }

    /// Whether it was stopped for a newer handshake.
    pub fn stopped(&self) -> bool {
        self.stopped.load(Ordering::SeqCst)
    }
}

/// The handshakes in flight on a TLS's listeners: each with its address, when it began, and how it is stopped.
pub struct Handshakes {
    inflight: Mutex<Vec<(u64, Option<std::net::IpAddr>, Instant, Arc<Stop>)>>,
    next: AtomicU64,
    most: usize,
    per_address: usize,
}

/// A place among the handshakes in flight, given back when it goes.
pub struct Place<'a> {
    of: &'a Handshakes,
    id: u64,
    pub stop: Arc<Stop>,
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        self.of.inflight.lock().unwrap_or_else(|e| e.into_inner()).retain(|x| x.0 != self.id);
    }
}

impl Handshakes {
    /// At most `most` in flight, and `per_address` from one address (0: no bound of an address's).
    pub fn new(most: usize, per_address: usize) -> Handshakes {
        Handshakes { inflight: Mutex::new(Vec::new()), next: AtomicU64::new(1), most: most.max(1), per_address }
    }

    /// A place for a handshake from `peer`, None where `peer` has `per_address` in flight already. At `most` in flight, the oldest is stopped and let go, and
    /// its place is this one's. `sock`: the service's socket, which a stop shuts.
    pub fn place(&self, peer: Option<std::net::IpAddr>, sock: Option<std::net::TcpStream>) -> Option<Place<'_>> {
        // (one client address as every share counts it: an IPv6 client by its /64, an IPv4 address mapped into IPv6 as that address)
        let peer = peer.map(super::conns::address_of);
        let mut v = self.inflight.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = peer {
            if self.per_address > 0 && v.iter().filter(|x| x.1 == Some(p)).count() >= self.per_address {
                return None;
            }
        }
        if v.len() >= self.most {
            if let Some(i) = (0..v.len()).min_by_key(|&i| (v[i].2, v[i].0)) {
                v.remove(i).3.stop();
            }
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let stop = Arc::new(Stop { sock: Mutex::new(sock), ..Stop::default() });
        v.push((id, peer, Instant::now(), stop.clone()));
        Some(Place { of: self, id, stop })
    }

    /// The handshakes in flight now.
    pub fn in_flight(&self) -> usize {
        self.inflight.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}

/// A TLS connection of `glyd service` (a thread a connection), read and written through rustls' connection over the socket, each read within a time of the whole
/// (`read_until`): the records are read from the socket here, one read at a time, each given what is left of the time, so that no read of the stream outlasts
/// its time however the client spaces its bytes. A write is the socket's: within its write timeout each, as a plain connection's.
pub struct Blocking {
    tls: rustls::ServerConnection,
    sock: std::net::TcpStream,
}

impl Blocking {
    /// The socket under it.
    pub fn sock(&self) -> &std::net::TcpStream {
        &self.sock
    }

    /// What TLS has to send, written.
    fn send(&mut self) -> io::Result<()> {
        while self.tls.wants_write() {
            if self.tls.write_tls(&mut self.sock)? == 0 {
                return Err(io::ErrorKind::WriteZero.into());
            }
        }
        Ok(())
    }

    /// One read of the socket, its records processed: Ok(false) at the socket's end. Within `until` where one is given (the socket's read timeout is what is
    /// left of it: past it, TimedOut), else within the socket's own timeout. A record TLS refuses is an error, its alert sent first.
    fn recv(&mut self, until: Option<Instant>) -> io::Result<bool> {
        if let Some(until) = until {
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "the client was too slow"));
            }
            self.sock.set_read_timeout(Some(left))?;
        }
        let n = self.tls.read_tls(&mut self.sock)?;
        if let Err(e) = self.tls.process_new_packets() {
            let _ = self.send();
            return Err(io::Error::new(io::ErrorKind::InvalidData, e));
        }
        Ok(n > 0)
    }

    /// The handshake, to its end within `until`.
    fn handshake(&mut self, until: Instant) -> io::Result<()> {
        while self.tls.is_handshaking() {
            self.send()?;
            if !self.tls.is_handshaking() {
                break;
            }
            if !self.recv(Some(until))? {
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the client closed during the TLS handshake"));
            }
        }
        self.send()
    }

    /// Plain text read into `buf`, the whole read within `until` where one is given; Ok(0) at the end (a close_notify, or the socket's end without one).
    pub fn read_until(&mut self, until: Option<Instant>, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            match io::Read::read(&mut self.tls.reader(), buf) {
                Ok(n) => return Ok(n),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(0),
                Err(e) => return Err(e),
            }
            self.send()?;
            // (at the socket's end the next look at the plain text says how it ended)
            self.recv(until)?;
        }
    }

    /// TLS's close (close_notify) sent, as far as the socket takes it.
    pub fn close(&mut self) {
        self.tls.send_close_notify();
        let _ = self.send();
    }
}

impl io::Read for Blocking {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_until(None, buf)
    }
}

impl io::Write for Blocking {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            let n = io::Write::write(&mut self.tls.writer(), buf)?;
            self.send()?;
            if n > 0 {
                return Ok(n);
            }
            if self.tls.is_handshaking() {
                return Err(io::Error::other("written before the TLS handshake ended"));
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.send()?;
        io::Write::flush(&mut self.sock)
    }
}

/// How often the watcher looks at the files (`watch`).
const LOOK_EVERY: Duration = Duration::from_secs(2);

/// SIGHUPs received (Unix): each is a reload.
static HUPS: AtomicU64 = AtomicU64::new(0);

#[cfg(unix)]
mod sig {
    use super::HUPS;
    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
    }
    extern "C" fn on_hup(_: i32) {
        HUPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    pub fn install() {
        // SAFETY: SIGHUP's (1) handler does nothing but an atomic add.
        unsafe {
            signal(1, on_hup as *const () as usize);
        }
    }
}

/// A thread for the rest of the process that loads renewed files: at SIGHUP (Unix) and when what the files hold changes. What it did is said on the
/// standard error, with `who` (`glyd`, `glyd service`) first.
pub fn watch(tls: Arc<Tls>, who: &'static str) {
    #[cfg(unix)]
    sig::install();
    let _ = std::thread::Builder::new().name("glyd-tls-reload".into()).spawn(move || {
        let mut hups = HUPS.load(Ordering::Relaxed);
        loop {
            std::thread::sleep(LOOK_EVERY);
            let now = HUPS.load(Ordering::Relaxed);
            let (asked, r) = if now != hups {
                hups = now;
                (true, tls.reload())
            } else {
                (false, tls.check())
            };
            match r {
                Reload::Same => {}
                Reload::Loaded => eprintln!(
                    "{who}: TLS: {} loaded ({}, valid until {}): new connections get it, open ones keep theirs",
                    tls.files.cert.display(),
                    if asked { "SIGHUP" } else { "the files changed" },
                    when(tls.not_after())
                ),
                Reload::Kept(why) => eprintln!("{who}: TLS: the certificate in use is kept: {why}"),
            }
        }
    });
}

/// The TLS the process's listeners serve (`set`), where it is on.
static ON: RwLock<Option<Arc<Tls>>> = RwLock::new(None);

/// The TLS the process's listeners serve from now on (`glyd serve` and `glyd service` set it once, before they listen).
pub fn set(tls: Option<Arc<Tls>>) {
    *ON.write().unwrap_or_else(|e| e.into_inner()) = tls;
}

/// The TLS a listener started now serves, where it is on.
pub fn current() -> Option<Arc<Tls>> {
    #[cfg(test)]
    if let Some(t) = tests::HERE.with(|h| h.borrow().clone()) {
        return Some(t);
    }
    ON.read().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The flags' TLS loaded, set for the listeners and watched for renewals (`who` says the watcher's lines). Ok(false) where TLS is not asked for; Err: why
/// the server may not start, in words.
pub fn configure(flag: &dyn Fn(&str) -> Option<String>, who: &'static str) -> Result<bool, String> {
    let Some(files) = Files::of(flag)? else {
        set(None);
        return Ok(false);
    };
    let tls = Arc::new(Tls::new(files)?);
    set(Some(tls.clone()));
    watch(tls, who);
    Ok(true)
}

/// A time (seconds since 1970) as words: `2026-12-11 08:00:00 UTC`.
pub fn when(secs: i64) -> String {
    super::rfc3339(secs.max(0) as u64).replacen('T', " ", 1).replace('Z', " UTC")
}

// ---- the certificate's validity ---------------------------------------------------------------------------------------------------------------------

/// The first and last second (since 1970) an X.509 certificate is valid, read from its DER as far as its validity (RFC 5280: Certificate, TBSCertificate,
/// version, serialNumber, signature, issuer, validity); None where it is not one.
pub fn validity(der: &[u8]) -> Option<(i64, i64)> {
    let (tag, cert, _) = tlv(der)?;
    let (tbs_tag, tbs, _) = tlv(cert)?;
    if tag != 0x30 || tbs_tag != 0x30 {
        return None;
    }
    let mut rest = tbs;
    // (the version, [0] EXPLICIT, is left out of a version 1 certificate)
    if let (0xa0, _, after) = tlv(rest)? {
        rest = after;
    }
    for _ in 0..3 {
        rest = tlv(rest)?.2;
    }
    let (tag, val, _) = tlv(rest)?;
    if tag != 0x30 {
        return None;
    }
    let (t1, from, after) = tlv(val)?;
    let (t2, to, _) = tlv(after)?;
    Some((time(t1, from)?, time(t2, to)?))
}

/// One DER element: its tag, its contents and what follows it.
fn tlv(b: &[u8]) -> Option<(u8, &[u8], &[u8])> {
    let tag = *b.first()?;
    let first = *b.get(1)? as usize;
    let (len, at) = if first < 0x80 {
        (first, 2)
    } else {
        let n = first & 0x7f;
        if n == 0 || n > 4 {
            return None;
        }
        (b.get(2..2 + n)?.iter().fold(0usize, |l, &x| (l << 8) | x as usize), 2 + n)
    };
    let end = at.checked_add(len)?;
    Some((tag, b.get(at..end)?, b.get(end..)?))
}

/// A UTCTime (`YYMMDDHHMMSSZ`, years 50 to 99 the 1900s) or a GeneralizedTime (`YYYYMMDDHHMMSSZ`) as seconds since 1970.
fn time(tag: u8, v: &[u8]) -> Option<i64> {
    let s = std::str::from_utf8(v).ok()?.strip_suffix('Z')?;
    if !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let (year, rest) = match (tag, s.len()) {
        (0x17, 12) => {
            let y: i64 = s[..2].parse().ok()?;
            (if y >= 50 { 1900 + y } else { 2000 + y }, &s[2..])
        }
        (0x18, 14) => (s[..4].parse().ok()?, &s[4..]),
        _ => return None,
    };
    let n = |i: usize| rest[i..i + 2].parse::<i64>().ok();
    let (m, d, h, mi, sec) = (n(0)?, n(2)?, n(4)?, n(6)?, n(8)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || h > 23 || mi > 59 || sec > 60 {
        return None;
    }
    Some(days_from_civil(year, m, d) * 86_400 + h * 3600 + mi * 60 + sec)
}

/// Days since 1970-01-01 of a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

// ---- a connection of the front end ------------------------------------------------------------------------------------------------------------------

/// A TLS connection of the front end, read and written as its socket is: rustls' connection driven over tokio's socket (the socket's `Pending` is rustls'
/// `WouldBlock`, so that rustls reads and writes it through `std::io`).
pub struct Stream {
    io: tokio::net::TcpStream,
    tls: rustls::ServerConnection,
    /// The close was sent (`poll_shutdown`).
    closing: bool,
}

/// The socket as rustls reads it.
struct SyncRead<'a, 'b> {
    io: &'a mut tokio::net::TcpStream,
    cx: &'a mut Context<'b>,
}

impl io::Read for SyncRead<'_, '_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let mut rb = ReadBuf::new(buf);
        match Pin::new(&mut *self.io).poll_read(self.cx, &mut rb) {
            Poll::Ready(Ok(())) => Ok(rb.filled().len()),
            Poll::Ready(Err(e)) => Err(e),
            Poll::Pending => Err(io::ErrorKind::WouldBlock.into()),
        }
    }
}

/// The socket as rustls writes it.
struct SyncWrite<'a, 'b> {
    io: &'a mut tokio::net::TcpStream,
    cx: &'a mut Context<'b>,
}

impl io::Write for SyncWrite<'_, '_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match Pin::new(&mut *self.io).poll_write(self.cx, buf) {
            Poll::Ready(r) => r,
            Poll::Pending => Err(io::ErrorKind::WouldBlock.into()),
        }
    }

    fn write_vectored(&mut self, bufs: &[io::IoSlice<'_>]) -> io::Result<usize> {
        match Pin::new(&mut *self.io).poll_write_vectored(self.cx, bufs) {
            Poll::Ready(r) => r,
            Poll::Pending => Err(io::ErrorKind::WouldBlock.into()),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match Pin::new(&mut *self.io).poll_flush(self.cx) {
            Poll::Ready(r) => r,
            Poll::Pending => Err(io::ErrorKind::WouldBlock.into()),
        }
    }
}

impl Stream {
    /// What TLS has to send written to the socket: Ready(Ok) once it is all written.
    fn poll_send(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        while self.tls.wants_write() {
            match self.tls.write_tls(&mut SyncWrite { io: &mut self.io, cx }) {
                Ok(0) => return Poll::Ready(Err(io::ErrorKind::WriteZero.into())),
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Poll::Pending,
                Err(e) => return Poll::Ready(Err(e)),
            }
        }
        Poll::Ready(Ok(()))
    }

    /// Records read from the socket and processed: Ready(Ok(false)) at the socket's end. A record TLS refuses (a bad certificate, a broken record) is an
    /// error, its alert sent first as far as the socket takes it.
    fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<bool>> {
        let n = match self.tls.read_tls(&mut SyncRead { io: &mut self.io, cx }) {
            Ok(n) => n,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => return Poll::Pending,
            Err(e) => return Poll::Ready(Err(e)),
        };
        match self.tls.process_new_packets() {
            Ok(_) => Poll::Ready(Ok(n > 0)),
            Err(e) => {
                let _ = self.poll_send(cx);
                Poll::Ready(Err(io::Error::new(io::ErrorKind::InvalidData, e)))
            }
        }
    }

    /// The handshake, to its end and its last message sent.
    async fn handshake(&mut self) -> io::Result<()> {
        std::future::poll_fn(|cx| loop {
            let mut moved = false;
            match self.poll_send(cx) {
                Poll::Ready(Ok(())) => {}
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => return Poll::Pending,
            }
            if !self.tls.is_handshaking() {
                return Poll::Ready(Ok(()));
            }
            match self.poll_recv(cx) {
                Poll::Ready(Ok(true)) => moved = true,
                Poll::Ready(Ok(false)) => return Poll::Ready(Err(io::Error::new(io::ErrorKind::UnexpectedEof, "the client closed during the TLS handshake"))),
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => {}
            }
            if !moved && !self.tls.wants_write() {
                return Poll::Pending;
            }
        })
        .await
    }

    /// The certificates the client showed, where it showed any (the end-entity's first).
    pub fn client_certificates(&self) -> Option<&[CertificateDer<'static>]> {
        self.tls.peer_certificates()
    }
}

impl AsyncRead for Stream {
    fn poll_read(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &mut ReadBuf<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if buf.remaining() == 0 {
            return Poll::Ready(Ok(()));
        }
        loop {
            match io::Read::read(&mut this.tls.reader(), buf.initialize_unfilled()) {
                Ok(n) => {
                    // (0: the client's close_notify, the end)
                    buf.advance(n);
                    return Poll::Ready(Ok(()));
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {}
                // (the socket ended with no close_notify: an end all the same, as HTTP's clients often end)
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Poll::Ready(Ok(())),
                Err(e) => return Poll::Ready(Err(e)),
            }
            // (what TLS answers of itself, a key update, goes out first)
            if let Poll::Ready(Err(e)) = this.poll_send(cx) {
                return Poll::Ready(Err(e));
            }
            match this.poll_recv(cx) {
                Poll::Ready(Ok(_)) => continue,
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl AsyncWrite for Stream {
    fn poll_write(self: Pin<&mut Self>, cx: &mut Context<'_>, buf: &[u8]) -> Poll<io::Result<usize>> {
        let this = self.get_mut();
        loop {
            let n = io::Write::write(&mut this.tls.writer(), buf)?;
            match this.poll_send(cx) {
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                // (TLS held as much as it takes: what it held is sent, so there is room again)
                Poll::Ready(Ok(())) if n == 0 && !buf.is_empty() => {
                    if this.tls.is_handshaking() {
                        return Poll::Ready(Err(io::Error::other("written before the TLS handshake ended")));
                    }
                }
                Poll::Pending if n == 0 && !buf.is_empty() => return Poll::Pending,
                _ => return Poll::Ready(Ok(n)),
            }
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        io::Write::flush(&mut this.tls.writer())?;
        match this.poll_send(cx) {
            Poll::Ready(Ok(())) => Pin::new(&mut this.io).poll_flush(cx),
            other => other,
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        let this = self.get_mut();
        if !this.closing {
            this.tls.send_close_notify();
            this.closing = true;
        }
        match this.poll_send(cx) {
            Poll::Ready(Ok(())) => Pin::new(&mut this.io).poll_shutdown(cx),
            other => other,
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{Read, Write};

    thread_local! {
        /// The TLS of the listeners this test's thread starts (`current`): a test's server's, never the process's.
        pub(crate) static HERE: std::cell::RefCell<Option<Arc<Tls>>> = const { std::cell::RefCell::new(None) };
    }

    /// A made-up model's server (`server::tests::serve_fake_with`: the real front end, handler and scheduler) that serves `tls`, its Host and Origin checked
    /// as on this computer's own address; each decode step takes `delay`.
    fn serve_tls(tls: Arc<Tls>, delay: Duration) -> std::net::SocketAddr {
        let mut f = crate::server::tests::Fake::new(64, 32);
        f.decode_delay = delay;
        HERE.with(|h| *h.borrow_mut() = Some(tls));
        let addr = crate::server::tests::serve_fake_with(f, None, 2, true, None, &[]);
        HERE.with(|h| *h.borrow_mut() = None);
        addr
    }

    /// A client's TLS: it trusts `ca`, and shows `cert` where one is given.
    pub(crate) fn client(ca: &Authority, cert: Option<&Leaf>) -> Arc<rustls::ClientConfig> {
        let mut roots = RootCertStore::empty();
        roots.add(CertificateDer::from_pem_slice(ca.cert_pem.as_bytes()).unwrap()).unwrap();
        let b = rustls::ClientConfig::builder_with_provider(provider()).with_safe_default_protocol_versions().unwrap().with_root_certificates(roots);
        Arc::new(match cert {
            Some(l) => b
                .with_client_auth_cert(
                    vec![CertificateDer::from_pem_slice(l.cert_pem.as_bytes()).unwrap()],
                    PrivateKeyDer::from_pem_slice(l.key_pem.as_bytes()).unwrap(),
                )
                .unwrap(),
            None => b.with_no_client_auth(),
        })
    }

    pub(crate) type Client = rustls::StreamOwned<rustls::ClientConnection, std::net::TcpStream>;

    /// A connection over TLS to `addr` for the name localhost, its handshake done.
    pub(crate) fn connect(addr: std::net::SocketAddr, cfg: &Arc<rustls::ClientConfig>) -> io::Result<Client> {
        let tcp = std::net::TcpStream::connect(addr)?;
        tcp.set_read_timeout(Some(Duration::from_secs(20)))?;
        let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
        let mut s = rustls::StreamOwned::new(rustls::ClientConnection::new(cfg.clone(), name).map_err(io::Error::other)?, tcp);
        while s.conn.is_handshaking() {
            s.conn.complete_io(&mut s.sock)?;
        }
        Ok(s)
    }

    /// The certificate the server showed a connection.
    fn shown(s: &Client) -> Vec<u8> {
        s.conn.peer_certificates().unwrap()[0].to_vec()
    }

    /// A request on a connection over TLS (`extra`: header lines), and its whole answer: (the status, the head and body), or the error that ended it.
    pub(crate) fn ask(s: &mut Client, method: &str, path: &str, extra: &str, body: &str) -> io::Result<(u16, String)> {
        write!(s, "{method} {path} HTTP/1.1\r\n{extra}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
        s.flush()?;
        let mut out = Vec::new();
        s.read_to_end(&mut out)?;
        let text = String::from_utf8_lossy(&out).into_owned();
        let code = text.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| io::Error::other(format!("no answer: {text:?}")))?;
        Ok((code, text))
    }

    /// `ask` on a new connection, with Host: localhost.
    pub(crate) fn https(addr: std::net::SocketAddr, cfg: &Arc<rustls::ClientConfig>, method: &str, path: &str, body: &str) -> io::Result<(u16, String)> {
        ask(&mut connect(addr, cfg)?, method, path, "Host: localhost\r\n", body)
    }

    /// The ClientHello a client of `cfg` begins its handshake with, as bytes.
    fn client_hello(cfg: &Arc<rustls::ClientConfig>) -> Vec<u8> {
        let mut c = rustls::ClientConnection::new(cfg.clone(), rustls::pki_types::ServerName::try_from("localhost").unwrap()).unwrap();
        let mut out = Vec::new();
        while c.wants_write() {
            c.write_tls(&mut out).unwrap();
        }
        out
    }

    /// `bytes` written to a socket one at a time, `every` apart: when the server let the connection go (a write failed), from the first byte; None where every
    /// byte was written.
    fn drip(sock: &mut std::net::TcpStream, bytes: &[u8], every: Duration) -> Option<Duration> {
        let t = Instant::now();
        for b in bytes {
            if sock.write_all(&[*b]).and_then(|()| sock.flush()).is_err() {
                return Some(t.elapsed());
            }
            std::thread::sleep(every);
        }
        None
    }

    /// The times of the slow peers' servers: a handshake of 0.5 s, a request's head and body of 1.5 s each.
    pub(crate) fn short_times() -> crate::server::Times {
        crate::server::Times {
            handshake: Duration::from_millis(500),
            head: Duration::from_millis(1500),
            body: Duration::from_millis(1500),
            idle: S(5),
            ..crate::server::Times::default()
        }
    }

    const S: fn(u64) -> Duration = Duration::from_secs;

    /// What a server of `short_times` does with slow peers (`GET /health` its plain answer): one that connects and sends nothing, one that drips its ClientHello
    /// a byte every 50 ms (12 s and more to send it whole), and one that, its handshake made, drips a request's TLS record a byte every 50 ms (more than 4 s),
    /// are each let go at the time of what they were sending, give or take a margin for a loaded machine; a client that sends its request a byte at a time
    /// in records of their own, 10 ms apart, inside the head's time, is answered.
    pub(crate) fn slow_peers_are_let_go_at_their_time(addr: std::net::SocketAddr, ca: &Authority) {
        let c = client(ca, None);
        // (a peer that sends nothing: let go at the handshake's time)
        let mut p = std::net::TcpStream::connect(addr).unwrap();
        p.set_read_timeout(Some(S(30))).unwrap();
        let t = Instant::now();
        let _ = p.read_to_end(&mut Vec::new());
        assert!((Duration::from_millis(400)..S(4)).contains(&t.elapsed()), "a peer that sent nothing was let go after {:?}", t.elapsed());
        // (a ClientHello a byte at a time: the handshake's time is of the whole, not of each read)
        let hello = client_hello(&c);
        assert!(hello.len() > 80, "{}", hello.len());
        let mut p = std::net::TcpStream::connect(addr).unwrap();
        let cut = drip(&mut p, &hello, Duration::from_millis(50));
        assert!(cut.is_some_and(|t| t < S(4)), "a dripped handshake was let go after {cut:?} (it takes {} ms to send)", hello.len() * 50);
        // (the handshake made, a request's record a byte at a time: the head's time is of the whole)
        let mut s = connect(addr, &c).unwrap();
        io::Write::write_all(&mut s.conn.writer(), b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        let mut record = Vec::new();
        while s.conn.wants_write() {
            s.conn.write_tls(&mut record).unwrap();
        }
        let cut = drip(&mut s.sock, &record, Duration::from_millis(50));
        assert!(cut.is_some_and(|t| t < S(4)), "a dripped request was let go after {cut:?} (it takes {} ms to send)", record.len() * 50);
        // (an honest slow client, a byte a record, 10 ms apart: answered)
        let mut s = connect(addr, &c).unwrap();
        let t = Instant::now();
        for (n, b) in (1..).zip(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n") {
            s.write_all(&[*b]).unwrap_or_else(|e| panic!("a slow client was let go after {:?}, at byte {n} of its request: {e}", t.elapsed()));
            s.flush().unwrap();
            // (by the clock and not a pause a byte: where a pause of 10 ms takes 30, the request would outlast the head's time)
            std::thread::sleep((t + n * Duration::from_millis(10)).saturating_duration_since(Instant::now()));
        }
        let sent = t.elapsed();
        let mut out = Vec::new();
        let _ = s.read_to_end(&mut out);
        let text = String::from_utf8_lossy(&out);
        assert!(text.starts_with("HTTP/1.1 200"), "a slow client sent its request in {sent:?} and was answered: {text}");
    }

    /// The handshakes in flight, bounded fairly: an address with its bound in flight gets no place while another address does; at the bound of all, the oldest
    /// in flight is stopped and its place is the newcomer's; a place given back is another's.
    #[test]
    fn the_handshakes_in_flight_are_bounded_by_address_and_the_oldest_gives_way() {
        let ip = |s: &str| Some(s.parse::<std::net::IpAddr>().unwrap());
        let h = Handshakes::new(4, 2);
        let a1 = h.place(ip("10.0.0.1"), None).unwrap();
        let a2 = h.place(ip("10.0.0.1"), None).unwrap();
        assert!(h.place(ip("10.0.0.1"), None).is_none(), "an address at its bound");
        let b1 = h.place(ip("10.0.0.2"), None).unwrap();
        let c1 = h.place(ip("10.0.0.3"), None).unwrap();
        assert_eq!(h.in_flight(), 4);
        // (at the bound of all: the oldest, the first address's first, gives way)
        let d1 = h.place(ip("10.0.0.4"), None).unwrap();
        assert!(a1.stop.stopped() && !a2.stop.stopped() && !b1.stop.stopped() && !c1.stop.stopped() && !d1.stop.stopped());
        assert_eq!(h.in_flight(), 4);
        // (the address that gave way has one in flight now, so one more is its)
        let a3 = h.place(ip("10.0.0.1"), None).unwrap();
        assert!(a2.stop.stopped(), "the oldest again: {}", h.in_flight());
        drop((a1, a2, a3, b1, c1, d1));
        assert_eq!(h.in_flight(), 0);
        // (no bound of an address's: one address may take every place)
        let open = Handshakes::new(3, 0);
        let all: Vec<_> = (0..3).map(|_| open.place(ip("10.0.0.9"), None).unwrap()).collect();
        assert_eq!((open.in_flight(), all.len()), (3, 3));
        assert_eq!((MAX_HANDSHAKES, PER_ADDRESS), (1024, 32));
        // (a stop shuts the service's socket: its blocked read ends)
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let (mut srv, _) = l.accept().unwrap();
        let shut = Handshakes::new(1, 0);
        let p = shut.place(ip("127.0.0.1"), crate::os::another(&srv).ok()).unwrap();
        srv.set_read_timeout(Some(S(20))).unwrap();
        let t = Instant::now();
        let reader = std::thread::spawn(move || srv.read(&mut [0u8; 8]).map(|n| (n, t.elapsed())));
        let _newer = shut.place(ip("127.0.0.2"), None).unwrap();
        assert!(p.stop.stopped());
        let (n, took) = reader.join().unwrap().unwrap();
        assert!(n == 0 && took < S(5), "{n} {took:?}");
        drop(c);
        // (an IPv6 client is its /64, and an IPv4 address mapped into IPv6 is that address: they share one bound)
        let six = Handshakes::new(16, 2);
        let s1 = six.place(ip("2001:db8:7:7::1"), None).unwrap();
        let s2 = six.place(ip("2001:db8:7:7:ffff::2"), None).unwrap();
        assert!(six.place(ip("2001:db8:7:7:1:2:3:4"), None).is_none(), "a third address of the /64");
        let s3 = six.place(ip("2001:db8:7:8::1"), None).unwrap();
        let m1 = six.place(ip("192.0.2.1"), None).unwrap();
        let m2 = six.place(ip("::ffff:192.0.2.1"), None).unwrap();
        assert!(six.place(ip("192.0.2.1"), None).is_none(), "an IPv4 address and its mapped form are one");
        drop((s1, s2, s3, m1, m2));
    }

    /// The front end's slow peers: a handshake that stalls, or drips, is let go at the handshake's time; a request dripped inside one TLS record at the head's;
    /// a slow honest client is answered.
    #[test]
    fn the_front_end_lets_slow_tls_peers_go_at_their_time() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("slow");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let tls = Arc::new(Tls::new(files(&dir, &leaf, None, ClientAuth::Off)).unwrap());
        let (tx, rx) = std::sync::mpsc::channel();
        let addr = super::super::frontend::serve("127.0.0.1:0", move |port| super::super::Ctx {
            name: Arc::new("m".into()),
            window: 4096,
            key: Arc::new(None),
            local_only: true,
            port,
            tx,
            loading: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            life: Arc::default(),
            times: short_times(),
            rt: crate::runtime::context::Context::new(),
            tls: Some(tls),
            conns: super::super::conns::unshared(),
        })
        .unwrap();
        slow_peers_are_let_go_at_their_time(addr, &ca);
        drop(rx);
    }

    /// A front end of `tls` with handshakes of 5 s (a test's own: no engine runs; `/health` is answered by the front end's handler).
    fn front_end(tls: Arc<Tls>) -> std::net::SocketAddr {
        let (tx, rx) = std::sync::mpsc::channel();
        std::mem::forget(rx);
        super::super::frontend::serve("127.0.0.1:0", move |port| super::super::Ctx {
            name: Arc::new("m".into()),
            window: 4096,
            key: Arc::new(None),
            local_only: true,
            port,
            tx,
            loading: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            life: Arc::default(),
            times: crate::server::Times { handshake: S(5), ..crate::server::Times::default() },
            rt: crate::runtime::context::Context::new(),
            tls: Some(tls),
            conns: super::super::conns::unshared(),
        })
        .unwrap()
    }

    /// A TCP connection to `to` sent from the address `from` (a socket bound to it before it connects: Unix), None where this computer has no such address to
    /// send from.
    #[cfg(unix)]
    pub(crate) fn connect_from(from: std::net::Ipv4Addr, to: std::net::SocketAddr) -> Option<std::net::TcpStream> {
        use std::os::fd::FromRawFd;
        extern "C" {
            fn socket(domain: i32, ty: i32, proto: i32) -> i32;
            fn bind(fd: i32, addr: *const u8, len: u32) -> i32;
            fn connect(fd: i32, addr: *const u8, len: u32) -> i32;
            fn close(fd: i32) -> i32;
        }
        let std::net::SocketAddr::V4(to) = to else { return None };
        // (a sockaddr_in: on Linux its family in two bytes; on macOS and the BSDs a length byte, then the family's)
        let sa = |ip: std::net::Ipv4Addr, port: u16| {
            let mut b = [0u8; 16];
            if cfg!(target_os = "linux") {
                b[..2].copy_from_slice(&2u16.to_ne_bytes());
            } else {
                b[0] = 16;
                b[1] = 2;
            }
            b[2..4].copy_from_slice(&port.to_be_bytes());
            b[4..8].copy_from_slice(&ip.octets());
            b
        };
        let (mine, theirs) = (sa(from, 0), sa(*to.ip(), to.port()));
        // SAFETY: a new socket (AF_INET, SOCK_STREAM), bound and connected with sockaddr_ins of 16 bytes on the stack; its descriptor is closed where either
        // fails, else owned by the TcpStream from then on.
        unsafe {
            let fd = socket(2, 1, 0);
            if fd < 0 {
                return None;
            }
            if bind(fd, mine.as_ptr(), 16) != 0 || connect(fd, theirs.as_ptr(), 16) != 0 {
                close(fd);
                return None;
            }
            Some(std::net::TcpStream::from_raw_fd(fd))
        }
    }

    #[cfg(not(unix))]
    pub(crate) fn connect_from(_from: std::net::Ipv4Addr, _to: std::net::SocketAddr) -> Option<std::net::TcpStream> {
        None
    }

    /// One address's stalled handshakes up to its bound: a further connection from it is let go at once, while another address's handshake is made and its
    /// request answered. (Where this computer has no second loopback address to send from, as macOS has not by default, that half is not run.)
    #[test]
    fn one_address_cannot_take_every_handshake_place() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("per-address");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let mut f = files(&dir, &leaf, None, ClientAuth::Off);
        f.per_address = 2;
        let tls = Arc::new(Tls::new(f).unwrap());
        let addr = front_end(tls.clone());
        let stalled: Vec<_> = (0..2).map(|_| std::net::TcpStream::connect(addr).unwrap()).collect();
        let t = Instant::now();
        while tls.handshakes().in_flight() < 2 {
            assert!(t.elapsed() < S(10), "the stalled handshakes were not taken in");
            std::thread::sleep(Duration::from_millis(5));
        }
        let mut third = std::net::TcpStream::connect(addr).unwrap();
        third.set_read_timeout(Some(S(30))).unwrap();
        let t = Instant::now();
        let _ = third.read_to_end(&mut Vec::new());
        assert!(t.elapsed() < S(3), "a third handshake from the address was let go at once, not at the handshake's time: {:?}", t.elapsed());
        assert!(https(addr, &client(&ca, None), "GET", "/health", "").is_err(), "nor is a real one from it taken");
        if let Some(other) = connect_from(std::net::Ipv4Addr::new(127, 0, 0, 2), addr) {
            let name = rustls::pki_types::ServerName::try_from("localhost").unwrap();
            let mut s = rustls::StreamOwned::new(rustls::ClientConnection::new(client(&ca, None), name).unwrap(), other);
            s.sock.set_read_timeout(Some(S(20))).unwrap();
            assert_eq!(ask(&mut s, "GET", "/health", "Host: localhost\r\n", "").unwrap().0, 200, "another address is served");
        } else if cfg!(target_os = "linux") {
            panic!("Linux has every 127.0.0.0/8 address to send from");
        }
        drop(stalled);
    }

    /// At the bound of all handshakes (here 2, with no bound of an address's, as for many addresses), the oldest stalled one gives way: it is let go at once, and
    /// the newcomer's handshake is made and its request answered.
    #[test]
    fn at_the_bound_of_handshakes_the_oldest_stalled_one_gives_way() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("global");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let mut tls = Tls::new(files(&dir, &leaf, None, ClientAuth::Off)).unwrap();
        tls.shakes = Handshakes::new(2, 0);
        let tls = Arc::new(tls);
        let addr = front_end(tls.clone());
        let mut oldest = std::net::TcpStream::connect(addr).unwrap();
        let t = Instant::now();
        while tls.handshakes().in_flight() < 1 {
            assert!(t.elapsed() < S(10));
            std::thread::sleep(Duration::from_millis(5));
        }
        let _second = std::net::TcpStream::connect(addr).unwrap();
        while tls.handshakes().in_flight() < 2 {
            assert!(t.elapsed() < S(10));
            std::thread::sleep(Duration::from_millis(5));
        }
        oldest.set_read_timeout(Some(S(30))).unwrap();
        let t = Instant::now();
        assert_eq!(https(addr, &client(&ca, None), "GET", "/health", "").unwrap().0, 200, "the newcomer is served");
        let _ = oldest.read_to_end(&mut Vec::new());
        assert!(t.elapsed() < S(3), "the oldest stalled handshake gave way at once, not at its time: {:?}", t.elapsed());
    }

    /// A request over HTTPS is answered by the real front end and handler, `/health`, `/ready` and `/metrics` with it on the one listener; the checks of the
    /// Host and the Origin are as they were (the server's own page is `https://` now); a client that trusts another authority refuses the server, and a
    /// plain request to the port is not answered.
    #[test]
    fn a_request_over_https_is_answered_and_the_checks_stay() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("https");
        let leaf = ca.leaf(&["localhost", "127.0.0.1"], 2020, 2099, false);
        let addr = serve_tls(Arc::new(Tls::new(files(&dir, &leaf, None, ClientAuth::Off)).unwrap()), Duration::ZERO);
        let c = client(&ca, None);
        let (code, text) = https(addr, &c, "POST", "/v1/completions", r#"{"prompt":"hi","max_tokens":3}"#).unwrap();
        assert!(code == 200 && text.contains("\"choices\"") && text.contains("X-Request-Id: "), "{text}");
        for path in ["/health", "/ready", "/metrics"] {
            let (code, text) = https(addr, &c, "GET", path, "").unwrap();
            assert_eq!(code, 200, "{path}: {text}");
        }
        assert!(https(addr, &c, "GET", "/metrics", "").unwrap().1.contains("glyd_requests_total"));
        // (the Host of a page that DNS points here is refused; the server's own page is its https:// origin, its http:// one is another's)
        let mut s = connect(addr, &c).unwrap();
        assert_eq!(ask(&mut s, "GET", "/v1/models", "Host: attacker.example\r\n", "").unwrap().0, 421);
        let port = addr.port();
        let mut s = connect(addr, &c).unwrap();
        let own = format!("Host: localhost:{port}\r\nOrigin: https://localhost:{port}\r\n");
        assert_eq!(ask(&mut s, "POST", "/v1/completions", &own, r#"{"prompt":"hi","max_tokens":1}"#).unwrap().0, 200);
        let mut s = connect(addr, &c).unwrap();
        let other = format!("Host: localhost:{port}\r\nOrigin: http://localhost:{port}\r\n");
        assert_eq!(ask(&mut s, "POST", "/v1/completions", &other, r#"{"prompt":"hi","max_tokens":1}"#).unwrap().0, 403);
        // (a client that trusts another authority: the server's chain is refused by the client)
        let e = connect(addr, &client(&Authority::new("Another CA"), None)).err().unwrap();
        assert!(e.to_string().contains("UnknownIssuer"), "{e}");
        // (plain HTTP to the port: no HTTP answer)
        let mut p = std::net::TcpStream::connect(addr).unwrap();
        p.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        p.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").unwrap();
        let mut out = Vec::new();
        let _ = p.read_to_end(&mut out);
        assert!(!String::from_utf8_lossy(&out).starts_with("HTTP/1.1"), "{}", String::from_utf8_lossy(&out));
    }

    /// `glyd connect --tls-ca FILE` (#586) finds a server over HTTPS where its certificate is the authority's for the address asked, and its lines say
    /// https and name the file to trust; without the file, or with another authority's, no server is found (nothing is weakened to find one).
    #[test]
    fn glyd_connect_finds_a_server_over_https_with_its_authority() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("connect");
        let leaf = ca.leaf(&["localhost", "127.0.0.1"], 2020, 2099, false);
        let addr = serve_tls(Arc::new(Tls::new(files(&dir, &leaf, None, ClientAuth::Off)).unwrap()), Duration::ZERO);
        let ca_file = dir.put("ca.pem", &ca.cert_pem);
        let ca_path = ca_file.to_string_lossy().into_owned();
        let cfg = crate::connect::tls_client(&ca_path).unwrap();
        let found = crate::connect::find_with("127.0.0.1", Some(addr.port()), None, Some((&ca_path, &cfg))).expect("found over https");
        assert_eq!((found.port, found.tls_ca.as_deref()), (addr.port(), Some(ca_path.as_str())));
        let lines = crate::connect::settings("openai", &found, false, true).unwrap();
        assert!(lines.contains(&format!("OPENAI_BASE_URL=https://127.0.0.1:{}/v1", addr.port())), "{lines}");
        let curl = crate::connect::settings("curl", &found, false, true).unwrap();
        assert!(curl.contains("curl -s --cacert ") && curl.contains("https://127.0.0.1:"), "{curl}");
        // (plain HTTP finds nothing there; nor does another authority, nor a name the certificate does not hold)
        assert_eq!(crate::connect::find("127.0.0.1", Some(addr.port()), None), None);
        let other = Authority::new("Another CA");
        let other_file = dir.put("other.pem", &other.cert_pem);
        let other_cfg = crate::connect::tls_client(&other_file.to_string_lossy()).unwrap();
        assert_eq!(crate::connect::find_with("127.0.0.1", Some(addr.port()), None, Some(("x", &other_cfg))), None);
        let bare = ca.leaf(&["example.test"], 2020, 2099, false);
        let addr2 = serve_tls(Arc::new(Tls::new(files(&Dir::new("connect-name"), &bare, None, ClientAuth::Off)).unwrap()), Duration::ZERO);
        assert_eq!(crate::connect::find_with("127.0.0.1", Some(addr2.port()), None, Some((&ca_path, &cfg))), None);
        // (a file with no certificate is refused in words)
        let empty = dir.put("empty.pem", "nothing here\n");
        assert!(crate::connect::tls_client(&empty.to_string_lossy()).unwrap_err().contains("no certificate"));
    }

    /// Client certificates required: a client with none is refused, and so is one whose certificate another authority signed; one the authority signed is
    /// served. Optional: a client with none is served, and a certificate it shows is checked all the same.
    #[test]
    fn under_required_client_certificates_a_client_without_one_is_refused() {
        let ca = Authority::new("Test CA");
        let clients = Authority::new("Clients CA");
        let stranger = Authority::new("Another CA");
        let dir = Dir::new("mtls");
        let leaf = ca.leaf(&["localhost"], 2020, 2099, false);
        let good = clients.leaf(&["client-a"], 2020, 2099, true);
        let bad = stranger.leaf(&["client-b"], 2020, 2099, true);
        let addr = serve_tls(Arc::new(Tls::new(files(&dir, &leaf, Some(&clients), ClientAuth::Required)).unwrap()), Duration::ZERO);
        refused(https(addr, &client(&ca, None), "GET", "/health", ""), &["CertificateRequired"]).unwrap();
        refused(https(addr, &client(&ca, Some(&bad)), "GET", "/health", ""), &["UnknownCA", "BadCertificate"]).unwrap();
        assert_eq!(https(addr, &client(&ca, Some(&good)), "GET", "/health", "").unwrap().0, 200);
        let (code, text) = https(addr, &client(&ca, Some(&good)), "POST", "/v1/completions", r#"{"prompt":"hi","max_tokens":2}"#).unwrap();
        assert!(code == 200 && text.contains("\"choices\""), "{text}");
        let dir = Dir::new("mtls-optional");
        let addr = serve_tls(Arc::new(Tls::new(files(&dir, &leaf, Some(&clients), ClientAuth::Optional)).unwrap()), Duration::ZERO);
        assert_eq!(https(addr, &client(&ca, None), "GET", "/health", "").unwrap().0, 200);
        assert_eq!(https(addr, &client(&ca, Some(&good)), "GET", "/health", "").unwrap().0, 200);
        refused(https(addr, &client(&ca, Some(&bad)), "GET", "/health", ""), &["UnknownCA", "BadCertificate"]).unwrap();
    }

    /// Whether a client's request was refused at the handshake: TLS's alert read back naming one of `alerts`, or a write or read of the request that fails
    /// because the server closed the connection after refusing it (in TLS 1.3 the client's side of the handshake ends before the server has checked its
    /// certificate, so the client may write its request before the alert comes, and whether it then sees the alert or the closed connection is which side
    /// moved first). Err says what was seen instead: an answer (served), or another error.
    pub(crate) fn refused(r: io::Result<(u16, String)>, alerts: &[&str]) -> Result<(), String> {
        let e = match r {
            Ok((code, text)) => return Err(format!("served, {code}: {text}")),
            Err(e) => e,
        };
        let said = e.to_string();
        let closed =
            matches!(e.kind(), io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset | io::ErrorKind::ConnectionAborted | io::ErrorKind::UnexpectedEof);
        if alerts.iter().any(|a| said.contains(a)) || closed {
            Ok(())
        } else {
            Err(format!("not a refusal: {said} ({:?})", e.kind()))
        }
    }

    /// The refusals the test above reads: an alert or a connection the server closed; an answer, or another error, is not one.
    #[test]
    fn a_refusal_is_an_alert_or_a_closed_connection_and_nothing_else() {
        let e = |k: io::ErrorKind, t: &str| Err(io::Error::new(k, t.to_string()));
        assert!(refused(e(io::ErrorKind::InvalidData, "received fatal alert: CertificateRequired"), &["CertificateRequired"]).is_ok());
        for k in [io::ErrorKind::BrokenPipe, io::ErrorKind::ConnectionReset, io::ErrorKind::ConnectionAborted, io::ErrorKind::UnexpectedEof] {
            assert!(refused(e(k, "closed"), &["CertificateRequired"]).is_ok(), "{k:?}");
        }
        assert!(refused(Ok((200, "{}".into())), &["CertificateRequired"]).unwrap_err().starts_with("served, 200"));
        assert!(refused(e(io::ErrorKind::InvalidData, "received fatal alert: HandshakeFailure"), &["CertificateRequired"]).is_err());
        assert!(refused(e(io::ErrorKind::TimedOut, "timed out"), &["CertificateRequired"]).is_err());
    }

    /// A certificate renewed while a reply streams: the stream goes on to its end on the certificate it began with, and a connection that comes after the
    /// reload gets the new one, with no restart.
    #[test]
    fn a_renewed_certificate_goes_to_new_connections_and_a_stream_in_flight_ends_whole() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("reload");
        let first = ca.leaf(&["localhost"], 2020, 2090, false);
        let tls = Arc::new(Tls::new(files(&dir, &first, None, ClientAuth::Off)).unwrap());
        let addr = serve_tls(tls.clone(), Duration::from_millis(40));
        let c = client(&ca, None);
        let mut a = connect(addr, &c).unwrap();
        let body = r#"{"prompt":"hi","max_tokens":30,"stream":true}"#;
        write!(
            a,
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        a.flush().unwrap();
        // (the stream has begun: its first token is here)
        let mut got = Vec::new();
        let mut buf = [0u8; 4096];
        while !String::from_utf8_lossy(&got).contains("data: {") {
            let n = a.read(&mut buf).unwrap();
            assert!(n > 0, "the stream ended before its first token");
            got.extend_from_slice(&buf[..n]);
        }
        assert!(!String::from_utf8_lossy(&got).contains("[DONE]"), "the stream is in flight at the renewal");
        let second = ca.leaf(&["localhost"], 2020, 2095, false);
        dir.put("cert.pem", &second.cert_pem);
        dir.put("key.pem", &second.key_pem);
        assert_eq!(tls.check(), Reload::Loaded);
        let mut b = connect(addr, &c).unwrap();
        assert_eq!(shown(&b), second.der, "a new connection gets the renewed certificate");
        assert_eq!(ask(&mut b, "GET", "/health", "Host: localhost\r\n", "").unwrap().0, 200);
        a.read_to_end(&mut got).unwrap();
        let text = String::from_utf8_lossy(&got);
        assert!(text.contains("data: [DONE]") && text.contains("\"finish_reason\":\"length\""), "the stream ended whole: {text}");
        assert_eq!(shown(&a), first.der, "the open connection kept its certificate");
    }

    /// An authority, and certificates it signs, made in the test (rcgen): no key is kept in the repository.
    pub(crate) struct Authority {
        pub cert_pem: String,
        issuer: rcgen::Issuer<'static, rcgen::KeyPair>,
    }

    /// A certificate and its key, as PEM.
    pub(crate) struct Leaf {
        pub cert_pem: String,
        pub key_pem: String,
        pub der: Vec<u8>,
    }

    /// DER as PEM: its base64 in lines of 64 between the label's BEGIN and END.
    pub(crate) fn pem(label: &str, der: &[u8]) -> String {
        const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut b64 = String::new();
        for c in der.chunks(3) {
            let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            for (k, shift) in [18, 12, 6, 0].into_iter().enumerate() {
                b64.push(if k <= c.len() { ABC[(n >> shift & 63) as usize] as char } else { '=' });
            }
        }
        let lines: Vec<&str> = b64.as_bytes().chunks(64).map(|l| std::str::from_utf8(l).unwrap()).collect();
        format!("-----BEGIN {label}-----\n{}\n-----END {label}-----\n", lines.join("\n"))
    }

    impl Authority {
        pub(crate) fn new(name: &str) -> Authority {
            use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, Issuer, KeyPair, KeyUsagePurpose};
            let key = KeyPair::generate().unwrap();
            let mut ca = CertificateParams::new(Vec::<String>::new()).unwrap();
            ca.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            ca.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::DigitalSignature, KeyUsagePurpose::CrlSign];
            ca.distinguished_name.push(DnType::CommonName, name);
            let cert_pem = pem("CERTIFICATE", ca.self_signed(&key).unwrap().der());
            Authority { cert_pem, issuer: Issuer::new(ca, key) }
        }

        /// A certificate for `names` (a server's: localhost and 127.0.0.1; a client's: its name), valid from `from` to `to` (years).
        pub(crate) fn leaf(&self, names: &[&str], from: i32, to: i32, client: bool) -> Leaf {
            use rcgen::{CertificateParams, ExtendedKeyUsagePurpose, KeyPair};
            let key = KeyPair::generate().unwrap();
            let mut p = CertificateParams::new(names.iter().map(|n| n.to_string()).collect::<Vec<_>>()).unwrap();
            p.not_before = rcgen::date_time_ymd(from, 1, 1);
            p.not_after = rcgen::date_time_ymd(to, 1, 1);
            p.extended_key_usages = vec![if client { ExtendedKeyUsagePurpose::ClientAuth } else { ExtendedKeyUsagePurpose::ServerAuth }];
            let c = p.signed_by(&key, &self.issuer).unwrap();
            Leaf { cert_pem: pem("CERTIFICATE", c.der()), key_pem: pem("PRIVATE KEY", &key.serialize_der()), der: c.der().to_vec() }
        }
    }

    /// A directory of the test's own, removed at its end: a name no other program can foresee (random), made new (a name that is there already is an
    /// error, not a directory to share), readable by this account alone.
    pub(crate) struct Dir(pub PathBuf);

    impl Dir {
        pub(crate) fn new(tag: &str) -> Dir {
            let d = std::env::temp_dir().join(format!("glyd-tls-{tag}-{}", crate::service::random_hex(16)));
            std::fs::create_dir(&d).unwrap();
            #[cfg(unix)]
            std::fs::set_permissions(&d, std::os::unix::fs::PermissionsExt::from_mode(0o700)).unwrap();
            Dir(d)
        }

        pub(crate) fn put(&self, name: &str, text: &str) -> PathBuf {
            let p = self.0.join(name);
            std::fs::write(&p, text).unwrap();
            p
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// The server's files of `leaf` in `dir`, with the client authority `ca` where one is given.
    pub(crate) fn files(dir: &Dir, leaf: &Leaf, ca: Option<&Authority>, auth: ClientAuth) -> Files {
        Files {
            cert: dir.put("cert.pem", &leaf.cert_pem),
            key: dir.put("key.pem", &leaf.key_pem),
            client_ca: ca.map(|a| dir.put("ca.pem", &a.cert_pem)),
            client_auth: auth,
            per_address: PER_ADDRESS,
        }
    }

    #[test]
    fn the_flags_make_the_files_or_say_what_is_missing() {
        let of = |pairs: &[(&str, &str)]| {
            let pairs: Vec<(String, String)> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            Files::of(&move |k| pairs.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
        };
        assert_eq!(of(&[]), Ok(None));
        assert_eq!(of(&[("tls-client-auth", "off")]), Ok(None));
        let f = of(&[("tls-cert", "c.pem"), ("tls-key", "k.pem")]).unwrap().unwrap();
        assert_eq!((f.cert, f.key, f.client_ca, f.client_auth), ("c.pem".into(), "k.pem".into(), None, ClientAuth::Off));
        // (an authority with no mode said: required)
        let f = of(&[("tls-cert", "c"), ("tls-key", "k"), ("tls-client-ca", "ca")]).unwrap().unwrap();
        assert_eq!(f.client_auth, ClientAuth::Required);
        let f = of(&[("tls-cert", "c"), ("tls-key", "k"), ("tls-client-ca", "ca"), ("tls-client-auth", "optional")]).unwrap().unwrap();
        assert_eq!(f.client_auth, ClientAuth::Optional);
        for (pairs, says) in [
            (&[("tls-cert", "c")][..], "--tls-cert needs --tls-key"),
            (&[("tls-key", "k")][..], "--tls-key needs --tls-cert"),
            (&[("tls-client-ca", "ca")][..], "need the server's own certificate"),
            (&[("tls-cert", "c"), ("tls-key", "k"), ("tls-client-auth", "required")][..], "needs --tls-client-ca"),
            (&[("tls-cert", "c"), ("tls-key", "k"), ("tls-client-auth", "maybe")][..], "off, optional or required"),
        ] {
            let e = of(pairs).unwrap_err();
            assert!(e.contains(says), "{pairs:?}: {e}");
        }
    }

    #[test]
    fn a_certificates_validity_is_read_from_its_der() {
        let ca = Authority::new("Test CA");
        let leaf = ca.leaf(&["localhost"], 2001, 2051, false);
        let (from, to) = validity(&leaf.der).unwrap();
        assert_eq!((when(from), when(to)), ("2001-01-01 00:00:00 UTC".to_string(), "2051-01-01 00:00:00 UTC".to_string()));
        // (a UTCTime's two-digit years: 50 to 99 are the 1900s)
        assert_eq!(time(0x17, b"991231235959Z"), Some(days_from_civil(1999, 12, 31) * 86_400 + 86_399));
        assert_eq!(time(0x17, b"490101000000Z"), Some(days_from_civil(2049, 1, 1) * 86_400));
        assert_eq!(time(0x18, b"20500101000000Z"), Some(days_from_civil(2050, 1, 1) * 86_400));
        for bad in [&b"2050010100000Z"[..], b"20500101000000", b"2050-1010000Z", b"20501301000000Z"] {
            assert_eq!(time(0x18, bad), None, "{}", String::from_utf8_lossy(bad));
        }
        assert_eq!(validity(b"\x30\x03\x02\x01\x00"), None);
        assert_eq!(validity(&leaf.der[..leaf.der.len() / 3]), None);
    }

    /// An expired certificate, one not valid yet, a key of another certificate and a file with no certificate are each refused at the start, in words
    /// that name the file and what is wrong; a good pair loads.
    #[test]
    fn a_certificate_that_cannot_be_served_is_refused_at_the_start() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("start");
        let good = ca.leaf(&["localhost"], 2020, 2099, false);
        let t = Tls::new(files(&dir, &good, None, ClientAuth::Off)).unwrap();
        assert_eq!((t.loads(), when(t.not_after())), (1, "2099-01-01 00:00:00 UTC".to_string()));
        let expired = ca.leaf(&["localhost"], 2010, 2020, false);
        let e = Tls::new(files(&dir, &expired, None, ClientAuth::Off)).err().unwrap();
        assert!(e.contains("expired at 2020-01-01 00:00:00 UTC: renew it") && e.contains("cert.pem"), "{e}");
        let early = ca.leaf(&["localhost"], 2090, 2099, false);
        let e = Tls::new(files(&dir, &early, None, ClientAuth::Off)).err().unwrap();
        assert!(e.contains("not valid until 2090-01-01"), "{e}");
        let other = ca.leaf(&["localhost"], 2020, 2099, false);
        let mut f = files(&dir, &good, None, ClientAuth::Off);
        f.key = dir.put("other-key.pem", &other.key_pem);
        let e = Tls::new(f).err().unwrap();
        assert!(e.contains("is not the private key of the certificate"), "{e}");
        let mut f = files(&dir, &good, None, ClientAuth::Off);
        f.cert = dir.put("empty.pem", "nothing here\n");
        let e = Tls::new(f).err().unwrap();
        assert!(e.contains("no certificate in it"), "{e}");
        let mut f = files(&dir, &good, None, ClientAuth::Off);
        f.key = dir.put("no-key.pem", &good.cert_pem);
        let e = Tls::new(f).err().unwrap();
        assert!(e.contains("no private key in it"), "{e}");
        let mut f = files(&dir, &good, Some(&ca), ClientAuth::Required);
        f.client_ca = Some(dir.put("no-ca.pem", "\n"));
        let e = Tls::new(f).err().unwrap();
        assert!(e.contains("--tls-client-ca") && e.contains("no certificate in it"), "{e}");
        let mut f = files(&dir, &good, None, ClientAuth::Off);
        f.cert = dir.0.join("absent.pem");
        let e = Tls::new(f).err().unwrap();
        assert!(e.starts_with("--tls-cert ") && e.contains("absent.pem"), "{e}");
    }

    /// A look at the files loads them again only where what they hold changed; files that do not make a config leave the one in use, and are not tried
    /// again until they change once more.
    #[test]
    fn renewed_files_are_loaded_and_bad_ones_leave_the_certificate_in_use() {
        let ca = Authority::new("Test CA");
        let dir = Dir::new("renew");
        let first = ca.leaf(&["localhost"], 2020, 2090, false);
        let t = Tls::new(files(&dir, &first, None, ClientAuth::Off)).unwrap();
        let before = t.config();
        assert_eq!(t.check(), Reload::Same);
        assert!(Arc::ptr_eq(&before, &t.config()));
        // (the certificate is written and the key not yet: kept, and not tried again while nothing changes)
        let second = ca.leaf(&["localhost"], 2020, 2095, false);
        dir.put("cert.pem", &second.cert_pem);
        assert!(matches!(t.check(), Reload::Kept(why) if why.contains("is not the private key")));
        assert_eq!(t.check(), Reload::Same);
        assert!(Arc::ptr_eq(&before, &t.config()));
        dir.put("key.pem", &second.key_pem);
        assert_eq!(t.check(), Reload::Loaded);
        assert!(!Arc::ptr_eq(&before, &t.config()));
        assert_eq!((t.loads(), when(t.not_after())), (2, "2095-01-01 00:00:00 UTC".to_string()));
        // (SIGHUP's reload loads whatever the files hold)
        assert_eq!(t.reload(), Reload::Loaded);
        assert_eq!(t.loads(), 3);
        let expired = ca.leaf(&["localhost"], 2010, 2020, false);
        dir.put("cert.pem", &expired.cert_pem);
        dir.put("key.pem", &expired.key_pem);
        assert!(matches!(t.check(), Reload::Kept(why) if why.contains("expired")));
        assert_eq!(when(t.not_after()), "2095-01-01 00:00:00 UTC");
    }
}
