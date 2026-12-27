//! A listener's bounds on connections, each with a share for one client address (#1114 for `glyd serve`, #1115 for `glyd service`): the connections
//! open at once (sized at the start from the process's open-file limit, which is raised to its hard limit where it may be), the connections of one address,
//! and the bytes of request bodies one address may hold while they are read. Where the listener is full, the kept connection that has waited longest for its
//! next request gives way to the one that comes; where an address has its share, its next connection is refused 503 while other addresses are served. A
//! share of 0 is none: for a proxy or load balancer that is every client's one address.
//!
//! One client address is an IPv4 address, or an IPv6 prefix (a /64 by default, `--ipv6-share-prefix`): one IPv6 client is normally given a whole /64, and
//! would take a fresh share with each of its addresses. An IPv4 address mapped into IPv6 (`::ffff:a.b.c.d`) is its IPv4 address. The TLS handshakes' share
//! (`tls::Handshakes`) keys its addresses the same way (`address_of`).
//!
//! A request `glyd service` passes on comes from this computer's own address; where it carries the caller the service verified, signed with this account's
//! secret (`service::caller_check`, #1130), its connection and its body are counted in that caller's share (`Slot::rekey`), not in the service's address's.

use std::collections::{BTreeMap, HashMap};
use std::net::IpAddr;
use std::sync::{Arc, Mutex};

/// The connections a listener holds at once where the open-file limit allows more.
pub const MAX_OPEN: usize = super::MAX_OPEN;

/// The files the process keeps for itself under its open-file limit (the model's files, the logs, the service's children): the connections are sized from
/// what is left.
pub const KEPT_FILES: u64 = 256;

/// The bounds of a listener.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// The connections open at once.
    pub open: usize,
    /// The connections of one address (0: no share).
    pub per_address: usize,
    /// The bytes of request bodies one address may hold at once while they are read (0: no share).
    pub body_per_address: usize,
}

/// The connections one address may hold where the operator says no other number: a quarter of the listener's, at least 16. Clients behind one NAT open a
/// few connections each; a proxy or load balancer that is every client's one address is given `--max-connections-per-address 0`.
pub fn default_per_address(open: usize) -> usize {
    (open / 4).max(16)
}

/// The bytes of request bodies one address may hold at once where the operator says no other number: a quarter of the server's 1 GiB.
pub const BODY_PER_ADDRESS: usize = 256 << 20;

/// What the server holds of requests at once, in bytes, whatever the addresses (#1156): each body's bytes as they arrive (the front end), and what a request
/// holds beside its body that is counted (`Conns::hold`: its parsed form, what a platform's request makes of it, an embedding's answer). The shares of the
/// addresses add up with their number; this does not. Past it a request is refused 503 (`bodies`) until others end.
pub const BODIES_BYTES: usize = 1 << 30;

/// The server's whole of `BODIES_BYTES`, a permit a byte.
pub static BODIES: std::sync::LazyLock<Arc<tokio::sync::Semaphore>> = std::sync::LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(BODIES_BYTES)));

/// Why `Conns::hold_or` found no room.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoRoom {
    /// The address's share of bodies (`--max-body-bytes-per-address`).
    Address,
    /// The server's whole (`BODIES_BYTES`).
    Server,
}

impl NoRoom {
    /// The refusal's reason in `glyd_requests_refused_total`.
    pub fn reason(self) -> &'static str {
        match self {
            NoRoom::Address => "address_bodies",
            NoRoom::Server => "bodies",
        }
    }
}

/// The connections a listener holds where its open-file limit is `files`: what is left after `KEPT_FILES`, at most `most` (and at least 16).
pub fn open_of(files: u64, most: usize) -> usize {
    (files.saturating_sub(KEPT_FILES) as usize).clamp(16, most.max(16))
}

/// The process's open-file limit, raised to its hard limit where the soft one is lower (once; a later call reads it again): (the limit now, the one it was).
/// None where the system has no such limit (Windows).
pub fn files_limit() -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Rlimit {
            cur: u64,
            max: u64,
        }
        extern "C" {
            fn getrlimit(resource: i32, rlim: *mut Rlimit) -> i32;
            fn setrlimit(resource: i32, rlim: *const Rlimit) -> i32;
        }
        // (RLIMIT_NOFILE: 7 on Linux, 8 on macOS and the BSDs)
        const NOFILE: i32 = if cfg!(target_os = "linux") { 7 } else { 8 };
        // (no limit: RLIM_INFINITY, all ones)
        let mut r = Rlimit { cur: 0, max: 0 };
        // SAFETY: getrlimit and setrlimit read and write the struct, which has the layout of rlimit (two 64-bit values) on the 64-bit Unixes this builds for.
        unsafe {
            if getrlimit(NOFILE, &mut r) != 0 {
                return None;
            }
            let was = r.cur;
            // (macOS refuses a soft limit past OPEN_MAX, 10,240, whatever the hard one says)
            let want = if cfg!(target_os = "macos") { r.max.min(10_240) } else { r.max };
            if r.cur < want {
                let raised = Rlimit { cur: want, max: r.max };
                if setrlimit(NOFILE, &raised) == 0 {
                    r.cur = want;
                }
            }
            Some((r.cur, was))
        }
    }
    #[cfg(not(unix))]
    None
}

/// The IPv6 prefix that is one client address for the shares (`--ipv6-share-prefix`): a /64 where the operator says no other.
static V6_PREFIX: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(64);

/// The IPv6 prefix of one client address where the operator says no other: the /64 a client is normally given.
pub const V6_PREFIX_DEFAULT: u8 = 64;

/// The operator's IPv6 prefix of one client address (1 to 128 bits; a /56 or a /48 counts a site as one client).
pub fn set_v6_prefix(bits: u8) {
    V6_PREFIX.store(bits.clamp(1, 128), std::sync::atomic::Ordering::Relaxed);
}

/// `ip` as one client address with an IPv6 prefix of `bits`: an IPv4 address as it is, an IPv4 address mapped into IPv6 as that IPv4 address, another
/// IPv6 address cut to its first `bits` bits.
pub fn key_of(ip: IpAddr, bits: u8) -> IpAddr {
    match ip {
        IpAddr::V4(_) => ip,
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => {
                let bits = u32::from(bits.clamp(1, 128));
                let mask = u128::MAX << (128 - bits);
                IpAddr::V6((u128::from(v6) & mask).into())
            }
        },
    }
}

/// `ip` as the shares count it: `key_of` with the operator's prefix.
pub fn address_of(ip: IpAddr) -> IpAddr {
    key_of(ip, V6_PREFIX.load(std::sync::atomic::Ordering::Relaxed))
}

/// The operator's shares (`--max-connections-per-address`, `--max-body-bytes-per-address`), None where not given (the defaults).
static SHARES: Mutex<(Option<usize>, Option<usize>)> = Mutex::new((None, None));

/// The operator's shares for the listeners started from now on.
pub fn set_shares(per_address: Option<usize>, body_per_address: Option<usize>) {
    *SHARES.lock().unwrap_or_else(|e| e.into_inner()) = (per_address, body_per_address);
}

/// The connections the process's listeners hold, as `process_limits` sized them (None: none sized yet).
static OPEN_SIZED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// The connections a listener of this process holds: what `process_limits` sized, else `MAX_OPEN`.
pub fn process_open() -> usize {
    OPEN_SIZED.get().copied().unwrap_or(MAX_OPEN)
}

/// The bounds of a listener of this process: its connections sized from the open-file limit (raised to the hard limit where it may be), at most `most`,
/// and the operator's shares, else the defaults. The first call says them on the standard error, once, with `who` first.
pub fn process_limits(most: usize, who: &str) -> Limits {
    let files = files_limit();
    let open = files.map_or(most, |(now, _)| open_of(now, most));
    let _ = OPEN_SIZED.set(open);
    with_shares(open, files, who, true)
}

/// The connections `glyd service` answers at once, each on a thread of its own, where the open-file limit allows them.
pub const SERVICE_MOST: usize = 1024;

/// The bounds of `glyd service`'s listener: its connections, each on a thread and holding two files while it is passed to a model's server (its client's
/// socket and the server's), sized from the open-file limit (raised to the hard limit where it may be), at most `SERVICE_MOST`; and the operator's share of
/// one address, else a quarter. Said on the standard error with `who` first.
pub fn service_limits(who: &str) -> Limits {
    let files = files_limit();
    let open = files.map_or(SERVICE_MOST, |(now, _)| service_open_of(now));
    // (the service holds no budget of bodies of its own: each is read on its connection's thread, within --max-body-bytes)
    with_shares(open, files, who, false)
}

/// The connections the service answers at once where its open-file limit is `files`: half of what is left after `KEPT_FILES` (two files a connection), at
/// most `SERVICE_MOST`, at least 16.
pub fn service_open_of(files: u64) -> usize {
    ((files.saturating_sub(KEPT_FILES) / 2) as usize).clamp(16, SERVICE_MOST)
}

/// `open` connections with the operator's shares, else the defaults (a share of the bodies where `bodies`), said once.
fn with_shares(open: usize, files: Option<(u64, u64)>, who: &str, bodies: bool) -> Limits {
    let (per, body) = *SHARES.lock().unwrap_or_else(|e| e.into_inner());
    let limits = Limits {
        open,
        per_address: per.unwrap_or_else(|| default_per_address(open)),
        body_per_address: if bodies { body.unwrap_or(BODY_PER_ADDRESS) } else { 0 },
    };
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        if !crate::ui::brief() {
            eprintln!("{who}: {}", limits_words(&limits, files));
        }
    });
    limits
}

/// The bounds in words, for the start: the connections and where their number comes from, and the shares of one address.
pub fn limits_words(l: &Limits, files: Option<(u64, u64)>) -> String {
    let from = match files {
        Some((now, was)) if now > was => format!(" (from the open-file limit, raised from {was} to {now})"),
        Some((now, _)) => format!(" (from the open-file limit, {now})"),
        None => String::new(),
    };
    let per = if l.per_address == 0 { "no share for one address".to_string() } else { format!("{} from one address", l.per_address) };
    let body = if l.body_per_address == 0 {
        "no share of the request bodies".to_string()
    } else {
        format!("{} MiB of request bodies from one address", l.body_per_address >> 20)
    };
    let v6 = V6_PREFIX.load(std::sync::atomic::Ordering::Relaxed);
    format!("connections: up to {} at once{from}, {per} (--max-connections-per-address), {body} (--max-body-bytes-per-address), an IPv6 /{v6} one address (--ipv6-share-prefix)", l.open)
}

/// The connections of the process's listeners (`process`), once sized.
static PROCESS: std::sync::OnceLock<Arc<Conns>> = std::sync::OnceLock::new();

/// The connections of the process's listeners, held to one bound and one share for all (the open files are the process's): sized at the first call.
pub fn process() -> Arc<Conns> {
    PROCESS.get_or_init(|| Conns::new(process_limits(MAX_OPEN, "glyd"))).clone()
}

/// The client addresses that hold a connection of the process's listeners now (0 before any listener): `glyd_client_addresses`, which shows the requests
/// `glyd service` passes on counted for each caller (#1130) and not as one.
pub fn process_addresses() -> usize {
    PROCESS.get().map_or(0, |c| c.state().by_address.len())
}

/// `glyd service`'s caller lines (#1130) a model's server was sent: read (a caller verified), and not read (a line from another address, without the
/// secret, stale, doubled or for another request): `glyd_caller_lines_total{outcome}`.
pub static CALLER_LINES: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// A listener's connections bounded only by `MAX_OPEN`, with no share of an address's: a test's own listener.
#[cfg(test)]
pub fn unshared() -> Arc<Conns> {
    Conns::new(Limits { open: MAX_OPEN, per_address: 0, body_per_address: 0 })
}

/// The longest a newcomer waits, where the listener is full, for the kept connection told to give way to close; the same bound after which a connection
/// told to give way is closed by its listener whatever it is doing (`Tell::closed_after`).
pub const GIVE_WAY: std::time::Duration = std::time::Duration::from_secs(1);

/// A connection's word to give way: set once, under the listeners' lock, and never taken back.
#[derive(Default)]
pub struct Tell {
    told: std::sync::atomic::AtomicBool,
    wake: tokio::sync::Notify,
}

impl Tell {
    /// Whether the connection was told to give way.
    pub fn told(&self) -> bool {
        self.told.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn tell(&self) {
        self.told.store(true, std::sync::atomic::Ordering::SeqCst);
        self.wake.notify_waiters();
    }

    /// Waits until the connection is told to give way (at once where it was).
    pub async fn wait(&self) {
        loop {
            let woken = self.wake.notified();
            tokio::pin!(woken);
            // (registered before the look, so that a word given between the two wakes it)
            woken.as_mut().enable();
            if self.told() {
                return;
            }
            woken.await;
        }
    }

    /// Waits until `GIVE_WAY` has passed since the connection was told to give way: where the connection has not closed by then, its listener closes it
    /// (the connection's task is ended, and its socket with it).
    pub async fn closed_after(&self) {
        self.wait().await;
        tokio::time::sleep(GIVE_WAY).await;
    }
}

/// The connections of one listener now, by address, and the kept connections that wait for their next request, oldest first.
#[derive(Default)]
struct State {
    /// The connections that hold a place: those told to give way count until they have closed.
    open: usize,
    by_address: HashMap<IpAddr, usize>,
    body_by_address: HashMap<IpAddr, usize>,
    /// The waiting connections in the order they began to wait: the word of each.
    idle: BTreeMap<u64, Arc<Tell>>,
    next: u64,
    /// The connections told to give way that have not closed yet, and the newcomers that wait for a place: one is told for each that waits.
    told_open: usize,
    waiters: usize,
}

/// A listener's connections, held to its `Limits`.
pub struct Conns {
    limits: Limits,
    state: Mutex<State>,
    /// Woken when a place is given back.
    freed: tokio::sync::Notify,
}

/// Why a connection was not taken.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refused {
    /// Its address holds its share of the connections.
    Address,
    /// The listener is full and no kept connection gave way in time.
    Full,
}

impl Refused {
    /// The words of the 503 it is answered with.
    pub fn words(self) -> &'static str {
        match self {
            Refused::Address => "too many connections from this address: close one, or try again",
            Refused::Full => "too many connections",
        }
    }

    /// The reason the metrics count it under.
    pub fn reason(self) -> &'static str {
        match self {
            Refused::Address => "address",
            Refused::Full => "connections",
        }
    }
}

impl Conns {
    pub fn new(limits: Limits) -> Arc<Conns> {
        Arc::new(Conns { limits, state: Mutex::new(State::default()), freed: tokio::sync::Notify::new() })
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The connections that hold a place now (those told to give way among them, until they have closed).
    pub fn open(&self) -> usize {
        self.state().open
    }

    /// The connections open now from `peer`'s address (`address_of`).
    pub fn of(&self, peer: IpAddr) -> usize {
        self.state().by_address.get(&address_of(peer)).copied().unwrap_or(0)
    }

    /// The kept connections that wait for their next request now.
    pub fn waiting(&self) -> usize {
        self.state().idle.len()
    }

    /// The bytes of request bodies `peer`'s address holds now.
    pub fn bodies_of(&self, peer: IpAddr) -> usize {
        self.state().body_by_address.get(&address_of(peer)).copied().unwrap_or(0)
    }

    /// A place for a connection from `peer` where there is one now (None: an address unknown, counted with the rest but held to no share). Err(Full) where
    /// the listener is full: `admit_within` makes room.
    pub fn admit(self: &Arc<Self>, peer: Option<IpAddr>) -> Result<Slot, Refused> {
        let mut s = self.state();
        self.take(&mut s, peer.map(address_of))
    }

    fn take(self: &Arc<Self>, s: &mut State, key: Option<IpAddr>) -> Result<Slot, Refused> {
        if let Some(k) = key {
            if self.limits.per_address > 0 && s.by_address.get(&k).copied().unwrap_or(0) >= self.limits.per_address {
                return Err(Refused::Address);
            }
        }
        if s.open >= self.limits.open {
            return Err(Refused::Full);
        }
        s.open += 1;
        if let Some(k) = key {
            *s.by_address.entry(k).or_insert(0) += 1;
        }
        Ok(Slot { conns: self.clone(), key, body: 0, tell: Arc::default() })
    }

    /// `admit`, and where the listener is full, the kept connection that has waited longest for its next request is told to give way and this one waits
    /// up to `within` for a place. The connection told keeps its place until it has closed, so that the connections open never pass the bound.
    pub async fn admit_within(self: &Arc<Self>, peer: Option<IpAddr>, within: std::time::Duration) -> Result<Slot, Refused> {
        let key = peer.map(address_of);
        let end = tokio::time::Instant::now() + within;
        {
            let mut s = self.state();
            match self.take(&mut s, key) {
                Err(Refused::Full) => {}
                r => return r,
            }
            // (nothing waits to give way and nothing is closing: refused at once)
            if s.idle.is_empty() && s.told_open == 0 {
                return Err(Refused::Full);
            }
            s.waiters += 1;
        }
        let _waiting = Waiting(self);
        loop {
            let freed = self.freed.notified();
            tokio::pin!(freed);
            freed.as_mut().enable();
            {
                let mut s = self.state();
                match self.take(&mut s, key) {
                    Err(Refused::Full) => {}
                    r => return r,
                }
                // (one told for each newcomer that waits: a connection told and not yet closed is one newcomer's place to come)
                if s.told_open < s.waiters {
                    let oldest = s.idle.keys().next().copied();
                    match oldest.and_then(|k| s.idle.remove(&k)) {
                        Some(t) => {
                            t.tell();
                            s.told_open += 1;
                        }
                        None if s.told_open == 0 => return Err(Refused::Full),
                        None => {}
                    }
                }
            }
            if tokio::time::timeout_at(end, freed).await.is_err() {
                return Err(Refused::Full);
            }
        }
    }
}

/// A newcomer waiting for a place (`Conns::admit_within`), counted while it waits.
struct Waiting<'a>(&'a Conns);

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        let mut s = self.0.state();
        s.waiters = s.waiters.saturating_sub(1);
    }
}

/// A connection's place, given back when it goes.
pub struct Slot {
    conns: Arc<Conns>,
    /// Its address as the shares count it (`address_of`).
    key: Option<IpAddr>,
    /// The bytes of request bodies this connection holds of its address's share.
    body: usize,
    tell: Arc<Tell>,
}

/// A kept connection waiting for its next request, registered to give way where the listener is full (`Conns::admit_within`).
pub struct Idle<'a> {
    slot: &'a Slot,
    key: u64,
}

impl Slot {
    /// The word to give way this connection is told: its listener closes it `GIVE_WAY` after (`Tell::closed_after`).
    pub fn tell(&self) -> Arc<Tell> {
        self.tell.clone()
    }

    /// Whether this connection was told to give way: it closes (its client opens its next one).
    pub fn told(&self) -> bool {
        self.tell.told()
    }

    /// The connection waits for its next request: where the listener is full, the oldest of these is told to give way (`Idle::told`).
    pub fn idle(&self) -> Idle<'_> {
        let mut s = self.conns.state();
        let key = s.next;
        s.next += 1;
        s.idle.insert(key, self.tell.clone());
        Idle { slot: self, key }
    }

    /// The connection's request is from `caller` (`address_of`), where it is another client than the one the connection was counted as: the request
    /// `glyd service` passes on for a caller it has verified (#1130) is counted as that caller's, and the next request of the connection as its own again.
    /// Its place moves to `caller`'s share, Err(Address) where that share is full (the place stays where it was). Called between requests, when the
    /// connection holds none of the bodies' share.
    pub fn rekey(&mut self, caller: Option<IpAddr>) -> Result<(), Refused> {
        let key = caller.map(address_of);
        if key == self.key {
            return Ok(());
        }
        self.release_body();
        let mut s = self.conns.state();
        if let Some(k) = key {
            if self.conns.limits.per_address > 0 && s.by_address.get(&k).copied().unwrap_or(0) >= self.conns.limits.per_address {
                return Err(Refused::Address);
            }
            *s.by_address.entry(k).or_insert(0) += 1;
        }
        if let Some(old) = self.key {
            if let Some(n) = s.by_address.get_mut(&old) {
                *n -= 1;
                if *n == 0 {
                    s.by_address.remove(&old);
                }
            }
        }
        self.key = key;
        Ok(())
    }

    /// `n` more bytes of a request's body held, where its address's share has room for them: false where it has not (the request is refused).
    pub fn hold_body(&mut self, n: usize) -> bool {
        let share = self.conns.limits.body_per_address;
        let Some(k) = self.key.filter(|_| share > 0) else { return true };
        let mut s = self.conns.state();
        let held = s.body_by_address.entry(k).or_insert(0);
        if *held + n > share {
            return false;
        }
        *held += n;
        self.body += n;
        true
    }

    /// The bodies this connection held given back (its request's answer has ended).
    /// The bytes of the body this connection has counted (`hold_body`), with `whole` (what they took of the server's whole), handed to the request that
    /// owns the body now: given back when that value is dropped, and this connection counts none of them from here.
    pub fn body_held(&mut self, whole: Option<tokio::sync::OwnedSemaphorePermit>) -> Option<Held> {
        if self.body == 0 && whole.is_none() {
            return None;
        }
        let n = std::mem::take(&mut self.body);
        // (the key only where the address's share counted these bytes: `hold_body` counted none without a share)
        let key = self.key.filter(|_| n > 0 && self.conns.limits.body_per_address > 0);
        Some(Held { conns: self.conns.clone(), key, n, whole })
    }

    pub fn release_body(&mut self) {
        if self.body == 0 {
            return;
        }
        if let Some(k) = self.key {
            let mut s = self.conns.state();
            if let Some(h) = s.body_by_address.get_mut(&k) {
                *h = h.saturating_sub(self.body);
                if *h == 0 {
                    s.body_by_address.remove(&k);
                }
            }
        }
        self.body = 0;
    }
}

/// Bytes a request holds besides its body as it comes (what its handler makes of it while it is answered: its parsed form, the requests made of it),
/// counted in its address's share of bodies with them (`Conns::hold`), given back when it is dropped.
pub struct Held {
    conns: Arc<Conns>,
    key: Option<IpAddr>,
    n: usize,
    /// The bytes taken from the server's whole (`BODIES`), given back with the share.
    whole: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl Conns {
    /// `n` bytes held for a request from `peer` beside its body, where its address's share of bodies (`--max-body-bytes-per-address`) has room for them
    /// and the server's whole (`BODIES`) too: None where either has not. The address's share is not counted where there is none.
    pub fn hold(self: &Arc<Self>, peer: Option<IpAddr>, n: usize) -> Option<Held> {
        self.hold_or(peer, n).ok()
    }

    /// `hold`, and where there is no room, which bound has none.
    pub fn hold_or(self: &Arc<Self>, peer: Option<IpAddr>, n: usize) -> Result<Held, NoRoom> {
        let whole = match u32::try_from(n) {
            Ok(0) => None,
            Ok(k) => Some(BODIES.clone().try_acquire_many_owned(k).map_err(|_| NoRoom::Server)?),
            Err(_) => return Err(NoRoom::Server),
        };
        let share = self.limits.body_per_address;
        let key = peer.map(address_of).filter(|_| share > 0);
        if let Some(k) = key {
            let mut s = self.state();
            let held = s.body_by_address.entry(k).or_insert(0);
            if held.saturating_add(n) > share {
                return Err(NoRoom::Address);
            }
            *held += n;
        }
        Ok(Held { conns: self.clone(), key, n, whole })
    }
}

impl Held {
    /// The bytes counted, made `n` where that is fewer (what was counted at most, before the bytes were made, brought down to what they came to).
    pub fn shrink(&mut self, n: usize) {
        if n >= self.n {
            return;
        }
        if let Some(p) = self.whole.as_mut() {
            drop(p.split(self.n - n));
        }
        if let Some(k) = self.key {
            let mut s = self.conns.state();
            if let Some(h) = s.body_by_address.get_mut(&k) {
                *h = h.saturating_sub(self.n - n);
            }
        }
        self.n = n;
    }

    /// `n` more bytes under the same count, where there is room for them (what comes in pieces, each counted as it arrives).
    pub fn grow(&mut self, n: usize) -> Result<(), NoRoom> {
        let conns = self.conns.clone();
        let mut more = conns.hold_or(self.key, n)?;
        match (self.whole.as_mut(), more.whole.take()) {
            (Some(all), Some(p)) => all.merge(p),
            (None, p) => self.whole = p,
            _ => {}
        }
        // (its count is this one's from here: nothing is given back where it is dropped)
        self.n += more.n;
        more.key = None;
        Ok(())
    }

    /// The bytes counted now.
    pub fn bytes(&self) -> usize {
        self.n
    }

    /// The bytes of the server's whole (`BODIES`) this holds now.
    pub fn server_bytes(&self) -> usize {
        self.whole.as_ref().map_or(0, |p| p.num_permits())
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        let Some(k) = self.key else { return };
        let mut s = self.conns.state();
        if let Some(h) = s.body_by_address.get_mut(&k) {
            *h = h.saturating_sub(self.n);
            if *h == 0 {
                s.body_by_address.remove(&k);
            }
        }
    }
}

impl Idle<'_> {
    /// Waits until the connection is told to give way.
    pub async fn told(&self) {
        self.slot.tell.wait().await
    }

    /// The wait ends: true where the connection was told to give way meanwhile, even where its next request came in the same moment (the word and the
    /// wait's end are each taken under the listener's lock, so that a connection told never goes on to a request).
    pub fn leave(self) -> bool {
        let (slot, key) = (self.slot, self.key);
        std::mem::forget(self);
        let gone = slot.conns.state().idle.remove(&key).is_none();
        gone || slot.told()
    }
}

impl Drop for Idle<'_> {
    fn drop(&mut self) {
        self.slot.conns.state().idle.remove(&self.key);
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.release_body();
        {
            let mut s = self.conns.state();
            s.open = s.open.saturating_sub(1);
            if self.tell.told() {
                s.told_open = s.told_open.saturating_sub(1);
            }
            if let Some(k) = self.key {
                if let Some(n) = s.by_address.get_mut(&k) {
                    *n -= 1;
                    if *n == 0 {
                        s.by_address.remove(&k);
                    }
                }
            }
        }
        self.conns.freed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn ip(s: &str) -> Option<IpAddr> {
        Some(s.parse().unwrap())
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap()
    }

    /// One address takes its share and no more while another is served; the places come back when the connections go; a share of 0 is none.
    #[test]
    fn an_address_has_its_share() {
        let c = Conns::new(Limits { open: 4, per_address: 2, body_per_address: 0 });
        let a1 = c.admit(ip("10.0.0.1")).unwrap();
        let a2 = c.admit(ip("10.0.0.1")).unwrap();
        assert_eq!(c.admit(ip("10.0.0.1")).err(), Some(Refused::Address));
        let b1 = c.admit(ip("10.0.0.2")).unwrap();
        let b2 = c.admit(ip("10.0.0.2")).unwrap();
        assert_eq!((c.open(), c.of(ip("10.0.0.1").unwrap())), (4, 2));
        assert_eq!(c.admit(ip("10.0.0.3")).err(), Some(Refused::Full));
        drop((a1, a2, b1, b2));
        assert_eq!(c.open(), 0);
        let open = Conns::new(Limits { open: 3, per_address: 0, body_per_address: 0 });
        let all: Vec<_> = (0..3).map(|_| open.admit(ip("10.0.0.9")).unwrap()).collect();
        assert_eq!((open.open(), all.len()), (3, 3));
    }

    /// At the bound, the kept connection that has waited longest is told to give way, keeps its place until it has closed (the open never pass the bound),
    /// and the newcomer takes the place then; with none waiting, or none closing in time, the newcomer is refused.
    #[test]
    fn at_the_bound_the_oldest_idle_gives_way_and_keeps_its_place_until_it_closes() {
        let c = Conns::new(Limits { open: 2, per_address: 0, body_per_address: 0 });
        let old = c.admit(ip("10.0.0.1")).unwrap();
        let young = c.admit(ip("10.0.0.2")).unwrap();
        let rt = rt();
        // (none waits: refused at once)
        assert_eq!(rt.block_on(c.admit_within(ip("10.0.0.3"), Duration::from_secs(5))).err(), Some(Refused::Full));
        let (i_old, i_young) = (old.idle(), young.idle());
        // (told, it does not close in time: the newcomer is refused, the place still the told one's)
        assert_eq!(rt.block_on(c.admit_within(ip("10.0.0.3"), Duration::from_millis(50))).err(), Some(Refused::Full));
        assert!(old.told() && !young.told(), "the oldest is told");
        assert_eq!(c.open(), 2, "the told one holds its place until it closes");
        // (it closes while the next newcomer waits: that one takes its place)
        let (tx, rx) = std::sync::mpsc::channel();
        let c2 = c.clone();
        let waiter = std::thread::spawn(move || {
            let r = rt.block_on(c2.admit_within(ip("10.0.0.3"), Duration::from_secs(10)));
            tx.send(()).unwrap();
            r
        });
        assert!(i_old.leave(), "the wait ends told");
        drop(old);
        rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let new = waiter.join().unwrap().unwrap();
        assert_eq!(c.open(), 2);
        assert!(!i_young.leave(), "the young one was not told");
        drop((young, new));
    }

    /// A connection's wait that ends as its next request comes, in the moment it is told to give way, ends told: it does not go on to the request.
    #[test]
    fn a_wait_that_ends_as_the_word_comes_ends_told() {
        let c = Conns::new(Limits { open: 1, per_address: 0, body_per_address: 0 });
        let s = c.admit(ip("10.0.0.1")).unwrap();
        let wait = s.idle();
        let rt = rt();
        assert!(rt.block_on(c.admit_within(ip("10.0.0.2"), Duration::from_millis(10))).is_err());
        assert!(wait.leave());
        assert!(s.told());
    }

    /// A connection told to give way that does not close is ended by its listener `GIVE_WAY` after the word (`Tell::closed_after`), and not before.
    #[test]
    fn a_connection_told_that_does_not_close_is_ended_after_the_bound() {
        let c = Conns::new(Limits { open: 1, per_address: 0, body_per_address: 0 });
        let s = c.admit(ip("10.0.0.1")).unwrap();
        let tell = s.tell();
        let _wait = s.idle();
        let rt = rt();
        assert!(rt.block_on(async { tokio::time::timeout(GIVE_WAY * 2, tell.closed_after()).await }).is_err(), "not told: not ended");
        let _ = rt.block_on(c.admit_within(ip("10.0.0.2"), Duration::from_millis(10)));
        let t = std::time::Instant::now();
        rt.block_on(async { tokio::time::timeout(GIVE_WAY + Duration::from_secs(2), tell.closed_after()).await }).expect("ended within the bound");
        assert!(t.elapsed() >= GIVE_WAY - Duration::from_millis(50), "{:?}", t.elapsed());
    }

    /// What a request holds beside its body is counted in its address's share and in the server's whole too (#1156): the shares of many addresses add up,
    /// the whole does not. Shrunk, both come down; with no share for the address (behind a proxy), the whole still counts it.
    #[test]
    fn what_a_request_holds_is_counted_in_the_servers_whole_too() {
        let c = Conns::new(Limits { open: 64, per_address: 0, body_per_address: 1000 });
        let mut h = c.hold_or(ip("10.0.0.1"), 800).unwrap();
        assert_eq!((h.bytes(), h.server_bytes()), (800, 800));
        assert_eq!(c.hold_or(ip("10.0.0.1"), 300).err(), Some(NoRoom::Address));
        h.shrink(500);
        assert_eq!((h.bytes(), h.server_bytes()), (500, 500));
        let k = c.hold_or(ip("10.0.0.1"), 300).expect("room again after the shrink");
        drop((h, k));
        let none = Conns::new(Limits { open: 64, per_address: 0, body_per_address: 0 });
        let h = none.hold_or(ip("10.0.0.1"), 5000).unwrap();
        assert_eq!(h.server_bytes(), 5000, "no share: the whole still counts it");
        assert_eq!(none.hold_or(None, BODIES_BYTES + 1).err(), Some(NoRoom::Server), "past the whole: never");
        assert_eq!((NoRoom::Address.reason(), NoRoom::Server.reason()), ("address_bodies", "bodies"));
    }

    /// The shares count one IPv6 client by its /64 (or the operator's prefix), and an IPv4 address mapped into IPv6 as its IPv4 address: many addresses of
    /// one /64 share one allowance.
    #[test]
    fn many_addresses_of_one_ipv6_prefix_share_one_allowance() {
        let c = Conns::new(Limits { open: 64, per_address: 2, body_per_address: 1000 });
        let a = c.admit(ip("2001:db8:1:2::1")).unwrap();
        let mut b = c.admit(ip("2001:db8:1:2:ffff:ffff:ffff:fffe")).unwrap();
        assert_eq!(c.admit(ip("2001:db8:1:2:dead:beef::7")).err(), Some(Refused::Address), "a third address of the same /64");
        let other = c.admit(ip("2001:db8:1:3::1")).unwrap();
        assert_eq!(c.of("2001:db8:1:2::99".parse().unwrap()), 2);
        assert!(b.hold_body(900));
        let mut a = a;
        assert!(!a.hold_body(200), "the bodies' share is the /64's");
        // (an IPv4 address and its mapped form are one address)
        let v4 = c.admit(ip("192.0.2.7")).unwrap();
        let _v4b = c.admit(ip("::ffff:192.0.2.7")).unwrap();
        assert_eq!(c.admit(ip("192.0.2.7")).err(), Some(Refused::Address));
        assert_eq!(c.of("::ffff:192.0.2.7".parse().unwrap()), 2);
        drop((a, b, other, v4));
        assert_eq!(key_of("2001:db8:1:2:3:4:5:6".parse().unwrap(), 48), "2001:db8:1::".parse::<IpAddr>().unwrap());
        assert_eq!(key_of("2001:db8:1:2ff:3:4:5:6".parse().unwrap(), 56), "2001:db8:1:200::".parse::<IpAddr>().unwrap());
        assert_eq!(key_of("2001:db8::1".parse().unwrap(), 128), "2001:db8::1".parse::<IpAddr>().unwrap());
        assert_eq!(key_of("::ffff:10.1.2.3".parse().unwrap(), 64), "10.1.2.3".parse::<IpAddr>().unwrap());
        assert_eq!(key_of("10.1.2.3".parse().unwrap(), 64), "10.1.2.3".parse::<IpAddr>().unwrap());
    }

    /// The bytes of bodies one address holds are bounded by its share; another address is not; what a connection held comes back when its answer ends.
    #[test]
    fn an_address_holds_its_share_of_the_bodies() {
        let c = Conns::new(Limits { open: 10, per_address: 0, body_per_address: 1000 });
        let mut a = c.admit(ip("10.0.0.1")).unwrap();
        let mut a2 = c.admit(ip("10.0.0.1")).unwrap();
        let mut b = c.admit(ip("10.0.0.2")).unwrap();
        assert!(a.hold_body(600) && a.hold_body(300));
        assert!(!a2.hold_body(200), "past the address's share");
        assert!(b.hold_body(900), "another address has its own");
        a.release_body();
        assert!(a2.hold_body(200));
        // what a handler holds beside a body is counted in the same share, and given back as it is dropped
        let held = c.hold(ip("10.0.0.1"), 800).expect("room for 800 beside 200");
        assert!(c.hold(ip("10.0.0.1"), 1).is_none() && !a2.hold_body(1), "the share is full");
        drop(held);
        assert!(a2.hold_body(800), "given back");
        let unshared = Conns::new(Limits { open: 10, per_address: 0, body_per_address: 0 });
        assert!(unshared.admit(ip("10.0.0.1")).unwrap().hold_body(usize::MAX / 2));
    }

    /// A connection whose request is a verified caller's (#1130) moves its place and its bodies to that caller's share, is refused where that share is full
    /// (its place staying where it was), and moves back for a request of its own; the counts come back whole when it goes.
    #[test]
    fn a_connection_moves_to_its_callers_share() {
        let c = Conns::new(Limits { open: 8, per_address: 2, body_per_address: 1000 });
        let lo = ip("127.0.0.1");
        let mut a = c.admit(lo).unwrap();
        let mut b = c.admit(lo).unwrap();
        assert_eq!(c.admit(lo).err(), Some(Refused::Address), "the loopback share is full");
        a.rekey(ip("203.0.113.7")).unwrap();
        b.rekey(ip("::ffff:203.0.113.7")).unwrap();
        assert_eq!((c.of(lo.unwrap()), c.of("203.0.113.7".parse().unwrap()), c.open()), (0, 2, 2));
        let mut third = c.admit(lo).unwrap();
        assert_eq!(third.rekey(ip("203.0.113.7")).err(), Some(Refused::Address), "the caller's share is full");
        assert_eq!(c.of(lo.unwrap()), 1, "the refused one keeps its place where it was");
        third.rekey(ip("203.0.113.8")).unwrap();
        assert!(a.hold_body(900) && !b.hold_body(200), "the bodies' share is the caller's");
        assert!(third.hold_body(900), "another caller has its own");
        a.release_body();
        a.rekey(lo).unwrap();
        assert_eq!((c.of(lo.unwrap()), c.of("203.0.113.7".parse().unwrap())), (1, 1));
        drop((a, b, third));
        assert_eq!((c.open(), c.of(lo.unwrap()), c.of("203.0.113.7".parse().unwrap()), c.bodies_of("203.0.113.8".parse().unwrap())), (0, 0, 0, 0));
    }

    /// The listener's connections from the open-file limit: what is left after the process's own files, at most the cap; the share a quarter of it.
    #[test]
    fn the_connections_are_sized_from_the_open_file_limit() {
        assert_eq!(open_of(1024, MAX_OPEN), 768);
        assert_eq!(open_of(1_048_576, MAX_OPEN), MAX_OPEN);
        assert_eq!(open_of(100, MAX_OPEN), 16);
        assert_eq!((default_per_address(768), default_per_address(20)), (192, 16));
        assert_eq!((service_open_of(1024), service_open_of(1_048_576), service_open_of(100)), (384, SERVICE_MOST, 16));
        if let Some((now, was)) = files_limit() {
            assert!(now >= was, "the limit is only raised: {now} from {was}");
        }
    }
}
