//! Admission limits shared within a listener class; admin and client budgets are separate.
use crate::{Authority, Channel, Error, Identity, PeerStream, PendingEnrollment, Result, Trust};
use std::{
    collections::{BTreeMap, VecDeque},
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

pub(crate) fn transient_accept(error: &std::io::Error) -> bool {
    use std::io::ErrorKind::*;
    matches!(
        error.kind(),
        WouldBlock
            | Interrupted
            | ConnectionAborted
            | ConnectionReset
            | OutOfMemory
            | NetworkDown
            | NetworkUnreachable
            | HostUnreachable
            | PermissionDenied
    ) || cfg!(target_os = "linux")
        && matches!(error.raw_os_error(), Some(64 | 71 | 92 | 95 | 105 | 112))
        || cfg!(target_os = "macos") && matches!(error.raw_os_error(), Some(42 | 55 | 64 | 100))
        || matches!(
            error.raw_os_error(),
            Some(23 | 24 | 10024 | 10055 | 10050 | 10051 | 10065)
        )
}
pub const MAX_CONNECTIONS: usize = 32;
pub const MAX_PER_IP: usize = 4;
pub const MAX_HANDSHAKES: usize = 8;
/// Of those, the most for one address that the cluster does not know, which has as many connections waiting at most, and the ones that
/// only known addresses get. An address is known for `KNOWN_FOR` after an approved peer's handshake from it, `TRACKED_ADDRESSES` of
/// them at once.
pub const MAX_STRANGER: usize = 4;
pub const KNOWN_PLACES: usize = 2;
pub const KNOWN_FOR: Duration = Duration::from_secs(600);
/// The connections that wait at a port (`PeerListener::try_accept`), all of them and those of one known address, and how long one
/// waits for its first byte.
pub const MAX_ARRIVED: usize = 32;
pub const MAX_ARRIVED_PER_ADDRESS: usize = 24;
pub(crate) const FIRST_BYTE: Duration = Duration::from_secs(2);
/// The connections that one look at a port takes in at most.
const AT_ONCE: usize = 256;
/// Enrolment handshakes (an invitation's TLS on the registry port) have a budget of their own, apart from the other handshakes, and a share
/// for each client (an IPv4 address, or an IPv6 /64), so that connections from a few addresses cannot hold every place while an approved
/// machine tries to join.
pub const MAX_ENROLMENTS: usize = 16;
pub const MAX_ENROLMENTS_PER_CLIENT: usize = 2;
/// Admissions a second for all addresses, the most one address takes of them, the admissions kept beyond the window for addresses that
/// have had none this second, and the addresses counted at once.
pub const ADMISSIONS_A_SECOND: usize = 32;
pub const ADMISSIONS_PER_ADDRESS: usize = 8;
pub const NEWCOMER_ADMISSIONS: usize = 32;
pub const TRACKED_ADDRESSES: usize = 64;
/// The connections a second that approved peers make at one port, for each of them and each sequence the port serves
/// (`ListenerBudget::for_approved`; one and one where a listener does not say). A connection is counted here, and no more among the admissions above, once its handshake has named
/// the approved peer that was asked for. A sequence's requests come one after another and each makes one, so more a second is no
/// request's; past it nothing is dropped: the port takes no connection until the second is over.
pub const APPROVED_A_SECOND: usize = 64;
/// An unauthenticated enrolment (its TLS handshake and its request) ends within this from its admission; one that stalls or goes
/// silent is cut and its place freed. Where every place is taken, a client with fewer places may have one closed of the client holding
/// the most (`ListenerBudget::admit`).
pub(crate) const ENROLMENT_TIME: Duration = Duration::from_secs(1);
pub(crate) const REQUEST_TIME: Duration = Duration::from_secs(5);

/// The client an address counts as for the budgets: an IPv4 address; an IPv4-mapped IPv6 address as its IPv4 form; another IPv6 address
/// as its /64 (one host has a whole /64 to choose addresses from).
pub fn client_key(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(_) => ip,
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => {
                let s = v6.segments();
                IpAddr::V6(std::net::Ipv6Addr::new(s[0], s[1], s[2], s[3], 0, 0, 0, 0))
            }
        },
    }
}

/// Share within one listener class. Give admin/client traffic independent budgets.
#[derive(Clone)]
pub struct ListenerBudget(
    Arc<Mutex<State>>,
    Arc<Mutex<VecDeque<crate::reconnect::Probe>>>,
    /// the addresses that are known, each until when (`KNOWN_FOR`)
    Arc<Mutex<BTreeMap<IpAddr, Instant>>>,
);
struct State {
    window: Instant,
    admitted: usize,
    /// the approved peers' connections of this window, and the most of them (`APPROVED_A_SECOND`)
    approved: usize,
    approved_most: usize,
    active: usize,
    /// handshakes in progress, by client
    shaking: BTreeMap<IpAddr, usize>,
    enrolments: usize,
    /// enrolment handshakes in progress, by client
    enrolling: BTreeMap<IpAddr, usize>,
    /// the enrolments still in their unauthenticated phase (handshake, request), oldest first: their number, client and a handle of
    /// their socket, to close one where a client with fewer places needs its place. An enrolment whose request has arrived has left
    /// this list and its place (`Permit::established`): it is never closed for another.
    inflight: VecDeque<(u64, IpAddr, TcpStream)>,
    next_enrolment: u64,
    /// places closed for a client and not yet free, each reserved for that client until it takes it or the reservation lapses
    pending: Vec<(IpAddr, Instant)>,
    /// the machines' own connections, one each: a handle of its socket, to close it where the
    /// same machine connects anew
    registry: BTreeMap<starlings_protocol::NodeId, Option<TcpStream>>,
    /// by address: the open connections, and the admissions in this window (an approved peer's are taken out again: `Permit::approved`)
    peers: BTreeMap<IpAddr, (usize, usize)>,
    /// one client's share of the connections (`MAX_PER_IP`, or a listener's own: `with_share`)
    per_ip: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListenerUsage {
    pub connections: usize,
    pub handshakes: usize,
    pub enrolments: usize,
    pub tracked_addresses: usize,
    pub pending_admissions: usize,
}
impl Default for ListenerBudget {
    fn default() -> Self {
        Self::with_share(MAX_PER_IP)
    }
}
impl ListenerBudget {
    /// A budget whose one client (one address) may hold `per_ip` connections at once (1 to
    /// `MAX_CONNECTIONS`), and make as many a second where that is more than the default's 8; every
    /// other limit is the default's. For a loopback listener every local caller is one address, so
    /// its share is every local caller's together (#1316).
    pub fn with_share(per_ip: usize) -> Self {
        Self(
            Arc::new(Mutex::new(State {
                window: Instant::now(),
                admitted: 0,
                approved: 0,
                approved_most: APPROVED_A_SECOND,
                active: 0,
                shaking: BTreeMap::new(),
                enrolments: 0,
                enrolling: BTreeMap::new(),
                inflight: VecDeque::new(),
                next_enrolment: 0,
                pending: Vec::new(),
                peers: BTreeMap::new(),
                registry: BTreeMap::new(),
                per_ip: per_ip.clamp(1, MAX_CONNECTIONS),
            })),
            Arc::new(Mutex::new(VecDeque::new())),
            Arc::default(),
        )
    }
    /// The same budget at a port that knows the addresses `other`'s ports know, and they its: a coordinator hears every machine at its
    /// registry port.
    pub fn knowing(mut self, other: &Self) -> Self {
        self.2 = other.2.clone();
        self
    }
    /// The same budget at a port where `peers` approved machines connect, for `sequences` sequences at once.
    pub fn for_approved(self, peers: usize, sequences: usize) -> Self {
        if let Ok(mut s) = self.0.lock() {
            s.approved_most = APPROVED_A_SECOND * peers.max(1) * sequences.max(1);
        }
        self
    }
}
impl ListenerBudget {
    /// A second that begins now and lasts as long as the test does.
    #[cfg(test)]
    pub(crate) fn one_second(&self) {
        let mut s = self.0.lock().unwrap();
        s.window = Instant::now() + Duration::from_secs(3600);
        (s.admitted, s.approved) = (0, 0);
        s.peers.values_mut().for_each(|(_, rate)| *rate = 0);
    }
    /// Whether the port takes no connection now: approved peers have made all their connections of this second.
    fn rests(&self) -> Result<bool> {
        let s = self.0.lock().map_err(|_| Error::Denied)?;
        Ok(s.approved >= s.approved_most && s.window.elapsed() < Duration::from_secs(1))
    }
    /// An approved peer's handshake from `ip` has ended.
    pub(crate) fn know(&self, ip: IpAddr) {
        let ip = client_key(ip);
        let Ok(mut known) = self.2.lock() else { return };
        if !known.contains_key(&ip) && known.len() >= TRACKED_ADDRESSES {
            let oldest = known
                .iter()
                .min_by_key(|(_, until)| **until)
                .map(|(a, _)| *a);
            if let Some(a) = oldest {
                known.remove(&a);
            }
        }
        known.insert(ip, Instant::now() + KNOWN_FOR);
    }
    pub(crate) fn knows(&self, ip: IpAddr) -> bool {
        let (ip, known) = (client_key(ip), self.2.lock());
        known.is_ok_and(|k| k.get(&ip).is_some_and(|until| Instant::now() < *until))
    }
    /// Which of the connections in `arrived` gets a place among the handshakes now: one whose first byte is here, a known address's
    /// first, of those the address's with the fewest handshakes in progress, and the one that came first.
    fn next(&self, arrived: &VecDeque<Arrived>) -> Result<Option<usize>> {
        let shaking = self.0.lock().map_err(|_| Error::Denied)?.shaking.clone();
        if shaking.values().sum::<usize>() >= MAX_HANDSHAKES {
            return Ok(None);
        }
        let of = |a: &Arrived| shaking.get(&a.ip).copied().unwrap_or(0);
        let strangers = shaking.iter().filter(|(ip, _)| !self.knows(**ip));
        let room = strangers.map(|(_, n)| n).sum::<usize>() < MAX_HANDSHAKES - KNOWN_PLACES;
        let may = |a: &Arrived| a.known || room && of(a) < MAX_STRANGER;
        let ready = arrived.iter().enumerate();
        let ready = ready.filter(|(_, a)| may(a) && a.spoke() == Some(true));
        Ok(ready.min_by_key(|(_, a)| (!a.known, of(a))).map(|(i, _)| i))
    }
    /// The place of the machine `node`, which has proved its key on `socket`. Where an earlier
    /// connection of its own holds it, that one is closed, and this one takes the place on a later
    /// try: a machine that lost its power leaves a connection that looks open for a while.
    fn reconnect(
        &self,
        ip: IpAddr,
        node: starlings_protocol::NodeId,
        socket: Option<&TcpStream>,
    ) -> Result<Permit> {
        let ip = client_key(ip);
        let handle = socket
            .map(TcpStream::try_clone)
            .transpose()
            .map_err(|_| Error::Capacity)?;
        let mut state = self.0.lock().map_err(|_| Error::Denied)?;
        if let Some(earlier) = state.registry.get(&node) {
            if let Some(earlier) = earlier {
                let _ = earlier.shutdown(std::net::Shutdown::Both);
            }
            return Err(Error::Capacity);
        }
        if state.registry.len() >= 63 {
            return Err(Error::Capacity);
        }
        state.registry.insert(node, handle);
        Ok(Permit {
            budget: self.clone(),
            ip,
            handshake: false,
            enrolment: None,
            node: Some(node),
            counted: None,
        })
    }
    pub fn usage(&self) -> Result<ListenerUsage> {
        let pending_admissions = self.1.lock().map_err(|_| Error::Denied)?.len();
        let s = self.0.lock().map_err(|_| Error::Denied)?;
        Ok(ListenerUsage {
            connections: s.active + s.registry.len(),
            handshakes: s.shaking.values().sum(),
            enrolments: s.enrolments,
            tracked_addresses: s.peers.len(),
            pending_admissions,
        })
    }
    pub(crate) fn acquire(&self, ip: IpAddr, handshake: bool) -> Result<Permit> {
        self.admit(ip, handshake, None)
    }
    /// An enrolment on `socket`: every limit of the listener first, then the enrolment budget and the client's share of it (not the
    /// other handshakes'). Where the budget is full, one unauthenticated enrolment of another client is closed and its place held for
    /// this client (one closing a connection, counted against its rate): the oldest of the client holding more than one place beyond
    /// this client's, else the oldest of any other client. This one is refused for now and takes the place on a later try while its
    /// probe lasts, closing nothing more meanwhile. An enrolment whose request has arrived holds no place and is never closed.
    pub(crate) fn acquire_enrolment(&self, ip: IpAddr, socket: &TcpStream) -> Result<Permit> {
        self.admit(ip, false, Some(socket))
    }
    fn admit(&self, ip: IpAddr, handshake: bool, enrolment: Option<&TcpStream>) -> Result<Permit> {
        let ip = client_key(ip);
        let mut s = self.0.lock().map_err(|_| Error::Denied)?;
        if s.window.elapsed() >= Duration::from_secs(1) {
            s.window = Instant::now();
            s.admitted = 0;
            s.approved = 0;
            s.peers.retain(|_, (active, rate)| {
                *rate = 0;
                *active != 0
            });
        }
        let (active, rate) = s.peers.get(&ip).copied().unwrap_or_default();
        // A second's admissions: ADMISSIONS_A_SECOND for all addresses and ADMISSIONS_PER_ADDRESS for one, as before. What is new (#1192): an
        // address that has had none this second is let past a window the others have used up, NEWCOMER_ADMISSIONS such admissions a second
        // in all. So a few addresses at their own count can no longer leave every other address none. (A smaller count for each address as
        // more of them come would starve the enrolment's own second call, which is the same address taking the place held for it.)
        if s.active >= MAX_CONNECTIONS
            || active >= s.per_ip
            || rate >= ADMISSIONS_PER_ADDRESS.max(s.per_ip)
            || (s.admitted >= ADMISSIONS_A_SECOND && rate > 0)
            || s.admitted >= ADMISSIONS_A_SECOND + NEWCOMER_ADMISSIONS
            || (handshake && s.shaking.values().sum::<usize>() >= MAX_HANDSHAKES)
        {
            return Err(Error::Capacity);
        }
        // Room in the address table for a newcomer when it is full: an address with nothing open (it is kept only for its count of this
        // second) gives its row up, the one with the fewest admissions first. A table full of addresses that each hold a connection has none.
        if !s.peers.contains_key(&ip) && s.peers.len() >= TRACKED_ADDRESSES {
            let idle = s
                .peers
                .iter()
                .filter(|(_, (open, _))| *open == 0)
                .min_by_key(|(_, (_, r))| *r)
                .map(|(a, _)| *a);
            match idle {
                Some(a) => {
                    s.peers.remove(&a);
                }
                None => return Err(Error::Capacity),
            }
        }
        // An enrolment, every other limit passed: a place of the enrolment budget, or one closed for it.
        if enrolment.is_some() {
            s.pending.retain(|(_, until)| Instant::now() < *until);
            let mine = s.pending.iter().position(|(client, _)| *client == ip);
            let own = s.enrolling.get(&ip).copied().unwrap_or(0);
            let others = s.pending.len() - usize::from(mine.is_some());
            if own >= MAX_ENROLMENTS_PER_CLIENT {
                // (its share is full: it waits for one of its own)
                return Err(Error::Capacity);
            }
            if s.enrolments + others >= MAX_ENROLMENTS {
                if mine.is_some() {
                    // (a place closed for it is not free yet: it waits, and closes nothing more)
                    return Err(Error::Capacity);
                }
                // Close one unauthenticated enrolment: the oldest of the client holding the most such places, where it holds more
                // than one beyond this client's; else the oldest of any other client. The closing counts against this client's rate,
                // and the place is held for it.
                let mut held: BTreeMap<IpAddr, usize> = BTreeMap::new();
                for (_, client, _) in &s.inflight {
                    *held.entry(*client).or_default() += 1;
                }
                let most = held
                    .iter()
                    .filter(|(c, _)| **c != ip)
                    .max_by_key(|(_, n)| **n)
                    .map(|(c, n)| (*c, *n));
                // (where no client holds more than one place beyond this one's, the oldest unauthenticated enrolment of another
                // client: with the 1 s cut, an honest enrolment reaches its request, and leaves this list, long before it is the oldest)
                let index = match most.filter(|(_, n)| *n > own + 1) {
                    Some((victim, _)) => s
                        .inflight
                        .iter()
                        .position(|(_, client, _)| *client == victim),
                    None => s.inflight.iter().position(|(_, client, _)| *client != ip),
                };
                if let Some(i) = index {
                    if let Some((_, _, socket)) = s.inflight.remove(i) {
                        let _ = socket.shutdown(std::net::Shutdown::Both);
                    }
                    s.pending.push((ip, Instant::now() + ENROLMENT_TIME));
                    s.admitted += 1;
                    s.peers.insert(ip, (active, rate + 1));
                }
                return Err(Error::Capacity);
            }
            if let Some(i) = mine {
                s.pending.remove(i);
            }
        }
        s.active += 1;
        s.admitted += 1;
        if handshake {
            *s.shaking.entry(ip).or_default() += 1;
        }
        let mut number = None;
        if let Some(socket) = enrolment {
            let handle = socket.try_clone().map_err(|_| Error::Capacity)?;
            let n = s.next_enrolment;
            s.next_enrolment += 1;
            s.inflight.push_back((n, ip, handle));
            s.enrolments += 1;
            *s.enrolling.entry(ip).or_default() += 1;
            number = Some(n);
        }
        s.peers.insert(ip, (active + 1, rate + 1));
        Ok(Permit {
            budget: self.clone(),
            ip,
            handshake,
            enrolment: number,
            node: None,
            counted: Some(s.window),
        })
    }
}
pub(crate) struct Permit {
    budget: ListenerBudget,
    /// the client's key (`client_key`)
    ip: IpAddr,
    handshake: bool,
    /// the enrolment's number, while it holds an enrolment place
    enrolment: Option<u64>,
    node: Option<starlings_protocol::NodeId>,
    /// the window whose admissions it is counted among, until `approved`
    counted: Option<Instant>,
}
impl State {
    fn end_handshake(&mut self, client: IpAddr) {
        if let Some(n) = self.shaking.get_mut(&client) {
            *n -= 1;
            if *n == 0 {
                self.shaking.remove(&client);
            }
        }
    }
    fn end_enrolment(&mut self, client: IpAddr, number: u64) {
        if let Some(i) = self.inflight.iter().position(|(n, _, _)| *n == number) {
            self.inflight.remove(i);
        }
        self.enrolments -= 1;
        if let Some(n) = self.enrolling.get_mut(&client) {
            *n -= 1;
            if *n == 0 {
                self.enrolling.remove(&client);
            }
        }
    }
}
impl Permit {
    fn registry(&mut self, node: starlings_protocol::NodeId) -> Result<()> {
        if let Some(reserved) = self.node {
            return if reserved == node {
                Ok(())
            } else {
                Err(Error::Denied)
            };
        }
        let mut state = self.budget.0.lock().map_err(|_| Error::Denied)?;
        if state.registry.len() >= 63 || state.registry.contains_key(&node) {
            return Err(Error::Capacity);
        }
        state.registry.insert(node, None);
        state.active -= 1;
        if self.handshake {
            state.end_handshake(self.ip);
        }
        if let Some(n) = self.enrolment.take() {
            state.end_enrolment(self.ip, n);
        }
        if let Some((active, _)) = state.peers.get_mut(&self.ip) {
            *active -= 1;
        }
        self.handshake = false;
        self.node = Some(node);
        Ok(())
    }

    pub(crate) fn established(&mut self) {
        if self.handshake || self.enrolment.is_some() {
            if let Ok(mut s) = self.budget.0.lock() {
                if self.handshake {
                    s.end_handshake(self.ip);
                }
                if let Some(n) = self.enrolment {
                    s.end_enrolment(self.ip, n);
                }
            }
            self.handshake = false;
            self.enrolment = None;
        }
    }

    /// The handshake has ended and named the approved peer that was asked for: `established`, and the connection is counted as an
    /// approved peer's instead of among the second's admissions. (A window that has turned since holds nothing of it.)
    fn approved(&mut self) {
        self.established();
        self.budget.know(self.ip);
        if self.uncounted()
            && let Ok(mut s) = self.budget.0.lock()
        {
            s.approved += 1;
        }
    }
    /// The connection is not among the second's admissions any more. Whether it was among them.
    pub(crate) fn uncounted(&mut self) -> bool {
        let Some(window) = self.counted.take() else {
            return false;
        };
        if let Ok(mut s) = self.budget.0.lock()
            && s.window == window
        {
            s.admitted -= 1;
            if let Some((_, rate)) = s.peers.get_mut(&self.ip) {
                *rate -= 1;
            }
        }
        true
    }
}
impl Drop for Permit {
    fn drop(&mut self) {
        if let Ok(mut s) = self.budget.0.lock() {
            if let Some(node) = self.node {
                s.registry.remove(&node);
                return;
            }
            s.active -= 1;
            if self.handshake {
                s.end_handshake(self.ip);
            }
            if let Some(n) = self.enrolment {
                s.end_enrolment(self.ip, n);
            }
            if let Some((active, _)) = s.peers.get_mut(&self.ip) {
                *active -= 1;
            }
        }
    }
}

/// LAN binding is explicit. Each accepted socket carries its admission through its lifetime.
pub struct PeerListener {
    listener: TcpListener,
    pub(crate) budget: ListenerBudget,
    arrived: Mutex<VecDeque<Arrived>>,
}
/// A connection that has come in and waits: for its first byte (who connects speaks first), and for a place among the handshakes.
struct Arrived {
    socket: TcpStream,
    /// the client's key (`client_key`)
    ip: IpAddr,
    known: bool,
    /// one that has said nothing until then goes
    silent_until: Instant,
}
impl Arrived {
    /// Whether its first byte is here; nothing where it has ended, or stayed silent for `FIRST_BYTE`.
    fn spoke(&self) -> Option<bool> {
        match self.socket.peek(&mut [0]) {
            Ok(1..) => Some(true),
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                (Instant::now() < self.silent_until).then_some(false)
            }
            _ => None,
        }
    }
}
/// Room in `arrived` for one more connection from `ip`. A known address's takes the place of the stranger's that has waited longest where
/// all are taken.
fn room(arrived: &mut VecDeque<Arrived>, ip: IpAddr, known: bool) -> bool {
    let most = if known {
        MAX_ARRIVED_PER_ADDRESS
    } else {
        MAX_STRANGER
    };
    if arrived.iter().filter(|a| a.ip == ip).count() >= most {
        return false;
    }
    if arrived.len() < MAX_ARRIVED {
        return true;
    }
    let stranger = arrived.iter().position(|a| !a.known);
    known && stranger.and_then(|i| arrived.remove(i)).is_some()
}
pub struct IncomingPeer {
    socket: TcpStream,
    permit: Permit,
    deadline: Instant,
}
impl PeerListener {
    /// Nonblocking admission for the coordinator's shared enrollment/registry port.
    /// Key proofs reserve one node-specific slot; bootstrap keeps the untrusted budget.
    pub fn try_accept_registry(&self, authority: &Authority) -> Result<Option<IncomingPeer>> {
        let mut probes = self.budget.1.lock().map_err(|_| Error::Denied)?;
        // Service existing progress before accepting replacements, so an idle flood
        // cannot hold every slot indefinitely. No thread or TLS object exists here.
        for _ in 0..probes.len() {
            let mut probe = probes.pop_front().ok_or(Error::Denied)?;
            match probe.progress(&authority.access, &authority.identity) {
                Ok(Some(node)) => {
                    let ip = match probe.socket.peer_addr() {
                        Ok(addr) => addr.ip(),
                        Err(_) => continue,
                    };
                    let permit = match node {
                        Some(node) => self.budget.reconnect(ip, node, Some(&probe.socket)),
                        None => self.budget.acquire_enrolment(ip, &probe.socket),
                    };
                    let permit = match permit {
                        Ok(permit) => permit,
                        Err(Error::Capacity) => {
                            // A reply can reach the client before the old server slot drops.
                            // Keep one proved successor per node inside the original deadline;
                            // an enrolment waits (inside its probe's second) for the place the
                            // oldest one in its way frees as it closes.
                            if node.is_none() || !probes.iter().any(|p| p.verified == node) {
                                probes.push_back(probe);
                            }
                            continue;
                        }
                        Err(e) => return Err(e),
                    };
                    if probe.socket.set_nonblocking(false).is_err() {
                        continue;
                    }
                    // (an enrolment has ENROLMENT_TIME for its handshake and request, all of it)
                    let time = if node.is_none() {
                        ENROLMENT_TIME
                    } else {
                        REQUEST_TIME
                    };
                    return Ok(Some(IncomingPeer {
                        socket: probe.socket,
                        permit,
                        deadline: Instant::now() + time,
                    }));
                }
                Ok(None) => probes.push_back(probe),
                Err(_) => (), // Invalid/expired proof affects only this socket.
            }
        }
        for _ in 0..8 {
            match self.listener.accept() {
                Ok((socket, _)) => {
                    if probes.len() == 64 {
                        if let Some(index) = probes.iter().position(|p| p.verified.is_none()) {
                            probes.remove(index);
                        } else {
                            continue;
                        }
                    }
                    if let Ok(probe) = crate::reconnect::Probe::new(socket) {
                        probes.push_back(probe);
                    }
                }
                Err(e) if transient_accept(&e) => break,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(None)
    }
    pub fn bind(address: SocketAddr, budget: ListenerBudget) -> Result<Self> {
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            budget,
            arrived: Mutex::default(),
        })
    }
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.listener.local_addr()?)
    }
    /// The next connection whose handshake can begin. Everything that has connected is taken in at once and waits here for its first byte
    /// and for a place among the handshakes: a machine the cluster knows (`KNOWN_FOR`) gets the next free one, an address it does not
    /// know holds four at most. `Capacity` where there is none to give and some were refused.
    pub fn try_accept(&self) -> Result<Option<IncomingPeer>> {
        self.take(None)
    }
    /// `try_accept` at a port where only machines at the addresses `may` names have anything to ask: those are known, and a connection
    /// from another is dropped as it comes.
    pub fn try_accept_of(&self, may: impl Fn(IpAddr) -> bool) -> Result<Option<IncomingPeer>> {
        self.take(Some(&may))
    }
    fn take(&self, may: Option<&dyn Fn(IpAddr) -> bool>) -> Result<Option<IncomingPeer>> {
        if self.budget.rests()? {
            return Ok(None);
        }
        let mut arrived = self.arrived.lock().map_err(|_| Error::Denied)?;
        arrived.retain_mut(|a| {
            a.known |= self.budget.knows(a.ip);
            a.spoke().is_some()
        });
        let mut refused = false;
        for _ in 0..AT_ONCE {
            let (socket, peer) = match self.listener.accept() {
                Ok(accepted) => accepted,
                Err(e) if transient_accept(&e) => break,
                Err(e) => return Err(e.into()),
            };
            let ip = client_key(peer.ip());
            let known = may.map_or_else(|| self.budget.knows(ip), |may| may(peer.ip()));
            if may.is_some() && !known
                || socket.set_nonblocking(true).is_err()
                || !room(&mut arrived, ip, known)
            {
                refused = true;
                continue;
            }
            arrived.push_back(Arrived {
                socket,
                ip,
                known,
                silent_until: Instant::now() + FIRST_BYTE,
            });
        }
        while let Some(i) = self.budget.next(&arrived)? {
            let Some(Arrived { socket, ip, .. }) = arrived.remove(i) else {
                break;
            };
            match self.budget.acquire(ip, true) {
                Ok(permit) => {
                    if socket.set_nonblocking(false).is_err() {
                        continue;
                    }
                    return Ok(Some(IncomingPeer {
                        socket,
                        permit,
                        deadline: Instant::now() + REQUEST_TIME,
                    }));
                }
                Err(Error::Capacity) => refused = true,
                Err(error) => return Err(error),
            }
        }
        if refused {
            Err(Error::Capacity)
        } else {
            Ok(None)
        }
    }
    /// Close every connection that is here: for a port where nobody has anything to ask now.
    pub fn turn_away(&self) -> Result<()> {
        self.arrived.lock().map_err(|_| Error::Denied)?.clear();
        for _ in 0..AT_ONCE {
            match self.listener.accept() {
                Ok(accepted) => drop(accepted),
                Err(e) if transient_accept(&e) => break,
                Err(e) => return Err(e.into()),
            }
        }
        Ok(())
    }
    pub fn accept(&self) -> Result<IncomingPeer> {
        loop {
            if let Some(peer) = self.try_accept()? {
                return Ok(peer);
            }
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    /// Wait until `deadline` for the granted stage peer's data connection from `from`.
    /// A connection from another address, one that sends nothing within 250 ms, or one that
    /// fails the stage handshake for this grant, is dropped and counted; the wait goes on.
    /// Each handshake keeps the listener's request time and the grant's deadline, and gets
    /// at most one second. A listener-budget refusal is not counted; the wait goes on.
    // ponytail: one handshake at a time; a connection from the peer's address that sends a
    // first byte and then stalls holds the accept for up to a second.
    pub fn accept_stage(
        &self,
        local: &Identity,
        pin: &crate::Invitation,
        grant: &crate::StageGrant,
        from: IpAddr,
        deadline: Instant,
    ) -> Result<(PeerStream, u32)> {
        let mut refused = 0;
        loop {
            grant.check()?;
            if Instant::now() >= deadline {
                return Err(Error::Expired);
            }
            if self.budget.rests()? {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            let (socket, address) = match self.listener.accept() {
                Ok(accepted) => accepted,
                Err(e) if transient_accept(&e) => {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Err(e) => return Err(e.into()),
            };
            if address.ip() != from {
                refused += 1;
                continue;
            }
            let mut incoming = match self.accepted(socket, address) {
                Ok(incoming) => incoming,
                Err(Error::Capacity) => continue,
                Err(Error::Transport | Error::Denied) => {
                    refused += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            // A TLS client speaks first; a silent socket does not get the handshake window.
            let first_byte = deadline
                .min(Instant::now() + Duration::from_millis(250))
                .checked_duration_since(Instant::now())
                .filter(|d| !d.is_zero());
            let spoke = first_byte.is_some_and(|wait| {
                incoming.socket.set_read_timeout(Some(wait)).is_ok()
                    && matches!(incoming.socket.peek(&mut [0]), Ok(1))
            });
            if !spoke {
                refused += 1;
                continue;
            }
            let until = incoming
                .deadline
                .min(deadline)
                .min(Instant::now() + Duration::from_secs(1));
            match PeerStream::accept_stage_until(incoming.socket, local, pin, grant.clone(), until)
            {
                Ok(mut stream) => {
                    incoming.permit.approved();
                    stream.permit = Some(incoming.permit);
                    return Ok((stream, refused));
                }
                Err(_) => refused += 1,
            }
        }
    }
    fn accepted(&self, socket: TcpStream, peer: SocketAddr) -> Result<IncomingPeer> {
        socket.set_nonblocking(false)?;
        let permit = self.budget.acquire(peer.ip(), true)?;
        Ok(IncomingPeer {
            socket,
            permit,
            deadline: Instant::now() + REQUEST_TIME,
        })
    }
}
impl IncomingPeer {
    /// The local lifecycle owner selects the route grant before TLS admission.
    pub fn stage(
        mut self,
        identity: &Identity,
        pin: &crate::Invitation,
        grant: crate::StageGrant,
    ) -> Result<PeerStream> {
        let mut stream =
            PeerStream::accept_stage_until(self.socket, identity, pin, grant, self.deadline)?;
        self.permit.approved();
        stream.permit = Some(self.permit);
        Ok(stream)
    }
    /// Use only a separately budgeted probe listener, never the heartbeat's per-node slot.
    pub fn probe(
        self,
        reader: crate::EnrollmentReader,
        budget: &crate::probes::ProbeBudget,
    ) -> Result<crate::probes::ProbeObservation> {
        let node = self.permit.node.ok_or(Error::Denied)?;
        let at = Instant::now();
        let wall = std::time::SystemTime::now();
        let report = crate::probes::serve(self.socket, reader, node, self.deadline, budget)?;
        Ok(crate::probes::ProbeObservation::captured(report, at, wall))
    }
    /// A shorter handshake deadline than the listener's.
    pub fn within(mut self, limit: Duration) -> Self {
        self.deadline = self.deadline.min(Instant::now() + limit);
        self
    }
    /// Worker-side generation TLS; the worker retains only its own enrolled identity.
    pub fn generation(
        mut self,
        local: &Identity,
        invitation: &crate::Invitation,
        fence: crate::RegistryFence,
        binding: crate::GenerationBinding,
    ) -> Result<crate::GenerationStream> {
        let stream = crate::GenerationStream::accept(
            self.socket,
            local,
            invitation,
            fence,
            binding,
            self.deadline,
        )?;
        self.permit.approved();
        Ok(stream.with_permit(self.permit))
    }
    pub fn authenticate(
        mut self,
        local: &Identity,
        trust: &Trust,
        channel: Channel,
    ) -> Result<PeerStream> {
        let mut stream =
            PeerStream::accept_until(self.socket, local, trust, channel, self.deadline)?;
        self.permit.approved();
        stream.permit = Some(self.permit);
        Ok(stream)
    }
    /// Only invitation validation is reachable before enrollment. Approval remains local.
    pub fn enroll(self, authority: &Authority) -> Result<PendingEnrollment> {
        self.enroll_with(authority.enrollment_reader()?)
    }
    pub fn registry(mut self, reader: crate::EnrollmentReader) -> Result<crate::RegistryRequest> {
        let mut request = if let Some(node) = self.permit.node {
            reader.registry_admitted(self.socket, self.deadline, Some(node))?
        } else {
            reader.registry(self.socket, self.deadline)?
        };
        self.permit.established();
        match &mut request {
            crate::RegistryRequest::Enrollment(pending) => pending.permit = Some(self.permit),
            crate::RegistryRequest::Heartbeat(pending) => {
                self.permit.registry(pending.node())?;
                self.permit.budget.know(self.permit.ip);
                pending.permit = Some(self.permit);
            }
        }
        Ok(request)
    }
    pub fn enroll_with(mut self, reader: crate::EnrollmentReader) -> Result<PendingEnrollment> {
        let mut pending = reader.receive(self.socket, self.deadline)?;
        self.permit.established();
        pending.permit = Some(self.permit);
        Ok(pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn address_history_is_bounded_and_rate_refills() {
        let budget = ListenerBudget::default();
        let old: Vec<_> = (1..=32)
            .map(|n| budget.acquire(IpAddr::from([10, 0, 0, n]), false).unwrap())
            .collect();
        budget.0.lock().unwrap().window = Instant::now() - Duration::from_secs(2);
        assert!(matches!(
            budget.acquire("10.0.1.1".parse().unwrap(), false),
            Err(Error::Capacity)
        ));
        drop(old);
        let new: Vec<_> = (1..=32)
            .map(|n| budget.acquire(IpAddr::from([10, 0, 1, n]), false).unwrap())
            .collect();
        assert_eq!(budget.usage().unwrap().tracked_addresses, 64);
        let admin = ListenerBudget::default();
        assert!(admin.acquire("127.0.0.1".parse().unwrap(), false).is_ok());
        drop(new);
        budget.0.lock().unwrap().window = Instant::now() - Duration::from_secs(2);
        let permit = budget.acquire("10.0.2.1".parse().unwrap(), false).unwrap();
        assert_eq!(budget.usage().unwrap().tracked_addresses, 1);
        drop(permit);
    }

    /// One address is admitted 8 times a second, as before, and as often as it may hold
    /// connections at once where a listener gives it a larger share.
    #[test]
    fn an_address_is_admitted_eight_times_a_second_or_its_larger_share() {
        for (budget, most) in [
            (ListenerBudget::default(), 8),
            (ListenerBudget::with_share(2), 8),
            (ListenerBudget::with_share(12), 12),
        ] {
            // (one second, however long the test takes; each connection closed at once)
            budget.0.lock().unwrap().window = Instant::now() + Duration::from_secs(60);
            let ip: IpAddr = "10.0.0.1".parse().unwrap();
            let admitted = (0..40)
                .filter(|_| budget.acquire(ip, false).is_ok())
                .count();
            assert_eq!(admitted, most);
        }
    }

    /// A place given back is the connection's own: not one of a second that began after it was counted, which holds nothing of it.
    #[test]
    fn a_place_is_given_back_only_in_the_second_it_was_counted_in() {
        let budget = ListenerBudget::default();
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        let counts = || {
            let s = budget.0.lock().unwrap();
            (s.admitted, s.peers[&ip].1, s.approved)
        };
        budget.one_second();
        let mut first = budget.acquire(ip, true).unwrap();
        let mut second = budget.acquire(ip, true).unwrap();
        assert_eq!(counts(), (2, 2, 0));
        first.approved();
        first.approved();
        assert_eq!(counts(), (1, 1, 1), "one place, once");
        budget.one_second();
        let _third = budget.acquire(ip, true).unwrap();
        second.approved();
        assert_eq!(counts(), (1, 1, 1), "the third connection's place stays");
    }

    /// Approved peers have a bound too. Past it the port takes nothing until the second is over, and drops nothing: what connects waits.
    #[test]
    fn a_port_rests_once_approved_peers_have_made_all_their_connections_of_a_second() {
        let budget = ListenerBudget::default().for_approved(2, 3);
        budget.one_second();
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        for n in 0..6 * APPROVED_A_SECOND {
            assert!(!budget.rests().unwrap(), "{n}");
            budget.acquire(ip, true).unwrap().approved();
        }
        assert!(budget.rests().unwrap());
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let mut waits = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        std::io::Write::write_all(&mut waits, &[22]).unwrap();
        waits
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        assert!(listener.try_accept().unwrap().is_none());
        let still = std::io::Read::read(&mut waits, &mut [0]);
        assert!(
            matches!(&still, Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)),
            "a connection past the bound is dropped: {still:?}"
        );
        // (the second is over)
        budget.0.lock().unwrap().window = Instant::now() - Duration::from_secs(2);
        let until = Instant::now() + Duration::from_secs(10);
        while listener.try_accept().unwrap().is_none() {
            assert!(Instant::now() < until, "it is not taken in the next second");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// A connection from `ip` as it waits at a port, its first byte there, and its other end.
    fn waiting(budget: &ListenerBudget, ip: IpAddr) -> (Arrived, TcpStream) {
        let (socket, mut end) = connection();
        std::io::Write::write_all(&mut end, &[22]).unwrap();
        socket.peek(&mut [0]).unwrap();
        socket.set_nonblocking(true).unwrap();
        let arrived = Arrived {
            socket,
            ip,
            known: budget.knows(ip),
            silent_until: Instant::now() + Duration::from_secs(3600),
        };
        (arrived, end)
    }

    /// A port makes eight handshakes at once. What a machine it knows connects meanwhile waits, and is taken as soon as one of them ends.
    #[test]
    fn a_connection_waits_for_one_of_the_handshakes_in_progress_to_end() {
        let budget = ListenerBudget::with_share(MAX_CONNECTIONS);
        budget.one_second();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let address = listener.local_addr().unwrap();
        budget.know(address.ip());
        let clients: Vec<_> = (0..=MAX_HANDSHAKES)
            .map(|_| {
                let mut client = TcpStream::connect(address).unwrap();
                std::io::Write::write_all(&mut client, &[22]).unwrap();
                client
            })
            .collect();
        let mut in_progress: Vec<_> = (0..MAX_HANDSHAKES)
            .map(|_| listener.accept().unwrap())
            .collect();
        let until = Instant::now() + Duration::from_secs(10);
        let ninth = |now: &str| {
            let of = listener.try_accept().map(|taken| taken.is_some());
            assert_eq!(of, Ok(false), "the ninth connection, {now}");
            assert!(!clients.iter().any(closed), "one is dropped, {now}");
        };
        while listener.arrived.lock().unwrap().is_empty() {
            assert!(Instant::now() < until, "the ninth has not come");
            ninth("while eight handshakes are in progress");
        }
        ninth("and again");
        assert_eq!(budget.usage().unwrap().handshakes, MAX_HANDSHAKES);
        drop(in_progress.pop());
        let taken = listener.accept().map(|_| ());
        assert_eq!(taken, Ok(()), "the ninth, once one of the eight has ended");
    }

    /// Of the connections that wait, those of addresses the cluster knows go first, and of those the address's with the fewest handshakes
    /// in progress. An address it does not know has four places at most, and all such addresses six.
    #[test]
    fn the_next_place_is_a_known_address_s_and_a_stranger_has_four_at_most() {
        let [known, other, stranger, another] = [1, 2, 3, 4].map(client);
        for (come, places, of) in [
            (
                vec![(stranger, 5), (known, 5), (other, 2)],
                vec![known, other, known, other, known, known, known, stranger],
                "a place goes to",
            ),
            (vec![(stranger, 6)], vec![stranger; 4], "one stranger has"),
            (
                vec![(stranger, 5), (another, 5)],
                [stranger, another].repeat(3),
                "strangers together have",
            ),
        ] {
            let budget = ListenerBudget::with_share(MAX_CONNECTIONS);
            budget.one_second();
            for ip in [known, other] {
                budget.know(ip);
            }
            let come = come.into_iter().flat_map(|(ip, n)| vec![ip; n]);
            let (mut arrived, _ends): (VecDeque<_>, Vec<_>) =
                come.map(|ip| waiting(&budget, ip)).unzip();
            let (mut in_progress, mut given) = (Vec::new(), Vec::new());
            while let Some(i) = budget.next(&arrived).unwrap() {
                let next = arrived.remove(i).unwrap();
                in_progress.push(budget.acquire(next.ip, true).unwrap());
                given.push(next.ip);
            }
            assert_eq!(given, places, "{of}");
        }
    }

    /// What waits at a port has a bound: four connections of an address the cluster does not know, 24 of one it knows, 32 in all. Where all
    /// are taken, a known address's connection has the place of a stranger's.
    #[test]
    fn the_connections_that_wait_at_a_port_are_bounded() {
        let budget = ListenerBudget::default();
        let mut arrived = VecDeque::new();
        let mut ends = Vec::new();
        let mut come = |ip, n: usize| {
            let known = budget.knows(ip);
            let taken = (0..n).filter(|_| {
                let room = room(&mut arrived, ip, known);
                if room {
                    let (next, end) = waiting(&budget, ip);
                    arrived.push_back(next);
                    ends.push(end);
                }
                room
            });
            let taken = taken.count();
            let known = arrived.iter().filter(|a| a.known).count();
            (taken, known, arrived.len())
        };
        for n in 1..=8 {
            let of = come(client(n), 6);
            assert_eq!(of, (4, 0, 4 * n as usize), "stranger {n}");
        }
        assert_eq!(come(client(9), 6), (0, 0, 32), "a stranger, all 32 taken");
        for n in [10, 11, 12] {
            budget.know(client(n));
        }
        assert_eq!(come(client(10), 40), (24, 24, 32), "a known address");
        assert_eq!(come(client(11), 40), (8, 32, 32), "another known address");
        assert_eq!(come(client(12), 1), (0, 32, 32), "all 32 known");
    }

    /// The addresses that are known have a bound and an end.
    #[test]
    fn sixty_four_addresses_are_known_each_for_ten_minutes() {
        let budget = ListenerBudget::default();
        for n in 0..=TRACKED_ADDRESSES {
            budget.know(client(n as u8));
        }
        let known = |n| budget.knows(client(n));
        assert_eq!(budget.2.lock().unwrap().len(), TRACKED_ADDRESSES);
        assert!(!known(0) && (1..=64).all(known), "the oldest gives way");
        let mut until = budget.2.lock().unwrap();
        assert!(until[&client(1)] <= Instant::now() + KNOWN_FOR);
        until.insert(client(1), Instant::now());
        drop(until);
        assert!(!known(1) && known(2), "a known address stays known");
    }

    /// A connection that says nothing has no place among the handshakes, and is closed in the end.
    #[test]
    fn a_connection_that_says_nothing_takes_no_place_and_goes() {
        let budget = ListenerBudget::default();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let silent = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let given = || listener.try_accept().map(|taken| taken.is_some());
        let until = Instant::now() + Duration::from_secs(10);
        while listener.arrived.lock().unwrap().is_empty() {
            assert!(Instant::now() < until, "it has not come");
            assert_eq!(given(), Ok(false), "a silent connection is given");
        }
        assert_eq!(budget.usage().unwrap().handshakes, 0);
        listener.arrived.lock().unwrap()[0].silent_until = Instant::now();
        assert_eq!(given(), Ok(false), "a silent connection is given");
        assert!(closed(&silent), "a silent connection stays");
    }

    #[test]
    fn registry_reserve_survives_untrusted_capacity_and_an_ipv6_slash_64_is_one_client() {
        let budget = ListenerBudget::default();
        let mut registry = Vec::new();
        for n in 1..=63u8 {
            budget.0.lock().unwrap().window = Instant::now() - Duration::from_secs(2);
            let mut permit = budget
                .acquire(IpAddr::V4(std::net::Ipv4Addr::new(10, 0, 0, n)), true)
                .unwrap();
            let node = format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap();
            permit.registry(node).unwrap();
            registry.push(permit);
        }
        let mut handshakes = Vec::new();
        for n in 1..=8u8 {
            handshakes.push(
                budget
                    .acquire(IpAddr::V4(std::net::Ipv4Addr::new(10, 1, 0, n)), true)
                    .unwrap(),
            );
        }
        assert!(matches!(
            budget.acquire("10.2.0.1".parse().unwrap(), true),
            Err(Error::Capacity)
        ));
        assert_eq!(budget.usage().unwrap().connections, 71);
        drop(handshakes);
        assert_eq!(budget.usage().unwrap().connections, 63);
        drop(registry);
        assert_eq!(budget.usage().unwrap().connections, 0);
        let ipv6 = ListenerBudget::default();
        let mut permits = Vec::new();
        for _ in 1..=4 {
            permits.push(
                ipv6.acquire("fd00:1:2:3::1".parse().unwrap(), true)
                    .unwrap(),
            );
        }
        assert!(matches!(
            ipv6.acquire("fd00:1:2:3::1".parse().unwrap(), true),
            Err(Error::Capacity)
        ));
        // (another address of the same /64 is the same client; another /64 is another)
        assert!(matches!(
            ipv6.acquire("fd00:1:2:3::ffff".parse().unwrap(), true),
            Err(Error::Capacity)
        ));
        assert!(ipv6.acquire("fd00:1:2:4::1".parse().unwrap(), true).is_ok());
        // (an IPv4-mapped address is its IPv4 form)
        let v4 = ListenerBudget::default();
        let _held: Vec<_> = (0..4)
            .map(|_| v4.acquire("10.9.0.1".parse().unwrap(), true).unwrap())
            .collect();
        assert!(matches!(
            v4.acquire("::ffff:10.9.0.1".parse().unwrap(), true),
            Err(Error::Capacity)
        ));
        assert_eq!(ipv6.usage().unwrap().tracked_addresses, 2);
    }

    /// A loopback connection: the server's end (what a budget holds) and the client's.
    fn connection() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        (listener.accept().unwrap().0, client)
    }
    /// Whether the server closed this client's connection.
    fn closed(client: &TcpStream) -> bool {
        use std::io::Read;
        client
            .set_read_timeout(Some(Duration::from_millis(30)))
            .unwrap();
        match (&*client).read(&mut [0; 1]) {
            Ok(n) => n == 0,
            Err(e) => !matches!(
                e.kind(),
                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
            ),
        }
    }
    fn client(n: u8) -> IpAddr {
        IpAddr::from([10, 7, 0, n])
    }
    #[test]
    fn a_full_enrolment_budget_closes_one_place_of_the_client_holding_most_and_holds_it() {
        let budget = ListenerBudget::default();
        let mut held = Vec::new();
        // seven clients with two places each, an honest joiner with one, another client with one: sixteen
        for n in 1..=7 {
            for _ in 0..2 {
                let (server, client_end) = connection();
                held.push((
                    n,
                    budget.acquire_enrolment(client(n), &server).unwrap(),
                    client_end,
                ));
            }
        }
        let (server, honest) = connection();
        let honest_permit = budget.acquire_enrolment(client(100), &server).unwrap();
        let (server, other) = connection();
        let _other = budget.acquire_enrolment(client(8), &server).unwrap();
        assert_eq!(budget.usage().unwrap().enrolments, MAX_ENROLMENTS);
        // a new client: refused for now, and one place of a client holding two is closed for it
        let (server, _new) = connection();
        assert!(matches!(
            budget.acquire_enrolment(client(9), &server),
            Err(Error::Capacity)
        ));
        let shut: Vec<usize> = held
            .iter()
            .enumerate()
            .filter(|(_, (_, _, c))| closed(c))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(shut.len(), 1, "one place closed");
        assert!(
            !closed(&honest) && !closed(&other),
            "a client within a place of the newcomer keeps its own"
        );
        // its retries close nothing more while the closed place is not yet free
        for _ in 0..5 {
            assert!(matches!(
                budget.acquire_enrolment(client(9), &server),
                Err(Error::Capacity)
            ));
        }
        assert_eq!(held.iter().filter(|(_, _, c)| closed(c)).count(), 1);
        // the closed enrolment's thread lets its place go: the newcomer takes it (it was held for it)
        let victim = held.remove(shut[0]);
        drop(victim);
        assert_eq!(budget.usage().unwrap().enrolments, MAX_ENROLMENTS - 1);
        let _placed = budget.acquire_enrolment(client(9), &server).unwrap();
        assert_eq!(budget.usage().unwrap().enrolments, MAX_ENROLMENTS);
        assert_eq!(held.iter().filter(|(_, _, c)| closed(c)).count(), 0);
        assert!(!closed(&honest));
        drop(honest_permit);
    }
    #[test]
    fn with_no_client_two_beyond_the_oldest_place_of_another_client_is_closed() {
        let budget = ListenerBudget::default();
        let mut held = Vec::new();
        // sixteen clients with one place each
        for n in 1..=16 {
            let (server, client_end) = connection();
            held.push((
                n,
                budget.acquire_enrolment(client(n), &server).unwrap(),
                client_end,
            ));
        }
        // client 1 at its share's first place may not close its own; it closes the oldest of another (client 2's)
        let (server, _c) = connection();
        assert!(matches!(
            budget.acquire_enrolment(client(1), &server),
            Err(Error::Capacity)
        ));
        let shut: Vec<u8> = held
            .iter()
            .filter(|(_, _, c)| closed(c))
            .map(|(n, _, _)| *n)
            .collect();
        assert_eq!(shut, [2]);
        // its retries close nothing more
        for _ in 0..3 {
            assert!(matches!(
                budget.acquire_enrolment(client(1), &server),
                Err(Error::Capacity)
            ));
        }
        assert_eq!(held.iter().filter(|(_, _, c)| closed(c)).count(), 1);
        // a client at its share closes nothing
        let (server2, _d) = connection();
        let _second = {
            held.retain(|(n, _, _)| *n != 2);
            budget.acquire_enrolment(client(1), &server).unwrap()
        };
        assert!(matches!(
            budget.acquire_enrolment(client(1), &server2),
            Err(Error::Capacity)
        ));
        assert_eq!(held.iter().filter(|(_, _, c)| closed(c)).count(), 0);
    }
    #[test]
    fn a_client_over_its_rate_closes_nothing() {
        let budget = ListenerBudget::default();
        let mut held = Vec::new();
        for n in 1..=8 {
            for _ in 0..2 {
                let (server, client_end) = connection();
                held.push((
                    budget.acquire_enrolment(client(n), &server).unwrap(),
                    client_end,
                ));
            }
        }
        // a client that used its eight admissions of this second (other connections) is refused before any closing
        let mut others = Vec::new();
        for _ in 0..4 {
            others.push(budget.acquire(client(30), false).unwrap());
        }
        drop(others);
        for _ in 0..4 {
            let _ = budget.acquire(client(30), false).unwrap();
        }
        let (server, _c) = connection();
        assert!(matches!(
            budget.acquire_enrolment(client(30), &server),
            Err(Error::Capacity)
        ));
        assert_eq!(
            held.iter().filter(|(_, c)| closed(c)).count(),
            0,
            "nothing closed past the rate"
        );
    }
    #[test]
    fn proved_successor_waits_for_the_previous_registry_slot_without_extending_deadline() {
        let (_temp, _, mut authority, files) = crate::enrollment::tests::setup();
        let worker = crate::enrollment::tests::enrolled(
            &mut authority,
            &files,
            crate::Role::Worker,
            "successor",
        );
        let budget = ListenerBudget::default();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        for expires in [false, true] {
            let held = budget
                .reconnect("127.0.0.1".parse().unwrap(), worker.node(), None)
                .unwrap();
            std::thread::scope(|threads| {
                let client = threads.spawn(|| {
                    crate::reconnect::client(
                        TcpStream::connect(listener.local_addr().unwrap()).unwrap(),
                        &worker,
                        authority.identity.node(),
                        Instant::now() + Duration::from_secs(2),
                    )
                    .unwrap()
                });
                let deadline = Instant::now() + Duration::from_secs(2);
                let original = loop {
                    assert!(listener.try_accept_registry(&authority).unwrap().is_none());
                    if let Some(probe) = budget
                        .1
                        .lock()
                        .unwrap()
                        .iter()
                        .find(|p| p.verified == Some(worker.node()))
                    {
                        break probe.deadline;
                    }
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(1));
                };
                let socket = client.join().unwrap();
                assert_eq!(budget.usage().unwrap().connections, 1);
                assert!(listener.try_accept_registry(&authority).unwrap().is_none());
                assert_eq!(budget.1.lock().unwrap().front().unwrap().deadline, original);
                if expires {
                    budget.1.lock().unwrap().front_mut().unwrap().deadline = Instant::now();
                }
                drop(held);
                let admitted = listener.try_accept_registry(&authority).unwrap();
                assert_eq!(admitted.is_some(), !expires);
                drop(admitted);
                drop(socket);
                assert_eq!(budget.usage().unwrap().connections, 0);
                assert_eq!(budget.usage().unwrap().pending_admissions, 0);
            });
        }
    }

    /// A machine that lost its power leaves a connection that looks open here. Started again, it
    /// proves its key on another one: the old one is closed at once, and no other machine's is.
    #[test]
    fn a_machine_that_connects_anew_ends_its_earlier_connection_and_no_other() {
        use std::io::Read as _;
        let budget = ListenerBudget::default();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let ip = IpAddr::from([127, 0, 0, 1]);
        let [one, other] = [1, 2].map(|n| {
            format!("00000000-0000-4000-8000-{n:012x}")
                .parse::<starlings_protocol::NodeId>()
                .unwrap()
        });
        let connect = || {
            let theirs = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            theirs.set_nonblocking(true).unwrap();
            (theirs, listener.accept().unwrap().0)
        };
        let (mut earlier, ours) = connect();
        let place = budget.reconnect(ip, one, Some(&ours)).unwrap();
        let (mut beside, others) = connect();
        let _beside = budget.reconnect(ip, other, Some(&others)).unwrap();
        let open = |theirs: &mut TcpStream| {
            let read = theirs.read(&mut [0]);
            matches!(read, Err(e) if e.kind() == std::io::ErrorKind::WouldBlock)
        };
        assert!(open(&mut earlier) && open(&mut beside));
        let (mut anew, ours_anew) = connect();
        assert!(budget.reconnect(ip, one, Some(&ours_anew)).is_err());
        let deadline = Instant::now() + Duration::from_secs(5);
        while open(&mut earlier) {
            assert!(Instant::now() < deadline, "the earlier one stays open");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(open(&mut anew) && open(&mut beside));
        // (the place is free as the thread that served the earlier one ends)
        drop((place, ours));
        let _place = budget.reconnect(ip, one, Some(&ours_anew)).unwrap();
        assert_eq!(budget.usage().unwrap().connections, 2);
    }

    /// #1192: a few addresses cannot use the whole second's admissions and leave a newcomer none.
    #[test]
    fn a_seconds_admissions_are_shared_among_the_addresses_and_a_newcomer_has_one() {
        let budget = ListenerBudget::default();
        let take = |n: u8| {
            let mut got = 0;
            while budget.acquire(IpAddr::from([10, 0, 0, n]), false).is_ok() {
                got += 1;
                assert!(got <= 64, "no bound");
            }
            got
        };
        // (each permit is dropped at once: only the rate is held)
        assert_eq!(
            [take(1), take(2), take(3), take(4)],
            [ADMISSIONS_PER_ADDRESS; 4]
        );
        assert_eq!(budget.0.lock().unwrap().admitted, ADMISSIONS_A_SECOND);
        // the window is used up: a fifth address still has its one admission, and no second one
        assert_eq!(take(5), 1);
        assert_eq!(take(1), 0);
        // every newcomer after it too, up to the newcomers' own count
        let later: usize = (6..=40).map(take).sum();
        assert_eq!(later, NEWCOMER_ADMISSIONS - 1);
        assert_eq!(take(41), 0);
    }

    /// #1192: a full address table has room for a newcomer where an address in it has nothing open: that address's row, kept only for
    /// its count of this second, is given up.
    #[test]
    fn a_full_address_table_makes_room_for_a_newcomer_from_an_idle_row() {
        let budget = ListenerBudget::default();
        // 31 addresses hold a connection from an earlier second
        let held: Vec<_> = (1..=31)
            .map(|n| budget.acquire(IpAddr::from([10, 0, 0, n]), false).unwrap())
            .collect();
        budget.0.lock().unwrap().window = Instant::now() - Duration::from_secs(2);
        // 33 more come and go in this second: the table is full, 31 rows with a connection and 33 with none
        for n in 1..=33u8 {
            drop(budget.acquire(IpAddr::from([10, 0, 1, n]), false).unwrap());
        }
        assert_eq!(budget.usage().unwrap().tracked_addresses, TRACKED_ADDRESSES);
        // a newcomer is let in, an idle row making room; the rows that hold a connection all stay
        let newcomer = budget.acquire(IpAddr::from([10, 0, 2, 1]), false).unwrap();
        let state = budget.0.lock().unwrap();
        assert_eq!(state.peers.len(), TRACKED_ADDRESSES);
        assert!((1..=31).all(|n| state.peers.contains_key(&IpAddr::from([10, 0, 0, n]))));
        assert!(state.peers.contains_key(&IpAddr::from([10, 0, 2, 1])));
        drop(state);
        drop(newcomer);
        drop(held);
        assert_eq!(budget.usage().unwrap().connections, 0);
    }

    #[test]
    fn admission_caps_and_release_are_shared() {
        let budget = ListenerBudget::default();
        let mut held = Vec::new();
        for n in 1..=32 {
            let ip = IpAddr::from([10, 0, 0, n]);
            held.push(budget.acquire(ip, n <= 8).unwrap());
        }
        assert_eq!(budget.usage().unwrap().connections, 32);
        assert!(matches!(
            budget.acquire(IpAddr::from([10, 0, 1, 1]), false),
            Err(Error::Capacity)
        ));
        drop(held);
        assert_eq!(budget.usage().unwrap().connections, 0);
        // Closing connections does not reset the rate budget: an address that has had its admission of this second is refused, the
        // window being used up; one that has had none is still let in (#1192).
        assert!(matches!(
            budget.acquire(IpAddr::from([10, 0, 0, 1]), false),
            Err(Error::Capacity)
        ));
        assert!(budget.acquire(IpAddr::from([10, 0, 1, 1]), false).is_ok());
        assert!(matches!(
            budget.acquire(IpAddr::from([10, 0, 1, 1]), false),
            Err(Error::Capacity)
        ));
        let budget = ListenerBudget::default();
        let held: Vec<_> = (1..=8)
            .map(|n| budget.acquire(IpAddr::from([10, 0, 0, n]), true).unwrap())
            .collect();
        assert!(matches!(
            budget.acquire(IpAddr::from([10, 0, 0, 9]), true),
            Err(Error::Capacity)
        ));
        drop(held);
    }
}

#[cfg(test)]
mod peer_deadline_tests {
    use super::*;
    use crate::enrollment::tests::setup;
    #[test]
    fn idle_bootstrap_times_out_and_releases_handshake_admission() {
        let (_temp, _, authority, _) = setup();
        let budget = ListenerBudget::default();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        std::io::Write::write_all(&mut client, &[22]).unwrap();
        let mut incoming = listener.accept().unwrap();
        incoming.deadline = Instant::now() + Duration::from_millis(100);
        assert_eq!(budget.usage().unwrap().handshakes, 1);
        let start = Instant::now();
        assert!(incoming.enroll(&authority).is_err());
        assert!(start.elapsed() < Duration::from_secs(1));
        assert_eq!(budget.usage().unwrap().connections, 0);
        assert_eq!(budget.usage().unwrap().handshakes, 0);
    }
}
