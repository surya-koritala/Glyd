//! Admission limits shared within a listener class; admin and client budgets are separate.
use crate::{Authority, Channel, Error, Identity, PeerStream, PendingEnrollment, Result, Trust};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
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
);
struct State {
    window: Instant,
    admitted: usize,
    /// the approved peers' connections of this window, and the most of them (`APPROVED_A_SECOND`)
    approved: usize,
    approved_most: usize,
    active: usize,
    handshakes: usize,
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
    registry: BTreeSet<starlings_protocol::NodeId>,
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
                handshakes: 0,
                enrolments: 0,
                enrolling: BTreeMap::new(),
                inflight: VecDeque::new(),
                next_enrolment: 0,
                pending: Vec::new(),
                peers: BTreeMap::new(),
                registry: BTreeSet::new(),
                per_ip: per_ip.clamp(1, MAX_CONNECTIONS),
            })),
            Arc::new(Mutex::new(VecDeque::new())),
        )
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
    /// Whether the port takes no connection now: as many handshakes are in progress as it makes at once, or approved peers have made
    /// all their connections of this second. The next ones wait where they came in, until a handshake ends or the second is over.
    fn rests(&self) -> Result<bool> {
        let s = self.0.lock().map_err(|_| Error::Denied)?;
        Ok(s.handshakes >= MAX_HANDSHAKES
            || s.approved >= s.approved_most && s.window.elapsed() < Duration::from_secs(1))
    }
    fn reconnect(&self, ip: IpAddr, node: starlings_protocol::NodeId) -> Result<Permit> {
        let ip = client_key(ip);
        let mut state = self.0.lock().map_err(|_| Error::Denied)?;
        if state.registry.len() >= 63 || !state.registry.insert(node) {
            return Err(Error::Capacity);
        }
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
            handshakes: s.handshakes,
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
            || (handshake && s.handshakes >= MAX_HANDSHAKES)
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
        s.handshakes += usize::from(handshake);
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
        if state.registry.len() >= 63 || !state.registry.insert(node) {
            return Err(Error::Capacity);
        }
        state.active -= 1;
        state.handshakes -= usize::from(self.handshake);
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
                s.handshakes -= usize::from(self.handshake);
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
        let Some(window) = self.counted.take() else {
            return;
        };
        if let Ok(mut s) = self.budget.0.lock() {
            if s.window == window {
                s.admitted -= 1;
                if let Some((_, rate)) = s.peers.get_mut(&self.ip) {
                    *rate -= 1;
                }
            }
            s.approved += 1;
        }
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
            s.handshakes -= usize::from(self.handshake);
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
    budget: ListenerBudget,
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
                        Some(node) => self.budget.reconnect(ip, node),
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
        Ok(Self { listener, budget })
    }
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.listener.local_addr()?)
    }
    pub fn try_accept(&self) -> Result<Option<IncomingPeer>> {
        if self.budget.rests()? {
            return Ok(None);
        }
        match self.listener.accept() {
            Ok((socket, peer)) => match self.accepted(socket, peer) {
                Ok(peer) => Ok(Some(peer)),
                Err(Error::Transport | Error::Denied) => Ok(None),
                Err(error) => Err(error),
            },
            Err(e) if transient_accept(&e) => Ok(None),
            Err(e) => Err(e.into()),
        }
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
    /// Worker-side generation TLS; the worker retains only its own enrolled identity.
    /// The connecting address, for a caller that admits only known peers before any handshake.
    pub fn peer_ip(&self) -> Option<std::net::IpAddr> {
        self.socket.peer_addr().ok().map(|a| a.ip())
    }
    /// A shorter handshake deadline than the listener's.
    pub fn within(mut self, limit: Duration) -> Self {
        self.deadline = self.deadline.min(Instant::now() + limit);
        self
    }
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

    /// A port makes eight handshakes at once. What connects meanwhile waits, and is taken as soon as one of them ends.
    #[test]
    fn a_connection_waits_for_one_of_the_handshakes_in_progress_to_end() {
        let budget = ListenerBudget::with_share(MAX_CONNECTIONS);
        budget.one_second();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let address = listener.local_addr().unwrap();
        let clients: Vec<_> = (0..=MAX_HANDSHAKES)
            .map(|_| TcpStream::connect(address).unwrap())
            .collect();
        let mut in_progress: Vec<_> = (0..MAX_HANDSHAKES)
            .map(|n| {
                listener
                    .try_accept()
                    .unwrap()
                    .unwrap_or_else(|| panic!("{n}"))
            })
            .collect();
        let ninth = |now: &str| {
            let of = listener.try_accept().map(|taken| taken.is_some());
            assert_eq!(of, Ok(false), "the ninth connection, {now}");
            assert!(
                !closed(&clients[MAX_HANDSHAKES]),
                "the ninth is dropped, {now}"
            );
        };
        ninth("while eight handshakes are in progress");
        ninth("and again");
        assert_eq!(budget.usage().unwrap().handshakes, MAX_HANDSHAKES);
        drop(in_progress.pop());
        let taken = listener.try_accept().map(|taken| taken.is_some());
        assert_eq!(
            taken,
            Ok(true),
            "the ninth, once one of the eight has ended"
        );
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
                .reconnect("127.0.0.1".parse().unwrap(), worker.node())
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
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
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
