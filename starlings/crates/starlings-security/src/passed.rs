//! A request to the cluster's API, asked at a machine that does not coordinate (#582). The machine
//! passes it to the coordinator over the cluster's authenticated channel and passes the answer
//! back, so a client asks its own machine and need not know which one coordinates.
//!
//! The machine decides nothing. The coordinator puts the request to its own API's listener, as any
//! program on the coordinator's machine would, and the token is checked there. What a machine of
//! the cluster gets by it is a refusal, unless its client holds a token.
use crate::{
    Channel, ClientToken, EnrollmentReader, Error, Identity, IncomingClient, IncomingPeer,
    Invitation, PrivateDir, Result, Role, Trust,
    client::{MAX_BODY, REFUSED_BUSY},
    send,
    tokens::{CLUSTER_PATH, FRONT_PATH},
    transport,
};
use serde::{Deserialize, Serialize};
use starlings_protocol::Version;
use std::{
    io::{ErrorKind, Read, Write},
    net::{SocketAddr, TcpStream},
    time::{Duration, Instant},
};

/// How long one coordinator's address is tried.
const CONNECT: Duration = Duration::from_secs(2);
/// How often a side that waits for more of an answer looks whether the other is still there.
const LOOK: Duration = Duration::from_millis(250);
/// How long one write to a client that reads slowly may take.
const WRITE: Duration = Duration::from_secs(10);

/// What a request is made of. Its body follows, `body` bytes.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Passed {
    pub(crate) version: Version,
    pub(crate) method: String,
    pub(crate) path: String,
    /// The client's. None: the machine itself asks what the coordinator serves
    /// (`tokens::FRONT_PATH`) and what the cluster is (`tokens::CLUSTER_PATH`), and nothing else.
    pub(crate) token: Option<ClientToken>,
    pub(crate) body: u32,
}
/// The head of a request put to the coordinator's own API at `api`.
pub(crate) fn head(
    api: SocketAddr,
    method: &str,
    path: &str,
    token: &ClientToken,
    body: usize,
) -> String {
    let mut head = format!(
        "{method} {path} HTTP/1.1\r\nHost: {api}\r\nAuthorization: Bearer {}\r\n",
        token.bearer()
    );
    if body > 0 {
        head += &format!("Content-Type: application/json\r\nContent-Length: {body}\r\n");
    }
    head + "\r\n"
}
/// The body of the answer where nothing takes a passed request (`REFUSED_BUSY`).
pub(crate) fn nobody() -> &'static [u8] {
    let end = REFUSED_BUSY.windows(4).position(|w| w == b"\r\n\r\n");
    end.map_or(&[], |end| &REFUSED_BUSY[end + 4..])
}

/// A peer whose machine lost its power says nothing: the system asks it, and ends the connection
/// after about 40 s.
pub(crate) fn keep_alive(socket: &TcpStream) -> Result<()> {
    let every = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(10))
        .with_interval(Duration::from_secs(3));
    Ok(socket2::SockRef::from(socket).set_tcp_keepalive(&every)?)
}
/// Whether the other end of `socket`, which has sent all it may, is still there.
fn there(socket: &TcpStream) -> bool {
    let looked = socket
        .set_nonblocking(true)
        .and_then(|()| socket.peek(&mut [0]));
    let set = socket.set_nonblocking(false).is_ok();
    // (one request only: more bytes are refused, as at the API's listener)
    set && matches!(looked, Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted))
}
/// Copies `from` to `to` as it comes until it ends. `from` gives up a read after `LOOK`; `look`
/// then says whether the reader is still there.
fn copy(
    mut read: impl FnMut(&mut [u8]) -> std::io::Result<usize>,
    mut write: impl FnMut(&[u8]) -> std::io::Result<()>,
    look: impl Fn() -> bool,
) -> Result<()> {
    let mut bytes = [0; 16 * 1024];
    loop {
        match read(&mut bytes) {
            Ok(0) => return Ok(()),
            Ok(n) => write(&bytes[..n])?,
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                if !look() {
                    return Err(Error::Transport);
                }
            }
            Err(e) if e.kind() == ErrorKind::Interrupted => (),
            Err(e) => return Err(e.into()),
        }
    }
}

/// Where a coordinator's API answers a chat request that a machine of the cluster passes
/// (`PassedChat`): as it answers one at `/v1/chat/completions`, and each piece of a stream says the
/// tokens it is of (`ClientStream::event_of`). Only for what `IncomingPeer::passed` brings, from a
/// machine it authenticated: the API takes it with this process's own name after it
/// (`passed_path`), and no client's request.
const PASSED_PATH: &str = "/v1/cluster/answers";
/// Whether a request to this process's API is a chat request that a machine passes, by its path.
pub fn is_passed(path: &str) -> bool {
    // (the digests: how much of a guess is right is not to be timed)
    let digest = |path: &str| starlings_protocol::byte_digest(path.as_bytes());
    digest(path) == digest(passed_path())
}
/// The path at which this process's API takes a passed chat request. Its last part is drawn once a
/// process and said to no one.
pub(crate) fn passed_path() -> &'static str {
    static PATH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    PATH.get_or_init(|| {
        let name = || uuid::Uuid::new_v4().simple().to_string();
        format!("{PASSED_PATH}/{}{}", name(), name())
    })
}
const CHAT_PATH: &str = "/v1/chat/completions";
/// A chat request as a machine of the cluster passes it.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassedChat {
    pub request: serde_json::Value,
    pub begun: Option<Begun>,
}
/// What a client has of an answer whose coordinator was lost: another goes on after it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Begun {
    pub id: String,
    pub created: i64,
    /// The tokens of the prompt, and of the answer so far.
    pub prompt: u32,
    pub made: Vec<u32>,
}
/// What a passed stream's piece is of, in a comment line of its own event.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Made {
    pub(crate) prompt: u32,
    pub(crate) tokens: Vec<u32>,
}
pub(crate) const MADE: &[u8] = b": made ";

/// How long an answer whose coordinator was lost waits for one that goes on with it: the time
/// until the standby takes over, plans again and has loaded its layers, or until the first is
/// back.
const HOLD: Duration = Duration::from_secs(300);
/// How often a request is asked for again after a coordinator that took it was lost. No more: one
/// that itself stops a coordinator would stop it each time.
const AGAIN: u32 = 2;
/// How often the coordinators are tried meanwhile, and how often the client hears that its
/// request waits.
const TRY: Duration = Duration::from_millis(500);
const SAY: Duration = Duration::from_secs(10);
/// The most bytes of a reply's head, and of one event or a reply that is no stream.
const MOST_HEAD: usize = 8 * 1024;
const MOST_PIECE: usize = 2 * starlings_protocol::MAX_JSON_BYTES;

/// How one coordinator's part of an answer ended, the client there still.
enum Part {
    /// The client has the whole answer.
    Whole,
    /// A reply that is no stream, whole and not given to the client: its status and its bytes.
    Reply(u16, Vec<u8>),
    /// The coordinator was lost before the end; `began`: after a stream's head.
    Lost { began: bool },
}
/// A client whose request is passed on, and what it has of the answer.
struct Relay {
    client: TcpStream,
    looks: TcpStream,
    /// Whether a stream's head was sent to the client.
    streams: bool,
    begun: Option<Begun>,
    /// Whether the answer's last piece was sent, with only the stream's end to come.
    finished: bool,
    said: Instant,
}
impl Relay {
    fn send(&mut self, bytes: &[u8]) -> Result<()> {
        self.client.write_all(bytes)?;
        self.said = Instant::now();
        Ok(())
    }
    /// Whether the client is there; one whose stream says nothing for long is told that it waits.
    fn look(&mut self) -> Result<()> {
        if !there(&self.looks) {
            return Err(Error::Transport);
        }
        if self.streams && self.said.elapsed() >= SAY {
            self.send(b": waiting\n\n")?;
        }
        Ok(())
    }
    /// One coordinator's part of the answer, given to the client as it comes. An error: the
    /// client is gone, or what came is no answer.
    fn part(&mut self, wire: &mut transport::Wire) -> Result<Part> {
        let (mut got, mut bytes) = (Vec::new(), [0; 16 * 1024]);
        let mut began = false;
        loop {
            wire.set_deadline(Instant::now() + LOOK);
            match wire.read(&mut bytes) {
                Ok(0) => return Ok(Part::Lost { began }),
                Ok(n) => got.extend_from_slice(&bytes[..n]),
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    self.look()?;
                    continue;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(_) => return Ok(Part::Lost { began }),
            }
            if !began {
                let Some(head) = Head::of(&got)? else {
                    continue;
                };
                if !head.streams {
                    if got.len() < head.end + head.body {
                        continue;
                    }
                    return Ok(Part::Reply(head.status, got));
                }
                let rest = got.split_off(head.end);
                if !self.streams {
                    self.send(&got)?;
                    self.streams = true;
                }
                (got, began) = (rest, true);
            }
            // (whole events only: of one cut off by the loss the client has nothing)
            while let Some(end) = got.windows(2).position(|w| w == b"\n\n") {
                let rest = got.split_off(end + 2);
                let ended = self.event(&got)?;
                got = rest;
                if ended {
                    return Ok(Part::Whole);
                }
            }
            if got.len() > MOST_PIECE {
                return Err(Error::Capacity);
            }
        }
    }
    /// One event of the stream for the client, without the line that is for this machine; whether
    /// it is the last.
    fn event(&mut self, event: &[u8]) -> Result<bool> {
        let (mut out, mut made) = (Vec::with_capacity(event.len()), None);
        let (mut data, mut failed) = (None, false);
        for line in event.split_inclusive(|b| *b == b'\n') {
            if let Some(line) = line.strip_prefix(MADE) {
                made = Some(serde_json::from_slice::<Made>(line)?);
                continue;
            }
            data = line.strip_prefix(b"data: ").or(data);
            failed |= line.starts_with(b"event: error");
            out.extend_from_slice(line);
        }
        self.send(&out)?;
        let Some(data) = data.map(<[u8]>::trim_ascii) else {
            return Ok(false);
        };
        if failed || data == b"[DONE]" {
            return Ok(true);
        }
        let Some(made) = made else {
            self.finished = true;
            return Ok(false);
        };
        if self.begun.is_none() {
            let chunk = starlings_protocol::parse_json(data)?;
            self.begun = Some(Begun {
                id: chunk["id"].as_str().ok_or(Error::Invalid)?.to_owned(),
                created: chunk["created"].as_i64().ok_or(Error::Invalid)?,
                prompt: 0,
                made: Vec::new(),
            });
        }
        if let Some(begun) = &mut self.begun {
            begun.prompt = made.prompt;
            begun.made.extend(made.tokens);
        }
        Ok(false)
    }
    /// The answer's end where no coordinator goes on with it: `reply`, one's refusal, or words of
    /// this machine's.
    fn end(&mut self, reply: Option<&[u8]>) -> Result<()> {
        if !self.streams {
            return self.send(reply.unwrap_or(REFUSED_BUSY));
        }
        let body = |reply: &[u8]| {
            let end = reply.windows(4).position(|w| w == b"\r\n\r\n");
            end.map_or(Vec::new(), |end| reply[end + 4..].to_vec())
        };
        self.send(
            &[
                b"event: error\ndata: ",
                &body(reply.unwrap_or(REFUSED_BUSY))[..],
                b"\n\n",
            ]
            .concat(),
        )
    }
}
/// A reply's head.
pub(crate) struct Head {
    pub(crate) status: u16,
    pub(crate) streams: bool,
    /// Where the head ends, and the bytes of the body after it.
    pub(crate) end: usize,
    pub(crate) body: usize,
}
impl Head {
    /// None until all of it is there.
    pub(crate) fn of(bytes: &[u8]) -> Result<Option<Self>> {
        let mut headers = [httparse::EMPTY_HEADER; 16];
        let mut reply = httparse::Response::new(&mut headers);
        let httparse::Status::Complete(end) = reply.parse(bytes).map_err(|_| Error::Invalid)?
        else {
            return if bytes.len() > MOST_HEAD {
                Err(Error::Capacity)
            } else {
                Ok(None)
            };
        };
        let header = |name: &str| {
            let mut all = reply.headers.iter();
            all.find(|h| h.name.eq_ignore_ascii_case(name))
                .and_then(|h| std::str::from_utf8(h.value).ok())
        };
        let streams = header("content-type").is_some_and(|t| t.starts_with("text/event-stream"));
        let body = match header("content-length") {
            Some(length) => length.parse().map_err(|_| Error::Invalid)?,
            None if streams => 0,
            None => return Err(Error::Invalid),
        };
        if body > MOST_PIECE {
            return Err(Error::Capacity);
        }
        Ok(Some(Self {
            status: reply.code.ok_or(Error::Invalid)?,
            streams,
            end,
            body,
        }))
    }
}

impl IncomingClient {
    /// Passes this request to the cluster's coordinator, at the first of `coordinators` that takes
    /// it, and its answer back. `state` holds this machine's identity and the coordinator's
    /// certificate. A client is told where no coordinator takes it: 503, try again.
    ///
    /// An answer whose coordinator is lost waits here for the one that coordinates next, and goes
    /// on there after the tokens the client has: the client gets one whole answer. One of which it
    /// has nothing yet is asked for again from its start.
    pub fn pass(mut self, state: &PrivateDir, coordinators: &[SocketAddr]) -> Result<SocketAddr> {
        let read = self.read_with(|_| Ok(()));
        let (method, path, token, body) = match read {
            Ok(read) => read,
            Err(error) => {
                let _ = self.refuse(&error, false, None);
                return Err(error);
            }
        };
        // (the machines' own path, which no client asks at)
        if path.starts_with(PASSED_PATH) {
            let _ = self.refuse(&Error::Invalid, false, None);
            return Err(Error::Invalid);
        }
        // (a body that is no JSON, or too long to pass with what goes with it, goes as it came:
        // the coordinator refuses the one and answers the other)
        let wrap = |begun: &Option<Begun>| -> Result<Vec<u8>> {
            let begun = serde_json::to_vec(begun)?;
            Ok([b"{\"request\":", &body[..], b",\"begun\":", &begun, b"}"].concat())
        };
        let chat = method == "POST"
            && path == CHAT_PATH
            && starlings_protocol::parse_json(&body).is_ok()
            && wrap(&None)?.len() <= MAX_BODY;
        let mut asked = if chat { wrap(&None)? } else { body.clone() };
        let mut request = Passed {
            version: Version,
            method,
            path: if chat { PASSED_PATH.to_owned() } else { path },
            token: Some(token),
            body: asked.len() as u32,
        };
        self.socket.set_write_timeout(Some(WRITE))?;
        let mut relay = Relay {
            looks: self.socket.try_clone()?,
            client: self.socket,
            streams: false,
            begun: None,
            finished: false,
            said: Instant::now(),
        };
        let mut lost: Option<Instant> = None;
        let mut again = 0;
        loop {
            for address in coordinators {
                let Ok(mut wire) = connect(state, *address, &request, &asked) else {
                    continue;
                };
                let part = relay.part(&mut wire)?;
                // (the client has shown a good token)
                if matches!(part, Part::Whole | Part::Reply(200..300, _)) {
                    self.permit.uncounted();
                }
                match part {
                    Part::Whole => return Ok(*address),
                    // (one that does not serve the cluster yet)
                    Part::Reply(503 | 504, _) if lost.is_some() => (),
                    Part::Reply(_, reply) => {
                        relay.end(Some(&reply))?;
                        return Ok(*address);
                    }
                    Part::Lost { .. } if relay.finished => {
                        relay.send(b"data: [DONE]\n\n")?;
                        return Ok(*address);
                    }
                    Part::Lost { began } => {
                        // (each that took the request counts, also one lost before its first
                        // word: the request itself may be what stops it)
                        again += 1;
                        if began {
                            lost = None;
                            asked = wrap(&relay.begun)?;
                            request.body = asked.len() as u32;
                        }
                        lost.get_or_insert_with(Instant::now);
                        if !chat || again > AGAIN || asked.len() > MAX_BODY {
                            relay.end(None)?;
                            return Err(Error::Transport);
                        }
                    }
                }
            }
            if lost.is_none_or(|at| at.elapsed() >= HOLD) {
                relay.end(None)?;
                return Err(Error::Transport);
            }
            relay.look()?;
            std::thread::sleep(TRY);
        }
    }
}
/// The coordinator at `address`, with the request sent to it.
fn connect(
    state: &PrivateDir,
    address: SocketAddr,
    request: &Passed,
    body: &[u8],
) -> Result<transport::Wire> {
    let mut wire = coordinator(state, address, Channel::Api.alpn())?;
    send(&mut wire, request)?;
    wire.write_all(body)?;
    wire.flush()?;
    Ok(wire)
}
/// The coordinator at `address`, on a channel of its own (`alpn`), as the machine whose identity
/// is in `state`.
pub(crate) fn coordinator(
    state: &PrivateDir,
    address: SocketAddr,
    alpn: &'static [u8],
) -> Result<transport::Wire> {
    // (read each time: this machine's certificate is renewed while it serves)
    let identity = Identity::load(state, "identity.json")?;
    let coordinator = Invitation::load(state, "bootstrap.json")?;
    coordinator.verify_identity(&identity)?;
    let trust = Trust {
        ca: coordinator.ca.clone(),
        cluster: identity.cluster(),
        members: vec![coordinator.coordinator.clone()],
        access: None,
    };
    let socket = crate::network::connect(address, None, CONNECT)?;
    keep_alive(&socket)?;
    let mut wire = transport::client_until(
        socket,
        &trust,
        &coordinator.coordinator,
        Some(&identity),
        alpn,
        Instant::now() + CONNECT,
    )?;
    wire.reset_deadline();
    Ok(wire)
}

impl IncomingPeer {
    /// Answers a request that a machine of the cluster passes (`IncomingClient::pass`) with what
    /// this coordinator's API at `api`, on its own loopback, answers. A machine that is no member,
    /// or is no more, is refused, and its connection ends as it is revoked. `says`: the record at
    /// one of the two paths a machine asks for itself, what this coordinator serves and the
    /// cluster it sees.
    pub fn passed(
        self,
        reader: &EnrollmentReader,
        api: SocketAddr,
        says: impl FnOnce(&str) -> Option<Vec<u8>>,
    ) -> Result<()> {
        if !api.ip().is_loopback() {
            return Err(Error::Denied);
        }
        let trust = reader.trust()?;
        let mut peer = self.authenticate(&reader.identity, &trust, Channel::Api)?;
        if !matches!(peer.role(), Role::Worker | Role::Controller) {
            return Err(Error::Denied);
        }
        let there_still = peer.socket()?;
        keep_alive(&there_still)?;
        let request: Passed = peer.receive_record()?;
        // (each goes into a line of the request made here)
        if !matches!(request.method.as_str(), "GET" | "POST")
            || !request.path.starts_with('/')
            || !request.path.bytes().all(|b| b.is_ascii_graphic())
            || request.body as usize > MAX_BODY
        {
            return Err(Error::Invalid);
        }
        let Some(token) = &request.token else {
            let asks = matches!(request.path.as_str(), FRONT_PATH | CLUSTER_PATH);
            if request.method != "GET" || !asks || request.body != 0 {
                return Err(Error::Denied);
            }
            match says(&request.path) {
                Some(body) => {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                        body.len()
                    );
                    peer.write_all(&[head.as_bytes(), &body].concat())?;
                }
                None => peer.write_all(REFUSED_BUSY)?,
            }
            return peer.finish();
        };
        let mut body = vec![0; request.body as usize];
        peer.frame_until(Instant::now() + crate::listener::REQUEST_TIME, |peer| {
            Ok(peer.read_exact(&mut body)?)
        })?;
        let mut asked = match TcpStream::connect_timeout(&api, CONNECT) {
            Ok(asked) => asked,
            Err(_) => {
                peer.write_all(REFUSED_BUSY)?;
                return peer.finish();
            }
        };
        let path = if request.path == PASSED_PATH {
            passed_path()
        } else {
            &request.path
        };
        let head = head(api, &request.method, path, token, body.len());
        asked.set_write_timeout(Some(WRITE))?;
        asked.write_all(&[head.as_bytes(), &body].concat())?;
        asked.set_read_timeout(Some(LOOK))?;
        copy(
            |bytes| asked.read(bytes),
            |bytes| {
                peer.write_all(bytes)?;
                peer.flush()
            },
            || there(&there_still),
        )?;
        peer.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Action, Authority, ClientListener, ListenerBudget, PeerListener, Scope,
        enrollment::tests::{enrolled, setup},
    };
    use std::sync::mpsc;

    /// A coordinator with its API, and one machine of its cluster.
    struct Cluster {
        _temp: tempfile::TempDir,
        authority: Authority,
        machine: PrivateDir,
        node: starlings_protocol::NodeId,
        scope: Scope,
        token: String,
        api: ClientListener,
        peers: PeerListener,
        door: ClientListener,
    }
    impl Cluster {
        fn new() -> Self {
            let (temp, _, mut authority, machine) = setup();
            let own = enrolled(&mut authority, &machine, Role::Worker, "bootstrap.json");
            own.save(&machine, "identity.json").unwrap();
            let client = enrolled(&mut authority, &machine, Role::Controller, "client.json");
            let scope = Scope {
                model: starlings_protocol::byte_digest(b"model"),
                action: Action::Infer,
            };
            let scopes = std::slice::from_ref(&scope);
            authority.set_permissions(client.node(), scopes).unwrap();
            let token = authority.issue_client_token(client.node(), scopes, 60);
            let any = SocketAddr::from(([127, 0, 0, 1], 0));
            let listen = || ClientListener::bind(any, ListenerBudget::default()).unwrap();
            Self {
                _temp: temp,
                machine,
                node: own.node(),
                scope,
                token: token.unwrap().bearer(),
                api: listen(),
                peers: PeerListener::bind(any, ListenerBudget::default()).unwrap(),
                door: listen(),
                authority,
            }
        }
        /// Asks at the machine with `token`; the coordinator's API answers with `answer`. The
        /// client's whole reply, and what the machine and the coordinator say of it.
        fn ask(
            &self,
            token: &str,
            coordinators: &[SocketAddr],
            answer: impl FnOnce(IncomingClient) + Send,
            client: impl FnOnce(TcpStream) -> String,
        ) -> (String, Result<SocketAddr>, Option<Result<()>>) {
            let door = self.door.local_addr().unwrap();
            let api = self.api.local_addr().unwrap();
            let reaches = coordinators.contains(&self.peers.local_addr().unwrap());
            std::thread::scope(|threads| {
                let machine = threads.spawn(|| {
                    let asked = self.door.accept().unwrap();
                    asked.pass(&self.machine, coordinators)
                });
                let coordinator = reaches.then(|| {
                    threads.spawn(|| {
                        let reader = self.authority.enrollment_reader().unwrap();
                        // (a machine that refuses its client passes nothing on)
                        let until = Instant::now() + Duration::from_secs(10);
                        let peer = loop {
                            if let Some(peer) = self.peers.try_accept().unwrap() {
                                break peer;
                            }
                            assert!(Instant::now() < until, "nothing was passed on");
                            std::thread::sleep(Duration::from_millis(5));
                        };
                        peer.passed(&reader, api, |_| None)
                    })
                });
                let mut socket = TcpStream::connect(door).unwrap();
                let wait = Some(Duration::from_secs(10));
                socket.set_read_timeout(wait).unwrap();
                socket
                    .write_all(
                        format!(
                            "POST /v1/chat/completions HTTP/1.1\r\nHost: {door}\r\n\
                             Authorization: Bearer {token}\r\nContent-Type: application/json\r\n\
                             User-Agent: a client\r\nContent-Length: 14\r\n\r\n{{\"asked\":\"it\"}}"
                        )
                        .as_bytes(),
                    )
                    .unwrap();
                threads.spawn(|| {
                    let until = Instant::now() + Duration::from_secs(5);
                    while Instant::now() < until {
                        if let Ok(Some(asked)) = self.api.try_accept() {
                            return answer(asked);
                        }
                        std::thread::sleep(Duration::from_millis(5));
                    }
                });
                let reply = client(socket);
                let coordinator = coordinator.map(|c| c.join().unwrap());
                (reply, machine.join().unwrap(), coordinator)
            })
        }
        fn here(&self) -> SocketAddr {
            self.peers.local_addr().unwrap()
        }
        fn answer(&self, asked: IncomingClient) {
            let admission = self.authority.client_admission();
            let request = asked.prepare_with_errors(&admission, &self.scope, |request| {
                assert_eq!(request.method, "POST");
                assert!(is_passed(&request.path));
                let passed = serde_json::json!({"request": {"asked": "it"}, "begun": null});
                assert_eq!(request.body, passed);
                Ok(())
            });
            if let Ok((_, response)) = request {
                response.json(br#"{"answered":true}"#).unwrap();
            }
        }
    }
    fn whole(mut socket: TcpStream) -> String {
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        reply
    }
    /// An address nothing listens at. The system gives this port to nobody; one that a listener has
    /// just let go may be another test's a moment later, which then gets this test's request.
    fn closed() -> SocketAddr {
        ([127, 0, 0, 1], 1).into()
    }

    /// A request asked at a machine is answered as at the coordinator's own API, at whichever of
    /// the two addresses coordinates; a token that is none is refused there, with its words.
    #[test]
    fn a_machine_passes_a_request_and_the_coordinator_admits_it() {
        let cluster = Cluster::new();
        let (reply, machine, coordinator) = cluster.ask(
            &cluster.token,
            &[closed(), cluster.here()],
            |asked| cluster.answer(asked),
            whole,
        );
        assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
        assert!(reply.ends_with(r#"{"answered":true}"#), "{reply}");
        assert_eq!(machine, Ok(cluster.here()));
        assert_eq!(coordinator, Some(Ok(())));
        let (reply, _, _) = cluster.ask(
            &"0".repeat(64),
            &[cluster.here()],
            |asked| cluster.answer(asked),
            whole,
        );
        assert!(reply.starts_with("HTTP/1.1 401 "), "{reply}");
    }
    /// The same at a machine that passes them on: all 64 are answered within one second.
    #[test]
    fn a_machine_passes_requests_however_many_come_in_a_second() {
        let cluster = Cluster::new();
        let ask = |token: &str| {
            // (a new second at the other two ports for each)
            cluster.api.budget.one_second();
            cluster.peers.budget.one_second();
            let answer = |asked| cluster.answer(asked);
            cluster.ask(token, &[cluster.here()], answer, whole).0
        };
        cluster.door.budget.one_second();
        for n in 0..2 * crate::listener::ADMISSIONS_A_SECOND {
            let reply = ask(&cluster.token);
            assert!(reply.starts_with("HTTP/1.1 200 "), "{n}: {reply}");
        }
        let door = cluster.door.local_addr().unwrap();
        assert!(!cluster.door.budget.knows(door.ip()));
        for n in 0..crate::listener::ADMISSIONS_PER_ADDRESS {
            let reply = ask(&"0".repeat(64));
            assert!(reply.starts_with("HTTP/1.1 401 "), "{n}: {reply}");
        }
        let _one_more = TcpStream::connect(door).unwrap();
        assert!(matches!(cluster.door.accept(), Err(Error::Capacity)));
    }
    /// Where no machine coordinates, or the one that does serves nothing yet, a client is told to
    /// ask again.
    #[test]
    fn a_client_is_told_where_nothing_coordinates() {
        let cluster = Cluster::new();
        let (reply, machine, _) = cluster.ask(&cluster.token, &[closed(), closed()], |_| (), whole);
        assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
        assert!(reply.contains("\r\nRetry-After: 5\r\n"), "{reply}");
        let body = reply.split_once("\r\n\r\n").unwrap().1;
        let said: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(said["error"]["retryable"], true);
        assert_eq!(machine, Err(Error::Transport));
        // (nothing listens where the coordinator's API should be)
        std::thread::scope(|threads| {
            let machine = threads.spawn(|| {
                let asked = cluster.door.accept().unwrap();
                asked.pass(&cluster.machine, &[cluster.here()])
            });
            let coordinator = threads.spawn(|| {
                let reader = cluster.authority.enrollment_reader().unwrap();
                cluster
                    .peers
                    .accept()
                    .unwrap()
                    .passed(&reader, closed(), |_| None)
            });
            let door = cluster.door.local_addr().unwrap();
            let mut socket = TcpStream::connect(door).unwrap();
            let token = &cluster.token;
            socket
                .write_all(
                    format!("GET /v1/models HTTP/1.1\r\nHost: {door}\r\nAuthorization: Bearer {token}\r\n\r\n")
                        .as_bytes(),
                )
                .unwrap();
            let reply = whole(socket);
            assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
            assert_eq!(coordinator.join().unwrap(), Ok(()));
            assert!(machine.join().unwrap().is_ok());
        });
    }
    /// Each piece of a streamed answer reaches the client as it is made, and the coordinator
    /// hears of a client that left.
    #[test]
    fn an_answer_streams_and_ends_with_its_client() {
        let cluster = Cluster::new();
        let (goes_on, waits) = mpsc::channel();
        let (left, heard) = mpsc::channel();
        let admission = cluster.authority.client_admission();
        let scope = cluster.scope.clone();
        let (reply, machine, coordinator) = cluster.ask(
            &cluster.token,
            &[cluster.here()],
            move |asked| {
                let (_, response) = asked
                    .prepare_with_errors(&admission, &scope, |_| Ok(()))
                    .unwrap();
                let mut stream = response.stream().unwrap();
                stream.event(br#"{"piece":1}"#).unwrap();
                waits.recv_timeout(Duration::from_secs(5)).unwrap();
                stream.event(br#"{"piece":2}"#).unwrap();
                let watch = stream.watch().unwrap();
                let until = Instant::now() + Duration::from_secs(5);
                while watch.check().is_ok() && Instant::now() < until {
                    std::thread::sleep(Duration::from_millis(10));
                }
                left.send(Instant::now() < until).unwrap();
            },
            |mut socket| {
                let mut read = String::new();
                let mut until = |words: &str| {
                    let mut bytes = [0; 1024];
                    while !read.contains(words) {
                        let n = socket.read(&mut bytes).unwrap();
                        assert_ne!(n, 0, "{read}");
                        read += std::str::from_utf8(&bytes[..n]).unwrap();
                    }
                };
                until(r#"{"piece":1}"#);
                goes_on.send(()).unwrap();
                until(r#"{"piece":2}"#);
                read
            },
        );
        assert!(reply.starts_with("HTTP/1.1 200 "), "{reply}");
        assert_eq!(machine, Err(Error::Transport));
        assert!(coordinator.unwrap().is_err());
        assert!(heard.recv().unwrap(), "the coordinator was not told");
    }
    /// An answer whose coordinator is lost goes on at the one that serves next, after the tokens
    /// its client has: one head, each piece once and one end, and nothing of what the machines say
    /// to each other.
    #[test]
    fn an_answer_goes_on_where_its_coordinator_is_lost() {
        let cluster = Cluster::new();
        let admission = cluster.authority.client_admission();
        let api = cluster.api.local_addr().unwrap();
        let piece = |text: &str| {
            let piece = serde_json::json!({"id": "chatcmpl-1", "created": 7, "text": text});
            serde_json::to_vec(&piece).unwrap()
        };
        let answer = |run: usize| {
            let asked = cluster.api.accept().unwrap();
            let (request, response) = asked
                .prepare_with_errors(&admission, &cluster.scope, |_| Ok(()))
                .unwrap();
            assert!(is_passed(&request.path));
            let passed: PassedChat = serde_json::from_value(request.body).unwrap();
            assert_eq!(passed.request, serde_json::json!({"asked": "it"}));
            match run {
                0 => {
                    // (its connection ends with no end of the answer)
                    let mut stream = response.stream().unwrap();
                    stream.event_of(&piece("a"), 5, &[1, 2]).unwrap();
                    stream.event_of(&piece("b"), 5, &[3]).unwrap();
                }
                1 => {
                    let id = "00000000-0000-4000-8000-000000000002".parse().unwrap();
                    let not_ready = starlings_protocol::WireError {
                        error: starlings_protocol::ErrorDetail {
                            code: starlings_protocol::ErrorDetailCode::CapacityUnavailable,
                            message: "Not ready".into(),
                            request_id: id,
                            retryable: true,
                        },
                    };
                    response.fail_retry(&not_ready, 5).unwrap();
                }
                _ => {
                    let mut stream = response.stream().unwrap();
                    stream.event_of(&piece("c"), 5, &[4]).unwrap();
                    stream.event(&piece("")).unwrap();
                    stream.finish().unwrap();
                }
            }
            passed.begun
        };
        let begun = |made: &[u32]| {
            Some(Begun {
                id: "chatcmpl-1".into(),
                created: 7,
                prompt: 5,
                made: made.to_vec(),
            })
        };
        std::thread::scope(|threads| {
            let machine = threads.spawn(|| {
                let asked = cluster.door.accept().unwrap();
                asked.pass(&cluster.machine, &[closed(), cluster.here()])
            });
            threads.spawn(|| {
                let reader = cluster.authority.enrollment_reader().unwrap();
                for _ in 0..3 {
                    let _ = cluster
                        .peers
                        .accept()
                        .unwrap()
                        .passed(&reader, api, |_| None);
                }
            });
            let coordinators = threads.spawn(|| (0..3).map(answer).collect::<Vec<_>>());
            let door = cluster.door.local_addr().unwrap();
            let mut socket = TcpStream::connect(door).unwrap();
            let head = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {door}\r\nAuthorization: Bearer {}\r\n\
                 Content-Type: application/json\r\nContent-Length: 14\r\n\r\n{{\"asked\":\"it\"}}",
                cluster.token
            );
            socket.write_all(head.as_bytes()).unwrap();
            let reply = whole(socket);
            assert_eq!(
                coordinators.join().unwrap(),
                [None, begun(&[1, 2, 3]), begun(&[1, 2, 3])]
            );
            assert_eq!(machine.join().unwrap(), Ok(cluster.here()));
            let (head, events) = reply.split_once("\r\n\r\n").unwrap();
            assert!(head.starts_with("HTTP/1.1 200 "), "{reply}");
            let said =
                |text: &str| format!("data: {}\n\n", String::from_utf8(piece(text)).unwrap());
            let all = [said("a"), said("b"), said("c"), said("")].concat() + "data: [DONE]\n\n";
            assert_eq!(events, all);
        });
    }
    /// The path of passed requests is no client's: refused at a machine, which passes nothing, and
    /// no path of the coordinator's API that can be named.
    #[test]
    fn a_client_does_not_ask_at_the_path_of_passed_requests() {
        let cluster = Cluster::new();
        for path in [PASSED_PATH.to_owned(), format!("{PASSED_PATH}/x")] {
            assert!(!is_passed(&path));
            let reply = std::thread::scope(|threads| {
                let machine = threads.spawn(|| {
                    let asked = cluster.door.accept().unwrap();
                    asked.pass(&cluster.machine, &[cluster.here()])
                });
                let door = cluster.door.local_addr().unwrap();
                let mut socket = TcpStream::connect(door).unwrap();
                let head = format!(
                    "POST {path} HTTP/1.1\r\nHost: {door}\r\nAuthorization: Bearer {}\r\n\
                     Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}",
                    cluster.token
                );
                socket.write_all(head.as_bytes()).unwrap();
                let reply = whole(socket);
                assert_eq!(machine.join().unwrap(), Err(Error::Invalid));
                reply
            });
            assert!(reply.starts_with("HTTP/1.1 400 "), "{reply}");
        }
        assert!(is_passed(passed_path()));
    }
    /// A request that each coordinator it reaches is lost on, before its first word, is not asked
    /// for without end.
    #[test]
    fn a_request_that_stops_its_coordinators_ends() {
        let cluster = Cluster::new();
        let api = cluster.api.local_addr().unwrap();
        std::thread::scope(|threads| {
            let machine = threads.spawn(|| {
                let asked = cluster.door.accept().unwrap();
                asked.pass(&cluster.machine, &[cluster.here()])
            });
            threads.spawn(|| {
                let reader = cluster.authority.enrollment_reader().unwrap();
                for _ in 0..=AGAIN {
                    let _ = cluster
                        .peers
                        .accept()
                        .unwrap()
                        .passed(&reader, api, |_| None);
                }
            });
            threads.spawn(|| (0..=AGAIN).for_each(|_| drop(cluster.api.accept().unwrap())));
            let door = cluster.door.local_addr().unwrap();
            let mut socket = TcpStream::connect(door).unwrap();
            let head = format!(
                "POST {CHAT_PATH} HTTP/1.1\r\nHost: {door}\r\nAuthorization: Bearer {}\r\n\
                 Content-Type: application/json\r\nContent-Length: 14\r\n\r\n{{\"asked\":\"it\"}}",
                cluster.token
            );
            socket.write_all(head.as_bytes()).unwrap();
            let reply = whole(socket);
            assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
            assert_eq!(machine.join().unwrap(), Err(Error::Transport));
        });
    }
    /// A machine asks for itself, with no client's token, what its cluster is: that alone, and only
    /// while it is one of the cluster's.
    #[test]
    fn a_machine_is_shown_its_own_cluster_and_nothing_else() {
        use crate::tokens::{CLUSTER_PATH, Coordinator, Fault, TRACES_PATH, Why};
        let cluster = Cluster::new();
        type Asked = std::result::Result<Vec<u8>, Fault>;
        // what the coordinator was asked for, what it did, and what the machine made of it
        let ask = |view: Option<Vec<u8>>, asks: &dyn Fn(&Coordinator<'_>) -> Asked| {
            std::thread::scope(|threads| {
                let coordinator = threads.spawn(|| {
                    let reader = cluster.authority.enrollment_reader().unwrap();
                    let (mut path, no_api) = (None, SocketAddr::from(([127, 0, 0, 1], 9)));
                    let did = cluster.peers.accept().and_then(|peer| {
                        peer.passed(&reader, no_api, |asked| {
                            path = Some(asked.to_owned());
                            view
                        })
                    });
                    (path, did)
                });
                let said = asks(&Coordinator {
                    state: &cluster.machine,
                    address: cluster.here(),
                });
                let (path, did) = coordinator.join().unwrap();
                (path, did, said)
            })
        };
        let view = |way: &Coordinator<'_>| way.record(CLUSTER_PATH, None);
        let long = vec![b' '; 200 * 1024];
        let (path, did, said) = ask(Some(long.clone()), &view);
        assert_eq!((path.as_deref(), did), (Some(CLUSTER_PATH), Ok(())));
        assert_eq!(said, Ok(long));
        // (the cluster only starts)
        let (_, _, said) = ask(None, &view);
        assert_eq!(said.unwrap_err().why, Why::Unreachable);
        // (nothing but the paths that say something, and nothing of a client's)
        for (method, path) in [
            ("GET", "/v1/models"),
            ("POST", CLUSTER_PATH),
            // (every request's trace is the coordinating machine's own to see)
            ("GET", TRACES_PATH),
            ("GET", "/v1/cluster/traces/chatcmpl-1f"),
            ("GET", "/v1/cluster/traces/../front"),
        ] {
            let other = |way: &Coordinator<'_>| {
                let mut wire = coordinator(way.state, way.address, Channel::Api.alpn()).unwrap();
                let asks = Passed {
                    version: Version,
                    method: method.into(),
                    path: path.into(),
                    token: None,
                    body: 0,
                };
                send(&mut wire, &asks).unwrap();
                wire.set_deadline(Instant::now() + Duration::from_secs(5));
                let mut reply = Vec::new();
                let _ = wire.read_to_end(&mut reply);
                Ok(reply)
            };
            let (answered, did, said) = ask(Some(Vec::new()), &other);
            assert_eq!((answered, did), (None, Err(Error::Denied)));
            assert_eq!(said, Ok(Vec::new()), "{method} {path}");
        }
        cluster.authority.revoke(cluster.node).unwrap();
        let (path, did, said) = ask(Some(b"{}".to_vec()), &view);
        assert!(path.is_none() && did.is_err() && said.is_err(), "{said:?}");
    }
    /// A machine that is revoked passes nothing, and what it passes ends.
    #[test]
    fn a_revoked_machine_passes_nothing() {
        let cluster = Cluster::new();
        let admission = cluster.authority.client_admission();
        let (reply, _, coordinator) = cluster.ask(
            &cluster.token,
            &[cluster.here()],
            |asked| {
                let (_, response) = asked
                    .prepare_with_errors(&admission, &cluster.scope, |_| Ok(()))
                    .unwrap();
                let mut stream = response.stream().unwrap();
                stream.event(br#"{"piece":1}"#).unwrap();
                std::thread::sleep(Duration::from_millis(300));
                cluster.authority.revoke(cluster.node).unwrap();
                std::thread::sleep(Duration::from_millis(600));
                let _ = stream.event(br#"{"piece":2}"#);
            },
            |mut socket| {
                let mut read = Vec::new();
                let _ = socket.read_to_end(&mut read);
                String::from_utf8(read).unwrap()
            },
        );
        assert!(reply.contains(r#"{"piece":1}"#), "{reply}");
        assert!(!reply.contains(r#"{"piece":2}"#), "{reply}");
        assert!(coordinator.unwrap().is_err());
        let (reply, _, coordinator) = cluster.ask(
            &cluster.token,
            &[cluster.here()],
            |_| panic!("a revoked machine reached the API"),
            |mut socket| {
                let mut read = Vec::new();
                let _ = socket.read_to_end(&mut read);
                String::from_utf8(read).unwrap()
            },
        );
        assert!(!reply.contains("200"), "{reply}");
        assert!(coordinator.unwrap().is_err());
    }
}
