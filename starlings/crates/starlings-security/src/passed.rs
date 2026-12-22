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
    send, transport,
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
struct Passed {
    version: Version,
    method: String,
    path: String,
    token: ClientToken,
    body: u32,
}

/// A peer whose machine lost its power says nothing: the system asks it, and ends the connection
/// after about 40 s.
fn keep_alive(socket: &TcpStream) -> Result<()> {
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

impl IncomingClient {
    /// Passes this request to the cluster's coordinator, at the first of `coordinators` that takes
    /// it, and its answer back. `state` holds this machine's identity and the coordinator's
    /// certificate. A client is told where no coordinator takes it: 503, try again.
    pub fn pass(mut self, state: &PrivateDir, coordinators: &[SocketAddr]) -> Result<SocketAddr> {
        let read = self.read_with(|_| Ok(()));
        let (method, path, token, body) = match read {
            Ok(read) => read,
            Err(error) => {
                let _ = self.refuse(&error, false, None);
                return Err(error);
            }
        };
        let request = Passed {
            version: Version,
            method,
            path,
            token,
            body: body.len() as u32,
        };
        let mut client = self.socket;
        let Some((address, mut wire)) = coordinators.iter().find_map(|address| {
            connect(state, *address, &request, &body)
                .ok()
                .map(|wire| (*address, wire))
        }) else {
            client.set_write_timeout(Some(WRITE))?;
            client.write_all(REFUSED_BUSY)?;
            return Err(Error::Transport);
        };
        client.set_write_timeout(Some(WRITE))?;
        let looks = client.try_clone()?;
        copy(
            |bytes| {
                wire.set_deadline(Instant::now() + LOOK);
                wire.read(bytes)
            },
            |bytes| client.write_all(bytes),
            || there(&looks),
        )?;
        Ok(address)
    }
}
/// The coordinator at `address`, with the request sent to it.
fn connect(
    state: &PrivateDir,
    address: SocketAddr,
    request: &Passed,
    body: &[u8],
) -> Result<transport::Wire> {
    // (read for each request: this machine's certificate is renewed while it serves)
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
        Channel::Api.alpn(),
        Instant::now() + CONNECT,
    )?;
    wire.reset_deadline();
    send(&mut wire, request)?;
    wire.write_all(body)?;
    wire.flush()?;
    Ok(wire)
}

impl IncomingPeer {
    /// Answers a request that a machine of the cluster passes (`IncomingClient::pass`) with what
    /// this coordinator's API at `api`, on its own loopback, answers. A machine that is no member,
    /// or is no more, is refused, and its connection ends as it is revoked.
    pub fn passed(self, reader: &EnrollmentReader, api: SocketAddr) -> Result<()> {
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
        let mut head = format!(
            "{} {} HTTP/1.1\r\nHost: {api}\r\nAuthorization: Bearer {}\r\n",
            request.method,
            request.path,
            request.token.bearer()
        );
        if !body.is_empty() {
            head += &format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                body.len()
            );
        }
        head += "\r\n";
        asked.set_write_timeout(Some(WRITE))?;
        asked.write_all(head.as_bytes())?;
        asked.write_all(&body)?;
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
                        self.peers.accept().unwrap().passed(&reader, api)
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
                assert_eq!(request.path, "/v1/chat/completions");
                assert_eq!(request.body, serde_json::json!({"asked": "it"}));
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
    /// An address nothing listens at.
    fn closed() -> SocketAddr {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap()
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
    /// Where no machine coordinates, or the one that does serves nothing yet, a client is told to
    /// ask again.
    #[test]
    fn a_client_is_told_where_nothing_coordinates() {
        let mut cluster = Cluster::new();
        let (reply, machine, _) = cluster.ask(&cluster.token, &[closed(), closed()], |_| (), whole);
        assert!(reply.starts_with("HTTP/1.1 503 "), "{reply}");
        assert!(reply.contains("\r\nRetry-After: 5\r\n"), "{reply}");
        let body = reply.split_once("\r\n\r\n").unwrap().1;
        let said: serde_json::Value = serde_json::from_str(body).unwrap();
        assert_eq!(said["error"]["retryable"], true);
        assert_eq!(machine, Err(Error::Transport));
        // (the API's listener is gone)
        let any = SocketAddr::from(([127, 0, 0, 1], 0));
        let gone = ClientListener::bind(any, ListenerBudget::default()).unwrap();
        let api = std::mem::replace(&mut cluster.api, gone);
        let address = api.local_addr().unwrap();
        drop(api);
        std::thread::scope(|threads| {
            let machine = threads.spawn(|| {
                let asked = cluster.door.accept().unwrap();
                asked.pass(&cluster.machine, &[cluster.here()])
            });
            let coordinator = threads.spawn(|| {
                let reader = cluster.authority.enrollment_reader().unwrap();
                cluster.peers.accept().unwrap().passed(&reader, address)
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
