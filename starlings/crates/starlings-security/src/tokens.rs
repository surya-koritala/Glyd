//! A cluster's API in tokens: any machine of it asks the coordinator to run the model after a
//! row of tokens, and gets the tokens that follow as they are made. The machine that asks reads
//! the chat's template, the tokenizer and the reply's forms itself; what the two must agree on
//! (the release, the model's files, what is read of them) is said with every request, and the
//! coordinator refuses another one in words.
//!
//! The path is the coordinator's own listener's, as its chat path is, and the client's token is
//! checked there: a holder of one may ask it for tokens as well as for text.
use crate::{
    Channel, ClientToken, Error, PrivateDir, Result,
    client::MAX_BODY,
    passed::{self, Head, Passed},
    send, transport,
};
use serde::{Deserialize, Serialize};
use starlings_protocol::{Digest, TokenIds, Version};
use std::{
    io::{ErrorKind, Read, Write},
    net::SocketAddr,
    sync::atomic::{AtomicBool, AtomicU32, Ordering},
    time::{Duration, Instant},
};

/// Where tokens are asked for (POST), and where what the coordinator serves is (GET).
pub const TOKENS_PATH: &str = "/v1/cluster/tokens";
pub const FRONT_PATH: &str = "/v1/cluster/front";
/// Where the cluster is shown as its coordinator sees it: its machines, links, model and
/// downloads.
pub const CLUSTER_PATH: &str = "/v1/cluster";
/// Where the last requests are told of, and each of them at its id after a slash.
pub const TRACES_PATH: &str = "/v1/cluster/traces";

/// Whether `path` names a record of the cluster: the cluster itself, which a machine of it may
/// ask for as itself, or the requests, which only the holder of a token is told of, its own.
pub fn is_record(path: &str) -> bool {
    path == CLUSTER_PATH || path == TRACES_PATH || trace_of(path).is_some()
}
/// The id of the request that `path` asks to be told of.
pub fn trace_of(path: &str) -> Option<&str> {
    let id = path.strip_prefix(TRACES_PATH)?.strip_prefix('/')?;
    is_id(id).then_some(id)
}
/// Whether `id` names a reply: 64 letters, digits, `-` and `_` at most.
pub fn is_id(id: &str) -> bool {
    let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_');
    (1..=MOST_ID).contains(&id.len()) && id.bytes().all(plain)
}
pub const MOST_ID: usize = 64;

/// How often a side that waits for more looks whether it is still wanted.
const LOOK: Duration = Duration::from_millis(250);
/// The longest a coordinator says nothing of a run it took: the wait for a session and one lease,
/// with some seconds to spare.
const SILENT: Duration = Duration::from_secs(150);
/// The longest it takes to say what it serves.
const SAYS: Duration = Duration::from_secs(5);
/// The most such a record is.
const MOST_SAID: usize = 256 * 1024;
/// The most bytes of a reply that is no stream, and of one event.
const MOST_PIECE: usize = 64 * 1024;

/// One run asked for: the tokens after `prompt` and `made`, at most `most`, to one of `ends`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassedTokens {
    /// The program's release, the model's files, and what the asker read of them.
    pub release: String,
    pub model: Digest,
    pub words: Digest,
    /// The reply's id (`is_id`): all its runs have it.
    pub id: String,
    pub prompt: TokenIds,
    /// The reply's tokens so far: the draws go on after them.
    pub made: TokenIds,
    pub most: u32,
    pub ends: Vec<u32>,
    pub temperature: f64,
    pub top_p: f64,
    /// 0: all.
    pub top_k: u32,
    pub min_p: f64,
    pub seed: u32,
    /// What the client's own requests are told apart by, beside its token (`ScopeKey`): None
    /// where it named nothing. The machine that asks gives a digest of it.
    pub cache_salt: Option<String>,
}

/// What the coordinator serves, and why it does not run a request now.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Served {
    pub release: String,
    pub model: Digest,
    pub words: Digest,
    pub context: u32,
    pub vocabulary: u32,
    pub waits: Option<Fault>,
}

/// Why a run is refused, or did not end as it should have.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Why {
    Denied,
    Forbidden,
    Invalid,
    NoModel,
    Busy,
    NotReady,
    Failed,
    /// No coordinator took the request.
    Unreachable,
    /// One took it, and it or a machine of the run was lost.
    Lost,
    Stopped,
    /// Two releases, or two revisions of the model.
    Differs,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fault {
    pub why: Why,
    pub words: String,
    /// The seconds after which to ask again, where that can help.
    pub after: Option<u32>,
}
impl Fault {
    pub fn new(why: Why, words: impl Into<String>) -> Self {
        Self {
            why,
            words: words.into(),
            after: None,
        }
    }
    pub fn after(mut self, seconds: u32) -> Self {
        self.after = Some(seconds);
        self
    }
}

/// A fault as the coordinator sends it: a reply's body, or a stream's last event.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Failed {
    fault: Fault,
}
/// A run's event: the next tokens and how many of the reply came before them, or its end. Before
/// them, and only for a request that has a `cache_salt`, how many of its prompt's tokens the stages
/// held already.
#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum RunEvent {
    Kept { tokens: u32 },
    Made { at: u32, ids: TokenIds },
    Ended { how: Ended },
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ended {
    /// At one of the run's ends.
    Stop,
    /// At the most tokens asked for, or that one run makes.
    Length,
    /// The asker wanted no more.
    Gone,
}
/// `fault` as a reply's status line and body.
pub(crate) fn failed(fault: &Fault) -> Result<(&'static str, Vec<u8>)> {
    let status = match fault.why {
        Why::Denied => "401 Unauthorized",
        Why::Forbidden => "403 Forbidden",
        Why::Invalid => "400 Bad Request",
        Why::NoModel => "404 Not Found",
        Why::Busy
        | Why::NotReady
        | Why::Failed
        | Why::Unreachable
        | Why::Stopped
        | Why::Differs => "503 Service Unavailable",
        Why::Lost => "500 Internal Server Error",
    };
    let fault = fault.clone();
    Ok((status, serde_json::to_vec(&Failed { fault })?))
}

/// A machine that may coordinate, asked over the cluster's channel: `state` holds this machine's
/// identity and the coordinator's certificate, so a client's token goes to no other program,
/// this machine's own coordinator's included.
pub struct Coordinator<'a> {
    pub state: &'a PrivateDir,
    pub address: SocketAddr,
}
enum Line {
    Channel(Box<transport::Wire>),
    /// (a test's, whose coordinator is a script)
    #[cfg(test)]
    Plain(std::net::TcpStream),
}
impl Line {
    fn send(&mut self, request: &Passed, body: &[u8]) -> Result<()> {
        match self {
            Line::Channel(wire) => {
                send(wire, request)?;
                wire.write_all(body)?;
                Ok(wire.flush()?)
            }
            #[cfg(test)]
            Line::Plain(socket) => {
                socket.set_read_timeout(Some(LOOK))?;
                let head = format!("{} {} {}\n", request.method, request.path, body.len());
                Ok(socket.write_all(&[head.as_bytes(), body].concat())?)
            }
        }
    }
    /// The next bytes; None: none for `LOOK`.
    fn read(&mut self, bytes: &mut [u8]) -> Result<Option<usize>> {
        let read = match self {
            Line::Channel(wire) => {
                wire.set_deadline(Instant::now() + LOOK);
                wire.read(bytes)
            }
            #[cfg(test)]
            Line::Plain(socket) => socket.read(bytes),
        };
        match read {
            Ok(n) => Ok(Some(n)),
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                Ok(None)
            }
            Err(e) => Err(e.into()),
        }
    }
}
fn request(method: &str, path: &str, token: Option<ClientToken>, body: &[u8]) -> Result<Passed> {
    if body.len() > MAX_BODY {
        return Err(Error::Capacity);
    }
    Ok(Passed {
        version: Version,
        method: method.into(),
        path: path.into(),
        token,
        body: body.len() as u32,
    })
}
impl Coordinator<'_> {
    fn line(&self) -> std::result::Result<Line, Fault> {
        let wire =
            passed::coordinator(self.state, self.address, Channel::Api.alpn()).map_err(nobody)?;
        Ok(Line::Channel(Box::new(wire)))
    }
    /// What the cluster serves, by this coordinator's word, for the holder of `token`; for this
    /// machine itself where there is none.
    pub fn serves(&self, token: Option<&[u8]>) -> std::result::Result<Served, Fault> {
        let token = token
            .map(ClientToken::from_bearer)
            .transpose()
            .map_err(|_| no_token())?;
        self.line()?.serves(token)
    }
    /// The record at `path` (`is_record`), for the holder of `token`; for this machine itself
    /// where there is none.
    pub fn record(&self, path: &str, token: Option<&[u8]>) -> std::result::Result<Vec<u8>, Fault> {
        let token = token
            .map(ClientToken::from_bearer)
            .transpose()
            .map_err(|_| no_token())?;
        self.line()?.said(path, token)
    }
    /// Runs `asked`: each of its tokens to `each`, once and in order, until it ends, `each` says
    /// no, or `gone` is set. A run whose tokens do not follow on what the asker has ends as lost.
    /// `kept` is set to how many of the prompt's tokens the stages held already, where that is told
    /// (`RunEvent::Kept`).
    pub fn run(
        &self,
        token: &[u8],
        asked: &PassedTokens,
        gone: &AtomicBool,
        kept: &AtomicU32,
        each: &mut dyn FnMut(u32) -> bool,
    ) -> std::result::Result<Ended, Fault> {
        let token = ClientToken::from_bearer(token).map_err(|_| no_token())?;
        self.line()?.run(token, asked, gone, kept, each)
    }
}
impl Line {
    fn serves(self, token: Option<ClientToken>) -> std::result::Result<Served, Fault> {
        let body = self.said(FRONT_PATH, token)?;
        serde_json::from_slice(&body).map_err(|_| other(&body))
    }
    /// The whole record at `path`.
    fn said(
        mut self,
        path: &str,
        token: Option<ClientToken>,
    ) -> std::result::Result<Vec<u8>, Fault> {
        let asked = request("GET", path, token, &[]).map_err(nobody)?;
        self.send(&asked, &[]).map_err(nobody)?;
        let (mut got, mut bytes, began) = (Vec::new(), [0; 4096], Instant::now());
        loop {
            if began.elapsed() > SAYS || got.len() > MOST_SAID {
                return Err(nobody(Error::Expired));
            }
            match self.read(&mut bytes).map_err(nobody)? {
                None => continue,
                Some(0) => return Err(nobody(Error::Transport)),
                Some(n) => got.extend_from_slice(&bytes[..n]),
            }
            let Some((status, body)) = whole(&got).map_err(|_| older())? else {
                continue;
            };
            if status != 200 {
                return Err(refused(status, body));
            }
            return Ok(body.to_vec());
        }
    }

    fn run(
        mut self,
        token: ClientToken,
        asked: &PassedTokens,
        gone: &AtomicBool,
        kept: &AtomicU32,
        each: &mut dyn FnMut(u32) -> bool,
    ) -> std::result::Result<Ended, Fault> {
        let body = serde_json::to_vec(asked)
            .map_err(|_| Fault::new(Why::Invalid, "a token of the request is out of range"))?;
        if body.len() > MAX_BODY {
            let most = TokenIds::MOST;
            let words = format!("a cluster's machines pass at most {most} tokens of a request");
            return Err(Fault::new(Why::Invalid, words));
        }
        let asks = request("POST", TOKENS_PATH, Some(token), &body).map_err(nobody)?;
        self.send(&asks, &body).map_err(nobody)?;
        let mut next = asked.made.len() as u32;
        let (mut got, mut bytes) = (Vec::new(), [0; 16 * 1024]);
        let (mut heard, mut streams) = (Instant::now(), false);
        loop {
            if gone.load(Ordering::Relaxed) {
                return Ok(Ended::Gone);
            }
            match self.read(&mut bytes).map_err(|_| lost())? {
                None if heard.elapsed() > SILENT => {
                    let words = format!("the coordinator said nothing for {} s", SILENT.as_secs());
                    return Err(Fault::new(Why::Lost, words));
                }
                None => continue,
                Some(0) => return Err(lost()),
                Some(n) => got.extend_from_slice(&bytes[..n]),
            }
            heard = Instant::now();
            if !streams {
                let Some(head) = Head::of(&got).map_err(|_| older())? else {
                    continue;
                };
                if !head.streams {
                    let Some((status, body)) = whole(&got).map_err(|_| older())? else {
                        continue;
                    };
                    return Err(refused(status, body));
                }
                got.drain(..head.end);
                streams = true;
            }
            // (whole events only)
            while let Some(end) = got.windows(2).position(|w| w == b"\n\n") {
                let event: Vec<u8> = got.drain(..end + 2).collect();
                let Some(data) = event
                    .split(|b| *b == b'\n')
                    .find_map(|line| line.strip_prefix(b"data: "))
                else {
                    continue;
                };
                if let Ok(Failed { fault }) = serde_json::from_slice(data) {
                    return Err(fault);
                }
                match serde_json::from_slice(data).map_err(|_| lost())? {
                    // (before the first token alone)
                    RunEvent::Kept { .. } if next > asked.made.len() as u32 => return Err(lost()),
                    RunEvent::Kept { tokens } => {
                        kept.store(tokens.min(asked.prompt.len() as u32), Ordering::Relaxed);
                    }
                    RunEvent::Ended { how } => return Ok(how),
                    RunEvent::Made { at, ids } => {
                        if at != next {
                            return Err(Fault::new(
                                Why::Lost,
                                format!("token {at} of the reply came where {next} is next"),
                            ));
                        }
                        for &id in ids.iter() {
                            next += 1;
                            if !each(id) {
                                return Ok(Ended::Gone);
                            }
                        }
                    }
                }
            }
            if got.len() > MOST_PIECE {
                return Err(lost());
            }
        }
    }
}

fn no_token() -> Fault {
    Fault::new(Why::Denied, "not a token of this cluster")
}
fn nobody(_: Error) -> Fault {
    Fault::new(Why::Unreachable, "it does not answer").after(5)
}
fn lost() -> Fault {
    Fault::new(Why::Lost, "the coordinator's connection ended")
}
/// A reply that no coordinator of this release gives.
fn older() -> Fault {
    Fault::new(
        Why::Differs,
        "the coordinator runs an older release than this machine; install the same one on both",
    )
}
/// What another release says of itself, whose record this one does not read.
fn other(body: &[u8]) -> Fault {
    let said: serde_json::Value = serde_json::from_slice(body).unwrap_or_default();
    let Some(release) = said["release"].as_str() else {
        return older();
    };
    let release: String = release.chars().take(40).collect();
    let words = format!(
        "the coordinator runs Glyd {}, another release than this machine; install the same one on \
         both",
        release.escape_default()
    );
    Fault::new(Why::Differs, words)
}
/// A reply that is no stream, once it is whole: its status and its body.
fn whole(got: &[u8]) -> Result<Option<(u16, &[u8])>> {
    let Some(head) = Head::of(got)? else {
        return Ok(None);
    };
    Ok(got
        .get(head.end..head.end + head.body)
        .map(|body| (head.status, body)))
}
/// Why a request was refused: the coordinator's words, or what its listener's status says where
/// it has none (a token refused before the path was read, a share of the listener taken, a
/// release that does not know the path).
fn refused(status: u16, body: &[u8]) -> Fault {
    if let Ok(Failed { fault }) = serde_json::from_slice(body) {
        return fault;
    }
    match status {
        401 => no_token(),
        403 => Fault::new(Why::Forbidden, "this token may not ask for replies"),
        503 if body == passed::nobody() => nobody(Error::Transport),
        503 => Fault::new(Why::Busy, "the coordinator has all the requests it takes").after(1),
        _ => older(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{net::TcpListener, thread};

    fn asked(made: &[u32]) -> PassedTokens {
        let digest = starlings_protocol::byte_digest(b"model");
        PassedTokens {
            release: "1.2.3".into(),
            model: digest.clone(),
            words: digest,
            id: "chatcmpl-1".into(),
            prompt: vec![1, 2, 3].into(),
            made: made.into(),
            most: 8,
            ends: vec![9],
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: 1,
            cache_salt: None,
        }
    }
    fn token() -> ClientToken {
        ClientToken::from_bearer(&[b'0'; 64]).unwrap()
    }
    fn line(address: SocketAddr) -> Line {
        Line::Plain(std::net::TcpStream::connect(address).unwrap())
    }

    /// A coordinator that answers one request with `reply`, piece by piece; the head and body it
    /// got.
    fn scripted(reply: Vec<Vec<u8>>, hold: bool) -> (SocketAddr, thread::JoinHandle<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let answers = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let (mut got, mut bytes) = (Vec::new(), [0; 4096]);
            loop {
                let n = socket.read(&mut bytes).unwrap();
                got.extend_from_slice(&bytes[..n]);
                let text = String::from_utf8_lossy(&got).into_owned();
                let Some((head, body)) = text.split_once('\n') else {
                    continue;
                };
                let length: usize = head.rsplit(' ').next().unwrap().parse().unwrap();
                if body.len() >= length {
                    break;
                }
            }
            for piece in reply {
                if socket.write_all(&piece).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(1));
            }
            // (`hold`: the connection stays open, and nothing more is said)
            while hold && socket.read(&mut bytes).is_ok_and(|n| n > 0) {}
            got
        });
        (address, answers)
    }
    fn stream(events: &[RunEvent]) -> Vec<u8> {
        let mut bytes = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n".to_vec();
        for event in events {
            bytes.extend(b"data: ");
            bytes.extend(serde_json::to_vec(event).unwrap());
            bytes.extend(b"\n\n");
        }
        bytes
    }
    fn made(at: u32, ids: &[u32]) -> RunEvent {
        let ids = ids.into();
        RunEvent::Made { at, ids }
    }
    /// What the asker has of a run a scripted coordinator answers, and how it ended.
    fn run(
        asked: &PassedTokens,
        reply: Vec<Vec<u8>>,
    ) -> (Vec<u32>, std::result::Result<Ended, Fault>) {
        let (got, end, _) = run_kept(asked, reply);
        (got, end)
    }
    /// `run`, and how many tokens were held already.
    fn run_kept(
        asked: &PassedTokens,
        reply: Vec<Vec<u8>>,
    ) -> (Vec<u32>, std::result::Result<Ended, Fault>, u32) {
        let (address, answers) = scripted(reply, false);
        let (gone, kept) = (AtomicBool::new(false), AtomicU32::new(0));
        let mut got = Vec::new();
        let end = line(address).run(token(), asked, &gone, &kept, &mut |id| {
            got.push(id);
            true
        });
        answers.join().unwrap();
        (got, end, kept.into_inner())
    }

    /// A machine of the cluster asks for these paths with no client's key: they name a record and
    /// nothing beside it.
    #[test]
    fn only_a_record_s_own_path_names_it() {
        for id in ["", "/chatcmpl-0a", "/msg_0a", "/resp_0a-2"] {
            assert!(is_record(&format!("{TRACES_PATH}{id}")), "{id}");
        }
        assert!(is_record(CLUSTER_PATH));
        assert_eq!(trace_of("/v1/cluster/traces/last"), Some("last"));
        for path in [
            "/v1/cluster/".into(),
            "/v1/clusters".into(),
            "/v1/cluster/front".into(),
            format!("{TRACES_PATH}/"),
            format!("{TRACES_PATH}/../front"),
            format!("{TRACES_PATH}/a?b"),
            format!("{TRACES_PATH}/a/b"),
            format!("{TRACES_PATH}/{}", "a".repeat(65)),
        ] {
            assert!(!is_record(&path), "{path}");
        }
    }
    #[test]
    fn a_runs_tokens_come_once_and_in_order_however_they_are_cut() {
        let events = [
            made(2, &[5]),
            made(3, &[6, 7]),
            RunEvent::Ended { how: Ended::Stop },
        ];
        let whole = stream(&events);
        for size in [1, 7, whole.len()] {
            let pieces = whole.chunks(size).map(<[u8]>::to_vec).collect();
            let (got, end) = run(&asked(&[1, 2]), pieces);
            assert_eq!((got, end), (vec![5, 6, 7], Ok(Ended::Stop)), "{size}");
        }
    }
    /// What the stages held already is told before the tokens, and is never more than was sent.
    #[test]
    fn what_the_stages_held_is_told_apart_from_the_tokens() {
        for (said, has) in [(0, 0), (2, 2), (900, 3)] {
            let events = [
                RunEvent::Kept { tokens: said },
                made(2, &[5]),
                RunEvent::Ended { how: Ended::Stop },
            ];
            let (got, end, kept) = run_kept(&asked(&[1, 2]), vec![stream(&events)]);
            assert_eq!((got, end, kept), (vec![5], Ok(Ended::Stop), has));
        }
        // after a token it is no event, and a run that is refused says none
        let late = stream(&[made(2, &[5]), RunEvent::Kept { tokens: 2 }]);
        let (got, end, kept) = run_kept(&asked(&[1, 2]), vec![late]);
        assert_eq!((got, end.unwrap_err().why, kept), (vec![5], Why::Lost, 0));
        let refusal = failed(&Fault::new(Why::Lost, "a machine was lost"))
            .unwrap()
            .1;
        let event = [b"data: ".as_slice(), &refusal, b"\n\n"].concat();
        let (got, end, kept) = run_kept(&asked(&[]), vec![stream(&[]), event]);
        assert_eq!((got, end.unwrap_err().why, kept), (vec![], Why::Lost, 0));
    }
    /// The planted fault: a coordinator that leaves a token out, or gives one twice, is found by
    /// the place each event names, and the asker keeps only the tokens before it.
    #[test]
    fn a_token_left_out_or_given_twice_ends_the_run_as_lost() {
        for (events, has) in [
            (vec![made(3, &[6])], vec![]),
            (vec![made(2, &[5]), made(4, &[7])], vec![5]),
            (vec![made(2, &[5]), made(2, &[5])], vec![5]),
        ] {
            let (got, end) = run(&asked(&[1, 2]), vec![stream(&events)]);
            assert_eq!(got, has);
            let fault = end.unwrap_err();
            assert_eq!(fault.why, Why::Lost);
            assert!(fault.words.contains("is next"), "{}", fault.words);
        }
    }
    #[test]
    fn a_run_that_breaks_off_or_says_what_is_no_event_is_lost() {
        let broken = |bytes: Vec<u8>| run(&asked(&[]), vec![bytes]);
        let (got, end) = broken(stream(&[made(0, &[5])]));
        assert_eq!((got, end.unwrap_err().why), (vec![5], Why::Lost));
        for tail in [
            &b"data: {\"kind\":\"made\",\"at\":0,\"ids\":\"AA\"}\n\n"[..],
            b"data: nonsense\n\n",
        ] {
            let bytes = [&stream(&[]), tail].concat();
            assert_eq!(broken(bytes).1.unwrap_err().why, Why::Lost);
        }
        // one that never ends its event
        let endless = [stream(&[]), vec![b'x'; 2 * MOST_PIECE]].concat();
        assert_eq!(broken(endless).1.unwrap_err().why, Why::Lost);
    }
    #[test]
    fn a_fault_comes_in_the_coordinators_words_before_and_in_the_stream() {
        let fault = Fault::new(Why::NotReady, "1 of 2 parts are loaded").after(5);
        let (status, body) = failed(&fault).unwrap();
        let head = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            body.len()
        );
        let whole = [head.as_bytes(), &body].concat();
        assert_eq!(run(&asked(&[]), vec![whole]).1, Err(fault.clone()));
        let event = [b"data: ".as_slice(), &body, b"\n\n"].concat();
        let bytes = [stream(&[made(0, &[5])]), event].concat();
        let (got, end) = run(&asked(&[]), vec![bytes]);
        assert_eq!((got, end), (vec![5], Err(fault)));
    }
    #[test]
    fn a_status_without_words_says_why() {
        for (status, why) in [
            ("401 Unauthorized", Why::Denied),
            ("403 Forbidden", Why::Forbidden),
            ("503 Service Unavailable", Why::Busy),
            // (a release that does not know the path)
            ("400 Bad Request", Why::Differs),
            ("404 Not Found", Why::Differs),
        ] {
            let reply = format!("HTTP/1.1 {status}\r\nContent-Length: 2\r\n\r\n{{}}");
            let fault = run(&asked(&[]), vec![reply.into_bytes()]).1.unwrap_err();
            assert_eq!(fault.why, why, "{status}");
        }
    }
    /// A machine that hears nothing still ends as its client leaves.
    #[test]
    fn a_client_that_leaves_ends_a_silent_run() {
        let (address, answers) = scripted(vec![stream(&[])], true);
        let gone = AtomicBool::new(false);
        let began = Instant::now();
        let end = thread::scope(|threads| {
            threads.spawn(|| {
                thread::sleep(Duration::from_millis(300));
                gone.store(true, Ordering::Relaxed);
            });
            let kept = AtomicU32::new(0);
            line(address).run(token(), &asked(&[]), &gone, &kept, &mut |_| true)
        });
        assert_eq!(end, Ok(Ended::Gone));
        assert!(began.elapsed() < Duration::from_secs(3));
        let head = String::from_utf8(answers.join().unwrap()).unwrap();
        assert!(head.starts_with("POST /v1/cluster/tokens "));
    }
    #[test]
    fn what_is_served_is_read_and_another_release_is_named() {
        let digest = starlings_protocol::byte_digest(b"model");
        let served = Served {
            release: "1.2.3".into(),
            model: digest.clone(),
            words: digest,
            context: 128,
            vocabulary: 64,
            waits: None,
        };
        let ask = |mut body: serde_json::Value, more: bool| {
            if more {
                body["a_later_field"] = 1.into();
                body["release"] = "9.9.9".into();
            }
            let body = body.to_string();
            let reply = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let (address, answers) = scripted(vec![reply.into_bytes()], false);
            let said = line(address).serves(Some(token()));
            answers.join().unwrap();
            said
        };
        let body = serde_json::to_value(&served).unwrap();
        assert_eq!(ask(body.clone(), false), Ok(served));
        let fault = ask(body, true).unwrap_err();
        assert_eq!(fault.why, Why::Differs);
        assert!(fault.words.contains("Glyd 9.9.9"), "{}", fault.words);
    }
}
