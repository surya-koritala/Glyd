//! A model's files, from the machine of a cluster that has them to one that has none (#450).
//!
//! The machine that asks takes nothing on the sender's word: it holds the model's identity, which
//! came with its join code, the listing it is sent must be of that identity, and each file must
//! have the SHA-256 that the listing gives it. The sender gives files to a machine its operator
//! approved for this model alone, by their digests, never by a path.
use crate::{
    Action, Channel, EnrollmentReader, Error, IncomingPeer, PeerStream, PrivateDir, Result, Role,
    Scope, passed, receive, send, transport,
};
use serde::{Deserialize, Serialize};
use starlings_protocol::{Decimal, Digest, MAX_JSON_BYTES, NodeId, Version};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    net::SocketAddr,
    path::PathBuf,
    time::{Duration, Instant},
};

/// The most of a file read at once, and the permission looked at again.
const PIECE: usize = 1 << 20;

/// The most bytes sent to measure the rate between two machines.
pub const RATE_BYTES: u64 = 64 << 20;

/// What a machine says of its links (#194), and the rate to the first machine that it measured.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineLinks {
    /// Each of its GPUs' PCIe links now: the generation and the lanes.
    pub pcie: Vec<(u8, u8)>,
    pub memory_nodes: u32,
    pub cards: Vec<NetworkCard>,
    /// Bits a second from the first machine to it, and the time of a question and its answer in
    /// microseconds, over the cluster's own encrypted channel.
    pub measured: Option<(Decimal, Decimal)>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkCard {
    pub name: String,
    /// Its rate in megabits a second, where the system says it.
    pub mbps: Option<Decimal>,
    pub rdma: bool,
}
impl MachineLinks {
    /// Within what a computer has, and in names that are safe to print.
    pub fn validate(&self) -> Result<()> {
        let name = |n: &str| {
            !n.is_empty()
                && n.len() <= 15
                && n.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-:@".contains(&b))
        };
        let good = self.pcie.len() <= 64
            && self
                .pcie
                .iter()
                .all(|(g, w)| (1..=8).contains(g) && (1..=32).contains(w))
            && (1..=1024).contains(&self.memory_nodes)
            && self.cards.len() <= 64
            && self.cards.iter().all(|c| name(&c.name));
        if good { Ok(()) } else { Err(Error::Invalid) }
    }
}

/// What a machine did on its connection to the first one.
#[derive(Clone, Debug, PartialEq)]
pub enum Took {
    /// So many bytes of a file just sent to it.
    Bytes(u64),
    /// It holds every file.
    Held,
    Links(MachineLinks),
}

/// Each file of a model by its name: its bytes and their SHA-256.
pub type Listing = BTreeMap<String, (u64, Digest)>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Asked {
    version: Version,
    model: Digest,
    what: What,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum What {
    Listing,
    /// The file of this digest, from this byte on.
    File {
        digest: Digest,
        from: Decimal,
    },
    /// The machine that asks holds them all.
    Held,
    /// So many bytes of nothing (`RATE_BYTES` at most), for the machine to time.
    Rate {
        bytes: Decimal,
    },
    /// The machine's links.
    Links(MachineLinks),
}
/// So many bytes follow.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sent {
    bytes: Decimal,
}

/// The SHA-256 of a file as its pieces come.
#[derive(Default)]
pub struct FileHash(sha2::Sha256);
impl FileHash {
    pub fn update(&mut self, piece: &[u8]) {
        sha2::Digest::update(&mut self.0, piece);
    }
    pub fn digest(self) -> Result<Digest> {
        crate::catalog::hex_digest(&sha2::Digest::finalize(self.0))
    }
}

/// The files a machine gives to the others.
pub struct ModelFiles {
    model: Digest,
    listing: Vec<u8>,
    files: BTreeMap<Digest, (PathBuf, u64)>,
}
impl ModelFiles {
    /// `listing` as it is sent, whose identity `model` is; `files`: where the file of each digest
    /// is.
    pub fn new(
        model: Digest,
        listing: &Listing,
        files: impl IntoIterator<Item = (Digest, (PathBuf, u64))>,
    ) -> Result<Self> {
        let listing = serde_json::to_vec(listing)?;
        if listing.len() > MAX_JSON_BYTES {
            return Err(Error::Capacity);
        }
        Ok(Self {
            model,
            listing,
            files: files.into_iter().collect(),
        })
    }
    /// The bytes of all of them.
    pub fn bytes(&self) -> u64 {
        self.files.values().map(|(_, bytes)| bytes).sum()
    }
    /// Sends the file of `digest` from byte `from` on, `sent` told of each piece.
    fn file(
        &self,
        peer: &mut PeerStream,
        scope: &Scope,
        (digest, from): (&Digest, u64),
        mut sent: impl FnMut(u64),
    ) -> Result<()> {
        let (path, bytes) = self.files.get(digest).ok_or(Error::Invalid)?;
        let mut file = File::open(path).map_err(|_| Error::Storage)?;
        let there = file.metadata().map_err(|_| Error::Storage)?.len();
        let mut left = bytes.checked_sub(from).ok_or(Error::Invalid)?;
        if there != *bytes {
            return Err(Error::Storage);
        }
        file.seek(SeekFrom::Start(from))
            .map_err(|_| Error::Storage)?;
        peer.send_record(&Sent {
            bytes: Decimal(left),
        })?;
        let mut piece = vec![0; PIECE];
        while left > 0 {
            peer.with_access(scope, || ())?;
            let want = left.min(PIECE as u64) as usize;
            file.read_exact(&mut piece[..want])
                .map_err(|_| Error::Storage)?;
            peer.write_all(&piece[..want])?;
            left -= want as u64;
            sent(want as u64);
        }
        Ok(peer.flush()?)
    }
}

impl IncomingPeer {
    /// Gives a machine of the cluster the files it asks for, until it ends the connection. It must
    /// be a member that may serve this model (`Scope`), at every piece. `told`: the machine, and
    /// what it did.
    pub fn files(
        self,
        reader: &EnrollmentReader,
        files: &ModelFiles,
        mut told: impl FnMut(NodeId, Took),
    ) -> Result<()> {
        let trust = reader.trust()?;
        let mut peer = self.authenticate(&reader.identity, &trust, Channel::Files)?;
        if peer.role() != Role::Worker {
            return Err(Error::Denied);
        }
        passed::keep_alive(&peer.socket()?)?;
        let scope = Scope {
            model: files.model.clone(),
            action: Action::Infer,
        };
        let node = peer.peer();
        // (it ends the connection, or asks nothing for `TIMEOUT` and comes back)
        while let Ok(asked) = peer.receive_record::<Asked>() {
            if asked.model != files.model {
                return Err(Error::Invalid);
            }
            peer.with_access(&scope, || ())?;
            match asked.what {
                What::Listing => {
                    peer.send_record(&Sent {
                        bytes: Decimal(files.listing.len() as u64),
                    })?;
                    peer.write_all(&files.listing)?;
                    peer.flush()?;
                }
                What::File { digest, from } => {
                    files.file(&mut peer, &scope, (&digest, from.0), |bytes| {
                        told(node, Took::Bytes(bytes))
                    })?;
                }
                What::Held => {
                    told(node, Took::Held);
                    peer.send_record(&Sent { bytes: Decimal(0) })?;
                }
                What::Rate { bytes } => {
                    let mut left = bytes.0.min(RATE_BYTES);
                    peer.send_record(&Sent {
                        bytes: Decimal(left),
                    })?;
                    let nothing = vec![0; PIECE];
                    while left > 0 {
                        peer.with_access(&scope, || ())?;
                        let want = left.min(PIECE as u64);
                        peer.write_all(&nothing[..want as usize])?;
                        left -= want;
                    }
                    peer.flush()?;
                }
                What::Links(links) => {
                    links.validate()?;
                    told(node, Took::Links(links));
                    peer.send_record(&Sent { bytes: Decimal(0) })?;
                }
            }
        }
        Ok(())
    }
}

/// A connection to the machine that has the files.
pub struct FilesFrom {
    wire: transport::Wire,
    model: Digest,
}
impl FilesFrom {
    /// `state`: the state directory with this machine's identity; `model`: the identity of the
    /// model asked for.
    pub fn connect(state: &PrivateDir, address: SocketAddr, model: Digest) -> Result<Self> {
        Ok(Self {
            wire: passed::coordinator(state, address, Channel::Files.alpn())?,
            model,
        })
    }
    fn ask(&mut self, what: What) -> Result<u64> {
        self.wire.reset_deadline();
        send(
            &mut self.wire,
            &Asked {
                version: Version,
                model: self.model.clone(),
                what,
            },
        )?;
        self.wire.reset_deadline();
        Ok(receive::<Sent>(&mut self.wire)?.bytes.0)
    }
    /// What the machine says the files are: the caller holds it to the model's identity.
    pub fn listing(&mut self) -> Result<Listing> {
        let bytes = self.ask(What::Listing)?;
        if bytes > MAX_JSON_BYTES as u64 {
            return Err(Error::Capacity);
        }
        let mut listing = vec![0; bytes as usize];
        self.wire.reset_deadline();
        self.wire.read_exact(&mut listing)?;
        Ok(serde_json::from_slice(&listing)?)
    }
    /// The file of `digest`, `bytes` long, from byte `from` on, `each` given its pieces in order.
    /// The caller holds the whole to its digest.
    pub fn file(
        &mut self,
        digest: &Digest,
        from: u64,
        bytes: u64,
        mut each: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let mut left = self.ask(What::File {
            digest: digest.clone(),
            from: Decimal(from),
        })?;
        if from.checked_add(left) != Some(bytes) {
            return Err(Error::Invalid);
        }
        let mut piece = vec![0; PIECE];
        while left > 0 {
            self.wire.reset_deadline();
            let want = left.min(PIECE as u64) as usize;
            let read = self.wire.read(&mut piece[..want])?;
            if read == 0 {
                return Err(Error::Transport);
            }
            each(&piece[..read])?;
            left -= read as u64;
        }
        Ok(())
    }
    /// The rate from the other machine to this one, bits a second, and the time of a question and
    /// its answer in microseconds, both measured now: the best of a few questions, then
    /// `RATE_BYTES` after a first piece that opens the connection's window.
    pub fn rate(&mut self) -> Result<(Decimal, Decimal)> {
        let mut turn = Duration::MAX;
        for _ in 0..5 {
            let asked = Instant::now();
            self.take(0)?;
            turn = turn.min(asked.elapsed());
        }
        self.take(RATE_BYTES / 8)?;
        let asked = Instant::now();
        let bytes = self.take(RATE_BYTES)?;
        let took = asked.elapsed().as_secs_f64().max(1e-6);
        Ok((
            Decimal((bytes as f64 * 8.0 / took) as u64),
            Decimal(turn.as_micros() as u64),
        ))
    }
    fn take(&mut self, bytes: u64) -> Result<u64> {
        let all = self.ask(What::Rate {
            bytes: Decimal(bytes),
        })?;
        if all > RATE_BYTES {
            return Err(Error::Invalid);
        }
        let (mut left, mut piece) = (all, vec![0; PIECE]);
        while left > 0 {
            self.wire.reset_deadline();
            let read = self
                .wire
                .read(&mut piece[..left.min(PIECE as u64) as usize])?;
            if read == 0 {
                return Err(Error::Transport);
            }
            left -= read as u64;
        }
        Ok(all)
    }
    /// Says this machine's links, and ends the connection.
    pub fn links(mut self, links: MachineLinks) -> Result<()> {
        self.ask(What::Links(links))?;
        self.wire.finish()
    }
    /// Says that this machine holds every file.
    pub fn held(mut self) -> Result<()> {
        self.ask(What::Held)?;
        self.wire.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Authority, ListenerBudget, PeerListener,
        enrollment::tests::{enrolled, setup},
    };
    use starlings_protocol::byte_digest;
    use std::sync::Mutex;

    struct Cluster {
        temp: tempfile::TempDir,
        authority: Authority,
        machine: PrivateDir,
        node: NodeId,
        model: Digest,
        peers: PeerListener,
        said: Mutex<Vec<Took>>,
    }
    impl Cluster {
        /// A coordinator and one machine, which may serve the model where `may`.
        fn new(role: Role, may: bool) -> Self {
            let (temp, _, mut authority, machine) = setup();
            let own = enrolled(&mut authority, &machine, role, "bootstrap.json");
            own.save(&machine, "identity.json").unwrap();
            let model = byte_digest(b"the model");
            if may {
                let scope = Scope {
                    model: model.clone(),
                    action: Action::Infer,
                };
                authority.set_permissions(own.node(), &[scope]).unwrap();
            }
            let any = SocketAddr::from(([127, 0, 0, 1], 0));
            Self {
                temp,
                machine,
                node: own.node(),
                model,
                peers: PeerListener::bind(any, ListenerBudget::default()).unwrap(),
                said: Mutex::default(),
                authority,
            }
        }
        /// The model's one file, `bytes`, and the listing of it.
        fn files(&self, bytes: &[u8]) -> (ModelFiles, Listing) {
            let path = self.temp.path().join("weights");
            std::fs::write(&path, bytes).unwrap();
            let entry = (bytes.len() as u64, byte_digest(bytes));
            let listing = Listing::from([("model.safetensors".to_owned(), entry.clone())]);
            let files = [(entry.1, (path, entry.0))];
            let given = ModelFiles::new(self.model.clone(), &listing, files).unwrap();
            (given, listing)
        }
        /// Runs `machine` on a connection, the coordinator giving `files`; what each made of it.
        fn run<T: Send>(
            &self,
            files: &ModelFiles,
            machine: impl FnOnce(Result<FilesFrom>) -> T + Send,
        ) -> (T, Result<()>) {
            let address = self.peers.local_addr().unwrap();
            std::thread::scope(|threads| {
                let gives = threads.spawn(|| {
                    let reader = self.authority.enrollment_reader().unwrap();
                    self.peers
                        .accept()
                        .unwrap()
                        .files(&reader, files, |node, took| {
                            assert_eq!(node, self.node);
                            self.said.lock().unwrap().push(took);
                        })
                });
                let took = machine(FilesFrom::connect(
                    &self.machine,
                    address,
                    self.model.clone(),
                ));
                (took, gives.join().unwrap())
            })
        }
    }

    #[test]
    fn a_machine_takes_the_files_and_goes_on_from_a_part() {
        let cluster = Cluster::new(Role::Worker, true);
        let bytes: Vec<u8> = (0..3 * PIECE + 77).map(|i| (i % 251) as u8).collect();
        let (files, listing) = cluster.files(&bytes);
        let digest = byte_digest(&bytes);
        let (took, gave) = cluster.run(&files, |from| {
            let mut from = from.unwrap();
            assert_eq!(from.listing().unwrap(), listing);
            let mut whole = |start: u64| {
                let mut took = Vec::new();
                from.file(&digest, start, bytes.len() as u64, |piece| {
                    took.extend_from_slice(piece);
                    Ok(())
                })
                .unwrap();
                took
            };
            let took = (whole(0), whole(PIECE as u64 + 5), whole(bytes.len() as u64));
            from.held().unwrap();
            took
        });
        assert_eq!(gave, Ok(()));
        assert!(took.0 == bytes && took.1 == bytes[PIECE + 5..] && took.2.is_empty());
        let said = cluster.said.lock().unwrap();
        assert_eq!(said.last(), Some(&Took::Held));
        let sent = |took: &Took| match took {
            Took::Bytes(bytes) => *bytes,
            _ => 0,
        };
        assert_eq!(
            said.iter().map(sent).sum::<u64>(),
            (2 * bytes.len() - PIECE - 5) as u64
        );
    }
    /// A machine measures the rate to it and says its links; links no computer has, or a name that
    /// is not safe to print, are refused.
    #[test]
    fn a_machine_says_its_links_and_the_rate_it_measured() {
        let cluster = Cluster::new(Role::Worker, true);
        let (files, _) = cluster.files(b"weights");
        let good = MachineLinks {
            pcie: vec![(4, 16)],
            memory_nodes: 2,
            cards: vec![NetworkCard {
                name: "enp3s0f0".into(),
                mbps: Some(Decimal(25_000)),
                rdma: true,
            }],
            measured: None,
        };
        let (said, gave) = cluster.run(&files, |from| {
            let mut from = from.unwrap();
            let measured = Some(from.rate().unwrap());
            let links = MachineLinks {
                measured,
                ..good.clone()
            };
            from.links(links.clone()).unwrap();
            links
        });
        assert_eq!(gave, Ok(()));
        let (bits, turn) = said.measured.unwrap();
        assert!(
            bits.0 > 10_000_000 && turn.0 < 1_000_000,
            "{bits:?} {turn:?}"
        );
        assert_eq!(*cluster.said.lock().unwrap(), [Took::Links(said)]);
        for bad in [
            MachineLinks {
                pcie: vec![(4, 0)],
                ..good.clone()
            },
            MachineLinks {
                memory_nodes: 0,
                ..good.clone()
            },
            MachineLinks {
                cards: vec![NetworkCard {
                    name: "a\u{1b}[2J".into(),
                    mbps: None,
                    rdma: false,
                }],
                ..good.clone()
            },
        ] {
            let (told, gave) = cluster.run(&files, |from| from.unwrap().links(bad));
            assert!(told.is_err());
            assert_eq!(gave, Err(Error::Invalid));
        }
        assert_eq!(cluster.said.lock().unwrap().len(), 1);
    }
    type Ask = dyn Fn(&mut FilesFrom) -> Result<()> + Sync;
    /// A machine that is no member that may serve this model gets nothing, not the listing either;
    /// nor does one that asks for another model, a digest that is not of it, or past a file's end.
    #[test]
    fn nothing_else_is_given() {
        for (role, may) in [(Role::Worker, false), (Role::Controller, true)] {
            let cluster = Cluster::new(role, may);
            let (files, _) = cluster.files(b"weights");
            let (listing, gave) = cluster.run(&files, |from| from.and_then(|mut f| f.listing()));
            assert!(listing.is_err());
            assert_eq!(gave, Err(Error::Denied));
        }
        let cluster = Cluster::new(Role::Worker, true);
        let (files, _) = cluster.files(b"weights");
        let asks: [&Ask; 3] = [
            &|f| {
                f.model = byte_digest(b"another");
                f.listing().map(drop)
            },
            &|f| f.file(&byte_digest(b"a secret"), 0, 7, |_| Ok(())),
            &|f| f.file(&byte_digest(b"weights"), 8, 7, |_| Ok(())),
        ];
        for ask in asks {
            let (took, gave) = cluster.run(&files, |from| ask(&mut from.unwrap()));
            assert!(took.is_err());
            assert_eq!(gave, Err(Error::Invalid));
        }
        // a file that is not as long as the listing says is not sent
        std::fs::write(cluster.temp.path().join("weights"), b"weight").unwrap();
        let (took, gave) = cluster.run(&files, |from| {
            let digest = byte_digest(b"weights");
            from.unwrap().file(&digest, 0, 7, |_| Ok(()))
        });
        assert!(took.is_err());
        assert_eq!(gave, Err(Error::Storage));
        assert!(cluster.said.lock().unwrap().is_empty());
    }
    /// A machine whose place in the cluster is taken from it gets no more of a file.
    #[test]
    fn a_revoked_machine_gets_no_more() {
        let mut cluster = Cluster::new(Role::Worker, true);
        let (files, _) = cluster.files(&vec![7; 64 << 20]);
        let digest = byte_digest(&vec![7; 64 << 20]);
        let (send, revoke) = std::sync::mpsc::channel();
        let address = cluster.peers.local_addr().unwrap();
        let reader = cluster.authority.enrollment_reader().unwrap();
        let (model, node) = (cluster.model.clone(), cluster.node);
        let (peers, machine, authority) =
            (&cluster.peers, &cluster.machine, &mut cluster.authority);
        std::thread::scope(|threads| {
            let gives = threads.spawn(|| peers.accept().unwrap().files(&reader, &files, |_, _| ()));
            let takes = threads.spawn(move || {
                let mut from = FilesFrom::connect(machine, address, model).unwrap();
                let mut took = 0;
                let ended = from.file(&digest, 0, 64 << 20, |piece| {
                    if took == 0 {
                        send.send(()).unwrap();
                        std::thread::sleep(std::time::Duration::from_millis(300));
                    }
                    took += piece.len();
                    Ok(())
                });
                (ended, took)
            });
            revoke.recv().unwrap();
            authority.revoke(node).unwrap();
            let (ended, took) = takes.join().unwrap();
            assert!(ended.is_err() && took < 64 << 20, "{ended:?} {took}");
            assert!(gives.join().unwrap().is_err());
        });
    }
}
