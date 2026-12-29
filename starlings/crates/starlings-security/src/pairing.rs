//! Two machines that hold nothing of each other yet, and the operators who see their screens.
//!
//! The first machine of a cluster waits (`Door`) with a key made for that alone; another one asks
//! (`Asked`). Each shows four words (`words`) made from the key the channel between them really
//! has and from what each said, so a machine in the middle, which has a key of its own, makes the
//! two screens differ. It cannot search for equal words: the first machine is held to its number
//! (`Offer::commitment`) before it is told the other's, and tells it only as the question is on its
//! screen. Nothing here gives membership: the operators' yes does, then the invitation that the
//! first machine sends over this channel, and the enrolment by it as ever.
use crate::{
    Error, ListenerBudget, Result, hash,
    listener::{Permit, transient_accept},
    network, receive, send,
    transport::{self, Wire},
};
use ring::rand::{SecureRandom, SystemRandom};
use rustls::{
    ClientConfig, ClientConnection, Connection, DigitallySignedStruct, ServerConfig,
    ServerConnection, SignatureScheme,
    client::{
        Resumption,
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
    },
    crypto::{WebPkiSupportedAlgorithms, verify_tls13_signature},
    pki_types::{CertificateDer, PrivatePkcs8KeyDer, ServerName, UnixTime},
    server::NoServerSessionStorage,
};
use serde::{Deserialize, Serialize};
use starlings_protocol::{ClusterId, NodeId, Version, content_hash};
use std::{
    net::{IpAddr, SocketAddr, TcpListener, TcpStream},
    sync::Arc,
    time::{Duration, Instant},
};

const ALPN: &[u8] = b"glyd-ask/1";
/// From a connection to all that the other machine says of itself, its TLS handshake included.
pub const HEAR_TIME: Duration = Duration::from_secs(5);
/// One record, sent or received whole.
const RECORD_TIME: Duration = Duration::from_secs(10);
/// The most bytes of a text these machines hand each other (`Say`).
pub const MAX_TEXT: usize = 12 * 1024;
/// How many words each screen shows, each one of 256: 32 bits.
pub const SHOWN: usize = 4;

/// Whether `name` is a cluster's or a machine's: 1 to 63 letters, digits, '.', '-' and '_', so it
/// is printed and announced as it is.
pub fn name_ok(name: &str) -> bool {
    (1..=63).contains(&name.len())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}
/// Whether `release` is a release's name: 1 to 64 letters, digits, '.', '-', '_' and '+'.
pub fn release_name_ok(release: &str) -> bool {
    (1..=64).contains(&release.len())
        && release
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-+".contains(&b))
}
fn hex_ok(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}
fn number() -> Result<String> {
    let mut bytes = [0u8; 32];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| Error::Crypto)?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn commitment(number: &str) -> String {
    hash(format!("glyd-ask number 1 {number}").as_bytes())
}

/// What the first machine says of its cluster to whoever asks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub version: Version,
    pub name: String,
    pub release: String,
    pub cluster: ClusterId,
    /// Holds the first machine to its number, which it tells later.
    commitment: String,
}
impl Offer {
    fn validate(&self) -> Result<()> {
        if !name_ok(&self.name) || !release_name_ok(&self.release) || !hex_ok(&self.commitment) {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
/// A machine that asks to be let in, in its own words but for its key: the invitation it gets
/// later enrols no other (`fingerprint`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Machine {
    pub version: Version,
    pub name: String,
    pub release: String,
    pub node: NodeId,
    pub fingerprint: String,
    /// Its GPU's name, empty where it is known only with the model (a Mac's), and that GPU's
    /// memory in MiB.
    pub gpu: String,
    pub total: u32,
    pub free: u32,
}
/// The most MiB a GPU is taken to have: 1 TiB.
const MAX_MIB: u32 = 1 << 20;
impl Machine {
    fn validate(&self) -> Result<()> {
        if !name_ok(&self.name)
            || !release_name_ok(&self.release)
            || !hex_ok(&self.fingerprint)
            || self.gpu.len() > 64
            || !self.gpu.bytes().all(|b| b == b' ' || b.is_ascii_graphic())
            || self.total > MAX_MIB
            || self.free > self.total
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Knock {
    machine: Machine,
    number: String,
}
/// Why the first machine lets a machine not in, or not now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    /// Its operator said no.
    No,
    /// Its operator said no a short while ago; asked again after this many seconds.
    Wait(u32),
    /// Another machine at this address asks already, or as many as wait at once do.
    Busy,
    /// More asked in the last minutes than it hears.
    Many,
    /// No one answered the question in its time.
    Unanswered,
    /// Every machine of the cluster is there.
    Full,
    /// Another release.
    Release,
    /// Its GPU holds the model whole.
    Whole,
    /// It is ended, or something failed there: its screen says what.
    Ended,
}
/// What the two hand each other after the first two records; the texts are the codes an operator
/// would carry by hand.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Say {
    /// The first machine's number: the question is on its screen.
    Number(String),
    Refused(Refusal),
    /// Its operator said yes.
    Welcome(String),
    /// The machine that asked is still at it.
    Working,
    Ready(String),
    /// It does not join: why, in its words.
    Cannot(String),
    Invited(String),
}
impl Say {
    fn validate(&self) -> Result<()> {
        let ok = match self {
            Self::Number(number) => hex_ok(number),
            Self::Welcome(t) | Self::Ready(t) | Self::Cannot(t) | Self::Invited(t) => {
                t.len() <= MAX_TEXT
            }
            Self::Refused(_) | Self::Working => true,
        };
        ok.then_some(()).ok_or(Error::Invalid)
    }
}

/// The words both screens show: of the certificate the channel's first machine proved to have the
/// key of, what each machine said and the first one's number. Every part has one length, so no two
/// sets of parts read the same.
fn words(certificate: &[u8], offer: &Offer, knock: &Knock, number: &str) -> Result<String> {
    let of = |digest: starlings_protocol::Digest| digest.as_str().to_owned();
    Ok(spoken(&[
        hash(certificate),
        of(content_hash(offer)?),
        of(content_hash(knock)?),
        number.to_owned(),
    ]))
}
fn spoken(parts: &[String]) -> String {
    let digest = hash(format!("glyd-ask words 1 {}", parts.join(" ")).as_bytes());
    let list: Vec<&str> = WORDS.split_whitespace().collect();
    (0..SHOWN)
        .filter_map(|i| u8::from_str_radix(&digest[2 * i..2 * i + 2], 16).ok())
        .map(|b| list[usize::from(b)])
        .collect::<Vec<_>>()
        .join(" ")
}

/// Where the first machine hears those that ask.
pub struct Door {
    listener: TcpListener,
    budget: ListenerBudget,
    config: Arc<ServerConfig>,
    certificate: Arc<Vec<u8>>,
    name: String,
    release: String,
    cluster: ClusterId,
}
impl Door {
    /// At `address`, one of this machine's own on a local network. The key is this door's alone:
    /// no other channel uses it, and it is written nowhere.
    pub fn open(
        address: SocketAddr,
        name: &str,
        release: &str,
        cluster: ClusterId,
    ) -> Result<Self> {
        if !network::local_address(address, true) || !name_ok(name) || !release_name_ok(release) {
            return Err(Error::Invalid);
        }
        let key = rcgen::KeyPair::generate()?;
        let certificate = rcgen::CertificateParams::new(vec![SERVER.into()])?
            .self_signed(&key)?
            .der()
            .to_vec();
        let mut config =
            ServerConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_protocol_versions(&[&rustls::version::TLS13])?
                .with_no_client_auth()
                .with_single_cert(
                    vec![certificate.clone().into()],
                    PrivatePkcs8KeyDer::from(key.serialize_der()).into(),
                )?;
        config.send_tls13_tickets = 0;
        config.session_storage = Arc::new(NoServerSessionStorage {});
        config.max_early_data_size = 0;
        config.alpn_protocols = vec![ALPN.to_vec()];
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            budget: ListenerBudget::default(),
            config: Arc::new(config),
            certificate: Arc::new(certificate),
            name: name.into(),
            release: release.into(),
            cluster,
        })
    }
    pub fn local_addr(&self) -> Result<SocketAddr> {
        Ok(self.listener.local_addr()?)
    }
    /// A connection within the listener's limits, if one waits; `Arrival::hear` is for a thread of
    /// its own. One beyond them is closed unheard.
    pub fn try_accept(&self) -> Result<Option<Arrival>> {
        for _ in 0..64 {
            let (socket, from) = match self.listener.accept() {
                Ok(accepted) => accepted,
                Err(e) if transient_accept(&e) => return Ok(None),
                Err(e) => return Err(e.into()),
            };
            let Ok(permit) = self.budget.acquire(from.ip(), true) else {
                continue;
            };
            if socket.set_nonblocking(false).is_err() {
                continue;
            }
            return Ok(Some(Arrival {
                socket,
                permit,
                from: from.ip(),
                until: Instant::now() + HEAR_TIME,
                config: self.config.clone(),
                certificate: self.certificate.clone(),
                offer: Offer {
                    version: Version,
                    name: self.name.clone(),
                    release: self.release.clone(),
                    cluster: self.cluster,
                    commitment: String::new(),
                },
            }));
        }
        Ok(None)
    }
}
/// A connection to the door, before anything is read of it.
pub struct Arrival {
    socket: TcpStream,
    permit: Permit,
    from: IpAddr,
    until: Instant,
    config: Arc<ServerConfig>,
    certificate: Arc<Vec<u8>>,
    offer: Offer,
}
impl Arrival {
    /// The machine that asks, what it says of itself read: `HEAR_TIME` from its connection for all
    /// of it.
    pub fn hear(self) -> Result<Guest> {
        let Self {
            socket,
            mut permit,
            from,
            until,
            config,
            certificate,
            mut offer,
        } = self;
        let number = number()?;
        offer.commitment = commitment(&number);
        let mut wire = Wire::handshake_until(
            Connection::Server(ServerConnection::new(config)?),
            socket,
            ALPN,
            until,
        )?;
        permit.established();
        send(&mut wire, &offer)?;
        let knock: Knock = receive(&mut wire)?;
        knock.machine.validate()?;
        if !hex_ok(&knock.number) {
            return Err(Error::Invalid);
        }
        let words = words(&certificate, &offer, &knock, &number)?;
        Ok(Guest {
            line: Line { wire },
            _permit: permit,
            from,
            machine: knock.machine,
            words,
            number: Some(number),
        })
    }
}
/// A machine that asks to be let in, at the first machine.
pub struct Guest {
    line: Line,
    /// Its place among the door's connections, free as this ends.
    _permit: Permit,
    from: IpAddr,
    machine: Machine,
    words: String,
    number: Option<String>,
}
impl Guest {
    pub fn machine(&self) -> &Machine {
        &self.machine
    }
    pub fn from(&self) -> IpAddr {
        self.from
    }
    /// The words its screen shows once this returns: the first machine's number is told by it, so
    /// this is called only as the question is put on this machine's screen.
    pub fn words(&mut self) -> Result<&str> {
        if let Some(number) = self.number.take() {
            self.line.say(&Say::Number(number))?;
        }
        Ok(&self.words)
    }
    /// Whether it went, or says what it was not asked for: one that waits for a yes says nothing.
    pub fn gone(&mut self) -> bool {
        self.line.waits(Duration::ZERO).unwrap_or(true)
    }
    pub fn say(&mut self, say: &Say) -> Result<()> {
        self.line.say(say)
    }
    pub fn hear(&mut self, wait: Duration) -> Result<Option<Say>> {
        self.line.hear(wait)
    }
}

/// The first machine, at the machine that asks.
pub struct Asked {
    line: Line,
    offer: Offer,
    certificate: Vec<u8>,
    knock: Option<Knock>,
}
/// The name in a door's certificate: no one's, and not what a door is known by.
const SERVER: &str = "glyd.invalid";
impl Asked {
    /// The first machine that waits at `address`, of a local network, and what it says of its
    /// cluster; nothing is told to it.
    pub fn reach(address: SocketAddr, within: Duration) -> Result<Self> {
        let until = Instant::now() + within;
        let socket = network::connect(address, None, within)?;
        let mut config =
            ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
                .with_protocol_versions(&[&rustls::version::TLS13])?
                .dangerous()
                .with_custom_certificate_verifier(Arc::new(AnyKey(
                    rustls::crypto::ring::default_provider().signature_verification_algorithms,
                )))
                .with_no_client_auth();
        config.resumption = Resumption::disabled();
        config.enable_early_data = false;
        config.alpn_protocols = vec![ALPN.to_vec()];
        let name = ServerName::try_from(SERVER).map_err(|_| Error::Invalid)?;
        let mut wire = Wire::handshake_until(
            Connection::Client(ClientConnection::new(Arc::new(config), name)?),
            socket,
            ALPN,
            until,
        )?;
        let certificate = transport::peer_certificate(&wire)?.to_vec();
        let offer: Offer = receive(&mut wire)?;
        offer.validate()?;
        Ok(Self {
            line: Line { wire },
            offer,
            certificate,
            knock: None,
        })
    }
    pub fn offer(&self) -> &Offer {
        &self.offer
    }
    /// Asks to be let in, as `machine`.
    pub fn knock(&mut self, machine: Machine) -> Result<()> {
        machine.validate()?;
        let knock = Knock {
            machine,
            number: number()?,
        };
        self.line.send(&knock)?;
        self.knock = Some(knock);
        Ok(())
    }
    /// The words the first machine shows, from the `number` it told: refused where it is not the
    /// one it was held to before it was asked.
    pub fn words(&self, number: &str) -> Result<String> {
        let knock = self.knock.as_ref().ok_or(Error::Denied)?;
        if commitment(number) != self.offer.commitment {
            return Err(Error::Denied);
        }
        words(&self.certificate, &self.offer, knock, number)
    }
    pub fn say(&mut self, say: &Say) -> Result<()> {
        self.line.say(say)
    }
    pub fn hear(&mut self, wait: Duration) -> Result<Option<Say>> {
        self.line.hear(wait)
    }
}

/// The channel, a record at a time.
struct Line {
    wire: Wire,
}
impl Line {
    fn send(&mut self, record: &impl Serialize) -> Result<()> {
        self.wire.set_deadline(Instant::now() + RECORD_TIME);
        send(&mut self.wire, record)
    }
    fn say(&mut self, say: &Say) -> Result<()> {
        say.validate()?;
        self.send(say)
    }
    fn waits(&mut self, wait: Duration) -> Result<bool> {
        self.wire.waits(wait)
    }
    /// What the other machine says, where it begins to within `wait`; once begun, all of it within
    /// `RECORD_TIME`. An error where it went.
    fn hear(&mut self, wait: Duration) -> Result<Option<Say>> {
        if !self.waits(wait)? {
            return Ok(None);
        }
        self.wire.set_deadline(Instant::now() + RECORD_TIME);
        let say: Say = receive(&mut self.wire)?;
        say.validate()?;
        Ok(Some(say))
    }
}

/// Takes any certificate, once its key signed the handshake: no authority names a machine nobody
/// has met. Who has that key is what the words on the two screens say, before anything is told.
#[derive(Debug)]
struct AnyKey(WebPkiSupportedAlgorithms);
impl ServerCertVerifier for AnyKey {
    fn verify_server_cert(
        &self,
        certificate: &CertificateDer<'_>,
        others: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        _: &[u8],
        _: UnixTime,
    ) -> std::result::Result<ServerCertVerified, rustls::Error> {
        if !others.is_empty() || certificate.len() > 4096 {
            return Err(rustls::Error::General("not a door's certificate".into()));
        }
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        Err(rustls::Error::General("TLS 1.3 only".into()))
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        certificate: &CertificateDer<'_>,
        signed: &DigitallySignedStruct,
    ) -> std::result::Result<HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, certificate, signed, &self.0)
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.supported_schemes()
    }
}

/// The words a screen can show: 256 that no two begin alike, so one misheard is seen.
const WORDS: &str = "acorn album amber anchor apple apron arrow atlas autumn axle badge bagel bamboo banjo barn basil \
    beacon bench berry bishop blanket bonnet border bottle branch bridge broom bucket button cabin \
    cactus camel canoe carpet castle cedar cello cherry chimney cider cinema clover cobalt cocoa copper \
    coral cotton cousin crayon cricket crystal cushion cymbal daisy dentist desert diamond dinner \
    dolphin donkey dragon drum duck dune eagle easel echo eclipse elbow elm ember engine envelope fabric \
    falcon feather fender fern fiddle finger flute forest fossil fountain fox freckle frost funnel \
    galaxy garden gazelle ginger giraffe glacier goblet gondola granite grove guitar hammer harbor hazel \
    hedge helmet heron hickory hinge honey horizon hotel husky igloo indigo insect iris island ivory \
    jacket jaguar jasmine jelly jigsaw jungle kayak kernel kettle kidney kitten koala ladder lagoon \
    lantern lavender lemon leopard lettuce lily linen lizard lobster locket lotus lunar magnet mango \
    maple marble meadow melon mercury mirror mitten monkey morning mosaic muffin mustard napkin needle \
    nephew nickel noodle nutmeg oasis ocean octopus olive onion opera orbit orchid otter oven oyster \
    paddle pajama panda parsley peach pebble pelican pepper piano pickle pigeon pilot planet plum pocket \
    poem pony poppy potato pretzel puffin pumpkin puzzle quartz quilt rabbit radish raven ribbon river \
    robin rocket rooster ruby rudder saddle saffron salmon sandal saturn scarf seagull shadow silver \
    sketch sleigh snail socks spider squirrel stable summer swan table tango teapot temple thunder \
    ticket tiger timber toast tomato tractor trumpet tulip tundra turnip umbrella unicorn valley vanilla \
    velvet violin volcano waffle walnut willow window yellow yogurt zebra";

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Read, thread};

    fn machine(name: &str) -> Machine {
        Machine {
            version: Version,
            name: name.into(),
            release: "0.44.0".into(),
            node: uuid::Uuid::new_v4().to_string().parse().unwrap(),
            fingerprint: "ab".repeat(32),
            gpu: "NVIDIA GeForce RTX 4090".into(),
            total: 24564,
            free: 22000,
        }
    }
    fn door() -> (Door, SocketAddr) {
        let door = Door::open(
            "127.0.0.1:0".parse().unwrap(),
            "den",
            "0.44.0",
            uuid::Uuid::new_v4().to_string().parse().unwrap(),
        )
        .unwrap();
        let at = door.local_addr().unwrap();
        (door, at)
    }
    fn arrival(door: &Door) -> Arrival {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(arrival) = door.try_accept().unwrap() {
                return arrival;
            }
            assert!(Instant::now() < until, "no arrival");
            thread::sleep(Duration::from_millis(1));
        }
    }
    const SOON: Duration = Duration::from_secs(10);
    /// A machine that asks, and its guest at the door.
    fn pair(door: &Door, at: SocketAddr, name: &str) -> (Asked, Guest) {
        thread::scope(|threads| {
            let asked = threads.spawn(move || {
                let mut asked = Asked::reach(at, SOON).unwrap();
                asked.knock(machine(name)).unwrap();
                asked
            });
            let guest = arrival(door).hear().unwrap();
            (asked.join().unwrap(), guest)
        })
    }
    fn number_of(asked: &mut Asked) -> String {
        match asked.hear(SOON).unwrap() {
            Some(Say::Number(number)) => number,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn the_words_are_256_that_no_two_begin_alike() {
        let list: Vec<&str> = WORDS.split_whitespace().collect();
        assert_eq!(list.len(), 256);
        assert!(
            list.iter().all(|w| {
                (3..=8).contains(&w.len()) && w.bytes().all(|b| b.is_ascii_lowercase())
            })
        );
        let begins: std::collections::BTreeSet<&str> = list.iter().map(|w| &w[..3]).collect();
        assert_eq!(begins.len(), 256);
    }
    #[test]
    fn both_screens_show_the_same_words_and_each_asking_has_its_own() {
        let (door, at) = door();
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..8 {
            let (mut asked, mut guest) = pair(&door, at, "atlas2");
            assert_eq!(asked.offer().name, "den");
            assert_eq!(guest.machine().name, "atlas2");
            // (the number is told as the words are asked for, and not before)
            assert_eq!(asked.hear(Duration::from_millis(20)).unwrap(), None);
            let here = guest.words().unwrap().to_owned();
            let number = number_of(&mut asked);
            assert_eq!(asked.words(&number).unwrap(), here);
            assert_eq!(here.split(' ').count(), SHOWN);
            assert!(seen.insert(here));
            // the exchange goes on over the same channel
            guest.say(&Say::Welcome("w".repeat(MAX_TEXT))).unwrap();
            guest.say(&Say::Invited("two at once".into())).unwrap();
            assert!(matches!(asked.hear(SOON), Ok(Some(Say::Welcome(t))) if t.len() == MAX_TEXT));
            assert!(matches!(asked.hear(SOON), Ok(Some(Say::Invited(_)))));
            assert_eq!(asked.hear(Duration::ZERO).unwrap(), None);
            asked.say(&Say::Working).unwrap();
            assert_eq!(guest.hear(SOON).unwrap(), Some(Say::Working));
        }
    }
    /// The planted fault this channel is for: a machine in the middle, with a key of its own to
    /// each side, that passes on what both say as it is.
    fn middle(words: impl Fn(&[String; 4]) -> String) -> [String; 2] {
        let (first, first_at) = door();
        let (between, between_at) = door();
        thread::scope(|threads| {
            let newcomer = threads.spawn(move || {
                let mut asked = Asked::reach(between_at, SOON).unwrap();
                asked.knock(machine("atlas2")).unwrap();
                let number = number_of(&mut asked);
                (asked, number)
            });
            let heard = threads.spawn(|| arrival(&first).hear().unwrap());
            // (the middle: its own TLS to the newcomer, the first machine's own words in it)
            let mut to_first = Asked::reach(first_at, SOON).unwrap();
            let Arrival {
                socket,
                until,
                config,
                ..
            } = arrival(&between);
            let mut to_newcomer = Wire::handshake_until(
                Connection::Server(ServerConnection::new(config).unwrap()),
                socket,
                ALPN,
                until,
            )
            .unwrap();
            send(&mut to_newcomer, &to_first.offer).unwrap();
            let knock: Knock = receive(&mut to_newcomer).unwrap();
            to_first.line.send(&knock).unwrap();
            let mut guest = heard.join().unwrap();
            guest.words().unwrap();
            let number = number_of(&mut to_first);
            send(&mut to_newcomer, &Say::Number(number.clone())).unwrap();
            let (asked, told) = newcomer.join().unwrap();
            // (all it passed on is the same on both sides: only the key is not)
            assert_eq!(told, number);
            assert_eq!(asked.offer, to_first.offer);
            assert_eq!(asked.knock.as_ref().unwrap(), &knock);
            assert_eq!(asked.words(&told).unwrap(), {
                let parts = parts(&asked.certificate, &asked.offer, &knock, &told);
                spoken(&parts)
            });
            [&asked.certificate, &*first.certificate]
                .map(|key| words(&parts(key, &asked.offer, &knock, &number)))
        })
    }
    fn parts(certificate: &[u8], offer: &Offer, knock: &Knock, number: &str) -> [String; 4] {
        [
            hash(certificate),
            content_hash(offer).unwrap().as_str().to_owned(),
            content_hash(knock).unwrap().as_str().to_owned(),
            number.to_owned(),
        ]
    }
    #[test]
    fn a_machine_in_the_middle_makes_the_two_screens_differ() {
        let [there, here] = middle(|parts| spoken(parts));
        assert_ne!(
            there, here,
            "FAIL machine-in-the-middle: both screens show {here}"
        );
        // (and it is the key that tells: words without it would be the same on both screens)
        let [there, here] = middle(|parts| spoken(&parts[1..]));
        assert_eq!(there, here);
    }
    #[test]
    fn a_first_machine_is_held_to_the_number_it_was_asked_with() {
        let (door, at) = door();
        let (mut asked, mut guest) = pair(&door, at, "atlas2");
        // one that picks another number after it was told the newcomer's
        guest.number = Some(number().unwrap());
        guest.words().unwrap();
        let other = number_of(&mut asked);
        assert_eq!(asked.words(&other), Err(Error::Denied));
    }
    #[test]
    fn what_a_machine_says_of_itself_is_bounded() {
        let good = machine("atlas2");
        good.validate().unwrap();
        let bad = |change: fn(&mut Machine)| {
            let mut m = good.clone();
            change(&mut m);
            assert_eq!(m.validate(), Err(Error::Invalid), "{m:?}");
        };
        bad(|m| m.name.clear());
        bad(|m| m.name = "a".repeat(64));
        bad(|m| m.name = "at las".into());
        bad(|m| m.name = "atlas\u{1b}[2J".into());
        bad(|m| m.name = "atl\u{202e}as".into());
        bad(|m| m.release = "0.44.0\n".into());
        bad(|m| m.fingerprint = "AB".repeat(32));
        bad(|m| m.gpu = "G".repeat(65));
        bad(|m| m.gpu = "RTX\r4090".into());
        bad(|m| m.free = m.total + 1);
        bad(|m| (m.total, m.free) = (MAX_MIB + 1, 0));
        // a door takes no such machine, and none that says more than the record has
        let (door, at) = door();
        for record in [
            serde_json::json!({"machine": {"name": "x"}, "number": "ab".repeat(32)}),
            {
                let mut r = serde_json::json!({"machine": good, "number": "ab".repeat(32)});
                r["machine"]["name"] = "a\u{7}b".into();
                r
            },
            {
                let mut r = serde_json::json!({"machine": good, "number": "ab".repeat(32)});
                r["token"] = "x".into();
                r
            },
            serde_json::json!({"machine": good, "number": "ab"}),
        ] {
            thread::scope(|threads| {
                let asked = threads.spawn(|| {
                    let mut asked = Asked::reach(at, SOON).unwrap();
                    asked.line.send(&record).unwrap();
                    asked.hear(SOON).is_err()
                });
                assert_eq!(arrival(&door).hear().err(), Some(Error::Invalid));
                assert!(asked.join().unwrap());
            });
        }
        assert!(Say::Cannot("x".repeat(MAX_TEXT + 1)).validate().is_err());
        assert!(!name_ok("") && name_ok("den.home_2-a") && !name_ok("d\u{e9}n"));
        for at in ["8.8.8.8:9743", "0.0.0.0:9743"] {
            let cluster = uuid::Uuid::new_v4().to_string().parse().unwrap();
            assert!(Door::open(at.parse().unwrap(), "den", "0.44.0", cluster).is_err());
            assert!(Asked::reach(at.parse().unwrap(), SOON).is_err());
        }
    }
    /// One address holds no more than its share of the door, silent or slow; what it held is free
    /// as its time ends, and the real sockets are counted.
    #[test]
    fn a_silent_or_slow_machine_is_cut_in_time_and_holds_only_its_share() {
        let (door, at) = door();
        let sockets: Vec<TcpStream> = (0..12).map(|_| TcpStream::connect(at).unwrap()).collect();
        let mut taken = Vec::new();
        let until = Instant::now() + Duration::from_secs(2);
        while Instant::now() < until {
            taken.extend(door.try_accept().unwrap());
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(taken.len(), crate::listener::MAX_PER_IP);
        // (every other one was closed unheard)
        let mut closed = 0;
        for mut socket in sockets.iter().map(|s| s.try_clone().unwrap()) {
            socket
                .set_read_timeout(Some(Duration::from_millis(50)))
                .unwrap();
            closed += usize::from(matches!(socket.read(&mut [0]), Ok(0)));
        }
        assert_eq!(closed, 12 - crate::listener::MAX_PER_IP);
        let began = Instant::now();
        thread::scope(|threads| {
            for arrival in taken {
                threads.spawn(move || assert!(arrival.hear().is_err()));
            }
        });
        assert!(began.elapsed() < HEAR_TIME + Duration::from_secs(1));
        assert_eq!(door.budget.usage().unwrap().connections, 0);
        // a machine that shakes hands and then says nothing is cut by the same time
        thread::scope(|threads| {
            let began = Instant::now();
            let asked = threads.spawn(|| Asked::reach(at, SOON).unwrap());
            assert!(arrival(&door).hear().is_err());
            assert!(began.elapsed() < HEAR_TIME + Duration::from_secs(2));
            drop(asked.join().unwrap());
        });
        assert_eq!(door.budget.usage().unwrap().connections, 0);
    }
    #[test]
    fn a_machine_that_went_is_seen_and_its_place_is_free() {
        let (door, at) = door();
        let (asked, mut guest) = pair(&door, at, "atlas2");
        assert!(!guest.gone());
        assert_eq!(door.budget.usage().unwrap().connections, 1);
        drop(asked);
        let until = Instant::now() + Duration::from_secs(5);
        while !guest.gone() {
            assert!(Instant::now() < until);
            thread::sleep(Duration::from_millis(1));
        }
        drop(guest);
        assert_eq!(door.budget.usage().unwrap().connections, 0);
        // one that speaks out of turn is as good as gone
        let (mut asked, mut guest) = pair(&door, at, "atlas2");
        asked.say(&Say::Ready("let me in".into())).unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while !guest.gone() {
            assert!(Instant::now() < until);
            thread::sleep(Duration::from_millis(1));
        }
    }
}
