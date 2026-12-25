//! How the machines of a network find a cluster that waits for them: DNS-SD over multicast DNS,
//! on every interface that has a private address, IPv4 and IPv6. What is announced is the
//! cluster's name, its release and where it is asked; what is heard is anyone's word and gives no
//! trust: an address to ask at, checked and cut before it is shown.
use mdns_sd::{
    IfKind, IfPredicate, Receiver, ResolvedService, ServiceDaemon, ServiceEvent, ServiceInfo,
};
use starlings_security::{
    network::local_address,
    pairing::{name_ok, release_name_ok},
};
use std::{
    collections::BTreeMap,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, String>;

/// What an announced cluster waits for: machines that are new to it, which ask to be let in; or its
/// own, of which one is missing and may look for it at an address it had before. Each is a record
/// of its own kind, so that neither is taken for the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waits {
    New,
    Own,
}
impl Waits {
    fn service(self) -> &'static str {
        match self {
            Self::New => "_glyd-cluster._tcp.local.",
            Self::Own => "_glyd-back._tcp.local.",
        }
    }
}
/// The announcement's own version.
const RECORD: &str = "1";
/// The most clusters listed at once, and the most news of any read in one look.
pub const MOST: usize = 16;
pub const NEWS: usize = 1024;
/// How often the networks are asked while one looks.
const AGAIN: Duration = Duration::from_secs(10);

/// This machine's own addresses that announcements go out on and are heard on: private ones, no
/// loopback. A test build keeps to the one STARLINGS_TEST_ANNOUNCE_ON names, so that a test's
/// clusters are not announced to the network it runs in.
fn announced_on(ip: IpAddr) -> bool {
    #[cfg(any(debug_assertions, feature = "test-backend"))]
    if let Ok(only) = std::env::var("STARLINGS_TEST_ANNOUNCE_ON") {
        return only.parse() == Ok(ip);
    }
    match ip {
        IpAddr::V4(ip) => ip.is_private() || ip.is_link_local(),
        IpAddr::V6(ip) => ip.is_unique_local() || ip.is_unicast_link_local(),
    }
}

/// Multicast DNS on those interfaces, the ones that come later included; ended with a goodbye for
/// what it announced.
struct Multicast(ServiceDaemon);
impl Multicast {
    fn start() -> Result<Self> {
        let failed = |e: mdns_sd::Error| format!("multicast DNS: {e}");
        let this = Self(ServiceDaemon::new().map_err(failed)?);
        this.0.disable_interface(IfKind::All).map_err(failed)?;
        this.0
            .enable_interface(IfKind::Predicate(IfPredicate::new(|i| {
                announced_on(i.ip())
            })))
            .map_err(failed)?;
        Ok(this)
    }
}
impl Drop for Multicast {
    fn drop(&mut self) {
        if let Ok(ended) = self.0.shutdown() {
            let _ = ended.recv_timeout(Duration::from_secs(1));
        }
    }
}

/// Why nothing this program sends to the machines around it goes out, where that is so on every
/// interface it announces on: what a Mac says of a program it does not let onto the local network.
pub fn blocked() -> Option<String> {
    // (an empty question of multicast DNS, which every listener passes over)
    let send = |ip: IpAddr| -> std::io::Result<()> {
        let socket = std::net::UdpSocket::bind((ip, 0))?;
        socket.set_multicast_ttl_v4(1)?;
        socket.send_to(&[0; 12], "224.0.0.251:5353").map(drop)
    };
    let own = starlings_security::network::interfaces().ok()?;
    let mut why = None;
    for i in own.iter().map(|i| i.address) {
        if !i.is_ipv4() || !announced_on(i) {
            continue;
        }
        match send(i) {
            Ok(()) => return None,
            Err(e) => why = Some(e.to_string()),
        }
    }
    why
}

/// A cluster that waits for machines, as it is announced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cluster {
    pub name: String,
    pub release: String,
    /// Where it is asked.
    pub at: SocketAddr,
}
impl Cluster {
    fn record(&self, waits: Waits) -> Result<ServiceInfo> {
        // (a name of its own for the record and its host: the computer's own name is not told, and
        // no other announcement can be mistaken for this one's)
        let own = uuid::Uuid::new_v4().simple().to_string();
        let properties = [
            ("v", RECORD),
            ("name", &self.name),
            ("r", &self.release),
            ("at", &self.at.to_string()),
        ];
        let mut record = ServiceInfo::new(
            waits.service(),
            &own,
            &format!("glyd-{own}.local."),
            "",
            self.at.port(),
            &properties[..],
        )
        .map_err(|e| format!("multicast DNS: {e}"))?
        .enable_addr_auto();
        record.set_requires_probe(false);
        Ok(record)
    }
    /// The cluster of a record, where it is one this program reads and every word of it is what
    /// such a word may be.
    fn read(record: &ResolvedService) -> Option<Self> {
        if record.get_properties().len() > 16 {
            return None;
        }
        let word = |key| record.get_property_val_str(key);
        let cluster = Self {
            name: word("name").filter(|n| name_ok(n))?.to_owned(),
            release: word("r").filter(|r| release_name_ok(r))?.to_owned(),
            at: word("at")
                .filter(|a| a.len() <= 64)?
                .parse()
                .ok()
                .filter(|a| local_address(*a, false))
                // (one's own computer, where a test announces there)
                .filter(|a| !a.ip().is_loopback() || announced_on(Ipv4Addr::LOCALHOST.into()))?,
        };
        (word("v") == Some(RECORD)).then_some(cluster)
    }
}

/// `cluster` announced, for as long as this is held.
pub struct Announced {
    _on: Multicast,
}
impl Announced {
    pub fn start(cluster: &Cluster, waits: Waits) -> Result<Self> {
        let on = Multicast::start()?;
        on.0.register(cluster.record(waits)?)
            .map_err(|e| format!("multicast DNS: {e}"))?;
        Ok(Self { _on: on })
    }
}

/// The clusters announced here, as they come and go.
pub struct Look {
    heard: Receiver<ServiceEvent>,
    asked: Instant,
    read: usize,
    seen: Seen,
    on: Multicast,
    waits: Waits,
}
impl Look {
    pub fn start(waits: Waits) -> Result<Self> {
        let on = Multicast::start()?;
        Ok(Self {
            heard: Self::ask(&on, waits)?,
            waits,
            asked: Instant::now(),
            read: 0,
            seen: Seen::default(),
            on,
        })
    }
    fn ask(on: &Multicast, waits: Waits) -> Result<Receiver<ServiceEvent>> {
        on.0.browse(waits.service())
            .map_err(|e| format!("multicast DNS: {e}"))
    }
    /// What came and went since the last call.
    pub fn news(&mut self) -> Vec<News> {
        // (a question sent before this program was let onto the network, or before a link came up,
        // is lost, and the next ones come ever later: asked anew, it goes out at once. What is
        // known already is told again, and passed over)
        if self.asked.elapsed() >= AGAIN
            && self.heard.is_empty()
            && let Ok(again) = Self::ask(&self.on, self.waits)
        {
            (self.heard, self.asked) = (again, Instant::now());
        }
        let mut news = Vec::new();
        while self.read < NEWS
            && let Ok(event) = self.heard.try_recv()
        {
            let changed = match event {
                ServiceEvent::ServiceResolved(record) => self
                    .seen
                    .found(record.get_fullname(), Cluster::read(&record)),
                ServiceEvent::ServiceRemoved(_, name) => {
                    self.seen.left(&name).into_iter().collect()
                }
                _ => Vec::new(),
            };
            self.read += changed.len();
            news.extend(changed);
        }
        news
    }
    /// Whether so much was announced here that no more of it is read.
    pub fn flooded(&self) -> bool {
        self.read >= NEWS
    }
    pub fn seen(&self) -> &Seen {
        &self.seen
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum News {
    New(usize, Cluster),
    Gone(usize, Cluster),
}
/// The clusters heard of, each under the number it was shown with. A number stands for what it was
/// shown with and nothing else: a record that changes is another cluster, with another number.
#[derive(Default)]
pub struct Seen {
    here: BTreeMap<String, (usize, Cluster)>,
    last: usize,
}
impl Seen {
    fn found(&mut self, record: &str, cluster: Option<Cluster>) -> Vec<News> {
        let mut news = Vec::new();
        if self.here.get(record).map(|(_, c)| c) == cluster.as_ref() && cluster.is_some() {
            return news;
        }
        news.extend(self.left(record));
        if let Some(cluster) = cluster
            && self.here.len() < MOST
        {
            self.last += 1;
            self.here
                .insert(record.to_owned(), (self.last, cluster.clone()));
            news.push(News::New(self.last, cluster));
        }
        news
    }
    fn left(&mut self, record: &str) -> Option<News> {
        let (number, cluster) = self.here.remove(record)?;
        Some(News::Gone(number, cluster))
    }
    pub fn all(&self) -> impl Iterator<Item = (usize, &Cluster)> {
        self.here.values().map(|(number, c)| (*number, c))
    }
    /// The cluster shown under `number`, while it is announced.
    pub fn number(&self, number: usize) -> Option<&Cluster> {
        self.all().find(|(n, _)| *n == number).map(|(_, c)| c)
    }
    /// The one cluster this machine can join as it is, where there is exactly one: of its
    /// `release`, and of the name `wanted` where the operator gave one.
    pub fn only(&self, release: &str, wanted: Option<&str>) -> Option<&Cluster> {
        let mut can = self
            .all()
            .map(|(_, c)| c)
            .filter(|c| why_not(c, release, wanted).is_none());
        can.next().filter(|_| can.next().is_none())
    }
}
/// Why this machine does not join `cluster` as it is.
pub fn why_not(cluster: &Cluster, release: &str, wanted: Option<&str>) -> Option<String> {
    if let Some(wanted) = wanted
        && cluster.name != wanted
    {
        return Some(format!("another cluster than {wanted}"));
    }
    (cluster.release != release).then(|| {
        format!(
            "it runs Glyd {}, this machine {release}: a cluster runs one release. Install the \
             same release on both",
            cluster.release
        )
    })
}

/// This computer's name as a cluster's or a machine's: its first part, the characters a name has
/// none of made '-'; "machine" where it has none.
pub fn own_name() -> String {
    #[cfg(unix)]
    let name = rustix::system::uname()
        .nodename()
        .to_string_lossy()
        .into_owned();
    #[cfg(not(unix))]
    let name = std::env::var("COMPUTERNAME").unwrap_or_default();
    clean(&name)
}
fn clean(name: &str) -> String {
    let first = name.split('.').next().unwrap_or_default();
    let clean: String = first
        .chars()
        .map(|c| match c {
            c if c.is_ascii_alphanumeric() || c == '-' || c == '_' => c,
            _ => '-',
        })
        .take(63)
        .collect();
    match clean.trim_matches('-') {
        "" => "machine".into(),
        name => name.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cluster(name: &str, at: &str) -> Cluster {
        Cluster {
            name: name.into(),
            release: "0.44.0".into(),
            at: at.parse().unwrap(),
        }
    }
    fn record(changes: &[(&str, &str)]) -> ResolvedService {
        let mut words = BTreeMap::from([
            ("v", "1"),
            ("name", "den"),
            ("r", "0.44.0"),
            ("at", "192.168.1.10:9743"),
        ]);
        words.extend(changes.iter().copied());
        let words: Vec<(&str, &str)> = words.into_iter().collect();
        ServiceInfo::new(
            Waits::New.service(),
            "x",
            "x.local.",
            "192.168.1.10",
            9743,
            &words[..],
        )
        .unwrap()
        .as_resolved_service()
    }
    #[test]
    fn a_record_is_read_only_where_every_word_of_it_is_one() {
        assert_eq!(
            Cluster::read(&record(&[])),
            Some(cluster("den", "192.168.1.10:9743"))
        );
        assert_eq!(
            Cluster::read(&record(&[("at", "[fd00::1]:9743"), ("later", "x")]))
                .unwrap()
                .at,
            "[fd00::1]:9743".parse().unwrap()
        );
        for bad in [
            ("v", "2"),
            ("name", ""),
            ("name", "den\u{1b}[2J"),
            ("name", "den home"),
            ("name", "a\u{202e}b"),
            ("r", "0.44.0\n"),
            ("at", "8.8.8.8:9743"),
            ("at", "192.168.1.10:0"),
            ("at", "0.0.0.0:9743"),
            ("at", "[fe80::1]:9743"),
            ("at", "atlas.local:9743"),
        ] {
            assert_eq!(Cluster::read(&record(&[bad])), None, "{bad:?}");
        }
        let long = "n".repeat(64);
        assert_eq!(Cluster::read(&record(&[("name", &long)])), None);
        let many: Vec<(String, String)> = (0..20).map(|k| (format!("k{k}"), "x".into())).collect();
        let many: Vec<(&str, &str)> = many.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        assert_eq!(Cluster::read(&record(&many)), None);
        // what this program announces, it reads
        let own = cluster("den", "[fd00::1]:9743");
        let announced = own.record(Waits::New).unwrap().as_resolved_service();
        assert_eq!(Cluster::read(&announced), Some(own.clone()));
        // (one that waits for its own is another kind of record: no new machine lists it)
        let back = own.record(Waits::Own).unwrap();
        assert_ne!(back.get_type(), Waits::New.service());
        assert_eq!(announced.get_properties().len(), 4);
    }
    #[test]
    fn a_number_stands_for_what_it_was_shown_with() {
        let mut seen = Seen::default();
        let (a, b) = (
            cluster("den", "192.168.1.10:9743"),
            cluster("den", "192.168.1.66:9743"),
        );
        assert_eq!(seen.found("x", Some(a.clone())), [News::New(1, a.clone())]);
        assert!(seen.found("x", Some(a.clone())).is_empty());
        assert_eq!(seen.only("0.44.0", None), Some(&a));
        // the same record with another address: number 1 is not that one
        assert_eq!(
            seen.found("x", Some(b.clone())),
            [News::Gone(1, a.clone()), News::New(2, b.clone())]
        );
        assert_eq!((seen.number(1), seen.number(2)), (None, Some(&b)));
        // a record that no more reads as a cluster is gone, and so is one that is taken back
        assert_eq!(seen.found("x", None), [News::Gone(2, b)]);
        assert_eq!(seen.left("x"), None);
        for k in 0..40 {
            seen.found(&format!("r{k}"), Some(a.clone()));
        }
        assert_eq!(seen.all().count(), MOST);
        assert_eq!(seen.only("0.44.0", None), None);
    }
    #[test]
    fn another_release_or_name_is_said_in_words() {
        let mut seen = Seen::default();
        seen.found("a", Some(cluster("den", "192.168.1.10:9743")));
        let mut old = cluster("lab", "192.168.1.11:9743");
        old.release = "0.43.0".into();
        seen.found("b", Some(old.clone()));
        assert_eq!(seen.only("0.44.0", None).unwrap().name, "den");
        assert_eq!(seen.only("0.44.0", Some("lab")), None);
        assert_eq!(
            why_not(&old, "0.44.0", None).unwrap(),
            "it runs Glyd 0.43.0, this machine 0.44.0: a cluster runs one release. Install the \
             same release on both"
        );
        assert_eq!(
            why_not(&old, "0.43.0", Some("den")).unwrap(),
            "another cluster than den"
        );
        assert_eq!(why_not(&old, "0.43.0", Some("lab")), None);
    }
    #[test]
    fn a_computers_name_becomes_one_that_can_be_announced() {
        for (name, clean_name) in [
            ("atlas.home.arpa", "atlas"),
            ("Ada\u{2019}s Mac", "Ada-s-Mac"),
            ("", "machine"),
            ("...", "machine"),
            ("\u{1b}[2J", "2J"),
        ] {
            assert_eq!(clean(name), clean_name);
            assert!(name_ok(&clean(name)));
        }
        assert!(name_ok(&clean(&"n".repeat(300))));
        assert!(name_ok(&own_name()));
    }
}
