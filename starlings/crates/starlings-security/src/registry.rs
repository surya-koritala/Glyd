//! Durable membership fencing and transient, monotonic resource freshness.
use crate::{
    Authority, EnrollmentReader, Error, Identity, Invitation, PendingEnrollment, PrivateDir,
    Result, Role, Trust, decode,
    enrollment::{Member, read_record},
    orders::{Asks, Held, Orders, Said, Told},
    presence::{End, Presences, Word},
    receive, send,
    transport::{self, Turn},
    votes::{As, Choice, Edition, Key, Offer, Offered, Proof, Vote},
};
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use starlings_protocol::{
    ClusterId, Decimal, FixtureMode, MachineFacts, NodeCapabilities, NodeCapabilitiesState, NodeId,
    SnapshotId, Version,
};
use std::{
    cell::Cell,
    collections::BTreeMap,
    net::{IpAddr, SocketAddr, TcpStream},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant, SystemTime},
};
use uuid::Uuid;

pub(crate) const ALPN: &[u8] = b"starlings-registry/1";
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(2);
pub const REGISTRY_TTL: Duration = Duration::from_secs(6);
/// How long after its last answer a program counts itself as online, as the coordinator reckons it.
/// The program counts `REGISTRY_TTL` from before it asked (`RegistryClient::heartbeat`: `started`),
/// the coordinator from when it had read the question (`PendingHeartbeat::received`), which is
/// later: so the program is done first, however long the answer is on its way. The rest is for two
/// clocks of which one runs a little faster.
const FORMER: Duration = REGISTRY_TTL.saturating_add(Duration::from_millis(100));
/// What a coordinator gives a machine that ends with the epoch it was given in.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Given {
    /// A stage's part of a request (`StageIssuer`).
    Lease(Decimal),
    /// A connection over which a machine is told what to do (`GenerationStream`).
    Control(AuthorityEpoch),
    /// A measurement of the way between it and the coordinator (`probes`).
    Measurement(AuthorityEpoch),
}
const EXCHANGE_TIME: Duration = Duration::from_secs(3);
const SAMPLE_WINDOW: u64 = 256;
pub(crate) const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS registry_boots (node TEXT PRIMARY KEY REFERENCES members(node), counter TEXT NOT NULL, incarnation TEXT NOT NULL, sample_counter TEXT NOT NULL);";
/// Spread up to 64 devices across the shared 32-admissions/second listener budget.
pub fn heartbeat_delay() -> Duration {
    HEARTBEAT_INTERVAL + Duration::from_millis(u64::from(Uuid::new_v4().as_bytes()[0]) * 1000 / 255)
}

/// Another number on each machine, and each time (`Choice::new`).
fn lot() -> u8 {
    Uuid::new_v4().as_bytes()[0]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeStatus {
    Online,
    Offline,
    Draining,
    Revoked,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSummary {
    pub node: NodeId,
    pub role: Role,
    pub status: NodeStatus,
    pub schedulable: bool,
    pub fresh_links: usize,
    /// Where the cluster has a standby (#582): whether this node's machine coordinates, or stands
    /// by to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duty: Option<crate::standby::Duty>,
    /// Whether the machine is heard, how long it was away and why (`presence`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence: Option<crate::Presence>,
    /// Where the machine says its stage listens now (`RegistryClient::stands_at`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<IpAddr>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuthorityEpoch {
    pub number: Decimal,
    pub incarnation: Uuid,
}
impl AuthorityEpoch {
    fn valid(self) -> bool {
        (self.number.0 == 0) == self.incarnation.is_nil()
    }
    pub(crate) fn initial() -> Self {
        Self {
            number: Decimal(0),
            incarnation: Uuid::nil(),
        }
    }
}
/// One batch from a real probe; replaying a batch never refreshes its receive time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceSample {
    pub sequence: Decimal,
    pub capabilities: NodeCapabilities,
    pub links: Vec<LinkSample>,
}
/// A current diagnostic view, not another observation to replay into a registry.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResourceView {
    pub sample: ResourceSample,
    /// Original sample age plus receiver elapsed time; reading status cannot renew it.
    pub age_ms: u32,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LinkSample {
    pub peer: NodeId,
    pub age_ms: u32,
    pub rtt_us: u32,
    pub bytes_per_second: Decimal,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Heartbeat {
    version: Version,
    boot: Decimal,
    boot_id: Uuid,
    sequence: Decimal,
    epoch: AuthorityEpoch,
    /// Where several can coordinate: what `epoch`'s coordinator proved it with (`votes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    proof: Option<Proof>,
    draining: bool,
    /// With `draining`: it starts again by itself.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    again: bool,
    /// With `draining`: it leaves the cluster.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    leaves: bool,
    sample: Option<ResourceSample>,
    #[serde(default)]
    keep_alive: bool,
    /// The revision of the cluster's notice this worker holds (0: none yet); absent where it asks
    /// for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    notice: Option<Decimal>,
    /// How long this device has not heard the coordinator, where that is past `REGISTRY_TTL`:
    /// its word to a standby (#582).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    silent_ms: Option<u32>,
    /// The digest of the coordinator's copy this machine holds as its standby (empty: none yet);
    /// absent where it asks for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    copy: Option<String>,
    /// With `silent_ms`, where several can coordinate: which of them has this machine's word.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vote: Option<Vote>,
    /// This machine's address for the others, which may be another one than when it joined.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    at: Option<IpAddr>,
    /// The release of the program that says this (none: one from before they said it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    release: Option<String>,
    /// What a worker that runs models beside the cluster's plan holds and says; absent where it
    /// asks for none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    orders: Option<Asks>,
    /// What this machine says of itself for the people who run the cluster (`MachineFacts`), now
    /// and then. Read apart from the rest: facts that cannot be read are no reason to take the
    /// machine for gone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    facts: Option<serde_json::Value>,
}
/// All that is read of a removed machine's heartbeat: which one its answer is for. Its numbers, its
/// word, its sample and where it says it is are not looked at.
#[derive(Deserialize)]
struct FromRemoved {
    boot_id: Uuid,
    sequence: Decimal,
}
impl From<FromRemoved> for Heartbeat {
    /// (at boot 0, which no registry takes)
    fn from(said: FromRemoved) -> Self {
        Self {
            version: Version,
            boot: Decimal(0),
            boot_id: said.boot_id,
            sequence: said.sequence,
            epoch: AuthorityEpoch {
                number: Decimal(0),
                incarnation: Uuid::nil(),
            },
            proof: None,
            draining: false,
            again: false,
            leaves: false,
            sample: None,
            keep_alive: false,
            notice: None,
            silent_ms: None,
            copy: None,
            vote: None,
            at: None,
            release: None,
            orders: None,
            facts: None,
        }
    }
}
fn removed(database: &Connection, node: NodeId) -> Result<bool> {
    Ok(database.query_row(
        "SELECT EXISTS(SELECT 1 FROM revoked WHERE node=?1)",
        [node.to_string()],
        |r| r.get(0),
    )?)
}
/// The next heartbeat of `node` on `stream`. Whether it was removed is known before a byte of it
/// is read.
fn heard_of(
    access: &crate::authorization::Access,
    node: NodeId,
    stream: &mut transport::Wire,
) -> Result<Heartbeat> {
    let removed = removed(&access.lock()?.database, node)?;
    match removed {
        true => receive::<FromRemoved>(stream).map(Heartbeat::from),
        false => receive(stream),
    }
}
/// A copy of the coordinator that follows its answer, as `bytes` bytes (#582).
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CopyHead {
    sha256: String,
    bytes: u32,
}
/// What the first machine has for every worker, given with the answer to a worker's heartbeat
/// (#582): the cluster's plan. Its words are not read here; a worker checks them before it acts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Notice {
    /// Increasing: a worker takes only a later one than it holds.
    pub revision: Decimal,
    pub text: String,
}
impl Notice {
    /// Fits an answer beside a renewed certificate (`MAX_RECORD`).
    pub const MAX_TEXT: usize = 8 * 1024;
    const FILE: &str = "notice.json";
    fn validate(&self) -> Result<()> {
        if self.revision.0 == 0
            || self.text.is_empty()
            || self.text.len() > Self::MAX_TEXT
            || !self.text.bytes().all(|b| b.is_ascii_graphic())
        {
            return Err(Error::Invalid);
        }
        Ok(())
    }
    /// The one saved in `directory`, none where none was.
    pub fn load(directory: &PrivateDir) -> Result<Option<Self>> {
        match directory.open_file(Self::FILE) {
            Ok(_) => {
                let notice: Self = read_record(directory, Self::FILE)?;
                notice.validate()?;
                Ok(Some(notice))
            }
            Err(private_fs::Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
    pub fn save(&self, directory: &PrivateDir) -> Result<()> {
        self.validate()?;
        Ok(directory.write_atomic_durable(Self::FILE, &serde_json::to_vec(self)?)?)
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct HeartbeatReply {
    version: Version,
    boot_id: Uuid,
    sequence: Decimal,
    epoch: AuthorityEpoch,
    status: NodeStatus,
    reconciled: bool,
    #[serde(default)]
    certificate: Option<Member>,
    #[serde(default)]
    reenrollment_required: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sample_sequence_floor: Option<Decimal>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    notice: Option<Notice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    copy: Option<CopyHead>,
    /// The newest edition of the coordinator that a standby has confirmed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    newest: Option<Edition>,
    /// The proof of `epoch`, for a machine to show it where it asks next.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    proof: Option<Proof>,
    /// A standby's answer, which is no coordinator's: nothing else in it counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    offer: Option<Offer>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    orders: Option<Told>,
    /// The heartbeat does not count, and nothing else in the answer does either.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    refused: Option<Refused>,
}
/// Why a coordinator that heard a machine does not take it in now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refused {
    /// Another machine started again less than `REGISTRY_TTL` ago: this one is next, or after it.
    Turn,
    /// Most machines of the cluster do not follow this coordinator, or none does any more.
    Unfollowed,
    Other,
}
impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Turn => "another machine started again just now, this one waits its turn",
            Self::Unfollowed => "most machines do not follow that coordinator",
            Self::Other => "that coordinator does not take what this machine says",
        })
    }
}
impl HeartbeatReply {
    fn new(request: &Heartbeat, epoch: AuthorityEpoch, status: NodeStatus) -> Self {
        Self {
            version: Version,
            boot_id: request.boot_id,
            sequence: request.sequence,
            epoch,
            status,
            reconciled: false,
            certificate: None,
            reenrollment_required: false,
            sample_sequence_floor: None,
            notice: None,
            copy: None,
            newest: None,
            proof: None,
            offer: None,
            orders: None,
            refused: None,
        }
    }
}
// Instant may pause across OS suspend. The wall clock can only shorten freshness:
// forward jumps expire it; backward jumps refuse it until a new authenticated exchange.
#[derive(Clone, Copy)]
struct Observed {
    monotonic: Instant,
    wall: SystemTime,
}
impl Observed {
    fn at(monotonic: Instant) -> Self {
        Self {
            monotonic,
            wall: SystemTime::now(),
        }
    }
    fn elapsed(self, now: Instant) -> Option<Duration> {
        Some(
            now.checked_duration_since(self.monotonic)?
                .max(self.wall.elapsed().ok()?),
        )
    }
}
struct Observation {
    epoch: AuthorityEpoch,
    worker: bool,
    sample_enabled: bool,
    boot: u64,
    boot_id: Uuid,
    sequence: u64,
    received: Observed,
    draining: bool,
    sample: Option<(ResourceSample, Observed)>,
    facts: Option<(MachineFacts, Observed)>,
}
pub(crate) struct Registry {
    pub epoch: AuthorityEpoch,
    nodes: BTreeMap<NodeId, Observation>,
    last_worker_restart: Option<Instant>,
    /// Why the latest heartbeat was refused, where it was.
    refuses: Refused,
    /// Whether anything was given in this epoch (`gives`).
    given: Cell<bool>,
    /// Until when a machine that started again in this epoch is given nothing (`FORMER`).
    former: BTreeMap<NodeId, Instant>,
    pub notice: Option<Notice>,
    /// #582: the machines that hold what this coordinator is, with its own among them; the
    /// machines enrolled, their words while this one waits, and whether one of them named a later
    /// epoch than this one's.
    pub holders: Vec<NodeId>,
    pub machines: usize,
    pub waiting: Option<crate::votes::Waiting>,
    pub key: Key,
    /// Which edition of the coordinator this is, and the newest that a standby has confirmed.
    pub edition: Edition,
    pub confirmed: Edition,
    pub superseded: bool,
    /// Since when a standby goes on that most of the machines do not follow yet, and at which
    /// epoch it was.
    pub alone: Option<(Instant, AuthorityEpoch)>,
    pub asked: crate::standby::Asked,
    /// Where each says that it is.
    pub places: BTreeMap<NodeId, IpAddr>,
    /// Which machines are there, and when the time was last counted for them.
    pub presences: Presences,
    pub passed: Instant,
    /// The one release of the programs in this cluster (None: it is not looked at).
    pub release: Option<String>,
    /// What each worker is asked to run beside the plan, and what it says of itself.
    pub orders: Orders,
}
fn advance_epoch(database: &Connection) -> Result<AuthorityEpoch> {
    let previous: Option<String> = database
        .query_row(
            "SELECT value FROM settings WHERE name='registry_epoch'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    let previous: AuthorityEpoch = previous
        .map(|v| decode(v.as_bytes()))
        .transpose()?
        .unwrap_or_else(AuthorityEpoch::initial);
    if !previous.valid() {
        return Err(Error::Storage);
    }
    let epoch = AuthorityEpoch {
        number: Decimal(previous.number.0.checked_add(1).ok_or(Error::Capacity)?),
        incarnation: Uuid::new_v4(),
    };
    database.execute("INSERT INTO settings VALUES ('registry_epoch',?1) ON CONFLICT(name) DO UPDATE SET value=excluded.value", [serde_json::to_string(&epoch)?])?;
    Ok(epoch)
}
impl Registry {
    fn start(database: &Connection, key: Key) -> Result<Self> {
        database.execute_batch(SCHEMA)?;
        let transaction = database.unchecked_transaction()?;
        let epoch = advance_epoch(&transaction)?;
        transaction.commit()?;
        Ok(Self {
            epoch,
            nodes: BTreeMap::new(),
            last_worker_restart: None,
            refuses: Refused::Other,
            given: Cell::new(false),
            former: BTreeMap::new(),
            notice: None,
            holders: crate::standby::holders(database)?,
            machines: 0,
            waiting: None,
            key,
            edition: crate::standby::edition(database)?.0,
            confirmed: Edition::default(),
            superseded: false,
            alone: None,
            asked: Default::default(),
            places: BTreeMap::new(),
            presences: Presences::default(),
            passed: Instant::now(),
            release: None,
            orders: Orders::default(),
        })
    }
    /// The registry of a standby (#582): the epoch it was given, and no authority yet.
    pub(crate) fn waiting(database: &Connection, directory: &PrivateDir, key: Key) -> Result<Self> {
        database.execute_batch(SCHEMA)?;
        let epoch: String = database.query_row(
            "SELECT value FROM settings WHERE name='registry_epoch'",
            [],
            |r| r.get(0),
        )?;
        let epoch: AuthorityEpoch = decode(epoch.as_bytes())?;
        if !epoch.valid() {
            return Err(Error::Storage);
        }
        Ok(Self {
            epoch,
            nodes: BTreeMap::new(),
            last_worker_restart: None,
            refuses: Refused::Other,
            given: Cell::new(false),
            former: BTreeMap::new(),
            notice: Notice::load(directory)?,
            holders: crate::standby::holders(database)?,
            machines: 0,
            waiting: Some(crate::standby::waiting(database, &key)?),
            key,
            edition: crate::standby::edition(database)?.0,
            confirmed: Edition::default(),
            superseded: false,
            alone: None,
            asked: Default::default(),
            places: BTreeMap::new(),
            presences: Presences::default(),
            passed: Instant::now(),
            release: None,
            orders: Orders::default(),
        })
    }
    /// Whether another machine can go on as the coordinator.
    pub(crate) fn shared(&self) -> bool {
        self.holders.len() > 1
    }
    /// Whether this coordinator may place work now: always where it has no standby; where it has
    /// one, while most of the machines answer it at its epoch and none has named a later one, so
    /// that no two coordinators can.
    pub(crate) fn places(&self, now: Instant) -> bool {
        self.waiting.is_none()
            && !self.superseded
            && (!self.shared()
                || crate::votes::most(
                    self.nodes
                        .values()
                        .filter(|o| o.worker && o.epoch == self.epoch && fresh(now, o.received, 0))
                        .count(),
                    self.machines,
                ))
    }
    fn heartbeat(
        &mut self,
        database: &Connection,
        member: &Member,
        request: &Heartbeat,
        now: Instant,
    ) -> Result<HeartbeatReply> {
        self.refuses = Refused::Other;
        if request.boot.0 == 0 || request.boot_id.is_nil() || request.sequence.0 == 0 {
            return Err(Error::Invalid);
        }
        if let Some(sample) = &request.sample {
            validate_sample(sample, member)?;
        }
        if member.role != Role::Worker && (self.waiting.is_some() || request.vote.is_some()) {
            return Err(Error::Denied);
        }
        // (#582: a standby hears a machine's word and gives nothing but its own: the machine asks
        // the next address)
        if let Some(waiting) = &mut self.waiting {
            let silent = Duration::from_millis(request.silent_ms.unwrap_or(0).into());
            let said = (
                (request.epoch.number.0, request.proof),
                silent,
                request.vote.unwrap_or_default(),
            );
            let own = (self.epoch.number.0, self.edition);
            let offer = waiting.heard(member.node, said, own, now)?;
            return Ok(HeartbeatReply {
                offer: Some(offer),
                ..HeartbeatReply::new(request, self.epoch, NodeStatus::Offline)
            });
        }
        // (one machine's word is enough here: it may be the only one yet that heard the later
        // coordinator, and it takes work from no other from then on. What it promised is not
        // enough: many give their word and are back before anybody goes on. Nor is a number that
        // no coordinator ran at)
        let named = request.epoch.number.0;
        if self.shared() && named > self.epoch.number.0 {
            if member.role != Role::Worker || !self.key.proves(As::Epoch, named, request.proof) {
                return Err(Error::Denied);
            }
            self.superseded = true;
        }
        // (where most machines have not asked this coordinator for a while, the ones that do are
        // sent to its standbys, one of which may have gone on without it)
        if self.superseded
            || (self.shared()
                && member.role == Role::Worker
                && !self
                    .asked
                    .by(member.node, (self.machines, self.holders.len()), now))
        {
            self.refuses = Refused::Unfollowed;
            return Err(Error::Denied);
        }
        let saved: Option<(String, String)> = database
            .query_row(
                "SELECT counter,incarnation FROM registry_boots WHERE node=?1",
                [member.node.to_string()],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .optional()?;
        let previous = saved
            .map(|(counter, id)| {
                Ok::<_, Error>((
                    counter.parse::<u64>().map_err(|_| Error::Storage)?,
                    id.parse::<Uuid>().map_err(|_| Error::Storage)?,
                ))
            })
            .transpose()?;
        if let Some((counter, id)) = previous
            && (request.boot.0 < counter || (request.boot.0 == counter && request.boot_id != id))
        {
            return Ok(HeartbeatReply {
                reenrollment_required: true,
                ..HeartbeatReply::new(request, self.epoch, NodeStatus::Offline)
            });
        }
        // (what was given in this epoch may be with the machine's former program, and ends with the
        // epoch. Where nothing was, the machine comes into this one, and so do all that start
        // again together: none waits for another)
        let again = member.role == Role::Worker
            && previous.is_some_and(|(counter, _)| request.boot.0 > counter);
        let opens = again && self.given.get();
        if opens
            && self
                .last_worker_restart
                .is_some_and(|at| now.saturating_duration_since(at) < REGISTRY_TTL)
        {
            self.refuses = Refused::Turn;
            return Err(Error::Capacity);
        }
        if previous.is_none_or(|(counter, _)| request.boot.0 > counter) {
            // ponytail: a worker restart fences the whole 64-node cluster; use per-worker
            // plan incarnations only if measured restart churn warrants a protocol change.
            if again
                && !opens
                && let Some(former) = self.nodes.remove(&member.node)
                && former.epoch == self.epoch
                && !former.draining
            {
                let until = former.received.monotonic + FORMER;
                self.former.insert(member.node, until);
            }
            let transaction = database.unchecked_transaction()?;
            let epoch = if opens {
                // Invalidate before attempting durable publication: storage failure stays closed.
                for observation in self.nodes.values_mut() {
                    observation.epoch = AuthorityEpoch::initial();
                }
                advance_epoch(&transaction)?
            } else {
                self.epoch
            };
            transaction.execute("INSERT INTO registry_boots VALUES (?1,?2,?3,'0') ON CONFLICT(node) DO UPDATE SET counter=excluded.counter, incarnation=excluded.incarnation, sample_counter='0'", (member.node.to_string(), request.boot.0.to_string(), request.boot_id.to_string()))?;
            transaction.commit()?;
            if epoch != self.epoch {
                self.last_worker_restart = Some(now);
                self.given.set(false);
                self.former.clear();
            }
            self.epoch = epoch;
        }
        let saved_sample: String = database.query_row(
            "SELECT sample_counter FROM registry_boots WHERE node=?1",
            [member.node.to_string()],
            |r| r.get(0),
        )?;
        let saved_sample = saved_sample.parse::<u64>().map_err(|_| Error::Storage)?;
        let old_sample = self
            .nodes
            .get(&member.node)
            .filter(|o| o.boot == request.boot.0)
            .and_then(|o| o.sample.as_ref());
        // After restart, the entire durable reservation is a replay tombstone.
        let sample_sequence_floor = request
            .sample
            .as_ref()
            .filter(|s| old_sample.is_none() && s.sequence.0 <= saved_sample)
            .map(|_| {
                saved_sample
                    .checked_add(1)
                    .map(Decimal)
                    .ok_or(Error::Capacity)
            })
            .transpose()?;
        let reconciled = request.epoch == self.epoch;
        if reconciled {
            if let Some(old) = self.nodes.get(&member.node) {
                if old.boot == request.boot.0
                    && (old.boot_id != request.boot_id || request.sequence.0 <= old.sequence)
                {
                    return Err(Error::Replay);
                }
                if let (Some((old_sample, _)), Some(sample)) = (&old.sample, &request.sample)
                    && old.boot == request.boot.0
                    && (sample.sequence.0 < old_sample.sequence.0
                        || (sample.sequence == old_sample.sequence && sample != old_sample))
                {
                    return Err(Error::Replay);
                }
            }
            if self.nodes.len() >= 64 && !self.nodes.contains_key(&member.node) {
                return Err(Error::Capacity);
            }
            let sample = match &request.sample {
                Some(_) if sample_sequence_floor.is_some() => None,
                Some(new) if old_sample.is_none_or(|(old, _)| new.sequence.0 > old.sequence.0) => {
                    if new.sequence.0 > saved_sample
                        && database.execute(
                            "UPDATE registry_boots SET sample_counter=?1 WHERE node=?2",
                            (
                                new.sequence.0.saturating_add(SAMPLE_WINDOW - 1).to_string(),
                                member.node.to_string(),
                            ),
                        )? != 1
                    {
                        return Err(Error::Storage);
                    }
                    Some((new.clone(), Observed::at(now)))
                }
                // Exact repeats retain their original age, including after omission.
                _ => old_sample.cloned(),
            };
            let said = request.facts.clone().and_then(MachineFacts::read);
            let facts = match said {
                Some(facts) => Some((facts, Observed::at(now))),
                None => self
                    .nodes
                    .get_mut(&member.node)
                    .and_then(|o| o.facts.take()),
            };
            self.nodes.insert(
                member.node,
                Observation {
                    epoch: self.epoch,
                    worker: member.role == Role::Worker,
                    sample_enabled: request.sample.is_some(),
                    boot: request.boot.0,
                    boot_id: request.boot_id,
                    sequence: request.sequence.0,
                    received: Observed::at(now),
                    draining: request.draining,
                    sample,
                    facts,
                },
            );
        }
        let status = match request.draining {
            true => NodeStatus::Draining,
            false => NodeStatus::Online,
        };
        let notice = (self.notice.as_ref()).filter(|n| {
            member.role == Role::Worker && request.notice.is_some_and(|held| n.revision.0 > held.0)
        });
        // (one long text goes with an answer)
        let orders = match &request.orders {
            Some(asks) if member.role == Role::Worker => {
                self.orders
                    .answer(member.node, asks, notice.is_none(), now)?
            }
            _ => None,
        };
        Ok(HeartbeatReply {
            reconciled,
            sample_sequence_floor,
            notice: notice.cloned(),
            orders,
            ..HeartbeatReply::new(request, self.epoch, status)
        })
    }
    /// The one way to give `node` something that ends with the epoch, and to go on with it: all of
    /// it counts for whether a machine that starts again may come into the same epoch. A later kind
    /// of grant is a line of `Given`; `online` and `eligible` are for this module alone.
    pub(crate) fn gives(&self, given: Given, node: NodeId, now: Instant) -> bool {
        let gives = match given {
            Given::Lease(epoch) => self.eligible(node, epoch, now),
            Given::Control(epoch) | Given::Measurement(epoch) => self.online(node, epoch, now),
        };
        if gives {
            self.given.set(true);
        }
        gives
    }
    /// Whether a report of `node` from `epoch` still stands. Nothing is given by it.
    pub(crate) fn stands(&self, node: NodeId, epoch: AuthorityEpoch) -> bool {
        self.online(node, epoch, Instant::now())
    }
    /// Whether the program that `node` ran before this one may still count itself as online.
    fn outlived(&self, node: NodeId, now: Instant) -> bool {
        self.former.get(&node).is_some_and(|until| now < *until)
    }
    fn online(&self, node: NodeId, epoch: AuthorityEpoch, now: Instant) -> bool {
        epoch == self.epoch
            && !self.outlived(node, now)
            && self
                .nodes
                .get(&node)
                .is_some_and(|o| o.epoch == epoch && !o.draining && fresh(now, o.received, 0))
    }
    fn eligible(&self, node: NodeId, epoch: Decimal, now: Instant) -> bool {
        epoch == self.epoch.number
            && self.places(now)
            && !self.outlived(node, now)
            && self.nodes.get(&node).is_some_and(|o| {
                o.epoch == self.epoch
                    && o.sample_enabled
                    && !o.draining
                    && fresh(now, o.received, 0)
                    && o.sample.as_ref().is_some_and(|(s, received)| {
                        s.capabilities.state == NodeCapabilitiesState::Ready
                            && !s.capabilities.backends.is_empty()
                            && fresh(now, *received, s.capabilities.sample_age_ms.get())
                    })
            })
    }
    /// `eligible`, and the node's current sample names every one of `profiles` among its
    /// backends' execution profiles (#1297: a pipeline stage's word of the plan it serves). The
    /// sample is the node's own word over its authenticated heartbeat, nothing more.
    pub fn eligible_saying(
        &self,
        node: NodeId,
        epoch: Decimal,
        now: Instant,
        profiles: &[String],
    ) -> bool {
        self.eligible(node, epoch, now)
            && self
                .nodes
                .get(&node)
                .and_then(|o| o.sample.as_ref())
                .is_some_and(|(s, _)| {
                    profiles.iter().all(|p| {
                        s.capabilities
                            .backends
                            .iter()
                            .any(|b| b.execution_profiles.contains(p))
                    })
                })
    }
}
fn fresh(now: Instant, received: Observed, age_ms: u32) -> bool {
    received
        .elapsed(now)
        .and_then(|d| d.checked_add(Duration::from_millis(u64::from(age_ms))))
        .is_some_and(|age| age < REGISTRY_TTL)
}
fn validate_sample(sample: &ResourceSample, member: &Member) -> Result<()> {
    if member.role != Role::Worker
        || sample.sequence.0 == 0
        || sample.capabilities.node_id != member.node
        || sample.capabilities.cluster_id != member.cluster
        || sample.links.len() > 64
    {
        return Err(Error::Invalid);
    }
    starlings_protocol::encode(&sample.capabilities, FixtureMode::Reject)?;
    let mut peers = std::collections::BTreeSet::new();
    for link in &sample.links {
        if link.peer == member.node
            || link.age_ms > 60000
            || link.rtt_us == 0
            || link.rtt_us > 60_000_000
            || link.bytes_per_second.0 == 0
            || !peers.insert(link.peer)
        {
            return Err(Error::Invalid);
        }
    }
    Ok(())
}
impl Authority {
    /// Hold the existing exclusive runtime lock, commit a new epoch, then bind listeners.
    /// Capabilities and link freshness are never restored from disk.
    pub fn start_registry(&self) -> Result<AuthorityEpoch> {
        let mut state = self.access.lock()?;
        if state.registry.is_some() {
            return Err(Error::Denied);
        }
        let key = crate::standby::key(&state.directory)?;
        let mut registry = Registry::start(&state.database, key)?;
        registry.notice = Notice::load(&state.directory)?;
        let epoch = registry.epoch;
        state.registry = Some(registry);
        state.count_machines()?;
        state.reconcile()?;
        Ok(epoch)
    }
    /// How long this coordinator waits for a machine that is not heard, from now on.
    pub fn be_patient(&self, patience: crate::Patience) -> Result<()> {
        let mut state = self.access.lock()?;
        let registry = state.registry.as_mut().ok_or(Error::Denied)?;
        registry.presences = Presences::new(patience);
        Ok(())
    }
    /// From now on this coordinator, or standby, whose program is of `release`, takes nothing from
    /// a worker of another: what they say to each other differs from one release to the next.
    pub fn runs(&self, release: &str) -> Result<()> {
        let mut state = self.access.lock()?;
        state.registry.as_mut().ok_or(Error::Denied)?.release = Some(release.to_owned());
        Ok(())
    }
    /// Gives every worker that asks `notice` with its next heartbeat's answer, from now on and
    /// after a restart of this coordinator. An earlier revision than the one given, or other words
    /// at the same one, is refused.
    pub fn publish_notice(&self, notice: Notice) -> Result<()> {
        notice.validate()?;
        let mut state = self.access.lock()?;
        let held = &state.registry.as_ref().ok_or(Error::Denied)?.notice;
        if held.as_ref().is_some_and(|h| {
            h.revision.0 > notice.revision.0 || (h.revision == notice.revision && *h != notice)
        }) {
            return Err(Error::Replay);
        }
        notice.save(&state.directory)?;
        state.registry.as_mut().ok_or(Error::Denied)?.notice = Some(notice);
        Ok(())
    }
    /// What each worker runs from now on beside the cluster's plan, each whole list with its next
    /// heartbeats' answers. A coordinator that has not been told says nothing of it, and every
    /// worker goes on with what it has.
    pub fn give_orders(&self, orders: BTreeMap<NodeId, Vec<String>>) -> Result<()> {
        let mut state = self.access.lock()?;
        let registry = state.registry.as_mut().ok_or(Error::Denied)?;
        registry.orders.set(orders)
    }
    /// What the workers said of themselves in their latest heartbeats; none from longer ago than a
    /// machine's silence may last.
    pub fn workers_said(&self) -> Result<Vec<Said>> {
        let mut state = self.access.lock()?;
        let registry = state.registry.as_mut().ok_or(Error::Denied)?;
        let now = Instant::now();
        registry.orders.forget(now, crate::Patience::default().busy);
        Ok(registry.orders.said(now))
    }
    pub fn registry_epoch(&self) -> Result<AuthorityEpoch> {
        Ok(self.registry_status()?.0)
    }
    /// Current epoch and policy admission withdrawal; neither attests native cleanup.
    pub fn registry_status(&self) -> Result<(AuthorityEpoch, bool)> {
        let state = self.access.lock()?;
        Ok((
            state.registry.as_ref().ok_or(Error::Denied)?.epoch,
            state.draining,
        ))
    }
    pub fn registry_nodes(&self) -> Result<Vec<NodeSummary>> {
        let mut state = self.access.lock()?;
        let now = Instant::now();
        state.pass(now)?;
        let registry = state.registry.as_ref().ok_or(Error::Denied)?;
        let here = crate::standby::here(&state.database)?;
        let mut query = state.database.prepare("SELECT record,EXISTS(SELECT 1 FROM revoked WHERE revoked.node=members.node) FROM members ORDER BY node")?;
        let mut nodes = Vec::new();
        for row in query.query_map([], |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, bool>(1)?)))? {
            let (record, revoked) = row?;
            let member: Member = decode(&record)?;
            if member.role == Role::Coordinator {
                continue;
            }
            if nodes.len() >= 64 {
                return Err(Error::Capacity);
            }
            let observed = registry
                .nodes
                .get(&member.node)
                .filter(|o| o.epoch == registry.epoch);
            let status = if revoked {
                NodeStatus::Revoked
            } else if state.credential(&member).is_err()
                || observed.is_none_or(|o| !fresh(now, o.received, 0))
            {
                NodeStatus::Offline
            } else if state.draining || observed.is_some_and(|o| o.draining) {
                NodeStatus::Draining
            } else {
                NodeStatus::Online
            };
            nodes.push(NodeSummary {
                node: member.node,
                role: member.role,
                status,
                schedulable: status == NodeStatus::Online
                    && registry.eligible(member.node, registry.epoch.number, now),
                fresh_links: if status == NodeStatus::Online {
                    observed
                        .filter(|o| o.sample_enabled)
                        .and_then(|o| o.sample.as_ref())
                        .map_or(0, |(s, received)| {
                            s.links
                                .iter()
                                .filter(|l| {
                                    fresh(now, *received, l.age_ms) && state.member(l.peer).is_ok()
                                })
                                .count()
                        })
                } else {
                    0
                },
                duty: (registry.shared() && registry.holders.contains(&member.node)).then(|| {
                    match Some(member.node) == here {
                        true => crate::standby::Duty::Coordinator,
                        false => crate::standby::Duty::Standby,
                    }
                }),
                presence: registry.presences.of(member.node).filter(|_| !revoked),
                at: registry
                    .places
                    .get(&member.node)
                    .copied()
                    .filter(|_| !revoked),
            });
        }
        Ok(nodes)
    }
    /// Local admin diagnostics. No stale, revoked, draining or previous-epoch capacity is exposed.
    pub fn registry_resources(&self, node: NodeId) -> Result<Option<ResourceView>> {
        let state = self.access.lock()?;
        let member = state.member(node)?;
        state.credential(&member)?;
        if state.draining || member.role != Role::Worker {
            return Ok(None);
        }
        let registry = state.registry.as_ref().ok_or(Error::Denied)?;
        let Some(observed) = registry.nodes.get(&node) else {
            return Ok(None);
        };
        let now = Instant::now();
        if observed.epoch != registry.epoch
            || observed.draining
            || !observed.sample_enabled
            || !fresh(now, observed.received, 0)
        {
            return Ok(None);
        }
        let Some((sample, received)) = &observed.sample else {
            return Ok(None);
        };
        let age = received.elapsed(now).and_then(|elapsed| {
            elapsed.checked_add(Duration::from_millis(u64::from(
                sample.capabilities.sample_age_ms.get(),
            )))
        });
        let Some(age) = age.filter(|age| *age < Duration::from_secs(5)) else {
            return Ok(None);
        };
        Ok(Some(ResourceView {
            sample: sample.clone(),
            age_ms: age.as_millis().try_into().map_err(|_| Error::Capacity)?,
        }))
    }
    /// What `node` last said of itself, and how long ago: kept after it falls silent, so that a
    /// machine that went away still has its name. For people to read; nothing decides on it.
    pub fn registry_facts(&self, node: NodeId) -> Result<Option<(MachineFacts, Duration)>> {
        let state = self.access.lock()?;
        state.member(node)?;
        let registry = state.registry.as_ref().ok_or(Error::Denied)?;
        Ok(registry
            .nodes
            .get(&node)
            .and_then(|o| o.facts.as_ref())
            .and_then(|(facts, at)| Some((facts.clone(), at.elapsed(Instant::now())?))))
    }
}

pub enum RegistryRequest {
    Enrollment(Box<PendingEnrollment>),
    Heartbeat(Box<PendingHeartbeat>),
}
pub struct PendingHeartbeat {
    pub(crate) permit: Option<crate::listener::Permit>,
    stream: transport::Wire,
    access: crate::authorization::Access,
    member: Member,
    request: Heartbeat,
    received: Instant,
    certificate: Option<Member>,
    /// This connection among all of this process, and how it ended if it ends now.
    connection: u64,
    end: End,
    /// Why this heartbeat is refused, for the machine to be told.
    refused: Option<Refused>,
}
static CONNECTIONS: AtomicU64 = AtomicU64::new(1);
/// The system asks a machine that says nothing whether it is still there, and gives the connection
/// up after 17 s without an answer; on Linux as well where an answer of ours is on its way to it.
fn asked_by_the_system(socket: &TcpStream) -> Result<()> {
    let (first, then, times) = (Duration::from_secs(5), Duration::from_secs(3), 4);
    let socket = socket2::SockRef::from(socket);
    socket.set_tcp_keepalive(
        &socket2::TcpKeepalive::new()
            .with_time(first)
            .with_interval(then)
            .with_retries(times),
    )?;
    #[cfg(target_os = "linux")]
    socket.set_tcp_user_timeout(Some(first + then * times))?;
    Ok(())
}
impl Drop for PendingHeartbeat {
    /// The connection ends with this: how is kept for the machine it is of (`presence`), before
    /// its place at the listener is free.
    fn drop(&mut self) {
        if let Ok(mut state) = self.access.lock()
            && let Some(registry) = &mut state.registry
        {
            registry
                .presences
                .ended(self.member.node, self.connection, self.end);
        }
    }
}
impl EnrollmentReader {
    pub(crate) fn registry(self, socket: TcpStream, deadline: Instant) -> Result<RegistryRequest> {
        let (socket, node) = crate::reconnect::server(socket, &self.access, &self.identity)
            .inspect_err(|e| crate::registry_failure("server_proof", e))?;
        self.registry_admitted(socket, deadline, node)
    }
    pub(crate) fn registry_admitted(
        self,
        socket: TcpStream,
        deadline: Instant,
        node: Option<NodeId>,
    ) -> Result<RegistryRequest> {
        // (a connection that proved no enrolled key is an enrolment: its handshake and its request have ENROLMENT_TIME in all, so one
        // that stalls or goes silent frees its place soon)
        let deadline = match node {
            Some(_) => deadline,
            None => deadline.min(Instant::now() + crate::listener::ENROLMENT_TIME),
        };
        let handshake_by = deadline;
        let mut stream =
            transport::registry_server(socket, &self.identity, &self.ca, handshake_by, deadline)
                .inspect_err(|e| crate::registry_failure("server_tls", e))?;
        if stream.protocol() == Some(transport::BOOTSTRAP) {
            if node.is_some() {
                return Err(Error::Denied);
            }
            return self
                .receive_stream(stream)
                .map(|p| RegistryRequest::Enrollment(Box::new(p)));
        }
        let certificate = transport::peer_certificate(&stream)?;
        let member = {
            let state = self.access.lock()?;
            let mut query = state.database.prepare("SELECT record FROM members UNION ALL SELECT record FROM previous WHERE expires > unixepoch()")?;
            let mut found = None;
            for row in query.query_map([], |r| r.get::<_, Vec<u8>>(0))? {
                let member: Member = decode(&row?)?;
                if member.cluster == self.identity.cluster()
                    && member.certificate == certificate
                    && matches!(member.role, Role::Worker | Role::Controller)
                {
                    found = Some(member);
                    break;
                }
            }
            found.ok_or(Error::Denied)?
        };
        if node != Some(member.node) {
            return Err(Error::Denied);
        }
        // A revoked current certificate may receive only its own revocation tombstone.
        let request = heard_of(&self.access, member.node, &mut stream)
            .inspect_err(|e| crate::registry_failure("server_frame", e))?;
        asked_by_the_system(&stream.socket()?)?;
        Ok(RegistryRequest::Heartbeat(Box::new(PendingHeartbeat {
            permit: None,
            stream,
            access: self.access,
            member,
            request,
            received: Instant::now(),
            certificate: None,
            connection: CONNECTIONS.fetch_add(1, Ordering::Relaxed),
            end: End::Closed,
            refused: None,
        })))
    }
}
type ReplyTrace = Option<Vec<(&'static str, Duration, Option<Error>)>>;

fn reply_step<T>(
    trace: &mut ReplyTrace,
    phase: &'static str,
    action: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let began = trace.as_ref().map(|_| Instant::now());
    let result = action();
    if let (Some(trace), Some(began)) = (trace, began) {
        trace.push((phase, began.elapsed(), result.as_ref().err().copied()));
    }
    result
}
#[cfg(any(debug_assertions, test))]
fn write_reply_trace(trace: &ReplyTrace, failed: bool, mut output: impl std::io::Write) {
    if let Some(trace) = trace
        && (failed
            || trace
                .iter()
                .any(|(_, elapsed, _)| *elapsed >= EXCHANGE_TIME / 3))
    {
        for (phase, elapsed, error) in trace {
            let _ = writeln!(
                output,
                "REGISTRY_REPLY phase={phase} elapsed_ms={} error={error:?}",
                elapsed.as_millis()
            );
        }
    }
}

impl PendingHeartbeat {
    pub(crate) fn node(&self) -> NodeId {
        self.member.node
    }
    /// One connection owns at most one authenticated registry slot. Waiting for the next
    /// complete frame is bounded independently from the completed exchange.
    ///
    /// A machine whose connection stays open is there, however long it says nothing (its disk or
    /// its load holds it up): it is waited for, and the system asks it meanwhile. A client is not.
    pub fn respond_next(mut self) -> Result<Option<Self>> {
        // (a standby keeps none: the machine asks the next address)
        if self.reply()? || !self.request.keep_alive {
            return Ok(None);
        }
        let began = Instant::now();
        let most = match self.member.role {
            Role::Worker => crate::Patience::default().busy,
            _ => REGISTRY_TTL,
        };
        loop {
            match self.stream.turn(Duration::from_secs(1)) {
                Turn::Taken => break,
                Turn::Over(end) => {
                    self.end = end;
                    return Ok(None);
                }
                Turn::Waits if began.elapsed() < REGISTRY_TTL => (),
                Turn::Waits if began.elapsed() >= most || self.access.lock()?.draining => {
                    self.end = End::Lost;
                    return Ok(None);
                }
                Turn::Waits => (),
            }
        }
        self.stream.set_deadline(Instant::now() + EXCHANGE_TIME);
        self.request = heard_of(&self.access, self.member.node, &mut self.stream)?;
        self.received = Instant::now();
        Ok(Some(self))
    }
    pub fn refresh(mut self, authority: &Authority) -> Result<Self> {
        if !self.access.same(&authority.access) {
            return Err(Error::Denied);
        }
        // (#582: a standby renews nothing: the coordinator does)
        if authority.standing()?.0 != crate::Standing::Acting {
            return Ok(self);
        }
        if let Ok(member) = authority.refresh_member(&self.member, false)
            && member.certificate != self.member.certificate
        {
            self.certificate = Some(member);
        }
        Ok(self)
    }
    pub fn respond(mut self) -> Result<()> {
        self.reply().map(drop)
    }
    /// Whether it was answered as a standby answers.
    fn reply(&mut self) -> Result<bool> {
        let mut trace = None;
        #[cfg(debug_assertions)]
        if std::env::var_os("STARLINGS_TEST_REGISTRY_TRACE").is_some() {
            let mut phases = Vec::with_capacity(8);
            phases.push(("dispatch_wait", self.received.elapsed(), None));
            trace = Some(phases);
        }
        let result = self.reply_measured(&mut trace);
        // (one of another release gets no answer: it could not read this one either)
        if let Some(refused) = self.refused.take() {
            let reply = HeartbeatReply {
                refused: Some(refused),
                ..HeartbeatReply::new(&self.request, self.request.epoch, NodeStatus::Offline)
            };
            let _ = send(&mut self.stream, &reply);
        }
        #[cfg(debug_assertions)]
        if let Some(trace) = &mut trace {
            trace.push((
                "receipt_to_reply_total",
                self.received.elapsed(),
                result.as_ref().err().copied(),
            ));
        }
        // The policy guard is gone before diagnostic output can block.
        #[cfg(debug_assertions)]
        write_reply_trace(&trace, result.is_err(), std::io::stderr());
        result
    }
    fn reply_measured(&mut self, trace: &mut ReplyTrace) -> Result<bool> {
        let mut copy = None;
        let reply = {
            let mut state = reply_step(trace, "policy_lock", || self.access.lock())?;
            let (revoked, epoch) = reply_step(trace, "policy_read", || {
                let revoked = removed(&state.database, self.member.node)?;
                let epoch = state.registry.as_ref().ok_or(Error::Denied)?.epoch;
                Ok((revoked, epoch))
            })?;
            if revoked || state.draining {
                let status = match revoked {
                    true => NodeStatus::Revoked,
                    false => NodeStatus::Draining,
                };
                HeartbeatReply::new(&self.request, epoch, status)
            } else {
                reply_step(trace, "credential_check", || state.credential(&self.member))?;
                let crate::authorization::State {
                    database, registry, ..
                } = &mut *state;
                let mut reply = reply_step(trace, "registry_update", || {
                    let registry = registry.as_mut().ok_or(Error::Denied)?;
                    if self.member.role == Role::Worker
                        && registry.release.is_some()
                        && self.request.release != registry.release
                    {
                        let node = self.member.node;
                        registry.presences.heard(node, self.connection, Word::Other);
                        return Err(Error::Denied);
                    }
                    let reply =
                        registry.heartbeat(database, &self.member, &self.request, self.received);
                    if reply.is_err() && self.member.role == Role::Worker {
                        self.refused = Some(registry.refuses);
                    }
                    let reply = reply?;
                    if reply.offer.is_some() {
                        return Ok(reply);
                    }
                    let word = match &self.request {
                        said if !said.draining => Word::Stays,
                        said if said.leaves => Word::Leaves,
                        said if said.again => Word::Restarts,
                        _ => Word::Stops,
                    };
                    let node = self.member.node;
                    registry.presences.heard(node, self.connection, word);
                    // (a worker's own word: `up` plans with it, and what connects there holds
                    // the other end to this machine's key. One no cluster can be at is passed over)
                    let at = self.request.at.filter(|ip| {
                        self.member.role == Role::Worker
                            && crate::network::local_address((*ip, 1).into(), false)
                    });
                    match at {
                        Some(at) => registry.places.insert(node, at),
                        None => registry.places.remove(&node),
                    };
                    Ok(reply)
                })?;
                reply_step(trace, "policy_reconcile", || state.reconcile())?;
                state.count_machines()?;
                // (#582: its standbys alone are given what this coordinator is; what one of them
                // says it holds, it has on its disk)
                if let Some(held) = &self.request.copy
                    && state.gives(self.member.node)?
                {
                    let bytes = state.copy(self.member.node)?;
                    let sha256 = crate::hash(&bytes);
                    let registry = state.registry.as_mut().ok_or(Error::Denied)?;
                    if sha256 == *held {
                        registry.confirmed = registry.confirmed.max(registry.edition);
                    } else {
                        copy = Some((sha256, bytes));
                    }
                }
                let acting = state.registry.as_ref();
                if let Some(r) = acting.filter(|r| r.shared() && r.waiting.is_none()) {
                    reply.newest = Some(r.confirmed);
                    reply.proof = Some(r.key.proof(As::Epoch, r.epoch.number.0));
                }
                reply
            }
        };
        let mut reply = reply;
        let offered = reply.offer.is_some();
        reply.copy = copy.as_ref().map(|(sha256, bytes)| CopyHead {
            sha256: sha256.clone(),
            bytes: bytes.len() as u32,
        });
        if reply.status != NodeStatus::Revoked && !offered {
            reply.certificate = self.certificate.take();
        }
        reply_step(trace, "frame_send", || send(&mut self.stream, &reply))?;
        if let Some((_, bytes)) = &copy {
            reply_step(trace, "copy_send", || {
                use std::io::Write;
                self.stream.write_all(bytes)?;
                Ok(self.stream.flush()?)
            })?;
        }
        if let Some(member) = reply.certificate {
            self.member = member;
        }
        Ok(offered)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedFence {
    version: Version,
    node: NodeId,
    cluster: ClusterId,
    coordinator: NodeId,
    boot: Decimal,
    epoch: AuthorityEpoch,
    /// Where several can coordinate: the highest number this machine gave its word to, and the
    /// newest edition of the coordinator that a standby is known to hold (`votes`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    promised: Option<Offered>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    newest: Option<Edition>,
    /// The proof of `epoch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    proof: Option<Proof>,
}
impl SavedFence {
    fn save(&self, directory: &PrivateDir) -> Result<()> {
        Ok(directory.write_atomic_durable("registry-fence.json", &serde_json::to_vec(self)?)?)
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct RouteSummary {
    pub destination: SocketAddr,
    pub local_address: Option<SocketAddr>,
    pub selected_interface: Option<crate::network::Interface>,
    pub authenticated: bool,
    pub age_ms: Option<u64>,
    pub outcome: String,
}
#[derive(Clone)]
pub struct RegistryFence(Arc<Mutex<FenceState>>);
pub(crate) struct FenceState {
    node: NodeId,
    cluster: ClusterId,
    /// The runtimes of this machine's work, by what each serves (`StageRuntime::of`).
    workers: BTreeMap<String, std::sync::Weak<Mutex<crate::authorization::RuntimeWorker>>>,
    epoch: AuthorityEpoch,
    observed: Option<Observed>,
    status: NodeStatus,
    draining: bool,
    again: bool,
    leaves: bool,
    routes: Vec<(RouteSummary, Option<Observed>)>,
    /// So many heartbeats in a row a coordinator that proved its key closed the connection on
    /// without an answer.
    unanswered: u32,
}
/// So many are no accident (a coordinator that starts again ends one).
const TURNED_AWAY: u32 = 3;
impl FenceState {
    pub(crate) fn status(&self) -> (AuthorityEpoch, NodeStatus) {
        (
            self.epoch,
            if self.status == NodeStatus::Revoked {
                NodeStatus::Revoked
            } else if self.draining {
                NodeStatus::Draining
            } else if self.observed.is_none_or(|at| !fresh(Instant::now(), at, 0)) {
                NodeStatus::Offline
            } else {
                self.status
            },
        )
    }
}
impl RegistryFence {
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub(crate) fn check_identity(&self, node: NodeId, cluster: ClusterId) -> Result<()> {
        let state = self.lock()?;
        if state.node != node || state.cluster != cluster {
            return Err(Error::Denied);
        }
        Ok(())
    }
    /// One runtime at a time for each thing served, `MOST_STAGES` in all.
    pub(crate) fn register(
        &self,
        of: &str,
        worker: &Arc<Mutex<crate::authorization::RuntimeWorker>>,
        node: NodeId,
        cluster: ClusterId,
    ) -> Result<()> {
        let mut state = self.0.lock().map_err(|_| Error::Denied)?;
        if state.node != node || state.cluster != cluster {
            return Err(Error::Denied);
        }
        state.workers.retain(|_, w| w.strong_count() > 0);
        if state.workers.contains_key(of) {
            return Err(Error::Denied);
        }
        if state.workers.len() >= crate::MOST_STAGES {
            return Err(Error::Capacity);
        }
        state.workers.insert(of.to_owned(), Arc::downgrade(worker));
        Ok(())
    }
    /// Drive even during a blocked/disconnected heartbeat; in-flight memory remains owned
    /// until the existing trusted local completion path reports it drained.
    /// EnrolledWorker samples its own clock after acquiring the runtime lock; this
    /// injected timestamp remains for the existing coordinator-local worker interface.
    pub fn maintain(&self, monotonic_ms: u64) -> Result<u64> {
        // (the fence's lock is not held while a runtime's is taken)
        let workers: Vec<_> = {
            let state = self.lock()?;
            (state.workers.values())
                .filter_map(std::sync::Weak::upgrade)
                .collect()
        };
        workers.iter().try_fold(0u64, |held, worker| {
            let mut runtime = worker.lock().map_err(|_| Error::Denied)?;
            runtime.reconcile_registry(monotonic_ms)?;
            Ok(held.saturating_add(runtime.reserved_bytes()))
        })
    }
    pub(crate) fn lock(&self) -> Result<std::sync::MutexGuard<'_, FenceState>> {
        self.0.lock().map_err(|_| Error::Denied)
    }
    pub fn status(&self) -> Result<(AuthorityEpoch, NodeStatus)> {
        Ok(self.lock()?.status())
    }
    /// The addresses this machine asks its coordinator at: from its own configuration, never an
    /// advertisement (`RegistryClient::configure_routes`).
    pub fn coordinators(&self) -> Result<Vec<std::net::IpAddr>> {
        let state = self.lock()?;
        Ok(state.routes.iter().map(|r| r.0.destination.ip()).collect())
    }
    /// Whether the coordinator is there and gives this machine no answer, however often it is
    /// asked. One of another release does so: it cannot read what this one says. One of this
    /// release says so where it refuses a machine (`Refused`).
    pub fn turned_away(&self) -> Result<bool> {
        Ok(self.lock()?.unanswered >= TURNED_AWAY)
    }
    pub fn topology(&self) -> Result<Vec<RouteSummary>> {
        self.topology_using(crate::network::selected_interface)
    }
    fn topology_using(
        &self,
        mut lookup: impl FnMut(SocketAddr) -> Option<crate::network::Interface>,
    ) -> Result<Vec<RouteSummary>> {
        let mut routes = self.lock()?.routes.clone();
        // Interface labels are diagnostic only. No OS enumeration holds the live fence.
        for (route, _) in &mut routes {
            route.selected_interface = route.local_address.and_then(&mut lookup);
        }
        Ok(routes
            .into_iter()
            .map(|(mut route, observed)| {
                // Age after all lookups: a slow diagnostic cannot publish stale authentication.
                route.age_ms = observed
                    .and_then(|at| at.elapsed(Instant::now()))
                    .and_then(|age| age.as_millis().try_into().ok());
                route.authenticated &= observed.is_some_and(|at| fresh(Instant::now(), at, 0));
                if !route.authenticated && route.outcome == "authenticated" {
                    route.outcome = "expired".into();
                }
                route
            })
            .collect())
    }
    pub fn drain(&self) -> Result<()> {
        self.0.lock().map_err(|_| Error::Denied)?.draining = true;
        Ok(())
    }
    /// `drain`, for a daemon that is started again at once: its coordinator waits for it longer
    /// than for one that was stopped.
    pub fn restart(&self) -> Result<()> {
        let mut state = self.0.lock().map_err(|_| Error::Denied)?;
        (state.draining, state.again) = (true, true);
        Ok(())
    }
    /// `drain`, for a machine that leaves the cluster: its coordinator is told so.
    pub fn leave(&self) -> Result<()> {
        let mut state = self.0.lock().map_err(|_| Error::Denied)?;
        (state.draining, state.leaves) = (true, true);
        Ok(())
    }
}
/// Whether the coordinator that the machine of `state` enrolled with is at `address` now, where it
/// takes heartbeats: it proves its key there, before this machine shows its own. Nothing is asked.
pub fn coordinator_answers(state: &PrivateDir, address: SocketAddr) -> bool {
    crate::network::local_address(address, false)
        && crate::passed::coordinator(state, address, ALPN).is_ok()
}
/// One polling worker owns its protected fence file and independent process lock.
/// No credentials, invitation secrets or resource contents are included in status output.
pub struct RegistryClient {
    directory: PrivateDir,
    identity: Identity,
    invitation: Invitation,
    saved: SavedFence,
    boot_id: Uuid,
    sequence: u64,
    sent_sample: Option<(u64, SnapshotId)>,
    sampling_floor: Option<(u64, SnapshotId)>,
    fence: RegistryFence,
    routes: Vec<SocketAddr>,
    source: Option<SocketAddr>,
    next_route: usize,
    persistent: bool,
    /// The revision of the notice held (None: none is asked for), and one received since.
    held: Option<Decimal>,
    notice: Option<Notice>,
    /// #582: the digest of the coordinator's copy held here (None: none is asked for), one
    /// received since, and for how long the coordinator was asked in vain: a time in which this
    /// computer slept, or did not get to asking, is no silence of the coordinator's.
    holds: Option<String>,
    copy: Option<Vec<u8>>,
    at: Option<IpAddr>,
    release: Option<String>,
    /// None: this worker asks for no orders.
    orders: Option<Held>,
    /// What to say of this machine with the next heartbeat (`say`), whether the last ones that
    /// said it got no answer, and how often one that said nothing then got one.
    facts: Option<serde_json::Value>,
    unanswered: bool,
    facts_refused: u8,
    silence: Duration,
    asked: Instant,
    /// Which of those that can coordinate has this machine's word, where none does.
    choice: Choice,
    refused: Option<Refused>,
    stream: Option<transport::Wire>,
    _lock: crate::authorization::FileLock,
}
impl RegistryClient {
    pub fn open(path: &Path, identity: Identity, invitation: Invitation) -> Result<Self> {
        invitation.verify_identity(&identity)?;
        let directory = PrivateDir::open(path)?;
        let lock = match directory.open_file("registry.lock") {
            Ok(file) => file,
            Err(private_fs::Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                directory.create("registry.lock")?
            }
            Err(error) => return Err(error.into()),
        };
        let lock = crate::authorization::lock_file(&lock)?;
        lock.0.try_lock().map_err(|_| Error::Denied)?;
        let mut saved: SavedFence = match directory.open_file("registry-fence.json") {
            Ok(_) => read_record(&directory, "registry-fence.json")?,
            Err(private_fs::Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                SavedFence {
                    version: Version,
                    node: identity.node(),
                    cluster: identity.cluster(),
                    coordinator: invitation.coordinator.node,
                    boot: Decimal(0),
                    epoch: AuthorityEpoch::initial(),
                    promised: None,
                    newest: None,
                    proof: None,
                }
            }
            Err(error) => return Err(error.into()),
        };
        if saved.node != identity.node()
            || saved.cluster != identity.cluster()
            || saved.coordinator != invitation.coordinator.node
            || !saved.epoch.valid()
        {
            return Err(Error::Denied);
        }
        saved.boot.0 = saved.boot.0.checked_add(1).ok_or(Error::Capacity)?;
        saved.save(&directory)?;
        let fence = RegistryFence(Arc::new(Mutex::new(FenceState {
            node: identity.node(),
            cluster: identity.cluster(),
            workers: BTreeMap::new(),
            epoch: saved.epoch,
            observed: None,
            status: NodeStatus::Offline,
            draining: false,
            again: false,
            leaves: false,
            routes: Vec::new(),
            unanswered: 0,
        })));
        Ok(Self {
            directory,
            _lock: lock,
            identity,
            routes: vec![invitation.endpoint],
            source: None,
            next_route: 0,
            persistent: false,
            held: None,
            notice: None,
            holds: None,
            copy: None,
            at: None,
            release: None,
            orders: None,
            facts: None,
            unanswered: false,
            facts_refused: 0,
            silence: Duration::ZERO,
            asked: Instant::now(),
            choice: Choice::new(lot(), None),
            refused: None,
            stream: None,
            invitation,
            saved,
            boot_id: Uuid::new_v4(),
            sequence: 0,
            sent_sample: None,
            sampling_floor: None,
            fence,
        })
    }
    /// Says with each heartbeat that this program is of `release` (`Authority::runs`).
    pub fn runs(&mut self, release: &str) {
        self.release = Some(release.to_owned());
    }
    pub fn enable_persistent(&mut self) {
        self.persistent = true;
    }
    /// Why the coordinator that was asked last does not take this machine in, where it said so.
    pub fn refused(&self) -> Option<Refused> {
        self.refused
    }
    /// Says `facts` of this machine with the next heartbeat. A coordinator of a release that knows
    /// no such thing drops the whole heartbeat: after one that got no answer the next goes without
    /// facts, and once two such pairs were answered only without, none are said again.
    pub fn say(&mut self, facts: MachineFacts) {
        if self.facts_refused < 2 && !self.unanswered {
            self.facts = serde_json::to_value(facts.bounded()).ok();
        }
    }
    /// Asks for a notice later than revision `held` (0: none held) from the next heartbeat on.
    pub fn ask_notice(&mut self, held: u64) {
        self.held = Some(Decimal(held));
    }
    /// A later notice that came with a heartbeat's answer, once.
    pub fn take_notice(&mut self) -> Option<Notice> {
        self.notice.take()
    }
    /// Asks for a copy of the coordinator that is not the one of digest `held` (empty: none is
    /// held) from the next heartbeat on: this machine is its standby (#582).
    pub fn ask_copy(&mut self, held: String) {
        self.holds = Some(held);
    }
    /// A copy that came with a heartbeat's answer, once (`CoordinatorCopy::read`): the
    /// coordinator's keys are in it.
    pub fn take_copy(&mut self) -> Option<Vec<u8>> {
        self.copy.take()
    }
    /// Says `said` of this machine with each heartbeat from now on, and asks what it is to run
    /// beside the cluster's plan.
    pub fn ask_orders(&mut self, said: Option<String>) -> Result<()> {
        self.orders.get_or_insert_default().says(said)
    }
    /// All that this machine is to run, where that is another list than the one given out before.
    pub fn take_orders(&mut self) -> Option<Vec<String>> {
        self.orders.as_mut()?.news()
    }
    pub fn fence(&self) -> RegistryFence {
        self.fence.clone()
    }
    /// Use a new probe capture and a sequence at least this high after a coordinator restart.
    /// The rejected snapshot must not be relabelled as a fresh resource report.
    pub fn sampling_floor(&self) -> Option<(u64, SnapshotId)> {
        self.sampling_floor
    }
    /// Addresses come only from protected local configuration, never an advertisement.
    pub fn configure_routes(
        &mut self,
        routes: Vec<SocketAddr>,
        source: Option<SocketAddr>,
    ) -> Result<()> {
        crate::network::validate_routes(&routes, source)?;
        self.fence.lock()?.routes = routes
            .iter()
            .map(|a| {
                (
                    RouteSummary {
                        destination: *a,
                        local_address: None,
                        selected_interface: None,
                        authenticated: false,
                        age_ms: None,
                        outcome: "untried".into(),
                    },
                    None,
                )
            })
            .collect();
        self.stream = None;
        self.routes = routes;
        self.source = source;
        self.next_route = 0;
        let promised = self.saved.promised.map(|p| (p.number, Instant::now()));
        self.choice = Choice::new(lot(), promised);
        Ok(())
    }
    /// Tells the coordinator with each heartbeat where this machine is for the others.
    pub fn stands_at(&mut self, at: Option<IpAddr>) {
        self.at = at;
    }
    /// No sample means no schedulable inference capacity. Call at most once every two seconds.
    pub fn heartbeat(&mut self, sample: Option<ResourceSample>) -> Result<()> {
        if self.fence.lock()?.routes.is_empty() {
            self.configure_routes(self.routes.clone(), self.source)?;
        }
        let index = self.next_route;
        let address = self.routes[index];
        let started = Observed::at(Instant::now());
        let mut local = None;
        let result = self.exchange(sample, address, started, &mut local);
        let summary = RouteSummary {
            destination: address,
            local_address: local,
            selected_interface: None,
            authenticated: result.is_ok(),
            age_ms: Some(0),
            outcome: match result {
                Ok(()) => "authenticated".into(),
                Err(error) => format!("refused_{error:?}").to_lowercase(),
            },
        };
        self.fence.lock()?.routes[index] = (summary, Some(started));
        if result.is_err() {
            self.stream = None;
            self.next_route = (self.choice).next(index, self.routes.len(), Instant::now());
        }
        result
    }
    fn exchange(
        &mut self,
        sample: Option<ResourceSample>,
        address: SocketAddr,
        started: Observed,
        local: &mut Option<SocketAddr>,
    ) -> Result<()> {
        self.sequence = self.sequence.checked_add(1).ok_or(Error::Capacity)?;
        let deadline = started.monotonic + EXCHANGE_TIME;
        let since = std::mem::replace(&mut self.asked, started.monotonic);
        self.silence += started
            .monotonic
            .saturating_duration_since(since)
            .min(REGISTRY_TTL);
        let (draining, again, leaves) = {
            let fence = self.fence.0.lock().map_err(|_| Error::Denied)?;
            (fence.draining, fence.again, fence.leaves)
        };
        self.refused = None;
        let vote = self.vote(started.monotonic)?;
        let mut request = Heartbeat {
            version: Version,
            boot: self.saved.boot,
            boot_id: self.boot_id,
            sequence: Decimal(self.sequence),
            epoch: self.saved.epoch,
            proof: self.saved.proof,
            draining,
            again,
            leaves,
            sample,
            keep_alive: self.persistent,
            notice: self.held,
            silent_ms: Some(self.silence)
                .filter(|silent| *silent >= REGISTRY_TTL)
                .map(|silent| silent.as_millis().try_into().unwrap_or(u32::MAX)),
            copy: self.holds.clone(),
            vote,
            at: self.at,
            release: self.release.clone(),
            orders: self.orders.as_ref().map(Held::asks),
            facts: self.facts.take(),
        };
        // (a sample is worth more than facts: where a record cannot hold both, the facts wait)
        if request.facts.as_ref().is_some_and(|facts| {
            let bytes =
                |record: serde_json::Result<Vec<u8>>| record.map_or(usize::MAX, |r| r.len());
            bytes(serde_json::to_vec(facts)) > MachineFacts::MOST
                || bytes(serde_json::to_vec(&request)) > crate::MAX_RECORD
        }) {
            request.facts = None;
        }
        self.unanswered |= request.facts.is_some();
        let route = self.next_route;
        let given = vote.is_some_and(|v| v.given);
        self.choice.asks(route);
        self.sent_sample = request
            .sample
            .as_ref()
            .map(|s| (s.sequence.0, s.capabilities.snapshot_id));
        let trust = Trust {
            ca: self.invitation.ca.clone(),
            cluster: self.identity.cluster(),
            members: vec![self.invitation.coordinator.clone()],
            access: None,
        };
        let mut stream = if let Some(mut stream) = self.stream.take() {
            stream.set_deadline(deadline);
            stream
        } else {
            let socket = crate::network::connect(address, self.source, EXCHANGE_TIME)
                .inspect_err(|e| crate::registry_failure("client_connect", e))?;
            transport::client_until(
                socket,
                &trust,
                &self.invitation.coordinator,
                Some(&self.identity),
                ALPN,
                deadline,
            )
            .inspect_err(|e| crate::registry_failure("client_tls", e))?
        };
        *local = Some(stream.local_addr()?);
        send(&mut stream, &request)
            .inspect_err(|e| crate::registry_failure("client_frame_send", e))?;
        let reply: Option<HeartbeatReply> = crate::receive_any(&mut stream)
            .inspect_err(|e| crate::registry_failure("client_frame_receive", e))?;
        {
            let mut fence = self.fence.lock()?;
            fence.unanswered = match reply {
                Some(_) => 0,
                None => fence.unanswered.saturating_add(1),
            };
        }
        let reply = reply
            .ok_or(Error::Transport)
            .inspect_err(|e| crate::registry_failure("client_frame_receive", e))?;
        if let Some(offer) = reply.offer {
            if reply.boot_id != self.boot_id || reply.sequence.0 != self.sequence {
                return Err(Error::Replay);
            }
            // (one that answers so knows of facts)
            self.unanswered = false;
            self.choice.offered(route, offer, given);
            return Err(Error::Denied);
        }
        if let Some(refused) = reply.refused {
            if reply.boot_id != self.boot_id || reply.sequence.0 != self.sequence {
                return Err(Error::Replay);
            }
            self.unanswered = false;
            self.refused = Some(refused);
            return Err(Error::Denied);
        }
        let mut copy = None;
        if let Some(head) = &reply.copy {
            if self.holds.is_none() || head.bytes as usize > crate::standby::MOST {
                return Err(Error::Invalid);
            }
            let mut bytes = vec![0; head.bytes as usize];
            std::io::Read::read_exact(&mut stream, &mut bytes)?;
            if crate::hash(&bytes) != head.sha256 {
                return Err(Error::Invalid);
            }
            copy = Some((head.sha256.clone(), bytes));
        }
        if self.persistent && reply.status != NodeStatus::Revoked {
            self.stream = Some(stream);
        }
        self.accept(reply, started)?;
        self.silence = Duration::ZERO;
        self.choice.heard();
        if std::mem::take(&mut self.unanswered) {
            self.facts_refused = match request.facts {
                Some(_) => 0,
                None => self.facts_refused + 1,
            };
        }
        if let Some((sha256, bytes)) = copy {
            (self.holds, self.copy) = (Some(sha256), Some(bytes));
        }
        Ok(())
    }
    /// What this machine says beside its silence, where several can coordinate. A number it gives
    /// its word to is on its disk before it is said.
    fn vote(&mut self, now: Instant) -> Result<Option<Vote>> {
        if self.routes.len() < 2 || self.silence < REGISTRY_TTL {
            return Ok(None);
        }
        let promised = self.saved.promised.map(|p| p.number);
        let route = (self.next_route, self.routes.len());
        let given = self.choice.word(route, self.silence, promised, now);
        if given.is_some() && given != self.saved.promised {
            let mut saved = self.saved.clone();
            saved.promised = given;
            saved.save(&self.directory)?;
            self.saved = saved;
        }
        Ok(Some(Vote {
            promised: (self.saved.promised).filter(|_| self.choice.is_for(self.next_route)),
            given: given.is_some(),
            newest: self.saved.newest.unwrap_or_default(),
        }))
    }
    fn accept(&mut self, reply: HeartbeatReply, started: Observed) -> Result<()> {
        if reply.boot_id != self.boot_id
            || reply.sequence.0 != self.sequence
            || reply.epoch.number.0 == 0
            || reply.epoch.incarnation.is_nil()
            || reply.epoch.number.0 < self.saved.epoch.number.0
            || (reply.epoch.number == self.saved.epoch.number && reply.epoch != self.saved.epoch)
            || (reply.reconciled && reply.epoch != self.saved.epoch)
            || started
                .elapsed(Instant::now())
                .is_none_or(|d| d >= EXCHANGE_TIME)
        {
            return Err(Error::Replay);
        }
        if reply.reenrollment_required {
            return Err(Error::ReenrollmentRequired);
        }
        if let Some(notice) = &reply.notice {
            notice.validate()?;
            if self.held.is_none_or(|held| notice.revision.0 <= held.0) {
                return Err(Error::Replay);
            }
        }
        if let Some(told) = reply.orders {
            let held = self.orders.as_mut().ok_or(Error::Invalid)?;
            held.take(told)?;
        }
        let sampling_floor = sample_floor(
            reply.sample_sequence_floor,
            self.sent_sample,
            self.sampling_floor,
        )?;
        if let Some(member) = &reply.certificate {
            if member.node != self.identity.node()
                || member.cluster != self.identity.cluster()
                || member.role != self.identity.role()
            {
                return Err(Error::Denied);
            }
            transport::verify_issued(member, &self.invitation.ca, &self.identity.key)?;
            let old = self.identity.member.clone();
            self.identity.member = member.clone();
            if let Err(error) = self.identity.replace_saved(&self.directory) {
                self.identity.member = old;
                return Err(error);
            }
        }
        let mut fence = self.fence.0.lock().map_err(|_| Error::Denied)?;
        if fence.status == NodeStatus::Revoked {
            return Err(Error::Denied);
        }
        let newest = reply.newest.filter(|n| Some(*n) > self.saved.newest);
        let proof = match reply.epoch == self.saved.epoch {
            true => reply.proof.or(self.saved.proof),
            false => reply.proof,
        };
        if reply.epoch != self.saved.epoch || newest.is_some() || proof != self.saved.proof {
            if reply.epoch != self.saved.epoch {
                fence.observed = None;
            }
            drop(fence);
            let mut saved = self.saved.clone();
            (saved.epoch, saved.proof) = (reply.epoch, proof);
            saved.newest = newest.or(saved.newest);
            saved.save(&self.directory)?;
            self.saved = saved;
            fence = self.fence.lock()?;
        }
        fence.epoch = reply.epoch;
        fence.status = reply.status;
        // Require another round trip acknowledging the new epoch before admitting anything.
        fence.observed = if reply.reconciled || reply.status == NodeStatus::Draining {
            Some(started)
        } else {
            None
        };
        self.sampling_floor = sampling_floor;
        if let Some(notice) = reply.notice {
            self.held = Some(notice.revision);
            self.notice = Some(notice);
        }
        Ok(())
    }
}

fn sample_floor(
    offered: Option<Decimal>,
    sent: Option<(u64, SnapshotId)>,
    previous: Option<(u64, SnapshotId)>,
) -> Result<Option<(u64, SnapshotId)>> {
    let Some(floor) = offered else {
        return Ok(previous);
    };
    let (sequence, snapshot) = sent.ok_or(Error::Invalid)?;
    if sequence == 0 || floor.0 <= sequence {
        return Err(Error::Invalid);
    }
    Ok(Some((floor.0.max(previous.map_or(0, |p| p.0)), snapshot)))
}

#[cfg(test)]
impl RegistryClient {
    pub(crate) fn test_silent(&mut self, silent: Duration) {
        self.silence = silent;
    }
    /// The next heartbeat goes to the address at `route`.
    pub(crate) fn test_next(&mut self, route: usize) {
        self.next_route = route;
    }
    /// Its program ends and starts again: only what is on disk is left.
    pub(crate) fn test_again(self, path: &Path) -> Self {
        let Self {
            identity,
            invitation,
            _lock: lock,
            ..
        } = self;
        drop(lock);
        Self::open(path, identity, invitation).unwrap()
    }
    pub(crate) fn test_saved(&self) -> (Option<Decimal>, Option<Edition>) {
        (self.saved.promised.map(|p| p.number), self.saved.newest)
    }
}
#[cfg(test)]
impl RegistryFence {
    pub(crate) fn test_online(node: NodeId, cluster: ClusterId) -> Self {
        Self::test_online_epoch(
            node,
            cluster,
            AuthorityEpoch {
                number: Decimal(1),
                incarnation: Uuid::new_v4(),
            },
        )
    }
    pub(crate) fn test_online_epoch(
        node: NodeId,
        cluster: ClusterId,
        epoch: AuthorityEpoch,
    ) -> Self {
        Self(Arc::new(Mutex::new(FenceState {
            node,
            cluster,
            workers: BTreeMap::new(),
            epoch,
            observed: Some(Observed::at(Instant::now())),
            status: NodeStatus::Online,
            draining: false,
            again: false,
            leaves: false,
            routes: Vec::new(),
            unanswered: 0,
        })))
    }
    pub(crate) fn test_transition(&self, reason: &str) {
        let mut state = self.0.lock().unwrap();
        match reason {
            "registry-epoch" => {
                state.epoch.number = Decimal(2);
                state.epoch.incarnation = Uuid::new_v4();
            }
            "registry-revoked" => state.status = NodeStatus::Revoked,
            "registry-draining" => state.draining = true,
            _ => state.observed = None,
        }
    }
    pub(crate) fn test_heartbeat(&self) {
        self.0.lock().unwrap().observed = Some(Observed::at(Instant::now()));
    }
}

#[cfg(test)]
impl Authority {
    /// Whether something was given in this epoch.
    pub(crate) fn test_given(&self) -> bool {
        let state = self.access.lock().unwrap();
        state.registry.as_ref().unwrap().given.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ListenerBudget, PeerListener,
        enrollment::tests::{enrolled, setup},
    };
    use std::{net::TcpListener, thread};

    fn request(epoch: AuthorityEpoch) -> Heartbeat {
        Heartbeat {
            version: Version,
            boot: Decimal(1),
            boot_id: Uuid::new_v4(),
            sequence: Decimal(1),
            epoch,
            draining: false,
            again: false,
            leaves: false,
            sample: None,
            keep_alive: false,
            notice: None,
            silent_ms: None,
            copy: None,
            vote: None,
            proof: None,
            release: None,
            at: None,
            orders: None,
            facts: None,
        }
    }
    /// One heartbeat of `client`, answered by `authority`.
    fn exchange(authority: &Authority, listener: &PeerListener, client: &mut RegistryClient) {
        thread::scope(|s| {
            let reader = authority.enrollment_reader().unwrap();
            let server = s.spawn(
                || match listener.accept().unwrap().registry(reader).unwrap() {
                    RegistryRequest::Heartbeat(pending) => pending.respond().unwrap(),
                    _ => panic!("wrong ALPN"),
                },
            );
            client.heartbeat(None).unwrap();
            server.join().unwrap();
        });
    }
    /// #200: a worker says what it has and is told what to run, over its own connection; the orders
    /// of another are not in its answer, a later list takes the place of the one before, and a
    /// client is told nothing. The longest order waits for the answer after a notice's.
    #[test]
    fn a_workers_orders_and_what_it_says_go_with_its_heartbeats() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "orders-worker");
        let (node, other) = (
            worker.node(),
            enrolled(&mut authority, &files, Role::Worker, "orders-other").node(),
        );
        let listener =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        let address = listener.local_addr().unwrap();
        authority
            .invite(&files, "orders-pin", address, Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "orders-pin").unwrap();
        let mut client =
            RegistryClient::open(&path.parent().unwrap().join("device"), worker, invite).unwrap();
        authority.start_registry().unwrap();
        let long = "x".repeat(crate::MOST_ORDER);
        let give = |mine: &[&str]| {
            let mine: Vec<String> = mine.iter().map(|s| (*s).to_owned()).collect();
            authority
                .give_orders([(node, mine), (other, vec!["theirs".into()])].into())
                .unwrap();
        };
        // (one that does not ask is told nothing, and says nothing)
        give(&["one"]);
        exchange(&authority, &listener, &mut client);
        assert_eq!(client.take_orders(), None);
        assert!(authority.workers_said().unwrap().is_empty());
        client.ask_orders(Some("ready".into())).unwrap();
        exchange(&authority, &listener, &mut client);
        assert_eq!(client.take_orders(), Some(vec!["one".into()]));
        let said = authority.workers_said().unwrap();
        assert_eq!((said.len(), said[0].node), (1, node));
        assert_eq!(said[0].text, "ready");
        exchange(&authority, &listener, &mut client);
        assert_eq!(client.take_orders(), None, "the same list is no news");
        client.ask_notice(0);
        authority
            .publish_notice(Notice {
                revision: Decimal(1),
                text: long.clone(),
            })
            .unwrap();
        give(&["one", &long]);
        exchange(&authority, &listener, &mut client);
        assert!(client.take_notice().is_some());
        assert_eq!(client.take_orders(), None, "its text comes next");
        exchange(&authority, &listener, &mut client);
        assert_eq!(client.take_orders(), Some(vec!["one".into(), long]));
        give(&[]);
        exchange(&authority, &listener, &mut client);
        assert_eq!(client.take_orders(), Some(Vec::new()));
        // (a client's heartbeat)
        let mut as_client = client.identity.member.clone();
        as_client.role = Role::Controller;
        let mut asked = request(authority.registry_epoch().unwrap());
        (asked.boot, asked.orders) = (Decimal(9), Some(Asks::default()));
        let mut state = authority.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        let answered = registry
            .as_mut()
            .unwrap()
            .heartbeat(database, &as_client, &asked, Instant::now())
            .unwrap();
        assert!(answered.orders.is_none());
    }
    /// #582: a worker that asks gets the coordinator's notice once, a later one when there is one,
    /// and the same after the coordinator restarts; one that asks for none gets none; an earlier
    /// revision, other words at the same one and words past the limit are refused and change
    /// nothing.
    #[test]
    fn a_notice_reaches_each_worker_that_asks_once_and_outlives_the_coordinator() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "notice-worker");
        let budget = ListenerBudget::default();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let address = listener.local_addr().unwrap();
        authority
            .invite(&files, "notice-pin", address, Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "notice-pin").unwrap();
        let mut client =
            RegistryClient::open(&path.parent().unwrap().join("device"), worker, invite).unwrap();
        let exchange = |authority: &Authority, client: &mut RegistryClient| {
            exchange(authority, &listener, client);
            client.take_notice()
        };
        let notice = |revision, text: &str| Notice {
            revision: Decimal(revision),
            text: text.into(),
        };
        authority.start_registry().unwrap();
        authority.publish_notice(notice(3, "first")).unwrap();
        // (a heartbeat makes the machine's address known, at every port that knows what this one does)
        let elsewhere = ListenerBudget::default().knowing(&budget);
        assert!(!elsewhere.knows(address.ip()));
        assert_eq!(exchange(&authority, &mut client), None, "it asked for none");
        assert!(elsewhere.knows(address.ip()), "it is known");
        client.ask_notice(0);
        assert_eq!(exchange(&authority, &mut client), Some(notice(3, "first")));
        assert_eq!(exchange(&authority, &mut client), None, "given once");
        // (the same again is no change; an earlier one, other words or too many are refused)
        authority.publish_notice(notice(3, "first")).unwrap();
        for refused in [notice(2, "first"), notice(3, "other")] {
            assert_eq!(authority.publish_notice(refused), Err(Error::Replay));
        }
        for refused in [
            notice(0, "x"),
            notice(4, ""),
            notice(4, "two words"),
            notice(4, &"x".repeat(Notice::MAX_TEXT + 1)),
        ] {
            assert_eq!(authority.publish_notice(refused), Err(Error::Invalid));
        }
        assert_eq!(exchange(&authority, &mut client), None);
        let longest = "x".repeat(Notice::MAX_TEXT);
        authority.publish_notice(notice(4, &longest)).unwrap();
        drop(authority);
        let authority = Authority::open(&path).unwrap();
        authority.start_registry().unwrap();
        assert_eq!(
            exchange(&authority, &mut client),
            Some(notice(4, &longest)),
            "after the coordinator's restart"
        );
        assert_eq!(
            authority.publish_notice(notice(3, "first")),
            Err(Error::Replay)
        );
        // (a client is given none)
        let member = &client.identity.member;
        let mut as_client = member.clone();
        as_client.role = Role::Controller;
        let mut asked = request(authority.registry_epoch().unwrap());
        asked.notice = Some(Decimal(0));
        let mut state = authority.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        asked.boot = Decimal(9);
        let answered = registry
            .as_mut()
            .unwrap()
            .heartbeat(database, &as_client, &asked, Instant::now())
            .unwrap();
        assert!(answered.notice.is_none());
    }
    fn test_key() -> Key {
        Key::of(b"a test's").unwrap()
    }
    /// Only a machine that takes work is heard about another coordinator, and only of one that
    /// there can be: a client, or a number out of all reach, stops nobody.
    #[test]
    fn what_no_machine_can_have_heard_stops_no_coordinator() {
        let (_temp, _path, mut authority, files) = setup();
        let mut one = |role, name: &str| {
            let identity = enrolled(&mut authority, &files, role, name);
            identity.member.clone()
        };
        let here = one(Role::Worker, "here");
        let worker = one(Role::Worker, "worker");
        let client = one(Role::Controller, "client");
        authority.start_registry().unwrap();
        authority.name_standbys(here.node, &[worker.node]).unwrap();
        let own = authority.registry_epoch().unwrap();
        let key = crate::standby::key(&authority.directory).unwrap();
        let says = |member: &Member, number: u64, proof: Option<Proof>, vote: bool| {
            let mut state = authority.access.lock().unwrap();
            let crate::authorization::State {
                database, registry, ..
            } = &mut *state;
            let mut said = request(AuthorityEpoch {
                number: Decimal(number),
                incarnation: Uuid::new_v4(),
            });
            said.boot = Decimal(9);
            said.proof = proof;
            said.vote = vote.then(Default::default);
            let registry = registry.as_mut().unwrap();
            registry
                .heartbeat(database, member, &said, Instant::now())
                .map(drop)
        };
        let later = own.number.0 + (1 << 32);
        let ran = Some(key.proof(As::Epoch, later));
        let offered = Some(key.proof(As::Offer, later));
        for (member, number, proof, vote) in [
            (&client, later, ran, false),
            (&client, own.number.0, None, true),
            (&worker, later, None, false),
            (&worker, later, offered, false),
            (&worker, later + 1, ran, false),
        ] {
            let said = says(member, number, proof, vote);
            assert_eq!(said, Err(Error::Denied), "{number:x} {proof:?} {vote}");
            assert_eq!(authority.standing().unwrap().0, crate::Standing::Acting);
            assert_eq!(authority.registry_epoch().unwrap(), own);
        }
        assert_eq!(says(&worker, later, ran, false), Err(Error::Denied));
        assert_eq!(authority.standing().unwrap().0, crate::Standing::Superseded);
        let state = authority.access.lock().unwrap();
        let refuses = state.registry.as_ref().unwrap().refuses;
        assert_eq!(refuses, Refused::Unfollowed);
    }
    /// A machine that was taken out hears so at the coordinator and at a standby, the two that are
    /// told a number, and nothing that it says is looked at: no number, with its proof or not, nor
    /// whether it is one at all.
    #[test]
    fn nothing_that_a_removed_machine_says_is_read() {
        let (_temp, path, mut authority, files) = setup();
        let [here, second, gone, later] = ["here", "second", "gone", "later"]
            .map(|name| enrolled(&mut authority, &files, Role::Worker, name));
        authority.start_registry().unwrap();
        // (it was a standby: it holds a copy and the key in it)
        authority
            .name_standbys(here.node(), &[second.node(), gone.node()])
            .unwrap();
        let own = authority.registry_epoch().unwrap();
        let key = crate::standby::key(&authority.directory).unwrap();
        authority.revoke(gone.node()).unwrap();
        let copy = authority.access.lock().unwrap().copy(second.node());
        let copy = crate::standby::Copy::read(&copy.unwrap()).unwrap();
        let root = path.parent().unwrap().join("standby");
        let standby = Authority::create_from(&root, &copy).unwrap();
        standby.stand_by().unwrap();

        // (above what the standby offers by itself)
        let number = own.number.0 + (5 << 32);
        let proved = {
            let mut said = request(AuthorityEpoch {
                number: Decimal(number),
                incarnation: Uuid::new_v4(),
            });
            (said.boot, said.proof) = (Decimal(9), Some(key.proof(As::Epoch, number)));
            serde_json::to_value(said).unwrap()
        };
        let none = {
            let mut said = proved.clone();
            said["epoch"]["number"] = "no number".into();
            said
        };
        let mut plain = request(own);
        plain.boot = Decimal(9);
        let plain = serde_json::to_value(plain).unwrap();
        let connect = |to: &Authority, from: &Identity, listener: &PeerListener| {
            let socket = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let (trust, member) = (to.trust().unwrap(), &to.identity.member);
            transport::client(socket, &trust, member, Some(from), ALPN).unwrap()
        };
        let bind = || {
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap()
        };
        let heard = |listener: &PeerListener, reader| match asks_at(listener).registry(reader)? {
            RegistryRequest::Heartbeat(pending) => Ok(pending),
            _ => panic!("wrong ALPN"),
        };
        let says = |to: &Authority, from: &Identity, said: &serde_json::Value| {
            let (listener, reader) = (bind(), to.enrollment_reader().unwrap());
            thread::scope(|s| {
                let server = s.spawn(|| heard(&listener, reader).and_then(|p| p.respond()));
                let mut wire = connect(to, from, &listener);
                send(&mut wire, said).unwrap();
                let reply = receive::<HeartbeatReply>(&mut wire).ok();
                let taken = reply.as_ref().is_some_and(|r| r.refused.is_none());
                assert_eq!(server.join().unwrap().is_ok(), taken);
                reply
            })
        };
        let offered = |said| says(&standby, &here, said)?.offer.map(|o| o.next.number.0);
        let before = offered(&plain).unwrap();
        assert!(before < number);
        for to in [&authority, &standby] {
            for said in [&proved, &none] {
                let reply = says(to, &gone, said).expect("it is told");
                assert_eq!(reply.status, NodeStatus::Revoked, "{said}");
                assert!(reply.offer.is_none() && reply.proof.is_none(), "{said}");
            }
            assert!(says(to, &here, &none).is_none(), "a member's is read whole");
        }
        assert_eq!(offered(&plain), Some(before));
        assert_eq!(authority.registry_epoch().unwrap(), own);
        assert_eq!(authority.standing().unwrap().0, crate::Standing::Acting);

        // The same on a connection that was open when the machine was taken out.
        let (listener, reader) = (bind(), authority.enrollment_reader().unwrap());
        thread::scope(|s| {
            let server = s.spawn(|| {
                let next = heard(&listener, reader)?.respond_next()?;
                next.expect("it stays connected").respond_next()
            });
            let mut wire = connect(&authority, &later, &listener);
            let mut said = plain.clone();
            said["keep_alive"] = true.into();
            send(&mut wire, &said).unwrap();
            let reply: HeartbeatReply = receive(&mut wire).unwrap();
            assert_ne!(reply.status, NodeStatus::Revoked);
            authority.revoke(later.node()).unwrap();
            send(&mut wire, &none).unwrap();
            let reply: HeartbeatReply = receive(&mut wire).unwrap();
            assert_eq!(reply.status, NodeStatus::Revoked);
            assert!(server.join().unwrap().unwrap().is_none());
        });

        // (what the others say with the same words does count)
        assert!(offered(&proved).unwrap() > number);
        let reply = says(&authority, &here, &proved).expect("it is told");
        assert_eq!(reply.refused, Some(Refused::Unfollowed));
        assert!(reply.offer.is_none() && reply.proof.is_none());
        assert_eq!(authority.standing().unwrap().0, crate::Standing::Superseded);
    }
    /// A coordinator that is there and gives no answer is told from one that is not there; one
    /// answer is enough to forget it.
    #[test]
    fn a_coordinator_that_never_answers_is_known_to_be_there() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "member");
        let listener =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        let at = listener.local_addr().unwrap();
        authority
            .invite(&files, "pin.json", at, Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "pin.json").unwrap();
        let device = path.parent().unwrap().join("device");
        let mut client = RegistryClient::open(&device, worker, invite).unwrap();
        authority.start_registry().unwrap();
        authority.runs("0.44.0").unwrap();
        let asks = |client: &mut RegistryClient| {
            let reader = authority.enrollment_reader().unwrap();
            thread::scope(|s| {
                let server = s.spawn(|| match asks_at(&listener).registry(reader) {
                    Ok(RegistryRequest::Heartbeat(pending)) => pending.respond(),
                    _ => panic!("no heartbeat"),
                });
                let said = client.heartbeat(None);
                assert_eq!(server.join().unwrap().is_ok(), said.is_ok());
            });
            client.fence().turned_away().unwrap()
        };
        assert_eq!([(); 3].map(|()| asks(&mut client)), [false, false, true]);
        client.runs("0.44.0");
        assert!(!asks(&mut client), "one answer");
        client.runs("0.43.0");
        assert_eq!([(); 2].map(|()| asks(&mut client)), [false; 2]);
        // (nobody there says nothing of it, however often it is asked)
        let nobody = TcpListener::bind("127.0.0.1:0").unwrap();
        let nowhere = nobody.local_addr().unwrap();
        drop(nobody);
        client.configure_routes(vec![nowhere], None).unwrap();
        for _ in 0..4 {
            assert!(client.heartbeat(None).is_err());
            assert!(!client.fence().turned_away().unwrap());
        }
        client.configure_routes(vec![at], None).unwrap();
        assert!(asks(&mut client));
    }
    /// What `member` says next: as a program started for the `boot`th time.
    fn says(registry: &mut Registry, database: &Connection, member: &Member, said: &Heartbeat) {
        let reply = registry.heartbeat(database, member, said, Instant::now());
        let (boot, sequence) = (said.boot.0, said.sequence.0);
        assert!(reply.unwrap().reconciled, "start {boot}, word {sequence}");
    }
    fn started_again(said: &Heartbeat, epoch: AuthorityEpoch) -> Heartbeat {
        Heartbeat {
            boot: Decimal(said.boot.0 + 1),
            boot_id: Uuid::new_v4(),
            epoch,
            ..said.clone()
        }
    }
    /// All machines get a plan at one moment and start again with it: none waits for another, and
    /// no machine's standing is taken from it.
    #[test]
    fn machines_that_start_again_together_are_in_within_one_epoch() {
        let (_temp, _path, mut authority, files) = setup();
        let members: Vec<Member> = (0..5)
            .map(|k| {
                enrolled(&mut authority, &files, Role::Worker, &format!("m{k}"))
                    .member
                    .clone()
            })
            .collect();
        let epoch = authority.start_registry().unwrap();
        let mut state = authority.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        let registry = registry.as_mut().unwrap();
        let mut said: Vec<Heartbeat> = members.iter().map(|_| request(epoch)).collect();
        for again in 0..3 {
            for (member, said) in members.iter().zip(&said) {
                says(registry, database, member, said);
            }
            for member in &members {
                let there = registry.nodes[&member.node].epoch;
                assert_eq!((there, registry.epoch), (epoch, epoch), "{again}");
            }
            let former = std::mem::take(&mut said);
            said = former.iter().map(|s| started_again(s, epoch)).collect();
            if again > 0 {
                continue;
            }
            // (and what a former program says from then on counts for nothing)
            says(registry, database, &members[0], &said[0]);
            let mut late = former[0].clone();
            late.sequence.0 += 1;
            let reply = registry.heartbeat(database, &members[0], &late, Instant::now());
            assert!(reply.unwrap().reenrollment_required);
            assert_eq!(registry.nodes[&members[0].node].boot, 2);
            said[0].sequence.0 += 1;
        }
    }
    /// What was given in an epoch may be with a machine's former program: where it starts again,
    /// that epoch ends. What was refused, or only looked at, does not count.
    #[test]
    fn a_machine_that_starts_again_after_something_was_given_opens_a_new_epoch() {
        for kind in 0..3 {
            let (_temp, _path, mut authority, files) = setup();
            let worker = enrolled(&mut authority, &files, Role::Worker, "worker")
                .member
                .clone();
            let other = enrolled(&mut authority, &files, Role::Worker, "other")
                .member
                .clone();
            let first = authority.start_registry().unwrap();
            let coordinator = authority.identity.node();
            let mut state = authority.access.lock().unwrap();
            let crate::authorization::State {
                database, registry, ..
            } = &mut *state;
            let registry = registry.as_mut().unwrap();
            let given = |epoch: AuthorityEpoch| match kind {
                0 => Given::Lease(epoch.number),
                1 => Given::Control(epoch),
                _ => Given::Measurement(epoch),
            };
            let mut said = request(first);
            said.sample = Some(sample(&worker, coordinator));
            says(registry, database, &worker, &said);
            let mut others = request(first);
            says(registry, database, &other, &others);
            // (another epoch, a machine that is not there; and a look)
            let now = Instant::now();
            let later = AuthorityEpoch {
                number: Decimal(first.number.0 + 1),
                ..first
            };
            assert!(!registry.gives(given(later), worker.node, now));
            assert!(!registry.gives(given(first), coordinator, now));
            assert!(registry.stands(worker.node, first));
            assert!(registry.eligible_saying(worker.node, first.number, now, &[]));
            assert!(!registry.given.get(), "{kind}");

            assert!(registry.gives(given(first), worker.node, Instant::now()));
            said = started_again(&said, first);
            let reply = registry.heartbeat(database, &worker, &said, Instant::now());
            let reply = reply.unwrap();
            assert!(!reply.reconciled, "{kind}: it came into the epoch given in");
            assert_eq!(reply.epoch.number.0, first.number.0 + 1);
            for node in [worker.node, other.node] {
                assert!(
                    !registry.gives(given(first), node, Instant::now()),
                    "{kind}"
                );
                let next = given(reply.epoch);
                assert!(!registry.gives(next, node, Instant::now()), "{kind}");
            }
            // The next one has given nothing yet: the other machine comes into it without a wait.
            others = started_again(&others, reply.epoch);
            says(registry, database, &other, &others);
            assert_eq!(registry.epoch, reply.epoch);
            // It has now: a third start waits its turn.
            (said.epoch, said.sequence) = (reply.epoch, Decimal(said.sequence.0 + 1));
            says(registry, database, &worker, &said);
            assert!(registry.gives(given(reply.epoch), worker.node, Instant::now()));
            others = started_again(&others, reply.epoch);
            let waits = registry.heartbeat(database, &other, &others, Instant::now());
            assert!(matches!(waits, Err(Error::Capacity)), "{kind}");
            assert_eq!(registry.refuses, Refused::Turn);
        }
    }
    /// A program that was answered counts itself as online for `REGISTRY_TTL`, and may still be
    /// there when its machine starts another. Nothing is given to that machine before the first
    /// one is over: here the real client, and what each side makes of the time.
    #[test]
    fn a_former_program_is_over_before_its_machine_is_given_anything() {
        for drained in [false, true] {
            let (_temp, path, mut authority, files) = setup();
            let worker = enrolled(&mut authority, &files, Role::Worker, "member");
            worker.save(&files, "worker.json").unwrap();
            let listener =
                PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default())
                    .unwrap();
            let address = listener.local_addr().unwrap();
            authority
                .invite(&files, "pin.json", address, Role::Worker)
                .unwrap();
            let epoch = authority.start_registry().unwrap();
            let pin = || Invitation::load(&files, "pin.json").unwrap();
            let device = path.parent().unwrap().join("device");
            let identity = Identity::load(&files, "worker.json").unwrap();
            let mut former = RegistryClient::open(&device, identity, pin()).unwrap();
            let fence = former.fence();
            let asks = |former: &mut RegistryClient| {
                let reader = authority.enrollment_reader().unwrap();
                thread::scope(|s| {
                    s.spawn(|| match asks_at(&listener).registry(reader) {
                        Ok(RegistryRequest::Heartbeat(pending)) => pending.respond().unwrap(),
                        _ => panic!("no heartbeat"),
                    });
                    former.heartbeat(None)
                })
            };
            // (the first one tells it the epoch)
            for _ in 0..2 {
                asks(&mut former).unwrap();
            }
            assert_eq!(fence.status().unwrap(), (epoch, NodeStatus::Online));
            if drained {
                fence.restart().unwrap();
                asks(&mut former).unwrap();
            }
            let mut said = request(epoch);
            said.boot = Decimal(former.saved.boot.0 + 1);
            said.sample = Some(sample(&worker.member, authority.identity.node()));
            {
                let mut state = authority.access.lock().unwrap();
                let crate::authorization::State {
                    database, registry, ..
                } = &mut *state;
                says(registry.as_mut().unwrap(), database, &worker.member, &said);
            }
            // Whether its machine is given each kind, and whether the former program takes work.
            let binding = crate::GenerationBinding {
                version: Version,
                epoch,
                model: starlings_protocol::byte_digest(b"model"),
                profile: "profile".into(),
            };
            let now = |what: &str| {
                let state = authority.access.lock().unwrap();
                let registry = state.registry.as_ref().unwrap();
                let gives = [
                    Given::Lease(epoch.number),
                    Given::Control(epoch),
                    Given::Measurement(epoch),
                ]
                .map(|given| registry.gives(given, worker.node(), Instant::now()));
                let port = TcpListener::bind("127.0.0.1:0").unwrap();
                let stranger = TcpStream::connect(port.local_addr().unwrap()).unwrap();
                drop(stranger);
                let takes = crate::GenerationStream::accept(
                    port.accept().unwrap().0,
                    &worker,
                    &pin(),
                    fence.clone(),
                    binding.clone(),
                    Instant::now() + Duration::from_secs(1),
                );
                // (past its own standing it looks at who asks, and finds nobody)
                let takes = !matches!(takes, Err(Error::Denied));
                assert_eq!(gives, [gives[0]; 3], "{what}");
                assert!(!(gives[0] && takes), "{what}: both programs at once");
                (gives[0], takes)
            };
            if drained {
                assert_eq!(now("it said that it stops"), (true, false));
                continue;
            }
            let ages = |by: Duration| {
                let mut state = authority.access.lock().unwrap();
                let registry = state.registry.as_mut().unwrap();
                *registry.former.get_mut(&worker.node()).unwrap() -= by;
                let mut fence = fence.0.lock().unwrap();
                fence.observed.as_mut().unwrap().monotonic -= by;
            };
            let (until, asked) = {
                let state = authority.access.lock().unwrap();
                let until = state.registry.as_ref().unwrap().former[&worker.node()];
                (until, fence.0.lock().unwrap().observed.unwrap().monotonic)
            };
            assert!(
                asked + REGISTRY_TTL < until,
                "the former program's time ends first"
            );
            assert_eq!(now("at once"), (false, true));
            ages(Duration::from_secs(1));
            assert_eq!(now("after a second"), (false, true));
            ages(FORMER - Duration::from_secs(1));
            assert_eq!(now("after its time"), (true, false));
            // It asks again, and is not there again.
            assert_eq!(asks(&mut former), Err(Error::ReenrollmentRequired));
            assert_eq!(now("at the end"), (true, false));
        }
    }
    /// A machine that starts again right after another one did is not taken in for a while. It is
    /// told that it waits, however often it asks, and is taken in when its turn comes.
    #[test]
    fn a_machine_that_waits_its_turn_is_told_so() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "member");
        worker.save(&files, "worker.json").unwrap();
        let listener =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        authority
            .invite(
                &files,
                "pin.json",
                listener.local_addr().unwrap(),
                Role::Worker,
            )
            .unwrap();
        authority.start_registry().unwrap();
        let device = path.parent().unwrap().join("device");
        let started = || {
            let identity = Identity::load(&files, "worker.json").unwrap();
            let invite = Invitation::load(&files, "pin.json").unwrap();
            RegistryClient::open(&device, identity, invite).unwrap()
        };
        let asks = |client: &mut RegistryClient| {
            let reader = authority.enrollment_reader().unwrap();
            thread::scope(|s| {
                let server = s.spawn(|| match asks_at(&listener).registry(reader) {
                    Ok(RegistryRequest::Heartbeat(pending)) => pending.respond(),
                    _ => panic!("no heartbeat"),
                });
                let said = client.heartbeat(None);
                (server.join().unwrap(), said, client.refused())
            })
        };
        for start in 1..=2 {
            assert_eq!(asks(&mut started()), (Ok(()), Ok(()), None), "{start}");
            let state = authority.access.lock().unwrap();
            state.registry.as_ref().unwrap().given.set(true);
        }
        let mut third = started();
        third.say(MachineFacts::default());
        for asked in 1..=4 {
            let waits = (
                Err(Error::Capacity),
                Err(Error::Denied),
                Some(Refused::Turn),
            );
            assert_eq!(asks(&mut third), waits, "asked {asked} times");
            assert!(!third.fence().turned_away().unwrap(), "asked {asked} times");
            assert!(!third.unanswered, "it was told");
        }
        let mut state = authority.access.lock().unwrap();
        state.registry.as_mut().unwrap().last_worker_restart = None;
        drop(state);
        assert_eq!(asks(&mut third), (Ok(()), Ok(()), None), "its turn");
    }
    /// What a machine says of itself reaches the coordinator with a heartbeat, stays when later
    /// ones say nothing, and is never a reason to refuse one: not when it cannot be read, and not
    /// to a coordinator that knows no such thing, which soon hears none again.
    #[test]
    fn a_machines_facts_never_cost_it_a_heartbeat() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "facts-worker");
        let node = worker.node();
        // (each heartbeat here is a connection of its own, one after another in one second)
        let budget = ListenerBudget::with_share(32);
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget).unwrap();
        let address = listener.local_addr().unwrap();
        authority
            .invite(&files, "facts-pin", address, Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "facts-pin").unwrap();
        let mut client =
            RegistryClient::open(&path.parent().unwrap().join("device"), worker, invite).unwrap();
        authority.start_registry().unwrap();
        // (whether the coordinator heard facts; `older` drops what it does not know, as a record
        // with a field too many is dropped)
        let exchange = |client: &mut RegistryClient, older: bool| {
            thread::scope(|s| {
                let reader = authority.enrollment_reader().unwrap();
                let server = s.spawn(|| {
                    let RegistryRequest::Heartbeat(pending) =
                        listener.accept().unwrap().registry(reader).unwrap()
                    else {
                        panic!("wrong ALPN")
                    };
                    let said = pending.request.facts.is_some();
                    if !(said && older) {
                        pending.respond().unwrap();
                    }
                    said
                });
                let answered = client.heartbeat(None).is_ok();
                (server.join().unwrap(), answered)
            })
        };
        let named = |name: &str| MachineFacts {
            name: name.into(),
            load: Some(12),
            ..MachineFacts::default()
        };
        let known = || authority.registry_facts(node).unwrap().map(|(f, _)| f);
        // (the first answer gives the epoch: nothing of a machine is taken before it has it)
        assert_eq!(exchange(&mut client, false), (false, true));
        assert_eq!(known(), None);
        client.say(named("atlas"));
        assert_eq!(exchange(&mut client, false), (true, true));
        assert_eq!(known(), Some(named("atlas")));
        assert_eq!(exchange(&mut client, false), (false, true), "said once");
        assert_eq!(known(), Some(named("atlas")), "and still known");

        for unreadable in [
            serde_json::json!(["a", "list"]),
            serde_json::json!("atlas"),
            serde_json::json!(null),
        ] {
            client.facts = Some(unreadable);
            assert!(exchange(&mut client, false).1);
            assert_eq!(known(), Some(named("atlas")));
        }
        // (a later release's: what it says more is left out, and the rest is known)
        let later = serde_json::json!({"name": "cedar", "load": 12, "later": true});
        client.facts = Some(later);
        assert_eq!(exchange(&mut client, false), (true, true));
        assert_eq!(known(), Some(named("cedar")));
        // More than their share of a record stays at home, and the heartbeat goes.
        client.facts = Some(serde_json::json!("x".repeat(MachineFacts::MOST)));
        assert_eq!(exchange(&mut client, false), (false, true));

        for _ in 0..2 {
            client.say(named("atlas"));
            assert_eq!(exchange(&mut client, true), (true, false));
            assert_eq!(exchange(&mut client, true), (false, true));
        }
        client.say(named("atlas"));
        assert_eq!(exchange(&mut client, true), (false, true), "none again");
        // (one heartbeat lost on the way is no such coordinator)
        client.facts_refused = 0;
        client.say(named("bear"));
        assert_eq!(exchange(&mut client, true), (true, false));
        client.say(named("bear"));
        assert_eq!(exchange(&mut client, false), (false, true));
        assert_eq!(client.facts_refused, 1);
        client.say(named("bear"));
        assert_eq!(exchange(&mut client, false), (true, true));
        assert_eq!(client.facts_refused, 0);
        assert_eq!(known(), Some(named("bear")));
        assert!(authority.registry_facts(authority.identity.node()).is_ok());
    }
    #[test]
    fn reply_phase_output_is_opt_in_bounded_redacted_and_preserves_results() {
        let mut disabled = None;
        let mut calls = 0;
        let result = reply_step(&mut disabled, "policy_lock", || {
            calls += 1;
            Err::<(), _>(Error::Busy)
        });
        assert_eq!(calls, 1);
        assert_eq!(result, Err(Error::Busy));
        let mut bytes = Vec::new();
        write_reply_trace(&disabled, true, &mut bytes);
        assert!(bytes.is_empty());
        let healthy = Some(vec![("dispatch_wait", Duration::from_millis(1), None)]);
        write_reply_trace(&healthy, false, &mut bytes);
        assert!(bytes.is_empty());
        let slow = Some(vec![
            ("dispatch_wait", Duration::from_millis(1), None),
            ("policy_lock", EXCHANGE_TIME, None),
            ("registry_update", Duration::ZERO, Some(Error::Transport)),
        ]);
        write_reply_trace(&slow, false, &mut bytes);
        assert_eq!(
            String::from_utf8(bytes.clone()).unwrap(),
            "REGISTRY_REPLY phase=dispatch_wait elapsed_ms=1 error=None\nREGISTRY_REPLY phase=policy_lock elapsed_ms=3000 error=None\nREGISTRY_REPLY phase=registry_update elapsed_ms=0 error=Some(Transport)\n"
        );
        bytes.clear();
        write_reply_trace(&healthy, true, &mut bytes);
        assert_eq!(
            String::from_utf8(bytes).unwrap(),
            "REGISTRY_REPLY phase=dispatch_wait elapsed_ms=1 error=None\n"
        );
        struct Broken;
        impl std::io::Write for Broken {
            fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
                Err(std::io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        write_reply_trace(&slow, true, Broken);
    }
    fn sample(member: &Member, peer: NodeId) -> ResourceSample {
        let mut capabilities: NodeCapabilities = starlings_protocol::decode(
            include_bytes!("../../../examples/node-capabilities.json"),
            FixtureMode::Simulation,
        )
        .unwrap();
        // Synthetic values exercise the production validator, never a hardware claim.
        capabilities.fixture = false;
        capabilities.backends[0].build_digest =
            starlings_protocol::byte_digest(b"registry-validator-test");
        capabilities.node_id = member.node;
        capabilities.cluster_id = member.cluster;
        ResourceSample {
            sequence: Decimal(1),
            capabilities,
            links: vec![LinkSample {
                peer,
                age_ms: 0,
                rtt_us: 100,
                bytes_per_second: Decimal(1000),
            }],
        }
    }
    fn memory_registry() -> (Connection, Registry, Member) {
        let database = Connection::open_in_memory().unwrap();
        database.execute_batch("PRAGMA foreign_keys=ON; PRAGMA temp_store=MEMORY; CREATE TABLE members (node TEXT PRIMARY KEY); CREATE TABLE settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);").unwrap();
        let member = Member {
            version: Version,
            node: "00000000-0000-4000-8000-000000000901".parse().unwrap(),
            cluster: "00000000-0000-4000-8000-000000000801".parse().unwrap(),
            role: Role::Worker,
            certificate: vec![],
        };
        database
            .execute("INSERT INTO members VALUES (?1)", [member.node.to_string()])
            .unwrap();
        let registry = Registry::start(&database, test_key()).unwrap();
        (database, registry, member)
    }
    #[test]
    fn resource_sample_windows_amortize_writes_before_capacity_publication() {
        let (database, mut registry, member) = memory_registry();
        let mut beat = request(registry.epoch);
        beat.sample = Some(sample(
            &member,
            "00000000-0000-4000-8000-000000000902".parse().unwrap(),
        ));
        let now = Instant::now();
        for sequence in 1..=257 {
            beat.sequence = Decimal(sequence);
            beat.sample.as_mut().unwrap().sequence = Decimal(sequence);
            let before = database.total_changes();
            registry.heartbeat(&database, &member, &beat, now).unwrap();
            if matches!(sequence, 1 | 257) {
                let reserved: String = database
                    .query_row("SELECT sample_counter FROM registry_boots", [], |r| {
                        r.get(0)
                    })
                    .unwrap();
                assert_eq!(reserved, (sequence + 255).to_string());
            }
            if sequence > 1 {
                assert_eq!(
                    database.total_changes() - before,
                    u64::from(sequence == 257),
                    "resource report {sequence} must not force a durable write inside its reserved window"
                );
            }
            assert!(registry.eligible(member.node, registry.epoch.number, now));
        }
    }
    #[test]
    fn resource_sample_windows_reject_replay_and_recover_after_lost_floor_replies() {
        let (database, mut registry, member) = memory_registry();
        let mut beat = request(registry.epoch);
        beat.sample = Some(sample(
            &member,
            "00000000-0000-4000-8000-000000000902".parse().unwrap(),
        ));
        let now = Instant::now();
        registry.heartbeat(&database, &member, &beat, now).unwrap();
        let expired = now + REGISTRY_TTL;
        beat.sequence.0 += 1;
        let before = database.total_changes();
        registry
            .heartbeat(&database, &member, &beat, expired)
            .unwrap();
        assert_eq!(database.total_changes(), before);
        assert!(!registry.eligible(member.node, registry.epoch.number, expired));
        let mut mutated = beat.clone();
        mutated.sequence.0 += 1;
        mutated.sample.as_mut().unwrap().links[0].rtt_us += 1;
        assert!(
            registry
                .heartbeat(&database, &member, &mutated, expired)
                .is_err_and(|e| e == Error::Replay)
        );
        // Simulated coordinator restart: persisted range survives, volatile observations do not.
        let mut restarted = Registry::start(&database, test_key()).unwrap();
        for _ in 0..3 {
            beat.sequence.0 += 1;
            let before = database.total_changes();
            let reply = restarted
                .heartbeat(&database, &member, &beat, expired)
                .unwrap();
            assert_eq!(reply.sample_sequence_floor, Some(Decimal(257)));
            assert_eq!(database.total_changes(), before);
            assert!(!restarted.eligible(member.node, restarted.epoch.number, expired));
            beat.epoch = reply.epoch; // A lost floor response cannot strand resource admission.
        }
        beat.sample.as_mut().unwrap().sequence = Decimal(257);
        beat.sample.as_mut().unwrap().capabilities.snapshot_id =
            "00000000-0000-4000-8000-000000000911".parse().unwrap();
        for failure in ["SELECT RAISE(ABORT, 'injected')", "SELECT RAISE(IGNORE)"] {
            database.execute_batch(&format!("CREATE TEMP TRIGGER refuse_reservation BEFORE UPDATE ON registry_boots BEGIN {failure}; END;")).unwrap();
            beat.sequence.0 += 1;
            assert!(
                restarted
                    .heartbeat(&database, &member, &beat, expired)
                    .is_err_and(|e| e == Error::Storage)
            );
            assert!(!restarted.eligible(member.node, restarted.epoch.number, expired));
            let counter: String = database
                .query_row("SELECT sample_counter FROM registry_boots", [], |r| {
                    r.get(0)
                })
                .unwrap();
            assert_eq!(counter, "256");
            database
                .execute_batch("DROP TRIGGER refuse_reservation")
                .unwrap();
        }
        beat.sequence.0 += 1;
        let reply = restarted
            .heartbeat(&database, &member, &beat, expired)
            .unwrap();
        assert_eq!(reply.sample_sequence_floor, None);
        assert!(restarted.eligible(member.node, restarted.epoch.number, expired));
        let counter: String = database
            .query_row("SELECT sample_counter FROM registry_boots", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(counter, "512");
        beat.sample.as_mut().unwrap().sequence = Decimal(256);
        beat.sequence.0 += 1;
        assert!(
            restarted
                .heartbeat(&database, &member, &beat, expired)
                .is_err_and(|e| e == Error::Replay)
        );
    }
    #[test]
    fn resource_sample_windows_floor_validation_and_exhaustion_stay_closed() {
        let snapshot = "00000000-0000-4000-8000-000000000911".parse().unwrap();
        let sent = Some((1, snapshot));
        assert_eq!(sample_floor(None, sent, None).unwrap(), None);
        assert_eq!(
            sample_floor(Some(Decimal(257)), sent, None).unwrap(),
            Some((257, snapshot))
        );
        assert_eq!(
            sample_floor(None, None, Some((257, snapshot))).unwrap(),
            Some((257, snapshot))
        );
        assert_eq!(
            sample_floor(Some(Decimal(2)), sent, Some((257, snapshot))).unwrap(),
            Some((257, snapshot))
        );
        for offered in [0, 1] {
            assert_eq!(
                sample_floor(Some(Decimal(offered)), sent, None),
                Err(Error::Invalid)
            );
        }
        assert_eq!(
            sample_floor(Some(Decimal(257)), None, None),
            Err(Error::Invalid)
        );
        let (database, mut registry, member) = memory_registry();
        let mut beat = request(registry.epoch);
        beat.sample = Some(sample(
            &member,
            "00000000-0000-4000-8000-000000000902".parse().unwrap(),
        ));
        beat.sample.as_mut().unwrap().sequence = Decimal(u64::MAX);
        let now = Instant::now();
        let legacy = registry.heartbeat(&database, &member, &beat, now).unwrap();
        let mut wire = serde_json::to_value(legacy).unwrap();
        assert!(wire.get("sample_sequence_floor").is_none());
        wire["sample_sequence_floor"] = serde_json::json!("257");
        let offered: HeartbeatReply = decode(&serde_json::to_vec(&wire).unwrap()).unwrap();
        assert_eq!(offered.sample_sequence_floor, Some(Decimal(257)));
        wire["sample_sequence_floor"] = serde_json::json!(257);
        assert!(decode::<HeartbeatReply>(&serde_json::to_vec(&wire).unwrap()).is_err());
        wire["sample_sequence_floor"] = serde_json::json!("257");
        wire["unknown"] = serde_json::json!(true);
        assert!(decode::<HeartbeatReply>(&serde_json::to_vec(&wire).unwrap()).is_err());
        let mut restarted = Registry::start(&database, test_key()).unwrap();
        beat.epoch = restarted.epoch;
        beat.sequence.0 += 1;
        assert!(
            restarted
                .heartbeat(&database, &member, &beat, now)
                .is_err_and(|e| e == Error::Capacity)
        );
        assert!(!restarted.eligible(member.node, restarted.epoch.number, now));
    }
    #[test]
    fn failed_epoch_publication_invalidates_observations_without_advancing_durable_boot() {
        let (_temp, _, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "storage-failure");
        let epoch = authority.start_registry().unwrap();
        let mut beat = request(epoch);
        beat.sample = Some(sample(&worker.member, authority.identity.node()));
        let mut state = authority.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        let registry = registry.as_mut().unwrap();
        let received = Instant::now() - REGISTRY_TTL;
        registry
            .heartbeat(database, &worker.member, &beat, received)
            .unwrap();
        assert!(!registry.eligible(worker.node(), epoch.number, Instant::now()));
        beat.sequence.0 += 1;
        beat.sample.as_mut().unwrap().sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, Instant::now())
            .unwrap();
        assert!(registry.gives(Given::Lease(epoch.number), worker.node(), Instant::now()));
        database.execute_batch("CREATE TEMP TRIGGER fail_epoch BEFORE UPDATE ON settings WHEN NEW.name='registry_epoch' BEGIN SELECT RAISE(ABORT, 'injected'); END;").unwrap();
        beat.boot.0 += 1;
        beat.boot_id = Uuid::new_v4();
        assert!(matches!(
            registry.heartbeat(database, &worker.member, &beat, Instant::now()),
            Err(Error::Storage)
        ));
        assert!(!registry.eligible(worker.node(), epoch.number, Instant::now()));
        assert_eq!(registry.epoch, epoch);
        let counter: String = database
            .query_row(
                "SELECT counter FROM registry_boots WHERE node=?1",
                [worker.node().to_string()],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(counter, "1");
    }

    #[test]
    fn reconnect_bypasses_full_untrusted_handshakes_and_idle_probe_queue() {
        use std::{
            io::Write,
            sync::atomic::{AtomicBool, Ordering},
        };
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "reconnect-worker");
        let budget = ListenerBudget::default();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let ipv6 = PeerListener::bind("[::1]:0".parse().unwrap(), budget.clone()).unwrap();
        let address = listener.local_addr().unwrap();
        authority
            .invite(&files, "reconnect-pin", address, Role::Worker)
            .unwrap();
        authority.start_registry().unwrap();
        let profile = path.parent().unwrap().join("reconnect-profile");
        PrivateDir::ensure(&profile).unwrap();
        let mut client = RegistryClient::open(
            &profile,
            worker,
            Invitation::load(&files, "reconnect-pin").unwrap(),
        )
        .unwrap();
        let stopped = AtomicBool::new(false);
        struct Stop<'a>(&'a AtomicBool);
        impl Drop for Stop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        thread::scope(|scope| {
            let _stop = Stop(&stopped);
            scope.spawn(|| {
                while !stopped.load(Ordering::Relaxed) {
                    for listener in [&listener, &ipv6] {
                        if let Some(incoming) = listener.try_accept_registry(&authority).unwrap() {
                            let reader = authority.enrollment_reader().unwrap();
                            scope.spawn(move || {
                                if let Ok(RegistryRequest::Heartbeat(pending)) =
                                    incoming.registry(reader)
                                {
                                    pending.respond().unwrap();
                                }
                            });
                        }
                    }
                    thread::sleep(Duration::from_millis(1));
                }
            });
            client.heartbeat(None).unwrap();
            client.heartbeat(None).unwrap();
            assert_eq!(client.fence.status().unwrap().1, NodeStatus::Online);
            let mut flood = Vec::new();
            for address in [address, ipv6.local_addr().unwrap()] {
                for _ in 0..4 {
                    let mut socket = TcpStream::connect(address).unwrap();
                    socket.write_all(&[22]).unwrap(); // TLS header followed by silence.
                    flood.push(socket);
                }
            }
            // (enrolment handshakes: each of the two clients, 127.0.0.1 and ::1, holds its share of the enrolment budget)
            let until = Instant::now() + Duration::from_secs(2);
            while budget.usage().unwrap().enrolments
                != 2 * crate::listener::MAX_ENROLMENTS_PER_CLIENT
            {
                assert!(Instant::now() < until, "untrusted slots were not filled");
                thread::sleep(Duration::from_millis(1));
            }
            // Fill the proof queue too; no new idle peer may pin a proof slot.
            for _ in 0..80 {
                flood.push(TcpStream::connect(address).unwrap());
            }
            for _ in 0..4 {
                client.heartbeat(None).unwrap(); // Each exchange opens a new TLS connection.
                assert_eq!(client.fence.status().unwrap().1, NodeStatus::Online);
                assert_eq!(
                    budget.usage().unwrap().enrolments,
                    2 * crate::listener::MAX_ENROLMENTS_PER_CLIENT
                );
                assert!(budget.usage().unwrap().pending_admissions <= 64);
            }
            drop(flood);
            let until = Instant::now() + Duration::from_secs(2);
            while budget.usage().unwrap().connections != 0
                || budget.usage().unwrap().pending_admissions != 0
            {
                assert!(Instant::now() < until, "admission did not release");
                thread::sleep(Duration::from_millis(1));
            }
        });
    }

    #[test]
    #[ignore = "explicit 63-peer capacity acceptance; run separately from fast CI"]
    fn sixty_three_persistent_peers_keep_authority_under_handshake_pressure() {
        use std::io::Write;
        use std::sync::{
            Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };
        let (_temp, path, mut authority, files) = setup();
        let mut identities = Vec::new();
        for n in 0..63 {
            identities.push(enrolled(
                &mut authority,
                &files,
                Role::Worker,
                &format!("load-{n}"),
            ));
        }
        let budget = ListenerBudget::default();
        let listener = PeerListener::bind("127.0.0.1:0".parse().unwrap(), budget.clone()).unwrap();
        let endpoint = listener.local_addr().unwrap();
        let ipv6 = PeerListener::bind("[::1]:0".parse().unwrap(), budget.clone()).unwrap();
        let endpoint6 = ipv6.local_addr().unwrap();
        authority
            .invite(&files, "load-pin", endpoint, Role::Worker)
            .unwrap();
        authority.start_registry().unwrap();
        let mut clients = Vec::new();
        for (n, identity) in identities.into_iter().enumerate() {
            let profile = path.parent().unwrap().join(format!("load-profile-{n}"));
            PrivateDir::ensure(&profile).unwrap();
            let mut client = RegistryClient::open(
                &profile,
                identity,
                Invitation::load(&files, "load-pin").unwrap(),
            )
            .unwrap();
            client.enable_persistent();
            clients.push(client);
        }
        let stopped = AtomicBool::new(false);
        let ready = AtomicUsize::new(0);
        let samples = Mutex::new(Vec::<u128>::new());
        let lost = AtomicUsize::new(0);
        let reconnect = AtomicBool::new(false);
        let reconnected = AtomicUsize::new(0);
        let admin_path = path.parent().unwrap().join("load-admin");
        PrivateDir::ensure(&admin_path).unwrap();
        let admin = crate::AdminListener::bind(&admin_path, ListenerBudget::default()).unwrap();
        struct StopOnDrop<'a>(&'a AtomicBool);
        impl Drop for StopOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Relaxed);
            }
        }
        thread::scope(|scope| {
            let _stop = StopOnDrop(&stopped);
            let server = scope.spawn(|| {
                while !stopped.load(Ordering::Relaxed) {
                    for listener in [&listener, &ipv6] {
                        for _ in 0..8 {
                            match listener.try_accept_registry(&authority) {
                                Ok(Some(incoming)) => {
                                    let reader = authority.enrollment_reader().unwrap();
                                    scope.spawn(|| {
                                        if let Ok(RegistryRequest::Heartbeat(pending)) =
                                            incoming.registry(reader)
                                        {
                                            let mut pending = *pending;
                                            while let Ok(Some(next)) = pending.respond_next() {
                                                pending = next;
                                            }
                                        }
                                    });
                                }
                                Ok(None) | Err(Error::Capacity) => break,
                                Err(error) => panic!("listener failed: {error:?}"),
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            });
            for mut client in clients {
                let stopped = &stopped;
                let ready = &ready;
                let samples = &samples;
                let lost = &lost;
                let reconnect = &reconnect;
                let reconnected = &reconnected;
                scope.spawn(move || {
                    let mut online = false;
                    let mut reconnecting = false;
                    let mut resumed = false;
                    while !stopped.load(Ordering::Relaxed) {
                        if reconnect.load(Ordering::Relaxed) && !reconnecting {
                            client.stream = None;
                            reconnecting = true;
                        }
                        let start = Instant::now();
                        let result = client.heartbeat(None);
                        let valid = result.is_ok()
                            && client.fence.status().unwrap().1 == NodeStatus::Online;
                        if valid && !online {
                            online = true;
                            ready.fetch_add(1, Ordering::Relaxed);
                        }
                        if online {
                            samples.lock().unwrap().push(start.elapsed().as_micros());
                            if client.fence.status().unwrap().1 != NodeStatus::Online {
                                lost.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if reconnecting && !resumed && valid {
                            resumed = true;
                            reconnected.fetch_add(1, Ordering::Relaxed);
                        }
                        thread::sleep(if result.is_err() {
                            heartbeat_delay() / 8
                        } else if online {
                            Duration::from_millis(500)
                        } else {
                            heartbeat_delay()
                        });
                    }
                });
            }
            let start = Instant::now();
            while ready.load(Ordering::Relaxed) != 63 && start.elapsed() < Duration::from_secs(60) {
                thread::sleep(Duration::from_millis(100));
            }
            let count = ready.load(Ordering::Relaxed);
            if count != 63 {
                stopped.store(true, Ordering::Relaxed);
                panic!("only {count}/63 peers admitted");
            }
            let mut admin_us = Vec::new();
            let flood: Vec<_> = (0..32)
                .flat_map(|_| [endpoint, endpoint6])
                .filter_map(|address| {
                    let mut socket = TcpStream::connect(address).ok()?;
                    socket.write_all(&[22]).ok()?;
                    Some(socket)
                })
                .collect();
            let flood_start = Instant::now();
            while budget.usage().unwrap().handshakes < 8
                && flood_start.elapsed() < Duration::from_secs(2)
            {
                thread::sleep(Duration::from_millis(10));
            }
            assert_eq!(budget.usage().unwrap().handshakes, 8);
            reconnect.store(true, Ordering::Relaxed);
            for _ in 0..20 {
                let start = Instant::now();
                let response = scope.spawn(|| {
                    admin
                        .accept()
                        .unwrap()
                        .respond(|value: serde_json::Value| value)
                });
                let reply: serde_json::Value =
                    crate::admin_call(&admin_path, &serde_json::json!({"status":true})).unwrap();
                response.join().unwrap().unwrap();
                assert_eq!(reply, serde_json::json!({"status":true}));
                admin_us.push(start.elapsed().as_micros());
                thread::sleep(Duration::from_millis(300));
            }
            assert_eq!(
                reconnected.load(Ordering::Relaxed),
                63,
                "all peers must establish fresh TLS under the flood"
            );
            drop(flood);
            stopped.store(true, Ordering::Relaxed);
            server.join().unwrap();
            let mut values = samples.lock().unwrap().clone();
            values.sort_unstable();
            admin_us.sort_unstable();
            println!(
                "63 peers; heartbeat_samples={}; heartbeat_p95_us={}; admin_p95_us={}; lost_heartbeat_authority={}; reconnected={}",
                values.len(),
                values[values.len() * 95 / 100],
                admin_us[admin_us.len() * 95 / 100],
                lost.load(Ordering::Relaxed),
                reconnected.load(Ordering::Relaxed)
            );
            assert_eq!(lost.load(Ordering::Relaxed), 0);
        });
        assert_eq!(budget.usage().unwrap().connections, 0);
    }

    #[test]
    fn automatic_refresh_uses_worker_profile_and_original_coordinator_key_pin() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "refresh-worker");
        let listener =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        authority
            .invite(
                &files,
                "refresh-pin",
                listener.local_addr().unwrap(),
                Role::Worker,
            )
            .unwrap();
        let invitation = Invitation::load(&files, "refresh-pin").unwrap();
        let worker_path = path.parent().unwrap().join("device");
        let mut client = RegistryClient::open(&worker_path, worker, invitation).unwrap();
        client
            .identity
            .save(&client.directory, "identity.json")
            .unwrap();
        assert!(!worker_path.join("authority.json").exists());
        authority.start_registry().unwrap();
        let pin = authority.identity.request_fingerprint();
        for cycle in 0..4 {
            if cycle == 3 {
                client.enable_persistent();
            }
            // Exercise successive renewal thresholds without waiting seven real days.
            for identity in [&mut client.identity, &mut authority.identity] {
                let mut params = crate::enrollment::certificate_params(&identity.member).unwrap();
                params.not_after = time::OffsetDateTime::now_utc() + time::Duration::hours(1);
                identity.member.certificate = params
                    .signed_by(&identity.key, &authority.issuer)
                    .unwrap()
                    .der()
                    .to_vec();
                authority
                    .access
                    .lock()
                    .unwrap()
                    .database
                    .execute(
                        "UPDATE members SET record=?2 WHERE node=?1",
                        (
                            identity.node().to_string(),
                            serde_json::to_vec(&identity.member).unwrap(),
                        ),
                    )
                    .unwrap();
            }
            authority.refresh_coordinator().unwrap();
            assert_eq!(authority.identity.request_fingerprint(), pin);
            let old_worker_certificate = client.identity.member.certificate.clone();
            // Simulate a committed renewal whose response was lost; retry over real worker TLS.
            let issued = authority
                .refresh_member(&client.identity.member, false)
                .unwrap();
            let previous_expires: i64 = authority
                .access
                .lock()
                .unwrap()
                .database
                .query_row(
                    "SELECT expires FROM previous WHERE node=?1",
                    [client.identity.node().to_string()],
                    |row| row.get(0),
                )
                .unwrap();
            let (_, old_leaf) =
                x509_parser::parse_x509_certificate(&old_worker_certificate).unwrap();
            assert_eq!(previous_expires, old_leaf.validity().not_after.timestamp());
            assert!(previous_expires > crate::now().unwrap() + 300);
            thread::scope(|scope| {
                let reader = authority.enrollment_reader().unwrap();
                let server =
                    scope.spawn(
                        || match listener.accept().unwrap().registry(reader).unwrap() {
                            RegistryRequest::Heartbeat(p) => {
                                let pending = p.refresh(&authority).unwrap();
                                if cycle == 3 {
                                    pending.respond_next().unwrap().unwrap().respond().unwrap();
                                } else {
                                    pending.respond().unwrap();
                                }
                            }
                            _ => panic!("wrong protocol"),
                        },
                    );
                client.heartbeat(None).unwrap();
                if cycle == 3 {
                    client.heartbeat(None).unwrap();
                }
                server.join().unwrap();
            });
            assert_ne!(client.identity.member.certificate, old_worker_certificate);
            assert_eq!(client.identity.member.certificate, issued.certificate);
            assert!(client.identity.certificate_seconds_remaining().unwrap() > 6 * 86400);
            assert_eq!(
                Identity::load(&client.directory, "identity.json")
                    .unwrap()
                    .member
                    .certificate,
                issued.certificate
            );
        }
    }

    #[test]
    fn replay_sample_expiry_boot_fencing_and_durable_restart() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "registry");
        let controller = enrolled(&mut authority, &files, Role::Controller, "observer");
        let first = authority.start_registry().unwrap();
        assert_eq!(first.number.0, 1);
        assert!(authority.start_registry().is_err());
        assert!(Authority::open(&path).unwrap().start_registry().is_err());
        let now = Instant::now();
        let mut beat = request(first);
        beat.sample = Some(sample(&worker.member, authority.identity.node()));
        let mut state = authority.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        let registry = registry.as_mut().unwrap();
        let mut client_beat = request(first);
        registry
            .heartbeat(database, &controller.member, &client_beat, now)
            .unwrap();
        client_beat.boot.0 += 1;
        client_beat.boot_id = Uuid::new_v4();
        registry
            .heartbeat(database, &controller.member, &client_beat, now)
            .unwrap();
        assert_eq!(
            registry.epoch, first,
            "client restart must not fence compute workers"
        );
        assert!(
            registry
                .heartbeat(database, &worker.member, &beat, now)
                .unwrap()
                .reconciled
        );
        assert!(registry.eligible(worker.node(), first.number, now));
        assert!(
            registry
                .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
                .is_err()
        );
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
            .unwrap();
        assert!(
            !registry.eligible(worker.node(), first.number, now + REGISTRY_TTL),
            "heartbeats must not freshen samples"
        );
        assert!(!fresh(now + REGISTRY_TTL, Observed::at(now), 0));
        assert!(!fresh(now, Observed::at(now), 6000));
        let last_sample = beat.sample.take();
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
            .unwrap();
        beat.sample = last_sample;
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
            .unwrap();
        assert!(
            !registry.eligible(worker.node(), first.number, now + REGISTRY_TTL),
            "omission cannot reset replay history"
        );
        beat.sample.as_mut().unwrap().sequence.0 += 1;
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
            .unwrap();
        assert!(registry.eligible(worker.node(), first.number, now + REGISTRY_TTL));
        let mut changed = beat.clone();
        changed.sequence.0 += 1;
        changed.sample.as_mut().unwrap().links[0].rtt_us += 1;
        assert!(
            registry
                .heartbeat(database, &worker.member, &changed, now + REGISTRY_TTL)
                .is_err()
        );
        let old_boot = beat.clone();
        assert!(registry.gives(
            Given::Lease(first.number),
            worker.node(),
            now + REGISTRY_TTL
        ));
        beat.boot.0 += 1;
        beat.boot_id = Uuid::new_v4();
        let next = registry
            .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
            .unwrap();
        assert!(!next.reconciled);
        assert_eq!(next.epoch.number.0, 2);
        assert!(!registry.eligible(worker.node(), first.number, now + REGISTRY_TTL));
        assert!(
            registry
                .heartbeat(database, &worker.member, &old_boot, now + REGISTRY_TTL)
                .unwrap()
                .reenrollment_required
        );
        beat.epoch = next.epoch;
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now + REGISTRY_TTL)
            .unwrap();
        drop(state);
        drop(authority);
        let restarted = Authority::open(&path).unwrap();
        let third = restarted.start_registry().unwrap();
        assert_eq!(third.number.0, 3);
        assert_ne!(third.incarnation, next.epoch.incarnation);
        let nodes = restarted.registry_nodes().unwrap();
        assert!(
            nodes
                .iter()
                .all(|n| n.status == NodeStatus::Offline && !n.schedulable)
        );
        let mut state = restarted.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        let registry = registry.as_mut().unwrap();
        beat.epoch = third;
        beat.sequence.0 += 1;
        let repeated = registry
            .heartbeat(database, &worker.member, &beat, now)
            .unwrap();
        assert!(
            !registry.eligible(worker.node(), third.number, now),
            "old sample survives only as a durable replay tombstone"
        );
        beat.sample.as_mut().unwrap().sequence = repeated.sample_sequence_floor.unwrap();
        beat.sample.as_mut().unwrap().capabilities.snapshot_id =
            Uuid::new_v4().to_string().parse().unwrap();
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now)
            .unwrap();
        assert!(registry.eligible(worker.node(), third.number, now));
        beat.draining = true;
        beat.sequence.0 += 1;
        registry
            .heartbeat(database, &worker.member, &beat, now)
            .unwrap();
        assert!(!registry.eligible(worker.node(), third.number, now));
        drop(state);
        assert_eq!(
            restarted
                .registry_nodes()
                .unwrap()
                .into_iter()
                .find(|n| n.node == worker.node())
                .unwrap()
                .status,
            NodeStatus::Draining
        );
        restarted.revoke(worker.node()).unwrap();
        assert_eq!(
            restarted
                .registry_nodes()
                .unwrap()
                .into_iter()
                .find(|n| n.node == worker.node())
                .unwrap()
                .status,
            NodeStatus::Revoked
        );
    }
    #[test]
    fn resource_diagnostics_never_refresh_a_replayed_or_withdrawn_sample() {
        let (_temp, _, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "resource-view");
        let epoch = authority.start_registry().unwrap();
        let mut beat = request(epoch);
        beat.sample = Some(sample(&worker.member, authority.identity.node()));
        let apply = |beat: &Heartbeat| {
            let mut state = authority.access.lock().unwrap();
            let crate::authorization::State {
                database, registry, ..
            } = &mut *state;
            registry
                .as_mut()
                .unwrap()
                .heartbeat(database, &worker.member, beat, Instant::now())
                .unwrap();
        };
        apply(&beat);
        let first = authority
            .registry_resources(worker.node())
            .unwrap()
            .unwrap();
        assert!(first.age_ms < 5000);
        assert_eq!(first.sample.sequence.0, 1);
        assert!(
            authority
                .registry_resources(worker.node())
                .unwrap()
                .unwrap()
                .age_ms
                >= first.age_ms
        );
        {
            let mut state = authority.access.lock().unwrap();
            let observed = state
                .registry
                .as_mut()
                .unwrap()
                .nodes
                .get_mut(&worker.node())
                .unwrap();
            observed.sample.as_mut().unwrap().1.monotonic -= Duration::from_secs(5);
        }
        beat.sequence.0 += 1;
        apply(&beat); // Live heartbeat, identical resource sample: no renewed resource age.
        assert!(
            authority
                .registry_resources(worker.node())
                .unwrap()
                .is_none()
        );
        beat.sequence.0 += 1;
        beat.sample.as_mut().unwrap().sequence.0 += 1;
        apply(&beat);
        assert!(
            authority
                .registry_resources(worker.node())
                .unwrap()
                .is_some()
        );
        beat.sequence.0 += 1;
        beat.draining = true;
        apply(&beat);
        assert!(
            authority
                .registry_resources(worker.node())
                .unwrap()
                .is_none()
        );
        authority.revoke(worker.node()).unwrap();
        assert!(matches!(
            authority.registry_resources(worker.node()),
            Err(Error::Denied)
        ));
    }
    #[test]
    fn wall_clock_discontinuity_withdraws_fresh_resources_until_a_new_sample() {
        for forward in [false, true] {
            let (_temp, _, mut authority, files) = setup();
            let worker = enrolled(&mut authority, &files, Role::Worker, "clock-control");
            let epoch = authority.start_registry().unwrap();
            let mut beat = request(epoch);
            beat.sample = Some(sample(&worker.member, authority.identity.node()));
            let apply = |beat: &Heartbeat| {
                let mut state = authority.access.lock().unwrap();
                let crate::authorization::State {
                    database, registry, ..
                } = &mut *state;
                registry
                    .as_mut()
                    .unwrap()
                    .heartbeat(database, &worker.member, beat, Instant::now())
                    .unwrap();
            };
            let status = || {
                authority
                    .registry_nodes()
                    .unwrap()
                    .into_iter()
                    .find(|node| node.node == worker.node())
                    .unwrap()
            };
            let resources = || authority.registry_resources(worker.node()).unwrap();
            apply(&beat);
            assert!(status().schedulable);
            assert!(resources().is_some());
            {
                let mut state = authority.access.lock().unwrap();
                let observation = state
                    .registry
                    .as_mut()
                    .unwrap()
                    .nodes
                    .get_mut(&worker.node())
                    .unwrap();
                // Model wall elapsed exceeding TTL or reversing, without touching OS clocks.
                let wall = if forward {
                    SystemTime::now() - REGISTRY_TTL * 2
                } else {
                    SystemTime::now() + REGISTRY_TTL * 2
                };
                observation.received.wall = wall;
                observation.sample.as_mut().unwrap().1.wall = wall;
                assert!(observation.received.monotonic.elapsed() < REGISTRY_TTL);
            }
            assert_eq!(status().status, NodeStatus::Offline);
            assert!(!status().schedulable);
            assert!(resources().is_none());

            beat.sequence.0 += 1;
            apply(&beat); // New contact, same resource batch: membership only recovers.
            assert_eq!(status().status, NodeStatus::Online);
            assert!(!status().schedulable);
            assert!(resources().is_none());

            beat.sequence.0 += 1;
            let new_sample = beat.sample.as_mut().unwrap();
            new_sample.sequence.0 += 1;
            new_sample.capabilities.snapshot_id = Uuid::new_v4().to_string().parse().unwrap();
            new_sample.capabilities.observed_at = time::OffsetDateTime::now_utc()
                .format(&time::format_description::well_known::Rfc3339)
                .unwrap();
            apply(&beat);
            assert_eq!(authority.registry_epoch().unwrap(), epoch);
            assert!(status().schedulable);
            assert!(resources().is_some());
        }
    }

    /// A silent machine's connection says whether it is there: open however long nothing comes,
    /// over as soon as its side is closed, and one byte is enough to be heard.
    #[test]
    fn an_open_connection_a_closed_one_and_a_word_are_told_apart() {
        use crate::{presence::End, transport::Turn};
        use std::io::Write as _;
        let (_temp, _path, authority, _files) = setup();
        let trust = authority.trust().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let (mut ours, mut theirs) = thread::scope(|s| {
            let server = s.spawn(|| {
                let until = Instant::now() + EXCHANGE_TIME;
                let socket = listener.accept().unwrap().0;
                transport::server_until(socket, &authority.identity, None, ALPN, until).unwrap()
            });
            let socket = TcpStream::connect(at).unwrap();
            let member = &authority.identity.member;
            let theirs = transport::client(socket, &trust, member, None, ALPN).unwrap();
            (server.join().unwrap(), theirs)
        });
        let wait = Duration::from_millis(60);
        for _ in 0..3 {
            let asked = Instant::now();
            assert_eq!(ours.turn(wait), Turn::Waits);
            assert!(asked.elapsed() >= wait);
        }
        theirs.write_all(b"x").unwrap();
        theirs.flush().unwrap();
        assert_eq!(ours.turn(EXCHANGE_TIME), Turn::Taken);
        let mut word = [0];
        ours.reset_deadline();
        std::io::Read::read_exact(&mut ours, &mut word).unwrap();
        assert_eq!(ours.turn(wait), Turn::Waits);
        drop(theirs);
        assert_eq!(ours.turn(EXCHANGE_TIME), Turn::Over(End::Closed));
    }
    /// A worker whose program is of another release than the coordinator's, or of one from before
    /// they said it, is refused and shown as that, as a machine that is away; with the same
    /// release it is there.
    #[test]
    fn a_worker_of_another_release_is_refused_and_shown_as_that() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "member");
        let node = worker.node();
        let listener =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        let at = listener.local_addr().unwrap();
        authority
            .invite(&files, "pin.json", at, Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "pin.json").unwrap();
        let worker_path = path.parent().unwrap().join("device");
        let mut client = RegistryClient::open(&worker_path, worker, invite).unwrap();
        authority.start_registry().unwrap();
        authority.runs("0.44.0").unwrap();
        authority.maintain(0).unwrap();
        let exchange = |client: &mut RegistryClient| {
            thread::scope(|s| {
                let reader = authority.enrollment_reader().unwrap();
                let server = s.spawn(|| {
                    let RegistryRequest::Heartbeat(pending) =
                        asks_at(&listener).registry(reader).unwrap()
                    else {
                        panic!("wrong ALPN")
                    };
                    pending.respond()
                });
                let said = client.heartbeat(None);
                assert_eq!(server.join().unwrap().is_ok(), said.is_ok());
                said.is_ok()
            })
        };
        let seen = |after: u64| {
            let mut state = authority.access.lock().unwrap();
            let presences = &mut state.registry.as_mut().unwrap().presences;
            (0..after * 4).for_each(|_| presences.pass(Duration::from_millis(250)));
            presences.of(node).unwrap()
        };
        for other in [None, Some("0.43.0")] {
            client.release = other.map(str::to_owned);
            assert!(!exchange(&mut client), "{other:?}");
            assert_eq!(seen(1).why, Some(crate::Why::Release), "{other:?}");
        }
        assert!(!exchange(&mut client));
        assert_eq!(seen(31).state, crate::PresenceState::Gone);
        client.runs("0.44.0");
        assert!(exchange(&mut client));
        assert_eq!(seen(1).why, None);
    }
    #[test]
    fn registry_tls_requires_exact_membership_and_revocation_reaches_client() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "member");
        let node = worker.node();
        let listener =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        authority
            .invite(
                &files,
                "pin.json",
                listener.local_addr().unwrap(),
                Role::Worker,
            )
            .unwrap();
        let invite = Invitation::load(&files, "pin.json").unwrap();
        let worker_path = path.parent().unwrap().join("device");
        let mut client = RegistryClient::open(&worker_path, worker, invite).unwrap();
        authority.start_registry().unwrap();
        let exchange = |client: &mut RegistryClient, sample| {
            thread::scope(|s| {
                let reader = authority.enrollment_reader().unwrap();
                let server =
                    s.spawn(
                        || match listener.accept().unwrap().registry(reader).unwrap() {
                            RegistryRequest::Heartbeat(pending) => pending.respond().unwrap(),
                            _ => panic!("wrong ALPN"),
                        },
                    );
                client.heartbeat(sample).unwrap();
                server.join().unwrap();
            });
        };
        exchange(&mut client, None);
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Offline);
        exchange(&mut client, None);
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Online);
        assert_eq!(client.fence.status().unwrap().0.number, Decimal(1));
        assert!(!authority.registry_nodes().unwrap()[0].schedulable);
        let resource = sample(&client.identity.member, authority.identity.node());
        exchange(&mut client, Some(resource));
        let nodes = authority.registry_nodes().unwrap();
        assert!(nodes[0].schedulable);
        assert_eq!(nodes[0].fresh_links, 1);
        // A fresh heartbeat cannot make an invalid current credential schedulable in status.
        let mut invalid = client.identity.member.clone();
        invalid.certificate.clear();
        authority
            .access
            .lock()
            .unwrap()
            .database
            .execute(
                "UPDATE members SET record=?1 WHERE node=?2",
                (serde_json::to_vec(&invalid).unwrap(), node.to_string()),
            )
            .unwrap();
        let nodes = authority.registry_nodes().unwrap();
        assert_eq!(nodes[0].status, NodeStatus::Offline);
        assert!(!nodes[0].schedulable);
        assert!(authority.registry_resources(node).is_err());
        authority
            .access
            .lock()
            .unwrap()
            .database
            .execute(
                "UPDATE members SET record=?1 WHERE node=?2",
                (
                    serde_json::to_vec(&client.identity.member).unwrap(),
                    node.to_string(),
                ),
            )
            .unwrap();
        exchange(&mut client, None);
        let nodes = authority.registry_nodes().unwrap();
        assert!(!nodes[0].schedulable);
        assert_eq!(nodes[0].fresh_links, 0);
        authority.revoke(node).unwrap();
        exchange(&mut client, None);
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Revoked);
        let trust = authority.trust().unwrap();
        // An anonymous TLS client can use enrollment, but cannot read registry records.
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        thread::scope(|s| {
            let reader = authority.enrollment_reader().unwrap();
            let task = s.spawn(|| {
                reader.registry(socket.accept().unwrap().0, Instant::now() + EXCHANGE_TIME)
            });
            let mut wire = transport::client(
                TcpStream::connect(socket.local_addr().unwrap()).unwrap(),
                &trust,
                &authority.identity.member,
                None,
                ALPN,
            )
            .unwrap();
            let _ = send(&mut wire, &request(authority.registry_epoch().unwrap()));
            assert!(task.join().unwrap().is_err());
        });
    }
    /// The machine that asks at `listener`. One that hangs up without a word is none, and none is
    /// waited for without an end.
    fn asks_at(listener: &PeerListener) -> crate::IncomingPeer {
        let until = Instant::now() + Duration::from_secs(10);
        loop {
            if let Some(peer) = listener.try_accept().unwrap() {
                return peer;
            }
            assert!(Instant::now() < until, "no machine asked here within 10 s");
            thread::sleep(Duration::from_millis(20));
        }
    }
    /// A machine says where it is with its heartbeat, and may say it anew; a word that no machine
    /// of a cluster can mean counts as none.
    #[test]
    fn a_machine_says_where_it_is_and_only_a_private_address_counts() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "moving-worker");
        let at = "127.0.0.1:9741".parse().unwrap();
        authority
            .invite(&files, "moving", at, Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "moving").unwrap();
        let device = path.parent().unwrap().join("device");
        let mut client = RegistryClient::open(&device, worker, invite).unwrap();
        authority.start_registry().unwrap();
        // (one address is admitted so often a second at a listener, so each time has its own)
        let mut says = |ip: Option<&str>| {
            let listener =
                PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default())
                    .unwrap();
            let route = listener.local_addr().unwrap();
            client.configure_routes(vec![route], None).unwrap();
            client.stands_at(ip.map(|ip| ip.parse().unwrap()));
            thread::scope(|s| {
                let reader = authority.enrollment_reader().unwrap();
                s.spawn(|| match asks_at(&listener).registry(reader) {
                    Ok(RegistryRequest::Heartbeat(pending)) => pending.respond().unwrap(),
                    _ => panic!("no heartbeat"),
                });
                client.heartbeat(None).unwrap();
            });
            let at = authority.registry_nodes().unwrap()[0].at;
            at.map(|ip| ip.to_string())
        };
        assert_eq!(says(None), None);
        assert_eq!(says(Some("192.168.1.7")).as_deref(), Some("192.168.1.7"));
        assert_eq!(says(Some("fd00::7")).as_deref(), Some("fd00::7"));
        for no_place in ["8.8.8.8", "0.0.0.0", "224.0.0.1", "2001:db8::1", "fe80::1"] {
            assert_eq!(says(Some(no_place)), None, "{no_place}");
        }
        assert_eq!(says(Some("10.0.0.7")).as_deref(), Some("10.0.0.7"));
        assert_eq!(says(None), None);
    }
    /// A machine that looks for its cluster at another address goes to the coordinator it enrolled
    /// with and to no other: not to another cluster's, nor to anything that says nothing.
    #[test]
    fn only_the_coordinator_a_machine_enrolled_with_answers_at_another_address() {
        let (_temp, _path, mut authority, files) = setup();
        let (_other_temp, _other_path, other, _) = setup();
        let own = enrolled(&mut authority, &files, Role::Worker, "bootstrap.json");
        own.save(&files, "identity.json").unwrap();
        authority.start_registry().unwrap();
        let listen = || {
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap()
        };
        let asked = |authority: &Authority| {
            let (listener, reader) = (listen(), authority.enrollment_reader().unwrap());
            let at = listener.local_addr().unwrap();
            thread::scope(|scope| {
                // (whoever answers there reads what a machine would have sent it)
                scope.spawn(move || asks_at(&listener).registry(reader).err());
                coordinator_answers(&files, at)
            })
        };
        assert!(asked(&authority));
        assert!(!asked(&other));
        let mute = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(!coordinator_answers(&files, mute.local_addr().unwrap()));
        assert!(!coordinator_answers(
            &files,
            "8.8.8.8:9741".parse().unwrap()
        ));
    }
    #[test]
    fn explicit_routes_fall_back_without_trusting_another_coordinator() {
        let (_temp, path, mut authority, files) = setup();
        let (_other_temp, _other_path, other, _) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "route-worker");
        let good =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        let bad =
            PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap();
        authority
            .invite(&files, "routes", good.local_addr().unwrap(), Role::Worker)
            .unwrap();
        let invite = Invitation::load(&files, "routes").unwrap();
        let mut client =
            RegistryClient::open(&path.parent().unwrap().join("device"), worker, invite).unwrap();
        let addresses = vec![bad.local_addr().unwrap(), good.local_addr().unwrap()];
        client
            .configure_routes(addresses.clone(), Some("127.0.0.1:0".parse().unwrap()))
            .unwrap();
        authority.start_registry().unwrap();
        thread::scope(|scope| {
            let reader = other.enrollment_reader().unwrap();
            let task = scope.spawn(|| bad.accept().unwrap().registry(reader));
            assert!(client.heartbeat(None).is_err());
            assert!(task.join().unwrap().is_err());
        });
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Offline);
        assert!(!client.fence.topology().unwrap()[0].authenticated);
        for _ in 0..2 {
            thread::scope(|scope| {
                let reader = authority.enrollment_reader().unwrap();
                let task = scope.spawn(|| match good.accept().unwrap().registry(reader).unwrap() {
                    RegistryRequest::Heartbeat(p) => p.respond().unwrap(),
                    _ => panic!("wrong protocol"),
                });
                crate::network::INTERFACE_LOOKUP_ALLOWED.with(|allowed| allowed.set(false));
                let heartbeat = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    client.heartbeat(None)
                }));
                crate::network::INTERFACE_LOOKUP_ALLOWED.with(|allowed| allowed.set(true));
                task.join().unwrap();
                heartbeat
                    .expect("heartbeat must not enumerate interfaces")
                    .unwrap();
            });
        }
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Online);
        let routes = client
            .fence
            .topology_using(|address| {
                assert!(
                    client.fence.0.try_lock().is_ok(),
                    "interface lookup held the registry fence"
                );
                crate::network::selected_interface(address)
            })
            .unwrap();
        assert!(!routes[0].authenticated);
        assert!(routes[1].authenticated);
        assert_eq!(routes[1].destination, addresses[1]);
        assert_eq!(routes[1].local_address.unwrap().ip(), addresses[1].ip());
        assert!(routes[1].selected_interface.is_some());
        client.fence.lock().unwrap().routes[1].1 =
            Some(Observed::at(Instant::now() - REGISTRY_TTL));
        assert!(!client.fence.topology().unwrap()[1].authenticated);
        assert_eq!(client.fence.topology().unwrap()[1].outcome, "expired");
        client.fence.lock().unwrap().routes[1].1 = Some(Observed::at(Instant::now()));
        let delayed = client
            .fence
            .topology_using(|_| {
                assert!(client.fence.0.try_lock().is_ok());
                thread::sleep(REGISTRY_TTL);
                None
            })
            .unwrap();
        assert!(
            !delayed[1].authenticated,
            "slow diagnostics renewed route freshness"
        );
        assert_eq!(delayed[1].outcome, "expired");
        assert!(
            client
                .configure_routes(vec!["8.8.8.8:9741".parse().unwrap()], None)
                .is_err()
        );
    }
    #[test]
    fn worker_reply_fencing_and_monotonic_deadline_cannot_be_replayed() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "fence");
        authority
            .invite(
                &files,
                "pin.json",
                "127.0.0.1:9741".parse().unwrap(),
                Role::Worker,
            )
            .unwrap();
        let invite = Invitation::load(&files, "pin.json").unwrap();
        let mut client =
            RegistryClient::open(&path.parent().unwrap().join("device"), worker, invite).unwrap();
        client.sequence = 1;
        let epoch = AuthorityEpoch {
            number: Decimal(9),
            incarnation: Uuid::new_v4(),
        };
        let reply = |epoch, reconciled, sequence| HeartbeatReply {
            version: Version,
            boot_id: client.boot_id,
            sequence: Decimal(sequence),
            epoch,
            status: NodeStatus::Online,
            reconciled,
            certificate: None,
            reenrollment_required: false,
            sample_sequence_floor: None,
            notice: None,
            copy: None,
            newest: None,
            proof: None,
            offer: None,
            orders: None,
            refused: None,
        };
        let boot_id = client.boot_id;
        let first = reply(epoch, false, 1);
        client.accept(first, Observed::at(Instant::now())).unwrap();
        let reply = |epoch, reconciled, sequence| HeartbeatReply {
            version: Version,
            boot_id,
            sequence: Decimal(sequence),
            epoch,
            status: NodeStatus::Online,
            reconciled,
            certificate: None,
            reenrollment_required: false,
            sample_sequence_floor: None,
            notice: None,
            copy: None,
            newest: None,
            proof: None,
            offer: None,
            orders: None,
            refused: None,
        };
        assert!(
            client
                .accept(
                    reply(
                        AuthorityEpoch {
                            number: Decimal(8),
                            ..epoch
                        },
                        true,
                        1
                    ),
                    Observed::at(Instant::now())
                )
                .is_err()
        );
        assert!(
            client
                .accept(
                    reply(
                        AuthorityEpoch {
                            incarnation: Uuid::new_v4(),
                            ..epoch
                        },
                        true,
                        1
                    ),
                    Observed::at(Instant::now())
                )
                .is_err()
        );
        assert!(
            client
                .accept(reply(epoch, true, 0), Observed::at(Instant::now()))
                .is_err()
        );
        assert!(
            client
                .accept(
                    reply(epoch, true, 1),
                    Observed::at(Instant::now() - EXCHANGE_TIME)
                )
                .is_err()
        );
        client
            .accept(reply(epoch, true, 1), Observed::at(Instant::now()))
            .unwrap();
        client.fence.0.lock().unwrap().observed = Some(Observed::at(Instant::now() - REGISTRY_TTL));
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Offline);
        assert_ne!(client.fence.status().unwrap().1, NodeStatus::Online);
        for wall in [
            SystemTime::now() - REGISTRY_TTL,
            SystemTime::now() + Duration::from_secs(1),
        ] {
            let at = Observed {
                monotonic: Instant::now(),
                wall,
            };
            assert!(
                !fresh(Instant::now(), at, 0),
                "suspend/clock jump cannot preserve sample freshness"
            );
            client.fence.0.lock().unwrap().observed = Some(at);
            assert_ne!(client.fence.status().unwrap().1, NodeStatus::Online);
        }
        let mut draining = reply(epoch, false, 1);
        draining.status = NodeStatus::Draining;
        client
            .accept(draining, Observed::at(Instant::now()))
            .unwrap();
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Draining);
        // A directory at the file name forces durable publication to fail on every OS.
        let fence_path = path.parent().unwrap().join("device/registry-fence.json");
        std::fs::remove_file(&fence_path).unwrap();
        std::fs::create_dir(&fence_path).unwrap();
        let newer = AuthorityEpoch {
            number: Decimal(epoch.number.0 + 1),
            incarnation: Uuid::new_v4(),
        };
        assert!(
            client
                .accept(reply(newer, false, 1), Observed::at(Instant::now()))
                .is_err()
        );
        assert_ne!(client.fence.status().unwrap().1, NodeStatus::Online);
        assert_eq!(client.saved.epoch, epoch);
        std::fs::remove_dir(&fence_path).unwrap();
        client
            .directory
            .write_atomic_durable(
                "registry-fence.json",
                &serde_json::to_vec(&client.saved).unwrap(),
            )
            .unwrap();
        client.fence.drain().unwrap();
        assert_eq!(client.fence.status().unwrap().1, NodeStatus::Draining);
        let saved: SavedFence = read_record(&client.directory, "registry-fence.json").unwrap();
        assert_eq!(saved.epoch, epoch);
        assert_eq!(saved.boot.0, 1);
    }
    #[test]
    fn malformed_reports_and_epoch_overflow_fail_closed() {
        let (_temp, path, mut authority, files) = setup();
        let worker = enrolled(&mut authority, &files, Role::Worker, "invalid");
        let epoch = authority.start_registry().unwrap();
        let mut report = sample(&worker.member, authority.identity.node());
        report.capabilities.fixture = true;
        assert!(validate_sample(&report, &worker.member).is_err());
        report.capabilities.fixture = false;
        report.links.push(report.links[0].clone());
        assert!(validate_sample(&report, &worker.member).is_err());
        report.links.pop();
        report.links[0].age_ms = 60001;
        assert!(validate_sample(&report, &worker.member).is_err());
        report.links[0].age_ms = 0;
        report.capabilities.node_id = authority.identity.node();
        assert!(validate_sample(&report, &worker.member).is_err());
        let mut beat = request(epoch);
        beat.boot_id = Uuid::nil();
        let mut state = authority.access.lock().unwrap();
        let crate::authorization::State {
            database, registry, ..
        } = &mut *state;
        assert!(
            registry
                .as_mut()
                .unwrap()
                .heartbeat(database, &worker.member, &beat, Instant::now())
                .is_err()
        );
        database
            .execute(
                "UPDATE settings SET value=?1 WHERE name='registry_epoch'",
                [serde_json::to_string(&AuthorityEpoch {
                    number: Decimal(u64::MAX),
                    ..epoch
                })
                .unwrap()],
            )
            .unwrap();
        drop(state);
        drop(authority);
        assert!(Authority::open(&path).unwrap().start_registry().is_err());
    }
}
