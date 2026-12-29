//! Standby coordinators (#582): machines of the cluster that hold a copy of the coordinator's
//! authority. One of them goes on as the coordinator once most of the machines no longer hear it.
//!
//! What keeps two coordinators apart is not who believes itself one. Each machine takes work from
//! the highest epoch it has heard and refuses a lower one from then on, a takeover's epoch is
//! above any that a coordinator before it can reach by starting again (`votes`), and a coordinator
//! that has a standby places work only while most of the machines answer it.
use crate::authorization::{Scope, State};
use crate::enrollment::{
    Identity, Member, SavedAuthority, SavedIdentity, create_record, open_database, read_record,
};
use crate::registry::{AuthorityEpoch, Notice, REGISTRY_TTL};
use crate::votes::{Edition, Key, MOST_HOLDERS, SILENT, Waiting, counts, follow, most};
use crate::{Authority, Error, PrivateDir, Result, Role, transport};
use rcgen::KeyPair;
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use starlings_protocol::{Decimal, NodeId, Version};
use std::{collections::BTreeMap, path::Path, time::Instant};
use uuid::Uuid;

/// The largest copy: 64 members' certificates, twice each while they are renewed, are under it.
pub(crate) const MOST: usize = 1 << 20;
const TEXT: &str = "standby-text.json";
/// The largest text of `Authority::keep_models`.
const MOST_MODELS: usize = 64 << 10;

/// The coordinator as a standby holds it: its keys, its members and what each may do, its epoch
/// and its notice. Secret, as the coordinator's own files are: no `Debug`.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Copy {
    version: Version,
    ca: Vec<u8>,
    key: Vec<u8>,
    coordinator: SavedIdentity,
    /// Whom this copy is for, and all that hold one with it: each has its place for good.
    standby: NodeId,
    holders: Vec<NodeId>,
    edition: Edition,
    epoch: AuthorityEpoch,
    members: Vec<Member>,
    revoked: Vec<NodeId>,
    grants: Vec<(NodeId, Vec<Scope>)>,
    tokens: Vec<Token>,
    previous: Vec<(Member, i64)>,
    boots: Vec<(NodeId, Decimal, Uuid)>,
    notice: Option<Notice>,
    /// What the operator's program keeps for the machine that goes on (`Authority::keep_text`).
    text: Option<String>,
    /// The models the operator asked for (`Authority::keep_models`).
    #[serde(default)]
    models: Option<String>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Token {
    hash: String,
    node: NodeId,
    scopes: Vec<Scope>,
    expires: i64,
}
impl Copy {
    /// Copies larger than one record are read here: strict fields, bounded length.
    pub fn read(bytes: &[u8]) -> Result<Self> {
        if bytes.len() > MOST {
            return Err(Error::Capacity);
        }
        let copy: Self = serde_json::from_slice(bytes)?;
        let cluster = copy.coordinator.member.cluster;
        let known = |node: &NodeId| copy.members.iter().any(|m| m.node == *node);
        if copy.coordinator.member.role != Role::Coordinator
            || copy.members.len() > 64
            || copy.members.iter().any(|m| m.cluster != cluster)
            || !copy.members.iter().any(|m| {
                m.node == copy.coordinator.member.node
                    && m.certificate == copy.coordinator.member.certificate
            })
            || !copy
                .members
                .iter()
                .any(|m| m.node == copy.standby && m.role == Role::Worker)
            || !copy.holders.contains(&copy.standby)
            || copy.holders.len() > MOST_HOLDERS
            || !copy.holders.iter().all(known)
            || !distinct(&copy.holders)
            || !copy.boots.iter().all(|(node, _, _)| known(node))
            || copy.epoch.number.0 == 0
            || copy.epoch.incarnation.is_nil()
            || copy.models.as_ref().is_some_and(|m| m.len() > MOST_MODELS)
        {
            return Err(Error::Invalid);
        }
        Ok(copy)
    }
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }
    fn identity(&self) -> Result<Identity> {
        let key = KeyPair::try_from(self.coordinator.key.clone())?;
        transport::verify_issued_at_creation(&self.coordinator.member, &self.ca, &key)?;
        Ok(Identity {
            member: self.coordinator.member.clone(),
            key,
        })
    }
    /// The rows of this copy in place of those of `database`. The epoch and the boots are the
    /// coordinator's: a takeover goes on from them.
    fn put(&self, database: &Connection, identity: &str) -> Result<()> {
        database.execute_batch(
            "DELETE FROM registry_boots; DELETE FROM previous; DELETE FROM tokens;
             DELETE FROM grants; DELETE FROM revoked; DELETE FROM members;
             DELETE FROM invitations;",
        )?;
        for member in &self.members {
            database.execute(
                "INSERT INTO members VALUES (?1,?2)",
                (member.node.to_string(), serde_json::to_vec(member)?),
            )?;
        }
        for node in &self.revoked {
            database.execute("INSERT INTO revoked VALUES (?1)", [node.to_string()])?;
        }
        for (node, scopes) in &self.grants {
            database.execute(
                "INSERT INTO grants VALUES (?1,?2)",
                (node.to_string(), serde_json::to_vec(scopes)?),
            )?;
        }
        for token in &self.tokens {
            database.execute(
                "INSERT INTO tokens VALUES (?1,?2,?3,?4)",
                (
                    &token.hash,
                    token.node.to_string(),
                    serde_json::to_vec(&token.scopes)?,
                    token.expires,
                ),
            )?;
        }
        for (member, expires) in &self.previous {
            database.execute(
                "INSERT INTO previous VALUES (?1,?2,?3)",
                (
                    member.node.to_string(),
                    serde_json::to_vec(member)?,
                    expires,
                ),
            )?;
        }
        for (node, counter, incarnation) in &self.boots {
            database.execute(
                "INSERT INTO registry_boots VALUES (?1,?2,?3,'0')",
                (
                    node.to_string(),
                    counter.0.to_string(),
                    incarnation.to_string(),
                ),
            )?;
        }
        for (name, value) in [
            ("coordinator", identity.to_owned()),
            ("here", self.standby.to_string()),
            ("holders", serde_json::to_string(&self.holders)?),
            ("edition", serde_json::to_string(&(self.edition, ""))?),
            ("registry_epoch", serde_json::to_string(&self.epoch)?),
        ] {
            set(database, name, &value)?;
        }
        match &self.models {
            Some(models) => set(database, "models", models),
            None => Ok(database
                .execute("DELETE FROM settings WHERE name='models'", [])
                .map(drop)?),
        }
    }
}

/// When each machine last asked this coordinator, which has a standby, and when most of them last
/// had.
pub(crate) struct Asked {
    machines: BTreeMap<NodeId, Instant>,
    most: Instant,
}
impl Default for Asked {
    fn default() -> Self {
        Self {
            machines: BTreeMap::new(),
            most: Instant::now(),
        }
    }
}
impl Asked {
    /// `node`, one of `all`, asks at `now`: whether it is answered. It is not where most of the
    /// machines have not asked for `SILENT`; it asks the others of the `holders` next, then here
    /// again, so that it counts here.
    pub(crate) fn by(
        &mut self,
        node: NodeId,
        (all, holders): (usize, usize),
        now: Instant,
    ) -> bool {
        self.machines.insert(node, now);
        self.machines
            .retain(|_, at| now.saturating_duration_since(*at) < counts(holders));
        if most(self.machines.len(), all) {
            self.most = now;
        }
        now.saturating_duration_since(self.most) < SILENT
    }
}
fn setting(database: &Connection, name: &str) -> Result<Option<String>> {
    Ok(database
        .query_row("SELECT value FROM settings WHERE name=?1", [name], |r| {
            r.get(0)
        })
        .optional()?)
}
fn node_in(database: &Connection, name: &str) -> Result<Option<NodeId>> {
    setting(database, name)?
        .map(|node| node.parse().map_err(|_| Error::Storage))
        .transpose()
}
fn distinct(nodes: &[NodeId]) -> bool {
    (1..nodes.len()).all(|k| !nodes[..k].contains(&nodes[k]))
}
/// The workers whose machines hold what the coordinator is, with its own: none where the operator
/// named no standby. The places are for good, a new one comes last.
pub(crate) fn holders(database: &Connection) -> Result<Vec<NodeId>> {
    if let Some(holders) = setting(database, "holders")? {
        return crate::decode(holders.as_bytes());
    }
    // (as 0.43 kept its one standby)
    let standby = node_in(database, "standby")?;
    Ok(match (here(database)?, standby) {
        (Some(here), Some(standby)) if here != standby => vec![here, standby],
        _ => Vec::new(),
    })
}
/// The worker on this coordinator's own machine, as the operator's program named it.
pub(crate) fn here(database: &Connection) -> Result<Option<NodeId>> {
    node_in(database, "here")
}
/// Which edition of the coordinator this is, and the digest of what is in it.
pub(crate) fn edition(database: &Connection) -> Result<(Edition, String)> {
    Ok(setting(database, "edition")?
        .map(|saved| crate::decode(saved.as_bytes()))
        .transpose()?
        .unwrap_or_default())
}
fn set(database: &Connection, name: &str, value: &str) -> Result<()> {
    database.execute(
        "INSERT INTO settings VALUES (?1,?2) ON CONFLICT(name) DO UPDATE SET value=excluded.value",
        (name, value),
    )?;
    Ok(())
}
/// This profile's own place among those that hold a copy, and how many do.
pub(crate) fn seat(database: &Connection) -> Result<(usize, usize)> {
    let (here, holders) = (here(database)?, holders(database)?);
    let seat = holders.iter().position(|n| Some(*n) == here);
    // (a standby of 0.43's knows neither, until it holds its next copy: it was the only one)
    Ok(seat.map_or((1, 2), |seat| (seat, holders.len())))
}
/// The key of the numbers' proofs (`votes`): whoever holds a copy has the same.
pub(crate) fn key(directory: &PrivateDir) -> Result<Key> {
    let authority: SavedAuthority = read_record(directory, "authority.json")?;
    Key::of(&authority.key)
}
pub(crate) fn waiting(database: &Connection, key: &Key) -> Result<Waiting> {
    let (seat, holders) = seat(database)?;
    let mut waiting = Waiting::new(seat, holders, key.clone())?;
    // (a number it went on at is used, whoever followed it)
    if let Some(number) = setting(database, "went_on")? {
        waiting.number(number.parse().map_err(|_| Error::Storage)?)?;
    }
    Ok(waiting)
}
/// The machines that take work: enrolled workers, none revoked.
pub(crate) fn machines(database: &Connection) -> Result<Vec<NodeId>> {
    let mut query = database.prepare_cached(
        "SELECT record FROM members WHERE NOT EXISTS(SELECT 1 FROM revoked WHERE revoked.node=members.node)",
    )?;
    let mut machines = Vec::new();
    for row in query.query_map([], |r| r.get::<_, Vec<u8>>(0))? {
        let member: Member = crate::decode(&row?)?;
        if member.role == Role::Worker {
            machines.push(member.node);
        }
    }
    Ok(machines)
}

impl State {
    /// Whether `node`'s machine is given what this coordinator is.
    pub(crate) fn gives(&self, node: NodeId) -> Result<bool> {
        let registry = self.registry.as_ref().ok_or(Error::Denied)?;
        Ok(registry.waiting.is_none()
            && registry.alone.is_none()
            && registry.holders.contains(&node)
            && here(&self.database)? != Some(node))
    }
    /// This coordinator as `standby` is to hold it (`Copy`). It is a new edition where anything
    /// is another than the last time but what each start of a machine changes.
    pub(crate) fn copy(&mut self, standby: NodeId) -> Result<Vec<u8>> {
        let State {
            database,
            registry,
            directory,
            ..
        } = self;
        let registry = registry.as_mut().ok_or(Error::Denied)?;
        let authority: SavedAuthority = read_record(directory, "authority.json")?;
        let identity = setting(database, "coordinator")?.unwrap_or("coordinator.json".into());
        let node = |text: String| text.parse::<NodeId>().map_err(|_| Error::Storage);
        let rows = |sql: &str| -> Result<Vec<Vec<u8>>> {
            let mut query = database.prepare(sql)?;
            let rows = query.query_map([], |r| r.get(0))?;
            Ok(rows.collect::<std::result::Result<_, _>>()?)
        };
        let members = rows("SELECT record FROM members ORDER BY node")?
            .iter()
            .map(|r| crate::decode(r))
            .collect::<Result<_>>()?;
        let mut query = database.prepare("SELECT node FROM revoked ORDER BY node")?;
        let revoked = query
            .query_map([], |r| r.get(0))?
            .map(|r| node(r?))
            .collect::<Result<_>>()?;
        let mut query = database.prepare("SELECT node,scopes FROM grants ORDER BY node")?;
        let grants = query
            .query_map([], |r| Ok((r.get(0)?, r.get::<_, Vec<u8>>(1)?)))?
            .map(|r| {
                let (n, scopes) = r?;
                Ok((node(n)?, crate::decode(&scopes)?))
            })
            .collect::<Result<_>>()?;
        let mut query = database.prepare(
            "SELECT hash,node,scopes,expires FROM tokens WHERE expires>unixepoch() ORDER BY hash",
        )?;
        let tokens = query
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get::<_, Vec<u8>>(2)?,
                    r.get::<_, i64>(3)?,
                ))
            })?
            .map(|r| {
                let (hash, n, scopes, expires) = r?;
                Ok(Token {
                    hash,
                    node: node(n)?,
                    scopes: crate::decode(&scopes)?,
                    expires,
                })
            })
            .collect::<Result<_>>()?;
        let mut query = database.prepare(
            "SELECT record,expires FROM previous WHERE expires>unixepoch() ORDER BY node",
        )?;
        let previous = query
            .query_map([], |r| Ok((r.get::<_, Vec<u8>>(0)?, r.get::<_, i64>(1)?)))?
            .map(|r| {
                let (member, expires) = r?;
                Ok((crate::decode(&member)?, expires))
            })
            .collect::<Result<_>>()?;
        let mut query = database
            .prepare("SELECT node,counter,incarnation FROM registry_boots ORDER BY node")?;
        let boots = query
            .query_map([], |r| {
                Ok((r.get(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            })?
            .map(|r| {
                let (n, counter, incarnation) = r?;
                Ok((
                    node(n)?,
                    Decimal(counter.parse().map_err(|_| Error::Storage)?),
                    incarnation.parse().map_err(|_| Error::Storage)?,
                ))
            })
            .collect::<Result<_>>()?;
        let coordinator: SavedIdentity = read_record(directory, &identity)?;
        let mut copy = Copy {
            version: Version,
            ca: authority.ca,
            key: authority.key,
            standby: coordinator.member.node,
            coordinator,
            holders: registry.holders.clone(),
            edition: Edition::default(),
            epoch: AuthorityEpoch::initial(),
            members,
            revoked,
            grants,
            tokens,
            previous,
            boots: Vec::new(),
            notice: registry.notice.clone(),
            text: match directory.open_file(TEXT) {
                Ok(_) => Some(read_record(directory, TEXT)?),
                Err(private_fs::Error::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(error) => return Err(error.into()),
            },
            models: setting(database, "models")?,
        };
        let (mut last, digest) = edition(database)?;
        let now = crate::hash(&serde_json::to_vec(&copy)?);
        if digest != now {
            last.change.0 = last.change.0.checked_add(1).ok_or(Error::Capacity)?;
            set(database, "edition", &serde_json::to_string(&(last, now))?)?;
        }
        registry.edition = last;
        (copy.edition, copy.standby) = (last, standby);
        (copy.epoch, copy.boots) = (registry.epoch, boots);
        let bytes = serde_json::to_vec(&copy)?;
        if bytes.len() > MOST {
            return Err(Error::Capacity);
        }
        Ok(bytes)
    }
}

/// What this coordinator is now (#582).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Standing {
    /// It places work (while most machines answer it, where it has a standby).
    Acting,
    /// It holds a copy, and waits.
    Waiting,
    /// A machine has named a later epoch than its own: another coordinator went on.
    Superseded,
}

/// What a node's machine does for the cluster beside its work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Duty {
    Coordinator,
    Standby,
}

impl Authority {
    /// The workers `nodes` are to hold a copy of this coordinator from now on: each of their
    /// heartbeats that asks for one is given it where it changed. They can do then all that this
    /// machine can, so naming them is the operator's to do, and one that was named stays one.
    /// `here` is the worker on this machine.
    pub fn name_standbys(&self, here: NodeId, nodes: &[NodeId]) -> Result<()> {
        let mut state = self.access.lock()?;
        if nodes.is_empty() || nodes.contains(&here) {
            return Err(Error::Denied);
        }
        let mut holders = holders(&state.database)?;
        for worker in std::iter::once(here).chain(nodes.iter().copied()) {
            let member = state.member(worker)?;
            state.credential(&member)?;
            if member.role != Role::Worker {
                return Err(Error::Denied);
            }
            if !holders.contains(&worker) {
                holders.push(worker);
            }
        }
        if holders.len() > MOST_HOLDERS {
            return Err(Error::Capacity);
        }
        // (a standby that waits names none: it is one)
        if state.registry.as_ref().is_some_and(|r| r.waiting.is_some()) {
            return Err(Error::Denied);
        }
        set(&state.database, "here", &here.to_string())?;
        set(
            &state.database,
            "holders",
            &serde_json::to_string(&holders)?,
        )?;
        if let Some(registry) = &mut state.registry {
            registry.holders = holders;
        }
        state.count_machines()
    }
    /// The models that this cluster's operator asked for, as the program keeps them: written with
    /// what the coordinator is, and given with its copy.
    pub fn keep_models(&self, models: &str) -> Result<()> {
        if models.len() > MOST_MODELS {
            return Err(Error::Capacity);
        }
        set(&self.access.lock()?.database, "models", models)
    }
    pub fn models(&self) -> Result<Option<String>> {
        setting(&self.access.lock()?.database, "models")
    }
    /// Words for the machine that goes on, given with the copy.
    pub fn keep_text(&self, text: &str) -> Result<()> {
        let bytes = serde_json::to_vec(text)?;
        if bytes.len() > crate::MAX_RECORD {
            return Err(Error::Capacity);
        }
        let state = self.access.lock()?;
        Ok(state.directory.write_atomic_durable(TEXT, &bytes)?)
    }
    /// A profile made of `copy` in the new directory `path`, as `create` makes one of its own.
    pub fn create_from(path: &Path, copy: &Copy) -> Result<Self> {
        let identity = copy.identity()?;
        let directory = PrivateDir::ensure(path)?;
        directory.create("enrollment.sqlite")?.sync_all()?;
        create_record(
            &directory,
            "authority.json",
            &SavedAuthority {
                version: Version,
                ca: copy.ca.clone(),
                key: copy.key.clone(),
            },
        )?;
        identity.save(&directory, "coordinator.json")?;
        let database = open_database(path, &directory)?;
        let transaction = database.unchecked_transaction()?;
        transaction.execute_batch(crate::enrollment::SCHEMA)?;
        transaction.execute_batch(crate::authorization::SCHEMA)?;
        transaction.execute_batch(crate::registry::SCHEMA)?;
        copy.put(&transaction, "coordinator.json")?;
        transaction.commit()?;
        drop(database);
        create_record(&directory, "ready.json", &Version)?;
        let authority = Self::open(path)?;
        authority.keep(copy)?;
        Ok(authority)
    }
    fn keep(&self, copy: &Copy) -> Result<()> {
        if let Some(notice) = &copy.notice {
            notice.save(&self.directory)?;
        }
        copy.text.as_deref().map_or(Ok(()), |t| self.keep_text(t))
    }
    /// This profile stands by from now on: it authenticates the cluster's machines and hears
    /// their words, and places nothing before `take_over`.
    pub fn stand_by(&self) -> Result<()> {
        let mut state = self.access.lock()?;
        if state.registry.is_some() {
            return Err(Error::Denied);
        }
        let key = key(&state.directory)?;
        let registry = crate::registry::Registry::waiting(&state.database, &state.directory, key)?;
        state.registry = Some(registry);
        state.count_machines()
    }
    /// `copy` in place of what this waiting profile holds.
    pub fn hold(&mut self, copy: &Copy) -> Result<()> {
        let identity = copy.identity()?;
        if copy.ca != self.trust()?.ca
            || identity.node() != self.identity.node()
            || identity.cluster() != self.identity.cluster()
        {
            return Err(Error::Denied);
        }
        {
            let mut state = self.access.lock()?;
            let held = state.registry.as_ref().filter(|r| r.waiting.is_some());
            if copy.edition < held.ok_or(Error::Denied)?.edition {
                return Err(Error::Replay);
            }
            let current = setting(&state.database, "coordinator")?;
            let mut file = current.unwrap_or("coordinator.json".into());
            if identity.member.certificate != self.identity.member.certificate {
                file = format!(
                    "coordinator-{}.json",
                    crate::hash(&identity.member.certificate)
                );
                identity.replace_file(&self.directory, &file)?;
            }
            let transaction = state.database.unchecked_transaction()?;
            copy.put(&transaction, &file)?;
            transaction.commit()?;
            let (seat, holders) = seat(&state.database)?;
            let registry = state.registry.as_mut().ok_or(Error::Denied)?;
            let waiting = registry.waiting.as_mut().ok_or(Error::Denied)?;
            waiting.among(seat, holders)?;
            registry.epoch = copy.epoch;
            registry.notice = copy.notice.clone();
            registry.holders = copy.holders.clone();
            registry.edition = copy.edition;
            state.count_machines()?;
            state.reconcile()?;
        }
        self.identity = identity;
        self.keep(copy)
    }
    /// Goes on as the coordinator where most of the machines, which have not heard it for
    /// `SILENT`, gave this one their word (`votes`); None where they have not. A standby that
    /// reaches only some of the machines stays one.
    pub fn take_over(&self) -> Result<Option<AuthorityEpoch>> {
        self.take_over_at(Instant::now())
    }
    pub(crate) fn take_over_at(&self, now: Instant) -> Result<Option<AuthorityEpoch>> {
        let mut state = self.access.lock()?;
        state.count_machines()?;
        let State {
            database, registry, ..
        } = &mut *state;
        let registry = registry.as_mut().ok_or(Error::Denied)?;
        let Some(waiting) = &registry.waiting else {
            return Err(Error::Denied);
        };
        let Some(number) = waiting
            .goes_on(registry.machines, now)
            .filter(|number| *number > registry.epoch.number.0)
        else {
            return Ok(None);
        };
        let epoch = AuthorityEpoch {
            number: Decimal(number),
            incarnation: Uuid::new_v4(),
        };
        let transaction = database.unchecked_transaction()?;
        set(&transaction, "went_on", &number.to_string())?;
        let now_at = serde_json::to_string(&epoch)?;
        set(&transaction, "registry_epoch", &now_at)?;
        transaction.commit()?;
        registry.alone = Some((now, registry.epoch));
        registry.epoch = epoch;
        registry.waiting = None;
        registry.asked = Asked::default();
        Ok(Some(epoch))
    }
    /// Whether most of the machines follow this one, a standby that went on: Some(true) then,
    /// and only then is it the cluster's to plan and to change. Some(false): they did not in
    /// time, the one before it is heard again or another went on, and it stands by as before.
    pub fn followed(&self) -> Result<Option<bool>> {
        self.followed_at(Instant::now())
    }
    pub(crate) fn followed_at(&self, now: Instant) -> Result<Option<bool>> {
        let mut state = self.access.lock()?;
        let State {
            database, registry, ..
        } = &mut *state;
        let registry = registry.as_mut().ok_or(Error::Denied)?;
        let Some((since, before)) = registry.alone else {
            return Ok(Some(registry.waiting.is_none()));
        };
        if registry.places(now) {
            // (its editions are above all of the coordinators before it)
            let edition = Edition {
                epoch: registry.epoch.number,
                change: Decimal(0),
            };
            set(database, "edition", &serde_json::to_string(&(edition, ""))?)?;
            (registry.edition, registry.confirmed) = (edition, Edition::default());
            registry.alone = None;
            return Ok(Some(true));
        }
        if !registry.superseded
            && now.saturating_duration_since(since) < follow(registry.holders.len())
        {
            return Ok(None);
        }
        set(database, "registry_epoch", &serde_json::to_string(&before)?)?;
        registry.waiting = Some(waiting(database, &registry.key)?);
        (registry.epoch, registry.alone, registry.superseded) = (before, None, false);
        Ok(Some(false))
    }
    /// What this coordinator is now, its standbys where it has any, and whether it may place work.
    pub fn standing(&self) -> Result<(Standing, Vec<NodeId>, bool)> {
        let state = self.access.lock()?;
        let registry = state.registry.as_ref().ok_or(Error::Denied)?;
        let standing = if registry.waiting.is_some() {
            Standing::Waiting
        } else if registry.superseded {
            Standing::Superseded
        } else {
            Standing::Acting
        };
        let here = here(&state.database)?;
        let standbys = registry.holders.iter().copied();
        let standbys = standbys.filter(|n| Some(*n) != here).collect();
        Ok((standing, standbys, registry.places(Instant::now())))
    }
}

const _: () = assert!(SILENT.as_secs() > REGISTRY_TTL.as_secs());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::enrollment::tests::{enrolled, setup};
    use crate::{
        Action, Invitation, ListenerBudget, NodeStatus, PeerListener, RegistryClient,
        RegistryRequest,
    };
    use std::{thread, time::Duration};

    /// One heartbeat of `client` to `authority`, over loopback TLS.
    fn ask(client: &mut RegistryClient, authority: &Authority) -> Result<()> {
        let listener = bind();
        client
            .configure_routes(vec![listener.local_addr().unwrap()], None)
            .unwrap();
        ask_at(client, &listener, authority)
    }
    fn bind() -> PeerListener {
        PeerListener::bind("127.0.0.1:0".parse().unwrap(), ListenerBudget::default()).unwrap()
    }
    fn ask_at(
        client: &mut RegistryClient,
        listener: &PeerListener,
        authority: &Authority,
    ) -> Result<()> {
        thread::scope(|s| {
            let reader = authority.enrollment_reader().unwrap();
            let server = s.spawn(|| {
                let Ok(RegistryRequest::Heartbeat(pending)) =
                    listener.accept().unwrap().registry(reader)
                else {
                    panic!("not a heartbeat");
                };
                let _ = pending.refresh(authority).and_then(|p| p.respond());
            });
            let asked = client.heartbeat(None);
            server.join().unwrap();
            asked
        })
    }
    fn online(client: &RegistryClient) -> bool {
        client.fence().status().unwrap().1 == NodeStatus::Online
    }
    fn places(authority: &Authority) -> bool {
        let state = authority.access.lock().unwrap();
        state.registry.as_ref().unwrap().places(Instant::now())
    }
    struct Cluster {
        _temp: tempfile::TempDir,
        root: std::path::PathBuf,
        authority: Authority,
        machines: Vec<RegistryClient>,
        nodes: Vec<NodeId>,
        client: NodeId,
        epoch: AuthorityEpoch,
    }
    /// Three machines, each online at the coordinator, the second its standby.
    fn cluster() -> Cluster {
        let (temp, path, mut authority, files) = setup();
        let root = path.parent().unwrap().to_owned();
        let (mut machines, mut nodes) = (Vec::new(), Vec::new());
        for k in 0..3 {
            let worker = enrolled(&mut authority, &files, Role::Worker, &format!("machine{k}"));
            nodes.push(worker.node());
            let pin = format!("pin{k}");
            authority
                .invite(
                    &files,
                    &pin,
                    "127.0.0.1:9741".parse().unwrap(),
                    Role::Worker,
                )
                .unwrap();
            let own = root.join(format!("worker{k}"));
            PrivateDir::ensure(&own).unwrap();
            let invitation = Invitation::load(&files, &pin).unwrap();
            machines.push(RegistryClient::open(&own, worker, invitation).unwrap());
        }
        let client = enrolled(&mut authority, &files, Role::Controller, "client").node();
        let epoch = authority.start_registry().unwrap();
        for machine in &mut machines {
            ask(machine, &authority).unwrap();
            ask(machine, &authority).unwrap();
            assert!(online(machine));
        }
        assert!(places(&authority), "no standby: nothing to count");
        authority.name_standbys(nodes[0], &nodes[1..2]).unwrap();
        Cluster {
            _temp: temp,
            root,
            authority,
            machines,
            nodes,
            client,
            epoch,
        }
    }
    fn copy_of(cluster: &mut Cluster, held: &str) -> Option<Vec<u8>> {
        cluster.machines[1].ask_copy(held.into());
        ask(&mut cluster.machines[1], &cluster.authority).unwrap();
        cluster.machines[1].take_copy()
    }

    /// The standby alone is given the coordinator, once and again where it changed; the profile
    /// made of it knows the same members and client tokens, and takes a later copy in place.
    #[test]
    fn the_standby_holds_the_coordinator_as_it_is_now() {
        let mut c = cluster();
        let model = starlings_protocol::byte_digest(b"model");
        let infer = Scope {
            model,
            action: Action::Infer,
        };
        let scopes = std::slice::from_ref(&infer);
        c.authority.set_permissions(c.client, scopes).unwrap();
        let token = c
            .authority
            .issue_client_token(c.client, scopes, 600)
            .unwrap();
        let notice = Notice {
            revision: Decimal(4),
            text: "plan".into(),
        };
        c.authority.publish_notice(notice.clone()).unwrap();
        c.authority.keep_text("the machines' addresses").unwrap();
        assert_eq!(c.authority.models(), Ok(None));
        c.authority.keep_models("two of them").unwrap();
        let long = "m".repeat(MOST_MODELS + 1);
        assert_eq!(c.authority.keep_models(&long), Err(Error::Capacity));
        assert_eq!(
            c.authority.name_standbys(c.nodes[0], &[c.client]),
            Err(Error::Denied)
        );

        c.machines[0].ask_copy(String::new());
        ask(&mut c.machines[0], &c.authority).unwrap();
        assert!(c.machines[0].take_copy().is_none(), "it is not the standby");
        let bytes = copy_of(&mut c, "").unwrap();
        assert!(copy_of(&mut c, &crate::hash(&bytes)).is_none(), "the same");
        let copy = Copy::read(&bytes).unwrap();
        assert_eq!(copy.text(), Some("the machines' addresses"));

        let mut standby = Authority::create_from(&c.root.join("standby"), &copy).unwrap();
        assert_eq!(standby.hold(&copy), Err(Error::Denied), "not waiting yet");
        standby.stand_by().unwrap();
        assert_eq!(
            standby.standing().map(|(s, nodes, _)| (s, nodes)).unwrap(),
            (Standing::Waiting, vec![c.nodes[0]])
        );
        assert_eq!(standby.identity().node(), c.authority.identity().node());
        assert_eq!(standby.with_client_access(&token, &infer, || 7), Ok(7));
        assert_eq!(standby.models().unwrap().as_deref(), Some("two of them"));
        assert_eq!(standby.registry_epoch().unwrap(), c.epoch);
        assert!(!places(&standby));

        // a model that was stopped, and a client's key that is for every model since
        c.authority.keep_models("one of them").unwrap();
        c.authority.widen_client_token(&token).unwrap();
        // a machine revoked, and the coordinator's own certificate renewed
        let certificate = |a: &Authority| a.identity().member.certificate.clone();
        c.authority.revoke(c.nodes[2]).unwrap();
        let mut old = crate::enrollment::certificate_params(&c.authority.identity.member).unwrap();
        old.not_after = time::OffsetDateTime::now_utc() + time::Duration::hours(1);
        let aged = old.signed_by(&c.authority.identity.key, &c.authority.issuer);
        c.authority.identity.member.certificate = aged.unwrap().der().to_vec();
        let state = c.authority.access.lock().unwrap();
        let member = &c.authority.identity.member;
        let row = (member.node.to_string(), serde_json::to_vec(member).unwrap());
        let sql = "UPDATE members SET record=?2 WHERE node=?1";
        state.database.execute(sql, row).unwrap();
        drop(state);
        let before = certificate(&c.authority);
        c.authority.refresh_coordinator().unwrap();
        assert_ne!(certificate(&c.authority), before);
        let bytes = copy_of(&mut c, &crate::hash(&bytes)).unwrap();
        standby.hold(&Copy::read(&bytes).unwrap()).unwrap();
        assert_eq!(certificate(&standby), certificate(&c.authority));
        assert_eq!(standby.models().unwrap().as_deref(), Some("one of them"));
        let later = Scope {
            model: starlings_protocol::byte_digest(b"a later model"),
            action: Action::Infer,
        };
        assert_eq!(standby.with_client_access(&token, &later, || 7), Ok(7));
        let state = standby.access.lock().unwrap();
        assert_eq!(state.registry.as_ref().unwrap().machines, 2);
        assert_eq!(state.registry.as_ref().unwrap().notice, Some(notice));
        drop(state);
        // (the profile is whole on disk: opened again, it is the same)
        drop(standby);
        let again = Authority::open(&c.root.join("standby")).unwrap();
        assert_eq!(certificate(&again), certificate(&c.authority));

        // another cluster's copy, one cut short and one too long are refused
        let other = {
            let mut o = cluster();
            copy_of(&mut o, "").unwrap()
        };
        let mut again = again;
        again.stand_by().unwrap();
        assert_eq!(again.hold(&Copy::read(&other).unwrap()), Err(Error::Denied));
        assert!(Copy::read(&bytes[..bytes.len() - 1]).is_err());
        assert!(Copy::read(&vec![b' '; MOST + 1]).is_err());
    }

    /// It goes on as the coordinator only once most machines say that they do not hear it; from
    /// then on the one before it gets none of them and places nothing, started again or not.
    #[test]
    fn a_takeover_needs_most_of_the_machines_and_leaves_one_coordinator() {
        let mut c = cluster();
        let bytes = copy_of(&mut c, "").unwrap();
        let standby =
            Authority::create_from(&c.root.join("standby"), &Copy::read(&bytes).unwrap()).unwrap();
        standby.stand_by().unwrap();

        // (each machine asks at both addresses, the coordinator's first)
        let sites = [bind(), bind()];
        let routes: Vec<_> = sites.iter().map(|s| s.local_addr().unwrap()).collect();
        let word = |machine: &mut RegistryClient, silent: Duration| {
            machine.test_silent(silent);
            machine.test_next(1);
            assert!(ask_at(machine, &sites[1], &standby).is_err());
        };
        for machine in &mut c.machines {
            machine.configure_routes(routes.clone(), None).unwrap();
        }

        // a machine that heard the coordinator a moment ago says nothing by asking here
        for k in [1, 2] {
            for _ in 0..2 {
                word(&mut c.machines[k], Duration::ZERO);
            }
        }
        assert_eq!(standby.take_over().unwrap(), None);
        assert_eq!(c.machines[1].test_saved().0, None);
        // it gives its word to the number it learned so: one of three, the standby is the one cut
        // off
        word(&mut c.machines[1], SILENT);
        let promised = c.machines[1].test_saved().0;
        assert!(promised.is_some());
        assert_eq!(standby.take_over().unwrap(), None);
        // two of three, and their words last only so long
        word(&mut c.machines[2], SILENT);
        assert_eq!(standby.take_over_at(Instant::now() + counts(2)), Ok(None));
        let epoch = standby.take_over().unwrap().unwrap();
        assert_eq!(Some(epoch.number), promised);
        assert!(epoch.number.0 > c.epoch.number.0 + u64::from(u32::MAX));
        assert_eq!(standby.standing().unwrap().0, Standing::Acting);
        assert_eq!(standby.take_over(), Err(Error::Denied), "once");
        assert!(!places(&standby), "no machine answers it yet");
        assert_eq!(standby.followed(), Ok(None));
        for k in [1, 2] {
            ask(&mut c.machines[k], &standby).unwrap();
            assert!(!online(&c.machines[k]), "a new epoch is said back first");
            ask(&mut c.machines[k], &standby).unwrap();
            assert!(online(&c.machines[k]));
        }
        assert!(places(&standby));
        assert_eq!(standby.followed(), Ok(Some(true)));

        // the coordinator before it, back again with the one machine that heard no other
        let path = c.root.join("authority");
        drop(c.authority);
        let old = Authority::open(&path).unwrap();
        assert!(old.start_registry().unwrap().number.0 < epoch.number.0);
        for _ in 0..2 {
            ask(&mut c.machines[0], &old).unwrap();
        }
        assert!(online(&c.machines[0]));
        assert_eq!(old.standing().unwrap().0, Standing::Acting);
        assert!(!places(&old), "one machine of three");
        // a machine of the later epoch takes nothing from it, and tells it so
        assert!(ask(&mut c.machines[1], &old).is_err());
        assert!(online(&c.machines[1]));
        assert_eq!(old.standing().unwrap().0, Standing::Superseded);
        assert!(ask(&mut c.machines[0], &old).is_err());
        // its machine goes over to the other
        for _ in 0..2 {
            ask(&mut c.machines[0], &standby).unwrap();
        }
        assert!(online(&c.machines[0]));
        assert!(places(&standby) && !places(&old));
    }

    /// A standby that went on while the machines were already back at the coordinator: it gives
    /// nobody its keys or a plan, stands by again, and never uses that number again. What the
    /// machines promised meanwhile changes nothing at the coordinator.
    #[test]
    fn a_standby_that_nobody_follows_stands_by_again() {
        let mut c = cluster();
        c.authority
            .name_standbys(c.nodes[0], &c.nodes[1..])
            .unwrap();
        c.machines[2].ask_copy(String::new());
        let bytes = copy_of(&mut c, "").unwrap();
        let path = c.root.join("standby");
        let copy = Copy::read(&bytes).unwrap();
        let mut standby = Authority::create_from(&path, &copy).unwrap();
        standby.stand_by().unwrap();
        let sites = [bind(), bind()];
        let routes: Vec<_> = sites.iter().map(|s| s.local_addr().unwrap()).collect();
        let words = |c: &mut Cluster, standby: &Authority| {
            for machine in &mut c.machines[1..] {
                machine.configure_routes(routes.clone(), None).unwrap();
                for _ in 0..2 {
                    machine.test_silent(SILENT);
                    machine.test_next(1);
                    assert!(ask_at(machine, &sites[1], standby).is_err());
                }
            }
            standby.take_over().unwrap().unwrap()
        };
        let before = c.authority.registry_epoch().unwrap();
        let went_on = words(&mut c, &standby);
        for machine in &mut c.machines {
            ask(machine, &c.authority).unwrap();
            assert!(online(machine));
        }
        assert_eq!(c.authority.registry_epoch().unwrap(), before);
        assert!(places(&c.authority), "two promised, and are here");

        let from = Instant::now();
        let long = follow(3);
        assert_eq!(standby.followed_at(from), Ok(None));
        assert!(!standby.access.lock().unwrap().gives(c.nodes[2]).unwrap());
        assert_eq!(standby.hold(&copy).err(), Some(Error::Denied));
        assert_eq!(standby.followed_at(from + long), Ok(Some(false)));
        assert_eq!(standby.standing().unwrap().0, Standing::Waiting);
        assert_eq!(standby.registry_epoch().unwrap(), copy.epoch);
        standby.hold(&copy).unwrap();
        // its program starts again, and it goes on for good
        drop(standby);
        let mut standby = Authority::open(&path).unwrap();
        standby.stand_by().unwrap();
        standby.hold(&copy).unwrap();
        let again = words(&mut c, &standby);
        assert!(again.number.0 > went_on.number.0, "{went_on:?} {again:?}");
        for machine in &mut c.machines[1..] {
            for _ in 0..2 {
                ask(machine, &standby).unwrap();
            }
        }
        assert_eq!(standby.followed(), Ok(Some(true)));
        assert_eq!(standby.followed_at(from + long * 9), Ok(Some(true)));
        assert!(standby.access.lock().unwrap().gives(c.nodes[2]).unwrap());
        assert!(edition(&standby.access.lock().unwrap().database).unwrap().0 > copy.edition);
    }

    /// Two standbys, one of which has not heard what changed: a machine that was told so gives it no
    /// word, and it does not go on; with the later copy it does. What a machine promised and what
    /// it was told outlive its program.
    #[test]
    fn a_standby_with_an_older_copy_than_another_does_not_go_on() {
        let mut c = cluster();
        c.authority
            .name_standbys(c.nodes[0], &c.nodes[1..])
            .unwrap();
        let mut held = [String::new(), String::new()];
        let mut give = |c: &mut Cluster, k: usize| {
            c.machines[k].ask_copy(held[k - 1].clone());
            ask(&mut c.machines[k], &c.authority).unwrap();
            let bytes = c.machines[k].take_copy().unwrap();
            held[k - 1] = crate::hash(&bytes);
            Copy::read(&bytes).unwrap()
        };
        let first = give(&mut c, 2);
        let mut third = Authority::create_from(&c.root.join("third"), &first).unwrap();
        third.stand_by().unwrap();
        // the operator's change, which machine 2 alone has when the coordinator is lost
        c.authority.revoke(c.client).unwrap();
        give(&mut c, 1);
        ask(&mut c.machines[1], &c.authority).unwrap();
        ask(&mut c.machines[0], &c.authority).unwrap();
        let told = c.machines[0].test_saved().1;
        assert_eq!(told, c.machines[1].test_saved().1);
        assert!(told > Some(first.edition), "{told:?}");

        let sites = [bind(), bind(), bind()];
        let routes: Vec<_> = sites.iter().map(|s| s.local_addr().unwrap()).collect();
        for machine in &mut c.machines[..2] {
            machine.configure_routes(routes.clone(), None).unwrap();
        }
        let word = |c: &mut Cluster, third: &Authority| {
            for machine in &mut c.machines[..2] {
                machine.test_silent(SILENT);
                machine.test_next(2);
                assert!(ask_at(machine, &sites[2], third).is_err());
            }
            third.take_over().unwrap()
        };
        for _ in 0..2 {
            assert_eq!(word(&mut c, &third), None, "its copy is an older one");
        }
        let later = give(&mut c, 2);
        third.hold(&later).unwrap();
        assert_eq!(third.hold(&first), Err(Error::Replay), "not back to it");
        assert_eq!(
            word(&mut c, &third),
            None,
            "they learn that it is a later one"
        );
        let epoch = word(&mut c, &third).unwrap();
        assert_eq!(c.machines[0].test_saved(), (Some(epoch.number), told));
        let text = std::fs::read_to_string(c.root.join("worker0/registry-fence.json")).unwrap();
        assert!(text.contains(&epoch.number.0.to_string()), "{text}");
    }

    /// Two standbys, and a machine whose program starts again after it gave its word to the first:
    /// it knows from its disk that the first has it. The other gets none, however often it is asked.
    #[test]
    fn a_machine_that_starts_again_gives_its_word_to_no_second_standby() {
        let mut c = cluster();
        c.authority
            .name_standbys(c.nodes[0], &c.nodes[1..])
            .unwrap();
        let standbys = [1, 2].map(|k: usize| {
            c.machines[k].ask_copy(String::new());
            ask(&mut c.machines[k], &c.authority).unwrap();
            let copy = Copy::read(&c.machines[k].take_copy().unwrap()).unwrap();
            let standby = Authority::create_from(&c.root.join(format!("at{k}")), &copy).unwrap();
            standby.stand_by().unwrap();
            standby
        });
        let sites = [bind(), bind(), bind()];
        let routes: Vec<_> = sites.iter().map(|s| s.local_addr().unwrap()).collect();
        let mut machine = c.machines.remove(0);
        let asks = |machine: &mut RegistryClient, k: usize| {
            machine.test_silent(SILENT);
            machine.test_next(k);
            assert!(ask_at(machine, &sites[k], &standbys[k - 1]).is_err());
            machine.test_saved().0
        };
        machine.configure_routes(routes.clone(), None).unwrap();
        // (what it offers is learned first, and the word is given with the next question)
        assert_eq!(asks(&mut machine, 1), None);
        let first = asks(&mut machine, 1);
        assert!(first.is_some());
        let mut machine = machine.test_again(&c.root.join("worker0"));
        machine.configure_routes(routes, None).unwrap();
        for _ in 0..3 {
            assert_eq!(asks(&mut machine, 2), first, "the second has a word too");
        }
    }

    /// A coordinator that most machines do not ask any more sends the others to its standby, and
    /// answers all of them again once most ask.
    #[test]
    fn a_coordinator_without_most_machines_sends_its_own_away() {
        let nodes: Vec<NodeId> = (1..=3)
            .map(|k| {
                format!("00000000-0000-4000-8000-00000000000{k}")
                    .parse()
                    .unwrap()
            })
            .collect();
        let from = Instant::now();
        let at = |seconds| from + Duration::from_secs(seconds);
        let mut asked = Asked {
            most: at(0),
            ..Default::default()
        };
        assert!(asked.by(nodes[0], (3, 2), at(1)), "just started");
        assert!(asked.by(nodes[1], (3, 2), at(2)), "two of three");
        assert!(
            asked.by(nodes[0], (3, 2), at(11)),
            "the second's word still counts"
        );
        assert!(asked.by(nodes[0], (3, 2), at(20)));
        assert!(
            !asked.by(nodes[0], (3, 2), at(21)),
            "SILENT after most last asked"
        );
        assert!(!asked.by(nodes[0], (3, 2), at(25)));
        assert!(asked.by(nodes[2], (3, 2), at(26)), "most ask again");
        assert!(asked.by(nodes[0], (3, 2), at(27)));
    }

    /// A coordinator that has a standby places work while most of the machines answer it.
    #[test]
    fn a_coordinator_cut_off_from_most_machines_places_nothing() {
        let mut c = cluster();
        assert!(places(&c.authority));
        let later = Instant::now() + REGISTRY_TTL;
        let state = c.authority.access.lock().unwrap();
        assert!(!state.registry.as_ref().unwrap().places(later));
        drop(state);
        let path = c.root.join("authority");
        drop(c.authority);
        let again = Authority::open(&path).unwrap();
        again.start_registry().unwrap();
        for (k, expected) in [(0, false), (2, true)] {
            for _ in 0..2 {
                ask(&mut c.machines[k], &again).unwrap();
            }
            assert_eq!(places(&again), expected, "after machine {k}");
        }
    }
}
