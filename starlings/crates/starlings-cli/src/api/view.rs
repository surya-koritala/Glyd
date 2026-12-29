//! The cluster as its coordinator sees it now, for people and their programs: the machines, the
//! links, the model with its parts, and what is being fetched. One record for the page, for the
//! status command and for `GET /v1/cluster`, on whichever machine they are asked.
use crate::{model_take, routes::PipelineRoute};
use serde::{Deserialize, Serialize};
use starlings_protocol::{ClusterId, Digest, MachineFacts, NodeId};
use starlings_security::{
    Authority, Duty, EnrollmentReader, MachineLinks, NodeStatus, NodeSummary, PresenceState,
    PrivateDir, Role,
};
use std::{
    collections::BTreeMap,
    io::Read,
    net::SocketAddr,
    sync::Mutex,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct View {
    pub cluster: ClusterId,
    pub release: String,
    /// The machine that coordinates, by its place in `machines`, where it is one of them.
    pub coordinator: Option<usize>,
    pub machines: Vec<Machine>,
    pub links: Vec<Link>,
    pub models: Vec<Placed>,
    /// Milliseconds since 1970, by the coordinator's clock.
    pub at_ms: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Alive,
    /// It says it stops.
    Leaving,
    /// Nothing was heard of it for some seconds.
    Silent,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Machine {
    /// Its members of the cluster: one for each GPU that holds a part of the model.
    pub nodes: Vec<NodeId>,
    pub state: State,
    /// Why it is not heard, or that it is back only now, as `up` says it.
    pub away: Option<String>,
    pub coordinates: bool,
    /// It goes on as the coordinator where that one is lost.
    pub stands_by: bool,
    /// What it last said of itself, and how long ago.
    pub facts: Option<MachineFacts>,
    pub heard_ms: Option<u64>,
    pub downloads: Vec<Download>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Download {
    pub model: String,
    pub done: u64,
    /// None where this coordinator does not know it any more.
    pub total: Option<u64>,
    pub bytes_per_second: Option<u64>,
    pub state: DownloadState,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    Running,
    /// No byte came for some time.
    Stalled,
    Done,
}
/// What was measured between two machines, by their places in `machines`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Link {
    pub from: usize,
    pub to: usize,
    pub bits_per_second: Option<u64>,
    pub round_trip_us: Option<u64>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Placed {
    /// The digest of the plan it runs by.
    pub id: Digest,
    pub model: String,
    pub level: String,
    pub context: u32,
    /// Requests answered at once, and now: running and waiting.
    pub sessions: u32,
    pub running: u32,
    pub waiting: u32,
    pub phase: Phase,
    pub layers: u32,
    pub parts: Vec<Part>,
}
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Phase {
    /// `ready` of `of` parts are loaded.
    Loading {
        ready: u32,
        of: u32,
    },
    Ready,
    /// A machine that holds a part of it is silent.
    Lost {
        machines: Vec<usize>,
    },
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Part {
    pub node: NodeId,
    pub machine: Option<usize>,
    /// Its first layer, and the one after its last.
    pub layers: [u32; 2],
    pub bytes: u64,
    pub device: String,
    pub ready: bool,
}

/// A model that the coordinator runs, beside its registry.
pub(crate) struct Runs {
    pub serving: std::sync::Arc<crate::pipeline::Serving>,
    pub running: u32,
    pub waiting: u32,
}

/// How far each machine's download was when it was last looked at: its rate is over the last
/// seconds, not since it began.
#[derive(Default)]
pub(crate) struct Paces(BTreeMap<NodeId, Vec<(Instant, u64)>>);
const PACE: Duration = Duration::from_secs(10);
/// The machine that takes files writes how far it is twice a second.
const STALLED: Duration = Duration::from_secs(15);
impl Paces {
    fn at(&mut self, node: NodeId, bytes: u64, now: Instant) -> (Option<u64>, bool) {
        let seen = self.0.entry(node).or_default();
        if seen.last().is_none_or(|(_, b)| *b != bytes) {
            seen.push((now, bytes));
        }
        // (one from before the window is kept: the rate is over all of it)
        while seen.len() > 1 && now.saturating_duration_since(seen[1].0) >= PACE {
            seen.remove(0);
        }
        let (first, last) = (seen[0], seen[seen.len() - 1]);
        if now.saturating_duration_since(last.0) >= STALLED {
            return (None, true);
        }
        let time = now.saturating_duration_since(first.0).as_secs_f64();
        let rate =
            (time >= 1.0 && last.1 > first.1).then(|| ((last.1 - first.1) as f64 / time) as u64);
        (rate, false)
    }
}

/// The record as the holder of a client's token has it: all of it but the machines' addresses.
/// None where `record` is no view.
pub(crate) fn for_a_client(record: &[u8]) -> Option<Vec<u8>> {
    let mut view: View = serde_json::from_slice(record).ok()?;
    let facts = view.machines.iter_mut().filter_map(|m| m.facts.as_mut());
    for network in facts.flat_map(|f| &mut f.networks) {
        network.address.clear();
    }
    serde_json::to_vec(&view).ok()
}

/// The last view, made again each second by the daemon that coordinates.
#[derive(Default)]
pub struct Board(Mutex<Option<Vec<u8>>>);
impl Board {
    pub fn put(&self, view: &View) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = serde_json::to_vec(view).ok();
    }
    pub fn json(&self) -> Option<Vec<u8>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// A record the coordinator's daemon notes of a machine, where there is one.
fn note<T: serde::de::DeserializeOwned>(state: &PrivateDir, name: &str) -> Option<T> {
    let mut text = Vec::new();
    let file = state.open_file(name).ok()?;
    file.take(16 * 1024).read_to_end(&mut text).ok()?;
    serde_json::from_slice(&text).ok()
}

/// The cluster now. `own`: this coordinator's addresses; `runs`: the model the cluster was started
/// with, and those beside it; `gives`: the model whose files this coordinator gives to machines that have
/// none, and their bytes.
pub(crate) fn view(
    authority: &Authority,
    state: &PrivateDir,
    own: &[SocketAddr],
    runs: &[Runs],
    gives: Option<(&str, u64)>,
    paces: &mut Paces,
) -> Option<View> {
    let nodes = authority.registry_nodes().ok()?;
    let workers = nodes
        .into_iter()
        .filter(|n| n.role == Role::Worker && n.status != NodeStatus::Revoked)
        .map(|n| {
            let facts = authority.registry_facts(n.node).ok().flatten();
            (n, facts)
        });
    let mut machines = by_machine(workers.collect());
    coordinates(&mut machines, own);
    let place =
        |machines: &[Machine], node: &NodeId| machines.iter().position(|m| m.nodes.contains(node));
    let mut links = Vec::new();
    let here = machines.iter().position(|m| m.coordinates);
    let name = runs
        .first()
        .and_then(|r| r.serving.route.front.as_ref())
        .map(|f| &*f.name);
    for (at, machine) in machines.iter_mut().enumerate() {
        for node in &machine.nodes {
            let id = node.to_string();
            let measured: Option<MachineLinks> = note(state, &model_take::links_of(&id));
            if let (Some((bits, turn)), Some(here)) = (measured.and_then(|l| l.measured), here) {
                links.push(Link {
                    from: here,
                    to: at,
                    bits_per_second: Some(bits.0),
                    round_trip_us: Some(turn.0),
                });
            }
            let Some(taken) = note::<model_take::Taken>(state, &model_take::note_of(&id)) else {
                continue;
            };
            let done = match (taken.held, gives) {
                (true, Some((_, total))) => total,
                _ => taken.bytes.0,
            };
            let (rate, still) = paces.at(*node, done, Instant::now());
            machine.downloads.push(Download {
                model: gives.map(|g| g.0).or(name).unwrap_or("").into(),
                done,
                total: gives.map(|g| g.1).or(taken.held.then_some(done)),
                bytes_per_second: rate.filter(|_| !taken.held),
                state: match (taken.held, still) {
                    (true, _) => DownloadState::Done,
                    (false, true) => DownloadState::Stalled,
                    (false, false) => DownloadState::Running,
                },
            });
        }
    }
    let models = runs.iter().filter_map(|runs| {
        let reader = authority.enrollment_reader().ok()?;
        let ready = |i| part_ready(&reader, &runs.serving.route, i);
        Some(placed(runs, &machines, ready, &place))
    });
    let models = models.collect();
    Some(View {
        cluster: authority.identity().cluster(),
        release: crate::app::release().into(),
        coordinator: here,
        machines,
        links,
        models,
        at_ms: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64),
    })
}
fn part_ready(reader: &EnrollmentReader, route: &PipelineRoute, i: usize) -> bool {
    reader
        .registry_epoch()
        .is_ok_and(|epoch| crate::pipeline::stage_serves(reader, route, i, epoch.number))
}

type Said = Option<(MachineFacts, Duration)>;
/// The members of one computer together: a member for each of its GPUs says the same name and
/// addresses. One that has said nothing of itself stands alone.
fn by_machine(workers: Vec<(NodeSummary, Said)>) -> Vec<Machine> {
    let mut machines: Vec<Machine> = Vec::new();
    for (node, said) in workers {
        let state = match node.status {
            NodeStatus::Online => State::Alive,
            NodeStatus::Draining => State::Leaving,
            _ => State::Silent,
        };
        let presence = node.presence.as_ref();
        let away = presence.filter(|p| p.state != PresenceState::Here);
        let away = away.map(crate::up::away_words);
        let same = |m: &&mut Machine| match (&m.facts, &said) {
            (Some(a), Some((b, _))) => {
                let at = |f: &MachineFacts| -> Vec<String> {
                    f.networks.iter().map(|n| n.address.clone()).collect()
                };
                !a.name.is_empty() && a.name == b.name && at(a) == at(b) && !at(a).is_empty()
            }
            _ => false,
        };
        let heard = said.as_ref().map(|(_, ago)| ago.as_millis() as u64);
        let coordinates = node.duty == Some(Duty::Coordinator);
        let stands_by = node.duty == Some(Duty::Standby);
        if let Some(machine) = machines.iter_mut().find(same) {
            machine.nodes.push(node.node);
            machine.coordinates |= coordinates;
            machine.stands_by |= stands_by;
            // (a computer is as well as the member of it that is best heard)
            if state == State::Alive && machine.state != State::Alive {
                (machine.state, machine.away) = (state, away);
            }
            if heard < machine.heard_ms {
                (machine.facts, machine.heard_ms) = (said.map(|(f, _)| f), heard);
            }
            continue;
        }
        machines.push(Machine {
            nodes: vec![node.node],
            state,
            away,
            coordinates,
            stands_by,
            facts: said.map(|(facts, _)| facts),
            heard_ms: heard,
            downloads: Vec::new(),
        });
    }
    machines
}

/// Where no standby is named the registry does not say beside which worker it runs: it is the
/// machine that has the coordinator's address, or the only one there is.
fn coordinates(machines: &mut [Machine], own: &[SocketAddr]) {
    if machines.iter().any(|m| m.coordinates) {
        return;
    }
    let own: Vec<String> = own.iter().map(|a| a.ip().to_string()).collect();
    let alone = machines.len() == 1;
    let has = |m: &&mut Machine| {
        let facts = m.facts.as_ref();
        alone || facts.is_some_and(|f| f.networks.iter().any(|n| own.contains(&n.address)))
    };
    if let Some(machine) = machines.iter_mut().find(has) {
        machine.coordinates = true;
    }
}

fn placed(
    runs: &Runs,
    machines: &[Machine],
    ready: impl Fn(usize) -> bool,
    place: &impl Fn(&[Machine], &NodeId) -> Option<usize>,
) -> Placed {
    let route = &runs.serving.route;
    let parts: Vec<Part> = route
        .plan
        .stages
        .iter()
        .enumerate()
        .map(|(i, stage)| Part {
            node: stage.node_id,
            machine: place(machines, &stage.node_id),
            layers: [stage.layer_start.get(), stage.layer_end_exclusive.get()],
            bytes: stage.resident_bytes.0,
            device: stage.device_id.clone(),
            ready: ready(i),
        })
        .collect();
    let mut lost: Vec<usize> = parts
        .iter()
        .filter_map(|p| p.machine)
        .filter(|&m| machines[m].state == State::Silent)
        .collect();
    lost.dedup();
    let up = parts.iter().filter(|p| p.ready).count() as u32;
    let phase = if !lost.is_empty() {
        Phase::Lost { machines: lost }
    } else if up as usize == parts.len() {
        Phase::Ready
    } else {
        Phase::Loading {
            ready: up,
            of: parts.len() as u32,
        }
    };
    let front = route.front.as_ref();
    Placed {
        id: route.plan.plan_digest.clone(),
        model: front.map_or_else(
            || route.plan.manifest_digest.as_str().into(),
            |f| f.name.clone(),
        ),
        level: front.map_or_else(String::new, |f| f.level.clone()),
        context: route.plan.context_limit.get(),
        sessions: route
            .stages
            .first()
            .map_or(1, |s| 1 + s.more_data.len() as u32),
        running: runs.running,
        waiting: runs.waiting,
        phase,
        layers: route.plan.model_layer_count.get(),
        parts,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use starlings_protocol::{NetworkFacts, NetworkKind};

    fn member(k: u8, status: NodeStatus, duty: Option<Duty>) -> NodeSummary {
        NodeSummary {
            node: node(k),
            role: Role::Worker,
            status,
            schedulable: status == NodeStatus::Online,
            fresh_links: 0,
            duty,
            presence: None,
            at: None,
        }
    }
    fn node(k: u8) -> NodeId {
        format!("00000000-0000-4000-8000-0000000000{k:02x}")
            .parse()
            .unwrap()
    }
    fn said(name: &str, address: &str, ago: u64) -> Said {
        let networks = vec![NetworkFacts {
            address: address.into(),
            kind: NetworkKind::Ethernet,
            ..NetworkFacts::default()
        }];
        let facts = MachineFacts {
            name: name.into(),
            networks,
            ..MachineFacts::default()
        };
        Some((facts, Duration::from_millis(ago)))
    }

    /// A computer with two GPUs has two members and is one machine; two computers of one name, or
    /// one that said nothing yet, are not taken together.
    #[test]
    fn members_of_one_computer_are_one_machine() {
        let up = NodeStatus::Online;
        let machines = by_machine(vec![
            (
                member(1, up, Some(Duty::Coordinator)),
                said("atlas", "10.0.0.1", 900),
            ),
            (
                member(2, NodeStatus::Offline, None),
                said("atlas", "10.0.0.1", 9000),
            ),
            (
                member(3, up, Some(Duty::Standby)),
                said("atlas", "10.0.0.2", 100),
            ),
            (member(4, up, None), None),
            (member(5, up, None), None),
            (
                member(6, NodeStatus::Draining, None),
                said("", "10.0.0.3", 1),
            ),
        ]);
        let nodes: Vec<Vec<NodeId>> = machines.iter().map(|m| m.nodes.clone()).collect();
        let one = |k| vec![node(k)];
        assert_eq!(
            nodes,
            [vec![node(1), node(2)], one(3), one(4), one(5), one(6)]
        );
        // (as well as its best heard member)
        assert_eq!(
            (machines[0].state, machines[0].heard_ms),
            (State::Alive, Some(900))
        );
        assert!(machines[0].coordinates && !machines[0].stands_by && machines[1].stands_by);
        assert_eq!(machines[4].state, State::Leaving);
        let machines = by_machine(vec![
            (member(2, NodeStatus::Offline, None), None),
            (member(3, NodeStatus::Offline, None), None),
        ]);
        assert!(
            machines
                .iter()
                .all(|m| m.state == State::Silent && m.heard_ms.is_none())
        );
    }

    /// Why a machine is not heard is told with it, and of a computer with one member that is
    /// heard nothing is.
    #[test]
    fn a_machine_that_is_not_heard_says_why() {
        let seen = |k, status, state, why| {
            let presence = starlings_security::Presence {
                state,
                why,
                away_ms: starlings_protocol::Decimal(31_000),
                steady_ms: starlings_protocol::Decimal(5_000),
                split: false,
            };
            NodeSummary {
                presence: Some(presence),
                ..member(k, status, None)
            }
        };
        let (off, on) = (NodeStatus::Offline, NodeStatus::Online);
        let ended = Some(starlings_security::Why::Ended);
        let machines = by_machine(vec![
            (
                seen(1, off, PresenceState::Gone, ended),
                said("atlas", "10.0.0.1", 40_000),
            ),
            (
                seen(2, off, PresenceState::Quiet, ended),
                said("borealis", "10.0.0.2", 9000),
            ),
            (
                seen(3, on, PresenceState::Here, None),
                said("borealis", "10.0.0.2", 100),
            ),
            (seen(4, on, PresenceState::Returning, None), None),
        ]);
        let away: Vec<(State, Option<&str>)> = machines
            .iter()
            .map(|m| (m.state, m.away.as_deref()))
            .collect();
        assert_eq!(
            away,
            [
                (State::Silent, Some("its program ended, 31 s ago")),
                (State::Alive, None),
                (State::Alive, Some("it is back since 5 s")),
            ]
        );
    }

    /// A client's program sees all of the record but where the machines are.
    #[test]
    fn a_client_is_shown_no_address() {
        let mut machines = by_machine(vec![
            (
                member(1, NodeStatus::Online, None),
                said("atlas", "10.0.0.1", 9),
            ),
            (
                member(2, NodeStatus::Online, None),
                said("borealis", "fd00::2", 9),
            ),
            (member(3, NodeStatus::Online, None), None),
        ]);
        let second = NetworkFacts {
            name: "wlan0".into(),
            address: "192.168.1.7".into(),
            kind: NetworkKind::Wifi,
            mbps: Some(866),
        };
        let facts = machines[0].facts.as_mut().unwrap();
        facts.networks.push(second);
        let mut view = View {
            cluster: "00000000-0000-4000-8000-000000000001".parse().unwrap(),
            release: "0.1.0".into(),
            coordinator: Some(0),
            machines,
            links: Vec::new(),
            models: Vec::new(),
            at_ms: 7,
        };
        let whole = serde_json::to_vec(&view).unwrap();
        let shown = for_a_client(&whole).unwrap();
        let text = std::str::from_utf8(&shown).unwrap();
        for address in ["10.0.0.1", "fd00::2", "192.168.1.7", "address"] {
            assert!(!text.contains(address), "{address}: {text}");
        }
        // (and all else is as it was)
        for facts in view.machines.iter_mut().filter_map(|m| m.facts.as_mut()) {
            for network in &mut facts.networks {
                network.address.clear();
            }
        }
        assert_eq!(serde_json::from_slice::<View>(&shown).unwrap(), view);
        assert_eq!(for_a_client(b"{\"machines\":[]}"), None);
    }

    #[test]
    fn the_coordinator_is_the_machine_with_its_address() {
        let of = |duty| {
            by_machine(vec![
                (
                    member(1, NodeStatus::Online, duty),
                    said("a", "10.0.0.1", 1),
                ),
                (
                    member(2, NodeStatus::Online, None),
                    said("b", "10.0.0.2", 1),
                ),
                (member(3, NodeStatus::Online, None), None),
            ])
        };
        let at = |machines: &[Machine]| machines.iter().position(|m| m.coordinates);
        let mut machines = of(None);
        coordinates(&mut machines, &["10.0.0.9:9741".parse().unwrap()]);
        assert_eq!(at(&machines), None);
        machines.truncate(1);
        coordinates(&mut machines, &["127.0.0.1:9741".parse().unwrap()]);
        assert_eq!(at(&machines), Some(0));
        let mut machines = of(None);
        coordinates(&mut machines, &["10.0.0.2:9741".parse().unwrap()]);
        assert_eq!(at(&machines), Some(1));
        // (where the registry says it, it is right)
        let mut machines = of(Some(Duty::Coordinator));
        coordinates(&mut machines, &["10.0.0.2:9741".parse().unwrap()]);
        assert_eq!((at(&machines), machines[1].coordinates), (Some(0), false));
    }

    /// The rate is that of the last seconds, there after one of them and gone with the download;
    /// one from which nothing comes is told apart from one that is slow.
    #[test]
    fn a_downloads_pace_is_of_its_last_seconds() {
        let (mut paces, start) = (Paces::default(), Instant::now());
        let mut at = |s: f64, bytes| paces.at(node(1), bytes, start + Duration::from_secs_f64(s));
        assert_eq!(at(0.0, 1000), (None, false));
        assert_eq!(at(0.5, 1500), (None, false));
        assert_eq!(at(2.0, 3000), (Some(1000), false));
        // (what was before the window no longer counts)
        for s in 3..=20 {
            at(f64::from(s), 3000 + 500 * (u64::from(s as u32) - 2));
        }
        let (rate, stalled) = at(20.5, 12_250);
        assert!((490..=510).contains(&rate.unwrap()) && !stalled, "{rate:?}");
        assert!(!at(30.0, 12_250).1);
        assert_eq!(at(35.6, 12_250), (None, true));
        // (it goes on, and is not called stalled for what it was)
        assert!(!at(36.0, 13_000).1);
        assert_eq!(paces.at(node(2), 5, start), (None, false));
    }
}
