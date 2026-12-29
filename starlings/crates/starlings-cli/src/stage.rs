//! GLY-188 worker side: one approved warm rangeworker stage serving its requests, at most its
//! route's `sessions` at once (GLY-190).
use crate::cluster::{Result, security};
use crate::{pipeline, routes::StageRoute};
use starlings_protocol::Digest;
use starlings_security::{
    Identity, Invitation, ListenerBudget, NodeStatus, PeerListener, PrivateDir, RegistryFence,
};
use std::{
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

#[derive(Clone, serde::Serialize)]
pub struct Status {
    state: &'static str,
    error: Option<String>,
    requests: u64,
    failed_requests: u64,
    /// The engine's device report at prepare: name, free and total bytes.
    device: Option<(String, u64, u64)>,
    family: Option<String>,
    /// #1310: the places of `StageRoute::reach` this stage has not reached yet.
    unreached: Vec<std::net::SocketAddr>,
}
/// How long a try to reach a place of `StageRoute::reach` waits, and the wait between rounds.
const REACH_TRY: Duration = Duration::from_secs(2);
const REACH_AGAIN: Duration = Duration::from_secs(1);
/// How long the tries go on from the stage's load (the 15 minutes `up` waits for every stage to
/// load): one try of each place left a round, so at most one connection a second to each; a
/// place not reached by then stays named unreached.
const REACH_FOR: Duration = Duration::from_secs(900);
/// The engine is started again at most this many times in RESTARTS_FOR (#1316); one more stop
/// ends the stage.
const MOST_RESTARTS: usize = 3;
const RESTARTS_FOR: Duration = Duration::from_secs(600);
pub struct Owner {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<Status>>,
    thread: Option<JoinHandle<()>>,
}
impl Owner {
    pub fn start(route: StageRoute, state: PathBuf, fence: RegistryFence) -> Result<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let status = Arc::new(Mutex::new(Status {
            state: "waiting_for_registry",
            error: None,
            requests: 0,
            failed_requests: 0,
            device: None,
            family: None,
            unreached: Vec::new(),
        }));
        let (stopped, report) = (stop.clone(), status.clone());
        let thread = thread::Builder::new()
            .name("pipeline-stage".into())
            .spawn(move || {
                let result = supervise(&route, &state, &fence, &stopped, &report);
                if let (Err(error), Ok(mut report)) = (result, report.lock()) {
                    report.state = "failed";
                    report.error = Some(error);
                }
            })
            .map_err(|_| "THREAD_UNAVAILABLE")?;
        Ok(Self {
            stop,
            status,
            thread: Some(thread),
        })
    }
    pub fn status(&self) -> Result<Status> {
        self.status
            .lock()
            .map(|s| s.clone())
            .map_err(|_| "STAGE_STATE_FAILED".into())
    }
    pub fn drain(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }
    /// Its engine is gone and its ports are free.
    fn ended(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }
    pub fn join(&mut self) -> Result<()> {
        self.drain();
        if let Some(thread) = self.thread.take() {
            thread.join().map_err(|_| "STAGE_THREAD_FAILED")?;
        }
        Ok(())
    }
}
impl Drop for Owner {
    fn drop(&mut self) {
        let _ = self.join();
    }
}
/// The stages of one machine's daemon, each of another model (#200). They come and go while the
/// daemon runs, and none is loaded again for another's sake.
#[derive(Default)]
pub struct Stages(Mutex<Vec<Held>>);
struct Held {
    route: StageRoute,
    owner: Owner,
    /// It was taken away, and holds its engine's memory and its ports until it has ended.
    leaves: bool,
}
impl Held {
    fn model(&self) -> &Digest {
        &self.route.model_files_sha256
    }
    fn ports(&self) -> impl Iterator<Item = std::net::SocketAddr> + '_ {
        ports(&self.route)
    }
}
fn ports(route: &StageRoute) -> impl Iterator<Item = std::net::SocketAddr> + '_ {
    [route.listen, route.data_listen]
        .into_iter()
        .chain(route.more_data_listen.iter().copied())
}
/// One stage as `Stages::status` gives it.
#[derive(serde::Serialize)]
pub struct Standing {
    pub model: Digest,
    #[serde(flatten)]
    pub status: Status,
    /// It was taken away, and has not ended yet.
    pub leaves: bool,
}
impl Stages {
    /// One stage more. Its model is none of the others', and its ports are its own: the same
    /// model's next stage, of another plan, waits until the one before it has ended.
    pub fn put(&self, route: StageRoute, state: PathBuf, fence: RegistryFence) -> Result<()> {
        let mut held = self.0.lock().map_err(|_| "STAGE_STATE_FAILED")?;
        held.retain(|h| !h.leaves || !h.owner.ended());
        if let Some(there) = held.iter().find(|h| h.model() == &route.model_files_sha256) {
            return Err(match there.leaves {
                true => "STAGE_ENDING: the stage of this model has not ended yet; ask again",
                false => "STAGE_HELD: this model has a stage here already",
            }
            .into());
        }
        if held.len() >= starlings_security::MOST_STAGES {
            return Err(format!(
                "STAGES_FULL: {} models are here, the most a machine takes",
                held.len()
            ));
        }
        if let Some(port) = ports(&route).find(|p| held.iter().any(|h| h.ports().any(|q| q == *p)))
        {
            return Err(format!("STAGE_PORT: {port} is another model's here"));
        }
        let owner = Owner::start(route.clone(), state, fence)?;
        held.push(Held {
            route,
            owner,
            leaves: false,
        });
        Ok(())
    }
    /// The stage of `model` ends, its requests with it: whether there was one. Its thread is
    /// waited for by whoever asks next, never here.
    pub fn take(&self, model: &Digest) -> Result<bool> {
        let mut held = self.0.lock().map_err(|_| "STAGE_STATE_FAILED")?;
        let found = held.iter_mut().find(|h| h.model() == model);
        if let Some(stage) = found {
            stage.owner.drain();
            stage.leaves = true;
            return Ok(true);
        }
        Ok(false)
    }
    pub fn none(&self) -> bool {
        self.0.lock().is_ok_and(|held| held.is_empty())
    }
    pub fn status(&self) -> Result<Vec<Standing>> {
        let mut held = self.0.lock().map_err(|_| "STAGE_STATE_FAILED")?;
        held.retain(|h| !h.leaves || !h.owner.ended());
        held.iter()
            .map(|h| {
                Ok(Standing {
                    model: h.model().clone(),
                    status: h.owner.status()?,
                    leaves: h.leaves,
                })
            })
            .collect()
    }
    /// What the registry would hear of them now, to tell a change by.
    pub fn advertised(&self) -> Vec<(Digest, bool)> {
        let Ok(held) = self.0.lock() else {
            return Vec::new();
        };
        held.iter()
            .map(|h| (h.model().clone(), !h.leaves && advertised(&h.owner.status)))
            .collect()
    }
    /// Every stage that can take a request, in the machine's sample.
    pub fn qualify_sample(&self, sample: &mut starlings_protocol::NodeCapabilities) {
        let Ok(held) = self.0.lock() else { return };
        for stage in held.iter().filter(|h| !h.leaves) {
            qualify_sample(&stage.owner.status, &stage.route, sample);
        }
    }
    pub fn drain(&self) {
        if let Ok(held) = self.0.lock() {
            held.iter().for_each(|h| h.owner.drain());
        }
    }
    pub fn join(&self) -> Result<()> {
        self.drain();
        let mut held = match self.0.lock() {
            Ok(mut held) => std::mem::take(&mut *held),
            Err(_) => return Err("STAGE_STATE_FAILED".into()),
        };
        held.iter_mut().try_for_each(|h| h.owner.join())
    }
}
fn set(status: &Mutex<Status>, state: &'static str) {
    if let Ok(mut report) = status.lock() {
        report.state = state;
    }
}

fn supervise(
    route: &StageRoute,
    state: &std::path::Path,
    fence: &RegistryFence,
    stop: &AtomicBool,
    status: &Mutex<Status>,
) -> Result<()> {
    let online = || fence.status().is_ok_and(|(_, s)| s == NodeStatus::Online);
    // The registry may be another machine's, started after this one (a saved cluster's machines
    // start in any order, and its first machine describes its model before its coordinator
    // runs): the stage waits for it as long as the daemon runs, as a loaded stage waits for its
    // return. A fixed wait failed the stage of a machine started earlier, or of a slow start
    // (#1297). Only a registry that has revoked this node ends it.
    while !online() {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        if fence.status().is_ok_and(|(_, s)| s == NodeStatus::Revoked) {
            return Err("REGISTRY_REVOKED".into());
        }
        thread::sleep(Duration::from_millis(20));
    }
    if stop.load(Ordering::Relaxed) {
        return Ok(());
    }
    let directory = PrivateDir::open(state).map_err(|_| "PRIVATE_STATE_REQUIRED")?;
    let pin = Invitation::load(&directory, "bootstrap.json").map_err(security)?;
    set(status, "loading");
    // A load the daemon's stop ended is not a failure of the launch: `None`, and nothing logged
    // (#1316: a stop during a restart's load read as `STAGE_LAUNCH: Expired`).
    let sealed = crate::model_files::sealed_at(state, &route.model_files_sha256);
    let launch = || match pipeline::Warm::launch(route, &state.join("engine"), &sealed, stop) {
        Ok(warm) => Ok(Some(Arc::new(warm))),
        Err(_) if stop.load(Ordering::Relaxed) => Ok(None),
        Err(e) => {
            let e = format!("STAGE_LAUNCH: {e:?}");
            eprintln!("{e}");
            Err(e)
        }
    };
    // #1316: the stage's ports are taken before its engine loads (minutes for a release), so a
    // port another program holds is said at once, and the first machine can try its path to this
    // one meanwhile. Nothing connected is served before the engine is ready.
    // (every request comes from the coordinator, one address: its share is every session's, and
    // those of requests that have just ended)
    let share = 2 * pipeline::MAX_SESSIONS;
    let budget = ListenerBudget::with_share(share).for_approved(1, route.sessions as usize);
    let control = PeerListener::bind(route.listen, budget)
        .map_err(security)
        .inspect_err(|e| eprintln!("STAGE_PORT: {} ({e})", route.listen))?;
    // One data listener for each session slot (GLY-190).
    let data = std::iter::once(route.data_listen)
        .chain(route.more_data_listen.iter().copied())
        .map(|address| {
            let listener = PeerListener::bind(address, ListenerBudget::default());
            listener
                .map(|l| (address, l, AtomicBool::new(false)))
                .inspect_err(|e| eprintln!("STAGE_PORT: {address} ({e:?})"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(security)?;
    let Some(mut warm) = launch()? else {
        return Ok(());
    };
    // (what connected while the engine loaded was for nobody: no request is sent to a stage
    // before its sample says ready)
    control.turn_away().map_err(security)?;
    // #1316: when the engine was started again for an engine that stopped, within RESTARTS_FOR.
    let mut restarts: Vec<std::time::Instant> = Vec::new();
    {
        let mut report = status.lock().map_err(|_| "STAGE_STATE_FAILED")?;
        report.device = warm.device.clone();
        report.family = Some(warm.family.clone());
        report.unreached = route.reach.clone();
        report.state = "ready";
    }
    // Requests in flight: at most the route's sessions, each on its own thread and engine session.
    let active = std::sync::atomic::AtomicU32::new(0);
    // The stage's one runtime and its epoch, shared by the requests; a new epoch's is made once
    // none is in flight.
    let mut runtime: Option<(u64, Arc<starlings_security::StageRuntime>)> = None;
    thread::scope(|threads| -> Result<()> {
        // #1310: the places this stage's requests connect to, each tried until it answers (a
        // plain connection, closed at once: a data listener drops what is not a stage's), so
        // that a closed path is named before the first request, not by every request failing.
        threads.spawn(|| {
            let left = || {
                status
                    .lock()
                    .map(|s| s.unreached.clone())
                    .unwrap_or_default()
            };
            let until = std::time::Instant::now() + REACH_FOR;
            while !stop.load(Ordering::Relaxed) && std::time::Instant::now() < until {
                let unreached = left();
                if unreached.is_empty() {
                    return;
                }
                for address in unreached {
                    if std::net::TcpStream::connect_timeout(&address, REACH_TRY).is_ok()
                        && let Ok(mut report) = status.lock()
                    {
                        report.unreached.retain(|a| *a != address);
                    }
                }
                thread::sleep(REACH_AGAIN);
            }
        });
        // #1316: a new engine's load, on a thread of its own, once the old engine has stopped.
        let mut reloading: Option<
            thread::ScopedJoinHandle<'_, Result<Option<Arc<pipeline::Warm>>>>,
        > = None;
        let mut looked = std::time::Instant::now();
        while !stop.load(Ordering::Relaxed) {
            // Offline, the warm stage takes no connection; it stays loaded for the coordinator's
            // return.
            if !online() {
                set(status, "waiting_for_registry");
                thread::sleep(Duration::from_millis(20));
                continue;
            }
            let busy = active.load(Ordering::Acquire);
            if let Some(load) = reloading.take() {
                if load.is_finished() {
                    match load.join().map_err(|_| "STAGE_THREAD_FAILED")? {
                        Ok(Some(new)) => warm = new,
                        // (the daemon stops: the loop ends on its next turn)
                        Ok(None) => continue,
                        Err(error) => return Err(error),
                    }
                    // (a new runtime for the new engine: nothing of the old one's requests is
                    // held)
                    runtime = None;
                    if let Ok(mut report) = status.lock() {
                        report.error = None;
                    }
                    continue;
                }
                reloading = Some(load);
                // #1316: while the engine loads again (as long as a release takes to load), a
                // connection is closed at once, so that the coordinator's request is refused
                // now as not ready rather than failing when its handshake gives up (10 s).
                // Nothing is read from it; the listeners stay bound.
                control.turn_away().map_err(security)?;
                for (_, listener, _) in &data {
                    listener.turn_away().map_err(security)?;
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }
            if !warm.usable() {
                // #1316: an engine that died, was killed silent, or answered so that its state is
                // unknown is never used again; once the requests on it have ended, the stage
                // starts a new one (the same approved engine and model files, checked again as
                // at the first start) and serves the next request. One that keeps stopping
                // ends the stage, as before. From now until the new engine has loaded the stage
                // is not advertised (`qualify_sample`), and the daemon sends that at once.
                set(status, "loading");
                if busy > 0 {
                    thread::sleep(Duration::from_millis(20));
                    continue;
                }
                restarts.retain(|at| at.elapsed() < RESTARTS_FOR);
                if restarts.len() >= MOST_RESTARTS {
                    return Err(format!(
                        "STAGE_ENGINE_UNUSABLE: the engine stopped {} times in {} minutes; restart the daemon",
                        MOST_RESTARTS + 1,
                        RESTARTS_FOR.as_secs() / 60
                    ));
                }
                restarts.push(std::time::Instant::now());
                eprintln!(
                    "STAGE_ENGINE_RESTART layers={}..{}",
                    route.layers[0], route.layers[1]
                );
                warm.stop_engine();
                // (beside this loop, which meanwhile closes what connects: see above)
                reloading = Some(threads.spawn(launch));
                continue;
            }
            set(status, if busy == 0 { "ready" } else { "serving" });
            // What the runs of another authority left goes (`Warm::leave_others`), beside this
            // loop: the engine may be in a pass.
            if looked.elapsed() >= Duration::from_secs(1) {
                looked = std::time::Instant::now();
                let epoch = fence.status().map_err(security)?.0.number.0;
                if warm.keeps_another(epoch) {
                    let warm = warm.clone();
                    threads.spawn(move || warm.leave_others(epoch, stop));
                }
            }
            // A data connection outside a request belongs to nobody. Only while none is in
            // flight: a request's peer may connect before this stage has read its Start.
            if busy == 0 {
                for (_, listener, _) in &data {
                    listener.turn_away().map_err(security)?;
                }
            }
            // Only the coordinator (an address this machine asks it at, a standby's too (#582), or
            // this host) opens a request; anyone else on the network is dropped before the
            // handshake, one that says nothing gets none, and a handshake gets 2 s (GLY-366).
            // With every slot serving, a new connection waits in the backlog until one frees.
            let accepted = if busy < route.sessions {
                let mut coordinators = fence.coordinators().map_err(security)?;
                coordinators.push(pin.endpoint().ip());
                control.try_accept_of(|ip| may_ask(ip, &coordinators))
            } else {
                Ok(None)
            };
            match accepted {
                Ok(Some(incoming)) => {
                    let incoming = incoming.within(Duration::from_secs(2));
                    // Reload the atomically refreshed leaf for each connection.
                    let identity = Identity::load(&directory, "identity.json").map_err(security)?;
                    let epoch = fence.status().map_err(security)?.0;
                    if runtime.as_ref().is_none_or(|(e, _)| *e != epoch.number.0) {
                        if busy > 0 {
                            // The old epoch's requests finish first.
                            continue;
                        }
                        runtime = None;
                        let mut worker = starlings_core::Worker::new(
                            identity.node(),
                            identity.cluster(),
                            route.engine_bytes_limit.0,
                            epoch.number.0,
                            starlings_protocol::FixtureMode::Reject,
                        )
                        .map_err(|_| "STAGE_RUNTIME_FAILED")?;
                        // #1308: the stage's own memory, once, for every session; a request
                        // reserves only its own (within what is left of the limit).
                        worker
                            .place(route.stage_bytes.0)
                            .map_err(|_| "STAGE_PLACEMENT_FAILED")?;
                        // The last epoch's runtime may outlive its requests for a moment: this
                        // connection is then dropped and the coordinator's next one finds it gone.
                        let Ok(made) = starlings_security::StageRuntime::of(
                            route.model_files_sha256.as_str(),
                            worker,
                            fence.clone(),
                            route.sessions as usize,
                        ) else {
                            continue;
                        };
                        runtime = Some((epoch.number.0, Arc::new(made)));
                    }
                    let shared = runtime
                        .as_ref()
                        .map(|(_, r)| r.clone())
                        .ok_or("STAGE_RUNTIME")?;
                    let binding = warm.binding(route, epoch);
                    let Ok(channel) = incoming.generation(&identity, &pin, fence.clone(), binding)
                    else {
                        continue;
                    };
                    active.fetch_add(1, Ordering::AcqRel);
                    let (warm, data, pin, active) = (warm.clone(), &data, &pin, &active);
                    threads.spawn(move || {
                        let shared = shared;
                        let served = warm.serve(
                            &pipeline::Stage {
                                route,
                                identity: &identity,
                                pin,
                                fence,
                                runtime: &shared,
                                data,
                                stop,
                            },
                            channel,
                        );
                        if let Ok(mut report) = status.lock() {
                            report.requests += u64::from(!matches!(served, Ok(None)));
                            if let Err(error) = served {
                                report.failed_requests += 1;
                                report.error = Some(format!("LAST_REQUEST: {error:?}"));
                            }
                            // A killed or ambiguous engine is never advertised again; the
                            // stage loads another (#1316: not "failed", which is the stage's
                            // end, and which `join` and `up` restart the whole daemon for).
                            if !warm.usable() {
                                report.state = "loading";
                            }
                        }
                        // The request's hold on the runtime goes before its slot does.
                        drop(shared);
                        active.fetch_sub(1, Ordering::AcqRel);
                    });
                }
                Ok(None) | Err(starlings_security::Error::Capacity) => (),
                Err(error) => return Err(security(error)),
            }
            thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    })?;
    set(status, "stopped");
    Ok(())
}

/// What one execution profile of a sample holds (`Backend` in `spec/control.schema.json`). A sample
/// with a longer one is no sample, and the heartbeat it is in does not count.
const PROFILE_MOST: usize = 128;
/// How a stage's sample says the places of its `StageRoute::reach` it has not reached (#1310): the
/// first of them, as many as a profile holds. There is one for each session.
pub fn reach_profile(unreached: &[std::net::SocketAddr]) -> String {
    let Some((first, more)) = unreached.split_first() else {
        return crate::routes::REACH_PROFILE.into();
    };
    let mut said = format!("{}{first}", crate::routes::UNREACHED_PROFILE);
    for place in more {
        let place = format!(",{place}");
        if said.len() + place.len() > PROFILE_MOST {
            break;
        }
        said += &place;
    }
    said
}
/// How a stage's sample names the plan it serves (`StageRoute::plan`) and what it loaded: its
/// layers, layout and whether FP8 matrices are held coded (#1297), and the places of a layer's
/// experts where its computer's memory keeps them (#194).
pub fn plan_profiles(
    plan: &starlings_protocol::Digest,
    layers: [u32; 2],
    layout: &str,
    fp8_coded: bool,
    kept: Option<crate::cluster_plan::Kept>,
) -> [String; 2] {
    [
        format!("{}{}", crate::routes::PLAN_PROFILE, plan.as_str()),
        format!(
            "{}{}..{}:{}{}{}",
            crate::routes::SERVES_PROFILE,
            layers[0],
            layers[1],
            if layout.is_empty() { "-" } else { layout },
            if fp8_coded { ":fp8-coded" } else { "" },
            kept.map_or(String::new(), |kept| format!(":places-{}", kept.places))
        ),
    ]
}
/// Whether the stage is advertised now (`qualify_sample`): a change is sent to the registry at
/// once, not at the next heartbeat (#1316: a stage that loads its engine again, and is ready
/// again, is known to the first machine within a moment, not up to 3 s later).
pub fn advertised(report: &Mutex<Status>) -> bool {
    report
        .lock()
        .is_ok_and(|r| matches!(r.state, "ready" | "serving"))
}
/// Advertise the warm stage only while it can take a request: its backend, its layer
/// sharding and the device memory the engine reported at prepare.
// ponytail: device bytes are the engine's prepare-time report, not a live NVML sample.
pub fn qualify_sample(
    report: &Mutex<Status>,
    route: &StageRoute,
    sample: &mut starlings_protocol::NodeCapabilities,
) {
    use starlings_protocol::*;
    let Ok(report) = report.lock() else { return };
    let (Some((_, free, total)), Some(family)) = (&report.device, &report.family) else {
        return;
    };
    if !matches!(report.state, "ready" | "serving") {
        return;
    }
    let (Ok(context), Ok(sessions)) = (
        BoundedU32::new(route.context_tokens),
        BoundedU32::new(route.sessions),
    ) else {
        return;
    };
    // (the first stage's; the coordinator reaches each at its route's own)
    if sample.backends.is_empty() {
        sample.state = NodeCapabilitiesState::Ready;
        sample.control_endpoint = format!("tls://{}", route.listen);
        sample.tensor_endpoint = format!("tls://{}", route.data_listen);
    }
    match (sample.memory_pools.iter_mut()).find(|pool| pool.pool_id == route.device_id) {
        // (the engine that was started last saw what the others had left)
        Some(pool) => pool.available_bytes = Decimal(pool.available_bytes.0.min(*free)),
        None => sample.memory_pools.push(MemoryPool {
            pool_id: route.device_id.clone(),
            kind: MemoryPoolKind::Device,
            total_bytes: Decimal(*total),
            available_bytes: Decimal(*free),
            reserved_bytes: Decimal(0),
            device_ids: vec![route.device_id.clone()],
        }),
    }
    // (#1297: and the plan it serves, and what it loaded, for the first machine to compare)
    let mut profiles = vec![route.execution_profile.clone()];
    // (#1310: and whether it reached where its requests connect)
    if !route.reach.is_empty() {
        profiles.push(reach_profile(&report.unreached));
    }
    if let Some(plan) = &route.plan {
        profiles.extend(plan_profiles(
            plan,
            route.layers,
            &route.layout,
            route.fp8_coded,
            route.kept,
        ));
    }
    let backend_id = match sample.backends.len() {
        0 => route.backend_id.clone(),
        n => format!("{}-{}", route.backend_id, n + 1),
    };
    sample.backends.push(Backend {
        backend_id,
        build_digest: route.executable_sha256.clone(),
        architectures: vec![family.clone()],
        execution_profiles: profiles,
        boundary_profiles: vec![route.boundary_profile.clone()],
        task_types: vec![BackendTaskTypes::Generate],
        layer_sharding: true,
        max_context_tokens: context,
        max_sessions: sessions,
        device_id: route.device_id.clone(),
        memory_pool_ids: vec![route.device_id.clone()],
    });
}

/// Whether a machine at `ip` may open a request on this stage: one where the cluster's coordinator
/// can be, or this host.
fn may_ask(ip: std::net::IpAddr, coordinators: &[std::net::IpAddr]) -> bool {
    ip.is_loopback() || coordinators.contains(&ip)
}

#[cfg(test)]
mod tests {
    /// #1310: a stage of the most sessions, whose next stage is not there yet, has a sample that
    /// the coordinator takes, whatever the addresses are.
    #[test]
    fn a_stage_that_reached_no_place_yet_has_a_sample() {
        use starlings_protocol::{FixtureMode, NodeCapabilities, byte_digest, decode, encode};
        let example = include_bytes!("../../../examples/node-capabilities.json");
        let mut node: NodeCapabilities = decode(example, FixtureMode::Simulation).unwrap();
        node.fixture = false;
        let digest = byte_digest(b"a test's record, not evidence");
        node.backends[0].build_digest = digest.clone();
        let kept = crate::cluster_plan::Kept {
            places: u32::MAX,
            host_bytes: 0,
        };
        let loaded = super::plan_profiles(&digest, [u32::MAX; 2], "mma12", true, Some(kept));
        let mut takes = |profile: String| {
            node.backends[0].execution_profiles = vec![profile];
            node.backends[0].execution_profiles.extend(loaded.clone());
            encode(&node, FixtureMode::Reject).is_ok()
        };
        let longest = "[ffff:ffff:ffff:ffff:ffff:ffff:ffff:ffff%4294967295]:6";
        for at in ["10.0.0.4:1", "192.168.100.100:2", longest] {
            for sessions in 1..=crate::pipeline::MAX_SESSIONS {
                let places: Vec<std::net::SocketAddr> = (0..sessions)
                    .map(|k| format!("{at}{:04}", 5000 + k).parse().unwrap())
                    .collect();
                let said = super::reach_profile(&places);
                let named = format!("{}{}", crate::routes::UNREACHED_PROFILE, places[0]);
                assert!(said.starts_with(&named), "{said}");
                assert!(takes(said.clone()), "{sessions} sessions: {said}");
            }
        }
        assert!(takes("x".repeat(super::PROFILE_MOST)));
        assert!(!takes("x".repeat(super::PROFILE_MOST + 1)));
    }
    /// #582: the first machine and the standby open requests on a stage, and no other machine.
    /// (Every machine of the daemon tests is at 127.0.0.1, which always may.)
    #[test]
    fn a_stage_takes_requests_from_either_coordinator() {
        let at = |ip: &str| ip.parse().unwrap();
        let coordinators = [at("10.0.0.4"), at("10.0.0.5")];
        for (ip, may) in [
            ("10.0.0.4", true),
            ("10.0.0.5", true),
            ("127.0.0.1", true),
            ("10.0.0.6", false),
            ("fd00::4", false),
        ] {
            assert_eq!(super::may_ask(at(ip), &coordinators), may, "{ip}");
        }
    }
}
