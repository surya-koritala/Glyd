//! `glyd cluster status`: the cluster as its coordinator sees it (`view`), on any of its
//! machines, in a table or as the record itself.
use super::view::{DownloadState, Link, Machine, Part, Phase, Placed, State, View};
use crate::{
    cluster::{Command, Reply, Result},
    up::gib,
};
use starlings_protocol::{MachineFacts, NetworkKind, Room};
use starlings_security::{
    Error, PrivateDir, admin_call,
    tokens::{CLUSTER_PATH, Coordinator, Why},
};
use std::{
    fmt::Write as _,
    io::{Read as _, Write as _},
    path::Path,
    time::Duration,
};

/// The coordinator's daemon leaves the view here, in its own private directory, when it is asked:
/// an answer of its control channel is a line, and this can be longer.
pub(crate) const VIEW_FILE: &str = "view.json";
const MOST_VIEW: u64 = 1 << 20;

/// `status [--json]` for the cluster whose `up` or `join` runs in `state`.
pub(crate) fn run(state: &Path, json: bool) -> Result<()> {
    let bytes = asked(state, CLUSTER_PATH, None)?;
    let view: View = serde_json::from_slice(&bytes)
        .map_err(|_| "the machine that coordinates runs another release of Glyd".to_owned())?;
    let text = match json {
        true => serde_json::to_string_pretty(&view).map_err(|e| e.to_string())? + "\n",
        false => {
            let joining = crate::up::joining(&state.join("coordinator")).filter(|j| j.open);
            let joining = joining.map(|j| j.words.replacen("JOINING:", "joining is", 1));
            words(&view) + &joining.map_or(String::new(), |said| format!("\n{said}\n"))
        }
    };
    let mut out = std::io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(|_| "OUTPUT_UNAVAILABLE".into())
}
/// Whether an `up` or a `join` keeps its cluster in `state`.
pub(crate) fn is_ours(state: &Path) -> bool {
    ["coordinator", "up.json", "join.json"]
        .iter()
        .any(|name| state.join(name).exists())
}

/// The record at `path`, from the coordinator of the cluster kept in `state`: what it tells the
/// holder of `key`, or its own operator and, of the cluster alone, any machine that joined.
pub(crate) fn asked(state: &Path, path: &str, key: Option<&str>) -> Result<Vec<u8>> {
    let coordinator = state.join("coordinator");
    let here = (key.is_none() && coordinator.exists()).then(|| of_daemon(&coordinator, path));
    if let Some(Ok(view)) = here {
        return Ok(view);
    }
    if let Some((worker, places)) = crate::up::coordinators_of(state) {
        if key.is_none() && path != CLUSTER_PATH {
            return Err(crate::trace::ELSEWHERE.into());
        }
        let state = PrivateDir::open(&worker)
            .map_err(|e| format!("{}: {}", worker.display(), crate::cluster::security_fs(e)))?;
        let mut why = String::new();
        for address in places {
            let way = Coordinator {
                state: &state,
                address,
            };
            match way.record(path, key.map(str::as_bytes)) {
                Ok(view) => return Ok(view),
                Err(fault) if fault.why == Why::Denied => return Err(fault.words),
                Err(fault) => why = format!("{}: {}", address.ip(), fault.words),
            }
        }
        return Err(format!(
            "no machine that coordinates this cluster answers ({why}); while the cluster still \
             forms, ask on the machine that `up` runs on"
        ));
    }
    if key.is_some() && coordinator.exists() {
        return Err(
            "--key-file is for a machine that joined: this one shows every request \
                    without it"
                .into(),
        );
    }
    Err(match here {
        Some(Err(why)) => format!(
            "the cluster of {} does not run here now ({why})",
            state.display()
        ),
        _ => format!(
            "no cluster in {}: `up` starts one, `join` joins one, and --state-dir names another \
             directory",
            state.display()
        ),
    })
}
/// What `call` says, asked again twice where the daemon did not answer in its time: a computer at
/// work can keep it from the second it has for that. Only for a call that changes nothing.
fn again<T>(
    mut call: impl FnMut() -> std::result::Result<T, Error>,
) -> std::result::Result<T, Error> {
    for wait in [200, 600] {
        match call() {
            Err(Error::Transport | Error::Busy) => std::thread::sleep(Duration::from_millis(wait)),
            said => return said,
        }
    }
    call()
}
fn of_daemon(coordinator: &Path, path: &str) -> Result<Vec<u8>> {
    let asks = Command::View { path: path.into() };
    let reply: Reply =
        again(|| admin_call(coordinator, &asks)).map_err(crate::cluster::security)?;
    if !reply.ok {
        return Err(reply.message);
    }
    let file = PrivateDir::open(coordinator)
        .and_then(|d| d.open_file(VIEW_FILE))
        .map_err(crate::cluster::security_fs)?;
    let mut view = Vec::new();
    file.take(MOST_VIEW)
        .read_to_end(&mut view)
        .map_err(|e| e.to_string())?;
    Ok(view)
}

/// A bar's worth of words for a machine, by its place among the cluster's.
pub(crate) fn name(machines: &[Machine], at: usize) -> String {
    let Some(machine) = machines.get(at) else {
        return "?".into();
    };
    let own = machine.facts.as_ref().map(|f| f.name.trim());
    let own = own.filter(|n| !n.is_empty());
    let own = own.map_or_else(|| short(machine), str::to_owned);
    let twice = |other: &Machine| {
        other
            .facts
            .as_ref()
            .is_some_and(|f| f.name.trim() == own && !own.is_empty())
    };
    // (two computers of one name are told apart)
    match machines.iter().filter(|m| twice(m)).count() {
        0 | 1 => own,
        _ => format!("{own} ({})", short(machine)),
    }
}
fn short(machine: &Machine) -> String {
    let node = machine.nodes.first().map(|n| n.to_string());
    node.map_or_else(String::new, |n| n.chars().take(8).collect())
}
fn of(room: Room) -> String {
    format!(
        "{} of {} free",
        gib(room.free).trim_end_matches(" GiB"),
        gib(room.total)
    )
}
pub(crate) fn rate(bits: u64) -> String {
    match bits {
        1_000_000_000.. => format!("{:.1} Gbit/s", bits as f64 / 1e9),
        _ => format!("{} Mbit/s", bits / 1_000_000),
    }
}
/// A time as people say one, never finer than it is known.
pub(crate) fn about(seconds: u64) -> String {
    match seconds {
        0..60 => format!("{} s", seconds.max(1).div_ceil(5) * 5),
        60..3600 => format!("{} min", seconds.div_ceil(60)),
        _ => format!("{} h {} min", seconds / 3600, seconds % 3600 / 60),
    }
}

/// The view for a terminal: the model, a table of the machines, what was measured between them,
/// and what is being fetched. Nothing in it is wider than what a machine says of itself.
pub(crate) fn words(view: &View) -> String {
    let mut out = String::new();
    let machines = &view.machines;
    for model in &view.models {
        let _ = writeln!(out, "{}", model_words(machines, model));
    }
    if view.models.is_empty() {
        let _ = writeln!(out, "No model runs yet: the cluster forms.");
    }
    let rows: Vec<[String; 5]> =
        std::iter::once(["MACHINE", "STATE", "HOLDS", "MEMORY", "GPU"].map(str::to_owned))
            .chain((0..machines.len()).map(|at| row(view, at)))
            .collect();
    let _ = write!(out, "\n{}", table(&rows));
    for (at, machine) in machines.iter().enumerate() {
        for line in more(view, at, machine) {
            let _ = writeln!(out, "{}: {line}", name(machines, at));
        }
    }
    for link in &view.links {
        if let Some(line) = link_words(machines, link) {
            let _ = writeln!(out, "{line}");
        }
    }
    out
}
/// Rows as columns, each as wide as its widest cell.
pub(crate) fn table<const N: usize>(rows: &[[String; N]]) -> String {
    let widest = |c: usize| rows.iter().map(|r| r[c].chars().count()).max().unwrap_or(0);
    let widths: [usize; N] = std::array::from_fn(widest);
    let mut out = String::new();
    for row in rows {
        let mut line = String::new();
        for (cell, width) in row.iter().zip(&widths) {
            let _ = write!(line, "{cell:width$}  ");
        }
        let _ = writeln!(out, "{}", line.trim_end());
    }
    out
}
fn model_words(machines: &[Machine], model: &Placed) -> String {
    let phase = match &model.phase {
        Phase::Ready => "ready".to_owned(),
        Phase::Loading { ready, of } => format!("loading, {ready} of {of} parts are ready"),
        Phase::Lost { machines: lost } => format!(
            "stopped: {} does not answer",
            lost.iter()
                .map(|&m| name(machines, m))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let level = match model.level.as_str() {
        "" => String::new(),
        level => format!(" ({level})"),
    };
    let waiting = match model.waiting {
        0 => String::new(),
        n => format!(", {n} waiting"),
    };
    format!(
        "{}{level}: {phase}\n{} layers in {} parts, context {}, {} of {} requests at once{waiting}",
        model.model,
        model.layers,
        model.parts.len(),
        model.context,
        model.running,
        model.sessions,
    )
}
fn parts_of(view: &View, at: usize) -> impl Iterator<Item = &Part> {
    let parts = view.models.iter().flat_map(|m| &m.parts);
    parts.filter(move |p| p.machine == Some(at))
}
fn row(view: &View, at: usize) -> [String; 5] {
    let machine = &view.machines[at];
    let marks = match (machine.coordinates, machine.stands_by) {
        (true, _) => " (coordinates)",
        (_, true) => " (stands by)",
        _ => "",
    };
    let state = match (machine.state, machine.heard_ms) {
        (State::Alive, _) => "alive".into(),
        (State::Leaving, _) => "leaving".into(),
        (State::Silent, Some(ms)) => format!("silent for {}", about(ms / 1000)),
        (State::Silent, None) => "silent".into(),
    };
    let holds: Vec<String> = parts_of(view, at)
        .map(|p| {
            let loads = if p.ready { "" } else { ", loading" };
            let [first, end] = p.layers;
            format!("layers {first} to {}, {}{loads}", end - 1, gib(p.bytes))
        })
        .collect();
    let facts = machine.facts.as_ref();
    let gpus: Vec<String> = facts.map_or_else(Vec::new, |f| f.gpus.iter().map(gpu_words).collect());
    let or = |text: String| if text.is_empty() { "-".into() } else { text };
    [
        format!("{}{marks}", name(&view.machines, at)),
        state,
        or(holds.join("; ")),
        or(facts.and_then(|f| f.memory).map_or_else(String::new, of)),
        or(gpus.join("; ")),
    ]
}
fn gpu_words(gpu: &starlings_protocol::GpuFacts) -> String {
    let mut said = vec![gpu.name.clone()];
    said.extend(gpu.memory.map(of));
    said.extend(gpu.load.map(|l| format!("{l}% busy")));
    said.extend(gpu.heat.map(|h| format!("{h} C")));
    said.extend(gpu.watts.map(|w| format!("{w} W")));
    said.retain(|s| !s.is_empty());
    said.join(", ")
}
/// What is worth a line of its own: a download, another release, a network slower than a cable,
/// memory on the disk.
fn more(view: &View, at: usize, machine: &Machine) -> Vec<String> {
    let mut lines: Vec<String> = machine.away.clone().into_iter().collect();
    lines.extend(machine.downloads.iter().filter_map(download));
    let Some(facts) = &machine.facts else {
        return lines;
    };
    if !facts.release.is_empty() && facts.release != view.release {
        lines.push(format!(
            "runs Glyd {}, the machine that coordinates {}: install the same on both",
            facts.release, view.release
        ));
    }
    lines.extend(swaps(facts));
    if view.machines.len() > 1 && only_wifi(facts) && parts_of(view, at).next().is_some() {
        lines.push("is on Wi-Fi alone: a cable makes every reply faster".into());
    }
    lines
}
/// More than a tenth of the memory's size is on the disk: what runs there is slow.
fn swaps(facts: &MachineFacts) -> Option<String> {
    let (swap, memory) = (facts.swap?, facts.memory?);
    let used = swap.total - swap.free;
    (used > memory.total / 10).then(|| {
        format!(
            "{} of its memory is on the disk: close other programs there",
            gib(used)
        )
    })
}
fn only_wifi(facts: &MachineFacts) -> bool {
    !facts.networks.is_empty() && facts.networks.iter().all(|n| n.kind == NetworkKind::Wifi)
}
fn download(d: &super::view::Download) -> Option<String> {
    if d.state == DownloadState::Done {
        return None;
    }
    let total = d.total.filter(|t| *t > 0);
    let mut line = format!("fetches {}: ", d.model);
    line += &match total {
        Some(total) => format!(
            "{}%, {} of {}",
            d.done.min(total) * 100 / total,
            gib(d.done),
            gib(total)
        ),
        None => gib(d.done),
    };
    match (d.state, d.bytes_per_second) {
        (DownloadState::Stalled, _) => line += ", nothing came for a while",
        (_, Some(rate)) if rate > 0 => {
            let _ = write!(line, ", {:.0} MB/s", rate as f64 / 1e6);
            if let Some(total) = total {
                let left = total.saturating_sub(d.done) / rate;
                let _ = write!(line, ", about {} left", about(left));
            }
        }
        _ => (),
    }
    Some(line)
}
fn link_words(machines: &[Machine], link: &Link) -> Option<String> {
    let mut said = Vec::new();
    said.extend(link.bits_per_second.map(rate));
    said.extend(
        link.round_trip_us
            .map(|us| format!("{:.2} ms there and back", us as f64 / 1000.0)),
    );
    (!said.is_empty()).then(|| {
        format!(
            "{} to {}: {}",
            name(machines, link.from),
            name(machines, link.to),
            said.join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::view::Download;
    use starlings_protocol::{GpuFacts, NetworkFacts};

    /// A daemon that did not answer in its time is asked three times in all; one that refused, once.
    #[test]
    fn a_busy_computer_is_asked_again() {
        let asked = |says: &dyn Fn(u32) -> std::result::Result<u32, Error>| {
            let mut calls = 0;
            let said = again(|| {
                calls += 1;
                says(calls)
            });
            (said.ok(), calls)
        };
        assert_eq!(asked(&Ok), (Some(1), 1));
        assert_eq!(
            asked(&|n| if n < 3 { Err(Error::Transport) } else { Ok(n) }),
            (Some(3), 3)
        );
        assert_eq!(asked(&|_| Err(Error::Busy)), (None, 3));
        assert_eq!(asked(&|_| Err(Error::Denied)), (None, 1));
    }

    const GIB: u64 = 1 << 30;
    fn machine(name: &str, state: State) -> Machine {
        Machine {
            nodes: vec!["0a1b2c3d-0000-4000-8000-000000000001".parse().unwrap()],
            state,
            coordinates: false,
            stands_by: false,
            facts: Some(MachineFacts {
                name: name.into(),
                release: "1.2.3".into(),
                memory: Some(Room {
                    total: 64 * GIB,
                    free: 40 * GIB,
                }),
                gpus: vec![GpuFacts {
                    name: "A card".into(),
                    memory: Some(Room {
                        total: 16 * GIB,
                        free: 5 * GIB,
                    }),
                    load: Some(97),
                    heat: Some(61),
                    watts: Some(240),
                }],
                networks: vec![NetworkFacts {
                    kind: NetworkKind::Ethernet,
                    ..NetworkFacts::default()
                }],
                ..MachineFacts::default()
            }),
            heard_ms: Some(1200),
            away: None,
            downloads: Vec::new(),
        }
    }
    fn view() -> View {
        let digest = starlings_protocol::byte_digest(b"plan");
        let node = |k| {
            format!("0a1b2c3d-0000-4000-8000-00000000000{k}")
                .parse()
                .unwrap()
        };
        let part = |k: usize, layers, ready| Part {
            node: node(k + 1),
            machine: Some(k),
            layers,
            bytes: 9 * GIB,
            device: "cuda:0".into(),
            ready,
        };
        let mut first = machine("atlas", State::Alive);
        first.coordinates = true;
        View {
            cluster: "0a1b2c3d-0000-4000-8000-0000000000ff".parse().unwrap(),
            release: "1.2.3".into(),
            coordinator: Some(0),
            machines: vec![first, machine("borealis", State::Alive)],
            links: vec![Link {
                from: 0,
                to: 1,
                bits_per_second: Some(9_400_000_000),
                round_trip_us: Some(310),
            }],
            models: vec![Placed {
                id: digest,
                model: "a/model".into(),
                level: "penguin".into(),
                context: 8192,
                sessions: 4,
                running: 1,
                waiting: 0,
                phase: Phase::Loading { ready: 1, of: 2 },
                layers: 32,
                parts: vec![part(0, [0, 20], true), part(1, [20, 32], false)],
            }],
            at_ms: 0,
        }
    }

    #[test]
    fn the_table_says_who_holds_what() {
        let mut view = view();
        let text = words(&view);
        assert_eq!(
            text,
            "a/model (penguin): loading, 1 of 2 parts are ready\n\
             32 layers in 2 parts, context 8192, 1 of 4 requests at once\n\n\
             MACHINE              STATE  HOLDS                              MEMORY                 GPU\n\
             atlas (coordinates)  alive  layers 0 to 19, 9.0 GiB            40.0 of 64.0 GiB free  \
             A card, 5.0 of 16.0 GiB free, 97% busy, 61 C, 240 W\n\
             borealis             alive  layers 20 to 31, 9.0 GiB, loading  40.0 of 64.0 GiB free  \
             A card, 5.0 of 16.0 GiB free, 97% busy, 61 C, 240 W\n\
             atlas to borealis: 9.4 Gbit/s, 0.31 ms there and back\n"
        );
        // what a machine is that no longer answers, and the model with it
        view.models[0].phase = Phase::Lost { machines: vec![1] };
        view.machines[1].state = State::Silent;
        view.machines[1].heard_ms = Some(75_000);
        view.machines[1].away = Some("its program ended, 75 s ago".into());
        let text = words(&view);
        let why = "\nborealis: its program ended, 75 s ago\n";
        assert!(text.contains(why), "{text}");
        assert!(text.contains("stopped: borealis does not answer"), "{text}");
        assert!(text.contains("silent for 2 min"), "{text}");
        view.models[0].phase = Phase::Ready;
        view.models[0].waiting = 3;
        let text = words(&view);
        assert!(text.contains("penguin): ready"), "{text}");
        assert!(text.contains("requests at once, 3 waiting"), "{text}");
    }

    /// Two computers of one name are told apart, one that says nothing is known by its number,
    /// and a cluster that forms has no model yet.
    #[test]
    fn machines_without_a_name_of_their_own_are_told_apart() {
        let mut view = view();
        view.models.clear();
        view.links.clear();
        view.machines[1] = machine("atlas", State::Alive);
        view.machines[1].nodes = vec!["9f000000-0000-4000-8000-000000000001".parse().unwrap()];
        let mut third = machine("", State::Leaving);
        third.facts = None;
        view.machines.push(third);
        let text = words(&view);
        assert!(text.starts_with("No model runs yet"), "{text}");
        for part in [
            "atlas (0a1b2c3d) (coordinates)",
            "atlas (9f000000)",
            "\n0a1b2c3d",
            "leaving",
        ] {
            assert!(text.contains(part), "{part}: {text}");
        }
    }

    #[test]
    fn what_needs_a_hand_has_a_line() {
        let mut view = view();
        let facts = view.machines[1].facts.as_mut().unwrap();
        facts.release = "1.2.4".into();
        facts.swap = Some(Room {
            total: 20 * GIB,
            free: 10 * GIB,
        });
        facts.networks[0].kind = NetworkKind::Wifi;
        let running = |done, rate, state| Download {
            model: "a/model".into(),
            done,
            total: Some(10 * GIB),
            bytes_per_second: rate,
            state,
        };
        view.machines[1].downloads = vec![
            running(4 * GIB, Some(100_000_000), DownloadState::Running),
            running(5 * GIB, None, DownloadState::Stalled),
            running(10 * GIB, None, DownloadState::Done),
        ];
        let text = words(&view);
        for line in [
            "borealis: fetches a/model: 40%, 4.0 GiB of 10.0 GiB, 100 MB/s, about 2 min left\n",
            "borealis: fetches a/model: 50%, 5.0 GiB of 10.0 GiB, nothing came for a while\n",
            "borealis: runs Glyd 1.2.4, the machine that coordinates 1.2.3: install the same on both\n",
            "borealis: 10.0 GiB of its memory is on the disk: close other programs there\n",
            "borealis: is on Wi-Fi alone: a cable makes every reply faster\n",
        ] {
            assert!(text.contains(line), "{line}: {text}");
        }
        assert!(!text.contains("atlas: "), "{text}");
        assert!(!text.contains("100%"), "{text}");
    }

    /// Nothing another machine says makes the table fail.
    #[test]
    fn a_view_that_does_not_add_up_is_shown() {
        let mut view = view();
        view.links[0].to = 9;
        view.models[0].parts[1].machine = None;
        view.models[0].phase = Phase::Lost { machines: vec![7] };
        assert!(words(&view).contains("stopped: ? does not answer"));
        view.machines.clear();
        assert!(words(&view).contains("MACHINE"));
    }

    #[test]
    fn times_and_rates_are_said_as_people_say_them() {
        let said: Vec<String> = [0, 4, 6, 59, 60, 61, 3600, 7265].map(about).into();
        let right = [
            "5 s",
            "5 s",
            "10 s",
            "60 s",
            "1 min",
            "2 min",
            "1 h 0 min",
            "2 h 1 min",
        ];
        assert_eq!(said, right);
        assert_eq!(
            [rate(950_000_000), rate(2_500_000_000)],
            ["950 Mbit/s", "2.5 Gbit/s"]
        );
    }
}
