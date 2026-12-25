//! GLYD_PROF=1 (a development build's): the executor's own per-operation GPU timing, with no external profiler. Every pass records a CUDA event after each
//! operation (`Dyn::mark`: inside the step's graph where the pass is a graph's replay, each graph with its own events), and after the pass the times between
//! them are added here by the operation's label, per kind of pass: decode rows alone, a prompt's chunks alone, or both in one pass. Each call of the scheduler's
//! step (`ModelStep::decode`, `round`, `prefill`, `prefill_many`; `Dyn::step` and `Dyn::prefill` where no scheduler runs, as `run`) is timed on the host
//! too: its wall time, the GPU time of its passes, the rest (the host's work, the copies and the waits around the passes) and the time between one call's
//! end and the next one's start (the scheduler, the sampler, the server).
//!
//! Beside the times it gives the kernels launched (src/launches.rs): a pass's, each operation's, and a layer's of each kind of layer the model has (`Kind`: its mixer and
//! what follows it) with the same operations' times. A step that replays its graph launches the kernels captured in it as the graph's nodes: they are counted from the
//! capture, and the output says how many of a pass's were such nodes. What is launched between two passes' operations (the sampler's candidates, the cache's copies out)
//! is no operation's and is given apart; what a graph's step launches before its graph (the embedding's rows) is counted and has no time.
//!
//! What it reads: an eager pass's operation is timed from the event after the operation before it, so its time holds the GPU waiting for the host to queue
//! it where the host is slower than the GPU (`queued_ms`, the host's time to queue the pass, says when that is so); a graph's are the GPU's own. The events
//! add a little to every pass (a graph's event nodes, an eager pass's records). `serve` hands the figures out at `GET /v1/glyd/prof` (`?reset=1` starts
//! again); `bench` reads them around each load's measured rounds and prints them under the load; `run` prints them when it ends.
//!
//! A served model's steps have two more figures (src/dynamic/rows.rs `Gaps`): the GPU's time from a step's first work to its last, and the GPU's idle time
//! before the step, from the step before's last work to its first (the host's work between steps as the GPU waits for it). A step launched before the step
//! before it is read (`ModelStep::launch`, a step that overlaps) is timed by those alone: its call is the host's time in `launch` and `finish`, and a graph's
//! replay is timed by operation only where no later step was launched before it was read (the graph's events are each replay's).

use crate::launches::Replays;
use serde_json::{json, Value};
use std::sync::Mutex;
use std::time::Instant;

/// Whether GLYD_PROF=1 asks for the profile (a development build's; read once, and every launch counted from then on: the engine reads it as it is made, before its
/// graphs are captured).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::tune!("GLYD_PROF").is_some_and(|v| v == "1");
        if on {
            crate::dev::count_launches();
        }
        on
    })
}

/// A kind of layer: its mixer and what follows it ("attention", "experts"), either empty where the layer has none.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Kind {
    pub mixer: &'static str,
    pub body: &'static str,
}

impl Kind {
    fn words(&self) -> String {
        match (self.mixer, self.body) {
            ("", "") => "neither a mixer nor an MLP".to_string(),
            (one, "") | ("", one) => one.to_string(),
            (m, b) => format!("{m} and {b}"),
        }
    }
}

/// The event recorded after an operation of a pass (`Dyn::mark`), `E` an event of the GPU's (a test's: a time).
pub struct Mark<E = crate::dev::Ev> {
    pub what: &'static str,
    /// The layer the operation is of, by its place and kind (None: before the layers or after them).
    pub layer: Option<(usize, Kind)>,
    /// The kernels launched since the mark before it: the operation's.
    pub launches: u32,
    pub ev: E,
}

/// An operation of a pass, from the mark before its own to its own.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Span {
    pub op: &'static str,
    pub layer: Option<(usize, Kind)>,
    pub ms: f64,
    pub launches: u32,
}

/// The label of what a step launches before the graph it replays: the graph's events do not time it.
const BEFORE_GRAPH: &str = "embedding (before the graph: counted, not timed)";

/// What a pass's marks say: its operations in order, the graphs it replayed, and the kernels launched before its first mark (since the last mark of the pass before it).
#[derive(Default, Debug)]
pub struct Stages {
    pub spans: Vec<Span>,
    pub replays: Replays,
    pub outside: u32,
}

impl Stages {
    /// The stages of `marks`, recorded in order on one stream, `ms` the time between two events.
    pub(crate) fn of<E>(marks: &[&Mark<E>], replays: Replays, ms: impl Fn(&E, &E) -> crate::ffi::Result<f64>) -> crate::ffi::Result<Stages> {
        let mut spans = Vec::with_capacity(marks.len());
        for w in marks.windows(2) {
            spans.push(Span { op: w[1].what, layer: w[1].layer, ms: ms(&w[0].ev, &w[1].ev)?, launches: w[1].launches });
        }
        Ok(Stages { spans, replays, outside: marks.first().map_or(0, |m| m.launches) })
    }

    /// The same of a step that replayed its own graph, whose marks are the graph's: `outside` the kernels launched before the step, `loose` those the step launched
    /// before the graph.
    pub(crate) fn of_graph(mut self, outside: u32, loose: u32) -> Stages {
        self.outside += outside;
        if loose > 0 {
            self.spans.insert(0, Span { op: BEFORE_GRAPH, layer: None, ms: 0.0, launches: loose });
        }
        self
    }

    /// The GPU's time in the operations (ms).
    pub fn gpu(&self) -> f64 {
        self.spans.iter().map(|x| x.ms).sum()
    }

    /// Each operation's time (ms), a label more than once summed, in the order first seen.
    pub fn ops(&self) -> Vec<(&'static str, f64)> {
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for x in &self.spans {
            match out.iter_mut().find(|(k, _)| *k == x.op) {
                Some(o) => o.1 += x.ms,
                None => out.push((x.op, x.ms)),
            }
        }
        out
    }
}

/// A kind of pass, or of step: the rows that decode in it and its prompt tokens (rounded up to a power of two, at least 64: chunks of about one size together).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Key {
    pub rows: usize,
    pub prompt: usize,
}

impl Key {
    pub fn of(rows: usize, prompt: usize) -> Key {
        Key { rows, prompt: if prompt == 0 { 0 } else { prompt.next_power_of_two().max(64) } }
    }

    fn words(&self) -> String {
        let rows = |r: usize| format!("{r} row{}", if r == 1 { "" } else { "s" });
        let prompt = |p: usize| if p <= 64 { "up to 64 prompt tokens".to_string() } else { format!("{}-{p} prompt tokens", p / 2 + 1) };
        match (self.rows, self.prompt) {
            (r, 0) => format!("decode, {}", rows(r)),
            (0, p) => format!("prompt, {}", prompt(p)),
            (r, p) => format!("decode {} with {}", rows(r), prompt(p)),
        }
    }
}

/// Each operation's time (ms) and kernel launches, in the order first seen.
#[derive(Default)]
struct Ops(Vec<(&'static str, f64, u64)>);

impl Ops {
    fn add(&mut self, x: &Span) {
        match self.0.iter_mut().find(|o| o.0 == x.op) {
            Some(o) => (o.1, o.2) = (o.1 + x.ms, o.2 + x.launches as u64),
            None => self.0.push((x.op, x.ms, x.launches as u64)),
        }
    }

    fn ms(&self) -> f64 {
        self.0.iter().map(|o| o.1).sum()
    }

    fn launches(&self) -> u64 {
        self.0.iter().map(|o| o.2).sum()
    }
}

/// One kind of pass's sums: passes, those that were a graph's replay, the pieces' graphs replayed (src/dynamic/pieces.rs), prompt tokens, the attention's decode calls (a launch
/// of the parts kernel or a call of the library's decode; a graph's as it was captured), the GPU's time, the host's time to queue the ones not a whole graph's, each
/// operation's time and launches, those of each kind of layer (with the layers of it run), the kernels that were nodes of a graph replayed, and those launched between the
/// passes (`outsides` of them told).
#[derive(Default)]
struct Passes {
    n: u64,
    graphs: u64,
    pieces: u64,
    tokens: u64,
    calls: u64,
    gpu: f64,
    queued: f64,
    ops: Ops,
    kinds: Vec<(Kind, u64, Ops)>,
    nodes: u64,
    outsides: u64,
    outside: u64,
}

/// One kind of step's sums (ms): calls, their wall time, their passes' GPU time, and the time before each since the call before it ended (`gaps` of them); the GPU's own
/// time of the steps and its idle time before them, by the events at their first and last work (`timed` of them, `idles` with an idle time).
#[derive(Default)]
struct Steps {
    n: u64,
    wall: f64,
    gpu: f64,
    between: f64,
    gaps: u64,
    timed: u64,
    busy: f64,
    idles: u64,
    idle: f64,
    /// Each idle time (ms), for the median: a step after the server waited for requests has the wait in its idle time, which the mean holds and the median does not.
    idle_each: Vec<f32>,
}

/// The median of `v` (0 where empty).
pub(crate) fn median(v: &[f32]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut v = v.to_vec();
    v.sort_by(f32::total_cmp);
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m] as f64
    } else {
        (v[m - 1] as f64 + v[m] as f64) / 2.0
    }
}

#[derive(Default)]
struct Acc {
    passes: Vec<(Key, Passes)>,
    steps: Vec<(Key, Steps)>,
    /// The GPU time of the passes of the step being timed, the end of the last step, and whether a step is being timed (a step within a step is not timed again).
    step_gpu: f64,
    last_end: Option<Instant>,
    in_step: bool,
    /// How the recurrent states are written, in words (`states`).
    states: String,
}

static ACC: Mutex<Option<Acc>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Acc) -> R) -> R {
    let mut g = ACC.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(Acc::default))
}

fn entry<T: Default>(v: &mut Vec<(Key, T)>, k: Key) -> &mut T {
    let i = match v.iter().position(|(x, _)| *x == k) {
        Some(i) => i,
        None => {
            v.push((k, T::default()));
            v.len() - 1
        }
    };
    &mut v[i].1
}

/// A pass of `rows` decode rows and `prompt` prompt tokens: its operations (`st`), whether it was a graph's replay, the host's time to queue it (ms; None for a replay),
/// its attention's decode calls, and the pieces' graphs it replayed.
pub fn pass(rows: usize, prompt: usize, st: &Stages, graph: bool, queued: Option<f64>, calls: usize, pieces: usize) {
    let gpu = st.gpu();
    with(|a| {
        if a.in_step {
            a.step_gpu += gpu;
        }
        // (the first pass counted: what was launched before it is the loading's, or a pass's of before the figures started again)
        let first = a.passes.is_empty();
        let p = entry(&mut a.passes, Key::of(rows, prompt));
        (p.n, p.graphs, p.tokens, p.gpu, p.queued, p.calls) =
            (p.n + 1, p.graphs + graph as u64, p.tokens + prompt as u64, p.gpu + gpu, p.queued + queued.unwrap_or(0.0), p.calls + calls as u64);
        p.pieces += pieces as u64;
        p.nodes += st.replays.kernels as u64;
        if !first {
            (p.outsides, p.outside) = (p.outsides + 1, p.outside + st.outside as u64);
        }
        // (a pass runs its layers one after another: a span of another layer than the one before it begins that layer)
        let mut last = None;
        for x in &st.spans {
            p.ops.add(x);
            if let Some((l, kind)) = x.layer {
                let i = p.kinds.iter().position(|k| k.0 == kind).unwrap_or_else(|| {
                    p.kinds.push((kind, 0, Ops::default()));
                    p.kinds.len() - 1
                });
                p.kinds[i].1 += (last != Some(l)) as u64;
                p.kinds[i].2.add(x);
            }
            last = x.layer.map(|l| l.0);
        }
    });
}

/// A step being timed (`begin`): when it began. None where the profile is off or a step is being timed already. One that ends without `end` (an error) is not counted.
pub struct Step(Instant);

impl Drop for Step {
    fn drop(&mut self) {
        with(|a| a.in_step = false);
    }
}

/// The start of a step's call (None: not timed).
pub fn begin() -> Option<Step> {
    if !on() {
        return None;
    }
    with(|a| {
        if a.in_step {
            return None;
        }
        (a.in_step, a.step_gpu) = (true, 0.0);
        Some(Step(Instant::now()))
    })
}

/// The end of the step `s` began, of `rows` decode rows and `prompt` prompt tokens.
pub fn end(s: Option<Step>, rows: usize, prompt: usize) {
    let Some(t0) = s.as_ref().map(|s| s.0) else { return };
    let now = Instant::now();
    with(|a| {
        let (gpu, last) = (a.step_gpu, a.last_end);
        (a.in_step, a.step_gpu, a.last_end) = (false, 0.0, Some(now));
        let st = entry(&mut a.steps, Key::of(rows, prompt));
        (st.n, st.wall, st.gpu) = (st.n + 1, st.wall + now.duration_since(t0).as_secs_f64() * 1e3, st.gpu + gpu);
        if let Some(l) = last.filter(|&l| l <= t0) {
            (st.between, st.gaps) = (st.between + t0.duration_since(l).as_secs_f64() * 1e3, st.gaps + 1);
        }
    });
}

/// A step of `rows` decode rows and `prompt` prompt tokens timed by its events (src/dynamic/rows.rs `Gaps`): the GPU's time from its first work to its last, and
/// its idle time before it (None: no step before it was timed).
pub fn gpu_times(rows: usize, prompt: usize, busy: f64, idle: Option<f64>) {
    with(|a| {
        let st = entry(&mut a.steps, Key::of(rows, prompt));
        (st.timed, st.busy) = (st.timed + 1, st.busy + busy);
        if let Some(i) = idle {
            (st.idles, st.idle) = (st.idles + 1, st.idle + i);
            st.idle_each.push(i as f32);
        }
    });
}

/// A step launched to be read later (`ModelStep::launch`): its host's time in `launch` and `finish` (ms) and its pass's GPU time by operation (0 where not taken); the
/// time before each call is not counted (the calls of two steps interleave).
pub fn launched(rows: usize, prompt: usize, call: f64, gpu: f64) {
    with(|a| {
        let st = entry(&mut a.steps, Key::of(rows, prompt));
        (st.n, st.wall, st.gpu) = (st.n + 1, st.wall + call, st.gpu + gpu);
    });
}

/// How the model's recurrent states are written, said as its sequences' rooms are made (src/dynamic/held_rows.rs `Held::say`): the profile's first line.
pub fn states(how: String) {
    with(|a| a.states = how);
}

/// The figures so far, as JSON (every time a mean: a pass's or a call's, ms); with `reset` they start again.
pub fn snapshot(reset: bool) -> Value {
    let r3 = |x: f64| (x * 1000.0).round() / 1000.0;
    // (an operation of one layer is a few microseconds)
    let r4 = |x: f64| (x * 10000.0).round() / 10000.0;
    with(|a| {
        let mut passes: Vec<&(Key, Passes)> = a.passes.iter().collect();
        passes.sort_by_key(|x| x.0);
        let mut steps: Vec<&(Key, Steps)> = a.steps.iter().collect();
        steps.sort_by_key(|x| x.0);
        let v = json!({
            "states": a.states,
            "passes": passes.iter().map(|(k, p)| {
                let n = p.n.max(1) as f64;
                let eager = (p.n - p.graphs).max(1) as f64;
                json!({"kind": k.words(), "rows": k.rows, "prompt_tokens": r3(p.tokens as f64 / n), "passes": p.n, "graphs": p.graphs, "pieces": r3(p.pieces as f64 / n),
                    "decode_calls": r3(p.calls as f64 / n),
                    "launches": r3(p.ops.launches() as f64 / n), "launches_in_graphs": r3(p.nodes as f64 / n),
                    "launches_between_passes": if p.outsides > 0 { json!(r3(p.outside as f64 / p.outsides as f64)) } else { Value::Null },
                    "gpu_ms": r3(p.gpu / n), "queued_ms": if p.graphs < p.n { json!(r3(p.queued / eager)) } else { Value::Null },
                    "ops": p.ops.0.iter().map(|(op, ms, l)| json!({"op": op, "ms": r3(ms / n), "share": r3(if p.gpu > 0.0 { ms / p.gpu } else { 0.0 }),
                        "launches": r3(*l as f64 / n)})).collect::<Vec<_>>(),
                    "layers": p.kinds.iter().map(|(kind, layers, ops)| {
                        let of = (*layers).max(1) as f64;
                        json!({"kind": kind.words(), "layers": r3(*layers as f64 / n), "ms": r4(ops.ms() / of), "launches": r3(ops.launches() as f64 / of),
                            "ops": ops.0.iter().map(|(op, ms, l)| json!({"op": op, "ms": r4(ms / of), "launches": r3(*l as f64 / of)})).collect::<Vec<_>>()})
                    }).collect::<Vec<_>>()})
            }).collect::<Vec<_>>(),
            "steps": steps.iter().map(|(k, s)| {
                let n = s.n.max(1) as f64;
                json!({"kind": k.words(), "calls": s.n, "wall_ms": r3(s.wall / n), "gpu_ms": r3(s.gpu / n), "host_ms": r3((s.wall - s.gpu) / n),
                    "between_ms": if s.gaps > 0 { json!(r3(s.between / s.gaps as f64)) } else { Value::Null },
                    "step_gpu_ms": if s.timed > 0 { json!(r3(s.busy / s.timed as f64)) } else { Value::Null },
                    "gpu_idle_before_ms": if s.idles > 0 { json!(r3(s.idle / s.idles as f64)) } else { Value::Null },
                    "gpu_idle_before_median_ms": if s.idles > 0 { json!(r3(median(&s.idle_each))) } else { Value::Null }})
            }).collect::<Vec<_>>(),
        });
        if reset {
            *a = Acc { last_end: a.last_end, states: std::mem::take(&mut a.states), ..Acc::default() };
        }
        v
    })
}

/// The figures of `snapshot` as lines to read: each kind of pass with its GPU time and its operations' (the largest first), then each kind of step.
pub fn text(v: &Value) -> String {
    let f = |x: &Value| x.as_f64().unwrap_or(0.0);
    let mut out = String::new();
    let passes = v["passes"].as_array().map_or(&[][..], |a| a.as_slice());
    if passes.is_empty() {
        return "GPU profile: no pass ran\n".to_string();
    }
    out.push_str(
        "GPU profile (GLYD_PROF=1), by operation: ms a pass, its share, its kernel launches a pass (events after each; a graph's own where the pass replays one):\n",
    );
    if let Some(how) = v["states"].as_str().filter(|s| !s.is_empty()) {
        out.push_str(&format!("recurrent states: {how}\n"));
    }
    // (a mean: whole where every pass has the same count)
    let count = |x: f64| if (x - x.round()).abs() < 0.05 { format!("{x:.0}") } else { format!("{x:.1}") };
    for p in passes {
        let (n, graphs) = (p["passes"].as_u64().unwrap_or(0), p["graphs"].as_u64().unwrap_or(0));
        let how = match graphs {
            0 => "eager".to_string(),
            g if g == n => "its graph".to_string(),
            g => format!("{g} in a graph"),
        };
        let (prompt, calls, pieces) = (f(&p["prompt_tokens"]), f(&p["decode_calls"]), f(&p["pieces"]));
        let (launches, nodes) = (f(&p["launches"]), f(&p["launches_in_graphs"]));
        out.push_str(&format!(
            "{}: {n} passes ({how}){}; GPU {:.3} ms a pass{}{}{}{}{}\n",
            p["kind"].as_str().unwrap_or(""),
            if prompt > 0.0 { format!(", {prompt:.0} prompt tokens on average") } else { String::new() },
            f(&p["gpu_ms"]),
            p["queued_ms"].as_f64().map_or(String::new(), |q| format!(" (the host queued one not a graph's in {q:.3} ms)")),
            if calls > 0.0 { format!("; {calls:.0} attention decode calls a pass") } else { String::new() },
            if pieces > 0.0 { format!("; {pieces:.1} piece graphs replayed a pass") } else { String::new() },
            match launches > 0.0 {
                true if nodes > 0.0 => format!("; {} kernel launches a pass, {} of them the nodes of a graph replayed", count(launches), count(nodes)),
                true => format!("; {} kernel launches a pass", count(launches)),
                false => String::new(),
            },
            p["launches_between_passes"].as_f64().filter(|&x| x > 0.0).map_or(String::new(), |x| format!(", and {} between it and the pass before", count(x)))
        ));
        let mut ops: Vec<&Value> = p["ops"].as_array().map_or(Vec::new(), |a| a.iter().collect());
        ops.sort_by(|a, b| f(&b["ms"]).total_cmp(&f(&a["ms"])));
        for o in ops {
            out.push_str(&format!(
                "  {:>9.3} {:>5.1}% {:>6}  {}\n",
                f(&o["ms"]),
                100.0 * f(&o["share"]),
                count(f(&o["launches"])),
                o["op"].as_str().unwrap_or("")
            ));
        }
        for k in p["layers"].as_array().map_or(&[][..], |a| a.as_slice()) {
            out.push_str(&format!(
                "  a layer of {} ({} a pass): {:.3} ms, {} launches\n",
                k["kind"].as_str().unwrap_or(""),
                count(f(&k["layers"])),
                f(&k["ms"]),
                count(f(&k["launches"]))
            ));
            for o in k["ops"].as_array().map_or(&[][..], |a| a.as_slice()) {
                out.push_str(&format!("    {:>9.4} {:>6}  {}\n", f(&o["ms"]), count(f(&o["launches"])), o["op"].as_str().unwrap_or("")));
            }
        }
    }
    let steps = v["steps"].as_array().map_or(&[][..], |a| a.as_slice());
    if !steps.is_empty() {
        out.push_str(
            "steps (a call of the scheduler's step, or of a step where none runs), ms a call: wall = GPU (its passes) + the rest (host work, copies, waits)\n",
        );
        for s in steps {
            out.push_str(&format!(
                "{}: {} calls, wall {:.3} = GPU {:.3} + {:.3}{}\n",
                s["kind"].as_str().unwrap_or(""),
                s["calls"].as_u64().unwrap_or(0),
                f(&s["wall_ms"]),
                f(&s["gpu_ms"]),
                f(&s["host_ms"]),
                s["between_ms"].as_f64().map_or(String::new(), |b| format!("; {b:.3} between one call's end and the next one's start")),
            ));
            if let (Some(g), Some(i), Some(m)) = (s["step_gpu_ms"].as_f64(), s["gpu_idle_before_ms"].as_f64(), s["gpu_idle_before_median_ms"].as_f64()) {
                out.push_str(&format!(
                    "  the GPU {g:.3} ms from the step's first work to its last; idle before it (since the step before's last work) {m:.3} ms the median, {i:.3} the mean\n"
                ));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One test holds the accumulator at a time (it is the process's).
    static SERIAL: Mutex<()> = Mutex::new(());

    /// A pass of operations outside any layer, with no launch counted.
    fn plain(ops: &[(&'static str, f64)]) -> Stages {
        Stages { spans: ops.iter().map(|&(op, ms)| Span { op, layer: None, ms, launches: 0 }).collect(), ..Stages::default() }
    }

    #[test]
    fn passes_are_summed_by_kind_and_label_and_reset() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        snapshot(true);
        pass(1, 0, &plain(&[("norms", 0.5), ("attention", 1.0), ("norms", 0.25)]), true, None, 36, 0);
        pass(1, 0, &plain(&[("norms", 0.25), ("attention", 3.0)]), true, None, 36, 0);
        pass(0, 1000, &plain(&[("attention", 40.0)]), false, Some(2.0), 0, 37);
        pass(8, 0, &plain(&[("attention", 8.0)]), false, Some(6.0), 288, 0);
        let v = snapshot(true);
        let p = v["passes"].as_array().unwrap();
        // (ordered by kind: prompt alone (0 rows), then 1 row, then 8)
        assert_eq!(p.iter().map(|x| x["kind"].as_str().unwrap()).collect::<Vec<_>>(), ["prompt, 513-1024 prompt tokens", "decode, 1 row", "decode, 8 rows"]);
        assert_eq!((p[1]["passes"].as_u64(), p[1]["graphs"].as_u64(), p[1]["gpu_ms"].as_f64()), (Some(2), Some(2), Some(2.5)));
        assert_eq!(p[1]["ops"][0]["op"], "norms");
        assert_eq!((p[1]["ops"][0]["ms"].as_f64(), p[1]["ops"][1]["ms"].as_f64(), p[1]["ops"][1]["share"].as_f64()), (Some(0.5), Some(2.0), Some(0.8)));
        assert!(p[1]["queued_ms"].is_null());
        assert_eq!((p[0]["prompt_tokens"].as_f64(), p[0]["queued_ms"].as_f64()), (Some(1000.0), Some(2.0)));
        assert!(snapshot(false)["passes"].as_array().unwrap().is_empty(), "a reset starts again");
        let t = text(&v);
        assert!(t.contains("decode, 1 row: 2 passes (its graph); GPU 2.500 ms a pass; 36 attention decode calls a pass"), "{t}");
        assert!(
            t.contains(
                "decode, 8 rows: 1 passes (eager); GPU 8.000 ms a pass (the host queued one not a graph's in 6.000 ms); 288 attention decode calls a pass"
            ),
            "{t}"
        );
        // (a pass in pieces: its piece graphs counted, the host's time to queue it kept)
        assert!(
            t.contains(
                "prompt, 513-1024 prompt tokens: 1 passes (eager), 1000 prompt tokens on average; GPU 40.000 ms a pass (the host queued one not a graph's in 2.000 ms); 37.0 piece graphs replayed a pass\n"
            ),
            "{t}"
        );
        assert_eq!(p[0]["pieces"].as_f64(), Some(37.0));
        // (the largest operation first)
        assert!(t.find("2.000  80.0%      0  attention").unwrap() < t.find("0.500  20.0%      0  norms").unwrap(), "{t}");
    }

    /// A step's marks as the executor makes them, their events the times (ms) they were recorded at: an embedding, two layers of attention and one of a convolution,
    /// each a product and a norm, and the head; `at` layer `l` of kind `k`.
    fn step(outside: u32) -> Vec<Mark<f64>> {
        let (attn, conv) = (Kind { mixer: "attention", body: "an MLP" }, Kind { mixer: "short convolution", body: "" });
        let mark = |what, layer, launches, ev| Mark { what, layer, launches, ev };
        vec![
            mark("start", None, outside, 10.0),
            mark("embedding", None, 2, 10.5),
            mark("product", Some((0, attn)), 1, 11.5),
            mark("norms", Some((0, attn)), 2, 11.75),
            mark("product", Some((1, conv)), 1, 12.0),
            mark("product", Some((2, attn)), 1, 13.0),
            mark("norms", Some((2, attn)), 2, 13.25),
            mark("head", None, 3, 14.0),
        ]
    }

    fn stages(marks: &[Mark<f64>], replays: Replays) -> Stages {
        Stages::of(&marks.iter().collect::<Vec<_>>(), replays, |a, b| Ok(b - a)).expect("times")
    }

    /// The launches of a pass, of its operations and of a layer of each kind, beside their times; those between two passes apart, but not before the first pass counted.
    #[test]
    fn launches_are_summed_by_operation_and_by_kind_of_layer() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        snapshot(true);
        pass(1, 0, &stages(&step(5000), Replays::default()), false, Some(1.0), 0, 0);
        pass(1, 0, &stages(&step(4), Replays::default()), false, Some(1.0), 0, 0);
        let v = snapshot(true);
        let p = &v["passes"][0];
        assert_eq!((p["launches"].as_f64(), p["launches_in_graphs"].as_f64(), p["gpu_ms"].as_f64()), (Some(12.0), Some(0.0), Some(4.0)));
        assert_eq!(p["launches_between_passes"].as_f64(), Some(4.0), "the loading's 5,000 before the first pass are no step's");
        assert_eq!((p["ops"][1]["op"].as_str(), p["ops"][1]["launches"].as_f64(), p["ops"][1]["ms"].as_f64()), (Some("product"), Some(3.0), Some(2.25)));
        // (a layer's own mean: two layers of attention, one of a convolution)
        let l = &p["layers"];
        assert_eq!((l[0]["kind"].as_str(), l[0]["layers"].as_f64()), (Some("attention and an MLP"), Some(2.0)));
        assert_eq!((l[0]["launches"].as_f64(), l[0]["ms"].as_f64()), (Some(3.0), Some(1.25)));
        assert_eq!((l[0]["ops"][1]["op"].as_str(), l[0]["ops"][1]["launches"].as_f64()), (Some("norms"), Some(2.0)));
        assert_eq!((l[1]["kind"].as_str(), l[1]["layers"].as_f64(), l[1]["launches"].as_f64()), (Some("short convolution"), Some(1.0), Some(1.0)));
        let t = text(&v);
        assert!(t.contains("; 12 kernel launches a pass, and 4 between it and the pass before\n"), "{t}");
        assert!(t.contains("    2.250  56.3%      3  product\n"), "{t}");
        assert!(
            t.contains("  a layer of attention and an MLP (2 a pass): 1.250 ms, 3 launches\n       1.0000      1  product\n       0.2500      2  norms\n"),
            "{t}"
        );
    }

    /// A step that replays its graph: the captured operations' launches are the graph's nodes, said to be, and what the step launched before the graph is counted with no time.
    #[test]
    fn a_replayed_graphs_launches_are_its_nodes() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        snapshot(true);
        for outside in [100, 1] {
            // (the graph's marks: from the one after the embedding's launches, which are before it)
            let mut marks = step(0);
            marks.remove(0);
            marks[0].launches = 0;
            pass(1, 0, &stages(&marks, Replays { graphs: 1, kernels: 10 }).of_graph(outside, 2), true, None, 0, 0);
        }
        let v = snapshot(true);
        let p = &v["passes"][0];
        assert_eq!((p["launches"].as_f64(), p["launches_in_graphs"].as_f64(), p["launches_between_passes"].as_f64()), (Some(12.0), Some(10.0), Some(1.0)));
        assert_eq!(p["gpu_ms"].as_f64(), Some(3.5), "the graph's own times");
        let t = text(&v);
        assert!(t.contains("; 12 kernel launches a pass, 10 of them the nodes of a graph replayed, and 1 between it and the pass before\n"), "{t}");
        assert!(t.contains("    0.000   0.0%      2  embedding (before the graph: counted, not timed)\n"), "{t}");
    }

    #[test]
    fn a_stage_marked_twice_is_one_operation() {
        let st = stages(&step(0), Replays::default());
        assert_eq!(st.ops(), [("embedding", 0.5), ("product", 2.25), ("norms", 0.5), ("head", 0.75)]);
        assert_eq!((st.gpu(), st.spans.len()), (4.0, 7));
        assert!(stages(&[], Replays::default()).spans.is_empty());
    }

    #[test]
    fn a_step_counts_its_passes_gpu_time_and_the_time_between_steps() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        snapshot(true);
        // (the profile is off unless GLYD_PROF=1: a step's timing made by hand, as `begin` makes it)
        let mark = || {
            with(|a| (a.in_step, a.step_gpu) = (true, 0.0));
            Some(Step(Instant::now()))
        };
        let s = mark();
        pass(1, 0, &plain(&[("a", 0.5)]), true, None, 0, 0);
        std::thread::sleep(std::time::Duration::from_millis(2));
        end(s, 1, 0);
        std::thread::sleep(std::time::Duration::from_millis(1));
        let s = mark();
        pass(1, 0, &plain(&[("a", 0.5)]), true, None, 0, 0);
        end(s, 1, 0);
        // (a pass outside a step: counted as a pass, not in a step)
        pass(1, 0, &plain(&[("a", 0.5)]), true, None, 0, 0);
        let v = snapshot(true);
        let st = &v["steps"][0];
        assert_eq!((st["kind"].as_str(), st["calls"].as_u64(), st["gpu_ms"].as_f64()), (Some("decode, 1 row"), Some(2), Some(0.5)));
        assert!(st["wall_ms"].as_f64().unwrap() >= 1.0 && st["host_ms"].as_f64().unwrap() >= 0.5);
        assert!(st["between_ms"].as_f64().unwrap() >= 1.0, "{st}");
        assert_eq!(v["passes"][0]["passes"].as_u64(), Some(3));
    }

    /// A served step's GPU time and the GPU's idle time before it (`gpu_times`, from its events): the mean of each, and the idle time's median, which a step after a wait
    /// for requests does not move; a launched step's call counts as a call.
    #[test]
    fn a_steps_gpu_time_and_the_idle_time_before_it_are_counted() {
        let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        snapshot(true);
        gpu_times(8, 0, 10.0, None);
        gpu_times(8, 0, 12.0, Some(0.5));
        gpu_times(8, 0, 11.0, Some(0.25));
        gpu_times(8, 0, 11.0, Some(40.0));
        launched(8, 0, 0.75, 9.0);
        let v = snapshot(true);
        let st = &v["steps"][0];
        assert_eq!((st["calls"].as_u64(), st["wall_ms"].as_f64(), st["gpu_ms"].as_f64()), (Some(1), Some(0.75), Some(9.0)));
        assert_eq!(
            (st["step_gpu_ms"].as_f64(), st["gpu_idle_before_ms"].as_f64(), st["gpu_idle_before_median_ms"].as_f64()),
            (Some(11.0), Some(13.583), Some(0.5))
        );
        assert!(text(&json!({"passes": [{"kind": "x", "passes": 1, "graphs": 1, "gpu_ms": 1.0, "ops": []}], "steps": v["steps"]}))
            .contains("idle before it (since the step before's last work) 0.500 ms the median, 13.583 the mean"));
        assert_eq!((median(&[]), median(&[3.0, 1.0]), median(&[5.0, 1.0, 2.0])), (0.0, 2.0, 2.0));
    }

    #[test]
    fn prompts_are_grouped_by_the_power_of_two_above() {
        assert_eq!(Key::of(0, 4011), Key { rows: 0, prompt: 4096 });
        assert_eq!(Key::of(0, 4097), Key { rows: 0, prompt: 8192 });
        assert_eq!(Key::of(3, 10), Key { rows: 3, prompt: 64 });
        assert_eq!(Key::of(0, 4011).words(), "prompt, 2049-4096 prompt tokens");
        assert_eq!(Key::of(2, 300).words(), "decode 2 rows with 257-512 prompt tokens");
    }
}
