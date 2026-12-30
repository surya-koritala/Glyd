//! Where a request's time went, machine by machine: what `glyd cluster trace`, `GET
//! /v1/cluster/traces` and the page show. The machine that coordinates keeps the last requests in
//! memory; there is no token, text or digest of one in them, and nothing is written to a disk or
//! sent anywhere unless its operator asks for a file.
//!
//! No two clocks are compared. A stage counts from when it took the request, and that moment is
//! laid in the middle of the coordinator's question and its answer; how much it can be off is
//! half the time between them, and is said.
pub(crate) mod live;
pub(crate) mod steps;

use crate::{
    api::status::{about, asked, table},
    cluster::Result,
};
use serde::{Deserialize, Serialize};
use starlings_protocol::{NodeId, TokenIds};
use starlings_security::{
    Credential,
    tokens::{TRACES_PATH, trace_of},
};
use std::{
    collections::VecDeque, ffi::OsString, fmt::Write as _, io::Write as _, path::Path, sync::Mutex,
    time::Instant,
};

/// The requests that are kept.
const KEPT: usize = 50;
/// The most they take together, as they are sent.
const KEPT_BYTES: usize = 1 << 20;
/// The most one of them takes: one of many runs keeps fewer entries of each.
const ONE_BYTES: usize = 128 << 10;

/// The last requests of the models whose machines this process coordinates.
pub(crate) static LAST: Mutex<Traces> = Mutex::new(Traces::new());

/// One request, from when it came to its end. Times are milliseconds since it came.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Trace {
    /// The reply's own id.
    pub id: String,
    /// The model's name; empty where the coordinator was given none.
    pub model: String,
    /// When it came, in milliseconds of Unix time.
    pub at_ms: u64,
    pub prompt_tokens: u32,
    pub tokens: u32,
    pub first_text_ms: Option<f64>,
    pub took_ms: f64,
    pub end: End,
    /// A long reply has several, and so has one whose machine was lost.
    pub runs: Vec<Run>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum End {
    /// The model ended the reply.
    Stop,
    Length,
    /// This run was as long as one may be, and the machine that was asked goes on with another.
    GoesOn,
    /// The client left.
    Left,
    Failed,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Run {
    pub from_ms: f64,
    /// Waited for one of the places requests run in at once.
    pub waited_ms: f64,
    /// The machines were given the request, and the prompt was counted.
    pub setup_ms: f64,
    pub ran_ms: f64,
    /// The reply's tokens before this run, and those it made.
    pub before: u32,
    pub tokens: u32,
    /// A machine was lost in it: it has no account of its stages.
    pub lost: bool,
    pub stages: Vec<Stage>,
}
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Stage {
    pub node: NodeId,
    /// What the machine is called, and its GPU's number where it has several of the stages.
    pub machine: String,
    pub layers: [u32; 2],
    /// When it took the request, and how much that can be off.
    pub from_ms: f64,
    pub off_ms: f64,
    /// So many of its first steps read the prompt; each later one made a token.
    pub prompt_steps: u32,
    /// (`steps::Entry`, packed; empty where the machine sent none)
    pub steps: TokenIds,
}

/// What a stage did with its time, in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub(crate) struct Spent {
    pub waited: f64,
    pub queued: f64,
    pub engine: f64,
    pub sent: f64,
}
impl Spent {
    fn add(&mut self, entry: &steps::Entry) {
        let ms = |n: u32| steps::ms(n.into());
        self.waited += ms(entry.waited);
        self.queued += ms(entry.queued);
        self.engine += ms(entry.engine);
        self.sent += ms(entry.sent);
    }
    fn all(&self) -> f64 {
        self.waited + self.queued + self.engine + self.sent
    }
}
impl Stage {
    fn entries(&self) -> Vec<steps::Entry> {
        steps::read(&self.steps).unwrap_or_default()
    }
    /// What its time went to while the prompt was read, and after it. A prompt of so many steps
    /// that they were joined with the reply's is counted by where each entry begins.
    pub fn spent(&self) -> [Spent; 2] {
        let (mut parts, mut step) = ([Spent::default(); 2], 0);
        for entry in self.entries() {
            parts[usize::from(step >= self.prompt_steps)].add(&entry);
            step += entry.steps;
        }
        parts
    }
}

impl Trace {
    /// The same reply with what `next` made of it, a request that came at `later` where the first
    /// came at `came`.
    fn with(mut self, mut next: Self, came: Instant, later: Instant) -> Self {
        let after = later.saturating_duration_since(came).as_secs_f64() * 1e3;
        for run in &mut next.runs {
            run.from_ms += after;
            run.stages.iter_mut().for_each(|s| s.from_ms += after);
        }
        self.runs.append(&mut next.runs);
        let text = next.first_text_ms.map(|ms| ms + after);
        Self {
            tokens: next.tokens,
            first_text_ms: self.first_text_ms.or(text),
            took_ms: next.took_ms + after,
            end: next.end,
            ..self
        }
    }
    /// Joins neighbouring steps of its stages until it takes no more than `most` bytes as it is
    /// sent, and says how many it does.
    fn thin(&mut self, most: usize) -> usize {
        let size = |t: &Self| serde_json::to_vec(t).map_or(usize::MAX, |v| v.len());
        loop {
            let (now, mut less) = (size(self), false);
            if now <= most {
                return now;
            }
            for stage in self.runs.iter_mut().flat_map(|r| &mut r.stages) {
                let halved = steps::halved(&stage.steps);
                less |= halved.len() < stage.steps.len();
                stage.steps = halved;
            }
            if !less {
                break;
            }
        }
        // (a reply of hundreds of runs: its last ones without their stages. What each takes is
        // measured by itself: the whole of it once for each run would be their number squared)
        let mut now = size(self);
        for run in self.runs.iter_mut().rev() {
            if now <= most {
                break;
            }
            let own = serde_json::to_vec(&run.stages).map_or(0, |v| v.len());
            run.stages.clear();
            now -= own.saturating_sub("[]".len());
        }
        now
    }
}

/// The last requests, newest first.
#[derive(Default)]
pub(crate) struct Traces(VecDeque<Kept>);
struct Kept {
    /// The key its client showed.
    of: Credential,
    came: Instant,
    /// Its bytes as it is sent.
    size: usize,
    trace: Trace,
}
impl Traces {
    pub const fn new() -> Self {
        Self(VecDeque::new())
    }
    /// Keeps `trace`, a request with the key `of` that came at `came`. A long reply is
    /// asked for in several requests, each with the reply's id and what it had: they are one.
    pub fn keep(&mut self, of: Credential, mut came: Instant, mut trace: Trace) {
        let before = trace.runs.first().map_or(0, |r| r.before);
        let same = |k: &Kept| {
            before > 0 && k.of == of && k.trace.id == trace.id && k.trace.tokens <= before
        };
        let had = self.0.iter().position(same);
        if let Some(had) = had.and_then(|at| self.0.remove(at)) {
            trace = had.trace.with(trace, had.came, came);
            came = had.came;
        }
        let size = trace.thin(ONE_BYTES);
        self.0.push_front(Kept {
            of,
            came,
            size,
            trace,
        });
        let mut all = 0;
        let fits = |k: &&Kept| {
            all += k.size;
            all <= KEPT_BYTES
        };
        let fit = self.0.iter().take(KEPT).take_while(fits).count();
        self.0.truncate(fit);
    }
    /// The requests of one key, or all where a machine itself asks.
    pub fn of(&self, key: Option<&Credential>) -> impl Iterator<Item = &Trace> {
        self.0
            .iter()
            .filter(move |k| key.is_none_or(|key| key.same_key(&k.of)))
            .map(|k| &k.trace)
    }
    /// The requests without what their stages did.
    pub fn short(&self, key: Option<&Credential>) -> Vec<Trace> {
        let short = |t: &Trace| {
            let run = |r: &Run| Run {
                stages: Vec::new(),
                ..r.clone()
            };
            Trace {
                runs: t.runs.iter().map(run).collect(),
                ..t.clone()
            }
        };
        self.of(key).map(short).collect()
    }
    /// The request whose id is `id`, or begins with it where that is one alone.
    pub fn find(&self, key: Option<&Credential>, id: &str) -> Option<&Trace> {
        if let Some(trace) = self.of(key).find(|t| t.id == id) {
            return Some(trace);
        }
        let named = |t: &&Trace| {
            let own = t.id.split_once(['-', '_']).map_or("", |(_, own)| own);
            id.len() >= 4 && (own.starts_with(id) || t.id.starts_with(id))
        };
        let mut found = self.of(key).filter(named);
        found.next().filter(|_| found.next().is_none())
    }
}

/// What a machine that does not coordinate says where every request is asked for.
pub(crate) const ELSEWHERE: &str = "every request is shown on the machine that coordinates alone \
                                    (`glyd cluster status` says which): ask there, or here with \
                                    `glyd cluster trace --key-file FILE` for the requests of that \
                                    key";
/// `trace [ID | last] [--json | --chrome FILE] [--key-file FILE]` for the cluster whose `up` or `join` runs in
/// `state`.
pub(crate) fn run(state: &Path, args: &[OsString]) -> Result<()> {
    const USAGE: &str = "trace takes a request's id (or `last`), --json or --chrome FILE, \
                         --key-file FILE on a machine that joined, and --state-dir";
    let (mut id, mut json, mut chrome, mut key) = (None, false, None, None);
    let mut args = args.iter();
    while let Some(word) = args.next() {
        match word.to_str() {
            Some("--json") => json = true,
            Some("--chrome") if chrome.is_none() => chrome = Some(args.next().ok_or(USAGE)?),
            Some("--key-file") if key.is_none() => {
                let file = args.next().ok_or(USAGE)?;
                key = Some(crate::bench::read_key(Path::new(file))?);
            }
            Some(word) if id.is_none() && !word.starts_with('-') => id = Some(word.to_owned()),
            _ => return Err(USAGE.into()),
        }
    }
    let other = |_| "the machine that coordinates runs another release of Glyd".to_owned();
    let last = || -> Result<Vec<Trace>> {
        serde_json::from_slice(&asked(state, TRACES_PATH, key.as_deref())?).map_err(other)
    };
    if id.as_deref() == Some("last") || (id.is_none() && chrome.is_some()) {
        let last = last()?.into_iter().next();
        id = Some(last.ok_or("no request ran since the cluster started")?.id);
    }
    let text = if let Some(id) = &id {
        let path = format!("{TRACES_PATH}/{id}");
        let none =
            || format!("no request {id:?} among the last {KEPT}, or more than one so called");
        trace_of(&path).ok_or_else(none)?;
        let found: Option<Trace> =
            serde_json::from_slice(&asked(state, &path, key.as_deref())?).map_err(other)?;
        let found = found.ok_or_else(none)?;
        if let Some(file) = chrome {
            return save(Path::new(file), &events(&found));
        }
        match json {
            true => serde_json::to_string_pretty(&found).map_err(|e| e.to_string())? + "\n",
            false => words(&found),
        }
    } else {
        let now = time::OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000;
        match (json, last()?) {
            (true, all) => serde_json::to_string_pretty(&all).map_err(|e| e.to_string())? + "\n",
            (false, all) => list(&all, u64::try_from(now).unwrap_or(0)),
        }
    };
    let mut out = std::io::stdout().lock();
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(|_| "OUTPUT_UNAVAILABLE".into())
}
/// A record of the last requests for the page: what the time of each stage went to in place of its
/// steps. None: another release of Glyd wrote it.
pub(crate) fn paged(path: &str, record: &[u8]) -> Option<serde_json::Value> {
    if trace_of(path).is_none() {
        return serde_json::from_slice(record).ok();
    }
    let trace: Option<Trace> = serde_json::from_slice(record).ok()?;
    let mut page = serde_json::to_value(&trace).ok()?;
    let runs = trace.iter().flat_map(|t| &t.runs).enumerate();
    for (r, s, stage) in
        runs.flat_map(|(r, run)| run.stages.iter().enumerate().map(move |(s, st)| (r, s, st)))
    {
        let shown = &mut page["runs"][r]["stages"][s];
        shown["steps"] = stage.entries().iter().map(|e| e.steps).sum::<u32>().into();
        shown["spent"] = serde_json::json!(stage.spent());
    }
    Some(page)
}
/// Writes a file that is not there yet, for its owner alone.
fn save(path: &Path, events: &serde_json::Value) -> Result<()> {
    let mut new = std::fs::OpenOptions::new();
    new.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut new, 0o600);
    new.open(path)
        .and_then(|mut file| file.write_all(events.to_string().as_bytes()))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    println!(
        "{}: a browser's trace viewer reads it (chrome://tracing, Perfetto)",
        path.display()
    );
    Ok(())
}

/// A line for each request, for a terminal.
pub(crate) fn list(traces: &[Trace], now_ms: u64) -> String {
    if traces.is_empty() {
        return "No request ran since the cluster started.\n".into();
    }
    let mut rows = vec![
        [
            "REQUEST",
            "WHEN",
            "PROMPT",
            "REPLY",
            "FIRST TEXT",
            "TOOK",
            "END",
            "MODEL",
        ]
        .map(String::from),
    ];
    for t in traces {
        let runs = match t.runs.len() {
            0 | 1 => String::new(),
            n => format!(", in {n} runs"),
        };
        rows.push([
            t.id.clone(),
            format!("{} ago", about(now_ms.saturating_sub(t.at_ms) / 1000)),
            t.prompt_tokens.to_string(),
            t.tokens.to_string(),
            t.first_text_ms.map_or("none".into(), time),
            time(t.took_ms),
            format!("{}{runs}", ended(t.end)),
            t.model.clone(),
        ]);
    }
    table(&rows)
}
fn ended(end: End) -> &'static str {
    match end {
        End::Stop => "ended",
        End::Length => "at its length",
        End::GoesOn => "goes on",
        End::Left => "the client left",
        End::Failed => "failed",
    }
}
/// A time as people say one.
fn time(ms: f64) -> String {
    match ms {
        ..10.0 => format!("{ms:.2} ms"),
        ..1000.0 => format!("{ms:.0} ms"),
        ..60_000.0 => format!("{:.2} s", ms / 1000.0),
        _ => format!(
            "{} min {:02.0} s",
            (ms / 60_000.0) as u64,
            ms % 60_000.0 / 1000.0
        ),
    }
}

/// One request for a terminal: its parts, and for each machine what its time went to.
pub(crate) fn words(t: &Trace) -> String {
    let model = match t.model.as_str() {
        "" => String::new(),
        model => format!(" by {model}"),
    };
    let mut out = format!(
        "{}: {} tokens of prompt, {} of reply{model}, {}: {}\n",
        t.id,
        t.prompt_tokens,
        t.tokens,
        time(t.took_ms),
        ended(t.end)
    );
    for (k, run) in t.runs.iter().enumerate() {
        out.push('\n');
        if t.runs.len() > 1 {
            let _ = write!(out, "run {} of {}, ", k + 1, t.runs.len());
        }
        let _ = writeln!(
            out,
            "after {}: waited for a place {}, set up {}, ran {}, {} tokens{}",
            time(run.from_ms),
            time(run.waited_ms),
            time(run.setup_ms),
            time(run.ran_ms),
            run.tokens,
            if run.lost {
                ", then a machine was lost"
            } else {
                ""
            }
        );
        if run.stages.is_empty() {
            continue;
        }
        let head = [
            "MACHINE",
            "LAYERS",
            "",
            "ENGINE",
            "WAITED FOR INPUT",
            "FOR ITS TURN",
            "SENT",
        ];
        let mut rows = vec![head.map(String::from)];
        for stage in &run.stages {
            let layers = format!(
                "{} to {}",
                stage.layers[0],
                stage.layers[1].saturating_sub(1)
            );
            let mut names = [stage.machine.clone(), layers];
            if stage.steps.is_empty() {
                let [name, layers] = names;
                let none = "says no steps".into();
                rows.push([
                    name,
                    layers,
                    none,
                    "".into(),
                    "".into(),
                    "".into(),
                    "".into(),
                ]);
                continue;
            }
            for (what, spent) in ["prompt", "reply"].into_iter().zip(stage.spent()) {
                let [name, layers] = std::mem::take(&mut names);
                let part = |ms: f64| match spent.all() {
                    all if all > 0.0 => format!("{} ({:.0}%)", time(ms), 100.0 * ms / all),
                    _ => time(ms),
                };
                rows.push([
                    name,
                    layers,
                    what.into(),
                    part(spent.engine),
                    part(spent.waited),
                    part(spent.queued),
                    part(spent.sent),
                ]);
            }
        }
        out.push_str(&table(&rows));
    }
    out
}

/// The request in the form the trace viewers of the browsers read (a row for the machine that
/// coordinates and one for each stage). A stage's row can be off by what its name says.
pub(crate) fn events(t: &Trace) -> serde_json::Value {
    let mut events = Vec::new();
    let mut row = |tid: usize, name: String| {
        events.push(serde_json::json!({
            "ph": "M", "name": "thread_name", "pid": 1, "tid": tid, "args": {"name": name}}));
    };
    row(0, "the machine that coordinates".into());
    let stages = t.runs.iter().flat_map(|run| run.stages.iter().enumerate());
    let mut named = std::collections::BTreeSet::new();
    for (k, stage) in stages {
        if named.insert(k) {
            let [first, end] = stage.layers;
            let off = stage.off_ms;
            let last = end.saturating_sub(1);
            row(
                k + 1,
                format!(
                    "{} (layers {first} to {last}, within {off:.2} ms)",
                    stage.machine
                ),
            );
        }
    }
    let mut span = |tid: usize, name: &str, from_ms: f64, ms: f64, steps: u32| {
        // (what took no time is not drawn)
        if ms > 0.0 {
            events.push(serde_json::json!({
                "ph": "X", "name": name, "cat": name, "pid": 1, "tid": tid,
                "ts": from_ms * 1e3, "dur": ms * 1e3, "args": {"steps": steps}}));
        }
    };
    for run in &t.runs {
        let mut at = run.from_ms;
        for (name, ms) in [
            ("waits for a place", run.waited_ms),
            ("set up", run.setup_ms),
            ("run", run.ran_ms),
        ] {
            span(0, name, at, ms, 0);
            at += ms;
        }
        for (k, stage) in run.stages.iter().enumerate() {
            let mut step = 0;
            for e in stage.entries() {
                let ms = |n: u32| steps::ms(n.into());
                let mut at = stage.from_ms + ms(e.from);
                let engine = if step < stage.prompt_steps {
                    "prompt"
                } else {
                    "reply"
                };
                // (where steps were joined their parts are drawn as four, one after the other)
                for (name, n) in [
                    ("waits for input", e.waited),
                    ("waits for its turn", e.queued),
                    (engine, e.engine),
                    ("sends", e.sent),
                ] {
                    span(k + 1, name, at, ms(n), e.steps);
                    at += ms(n);
                }
                step += e.steps;
            }
        }
    }
    serde_json::json!({"traceEvents": events, "displayTimeUnit": "ms"})
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn node(n: u128) -> NodeId {
        format!("00000000-0000-4000-8000-{n:012x}").parse().unwrap()
    }
    /// A key of the one client that `up` gives them all to, shown for the first model.
    fn key(n: u128) -> Credential {
        let model = starlings_protocol::byte_digest(b"one");
        Credential::of(&n.to_string(), node(100), model)
    }
    /// Two steps of the prompt and `n` of the reply: 1 ms for the input, 2 for the turn, 4 in the
    /// engine, 1 to send it.
    fn stage(name: &str, layers: [u32; 2], n: u64) -> Stage {
        let began = Instant::now();
        let mut steps = steps::Steps::new(began);
        for k in 0..n + 2 {
            let at = |ms: u64| began + Duration::from_millis(8 * k + ms);
            steps.note(at(0), at(1), [at(3), at(7)], at(8));
        }
        Stage {
            node: node(layers[0].into()),
            machine: name.into(),
            layers,
            from_ms: 3.0,
            off_ms: 0.25,
            prompt_steps: 2,
            steps: steps.packed(),
        }
    }
    fn trace(id: &str) -> Trace {
        let run = |from_ms, before, tokens, lost, stages| Run {
            from_ms,
            waited_ms: 1.0,
            setup_ms: 2.0,
            ran_ms: 40.0,
            before,
            tokens,
            lost,
            stages,
        };
        let stages = vec![stage("anna", [0, 12], 3), stage("berta", [12, 24], 3)];
        Trace {
            id: id.into(),
            model: "org/one".into(),
            at_ms: 1_000_000,
            prompt_tokens: 700,
            tokens: 7,
            first_text_ms: Some(19.0),
            took_ms: 1290.0,
            end: End::Stop,
            runs: vec![run(0.0, 0, 3, false, stages), run(43.0, 3, 4, true, vec![])],
        }
    }

    /// What a person reads: every machine's time adds up to all of it, and a run that lost a
    /// machine says so.
    #[test]
    fn a_request_is_told_machine_by_machine() {
        assert_eq!(
            words(&trace("chatcmpl-1")),
            "chatcmpl-1: 700 tokens of prompt, 7 of reply by org/one, 1.29 s: ended\n\
             \n\
             run 1 of 2, after 0.00 ms: waited for a place 1.00 ms, set up 2.00 ms, ran 40 ms, \
             3 tokens\n\
             MACHINE  LAYERS            ENGINE         WAITED FOR INPUT  FOR ITS TURN   SENT\n\
             anna     0 to 11   prompt  8.00 ms (50%)  2.00 ms (12%)     4.00 ms (25%)  2.00 ms (12%)\n\
             \x20                  reply   12 ms (50%)    3.00 ms (12%)     6.00 ms (25%)  3.00 ms (12%)\n\
             berta    12 to 23  prompt  8.00 ms (50%)  2.00 ms (12%)     4.00 ms (25%)  2.00 ms (12%)\n\
             \x20                  reply   12 ms (50%)    3.00 ms (12%)     6.00 ms (25%)  3.00 ms (12%)\n\
             \n\
             run 2 of 2, after 43 ms: waited for a place 1.00 ms, set up 2.00 ms, ran 40 ms, \
             4 tokens, then a machine was lost\n"
        );
        let mut silent = trace("chatcmpl-1");
        silent.runs[0].stages[1].steps = TokenIds::default();
        assert!(words(&silent).contains("berta    12 to 23  says no steps"));
        let list = list(&[trace("chatcmpl-1")], 1_120_000);
        assert_eq!(
            list,
            "REQUEST     WHEN       PROMPT  REPLY  FIRST TEXT  TOOK    END               MODEL\n\
             chatcmpl-1  2 min ago  700     7      19 ms       1.29 s  ended, in 2 runs  org/one\n"
        );
    }

    /// What the page is given: the same trace, each stage's steps as their number and what its time
    /// went to.
    #[test]
    fn the_page_is_given_times_and_no_steps_to_unpack() {
        let record = serde_json::to_vec(&trace("chatcmpl-1")).unwrap();
        let page = paged("/v1/cluster/traces/chatcmpl-1", &record).unwrap();
        let stage = &page["runs"][0]["stages"][1];
        assert_eq!(
            (&stage["machine"], &stage["steps"]),
            (&"berta".into(), &5.into())
        );
        let spent = |k: usize, of: &str| stage["spent"][k][of].as_f64().unwrap().round();
        assert_eq!([spent(0, "engine"), spent(0, "waited")], [8.0, 2.0]);
        assert_eq!([spent(1, "engine"), spent(1, "queued")], [12.0, 6.0]);
        assert_eq!(page["runs"][1]["lost"], true);
        assert_eq!(paged(TRACES_PATH, b"[]"), Some(serde_json::json!([])));
        let one = "/v1/cluster/traces/chatcmpl-1";
        assert_eq!(paged(one, b"null"), Some(serde_json::Value::Null));
        assert_eq!(paged(one, b"{}"), None);
    }

    /// The file for a viewer: a named row for each machine, spans of one row that never overlap,
    /// and all of a stage's time in them.
    #[test]
    fn a_viewer_s_file_has_every_span_once() {
        let file = events(&trace("chatcmpl-1"));
        let events = file["traceEvents"].as_array().unwrap();
        let of = |tid: u64, ph: &str| -> Vec<_> {
            let own = |e: &&serde_json::Value| e["tid"] == tid && e["ph"] == ph;
            events.iter().filter(own).collect()
        };
        assert_eq!(
            of(2, "M")[0]["args"]["name"],
            "berta (layers 12 to 23, within 0.25 ms)"
        );
        assert_eq!(of(0, "X").len(), 6);
        for tid in [1, 2] {
            let spans = of(tid, "X");
            assert_eq!(spans.len(), 5 * 4);
            let mut at = 3000.0;
            for span in &spans {
                assert_eq!(span["ts"].as_f64().unwrap().round(), at, "{span}");
                at += span["dur"].as_f64().unwrap().round();
            }
            assert_eq!(at, 43_000.0);
            assert_eq!(spans.iter().filter(|s| s["name"] == "prompt").count(), 2);
            assert_eq!(spans.iter().filter(|s| s["name"] == "reply").count(), 3);
        }
        assert_eq!(of(3, "X").len(), 0);
    }

    /// The last ones are kept, within the bounds of number and of bytes; the holder of a key
    /// sees that key's, for whichever model, and no other's of the same client.
    #[test]
    fn the_last_requests_are_kept_and_each_key_sees_its_own() {
        let (mut kept, now) = (Traces::new(), Instant::now());
        for k in 0..KEPT + 20 {
            kept.keep(
                key(1 + k as u128 % 2),
                now,
                trace(&format!("chatcmpl-{k:04}")),
            );
        }
        assert_eq!(kept.of(None).count(), KEPT);
        assert_eq!(kept.of(Some(&key(1))).count(), KEPT / 2);
        assert_eq!(kept.of(Some(&key(3))).count(), 0);
        assert_eq!(kept.of(None).next().unwrap().id, "chatcmpl-0069");
        let other = starlings_protocol::byte_digest(b"two");
        let other = Credential::of("1", node(100), other);
        assert_eq!(kept.of(Some(&other)).count(), KEPT / 2, "another model");
        let other = starlings_protocol::byte_digest(b"one");
        let other = Credential::of("1", node(101), other);
        assert_eq!(kept.of(Some(&other)).count(), 0, "another client");
        assert!(kept.find(None, "chatcmpl-0069").is_some());
        assert!(kept.find(None, "0069").is_some());
        assert!(kept.find(Some(&key(1)), "chatcmpl-0069").is_none());
        for unclear in ["", "00", "chatcmpl-00", "chatcmpl-0001", "none"] {
            assert!(kept.find(None, unclear).is_none(), "{unclear}");
        }
        let large = |id: &str| {
            let mut large = trace(id);
            let runs = large.runs[0].clone();
            large.runs = vec![runs; 2000];
            large
        };
        let mut one = large("a");
        let size = one.thin(ONE_BYTES);
        assert!(size < 2 * ONE_BYTES, "{size}");
        assert_eq!(size, serde_json::to_vec(&one).unwrap().len());
        // (some of the runs keep their stages where that is enough)
        one = large("a");
        one.runs.truncate(600);
        assert!(one.thin(ONE_BYTES) <= ONE_BYTES);
        let whole = one.runs.iter().take_while(|r| !r.stages.is_empty()).count();
        assert!((1..600).contains(&whole), "{whole}");
        assert!(one.runs[whole..].iter().all(|r| r.stages.is_empty()));
        assert_eq!(one.thin(ONE_BYTES), serde_json::to_vec(&one).unwrap().len());
        for k in 0..10 {
            kept.keep(key(1), now, large(&format!("large-{k}")));
        }
        assert_eq!(kept.of(None).count(), KEPT_BYTES / size);
    }

    /// A long reply comes as several requests of one id: one trace, its times from the first of
    /// them. Another client's, an earlier place of the reply, and a new reply of the same id are
    /// others.
    #[test]
    fn a_reply_asked_for_in_several_requests_is_one() {
        let now = Instant::now();
        let part = |before: u32, tokens: u32, end| {
            let mut part = trace("chatcmpl-long");
            part.runs.truncate(1);
            (part.runs[0].before, part.runs[0].tokens) = (before, tokens);
            (part.tokens, part.end) = (before + tokens, end);
            part
        };
        let mut kept = Traces::new();
        kept.keep(key(1), now, part(0, 5, End::GoesOn));
        let later = now + Duration::from_millis(100);
        // (a machine put two tokens in the reply itself between the two)
        kept.keep(key(1), later, part(7, 3, End::Stop));
        let one = kept.of(None).next().unwrap();
        assert_eq!((kept.of(None).count(), one.runs.len()), (1, 2));
        assert_eq!((one.tokens, one.end, one.took_ms), (10, End::Stop, 1390.0));
        assert_eq!(one.first_text_ms, Some(19.0));
        let froms = [one.runs[0].from_ms, one.runs[1].from_ms];
        assert_eq!(froms, [0.0, 100.0]);
        assert_eq!(one.runs[1].stages[1].from_ms, 103.0);
        for (k, (of, before)) in [(2, 10), (1, 4), (1, 0)].into_iter().enumerate() {
            kept.keep(key(of), later, part(before, 1, End::Stop));
            assert_eq!(kept.of(None).count(), k + 2);
        }
    }

    /// Nothing a trace carries is of the words that were said.
    #[test]
    fn a_trace_has_no_field_for_text() {
        fn names(v: &serde_json::Value, out: &mut std::collections::BTreeSet<String>) {
            match v {
                serde_json::Value::Object(o) => o.iter().for_each(|(name, v)| {
                    out.insert(name.clone());
                    names(v, out);
                }),
                serde_json::Value::Array(a) => a.iter().for_each(|v| names(v, out)),
                _ => {}
            }
        }
        let mut all = Default::default();
        names(
            &serde_json::to_value(trace("chatcmpl-1")).unwrap(),
            &mut all,
        );
        let known = [
            "at_ms",
            "before",
            "end",
            "first_text_ms",
            "from_ms",
            "id",
            "layers",
            "lost",
            "machine",
            "model",
            "node",
            "off_ms",
            "prompt_steps",
            "prompt_tokens",
            "ran_ms",
            "runs",
            "setup_ms",
            "stages",
            "steps",
            "tokens",
            "took_ms",
            "waited_ms",
        ];
        assert_eq!(all.iter().map(String::as_str).collect::<Vec<_>>(), known);
    }
}
