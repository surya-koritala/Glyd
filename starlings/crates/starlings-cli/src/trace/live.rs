//! What is noted of a request while it runs, by the machine that coordinates. It is kept with the
//! last ones (`LAST`) at the request's end, whatever ended it, and once.
use super::{End, LAST, Run, Stage, Trace};
use crate::api::{status::name, view::Board};
use starlings_protocol::NodeId;
use starlings_security::Credential;
use std::time::Instant;

pub(crate) struct Live {
    of: Credential,
    model: String,
    came: Instant,
    at_ms: u64,
    /// The end of its last run, or when it came: from here the next one is waited for.
    from: Instant,
    /// The run that its stages are at: when it was given its place, and when they began.
    now: Option<(Instant, Instant)>,
    runs: Vec<Run>,
    kept: bool,
}
impl Live {
    /// A request with the key `of` for the model of this name, which comes now.
    pub fn new(of: Credential, model: String) -> Self {
        let now = time::OffsetDateTime::now_utc().unix_timestamp_nanos() / 1_000_000;
        let came = Instant::now();
        Self {
            of,
            model,
            came,
            at_ms: u64::try_from(now).unwrap_or(0),
            from: came,
            now: None,
            runs: Vec::new(),
            kept: false,
        }
    }
    /// The milliseconds from when it came to `at`.
    pub fn at(&self, at: Instant) -> f64 {
        between(self.came, at)
    }
    /// Its stages begin a run that has had its place since `given`.
    pub fn begins(&mut self, given: Instant) {
        self.now = Some((given, Instant::now()));
    }
    /// The run its stages were at has ended, with `tokens` made after the `before` the reply had.
    /// `stages`: None where a machine was lost in it.
    pub fn ends(&mut self, before: u32, tokens: u32, lost: bool, stages: Vec<Stage>) {
        let Some((given, began)) = self.now.take() else {
            return;
        };
        let ended = Instant::now();
        self.runs.push(Run {
            from_ms: self.at(self.from),
            waited_ms: between(self.from, given),
            setup_ms: between(given, began),
            ran_ms: between(began, ended),
            before,
            tokens,
            lost,
            stages,
        });
        self.from = ended;
    }
    /// The request `id` has ended. One that no stage began a run of is not kept: it was refused,
    /// and its client was told why.
    pub fn keep(
        &mut self,
        id: &str,
        end: End,
        (prompt, tokens): (u32, u32),
        first_text: Option<f64>,
    ) {
        if std::mem::replace(&mut self.kept, true) || self.runs.is_empty() {
            return;
        }
        let trace = Trace {
            id: id.into(),
            model: self.model.clone(),
            at_ms: self.at_ms,
            prompt_tokens: prompt,
            tokens,
            first_text_ms: first_text,
            took_ms: self.at(Instant::now()),
            end,
            runs: std::mem::take(&mut self.runs),
        };
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        last.keep(self.of.clone(), self.came, trace);
    }
}
fn between(from: Instant, to: Instant) -> f64 {
    to.saturating_duration_since(from).as_secs_f64() * 1e3
}

/// What the machine that holds `node` is called, for each of `nodes`; one that is two of the
/// cluster's members or more says which.
pub(crate) fn machines(board: &Board, nodes: &[NodeId]) -> Vec<String> {
    let view = board
        .json()
        .and_then(|v| serde_json::from_slice::<crate::api::view::View>(&v).ok());
    let machines = view.map_or(Vec::new(), |v| v.machines);
    let called = |node: &NodeId| {
        let of = |m: &crate::api::view::Machine| m.nodes.iter().position(|n| n == node);
        let (at, member) = machines
            .iter()
            .enumerate()
            .find_map(|(at, m)| Some((at, of(m)?)))?;
        Some(match machines[at].nodes.len() {
            1 => name(&machines, at),
            _ => format!("{}, GPU {}", name(&machines, at), member + 1),
        })
    };
    nodes
        .iter()
        .enumerate()
        .map(|(k, node)| called(node).unwrap_or_else(|| format!("machine {}", k + 1)))
        .collect()
}
