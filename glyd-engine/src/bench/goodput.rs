//! What `glyd bench` adds for a server under a stated load (docs/bench.md, Goodput): requests that come at a rate by a seeded schedule and wait for no
//! earlier reply (`schedule`), the requests a second that met the targets given (`Score`), the search for the highest rate at which enough of them do
//! (`Rates`), and the lengths of the loads whose requests differ in size (`drawn`).
//!
//! The schedule follows vLLM's (vllm/benchmarks/serve.py `get_request`; Apache License 2.0, Copyright contributors to the vLLM project): gaps of a gamma
//! distribution, their sum scaled to the requests over the rate. The times are ours: each is taken from the moment the schedule has the request at.

use super::{percentile, stats, Rng};
use crate::args::Args;
use crate::ffi::{err, Error, Result};
use serde_json::{json, Value};

/// How the requests of a load come, where they come at a rate: `short+4rps`, or `short+4rps~0.5` with a burstiness.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Arrivals {
    /// Requests a second (of conversations: the conversations begun a second).
    pub rate: f64,
    /// The gamma distribution's shape: 1, a Poisson process; under 1, bursts; over 1, more even; infinite, one gap for all.
    pub burstiness: f64,
}

/// The rates taken: past the largest the client's own threads would be what is measured.
fn rate_of(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|r| *r >= 0.001 && *r <= 10_000.0)
}

fn burstiness_of(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|b| *b >= 0.05)
}

impl Arrivals {
    /// What follows the `+` of a load's kind: `4rps` or `4rps~0.5`.
    pub fn parse(s: &str) -> Option<Arrivals> {
        let (rate, burstiness) = match s.split_once('~') {
            Some((r, b)) => (r, burstiness_of(b)?),
            None => (s, 1.0),
        };
        Some(Arrivals { rate: rate_of(rate.strip_suffix("rps")?)?, burstiness })
    }

    /// The name of the load `kind` at these arrivals, as `parse` reads it.
    pub fn name(&self, kind: &str) -> String {
        let bursts = if self.burstiness == 1.0 { String::new() } else { format!("~{}", self.burstiness) };
        format!("{kind}+{}rps{bursts}", self.rate)
    }
}

/// A generator of its own for `seed` and what is drawn from it (`of`), its bits mixed so that neighbouring seeds have nothing in common.
fn rng(seed: u64, of: u64) -> Rng {
    let mut z = seed.wrapping_add(of.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    Rng((z ^ (z >> 31)) | 1)
}

/// Uniform over (0, 1].
fn uniform(r: &mut Rng) -> f64 {
    ((r.next() >> 11) + 1) as f64 / (1u64 << 53) as f64
}

/// A standard normal draw (Box and Muller's).
fn normal(r: &mut Rng) -> f64 {
    (-2.0 * uniform(r).ln()).sqrt() * (std::f64::consts::TAU * uniform(r)).cos()
}

/// A draw of the gamma distribution of `shape` and scale 1 (Marsaglia and Tsang's method; a shape under 1 by the one above it).
fn gamma(r: &mut Rng, shape: f64) -> f64 {
    if shape < 1.0 {
        return gamma(r, shape + 1.0) * uniform(r).powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal(r);
        let v = (1.0 + c * x).powi(3);
        if v > 0.0 && uniform(r).ln() < 0.5 * x * x + d - d * v + d * v.ln() {
            return d * v;
        }
    }
}

/// The moments `n` requests come at, in seconds from the round's start: the same for the same seed, and `n` over the rate long whatever was drawn, so that
/// every seed asks for the rate it names.
pub(super) fn schedule(n: usize, arrivals: Arrivals, seed: u64) -> Vec<f64> {
    let mut r = rng(seed, 1);
    let mut at = 0.0;
    let mut moments: Vec<f64> = (0..n)
        .map(|_| {
            at += if arrivals.burstiness.is_infinite() { 1.0 } else { gamma(&mut r, arrivals.burstiness) };
            at
        })
        .collect();
    if at > 0.0 {
        let scale = n as f64 / arrivals.rate / at;
        moments.iter_mut().for_each(|m| *m *= scale);
    }
    moments
}

/// What of a request with drawn lengths is asked for (`drawn`).
#[derive(Clone, Copy)]
pub(super) enum Of {
    Prompt,
    Reply,
    /// What an agent's tool gave back, the text of a later turn.
    Result,
}

/// The tokens of a part of request `seed` (of its turn `turn`) in a load whose lengths differ, None for every other load. They are log-normal, as the
/// lengths people and agents send are: many short, a few long. `talk` has about the mean lengths published for ShareGPT's conversations (161 tokens in, 338
/// out) within the bounds its users commonly cut them to (1,024 in, 2,048 in all); `agent`'s are this file's own choice: short replies, results of all sizes.
pub(super) fn drawn(kind: &str, of: Of, seed: u64, turn: usize) -> Option<usize> {
    let (mean, sigma, least, most) = match (kind, of) {
        ("talk", Of::Prompt) => (161.0, 1.0, 24.0, 1024.0),
        ("talk", Of::Reply) => (338.0, 0.8, 4.0, 1024.0),
        ("agent", Of::Reply) => (120.0, 0.7, 16.0, 1024.0),
        ("agent", Of::Result) => (300.0, 1.0, 16.0, 2048.0),
        _ => return None,
    };
    let mut r = rng(seed, 2 + 3 * turn as u64 + of as u64);
    let median = f64::ln(mean) - sigma * sigma / 2.0;
    Some((median + sigma * normal(&mut r)).exp().clamp(least, most) as usize)
}

/// The targets a request is held to, in milliseconds: its first token, and the mean time between its tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Targets {
    pub ttft_ms: Option<f64>,
    pub itl_ms: Option<f64>,
}

impl Targets {
    fn of(a: &Args) -> Result<Targets> {
        let ms = |name: &str| {
            a.flag(name)
                .map(|v| v.parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0).ok_or_else(|| Error(format!("--{name} {v}: milliseconds, more than 0"))))
                .transpose()
        };
        Ok(Targets { ttft_ms: ms("ttft-ms")?, itl_ms: ms("itl-ms")? })
    }

    pub fn any(&self) -> bool {
        self.ttft_ms.is_some() || self.itl_ms.is_some()
    }

    /// A reply of one token has no time between tokens: its first token alone is held to a target.
    fn met(&self, r: &Answered) -> bool {
        self.ttft_ms.is_none_or(|t| r.ttft_ms <= t) && self.itl_ms.is_none_or(|t| r.itl_ms.is_none_or(|x| x <= t))
    }

    fn words(&self) -> String {
        let first = self.ttft_ms.map(|t| format!("a first token within {t} ms"));
        let between = self.itl_ms.map(|t| format!("{t} ms between tokens"));
        first.into_iter().chain(between).collect::<Vec<_>>().join(" and ")
    }
}

/// A request that was answered whole.
#[derive(Clone, Copy, Debug)]
pub(super) struct Answered {
    pub ttft_ms: f64,
    /// The mean time between its tokens: from the first to the last, over the tokens after the first.
    pub itl_ms: Option<f64>,
    pub tokens: u64,
    pub prompt_tokens: Option<u64>,
}

/// One round's requests.
#[derive(Clone, Debug, Default)]
pub(super) struct Tally {
    /// The requests of the round, those that failed or were refused too, and a conversation's turns that were not asked as an earlier one failed.
    pub asked: usize,
    pub answered: Vec<Answered>,
    /// From the round's start to the end of its last request.
    pub seconds: f64,
    /// The longest a request was sent after its moment in the schedule: the client's own delay, which its times hold.
    pub late_ms: f64,
}

/// A load's rounds against the targets. Its percentiles are of the answered requests of all its rounds; its rates are each round's.
pub(super) struct Score {
    targets: Targets,
    asked: usize,
    answered: Vec<Answered>,
    good: usize,
    per_s: Vec<f64>,
    output_tps: Vec<f64>,
    good_per_s: Vec<f64>,
    good_tps: Vec<f64>,
    late_ms: f64,
}

/// The mean, percentiles and largest of `xs` (null where there are none).
fn spread(xs: &[f64]) -> Value {
    if xs.is_empty() {
        return Value::Null;
    }
    let round = |x: f64| (x * 1000.0).round() / 1000.0;
    let p = |p: f64| percentile(xs, p).map(round);
    json!({"mean": round(xs.iter().sum::<f64>() / xs.len() as f64), "p50": p(0.5), "p90": p(0.9), "p95": p(0.95), "p99": p(0.99), "max": p(1.0)})
}

impl Score {
    pub fn of(rounds: &[Tally], targets: Targets) -> Score {
        let mut s = Score {
            targets,
            asked: rounds.iter().map(|t| t.asked).sum(),
            answered: rounds.iter().flat_map(|t| t.answered.iter().copied()).collect(),
            good: 0,
            per_s: Vec::new(),
            output_tps: Vec::new(),
            good_per_s: Vec::new(),
            good_tps: Vec::new(),
            late_ms: rounds.iter().map(|t| t.late_ms).fold(0.0, f64::max),
        };
        for t in rounds {
            // (a round none of whose requests took any time: nothing was sent, and there is no rate)
            let a_second = |x: f64| if t.seconds > 0.0 { x / t.seconds } else { 0.0 };
            let good: Vec<&Answered> = t.answered.iter().filter(|r| targets.met(r)).collect();
            s.good += good.len();
            s.per_s.push(a_second(t.answered.len() as f64));
            s.output_tps.push(a_second(t.answered.iter().map(|r| r.tokens).sum::<u64>() as f64));
            s.good_per_s.push(a_second(good.len() as f64));
            s.good_tps.push(a_second(good.iter().map(|r| r.tokens).sum::<u64>() as f64));
        }
        s
    }

    /// The share of the requests asked that met the targets (None with no target).
    pub fn share(&self) -> Option<f64> {
        (self.targets.any() && self.asked > 0).then(|| self.good as f64 / self.asked as f64)
    }

    fn column(&self, f: impl Fn(&Answered) -> Option<f64>) -> Vec<f64> {
        self.answered.iter().filter_map(f).collect()
    }

    /// The cell's `requests` and, with a target, its `goodput`.
    pub fn put(&self, cell: &mut Value) {
        cell["requests"] = json!({"asked": self.asked, "answered": self.answered.len(), "per_s": stats(&self.per_s), "output_tps": stats(&self.output_tps),
            "ttft_ms": spread(&self.column(|r| Some(r.ttft_ms))), "itl_ms": spread(&self.column(|r| r.itl_ms)),
            "prompt_tokens": spread(&self.column(|r| r.prompt_tokens.map(|p| p as f64))), "output_tokens": spread(&self.column(|r| Some(r.tokens as f64))),
            "sent_late_ms": (self.late_ms * 1000.0).round() / 1000.0});
        if let Some(share) = self.share() {
            cell["goodput"] = json!({"ttft_ms": self.targets.ttft_ms, "itl_ms": self.targets.itl_ms, "good": self.good, "share": (share * 1e4).round() / 1e4,
                "per_s": stats(&self.good_per_s), "output_tps": stats(&self.good_tps)});
        }
    }

    /// The same in words, for the terminal.
    pub fn text(&self) -> String {
        let of = |xs: &[f64]| {
            let p = |p: f64| percentile(xs, p).map_or("-".to_string(), |x| if x < 10.0 { format!("{x:.2}") } else { format!("{x:.0}") });
            format!("{} / {} / {}", p(0.5), p(0.9), p(0.99))
        };
        let middle = |xs: &[f64]| super::median(xs).unwrap_or(0.0);
        let mut s = format!(
            "{} of {} requests answered; p50 / p90 / p99: first token {} ms, between tokens {} ms",
            self.answered.len(),
            self.asked,
            of(&self.column(|r| Some(r.ttft_ms))),
            of(&self.column(|r| r.itl_ms))
        );
        if let Some(share) = self.share() {
            s += &format!(
                "\ngoodput {:.2} requests/s, {:.1} output tokens/s: {} of {} ({:.1}%) had {}",
                middle(&self.good_per_s),
                middle(&self.good_tps),
                self.good,
                self.asked,
                share * 100.0,
                self.targets.words()
            );
        }
        s
    }
}

/// The rates of `--rate`: each of a list, or a search between two.
#[derive(Clone, Debug, PartialEq)]
enum Rates {
    /// Lowest first, each once.
    List(Vec<f64>),
    /// `LO..HI`: doubled from the first until too few requests meet the targets, then the gap halved until its ends are within a tenth of each other.
    Between(f64, f64),
}

/// A rate that was measured, and the share of its requests that met the targets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Point {
    pub rate: f64,
    pub share: Option<f64>,
}

/// What `--rate`, the targets and the flags beside them ask of every load.
#[derive(Clone, Debug)]
pub(super) struct Open {
    rates: Option<Rates>,
    pub burstiness: f64,
    pub targets: Targets,
    pub good_share: f64,
}

/// `x` to three digits, so that a load's name stays short.
fn three_digits(x: f64) -> f64 {
    let p = 10f64.powf(2.0 - x.log10().floor());
    (x * p).round() / p
}

impl Open {
    /// Read from the command line, and `loads` made what is sent at the rates: with --rate, a suite's loads are its kinds, each once and with no time between
    /// starts of its own, `--requests` (100) of each; loads by hand keep the number they were given.
    pub fn of(a: &Args, loads: &mut Vec<(String, usize)>) -> Result<Open> {
        let targets = Targets::of(a)?;
        let rates = a.flag("rate").map(|r| Rates::parse(r).ok_or_else(|| Error(format!("--rate {r}: requests a second, as 4, 1,2,4 or 1..32")))).transpose()?;
        for f in ["burstiness", "requests"] {
            if rates.is_none() && a.has(f) {
                return err(format!("--{f} is of the requests of --rate (a load by hand says its own: short+4rps~0.5:200)"));
            }
        }
        for (f, needs) in [("good-share", a.has("good-share")), ("rate LO..HI", matches!(rates, Some(Rates::Between(..))))] {
            if needs && !targets.any() {
                return err(format!("--{f} needs a target: --ttft-ms, --itl-ms or both"));
            }
        }
        let burstiness = a.flag("burstiness").map_or(Some(1.0), burstiness_of).ok_or_else(|| Error("--burstiness: a number, 0.05 or more".into()))?;
        let good_share: f64 = a.num("good-share", 0.9)?;
        if !(good_share > 0.0 && good_share <= 1.0) {
            return err(format!("--good-share {good_share}: a share of the requests, more than 0 and at most 1"));
        }
        if rates.is_some() {
            let by_hand = a.has("loads");
            let requests = a.has("requests").then(|| a.num("requests", 0usize)).transpose()?;
            if requests == Some(0) {
                return err("--requests: a number of requests, 1 or more");
            }
            let mut kinds: Vec<(String, usize)> = Vec::new();
            for (kind, n) in loads.iter() {
                let base = kind.split('+').next().unwrap_or(kind);
                if by_hand && base != kind {
                    return err(format!("--loads {kind}:{n} says when its requests come: not with --rate"));
                }
                let load = (base.to_string(), requests.unwrap_or(if by_hand { *n } else { 100 }));
                if !kinds.contains(&load) {
                    kinds.push(load);
                }
            }
            *loads = kinds;
        }
        Ok(Open { rates, burstiness, targets, good_share })
    }

    /// Whether every load is sent at the rates of `--rate`.
    pub fn rated(&self) -> bool {
        self.rates.is_some()
    }

    fn enough(&self, p: &Point) -> bool {
        p.share.is_some_and(|s| s >= self.good_share)
    }

    /// The next rate to measure after those measured, None when there is no more to learn.
    pub fn next(&self, measured: &[Point]) -> Option<f64> {
        match self.rates.as_ref()? {
            Rates::List(rates) => rates.get(measured.len()).copied(),
            Rates::Between(from, to) => {
                if measured.is_empty() {
                    return Some(*from);
                }
                let met = self.highest(measured)?;
                let missed = measured.iter().filter(|p| !self.enough(p)).map(|p| p.rate).fold(f64::INFINITY, f64::min);
                let next = if missed.is_finite() { three_digits((met * missed).sqrt()) } else { (met * 2.0).min(*to) };
                (missed > met * 1.1 && next > met && next < missed).then_some(next)
            }
        }
    }

    /// The highest rate measured at which enough requests met the targets, as they did at every lower rate that was measured.
    pub fn highest(&self, measured: &[Point]) -> Option<f64> {
        let mut by_rate = measured.to_vec();
        by_rate.sort_by(|a, b| a.rate.total_cmp(&b.rate));
        by_rate.iter().take_while(|p| self.enough(p)).last().map(|p| p.rate)
    }

    /// The result's `rate_sweep` entry of a load. `past_it` says whether a higher rate was measured and missed: where none was, the server may take more.
    pub fn sweep(&self, kind: &str, requests: usize, measured: &[Point]) -> Value {
        let highest = self.highest(measured);
        let past_it = measured.iter().any(|p| highest.is_none_or(|h| p.rate > h));
        json!({"prompt": kind, "requests": requests, "burstiness": shape(self.burstiness), "good_share": self.good_share, "ttft_ms": self.targets.ttft_ms, "itl_ms": self.targets.itl_ms,
            "highest_rate": highest, "past_it": past_it,
            "points": measured.iter().map(|p| json!({"rate": p.rate, "share": p.share.map(|s| (s * 1e4).round() / 1e4)})).collect::<Vec<_>>()})
    }

    /// The sweep's answer in words.
    pub fn answer(&self, kind: &str, measured: &[Point]) -> String {
        let share = format!("{}% of the requests had {}", (self.good_share * 1e4).round() / 100.0, self.targets.words());
        match self.highest(measured) {
            Some(h) if measured.iter().any(|p| p.rate > h) => format!("{kind}: {h} requests/s is the highest rate that passed: at least {share}"),
            Some(h) => format!("{kind}: {h} requests/s, the highest rate measured, passed: at least {share}. The server may take more"),
            None => format!("{kind}: the lowest rate measured did not pass: fewer than {share}"),
        }
    }

    /// What was asked, for the result's `config`.
    pub fn config(&self, a: &Args) -> Value {
        json!({"rate": a.flag("rate"), "burstiness": self.rated().then(|| shape(self.burstiness)), "ttft_ms": self.targets.ttft_ms, "itl_ms": self.targets.itl_ms,
            "good_share": self.targets.any().then_some(self.good_share)})
    }
}

/// A burstiness as JSON has it: a number, or "inf", which JSON has no number for.
pub(super) fn shape(burstiness: f64) -> Value {
    if burstiness.is_finite() {
        json!(burstiness)
    } else {
        json!("inf")
    }
}

impl Rates {
    fn parse(s: &str) -> Option<Rates> {
        if let Some((from, to)) = s.split_once("..") {
            return Some(Rates::Between(rate_of(from)?, rate_of(to)?)).filter(|r| matches!(r, Rates::Between(a, b) if a < b));
        }
        let mut rates = s.split(',').map(rate_of).collect::<Option<Vec<f64>>>()?;
        rates.sort_by(f64::total_cmp);
        rates.dedup();
        Some(Rates::List(rates))
    }
}

#[cfg(test)]
mod tests;
