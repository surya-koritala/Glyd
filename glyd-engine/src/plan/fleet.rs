//! `glyd fit MODEL --fleet` (#599): the replicas a workload needs, and the GPUs of each, from the GPU types on offer.
//!
//! The arithmetic. A request has `P` prompt tokens, of which the replica's cache holds the share `s`, so `U = (1 - s) P` are run, and writes `O` tokens. A
//! replica holds `m` requests at once: a decode step of `m` rows takes `t(m)` (each row's keys and values those of `P + O/2` tokens, a reply's middle), and a
//! request's prompt takes `p = U / (prompt tokens a second)`. The first token comes with the prompt, so a request decodes for `D = (O - 1) t(m)`.
//! - The work of `m` requests is one stretch of decode steps, which they share, and `m` prompts, which they do not: the replica carries at most
//!   `m / (D + m p)` requests a second.
//! - The other `m - 1` requests' prompts stand between a request's own steps: the mean time between its tokens is `t(m) (D + m p) / (D + p)`.
//! - The requests in flight are the requests a second times a request's time (Little's law).
//!
//! A share of what a replica carries is kept free (the headroom), and the replicas are the requests a second over what is left, rounded up. What it assumes:
//! requests spread evenly over the replicas, each replica holding the shared prefix, requests of one length, prompts and decode steps taking turns on the GPU
//! (none of one hidden in the other's), and means: how requests bunch as they arrive, and so how long one waits before its prompt starts, is not in it. The
//! time to a first token is therefore given as measured (a bench result's), or as the least it can be (`p`) and said to be that.
//!
//! `t(m)` and the prompts' rate are a running server's own capacity answer (`/v1/glyd/status`, #589), a `glyd bench` result's, or the planner's prediction. A
//! prediction is given where this GPU's class has runs that cover it (`uncovered`); any other is marked, and no fleet is answered from it.

use super::{gain_of, levels, planned, records_of, sizing_inputs, speed_users, Launch, LoadPlan, Machine, Shape, Source, Vendor, CALIBRATION, LOSSY_MIN_CTX};
use crate::args::Args;
use crate::ui::Refusal;
use serde_json::{json, Value};
use std::time::Duration;

/// The flags of `fit` that only `--fleet` reads.
const ITS_FLAGS: &[&str] = &["headroom", "itl-ms", "measured", "offer", "output-tokens", "prompt-tokens", "rate", "shared-prefix", "ttft-ms", "write-values"];
/// The flags of `fit` that say what `--fleet` works out, or that place one computer's plan by hand.
const NOT_WITH: &[&str] = &["cluster", "context", "ctx", "device", "devices", "draft", "expert-cache", "machine", "pack", "split", "users"];
/// The share of what a replica carries that is kept free where `--headroom` does not say.
const HEADROOM: f64 = 0.3;
/// The requests at once a predicted replica is tried with: up to the most the chart takes (`model.users`).
const AT_ONCE: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
/// How far a load may be from one that was measured and still be called the same, as a share of it.
const NEAR: f64 = 0.1;
const SCHEMA: &str = "glyd-fleet/1";
const EXAMPLE: &str = "glyd fit MODEL --fleet --rate 5 --prompt-tokens 1000 --output-tokens 200 --itl-ms 40 --offer rtx4090,a6000";

type Done<T> = Result<T, Refusal>;

/// What is asked: the workload, the targets (ms) and the share kept free.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Load {
    /// Requests a second.
    rate: f64,
    prompt: usize,
    output: usize,
    /// The share of a prompt that a replica's cache holds.
    shared: f64,
    ttft: Option<f64>,
    itl: Option<f64>,
    headroom: f64,
}

impl Load {
    /// The prompt tokens a request runs: at least the last one, whose row gives the first token.
    fn run(&self) -> f64 {
        ((1.0 - self.shared) * self.prompt as f64).max(1.0)
    }

    /// The tokens a decode step reads of a sequence, in the middle of its reply.
    fn positions(&self) -> f64 {
        self.prompt as f64 + self.output as f64 / 2.0
    }

    /// The tokens a request takes.
    fn context(&self) -> usize {
        self.prompt + self.output
    }

    /// The context a replica is loaded with: a request's tokens, and no less than the least a level is loaded at.
    fn loaded(&self) -> usize {
        self.context().max(LOSSY_MIN_CTX)
    }
}

/// A GPU type on offer: a machine `fit` knows, and the price of one of its GPUs an hour where the user gave one.
#[derive(Clone, Debug, PartialEq)]
struct Offer {
    name: String,
    price: Option<f64>,
}

/// Where an offer's two times come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Times {
    Measured,
    Predicted,
}

/// A replica as it would be loaded, and its two times at `at_once` requests.
#[derive(Clone, Debug, PartialEq)]
struct Point {
    at_once: usize,
    /// The users the server is started for.
    users: usize,
    context: usize,
    level: String,
    gpus: usize,
    step_ms: f64,
    prompt_rate: f64,
    /// The time to a first token measured with `at_once` requests come together (a bench result's), ms.
    first_ms: Option<f64>,
    /// Why its times are no figures to plan by: empty where they are measured, or predicted within what the class's runs cover.
    marks: Vec<String>,
    /// The server's other arguments that load this plan, or why they are not known.
    args: Result<Vec<String>, String>,
}

/// What a replica carries at a point (the module's arithmetic).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Carried {
    /// Requests a second, all of them, the headroom not yet taken.
    rate: f64,
    /// The mean time between a request's tokens, ms.
    itl: f64,
    /// A prompt's own time, ms: the least a first token takes.
    prompt_ms: f64,
    in_flight: f64,
}

fn carried(l: &Load, p: &Point) -> Carried {
    let m = p.at_once as f64;
    let prompt_ms = 1000.0 * l.run() / p.prompt_rate;
    let decode = (l.output - 1) as f64 * p.step_ms;
    let all = decode + m * prompt_ms;
    let (rate, itl) = (1000.0 * m / all, p.step_ms * all / (decode + prompt_ms));
    Carried { rate, itl, prompt_ms, in_flight: rate * (prompt_ms + (l.output - 1) as f64 * itl) / 1000.0 }
}

impl Point {
    /// The time to a first token over its target: measured, else the least it can be. Whether it is measured.
    fn first(&self, c: &Carried) -> (f64, bool) {
        self.first_ms.map_or((c.prompt_ms, false), |t| (t, true))
    }

    /// The largest of its times over their targets: past 1, a target is missed.
    fn over(&self, l: &Load) -> f64 {
        let c = carried(l, self);
        let of = |time: f64, target: Option<f64>| target.map_or(0.0, |t| time / t);
        of(c.itl, l.itl).max(of(self.first(&c).0, l.ttft))
    }
}

/// Replicas of `each` requests a second (the headroom taken) for `rate` of them.
fn replicas(rate: f64, each: f64) -> u64 {
    ((rate / each - 1e-9).ceil() as u64).max(1)
}

/// The point to run an offer at: of those that miss no target, one with no mark before one with, then the most requests a second a GPU, then the fewest at once.
/// Where every one misses, the one nearest to its targets (Err).
fn choose<'a>(l: &Load, points: &'a [Point]) -> Result<&'a Point, Option<&'a Point>> {
    let clean = |p: &&Point| p.marks.is_empty();
    let meets: Vec<&Point> = points.iter().filter(|p| p.over(l) <= 1.0).collect();
    let of: Vec<&Point> = if meets.iter().any(clean) { meets.into_iter().filter(clean).collect() } else { meets };
    let each = |p: &Point| carried(l, p).rate / p.gpus.max(1) as f64;
    let best = of.into_iter().reduce(|a, b| if each(b) > each(a) * (1.0 + 1e-9) { b } else { a });
    best.ok_or_else(|| {
        let any = points.iter().any(|p| p.marks.is_empty());
        points.iter().filter(|p| !any || p.marks.is_empty()).min_by(|a, b| a.over(l).total_cmp(&b.over(l)))
    })
}

// ---- where the two times come from

/// An offer looked at: where its times come from in words, the GPU, and its points; `why` it has none.
#[derive(Debug)]
struct Looked {
    offer: Offer,
    from: Times,
    source: String,
    gpu: String,
    points: Vec<Point>,
    why: Option<String>,
}

/// What of a prediction for `users` sequences at `positions`, with prompts of `prompt` tokens, no run of the GPU's class covers, in words. The planner's figures
/// are fitted to the runs of `records`: each is of one GPU with every weight in its memory, so many sequences at once and so many tokens long.
fn uncovered(records: &[Value], class: &str, source: Source, sh: &Shape, lp: &LoadPlan, l: &Load, users: usize) -> Vec<String> {
    let mut why = Vec::new();
    let of: Vec<&Value> = records.iter().filter(|r| r["class"] == class && r["features"]["in_vram"] == true).collect();
    if source != Source::Own || of.is_empty() {
        return vec![format!("no run on this class of GPU ({class}) is in the calibration: its times are taken from other classes'")];
    }
    if lp.spread.as_ref().is_some_and(|s| s.devices.len() > 1) {
        why.push("no run of a model over several GPUs is in the calibration".to_string());
    }
    if lp.experts.is_some() || lp.spread.as_ref().is_some_and(|s| s.host_bytes > 0 || s.dense > 0) {
        why.push("no run with weights in the computer's memory is in the calibration".to_string());
    }
    if sh.is_moe() && !of.iter().any(|r| r["features"]["moe_layers"].as_f64().is_some_and(|n| n > 0.0)) {
        why.push(format!("no run of a mixture of experts on this class of GPU ({class}) is in the calibration"));
    }
    if gain_of(sh, super::drafts(lp)) != 1.0 {
        why.push("no run of a draft head's rounds with several requests is in the calibration: its steps are taken without them".to_string());
    }
    let lossless = lp.level == "penguin";
    let of: Vec<&Value> = of.into_iter().filter(|r| (r["features"]["lossless"] == true) == lossless).collect();
    if of.is_empty() {
        why.push(format!("no run at a {} level on this class of GPU ({class}) is in the calibration", if lossless { "lossless" } else { "lossy" }));
        return why;
    }
    let num = |v: &Value| v.as_f64().unwrap_or(0.0);
    let long = |n: usize| of.iter().filter(|r| num(&r["users"]) >= n as f64).map(|r| num(&r["positions"])).fold(0.0, f64::max);
    if long(users) * (1.0 + NEAR) < l.positions() {
        let most = of.iter().map(|r| num(&r["users"])).fold(0.0, f64::max) as usize;
        why.push(match users > most {
            true => format!("the calibration's runs on this class of GPU ({class}) hold at most {most} sequences at once, not {users}"),
            false => format!(
                "the calibration's runs on this class of GPU ({class}) with {users} sequences at once are of at most {:.0} tokens each, not {:.0}",
                long(users),
                l.positions()
            ),
        });
    }
    let prompts: Vec<f64> = of.iter().filter(|r| r["measured"]["prefill"].is_number()).map(|r| num(&r["measured"]["prompt_tokens"])).collect();
    let (least, most) = (prompts.iter().copied().fold(f64::INFINITY, f64::min), prompts.iter().copied().fold(0.0, f64::max));
    if prompts.is_empty() {
        why.push(format!("no prompt's time at this kind of level on this class of GPU ({class}) is in the calibration"));
    } else if l.run() < least * (1.0 - NEAR) || l.run() > most * (1.0 + NEAR) {
        why.push(format!("the calibration's prompts on this class of GPU ({class}) are of {least:.0} to {most:.0} tokens, not the {:.0} run here", l.run()));
    }
    why
}

/// The words of a server's arguments, past its model, context and users, that place the plan in a pod, which is given its GPUs alone, numbered from 0.
fn placed(lp: &LoadPlan, serve: Option<&str>, gpus: &[i32]) -> Result<Vec<String>, String> {
    if gpus.len() < 2 {
        return Ok(Vec::new());
    }
    let words = serve.and_then(|s| s.split_once(&format!(" --users {}", lp.users))).map(|(_, w)| w.split_whitespace().map(String::from).collect::<Vec<_>>());
    match words {
        Some(w) if w.iter().any(|x| x == "nccl") => Err("the container's image has no NCCL, which this plan uses".into()),
        Some(w) if gpus.iter().enumerate().all(|(i, g)| i as i32 == *g) => Ok(w),
        _ => Err("the plan's GPUs are not the first of the machine".into()),
    }
}

/// `offer` by the planner: a plan for each number of requests at once that loads, at the level the plan of one request has where none is named.
fn by_plan(a: &Args, offer: &Offer, l: &Load) -> Done<Looked> {
    let mut out = Looked {
        offer: offer.clone(),
        from: Times::Predicted,
        source: "the planner's prediction, its times at the slow end of the band its class's runs give".into(),
        gpu: String::new(),
        points: Vec::new(),
        why: None,
    };
    let base = a.with(&["machine"], offer.name.clone()).with(&["context", "ctx"], l.loaded().to_string());
    let mut model = a.need(1, "MODEL").map_err(|e| Refusal::new(e.msg, EXAMPLE))?.to_string();
    let records = records_of(CALIBRATION);
    for at_once in AT_ONCE {
        let mut one = base.with(&["users"], at_once.to_string());
        one.pos[1].clone_from(&model);
        // (the fleet's own flags are no part of a machine's plan)
        one.flags.retain(|(k, _)| k != "fleet" && !ITS_FLAGS.contains(&k.as_str()));
        let stop = |out: &mut Looked, why: String| {
            if out.points.is_empty() {
                out.why = Some(why);
            }
        };
        let p = match planned(&one) {
            Ok(p) => p,
            Err(r) if r.code == crate::ui::CANNOT || at_once > 1 => {
                stop(&mut out, r.what);
                break;
            }
            Err(r) => return Err(r),
        };
        if let Some(d) = p.machine.devices.first() {
            out.gpu.clone_from(&d.name);
        }
        if let Some(r) = &p.refusal {
            stop(&mut out, r.what.clone());
            break;
        }
        let Some((c, lp)) = p.plan.chosen.as_ref().and_then(|c| Some((c, c.load.as_ref()?))) else {
            stop(&mut out, "the planner has no loader's plan of this model there".into());
            break;
        };
        if lp.users < at_once || lp.context < l.context() {
            stop(&mut out, format!("a request of {} tokens does not fit: the plan holds {}", l.context(), lp.context));
            break;
        }
        let Some((main, ..)) = sizing_inputs(&one, &p.machine, false) else {
            stop(&mut out, "it has no GPU the planner knows".into());
            break;
        };
        let d = &p.machine.devices[main];
        if d.vendor != Vendor::Nvidia {
            stop(&mut out, "the planner has no calibrated times for this maker's GPUs".into());
            break;
        }
        if let Some(why) = c.unmodelled {
            stop(&mut out, format!("the planner has no time for it: {why}"));
            break;
        }
        // (a step's time, not the tokens a draft head's rounds would add to it; at the slow end of the class's band)
        let speed = speed_users(&p.shape, &p.machine, main, lp, l.positions(), at_once) / gain_of(&p.shape, super::drafts(lp)) * d.band()[0];
        let Some(prompt_rate) = super::prefill_at(&p.shape, d, l.run()).filter(|r| r.is_finite() && *r > 0.0 && speed.is_finite() && speed > 0.0) else {
            stop(&mut out, "the planner has no time for a prompt there".into());
            break;
        };
        let mut gpus = lp.spread.as_ref().map_or_else(|| vec![main as i32], |s| s.devices.clone());
        gpus.sort_unstable();
        gpus.dedup();
        if at_once == 1 {
            model = format!("{}:{}", levels::split_tag(&model).0, lp.level);
        }
        let launch = Launch::of(&model, c, &p.machine);
        let args = placed(lp, launch.as_ref().and_then(|x| x.serve.as_deref()), &gpus).map(|mut w| {
            w.extend(a.has("no-draft").then(|| "--no-draft".to_string()));
            w
        });
        out.points.push(Point {
            at_once,
            users: at_once,
            context: lp.context,
            level: lp.level.to_string(),
            gpus: gpus.len().max(1),
            step_ms: 1000.0 / speed,
            prompt_rate,
            first_ms: None,
            marks: uncovered(&records, &super::class_of(d.cc), d.prior.source, &p.shape, lp, l, at_once),
            args,
        });
    }
    Ok(out)
}

/// A text of a server's answer or a result file, in one line: what they say is printed, so no control character of theirs is kept, a newline neither. None
/// where nothing is left of it.
fn said(v: &Value) -> Option<String> {
    let text: String = v.as_str()?.chars().filter(|c| !c.is_control()).collect();
    Some(text.trim().to_string()).filter(|t| !t.is_empty())
}

/// A name of a model without its level and its organisation, in small letters: what two ways of naming one release have in common.
fn stem(model: &str) -> String {
    levels::split_tag(model).0.trim_end_matches('/').rsplit('/').next().unwrap_or_default().to_ascii_lowercase()
}

/// Whether what was measured is what is asked for: the level where one is named, and the GPU's class.
fn same(asked: &str, offer: &Offer, level: Option<&str>, cc: Option<&str>) -> Result<(), String> {
    if let (Some(want), Some(got)) = (levels::split_tag(asked).1, level) {
        if want != got {
            return Err(format!("it was measured at {got}, not {want}"));
        }
    }
    let class = Machine::preset(&offer.name).and_then(|m| m.devices.first().map(|d| format!("{}.{}", d.cc.0, d.cc.1)));
    match (class, cc) {
        (Some(want), Some(got)) if want != got => Err(format!("it was measured on a GPU of compute capability {got}, and {} is {want}", offer.name)),
        _ => Ok(()),
    }
}

/// The mark of a measurement whose model is not known to be the one asked for.
fn other_model(asked: &str, names: &[Option<String>]) -> Option<String> {
    let named: Vec<&String> = names.iter().flatten().collect();
    (!named.iter().any(|n| stem(n) == stem(asked))).then(|| match named.first() {
        Some(n) => format!("it is of {n}, which is not known to be {asked}"),
        None => "it does not say which model it is of".to_string(),
    })
}

/// `offer` by a running server's own answers: `status` (`/v1/glyd/status`) and `info` (`/v1/glyd/info`).
fn by_server(asked: &str, offer: &Offer, l: &Load, at: &str, status: &Value, info: &Value) -> Looked {
    let gpu = said(&info["device"]["name"]).unwrap_or_else(|| "a GPU it does not name".into());
    let mut out = Looked {
        offer: offer.clone(),
        from: Times::Measured,
        source: format!("the capacity answer of the server at {at}"),
        gpu,
        points: Vec::new(),
        why: None,
    };
    let points = || -> Result<Vec<Point>, String> {
        let level = said(&info["level"]["effective"]);
        same(asked, offer, level.as_deref(), said(&info["device"]["compute_capability"]).as_deref())?;
        let cap = &status["capacity"];
        let most = cap["sequences_most"].as_u64().filter(|n| *n > 0).ok_or("it gives no capacity: is it a glyd server that has loaded its model?")? as usize;
        let context = info["limits"]["context_tokens"].as_u64().or_else(|| status["ctx"].as_u64()).unwrap_or(0) as usize;
        if context < l.context() {
            return Err(format!("its context is {context} tokens, and a request here takes {}", l.context()));
        }
        let profile = &cap["profile"];
        let need = "POST /v1/glyd/capacity/benchmark on that server's computer fills it (docs/serve-api.md, Capacity)";
        let term = |k: &str| profile["decode_step_ms"][k].as_f64().filter(|x| x.is_finite() && *x >= 0.0);
        let (Some(base), Some(row), Some(kv)) = (term("base"), term("per_row"), term("per_1k_kv_tokens")) else {
            return Err(format!("it has no profile of its steps yet: {need}"));
        };
        let prompt_rate = profile["prefill_tokens_per_second"].as_f64().filter(|x| x.is_finite() && *x > 0.0);
        let prompt_rate = prompt_rate.ok_or_else(|| format!("its profile has no prompt's time yet: {need}"))?;
        // (the sequences this long that fit beside those that run now: the shortest length it answers for that is as long)
        let lengths = cap["by_length"].as_array().into_iter().flatten();
        let room = lengths
            .filter_map(|x| Some((x["tokens"].as_u64()? as usize, x["more_sequences"].as_u64()? as usize)))
            .filter(|(tokens, _)| *tokens >= l.context())
            .min_by_key(|(tokens, _)| *tokens);
        let (_, more) = room.ok_or_else(|| format!("its KV cache holds no sequence of {} tokens", l.context()))?;
        if more == 0 {
            return Err(format!("it has no room for a sequence of {} tokens now: ask it while it is idle", l.context()));
        }
        let mut gpus: Vec<i64> = info["memory"]["devices"].as_array().into_iter().flatten().filter_map(|d| d["gpu"].as_i64()).collect();
        gpus.sort_unstable();
        gpus.dedup();
        let args = match gpus.len() {
            0 | 1 => Ok(Vec::new()),
            n => Err(format!("the server runs over {n} GPUs, and its answers do not say how its layers are cut")),
        };
        let other = other_model(asked, &[said(&status["model"]), said(&info["model"]["id"]), said(&info["model"]["repo"])]);
        let points = (1..=most.min(more)).map(|m| {
            let mut marks: Vec<String> = other.iter().cloned().collect();
            if m > 1 && row == 0.0 {
                marks.push(format!("its steps so far show no cost of a second request at once, so they say nothing of {m}: {need}"));
            }
            Point {
                at_once: m,
                users: most,
                context,
                level: level.clone().unwrap_or_default(),
                gpus: gpus.len().max(1),
                step_ms: base + row * m as f64 + kv * m as f64 * l.positions() / 1000.0,
                prompt_rate,
                first_ms: None,
                marks,
                args: args.clone(),
            }
        });
        Ok(points.filter(|p| p.step_ms > 0.0).collect())
    };
    match points() {
        Ok(p) => out.points = p,
        Err(why) => out.why = Some(why),
    }
    out
}

/// `offer` by a `glyd bench` result: each load of it that is this workload's (its prompt and its tokens' positions within `NEAR`), with no failed request and
/// no more requests at once than the server runs.
fn by_bench(asked: &str, offer: &Offer, l: &Load, file: &str, r: &Value) -> Looked {
    let gpu = said(&r["machine"]["gpu"]).unwrap_or_else(|| "a GPU it does not name".into());
    let mut out =
        Looked { offer: offer.clone(), from: Times::Measured, source: format!("the bench result {file}, its medians"), gpu, points: Vec::new(), why: None };
    let points = || -> Result<Vec<Point>, String> {
        if r["schema"] != "glyd-bench/1" {
            return Err("it is no result of glyd bench (glyd-bench/1)".into());
        }
        if r["contention"]["busy_before"] == true {
            return Err("its GPU was busy with something else when it was made".into());
        }
        if let Some(e) = said(&r["server"]["engine"]).filter(|e| e != "glyd") {
            return Err(format!("it is of {e}, not of glyd"));
        }
        let level = said(&r["model"]["level"]);
        same(asked, offer, level.as_deref(), said(&r["machine"]["compute_capability"]).as_deref())?;
        let marks: Vec<String> = other_model(asked, &["argument", "source", "id"].map(|k| said(&r["model"][k]))).into_iter().collect();
        let made = r["config"]["max_tokens"].as_f64().unwrap_or(0.0);
        let users = r["server"]["concurrency"].as_u64().or_else(|| r["server"]["users"].as_u64()).map(|n| n as usize);
        let near = |got: f64, want: f64| (got / want - 1.0).abs() <= NEAR;
        let med = |c: &Value, k: &str| c[k]["median"].as_f64().filter(|x| x.is_finite() && *x > 0.0);
        let cells = r["cells"].as_array().into_iter().flatten().filter_map(|c| {
            let (at_once, prompt) = (c["conc"].as_u64()? as usize, c["prompt_tokens"].as_f64()?);
            // (requests that come one after another, conversations and prompts with a common start are other workloads)
            let plain = c["prompt"].as_str().is_some_and(|k| !k.contains(['+', '*']) && !k.starts_with("same"));
            let fits = near(prompt, l.prompt as f64) && near(prompt + made / 2.0, l.positions());
            if !plain || !fits || at_once == 0 || c["errors"] != 0 || users.is_some_and(|u| at_once > u) {
                return None;
            }
            Some(Point {
                at_once,
                users: users.unwrap_or(at_once),
                context: l.loaded(),
                level: level.clone().unwrap_or_default(),
                gpus: 1,
                step_ms: med(c, "itl_ms")?,
                prompt_rate: med(c, "prefill_tps")?,
                first_ms: Some(1000.0 * med(c, "ttft_s")?),
                marks: marks.clone(),
                args: Ok(Vec::new()),
            })
        });
        let cells: Vec<Point> = cells.collect();
        match cells.is_empty() {
            true => Err(format!(
                "none of its loads is this one's ({} prompt tokens, {} written): glyd bench {asked} --loads {}t:1,{}t:8 --max-tokens {} --out FILE",
                l.prompt, l.output, l.prompt, l.prompt, l.output
            )),
            false => Ok(cells),
        }
    };
    match points() {
        Ok(p) => out.points = p,
        Err(why) => out.why = Some(why),
    }
    out
}

/// One answer of the server the user named, asked with the key of GLYD_API_KEY: bounded in time and in bytes, no redirect followed (the key goes to the
/// address named and nowhere else), and the key never in plain http through a proxy.
fn ask(server: &str, path: &str) -> Result<Value, String> {
    if let Some(by) = crate::net::offline() {
        return Err(format!("offline ({by})"));
    }
    let url = format!("{}{path}", server.trim_end_matches('/'));
    let via = crate::net::route(&url)?;
    let client = crate::net::Client::new(|b| {
        b.http_status_as_error(false).max_redirects(0).timeout_connect(Some(Duration::from_secs(5))).timeout_global(Some(Duration::from_secs(20)))
    });
    let key = std::env::var("GLYD_API_KEY").ok().filter(|k| !k.is_empty() && (via.is_none() || url.starts_with("https://")));
    let r = client.agent(via.as_ref()).get(&url);
    let got = key.iter().fold(r, |r, k| r.header("Authorization", format!("Bearer {k}"))).call();
    let mut r = got.map_err(|e| crate::net::why(&e, &url, via.as_ref()).to_string())?;
    let text = r.body_mut().with_config().limit(1 << 20).read_to_string().map_err(|e| e.to_string())?;
    match r.status().as_u16() {
        200 => serde_json::from_str(&text).map_err(|_| format!("{path} is not JSON")),
        401 => Err(format!("{path} answered 401: give the server's key in GLYD_API_KEY")),
        code => Err(format!("{path} answered {code}")),
    }
}

/// `offer` by what the user names for it: a server's address, or a bench result's file.
fn by_measured(asked: &str, offer: &Offer, l: &Load, at: &str) -> Done<Looked> {
    if at.starts_with("http://") || at.starts_with("https://") {
        let shown = crate::net::shown(at);
        let of = |path: &str| {
            ask(at, path).map_err(|e| Refusal::new(crate::ui::clean(&format!("--measured {}={shown}: {e}", offer.name)), "The address of a running glyd serve"))
        };
        return Ok(by_server(asked, offer, l, &shown, &of("/v1/glyd/status")?, &of("/v1/glyd/info")?));
    }
    let bad =
        |e: String| Refusal::new(format!("--measured {}={at}: {e}", offer.name), "A result file of glyd bench --out, or http://HOST:PORT of a running server");
    let text = std::fs::read_to_string(at).map_err(|e| bad(e.to_string()))?;
    let result: Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
    Ok(by_bench(asked, offer, l, at, &result))
}

// ---- the answer

/// An offer with its point chosen: how many replicas, or the nearest miss.
struct Row {
    of: Looked,
    /// The point, what it carries, and the replicas (None: it misses a target).
    at: Option<(Point, Carried, Option<u64>)>,
}

impl Row {
    fn new(l: &Load, of: Looked) -> Row {
        let at = match choose(l, &of.points) {
            Ok(p) => {
                let c = carried(l, p);
                Some((p.clone(), c, Some(replicas(l.rate, c.rate * (1.0 - l.headroom)))))
            }
            Err(near) => near.map(|p| (p.clone(), carried(l, p), None)),
        };
        Row { of, at }
    }

    /// The point, what it carries and the replicas, where the offer is an answer: it misses no target, and none of its times is marked.
    fn answer(&self) -> Option<(&Point, &Carried, u64)> {
        self.at.as_ref().filter(|(p, ..)| p.marks.is_empty()).and_then(|(p, c, n)| Some((p, c, (*n)?)))
    }

    fn cost(&self) -> Option<f64> {
        let (p, _, n) = self.answer()?;
        Some(self.of.offer.price? * (n * p.gpus as u64) as f64)
    }

    /// What its times are, a word for the reader.
    fn basis(&self, p: &Point) -> &'static str {
        match (self.of.from, p.marks.is_empty()) {
            (Times::Measured, true) => "measured",
            (Times::Predicted, true) => "predicted",
            (Times::Measured, false) => "measured, not known to hold here",
            (Times::Predicted, false) => "predicted outside the calibration",
        }
    }

    fn json(&self, l: &Load) -> Value {
        let mut v = json!({"offer": self.of.offer.name, "price_per_gpu_hour": self.of.offer.price, "gpu": self.of.gpu, "source": self.of.source, "refused": self.of.why});
        let Some((p, c, n)) = &self.at else { return v };
        let basis = self.basis(p);
        let given = |x: f64| json!({"value": round(x), "basis": basis});
        let worked = |x: f64| json!({"value": round(x), "worked_out_from": basis});
        let (first, measured) = p.first(c);
        for (k, x) in [
            ("basis", json!(basis)),
            ("not_covered", json!(p.marks)),
            ("meets_targets", json!(n.is_some())),
            ("replicas", json!(n)),
            ("gpus_per_replica", json!(p.gpus)),
            ("gpus", json!(n.map(|n| n * p.gpus as u64))),
            ("cost_per_hour", json!(self.cost().map(round))),
            ("level", json!(p.level)),
            ("context", json!(p.context)),
            ("users", json!(p.users)),
            ("requests_at_once", json!(p.at_once)),
            ("decode_step_ms", given(p.step_ms)),
            ("prompt_tokens_per_second", given(p.prompt_rate)),
            ("requests_per_second_per_replica", worked(c.rate)),
            ("requests_per_second_per_replica_with_headroom", worked(c.rate * (1.0 - l.headroom))),
            ("between_tokens_ms", worked(c.itl)),
            ("first_token_ms", if measured { given(first) } else { Value::Null }),
            ("first_token_ms_at_least", if measured { Value::Null } else { worked(first) }),
        ] {
            v[k] = x;
        }
        v
    }

    fn text(&self, l: &Load) -> String {
        let price = self.of.offer.price.map_or(String::new(), |p| format!(", {p} a GPU an hour"));
        let gpu = if self.of.gpu.is_empty() { String::new() } else { format!(" ({})", self.of.gpu) };
        let mut s = format!("  {}{gpu}{price}: ", self.of.offer.name);
        let Some((p, c, n)) = &self.at else {
            return s + &format!("no plan: {}\n", self.of.why.as_deref().unwrap_or("nothing is known of it"));
        };
        let basis = self.basis(p);
        s += &match n {
            Some(n) if p.marks.is_empty() => format!("{}, {} in all\n", count(*n, "replica"), count(n * p.gpus as u64, "GPU")),
            Some(_) => "not answered: its times are an estimate outside what was measured\n".to_string(),
            None => "misses the targets; the nearest it comes:\n".to_string(),
        };
        s += &format!(
            "    a replica: {}, level {}, {} tokens of context, started for {}; {} at once here\n",
            count(p.gpus as u64, "GPU"),
            if p.level.is_empty() { "not said" } else { &p.level },
            p.context,
            count(p.users as u64, "user"),
            count(p.at_once as u64, "request")
        );
        s += &format!("    {basis}: {} ms a decode step, {} prompt tokens/s\n", figure(p.step_ms), figure(p.prompt_rate));
        let against = |x: f64, target: Option<f64>| target.map_or(String::new(), |t| format!(" (target {}{})", figure(t), if x > t { ": missed" } else { "" }));
        let (first, measured) = p.first(c);
        s += &format!(
            "    worked out from them ({basis}): {} requests/s a replica, {} with {:.0}% kept free; {} ms between tokens{}\n",
            figure(c.rate),
            figure(c.rate * (1.0 - l.headroom)),
            l.headroom * 100.0,
            figure(c.itl),
            against(c.itl, l.itl)
        );
        s += &match measured {
            true => {
                format!("    first token, measured with {} come together: {} ms{}\n", count(p.at_once as u64, "request"), figure(first), against(first, l.ttft))
            }
            false => format!(
                "    first token: at least {} ms, the prompt's own time ({basis}){}; its wait under this load is not known\n",
                figure(first),
                against(first, l.ttft)
            ),
        };
        s += &format!("    from: {}\n", self.of.source);
        p.marks.iter().for_each(|m| s += &format!("    not covered: {m}\n"));
        s
    }
}

/// Three figures of a number, as they are read: a plan is no closer than that.
fn round(x: f64) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let to = 10f64.powi(2 - x.abs().log10().floor() as i32);
    (x * to).round() / to
}

fn figure(x: f64) -> String {
    format!("{}", round(x))
}

fn count(n: u64, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// The answer: `rows`' offers that are one, the best first (by cost where every one has the user's price, else by GPUs, then by replicas), then the rest.
struct Fleet {
    model: String,
    load: Load,
    rows: Vec<Row>,
    /// Whether the order is by cost.
    by_cost: bool,
}

impl Fleet {
    fn new(model: &str, load: Load, looked: Vec<Looked>) -> Fleet {
        let mut rows: Vec<Row> = looked.into_iter().map(|x| Row::new(&load, x)).collect();
        let mut answers = rows.iter().filter(|r| r.answer().is_some()).peekable();
        let by_cost = answers.peek().is_some() && answers.all(|r| r.of.offer.price.is_some());
        let key = |r: &Row| r.answer().map(|(p, _, n)| (r.cost().filter(|_| by_cost).unwrap_or(0.0), n * p.gpus as u64, n));
        rows.sort_by(|a, b| match (key(a), key(b)) {
            (Some(x), Some(y)) => x.0.total_cmp(&y.0).then((x.1, x.2).cmp(&(y.1, y.2))),
            (x, y) => y.is_some().cmp(&x.is_some()),
        });
        Fleet { model: model.to_string(), load, rows, by_cost }
    }

    fn best(&self) -> Option<(&Row, &Point, &Carried, u64)> {
        let r = self.rows.first()?;
        r.answer().map(|(p, c, n)| (r, p, c, n))
    }

    /// What none of the figures says, in words.
    fn not_known(&self) -> Vec<String> {
        let guessed = self.best().is_none_or(|(_, p, ..)| p.first_ms.is_none());
        let l = &self.load;
        let mut out = Vec::new();
        if guessed {
            out.push(format!(
                "the time to a first token under this load: how long a request waits before its prompt starts is in no figure here{}. glyd bench {} --loads {}t:N --max-tokens {} --out FILE measures it with N requests come together (--measured NAME=FILE)",
                if l.ttft.is_some() { ", so that target is held only against the prompt's own time" } else { "" },
                self.model,
                l.prompt,
                l.output
            ));
        }
        out
    }

    /// Why there is no answer: the nearest miss of those that are measured or covered, else that nothing is.
    fn refusal(&self) -> Option<Refusal> {
        if self.best().is_some() {
            return None;
        }
        let l = &self.load;
        let missed = self.rows.iter().filter_map(|r| r.at.as_ref().filter(|(p, _, n)| n.is_none() && p.marks.is_empty()).map(|(p, c, _)| (r, p, c)));
        Some(match missed.min_by(|a, b| a.1.over(l).total_cmp(&b.1.over(l))) {
            Some((r, p, c)) => {
                let (first, measured) = p.first(c);
                let mut near = Vec::new();
                if let Some(t) = l.itl.filter(|t| c.itl > *t) {
                    near.push(format!("{} ms between tokens against {}", figure(c.itl), figure(t)));
                }
                if let Some(t) = l.ttft.filter(|t| first > *t) {
                    near.push(format!("a first token after {}{} ms against {}", if measured { "" } else { "at least " }, figure(first), figure(t)));
                }
                Refusal::unsupported(
                    format!("nothing on offer meets the targets: the nearest is {} at {}, {} ({})", r.of.offer.name, p.level, near.join(" and "), r.basis(p)),
                    "A lower level (MODEL:LEVEL), other GPUs (--offer), or wider targets (--itl-ms, --ttft-ms)",
                )
            }
            None => Refusal::unsupported(
                "no fleet is answered: nothing on offer has times that are measured, or predicted within what the calibration covers",
                "Measure a replica: --measured NAME=http://HOST:PORT of a running glyd serve, or --measured NAME=FILE of glyd bench --out",
            ),
        })
    }

    fn json(&self) -> Value {
        let l = &self.load;
        let best = self.best().map(|(r, p, _, n)| json!({"offer": r.of.offer.name, "replicas": n, "gpus_per_replica": p.gpus, "level": p.level, "users": p.users, "basis": r.basis(p)}));
        json!({
            "schema": SCHEMA, "model": self.model,
            "workload": {"requests_per_second": l.rate, "prompt_tokens": l.prompt, "output_tokens": l.output, "shared_prefix": l.shared},
            "targets": {"first_token_ms": l.ttft, "between_tokens_ms": l.itl}, "headroom": l.headroom,
            "answer": best, "order": if self.by_cost { "cost" } else { "gpus" },
            "offers": self.rows.iter().map(|r| r.json(l)).collect::<Vec<_>>(), "not_known": self.not_known(),
            "refusal": self.refusal().map(|r| r.what),
        })
    }

    fn text(&self) -> String {
        let l = &self.load;
        let shared = if l.shared > 0.0 { format!(" ({:.0}% of them a shared prefix)", l.shared * 100.0) } else { String::new() };
        let targets: Vec<String> = [("a first token within", l.ttft), ("between tokens", l.itl)]
            .iter()
            .filter_map(|(what, t)| t.map(|t| if what.starts_with('a') { format!("{what} {} ms", figure(t)) } else { format!("{} ms {what}", figure(t)) }))
            .collect();
        let mut s = format!(
            "Workload: {} requests/s, {} prompt tokens{shared}, {} written · targets: {} · {:.0}% of a replica kept free\n",
            l.rate,
            l.prompt,
            l.output,
            targets.join(", "),
            l.headroom * 100.0
        );
        s += &match self.best() {
            Some((r, p, _, n)) => format!(
                "Fleet: {} of {}, {} each, {} at {} started for {} ({}){}\n",
                count(n, "replica"),
                r.of.offer.name,
                count(p.gpus as u64, "GPU"),
                levels::split_tag(&self.model).0,
                if p.level.is_empty() { "the level measured" } else { &p.level },
                count(p.users as u64, "user"),
                r.basis(p),
                r.cost().filter(|_| self.by_cost).map_or(String::new(), |c| format!(", {} an hour at the price given", figure(c)))
            ),
            None => "Fleet: none\n".to_string(),
        };
        s += &format!("The offers, {}:\n", if self.by_cost { "the cheapest first by the prices given" } else { "the fewest GPUs first" });
        self.rows.iter().for_each(|r| s += &r.text(l));
        self.not_known().iter().for_each(|w| s += &format!("not known: {w}\n"));
        s
    }

    /// The answer as a values file of the Helm chart (deploy/helm/glyd), with the bounds and the targets its autoscaling is given. JSON under a comment, which
    /// is YAML; the autoscaling itself is left off, as the chart has it.
    fn values(&self) -> Result<String, String> {
        let (r, p, c, n) = self.best().ok_or("there is no answer to write")?;
        if p.level.is_empty() {
            return Err("the level that was measured is not known".into());
        }
        if p.users > 64 {
            return Err(format!("the chart takes at most 64 users, and the replica measured has {}", p.users));
        }
        let args = p.args.clone()?;
        let l = &self.load;
        // (a replica's share of the requests in flight at the load it is planned for; under one, a single request would ask for a second replica)
        let mut targets = json!({"requestsInFlight": round(c.in_flight * (1.0 - l.headroom)).max(1.0)});
        if let Some(t) = l.ttft {
            targets["ttftP90Seconds"] = json!(t / 1000.0);
        }
        let mut v = json!({
            "model": {"name": format!("{}:{}", levels::split_tag(&self.model).0, p.level), "context": p.context, "users": p.users},
            "replicas": n, "gpu": {"count": p.gpus},
            "autoscaling": {"minReplicas": 1, "maxReplicas": n, "targets": targets},
        });
        if !args.is_empty() {
            v["server"] = json!({"extraArgs": args});
        }
        let source: String = r.of.source.chars().filter(|c| !c.is_control()).collect();
        let head = format!(
            "# glyd fit --fleet: {} on {} for {} requests/s, {} prompt tokens and {} written a request.\n# Its times are {}: {source}.\n# Yours to add: apiKey.secretName, and a nodeSelector that picks this GPU. autoscaling.enabled=true moves the count between the bounds.\n",
            count(n, "replica"), r.of.offer.name.replace(char::is_control, ""), l.rate, l.prompt, l.output, r.basis(p)
        );
        Ok(format!("{head}{}\n", serde_json::to_string_pretty(&v).unwrap_or_default()))
    }
}

// ---- the command

/// `--NAME` as a number for which `ok` holds; `what` it takes.
fn number(a: &Args, name: &str, what: &str, ok: impl Fn(f64) -> bool) -> Done<Option<f64>> {
    let Some(v) = a.flag(name) else { return Ok(None) };
    v.parse::<f64>().ok().filter(|x| x.is_finite() && ok(*x)).map(Some).ok_or_else(|| Refusal::new(format!("--{name} {v}: {what}"), EXAMPLE))
}

fn load_of(a: &Args) -> Done<Load> {
    let needed = |name: &str, x: Option<f64>| x.ok_or_else(|| Refusal::new(format!("--fleet needs --{name}"), EXAMPLE));
    let tokens = |x: f64| x.fract() == 0.0 && x <= 1e8;
    let ms = |name: &str| number(a, name, "milliseconds, more than 0", |x| x > 0.0);
    let l = Load {
        rate: needed("rate", number(a, "rate", "requests a second, more than 0", |x| x > 0.0)?)?,
        prompt: needed("prompt-tokens", number(a, "prompt-tokens", "a request's prompt tokens, 1 or more", |x| x >= 1.0 && tokens(x))?)? as usize,
        output: needed("output-tokens", number(a, "output-tokens", "the tokens a reply has, 2 or more", |x| x >= 2.0 && tokens(x))?)? as usize,
        shared: number(a, "shared-prefix", "the share of a prompt's tokens that requests have in common, 0 to 1", |x| (0.0..=1.0).contains(&x))?.unwrap_or(0.0),
        ttft: ms("ttft-ms")?,
        itl: ms("itl-ms")?,
        headroom: number(a, "headroom", "the share of a replica kept free, 0 to under 1", |x| (0.0..1.0).contains(&x))?.unwrap_or(HEADROOM),
    };
    match (l.ttft, l.itl) {
        (None, None) => Err(Refusal::new("--fleet needs a target: --itl-ms (between tokens), --ttft-ms (the first token) or both", EXAMPLE)),
        _ => Ok(l),
    }
}

/// `--offer NAME[=PRICE],...`.
fn offers_of(list: &str) -> Done<Vec<Offer>> {
    let mut out: Vec<Offer> = Vec::new();
    for word in list.split(',').map(str::trim) {
        let (name, price) = match word.rsplit_once('=') {
            Some((n, p)) => {
                let price = p.parse::<f64>().ok().filter(|x| x.is_finite() && *x >= 0.0);
                (n, Some(price.ok_or_else(|| Refusal::new(format!("--offer {word}: {p} is no price"), "NAME=PRICE, the price of one GPU an hour"))?))
            }
            None => (word, None),
        };
        if name.is_empty() || out.iter().any(|o| o.name == name) {
            return Err(Refusal::new(format!("--offer {list}: each GPU type is named once"), format!("The names: {}", Machine::PRESETS.join(", "))));
        }
        out.push(Offer { name: name.to_string(), price });
    }
    Ok(out)
}

/// `--measured NAME=WHERE,...`: what of `offers` was measured, and where.
fn measured_of<'a>(list: &'a str, offers: &[Offer]) -> Done<Vec<(&'a str, &'a str)>> {
    let mut out: Vec<(&str, &str)> = Vec::new();
    for word in list.split(',').map(str::trim) {
        let fix = "--measured NAME=FILE or NAME=http://HOST:PORT, NAME one of --offer's, each once";
        let (name, at) = word
            .split_once('=')
            .filter(|(n, w)| !n.is_empty() && !w.is_empty())
            .ok_or_else(|| Refusal::new(format!("--measured {word}: not NAME=WHERE"), fix))?;
        if !offers.iter().any(|o| o.name == name) || out.iter().any(|(n, _)| *n == name) {
            return Err(Refusal::new(format!("--measured {name}: not one of --offer's, or named twice"), fix));
        }
        out.push((name, at));
    }
    Ok(out)
}

/// The refusal of a flag that goes with `--fleet` alone, or not with it.
pub(super) fn flags_check(a: &Args) -> Done<()> {
    let given = |l: &[&'static str]| l.iter().copied().find(|f| a.has(f));
    match a.has("fleet") {
        false => given(ITS_FLAGS).map_or(Ok(()), |f| Err(Refusal::new(format!("--{f} is of a fleet's plan"), format!("Add --fleet: {EXAMPLE}")))),
        true => given(NOT_WITH).map_or(Ok(()), |f| {
            Err(Refusal::new(
                format!("--{f} is not for --fleet, which plans one replica on each GPU type of --offer itself"),
                format!("Leave it out: {EXAMPLE}"),
            ))
        }),
    }
}

/// `glyd fit MODEL --fleet`.
pub(super) fn fleet(a: &Args) -> Done<()> {
    let model = a.need(1, "MODEL").map_err(|e| Refusal::new(e.msg, EXAMPLE))?;
    levels::parse(model, false).map_err(|e| Refusal::new(e.what, e.fix))?;
    let load = load_of(a)?;
    let names = || format!("--offer NAME[=PRICE],...: the names are {}", Machine::PRESETS.join(", "));
    let offers = offers_of(a.flag("offer").ok_or_else(|| Refusal::new("--fleet needs --offer, the GPU types there are", names()))?)?;
    let measured = a.flag("measured").map_or(Ok(Vec::new()), |m| measured_of(m, &offers))?;
    let looked = offers.iter().map(|o| match measured.iter().find(|(n, _)| *n == o.name) {
        Some((_, at)) => by_measured(model, o, &load, at),
        None => by_plan(a, o, &load),
    });
    let f = Fleet::new(model, load, looked.collect::<Done<Vec<_>>>()?);
    match a.has("json") {
        true => println!("{}", f.json()),
        false => print!("{}", crate::ui::clean(&f.text())),
    }
    if let Some(r) = f.refusal() {
        return Err(Refusal { what: crate::ui::clean(&r.what), ..r });
    }
    if let Some(file) = a.flag("write-values") {
        let text = f.values().map_err(|e| Refusal::unsupported(format!("--write-values: {e}"), "The answer above is as it is; no file is written"))?;
        std::fs::write(file, text).map_err(|e| Refusal::new(format!("--write-values {file}: {e}"), ""))?;
        eprintln!("The chart's values are in {file}: helm install NAME deploy/helm/glyd -f {file}");
    }
    Ok(())
}

#[cfg(test)]
mod tests;
