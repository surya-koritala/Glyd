//! The live numbers of the chat pages (`GET /v1/glyd/status`, on every server: the built-in page's Stats, Ibis's Monitor): what the engine is doing (loading,
//! writing, idle) with the requests running and waiting, the tokens written a second, and the computer's numbers once a second (the GPU's through
//! nvidia-smi, the CPU's, the RAM's and the disk's through /proc) with the last two minutes of each. The numbers are sampled only while a page reads them: the
//! first read starts the sampling, and it stops a minute after the last, so a server nobody watches runs no nvidia-smi.

use crate::runtime::context::Context;
use crate::server::jstr;
use std::collections::VecDeque;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const KEYS: [&str; 8] = ["gpu_load", "vram_used", "gpu_temp", "power", "cpu", "ram_used", "disk_read", "tok_s"];

/// How long the sampling goes on after the last read, in seconds.
const WATCHED: f64 = 60.0;

#[derive(Default)]
struct Mon {
    mode: String,
    ctx: usize,
    /// The engine's state as the last read found it, since when, and the tokens written when it began writing.
    state: &'static str,
    since: f64,
    made_from: u64,
    live_tok_s: f64,
    /// The GPU's places for experts (a JSON object), where a load made them.
    places: String,
    /// The computer's numbers now, the ones that do not change (JSON fields), and two minutes of each of KEYS.
    now: Vec<Option<f64>>,
    fixed: String,
    hist: Vec<VecDeque<Option<f64>>>,
    /// When a page last read the numbers, and whether the sampling runs.
    read: f64,
    sampling: bool,
}

static MON: Mutex<Option<Mon>> = Mutex::new(None);

pub(crate) fn clock() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

fn with<T>(f: impl FnOnce(&mut Mon) -> T) -> T {
    let mut g = MON.lock().unwrap_or_else(|e| e.into_inner());
    f(g.get_or_insert_with(|| Mon {
        state: "loading",
        since: clock(),
        places: "null".into(),
        now: vec![None; KEYS.len()],
        hist: vec![VecDeque::new(); KEYS.len()],
        ..Mon::default()
    }))
}

/// How many more sequences fit now (#589, `ops::Capacity`), for a planner: the scheduler's most at once, those running and waiting, and for a few lengths
/// (the longest one holds first) the more sequences of that many tokens the KV cache and the free places hold beside the running ones (waiting ones take
/// that room first); the KV cache's and the expert cache's bytes now and as planned (null where there are none). Null before the scheduler's first round.
fn capacity(rt: &Context, running: u64, waiting: u64) -> String {
    let c = &rt.figures.capacity;
    let lengths = c.lengths();
    if lengths.is_empty() {
        return "null".into();
    }
    let pair = |now: u64, planned: u64| if planned > 0 { format!("{{\"bytes\":{now},\"planned_bytes\":{planned}}}") } else { "null".into() };
    let by: Vec<String> = lengths.iter().map(|(t, n)| format!("{{\"tokens\":{t},\"more_sequences\":{n}}}")).collect();
    format!(
        "{{\"sequences_most\":{},\"running\":{running},\"waiting\":{waiting},\"by_length\":[{}],\"kv_cache\":{},\"expert_cache\":{},\"profile\":{}}}",
        c.users.load(Relaxed),
        by.join(","),
        pair(c.kv_bytes.load(Relaxed), c.kv_planned_bytes.load(Relaxed)),
        pair(c.expert_bytes.load(Relaxed), c.expert_planned_bytes.load(Relaxed)),
        profile(rt, c.users.load(Relaxed), &lengths)
    )
}

/// What a step costs on this server and model, fitted from its own steps (#589, `ops::Steps::profile`): the fit's terms, the prompt tokens a second, and
/// a decode step's time and tokens a second for one row and for the most rows at once, at each length `capacity` gives. Null before enough steps.
pub(crate) fn profile(rt: &Context, users: u64, lengths: &[(u64, u64)]) -> String {
    let Some(p) = rt.figures.steps.profile() else { return "null".into() };
    let num = |x: f64| if x.is_finite() { format!("{x:.4}") } else { "null".into() };
    let mut rows = vec![1, users.max(1)];
    rows.dedup();
    let decode: Vec<String> = lengths
        .iter()
        .flat_map(|&(ctx, _)| rows.iter().map(move |&r| (r, ctx)))
        .map(|(r, ctx)| {
            let ms = p.step_ms(r, ctx);
            format!(
                "{{\"rows\":{r},\"context\":{ctx},\"step_ms\":{},\"tokens_per_second\":{}}}",
                num(ms),
                num(if ms > 0.0 { r as f64 * 1000.0 / ms } else { f64::NAN })
            )
        })
        .collect();
    format!(
        "{{\"decode_steps\":{},\"decode_step_ms\":{{\"base\":{},\"per_row\":{},\"per_1k_kv_tokens\":{}}},\"prefill_steps\":{},\"prefill_tokens_per_second\":{},\"decode\":[{}]}}",
        p.decode_steps.round(),
        num(p.base_ms),
        num(p.per_row_ms),
        num(p.per_1k_kv_tokens_ms),
        p.prefill_steps.round(),
        p.prefill_tokens_per_second.map_or("null".into(), num),
        decode.join(",")
    )
}

/// The server's mode (a level, or a mode of Ibis's packs) and its context, as the pages say them.
pub fn start(mode: &str, ctx: usize) {
    with(|m| (m.mode, m.ctx) = (mode.to_string(), ctx));
}

/// The GPU's places for experts as the load made them (GB, a layer).
pub fn places(gb: f64, per_layer: usize) {
    with(|m| m.places = format!("{{\"gb\":{gb:.2},\"per_layer\":{per_layer}}}"));
}

/// Samples the computer and the tokens written once a second, for as long as a page reads them (`WATCHED`).
fn sample(rt: Arc<Context>) {
    let mut machine = Machine::default();
    let mut last = (rt.figures.tokens_out(), clock());
    loop {
        let (now, fixed) = machine.sample();
        let (out, t) = (rt.figures.tokens_out(), clock());
        let rate = (out.saturating_sub(last.0) as f64 / (t - last.1).max(1e-3) * 10.0).round() / 10.0;
        last = (out, t);
        let more = with(|m| {
            m.live_tok_s = rate;
            for (i, k) in KEYS.iter().enumerate() {
                let v = if *k == "tok_s" { Some(rate) } else { now[i] };
                m.now[i] = v;
                m.hist[i].push_back(v);
                if m.hist[i].len() > 120 {
                    m.hist[i].pop_front();
                }
            }
            if !fixed.is_empty() {
                m.fixed = fixed;
            }
            m.sampling = t - m.read < WATCHED;
            m.sampling
        });
        if !more {
            return;
        }
        std::thread::sleep(std::time::Duration::from_secs(1));
    }
}

fn num(x: Option<f64>) -> String {
    x.map_or("null".into(), |v| format!("{v}"))
}

/// The machine's fixed fields where the computer gives none (no nvidia-smi): the keys are there, null, as the page says a number the computer does not give is.
const NO_GPU: &str = "\"gpu\":null,\"vram_total\":null,\"power_limit\":null,\"pcie\":null";
const NO_RAM: &str = "\"ram_total\":null";

fn cores() -> String {
    format!("\"cores\":{}", std::thread::available_parallelism().map_or(0, |n| n.get()))
}

/// The status as the pages read it, for the model `name` served in `rt` with a context of `window` tokens; `loading` while its model loads. A read starts
/// the sampling where it is not running.
pub fn json(name: &str, window: usize, loading: bool, rt: &Arc<Context>) -> String {
    let (running, waiting) = (rt.sched[5].load(Relaxed), rt.sched[6].load(Relaxed));
    let out = rt.figures.tokens_out();
    with(|m| {
        let t = clock();
        m.read = t;
        if !m.sampling {
            m.sampling = true;
            let rt = rt.clone();
            std::thread::spawn(move || sample(rt));
        }
        let state = if loading {
            "loading"
        } else if running > 0 {
            "writing"
        } else {
            "idle"
        };
        if state != m.state {
            (m.state, m.since) = (state, t);
            m.made_from = out;
        }
        let secs = ((t - m.since) * 10.0).round() / 10.0;
        let made = if state == "writing" { out.saturating_sub(m.made_from) } else { 0 };
        let now: Vec<String> = KEYS.iter().zip(&m.now).map(|(k, v)| format!("\"{k}\":{}", num(*v))).collect();
        // (the first read comes before the first sample: the same keys, null until the sample has them)
        let fixed = if m.fixed.is_empty() { format!("{NO_GPU},{NO_RAM},{},", cores()) } else { format!("{},", m.fixed) };
        let hist: Vec<String> =
            KEYS.iter().zip(&m.hist).map(|(k, h)| format!("\"{k}\":[{}]", h.iter().map(|v| num(*v)).collect::<Vec<_>>().join(","))).collect();
        let mode = if m.mode.is_empty() { "null".to_string() } else { jstr(&m.mode) };
        format!(
            "{{\"gpu_pressure\":{},\"model\":{},\"mode\":{mode},\"ctx\":{},\"engine\":{{\"state\":\"{state}\",\"seconds\":{secs},\"progress\":0,\"prompt_tokens\":0,\"made\":{made}}},\"running\":{running},\"waiting\":{waiting},\"capacity\":{},\"stats\":{{}},\"places\":{},\"machine\":{{{fixed}{}}},\"history\":{{{}}},\"requests\":[],\"live_tok_s\":{}}}",
            rt.pressure().json(),
            jstr(name),
            if m.ctx > 0 { m.ctx } else { window },
            capacity(rt, running, waiting),
            m.places,
            now.join(","),
            hist.join(","),
            m.live_tok_s
        )
    })
}

/// The counters a sample's rates come from: the CPU's (idle, total) and the disks' sectors read with the time.
#[derive(Default)]
struct Machine {
    cpu: Option<(u64, u64)>,
    disk: Option<(u64, f64)>,
}

impl Machine {
    /// KEYS' values now (tok_s aside) and the fields that do not change, every one of them: null for what the computer does not give (no nvidia-smi).
    fn sample(&mut self) -> (Vec<Option<f64>>, String) {
        let mut v = vec![None; KEYS.len()];
        let (mut gpu, mut ram) = (NO_GPU.to_string(), NO_RAM.to_string());
        let q = "name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current";
        if let Ok(o) = std::process::Command::new("nvidia-smi").args([&format!("--query-gpu={q}"), "--format=csv,noheader,nounits"]).output() {
            let text = String::from_utf8_lossy(&o.stdout);
            let f: Vec<&str> = text.lines().next().unwrap_or("").split(',').map(str::trim).collect();
            if f.len() == 9 {
                let n = |i: usize| f[i].parse::<f64>().ok();
                (v[0], v[1], v[2], v[3]) = (n(1), n(2), n(4), n(5));
                gpu = format!(
                    "\"gpu\":{},\"vram_total\":{},\"power_limit\":{},\"pcie\":{}",
                    jstr(f[0]),
                    num(n(3)),
                    num(n(6)),
                    jstr(&format!("Gen{} x{}", f[7], f[8]))
                );
            }
        }
        if let Some(line) = std::fs::read_to_string("/proc/stat").ok().and_then(|t| t.lines().next().map(str::to_string)) {
            let x: Vec<u64> = line.split_whitespace().skip(1).filter_map(|s| s.parse().ok()).collect();
            if x.len() > 4 {
                let (idle, total) = (x[3] + x[4], x.iter().sum::<u64>());
                if let Some((i0, t0)) = self.cpu {
                    v[4] = Some((1000.0 * (1.0 - (idle - i0) as f64 / (total - t0).max(1) as f64)).round() / 10.0);
                }
                self.cpu = Some((idle, total));
            }
        }
        if let Some(t) = crate::os::meminfo() {
            let kb = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.trim().trim_end_matches("kB").trim().parse::<f64>().ok());
            if let (Some(total), Some(avail)) = (kb("MemTotal:"), kb("MemAvailable:")) {
                v[5] = Some(((total - avail) / 1048576.0 * 10.0).round() / 10.0);
                ram = format!("\"ram_total\":{:.1}", total / 1048576.0);
            }
        }
        if let Ok(t) = std::fs::read_to_string("/proc/diskstats") {
            // (whole disks: nvme0n1, sda, vda; not their partitions)
            let whole = |d: &str| {
                let nvme = d.strip_prefix("nvme").is_some_and(|r| {
                    r.split_once('n').is_some_and(|(a, b)| !a.is_empty() && !b.is_empty() && a.bytes().chain(b.bytes()).all(|c| c.is_ascii_digit()))
                });
                nvme || (d.len() == 3 && (d.starts_with("sd") || d.starts_with("vd")) && d.as_bytes()[2].is_ascii_lowercase())
            };
            let sectors: u64 = t
                .lines()
                .filter_map(|l| {
                    let f: Vec<&str> = l.split_whitespace().collect();
                    (f.len() > 5 && whole(f[2])).then(|| f[5].parse::<u64>().unwrap_or(0))
                })
                .sum();
            let now = clock();
            if let Some((s0, t0)) = self.disk {
                v[6] = Some((sectors.saturating_sub(s0) as f64 * 512.0 / 1e6 / (now - t0).max(1e-3) * 10.0).round() / 10.0);
            }
            self.disk = Some((sectors, now));
        }
        (v, format!("{gpu},{ram},{}", cores()))
    }
}

#[cfg(test)]
mod tests {
    use crate::runtime::context::Context;
    use std::sync::atomic::Ordering::Relaxed;

    /// Every server's status (not only one given a page): loading while the model loads, then writing while requests run (with those running and
    /// waiting) and idle when none does, the tokens written a second and two minutes of each number.
    #[test]
    fn the_status_says_the_state_and_the_requests_running_and_waiting() {
        let rt = Context::new();
        let read = |loading: bool| glyd_gpu::json::parse(&super::json("m", 1000, loading, &rt)).unwrap();
        let state = |v: &glyd_gpu::json::Value| v.get("engine").and_then(|e| e.get("state")).and_then(|s| s.as_str()).map(str::to_string);
        let first = read(true);
        assert_eq!(state(&first).as_deref(), Some("loading"));
        // (the first read comes before the first sample: the machine has every key all the same, null where it has no number yet or the computer gives none)
        let machine = first.get("machine").expect("the machine");
        for key in ["gpu", "vram_total", "power_limit", "pcie", "ram_total", "cores"] {
            assert!(machine.get(key).is_some(), "{key}: {machine:?}");
        }
        for key in super::KEYS {
            assert!(machine.get(key).is_some(), "{key}: {machine:?}");
        }
        rt.sched[5].store(2, Relaxed);
        rt.sched[6].store(1, Relaxed);
        let v = read(false);
        assert_eq!(state(&v).as_deref(), Some("writing"));
        assert_eq!((v.get("running").and_then(|n| n.as_u64()), v.get("waiting").and_then(|n| n.as_u64())), (Some(2), Some(1)));
        rt.sched[5].store(0, Relaxed);
        rt.sched[6].store(0, Relaxed);
        let v = read(false);
        assert_eq!(state(&v).as_deref(), Some("idle"));
        assert_eq!(v.get("model").and_then(|s| s.as_str()), Some("m"));
        assert!(v.get("history").and_then(|h| h.get("tok_s")).is_some() && v.get("machine").is_some() && v.get("live_tok_s").is_some(), "{v:?}");
    }
}
