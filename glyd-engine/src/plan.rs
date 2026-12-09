//! The planner: what a run of MODEL does on a machine, worked out before anything is downloaded. It chooses the level, where
//! the weights, the experts and the KV cache live, the context, and predicts decode tokens/s, from the model's config.json
//! and the machine. Pure functions of explicit inputs (a probed machine, or a preset or JSON description of one), so every
//! branch is a host test. `glyd-engine fit MODEL[:LEVEL] [--machine NAME|FILE]` prints the plan.
//!
//! The order of preference (docs/architecture.md, "Adaptation"): the release's weights exactly (penguin) when they fit the
//! GPUs, else the highest lossy level that does, else (a mixture of experts) its experts in the computer's memory with the
//! CPU computing the ones the GPU does not hold, else a refusal with the numbers. One GPU is preferred to a split.

use crate::levels;
use crate::runtime::config::{ModelConfig, Width};
use glyd_gpu::json::{self, Value};

const GIB: f64 = (1u64 << 30) as f64;
const GB: f64 = 1e9;

// ---- the machine ------------------------------------------------------------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Vendor {
    Nvidia,
    Amd,
    Apple,
}

#[derive(Clone, Debug)]
pub struct Device {
    pub name: String,
    pub vendor: Vendor,
    pub cc: (i32, i32),
    pub total: u64,
    pub free: u64,
    /// Memory bandwidth, GB/s: the maker's figure (`BANDWIDTH`), or what a machine's JSON says.
    pub bandwidth: f64,
    /// What a kernel streaming the GPU's memory reads, GB/s, as the rate probe measured it on this computer (`rates_in`); None for a preset or a GPU not probed,
    /// whose rate is the maker's figure times `STREAM_OF_SPEC`.
    pub stream: Option<f64>,
    /// The dense bf16 tensor rate (fp32 sums), TFLOPS, from the makers' sheets (`TFLOPS`); 0 where the planner does not know it (no prefill prediction).
    pub tflops: f64,
    /// What decode reached here against the prediction (observed over predicted: p10, p50, p90), from the runs this computer recorded on this GPU (`observed`);
    /// None before any.
    pub observed: Option<[f64; 3]>,
    /// What prompts reached here against the prefill prediction (the median), from the same runs.
    pub observed_prefill: Option<f64>,
    /// The figures its predictions start from: its class's (`prior_for`), and where they come from with the band they are given in.
    pub consts: Consts,
    pub prior: Prior,
    /// The CUDA version the driver supports (13000 for 13.0); 0 where none.
    pub driver: i32,
    /// The GPU shares the computer's memory (Apple Silicon, DGX Spark, Jetson, Strix Halo): its memory is not a tier apart
    /// from RAM, so experts are never "moved to RAM" and the computer's free memory is not counted twice.
    pub unified: bool,
    /// Whether the computer has NVIDIA's cuBLAS for a long prompt's decoded product (`ffi::Blas`, opened at run time, never shipped): a preset's or a
    /// described machine's own word, so that its plan never turns on the computer that plans it; None for a GPU of this computer, whose loader is asked
    /// (`Blas::present`) when a plan needs it.
    pub cublas: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct Machine {
    pub name: String,
    pub devices: Vec<Device>,
    /// The computer's free memory, and its read bandwidth (GB/s).
    pub ram_free: u64,
    /// The computer's memory in all, which the margin kept for the system is a share of (`margin_of`).
    pub ram_total: u64,
    pub ram_bandwidth: f64,
    pub cores: usize,
    /// The CPU architecture (`std::env::consts::ARCH`'s words: x86_64, aarch64).
    pub arch: String,
    /// Whether its GPUs reach each other directly (peer access: each writes the others' memory over NVLink or PCIe). This computer's is the driver's word for
    /// every pair; a preset's or a described machine's its own (`"peer"` in its JSON), else its class's (`peer_by_class`): GeForce cards are taken to have none,
    /// as many of their drivers give none. Without it the planner cuts a model's layers into stages, which hand their rows over through the computer's memory,
    /// and never puts every layer across the GPUs.
    pub peer: bool,
}

/// Whether GPUs of these compute capabilities reach each other directly where nothing says so: the datacenter ones (A100, H100, B200: 8.0, 9.0, 10.0) do over
/// NVLink; the planner takes every other (GeForce, workstation and L-series cards) to have no peer access.
pub fn peer_by_class(devices: &[Device]) -> bool {
    devices.iter().all(|d| d.cc.1 == 0 && (8..=10).contains(&d.cc.0))
}

/// Memory bandwidth (GB/s) of the GPUs the planner knows, by the words their names hold (most specific first).
const BANDWIDTH: &[(&str, f64)] = &[
    ("GH200", 4000.0),
    ("H200", 4800.0),
    ("H100 PCIe", 2000.0),
    ("H100", 3350.0),
    ("B200", 8000.0),
    ("A100-SXM4-80GB", 2039.0),
    ("A100 80GB", 1935.0),
    ("A100", 1555.0),
    ("L40S", 864.0),
    ("L40", 864.0),
    ("L4", 300.0),
    ("A10G", 600.0),
    ("A10", 600.0),
    ("T4", 320.0),
    ("V100", 900.0),
    ("RTX 6000 Ada", 960.0),
    ("RTX PRO 6000", 1792.0),
    ("A6000", 768.0),
    ("5090", 1792.0),
    ("5080", 960.0),
    ("5070 Ti", 896.0),
    ("5070", 672.0),
    ("5060 Ti", 448.0),
    ("4090", 1008.0),
    ("4080 SUPER", 736.0),
    ("4080", 717.0),
    ("4070 Ti SUPER", 672.0),
    ("4070 Ti", 504.0),
    ("4070 SUPER", 504.0),
    ("4070", 504.0),
    ("4060 Ti", 288.0),
    ("4060", 272.0),
    ("3090 Ti", 1008.0),
    ("3090", 936.0),
    ("3080 Ti", 912.0),
    ("3080", 760.0),
    ("3070", 448.0),
    ("3060", 360.0),
    ("MI355X", 8000.0),
    ("MI325X", 6000.0),
    ("MI300X", 5300.0),
    ("7900 XTX", 960.0),
    ("7900 XT", 800.0),
    ("9070 XT", 640.0),
    ("M4 Max", 546.0),
    ("M4 Pro", 273.0),
    ("M3 Ultra", 819.0),
    ("M3 Max", 400.0),
    ("M2 Ultra", 800.0),
    ("M2 Max", 400.0),
    ("M1 Max", 400.0),
    ("GB10", 273.0),
    ("Thor", 273.0),
    ("Orin", 204.8),
    ("8060S", 256.0),
];

/// GPUs that share the computer's memory, by the words their names hold.
const UNIFIED: &[&str] = &["GB10", "Thor", "Orin", "Jetson", "Radeon 8060S", "Radeon 8050S", "Radeon 890M", "Radeon 880M"];

/// Whether a GPU shares the computer's memory: every Apple GPU, and the integrated ones named in UNIFIED.
pub fn is_unified(name: &str, vendor: Vendor) -> bool {
    vendor == Vendor::Apple || UNIFIED.iter().any(|w| name.contains(w))
}

/// A GPU's memory bandwidth from its name, None where the planner does not know it (`glyd-engine rates` measures it).
pub fn bandwidth_of(name: &str) -> Option<f64> {
    BANDWIDTH.iter().find(|(w, _)| name.contains(w)).map(|(_, b)| *b)
}

/// The dense bf16 tensor rate (fp32 sums) of the GPUs the planner knows, TFLOPS, from the makers' sheets, by the words their names hold (most specific first):
/// the prefill prediction's (`prefill_of`); a GPU not here has none.
const TFLOPS: &[(&str, f64)] = &[
    ("GH200", 989.0),
    ("H200", 989.0),
    ("H100 PCIe", 756.0),
    ("H100", 989.0),
    ("B200", 2250.0),
    ("A100", 312.0),
    ("L40S", 362.0),
    ("L40", 181.0),
    ("L4", 121.0),
    ("A10G", 0.0), // (not known: the A10's figure is not the A10G's)
    ("A10", 125.0),
    ("RTX 6000 Ada", 364.0),
    ("A6000", 154.8),
    ("5090", 209.5),
    ("5080", 112.6),
    ("5070 Ti", 87.9),
    ("5070", 61.8),
    ("5060 Ti", 47.4),
    ("4090", 165.2),
    ("4080 SUPER", 104.5),
    ("4080", 97.5),
    ("4070 Ti SUPER", 88.2),
    ("4070 Ti", 80.2),
    ("4070 SUPER", 71.0),
    ("4070", 58.3),
    ("4060 Ti", 44.1),
    ("4060 Laptop", 29.1),
    ("4060", 30.2),
    ("3090 Ti", 80.0),
    ("3090", 71.0),
    ("3080 Ti", 68.2),
    ("3080", 59.5),
    ("3070", 40.6),
    ("3060", 25.6),
    ("MI325X", 1307.0),
    ("MI300X", 1307.0),
    ("7900 XTX", 123.0),
];

/// A GPU's dense bf16 tensor rate from its name (`TFLOPS`), None where the planner does not know it.
pub fn tflops_of(name: &str) -> Option<f64> {
    TFLOPS.iter().find(|(w, _)| name.contains(w)).map(|(_, t)| *t).filter(|&t| t > 0.0)
}

impl Device {
    /// A GPU the driver lists, with the rates its name gives (`BANDWIDTH`, `TFLOPS`); nothing measured or observed yet.
    pub fn listed(name: String, vendor: Vendor, cc: (i32, i32), total: u64, free: u64, driver: i32) -> Device {
        Device {
            bandwidth: bandwidth_of(&name).unwrap_or(300.0),
            stream: None,
            tflops: tflops_of(&name).unwrap_or(0.0),
            observed: None,
            observed_prefill: None,
            consts: prior_for(cc).consts,
            prior: prior_for(cc),
            unified: is_unified(&name, vendor),
            cublas: None,
            name,
            vendor,
            cc,
            total,
            free,
            driver,
        }
    }

    /// Bytes a second decode's reads come at: the rate the probe measured here, else the maker's figure times `STREAM_OF_SPEC`.
    pub fn rate(&self) -> f64 {
        self.stream.unwrap_or(self.bandwidth * STREAM_OF_SPEC) * GB
    }

    /// (The runs observed on it are every model's: a prediction scaled by them is still a prediction, and is said so. "measured" is said of a level's
    /// speeds only where this model has run at this level on this GPU: `planned`, from `observed_for`. It was said here, of a model that had never run.)
    /// What its predictions stand on, in words: the runs observed on it, else its class's records (a fitted point) with the error of each against the figures
    /// fitted without it, else the other classes' with the error a class with no records had (leave-one-class-out), else the defaults.
    pub fn basis(&self) -> String {
        let pct = |b: [f64; 3]| format!("{:+.0}% to {:+.0}%", (1.0 / b[2] - 1.0) * 100.0, (1.0 / b[0] - 1.0) * 100.0);
        let class = class_of(self.cc);
        match (self.observed, self.prior.source) {
            (Some(b), _) => {
                format!(
                    "predicted, and scaled by what the runs kept on this GPU, any model's, reached against their predictions (p10-p90 of their error {})",
                    pct(b)
                )
            }
            (None, Source::Own) => {
                format!("class prior: {class}'s {} records (error of one predicted from the others: {})", self.prior.records, pct(self.prior.band))
            }
            (None, Source::Others) => format!(
                "class prior: no record of {class}, the other classes' {} records (scored leave-one-class-out: {})",
                self.prior.records,
                pct(self.prior.band)
            ),
            (None, Source::Default) => "the default figures (no records)".to_string(),
        }
    }

    /// The decode prediction's factor and band on this GPU: p10, p50 and p90 of what runs here reached against their prediction (`observed`), else `SPREAD`.
    pub fn band(&self) -> [f64; 3] {
        self.observed.unwrap_or(self.prior.band)
    }
}

fn gpu(name: &str, vendor: Vendor, cc: (i32, i32), total_gib: f64, free_gib: f64, driver: i32) -> Device {
    let gib = |g: f64| (g * GIB) as u64;
    Device {
        name: name.into(),
        vendor,
        cc,
        total: gib(total_gib),
        free: gib(free_gib),
        bandwidth: bandwidth_of(name).unwrap_or(300.0),
        stream: None,
        tflops: tflops_of(name).unwrap_or(0.0),
        observed: None,
        observed_prefill: None,
        consts: prior_for(cc).consts,
        prior: prior_for(cc),
        driver,
        unified: is_unified(name, vendor),
        cublas: Some(false),
    }
}

impl Machine {
    /// The machines `--machine NAME` describes, to see a plan for a computer one does not have.
    pub fn preset(name: &str) -> Option<Machine> {
        let nv = Vendor::Nvidia;
        let (devices, ram_gib, ram_bw, cores) = match name {
            "rtx4060-laptop" => (vec![gpu("NVIDIA GeForce RTX 4060 Laptop GPU", nv, (8, 9), 8.0, 7.6, 12070)], 24.0, 60.0, 8),
            "rtx4080s" => (vec![gpu("NVIDIA GeForce RTX 4080 SUPER", nv, (8, 9), 16.0, 15.2, 13000)], 56.0, 70.0, 16),
            "rtx4090" => (vec![gpu("NVIDIA GeForce RTX 4090", nv, (8, 9), 24.0, 23.0, 13000)], 56.0, 70.0, 16),
            "2x3090" => (
                vec![gpu("NVIDIA GeForce RTX 3090", nv, (8, 6), 24.0, 23.2, 13000), gpu("NVIDIA GeForce RTX 3090", nv, (8, 6), 24.0, 23.2, 13000)],
                120.0,
                60.0,
                16,
            ),
            "l4" => (vec![gpu("NVIDIA L4", nv, (8, 9), 24.0, 22.0, 13000)], 14.0, 40.0, 4),
            "a6000" => (vec![gpu("NVIDIA RTX A6000", nv, (8, 6), 48.0, 47.0, 13000)], 120.0, 60.0, 16),
            "a100-80g" => (vec![gpu("NVIDIA A100-SXM4-80GB", nv, (8, 0), 80.0, 79.0, 13000)], 200.0, 100.0, 32),
            "h100" => (vec![gpu("NVIDIA H100 80GB HBM3", nv, (9, 0), 80.0, 79.0, 13000)], 200.0, 150.0, 32),
            "8xh100" => ((0..8).map(|_| gpu("NVIDIA H100 80GB HBM3", nv, (9, 0), 80.0, 79.0, 13000)).collect(), 1800.0, 300.0, 192),
            "rx7900xtx" => (vec![gpu("AMD Radeon RX 7900 XTX", Vendor::Amd, (11, 0), 24.0, 23.0, 0)], 56.0, 70.0, 16),
            "m4max-64g" => (vec![gpu("Apple M4 Max", Vendor::Apple, (0, 0), 48.0, 44.0, 0)], 12.0, 546.0, 16),
            "dgx-spark" => (vec![gpu("NVIDIA GB10", nv, (12, 1), 119.0, 112.0, 13000)], 112.0, 273.0, 20),
            "strix-halo-128g" => (vec![gpu("AMD Radeon 8060S", Vendor::Amd, (11, 5), 96.0, 92.0, 0)], 28.0, 256.0, 16),
            _ => return None,
        };
        let arch = if name == "dgx-spark" { "aarch64" } else { "x86_64" }.into();
        let ram_free = (ram_gib * GIB) as u64;
        let peer = peer_by_class(&devices);
        Some(Machine { name: name.into(), devices, ram_free, ram_total: total_of_free(ram_free), ram_bandwidth: ram_bw, cores, arch, peer })
    }

    pub const PRESETS: [&'static str; 13] = [
        "rtx4060-laptop",
        "rtx4080s",
        "rtx4090",
        "2x3090",
        "l4",
        "a6000",
        "a100-80g",
        "h100",
        "8xh100",
        "rx7900xtx",
        "m4max-64g",
        "dgx-spark",
        "strix-halo-128g",
    ];

    /// A machine described in JSON: {"name", "ram_free_gib", "ram_bandwidth", "cores", "peer", "gpus": [{"name", "vendor", "cc": [8, 9], "total_gib", "free_gib", "bandwidth", "driver",
    /// "unified", "cublas"}]} ("cublas": whether it has NVIDIA's cuBLAS, false where it does not say; "peer": whether its GPUs reach each other directly, its
    /// GPUs' class's word where it does not say, `peer_by_class`).
    pub fn from_json(text: &str) -> Result<Machine, String> {
        let v = json::parse(text)?;
        let gpus = v.get("gpus").and_then(Value::as_array).ok_or("no \"gpus\" array")?;
        let mut devices = Vec::new();
        for g in gpus {
            let name = g.get("name").and_then(Value::as_str).ok_or("a GPU without a name")?;
            let vendor = match g.get("vendor").and_then(Value::as_str).unwrap_or("nvidia") {
                "amd" => Vendor::Amd,
                "apple" => Vendor::Apple,
                _ => Vendor::Nvidia,
            };
            let cc = g.get("cc").and_then(Value::as_u64s).filter(|c| c.len() == 2).map_or((8, 0), |c| (c[0] as i32, c[1] as i32));
            let total = num(g, "total_gib").ok_or("a GPU without total_gib")?;
            let mut d = gpu(name, vendor, cc, total, num(g, "free_gib").unwrap_or(total * 0.95), num(g, "driver").unwrap_or(13000.0) as i32);
            if let Some(b) = num(g, "bandwidth") {
                d.bandwidth = b;
            }
            d.stream = num(g, "stream_gbs");
            if let Some(t) = num(g, "tflops") {
                d.tflops = t;
            }
            if let Some(u) = g.get("unified").and_then(Value::as_bool) {
                d.unified = u;
            }
            if let Some(b) = g.get("cublas").and_then(Value::as_bool) {
                d.cublas = Some(b);
            }
            devices.push(d);
        }
        Ok(Machine {
            name: v.get("name").and_then(Value::as_str).unwrap_or("machine").into(),
            peer: v.get("peer").and_then(Value::as_bool).unwrap_or_else(|| peer_by_class(&devices)),
            devices,
            ram_free: (num(&v, "ram_free_gib").unwrap_or(16.0) * GIB) as u64,
            // ("ram_total_gib": the memory in all; where it is not said, what a described machine's free memory is seven eighths of)
            ram_total: num(&v, "ram_total_gib").map_or_else(|| total_of_free((num(&v, "ram_free_gib").unwrap_or(16.0) * GIB) as u64), |t| (t * GIB) as u64),
            ram_bandwidth: num(&v, "ram_bandwidth").unwrap_or(50.0),
            cores: num(&v, "cores").unwrap_or(8.0) as usize,
            arch: v.get("arch").and_then(Value::as_str).unwrap_or("x86_64").into(),
        })
    }

    /// The machine as `from_json` reads it (`--machine FILE`), which reads it back as it is: a preset written out to be changed and planned for (the guide's
    /// calculator, src/calculator.rs). Its memory in all is said only where it is not what its free memory gives (`total_of_free`).
    pub fn json(&self) -> serde_json::Value {
        let gib = |b: u64| b as f64 / GIB;
        let mut v = serde_json::json!({
            "name": self.name, "ram_free_gib": gib(self.ram_free), "ram_bandwidth": self.ram_bandwidth, "cores": self.cores, "arch": self.arch, "peer": self.peer,
            "gpus": self.devices.iter().map(|d| serde_json::json!({
                "name": d.name,
                "vendor": match d.vendor { Vendor::Nvidia => "nvidia", Vendor::Amd => "amd", Vendor::Apple => "apple" },
                "cc": [d.cc.0, d.cc.1], "total_gib": gib(d.total), "free_gib": gib(d.free), "bandwidth": d.bandwidth, "tflops": d.tflops,
                "driver": d.driver, "unified": d.unified, "cublas": d.cublas.unwrap_or(false),
            })).collect::<Vec<_>>(),
        });
        if self.ram_total != total_of_free(self.ram_free) {
            v["ram_total_gib"] = gib(self.ram_total).into();
        }
        v
    }

    /// This computer: its GPUs as the driver reports them, its free memory, the rates a GPU's first use here measured (`rates_in`, kept in the cache; not where
    /// `GLYD_NO_PROBE` is set), and what the runs here reached against their predictions (`observed_on`). The thread's current context is as it was after
    /// (`dev::keeping_context`): a model loaded on one GPU of several runs on after a look at all of them.
    pub fn probe() -> Machine {
        crate::dev::keeping_context(Machine::probe_now)
    }

    /// This computer as the CPU backend plans for it (`--device cpu`): its memory and cores, and no GPU, none of which is looked at (a look makes a
    /// context on each, which holds some of its memory).
    pub fn cpu_only() -> Machine {
        Machine {
            name: "this computer".into(),
            devices: Vec::new(),
            ram_free: crate::offload::host_memory().unwrap_or(8 << 30),
            ram_total: crate::offload::host_total().unwrap_or(8 << 30),
            ram_bandwidth: 50.0,
            cores: std::thread::available_parallelism().map_or(4, |n| n.get()),
            arch: std::env::consts::ARCH.into(),
            // (no GPUs: none to reach another)
            peer: false,
        }
    }

    fn probe_now() -> Machine {
        let vendor = if cfg!(glyd_hip) { Vendor::Amd } else { Vendor::Nvidia };
        let root = crate::store::cache_root();
        let mut ram_bandwidth = None;
        let devices: Vec<Device> = crate::dev::Dev::probe_asked()
            .map(|gs| {
                gs.into_iter()
                    .map(|g| {
                        let mut d = Device::listed(g.name, vendor, g.cc, g.total, g.free, g.driver);
                        if std::env::var_os("GLYD_NO_PROBE").is_none() {
                            let measure = || {
                                crate::costs::probe_rates(g.ordinal).ok().map(|r| Probed {
                                    stream_gbs: r.vram / GB,
                                    link_gbs: r.link / GB,
                                    ram_gbs: r.ram / GB,
                                })
                            };
                            if let Some(r) = rates_in(&root, &d.name, g.ordinal, &measure) {
                                d.stream = Some(r.stream_gbs);
                                ram_bandwidth.get_or_insert(r.ram_gbs);
                            }
                        }
                        (d.observed, d.observed_prefill) = observed_on(&root, &d.name);
                        d
                    })
                    .collect()
            })
            .unwrap_or_default();
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        // (the driver's word for every pair of its GPUs: one GPU, or none, reaches all the others it has)
        let ordinals: Vec<i32> = (0..devices.len() as i32).collect();
        Machine {
            name: "this computer".into(),
            peer: ordinals.len() < 2 || crate::dynamic::tp::reach(&ordinals),
            devices,
            ram_free: crate::offload::host_memory().unwrap_or(8 << 30),
            ram_total: crate::offload::host_total().unwrap_or(8 << 30),
            ram_bandwidth: ram_bandwidth.unwrap_or(50.0),
            cores,
            arch: std::env::consts::ARCH.into(),
        }
    }
}

fn num(v: &Value, k: &str) -> Option<f64> {
    match v.get(k)? {
        Value::Number(s) => s.parse().ok(),
        _ => None,
    }
}

// ---- the model --------------------------------------------------------------------------------------------------------------------------------------------------------------------------

/// A model's parameters by what a decode step reads of them, its KV cache and state per sequence, from its config.json.
#[derive(Clone, Default)]
pub struct Shape {
    pub arch: String,
    pub layers: usize,
    pub hidden: usize,
    pub max_ctx: usize,
    /// Parameters: the embedding (a step reads one row), the head (read whole; the embedding's where tied), every dense
    /// matrix (attention, dense MLPs, routers, shared experts) and the routed experts.
    pub embed: f64,
    pub head: f64,
    pub dense: f64,
    pub routed: f64,
    pub experts: usize,
    pub topk: usize,
    pub moe_layers: usize,
    /// KV bytes a token adds (bf16) in layers that keep every position, and in sliding-window layers with their window.
    pub kv_full: f64,
    pub kv_sliding: f64,
    /// The same in the executor's 12-bit lossless pages: a ring that takes them (src/dynamic/kv12.rs `shapes`) at the planner's bytes a token there (`sizing::kv12_token_bytes`),
    /// the others as bf16 (`in_twelve`); and the rings that take them, for what their pools spend once at a context (`kv12::once_bytes`).
    pub kv12_full: f64,
    pub kv12_sliding: f64,
    pub kv12_rings: Vec<crate::dynamic::kv12::KvShape>,
    /// Whether the keys and values are in the 12-bit pages (`in_twelve`): `kv_full` and `kv_sliding` are then `kv12_full`'s and `kv12_sliding`'s, and the
    /// plan counts `kv12_rings`' once-only bytes.
    pub twelve: bool,
    pub window: usize,
    /// Recurrent state per sequence (linear attention, Mamba), bytes.
    pub state: f64,
    /// Bits a weight of the release has (16 for bf16; 8 for FP8; about 4.25 for FP4 releases): every part's but the routed experts'.
    pub release_bits: f64,
    /// Bits a routed expert's weight has as released, where it differs from the rest (Kimi-K3's MXFP4, DeepSeek-V4's FP4 experts:
    /// 4.25); 0: the same as `release_bits`.
    pub expert_release_bits: f64,
    /// The width the routed experts read (the hidden size, or the latent of a latent mixture of experts).
    pub expert_width: usize,
    /// A draft head (multi-token prediction) the engine drafts with.
    pub mtp: bool,
    /// The parameters of its tables read by rows besides the embedding (an n-gram block's: Qwen3.8-Flash-Next's n-gram tables, DeepSeek-V4.1's Engram ones,
    /// `tables::ngram_names`), counted in `dense`: a token reads a few rows of each, so they are not among the parameters a token reads (`active`).
    pub tables: f64,
    /// Those tables' bytes as the checkpoint stores them (`with_tables`): a plan's weights hold them as stored at every level, so the bits a weight `fit`
    /// says of a level leave them out (`bits_a_weight`). Not part of the derived form (`Debug`).
    pub tables_bytes: f64,
    /// The layers whose experts are their own where the others of the `moe_layers` read theirs (banks several layers read, `kinds::Moe::experts_from`:
    /// Intern-S2-Mobius's): `routed` is theirs, once, and a token reads `topk` of a bank's in each of the `moe_layers` (`routed_active`). 0: every layer of
    /// experts holds its own.
    pub banks: usize,
    /// Where the layers of experts are not all alike (a puzzle Nemotron-H's `block_configs`): the routed experts' weights a token reads, each layer's own
    /// count a token of its own experts' width, and all of them (`routed_share`), both as the config's shapes count them; a token reads that share of
    /// `routed` (`routed_active`), and `experts` and `topk` are the most a layer has. 0: every layer `topk` of `experts`.
    pub routed_read: f64,
    pub routed_share: f64,
    /// Why the planner has no figure for a decode step of this model (`unmodelled_of`: a kind of layer whose time a step is not its weights' and its
    /// keys' and values' bytes read and a floor a layer, and that no calibration record has), where it has none: `fit` then gives no speed for it until
    /// it has run on the GPU, and its runs do not move the GPU's band for other models. Set by `planned` and by the load that watches its runs
    /// (`cli::loaded_report`), not by `shape_of`; not part of the derived form (`Debug`).
    pub unmodelled: Option<&'static str>,
}

/// The derived form, with `banks` said only where it is set: the other models' shapes read as they did before the field (the digests of
/// tests/fixtures/descriptions.json are of this text).
impl std::fmt::Debug for Shape {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut s = f.debug_struct("Shape");
        s.field("arch", &self.arch).field("layers", &self.layers).field("hidden", &self.hidden).field("max_ctx", &self.max_ctx);
        s.field("embed", &self.embed).field("head", &self.head).field("dense", &self.dense).field("routed", &self.routed);
        s.field("experts", &self.experts).field("topk", &self.topk).field("moe_layers", &self.moe_layers);
        s.field("kv_full", &self.kv_full).field("kv_sliding", &self.kv_sliding).field("kv12_full", &self.kv12_full).field("kv12_sliding", &self.kv12_sliding);
        s.field("kv12_rings", &self.kv12_rings).field("twelve", &self.twelve).field("window", &self.window).field("state", &self.state);
        s.field("release_bits", &self.release_bits).field("expert_release_bits", &self.expert_release_bits).field("expert_width", &self.expert_width);
        s.field("mtp", &self.mtp).field("tables", &self.tables);
        if self.banks != 0 {
            s.field("banks", &self.banks);
        }
        if self.routed_read != 0.0 {
            s.field("routed_read", &self.routed_read).field("routed_share", &self.routed_share);
        }
        s.finish()
    }
}

/// The largest prompt chunk a loader takes (the plain dense kind's with cuBLAS): the general plan's chunk for what the 12-bit pages spend once (`Shape::kv_once`).
const ONCE_CHUNK: usize = 4096;

/// The most layers a config.json may say (the deepest models have a few hundred): every family's parser refuses more, for a layer is an entry of a list it makes.
pub const MAX_LAYERS: usize = 10_000;

/// The widest a config.json may say a model, a head or a head count is (the widest models are some tens of thousands): the sizes below are products of them.
pub const MAX_WIDTH: usize = 1 << 20;

impl Shape {
    pub fn params(&self) -> f64 {
        self.embed + self.head + self.dense + self.routed
    }

    pub fn is_moe(&self) -> bool {
        self.experts > 0
    }

    /// Bits a routed expert's weight has as released.
    pub fn expert_bits_released(&self) -> f64 {
        if self.expert_release_bits > 0.0 {
            self.expert_release_bits
        } else {
            self.release_bits
        }
    }

    /// The release's bytes: the routed experts at their bits, the rest at theirs.
    pub fn release_bytes(&self) -> f64 {
        (self.embed + self.head + self.dense) * self.release_bits / 8.0 + self.routed * self.expert_bits_released() / 8.0
    }

    /// The parameters a token reads: every one but the routed experts a token does not choose and the tables read by rows (the embedding counted whole, as
    /// every model's figure has it).
    pub fn active(&self) -> f64 {
        (self.params() - self.routed + self.routed_active() - self.tables).max(0.0)
    }

    /// The routed experts' parameters a token reads (top-k of them in each MoE layer: of a bank's in each layer that reads one, `banks`).
    pub fn routed_active(&self) -> f64 {
        if self.experts == 0 {
            0.0
        } else if self.banks > 0 {
            self.routed * self.topk as f64 / self.experts as f64 * self.moe_layers as f64 / self.banks as f64
        } else if self.routed_read > 0.0 && self.routed_share > 0.0 {
            // (layers that differ: each layer's own count a token of its own experts, the share the config's shapes give of the routed weights)
            self.routed * self.routed_read / self.routed_share
        } else {
            self.routed * self.topk as f64 / self.experts as f64
        }
    }

    /// From config.json's text (the text model's keys where it has a `text_config`).
    pub fn from_config(text: &str) -> Result<Shape, String> {
        Shape::from_model(&ModelConfig::parse(text).map_err(|e| e.msg)?)
    }

    /// From a config.json parsed once: its shared keys, typed (`runtime::config::Shared`), the families' names for one thing read as one.
    /// The shape with its keys and values in the executor's 12-bit lossless pages (`kv12_full`, `kv12_sliding`), as a run that takes them holds them (`takes_twelve`).
    pub fn in_twelve(mut self) -> Shape {
        (self.kv_full, self.kv_sliding, self.twelve) = (self.kv12_full, self.kv12_sliding, true);
        self
    }

    /// What the keys and values take once whatever the users at `ctx` tokens of context (`kv12::once_bytes` of the 12-bit pages' rings, with the largest
    /// prompt chunk a loader takes): nothing in bf16.
    pub fn kv_once(&self, ctx: usize) -> f64 {
        if self.twelve {
            crate::dynamic::kv12::once_bytes(&self.kv12_rings, ctx, ONCE_CHUNK) as f64
        } else {
            0.0
        }
    }

    pub fn from_model(c: &ModelConfig) -> Result<Shape, String> {
        let s = &c.shared;
        let f = |x: Option<usize>| x.map(|v| v as f64);
        let model_type = s.model_type.clone().unwrap_or_default();
        let (h, layers, heads) = (s.hidden_size.unwrap_or(0), s.num_hidden_layers.unwrap_or(0), s.num_attention_heads.unwrap_or(0));
        if h == 0 || layers == 0 || heads == 0 {
            return Err("config.json has no hidden_size, num_hidden_layers or num_attention_heads".into());
        }
        // (a layer takes a list entry below: a number of them no model has is a file that is not one)
        if layers > MAX_LAYERS {
            return Err(format!("config.json: num_hidden_layers {layers}, where no model has more than {MAX_LAYERS}"));
        }
        // (and a width no model has: the page sizes are products of the heads and their widths)
        for (name, v) in [
            ("hidden_size", h),
            ("num_attention_heads", heads),
            ("num_key_value_heads", s.num_key_value_heads.unwrap_or(0)),
            ("head_dim", s.head_dim.unwrap_or(0)),
        ] {
            if v > MAX_WIDTH {
                return Err(format!("config.json: {name} {v}, where no model has more than {MAX_WIDTH}"));
            }
        }
        let (hf, kv_heads) = (h as f64, f(s.num_key_value_heads).unwrap_or(heads as f64));
        let hd = f(s.head_dim).filter(|&d| d > 0.0).unwrap_or(hf / heads as f64);
        let vocab = f(s.vocab_size).unwrap_or(32000.0);
        let tied = s.tie_word_embeddings.unwrap_or(false);
        // the layers' kinds: layer_types, Nemotron-H's pattern, else every layer full attention
        let pattern = s.hybrid_override_pattern.clone();
        // (a puzzle Nemotron-H's `block_configs`, Nemotron 3.5 Bolt's: a dict a layer with its type and, for a layer of experts, its own count of
        // experts, their width inside and how many a token takes, in the place of the config's keys)
        let dicts: Option<Vec<&serde_json::Map<String, serde_json::Value>>> = c
            .text
            .get("block_configs")
            .filter(|_| c.text.get("model_type").and_then(serde_json::Value::as_str) == Some("nemotron_h_puzzle"))
            .and_then(serde_json::Value::as_array)
            .and_then(|a| a.iter().map(serde_json::Value::as_object).collect())
            .filter(|d: &Vec<_>| d.len() == layers);
        let kinds: Vec<String> = if let Some(p) = &pattern {
            p.chars()
                .map(|c| {
                    match c {
                        'M' => "mamba",
                        'E' => "moe",
                        '*' => "full_attention",
                        _ => "mlp",
                    }
                    .to_string()
                })
                .collect()
        } else if let Some(a) = &s.layer_types {
            a.clone()
        } else if let Some(d) = &dicts {
            // (a puzzle's layers by their dicts' types)
            d.iter()
                .map(|b| match b.get("block_type").and_then(serde_json::Value::as_str) {
                    Some("mamba" | "linear_attention") => "mamba",
                    Some("moe") => "moe",
                    _ => "full_attention",
                })
                .map(str::to_string)
                .collect()
        } else {
            vec!["full_attention".to_string(); layers]
        };
        // (the layers' kinds say which have experts: Nemotron-H's pattern, a puzzle's dicts)
        let by_kind = pattern.is_some() || dicts.is_some();
        let (experts, topk) = (s.experts(), s.top_k());
        let moe_inter = f(s.moe_intermediate_size).unwrap_or(0.0);
        let shared_inter =
            f(s.shared_expert_intermediate_size).or(f(s.moe_shared_expert_intermediate_size)).unwrap_or(moe_inter * f(s.n_shared_experts).unwrap_or(0.0));
        // (an MLP of relu² is two matrices, up and down, as Nemotron-H's: the activation its config names; every other one gated, three)
        let act = ["mlp_hidden_act", "hidden_act"].iter().find_map(|k| c.text.get(*k).and_then(serde_json::Value::as_str));
        let gated = if act == Some("relu2") { 2.0 } else { 3.0 };
        // (a latent mixture of experts: the experts work on a narrower vector, projected down and up around them)
        let latent = f(s.latent()).unwrap_or(0.0);
        let expert_width = if latent > 0.0 { latent } else { hf };
        let first_dense = s.first_k_dense_replace.unwrap_or(0);
        // attention
        let (q_lora, kv_lora) = (f(s.q_lora_rank).unwrap_or(0.0), f(s.kv_lora_rank).unwrap_or(0.0));
        let (nope, rope, v_hd) = (f(s.qk_nope_head_dim).unwrap_or(128.0), f(s.qk_rope_head_dim).unwrap_or(64.0), f(s.v_head_dim).unwrap_or(128.0));
        // (a latent attention's indexer keeps its normed key and its gate score a token beside the latent: src/dynamic/mla.rs)
        let indexer = if kv_lora > 0.0 { f(s.index_head_dim).unwrap_or(0.0) } else { 0.0 };
        let gate = if s.attn_output_gate.unwrap_or(false) { 2.0 } else { 1.0 };
        let hq = heads as f64;
        let (g_kv, g_hd) = (f(s.num_global_key_value_heads).unwrap_or(kv_heads), f(s.global_head_dim).unwrap_or(hd));
        // (the 12-bit pages take a latent's one stream, and keys and values of heads of a multiple of 128 channels with no softcap of the scores; a latent attention's indexer stays bf16)
        let softcap = c.text.get("attn_logit_softcapping").and_then(serde_json::Value::as_f64).is_some_and(|v| v != 0.0);
        // (a layer's ring as the 12-bit pages take it, `window` its sliding window or 0, and its bytes a token there (the indexer's beside a latent, bf16); a ring the
        // pages do not take at its bf16 bytes)
        let twelve = |global: bool, window: usize| -> (f64, Option<crate::dynamic::kv12::KvShape>) {
            let ring = if kv_lora > 0.0 {
                Some(crate::dynamic::kv12::latent_shape((kv_lora + rope) as usize))
            } else {
                let (kv, d) = if global { (g_kv, g_hd) } else { (kv_heads, hd) };
                crate::dynamic::kv12::ring_shape(kv as usize, d as usize, heads, window, softcap)
            };
            let (kv, d) = if global { (g_kv, g_hd) } else { (kv_heads, hd) };
            match ring {
                Some(r) => (sizing::kv12_token_bytes(r.heads, r.channels, r.one) as f64 + indexer * 4.0, Some(r)),
                None => (2.0 * kv * d * 2.0, None),
            }
        };
        let attention = |global: bool| -> (f64, f64) {
            if kv_lora > 0.0 {
                let q = if q_lora > 0.0 { hf * q_lora + q_lora * hq * (nope + rope) } else { hf * hq * (nope + rope) };
                (q + hf * (kv_lora + rope) + kv_lora * hq * (nope + v_hd) + hq * v_hd * hf, (kv_lora + rope + 2.0 * indexer) * 2.0)
            } else {
                let (kv, d) = if global { (g_kv, g_hd) } else { (kv_heads, hd) };
                (hf * hq * d * gate + 2.0 * hf * kv * d + hq * d * hf, 2.0 * kv * d * 2.0)
            }
        };
        // (an indexer over closed regions beside a full layer's keys and values, Step5's `sparse_config`: a token's key in fp32 and its gate in bf16, and a
        // region's summary in fp32 over its positions, as the dense lowering's rings hold them (`dynamic::picked::IdxRegions`); bf16 pages or 12-bit ones)
        let regions = match c.text.get("sparse_config").filter(|v| v.get("enabled").and_then(serde_json::Value::as_bool) == Some(true)) {
            Some(v) => {
                let n = |k: &str, or: u64| v.get(k).and_then(serde_json::Value::as_u64).unwrap_or(or);
                let (dim, block) = (n("proxy_dim", 256), n("region_block_size", 8).max(1));
                (6 * dim + 4 * dim / block) as f64
            }
            None => 0.0,
        };
        let (lk_heads, lk_dim, lv_heads) = (f(s.linear_num_key_heads).unwrap_or(16.0), f(s.linear_key_head_dim), f(s.linear_num_value_heads).unwrap_or(32.0));
        let (lk, lv) = (lk_heads * lk_dim.unwrap_or(128.0), lv_heads * f(s.linear_value_head_dim).or(lk_dim).unwrap_or(128.0));
        let (m_heads, m_hd, m_state, m_groups) =
            (f(s.mamba_num_heads).unwrap_or(0.0), f(s.mamba_head_dim).unwrap_or(64.0), f(s.ssm_state_size).unwrap_or(128.0), f(s.n_groups).unwrap_or(8.0));
        let arch = if c.arch.is_empty() { model_type.clone() } else { c.arch.clone() };
        let mut sh = Shape { arch, layers: kinds.len(), hidden: h, experts, topk, ..Default::default() };
        sh.window = s.sliding_window.unwrap_or(0);
        // (compressed attention, DeepSeek-V4's (src/dynamic/deepseek_v4.rs): a layer keeps a window of keys that are its values, and where its ratio r is not 0 one compressed
        // entry of every r tokens, its indexer's entry of every 4 beside it where r is 4)
        let ratios: Option<Vec<usize>> =
            c.text.get("compress_ratios").and_then(serde_json::Value::as_array).map(|a| a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect());
        let mut own_seen = false;
        for (i, kind) in kinds.iter().enumerate() {
            match kind.as_str() {
                "linear_attention" => {
                    sh.dense += hf * 2.0 * lk + hf * 2.0 * lv + lv * hf;
                    sh.state += lv_heads * lk_dim.unwrap_or(128.0) * f(s.linear_value_head_dim).unwrap_or(128.0) * 4.0;
                }
                "mamba" => {
                    let inner = m_heads * m_hd;
                    sh.dense += hf * (2.0 * inner + 2.0 * m_groups * m_state + m_heads) + inner * hf;
                    sh.state += m_heads * m_hd * m_state * 4.0;
                }
                k if k.contains("attention") => {
                    let sliding = k.contains("sliding") && sh.window > 0;
                    let global = !sliding && !by_kind && s.global_head_dim.is_some();
                    let (p, kv) = attention(global);
                    sh.dense += p;
                    if let Some(r) = &ratios {
                        // (no 12-bit pages for these rings: the same bytes)
                        let (ratio, d, idim) = (r.get(i).copied().unwrap_or(0), hd as usize, s.index_head_dim.unwrap_or(0));
                        let entries = |w: usize, every: usize| (w * 2).div_ceil(every) as f64;
                        let (mut full, slid) = (0.0, (d * 2) as f64);
                        if ratio > 0 {
                            full += entries(d, ratio);
                        }
                        if ratio == 4 {
                            full += entries(idim, 4);
                        }
                        (sh.kv_full, sh.kv_sliding, sh.kv12_full, sh.kv12_sliding) =
                            (sh.kv_full + full, sh.kv_sliding + slid, sh.kv12_full + full, sh.kv12_sliding + slid);
                    } else {
                        let (b, ring) = twelve(global, if sliding { sh.window } else { 0 });
                        sh.kv12_rings.extend(ring);
                        if sliding {
                            (sh.kv_sliding, sh.kv12_sliding) = (sh.kv_sliding + kv, sh.kv12_sliding + b);
                        } else {
                            (sh.kv_full, sh.kv12_full) = (sh.kv_full + kv + regions, sh.kv12_full + b + regions);
                        }
                    }
                }
                _ => {}
            }
            // the MLP of the layer: Nemotron-H's 'E' a mixture of experts and '-' a dense MLP (its 'M' and '*' none);
            // elsewhere a mixture of experts past first_k_dense_replace where the model has experts, else a dense MLP
            let moe = experts > 0 && if by_kind { kind == "moe" } else { i >= first_dense };
            let mlp = if by_kind { kind == "mlp" } else { !moe };
            if let Some(d) = dicts.as_ref().filter(|_| moe) {
                // (a puzzle's layer: its own count of experts, their width and how many a token takes, the config's where its dict has none)
                let own = |key: &str, base: f64| d[i].get(key).and_then(serde_json::Value::as_f64).unwrap_or(base);
                let (n, k, inter) = (own("n_routed_experts", experts as f64), own("num_experts_per_tok", topk as f64), own("moe_intermediate_size", moe_inter));
                sh.moe_layers += 1;
                sh.routed += n * gated * expert_width * inter;
                sh.routed_read += k * gated * expert_width * inter;
                sh.dense += gated * hf * shared_inter + hf * n + if latent > 0.0 { 2.0 * hf * latent } else { 0.0 };
                (sh.experts, sh.topk) =
                    (if own_seen { sh.experts.max(n as usize) } else { n as usize }, if own_seen { sh.topk.max(k as usize) } else { k as usize });
                own_seen = true;
            } else if moe {
                sh.moe_layers += 1;
                sh.routed += experts as f64 * gated * expert_width * moe_inter;
                sh.dense += gated * hf * shared_inter + hf * experts as f64 + if latent > 0.0 { 2.0 * hf * latent } else { 0.0 };
            } else if mlp {
                let inter = match s.intermediate_size {
                    Some(Width::One(w)) => w as f64,
                    _ => 4.0 * hf,
                };
                sh.dense += gated * hf * inter;
            }
        }
        if own_seen {
            sh.routed_share = sh.routed;
        }
        // (banks several layers read, where the config's description has them (`kinds::Moe::experts_from`, Intern-S2-Mobius's; asked of a config with a key
        // that counts blocks): the routed experts and their routers are the banks' holders' alone, once, and every layer of experts reads a token's `topk` of
        // its bank's (`routed_active`))
        if experts > 0 && sh.moe_layers > 0 && c.text.contains_key("num_blocks") {
            let reads = crate::runtime::describe::describe_config(c).map_or(0, |d| d.bank_reads().len());
            if reads > 0 && reads < sh.moe_layers {
                let held = sh.moe_layers - reads;
                sh.routed *= held as f64 / sh.moe_layers as f64;
                sh.dense -= reads as f64 * hf * experts as f64;
                sh.banks = held;
            }
        }
        sh.embed = vocab * hf;
        sh.head = if tied { 0.0 } else { vocab * hf };
        sh.max_ctx = s.max_position_embeddings.unwrap_or(0).max(4096);
        // (the release's quantization: the config's, or its text model's, where Kimi-K3 keeps it)
        let qc = s.quantization_config.as_ref();
        let quant = qc.and_then(|q| q.quant_method.as_deref()).unwrap_or("");
        sh.release_bits = match quant {
            "fp8" => 8.0,
            "mxfp4" | "nvfp4" => 4.25,
            _ => 16.0,
        };
        // (FP4 experts beside the rest: DeepSeek-V4's `expert_dtype` (at the top of the config, or V4.1's in its quantization_config), and compressed-tensors'
        // MXFP4 or NVFP4 groups, which Kimi-K3 puts on its routed experts alone and the rest left bf16)
        let format = qc.and_then(|q| q.format.as_deref()).unwrap_or("");
        let expert_dtype = s.expert_dtype.as_deref().or(qc.and_then(|q| q.expert_dtype.as_deref()));
        if expert_dtype == Some("fp4") || (quant == "compressed-tensors" && format.contains("fp4")) {
            sh.expert_release_bits = 4.25;
        }
        sh.expert_width = expert_width as usize;
        sh.mtp = s.mtp_layers() > 0;
        // (a config that counts its layers by a key of its own (`SHARED_ALSO`: LongCat-Flash's `num_layers`, each layer two latent attentions): its keys and
        // values a token are its description's attention blocks', each its own rings, where it has more of them than the layers counted above)
        let own_count = !c.text.contains_key("num_hidden_layers") && !c.top.contains_key("num_hidden_layers");
        if own_count {
            use crate::runtime::kinds::{Body, Mixer};
            let counted = kinds.iter().filter(|k| k.contains("attention")).count();
            let blocks = crate::runtime::describe::describe_config(c)
                .map(|d| d.desc.blocks.iter().filter(|b| matches!(b.body, Body::Mixer(Mixer::Attention(_) | Mixer::Mla(_)))).count())
                .unwrap_or(0);
            if counted > 0 && blocks > counted {
                let more = blocks as f64 / counted as f64 - 1.0;
                for kv in [&mut sh.kv_full, &mut sh.kv_sliding, &mut sh.kv12_full, &mut sh.kv12_sliding] {
                    *kv *= 1.0 + more;
                }
                let again: Vec<_> = sh.kv12_rings.iter().cycle().take(blocks - sh.kv12_rings.len().min(blocks)).cloned().collect();
                sh.kv12_rings.extend(again);
            }
        }
        // (looped depth, where the config's description has it (`kinds::Looped`; asked of a config with a key that says a loop): the run's layers hold
        // keys and values a pass, so a token's are the layers' once and the run's again for each later pass; the weights are the layers' once. The
        // parameters a step reads are left a model with no loop's: its speed here is the estimate of one pass)
        if c.text.keys().any(|k| k.contains("loop")) {
            let looped = crate::runtime::describe::describe_config(c).ok().and_then(|d| d.looped.map(|l| (l, d.desc.blocks.len())));
            if let Some((l, blocks)) = looped.filter(|(l, blocks)| l.held_by(*blocks).is_ok()) {
                let more = (l.passes - 1) as f64 * (l.blocks.1 - l.blocks.0) as f64 / blocks as f64;
                for kv in [&mut sh.kv_full, &mut sh.kv_sliding, &mut sh.kv12_full, &mut sh.kv12_sliding] {
                    *kv *= 1.0 + more;
                }
                let again: Vec<_> = sh.kv12_rings.iter().cycle().take((sh.kv12_rings.len() as f64 * more).round() as usize).cloned().collect();
                sh.kv12_rings.extend(again);
            }
        }
        Ok(sh)
    }

    /// The same model with its parameters counted from the checkpoint's own tensors (src/sizes.rs: the headers of its files, a directory's or the Hub's by ranges) in
    /// place of an estimate from config.json: each part by its tensors' weights (a packed type's at the bits the release has that part's weights in: the routed
    /// experts' own where they differ), a vision tower left out, and the multi-token-prediction head counted only where the model drafts with it. A table with no
    /// weights of the parts changes nothing.
    pub fn with_table(mut self, t: &crate::sizes::Table) -> Shape {
        use crate::sizes::Part;
        let p = t.params_by_part(self.layers, self.release_bits.max(1.0), self.expert_bits_released().max(1.0));
        let get = |k: Part| p.get(&k).copied().unwrap_or(0.0);
        let dense = get(Part::Attention) + get(Part::Mlp) + get(Part::SharedExperts) + get(Part::Other) + if self.mtp { get(Part::Mtp) } else { 0.0 };
        if get(Part::Embedding) + get(Part::Head) + dense + get(Part::RoutedExperts) <= 0.0 {
            return self;
        }
        (self.embed, self.head, self.dense, self.routed) = (get(Part::Embedding), get(Part::Head), dense, get(Part::RoutedExperts));
        self
    }

    /// The parameters of the tables read by rows among `t`'s tensors (`names`: `tables::ngram_names` of its config; a table at 4 bits stands for its bf16
    /// name), as `with_table` counts them (`tables`).
    pub fn with_tables(mut self, t: &crate::sizes::Table, names: &[String]) -> Shape {
        let names: std::collections::HashSet<&str> = names.iter().map(String::as_str).collect();
        let rows: Vec<crate::sizes::Row> = t.rows.iter().filter(|r| names.contains(crate::formats::stands_for(&r.name).as_ref())).cloned().collect();
        self.tables_bytes = rows.iter().map(|r| r.bytes as f64).sum();
        let p = crate::sizes::Table { rows }.params_by_part(self.layers, self.release_bits.max(1.0), self.expert_bits_released().max(1.0));
        self.tables = p.values().sum();
        self
    }

    /// The same model with a hummingbird directory's routed experts counted (src/hb_pack.rs: in files of their own, which no table of its tensors lists, so
    /// `with_table` counts none): each layer's experts' two matrices from its record, the first `2 inter` rows where gated (gate and up) else `inter`, the
    /// second `inter`, each its record's width.
    pub fn with_hb_experts(mut self, hb: &crate::hb_pack::HbDir) -> Shape {
        self.routed += hb.layers.iter().map(|r| (r.bits.len() * (if r.gated { 3 } else { 2 }) * r.inter * r.width) as f64).sum::<f64>();
        self
    }

    /// The same model with its parameters scaled to the checkpoint's bytes (model.safetensors.index.json's total_size), where known.
    pub fn scaled_to(mut self, total_bytes: f64) -> Shape {
        let ours = self.release_bytes();
        if total_bytes > 0.0 && ours > 0.0 {
            let k = total_bytes / ours;
            for p in [&mut self.embed, &mut self.head, &mut self.dense, &mut self.routed] {
                *p *= k;
            }
        }
        self
    }
}

// ---- the plan ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------

/// What the planner may choose from: a level (None: any), a context (None: the largest that fits, to `TARGET_CTX`), users.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ask {
    pub level: Option<&'static str>,
    pub context: Option<usize>,
    pub users: usize,
    /// The model's family as `run` treats it (src/support.rs): its levels, where its weights may go, its context. None:
    /// any level and placement (the planner's own view, as for a model no path runs yet).
    pub family: Option<&'static crate::support::Support>,
    /// The checkpoint is quantization-aware (`levels::is_qat`): its wren is exact (a pre-packed repo of the release's own four-bit weights).
    pub qat: bool,
    /// The positions a decode step reads in the prediction (0: `POSITIONS`); a development build's `GLYD_FIT_POSITIONS` sets it for `fit`, to predict a longer
    /// conversation (the held-out check of the predictions, scripts/planner_heldout_check.sh).
    pub positions: usize,
}

impl Ask {
    fn positions(&self) -> f64 {
        if self.positions > 0 {
            self.positions as f64
        } else {
            POSITIONS
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Placement {
    /// Every weight on one GPU (its index in the machine's list).
    Gpu(usize),
    /// Layers split over these GPUs, in proportion to their room.
    Split(Vec<usize>),
    /// A mixture of experts' experts in the computer's memory, a cache of them on the GPU; `hit`: the share of expert reads the cache serves.
    /// `disk`: the bytes of experts the computer's memory does not hold, read from the packed directory as the router asks for them (0: none).
    /// `copied`: an expert the GPU does not hold is copied to it as it is read, where the server on this machine will not have the CPU compute it
    /// (`offload::CachePlan::copies`, the decision the server takes at the load: the computer's memory holds the experts and not the CPU's copies
    /// besides).
    ExpertsInRam { gpu: usize, cache: u64, hit: f64, disk: u64, copied: bool },
    /// A dense model larger than its GPU's memory: the last `layers` layers' matrices (`bytes`) in the computer's memory, each copied to the GPU
    /// before it runs, every token (src/dense_ram.rs); the rest of the model on the GPU.
    DenseInRam { gpu: usize, layers: usize, bytes: u64 },
    /// Every weight in the computer's memory, the model run whole by the CPU backend (src/runtime/cpu.rs: no GPU, or `--device cpu`).
    Cpu,
}

impl Placement {
    /// The GPU the model's first layers load on (its index in the machine's list: a probed machine's ordinals), where `run` and `serve` load the plan.
    pub fn first_gpu(&self) -> usize {
        match self {
            Placement::Gpu(g) | Placement::ExpertsInRam { gpu: g, .. } | Placement::DenseInRam { gpu: g, .. } => *g,
            Placement::Split(v) => v.first().copied().unwrap_or(0),
            Placement::Cpu => 0,
        }
    }
}

/// One level and placement considered.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub level: &'static str,
    pub bits: f64,
    pub weights: u64,
    pub placement: Option<Placement>,
    pub context: usize,
    pub kv: u64,
    /// Decode tokens/s predicted (one user, about 1,000 positions): the model's (`prior`) times what runs here reached against it (`Device::band`), and the
    /// band's p10 and p90; prompt tokens/s where every weight is on the GPUs and the GPU's tensor rate is known.
    pub tok_s: f64,
    pub prior: f64,
    pub range: (f64, f64),
    pub prefill: Option<f64>,
    /// What the speeds stand on: this model's runs here, this GPU's, its class's records or the other classes' (`Device::basis`).
    pub basis: String,
    /// Why there is no speed to give (`Shape::unmodelled`), where the model has not run at this level on this GPU: `tok_s`, `range` and `prefill` are
    /// then the figures' own and are not shown (the text says "no estimate", the JSON null).
    pub unmodelled: Option<&'static str>,
    /// Why it does not fit, where it does not.
    pub why: Option<String>,
    /// The plan `run` loads, where this path is sized by the loader's own numbers (`sizing::size`): the figures above are its. None: an
    /// estimate from the model's parameters (a path not yet sized by its loader).
    pub load: Option<LoadPlan>,
}

impl Candidate {
    /// The speeds of an option predicted `prior` tokens/s on `d` (refined by what was observed there), with `prefill`.
    pub fn speeds(prior: f64, d: &Device, prefill: Option<f64>) -> Candidate {
        let b = d.band();
        Candidate {
            level: "",
            bits: 0.0,
            weights: 0,
            placement: None,
            context: 0,
            kv: 0,
            tok_s: prior * b[1],
            prior,
            range: (prior * b[0], prior * b[2]),
            prefill: prefill.map(|p| p * d.observed_prefill.unwrap_or(1.0)),
            basis: d.basis(),
            unmodelled: None,
            why: None,
            load: None,
        }
    }

    /// The speeds of a plan whose experts are all on the GPUs: its range at least `MOE_SPREAD`'s, and its basis says so.
    fn with_experts_on_gpu(mut self) -> Candidate {
        let wide = (self.range.0.min(self.prior * MOE_SPREAD[0]), self.range.1.max(self.prior * MOE_SPREAD[1]));
        if wide != self.range {
            self.range = wide;
            self.basis += &format!(
                "; a mixture of experts: no record is of one, the range at least {:+.0}% to {:+.0}% (two releases' runs on an RTX 4080 SUPER)",
                (MOE_SPREAD[0] - 1.0) * 100.0,
                (MOE_SPREAD[1] - 1.0) * 100.0
            );
        }
        self
    }

    /// The speeds as `fit --json` has them.
    fn speed_json(&self, v: &mut serde_json::Value) {
        let r = |x: f64| (x * 10.0).round() / 10.0;
        // (a model the planner has no figure for, not run here yet: no speed, and why)
        if let Some(why) = self.unmodelled {
            for k in ["tokens_per_second", "tokens_per_second_p10", "tokens_per_second_p90", "prefill_tokens_per_second"] {
                v[k] = serde_json::Value::Null;
            }
            v["prediction_basis"] = serde_json::json!(format!("no estimate: {why}"));
            return;
        }
        v["tokens_per_second"] = serde_json::json!(r(self.tok_s));
        v["tokens_per_second_p10"] = serde_json::json!(r(self.range.0));
        v["tokens_per_second_p90"] = serde_json::json!(r(self.range.1));
        v["prefill_tokens_per_second"] = self.prefill.map_or(serde_json::Value::Null, |p| serde_json::json!(p.round()));
        v["prediction_basis"] = serde_json::json!(self.basis);
    }

    /// The plan as `fit --json` prints it (`glyd-plan/1`): the loader's own numbers where `load` has them (`exact`), else the planner's estimate.
    pub fn json(&self, model: &str, m: &Machine) -> String {
        if let Some(l) = &self.load {
            let mut v: serde_json::Value = serde_json::from_str(&l.json(model)).unwrap_or_default();
            v["exact"] = true.into();
            self.speed_json(&mut v);
            return v.to_string();
        }
        let placement = match &self.placement {
            Some(Placement::Gpu(i)) => serde_json::json!({"kind": "gpu", "gpus": [i]}),
            Some(Placement::Split(g)) => serde_json::json!({"kind": "split", "gpus": g}),
            Some(Placement::ExpertsInRam { gpu, cache, hit, disk, copied }) => {
                serde_json::json!({"kind": "experts_in_ram", "gpus": [gpu], "cache_bytes": cache, "hit_rate": hit, "disk_bytes": disk, "misses": if *copied { "copied" } else { "computed" }})
            }
            Some(Placement::DenseInRam { gpu, layers, bytes }) => {
                serde_json::json!({"kind": "dense_in_ram", "gpus": [gpu], "layers": layers, "ram_bytes": bytes})
            }
            Some(Placement::Cpu) => serde_json::json!({"kind": "cpu", "gpus": [], "ram_bytes": self.weights + self.kv}),
            None => serde_json::Value::Null,
        };
        let gpu = m.devices.iter().map(|d| d.name.as_str()).collect::<Vec<_>>();
        let mut v = serde_json::json!({
            "schema": SCHEMA, "model": model, "exact": false, "level": self.level, "context": self.context,
            "gpus": gpu, "weights_bytes": self.weights, "kv_bytes": self.kv, "placement": placement,
        });
        self.speed_json(&mut v);
        v.to_string()
    }
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub backend: String,
    pub chosen: Option<Candidate>,
    pub options: Vec<Candidate>,
    pub notes: Vec<String>,
}

/// The context a plan aims for when none is asked (the model's own limit where lower), and the least it takes.
pub const TARGET_CTX: usize = 32768;
pub const MIN_CTX: usize = 4096;
/// The context a plan keeps before it takes a lower level (research: a floor of 8-16K tokens avoids runs that cannot hold a conversation).
pub const PREFERRED_CTX: usize = 8192;
const CONTEXTS: [usize; 8] = [4096, 8192, 16384, 32768, 65536, 131072, 262144, 1048576];
/// Positions a decode step reads on average in the predictions (a chat with a short prompt).
pub const POSITIONS: f64 = 1024.0;
/// What a kernel streaming the GPU's memory reads of the maker's figure: 697.35 of 736 GB/s, measured on an RTX 4080 SUPER (`glyd-engine rates`, 512 MiB, 10
/// passes); the rate of a preset or of a GPU the probe has not measured.
pub const STREAM_OF_SPEC: f64 = 0.9475;
/// Of the streamed rate, what decode's reads reach: the lossy levels' packs all of it, the lossless layout (decoded in the product) 0.72; and a decode step's time
/// besides its reads, 35 µs a layer (its kernels' launches and the gaps between them). Measured on an RTX 4080 SUPER at about 1,000 positions: gemma-4-12B at wren
/// 86.2 tokens/s and kestrel 63.3, Qwen3.5-0.8B at kestrel 561.9 and wren 657.9 (a 35 µs layer and the stream's rate predict them within 4%: fitted on them, in-sample); the lossless
/// figure from a dense model of 64 layers of 5,120 on an RTX A6000 (11.8 tokens/s, likewise fitted; not measured on a recent release yet).
const EFF_LOSSY: f64 = 1.0;
const EFF_LOSSLESS: f64 = 0.72;
const LAYER_S: f64 = 35e-6;
/// A layer of experts' time in a decode step besides its reads, every expert on the GPU (`Consts::moe_s`): its router's product, the choice and the
/// chosen experts' products, each its own launch, where a dense layer's MLP is two products. NOT A FIT OF ONE MODEL, AND NOT A LAW: two releases ran
/// on an RTX 4080 SUPER (2026-12-05, plancheck, one user, the median of 3) and their own figures differ. Granite Swash 3B (28 layers of 48 experts of
/// 1,280, 4 a token, beside a shared expert) ran 21 to 27% under the figures without this term at every level (17 to 18 us a layer would close it at
/// its lossy levels, 25 at penguin); Mellum 2.1 12B (28 layers of 64 experts of 2,304, 8 a token) ran 5 to 8% under them (about 7 us a layer).
/// A time a layer, a time a chosen expert and a share of the experts' bytes were each tried and none holds both. 16 us is between them: with it the
/// fourteen runs are predicted 7.1% slow (Mellum at wren) to 11.3% fast (Swash at penguin, 6,798 tokens), the ten at lossy levels within 7.9%, and a
/// plan with experts on the GPU says so in its range (`MOE_SPREAD`). `the_experts_term_and_its_range_hold_the_two_releases_that_ran` has the runs.
const MOE_LAYER_S: f64 = 16e-6;
/// The least band of a prediction with experts on the GPU, made over predicted (p10 and p90's places): what `MOE_LAYER_S`'s fourteen runs came to
/// (0.898 to 1.077), outward. A class's own band is of dense models' runs, none of a mixture of experts; a plan's range is the wider of the two at
/// each end, until this model's own runs here are observed.
pub const MOE_SPREAD: [f64; 2] = [0.89, 1.08];
/// Of the computer's memory bandwidth, what the CPU's expert products reach; the time a mixture-of-experts layer with its experts in RAM adds for the GPU and host
/// to meet besides `LAYER_S` (calibrated on Ibis's Qwen3.8-Flash-Next on an RTX 4080 SUPER, 0.20 ms a layer in all).
const EFF_CPU: f64 = 0.70;
const SYNC_PER_MOE_LAYER: f64 = 0.165e-3;
/// A prompt's tokens a second: 2 x the parameters a token multiplies over the GPU's tensor rate (`Device::tflops`) at `PROMPT_EFF` of it, and 1.11 µs a token a
/// layer besides (attention, norms, the recurrent layers' scans). Both from two prompts of 936 and 1,002 tokens on an RTX 4080 SUPER: gemma-4-12B at wren 3,570
/// tokens/s, Qwen3.5-0.8B at kestrel 27,073 (two constants from two runs: fitted, in-sample).
const PROMPT_EFF: f64 = 0.92;
const PROMPT_LAYER_S: f64 = 1.11e-6;
/// The same products' time said against the GPU's streamed memory rate, as the figures are fitted (`Consts::f`): the RTX 4080 SUPER's 104.5 TFLOPS at
/// `PROMPT_EFF` over its 697.35 GB/s. Across classes the engine's prompt products follow the memory rate more closely than the tensor rate a maker gives:
/// each class's prompt runs predicted from the other classes' records came to a mean 18-25% off said against the stream (RTX 4080 SUPER, A100 SXM4 40GB,
/// A10, with a 36-layer dense model's runs among them), 27-42% against the tensor rate.
const PROMPT_F: f64 = 697.35e9 / (PROMPT_EFF * 104.5e12);
/// The band a prediction is given in where no run on the GPU was observed (p10 and p90 against the prediction): the runs these figures are calibrated on (above, and
/// `predictions_match_what_was_measured`'s) came to 0.91-1.02 of their predictions on the GPUs they were measured on; another GPU's kernels may differ more.
pub const SPREAD: [f64; 3] = [0.90, 1.0, 1.10];

// ---- the calibration records: each GPU class's figures -------------------------------------------------------------------------------------------------------------------

/// The figures a decode step and a prompt token are predicted with, for a GPU class. A decode step of `rows` sequences takes: its weights' bytes, read once for
/// all of them, over the streamed rate times `w` (`wl` for the lossless layout, decoded in the product), every sequence's keys' and values' bytes over that rate
/// times `kv` (attention reads them at its own share of the rate), a floor of `layer_s` + `width_s` x the hidden width a layer (its kernels' launches and their
/// least times), `row_s` a layer for each row past the first (a row's attention and the work of its own the weights do not share), and `moe_s` a layer whose
/// feed-forward is a mixture of experts held on the GPU (its router's product, the choice, and the chosen experts' products each launched apart, where a dense
/// layer's MLP is two products). A prompt token takes: its
/// products over the tensor rate times `f`, `prompt_layer_s` a layer, and its attention's reads (the keys and values of the positions before it) over the
/// streamed rate times `attn`. (`w`, `wl`, `kv`, `f`, `attn`: the inverse of the share of the rate each reaches.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Consts {
    pub w: f64,
    pub wl: f64,
    pub kv: f64,
    pub layer_s: f64,
    pub width_s: f64,
    pub row_s: f64,
    /// A layer of experts' time in a step besides its reads, every expert on the GPU: `MOE_LAYER_S` in every class. No shipped record is of a mixture of
    /// experts, so no class's records move it (a figure with no row is held at the one it starts from). Not in a plan whose experts are in the
    /// computer's memory: that path's time a layer of experts is `SYNC_PER_MOE_LAYER`'s, fitted in all.
    pub moe_s: f64,
    /// the 12-bit lossless layout's weights (a layout and kernels of their own: a 36-layer dense model on the A100 and the A10 read a byte faster than its packs; no shipped
    /// record has it, so it is the packs' share until a recent release's penguin run is recorded)
    pub w12: f64,
    pub f: f64,
    pub prompt_layer_s: f64,
    pub attn: f64,
}

impl Consts {
    fn decode(&self) -> [f64; 8] {
        [self.w, self.wl, self.kv, self.layer_s, self.width_s, self.row_s, self.w12, self.moe_s]
    }
    fn prompt(&self) -> [f64; 3] {
        [self.f, self.prompt_layer_s, self.attn]
    }

    /// A decode step's seconds from its row of features (`rows_of`'s).
    fn decode_s(&self, x: &[f64; 8]) -> f64 {
        self.decode().iter().zip(x).map(|(c, x)| c * x).sum()
    }

    /// The weights' share of the rate a step reads them at: the packs', the tiered lossless layout's or the 12-bit one's.
    fn w_of(&self, read: Read) -> f64 {
        match read {
            Read::Packs => self.w,
            Read::Tiered => self.wl,
            Read::Twelve => self.w12,
        }
    }

    /// A decode step's seconds: `weights` and `kv` bytes read at `rate` (bytes a second), `layers` of `hidden` width, `moe` of them of experts held on the
    /// GPU, `rows` sequences (their keys and values in `kv`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_s(&self, rate: f64, weights: f64, kv: f64, layers: f64, hidden: f64, read: Read, rows: f64, moe: f64) -> f64 {
        (weights * self.w_of(read) + kv * self.kv) / rate + self.floor_s(layers, hidden, rows, moe)
    }

    /// A decode step's time besides its reads: `layers` of `hidden` width, `rows` sequences, `moe` layers of experts held on the GPU.
    fn floor_s(&self, layers: f64, hidden: f64, rows: f64, moe: f64) -> f64 {
        layers * (self.layer_s + self.width_s * hidden + self.row_s * (rows - 1.0).max(0.0)) + moe * self.moe_s
    }

    /// A prompt token's seconds: `flops` of products and `attn` bytes of attention's reads, each at its share of the streamed `rate`, and `layers`.
    pub fn token_s(&self, flops: f64, layers: f64, attn: f64, rate: f64) -> f64 {
        (flops * self.f + attn * self.attn) / rate + layers * self.prompt_layer_s
    }
}

/// The figures where no record says otherwise: the RTX 4080 SUPER's (sm89), fitted on its runs (above).
/// (No run of several rows on it: no time a row besides its reads.)
pub const DEFAULT_CONSTS: Consts = Consts {
    w: 1.0 / EFF_LOSSY,
    wl: 1.0 / EFF_LOSSLESS,
    kv: 1.0 / EFF_LOSSY,
    layer_s: LAYER_S,
    width_s: 0.0,
    row_s: 0.0,
    w12: 1.0 / EFF_LOSSY,
    moe_s: MOE_LAYER_S,
    f: PROMPT_F,
    prompt_layer_s: PROMPT_LAYER_S,
    attn: 0.0,
};
/// How far a figure may move from the one it starts from for each unit of evidence against it: the ridge of the fit (`fit_rows`), in the figure's own scale.
const RIDGE: f64 = 0.001;
/// The scale of each decode and prompt figure, for the ridge (a figure that starts at 0 is held near 0 on this scale).
const DECODE_SCALE: [f64; 8] = [1.0, 1.0, 4.0, 35e-6, 1e-8, 35e-6, 1.0, 35e-6];
const PROMPT_SCALE: [f64; 3] = [0.01, 1.0e-6, 10.0];

/// `glyd-engine plancheck`'s records (`glyd-calib/1`, a JSON object a line), the ones shipped: the runs measured on each GPU class so far. More are collected
/// from other machines' `plancheck` files and added here.
pub const CALIBRATION: &str = include_str!("../calibration/records.jsonl");

pub const CALIB_SCHEMA: &str = "glyd-calib/1";

/// A GPU's class: its compute capability (`sm89`: Ada; `sm80`: A100; `sm86`: Ampere's others; `sm90`: Hopper ...).
pub fn class_of(cc: (i32, i32)) -> String {
    format!("sm{}{}", cc.0, cc.1)
}

/// Whether a class's GPUs have HBM (the datacenter parts, compute capability 8.0, 9.0 and 10.0: A100, H100/H200, B200) or GDDR (the rest): a class with no
/// records of its own takes the classes of its kind first, whose memory and kernels behave alike.
fn hbm_class(class: &str) -> bool {
    let d = class.trim_start_matches("sm");
    let (major, minor) = d.split_at(d.len().saturating_sub(1));
    minor == "0" && major.parse::<u32>().is_ok_and(|m| (8..=10).contains(&m))
}

/// The records of a file's text (`CALIBRATION`'s form), the lines that parse and say their schema.
pub fn records_of(text: &str) -> Vec<serde_json::Value> {
    text.lines().filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok()).filter(|v| v["schema"] == CALIB_SCHEMA).collect()
}

/// The least squares of the rows' relative errors (each row's features against its seconds), held toward `prior` by `RIDGE` in `scale`, with no figure below 0
/// (a figure the fit would make negative is held at 0 and the rest fitted again).
fn fit_rows<const N: usize>(rows: &[([f64; N], f64)], prior: [f64; N], scale: [f64; N]) -> [f64; N] {
    let mut free = [true; N];
    loop {
        // (the normal equations of sum ((x.t - y) / y)^2 + RIDGE * rows * sum ((t - prior) / scale)^2, over the free figures)
        let n_rows = rows.len().max(1) as f64;
        let mut a = [[0.0f64; N]; N];
        let mut b = [0.0f64; N];
        for (x, y) in rows {
            let wy = 1.0 / (y * y);
            for i in 0..N {
                b[i] += x[i] * y * wy;
                for j in 0..N {
                    a[i][j] += x[i] * x[j] * wy;
                }
            }
        }
        for i in 0..N {
            let r = RIDGE * n_rows / (scale[i] * scale[i]);
            a[i][i] += r;
            b[i] += r * prior[i];
        }
        for i in 0..N {
            if !free[i] {
                a[i] = [0.0; N];
                for row in a.iter_mut() {
                    row[i] = 0.0;
                }
                a[i][i] = 1.0;
                b[i] = 0.0;
            }
        }
        // (Gaussian elimination with the largest pivot)
        let mut t = [0.0f64; N];
        let (mut m, mut v) = (a, b);
        for c in 0..N {
            let p = (c..N).max_by(|&i, &j| m[i][c].abs().total_cmp(&m[j][c].abs())).unwrap_or(c);
            m.swap(c, p);
            v.swap(c, p);
            if m[c][c].abs() < 1e-300 {
                return prior;
            }
            for r in c + 1..N {
                let k = m[r][c] / m[c][c];
                for j in c..N {
                    m[r][j] -= k * m[c][j];
                }
                v[r] -= k * v[c];
            }
        }
        for c in (0..N).rev() {
            t[c] = (v[c] - (c + 1..N).map(|j| m[c][j] * t[j]).sum::<f64>()) / m[c][c];
        }
        match (0..N).find(|&i| free[i] && t[i] < 0.0) {
            Some(i) => free[i] = false,
            None => return t,
        }
    }
}

/// The seconds of other users' prompts in the median user's decode, where `n` users send a prompt of `prompt` tokens at once (bench's loads): the scheduler reads
/// the prompts in turn, and each user's reply runs beside the prompts read after its own, (n - 1) / 2 of them for the median one. Measured on an A100:
/// Qwen3.5-0.8B's 8 users took 154.5 tokens/s each on short prompts and 127.3 on 1k ones, where 127 steps of the first and 3.5 prompts of 994 tokens at
/// 20,206 tokens/s come to 127.8.
pub fn prompt_wait(n: usize, prompt: f64, prefill: f64) -> f64 {
    if n <= 1 || prefill <= 0.0 {
        return 0.0;
    }
    (n - 1) as f64 / 2.0 * prompt / prefill
}

/// The decode and prompt rows of records (features against seconds): a decode step for the runs whose weights were all on the GPU (a drafting run's tokens a step
/// divided out; the weights' bytes the lossless layout's or the packs', and the rows past the first a layer), a prompt token for the runs of one user.
#[allow(clippy::type_complexity)]
fn rows_of(records: &[&serde_json::Value]) -> (Vec<([f64; 8], f64)>, Vec<([f64; 3], f64)>) {
    let (mut dec, mut pre) = (Vec::new(), Vec::new());
    for r in records {
        let f = |k: &str| r["features"][k].as_f64();
        let (Some(rate), Some(layers)) = (r["stream_gbs"].as_f64().map(|g| g * GB), f("layers")) else { continue };
        if r["features"]["in_vram"] != true {
            continue;
        }
        let hidden = f("hidden").unwrap_or(0.0);
        if let (Some(w), Some(kv), Some(tok_s)) = (f("weight_bytes"), f("kv_bytes"), r["measured"]["decode"].as_f64()) {
            let (w, wl, w12) = match (r["features"]["lossless"] == true, r["features"]["twelve"] == true) {
                (true, true) => (0.0, 0.0, w),
                (true, false) => (0.0, w, 0.0),
                _ => (w, 0.0, 0.0),
            };
            let users = r["users"].as_u64().unwrap_or(1) as usize;
            // (a step's time: where the users sent their prompts at once, a reply's seconds less the other users' prompts it waited for, over its steps)
            let made = r["made"].as_f64().map(|m| m - 1.0).filter(|m| *m > 0.0);
            let wait = match (made, r["measured"]["prompt_tokens"].as_f64(), r["measured"]["prefill"].as_f64()) {
                (Some(m), Some(p), Some(pf)) => prompt_wait(users, p, pf) / m,
                _ => 0.0,
            };
            let step = 1.0 / tok_s - wait;
            if tok_s > 0.0 && step > 0.0 {
                let more = (users.max(1) - 1) as f64 * layers;
                // (the layers of experts, every one on the GPU as the record's weights are: a record made before the figure has none)
                let moe = f("moe_layers").unwrap_or(0.0);
                dec.push(([w / rate, wl / rate, kv / rate, layers, layers * hidden, more, w12 / rate, moe], f("gain").unwrap_or(1.0) * step));
            }
        }
        if let (Some(flops), Some(tok_s)) = (f("prompt_flops"), r["measured"]["prefill"].as_f64()) {
            if tok_s > 0.0 && r["users"].as_u64() == Some(1) {
                pre.push(([flops / rate, layers, f("attn_bytes").unwrap_or(0.0) / rate], 1.0 / tok_s));
            }
        }
    }
    (dec, pre)
}

/// The figures `records` fit, starting from `prior`. Records with no run of a lossless layout keep its share in the prior's ratio to the packs': the layout
/// moves with the class's reads, not apart from them.
pub fn fit_consts(records: &[&serde_json::Value], prior: Consts) -> Consts {
    let (dec, pre) = rows_of(records);
    let mut d = if dec.is_empty() { prior.decode() } else { fit_rows(&dec, prior.decode(), DECODE_SCALE) };
    let p0 = prior.decode();
    for i in [1, 6] {
        if !dec.iter().any(|(x, _)| x[i] > 0.0) {
            d[i] = d[0] * p0[i] / p0[0];
        }
    }
    let p = if pre.is_empty() { prior.prompt() } else { fit_rows(&pre, prior.prompt(), PROMPT_SCALE) };
    Consts { w: d[0], wl: d[1], kv: d[2], layer_s: d[3], width_s: d[4], row_s: d[5], w12: d[6], moe_s: d[7], f: p[0], prompt_layer_s: p[1], attn: p[2] }
}

/// Where a class's figures come from: its own records (a fitted point), the other classes' (an extrapolation), or none (the defaults).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source {
    Own,
    Others,
    Default,
}

/// A class's figures, where they come from and on how many records, and the band their predictions are given in: what records the figures were not fitted on
/// came to against them (measured over predicted: p10, p50, p90).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    pub consts: Consts,
    pub source: Source,
    pub records: usize,
    pub band: [f64; 3],
}

/// Measured over predicted, decode, for records predicted from `c`.
fn ratios(records: &[&serde_json::Value], c: Consts) -> Vec<f64> {
    let (dec, _) = rows_of(records);
    dec.iter().map(|(x, y)| c.decode_s(x) / y).collect()
}

/// p10, p50 and p90 of ratios (`SPREAD` where there are fewer than three).
fn quantiles(mut x: Vec<f64>) -> [f64; 3] {
    x.retain(|v| v.is_finite() && *v > 0.0);
    if x.len() < 3 {
        return SPREAD;
    }
    // (fewer than eight: at least `SPREAD`'s width around their middle)
    if x.len() < 8 {
        let q = quantiles([x.clone(), x.clone(), x.clone()].concat());
        return [q[0].min(q[1] * SPREAD[0]), q[1], q[2].max(q[1] * SPREAD[2])];
    }
    x.sort_by(f64::total_cmp);
    let q = |f: f64| {
        let at = f * (x.len() - 1) as f64;
        let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
        x[lo] + (x[hi] - x[lo]) * (at - lo as f64)
    };
    [q(0.1), q(0.5), q(0.9)]
}

/// The figures of class `class` from `records`. With records of its own, they are fitted on them, starting from the other classes' fit (a fitted point), and
/// their band is what each of its records came to against the figures fitted without it. Without, they are the other classes' fit (from the defaults), and their
/// band is how every class with records fared predicted from the classes other than it (leave-one-class-out): the error an unseen class may expect.
pub fn prior_from(records: &[serde_json::Value], class: &str) -> Prior {
    let of = |k: &str| records.iter().filter(|r| r["class"].as_str() == Some(k)).collect::<Vec<_>>();
    let others = others_of(records, class);
    let base = base_of(records, class);
    let own = of(class);
    if own.is_empty() {
        // (leave-one-class-out over the classes that have records)
        let mut classes: Vec<&str> = records.iter().filter_map(|r| r["class"].as_str()).collect();
        classes.sort();
        classes.dedup();
        let mut x = Vec::new();
        for k in classes {
            if records.iter().any(|r| r["class"].as_str() != Some(k)) {
                x.extend(ratios(&of(k), base_of(records, k)));
            }
        }
        let source = if others.is_empty() { Source::Default } else { Source::Others };
        // (their spread, not their middle: the classes err in both directions, and which an unseen class takes is not known)
        let q = quantiles(x);
        return Prior { consts: base, source, records: others.len(), band: [q[0].min(1.0), 1.0, q[2].max(1.0)] };
    }
    let mut x = Vec::new();
    for i in 0..own.len() {
        let rest: Vec<&serde_json::Value> = own.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, r)| *r).collect();
        x.extend(ratios(&own[i..=i], fit_consts(&rest, base)));
    }
    Prior { consts: fit_consts(&own, base), source: Source::Own, records: own.len(), band: quantiles(x) }
}

/// The figures a class starts from before its own records: the decode figures the classes `others_of` gives it fit (from the defaults), and the prompt figures
/// every other class's records fit (a kin's few prompts leave its three figures loose: the A10's prompts from the RTX 4080 SUPER's four came out 120% off on
/// the mean, from every other class's 19%; its decode from the kin 17.6%, from every other class 10.8%, but the 4080 SUPER's from every other 23.9% against
/// 14.5% from its kin: decode keeps the kin. Those with a 36-layer dense model's runs among the records; without them, prompts 17.7%). Where none of the kin ran a step of several rows, a row's time is the one every other class's records fit.
fn base_of(records: &[serde_json::Value], class: &str) -> Consts {
    let kin = others_of(records, class);
    if kin.is_empty() {
        return DEFAULT_CONSTS;
    }
    let rest: Vec<&serde_json::Value> = records.iter().filter(|r| r["class"].as_str() != Some(class)).collect();
    let all = fit_consts(&rest, DEFAULT_CONSTS);
    let mut base = fit_consts(&kin, DEFAULT_CONSTS);
    (base.f, base.prompt_layer_s, base.attn) = (all.f, all.prompt_layer_s, all.attn);
    if !kin.iter().any(|r| r["users"].as_u64().is_some_and(|u| u > 1)) {
        base.row_s = all.row_s;
    }
    base
}

/// The records a class with none of its own is fitted on: the other classes of its kind of memory (`hbm_class`) where there are any, else every other class.
fn others_of<'a>(records: &'a [serde_json::Value], class: &str) -> Vec<&'a serde_json::Value> {
    let rest: Vec<&serde_json::Value> = records.iter().filter(|r| r["class"].as_str() != Some(class)).collect();
    let kin: Vec<&serde_json::Value> = rest.iter().copied().filter(|r| r["class"].as_str().is_some_and(|k| hbm_class(k) == hbm_class(class))).collect();
    if kin.is_empty() {
        rest
    } else {
        kin
    }
}

/// The figures a GPU of capability `cc` starts from (`prior_from` the shipped records), made once a class.
pub fn prior_for(cc: (i32, i32)) -> Prior {
    static PRIORS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, Prior>>> = std::sync::OnceLock::new();
    static RECORDS: std::sync::OnceLock<Vec<serde_json::Value>> = std::sync::OnceLock::new();
    let class = class_of(cc);
    let records = RECORDS.get_or_init(|| records_of(CALIBRATION));
    let mut g = PRIORS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    *g.entry(class.clone()).or_insert_with(|| prior_from(records, &class))
}

/// What the records say of the predictions, class by class: each class's decode and prompt errors (predicted over measured, less one) from the figures the other
/// classes' records fit (leave-one-class-out: the error of a class with no record of its own), and from the figures fitted on its own records less the one
/// predicted (the error of a class that has records).
#[allow(clippy::type_complexity)]
pub fn score_classes(records: &[serde_json::Value]) -> Vec<(String, Vec<f64>, Vec<f64>, Vec<f64>)> {
    let mut classes: Vec<String> = records.iter().filter_map(|r| r["class"].as_str().map(str::to_string)).collect();
    classes.sort();
    classes.dedup();
    let err = |rs: &[&serde_json::Value], c: Consts| -> (Vec<f64>, Vec<f64>) {
        let (dec, pre) = rows_of(rs);
        let d = dec.iter().map(|(x, y)| y / c.decode_s(x) - 1.0).collect();
        let p = pre.iter().map(|(x, y)| y / (c.f * x[0] + c.prompt_layer_s * x[1] + c.attn * x[2]) - 1.0).collect();
        (d, p)
    };
    classes
        .into_iter()
        .map(|k| {
            let own: Vec<&serde_json::Value> = records.iter().filter(|r| r["class"].as_str() == Some(k.as_str())).collect();
            let base = base_of(records, &k);
            let (dec, pre) = err(&own, base);
            let mut loo = Vec::new();
            for i in 0..own.len() {
                let others: Vec<&serde_json::Value> = own.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, r)| *r).collect();
                loo.extend(err(&own[i..=i], fit_consts(&others, base)).0);
            }
            (k, dec, pre, loo)
        })
        .collect()
}

/// The share of expert reads a cache holding a share `f` of the experts serves at one row, f^HIT_EXPONENT: experts are used unevenly and a sequence uses its own again (Ibis: 70-76% at about a quarter;
/// the routing record benchmarks/moe-skew-2026-10-09's decode traces' least-recently-used places: 61, 73 and 80% at 17, 32 and 46%, where this says 67, 77 and 84: offload.rs's test). A router that chooses uniformly (a random model's) is 1.
pub const HIT_EXPONENT: f64 = 0.23;
/// The exponents the records of a release's own reads measured, a little past the least share and the most: 0.276 to 0.287 in
/// benchmarks/moe-skew-2026-10-09's decode traces (61, 73 and 80% at 17, 32 and 46% of the experts), and 0.257 to 0.262 for Nemotron 3.5 Bolt served
/// on an RTX 4080 SUPER on 2026-12-04 (56.1% of 1,026,656 reads at 54 places of 496 a layer and 56.5% of 999,527 at 56; later that day 57.9% of
/// 1,026,656 at 59 and 56.5% of 978,348 at 56). `HIT_EXPONENT` says more than all of them; `fit` gives this range where the misses are copied in,
/// whose count is the speed.
pub const HIT_MEASURED: (f64, f64) = (0.29, 0.25);
/// Why `fit` gives no speed for a level whose experts the GPU does not hold are copied to it as they are read (`Placement::ExpertsInRam::copied`):
/// the planner's figures are the computing host's. Nemotron 3.5 Bolt on an RTX 4080 SUPER (2026-12-04) made 21 to 40 tokens a second at wren and
/// linnet, 1.08 and 1.31 MiB copied an expert read, where those figures said 60 and 55.
pub const COPIED_UNMODELLED: &str = "the experts the GPU does not hold are copied to it from the computer's memory as they are read, a cost the planner's figures do not hold (they are a CPU's that computes them)";
/// How fast the reuse of the places between steps goes as a step's rows' distinct experts fill them (`step_hit`), fitted to the same record's decode traces at 4 to 20 rows (offload.rs's test).
const ROWS_DECAY: f64 = 0.55;

/// The distinct experts `users` rows choose a step in a layer of `experts` choosing `topk` each, in one row's experts (k): E (1 - (1 - k/E)^U) / k, as a router choosing uniformly makes them, and at least one row's.
pub fn step_distinct(experts: usize, topk: usize, users: usize) -> f64 {
    if experts == 0 || topk == 0 || users <= 1 {
        return 1.0;
    }
    let (e, k) = (experts as f64, topk as f64);
    (e * (1.0 - (1.0 - k / e).powf(users.max(1) as f64)) / k).max(1.0)
}

/// The share of a step's distinct experts a layer's cache of `places` of its `experts` finds there, for `users` rows (`topk` each): f^s at one row (f the places' share, s `skew`: `HIT_EXPONENT` for a release's
/// router, 1 for a uniform one), the exponent going to 1 as the step's distinct experts D fill the places, s + (1 - s)(1 - exp(-ROWS_DECAY (D - k) / places)): what the places keep between steps is what the step's
/// other rows have not taken. A uniform router's share is f at any rows.
pub fn step_hit(experts: usize, topk: usize, places: usize, users: usize, skew: f64) -> f64 {
    let f = (places as f64 / experts.max(1) as f64).min(1.0);
    let fill = (step_distinct(experts, topk, users) - 1.0) * topk as f64 / places.max(1) as f64;
    f.powf(skew + (1.0 - skew) * (1.0 - (-ROWS_DECAY * fill).exp()))
}

/// A step's distinct missed experts of a layer in one row's experts (k), each read once for all its rows: `step_distinct` (1 - `step_hit`); 1 - f^s at one row.
pub fn step_misses(experts: usize, topk: usize, places: usize, users: usize, skew: f64) -> f64 {
    step_distinct(experts, topk, users) * (1.0 - step_hit(experts, topk, places, users, skew))
}
/// The rate an expert's bytes come from an NVMe disk in direct reads of whole experts, 16 in flight (src/disk.rs), GB/s: a planning figure.
pub const DISK_GBS: f64 = 3.0;

/// The rate a GPU reads pinned host memory over its link (PCIe 4.0 x16, pinned copies), GB/s: a planning figure for the dense layers in the computer's memory, which every step reads whole.
pub const LINK_GBS: f64 = 25.0;
/// Tokens a step makes with a draft head that proposes one and is accepted 80-90% of the time, after its cost.
const MTP_GAIN: f64 = 1.7;

// ---- the reserve: one model for every path --------------------------------------------------------------------------------------------------------------------------------------------------

/// What a GPU keeps free for itself: the driver's buffers and a margin for the memory other programs take between the plan and
/// the load (768 MiB). Every path sizes with `reserve_of` (`run`, `serve`, `preflight`, `fit`); what an engine takes besides, its
/// activations, workspaces and graphs, is its `work` (below, one constant a path, each measured). A path's reserve and work
/// together are what its loader needed before the planner drove it: nothing that ran then is refused now.
pub const CONTEXT_FLOOR: u64 = 768 << 20;

/// What a GPU under Windows' WDDM keeps free beyond `CONTEXT_FLOOR`: the display and the programs open on it take memory the driver gives them first, and an allocation of ours that no longer fits is
/// not refused but paged into system memory, which makes the run many times slower. A first figure, to be set from a measurement on a Windows GPU (the testing phase), not from one.
pub const WDDM_EXTRA: u64 = 1 << 30;

static WDDM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Says that a GPU of this computer runs under WDDM (dev.rs `Dev::probe_all` sets it): every plan then keeps `WDDM_EXTRA` more free.
pub fn set_wddm(on: bool) {
    WDDM.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// `reserve_of` for a GPU that is, or is not, under WDDM.
pub fn reserve_with(_free: u64, wddm: bool) -> u64 {
    CONTEXT_FLOOR + if wddm { WDDM_EXTRA } else { 0 }
}

/// The reserve of a GPU with `free` bytes free (the same on every GPU: other programs do not take more of a larger one; a WDDM GPU keeps `WDDM_EXTRA` more).
pub fn reserve_of(free: u64) -> u64 {
    reserve_with(free, WDDM.load(std::sync::atomic::Ordering::Relaxed))
}

/// What a GPU has for the model's weights, its cache and the engine's `work`.
pub fn room_of(free: u64) -> u64 {
    free.saturating_sub(reserve_of(free))
}

/// The activations and workspaces of the lossy paths' engines (Qwen3.5, Qwen3.6, Qwen3.8, Nemotron-H, Gemma 4): 1.26 GiB measured for
/// Qwen3.8-27B with prompts in chunks of 2,048, about 1 GiB for Nemotron 3 Super by the sizes of its buffers (not yet measured).
pub const LOSSY_WORK: u64 = 1280 << 20;
/// The prompt chunk the lossy path of the Qwen3.5 and Nemotron-H layouts takes (`LoadPlan::chunk`).
pub const LOSSY_CHUNK: usize = 2048;
/// The Qwen3 path's fixed workspaces: the CUDA context and the library's own buffers, cuBLAS's and the pool's, 1,400 MiB (600 + 400 + 400) measured
/// as the path's total before the reserve was one model, less that reserve; a prompt chunk's activations are on top (`sizing::work`).
pub const QWEN3_WORK: u64 = (1400 << 20) - CONTEXT_FLOOR;
/// The dynamic route's work on each GPU: the activations, the scratch, the graphs and the KV cache of its context together, which this route has not
/// split apart yet (3 GiB and 5% of the GPU's free memory in all with the reserve, as it kept before the planner drove it). The rows a step's draws see
/// are a named part of it (`draw_rows_bytes`), which the engine makes with its head's rows.
pub fn dynamic_work_of(free: u64) -> u64 {
    (3 << 30) - CONTEXT_FLOOR + free / 20
}

/// The rows a step's draws see, made on the GPU where a request changes its row (src/kern/mod.rs `ProcGpu`: penalties, a bias, a grammar's mask put on the model's row), in
/// floats: 4 bytes a token of the vocabulary for each of the step's `rows` head rows (64 MiB at 64 rows of 262,144). Taken from the dynamic route's work (`dynamic_work_of`) when
/// the engine's head is made for its users (src/dynamic/mod.rs `set_head_rows`), not when a request first asks.
pub fn draw_rows_bytes(vocab: usize, rows: usize) -> u64 {
    4 * vocab as u64 * rows as u64
}

/// What a GPU has for the dynamic route's weights: its free memory less the reserve and the route's work.
pub fn dynamic_room_of(free: u64) -> u64 {
    room_of(free).saturating_sub(dynamic_work_of(free))
}

/// The context the lossy paths take where none is asked, if it fits, and the least a plan takes.
pub const LOSSY_CTX: usize = 32768;
pub const LOSSY_MIN_CTX: usize = 4096;
/// The least of the computer's memory kept for the system besides what a plan holds in it (`margin_of`: more on a larger machine, or what
/// `--host-margin` says).
pub const HOST_MARGIN: u64 = 6 << 30;
/// The share of the computer's memory in all kept for the system where that is more than `HOST_MARGIN`: a tenth.
pub const HOST_MARGIN_SHARE: f64 = 0.10;
/// The most kept for the system by the machine's size: a tenth of a large machine's memory is more than a system and its other programs are known
/// to need, and it refused models on machines of terabytes (a 2 TiB machine kept 205.7 GiB). `--host-margin` asks for more, or less.
pub const HOST_MARGIN_MOST: u64 = 16 << 30;
/// What a server holds of the computer's memory beyond the experts its plan keeps there (`host_own`): a GiB and a twentieth of the experts. A
/// measured allowance, and of one model: Nemotron 3.5 Bolt served on an RTX 4080 SUPER (2026-12-04) held at its peak 38,102 MiB at wren, whose plan
/// keeps 34.7 GiB of experts in memory, and 46,510 MiB at linnet, whose plan keeps 42.4 GiB: 2.5 and 3.0 GiB over the experts (1.6 and 1.9 GiB
/// resident once loaded). What it is made of was not taken apart (the tokenizer and the tables the engine keeps on the host, the driver's own
/// memory, the buffers a load reads through); the planner counted none of it, so it came out of the margin kept for the system.
/// At most `HOST_OWN_MOST`, 4 GiB: the two peaks measured were 2.5 and 3.0 GiB, nothing measured supports more, and a larger server's own use is
/// not measured (a twentieth of 1,794 GiB of experts would be 90.7 GiB, an extrapolation from a 74B model that refused a 2.4T one).
pub const HOST_OWN_BASE: u64 = 1 << 30;
pub const HOST_OWN_SHARE: u64 = 20;
pub const HOST_OWN_MOST: u64 = 4 << 30;

/// What a server holds of the computer's memory beyond `experts` bytes of experts kept there (`HOST_OWN_BASE`, `HOST_OWN_SHARE`, at most `HOST_OWN_MOST`); none where it
/// keeps no experts there.
pub fn host_own(experts: u64) -> u64 {
    if experts == 0 {
        0
    } else {
        (HOST_OWN_BASE + experts / HOST_OWN_SHARE).min(HOST_OWN_MOST)
    }
}

/// The memory a machine of `ram_free` bytes free is taken to have in all where nothing says: its free memory is seven eighths of it (the presets': 56
/// GiB free of 64, 14 of 16, 112 of 128).
pub fn total_of_free(ram_free: u64) -> u64 {
    ram_free / 7 * 8
}

/// The margin kept for the system on a machine of `total` bytes of memory (None: it does not say): what `asked` says (`--host-margin`), else the
/// larger of `HOST_MARGIN` and `HOST_MARGIN_SHARE` of the memory in all, at most `HOST_MARGIN_MOST`. A machine that runs other things is given a larger one by its owner: the
/// planner reads the memory free at one moment and keeps nothing for what another program takes later.
pub fn margin_of(total: Option<u64>, asked: Option<u64>) -> u64 {
    asked.unwrap_or_else(|| HOST_MARGIN.max((total.unwrap_or(0) as f64 * HOST_MARGIN_SHARE) as u64).min(HOST_MARGIN_MOST))
}

/// The process's margin (`margin_init`: this computer's), 0 where none is set yet.
static MARGIN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

std::thread_local! {
    /// The margin of the machine a plan is being made for on this thread (`MarginFor`: `fit --machine`'s preset, a test's machine), over the process's.
    static MARGIN_HERE: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

/// The margin kept for the system by every plan made now: the machine's being planned for on this thread (`MarginFor`), else this computer's
/// (`margin_init`), else `HOST_MARGIN`.
pub fn host_margin() -> u64 {
    MARGIN_HERE.with(std::cell::Cell::get).unwrap_or_else(|| match MARGIN.load(std::sync::atomic::Ordering::Relaxed) {
        0 => HOST_MARGIN,
        m => m,
    })
}

/// The most bytes of experts a server holds in `room` bytes of the computer's memory with its own besides them (`host_own`): `host_own` solved for
/// the experts, below its cap and at it.
pub fn host_holds(room: u64) -> u64 {
    let below = (room.saturating_sub(HOST_OWN_BASE) as u128 * HOST_OWN_SHARE as u128 / (HOST_OWN_SHARE as u128 + 1)) as u64;
    below.max(room.saturating_sub(HOST_OWN_MOST))
}

/// What a plan with `experts` bytes of experts in the computer's memory needs free there besides them: the server's own (`host_own`) and the margin.
pub fn host_keep(experts: u64) -> u64 {
    host_own(experts) + host_margin()
}

/// `host_keep`'s need in words, for a refusal: the sum, its three parts, and the flag that sets the margin.
pub fn host_need_words(experts: u64) -> String {
    format!(
        "{} of the computer's memory ({} of experts, {} the server's own besides them and {} kept for the system, which --host-margin GIB sets)",
        crate::ui::gib(experts + host_keep(experts)),
        crate::ui::gib(experts),
        crate::ui::gib(host_own(experts)),
        crate::ui::gib(host_margin())
    )
}

// ---- the CPU backend's plan (src/runtime/cpu.rs) -----------------------------------------------------------------------------------------------------------------------------

/// Why the CPU backend's plans give no speed: the planner's figures are the GPUs' (their memory rates and kernels' floors), and the CPU backend's
/// arithmetic is the reference's, which no record times.
pub const CPU_UNMODELLED: &str = "the CPU backend's speed is not predicted: it is the reference arithmetic, in f64 and not tuned (a few tokens a second for a model of 1B parameters, fewer for a larger one)";

/// `fit`'s closing line for a plan on the CPU backend, in the place of the GPUs' predictions.
pub const CPU_SPEED_WORDS: &str =
    "no GPU: the CPU backend runs the model, correct and slow; it is the engine's reference arithmetic and nothing on it is tuned, so no speed is predicted";

/// The level the CPU backend runs, the lossless one: the release's weights as stored (a lossy level's packs are made for the GPU's kernels).
pub const CPU_LEVEL: &str = "penguin";

/// What the CPU backend holds of the computer's memory for the model `sh` at `ctx` tokens: its weights as the reference holds them (two bytes a
/// parameter, bf16 as most releases store them and as an FP8 or FP4 matrix decodes to; four for a release stored in f32), and its sequence's keys,
/// values and recurrent states, which it keeps in f32 (twice the bytes the shape counts, its bf16's), every position of a window's layers too.
pub fn cpu_bytes(sh: &Shape, ctx: usize) -> (u64, u64) {
    let per = if sh.release_bits > 16.0 { 4.0 } else { 2.0 };
    let weights = (sh.embed + sh.head + sh.dense + sh.routed) * per;
    let kv = 2.0 * ((sh.kv_full + sh.kv_sliding) * ctx as f64 + sh.state);
    (weights as u64, kv as u64)
}

/// The CPU backend's plan of a model: its context and what it holds of the computer's memory, with the server's own (`host_own` of the weights) and
/// the margin kept for the system (`host_margin`, `--host-margin`).
#[derive(Clone, Debug, PartialEq)]
pub struct CpuFit {
    pub context: usize,
    pub weights: u64,
    pub kv: u64,
    pub own: u64,
    pub margin: u64,
}

impl CpuFit {
    /// The memory it needs free.
    pub fn need(&self) -> u64 {
        self.weights + self.kv + self.own + self.margin
    }

    pub fn text(&self) -> String {
        format!(
            "{} of weights and {} of keys and values for {} tokens in the computer's memory, {} the server's own besides, {} kept for the system (--host-margin GIB sets it)",
            crate::ui::gib(self.weights),
            crate::ui::gib(self.kv),
            self.context,
            crate::ui::gib(self.own),
            crate::ui::gib(self.margin)
        )
    }
}

/// The CPU backend's plan of `sh` in `free` bytes of the computer's memory: the context asked (`asked`, at most the model's `most`), else the largest of
/// `CPU_CTX` (src/runtime/cpu.rs) and the shorter ones down to 2,048 that fits; or why none does, in words.
pub fn cpu_fit(sh: &Shape, free: u64, asked: Option<usize>, most: usize) -> Result<CpuFit, String> {
    let at = |context: usize| {
        let (weights, kv) = cpu_bytes(sh, context);
        CpuFit { context, weights, kv, own: host_own(weights), margin: host_margin() }
    };
    let want = asked.unwrap_or(crate::runtime::cpu::CPU_CTX).min(most.max(1));
    let tries: Vec<usize> = match asked {
        Some(_) => vec![want],
        None => std::iter::once(want).chain([4096, 2048].into_iter().filter(|&c| c < want)).collect(),
    };
    if let Some(f) = tries.iter().map(|&c| at(c)).find(|f| f.need() <= free) {
        return Ok(f);
    }
    let f = at(*tries.last().unwrap_or(&want));
    Err(format!("on the CPU it needs {} of the computer's memory ({}); {} are free", crate::ui::gib(f.need()), f.text(), crate::ui::gib(free)))
}

/// The refusal of `name` whose CPU plan does not fit (`cpu_fit`'s `why`): `run`'s and `fit`'s words.
pub fn cpu_refusal(name: &str, why: &str) -> crate::ui::Refusal {
    crate::ui::Refusal::unsupported(
        format!("{name} does not fit this computer's memory: {why}"),
        "A smaller model, more memory, or less context: --context 2048 (--host-margin GIB keeps less for the system)",
    )
}

/// The plan for `sh` on a machine with no GPU (`plan`'s): the CPU backend (src/runtime/cpu.rs) at the lossless level alone, every weight in the computer's
/// memory, sized by `cpu_fit`; each other level the family runs is listed with why the CPU does not run it. No speed is predicted (`CPU_UNMODELLED`).
fn cpu_plan(sh: &Shape, m: &Machine, ask: Ask) -> Plan {
    let fam = ask.family;
    let levels: Vec<&'static str> = levels::LEVELS
        .iter()
        .map(|l| l.name)
        .filter(|n| ask.level.map_or(levels::names_now().contains(n), |a| a == *n))
        .filter(|n| fam.is_none_or(|f| f.allows(n)))
        .collect();
    let most = ask.context.map_or(sh.max_ctx, |c| c.min(sh.max_ctx)).min(fam.and_then(|f| f.max_ctx).unwrap_or(usize::MAX));
    let blank = |level: &'static str| Candidate {
        level,
        bits: 16.0,
        weights: cpu_bytes(sh, 0).0,
        placement: None,
        context: 0,
        kv: 0,
        tok_s: 0.0,
        prior: 0.0,
        range: (0.0, 0.0),
        prefill: None,
        basis: "the CPU backend: no record".into(),
        unmodelled: Some(CPU_UNMODELLED),
        why: None,
        load: None,
    };
    let options: Vec<Candidate> = levels
        .iter()
        .map(|&level| {
            if level != CPU_LEVEL {
                return Candidate {
                    why: Some(format!(
                        "the CPU backend runs the {CPU_LEVEL} level alone (the release's weights as stored): a lossy level's packs are the GPU's"
                    )),
                    ..blank(level)
                };
            }
            match cpu_fit(sh, m.ram_free, ask.context, most) {
                Ok(f) => Candidate { placement: Some(Placement::Cpu), context: f.context, weights: f.weights, kv: f.kv, ..blank(level) },
                Err(why) => Candidate { why: Some(why), ..blank(level) },
            }
        })
        .collect();
    let chosen = options.iter().find(|o| o.why.is_none()).cloned();
    let mut notes = vec!["no GPU found: the CPU backend runs the model (correct and slow: the engine's reference arithmetic, not tuned); --device cpu asks for it where there is a GPU".to_string()];
    if chosen.is_none() {
        notes.push("nothing fits this computer's memory on the CPU: a smaller model, more memory, or less context (--context 2048)".into());
    }
    Plan { backend: "CPU (the reference arithmetic of the layer kinds; no Metal or other GPU backend yet)".into(), chosen, options, notes }
}

/// Where a model runs, as `--device` (GLYD_DEVICE) says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunsOn {
    /// The CPU backend (src/runtime/cpu.rs).
    Cpu,
    /// A GPU (NVIDIA's, or AMD's in a development build).
    Gpu,
}

/// `--device cpu|gpu`: where a model runs; None where it is not given (a GPU where one is found, else the CPU backend: `cli::on_cpu`). Another value is refused.
pub fn device_asked(a: &crate::args::Args) -> Result<Option<RunsOn>, crate::ui::Refusal> {
    match a.flag("device").map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(None),
        Some(v) if v == "cpu" => Ok(Some(RunsOn::Cpu)),
        Some(v) if v == "gpu" || v == "cuda" => Ok(Some(RunsOn::Gpu)),
        Some(v) => Err(crate::ui::Refusal::new(
            format!("--device {v}: cpu or gpu"),
            "--device cpu runs the model on the CPU backend (correct and slow); --device gpu on a GPU; with neither, a GPU where one is found, else the CPU",
        )),
    }
}

/// `--host-margin GIB`: the computer's memory kept for the system, in GiB (0 keeps none); None where it is not given.
pub fn margin_flag(a: &crate::args::Args) -> Result<Option<u64>, crate::ui::Refusal> {
    match a.flag("host-margin") {
        None => Ok(None),
        Some(v) => match v.parse::<f64>() {
            Ok(g) if g.is_finite() && g >= 0.0 => Ok(Some((g * (1u64 << 30) as f64) as u64)),
            _ => Err(crate::ui::Refusal::new(
                format!("--host-margin {v}: not a number of GiB"),
                "Give the computer's memory to keep for the system and other programs, in GiB: --host-margin 12 (where it is not given: 6 GiB, or a tenth of the computer's memory where that is more, at most 16 GiB)",
            )),
        },
    }
}

/// This computer's margin for the process, from the command's flags (`--host-margin`, its environment form and config key) and the computer's memory
/// in all (`offload::host_total`: its control group's limit where it has one): what `run`, `serve` and `prepare` plan and load with on every thread.
pub fn margin_init(a: &crate::args::Args) -> Result<(), crate::ui::Refusal> {
    let m = margin_of(crate::offload::host_total(), margin_flag(a)?);
    // (a test's command sets its own thread's margin and no other test's: tests run at once in one process)
    if cfg!(test) {
        MARGIN_HERE.with(|c| c.set(Some(m)));
        return Ok(());
    }
    // (a margin of none is kept as one byte: 0 is "not set")
    MARGIN.store(m.max(1), std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

/// The margin of a machine a plan is made for on this thread, until this is dropped (the one before it then): `fit`'s and the gate's, whose machine
/// may be a preset.
pub struct MarginFor(Option<u64>);

impl MarginFor {
    pub fn machine(m: &Machine, a: &crate::args::Args) -> Result<MarginFor, crate::ui::Refusal> {
        let margin = margin_of(Some(m.ram_total), margin_flag(a)?);
        Ok(MarginFor(MARGIN_HERE.with(|c| c.replace(Some(margin)))))
    }
}

impl Drop for MarginFor {
    fn drop(&mut self) {
        MARGIN_HERE.with(|c| c.set(self.0));
    }
}
/// The swap area for sequences sent back for room (R4d), in times the GPU's keys, values and states it backs: SGLang's host cache is 2 times its device pool by default
/// (`hicache_ratio`), which lets every sequence that runs be swapped out once while as many run again.
pub const SWAP_SHARE: f64 = 2.0;

/// The bytes of the computer's memory the swap area may pin (R4d, docs/design/runtime.md section 5): SWAP_SHARE times the GPU's `cache` bytes (its pools of keys and values and
/// its sequences' states), and no more than the computer has free less HOST_MARGIN. `host` is the computer's free memory read after the expert store's host tier was
/// pinned (src/offload.rs `host_memory`), so what the experts hold is spent already: the area takes what they left. None: the computer does not say, and only the share
/// bounds it.
pub fn swap_area(cache: u64, host: Option<u64>) -> u64 {
    let share = (cache as f64 * SWAP_SHARE) as u64;
    host.map_or(share, |h| share.min(h.saturating_sub(host_margin())))
}

/// What the host tier of KV pages holds where `--kv-host-memory` does not say (#569; llama.cpp's prompt cache in RAM holds 8 GiB by default).
pub const KV_HOST_DEFAULT: u64 = 8 << 30;

/// The bytes of the computer's memory the host tier of KV pages may hold (src/kv_host.rs, #569): what `asked` says (`--kv-host-memory`), else `KV_HOST_DEFAULT`, and
/// no more than the computer has free less HOST_MARGIN and the swap area's bytes (`swap`). `host` is the free memory read after the expert store's host tier was
/// pinned (src/offload.rs `host_memory`), so the tier is counted against the same budget as the experts. None: the computer does not say, and the ask alone bounds it.
pub fn kv_host_tier(asked: Option<u64>, host: Option<u64>, swap: u64) -> u64 {
    let want = asked.unwrap_or(KV_HOST_DEFAULT);
    host.map_or(want, |h| want.min(h.saturating_sub(host_margin()).saturating_sub(swap)))
}

/// What `fit` counts of the host tier of KV pages in the computer's memory where `--kv-host-memory` asks for it (`asked` bytes, #569): the bytes `serve` gives it
/// on a machine with `ram_free` free, after the plan's weights there (`LoadPlan::host_tier`: the experts and dense layers kept there, the tables read by rows;
/// the experts are pinned first, and the tier takes what they leave less HOST_MARGIN, as `kv_host_tier` sizes it), and the computer's memory the plan then
/// holds in all, its weights there and the tier.
pub fn kv_host_of(asked: u64, ram_free: u64, lp: Option<&LoadPlan>) -> (u64, u64) {
    let weights = lp.map_or(0, LoadPlan::host_tier);
    let tier = kv_host_tier(Some(asked), Some(ram_free.saturating_sub(weights)), 0);
    (tier, weights + tier)
}

/// `fit`'s line for the host tier of KV pages where `--kv-host-memory` asks for `asked` bytes (`kv_host_of`: the tier's `tier` bytes, the computer's memory the
/// plan holds in all, `all`, of `ram_free`).
pub fn kv_host_text(asked: u64, tier: u64, all: u64, ram_free: u64) -> String {
    let held = if tier < asked {
        format!("{} of the {} asked (what the computer has free after the plan's weights, less {} kept for the system)", gb(tier), gb(asked), gb(host_margin()))
    } else {
        gb(tier)
    };
    format!(
        "KV host tier (--kv-host-memory): {held} of the computer's memory for the KV blocks of finished conversations; {} of it in all with the plan's weights there, of {} free.",
        gb(all),
        gb(ram_free)
    )
}
/// GPU memory kept for a Gemma 4 draft model (an "-assistant" model at six bits, about 0.36 GiB for 31B, and its buffers).
pub const GEMMA_DRAFT_BYTES: u64 = 640 << 20;
/// A Gemma 4 prompt's chunk (rows a pass reads at once; a drafted round's k + 1 rows fit in it).
pub const GEMMA_CHUNK: usize = 512;

/// What a GPU has for the weights and the cache in the planner's estimates: its free memory less the reserve and the engine's work (the
/// lossy engines'; the Qwen3 path's is the same to a few hundred MiB).
fn room(d: &Device) -> u64 {
    room_of(d.free).saturating_sub(LOSSY_WORK)
}

/// Bits a routed expert's weight takes at the hummingbird level for experts of `width` (docs/design/hummingbird.md): the recipe hb40's
/// share at 3 bits and the rest at 2, a row of `width` codes with a bf16 scale a run of 32 and a codebook of its own (2^bits bf16 entries).
pub fn hummingbird_expert_bits(width: usize) -> f64 {
    let w = width.max(32) as f64;
    let at = |b: i32| b as f64 + 0.5 + (1u32 << b) as f64 * 16.0 / w;
    let share = crate::moe_hb::HB40_THREE_BIT_PERCENT as f64 / 100.0;
    share * at(3) + (1.0 - share) * at(2)
}

/// Bits a weight of each part takes at a level: (everything else, the routed experts). None: the level does not apply.
///
/// Hummingbird applies to a mixture of experts whose experts' bits as released are above its own (Kimi-K3's MXFP4 and DeepSeek-V4's FP4
/// at 4.25, GLM's FP8, bf16): Nemotron 3 Super's directories (src/hbpack.rs) hold every other matrix six-bit, and its kernels take experts
/// on a latent that is a power of two from 128 to 1,024 (src/moe_hb.rs: not Nemotron 3.5 Lightning, whose experts read its width of
/// 2,688); the families the description builder maps (src/hb_pack.rs) keep every other matrix as at penguin. `one_gpu_hb`: the model's row's hummingbird level
/// is the one-GPU route's (`Support::hummingbird_one_gpu`), the former.
fn level_bits(level: &str, sh: &Shape, d: &Device, one_gpu_hb: bool) -> Option<(f64, f64)> {
    let lossless = |release: f64| {
        if release <= 8.0 {
            release
        } else if matches!(d.cc, (8, 0) | (9, 0) | (10, 0)) {
            12.04 // (A100, H100, B200 take the 12-bit layout: it is the faster there)
        } else {
            10.75
        }
    };
    let (rest, experts) = (lossless(sh.release_bits), lossless(sh.expert_bits_released()));
    if level == "hummingbird" {
        let eb = hummingbird_expert_bits(sh.expert_width);
        if !sh.is_moe() || eb >= sh.expert_bits_released() {
            return None;
        }
        // (the one-GPU route's hummingbird, its row's: `Support::hummingbird_one_gpu`)
        if one_gpu_hb {
            let w = sh.expert_width;
            return (w.is_power_of_two() && (128..=1024).contains(&w) && 6.0 < sh.release_bits).then_some((6.0, 2.9));
        }
        return Some((rest, eb));
    }
    let b = match level {
        "penguin" => return Some((rest, experts)),
        "kestrel" => (6.5, 6.5),
        "linnet" => (5.5, 5.5),
        "wren" => (4.5, 4.5),
        _ => return None,
    };
    // (a uniform level is below every part's bits as released, or it does not apply)
    (b.0 < sh.release_bits && b.1 < sh.expert_bits_released()).then_some(b)
}

/// The backend the machine's GPU `main` runs on, and what its generation or driver says against it.
fn backend_of(m: &Machine, main: usize) -> (String, Vec<String>) {
    let mut notes = Vec::new();
    let d0 = &m.devices[main];
    let backend = match d0.vendor {
        Vendor::Nvidia if d0.driver >= crate::machine::driver_min(d0.cc) => format!("CUDA (driver CUDA {}.{})", d0.driver / 1000, d0.driver % 1000 / 10),
        Vendor::Nvidia => {
            notes.push(format!(
                "the driver supports CUDA {}.{}: the engine's kernels need {}",
                d0.driver / 1000,
                d0.driver % 1000 / 10,
                crate::machine::driver_need(d0.cc)
            ));
            "CUDA (driver too old)".into()
        }
        Vendor::Amd => "ROCm/HIP (development build)".into(),
        Vendor::Apple => "Metal via MLX (planned, ROADMAP V3)".into(),
    };
    if d0.vendor == Vendor::Nvidia && d0.cc.0 < 8 {
        notes.push(format!("{} is older than Ampere: Turing and Volta support is ROADMAP V5", d0.name));
    }
    (backend, notes)
}

/// The plan for `sh` on `m`.
pub fn plan(sh: &Shape, m: &Machine, ask: Ask) -> Plan {
    // (the GPU with the most free memory; the first of equals)
    let Some(main) = (0..m.devices.len()).min_by_key(|&i| (std::cmp::Reverse(m.devices[i].free), i)) else {
        return cpu_plan(sh, m, ask);
    };
    let d0 = &m.devices[main];
    let (backend, mut notes) = backend_of(m, main);
    let users = ask.users.max(1) as f64;
    let fam = ask.family;
    let default_ctx = fam.and_then(|f| f.default_ctx).unwrap_or(TARGET_CTX).min(sh.max_ctx);
    let max_ctx = ask.context.unwrap_or(default_ctx).min(fam.and_then(|f| f.max_ctx).unwrap_or(usize::MAX));
    // (a model with recurrent states keeps a second copy of each sequence's states at its prompt's end, and the pool of them kept at block boundaries,
    // src/dynamic/snaps.rs: as the loader makes them; a latent cache is paged as any keys are, so a latent attention's model keeps them too)
    let marked = if sh.state > 0.0 { sh.state } else { 0.0 };
    let pool = if marked > 0.0 { crate::dynamic::snaps::count(sh.state as usize) as f64 * sh.state } else { 0.0 };
    let kv_at = |ctx: usize| (sh.kv_full * ctx as f64 + sh.kv_sliding * ctx.min(sh.window.max(1)) as f64 + sh.state + marked) * users + pool + sh.kv_once(ctx);
    let same: Vec<usize> = (0..m.devices.len()).filter(|&i| m.devices[i].vendor == d0.vendor).collect();
    // (the draft head counts where the family's path drafts with it; a model no path runs yet is taken to)
    let gain = gain_of(sh, fam.is_none_or(|f| f.drafts));
    let step = sh.layers as f64 * (d0.consts.layer_s + d0.consts.width_s * sh.hidden as f64);
    // (a layer of experts' own time where every expert is on the GPUs, `Consts::moe_s`; experts in the computer's memory have `SYNC_PER_MOE_LAYER`)
    let moe_step = sh.moe_layers as f64 * d0.consts.moe_s;
    // (every level the family runs, or the one asked)
    let levels: Vec<&'static str> = levels::LEVELS
        .iter()
        .map(|l| l.name)
        .filter(|n| ask.level.map_or(levels::names_now().contains(n), |a| a == *n))
        .filter(|n| fam.is_none_or(|f| f.allows(n)))
        .collect();
    let mut options = Vec::new();
    for &level in &levels {
        let Some((bits, ebits)) = level_bits(level, sh, d0, fam.is_some_and(crate::support::Support::hummingbird_one_gpu)) else { continue };
        let rest = (sh.embed + sh.head + sh.dense) * bits / 8.0;
        let experts = sh.routed * ebits / 8.0;
        let weights = rest + experts;
        let (wb, kvb) = reads_of(sh, bits, ebits, ask.positions(), 1.0);
        let w_share = d0.consts.w_of(read_of(level, sh, d0, None));
        let (read, eff) = (wb + kvb * d0.consts.kv / w_share, 1.0 / w_share);
        // the largest context that fits in `budget` bytes once `fixed` are placed
        let ctx_in = |budget: f64, fixed: f64| -> Option<usize> {
            let fits: Vec<usize> = CONTEXTS.iter().copied().filter(|&c| c <= max_ctx && fixed + kv_at(c) <= budget).collect();
            fits.last()
                .copied()
                .or_else(|| (ask.context.is_none() && fixed + kv_at(MIN_CTX) <= budget).then_some(MIN_CTX))
                .filter(|&c| c >= MIN_CTX.min(max_ctx))
        };
        let option = |placement: Option<Placement>, context: usize, prior: f64, why: Option<String>| {
            let in_vram = matches!(placement, Some(Placement::Gpu(_) | Placement::Split(_)));
            let c = Candidate {
                level,
                bits: if experts > 0.0 && ebits != bits { (rest * 8.0 + experts * 8.0) / (sh.params()) } else { bits },
                weights: weights as u64,
                placement,
                context,
                kv: kv_at(context) as u64,
                why,
                load: None,
                ..Candidate::speeds(prior, d0, if in_vram { prefill_of(sh, d0) } else { None })
            };
            if in_vram && sh.moe_layers > 0 && prior > 0.0 {
                c.with_experts_on_gpu()
            } else {
                c
            }
        };
        // one GPU
        if let Some(ctx) = ctx_in(room(d0) as f64, weights) {
            options.push(option(Some(Placement::Gpu(main)), ctx, gain / (read / (d0.rate() * eff) + step + moe_step), None));
            continue;
        }
        // a split over the GPUs of the vendor (where the family's path splits at this level)
        let total_room: f64 = same.iter().map(|&i| room(&m.devices[i]) as f64).sum();
        if same.len() > 1 && fam.is_none_or(|f| f.split_levels.contains(&level)) {
            if let Some(ctx) = ctx_in(total_room, weights) {
                // (one GPU at a time: each reads its share, in proportion to its room)
                let t: f64 = same.iter().map(|&i| read * room(&m.devices[i]) as f64 / total_room / (m.devices[i].rate() * eff)).sum::<f64>()
                    + step
                    + moe_step
                    + 0.1e-3 * (same.len() - 1) as f64;
                options.push(option(Some(Placement::Split(same.clone())), ctx, gain / t, None));
                continue;
            }
        }
        // a mixture of experts: the experts in the computer's memory, the rest and a cache of experts on the GPU (not where the GPU
        // already uses the computer's memory: there RAM is the same memory, counted once)
        if sh.is_moe() && !d0.unified && fam.is_none_or(|f| f.experts_in_ram_levels.contains(&level)) {
            let ram = (m.ram_free as f64 - 4.0 * GIB) * 0.9;
            // (a family the description builder maps at hummingbird, src/hbg_store.rs: its cache and its memory hold a token's experts in every layer at least; elsewhere the cache a twentieth of the experts)
            let generic_hb = level == "hummingbird" && !fam.is_some_and(crate::support::Support::hummingbird_one_gpu);
            let token = sh.routed_active() * ebits / 8.0;
            let min_cache = if generic_hb { token } else { 0.05 * experts };
            // (the hummingbird level's experts are read from their files where the computer's memory does not hold them all: the disk tier)
            let disk = if level == "hummingbird" && experts > ram && ram >= token.max(experts / 1000.0) { experts - ram } else { 0.0 };
            if experts > ram && disk == 0.0 {
                options.push(option(
                    None,
                    0,
                    0.0,
                    Some(format!("its experts take {:.1} GiB and the computer has {:.1} GiB free", experts / GIB, m.ram_free as f64 / GIB)),
                ));
                continue;
            }
            if let Some(ctx) = ctx_in(room(d0) as f64, rest + min_cache) {
                let cache = (room(d0) as f64 - rest - kv_at(ctx)).max(min_cache);
                let hit = (cache / experts).min(1.0).powf(HIT_EXPONENT);
                let active = sh.routed_active() * ebits / 8.0;
                let gpu_t = (read - active * (1.0 - hit)) / (d0.rate() * eff) + step;
                let cpu_t = active * (1.0 - hit) / (m.ram_bandwidth * GB * EFF_CPU);
                // (the misses the memory does not hold, at the disk's rate: the experts uniformly over the tiers)
                let disk_t = active * (1.0 - hit) * (disk / experts) / (DISK_GBS * GB);
                let t = gpu_t.max(cpu_t + disk_t) + SYNC_PER_MOE_LAYER * sh.moe_layers as f64;
                options.push(option(
                    Some(Placement::ExpertsInRam { gpu: main, cache: cache as u64, hit, disk: disk as u64, copied: false }),
                    ctx,
                    gain / t,
                    None,
                ));
                continue;
            }
        }
        let need = weights + kv_at(MIN_CTX.min(max_ctx));
        options.push(option(
            None,
            0,
            0.0,
            Some(format!(
                "needs {:.1} GiB with {} tokens of context; the GPU{} {:.1} GiB free for it",
                need / GIB,
                MIN_CTX.min(max_ctx),
                if same.len() > 1 { "s have" } else { " has" },
                total_room.max(room(d0) as f64) / GIB
            )),
        ));
    }
    let chosen = choose(&options, max_ctx);
    if chosen.is_none() {
        notes.push("nothing fits this machine: a smaller model, or more memory (or other machines: glyd cluster, ROADMAP M4)".into());
    }
    Plan { backend, chosen, options, notes }
}

// ---- the plan that loads ----------------------------------------------------------------------------------------------------------------------------------------------------------------

/// The GPU a plan is made for, and the computer's free memory: what `run` reads of the GPU it picked and `fit` of a machine's.
#[derive(Clone, Debug)]
pub struct Target {
    /// The GPU's number in the driver's list.
    pub ordinal: i32,
    pub name: String,
    pub cc: (i32, i32),
    pub total: u64,
    pub free: u64,
    /// The computer's memory the experts may take (None: it does not say, and is taken to have enough).
    pub host: Option<u64>,
    /// Whether the computer has cuBLAS (`Device::cublas`): None for this computer, whose loader is asked.
    pub cublas: Option<bool>,
}

impl Target {
    pub fn of(d: &Device, ordinal: i32, host: Option<u64>) -> Target {
        Target { ordinal, name: d.name.clone(), cc: d.cc, total: d.total, free: d.free, host, cublas: d.cublas }
    }
}

/// `fit --json`'s schema: its `schema` member.
pub const SCHEMA: &str = "glyd-plan/1";

/// The engine path that loads a plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The plain dense kind (every pre-norm dense decoder the description builder's `llama` reading takes) on the executor: src/dynamic/dense.rs, at penguin, kestrel, linnet and wren.
    Qwen3,
    /// Qwen3.5, 3.6 and 3.8 dense at a lossy level.
    Qwen35,
    NemotronH,
    Gemma4,
    /// The dynamic route (src/dynamic): Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, Muse Spark and Nemotron-H lossless, over one GPU or several.
    Dynamic,
}

/// How a plan spreads a model over several GPUs, and the experts the GPUs do not hold (the dynamic route's).
#[derive(Clone, Debug, PartialEq)]
pub struct Spread {
    /// The layers cut before each of `cuts` (ascending), stage k on GPU `devices[k]`; every layer across all `devices` where `across`.
    pub cuts: Vec<usize>,
    pub devices: Vec<i32>,
    pub across: bool,
    /// An FP8 release's matrices held coded (about 7 bits of 8) to fit, and bf16 matrices in the 12-bit layout.
    pub coded: bool,
    pub twelve: bool,
    /// Kimi-K3's expert cache: places of a layer's experts on each stage's GPU (one entry where `across`), the experts a layer has, and the bytes of
    /// every expert, all of which are in the computer's memory.
    pub places: Vec<usize>,
    pub experts_per_layer: usize,
    pub host_bytes: u64,
    /// Each stage's share of `host_bytes`: the experts of its own layers (one entry where `across`; zeros where nothing is in the computer's memory). They add
    /// up to `host_bytes`.
    pub host_per_stage: Vec<u64>,
    /// The bytes the GPUs hold of the model (its weights, and the places' experts).
    pub gpu_bytes: u64,
    /// The last layers whose dense matrices are in the computer's memory (src/dense_ram.rs: one stage, P2d's rung after the experts), and their bytes there.
    pub dense: usize,
    pub dense_bytes: u64,
    /// The tables read by rows its description holds on the host (src/dynamic/tables.rs: the embedding's, the n-gram tables'): the checkpoint's files mapped,
    /// the rows a pass reads in the page cache; no GPU holds them.
    pub tables: u64,
    /// Each of `devices`' bytes of the plan: its stage's weights, its share of the sequences' keys, values and states and its places of the experts (where
    /// `across`, each GPU's share: an estimate); empty where the plan does not count them a GPU. What `fit` prints a GPU (`placement_text`).
    pub stage_bytes: Vec<u64>,
}

/// Each stage's bytes on its GPU: its layers' (`per`: each layer's, with its share of the sequences' bytes), the rest (`base`: the embedding, the head) half
/// with the first stage and half with the last, as `sizing::plan_cuts` counts them; a stage of the layers between the cuts, `stages` of them (one: all).
pub fn stage_bytes_of(per: &[u64], base: u64, cuts: &[usize], stages: usize) -> Vec<u64> {
    let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(per.len())).collect();
    (0..stages)
        .map(|k| {
            let (a, b) = (bounds.get(k).copied().unwrap_or(per.len()), bounds.get(k + 1).copied().unwrap_or(per.len()));
            per[a.min(b)..b].iter().sum::<u64>() + if k == 0 { base / 2 } else { 0 } + if k + 1 == stages { base - base / 2 } else { 0 }
        })
        .collect()
}

impl Spread {
    /// A dense model larger than its GPU's memory: no experts in the computer's memory, its last layers' matrices there (`sizing::dense_in_ram`).
    pub fn dense_only(&self) -> bool {
        self.dense > 0 && self.host_bytes == 0
    }
}

/// The one plan: what `fit` prints before anything is downloaded and what `run`, `serve` and `preflight` load. Every field is bytes
/// or a count the loader uses; the engine reports what it allocated and the tests compare the two (`Loaded`).
#[derive(Clone, Debug, PartialEq)]
pub struct LoadPlan {
    pub kind: Kind,
    /// The family as the table names it (src/support.rs).
    pub family: &'static str,
    pub level: &'static str,
    pub layout: crate::weights::Layout,
    pub context: usize,
    /// Sequences the engine holds at once; the cache is `context` tokens of each.
    pub users: usize,
    /// Prompt tokens a pass takes at a time.
    pub chunk: usize,
    /// All the weights as loaded, wherever they go, and what they are in bf16.
    pub weights: u64,
    pub bf16: u64,
    /// Keys, values, rings and states of `users` sequences of `context` tokens.
    pub kv: u64,
    /// The keys and values in the executor's 12-bit lossless pages (GLYD_KV=lossless asked for them, and they reserve no more than bf16 for this plan:
    /// `sizing::one_gpu_pages`), else bf16. The loader takes the plan's word (src/cli.rs `twelve_bit_pages`).
    pub kv12: bool,
    /// Activations and workspaces of the engine, and a draft model's memory.
    pub work: u64,
    pub draft: u64,
    /// What the GPU keeps free (`reserve_of`), and the free memory and the GPU the plan was made for.
    pub reserve: u64,
    pub free: u64,
    pub gpu: String,
    /// A mixture of experts' experts in the computer's memory (and the disk), a cache of them on the GPU.
    pub experts: Option<crate::offload::CachePlan>,
    /// The GPUs a model on the dynamic route is spread over (`free`, `work` and `reserve` are then the sums over them).
    pub spread: Option<Spread>,
}

impl LoadPlan {
    /// The GPU the plan loads its first layers on, which `run` and `serve` load it on and a check of the plan loads and measures it on: its first stage's where it
    /// spreads the model (`Spread::devices`), else the one the planner sized it for (`sized_for`, the ladder's choice of its candidate: the GPU with the most free
    /// memory), else the first.
    pub fn first_gpu(&self, sized_for: Option<&Placement>) -> i32 {
        self.spread.as_ref().and_then(|s| s.devices.first().copied()).or(sized_for.map(|p| p.first_gpu() as i32)).unwrap_or(0)
    }

    /// The weights the GPU holds: all of them, or all but the experts the computer's memory holds, and the expert cache.
    pub fn weights_on_gpu(&self) -> u64 {
        if let Some(s) = &self.spread {
            return s.gpu_bytes;
        }
        self.experts.map_or(self.weights, |c| self.weights.saturating_sub(c.host_bytes()) + c.gpu_bytes())
    }

    /// Everything the plan puts on the GPU, and the reserve.
    pub fn gpu_total(&self) -> u64 {
        self.weights_on_gpu() + self.kv + self.work + self.draft + self.reserve
    }

    /// The experts in the computer's memory, and those read from the disk as the router asks.
    pub fn ram_bytes(&self) -> u64 {
        self.spread.as_ref().map_or_else(|| self.experts.map_or(0, |c| c.ram.min(c.host_bytes())), |s| s.host_bytes)
    }

    pub fn disk_bytes(&self) -> u64 {
        self.experts.map_or(0, |c| c.disk_bytes())
    }

    /// The weights the plan keeps in the computer's memory (#577's host tier): the experts there and the dense layers there (pinned), and the tables read by
    /// rows on the host (mapped).
    pub fn host_tier(&self) -> u64 {
        let (dense, tables) = self.spread.as_ref().map_or((0, 0), |s| (s.dense_bytes, s.tables));
        self.ram_bytes() + dense + tables
    }

    /// What a load leaves in the computer's memory under a load mode's choice (#577): the host tier's pinned bytes, page-locked by the driver whatever the
    /// mode; its mapped tables, locked where the mode locks; and the page cache: the GPU's weights as read where they are not read past it, and the tables
    /// where they are not locked.
    pub fn host_load(&self, choice: crate::load_mode::Choice) -> crate::load_mode::HostLoad {
        let tables = self.spread.as_ref().map_or(0, |s| s.tables);
        let pinned = self.host_tier() - tables;
        let locked = pinned + if choice.lock { tables } else { 0 };
        // (the weights read for the GPU: all but the host tier's and the disk tier's, which the experts' reads take past the cache in every mode)
        let for_gpu = self.weights.saturating_sub(self.host_tier()).saturating_sub(self.disk_bytes());
        let page_cache = if choice.uncached { 0 } else { for_gpu } + if choice.lock { 0 } else { tables };
        crate::load_mode::HostLoad { choice, pinned, lockable: tables, locked, page_cache }
    }

    /// The plan as `fit --json` prints it (`glyd-plan/1`): the same numbers the terminal's text has.
    pub fn json(&self, model: &str) -> String {
        let experts = self.experts.map(|c| {
            serde_json::json!({
                "places_per_layer": c.slots, "experts_per_layer": c.experts, "layers": c.layers,
                "gpu_bytes": c.gpu_bytes(), "ram_bytes": self.ram_bytes(), "host_own_bytes": host_own(self.ram_bytes()), "disk_bytes": self.disk_bytes(),
            })
        });
        serde_json::json!({
            "schema": SCHEMA, "model": model, "family": self.family, "level": self.level,
            "context": self.context, "users": self.users, "chunk": self.chunk,
            "gpu": self.gpu, "free_bytes": self.free,
            "weights_bytes": self.weights, "weights_on_gpu_bytes": self.weights_on_gpu(),
            "kv_bytes": self.kv, "kv_format": self.kv_format(), "work_bytes": self.work, "draft_bytes": self.draft,
            "reserve_bytes": self.reserve, "gpu_total_bytes": self.gpu_total(),
            "experts": experts,
            "spread": self.spread.as_ref().map(|s| {
                let mut v = serde_json::json!({
                    "cuts": s.cuts, "devices": s.devices, "across": s.across, "coded": s.coded, "twelve": s.twelve,
                    "places": s.places, "experts_per_layer": s.experts_per_layer, "host_bytes": s.host_bytes, "host_per_stage": s.host_per_stage,
                });
                // (the tables read by rows on the host, where a description holds any there: the other plans read as they did before the field)
                if s.tables > 0 {
                    v["tables_bytes"] = s.tables.into();
                }
                // (a dense model's last layers in the computer's memory, `Spread::dense_only`: as above, the other plans read as they did)
                if s.dense_only() {
                    v["dense_layers"] = s.dense.into();
                    v["dense_bytes"] = s.dense_bytes.into();
                    v["host_own_bytes"] = host_own(s.dense_bytes).into();
                }
                v
            }),
        })
        .to_string()
    }

    /// The plan and what the load took (`glyd-plan/1`'s `loaded`): the weights the engine counts and the GPU's memory the load used; for calibrating the
    /// planner (`GLYD_PLAN_REPORT=FILE` in a development build writes it) and for the GPU check that the plan is what loaded.
    pub fn report(&self, model: &str, weights_loaded: u64, gpu_used: u64) -> String {
        let plan: serde_json::Value = serde_json::from_str(&self.json(model)).unwrap_or_default();
        serde_json::json!({
            "schema": SCHEMA, "plan": plan,
            "loaded": {"weights_bytes": weights_loaded, "gpu_used_bytes": gpu_used, "planned_gpu_used_bytes": self.gpu_total() - self.reserve},
        })
        .to_string()
    }

    /// The keys and values' format: "12-bit" (the executor's lossless 12-bit pages, `kv12`) or "bf16".
    pub fn kv_format(&self) -> &'static str {
        kv_format_of(self.kv12)
    }

    /// The plan in words, for the line `run` says before it loads and `fit` prints.
    pub fn text(&self) -> String {
        let mut s = format!(
            "{} level, {} tokens of context{}: {} of weights on the GPU, {} of cache ({}), {} for the engine's work{}, {} kept free; {} of the {}'s {} free",
            self.level,
            self.context,
            if self.users > 1 { format!(" for each of {} users", self.users) } else { String::new() },
            gb(self.weights_on_gpu()),
            gb(self.kv),
            if self.kv12 { "keys and values in 12-bit pages" } else { "keys and values in bf16" },
            gb(self.work),
            if self.draft > 0 { format!(", {} for the draft model", gb(self.draft)) } else { String::new() },
            gb(self.reserve),
            gb(self.gpu_total()),
            self.gpu,
            gb(self.free),
        );
        if let Some(sp) = &self.spread {
            s += &if sp.across {
                format!("; every layer across GPUs {:?}", sp.devices)
            } else {
                let mut b = vec![0];
                b.extend(&sp.cuts);
                format!("; stages from layer {:?} on GPUs {:?}", b, sp.devices)
            };
            if sp.host_bytes > 0 {
                s += &format!(
                    ", {} experts a layer of {} on the GPUs, {} in the computer's memory",
                    sp.places.iter().min().copied().unwrap_or(0),
                    sp.experts_per_layer,
                    gb(sp.host_bytes)
                );
            }
            if sp.dense > 0 {
                s += &format!(", the last {} layers' dense matrices ({}) in the computer's memory", sp.dense, gb(sp.dense_bytes));
            }
            if sp.tables > 0 {
                s += &format!(", its tables read by rows ({}) from the checkpoint's files", gb(sp.tables));
            }
            if sp.coded {
                s += ", FP8 matrices coded";
            }
        }
        if let Some(c) = &self.experts {
            s += &format!(
                "; experts: {} places a layer of {} on the GPU, {} in the computer's memory ({} more there for the server's own), {} on the disk",
                c.slots,
                c.experts,
                gb(self.ram_bytes()),
                gb(host_own(self.ram_bytes())),
                gb(self.disk_bytes())
            );
        }
        s
    }
}

/// The bits a weight of each part takes in plan `lp` on `d`: the level's (`level_bits`), and at penguin the layout the loader took (`LoadPlan::layout`: the 12-bit
/// one where it decodes faster and fits, `best_layout`; a dense model of 36 layers of 4,096 on an A10 loaded 11.10 GB in it, where the level's 10.75 bits counted 10.17).
fn plan_bits(lp: &LoadPlan, sh: &Shape, d: &Device) -> Option<(f64, f64)> {
    let (bits, ebits) = level_bits(lp.level, sh, d, crate::support::row_named(lp.family).is_some_and(crate::support::Support::hummingbird_one_gpu))?;
    Some(match lp.layout {
        crate::weights::Layout::Twelve | crate::weights::Layout::Tiered if lossless(lp.level, sh) => (sizing::bits(lp.layout), ebits),
        _ => (bits, ebits),
    })
}

/// Bytes a decode step of `users` sequences reads at `bits` (`ebits` the routed experts') at `positions` positions each: the weights (the matrices it reads whole:
/// the head, the embedding where it is tied, the dense ones; and the routed experts the sequences' tokens choose, as many as uniform choices make between them),
/// and every sequence's keys and values.
fn reads_of(sh: &Shape, bits: f64, ebits: f64, positions: f64, users: f64) -> (f64, f64) {
    let chosen = if sh.experts > 0 && sh.topk > 0 {
        let (e, k) = (sh.experts as f64, sh.topk as f64);
        (e * (1.0 - (1.0 - k / e).powf(users.max(1.0))) / k).max(1.0)
    } else {
        1.0
    };
    let weights = ((sh.head.max(if sh.head == 0.0 { sh.embed } else { 0.0 }) + sh.dense) * bits + sh.routed_active() * chosen * ebits) / 8.0;
    (weights, users.max(1.0) * kv_at(sh, positions))
}

/// One sequence's keys and values at `positions` positions (the sliding layers' window at most).
fn kv_at(sh: &Shape, positions: f64) -> f64 {
    sh.kv_full * positions + sh.kv_sliding * positions.min(sh.window.max(1) as f64)
}

/// Whether `level` is the lossless layout of a bf16 release (its weights decoded in the product).
fn lossless(level: &str, sh: &Shape) -> bool {
    level == "penguin" && sh.release_bits > 8.0
}

/// Which of a class's weight shares a step reads at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Read {
    Packs,
    Tiered,
    Twelve,
}

/// The share level `level` reads its weights at on `d` (`layout`: the plan's, where there is one; else the level's rule, `level_bits`'s).
fn read_of(level: &str, sh: &Shape, d: &Device, layout: Option<crate::weights::Layout>) -> Read {
    if !lossless(level, sh) {
        return Read::Packs;
    }
    match layout {
        Some(crate::weights::Layout::Twelve) => Read::Twelve,
        Some(crate::weights::Layout::Tiered) => Read::Tiered,
        _ if matches!(d.cc, (8, 0) | (9, 0) | (10, 0)) => Read::Twelve,
        _ => Read::Tiered,
    }
}

/// A decode step's seconds for `users` at `positions` on `d` with every weight on it.
fn step_on(sh: &Shape, d: &Device, level: &str, bits: f64, ebits: f64, positions: f64, users: usize) -> f64 {
    let (w, kv) = reads_of(sh, bits, ebits, positions, users as f64);
    d.consts.step_s(d.rate(), w, kv, sh.layers as f64, sh.hidden as f64, read_of(level, sh, d, None), users as f64, sh.moe_layers as f64)
}

/// A prompt token's attention reads at a prompt of `n` tokens: the keys and values of the positions before it, on the mean (half the prompt).
fn attn_bytes(sh: &Shape, n: f64) -> f64 {
    kv_at(sh, n / 2.0)
}

/// A prompt's tokens a second on `d` with every weight on the GPU, for a prompt of about 1,000 tokens (`prefill_at`): None where the GPU's tensor rate is not known.
pub fn prefill_of(sh: &Shape, d: &Device) -> Option<f64> {
    prefill_at(sh, d, POSITIONS)
}

/// A prompt of `n` tokens' tokens a second on `d` (its class's figures): None where the GPU's tensor rate is not known.
pub fn prefill_at(sh: &Shape, d: &Device, n: f64) -> Option<f64> {
    (d.tflops > 0.0).then(|| 1.0 / d.consts.token_s(2.0 * (sh.dense + sh.routed_active()), sh.layers as f64, attn_bytes(sh, n), d.rate()))
}

/// Decode tokens/s of a plan `run` loads at `positions` positions, from the model's parameters and the machine's rates (the planner's model, for a placement the
/// loader chose), before what runs here observed refines it.
fn speed_at(sh: &Shape, m: &Machine, main: usize, lp: &LoadPlan, positions: f64) -> f64 {
    speed_users(sh, m, main, lp, positions, 1)
}

/// `speed_at` for each of `users` sequences decoded together: one step reads the weights once for all of them, and each one's keys and values, and takes its
/// class's time a layer for each row past the first.
pub fn speed_users(sh: &Shape, m: &Machine, main: usize, lp: &LoadPlan, positions: f64, users: usize) -> f64 {
    speed_routed(sh, m, main, lp, positions, users, HIT_EXPONENT)
}

/// `speed_users` for a router whose choices have the skew `skew` (`step_hit`: `HIT_EXPONENT` for a release's, 1 for a uniform one, a random model's): a step of `users` rows reads each of its distinct missed
/// experts once (`step_misses`).
pub fn speed_routed(sh: &Shape, m: &Machine, main: usize, lp: &LoadPlan, positions: f64, users: usize, skew: f64) -> f64 {
    let d0 = &m.devices[main];
    let Some((bits, ebits)) = plan_bits(lp, sh, d0) else { return 0.0 };
    let gain = gain_of(sh, drafts(lp));
    // (the step's floor, and its reads at the class's shares of the rate: the weights' share and the keys' and values')
    let (wb, kvb) = reads_of(sh, bits, ebits, positions, users as f64);
    let c = &d0.consts;
    // (a layer of experts' own time where every expert is on the GPUs: experts in the computer's memory have `SYNC_PER_MOE_LAYER`, below)
    let on_gpus = lp.experts.is_none() && lp.spread.as_ref().is_none_or(|sp| sp.host_bytes == 0);
    let step = c.floor_s(sh.layers as f64, sh.hidden as f64, users as f64, if on_gpus { sh.moe_layers as f64 } else { 0.0 });
    let w_share = c.w_of(read_of(lp.level, sh, d0, Some(lp.layout)));
    // (a byte of weights at the class's share; the keys' and values' bytes counted as weights' at the same time)
    let read = wb + kvb * c.kv / w_share;
    let eff = 1.0 / w_share;
    if let Some(sp) = &lp.spread {
        // (the GPUs it is over: stages read in turn, a layer across them reads on all at once; the experts the GPUs do not hold are the CPU's)
        let rates: Vec<f64> = sp.devices.iter().filter_map(|&d| m.devices.get(d as usize)).map(Device::rate).collect();
        let n = rates.len().max(1) as f64;
        let active = sh.routed_active() * ebits / 8.0;
        let missed = if sp.host_bytes > 0 {
            active * step_misses(sp.experts_per_layer, sh.topk, sp.places.iter().min().copied().unwrap_or(0), users, skew)
        } else {
            0.0
        };
        let on_gpu = read - missed;
        let gpu_t = if sp.across {
            on_gpu / (n * rates.iter().copied().fold(f64::MAX, f64::min) * eff)
        } else {
            rates.iter().map(|r| on_gpu / n / (r * eff)).sum::<f64>()
        } + step
            + 0.1e-3 * (n - 1.0);
        let cpu_t = missed / (m.ram_bandwidth * GB * EFF_CPU);
        // (the last layers' dense matrices in the computer's memory, src/dense_ram.rs: each copied to the GPU before it runs, every token)
        let link_t = sp.dense_bytes as f64 / (LINK_GBS * GB);
        return gain / (gpu_t.max(cpu_t) + link_t + if sp.host_bytes > 0 { SYNC_PER_MOE_LAYER * sh.moe_layers as f64 } else { 0.0 });
    }
    match &lp.experts {
        None => gain / (read / (d0.rate() * eff) + step),
        Some(c) => {
            let missed = sh.routed_active() * ebits / 8.0 * step_misses(c.experts, sh.topk, c.slots, users, skew);
            let gpu_t = (read - missed) / (d0.rate() * eff) + step;
            let cpu_t = missed / (m.ram_bandwidth * GB * EFF_CPU);
            gain / (gpu_t.max(cpu_t) + SYNC_PER_MOE_LAYER * sh.moe_layers as f64)
        }
    }
}

/// What a calibration record keeps of a plan at `positions` positions for `users` sequences (`glyd-calib/1`'s `features`): the bytes a decode step reads, the
/// layers, a prompt token's products (2 x the parameters it multiplies), the tokens a step makes, whether the level is lossless and whether every weight is on
/// the GPUs: what `fit_consts` fits the figures on.
pub fn features(sh: &Shape, m: &Machine, main: usize, lp: &LoadPlan, positions: f64, users: usize) -> serde_json::Value {
    let d0 = &m.devices[main];
    let (bits, ebits) = plan_bits(lp, sh, d0).unwrap_or((16.0, 16.0));
    let in_vram = lp.experts.is_none() && lp.spread.as_ref().is_none_or(|s| s.host_bytes == 0 && s.dense == 0);
    let (w, kv) = reads_of(sh, bits, ebits, positions, users as f64);
    serde_json::json!({
        "weight_bytes": w, "kv_bytes": kv, "layers": sh.layers, "hidden": sh.hidden, "prompt_flops": 2.0 * (sh.dense + sh.routed_active()),
        "attn_bytes": attn_bytes(sh, (positions - 64.0).max(0.0)), "gain": gain_of(sh, drafts(lp)), "lossless": lossless(lp.level, sh),
        "twelve": read_of(lp.level, sh, d0, Some(lp.layout)) == Read::Twelve, "in_vram": in_vram, "moe_layers": sh.moe_layers,
    })
}

fn speed_of(sh: &Shape, m: &Machine, main: usize, lp: &LoadPlan) -> f64 {
    speed_at(sh, m, main, lp, POSITIONS)
}

/// Whether the path that loads `lp` drafts with the model's own head: its family's row says (`Support::drafts`, the flag `plan` and the ladder read).
fn drafts(lp: &LoadPlan) -> bool {
    crate::support::row_named(lp.family).is_some_and(|r| r.drafts)
}

/// The tokens a decode step makes: `MTP_GAIN` where the model has a draft head and the path drafts with it (`drafts`), else one.
fn gain_of(sh: &Shape, drafts: bool) -> f64 {
    if sh.mtp && drafts {
        MTP_GAIN
    } else {
        1.0
    }
}

/// Decode tokens/s of `level` with every weight on the GPU `main` (the speed a run at that level would have if it fitted), on a path that drafts or not.
fn ideal_speed(sh: &Shape, m: &Machine, main: usize, level: &str, fam: &crate::support::Support) -> f64 {
    let d0 = &m.devices[main];
    let Some((bits, ebits)) = level_bits(level, sh, d0, fam.hummingbird_one_gpu()) else { return 0.0 };
    gain_of(sh, fam.drafts) / step_on(sh, d0, level, bits, ebits, POSITIONS, 1)
}

// ---- the degrade ladder ----------------------------------------------------------------------------------------------------------------------------------------------------------------

/// A step that costs more than this share of the speed (percent) is asked about before it is taken.
pub const CONFIRM_COST_PCT: f64 = 30.0;

/// What the ladder takes, in the order it takes them (ROADMAP P2d): the KV cache's type (this engine's cache has one, lossless), a shorter context down to the floor,
/// experts in the computer's memory, dense layers in it (src/dense_ram.rs: one GPU's last layers, where a token's experts do not fit beside them; and a dense
/// model's, where its GPU does not hold it at the level, `sizing::dense_in_ram`), then a lower level, then a refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StepKind {
    ShorterContext,
    ExpertsInRam,
    DenseInRam,
    LowerLevel,
}

/// One step of the ladder: what it does, what it costs of the speed (percent, negative where it is faster), and whether it is asked about first.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub kind: StepKind,
    pub what: String,
    pub cost_pct: f64,
    /// The cost is not known: experts copied to the GPU as they are read (`COPIED_UNMODELLED`); `cost_pct` is then the computing host's and is not said.
    pub unpriced: bool,
    /// Asked about: a cost over `CONFIRM_COST_PCT` of the speed; experts in the computer's memory that are copied to the GPU as they are read (the
    /// planner's cost is the computing host's); a dense model's layers in the computer's memory; or any lower level (a step only where no level
    /// was named).
    pub confirm: bool,
}

/// The ladder from the level asked for: the steps it takes before the model loads, the plan that loads (None: no step loads it, or the paths' sizing is not exact
/// for this model), the first refusal where none does, and the steps this build does not have.
#[derive(Debug)]
pub struct Ladder {
    pub asked: &'static str,
    pub context: usize,
    pub steps: Vec<Step>,
    pub plan: Option<LoadPlan>,
    pub refusal: Option<crate::ui::Refusal>,
    /// The level was named by the user (a tag, `--lossy`): it is that level or a refusal, never a lower one, with `--yes` or without. Not named, the
    /// level is the planner's to choose and a lower one is a step.
    pub named: bool,
    /// Where a named level does not load: the first lower level that does and its context, for the refusal's words (the user may name it).
    pub lower: Option<(&'static str, usize)>,
}

/// Why a named level's ladder has no step to a lower one.
pub const NAMED_HOLDS: &str = "A level that is named is that level or a refusal, never another, with --yes or without";

/// What this build has not got of the ladder's order.
pub const UNAVAILABLE: [&str; 1] = ["the KV cache's type: this engine's cache has one type (lossless), so there is no step to a smaller one"];

impl Ladder {
    /// Whether the model loads as asked (no step), and whether any step is asked about.
    pub fn is_as_asked(&self) -> bool {
        self.plan.is_some() && self.steps.is_empty()
    }

    pub fn needs_confirmation(&self) -> bool {
        self.steps.iter().any(|s| s.confirm)
    }

    /// The ladder as `fit --json` has it: every step with its cost, and the plan it loads (`degrade` of `glyd-plan/1`).
    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({
            "asked": self.asked,
            "as_asked": self.is_as_asked(),
            "loads": self.plan.is_some(),
            "level": self.plan.as_ref().map(|p| p.level),
            "context": self.plan.as_ref().map(|p| p.context),
            "needs_confirmation": self.needs_confirmation(),
            "named": self.named,
            "lower": self.lower.map(|l| l.0),
            "steps": self.steps.iter().map(|s| serde_json::json!({
                "kind": match s.kind {
                    StepKind::ShorterContext => "shorter_context",
                    StepKind::ExpertsInRam => "experts_in_ram",
                    StepKind::DenseInRam => "dense_in_ram",
                    StepKind::LowerLevel => "lower_level",
                },
                "what": s.what, "cost_percent": if s.unpriced { serde_json::Value::Null } else { serde_json::json!((s.cost_pct * 10.0).round() / 10.0) }, "confirm": s.confirm,
            })).collect::<Vec<_>>(),
            "refusal": self.refusal.as_ref().map(|r| r.what.clone()),
            "unavailable": UNAVAILABLE,
        })
    }

    /// What `fit` and `run` say of it: nothing where the model loads as asked; else the steps in their order, which of them ask first, and the steps this build has not got.
    pub fn report(&self) -> String {
        if self.is_as_asked() {
            return String::new();
        }
        let mut s = String::new();
        match (&self.plan, &self.refusal) {
            (Some(p), _) => {
                s += &format!("The ladder, from {} at {} tokens (KV type, shorter context, experts in RAM, dense layers in RAM, lower level, refuse): it loads at the {} level, {} tokens, with\n", self.asked, self.context, p.level, p.context);
                s += &self.text();
                if self.needs_confirmation() {
                    s += "  `run` asks before the steps marked; `serve`, the service and a run with no terminal take them only with --yes (or GLYD_DEGRADE=yes), else they refuse.\n";
                }
            }
            (None, Some(r)) => {
                s += &format!("The ladder, from {} at {} tokens: no step loads it ({}).\n", self.asked, self.context, r.what);
                if let Some((level, ctx)) = self.lower {
                    s += &format!("  It loads at the {level} level ({ctx} tokens). {NAMED_HOLDS}: name {level} to run it.\n");
                }
            }
            (None, None) => return String::new(),
        }
        for u in UNAVAILABLE {
            s += &format!("  not available: {u}\n");
        }
        s
    }

    /// The steps as the terminal shows them.
    pub fn text(&self) -> String {
        let mut s = String::new();
        for (i, st) in self.steps.iter().enumerate() {
            let cost = if st.unpriced {
                "slower, by how much is not estimated until it has run here: they are copied to the GPU as they are read".to_string()
            } else if st.cost_pct > 0.5 {
                format!("about {:.0}% slower", st.cost_pct)
            } else if st.cost_pct < -0.5 {
                format!("about {:.0}% faster", -st.cost_pct)
            } else {
                "no change in speed".to_string()
            };
            s += &format!("  {}. {} ({cost}){}\n", i + 1, st.what, if st.confirm { ": asks first (--yes takes it)" } else { "" });
        }
        s
    }
}

/// What `run`, `serve`, `prepare` and `fit` say where no level was named and the level taken is a lossy one: which level, that it is lossy and by how
/// much, why (`above`: each level above it and why it does not load here, where the planner said), and how to hold a level. The level is taken without a
/// question, so the line is what tells a first run that its weights are not the release's. None at the lossless level, which is what no tag asks for.
pub fn unnamed_words(name: &str, model: &str, level: &str, above: &[String]) -> Option<String> {
    let l = crate::levels::by_name(level).filter(|l| !l.lossless)?;
    let bits = match l.bits.strip_suffix(" on experts") {
        Some(b) => format!("its experts at {b} bits"),
        None => format!("about {} bits a weight", l.bits),
    };
    let why = if above.is_empty() { String::new() } else { format!(" ({})", above.join("; ")) };
    Some(format!(
        "No level was named: {name} runs at the {level} level, which is lossy ({bits}, not the release's weights bit for bit): the first of its levels that \
         loads on this machine{why}. Name a level to hold it: {model}:{level}"
    ))
}

/// The ladder of MODEL from `asked` at `want_ctx` tokens of context: each level from the one asked for down, asked of the loader's own sizing (`size`: the plan it
/// loads, or the refusal it gives), the first that loads, and the steps that took it there: the context it had to shorten, the experts it keeps in the computer's
/// memory and the dense layers it keeps there (each priced by itself, from the planner's model), the lower level. `confirm` marks the steps taken only when asked.
/// `named`: the user named `asked` (a tag, `--lossy`); then no lower level is a step: the ladder is that level's alone, and where it does not load the first
/// lower level that does is `lower`, for the refusal to name. Not named (`asked` the planner's choice, or the family's first level), a lower level is a step
/// that asks first.
#[allow(clippy::too_many_arguments)]
pub fn ladder(
    sh: &Shape,
    m: &Machine,
    fam: &crate::support::Support,
    model: &str,
    asked: &'static str,
    named: bool,
    want_ctx: usize,
    size: &dyn Fn(&'static str, usize) -> Result<Option<LoadPlan>, crate::ui::Refusal>,
) -> Ladder {
    let levels: Vec<&'static str> = fam.levels_now(model);
    let from = levels.iter().position(|l| *l == asked).unwrap_or(0);
    let main = (0..m.devices.len()).min_by_key(|&i| (std::cmp::Reverse(m.devices[i].free), i)).unwrap_or(0);
    let mut refusal = None;
    // (each level at the context wanted, then shorter ones down to the floor, before the next level: a loader that does not shorten the context itself, Gemma 4's, is
    // taken at the longest that fits)
    let tries: Vec<usize> = std::iter::once(want_ctx).chain(CONTEXTS.iter().rev().copied().filter(|&c| c < want_ctx && c >= PREFERRED_CTX)).collect();
    let none = |refusal, lower| Ladder { asked, context: want_ctx, steps: vec![], plan: None, refusal, named, lower };
    for &level in &levels[from..] {
        let mut sized = None;
        for &ctx in &tries {
            match size(level, ctx) {
                Ok(None) => return none(refusal, None),
                Err(r) => {
                    refusal.get_or_insert(r);
                }
                Ok(Some(lp)) => {
                    sized = Some(lp);
                    break;
                }
            }
        }
        // (a named level that does not load: the first lower one that does is told, not taken)
        if named && level != asked {
            match sized {
                Some(lp) => return none(refusal, Some((lp.level, lp.context))),
                None => continue,
            }
        }
        match sized {
            None => {}
            Some(lp) => {
                let mut steps = Vec::new();
                if lp.context < want_ctx {
                    steps.push(Step {
                        kind: StepKind::ShorterContext,
                        what: format!("shorter context: {} tokens where {} were wanted", lp.context, want_ctx),
                        cost_pct: 0.0,
                        unpriced: false,
                        confirm: false,
                    });
                }
                // (the plan with every dense layer on the GPU, were there room: each of the two steps below is priced by itself)
                let dense = lp.spread.as_ref().filter(|s| s.dense > 0).map(|s| (s.dense, s.dense_bytes));
                let mut all_on_gpu = lp.clone();
                if let Some(s) = all_on_gpu.spread.as_mut() {
                    (s.dense, s.dense_bytes) = (0, 0);
                }
                // (the hummingbird level is made for its experts to be in the computer's memory: that is the level asked for, not a step down from it)
                let in_memory = lp.experts.is_some() || lp.spread.as_ref().is_some_and(|s| s.host_bytes > 0);
                if in_memory && level != "hummingbird" && !m.devices.is_empty() {
                    let (ideal, got) = (ideal_speed(sh, m, main, level, fam), speed_of(sh, m, main, &all_on_gpu));
                    let copied = lp.experts.as_ref().is_some_and(|c| c.copies(Some(m.ram_free)));
                    let cost = if ideal > 0.0 { (1.0 - got / ideal) * 100.0 } else { 0.0 };
                    steps.push(Step {
                        kind: StepKind::ExpertsInRam,
                        what: format!(
                            "experts in the computer's memory: {} there, a cache of them on the GPU",
                            crate::ui::gib(lp.ram_bytes() + lp.disk_bytes())
                        ),
                        cost_pct: cost,
                        unpriced: copied,
                        // (and where the experts the GPU does not hold are copied in, not computed by the CPU: the cost above is the planner's model
                        // of the computing host, which a copying one does not keep to, so it is no ground to take the step unasked)
                        confirm: cost > CONFIRM_COST_PCT || copied,
                    });
                }
                if let Some((layers, bytes)) = dense.filter(|_| !m.devices.is_empty()) {
                    let (before, after) = (speed_of(sh, m, main, &all_on_gpu), speed_of(sh, m, main, &lp));
                    let cost = if before > 0.0 { (1.0 - after / before) * 100.0 } else { 0.0 };
                    steps.push(Step {
                        kind: StepKind::DenseInRam,
                        what: format!(
                            "dense layers in the computer's memory: the last {layers} layers' matrices ({}) there, each copied to the GPU before it runs",
                            crate::ui::gib(bytes)
                        ),
                        cost_pct: cost,
                        unpriced: false,
                        // (a dense model's layers there are the step that loads it at all, read whole every token: asked about whatever the model says it costs)
                        confirm: cost > CONFIRM_COST_PCT || lp.spread.as_ref().is_some_and(Spread::dense_only),
                    });
                }
                if level != asked && !m.devices.is_empty() {
                    let (before, after) = (ideal_speed(sh, m, main, asked, fam), ideal_speed(sh, m, main, level, fam));
                    steps.push(Step {
                        kind: StepKind::LowerLevel,
                        what: format!(
                            "lower level: {level} where {asked} does not load (no level was named: the first that loads, smaller weights, not lossless)"
                        ),
                        cost_pct: if before > 0.0 { (1.0 - after / before) * 100.0 } else { 0.0 },
                        unpriced: false,
                        confirm: true,
                    });
                }
                steps.sort_by_key(|s| s.kind);
                return Ladder { asked, context: want_ctx, steps, plan: Some(lp), refusal: None, named, lower: None };
            }
        }
    }
    none(refusal, None)
}

/// The bits a weight of a plan, as `fit` says them of its level: its weights' bytes over the model's parameters, the n-gram tables read by rows on the
/// host left out of both where the plan holds them there (`Spread::tables`: Qwen4's n-gram table, Hunyuan's n-gram memory, held as the checkpoint stores
/// them at every level, a token reading a few rows of each). With them in (and a hummingbird directory's experts not counted among its parameters,
/// `Shape::with_hb_experts`), Qwen4's hummingbird directory was said at 21.7 bits a weight, its experts at 2 and 3 bits.
fn bits_a_weight(lp: &LoadPlan, sh: &Shape) -> f64 {
    let held = lp.spread.as_ref().map_or(0.0, |s| s.tables as f64);
    let (bytes, params) = if held > 0.0 && sh.tables > 0.0 {
        ((lp.weights as f64 - sh.tables_bytes.min(held)).max(0.0), sh.params() - sh.tables)
    } else {
        (lp.weights as f64, sh.params())
    };
    bytes * 8.0 / params.max(1.0)
}

/// An option of the ladder from the plan `run` loads at that level.
fn candidate_of(lp: LoadPlan, sh: &Shape, m: &Machine, main: usize, positions: f64) -> Candidate {
    let tok_s = speed_at(sh, m, main, &lp, positions);
    let placement = match (&lp.spread, &lp.experts) {
        (Some(sp), _) if sp.host_bytes > 0 => Placement::ExpertsInRam {
            gpu: sp.devices.first().map_or(main, |&d| d as usize),
            cache: sp.gpu_bytes,
            hit: (sp.places.iter().min().copied().unwrap_or(0) as f64 / sp.experts_per_layer.max(1) as f64).min(1.0).powf(HIT_EXPONENT),
            disk: lp.disk_bytes(),
            copied: false,
        },
        (Some(sp), _) if sp.devices.len() > 1 => Placement::Split(sp.devices.iter().map(|&d| d as usize).collect()),
        // (a dense model's last layers in the computer's memory: not a model in GPU memory alone, `choose`)
        (Some(sp), _) if sp.dense > 0 => {
            Placement::DenseInRam { gpu: sp.devices.first().map_or(main, |&d| d as usize), layers: sp.dense, bytes: sp.dense_bytes }
        }
        (Some(sp), _) => Placement::Gpu(sp.devices.first().map_or(main, |&d| d as usize)),
        (None, None) => Placement::Gpu(main),
        (None, Some(c)) => Placement::ExpertsInRam {
            gpu: main,
            cache: c.gpu_bytes(),
            hit: (c.slots as f64 / c.experts.max(1) as f64).min(1.0).powf(HIT_EXPONENT),
            disk: lp.disk_bytes(),
            copied: c.copies(Some(m.ram_free)),
        },
    };
    let in_vram = matches!(placement, Placement::Gpu(_) | Placement::Split(_));
    let d = &m.devices[main];
    let c = Candidate {
        level: lp.level,
        bits: bits_a_weight(&lp, sh),
        weights: lp.weights,
        placement: Some(placement),
        context: lp.context,
        kv: lp.kv,
        why: None,
        load: Some(lp),
        ..Candidate::speeds(tok_s, d, if in_vram { prefill_of(sh, d) } else { None })
    };
    if in_vram && sh.moe_layers > 0 && tok_s > 0.0 {
        c.with_experts_on_gpu()
    } else {
        c
    }
}

/// The option the ladder takes: in the levels' order, the first in GPU memory alone with at least `PREFERRED_CTX` of context, else the first with
/// experts in RAM at that context; only then a shorter context (a model held in 4,096 tokens is a poorer run than one level down at 32,768). A dense
/// model with layers in the computer's memory (`Placement::DenseInRam`) comes after all of those, where no level loads without them: the level that
/// keeps the fewest bytes there, since every token reads them all over the link (the lowest level, as a rule; a level that is named is held).
pub(crate) fn choose(options: &[Candidate], max_ctx: usize) -> Option<Candidate> {
    let in_vram = |o: &&Candidate| matches!(o.placement, Some(Placement::Gpu(_) | Placement::Split(_)));
    let held = |o: &Candidate| match o.placement {
        Some(Placement::DenseInRam { bytes, .. }) => Some(bytes),
        _ => None,
    };
    let loads = |o: &&Candidate| o.placement.is_some() && held(o).is_none();
    let roomy = |o: &&Candidate| loads(o) && o.context >= PREFERRED_CTX.min(max_ctx);
    (options.iter().find(|o| in_vram(o) && roomy(o)))
        .or_else(|| options.iter().find(roomy))
        .or_else(|| options.iter().find(in_vram))
        .or_else(|| options.iter().find(loads))
        .or_else(|| options.iter().filter(|o| held(o).is_some()).min_by_key(|o| held(o)))
        .cloned()
}

// ---- the plan that loaded, remembered -----------------------------------------------------------------------------------------------------------------------------------------------------

fn memo_file(root: &std::path::Path, model: &str, level: &str, gpu: &str) -> std::path::PathBuf {
    let slug: String = format!("{}-{level}-{gpu}", crate::cli::short_name(crate::levels::split_tag(model).0))
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '_' })
        .collect();
    root.join("plans").join(format!("{slug}.json"))
}

/// What loaded, kept in `root` (the cache's `plans/`) by model, level and GPU: the plan and what the load took (`LoadPlan::report`), for `fit` to say
/// what a model took here before. A failure to write it is not the run's.
pub fn remember_in(root: &std::path::Path, model: &str, plan: &LoadPlan, weights_loaded: u64, gpu_used: u64) {
    let file = memo_file(root, model, plan.level, &plan.gpu);
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let mut v: serde_json::Value = serde_json::from_str(&plan.report(crate::levels::split_tag(model).0, weights_loaded, gpu_used)).unwrap_or_default();
    // (the runs observed with the plan before are kept: `observe`'s)
    if let Some(seen) = recall_in(root, model, plan.level, &plan.gpu).and_then(|b| b.get("observed").cloned()) {
        v["observed"] = seen;
    }
    let _ = std::fs::write(file, v.to_string());
}

/// The plan that loaded `model` at `level` on `gpu` before (`remember_in`'s), if one did.
pub fn recall_in(root: &std::path::Path, model: &str, level: &str, gpu: &str) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(memo_file(root, model, level, gpu)).ok()?).ok()
}

/// The bytes of a GPU's free memory to plan as already taken, from what the last load of `model` at `level` on `gpu` took beyond its plan (`LoadPlan::report`'s
/// `gpu_used_bytes` over `planned_gpu_used_bytes`): the planner's calibration on this machine, at most 1 GiB (a load that took far more met another program
/// at the same time) and none where the load said nothing of the GPU's memory.
pub fn calibration_in(root: &std::path::Path, model: &str, level: &str, gpu: &str) -> u64 {
    let Some(before) = recall_in(root, model, level, gpu) else { return 0 };
    let loaded = &before["loaded"];
    match (loaded["gpu_used_bytes"].as_u64(), loaded["planned_gpu_used_bytes"].as_u64()) {
        (Some(used), Some(planned)) if used > 0 => used.saturating_sub(planned).min(1 << 30),
        _ => 0,
    }
}

/// A sentence for `fit` on how the plan it made compares with the one that loaded here before.
fn remembered(root: &std::path::Path, model: &str, c: &Candidate) -> Option<String> {
    let lp = c.load.as_ref()?;
    let before = recall_in(root, model, lp.level, lp.gpu.split(", ").next().unwrap_or(""))?;
    let (plan, loaded) = (before.get("plan")?, before.get("loaded")?);
    let (ctx, used) = (plan.get("context")?.as_u64()?, loaded.get("gpu_used_bytes")?.as_u64()?);
    let same = ctx == lp.context as u64 && plan.get("weights_bytes")?.as_u64()? == lp.weights && plan.get("users")?.as_u64()? == lp.users as u64;
    Some(format!(
        "loaded here before at {ctx} tokens of context, the GPU lost {} ({}: {} planned now)",
        gb(used),
        if same { "the same plan" } else { "a different plan now" },
        gb(lp.gpu_total() - lp.reserve)
    ))
}

// ---- the rates measured here, and the runs observed ------------------------------------------------------------------------------------------------------------

/// The rates the probe measured for a GPU (`glyd-rates/1`, in the cache's `rates/`): what a kernel streaming its memory reads, the link from pinned host memory,
/// and the computer's memory read by all its threads, GB/s.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Probed {
    pub stream_gbs: f64,
    pub link_gbs: f64,
    pub ram_gbs: f64,
}

pub const RATES_SCHEMA: &str = "glyd-rates/1";

fn slug(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '_' }).collect()
}

/// The rates of GPU `ordinal` (`name`) on this computer: kept in `root` (`rates/NAME-ORDINAL.json`) from the first time they were measured, else measured now by
/// `measure` (`costs::probe_rates`) and kept. None where they cannot be measured.
pub fn rates_in(root: &std::path::Path, name: &str, ordinal: i32, measure: &dyn Fn() -> Option<Probed>) -> Option<Probed> {
    let file = root.join("rates").join(format!("{}-{ordinal}.json", slug(name)));
    let kept = std::fs::read_to_string(&file)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| Some(Probed { stream_gbs: v["stream_gbs"].as_f64()?, link_gbs: v["link_gbs"].as_f64()?, ram_gbs: v["ram_gbs"].as_f64()? }));
    if kept.is_some() {
        return kept;
    }
    let r = measure().filter(|r| r.stream_gbs > 0.0)?;
    let _ = std::fs::create_dir_all(root.join("rates"));
    let v = serde_json::json!({"schema": RATES_SCHEMA, "gpu": name, "ordinal": ordinal, "stream_gbs": r.stream_gbs, "link_gbs": r.link_gbs, "ram_gbs": r.ram_gbs,
        "measured_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())});
    let _ = std::fs::write(file, v.to_string());
    Some(r)
}

/// The p10, p50 and p90 of `x` (sorted here), where there are three or more; with one or two, their middle in `SPREAD`'s band around it. None where there are none.
fn band_of(mut x: Vec<f64>) -> Option<[f64; 3]> {
    x.retain(|v| v.is_finite() && *v > 0.0);
    x.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f64| {
        let at = f * (x.len() - 1) as f64;
        let (lo, hi) = (at.floor() as usize, at.ceil() as usize);
        x[lo] + (x[hi] - x[lo]) * (at - lo as f64)
    };
    match x.len() {
        0 => None,
        1 | 2 => {
            let m = q(0.5);
            Some([m * SPREAD[0], m, m * SPREAD[2]])
        }
        _ => Some([q(0.1), q(0.5), q(0.9)]),
    }
}

/// The figures a build predicts with, as a kept sample names them (`keep`'s `figures`): a digest of the shipped records and the default figures. A
/// sample's ratio is of a run to the prediction of the build that kept it, so one kept against other figures says nothing of this build's predictions
/// and is not counted (`current`): a release that corrects a class's figures does not have its corrected prediction multiplied by how far the old
/// one was off. (granite-4.2-3b at penguin on an RTX 4080 SUPER: 1.28 against the figures before its runs were among the records.)
pub fn figures_id() -> &'static str {
    static ID: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ID.get_or_init(|| {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update(CALIBRATION);
        h.update(format!("{DEFAULT_CONSTS:?}"));
        h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
    })
}

/// Whether a kept sample was measured against this build's figures.
fn current(sample: &serde_json::Value) -> bool {
    sample["figures"].as_str() == Some(figures_id())
}

/// The runs observed with the plans kept in `root` that pass `keep` (a plan and its samples): their decode samples' ratios to their prediction, and their prompts'.
/// Those kept against this build's figures alone (`current`).
fn ratios_in(root: &std::path::Path, keep: &dyn Fn(&serde_json::Value, &serde_json::Value) -> bool) -> (Vec<f64>, Vec<f64>) {
    let (mut decode, mut prefill) = (Vec::new(), Vec::new());
    for e in std::fs::read_dir(root.join("plans")).into_iter().flatten().flatten() {
        let Some(v) = std::fs::read_to_string(e.path()).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) else { continue };
        for s in v["observed"].as_array().into_iter().flatten().filter(|s| current(s) && keep(&v, s)) {
            decode.extend(s["decode_ratio"].as_f64());
            prefill.extend(s["prefill_ratio"].as_f64());
        }
    }
    (decode, prefill)
}

/// What the runs on the GPU `gpu` reached against their predictions, from every plan that loaded on it here: the decode band (`Device::observed`) and the prompts'
/// median (`Device::observed_prefill`). Runs with a draft model are left out: their tokens a step are not the planner's.
pub fn observed_on(root: &std::path::Path, gpu: &str) -> (Option<[f64; 3]>, Option<f64>) {
    // (nor those of a model whose step the planner has no figure for: how far it ran from its prediction says nothing of another model's)
    let (d, p) = ratios_in(root, &|v, s| {
        v["plan"]["gpu"].as_str() == Some(gpu) && !s["drafted"].as_bool().unwrap_or(false) && !s["unmodelled"].as_bool().unwrap_or(false)
    });
    (band_of(d), band_of(p).map(|b| b[1]))
}

/// The decode band of `model` at `level` on `gpu` from its own runs here (its draft model's included), where it has any.
/// `copied`: the plan's missed experts are copied in (`COPIED_UNMODELLED`); then only the replies kept as such count (`Watch::copied`): a real reply's,
/// not the made-up prompt `first_use` times, which an earlier build kept for such a plan too and which runs at another speed than text does (63.5
/// tokens a second after Nemotron 3.5 Bolt's load at wren on an RTX 4080 SUPER, where its replies to the record's prompts made 24 to 40).
pub fn observed_for(root: &std::path::Path, model: &str, level: &str, gpu: &str, copied: bool) -> Option<([f64; 3], usize)> {
    let v = recall_in(root, model, level, gpu)?;
    let counts = |s: &&serde_json::Value| current(s) && (!copied || s["copied"].as_bool() == Some(true));
    let x: Vec<f64> = v["observed"].as_array()?.iter().filter(counts).filter_map(|s| s["decode_ratio"].as_f64()).collect();
    let n = x.len();
    band_of(x).map(|b| (b, n))
}

/// The rate the runs kept with the plan being watched (`watch_in`) read their prompts at on this GPU, in tokens a second (their median; those measured against
/// this build's figures), where any did (#150): what a server reads a first-token target at until its own prompt passes have run (`Context::prefill_rate`).
pub fn recorded_prefill() -> Option<f64> {
    let file = WATCH.lock().ok()?.as_ref()?.file.clone();
    let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()?;
    let mut x: Vec<f64> = v["observed"].as_array()?.iter().filter(|s| current(s)).filter_map(|s| s["prefill_tok_s"].as_f64()).filter(|r| *r > 0.0).collect();
    if x.is_empty() {
        return None;
    }
    x.sort_by(f64::total_cmp);
    Some(x[x.len() / 2])
}

/// What a run is measured against: the plan's file, its prediction by positions (`speed_at`), its prompts' prediction, and whether a draft model drafts.
struct Watch {
    file: std::path::PathBuf,
    decode: Box<dyn Fn(f64) -> f64 + Send>,
    prefill: Option<f64>,
    drafted: bool,
    /// The model's step is one the planner has no figure for (`Shape::unmodelled`): its runs are kept for its own predictions and are not among the
    /// GPU's (`observed_on`), which other models are predicted with.
    unmodelled: bool,
    /// The plan's missed experts are copied to the GPU as they are read (`COPIED_UNMODELLED`): its speed is its text's (which experts a token reads, and
    /// whether the cache holds them), so `first_use`'s made-up prompt is not timed for it, and its replies are kept marked (`observed_for`).
    copied: bool,
}

static WATCH: std::sync::Mutex<Option<Watch>> = std::sync::Mutex::new(None);

/// The runs that follow are measured against the plan `plan` of `model` (`sh` on `m`, as `fit` predicts it), and kept with it in `root` (`observe`).
pub fn watch_in(root: &std::path::Path, model: &str, plan: &LoadPlan, sh: Shape, m: Machine) {
    if let (Some(w), Ok(mut g)) = (watch_of(root, model, plan, sh, m), WATCH.lock()) {
        *g = Some(w);
    }
}

fn watch_of(root: &std::path::Path, model: &str, plan: &LoadPlan, sh: Shape, m: Machine) -> Option<Watch> {
    let main = m.devices.iter().position(|d| plan.gpu.split(", ").next() == Some(d.name.as_str()))?;
    let in_vram = plan.experts.is_none() && plan.spread.as_ref().is_none_or(|s| s.host_bytes == 0 && s.dense == 0);
    let prefill = if in_vram { prefill_of(&sh, &m.devices[main]) } else { None };
    let lp = plan.clone();
    // (and a plan whose missed experts are copied in, `COPIED_UNMODELLED`: its runs are its own, not what another model on this GPU is predicted with)
    let copied = plan.experts.as_ref().is_some_and(|c| c.copies(Some(m.ram_free)));
    let unmodelled = sh.unmodelled.is_some() || copied;
    Some(Watch {
        file: memo_file(root, model, plan.level, &plan.gpu),
        decode: Box::new(move |positions| speed_at(&sh, &m, main, &lp, positions)),
        prefill,
        drafted: plan.draft > 0,
        unmodelled,
        copied,
    })
}

/// On a model's first load on a GPU (no reply kept with its plan yet: `watch_in`'s), one reply timed right after the load and kept as its first run: a prompt of
/// up to 512 tokens and 33 made. From then on `fit`, `run` and `serve` predict this model on this GPU from what it measured, not from its class's figures.
pub fn first_use(e: &mut dyn crate::conv::Gen, vocab: usize) {
    // (not for a plan whose missed experts are copied in: a made-up prompt's speed is not its text's, `Watch::copied`)
    let file = match WATCH.lock().ok().as_ref().and_then(|g| g.as_ref().filter(|w| !w.copied).map(|w| w.file.clone())) {
        Some(f) => f,
        None => return,
    };
    let seen = std::fs::read_to_string(&file)
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .is_some_and(|v| v["observed"].as_array().is_some_and(|o| !o.is_empty()));
    if !seen {
        if let Some((n, first_s, made, decode_s)) = first_reply(e, vocab) {
            observe(n, first_s, made, decode_s);
        }
    }
}

/// The reply `first_use` times: (prompt tokens, seconds to the first token, tokens made, seconds of the ones after it); None where the engine's context or
/// vocabulary is too small for it, or the reply fails.
fn first_reply(e: &mut dyn crate::conv::Gen, vocab: usize) -> Option<(usize, f64, usize, f64)> {
    let n = 512.min(e.capacity().saturating_sub(64));
    if n < 256 || vocab < 2048 {
        return None;
    }
    // (token ids past the first thousand, which hold the special ones; the reply's tokens are not looked at)
    let prompt: Vec<u32> = (0..n).map(|i| (1000 + (i * 7919) % (vocab - 1100)) as u32).collect();
    let o =
        crate::sched::Reply { params: Default::default(), max_new: 33, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
    let t0 = std::time::Instant::now();
    let (mut first, mut last, mut made) = (None, t0, 0usize);
    e.reply(&prompt, &o, &mut |_| {
        let now = std::time::Instant::now();
        first.get_or_insert(now);
        (last, made) = (now, made + 1);
        true
    })
    .ok()?;
    let f = first?;
    Some((n, (f - t0).as_secs_f64(), made, (last - f).as_secs_f64()))
}

/// The runs kept with a plan: the last of them.
const OBSERVED_KEPT: usize = 32;

/// A reply measured: `prompt` tokens read in `first_s` seconds to the first token, then `made` tokens in all, the ones after the first in `decode_s`. Kept with the
/// plan being watched (`watch_in`), against its prediction at the reply's positions: a decode where 16 tokens or more followed the first, a prompt of 256 tokens or more.
pub fn observe(prompt: usize, first_s: f64, made: usize, decode_s: f64) {
    if let Some(w) = WATCH.lock().ok().as_ref().and_then(|g| g.as_ref()) {
        keep(w, prompt, first_s, made, decode_s);
    }
}

/// `observe` against the plan of `w`.
fn keep(w: &Watch, prompt: usize, first_s: f64, made: usize, decode_s: f64) {
    let mut s = serde_json::json!({"prompt_tokens": prompt, "made": made, "drafted": w.drafted, "figures": figures_id()});
    if w.unmodelled {
        s["unmodelled"] = true.into();
    }
    if w.copied {
        s["copied"] = true.into();
    }
    if made > 16 && decode_s > 0.0 {
        let (rate, positions) = ((made - 1) as f64 / decode_s, prompt as f64 + made as f64 / 2.0);
        let predicted = (w.decode)(positions);
        s["decode_tok_s"] = serde_json::json!(rate);
        s["positions"] = serde_json::json!(positions);
        if predicted > 0.0 {
            s["decode_ratio"] = serde_json::json!(rate / predicted);
        }
    }
    if prompt >= 256 && first_s > 0.0 {
        let rate = prompt as f64 / first_s;
        s["prefill_tok_s"] = serde_json::json!(rate);
        if let Some(p) = w.prefill {
            s["prefill_ratio"] = serde_json::json!(rate / p);
        }
    }
    if s.get("decode_tok_s").is_none() && s.get("prefill_tok_s").is_none() {
        return;
    }
    let Some(mut v) = std::fs::read_to_string(&w.file).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) else { return };
    let mut seen = v["observed"].as_array().cloned().unwrap_or_default();
    seen.push(s);
    let from = seen.len().saturating_sub(OBSERVED_KEPT);
    v["observed"] = serde_json::Value::Array(seen.split_off(from));
    let _ = std::fs::write(&w.file, v.to_string());
}

// ---- the command ------------------------------------------------------------------------------------------------------------------------------------------------------------------------

fn gb(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / GIB)
}

fn where_(p: &Placement, m: &Machine) -> String {
    match p {
        Placement::Cpu => format!("the CPU ({} cores), every weight in RAM", m.cores),
        Placement::Gpu(i) => format!("GPU {i} ({})", m.devices[*i].name),
        Placement::Split(g) => format!("split over GPUs {}", g.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ")),
        Placement::DenseInRam { gpu, layers, bytes } => {
            format!("GPU {gpu} ({}), the last {layers} layers' matrices ({}) in RAM, each copied to the GPU before it runs", m.devices[*gpu].name, gb(*bytes))
        }
        // (copied in, not computed: the share as the two records of a release's reads measured it, `HIT_MEASURED`)
        Placement::ExpertsInRam { cache, hit, copied: true, .. } => {
            let (lo, hi) = (hit.powf(HIT_MEASURED.0 / HIT_EXPONENT), hit.powf(HIT_MEASURED.1 / HIT_EXPONENT));
            format!(
                "experts in RAM, a {} cache on the GPU (about {:.0}% to {:.0}% of expert reads), the rest copied to the GPU as they are read (the CPU computes none of them here)",
                gb(*cache),
                lo * 100.0,
                hi * 100.0
            )
        }
        Placement::ExpertsInRam { cache, hit, disk: 0, .. } => {
            format!("experts in RAM, a {} cache on the GPU (~{:.0}% of expert reads), the CPU computes the rest", gb(*cache), hit * 100.0)
        }
        Placement::ExpertsInRam { cache, hit, disk, .. } => format!(
            "experts in RAM and {} on the disk, a {} cache on the GPU (~{:.0}% of expert reads), the CPU computes the rest",
            gb(*disk),
            gb(*cache),
            hit * 100.0
        ),
    }
}

/// What `planned`'s note of a pack given by its own name says after the name (`text` writes that note first, under the model's line).
const PACK_NOTE: &str = "is a pack at the";

/// The plan as the terminal shows it.
pub fn text(model: &str, sh: &Shape, m: &Machine, p: &Plan) -> String {
    let mut s = String::new();
    // (its tables read by rows apart: a token reads a few rows of each)
    let tables = if sh.tables > 0.0 { format!(" ({:.1}B of them tables a token reads a few rows of)", sh.tables / 1e9) } else { String::new() };
    let kind = if sh.is_moe() {
        format!("MoE, {:.1}B parameters{tables}, {:.1}B active", sh.params() / 1e9, sh.active() / 1e9)
    } else {
        format!("dense, {:.1}B parameters{tables}", sh.params() / 1e9)
    };
    s += &format!("{model}: {} ({kind}; up to {} tokens of context)\n", sh.arch, sh.max_ctx);
    // (a pack given by its own name: said first, `planned`'s note of it)
    if let Some(n) = p.notes.iter().find(|n| n.contains(PACK_NOTE)) {
        s += &format!("{n}\n");
    }
    for (i, d) in m.devices.iter().enumerate() {
        let measured = d.stream.map_or(String::new(), |m| format!(" ({m:.0} measured here)"));
        s += &format!("GPU {i}: {} · {} free of {} · {:.0} GB/s{measured}\n", d.name, gb(d.free), gb(d.total), d.bandwidth);
    }
    s += &format!("RAM: {} free · {} cores · backend: {}\n", gb(m.ram_free), m.cores, p.backend);
    match &p.chosen {
        Some(c) => {
            let speed = match c.unmodelled {
                Some(_) => "no speed estimate".to_string(),
                None => format!(
                    "~{:.0} tokens/s ({:.0}-{:.0}){}",
                    c.tok_s,
                    c.range.0,
                    c.range.1,
                    c.prefill.map_or(String::new(), |p| format!(" · prompts ~{p:.0} tokens/s"))
                ),
            };
            s +=
                &format!("Plan: {} ({:.1} bits) · {} · {} tokens of context · {speed}\n", c.level, c.bits, where_(c.placement.as_ref().unwrap(), m), c.context);
            if let Some(l) = &c.load {
                s += &format!("  {}\n", l.text());
            }
            // (the CPU backend's: what it holds of the computer's memory, and no speed)
            if c.placement == Some(Placement::Cpu) {
                if let Ok(f) = cpu_fit(sh, m.ram_free, Some(c.context), c.context) {
                    s += &format!("  {}: {} left of {} free\n", f.text(), gb(m.ram_free.saturating_sub(f.need() - f.margin)), gb(m.ram_free));
                }
            }
            match c.unmodelled {
                Some(why) if why == CPU_UNMODELLED => s += &format!("  speeds: {why}\n"),
                Some(why) if why == COPIED_UNMODELLED => {
                    s += &format!("  speeds: no estimate: {why}; once `glyd run` has made a reply here at this level, what it measured\n")
                }
                Some(why) => s += &format!("  speeds: no estimate: {why}; once it has run here at this level, what it measured\n"),
                None => s += &format!("  speeds: {}\n", c.basis),
            }
        }
        None => s += "Plan: none fits\n",
    }
    for o in &p.options {
        let mark = if p.chosen.as_ref().is_some_and(|c| c.level == o.level) { "  <- chosen" } else { "" };
        match &o.why {
            Some(w) => s += &format!("  {:<12} {:>9}  does not fit: {w}\n", o.level, gb(o.weights)),
            None => {
                let speed = if o.unmodelled.is_some() { " no estimate".to_string() } else { format!("~{:>4.0} tok/s", o.tok_s) };
                s += &format!("  {:<12} {:>9}  {:>7} ctx  {speed}  {}{mark}\n", o.level, gb(o.weights), o.context, where_(o.placement.as_ref().unwrap(), m))
            }
        }
    }
    for n in p.notes.iter().filter(|n| !n.contains(PACK_NOTE)) {
        s += &format!("note: {n}\n");
    }
    if m.devices.is_empty() {
        s += &format!("({CPU_SPEED_WORDS})\n");
        return s;
    }
    s += &format!(
        "(decode speeds are predictions for one user at about 1,000 positions: the GPU's memory rate {}, each class's floor a step and shares of that rate; prompts' a share of it too)\n",
        if m.devices.iter().any(|d| d.stream.is_some()) { "as measured here" } else { "by the maker's figure" },
    );
    s
}

/// `glyd-engine fit MODEL[:LEVEL] [--machine NAME|FILE] [--context N] [--users N]`: the plan, before anything is downloaded.
/// It runs `run`'s checks from the same table (src/support.rs): the model's family and the levels it runs at, its context
/// limits, and the machine's GPU, driver and CPU architecture. Exit 0 with a plan `run` would load; 3 where `run` would refuse
/// (the reason on stderr, after the plan where there is one); 1 where it could not be told.
pub fn fit_cmd(a: &crate::args::Args) -> i32 {
    match fit(a) {
        Ok(()) => 0,
        Err(r) => {
            crate::ui::Ui::new().refuse(&r);
            r.code
        }
    }
}

/// What the loaders' sizing is given of a machine: its main GPU's number, that GPU as a target, the GPUs the dynamic route uses (Ampere or newer) and whether they reach
/// each other directly (the driver's word for this computer's GPUs asked, else the machine's own: `Machine::peer`).
#[allow(clippy::type_complexity)]
pub(crate) fn sizing_inputs(machine: &Machine, probed: bool) -> Option<(usize, Target, Vec<Target>, Box<dyn Fn(&[i32]) -> bool>)> {
    let main = (0..machine.devices.len()).min_by_key(|&i| (std::cmp::Reverse(machine.devices[i].free), i))?;
    let target = Target::of(&machine.devices[main], main as i32, Some(machine.ram_free));
    let devs: Vec<Target> =
        machine.devices.iter().enumerate().filter(|(_, d)| d.cc.0 >= 8).map(|(i, d)| Target::of(d, i as i32, Some(machine.ram_free))).collect();
    let linked = machine.peer;
    Some((main, target, devs, Box::new(move |g: &[i32]| if probed { crate::dynamic::tp::reach(g) } else { linked })))
}

/// Each level's plan `run` would load for MODEL on `machine`, or the reason it would not (the same functions: `sizing::size`), in the family's order of
/// levels: None where no level of this family is sized by its loader yet, or the machine has no GPU. `probed`: the machine is this computer (its GPUs'
/// reach of each other is asked of the driver), else a datacenter machine's is taken as NVLink's.
#[allow(clippy::too_many_arguments)]
pub(crate) fn exact_options(
    a: &crate::args::Args,
    model: &str,
    config: &ModelConfig,
    level: Option<&'static str>,
    fam: &'static crate::support::Support,
    sh: &Shape,
    machine: &Machine,
    users: usize,
    probed: bool,
    positions: f64,
) -> Option<(Vec<Candidate>, Vec<crate::ui::Refusal>)> {
    let (main, target, devs, reach) = sizing_inputs(machine, probed)?;
    let tries: Vec<&'static str> = match level {
        Some(l) => vec![l],
        None => fam.levels_now(model),
    };
    let (mut refusals, mut options, mut sized) = (Vec::new(), Vec::new(), false);
    for l in tries {
        match sizing::size(a, model, config, l, &devs, &target, &reach, users) {
            Ok(Some(lp)) => {
                sized = true;
                // (a level the model is not had at sizes as the one it is: a local release asked for at hummingbird is its own penguin, listed once)
                let c = candidate_of(lp, sh, machine, main, positions);
                if !options.iter().any(|o: &Candidate| o.level == c.level) {
                    options.push(c);
                }
            }
            Ok(None) => {}
            Err(r) => {
                sized = true;
                options.push(Candidate { level: l, why: Some(r.what.clone()), ..Candidate::speeds(0.0, &machine.devices[main], None) });
                refusals.push(r);
            }
        }
    }
    sized.then_some((options, refusals))
}

/// What `fit` and `run` say of the release MODEL (its config.json parsed once) before anything is asked of a machine: the row of the support table that runs
/// it, and the levels `fit` lists of it, in its order (each it tries, `Support::levels_now`, as `exact_options` lists them: once each level the release
/// loads as), each Ok where it runs wherever a machine holds it (how much memory it takes, at what context and on which machine, `fit` says), else the
/// refusal `fit` prints for that level on every machine and `run` gives, in their words (`sizing::release_at`; a shape the planner does not read is
/// refused at every level, as `fit` refuses it whole). Err: the refusal of a model no row runs. `glyd-engine intake`'s verdict.
#[allow(clippy::type_complexity)]
pub fn release_levels(
    model: &str,
    config: &ModelConfig,
) -> Result<(&'static crate::support::Support, Vec<(&'static str, Result<(), crate::ui::Refusal>)>), crate::ui::Refusal> {
    use crate::ui::Refusal;
    let name = crate::cli::short_name(model);
    let fam = crate::support::row(crate::support::family_in(config, &name)?);
    if fam.levels_now(model).is_empty() {
        crate::support::check_in(config, model, &name, "penguin")?;
    }
    let a = crate::args::Args::from(["fit".to_string(), model.to_string()]);
    let whole = Shape::from_model(config).map(drop);
    let mut verdicts: Vec<(&'static str, Result<(), Refusal>)> = Vec::new();
    for l in fam.levels_now(model) {
        let shape = whole.clone().map_err(|e| Refusal::unsupported(format!("{name}: {e}"), ""));
        match shape.and_then(|()| sizing::release_at(&a, model, config, l)) {
            Ok(Some(at)) if !verdicts.iter().any(|v| v.0 == at) => verdicts.push((at, Ok(()))),
            Ok(_) => {}
            Err(r) => verdicts.push((l, Err(r))),
        }
    }
    Ok((fam, verdicts))
}

/// A model's shape: its config's (parsed once), with its own tensors where its headers can be had (before any download, by ranges), else config.json's estimate
/// scaled to the index's total. `fit` and `run`'s degrade gate both price the ladder's steps on it.
pub fn shape_of(model: &str, config: &ModelConfig) -> Result<Shape, String> {
    let sh = Shape::from_model(config)?;
    // (a pack given by its own name: its files are not its parameters at 16 bits, neither its tensors' sizes nor their sum. The shape is its config's,
    // scaled to the weights its glyd.json says the packs hold and the tensors kept beside them, where the directory is here)
    if pack_level(model).is_some() {
        return Ok(match pack_total(model) {
            Some(total) => sh.scaled_to(total),
            None => sh,
        });
    }
    // (a hummingbird directory's routed experts are files of their own, which its table does not list: counted from its records)
    let hb = crate::hb_pack::HbDir::open(std::path::Path::new(levels::split_tag(model).0)).ok().flatten();
    Ok(match crate::sizes::Table::find(model) {
        Some(t) => {
            let sh = sh.with_table(&t).with_tables(&t, &crate::dynamic::tables::ngram_names(config));
            match &hb {
                Some(hb) => sh.with_hb_experts(hb),
                None => sh,
            }
        }
        None => match index_total(model) {
            Some(total) => sh.scaled_to(total),
            None => sh,
        },
    })
}

/// Why a decode step of the model of `config` is not what the planner's figures predict (`Shape::unmodelled`), where it is not: an attention with a
/// DASH router (Unlimited OCR's second release). The prediction is a step's bytes read over the GPU's rate and a floor a layer, fitted on dense models
/// and on experts held in the computer's memory. This model's step is mostly neither: on an RTX 4080 SUPER, of the GPU's time of a decode step of the
/// release at kestrel, the router's picks of the blocks to read were 37% (a time that grows with the blocks, so with the positions), its experts 22%
/// and its attention 15%, every pass run kernel by kernel (no pass replayed as a graph); the step took 2.3 ms at 213 positions and 2.8 ms at 2,250,
/// where the figures gave 1.3 ms, and with the GPU's band from other models' runs `fit` said 827 tokens a second where 433 were measured.
pub fn unmodelled_of(config: &ModelConfig) -> Option<&'static str> {
    unmodelled_in(&crate::runtime::describe::describe_config(config).ok()?)
}

/// `unmodelled_of` of a model's description (`fit` has it already).
fn unmodelled_in(d: &crate::runtime::describe::Described) -> Option<&'static str> {
    use crate::runtime::kinds::{Body, IndexForm, Mixer};
    let dash = |b: &crate::runtime::kinds::Block| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, IndexForm::Dash(_))));
    d.desc.blocks.iter().any(dash).then_some(DASH_UNMODELLED)
}

/// `unmodelled_of`'s reason for an attention with a DASH router.
pub const DASH_UNMODELLED: &str = "its sparse attention's router picks the blocks it reads at every step, a time the planner has no measured figure for";

/// What `fit` works out of its arguments: the model, the machine, the plan, and the refusal `run` would give (its reason, after the plan is printed).
pub struct Planned {
    pub model: String,
    pub name: String,
    pub family: &'static crate::support::Support,
    pub shape: Shape,
    pub machine: Machine,
    pub plan: Plan,
    pub refusal: Option<crate::ui::Refusal>,
    /// The degrade ladder from the level asked for (the family's first where none is): None where no level of the family is sized by its loader.
    pub ladder: Option<Ladder>,
    /// The positions the decode predictions are for (`Ask::positions`).
    pub positions: f64,
    /// The level of the pack MODEL is, where it is one given by its own name (`pack_level`): the plan is of that level alone.
    pub packed: Option<&'static str>,
    /// The computer's memory the plans keep for the system (`margin_of` the machine's memory in all, or `--host-margin`).
    pub margin: u64,
    /// The model was recognised from its files, no builder taking its type (`runtime::generic`): no level of it is called lossless.
    pub recognised: bool,
}

// ---- a release given by its files ------------------------------------------------------------------------------------------------------------------------------------------

/// A release given to the planner by its files rather than looked for on this computer or the Hub: its name as `fit` takes it (ORG/NAME), its config.json,
/// and its tensors where they are had (its files' headers, `sizes::Table`; else the plan is the config's estimate), with a machine described in JSON for
/// `--machine` (`Machine::from_json`; else the flag's preset or file). The guide's calculator plans so (src/calculator.rs), in WebAssembly, where nothing
/// can be read: while one is given on a thread (`GivenFor`), every plan made there reads these, takes the release as not on this computer, and asks
/// nothing of the network.
#[derive(Clone, Debug, Default)]
pub struct Given {
    pub model: String,
    pub config: String,
    pub table: Option<crate::sizes::Table>,
    pub machine: Option<String>,
}

std::thread_local! {
    static GIVEN: std::cell::RefCell<Option<std::rc::Rc<Given>>> = const { std::cell::RefCell::new(None) };
}

/// The release given on this thread, until this is dropped (the one before it then).
pub struct GivenFor(Option<std::rc::Rc<Given>>);

impl GivenFor {
    pub fn new(g: Given) -> GivenFor {
        GivenFor(GIVEN.with(|c| c.replace(Some(std::rc::Rc::new(g)))))
    }
}

impl Drop for GivenFor {
    fn drop(&mut self) {
        GIVEN.with(|c| *c.borrow_mut() = self.0.take());
    }
}

std::thread_local! {
    static GIVEN_NAME: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Says that the model of this thread's command was given as `given` (a GGUF file or repo, `REPO:Q4_K_M`, or a quantized checkpoint) before
/// `gguf::resolve_args` or `quantized::resolve_args` put a folder of the cache in its place: `fit` names the model by `given`, not by that folder.
pub(crate) fn note_given_name(given: &str) {
    GIVEN_NAME.with(|g| *g.borrow_mut() = Some(given.to_string()));
}

/// The folders of the cache that stand for a model given otherwise (a GGUF file or repo, `REPO:Q4_K_M`, a quantized checkpoint), each beside the name it
/// was given by (a level's tag in both where one was given): what `serve` names the model by, and Ollama's names are made from the folder (its `gguf-source.json`).
static STANDS_FOR: std::sync::Mutex<Vec<(String, String)>> = std::sync::Mutex::new(Vec::new());

/// Says that the folder `folder` stands for the model given as `given` (`gguf::resolve_args`, `quantized::resolve_args`, for every command).
pub(crate) fn note_folder(folder: &str, given: &str) {
    if let Ok(mut s) = STANDS_FOR.lock() {
        s.retain(|(f, _)| f != folder);
        s.push((folder.to_string(), given.to_string()));
    }
}

/// The name the model of the folder `name` was given by (`note_folder`), where `name` is such a folder; else None.
pub(crate) fn given_for(name: &str) -> Option<String> {
    STANDS_FOR.lock().ok()?.iter().find(|(f, _)| f == name).map(|(_, g)| g.clone())
}

/// The folder that stands for the model given as `name` (`note_folder`), where it was given so; else None.
pub(crate) fn folder_for(name: &str) -> Option<String> {
    STANDS_FOR.lock().ok()?.iter().find(|(_, g)| g == name).map(|(f, _)| f.clone())
}

/// What `fit` calls MODEL: the name it was given where a folder of the cache stands for it (its level's tag aside), else MODEL.
fn shown_name(model: &str) -> String {
    GIVEN_NAME.with(|g| g.borrow().as_deref().map(|n| levels::split_tag(n).0.to_string())).unwrap_or_else(|| model.to_string())
}

/// The release given on this thread (`GivenFor`): where `model` names it (its level's tag aside), else with None whichever it is.
pub(crate) fn given_release(model: Option<&str>) -> Option<std::rc::Rc<Given>> {
    GIVEN.with(|c| c.borrow().clone()).filter(|g| model.is_none_or(|m| levels::split_tag(m).0 == g.model))
}

/// The layout of the pack MODEL is, where it is one given by its own name: a glyd-v7 directory (its glyd.json's level), a lossless glyd-v4 one, a
/// repository whose snapshot in the cache is either, or a `glyd/NAME-LEVEL` repository by its name where it is not here yet (`levels::repo_level`).
/// None for a release. `run` takes a pack at its own level (`cli::level_dir`); `fit` planned every level of one as if it were a release.
pub(crate) fn pack_level(model: &str) -> Option<crate::weights::Layout> {
    if given_release(Some(model)).is_some() {
        return levels::repo_level(model);
    }
    let given = std::path::Path::new(model);
    let dir = if given.join("config.json").exists() { Some(given.to_path_buf()) } else { glyd_gpu::save::Source::find(model).ok().map(|s| s.dir) };
    dir.and_then(|d| match crate::weights::v7_manifest(&d) {
        Ok(Some((layout, _))) => Some(layout),
        _ => crate::weights::lossless_manifest(&d).ok().flatten().map(|_| crate::weights::Layout::Tiered),
    })
    .or_else(|| levels::repo_level(model))
}

/// The words for the keys and values' format, the plan's (`LoadPlan::kv_format`: `fit`'s JSON) and the loaded engine's (`/v1/glyd/info`'s `precision.kv`):
/// "12-bit" where the executor holds them in its lossless 12-bit pages, else "bf16".
pub fn kv_format_of(twelve: bool) -> &'static str {
    if twelve {
        "12-bit"
    } else {
        "bf16"
    }
}

/// Whether the plan of `a` for a model of shape `sh` may hold its keys and values in the executor's 12-bit lossless pages: a server's where GLYD_KV=lossless asks for
/// them (`sizing::twelve_pages`), and its attention kinds have rings the pages take (`Shape::kv12_rings`: heads of 128, 256 or 512 channels, latents; heads of 64
/// and the compressed attention's entries stay bf16), whatever its family; the loaders that take them make the model's tables (src/cli.rs `twelve_bit_pages`).
fn takes_twelve(a: &crate::args::Args, sh: &Shape) -> bool {
    sizing::twelve_pages(a) && !sh.kv12_rings.is_empty()
}

pub fn planned(a: &crate::args::Args) -> Result<Planned, crate::ui::Refusal> {
    use crate::ui::Refusal;
    let given = a.need(1, "MODEL").map_err(|e| Refusal::new(e.msg, "glyd-engine fit MODEL[:LEVEL]"))?;
    let (model, layout) = levels::parse(given, a.has("lossy")).map_err(|e| Refusal::new(e.what, e.fix))?;
    let tagged = levels::split_tag(given).1.is_some() || a.has("lossy");
    // (a pack given by its own name, a glyd-v7 directory or a `glyd/NAME-LEVEL` repository: its level is its own and the plan is of that level alone,
    // as `run` loads it; another level asked of it is refused in run's words)
    let packed = pack_level(model);
    let layout = match packed {
        Some(_) => crate::cli::v7_level(model, packed, tagged.then(|| layout.unwrap_or(crate::weights::Layout::Tiered)))?,
        None => layout,
    };
    let level = (tagged || packed.is_some()).then(|| layout.map_or("penguin", levels::name_of));
    let described = given_release(None).and_then(|g| g.machine.clone());
    let machine = match a.flag("machine") {
        // (the CPU backend asked for: this computer's memory and cores, no GPU looked at)
        None if device_asked(a)? == Some(RunsOn::Cpu) => Machine::cpu_only(),
        None => Machine::probe(),
        Some(n) if described.is_some() => Machine::from_json(described.as_deref().unwrap_or_default()).map_err(|e| Refusal::new(format!("{n}: {e}"), ""))?,
        Some(n) => match Machine::preset(n) {
            Some(m) => m,
            None => Machine::from_json(&std::fs::read_to_string(n).map_err(|e| {
                Refusal::new(format!("--machine {n}: not a preset and not a file: {e}"), format!("The presets: {}", Machine::PRESETS.join(", ")))
            })?)
            .map_err(|e| Refusal::new(format!("{n}: {e}"), ""))?,
        },
    };
    // (--device cpu: the CPU backend's plan, the machine's GPUs set aside, as `run --device cpu` loads it)
    let machine = if device_asked(a)? == Some(RunsOn::Cpu) { Machine { devices: Vec::new(), ..machine } } else { machine };
    // (the margin of the machine planned for, for every plan made here: `--host-margin`, else by its memory in all)
    let margin_for = MarginFor::machine(&machine, a)?;
    let margin = host_margin();
    let name = crate::cli::short_name(model);
    // (config.json parsed once, every plan below sized from that one parse; with its files' tensors where no builder takes it, `runtime::generic`)
    let text = crate::cli::config_text(model)?;
    let config = crate::support::parsed(&text, &name)?;
    let config = crate::cli::with_files_found(&text, std::sync::Arc::new(config), model).as_ref().clone();
    // the family as run treats it: a level it does not run at is refused in run's words
    let fam = match level {
        Some(l) => crate::support::check_in(&config, model, &name, l)?,
        None => crate::support::row(crate::support::family_in(&config, &name)?),
    };
    if fam.levels_now(model).is_empty() {
        crate::support::check_in(&config, model, &name, "penguin")?;
    }
    let sh = shape_of(model, &config).map_err(|e| Refusal::unsupported(format!("{name}: {e}"), ""))?;
    let mut sh = if takes_twelve(a, &sh) { sh.in_twelve() } else { sh };
    // (a model a lowering runs only within the positions where its indexers keep every key, `dynamic::lower::whole_within`: its longest context here
    // is those positions, a longer one is refused below in the words of any context past a model's, and the plan says why)
    let described = crate::runtime::describe::describe_config(&config).ok();
    sh.unmodelled = described.as_ref().and_then(unmodelled_in);
    let whole = described.as_ref().and_then(crate::dynamic::lower::whole_within);
    if let Some(most) = whole {
        sh.max_ctx = sh.max_ctx.min(most);
    }
    let context: Option<usize> = a.flag("context").map(|c| c.parse()).transpose().map_err(|_| Refusal::new("--context takes a number", "--context 8192"))?;
    crate::support::context_check(&name, fam, sh.max_ctx, context)?;
    let users: usize = a.num("users", 1usize)?;
    let positions = crate::tune!("GLYD_FIT_POSITIONS").and_then(|v| v.parse().ok()).unwrap_or(0);
    let ask = Ask { level, context, users, family: Some(fam), qat: levels::is_qat(model), positions };
    let mut p = plan(&sh, &machine, ask);
    // (a model no builder takes, recognised from its files: said first among the notes)
    if config.recognised() {
        p.notes.insert(0, format!("{name}: {}", crate::runtime::generic::LABEL));
    }
    if let Some(most) = whole {
        // (why not further: its readers norm its indexer's keys at two epsilons past there)
        p.notes.push(format!(
            "{name} runs up to {most} tokens of context in this release: its indexers keep every key that far, and past it the family's readers norm \
             their keys at two epsilons and pick apart"
        ));
    }
    let mut refusal = None;
    // where run's own sizing covers the family: the plan `run` would load at each level, or the refusal it would give (the same functions: `sizing::size`)
    let probed = a.flag("machine").is_none();
    if let Some((options, refusals)) = exact_options(a, model, &config, level, fam, &sh, &machine, users, probed, ask.positions()) {
        let max_ctx = context.unwrap_or(fam.default_ctx.unwrap_or(TARGET_CTX).min(sh.max_ctx)).min(fam.max_ctx.unwrap_or(usize::MAX));
        p.chosen = choose(&options, max_ctx);
        p.options = options;
        p.notes.retain(|n| !n.starts_with("nothing fits"));
        if p.chosen.is_none() {
            p.notes.push("nothing fits this machine: a smaller model, or more memory (or other machines: glyd cluster, ROADMAP M4)".into());
            // (what `run` says of the level it would take: the first one asked, else the lossless one)
            refusal = refusals.into_iter().next();
        }
    }
    // (what this model's own runs here reached at a level, where it ran before: its options' speeds and bands)
    let mut ran: Vec<&'static str> = Vec::new();
    if probed {
        if let Some(d) = machine.devices.iter().max_by_key(|d| d.free) {
            ran = measured_here(&crate::store::cache_root(), model, &d.name, &mut p);
        }
    }
    // (a model whose step the planner has no figure for: no speed at a level it has not run at here, `Shape::unmodelled`)
    if let Some(why) = sh.unmodelled {
        for o in p.options.iter_mut().chain(p.chosen.as_mut()).filter(|o| !ran.contains(&o.level)) {
            o.unmodelled = Some(why);
        }
    }
    // (and a level whose experts are copied in, not computed by the CPU: no speed until it has run here, `COPIED_UNMODELLED`)
    for o in p.options.iter_mut().chain(p.chosen.as_mut()).filter(|o| !ran.contains(&o.level) && o.unmodelled.is_none()) {
        if matches!(o.placement, Some(Placement::ExpertsInRam { copied: true, .. })) {
            o.unmodelled = Some(COPIED_UNMODELLED);
        }
    }
    // (the machine's refusal first: `run` checks the GPU before it sizes anything)
    let refusal = crate::support::machine(&machine).or(refusal).or_else(|| {
        p.chosen.is_none().then(|| {
            // (the CPU backend's one level: why it does not fit, in the words `run` gives, `cli::load_cpu`)
            let cpu = machine.devices.is_empty().then(|| p.options.iter().find(|o| o.level == CPU_LEVEL).and_then(|o| o.why.clone())).flatten();
            match cpu {
                Some(why) => cpu_refusal(&name, &why),
                None => Refusal::unsupported(
                    format!("{name} does not fit this machine at any level {} runs", fam.name),
                    "A smaller model, more memory, or less context: --context 4096",
                ),
            }
        })
    });
    // the ladder from the level asked for, as `run` takes it: the steps printed with their costs, and the plan it loads (what `fit` shows first of all)
    // (no level named: from the level the planner chose, which is the one `run`, `serve` and `prepare` take without asking, `cli::load_level`; the
    // ladder from the family's first level printed "a lower level: asks first" for a step those commands take unasked)
    let levels_now = fam.levels_now(model);
    let chosen = p.chosen.as_ref().and_then(|c| levels_now.iter().copied().find(|l| *l == c.level));
    let asked = level.or(chosen).or_else(|| levels_now.first().copied());
    let ladder = asked.and_then(|asked| {
        let (_, target, devs, reach) = sizing_inputs(&machine, probed)?;
        let want = context.unwrap_or_else(|| fam.default_ctx.unwrap_or(LOSSY_CTX).min(sh.max_ctx));
        let size = |l: &'static str, ctx: usize| {
            let q = if ctx == want { a.clone() } else { a.with(&["context", "ctx"], ctx.to_string()) };
            sizing::size(&q, model, &config, l, &devs, &target, &*reach, users)
        };
        let lad = ladder(&sh, &machine, fam, model, asked, level.is_some(), want, &size);
        (lad.plan.is_some() || lad.refusal.is_some()).then_some(lad)
    });
    // (a context named that no level holds where a shorter one loads: the ladder's plan is the plan, its level's line with it, as `run --yes` and `serve`
    // load it (the shorter context is a step they take unasked) and as `fit` plans without --context; the ladder's first step says the context is shorter.
    // A named context is the longest the plan holds; only one past the model's own limit is refused)
    let mut refusal = refusal;
    if context.is_some() && p.chosen.is_none() && crate::support::machine(&machine).is_none() {
        if let (Some(lp), Some((main, ..))) = (ladder.as_ref().and_then(|l| l.plan.clone()), sizing_inputs(&machine, probed)) {
            let c = candidate_of(lp, &sh, &machine, main, ask.positions());
            match p.options.iter_mut().find(|o| o.level == c.level) {
                Some(o) => *o = c.clone(),
                None => p.options.push(c.clone()),
            }
            p.chosen = Some(c);
            p.notes.retain(|n| !n.starts_with("nothing fits"));
            refusal = None;
        }
    }
    let packed = packed.and(level);
    if let Some(l) = packed {
        p.notes.insert(0, format!("{model} {PACK_NOTE} {l} level: this is the plan of that level alone, the one `glyd run {model}` loads"));
    }
    drop(margin_for);
    let recognised = config.recognised();
    Ok(Planned {
        model: model.to_string(),
        name,
        family: fam,
        shape: sh,
        machine,
        plan: p,
        refusal,
        ladder,
        positions: ask.positions(),
        packed,
        margin,
        recognised,
    })
}

/// The levels of `p` that `model` has run at on the GPU `gpu`, by the replies kept in `root`: each one's speed and band are what those replies reached,
/// and its basis says "measured", with how many. No other level's does: a level the model has not run at here is predicted, whatever other models
/// ran on the GPU (`Device::basis`).
fn measured_here(root: &std::path::Path, model: &str, gpu: &str, p: &mut Plan) -> Vec<&'static str> {
    let mut ran = Vec::new();
    for o in p.options.iter_mut().chain(p.chosen.as_mut()) {
        let copied = matches!(o.placement, Some(Placement::ExpertsInRam { copied: true, .. }));
        if let Some((b, n)) = observed_for(root, model, o.level, gpu, copied) {
            (o.tok_s, o.range) = (o.prior * b[1], (o.prior * b[0], o.prior * b[2]));
            o.basis = format!("measured: {n} replies of this model at this level on this GPU");
            ran.push(o.level);
        }
    }
    ran
}

/// What a level that loads with weights in the computer's memory takes of it and leaves: the bytes it keeps there (experts, and dense layers where
/// it keeps those), the server's own besides (`host_own`), and what is then left of the machine's free memory. None for a level that keeps nothing
/// there, or does not load.
pub fn host_left(o: &Candidate, m: &Machine, _margin: u64) -> Option<(u64, u64, u64)> {
    let load = o.load.as_ref().filter(|_| o.why.is_none())?;
    // (the experts there; a dense model's layers there, `Spread::dense_only`)
    let held = load.ram_bytes() + load.spread.as_ref().filter(|s| s.dense_only()).map_or(0, |s| s.dense_bytes);
    (held > 0).then(|| (held, host_own(held), m.ram_free.saturating_sub(held + host_own(held))))
}

/// `fit`'s lines for the computer's memory: for each level that loads from it, what it holds there, what is left, and how much of that is over the
/// margin kept for the system (with the flag that sets the margin).
pub fn host_text(p: &Plan, m: &Machine, margin: u64) -> String {
    let lines: Vec<String> = p
        .options
        .iter()
        .filter_map(|o| {
            let (held, own, left) = host_left(o, m, margin)?;
            Some(format!(
                "  {:<12} {} of {} and {} the server's own: {} left of {} free, {} over the margin\n",
                o.level,
                gb(held),
                if matches!(o.placement, Some(Placement::DenseInRam { .. })) { "dense layers" } else { "experts" },
                gb(own),
                gb(left),
                gb(m.ram_free),
                gb(left.saturating_sub(margin))
            ))
        })
        .collect();
    if lines.is_empty() {
        return String::new();
    }
    format!(
        "The computer's memory ({} in all, {} free; {} kept for the system and other programs: --host-margin GIB sets it):\n{}",
        gb(m.ram_total),
        gb(m.ram_free),
        gb(margin),
        lines.concat()
    )
}

/// What one GPU of a machine holds of a plan (`placement_of`): nothing, the whole model, a slice of every layer (every layer across the GPUs), or stages of
/// layers (each `[first, end)`), with the embedding where it holds the first stage and the head where it holds the last; and its bytes of the plan (its
/// weights and its share of the sequences' bytes) where the plan counts them a GPU.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuPart {
    pub gpu: usize,
    pub holds: Holds,
    pub bytes: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Holds {
    Nothing,
    Whole,
    /// A slice of the rows of every large matrix: one of `n`.
    Slice {
        n: usize,
    },
    /// Stages: each one's layers `[first, end)`, whether it holds the embedding (the first stage) and the head (the last).
    Stages {
        layers: Vec<(usize, usize)>,
        embedding: bool,
        head: bool,
    },
}

/// Where the plan `lp` puts the model on the GPUs of `m` (#194: one placement over the GPUs and the computer's memory), each GPU's part in the machine's order:
/// a spread's stages or slices (`Spread`), else the whole model on the GPU the planner sized it for (`sized_for`), the others nothing. A machine's GPU is its
/// index, as a plan's devices name them.
pub fn placement_of(lp: &LoadPlan, sized_for: Option<&Placement>, m: &Machine, nl: usize) -> Vec<GpuPart> {
    let n = m.devices.len();
    let mut parts: Vec<GpuPart> = (0..n).map(|gpu| GpuPart { gpu, holds: Holds::Nothing, bytes: None }).collect();
    let Some(sp) = &lp.spread else {
        if let Some(p) = parts.get_mut(lp.first_gpu(sized_for) as usize) {
            (p.holds, p.bytes) = (Holds::Whole, Some(lp.weights_on_gpu() + lp.kv));
        }
        return parts;
    };
    // (stage k's layers: from its cut to the next, the last to the model's `nl`)
    let layers_of = |k: usize| -> (usize, usize) { (if k == 0 { 0 } else { sp.cuts[k - 1] }, sp.cuts.get(k).copied().unwrap_or(nl)) };
    for (k, &d) in sp.devices.iter().enumerate() {
        let Some(p) = parts.get_mut(d as usize) else { continue };
        let bytes = sp.stage_bytes.get(k).copied();
        p.bytes = match (p.bytes, bytes) {
            (Some(a), Some(b)) => Some(a + b),
            (_, b) => b,
        };
        let last = k + 1 == sp.devices.len();
        p.holds = match std::mem::replace(&mut p.holds, Holds::Nothing) {
            _ if sp.across => Holds::Slice { n: sp.devices.len() },
            _ if sp.devices.len() == 1 => Holds::Whole,
            // (a GPU named for two stages holds both)
            Holds::Stages { mut layers, embedding, head } => {
                layers.push(layers_of(k));
                Holds::Stages { layers, embedding: embedding || k == 0, head: head || last }
            }
            _ => Holds::Stages { layers: vec![layers_of(k)], embedding: k == 0, head: last },
        };
    }
    parts
}

/// `fit`'s lines for where the chosen plan puts the model on a machine of several GPUs (`placement_of`): each GPU's part and bytes, how its stages or slices
/// meet (over the GPUs' direct links, or through the computer's memory), and what the computer's memory holds of the model. Empty on a machine of one GPU (the
/// plan's own line says it) or where no plan of the loader's was chosen.
pub fn placement_text(c: Option<&Candidate>, m: &Machine, nl: usize) -> String {
    let Some((c, lp)) = c.and_then(|c| c.load.as_ref().map(|l| (c, l))).filter(|_| m.devices.len() > 1) else { return String::new() };
    let parts = placement_of(lp, c.placement.as_ref(), m, nl);
    let used = parts.iter().filter(|p| p.holds != Holds::Nothing).count();
    let mut s = format!(
        "Placement on {used} of the {} GPUs ({}):\n",
        m.devices.len(),
        if m.peer { "they reach each other directly" } else { "they do not reach each other directly" }
    );
    for p in &parts {
        let d = &m.devices[p.gpu];
        let what = match &p.holds {
            Holds::Nothing => "nothing".to_string(),
            Holds::Whole => "the whole model".to_string(),
            Holds::Slice { n } => format!("a slice of every layer (1/{n} of the rows of each large matrix, the rest whole)"),
            Holds::Stages { layers, embedding, head } => {
                let ls: Vec<String> = layers.iter().map(|&(a, b)| format!("{a}-{}", b.max(a + 1) - 1)).collect();
                format!("layers {}{}{}", ls.join(" and "), if *embedding { ", the embedding" } else { "" }, if *head { ", the head" } else { "" })
            }
        };
        let bytes = p.bytes.map_or(String::new(), |b| format!(": {} of weights and cache", gb(b)));
        s += &format!("  GPU {} ({}, {} free): {what}{bytes}\n", p.gpu, d.name, gb(d.free));
    }
    if let Some(sp) = lp.spread.as_ref().filter(|sp| sp.devices.len() > 1) {
        s += &if sp.across {
            format!("  each product's slices gathered on every GPU {}\n", if m.peer { "over their direct links" } else { "through the computer's memory" })
        } else {
            "  a stage hands its rows to the next through the computer's memory; the stages work at once on different chunks or users\n".to_string()
        };
    }
    let (dense, tables) = lp.spread.as_ref().map_or((0, 0), |sp| (sp.dense_bytes, sp.tables));
    let ram: Vec<String> = [(lp.ram_bytes(), "experts"), (dense, "the last layers' dense matrices"), (tables, "tables read by rows")]
        .into_iter()
        .filter(|(b, _)| *b > 0)
        .map(|(b, w)| format!("{} of {w}", gb(b)))
        .collect();
    if !ram.is_empty() {
        s += &format!("  the computer's memory: {}\n", ram.join(", "));
    }
    s
}

/// `placement_text` as `fit --json` has it: each GPU's part (`devices`), and whether the GPUs reach each other directly; None where the text is empty.
pub fn placement_json(c: Option<&Candidate>, m: &Machine, nl: usize) -> Option<serde_json::Value> {
    let (c, lp) = c.and_then(|c| c.load.as_ref().map(|l| (c, l))).filter(|_| m.devices.len() > 1)?;
    let parts: Vec<serde_json::Value> = placement_of(lp, c.placement.as_ref(), m, nl)
        .into_iter()
        .map(|p| {
            let (holds, layers, embedding, head) = match p.holds {
                Holds::Nothing => ("nothing", Vec::new(), false, false),
                Holds::Whole => ("whole", Vec::new(), true, true),
                Holds::Slice { .. } => ("slice", Vec::new(), true, true),
                Holds::Stages { layers, embedding, head } => ("stages", layers, embedding, head),
            };
            serde_json::json!({
                "gpu": p.gpu, "name": m.devices[p.gpu].name, "free_bytes": m.devices[p.gpu].free, "holds": holds,
                "layers": layers.iter().map(|&(a, b)| serde_json::json!([a, b])).collect::<Vec<_>>(), "embedding": embedding, "head": head, "bytes": p.bytes,
            })
        })
        .collect();
    Some(serde_json::json!({"peer": m.peer, "devices": parts}))
}

/// What `fit` says of a plan: its JSON (`--json`), its text, and the refusal `run` would give, which `fit` says after either (and exits 3 by).
pub struct FitReport {
    pub json: serde_json::Value,
    pub text: String,
    pub refusal: Option<crate::ui::Refusal>,
}

fn fit(a: &crate::args::Args) -> Result<(), crate::ui::Refusal> {
    let r = fit_report(a)?;
    if a.has("json") {
        println!("{}", r.json);
    } else {
        print!("{}", r.text);
    }
    match r.refusal {
        Some(r) => Err(r),
        None => Ok(()),
    }
}

/// `fit`'s words for its arguments, both forms (the guide's calculator shows both: src/calculator.rs).
pub fn fit_report(a: &crate::args::Args) -> Result<FitReport, crate::ui::Refusal> {
    let mode = crate::load_mode::of(a)?;
    let f = planned(a)?;
    let (model, p) = (f.model.as_str(), &f.plan);
    // (the name the model was given by, where a folder of the cache stands for it: a GGUF's or a quantized checkpoint's)
    let given = shown_name(model);
    // each level's quality against the lossless level, as its card says (R14: src/quality.rs)
    let shown: Vec<&str> = p.options.iter().map(|o| o.level).collect();
    let (quality_text, quality_json) = crate::quality::fit_block_of(model, &shown, f.recognised);
    // (what the load leaves in the computer's memory by the load mode, #577: locked, pinned, in the page cache)
    let load = p.chosen.as_ref().and_then(|c| c.load.as_ref()).map(|lp| lp.host_load(crate::load_mode::choose(mode, lp.host_tier())));
    // (and where `--kv-host-memory` asks for the host tier of KV pages, #569: what `serve` gives it after the plan's weights there, and the memory then held in all)
    let kv_host = crate::kv_host::asked(a)?.map(|asked| (asked, kv_host_of(asked, f.machine.ram_free, p.chosen.as_ref().and_then(|c| c.load.as_ref()))));
    let mut v: serde_json::Value = match &p.chosen {
        Some(c) => serde_json::from_str(&c.json(model, &f.machine)).unwrap_or_default(),
        None => serde_json::json!({"schema": SCHEMA, "model": model, "plan": null, "notes": p.notes}),
    };
    v["model"] = serde_json::json!(given);
    v["degrade"] = f.ladder.as_ref().map_or(serde_json::Value::Null, Ladder::json);
    v["positions"] = serde_json::json!(f.positions);
    v["pack_level"] = serde_json::json!(f.packed);
    v["host"] = serde_json::json!({
        "ram_free_bytes": f.machine.ram_free, "ram_total_bytes": f.machine.ram_total, "margin_bytes": f.margin,
        "levels": p.options.iter().filter_map(|o| host_left(o, &f.machine, f.margin).map(|(experts, own, left)| serde_json::json!({
            "level": o.level, "experts_bytes": experts, "own_bytes": own, "left_bytes": left, "over_margin_bytes": left.saturating_sub(f.margin),
        }))).collect::<Vec<_>>(),
    });
    v["quality"] = quality_json;
    // (this computer's limit of locked memory; none for another machine's plan)
    let limit = (!a.has("machine")).then(crate::os::lock_limit);
    v["load"] = load.as_ref().map_or(serde_json::Value::Null, |l| l.json(limit.as_ref()));
    if let Some((asked, (tier, all))) = kv_host {
        v["kv_host"] = serde_json::json!({"asked_bytes": asked, "bytes": tier, "host_bytes": all, "ram_free_bytes": f.machine.ram_free});
    }
    // (#194: each GPU's part of the plan, on a machine of several)
    if let Some(pl) = placement_json(p.chosen.as_ref(), &f.machine, f.shape.layers) {
        v["placement_gpus"] = pl;
    }
    let mut s = text(&given, &f.shape, &f.machine, p);
    s += &placement_text(p.chosen.as_ref(), &f.machine, f.shape.layers);
    s += &host_text(p, &f.machine, f.margin);
    if let Some(l) = &load {
        s += &format!("Load mode {}: {}.\n", mode.name(), l.text());
    }
    if let Some((asked, (tier, all))) = kv_host {
        s += &format!("{}\n", kv_host_text(asked, tier, all, f.machine.ram_free));
    }
    if let Some(l) = &f.ladder {
        s += &l.report();
        // (no level named and a lossy one chosen: the line `run` says of it, which takes the level without asking)
        if let Some(c) = p.chosen.as_ref().filter(|_| !l.named) {
            let above: Vec<String> =
                p.options.iter().take_while(|o| o.level != c.level).filter_map(|o| Some(format!("{}: {}", o.level, o.why.as_ref()?))).collect();
            if let Some(words) = unnamed_words(&f.name, &given, c.level, &above) {
                s += &format!("{words}\n");
            }
        }
    }
    if !shown.is_empty() {
        s += &quality_text;
    }
    if let Some(n) = p.chosen.as_ref().and_then(|c| c.load.as_ref()).and_then(|lp| users_note(a.num("users", 1usize).unwrap_or(1), lp)) {
        s += &format!("note: {n}\n");
    }
    if let Some(n) = p.chosen.as_ref().and_then(|c| remembered(&crate::store::cache_root(), model, c)) {
        s += &format!("note: {n}\n");
    }
    if let Some(n) = f.machine.devices.iter().find_map(|d| crate::machine::cuda12_note(d.driver, crate::dev::has_kernels12())) {
        s += &format!("note: {n}\n");
    }
    if f.family.hummingbird_packed_only && p.chosen.as_ref().is_some_and(|c| c.level == "hummingbird") {
        // (by the row's route: the one-GPU route's hummingbird level is a pre-packed download alone; the dynamic route's comes from the experts' codes
        // pack, or is packed here from the experts' usage)
        if f.family.hummingbird_one_gpu() {
            s += &format!("note: the hummingbird level comes as a pre-packed download: glyd/{}-hummingbird\n", f.name);
        } else if f.family.route.expert_cache == crate::support::ExpertCache::Codes {
            s += &format!(
                "note: the hummingbird level is a codes pack of the experts beside the weights (DIR/pack): the pre-packed glyd/{}-hummingbird's (ibis/tools/download.sh); --pack precise, best or fast plans each\n",
                f.name
            );
        } else if !matches!(crate::hb_pack::HbDir::open(std::path::Path::new(model)), Ok(Some(_))) {
            // (said of a release: a hummingbird directory is that pack already)
            s += &format!(
                "note: the hummingbird level is packed ahead: the pre-packed glyd/{}-hummingbird, or glyd-engine calibrate-experts MODEL usage.json (--level wren --places N where the GPU does not hold the model lossless), then glyd-engine pack MODEL DIR --layout hummingbird --usage usage.json\n",
                f.name
            );
        }
    }
    Ok(FitReport { json: v, text: s, refusal: f.refusal })
}

/// What `fit` says where the plan `lp` holds fewer sequences at once than the `asked` users (a plan never holds silently less than asked): a model in stages
/// over GPUs where every user's sequence does not fit beside them (or its stages run one at a time), or with every layer across them, runs one sequence at a
/// time.
fn users_note(asked: usize, lp: &LoadPlan) -> Option<String> {
    let why = match &lp.spread {
        Some(s) if s.across => ": every layer across GPUs runs one sequence at a time",
        Some(s) if !s.cuts.is_empty() => {
            ": its layers in stages over GPUs hold one sequence here (every user's does not fit beside them, or its stages run one sequence at a time)"
        }
        _ => "",
    };
    (lp.users < asked).then(|| format!("the plan holds {} of the {asked} users asked for at once{why}", lp.users))
}

/// The checkpoint's bytes from model.safetensors.index.json, where it is here or on the Hub.
/// The bytes the weights of the pack MODEL would take at 16 bits (what a release's index gives as its total, `index_total`): two a weight of every
/// pack its glyd.json lists (its `shape`), and the bytes of the tensors kept beside the packs as they are. None where the directory is not here, is no
/// glyd-v7 one, or lists no pack.
fn pack_total(model: &str) -> Option<f64> {
    if given_release(Some(model)).is_some() {
        return None;
    }
    let given = std::path::Path::new(model);
    let dir = if given.join("config.json").exists() { given.to_path_buf() } else { glyd_gpu::save::Source::find(model).ok()?.dir };
    let (_, manifest) = crate::weights::v7_manifest(&dir).ok().flatten()?;
    let Value::Object(packs) = manifest.get("packs")? else { return None };
    let packed: f64 = packs.iter().filter_map(|(_, e)| e.get("shape").and_then(Value::as_u64s)).map(|s| 2.0 * s.iter().product::<u64>() as f64).sum();
    let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).ok()?;
    let kept: f64 = ck.files.iter().flat_map(|f| &f.tensors).filter(|(n, _)| !n.contains(".glyd_")).map(|(_, t)| t.bytes as f64).sum();
    (packed > 0.0).then_some(packed + kept)
}

fn index_total(model: &str) -> Option<f64> {
    // (a given release's index is not given: its tensors are, or the config's estimate stands)
    if given_release(Some(model)).is_some() {
        return None;
    }
    let file = "model.safetensors.index.json";
    let text = std::fs::read_to_string(std::path::Path::new(model).join(file))
        .ok()
        .or_else(|| glyd_gpu::save::Source::find(model).ok().and_then(|s| std::fs::read_to_string(s.dir.join(file)).ok()))
        .or_else(|| {
            (!crate::hub::offline() && model.matches('/').count() == 1).then(|| crate::hub::Hub::from_env().text(model, "main", file).ok()).flatten()
        })?;
    num(json::parse(&text).ok()?.get("metadata")?, "total_size")
}

// ---- the plan each path loads ------------------------------------------------------------------------------------------------------------------------------------------------------

/// The loaders' sizing (P2f): the plan `run`, `serve`, `preflight` and `fit` load and print.
pub mod sizing {
    use super::{reserve_of, Kind, LoadPlan, Target, LOSSY_CTX, LOSSY_MIN_CTX, LOSSY_WORK, QWEN3_WORK};
    use crate::args::Args;
    use crate::cli::{cannot, draft_dir, level, level_name, qat_wren, shape_checks, short_name, supported_in, unrun_fix, users_of};
    use crate::dev::Gpu;
    use crate::ffi::Blas;
    use crate::levels::{self, layout_for};
    use crate::offload::CachePlan;
    use crate::qwen35::Pack35;
    use crate::runtime::config::ModelConfig;
    use crate::store;
    use crate::support::{Across, ExpertCache, RamLinears, Sizing, Support};
    use crate::ui::{gib, Done, Refusal};
    use crate::weights::{packed_bytes, Config, Layout};
    use glyd_gpu::save::Source;
    use std::path::{Path, PathBuf};

    /// The context a chat should have where the GPU has room, and the least worth running.
    pub const CTX_WANT: usize = crate::support::DEFAULT_CTX;
    pub const CTX_MIN: usize = 4096;

    pub fn bits(layout: Layout) -> f64 {
        match layout {
            Layout::Tiered => 10.80,
            Layout::Twelve => 12.04,
            Layout::Compact => 6.80,                // (Candidate A, lossy: run --lossy)
            Layout::Int6 | Layout::Int6Row => 6.53, // (six-bit codes, a bf16 scale a run of 32, a step's unread word: 6 + 0.5 + 0.03; a row layout's the same bytes)
            Layout::Int5 | Layout::Int5Row => 5.53, // (five-bit codes, a bf16 scale a run of 32, a step's unread word: 5 + 0.5 + 0.03)
            Layout::Int4 | Layout::Int4Row => 4.53, // (four-bit codes, a bf16 scale a run of 32, a step's unread word: 4 + 0.5 + 0.03)
            Layout::Int4H => 4.53,                  // (four-bit codes, a 16-bit scale a run of 32, a step's unread word, as Int4)
            Layout::Int3 => 3.53,                   // (three-bit codes, a bf16 scale a run of 32, a step's unread word: 3 + 0.5 + 0.03)
            Layout::Cb3Row => 3.625,                // (three-bit codes, a bf16 scale a run of 32 and eight bf16 entries a row of 1,024: 3 + 0.5 + 0.125)
            Layout::Cb2Row => 2.5625,               // (two-bit codes, a bf16 scale a run of 32 and four bf16 entries a row of 1,024: 2 + 0.5 + 0.0625)
            // (a layer's experts in the recipe's shares: `moe_hb::HB40_THREE_BIT_PERCENT` of them in the three-bit rows and the rest in the two-bit ones, to a hundredth of a
            // bit as the other levels' are said; the directory's own bytes are what a plan uses where it has them)
            Layout::Hummingbird => {
                let three = crate::moe_hb::HB40_THREE_BIT_PERCENT as f64 / 100.0;
                ((three * bits(Layout::Cb3Row) + (1.0 - three) * bits(Layout::Cb2Row)) * 100.0).round() / 100.0
            }
        }
    }

    /// The weights on the GPU in `layout` (every matrix packed, the embedding too), with the norms and tables.
    pub fn weights(cfg: &Config, layout: Layout) -> u64 {
        (cfg.matrix_bytes() as f64 * bits(layout) / 16.0) as u64 + (cfg.layers * cfg.hidden * 4 * 2) as u64 + (cfg.max_pos * cfg.head_dim * 4) as u64
    }

    /// Each layer's packed matrices in `layout`, as `weights` counts them: what the dense loader keeps in the computer's memory of a layer there
    /// (src/dense_ram.rs; the norms stay on the GPU).
    pub fn dense_layer_ram(cfg: &Config, layout: Layout) -> Vec<u64> {
        vec![(cfg.layer_matrix_bytes() as f64 * bits(layout) / 16.0) as u64; cfg.layers]
    }

    /// A token's keys and values in the executor's cache, all layers: bf16, or in its 12-bit lossless pages (`twelve`) where they take the layers' heads
    /// (`kv12_token_bytes`; what they spend once is `Once`).
    pub fn kv_per_token(cfg: &Config, twelve: bool) -> u64 {
        let layer = match dense_ring(cfg, twelve) {
            Some(s) => kv12_token_bytes(s.heads, s.channels, s.one),
            None => (2 * cfg.kv_heads * cfg.head_dim * 2) as u64,
        };
        cfg.layers as u64 * layer
    }

    /// A plain dense model's layer's 12-bit ring where its keys and values are in the 12-bit pages (`twelve`) and the pages take its heads; else None (bf16).
    fn dense_ring(cfg: &Config, twelve: bool) -> Option<crate::dynamic::kv12::KvShape> {
        crate::dynamic::kv12::ring_shape(cfg.kv_heads, cfg.head_dim, cfg.heads, 0, false).filter(|_| twelve)
    }

    /// The 12-bit rings of a plain dense model whose keys and values are in its 12-bit pages (`twelve`; none where the pages do not take its heads).
    pub fn dense_rings(cfg: &Config, twelve: bool) -> Vec<crate::dynamic::kv12::KvShape> {
        dense_ring(cfg, twelve).map_or(Vec::new(), |s| vec![s; cfg.layers])
    }

    /// A token's bytes in a ring of the executor's 12-bit lossless pages as the planner sizes them: the pool's own (`kv12::token_bytes`: a sixteenth of the
    /// ring's page, its escape room and its share of the raw slabs; `kv12check` holds it to the pages' own by the library's sizes, never less).
    pub fn kv12_token_bytes(heads: usize, channels: usize, one: bool) -> u64 {
        crate::dynamic::kv12::token_bytes(heads, channels, one)
    }

    /// What a plan's keys and values take once, whatever its users, at a context (`Needs::once`): the 12-bit pages' pools' `kv12::once_bytes` (one sequence's
    /// raw slabs, the unpacked ring, the escape pool's least) for prompt chunks of `chunk`, nothing for bf16 rings (no `rings`); and `fixed`, what the pools take
    /// whatever the users and the context (`rows::SeqRoom`): each group's block 0, which no sequence holds, and where the engine keeps a model's states at block
    /// boundaries, the pool of those copies.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct Once {
        pub rings: Vec<crate::dynamic::kv12::KvShape>,
        pub chunk: usize,
        pub fixed: u64,
    }

    impl Once {
        pub fn at(&self, ctx: usize) -> u64 {
            crate::dynamic::kv12::once_bytes(&self.rings, ctx, self.chunk) + self.fixed
        }
    }

    /// The pools' block 0 of groups whose rings take `bytes` a row in bf16 (`rows::SeqRoom::block`: a block of 16 rows, a token's each, a compressed ring's an
    /// entry's; a 12-bit page's is smaller).
    pub(crate) fn block_zero(bytes: &[u64]) -> u64 {
        bytes.iter().map(|b| 16 * b).sum()
    }

    /// What a model's sequences take on the executor beside their tokens' keys and values (`rows::SeqRoom`), its states `state` bytes a sequence and its pools' groups
    /// `groups` bytes a row each. A server's (`served`: the scheduler's sequences in pools of blocks): each sequence's states and, where the engine keeps them
    /// (`marks_kept`), a copy at its mark; once, the pool of copies at block boundaries (`snaps::count`) and each group's block 0 (`block_zero`). A run's one
    /// sequence (`run` answers by itself, its rings made at the load): its states, nothing more. A sequence's bytes, and what is taken once.
    pub(crate) fn pools_of(state: u64, groups: &[u64], served: bool) -> (u64, u64) {
        if !served {
            return (state, 0);
        }
        let zero = block_zero(groups);
        if state == 0 || !crate::dynamic::marks_kept() {
            return (state, zero);
        }
        (2 * state, zero + crate::dynamic::snaps::count(state as usize) as u64 * state)
    }

    /// Whether the plan of `a` is a server's, whose sequences the scheduler holds in pools of blocks (`Dyn::serve_rows`): `serve`'s, and `fit`'s where `--users` is
    /// given; `run` answers one prompt at a time by itself.
    pub(crate) fn served(a: &Args) -> bool {
        match a.pos.first().map(String::as_str) {
            Some("serve") => true,
            Some("fit") => a.has("users"),
            _ => false,
        }
    }

    /// The sequences a plan holds at once: a server's `--users` (`served`; 4 where `serve` is given none: `users_of`), else one.
    pub(crate) fn users_asked(a: &Args) -> Done<usize> {
        if served(a) {
            users_of(a)
        } else {
            Ok(1)
        }
    }

    /// The activations of a chunk of `chunk` tokens (the buffers of one forward pass), the decoded matrix a cuBLAS product reads, and the fixed workspaces.
    pub fn work(cfg: &Config, chunk: usize, cublas: bool) -> u64 {
        let (hid, hd) = (cfg.hidden as u64, cfg.head_dim as u64);
        let qkv = (cfg.heads as u64 + 2 * cfg.kv_heads as u64) * hd;
        let per_token = 2 * (hid * 4 + qkv + 2 * cfg.heads as u64 * hd + cfg.kv_heads as u64 * hd + 3 * cfg.inter as u64) + 16;
        let decoded = if cublas { 2 * cfg.inter as u64 * hid * 2 } else { 0 };
        chunk as u64 * per_token + decoded + QWEN3_WORK
    }

    /// The layout for this GPU, and why: the plugin's `best_layout` for a dense model. The tiered layout where it is the fastest (`smallest_is_fastest`) or the only one that fits (2 GiB of the GPU kept
    /// for activations and the cache), else the 12-bit one.
    pub fn best_layout(cc: (i32, i32), total_mem: u64, matrix_bytes: u64, other_bytes: u64) -> (Layout, String) {
        let room = total_mem.saturating_sub(2 << 30);
        let (tiered, twelve) = ((matrix_bytes as f64 * 10.80 / 16.0) as u64 + other_bytes, (matrix_bytes as f64 * 12.04 / 16.0) as u64 + other_bytes);
        if twelve > room && room >= tiered {
            return (
                Layout::Tiered,
                format!(
                    "only the mma layout fits (the smallest: {:.1} GB; mma12 {:.1} GB, room {:.1} GB)",
                    tiered as f64 / 1e9,
                    twelve as f64 / 1e9,
                    room as f64 / 1e9
                ),
            );
        }
        if crate::weights::smallest_is_fastest(cc) {
            return (Layout::Tiered, "Ada: mma, the smallest layout, is as fast as mma12 (measured)".to_string());
        }
        (Layout::Twelve, "mma12, the faster layout, on this GPU (measured)".to_string())
    }

    /// The layout of a run: the one asked for with `--layout` (what the user wants wins, whether or not it fits: the caller's fit check says so), else this GPU's.
    pub fn choose_layout(asked: Option<Layout>, cc: (i32, i32), total_mem: u64, matrix_bytes: u64, other_bytes: u64) -> (Layout, String) {
        match asked {
            Some(l) => (l, "as asked".to_string()),
            None => best_layout(cc, total_mem, matrix_bytes, other_bytes),
        }
    }

    /// `host` bytes in the computer's memory split over the stages that `cuts` make of layers holding `per_layer` bytes each (of what goes there): each stage's
    /// share by its layers', the rounding the last stage's, so that they add up to `host` exactly; all of it the first's where no layer holds any.
    pub fn stage_shares(per_layer: &[u64], cuts: &[usize], host: u64) -> Vec<u64> {
        let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(per_layer.len())).collect();
        let n = per_layer.len();
        let of: Vec<u128> = bounds.windows(2).map(|w| per_layer[w[0].min(n)..w[1].clamp(w[0].min(n), n)].iter().map(|&b| b as u128).sum()).collect();
        let all: u128 = of.iter().sum();
        let mut out: Vec<u64> = of.iter().map(|&b| if all == 0 { 0 } else { (host as u128 * b / all) as u64 }).collect();
        let given: u64 = out.iter().sum();
        let at = if all == 0 { 0 } else { out.len() - 1 };
        out[at] += host - given;
        out
    }

    // ---- the dynamic route's layers' bytes (moved from src/dynamic/split.rs, which re-exports them) ----

    /// An FP8 matrix's bytes on the GPU, in hundredths of the release's: layout H's plain packs (an HBM GPU's default) 9 bits a value (a patch's row blocks 0-2
    /// in its 7-bit core, the 4th in var: 112.5%); coded packs about 7.1 bits (layout H; layout c 6.75), 90 a bound. ponytail: fixed shares; the matrices' own
    /// sizes (`f8_size`) where a release codes worse.
    pub const PLAIN_PCT: u64 = 113;
    pub const CODED_PCT: u64 = 90;
    /// A bf16 matrix's bytes on the GPU at the penguin level, in hundredths of the release's: the smallest lossless layout (tiered, about 10.8 bits a value)
    /// 72, the 12-bit one (about 12.0 and its exceptions) 78. The 12-bit layout's one-token product reads at about 80% of an H100's rate where the tiered
    /// one's reads at 30-45% (research/fp4-one-h100-2026-10-22), so an HBM GPU holds bf16 matrices in it where they fit.
    pub const TIERED_PCT: u64 = 72;
    pub const TWELVE_PCT: u64 = 78;

    /// The bytes each of the `nl` layers holds on a GPU, and the rest's (embedding, head, final norm): the release's tensors as they are, an FP8 matrix at
    /// `f8_pct` hundredths of its bytes, a bf16 matrix at penguin's 72% (about 11.5 bits a weight, an upper bound), a latent attention's small tensor released
    /// in FP8 at its values in bf16 (twice its bytes: `mla::f8_small_name`). Not counted: the tensors no description loads (a multi-token-prediction layer, a
    /// vision or audio tower).
    pub fn layer_bytes(dir: &Path, nl: usize, f8_pct: u64) -> crate::ffi::Result<(Vec<u64>, u64)> {
        layer_bytes_where(dir, nl, f8_pct, TIERED_PCT, &|_| true)
    }

    /// As `layer_bytes`, of the tensors whose names `keep` keeps.
    pub fn layer_bytes_where(dir: &Path, nl: usize, f8_pct: u64, bf16_pct: u64, keep: &dyn Fn(&str) -> bool) -> crate::ffi::Result<(Vec<u64>, u64)> {
        layer_bytes_with(dir, nl, f8_pct, bf16_pct, keep, true)
    }

    /// `layer_bytes_where`, a hummingbird directory's experts (their files of their own) counted in each layer's bytes only where `experts`.
    pub fn layer_bytes_with(
        dir: &Path,
        nl: usize,
        f8_pct: u64,
        bf16_pct: u64,
        keep: &dyn Fn(&str) -> bool,
        experts: bool,
    ) -> crate::ffi::Result<(Vec<u64>, u64)> {
        let table = crate::sizes::Table::from_dir(dir).map_err(crate::ffi::Error)?;
        let (mut per, base) = layer_bytes_table(&table, nl, f8_pct, bf16_pct, keep);
        if experts {
            per.iter_mut().zip(hb_layer_bytes(dir, nl)?).for_each(|(p, b)| *p += b);
        }
        Ok((per, base))
    }

    /// The bytes of routed experts each of the `nl` layers of a hummingbird directory holds in files of its own (src/hb_pack.rs: by the description's block, decoder layer l's are block
    /// 2 l + 1); zeros for any other directory.
    pub fn hb_layer_bytes(dir: &Path, nl: usize) -> crate::ffi::Result<Vec<u64>> {
        let mut per = vec![0u64; nl];
        if let Some(hb) = crate::hb_pack::HbDir::open(dir)? {
            for (l, bytes) in hb.layer_bytes() {
                if l < nl {
                    per[l] += bytes;
                }
            }
        }
        Ok(per)
    }

    /// `layer_bytes_where` of a table of tensors (src/sizes.rs: a directory's, or the Hub's by ranges before the files are here).
    pub fn layer_bytes_table(table: &crate::sizes::Table, nl: usize, f8_pct: u64, bf16_pct: u64, keep: &dyn Fn(&str) -> bool) -> (Vec<u64>, u64) {
        layer_bytes_table_by(table, nl, f8_pct, bf16_pct, keep, &crate::sizes::layer_of)
    }

    /// `layer_bytes_table`, each tensor's layer `layer`'s of its name (a bank's tensors their holder's: `Described::bank_tensors`).
    pub fn layer_bytes_table_by(
        table: &crate::sizes::Table,
        nl: usize,
        f8_pct: u64,
        bf16_pct: u64,
        keep: &dyn Fn(&str) -> bool,
        layer: &dyn Fn(&str) -> Option<usize>,
    ) -> (Vec<u64>, u64) {
        // (an FP8 matrix whose E8M0 scales are of blocks other than 128 x 128 (DeepSeek-V4.1's 32 x 32), which the library's FP8 products do not take: the loader
        // holds its values in bf16, packed as a bf16 matrix is; one with a scale a row's run (an n-gram table, whose rows are looked up), as the bf16 it decodes to)
        let shapes: std::collections::HashMap<&str, &[u64]> = table.rows.iter().map(|r| (r.name.as_str(), &r.shape[..])).collect();
        // (a stack of experts released in FP8, or in 4-bit codes two a byte, with a byte's scale a run of each row beside it (`X_scale`, MXFP8: Ergo's,
        // Inkling 2's; MXFP4), which the loader decodes to bf16 an expert at a time and holds as a bf16 matrix is (`dynamic::experts::Stacked`); its
        // scales none of the GPU's memory)
        let decoded = decoded_stacks(table);
        let decoded_scales: std::collections::HashSet<&str> = decoded.values().map(|x| x.0.as_str()).collect();
        let held_bf16 = |r: &crate::sizes::Row| -> Option<bool> {
            let sc = shapes.get(r.name.replace(".weight", ".scale").as_str()).filter(|_| r.name.ends_with(".weight") && r.shape.len() == 2)?;
            let b = crate::formats::scale_block(r.shape[0] as usize, r.shape[1] as usize, sc)?;
            (b != [128, 128]).then_some(b[0] == 1)
        };
        table.per_layer_by(
            nl,
            &|r| keep(&r.name),
            &|r| {
                let matrix = r.shape.len() == 2 && r.shape.iter().all(|&d| d >= 256);
                match r.dtype.as_str() {
                    _ if decoded.contains_key(r.name.as_str()) => r.bytes * decoded[r.name.as_str()].1 * bf16_pct / 100,
                    _ if decoded_scales.contains(r.name.as_str()) => 0,
                    // (a latent attention's kv_b_proj and indexer products released in FP8: the loader holds their E4M3 values in bf16, `Part::scales`)
                    "F8_E4M3" if crate::dynamic::mla::f8_small_name(&r.name) => r.bytes * 2,
                    "F8_E4M3" => match held_bf16(r) {
                        Some(true) => r.bytes * 2,
                        Some(false) if matrix => r.bytes * 2 * bf16_pct / 100,
                        Some(false) => r.bytes * 2,
                        None if matrix => r.bytes * f8_pct / 100,
                        None => r.bytes,
                    },
                    "BF16" if matrix => r.bytes * bf16_pct / 100,
                    _ => r.bytes,
                }
            },
            layer,
        )
    }

    /// The stacks of experts a table holds in FP8 (E4M3, [experts, rows, cols]) with a byte's power-of-two scale a run of each row beside each (`X_scale`, U8
    /// or E8M0 [experts, rows, runs]: MXFP8, Ergo's and Inkling 2's releases), or in 4-bit codes two a byte (U8 [experts, rows, cols / 2]) with such a
    /// scale a run of 32 values ([experts, rows, cols / 32]: MXFP4, Ergo's), each with its scales' name and the bf16 bytes it decodes to over its own
    /// (2: a byte a weight; 4: a byte two weights): what the loaders decode to bf16 an expert at a time (`dynamic::experts::Stacked`), holding the
    /// values as a bf16 stack's and none of the scales.
    pub(crate) fn decoded_stacks(table: &crate::sizes::Table) -> std::collections::HashMap<&str, (String, u64)> {
        let rows: std::collections::HashMap<&str, &crate::sizes::Row> = table.rows.iter().map(|r| (r.name.as_str(), r)).collect();
        table
            .rows
            .iter()
            .filter(|r| matches!(r.dtype.as_str(), "F8_E4M3" | "U8") && r.shape.len() == 3)
            .filter_map(|r| {
                let s = format!("{}_scale", r.name);
                let sc = rows.get(s.as_str())?;
                let ok = matches!(sc.dtype.as_str(), "U8" | "F8_E8M0") && sc.shape.len() == 3 && sc.shape[..2] == r.shape[..2] && sc.shape[2] > 0;
                let runs = if r.dtype == "U8" { r.shape[2] == sc.shape[2] * 16 } else { r.shape[2] % sc.shape[2] == 0 };
                (ok && runs).then_some((r.name.as_str(), (s, if r.dtype == "U8" { 4 } else { 2 })))
            })
            .collect()
    }

    /// The linears the loader of the family the table names `family` keeps in the computer's memory (`Route::ram_linears`; none for a name with no row).
    fn ram_linears(family: &str) -> RamLinears {
        crate::support::row_named(family).map_or(RamLinears::None, |r| r.route.ram_linears)
    }

    /// Each of the model's `nl` layers' bytes that its family's loader can keep in the computer's memory (src/dense_ram.rs: its packed linears there), at the packing `layer_bytes_where` counts: the linears the
    /// family's row names (`Route::ram_linears`: every matrix of a layer's own products the executor's loader packs); zeros for a row that keeps none there.
    pub fn ram_bytes(dir: &Path, nl: usize, family: &str, f8_pct: u64, bf16_pct: u64) -> crate::ffi::Result<Vec<u64>> {
        if ram_linears(family) == RamLinears::None {
            return Ok(vec![0; nl]);
        }
        Ok(ram_bytes_table(&crate::sizes::Table::from_dir(dir).map_err(crate::ffi::Error)?, nl, family, f8_pct, bf16_pct))
    }

    /// `ram_bytes` of a table of tensors (src/sizes.rs: before the files are here too).
    pub fn ram_bytes_table(table: &crate::sizes::Table, nl: usize, family: &str, f8_pct: u64, bf16_pct: u64) -> Vec<u64> {
        layer_bytes_table(table, nl, f8_pct, bf16_pct, &|n| in_ram(family, n)).0
    }

    /// Whether the tensor `name` is one of the matrices `family`'s loader keeps in the computer's memory for a layer there (src/dense_ram.rs).
    pub(crate) fn in_ram(family: &str, name: &str) -> bool {
        linear_in_ram(ram_linears(family), name)
    }

    /// `in_ram` by the linears a loader keeps there (`Route::ram_linears`).
    fn linear_in_ram(which: RamLinears, name: &str) -> bool {
        match which {
            RamLinears::Products => {
                let attention = name.contains(".self_attn.")
                    && !name.contains(".indexer.")
                    && !name.ends_with(".kv_b_proj.weight")
                    && (name.ends_with("_proj.weight") || name.ends_with(".kv_a_proj_with_mqa.weight"));
                let mlp =
                    ["gate_proj", "up_proj", "down_proj", "pre_expert_proj", "post_expert_proj"].iter().any(|x| name.ends_with(&format!(".mlp.{x}.weight")));
                attention || mlp
            }
            RamLinears::None => false,
        }
    }

    /// (the dynamic route's cuts and places, moved from src/dynamic/split.rs, which re-exports them)
    use crate::dynamic::split;

    /// The bytes `layer_bytes` gives and the cut `plan_cuts` makes over `room`: on HBM GPUs (`hbm`) the FP8 matrices in layout H's plain packs and, for a loader
    /// that takes it (`twelve`: Kimi-K3's, whose `Opts::layout` is its bf16 matrices' alone), the bf16 ones in the 12-bit layout where they fit (their faster
    /// products), else the bf16 ones tiered, then the FP8 ones coded too (coded: true third, `Lib::f8h_plain(Some(false))` before the load; 12-bit: true fourth,
    /// `Layout::Twelve` the load's); elsewhere coded and tiered, their only layouts. No cut where nothing fits.
    #[allow(clippy::type_complexity)]
    pub fn fit(
        dir: &Path,
        nl: usize,
        room: &[(i32, u64)],
        hbm: bool,
        twelve: bool,
    ) -> crate::ffi::Result<((Vec<u64>, u64), Option<(Vec<usize>, Vec<i32>)>, bool, bool)> {
        Ok(fit_table_with(&crate::sizes::Table::from_dir(dir).map_err(crate::ffi::Error)?, nl, room, hbm, twelve, &split::hb_layer_bytes(dir, nl)?, &[]))
    }

    /// `fit` of a table of tensors (src/sizes.rs).
    #[allow(clippy::type_complexity)]
    pub fn fit_table(
        table: &crate::sizes::Table,
        nl: usize,
        room: &[(i32, u64)],
        hbm: bool,
        twelve: bool,
    ) -> ((Vec<u64>, u64), Option<(Vec<usize>, Vec<i32>)>, bool, bool) {
        fit_table_with(table, nl, room, hbm, twelve, &[], &[])
    }

    /// `fit_table`, each layer's bytes more by `extra`'s (a hummingbird directory's experts, which no table lists: `split::hb_layer_bytes`), a stage beginning
    /// only at a layer `starts` keeps (`plan_cuts_at`; every layer where it is empty).
    #[allow(clippy::type_complexity)]
    pub fn fit_table_with(
        table: &crate::sizes::Table,
        nl: usize,
        room: &[(i32, u64)],
        hbm: bool,
        twelve: bool,
        extra: &[u64],
        starts: &[bool],
    ) -> ((Vec<u64>, u64), Option<(Vec<usize>, Vec<i32>)>, bool, bool) {
        let bytes = |f8: u64, bf16: u64| {
            let (mut per, base) = split::layer_bytes_table(table, nl, f8, bf16, &|_| true);
            per.iter_mut().zip(extra).for_each(|(p, e)| *p += e);
            (per, base)
        };
        if hbm {
            for (f8, twelve) in [(split::PLAIN_PCT, twelve), (split::PLAIN_PCT, false), (split::CODED_PCT, twelve)] {
                let b = bytes(f8, if twelve { split::TWELVE_PCT } else { split::TIERED_PCT });
                if let Some(c) = plan_cuts_at(&b.0, b.1, room, starts) {
                    return (b, Some(c), f8 == split::CODED_PCT, twelve);
                }
            }
        }
        let coded = bytes(split::CODED_PCT, split::TIERED_PCT);
        let cut = plan_cuts_at(&coded.0, coded.1, room, starts);
        let switched = hbm && cut.is_some();
        (coded, cut, switched, false)
    }

    /// A model whose experts the GPUs do not all hold (Kimi-K3's 1.4 TB on 8x 80 GB): its layers over the GPUs of `room` in order, each layer taking its bytes
    /// besides its routed experts (`dense`) and, where it has experts (`moe`), places for the same number of them, `expert` bytes each, the most that lets every
    /// layer fit (`base`, the rest, half on the first GPU and half on the last); then each GPU's room left over as more places for its own layers, as many as a
    /// layer has at most. The cuts, their GPUs and each stage's places a layer; None where fewer than `least` a layer fit.
    pub fn places_plan(
        dense: &[u64],
        base: u64,
        moe: &[bool],
        room: &[(i32, u64)],
        expert: u64,
        experts: usize,
        least: usize,
    ) -> Option<(Vec<usize>, Vec<i32>, Vec<usize>)> {
        places_plan_at(dense, base, moe, room, expert, experts, least, &[])
    }

    /// `places_plan` where a stage begins only at a layer `may_start` keeps (the first always; every layer where it is empty, as `plan_cuts_at` takes it):
    /// the layers from each such layer to the next kept on one GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn places_plan_at(
        dense: &[u64],
        base: u64,
        moe: &[bool],
        room: &[(i32, u64)],
        expert: u64,
        experts: usize,
        least: usize,
        may_start: &[bool],
    ) -> Option<(Vec<usize>, Vec<i32>, Vec<usize>)> {
        places_plan_own(dense, base, moe, room, expert, experts, least, may_start, &[])
    }

    /// `places_plan_at` where the layers' experts differ (`own`: each layer's count of experts and an expert's bytes, a puzzle Nemotron-H's; empty: every
    /// layer `experts` of `expert` bytes, and the plan is `places_plan_at`'s to the byte): p places a layer take, in each layer, the bytes of the lesser of
    /// p and the layer's count of its own experts (a layer of no more experts than places holds them all), and a stage's places are the most its GPU's
    /// room holds so counted, as many as the layer of the most experts has at most.
    #[allow(clippy::too_many_arguments)]
    pub fn places_plan_own(
        dense: &[u64],
        base: u64,
        moe: &[bool],
        room: &[(i32, u64)],
        expert: u64,
        experts: usize,
        least: usize,
        may_start: &[bool],
        own: &[(usize, u64)],
    ) -> Option<(Vec<usize>, Vec<i32>, Vec<usize>)> {
        let n = dense.len();
        let firsts: Vec<usize> = (0..n).filter(|&l| l == 0 || may_start.get(l).copied().unwrap_or(true)).collect();
        let group = |i: usize| firsts[i]..firsts.get(i + 1).copied().unwrap_or(n);
        let held_by = |l: usize, p: u64| match own.get(l) {
            Some(&(count, bytes)) => p.min(count as u64) * bytes,
            None => p * expert,
        };
        let foot = |i: usize, p: u64| group(i).map(|l| dense[l] + if moe[l] { held_by(l, p) } else { 0 }).sum::<u64>();
        // (the groups of layers in order, each GPU filled to its room, with p places a layer: where each stage starts; None where the GPUs do not hold them)
        let assign = |p: u64| -> Option<Vec<usize>> {
            let (mut starts, mut g, mut used) = (vec![0usize], 0usize, base / 2);
            for i in 0..firsts.len() {
                if used + foot(i, p) > room.get(g)?.1 {
                    g += 1;
                    starts.push(firsts[i]);
                    used = 0;
                }
                used += foot(i, p);
                if used > room.get(g)?.1 {
                    return None;
                }
            }
            (used + base - base / 2 <= room[g].1).then_some(starts)
        };
        let (mut lo, mut hi) = (least as u64, experts as u64);
        assign(lo)?;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if assign(mid).is_some() {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let starts = assign(lo)?;
        let bounds: Vec<usize> = starts.iter().copied().chain(std::iter::once(n)).collect();
        let stages = starts.len();
        let mut places = Vec::new();
        for (k, w) in bounds.windows(2).enumerate() {
            let held = dense[w[0]..w[1]].iter().sum::<u64>() + if k == 0 { base / 2 } else { 0 } + if k + 1 == stages { base - base / 2 } else { 0 };
            if !own.is_empty() && moe[w[0]..w[1]].contains(&true) {
                // (each layer its own: the most places whose bytes, counted a layer, the room left holds)
                let (left, fits) = (room[k].1.saturating_sub(held), |p: u64| (w[0]..w[1]).filter(|&l| moe[l]).map(|l| held_by(l, p)).sum::<u64>());
                let (mut a, mut b) = (lo, experts as u64);
                while a < b {
                    let mid = (a + b).div_ceil(2);
                    if fits(mid) <= left {
                        a = mid;
                    } else {
                        b = mid - 1;
                    }
                }
                places.push(a as usize);
                continue;
            }
            let layers = moe[w[0]..w[1]].iter().filter(|&&m| m).count().max(1) as u64;
            places.push(((room[k].1.saturating_sub(held) / (layers * expert.max(1))) as usize).clamp(lo as usize, experts));
        }
        Some((starts[1..].to_vec(), room[..stages].iter().map(|r| r.0).collect(), places))
    }

    /// `places_plan`, and where it finds no room on one GPU, the last layers' dense matrices in the computer's memory (src/dense_ram.rs; `ram`: each layer's bytes that can be there), as few layers as fit: their bytes off the GPU,
    /// one slot of the largest of them on it. The cuts, their GPUs, each stage's places, how many layers are in the computer's memory, and the bytes that leaves off the GPU (theirs less the slot).
    #[allow(clippy::type_complexity)]
    pub fn places_plan_dense(
        dense: &[u64],
        base: u64,
        moe: &[bool],
        room: &[(i32, u64)],
        expert: u64,
        experts: usize,
        least: usize,
        ram: &[u64],
        may_start: &[bool],
    ) -> Option<(Vec<usize>, Vec<i32>, Vec<usize>, usize, u64)> {
        places_plan_dense_own(dense, base, moe, room, expert, experts, least, ram, may_start, &[])
    }

    /// `places_plan_dense` where the layers' experts differ (`own`, as `places_plan_own` takes it; empty: `places_plan_dense`'s plan).
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn places_plan_dense_own(
        dense: &[u64],
        base: u64,
        moe: &[bool],
        room: &[(i32, u64)],
        expert: u64,
        experts: usize,
        least: usize,
        ram: &[u64],
        may_start: &[bool],
        own: &[(usize, u64)],
    ) -> Option<(Vec<usize>, Vec<i32>, Vec<usize>, usize, u64)> {
        if let Some((c, d, p)) = places_plan_own(dense, base, moe, room, expert, experts, least, may_start, own) {
            return Some((c, d, p, 0, 0));
        }
        if room.len() != 1 || ram.len() != dense.len() {
            return None;
        }
        let n = dense.len();
        (1..=n).find_map(|k| {
            let from = n - k;
            let moved: Vec<u64> = (from..n).map(|l| ram[l].min(dense[l])).collect();
            let slot = moved.iter().copied().max().unwrap_or(0);
            if slot == 0 {
                return None;
            }
            let mut d = dense.to_vec();
            d[from..].iter_mut().zip(&moved).for_each(|(x, m)| *x -= m);
            places_plan_own(&d, base + slot, moe, room, expert, experts, least, &[], own).map(|(c, dv, p)| (c, dv, p, k, moved.iter().sum::<u64>() - slot))
        })
    }

    /// Where to cut layers of `per` bytes (the rest, `base`, half with the first stage and half with the last) over GPUs with `room` bytes each (ordinal, room):
    /// the one with the most room where it holds the whole model, else consecutive layers over the GPUs in order, each GPU's share of the bytes as its
    /// share of the room. None: they do not hold it.
    pub fn plan_cuts(per: &[u64], base: u64, room: &[(i32, u64)]) -> Option<(Vec<usize>, Vec<i32>)> {
        let total = per.iter().sum::<u64>() + base;
        let best = room.iter().max_by_key(|r| r.1)?;
        if total <= best.1 {
            return Some((Vec::new(), vec![best.0]));
        }
        cut_by_share(per, base, room)
    }

    /// `plan_cuts` where a stage begins only at a layer `starts` keeps (the first always; every layer where it is empty): the layers grouped from each such layer
    /// to the next, the groups cut, a cut at a group's first layer.
    pub fn plan_cuts_at(per: &[u64], base: u64, room: &[(i32, u64)], starts: &[bool]) -> Option<(Vec<usize>, Vec<i32>)> {
        let firsts: Vec<usize> = (0..per.len()).filter(|&l| l == 0 || starts.get(l).copied().unwrap_or(true)).collect();
        let groups: Vec<u64> = firsts.iter().enumerate().map(|(i, &f)| per[f..firsts.get(i + 1).copied().unwrap_or(per.len())].iter().sum()).collect();
        let (cuts, devices) = plan_cuts(&groups, base, room)?;
        Some((cuts.into_iter().map(|c| firsts[c]).collect(), devices))
    }

    /// The layers a stage of the model whose config.json is `c` (parsed once) may begin at, of its `nl`: every one but a layer whose latent attention takes the
    /// picks of the one before it (its indexer `shared`: `lower::latent_moe` keeps the two in one stage), and but a layer at or after which a compressed attention
    /// reads a part of a layer before it (`CompShare`: its entries, picks or candidate blocks; `lower_comp::lower` keeps a source and its readers in one stage)
    /// or a latent attention attends to the latents of a layer before it (`Mla::kv_from`, Mistral Large's sharing layers: none of the layers after the one
    /// that makes the latents up to the last that reads them), or a layer's experts read a bank of a layer before it (`Moe::experts_from`, Intern-S2-Mobius's:
    /// none of the layers after the bank's holder up to its last reader); empty (every one) where the config describes no such layer.
    pub fn stage_starts(c: &ModelConfig, nl: usize) -> Vec<bool> {
        use crate::runtime::kinds::{Body, Mixer};
        let Ok(d) = crate::runtime::describe::describe_config(c) else { return Vec::new() };
        let blocks = &d.desc.blocks;
        let nb = blocks.len();
        let lent = |b: &crate::runtime::kinds::Block| matches!(&b.body, Body::Mixer(Mixer::Mla(m)) if m.indexer.as_ref().is_some_and(|i| i.shared));
        // (a compressed attention's shared parts: the layer of each block it reads, its own layer (a layer's mixer is its first, the blocks before it an n-gram's))
        let layer = |b: usize| blocks[..b].iter().filter(|x| matches!(x.body, Body::Mixer(_))).count();
        let shared: Vec<(usize, usize)> = (0..nb)
            .filter_map(|b| match &blocks[b].body {
                Body::Mixer(Mixer::Compressed(c)) => c.share.map(|sh| (b, sh)),
                _ => None,
            })
            .flat_map(|(b, sh)| [sh.entries, sh.picks, sh.candidates].into_iter().flatten().map(move |s| (layer(s), layer(b))))
            // (a latent attention that attends to an earlier layer's latents, `Mla::kv_from`: the two in one stage, as `lower::latent_moe` keeps them)
            .chain((0..nb).filter_map(|b| match &blocks[b].body {
                Body::Mixer(Mixer::Mla(m)) => m.kv_from.map(|j| (layer(j), layer(b))),
                _ => None,
            }))
            // (a bank several layers read, `Moe::experts_from`: the layer of the block that holds it and every layer that reads it in one stage, as
            // `lower::qwen35` keeps them)
            .chain(d.bank_reads().into_iter().map(|(b, j)| (j * nl / nb.max(1), b * nl / nb.max(1))))
            .collect();
        if nl == 0 || nb < nl || (!blocks.iter().any(lent) && shared.is_empty()) {
            return Vec::new();
        }
        let mut starts = vec![true; nl];
        for b in (0..nb).filter(|&b| lent(&blocks[b])) {
            starts[b * nl / nb] = false;
        }
        for (src, reader) in shared {
            starts[(src + 1).min(nl)..(reader + 1).min(nl)].iter_mut().for_each(|s| *s = false);
        }
        starts
    }

    /// The layers over every GPU of `room`, in order, each GPU's share of the bytes as its share of the room (`plan_cuts` where one GPU does not hold them).
    pub(crate) fn cut_by_share(per: &[u64], base: u64, room: &[(i32, u64)]) -> Option<(Vec<usize>, Vec<i32>)> {
        let total = per.iter().sum::<u64>() + base;
        let all = room.iter().map(|r| r.1).sum::<u64>().max(1);
        let (head, tail) = (base / 2, base - base / 2);
        let (mut cuts, mut devices, mut l) = (Vec::new(), Vec::new(), 0usize);
        for (k, &(dev, cap)) in room.iter().enumerate() {
            if l == per.len() {
                break;
            }
            let (start, last) = (l, k + 1 == room.len());
            let target = (total as u128 * cap as u128 / all as u128) as u64;
            let mut held = if devices.is_empty() { head } else { 0 };
            while l < per.len() {
                let add = per[l] + if l + 1 == per.len() { tail } else { 0 };
                if held + add > cap || (!last && held >= target) {
                    break;
                }
                held += add;
                l += 1;
            }
            if l > start {
                if !devices.is_empty() {
                    cuts.push(start);
                }
                devices.push(dev);
            }
        }
        (l == per.len()).then_some((cuts, devices))
    }

    // ---- a codes pack's expert cache that no plan sized (a development check's: src/dynamic/qwen4x.rs `load_cached_stage`, `free_sized`) ----

    /// The GPU memory the places of an expert cache leave stage `st` of the model of description `d`: each of `users` sequences' keys, values and states the
    /// stage's layers hold for the description's context (`rows::stage_holds`; each ring at `max_pos` rows), and the executor's slots and scratch (1.5 GiB, not
    /// measured for this model: the final pass measures it).
    pub fn cache_reserve(d: &crate::dynamic::ModelDesc, users: usize, st: &crate::dynamic::Stage) -> u64 {
        let (rings, states) = crate::dynamic::stage_holds(d, st);
        let ring: u64 = rings.iter().map(|&i| &d.rings[i]).map(|r| (d.max_pos * r.nk * r.d * 2 * (1 + r.values as usize)) as u64).sum();
        let states: u64 = states.iter().map(|&i| d.states[i] as u64).sum();
        users.max(1) as u64 * (ring + states) + CACHE_SCRATCH
    }

    /// The executor's slots and scratch beside an expert cache's places (`cache_reserve`).
    pub const CACHE_SCRATCH: u64 = 3 << 29;

    /// Places a layer of an expert cache: the GPU's `free` bytes less `reserve`, over `layers` layers of places of `place` bytes; at least one, at most `kept` (all
    /// of a layer's).
    pub fn cache_places(free: u64, reserve: u64, layers: usize, place: usize, kept: usize) -> usize {
        ((free.saturating_sub(reserve) / (layers.max(1) * place.max(1)) as u64) as usize).clamp(1, kept.max(1))
    }

    /// Whether a GPU of `free` bytes free holds `bytes` of experts held whole (and their tables of n-grams): else the experts go to an expert cache.
    pub fn resident_fits(bytes: u64, free: u64) -> bool {
        bytes <= free
    }

    /// What a model takes of one GPU at a level, read from its description: every path that holds a model on one GPU is sized from this by `one_gpu`, one rule for all
    /// of them (the weights, a draft model and the engine's work fixed; each sequence's states or rings and its context's keys and values; the reserve).
    #[derive(Clone)]
    pub(crate) struct Needs {
        pub kind: Kind,
        pub family: &'static str,
        pub layout: Layout,
        pub weights: u64,
        pub bf16: u64,
        /// A sequence's bytes besides its tokens' (recurrent states, sliding layers' rings), and a token's keys and values in one sequence.
        pub per_seq: u64,
        pub per_token: u64,
        /// What the keys and values take once whatever the users, at the context (the 12-bit pages' pools': `kv12::once_bytes`; nothing for bf16 rings).
        pub once: Once,
        pub users: usize,
        /// The engine takes fewer sequences where the room holds fewer than `users` of the context (rooms its scheduler gives out), so a context is sized for one;
        /// else every one of them holds it.
        pub fewer: bool,
        pub draft: u64,
        /// The prompt chunks the engine runs, each with its work (activations and workspaces), the first preferred: the plan takes the first the room left holds, else
        /// the last, whose work every plan keeps room for.
        pub chunks: Vec<(usize, u64)>,
        /// The context where none is asked, the least a plan takes and the most; a context the room gives is cut to a multiple of `grain`, every context to whole
        /// pages of `page` tokens.
        pub want: usize,
        pub least: usize,
        pub cap: usize,
        pub grain: usize,
        pub page: usize,
    }

    /// Why a model does not fit one GPU: the bytes it needs at `at` tokens of context (the context asked, else the least), and the longest context that fits (0: none).
    #[derive(Debug)]
    pub(crate) struct Short {
        pub need: u64,
        pub at: usize,
        pub most: usize,
    }

    /// The plan of a model on one GPU with `free` bytes free (`gpu` its name), at the context `asked` (refused where it does not fit), else the most the room holds up
    /// to `want`, not below `least`.
    pub(crate) fn one_gpu(n: &Needs, free: u64, asked: Option<usize>, gpu: &str) -> Result<LoadPlan, Short> {
        let (users, per) = (n.users.max(1) as u64, n.per_token.max(1));
        let reserve = reserve_of(free);
        let fixed = n.weights + n.draft + n.chunks.last().map_or(0, |c| c.1) + reserve;
        let kv = |seqs: u64, ctx: usize| n.kv(seqs, ctx);
        // (the tokens each of `seqs` sequences has room for beside `fixed`; where something is once and grows with the context, the most that fits, found by halves
        // below the bound without it)
        let most = |seqs: u64| -> usize {
            let top = (free.saturating_sub(fixed + n.per_seq * seqs + n.once.fixed) / (per * seqs)) as usize;
            if n.once.rings.is_empty() {
                return top;
            }
            let (mut lo, mut hi) = (0usize, top);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if fixed + kv(seqs, mid) <= free {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        // (the tokens each sequence has room for where all `users` hold the context, and where one does)
        let (all, one) = (most(users), most(1));
        let room = if n.fewer { one } else { all };
        let want = n.want.min(n.cap);
        let ctx = match asked {
            Some(a) => a,
            None if n.fewer && all.max(n.least).min(one) >= want => want,
            None if n.fewer => all.max(n.least).min(one) / n.grain * n.grain,
            None if room >= want => want,
            None => room / n.grain * n.grain,
        } / n.page
            * n.page;
        let at = asked.unwrap_or(n.least.min(want));
        if asked.is_some_and(|a| a > n.cap) || ctx < at.min(n.least) || ctx > room {
            let at = if asked.is_some() { at } else { ctx.max(n.least) };
            let most = (room.min(n.cap) / n.page * n.page).min(asked.unwrap_or(usize::MAX));
            // (a scheduler of rooms is refused where one sequence does not fit: its need is one's)
            let seqs = if n.fewer { 1 } else { users };
            return Err(Short { need: fixed + kv(seqs, at), at, most });
        }
        let left = free.saturating_sub(n.weights + n.draft + reserve + kv(users, ctx));
        let chunk = n.chunks.iter().copied().find(|c| c.1 <= left).or(n.chunks.last().copied()).unwrap_or((512, 0));
        let mut p = n.plan_at(ctx, chunk, free, gpu);
        if n.fewer {
            // (a scheduler of rooms in pools of blocks holds what the GPU has left, at most every user's context, at least one's: src/dynamic/rows.rs `page`.
            // On an A10 (23 GB) a dense model of 36 layers of 4,096 for 8 users at 16,384 tokens was planned at 31,867 MiB, the context of all eight; the server took 21,889)
            p.kv = p.kv.min(free.saturating_sub(p.weights + p.draft + p.work + p.reserve)).max(kv(1, ctx));
        }
        Ok(p)
    }

    /// The plan of `n` (its keys and values bf16) or of `twelve` (the same model and level, its keys and values in the executor's 12-bit pages, where
    /// GLYD_KV=lossless asks for them), as `one_gpu` makes each: both are lossless, so the 12-bit pages are taken only where they reserve no more than bf16
    /// for the plan, that is where their plan gives more context than bf16's, or the same in no more bytes for its users (`Needs::kv`: the pages' worst case
    /// beside their tokens, a raw slab for every page of one sequence and the rows a pass unpacks, `kv12::once_bytes`, which one user at a long context pays
    /// for and many users share). Else bf16's plan, so a level is never planned lower for the 12-bit pages than bf16 holds it. A check of the pages against
    /// their own plan asks for the 12-bit plan wherever one fits (`twelve_always`).
    pub(crate) fn one_gpu_pages(n: &Needs, twelve: Option<&Needs>, free: u64, asked: Option<usize>, gpu: &str) -> Result<LoadPlan, Short> {
        let bf16 = one_gpu(n, free, asked, gpu);
        let Some(t) = twelve.filter(|t| t.twelve()) else { return bf16 };
        match (bf16, one_gpu(t, free, asked, gpu)) {
            (Ok(b), Ok(p)) => {
                let seqs = n.users.max(1) as u64;
                Ok(if twelve_always() || p.context > b.context || (p.context == b.context && t.kv(seqs, p.context) <= n.kv(seqs, b.context)) { p } else { b })
            }
            (Err(_), Ok(p)) => Ok(p),
            (bf16, _) => bf16,
        }
    }

    impl Needs {
        /// The keys and values of `seqs` sequences at `ctx` tokens: each one's, and what the 12-bit pages take once whatever the sequences (`Once`).
        pub(crate) fn kv(&self, seqs: u64, ctx: usize) -> u64 {
            seqs * (self.per_seq + ctx as u64 * self.per_token.max(1)) + self.once.at(ctx)
        }

        /// Whether the keys and values are in the executor's 12-bit pages (a ring of them takes the pages: what they spend once is counted).
        pub(crate) fn twelve(&self) -> bool {
            !self.once.rings.is_empty()
        }

        /// The plan at `ctx` tokens of context and the prompt chunk `chunk` (its tokens, its work).
        pub(crate) fn plan_at(&self, ctx: usize, chunk: (usize, u64), free: u64, gpu: &str) -> LoadPlan {
            let users = self.users.max(1) as u64;
            LoadPlan {
                kind: self.kind,
                family: self.family,
                level: level_name(self.layout),
                layout: self.layout,
                context: ctx,
                users: users as usize,
                chunk: chunk.0,
                weights: self.weights,
                bf16: self.bf16,
                kv: self.kv(users, ctx),
                kv12: self.twelve(),
                work: chunk.1,
                draft: self.draft,
                reserve: reserve_of(free),
                free,
                gpu: gpu.to_string(),
                experts: None,
                spread: None,
            }
        }
    }

    /// The refusal of a model that does not fit one GPU (`one_gpu`'s `Short`), in one form for every path: what it needs at what context against what is free, and
    /// what to do: a shorter context where one fits the context asked, else the ways to more room (`alt` first where the caller has one: a smaller download).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn too_big(
        name: &str,
        level: &str,
        gpu: &str,
        free: u64,
        users: usize,
        s: &Short,
        asked: Option<usize>,
        draft: bool,
        alt: Option<String>,
    ) -> Refusal {
        let what = format!(
            "{name} at the {level} level takes about {} of GPU memory{} at {} tokens of context, and the {gpu} has {} free",
            gib(s.need),
            if users > 1 { format!(" for {users} users") } else { String::new() },
            s.at,
            gib(free)
        );
        if asked.is_some() && s.most >= 1024 {
            return Refusal::unsupported(what, format!("Ask for less: --context {}", s.most / 256 * 256));
        }
        let rest = format!(
            "lose programs that use the GPU (nvidia-smi lists them), ask for less context (--context 4096), {}or use a GPU with more memory",
            if draft { "run without the draft model (--no-draft), " } else { "" }
        );
        Refusal::unsupported(what, alt.map_or_else(|| format!("C{rest}"), |a| format!("{a}\nOr c{rest}")))
    }

    /// A dense model's needs on the executor at `layout` for `users` sequences (the dense kind's: one attention and one gated MLP a layer; `family`: its row's name):
    /// its packed weights, its keys and values (bf16, or 12 bits a value in its 12-bit pages: `twelve`) in pages the sequences share (a sequence takes the blocks its
    /// tokens fill, so the context is sized for one), its chunks' work with cuBLAS (`cublas`) or without.
    pub(crate) fn dense_needs(cfg: &Config, family: &'static str, layout: Layout, users: usize, cublas: bool, twelve: bool, served: bool) -> Needs {
        let first = if cublas { 4096 } else { 2048 };
        Needs {
            kind: Kind::Qwen3,
            family,
            layout,
            weights: weights(cfg, layout),
            bf16: cfg.matrix_bytes(),
            per_seq: 0,
            per_token: kv_per_token(cfg, twelve),
            once: Once { rings: dense_rings(cfg, twelve), chunk: first, fixed: pools_of(0, &[kv_per_token(cfg, false)], served).1 },
            users: users.max(1),
            fewer: true,
            draft: 0,
            chunks: [first, 2048, 1024, 512].into_iter().filter(|&c| c <= first).map(|c| (c, work(cfg, c, cublas))).collect(),
            want: CTX_WANT.min(cfg.max_pos),
            least: CTX_MIN,
            cap: cfg.max_pos,
            grain: 256,
            page: 1,
        }
    }

    /// The plan of a dense model of the family `row` on a GPU that has `free` bytes (`gpu` its name), for `users` sequences at once, at the context `asked`, else the
    /// model's own up to `CTX_WANT`, less where the room is short (not below `CTX_MIN`); its keys and values bf16, or in the 12-bit pages where `twelve` asks for
    /// them and they reserve no more for the plan (`one_gpu_pages`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense_fit(
        cfg: &Config,
        row: &'static Support,
        name: &str,
        gpu: &str,
        free: u64,
        layout: Layout,
        asked: Option<usize>,
        users: usize,
        cublas: bool,
        twelve: bool,
        served: bool,
    ) -> Result<LoadPlan, Refusal> {
        let n = dense_needs(cfg, row.name, layout, users, cublas, false, served);
        let pages = twelve.then(|| dense_needs(cfg, row.name, layout, users, cublas, true, served));
        one_gpu_pages(&n, pages.as_ref(), free, asked, gpu).map_err(|s| too_big(name, level_name(layout), gpu, free, n.users, &s, asked, false, None))
    }

    /// The row of the one family whose configs take the dense sizing today (`Sizing::Dense`): what `qwen3_fit` and `qwen3_plan`, which are given no config's
    /// text, size for.
    fn dense_row() -> &'static Support {
        crate::support::TABLE.iter().find(|r| r.route.sizing == Sizing::Dense).expect("a row takes the dense sizing")
    }

    /// `dense_fit` for the row that takes the dense sizing, its keys and values bf16 (src/cli.rs calls it by this name).
    #[allow(clippy::too_many_arguments)]
    pub fn qwen3_fit(
        cfg: &Config,
        name: &str,
        gpu: &str,
        free: u64,
        layout: Layout,
        asked: Option<usize>,
        users: usize,
        cublas: bool,
    ) -> Result<LoadPlan, Refusal> {
        dense_fit(cfg, dense_row(), name, gpu, free, layout, asked, users, cublas, false, false)
    }

    /// Whether the plan of `a` may put its keys and values in the executor's 12-bit lossless pages (src/dynamic/kvpages.rs): GLYD_KV=lossless asks for them, and the
    /// plan is a server's (`served`: `serve`, or `fit --users`), whose scheduler holds its sequences in pools of blocks, which the pages are (`Dyn::page`); `run`
    /// answers one prompt by itself, in rings of its own. Each path's plan takes them where its description's rings take them and they reserve no more than bf16
    /// (`one_gpu_pages`, `size_dynamic_at`).
    pub(crate) fn twelve_pages(a: &Args) -> bool {
        lossless_asked() && served(a)
    }

    /// Whether GLYD_KV=lossless asks for the executor's 12-bit lossless pages (a test's thread says so for itself alone: `asking_lossless`).
    pub(crate) fn lossless_asked() -> bool {
        #[cfg(test)]
        if let Some(on) = LOSSLESS.with(std::cell::Cell::get) {
            return on;
        }
        std::env::var("GLYD_KV").as_deref() == Ok("lossless")
    }

    #[cfg(test)]
    thread_local! {
        static LOSSLESS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
        static ALWAYS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    }

    /// Whether a development build's GLYD_KV12_ALWAYS=1 asks for the 12-bit plan wherever one fits, also where bf16 reserves less: a check that runs the 12-bit
    /// pages holds them to the plan made for them (`usercheck --ctx plan --kv12`), never to bf16's bytes. A test's thread says so for itself alone (`always_twelve`).
    pub(crate) fn twelve_always() -> bool {
        #[cfg(test)]
        if let Some(on) = ALWAYS.with(std::cell::Cell::get) {
            return on;
        }
        crate::tune!("GLYD_KV12_ALWAYS").as_deref() == Some("1")
    }

    /// `f` run with the 12-bit plan asked for wherever one fits (`on`) or not, as this test's thread alone sees it.
    #[cfg(test)]
    pub(crate) fn always_twelve<T>(on: bool, f: impl FnOnce() -> T) -> T {
        ALWAYS.with(|c| c.set(Some(on)));
        let got = f();
        ALWAYS.with(|c| c.set(None));
        got
    }

    /// `f` run with GLYD_KV=lossless asked (`on`) or not, as this test's thread alone sees it: the tests share one process's environment.
    #[cfg(test)]
    pub(crate) fn asking_lossless<T>(on: bool, f: impl FnOnce() -> T) -> T {
        LOSSLESS.with(|c| c.set(Some(on)));
        let got = f();
        LOSSLESS.with(|c| c.set(None));
        got
    }

    /// A dense product for the long prompts (cuBLAS where the computer has it, else the engine's own on Ampere, Ada and Hopper): the decoded matrix and the larger
    /// chunk that goes with it. `cublas`: the target's word on cuBLAS (`Target::cublas`: a preset's or a described machine's), None for this computer (its loader
    /// is asked): a plan for a machine one does not have never turns on the computer that plans it.
    pub(crate) fn dense_product(cc: (i32, i32), cublas: Option<bool>) -> bool {
        cublas.unwrap_or_else(Blas::present) || (matches!(cc.0, 8 | 9) && crate::tune!("GLYD_ENGINE_GEMM").map_or(true, |v| v != "lib"))
    }

    /// The GPU `run` picked, as a plan sees it, and the computer's memory the experts may take.
    pub(crate) fn target(gpu: &Gpu) -> Target {
        Target { ordinal: gpu.ordinal, name: gpu.name.clone(), cc: gpu.cc, total: gpu.total, free: gpu.free, host: crate::offload::host_memory(), cublas: None }
    }

    /// The layout and the fit of a model on a GPU: what `prepare` settles before it downloads a thing, and `preflight` before it says the engine will run the model. `packed`: the layout of a
    /// directory `pack` made, which is the layout there.
    pub(crate) fn qwen3_plan(a: &Args, cfg: &Config, name: &str, gpu: &Gpu, packed: Option<Layout>, users: usize) -> Done<(Layout, String, LoadPlan)> {
        dense_plan_on(a, cfg, name, &target(gpu), packed, users)
    }

    /// `qwen3_plan` on the target `t` (a machine's GPU with its own word on cuBLAS, `Target::cublas`).
    pub(crate) fn dense_plan_on(a: &Args, cfg: &Config, name: &str, t: &Target, packed: Option<Layout>, users: usize) -> Done<(Layout, String, LoadPlan)> {
        dense_plan(a, cfg, dense_row(), name, t, packed, users)
    }

    /// The layout and the plan of a dense model of the family `row` on the GPU `t` (`dense_fit`), with the flags of `a`. Where the GPU does not hold it at
    /// the level, down to the shortest context, and its row's loader keeps a dense model's last layers' matrices in the computer's memory
    /// (`Route::dense_in_ram`; #636): as few of them there as let the GPU hold the rest (`dense_in_ram`, each layer's matrices `dense_layer_ram`), at
    /// penguin's lossless packs as at a lossy level's; else the refusal, with why that step does not load it either.
    pub(crate) fn dense_plan(
        a: &Args,
        cfg: &Config,
        row: &'static Support,
        name: &str,
        t: &Target,
        packed: Option<Layout>,
        users: usize,
    ) -> Done<(Layout, String, LoadPlan)> {
        let asked = if a.has("context") || a.has("ctx") { Some(a.either("context", "ctx", 0usize)?) } else { None };
        crate::support::context_check(name, row, cfg.max_pos, asked)?;
        let (layout, why) = match packed {
            Some(l) => (l, "as packed".to_string()),
            None => choose_layout(a.layout()?, t.cc, t.total, cfg.matrix_bytes(), 0),
        };
        // (what the last load of this model here took beyond its plan is planned as already taken: `calibrated`)
        let extra = calibration(name, levels::name_of(layout), &t.name);
        let (free, cublas, twelve, served) = (t.free.saturating_sub(extra), dense_product(t.cc, t.cublas), twelve_pages(a), served(a));
        let mut fit = match dense_fit(cfg, row, name, &t.name, free, layout, asked, users, cublas, twelve, served) {
            Ok(p) => p,
            Err(r) if row.route.dense_in_ram => {
                let n = dense_needs(cfg, row.name, layout, users, cublas, false, served);
                let pages = twelve.then(|| dense_needs(cfg, row.name, layout, users, cublas, true, served));
                dense_in_ram(&n, pages.as_ref(), &dense_layer_ram(cfg, layout), free, asked, &t.name, t.ordinal, t.host, served)
                    .map_err(|why| dense_refused(r, &why, true))?
            }
            Err(r) => return Err(r),
        };
        calibrated(&mut fit, t.free, extra);
        Ok((layout, why, fit))
    }

    /// The bytes of this GPU's free memory the planner takes as already used for `model` at `level`: what the last load took beyond its plan (src/plan.rs
    /// `calibration_in`; the one-GPU paths' only: the others' loads do not count their weights apart).
    pub(crate) fn calibration(model: &str, level: &str, gpu: &str) -> u64 {
        crate::plan::calibration_in(&store::cache_root(), model, level, gpu)
    }

    /// `plan` made for the GPU's free memory less `extra`, said as it is: the free memory as it was, and `extra` a part of the reserve.
    pub(crate) fn calibrated(p: &mut LoadPlan, free: u64, extra: u64) {
        p.free = free;
        p.reserve += extra;
    }

    /// The plan `run` loads MODEL (its config.json, parsed once: `c`) at `level` on the GPU `t`, with the flags of `a`, or the refusal `run` gives: what `fit`
    /// prints and `run`, `serve` and `preflight` size with. `users`: the sequences a server holds at once (the Qwen3 path's; the lossy paths hold one). Ok(None):
    /// no path of `run` loads this family yet (`Sizing::Estimate`), or the dynamic route has no headers of the model's files, and for `fit` the planner's
    /// estimate stands (src/plan.rs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn size(
        a: &Args,
        model: &str,
        c: &ModelConfig,
        level: &'static str,
        devs: &[Target],
        t: &Target,
        reach: &dyn Fn(&[i32]) -> bool,
        users: usize,
    ) -> Done<Option<LoadPlan>> {
        let name = crate::levels::short_name(model);
        let row = crate::support::row(crate::support::family_in(c, &name)?);
        match row.route.sizing {
            Sizing::Dense => {
                supported_in(&name, c)?;
                let cfg = Config::of(c, "config.json", None).map_err(cannot)?;
                // (penguin at the layout the GPU is fastest in, a lossy level at its own)
                let (_, _, p) = dense_plan(a, &cfg, row, &name, t, levels::layout_of(level).filter(|l| *l != Layout::Tiered), users)?;
                shape_checks(&name, &cfg)?;
                Ok(Some(p))
            }
            Sizing::OneGpu => {
                let Some(layout) = levels::layout_of(level) else { return Ok(None) };
                // (penguin of a family with lossy levels on the dynamic route: its layers cut over the GPUs as their room holds them; its row's name is the route's;
                // its hummingbird level there too where the row says so (`Support::hummingbird_dynamic`: a hummingbird directory, sized as penguin is with its
                // experts the directory's))
                if (layout == Layout::Tiered && row.split_levels.contains(&"penguin")) || (layout == Layout::Hummingbird && row.hummingbird_dynamic()) {
                    return size_local_dynamic(a, model, c, row.name, devs, reach);
                }
                // (a hummingbird directory at a block level: refused, its experts being packed at hummingbird alone)
                if let Some(r) = hb_dir_lossy(&name, model, layout) {
                    return Err(r);
                }
                // (its layers in stages over the machine's GPUs where its row cuts them at this level and one GPU does not hold it: `lossy_plan_over`)
                lossy_plan_over(a, model, layout_for(model, layout), c, None, t.free, &t.name, None, t.host, devs).map(Some)
            }
            // (the hummingbird level of a row whose experts come from a codes pack: the pack's plan, where its headers and a pack can be had)
            // (a model here with no codes pack beside its weights is refused as `run` refuses it)
            Sizing::Dynamic if level == "hummingbird" && row.route.expert_cache == ExpertCache::Codes => match codes_pack(a, model) {
                Some(pack) => {
                    let Some(table) = crate::sizes::Table::find(model) else { return Ok(None) };
                    codes_plan(a, &name, &table, c, row, &pack, devs, devs.first().and_then(|t| t.host)).map(Some)
                }
                None if local_dir(model).is_some() => Err(no_codes_pack(&name, row.name, model)),
                None => Ok(None),
            },
            Sizing::Dynamic => size_local_dynamic(a, model, c, row.name, devs, reach),
            Sizing::Estimate => Ok(None),
        }
    }

    /// What `size` holds the release MODEL (its config.json parsed once: `c`) to at `level` before it asks anything of a machine: the refusal `fit` prints for
    /// that level on every machine and `run` gives, in their words; else the level it loads as where a machine holds it (its GPUs' memory, the computer's:
    /// `fit` plans it there), the one asked but on the dynamic route, where a release loads as itself (`dynamic_level`); None where `size` sizes nothing
    /// (a codes pack it has none of). Each route's own functions, in `size`'s order: the plain dense kind's lowering and the KV cache's heads
    /// (`supported_in`, `machine::config_refusal`); a lossy route's level, the row's reader, the description lowered and what the packer saves of it
    /// (`level_of`); the dynamic route's lowering (`lowered`) at the context its plan tries first. `glyd-engine intake`'s verdict (src/intake.rs), held to
    /// `fit`'s for every recorded release (`intake_says_what_fit_says`).
    pub(crate) fn release_at(a: &Args, model: &str, c: &ModelConfig, level: &'static str) -> Done<Option<&'static str>> {
        let name = short_name(model);
        let row = crate::support::check_in(c, model, &name, level)?;
        // (the dynamic route's first try: the row's context where none is asked, else LOSSY_CTX's, the model's longest where shorter: `size_dynamic_row`)
        let dynamic = || {
            let ctx = crate::support::default_context(row, c.num("max_position_embeddings").unwrap_or(usize::MAX));
            lowered(&name, c, ctx + DYN_CHUNK + 16)?;
            Ok(Some(dynamic_level(local_dir(model).as_deref()).1))
        };
        match row.route.sizing {
            Sizing::Dense => {
                supported_in(&name, c)?;
                let cfg = Config::of(c, "config.json", None).map_err(cannot)?;
                crate::machine::config_refusal(&name, &cfg).map_or(Ok(Some(level)), Err)
            }
            Sizing::OneGpu => match levels::layout_of(level) {
                None => Ok(None),
                Some(Layout::Tiered) if row.split_levels.contains(&"penguin") => dynamic(),
                Some(Layout::Hummingbird) if row.hummingbird_dynamic() => dynamic(),
                Some(layout) if hb_dir_lossy(&name, model, layout).is_some() => Err(hb_dir_lossy(&name, model, layout).expect("refused above")),
                Some(layout) => level_of(a, model, &name, layout_for(model, layout), c, None, None, None).map(|_| Some(level)),
            },
            // (a codes pack's level, where `size` finds the pack and the headers, else the refusal of a model here with none)
            Sizing::Dynamic if level == "hummingbird" && row.route.expert_cache == ExpertCache::Codes => match codes_pack(a, model) {
                Some(_) if crate::sizes::Table::find(model).is_some() => dynamic().map(|_| Some(level)),
                Some(_) => Ok(None),
                None if local_dir(model).is_some() => Err(no_codes_pack(&name, row.name, model)),
                None => Ok(None),
            },
            Sizing::Dynamic => dynamic(),
            Sizing::Estimate => Ok(None),
        }
    }

    /// `size_dynamic` of a model by its files' headers: a directory's or the Hub cache's, else the Hub's by ranges before anything is downloaded (src/sizes.rs;
    /// ROADMAP P2b); Ok(None) where the headers cannot be had (offline, the Hub does not answer), and the planner's estimate stands, for a model whose
    /// description the route's loaders lower (`lowered`: one they do not is refused in their words, headers or none).
    pub(crate) fn size_local_dynamic(
        a: &Args,
        model: &str,
        c: &ModelConfig,
        family: &'static str,
        devs: &[Target],
        reach: &dyn Fn(&[i32]) -> bool,
    ) -> Done<Option<LoadPlan>> {
        let Some(table) = crate::sizes::Table::find(model) else {
            // (no headers: the estimate stands for a model the loaders lower, and one they do not is refused as `run` refuses it once its files are here)
            lowered(&short_name(model), c, LOSSY_MIN_CTX + DYN_CHUNK + 16)?;
            return Ok(None);
        };
        // (the files where they are here: a hummingbird directory's experts are not in the table)
        let dir = if Path::new(model).join("config.json").exists() { Some(PathBuf::from(model)) } else { Source::find(model).ok().map(|s| s.dir) };
        let host = devs.first().and_then(|t| t.host);
        size_dynamic(a, &short_name(model), &table, dir.as_deref(), c, family, devs, host, reach).map(Some)
    }

    /// `--expert-cache GIB`: the GPU memory to give the places of the expert cache, in GiB.
    pub(crate) fn cache_flag(a: &Args) -> Done<Option<u64>> {
        let Some(v) = a.flag("expert-cache") else { return Ok(None) };
        match v.parse::<f64>() {
            Ok(g) if g.is_finite() && g > 0.0 => Ok(Some((g * (1u64 << 30) as f64) as u64)),
            _ => Err(Refusal::new(format!("--expert-cache {v}: not a number of GiB"), "Give the GPU memory for the experts, in GiB: --expert-cache 12")),
        }
    }

    /// `--host-memory GIB|auto`: the computer's memory the experts may take, in GiB; None for `auto` (and where it is not given): what the computer has free less a reserve (`HOST_MARGIN`), at most all the experts. Less than all
    /// of them, the Hummingbird level keeps the rest in its packed directory and reads them as the router asks for them (src/offload.rs `Tier`).
    pub fn host_flag(a: &Args) -> Done<Option<u64>> {
        match a.flag("host-memory") {
            None | Some("auto") => Ok(None),
            Some(v) => match v.parse::<f64>() {
                Ok(g) if g.is_finite() && g > 0.0 => Ok(Some((g * (1u64 << 30) as f64) as u64)),
                _ => Err(Refusal::new(
                    format!("--host-memory {v}: not a number of GiB"),
                    "Give the computer's memory the experts may take, in GiB: --host-memory 20 (auto: what the computer has free, less 6 GiB for the system)",
                )),
            },
        }
    }

    /// The bytes of `experts_bytes` of experts the computer's memory holds (`CachePlan::ram`): what `asked` is (`--host-memory`), else what the computer has free (`host`; None: it does not say, and is taken to have enough)
    /// less the reserve; at most all of them.
    pub fn held_in_memory(experts_bytes: u64, asked: Option<u64>, host: Option<u64>) -> u64 {
        match (asked, host) {
            (Some(b), _) => b.min(experts_bytes),
            // (what it holds, its own besides that and the margin are what is free: `host_keep` of the bytes held, solved for them)
            (None, Some(h)) => super::host_holds(h.saturating_sub(super::host_margin())).min(experts_bytes),
            (None, None) => experts_bytes,
        }
    }

    /// The expert cache a model of the Nemotron-H layout in the glyd-v7 directory `dir` (at `layout`) gets on a GPU of `free` bytes free, in a computer with `host`
    /// bytes of memory to give: what `run` gives it (`lossy_plan_with` on the directory's own config, parsed once, and packs); None where the GPU holds the model
    /// whole. For `glyd-engine generate --expert-cache auto`.
    pub fn expert_cache_for(dir: &Path, layout: Layout, free: u64, gpu: &str, host: Option<u64>) -> Done<Option<CachePlan>> {
        let c = ModelConfig::load(dir).map_err(|e| Refusal::new(e.msg, ""))?;
        let (generation, name) = (ModelConfig::generation(dir), dir.to_string_lossy().into_owned());
        let packed = dir.join("glyd.json").exists().then_some(dir);
        Ok(lossy_plan_with(&Args::from(["run".to_string(), name.clone()]), &name, layout, &c, generation.as_deref(), free, gpu, packed, host)?.experts)
    }

    /// The model's config as a lossy level reads it (the Qwen3.5 layout, dense or with experts, by its description: Qwen3.5, Qwen3.6 and Qwen3.8, their config says `qwen3_5`; the Nemotron-H layout: `nemotron_h`, at the
    /// kestrel, linnet and wren levels; Gemma 4 at penguin and its lossy levels), and what it takes in `layout` of `free` bytes of GPU memory at the context asked for (else up to LOSSY_CTX, as much as fits): refused where
    /// it does not fit at LOSSY_MIN_CTX. A pack is sized in its own layout (`pack_layout`: Nemotron's experts alone are four-bit at wren). `c`: its config.json, parsed once; `packed`: the glyd-v7 directory the model is,
    /// where its packs' bytes are the ones it holds.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lossy_plan(
        a: &Args,
        model: &str,
        layout: Layout,
        c: &ModelConfig,
        gen: Option<&str>,
        free: u64,
        gpu: &str,
        packed: Option<&Path>,
    ) -> Done<LoadPlan> {
        lossy_plan_with(a, model, layout, c, gen, free, gpu, packed, crate::offload::host_memory())
    }

    /// `lossy_plan` for a computer that has `host` bytes of memory to give (None: it does not say). A model whose description has experts the computer's memory can hold
    /// (`LevelOf::experts`) that does not fit the GPU whole, or that `--expert-cache GIB` asks for, keeps its experts in the computer's memory and a cache of them on the
    /// GPU (`expert_cache_with`); it is refused, with the memory it needs of each, where the GPU or the computer has too little for that.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lossy_plan_with(
        a: &Args,
        model: &str,
        layout: Layout,
        c: &ModelConfig,
        gen: Option<&str>,
        free: u64,
        gpu: &str,
        packed: Option<&Path>,
        host: Option<u64>,
    ) -> Done<LoadPlan> {
        lossy_plan_over(a, model, layout, c, gen, free, gpu, packed, host, &[])
    }

    /// `lossy_plan_with` on a machine of the GPUs `devs` (`free` and `gpu` the one with the most free memory's, which the one-GPU rule takes): where the model's
    /// row cuts this level's layers over GPUs (`Support::split_levels`) and that GPU does not hold the model whole, its layers in stages over them
    /// (`lossy_stages`); `--split CUTS [--devices GPUS]` cuts them where it says. What `fit`, `run` and `serve` plan.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lossy_plan_over(
        a: &Args,
        model: &str,
        layout: Layout,
        c: &ModelConfig,
        gen: Option<&str>,
        free: u64,
        gpu: &str,
        packed: Option<&Path>,
        host: Option<u64>,
        devs: &[Target],
    ) -> Done<LoadPlan> {
        // (what the last load of this model here took beyond its plan is planned as already taken: `calibrated`; one GPU's, not a cut's)
        let extra = calibration(&short_name(model), level_name(layout), gpu);
        let mut p = lossy_plan_inner(a, model, layout, c, gen, free.saturating_sub(extra), gpu, packed, host, devs)?;
        // (and a dense model's with its last layers in the computer's memory, which is one GPU's plan)
        if p.spread.as_ref().is_none_or(crate::plan::Spread::dense_only) {
            calibrated(&mut p, free, extra);
        }
        Ok(p)
    }

    /// A smaller download of the same model a refusal names where it fits (Gemma 4's wren repo of the QAT checkpoint): its repo, its level, what it is, and its
    /// weights' and draft model's bytes.
    pub(crate) struct Smaller {
        pub repo: String,
        pub level: &'static str,
        pub what: &'static str,
        pub weights: u64,
        pub draft: u64,
    }

    /// What a model's description says its plan at a lossy route's level takes (`lossy_plan_inner`'s one rule reads nothing else of it): its weights at the level
    /// and in bf16; a sequence's recurrent states (copied at its mark where the engine keeps them: `pools_of`) and its sliding layers' rings at the context; a token's
    /// keys and values in the other layers; each in bf16 and in the executor's 12-bit pages where they take its rings (`[bf16, 12-bit]`), with the rings they take
    /// and its pools' groups' bytes a row in bf16 (each group's block 0); its longest context, the prompt chunk its engine runs, and the page its contexts are cut
    /// to; the bytes of a draft model where one is found or comes with the download (the rule drafts only for one user: `serve_rows` holds one sequence then);
    /// a smaller download that a refusal names; and, where it has experts (every description with the Moe kind's blocks), their description as the one
    /// expert-cache rule takes it (`CacheOf`; the reason in words where it cannot be read): the computer's memory holds them and a cache of them is on the GPU.
    pub(crate) struct LevelOf {
        pub kind: Kind,
        pub row: &'static Support,
        pub weights: u64,
        pub bf16: u64,
        pub state: u64,
        pub rings: [u64; 2],
        pub per: [u64; 2],
        pub groups: Vec<u64>,
        pub rings12: Vec<crate::dynamic::kv12::KvShape>,
        pub max_pos: usize,
        pub chunk: usize,
        pub page: usize,
        pub draft: Option<u64>,
        pub smaller: Option<Smaller>,
        pub experts: Option<Result<CacheOf, String>>,
        /// Its layers' bytes, where a stage of the layers loads at this level (`lossy_stages`; None where its loader loads it whole alone).
        pub layers: Option<LayerBytes>,
    }

    /// What cuts a lossy level's layers into stages (`lossy_stages`), by the description: each layer's bytes at the level, all of them (`whole`) and besides its
    /// routed experts (`dense`), the rest the weights less them (the embedding, the head, the final norm), and the description lowered whole, whose rings and
    /// states are each layer's share of a sequence (`rows::layer_rooms`).
    #[derive(Clone, Debug)]
    pub(crate) struct LayerBytes {
        pub whole: Vec<u64>,
        pub dense: Vec<u64>,
        /// Each layer's packed matrices besides its routed experts: what the executor's loader keeps in the computer's memory of a layer there
        /// (src/dense_ram.rs: the packs, not the small tensors held as saved).
        pub ram: Vec<u64>,
        /// Why no layer's matrices are kept in the computer's memory at this level, where none may be: looped depth, whose passes run the same matrices
        /// again (`Looped::RAM_NOT_RUN`); a lossless level of matrices released in FP8, which the GPU holds as released and a layer there would hold
        /// packed from the bf16 they dequantise to (src/dense_ram.rs `refuse_released_f8`).
        pub ram_refused: Option<&'static str>,
        pub low: crate::dynamic::ModelDesc,
    }

    /// Why a lossless level keeps no layer's matrices in the computer's memory where the release's are FP8 (`LayerBytes::ram_refused`).
    pub(crate) const RAM_F8_LOSSLESS: &str =
        "its layers' matrices are released in FP8, which the lossless level holds as released on the GPU: in the computer's \
         memory each would be packed from the bf16 it dequantises to, another product than the one on the GPU, so they stay there (a lossy level keeps them \
         in the computer's memory)";

    impl LevelOf {
        /// The one-GPU rule's needs (`one_gpu`) of this level for `users` sequences, served (`served`: the scheduler's pools) or not, its keys and values in 12-bit
        /// pages (`twelve`) or bf16, with a draft model of `draft` bytes (0: none).
        pub(crate) fn needs(&self, layout: Layout, users: usize, twelve: bool, served: bool, draft: u64) -> Needs {
            let (state, fixed) = pools_of(self.state, &self.groups, served);
            let t = twelve as usize;
            Needs {
                kind: self.kind,
                family: self.row.name,
                layout,
                weights: self.weights,
                bf16: self.bf16,
                per_seq: state + self.rings[t],
                per_token: self.per[t].max(1),
                once: Once { rings: if twelve { self.rings12.clone() } else { Vec::new() }, chunk: self.chunk, fixed },
                users,
                fewer: true,
                draft,
                chunks: vec![(self.chunk, LOSSY_WORK)],
                want: LOSSY_CTX,
                least: LOSSY_MIN_CTX,
                cap: self.max_pos.max(LOSSY_MIN_CTX),
                grain: 1,
                page: self.page,
            }
        }
    }

    /// The weights of packs `packs` (each at the layout `own` gives its key) and tensors `kept` as they are, as a lossy level holds them, each with its bytes
    /// and its bf16 bytes (named by its first part): a glyd-v7 directory's own bytes where `packed` is one (a matrix it holds as bf16 is packed as it loads:
    /// sized as without one).
    fn packed_items(
        packs: Vec<Pack35>,
        kept: Vec<crate::qwen35::Tensor35>,
        packed: Option<&Path>,
        own: &dyn Fn(&str) -> Layout,
    ) -> Done<Vec<(String, u64, u64)>> {
        let ck = packed.map(|d| glyd_gpu::safetensors::Checkpoint::open(d).map_err(cannot)).transpose()?;
        let mut items = Vec::with_capacity(packs.len() + kept.len());
        for p in packs {
            let b = (p.rows() * p.cols * 2) as u64;
            let saved = ck.as_ref().map_or(0, |ck| p.parts.iter().filter_map(|x| packed_bytes(ck, Pack35::saved(&x.0))).sum::<u64>());
            let w = if saved > 0 {
                saved
            } else if p.packable() {
                (b as f64 * bits(own(&p.key)) / 16.0) as u64
            } else {
                b
            };
            items.push((p.parts.first().map_or_else(String::new, |x| x.0.clone()), w, b));
        }
        for t in kept {
            let b = t.shape.iter().product::<u64>() * if t.dtype == "F32" { 4 } else { 2 };
            items.push((t.name, b, b));
        }
        Ok(items)
    }

    /// The packs of `packs` that are an expert's matrix of stacks the description `d` names fp32 block scales for (`lower::stacked_f8_blocks`: Step5's
    /// release, every part of the pack rows of such a stack), each by its first part's name with the bytes the GPU holds it in as released: the FP8
    /// format's share (`CODED_PCT`, a bound) of its E4M3 bytes, one a weight, and its scales, four bytes a block of 128 x 128. Empty for a model with
    /// no such stack; a stack the description names no scales for (a layer the release keeps in bf16) is not among them.
    pub(crate) fn stored_f8_stacks(d: &crate::runtime::describe::Described, packs: &[Pack35]) -> std::collections::HashMap<String, u64> {
        if !crate::dynamic::lower::stacked_f8_blocks(d) {
            return std::collections::HashMap::new();
        }
        let stack = |n: &str| crate::weights::member_rows(n).is_some_and(|(t, _, _)| d.scales.contains_key(t) && d.shapes.get(t).is_some_and(|s| s.len() == 3));
        packs
            .iter()
            .filter(|p| !p.parts.is_empty() && p.parts.iter().all(|x| stack(&x.0)))
            .map(|p| {
                let (codes, scales) = ((p.rows() * p.cols) as u64, (p.rows().div_ceil(128) * p.cols.div_ceil(128) * 4) as u64);
                (p.parts[0].0.clone(), codes * crate::dynamic::split::CODED_PCT / 100 + scales)
            })
            .collect()
    }

    /// Each of `nl` layers' bytes of `items` (`packed_items`: a tensor's layer by its name, a bank's tensor's its holder's: `banks`), all of them and besides
    /// its routed experts (a tensor of `.experts.`); a tensor of no layer is the rest's.
    fn layer_items(items: &[(String, u64, u64)], nl: usize, banks: &std::collections::BTreeMap<String, usize>) -> (Vec<u64>, Vec<u64>) {
        let (mut whole, mut dense) = (vec![0u64; nl], vec![0u64; nl]);
        // (a bank's tensors, in no layer's name: its holder's layer's (`Described::bank_tensors`), an item of a tensor's rows by that tensor's name)
        let bank = |n: &str| banks.get(crate::weights::member_rows(n).map_or(n, |(t, _, _)| t)).copied();
        for (n, w, _) in items {
            if let Some(l) = crate::sizes::layer_of(n).or_else(|| bank(n)).filter(|&l| l < nl) {
                whole[l] += w;
                if !n.contains(".experts.") {
                    dense[l] += w;
                }
            }
        }
        (whole, dense)
    }

    /// The level description (`LevelOf`) of the model `c` at `layout`: one reader for every row whose levels the one-GPU route's lossy levels take (`Support::lossy`),
    /// by the model's description (`describe_config`) lowered whole as its loader lowers it (`split::lowered_described`): what a level's save holds of it
    /// (`pack::described`: every matrix in the layout its row's loader packs it in at the level, `Lossy::pack`, a glyd-v7 directory's own bytes where `packed` is
    /// one; the tensors kept as they are), a sequence's states, its rings' keys and values (a sliding window's fixed at the context asked, else LOSSY_CTX, not
    /// below LOSSY_MIN_CTX: `ring_bytes`), its longest context, its row's prompt chunk and page, its row's draft model where one is found or comes with the
    /// download, the smaller download a penguin refusal names (`qat_wren`), its experts where its feed-forwards are the Moe kind's (`experts_of`), and each
    /// layer's bytes for its stages. Refused in the table's words for a level its row does not run (`support::check_in`), in its family's reader's for a config
    /// the engine does not run (`Lossy::reads`), and in its experts' for a level they are not held at.

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn level_of(
        a: &Args,
        model: &str,
        name: &str,
        layout: Layout,
        c: &ModelConfig,
        gen: Option<&str>,
        packed: Option<&Path>,
        asked: Option<usize>,
    ) -> Done<LevelOf> {
        let tag = level_name(layout);
        let row = crate::support::row(crate::support::family_in(c, name)?);
        let Some(lossy) = row.lossy else {
            let rows: Vec<&str> = crate::support::TABLE.iter().filter(|r| r.lossy.is_some()).map(|r| r.name).collect();
            return Err(Refusal::unsupported(
                format!("{name}: the {tag} level on this path takes the {} rows, not the {} one", rows.join(", "), row.name),
                format!("Run it lossless: glyd run {model}"),
            ));
        };
        crate::support::check_in(c, model, name, tag)?;
        let refuse = |e: crate::ffi::Error| Refusal::unsupported(format!("{name}: {}", e.msg), unrun_fix());
        (lossy.reads)(c, gen).map_err(refuse)?;
        let d = crate::runtime::describe::describe_config(c).map_err(refuse)?;
        // (experts stacked a layer in FP8 with an fp32 scale a block, Step5's release: as released at penguin, no block level of them)
        if !matches!(layout, Layout::Tiered | Layout::Twelve) && crate::dynamic::lower::stacked_f8_blocks(&d) {
            return Err(refuse(crate::ffi::Error(crate::dynamic::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY.into())));
        }
        // (a lossy level is a save's: one of experts stacked in one tensor a layer, as stored, turned or with their gate and up rows interleaved (Granite
        // Swash's, Ergo's, Inkling's), holds them a pack an expert, `pack::walk`)
        let max_pos = c.shared.max_position_embeddings.ok_or_else(|| refuse(crate::ffi::Error("no max_position_embeddings".into())))?;
        let low = crate::dynamic::split::lowered_described(&d, c.layers().unwrap_or(0), max_pos).map_err(refuse)?;
        // (its experts at this level, refused where they are not held at it)
        let mut moe = MoeShape::of(&d, c);
        // (the dense engine holds a described family's experts lossless: penguin is a level of theirs, every expert on the GPU or in the expert cache)
        if let Some(x) = moe.as_mut() {
            x.lossless = lossy.lossless_experts;
        }
        if let Some(Err(e)) = moe.as_ref().map(|x| x.place(layout)) {
            let fix = match layout {
                Layout::Hummingbird => format!("Run it at the linnet or kestrel level: glyd run {model}:linnet"),
                _ => format!("Run it at kestrel: glyd run {model}:kestrel"),
            };
            return Err(Refusal::unsupported(format!("{name}: {}", e.msg), fix));
        }
        let (packs, kept) = crate::pack::described(&d, &low).map_err(refuse)?;
        // (a vision tower of stages, `Described::tower`, or the Qwen-VL tower (North's): a save keeps its tensors and the tower reads them from the save
        // for each image, so no GPU holds them between images; what an image takes while it is read is the tower's own room, `tower::Stages::bytes`,
        // `vision::Tower::bytes`)
        let tower: std::collections::BTreeSet<String> = match (d.tower.is_some() || d.desc.vision.is_some(), &d.vision) {
            (true, Some(v)) => v.own.iter().chain(v.blocks.iter().flatten()).flat_map(|(_, s)| s.names()).collect(),
            _ => Default::default(),
        };
        // (the tables its description reads by rows on the host take none of the GPU's memory: the checkpoint's files mapped, the page cache's, as the dynamic
        // route holds them (`tables::off_gpu`): Qwen4's n-gram table and its embedding)
        let host: std::collections::HashSet<String> = crate::dynamic::tables::host_names(c).into_iter().collect();
        let kept: Vec<_> = kept.into_iter().filter(|t| !tower.contains(&t.name) && !host.contains(&t.name)).collect();
        let packs: Vec<_> = packs.into_iter().filter(|p| !p.parts.iter().all(|(n, _)| host.contains(n))).collect();
        let typed = a.pos.get(1).map_or(name, |m| level(m, false).map_or(m.as_str(), |(m, _)| m));
        // (the smaller download a penguin refusal names, its weights at its layout)
        let smaller = match qat_wren(typed).filter(|_| layout == Layout::Tiered) {
            Some(repo) => {
                let at = packed_items(packs.clone(), kept.clone(), None, &|k| lossy.pack.map_or(Layout::Int4H, |f| f(Layout::Int4H, k)))?;
                let weights = at.iter().map(|x| x.1).sum();
                Some(Smaller { repo, level: "wren", what: "Google's QAT checkpoint, bit for bit", weights, draft: lossy.draft })
            }
            None => None,
        };
        // (experts stacked a layer in FP8 with an fp32 scale a block of each expert's matrix, which penguin holds as released (`dynamic::experts::F8`):
        // each expert's matrix the FP8 format's share of its bytes as stored, a byte a weight, and its scales, an fp32 a block; not a bf16 matrix's)
        let as_stored = stored_f8_stacks(&d, &packs);
        // (the matrices the packer packs, which come first in the items: a layer in the computer's memory keeps those there)
        let packable: Vec<bool> = packs.iter().map(Pack35::packable).collect();
        // (none there at a lossless level of a layer's matrices released in FP8, read from the release: the loader refuses them, src/dense_ram.rs
        // `refuse_released_f8`)
        let f8_layer = |p: &Pack35| p.packable() && p.parts.iter().any(|(n, _)| d.scales.contains_key(n) && crate::sizes::layer_of(n).is_some());
        let lossless = matches!(layout, Layout::Tiered | Layout::Twelve);
        let ram_refused = if d.looped.is_some() {
            // (nor of looped depth, whose passes run the same matrices again as other layers: src/dynamic/mod.rs `load_part`)
            Some(crate::runtime::kinds::Looped::RAM_NOT_RUN)
        } else {
            (lossless && packed.is_none() && d.fp8_block.is_some() && packs.iter().any(f8_layer)).then_some(RAM_F8_LOSSLESS)
        };
        let mut items = packed_items(packs, kept, packed, &|k| lossy.pack.map_or(layout, |f| f(layout, k)))?;
        for x in items.iter_mut() {
            if let Some(&w) = as_stored.get(&x.0) {
                x.1 = w;
            }
        }
        let (weights, bf16) = items.iter().fold((0, 0), |(w, b), x| (w + x.1, b + x.2));
        let (whole, dense) = layer_items(&items, low.layers.len(), &d.bank_tensors(low.layers.len()));
        let packs_alone: Vec<(String, u64, u64)> = items.iter().zip(&packable).filter(|(_, p)| **p).map(|(x, _)| x.clone()).collect();
        let ram = layer_items(&packs_alone, low.layers.len(), &Default::default()).1;
        // (a model not on this computer yet comes as its pre-packed repo, which holds its draft model: planned with it, the larger of the two plans)
        let draft_to_come = packed.is_none() && !a.has("no-draft") && levels::draft_repo(typed).is_some(); // (the one rule that says which downloads bring a draft model: src/levels.rs)
        let draft = (lossy.draft > 0 && (draft_dir(a, packed).is_some() || draft_to_come)).then_some(lossy.draft);
        let (rings, per, groups) = ring_bytes(&low, lossy.chunk, asked.unwrap_or(LOSSY_CTX).max(LOSSY_MIN_CTX));
        // (experts every token takes beside the routed ones, Inkling's: the expert cache places none of them, `experts::held`)
        let sink = d.desc.blocks.iter().any(|b| matches!(&b.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.sink > 0));
        // (nor an expert of a bank several layers read, every one of which is on its readers' GPU)
        let banked = !d.bank_reads().is_empty();
        let experts = moe.map(|x| match (sink, banked) {
            (true, _) => Err("the expert cache places no expert every token takes beside the routed ones (shared experts in the router)".to_string()),
            (_, true) => Err(crate::runtime::kinds::Moe::BANK_HELD_NOT_RUN.to_string()),
            _ => x.cache_of(c, layout, weights, &dense).map_err(|e| e.msg),
        });
        // (lossless, a place is the tiered layout's bound (`MoeShape::place`) where the level's items count the experts at its mean bits: the rest is what the
        // layers leave of the weights, the embedding, the head and the final norm, not the weights less the places' bytes of every expert)
        let rest = weights.saturating_sub(whole.iter().sum());
        let experts = experts.map(|x| x.map(|k| if lossless { CacheOf { base: rest, ..k } } else { k }));
        Ok(LevelOf {
            kind: lossy.kind,
            row,
            weights,
            bf16,
            state: low.states.iter().sum::<usize>() as u64,
            rings,
            per,
            groups,
            rings12: crate::dynamic::twelve_bit_rings(&low).into_iter().flatten().collect(),
            max_pos: low.max_pos,
            chunk: lossy.chunk,
            page: lossy.page,
            draft,
            smaller,
            experts,
            layers: Some(LayerBytes { whole, dense, ram, ram_refused, low }),
        })
    }

    /// The rings of the lowered description `l` at `ctx` tokens of context and prompt chunks of `chunk`, each in bf16 and at the 12-bit pages' bytes where they
    /// take it (`twelve_bit_rings`; `[bf16, 12-bit]`): a sequence's bytes of the rings of a sliding window (fixed: the window and a chunk each, or the context where
    /// it is shorter, as the pools give them out: src/dynamic/rows.rs `page`), a token's keys and values in the others, and each pools' group's bf16 bytes a row
    /// (the windowed rings', the others'; a group of none left out: `rows::ring_groups`), whose block 0 is BLOCK of its rows (`rows::SeqRoom::block`): a row a
    /// token's, a compressed ring's an entry's, `ratio` tokens' bytes.
    fn ring_bytes(l: &crate::dynamic::ModelDesc, chunk: usize, ctx: usize) -> ([u64; 2], [u64; 2], Vec<u64>) {
        let pages = crate::dynamic::twelve_bit_rings(l);
        let (mut rings, mut per, mut groups) = ([0u64; 2], [0u64; 2], [0u64; 2]);
        for (r, x) in l.rings.iter().enumerate() {
            let bf16 = x.token_bytes() as u64;
            let at = [bf16, pages[r].map_or(bf16, |k| kv12_token_bytes(k.heads, k.channels, k.one))];
            let held = (crate::dynamic::seq_blocks(Some(x.window + chunk), ctx, 16) * 16) as u64;
            for t in 0..2 {
                if x.window > 0 {
                    rings[t] += held * at[t];
                } else {
                    per[t] += at[t];
                }
            }
            groups[(x.window == 0) as usize] += ((1 + x.values as usize) * x.nk * x.d * 2) as u64;
        }
        (rings, per, groups.into_iter().filter(|&g| g > 0).collect())
    }

    /// The plan of the lossy route's levels, one rule for every model it takes, by what its description says (`level_of`: its weights, its sequences' bytes, its
    /// draft model, its experts): the context asked (refused where its family takes less), the users a server holds (each a sequence of its own in pools of blocks
    /// that hold up to the context of each: src/dynamic/rows.rs `page`), a draft model only for one user (a drafted engine runs one sequence at a time:
    /// `serve_rows`), the keys and values in the executor's 12-bit pages where a server with no draft model asks for them and they reserve no more than bf16
    /// (`one_gpu_pages`), the one-GPU rule (`one_gpu`); where the GPU does not hold the model whole (or `--expert-cache` asks for a cache), its experts in the
    /// computer's memory and their places on the GPU by the one expert-cache rule (`expert_cache_with`: every user's context first, the engine's work next, the
    /// places what is left), at least a step's choices and as many again a layer (a step's choices where the cache's GPU memory is asked). Refused in one form
    /// (`too_big`), naming a smaller download where one fits, and why the experts in the computer's memory do not help.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lossy_plan_inner(
        a: &Args,
        model: &str,
        layout: Layout,
        c: &ModelConfig,
        gen: Option<&str>,
        free: u64,
        gpu: &str,
        packed: Option<&Path>,
        host: Option<u64>,
        devs: &[Target],
    ) -> Done<LoadPlan> {
        let name = crate::levels::short_name(model);
        let tag = level_name(layout);
        let asked = if a.has("context") || a.has("ctx") { Some(a.either("context", "ctx", 0usize)?) } else { None };
        let lv = level_of(a, model, &name, layout, c, gen, packed, asked)?;
        crate::support::context_check(&name, lv.row, lv.max_pos, asked)?;
        // (its layers in stages at this level: where its row cuts them and its loader loads a stage, `LevelOf::layers`; the GPUs, this one where none are given)
        let stages = lv.layers.as_ref().filter(|_| lv.row.split_levels.contains(&tag));
        let one = [Target { ordinal: 0, name: gpu.to_string(), cc: (0, 0), total: free, free, host, cublas: None }];
        let devs = if devs.is_empty() { &one[..] } else { devs };
        if a.flag("split").is_some() {
            let Some(cut) = stages else {
                return Err(Refusal::unsupported(
                    format!("{name} ({}) loads on one GPU at {tag}: its layers are not cut over GPUs at this level", lv.row.name),
                    "Leave out --split",
                ));
            };
            return lossy_chosen(a, &name, layout, &lv, cut, c, devs, asked);
        }
        // (served, the executor gives each of --users a sequence of its own in pools of blocks that hold up to the context of each (src/dynamic/rows.rs `page`): the
        // plan counts them. Measured on an A100: Qwen3.5-0.8B served to 8 took 5,054 MiB, planned for one at 3,037)
        let users = users_asked(a)?;
        // (a drafted engine runs one sequence at a time (src/dynamic/rows.rs `serve_rows`): a plan of more users than one holds them with no draft model, and the
        // loader loads none (src/cli.rs `open_lossy` drafts where the plan has a draft model))
        let draft = lv.draft.filter(|_| users == 1).unwrap_or(0);
        // (a server's keys and values in the executor's 12-bit pages where GLYD_KV=lossless asks for them, it has no draft model and its description has rings they
        // take, by its attention kinds: those rings at the pages' bytes a token, the others bf16, and what their pools spend once; taken by `one_gpu_pages`' rule)
        let twelve = twelve_pages(a) && draft == 0 && !lv.rings12.is_empty();
        let (n, pages) = (lv.needs(layout, users, false, served(a), draft), twelve.then(|| lv.needs(layout, users, true, served(a), draft)));
        let fitted = one_gpu_pages(&n, pages.as_ref(), free, asked, gpu);
        // (the flags of the experts in the computer's memory: refused for a description with none)
        let not_here = |flag: &str| {
            Refusal::new(format!("{flag}: {name} has no experts to keep in the computer's memory"), "It is for a model with experts, which it keeps there")
        };
        let cache = cache_flag(a)?;
        if cache.is_some() && lv.experts.is_none() {
            return Err(not_here("--expert-cache"));
        }
        let host_asked = host_flag(a)?;
        if host_asked.is_some() && lv.experts.is_none() {
            return Err(not_here("--host-memory"));
        }
        let mut also = String::new();
        // (a GPU that does not hold it whole, of a machine of several: its layers in stages over them, as the dynamic route cuts them, before its experts go to the
        // computer's memory with places on one GPU; not where --expert-cache asks for one GPU's cache)
        if let (Some(cut), true) = (stages, fitted.is_err() && cache.is_none() && devs.len() > 1) {
            match lossy_stages(&lv, cut, layout, c, devs, asked, host, host_asked) {
                Ok(p) => return Ok(p),
                Err(why) => also = format!("; in stages over its {} GPUs {why}", devs.len()),
            }
        }
        // (at penguin too, where the dense engine holds the experts lossless: the expert cache holds them as it holds the release's on the dynamic route, each
        // stack's tiered pack cut per expert, every one in the computer's memory and copied to a place as the router asks: src/dynamic/experts.rs `held`)
        if let Some(src) = lv.experts.as_ref().filter(|_| fitted.is_err() || cache.is_some()) {
            // (its context the one asked, else LOSSY_CTX, every one of its users holding it)
            let ctx = asked.unwrap_or(LOSSY_CTX).min(lv.max_pos.max(LOSSY_MIN_CTX));
            match src
                .as_ref()
                .map_err(String::clone)
                .and_then(|src| experts_in_ram(src, n.kv(n.users as u64, ctx), layout, free, host, cache, host_asked, gpu).map(|plan| (plan, src)))
            {
                Ok((plan, src)) => {
                    let p = LoadPlan { experts: Some(plan), ..n.plan_at(ctx, n.chunks[0], free, gpu) };
                    // (lossless, its weights are the experts as the cache holds them, each a place's bytes, and the rest: the GPU's are the rest and the places)
                    return Ok(if plan.copied { LoadPlan { weights: src.base + src.dense.iter().sum::<u64>() + src.all, ..p } } else { p });
                }
                Err(why) if cache.is_some() => {
                    return Err(Refusal::unsupported(
                        format!("{name} at the {tag} level with --expert-cache: {why}"),
                        "Close programs that use the GPU (nvidia-smi lists them), ask for a smaller cache, or use a GPU or a computer with more memory",
                    ))
                }
                Err(why) => also = format!("; {why}{also}"),
            }
        }
        let mut dense_why = None;
        // (a dense model its one GPU does not hold at this level, down to the shortest context: its last layers' matrices in the computer's memory, where
        // its row's loader keeps them there (`Route::dense_in_ram`; #636), on the GPU the one-GPU rule plans on, the freest: of a machine of one GPU, or of
        // several where its row does not cut its layers over them at this level (stages over several GPUs, each with layers there, are not planned))
        let main = devs.iter().min_by_key(|t| std::cmp::Reverse(t.free));
        let one_gpu = devs.len() == 1 || stages.is_none();
        let ram = lv.layers.as_ref().filter(|_| lv.row.route.dense_in_ram && one_gpu);
        if let (Err(_), Some(cut), None, Some(t)) = (&fitted, ram, lv.experts.as_ref(), main) {
            match cut.ram_refused {
                // (none may be there at this level (looped depth; a lossless level of matrices released in FP8): the computer's memory is not what it lacks)
                Some(why) => dense_why = Some((why.to_string(), false)),
                None => match dense_in_ram(&n, pages.as_ref(), &cut.ram, free, asked, gpu, t.ordinal, host, served(a)) {
                    Ok(p) => return Ok(p),
                    Err(why) => dense_why = Some((why, true)),
                },
            }
        }
        fitted.map_err(|s| {
            // (a level that does not fit, of a model with a smaller download that does: that one first, with its draft model, at the shortest context a plan takes)
            let alt = lv.smaller.as_ref().and_then(|d| {
                let need = d.weights + n.per_seq + d.draft + LOSSY_WORK + reserve_of(free) + LOSSY_MIN_CTX as u64 * n.per_token;
                (need <= free)
                    .then(|| format!("glyd run {} fits: the {} level, about {} at {LOSSY_MIN_CTX} tokens of context ({})", d.repo, d.level, gib(need), d.what))
            });
            // (the need is one sequence's: the scheduler takes fewer users where the room holds fewer, `Needs::fewer`)
            let mut r = too_big(&name, tag, gpu, free, 1, &s, asked, draft > 0, alt);
            if !also.is_empty() {
                r.what += &also;
                r.fix = "Close programs that use the GPU (nvidia-smi lists them) or the computer's memory, or use a GPU or a computer with more memory".into();
            }
            match &dense_why {
                Some((why, memory)) => dense_refused(r, why, *memory),
                None => r,
            }
        })
    }

    /// A one-GPU refusal `r` of a dense model, with why its last layers' matrices in the computer's memory (`dense_in_ram`) do not load it either, said after
    /// the GPU's: a shorter context the GPU holds stays the fix where there is one; else, where it was the room for those layers that was short
    /// (`memory`), the computer's memory is part of what to free.
    fn dense_refused(mut r: Refusal, why: &str, memory: bool) -> Refusal {
        r.what += &format!("; {why}");
        if memory && !r.fix.starts_with("Ask for less") {
            r.fix = "Close programs that use the GPU (nvidia-smi lists them) or the computer's memory, or use a GPU or a computer with more memory".into();
        }
        r
    }

    /// What a server's plan of a dense model with its last layers in the computer's memory (`dense_in_ram`) keeps free beside the reserve. Its plan is the
    /// tightest the GPU holds (the fewest layers there), and the executor's pools keep 512 MiB of the GPU free beside what the plan gives them
    /// (src/dynamic/rows.rs `page`): on the RTX 4080 SUPER, Qwen3.8-27B at wren for 4 users took 0.36 GiB at its load beyond its weights, its work and its
    /// first sequence's states, and its pools were refused 97 MB short.
    const DENSE_SERVED_KEEP: u64 = 512 << 20;

    /// A dense model larger than its one GPU's memory at a level (#636): the last layers' packed matrices in the computer's memory (`ram`: each layer's
    /// bytes that can be there, `LayerBytes::ram` of a lossy route's level, `dense_layer_ram` of the plain dense kind's), each copied into one slot on the
    /// GPU before it runs (src/dense_ram.rs: the mechanism the dynamic route has for the layers beside a mixture's experts, bit for bit the model on the
    /// GPU, at penguin's lossless packs as at a lossy level's), as few layers as let the one-GPU rule (`one_gpu_pages`) plan the rest: the level's needs `n`
    /// (`pages`: with its keys and values in 12-bit pages, where they are asked for) with the weights the GPU then holds, the other layers' and the slot
    /// (the largest such layer's bytes), and no draft model. So the context, the users and their keys, values and states are that rule's, as any one-GPU
    /// plan's: the context asked, else what the room holds once the fewest layers are there, not below the rule's least. The computer's memory is held
    /// to the experts' rule (`host_keep`: the layers there, the server's own besides them and the margin kept for the system; `host` None: it does not
    /// say, and is taken to have enough). A server's plan keeps `DENSE_SERVED_KEEP` more of the GPU free. The plan, or why not in words with the figures.
    #[allow(clippy::too_many_arguments)]
    fn dense_in_ram(
        n: &Needs,
        pages: Option<&Needs>,
        ram: &[u64],
        free: u64,
        asked: Option<usize>,
        gpu: &str,
        ordinal: i32,
        host: Option<u64>,
        served: bool,
    ) -> Result<LoadPlan, String> {
        let nl = ram.len();
        let keep = if served { DENSE_SERVED_KEEP } else { 0 };
        // (the last `k` layers there: their bytes off the GPU, one slot of the largest of them on it)
        let moved = |k: usize| {
            let m = &ram[nl - k..];
            (m.iter().sum::<u64>(), m.iter().copied().max().unwrap_or(0))
        };
        let on_gpu = |k: usize| {
            let (all, slot) = moved(k);
            n.weights.saturating_sub(all) + slot
        };
        // (a server's pools hold every user's states and one user's context at the least (src/dynamic/rows.rs `page`), where the one-GPU rule takes one
        // user's where the room holds no more: as few layers there as leave the room for that. On the RTX 4080 SUPER, Qwen3.8-27B served to 4 at wren with
        // the fewest layers the rule took was refused at its pools, 0 MiB of them beside the states)
        let at = |k: usize| {
            let with = |x: &Needs| Needs { weights: on_gpu(k), draft: 0, ..x.clone() };
            one_gpu_pages(&with(n), pages.map(with).as_ref(), free.saturating_sub(keep), asked, gpu).and_then(|p| {
                let x = if p.kv12 { pages.unwrap_or(n) } else { n };
                let least = x.kv(1, p.context) + (x.users.max(1) as u64 - 1) * x.per_seq;
                match p.kv >= least {
                    true => Ok(p),
                    false => Err(Short { need: p.gpu_total() - p.kv + least, at: p.context, most: 0 }),
                }
            })
        };
        let Some((k, mut p)) = (1..=nl).filter(|&k| moved(k).1 > 0).find_map(|k| at(k).ok().map(|p| (k, p))) else {
            // (what it needs where the GPU holds the least of it)
            return Err(match (1..=nl).min_by_key(|&k| on_gpu(k)).map(at) {
                Some(Err(s)) => {
                    format!("with every layer's matrices in the computer's memory it needs about {} of GPU memory at {} tokens of context", gib(s.need), s.at)
                }
                _ => "its layers have no packed matrices to keep in the computer's memory".to_string(),
            });
        };
        let (all, _) = moved(k);
        if let Some(h) = host.filter(|&h| all + super::host_keep(all) > h) {
            return Err(format!(
                "with its last {k} layers' matrices in the computer's memory it needs {} of the computer's memory ({} of them, {} the server's own besides \
                 them and {} kept for the system, which --host-margin GIB sets), and this computer has {} free",
                gib(all + super::host_keep(all)),
                gib(all),
                gib(super::host_own(all)),
                gib(super::host_margin()),
                gib(h)
            ));
        }
        p.weights = n.weights;
        calibrated(&mut p, free, keep);
        p.spread = Some(crate::plan::Spread {
            cuts: Vec::new(),
            devices: vec![ordinal],
            across: false,
            coded: false,
            twelve: false,
            places: Vec::new(),
            experts_per_layer: 0,
            host_bytes: 0,
            host_per_stage: vec![0],
            gpu_bytes: on_gpu(k),
            dense: k,
            dense_bytes: all,
            tables: 0,
            stage_bytes: vec![on_gpu(k) + p.kv],
        });
        Ok(p)
    }

    /// A lossy level's layers cut into stages over the GPUs `devs` by the dynamic route's rule (`size_dynamic_held`'s): each GPU's room its free memory less the
    /// reserve and the lossy engine's work (each stage is one engine); each layer its bytes at the level and its share of one sequence's keys, values and states
    /// at the context (`rows::layer_rooms`: stages hold one sequence, as the dynamic route's do), the rest (the embedding, the head) half with the first stage
    /// and half with the last, a stage beginning only where one may (`stage_starts`); every expert on the GPUs where they hold them (`plan_cuts_at`), else the
    /// experts in the computer's memory (`host` free, `asked_host` given) and each stage's places of them by the one expert-cache rule (`expert_cache_with` over
    /// the GPUs' rooms), at least a step's choices and as many again a layer. The context the one asked, else LOSSY_CTX (the model's longest where shorter) and
    /// its halves down to LOSSY_MIN_CTX: the longest that fits. The plan, or why not in words with the figures.
    #[allow(clippy::too_many_arguments)]
    fn lossy_stages(
        lv: &LevelOf,
        cut: &LayerBytes,
        layout: Layout,
        c: &ModelConfig,
        devs: &[Target],
        asked: Option<usize>,
        host: Option<u64>,
        asked_host: Option<u64>,
    ) -> Result<LoadPlan, String> {
        let nl = cut.whole.len();
        let room: Vec<(i32, u64)> = devs.iter().map(|t| (t.ordinal, t.free.saturating_sub(LOSSY_WORK + reserve_of(t.free)))).collect();
        let (starts, rest) = (stage_starts(c, nl), lv.weights.saturating_sub(cut.whole.iter().sum()));
        let top = LOSSY_CTX.min(lv.max_pos.max(LOSSY_MIN_CTX));
        let tries: Vec<usize> = match asked {
            Some(x) => vec![x],
            None => std::iter::successors(Some(top), |&x| (x / 2 >= LOSSY_MIN_CTX).then_some(x / 2)).collect(),
        };
        let (free, fixed) = (devs.iter().map(|t| t.free).sum::<u64>(), devs.iter().map(|t| LOSSY_WORK + reserve_of(t.free)).sum::<u64>());
        let mut why = String::new();
        for ctx in tries {
            let kv = crate::dynamic::layer_rooms(&cut.low, ctx, lv.chunk);
            let per: Vec<u64> = cut.whole.iter().zip(&kv).map(|(w, k)| w + k).collect();
            if let Some((cuts, devices)) = plan_cuts_at(&per, rest, &room, &starts) {
                return Ok(staged(lv, cut, layout, ctx, &kv, devs, cuts, devices, None));
            }
            let seq = kv.iter().sum::<u64>();
            let Some(src) = lv.experts.as_ref() else {
                why = format!("it needs about {} of GPU memory at {ctx} tokens of context, and they have {} free", gib(lv.weights + seq + fixed), gib(free));
                continue;
            };
            let src = src.as_ref().map_err(String::clone)?;
            let least = 2 * src.top_k;
            let ask = CacheAsk { least: Some(least), ram_least: Some(least), host_memory: asked_host };
            match expert_cache_with(src, ask, &room, &kv, host) {
                Ok(k) => return Ok(staged(lv, cut, layout, ctx, &kv, devs, k.cuts.clone(), k.devices.clone(), Some((src, k)))),
                Err(CacheShort::Memory { free: h }) => {
                    why =
                        format!("with its experts in the computer's memory it needs {}, and this computer has {} free", super::host_need_words(src.all), gib(h))
                }
                Err(CacheShort::Asked { ram, free: h }) => {
                    why = format!(
                    "--host-memory {}: the computer has {} free and keeps {} of them for the system (--host-margin GIB sets that) and {} for the server's own",
                    gib(ram),
                    gib(h),
                    gib(super::host_margin()),
                    gib(super::host_own(ram))
                )
                }
                Err(_) => {
                    let need = src.base + src.dense.iter().sum::<u64>() + seq + fixed + src.places_bytes(0..src.moe.len(), least);
                    why = format!(
                        "with its experts in the computer's memory it needs at least {} of GPU memory at {ctx} tokens of context (and {} of the computer's), and they have {} free",
                        gib(need),
                        gib(src.all + super::host_keep(src.all)),
                        gib(free)
                    )
                }
            }
        }
        Err(why)
    }

    /// `--split CUTS [--devices GPUS]` at a lossy level whose layers are cut (`lossy_plan_inner`): the layers before each cut on the GPUs named in order
    /// (`split::split_args`: GPU 0 for each where none are named; a GPU named twice holds both stages), every expert on them, one sequence at the context asked
    /// (else LOSSY_CTX, the model's longest where shorter); refused in words where the cuts are not inside the layers in order with one GPU more than cuts, a
    /// stage begins at a layer that takes a part of one before it (`stage_starts`), a GPU is not this machine's, or a GPU's stages take more than its room.
    #[allow(clippy::too_many_arguments)]
    fn lossy_chosen(
        a: &Args,
        name: &str,
        layout: Layout,
        lv: &LevelOf,
        cut: &LayerBytes,
        c: &ModelConfig,
        devs: &[Target],
        asked: Option<usize>,
    ) -> Done<LoadPlan> {
        let (cuts, devices) = crate::dynamic::split::split_args(a).map_err(|e| Refusal::new(e.msg, "--split 31 --devices 0,1"))?;
        let nl = cut.whole.len();
        if devices.len() != cuts.len() + 1 || cuts.windows(2).any(|w| w[0] >= w[1]) || cuts.iter().any(|&x| x == 0 || x >= nl) {
            return Err(Refusal::new(
                format!("--split {cuts:?} --devices {devices:?} over {nl} layers: ascending cuts inside the layers, one GPU more than cuts"),
                "--split 31 --devices 0,1: the layers before 31 on GPU 0, the rest on GPU 1",
            ));
        }
        let starts = stage_starts(c, nl);
        if let Some(l) = cuts.iter().copied().find(|&l| !starts.get(l).copied().unwrap_or(true)) {
            let firsts = (1..nl).filter(|&l| starts.get(l).copied().unwrap_or(true)).take(6).map(|l| l.to_string()).collect::<Vec<_>>().join(", ");
            let why = if crate::dynamic::lower_comp::shares_parts(c) {
                crate::dynamic::lower_comp::split_apart_parts(l)
            } else {
                crate::dynamic::lower::split_apart_picks(l)
            };
            return Err(Refusal::unsupported(why, format!("A stage may begin at: {firsts}")));
        }
        if let Some(d) = devices.iter().find(|d| !devs.iter().any(|t| t.ordinal == **d)) {
            return Err(Refusal::new(format!("--devices: there is no GPU {d} here"), "Name the GPUs nvidia-smi lists"));
        }
        let ctx = asked.unwrap_or(LOSSY_CTX.min(lv.max_pos.max(LOSSY_MIN_CTX)));
        let kv = crate::dynamic::layer_rooms(&cut.low, ctx, lv.chunk);
        let rest = lv.weights.saturating_sub(cut.whole.iter().sum());
        let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        // (each GPU's stages: their layers' bytes and their share of the sequence, the rest half with the first and half with the last)
        for t in devs.iter().filter(|t| devices.contains(&t.ordinal)) {
            let on = devices.iter().filter(|&&d| d == t.ordinal).count() as u64;
            let held: u64 = (0..devices.len())
                .filter(|&k| devices[k] == t.ordinal)
                .map(|k| {
                    let (from, to) = (bounds[k], bounds[k + 1]);
                    (from..to).map(|l| cut.whole[l] + kv[l]).sum::<u64>()
                        + if k == 0 { rest / 2 } else { 0 }
                        + if k + 1 == devices.len() { rest - rest / 2 } else { 0 }
                })
                .sum();
            // (each stage its own engine's work: a GPU named twice holds two)
            let room = t.free.saturating_sub(on * LOSSY_WORK + reserve_of(t.free));
            if held > room {
                return Err(Refusal::unsupported(
                    format!(
                        "{name} at the {} level cut before {cuts:?}: GPU {} takes about {} of its stages' weights and sequence at {ctx} tokens of context, and has {} for them",
                        level_name(layout),
                        t.ordinal,
                        gib(held),
                        gib(room)
                    ),
                    "Cut elsewhere, or leave out --split: the plan cuts the layers as the GPUs hold them",
                ));
            }
        }
        Ok(staged(lv, cut, layout, ctx, &kv, devs, cuts, devices, None))
    }

    /// The plan of a lossy level in stages (`lossy_stages`, `lossy_chosen`): stage k the layers from its cut on `devices[k]`, one sequence of `ctx` tokens (`kv`
    /// each layer's share), each GPU the lossy engine's work and the reserve; every expert on the GPUs, or (`cached`: its source and the rule's plan) in the
    /// computer's memory and each stage's places of them.
    #[allow(clippy::too_many_arguments)]
    fn staged(
        lv: &LevelOf,
        cut: &LayerBytes,
        layout: Layout,
        ctx: usize,
        kv: &[u64],
        devs: &[Target],
        cuts: Vec<usize>,
        devices: Vec<i32>,
        cached: Option<(&CacheOf, Cached)>,
    ) -> LoadPlan {
        let used: Vec<&Target> = devs.iter().filter(|t| devices.contains(&t.ordinal)).collect();
        let seq = kv.iter().sum::<u64>();
        let routed: Vec<u64> = cut.whole.iter().zip(&cut.dense).map(|(w, d)| w.saturating_sub(*d)).collect();
        let (gpu_bytes, experts, places, per_layer, host_bytes) = match &cached {
            Some((src, k)) => {
                (k.on_gpus.saturating_sub(seq), Some(src.plan(k.places.iter().min().copied().unwrap_or(0), false, k.ram)), k.places.clone(), k.experts, k.all)
            }
            None => (lv.weights, None, Vec::new(), 0, 0),
        };
        // (each stage's bytes: its layers' at the level with their share of the sequence, the rest half with the first and half with the last; where the
        // experts are in the computer's memory, its layers' weights besides them and its places of them)
        let stage_bytes = match &cached {
            Some((src, k)) => {
                let dense: Vec<u64> = src.dense.iter().zip(kv).map(|(d, s)| d + s).collect();
                let mut b = crate::plan::stage_bytes_of(&dense, src.base, &cuts, devices.len());
                let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(dense.len())).collect();
                for (s, w) in bounds.windows(2).enumerate().take(b.len()) {
                    b[s] += src.places_bytes(w[0]..w[1], k.places.get(s).copied().unwrap_or(0));
                }
                b
            }
            None => {
                let per: Vec<u64> = cut.whole.iter().zip(kv).map(|(w, s)| w + s).collect();
                crate::plan::stage_bytes_of(&per, lv.weights.saturating_sub(cut.whole.iter().sum()), &cuts, devices.len())
            }
        };
        LoadPlan {
            kind: lv.kind,
            family: lv.row.name,
            level: level_name(layout),
            layout,
            context: ctx,
            users: 1,
            chunk: lv.chunk,
            weights: lv.weights,
            bf16: lv.bf16,
            kv: seq,
            kv12: false,
            // (each stage its engine's work: a GPU named twice works for two)
            work: devices.len() as u64 * LOSSY_WORK,
            draft: 0,
            reserve: used.iter().map(|t| reserve_of(t.free)).sum(),
            free: used.iter().map(|t| t.free).sum(),
            gpu: used.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "),
            experts,
            spread: Some(crate::plan::Spread {
                host_per_stage: stage_shares(&routed, &cuts, host_bytes),
                cuts,
                devices,
                across: false,
                coded: false,
                twelve: false,
                places,
                experts_per_layer: per_layer,
                host_bytes,
                gpu_bytes,
                dense: 0,
                dense_bytes: 0,
                tables: 0,
                stage_bytes,
            }),
        }
    }

    /// A lossy level's experts in the computer's memory (`src`) and their places on its one GPU of `free` bytes free, by the one expert-cache rule
    /// (`expert_cache_with`): its users' keys, values and states `kv` first, the engine's work and the reserve next, the places what is left (or `cache` bytes of
    /// the GPU's, `--expert-cache`), at least a step's choices and as many again a layer (a step's choices for an asked cache); every expert in the computer's
    /// memory (`host` free; None: it does not say, and is taken to have enough), or at the hummingbird level what it holds (`asked_host`: `--host-memory`), the
    /// packed directory the rest, at least a step's choices in each width of each layer. At the lossless level (penguin, the dense engine's experts) the
    /// misses are copied in, never computed by the host (`CachePlan::copied`). The cache's plan, or why not in words.
    #[allow(clippy::too_many_arguments)]
    fn experts_in_ram(
        src: &CacheOf,
        kv: u64,
        layout: Layout,
        free: u64,
        host: Option<u64>,
        cache: Option<u64>,
        asked_host: Option<u64>,
        gpu: &str,
    ) -> Result<CachePlan, String> {
        let k = src.top_k;
        // (the weights besides the experts: each layer's and the rest)
        let held = src.base + src.dense.iter().sum::<u64>();
        let rest = held + LOSSY_WORK + reserve_of(free) + kv;
        let least = if cache.is_some() { k } else { 2 * k };
        let need = rest + src.places_bytes(0..src.moe.len(), least);
        if let Some(b) = cache.filter(|&b| rest.saturating_add(b) > free) {
            return Err(format!(
                "a cache of {} for the experts and the {} the rest of the model takes are more than the {gpu}'s {} free",
                gib(b),
                gib(rest),
                gib(free)
            ));
        }
        let room = cache.map_or(free.saturating_sub(LOSSY_WORK + reserve_of(free)), |b| held + kv + b);
        let (host_need, least_ram) = (src.all + super::host_keep(src.all), src.places_bytes(0..src.moe.len(), 2 * k));
        let ask = CacheAsk { least: Some(least), ram_least: Some(2 * k), host_memory: asked_host };
        let mut kvs = vec![0; src.dense.len().max(1)];
        kvs[0] = kv;
        // (a lossless level's experts, each a tiered pack, are copied to a place as they are read: no host computes them, src/tiering.rs `cached_tiered`)
        let copied = matches!(layout, Layout::Tiered | Layout::Twelve);
        match expert_cache_with(src, ask, &[(0, room)], &kvs, host) {
            Ok(c) => Ok(CachePlan { copied, ..src.plan(c.places.first().copied().unwrap_or(0), layout == Layout::Hummingbird, c.ram) }),
            Err(CacheShort::Gpu) => Err(format!(
                "with its experts in the computer's memory it needs at least {} of GPU memory (and {} of the computer's)",
                gib(need),
                gib(if src.disk { least_ram + super::host_keep(least_ram) } else { host_need })
            )),
            Err(CacheShort::Memory { free: h }) => Err(format!(
                "with its experts in the computer's memory it needs {} besides at least {} of GPU memory, and this computer has {} free",
                super::host_need_words(src.all),
                gib(need),
                gib(h)
            )),
            Err(CacheShort::Asked { ram, free: h }) => {
                Err(format!("--host-memory {}: the computer has {} free and keeps {} of them for the system (--host-margin GIB sets that) and {} for the server's own", gib(ram), gib(h), gib(super::host_margin()), gib(super::host_own(ram))))
            }
            Err(CacheShort::Held { ram, least }) => Err(format!(
                "with its experts read from the disk it needs at least {} of the computer's memory for them ({} for a step's choices in each width of each layer), and {} are to be given",
                gib(least + super::host_keep(least)),
                gib(least),
                gib(ram)
            )),
        }
    }

    /// The experts of a description as a lossy level holds them (`MoeShape::of`): which layers have a block of the Moe kind, a layer's experts and a token's, an
    /// expert's two matrices' shapes (its first's rows: twice its width inside where it is gated; the width it reads: its latent's where it works in one, else the
    /// model's), and whether the release stores them quantized, each matrix with its scales (`Described::scales`).
    pub(crate) struct MoeShape {
        moe: Vec<bool>,
        experts: usize,
        top_k: usize,
        inter: usize,
        width: usize,
        gated: bool,
        latent: usize,
        scaled: bool,
        /// Whether its loader holds its experts lossless at penguin (the dense engine's, `dynamic::dense`: the described layers'), on the GPU or in the
        /// expert cache's places, so a place has bytes at that level too; set by the level's sizing (`level_of`).
        lossless: bool,
        /// Each layer's own count of experts, their width inside and the width they read, where the layers of experts are not all alike (a puzzle
        /// Nemotron-H's `block_configs`: Nemotron 3.5 Bolt's); empty where they are, and `experts`, `inter` and `width` are every layer's. Where they
        /// differ `experts` is the most a layer has, and `inter` and `width` the last layer's.
        own: Vec<Option<(usize, usize, usize)>>,
    }

    impl MoeShape {
        /// The experts of the description `d` of the config `m` (its layers `num_hidden_layers`, each a share of the blocks), each block of the Moe kind's
        /// matrices by its second's shape (`experts_down`: [the width it reads, its width inside]); None where it has none.
        pub(crate) fn of(d: &crate::runtime::describe::Described, m: &ModelConfig) -> Option<MoeShape> {
            use crate::runtime::describe::Source;
            use crate::runtime::kinds::{Body, Ffn};
            let (nl, nb) = (m.layers().unwrap_or(0), d.desc.blocks.len().max(1));
            let mut x = MoeShape {
                moe: vec![false; nl],
                experts: 0,
                top_k: 0,
                inter: 0,
                width: 0,
                gated: false,
                latent: 0,
                scaled: false,
                lossless: false,
                own: Vec::new(),
            };
            let mut own = vec![None; nl];
            let mut seen = false;
            for (b, (blk, roles)) in d.desc.blocks.iter().zip(&d.blocks).enumerate() {
                let Body::Ffn(Ffn::Moe(e)) = &blk.body else { continue };
                // (a bank several layers read is its holder's layer's experts, once: its readers hold none, `Moe::experts_from`)
                if e.experts_from.is_some() {
                    continue;
                }
                if let Some(f) = x.moe.get_mut(b * nl / nb) {
                    *f = true;
                }
                (x.experts, x.top_k, x.gated, x.latent) =
                    (x.experts.max(e.experts), x.top_k.max(e.router.top_k), e.expert.gated, e.latent.as_ref().map_or(0, |l| l.dim));
                // (its second matrix [the width it reads, its width inside]: a tensor an expert's, or an expert's rows of a stack of every expert's, as stored
                // (Granite Swash's), turned (Ergo's) or with its gate and up rows interleaved (Inkling's): `describe::stack_members`)
                let shape = |n: &str| d.shapes.get(n).cloned();
                let down = roles.iter().find(|(r, _)| r == "experts_down").and_then(|(_, s)| match s {
                    Source::Experts(v) => v.first().and_then(|t| t.first()).and_then(|n| d.shapes.get(n)).and_then(|s| Some((*s.first()?, *s.get(1)?))),
                    s => crate::runtime::describe::stack_members(s, &shape, e.experts)
                        .ok()
                        .flatten()
                        .and_then(|v| crate::weights::member_shape(v.first()?.first()?, &shape)),
                });
                if let Some((w, i)) = down {
                    (x.width, x.inter) = (w, i);
                    if let Some(o) = own.get_mut(b * nl / nb) {
                        *o = Some((e.experts, i, w));
                    }
                }
                // (stored quantized: every matrix of an expert, the first's as each's, with its scales)
                let scaled = roles.iter().filter(|(r, _)| r.starts_with("experts_")).all(|(_, s)| match s {
                    Source::Experts(v) => v.first().is_some_and(|e| e.iter().all(|n| d.scales.contains_key(n))),
                    _ => false,
                });
                x.scaled = scaled && (x.scaled || !seen);
                seen = true;
            }
            // (layers that are not all alike: each its own, where every layer of experts gave its shape)
            let mut sorts = own.iter().flatten();
            let first = sorts.next();
            if sorts.any(|o| Some(o) != first) && x.moe.iter().zip(&own).all(|(&m, o)| m == o.is_some()) {
                x.own = own;
            }
            x.moe.contains(&true).then_some(x)
        }

        /// Whether its layers of experts are not all alike: each sized by its own count and widths.
        pub(crate) fn differ(&self) -> bool {
            !self.own.is_empty()
        }

        /// Each layer's count of experts and an expert's bytes at `layout` where the layers differ (none where it has no experts); empty where they are
        /// all alike.
        pub(crate) fn places_own(&self, layout: Layout) -> crate::ffi::Result<Vec<(usize, u64)>> {
            self.own
                .iter()
                .map(|o| match *o {
                    Some((experts, inter, width)) => {
                        Ok((experts, MoeShape { experts, inter, width, own: Vec::new(), moe: Vec::new(), ..*self }.place(layout)?))
                    }
                    None => Ok((0, 0)),
                })
                .collect()
        }

        /// An expert's bytes at `layout`, a place of the cache: its two matrices as the block layout packs them (`moe::expert_strides`; the second in its row
        /// layout takes the same bytes), at the hummingbird level the mean of the recipe's (its kernels take experts on a latent of 128 to 1,024, a power of two);
        /// at any other layout an error that says so.
        pub(crate) fn place(&self, layout: Layout) -> crate::ffi::Result<u64> {
            let tag = match layout {
                // (its packs, its directory's index and its places hold one count and one width for every layer)
                Layout::Hummingbird if self.differ() => return crate::ffi::err(crate::runtime::kinds::Mamba2::MOE_LAYERS_DIFFER_HB_NOT_RUN),
                Layout::Hummingbird if !(self.latent.is_power_of_two() && (128..=1024).contains(&self.latent)) => {
                    return crate::ffi::err(format!(
                        "the hummingbird level takes experts on a latent of 128 to 1,024; this model's experts read its width of {}",
                        self.width
                    ))
                }
                Layout::Hummingbird => return crate::moe_hb::expert_bytes_mean(self.experts, self.inter, self.latent),
                // (lossless: its two matrices' bf16 bytes at the share the penguin level's packing leaves of them, as the other matrices are counted)
                Layout::Tiered if self.lossless => {
                    let up = if self.gated { 2 * self.inter } else { self.inter };
                    return Ok(2 * (up * self.width + self.width * self.inter) as u64 * crate::dynamic::split::TIERED_PCT / 100);
                }
                Layout::Int6 => glyd_gpu::pack::INT6_TAG,
                Layout::Int5 => glyd_gpu::pack::INT5_TAG,
                Layout::Int4 => glyd_gpu::pack::INT4_TAG,
                other => {
                    return crate::ffi::err(format!(
                        "its experts are held at the kestrel, linnet and wren levels on this path, not in the {} layout",
                        other.name()
                    ))
                }
            };
            let up = if self.gated { 2 * self.inter } else { self.inter };
            let ((ud, us), (dd, ds)) = (crate::moe::expert_strides(tag, up, self.width)?, crate::moe::expert_strides(tag, self.width, self.inter)?);
            Ok(ud + us + dd + ds)
        }

        /// An expert's bytes as a loader that packs each expert itself holds it (`ExpertCache::Packed`): its two matrices in each layout of `tags`, the largest
        /// (the layout its scales allow is the load's); an error where the release does not store them quantized with their scales, the form such a loader
        /// packs from.
        pub(crate) fn packed(&self, tags: &[u32]) -> crate::ffi::Result<u64> {
            if !self.scaled {
                return crate::ffi::err("its loader packs experts released quantized, each matrix with its scales, and this model's experts are not");
            }
            let up = if self.gated { 2 * self.inter } else { self.inter };
            let mut most = 0;
            for &tag in tags {
                let ((ud, us), (dd, ds)) = (crate::moe::expert_strides(tag, up, self.width)?, crate::moe::expert_strides(tag, self.width, self.inter)?);
                most = most.max(ud + us + dd + ds);
            }
            Ok(most)
        }

        /// Its experts at `layout` as the one expert-cache rule takes them (`expert_cache_with`): a place's bytes (`place`), every expert's, and the rest of the
        /// model (its `weights` at the level less the experts', as the plan counts them: `LoadPlan::weights_on_gpu`) held whole: each layer's own (`dense`, its
        /// bytes besides its routed experts: `layer_items`; none given, every byte the rest's), the rest what they leave, and the layers a stage may begin at
        /// (`stage_starts`), so the rule cuts them into stages as the dynamic route's; at the hummingbird level the disk holds the experts the computer's memory
        /// does not.
        pub(crate) fn cache_of(&self, m: &ModelConfig, layout: Layout, weights: u64, dense: &[u64]) -> crate::ffi::Result<CacheOf> {
            let (nl, own) = (self.moe.len(), self.places_own(layout)?);
            // (layers that differ: a place the largest layer's, every expert's bytes each layer's own)
            let (place, all) = match own.is_empty() {
                true => {
                    let place = self.place(layout)?;
                    (place, (self.moe.iter().filter(|&&f| f).count() * self.experts) as u64 * place)
                }
                false => (own.iter().map(|o| o.1).max().unwrap_or(0), own.iter().map(|&(n, b)| n as u64 * b).sum()),
            };
            let dense = if dense.len() == nl { dense.to_vec() } else { vec![0; nl] };
            Ok(CacheOf {
                base: weights.saturating_sub(all).saturating_sub(dense.iter().sum()),
                dense,
                ram: Vec::new(),
                moe: self.moe.clone(),
                own,
                place,
                experts: self.experts,
                top_k: self.top_k,
                all,
                disk: layout == Layout::Hummingbird,
                across: 1,
                starts: stage_starts(m, nl),
            })
        }
    }

    /// An expert cache of `budget` bytes of a GPU's memory and nothing else on it (a development check's `--expert-cache GIB`) for the model of the config `m` at
    /// `layout`: the places a layer the one expert-cache rule gives (`expert_cache_with`), at least `least`, every expert in the computer's memory; None where fewer
    /// than `least` fit; an error where it has no experts.
    pub fn budget_cache(m: &ModelConfig, layout: Layout, budget: u64, least: usize) -> crate::ffi::Result<Option<CachePlan>> {
        let d = crate::runtime::describe::describe_config(m)?;
        let x = MoeShape::of(&d, m).ok_or_else(|| crate::ffi::Error("no experts to cache".into()))?;
        let src = x.cache_of(m, layout, 0, &[])?;
        let ask = CacheAsk { least: Some(least), ram_least: None, host_memory: None };
        Ok(expert_cache_with(&src, ask, &[(0, budget)], &[], None)
            .ok()
            .map(|c| src.plan(c.places.first().copied().unwrap_or(0), layout == Layout::Hummingbird, src.all)))
    }

    /// What an expert cache is planned from, read by one rule whatever the source of its experts and whatever the route (`expert_cache_with`: a release's,
    /// `release_experts`; a loader's own packs, `packed_experts`; a hummingbird directory's, `hb_dir_experts`; a lossy level's, `MoeShape::cache_of`): each
    /// layer's weights besides its experts (`dense`, the rest `base`) and the bytes of them its loader can keep in the computer's memory (`ram`, src/dense_ram.rs),
    /// which layers have experts, a place's bytes (an expert's, their mean where they differ), a layer's experts and a token's, every expert's bytes, whether
    /// those the computer's memory does not hold are read from the disk (`disk`: a hummingbird directory's, the hummingbird level's) or all must be in it, the
    /// GPUs every layer is across (src/dynamic/tp.rs: each holds `dense` and `base`, its share of them already, and a slice of each place, `place` a slice's
    /// bytes; 1 where the layers are cut over the GPUs, each its own), and the layers a stage may begin at (`stage_starts`; every one where empty).
    #[derive(Clone, Debug)]
    pub(crate) struct CacheOf {
        pub dense: Vec<u64>,
        pub base: u64,
        pub ram: Vec<u64>,
        pub moe: Vec<bool>,
        /// Each layer's count of experts and an expert's bytes where the layers of experts are not all alike (`MoeShape::places_own`; none where a layer
        /// has no experts): `place` is then the largest layer's and `experts` the most a layer has. Empty: every layer `experts` of `place` bytes.
        pub own: Vec<(usize, u64)>,
        pub place: u64,
        pub experts: usize,
        pub top_k: usize,
        pub all: u64,
        pub disk: bool,
        pub across: usize,
        pub starts: Vec<bool>,
    }

    impl CacheOf {
        /// A token's experts in every layer of experts: the least the places of a layer hold.
        pub(crate) fn token_bytes(&self) -> u64 {
            self.places_bytes(0..self.moe.len(), self.top_k.max(1))
        }

        /// The bytes `p` places a layer take in the layers `of`: a place's bytes in each layer of experts; where the layers differ (`own`), each layer's
        /// own, the lesser of `p` and its count of experts (a layer of no more experts than places holds them all).
        pub(crate) fn places_bytes(&self, of: std::ops::Range<usize>, p: usize) -> u64 {
            match self.own.is_empty() {
                true => self.moe[of].iter().filter(|&&m| m).count() as u64 * p as u64 * self.place,
                false => of.filter(|&l| self.moe[l]).map(|l| p.min(self.own[l].0) as u64 * self.own[l].1).sum(),
            }
        }

        /// A cache's plan of `slots` places a layer holding `ram` of its experts' bytes in the computer's memory (`offload::CachePlan`): where the layers
        /// differ, with every expert's bytes and the places' counted a layer.
        pub(crate) fn plan(&self, slots: usize, in_place: bool, ram: u64) -> CachePlan {
            let own = (!self.own.is_empty()).then(|| (self.all, self.places_bytes(0..self.moe.len(), slots)));
            CachePlan { layers: self.layers(), experts: self.experts, slots, expert_bytes: self.place, in_place, ram, own, copied: false }
        }

        /// The layers of experts.
        pub(crate) fn layers(&self) -> usize {
            self.moe.iter().filter(|&&m| m).count()
        }
    }

    /// An expert cache's plan (`expert_cache_with`): the cuts, their GPUs, each stage's places a layer, the GPUs' bytes (the weights besides the experts, the
    /// places and the sequences' bytes the layers were given), every expert's bytes, a layer's experts, the experts' bytes the computer's memory holds (the rest
    /// read from the disk), and the last layers whose dense matrices are in the computer's memory, with their bytes.
    #[derive(Clone, Debug)]
    pub(crate) struct Cached {
        pub cuts: Vec<usize>,
        pub devices: Vec<i32>,
        pub places: Vec<usize>,
        pub on_gpus: u64,
        pub all: u64,
        pub experts: usize,
        pub ram: u64,
        pub dense: (usize, u64),
    }

    /// What a route asks of the expert-cache rule beside its room: the least places a layer on the GPUs (None: a token's experts), the least of a layer's
    /// experts in the computer's memory where the disk holds the rest (None: a token's), and the computer's memory `--host-memory` gives the experts.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct CacheAsk {
        pub least: Option<usize>,
        pub ram_least: Option<usize>,
        pub host_memory: Option<u64>,
    }

    /// Why the expert-cache rule plans no cache, with its figures (each route says it in its own words): the computer's memory does not hold every expert
    /// (`free` of it free); `--host-memory` asks for more than the computer has free less `HOST_MARGIN`; what the computer's memory holds of them where the disk
    /// holds the rest is less than the least (`least` bytes); the GPUs leave too little room for the least places beside the layers' weights and sequences.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum CacheShort {
        Memory { free: u64 },
        Asked { ram: u64, free: u64 },
        Held { ram: u64, least: u64 },
        Gpu,
    }

    /// The one rule of an expert cache, every route's (the dynamic route's penguin and hummingbird, a lossy level's experts in the computer's memory): the experts
    /// of `c` in the computer's memory (`host` free; None: it does not say, and is taken to have enough), less `HOST_MARGIN`; where the disk holds those it does
    /// not (`c.disk`), what it holds (`ask.host_memory`, else what is free), at least `ask.ram_least` of a layer's experts in every layer. On the GPUs of `room`:
    /// each layer's weights and its sequences' bytes `kv` first (a route gives them: each layer's share of one sequence's, and a server's users' beside on the
    /// first layer where one GPU holds them), the places what the room left gives, at least `ask.least` a layer (`split::places_plan_dense`: the last layers'
    /// dense matrices in the computer's memory where a token's experts do not fit beside them on one GPU; a stage begins only where one may, `CacheOf::starts`).
    /// Every layer across the GPUs (`c.across`): each GPU holds its share and the sequences' bytes whole, the least room of them sets the places, every GPU
    /// the same. Why not, with the figures, where the computer's memory or the GPUs hold too little.
    pub(crate) fn expert_cache_with(c: &CacheOf, ask: CacheAsk, room: &[(i32, u64)], kv: &[u64], host: Option<u64>) -> Result<Cached, CacheShort> {
        if let Some(h) = host.filter(|&h| !c.disk && c.all + super::host_keep(c.all) > h) {
            return Err(CacheShort::Memory { free: h });
        }
        // (the computer's memory for the experts: all of them, else (the disk holding the rest) what it gives, at least the least of each layer's)
        let ram = if c.disk { held_in_memory(c.all, ask.host_memory, host) } else { c.all };
        if let Some(h) = host.filter(|&h| c.disk && ask.host_memory.is_some() && ram.saturating_add(super::host_keep(ram)) > h) {
            return Err(CacheShort::Asked { ram, free: h });
        }
        let least_ram = c.places_bytes(0..c.moe.len(), ask.ram_least.unwrap_or(c.top_k).max(1));
        if c.disk && ram < least_ram {
            return Err(CacheShort::Held { ram, least: least_ram });
        }
        // (no places of no bytes: a source with experts of none is no cache)
        if c.place == 0 {
            return Err(CacheShort::Gpu);
        }
        let mut dense = c.dense.clone();
        dense.iter_mut().zip(kv).for_each(|(d, k)| *d += k);
        let nl = dense.len();
        let least = ask.least.unwrap_or(c.top_k).max(1).min(c.experts.max(1));
        // (every layer across the GPUs: one GPU's share planned on the least room of them, every GPU the same)
        let n = c.across.max(1);
        let one: Vec<(i32, u64)> = room.iter().copied().min_by_key(|r| r.1).into_iter().collect();
        let (at, ram_of) = if n > 1 { (&one[..], &[][..]) } else { (room, &c.ram[..]) };
        let (cuts, devices, places, held, freed) =
            places_plan_dense_own(&dense, c.base, &c.moe, at, c.place, c.experts, least, ram_of, &c.starts, &c.own).ok_or(CacheShort::Gpu)?;
        let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        let on_gpus = dense.iter().sum::<u64>() - freed + c.base + bounds.windows(2).zip(&places).map(|(w, &p)| c.places_bytes(w[0]..w[1], p)).sum::<u64>();
        if n > 1 {
            let p = places.first().copied().unwrap_or(0);
            return Ok(Cached {
                cuts: Vec::new(),
                devices: room.iter().map(|r| r.0).collect(),
                places: vec![p; room.len()],
                on_gpus: n as u64 * on_gpus,
                all: c.all,
                experts: c.experts,
                ram,
                dense: (0, 0),
            });
        }
        Ok(Cached { cuts, devices, places, on_gpus, all: c.all, experts: c.experts, ram, dense: (held, ram_held(&c.ram, &dense, held)) })
    }

    /// `expert_cache_with` on the dynamic route (a token's experts a layer at least; `host` None: none free), or the refusal `run` gives, in its words. `hb`: the
    /// model's row runs at the hummingbird level too (src/support.rs), the way out a refusal for the computer's memory then names; a row without it is not told of one.
    pub(crate) fn expert_cache(c: &CacheOf, room: &[(i32, u64)], name: &str, kv: &[u64], host: Option<u64>, hb: bool) -> Done<Cached> {
        let host = host.unwrap_or(0);
        expert_cache_with(c, CacheAsk::default(), room, kv, Some(host)).map_err(|why| match why {
            CacheShort::Memory { .. } if c.across > 1 => Refusal::unsupported(
                format!(
                    "{name} keeps the {} experts the GPUs do not hold in the computer's memory: they take {}, and {} is free, where it needs {}",
                    c.layers() * c.experts,
                    gib(c.all),
                    gib(host),
                    super::host_need_words(c.all)
                ),
                "A machine with that much memory runs it",
            ),
            CacheShort::Memory { .. } => Refusal::unsupported(
                format!(
                    "{name} keeps the experts its GPUs do not hold in the computer's memory: they take {}, and {} is free, where it needs {}",
                    gib(c.all),
                    gib(host),
                    super::host_need_words(c.all)
                ),
                if hb { "A machine with that much memory runs it, or its hummingbird level, whose experts the disk holds too" } else { "A machine with that much memory runs it" },
            ),
            CacheShort::Asked { .. } | CacheShort::Held { .. } => Refusal::unsupported(
                format!(
                    "{name} at the hummingbird level keeps its experts in the computer's memory and on the disk: they take {}, and {} of memory is free",
                    gib(c.all),
                    gib(host)
                ),
                "A machine with more memory runs it",
            ),
            CacheShort::Gpu if c.across > 1 => Refusal::unsupported(
                format!(
                    "{name}: its weights besides the experts take {} a GPU across {} GPUs, and they leave too little room for its experts",
                    gib(c.dense.iter().sum::<u64>() + c.base + kv.iter().sum::<u64>()),
                    c.across
                ),
                "A machine whose GPUs have more memory free runs it",
            ),
            CacheShort::Gpu => Refusal::unsupported(
                format!(
                    "{name}: its weights besides the experts take {}, its sequences' keys, values and states {}, and the GPUs here leave too little room for its experts ({} for a token's in every layer)",
                    gib(c.dense.iter().sum::<u64>() + c.base),
                    gib(kv.iter().sum()),
                    gib(c.token_bytes())
                ),
                "A machine whose GPUs have more memory free runs it",
            ),
        })
    }

    /// The experts of a row whose loader packs them itself (`ExpertCache::Packed`: each expert in the layouts of `tags`, every one in the computer's memory), from
    /// the Moe kind's shape in the description of `m` (its config, parsed once: `MoeShape`, an expert's bytes `MoeShape::packed`), with the tensors of `table`,
    /// its `nl` layers, its bf16 matrices in the 12-bit layout where `twelve` (an HBM GPU's faster product, a few hundred places fewer). `across` GPUs every
    /// layer is across (src/dynamic/tp.rs; 1: its layers cut): each GPU holds its slice of the rows of each big matrix (the embedding whole, and every matrix
    /// too small or of rows that do not divide), its release's matrices besides the experts as released but bf16's, and a slice of each place.
    pub(crate) fn packed_experts(table: &crate::sizes::Table, m: &ModelConfig, nl: usize, twelve: bool, across: usize, tags: &[u32]) -> Done<CacheOf> {
        let d = crate::runtime::describe::describe_config(m).map_err(cannot)?;
        let x = MoeShape::of(&d, m).ok_or_else(|| cannot("its description has no block of experts"))?;
        let bf16 = if twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
        let expert = x.packed(tags).map_err(cannot)?;
        let all = (x.moe.iter().filter(|&&f| f).count() * x.experts) as u64 * expert;
        let of = |dense, base, ram, place| CacheOf {
            dense,
            base,
            ram,
            moe: x.moe.clone(),
            own: Vec::new(),
            place,
            experts: x.experts,
            top_k: x.top_k,
            all,
            disk: false,
            across: across.max(1),
            starts: if across > 1 { Vec::new() } else { stage_starts(m, nl) },
        };
        if across > 1 {
            let n = across as u64;
            let mut held = 0u64;
            for t in &table.rows {
                if routed(&t.name) || matches!(crate::sizes::classify(&t.name, nl), crate::sizes::Part::Vision | crate::sizes::Part::Mtp) {
                    continue;
                }
                let matrix = t.shape.len() == 2 && t.shape.iter().all(|&d| d >= 256);
                let b = if t.dtype == "BF16" && matrix { t.bytes * bf16 / 100 } else { t.bytes };
                let sliced = matrix && !t.name.contains("embed_tokens") && t.shape[0] % (64 * n) == 0 && t.bytes >= 16 << 20;
                held += if sliced { b / n } else { b };
            }
            return Ok(of(vec![0; x.moe.len()], held, Vec::new(), expert / n));
        }
        let (dense, base) = crate::dynamic::split::layer_bytes_table(table, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| !routed(n));
        let family = crate::dynamic::split::family_in(m).unwrap_or("");
        let ram = crate::dynamic::split::ram_bytes_table(table, nl, family, crate::dynamic::split::CODED_PCT, bf16);
        Ok(of(dense, base, ram, expert))
    }

    /// Whether a table's tensor is a routed expert's (a matrix of one, its scales, or a stack of every expert's): by the word every naming convention gives
    /// them (a shared expert's is not one).
    fn routed(name: &str) -> bool {
        name.contains(".experts.")
    }

    /// The bytes the last `held` layers' dense matrices take in the computer's memory (`split::places_plan_dense`'s layers).
    pub(crate) fn ram_held(ram: &[u64], dense: &[u64], held: usize) -> u64 {
        let n = ram.len().min(dense.len());
        (n - held.min(n)..n).map(|l| ram[l].min(dense[l])).sum()
    }

    /// A hummingbird directory's experts (src/hbg_store.rs), for any family (`m`: its config, parsed once): places at the mean of the experts' bytes, those the
    /// computer's memory does not hold read from the expert files as the router asks for them (the disk). The tables its description reads on the host
    /// (`dynamic::tables::host_names`: Qwen4's n-gram table, an embedding read there) take none of the GPU's memory.
    pub(crate) fn hb_dir_experts(dir: &Path, m: &ModelConfig, nl: usize, twelve: bool) -> Done<CacheOf> {
        let hb = crate::hb_pack::HbDir::open(dir).map_err(cannot)?.ok_or_else(|| cannot(format!("{}: not a hummingbird directory", dir.display())))?;
        let bf16 = if twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
        let host: std::collections::HashSet<String> = crate::dynamic::tables::host_names(m).into_iter().collect();
        let on_gpu = |n: &str| !host.contains(crate::formats::stands_for(n).as_ref());
        let (dense, base) = crate::dynamic::split::layer_bytes_with(dir, nl, crate::dynamic::split::CODED_PCT, bf16, &on_gpu, false).map_err(cannot)?;
        let sh = crate::plan::Shape::from_model(m).map_err(cannot)?;
        let mut moe = vec![false; nl];
        let (mut all, mut experts, mut count) = (0u64, 0usize, 0usize);
        for r in &hb.layers {
            if let Some(m) = moe.get_mut(r.layer) {
                *m = true;
            }
            all += crate::hbg_store::layer_store_bytes(r).map_err(cannot)?;
            experts = experts.max(r.bits.len());
            count += r.bits.len();
        }
        let family = crate::dynamic::split::family_in(m).unwrap_or("");
        let ram = crate::dynamic::split::ram_bytes(dir, nl, family, crate::dynamic::split::CODED_PCT, bf16).map_err(cannot)?;
        let place = all / count.max(1) as u64;
        Ok(CacheOf { dense, base, ram, moe, own: Vec::new(), place, experts, top_k: sh.topk, all, disk: true, across: 1, starts: stage_starts(m, nl) })
    }

    /// A release's experts as the cache takes them, each the same bytes (src/tiering.rs, R12: DeepSeek-V4's FP4 experts; GLM-5.3-Flash's FP8 ones, each packed on
    /// its own in places of the largest's bytes: about 7 bits a value where the release's bytes, which size the places here, are 8; bf16 ones (Muse Spark's, the
    /// Qwen3.5 layout's) in the lossless tiered layout, about 11 bits of 16, sized at a bf16 matrix's share as held): a place the mean of the experts' bytes as
    /// held, every one in the computer's memory (the disk holds hummingbird directories' experts alone). `m`: its config, parsed once.
    pub(crate) fn release_experts(table: &crate::sizes::Table, m: &ModelConfig, nl: usize, twelve: bool) -> Done<CacheOf> {
        let expert = routed;
        let bf16 = if twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
        // (a bank several layers read, its tensors in no layer's name: its holder's layer's, once (`Described::bank_tensors`); its readers' layers hold none)
        let banks = crate::runtime::describe::describe_config(m).map(|d| d.bank_tensors(nl)).unwrap_or_default();
        let layer = |n: &str| crate::sizes::layer_of(n).or_else(|| banks.get(n).copied());
        let (dense, base) = layer_bytes_table_by(table, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| !expert(n), &layer);
        // (each expert as the cache holds it, in a place and in the computer's memory: a bf16 one in the lossless tiered layout, at the share of its bytes the
        // planner gives a bf16 matrix (`bf16`, an upper bound); an FP8 or FP4 one as released)
        // (an expert's matrix, or a stack of every expert's: its last two dimensions a matrix's; a stack released in FP8 with a byte's scale a run, which the
        // loader decodes to bf16 (`decoded_stacks`; one in 4-bit codes with such scales too), as a bf16 one, its scales held nowhere)
        let decoded = decoded_stacks(table);
        let bf16_matrix = |r: &crate::sizes::Row| r.dtype == "BF16" && r.shape.len() >= 2 && r.shape.iter().rev().take(2).all(|&d| d >= 256);
        let size = |r: &crate::sizes::Row| r.bytes * decoded.get(r.name.as_str()).map_or(1, |x| x.1) * bf16 / 100;
        let (tiered, _) = table.per_layer_by(nl, &|r| expert(&r.name) && (bf16_matrix(r) || decoded.contains_key(r.name.as_str())), &size, &layer);
        let scales: std::collections::HashSet<&str> = decoded.values().map(|x| x.0.as_str()).collect();
        let others = crate::sizes::Table {
            rows: table
                .rows
                .iter()
                .filter(|r| expert(&r.name) && !bf16_matrix(r) && !decoded.contains_key(r.name.as_str()) && !scales.contains(r.name.as_str()))
                .cloned()
                .collect(),
        };
        let (released, _) = layer_bytes_table_by(&others, nl, 100, 100, &|_| true, &layer);
        let per: Vec<u64> = tiered.iter().zip(&released).map(|(a, b)| a + b).collect();
        let sh = crate::plan::Shape::from_model(m).map_err(cannot)?;
        let moe: Vec<bool> = per.iter().map(|&b| b > 0).collect();
        let (all, layers, experts) = (per.iter().sum::<u64>(), moe.iter().filter(|&&m| m).count(), sh.experts.max(1));
        let family = crate::dynamic::split::family_in(m).unwrap_or("");
        let ram = crate::dynamic::split::ram_bytes_table(table, nl, family, crate::dynamic::split::CODED_PCT, bf16);
        let place = all / (layers * experts).max(1) as u64;
        Ok(CacheOf { dense, base, ram, moe, own: Vec::new(), place, experts, top_k: sh.topk, all, disk: false, across: 1, starts: stage_starts(m, nl) })
    }

    /// The plan `run` loads a model of a row whose experts come from a codes pack at the hummingbird level (`ExpertCache::Codes`: src/moe_cb.rs; the pack in
    /// `pack`, its `meta.json` and nothing else read), as `split::open_plan` loads it (src/dynamic/qwen4x.rs `stage`): on the GPU with the most free memory,
    /// the always-on matrices at the lossless tiered layout's share of their bf16 bytes, its context and users the flags' (`codes_plan_with`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn codes_plan(
        a: &Args,
        name: &str,
        table: &crate::sizes::Table,
        c: &ModelConfig,
        row: &'static Support,
        pack: &Path,
        devs: &[Target],
        host: Option<u64>,
    ) -> Done<LoadPlan> {
        let model_max = c.num("max_position_embeddings").unwrap_or(usize::MAX);
        let asked = a.has("context") || a.has("ctx");
        let ctx = a.either("context", "ctx", crate::support::default_context(row, model_max)).map_err(|e| Refusal::new(e.msg, "--context 8192"))?;
        crate::support::context_check(name, row, model_max, asked.then_some(ctx))?;
        // (a mode of the published packs named: the form it is served in, `Form::of_mode`, which the loader takes too: src/dynamic/qwen4x.rs `stage`)
        let form = mode_asked(a).map(|m| crate::dynamic::qwen4x::Form::of_mode(m, pack));
        let ask = CodesAsk {
            ctx,
            users: users_asked(a)?,
            served: served(a),
            chunk: DYN_CHUNK,
            layout: form.as_ref().map_or(Layout::Tiered, |f| f.layout),
            hi: form.as_ref().and_then(|f| f.hi),
            sides: match form {
                Some(f) => f.sides,
                None => crate::qwen4x::PackMode::of(pack, false).side(pack).into_iter().collect(),
            },
            cut: false,
            split: None,
            places: None,
            host_memory: host_flag(a)?,
        };
        codes_plan_with(name, table, c, row, pack, devs, host, &ask)
    }

    /// What a codes pack's plan is asked (`codes_plan_with`): the context, the users (a server's: `served`), the prompt chunk, the always-on matrices' layout
    /// (penguin's lossless tiered one for `run`; Ibis's server's level, four bits by default) and that of the attention blocks' own matrices and the LM head
    /// where it differs (`hi`: Ibis's server's `--hi`), the sidecars over the pack's experts whose copies the GPU's places hold (its mode's, `--side`'s, or
    /// none: `--no-side`), whether the layers may be cut over the GPUs given in their order (Ibis's server's `--gpus 0,1`; else the GPU with the most free
    /// memory holds them), the cuts asked (`--split`), the places a layer asked (`--places`), and the computer's memory `--host-memory` gives the experts.
    #[derive(Clone, Debug)]
    pub(crate) struct CodesAsk {
        pub ctx: usize,
        pub users: usize,
        pub served: bool,
        pub chunk: usize,
        pub layout: Layout,
        pub hi: Option<Layout>,
        pub sides: Vec<std::path::PathBuf>,
        pub cut: bool,
        pub split: Option<Vec<usize>>,
        pub places: Option<usize>,
        pub host_memory: Option<u64>,
    }

    /// The share of a matrix's bf16 bytes `layout` packs it in: a block layout's step (64 rows of 16 weights: its codes, its scales' 64 bytes and its base's 4, of
    /// the 2,048 bytes they are in bf16); penguin's own (`split::TIERED_PCT`, `TWELVE_PCT`).
    pub(crate) fn layout_pct(layout: Layout) -> u64 {
        use glyd_gpu::pack::{INT4_STEP_BYTES, INT5_STEP_BYTES, INT6_STEP_BYTES};
        let step = |b: usize| ((b + 68) * 100).div_ceil(2048) as u64;
        match layout {
            Layout::Int6 => step(INT6_STEP_BYTES),
            Layout::Int5 => step(INT5_STEP_BYTES),
            Layout::Int4 => step(INT4_STEP_BYTES),
            Layout::Twelve => crate::dynamic::split::TWELVE_PCT,
            _ => crate::dynamic::split::TIERED_PCT,
        }
    }

    /// A codes pack's experts as the expert cache takes them (`CacheOf`, the one rule's source like every other's): each layer's always-on matrices (the
    /// checkpoint's tensors but its routed experts and the tables its description reads on the host, `on_gpu`, at `pct` of their bf16 bytes; the vision tower
    /// as released with the rest; a table read by rows held there, as saved), every layer's experts the pack's (`cb`, opened as the loader opens it, with its
    /// mode's sidecar), a place the largest expert's
    /// of a layer (`CbPack::place_bytes`), a layer's experts the fewest any layer keeps, all of them in the pack's files mapped, those the computer's memory does
    /// not hold read as the router asks (the disk). `c`: its config, parsed once. `hi`: the share and the tensors of the matrices at a second layout (the
    /// attention blocks' own and the LM head: `Described::attention_and_head`), counted at it.
    pub(crate) fn codes_experts(
        on_gpu: &crate::sizes::Table,
        c: &ModelConfig,
        cb: &crate::cb_pack::CbPack,
        nl: usize,
        pct: u64,
        hi: Option<(u64, &std::collections::BTreeSet<String>)>,
    ) -> Done<CacheOf> {
        // (a table read by rows that a check holds on the GPU is held as saved: its bytes whole)
        let tables: std::collections::HashSet<String> = crate::dynamic::tables::ngram_names(c).into_iter().collect();
        let table = |n: &str| tables.contains(crate::formats::stands_for(n).as_ref());
        let at_hi = |n: &str| hi.is_some_and(|h| h.1.contains(n));
        let (mut dense, mut base) = crate::dynamic::split::layer_bytes_table(on_gpu, nl, 100, pct, &|n| !n.contains(".experts.") && !table(n) && !at_hi(n));
        if let Some((hp, _)) = hi {
            let (more, rest) = crate::dynamic::split::layer_bytes_table(on_gpu, nl, 100, hp, &at_hi);
            dense.iter_mut().zip(&more).for_each(|(d, s)| *d += s);
            base += rest;
        }
        let (saved, rest) = crate::dynamic::split::layer_bytes_table(on_gpu, nl, 100, 100, &table);
        dense.iter_mut().zip(&saved).for_each(|(d, s)| *d += s);
        base += rest;
        let vision: u64 = on_gpu.rows.iter().filter(|r| matches!(crate::sizes::classify(&r.name, nl), crate::sizes::Part::Vision)).map(|r| r.bytes).sum();
        let sh = crate::plan::Shape::from_model(c).map_err(cannot)?;
        Ok(CacheOf {
            dense,
            base: base + vision,
            ram: Vec::new(),
            own: Vec::new(),
            moe: (0..nl).map(|l| cb.has(l)).collect(),
            place: (0..nl).map(|l| cb.place_bytes(l)).max().unwrap_or(1) as u64,
            experts: (0..nl).filter_map(|l| cb.kept(l).map(<[usize]>::len)).min().unwrap_or(1),
            top_k: sh.topk,
            all: (0..nl).map(|l| cb.layer_bytes(l) as u64).sum(),
            disk: true,
            across: 1,
            starts: stage_starts(c, nl),
        })
    }

    /// A codes pack's plan (`ExpertCache::Codes`), by the one expert-cache rule (`expert_cache_with` of `codes_experts`): the users' keys, values and states at
    /// the context first (`rows::SeqRoom`, a server's users' whole contexts where one GPU holds the model; a run's one sequence, and a model cut over GPUs, one
    /// sequence each part its share of it: `rows::layer_rooms`), the executor's scratch (`CACHE_SCRATCH`) a part and each GPU's floor (`CONTEXT_FLOOR`) next,
    /// the places what is left: at least one a layer (the asked ones where `ask.places` says), at most all a layer keeps. On the GPU with the most free memory,
    /// or the layers cut over the GPUs `devs` in order where `ask.cut` (a GPU named twice shares its memory between its parts; the cuts `ask.split` where
    /// given, each part its places by the same rule). Every expert of the layers is in the computer's memory as the pack's files mapped: `host` free less
    /// `HOST_MARGIN` holds what it holds (`--host-memory` asks less), the files the rest, read as the router asks. Refused in words where the GPUs leave no
    /// place a layer, the computer's memory holds less than a token's experts a layer, or the pack lacks a layer of the model.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn codes_plan_with(
        name: &str,
        table: &crate::sizes::Table,
        c: &ModelConfig,
        row: &'static Support,
        pack: &Path,
        devs: &[Target],
        host: Option<u64>,
        k: &CodesAsk,
    ) -> Done<LoadPlan> {
        let (ctx, chunk) = (k.ctx, k.chunk);
        let (nl, hidden, inter) = (c.layers().unwrap_or(0), c.num("hidden_size").unwrap_or(0), c.num("moe_intermediate_size").unwrap_or(0));
        let mut cb = crate::cb_pack::CbPack::open_dims(pack, hidden, inter).map_err(cannot)?;
        for side in &k.sides {
            cb = cb.with_side(side).map_err(cannot)?;
        }
        if let Some(l) = (0..nl).find(|&l| !cb.has(l)) {
            return Err(Refusal::unsupported(
                format!("{name}: its codes pack {} has no experts of layer {l} of the model's {nl}", pack.display()),
                "Give the pack of this model's experts: the release's (ibis/tools/download.sh), or one made for it",
            ));
        }
        // (the always-on matrices as the loader holds them; the tables its description reads on the host and the routed experts none of the GPU's)
        let (on_gpu, tables) = crate::dynamic::tables::off_gpu(table, c);
        // (the attention blocks' own matrices and the LM head at `k.hi` where it is another layout: the loader's `Placing::hi`)
        let hi_names = match k.hi.filter(|&h| h != k.layout) {
            Some(_) => Some(crate::runtime::describe::describe_config(c).map_err(cannot)?.attention_and_head()),
            None => None,
        };
        let hi = k.hi.zip(hi_names.as_ref()).map(|(h, n)| (layout_pct(h), n));
        let src = codes_experts(&on_gpu, c, &cb, nl, layout_pct(k.layout), hi)?;
        let always = src.dense.iter().sum::<u64>() + src.base;
        // (the sequences' keys, values and states, the description's as the loader lowers it, by the executor's rule: a server's users each their whole context
        // as its pools hold them where one GPU holds the model; one sequence, each layer its share, where it is cut or run)
        let low = lowered(name, c, ctx + chunk + 16)?;
        let one: Vec<u64> = crate::dynamic::layer_rooms(&low, ctx, chunk);
        let (floor, work) = (crate::plan::CONTEXT_FLOOR, CACHE_SCRATCH);
        let used: Vec<&Target> = if k.cut { devs.iter().collect() } else { devs.iter().max_by_key(|t| t.free).into_iter().collect() };
        if used.is_empty() {
            return Err(Refusal::unsupported(format!("{name}: no GPU to plan it on"), ""));
        }
        // (each part's room: its GPU's free memory less the floor, shared by the parts named on it, less a part's scratch)
        let room: Vec<(i32, u64)> = used
            .iter()
            .map(|t| {
                let on = used.iter().filter(|x| x.ordinal == t.ordinal).count().max(1) as u64;
                (t.ordinal, (t.free.saturating_sub(floor) / on).saturating_sub(work))
            })
            .collect();
        let ask = CacheAsk { least: Some(k.places.unwrap_or(1)), ram_least: None, host_memory: k.host_memory };
        let first = |kv: u64| -> Vec<u64> { std::iter::once(kv).chain(std::iter::repeat_n(0, nl.saturating_sub(1))).collect() };
        let seq = crate::dynamic::SeqRoom::of(&low, ctx, chunk);
        let served_kv = if k.served { seq.plan(k.users, u64::MAX).unwrap_or((k.users, 0)) } else { (1, one.iter().sum()) };
        // (the most users one GPU holds beside a place a layer, where the users asked do not fit: the way out a refusal names)
        let fewer = || {
            (1..k.users).rev().find(|&u| {
                let kv = seq.plan(u, u64::MAX).map_or(0, |p| p.1);
                k.served && !k.cut && expert_cache_with(&src, ask, &room, &first(kv), host).is_ok()
            })
        };
        let planned = match &k.split {
            Some(cuts) => codes_stages(&src, cuts, &room, &one, ask, host).map(|c| ((1, one.iter().sum::<u64>()), c)),
            None => match expert_cache_with(&src, ask, &room, &first(served_kv.1), host) {
                Ok(c) if c.cuts.is_empty() => Ok((served_kv, c)),
                // (more than one GPU's layers: each part holds its share of one sequence)
                Ok(_) => expert_cache_with(&src, ask, &room, &one, host).map(|c| ((1, one.iter().sum()), c)),
                Err(e) => Err(e),
            },
        };
        let ((users, kv), mut cache) = planned.map_err(|why| {
            let free = used.iter().map(|t| t.free).sum::<u64>();
            let gpus = if used.len() == 1 { used[0].name.clone() } else { format!("GPUs {:?}", used.iter().map(|t| t.ordinal).collect::<Vec<_>>()) };
            match why {
                CacheShort::Held { ram, least } => Refusal::unsupported(
                    format!(
                        "{name} at the hummingbird level reads its experts from its pack's files as the router asks, and keeps at least {} of them in the computer's memory (a token's in every layer), where {} are given",
                        gib(least),
                        gib(ram)
                    ),
                    "Give its experts more of the computer's memory (--host-memory GIB), or free some",
                ),
                CacheShort::Asked { ram, free: h } => {
                    Refusal::new(format!("--host-memory {}: the computer has {} free and keeps {} of them for the system (--host-margin GIB sets that) and {} for the server's own", gib(ram), gib(h), gib(super::host_margin()), gib(super::host_own(ram))), "")
                }
                CacheShort::Memory { .. } | CacheShort::Gpu => Refusal::unsupported(
                    format!(
                        "{name} at the hummingbird level: its weights besides the experts take {}, its sequences {} at {ctx} tokens, the engine's work {}, and the {gpus} {} {} free: no room for {} a layer for its experts ({} each)",
                        gib(always),
                        gib(if k.split.is_some() { one.iter().sum() } else { served_kv.1 }),
                        gib(work * used.len() as u64),
                        if used.len() == 1 { "has" } else { "have" },
                        gib(free),
                        match k.places {
                            Some(p) if p > 1 => format!("{p} places"),
                            _ => "a place".to_string(),
                        },
                        gib(src.place)
                    ),
                    match fewer() {
                        Some(u) => format!("Ask for fewer users (--users {u}) or less context (--context {}), or use a GPU with more memory free", (ctx / 2).max(1024)),
                        None => "Ask for less context (--context 4096), or use a GPU with more memory free".to_string(),
                    },
                ),
            }
        })?;
        // (the places asked: no more than those)
        if let Some(p) = k.places {
            cache.places.iter_mut().for_each(|x| *x = (*x).min(p));
        }
        let bounds: Vec<usize> = std::iter::once(0).chain(cache.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        let gpu_bytes = always
            + bounds.windows(2).zip(&cache.places).map(|(w, &p)| src.moe[w[0]..w[1]].iter().filter(|&&m| m).count() as u64 * p as u64 * src.place).sum::<u64>();
        let gpus: Vec<&Target> = cache
            .devices
            .iter()
            .enumerate()
            .filter(|(i, d)| !cache.devices[..*i].contains(d))
            .filter_map(|(_, d)| used.iter().find(|t| t.ordinal == *d).copied())
            .collect();
        let host_per_stage = stage_shares(&(0..nl).map(|l| cb.layer_bytes(l) as u64).collect::<Vec<_>>(), &cache.cuts, src.all);
        Ok(LoadPlan {
            kind: Kind::Dynamic,
            family: row.name,
            level: "hummingbird",
            layout: k.layout,
            context: ctx,
            users,
            chunk,
            weights: always + src.all + tables,
            bf16: 0,
            kv,
            kv12: false,
            work: work * cache.devices.len() as u64,
            draft: 0,
            reserve: floor * gpus.len() as u64,
            free: gpus.iter().map(|t| t.free).sum(),
            gpu: gpus.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "),
            experts: Some(CachePlan {
                layers: nl,
                experts: src.experts,
                slots: cache.places.iter().min().copied().unwrap_or(0),
                expert_bytes: src.all / (nl * src.experts).max(1) as u64,
                in_place: true,
                ram: cache.ram,
                own: None,
                copied: false,
            }),
            spread: Some(crate::plan::Spread {
                cuts: cache.cuts,
                devices: cache.devices,
                across: false,
                coded: false,
                twelve: false,
                places: cache.places,
                experts_per_layer: src.experts,
                host_bytes: src.all,
                host_per_stage,
                gpu_bytes,
                dense: 0,
                dense_bytes: 0,
                tables,
                stage_bytes: Vec::new(),
            }),
        })
    }

    /// The expert cache of a codes pack's model cut before each of `cuts` (asked: `--split`), part k on the GPU of `room[k]` (one more than the cuts), each part
    /// planned by the one rule on its own GPU (`expert_cache_with` of its layers: their weights and their share of one sequence `one`, the rest's half with the
    /// first part and half with the last, as the rule holds it), its places what its GPU leaves.
    fn codes_stages(src: &CacheOf, cuts: &[usize], room: &[(i32, u64)], one: &[u64], ask: CacheAsk, host: Option<u64>) -> Result<Cached, CacheShort> {
        let nl = src.dense.len();
        let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        let parts = bounds.len() - 1;
        let mut out =
            Cached { cuts: cuts.to_vec(), devices: Vec::new(), places: Vec::new(), on_gpus: 0, all: src.all, experts: src.experts, ram: 0, dense: (0, 0) };
        for (i, w) in bounds.windows(2).enumerate() {
            let r = *room.get(i).ok_or(CacheShort::Gpu)?;
            let base = if i == 0 { src.base / 2 } else { 0 } + if i + 1 == parts { src.base - src.base / 2 } else { 0 };
            let part = CacheOf {
                dense: src.dense[w[0]..w[1]].to_vec(),
                base,
                ram: Vec::new(),
                moe: src.moe[w[0]..w[1]].to_vec(),
                own: src.own.get(w[0]..w[1]).map(<[_]>::to_vec).unwrap_or_default(),
                starts: Vec::new(),
                ..src.clone()
            };
            let c = expert_cache_with(&part, ask, &[r], &one[w[0]..w[1]], host)?;
            if !c.cuts.is_empty() {
                return Err(CacheShort::Gpu);
            }
            out.devices.push(r.0);
            out.places.push(c.places.first().copied().unwrap_or(0));
            out.on_gpus += c.on_gpus;
            out.ram = c.ram;
        }
        Ok(out)
    }

    /// The codes pack of the model `model` at the hummingbird level (`ExpertCache::Codes`): `--pack DIR` where given, else the one beside its weights (`codes_beside`),
    /// else, for a model of the Hub, the `meta.json` of the pre-packed download's pack (glyd/NAME-hummingbird: `--pack precise`, the default, `best` or `fast`,
    /// each its newest folder of the download, `precise-v2` before `precise`) kept in the engine's cache, nothing else of it read; None where none can be had
    /// (offline, or the Hub has no such pack).
    pub(crate) fn codes_pack(a: &Args, model: &str) -> Option<PathBuf> {
        let given = a.flag("pack").filter(|p| !p.is_empty());
        if let Some(p) = given.filter(|p| Path::new(p).join("meta.json").exists()) {
            return Some(PathBuf::from(p));
        }
        // (a model here: the pack beside its weights alone, as `run` loads it)
        if let Some(d) = local_dir(model) {
            return codes_beside(&d);
        }
        let mode = given.unwrap_or("precise");
        // (the published download where the Hub's cache holds it: the pack `run` loads)
        if let Some((_, pack)) = crate::qwen4x::PackMode::by_name(mode).and_then(|m| published_pack(model, m)) {
            return Some(pack);
        }
        if crate::hub::offline() || model.matches('/').count() != 1 {
            return None;
        }
        let repo = format!("glyd/{}-hummingbird", short_name(model));
        let hub = crate::hub::Hub::from_env();
        for folder in [format!("{mode}-v2"), mode.to_string()] {
            let at = store::cache_root().join("codes").join(&repo).join(&folder);
            if at.join("meta.json").exists() {
                return Some(at);
            }
            if let Ok(text) = hub.text(&repo, "main", &format!("{folder}/meta.json")) {
                std::fs::create_dir_all(&at).ok()?;
                std::fs::write(at.join("meta.json"), text).ok()?;
                return Some(at);
            }
        }
        None
    }

    /// The directory of MODEL where it is here: itself where it holds a config.json, else the Hub cache's copy.
    fn local_dir(model: &str) -> Option<PathBuf> {
        if super::given_release(Some(model)).is_some() {
            None
        } else if Path::new(model).join("config.json").exists() {
            Some(PathBuf::from(model))
        } else {
            Source::find(model).ok().map(|s| s.dir)
        }
    }

    /// The refusal of the model `model` (short name `name`) of the row `family` whose experts come from a codes pack at the hummingbird level
    /// (`ExpertCache::Codes`) where none is beside its weights or named (`codes_of`): `run`'s, and `fit`'s of a model here.
    pub fn no_codes_pack(name: &str, family: &str, model: &str) -> Refusal {
        Refusal::unsupported(
            format!(
                "{name} ({family}) at the hummingbird level runs from a codes pack of its experts beside its weights (DIR/pack) or named by --pack, and {model} has none here"
            ),
            "Run it by its name, which downloads its published packs (glyd run qwen3.8-flash-next), or name a pack: run DIR:hummingbird --pack PACK, or put it in DIR/pack",
        )
    }

    /// The codes pack beside the weights in `dir` (`dir/pack`, its `meta.json` the format's, glyd-x/1), where it has one.
    pub fn codes_beside(dir: &Path) -> Option<PathBuf> {
        codes_at(&dir.join("pack"))
    }

    /// `p` where it is a codes pack (its `meta.json` the format's, glyd-x/1).
    fn codes_at(p: &Path) -> Option<PathBuf> {
        let text = std::fs::read_to_string(p.join("meta.json")).ok()?;
        glyd_gpu::json::parse(&text).ok()?.get("format").and_then(glyd_gpu::json::Value::as_str).filter(|f| *f == "glyd-x/1").map(|_| p.to_path_buf())
    }

    /// The codes pack `--pack DIR` names to `run`, `serve` and `prepare` (`name_pack`), for a model whose directory holds none beside its weights: the
    /// release's download keeps its packs beside `model/` (ibis/tools/download.sh: `DIR/model`, `DIR/precise-v2`).
    static PACK: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

    /// The mode of the model's published packs `--pack` names (`--pack precise | best | fast`: a word, where it is no pack's directory here), which a short
    /// name's tag is too (`qwen3.8-flash-next:fast`: src/models.rs).
    pub fn mode_asked(a: &Args) -> Option<crate::qwen4x::PackMode> {
        let word = a.flag("pack").filter(|p| !p.is_empty() && codes_at(Path::new(p)).is_none())?;
        crate::qwen4x::PackMode::by_name(word)
    }

    /// The mode this process serves its codes pack as (`mode_asked` of its command line: `name_pack`).
    static MODE: std::sync::OnceLock<crate::qwen4x::PackMode> = std::sync::OnceLock::new();

    /// `MODE`, where the command line named one.
    pub fn mode_named() -> Option<crate::qwen4x::PackMode> {
        MODE.get().copied()
    }

    /// `--pack DIR` of `a` as this process's codes pack (`codes_of`), where it names one; `--pack MODE` as the mode it serves its pack as (`mode_named`),
    /// the pack the published one of that mode (`published_pack`, which `run` downloads: src/cli.rs).
    pub fn name_pack(a: &Args) {
        if let Some(m) = mode_asked(a) {
            let _ = MODE.set(m);
        } else if let Some(p) = a.flag("pack").filter(|p| !p.is_empty()) {
            let _ = PACK.set(PathBuf::from(p));
        }
    }

    /// `pack` as this process's codes pack (`codes_of`): the published one `run` found or downloaded for the mode named.
    pub fn set_pack(pack: &Path) {
        let _ = PACK.set(pack.to_path_buf());
    }

    /// The published download of the model `model` at the hummingbird level where the Hub's cache holds it (`glyd/NAME-hummingbird`: `model/`, the weights
    /// outside the experts with the tokenizer and the configs, and a folder of experts a mode): its `model/` directory and the pack of `mode`, the newest of
    /// the mode's folders that is there whole enough to open (its `meta.json`).
    pub fn published_pack(model: &str, mode: crate::qwen4x::PackMode) -> Option<(PathBuf, PathBuf)> {
        let snap = Source::find(&crate::levels::packed_repo(model, "hummingbird")).ok()?.dir;
        let dir = snap.join("model");
        let pack = mode.folders().iter().find_map(|f| codes_at(&snap.join(f)))?;
        dir.join("config.json").exists().then_some((dir, pack))
    }

    /// The codes pack the experts of the model in `dir` are read from at the hummingbird level: the one `--pack` named (`name_pack`), else the one beside its
    /// weights (`codes_beside`).
    pub fn codes_of(dir: &Path) -> Option<PathBuf> {
        PACK.get().and_then(|p| codes_at(p)).or_else(|| codes_beside(dir))
    }

    /// Each GPU's room for weights on the dynamic route: its free memory less the reserve and the route's work (the KV, the scratch and the graphs together;
    // ponytail: that work is a fixed margin, 3 GiB and 5% with the reserve; the description's own numbers where it proves too little or too much)
    pub(crate) fn rooms(gpus: &[Gpu]) -> Vec<(i32, u64)> {
        gpus.iter().map(|g| (g.ordinal, crate::plan::dynamic_room_of(g.free))).collect()
    }

    /// The table's own name of the family named `family` (`dynamic_family`'s words are these); the empty name for one the table has no row for, which
    /// `size_dynamic` refuses.
    pub(crate) fn static_family(family: &str) -> &'static str {
        crate::support::row_named(family).map_or("", |r| r.name)
    }

    /// Whether the GPUs of `devs` are HBM ones (A100, H100, B200: compute capability 8.0, 9.0, 10.0), whose FP8 matrices take layout H (src/f8.rs `layout_h`).
    pub(crate) fn hbm_of(devs: &[Target]) -> bool {
        devs.iter().any(|t| t.cc.1 == 0 && (8..=10).contains(&t.cc.0))
    }

    /// The plan `run` loads a model of the dynamic route (`dynamic_family`) from `dir` at penguin on the GPUs `devs`: the layers cut over them as their room holds
    /// them (`--split CUTS --devices GPUS` chooses), or every layer across them (src/dynamic/tp.rs; `reach`: whether they reach each other directly), the FP8
    /// matrices coded where only that fits, Kimi-K3's experts kept in the computer's memory (`host` bytes) with places on the GPUs where they do not all fit; or
    /// the refusal `run` gives. What `load_dynamic` loads, `check_dynamic` checks and `fit` prints.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn size_dynamic(
        a: &Args,
        name: &str,
        table: &crate::sizes::Table,
        dir: Option<&Path>,
        c: &ModelConfig,
        family: &'static str,
        devs: &[Target],
        host: Option<u64>,
        reach: &dyn Fn(&[i32]) -> bool,
    ) -> Done<LoadPlan> {
        // (a family the table has no row for is refused here, never sized as another's)
        let row = crate::support::row_named(family).ok_or_else(|| {
            Refusal::unsupported(format!("{name}: the engine has no family named {family:?} to size it as"), "Run a model of a family this engine runs")
        })?;
        size_dynamic_row(a, name, table, dir, c, row, devs, host, reach)
    }

    /// The prompt chunk the dynamic route's engines take (`LoadPlan::chunk`).
    pub const DYN_CHUNK: usize = 256;

    /// `size_dynamic` for the family whose row is `row` (`c`: its config, parsed once): every choice that differs between families is one of the row's fields
    /// (`Support::route`). The context is the one asked, else the row's (`Support::default_ctx`), else the most that fits of LOSSY_CTX and its halves down to
    /// LOSSY_MIN_CTX; the sequences the plan holds are `users_asked`'s.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn size_dynamic_row(
        a: &Args,
        name: &str,
        table: &crate::sizes::Table,
        dir: Option<&Path>,
        c: &ModelConfig,
        row: &'static Support,
        devs: &[Target],
        host: Option<u64>,
        reach: &dyn Fn(&[i32]) -> bool,
    ) -> Done<LoadPlan> {
        let model_max = c.num("max_position_embeddings").unwrap_or(usize::MAX);
        // (--ctx as the one-GPU paths take it, too: the Qwen3.5 layout's lossy levels and its penguin read the same flags)
        let asked = a.has("context") || a.has("ctx");
        let ctx = a.either("context", "ctx", crate::support::default_context(row, model_max)).map_err(|e| Refusal::new(e.msg, "--context 8192"))?;
        crate::support::context_check(name, row, model_max, asked.then_some(ctx))?;
        let tries: Vec<usize> = if asked || row.default_ctx.is_some() {
            vec![ctx]
        } else {
            std::iter::successors(Some(ctx), |&c| (c / 2 >= LOSSY_MIN_CTX).then_some(c / 2)).collect()
        };
        let users = users_asked(a)?;
        let mut first = None;
        for ctx in tries {
            match size_dynamic_at(a, name, table, dir, c, row, devs, host, reach, ctx, users) {
                Ok(p) => return Ok(p),
                Err(r) => {
                    first.get_or_insert(r);
                }
            }
        }
        Err(first.expect("a context was tried"))
    }

    /// `size_dynamic_row` at `ctx` tokens of context for `users` sequences (`c`: the config parsed once). The sequences' keys, values and states are its description's,
    /// lowered as its loader lowers it (`split::lowered_of`), by the executor's own rule (`rows::SeqRoom`, `rows::layer_rooms`): each layer's share of one
    /// sequence's, and a server's least for its users beside, are held with its weights where the layers are cut; on one GPU the whole model is one engine, whose
    /// server's users share pools of what the GPU leaves them (as many as their states leave one sequence's context room); with its experts in the expert cache,
    /// every user's whole context first, the engine's work next and the cache's places what is left (`expert_cache`), the users held or refused in words; a run's
    /// one sequence, and stages and layers across GPUs, hold one sequence, each part its own of it.
    ///
    /// The keys and values bf16, or in the executor's 12-bit lossless pages where GLYD_KV=lossless asks for them for a server (`twelve_pages`) and its description
    /// has rings the pages take in pools (`SeqRoom::pages`, by its attention kinds: heads of 128, 256 or 512, latents; never by its family): both are lossless, so
    /// the pages are taken by `one_gpu_pages`' rule, only where they reserve no more than bf16 for the plan's users (`SeqRoom::most_bytes`: every one holding the
    /// context, with what the pages spend once), or where bf16 does not fit and they do; a check of the pages against their own plan takes them wherever they fit
    /// (`twelve_always`).
    #[allow(clippy::too_many_arguments)]
    fn size_dynamic_at(
        a: &Args,
        name: &str,
        table: &crate::sizes::Table,
        dir: Option<&Path>,
        c: &ModelConfig,
        row: &'static Support,
        devs: &[Target],
        host: Option<u64>,
        reach: &dyn Fn(&[i32]) -> bool,
        ctx: usize,
        users: usize,
    ) -> Done<LoadPlan> {
        // (the sequences' keys, values and states: the description's lowered as the loader lowers it, at the context, for the users)
        let low = lowered(name, c, ctx + DYN_CHUNK + 16)?;
        let bf16 = Some(crate::dynamic::SeqRoom::of(&low, ctx, DYN_CHUNK));
        let held =
            |seq: Option<crate::dynamic::SeqRoom>, pages: bool| size_dynamic_held(a, name, table, dir, c, row, devs, host, reach, ctx, users, &low, seq, pages);
        let Some(t) = (if twelve_pages(a) { crate::dynamic::SeqRoom::pages(&low, ctx, DYN_CHUNK) } else { None }) else {
            return held(bf16, false);
        };
        let fewer = bf16.as_ref().is_some_and(|b| t.most_bytes(users) <= b.most_bytes(users));
        match (held(bf16, false), held(Some(t), true)) {
            (Ok(b), Ok(p)) => Ok(if twelve_always() || fewer { p } else { b }),
            (Err(_), Ok(p)) => Ok(p),
            (b, _) => b,
        }
    }

    /// The description of the model `c` lowered as the dynamic route's loaders lower it, for `max_pos` positions (`split::lowered_of`), or the refusal of the
    /// model they refuse, in the lowering's words: a shape the kernels do not take, a part no loader runs. Every plan of the route is the lowered description's,
    /// so `fit` refuses what `run` refuses and never sizes such a model by its config's estimate (#680).
    pub(crate) fn lowered(name: &str, c: &ModelConfig, max_pos: usize) -> Done<crate::dynamic::ModelDesc> {
        crate::dynamic::split::lowered_of(c, max_pos).map_err(|e| Refusal::unsupported(format!("{name}: {}", e.msg), unrun_fix()))
    }

    /// The refusal of a hummingbird directory (src/hb_pack.rs) at a block level of the one-GPU route (`layout`: kestrel, linnet or wren; Qwen4's), where `model`
    /// is one: its routed experts are packed at the hummingbird level alone, which is the level it runs at. None for another model or level.
    pub(crate) fn hb_dir_lossy(name: &str, model: &str, layout: Layout) -> Option<Refusal> {
        let block = matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4 | Layout::Int4H | Layout::Int3);
        let dir = local_dir(model).filter(|_| block)?;
        dynamic_level(Some(&dir)).0?;
        Some(Refusal::new(
            format!("{name} is a hummingbird directory: its routed experts are packed at the hummingbird level, the one level it runs at"),
            format!("glyd run {}", model.split_once(':').map_or(model, |m| m.0)),
        ))
    }

    /// The level a model of the dynamic route loads as from `dir` (its files here, where they are), whatever level is asked: a hummingbird directory's
    /// (src/hb_pack.rs: its routed experts are files of their own, which no table of tensors lists), with that directory, else penguin's (a release's
    /// files as stored, or none here yet).
    pub(crate) fn dynamic_level(dir: Option<&Path>) -> (Option<&Path>, &'static str) {
        let hb = dir.filter(|d| matches!(crate::hb_pack::HbDir::open(d), Ok(Some(_))));
        (hb, if hb.is_some() { "hummingbird" } else { "penguin" })
    }

    /// `size_dynamic_at` with the sequences' rule `seq` of the lowered description `low`, its keys and values in 12-bit pages where `pages` (a server's pools with
    /// the whole model on one GPU, else refused: elsewhere each part holds one sequence in rings of its own, in bf16).
    #[allow(clippy::too_many_arguments)]
    fn size_dynamic_held(
        a: &Args,
        name: &str,
        table: &crate::sizes::Table,
        dir: Option<&Path>,
        c: &ModelConfig,
        row: &'static Support,
        devs: &[Target],
        host: Option<u64>,
        reach: &dyn Fn(&[i32]) -> bool,
        ctx: usize,
        users: usize,
        low: &crate::dynamic::ModelDesc,
        seq: Option<crate::dynamic::SeqRoom>,
        pages: bool,
    ) -> Done<LoadPlan> {
        let (family, route) = (row.name, row.route);
        // (the tables its description reads on the host take none of the GPUs' memory: their bytes are the computer's, the checkpoint's files mapped)
        let (table, tables) = crate::dynamic::tables::off_gpu(table, c);
        let table = &table;
        let nl = c.layers().unwrap_or(0);
        let room: Vec<(i32, u64)> = devs.iter().map(|t| (t.ordinal, crate::plan::dynamic_room_of(t.free))).collect();
        let hbm = hbm_of(devs);
        // (a hummingbird directory, src/hb_pack.rs: its routed experts are files of their own, which no table of tensors lists)
        let (hb_dir, level) = dynamic_level(dir);
        let hb = hb_dir.is_some();
        // (a family whose layers are not cut over GPUs at this level (`Support::split_levels`) loads on one GPU: the one with the most room)
        let one_gpu = !row.split_levels.contains(&level);
        let room: Vec<(i32, u64)> = if one_gpu { room.iter().copied().max_by_key(|r| r.1).into_iter().collect() } else { room };
        let hb_experts = match hb_dir {
            Some(d) => crate::dynamic::split::hb_layer_bytes(d, nl).map_err(cannot)?,
            None => Vec::new(),
        };
        // (one sequence's keys, values and states, each layer its share: the description's (`layer_rooms`))
        let rooms = crate::dynamic::layer_rooms(low, ctx, DYN_CHUNK);
        let one_seq = rooms.iter().sum::<u64>();
        // (the loaders that take penguin's 12-bit layout for their bf16 matrices, which an HBM GPU reads faster where it fits: the row says (`Route::bf16_twelve`);
        // a release with no FP8 matrices takes it on every GPU but Ada's where it fits, as the one-GPU paths choose it (`best_layout`) and as their checks
        // of several sequences at once ran)
        let takes_twelve = route.bf16_twelve;
        let no_f8 = !table.rows.iter().any(|r| r.dtype == "F8_E4M3");
        let twelve_faster = hbm || (no_f8 && !devs.is_empty() && devs.iter().all(|t| !crate::weights::smallest_is_fastest(t.cc)));
        // (a stage begins at a layer that takes nothing from the one before it: `stage_starts`)
        let starts = stage_starts(c, nl);
        // (each layer's bytes with its share of the sequences': one sequence's, each layer its own (`layer_rooms`), and `more` beside them with the first layer)
        let with = |more: u64| -> Vec<u64> {
            let mut kv: Vec<u64> = if rooms.len() == nl {
                rooms.clone()
            } else {
                (0..nl).map(|l| one_seq / nl.max(1) as u64 + (l == 0) as u64 * (one_seq % nl.max(1) as u64)).collect()
            };
            if let Some(k) = kv.first_mut() {
                *k += more;
            }
            kv
        };
        let place = |kv: &[u64]| {
            let extra: Vec<u64> = (0..nl).map(|l| kv[l] + hb_experts.get(l).copied().unwrap_or(0)).collect();
            crate::dynamic::split::fit_table_with(table, nl, &room, twelve_faster, takes_twelve, &extra, &starts)
        };
        // (a server's users are held where one GPU holds the whole model beside their least (`SeqRoom::least_bytes`: one sequence's context and every user's states
        // beside); where it does not, the layers cut over GPUs hold one sequence, as a run's)
        let serving = served(a) && seq.is_some();
        let mut served = serving;
        let mut kv_layers = with(seq.as_ref().filter(|_| serving).map_or(0, |s| s.least_bytes(users).saturating_sub(one_seq)));
        let mut fitted = place(&kv_layers);
        // (where no one GPU holds them, the layers cut into stages that hold every user's sequence, each stage each user's keys, values and states of its
        // layers at the context (`Dyn::add_seqs`, #614): where they fit so, and the stages can hold several (no operation that keeps a sequence's data
        // outside its rings and states, no draft of the model's own); else one sequence, as a run's)
        let mut staged_users = false;
        if served && !matches!(&fitted.1, Some((c, d)) if c.is_empty() && d.len() == 1) {
            served = false;
            let many = users > 1 && !row.drafts && crate::dynamic::one_sequence_op(low).is_none();
            let each: Vec<u64> = with(0).iter().map(|b| b * users as u64).collect();
            let staged = if many { Some(place(&each)) } else { None };
            match staged.filter(|f| matches!(&f.1, Some((c, d)) if !c.is_empty() && d.len() > 1)) {
                Some(f) => (staged_users, kv_layers, fitted) = (true, each, f),
                None => {
                    kv_layers = with(0);
                    fitted = place(&kv_layers);
                }
            }
        }
        let ((per, base), cut, coded, mut twelve) = fitted;
        let chosen = a.flag("split").is_some() || a.flag("devices").is_some();
        // (one GPU where one holds the model: more only where it does not, #194)
        let on_one = matches!(&cut, Some((c, d)) if c.is_empty() && d.len() == 1);
        // (every layer across the GPUs, src/dynamic/tp.rs: by default on datacenter GPUs that reach each other directly, where no split is asked for and no
        // one GPU holds the model; a development build's GLYD_TP=1 or 0 says so itself, GLYD_TP_GPUS which GPUs)
        let tp_room: Vec<(i32, u64)> = match crate::tune!("GLYD_TP_GPUS") {
            Some(v) => room.iter().copied().filter(|r| v.split(',').any(|x| x.trim().parse::<i32>().ok() == Some(r.0))).collect(),
            None => room.clone(),
        };
        let tp_devs: Vec<i32> = tp_room.iter().map(|r| r.0).collect();
        let across = route.across != Across::No
            && tp_room.len() > 1
            && !chosen
            && match crate::tune!("GLYD_TP").as_deref() {
                Some("1") => true,
                Some(_) => false,
                None => route.across == Across::Default && hbm && reach(&tp_devs) && !on_one,
            };
        // the expert cache where the GPUs do not hold the model whole, its experts read by one rule whatever their source (`expert_cache`): a hummingbird directory's
        // for any family, its layers cut over the GPUs, never every layer across them; a release's as released (src/tiering.rs, `ExpertCache::Release`: FP4 experts,
        // FP8 ones, lossless bf16 ones; a release of such a row with no experts, the Qwen3.5 layout's dense one, has none to keep there); a family's whose loader packs
        // its experts itself (`ExpertCache::Packed`), every layer across the GPUs where they take it so (`packed_experts` of each GPU's share, `CacheOf::across`)
        // (experts every token takes beside the routed ones, Inkling's: the expert cache places none of them (`experts::held`), so none is kept there; nor a
        // bank several layers read, every expert of which is on its readers' GPU (`Moe::BANK_HELD_NOT_RUN`))
        let described = crate::runtime::describe::describe_config(c).ok();
        let banked = described.as_ref().is_some_and(|d| !d.bank_reads().is_empty());
        let has_experts = table.rows.iter().any(|r| r.name.contains(".experts."))
            && !banked
            && !described.as_ref().is_some_and(|d| {
                d.desc.blocks.iter().any(|b| matches!(&b.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.sink > 0))
            });
        let release_cached = route.expert_cache == ExpertCache::Release && has_experts && !hb && cut.is_none() && !chosen;
        let packed = match route.expert_cache {
            ExpertCache::Packed(tags) if !hb && cut.is_none() && !chosen && has_experts => Some(tags),
            _ => None,
        };
        let across = across && !hb && !release_cached;
        // (looped depth (`kinds::Looped`): its loader runs the whole model on one GPU, every expert there; a plan that cuts its layers over GPUs or puts every
        // layer across them, or keeps its experts in the expert cache where it is not held whole, is refused by name, as the loader refuses it)
        if described.as_ref().is_some_and(|d| d.looped.is_some()) {
            use crate::runtime::kinds::Looped;
            let whole = matches!(&cut, Some((c, d)) if c.is_empty() && d.len() == 1);
            let why = if chosen || across || (cut.is_some() && !whole) {
                Some(Looped::SPLIT_NOT_RUN)
            } else if cut.is_none() && (hb || release_cached || packed.is_some()) {
                Some(Looped::CACHED_NOT_RUN)
            } else {
                None
            };
            if let Some(why) = why {
                return Err(Refusal::unsupported(
                    format!("{name}: {why}; it takes about {} of GPU memory at {level}", gib(per.iter().sum::<u64>() + base)),
                    "A GPU with that much memory free runs it whole (nvidia-smi lists what uses them)",
                ));
            }
        }
        let source = if let Some(dir) = hb_dir.filter(|_| cut.is_none() && !chosen) {
            Some(hb_dir_experts(dir, c, nl, hbm)?)
        } else if release_cached {
            Some(release_experts(table, c, nl, hbm)?)
        } else if let Some(tags) = packed.filter(|_| !across) {
            Some(packed_experts(table, c, nl, hbm, 1, tags)?)
        } else {
            None
        };
        // (a server's users on one GPU beside the expert cache: every user's whole context first (`SeqRoom::plan` of them all, as the pools take them), the engine's
        // work next (`room` keeps it apart), the places what the GPU has left: --users is held, or refused in words with the numbers. Where the places fill more than
        // one GPU, the stages hold one sequence, as a run's)
        let hb = row.levels.contains(&"hummingbird");
        let mut cache = None;
        if let (Some(src), Some(s)) = (&source, seq.as_ref().filter(|_| serving)) {
            let users_kv = |k: usize| with(s.plan(k, u64::MAX).map_or(0, |p| p.1).saturating_sub(one_seq));
            match expert_cache(src, &room, name, &users_kv(users), host, hb) {
                Ok(c) if c.cuts.is_empty() && c.devices.len() == 1 => (served, kv_layers, cache) = (true, users_kv(users), Some(c)),
                Err(_) if room.len() == 1 => {
                    // (one sequence's refusal first, where even one does not fit: the computer's memory, or the GPU's room beside the weights)
                    expert_cache(src, &room, name, &kv_layers, host, hb)?;
                    let most = (1..users).rev().find(|&k| expert_cache(src, &room, name, &users_kv(k), host, hb).is_ok());
                    let gpu = devs.iter().find(|t| t.ordinal == room[0].0);
                    let free = gpu.map_or(0, |t| t.free);
                    let (weights, all) = (src.dense.iter().sum::<u64>() + src.base, s.plan(users, u64::MAX).map_or(0, |p| p.1));
                    return Err(Refusal::unsupported(
                        format!(
                            "{name} at {level}, its experts in the computer's memory, takes about {} of GPU memory for {users} users at {ctx} tokens of context: {} of weights besides the experts, {} of keys, values and states for the users, {} for a token's experts in every layer and {} for the engine's work, and the {} has {} free",
                            gib(weights + all + src.token_bytes() + free.saturating_sub(room[0].1)),
                            gib(weights),
                            gib(all),
                            gib(src.token_bytes()),
                            gib(free.saturating_sub(room[0].1)),
                            gpu.map_or("GPU", |t| t.name.as_str()),
                            gib(free)
                        ),
                        match most {
                            Some(k) => format!("Ask for fewer users (--users {k}) or less context (--context {}), or use a GPU with more memory free", (ctx / 2).max(LOSSY_MIN_CTX)),
                            None => "Ask for less context (--context 4096), or use a GPU with more memory free".to_string(),
                        },
                    ));
                }
                _ => {}
            }
        }
        let cache = match (cache, &source) {
            (Some(c), _) => Some(c),
            (None, Some(src)) => Some(expert_cache(src, &room, name, &kv_layers, host, hb)?),
            // (every layer across the GPUs: each its slice of the big matrices, its sequence's bytes whole, and a slice of each place)
            (None, None) => match packed.filter(|_| across) {
                Some(tags) => Some(expert_cache(&packed_experts(table, c, nl, hbm, tp_room.len(), tags)?, &tp_room, name, &with(0), host, hb)?),
                None => None,
            },
        };
        let held = kv_layers.iter().sum::<u64>();
        // (the weights alone: the sequences' bytes held with them where the layers were cut are counted apart)
        let mut total = (per.iter().sum::<u64>() + base).saturating_sub(held);
        // (the last layers' dense matrices in the computer's memory where a token's experts do not fit beside them on one GPU: how many, their bytes)
        let dense_ram = cache.as_ref().map_or((0, 0), |k| k.dense);
        if let Some(k) = &cache {
            // (the places' plans hold the sequences' bytes with the layers' weights too: every GPU its own across them)
            total = k.on_gpus.saturating_sub(if across { tp_room.len() as u64 * one_seq } else { held });
            twelve = hbm;
        }
        // (what the GPUs would take of the model and of its sequences at the least, for the refusals)
        let need = total + held;
        let (cuts, devices) = if let Some(k) = &cache {
            (k.cuts.clone(), k.devices.clone())
        } else if across {
            // (each GPU its slice of the big matrices and the rest whole: about its share of the bytes and the embedding's and head's)
            // ponytail: the share is an estimate; a GPU that runs out of memory says so at the load
            (Vec::new(), tp_devs.clone())
        } else if chosen {
            let (cuts, devices) = crate::dynamic::split::split_args(a)
                .map_err(|e| Refusal::new(e.msg, "--split 31 --devices 0,1: the layers before 31 on GPU 0, the rest on GPU 1"))?;
            if one_gpu && (!cuts.is_empty() || devices.len() > 1) {
                return Err(Refusal::unsupported(
                    format!("{name} ({family}) loads on one GPU at {level}: its layers are not cut over GPUs"),
                    "Leave out --split; --devices 1 picks the GPU",
                ));
            }
            // (a stage begins only where `stage_starts` says: the loader refuses a layer that takes the picks of another stage's, or reads a compressed part of
            // another stage's layer, after the plan is printed)
            if let Some(l) = cuts.iter().copied().filter(|&l| !starts.get(l).copied().unwrap_or(true)).min() {
                let firsts = (1..nl).filter(|&l| starts.get(l).copied().unwrap_or(true)).take(6).map(|l| l.to_string()).collect::<Vec<_>>().join(", ");
                return Err(if banked {
                    // (a bank several layers read and every layer that reads it in one stage: `stage_starts`)
                    Refusal::unsupported(
                        format!("{name}: a stage at layer {l}: {}", crate::runtime::kinds::Moe::BANK_APART_NOT_RUN),
                        if firsts.is_empty() {
                            "Leave out --split: its layers load on one GPU".to_string()
                        } else {
                            format!("A stage may begin at a layer no layer after it reads a bank before: {firsts}")
                        },
                    )
                } else if crate::dynamic::lower_comp::shares_parts(c) {
                    Refusal::unsupported(
                        crate::dynamic::lower_comp::split_apart_parts(l),
                        format!("A stage may begin at a layer no layer after it reads a compressed part before: {firsts}"),
                    )
                } else {
                    Refusal::unsupported(
                        crate::dynamic::lower::split_apart_picks(l),
                        format!("A stage may begin at a layer whose indexer is its own: {firsts}"),
                    )
                });
            }
            (cuts, devices)
        } else if one_gpu {
            cut.ok_or_else(|| {
                Refusal::unsupported(
                    format!(
                        "{name} needs about {} of GPU memory at {level} on one GPU (its layers are not cut over GPUs), and the GPU here with the most has {} free",
                        gib(need),
                        gib(devs.iter().map(|t| t.free).max().unwrap_or(0))
                    ),
                    "A GPU with that much memory free runs it (nvidia-smi lists what uses them)",
                )
            })?
        } else if banked && cut.is_none() {
            // (a bank several layers read: its layers in one stage with every expert of it on the GPU, none in the expert cache)
            return Err(Refusal::unsupported(
                format!(
                    "{name} needs about {} of GPU memory at {level} on one GPU (its layers read banks of experts, which are not cut over GPUs nor kept in the \
                     expert cache), and the GPU here with the most has {} free",
                    gib(need),
                    gib(devs.iter().map(|t| t.free).max().unwrap_or(0))
                ),
                "A GPU with that much memory free runs it (nvidia-smi lists what uses them)",
            ));
        } else {
            cut.ok_or_else(|| {
                Refusal::unsupported(
                    format!(
                        "{name} needs about {} of GPU memory at penguin, and the {} GPU{} here have {} free",
                        gib(need),
                        devs.len(),
                        if devs.len() == 1 { "" } else { "s" },
                        gib(devs.iter().map(|t| t.free).sum::<u64>())
                    ),
                    "A machine whose GPUs have that much memory free runs it (nvidia-smi lists what uses them)",
                )
            })?
        };
        // the sequences: on one GPU the whole model is one engine (`split::Run::One`), a server's users in pools of what the GPU leaves them (`SeqRoom::plan`); a
        // run's one sequence, and stages and layers across GPUs, one sequence at a time, its rings and states as each part loads them (across: every GPU the whole)
        let whole = cuts.is_empty() && devices.len() == 1 && !across;
        if pages && !(whole && served) {
            return Err(Refusal::unsupported(
                format!("{name}: 12-bit KV pages are a server's pools with the whole model on one GPU; this plan holds one sequence in each part"),
                "Its plan in bf16",
            ));
        }
        // (stages that hold every user's sequence: what their cut was given, `staged_users`, where it is the plan's cut)
        let staged_users = staged_users && cache.is_none() && !across && !chosen && !whole;
        let (users, kv) = if staged_users {
            (users, kv_layers.iter().sum::<u64>())
        } else if let Some(seq) = seq.as_ref().filter(|_| whole && served) {
            let gpu = devs.iter().find(|t| t.ordinal == devices[0]);
            let left = gpu.map_or(0, |t| crate::plan::dynamic_room_of(t.free)).saturating_sub(total);
            seq.plan(users, left).ok_or_else(|| {
                Refusal::unsupported(
                    format!(
                        "{name} at {level} takes about {} of GPU memory for {ctx} tokens of context, its weights {} of it, and the {} has {} free",
                        gib(total + seq.least_bytes(users)),
                        gib(total),
                        gpu.map_or("GPU", |t| t.name.as_str()),
                        gib(gpu.map_or(0, |t| t.free))
                    ),
                    "Ask for less context (--context 4096), or use a GPU with more memory free",
                )
            })?
        } else {
            (1, one_seq * if across { devices.len() as u64 } else { 1 })
        };
        let used: Vec<&Target> = devs.iter().filter(|t| devices.contains(&t.ordinal)).collect();
        let (free, work) = (used.iter().map(|t| t.free).sum::<u64>(), used.iter().map(|t| crate::plan::dynamic_work_of(t.free)).sum::<u64>());
        let host_bytes = cache.as_ref().map_or(0, |k| k.all);
        // (the expert cache: its places, the experts' bytes at their mean, the memory and the disk they take)
        let experts = cache.as_ref().map(|k| {
            // (its layers of experts: a hummingbird directory's own; a release's, the layers the table lists experts of)
            let layers = match hb_dir.and_then(|d| crate::hb_pack::HbDir::open(d).ok().flatten()) {
                Some(d) => d.layers.len(),
                None => crate::dynamic::split::layer_bytes_table(table, nl, 100, 100, &|n| n.contains(".experts.")).0.iter().filter(|&&b| b > 0).count(),
            };
            crate::offload::CachePlan {
                layers,
                experts: k.experts,
                slots: k.places.iter().min().copied().unwrap_or(0),
                expert_bytes: k.all / (layers * k.experts).max(1) as u64,
                in_place: true,
                ram: k.ram,
                own: None,
                copied: false,
            }
        });
        // (each stage's layers' experts: a hummingbird directory's files, else the table's expert tensors)
        let host_per_stage = crate::plan::sizing::stage_shares(
            &if hb_experts.is_empty() {
                crate::dynamic::split::layer_bytes_table(table, nl, 100, 100, &|n| n.contains(".experts.")).0
            } else {
                hb_experts.clone()
            },
            if across { &[] } else { &cuts },
            host_bytes,
        );
        // (each GPU's bytes: across, its share of the weights and its sequence's bytes whole; one GPU, all of them; stages, each its layers' (with their
        // places of the experts, where the expert cache holds them) and its share of the sequence, as the cut counted them)
        let stage_bytes = if across {
            vec![total / devices.len().max(1) as u64 + one_seq; devices.len()]
        } else if devices.len() == 1 {
            vec![total + held]
        } else {
            match (&cache, &source) {
                (Some(k), Some(src)) => {
                    let dense: Vec<u64> = src.dense.iter().zip(&kv_layers).map(|(d, s)| d + s).collect();
                    let mut b = crate::plan::stage_bytes_of(&dense, src.base, &k.cuts, k.devices.len());
                    let bounds: Vec<usize> = std::iter::once(0).chain(k.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
                    for (s, w) in bounds.windows(2).enumerate().take(b.len()) {
                        b[s] += src.places_bytes(w[0]..w[1], k.places.get(s).copied().unwrap_or(0));
                    }
                    b
                }
                _ => crate::plan::stage_bytes_of(&per, base, &cuts, devices.len()),
            }
        };
        Ok(LoadPlan {
            kind: Kind::Dynamic,
            family,
            level,
            layout: if twelve { Layout::Twelve } else { Layout::Tiered },
            context: ctx,
            users,
            chunk: DYN_CHUNK,
            weights: total + host_bytes + dense_ram.1 + tables,
            bf16: 0,
            kv,
            kv12: pages,
            work,
            draft: 0,
            reserve: used.len() as u64 * crate::plan::CONTEXT_FLOOR,
            free,
            gpu: used.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "),
            experts,
            spread: Some(crate::plan::Spread {
                cuts,
                devices,
                across,
                coded,
                twelve,
                places: cache.as_ref().map_or(Vec::new(), |k| k.places.clone()),
                experts_per_layer: cache.as_ref().map_or(0, |k| k.experts),
                host_bytes,
                host_per_stage,
                gpu_bytes: total,
                dense: dense_ram.0,
                dense_bytes: dense_ram.1,
                tables,
                stage_bytes,
            }),
        })
    }

    #[cfg(test)]
    mod fit_tests {
        use super::*;
        use crate::runtime::config::mc;

        fn dense_36l() -> Config {
            Config {
                hidden: 4096,
                layers: 36,
                heads: 32,
                kv_heads: 8,
                head_dim: 128,
                inter: 12288,
                vocab: 151936,
                eps: 1e-6,
                rope_theta: 1e6,
                max_pos: 40960,
                tie: false,
                eos: vec![],
            }
        }

        #[test]
        fn layout_by_gpu() {
            use crate::weights::smallest_is_fastest;
            let gib = 1u64 << 30;
            let m = 16_380_000_000u64; // (the 36-layer dense shape's matrices in bf16)
            let (t, w) = (Layout::Tiered, Layout::Twelve);
            // (the GPU, its class, its memory, the layout it is given for an 8B model)
            for (gpu, cc, mem, want) in [
                ("L4", (8, 9), 22, t),
                ("RTX 4090", (8, 9), 24, t),
                ("L40S", (8, 9), 48, t),
                ("A10", (8, 6), 24, w),
                ("RTX 3090", (8, 6), 24, w),
                ("A100 40 GB", (8, 0), 40, w),
                ("A100 80 GB", (8, 0), 80, w),
                ("H100", (9, 0), 80, w),
                ("GH200", (9, 0), 96, w),
                ("B200", (10, 0), 180, w),
                ("RTX 5090", (12, 0), 32, w),
            ] {
                assert_eq!(best_layout(cc, mem * gib, m, 1_000_000).0, want, "{gpu}");
                assert_eq!(choose_layout(None, cc, mem * gib, m, 1_000_000).0, want, "{gpu} with no flag");
                // --layout wins on every GPU, either way
                assert_eq!(
                    choose_layout(Some(Layout::Tiered), cc, mem * gib, m, 1_000_000),
                    (Layout::Tiered, "as asked".to_string()),
                    "{gpu} asked for the tiered layout"
                );
                assert_eq!(choose_layout(Some(Layout::Twelve), cc, mem * gib, m, 1_000_000).0, Layout::Twelve, "{gpu} asked for the 12-bit layout");
            }
            // a 24 GiB A10 for a 14B-class model: 12.04 bits do not fit, 10.8 do
            let (l, why) = best_layout((8, 6), 24 * gib, 33_000_000_000, 1_000_000);
            assert_eq!(l, Layout::Tiered);
            assert!(why.contains("only the mma layout fits"), "{why}");
            // neither fits (a 32B model on that A10): the GPU's own layout, and the fit check refuses the model
            assert_eq!(best_layout((8, 6), 24 * gib, 64_000_000_000, 1_000_000).0, Layout::Twelve);
            // the knob: only Ada has the smallest layout as the fastest
            assert!(smallest_is_fastest((8, 9)) && !smallest_is_fastest((8, 0)) && !smallest_is_fastest((9, 0)) && !smallest_is_fastest((8, 6)));
        }

        #[test]
        fn the_dense_kind_on_the_gpus() {
            let c = dense_36l();
            // weights near the measured 10.2 GiB of the engine's record
            let w = weights(&c, Layout::Tiered);
            assert!((10 << 30..11_500_000_000u64).contains(&w), "{w}");
            // an L4 (22.5 GiB free): the want of 8,192 tokens, the 4,096 chunk with cuBLAS
            let l4 = qwen3_fit(&c, "dense-36l", "NVIDIA L4", 22 << 30, Layout::Tiered, None, 1, true).unwrap();
            assert_eq!((l4.context, l4.chunk), (8192, 4096), "{l4:?}");
            assert!(l4.gpu_total() < 22 << 30);
            // the whole 40,960-token window fits an L4 too: the lossless cache is small
            assert_eq!(qwen3_fit(&c, "dense-36l", "NVIDIA L4", 22 << 30, Layout::Tiered, Some(40960), 1, true).unwrap().context, 40960);
            // asking for more than fits is refused, with what fits
            let r = qwen3_fit(&c, "dense-36l", "NVIDIA L4", 13 << 30, Layout::Tiered, Some(40960), 1, true).unwrap_err();
            assert!(r.fix.starts_with("Ask for less: --context ") && r.code == crate::ui::CANNOT, "{r}");
            // a smaller GPU: less context than the want, or a smaller chunk
            let small = qwen3_fit(&c, "dense-36l", "NVIDIA L4", 13 << 30, Layout::Tiered, None, 1, true).unwrap();
            assert!(small.context >= CTX_MIN, "{small:?}");
            assert!(small.gpu_total() < 13 << 30, "{small:?}");
            // too small altogether: refused, status 3
            assert_eq!(qwen3_fit(&c, "dense-36l", "NVIDIA L4", 8 << 30, Layout::Tiered, None, 1, true).unwrap_err().code, crate::ui::CANNOT);
            // more than the model's own context
            assert!(qwen3_fit(&Config { max_pos: 2048, ..dense_36l() }, "tiny", "NVIDIA L4", 22 << 30, Layout::Tiered, Some(4096), 1, true).is_err());
        }

        /// One rule sizes every one-GPU path (P2f): a context asked that does not fit is refused, at any level, with the longest that does, and that one loads; where
        /// none is asked, the most the room holds (cut to the path's grain and page), and a scheduler of rooms (`fewer`) sizes one sequence's where several do not fit.
        #[test]
        fn one_rule_sizes_every_one_gpu_path() {
            let q35 = crate::runtime::config::ModelConfig::parse(
                &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35_configs.json")).unwrap(),
            )
            .unwrap();
            let text = serde_json::Value::Object(q35.top["Qwen/Qwen3.8-27B"].as_object().unwrap().clone()).to_string();
            let a = |ctx: &str| crate::args::Args::from(["run", "Qwen/Qwen3.8-27B", "--context", ctx].iter().map(|s| s.to_string()));
            let free = 23u64 << 30;
            // (a computer with no memory to spare: the one-GPU rule alone, not the step that keeps a dense model's last layers there, #636)
            let r =
                lossy_plan_with(&a("131072"), "Qwen/Qwen3.8-27B", Layout::Int4, &mc(&text), None, free, "NVIDIA GeForce RTX 4090", None, Some(0)).unwrap_err();
            let most = r.fix.strip_prefix("Ask for less: --context ").unwrap_or_else(|| panic!("{r}")).to_string();
            assert!(r.what.contains("at 131072 tokens of context"), "{r}");
            let p = lossy_plan_with(&a(&most), "Qwen/Qwen3.8-27B", Layout::Int4, &mc(&text), None, free, "NVIDIA GeForce RTX 4090", None, Some(0)).unwrap();
            assert!(p.context.to_string() == most && p.gpu_total() <= free, "{p:?}");
            // the rule itself: grain and page, and one sequence's room where `fewer`
            let n = |users: usize, fewer: bool, grain: usize, page: usize| Needs {
                kind: Kind::Qwen35,
                family: "Qwen3.5",
                layout: Layout::Int4,
                weights: 1000,
                bf16: 0,
                per_seq: 100,
                per_token: 10,
                once: Once::default(),
                users,
                fewer,
                draft: 0,
                chunks: vec![(2048, 0)],
                want: 1 << 20,
                least: 16,
                cap: 1 << 20,
                grain,
                page,
            };
            let free = reserve_of(0) + 1000 + 100 + 10 * 1000 + 5;
            assert_eq!(one_gpu(&n(1, false, 1, 1), free, None, "g").unwrap().context, 1000);
            assert_eq!(one_gpu(&n(1, false, 256, 1), free, None, "g").unwrap().context, 768);
            assert_eq!(one_gpu(&n(1, false, 1, 16), free, None, "g").unwrap().context, 992);
            // (four users: each a quarter of the room, or, where the engine takes fewer, the least context for one at least)
            assert_eq!(one_gpu(&n(4, false, 1, 1), free, None, "g").unwrap().context, (10_000 + 100 + 5 - 400) / 40);
            assert!(one_gpu(&n(4, false, 1, 1), free, Some(1000), "g").is_err());
            assert_eq!(one_gpu(&n(4, true, 1, 1), free, Some(1000), "g").unwrap().context, 1000);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::config::mc;

    /// The planner and the command line name no family outside the lines listed here (the owner's rule: one operation per layer kind, nothing outside the
    /// descriptions and the support table branches on a family), so the residue cannot grow back: in src/plan.rs and src/cli.rs, besides their tests (an item
    /// after `#[cfg(test)]`, and the tests' module), a line naming a family's row (`Family::`), its typed config (`ConfigG4`, ...), its module (`crate::gemma4::`,
    /// `dynamic::nemotron::`, ...), its plan's engine (`Kind::Gemma4`, ...), its architecture or model type in words (`ForCausalLM`, `.contains("nemotron`,
    /// ...) fails here unless it is listed, each with the reason it stays.
    /// The experts of a row whose loader packs them itself (`ExpertCache::Packed`, Kimi-K3's) are planned from the Moe kind's shape in the description and the
    /// row's layouts (`packed_experts`): on Kimi-K3's and Kimi-K3.1-Pro's released headers, every layer cut over GPUs and every layer across 8, the source is
    /// the one its family's own reader made (`kimi::ConfigKimi`, the loader's `dynamic::kimi::expert_bytes`, the experts' tensors by their names), to the byte;
    /// a release whose experts are not stored with their scales, which that loader does not read, is refused in words.
    #[test]
    fn a_loaders_own_packs_are_planned_from_the_description() {
        use sizing::CacheOf;
        let tags = match crate::support::row(crate::support::Family::Kimi).route.expert_cache {
            crate::support::ExpertCache::Packed(t) => t,
            other => panic!("{other:?}"),
        };
        // (the family's own reader's source, as the planner made it before)
        let by_family = |table: &crate::sizes::Table, m: &ModelConfig, nl: usize, twelve: bool, across: usize| -> CacheOf {
            let c = crate::kimi::ConfigKimi::of(m, "config.json", None).unwrap();
            let bf16 = if twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
            let expert = crate::dynamic::kimi::expert_bytes(&c).unwrap();
            let e = &c.experts;
            let all = (c.moe.iter().filter(|&&m| m).count() * e.experts) as u64 * expert;
            let of = |dense, base, ram, place| CacheOf {
                dense,
                base,
                ram,
                own: Vec::new(),
                moe: c.moe.clone(),
                place,
                experts: e.experts,
                top_k: e.top_k,
                all,
                disk: false,
                across: across.max(1),
                starts: if across > 1 { Vec::new() } else { sizing::stage_starts(m, nl) },
            };
            if across > 1 {
                let n = across as u64;
                let mut held = 0u64;
                for t in &table.rows {
                    if t.name.contains(".block_sparse_moe.experts.")
                        || matches!(crate::sizes::classify(&t.name, c.layers), crate::sizes::Part::Vision | crate::sizes::Part::Mtp)
                    {
                        continue;
                    }
                    let matrix = t.shape.len() == 2 && t.shape.iter().all(|&d| d >= 256);
                    let b = if t.dtype == "BF16" && matrix { t.bytes * bf16 / 100 } else { t.bytes };
                    let sliced = matrix && !t.name.contains("embed_tokens") && t.shape[0] % (64 * n) == 0 && t.bytes >= 16 << 20;
                    held += if sliced { b / n } else { b };
                }
                return of(vec![0; c.moe.len()], held, Vec::new(), expert / n);
            }
            let (dense, base) =
                crate::dynamic::split::layer_bytes_table(table, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| !n.contains(".block_sparse_moe.experts."));
            let ram = crate::dynamic::split::ram_bytes_table(table, nl, "Kimi-K3", crate::dynamic::split::CODED_PCT, bf16);
            of(dense, base, ram, expert)
        };
        for release in ["Kimi-K3", "Kimi-K3.1-Pro"] {
            let (text, table) = recorded_release(release);
            let m = mc(&text);
            let nl = m.num("num_hidden_layers").unwrap();
            for (twelve, across) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
                let got = sizing::packed_experts(&table, &m, nl, twelve, across, tags).unwrap_or_else(|r| panic!("{release}: {}", r.what));
                let want = by_family(&table, &m, nl, twelve, across);
                assert_eq!(format!("{got:?}"), format!("{want:?}"), "{release}, 12-bit {twelve}, across {across}");
            }
        }
        // (experts not stored with their scales: the release's config without its quantization)
        let (text, table) = recorded_release("Kimi-K3");
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        v["text_config"].as_object_mut().unwrap().remove("quantization_config");
        let m = mc(&v.to_string());
        let r = sizing::packed_experts(&table, &m, 93, false, 1, tags).unwrap_err();
        assert!(r.what.contains("packs experts released quantized, each matrix with its scales"), "{}", r.what);
    }

    #[test]
    fn the_planner_and_the_command_line_name_no_family() {
        // (a line that stays, by a part of it, and why)
        let allowed: [(&str, &str, &str); 19] = [
            ("plan.rs", "use crate::qwen35::Pack35;", "the save's pack: every description's matrices (`pack::described`), the type named where it began"),
            ("plan.rs", "kept: Vec<crate::qwen35::Tensor35>,", "the save's kept tensor: every description's, as above"),
            ("plan.rs", "kind: Kind::Qwen3,", "`dense_fit`, the one sizer of the rows sized `Sizing::Dense`: its plans' engine is the plain dense kind's"),
            (
                "plan.rs",
                "mode: crate::qwen4x::PackMode::of(pack, false),",
                "`codes_plan`, the rows whose experts come from a codes pack (`ExpertCache::Codes`): the pack's modes, its format's",
            ),
            ("plan.rs", "pub mode: crate::qwen4x::PackMode,", "as above"),
            ("plan.rs", "sides: crate::qwen4x::PackMode::of(pack, false).side(pack)", "as above: the sidecars the pack's mode names"),
            (
                "plan.rs",
                "let form = mode_asked(a).map(|m| crate::dynamic::qwen4x::Form::of_mode(m, pack));",
                "a codes pack's mode named as a tag (`MODEL:fast`): the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "None => crate::qwen4x::PackMode::of(pack, false).side(pack).into_iter().collect(),",
                "a codes pack's mode named as a tag (`MODEL:fast`): the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "if let Some((_, pack)) = crate::qwen4x::PackMode::by_name(mode).and_then(|m| published_pack(model, m)) {",
                "a codes pack's mode named as a tag (`MODEL:fast`): the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "pub fn mode_asked(a: &Args) -> Option<crate::qwen4x::PackMode> {",
                "a codes pack's mode named as a tag (`MODEL:fast`): the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "crate::qwen4x::PackMode::by_name(word)",
                "a codes pack's mode named as a tag (`MODEL:fast`): the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "static MODE: std::sync::OnceLock<crate::qwen4x::PackMode> = std::sync::OnceLock::new();",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "pub fn mode_named() -> Option<crate::qwen4x::PackMode> {",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "plan.rs",
                "pub fn published_pack(model: &str, mode: crate::qwen4x::PackMode) -> Option<(PathBuf, PathBuf)> {",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "cli.rs",
                "let mode = crate::plan::sizing::mode_named().map(crate::qwen4x::PackMode::name);",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "cli.rs",
                "pub(crate) fn fetch_published(model: &str, mode: crate::qwen4x::PackMode, ui: &RefCell<Ui>) -> Done<()> {",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "cli.rs",
                "let mode = crate::plan::sizing::mode_named().unwrap_or(crate::qwen4x::PackMode::Precise);",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "cli.rs",
                "let form = crate::dynamic::qwen4x::Form::of_mode(mode, &pack);",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
            (
                "cli.rs",
                "if let Ok((gb, per_layer)) = crate::dynamic::qwen4x::monitor_places(&sp, &c, &pack, &form) {",
                "a codes pack's mode named as a tag (`MODEL:fast`), and the published pack it names: the pack's modes, its format's, as above",
            ),
        ];
        let families = ["gemma", "nemotron", "qwen", "glm", "kimi", "deepseek", "muse"];
        let named = |code: &str| -> bool {
            let low = code.to_ascii_lowercase();
            code.contains("Family::")
                || ["ConfigG4", "ConfigNemotronH", "Config35", "ConfigGlm", "ConfigKimi", "ConfigMuse", "ConfigQx", "ConfigV4"].iter().any(|t| code.contains(t))
                || ["Kind::Gemma4", "Kind::NemotronH", "Kind::Qwen3"].iter().any(|t| code.contains(t))
                || ["gemma4", "nemotron", "qwen35", "glm", "kimi", "muse", "qwen4x", "deepseek_v4", "dense"]
                    .iter()
                    .any(|m| code.contains(&format!("crate::{m}::")) || code.contains(&format!("dynamic::{m}::")))
                || code.contains("ForCausalLM")
                || code.contains("ForConditionalGeneration")
                || code.contains("is_gemma4")
                || families.iter().any(|f| ["contains(\"", "starts_with(\"", "== \"", "!= \""].iter().any(|op| low.contains(&format!("{op}{f}"))))
        };
        let mut found = Vec::new();
        for (file, text) in [("plan.rs", include_str!("plan.rs")), ("cli.rs", include_str!("cli.rs"))] {
            // (the code before the tests' module, an item after `#[cfg(test)]` left out by its braces)
            let code = text.split("\n#[cfg(test)]\nmod tests {").next().unwrap();
            let (mut skip, mut depth, mut opened) = (false, 0i64, false);
            for (i, line) in code.lines().enumerate() {
                let t = line.trim_start();
                if t.starts_with("#[cfg(test)]") {
                    (skip, depth, opened) = (true, 0, false);
                    continue;
                }
                let bare = t.split(" //").next().unwrap_or("");
                if skip {
                    depth += bare.matches('{').count() as i64 - bare.matches('}').count() as i64;
                    opened |= bare.contains('{');
                    if opened && depth <= 0 || !opened && bare.ends_with(';') {
                        skip = false;
                    }
                    continue;
                }
                if t.starts_with("//") || !named(bare) {
                    continue;
                }
                if !allowed.iter().any(|(f, part, _)| *f == file && bare.contains(part)) {
                    found.push(format!("{file}:{}: {}", i + 1, t));
                }
            }
        }
        assert!(
            found.is_empty(),
            "a family named in the planner or the command line (list it here with its reason, or read it from the description or the support row):\n{}",
            found.join("\n")
        );
        assert!(allowed.iter().all(|(_, _, why)| !why.is_empty()));
    }

    /// The rows a step's draws see fit the dynamic route's work many times over at the most users a step takes and the largest vocabulary of the dynamic route's families
    /// (Gemma 4's 262,144): 64 MiB of the 3 GiB the work holds before the GPU's share.
    #[test]
    fn the_draws_rows_are_a_part_of_the_work() {
        let most = draw_rows_bytes(262_144, crate::sched::MAX_USERS);
        assert_eq!(most, 64 << 20);
        assert!(most * 16 <= dynamic_work_of(0), "{most} of {}", dynamic_work_of(0));
    }

    /// The planner's keys and values a token (`Shape::kv_full`, `kv_sliding`) against what the executor's pools take a token (each ring's `token_bytes`, bf16), for a random case of each
    /// attention kind: plain and sliding attention (Gemma 4's), the gated attention beside recurrent layers (Qwen3.5's layout), latent attention with its indexer's sparse keys
    /// (GLM-5.3-Flash's toy case, as glmrandom makes it), compressed entries beside a window and an indexer (DeepSeek-V4's small random case). The same bytes, exactly.
    #[cfg(feature = "dev")]
    #[test]
    fn the_planners_keys_and_values_a_token_are_the_pools() {
        use crate::dynamic::Stage;
        let fixture = |f: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
        let qwen35: serde_json::Value = serde_json::from_str(&fixture("qwen35_tiny_manifest.json")).unwrap();
        let q35 = qwen35["config"].as_str().unwrap().to_string();
        let glm = fixture("glm5_next_toy_config.json");
        // (a manifest's config: the text its `config` holds)
        let fixture_config = |f: &str| serde_json::from_str::<serde_json::Value>(&fixture(f)).unwrap()["config"].as_str().unwrap().to_string();
        let cases: Vec<(&str, String, crate::dynamic::ModelDesc)> = vec![
            ("plain and sliding attention", crate::logits::GEMMA4_RANDOM_CONFIG.to_string(), {
                crate::dynamic::gemma4::describe(&crate::gemma4::ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, false).unwrap())
            }),
            ("gated attention beside recurrent layers", q35.clone(), {
                let c = crate::qwen35::Config35::parse(&q35, "qwen35", None).unwrap();
                crate::dynamic::qwen35::describe(&c, &Stage::whole(c.layers)).unwrap()
            }),
            ("latent attention and its indexer's keys", glm.clone(), {
                let c = crate::glm::ConfigGlm::parse(&glm, "GLM-5.3-Flash", None).unwrap();
                crate::dynamic::glm::describe(&c, &Stage::whole(c.layers)).unwrap()
            }),
            ("plain attention in layers run twice (looped depth)", fixture_config("nanbeige_tiny_manifest.json"), {
                let text = fixture_config("nanbeige_tiny_manifest.json");
                let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
                crate::dynamic::lower::dense(&kinds, vec![2], 4096).unwrap()
            }),
            ("compressed entries, a window and an indexer", crate::dsv4_ref::SMALL_CONFIG.to_string(), {
                let c = crate::deepseek_v4::ConfigV4::parse(crate::dsv4_ref::SMALL_CONFIG, "random", None).unwrap();
                let vo = crate::dynamic::deepseek_v4::V4Opts::of(crate::weights::Layout::Tiered, 1024);
                let kinds = crate::runtime::describe::describe(&serde_json::from_str(crate::dsv4_ref::SMALL_CONFIG).unwrap()).unwrap();
                crate::dynamic::lower::deepseek_v4(&kinds, vec![1], 1 << 20, &Stage::whole(c.layers), &vo).unwrap()
            }),
        ];
        let mut bad = Vec::new();
        for (kind, text, d) in &cases {
            let sh = Shape::from_config(text).unwrap();
            let full: usize = d.rings.iter().filter(|r| r.window == 0).map(|r| r.token_bytes()).sum();
            let sliding: usize = d.rings.iter().filter(|r| r.window > 0).map(|r| r.token_bytes()).sum();
            eprintln!("{kind}: the pools {full} + {sliding} (sliding) bytes a token, the planner {} + {}", sh.kv_full, sh.kv_sliding);
            if (sh.kv_full, sh.kv_sliding) != (full as f64, sliding as f64) {
                bad.push(format!("{kind}: the pools {full} + {sliding}, the planner {} + {}", sh.kv_full, sh.kv_sliding));
            }
            // (in 12-bit pages: each ring the pages take (kv12::shapes) at the planner's bytes a token there, which kv12check holds to the pages' own; the others as bf16)
            let taken: Vec<Option<crate::dynamic::kv12::KvShape>> = (0..d.rings.len()).map(|r| crate::dynamic::kv12::pages_shape(d, r)).collect();
            let bytes = |i: usize| taken[i].as_ref().map_or(d.rings[i].token_bytes(), |k| sizing::kv12_token_bytes(k.heads, k.channels, k.one) as usize);
            let full12: usize = (0..d.rings.len()).filter(|&i| d.rings[i].window == 0).map(bytes).sum();
            let sliding12: usize = (0..d.rings.len()).filter(|&i| d.rings[i].window > 0).map(bytes).sum();
            eprintln!("{kind}: in 12-bit pages the pools {full12} + {sliding12}, the planner {} + {}", sh.kv12_full, sh.kv12_sliding);
            if (sh.kv12_full, sh.kv12_sliding) != (full12 as f64, sliding12 as f64) {
                bad.push(format!("{kind}: in 12-bit pages the pools {full12} + {sliding12}, the planner {} + {}", sh.kv12_full, sh.kv12_sliding));
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    /// The rings of each family whose description the 12-bit pages take, as the planner reads them from the config and as the executor's pools take them
    /// (`kv12::pages_shape`): a random case of Gemma 4 (sliding rings of 256 channels, K = V global ones of 512) and the gemma-4-12B release's config, the Qwen3.5
    /// layout's gated attention (and its wide case), the plain dense kind, Kimi-K3's and GLM-5.3-Flash's latents: (heads, channels, one stream, window) each.
    #[cfg(feature = "dev")]
    fn twelve_bit_cases() -> Vec<(&'static str, String, Vec<(usize, usize, bool, usize)>)> {
        use crate::dynamic::Stage;
        let manifest = |f: &str| -> String {
            let v: serde_json::Value = serde_json::from_str(&fixture(f)).unwrap();
            v["config"].as_str().map(String::from).unwrap_or_else(|| v["config"].to_string())
        };
        let rings = |d: &crate::dynamic::ModelDesc| -> Vec<(usize, usize, bool, usize)> {
            let mut v: Vec<_> =
                (0..d.rings.len()).filter_map(|r| crate::dynamic::kv12::pages_shape(d, r)).map(|s| (s.heads, s.channels, s.one, s.window)).collect();
            v.sort_unstable();
            v
        };
        let gemma = |text: &str| rings(&crate::dynamic::gemma4::describe(&crate::gemma4::ConfigG4::parse(text, None, false).unwrap()));
        let q35 = |text: &str| {
            let c = crate::qwen35::Config35::parse(text, "qwen35", None).unwrap();
            rings(&crate::dynamic::qwen35::describe(&c, &Stage::whole(c.layers)).unwrap())
        };
        let dense = |text: &str| {
            let dir = std::env::temp_dir().join(format!("glyd-plan-twelve-dense-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), text).unwrap();
            let d = crate::dynamic::dense::lowered(&dir).unwrap_or_else(|e| panic!("{}", e.msg));
            let _ = std::fs::remove_dir_all(&dir);
            rings(&d)
        };
        let kimi: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
        let kimi = kimi["config"].as_str().unwrap().to_string();
        let kc = crate::kimi::ConfigKimi::parse(&kimi, "Kimi-K3", None).unwrap();
        let kd = crate::dynamic::kimi::describe(&kc, &Stage::whole(kc.layers), &vec![(true, true); kc.layers], false).unwrap();
        let glm = fixture("glm5_next_toy_config.json");
        let gc = crate::glm::ConfigGlm::parse(&glm, "GLM-5.3-Flash", None).unwrap();
        let gd = crate::dynamic::glm::describe(&gc, &Stage::whole(gc.layers)).unwrap();
        // (GLM-5.3's full-size layout, its random case's config: the latent attention on every layer, its indexer's ring bf16)
        let dsa = fixture("glm_moe_dsa_toy_config.json");
        let dk = crate::runtime::describe::describe(&serde_json::from_str(&dsa).unwrap()).unwrap();
        let dd = crate::dynamic::lower::latent_moe(&dk, Vec::new(), 4096, &Stage::whole(dk.desc.blocks.len() / 2)).unwrap_or_else(|e| panic!("{}", e.msg));
        let (g4, g12, q, qw, dn) = (
            crate::logits::GEMMA4_RANDOM_CONFIG.to_string(),
            fixture("gemma4_12b_config.json"),
            manifest("qwen35_tiny_manifest.json"),
            manifest("qwen35_wide_tiny_manifest.json"),
            manifest("dense_tiny_manifest.json"),
        );
        vec![
            ("gemma4 (random)", g4.clone(), gemma(&g4)),
            ("gemma-4-12B", g12.clone(), gemma(&g12)),
            ("qwen35 (random)", q.clone(), q35(&q)),
            ("qwen35-wide (random)", qw.clone(), q35(&qw)),
            ("dense (random)", dn.clone(), dense(&dn)),
            ("Kimi-K3", kimi, rings(&kd)),
            ("glm (random)", glm, rings(&gd)),
            ("glm-dsa (random)", dsa, rings(&dd)),
        ]
    }

    /// The planner's 12-bit rings from a config hold the executor's pools' (`twelve_bit_cases`), every family whose description the pages take, each at the pool's
    /// bytes a token and once-only bytes (`kv12::token_bytes`, `kv12::once_bytes`, the pool's own functions): the load plans of the families whose runs put their
    /// keys and values in the pages (Gemma 4's `ConfigG4::rings12`, the plain dense kind's `sizing::dense_rings`) are the pools' rings exactly; the general plan's
    /// (`Shape::kv12_rings`) every pool ring at least (Kimi-K3's config names its delta-attention layers in its own key, which the general plan does not read: it
    /// counts every layer a latent attention, more bytes and never fewer).
    #[cfg(feature = "dev")]
    #[test]
    fn the_planners_twelve_bit_rings_are_the_pools() {
        let tuples = |v: &[crate::dynamic::kv12::KvShape]| {
            let mut t: Vec<_> = v.iter().map(|s| (s.heads, s.channels, s.one, s.window)).collect();
            t.sort_unstable();
            t
        };
        let cases = twelve_bit_cases();
        for (name, text, pools) in &cases {
            assert!(!pools.is_empty(), "{name}: no ring in 12-bit pages");
            let mut planned = tuples(&Shape::from_config(text).unwrap().kv12_rings);
            eprintln!("{name}: {} rings in 12-bit pages, the general plan counts {}", pools.len(), planned.len());
            for r in pools {
                let at = planned.iter().position(|x| x == r).unwrap_or_else(|| panic!("{name}: the general plan does not count a ring {r:?}"));
                planned.remove(at);
            }
            if name.contains("gemma") {
                assert_eq!(&tuples(&crate::gemma4::ConfigG4::parse(text, None, false).unwrap().rings12()), pools, "{name}: Gemma 4's load plan's rings");
            }
            if name.starts_with("dense") {
                assert_eq!(
                    &tuples(&sizing::dense_rings(&crate::weights::Config::parse(text, "c", None).unwrap(), true)),
                    pools,
                    "{name}: the dense load plan's rings"
                );
            }
        }
        assert_eq!(cases.len(), 8);
    }

    /// The rule (R4b, #332): a plan never promises more tokens than the pool it sizes holds, in bf16 pages and in 12-bit pages. Gemma 4's load plan (the random case's
    /// config and gemma-4-12B's: sliding rings of 256, K = V global ones of 512) and the plain dense kind's (the random case's config and the 36-layer shape), for one user
    /// and eight, served, on GPUs whose memory binds the context: a pool made by the executor's rule (`Dyn::page` of a plan's bytes: what the 12-bit pages spend once
    /// and each group's block 0 off the top, then `rows::pool_blocks` over each group's bytes a token, every sliding group a window and a chunk a sequence) from the
    /// plan's keys and values holds one sequence's planned context (the plan's users share the pool: `fewer`), and the plan's reserve over the executor's
    /// (`Dyn::page`'s 512 MiB) holds the block tables.
    #[cfg(feature = "dev")]
    #[test]
    fn a_plan_never_promises_more_tokens_than_its_pool_holds() {
        use crate::dynamic::kv12;
        let gib = 1u64 << 30;
        // (the pool of a plan: groups (bytes a token, its sliding window or 0) of 12-bit rings where `twelve`, else bf16; what the pages spend once; one sequence's context
        // held, every group)
        let pool_holds = |p: &LoadPlan, groups: &[(u64, usize)], rings: &[kv12::KvShape], zero: u64| -> bool {
            // (the loader's budget: the plan's bytes less what the 12-bit pages spend once and each group's block 0, `rows::SeqRoom::pool_budget`)
            let (once, chunk) = (kv12::once_bytes(rings, p.context, p.chunk) + zero, p.chunk);
            let per: Vec<usize> = groups.iter().map(|g| g.0 as usize).collect();
            let keep: Vec<Option<usize>> = groups.iter().map(|g| (g.1 > 0).then_some(g.1 + chunk)).collect();
            let covers = vec![16; groups.len()];
            let most: Vec<usize> = keep.iter().map(|&k| p.users * crate::dynamic::seq_blocks(k, p.context, 16)).collect();
            let tables = (p.users * groups.len() * p.context.div_ceil(16) * 4) as u64;
            let budget = p.kv.saturating_sub(once) as usize;
            let least: Vec<usize> = keep.iter().map(|&k| crate::dynamic::seq_blocks(k, p.context, 16)).collect();
            let blocks = crate::dynamic::pool_blocks(budget, &per, &covers, &keep, &most, &least);
            tables <= reserve_of(0) - (512 << 20)
                && blocks.iter().zip(&keep).all(|(&b, k)| match k {
                    Some(k) => b >= crate::dynamic::seq_blocks(Some(*k), p.context, 16),
                    None => b * 16 >= p.context,
                })
        };
        let mut checked: Vec<(u32, bool, usize)> = Vec::new();
        for text in [crate::logits::GEMMA4_RANDOM_CONFIG.to_string(), fixture("gemma4_12b_config.json")] {
            let cfg = crate::gemma4::ConfigG4::parse(&text, None, false).unwrap();
            for (twelve, users) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
                for room in [2u64 << 20, 8 << 20, 32 << 20, 64 << 20, 256 << 20, gib, 6 * gib, 16 * gib] {
                    let lv = sizing::level_of(&args(&["run", "g"]), "g", "g", crate::weights::Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap();
                    let n = sizing::LevelOf { weights: 0, bf16: 0, ..lv }.needs(crate::weights::Layout::Tiered, users, twelve, true, 0);
                    let free = reserve_of(0) + LOSSY_WORK + room;
                    let Ok(p) = sizing::one_gpu(&n, free, None, "g") else { continue };
                    let bytes = |k: crate::gemma4::KindG4| {
                        let (d, nk, _) = cfg.attn_of(k);
                        let s = kv12::ring_shape(nk, d, cfg.heads, 0, false).filter(|_| twelve);
                        s.map_or((nk * d * 4) as u64, |s| kv12::token_bytes(s.heads, s.channels, s.one))
                    };
                    let count = |k: crate::gemma4::KindG4| cfg.kinds.iter().filter(|&&x| x == k).count() as u64;
                    let groups = [
                        (count(crate::gemma4::KindG4::Sliding) * bytes(crate::gemma4::KindG4::Sliding), cfg.window),
                        (count(crate::gemma4::KindG4::Global) * bytes(crate::gemma4::KindG4::Global), 0),
                    ];
                    let rings = if twelve { cfg.rings12() } else { Vec::new() };
                    assert!(
                        pool_holds(&p, &groups, &rings, sizing::block_zero(&cfg.group_token_bytes())),
                        "Gemma 4 ({} layers), {} pages, {users} users, {room} bytes: {p:?}",
                        cfg.layers,
                        if twelve { "12-bit" } else { "bf16" }
                    );
                    checked.push((cfg.layers as u32, twelve, users));
                }
            }
        }
        let dense_case: serde_json::Value = serde_json::from_str(&fixture("dense_tiny_manifest.json")).unwrap();
        for text in [dense_case["config"].as_str().map(String::from).unwrap_or_else(|| dense_case["config"].to_string()), DENSE_36L.to_string()] {
            let cfg = crate::weights::Config::parse(&text, "c", None).unwrap_or_else(|e| panic!("{}", e.msg));
            for (twelve, users) in [(false, 1), (true, 1), (false, 8), (true, 8)] {
                for room in [2u64 << 20, 8 << 20, 32 << 20, 64 << 20, 256 << 20, gib, 6 * gib, 16 * gib] {
                    let n = sizing::dense_needs(&cfg, "dense", crate::weights::Layout::Tiered, users, false, twelve, true);
                    let free = n.weights + reserve_of(0) + n.chunks.last().unwrap().1 + room;
                    let Ok(p) = sizing::one_gpu(&n, free, None, "g") else { continue };
                    let groups = [(sizing::kv_per_token(&cfg, twelve), 0)];
                    assert!(
                        pool_holds(&p, &groups, &sizing::dense_rings(&cfg, twelve), sizing::block_zero(&[sizing::kv_per_token(&cfg, false)])),
                        "dense ({} layers), {} pages, {users} users, {room} bytes: {p:?}",
                        cfg.layers,
                        if twelve { "12-bit" } else { "bf16" }
                    );
                    checked.push((1000 + cfg.layers as u32, twelve, users));
                }
            }
        }
        checked.dedup();
        // (every config, page format and user count: some plan of each checked)
        assert_eq!(checked.len(), 16, "{checked:?}");
    }

    /// #641: a family its description is the whole of (`Family::Layers`: Domyn Edge, Granite Swash, Mellum 2) is sized from that description as every
    /// one-GPU row is, with no reader of its own: from each one's released config (its recorded header), `level_of` gives its weights at each level (fewer
    /// bytes at each lower one, penguin's under bf16's), a ring a layer of that layer's own head width and window (Domyn Edge's 12 layers of 256 over the whole
    /// context and 24 of 64 in a window, where one head width for every layer would be wrong), no state, and the dense engine as its loader; Mellum 2's experts
    /// are placed. LFM's short convolutions keep a state a sequence, which the description gives and the plan counts: each of its 13 conv layers' 2,048
    /// channels' last 6 values, fp32. The plain dense kind's own models keep their row. MiMo as released (its fused q-k-v matrices FP8 with block scales
    /// that start again at every shard, its experts packed 4-bit codes: forms the loader dequantises to bf16 and packs at the level) is sized at each
    /// level as the bf16 model its description makes, not at its files' bytes, and planned where a level's weights have room.
    /// Cosmos3-Edge as released, by its recorded header (the 7.72 GB of tensors in the shards its root index names: 3.89 GB of the text model, 0.98 GB
    /// of the vision encoder and its projector, 2.85 GB of the diffusion generator) is a family of described layers, sized from its description as the
    /// text model it runs: 3,892,547,584 bytes of bf16, its 227 tensors' and no more, the tower and the generator held at no level. Its weights at
    /// penguin, kestrel, linnet and wren: 2.63, 1.59, 1.35 and 1.10 GB; no state; a token's keys and values 28 layers of 8 heads of 128, 114,688 bytes
    /// in bf16 (87,780 in the 12-bit pages). `fit` plans it at penguin, one user over 32,768 tokens (its keys and values 3.76 GB), on the 16 and 24 GB
    /// cards, an L4 and an H100 alike; on a laptop's RTX 4060 of 8 GB at penguin too, over 29,518 tokens.
    /// MiniCPM-V as released, by its recorded headers, is the Qwen3.5 layout's row by its wrapper's model type, sized as the text model it runs: its vision
    /// tower and merger (1.10 GB in the 1B's files, 1.11 GB in the 35B-A3B's) at no level. MiniCPM-V 4.7 1B: 3.11 GB of files, 2.01 GB of bf16 in its text
    /// model; `fit` plans its penguin on the dynamic route, one GPU, over 32,768 tokens on the 16 and 24 GB cards, an L4 and a laptop's RTX 4060 (its
    /// matrices in the 12-bit layout, 1.49 GB) and an H100 (1.61 GB), its keys and values 422 MB. MiniCPM-V 4.7 35B-A3B: 70.4 GB of files, 69.3 GB of bf16;
    /// penguin on one H100 or A100 of 80 GB (68.3 GB), on one GPU of a machine of eight H100s, and on an RTX 4080 SUPER with its 40 layers of 256 experts
    /// in the computer's memory and 44 places a layer on the GPU; wren on an RTX 4090 (21.1 GB).
    #[test]
    fn minicpm_v_is_planned_as_its_text_model() {
        type Got = (&'static str, u64, Option<(usize, usize, usize, u64)>, Vec<i32>);
        let plan = |name: &str, machines: &[&str]| -> (u64, u64, u64, Vec<Got>) {
            let (text, table) = recorded_release(name);
            assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Qwen35);
            let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
            let left = |n: &str| n.starts_with("model.vision_tower.") || n.starts_with("model.merger.");
            let tower: u64 = table.rows.iter().filter(|r| left(&r.name)).map(|r| r.bytes).sum();
            let dir = model_dir(&format!("released-{name}"), name, &text);
            table.write(&dir.join(crate::sizes::GGUF_TENSORS));
            let got = machines
                .iter()
                .map(|m| {
                    let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{name} on {m}: {e:?}"));
                    assert_eq!(f.plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["penguin", "kestrel", "linnet", "wren"], "{name} on {m}");
                    let lp = f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{name} on {m}: no plan"));
                    assert_eq!((lp.family, lp.users, lp.context), ("Qwen3.5", 1, 32_768), "{name} on {m}");
                    let ex = lp.experts.as_ref().map(|x| (x.layers, x.experts, x.slots, x.ram));
                    (lp.level, lp.weights, ex, lp.spread.map_or_else(Vec::new, |s| s.devices))
                })
                .collect();
            let _ = std::fs::remove_dir_all(dir.parent().unwrap());
            (table.total_bytes(), tower, text_bf16(&d), got)
        };
        let (files, tower, text, got) = plan("MiniCPM-V-4.7-1B", &["rtx4080s", "rtx4090", "l4", "rtx4060-laptop", "h100"]);
        assert_eq!((files, tower, text), (3_108_952_544, 1_096_532_832, 2_012_419_712));
        let twelve = ("penguin", 1_486_952_530, None, vec![0]);
        assert_eq!(got, [twelve.clone(), twelve.clone(), twelve.clone(), twelve, ("penguin", 1_610_681_364, None, vec![0])]);
        let (files, tower, text, got) = plan("MiniCPM-V-4.7-35B-A3B", &["8xh100", "h100", "a100-80g", "rtx4080s", "rtx4090"]);
        assert_eq!((files, tower, text), (70_425_751_648, 1_105_972_064, 69_319_779_584));
        let whole = |gpu: i32| ("penguin", 68_292_974_766, None, vec![gpu]);
        assert_eq!(
            got,
            [
                whole(7),
                whole(0),
                whole(0),
                ("penguin", 57_929_868_756, Some((40, 256, 44, 46_385_646_760)), vec![0]),
                ("wren", 21_120_913_574, None, Vec::new())
            ]
        );
    }

    /// The dense Granite layout as released, by the recorded headers of its releases of the last six months: a family of described layers, each sized as its
    /// text model from its description, a token's keys and values its layers' (bf16, and the 12-bit pages' where they take heads of 128), no state. Granite
    /// 4.2 3B (7.32 GB of bf16: penguin 4.94 GB, wren 2.07) is planned at penguin on every preset GPU, over 13,088 tokens on a laptop's RTX 4060; 8B (17.6
    /// GB) at penguin on the 24 GB cards, an L4 and an H100, over 14,065 tokens on an RTX 4080 SUPER, and at wren on the laptop; 30B (58.6 GB) at penguin
    /// on an H100, linnet on an RTX 4090 (8,813 tokens), wren on an L4 (18,677), and on a 16 GB card and the laptop at wren with its last layers' matrices in
    /// the computer's memory (wren whole takes about 18.4 GiB; #636). Granite Speech 5.0 2B:
    /// 5.04 GB of files, 3.67 GB of them its text model (the speech encoder, its projector and the encoder's projection onto the vocabulary held at no
    /// level), penguin over its 16,384 positions on every preset GPU. Granite Docling v2 500M and 2B: 1.15 and 5.37 GB of files, 0.77 and 3.47 GB their text
    /// models (the vision encoder, the router, the draft layers and the 2B's copy of its tied head held at no level), penguin over 32,768 tokens everywhere.
    /// Granite Vision 5.0 4B: 7.99 GB of files, 6.81 GB of them its text model (the SigLIP tower, the newline row and the window projectors are a
    /// tower of stages', read from the save for each image and held on no GPU between images; penguin 4.59 GB, wren 1.93), penguin on every preset
    /// GPU, over 17,321 tokens on the laptop's RTX 4060.
    #[test]
    fn granite_dense_releases_are_sized_as_their_text_models() {
        use crate::weights::Layout;
        type Fit = Result<(&'static str, usize, u64), String>;
        let fit = |name: &str, text: &str, machine: &str| -> Fit {
            let dir = model_dir("described", name, text);
            let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{name} {machine}: {e:?}"));
            match p.plan.chosen.and_then(|c| c.load) {
                Some(lp) => {
                    assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{name} {machine}");
                    Ok((lp.level, lp.context, lp.weights))
                }
                None => Err(p.plan.options.last().and_then(|o| o.why.clone()).unwrap_or_default()),
            }
        };
        let machines = ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"];
        // (each release: its files, its text model's bf16, its weights at penguin, kestrel, linnet and wren, its layers, a token's keys and values (bf16, the
        // 12-bit pages'), and its plan on each machine)
        let releases: [(&str, u64, u64, [u64; 4], usize, [u64; 2], [Fit; 5]); 7] = [
            (
                "granite-4.2-3b",
                7_319_475_200,
                7_319_475_200,
                [4_940_780_544, 2_987_506_238, 2_530_064_958, 2_072_623_678],
                40,
                [81_920, 81_920],
                [
                    Ok(("penguin", 13_088, 4_940_780_544)),
                    Ok(("penguin", 32_768, 4_940_780_544)),
                    Ok(("penguin", 32_768, 4_940_780_544)),
                    Ok(("penguin", 32_768, 4_940_780_544)),
                    Ok(("penguin", 32_768, 4_940_780_544)),
                ],
            ),
            (
                "granite-4.2-8b",
                17_583_185_920,
                17_583_185_920,
                [11_868_866_110, 7_176_530_436, 6_077_622_788, 4_978_715_140],
                40,
                [163_840, 125_400],
                [
                    Ok(("wren", 6_312, 4_978_715_140)),
                    Ok(("penguin", 14_065, 11_868_866_110)),
                    Ok(("penguin", 32_768, 11_868_866_110)),
                    Ok(("penguin", 32_768, 11_868_866_110)),
                    Ok(("penguin", 32_768, 11_868_866_110)),
                ],
            ),
            (
                "granite-4.2-30b",
                58_553_540_608,
                58_553_540_608,
                [39_523_983_206, 23_897_789_052, 20_238_258_812, 16_578_728_572],
                64,
                [262_144, 200_640],
                [
                    // (wren with its last layers' matrices in the computer's memory, #636: 48 of 64 on the laptop, 15 on the 16 GB card)
                    Ok(("wren", 4_831, 16_578_728_572)),
                    Ok(("wren", 4_269, 16_578_728_572)),
                    Ok(("linnet", 8_813, 20_238_258_812)),
                    Ok(("wren", 18_677, 16_578_728_572)),
                    Ok(("penguin", 32_768, 39_523_983_206)),
                ],
            ),
            (
                "granite-speech-5.0-2b",
                5_037_861_692,
                3_674_550_272,
                [2_747_608_992, 1_986_447_672, 1_808_189_752, 1_629_931_832],
                40,
                [81_920, 63_040],
                [0; 5].map(|_| Ok(("penguin", 16_384, 2_747_608_992))),
            ),
            (
                "granite-docling-v2-500m",
                1_153_149_444,
                773_261_312,
                [611_046_560, 477_843_336, 446_648_200, 415_453_064],
                28,
                [28_672, 28_672],
                [0; 5].map(|_| Ok(("penguin", 32_768, 611_046_560))),
            ),
            (
                "granite-docling-v2-2b",
                5_367_045_088,
                3_467_481_088,
                [2_518_729_480, 1_739_658_472, 1_557_206_248, 1_374_754_024],
                24,
                [49_152, 37_824],
                [0; 5].map(|_| Ok(("penguin", 32_768, 2_518_729_480))),
            ),
            (
                "granite-vision-5.0-4b",
                7_994_407_808,
                6_805_672_960,
                [4_593_964_032, 2_777_810_699, 2_352_482_059, 1_927_153_419],
                40,
                [81_920, 81_920],
                [
                    Ok(("penguin", 17_321, 4_593_964_032)),
                    Ok(("penguin", 32_768, 4_593_964_032)),
                    Ok(("penguin", 32_768, 4_593_964_032)),
                    Ok(("penguin", 32_768, 4_593_964_032)),
                    Ok(("penguin", 32_768, 4_593_964_032)),
                ],
            ),
        ];
        for (name, files, bf16, levels, layers, per, fits) in releases {
            let (text, table) = recorded_release(name);
            assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers, "{name}");
            let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
            // (a tower of stages' tensors are read for each image and held on no GPU: the text model's are what a level sizes)
            let tower: std::collections::BTreeSet<String> =
                d.vision.iter().flat_map(|v| v.own.iter().chain(v.blocks.iter().flatten())).flat_map(|(_, s)| s.names()).collect();
            assert_eq!(tower.len(), if name == "granite-vision-5.0-4b" { 708 } else { 0 }, "{name}");
            let names = d.names();
            let read: u64 = table.rows.iter().filter(|r| names.contains(&r.name) && !tower.contains(&r.name)).map(|r| r.bytes).sum();
            assert_eq!((table.total_bytes(), read), (files, bf16), "{name}");
            for (l, want) in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4].into_iter().zip(levels) {
                let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX))
                    .unwrap_or_else(|e| panic!("{name} {l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.draft, lv.experts.is_none(), lv.state), (Kind::Qwen3, "described layers", None, true, 0), "{name}");
                assert_eq!(
                    (lv.weights, lv.bf16, [lv.per[0], lv.per[1]], lv.layers.as_ref().unwrap().low.layers.len()),
                    (want, bf16, per, layers),
                    "{name} {l:?}"
                );
            }
            for (machine, want) in machines.iter().zip(fits) {
                assert_eq!(fit(name, &text, machine), want, "{name} {machine}");
            }
        }
    }

    /// Unlimited OCR as released, by its recorded header: a family of described layers sized as its text model from its description, 6.67 GB of files
    /// (the release's second copy of its one shard is not in the header's table) of which 5.87 GB are its text model (the SAM and CLIP encoders, the
    /// projector and the two vectors held at no level); its weights at penguin, kestrel, linnet and wren 3.96, 2.40, 2.03 and 1.66 GB; no state; a
    /// token's keys and values 12 layers of 10 heads of 128 in bf16 (61,440 bytes), every layer's ring the whole context's (its window keeps the
    /// prompt), and no 12-bit pages (its attention reads a mask a row, on the warp kernels); `fit` plans it at penguin over its 32,768 positions on
    /// every preset GPU.
    #[test]
    fn unlimited_ocr_is_sized_as_its_text_model() {
        use crate::weights::Layout;
        let name = "Unlimited-OCR";
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let names = d.names();
        let read: u64 = table.rows.iter().filter(|r| names.contains(&r.name)).map(|r| r.bytes).sum();
        let mut weights = Vec::new();
        for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.draft, lv.state), (Kind::Qwen3, "described layers", None, 0), "{l:?}");
            let low = &lv.layers.as_ref().unwrap().low;
            assert_eq!((lv.bf16, low.layers.len(), low.rings.len()), (read, 12, 12), "{l:?}");
            assert!(low.rings.iter().all(|r| r.window == 0 && r.token_bytes() == 2 * 10 * 128 * 2), "{l:?}");
            // (a token's keys and values: bf16 either way, no ring of 12-bit pages)
            assert_eq!([lv.per[0], lv.per[1]], [12 * 2 * 10 * 128 * 2; 2], "{l:?}");
            weights.push(lv.weights);
        }
        let machines = ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"];
        let fits: Vec<(String, usize, u64)> = machines
            .iter()
            .map(|machine| {
                let dir = model_dir("described", name, &text);
                let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
                let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
                assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{machine}");
                (lp.level.to_string(), lp.context, lp.weights)
            })
            .collect();
        let penguin = 3_962_497_536;
        assert_eq!((table.total_bytes(), read, weights), (6_672_212_480, 5_869_468_160, vec![penguin, 2_396_580_278, 2_029_855_158, 1_663_130_038]));
        assert_eq!(fits, vec![("penguin".to_string(), 32_768, penguin); 5]);
    }

    /// Unlimited OCR's second release, by its recorded header: a family of described layers sized as its text model from its description (the
    /// encoders, the projector, the two vectors and the earlier indexer's tensors held at no level); no state; a token's keys and values 12 layers of
    /// 10 heads of 128 in bf16 and, a layer, its router's key in fp32 and its share of a block's summary (128 fp32 over the block's last 16 positions:
    /// 5,664 bytes a layer, 67,968 in all), every ring the whole context's, and no 12-bit pages (its attention reads a mask a row and a bias a block,
    /// on the warp kernels); 6.69 GB of files of which 5.88 GB are its text model, its weights at penguin, kestrel, linnet and wren 3.97, 2.40, 2.04
    /// and 1.67 GB; `fit` plans it at penguin on every preset GPU, over 32,768 positions, 30,052 on the 8 GB laptop card.
    #[test]
    fn unlimited_ocr_2_is_sized_with_its_dash_router() {
        use crate::weights::Layout;
        let name = "Unlimited-OCR-2";
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let names = d.names();
        let read: u64 = table.rows.iter().filter(|r| names.contains(&r.name)).map(|r| r.bytes).sum();
        let mut weights = Vec::new();
        for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.draft, lv.state), (Kind::Qwen3, "described layers", None, 0), "{l:?}");
            let low = &lv.layers.as_ref().unwrap().low;
            assert_eq!((lv.bf16, low.layers.len(), low.rings.len()), (read, 12, 36), "{l:?}");
            assert!(low.rings.iter().all(|r| r.window == 0), "{l:?}");
            assert_eq!(low.rings.iter().take(3).map(|r| r.token_bytes()).collect::<Vec<_>>(), [2 * 10 * 128 * 2, 4 * 128, 4 * 128 / 16], "{l:?}");
            // (a token's keys and values and its router's: bf16 and fp32 either way, no ring of 12-bit pages)
            assert_eq!([lv.per[0], lv.per[1]], [12 * (2 * 10 * 128 * 2 + 4 * 128 + 4 * 128 / 16); 2], "{l:?}");
            weights.push(lv.weights);
        }
        let machines = ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"];
        let fits: Vec<(String, usize, u64)> = machines
            .iter()
            .map(|machine| {
                let dir = model_dir("described-dash", name, &text);
                table.write(&dir.join(crate::sizes::GGUF_TENSORS));
                let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
                let _ = std::fs::remove_dir_all(dir.parent().unwrap());
                let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
                assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{machine}");
                (lp.level.to_string(), lp.context, lp.weights)
            })
            .collect();
        let penguin = 3_970_371_072;
        assert_eq!((table.total_bytes(), read, weights), (6_687_958_536, 5_877_341_696, vec![penguin, 2_404_453_814, 2_037_728_694, 1_671_003_574]));
        // (an 8 GB card holds 30,052 positions of it beside the weights; the others the planner's 32,768)
        let most = |m: &str| if m == "rtx4060-laptop" { 30_052 } else { 32_768 };
        assert_eq!(fits, machines.iter().map(|m| ("penguin".to_string(), most(m), penguin)).collect::<Vec<_>>());
    }

    /// Hy4's first release, by its recorded header: `fit` plans it within the positions where its indexers keep every key (2,048: its epsilon is not
    /// the other reader's) and says so in a note, in the words of the readers' two epsilons; a longer context is refused.
    #[test]
    fn hy4s_first_release_is_held_to_the_positions_its_indexers_keep_every_key_within() {
        let name = "Hy4-preview";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Hunyuan);
        let dir = model_dir("released-hy4-preview", name, &text);
        header.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "h100"])).unwrap().plan;
        let note = "runs up to 2048 tokens of context in this release: its indexers keep every key that far";
        assert!(plan.notes.iter().any(|n| n.contains(note) && n.contains("two epsilons")), "{:?}", plan.notes);
        assert!(planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "h100", "--context", "4096"])).is_err());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// Step5 as released, by its recorded header: its model type is the described layers' row's, and its routed experts (stacks in FP8 with an fp32
    /// scale a block of each expert's matrix) are held as released at penguin alone: `run` refuses each block level in those words, and `fit` the
    /// three on every preset GPU; penguin is sized with those stacks as stored (their FP8 bytes at the FP8 format's share and their scales, not
    /// bf16 matrices), 554.3 GB of weights, its context the model's own (1,048,576: its sparse layers run at any length, their indexer over closed
    /// regions on the executor), and no preset GPU holds it (`fit` says what it takes). The same config with no quantization (the model in bf16,
    /// which is what the small case is) is sized at the same context, and one past it is refused in the words of any context past a model's.
    #[test]
    fn step5_is_sized_at_its_own_context_with_its_stacks_as_stored() {
        use crate::weights::Layout;
        let words = crate::dynamic::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY;
        let name = "Step-5-Preview";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        for l in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let e = sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, None).map(|_| ()).unwrap_err();
            assert!(e.what.contains(words), "{l:?}: {}", e.what);
        }
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, None).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(lv.max_pos, 1 << 20);
        // (its 85 layers of FP8 stacks as stored: 352 experts of 3 x 1536 x 4096 bytes at the FP8 format's share and their scales, 508.4 GB of the
        // 554.3; sized as bf16 matrices at penguin they were 762.4 GB of 808.3)
        let packs = crate::pack::described(&crate::runtime::describe::describe_config(&mc(&text)).unwrap(), &sizing::lowered(name, &mc(&text), 4104).unwrap())
            .unwrap()
            .0;
        let stacks = sizing::stored_f8_stacks(&crate::runtime::describe::describe_config(&mc(&text)).unwrap(), &packs);
        let share = |bytes: u64| bytes * crate::dynamic::split::CODED_PCT / 100;
        let each = share(2 * 1536 * 4096) + 2 * 12 * 32 * 4 + share(4096 * 1536) + 32 * 12 * 4;
        assert_eq!((stacks.len(), stacks.values().sum::<u64>()), (85 * 352 * 2, 85 * 352 * each));
        assert_eq!(lv.weights, 554_337_921_874);
        let dir = model_dir("released-step5", name, &text);
        header.write(&dir.join(crate::sizes::GGUF_TENSORS));
        for machine in ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert!(plan.chosen.as_ref().and_then(|c| c.load.as_ref()).is_none(), "{machine}: {plan:?}");
            let why = |level: &str| plan.options.iter().find(|o| o.level == level).and_then(|o| o.why.clone()).unwrap_or_default();
            assert!(why("penguin").contains("at the penguin level takes about 519.2 GiB of GPU memory at 4096 tokens"), "{machine}: {}", why("penguin"));
            assert!(["kestrel", "linnet", "wren"].iter().all(|l| why(l).contains(words)), "{machine}: {plan:?}");
            assert!(!plan.notes.iter().any(|n| n.contains("tokens of context in this release")), "{machine}: {:?}", plan.notes);
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        // (in bf16: sized, its context the model's)
        let mut cfg: serde_json::Value = serde_json::from_str(&text).unwrap();
        cfg.as_object_mut().unwrap().remove("quantization_config");
        let bf16 = cfg.to_string();
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&bf16), None, None, None).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(lv.max_pos, 1 << 20);
        assert!(sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&bf16), None, None, Some(8192)).is_ok());
        let dir = model_dir("bf16-step5", name, &bf16);
        let e = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "h100", "--context", "1048577"])).map(|_| ()).unwrap_err();
        assert!(e.what.contains("takes at most 1048576 tokens of context here, and 1048577 were asked for"), "{}", e.what);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// Alpamayo 2 as released, by its recorded headers, is a family of described layers sized as the text model of its vision-language model, its vision tower
    /// and its action expert held at no level. Edge: 5.30 GB of files (0.40 GB of them the action expert), 3.93 GB of bf16 in its text model; its weights at
    /// penguin, kestrel, linnet and wren 2.65, 1.60, 1.36 and 1.11 GB, no state, a token's keys and values 28 layers of 8 heads of 128 (114,688 bytes in bf16,
    /// 87,780 in the 12-bit pages); `fit` plans it at penguin over 32,768 tokens on the 16 and 24 GB cards, an L4 and an H100, over 29,320 on a laptop's RTX
    /// 4060. Super: 71.6 GB of files (4.83 GB the action expert), 65.6 GB of bf16; penguin over 32,768 tokens on an H100, wren on an RTX 4090 (over 15,158
    /// tokens) and an L4 (11,062); an RTX 4080 SUPER and a laptop's RTX 4060 hold no level of it whole (wren takes about 20.3 GiB), and run it at wren with
    /// its last layers' matrices in the computer's memory (#636).
    #[test]
    fn alpamayo2_is_planned_as_its_text_model() {
        use crate::weights::Layout;
        let sized = |name: &str| -> (String, u64, u64, u64) {
            let (text, table) = recorded_release(name);
            assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
            let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
            let names = d.names();
            let read: u64 = table.rows.iter().filter(|r| names.contains(&r.name)).map(|r| r.bytes).sum();
            let expert: u64 = table.rows.iter().filter(|r| r.name.starts_with("expert.")).map(|r| r.bytes).sum();
            (text, table.total_bytes(), read, expert)
        };
        let fit = |name: &str, text: &str, machine: &str| -> Result<(&'static str, usize, u64), String> {
            let dir = model_dir("described", name, text);
            let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{name} {machine}: {e:?}"));
            match p.plan.chosen.and_then(|c| c.load) {
                Some(lp) => {
                    assert_eq!((lp.kind, lp.family, lp.users), (Kind::Qwen3, "described layers", 1), "{name} {machine}");
                    Ok((lp.level, lp.context, lp.weights))
                }
                None => Err(p.plan.options.last().and_then(|o| o.why.clone()).unwrap_or_default()),
            }
        };
        let (text, files, read, expert) = sized("Alpamayo2-Edge");
        assert_eq!((files, read, expert), (5_302_326_756, 3_926_102_016, 397_539_332));
        let by_level: Vec<(u64, u64, u64, [u64; 2], usize)> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv = sizing::level_of(&args(&["run", "m"]), "m", "Alpamayo2-Edge", l, &mc(&text), None, None, Some(LOSSY_CTX))
                    .unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.draft, lv.experts.is_none()), (Kind::Qwen3, "described layers", None, true));
                (lv.weights, lv.bf16, lv.state, [lv.per[0], lv.per[1]], lv.layers.as_ref().unwrap().low.layers.len())
            })
            .collect();
        let per = [28 * 2 * 8 * 128 * 2, 87_780];
        assert_eq!(
            by_level,
            [(2_650_194_660, read, 0, per, 28), (1_602_478_496, read, 0, per, 28), (1_357_111_712, read, 0, per, 28), (1_111_744_928, read, 0, per, 28)]
        );
        for (machine, context) in [("rtx4080s", 32_768), ("rtx4090", 32_768), ("l4", 32_768), ("h100", 32_768), ("rtx4060-laptop", 29_320)] {
            assert_eq!(fit("Alpamayo2-Edge", &text, machine), Ok(("penguin", context, 2_650_194_660)), "{machine}");
        }
        let (text, files, read, expert) = sized("Alpamayo2-Super");
        assert_eq!((files, read, expert), (71_627_868_644, 65_602_889_728, 4_834_445_316));
        let got: Vec<_> = ["h100", "rtx4090", "l4", "rtx4080s", "rtx4060-laptop"].iter().map(|m| fit("Alpamayo2-Super", &text, m)).collect();
        assert_eq!(got[..3], [Ok(("penguin", 32_768, 44_282_390_528)), Ok(("wren", 15_158, 18_574_788_582)), Ok(("wren", 11_062, 18_574_788_582))]);
        assert!(got[3..].iter().all(|r| matches!(r, Ok(("wren", _, 18_574_788_582)))), "{got:?}");
        let dir = model_dir("described", "Alpamayo2-Super", &text);
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan;
        assert!(p.chosen.as_ref().is_some_and(|c| matches!(c.placement, Some(Placement::DenseInRam { .. }))), "{:?}", p.chosen);
        let wren = p.options.iter().find(|o| o.level == "wren").and_then(|o| o.load.as_ref()).expect("wren loads");
        assert!(wren.weights_on_gpu() < wren.weights && wren.gpu_total() <= wren.free, "{wren:?}");
    }

    #[test]
    fn cosmos3_edge_is_planned_from_its_description_not_its_files() {
        use crate::weights::Layout;
        let (text, table) = recorded_release("Cosmos3-Edge");
        assert_eq!(crate::support::family(&text, "Cosmos3-Edge").unwrap(), crate::support::Family::Layers);
        let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let names = d.names();
        let read: u64 = table.rows.iter().filter(|r| names.contains(&r.name)).map(|r| r.bytes).sum();
        let tower: u64 = table.rows.iter().filter(|r| r.name.starts_with("model.visual.") || r.name.starts_with("model.projector.")).map(|r| r.bytes).sum();
        assert_eq!((table.total_bytes(), read, tower), (7_717_999_456, 3_892_547_584, 978_685_408));
        let by_level: Vec<(u64, u64, u64, [u64; 2])> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv = sizing::level_of(&args(&["run", "m"]), "m", "Cosmos3-Edge", l, &mc(&text), None, None, Some(LOSSY_CTX))
                    .unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!(
                    (lv.kind, lv.row.name, lv.draft, lv.experts.is_none(), lv.layers.as_ref().unwrap().low.layers.len()),
                    (Kind::Qwen3, "described layers", None, true, 28)
                );
                (lv.weights, lv.bf16, lv.state, [lv.per[0], lv.per[1]])
            })
            .collect();
        let per = [28 * 2 * 8 * 128 * 2, 87_780];
        assert_eq!(by_level, [(2_627_545_418, read, 0, per), (1_588_784_092, read, 0, per), (1_345_514_460, read, 0, per), (1_102_244_828, read, 0, per)]);
        let dir = model_dir("described", "Cosmos3-Edge", &text);
        for (machine, context) in [("rtx4080s", 32_768), ("rtx4090", 32_768), ("l4", 32_768), ("h100", 32_768), ("rtx4060-laptop", 29_518)] {
            let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
            let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
            assert_eq!(
                (lp.level, lp.kind, lp.family, lp.users, lp.context, lp.weights, lp.bf16, lp.kv),
                ("penguin", Kind::Qwen3, "described layers", 1, context, 2_627_545_418, read, context as u64 * 114_688),
                "{machine}"
            );
        }
    }

    #[test]
    fn a_described_family_is_sized_from_its_description() {
        use crate::weights::Layout;
        let level = |name: &str, layout: Layout| {
            let (text, _) = recorded_release(name);
            assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers, "{name}");
            sizing::level_of(&args(&["run", "m"]), "m", name, layout, &mc(&text), None, None, Some(LOSSY_CTX))
        };
        for (name, layers, moe, state) in [
            ("Domyn-Edge-Base", 36, false, 0),
            ("granite-swash-2b", 24, false, 0),
            ("Mellum2.1-12B-A2.5B-Instruct", 28, true, 0),
            ("Aion-1.0-Instruct-2.3B", 28, false, 0),
            ("LFM3-1.7B", 24, false, 13 * 2048 * 6 * 4),
            ("LFM3-VL-2B", 24, false, 13 * 2048 * 6 * 4),
        ] {
            // (a mixture of experts too: the dense engine holds its experts lossless at penguin, and at the block levels in their layout)
            let levels: &[Layout] = &[Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4];
            let by_level: Vec<u64> = levels
                .iter()
                .map(|&l| {
                    let lv = level(name, l).unwrap_or_else(|e| panic!("{name} at {l:?}: {e:?}"));
                    assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft), (Kind::Qwen3, "described layers", state, None), "{name}");
                    assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), layers, "{name}");
                    assert_eq!(lv.experts.is_some(), moe, "{name}");
                    if let Some(e) = &lv.experts {
                        let c = e.as_ref().unwrap_or_else(|m| panic!("{name}: its experts at {l:?}: {m}"));
                        assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (64, 8, 28), "{name}");
                    }
                    assert!(lv.weights < lv.bf16, "{name} at {l:?}: {} of bf16 {}", lv.weights, lv.bf16);
                    lv.weights
                })
                .collect();
            assert!(by_level.windows(2).all(|w| w[0] > w[1]) && *by_level.last().unwrap() > 0, "{name}: {by_level:?}");
        }
        // (MiMo as released, by its recorded header: its fused matrices FP8 with a grid of scales a shard and its experts 4-bit codes, which the loader
        // dequantises to bf16 and packs at the level. Sized as the bf16 model the description's shapes make, 617.6 GB of it, at each level's bits: more
        // at every level than the 172.9 GB the release's files hold, wren's 4.5 bits a weight included)
        let (_, header) = recorded_release("MiMo-V2.6-Flash-RL");
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let mut before = u64::MAX;
        for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
            let lv = level("MiMo-V2.6-Flash-RL", l).unwrap_or_else(|e| panic!("MiMo as released at {l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 617_557_585_792), "{l:?}");
            assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 48, "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 8, 47), "{l:?}");
            assert!(
                released < lv.weights && lv.weights < before.min(lv.bf16),
                "{l:?}: {} after {before}, of bf16 {} and {released} released",
                lv.weights,
                lv.bf16
            );
            before = lv.weights;
        }
        assert_eq!((released, before), (172_923_364_096, 174_917_248_679));
        // (Mellum's experts at penguin: 64 of them in each of 28 layers, a place the two matrices' bf16 bytes at the penguin share)
        let lv = level("Mellum2.1-12B-A2.5B-Instruct", Layout::Tiered).unwrap();
        let cache = lv.experts.as_ref().unwrap().as_ref().unwrap();
        assert_eq!(cache.place, 2 * (2 * 896 * 2304 + 2304 * 896) as u64 * crate::dynamic::split::TIERED_PCT / 100);
        assert!(cache.all == 28 * 64 * cache.place && cache.all < lv.weights, "{} of {}", cache.all, lv.weights);
        let lv = level("Domyn-Edge-Base", Layout::Tiered).unwrap();
        let low = &lv.layers.as_ref().unwrap().low;
        let rings: Vec<(usize, usize, usize)> = low.rings.iter().map(|r| (r.d, r.nk, r.window)).collect();
        assert_eq!(rings.iter().filter(|r| **r == (256, 8, 0)).count(), 12, "{rings:?}");
        assert_eq!(rings.iter().filter(|r| **r == (64, 8, 1025)).count(), 24, "{rings:?}");
        // (a window's ring is a sequence's fixed cost, the whole-context layers' a token's: both counted)
        assert!(lv.rings[0] > 0 && lv.per[0] == 12 * 2 * 8 * 256 * 2, "{:?} {:?}", lv.rings, lv.per);
        let dense: serde_json::Value = serde_json::from_str(&fixture("dense_tiny_manifest.json")).unwrap();
        assert_eq!(crate::support::family(dense["config"].as_str().unwrap(), "q").unwrap(), crate::support::Family::Qwen3);
        // (and `fit` plans them as it plans every family: on an RTX 4080 SUPER, Domyn Edge and Granite Swash lossless, Mellum 2 at kestrel, the level `run` loads)
        for (name, want) in [
            ("Domyn-Edge-Base", "penguin"),
            ("granite-swash-2b", "penguin"),
            ("Mellum2.1-12B-A2.5B-Instruct", "kestrel"),
            ("Aion-1.0-Instruct-2.3B", "penguin"),
            ("LFM3-1.7B", "penguin"),
            ("LFM3-VL-2B", "penguin"),
        ] {
            let (text, _) = recorded_release(name);
            let dir = model_dir("described", name, &text);
            let words = ["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"];
            let p = planned(&args(&words))
                .unwrap_or_else(|e| panic!("{name}: {e:?}"))
                .plan
                .chosen
                .and_then(|c| c.load)
                .unwrap_or_else(|| panic!("{name}: no plan"));
            assert_eq!((p.level, p.kind), (want, Kind::Qwen3), "{name}: {p:?}");
        }
        // (MiMo's layout in bf16, its small model's config: sized at every level, each fused q-k-v matrix counted once, as stored; bf16's bytes are its
        // tensors', the three layers' choice biases held in fp32; its experts placed)
        let manifest: serde_json::Value = serde_json::from_str(&fixture("mimo_tiny_manifest.json")).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let values = |t: &serde_json::Value| t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).product::<u64>();
        let all: u64 = manifest["tensors"].as_array().unwrap().iter().map(|t| values(t) * 2).sum();
        let mut before = u64::MAX;
        for l in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4] {
            let lv = sizing::level_of(&args(&["run", "m"]), "m", "mimo", l, &mc(text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
            assert_eq!((lv.kind, lv.row.name, lv.state, lv.bf16), (Kind::Qwen3, "described layers", 0, all + 3 * 8 * 2), "{l:?}");
            let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
            assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (8, 2, 3), "{l:?}");
            assert!(lv.weights < before && lv.weights < lv.bf16, "{l:?}: {} after {before}, of bf16 {}", lv.weights, lv.bf16);
            before = lv.weights;
        }
        // (MiMo as released: `fit` plans it where a level's weights have room, its experts in the computer's memory with places on the GPU. On an A100 of
        // 80 GB with 200 GB of memory, linnet (kestrel's experts are 235 GiB); on a machine of H100s with more memory, penguin (#648), on one of them: the
        // row cuts no layers over GPUs. Penguin, 391 GiB with every expert on the GPU, fits no GPU whole; an RTX 4080 SUPER and an RTX 4090 hold no level)
        let (text, _) = recorded_release("MiMo-V2.6-Flash-RL");
        let dir = model_dir("described", "MiMo-V2.6-Flash-RL", &text);
        // (an A100 with 200 GiB of memory free held its linnet's experts there with 6 GiB kept; with the server's own counted and a tenth of the
        // machine's memory kept for the system, wren's)
        for (machine, want) in [("a100-80g", Some("wren")), ("8xh100", Some("penguin")), ("rtx4080s", None), ("rtx4090", None)] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let chosen = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(chosen.map(|p| p.level), want, "{machine}: {chosen:?}");
            if let Some(p) = chosen {
                let x = p.experts.as_ref().unwrap_or_else(|| panic!("{machine}: its experts on the GPU: {p:?}"));
                assert!(
                    p.kind == Kind::Qwen3 && p.spread.is_none() && (x.layers, x.experts) == (47, 256) && x.slots >= 16 && x.ram > 150 << 30,
                    "{machine}: {p:?}"
                );
            }
            let penguin = plan.options.iter().find(|o| o.level == "penguin").unwrap();
            assert!(
                want == Some("penguin") || penguin.load.is_none() && penguin.why.as_deref().is_some_and(|w| w.contains("takes about 390.9 GiB of GPU memory")),
                "{penguin:?}"
            );
            assert!(plan.options.iter().all(|o| o.why.as_deref().is_none_or(|w| !w.contains("stored"))), "{machine}: {plan:?}");
        }
        // (MiniMax M3 as released, by its recorded header: its products FP8 with a byte's scale a run of 32, its routed experts NVFP4 and its routers
        // fp32, which the loader dequantises to bf16 (the routers rounded to it) and packs at the level. Sized as the bf16 model its description makes,
        // 852.4 GB of it, at each level's bits: penguin 575.5 GB, kestrel 348.2, linnet 295.0, wren 241.7, where the release's files hold 250.1 GB (its
        // experts NVFP4, 4.5 bits a weight, its products FP8). 57 of its 60 layers' feed-forwards are 128 experts, 4 a token)
        let (_, header) = recorded_release("MiniMax-M3.1-Flash");
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv = level("MiniMax-M3.1-Flash", l).unwrap_or_else(|e| panic!("MiniMax as released at {l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 852_372_754_944), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 60, "{l:?}");
                let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
                assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (128, 4, 57), "{l:?}");
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (250_103_411_200, vec![575_534_603_442, 348_207_897_317, 294_969_793_253, 241_731_689_189]));
        // (and `fit` plans it where a level's weights have room with its experts in the computer's memory: on a machine of H100s with 1,800 GiB of it,
        // penguin on one H100 (#648; kestrel before it, 24 places a layer and 312.6 GiB of experts), its 57 layers of experts there (554.0 GiB, lossless)
        // with 12 places a layer on the GPU. An A100 or an H100 of 80 GB with 200 GiB of memory holds no level: wren's experts alone are 222.4 GiB; nor do
        // an RTX 4080 SUPER and an RTX 4090. Penguin with every expert on the GPU fits none)
        let (text, _) = recorded_release("MiniMax-M3.1-Flash");
        let dir = model_dir("described", "MiniMax-M3.1-Flash", &text);
        for (machine, want) in [("8xh100", Some("penguin")), ("a100-80g", None), ("h100", None), ("rtx4090", None), ("rtx4080s", None)] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let chosen = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(chosen.map(|p| p.level), want, "{machine}: {chosen:?}");
            if let Some(p) = chosen {
                let x = p.experts.as_ref().unwrap_or_else(|| panic!("{machine}: its experts in the computer's memory: {p:?}"));
                assert_eq!((p.kind, p.spread.is_none(), x.layers, x.experts, x.slots, x.ram), (Kind::Qwen3, true, 57, 128, 12, 594_895_914_624), "{machine}");
            }
            let penguin = plan.options.iter().find(|o| o.level == "penguin").unwrap();
            assert!(
                want == Some("penguin") || penguin.load.is_none() && penguin.why.as_deref().is_some_and(|w| w.contains("takes about 538.6 GiB of GPU memory")),
                "{penguin:?}"
            );
            assert!(plan.options.iter().all(|o| o.why.as_deref().is_none_or(|w| !w.contains("stored") && !w.contains("F32"))), "{machine}: {plan:?}");
        }
        // (and Mellum lossless where the GPU holds it whole: an A100 of 80 GB, every expert on it, none in the computer's memory)
        let (text, _) = recorded_release("Mellum2.1-12B-A2.5B-Instruct");
        let dir = model_dir("described", "Mellum2.1-12B-A2.5B-Instruct", &text);
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "a100-80g"])).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan on an A100");
        assert!(p.level == "penguin" && p.kind == Kind::Qwen3 && p.experts.is_none(), "{p:?}");
        // (#648: and lossless where its GPU does not hold every expert: on an RTX 4080 SUPER penguin keeps its experts in the computer's memory, each the
        // place's bytes the planner gives it on the GPU (`MoeShape::place`), with places of them on the GPU, the misses copied in as they are read: the
        // ladder's step to it is asked about first and its speed not said until it has run here. With no level named, kestrel, whole on the GPU, is the
        // planner's choice, as before)
        let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
        let o = f.plan.chosen.as_ref().expect("penguin on an RTX 4080 SUPER");
        let p = o.load.as_ref().expect("its plan");
        let x = p.experts.expect("its experts in the computer's memory");
        assert!(p.level == "penguin" && p.kind == Kind::Qwen3 && p.spread.is_none() && p.layout == Layout::Tiered, "{p:?}");
        assert!((x.layers, x.experts, x.expert_bytes, x.host_bytes()) == (28, 64, cache.place, cache.all) && x.copied, "{x:?}");
        assert!(x.slots >= 16 && x.slots < 64 && x.ram == x.host_bytes() && p.gpu_total() <= p.free, "{p:?}");
        assert!(matches!(o.placement, Some(Placement::ExpertsInRam { copied: true, .. })) && o.unmodelled == Some(COPIED_UNMODELLED), "{o:?}");
        let steps = &f.ladder.as_ref().expect("its ladder").steps;
        assert!(steps.iter().any(|s| s.kind == StepKind::ExpertsInRam && s.confirm && s.unpriced), "{steps:?}");
        let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
        assert!(p.level == "kestrel" && p.experts.is_none(), "{p:?}");
    }

    /// Muse Glimmer as released (#549), by its recorded header: a family of the described layers, sized from its description at each level (its text model's
    /// 55.7 GB of bf16; the release's files hold 59.6 GB, its vision tower among them, which the description leaves): penguin 38.5 GB, kestrel 24.4, linnet
    /// 21.1, wren 17.8, its 52 layers on the dense engine, no experts, a ring a layer (its 13 layers over the whole context a token's 13,312 bytes, its 39
    /// windowed ones a sequence's). `fit` plans it where a level's weights have room: on an A100 of 80 GB lossless, on an RTX 4090 at linnet; an RTX 4080 SUPER
    /// holds no level whole (wren takes about 18.8 GiB at 4,096 tokens), and runs it at wren with its last layers' matrices in the computer's memory (#636).
    #[test]
    fn muse_glimmer_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "Muse-Glimmer-30B";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 55_709_561_856), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 52, "{l:?}");
                assert!(lv.experts.is_none() && lv.per[0] == 13 * 2 * 2 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (59_553_253_376, vec![38_526_346_912, 24_416_284_052, 21_111_819_668, 17_807_355_284]));
        let dir = model_dir("described", name, &text);
        for (machine, want) in [("a100-80g", Some("penguin")), ("rtx4090", Some("linnet")), ("rtx4080s", Some("wren"))] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let chosen = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(chosen.map(|p| (p.level, p.kind, p.experts.is_none())), want.map(|l| (l, Kind::Qwen3, true)), "{machine}: {chosen:?}");
        }
        let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan;
        let wren = plan.options.iter().find(|o| o.level == "wren").unwrap();
        assert!(wren.why.is_none() && matches!(wren.placement, Some(Placement::DenseInRam { .. })), "{wren:?}");
        let lp = wren.load.as_ref().unwrap();
        assert!(lp.weights == 17_807_355_284 && lp.weights_on_gpu() < lp.weights && lp.gpu_total() <= lp.free, "{lp:?}");
    }

    /// Flint as released (#549), by its recorded header: a family of the described layers, sized from its description at each level (its 79.6 GB of bf16,
    /// the release's files): penguin 53.7 GB, kestrel 32.5, linnet 27.5, wren 22.6, its 49 layers on the dense engine, 47 of them 256 experts of which a
    /// token takes 6, a ring a layer (its 14 layers over the whole context a token's 28,672 bytes, its 35 windowed ones a sequence's). `fit` plans it where a
    /// level's weights have room: on an A100 of 80 GB lossless with every expert on the GPU; on an RTX 4090 and an RTX 4080 SUPER at kestrel, its experts in
    /// the computer's memory with places of them on the GPU.
    #[test]
    fn flint_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "flint";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, released), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 49, "{l:?}");
                let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
                assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 6, 47), "{l:?}");
                assert!(lv.per[0] == 14 * 2 * 4 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (79_570_574_912, vec![53_726_286_331, 32_504_161_148, 27_534_107_516, 22_564_053_884]));
        let dir = model_dir("described", name, &text);
        for (machine, want, in_ram) in [("a100-80g", "penguin", false), ("rtx4090", "kestrel", true), ("rtx4080s", "kestrel", true)] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
            assert_eq!((p.level, p.kind, p.spread.is_none(), p.experts.is_some()), (want, Kind::Qwen3, true, in_ram), "{machine}: {p:?}");
            if let Some(x) = &p.experts {
                assert_eq!((x.layers, x.experts), (47, 256), "{machine}: {p:?}");
            }
        }
    }

    /// Granite Swash with experts as released (#632), granite-swash-3b-a600m by its recorded header: a family of the described layers, sized from its
    /// description at penguin, 4.1 GB of the release's 6.0 GB of bf16: its 28 layers on the dense engine, each 48 experts of which a token
    /// takes 4 beside a shared MLP whose gate and up are one stored matrix, counted once; a ring a layer (its 8 layers over the whole context a token's 4 x 64
    /// keys and values, its 20 windowed ones a sequence's). Its lossy levels are saves of its experts a pack an expert, each expert's rows cut from the
    /// stacks: kestrel 2.5 GB, linnet 2.1, wren 1.7. `fit` plans every level on every preset GPU, lossless chosen, every expert on it.
    #[test]
    fn granite_swash_moe_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "granite-swash-3b-a600m";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16, lv.weights), (Kind::Qwen3, "described layers", 0, None, released, 4_078_681_696));
        assert_eq!((released, lv.layers.as_ref().unwrap().low.layers.len(), lv.per[0]), (6_040_764_000, 28, 8 * 2 * 4 * 64 * 2));
        let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts: {m}"));
        assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (48, 4, 28));
        // (its lossy levels: saves of its experts a pack an expert, each expert's rows cut from the stacks)
        let lossy: Vec<u64> = [Layout::Int6, Layout::Int5, Layout::Int4]
            .iter()
            .map(|&l| {
                sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}")).weights
            })
            .collect();
        assert_eq!(lossy, [2_467_509_173, 2_090_185_653, 1_712_862_133], "kestrel, linnet and wren");
        let dir = model_dir("described", name, &text);
        for machine in ["rtx4080s", "rtx4090", "l4", "h100"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
            assert_eq!((p.level, p.kind, p.experts.is_none()), ("penguin", Kind::Qwen3, true), "{machine}: {p:?}");
            let levels: Vec<(&str, bool)> = plan.options.iter().map(|o| (o.level, o.load.is_some())).collect();
            assert_eq!(levels, [("penguin", true), ("kestrel", true), ("linnet", true), ("wren", true)], "{machine}: {plan:?}");
        }
    }

    /// Ergo as released, Ergo-bf16 by its recorded header: a family of the described layers, sized from its description at penguin, 1,492.9 GB of the
    /// release's 2,211.4 GB of bf16 (its files 2,215.7 GB, the embedding fp32): its 64 layers on the dense engine, 63 of them 256 experts of which a token
    /// takes 8, beside a shared expert; a ring a layer (its 16 full layers a token's 8 x 128 keys and values, its 48 windowed ones a sequence's). Its lossy
    /// levels are saves of its experts a pack an expert, each expert's matrices cut from the stacks as stored and turned: kestrel 903.0 GB, linnet 764.8,
    /// wren 626.7. `fit` plans it on no preset machine: its penguin takes 1,393.1 GiB of GPU memory at 4,096 tokens of context, and its row's route is one
    /// GPU's (an H100's 79 GiB, a GB10's 112). Its MXFP8 release, its experts FP8 stacked a layer with a byte's scale a run of 32, is sized as the bf16
    /// release is at each level (the loader decodes each expert to bf16 as it reads it), and is refused on every machine by its size alone.
    #[test]
    fn ergo_is_sized_and_refused_from_its_releases() {
        use crate::weights::Layout;
        let name = "Ergo-bf16";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft), (Kind::Qwen3, "described layers", 0, None));
        assert_eq!((released, lv.bf16, lv.weights), (2_215_668_481_024, 2_211_368_238_080, 1_492_934_287_998));
        assert_eq!((lv.layers.as_ref().unwrap().low.layers.len(), lv.per[0]), (64, 16 * 2 * 8 * 128 * 2));
        let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts: {m}"));
        assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 8, 63));
        // (its lossy levels: saves of its experts a pack an expert, each expert's matrices cut from the stacks as stored, turned)
        let lossy: Vec<u64> = [Layout::Int6, Layout::Int5, Layout::Int4]
            .iter()
            .map(|&l| {
                sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}")).weights
            })
            .collect();
        assert_eq!(lossy, [902_989_494_602, 764_829_120_842, 626_668_747_082], "kestrel, linnet and wren");
        let release = |name: &str| {
            let (text, header) = recorded_release(name);
            let dir = model_dir("released-ergo", name, &text);
            header.write(&dir.join(crate::sizes::GGUF_TENSORS));
            dir
        };
        let dir = release(name);
        for machine in ["rtx4080s", "rtx4090", "l4", "a100-80g", "h100", "8xh100", "dgx-spark"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert!(plan.chosen.as_ref().and_then(|c| c.load.as_ref()).is_none(), "{machine}: {plan:?}");
            let why = plan.options[0].why.clone().unwrap_or_default();
            assert!(why.contains("at the penguin level takes about 1393.1 GiB of GPU memory"), "{machine}: {why}");
        }
        // (the MXFP8 release: its experts' stacks decoded to bf16 an expert at a time, sized as the bf16 release's are at each level, and planned on no
        // preset machine for its size alone)
        let (fp8_text, _) = recorded_release("Ergo-mxfp8");
        let sized: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .iter()
            .map(|&l| {
                sizing::level_of(&args(&["run", "m"]), "m", "Ergo-mxfp8", l, &mc(&fp8_text), None, None, Some(LOSSY_CTX))
                    .unwrap_or_else(|e| panic!("{l:?}: {e:?}"))
                    .weights
            })
            .collect();
        assert_eq!(sized, [lv.weights, lossy[0], lossy[1], lossy[2]], "the MXFP8 release's levels the bf16 release's");
        // (the MXFP4 release, its header as its intake read it: its experts' codes decoded to bf16 the same way, each level's weights the bf16 release's)
        let h4 = crate::runtime::describe_tests::ergo_mxfp4_header();
        let fp4_text = h4["config"].as_str().unwrap();
        let sized4: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .iter()
            .map(|&l| {
                sizing::level_of(&args(&["run", "m"]), "m", "Ergo", l, &mc(fp4_text), None, None, Some(LOSSY_CTX))
                    .unwrap_or_else(|e| panic!("{l:?}: {e:?}"))
                    .weights
            })
            .collect();
        assert_eq!(sized4, sized, "the MXFP4 release's levels the bf16 release's");
        // (and where a table's bytes are counted, a stack of codes is the bf16 it decodes to: four times its bytes, its scales nothing)
        let table4 = crate::sizes::Table::expand(&crate::sizes::groups_of(&h4).unwrap());
        let decoded = sizing::decoded_stacks(&table4);
        assert!(decoded.len() == 2 * 63 && decoded.values().all(|x| x.1 == 4), "{}", decoded.len());
        let fp8 = release("Ergo-mxfp8");
        let fp4 = model_dir("released-ergo", "Ergo", fp4_text);
        table4.write(&fp4.join(crate::sizes::GGUF_TENSORS));
        for (form, machine) in [(&fp8, "h100"), (&fp8, "8xh100"), (&fp4, "h100"), (&fp4, "8xh100")] {
            let plan = planned(&args(&["fit", form.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            assert!(plan.options.iter().all(|o| o.load.is_none() && o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
            assert!(
                plan.options[0].why.as_deref().is_some_and(|w| w.contains("at the penguin level takes about 1393.1 GiB of GPU memory")),
                "{machine}: {plan:?}"
            );
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        let _ = std::fs::remove_dir_all(fp8.parent().unwrap());
        let _ = std::fs::remove_dir_all(fp4.parent().unwrap());
    }

    /// Command A+ (Cohere2 MoE) as released (#556), North-Mini-Code-1.0 by its recorded header: a family of the described layers, sized from its description at
    /// each level (its 61.0 GB of bf16): penguin 41.2 GB, kestrel 24.9, linnet 21.1, wren 17.3, its 49 layers parallel blocks on the dense engine, 48 of them 128
    /// experts of which a token takes 8, a ring a layer (its 13 full layers a token's 4 x 128 keys and values, its 36 windowed ones a sequence's). `fit` plans it
    /// where a level's weights have room, every expert on the GPU: penguin on an A100 of 80 GB and an H100, linnet on an RTX 4090, wren on an L4; and on an RTX
    /// 4080 SUPER penguin (#648), its experts in the computer's memory with places of them on the GPU.
    #[test]
    fn cohere2_moe_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "North-Mini-Code-1.0";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, released), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 49, "{l:?}");
                let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
                assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (128, 8, 48), "{l:?}");
                assert!(lv.per[0] == 13 * 2 * 4 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (60_968_607_744, vec![41_162_048_267, 24_897_824_804, 21_088_872_484, 17_279_920_164]));
        let dir = model_dir("described", name, &text);
        for (machine, want, in_ram) in
            [("a100-80g", "penguin", false), ("h100", "penguin", false), ("rtx4090", "linnet", false), ("rtx4080s", "penguin", true), ("l4", "wren", false)]
        {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
            assert_eq!((p.level, p.kind, p.spread.is_none(), p.experts.is_some()), (want, Kind::Qwen3, true, in_ram), "{machine}: {p:?}");
            if let Some(x) = &p.experts {
                assert_eq!((x.layers, x.experts), (48, 128), "{machine}: {p:?}");
            }
        }
    }

    /// North as released (#556), North-Micro-Vision-Instruct by its recorded header: a family of the described layers, sized from its description as the text
    /// model it runs, 3.89 GB of bf16 of the 4.97 GB its file holds (the vision tower's beside it): penguin 2.63 GB, kestrel 1.59, linnet 1.35, wren 1.10, its
    /// 28 layers parallel blocks on the dense engine, a ring a layer (its 7 full layers a token's 8 x 128 keys and values, its 21 windowed ones a sequence's).
    /// `fit` plans penguin over 32,768 tokens on a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4 and an H100.
    #[test]
    fn north_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "North-Micro-Vision-Instruct";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<(u64, u64)> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft), (Kind::Qwen3, "described layers", 0, None), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 28, "{l:?}");
                assert!(lv.experts.is_none(), "{l:?}");
                assert!(lv.per[0] == 7 * 2 * 8 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                (lv.weights, lv.bf16)
            })
            .collect();
        let bf16 = 3_892_432_896;
        assert_eq!((released, sizes), (4_969_695_712, vec![(2_627_430_759, bf16), (1_588_669_405, bf16), (1_345_399_773, bf16), (1_102_130_141, bf16)]));
        let dir = model_dir("described", name, &text);
        for machine in ["rtx4060-laptop", "rtx4080s", "rtx4090", "l4", "h100"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref()).unwrap_or_else(|| panic!("{machine}: no plan: {plan:?}"));
            assert_eq!((p.level, p.kind, p.spread.is_none(), p.experts.is_none(), p.context), ("penguin", Kind::Qwen3, true, true, 32_768), "{machine}: {p:?}");
        }
    }

    /// Kolibri-1 as released (#555), by its recorded header: a family of the described layers, its products and experts FP8 with fp32 scales a block of 128
    /// (78.8 GB of files), which the loader dequantises to bf16 and packs at the level. Sized from its description as the bf16 model it makes, 156.2 GB:
    /// penguin 105.5 GB, kestrel 63.8, linnet 54.1, wren 44.3; its 50 layers on the dense engine, every one 384 experts of which a token takes 6 (by the
    /// logits plus the choice bias), a ring a layer (its 10 layers over the whole context a token's 20,480 bytes, its 40 windowed ones a sequence's). `fit`
    /// plans it where a level's weights have room: on an A100 of 80 GB and an H100 at kestrel with every expert on the GPU; on an RTX 4090 and an RTX 4080
    /// SUPER at linnet, its experts in the computer's memory with places of them on the GPU; an L4 and a laptop's RTX 4060 (the machines' 14 and 24 GiB of
    /// memory free) none.
    #[test]
    fn kolibri_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "Kolibri-1";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 156_206_187_520), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 50, "{l:?}");
                let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
                assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (384, 6, 50), "{l:?}");
                assert!(lv.per[0] == 10 * 2 * 4 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (78_827_029_120, vec![105_471_493_120, 63_810_492_070, 54_053_820_070, 44_297_148_070]));
        let dir = model_dir("described", name, &text);
        for (machine, want, in_ram) in [
            ("a100-80g", Some("kestrel"), false),
            ("h100", Some("kestrel"), false),
            // (56 GiB free of 64: linnet's experts were held with 6 GiB kept; with the server's own and 6.4 GiB kept, wren's are)
            ("rtx4090", Some("wren"), true),
            ("rtx4080s", Some("wren"), true),
            ("l4", None, false),
            ("rtx4060-laptop", None, false),
        ] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(p.map(|p| (p.level, p.kind, p.spread.is_none(), p.experts.is_some())), want.map(|w| (w, Kind::Qwen3, true, in_ram)), "{machine}: {p:?}");
            if let Some(x) = p.and_then(|p| p.experts.as_ref()) {
                assert_eq!((x.layers, x.experts), (50, 384), "{machine}: {p:?}");
            }
            if want.is_none() {
                assert!(plan.options.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
            }
        }
    }

    /// Ripple as released (#554), Ricursive's, by its recorded header: a family of the described layers, bf16 as released (129.6 GB of files). Sized from
    /// its description as that bf16 model: penguin 87.5 GB, kestrel 52.9, linnet 44.8, wren 36.7 (its attention's gate matrix is packed with the queries
    /// and keys it is one product with); its 80 layers on the dense engine, a ring a layer: its 16 layers over the whole context a token's 65,536 bytes
    /// (8 key heads of 128, keys and values, bf16), its 64 windowed ones a sequence's 1,024 positions each. `fit` plans it where a level's weights have
    /// room on one GPU: on an A100 of 80 GB and an H100 at kestrel over 32,768 tokens (penguin's weights are past their 79.0 GiB); wren's weights are past
    /// an RTX 4090's, an RTX 4080 SUPER's, an L4's and a laptop's RTX 4060's, and the first two run it at wren with its last layers' matrices in the
    /// computer's memory (#636), which the L4's 14 GiB and the laptop's 24 do not hold.
    #[test]
    fn ripple_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "Ripple-65B-Preview";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 129_565_378_880), "{l:?}");
                assert_eq!((lv.layers.as_ref().unwrap().low.layers.len(), lv.experts.is_none()), (80, true), "{l:?}");
                assert!(lv.per[0] == 16 * 2 * 8 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (129_565_378_720, vec![87_457_712_448, 52_880_840_076, 44_783_211_916, 36_685_583_756]));
        let dir = model_dir("described", name, &text);
        for (machine, want) in [("a100-80g", Some("kestrel")), ("h100", Some("kestrel")), ("l4", None), ("rtx4060-laptop", None)] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(
                p.map(|p| (p.level, p.kind, p.family, p.users, p.context, p.bf16, p.kv, p.spread.is_none(), p.experts.is_none())),
                want.map(|w| (w, Kind::Qwen3, "described layers", 1, 32_768, 129_565_378_880, 2_956_984_320, true, true)),
                "{machine}: {p:?}"
            );
            if want.is_none() {
                assert!(plan.options.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
                let wren = plan.options.iter().find(|o| o.level == "wren").and_then(|o| o.why.as_deref()).unwrap_or_default();
                assert!(wren.contains("layers' matrices in the computer's memory it needs"), "{machine}: {wren}");
            }
        }
        // (the 24 and 16 GB cards: wren, its last layers' matrices in the computer's memory)
        let held: Vec<(&str, usize, u64)> = ["rtx4090", "rtx4080s"]
            .into_iter()
            .map(|machine| {
                let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
                let c = plan.chosen.as_ref().unwrap_or_else(|| panic!("{machine}: {plan:?}"));
                match (c.level, &c.placement) {
                    ("wren", Some(Placement::DenseInRam { layers, bytes, .. })) => (machine, *layers, *bytes),
                    _ => panic!("{machine}: {c:?}"),
                }
            })
            .collect();
        assert_eq!(held, vec![("rtx4090", 35, 15_793_913_800), ("rtx4080s", 54, 24_367_752_720)]);
    }

    /// Apertus 1.5's 8B layout (#555), by the config its release publishes beside its processor (its weights are gated, so no header of them is recorded): a
    /// family of the described layers, sized from its description as the bf16 model it makes, 17.2 GB (its embedding of 266,752 rows, its head of the
    /// first 131,072): penguin 11.6 GB, kestrel 7.0, linnet 6.0, wren 4.9; its 32 layers on the dense engine, a token's keys and values 32 layers of 8
    /// heads of 128 (131,072 bytes in bf16). `fit` plans it at penguin over 32,768 tokens on an A100 of 80 GB, an H100, an RTX 4090 and an L4, over 19,462
    /// on an RTX 4080 SUPER; on a laptop's RTX 4060 at wren over 8,679.
    #[test]
    fn apertus_is_sized_and_planned_from_its_config() {
        use crate::weights::Layout;
        let name = "Apertus-v1.5-8B";
        let text = fixture("apertus1p5_config.json");
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 17_218_167_040), "{l:?}");
                assert_eq!((lv.layers.as_ref().unwrap().low.layers.len(), lv.experts.is_none(), lv.per[0]), (32, true, 32 * 2 * 8 * 128 * 2), "{l:?}");
                lv.weights
            })
            .collect();
        assert_eq!(sizes, [11_622_441_158, 7_027_489_359, 5_951_388_239, 4_875_287_119]);
        let dir = model_dir("described", name, &text);
        for (machine, level, context) in [
            ("a100-80g", "penguin", 32_768),
            ("h100", "penguin", 32_768),
            ("rtx4090", "penguin", 32_768),
            ("l4", "penguin", 32_768),
            ("rtx4080s", "penguin", 19_462),
            ("rtx4060-laptop", "wren", 8_679),
        ] {
            let p = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap_or_else(|e| panic!("{machine}: {e:?}"));
            let lp = p.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{machine}: no plan"));
            assert_eq!(
                (lp.level, lp.kind, lp.family, lp.users, lp.context, lp.bf16, lp.kv),
                (level, Kind::Qwen3, "described layers", 1, context, 17_218_167_040, context as u64 * 131_072),
                "{machine}"
            );
        }
    }

    /// Nanbeige4.2 as released (#552), by its recorded header: a family of the described layers with looped depth, its 22 layers run twice over the same
    /// weights; bf16 as released (8.3 GB of files). Sized from its description as that bf16 model, the weights counted once: penguin 5.6 GB, kestrel 3.4,
    /// linnet 2.9, wren 2.4. On the dense engine it is 44 layers that run, a ring each: a token's keys and values are 180,224 bytes (two passes of 22
    /// layers of 8 key heads of 128, keys and values, bf16), twice a model of its layers with no loop. `fit` plans penguin over 32,768 tokens (5.9 GB of
    /// keys and values) on an A100 of 80 GB, an H100, an RTX 4090, an RTX 4080 SUPER and an L4, and kestrel over 14,477 tokens on a laptop's RTX 4060.
    #[test]
    fn nanbeige_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "Nanbeige4.2-3B";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 8_339_601_408), "{l:?}");
                // (the layers that run, and the rings: a pass's each)
                let low = &lv.layers.as_ref().unwrap().low;
                assert_eq!((low.layers.len(), low.rings.len(), low.mats.len(), lv.experts.is_none()), (44, 44, 22 * 4 + 2, true), "{l:?}");
                assert!(lv.per[0] == 2 * 22 * 2 * 8 * 128 * 2 && lv.rings[0] == 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (8_339_601_408, vec![5_629_320_752, 3_403_763_424, 2_882_555_616, 2_361_347_808]));
        let dir = model_dir("described", name, &text);
        for (machine, level, context, kv) in [
            ("a100-80g", "penguin", 32_768, 5_905_580_032u64),
            ("h100", "penguin", 32_768, 5_905_580_032),
            ("rtx4090", "penguin", 32_768, 5_905_580_032),
            ("rtx4080s", "penguin", 32_768, 5_905_580_032),
            ("l4", "penguin", 32_768, 5_905_580_032),
            ("rtx4060-laptop", "kestrel", 14_477, 2_609_102_848),
        ] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(
                p.map(|p| (p.level, p.kind, p.family, p.users, p.context, p.bf16, p.kv, p.spread.is_none(), p.experts.is_none())),
                Some((level, Kind::Qwen3, "described layers", 1, context, 8_339_601_408, kv, true, true)),
                "{machine}: {p:?}"
            );
            // (a token's keys and values, the passes counted: the plan's bytes over its context)
            assert_eq!(kv, context as u64 * 180_224, "{machine}");
        }
    }

    /// Nemotron-Labs Dory as released, by its recorded header: a family of the described layers on the normalized layers' lowering (`dynamic::ngpt`),
    /// its 36 layers' middle 20 run twice over the same weights, each pass from the entry's norm; bf16 as released (7.95 GB of tensors). Sized from its
    /// description, the weights counted once, 7.95 GB in bf16 (the release's 2.25 MB more: the rates and scales a channel, which the loader makes fp32
    /// factors of, kept as fp32): penguin 5.4 GB, kestrel 3.2, linnet 2.8, wren 2.3. On the dense engine it is 56 layers that run, a ring each: the 14
    /// over the whole context hold a token's keys and values (4 key heads of 256, bf16) at 57,344 bytes a token, the 42 windowed ones 1,024 positions
    /// each and a chunk. `fit` plans penguin over 32,768 tokens (2.4 GB of keys and values) on an A100 of 80 GB, an H100, an RTX 4090, an RTX 4080
    /// SUPER and an L4, and kestrel over as many on a laptop's RTX 4060.
    #[test]
    fn dory_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 7_952_711_680), "{l:?}");
                // (the layers that run, and the rings: a pass's each)
                let low = &lv.layers.as_ref().unwrap().low;
                assert_eq!((low.layers.len(), low.rings.len(), low.mats.len(), lv.experts.is_none()), (56, 56, 36 * 5 + 2, true), "{l:?}");
                assert!(lv.per[0] == 14 * 2 * 4 * 256 * 2 && lv.rings[0] == 531_234_816, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (7_950_458_880, vec![5_369_544_704, 3_248_367_098, 2_751_604_218, 2_254_841_338]));
        let dir = model_dir("described", name, &text);
        for (machine, level) in
            [("a100-80g", "penguin"), ("h100", "penguin"), ("rtx4090", "penguin"), ("rtx4080s", "penguin"), ("l4", "penguin"), ("rtx4060-laptop", "kestrel")]
        {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(
                p.map(|p| (p.level, p.kind, p.family, p.users, p.context, p.bf16, p.kv, p.spread.is_none(), p.experts.is_none())),
                Some((level, Kind::Qwen3, "described layers", 1, 32_768, 7_952_711_680, 2_410_283_008, true, true)),
                "{machine}: {p:?}"
            );
            // (a token's keys and values over the whole context, the passes counted, and the windowed rings' fixed bytes: the plan's over its context)
            assert_eq!(2_410_283_008u64, 32_768 * 57_344 + 531_234_816, "{machine}");
        }
    }

    /// Looped depth on the GLM layout's route (the dynamic route's plan, `lower::latent_moe`): the glm-looped case's config (GLM-5.3's small one, its layers
    /// 1 and 2 run twice by its manifest's key of Glyd's own) against that config with no loop, each sized from its description's tensors in bf16 on an
    /// RTX 4090 at 4,096 tokens. The weights are the same bytes, counted once however many passes read them. A sequence's keys and values are the model's
    /// with no loop and one more pass of layers 1 and 2's (their latents' rings and layer 1's indexer keys'), by the executor's rule (`layer_rooms`) of the
    /// layers that run. Its layers cut over two GPUs, and a GPU that holds it only with its experts in the expert cache, are refused by name, as its loader
    /// refuses them.
    #[cfg(feature = "dev")]
    #[test]
    fn a_looped_glm_layout_is_planned_with_its_weights_once_and_keys_and_values_a_pass() {
        use crate::runtime::kinds::Looped;
        let manifest: serde_json::Value = serde_json::from_str(&fixture("glm_looped_tiny_manifest.json")).unwrap();
        let (looped, plain) = (manifest["config"].as_str().unwrap().to_string(), fixture("glm_moe_dsa_toy_config.json"));
        // (each config's table: its description's tensors, bf16 at the shapes it gives; the same tensors with a loop and without)
        let table_of = |text: &str| {
            let d = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
            let row = |name: String| {
                let shape: Vec<u64> = d.shapes[&name].iter().map(|&x| x as u64).collect();
                crate::sizes::Row { bytes: shape.iter().product::<u64>() * 2, dtype: "BF16".into(), name, shape }
            };
            crate::sizes::Table { rows: d.names().into_iter().map(row).collect() }
        };
        assert_eq!(format!("{:?}", table_of(&looped).rows), format!("{:?}", table_of(&plain).rows));
        let gpu = Target { ordinal: 0, name: "NVIDIA GeForce RTX 4090".into(), cc: (8, 9), total: 24 << 30, free: 23 << 30, host: None, cublas: Some(true) };
        let plan = |text: &str, devs: &[Target], more: &[&str], host: Option<u64>| {
            let w = [&["run", "m", "--context", "4096"][..], more].concat();
            sizing::size_dynamic(&args(&w), "m", &table_of(text), None, &mc(text), "GLM-5.3", devs, host, &|_| false)
        };
        let one = std::slice::from_ref(&gpu);
        let (lp, pp) = (plan(&looped, one, &[], None).unwrap(), plan(&plain, one, &[], None).unwrap());
        assert_eq!((lp.kind, lp.context, lp.users, lp.weights), (Kind::Dynamic, 4096, 1, pp.weights), "the weights once");
        let sp = lp.spread.as_ref().unwrap();
        assert!(sp.cuts.is_empty() && sp.devices == [0] && !sp.across && lp.experts.is_none(), "{sp:?}");
        // (a sequence's keys and values: the model's with no loop, and layers 1 and 2's again)
        let low = |text: &str| crate::dynamic::split::lowered_of(&mc(text), 4096 + sizing::DYN_CHUNK + 16).unwrap();
        let (rooms, again) =
            (crate::dynamic::layer_rooms(&low(&plain), 4096, sizing::DYN_CHUNK), crate::dynamic::layer_rooms(&low(&looped), 4096, sizing::DYN_CHUNK));
        assert_eq!(again, [rooms[0], rooms[1], rooms[2], rooms[1], rooms[2], rooms[3]], "the rooms of the layers that run");
        assert!(rooms[1] > rooms[2] && rooms[2] > 0, "layer 1's indexer keys beside its latents: {rooms:?}");
        assert_eq!((pp.kv, lp.kv), (rooms.iter().sum::<u64>(), rooms.iter().sum::<u64>() + rooms[1] + rooms[2]), "keys and values a pass");
        // (its layers cut over two GPUs: refused by name)
        let two = [gpu.clone(), Target { ordinal: 1, ..gpu.clone() }];
        assert!(plan(&plain, &two, &["--split", "1", "--devices", "0,1"], None).is_ok());
        let e = plan(&looped, &two, &["--split", "1", "--devices", "0,1"], None).unwrap_err();
        assert!(e.what.contains(Looped::SPLIT_NOT_RUN), "{}", e.what);
        // (a GPU whose room holds the looped model's weights besides its experts, its sequence and half its experts: its experts would be in the expert cache
        // there, which is refused by name; the model with no loop is planned there)
        let src = sizing::release_experts(&crate::dynamic::tables::off_gpu(&table_of(&looped), &mc(&looped)).0, &mc(&looped), 4, false).unwrap();
        let want = src.dense.iter().sum::<u64>() + src.base + lp.kv + src.all / 2;
        let free = (0..48).fold((0u64, 1u64 << 40), |(lo, hi), _| {
            let mid = lo + (hi - lo) / 2;
            if crate::plan::dynamic_room_of(mid) >= want {
                (lo, mid)
            } else {
                (mid + 1, hi)
            }
        });
        let small = Target { total: free.1, free: free.1, ..gpu.clone() };
        plan(&plain, std::slice::from_ref(&small), &[], Some(64 << 30)).unwrap_or_else(|e| panic!("{}", e.what));
        let e = plan(&looped, std::slice::from_ref(&small), &[], Some(64 << 30)).unwrap_err();
        assert!(e.what.contains(Looped::CACHED_NOT_RUN), "{}", e.what);
    }

    /// Beam as released (#553, #554, #555), by its recorded header: a family of the described layers, bf16 but its routers, 1,002.7 GB of files. Sized from
    /// its description as the bf16 model it is, 1,002.5 GB: penguin 677.8 GB, kestrel 411.2, linnet 348.7, wren 286.3; its 52 layers on the dense engine,
    /// 49 of them 256 experts of which a token takes 8, a ring a layer (its 9 layers over the whole context a token's 36,864 bytes, its 43 windowed ones a
    /// sequence's). `fit` plans it where a level's weights have room: on a machine of H100s with 1,800 GiB of memory lossless (#648), on one GPU with its
    /// experts in the computer's memory and places of them on the GPU; one A100 or H100 of 80 GB with 200 GiB of memory, an RTX 4090, an RTX 4080 SUPER,
    /// an L4 and a laptop's RTX 4060 none.
    #[test]
    fn beam_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "Beam-1.0-501B-A23B";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let sizes: Vec<u64> = [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4]
            .into_iter()
            .map(|l| {
                let lv =
                    sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}"));
                assert_eq!((lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16), (Kind::Qwen3, "described layers", 0, None, 1_002_535_249_792), "{l:?}");
                assert_eq!(lv.layers.as_ref().unwrap().low.layers.len(), 52, "{l:?}");
                let c = lv.experts.as_ref().unwrap().as_ref().unwrap_or_else(|m| panic!("its experts at {l:?}: {m}"));
                assert_eq!((c.experts, c.top_k, c.moe.iter().filter(|x| **x).count()), (256, 8, 49), "{l:?}");
                assert!(lv.per[0] == 9 * 2 * 8 * 128 * 2 && lv.rings[0] > 0, "{l:?}: {:?} {:?}", lv.per, lv.rings);
                lv.weights
            })
            .collect();
        assert_eq!((released, sizes), (1_002_663_700_352, vec![677_817_018_240, 411_173_393_422, 348_727_579_662, 286_281_765_902]));
        let dir = model_dir("described", name, &text);
        for (machine, want) in
            [("8xh100", Some("penguin")), ("a100-80g", None), ("h100", None), ("rtx4090", None), ("rtx4080s", None), ("l4", None), ("rtx4060-laptop", None)]
        {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!(plan.options.len(), 4, "{machine}: {plan:?}");
            let p = plan.chosen.as_ref().and_then(|c| c.load.as_ref());
            assert_eq!(p.map(|p| (p.level, p.kind, p.spread.is_none(), p.experts.is_some())), want.map(|w| (w, Kind::Qwen3, true, true)), "{machine}: {p:?}");
            if let Some(x) = p.and_then(|p| p.experts.as_ref()) {
                assert_eq!((x.layers, x.experts), (49, 256), "{machine}: {p:?}");
            }
            if want.is_none() {
                assert!(plan.options.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
            }
        }
    }

    /// Inkling-Small as released, by its recorded header: a family of the described layers, bf16 as released but its routers' choice bias and scalar fp32,
    /// 531.9 GB of files. Sized from its description, its 42 layers on the dense engine (a ring a layer: its 7 full layers' keys and values 28,672 bytes a
    /// token, its 35 sliding ones' a window's), 527.3 GB of bf16 in its text model: penguin 357.4 GB, every expert on the GPU (the expert cache places none
    /// of the shared experts its router weighs among the routed ones), and a sequence's states 5.2 MB (four convolutions a layer, each its last three inputs,
    /// fp32). Its lossy levels are saves of its experts a pack an expert, each expert's rows cut from the stacks and put back from their interleaved
    /// halves (its dense MLPs' gate and up too): kestrel 218.0 GB, linnet 185.3, wren 152.6. No preset machine has a GPU of that room: `fit` plans none
    /// and says why for each level.
    #[test]
    fn inkling_is_sized_and_planned_from_its_release() {
        use crate::weights::Layout;
        let name = "Inkling-Small";
        let (text, header) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::Layers);
        let released: u64 = header.rows.iter().map(|r| r.bytes).sum();
        let lv = sizing::level_of(&args(&["run", "m"]), "m", name, Layout::Tiered, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(
            (lv.kind, lv.row.name, lv.state, lv.draft, lv.bf16, lv.weights),
            (Kind::Qwen3, "described layers", 5_160_960, None, 527_310_419_032, 357_446_728_740)
        );
        let low = &lv.layers.as_ref().unwrap().low;
        assert_eq!((released, low.layers.len(), low.rings.len(), lv.per[0]), (531_912_898_740, 42, 42, 7 * 2 * 8 * 128 * 2));
        assert!(lv.experts.as_ref().is_some_and(|x| x.as_ref().is_err_and(|m| m.contains("places no expert every token takes"))), "{:?}", lv.experts.is_some());
        // (its lossy levels: saves of its experts a pack an expert, each expert's rows cut from the stacks and put back from their interleaved halves, its
        // dense MLPs' gate and up too; the experts every token takes kept stacked as released)
        let lossy: Vec<u64> = [Layout::Int6, Layout::Int5, Layout::Int4]
            .iter()
            .map(|&l| {
                sizing::level_of(&args(&["run", "m"]), "m", name, l, &mc(&text), None, None, Some(LOSSY_CTX)).unwrap_or_else(|e| panic!("{l:?}: {e:?}")).weights
            })
            .collect();
        assert_eq!(lossy, [217_962_523_704, 185_296_432_184, 152_630_340_664], "kestrel, linnet and wren");
        let dir = model_dir("described", name, &text);
        for machine in ["8xh100", "a100-80g", "h100", "rtx4090", "rtx4080s", "l4"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert_eq!((plan.options.len(), plan.chosen.as_ref().and_then(|c| c.load.as_ref()).is_none()), (4, true), "{machine}: {plan:?}");
            assert!(
                plan.options[0].why.as_deref().is_some_and(|w| w.contains("at the penguin level takes about 335.4 GiB of GPU memory")),
                "{machine}: {plan:?}"
            );
            assert!(plan.options.iter().all(|o| o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory"))), "{machine}: {plan:?}");
        }
    }

    /// Both formats of the keys and values are lossless, so a plan takes the 12-bit pages GLYD_KV=lossless asks for only where they reserve no more than bf16
    /// (`sizing::one_gpu_pages`). One user at gemma-4-12B's whole context (262,144 tokens) reserves more in them than in bf16 (their worst case beside the tokens:
    /// a raw slab for every page of the sequence and the rows a pass unpacks): on an L4 and an RTX 4080 SUPER the plan is bf16's, its level bf16's (penguin on
    /// the L4, as the plan was before that worst case was counted; linnet on the 4080 SUPER, where the 12-bit pages were planned at kestrel in fewer bytes than
    /// their pools take). Eight users share the worst case: on the L4 the 12-bit pages plan more tokens each than bf16, at the same level. The plan says which.
    #[test]
    fn the_twelve_bit_pages_are_planned_only_where_they_reserve_no_more_than_bf16() {
        let text = fixture("gemma4_12b_config.json");
        let cfg = crate::gemma4::ConfigG4::parse(&text, None, false).unwrap();
        let (w, bf16) = cfg.weight_bytes(crate::weights::Layout::Tiered);
        let kv = |twelve: bool, users: usize, ctx: usize| {
            let lv = sizing::level_of(&args(&["run", "g"]), "g", "g", crate::weights::Layout::Tiered, &mc(&text), None, None, Some(ctx)).unwrap();
            assert_eq!((lv.weights, lv.bf16), (w, bf16));
            lv.needs(crate::weights::Layout::Tiered, users, twelve, true, 0).kv(users as u64, ctx)
        };
        assert!(kv(true, 1, 262_144) > kv(false, 1, 262_144) && kv(true, 8, 19_680) < kv(false, 8, 19_680));
        let dir = model_dir("kvformat", "gemma-4-12B", &text);
        let m = dir.to_str().unwrap();
        let plan = |lossless: bool, words: &[&str]| -> LoadPlan {
            sizing::asking_lossless(lossless, || planned(&args(words))).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
        };
        for (preset, level) in [("l4", "penguin"), ("rtx4080s", "linnet")] {
            let words = ["serve", m, "--machine", preset, "--users", "1", "--no-draft", "--context", "262144"];
            let (b, t) = (plan(false, &words), plan(true, &words));
            assert_eq!(t, b, "{preset}: one user at the whole context is planned as in bf16");
            assert_eq!((t.level, t.context, t.kv_format()), (level, 262_144, "bf16"), "{preset}");
            assert!(t.json(m).contains(r#""kv_format":"bf16""#) && t.text().contains("keys and values in bf16"), "{}", t.text());
        }
        let words = ["serve", m, "--machine", "l4", "--users", "8", "--no-draft"];
        let (b, t) = (plan(false, &words), plan(true, &words));
        assert!(t.kv12 && !b.kv12 && t.level == b.level && t.context > b.context, "bf16 {b:?}, 12-bit {t:?}");
        assert!(t.json(m).contains(r#""kv_format":"12-bit""#) && t.text().contains("keys and values in 12-bit pages"), "{}", t.text());
    }

    /// The lossy route's levels are planned by one rule (`sizing::lossy_plan_inner`, what the description says: `sizing::level_of`), Gemma 4's too: a refusal
    /// gives one user's figure and says it as one user's (the server holds fewer users where the GPU holds fewer: `Needs::fewer`), whatever the users asked; and a
    /// model with no experts to keep in the computer's memory is refused `--expert-cache` and `--host-memory` in words. Gemma 4's own planner, before, said
    /// "for each of 4 users" of one user's figure, and ignored both flags.
    #[test]
    fn a_lossy_levels_refusal_is_one_users_figure_and_its_flags_are_held_to_its_experts() {
        let c = mc(&fixture("gemma4_12b_config.json"));
        let plan = |w: &[&str]| {
            sizing::lossy_plan_with(&args(w), "g", crate::weights::Layout::Tiered, &c, None, 15 << 30, "NVIDIA GeForce RTX 4080 SUPER", None, Some(64 << 30))
        };
        let (one, four) = (plan(&["serve", "g", "--users", "1", "--no-draft"]).unwrap_err(), plan(&["serve", "g", "--users", "4"]).unwrap_err());
        assert!(one.what.starts_with("g at the penguin level takes about ") && four.what == one.what, "{one} / {four}");
        for flag in ["--expert-cache", "--host-memory"] {
            let r = plan(&["serve", "g", flag, "8"]).unwrap_err();
            assert!(r.code == 1 && r.what == format!("{flag}: g has no experts to keep in the computer's memory"), "{flag}: {r}");
        }
        // (the Qwen3.5 layout's, as before: the same words of one user's figure, and the flags refused)
        let q = mc(&json::to_compact(json::parse(&fixture("qwen35_configs.json")).unwrap().get("Qwen/Qwen3.8-27B").unwrap()));
        // (on 2 GiB free: on 8 GiB it loads now, its last layers' matrices in the computer's memory, #636)
        let qp = |w: &[&str]| sizing::lossy_plan_with(&args(w), "q", crate::weights::Layout::Int4, &q, None, 2 << 30, "NVIDIA L4", None, Some(64 << 30));
        assert_eq!(qp(&["serve", "q", "--users", "4"]).unwrap_err().what, qp(&["serve", "q", "--users", "1"]).unwrap_err().what);
        assert_eq!(qp(&["serve", "q", "--expert-cache", "8"]).unwrap_err().code, 1);
    }

    /// The one rule's last step before it refuses is every description's with experts (#232): the Qwen3.5 layout with experts at a lossy level its GPU does not
    /// hold whole keeps its experts in the computer's memory at the level's block layout and a cache of them on the GPU, as the Nemotron-H layout does. Every
    /// user's keys, values and states first, the engine's work next, the places what is left; refused, with the memory it needs, where the computer's memory
    /// does not hold the experts; `--expert-cache GIB` asks for a cache of that much. (Before, these levels planned no cache: refused, and the flags too.)
    #[test]
    fn the_qwen35_layout_with_experts_keeps_its_experts_in_memory_at_a_lossy_level() {
        let q = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let c = mc(&json::to_compact(q.get("Qwen/Qwen3.5-35B-A3B").unwrap()));
        let plan = |w: &[&str], free: u64, host: u64| {
            sizing::lossy_plan_with(&args(w), "q", crate::weights::Layout::Int4, &c, None, free << 30, "NVIDIA GeForce RTX 4080 SUPER", None, Some(host << 30))
        };
        assert!(plan(&["run", "q"], 40, 56).unwrap().experts.is_none(), "a GPU that holds it whole keeps every expert on it");
        let p = plan(&["run", "q"], 15, 56).unwrap();
        let e = p.experts.expect("its experts in the computer's memory, a cache of them on the GPU");
        let src = sizing::MoeShape::of(&crate::runtime::describe::describe_config(&c).unwrap(), &c)
            .unwrap()
            .cache_of(&c, crate::weights::Layout::Int4, 0, &[])
            .unwrap();
        assert_eq!((e.layers, e.experts, e.expert_bytes, e.host_bytes()), (40, 256, src.place, src.all), "{e:?}");
        assert!(e.slots >= 2 * 8 && e.slots < 256 && !e.in_place && p.gpu_total() <= 15 << 30, "{e:?} {}", p.text());
        // (the block layout's expert: its gate and up rows joined, then its down, codes and scales)
        let ((ud, us), (dd, ds)) = (
            crate::moe::expert_strides(glyd_gpu::pack::INT4_TAG, 1024, 2048).unwrap(),
            crate::moe::expert_strides(glyd_gpu::pack::INT4_TAG, 2048, 512).unwrap(),
        );
        assert_eq!(src.place, ud + us + dd + ds);
        // (served to 8 at 4,096 tokens: their keys, values and states first, the places fewer)
        let s8 = plan(&["serve", "q", "--users", "8", "--context", "4096"], 15, 56).unwrap();
        assert!(s8.users == 8 && s8.experts.unwrap().slots <= e.slots && s8.gpu_total() <= 15 << 30, "{}", s8.text());
        let r = plan(&["run", "q"], 15, 8).unwrap_err();
        assert!(
            r.what.contains("of the computer's memory (") && r.what.contains(") besides at least") && r.what.contains("this computer has 8.0 GiB free"),
            "{r}"
        );
        let asked = plan(&["run", "q", "--expert-cache", "2"], 40, 56).unwrap().experts.unwrap();
        assert_eq!(asked.slots, ((2u64 << 30) / (40 * src.place)) as usize);
    }

    /// A release's bf16 experts in the expert cache are held in the lossless tiered layout (src/dynamic/experts.rs): their places and the computer's memory
    /// they take are counted at a bf16 matrix's share as held (`split::TIERED_PCT`, an upper bound), not at the release's bytes. Qwen3.8-2.4T-A95B's
    /// 4,416 GiB of bf16 experts are about 3,180 GiB held. (Before: 4,416 GiB, more than is held.)
    #[test]
    fn a_releases_bf16_experts_are_counted_as_the_cache_holds_them() {
        let (config, table) = recorded_release("Qwen3.8-2.4T-A95B");
        let c = mc(&config);
        let nl = c.num("num_hidden_layers").unwrap();
        let src = sizing::release_experts(&table, &c, nl, false).unwrap();
        let (released, _) = crate::dynamic::split::layer_bytes_table(&table, nl, 100, 100, &|n| n.contains(".experts."));
        let released: u64 = released.iter().sum();
        assert_eq!(released, 4416 << 30);
        assert!(
            src.all <= released * crate::dynamic::split::TIERED_PCT / 100 && src.all + (1 << 30) > released * crate::dynamic::split::TIERED_PCT / 100,
            "{}",
            src.all
        );
        assert_eq!(src.place, src.all / (src.layers() * src.experts) as u64);
    }

    /// Each stage of a lossy plan in stages within its GPU's room: its layers' bytes besides the experts (each layer's own `dense`, the rest `base` half with the
    /// first stage and half with the last), its places of the experts and its share of the sequence, against the GPU's free memory less the reserve and the
    /// lossy engine's work; the cuts ascending inside the layers, each where a stage may begin (`stage_starts`), the GPUs the machine's, one a stage.
    fn stages_within_rooms(lp: &LoadPlan, c: &ModelConfig, devs: &[Target], layout: crate::weights::Layout) {
        let a = args(&["run", "m"]);
        let lv = sizing::level_of(&a, "m", "m", layout, c, None, None, None).unwrap();
        let (cut, sp) = (lv.layers.as_ref().unwrap(), lp.spread.as_ref().unwrap());
        let nl = cut.whole.len();
        let starts = sizing::stage_starts(c, nl);
        assert!(sp.cuts.windows(2).all(|w| w[0] < w[1]) && sp.cuts.iter().all(|&x| x > 0 && x < nl && starts.get(x).copied().unwrap_or(true)), "{:?}", sp.cuts);
        assert_eq!(sp.devices.len(), sp.cuts.len() + 1);
        let kv = crate::dynamic::layer_rooms(&cut.low, lp.context, lp.chunk);
        assert_eq!((lp.users, lp.kv), (1, kv.iter().sum::<u64>()), "one sequence, each layer its share");
        let src = lv.experts.as_ref().map(|e| e.as_ref().unwrap().clone());
        let (own, base) = match (&src, lp.experts) {
            (Some(s), Some(_)) => (s.dense.clone(), s.base),
            _ => (cut.whole.clone(), lv.weights - cut.whole.iter().sum::<u64>()),
        };
        let bounds: Vec<usize> = std::iter::once(0).chain(sp.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        for (k, w) in bounds.windows(2).enumerate() {
            let t = devs.iter().find(|t| t.ordinal == sp.devices[k]).expect("a GPU of the machine");
            let places = match (&src, sp.places.get(k)) {
                (Some(s), Some(&p)) => (w[0]..w[1]).filter(|&l| s.moe[l]).count() as u64 * p as u64 * s.place,
                _ => 0,
            };
            let held = (w[0]..w[1]).map(|l| own[l] + kv[l]).sum::<u64>()
                + places
                + if k == 0 { base / 2 } else { 0 }
                + if k + 1 == sp.devices.len() { base - base / 2 } else { 0 };
            let room = t.free - LOSSY_WORK - reserve_of(t.free);
            assert!(held <= room, "stage {k} on GPU {}: {} of {}", t.ordinal, crate::ui::gib(held), crate::ui::gib(room));
        }
        let distinct: std::collections::BTreeSet<i32> = sp.devices.iter().copied().collect();
        assert_eq!(distinct.len(), sp.devices.len(), "a GPU a stage");
    }

    /// #333: Qwen3.8-2.4T-A95B on its reference hardware, eight H100s. At penguin the machine is the limit (its experts held lossless take more than its 1,800 GiB
    /// of memory): refused with the numbers. At wren, linnet and kestrel one GPU does not hold it, even with its experts in the computer's memory (88.6, 105.0 and
    /// 121.5 GiB of one GPU's memory): its layers are cut into stages over the eight by the dynamic route's rule (`sizing::lossy_stages`), its experts in the
    /// computer's memory and each stage's places of them, every stage within its GPU's room. `fit` prints that plan (before, each of these levels was refused);
    /// one H100 still refuses them.
    #[test]
    fn the_largest_qwen_release_is_cut_into_stages_at_its_lossy_levels_on_eight_h100s() {
        let (config, table) = recorded_release("Qwen3.8-2.4T-A95B");
        let dir = model_dir("stages", "Qwen3.8-2.4T-A95B", &config);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let m = dir.to_str().unwrap().to_string();
        let fit = |level: &str, machine: &str| planned(&args(&["fit", &format!("{m}:{level}"), "--machine", machine])).unwrap();
        let r = fit("penguin", "8xh100").refusal.expect("penguin: the machine's memory is the limit");
        assert!(r.what.contains("they take 3444.5 GiB, and 1800.0 GiB is free"), "{r}");
        let mach = Machine::preset("8xh100").unwrap();
        let devs: Vec<Target> = mach.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(mach.ram_free))).collect();
        let c = mc(&config);
        // (linnet's 1,518 GiB of experts load on this machine's 1,800 GiB free with 4 GiB the server's own and 16 GiB kept, both at their most. Kestrel's
        // 1,794 GiB were held with exactly the 6 GiB then kept; it needs 1,814 GiB now, 14 more than are free, and is refused with the parts;
        // `--host-margin 2`, 1,800 GiB needed, loads it)
        let no = fit("kestrel", "8xh100").refusal.expect("kestrel: the computer's memory");
        assert!(no.what.contains("it needs 1814.0 GiB of the computer's memory (1794.0 GiB of experts, 4.0 GiB the server's own besides them and 16.0 GiB kept for the system, which --host-margin GIB sets)"), "{no}");
        let two = planned(&args(&["fit", &format!("{m}:kestrel"), "--machine", "8xh100", "--host-margin", "2"])).unwrap();
        assert!(two.refusal.is_none() && two.plan.chosen.is_some(), "{:?}", two.refusal);
        for (level, layout) in [("wren", crate::weights::Layout::Int4), ("linnet", crate::weights::Layout::Int5)] {
            let f = fit(level, "8xh100");
            assert!(f.refusal.is_none(), "{level}: {:?}", f.refusal);
            let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).expect("a plan");
            println!("{level}: {}", lp.text());
            let (sp, e) = (lp.spread.as_ref().expect("in stages"), lp.experts.expect("its experts in the computer's memory"));
            assert!(lp.level == level && sp.devices.len() > 1 && !sp.across, "{level}: {}", lp.text());
            assert!(e.slots >= 2 * 10 && e.slots < 512 && e.experts == 512 && e.layers == 92, "{level}: {e:?}");
            assert!(sp.host_bytes == e.host_bytes() && sp.host_bytes + host_own(sp.host_bytes) + HOST_MARGIN_MOST <= mach.ram_free, "{level}: {}", lp.text());
            assert_eq!(sp.host_per_stage.iter().sum::<u64>(), sp.host_bytes);
            assert!(lp.text().contains("stages from layer [0, "), "{}", lp.text());
            stages_within_rooms(&lp, &c, &devs, layout);
            assert!(fit(level, "h100").refusal.is_some(), "{level}: one H100");
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A lossy level's stages hold every expert where the GPUs hold them all (`plan_cuts_at`, as the dynamic route cuts a model it holds whole), the experts in
    /// the computer's memory only where they do not; `--split CUTS --devices GPUS` cuts where it says, refused in words where the cuts are not the layers', a GPU
    /// is not the machine's, or a GPU's stages take more than its room; a level whose layers its row does not cut (Gemma 4's) refuses `--split`.
    #[test]
    fn a_lossy_level_is_cut_into_stages_where_one_gpu_does_not_hold_it() {
        let q = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let c = mc(&json::to_compact(q.get("Qwen/Qwen3.5-35B-A3B").unwrap()));
        let t = |i: i32, free: u64| Target {
            ordinal: i,
            name: "NVIDIA GeForce RTX 4070".into(),
            cc: (8, 9),
            total: free + (1 << 30),
            free,
            host: Some(64 << 30),
            cublas: None,
        };
        let plan = |w: &[&str], devs: &[Target]| {
            sizing::lossy_plan_over(&args(w), "q", crate::weights::Layout::Int6, &c, None, devs[0].free, &devs[0].name, None, Some(64 << 30), devs)
        };
        // (kestrel: about 27 GiB of weights; one GPU of 20 GiB free does not hold it, two do, every expert on them)
        let two = [t(0, 20 << 30), t(1, 20 << 30)];
        let one = plan(&["run", "q"], &two[..1]).unwrap();
        assert!(one.spread.is_none() && one.experts.is_some(), "one GPU: its experts in the computer's memory, {}", one.text());
        let lp = plan(&["run", "q"], &two).unwrap();
        let sp = lp.spread.as_ref().expect("in stages");
        assert!(lp.experts.is_none() && sp.host_bytes == 0 && sp.places.is_empty() && sp.devices == [0, 1] && sp.cuts.len() == 1, "{}", lp.text());
        assert_eq!(lp.weights_on_gpu(), lp.weights);
        stages_within_rooms(&lp, &c, &two, crate::weights::Layout::Int6);
        // (a GPU that holds it whole: one GPU's plan, as before)
        let big = [t(0, 40 << 30), t(1, 40 << 30)];
        assert!(plan(&["run", "q"], &big).unwrap().spread.is_none());
        // (four GPUs of 5 GiB: not every expert; in the computer's memory, places a stage)
        let four = [t(0, 5 << 30), t(1, 5 << 30), t(2, 5 << 30), t(3, 5 << 30)];
        let lp = plan(&["run", "q"], &four).unwrap();
        assert!(lp.spread.is_some() && lp.experts.is_some(), "{}", lp.text());
        stages_within_rooms(&lp, &c, &four, crate::weights::Layout::Int6);
        // (--split: where it says, both stages on one GPU where it is named twice)
        let chosen = plan(&["run", "q", "--split", "20", "--devices", "0,0"], &big).unwrap();
        let sp = chosen.spread.as_ref().unwrap();
        assert!(sp.cuts == [20] && sp.devices == [0, 0] && chosen.users == 1 && chosen.experts.is_none(), "{}", chosen.text());
        // (two stages on one GPU: two engines' work, one GPU's reserve and free memory)
        assert_eq!((chosen.work, chosen.reserve, chosen.free), (2 * LOSSY_WORK, reserve_of(40 << 30), 40 << 30));
        let bad = |w: &[&str], devs: &[Target], said: &str| {
            let r = plan(w, devs).unwrap_err();
            assert!(r.what.contains(said), "{w:?}: {r}");
        };
        bad(&["run", "q", "--split", "20,10", "--devices", "0,0,0"], &big, "ascending cuts inside the layers");
        bad(&["run", "q", "--split", "40", "--devices", "0,1"], &big, "ascending cuts inside the layers");
        bad(&["run", "q", "--split", "20", "--devices", "0,7"], &big, "there is no GPU 7 here");
        bad(&["run", "q", "--split", "36", "--devices", "0,1"], &two[..], "GPU 0 takes about");
        let g = mc(&fixture("gemma4_12b_config.json"));
        let r = sizing::lossy_plan_over(&args(&["run", "g", "--split", "4"]), "g", crate::weights::Layout::Int6, &g, None, 40 << 30, "G", None, None, &big)
            .unwrap_err();
        assert!(r.what.contains("loads on one GPU at kestrel"), "{r}");
    }

    /// A check that runs the 12-bit pages where a server's plan is bf16's asks for the plan made for them (`sizing::twelve_always`): one user at 32,768 tokens of
    /// gemma-4-12B on an L4 is planned in bf16 for a server (the pages' worst case beside the tokens reserves more), and in 12-bit pages of more bytes for the
    /// check, which the loader's pools then take. Without the pages asked for (no GLYD_KV=lossless) the plan stays bf16's.
    #[test]
    fn a_check_asks_for_the_twelve_bit_plan_where_a_servers_is_bf16() {
        let text = fixture("gemma4_12b_config.json");
        let dir = model_dir("kvalways", "gemma-4-12B", &text);
        let m = dir.to_str().unwrap();
        let words = ["serve", m, "--machine", "l4", "--users", "1", "--no-draft", "--context", "32768"];
        let plan = |lossless: bool, always: bool| -> LoadPlan {
            sizing::always_twelve(always, || sizing::asking_lossless(lossless, || planned(&args(&words))))
                .unwrap()
                .plan
                .chosen
                .and_then(|c| c.load)
                .expect("a plan")
        };
        let (server, check, plain) = (plan(true, false), plan(true, true), plan(false, true));
        assert_eq!((server.kv_format(), server.context), ("bf16", 32_768), "{server:?}");
        assert_eq!((check.kv_format(), check.context, check.level), ("12-bit", 32_768, server.level), "{check:?}");
        assert!(check.kv > server.kv, "the 12-bit pages of one user reserve more: {} against {}", check.kv, server.kv);
        assert_eq!(plain, plan(false, false), "no pages asked for: bf16's plan whatever the check's switch");
        assert_eq!(plain.kv_format(), "bf16");
    }

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
    }

    fn qwen35(name: &str) -> Shape {
        let all = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let c = all.get(name).unwrap();
        Shape::from_config(&json::to_compact(c)).unwrap()
    }

    /// The swap area (R4d) is twice the GPU cache it backs, no more than the computer has free less its margin (what the expert store's host tier pinned is not free), and none
    /// where that margin is all there is.
    #[test]
    fn the_swap_area_is_twice_the_cache_within_what_the_host_left() {
        let gib = 1u64 << 30;
        assert_eq!(swap_area(4 * gib, Some(64 * gib)), 8 * gib);
        assert_eq!(swap_area(4 * gib, Some(10 * gib)), 4 * gib, "10 GiB free, 6 kept");
        // (32 GiB free before 20 GiB of experts were pinned: 12 left, 6 kept)
        assert_eq!(swap_area(8 * gib, Some(12 * gib)), 6 * gib);
        assert_eq!(swap_area(4 * gib, Some(5 * gib)), 0);
        assert_eq!(swap_area(3 * gib, None), 6 * gib);
        // #569: the host tier of KV pages: what is asked, else 8 GiB, within what is free less the margin and the swap area (the experts' share spent already)
        assert_eq!(kv_host_tier(None, Some(64 * gib), 8 * gib), KV_HOST_DEFAULT);
        assert_eq!(kv_host_tier(Some(40 * gib), Some(64 * gib), 8 * gib), 40 * gib);
        assert_eq!(kv_host_tier(Some(60 * gib), Some(64 * gib), 8 * gib), 50 * gib, "64 free, 6 kept, 8 for the swap area");
        assert_eq!((kv_host_tier(Some(0), Some(64 * gib), 0), kv_host_tier(None, Some(5 * gib), 0), kv_host_tier(Some(gib), None, 0)), (0, 0, gib));
        // what `fit` counts of it where --kv-host-memory asks: with no weights in the computer's memory, the ask within what is free less the margin; the line says so
        assert_eq!(kv_host_of(8 * gib, 64 * gib, None), (8 * gib, 8 * gib));
        assert_eq!(kv_host_of(80 * gib, 64 * gib, None), (58 * gib, 58 * gib));
        let t = kv_host_text(80 * gib, 58 * gib, 58 * gib, 64 * gib);
        assert!(t.contains("58.0 GiB of the 80.0 GiB asked") && t.ends_with("58.0 GiB of it in all with the plan's weights there, of 64.0 GiB free."), "{t}");
        assert!(!kv_host_text(8 * gib, 8 * gib, 8 * gib, 64 * gib).contains("asked"));
    }

    /// The plain dense kind, large: hidden 5,120, 64 layers of 64 query heads over 8 KV heads of 128, MLP 25,600, a vocabulary of 151,936 (the kind's
    /// architecture key, as the planner tells it apart).
    const DENSE_64L: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 5120, "intermediate_size": 25600, "num_hidden_layers": 64, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": false, "max_position_embeddings": 40960}"#;

    /// The routed experts' bits as released apart from the rest's (Kimi-K3's MXFP4 in its text config's compressed-tensors, DeepSeek-V4's
    /// `expert_dtype`), Kimi-K3's and Muse Spark's names for the experts' width and Kimi-K3's for the choices a token; and hummingbird offered
    /// where its expert bits are below the release's, with every other part as at penguin, and not where the experts are already at its bits.
    #[test]
    fn experts_have_their_own_release_bits_and_hummingbird_applies_below_them() {
        let kimi = r#"{"architectures": ["KimiK3ForConditionalGeneration"], "text_config": {"model_type": "kimi_linear", "hidden_size": 7168, "num_hidden_layers": 4,
            "num_attention_heads": 96, "vocab_size": 163840, "num_experts": 896, "num_experts_per_token": 16, "moe_intermediate_size": 3072, "routed_expert_hidden_size": 3584,
            "first_k_dense_replace": 1, "intermediate_size": 33792, "quantization_config": {"quant_method": "compressed-tensors", "format": "mxfp4-pack-quantized"}}}"#;
        let k = Shape::from_config(kimi).unwrap();
        assert_eq!((k.topk, k.expert_width, k.release_bits, k.expert_bits_released()), (16, 3584, 16.0, 4.25));
        assert!((k.routed - 3.0 * 896.0 * 3.0 * 3072.0 * 3584.0).abs() < 1.0, "{}", k.routed);
        let dsv4 = r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "hidden_size": 4096, "num_hidden_layers": 4, "num_attention_heads": 64,
            "n_routed_experts": 256, "num_experts_per_tok": 6, "moe_intermediate_size": 2048, "expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}}"#;
        let d = Shape::from_config(dsv4).unwrap();
        assert_eq!((d.release_bits, d.expert_bits_released(), d.expert_width), (8.0, 4.25, 4096));
        // (V4.1 names the experts' dtype in its quantization_config: the same bits)
        let dsv41 = dsv4.replace(
            r#""expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}"#,
            r#""quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"}"#,
        );
        assert_ne!(dsv41, dsv4);
        assert_eq!(Shape::from_config(&dsv41).unwrap().expert_bits_released(), 4.25);
        let glm = r#"{"model_type": "glm5_next_text", "hidden_size": 4096, "num_hidden_layers": 4, "num_attention_heads": 64, "n_routed_experts": 288,
            "num_experts_per_tok": 8, "moe_intermediate_size": 2048, "quantization_config": {"quant_method": "fp8"}}"#;
        let g = Shape::from_config(glm).unwrap();
        assert_eq!((g.release_bits, g.expert_bits_released()), (8.0, 8.0));
        // the release's bytes: each part at its bits
        assert!((k.release_bytes() - ((k.embed + k.head + k.dense) * 2.0 + k.routed * 4.25 / 8.0)).abs() < 1.0);
        // hummingbird's expert bits by width: 2.99 at 1,024, 2.92 at 3,584 and 4,096
        assert!((hummingbird_expert_bits(1024) - (0.4 * 3.625 + 0.6 * 2.5625)).abs() < 1e-9);
        assert!((2.91..2.93).contains(&hummingbird_expert_bits(4096)) && (2.91..2.93).contains(&hummingbird_expert_bits(3584)));
        let h100 = Machine::preset("h100").unwrap();
        let dev = &h100.devices[0];
        for (s, rest) in [(&k, 12.04), (&d, 8.0), (&g, 8.0)] {
            let (b, e) = level_bits("hummingbird", s, dev, false).unwrap();
            assert_eq!(b, rest);
            assert!((e - hummingbird_expert_bits(s.expert_width)).abs() < 1e-12);
            assert_eq!(level_bits("penguin", s, dev, false).unwrap().1, s.expert_bits_released().min(12.04));
        }
        // the uniform levels are not offered where they would raise the experts' bits (MXFP4 at 4.25 against kestrel's 6.5)
        assert!(level_bits("kestrel", &k, dev, false).is_none() && level_bits("wren", &d, dev, false).is_none());
        // experts released at hummingbird's bits or fewer: nothing to gain
        let low = Shape { expert_release_bits: 2.5, ..d.clone() };
        assert!(level_bits("hummingbird", &low, dev, false).is_none());
        // the one-GPU route's hummingbird (its row's: the Nemotron-H family's): experts on a latent of 1,024 (a power of two from 128 to 1,024, the kernels') take it,
        // experts on a width of 2,688 (no latent) do not; the same shape on the dynamic route's is the described families' rule
        let nh = Shape { arch: "NemotronHForCausalLM".into(), expert_width: 1024, release_bits: 16.0, expert_release_bits: 0.0, ..d.clone() };
        assert!(crate::support::row(crate::support::Family::NemotronH).hummingbird_one_gpu());
        assert_eq!(level_bits("hummingbird", &nh, dev, true), Some((6.0, 2.9)));
        assert!(level_bits("hummingbird", &Shape { expert_width: 2688, ..nh.clone() }, dev, true).is_none());
        assert_ne!(level_bits("hummingbird", &nh, dev, false), Some((6.0, 2.9)));
    }

    /// A described family at hummingbird on a consumer GPU (GLM-5.3-Flash's shape, 288 experts of 4,096 x 2,048 on 45 layers): its experts in RAM with a cache of the busiest on the GPU where the computer's memory holds
    /// them, the rest on the disk where it does not (the disk's share named), refused where the memory holds less than a token's experts in every layer; the cache's floor a token's experts, not a twentieth of them.
    #[test]
    fn hummingbird_puts_a_described_familys_experts_in_ram_and_on_the_disk() {
        let glm = r#"{"model_type": "glm5_next_text", "hidden_size": 4096, "num_hidden_layers": 45, "num_attention_heads": 64, "n_routed_experts": 288, "num_experts_per_tok": 8,
            "moe_intermediate_size": 2048, "first_k_dense_replace": 3, "vocab_size": 154880, "quantization_config": {"quant_method": "fp8"}}"#;
        let sh = Shape::from_config(glm).unwrap();
        let fam = crate::support::row(crate::support::Family::Glm);
        let ask = Ask { level: Some("hummingbird"), family: Some(fam), ..Default::default() };
        let mut m = Machine::preset("rtx4080s").unwrap();
        let experts = sh.routed * hummingbird_expert_bits(sh.expert_width) / 8.0;
        // memory for all of them: experts in RAM, nothing on the disk
        m.ram_free = (experts * 1.3) as u64 + (8 << 30);
        let p = plan(&sh, &m, ask);
        let c = chosen(&p);
        assert!(matches!(c.placement, Some(Placement::ExpertsInRam { disk: 0, .. })) && c.level == "hummingbird", "{p:?}");
        // half of them: the rest on the disk, and slower
        m.ram_free = (experts * 0.5) as u64;
        let q = plan(&sh, &m, ask);
        let Some(Placement::ExpertsInRam { disk, .. }) = chosen(&q).placement else { panic!("{q:?}") };
        assert!(disk > 0 && (disk as f64) < experts * 0.6 && chosen(&q).tok_s < c.tok_s, "{q:?}");
        assert!(text("GLM-5.3-Flash", &sh, &m, &q).contains("on the disk"));
        // less than a token's experts in every layer: refused
        m.ram_free = (sh.routed_active() * hummingbird_expert_bits(sh.expert_width) / 8.0 * 0.5) as u64 + (4 << 30);
        assert!(plan(&sh, &m, ask).chosen.is_none());
        // the penguin level of the same family keeps its experts on the GPUs (its row has no RAM there)
        m.ram_free = 512 << 30;
        let pg = plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() });
        assert!(!pg.options.iter().any(|o| matches!(o.placement, Some(Placement::ExpertsInRam { .. }))), "{pg:?}");
    }

    /// R12: DeepSeek-V4 at penguin keeps its FP4 experts in RAM with a cache of the busiest on the GPU where the GPU does not hold them all and the computer's memory does; with less memory than its experts it is refused at
    /// penguin (the disk tier is the hummingbird level's) and runs at hummingbird with the rest on the disk.
    #[test]
    fn deepseek_v4_keeps_its_fp4_experts_in_ram_at_penguin() {
        let v4 = r#"{"architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4", "hidden_size": 4096, "num_hidden_layers": 43, "num_attention_heads": 64,
            "n_routed_experts": 256, "num_experts_per_tok": 6, "moe_intermediate_size": 2048, "vocab_size": 129280, "expert_dtype": "fp4", "quantization_config": {"quant_method": "fp8"}}"#;
        let sh = Shape::from_config(v4).unwrap();
        let fam = crate::support::row(crate::support::Family::DeepSeekV4);
        let mut m = Machine::preset("rtx4090").unwrap();
        m.ram_free = 256 << 30;
        let p = plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() });
        assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { disk: 0, .. })), "{p:?}");
        m.ram_free = 96 << 30;
        assert!(plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() }).chosen.is_none());
        let hb = plan(&sh, &m, Ask { level: Some("hummingbird"), family: Some(fam), ..Default::default() });
        assert!(matches!(chosen(&hb).placement, Some(Placement::ExpertsInRam { disk, .. }) if disk > 0), "{hb:?}");
    }

    /// R12: GLM-5.3-Flash's FP8 experts (304 GiB) in the computer's memory at penguin where it has room for them, the rest on a 24 GB GPU; with less memory, penguin is not planned (its hummingbird level is,
    /// with experts on the disk too).
    #[test]
    fn glm_keeps_its_fp8_experts_in_ram_at_penguin() {
        let sh = Shape::from_config(include_str!("../tests/fixtures/glm5_next_config.json")).unwrap();
        let fam = crate::support::row(crate::support::Family::Glm);
        let mut m = Machine::preset("rtx4090").unwrap();
        m.ram_free = 512 << 30;
        let p = plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() });
        assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { disk: 0, .. })), "{p:?}");
        m.ram_free = 128 << 30;
        assert!(plan(&sh, &m, Ask { level: Some("penguin"), family: Some(fam), ..Default::default() }).chosen.is_none());
    }

    /// A config.json that says a number of layers no model has was an allocation of that many entries (a panic, or the process killed for its memory), and is an error.
    #[test]
    fn a_config_with_a_billion_layers_is_an_error() {
        let c = |layers: &str| DENSE_64L.replace("\"num_hidden_layers\": 64", &format!("\"num_hidden_layers\": {layers}"));
        for layers in ["1000000000", "4000000000000000000", "277777777777777777777777777777777777777777777777777"] {
            assert!(Shape::from_config(&c(layers)).unwrap_err().contains("num_hidden_layers"), "{layers}");
        }
        assert_eq!(Shape::from_config(&c("10000")).unwrap().layers, 10_000);
    }

    /// A width no model has is an error naming it (the 12-bit pages' sizes are products of the heads and their widths: one of 1e19 overflowed them).
    #[test]
    fn a_config_with_a_width_no_model_has_is_an_error() {
        for (key, was) in [("hidden_size", "5120"), ("num_attention_heads", "64")] {
            let c = DENSE_64L.replace(&format!("\"{key}\": {was}"), &format!("\"{key}\": 11111111111110308024"));
            assert_ne!(c, DENSE_64L, "{key}");
            assert!(Shape::from_config(&c).unwrap_err().contains(key), "{key}");
        }
        let json = r#"{"architectures": ["Qwen3ForCausalLM"], "hidden_size": 1048576, "num_hidden_layers": 27, "num_attention_heads": 16}"#;
        if let Ok(shape) = Shape::from_config(json) {
            let _ = plan(&shape, &Machine::preset("dgx-spark").unwrap(), Ask::default());
        }
    }

    /// Every family's parser refuses a layer count no model has (each layer is an entry of a list the parser makes: a billion of them was an allocation that took the machine's memory, or a loop of minutes), and a Qwen4x
    /// config whose `full_attention_interval` is 0 (a remainder by it) is read as an interval of 1, as Qwen3.5's is.
    #[test]
    fn every_family_refuses_a_billion_layers() {
        fn with_layers(v: &mut json::Value, layers: u64) {
            if let json::Value::Object(o) = v {
                o.retain(|(k, _)| k != "layer_types" && k != "hybrid_override_pattern");
                for (k, x) in o.iter_mut() {
                    if k == "num_hidden_layers" {
                        *x = json::Value::from(layers);
                    } else {
                        with_layers(x, layers);
                    }
                }
            }
        }
        let big = |text: &str| {
            let mut v = json::parse(text).unwrap();
            with_layers(&mut v, 1_000_000_000);
            json::to_compact(&v)
        };
        let start = std::time::Instant::now();
        let qx = big(&fixture("qwen4x_config.json"));
        assert!(crate::qwen4x::ConfigQx::parse(&qx, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
        let glm = big(&fixture("glm5_next_tiny_config.json"));
        assert!(crate::glm::ConfigGlm::parse(&glm, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
        let q35 = big(&json::to_compact(json::parse(&fixture("qwen35_configs.json")).unwrap().get("Qwen/Qwen3.5-9B").unwrap()));
        assert!(crate::qwen35::Config35::parse(&q35, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
        let dense = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":1024,"num_hidden_layers":1000000000,"num_attention_heads":16,"num_key_value_heads":8,"intermediate_size":3072,"vocab_size":151936,"rms_norm_eps":1e-06,"rope_theta":1000000.0,"max_position_embeddings":40960}"#;
        assert!(crate::weights::Config::parse(dense, "c", None).unwrap_err().to_string().contains("num_hidden_layers"));
        assert!(start.elapsed() < std::time::Duration::from_secs(10), "{:?}", start.elapsed());
        // an interval of 0 in a Qwen4x config without layer_types
        let mut v = json::parse(&fixture("qwen4x_config.json")).unwrap();
        fn no_types(v: &mut json::Value) {
            if let json::Value::Object(o) = v {
                o.retain(|(k, _)| k != "layer_types");
                if let Some(t) = o.iter_mut().find(|(k, _)| k == "text_config") {
                    no_types(&mut t.1);
                    if let json::Value::Object(t) = &mut t.1 {
                        t.retain(|(k, _)| k != "full_attention_interval");
                        t.push(("full_attention_interval".to_string(), json::Value::from(0u64)));
                    }
                }
            }
        }
        no_types(&mut v);
        let _ = crate::qwen4x::ConfigQx::parse(&json::to_compact(&v), "c", None);
    }

    fn chosen(p: &Plan) -> &Candidate {
        p.chosen.as_ref().expect("a plan")
    }

    #[test]
    fn the_shapes_add_up_to_the_models_sizes() {
        // (sizes as the releases give them: the parameter count in the name, or the bf16 matrices gpu/README.md measured)
        let within = |got: f64, want: f64, tol: f64| assert!((got / want - 1.0).abs() < tol, "{got:.3e} vs {want:.3e}");
        within(Shape::from_config(DENSE_64L).unwrap().params(), 32.8e9, 0.04);
        within(qwen35("Qwen/Qwen3.5-9B").params(), 9.0e9, 0.12);
        within(qwen35("Qwen/Qwen3.8-27B").params(), 26.9e9, 0.12);
        let g = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
        within(g.params(), 12.0e9, 0.15);
        assert!(g.kv_sliding > 0.0 && g.window == 1024 && g.kv_full > 0.0);
        let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
        assert!(qx.is_moe() && qx.experts == 512 && qx.topk == 10 && qx.mtp && qx.state > 0.0);
        // (a mixture of experts' active weights: the rest, and its routed experts' top-k share)
        within(qx.routed_active(), qx.routed * qx.topk as f64 / qx.experts as f64, 1e-9);
        // scaled to an index's total, every part keeps its share
        let s = Shape::from_config(DENSE_64L).unwrap();
        let t = s.clone().scaled_to(2.0 * s.params() * 1.1);
        within(t.params(), s.params() * 1.1, 1e-9);
    }

    #[test]
    fn predictions_match_what_was_measured() {
        // tokens/s measured with one user and a short prompt (CHANGELOG; starlings/benchmarks; ibis/README.md)
        let within = |p: &Plan, want: f64, tol: f64| {
            let got = chosen(p).tok_s;
            assert!((got / want - 1.0).abs() < tol, "{got:.1} tok/s, measured {want}");
        };
        let m4080 = Machine::preset("rtx4080s").unwrap();
        let m4090 = Machine::preset("rtx4090").unwrap();
        // Gemma 4 12B at wren (Google's QAT weights, 4.5 bits) on an RTX 4080 SUPER: 82.5
        let g = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
        within(&plan(&g, &m4080, Ask { level: Some("wren"), ..Default::default() }), 82.5, 0.25);
        // Qwen3.8-27B at linnet on an RTX 4090: 46.0 (the model has a draft head; the measurement ran without drafting)
        let mut q = qwen35("Qwen/Qwen3.8-27B");
        q.mtp = false;
        within(&plan(&q, &m4090, Ask { level: Some("linnet"), ..Default::default() }), 46.0, 0.25);
        // Qwen3.8-Flash-Next at hummingbird on an RTX 4080 SUPER with 64 GB of RAM, experts in RAM, drafting: 91 (precise mode)
        let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
        let p = plan(&qx, &m4080, Ask { level: Some("hummingbird"), ..Default::default() });
        assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { .. })), "{p:?}");
        within(&p, 91.0, 0.30);
        // (the large dense shape lossless on an RTX A6000, the tiered layout there: its weights read at the class's lossless share and its keys and values at
        // theirs, and its floor; a release's own measurement on this class is a benchmark's, phase 3)
        let (big, a6000) = (Shape::from_config(DENSE_64L).unwrap(), Machine::preset("a6000").unwrap());
        let (c, d) = (chosen(&plan(&big, &a6000, Ask::default())).clone(), &a6000.devices[0]);
        let (bits, ebits) = level_bits("penguin", &big, d, false).unwrap();
        let (w, kv) = reads_of(&big, bits, ebits, POSITIONS, 1.0);
        let want = 1.0 / ((w * d.consts.wl + kv * d.consts.kv) / d.rate() + d.consts.floor_s(big.layers as f64, big.hidden as f64, 1.0, 0.0));
        assert!(c.level == "penguin" && (c.prior / want - 1.0).abs() < 1e-9, "{} at {}: {} against {want}", c.level, c.bits, c.prior);
    }

    /// P2c: decode and prefill predicted from the rates of an RTX 4080 SUPER (the preset's stream is the one `glyd-engine rates` measured there, 697 GB/s) against
    /// what `glyd-engine bench --loads 1k:1 --no-draft` measured on one (2026-11-23, three runs each, the median): gemma-4-12B at wren 86.2 tokens/s and kestrel 63.3,
    /// prompts of 936 tokens at 3,570 and 3,580; Qwen3.5-0.8B at kestrel 561.9 and wren 657.9, prompts of 1,002 tokens at 27,073 and 27,372. Each within the fit's own error (below), with
    /// the shapes `fit` reads (the checkpoints' own headers) and the family's path (Qwen3.5's does not draft with its head); the measurement in the band.
    /// FITTED, IN-SAMPLE: `EFF_LOSSY`, `LAYER_S`, `PROMPT_EFF` and `PROMPT_LAYER_S` were set from these very runs, so this pins the constants (`FIT_DECODE`,
    /// `FIT_PREFILL`: a little over the fit's own error on them) and is no evidence that they predict other runs. The held-out measurement (other levels, 4k and
    /// 8k positions, other prompt lengths, each predicted before it is measured) is scripts/planner_heldout_check.sh on the 4080 SUPER, not run yet: the 15% the
    /// planner states for a prediction is that run's to hold.
    /// The fits' own errors on the runs they were fitted on, each a little over the largest: the 4080 SUPER's four runs are within 0.6% (decode) and 0.7%
    /// (prompts) of their figures, the A100's eight within 9.5% (seven of them within 4.7%). A change to a constant that moves a fitted point past these is seen.
    const FIT_DECODE: f64 = 0.02;
    const FIT_PREFILL: f64 = 0.02;
    const FIT_A100: f64 = 0.11;

    #[test]
    fn the_fit_on_the_4080_supers_runs_is_pinned() {
        let gemma: serde_json::Value = serde_json::from_str(&fixture("headers/gemma-4-12B-it.json")).unwrap();
        let groups: Vec<crate::sizes::Group> = gemma["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| crate::sizes::Group {
                mask: g["mask"].as_str().unwrap().to_string(),
                dtype: g["dtype"].as_str().unwrap().to_string(),
                shape: g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect(),
                bytes: g["bytes"].as_u64().unwrap(),
                layers: g["layers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                experts: g["experts"].as_u64().unwrap() as usize,
            })
            .collect();
        let gemma_text = gemma["config"].as_str().unwrap().to_string();
        let gemma_sh = Shape::from_config(&gemma_text).unwrap().with_table(&crate::sizes::Table::expand(&groups));
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let q08_text = json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap());
        let q08_sh = Shape::from_config(&q08_text)
            .unwrap()
            .with_table(&table_of(json::parse(&fixture("qwen35_tensors.json")).unwrap().get("Qwen/Qwen3.5-0.8B").unwrap()));
        let m = Machine::preset("rtx4080s").unwrap();
        assert!((m.devices[0].rate() / GB - 697.35).abs() < 0.5, "the preset's stream is the one measured");
        for (sh, text, level, decode, prefill) in [
            (&gemma_sh, &gemma_text, "wren", 86.2, 3570.3),
            (&gemma_sh, &gemma_text, "kestrel", 63.3, 3579.7),
            (&q08_sh, &q08_text, "kestrel", 561.9, 27073.4),
            (&q08_sh, &q08_text, "wren", 657.9, 27372.1),
        ] {
            let fam = crate::support::row(crate::support::family(text, "m").unwrap());
            let c = chosen(&plan(sh, &m, Ask { level: Some(level), family: Some(fam), ..Default::default() })).clone();
            let p = c.prefill.unwrap();
            eprintln!(
                "{level}: decode {:.1} against {decode} ({:+.1}%), prefill {p:.0} against {prefill} ({:+.1}%)",
                c.tok_s,
                100.0 * (c.tok_s / decode - 1.0),
                100.0 * (p / prefill - 1.0)
            );
            assert!((c.tok_s / decode - 1.0).abs() < FIT_DECODE, "{level}: {:.1} tokens/s predicted, {decode} measured", c.tok_s);
            assert!(c.range.0 <= decode && decode <= c.range.1, "{level}: {decode} outside {:?}", c.range);
            assert!((p / prefill - 1.0).abs() < FIT_PREFILL, "{level}: prefill {p:.0} predicted, {prefill} measured");
        }
        // (a GPU whose tensor rate the planner does not know has no prefill prediction)
        let mut odd = m.clone();
        odd.devices[0].tflops = 0.0;
        assert!(chosen(&plan(&gemma_sh, &odd, Ask { level: Some("wren"), ..Default::default() })).prefill.is_none());
    }

    /// `one_gpu_plan` in the layout the run loaded: at penguin the 12-bit one but on Ada (`best_layout`, as the A100 and the A10 loaded it).
    fn loaded(kind: Kind, level: &'static str, cc: [i32; 2]) -> LoadPlan {
        let mut p = one_gpu_plan(kind, level);
        if level == "penguin" && !crate::weights::smallest_is_fastest((cc[0], cc[1])) {
            p.layout = crate::weights::Layout::Twelve;
        }
        p
    }

    /// A plan of `level` with every weight on one GPU, as the calibration records describe one (`features` reads its kind, level and placement alone).
    fn one_gpu_plan(kind: Kind, level: &'static str) -> LoadPlan {
        LoadPlan {
            kind,
            family: "",
            level,
            layout: crate::levels::layout_of(level).unwrap_or(crate::weights::Layout::Tiered),
            context: 32768,
            users: 1,
            chunk: 2048,
            weights: 0,
            bf16: 0,
            kv: 0,
            kv12: false,
            work: 0,
            draft: 0,
            reserve: 0,
            free: 0,
            gpu: String::new(),
            experts: None,
            spread: None,
        }
    }

    /// #577: the plan counts what each load mode leaves in the computer's memory: the host tier's pinned experts and dense layers are locked in every mode, the
    /// mapped tables only under lock; the GPU's weights stay in the page cache unless they are read past it (direct, and auto where the plan has a host tier).
    #[test]
    fn the_plan_counts_locked_bytes_and_the_page_cache_by_load_mode() {
        use crate::load_mode::{choose, Mode};
        let mut p = one_gpu_plan(Kind::Dynamic, "penguin");
        p.weights = 100 << 30;
        p.spread = Some(Spread {
            cuts: vec![],
            devices: vec![0],
            across: false,
            coded: false,
            twelve: false,
            places: vec![8],
            experts_per_layer: 64,
            host_bytes: 60 << 30,
            host_per_stage: vec![60 << 30],
            gpu_bytes: 40 << 30,
            dense: 2,
            dense_bytes: 4 << 30,
            tables: 6 << 30,
            stage_bytes: Vec::new(),
        });
        assert_eq!(p.host_tier(), 70 << 30);
        // (#569: where --kv-host-memory asks for the host tier of KV pages, `fit` counts it after these 70 GiB: 8 GiB of 128 free, the 70 and the tier held in all;
        // of 80 free, what the weights leave less the margin, 4 GiB)
        assert_eq!(kv_host_of(8 << 30, 128 << 30, Some(&p)), (8 << 30, 78 << 30));
        assert_eq!(kv_host_of(8 << 30, 80 << 30, Some(&p)), (4 << 30, 74 << 30));
        let at = |m| {
            let l = p.host_load(choose(m, p.host_tier()));
            (l.pinned >> 30, l.locked >> 30, l.page_cache >> 30)
        };
        // (the GPU's weights as read: 100 GiB less the 70 of the host tier)
        assert_eq!(at(Mode::Mmap), (64, 64, 36));
        assert_eq!(at(Mode::Lock), (64, 70, 30));
        assert_eq!(at(Mode::Direct), (64, 64, 6));
        assert_eq!(at(Mode::Auto), at(Mode::Direct), "auto reads past the cache where the plan has a host tier");
        // a model wholly on the GPU: auto keeps the page cache (a reload reads from memory), and nothing is locked
        let mut gpu = one_gpu_plan(Kind::Qwen3, "linnet");
        gpu.weights = 8 << 30;
        let l = gpu.host_load(choose(Mode::Auto, gpu.host_tier()));
        assert_eq!((l.pinned, l.locked, l.page_cache, l.choice.uncached), (0, 0, 8 << 30, false));
        assert!(l.text().contains("read through the page cache") && l.text().contains("8.0 GiB left in the page cache"), "{}", l.text());
        assert_eq!(l.json(None)["page_cache_bytes"].as_u64(), Some(8 << 30));
    }

    /// A recorded header's compact table of tensors (tests/fixtures/headers).
    fn header_groups(v: &serde_json::Value) -> Vec<crate::sizes::Group> {
        v["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| crate::sizes::Group {
                mask: g["mask"].as_str().unwrap().to_string(),
                dtype: g["dtype"].as_str().unwrap().to_string(),
                shape: g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect(),
                bytes: g["bytes"].as_u64().unwrap(),
                layers: g["layers"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
                experts: g["experts"].as_u64().unwrap() as usize,
            })
            .collect()
    }

    /// The header-table shapes of gemma-4-12B and Qwen3.5-0.8B (the checkpoints' own, as `fit` reads them).
    fn measured_shapes() -> (Shape, Shape) {
        let gemma: serde_json::Value = serde_json::from_str(&fixture("headers/gemma-4-12B-it.json")).unwrap();
        let gemma_sh = Shape::from_config(gemma["config"].as_str().unwrap()).unwrap().with_table(&crate::sizes::Table::expand(&header_groups(&gemma)));
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let q08_sh = Shape::from_config(&json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap()))
            .unwrap()
            .with_table(&table_of(json::parse(&fixture("qwen35_tensors.json")).unwrap().get("Qwen/Qwen3.5-0.8B").unwrap()));
        (gemma_sh, q08_sh)
    }

    /// granite-4.2-3b's shape from its recorded header (the release's own table of tensors, as `fit` reads it).
    fn granite_shape() -> Shape {
        let h: serde_json::Value = serde_json::from_str(&fixture("headers/granite-4.2-3b.json")).unwrap();
        Shape::from_config(h["config"].as_str().unwrap()).unwrap().with_table(&crate::sizes::Table::expand(&header_groups(&h)))
    }

    /// A release's shape from its recorded header (tests/fixtures/headers: its config and its own table of tensors, as `fit` reads them).
    fn header_shape(name: &str) -> Shape {
        let h: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{name}.json"))).unwrap();
        Shape::from_config(h["config"].as_str().unwrap()).unwrap().with_table(&crate::sizes::Table::expand(&header_groups(&h)))
    }

    /// The plancheck runs of 2026-12-05 on the RTX 4080 SUPER of the two releases with experts that fit it (one user, 8,192 tokens of context, the median of
    /// 3, 128 made; 683.14 GB/s measured there): Granite Swash 3B (28 layers of 48 experts, 4 a token, beside a shared expert; 1,280 wide) at its four
    /// levels and Mellum 2.1 12B (28 layers of 64 experts, 8 a token; 2,304 wide) at its three lossy ones (penguin does not fit the card), each at 1k and
    /// at 85% of the context: the model, the level, the prompt's tokens, the tokens a second made.
    const MOE_RUNS: [(&str, &str, f64, f64); 14] = [
        (SWASH, "penguin", 984.0, 343.921763),
        (SWASH, "penguin", 6798.0, 326.287621),
        (SWASH, "kestrel", 984.0, 451.293993),
        (SWASH, "kestrel", 6798.0, 416.136082),
        (SWASH, "linnet", 984.0, 467.125782),
        (SWASH, "linnet", 6798.0, 429.378087),
        (SWASH, "wren", 984.0, 486.383873),
        (SWASH, "wren", 6798.0, 445.550109),
        (MELLUM, "kestrel", 932.0, 257.824869),
        (MELLUM, "kestrel", 6381.0, 247.241179),
        (MELLUM, "linnet", 932.0, 286.271705),
        (MELLUM, "linnet", 6381.0, 273.131111),
        (MELLUM, "wren", 932.0, 321.349381),
        (MELLUM, "wren", 6381.0, 301.374563),
    ];
    const SWASH: &str = "ibm-granite/granite-swash-3b-a600m";
    const MELLUM: &str = "JetBrains/Mellum2.1-12B-A2.5B-Instruct";
    /// The rate the RTX 4080 SUPER's probe measured at `MOE_RUNS`.
    const MOE_RUNS_GBS: f64 = 683.14;

    /// Granite Swash 3B ran 21 to 27% under what `fit` said at every level (2026-12-05: 452 tokens a second said at penguin, 344 made), and Mellum
    /// 2.1 12B 5 to 8% under: the step's time had no term for a layer of experts, and no calibration record is of one. With `MOE_LAYER_S` a
    /// layer of experts on the GPU, every one of the fourteen plancheck runs of the two (`MOE_RUNS`) is within the range a plan with experts on the
    /// GPU now has (`MOE_SPREAD` at the least), where before it eight of Swash's were outside the class's band; the ten at lossy levels are within 8%
    /// either way. The figure is between the two releases' own (Swash's lossy runs alone are closed by 17 to 18 us a layer, Mellum's by 6 to 8), so
    /// this pins it and the range, and is no evidence of a third release. The figures of the dense models' runs do not move: no record has a layer
    /// of experts, so the class's fit is as it was. A plan whose experts are in the computer's memory has no such term (its own, `SYNC_PER_MOE_LAYER`).
    #[test]
    fn the_experts_term_and_its_range_hold_the_two_releases_that_ran() {
        let records = records_of(CALIBRATION);
        assert!(records.iter().all(|r| r["features"]["moe_layers"] == 0), "no shipped record is of a mixture of experts");
        let (swash, mellum) = (header_shape("granite-swash-3b-a600m"), header_shape("Mellum2.1-12B-A2.5B-Instruct"));
        assert_eq!((swash.moe_layers, swash.experts, swash.topk, mellum.moe_layers, mellum.experts, mellum.topk), (28, 48, 4, 28, 64, 8));
        let m = Machine::preset("rtx4080s").unwrap();
        let now = prior_from(&records, "sm89").consts;
        assert_eq!(now.moe_s, MOE_LAYER_S, "no record moves the figure");
        let before = Consts { moe_s: 0.0, ..now };
        // (a run's step from a class's figures: the plan's features at its positions, the rate the machine measured)
        let at = |c: Consts, model: &str, level: &'static str, prompt: f64| -> f64 {
            let sh = if model == SWASH { &swash } else { &mellum };
            let r = serde_json::json!({"stream_gbs": MOE_RUNS_GBS, "users": 1, "measured": {"decode": 1.0},
                "features": features(sh, &m, 0, &loaded(Kind::Qwen3, level, [8, 9]), prompt + 64.0, 1)});
            1.0 / c.decode_s(&rows_of(&[&r]).0[0].0)
        };
        let (mut lo, mut hi) = (f64::MAX, 0f64);
        for (model, level, prompt, made) in MOE_RUNS {
            let (was, is) = (at(before, model, level, prompt), at(now, model, level, prompt));
            eprintln!(
                "{model} {level} at {prompt}: {was:.1} before ({:+.1}%), {is:.1} now ({:+.1}%), {made:.1} made",
                100.0 * (was / made - 1.0),
                100.0 * (is / made - 1.0)
            );
            // (before: Swash said 27 to 38% faster than it ran, Mellum 5 to 9%)
            assert_eq!(model == SWASH, was / made > 1.2, "{model} {level} {prompt}: {was} against {made}");
            assert!(was / made > 1.04 && was / made < 1.4, "{model} {level} {prompt}: {was} against {made}");
            assert!(made / is >= MOE_SPREAD[0] && made / is <= MOE_SPREAD[1], "{model} {level} {prompt}: {made} made of {is}, outside the range");
            assert!(level == "penguin" || (is / made - 1.0).abs() < 0.08, "{model} {level} {prompt}: {is} against {made}");
            (lo, hi) = (lo.min(made / is), hi.max(made / is));
        }
        assert!(lo < MOE_SPREAD[0] + 0.02 && hi > MOE_SPREAD[1] - 0.02, "the range is the runs': {lo:.3} to {hi:.3}");
        // (what `fit` gives: the figure in the plan's speed, and the range at least the runs')
        for (sh, family) in [(&swash, "granitemoe_swa"), (&mellum, "mellum")] {
            let _ = family;
            let c = chosen(&plan(sh, &m, Ask { level: Some("kestrel"), ..Default::default() })).clone();
            assert!(matches!(c.placement, Some(Placement::Gpu(_))), "{:?}", c.placement);
            assert!(
                c.range.0 <= c.prior * MOE_SPREAD[0] && c.range.1 >= c.prior * MOE_SPREAD[1] && c.basis.contains("a mixture of experts"),
                "{:?} {}",
                c.range,
                c.basis
            );
            let d = &m.devices[0];
            let (bits, ebits) = level_bits("kestrel", sh, d, false).unwrap();
            let (w, kv) = reads_of(sh, bits, ebits, POSITIONS, 1.0);
            let want = 1.0 / ((w * d.consts.w + kv * d.consts.kv) / d.rate() + d.consts.floor_s(28.0, sh.hidden as f64, 1.0, 0.0) + 28.0 * MOE_LAYER_S);
            assert!((c.prior / want - 1.0).abs() < 1e-9, "{} against {want}", c.prior);
        }
        // (a dense model's plan has the class's band and nothing of experts)
        let (g, _) = measured_shapes();
        let c = chosen(&plan(&g, &m, Ask { level: Some("wren"), ..Default::default() })).clone();
        assert!(!c.basis.contains("experts") && c.range == (c.prior * m.devices[0].band()[0], c.prior * m.devices[0].band()[2]));
    }

    /// The shipped calibration records (calibration/records.jsonl), with the features the planner reads of them: the RTX 4080 SUPER's runs (two of
    /// 2026-11-23, bench --loads 1k:1 --no-draft, the median of 3; prompts of 936 and 1,002 tokens, 128 made) and the A100 SXM4 40GB's runs at 63bdcdcb
    /// (2026-11-24, bench's gate suite with GLYD_KV=bf16, the median of 3, 128 made: one user and eight on short prompts, one at 1k and 4k; the
    /// prompts of the short loads too short to time a prompt, so their prompt rates are not kept; the rate the A100's probe measured), and the A10's
    /// plancheck runs (15: 8 users, Qwen3.5-0.8B kestrel, gemma-4-12B wren and linnet at 1k, 4k, 8k, 1k for eight and 85% of the context). Only
    /// releases of the last six months: the runs of older releases measured beside them are not kept. `GLYD_WRITE_CALIB=1` writes the file anew; the other machines'
    /// `plancheck` records are added to it. And the RTX 4080 SUPER's plancheck runs of granite-4.2-3b at penguin (2026-12-04: 997 and 6,811 prompt
    /// tokens, one user, 128 made), the first runs of a lossless level among the records. Their decode alone: their prompt rates (11,038 tokens a
    /// second at 997 tokens and 9,908 at 6,811, where the class's figures say 9,061) are not kept, because the three prompt figures cannot hold this
    /// shape and gemma-4-12B's at once (fitted with them, gemma-4-12B's fitted prompt rate is 16% over its run's): the prompt model's error on this
    /// shape is stated in the benchmark's record and left to a change of that model. The same day's runs at kestrel, linnet and wren, which the
    /// figures already predicted within 2.3%, are not records either (six more runs of one model would narrow the class's band, the error of one record
    /// predicted from the others, to that model's own): `the_lossless_layout_reads_at_its_measured_share_on_ada` holds them.
    #[test]
    fn the_shipped_records_are_the_measured_runs() {
        let (gemma_sh, q08_sh) = measured_shapes();
        let granite_sh = granite_shape();
        let mut lines = String::new();
        let (g, q, gr) = ("google/gemma-4-12B-it", "Qwen/Qwen3.5-0.8B", "ibm-granite/granite-4.2-3b");
        type Run<'a> = (&'a str, &'a Shape, Kind, &'static str, &'a str, f64, usize, f64, Option<f64>);
        let a100: Vec<Run> = vec![
            (g, &gemma_sh, Kind::Gemma4, "wren", "short:1", 38.0, 1, 86.972518, None),
            (g, &gemma_sh, Kind::Gemma4, "wren", "short:8", 37.5, 8, 48.504754, None),
            (g, &gemma_sh, Kind::Gemma4, "wren", "1k:1", 935.0, 1, 84.771883, Some(5070.099763)),
            (g, &gemma_sh, Kind::Gemma4, "wren", "4k:1", 3753.0, 1, 83.624592, Some(4436.882222)),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "short:1", 37.0, 1, 454.88434, None),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "short:8", 36.0, 8, 189.34745, None),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:1", 1005.0, 1, 451.127571, Some(20317.583028)),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "4k:1", 4012.0, 1, 439.503543, Some(19963.700121)),
        ];
        let a10: Vec<Run> = vec![
            (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:1", 995.0, 1, 399.443361, Some(17034.02874)),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "4k:1", 4010.0, 1, 385.092413, Some(17844.658907)),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "8k:1", 8005.0, 1, 369.578705, Some(16368.974123)),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:8", 994.5, 8, 152.281159, Some(17351.977334)),
            (q, &q08_sh, Kind::Qwen35, "kestrel", "27852t:1", 27220.0, 1, 300.336779, Some(11598.584925)),
            (g, &gemma_sh, Kind::Gemma4, "wren", "1k:1", 935.0, 1, 57.028112, Some(2178.736128)),
            (g, &gemma_sh, Kind::Gemma4, "wren", "4k:1", 3754.0, 1, 56.254122, Some(2060.675388)),
            (g, &gemma_sh, Kind::Gemma4, "wren", "8k:1", 7511.0, 1, 55.140277, Some(1878.440661)),
            (g, &gemma_sh, Kind::Gemma4, "wren", "1k:8", 935.0, 8, 23.383665, Some(2096.645192)),
            (g, &gemma_sh, Kind::Gemma4, "wren", "27852t:1", 25548.0, 1, 51.465418, Some(1334.308805)),
            (g, &gemma_sh, Kind::Gemma4, "linnet", "1k:1", 935.0, 1, 50.202928, Some(2182.203677)),
            (g, &gemma_sh, Kind::Gemma4, "linnet", "4k:1", 3754.0, 1, 49.525424, Some(2055.072626)),
            (g, &gemma_sh, Kind::Gemma4, "linnet", "8k:1", 7511.0, 1, 48.866016, Some(1883.56461)),
            (g, &gemma_sh, Kind::Gemma4, "linnet", "1k:8", 935.0, 8, 22.060678, Some(2095.481739)),
            (g, &gemma_sh, Kind::Gemma4, "linnet", "27852t:1", 25548.0, 1, 46.112267, Some(1340.026958)),
        ];
        for (at, gpu, preset, class, cc, sms, stream, ram, tflops, source, runs) in [
            (
                "2026-11-23",
                "NVIDIA GeForce RTX 4080 SUPER",
                "rtx4080s",
                "sm89",
                [8, 9],
                80,
                697.35,
                73.91,
                104.5,
                "glyd-pc: bench --loads 1k:1 --no-draft, the median of 3",
                vec![
                    (g, &gemma_sh, Kind::Gemma4, "wren", "1k:1", 936.0, 1usize, 86.167488, Some(3570.250176)),
                    (g, &gemma_sh, Kind::Gemma4, "kestrel", "1k:1", 936.0, 1, 63.290554, Some(3579.659425)),
                    (q, &q08_sh, Kind::Qwen35, "kestrel", "1k:1", 1002.0, 1, 561.9, Some(27073.4)),
                    (q, &q08_sh, Kind::Qwen35, "wren", "1k:1", 1002.0, 1, 657.9, Some(27372.1)),
                ],
            ),
            (
                "2026-12-04",
                "NVIDIA GeForce RTX 4080 SUPER",
                "rtx4080s",
                "sm89",
                [8, 9],
                80,
                682.95,
                52.3,
                104.5,
                "glyd-pc: plancheck --users 1 --ctx 8192 (1k and 85% of the context), the median of 3; decode alone",
                vec![
                    (gr, &granite_sh, Kind::Qwen3, "penguin", "1k:1", 997.0, 1, 122.724912, None),
                    (gr, &granite_sh, Kind::Qwen3, "penguin", "6963t:1", 6811.0, 1, 109.601103, None),
                ],
            ),
            (
                "2026-11-24",
                "NVIDIA A100-SXM4-40GB",
                "a100-80g",
                "sm80",
                [8, 0],
                108,
                1274.41,
                61.49,
                312.0,
                "Lambda A100 SXM4 40GB: bench at 63bdcdcb, gate suite, GLYD_KV=bf16, the median of 3",
                a100,
            ),
            (
                "2026-11-24",
                "NVIDIA A10",
                "a6000",
                "sm86",
                [8, 6],
                72,
                518.53,
                116.68,
                125.0,
                "Lambda A10: plancheck at 87023bbc, 8 users, the median of 3",
                a10,
            ),
        ] {
            let m = Machine::preset(preset).unwrap();
            for (model, sh, kind, level, load, prompt, users, decode, prefill) in runs {
                let positions = prompt + 64.0;
                let r = serde_json::json!({
                    "schema": CALIB_SCHEMA, "at": at, "source": source, "gpu": gpu, "cc": cc, "class": class, "driver": null, "sms": sms,
                    "stream_gbs": stream, "measured_rate": true, "ram_gbs": ram, "tflops": tflops, "model": model, "level": level, "load": load, "users": users,
                    "positions": positions, "features": features(sh, &m, 0, &loaded(kind, level, cc), positions, users),
                    "made": 128, "predicted": null, "measured": {"decode": decode, "prefill": prefill, "prompt_tokens": prompt},
                });
                lines += &format!("{r}\n");
            }
        }
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("calibration/records.jsonl");
        if std::env::var_os("GLYD_WRITE_CALIB").is_some() {
            std::fs::write(&file, &lines).unwrap();
            return;
        }
        let shipped = records_of(CALIBRATION);
        for r in &records_of(&lines) {
            assert!(shipped.contains(r), "{r}");
        }
    }

    /// The share a record's features say its weights were read at.
    fn read_in(f: &serde_json::Value) -> Read {
        match (f["lossless"] == true, f["twelve"] == true) {
            (true, true) => Read::Twelve,
            (true, false) => Read::Tiered,
            _ => Read::Packs,
        }
    }

    /// Records of a class made at figures `c` from the features of real plans (gemma-4-12B, Qwen3.5-0.8B and 9B at two lossy levels and lossless, 1k and 8k
    /// positions, one and eight users): what `fit_consts` reads.
    fn records_at(class: &str, c: Consts) -> Vec<serde_json::Value> {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let shapes = [
            Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap(),
            Shape::from_config(&json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap())).unwrap(),
            Shape::from_config(&json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap())).unwrap(),
        ];
        let m = Machine::preset("rtx4080s").unwrap();
        let (stream, tflops) = (700.0, 100.0);
        let mut out = Vec::new();
        for sh in &shapes {
            for (level, users, positions) in [("wren", 1, 1088.0), ("kestrel", 1, 8256.0), ("wren", 8, 1088.0), ("kestrel", 1, 1088.0), ("penguin", 1, 1088.0)]
            {
                let f = features(sh, &m, 0, &one_gpu_plan(Kind::Qwen35, level), positions, users);
                let x = |k: &str| f[k].as_f64().unwrap();
                let decode =
                    1.0 / c.step_s(stream * GB, x("weight_bytes"), x("kv_bytes"), x("layers"), x("hidden"), read_in(&f), users as f64, x("moe_layers"));
                let prefill = 1.0 / c.token_s(x("prompt_flops"), x("layers"), x("attn_bytes"), stream * GB);
                out.push(serde_json::json!({"schema": CALIB_SCHEMA, "class": class, "stream_gbs": stream, "tflops": tflops, "users": users, "features": f,
                    "measured": {"decode": decode, "prefill": prefill}}));
            }
        }
        out
    }

    /// A class with records of its own is a fitted point: its figures are fitted on them (each of its runs predicted within 5%, the fit held a little toward the
    /// others'), its band what each run came to
    /// against the figures fitted without it. A class with none takes the other classes' fit, its band how each class with records fared predicted from the others
    /// (leave-one-class-out): here two classes made at figures 40% apart, so it is wide. No records at all: the defaults and `SPREAD`.
    #[test]
    fn a_class_is_its_own_records_fit_and_an_unseen_one_the_others_with_their_error() {
        let a =
            Consts { w: 1.0, wl: 1.4, kv: 1.5, layer_s: 35e-6, width_s: 0.0, row_s: 20e-6, w12: 1.0, moe_s: 0.0, f: 0.008, prompt_layer_s: 1.1e-6, attn: 0.0 };
        let b =
            Consts { w: 1.6, wl: 1.1, kv: 6.0, layer_s: 60e-6, width_s: 8e-9, row_s: 50e-6, w12: 1.0, moe_s: 0.0, f: 0.02, prompt_layer_s: 2e-6, attn: 3.0 };
        let mut records = records_at("smA", a);
        records.extend(records_at("smB", b));
        let rows = |k: &str| records.iter().filter(|r| r["class"] == k).collect::<Vec<_>>();
        for (k, truth) in [("smA", a), ("smB", b)] {
            let p = prior_from(&records, k);
            assert_eq!((p.source, p.records), (Source::Own, 15), "{k}");
            for r in rows(k) {
                let f = |n: &str| r["features"][n].as_f64().unwrap();
                let (read, users) = (read_in(&r["features"]), r["users"].as_f64().unwrap());
                let (want, got) = (
                    truth.step_s(700e9, f("weight_bytes"), f("kv_bytes"), f("layers"), f("hidden"), read, users, f("moe_layers")),
                    p.consts.step_s(700e9, f("weight_bytes"), f("kv_bytes"), f("layers"), f("hidden"), read, users, f("moe_layers")),
                );
                assert!((got / want - 1.0).abs() < 0.05, "{k}: {got} against {want}");
                let (want, got) = (
                    truth.token_s(f("prompt_flops"), f("layers"), f("attn_bytes"), 700e9),
                    p.consts.token_s(f("prompt_flops"), f("layers"), f("attn_bytes"), 700e9),
                );
                assert!((got / want - 1.0).abs() < 0.05, "{k} prompt: {got} against {want}");
            }
            assert!(p.band[0] < 1.05 && p.band[2] > 0.95 && p.band[2] / p.band[0] < 1.3, "{k}: {:?}", p.band);
        }
        let unseen = prior_from(&records, "smC");
        assert_eq!((unseen.source, unseen.records), (Source::Others, 30));
        assert!(unseen.band[2] / unseen.band[0] > 1.5, "the other classes disagree: {:?}", unseen.band);
        let none = prior_from(&[], "smA");
        assert_eq!((none.source, none.consts, none.band), (Source::Default, DEFAULT_CONSTS, SPREAD));
        // the score: each class from the other's figures (far off) and from its own less the one predicted (close: within 12%, a run of eight rows predicted
        // from the two other models' at 10.2%)
        for (k, dec, pre, loo) in score_classes(&records) {
            assert!(dec.iter().any(|e| e.abs() > 0.2) && pre.iter().any(|e| e.abs() > 0.2), "{k}: {dec:?}");
            assert!(loo.iter().all(|e| e.abs() < 0.12), "{k}: {loo:?}");
        }
        // (the shipped records: the 4080 SUPER and the A100 are fitted points, a class with no record the others' fit)
        assert_eq!(prior_for((8, 9)).source, Source::Own);
        assert_eq!(prior_for((8, 0)).source, Source::Own);
        assert_eq!(prior_for((9, 0)).source, Source::Others);
        assert_eq!(Machine::preset("h100").unwrap().devices[0].prior, prior_for((9, 0)));
    }

    /// The lossless layout's share of the rate on Ada is measured, not the default. Until granite-4.2-3b's runs (2026-12-04) no shipped record was of a
    /// lossless level, so every class's share for the tiered layout was the packs' over `EFF_LOSSLESS` (0.72), and `fit` said 94 tokens a second (85 to
    /// 104) for that release at penguin on an RTX 4080 SUPER where its runs made 126.1 to 126.3 at prompts of 5 to 17 tokens and 120.8 to 121.0 at 1,742
    /// (benchmarks/gpu/rtx4080s-granite-4.2-3b-2026-12-04), while the three lossy levels were inside their ranges: the tiered layout reads at the packs'
    /// share there. With the release's two plancheck runs at penguin among the records, the class's figures predict those runs, the record's own two
    /// speeds, and the lossy levels' runs of the same day as before.
    #[test]
    fn the_lossless_layout_reads_at_its_measured_share_on_ada() {
        let records = records_of(CALIBRATION);
        let granite = |r: &serde_json::Value| r["model"] == "ibm-granite/granite-4.2-3b";
        let before: Vec<serde_json::Value> = records.iter().filter(|r| !granite(r)).cloned().collect();
        assert!(before.iter().all(|r| r["features"]["lossless"] == false), "the records before it had no lossless run");
        let (old, new) = (prior_from(&before, "sm89").consts, prior_from(&records, "sm89").consts);
        assert!((old.wl / old.w - 1.0 / EFF_LOSSLESS).abs() < 1e-9, "the tiered layout's share was the default's: {old:?}");
        let (sh, m) = (granite_shape(), Machine::preset("rtx4080s").unwrap());
        // (a run's tokens a second from a class's figures: the plan's features at its positions, the rate the machine measured)
        let at = |c: Consts, level: &'static str, positions: f64, gbs: f64| -> f64 {
            let r = serde_json::json!({"stream_gbs": gbs, "users": 1, "features": features(&sh, &m, 0, &loaded(Kind::Qwen3, level, [8, 9]), positions, 1),
                "measured": {"decode": 1.0}});
            1.0 / c.decode_s(&rows_of(&[&r]).0[0].0)
        };
        // the record's own runs at penguin (680 GB/s measured there): 94 was said; 126.1 to 126.3 and 120.8 to 121.0 were made
        let said = at(old, "penguin", 1000.0, 680.0);
        assert!((said - 94.0).abs() < 2.0, "the figures before predict what fit said: {said}");
        for (positions, made) in [(5.0 + 64.0, 126.2), (1742.0 + 64.0, 120.9)] {
            let p = at(new, "penguin", positions, 680.0);
            eprintln!("penguin at {positions} positions: {p:.1} predicted, {made} made ({:+.1}%)", 100.0 * (p / made - 1.0));
            assert!((p / made - 1.0).abs() < 0.05, "{p} against {made}");
        }
        // the plancheck runs of the four levels (683 GB/s; tokens a second at 997 and at 6,811 prompt tokens): each within 5% (penguin's within
        // 0.4%, the lossy levels' within 1.9%); before, the lossy levels' within 2.3% and penguin's 21% and 23% under
        for (level, made) in [
            ("penguin", [122.724912, 109.601103]),
            ("kestrel", [182.378903, 154.317286]),
            ("linnet", [205.509755, 170.830785]),
            ("wren", [234.328178, 190.831994]),
        ] {
            for (positions, made) in [997.0 + 64.0, 6811.0 + 64.0].into_iter().zip(made) {
                let (was, is) = (at(old, level, positions, 682.95), at(new, level, positions, 682.95));
                eprintln!("{level} at {positions}: {was:.1} before, {is:.1} now, {made:.1} made ({:+.1}%)", 100.0 * (is / made - 1.0));
                assert!((is / made - 1.0).abs() < 0.05, "{level} {positions}: {is} against {made}");
                assert_eq!(level == "penguin", (was / made - 1.0).abs() > 0.15, "{level} {positions}: {was} against {made}");
                assert!(level == "penguin" || (was / made - 1.0).abs() < 0.03, "{level} {positions}: {was} against {made}");
            }
        }
        // (the two penguin runs are the records)
        let kept: Vec<f64> = records.iter().filter(|r| granite(r)).map(|r| r["measured"]["decode"].as_f64().unwrap()).collect();
        assert_eq!(kept, [122.724912, 109.601103]);
        assert!(records.iter().filter(|r| granite(r)).all(|r| r["level"] == "penguin" && r["features"]["lossless"] == true));
        assert!((new.wl / new.w - 1.0).abs() < 0.1, "the tiered layout reads at the packs' share on Ada: {new:?}");
    }

    /// The A100's shipped runs (one user and eight; every one at a lossy level), which the RTX 4080 SUPER's figures predicted far too fast: its own figures
    /// predict each within `FIT_A100` (a fitted point, in-sample: this pins the fit and is no evidence of other runs), and the leave-one-class-out score says how
    /// far the other class's figures were (the error an unseen class may expect).
    #[test]
    fn the_a100s_runs_are_its_figures_fit() {
        let records = records_of(CALIBRATION);
        let p = prior_from(&records, "sm80");
        let sm80: Vec<&serde_json::Value> = records.iter().filter(|r| r["class"] == "sm80").collect();
        assert!(!sm80.is_empty() && sm80.iter().all(|r| r["features"]["lossless"] == false), "the shipped A100 records are lossy levels'");
        let (dec, _) = rows_of(&sm80);
        for (x, y) in &dec {
            let t = p.consts.decode_s(x);
            eprintln!("sm80 in-sample: {t:.6} s against {y:.6} ({:+.1}%)", 100.0 * (t / y - 1.0));
            assert!((t / y - 1.0).abs() < FIT_A100, "{t} against {y}");
        }
        // (the 4080 SUPER's figures predict the A100's packs 60-283% too fast)
        let s = score_classes(&records);
        let a100 = s.iter().find(|c| c.0 == "sm80").unwrap();
        assert_eq!(sm80.len(), a100.1.len());
        for (r, e) in sm80.iter().zip(&a100.1) {
            assert!(*e > 0.3, "the 4080 SUPER's figures predict the A100's packs too fast: {} {e}", r["load"]);
        }
    }

    /// A step of several rows reads the weights once for all of them: each row past the first adds its keys' and values' reads and its class's time a layer, no
    /// weights. On the A100 (its records: one user and eight, at 63bdcdcb) eight users at 1k positions are each predicted at 1 / (the one user's step + 7 rows).
    #[test]
    fn a_step_of_several_rows_reads_the_weights_once() {
        let (_, q08) = measured_shapes();
        let m = Machine::preset("a100-80g").unwrap();
        let (c, rate, layers) = (m.devices[0].consts, m.devices[0].rate(), q08.layers as f64);
        assert!(c.row_s > 5e-6, "the A100's records hold steps of eight rows: {c:?}");
        let lp = one_gpu_plan(Kind::Qwen35, "kestrel");
        let (one, eight) = (speed_users(&q08, &m, 0, &lp, 1088.0, 1), speed_users(&q08, &m, 0, &lp, 1088.0, 8));
        let more = 7.0 * (layers * c.row_s + kv_at(&q08, 1088.0) * c.kv / rate);
        assert!((1.0 / eight - 1.0 / one - more).abs() < 1e-9, "{one} {eight}");
        // (the weights' bytes a step reads are the same for one row and eight)
        let (w1, _) = reads_of(&q08, 6.5, 6.5, 1088.0, 1.0);
        let (w8, kv8) = reads_of(&q08, 6.5, 6.5, 1088.0, 8.0);
        assert_eq!((w1, kv8), (w8, 8.0 * kv_at(&q08, 1088.0)));
    }

    /// Users who send their prompts at once each wait in their replies for the prompts read after theirs (`prompt_wait`): on the A100, Qwen3.5-0.8B's
    /// eight users took 127.3 tokens/s each on 1k prompts (994 tokens, 20,206 tokens/s) and 154.5 on short ones; the first, its wait taken out of its 127 steps,
    /// is the second within 1%. A record of such a run is fitted on its steps.
    #[test]
    fn the_prompts_a_user_waits_for_are_not_its_steps() {
        let step = 1.0 / 127.3 - prompt_wait(8, 994.0, 20206.0) / 127.0;
        assert!((1.0 / step / 154.5 - 1.0).abs() < 0.01, "{}", 1.0 / step);
        assert_eq!((prompt_wait(1, 994.0, 20206.0), prompt_wait(8, 994.0, 0.0)), (0.0, 0.0));
        let r = serde_json::json!({"stream_gbs": 1000.0, "users": 8, "made": 128, "features": {"weight_bytes": 1e9, "kv_bytes": 1e8, "layers": 24, "hidden": 1024, "in_vram": true},
            "measured": {"decode": 127.3, "prefill": 20206.0, "prompt_tokens": 994.0}});
        let (dec, _) = rows_of(&[&r]);
        assert!((dec[0].1 - step).abs() < 1e-12 && dec[0].0[5] == 7.0 * 24.0, "{dec:?}");
    }

    /// The prediction is for `Ask::positions` positions (fit's `GLYD_FIT_POSITIONS` in a development build): a longer conversation reads more keys and values a step,
    /// and is predicted slower by exactly their bytes at the GPU's rate (the sliding layers read their window either way).
    #[test]
    fn a_longer_conversation_is_predicted_slower() {
        let g = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
        let m = Machine::preset("rtx4080s").unwrap();
        let at = |positions: usize| chosen(&plan(&g, &m, Ask { level: Some("wren"), positions, ..Default::default() })).prior;
        assert_eq!(at(0), at(1024));
        let (short, long) = (1.0 / at(1024), 1.0 / at(8192));
        let more = g.kv_full * (8192.0 - 1024.0);
        assert!(((long - short) - more * m.devices[0].consts.kv / m.devices[0].rate()).abs() < 1e-9, "{short} {long}");
    }

    #[test]
    fn the_ladder_picks_lossless_then_lossy_then_experts_in_ram() {
        let q9 = qwen35("Qwen/Qwen3.5-9B");
        // a 24 GB card holds the 9B lossless; an 8 GB laptop card takes a lossy level, and says the driver is too old today
        let p = plan(&q9, &Machine::preset("rtx4090").unwrap(), Ask::default());
        assert_eq!((chosen(&p).level, chosen(&p).placement.clone()), ("penguin", Some(Placement::Gpu(0))));
        let p = plan(&q9, &Machine::preset("rtx4060-laptop").unwrap(), Ask::default());
        // (the lossy engines keep 2 GiB of an 8 GB card: linnet's 5.8 GiB of weights do not fit beside them, so only wren does)
        assert!(chosen(&p).level != "penguin" && p.options[0].why.is_some(), "{p:?}");
        // (the preset's driver is CUDA 12's: a build with CUDA 13's kernels alone says what it needs; one with CUDA 12's runs on it)
        assert_eq!(
            p.notes.iter().any(|n| n.contains("the engine's kernels need CUDA 13.0 (driver 580 or newer)")),
            !crate::machine::KERNELS12,
            "{:?}",
            p.notes
        );
        // the large dense shape lossless on one 48 GB card (its bf16 needs two); two 24 GB cards hold it at kestrel, split; one 24 GB card at a lower level
        let q32 = Shape::from_config(DENSE_64L).unwrap();
        let p = plan(&q32, &Machine::preset("a6000").unwrap(), Ask::default());
        assert_eq!((chosen(&p).level, chosen(&p).placement.clone()), ("penguin", Some(Placement::Gpu(0))));
        let p = plan(&q32, &Machine::preset("2x3090").unwrap(), Ask::default());
        assert_eq!((chosen(&p).level, chosen(&p).placement.clone()), ("kestrel", Some(Placement::Split(vec![0, 1]))));
        // (one 24 GB card: only wren holds it)
        let p = plan(&q32, &Machine::preset("rtx4090").unwrap(), Ask::default());
        assert_eq!(chosen(&p).level, "wren");
        // the 180B MoE fits no 16 GB card at any level but in RAM; on eight H100s it is lossless, split
        let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
        let p = plan(&qx, &Machine::preset("rtx4080s").unwrap(), Ask::default());
        assert!(matches!(chosen(&p).placement, Some(Placement::ExpertsInRam { .. })) && chosen(&p).level == "hummingbird", "{p:?}");
        let p = plan(&qx, &Machine::preset("8xh100").unwrap(), Ask::default());
        assert!(chosen(&p).level == "penguin" && matches!(chosen(&p).placement, Some(Placement::Gpu(_) | Placement::Split(_))));
        // the context is the most that fits, to 32,768 (or what is asked); a machine with no GPU plans the CPU backend: the lossless level alone, every
        // weight in its memory, at its own context (src/runtime/cpu.rs `CPU_CTX`), no speed predicted
        assert_eq!(chosen(&plan(&q9, &Machine::preset("rtx4090").unwrap(), Ask::default())).context, TARGET_CTX);
        let none = Machine {
            name: "cpu".into(),
            devices: vec![],
            ram_free: 64 << 30,
            ram_total: 64 << 30,
            ram_bandwidth: 80.0,
            cores: 16,
            arch: "x86_64".into(),
            peer: true,
        };
        let p = plan(&q9, &none, Ask::default());
        let c = chosen(&p);
        assert_eq!(
            (c.level, c.placement.clone(), c.context, c.unmodelled),
            ("penguin", Some(Placement::Cpu), crate::runtime::cpu::CPU_CTX, Some(CPU_UNMODELLED))
        );
        assert!(p
            .options
            .iter()
            .filter(|o| o.level != "penguin")
            .all(|o| o.why.as_ref().is_some_and(|w| w.contains("CPU backend runs the penguin level alone"))));
    }

    /// The CPU backend's plan (`cpu_fit`): its weights two bytes a parameter, its keys and values in f32 for the context, the server's own and the margin
    /// kept for the system; the context asked alone, else 8,192 and the shorter ones that fit; refused in words, naming the parts, where none does.
    /// `--device` is cpu or gpu, another word refused.
    #[test]
    fn the_cpu_backend_plans_in_the_computers_memory() {
        let sh = Shape { embed: 1e8, dense: 9e8, kv_full: 1000.0, release_bits: 16.0, max_ctx: 32768, ..Default::default() };
        let gib = 1u64 << 30;
        let f = cpu_fit(&sh, 64 * gib, None, 32768).unwrap();
        assert_eq!((f.context, f.weights, f.kv, f.own, f.margin), (8192, 2_000_000_000, 2 * 1000 * 8192, host_own(f.weights), host_margin()));
        // (room for 4,096 tokens and not 8,192: the shorter context; asked for 8,192: refused)
        let tight = f.need() - f.kv + cpu_bytes(&sh, 4096).1;
        assert_eq!(cpu_fit(&sh, tight, None, 32768).unwrap().context, 4096);
        assert!(cpu_fit(&sh, tight, Some(8192), 32768).is_err());
        let why = cpu_fit(&sh, gib, None, 32768).unwrap_err();
        assert!(why.contains("on the CPU it needs") && why.contains("kept for the system") && why.contains("are free"), "{why}");
        // (a release in f32: four bytes a parameter)
        assert_eq!(cpu_bytes(&Shape { release_bits: 32.0, ..sh.clone() }, 0).0, 4_000_000_000);
        let a = |v: &str| crate::args::Args::from(["run", "m", "--device", v].map(String::from));
        assert_eq!((device_asked(&a("cpu")).unwrap(), device_asked(&a("GPU")).unwrap()), (Some(RunsOn::Cpu), Some(RunsOn::Gpu)));
        assert!(device_asked(&a("tpu")).is_err());
        assert_eq!(device_asked(&crate::args::Args::from(["run", "m"].map(String::from))).unwrap(), None);
    }

    #[test]
    fn unified_memory_is_counted_once() {
        // the 180B MoE on machines whose GPU shares the computer's memory: never "experts in RAM" (the same memory, counted twice)
        let qx = Shape::from_config(&fixture("qwen4x_config.json")).unwrap();
        for name in ["dgx-spark", "strix-halo-128g", "m4max-64g"] {
            let m = Machine::preset(name).unwrap();
            assert!(m.devices.iter().all(|d| d.unified), "{name}");
            let p = plan(&qx, &m, Ask::default());
            assert!(!p.options.iter().any(|o| matches!(o.placement, Some(Placement::ExpertsInRam { .. }))), "{name}: {p:?}");
        }
        assert!(!Machine::preset("rtx4080s").unwrap().devices[0].unified);
        let m = Machine::from_json(r#"{"gpus": [{"name": "Some APU", "vendor": "amd", "total_gib": 64, "unified": true}]}"#).unwrap();
        assert!(m.devices[0].unified);
    }

    #[test]
    fn a_plan_for_a_family_is_one_run_would_load() {
        // every preset, every model fixture, every level its family runs at: no option outside the family's levels,
        // placements and context (the table run reads, src/support.rs)
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let mut configs =
            vec![("dense-64l".to_string(), DENSE_64L.to_string()), ("Qwen/Qwen3.5-9B".to_string(), json::to_compact(&q35.as_object().unwrap()[0].1))];
        for (f, m) in [("gemma4_12b_config.json", "google/gemma-4-12B-it"), ("glm5_next_config.json", "zai-org/GLM-5.3-Flash")] {
            configs.push((m.to_string(), fixture(f)));
        }
        // (the mixtures of experts with their experts in the computer's memory: the released configs of the recorded headers)
        for h in ["Kimi-K3", "DeepSeek-V4-Flash-0731"] {
            let v: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{h}.json"))).unwrap();
            configs.push((h.to_string(), v["config"].as_str().unwrap().to_string()));
        }
        let mut checked = 0;
        for (model, text) in &configs {
            let row = crate::support::row(crate::support::family(text, model).unwrap());
            let sh = Shape::from_config(text).unwrap();
            let qat = levels::is_qat(model);
            for preset in Machine::PRESETS {
                let m = Machine::preset(preset).unwrap();
                for level in std::iter::once(None).chain(row.levels_now(model).into_iter().map(Some)) {
                    let p = plan(&sh, &m, Ask { level, family: Some(row), qat, ..Default::default() });
                    for o in &p.options {
                        assert!(row.allows(o.level), "{model} on {preset}: {} is not a level {} runs at", o.level, row.name);
                        match &o.placement {
                            Some(Placement::Split(_)) => assert!(row.split_levels.contains(&o.level), "{model} on {preset}: split at {}", o.level),
                            Some(Placement::ExpertsInRam { .. }) => {
                                assert!(row.experts_in_ram_levels.contains(&o.level), "{model} on {preset}: experts in RAM at {}", o.level)
                            }
                            _ => {}
                        }
                        if let Some(d) = row.default_ctx {
                            assert!(o.context <= d, "{model} on {preset}: {} tokens where run takes {d}", o.context);
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 100, "{checked}");
    }

    #[test]
    fn a_machine_reads_from_json_and_presets_name_their_gpus() {
        let m = Machine::from_json(
            r#"{"name": "mine", "ram_free_gib": 30, "gpus": [{"name": "NVIDIA GeForce RTX 3090", "cc": [8, 6], "total_gib": 24, "free_gib": 23}]}"#,
        )
        .unwrap();
        assert_eq!((m.devices.len(), m.devices[0].bandwidth, m.devices[0].cc), (1, 936.0, (8, 6)));
        for p in Machine::PRESETS {
            let m = Machine::preset(p).unwrap();
            assert!(m.devices.iter().all(|d| bandwidth_of(&d.name).is_some()), "{p}");
        }
        assert_eq!(
            (bandwidth_of("NVIDIA GeForce RTX 4080 SUPER"), bandwidth_of("NVIDIA GeForce RTX 4080"), bandwidth_of("NVIDIA L40S"), bandwidth_of("NVIDIA L4")),
            (Some(736.0), Some(717.0), Some(864.0), Some(300.0))
        );
    }

    // ---- the plan is what loads ----------------------------------------------------------------------------------------------------------------------------------------------------------------

    fn args(v: &[&str]) -> crate::args::Args {
        crate::args::Args::from(v.iter().map(|s| s.to_string()))
    }

    /// A context named that no level holds, even with the dense layers the card cannot keep in the computer's memory (Granite 4.2 8B at penguin and
    /// 131,072 tokens on the RTX 4080 SUPER preset, by its recorded headers), is planned at the longest shorter context the ladder loads, as `run --yes`
    /// and `serve` load it: `fit` has that plan and no refusal (exit 0), the ladder's steps the shorter context first. Before, it refused ("Plan: none
    /// fits", exit 3) beside a ladder that said it loads at 65,536 tokens. A named context the plan holds (65,536) is held, with no step, as before; the
    /// level and the context are the same with no level named.
    #[test]
    fn a_named_context_no_level_holds_is_planned_as_run_loads_it() {
        let (text, table) = recorded_release("granite-4.2-8b");
        let dir = model_dir("named-context", "granite-4.2-8b", &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let fit = |model: String, ctx: &str| fit_report(&args(&["fit", &model, "--context", ctx, "--machine", "rtx4080s"])).unwrap();
        let penguin = format!("{}:penguin", dir.display());
        let long = fit(penguin.clone(), "131072");
        assert!(long.refusal.is_none(), "{}", long.text);
        let steps: Vec<&str> = long.json["degrade"]["steps"].as_array().unwrap().iter().filter_map(|s| s["kind"].as_str()).collect();
        assert_eq!(steps.first(), Some(&"shorter_context"), "{}", long.json["degrade"]);
        let planned = (&long.json["level"], &long.json["context"]);
        assert_eq!(planned, (&serde_json::json!("penguin"), &serde_json::json!(65536)), "{}", long.text);
        assert_eq!(planned, (&long.json["degrade"]["level"], &long.json["degrade"]["context"]), "the plan is the ladder's, which run loads");
        assert!(long.text.contains("Plan: penguin") && !long.text.contains("none fits") && long.text.contains("<- chosen"), "{}", long.text);
        // (no level named: the same plan)
        let untagged = fit(dir.display().to_string(), "131072");
        assert!(untagged.refusal.is_none() && (&untagged.json["level"], &untagged.json["context"]) == planned, "{}", untagged.text);
        // (a context the plan holds is held, as before)
        let held = fit(penguin, "65536");
        assert!(held.refusal.is_none() && held.json["context"] == 65536, "{}", held.text);
        assert!(held.json["degrade"]["steps"].as_array().is_none_or(|s| s.iter().all(|s| s["kind"] != "shorter_context")), "{}", held.json["degrade"]);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A directory holding only a config.json, named `name`, which `fit` reads as it reads a model on the disk.
    fn model_dir(tag: &str, name: &str, config: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("glyd-plan-{tag}-{}", std::process::id())).join(name);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("config.json"), config).unwrap();
        dir
    }

    /// The keys the Qwen3 path reads that the planner does not.
    fn with_rope(config: &str) -> String {
        config.replace("}", ", \"rms_norm_eps\": 1e-6, \"rope_theta\": 1000000}")
    }

    /// The plain dense kind: hidden 4,096, 36 layers of 32 query heads over 8 KV heads of 128, MLP 12,288, the large one's vocabulary.
    const DENSE_36L: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": false, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6, "rope_theta": 1000000}"#;

    fn gpu_of(d: &Device, ordinal: i32) -> crate::dev::Gpu {
        crate::dev::Gpu { name: d.name.clone(), cc: d.cc, sms: 0, total: d.total, free: d.free, driver: d.driver, count: 1, ordinal }
    }

    /// A GGUF repo's quantization tag or a quantized checkpoint is planned from a folder of the cache that stands for it (`gguf::resolve_args`,
    /// `quantized::resolve_args`); `fit` names the model as it was given, in its first line and its JSON, and never by that folder, which is under the
    /// home directory. Before, both said the folder.
    #[test]
    fn fit_names_a_model_as_it_was_given_not_by_the_cache_folder_for_it() {
        let folder = "/home/someone/.cache/glyd/gguf-plan/org_m-GGUF_m-Q4_K_M-0123456789ab";
        let _g = GivenFor::new(Given { model: folder.into(), config: DENSE_36L.into(), table: None, machine: None });
        let words = || crate::args::Args::from(["fit", folder, "--machine", "rtx4080s"].map(String::from));
        let plain = fit_report(&words()).unwrap();
        assert!(plain.text.starts_with(&format!("{folder}: ")), "{}", plain.text);
        note_given_name("org/m-GGUF:Q4_K_M:kestrel");
        let f = fit_report(&words()).unwrap();
        assert!(f.text.starts_with("org/m-GGUF:Q4_K_M: ") && !f.text.lines().next().unwrap_or_default().contains(".cache"), "{}", f.text);
        assert_eq!(f.json["model"], "org/m-GGUF:Q4_K_M");
        assert_eq!((&f.json["level"], &f.json["context"]), (&plain.json["level"], &plain.json["context"]), "the plan is the same");
    }

    /// Each stage's share of what the computer's memory holds goes by its layers' bytes there and adds up to all of it exactly, the rounding the last stage's; none
    /// where nothing is there, all on the first where no layer holds any.
    #[test]
    fn the_stages_shares_of_the_computers_memory_add_up() {
        use sizing::stage_shares;
        assert_eq!(stage_shares(&[1, 1, 2, 2], &[2], 600), vec![200, 400]);
        assert_eq!(stage_shares(&[3, 3, 3], &[1, 2], 100), vec![33, 33, 34]);
        assert_eq!(stage_shares(&[0, 5, 5, 0], &[2], 1001).iter().sum::<u64>(), 1001);
        assert_eq!(stage_shares(&[0, 0], &[1], 9), vec![9, 0]);
        assert_eq!(stage_shares(&[4, 4], &[], 0), vec![0]);
        assert_eq!(stage_shares(&[u64::MAX / 2, u64::MAX / 2], &[1], u64::MAX - 1), vec![(u64::MAX - 1) / 2, (u64::MAX - 1) / 2]);
    }

    /// A plan whose users share pools of blocks holds at most what the GPU has left for them (at least one's context): on an A10 (23 GB) a dense model of 8B parameters served to 8 at
    /// 16,384 tokens was planned at 31,867 MiB, eight full contexts, where the server took 21,889. And its decode reads penguin's weights in the layout it loads
    /// (the 12-bit one off Ada: 11.10 GB measured on the A10 and the A100, where the level's tiered 10.75 bits counted 10.17), at that layout's share.
    #[test]
    fn a_shared_pool_is_planned_within_the_gpu() {
        let dir = model_dir("pool", "dense-36l", DENSE_36L);
        let m = dir.to_str().unwrap();
        for machine in ["l4", "rtx4090", "a6000"] {
            let p = planned(&args(&["serve", m, "--users", "8", "--ctx", "16384", "--machine", machine])).unwrap().plan.chosen.and_then(|c| c.load).unwrap();
            let one = p.kv / 8;
            assert!(p.gpu_total() <= p.free && p.users == 8 && p.context == 16384, "{machine}: {}", p.text());
            assert!(p.kv >= 16384 * crate::plan::sizing::kv_per_token(&crate::weights::Config::parse(DENSE_36L, "c", None).unwrap(), false) && one > 0);
        }
        let sh = Shape::from_config(DENSE_36L).unwrap();
        let m = Machine::preset("a6000").unwrap();
        let mut lp = one_gpu_plan(Kind::Qwen3, "penguin");
        lp.layout = crate::weights::Layout::Twelve;
        let f = features(&sh, &m, 0, &lp, 1088.0, 1);
        assert_eq!((f["lossless"].as_bool(), f["twelve"].as_bool()), (Some(true), Some(true)));
        let (w12, _) = reads_of(&sh, 12.04, 12.04, 1088.0, 1.0);
        assert_eq!(f["weight_bytes"].as_f64(), Some(w12));
        lp.layout = crate::weights::Layout::Tiered;
        assert_eq!(features(&sh, &m, 0, &lp, 1088.0, 1)["twelve"].as_bool(), Some(false));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A Qwen3.5 model served to --users N is planned with N sequences, each up to the context (the executor's pools hold up to that, src/dynamic/rows.rs `page`):
    /// on an A100 40GB Qwen3.5-0.8B served to 8 took 5,054 MiB where its plan for one said 3,037. Each server's sequence holds its states twice (a copy at its mark)
    /// and its context, and a server's pools take once the copies of states at block boundaries and a block 0 (`sizing::pools_of`); run's one sequence its states
    /// and its context alone; a GPU too small for N at the full context gives each the context the room leaves them. `fit --users N` plans what `serve` does.
    #[test]
    fn a_qwen35_server_is_planned_for_its_users() {
        let q35: serde_json::Value = serde_json::from_str(&fixture("qwen35_configs.json")).unwrap();
        let dir = model_dir("q35users", "Qwen3.5-0.8B", &q35["Qwen/Qwen3.5-0.8B"].to_string());
        let m = dir.to_str().unwrap();
        let plan_of = |words: &[&str]| planned(&args(words)).unwrap().plan.chosen.and_then(|c| c.load).unwrap();
        let tag = format!("{m}:kestrel");
        let one = plan_of(&["run", &tag, "--machine", "a100-80g"]);
        let eight = plan_of(&["serve", &tag, "--users", "8", "--machine", "a100-80g"]);
        let (s1, s2) = (plan_of(&["serve", &tag, "--users", "1", "--machine", "a100-80g"]), plan_of(&["serve", &tag, "--users", "2", "--machine", "a100-80g"]));
        assert_eq!((one.users, eight.users, eight.context, s1.context), (1, 8, one.context, one.context));
        let each = s2.kv - s1.kv;
        assert_eq!(eight.kv, s1.kv + 7 * each, "each of the eight's states and context");
        assert!(each > one.kv && s1.kv > each, "a server's sequence holds more than run's one (its mark), and its pools something once: {each} {one:?} {s1:?}");
        assert_eq!(eight.gpu_total() - eight.kv, one.gpu_total() - one.kv);
        assert_eq!(plan_of(&["fit", &tag, "--users", "8", "--machine", "a100-80g"]), eight, "fit --users plans the server");
        // (Qwen3.5-9B to 64 users on a 24 GB card: the context the room gives each, within what is free)
        let dir9 = model_dir("q35users", "Qwen3.5-9B", &q35["Qwen/Qwen3.5-9B"].to_string());
        let tag9 = format!("{}:wren", dir9.to_str().unwrap());
        let many = plan_of(&["serve", &tag9, "--users", "64", "--machine", "rtx4090"]);
        assert!(many.users == 64 && many.context < LOSSY_CTX && many.context >= LOSSY_MIN_CTX && many.gpu_total() <= many.free, "{}", many.text());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// What `fit` prints for each family at each level it runs at, on each NVIDIA preset, is the plan `run` builds from the same GPU (the functions
    /// `run` calls: `sizing::qwen3_plan` for Qwen3, `sizing::lossy_plan_with` for the lossy families), or the refusal `run` gives; and what it plans fits the GPU.
    #[test]
    fn fit_is_the_plan_run_builds() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let configs = [
            ("dense-64l", with_rope(DENSE_64L)),
            ("Qwen3.5-9B", json::to_compact(&q35.as_object().unwrap()[0].1)),
            ("gemma-4-12B", fixture("gemma4_12b_config.json")),
        ];
        let mut sized = 0;
        for (name, text) in &configs {
            let dir = model_dir("run", name, text);
            let model = dir.to_str().unwrap();
            let row = crate::support::row(crate::support::family(text, name).unwrap());
            for preset in Machine::PRESETS {
                let m = Machine::preset(preset).unwrap();
                if m.devices.iter().any(|d| d.vendor != Vendor::Nvidia) || m.devices.len() != 1 {
                    continue;
                }
                let d = &m.devices[0];
                let gpu = gpu_of(d, 0);
                for level in row.levels_now(model) {
                    let tag = format!("{model}:{level}");
                    let a = args(&["fit", &tag, "--machine", preset]);
                    let f = planned(&a).unwrap();
                    let run = match row.family {
                        crate::support::Family::Qwen3 => {
                            let cfg = crate::weights::Config::parse(text, "config.json", None).unwrap();
                            let layout = crate::levels::layout_of(level).filter(|l| *l != crate::weights::Layout::Tiered);
                            // (run's plan on the preset's GPU with the preset's word on cuBLAS and its memory, as run on that machine plans it; on Windows the
                            // name of a path is the whole path)
                            let t = Target { cublas: d.cublas, host: Some(m.ram_free), ..sizing::target(&gpu) };
                            sizing::dense_plan_on(&args(&["run", model]), &cfg, &crate::cli::short_name(model), &t, layout, 1).map(|p| p.2)
                        }
                        _ => {
                            let layout = crate::levels::layout_for(model, crate::levels::layout_of(level).unwrap());
                            if layout == crate::weights::Layout::Tiered && row.split_levels.contains(&"penguin") {
                                continue; // (the dynamic route's, sized from the files' headers: a directory of a config.json alone has none)
                            }
                            sizing::lossy_plan_with(&args(&["run", model]), model, layout, &mc(text), None, d.free, &d.name, None, Some(m.ram_free))
                        }
                    };
                    match (run, f.plan.options.iter().find(|o| o.level == level)) {
                        (Ok(want), Some(o)) => {
                            let got = o.load.as_ref().unwrap_or_else(|| panic!("{name} {preset} {level}: no loader plan"));
                            assert_eq!(*got, want, "{name} on {preset} at {level}");
                            assert!(got.gpu_total() <= d.free, "{name} on {preset} at {level}: {} on {} free", got.gpu_total(), d.free);
                            assert!(got.context >= MIN_CTX.min(row.max_ctx.unwrap_or(usize::MAX)), "{name} on {preset} at {level}: {}", got.context);
                            sized += 1;
                        }
                        (Err(want), Some(o)) => {
                            assert_eq!(o.why.as_deref(), Some(want.what.as_str()), "{name} on {preset} at {level}");
                            // (the one level asked: fit refuses with the words run has)
                            let r = f.refusal.as_ref().unwrap_or_else(|| panic!("{name} on {preset} at {level}: fit plans what run refuses"));
                            // (`run` checks the GPU and its driver before it sizes anything)
                            let want = crate::support::machine(&m).unwrap_or(want);
                            assert_eq!(
                                (r.what.as_str(), r.fix.as_str(), r.code),
                                (want.what.as_str(), want.fix.as_str(), want.code),
                                "{name} on {preset} at {level}"
                            );
                            sized += 1;
                        }
                        (_, None) => panic!("{name} on {preset} at {level}: no option"),
                    }
                }
            }
        }
        assert!(sized > 60, "{sized}");
    }

    /// The plan holds `users` sequences of the context (a server's pool), which the Qwen3 path sized for one until the plan drove it: four users on a 24 GB card
    /// keep four contexts of cache and still fit.
    #[test]
    fn users_are_in_the_plan() {
        let dir = model_dir("users", "dense-36l", DENSE_36L);
        let one = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "l4"])).unwrap().plan.chosen.unwrap().load.unwrap();
        let four = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "l4", "--users", "4"])).unwrap().plan.chosen.unwrap().load.unwrap();
        assert_eq!((one.users, four.users), (1, 4));
        assert_eq!(four.kv, 4 * (four.kv / 4), "four whole contexts");
        assert!(four.kv / four.context as u64 >= 3 * (one.kv / one.context as u64), "the cache of four users per token of context");
        assert!(four.gpu_total() <= four.free && one.gpu_total() <= one.free);
    }

    /// `fit --json` is `glyd-plan/1`: the numbers the text has, under names that stay.
    #[test]
    fn fit_json_is_a_stable_schema() {
        let dir = model_dir("json", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
        let f = planned(&args(&["fit", &format!("{}:kestrel", dir.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
        let c = f.plan.chosen.unwrap();
        let v: serde_json::Value = serde_json::from_str(&c.json("google/gemma-4-12B-it", &f.machine)).unwrap();
        for k in [
            "schema",
            "model",
            "family",
            "level",
            "context",
            "users",
            "chunk",
            "gpu",
            "free_bytes",
            "weights_bytes",
            "weights_on_gpu_bytes",
            "kv_bytes",
            "work_bytes",
            "draft_bytes",
            "reserve_bytes",
            "gpu_total_bytes",
            "experts",
            "exact",
            "tokens_per_second",
            "tokens_per_second_p10",
            "tokens_per_second_p90",
            "prefill_tokens_per_second",
        ] {
            assert!(v.get(k).is_some(), "{k} is in glyd-plan/1: {v}");
        }
        assert_eq!((v["schema"].as_str(), v["level"].as_str(), v["exact"].as_bool()), (Some("glyd-plan/1"), Some("kestrel"), Some(true)));
        assert_eq!(v["gpu_total_bytes"].as_u64(), Some(c.load.as_ref().unwrap().gpu_total()));
    }

    /// The bytes of a directory's weight files (the safetensors shards, as the engine reads them onto the GPU).
    #[cfg(feature = "dev")]
    fn shard_bytes(dir: &std::path::Path) -> u64 {
        std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
            .map(|e| e.metadata().unwrap().len())
            .sum()
    }

    /// A GPU under WDDM keeps `WDDM_EXTRA` more free than another (its plans take that much less), and the room a plan has shrinks by it.
    #[test]
    fn a_wddm_gpu_keeps_more_free() {
        let free = 15u64 << 30;
        assert_eq!(reserve_with(free, false), CONTEXT_FLOOR);
        assert_eq!(reserve_with(free, true), CONTEXT_FLOOR + WDDM_EXTRA);
        assert!(reserve_with(free, true) > reserve_with(free, false));
        assert_eq!(free - reserve_with(free, false) - (free - reserve_with(free, true)), WDDM_EXTRA);
    }

    /// The plan's weights against what the loader makes of a model: a tiny Qwen3 and a tiny Qwen3.5-family model (random weights, the shapes of the real
    /// ones: src/logits.rs) packed on the CPU at each layout the paths run, and the bytes the packed directory holds. The plan sizes a lossy level from the
    /// config alone before anything is downloaded (within 3%: a pack's tail words and the small tensors) and from the directory's own bytes once it is packed.
    #[cfg(feature = "dev")] // (the random models are a development build's: src/logits.rs)
    #[test]
    fn the_plan_weighs_what_the_packer_writes() {
        use crate::weights::Layout;
        let root = std::env::temp_dir().join(format!("glyd-plan-pack-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (q3, q35) = (root.join("dense"), root.join("qwen35"));
        crate::logits::dense_random(&q3).unwrap();
        crate::logits::qwen35_random(&q35).unwrap();
        let near = |got: u64, want: u64, what: &str| assert!((got as f64 / want as f64 - 1.0).abs() < 0.03, "{what}: planned {got}, written {want}");
        // Qwen3 dense, lossless
        let cfg = crate::weights::Config::load(&q3).unwrap();
        let out = root.join("qwen3-packed");
        crate::pack::run_with(q3.to_str().unwrap(), &out, 2, Layout::Tiered, true).unwrap();
        // (the lossless layouts' bytes depend on the values: the plan takes 10.8 bits a weight as the real ones come to, and these random ones are smaller)
        let (planned, written) = (sizing::weights(&cfg, Layout::Tiered), shard_bytes(&out));
        assert!(written as f64 <= planned as f64 * 1.03 && written as f64 >= planned as f64 * 0.8, "Qwen3 tiered: planned {planned}, written {written}");
        // Qwen3.5-family, each lossy level
        let text = std::fs::read_to_string(q35.join("config.json")).unwrap();
        let a = args(&["run", q35.to_str().unwrap()]);
        for layout in [Layout::Int5, Layout::Int4] {
            let out = root.join(format!("qwen35-{}", layout.name()));
            crate::pack::run_with(q35.to_str().unwrap(), &out, 2, layout, true).unwrap();
            let written = shard_bytes(&out);
            let ask = |packed: Option<&std::path::Path>| {
                sizing::lossy_plan_with(&a, q35.to_str().unwrap(), layout, &mc(&text), None, 24 << 30, "NVIDIA RTX 4090", packed, None).unwrap()
            };
            near(ask(None).weights, written, &format!("Qwen3.5-family {}", layout.name()));
            let packed = ask(Some(&out));
            near(packed.weights, written, &format!("Qwen3.5-family {} from its directory", layout.name()));
            assert!(packed.gpu_total() <= packed.free);
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A checkpoint of the tensors of `fixture` (their names, types and shapes, from a real release's header: `tensors`) as a sparse file: the header the planner
    /// reads, no bytes written.
    /// The released tensors of a Qwen3.5-layout model the fixtures list, as `header_only_checkpoint` takes them: Qwen3.5 0.8B's and 9B's index, Qwen3.8-27B's
    /// header fixture (its groups expanded); None for another model.
    fn qwen35_tensors(name: &str) -> Option<String> {
        let tensors: serde_json::Map<String, serde_json::Value> = match name {
            "Qwen3.5-0.8B" | "Qwen3.5-9B" => {
                serde_json::from_str::<serde_json::Value>(&fixture("qwen35_tensors.json")).unwrap()[format!("Qwen/{name}")].as_object()?.clone()
            }
            "Qwen3.8-27B" => {
                let h: serde_json::Value = serde_json::from_str(&fixture("headers/Qwen3.8-27B.json")).unwrap();
                let groups = h["groups"].as_array().unwrap();
                let mut out = serde_json::Map::new();
                for g in groups {
                    let mask = g["mask"].as_str().unwrap();
                    let layers: Vec<String> = match g["layers"].as_array().unwrap() {
                        l if l.is_empty() => vec![String::new()],
                        l => l.iter().map(|x| x.to_string()).collect(),
                    };
                    assert_eq!(g["experts"], 0, "a dense model's groups");
                    for l in layers {
                        out.insert(mask.replace("{L}", &l), serde_json::json!([g["dtype"], g["shape"]]));
                    }
                }
                out
            }
            _ => return None,
        };
        Some(serde_json::json!({ "tensors": tensors }).to_string())
    }

    /// The released tensors of a fixture model of the dynamic route's families whose penguin is planned from its files' headers (GLM-5.3-Flash's, Qwen3.8-Flash-Next's).
    /// Qwen4's release (its recorded headers, 105.8 GiB of files) as `glyd fit` plans it on the presets. Its n-gram table (128 shards, 39 GiB) and its
    /// embedding are read by rows from the checkpoint's files on every route, on no GPU (`tables::host_names`). The 16 GB card (rtx4080s, 64 GB of RAM):
    /// kestrel, the first of its levels that loads, its experts in the computer's memory at the level's block layout and a cache of them on the GPU; a
    /// 24 GB card: wren on the GPU, every expert on it; an H100: penguin on the dynamic route, every expert on it.
    #[test]
    fn qwen4_on_the_presets() {
        let (config, table) = recorded_release("Qwen4-35B-A3B");
        let dir = model_dir("qwen4", "Qwen4-35B-A3B", &config);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let fit = |m: &str| {
            let words = ["fit", dir.to_str().unwrap(), "--machine", m].map(String::from);
            fit_report(&crate::args::Args::from(words)).unwrap_or_else(|r| panic!("{m}: {}", r.what))
        };
        let f = fit("rtx4080s");
        let j = &f.json;
        assert_eq!((j["family"].as_str(), j["level"].as_str()), (Some("Qwen4"), Some("kestrel")), "{}", f.text);
        let host = j["experts"]["host_bytes"].as_u64().or(j["experts"]["ram_bytes"].as_u64()).unwrap_or(0);
        assert!(!j["experts"].is_null() && host > 20 << 30 && j["gpu_total_bytes"].as_u64().unwrap() <= 16 << 30, "{}", f.text);
        assert!(f.text.contains("penguin        0.0 GiB  does not fit"), "{}", f.text);
        let f = fit("rtx4090");
        assert_eq!(f.json["level"].as_str(), Some("wren"), "{}", f.text);
        assert!(f.json["experts"].is_null(), "{}", f.text);
        let f = fit("h100");
        assert_eq!(f.json["level"].as_str(), Some("penguin"), "{}", f.text);
        assert!(f.text.contains("its tables read by rows"), "{}", f.text);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A Qwen4 hummingbird directory as `glyd fit` plans it: its release's recorded headers less each decoder layer's routed experts, and each layer's record
    /// as `pack --layout hummingbird --usage` writes it (256 experts of 2,048 x 512, a third of them and more at three bits, the rest at two). On the 16 GB card
    /// (rtx4080s, 64 GB of memory): the hummingbird level, which the dynamic route sizes from the directory (its experts' bytes, the n-gram table and the
    /// embedding read on the host), the experts in the computer's memory with places of them on the GPU. A block level is refused for it.
    #[test]
    fn a_qwen4_hummingbird_directory_on_the_16_gb_card() {
        let (config, table) = recorded_release("Qwen4-35B-A3B");
        let dir = model_dir("qwen4-hb", "Qwen4-35B-A3B-hummingbird", &config);
        let d = crate::runtime::describe::describe_config(&mc(&config)).unwrap();
        let moe = crate::hb_pack::moe_layers(&d).unwrap();
        let routed: std::collections::BTreeSet<String> = moe
            .iter()
            .flat_map(|l| [&l.gate_up, &l.down])
            .flat_map(|x| match x {
                crate::hb_pack::Experts::Each(v) => v.iter().flatten().cloned().collect::<Vec<_>>(),
                crate::hb_pack::Experts::Stacked(n) => vec![n.clone()],
            })
            .collect();
        let rest = crate::sizes::Table { rows: table.rows.into_iter().filter(|r| !routed.contains(&r.name)).collect() };
        rest.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let bits: Vec<u64> = (0..256).map(|e| if e < 103 { 3 } else { 2 }).collect();
        let layers: Vec<serde_json::Value> = moe
            .iter()
            .map(|l| {
                serde_json::json!({"block": l.block, "layer": l.layer, "file": format!("experts-{:04}.safetensors", l.block), "width": 2048, "rot": 1024,
                    "inter": 512, "gated": true, "expert_bits": bits})
            })
            .collect();
        let manifest = serde_json::json!({"format": crate::hb_pack::FORMAT, "level": "hummingbird",
            "experts": {"format": crate::hb_pack::FORMAT, "recipe": "hb40", "rounding": "nearest", "layers": layers}});
        std::fs::write(dir.join("glyd.json"), manifest.to_string()).unwrap();
        let hb = crate::hb_pack::HbDir::open(&dir).unwrap().unwrap();
        assert_eq!(hb.layers.len(), 40);
        let fit = |m: &str, level: Option<&str>| {
            let model = match level {
                Some(l) => format!("{}:{l}", dir.display()),
                None => dir.display().to_string(),
            };
            fit_report(&crate::args::Args::from(["fit", &model, "--machine", m].map(String::from)))
        };
        let f = fit("rtx4080s", None).unwrap_or_else(|r| panic!("{}", r.what));
        let j = &f.json;
        assert_eq!((j["family"].as_str(), j["level"].as_str()), (Some("Qwen4"), Some("hummingbird")), "{}", f.text);
        let host = j["experts"]["host_bytes"].as_u64().or(j["experts"]["ram_bytes"].as_u64()).unwrap_or(0);
        assert!(host > 8 << 30 && host <= hb.experts_bytes() * 11 / 10, "{host} of {}: {}", hb.experts_bytes(), f.text);
        assert!(j["gpu_total_bytes"].as_u64().unwrap() <= 16 << 30, "{}", f.text);
        // (its parameters the release's, its experts' counted from the records (files of their own, which its table does not list); the bits a weight of the
        // plan its experts' 2 and 3 and the rest's lossless, the n-gram table read by rows left out: it said 24.2B parameters and 21.7 bits)
        let sh = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().shape;
        let routed = 40.0 * 256.0 * 3.0 * 512.0 * 2048.0;
        assert!((sh.routed - routed).abs() < 1.0 && sh.params() > 50e9, "{} parameters, {} routed: {}", sh.params(), sh.routed, f.text);
        let said = f.text.split("Plan: hummingbird (").nth(1).and_then(|t| t.split(" bits)").next()).and_then(|b| b.parse::<f64>().ok());
        assert!(said.is_some_and(|b| (3.0..7.0).contains(&b)), "{said:?} bits a weight: {}", f.text);
        let r = fit("rtx4080s", Some("kestrel")).map(|f| f.text).unwrap_or_else(|r| r.what);
        assert!(r.contains("is a hummingbird directory"), "{r}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A served lossy level's pools hold the context its plan gives where a ring is compressed (Qwen4's indexer: an entry every 4 tokens). The executor's
    /// rule (`Dyn::page`: the plan's bytes less the sequence's states and each group's block 0, then `rows::pool_blocks` over each group's bytes a token)
    /// holds one sequence's whole context in every group from the plan's keys and values. A group's block 0 is 16 of its rows, a compressed ring's row an
    /// entry: the plan had counted it at a token's bytes, 30,720 bytes short, and `serve` of the release stopped at its pools a block short of the context.
    #[test]
    fn a_served_lossy_levels_pools_hold_a_compressed_rings_context() {
        let (config, _) = recorded_release("Qwen4-35B-A3B");
        let c = mc(&config);
        for (layout, ctx) in [(crate::weights::Layout::Int6, 8192usize), (crate::weights::Layout::Int4, 32768)] {
            let at = ctx.to_string();
            let a = args(&["serve", "Qwen/Qwen4-35B-A3B", "--context", &at, "--users", "1"]);
            let lv = sizing::level_of(&a, "Qwen/Qwen4-35B-A3B", "Qwen4-35B-A3B", layout, &c, None, None, Some(ctx)).unwrap_or_else(|r| panic!("{}", r.what));
            let kv = lv.needs(layout, 1, false, true, 0).kv(1, ctx);
            // (the sequence's rings and states as the loader lowers the model for the context: `qwen4x::stage_held`)
            let low = crate::dynamic::split::lowered_of(&c, ctx + lv.chunk + 16).unwrap();
            assert!(low.rings.iter().any(|r| r.ratio > 1) && low.rings.iter().all(|r| r.window == 0), "{:?}", low.rings);
            let sr = crate::dynamic::SeqRoom::of(&low, ctx, lv.chunk);
            let keep = vec![None; sr.per.len()];
            let blocks = crate::dynamic::pool_blocks(sr.pool_budget(1, kv, 0), &sr.per, &sr.covers, &keep, &sr.least, &sr.least);
            for (g, &b) in blocks.iter().enumerate() {
                assert!(b >= ctx.div_ceil(sr.covers[g]), "{layout:?} at {ctx}: group {g} ({} tokens a block) holds {b} blocks of {blocks:?}", sr.covers[g]);
            }
        }
    }

    /// A release's config.json and its tensors as its recorded headers give them (tests/fixtures/headers: the Hub's safetensors headers, read by ranges, no weights).
    fn recorded_release(name: &str) -> (String, crate::sizes::Table) {
        let v: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{name}.json"))).unwrap();
        let u64s = |x: &serde_json::Value| x.as_array().unwrap().iter().map(|n| n.as_u64().unwrap()).collect::<Vec<u64>>();
        let groups: Vec<crate::sizes::Group> = v["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| crate::sizes::Group {
                mask: g["mask"].as_str().unwrap().to_string(),
                dtype: g["dtype"].as_str().unwrap().to_string(),
                shape: u64s(&g["shape"]),
                bytes: g["bytes"].as_u64().unwrap(),
                layers: u64s(&g["layers"]).into_iter().map(|l| l as usize).collect(),
                experts: g["experts"].as_u64().unwrap() as usize,
            })
            .collect();
        (v["config"].as_str().unwrap().to_string(), crate::sizes::Table::expand(&groups))
    }

    fn released_tensors(name: &str) -> Option<String> {
        match name {
            "GLM-5.3-Flash" => Some(fixture("glm5_next_tensors.json")),
            "Qwen3.8-Flash-Next" => Some(fixture("qwen4x_tensors.json")),
            _ => None,
        }
    }

    fn header_only_checkpoint(dir: &std::path::Path, fixture: &str) {
        let v = json::parse(fixture).unwrap();
        let (mut header, mut at) = (String::from("{"), 0u64);
        for (name, t) in v.get("tensors").and_then(Value::as_object).unwrap() {
            let (dtype, shape) = (t.as_array().unwrap()[0].as_str().unwrap(), t.as_array().unwrap()[1].as_u64s().unwrap());
            let width = match dtype {
                "F64" | "I64" | "U64" => 8,
                "F32" | "I32" | "U32" => 4,
                "F8_E4M3" | "I8" | "U8" => 1,
                _ => 2,
            };
            let bytes = shape.iter().product::<u64>() * width;
            header +=
                &format!("{}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape:?},\"data_offsets\":[{at},{}]}}", if at == 0 { "" } else { "," }, at + bytes);
            at += bytes;
        }
        header += "}";
        let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
        // (the data a hole on every system, the release's shapes and sizes: Windows makes a file sparse when asked, else its length is written out)
        crate::os::sparse(&f);
        std::io::Write::write_all(&mut f, &(header.len() as u64).to_le_bytes()).unwrap();
        std::io::Write::write_all(&mut f, header.as_bytes()).unwrap();
        f.set_len(8 + header.len() as u64 + at).unwrap();
    }

    /// The bytes the text model of the description `d` holds in bf16: every tensor its layers, its embedding, final norm and head read, at the shape the
    /// description decodes it to (a draft head's and a tower's not counted).
    fn text_bf16(d: &crate::runtime::describe::Described) -> u64 {
        let mut names: std::collections::BTreeSet<&String> = [&d.embed, &d.final_norm].into_iter().chain(d.head.as_ref()).collect();
        let owned: Vec<String> = d.blocks.iter().flatten().flat_map(|(_, s)| s.names()).collect();
        names.extend(owned.iter());
        names.iter().filter_map(|n| d.shapes.get(*n)).map(|s| s.iter().product::<usize>() as u64 * 2).sum()
    }

    /// `fit` of a release of the dynamic route by its recorded header (its files' table beside its config, as a planning directory holds it): on each of
    /// `machines`, the plan chosen (its level, its experts' layers, experts a layer, places a layer and bytes in the computer's memory where they are
    /// there, its cuts and GPUs) or the refusal's words.
    #[allow(clippy::type_complexity)]
    fn release_plans(name: &str, machines: &[&str]) -> Vec<(String, Result<(&'static str, Option<(usize, usize, usize, u64)>, Vec<usize>, Vec<i32>), String>)> {
        let (text, table) = recorded_release(name);
        let dir = model_dir(&format!("released-{name}"), name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let out = machines
            .iter()
            .map(|m| {
                let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{name} on {m}: {e:?}")).plan;
                assert_eq!(plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["penguin"], "{name} on {m}: the row's one level");
                let got = match plan.chosen.as_ref().and_then(|c| c.load.as_ref()) {
                    Some(p) => {
                        let sp = p.spread.as_ref().unwrap_or_else(|| panic!("{name} on {m}: the dynamic route's plan spreads the model"));
                        assert_eq!(sp.host_per_stage.iter().sum::<u64>(), sp.host_bytes, "{name} on {m}");
                        Ok((p.level, p.experts.as_ref().map(|x| (x.layers, x.experts, x.slots, x.ram)), sp.cuts.clone(), sp.devices.clone()))
                    }
                    None => Err(plan.options[0].why.clone().unwrap_or_default()),
                };
                (m.to_string(), got)
            })
            .collect();
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        out
    }

    /// Mistral Large as released, by its recorded header: its products FP8 with fp32 scales a block of 128 under Mistral's name (`X.qscale_weight`), which
    /// its loader reads by the description's scales and holds as released; its vision encoder and its drafter (`mtp_dspark.`) not the model's. 1,060.5 GB
    /// of files (3.4 GB of them the tower, 4.2 GB the drafter), 2,098.7 GB of bf16. `fit` plans its penguin on the dynamic route: on a machine of H100s with
    /// 1,800 GiB of memory its layers cut over two GPUs (at layer 35), its 71 layers of 128 experts (958.7 GiB) in the computer's memory, places of them on
    /// the GPUs; an A100 or an H100 of 80 GB with 200 GiB of memory, and the cards of 16 and 24 GB, hold none: the experts take 958.7 GiB.
    #[test]
    fn a_mistral_large_release_is_planned_from_its_header() {
        use crate::sizes::Part;
        let (text, table) = recorded_release("Mistral-Large-4-1T-A52B");
        assert_eq!(crate::support::family(&text, "m").unwrap(), crate::support::Family::MistralLarge);
        let parts = table.by_part(72);
        assert_eq!((table.total_bytes(), parts[&Part::Vision], parts[&Part::Mtp]), (1_060_548_427_328, 3_408_437_248, 4_199_938_048));
        let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
        assert_eq!((text_bf16(&d), d.desc.mtp.len()), (2_098_714_731_072, 0));
        let plans = release_plans("Mistral-Large-4-1T-A52B", &["8xh100", "h100", "a100-80g", "rtx4090", "rtx4080s"]);
        assert_eq!(plans[0].1, Ok(("penguin", Some((71, 128, 15, 1_029_432_803_328)), vec![35], vec![0, 1])), "{plans:?}");
        for (m, p) in &plans[1..] {
            assert!(p.as_ref().is_err_and(|w| w.contains("they take 958.7 GiB")), "{m}: {p:?}");
        }
    }

    /// Ling as released, by its recorded header: its products FP8 with fp32 scales a block of 128 (`X.weight_scale_inv`), held as released; its vision tower
    /// and its projector not the model's, nor its draft layer (the layer past its 42, which the release runs without). 129.3 GB of files (0.9 GB of them the
    /// tower, 3.1 GB the draft layer), 248.8 GB of bf16; on the GPUs its FP8 matrices take layout H's packs, 9 bits a value on an HBM GPU, so the model
    /// holds more than its files' bytes there (140.9 GB on eight H100s). `fit` plans its penguin on the dynamic route: on a machine of H100s its layers
    /// cut over seven of them, every expert on the GPUs; on one A100 or H100 of 80 GB with 200 GiB of memory, its 40 layers of 512 experts (112.5 GiB) in
    /// the computer's memory with 310 places a layer on the GPU; the cards of 16 and 24 GB with 56 GiB of memory hold none.
    #[test]
    fn a_ling_release_is_planned_from_its_header() {
        use crate::sizes::Part;
        let (text, table) = recorded_release("Ling-3.2-air");
        assert_eq!(crate::support::family(&text, "l").unwrap(), crate::support::Family::Ling);
        let parts = table.by_part(42);
        assert_eq!((table.total_bytes(), parts[&Part::Vision], parts[&Part::Mtp]), (129_263_339_472, 868_497_888, 3_087_373_440));
        let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
        assert_eq!((text_bf16(&d), d.desc.mtp.len(), d.mtp_layers), (248_828_423_104, 1, 1));
        let plans = release_plans("Ling-3.2-air", &["8xh100", "h100", "a100-80g", "rtx4090", "rtx4080s"]);
        assert_eq!(plans[0].1, Ok(("penguin", None, vec![7, 13, 19, 25, 31, 37], vec![0, 1, 2, 3, 4, 5, 6])), "{plans:?}");
        for (m, p) in &plans[1..3] {
            assert_eq!(p, &Ok(("penguin", Some((40, 512, 310, 120_825_446_400)), vec![], vec![0])), "{m}");
        }
        for (m, p) in &plans[3..] {
            assert!(p.as_ref().is_err_and(|w| w.contains("they take 112.5 GiB")), "{m}: {p:?}");
        }
    }

    /// Intern-S2-Mobius as released, by its recorded header: bf16 but its head (fp32), its routers and routed experts in four banks of 2,560 beside its 40
    /// layers, its vision tower and its draft layer left by name. 73.0 GB of files (0.9 GB of them the tower, 1.7 GB the draft layer), 69.3 GB of bf16 in
    /// the text model, each bank counted once: 32.2 billion routed parameters (not the 322 of 40 layers of their own), of which a token reads 1.0 billion
    /// (8 of a bank's 2,560 in each of the 40 layers). A bank and every layer that reads it are one stage, so no layer but the first begins one; the expert
    /// cache's sizes count each bank once, in its first reader's layer (layers 0 to 3), though no bank is kept there. `fit` plans its penguin on one GPU
    /// that holds it whole, 64.7 GiB of weights (its stacked experts counted at their bf16 bytes): an H100 (one of a machine of eight), an A100 of 80 GB,
    /// a DGX Spark; an A6000, two RTX 3090s, an RTX 4090, an RTX 4080 SUPER and an L4 are refused by the bank's words (not cut over GPUs nor kept in the
    /// expert cache). Its lossy levels are saves of each bank's experts a pack an expert, every expert on one GPU: kestrel 28.3 GB of weights, linnet
    /// 24.0, wren 19.7; all three where penguin is planned and on an A6000 (which chooses kestrel), wren alone on two RTX 3090s, an RTX 4090 and an L4
    /// (which choose it), none on an RTX 4080 SUPER.
    #[test]
    fn an_interns2_mobius_release_is_planned_from_its_header() {
        use crate::sizes::Part;
        let name = "Intern-S2-Mobius";
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, "s").unwrap(), crate::support::Family::Qwen35);
        let parts = table.by_part(40);
        let c = mc(&text);
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        assert_eq!((table.total_bytes(), parts[&Part::Vision], parts[&Part::Mtp]), (72_958_512_864, 893_142_496, 1_689_281_536));
        assert_eq!((text_bf16(&d), d.mtp_layers), (69_346_387_200, 1));
        // (a bank's experts once: four banks of 2,560 experts of 2 x 512 x 2,048 and 2,048 x 512 values, 64.4 GB of the 69.3)
        let routed: u64 = 4 * 2560 * (1024 * 2048 + 2048 * 512);
        let banks: u64 =
            d.shapes.iter().filter(|(n, _)| n.contains(".meta_mlp.") && n.contains(".experts.")).map(|(_, s)| s.iter().product::<usize>() as u64 * 2).sum();
        assert_eq!(banks, routed * 2);
        assert_eq!(parts[&Part::RoutedExperts], banks, "the banks' experts are routed experts, beside the layers");
        // (the shape: the banks' routed parameters once, from the config and from the table alike; a token reads 8 of 2,560 in each of 40 layers)
        let sh = Shape::from_model(&c).unwrap();
        assert_eq!((sh.banks, sh.moe_layers, sh.routed), (4, 40, routed as f64));
        assert_eq!((sh.clone().with_table(&table).routed, sh.routed_active()), (routed as f64, 40.0 * 8.0 * 3.0 * 2048.0 * 512.0));
        // (a bank and its readers in one stage: no layer but the first begins one)
        assert_eq!(sizing::stage_starts(&c, 40), std::iter::once(true).chain(std::iter::repeat_n(false, 39)).collect::<Vec<_>>());
        // (the expert cache's sizes: each bank's experts once, in its holder's layer, a place an expert's tiered bytes)
        let src = sizing::release_experts(&table, &c, 40, false).unwrap();
        let tiered = |values: u64| values * 2 * crate::dynamic::split::TIERED_PCT / 100;
        assert_eq!((src.layers(), src.experts, src.all), (4, 2560, 4 * (tiered(2560 * 1024 * 2048) + tiered(2560 * 2048 * 512))));
        assert!(src.moe[..4].iter().all(|&m| m) && !src.moe[4..].contains(&true));
        assert_eq!(src.place, 3 * 2048 * 512 * 2 * crate::dynamic::split::TIERED_PCT / 100);
        let dir = model_dir(&format!("released-{name}"), name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        for m in ["8xh100", "h100", "a100-80g", "dgx-spark", "a6000", "2x3090", "rtx4090", "rtx4080s", "l4"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{m}: {e:?}")).plan;
            assert_eq!(plan.options.iter().map(|o| o.level).collect::<Vec<_>>(), ["penguin", "kestrel", "linnet", "wren"], "{m}");
            // (its lossy levels: saves of each bank's experts a pack an expert, planned on one GPU that holds them, every expert on it: each where its
            // weights and the context have room, else refused in the words of the GPU's room)
            let room = match m {
                "rtx4080s" => 0,
                "2x3090" | "rtx4090" | "l4" => 1,
                _ => 3,
            };
            for (i, o) in plan.options[1..].iter().enumerate() {
                let want = [28_332_948_522u64, 24_002_067_498, 19_671_186_474][i];
                match &o.load {
                    Some(p) => assert!(i >= 3 - room && p.weights == want && p.spread.is_none() && p.experts.is_none(), "{m} {}: {p:?}", o.level),
                    None => assert!(i < 3 - room && o.why.as_deref().is_some_and(|w| w.contains("GiB of GPU memory")), "{m} {}: {:?}", o.level, o.why),
                }
            }
            let penguin = &plan.options[0];
            match m {
                "8xh100" | "h100" | "a100-80g" | "dgx-spark" => {
                    let p = penguin.load.as_ref().unwrap_or_else(|| panic!("{m}: {:?}", penguin.why));
                    let sp = p.spread.as_ref().unwrap();
                    assert_eq!((p.weights, sp.cuts.len(), sp.devices.len(), p.experts.is_none()), (69_522_086_440, 0, 1, true), "{m}");
                    assert_eq!(plan.chosen.as_ref().map(|c| c.level), Some("penguin"), "{m}");
                }
                _ => {
                    let why = penguin.why.as_deref().unwrap_or_default();
                    let words = "needs about 65.2 GiB of GPU memory at penguin on one GPU (its layers read banks of experts";
                    assert!(penguin.load.is_none() && why.contains(words), "{m}: {why}");
                    let chosen = plan.chosen.as_ref().filter(|c| c.load.is_some()).map(|c| c.level);
                    assert_eq!(chosen, [None, Some("wren"), Some("wren"), Some("kestrel")][room], "{m}");
                }
            }
        }
        // (a split asked for is refused by the bank's words: its readers are in every layer after the first)
        let split = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100", "--split", "20", "--devices", "0,1"]));
        let why = split.map(|p| format!("{:?}", p.plan.options[0].why)).unwrap_or_else(|e| e.what);
        assert!(why.contains(crate::runtime::kinds::Moe::BANK_APART_NOT_RUN), "{why}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// AliceAI as released, by its recorded header: bf16, each layer's 512 experts stacked in two tensors, its draft layer (`mtp.`) left by name. 162.6 GB
    /// of files (3.3 GB of them the draft layer), 159.3 GB of bf16 in the text model. `fit` plans its penguin (the row's one level) on the dynamic route:
    /// on a machine of H100s its 48 layers cut over seven of them, every expert on the GPUs; on one A100 or H100 of 80 GB with 200 GiB of memory, its 48
    /// layers of 512 experts (103.7 GiB) in the computer's memory with 311 places a layer on the GPU; on an A6000, 188 places a layer; on two RTX 3090s
    /// its layers cut at layer 24 with 171 places a layer; an RTX 4090, an RTX 4080 SUPER and an L4 hold none: the experts take 103.7 GiB.
    #[test]
    fn an_alice_ai_release_is_planned_from_its_header() {
        use crate::sizes::Part;
        let (text, table) = recorded_release("AliceAI-Foundation-80B-A3B-Base");
        assert_eq!(crate::support::family(&text, "a").unwrap(), crate::support::Family::Ling);
        let parts = table.by_part(48);
        let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
        assert_eq!((table.total_bytes(), parts[&Part::Mtp]), (162_572_866_816, 3_300_943_872));
        assert_eq!((text_bf16(&d), d.desc.mtp.len(), d.mtp_layers), (159_271_914_752, 0, 1));
        let plans = release_plans("AliceAI-Foundation-80B-A3B-Base", &["8xh100", "h100", "a100-80g", "a6000", "2x3090", "rtx4090", "rtx4080s", "l4"]);
        assert_eq!(plans[0].1, Ok(("penguin", None, vec![6, 13, 20, 27, 34, 41], vec![0, 1, 2, 3, 4, 5, 6])), "{plans:?}");
        for (m, p) in &plans[1..3] {
            assert_eq!(p, &Ok(("penguin", Some((48, 512, 311, 120_602_681_616)), vec![], vec![0])), "{m}");
        }
        // (an A6000 or two 3090s with 120 GiB of memory free held the 103.7 GiB of experts with 6 GiB kept; the server's own (6.2 GiB) and a tenth
        // of the machine's memory (13.7 GiB) are now counted, and 123.6 GiB are needed: refused with the parts and the flag)
        for (m, p) in &plans[3..5] {
            let why = p.as_ref().unwrap_err();
            assert!(why.contains("they take 103.7 GiB, and 120.0 GiB is free, where it needs ") && why.contains("--host-margin GIB sets"), "{m}: {why}");
        }
        for (m, p) in &plans[5..] {
            assert!(p.as_ref().is_err_and(|w| w.contains("they take 103.7 GiB")), "{m}: {p:?}");
        }
    }

    /// Inkling 2 as released (Inkling-2-Small-MXFP8, its recorded header): the Ling row's (penguin on the dynamic route by its description). Its small model's
    /// config lowers by its own lowering, the planner's: 4 layers, a ring each, its 14 states (a sliding layer's keys and values side by side, a full
    /// layer's apart, each output's and each feed-forward's convolution). The release's experts are FP8 in stacks of interleaved gate and up rows with a
    /// byte's scale a run of 32, which the loader decodes to bf16 an expert at a time: sized as bf16 stacks are, their scales on no GPU. `fit` plans its
    /// penguin on a machine of H100s, its 48 layers cut over seven of them, 214 places of its 384 experts a layer on the GPUs; one H100 and an RTX 4080
    /// SUPER hold too few of the experts in the computer's memory.
    #[test]
    fn an_inkling2_release_is_planned_from_its_header() {
        let (text, _) = recorded_release("Inkling-2-Small-MXFP8");
        assert_eq!(crate::support::family(&text, "i").unwrap(), crate::support::Family::Ling);
        let small: serde_json::Value = serde_json::from_str(&fixture("inkling2_tiny_manifest.json")).unwrap();
        let low = crate::dynamic::split::lowered_of(&mc(small["config"].as_str().unwrap()), 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((low.layers.len(), low.rings.len(), low.states.len()), (4, 4, 14));
        let (_, table) = recorded_release("Inkling-2-Small-MXFP8");
        crate::dynamic::split::lowered_of(&mc(&text), 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        // (its experts' FP8 stacks decoded to bf16 an expert at a time: sized as a bf16 stack's, their scales on no GPU)
        let decoded = sizing::decoded_stacks(&table);
        assert_eq!(decoded.len(), 2 * 48);
        let dir = model_dir("released-inkling2", "Inkling-2-Small-MXFP8", &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        for m in ["8xh100", "h100", "rtx4080s"] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", m])).unwrap_or_else(|e| panic!("{m}: {e:?}")).plan;
            assert_eq!(plan.options.len(), 1, "{m}: {plan:?}");
            let p = &plan.options[0];
            match m {
                "8xh100" => {
                    let l = p.load.as_ref().unwrap_or_else(|| panic!("{m}: {:?}", p.why));
                    let (sp, x) = (l.spread.as_ref().unwrap(), l.experts.unwrap());
                    assert_eq!((l.weights, &sp.cuts[..], sp.devices.len(), x.slots, x.experts), (1_456_311_891_452, &[6, 13, 20, 27, 34, 41][..], 7, 214, 384));
                }
                _ => {
                    let held = if m == "h100" { "they take 852.9 GiB, and 200.0 GiB is free" } else { "they take 787.3 GiB, and 56.0 GiB is free" };
                    assert!(p.load.is_none() && p.why.as_deref().is_some_and(|w| w.contains(held)), "{m}: {:?}", p.why);
                }
            }
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A.X-K2 as released, by its recorded header: its products FP8 with fp32 scales a block of 128 (`X.weight_scale_inv`), held as released; the gated
    /// norms' two products, the indexer's head weights, the routers, the embedding and the head bf16. 694.4 GB of files, 1,383.4 GB of bf16; no draft
    /// layer and no tower. `fit` plans its penguin (the row's one level) on the dynamic route: on a machine of H100s with 1,800 GiB of memory its 61
    /// layers cut over the eight GPUs, its 60 layers of 256 experts (630.2 GiB) in the computer's memory with 214 places a layer on the GPUs; one A100 or
    /// H100 of 80 GB with 200 GiB of memory, an A6000, two RTX 3090s and the cards of 16 and 24 GB hold none: the experts take 630.2 GiB.
    #[test]
    fn an_axk2_release_is_planned_from_its_header() {
        let (text, table) = recorded_release("A.X-K2");
        assert_eq!(crate::support::family(&text, "a").unwrap(), crate::support::Family::GlmDsa);
        let d = crate::runtime::describe::describe_config(&mc(&text)).unwrap();
        assert_eq!((table.total_bytes(), text_bf16(&d), d.desc.mtp.len(), d.mtp_layers), (694_374_210_752, 1_383_380_462_080, 0, 0));
        let plans = release_plans("A.X-K2", &["8xh100", "h100", "a100-80g", "a6000", "2x3090", "rtx4090", "rtx4080s", "l4"]);
        let cuts = vec![8, 16, 24, 32, 40, 48, 56];
        assert_eq!(plans[0].1, Ok(("penguin", Some((60, 256, 214, 676_622_499_840)), cuts, (0..8).collect())), "{plans:?}");
        for (m, p) in &plans[1..] {
            assert!(p.as_ref().is_err_and(|w| w.contains("they take 630.2 GiB")), "{m}: {p:?}");
        }
    }

    /// dots3.note as released (dots3-note-prev, its recorded header: bf16, its choice biases fp32), by its text model: the files hold 576.9 GB, of which its
    /// encoders and its draft layer (`model.layers.46.`, `model.mtp.`), 17.8 GB, are left by name, and its text model is 559.1 GB of bf16. Its keys and
    /// values a token are its description's: 13 indexed layers' latents of 512 + 64 and their indexers' keys of 128 (with their gates' room), 33 sliding
    /// layers' latents of 1,024 + 64. `fit` plans its penguin (the row's one level) on the dynamic route: on a machine of eight H100s its 46 layers cut
    /// over the eight GPUs, every expert on them; one H100 or A100 of 80 GB and an RTX 4090 hold none of it: the experts the GPU does not hold take more of
    /// the computer's memory than it has free (an H100's machine: 394.9 GiB, where 200 GiB is free).
    #[test]
    fn a_dots3_note_release_is_planned_from_its_header() {
        let name = "dots3-note-prev";
        let (text, table) = recorded_release(name);
        assert_eq!(crate::support::family(&text, name).unwrap(), crate::support::Family::GlmDsa);
        let c = mc(&text);
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        let left = |n: &str| ["vision_encoder.", "audio_encoder.", "model.layers.46.", "model.mtp."].iter().any(|p| n.starts_with(p));
        let unread: u64 = table.rows.iter().filter(|r| left(&r.name)).map(|r| r.bytes).sum();
        assert_eq!((table.total_bytes(), unread, text_bf16(&d)), (576_886_825_984, 17_783_343_872, 559_103_459_072));
        let low = crate::dynamic::split::lowered_of(&c, 8192).unwrap();
        let widths: Vec<usize> = low.rings.iter().map(|r| r.token_bytes() / 2).collect();
        assert_eq!((low.layers.len(), widths.iter().filter(|&&w| w == 576).count(), widths.iter().filter(|&&w| w == 1088).count()), (46, 13, 33), "{widths:?}");
        let plans = release_plans(name, &["8xh100", "h100", "a100-80g", "rtx4090"]);
        assert_eq!(plans[0].1, Ok(("penguin", None, vec![7, 13, 19, 25, 31, 37, 43], (0..8).collect())), "{plans:?}");
        for (m, p) in &plans[1..] {
            assert!(p.as_ref().is_err_and(|w| w.contains("keeps the experts its GPUs do not hold in the computer's memory: they take")), "{m}: {p:?}");
        }
    }

    /// A model of the dynamic route whose files are here (GLM-5.3-Flash, from its real header): `fit` prints the plan `run` loads, with the layers cut over the
    /// GPUs of each machine as their room holds them (each stage's bytes and the route's work and reserve inside its GPU's free memory, every layer in exactly
    /// one stage), and refuses where `run` refuses, in its words.
    #[test]
    fn the_dynamic_route_is_planned_from_the_files() {
        let dir = model_dir("dyn", "GLM-5.3-Flash", &fixture("glm5_next_config.json"));
        header_only_checkpoint(&dir, &fixture("glm5_next_tensors.json"));
        let nl = crate::dynamic::split::config_num(&fixture("glm5_next_config.json"), "num_hidden_layers").unwrap();
        let mut planned_ok = 0;
        for preset in ["rtx4080s", "rtx4090", "2x3090", "a100-80g", "8xh100"] {
            let m = Machine::preset(preset).unwrap();
            let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", preset])).unwrap();
            let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
            let table = crate::sizes::Table::from_dir(&dir).unwrap();
            let direct = sizing::size_dynamic(
                &args(&["run", dir.to_str().unwrap()]),
                &crate::cli::short_name(dir.to_str().unwrap()),
                &table,
                Some(&dir),
                &mc(&fixture("glm5_next_config.json")),
                "GLM-5.3-Flash",
                &devs,
                Some(m.ram_free),
                &|_| false,
            );
            match (f.plan.chosen.as_ref().and_then(|c| c.load.clone()), direct) {
                (Some(got), Ok(want)) => {
                    assert_eq!(got, want, "{preset}");
                    let sp = got.spread.as_ref().unwrap();
                    assert_eq!(sp.devices.len(), sp.cuts.len() + 1, "{preset}: a GPU for each stage");
                    assert!(sp.cuts.windows(2).all(|w| w[0] < w[1]) && sp.cuts.iter().all(|&c| 0 < c && c < nl), "{preset}: cuts {:?}", sp.cuts);
                    // each stage's bytes (the layers' and its half of the rest) inside its GPU's room
                    // (an HBM GPU's FP8 matrices are plain unless the plan codes them; elsewhere coded is their only layout)
                    let hbm = m.devices.iter().any(|d| d.cc.1 == 0 && (8..=10).contains(&d.cc.0));
                    let f8 = if sp.coded || !hbm { crate::dynamic::split::CODED_PCT } else { crate::dynamic::split::PLAIN_PCT };
                    let bf16 = if sp.twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
                    let (per, base) = crate::dynamic::split::layer_bytes_where(&dir, nl, f8, bf16, &|_| true).unwrap();
                    let bounds: Vec<usize> = std::iter::once(0).chain(sp.cuts.iter().copied()).chain(std::iter::once(nl)).collect();
                    let mut total = 0;
                    for (k, w) in bounds.windows(2).enumerate() {
                        let held = per[w[0]..w[1]].iter().sum::<u64>()
                            + if k == 0 { base / 2 } else { 0 }
                            + if k + 1 == sp.devices.len() { base - base / 2 } else { 0 };
                        let d = &m.devices[sp.devices[k] as usize];
                        assert!(
                            held <= crate::plan::dynamic_room_of(d.free),
                            "{preset}: stage {k} holds {held} of {} in room",
                            crate::plan::dynamic_room_of(d.free)
                        );
                        total += held;
                    }
                    assert_eq!(total, got.weights_on_gpu(), "{preset}: the stages hold what the plan says");
                    assert!(got.gpu_total() <= got.free, "{preset}");
                    planned_ok += 1;
                }
                (None, Err(want)) => {
                    let r = f.refusal.as_ref().unwrap_or_else(|| panic!("{preset}: fit plans what run refuses"));
                    assert_eq!((r.what.as_str(), r.code), (want.what.as_str(), want.code), "{preset}");
                }
                (a, b) => panic!("{preset}: fit {a:?}, run {:?}", b.map(|p| p.level)),
            }
        }
        assert!(planned_ok >= 3, "{planned_ok}");
    }

    /// Qwen3.8-Flash-Next at penguin is cut over the GPUs as the route cuts any family's layers, its tables read by rows on the host as its description holds
    /// them (src/dynamic/tables.rs: the n-gram tables and the embedding, none of the GPUs' bytes): a model of the release's shapes whose layers two GPUs hold
    /// between them (its table of n-grams cut to one shard of the release's 128) is planned on two H200s in two stages, each inside its GPU's room without the
    /// tables, and `--split` asking that cut is that plan; one H100 refuses it with the memory it needs. The release itself, from its files' headers: its 95 GiB of
    /// n-gram tables and its embedding are the computer's (they were one layer's on a GPU, more than any holds), so eight H100s hold the rest of it; an RTX 4080
    /// SUPER and an L4 refuse it for the GPU memory its experts need at penguin (every one on the GPU: the family's packs are `qwenserve`'s), the tables not in it.
    #[test]
    fn the_newest_qwen_family_is_cut_over_the_gpus_at_penguin() {
        let text = fixture("qwen4x_config.json");
        let nl = crate::dynamic::split::config_num(&text, "num_hidden_layers").unwrap();
        let released = json::parse(&fixture("qwen4x_tensors.json")).unwrap();
        let host: std::collections::HashSet<String> = crate::dynamic::tables::host_names(&mc(&text)).into_iter().collect();
        let size = |v: &Value, keep: &dyn Fn(&str) -> bool| -> u64 {
            let t = v.get("tensors").and_then(Value::as_object).unwrap();
            t.iter()
                .filter(|(n, _)| keep(n))
                .map(|(_, x)| {
                    let a = x.as_array().unwrap();
                    a[1].as_u64s().unwrap().iter().product::<u64>() * if a[0].as_str() == Some("I64") { 8 } else { 2 }
                })
                .sum()
        };
        // (the release's tables on the host: its 128 shards of n-grams and its embedding, 95.4 and 1.2 GiB)
        assert_eq!(host.len(), 129, "{host:?}");
        assert!(host.contains("model.language_model.embed_tokens.weight") && !host.contains("lm_head.weight"));
        let tables = size(&released, &|n| host.contains(n));
        assert_eq!(tables, 128 * 2_500_012 * 160 * 2 + 248_320 * 2_560 * 2);
        let mut cut = released.clone();
        if let Value::Object(top) = &mut cut {
            for (k, v) in top.iter_mut().filter(|(k, _)| k == "tensors") {
                let Value::Object(t) = v else { panic!("{k}") };
                t.retain(|(n, _)| !n.contains(".ngram_embedding.shard_") || n.ends_with(".shard_0.weight"));
            }
        }
        let dir = model_dir("qx-split", "Qwen3.8-Flash-Next", &text);
        header_only_checkpoint(&dir, &json::to_compact(&cut));
        let h200 = r#"{"name": "NVIDIA H200", "cc": [9, 0], "total_gib": 141, "free_gib": 139.5}"#;
        let two = dir.parent().unwrap().join("2xh200.json");
        std::fs::write(&two, format!(r#"{{"name": "2xh200", "gpus": [{h200}, {h200}], "ram_free_gib": 400}}"#)).unwrap();
        let penguin = format!("{}:penguin", dir.to_str().unwrap());
        let fit = |machine: &str, more: &[&str]| {
            let mut w = vec!["fit", penguin.as_str(), "--machine", machine];
            w.extend(more);
            planned(&args(&w)).unwrap()
        };
        let m = Machine::from_json(&std::fs::read_to_string(&two).unwrap()).unwrap();
        let f = fit(two.to_str().unwrap(), &[]);
        let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
        let sp = p.spread.as_ref().unwrap();
        assert_eq!((p.family, p.level, sp.devices.as_slice(), sp.cuts.len()), ("Qwen3.8-Flash-Next", "penguin", &[0, 1][..], 1));
        assert_eq!(sp.tables, size(&cut, &|n| host.contains(n)), "the cut model's tables, the computer's");
        let bf16 = if sp.twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
        let (per, base) = crate::dynamic::split::layer_bytes_where(&dir, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| !host.contains(n)).unwrap();
        let c = sp.cuts[0];
        for (k, held) in [per[..c].iter().sum::<u64>() + base / 2, per[c..].iter().sum::<u64>() + base - base / 2].into_iter().enumerate() {
            assert!(held <= crate::plan::dynamic_room_of(m.devices[k].free), "stage {k} holds {held}");
        }
        assert_eq!(per.iter().sum::<u64>() + base, p.weights_on_gpu(), "the stages hold the model but its tables");
        assert!(p.gpu_total() <= p.free && p.weights == p.weights_on_gpu() + sp.tables);
        // (the cut asked for is the one loaded: the same plan)
        let asked = fit(two.to_str().unwrap(), &["--split", &c.to_string(), "--devices", "0,1"]);
        assert_eq!(asked.plan.chosen.and_then(|x| x.load), Some(p.clone()));
        let r = fit("h100", &[]).refusal.unwrap();
        assert!(r.what.contains("needs about") && r.what.contains("at penguin"), "{r:?}");
        let rel = model_dir("qx-release", "Qwen3.8-Flash-Next", &text);
        header_only_checkpoint(&rel, &json::to_compact(&released));
        let release = |machine: &str| planned(&args(&["fit", &format!("{}:penguin", rel.to_str().unwrap()), "--machine", machine])).unwrap();
        let f = release("8xh100");
        let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
        let sp = p.spread.as_ref().unwrap();
        assert!(sp.tables == tables && sp.devices.len() > 1 && p.gpu_total() <= p.free, "{p:?}");
        assert!(p.weights_on_gpu() + tables <= size(&released, &|_| true), "the tables are not among the GPUs' bytes");
        let rest = (size(&released, &|_| true) - tables) as f64 / (1u64 << 30) as f64;
        for machine in ["rtx4080s", "l4"] {
            let r = release(machine).refusal.unwrap_or_else(|| panic!("{machine}: planned"));
            let need = r.what.split("needs about ").nth(1).and_then(|w| w.split(" GiB").next()).and_then(|g| g.parse::<f64>().ok()).unwrap();
            // (the GPU memory it asks is the release's but its tables, 238.7 GiB of bf16 (its experts' 229.7 GiB), packed: not the 335.3 GiB of the files)
            assert!(r.what.contains("of GPU memory at penguin") && need > 0.7 * rest && need < rest + 0.1, "{machine}: {r:?}");
        }
        let _ = (std::fs::remove_dir_all(dir.parent().unwrap()), std::fs::remove_dir_all(rel.parent().unwrap()));
    }

    /// The release's codes pack `name` (tests/fixtures/qwen4x_packs.json: glyd/Qwen3.8-Flash-Next-hummingbird's, each layer's count of each format) written as a
    /// pack's meta.json in `dir`, its signs all +1: the planner reads a pack's formats alone.
    fn release_pack(dir: &std::path::Path, name: &str) {
        let v: Value = json::parse(&fixture("qwen4x_packs.json")).unwrap();
        let p = v.get("packs").and_then(|x| x.get(name)).unwrap_or_else(|| panic!("no pack {name}"));
        let hidden = p.get("hidden").and_then(Value::as_u64).unwrap() as usize;
        let mut layers = serde_json::Map::new();
        for (l, counts) in p.get("layers").and_then(Value::as_array).unwrap().iter().enumerate() {
            let Value::Object(c) = counts else { panic!("layer {l}") };
            let f: Vec<&str> = c.iter().flat_map(|(fmt, n)| std::iter::repeat_n(fmt.as_str(), n.as_u64().unwrap() as usize)).collect();
            layers.insert(l.to_string(), serde_json::json!({"file": format!("layer-{l:03}.safetensors"), "s": vec![1; hidden], "f": f}));
        }
        let mut meta =
            serde_json::json!({"format": "glyd-x/1", "hidden": hidden, "intermediate": p.get("intermediate").and_then(Value::as_u64), "layers": layers});
        if let Some(q) = p.get("q").and_then(Value::as_u64) {
            meta["q"] = q.into();
        }
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("meta.json"), meta.to_string()).unwrap();
    }

    /// The release's codes packs beside its shapes (its config and its files' headers) at the hummingbird level (`ExpertCache::Codes`): `fit` plans the RTX 4080
    /// SUPER (16 GB) and the L4 (24 GB) with each pack (precise-v2, best-v2, fast) on one GPU, the always-on matrices and places a layer of the pack's largest
    /// expert on it, every expert of the model's layers in the computer's memory as the pack's files mapped (the L4's 14 GiB free holds part of them, the files the
    /// rest), within the GPU's free memory; the plan `run` loads (one GPU, its places, the pack's bytes beside: `split::open_plan`). Penguin, every expert on the
    /// GPU, stays refused there, and with no level asked `fit` takes the hummingbird level.
    #[test]
    fn the_newest_qwen_familys_packs_are_planned_on_16_and_24_gb_cards() {
        let text = fixture("qwen4x_config.json");
        let nl = crate::dynamic::split::config_num(&text, "num_hidden_layers").unwrap();
        let dir = model_dir("qx-packs", "Qwen3.8-Flash-Next", &text);
        header_only_checkpoint(&dir, &fixture("qwen4x_tensors.json"));
        let hb = format!("{}:hummingbird", dir.to_str().unwrap());
        for pack in ["precise-v2", "best-v2", "fast"] {
            release_pack(&dir.join("pack"), pack);
            let cb = crate::cb_pack::CbPack::open_dims(&dir.join("pack"), 2560, 640).unwrap();
            let (place, held) = ((0..nl).map(|l| cb.place_bytes(l)).max().unwrap() as u64, (0..nl).map(|l| cb.layer_bytes(l) as u64).sum::<u64>());
            for machine in ["rtx4080s", "l4"] {
                let f = planned(&args(&["fit", &hb, "--machine", machine])).unwrap();
                let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{pack} on {machine}: {:?}", f.refusal));
                let (sp, c) = (p.spread.as_ref().unwrap(), p.experts.unwrap());
                let m = Machine::preset(machine).unwrap();
                assert_eq!(
                    (p.family, p.level, sp.devices.as_slice(), sp.cuts.len(), sp.experts_per_layer),
                    ("Qwen3.8-Flash-Next", "hummingbird", &[0][..], 0, 512)
                );
                assert!(c.slots >= 1 && c.slots < 512 && sp.places == [c.slots], "{pack} on {machine}: {} places a layer", c.slots);
                assert_eq!((sp.host_bytes, sp.gpu_bytes - (nl * c.slots) as u64 * place), (held, p.weights - held - sp.tables), "{pack} on {machine}");
                assert!(p.gpu_total() <= p.free && p.free == m.devices[0].free, "{pack} on {machine}: {p:?}");
                // (one more place a layer does not fit)
                assert!(p.gpu_total() + nl as u64 * place > p.free, "{pack} on {machine}: room for more places");
                assert_eq!(
                    c.ram,
                    held.min(host_holds(m.ram_free - margin_of(Some(m.ram_total), None))),
                    "{pack} on {machine}: the computer's memory holds what it can"
                );
                eprintln!(
                    "{pack} on {machine}: {} places a layer of {:.2} MB, {:.2} GiB on the GPU of {:.2} free, {:.2} GiB of experts ({:.2} in memory)",
                    c.slots,
                    place as f64 / 1e6,
                    (p.gpu_total() - p.reserve) as f64 / (1u64 << 30) as f64,
                    p.free as f64 / (1u64 << 30) as f64,
                    held as f64 / (1u64 << 30) as f64,
                    c.ram as f64 / (1u64 << 30) as f64
                );
                let penguin = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", machine])).unwrap();
                assert!(penguin.refusal.is_some_and(|r| r.what.contains("needs about")), "{pack} on {machine}: penguin planned");
                let any = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap();
                assert_eq!(any.plan.chosen.map(|c| c.level), Some("hummingbird"), "{pack} on {machine}");
            }
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// The release's shapes and its precise-v2 pack beside them (a planning directory: headers, no bytes), its config, its table and its pack.
    fn qx_release(tag: &str) -> (std::path::PathBuf, ModelConfig, crate::sizes::Table, std::path::PathBuf) {
        let text = fixture("qwen4x_config.json");
        let dir = model_dir(tag, "Qwen3.8-Flash-Next", &text);
        header_only_checkpoint(&dir, &fixture("qwen4x_tensors.json"));
        release_pack(&dir.join("pack"), "precise-v2");
        let table = crate::sizes::Table::from_dir(&dir).unwrap();
        (dir.clone(), mc(&text), table, dir.join("pack"))
    }

    /// A GPU of `gib` GiB free, numbered `ordinal`, in a computer of `host` bytes free.
    fn free_gpu(ordinal: i32, gib: u64, host: u64) -> Target {
        Target { ordinal, name: format!("GPU of {gib} GiB"), cc: (8, 9), total: gib << 30, free: gib << 30, host: Some(host), cublas: None }
    }

    /// A codes pack's plan is the one expert-cache rule's (`expert_cache_with` of the pack's source, `codes_experts`, as every other source's): `run`'s places
    /// are the rule's on the GPU's room past its floor and the scratch, beside the users' keys, values and states; a computer whose memory holds less than a
    /// token's experts in every layer is refused by the rule in words (the plan's own rule planned it, reading every expert from the disk); over two GPUs named
    /// (Ibis's server's `--gpus 0,1`) the rule cuts the layers where one GPU leaves fewer places, each part its own places and its share of one sequence; the
    /// cut and the places asked (`--split`, `--places`) are held, or refused in the plan's words.
    #[test]
    fn a_codes_packs_plan_is_the_one_expert_cache_rules() {
        let (dir, c, table, pack) = qx_release("qx-rule");
        let row = crate::support::row_named("Qwen3.8-Flash-Next").unwrap();
        let name = "Qwen3.8-Flash-Next";
        let nl = c.num("num_hidden_layers").unwrap();
        let host = 64u64 << 30;
        let l4 = [free_gpu(0, 22, host)];
        let p = sizing::codes_plan(&args(&["serve", name, "--users", "4"]), name, &table, &c, row, &pack, &l4, Some(host)).unwrap();
        let cb = crate::cb_pack::CbPack::open_dims(&pack, 2560, 640).unwrap();
        let src = sizing::codes_experts(&crate::dynamic::tables::off_gpu(&table, &c).0, &c, &cb, nl, crate::dynamic::split::TIERED_PCT, None).unwrap();
        let mut kv = vec![0; nl];
        kv[0] = p.kv;
        let room = [(0, (22u64 << 30) - CONTEXT_FLOOR - sizing::CACHE_SCRATCH)];
        let ask = sizing::CacheAsk { least: Some(1), ..Default::default() };
        let rule = sizing::expert_cache_with(&src, ask, &room, &kv, Some(host)).unwrap();
        let sp = p.spread.as_ref().unwrap();
        assert_eq!((p.users, &sp.places, &sp.cuts, rule.cuts.len()), (4, &rule.places, &Vec::new(), 0));
        assert!(p.gpu_total() <= p.free && rule.places[0] > 1 && rule.places[0] < 512, "{p:?}");
        // (a computer of too little memory for a token's experts in every layer: the rule refuses it)
        let r = sizing::codes_plan(&args(&["run", name]), name, &table, &c, row, &pack, &l4, Some(HOST_MARGIN + (1 << 20))).unwrap_err();
        assert!(r.what.contains("keeps at least") && r.what.contains("in the computer's memory"), "{r:?}");
        // (two GPUs of 8 GiB named: the layers cut over them by the rule, each part its places, one sequence at a time)
        let ask = |split: Option<Vec<usize>>, places: Option<usize>| sizing::CodesAsk {
            ctx: 8192,
            users: 4,
            served: true,
            chunk: 1024,
            layout: crate::weights::Layout::Int4,
            hi: None,
            sides: Vec::new(),
            cut: true,
            split,
            places,
            host_memory: None,
        };
        let two = [free_gpu(0, 8, host), free_gpu(1, 8, host)];
        let plan = |k: &sizing::CodesAsk| sizing::codes_plan_with(name, &table, &c, row, &pack, &two, Some(host), k);
        let cut = plan(&ask(None, None)).unwrap();
        let s = cut.spread.as_ref().unwrap();
        assert!(s.cuts.len() == 1 && s.devices == [0, 1] && s.places.len() == 2 && s.places.iter().all(|&x| x >= 1), "{s:?}");
        assert!(cut.users == 1 && cut.layout == crate::weights::Layout::Int4 && cut.gpu_total() <= cut.free && cut.free == 16 << 30, "{cut:?}");
        // (the cut asked and the places asked held; more places than the GPUs hold refused in the plan's words)
        let at = plan(&ask(Some(vec![30]), Some(3))).unwrap();
        assert_eq!((at.spread.as_ref().unwrap().cuts.clone(), at.spread.as_ref().unwrap().places.clone()), (vec![30], vec![3, 3]));
        let r = plan(&ask(None, Some(500))).unwrap_err();
        assert!(r.what.contains("no room for 500 places a layer"), "{r:?}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// GLYD_ENGINE_BATCH_PREFILL (a product's switch: at 0 prompts run one a pass and no finished sequence is kept) is read in one place, which the engine's
    /// steps, the plan's sequences and the checks share (`dynamic::batch_prefill`): `fit --users 8` plans what `serve --users 8` does with it at 0 and at 1,
    /// and each sequence's states have a copy at its mark at 1 alone. On a model with states, the release's shapes with its codes pack (planned as `glyd serve`
    /// and Ibis's server plan it).
    #[test]
    fn fit_and_serve_plan_alike_with_the_batch_prefill_switch_at_0_and_1() {
        let (dir, c, table, pack) = qx_release("qx-switch");
        let row = crate::support::row(crate::support::Family::FlashNext);
        let host = 64u64 << 30;
        let devs = [free_gpu(0, 22, host)];
        let model = dir.to_str().unwrap();
        let plan = |cmd: &str, on: bool| {
            crate::dynamic::BATCH_PREFILL_ASKED.with(|a| a.set(Some(on)));
            let a = args(&[cmd, model, "--users", "8", "--context", "4096"]);
            let p = sizing::codes_plan(&a, "m", &table, &c, row, &pack, &devs, Some(host));
            crate::dynamic::BATCH_PREFILL_ASKED.with(|a| a.set(None));
            p.unwrap_or_else(|r| panic!("{cmd} at {on}: {}", r.what))
        };
        let (off, on) = (plan("serve", false), plan("serve", true));
        assert_eq!(plan("fit", false), off, "the switch at 0");
        assert_eq!(plan("fit", true), on, "the switch at 1");
        assert_eq!((off.users, on.users), (8, 8));
        assert!(off.kv < on.kv, "the marks' copies at 1 alone: {} and {}", off.kv, on.kv);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// Ibis's server (`qwenserve`) loads by its plan (`qwen4x::serve_plan`, the planned route's rule): its users and context, the always-on matrices at its
    /// level (four bits: more places than the lossless layout leaves on the same GPU), `--places` held; a GPU named twice shares its memory between its two
    /// parts; a GPU too small, and a cut that does not name a layer for each GPU after the first, refused in words.
    #[test]
    fn ibis_server_loads_by_its_plan() {
        let (dir, _, _, pack) = qx_release("qx-serve");
        let host = 64u64 << 30;
        let words = |more: &[&str]| -> crate::args::Args {
            let mut w = vec!["qwenserve", dir.to_str().unwrap(), pack.to_str().unwrap(), "--port", "8080"];
            w.extend(more);
            args(&w)
        };
        let serve_for = |users: usize, a: &crate::args::Args, devs: &[Target], layout: crate::weights::Layout| {
            let form = crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Precise, sides: Vec::new(), layout, hi: None };
            crate::dynamic::qwen4x::serve_plan(&dir, &ModelConfig::load(&dir).unwrap(), &pack, &form, a, (32768, users, 1024), devs, Some(host))
        };
        let serve = |a: &crate::args::Args, devs: &[Target], layout: crate::weights::Layout| serve_for(4, a, devs, layout);
        let l4 = [free_gpu(0, 22, host)];
        let p = serve(&words(&[]), &l4, crate::weights::Layout::Int4).unwrap();
        let sp = p.spread.as_ref().unwrap();
        assert_eq!((p.users, p.context, p.chunk, p.layout, p.level, sp.cuts.len()), (4, 32768, 1024, crate::weights::Layout::Int4, "hummingbird", 0));
        assert!(p.gpu_total() <= p.free && sp.places[0] >= 1, "{p:?}");
        let lossless = serve(&words(&[]), &l4, crate::weights::Layout::Tiered).unwrap();
        assert!(lossless.spread.as_ref().unwrap().places[0] < sp.places[0], "{lossless:?}");
        let held = serve(&words(&["--places", "7"]), &l4, crate::weights::Layout::Int4).unwrap();
        assert_eq!(held.spread.as_ref().unwrap().places, [7]);
        // (sixteen users, past the release's eight: the plan holds them where the GPU does (a 48 GiB one), and names the most a 22 GiB one holds)
        assert_eq!(serve_for(16, &words(&[]), &[free_gpu(0, 48, host)], crate::weights::Layout::Int4).unwrap().users, 16);
        let r = serve_for(16, &words(&[]), &l4, crate::weights::Layout::Int4).unwrap_err().msg;
        assert!(r.contains("Ask for fewer users (--users "), "{r}");
        // (one GPU named twice: two parts, each half of its memory past the floor)
        let twice = serve(&words(&["--split", "24"]), &[free_gpu(0, 22, host), free_gpu(0, 22, host)], crate::weights::Layout::Int4).unwrap();
        let t = twice.spread.as_ref().unwrap();
        assert!(t.cuts == [24] && t.devices == [0, 0] && twice.users == 1 && twice.free == 22 << 30 && twice.gpu_total() <= twice.free, "{twice:?}");
        // (two GPUs with none named, as `http` plans with none named: the model whole on the one with the most room, GPU 1 here, as `fit` and `serve` plan the
        // pack; on a machine of two RTX A6000s `qwenserve` planned on GPU 0 and `fit` on GPU 1, 2026-11-26)
        let two = [free_gpu(0, 22, host), free_gpu(1, 40, host)];
        let both = serve(&words(&[]), &two, crate::weights::Layout::Int4).unwrap();
        let b = both.spread.as_ref().unwrap();
        assert!(b.cuts.is_empty() && b.devices == [1] && both.free == 40 << 30, "{both:?}");
        assert_eq!(serve(&words(&["--gpus", "0,1"]), &two, crate::weights::Layout::Int4).unwrap().spread.unwrap().devices.len(), 2, "named: cut over both");
        // (too small a GPU, and a cut of no layer for the second GPU: refused in words)
        let r = serve(&words(&[]), &[free_gpu(0, 2, host)], crate::weights::Layout::Int4).unwrap_err().msg;
        assert!(r.contains("no room for a place a layer for its experts") && r.contains("Ask for less context"), "{r}");
        let r = serve(&words(&["--split", "24"]), &l4, crate::weights::Layout::Int4).unwrap_err().msg;
        assert!(r.contains("--split 24: 0 first layers in order"), "{r}");
        // (a GPU that holds one user's context and places but not four's: the refusal names the most users it holds)
        let int4 = crate::weights::Layout::Int4;
        let g = (2..24).find(|&g| serve_for(1, &words(&[]), &[free_gpu(0, g, host)], int4).is_ok()).unwrap();
        let four = (g..24).find(|&g| serve(&words(&[]), &[free_gpu(0, g, host)], int4).is_ok()).unwrap();
        assert!(four > g, "one user and four fit from {g} GiB");
        let r = serve(&words(&[]), &[free_gpu(0, four - 1, host)], int4).unwrap_err().msg;
        assert!(r.contains("Ask for fewer users (--users "), "{r}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// Ibis's server's `--hi` is planned where the loader puts it (`Placing::hi`): the release's attention blocks' own matrices and its LM head
    /// (`Described::attention_and_head`: the head and each full-attention layer's q, k, v, o and indexer products, nothing of a Gated DeltaNet layer, a gated
    /// residual or the experts) at the second layout's share of their bf16 bytes, every other at the layout's; the default form's plan (four bits, five for
    /// those) holds those bytes more and no more places than four bits alone. The plan opens the sidecars the form names (`--no-side`: none).
    #[test]
    fn ibis_server_plans_its_second_layout_and_sidecars() {
        use crate::weights::Layout::{Int4, Int5};
        let (dir, c, table, pack) = qx_release("qx-hi");
        let (nl, every) = (c.num("num_hidden_layers").unwrap(), c.num("full_attention_interval").unwrap());
        let names = crate::runtime::describe::describe_config(&c).unwrap().attention_and_head();
        let products: Vec<&String> = names.iter().filter(|n| n.ends_with("_proj.weight") || *n == "lm_head.weight").collect();
        assert_eq!(products.len(), nl / every * 5 + 1, "{products:?}");
        assert!(names.contains("lm_head.weight") && names.iter().all(|n| n == "lm_head.weight" || n.contains(".self_attn.")), "{names:?}");
        let cb = crate::cb_pack::CbPack::open_dims(&pack, 2560, 640).unwrap();
        let on_gpu = crate::dynamic::tables::off_gpu(&table, &c).0;
        let (p4, p5) = (sizing::layout_pct(Int4), sizing::layout_pct(Int5));
        let always = |hi| {
            let s = sizing::codes_experts(&on_gpu, &c, &cb, nl, p4, hi).unwrap();
            s.dense.iter().sum::<u64>() + s.base
        };
        let matrix = |r: &crate::sizes::Row| r.dtype == "BF16" && r.shape.len() == 2 && r.shape.iter().all(|&d| d >= 256);
        let more: u64 = on_gpu.rows.iter().filter(|r| names.contains(&r.name) && matrix(r)).map(|r| r.bytes * p5 / 100 - r.bytes * p4 / 100).sum();
        assert!(more > 100 << 20 && always(Some((p5, &names))) == always(None) + more, "{more}");
        let host = 64u64 << 30;
        let a = args(&["qwenserve", dir.to_str().unwrap(), pack.to_str().unwrap(), "--port", "8080"]);
        let plan = |hi, sides: Vec<std::path::PathBuf>| {
            let form = crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Fast, sides, layout: Int4, hi };
            crate::dynamic::qwen4x::serve_plan(&dir, &c, &pack, &form, &a, (32768, 4, 1024), &[free_gpu(0, 22, host)], Some(host)).unwrap()
        };
        let (with, without) = (plan(Some(Int5), Vec::new()), plan(None, Vec::new()));
        assert_eq!(with.weights, without.weights + more);
        assert!(with.spread.as_ref().unwrap().places[0] <= without.spread.as_ref().unwrap().places[0]);
        // (the Monitor's places, as v0.34.2's server gave them: the plan's places a layer and their GB, a place the pack's largest expert)
        let form = crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Fast, sides: Vec::new(), layout: Int4, hi: Some(Int5) };
        let sp = with.spread.as_ref().unwrap();
        let (gb, per) = crate::dynamic::qwen4x::monitor_places(sp, &c, &pack, &form).unwrap();
        let place = (0..nl).map(|l| cb.place_bytes(l)).max().unwrap();
        assert!(per == sp.places[0] && per > 0 && (gb - (per * nl * place) as f64 / 1e9).abs() < 1e-9, "{gb} GB, {per} a layer");
        // (a sidecar the form names is opened: one that is not there is refused, none is the pack's own)
        let r = crate::dynamic::qwen4x::serve_plan(
            &dir,
            &c,
            &pack,
            &crate::dynamic::qwen4x::Form { mode: crate::qwen4x::PackMode::Fast, sides: vec![pack.join("hot")], layout: Int4, hi: None },
            &a,
            (32768, 4, 1024),
            &[free_gpu(0, 22, host)],
            Some(host),
        );
        assert!(r.unwrap_err().msg.contains("meta.json"));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// The tables read by rows (an n-gram block's: DeepSeek-V4.1's Engram tables, Qwen3.8-Flash-Next's n-gram tables) are not parameters a token reads: `fit`'s
    /// line counts them apart from the active ones, every other model's figure as it was (GLM-5.3, no such tables).
    #[test]
    fn tables_read_by_rows_are_not_active_parameters() {
        let line = |name: &str, preset: &str, text: &str, table: &crate::sizes::Table| -> (Shape, String) {
            let dir = model_dir("tables-active", name, text);
            table.write(&dir.join(crate::sizes::GGUF_TENSORS));
            let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", preset])).unwrap();
            let t = super::text(name, &f.shape, &f.machine, &f.plan);
            let _ = std::fs::remove_dir_all(&dir);
            eprintln!("{}", t.lines().next().unwrap());
            (f.shape, t.lines().next().unwrap().to_string())
        };
        let (text, table) = recorded_release("DeepSeek-V4.1-Flash-1017");
        let (sh, l) = line("DeepSeek-V4.1-Flash-1017", "8xh100", &text, &table);
        // (its two Engram tables in FP8, a byte a parameter; their block scales carried)
        assert_eq!(sh.tables, (98_305_579_008u64 + 98_308_270_592) as f64);
        assert!((sh.active() - (sh.params() - sh.routed + sh.routed_active() - sh.tables)).abs() < 1.0);
        let want = format!("({:.1}B of them tables a token reads a few rows of), {:.1}B active", sh.tables / 1e9, sh.active() / 1e9);
        assert!(l.contains(&format!("MoE, {:.1}B parameters {want}", sh.params() / 1e9)) && !l.contains("227.7B active"), "{l}");
        let (sh, l) = line("GLM-5.3", "8xh100", &fixture("glm_moe_dsa_config.json"), &glm53_table());
        assert!(sh.tables == 0.0 && !l.contains("tables"), "{l}");
        assert!(l.contains(&format!("{:.1}B active", (sh.params() - sh.routed + sh.routed_active()) / 1e9)), "{l}");
        // (Qwen3.8-Flash-Next's n-gram tables: the same kind, the same count)
        let qx = fixture("qwen4x_config.json");
        let names = crate::dynamic::tables::ngram_names(&mc(&qx));
        assert!(!names.is_empty() && names.iter().all(|n| n.contains("ngram")), "{names:?}");
        let (dir, ..) = qx_release("tables-active-qx");
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "l4"])).unwrap();
        let l = super::text("Qwen3.8-Flash-Next", &f.shape, &f.machine, &f.plan).lines().next().unwrap().to_string();
        eprintln!("{l}");
        assert!(f.shape.tables > 0.0 && l.contains(&format!("{:.1}B active", f.shape.active() / 1e9)), "{l}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A plan never holds silently less than asked: `fit --users 4` of DeepSeek-V4.1 on eight H100s (its layers in stages over GPUs, which hold one sequence
    /// here) plans one sequence, and says so in words; a plan that holds the users asked says nothing.
    #[test]
    fn a_staged_plan_says_it_holds_one_sequence() {
        let (text, table) = recorded_release("DeepSeek-V4.1-Flash-1017");
        let dir = model_dir("staged-users", "DeepSeek-V4.1-Flash-1017", &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", "8xh100", "--users", "4"])).unwrap();
        let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
        assert!(lp.users == 1 && !lp.spread.as_ref().unwrap().cuts.is_empty(), "{lp:?}");
        assert_eq!(
            super::users_note(4, &lp).as_deref(),
            Some(
                "the plan holds 1 of the 4 users asked for at once: its layers in stages over GPUs hold one sequence here (every user's does not fit beside \
                 them, or its stages run one sequence at a time)"
            )
        );
        assert_eq!(super::users_note(1, &lp), None);
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        let (qdir, _, _, _) = qx_release("staged-users-qx");
        let f = planned(&args(&["fit", &format!("{}:hummingbird", qdir.to_str().unwrap()), "--machine", "l4", "--users", "4"])).unwrap();
        let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap();
        assert_eq!((lp.users, super::users_note(4, &lp)), (4, None));
        let _ = std::fs::remove_dir_all(qdir.parent().unwrap());
    }

    /// #614: a model cut into stages holds every user's sequence where they fit beside the stages (each stage each user's keys, values and states of its layers,
    /// `Dyn::add_seqs`), and one where they do not, which it says. Qwen3.5-9B at penguin on two 16 GB GeForce cards (a machine of no peer access, made up):
    /// for 4 users its two stages hold 4 sequences, four times one's bytes at the same context; for 64 they hold one, and `fit` says why.
    #[test]
    fn stages_hold_every_users_sequence_where_they_fit() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let dir = model_dir("staged-many", "Qwen3.5-9B", &json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap()));
        header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.5-9B").unwrap());
        let gpu = serde_json::json!({"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16});
        let machine = dir.parent().unwrap().join("2x4080s.json");
        std::fs::write(&machine, serde_json::json!({"name": "2x4080s", "ram_free_gib": 56, "gpus": [gpu.clone(), gpu]}).to_string()).unwrap();
        let plan = |users: &str| -> LoadPlan {
            let words = ["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", machine.to_str().unwrap(), "--context", "8192", "--users", users];
            let f = planned(&args(&words)).unwrap();
            f.plan.chosen.and_then(|c| c.load).unwrap_or_else(|| panic!("{users} users: {:?}", f.refusal))
        };
        let (one, four, many) = (plan("1"), plan("4"), plan("64"));
        for lp in [&one, &four, &many] {
            assert!(lp.spread.as_ref().is_some_and(|s| s.cuts.len() == 1 && s.devices == vec![0, 1] && !s.across), "{lp:?}");
        }
        assert_eq!((one.users, four.users, four.kv, four.context), (1, 4, 4 * one.kv, one.context));
        assert_eq!(super::users_note(4, &four), None);
        assert_eq!(many.users, 1);
        assert!(super::users_note(64, &many).is_some_and(|n| n.contains("its layers in stages over GPUs hold one sequence here")));
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// ERNIE 5.5 as released, by its recorded header (bf16: no stored form), planned as `fit` plans it from its files' headers, its DSpark drafter left
    /// (`sizes::Part::Mtp`: `model.mtp.`): the files hold 599.6 GB, the model without the drafter's 40.0 GB is 559.6 GB of bf16, and penguin holds it in
    /// 403.2 GB (375.5 GiB, 11.5 bits a weight), its only level. `fit` plans it on a machine of eight H100s, its 43 layers cut into stages over seven of
    /// them, every expert on the GPUs, at the row's 8,192 tokens of context; one GPU of 16, 24 or 80 GB holds no level (the row keeps no expert in the
    /// computer's memory: its loader takes no expert cache).
    #[test]
    fn ernie_as_released_is_planned_from_its_header() {
        let name = "ERNIE-5.5-Flash-Preview-BF16";
        let (text, table) = recorded_release(name);
        let nl = mc(&text).num("num_hidden_layers").unwrap();
        let drafter = |r: &&crate::sizes::Row| crate::sizes::classify(&r.name, nl) == crate::sizes::Part::Mtp;
        assert!(table.rows.iter().filter(drafter).all(|r| r.name.starts_with("model.mtp.")));
        assert!(table.rows.iter().all(|r| matches!(r.dtype.as_str(), "BF16" | "F32")), "bf16 as released, its small tensors fp32");
        let files: u64 = table.rows.iter().map(|r| r.bytes).sum();
        let draft: u64 = table.rows.iter().filter(drafter).map(|r| r.bytes).sum();
        assert_eq!((nl, files, files - draft), (43, 599_573_371_912, 559_608_086_636));
        let dir = model_dir("ernie-release", name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        for (machine, free) in [("rtx4080s", "15.2"), ("rtx4090", "23.0"), ("a100-80g", "79.0"), ("h100", "79.0")] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert!(plan.chosen.is_none() && plan.options.len() == 1 && plan.options[0].level == "penguin", "{machine}: {plan:?}");
            let want = format!("{name} needs about 375.6 GiB of GPU memory at penguin, and the 1 GPU here have {free} GiB free");
            assert_eq!(plan.options[0].why.as_deref(), Some(want.as_str()), "{machine}");
        }
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100"])).unwrap();
        let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
        let sp = lp.spread.as_ref().unwrap();
        assert_eq!((lp.kind, lp.family, lp.level, lp.context, lp.weights, lp.experts), (Kind::Dynamic, "ERNIE 5.5", "penguin", 8192, 403_158_778_464, None));
        assert_eq!((&sp.cuts[..], &sp.devices[..], sp.host_bytes, sp.across), (&[7, 13, 19, 25, 31, 37][..], &[0, 1, 2, 3, 4, 5, 6][..], 0, false));
        assert!(lp.gpu_total() <= lp.free, "{lp:?}");
        let t = super::text(name, &f.shape, &f.machine, &f.plan);
        assert!(t.contains("Plan: penguin (11.5 bits) · split over GPUs 0, 1, 2, 3, 4, 5, 6 · 8192 tokens of context"), "{t}");
        assert!(
            t.contains("375.5 GiB of weights on the GPU") && t.contains("stages from layer [0, 7, 13, 19, 25, 31, 37] on GPUs [0, 1, 2, 3, 4, 5, 6]"),
            "{t}"
        );
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// Hunyuan as released (Hy4 Flash, its recorded header: bf16, no stored form), planned as `fit` plans it from its files' headers: the files hold 440.5
    /// GB, of which the n-gram memory's four tables are 126.7 GB, held on the host (the checkpoint's files mapped, 118.0 GiB), and 311.2 GB of bf16 the
    /// text model's rest (the vision tower's and the drafter's layers, `vit.layers.` and `model.dfly_layers.`, 2.6 GB, are not counted as its layers).
    /// Penguin, its only level, holds that on the GPUs in 307.3 GB (286.2 GiB): its routed experts, stacked a tensor a layer, are counted at their bf16
    /// bytes, as no matrix the planner counts packed (the loader packs them lossless). `fit` plans it on a machine of eight H100s, its 42 layers cut into
    /// stages over seven of them, every expert on the GPUs, at the row's 8,192 tokens of context; one GPU of 16, 24 or 80 GB holds no level.
    #[test]
    fn hunyuan_as_released_is_planned_from_its_header() {
        let name = "Hy4-flash";
        let (text, table) = recorded_release(name);
        let c = mc(&text);
        let nl = c.num("num_hidden_layers").unwrap();
        assert!(table.rows.iter().all(|r| matches!(r.dtype.as_str(), "BF16" | "F32" | "I32")), "bf16 as released, its small tensors fp32");
        let files: u64 = table.rows.iter().map(|r| r.bytes).sum();
        let (on_gpu, tables) = crate::dynamic::tables::off_gpu(&table, &c);
        let (per, base) = on_gpu.per_layer(nl, &|_| true, &|r| r.bytes);
        let left = |r: &&crate::sizes::Row| {
            (r.name.starts_with("vit.") || r.name.starts_with("model.dfly_layers."))
                && !matches!(crate::sizes::classify(&r.name, nl), crate::sizes::Part::Vision | crate::sizes::Part::Mtp)
        };
        let counted: u64 = table.rows.iter().filter(left).map(|r| r.bytes).sum();
        assert_eq!((nl, files, tables, per.iter().sum::<u64>() + base, counted), (42, 440_520_833_910, 126_721_231_872, 311_174_970_452, 0));
        let dir = model_dir("hunyuan-release", name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        for (machine, free) in [("rtx4080s", "15.2"), ("rtx4090", "23.0"), ("a100-80g", "79.0"), ("h100", "79.0")] {
            let plan = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap().plan;
            assert!(plan.chosen.is_none() && plan.options.len() == 1 && plan.options[0].level == "penguin", "{machine}: {plan:?}");
            let want = format!("{name} needs about 286.6 GiB of GPU memory at penguin, and the 1 GPU here have {free} GiB free");
            assert_eq!(plan.options[0].why.as_deref(), Some(want.as_str()), "{machine}");
        }
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "8xh100"])).unwrap();
        let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{:?}", f.refusal));
        let sp = lp.spread.as_ref().unwrap();
        assert_eq!((lp.kind, lp.family, lp.level, lp.context, lp.experts), (Kind::Dynamic, "Hunyuan", "penguin", 8192, None));
        assert_eq!((lp.weights, lp.weights_on_gpu(), lp.weights - lp.weights_on_gpu()), (433_985_212_870, 307_263_980_998, tables));
        assert_eq!((&sp.cuts[..], &sp.devices[..], sp.host_bytes, sp.across), (&[7, 13, 19, 25, 31, 37][..], &[0, 1, 2, 3, 4, 5, 6][..], 0, false));
        assert!(lp.gpu_total() <= lp.free, "{lp:?}");
        let t = super::text(name, &f.shape, &f.machine, &f.plan);
        assert!(t.contains("Plan: penguin (15.8 bits) · split over GPUs 0, 1, 2, 3, 4, 5, 6 · 8192 tokens of context"), "{t}");
        assert!(t.contains("286.2 GiB of weights on the GPU") && t.contains("its tables read by rows (118.0 GiB) from the checkpoint's files"), "{t}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// LongCat-Flash as released (LongCat-Flash-Chat, its recorded header: bf16, its routers fp32; its config names no model type and counts its layers
    /// as `num_layers`, each five blocks), planned as `fit` plans it from its files' headers: the files hold 1,124.0 GB, of which the draft layer
    /// (`model.mtp.`) is 2.4 GB, and the text model 1,121.3 GB of bf16, 560.7B parameters of which a token reads 32.2B. Its keys and values a token are
    /// its description's, two latent attentions a layer: 56 rings of 576 values, in the planner's estimate (`Shape`) too. Penguin, its only level, needs
    /// about 752.7 GiB of GPU memory: no machine of the presets holds it (eight H100s have 632.0 GiB free), and the row keeps no expert in the computer's
    /// memory (the expert cache does not place its identity experts), so `fit` plans none and says so.
    #[test]
    fn longcat_as_released_is_sized_from_its_header() {
        let name = "LongCat-Flash-Chat";
        let (text, table) = recorded_release(name);
        let c = mc(&text);
        assert_eq!((crate::support::family(&text, name).unwrap(), c.layers(), c.num("num_hidden_layers")), (crate::support::Family::LongCat, Some(28), None));
        assert!(table.rows.iter().all(|r| matches!(r.dtype.as_str(), "BF16" | "F32")), "bf16 as released, its routers fp32");
        let files: u64 = table.rows.iter().map(|r| r.bytes).sum();
        let draft: u64 = table.rows.iter().filter(|r| r.name.starts_with("model.mtp.")).map(|r| r.bytes).sum();
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        assert_eq!((files, draft, text_bf16(&d)), (1_123_990_044_672, 2_395_799_552, 1_121_329_960_960));
        // (its sequences' rings: the description's, a latent attention's each, twice a layer)
        let low = crate::dynamic::split::lowered_of(&c, 8192).unwrap();
        assert_eq!((low.layers.len(), low.rings.len()), (28, 56));
        assert!(low.rings.iter().all(|r| r.token_bytes() == 576 * 2 && r.window == 0), "{:?}", low.rings);
        let sh = Shape::from_config(&text).unwrap();
        assert_eq!((sh.layers, sh.experts, sh.topk, sh.moe_layers), (28, 512, 12, 28));
        // (the planner's estimate of a token's keys and values is the description's too: its 56 rings, not one a layer)
        let rings: usize = low.rings.iter().map(|r| r.token_bytes()).sum();
        assert_eq!((sh.kv_full, sh.kv_sliding, sh.kv12_rings.len()), (rings as f64, 0.0, 56));
        let dir = model_dir("longcat-release", name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        for (machine, gpus, free) in [("rtx4090", "1 GPU", "23.0"), ("a100-80g", "1 GPU", "79.0"), ("h100", "1 GPU", "79.0"), ("8xh100", "8 GPUs", "632.0")] {
            let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", machine])).unwrap();
            let plan = &f.plan;
            assert!(
                plan.chosen.as_ref().is_none_or(|c| c.load.is_none()) && plan.options.len() == 1 && plan.options[0].level == "penguin",
                "{machine}: {plan:?}"
            );
            let want = format!("{name} needs about 752.7 GiB of GPU memory at penguin, and the {gpus} here have {free} GiB free");
            assert_eq!(plan.options[0].why.as_deref(), Some(want.as_str()), "{machine}");
            let t = super::text(name, &f.shape, &f.machine, &f.plan);
            assert!(
                t.contains("LongcatFlashForCausalLM (MoE, 560.7B parameters, 32.2B active; up to 131072 tokens of context)") && t.contains("Plan: none fits"),
                "{t}"
            );
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// #680: `fit` refuses what `run` refuses, in the same words. A model of the dynamic route whose description its loaders do not lower (the tiny DeepSeek-V4,
    /// GLM-5.3 and GLM-5.3-Flash of transformers' fixtures: heads, latents and widths the kernels do not take) is refused by the plan `run` loads
    /// (`size_dynamic`, which `cli::dynamic_plan` asks) in the lowering's own words, and `fit` gives that refusal on every machine, where it sized such a model
    /// by its config's estimate before; with no headers to be had (a directory of its config alone), the same refusal, where the estimate stood.
    #[test]
    fn fit_refuses_a_description_the_loaders_do_not_lower() {
        for (fixture, family) in [("dsv4_model", "DeepSeek-V4"), ("glm53_model", "GLM-5.3"), ("glm53flash_model", "GLM-5.3-Flash")] {
            let dir = std::env::temp_dir().join(format!("glyd-plan-680-{fixture}-{}", std::process::id()));
            crate::hb_pack::tests::release(&dir, fixture);
            let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
            assert_eq!(mc(&text).family().map(|f| crate::support::row(f).name), Some(family), "{fixture}");
            let lowering = crate::dynamic::split::lowered_of(&mc(&text), 4096).map(|_| ()).unwrap_err().msg;
            let model = dir.to_str().unwrap();
            let want = format!("{}: {lowering}", crate::levels::short_name(model));
            // (the plan `run` loads)
            let table = crate::sizes::Table::from_dir(&dir).unwrap();
            let m = Machine::preset("h100").unwrap();
            let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
            let run = sizing::size_dynamic(
                &args(&["run", model]),
                &crate::levels::short_name(model),
                &table,
                Some(&dir),
                &mc(&text),
                family,
                &devs,
                Some(m.ram_free),
                &|_| false,
            );
            assert_eq!(run.map(|_| ()).unwrap_err().what, want, "{fixture}");
            // (`fit`, on every preset, with the files' headers and with none)
            let said = |model: &str, machine: &str| match planned(&args(&["fit", model, "--machine", machine])) {
                Ok(f) => f.refusal.map(|r| r.what).ok_or(format!("planned: {:?}", f.plan.chosen.map(|c| c.level))),
                Err(r) => Ok(r.what),
            };
            let bare = dir.with_extension("config-alone");
            std::fs::create_dir_all(&bare).unwrap();
            std::fs::write(bare.join("config.json"), &text).unwrap();
            assert!(crate::sizes::Table::find(bare.to_str().unwrap()).is_none(), "{fixture}: no headers");
            let bare_want = format!("{}: {lowering}", crate::levels::short_name(bare.to_str().unwrap()));
            for machine in ["rtx4080s", "rtx4090", "a100-80g", "h100", "8xh100"] {
                assert_eq!(said(model, machine), Ok(want.clone()), "{fixture} {machine}");
                assert_eq!(said(bare.to_str().unwrap(), machine), Ok(bare_want.clone()), "{fixture} {machine}, its config alone");
            }
            std::fs::remove_dir_all(&dir).unwrap();
            std::fs::remove_dir_all(&bare).unwrap();
        }
    }

    /// The dynamic route reads a family's row, never its name: a row of another name with GLM-5.3-Flash's fields plans GLM-5.3-Flash's checkpoint as its own
    /// row does, on every machine; a row that says no expert cache is refused where the cache was the plan; and a name the table has no row for is refused.
    #[test]
    fn the_dynamic_route_plans_by_the_rows_fields() {
        use crate::support::{Route, Support};
        let text = fixture("glm5_next_config.json");
        let dir = model_dir("dyn-row", "GLM-5.3-Flash", &text);
        header_only_checkpoint(&dir, &fixture("glm5_next_tensors.json"));
        let glm = crate::support::row_named("GLM-5.3-Flash").unwrap();
        let row = |name: &'static str, route: Route| -> &'static Support {
            Box::leak(Box::new(Support {
                family: glm.family,
                name,
                levels: glm.levels,
                hummingbird_packed_only: glm.hummingbird_packed_only,
                default_ctx: glm.default_ctx,
                max_ctx: glm.max_ctx,
                split_levels: glm.split_levels,
                experts_in_ram_levels: glm.experts_in_ram_levels,
                drafts: glm.drafts,
                route,
                saves: glm.saves,
                lossy: glm.lossy,
            }))
        };
        let another = row("Another", glm.route);
        let table = crate::sizes::Table::from_dir(&dir).unwrap();
        let a = args(&["run", dir.to_str().unwrap()]);
        let size = |r: &'static Support, m: &Machine| {
            let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
            sizing::size_dynamic_row(&a, "m", &table, Some(&dir), &mc(&text), r, &devs, Some(m.ram_free), &|_| false)
        };
        for preset in ["rtx4080s", "rtx4090", "2x3090", "a100-80g", "8xh100"] {
            let m = Machine::preset(preset).unwrap();
            match (size(glm, &m), size(another, &m)) {
                (Ok(own), Ok(other)) => {
                    assert_eq!((own.family, other.family), ("GLM-5.3-Flash", "Another"));
                    assert_eq!(LoadPlan { family: "", ..own }, LoadPlan { family: "", ..other }, "{preset}");
                }
                (Err(own), Err(other)) => assert_eq!(own.what, other.what, "{preset}"),
                (own, other) => panic!("{preset}: {:?} against {:?}", own.map(|p| p.level), other.map(|p| p.level)),
            }
        }
        // (a small release with experts, on one GPU with room for its other weights and a third of its experts, in a computer with memory for every expert:
        // the expert cache is the plan under its family's row and under a row of another name with the same fields; a row whose field says no cache is refused.
        // The small DeepSeek-V4 of the release's formats at widths the kernels take (`dsv4_ref::random`): a release they do not lower is refused, not planned)
        #[cfg(feature = "dev")]
        {
            let tiny = std::env::temp_dir().join(format!("glyd-plan-rowcache-{}", std::process::id()));
            crate::dsv4_ref::random(&tiny, None).unwrap();
            let ttext = std::fs::read_to_string(tiny.join("config.json")).unwrap();
            let nl = crate::dynamic::split::config_num(&ttext, "num_hidden_layers").unwrap();
            let expert = |n: &str| n.contains(".experts.");
            let (per, _) = crate::dynamic::split::layer_bytes_where(&tiny, nl, 100, 100, &expert).unwrap();
            let (dense, base) =
                crate::dynamic::split::layer_bytes_where(&tiny, nl, crate::dynamic::split::CODED_PCT, crate::dynamic::split::TIERED_PCT, &|n| !expert(n))
                    .unwrap();
            let all: u64 = per.iter().sum();
            // (one sequence's keys, values and states at 16 tokens, as the planner holds them: its lowered description's)
            let low = sizing::lowered("tiny", &mc(&ttext), 16 + sizing::DYN_CHUNK + 16).unwrap_or_else(|e| panic!("{e:?}"));
            let kv: u64 = crate::dynamic::layer_rooms(&low, 16, sizing::DYN_CHUNK).iter().sum();
            let want = dense.iter().sum::<u64>() + base + kv + all / 3;
            // (the least free memory whose room holds that)
            let (_, free) = (0..40).fold((0u64, 64u64 << 30), |(lo, hi), _| {
                let mid = lo + (hi - lo) / 2;
                if crate::plan::dynamic_room_of(mid) >= want {
                    (lo, mid)
                } else {
                    (mid + 1, hi)
                }
            });
            let gpu = Target { ordinal: 0, name: "NVIDIA GeForce RTX 4080 SUPER".into(), cc: (8, 9), total: free, free, host: None, cublas: Some(false) };
            let ttable = crate::sizes::Table::from_dir(&tiny).unwrap();
            let v4 = crate::support::row_named("DeepSeek-V4").unwrap();
            let (renamed, bare) = (row("Renamed", v4.route), row("Bare", Route { expert_cache: crate::support::ExpertCache::None, ..v4.route }));
            let cache = |r: &'static Support| {
                let a = args(&["run", "tiny", "--context", "16"]);
                sizing::size_dynamic_row(
                    &a,
                    "tiny",
                    &ttable,
                    Some(&tiny),
                    &mc(&ttext),
                    r,
                    std::slice::from_ref(&gpu),
                    Some(all + host_keep(all) + (1 << 30)),
                    &|_| false,
                )
            };
            let (own, other) = (cache(v4).unwrap(), cache(renamed).unwrap());
            assert!(own.experts.is_some_and(|c| c.host_bytes() == all) && own.spread.as_ref().unwrap().places.iter().all(|&p| p > 0), "{own:?}");
            assert_eq!(LoadPlan { family: "", ..own }, LoadPlan { family: "", ..other });
            assert!(cache(bare).unwrap_err().what.contains("of GPU memory at penguin"));
            std::fs::remove_dir_all(&tiny).unwrap();
        }
        let r = sizing::size_dynamic(&a, "m", &table, Some(&dir), &mc(&text), sizing::static_family("No such family"), &[], None, &|_| false).unwrap_err();
        assert!(r.what.contains("no family named"), "{r}");
        for f in ["Kimi-K3", "GLM-5.3-Flash", "DeepSeek-V4", "Muse Spark", "Nemotron-H", "Qwen3.5", "Gemma 4"] {
            assert_eq!(sizing::static_family(f), f);
        }
    }

    /// A plan's draft gain is its family's row's flag, whichever engine path loads the plan: the same model at the same placement makes `MTP_GAIN` tokens a
    /// step under a row that drafts and one under a row that does not.
    #[test]
    fn a_plans_draft_gain_is_its_family_rows() {
        let (_, q08) = measured_shapes();
        let sh = Shape { mtp: true, ..q08 };
        let m = Machine::preset("a100-80g").unwrap();
        let drafting = crate::support::TABLE.iter().find(|r| r.drafts).unwrap().name;
        let plain = crate::support::TABLE.iter().find(|r| !r.drafts).unwrap().name;
        for kind in [Kind::Dynamic, Kind::Qwen35] {
            let of = |family: &'static str| LoadPlan { family, ..one_gpu_plan(kind, "kestrel") };
            let gain = |family| features(&sh, &m, 0, &of(family), 1000.0, 1)["gain"].as_f64().unwrap();
            assert_eq!((gain(drafting), gain(plain), gain("")), (MTP_GAIN, 1.0, 1.0), "{kind:?}");
            let (fast, slow) = (speed_users(&sh, &m, 0, &of(drafting), 1000.0, 1), speed_users(&sh, &m, 0, &of(plain), 1000.0, 1));
            assert!((fast / slow - MTP_GAIN).abs() < 1e-9, "{kind:?}: {fast} against {slow}");
        }
    }

    /// The matrices the planner counts in the computer's memory for a layer there (its row's `ram_linears`) are the ones the executor's loader puts there: every
    /// matrix of the layer's own products, as its family's lowered description names them (`dynamic::layer_tensors`), on Kimi-K3's released tensors (its
    /// delta and latent attention layers and its dense MLP) and on the random models of Kimi's two shapes and Muse Spark; so a plan frees on the GPU, and
    /// holds in the computer's memory, what the load does. A row that keeps none there counts none (GLM-5.3-Flash's, whose random models load by the same
    /// loader, which keeps none there unless the plan asks; Nemotron-H's, whose loader keeps none there; the Qwen3.5 layout with experts' and GLM-5.3's, whose
    /// loaders hold every expert on its GPU, at penguin, the one level their plans offer).
    #[test]
    fn the_matrices_counted_in_memory_are_the_loaders() {
        use crate::dynamic::{layer_tensors, Stage};
        use std::collections::BTreeSet;
        let by_layer = |table: &crate::sizes::Table, nl: usize, family: &str| -> Vec<BTreeSet<String>> {
            let mut v = vec![BTreeSet::new(); nl];
            for r in table.rows.iter().filter(|r| sizing::in_ram(family, &r.name)) {
                if let Some(l) = crate::sizes::layer_of(&r.name).filter(|&l| l < nl) {
                    v[l].insert(r.name.clone());
                }
            }
            v
        };
        let loaders =
            |d: &crate::dynamic::ModelDesc| -> Vec<BTreeSet<String>> { (0..d.layers.len()).map(|l| layer_tensors(d, l).into_iter().collect()).collect() };
        let h: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
        let text = h["config"].as_str().unwrap();
        let c = crate::kimi::ConfigKimi::parse(text, "config.json", None).unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
        let w32 = vec![(true, true); c.layers];
        let low = crate::dynamic::lower::kimi(&kinds, c.eos.clone(), c.max_pos, &Stage::whole(c.layers), &w32, false).unwrap();
        let table = crate::sizes::Table::expand(&header_groups(&h));
        let (got, want) = (by_layer(&table, c.layers, "Kimi-K3"), loaders(&low));
        assert_eq!(got, want);
        // (every layer keeps its attention there, a latent attention layer's too; the bytes are the table's of those tensors)
        let bytes = sizing::ram_bytes_table(&table, c.layers, "Kimi-K3", 90, 72);
        assert!(bytes.iter().all(|&b| b > 0) && c.kinds.iter().any(|&k| k == crate::glm::GlmKind::Mla), "{bytes:?}");
        assert!(sizing::ram_bytes_table(&table, c.layers, "DeepSeek-V4", 90, 72).iter().all(|&b| b == 0));
        #[cfg(feature = "dev")]
        {
            let dir = std::env::temp_dir().join(format!("glyd-plan-ram-{}", std::process::id()));
            for m in ["kimi", "kimi-dsa", "muse"] {
                let _ = std::fs::remove_dir_all(&dir);
                let (family, low) = match m {
                    "muse" => {
                        crate::muse_ref::random(&dir).unwrap();
                        let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
                        let nl = crate::muse::ConfigMuse::load(&dir).unwrap().layers;
                        ("Muse Spark", crate::dynamic::muse::lowered(&dir, &kinds, &Stage::whole(nl)).unwrap())
                    }
                    _ => {
                        if m == "kimi" {
                            crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
                        } else {
                            crate::kimi_ref::random_dsa(&dir).unwrap();
                        }
                        let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
                        let w32 = crate::dynamic::kimi::dtypes(&glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap(), &c).unwrap();
                        ("Kimi-K3", crate::dynamic::kimi::lowered(&dir, &c, &Stage::whole(c.layers), &w32, false).unwrap())
                    }
                };
                let table = crate::sizes::Table::from_dir(&dir).unwrap();
                assert_eq!(by_layer(&table, low.layers.len(), family), loaders(&low), "{m}");
            }
            // (GLM-5.3-Flash loads by the same loader, which keeps a layer's matrices there only where the plan says (`Placing::ram`, the cache's `dense`); its
            // row keeps none there, so its plans ask for none and count none, both random models, bf16 and with FP8 experts)
            for fp8 in [false, true] {
                let _ = std::fs::remove_dir_all(&dir);
                crate::glm::random(&dir, fp8, None).unwrap();
                let c = crate::glm::ConfigGlm::load(&dir).unwrap();
                let low = crate::dynamic::glm::lowered(&dir, &c, &Stage::whole(c.layers)).unwrap();
                let table = crate::sizes::Table::from_dir(&dir).unwrap();
                assert!(loaders(&low).iter().all(|l| !l.is_empty()), "every layer multiplies by matrices of its own");
                assert_eq!(by_layer(&table, c.layers, "GLM-5.3-Flash"), vec![BTreeSet::new(); c.layers], "fp8 {fp8}");
                assert!(sizing::ram_bytes_table(&table, c.layers, "GLM-5.3-Flash", 90, 72).iter().all(|&b| b == 0), "fp8 {fp8}");
            }
            // (Nemotron-H loads by the same loader with no layer there (`Placing::default`): its row keeps none there and counts none; its Mamba-2 and
            // attention layers multiply by matrices of their own, a mixture-of-experts layer by its block's alone)
            let _ = std::fs::remove_dir_all(&dir);
            crate::kcheck_nh::random(&dir, 0, 16).unwrap();
            let c = crate::nemotron::ConfigNemotronH::load(&dir).unwrap();
            let low = crate::dynamic::nemotron::lowered(&dir, &c, &Stage::whole(c.layers)).unwrap();
            let own: Vec<bool> = c.kinds.iter().map(|&k| k != crate::nemotron::NhKind::Moe).collect();
            assert!(own.contains(&false) && own.contains(&true));
            assert_eq!(loaders(&low).iter().map(|l| !l.is_empty()).collect::<Vec<_>>(), own);
            let table = crate::sizes::Table::from_dir(&dir).unwrap();
            assert_eq!(by_layer(&table, c.layers, "Nemotron-H"), vec![BTreeSet::new(); c.layers]);
            assert!(sizing::ram_bytes_table(&table, c.layers, "Nemotron-H", 90, 72).iter().all(|&b| b == 0));
            // (the Qwen3.5 layout with experts (the random case qwen35moe) and GLM-5.3 (glm-dsa), each by its family's loader (`qwen35::stage`,
            // `glm::stage_plain`). Their rows keep none of a layer's matrices in the computer's memory and count none; at penguin a plan is the dynamic
            // route's, every expert on the GPU where it holds them (these small models, on each machine); the Qwen3.5 layout's lossy levels are the lossy
            // route's plans, by its description, the same for `fit` and `run`)
            type Lowering = fn(&crate::runtime::describe::Described, Vec<i64>, usize, &Stage) -> crate::ffi::Result<crate::dynamic::ModelDesc>;
            let held: [(&str, fn(&std::path::Path) -> crate::ffi::Result<()>, Lowering, &str); 2] = [
                ("qwen35moe", crate::logits::qwen35moe_random, crate::dynamic::lower::qwen35, "Qwen3.5"),
                ("glm-dsa", crate::logits::glm_dsa_random, crate::dynamic::lower::latent_moe, "GLM-5.3"),
            ];
            for (case, make, lower, family) in held {
                let _ = std::fs::remove_dir_all(&dir);
                make(&dir).unwrap();
                let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
                let nl = kinds.desc.blocks.len() / 2;
                let low = lower(&kinds, vec![2], 1024, &Stage::whole(nl)).unwrap();
                let table = crate::sizes::Table::from_dir(&dir).unwrap();
                assert!(loaders(&low).iter().all(|l| !l.is_empty()), "{case}: every layer multiplies by matrices of its own");
                assert_eq!(by_layer(&table, nl, family), vec![BTreeSet::new(); nl], "{case}");
                assert!(sizing::ram_bytes_table(&table, nl, family, 90, 72).iter().all(|&b| b == 0), "{case}");
                let (model, text) = (dir.to_str().unwrap().to_string(), std::fs::read_to_string(dir.join("config.json")).unwrap());
                for preset in ["rtx4080s", "rtx4090", "a100-80g"] {
                    let f = planned(&args(&["fit", &model, "--machine", preset])).unwrap();
                    assert_eq!(f.family.name, family, "{case}");
                    let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{case} {preset}: {:?}", f.plan));
                    let lp = c.load.as_ref().unwrap_or_else(|| panic!("{case} {preset}: no loader plan"));
                    assert!(c.level == "penguin" && lp.kind == Kind::Dynamic && lp.experts.is_none() && lp.context > 0, "{case} {preset}: {lp:?}");
                    assert!(matches!(c.placement, Some(Placement::Gpu(_))), "{case} {preset}: {:?}", c.placement);
                    if case != "qwen35moe" {
                        assert!(f.plan.options.iter().all(|o| o.level == "penguin"), "{case} {preset}: a level its row does not offer");
                        continue;
                    }
                    let d = &Machine::preset(preset).unwrap().devices[0];
                    for level in ["kestrel", "linnet", "wren"] {
                        let o = f.plan.options.iter().find(|o| o.level == level).unwrap_or_else(|| panic!("{preset} {level}: no option"));
                        let lp = o.load.as_ref().unwrap_or_else(|| panic!("{preset} {level}: {:?}", o.why));
                        let layout = crate::levels::layout_of(level).unwrap();
                        assert!(o.why.is_none() && lp.kind == Kind::Qwen35 && lp.layout == layout && lp.experts.is_none(), "{preset} {level}: {lp:?}");
                        let r = sizing::lossy_plan_with(&args(&["run", &model]), &model, layout, &mc(&text), None, d.free, &d.name, None, None).unwrap();
                        assert_eq!((r.weights, r.bf16, r.context), (lp.weights, lp.bf16, lp.context), "{preset} {level}: fit's plan is run's");
                    }
                }
            }
            // (#239: the keys, values and states a plan counts are the loader's too, on every family's random case of the dynamic route: the config's description
            // lowered as the loader lowers it before a file is here (`split::lowered_of`) has the rings and states of the loader's own lowering of the directory,
            // each layer's one sequence's bytes the same (`rows::layer_rooms`) and the sequences' rule the same (`rows::SeqRoom`); and a plan's work holds at the
            // least the activations the executor makes for its chunk's rows (each slot's width a row, bf16) and the head's logits)
            for case in DYNAMIC_CASES {
                let _ = std::fs::remove_dir_all(&dir);
                crate::logits::random_model(case, &dir).unwrap();
                let c = crate::runtime::config::ModelConfig::load(&dir).unwrap();
                let (ctx, chunk) = (4096, sizing::DYN_CHUNK);
                let planned = crate::dynamic::split::lowered_of(&c, ctx + chunk + 16).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
                let loaded = loader_desc(case, &dir, ctx + chunk + 16);
                let rings = |d: &crate::dynamic::ModelDesc| d.rings.iter().map(|r| (r.d, r.nk, r.window, r.values, r.ratio)).collect::<Vec<_>>();
                assert_eq!((rings(&planned), &planned.states), (rings(&loaded), &loaded.states), "{case}: the rings and states");
                let rooms = crate::dynamic::layer_rooms(&loaded, ctx, chunk);
                assert_eq!(crate::dynamic::layer_rooms(&planned, ctx, chunk), rooms, "{case}: each layer's sequence");
                assert!(rooms.iter().sum::<u64>() > 0 && rooms.len() == c.num("num_hidden_layers").unwrap(), "{case}: {rooms:?}");
                let (p, l) = (crate::dynamic::SeqRoom::of(&planned, ctx, chunk), crate::dynamic::SeqRoom::of(&loaded, ctx, chunk));
                assert_eq!(format!("{p:?}"), format!("{l:?}"), "{case}: the sequences' rule");
                let f = planned_fit(&dir, "rtx4080s", &["--users", "8"]);
                let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{case}: {:?}", f.refusal));
                let acts = loaded.widths.iter().map(|&w| (w.max(1) * lp.chunk * 2) as u64).sum::<u64>() + (loaded.vocab * 2) as u64;
                assert!(lp.work >= acts, "{case}: the plan's work {} holds the executor's activations {acts}", lp.work);
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The random cases of the families on the dynamic route (src/logits.rs `random_model`).
    #[cfg(feature = "dev")]
    const DYNAMIC_CASES: [&str; 11] = ["qwen35", "qwen35moe", "intern", "glm", "glm-dsa", "kimi", "kimi-dsa", "deepseek-v4", "muse", "qwen4x", "nemotron"];

    /// The description each family's loader of the dynamic route runs the model in `dir` by (its stage loader's lowering, of the directory: `split::loader`), the
    /// whole model, for sequences of up to `max_pos` positions.
    #[cfg(feature = "dev")]
    fn loader_desc(case: &str, dir: &std::path::Path, max_pos: usize) -> crate::dynamic::ModelDesc {
        use crate::dynamic::Stage;
        let (kinds, _) = crate::runtime::describe::describe_dir(dir).unwrap();
        let d = match case {
            // (the dense layout by its reader's config, the layout with experts by its kinds alone: `qwen35::load_stage`)
            "qwen35" | "qwen35-wide" | "qwen35moe" | "intern" => match crate::qwen35::Config35::load(dir) {
                Ok(c) => crate::dynamic::qwen35::lowered(dir, &c, &Stage::whole(c.layers)),
                Err(_) => crate::dynamic::lower::qwen35(&kinds, Vec::new(), max_pos, &Stage::whole(kinds.desc.blocks.len() / 2)),
            },
            "glm" => {
                let c = crate::glm::ConfigGlm::load(dir).unwrap();
                crate::dynamic::glm::lowered(dir, &c, &Stage::whole(c.layers))
            }
            "glm-dsa" => crate::dynamic::lower::latent_moe(&kinds, Vec::new(), max_pos, &Stage::whole(kinds.desc.blocks.len() / 2)),
            "kimi" | "kimi-dsa" => {
                let c = crate::kimi::ConfigKimi::load(dir).unwrap();
                let w32 = crate::dynamic::kimi::dtypes(&glyd_gpu::safetensors::Checkpoint::open(dir).unwrap(), &c).unwrap();
                crate::dynamic::kimi::lowered(dir, &c, &Stage::whole(c.layers), &w32, false)
            }
            "deepseek-v4" => {
                let (nl, eos, mp) = crate::dynamic::deepseek_v4::ends(dir).unwrap();
                let vo = crate::dynamic::deepseek_v4::V4Opts::of(crate::weights::Layout::Tiered, max_pos);
                crate::dynamic::lower::deepseek_v4(&kinds, eos, mp, &Stage::whole(nl), &vo)
            }
            "muse" => crate::dynamic::muse::lowered(dir, &kinds, &Stage::whole(crate::muse::ConfigMuse::load(dir).unwrap().layers)),
            "qwen4x" => crate::dynamic::qwen4x::lowered(dir, max_pos),
            "nemotron" => {
                let c = crate::nemotron::ConfigNemotronH::load(dir).unwrap();
                crate::dynamic::nemotron::lowered(dir, &c, &Stage::whole(c.layers))
            }
            other => panic!("{other}: no loader"),
        };
        d.unwrap_or_else(|e| panic!("{case}: {}", e.msg))
    }

    /// `fit` of the model in `dir` at penguin on the preset `machine`, with `more` words.
    #[cfg(feature = "dev")]
    fn planned_fit(dir: &std::path::Path, machine: &str, more: &[&str]) -> Planned {
        let tag = format!("{}:penguin", dir.display());
        let mut w = vec!["fit", tag.as_str(), "--machine", machine];
        w.extend(more);
        planned(&args(&w)).unwrap_or_else(|r| panic!("{}: {r:?}", dir.display()))
    }

    /// The dynamic route's plans count their sequences (#239, item 1): a server's `--users` held in the pools of what the GPU leaves them, by the executor's rule
    /// (`rows::SeqRoom` of the loader's description: its bytes less their states, marks and block 0 hold one sequence's context at the least, every user's at
    /// the most), and within what is free; a run's one sequence, its rings and states as loaded. On every family's random case of the route, on an RTX 4080
    /// SUPER and an L4 (the M2 gate's GPUs) and an A10's room, for 64 users and one. Before, the route's plans counted no keys and no values, and one user.
    #[cfg(feature = "dev")]
    #[test]
    fn the_dynamic_route_plans_its_sequences() {
        let dir = std::env::temp_dir().join(format!("glyd-plan-seqs-{}", std::process::id()));
        for case in DYNAMIC_CASES {
            let _ = std::fs::remove_dir_all(&dir);
            crate::logits::random_model(case, &dir).unwrap();
            for machine in ["rtx4080s", "l4", "a6000"] {
                for users in [64usize, 1] {
                    let f = planned_fit(&dir, machine, &["--users", &users.to_string()]);
                    let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{case} {machine}: {:?}", f.refusal));
                    assert!(lp.kind == Kind::Dynamic && lp.kv > 0 && lp.users == users, "{case} {machine} {users}: {}", lp.text());
                    assert!(lp.gpu_total() <= lp.free, "{case} {machine} {users}: {}", lp.text());
                    let d = loader_desc(case, &dir, lp.context + lp.chunk + 16);
                    let seq = crate::dynamic::SeqRoom::of(&d, lp.context, lp.chunk);
                    match seq.hold {
                        crate::dynamic::Hold::Pooled => {
                            let budget = seq.pool_budget(lp.users, lp.kv, 0);
                            let most: Vec<usize> = seq.least.iter().map(|&b| b * lp.users).collect();
                            let keep: Vec<Option<usize>> = seq.least.iter().map(|_| None).collect();
                            let blocks = crate::dynamic::pool_blocks(budget, &seq.per, &seq.covers, &keep, &most, &seq.least);
                            assert!(blocks.iter().zip(&seq.least).all(|(b, l)| b >= l), "{case} {machine} {users}: {blocks:?} of {:?}", seq.least);
                        }
                        crate::dynamic::Hold::Own => assert_eq!(seq.own_seqs(lp.users, lp.kv), lp.users, "{case} {machine} {users}"),
                        crate::dynamic::Hold::One => assert_eq!(lp.users, 1, "{case} {machine} {users}"),
                    }
                }
                // (run's one sequence: its rings and states as the engine loads them)
                let f = planned_fit(&dir, machine, &[]);
                let lp = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap();
                let d = loader_desc(case, &dir, lp.context + lp.chunk + 16);
                let seq = crate::dynamic::SeqRoom::of(&d, lp.context, lp.chunk);
                assert_eq!((lp.users, lp.kv), (1, seq.rings + seq.state), "{case} {machine}: run's one sequence");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The 12-bit pages by kind on the dynamic route, at the releases' shapes (#332: Qwen3.8-27B's heads of 256, Kimi-K3's latents of 512 + 64, GLM-5.3-Flash's
    /// latents): every ring the pages take is fewer bytes a token in them than in bf16 (`SeqRoom::pages`; the latent's 576 values as 5 heads of 128, one stream),
    /// so 32 users at 8,192 tokens each reserve less in them than in bf16 (`SeqRoom::most_bytes`, the rule's figure), and one user at the context more (what the
    /// pages spend once: a raw slab for every page of the sequence and the rows a pass unpacks).
    #[test]
    fn the_releases_attention_kinds_reserve_less_in_twelve_bit_pages_for_many_users() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let kimi: serde_json::Value = serde_json::from_str(&fixture("headers/Kimi-K3.json")).unwrap();
        let cases = [
            ("Qwen3.8-27B", json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap())),
            ("Kimi-K3", kimi["config"].as_str().unwrap().to_string()),
            ("GLM-5.3-Flash", fixture("glm5_next_config.json")),
        ];
        let ctx = 8192;
        for (name, text) in cases {
            let c = crate::runtime::config::ModelConfig::parse(&text).unwrap();
            let low = crate::dynamic::split::lowered_of(&c, ctx + sizing::DYN_CHUNK + 16).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            let b = crate::dynamic::SeqRoom::of(&low, ctx, sizing::DYN_CHUNK);
            let t = crate::dynamic::SeqRoom::pages(&low, ctx, sizing::DYN_CHUNK).unwrap_or_else(|| panic!("{name}: no ring in 12-bit pages"));
            let taken = crate::dynamic::twelve_bit_rings(&low).into_iter().flatten().count();
            eprintln!(
                "{name}: {taken} rings in 12-bit pages, {:?} bytes a token against bf16's {:?}; once {} bytes; 32 users {} against {}, one {} against {}",
                t.per,
                b.per,
                t.once,
                t.most_bytes(32),
                b.most_bytes(32),
                t.most_bytes(1),
                b.most_bytes(1)
            );
            assert!(taken > 0 && t.once > 0 && t.per.iter().zip(&b.per).all(|(x, y)| x <= y) && t.per != b.per, "{name}");
            assert!(t.most_bytes(32) < b.most_bytes(32), "{name}: 32 users reserve less in 12-bit pages");
            assert!(t.most_bytes(1) > b.most_bytes(1), "{name}: one user reserves more in 12-bit pages");
        }
    }

    /// The 12-bit KV pages are planned by kind on every route of the executor (#332), never by family: a server's plan with GLYD_KV=lossless takes them where its
    /// description has rings in pools the pages take (`rows::twelve_bit_rings`: heads of 128, 256 or 512 channels, latents) and they reserve no more than bf16 for its
    /// users (`one_gpu_pages`' rule; a check's `twelve_always` takes them wherever they fit), and says so (`kv_format`). On the random cases of the dynamic route:
    /// 32 users on an L4 and an RTX 4080 SUPER are planned in them where a token is fewer bytes in them than in bf16 (the Qwen3.5 layout's heads of 256, GLM-5.3's
    /// latent of 128), in bf16 where it is more (Kimi-K3's random latent of 192 as 2 heads of 128 and GLM-5.3-Flash's of 64 as one: padded, more than bf16), and
    /// for a check in them, every plan's bytes holding one sequence's context in each group's pool by the executor's rule (`Dyn::page`: the plan's bytes less the
    /// states, block 0 and what the pages spend once, over each group's 12-bit bytes a token); one user at the context in bf16, a check's in 12-bit pages of more
    /// bytes; `run`'s one sequence and plans with nothing asked in bf16; heads of 64 (muse) and the compressed attention (deepseek-v4) never in them. The Qwen3.5
    /// layout's lossy route the same (kestrel). Before, the planner planned 12-bit pages for Gemma 4 and the plain dense kind alone.
    #[cfg(feature = "dev")]
    #[test]
    fn the_twelve_bit_pages_are_planned_by_kind_on_every_route() {
        let dir = std::env::temp_dir().join(format!("glyd-plan-kv12-kinds-{}", std::process::id()));
        let plan = |machine: &str, more: &[&str], lossless: bool, always: bool| -> LoadPlan {
            let f = sizing::always_twelve(always, || sizing::asking_lossless(lossless, || planned_fit(&dir, machine, more)));
            f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{machine} {more:?}: {:?}", f.refusal))
        };
        let mut twelve = Vec::new();
        for case in ["qwen35", "qwen35-wide", "kimi", "kimi-dsa", "glm", "glm-dsa", "muse", "deepseek-v4"] {
            let _ = std::fs::remove_dir_all(&dir);
            crate::logits::random_model(case, &dir).unwrap();
            for machine in ["l4", "rtx4080s"] {
                let users = ["--users", "32"];
                let (b, t, check) = (plan(machine, &users, false, false), plan(machine, &users, true, false), plan(machine, &users, true, true));
                assert!(!b.kv12 && b.kind == Kind::Dynamic, "{case} {machine}: nothing asked, bf16: {}", b.text());
                let d = loader_desc(case, &dir, check.context + check.chunk + 16);
                let Some(pages) = crate::dynamic::SeqRoom::pages(&d, check.context, check.chunk) else {
                    assert!(!t.kv12 && !check.kv12, "{case} {machine}: no ring the pages take, bf16: {}", check.text());
                    assert!(matches!(case, "muse" | "deepseek-v4"), "{case}: no ring in 12-bit pages");
                    continue;
                };
                let bf16 = crate::dynamic::SeqRoom::of(&d, check.context, check.chunk);
                let smaller = pages.per.iter().zip(&bf16.per).all(|(x, y)| x <= y);
                assert_eq!(t.kv12, smaller, "{case} {machine}: 12-bit pages where they reserve less ({:?} against {:?}): {}", pages.per, bf16.per, t.text());
                assert!(check.kv12 && check.kv_format() == "12-bit" && check.text().contains("keys and values in 12-bit pages"), "{case} {machine}");
                assert!(check.json("m").contains(r#""kv_format":"12-bit""#) && check.gpu_total() <= check.free, "{case} {machine}: {}", check.text());
                // (the executor's pools of the plan's bytes: its budget less the pages' once-only bytes, over each group's 12-bit bytes a token)
                let budget = bf16.pool_budget(check.users, check.kv, pages.once);
                let most: Vec<usize> = pages.least.iter().map(|&b| b * check.users).collect();
                let keep: Vec<Option<usize>> = pages.least.iter().map(|_| None).collect();
                let blocks = crate::dynamic::pool_blocks(budget, &pages.per, &pages.covers, &keep, &most, &pages.least);
                assert!(blocks.iter().zip(&pages.least).all(|(b, l)| b >= l), "{case} {machine}: {blocks:?} of {:?}", pages.least);
                // (one user at the context: bf16 for a server, the pages of more bytes for a check; run's one sequence bf16 whatever is asked)
                let (one, one_check) = (plan(machine, &["--users", "1"], true, false), plan(machine, &["--users", "1"], true, true));
                assert!(!one.kv12 && one_check.kv12 && one_check.kv > one.kv, "{case} {machine}: {} / {}", one.text(), one_check.text());
                assert!(!plan(machine, &[], true, true).kv12, "{case} {machine}: run's one sequence");
                if t.kv12 {
                    twelve.push(case);
                }
            }
            // (the Qwen3.5 layout's lossy route, by the same rule)
            if case == "qwen35" {
                let lossy = |lossless: bool| -> LoadPlan {
                    let f = sizing::asking_lossless(lossless, || {
                        planned(&args(&["fit", &format!("{}:kestrel", dir.display()), "--machine", "l4", "--users", "32"]))
                    });
                    f.unwrap().plan.chosen.and_then(|c| c.load).expect("a plan")
                };
                let (b, t) = (lossy(false), lossy(true));
                assert!(b.kind == Kind::Qwen35 && !b.kv12 && t.kv12 && t.level == "kestrel", "{} / {}", b.text(), t.text());
            }
        }
        twelve.dedup();
        assert_eq!(twelve, ["qwen35", "qwen35-wide", "glm-dsa"]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The hummingbird level's bits a weight are the recipe's shares of the two row layouts' bits, not a number of one model's experts.
    #[test]
    fn hummingbirds_bits_are_the_recipes_shares() {
        use crate::weights::Layout;
        let three = crate::moe_hb::HB40_THREE_BIT_PERCENT as f64 / 100.0;
        let mean = three * sizing::bits(Layout::Cb3Row) + (1.0 - three) * sizing::bits(Layout::Cb2Row);
        assert!((sizing::bits(Layout::Hummingbird) - mean).abs() <= 0.005, "{mean}");
        assert_eq!(sizing::bits(Layout::Hummingbird), 2.99);
    }

    /// The Qwen3.5 layout's penguin is the dynamic route's (#331): Qwen3.8-27B, from its released tensors' headers, planned as `run` loads it: its layers cut
    /// over two A100 40 GB cards (and two RTX 3090s), whole on one A100 80 GB (an A100's in the 12-bit layout), refused on one 24 GB card; `--ctx` read as
    /// `--context`; and untagged, two A100
    /// 40 GB cards load it at penguin, one 24 GB card at a lossy level.
    #[test]
    fn the_qwen35_layouts_penguin_is_planned_on_the_dynamic_route() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let dir = model_dir("q35-penguin", "Qwen3.8-27B", &json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap()));
        header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
        let a100s = dir.parent().unwrap().join("2xa100-40g.json");
        let a100 = r#"{"name": "NVIDIA A100-SXM4-40GB", "cc": [8, 0], "total_gib": 40, "free_gib": 39.4}"#;
        std::fs::write(&a100s, format!(r#"{{"name": "2xa100-40g", "gpus": [{a100}, {a100}], "ram_free_gib": 200}}"#)).unwrap();
        let (model, a100s) = (dir.to_str().unwrap(), a100s.to_str().unwrap());
        let fit = |model: &str, machine: &str, more: &[&str]| {
            let mut w = vec!["fit", model, "--machine", machine];
            w.extend(more);
            planned(&args(&w)).unwrap()
        };
        let penguin = format!("{model}:penguin");
        // (an A100's bf16 matrices in penguin's 12-bit layout, which its one-token product reads faster, as an RTX A6000's (Ampere, not Ada: the one-GPU
        // paths' choice); two RTX 3090s' in the smallest, the 12-bit one not fitting)
        for (machine, stages, twelve) in [(a100s, 2, true), ("2x3090", 2, false), ("a100-80g", 1, true), ("a6000", 1, true)] {
            let f = fit(&penguin, machine, &[]);
            let p = f.plan.chosen.as_ref().and_then(|c| c.load.clone()).unwrap_or_else(|| panic!("{machine}: {:?}", f.refusal));
            let sp = p.spread.as_ref().unwrap();
            assert_eq!((p.family, p.level, sp.devices.len(), sp.cuts.len()), ("Qwen3.5", "penguin", stages, stages - 1), "{machine}");
            assert_eq!((sp.twelve, p.layout == crate::weights::Layout::Twelve), (twelve, twelve), "{machine}");
            assert!(p.gpu_total() <= p.free, "{machine}");
        }
        let r = fit(&penguin, "rtx4090", &[]).refusal.unwrap();
        assert!(r.what.contains("needs about") && r.what.contains("at penguin"), "{r:?}");
        let p = fit(&penguin, "a100-80g", &["--ctx", "4096"]).plan.chosen.and_then(|c| c.load).unwrap();
        assert_eq!(p.context, 4096, "--ctx is --context");
        assert_eq!(fit(model, a100s, &[]).plan.chosen.unwrap().level, "penguin", "lossless where it fits, over two GPUs");
        assert_ne!(fit(model, "rtx4090", &[]).plan.chosen.unwrap().level, "penguin");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A dense model larger than its GPU's memory (#636): Qwen3.8-27B, from its released tensors' headers. On a 16 GB card no level loads whole, and it
    /// runs at wren with its last layers' matrices in the computer's memory (the level that keeps the fewest bytes there), the rest on the GPU: the
    /// placement says so, the plan counts the layers' bytes and the server's own in the computer's memory, the ladder's step asks first. A level that
    /// is named is held, with more layers there. On a 24 GB card, which holds a level whole, nothing changes; a computer with too little memory for
    /// the layers is refused in words with the figures.
    #[test]
    fn a_dense_model_larger_than_the_gpu_keeps_its_last_layers_in_the_computers_memory() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let dir = model_dir("dense-in-ram", "Qwen3.8-27B", &json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap()));
        header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.8-27B").unwrap());
        let model = dir.to_str().unwrap();
        let fit = |model: &str, machine: &str| planned(&args(&["fit", model, "--machine", machine])).unwrap();
        // no level named, a 16 GB card: wren, its last layers in the computer's memory
        let f = fit(model, "rtx4080s");
        assert!(f.refusal.is_none(), "{:?}", f.refusal);
        let c = f.plan.chosen.as_ref().expect("it loads");
        let Some(Placement::DenseInRam { gpu: 0, layers, bytes }) = c.placement else { panic!("{:?}", c.placement) };
        let lp = c.load.as_ref().unwrap();
        let sp = lp.spread.as_ref().unwrap();
        assert_eq!((lp.level, lp.users, lp.experts.is_none(), lp.kind), ("wren", 1, true, Kind::Qwen35));
        // (the one-GPU rule's context for what the GPU then holds: what its room gives, not below the least)
        assert_eq!((lp.context, lp.kv, lp.gpu_total()), (7139, 621_805_568, 16_320_829_211));
        assert_eq!((sp.dense, sp.dense_bytes, sp.host_bytes, sp.cuts.len(), sp.devices.clone()), (layers, bytes, 0, 0, vec![0]));
        assert!(sp.dense_only() && lp.gpu_total() <= lp.free && lp.weights_on_gpu() < lp.weights, "{lp:?}");
        // (the split it chooses and the bytes it counts: the last 9 of 64 layers; the GPU holds the rest and a slot of the largest of them)
        assert_eq!((layers, bytes, lp.weights_on_gpu(), lp.weights), (9, 1_932_676_281, 13_551_539_995, 15_267_495_280));
        assert_eq!(lp.host_tier(), bytes);
        assert_eq!(host_left(c, &f.machine, f.margin), Some((bytes, host_own(bytes), f.machine.ram_free - bytes - host_own(bytes))));
        assert!(host_text(&f.plan, &f.machine, f.margin).contains("of dense layers and"), "{}", host_text(&f.plan, &f.machine, f.margin));
        let v: serde_json::Value = serde_json::from_str(&lp.json("Qwen3.8-27B")).unwrap();
        assert_eq!((v["spread"]["dense_layers"].as_u64(), v["spread"]["dense_bytes"].as_u64()), (Some(layers as u64), Some(bytes)));
        // (every level above it would load the same way with more bytes there: the fewest are taken)
        let held = |o: &Candidate| match o.placement {
            Some(Placement::DenseInRam { bytes, .. }) => Some(bytes),
            _ => None,
        };
        assert!(f.plan.options.iter().filter_map(held).all(|b| b >= bytes) && f.plan.options.iter().filter_map(held).count() >= 2, "{:?}", f.plan.options);
        // the ladder: a shorter context, then the layers in the computer's memory, which asks first
        let lad = f.ladder.as_ref().expect("a ladder");
        assert_eq!(lad.steps.iter().map(|s| (s.kind, s.confirm)).collect::<Vec<_>>(), vec![(StepKind::ShorterContext, false), (StepKind::DenseInRam, true)]);
        assert!(lad.needs_confirmation() && lad.plan.as_ref() == Some(lp), "{lad:?}");
        let said = lad.report();
        assert!(
            said.contains(&format!("dense layers in the computer's memory: the last {layers} layers' matrices"))
                && said.contains("asks first (--yes takes it)"),
            "{said}"
        );
        // a level that is named is held: kestrel, more of it in the computer's memory
        let k = fit(&format!("{model}:kestrel"), "rtx4080s");
        let kc = k.plan.chosen.as_ref().expect("kestrel loads");
        assert_eq!((kc.level, kc.placement.clone()), ("kestrel", Some(Placement::DenseInRam { gpu: 0, layers: 28, bytes: 8_687_386_561 })));
        // a server's: its pools hold every user's states beside one user's context, and it keeps `DENSE_SERVED_KEEP` more free, so more layers there than
        // for a run's one sequence
        let s = planned(&args(&["fit", model, "--machine", "rtx4080s", "--users", "4"])).unwrap();
        let sl = s.plan.chosen.as_ref().and_then(|c| c.load.as_ref()).expect("served, it loads");
        let ss = sl.spread.as_ref().unwrap();
        assert!(sl.users == 4 && ss.dense_only() && ss.dense > layers && sl.gpu_total() <= sl.free, "{sl:?}");
        assert_eq!((ss.dense, ss.dense_bytes, sl.context, sl.kv), (18, 3_871_290_123, 4096, 2_023_595_011));
        assert!(sl.reserve >= reserve_of(sl.free) + (512 << 20), "{sl:?}");
        // a card that holds a level whole: as before, nothing in the computer's memory
        let g = fit(model, "rtx4090");
        let gc = g.plan.chosen.as_ref().unwrap();
        assert!(matches!(gc.placement, Some(Placement::Gpu(0))) && gc.load.as_ref().is_some_and(|p| p.spread.is_none()), "{:?}", gc.placement);
        assert!(g.ladder.as_ref().is_some_and(|l| !l.steps.iter().any(|s| s.kind == StepKind::DenseInRam)));
        // a computer whose memory does not hold the layers beside the server's own and the margin: refused, with the figures
        let small = dir.parent().unwrap().join("small.json");
        let gpu = r#"{"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16, "free_gib": 15.2}"#;
        std::fs::write(&small, format!(r#"{{"name": "small", "gpus": [{gpu}], "ram_free_gib": 7, "ram_total_gib": 8}}"#)).unwrap();
        let r = fit(&format!("{model}:wren"), small.to_str().unwrap()).refusal.expect("refused");
        assert_eq!(
            r.what,
            "Qwen3.8-27B at the wren level takes about 16.6 GiB of GPU memory at 4096 tokens of context, and the NVIDIA GeForce RTX 4080 SUPER has 15.2 GiB \
             free; with its last 9 layers' matrices in the computer's memory it needs 8.9 GiB of the computer's memory (1.8 GiB of them, 1.1 GiB the \
             server's own besides them and 6.0 GiB kept for the system, which --host-margin GIB sets), and this computer has 7.0 GiB free"
        );
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// Granite 4.2 30B's config as released (ibm-granite/granite-4.2-30b, 2026-08-07): a dense model of the described layers, 64 layers of 4,096, 29.3B
    /// weights, about 16.6 GB at wren.
    const GRANITE_42_30B: &str = r#"{"architectures": ["GraniteForCausalLM"], "attention_bias": false, "attention_multiplier": 0.0078125, "bos_token_id": 100283,
        "embedding_multiplier": 1.0, "eos_token_id": 100257, "hidden_act": "silu", "hidden_size": 4096, "intermediate_size": 32768, "logits_scaling": 1.0,
        "max_position_embeddings": 131072, "mlp_bias": false, "model_type": "granite", "num_attention_heads": 32, "num_hidden_layers": 64,
        "num_key_value_heads": 8, "pad_token_id": 100257, "residual_multiplier": 1.0, "rms_norm_eps": 1e-05, "rope_parameters": {"rope_theta": 50000000,
        "rope_type": "default"}, "rope_scaling": null, "rope_theta": 50000000, "tie_word_embeddings": false, "vocab_size": 100352, "torch_dtype": "bfloat16"}"#;

    /// A machine of one 12 GB card (an RTX 4070's), described: the presets have none.
    fn twelve_gb(dir: &std::path::Path, ram_free_gib: u32) -> String {
        let file = dir.join(format!("rtx4070-{ram_free_gib}.json"));
        let gpu = r#"{"name": "NVIDIA GeForce RTX 4070", "cc": [8, 9], "total_gib": 12, "free_gib": 11.4}"#;
        std::fs::write(&file, format!(r#"{{"name": "rtx4070", "gpus": [{gpu}], "ram_free_gib": {ram_free_gib}, "ram_total_gib": 32}}"#)).unwrap();
        file.to_str().unwrap().to_string()
    }

    /// The step that keeps a dense model's last layers' matrices in the computer's memory (#636), for the dense families besides the Qwen3.5 layout: the
    /// plain dense kind (`dense_plan`, each layer's matrices `dense_layer_ram`) and the described layers (`lossy_plan_inner`, `LayerBytes::ram`), on the 8,
    /// 12 and 16 GB cards. Where no level loads whole, the level that keeps the fewest bytes there is taken (wren), the placement says so, the ladder's step
    /// asks first, a named level is held with more layers there (penguin's lossless packs too), and a card that holds a level whole is as before. A computer
    /// whose memory does not hold the layers is refused with the figures.
    #[test]
    fn the_dense_families_keep_their_last_layers_in_the_computers_memory_on_8_12_and_16_gb() {
        let base = std::env::temp_dir().join(format!("glyd-plan-dense-all-{}", std::process::id()));
        let (plain, granite) = (model_dir("dense-all", "dense-64l", &with_rope(DENSE_64L)), model_dir("dense-all", "granite-4.2-30b", GRANITE_42_30B));
        let (plain, granite) = (plain.to_str().unwrap(), granite.to_str().unwrap());
        let fit = |model: &str, machine: &str| planned(&args(&["fit", model, "--machine", machine])).unwrap();
        let held = |c: &Candidate| match c.placement {
            Some(Placement::DenseInRam { layers, bytes, .. }) => Some((layers, bytes)),
            _ => None,
        };
        let twelve = twelve_gb(&base, 28);
        // (each model on each card where no level loads whole: wren, its last layers in the computer's memory, the fewest bytes there of any level's)
        let mut seen = Vec::new();
        for (model, family) in [(plain, "plain dense"), (granite, "described layers")] {
            for machine in ["rtx4060-laptop", twelve.as_str(), "rtx4080s"] {
                let f = fit(model, machine);
                let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{model} on {machine}: {:?}", f.refusal));
                let (layers, bytes) = held(c).unwrap_or_else(|| panic!("{model} on {machine}: {:?}", c.placement));
                let lp = c.load.as_ref().unwrap();
                let sp = lp.spread.as_ref().unwrap();
                assert_eq!((lp.level, lp.kind, lp.family, lp.users, lp.experts.is_none()), ("wren", Kind::Qwen3, family, 1, true), "{model} on {machine}");
                assert!(sp.dense_only() && (sp.dense, sp.dense_bytes) == (layers, bytes) && sp.devices == [0], "{model} on {machine}: {sp:?}");
                assert!(lp.gpu_total() <= lp.free && lp.weights_on_gpu() < lp.weights && lp.host_tier() == bytes, "{model} on {machine}: {lp:?}");
                assert!(f.plan.options.iter().filter_map(held).all(|(_, b)| b >= bytes), "{model} on {machine}: {:?}", f.plan.options);
                let lad = f.ladder.as_ref().expect("a ladder");
                assert!(lad.steps.iter().any(|s| s.kind == StepKind::DenseInRam && s.confirm) && lad.needs_confirmation(), "{model} on {machine}: {lad:?}");
                seen.push((layers, bytes, lp.context));
            }
        }
        // (the 32B plain dense model, 18.6 GB at wren, then Granite 4.2 30B, 16.6 GB: the fewer layers there the larger the card, each card's context what
        // its room holds once they are)
        let want = [
            (51, 14_080_927_314, 4608),
            (36, 9_939_478_104, 4608),
            (21, 5_798_028_894, 4352),
            (48, 12_084_125_232, 4831),
            (32, 8_056_083_488, 5030),
            (15, 3_776_289_135, 4269),
        ];
        assert_eq!(seen, want, "the layers there, their bytes and the context on 8, 12 and 16 GB");
        // a named level is held, more of it there: penguin's lossless packs on a 16 GB card
        for model in [plain, granite] {
            let p = fit(&format!("{model}:penguin"), "rtx4080s");
            let c = p.plan.chosen.as_ref().unwrap_or_else(|| panic!("{model}:penguin {:?}", p.refusal));
            let lp = c.load.as_ref().unwrap();
            assert!(lp.level == "penguin" && held(c).is_some_and(|(l, _)| l > seen[2].0), "{model}:penguin {:?}", c.placement);
        }
        // a card that holds a level whole: as before, nothing in the computer's memory
        for model in [plain, granite] {
            let g = fit(model, "rtx4090");
            let gc = g.plan.chosen.as_ref().unwrap();
            assert!(matches!(gc.placement, Some(Placement::Gpu(0))) && gc.load.as_ref().is_some_and(|p| p.spread.is_none()), "{model}: {:?}", gc.placement);
        }
        // a computer whose memory does not hold the layers: refused, with the figures
        let small = twelve_gb(&base, 8);
        let r = fit(&format!("{granite}:wren"), &small).refusal.expect("refused");
        assert!(r.what.contains("layers' matrices in the computer's memory it needs") && r.what.ends_with("and this computer has 8.0 GiB free"), "{r}");
        // looped depth (Nanbeige4.2's layers run twice over the same matrices) keeps every layer on the GPU: refused, and says why
        let (text, _) = recorded_release("Nanbeige4.2-3B");
        let r = sizing::lossy_plan_with(
            &args(&["run", "m"]),
            "m",
            crate::weights::Layout::Tiered,
            &mc(&text),
            None,
            4 << 30,
            "NVIDIA GeForce RTX 4060",
            None,
            Some(64 << 30),
        )
        .unwrap_err();
        assert!(r.what.starts_with("m at the penguin level takes about ") && r.what.ends_with(crate::runtime::kinds::Looped::RAM_NOT_RUN), "{r}");
        let _ = std::fs::remove_dir_all(&base);
    }

    /// The GPU a plan names is the GPU its model loads on and is measured on, whichever it is: on two RTX A6000s, a Qwen3.5-layout model one of them holds is
    /// planned on the one with more memory free, at penguin (the dynamic route: `Spread::devices`) and at kestrel (one GPU: the ladder's `Placement`); the dynamic
    /// route's opener loads it there (`split::plan_opts`) and `usercheck --ctx plan` loads and measures it there (`LoadPlan::first_gpu`), not on GPU 0 for being
    /// the first. (A machine of two GPUs, 2026-11-26: usercheck took GPU 0 for a plan of GPU 1, read 0 MiB taken there and launched GPU 0's kernels.)
    #[test]
    fn a_plan_is_loaded_and_measured_on_the_gpu_it_names() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let dir = model_dir("q35-two-gpus", "Qwen3.5-9B", &json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap()));
        header_only_checkpoint(&dir, &qwen35_tensors("Qwen3.5-9B").unwrap());
        let model = dir.to_str().unwrap();
        let gpu = |free: f64| format!(r#"{{"name": "NVIDIA RTX A6000", "cc": [8, 6], "total_gib": 48, "free_gib": {free}}}"#);
        for (frees, want) in [([30.0, 46.0], 1usize), ([46.0, 30.0], 0)] {
            let machine = dir.parent().unwrap().join(format!("2xa6000-{want}.json"));
            std::fs::write(&machine, format!(r#"{{"name": "2xa6000", "gpus": [{}, {}], "ram_free_gib": 200}}"#, gpu(frees[0]), gpu(frees[1]))).unwrap();
            for level in ["penguin", "kestrel"] {
                let f = planned(&args(&["fit", &format!("{model}:{level}"), "--machine", machine.to_str().unwrap()])).unwrap();
                let c = f.plan.chosen.unwrap_or_else(|| panic!("{level} {frees:?}: {:?}", f.refusal));
                let lp = c.load.clone().unwrap_or_else(|| panic!("{level} {frees:?}: an estimate alone"));
                assert_eq!(c.placement.as_ref().map(Placement::first_gpu), Some(want), "{level} {frees:?}: the ladder's GPU");
                assert_eq!(lp.first_gpu(c.placement.as_ref()), want as i32, "{level} {frees:?}: usercheck's GPU");
                if let Some(sp) = &lp.spread {
                    assert_eq!(sp.devices, vec![want as i32], "{level} {frees:?}: whole on one GPU");
                    assert_eq!(crate::dynamic::split::plan_opts(&lp).unwrap().device, want as i32, "{level} {frees:?}: the opener's GPU");
                }
            }
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// The reply a model's first load times (`first_use`): a prompt of 512 tokens of ids past the special ones, 33 made with no end, and the times of its first
    /// token and of the rest; nothing on an engine whose context or vocabulary is too small.
    #[test]
    fn the_first_use_times_one_reply() {
        struct Fake(usize, Vec<usize>);
        impl crate::conv::Gen for Fake {
            fn capacity(&self) -> usize {
                self.0
            }
            fn reply(
                &mut self,
                prompt: &[u32],
                o: &crate::sched::Reply,
                each: &mut dyn FnMut(u32) -> bool,
            ) -> crate::ffi::Result<(Vec<u32>, crate::sched::Finish)> {
                self.1.push(prompt.len());
                assert!(o.ignore_eos && prompt.iter().all(|&t| (1000..32000).contains(&t)));
                std::thread::sleep(std::time::Duration::from_millis(20));
                for _ in 0..o.max_new {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    each(7);
                }
                Ok((vec![7; o.max_new], crate::sched::Finish::Length))
            }
        }
        let mut e = Fake(32768, Vec::new());
        let (n, first_s, made, decode_s) = first_reply(&mut e, 32000).unwrap();
        assert_eq!((n, made, e.1.clone()), (512, 33, vec![512]));
        assert!(first_s >= 0.02 && decode_s >= 0.03 && decode_s < 1.0, "{first_s} {decode_s}");
        assert!(first_reply(&mut Fake(300, Vec::new()), 32000).is_none() && first_reply(&mut Fake(32768, Vec::new()), 1000).is_none());
    }

    /// P2c: a GPU's rates are measured on its first use and kept in the cache by its name and number; later uses read them and measure nothing; where they cannot be
    /// measured nothing is kept.
    #[test]
    fn the_rates_are_probed_once_and_kept() {
        let root = std::env::temp_dir().join(format!("glyd-plan-rates-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let calls = std::cell::Cell::new(0);
        let measure = || {
            calls.set(calls.get() + 1);
            Some(Probed { stream_gbs: 697.35, link_gbs: 26.9, ram_gbs: 73.9 })
        };
        let gpu = "NVIDIA GeForce RTX 4080 SUPER";
        assert_eq!(rates_in(&root, gpu, 0, &measure).map(|r| r.stream_gbs), Some(697.35));
        assert_eq!(rates_in(&root, gpu, 0, &measure).map(|r| r.ram_gbs), Some(73.9));
        assert_eq!(calls.get(), 1, "measured once");
        let kept: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("rates/NVIDIA_GeForce_RTX_4080_SUPER-0.json")).unwrap()).unwrap();
        assert_eq!((kept["schema"].as_str(), kept["link_gbs"].as_f64()), (Some(RATES_SCHEMA), Some(26.9)));
        // (another GPU of the computer is its own; a probe that fails keeps nothing)
        assert!(rates_in(&root, gpu, 1, &|| None).is_none() && !root.join("rates/NVIDIA_GeForce_RTX_4080_SUPER-1.json").exists());
        // (a GPU's measured rate is the one its predictions read, not the maker's figure)
        let mut d = Machine::preset("rtx4080s").unwrap().devices.remove(0);
        d.stream = Some(600.0);
        assert!((d.rate() - 600e9).abs() < 1.0);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// P2c: a run's replies are kept with its plan against the prediction at their positions; the runs on a GPU then refine every prediction there (the median of what
    /// they reached against theirs, and their p10-p90 as the band), a model's own runs its own, a run with a draft model only its own; the plan kept anew keeps them.
    #[test]
    fn runs_observed_here_refine_the_prediction() {
        let root = std::env::temp_dir().join(format!("glyd-plan-observed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dir = model_dir("observed", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
        let model = format!("{}:kestrel", dir.to_str().unwrap());
        let f = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap();
        // (run with no draft model: --no-draft)
        let lp = LoadPlan { draft: 0, ..f.plan.chosen.as_ref().unwrap().load.clone().unwrap() };
        let m = f.machine.clone();
        remember_in(&root, &model, &lp, lp.weights, 0);
        let w = watch_of(&root, &model, &lp, f.shape.clone(), m.clone()).unwrap();
        let predicted = speed_at(&f.shape, &m, 0, &lp, 1000.0 + 64.5);
        // (four replies of 1,000 prompt tokens and 129 made, at 0.9, 0.95, 1.0 and 1.05 of the prediction; one too short to say anything)
        for k in [0.9, 0.95, 1.0, 1.05] {
            keep(&w, 1000, 0.25, 129, 128.0 / (predicted * k));
        }
        keep(&w, 10, 0.01, 3, 0.02);
        let kept = recall_in(&root, &model, lp.level, &lp.gpu).unwrap();
        let seen = kept["observed"].as_array().unwrap();
        assert_eq!(seen.len(), 4, "the short reply says nothing");
        assert!((seen[2]["decode_ratio"].as_f64().unwrap() - 1.0).abs() < 1e-9 && seen[0]["prefill_tok_s"].as_f64() == Some(4000.0));
        // the GPU's band from them, and a prediction refined by it
        let (band, prefill) = observed_on(&root, &lp.gpu);
        let b = band.unwrap();
        assert!((b[1] - 0.975).abs() < 1e-9 && b[0] < b[1] && b[1] < b[2] && b[2] <= 1.05, "{b:?}");
        assert!(prefill.is_some());
        let mut d = m.devices[0].clone();
        d.observed = band;
        let c = Candidate::speeds(100.0, &d, None);
        assert!((c.tok_s - 97.5).abs() < 1e-9 && c.range == (100.0 * b[0], 100.0 * b[2]));
        // (and said as a prediction: these are the GPU's runs, any model's, and "measured" is a model's own runs at the level, below)
        assert!(
            c.basis.starts_with(
                "predicted, and scaled by what the runs kept on this GPU, any model's, reached against their predictions (p10-p90 of their error "
            ) && !c.basis.contains("measured"),
            "{}",
            c.basis
        );
        // (no run observed: the prediction in its class's band)
        let b0 = m.devices[0].prior.band;
        assert_eq!(Candidate::speeds(100.0, &m.devices[0], None).range, (100.0 * b0[0], 100.0 * b0[2]));
        // the model's own runs, and the plan kept anew keeps them
        assert_eq!(observed_for(&root, &model, lp.level, &lp.gpu, false).map(|x| x.0), band);
        // `fit` says "measured" of the level this model ran at here, and of no other level and no other model: a fresh `fit` of a model that had never
        // run said its speeds were "measured: the runs on this GPU", which were other models' runs
        let said = |plan: &Plan| plan.options.iter().chain(&plan.chosen).map(|o| (o.level, o.basis.starts_with("measured: "))).collect::<Vec<_>>();
        // (every level's plan: the model with no level named, whose runs are kept by the level each ran at)
        let every = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap().plan;
        let mut own = every.clone();
        assert_eq!(measured_here(&root, dir.to_str().unwrap(), &lp.gpu, &mut own), vec![lp.level; 2], "the level's option and the plan chosen");
        assert!(said(&own).iter().all(|(level, measured)| *measured == (*level == lp.level)) && said(&own).len() > 2, "{:?}", said(&own));
        assert_eq!(own.chosen.as_ref().unwrap().basis, "measured: 4 replies of this model at this level on this GPU");
        let mut other = every.clone();
        assert!(measured_here(&root, "another/model", &lp.gpu, &mut other).is_empty() && said(&other).iter().all(|x| !x.1), "{:?}", said(&other));
        assert!(measured_here(&root, &model, "NVIDIA GeForce RTX 4090", &mut other).is_empty(), "another GPU's runs are not this one's");
        remember_in(&root, &model, &lp, lp.weights, 1 << 30);
        assert_eq!(observed_for(&root, &model, lp.level, &lp.gpu, false).map(|x| x.0), band);
        // samples kept against other figures (an earlier build's, which named none, or another's) are not this build's to count: with every sample so,
        // nothing is observed, for the GPU or the model; put back, they are
        let file = memo_file(&root, &model, lp.level, &lp.gpu);
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(seen.iter().all(|s| s["figures"] == figures_id()) && figures_id().len() == 16);
        for other in [None, Some("0000000000000000")] {
            let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
            for s in v["observed"].as_array_mut().unwrap() {
                match other {
                    Some(id) => s["figures"] = id.into(),
                    None => drop(s.as_object_mut().unwrap().remove("figures")),
                }
            }
            std::fs::write(&file, v.to_string()).unwrap();
            assert_eq!(observed_on(&root, &lp.gpu), (None, None), "{other:?}");
            assert_eq!(observed_for(&root, &model, lp.level, &lp.gpu, false), None, "{other:?}");
        }
        std::fs::write(&file, &text).unwrap();
        assert_eq!(observed_on(&root, &lp.gpu).0, band);
        // a run with a draft model is its own model's, not the GPU's
        let drafted = LoadPlan { level: "wren", draft: 640 << 20, ..lp.clone() };
        remember_in(&root, &model, &drafted, lp.weights, 0);
        let at_wren = speed_at(&f.shape, &m, 0, &drafted, 1064.5);
        keep(&watch_of(&root, &model, &drafted, f.shape.clone(), m.clone()).unwrap(), 1000, 0.25, 129, 128.0 / (at_wren * 1.6));
        assert_eq!(observed_on(&root, &lp.gpu).0, band);
        assert!(observed_for(&root, &model, "wren", &lp.gpu, false).is_some_and(|b| b.0[1] > 1.5));
        // and so are the runs of a model whose step the planner has no figure for (`Shape::unmodelled`): half its prediction says nothing of another's
        let apart = LoadPlan { level: "linnet", ..lp.clone() };
        remember_in(&root, &model, &apart, lp.weights, 0);
        let unmodelled = Shape { unmodelled: Some(DASH_UNMODELLED), ..f.shape.clone() };
        let at_linnet = speed_at(&unmodelled, &m, 0, &apart, 1064.5);
        keep(&watch_of(&root, &model, &apart, unmodelled, m.clone()).unwrap(), 1000, 0.25, 129, 128.0 / (at_linnet * 0.5));
        assert_eq!(observed_on(&root, &lp.gpu).0, band);
        assert!(observed_for(&root, &model, "linnet", &lp.gpu, false).is_some_and(|b| (b.0[1] - 0.5).abs() < 1e-9));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// `fit` gives no speed for a model whose decode step its figures do not cover, an attention with a DASH router (Unlimited OCR's second release:
    /// its small random model here): the plan, its sizes and its level are said as for any model, the speeds "no estimate" with the reason, the
    /// JSON's null. On an RTX 4080 SUPER the release's own figures were 827, 907 and 1,004 tokens a second at kestrel, linnet and wren where 433,
    /// 452 and 584 were measured. The family's first release, whose attention reads a window and has no router, keeps its estimate.
    #[cfg(feature = "dev")]
    #[test]
    fn no_speed_is_given_for_a_step_the_figures_do_not_cover() {
        let root = std::env::temp_dir().join(format!("glyd-plan-unmodelled-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let fit = |case: &str| {
            let dir = root.join(case);
            crate::logits::random_model(case, &dir).unwrap();
            planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap_or_else(|r| panic!("{case}: {r:?}"))
        };
        let f = fit("unlimited-ocr-2");
        assert_eq!(f.shape.unmodelled, Some(DASH_UNMODELLED));
        let c = f.plan.chosen.as_ref().expect("a plan");
        assert!(c.unmodelled.is_some() && !f.plan.options.is_empty() && f.plan.options.iter().all(|o| o.why.is_some() || o.unmodelled.is_some()));
        let t = text("m", &f.shape, &f.machine, &f.plan);
        assert!(t.contains("tokens of context · no speed estimate\n") && t.contains("  speeds: no estimate: its sparse attention's router"), "{t}");
        assert!(!t.contains("tokens/s") && !t.contains("tok/s") && t.contains(" ctx   no estimate  "), "{t}");
        let j: serde_json::Value = serde_json::from_str(&c.json("m", &f.machine)).unwrap();
        assert!(j["tokens_per_second"].is_null() && j["tokens_per_second_p90"].is_null() && j["prefill_tokens_per_second"].is_null(), "{j}");
        assert!(j["prediction_basis"].as_str().is_some_and(|b| b.starts_with("no estimate: ")) && j["weights_bytes"].as_u64().is_some_and(|w| w > 0), "{j}");
        // (the first release: a window and no router)
        let first = fit("unlimited-ocr");
        let c = first.plan.chosen.as_ref().expect("a plan");
        assert!(first.shape.unmodelled.is_none() && c.unmodelled.is_none() && c.tok_s > 0.0);
        assert!(text("m", &first.shape, &first.machine, &first.plan).contains("tokens/s"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The plan that loaded is kept by model, level and GPU, and `fit` says what it took here before and whether the plan it makes now is the same.
    #[test]
    fn the_plan_that_loaded_is_remembered() {
        let dir = model_dir("memo", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
        let model = format!("{}:kestrel", dir.to_str().unwrap());
        let f = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap();
        let c = f.plan.chosen.unwrap();
        let lp = c.load.clone().unwrap();
        let root = std::env::temp_dir().join(format!("glyd-plan-memo-root-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        assert!(remembered(&root, &model, &c).is_none(), "nothing loaded yet");
        remember_in(&root, &model, &lp, lp.weights, lp.gpu_total() - lp.reserve - (200 << 20));
        let again = recall_in(&root, &model, lp.level, &lp.gpu).unwrap();
        assert_eq!((again["plan"]["context"].as_u64(), again["schema"].as_str()), (Some(lp.context as u64), Some(SCHEMA)));
        assert!(remembered(&root, &model, &c).unwrap().contains("the same plan"));
        // (another context asked for: a different plan)
        let f = planned(&args(&["fit", &model, "--machine", "rtx4080s", "--context", "8192"])).unwrap();
        assert!(remembered(&root, &model, f.plan.chosen.as_ref().unwrap()).unwrap().contains("a different plan"));
        // (another GPU, another level: not the same memory)
        assert!(recall_in(&root, &model, "linnet", &lp.gpu).is_none() && recall_in(&root, &model, lp.level, "NVIDIA L4").is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The GPU job's check (cargo xtask ci-plan-check: xtask/src/ci_plan_check.rs) accepts the report of a load that took what the plan said, from the JSON `fit --json` prints, and fails one that took
    /// more of the GPU than planned or loaded another plan.
    #[test]
    fn the_gpu_check_reads_the_plan_and_the_report() {
        let dir = model_dir("check", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
        let model = format!("{}:kestrel", dir.to_str().unwrap());
        let f = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap();
        let c = f.plan.chosen.as_ref().unwrap();
        let lp = c.load.as_ref().unwrap();
        let out = std::env::temp_dir().join(format!("glyd-plan-check-{}", std::process::id()));
        std::fs::create_dir_all(&out).unwrap();
        let run = |report: String| {
            std::fs::write(out.join("fit.json"), c.json("m", &f.machine)).unwrap();
            std::fs::write(out.join("loaded.json"), report).unwrap();
            // (the task as the job runs it: cargo builds xtask, the standard library only, beside this build)
            let workspace = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../Cargo.toml");
            let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
            let task = ["run", "--quiet", "--package", "xtask", "--manifest-path"];
            let files = [out.join("fit.json"), out.join("loaded.json")];
            std::process::Command::new(cargo).args(task).arg(workspace).args(["--", "ci-plan-check"]).args(files).output()
        };
        let Ok(ok) = run(lp.report("m", lp.weights_on_gpu() + 1000, lp.gpu_total() - lp.reserve - (300 << 20))) else { return }; // (no cargo here)
        assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stdout));
        let over = run(lp.report("m", lp.weights_on_gpu(), lp.gpu_total() - lp.reserve + (1 << 30))).unwrap();
        assert!(!over.status.success() && String::from_utf8_lossy(&over.stdout).contains("the load took"), "{}", String::from_utf8_lossy(&over.stdout));
        let mut other = lp.clone();
        other.context = 4096;
        let wrong = run(other.report("m", other.weights_on_gpu(), 0)).unwrap();
        assert!(!wrong.status.success() && String::from_utf8_lossy(&wrong.stdout).contains("context"));
        let _ = std::fs::remove_dir_all(&out);
    }

    /// What `run` decides for MODEL at `level` on `m`, in the order it decides it (src/cli.rs `tagged`, `gpu_pick`'s checks, then the loader's sizing): the refusal,
    /// or the plan it loads (None: a family sized by the planner's estimate alone).
    fn run_decides(model: &str, text: &str, level: &str, m: &Machine) -> Result<Option<LoadPlan>, crate::ui::Refusal> {
        let name = crate::cli::short_name(model);
        crate::support::check(text, model, &name, level)?;
        if let Some(r) = crate::support::machine(m) {
            return Err(r);
        }
        let main = (0..m.devices.len()).min_by_key(|&i| (std::cmp::Reverse(m.devices[i].free), i)).unwrap();
        let target = Target::of(&m.devices[main], main as i32, Some(m.ram_free));
        let devs: Vec<Target> = m.devices.iter().enumerate().filter(|(_, d)| d.cc.0 >= 8).map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let linked = m.devices.iter().all(|d| d.cc.1 == 0 && (8..=10).contains(&d.cc.0));
        let a = args(&["run", model]);
        sizing::size(&a, model, &mc(text), crate::levels::LEVELS.iter().map(|l| l.name).find(|n| *n == level).unwrap(), &devs, &target, &|_| linked, 1)
    }

    /// P16: no preset by fixture model by level where `fit` and `run` disagree: for every one, `fit` refuses exactly where `run` does, in `run`'s words and with its
    /// status, and where `run` loads a plan `fit` prints that plan. The models are the families' fixtures, one of a dense architecture the engine does not run, and
    /// Qwen3.8-Flash-Next (Ibis's); every machine preset, AMD, Apple, Arm and the multi-GPU ones among them; every level this build has, those a family does not run at too.
    #[test]
    fn fit_and_run_agree_on_every_preset_and_model() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let unknown = r#"{"architectures": ["DenseForCausalLM"], "model_type": "dense", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}"#;
        let glm = fixture("glm5_next_config.json");
        let configs = [
            ("dense-64l", with_rope(DENSE_64L)),
            ("Qwen3.5-9B", json::to_compact(&q35.as_object().unwrap()[0].1)),
            ("gemma-4-12B", fixture("gemma4_12b_config.json")),
            ("GLM-5.3-Flash", glm.clone()),
            ("Qwen3.8-Flash-Next", fixture("qwen4x_config.json")),
            ("dense-unknown", unknown.to_string()),
        ];
        let (mut pairs, mut loads, mut refusals) = (0, 0, 0);
        for (name, text) in &configs {
            let dir = model_dir("agree", name, text);
            // (the dynamic route sizes a model from its files' headers (src/sizes.rs, P2b): a directory with a config alone has none, so these get a header-only
            // checkpoint of their release's tensors)
            if let Some(t) = released_tensors(name) {
                header_only_checkpoint(&dir, &t);
            }
            let model = dir.to_str().unwrap();
            for preset in Machine::PRESETS {
                let m = Machine::preset(preset).unwrap();
                for level in crate::levels::names_now() {
                    let tag = format!("{model}:{level}");
                    let (fit, run) = (planned(&args(&["fit", &tag, "--machine", preset])), run_decides(model, text, level, &m));
                    pairs += 1;
                    let same = |a: &crate::ui::Refusal, b: &crate::ui::Refusal| {
                        assert_eq!((&a.what, &a.fix, a.code), (&b.what, &b.fix, b.code), "{name} {preset} {level}")
                    };
                    match (fit, run) {
                        (Err(f), Err(r)) => {
                            same(&f, &r);
                            refusals += 1;
                        }
                        (Ok(f), Err(r)) => {
                            same(f.refusal.as_ref().unwrap_or_else(|| panic!("{name} on {preset} at {level}: fit exits 0 where run refuses: {}", r.what)), &r);
                            refusals += 1;
                        }
                        (Ok(f), Ok(want)) => {
                            assert!(f.refusal.is_none(), "{name} on {preset} at {level}: fit refuses where run loads: {:?}", f.refusal);
                            let got = f.plan.chosen.as_ref().and_then(|c| c.load.clone());
                            assert_eq!(got, want, "{name} on {preset} at {level}");
                            loads += usize::from(got.is_some());
                        }
                        (Err(f), Ok(_)) => panic!("{name} on {preset} at {level}: fit refuses where run loads: {}", f.what),
                    }
                }
            }
        }
        assert!(
            pairs == configs.len() * Machine::PRESETS.len() * crate::levels::names_now().len() && loads > 40 && refusals > 200,
            "{pairs} {loads} {refusals}"
        );
    }

    /// The context limits come from the table: past the family's own limit, or the model's, `fit`, `run`'s sizing and the table give one refusal; the default
    /// context is the table's, whichever path sizes it.
    #[test]
    fn context_limits_and_defaults_are_the_tables() {
        let row = crate::support::row(crate::support::Family::Qwen3);
        let r = crate::support::context_check("dense-36l", row, 40960, Some(100_000)).unwrap_err();
        assert_eq!(
            (r.what.as_str(), r.fix.as_str()),
            ("dense-36l takes at most 40960 tokens of context here, and 100000 were asked for", "Ask for less: --context 40960")
        );
        // (no limit but the model's own: a longer window takes a longer context, #181)
        assert!(crate::support::context_check("m", row, 262_144, Some(100_000)).is_ok() && row.max_ctx.is_none());
        assert!(crate::support::context_check("m", row, 262_144, Some(300_000)).unwrap_err().what.contains("at most 262144"), "the window");
        assert!(crate::support::context_check("m", row, 8192, None).is_ok() && crate::support::context_check("m", row, 8192, Some(8192)).is_ok());
        assert_eq!(crate::support::default_context(row, 40960), sizing::CTX_WANT);
        assert_eq!(crate::support::default_context(crate::support::row(crate::support::Family::Gemma4), 262_144), LOSSY_CTX);
        assert_eq!(crate::support::default_context(crate::support::row(crate::support::Family::Gemma4), 8192), 8192, "never more than the model has");
        // (fit, the Qwen3 path and the lossy path say the same thing of an impossible context)
        let dir = model_dir("ctx", "dense-36l", DENSE_36L);
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4090", "--context", "100000"])).err().unwrap();
        let a = args(&["run", "dense-36l", "--context", "100000"]);
        let cfg = crate::weights::Config::parse(DENSE_36L, "config.json", None).unwrap();
        let m = Machine::preset("rtx4090").unwrap();
        let r = sizing::qwen3_plan(&a, &cfg, &crate::cli::short_name(dir.to_str().unwrap()), &gpu_of(&m.devices[0], 0), None, 1).unwrap_err();
        assert_eq!((f.what, f.fix, f.code), (r.what, r.fix, r.code));
    }

    /// What the last load took beyond its plan is the next plan's already-used memory: nothing before a load, nothing where it took less than planned or said nothing
    /// of the GPU, the difference where it took more, and at most 1 GiB.
    #[test]
    fn the_planner_is_calibrated_by_the_last_load() {
        let dir = model_dir("calib", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
        let model = format!("{}:kestrel", dir.to_str().unwrap());
        let lp = planned(&args(&["fit", &model, "--machine", "rtx4080s"])).unwrap().plan.chosen.unwrap().load.unwrap();
        let root = std::env::temp_dir().join(format!("glyd-plan-calib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let planned_used = lp.gpu_total() - lp.reserve;
        let calib = |used: u64| {
            remember_in(&root, &model, &lp, lp.weights, used);
            calibration_in(&root, &model, lp.level, &lp.gpu)
        };
        assert_eq!(calibration_in(&root, &model, lp.level, &lp.gpu), 0, "no load yet");
        assert_eq!(calib(planned_used - (200 << 20)), 0, "took less than planned");
        assert_eq!(calib(0), 0, "said nothing of the GPU");
        assert_eq!(calib(planned_used + (300 << 20)), 300 << 20, "took 300 MiB more");
        assert_eq!(calib(planned_used + (5 << 30)), 1 << 30, "at most a GiB: another program's");
        assert_eq!(calibration_in(&root, &model, "linnet", &lp.gpu), 0, "another level");
        let _ = std::fs::remove_dir_all(&root);
        // (and it is the reserve's: the plan says the free memory as it was)
        let mut p = lp.clone();
        let before = (p.gpu_total(), p.free);
        sizing::calibrated(&mut p, lp.free, 300 << 20);
        assert_eq!((p.gpu_total(), p.free, p.reserve), (before.0 + (300 << 20), before.1, lp.reserve + (300 << 20)));
    }

    /// A table of the tensors a fixture lists (name -> [type, shape]): the headers a real checkpoint's files have.
    fn table_of(tensors: &Value) -> crate::sizes::Table {
        let rows = tensors
            .as_object()
            .unwrap()
            .iter()
            .map(|(name, t)| {
                let (dtype, shape) = (t.as_array().unwrap()[0].as_str().unwrap().to_string(), t.as_array().unwrap()[1].as_u64s().unwrap());
                let width = match dtype.as_str() {
                    "F32" => 4,
                    "F8_E4M3" | "I8" | "U8" => 1,
                    _ => 2,
                };
                crate::sizes::Row { name: name.clone(), dtype, bytes: shape.iter().product::<u64>() * width, shape }
            })
            .collect();
        crate::sizes::Table { rows }
    }

    /// P2b: a model's parameters counted from its tensors' headers are the checkpoint's (every weight of the parts a plan counts: the vision tower is left out, the
    /// multi-token-prediction head is counted only where the model drafts with it), where config.json's estimate is not: for the recent families whose headers the
    /// fixtures hold as tensor lists (GLM-5.3-Flash, Qwen3.5 at 0.8B and 9B) within 1%; the recorded headers of Kimi-K3, DeepSeek-V4-Flash and the others, whose
    /// packed experts count by their bytes, are src/sizes.rs's `recorded_headers_are_the_hubs_file_sizes`.
    #[test]
    fn a_shape_from_the_headers_is_the_checkpoints() {
        use crate::sizes::{classify, Part};
        let glm = json::parse(&fixture("glm5_next_tensors.json")).unwrap();
        let q35 = json::parse(&fixture("qwen35_tensors.json")).unwrap();
        let q35c = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let mut cases = vec![("GLM-5.3-Flash", fixture("glm5_next_config.json"), table_of(glm.get("tensors").unwrap()))];
        for m in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-9B"] {
            cases.push((m, json::to_compact(q35c.get(m).unwrap()), table_of(q35.get(m).unwrap())));
        }
        for (name, config, table) in &cases {
            let base = Shape::from_config(config).unwrap();
            let sh = base.clone().with_table(table);
            let counted: f64 = table
                .rows
                .iter()
                .filter(|r| match classify(&r.name, sh.layers) {
                    Part::Vision => false,
                    Part::Mtp => sh.mtp,
                    _ => true,
                })
                .map(|r| r.params().unwrap_or(0) as f64)
                .sum();
            assert!((sh.params() / counted - 1.0).abs() < 0.01, "{name}: {:.4e} parameters from the headers, {:.4e} in the checkpoint", sh.params(), counted);
            // (a vision tower in the checkpoint is not in the shape: the Qwen3.5 releases have one)
            if name.starts_with("Qwen/Qwen3.5") {
                let all: f64 = table.rows.iter().map(|r| r.params().unwrap_or(0) as f64).sum();
                assert!(table.rows.iter().any(|r| classify(&r.name, sh.layers) == Part::Vision) && sh.params() < all, "{name}");
            }
            // (an MoE keeps its experts apart: the routed share is the table's)
            assert_eq!(sh.is_moe(), base.is_moe(), "{name}");
            if sh.is_moe() {
                let routed: f64 =
                    table.rows.iter().filter(|r| classify(&r.name, sh.layers) == Part::RoutedExperts).map(|r| r.params().unwrap_or(0) as f64).sum();
                assert!(
                    (sh.routed - routed).abs() <= 1e-9 * routed.max(1.0),
                    "{name}: {:.4e} routed from the headers, {routed:.4e} in the checkpoint",
                    sh.routed
                );
            }
        }
        // (a table with none of the parts changes nothing)
        let base = Shape::from_config(&fixture("gemma4_12b_config.json")).unwrap();
        assert_eq!(base.clone().with_table(&crate::sizes::Table::default()).params(), base.params());
    }

    /// A server of a model whose experts are in the expert cache, on one GPU (#239, the planner's rule for every route): every user's keys, values and states at the
    /// context first, as the pools take them (`rows::SeqRoom`, each user's whole context), the engine's work kept apart, the cache's places what is left; `--users`
    /// held (eight here, where the plan held one and its pools then had no block), or refused in words with the numbers where the GPU leaves no place for a token's
    /// experts beside them. GLM-5.3 as released (its headers), on a GPU of the room asked for.
    #[test]
    fn a_cached_models_users_come_before_its_places() {
        let (config, table) = (fixture("glm_moe_dsa_config.json"), glm53_table());
        let nl = crate::dynamic::split::config_num(&config, "num_hidden_layers").unwrap();
        let src = sizing::release_experts(&crate::dynamic::tables::off_gpu(&table, &mc(&config)).0, &mc(&config), nl, false).unwrap();
        let (layers, ctx) = (src.moe.iter().filter(|&&m| m).count() as u64, 4096usize);
        // (eight users' whole contexts as the pools hold them: the executor's rule)
        let c = crate::runtime::config::ModelConfig::parse(&config).unwrap();
        let low = crate::dynamic::split::lowered_of(&c, ctx + sizing::DYN_CHUNK + 16).unwrap();
        let seq = crate::dynamic::SeqRoom::of(&low, ctx, sizing::DYN_CHUNK);
        let eight = seq.plan(8, u64::MAX).unwrap();
        assert!(eight.0 == 8 && eight.1 > seq.least_bytes(1), "{eight:?}");
        let weights = src.dense.iter().sum::<u64>() + src.base;
        // (the least free memory whose room holds `want`)
        let gpu_for = |want: u64| {
            let (_, free) = (0..48).fold((0u64, 1u64 << 40), |(lo, hi), _| {
                let mid = lo + (hi - lo) / 2;
                if crate::plan::dynamic_room_of(mid) >= want {
                    (lo, mid)
                } else {
                    (mid + 1, hi)
                }
            });
            Target { ordinal: 0, name: "NVIDIA A10".into(), cc: (8, 6), total: free, free, host: None, cublas: Some(false) }
        };
        let host = Some(src.all + host_keep(src.all) + (1 << 30));
        let at = ctx.to_string();
        let plan_on = |gpu: &Target, w: &[&str]| {
            sizing::size_dynamic(&args(w), "GLM-5.3", &table, None, &mc(&config), "GLM-5.3", std::slice::from_ref(gpu), host, &|_| false)
        };
        // a GPU whose room holds the weights besides the experts, the eight users and a third of the experts
        let gpu = gpu_for(weights + eight.1 + src.all / 3);
        let room = crate::plan::dynamic_room_of(gpu.free);
        let served = plan_on(&gpu, &["serve", "GLM-5.3", "--context", &at, "--users", "8"]).unwrap();
        // the eight users held, their bytes the pools' for each one's whole context
        assert_eq!((served.users, served.kv, served.context), (8, eight.1, ctx), "{}", served.text());
        // the places what is left of the room after the weights besides the experts and the users' bytes, every layer's alike on one GPU
        let places = ((room - weights - eight.1) / (layers * src.place)) as usize;
        assert!(places > src.top_k && places < src.experts, "{places} of {}", src.experts);
        let sp = served.spread.as_ref().unwrap();
        assert_eq!((sp.cuts.len(), sp.places.clone()), (0, vec![places]), "{}", served.text());
        assert!(served.weights_on_gpu() + served.kv <= room, "{}", served.text());
        // one sequence (a run) takes the places that are left beside it; `fit --users 8` plans what `serve` loads
        let run = plan_on(&gpu, &["run", "GLM-5.3", "--context", &at]).unwrap();
        assert!(run.users == 1 && run.kv < served.kv && run.spread.as_ref().unwrap().places[0] >= places, "{}", run.text());
        let fit = plan_on(&gpu, &["fit", "GLM-5.3", "--context", &at, "--users", "8"]).unwrap();
        assert_eq!(fit, served);
        // a GPU whose room holds the eight users and a token's experts a layer: eight served with the least places, sixty-four refused with the numbers
        let small = gpu_for(weights + eight.1 + src.token_bytes());
        let p = plan_on(&small, &["serve", "GLM-5.3", "--context", &at, "--users", "8"]).unwrap();
        assert_eq!((p.users, p.spread.as_ref().unwrap().places.clone()), (8, vec![src.top_k]), "{}", p.text());
        let e = plan_on(&small, &["serve", "GLM-5.3", "--context", &at, "--users", "64"]).unwrap_err();
        assert!(e.what.contains(&format!("for 64 users at {ctx} tokens of context")) && e.what.contains("keys, values and states for the users"), "{}", e.what);
        assert!(e.fix.contains("Ask for fewer users (--users 8)"), "{}", e.fix);
    }

    /// P2b: a model of the dynamic route is planned before its files are here, from its shards' headers by ranges, and the plan is the one its files give once they
    /// are: GLM-5.3-Flash's tensors (names, types and shapes of the real header, every large dimension cut by 64 so that the shards are megabytes) on a Hub in
    /// miniature, against the same shards in a directory, on each machine that holds them.
    #[test]
    fn a_model_is_planned_from_the_hubs_headers_as_from_its_files() {
        let tensors = json::parse(&fixture("glm5_next_tensors.json")).unwrap();
        let rows: Vec<(String, String, Vec<u64>)> = tensors
            .get("tensors")
            .and_then(Value::as_object)
            .unwrap()
            .iter()
            .map(|(n, t)| {
                let (d, sh) = (t.as_array().unwrap()[0].as_str().unwrap().to_string(), t.as_array().unwrap()[1].as_u64s().unwrap());
                (n.clone(), d, sh.into_iter().map(|x| if x >= 256 { x / 64 } else { x }).collect())
            })
            .collect();
        let refs: Vec<(&str, &str, &[u64])> = rows.iter().map(|(n, d, s)| (n.as_str(), d.as_str(), s.as_slice())).collect();
        let file = crate::sizes::tests::safetensors(&refs);
        let config = fixture("glm5_next_config.json");
        let (_m, hub, hub_dir) =
            crate::hub::tests::mock_with(vec![("config.json".into(), config.clone().into_bytes()), ("model.safetensors".into(), file.clone())]);
        let remote = hub.list("org/model", "main").unwrap();
        let root = std::env::temp_dir().join(format!("glyd-plan-hub-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let remote_table = crate::sizes::Table::from_hub_in(&root, &hub, &remote).unwrap();
        let dir = model_dir("hubplan", "GLM-5.3-Flash", &config);
        std::fs::write(dir.join("model.safetensors"), &file).unwrap();
        let local_table = crate::sizes::Table::from_dir(&dir).unwrap();
        assert_eq!(remote_table, local_table, "the headers by ranges are the files' headers");
        let mut planned_on = 0;
        for preset in ["rtx4080s", "2x3090", "8xh100"] {
            let m = Machine::preset(preset).unwrap();
            let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
            let plan = |t: &crate::sizes::Table| {
                sizing::size_dynamic(
                    &args(&["run", "GLM-5.3-Flash"]),
                    "GLM-5.3-Flash",
                    t,
                    None,
                    &mc(&config),
                    "GLM-5.3-Flash",
                    &devs,
                    Some(m.ram_free),
                    &|_| false,
                )
            };
            match (plan(&remote_table), plan(&local_table)) {
                (Ok(a), Ok(b)) => {
                    assert_eq!(a, b, "{preset}");
                    planned_on += 1;
                }
                (Err(a), Err(b)) => assert_eq!((a.what, a.fix), (b.what, b.fix), "{preset}"),
                _ => panic!("{preset}: a plan from the headers and one from the files disagree"),
            }
        }
        assert!(planned_on >= 2, "{planned_on}");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&hub_dir);
    }

    /// The ladder, on a loader's answers made up: nothing to say where the model loads as asked; a shorter context is a step that costs nothing; experts in the computer's
    /// memory a step with its cost, asked about over 30%; a lower level always asked about; and the first refusal where no level loads.
    #[test]
    fn the_ladder_takes_its_steps_in_order_and_prices_them() {
        let dir = model_dir("ladder", "Nemotron-H", &fixture("nemotron_h_config.json"));
        let model = format!("{}:linnet", dir.to_str().unwrap());
        let f = planned(&args(&["fit", &model, "--machine", "a100-80g"])).unwrap();
        let (sh, m, fam) = (&f.shape, &f.machine, f.family);
        // (linnet's 78 GiB with its experts in the computer's memory on an 80 GB card: made whole here, the loader's answers are made up below)
        let base = LoadPlan { experts: None, ..f.plan.chosen.as_ref().and_then(|c| c.load.clone()).expect("linnet loads on 80 GB") };
        let name = dir.to_str().unwrap();
        let named = std::cell::Cell::new(false);
        let go = |asked: &'static str, want: usize, answers: Vec<(&'static str, Result<Option<LoadPlan>, String>)>| {
            let size = |l: &'static str, _ctx: usize| match answers.iter().find(|a| a.0 == l) {
                Some((_, Ok(p))) => Ok(p.clone()),
                Some((_, Err(w))) => Err(crate::ui::Refusal::unsupported(w.clone(), "")),
                None => Err(crate::ui::Refusal::unsupported(format!("no answer for {l}"), "")),
            };
            ladder(sh, m, fam, name, asked, named.get(), want, &size)
        };
        // as asked: no step, nothing said
        let l = go("linnet", base.context, vec![("linnet", Ok(Some(base.clone())))]);
        assert!(l.is_as_asked() && l.steps.is_empty() && !l.needs_confirmation() && l.report().is_empty());
        // a shorter context: the loader's, said, no cost, not asked about
        let short = LoadPlan { context: 4096, ..base.clone() };
        let l = go("linnet", 32768, vec![("linnet", Ok(Some(short.clone())))]);
        assert_eq!(l.steps.iter().map(|s| (s.kind, s.cost_pct, s.confirm)).collect::<Vec<_>>(), vec![(StepKind::ShorterContext, 0.0, false)]);
        assert!(l.text().contains("1. shorter context: 4096 tokens where 32768 were wanted (no change in speed)"), "{}", l.text());
        // experts in the computer's memory: a cache of a few places is far slower than the GPU alone, a cache of most of them is not
        let cache = |slots: usize| crate::offload::CachePlan {
            layers: 40,
            experts: 512,
            slots,
            expert_bytes: 3 << 20,
            in_place: false,
            ram: 40 * 512 * (3 << 20),
            own: None,
            copied: false,
        };
        let tight = LoadPlan { experts: Some(cache(26)), ..base.clone() };
        let roomy = LoadPlan { experts: Some(cache(500)), ..base.clone() };
        let l = go("linnet", base.context, vec![("linnet", Ok(Some(tight)))]);
        assert_eq!(l.steps.len(), 1);
        assert!(
            l.steps[0].kind == StepKind::ExpertsInRam && l.steps[0].cost_pct > CONFIRM_COST_PCT && l.steps[0].confirm && l.needs_confirmation(),
            "{:?}",
            l.steps
        );
        let tight_cost = l.steps[0].cost_pct;
        let l = go("linnet", base.context, vec![("linnet", Ok(Some(roomy)))]);
        // (a cache of nearly every expert is the cheaper step, though the host and the GPU meeting in every layer still costs: the planner's calibrated sync)
        assert!(l.steps[0].cost_pct < tight_cost && l.steps[0].cost_pct > 0.0, "{:?} against {tight_cost}", l.steps);
        // a lower level where the first is refused and no level was named: asked about, whatever it costs, after the context and the experts at that
        // level in the order
        let lower = LoadPlan { level: "wren", context: 8192, experts: Some(cache(500)), ..base.clone() };
        let answers = || vec![("linnet", Err("it needs 90 GiB".into())), ("wren", Ok(Some(lower.clone())))];
        let l = go("linnet", 32768, answers());
        assert_eq!(l.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ShorterContext, StepKind::ExpertsInRam, StepKind::LowerLevel]);
        assert!(l.steps[2].confirm && l.needs_confirmation() && l.plan.as_ref().unwrap().level == "wren" && !l.named && l.lower.is_none());
        assert!(l.report().contains("it loads at the wren level") && l.report().contains("not available: the KV cache's type"), "{}", l.report());
        assert!(l.text().contains("lower level: wren where linnet does not load (no level was named"), "{}", l.text());
        // the same answers for a level that was named: no step to another level, no plan; the refusal is the level's own and the lower one is told
        named.set(true);
        let l = go("linnet", 32768, answers());
        assert!(l.named && l.plan.is_none() && l.steps.is_empty() && !l.needs_confirmation() && !l.is_as_asked());
        assert_eq!((l.lower, l.refusal.as_ref().map(|r| r.what.as_str())), (Some(("wren", 8192)), Some("it needs 90 GiB")));
        let report = l.report();
        assert!(
            report.starts_with("The ladder, from linnet at 32768 tokens: no step loads it (it needs 90 GiB).\n")
                && report.contains("  It loads at the wren level (8192 tokens). A level that is named is that level or a refusal, never another, with --yes or without: name wren to run it.\n"),
            "{report}"
        );
        assert_eq!((l.json()["named"].as_bool(), l.json()["lower"].as_str(), l.json()["loads"].as_bool()), (Some(true), Some("wren"), Some(false)));
        // (a named level that loads keeps its own steps: the context, the experts in memory)
        let l = go("linnet", 32768, vec![("linnet", Ok(Some(short.clone())))]);
        assert_eq!((l.plan.as_ref().map(|p| p.level), l.steps.len(), l.lower), (Some("linnet"), 1, None));
        named.set(false);
        // a shorter context before a lower level: a loader that refuses the context wanted and takes a shorter one (Gemma 4's, which does not shorten it itself) is taken at
        // the longest that fits, and below the floor the lower level is
        let at = |most: usize| {
            let b = base.clone();
            move |l: &'static str, ctx: usize| match l {
                "linnet" if ctx <= most => Ok(Some(LoadPlan { context: ctx, ..b.clone() })),
                "wren" => Ok(Some(LoadPlan { level: "wren", ..b.clone() })),
                _ => Err(crate::ui::Refusal::unsupported(format!("{l} at {ctx} tokens"), "")),
            }
        };
        let l = ladder(sh, m, fam, name, "linnet", false, 262144, &at(65536));
        assert_eq!(l.plan.as_ref().map(|p| (p.level, p.context)), Some(("linnet", 65536)));
        assert_eq!(l.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ShorterContext]);
        let l = ladder(sh, m, fam, name, "linnet", false, 262144, &at(4096));
        assert_eq!(l.plan.as_ref().map(|p| p.level), Some("wren"), "4096 is below the floor of {PREFERRED_CTX}");
        // dense layers in the computer's memory (the dynamic route's plan, src/dense_ram.rs): a step after the experts, priced by itself (their bytes over the link, every token)
        let spread = |dense: usize, dense_bytes: u64| Spread {
            cuts: vec![],
            devices: vec![0],
            across: false,
            coded: false,
            twelve: false,
            places: vec![26],
            experts_per_layer: 512,
            host_bytes: 40 * 512 * (3 << 20),
            host_per_stage: vec![40 * 512 * (3 << 20)],
            gpu_bytes: base.weights,
            dense,
            dense_bytes,
            tables: 0,
            stage_bytes: Vec::new(),
        };
        let without = go("linnet", base.context, vec![("linnet", Ok(Some(LoadPlan { spread: Some(spread(0, 0)), ..base.clone() })))]);
        assert_eq!(without.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ExpertsInRam]);
        let with = go("linnet", base.context, vec![("linnet", Ok(Some(LoadPlan { spread: Some(spread(2, 2 << 30)), ..base.clone() })))]);
        assert_eq!(with.steps.iter().map(|s| s.kind).collect::<Vec<_>>(), vec![StepKind::ExpertsInRam, StepKind::DenseInRam]);
        assert_eq!(with.steps[0].cost_pct, without.steps[0].cost_pct, "the experts' step costs what it does without the dense one");
        // (2 GiB over a 25 GB/s link is 86 ms a token more: over 30% of any speed this model has on the card)
        assert!(with.steps[1].cost_pct > CONFIRM_COST_PCT && with.steps[1].confirm, "{:?}", with.steps);
        assert!(with.text().contains("dense layers in the computer's memory: the last 2 layers' matrices (2.0 GiB) there"), "{}", with.text());
        assert_eq!(with.json()["steps"][1]["kind"], "dense_in_ram");
        // nothing loads: the first refusal, no plan
        let l = go("linnet", 32768, vec![("linnet", Err("first".into())), ("wren", Err("second".into())), ("hummingbird", Err("third".into()))]);
        assert!(l.plan.is_none() && l.refusal.as_ref().is_some_and(|r| r.what == "first") && l.report().contains("no step loads it (first)"));
        // a path not sized by its loader: the ladder says nothing
        let l = go("linnet", 32768, vec![("linnet", Ok(None))]);
        assert!(l.plan.is_none() && l.steps.is_empty() && l.refusal.is_none());
    }

    /// GLM-5.3's release as its headers list it (tests/fixtures/glm_moe_dsa_tensors.json: its tensors, and its experts' as runs of the same names).
    fn glm53_table() -> crate::sizes::Table {
        let t = json::parse(&fixture("glm_moe_dsa_tensors.json")).unwrap();
        let row = |name: String, v: &Value| {
            let (dtype, shape) = (v.as_array().unwrap()[0].as_str().unwrap().to_string(), v.as_array().unwrap()[1].as_u64s().unwrap());
            let width = match dtype.as_str() {
                "F8_E4M3" => 1,
                "BF16" => 2,
                _ => 4,
            };
            crate::sizes::Row { bytes: shape.iter().product::<u64>() * width, name, dtype, shape }
        };
        let mut rows: Vec<crate::sizes::Row> = t.get("tensors").and_then(Value::as_object).unwrap().iter().map(|(n, v)| row(n.clone(), v)).collect();
        for run in t.get("runs").and_then(Value::as_array).unwrap() {
            let p = run.get("prefix").and_then(Value::as_str).unwrap();
            for e in 0..run.get("count").and_then(Value::as_u64).unwrap() {
                rows.extend(run.get("tensors").and_then(Value::as_object).unwrap().iter().map(|(n, v)| row(format!("{p}{e}.{n}"), v)));
            }
        }
        crate::sizes::Table { rows }
    }

    /// GLM-5.3's release (tests/fixtures/glm_moe_dsa_tensors.json, its headers): each layer's bytes count its latent attention's kv_b_proj and its indexer's
    /// products, released in FP8, at the bf16 the loader holds them as (two bytes a value: 23.9 MB more on a layer with its own indexer, 14.7 MB on one
    /// lent its picks); a stage begins only at a layer whose indexer is its own (layers 0, 1, 2, then every fourth: `stage_starts`), and the cuts over
    /// eight GPUs of 136 GB are at such layers.
    #[test]
    fn glm53_stages_begin_where_an_indexer_picks() {
        let table = glm53_table();
        let (per, _) = crate::dynamic::split::layer_bytes_table(&table, 78, 100, 100, &|_| true);
        let raw = |l: usize| table.rows.iter().filter(|r| crate::sizes::layer_of(&r.name) == Some(l)).map(|r| r.bytes).sum::<u64>();
        assert_eq!((per[2] - raw(2), per[3] - raw(3)), (28672 * 512 + 4096 * 2048 + 128 * 6144, 28672 * 512));
        let text = fixture("glm_moe_dsa_config.json");
        let starts = sizing::stage_starts(&mc(&text), 78);
        let firsts: Vec<usize> = (0..78).filter(|&l| starts[l]).collect();
        assert_eq!(firsts, [0, 1, 2].into_iter().chain((6..78).step_by(4)).collect::<Vec<usize>>());
        let room: Vec<(i32, u64)> = (0..8).map(|g| (g, 136_000_000_000)).collect();
        let (_, cut, _, _) = crate::dynamic::split::fit_table_with(&table, 78, &room, true, false, &[], &starts);
        let (cuts, devices) = cut.expect("eight GPUs of 136 GB hold it");
        assert!(devices.len() > 1 && cuts.iter().all(|&c| starts[c]), "{cuts:?}");
        // (R12, #232: where its GPUs do not hold it, eight of 80 GB (its 704 GiB with its draft layer, 684 of them its experts), its experts in the expert cache as released (its
        // row's `ExpertCache::Release`): every expert in the computer's memory, places for at least a token's on each GPU, each stage beginning at a layer
        // whose indexer is its own (a stage of few layers of experts may hold all of its own); refused with the numbers where the computer's memory does
        // not hold the experts)
        let m = Machine::preset("8xh100").unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let plan = |host: u64| sizing::size_dynamic(&args(&["run", "GLM-5.3"]), "GLM-5.3", &table, None, &mc(&text), "GLM-5.3", &devs, Some(host), &|_| false);
        let p = plan(m.ram_free).unwrap();
        let (sp, c) = (p.spread.as_ref().unwrap(), p.experts.expect("its experts in the computer's memory"));
        assert!(!sp.cuts.is_empty() && sp.cuts.iter().all(|&l| starts[l]), "{:?}", sp.cuts);
        let some = sp.places.iter().all(|&x| (8..=256).contains(&x)) && sp.places.iter().any(|&x| x < 256);
        assert!((c.experts, c.layers) == (256, 75) && some && sp.host_bytes > 600 << 30, "{c:?} {sp:?}");
        let r = plan(256 << 30).unwrap_err();
        // (the model's 75 layers of experts, 675 GiB: its draft layer's are not the model's)
        assert!(
            r.what.starts_with(
                "GLM-5.3 keeps the experts its GPUs do not hold in the computer's memory: they take 675.2 GiB, and 256.0 GiB is free, where it needs "
            ),
            "{r}"
        );
        assert!(r.what.contains(" kept for the system, which --host-margin GIB sets)"), "{r}");
        // (a split asked for at a layer that takes another stage's picks (7: the layer before it, 6, has its indexer's own) is refused by the plan in the loader's words, and one at a
        // layer with its own is not refused for that)
        let cut = |l: usize| {
            let a = args(&["run", "GLM-5.3", "--split", &l.to_string(), "--devices", "0,1"]);
            sizing::size_dynamic(&a, "GLM-5.3", &table, None, &mc(&text), "GLM-5.3", &devs, Some(m.ram_free), &|_| false).err().map(|r| r.what)
        };
        assert_eq!(cut(7).as_deref(), Some("a latent attention model: layer 7 takes the picks of a layer of another stage: a split must keep them together"));
        assert!(!cut(6).is_some_and(|w| w.contains("takes the picks")), "{:?}", cut(6));
    }

    /// DeepSeek-V4.1's release (tests/fixtures/headers/DeepSeek-V4.1-Flash-1017.json, its files' headers) on its reference machine, eight H100s: its Engram tables
    /// (two of 384M rows of 256 in FP8 with their scales, 189 GiB) read by rows on the host, none of the GPUs' bytes; its 40 layers cut over the GPUs only where
    /// no layer after a cut reads a compressed part of a layer before it (its kv sources 2, 8, 14, 20 and the candidate source 20: stages begin at 0, 1, 2, 8,
    /// 14 or 20), and its experts, which the GPUs do not hold so cut (layers 20-39 are one stage), in the expert cache as released, every one in the computer's
    /// memory. A computer of too little memory for its experts refuses it with the numbers.
    #[test]
    fn deepseek_v41_flash_plans_on_eight_h100s() {
        let h: Value = json::parse(&fixture("headers/DeepSeek-V4.1-Flash-1017.json")).unwrap();
        let text = h.get("config").and_then(Value::as_str).unwrap().to_string();
        let groups: Vec<crate::sizes::Group> = h
            .get("groups")
            .and_then(Value::as_array)
            .unwrap()
            .iter()
            .map(|g| crate::sizes::Group {
                mask: g.get("mask").and_then(Value::as_str).unwrap().to_string(),
                dtype: g.get("dtype").and_then(Value::as_str).unwrap().to_string(),
                shape: g.get("shape").unwrap().as_u64s().unwrap(),
                bytes: g.get("bytes").and_then(Value::as_u64).unwrap(),
                layers: g.get("layers").unwrap().as_u64s().unwrap().into_iter().map(|l| l as usize).collect(),
                experts: g.get("experts").and_then(Value::as_u64).unwrap() as usize,
            })
            .collect();
        let table = crate::sizes::Table::expand(&groups);
        let starts = sizing::stage_starts(&mc(&text), 40);
        let firsts: Vec<usize> = (0..40).filter(|&l| starts[l]).collect();
        assert_eq!(firsts, [0, 1, 2, 8, 14, 20]);
        // (the tables on the host: both layers' rows and their scales, as stored)
        let host: u64 = table.rows.iter().filter(|r| r.name.contains(".engram.embed.")).map(|r| r.bytes).sum();
        assert_eq!(host, 98_305_579_008 + 3_072_049_344 + 98_308_270_592 + 3_072_133_456);
        assert_eq!(crate::dynamic::tables::off_gpu(&table, &mc(&text)).1, host);
        let m = Machine::preset("8xh100").unwrap();
        let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
        let name = "DeepSeek-V4.1-Flash-1017";
        let plan = |host: u64| sizing::size_dynamic(&args(&["run", name]), name, &table, None, &mc(&text), "DeepSeek-V4.1", &devs, Some(host), &|_| false);
        let p = plan(m.ram_free).unwrap_or_else(|r| panic!("{r:?}"));
        let (sp, c) = (p.spread.as_ref().unwrap(), p.experts.expect("its experts in the computer's memory"));
        assert!(!sp.cuts.is_empty() && sp.cuts.iter().all(|&l| starts[l]), "{:?}", sp.cuts);
        assert!(sp.tables == host && sp.devices.len() == sp.cuts.len() + 1 && sp.places.iter().all(|&x| (6..=384).contains(&x)), "{sp:?}");
        assert!((c.experts, c.layers) == (384, 40) && sp.host_bytes > 260 << 30, "{c:?}");
        assert!(p.gpu_total() <= p.free, "{p:?}");
        // (its experts, 40 layers of 384, 268.9 GiB: the computer's memory must hold them)
        let r = plan(200 << 30).unwrap_err();
        assert!(r.what.starts_with("DeepSeek-V4.1-Flash-1017 keeps the experts its GPUs do not hold in the computer's memory: they take "), "{r:?}");
        // (a split asked for inside the layers that read layer 20's parts is refused in the loader's words; one at 20 is not refused for that)
        let cut = |l: usize| {
            let a = args(&["run", name, "--split", &l.to_string(), "--devices", "0,1"]);
            sizing::size_dynamic(&a, name, &table, None, &mc(&text), "DeepSeek-V4.1", &devs, Some(m.ram_free), &|_| false).err().map(|r| r.what)
        };
        assert_eq!(cut(25), Some(crate::dynamic::lower_comp::split_apart_parts(25)));
        assert!(!cut(20).is_some_and(|w| w.contains("compressed part")), "{:?}", cut(20));
    }

    /// The plan refuses a split by the rule the loader keeps: a stage begins at a layer whose indexer is its own. On GLM-5.3's random case (a layer of its own and one more, then
    /// two that take its picks) `stage_starts` says what the loader says of the stage beginning at each layer, and the words are the loader's.
    #[test]
    fn the_plans_stage_starts_are_the_loaders() {
        use crate::dynamic::{
            lower::{latent_moe, split_apart_picks},
            Stage,
        };
        let text = fixture("glm_moe_dsa_toy_config.json");
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let starts = sizing::stage_starts(&mc(&text), 4);
        assert_eq!(starts, [true, true, false, false]);
        for c in 1..4 {
            let loaded = latent_moe(&kinds, vec![1], 4096, &Stage { layers: (c, 4), first: false, last: true });
            assert_eq!(loaded.is_err(), !starts[c], "a stage beginning at layer {c}");
            if let Err(e) = loaded {
                assert_eq!(e.msg, split_apart_picks(c));
            }
        }
    }

    /// A stage of the expert cache's plan begins only where one may (`places_plan_at`: the layers from each such layer to the next on one GPU), and where
    /// every layer may, the plan is `places_plan`'s.
    #[test]
    fn the_caches_stages_begin_where_one_may() {
        let (dense, moe) = (vec![10u64; 8], (0..8).map(|l| l > 0).collect::<Vec<_>>());
        let room = [(0, 100), (1, 100)];
        let free = sizing::places_plan(&dense, 4, &moe, &room, 2, 64, 4);
        assert_eq!(free, Some((vec![4], vec![0, 1], vec![9, 7])));
        assert_eq!(sizing::places_plan_at(&dense, 4, &moe, &room, 2, 64, 4, &[true; 8]), free);
        let may: Vec<bool> = (0..8).map(|l| l != 4).collect();
        let (cuts, _, places) = sizing::places_plan_at(&dense, 4, &moe, &room, 2, 64, 4, &may).expect("two GPUs hold it");
        assert!(cuts.len() == 1 && cuts[0] != 4 && places.iter().all(|&p| p >= 4), "{cuts:?} {places:?}");
    }

    /// The Qwen3.5 layout with experts at its largest release (Qwen3.8-2.4T-A95B, 92 layers of 512 experts in bf16): no machine of the presets holds it at
    /// any level, and each says so with the numbers: at penguin its experts in the computer's memory take more than any has, at the lossy levels the one
    /// GPU's memory it takes. The tensors are its description's, at their shapes (no index of the release's is in the fixtures).
    #[test]
    fn the_largest_qwen35_layout_with_experts_is_refused_with_its_numbers() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let text = json::to_compact(q35.get("Qwen/Qwen3.8-2.4T-A95B").unwrap());
        let d = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let rows: Vec<crate::sizes::Row> = d
            .names()
            .into_iter()
            .map(|n| {
                let shape: Vec<u64> = d.shapes[&n].iter().map(|&x| x as u64).collect();
                crate::sizes::Row { bytes: shape.iter().product::<u64>() * 2, name: n, dtype: "BF16".into(), shape }
            })
            .collect();
        let table = crate::sizes::Table { rows };
        let all = table.rows.iter().map(|r| r.bytes).sum::<u64>();
        assert!(all > 4_000 << 30, "{} GiB", all >> 30);
        let dir = model_dir("q35-2t", "Qwen3.8-2.4T-A95B", &text);
        for preset in ["a100-80g", "8xh100", "dgx-spark"] {
            let m = Machine::preset(preset).unwrap();
            let devs: Vec<Target> = m.devices.iter().enumerate().map(|(i, d)| Target::of(d, i as i32, Some(m.ram_free))).collect();
            let r = sizing::size_dynamic(&args(&["run", "q"]), "Qwen3.8-2.4T-A95B", &table, None, &mc(&text), "Qwen3.5", &devs, Some(m.ram_free), &|_| false)
                .unwrap_err();
            assert!(r.what.contains("keeps the experts its GPUs do not hold in the computer's memory: they take"), "{preset}: {}", r.what);
            for level in ["kestrel", "linnet", "wren"] {
                let layout = crate::levels::layout_of(level).unwrap();
                let model = dir.to_str().unwrap();
                let r = sizing::lossy_plan_with(&args(&["run", model]), model, layout, &mc(&text), None, devs[0].free, &devs[0].name, None, devs[0].host)
                    .unwrap_err();
                assert!(r.what.contains(&format!("at the {level} level takes about")) && r.what.contains("GiB of GPU memory"), "{preset} {level}: {}", r.what);
            }
        }
    }

    /// Layers of experts planned a layer by their own numbers (`places_plan_own`, `CacheOf::own`) are the plan they had where the layers are all alike:
    /// with every layer's own count and bytes the model's one count and one size, the cuts, the GPUs, the places and the bytes are `places_plan_at`'s and
    /// `expert_cache_with`'s of the model sized by one set, on one GPU and several, with dense layers in the computer's memory and without, and a plan's
    /// GPU and host bytes are the same numbers (Nemotron 3 Super's config at each block level). Where the layers differ, the places are the most whose
    /// bytes, each layer's own and no more than the layer has experts, the GPU's room holds: one more place does not fit.
    #[test]
    fn layers_of_experts_all_alike_are_planned_as_before() {
        use crate::weights::Layout;
        let (dense, moe) = (vec![10u64; 8], (0..8).map(|l| l > 0).collect::<Vec<_>>());
        let alike: Vec<(usize, u64)> = moe.iter().map(|&m| if m { (64, 2) } else { (0, 0) }).collect();
        let ram = vec![6u64; 8];
        let rooms: [&[(i32, u64)]; 7] =
            [&[(0, 100)], &[(0, 100), (1, 100)], &[(0, 70), (1, 60), (2, 90)], &[(0, 50), (1, 50)], &[(0, 10_000)], &[(0, 97)], &[(0, 12), (1, 300)]];
        for room in rooms {
            for least in [1, 4, 9] {
                for may in [vec![], vec![true, false, true, true, false, false, true, false]] {
                    let own = sizing::places_plan_own(&dense, 4, &moe, room, 2, 64, least, &may, &alike);
                    assert_eq!(own, sizing::places_plan_at(&dense, 4, &moe, room, 2, 64, least, &may), "{room:?}, at least {least}");
                    let own = sizing::places_plan_dense_own(&dense, 4, &moe, room, 2, 64, least, &ram, &may, &alike);
                    assert_eq!(own, sizing::places_plan_dense(&dense, 4, &moe, room, 2, 64, least, &ram, &may), "{room:?}, at least {least}");
                }
            }
        }
        // (layers that differ: of 3 experts of 2 bytes and of 64 of 5, on one GPU)
        let own = [(0, 0), (3, 2), (64, 5), (3, 2), (64, 5), (64, 2), (3, 5), (64, 5)];
        let held = |p: u64| (1..8).map(|l| p.min(own[l].0 as u64) * own[l].1).sum::<u64>();
        let (cuts, _, places) = sizing::places_plan_own(&dense, 4, &moe, &[(0, 400)], 5, 64, 4, &[], &own).unwrap();
        let p = places[0] as u64;
        assert!(cuts.is_empty() && 84 + held(p) <= 400 && 84 + held(p + 1) > 400 && p > 4, "{p} places");
        // (the three layers of 3 experts hold them all; by the largest expert's bytes and the most experts for every layer, fewer places would fit)
        assert_eq!((p, held(p)), (17, 6 + 6 + 15 + 3 * 17 * 5 + 17 * 2));
        let (_, _, by_most) = sizing::places_plan_at(&dense, 4, &moe, &[(0, 400)], 5, 64, 4, &[]).unwrap();
        assert!(by_most[0] < places[0], "{by_most:?}");
        // (a real model whose layers are alike, each layer given its own numbers: the same cache and the same plan's bytes)
        let c = mc(&fixture("nemotron_h_config.json"));
        let d = crate::runtime::describe::describe_config(&c).unwrap();
        let x = sizing::MoeShape::of(&d, &c).unwrap();
        assert!(!x.differ());
        for layout in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let one = x.cache_of(&c, layout, 80 << 30, &[]).unwrap();
            assert!(one.own.is_empty());
            let each = sizing::CacheOf { own: one.moe.iter().map(|&m| if m { (one.experts, one.place) } else { (0, 0) }).collect(), ..one.clone() };
            for free in [16u64, 24, 48, 80] {
                let ask = sizing::CacheAsk { least: Some(one.top_k), ram_least: None, host_memory: None };
                let (a, b) =
                    (sizing::expert_cache_with(&one, ask, &[(0, free << 30)], &[], None), sizing::expert_cache_with(&each, ask, &[(0, free << 30)], &[], None));
                assert_eq!(format!("{a:?}"), format!("{b:?}"), "{layout:?}, {free} GiB");
                if let (Ok(a), Ok(_)) = (a, b) {
                    let (p, q) = (one.plan(a.places[0], false, a.ram), each.plan(a.places[0], false, a.ram));
                    assert_eq!((p.own, q.own), (None, Some((p.host_bytes(), p.gpu_bytes()))), "{layout:?}, {free} GiB");
                    assert_eq!((p.host_bytes(), p.gpu_bytes(), one.token_bytes()), (q.host_bytes(), q.gpu_bytes(), each.token_bytes()));
                }
            }
        }
    }

    /// Nemotron 3.5 Bolt's release (its recorded header: 88 layers, 40 of experts, 240 to 496 a layer, 1,536 to 2,560 wide, 9 a token) is sized a layer by
    /// its own experts at each block level: each layer's count the header's count of its experts and a place of it the level's codes and scales of the
    /// two matrices the header lists for an expert of that layer, every expert's bytes their sum, the level's weights those and the rest of the model,
    /// and the bytes it is packed from the header's bytes of the text model's tensors. On a GPU that does not hold a level, the cache's places are a number a
    /// layer, its bytes each layer's own (no more places than the layer has experts), inside what the GPU has free, and every expert is in the
    /// computer's memory: the plans `fit` gives a 16 GB and a 24 GB card at linnet and wren. The hummingbird level is refused in words.
    #[test]
    fn nemotron_bolt_is_sized_a_layer_by_its_own_experts() {
        use crate::weights::Layout;
        let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
        let (text, header) = recorded_release(name);
        let c = mc(&text);
        let x = sizing::MoeShape::of(&crate::runtime::describe::describe_config(&c).unwrap(), &c).unwrap();
        assert!(x.differ());
        let a = args(&["run", "nvidia/B"]);
        let ups = |l: usize| {
            let p = format!("language_model.backbone.layers.{l}.mixer.experts.");
            header.rows.iter().filter(|r| r.name.starts_with(&p) && r.name.ends_with(".up_proj.weight")).collect::<Vec<_>>()
        };
        let read: u64 = header.rows.iter().filter(|r| r.name.starts_with("language_model.")).map(|r| r.bytes).sum();
        let mut sources = Vec::new();
        for (layout, tag) in [(Layout::Int6, glyd_gpu::pack::INT6_TAG), (Layout::Int5, glyd_gpu::pack::INT5_TAG), (Layout::Int4, glyd_gpu::pack::INT4_TAG)] {
            let lv = sizing::level_of(&a, "nvidia/B", name, layout, &c, None, None, None).unwrap();
            let src = lv.experts.clone().unwrap().unwrap();
            let (mut all, mut largest) = (0, 0);
            for l in 0..88 {
                let want = match ups(l).first() {
                    Some(r) => {
                        let (inter, w) = (r.shape[0] as usize, r.shape[1] as usize);
                        let (u, d) = (crate::moe::expert_strides(tag, inter, w).unwrap(), crate::moe::expert_strides(tag, w, inter).unwrap());
                        (ups(l).len(), u.0 + u.1 + d.0 + d.1)
                    }
                    None => (0, 0),
                };
                assert_eq!((src.own[l], src.moe[l]), (want, want.0 > 0), "layer {l} at {layout:?}");
                (all, largest) = (all + want.0 as u64 * want.1, largest.max(want.1));
            }
            assert_eq!((src.all, src.place, src.experts, src.top_k, src.layers()), (all, largest, 496, 9, 40), "{layout:?}");
            assert_eq!(lv.weights, src.base + src.dense.iter().sum::<u64>() + src.all, "{layout:?}");
            assert_eq!(src.places_bytes(0..88, 496), src.all, "{layout:?}: places for the most experts hold every expert");
            assert_eq!(src.places_bytes(0..88, 9), src.token_bytes(), "{layout:?}");
            // (as released: the header's bytes of the tensors the text model reads)
            assert_eq!((lv.bf16, read), (148_085_469_184, 148_085_469_184), "{layout:?}");
            sources.push((layout, src));
        }
        // (the shape `fit` prints: 74.0 billion parameters, and a token reads each layer's own 9 of its own experts, 1.69 billion of the routed ones)
        let sh = Shape::from_config(&text).unwrap().with_table(&header);
        assert_eq!((sh.layers, sh.moe_layers, sh.experts, sh.topk, sh.routed), (88, 40, 496, 9, 66_144_174_080.0));
        assert!(
            (sh.routed_active() - 1_693_974_528.0).abs() < 1.0 && (sh.params() / 1e9 - 74.04).abs() < 0.01 && (sh.active() / 1e9 - 9.59).abs() < 0.01,
            "{sh:?}"
        );
        let alike = Shape::from_config(&fixture("nemotron_h_config.json")).unwrap();
        assert_eq!((alike.routed_read, alike.routed_share, alike.routed_active()), (0.0, 0.0, alike.routed * 22.0 / 512.0));
        let no = sizing::level_of(&a, "nvidia/B", name, Layout::Hummingbird, &c, None, None, None).map(|_| ()).unwrap_err();
        assert!(no.what.contains("at the hummingbird level, whose packs and places hold one count and one width for every layer"), "{}", no.what);
        // (a card that does not hold the level: places a layer, each layer's own bytes)
        for (layout, src) in sources.iter().filter(|s| s.0 != Layout::Int6) {
            let mut before = 0;
            for (free, slots) in [(15.2f64, [61, 65]), (23.0, [126, 144])] {
                let p =
                    sizing::lossy_plan_with(&a, "nvidia/B", *layout, &c, None, (free * (1u64 << 30) as f64) as u64, "NVIDIA RTX 4090", None, Some(56 << 30))
                        .unwrap();
                let k = p.experts.expect("a cache");
                assert_eq!(k.slots, slots[(*layout == Layout::Int4) as usize], "{layout:?}, {free} GiB free");
                assert_eq!((k.layers, k.experts, k.expert_bytes, k.ram), (40, 496, src.place, src.all), "{layout:?}");
                assert_eq!((k.host_bytes(), k.gpu_bytes()), (src.all, src.places_bytes(0..88, k.slots)), "{layout:?}");
                assert!(k.gpu_bytes() < (k.layers * k.slots) as u64 * k.expert_bytes && k.gpu_bytes() > before, "{layout:?}: each layer's own bytes");
                assert!(p.weights - k.host_bytes() + k.gpu_bytes() < (free * (1u64 << 30) as f64) as u64, "{layout:?}: inside what is free");
                before = k.gpu_bytes();
            }
            let short = sizing::lossy_plan_with(&a, "nvidia/B", *layout, &c, None, 23 << 30, "NVIDIA RTX 4090", None, Some(30 << 30)).unwrap_err();
            assert!(short.what.contains("of the computer's memory"), "{}", short.what);
        }
    }

    /// Nemotron 3.5 Bolt's release as downloaded packs: its config.json exactly as the Hub serves it (the recorded header's: its layers listed in
    /// `layers_block_type` and `block_configs`, 88 entries each, and no `num_hidden_layers`) and its tensors' names, types and shapes give the packer a
    /// plan at each lossy level its row has (kestrel, linnet, wren), over the 88 layers the planner counts, a pack for each matrix of each of its
    /// 13,824 experts; and the same config with either list alone counts the same. v0.36.0's packer asked the config for `num_hidden_layers` by name
    /// and stopped (`config.json: no num_hidden_layers`) where `fit` had planned the level.
    #[test]
    fn nemotron_bolt_as_downloaded_has_a_pack_plan_at_each_level() {
        use crate::weights::Layout;
        let (text, header) = recorded_release("NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16");
        assert_eq!(text.trim(), fixture("nemotron_bolt_config.json").trim(), "the header's config is the release's file");
        let raw: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(raw.get("num_hidden_layers").is_none() && raw["llm_config"].get("num_hidden_layers").is_none(), "the release does not count its layers");
        let dir = model_dir("bolt-pack", "bolt", &text);
        let mut tensors = String::from("{\"tensors\": {");
        for (i, r) in header.rows.iter().enumerate() {
            tensors += &format!("{}\"{}\": [\"{}\", {:?}]", if i == 0 { "" } else { ", " }, r.name, r.dtype, r.shape);
        }
        header_only_checkpoint(&dir, &(tensors + "}}"));
        let c = crate::runtime::config::ModelConfig::load(&dir).unwrap();
        assert_eq!((c.layers(), c.num("num_hidden_layers")), (Some(88), None));
        let experts = header.rows.iter().filter(|r| r.name.ends_with(".up_proj.weight") && r.name.contains(".mixer.experts.")).count();
        assert_eq!(experts, 13_824);
        let a = args(&["run", "nvidia/B"]);
        for layout in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let plan = crate::pack::level_plan(&dir, layout, Some(&c), None).unwrap_or_else(|e| panic!("{layout:?}: {}", e.msg)).expect("a planned save");
            let v: serde_json::Value = serde_json::from_str(&plan).unwrap();
            let puts = v["puts"].as_array().unwrap();
            let of = |m: &str| puts.iter().filter(|p| p.to_string().contains(".mixer.experts.") && p.to_string().contains(m)).count();
            assert!(of("up_proj") >= experts && of("down_proj") >= experts, "{layout:?}: {} and {} of {experts}", of("up_proj"), of("down_proj"));
            for l in [0, 87] {
                assert!(plan.contains(&format!("language_model.backbone.layers.{l}.")), "{layout:?}: layer {l}");
            }
            // (and the planner sizes the level over the same count)
            let lv = sizing::level_of(&a, "nvidia/B", "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16", layout, &c, None, None, None).unwrap();
            assert_eq!(lv.experts.unwrap().unwrap().own.len(), 88, "{layout:?}");
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        // (either list alone gives the count; neither, none)
        let mut v: serde_json::Value = serde_json::from_str(&text).unwrap();
        let types = v["llm_config"].as_object_mut().unwrap().remove("layers_block_type").unwrap();
        assert_eq!(mc(&v.to_string()).layers(), Some(88), "block_configs alone");
        let llm = v["llm_config"].as_object_mut().unwrap();
        llm.remove("block_configs");
        assert_eq!(mc(&v.to_string()).layers(), None);
        v["llm_config"]["layers_block_type"] = types;
        assert_eq!(mc(&v.to_string()).layers(), Some(88), "layers_block_type alone");
        // (the small random model CI packs and loads has the release's shape: no count either)
        #[cfg(feature = "dev")]
        {
            let puzzle = mc(crate::kcheck_nh::PUZZLE);
            assert_eq!((puzzle.layers(), puzzle.num("num_hidden_layers")), (Some(6), None));
        }
    }

    /// A level that is named is that level or a refusal: Nemotron 3.5 Bolt's release (its recorded header), `serve MODEL:LEVEL --users 1 --ctx 4096
    /// --no-draft` on a 16 GB card (15.2 GiB free) with 57, 49, 46 and 30 GiB of the computer's memory free. v0.36.0 took a lower level with `--yes`
    /// (kestrel and linnet began packing wren with 46 GiB free, penguin linnet with 49). Named: with 57 GiB each of kestrel, linnet and wren is its own
    /// level, its one step the experts in the computer's memory, which asks first at all three (they are copied in as they are read: the planner's
    /// cost of that step is the computing host's); with 46 GiB kestrel and linnet have no plan and the ladder tells wren, the first that loads; penguin
    /// names kestrel with 57 GiB and linnet with 49; with 30 GiB no level loads and none is told. With no level named, the same answers make the lower
    /// level a step that asks first.
    #[test]
    fn a_named_level_of_the_bolt_release_is_that_level_or_a_refusal() {
        let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
        let (text, table) = recorded_release(name);
        let dir = model_dir("bolt-named", name, &text);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let model = dir.to_str().unwrap();
        let c = mc(&text);
        let a = args(&["serve", model, "--users", "1", "--ctx", "4096", "--no-draft"]);
        let fam = crate::support::row(crate::support::family_in(&c, name).unwrap());
        let sh = shape_of(model, &c).unwrap();
        let on = |gib: u64, asked: &'static str, named: bool| {
            let m = Machine { ram_free: gib << 30, ..Machine::preset("rtx4080s").unwrap() };
            let (_, target, devs, reach) = sizing_inputs(&m, false).unwrap();
            let size = |l: &'static str, ctx: usize| sizing::size(&a.with(&["context", "ctx"], ctx.to_string()), model, &c, l, &devs, &target, &*reach, 1);
            ladder(&sh, &m, fam, model, asked, named, 4096, &size)
        };
        for (gib, level) in [(60, "kestrel"), (57, "linnet"), (57, "wren")] {
            let l = on(gib, level, true);
            let p = l.plan.as_ref().unwrap_or_else(|| panic!("{level} with {gib} GiB: {:?}", l.refusal));
            assert_eq!((p.level, p.context, l.lower), (level, 4096, None));
            assert_eq!(l.steps.iter().map(|s| (s.kind, s.confirm)).collect::<Vec<_>>(), vec![(StepKind::ExpertsInRam, true)], "{level}: {}", l.text());
            assert!(p.experts.as_ref().is_some_and(|k| k.copies(Some(gib << 30))), "{level}: copied, not computed");
        }
        for (gib, level, lower) in [
            (46, "kestrel", Some("wren")),
            (46, "linnet", Some("wren")),
            (57, "kestrel", Some("linnet")),
            (60, "penguin", Some("kestrel")),
            (49, "penguin", Some("wren")),
        ] {
            let l = on(gib, level, true);
            assert!(l.plan.is_none() && l.steps.is_empty() && !l.needs_confirmation(), "{level} with {gib} GiB: {l:?}");
            assert_eq!(l.lower.map(|x| x.0), lower, "{level} with {gib} GiB");
            let (r, report) = (l.refusal.as_ref().expect("the level's own refusal"), l.report());
            assert!(report.contains(&r.what) && report.contains(NAMED_HOLDS) && report.contains(&format!("name {} to run it", lower.unwrap())), "{report}");
        }
        let l = on(46, "wren", true);
        assert_eq!(l.plan.as_ref().map(|p| p.level), Some("wren"));
        for level in ["kestrel", "linnet", "wren"] {
            let l = on(30, level, true);
            assert!(l.plan.is_none() && l.lower.is_none() && l.refusal.as_ref().is_some_and(|r| r.what.contains("of the computer's memory")), "{level}: {l:?}");
        }
        // (no level named: a lower level is a step, asked about first)
        let l = on(46, "kestrel", false);
        assert_eq!(l.plan.as_ref().map(|p| p.level), Some("wren"));
        assert!(l.steps.iter().any(|s| s.kind == StepKind::LowerLevel && s.confirm) && l.needs_confirmation(), "{}", l.text());
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// `fit` says the policy the server takes for the experts the GPU does not hold, by the server's own decision (`CachePlan::copies`), and gives no
    /// speed where they are copied. Nemotron 3.5 Bolt's release (its recorded header) on the 16 GB preset, 56 GiB of memory free: at linnet and wren the
    /// memory holds the experts (42.4 and 34.7 GiB) and not the CPU's copies besides, the server copies every miss, and `fit` says so: the placement's
    /// words, a range for the share of reads the cache serves, "no estimate" for the speed with the reason, null in the JSON; v0.36.0 said "the CPU
    /// computes the rest" and ~55 and ~60 tokens a second where 21 to 40 were measured. A model whose host half fits (Nemotron 3 Super's fixture on
    /// the same preset) keeps its words and its speed: there the CPU computes.
    #[test]
    fn fit_says_copied_where_the_server_copies_and_gives_no_speed_for_it() {
        let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
        let (config, table) = recorded_release(name);
        let dir = model_dir("bolt-copied", name, &config);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let model = dir.to_str().unwrap();
        for level in ["linnet", "wren"] {
            let f = planned(&args(&["fit", &format!("{model}:{level}"), "--users", "1", "--ctx", "4096", "--no-draft", "--machine", "rtx4080s"])).unwrap();
            let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{level}: {:?}", f.refusal));
            let k = c.load.as_ref().and_then(|l| l.experts.as_ref()).expect("a cache");
            // (the server's decision at the load, on this machine's memory)
            assert!(k.copies(Some(f.machine.ram_free)) && !k.host_half_fits(Some(f.machine.ram_free), HOST_MARGIN), "{level}");
            assert!(matches!(c.placement, Some(Placement::ExpertsInRam { copied: true, .. })), "{level}: {:?}", c.placement);
            assert_eq!(c.unmodelled, Some(COPIED_UNMODELLED), "{level}");
            let t = text(&f.model, &f.shape, &f.machine, &f.plan);
            assert!(t.contains("the rest copied to the GPU as they are read") && !t.contains("the CPU computes the rest"), "{t}");
            assert!(
                t.contains("no speed estimate") && t.contains("speeds: no estimate: the experts the GPU does not hold are copied") && !t.contains("tokens/s"),
                "{t}"
            );
            // (the share of reads the cache serves: the measured range, which holds the 56% the record measured at 54 and 56 places and is under the
            // one figure v0.36.0 gave)
            let Some(Placement::ExpertsInRam { hit, .. }) = c.placement else { unreachable!() };
            let (lo, hi) = (hit.powf(HIT_MEASURED.0 / HIT_EXPONENT), hit.powf(HIT_MEASURED.1 / HIT_EXPONENT));
            assert!(lo < hi && hi < hit && t.contains(&format!("(about {:.0}% to {:.0}% of expert reads)", lo * 100.0, hi * 100.0)), "{lo} {hi} {hit}: {t}");
            let j: serde_json::Value = serde_json::from_str(&c.json(&f.model, &f.machine)).unwrap();
            assert!(j["tokens_per_second"].is_null() && j["prediction_basis"].as_str().is_some_and(|b| b.starts_with("no estimate: ")), "{j}");
            // (the ladder's step: asked first, its cost not said)
            let l = f.ladder.as_ref().expect("a ladder");
            let st = l.steps.iter().find(|s| s.kind == StepKind::ExpertsInRam).expect("the step");
            assert!(st.unpriced && st.confirm && l.text().contains("slower, by how much is not estimated until it has run here"), "{}", l.text());
            assert!(l.json()["steps"].as_array().unwrap().iter().any(|s| s["kind"] == "experts_in_ram" && s["cost_percent"].is_null()));
        }
        // (what counts as a run of such a plan: a reply kept by its watch, marked; not the made-up prompt a build before this one timed after the
        // load and kept unmarked, 63.5 tokens a second on the record's machine where the prompts made 24 to 40; and its replies are not the GPU's)
        let root = std::env::temp_dir().join(format!("glyd-plan-copied-observed-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let tagged = format!("{model}:wren");
        let f = planned(&args(&["fit", &tagged, "--users", "1", "--ctx", "4096", "--no-draft", "--machine", "rtx4080s"])).unwrap();
        let lp = f.plan.chosen.as_ref().unwrap().load.clone().unwrap();
        remember_in(&root, &tagged, &lp, lp.weights, 0);
        let w = watch_of(&root, &tagged, &lp, f.shape.clone(), f.machine.clone()).unwrap();
        assert!(w.copied && w.unmodelled);
        let predicted = speed_at(&f.shape, &f.machine, 0, &lp, 512.0 + 16.5);
        keep(&Watch { copied: false, ..watch_of(&root, &tagged, &lp, f.shape.clone(), f.machine.clone()).unwrap() }, 512, 0.5, 33, 32.0 / (predicted * 1.05));
        assert_eq!(observed_for(&root, &tagged, "wren", &lp.gpu, true), None, "the unmarked reply is no run of a plan that copies");
        assert!(observed_for(&root, &tagged, "wren", &lp.gpu, false).is_some());
        keep(&w, 1730, 1.7, 64, 63.0 / (predicted * 0.55));
        let (band, n) = observed_for(&root, &tagged, "wren", &lp.gpu, true).expect("the marked reply");
        assert!(n == 1 && band[1] > 0.5 && band[1] < 0.6, "{band:?}");
        assert_eq!(observed_on(&root, &lp.gpu).0, None, "not among the GPU's runs");
        let _ = std::fs::remove_dir_all(&root);
        // (56.1%, 56.5% and 57.9% of the reads were found at 54, 56 and 59 places of 496: inside the range `fit` gives for them, and under the one
        // figure it gave)
        for (places, measured) in [(54.0f64, 0.561), (56.0, 0.565), (59.0, 0.579)] {
            let f = places / 496.0;
            assert!(f.powf(HIT_MEASURED.0) < measured && measured < f.powf(HIT_MEASURED.1) && f.powf(HIT_EXPONENT) > measured + 0.03, "{places}");
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
        // (the CPU computes where the memory holds its copies too)
        let nh = model_dir("nh-computed", "Nemotron-H", &fixture("nemotron_h_config.json"));
        let f = planned(&args(&["fit", &format!("{}:linnet", nh.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
        if let Some(c) = f.plan.chosen.as_ref().filter(|c| matches!(c.placement, Some(Placement::ExpertsInRam { .. }))) {
            let k = c.load.as_ref().and_then(|l| l.experts.as_ref()).expect("a cache");
            let copied = k.copies(Some(f.machine.ram_free));
            assert!(matches!(c.placement, Some(Placement::ExpertsInRam { copied: x, .. }) if x == copied));
            assert_eq!(c.unmodelled.is_some(), copied);
            assert_eq!(text(&f.model, &f.shape, &f.machine, &f.plan).contains("the CPU computes the rest"), !copied);
        }
        let _ = std::fs::remove_dir_all(nh.parent().unwrap());
    }

    /// The computer's memory a plan needs free is the experts it keeps there, the server's own besides them (`host_own`, a measured allowance) and the
    /// margin kept for the system (`margin_of`: 6 GiB, a tenth of the memory in all where that is more, or `--host-margin`); `fit` prints what each
    /// level leaves. Nemotron 3.5 Bolt's release (its recorded header) on the record's machine, 60.9 GiB of memory in all (63,906,604 kB) beside a 16 GB
    /// card, `--users 1 --ctx 4096 --no-draft`: with the 56.9 GiB the idle machine had free, wren and linnet load and leave 19.5 and 11.4 GiB, and
    /// kestrel, which v0.36.0 planned as loading with 0.7 GiB to spare over a margin its own server spent, is refused in words that name its three
    /// parts and the flag; with 46 GiB free (two other containers) linnet is refused the same way and wren loads. A 128 GiB machine keeps 12.8 GiB
    /// and loads kestrel. `--host-margin 2` loads kestrel on the record's machine and `--host-margin 12` refuses linnet there; a word that is no
    /// number is refused. The allowance covers what the record's servers held at their peaks beyond their experts.
    #[test]
    fn the_host_need_is_the_experts_the_servers_own_and_the_margin() {
        let name = "NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16";
        let (config, table) = recorded_release(name);
        let dir = model_dir("bolt-margin", name, &config);
        table.write(&dir.join(crate::sizes::GGUF_TENSORS));
        let model = dir.to_str().unwrap();
        let machine = |free: f64, total: f64| {
            let file = dir.join(format!("machine-{free}-{total}.json"));
            let gpu = r#"{"name": "NVIDIA GeForce RTX 4080 SUPER", "cc": [8, 9], "total_gib": 16, "free_gib": 15.0, "driver": 13000}"#;
            std::fs::write(
                &file,
                format!(r#"{{"name": "pc", "ram_free_gib": {free}, "ram_total_gib": {total}, "cores": 32, "ram_bandwidth": 70, "gpus": [{gpu}]}}"#),
            )
            .unwrap();
            file.to_str().unwrap().to_string()
        };
        let fit = |level: &str, m: &str, more: &[&str]| {
            let tagged = format!("{model}:{level}");
            let mut words = vec!["fit", tagged.as_str(), "--users", "1", "--ctx", "4096", "--no-draft", "--machine", m];
            words.extend(more);
            planned(&args(&words))
        };
        let total = 63_906_604.0 * 1024.0 / GIB;
        let (idle, busy) = (machine(56.9, total), machine(46.0, total));
        // (the margin: a tenth of 60.9 GiB, over the 6 GiB floor; a tenth of 128; the floor on a small machine; what is asked)
        assert_eq!(margin_of(Some(63_906_604 * 1024), None), (63_906_604.0 * 1024.0 * 0.1) as u64);
        assert_eq!((margin_of(Some(128 << 30), None), margin_of(Some(32 << 30), None), margin_of(None, None)), ((128u64 << 30) / 10, HOST_MARGIN, HOST_MARGIN));
        // (and at most 16 GiB by the machine's size, 4 GiB the server's own: a 2 TiB machine, 1,794 GiB of experts; what is asked is over either)
        assert_eq!((margin_of(Some(2048 << 30), None), host_own(1794 << 30), margin_of(Some(2048 << 30), Some(64 << 30))), (16 << 30, 4 << 30, 64 << 30));
        assert_eq!((host_own(40 << 30), host_own(60 << 30), host_holds(64 << 30), host_holds(22 << 30)), (3 << 30, 4 << 30, 60 << 30, 20 << 30));
        assert_eq!((margin_of(Some(128 << 30), Some(20 << 30)), margin_of(Some(16 << 30), Some(0))), (20 << 30, 0));
        // (the allowance: over what the record's servers held at their peaks beyond their experts, 38,102 MiB at wren and 46,510 MiB at linnet)
        for (level, peak_mib, left) in [("wren", 38_102u64, "19.5 GiB"), ("linnet", 46_510, "11.4 GiB")] {
            let f = fit(level, &idle, &[]).unwrap();
            let c = f.plan.chosen.as_ref().unwrap_or_else(|| panic!("{level}: {:?}", f.refusal));
            let held = c.load.as_ref().unwrap().ram_bytes();
            let over = (peak_mib << 20) - held;
            assert!(host_own(held) >= over && host_own(held) < over + (1 << 29), "{level}: {} MiB allowed, {} MiB held", host_own(held) >> 20, over >> 20);
            assert_eq!(f.margin, margin_of(Some(f.machine.ram_total), None));
            let t = host_text(&f.plan, &f.machine, f.margin);
            assert!(
                t.starts_with(
                    "The computer's memory (60.9 GiB in all, 56.9 GiB free; 6.1 GiB kept for the system and other programs: --host-margin GIB sets it):\n"
                ),
                "{t}"
            );
            assert!(t.contains(&format!("  {level:<12} ")) && t.contains(&format!("the server's own: {left} left of 56.9 GiB free, ")), "{t}");
            assert!(c.load.as_ref().unwrap().text().contains("more there for the server's own)"), "{}", c.load.as_ref().unwrap().text());
            let (h, own, l) = host_left(c, &f.machine, f.margin).unwrap();
            assert!(h == held && own == host_own(held) && l >= f.margin && l == f.machine.ram_free - held - own);
        }
        // (kestrel: 50.1 GiB of experts, 3.5 GiB the server's own and 6.1 GiB kept: 59.6 GiB, where 56.9 are free)
        let refused = |f: Planned, level: &str| {
            assert!(f.plan.chosen.is_none() && host_text(&f.plan, &f.machine, f.margin).is_empty(), "{level} loads: {:?}", f.plan.chosen);
            let why = f.plan.options.iter().find(|o| o.level == level).and_then(|o| o.why.clone()).expect("why not");
            assert!(
                why.contains(" of experts, ")
                    && why.contains(" the server's own besides them and ")
                    && why.contains(" kept for the system, which --host-margin GIB sets)"),
                "{why}"
            );
            why
        };
        let why = refused(fit("kestrel", &idle, &[]).unwrap(), "kestrel");
        assert!(
            why.contains("it needs 59.6 GiB of the computer's memory (50.1 GiB of experts, 3.5 GiB the server's own besides them and 6.1 GiB kept")
                && why.contains("this computer has 56.9 GiB free"),
            "{why}"
        );
        let why = refused(fit("linnet", &busy, &[]).unwrap(), "linnet");
        assert!(why.contains(" of the computer's memory (42.4 GiB of experts, 3.1 GiB the server's own") && why.contains("has 46.0 GiB free"), "{why}");
        assert!(fit("wren", &busy, &[]).unwrap().plan.chosen.is_some());
        // (128 GiB in all, 120 free: 12.8 GiB kept, and kestrel loads)
        let f = fit("kestrel", &machine(120.0, 128.0), &[]).unwrap();
        assert!(f.plan.chosen.is_some() && f.margin == (128u64 << 30) / 10);
        assert!(host_text(&f.plan, &f.machine, f.margin).contains("(128.0 GiB in all, 120.0 GiB free; 12.8 GiB kept for the system"));
        // (the flag: 2 GiB kept loads kestrel on the record's machine; 12 GiB kept refuses linnet; and it is the thread's own while the plan is made)
        let f = fit("kestrel", &idle, &["--host-margin", "2"]).unwrap();
        assert!(f.plan.chosen.is_some() && f.margin == 2 << 30 && host_margin() == HOST_MARGIN);
        let why = refused(fit("linnet", &idle, &["--host-margin", "12"]).unwrap(), "linnet");
        assert!(why.contains("(42.4 GiB of experts") && why.contains("12.0 GiB kept for the system"), "{why}");
        let e = fit("linnet", &idle, &["--host-margin", "lots"]).map(|_| ()).unwrap_err();
        assert!(e.what.contains("--host-margin lots: not a number of GiB") && e.fix.contains("--host-margin 12"), "{e}");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// A snapshot of the planner's own plans (tests/fixtures/plans_p2a.json): each family's fixture, on every preset, at every level this build has, alone and
    /// with --users 4, --context 8192 and 131072; the plan `run` loads, or its refusal in its words. It holds the planner to what it made when the file was last
    /// written, so a change in a plan is seen; it does not compare the planner with any other (the file began as the plans of the per-path planners this one
    /// replaced, and has been written anew since where a plan was meant to change). The recent set (2026-11-25): the plain dense kind at two shapes (36 and 64
    /// layers) and one dense architecture the engine does not run, Qwen3.5 at 0.8B and 9B, Qwen3.8-27B, gemma-4-12B, GLM-5.3-Flash and Qwen3.8-Flash-Next;
    /// and (2026-11-26) the releases larger than one machine, from their recorded headers: GLM-5.3, Qwen3.8-2.4T-A95B, Kimi-K3.1-Pro and DeepSeek-V4.1-Flash;
    /// and (2026-12-02) two whose releases stack their experts a layer, whose lossy levels are saves of them a pack an expert: granite-swash-3b-a600m and
    /// Intern-S2-Mobius (its banks), from their recorded headers (Intern-S2-Mobius's table of tensors too, its penguin the dynamic route's); and (2026-12-07)
    /// DeepSeek-V4's DSpark releases, DeepSeek-V4-Flash-DSpark and DeepSeek-V4-Pro-DSpark, the model with its drafter, from their recorded headers.
    /// `GLYD_WRITE_P2A=1` writes the file anew (only where a change in a plan is meant, and the diff of the file is then read).
    #[test]
    fn the_plans_are_the_recorded_ones() {
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let unknown = r#"{"architectures": ["DenseForCausalLM"], "model_type": "dense", "hidden_size": 4096, "num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8}"#;
        let configs = [
            ("dense-64l", with_rope(DENSE_64L)),
            ("dense-36l", DENSE_36L.to_string()),
            ("Qwen3.5-0.8B", json::to_compact(q35.get("Qwen/Qwen3.5-0.8B").unwrap())),
            ("Qwen3.5-9B", json::to_compact(q35.get("Qwen/Qwen3.5-9B").unwrap())),
            ("Qwen3.8-27B", json::to_compact(q35.get("Qwen/Qwen3.8-27B").unwrap())),
            ("gemma-4-12B", fixture("gemma4_12b_config.json")),
            ("GLM-5.3-Flash", fixture("glm5_next_config.json")),
            ("Qwen3.8-Flash-Next", fixture("qwen4x_config.json")),
            ("dense-unknown", unknown.to_string()),
            ("GLM-5.3", fixture("glm_moe_dsa_config.json")),
            ("Qwen3.8-2.4T-A95B", recorded_release("Qwen3.8-2.4T-A95B").0),
            ("Kimi-K3.1-Pro", recorded_release("Kimi-K3.1-Pro").0),
            ("DeepSeek-V4.1-Flash-1017", recorded_release("DeepSeek-V4.1-Flash-1017").0),
            ("granite-swash-3b-a600m", recorded_release("granite-swash-3b-a600m").0),
            ("Intern-S2-Mobius", recorded_release("Intern-S2-Mobius").0),
            ("DeepSeek-V4-Flash-DSpark", recorded_release("DeepSeek-V4-Flash-DSpark").0),
            ("DeepSeek-V4-Pro-DSpark", recorded_release("DeepSeek-V4-Pro-DSpark").0),
        ];
        let mut got = serde_json::Map::new();
        for (name, text) in &configs {
            let dir = model_dir("p2a", name, text);
            if let Some(t) = released_tensors(name) {
                header_only_checkpoint(&dir, &t);
            }
            // (Qwen3.8-Flash-Next's hummingbird level is its codes pack's beside its weights: the release's precise-v2)
            if *name == "Qwen3.8-Flash-Next" {
                release_pack(&dir.join("pack"), "precise-v2");
            }
            // (the Qwen3.5 layout's penguin is the dynamic route's, planned from the files' headers: the released tensors of each)
            if let Some(t) = qwen35_tensors(name) {
                header_only_checkpoint(&dir, &t);
            }
            // (the releases larger than any one machine's disk, GLM-5.3, Qwen3.8-2.4T-A95B, Kimi-K3.1-Pro, DeepSeek-V4.1-Flash and the DSpark releases: their
            // tensors from their headers in a planning directory's table of its own (`sizes::GGUF_TENSORS`), no file of their bytes)
            match *name {
                "GLM-5.3" => glm53_table().write(&dir.join(crate::sizes::GGUF_TENSORS)),
                "Qwen3.8-2.4T-A95B"
                | "Kimi-K3.1-Pro"
                | "DeepSeek-V4.1-Flash-1017"
                | "Intern-S2-Mobius"
                | "DeepSeek-V4-Flash-DSpark"
                | "DeepSeek-V4-Pro-DSpark" => recorded_release(name).1.write(&dir.join(crate::sizes::GGUF_TENSORS)),
                _ => {}
            }
            let model = dir.to_str().unwrap();
            let base = dir.parent().unwrap().to_str().unwrap().to_string();
            let variants: Vec<Vec<&str>> = vec![vec![], vec!["--users", "4"], vec!["--context", "8192"], vec!["--context", "131072"]];
            // (a release larger than one machine on the machines that bound it, alone and served to 4: its table of hundreds of thousands of tensors is read at
            // every plan)
            let big = matches!(
                *name,
                "GLM-5.3" | "Qwen3.8-2.4T-A95B" | "Kimi-K3.1-Pro" | "DeepSeek-V4.1-Flash-1017" | "DeepSeek-V4-Flash-DSpark" | "DeepSeek-V4-Pro-DSpark"
            );
            let variants: Vec<Vec<&str>> = if big { variants.into_iter().take(2).collect() } else { variants };
            for preset in Machine::PRESETS.into_iter().filter(|p| !big || ["rtx4080s", "l4", "h100", "8xh100"].contains(p)) {
                let nvidia = Machine::preset(preset).unwrap().devices.iter().all(|d| d.vendor == Vendor::Nvidia);
                for level in crate::levels::names_now() {
                    for v in variants.iter().filter(|v| v.is_empty() || nvidia) {
                        let tag = format!("{model}:{level}");
                        let mut words = vec!["fit", tag.as_str(), "--machine", preset];
                        words.extend(v.iter().copied());
                        let said = match planned(&args(&words)) {
                            Ok(f) => match (f.refusal, f.plan.chosen.and_then(|c| c.load)) {
                                (Some(r), _) => serde_json::json!({"refusal": [r.what, r.fix, r.code]}),
                                (None, Some(lp)) => serde_json::from_str(&lp.json(name)).unwrap(),
                                (None, None) => serde_json::json!({"estimate": true}),
                            },
                            Err(r) => serde_json::json!({"refusal": [r.what, r.fix, r.code]}),
                        };
                        // (the run's folder as the JSON text quotes it, a Windows path's backslashes escaped, and the separator after it '/' on every system)
                        let quoted = |s: &str| serde_json::to_string(s).unwrap().trim_matches('"').to_string();
                        let text = said.to_string().replace(&quoted(&format!("{base}{}", std::path::MAIN_SEPARATOR)), "DIR/").replace(&quoted(&base), "DIR");
                        let said: serde_json::Value = serde_json::from_str(&text).unwrap();
                        got.insert(format!("{name} {preset} {level} {}", v.join(" ")).trim_end().to_string(), said);
                    }
                }
            }
        }
        let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/plans_p2a.json");
        if std::env::var_os("GLYD_WRITE_P2A").is_some() {
            // (the file is a build's with CUDA 13's kernels alone: one with CUDA 12's runs on more drivers, below)
            if crate::machine::KERNELS12 {
                panic!("write the file on a build with CUDA 13's kernels alone");
            }
            // (a case a line)
            let lines: Vec<String> = got.iter().map(|(k, v)| format!("{}: {v}", serde_json::Value::from(k.as_str()))).collect();
            std::fs::write(&file, format!("{{\n{}\n}}\n", lines.join(",\n"))).unwrap();
            return;
        }
        let want: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        assert_eq!(got.len(), want.len(), "the cases recorded");
        let plans = want.values().filter(|v| v.get("schema").is_some()).count();
        assert!(plans > 300, "{plans} plans recorded");
        // (the file holds a build with CUDA 13's kernels alone. A build that carries CUDA 12's too runs on a preset whose driver is below CUDA 13 and at
        // least this build's floor (the laptop preset's 12.7): there the file's refusal of that driver is this build's plan of the case, which is held
        // only to not refusing the driver)
        let driver_refusal = |v: &serde_json::Value| v["refusal"][0].as_str().is_some_and(|w| w.starts_with("the driver supports CUDA"));
        let admitted = |k: &str| {
            let preset = k.split(' ').nth(1).and_then(Machine::preset);
            preset.is_some_and(|m| {
                m.devices
                    .iter()
                    .filter(|d| d.vendor == Vendor::Nvidia)
                    .all(|d| d.driver < crate::machine::DRIVER_MIN && d.driver >= crate::machine::driver_min(d.cc))
            })
        };
        let mut planned_here = 0;
        for (k, w) in &want {
            if driver_refusal(w) && admitted(k) {
                planned_here += 1;
                assert!(got.get(k).is_some_and(|g| !driver_refusal(g)), "{k}: this build runs on the driver the file's build refused: {:?}", got.get(k));
                continue;
            }
            assert_eq!(got.get(k), Some(w), "{k}");
        }
        assert!(crate::machine::KERNELS12 || planned_here == 0, "{planned_here} cases of drivers this build refuses were not compared");
    }

    /// #194: one placement over a machine of several GPUs and its memory. Made-up machines (two 16 GB GeForce cards, two of 24 GB, four L4s, all three with no
    /// peer access as their class has none; eight H100s, the preset; two H100s whose file says they have no peer access) and releases of the dense kinds and of
    /// experts, from their recorded headers: a model one GPU holds is on one GPU, the others holding nothing; a larger one is cut into stages by the GPUs'
    /// memory, each stage within its GPU's room, the stages' bytes the plan's; every layer across the GPUs only where they reach each other directly and no one
    /// GPU holds the model; the experts the GPUs do not hold in the computer's memory. `fit` prints each GPU's part, and its JSON has them.
    #[test]
    fn a_machine_of_several_gpus_is_one_placement() {
        let dir = std::env::temp_dir().join(format!("glyd-plan-placement-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let machine = |name: &str, gpu: &str, cc: [u32; 2], gib: u32, n: usize, ram: u32, peer: Option<bool>| -> String {
            let gpus: Vec<serde_json::Value> = (0..n).map(|_| serde_json::json!({"name": gpu, "cc": cc, "total_gib": gib})).collect();
            let mut v = serde_json::json!({"name": name, "ram_free_gib": ram, "ram_bandwidth": 60, "cores": 16, "gpus": gpus});
            if let Some(p) = peer {
                v["peer"] = p.into();
            }
            let f = dir.join(format!("{name}.json"));
            std::fs::write(&f, v.to_string()).unwrap();
            f.to_str().unwrap().to_string()
        };
        let geforce16 = machine("2x4080s", "NVIDIA GeForce RTX 4080 SUPER", [8, 9], 16, 2, 192, None);
        let geforce24 = machine("2x4090", "NVIDIA GeForce RTX 4090", [8, 9], 24, 2, 120, None);
        let l4 = machine("4xl4", "NVIDIA L4", [8, 9], 24, 4, 180, None);
        let h100_apart = machine("2xh100-apart", "NVIDIA H100 80GB HBM3", [9, 0], 80, 2, 400, Some(false));
        // (the class's word where a file does not say, the file's where it does; a machine read back as it is written; the presets by their class)
        for f in [&geforce16, &geforce24, &l4, &h100_apart] {
            let m = Machine::from_json(&std::fs::read_to_string(f).unwrap()).unwrap();
            assert!(!m.peer && !Machine::from_json(&m.json().to_string()).unwrap().peer, "{f}");
        }
        assert!(Machine::preset("8xh100").unwrap().peer && !Machine::preset("2x3090").unwrap().peer);
        // (the releases: the Qwen3.5 layout's dense 9B and 27B by their tensors, GLM-5.3-Flash's experts by theirs, DeepSeek-V4-Flash's and Kimi-K3.1-Pro's
        // experts by their recorded headers)
        let q35 = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let model = |name: &str| -> String {
            let text = match name {
                "Qwen3.5-9B" | "Qwen3.8-27B" => json::to_compact(q35.get(&format!("Qwen/{name}")).unwrap()),
                "GLM-5.3-Flash" => fixture("glm5_next_config.json"),
                _ => recorded_release(name).0,
            };
            let d = model_dir("placement", name, &text);
            match name {
                "Qwen3.5-9B" | "Qwen3.8-27B" => header_only_checkpoint(&d, &qwen35_tensors(name).unwrap()),
                "GLM-5.3-Flash" => header_only_checkpoint(&d, &released_tensors(name).unwrap()),
                _ => recorded_release(name).1.write(&d.join(crate::sizes::GGUF_TENSORS)),
            }
            d.to_str().unwrap().to_string()
        };
        let plan = |model: &str, machine: &str| -> (LoadPlan, Vec<GpuPart>, String, Machine) {
            let f = planned(&args(&["fit", &format!("{model}:penguin"), "--machine", machine])).unwrap();
            let c = f.plan.chosen.clone().unwrap_or_else(|| panic!("{model} on {machine}: {:?}", f.refusal));
            let lp = c.load.clone().expect("the loader's plan");
            let parts = placement_of(&lp, c.placement.as_ref(), &f.machine, f.shape.layers);
            let text = placement_text(Some(&c), &f.machine, f.shape.layers);
            println!("{} on {}:\n{}{text}", crate::cli::short_name(model), f.machine.name, lp.text());
            (lp, parts, text, f.machine)
        };
        let whole_on_one = |parts: &[GpuPart]| {
            parts.iter().filter(|p| p.holds == Holds::Whole).count() == 1 && parts.iter().all(|p| matches!(p.holds, Holds::Whole | Holds::Nothing))
        };
        // (each stage within its GPU's room, and the stages' bytes the plan's: its GPUs' weights and the sequence's bytes)
        let stages_fit = |lp: &LoadPlan, m: &Machine| {
            let sp = lp.spread.as_ref().unwrap();
            assert_eq!(sp.stage_bytes.len(), sp.devices.len());
            for (k, &d) in sp.devices.iter().enumerate() {
                assert!(sp.stage_bytes[k] <= dynamic_room_of(m.devices[d as usize].free), "stage {k} on GPU {d}: {} bytes", sp.stage_bytes[k]);
            }
            assert_eq!(sp.stage_bytes.iter().sum::<u64>(), sp.gpu_bytes + lp.kv);
        };
        let q9 = model("Qwen3.5-9B");
        // (12 GiB of weights at penguin and the engine's work beside them: one 24 GB card holds it, the other nothing; on two 16 GB cards it is cut, both stages
        // within their room, handed over through the computer's memory, the embedding with the first stage and the head with the last)
        let (_, parts, text, _) = plan(&q9, &geforce24);
        assert!(whole_on_one(&parts) && text.contains(": nothing\n") && text.contains("they do not reach each other directly"), "{text}");
        let (lp, parts, text, m) = plan(&q9, &geforce16);
        let sp = lp.spread.clone().unwrap();
        assert!(!sp.across && sp.cuts.len() == 1 && sp.devices == vec![0, 1], "{sp:?}");
        stages_fit(&lp, &m);
        assert!(
            matches!(&parts[0].holds, Holds::Stages { embedding: true, head: false, .. })
                && matches!(&parts[1].holds, Holds::Stages { embedding: false, head: true, .. })
        );
        let cut = sp.cuts[0];
        assert!(
            text.contains("  GPU 0 (NVIDIA GeForce RTX 4080 SUPER, ")
                && text.contains(&format!("layers 0-{}, the embedding: ", cut - 1))
                && text.contains(&format!(": layers {cut}-"))
                && text.contains(", the head: ")
                && text.contains("through the computer's memory"),
            "{text}"
        );
        let q27 = model("Qwen3.8-27B");
        // (about 54 GB: four L4s cut it into stages by their memory; eight H100s hold it on one)
        let (lp, parts, _, m) = plan(&q27, &l4);
        let sp = lp.spread.clone().unwrap();
        assert!(
            !sp.across
                && sp.devices.len() >= 3
                && sp.devices.windows(2).all(|w| w[0] < w[1])
                && parts.iter().filter(|p| matches!(p.holds, Holds::Stages { .. })).count() == sp.devices.len(),
            "{sp:?}"
        );
        stages_fit(&lp, &m);
        let (_, parts, _, _) = plan(&q27, "8xh100");
        assert!(whole_on_one(&parts) && parts.iter().filter(|p| p.holds == Holds::Nothing).count() == 7);
        // (GLM-5.3-Flash's experts, about 12 GB: on one 24 GB card)
        let (_, parts, _, _) = plan(&model("GLM-5.3-Flash"), &geforce24);
        assert!(whole_on_one(&parts));
        // (DeepSeek-V4-Flash, no one H100 holds it: every layer across the eight, which reach each other; across two that do not, never across; on two
        // 16 GB GeForce cards (192 GiB of memory beside them) its experts in the computer's memory)
        let v4 = model("DeepSeek-V4-Flash-0731");
        let (lp, parts, text, _) = plan(&v4, "8xh100");
        assert!(lp.spread.as_ref().unwrap().across && parts.iter().all(|p| p.holds == Holds::Slice { n: 8 }), "{text}");
        assert!(text.contains("a slice of every layer (1/8 of the rows") && text.contains("over their direct links"), "{text}");
        let (lp, _, text, _) = plan(&v4, &h100_apart);
        assert!(!lp.spread.as_ref().unwrap().across, "{text}");
        let (lp, _, text, _) = plan(&v4, &geforce16);
        assert!(
            !lp.spread.as_ref().unwrap().across && lp.ram_bytes() > 0 && text.contains("  the computer's memory: ") && text.contains(" of experts"),
            "{text}"
        );
        // (Kimi-K3.1-Pro on eight H100s: every layer across them, its experts in the computer's memory; `fit` prints the parts once, its JSON each GPU's, with
        // the computer's memory and the margin kept for the system)
        let kimi = model("Kimi-K3.1-Pro");
        let (lp, _, _, _) = plan(&kimi, "8xh100");
        assert!(lp.spread.as_ref().unwrap().across && lp.ram_bytes() > 0);
        let r = fit_report(&args(&["fit", &format!("{kimi}:penguin"), "--machine", "8xh100"])).unwrap();
        assert!(
            r.text.matches("Placement on 8 of the 8 GPUs (they reach each other directly):\n").count() == 1 && r.text.contains("kept for the system"),
            "{}",
            r.text
        );
        let gpus = r.json["placement_gpus"]["devices"].as_array().unwrap();
        assert!(r.json["placement_gpus"]["peer"] == true && gpus.len() == 8 && gpus.iter().all(|g| g["holds"] == "slice" && g["bytes"].as_u64().is_some()));
        // (and nothing of it on a machine of one GPU)
        let r = fit_report(&args(&["fit", &format!("{q9}:penguin"), "--machine", "rtx4090"])).unwrap();
        assert!(!r.text.contains("Placement on") && r.json.get("placement_gpus").is_none());
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_dir_all(model_dir("placement", "x", "{}").parent().unwrap());
    }

    /// A machine one does not have says itself whether it has cuBLAS, so its plan never turns on the computer that plans it: every preset says it has none (the
    /// engine never ships cuBLAS; a computer has it where NVIDIA's toolkit is installed), a described machine says so where its JSON does, and this computer's GPU
    /// leaves it to its loader. A preset off Ampere, Ada and Hopper (DGX Spark's GB10) takes the decoded product and its larger chunk only where it says it has cuBLAS.
    #[test]
    fn a_machine_one_does_not_have_says_whether_it_has_cublas() {
        for name in Machine::PRESETS {
            let m = Machine::preset(name).unwrap();
            assert!(m.devices.iter().all(|d| d.cublas == Some(false) && Target::of(d, 0, None).cublas == Some(false)), "{name}");
        }
        let spark = Machine::preset("dgx-spark").unwrap().devices[0].cc;
        assert!(!sizing::dense_product(spark, Some(false)) && sizing::dense_product(spark, Some(true)));
        let said = r#"{"name": "x", "gpus": [{"name": "NVIDIA GB10", "cc": [12, 1], "total_gib": 119, "cublas": true}, {"name": "NVIDIA GB10", "cc": [12, 1], "total_gib": 119}]}"#;
        let m = Machine::from_json(said).unwrap();
        assert_eq!(m.devices.iter().map(|d| d.cublas).collect::<Vec<_>>(), vec![Some(true), Some(false)]);
        assert_eq!(Device::listed("NVIDIA GB10".into(), Vendor::Nvidia, (12, 1), 1, 1, 13000).cublas, None);
    }

    /// `fit` prints the ladder: Gemma 4 12B lossless does not fit a 16 GB card, kestrel does. With no level named the ladder is from the level the planner
    /// chose, kestrel, the one `run` takes without asking (it printed a lower level as a step that asks first, which `run` never asked about); with
    /// penguin named there is no step to another level, and the ladder says where it loads; as JSON too.
    #[test]
    fn fit_shows_every_step_and_the_json_has_them() {
        let dir = model_dir("ladderfit", "gemma-4-12B", &fixture("gemma4_12b_config.json"));
        let f = planned(&args(&["fit", &format!("{}:penguin", dir.to_str().unwrap()), "--machine", "rtx4080s"])).unwrap();
        let l = f.ladder.as_ref().expect("a ladder");
        assert!(l.named && l.plan.is_none() && l.steps.is_empty() && l.lower.is_some_and(|x| x.0 != "penguin"), "{l:?}");
        let report = l.report();
        assert!(report.starts_with("The ladder, from penguin at ") && report.contains(": no step loads it (") && report.contains(NAMED_HOLDS), "{report}");
        assert_eq!((l.json()["loads"].as_bool(), l.json()["named"].as_bool(), l.json()["lower"].as_str()), (Some(false), Some(true), l.lower.map(|x| x.0)));
        let f = planned(&args(&["fit", dir.to_str().unwrap(), "--machine", "rtx4080s"])).unwrap();
        let l = f.ladder.as_ref().expect("a ladder");
        assert_eq!((l.asked, l.named, f.plan.chosen.as_ref().map(|c| c.level)), ("kestrel", false, Some("kestrel")));
        assert!(l.plan.as_ref().is_some_and(|p| p.level == "kestrel") && l.steps.iter().all(|s| s.kind != StepKind::LowerLevel), "{:?}", l.steps);
        assert!(!l.report().contains("asks first") && !l.needs_confirmation(), "{}", l.report());
        let v = l.json();
        assert_eq!(
            (v["asked"].as_str(), v["loads"].as_bool(), v["needs_confirmation"].as_bool(), v["named"].as_bool()),
            (Some("kestrel"), Some(true), Some(false), Some(false))
        );
        // (and the line that says the level is lossy, as `run` says it: `cli::degrade_gate`)
        let words = unnamed_words("gemma-4-12B", "google/gemma-4-12B-it", "kestrel", &["penguin: too large".to_string()]).unwrap();
        assert_eq!(
            words,
            "No level was named: gemma-4-12B runs at the kestrel level, which is lossy (about 6.5 bits a weight, not the release's weights bit for bit): the first \
             of its levels that loads on this machine (penguin: too large). Name a level to hold it: google/gemma-4-12B-it:kestrel"
        );
        assert!(unnamed_words("m", "m", "hummingbird", &[]).unwrap().contains(
            "which is lossy (its experts at 2-3 bits, not the release's weights bit for bit): the first of its levels that loads on this machine. Name"
        ));
        assert_eq!(unnamed_words("m", "m", "penguin", &[]), None);
        // (a model that loads as asked has nothing to say)
        let ok = planned(&args(&["fit", &format!("{}:kestrel", dir.to_str().unwrap()), "--machine", "rtx4090"])).unwrap();
        assert!(ok.ladder.as_ref().is_some_and(Ladder::is_as_asked) && ok.ladder.unwrap().report().is_empty());
    }

    /// The guide's calculator says what `fit` says (src/calculator.rs: `fit`'s functions, built for WebAssembly there). For recorded releases of the families
    /// the catalog lists, on presets from a laptop's GPU to eight H100s, Apple's and AMD's, and on a preset changed, alone, served to 4 users, at a long
    /// context and at a level named, its answer (the release given by its files, `Given`) is `fit --json`'s and `fit`'s text and refusal of the release's
    /// planning directory (its config.json and its tensors' table: what `the_plans_are_the_recorded_ones` plans), the model's name aside.
    /// `GLYD_FITCALC_WRITE=FILE` writes the requests and the answers, with the answers of a wider set (every preset, alone, served to 4, at a long context and
    /// at each level, for the dense releases; every preset for a mixture of experts), which scripts/fitcalc_check.mjs asks of the WebAssembly build and
    /// compares.
    #[test]
    fn the_calculator_says_what_fit_says() {
        let changed = serde_json::json!({"preset": "rtx4080s", "gpus": 2, "gpu_gib": 24, "ram_free_gib": 100});
        let cases: Vec<(&str, serde_json::Value, serde_json::Value)> = vec![
            ("gemma-4-12B-it", "rtx4060-laptop".into(), serde_json::json!({})),
            ("gemma-4-12B-it", "rtx4080s".into(), serde_json::json!({})),
            ("gemma-4-12B-it", "rtx4080s".into(), serde_json::json!({"level": "penguin"})),
            ("gemma-4-12B-it", "rtx4090".into(), serde_json::json!({"users": 4})),
            ("gemma-4-12B-it", "rtx4090".into(), serde_json::json!({"context": 131072})),
            ("gemma-4-12B-it", "m4max-64g".into(), serde_json::json!({})),
            ("gemma-4-12B-it", "rx7900xtx".into(), serde_json::json!({})),
            ("gemma-4-12B-it", changed.clone(), serde_json::json!({})),
            ("Qwen3.8-27B", "rtx4080s".into(), serde_json::json!({})),
            ("Qwen3.8-27B", "2x3090".into(), serde_json::json!({})),
            ("Qwen3.8-27B", "h100".into(), serde_json::json!({"users": 4})),
            ("DeepSeek-V4-Flash-0731", "rtx4090".into(), serde_json::json!({})),
            ("DeepSeek-V4-Flash-0731", changed, serde_json::json!({})),
            ("DeepSeek-V4-Flash-0731", "h100".into(), serde_json::json!({})),
            ("Kimi-K3", "dgx-spark".into(), serde_json::json!({})),
        ];
        let mut written = Vec::new();
        for (name, machine, extra) in cases {
            let record: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{name}.json"))).unwrap();
            let repo = record["repo"].as_str().unwrap().to_string();
            let mut request = serde_json::json!({"model": repo, "record": record, "machine": machine});
            for (k, v) in extra.as_object().unwrap() {
                request[k] = v.clone();
            }
            let answer: serde_json::Value = serde_json::from_str(&crate::calculator::answer(&request.to_string())).unwrap();
            // (the same release as a planning directory: its config.json and its tensors' table, and a changed machine as the file the answer gives)
            let dir = model_dir("fitcalc", name, record["config"].as_str().unwrap());
            recorded_release(name).1.write(&dir.join(crate::sizes::GGUF_TENSORS));
            let machine = match request["machine"].as_str() {
                Some(preset) => preset.to_string(),
                None => {
                    let file = dir.parent().unwrap().join(format!("machine-{name}.json"));
                    std::fs::write(&file, answer["machine_file"].to_string()).unwrap();
                    file.to_str().unwrap().to_string()
                }
            };
            let model = match extra["level"].as_str() {
                Some(l) => format!("{}:{l}", dir.to_str().unwrap()),
                None => dir.to_str().unwrap().to_string(),
            };
            let mut words = vec!["fit".to_string(), model, "--machine".to_string(), machine];
            for k in ["context", "users"] {
                if let Some(n) = extra[k].as_u64() {
                    words.extend([format!("--{k}"), n.to_string()]);
                }
            }
            let case = format!("{name} {} {extra}", request["machine"]);
            let here = dir.to_str().unwrap();
            let named = |t: &str| t.replace(&serde_json::to_string(here).unwrap().trim_matches('"').to_string(), &repo).replace(here, &repo);
            match fit_report(&crate::args::Args::from(words)) {
                Ok(f) => {
                    let json: serde_json::Value = serde_json::from_str(&named(&f.json.to_string())).unwrap();
                    assert_eq!(answer["json"], json, "{case}: the JSON");
                    assert_eq!(answer["text"].as_str(), Some(named(&f.text).as_str()), "{case}: the text");
                    let code = f.refusal.as_ref().map_or(0, |r| r.code);
                    let refusal = f.refusal.map(|r| serde_json::json!({"what": named(&r.what), "fix": named(&r.fix)}));
                    assert_eq!((answer["code"].as_i64(), &answer["refusal"]), (Some(code as i64), &refusal.unwrap_or_default()), "{case}: the refusal");
                }
                Err(r) => {
                    assert_eq!((answer["code"].as_i64(), answer["refusal"]["what"].as_str()), (Some(r.code as i64), Some(named(&r.what).as_str())), "{case}")
                }
            }
            assert!(answer["json"]["schema"] == SCHEMA || answer["code"] != 0, "{case}: {answer}");
            written.push(serde_json::json!({"request": request, "answer": answer}));
        }
        if let Some(file) = std::env::var_os("GLYD_FITCALC_WRITE") {
            let mut variants = vec![serde_json::json!({}), serde_json::json!({"users": 4}), serde_json::json!({"context": 131072})];
            variants.extend(crate::levels::names_now().into_iter().map(|l| serde_json::json!({"level": l})));
            for (name, variants) in [("gemma-4-12B-it", &variants[..]), ("Qwen3.8-27B", &variants[..]), ("DeepSeek-V4-Flash-0731", &variants[..2])] {
                let record: serde_json::Value = serde_json::from_str(&fixture(&format!("headers/{name}.json"))).unwrap();
                for preset in Machine::PRESETS {
                    for v in variants {
                        let mut request = serde_json::json!({"model": record["repo"], "record": record, "machine": preset});
                        for (k, x) in v.as_object().unwrap() {
                            request[k] = x.clone();
                        }
                        let answer: serde_json::Value = serde_json::from_str(&crate::calculator::answer(&request.to_string())).unwrap();
                        written.push(serde_json::json!({"request": request, "answer": answer}));
                    }
                }
            }
            std::fs::write(file, serde_json::Value::Array(written).to_string()).unwrap();
        }
        let _ = std::fs::remove_dir_all(model_dir("fitcalc", "x", "{}").parent().unwrap());
    }

    /// `glyd-engine intake` says what `fit` says of a release at each level (`release_levels`, `fit`'s own functions: src/intake.rs prints it), and never
    /// more. For every recorded header: the levels intake lists are the ones `fit` lists, in its order; a level intake says runs, `fit` plans on a machine
    /// that holds any release (one GPU of 4 PiB, the computer's memory as much); a level it refuses, `fit` refuses in the same words there and on an H100
    /// (where a level that runs may be refused for its memory alone). Intake read the support row's levels before, and said more than `fit` of twelve
    /// releases: Ergo-mxfp8 ran at the four levels `fit` refused in the lowering's words; Ergo-bf16, Granite Swash 3B-A600M, Inkling and Inkling-Small at
    /// the three lossy levels the packer did not save; Intern-S2-Mobius and Inkling 2 Small MXFP8 at levels the executor did not run; Nemotron 3.5
    /// Lightning at a hummingbird its experts' width does not take; DeepSeek-V4's and Kimi-K3's releases at a hummingbird `fit` takes as their penguin.
    /// Since the packer saves experts stacked a layer and the loaders decode MXFP8 stacks, both say each of those releases runs at every level of its row.
    #[test]
    #[cfg(feature = "dev")]
    fn intake_says_what_fit_says() {
        let headers = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
        let mut names: Vec<String> =
            std::fs::read_dir(&headers).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().trim_end_matches(".json").to_string()).collect();
        names.sort();
        let any = {
            let mut d = gpu("NVIDIA H100 80GB HBM3", Vendor::Nvidia, (9, 0), 80.0, 79.0, 13000);
            (d.total, d.free) = (1 << 52, 1 << 52);
            Machine {
                name: "any release".into(),
                devices: vec![d],
                ram_free: 1 << 52,
                ram_total: 0,
                ram_bandwidth: 300.0,
                cores: 64,
                arch: "x86_64".into(),
                peer: true,
            }
        };
        let h100 = Machine::preset("h100").unwrap();
        let mut refused = Vec::new();
        let mut parent = None;
        for name in &names {
            let (text, header) = recorded_release(name);
            let dir = model_dir("intake-fit", name, &text);
            header.write(&dir.join(crate::sizes::GGUF_TENSORS));
            parent = dir.parent().map(std::path::Path::to_path_buf);
            let model = dir.to_str().unwrap();
            let r = crate::intake::inspect(model, &text, &header).unwrap();
            let Some(Ok((row, levels))) = &r.runs else { panic!("{name}: {:?} {:?}", r.refusal, r.runs) };
            let c = mc(&text);
            let fam = crate::support::row_named(row).unwrap();
            let sh = shape_of(model, &c).unwrap();
            let a = args(&["fit", model]);
            let said: Vec<(&str, Option<&str>)> = levels.iter().map(|(l, no)| (l.as_str(), no.as_deref())).collect();
            let on_any = exact_options(&a, model, &c, None, fam, &sh, &any, 1, false, 1024.0).unwrap().0;
            assert_eq!(said, on_any.iter().map(|o| (o.level, o.why.as_deref())).collect::<Vec<_>>(), "{name}: intake, then fit where a machine holds it");
            // (each level refused, on a machine of today: the plan `fit` prints of that level is its refusal, in the same words)
            let (_, target, devs, reach) = sizing_inputs(&h100, false).unwrap();
            for o in on_any.iter().filter(|o| o.why.is_some()) {
                let on_h100 = sizing::size(&a, model, &c, o.level, &devs, &target, &*reach, 1).map(|_| ()).unwrap_err().what;
                assert_eq!(Some(on_h100.as_str()), o.why.as_deref(), "{name} at {}: fit on an H100", o.level);
                refused.push(format!("{name} {}", o.level));
            }
        }
        if let Some(p) = parent {
            let _ = std::fs::remove_dir_all(p);
        }
        // (the releases whose experts are stacked a layer run at every level of their rows: the lossy ones saves of their experts a pack an expert, the
        // MXFP8 ones' stacks decoded as they are read)
        let lossy = ["kestrel", "linnet", "wren"];
        let stacked = ["Ergo-bf16", "Ergo-mxfp8", "granite-swash-3b-a600m", "Inkling", "Inkling-Small", "Intern-S2-Mobius"];
        let run: Vec<String> = stacked.iter().flat_map(|n| lossy.iter().map(move |l| format!("{n} {l}"))).chain(["Ergo-mxfp8 penguin".into()]).collect();
        let run: Vec<String> = run.into_iter().chain(["Inkling-2-Small-MXFP8 penguin".to_string()]).collect();
        for want in &run {
            assert!(!refused.contains(want), "{want}: {refused:?}");
        }
        // (and what is still refused is said so: Nemotron 3.5 Lightning at a hummingbird its experts' width does not take)
        assert!(refused.iter().any(|r| r == "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 hummingbird"), "{refused:?}");
    }
}
