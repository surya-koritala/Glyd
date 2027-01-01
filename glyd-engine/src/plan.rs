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
    /// Its processors (NVIDIA's multiprocessors); 0 where they are not known.
    pub sms: i32,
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
    /// The free memory of the computer this GPU is in, where a described machine says it of the GPU (`"ram_free_gib"` of a GPU: a cluster of Macs, each
    /// member a computer of its own, #1316); None: the machine's (`Machine::ram_free`).
    pub ram_free: Option<u64>,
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
    /// How each two of this computer's GPUs meet, with the rate of a copy between them measured on their first use here (`topology::pairs_of`, #194); empty for
    /// a described machine. `fit` says it; no plan is chosen by it yet.
    pub pairs: Vec<crate::topology::Pair>,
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

/// Unified memory bandwidth (GB/s) of Apple's chips, a generation a row, the newest last: the plain chip's, the Pro's, the Max's and the Ultra's, the smaller one
/// where Apple sells a chip with two (the Max with fewer GPU cores, the M6 with 16 GB), 0 where there is no such chip. Apple's own figures, read on 2026-12-27:
/// apple.com/newsroom 2021/10 (M1 Pro and Max), 2022/03 (M1 Ultra), 2022/06 (M2; M1 by "50 percent more"), 2023/01 (M2 Pro and Max), 2023/06 (M2 Ultra), 2024/10
/// (M4, Pro and Max), 2025/10 (M5), 2026/03 (M5 Pro and Max) and 2026/08 (M5 Ultra, M6); support.apple.com, the technical specifications of the MacBook Air and
/// Pro with M3 (118551, 117736) and M4 (121553), the Mac Studio with M3 Ultra (122211), the MacBook Pro with M5 Max (126319), the Mac mini with M6 (128108).
const APPLE: [(&str, [f64; 4]); 6] = [
    ("M1", [68.0, 200.0, 400.0, 800.0]),
    ("M2", [100.0, 200.0, 400.0, 800.0]),
    ("M3", [100.0, 150.0, 300.0, 819.0]),
    ("M4", [120.0, 273.0, 410.0, 0.0]),
    ("M5", [153.0, 307.0, 460.0, 1200.0]),
    ("M6", [153.0, 0.0, 0.0, 0.0]),
];

/// The memory bandwidth (GB/s) of the Apple chip `name` ("Apple M4 Pro"). A name that is not in the table counts as the plain chip of its generation, or of the
/// newest one.
fn apple_bandwidth(name: &str) -> f64 {
    let is = |w: &str| name.split_whitespace().any(|n| n == w);
    // (the MacBook Neo's: support.apple.com/126322)
    if is("A18") {
        return 60.0;
    }
    let (_, row) = APPLE.iter().find(|(m, _)| is(m)).unwrap_or(&APPLE[APPLE.len() - 1]);
    let kind = ["Pro", "Max", "Ultra"].iter().position(|k| is(k)).map_or(0, |i| i + 1);
    if row[kind] > 0.0 {
        row[kind]
    } else {
        row[0]
    }
}

/// Whether an Apple chip is slow with the model `sh` held in `weights` bytes: twenty times what is read for a token (its weights, of the experts the active ones
/// alone) is more than 60% of what the chip's memory brings in a second. A rule until Macs are measured; no speed is told from it.
pub(crate) fn slow_on_apple(chip: &str, sh: &Shape, weights: u64) -> bool {
    let read = sh.read() / (sh.embed + sh.head + sh.dense + sh.routed).max(1.0) * weights as f64;
    read * 20.0 > 0.6 * apple_bandwidth(chip) * GB
}

/// What is said of a model that is slow by that rule, where a person names it: it is taken as it is.
pub(crate) fn slow_words(name: &str) -> String {
    format!("{name} is slow on this Mac: for each token it reads more than the Mac's memory brings quickly. A smaller model, or a lower level where this one has it, answers sooner.")
}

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
            ram_free: None,
            name,
            vendor,
            cc,
            sms: 0,
            total,
            free,
            driver,
        }
    }

    /// Bytes a second decode's reads come at: the rate the probe measured here, else the maker's figure times `STREAM_OF_SPEC`.
    pub fn rate(&self) -> f64 {
        self.stream.unwrap_or(self.bandwidth * STREAM_OF_SPEC) * GB
    }

    /// `rate` where it was measured or the planner knows the GPU's figure; 0 for a GPU it has only a guess for.
    pub fn rate_known(&self) -> f64 {
        if self.stream.is_some() || bandwidth_of(&self.name).is_some() {
            self.rate()
        } else {
            0.0
        }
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
        sms: 0,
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
        ram_free: None,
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
            "l4" => (vec![Device { sms: 58, ..gpu("NVIDIA L4", nv, (8, 9), 24.0, 22.0, 13000) }], 14.0, 40.0, 4),
            "a6000" => (vec![Device { sms: 84, ..gpu("NVIDIA RTX A6000", nv, (8, 6), 48.0, 47.0, 13000) }], 120.0, 60.0, 16),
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
        Some(Machine { name: name.into(), devices, ram_free, ram_total: total_of_free(ram_free), ram_bandwidth: ram_bw, cores, arch, peer, pairs: Vec::new() })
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
    /// "unified", "cublas", "ram_free_gib"}]} (a GPU's "ram_free_gib": the free memory of its own computer, where the GPUs are of several, `Device::ram_free`) ("cublas": whether it has NVIDIA's cuBLAS, false where it does not say; "peer": whether its GPUs reach each other directly, its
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
            d.ram_free = num(g, "ram_free_gib").map(|r| (r * GIB) as u64);
            devices.push(d);
        }
        Ok(Machine {
            name: v.get("name").and_then(Value::as_str).unwrap_or("machine").into(),
            peer: v.get("peer").and_then(Value::as_bool).unwrap_or_else(|| peer_by_class(&devices)),
            pairs: Vec::new(),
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
        for (k, d) in self.devices.iter().enumerate() {
            if let Some(r) = d.ram_free {
                v["gpus"][k]["ram_free_gib"] = gib(r).into();
            }
        }
        v
    }

    /// This computer: its GPUs as the driver reports them, its free memory, the rates a GPU's first use here measured (`rates_in`, kept in the cache; not where
    /// `GLYD_NO_PROBE` is set), and what the runs here reached against their predictions (`observed_on`). The thread's current context is as it was after
    /// (`dev::keeping_context`): a model loaded on one GPU of several runs on after a look at all of them.
    pub fn probe() -> Machine {
        Machine::read().unwrap_or_else(|_| Machine::of_gpus(Vec::new()))
    }

    /// `probe`, or the driver's error where there is a GPU that could not be read (another program holds the last of its memory, and no context can be made on it):
    /// such a computer is not one without a GPU, whose plan would be the CPU backend's.
    pub fn read() -> crate::ffi::Result<Machine> {
        crate::dev::keeping_context(|| gpus_read(crate::dev::Dev::probe_asked()).map(Machine::of_gpus))
    }

    /// The bytes that are free on this computer's GPUs, all of them together and on the one with the most, and whether that is the computer's own memory (a Mac's): with nothing measured, where `read` times a GPU's memory on its
    /// first use here, a second each. None: there is no GPU, or none that could be read.
    pub(crate) fn free_on_gpus() -> Option<(u64, u64, bool)> {
        let gpus = crate::dev::keeping_context(|| gpus_read(crate::dev::Dev::probe_asked())).ok().filter(|g| !g.is_empty())?;
        let shared = crate::vendor::here().vendor == Vendor::Apple || gpus.iter().any(|g| g.shares.is_some());
        Some((gpus.iter().map(|g| g.free).sum(), gpus.iter().map(|g| g.free).max()?, shared))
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
            pairs: Vec::new(),
        }
    }

    /// This computer with the GPUs the driver reported.
    fn of_gpus(gpus: Vec<crate::dev::Gpu>) -> Machine {
        let vendor = crate::vendor::here().vendor;
        let root = crate::store::cache_root();
        let mut ram_bandwidth = None;
        let listed = |g: crate::dev::Gpu| {
            let mut d = Device::listed(g.name, vendor, g.cc, g.total, g.free, g.driver);
            d.sms = g.sms;
            d.unified |= g.shares.is_some();
            if let Some(r) = probed(&d.name, g.ordinal) {
                d.stream = Some(r.stream_gbs);
                ram_bandwidth.get_or_insert(r.ram_gbs);
            }
            (d.observed, d.observed_prefill) = observed_on(&root, &d.name);
            d
        };
        let mut devices: Vec<Device> = gpus.into_iter().map(listed).collect();
        with_room(&mut devices, std::env::var(crate::service::PLAN_ROOM).ok().and_then(|v| v.trim().parse::<u64>().ok()));
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        // (the driver's word for every pair of its GPUs: one GPU, or none, reaches all the others it has)
        let ordinals: Vec<i32> = (0..devices.len() as i32).collect();
        let named: Vec<(i32, String)> = ordinals.iter().map(|&o| (o, devices[o as usize].name.clone())).collect();
        let pairs = crate::topology::pairs_of(&named, std::env::var_os("GLYD_NO_PROBE").is_none());
        Machine {
            name: "this computer".into(),
            peer: ordinals.len() < 2 || crate::dynamic::tp::reach(&ordinals),
            pairs,
            devices,
            ram_free: crate::offload::host_memory().unwrap_or(8 << 30),
            ram_total: crate::offload::host_total().unwrap_or(8 << 30),
            ram_bandwidth: ram_bandwidth.unwrap_or(50.0),
            cores,
            arch: std::env::consts::ARCH.into(),
        }
    }
}

/// The service's word to the plan it asks for before a load (`service::PLAN_ROOM`, `room` bytes): the GPU with the most free will have that much, the idle
/// models the service unloads first gone (a model is put on that GPU, as a run puts it); never more than the GPU has in all, nor less than is free now.
pub(crate) fn with_room(devices: &mut [Device], room: Option<u64>) {
    if let (Some(room), Some(d)) = (room, devices.iter_mut().max_by_key(|d| d.free)) {
        d.free = d.free.max(room).min(d.total);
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
    /// What a server of it holds besides its weights and its sequences' keys and values, where the backend's own figure is known (the Metal
    /// backend's, measured: `METAL_OWN`); None: the rule for a server that keeps weights in the computer's memory (`host_own`).
    pub own: Option<u64>,
    /// The bytes its weights are held in where they are no whole number of bytes a parameter: an MLX checkpoint's, which a Mac's GPU multiplies as its files
    /// store them (`quantized::native_held`, set by `metal_shape`); None: `cpu_bytes`' rule.
    pub held: Option<u64>,
    /// Whether a backend in the computer's memory keeps its keys and values bf16, as this shape counts them (a Mac's GPU's, `metal_shape`), not f32.
    pub kv_bf16: bool,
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
    /// `tables::ngram_names`), counted in `dense` but for `tables_embed` of them: a token reads a few rows of each, so they are not among the parameters a token reads (`active`, `read_whole`).
    pub tables: f64,
    /// Those of them that `with_table` counts in `embed`, by their names: the table by token of Gemma 4's smallest sizes. Not part of the derived form (`Debug`).
    pub tables_embed: f64,
    /// The layers that take a row of such a table by token, each its own (`kinds::PerLayerIn::own`). Not part of the derived form (`Debug`).
    pub row_layers: usize,
    /// Those tables' bytes as the checkpoint stores them (`with_tables`): a plan's weights hold them as stored at every level, so the bits a weight `fit`
    /// says of a level leave them out (`bits_a_weight`). Not part of the derived form (`Debug`).
    pub tables_bytes: f64,
    /// The parameters of its vision tower as its checkpoint's table counts them (`with_table`), in none of the counts above: a Mac's GPU holds the tower of a
    /// model whose pictures it reads from the load on (`metal_shape`). Not part of the derived form (`Debug`).
    pub pictures: f64,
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

    /// The parameters whose bytes a token reads: `active` without the embedding, of which it reads a row, where the head has a matrix of its own.
    fn read(&self) -> f64 {
        self.active() - if self.head > 0.0 { self.embed } else { 0.0 }
    }

    /// The parameters a token reads: every one but the routed experts a token does not choose and the tables read by rows (the embedding counted whole, as
    /// every model's figure has it).
    pub fn active(&self) -> f64 {
        (self.params() - self.routed + self.routed_active() - self.tables).max(0.0)
    }

    /// The embedding and the dense matrices as a step reads them, the tables that it reads a few rows of left out of whichever they are counted in.
    fn read_whole(&self) -> (f64, f64) {
        ((self.embed - self.tables_embed).max(0.0), (self.dense - (self.tables - self.tables_embed)).max(0.0))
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
            let reads = crate::runtime::describe::described(c).map_or(0, |d| d.bank_reads().len());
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
            let blocks = crate::runtime::describe::described(c)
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
            let looped = crate::runtime::describe::described(c).ok().and_then(|d| d.looped.map(|l| (l, d.desc.blocks.len())));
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
        self.pictures = get(Part::Vision);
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
        self.tables_embed = p.get(&crate::sizes::Part::Embedding).copied().unwrap_or(0.0);
        self
    }

    /// The same model with a hummingbird directory's routed experts counted (src/hb_pack.rs: in files of their own, which no table of its tensors lists, so
    /// `with_table` counts none): each layer's experts' two matrices from its record, the first `2 inter` rows where gated (gate and up) else `inter`, the
    /// second `inter`, each its record's width.
    /// The same model with a dense hummingbird directory's coded matrices counted among its dense parameters (its table lists only the tensors it copied).
    pub fn with_hb_dense(mut self, d: &crate::hb_dense::DenseDir) -> Shape {
        self.dense += d.mats.iter().map(|r| (r.rows * r.cols) as f64).sum::<f64>();
        self
    }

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
    /// What the plan is for (`--goal`): the level is chosen for it among those that load, where none is named.
    pub goal: Goal,
}

/// What a plan is for (#194, `--goal`), where the request names no level: the level is chosen among those that load.
/// - `Quality` (no goal given): the ladder's own order, the highest level that loads with room (`choose`).
/// - `Latency`: the level predicted fastest for one user, among those held in GPU memory alone.
/// - `Throughput`: the level predicted fastest among those that hold every user at the preferred context in GPU memory alone.
/// - `MaxContext`: the level with the longest context; among equals, the ladder's order.
/// A goal for which no level qualifies (none in GPU memory alone, or none with a predicted speed) falls back to the ladder's order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Goal {
    #[default]
    Quality,
    Latency,
    Throughput,
    MaxContext,
}

impl Goal {
    pub const WORDS: &'static str =
        "latency (the fastest level for one user), throughput (the fastest that holds every user in GPU memory) or max-context (the longest context)";

    /// `--goal WORD`; none given: `Quality`.
    pub fn of(a: &crate::args::Args) -> Result<Goal, crate::ui::Refusal> {
        match a.flag("goal") {
            None => Ok(Goal::Quality),
            Some("latency") => Ok(Goal::Latency),
            Some("throughput") => Ok(Goal::Throughput),
            Some("max-context") => Ok(Goal::MaxContext),
            Some(other) => {
                Err(crate::ui::Refusal::new(format!("--goal {other}: not a goal"), format!("Give {}; with none, the highest level that loads", Goal::WORDS)))
            }
        }
    }

    pub fn name(self) -> Option<&'static str> {
        match self {
            Goal::Quality => None,
            Goal::Latency => Some("latency"),
            Goal::Throughput => Some("throughput"),
            Goal::MaxContext => Some("max-context"),
        }
    }
}

/// `choose` for a goal (`Goal`): the ladder's own choice where the goal is quality or none of the levels qualifies for it.
pub(crate) fn choose_for(options: &[Candidate], max_ctx: usize, goal: Goal) -> Option<Candidate> {
    let in_vram = |o: &&Candidate| matches!(o.placement, Some(Placement::Gpu(_) | Placement::Split(_)));
    let timed = |o: &&Candidate| o.unmodelled.is_none() && o.tok_s > 0.0;
    // (the fastest: the first of equals, which is the higher level)
    fn fastest<'a>(it: Vec<&'a Candidate>) -> Option<&'a Candidate> {
        it.into_iter().fold(None, |best: Option<&'a Candidate>, o| if best.is_none_or(|b| o.tok_s > b.tok_s) { Some(o) } else { best })
    }
    let picked = match goal {
        Goal::Quality => None,
        Goal::Latency => fastest(options.iter().filter(|o| in_vram(o) && timed(o)).collect()),
        Goal::Throughput => fastest(options.iter().filter(|o| in_vram(o) && timed(o) && o.context >= PREFERRED_CTX.min(max_ctx)).collect()),
        Goal::MaxContext => {
            let mut best: Option<&Candidate> = None;
            for o in options.iter().filter(|o| o.placement.is_some()) {
                if best.is_none_or(|b| o.context > b.context) {
                    best = Some(o);
                }
            }
            best
        }
    };
    picked.cloned().or_else(|| choose(options, max_ctx))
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
    /// Every weight in the memory a Mac's CPU and GPU share, the model run whole by the Metal backend (src/runtime/metal). `slow`: by `slow_on_apple`'s rule.
    Metal { slow: bool },
}

impl Placement {
    /// The GPU the model's first layers load on (its index in the machine's list: a probed machine's ordinals), where `run` and `serve` load the plan.
    pub fn first_gpu(&self) -> usize {
        match self {
            Placement::Gpu(g) | Placement::ExpertsInRam { gpu: g, .. } | Placement::DenseInRam { gpu: g, .. } => *g,
            Placement::Split(v) => v.first().copied().unwrap_or(0),
            Placement::Cpu | Placement::Metal { .. } => 0,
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
    /// What it holds of the computer's memory where the CPU backend or a Mac's GPU runs it (`cpu_fit_at`).
    pub host: Option<CpuFit>,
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
            host: None,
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
            Some(Placement::Metal { slow }) => serde_json::json!({"kind": "metal", "gpus": [], "ram_bytes": self.weights + self.kv, "slow": slow}),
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
/// A layer that takes a row of a table by token (`kinds::PerLayerIn`: Gemma 4's smallest sizes) runs three small products and a norm more, whose bytes are little and whose launches are not. One GPU class
/// was read, Ada's, with both sizes at two levels (benchmarks/gpu/l4-gemma4-e4b-e2b-2026-12-30): at the lossy one both lack the same time a layer. `a_model_with_tables_is_predicted_as_it_was_read` has the runs.
const TABLE_LAYER_S: f64 = 60e-6;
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
/// Why `fit` gives no speed for a plan whose GPUs hold whole experts (`--wide-experts`).
pub const WIDE_UNMODELLED: &str = "whole experts over a group's GPUs have not been measured";
/// Why `fit` gives no speed for a mixture's GGUF that is held as the file has it: Qwen 4 on an L4 (2026-12-30) made 37 tokens a second where the planner's figures said 8.
pub const HELD_UNMODELLED: &str = "a mixture's GGUF as the file has it has not been measured on enough GPUs for a figure";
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

/// The part of what a plan keeps free that the room of a round of guesses may take, one in so many of it as it is before the room is taken: on a card that the plan fills, where the room would
/// take the conversations' memory (`sizing::guessed_or_plain`). Qwen3.8-27B's room is 162 of 768 MiB. It came out of there before a plan counted it: a card planned as a 16 GB one had
/// 1,656 MiB free at ready and 1,492 once a reply that ran alone had been guessed ahead.
pub const KEPT_FOR_GUESSES: u64 = 4;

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

/// The most guesses of a sequence a step runs of a model's own draft head (measured on an L40S with two models: three make the most tokens a second of one user, four never more than three).
pub const HEAD_GUESSES: usize = 3;

/// `HEAD_GUESSES`, or as many as a development build is asked for (GLYD_ENGINE_HEAD_GUESSES, 15 at the most): for the time of longer runs of guesses.
pub fn head_guesses() -> usize {
    crate::tune!("GLYD_ENGINE_HEAD_GUESSES").and_then(|n| n.parse::<usize>().ok()).map_or(HEAD_GUESSES, |n| n.clamp(1, 15))
}

/// The most users a draft model of the row's own kind guesses for (`sizing::own_draft_for`): as many as have a guess each in the rows a step has for them (`head_places`).
pub const DRAFT_USERS: usize = 16;

/// The same on a GPU that takes every guess (`dynamic::takes_every_guess`): as many as have all `HEAD_GUESSES` in a step of `dynamic::BLOCK_ROWS` rows.
pub const DRAFT_USERS_EVERY: usize = 64;

/// The most guesses of a draft head that ride in a step of a server of `users` sequences, whose steps have at most `rows` rows: `each` (`HEAD_GUESSES`, or a block drafter's own) for each of as many
/// sequences as leave their guesses the rows.
/// More are of no use, and how many of them pay is chosen while the server runs (src/draft.rs). Where each takes a place of its own for the states after it, a plan gives them only a share of the
/// GPU's room (`sizing::with_head`).
pub fn head_places(users: usize, rows: usize, each: usize) -> usize {
    (1..=users.min(rows)).map(|n| (n * each).min(rows - n)).max().unwrap_or(0)
}

/// The most tokens copied from a sequence's own text that ride in a step beside a draft head: more than the head's own guesses, for the next token of a long match is nearly always the copy's, and there is no pass of the head to make
/// it. As many as a sequence with recurrent states has rows held for (`dynamic::VERIFY_ROWS`); a server's only sequence has `alone` (`dynamic::copies_alone`).
pub const COPY_GUESSES: usize = crate::dynamic::VERIFY_ROWS - 1;

/// `head_places`, and never fewer than one sequence copies from its own text: the guesses of either kind that a step has rows for.
pub fn guess_places(users: usize, rows: usize, each: usize, alone: usize) -> usize {
    let copies = if users == 1 { alone } else { COPY_GUESSES };
    head_places(users, rows, each).max(copies.min(rows.saturating_sub(1)))
}

/// The guesses a user whose places come before a context that nobody named grows (`sizing::places_first`), on a model with no experts. Between 1 and `HEAD_GUESSES`: each one more makes several users'
/// replies faster and every user's context shorter, on a GPU the model just fits. One, for the first guess brings the most (measured on an L40S), and the further ones come of what the contexts leave.
pub const HEAD_FIRST: usize = 1;

/// The activations and workspaces of the lossy paths' engines (Qwen3.5, Qwen3.6, Qwen3.8, Nemotron-H, Gemma 4): 1.26 GiB measured for
/// Qwen3.8-27B with prompts in chunks of 2,048, about 1 GiB for Nemotron 3 Super by the sizes of its buffers (not yet measured).
pub const LOSSY_WORK: u64 = 1280 << 20;
/// The prompt chunk the lossy path of the Qwen3.5 and Nemotron-H layouts takes (`LoadPlan::chunk`).
pub const LOSSY_CHUNK: usize = 2048;

/// The rows of a pass that holds several whole prompts (`sizing::pass_for_several`): four long prompts' chunks, or about eight prompts of a thousand tokens, which is as many as are the sooner read together where 32
/// wait (`Together::pays`). Of a sequence alone a pass has a chunk at most, as elsewhere.
pub const PASS_ROWS: usize = 8192;

/// The rows such a pass may have, the most first: half as many where the room for all of them would take more of the conversations' memory than it may (`sizing::costs_little`), as where the weights leave
/// little beside themselves. That still holds two long prompts' chunks, or three prompts of a thousand tokens.
pub const PASSES: [usize; 2] = [PASS_ROWS, PASS_ROWS / 2];

/// The most tokens of one prompt in such a pass where its family's own chunk is shorter (`sizing::longer_part`), the most first. A sliding layer keeps its window and a prompt's part for every user, so a longer
/// part is more memory for each; a prompt in fewer parts reads the window before it fewer times, and is in fewer passes.
pub const PARTS: [usize; 2] = [LOSSY_CHUNK, LOSSY_CHUNK / 2];

/// The prompt tokens that take a whole Hopper GPU as long as what a pass takes whatever its tokens, until the passes that ran say it (`ahead::Ahead::fixed`): on an H100, passes of one, two and four prompts
/// of about 1,100 tokens lie on a line whose tokens take the time of its fixed part at about a thousand.
pub const PASS_FIXED: usize = 1024;
/// The Qwen3 path's fixed workspaces: the CUDA context and the library's own buffers, cuBLAS's and the pool's, 1,400 MiB (600 + 400 + 400) measured
/// as the path's total before the reserve was one model, less that reserve; a prompt chunk's activations are on top (`sizing::work`).
pub const QWEN3_WORK: u64 = (1400 << 20) - CONTEXT_FLOOR;
/// The dynamic route's work on a GPU of one sequence at no context (`dynamic_work_for`), whatever its free memory: what the room for weights is counted by
/// where the sequences are not known yet (`dynamic_room_of`) and what `glyd doctor` says. The rows a step's draws see are a named part of it
/// (`draw_rows_bytes`), which the engine makes with its head's rows.
pub fn dynamic_work_of(_free: u64) -> u64 {
    dynamic_work_for(1, 0)
}

/// The dynamic route's work on each GPU for `users` sequences of `ctx` tokens (#1081): the executor's own buffers beside its weights, its sequences'
/// keys, values and states (planned apart: `rows::SeqRoom`) and its vision tower's room for an image (`sizing::tower_room`): what it makes when it is
/// built (`DYNAMIC_WORK`) and, a user, its rows' share of the step's buffers and of the decode's workspace, which grows with the context
/// (`WORK_PER_USER`, `WORK_PER_USER_TOKEN`). The engine takes no more at a request than it was built with (`/v1/glyd/info`'s `scratch_bytes` the same at
/// rest and after the requests).
pub fn dynamic_work_for(users: usize, ctx: usize) -> u64 {
    DYNAMIC_WORK + users.max(1) as u64 * (WORK_PER_USER + ctx as u64 * WORK_PER_USER_TOKEN)
}

/// The executor's work a plan holds whatever its users (#1081): the most it held of any model, 1,423,060,216 bytes (Qwen3.8-Flash-Next at hummingbird
/// for 4 users of 32,768 tokens, RTX 4080 SUPER; Qwen4 at wren for 4 users of 4,096 on an L4, 1,409,085,736), rounded up to the half GiB, the reserve
/// (`CONTEXT_FLOOR`) the margin, as for the plan's other parts. The rounding and those 4 users' own share have room for the memory a server's blocks
/// leave for the host tier through (`dynamic::kvhost`, 176 MiB at most) and for what a scored prompt's logits are made in (`dynamic::score`, 66 MiB at most),
/// which were not among what was measured. The CUDA context, the kernels' code and cuBLAS's own workspace, which the engine does not count (364 MiB
/// beside MiniCPM-V-4.7-1B's on an L4), are the reserve's: the probe a plan is made from finds the GPU's free memory with its context made. Before, the
/// route kept 3 GiB less the reserve and a twentieth of the GPU's free memory (3,591,487,488 bytes on an L4), what it kept free beside the pools it made
/// of the rest before the planner drove it and counted its keys and values apart.
pub const DYNAMIC_WORK: u64 = 3 << 29;

/// An engine's work on a GPU for `users` sequences of `ctx` tokens: `floor`, the figure its path was measured at, or, where that is more, what the buffers of its steps come to by the model's
/// description (`StepRoom`, by which the engine makes them): they grow with the users, with the tokens guessed for their replies (`lookup`) and with the context, which a fixed figure does not.
/// `pages`: its keys and values are in 12-bit pages. The memory a server's blocks go to the computer's through is in the steps' count; the measured figures have none of their own for it, as they
/// leave room enough: servers of 48 users on a GPU with 7.6 GiB free, by three small models planned at those figures, never had less than 924 MiB free, more than the 768 a plan keeps. What a prompt's
/// Mamba-2 scan keeps between its launches and the gated mixes' matrices in plain bf16 (`StepRoom::kept_bytes`) come on top of either.
pub(crate) fn work_with(floor: u64, steps: &crate::dynamic::StepRoom, users: usize, lookup: bool, ctx: usize, pages: bool) -> u64 {
    floor.max(steps.bytes(users, lookup, ctx, pages)) + steps.kept_bytes()
}

/// A user's share of the executor's work, and a token of its context's (`dynamic_work_for`): MiniCPM-V-4.7-1B at penguin on an L4 (prompts in chunks of
/// 256) held 451,931,420 bytes for 4 users of 32,768 tokens, 496,246,044 for 4 of 262,144 and 774,772,204 for 16 of 262,144, the same after its users'
/// prompts at once: about 10.5 MB a user and 48 bytes a user's token beside 403 MB. Rounded up, to 16 MiB and 64 bytes. Measured on that model alone: a
/// model of more attention heads takes more a token.
pub const WORK_PER_USER: u64 = 16 << 20;
pub const WORK_PER_USER_TOKEN: u64 = 64;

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

/// `dynamic_room_of` for `users` sequences of `ctx` tokens (`dynamic_work_for`).
pub fn dynamic_room_for(free: u64, users: usize, ctx: usize) -> u64 {
    room_of(free).saturating_sub(dynamic_work_for(users, ctx))
}

/// The context the lossy paths take where none is asked, if it fits, and the least a plan takes.
pub const LOSSY_CTX: usize = 32768;
pub const LOSSY_MIN_CTX: usize = 4096;
/// The computer's memory kept for the system besides what a plan holds in it, on a machine of 24 to 60 GiB (`margin_of`: more on a larger one, less on a smaller one, or what
/// `--host-margin` says).
pub const HOST_MARGIN: u64 = 6 << 30;
/// The most of a small machine's memory that is kept for the system, one part in so many: on one of 8 GiB the 6 left nothing for a model of 200 MB, where a Mac's own limit for what its
/// GPU holds (`recommendedMaxWorkingSetSize`, which llama.cpp and Ollama plan by) leaves the system a third of it or less, and llama.cpp keeps 1 GiB of any.
pub const HOST_MARGIN_PART: u64 = 4;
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
    // (a machine file may say any number: one near the top of u64 does not overflow)
    (ram_free / 7).saturating_mul(8)
}

/// The margin kept for the system on a machine of `total` bytes of memory (None: it does not say): what `asked` says (`--host-margin`), else `HOST_MARGIN`, on a small machine a
/// part of its memory (`HOST_MARGIN_PART`), and `HOST_MARGIN_SHARE` of it where that is more, at most `HOST_MARGIN_MOST`. A machine that runs other things is given a larger one by
/// its owner: the planner reads the memory free at one moment and keeps nothing for what another program takes later.
pub fn margin_of(total: Option<u64>, asked: Option<u64>) -> u64 {
    asked.unwrap_or_else(|| {
        let least = total.map_or(HOST_MARGIN, |t| HOST_MARGIN.min(t / HOST_MARGIN_PART));
        least.max((total.unwrap_or(0) as f64 * HOST_MARGIN_SHARE) as u64).min(HOST_MARGIN_MOST)
    })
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

/// The margin of one computer of several (a cluster's machine with `free` bytes of memory free): its own default, by its memory (`margin_of`), and no less
/// than the plan's (`host_margin`: the least machine's, or what was asked).
pub(crate) fn margin_there(free: u64) -> u64 {
    margin_of(Some(total_of_free(free)), None).max(host_margin())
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
        "{} of the computer's memory ({} of experts, {} the server's own besides them and {} kept for the system, which {} sets)",
        crate::ui::gib(experts + host_keep(experts)),
        crate::ui::gib(experts),
        crate::ui::gib(host_own(experts)),
        crate::ui::gib(host_margin()),
        margin_way()
    )
}

// ---- the CPU backend's plan (src/runtime/cpu.rs) -----------------------------------------------------------------------------------------------------------------------------

/// Why the CPU backend's plans give no speed: the planner's figures are the GPUs' (their memory rates and kernels' floors), and the CPU backend's
/// arithmetic is the reference's, which no record times.
pub const CPU_UNMODELLED: &str = "the CPU backend's speed is not predicted: it is the reference arithmetic, in f64 and not tuned (a few tokens a second for a model of 1B parameters, fewer for a larger one)";

/// `fit`'s closing line for a plan on the CPU backend, in the place of the GPUs' predictions.
pub const CPU_SPEED_WORDS: &str =
    "no GPU: the CPU backend runs the model, correct and slow; it is the engine's reference arithmetic and nothing on it is tuned, so no speed is predicted";

/// The level the CPU backend runs first, the lossless one: the release's weights as stored (a lossy level's packs it decodes to bf16: `cpu_fit_at`).
pub const CPU_LEVEL: &str = "penguin";

/// Why the CPU backend does not run the hummingbird level: its experts' codebook rows are decoded by the GPU's kernels alone.
pub const CPU_NO_HUMMINGBIRD: &str =
    "the CPU backend runs penguin, kestrel, linnet and wren: hummingbird's experts in codebook rows are read by the GPU's kernels alone";

/// Why a Mac's GPU does not run the hummingbird level, as `CPU_NO_HUMMINGBIRD` says it of the CPU.
pub const METAL_NO_HUMMINGBIRD: &str =
    "the Metal backend runs penguin, kestrel, linnet and wren: hummingbird's experts in codebook rows are read by an NVIDIA GPU's kernels alone";

/// Why a plan on a Mac's GPU gives no speed: no record of it stands behind the planner's figures.
pub const METAL_UNMODELLED: &str = "a Mac's GPU's speed is not predicted";

/// What the CPU backend holds of the computer's memory for the model `sh` at `ctx` tokens: its weights as the reference holds them (two bytes a
/// parameter, bf16 as most releases store them and as an FP8 or FP4 matrix decodes to; four for a release stored in f32; or `Shape::held`), and its sequence's keys,
/// values and recurrent states, which it keeps in f32 (twice the bytes the shape counts, its bf16's; `Shape::kv_bf16`: the keys and values as counted),
/// every position of a window's layers too.
pub fn cpu_bytes(sh: &Shape, ctx: usize) -> (u64, u64) {
    let per = if sh.release_bits > 16.0 { 4.0 } else { 2.0 };
    let weights = sh.held.map_or((sh.embed + sh.head + sh.dense + sh.routed) * per, |h| h as f64);
    let kv = if sh.kv_bf16 { 1.0 } else { 2.0 } * (sh.kv_full + sh.kv_sliding) * ctx as f64 + 2.0 * sh.state;
    (weights as u64, kv as u64)
}

/// How the backend that runs a model in the computer's memory (the CPU's, or the Metal one on a Mac's GPU) holds a level's weights there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HostWeights {
    /// As the release stores them (`cpu_bytes`): the lossless level's.
    Stored,
    /// A save's packs decoded to bf16 as the model loads, two bytes a parameter whatever the release's own type, and held twice while they load
    /// (`CpuFit::decoding`): the CPU backend's.
    Decoded,
    /// A lossy level's packs as they are saved, at the level's bits a parameter (`sizing::bits`): the Metal backend's.
    Packed(crate::weights::Layout),
}

impl HostWeights {
    /// Of the level of layout `layout`, on the Metal backend (`metal`) or the CPU's: penguin's the release's own files, but where the model is a save
    /// of its packs (`saved`); a lossy level's always packs.
    pub fn of(layout: crate::weights::Layout, saved: bool, metal: bool) -> HostWeights {
        match (saved || layout != crate::weights::Layout::Tiered, metal) {
            (false, _) => HostWeights::Stored,
            (true, true) => HostWeights::Packed(layout),
            (true, false) => HostWeights::Decoded,
        }
    }

    /// The bytes the weights of `sh` take so held.
    fn bytes(self, sh: &Shape) -> u64 {
        let parameters = sh.embed + sh.head + sh.dense + sh.routed;
        match self {
            HostWeights::Stored => cpu_bytes(sh, 0).0,
            HostWeights::Decoded => (parameters * 2.0) as u64,
            HostWeights::Packed(l) => (parameters * sizing::bits(l) / 8.0) as u64,
        }
    }
}

/// The CPU backend's plan of a model: its context and what it holds of the computer's memory, with the server's own (`host_own` of the weights) and
/// the margin kept for the system (`host_margin`, `--host-margin`).
#[derive(Clone, Debug, PartialEq)]
pub struct CpuFit {
    pub context: usize,
    /// The sequences at once, each with keys and values of its own for the context.
    pub users: usize,
    pub weights: u64,
    pub kv: u64,
    pub own: u64,
    pub margin: u64,
    /// A lossy level's: the decoded tensors held beside the reference's copy of them while the model loads (`CpuModel::load_saved`); 0 at penguin.
    pub decoding: u64,
}

impl CpuFit {
    /// The memory it needs free.
    pub fn need(&self) -> u64 {
        self.weights + self.kv + self.own + self.margin + self.decoding
    }

    pub fn text(&self) -> String {
        let decoding = match self.decoding {
            0 => String::new(),
            d => format!(" (and {} more while its packs are decoded, as it loads)", crate::ui::gib(d)),
        };
        format!(
            "{} of weights{decoding} and {} of keys and values for {} tokens{} in the computer's memory, {} the server's own besides, {} kept for the system ({} sets it)",
            crate::ui::gib(self.weights),
            crate::ui::gib(self.kv),
            self.context,
            if self.users > 1 { format!(" for each of {} users", self.users) } else { String::new() },
            crate::ui::gib(self.own),
            crate::ui::gib(self.margin),
            margin_way()
        )
    }
}

/// The CPU backend's plan of `sh` in `free` bytes of the computer's memory: the context asked (`asked`, at most the model's `most`), else the largest of
/// `CPU_CTX` (src/runtime/cpu.rs) and the shorter ones down to 2,048 that fits; or why none does, in words.
pub fn cpu_fit(sh: &Shape, free: u64, asked: Option<usize>, most: usize) -> Result<CpuFit, String> {
    cpu_fit_at(sh, free, asked, most, HostWeights::Stored, 1)
}

/// `cpu_fit` of weights held as `held` says, for `users` sequences at once, each its own keys and values for the context (`serve --users N`).
pub fn cpu_fit_at(sh: &Shape, free: u64, asked: Option<usize>, most: usize, held: HostWeights, users: usize) -> Result<CpuFit, String> {
    let (weights, users) = (held.bytes(sh), users.max(1));
    let at = |context: usize| CpuFit {
        context,
        users,
        weights,
        kv: cpu_bytes(sh, context).1 * users as u64,
        own: sh.own.unwrap_or_else(|| host_own(weights)),
        margin: host_margin(),
        decoding: if held == HostWeights::Decoded { weights } else { 0 },
    };
    let want = asked.unwrap_or(crate::runtime::cpu::CPU_CTX).min(most.max(1));
    let tries: Vec<usize> = match asked {
        Some(_) => vec![want],
        None => std::iter::once(want).chain([4096, LEAST_HOST_CTX].into_iter().filter(|&c| c < want)).collect(),
    };
    if let Some(f) = tries.iter().map(|&c| at(c)).find(|f| f.need() <= free) {
        return Ok(f);
    }
    let f = at(*tries.last().unwrap_or(&want));
    Err(format!("it needs {} of the computer's memory ({}); {} are free", crate::ui::gib(f.need()), f.text(), crate::ui::gib(free)))
}

/// The shortest context `cpu_fit_at` tries by itself where none is asked for.
const LEAST_HOST_CTX: usize = 2048;

/// How the person changes `flag` to `value`: with the flag, or where nobody gives this process one (`service::by_settings`) in the settings file.
fn way_of(flag: &str, value: &str, settings: bool) -> String {
    if settings {
        format!("glyd config set {} {value}", flag.replace('-', "_"))
    } else {
        format!("--{flag} {value}")
    }
}

/// How the person says what is kept for the system.
fn margin_way() -> String {
    way_of("host-margin", "GIB", crate::service::by_settings())
}

/// What helps where a plan in the computer's memory does not fit, for the context asked (`asked`; none: every one down to `LEAST_HOST_CTX` was tried) and the
/// users: only what is less than was asked. `served`: a service starts the model's server, and nobody gives that one a flag.
fn host_advice(asked: Option<usize>, users: usize, served: bool) -> String {
    let way = |flag: &str, value: &str| way_of(flag, value, served);
    let fewer = (users > 1).then(|| format!(", fewer users ({})", way("users", &(users / 2).to_string())));
    let less = asked.filter(|&c| c > LEAST_HOST_CTX).map(|_| format!(", less context ({})", way("context", &LEAST_HOST_CTX.to_string())));
    format!("a smaller model, more memory{}{}; {} keeps less for the system", fewer.unwrap_or_default(), less.unwrap_or_default(), way("host-margin", "GIB"))
}

/// The refusal of `name` whose CPU plan does not fit (`cpu_fit_at`'s `why`, for the context asked and the users): `run`'s, `serve`'s and `fit`'s words.
pub fn cpu_refusal(name: &str, why: &str, asked: Option<usize>, users: usize) -> crate::ui::Refusal {
    crate::ui::Refusal::unsupported(
        format!("{name} does not fit this computer's memory: {why}"),
        format!("What helps: {}", host_advice(asked, users, crate::service::by_settings())),
    )
}

/// The plan for `sh` in the computer's memory: on the CPU backend (src/runtime/cpu.rs; `plan`'s on a machine with no GPU), or on this Mac's GPU where the
/// Metal backend runs the model (`metal`: src/runtime/metal, `m.ram_free` then what the GPU's working-set limit leaves). Every weight is in that memory,
/// each level held as its backend holds it (`HostWeights`) and sized by `cpu_fit_at`; a level the backend does not run is listed with why. No speed is
/// predicted.
fn host_plan(sh: &Shape, m: &Machine, ask: Ask, metal: Option<&crate::runtime::metal::AppleGpu>) -> Plan {
    let fam = ask.family;
    let levels: Vec<&'static levels::Level> = levels::LEVELS
        .iter()
        .filter(|l| ask.level.map_or(levels::names_now().contains(&l.name), |a| a == l.name))
        .filter(|l| fam.is_none_or(|f| f.allows(l.name)))
        .collect();
    let most = ask.context.map_or(sh.max_ctx, |c| c.min(sh.max_ctx)).min(fam.and_then(|f| f.max_ctx).unwrap_or(usize::MAX));
    let (unmodelled, basis) = match metal {
        Some(_) => (METAL_UNMODELLED, "the Metal backend: no record"),
        None => (CPU_UNMODELLED, "the CPU backend: no record"),
    };
    let option = |level: &levels::Level| {
        let held = HostWeights::of(level.layout.unwrap_or(crate::weights::Layout::Tiered), false, metal.is_some());
        let weights = held.bytes(sh);
        let fit = match level.name {
            "hummingbird" => Err(if metal.is_some() { METAL_NO_HUMMINGBIRD } else { CPU_NO_HUMMINGBIRD }.to_string()),
            _ => cpu_fit_at(sh, m.ram_free, ask.context, most, held, ask.users),
        };
        let placement = metal.map_or(Placement::Cpu, |g| Placement::Metal { slow: slow_on_apple(&g.name, sh, weights) });
        Candidate {
            level: level.name,
            // (what a weight comes to as it is held: 16, a level's own, or an MLX checkpoint's as stored, its scales and biases counted)
            bits: 8.0 * weights as f64 / (sh.embed + sh.head + sh.dense + sh.routed).max(1.0),
            weights,
            placement: fit.is_ok().then_some(placement),
            context: fit.as_ref().map_or(0, |f| f.context),
            kv: fit.as_ref().map_or(0, |f| f.kv),
            tok_s: 0.0,
            prior: 0.0,
            range: (0.0, 0.0),
            prefill: None,
            basis: basis.into(),
            unmodelled: Some(unmodelled),
            why: fit.as_ref().err().cloned(),
            load: None,
            host: fit.ok(),
        }
    };
    let options: Vec<Candidate> = levels.into_iter().map(option).collect();
    let chosen = options.iter().find(|o| o.why.is_none()).cloned();
    let (backend, note) = match metal {
        Some(g) => (
            format!("Metal on the {} (its own kernels)", g.name),
            format!(
                "{}: the model runs on the Metal backend, every weight and the keys and values in the memory the CPU and the GPU share, within the \
                 working-set limit ({}); --device cpu runs it on the CPU backend",
                g.line(Some(m.ram_total)),
                crate::runtime::metal::RAISE
            ),
        ),
        None => (
            "CPU (the reference arithmetic of the layer kinds; no Metal or other GPU backend yet)".to_string(),
            "no GPU found: the CPU backend runs the model (correct and slow: the engine's reference arithmetic, not tuned); --device cpu asks for it where there is a GPU".to_string(),
        ),
    };
    let mut notes = vec![note];
    if chosen.is_none() {
        notes.push(format!("nothing fits this computer's memory; what helps: {}", host_advice(ask.context, ask.users, crate::service::by_settings())));
    }
    Plan { backend, chosen, options, notes }
}

/// Where a model runs, as `--device` (GLYD_DEVICE) says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunsOn {
    /// The CPU backend (src/runtime/cpu.rs).
    Cpu,
    /// A GPU (NVIDIA's, or AMD's in a development build).
    Gpu,
    /// The Apple GPU (src/runtime/metal): a Mac's, planned in the computer's memory as the CPU backend is, within the GPU's working-set limit.
    Metal,
}

/// Whether the Apple GPU runs the model of config `c` with its weights held as `held` says (`--device` as `a` says): the GPU where it does, None where the
/// run is another backend's (`--device cpu` or `gpu`, no Apple GPU, a model or level the Metal backend does not run), and the refusal where
/// `--device metal` asks for what it does not run.
pub fn metal_choice(
    a: &crate::args::Args,
    c: &crate::runtime::config::ModelConfig,
    held: HostWeights,
) -> Result<Option<crate::runtime::metal::AppleGpu>, crate::ui::Refusal> {
    let asked = device_asked(a)?;
    if matches!(asked, Some(RunsOn::Cpu | RunsOn::Gpu)) {
        return Ok(None);
    }
    let fix = "Run it on the CPU backend: --device cpu";
    let g = match crate::runtime::metal::probe() {
        Some(g) => g,
        None if asked == Some(RunsOn::Metal) => return Err(crate::ui::Refusal::unsupported("--device metal: Metal names no GPU on this computer", fix)),
        None => return Ok(None),
    };
    match (metal_runs(c, held), asked) {
        (Ok(()), _) => Ok(Some(g)),
        (Err(why), Some(RunsOn::Metal)) => Err(crate::ui::Refusal::unsupported(format!("--device metal: {why}"), fix)),
        (Err(_), _) => Ok(None),
    }
}

/// Why this Mac's GPU does not run the model of config `c` with its weights held as `held` says, in words: the kinds of its layers that have no kernel there, or
/// its level. None where it does, and on a computer with no Apple GPU.
pub fn metal_lacks(c: &crate::runtime::config::ModelConfig, held: HostWeights) -> Option<String> {
    crate::runtime::metal::probe().and_then(|_| metal_runs(c, held).err())
}

/// Whether the Metal backend runs the model of config `c` with its weights held as `held` says, or why not, in words.
fn metal_runs(c: &crate::runtime::config::ModelConfig, held: HostWeights) -> Result<(), String> {
    use crate::weights::Layout;
    match held {
        HostWeights::Packed(Layout::Hummingbird) => Err(METAL_NO_HUMMINGBIRD.to_string()),
        _ => crate::runtime::metal::runs(c).map_err(|e| e.msg),
    }
}

/// `sh` as the Metal backend holds it: a 16-bit release's matrices as bf16 where they are bf16 (two bytes a weight), else as f32 (four: an f16 release, whose
/// values are not bf16's; `runtime::metal::seam::Mat`). Its keys and values are bf16, half the CPU backend's (`cpu_bytes`). The release's tensors say
/// which where its files are at `dir` (any matrix stored F16 or F32), else its config's `torch_dtype`; a directory made of quantized weights holds bf16
/// whatever its config says. An MLX checkpoint held as stored takes what its
/// codes, scales and biases do (`Shape::held`).
pub fn metal_shape(sh: &Shape, c: &crate::runtime::config::ModelConfig, dir: Option<&std::path::Path>) -> Shape {
    let dtype = |m: &serde_json::Map<String, serde_json::Value>| m.get("torch_dtype").or(m.get("dtype")).and_then(|v| v.as_str()).map(str::to_string);
    let bf16 = match dir.and_then(crate::runtime::metal::wide_matrices) {
        Some(wide) => !wide,
        None if dir.is_some_and(|d| crate::quantized::lossy_source(&d.to_string_lossy()).is_some()) => true,
        None => dtype(&c.text).or_else(|| dtype(&c.top)).is_some_and(|d| d == "bfloat16"),
    };
    // (a tied head that the release's file stores beside the embedding all the same, as Qwen3-0.6B's does: the backend holds the one matrix for both,
    // so it is counted once. Measured on an M1 Max, 2026-12-19: 1.11 GiB held, where the file's two copies made the plan 1.40 GiB)
    let tied = [&c.text, &c.top].iter().any(|m| m.get("tie_word_embeddings").and_then(|v| v.as_bool()) == Some(true));
    let head = if tied && (sh.head - sh.embed).abs() < 1.0 { 0.0 } else { sh.head };
    let release_bits = if bf16 || sh.release_bits > 16.0 { sh.release_bits } else { 32.0 };
    // (its recurrent states at the positions it keeps at once: the last pass's two and the marked one's)
    let state = sh.state * crate::runtime::metal::STATE_SETS as f64;
    // (what its sparse attentions choose by, a position at a time, and the matrices it holds in 16 bits at every level)
    let (index, dense) = crate::runtime::metal::beside(c);
    // (its vision tower, where the GPU reads its pictures: held in 16 bits where the release's values are bf16, its norms, biases and places in 32, and the
    // rows of a picture on their way through it)
    let pictures = crate::runtime::metal::pictures(c).map_or(0, |room| room + (sh.pictures * release_bits.max(16.0) / 8.0 * 33.0 / 32.0) as u64);
    let (own, kv_full) = (Some(METAL_OWN + dense + pictures), sh.kv_full + index);
    Shape { release_bits, head, own, held: dir.and_then(crate::quantized::native_held), kv_bf16: true, state, kv_full, ..sh.clone() }
}

/// What a server on the Metal backend holds of the unified memory besides its weights and its sequences' keys and values: 256 MiB. Measured on an
/// Apple M1 Max on 2026-12-19 (the process's footprint after its load, less its weights): 114 MiB for Qwen3-0.6B and 124 MiB for Qwen3-4B; twice that
/// is planned. (The rule for a server that keeps experts in the computer's memory, `host_own`, gave 1.1 and 1.4 GiB for them.)
pub const METAL_OWN: u64 = 256 << 20;

impl RunsOn {
    /// Planned in the computer's memory, not a GPU's of its own: the CPU backend and the Apple GPU's (unified memory).
    pub fn in_host(self) -> bool {
        matches!(self, RunsOn::Cpu | RunsOn::Metal)
    }
}

/// `--device cpu|gpu`: where a model runs; None where it is not given (a GPU where one is found, else the CPU backend: `cli::on_cpu`). Another value is refused.
pub fn device_asked(a: &crate::args::Args) -> Result<Option<RunsOn>, crate::ui::Refusal> {
    match a.flag("device").map(|v| v.trim().to_ascii_lowercase()) {
        None => Ok(None),
        Some(v) if v == "cpu" => Ok(Some(RunsOn::Cpu)),
        Some(v) if v == "gpu" || v == "cuda" => Ok(Some(RunsOn::Gpu)),
        Some(v) if v == "metal" => Ok(Some(RunsOn::Metal)),
        Some(v) => Err(crate::ui::Refusal::new(
            format!("--device {v}: cpu, gpu or metal"),
            "--device cpu runs the model on the CPU backend (correct and slow); --device gpu on a GPU; --device metal on a Mac's GPU; with neither, a GPU where one is found (on a Mac, its GPU for a model the Metal backend runs), else the CPU",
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
        // (a dense model's, src/hb_dense.rs: its products at the recipe's bits, below the release's; the rows whose hummingbird it is offer it,
        // `Support::hummingbird_dense`)
        if !sh.is_moe() {
            let b = hummingbird_expert_bits(sh.hidden);
            return (!one_gpu_hb && b < sh.release_bits).then_some((b, b));
        }
        let eb = hummingbird_expert_bits(sh.expert_width);
        if eb >= sh.expert_bits_released() {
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
    if d0.vendor == Vendor::Nvidia && !crate::machine::new_enough(d0.cc) {
        notes.push(crate::machine::too_old(&d0.name, d0.cc).0);
    }
    (backend, notes)
}

/// The plan for `sh` on `m`.
pub fn plan(sh: &Shape, m: &Machine, ask: Ask) -> Plan {
    // (the GPU with the most free memory; the first of equals)
    let Some(main) = (0..m.devices.len()).min_by_key(|&i| (std::cmp::Reverse(m.devices[i].free), i)) else {
        return host_plan(sh, m, ask, None);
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
        // (a dense model's hummingbird is its row's alone (`Support::hummingbird_dense`), whose models with experts take the experts' too)
        .filter(|n| *n != "hummingbird" || fam.map_or(sh.is_moe(), |f| f.hummingbird_dense() || sh.is_moe()))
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
        if same.len() > 1 && fam.is_none_or(|f| f.cuts_at(level)) {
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
    let chosen = choose_for(&options, max_ctx, ask.goal);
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
    /// The rate its memory is read at, bytes a second (`Device::rate_known`); 0 where nothing says, and stages are then cut by the GPUs' memory alone.
    pub rate: f64,
    /// The free memory of the computer this GPU is in, where the GPUs are of several computers (`Device::ram_free`, a cluster's machines); None: `host`'s.
    pub own_host: Option<u64>,
}

impl Target {
    pub fn of(d: &Device, ordinal: i32, host: Option<u64>) -> Target {
        Target { ordinal, name: d.name.clone(), cc: d.cc, total: d.total, free: d.free, host, cublas: d.cublas, rate: d.rate_known(), own_host: d.ram_free }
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

/// The experts of a layer a GPU holds whole where a plan spreads them so: how many, of `experts`, how many of them are copies beside its share, and the bytes of the
/// buffers their rows are exchanged by.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WideExperts {
    pub places: usize,
    pub experts: usize,
    pub copies: usize,
    pub room: u64,
}

/// How a plan spreads a model over several GPUs, and the experts the GPUs do not hold (the dynamic route's).
#[derive(Clone, Debug, PartialEq)]
pub struct Spread {
    /// The layers cut before each of `cuts` (ascending), stage k on GPU `devices[k]`; every layer across all `devices` where `across`.
    pub cuts: Vec<usize>,
    pub devices: Vec<i32>,
    pub across: bool,
    /// Every layer across the GPUs, their slices gathered by NCCL (`--collectives nccl`).
    pub nccl: bool,
    /// Each GPU holds whole experts of a layer, and not a slice of every one's rows (`--wide-experts`, src/dynamic/wide.rs).
    pub wide: Option<WideExperts>,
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
    /// Each of `devices`' bytes of the plan: its stage's weights, its share of the sequences' keys, values and states and its places of the experts (where
    /// `across`, each GPU's share: an estimate); empty where the plan does not count them a GPU. What `fit` prints a GPU (`placement_text`). The small tensors that
    /// are neither embedding nor head are in the first's and the last's, and once in the plan's weights (`sizing::Ends`).
    pub stage_bytes: Vec<u64>,
}

/// The name of the machine `--cluster SPEC` describes (`Machine::cluster`), by which `placement_text` words each GPU as a machine.
pub const CLUSTER_NAME: &str = "glyd cluster";

/// What `--cluster` takes, for a refusal.
pub const CLUSTER_FIX: &str = "Give each machine's free GPU memory in GiB, with its free computer memory after a colon where it is known: --cluster 16,16,24 or --cluster 16:32,24:64 (2 to 16 machines)";

impl Machine {
    /// The machines of a `glyd cluster` as one made-up machine to plan for (`glyd fit MODEL --cluster 16,16,24`): one NVIDIA GPU each with that much
    /// memory free, in order, no direct reach between them, each machine's free computer memory where the spec says it (`16:32`; else 32 GiB), the
    /// least of them the machine's own. The same description `glyd cluster up` gives the engine for the machines that joined.
    pub fn cluster(spec: &str) -> std::result::Result<Machine, String> {
        let mut gpus = Vec::new();
        let mut least = f64::INFINITY;
        for (k, part) in spec.split(',').map(str::trim).enumerate() {
            let (gpu, ram) = part.split_once(':').unwrap_or((part, "32"));
            let read = |t: &str, what: &str| {
                t.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|x| x.is_finite() && *x > 0.0 && *x <= 4096.0)
                    .ok_or(format!("machine {}: {what} {t:?} is not a number of GiB", k + 1))
            };
            let (gpu, ram) = (read(gpu, "GPU memory")?, read(ram, "computer memory")?);
            least = least.min(ram);
            gpus.push(serde_json::json!({"name": format!("machine {}", k + 1), "vendor": "nvidia", "cc": [8, 9], "total_gib": gpu, "free_gib": gpu, "cublas": true, "ram_free_gib": ram}));
        }
        if !(2..=16).contains(&gpus.len()) {
            return Err(format!("{} machines: a cluster is of 2 to 16", gpus.len()));
        }
        Machine::from_json(&serde_json::json!({"name": CLUSTER_NAME, "peer": false, "ram_free_gib": least, "gpus": gpus}).to_string())
    }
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

/// What a plan of one GPU does with the draft head a model has of its own (src/dynamic/follow.rs: it guesses each sequence's next tokens, which the next step checks).
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Head {
    /// The model has none, or it is not asked for (`--no-draft`).
    #[default]
    None,
    /// Loaded.
    Held(HeadPlan),
    /// Left out, and why in words: the model runs as it does without one.
    Left(String),
}

/// A draft head a plan loads (`Head::Held`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadPlan {
    /// Its weights and the work of its passes; its keys and values are among the plan's `kv`.
    pub bytes: u64,
    /// The most guesses a sequence takes in a step.
    pub guesses: usize,
    /// The guesses a step has room for beside the sequences' recurrent states, and the bytes of the place that each has for the states after it, among the plan's `kv`; 0 bytes: none, for their rows
    /// are held beside the states (`LoadPlan::notes`), or the model has no such states.
    pub places: usize,
    pub place: u64,
    /// The context each user has without the head, where nobody named one and the head took its room first (`sizing::head_first`). None: the context is what it is without a head.
    pub instead_of: Option<usize>,
    /// A block draft model of a checkpoint of its own in the head's place (src/dynamic/block.rs), which guesses for every user as the head does.
    pub block: bool,
}

impl Head {
    pub fn held(&self) -> Option<&HeadPlan> {
        match self {
            Head::Held(h) => Some(h),
            _ => None,
        }
    }

    /// What it takes of the GPU beside the plan's `kv`.
    pub fn bytes(&self) -> u64 {
        self.held().map_or(0, |h| h.bytes)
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
    /// The rows a pass has room for where it may hold several whole prompts, each at most a `chunk` of it (one of `PASSES`); 0: a pass is a chunk.
    pub pass: usize,
    /// All the weights as loaded, wherever they go, and what they are in bf16.
    pub weights: u64,
    pub bf16: u64,
    /// Keys, values, rings and states of `users` sequences of `context` tokens.
    pub kv: u64,
    /// The keys and values in the executor's 12-bit lossless pages (GLYD_KV=lossless asked for them, and they reserve no more than bf16 for this plan:
    /// `sizing::one_gpu_pages`), else bf16. The loader takes the plan's word (src/cli.rs `twelve_bit_pages`).
    pub kv12: bool,
    /// Of `kv`, what a server's sequences keep beside their recurrent states so that a step writes those once in several tokens (`sizing::with_notes`; src/dynamic/held_rows.rs). 0: the
    /// states are written at every step, or the model has none that it costs a step to move.
    pub notes: u64,
    /// Of `kv`, the places for the recurrent states after each guessed token of a server's only sequence (`sizing::with_notes`; src/dynamic/places.rs). 0: none, or of the room several share.
    pub places: u64,
    /// Activations and workspaces of the engine, and a draft model's memory.
    pub work: u64,
    pub draft: u64,
    /// The model's own draft head, of a model that has one.
    pub head: Head,
    /// Of `work`, the room in which a round of guessed tokens is checked and gone back in (`dynamic::guess_room`), which the loader makes at the start. 0 where the model needs none, where
    /// its own draft head follows the sequences (`head`: its guesses need the places counted there, and no round), where its replies are not to be guessed ahead, and where the GPU has it neither beside the conversations nor in what it keeps free (the start then says that no reply is guessed ahead).
    pub guesses: u64,
    /// What the GPU keeps free (`reserve_of`), and the free memory and the GPU the plan was made for.
    pub reserve: u64,
    pub free: u64,
    pub gpu: String,
    /// A mixture of experts' experts in the computer's memory (and the disk), a cache of them on the GPU.
    pub experts: Option<crate::offload::CachePlan>,
    /// The GPUs a model on the dynamic route is spread over (`free`, `work` and `reserve` are then the sums over them).
    pub spread: Option<Spread>,
    /// The tables read by rows its description holds on the host at every level and on every route (src/dynamic/tables.rs: the embedding's, the n-gram
    /// tables'), at the bytes they are stored in: the checkpoint's files mapped, the rows a pass reads in the page cache, locked where the load mode locks
    /// (`host_load`); no GPU holds them. Among `weights` (#970: a lossy level's plan left them out, and `lock` locked 39.1 GiB of Qwen4's that it
    /// did not count).
    pub tables: u64,
    /// The bytes of the token embedding on the GPU, lossless at every level, where its description reads it by rows on the host (`kinds::TableAt::Host`) and the plan has room left for it once
    /// everything else has its own (`sizing::with_embedding`): among `weights`, no longer among `tables`. 0: it is on the host, or is no such table.
    pub embed: u64,
    /// The bytes of the per-layer inputs' table by token on the GPU (`kinds::PerLayerIn::own`, Gemma 4's smallest sizes), as `embed`'s are: a step then need not wait for the token before it.
    pub layered: u64,
    /// The table of the parts the plan has the model by, where that is not the family's own for want of room (`parts::steps`, `sizing::rest_is_short`).
    pub rest: Option<crate::parts::Parts>,
    /// The other tables the same GPU holds the whole model by, for as many users, each with its longest context: longer than the plan's in fewer bits, shorter in more.
    pub rest_else: Vec<(crate::parts::Parts, usize)>,
    /// The table closer to the release by which the GPU holds the whole model for as many users where the plan's draft head is left out, with its longest context (`--no-draft --context`).
    pub rest_plain: Option<(crate::parts::Parts, usize)>,
    /// Of a plan with experts in the computer's memory that a longer context was chosen for: the context at which the GPU holds the whole model, which is faster.
    pub whole_at: Option<usize>,
    /// The bytes of the copies in bf16 that the products of a few rows by the smaller matrices read in the place of their codes (src/skinny/whole.rs), where they are asked for and the plan has room left for
    /// them once everything else has its own (`sizing::with_copies`). They are on the GPU besides `weights`, made there from the packs. 0: there are none.
    pub copies: u64,
}

impl LoadPlan {
    /// The GPU the plan loads its first layers on, which `run` and `serve` load it on and a check of the plan loads and measures it on: its first stage's where it
    /// spreads the model (`Spread::devices`), else the one the planner sized it for (`sized_for`, the ladder's choice of its candidate: the GPU with the most free
    /// memory), else the first.
    pub fn first_gpu(&self, sized_for: Option<&Placement>) -> i32 {
        self.spread.as_ref().and_then(|s| s.devices.first().copied()).or(sized_for.map(|p| p.first_gpu() as i32)).unwrap_or(0)
    }

    /// What guesses this model's tokens where it is no lookup, in words: a draft model, the one of its row's own kind (`support::Lossy::draft`) or a block draft model, or its own draft head.
    pub(crate) fn drafter(&self) -> &'static str {
        let row = crate::support::row_named(self.family);
        match row.and_then(|r| r.lossy.as_ref()) {
            _ if self.head.held().is_some_and(|h| h.block) => "draft model",
            // (no model of that row has a draft head of its own: what its plan leaves out is a draft model that was named)
            _ if row.is_some_and(|r| r.route.sizing == crate::support::Sizing::Dense) => "draft model",
            Some(l) if l.draft > 0 => "draft model",
            _ => "draft head",
        }
    }

    /// The weights the GPU holds: all of them but the tables read on the host, or all but those and the experts the computer's memory holds, and the
    /// expert cache; and the copies of some of them (`copies`).
    pub fn weights_on_gpu(&self) -> u64 {
        if let Some(s) = &self.spread {
            return s.gpu_bytes;
        }
        let own = self.weights.saturating_sub(self.tables);
        self.experts.map_or(own, |c| own.saturating_sub(c.host_bytes()) + c.gpu_bytes()) + self.copies
    }

    /// The plan with `tables` bytes of tables read by rows on the host (`tables`) besides its weights: a lossy level's, whose GPU's rule sizes the
    /// weights the GPU holds (`sizing::LevelOf::tables`).
    pub fn with_tables(self, tables: u64) -> LoadPlan {
        LoadPlan { weights: self.weights + tables, tables: self.tables + tables, ..self }
    }

    /// Everything the plan puts on the GPU, and the reserve.
    pub fn gpu_total(&self) -> u64 {
        self.weights_on_gpu() + self.kv + self.work + self.draft + self.head.bytes() + self.reserve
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
        let dense = self.spread.as_ref().map_or(0, |s| s.dense_bytes);
        self.ram_bytes() + dense + self.tables
    }

    /// What a load leaves in the computer's memory under a load mode's choice (#577): the host tier's pinned bytes, page-locked by the driver whatever the
    /// mode; its mapped tables, locked where the mode locks (`locked` counts these alone: the pinned bytes are `pinned`); and the page cache: the GPU's
    /// weights as read where they are not read past it, and the tables where they are not locked.
    pub fn host_load(&self, choice: crate::load_mode::Choice) -> crate::load_mode::HostLoad {
        let tables = self.tables;
        let pinned = self.host_tier() - tables;
        let locked = if choice.lock { tables } else { 0 };
        // (the weights read for the GPU: all but the host tier's and the disk tier's, which the experts' reads take past the cache in every mode)
        let for_gpu = self.weights.saturating_sub(self.host_tier()).saturating_sub(self.disk_bytes());
        // (and all of them where they are streamed: they come from no file here)
        let streamed = choice.mode == crate::load_mode::Mode::Stream;
        let page_cache = if choice.uncached || streamed { 0 } else { for_gpu } + if choice.lock { 0 } else { tables };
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
        let mut plan = serde_json::json!({
            "schema": SCHEMA, "model": model, "family": self.family, "level": self.level,
            "context": self.context, "users": self.users, "chunk": self.chunk,
            "gpu": self.gpu, "free_bytes": self.free,
            "weights_bytes": self.weights, "weights_on_gpu_bytes": self.weights_on_gpu(),
            "kv_bytes": self.kv, "kv_format": self.kv_format(), "work_bytes": self.work, "draft_bytes": self.draft,
            "reserve_bytes": self.reserve, "gpu_total_bytes": self.gpu_total(),
            "experts": experts,
            "spread": self.spread.as_ref().map(|s| {
                let mut v = serde_json::json!({
                    "cuts": s.cuts, "devices": s.devices, "across": s.across, "nccl": s.nccl, "coded": s.coded, "twelve": s.twelve,
                    "places": s.places, "experts_per_layer": s.experts_per_layer, "host_bytes": s.host_bytes, "host_per_stage": s.host_per_stage,
                });
                if let Some(w) = &s.wide {
                    v["wide_experts"] = serde_json::json!({"places": w.places, "experts": w.experts, "copies": w.copies, "room_bytes": w.room});
                }
                // (the tables read by rows on the host, where a description holds any there: the other plans read as they did before the field; the
                // plan's own `tables_bytes` says them of a plan with no spread too)
                if self.tables > 0 {
                    v["tables_bytes"] = self.tables.into();
                }
                // (a dense model's last layers in the computer's memory, `Spread::dense_only`: as above, the other plans read as they did)
                if s.dense_only() {
                    v["dense_layers"] = s.dense.into();
                    v["dense_bytes"] = s.dense_bytes.into();
                    v["host_own_bytes"] = host_own(s.dense_bytes).into();
                }
                v
            }),
        });
        // (the tables read by rows on the host, of every plan that has any: the other plans read as they did before the field)
        if self.tables > 0 {
            plan["tables_bytes"] = self.tables.into();
        }
        // (the token embedding on the GPU in the host's place, where the plan has room for it: the other plans read as they did before the field)
        if self.embed > 0 {
            plan["embedding_on_gpu_bytes"] = self.embed.into();
        }
        if self.layered > 0 {
            plan["layer_table_on_gpu_bytes"] = self.layered.into();
        }
        // (the copies of the smaller matrices, where there are any: as above)
        if let Some(ctx) = self.whole_at {
            plan["whole_on_gpu_context"] = ctx.into();
        }
        if self.copies > 0 {
            plan["unpacked_copies_bytes"] = self.copies.into();
        }
        // (the notes kept beside recurrent states, where the plan has room for them: the other plans read as they did before the field)
        if self.notes > 0 {
            plan["state_notes_bytes"] = self.notes.into();
        }
        if self.places > 0 {
            plan["guess_states_bytes"] = self.places.into();
        }
        // (the draft head of a model that has one, or the draft model that follows a server's users: the other plans read as they did before the field)
        let field = self.drafter().replace(' ', "_");
        match &self.head {
            Head::None => {}
            Head::Held(h) => {
                plan[&field] = serde_json::json!({"bytes": h.bytes, "guesses": h.guesses, "places": h.places, "place_bytes": h.place});
                if let Some(ctx) = h.instead_of {
                    plan[&field]["context_without"] = ctx.into();
                }
            }
            Head::Left(why) => plan[&field] = serde_json::json!({"left_out": why}),
        }
        plan.to_string()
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
            "{} level, {} tokens of context{}: {} of weights on the GPU, {} of cache ({}{}), {} for the engine's work{}, {} kept free; {} of the {}'s {} free",
            self.level,
            self.context,
            if self.users > 1 { format!(" for each of {} users", self.users) } else { String::new() },
            gb(self.weights_on_gpu()),
            gb(self.kv),
            if self.kv12 { "keys and values in 12-bit pages" } else { "keys and values in bf16" },
            if self.notes > 0 {
                format!(", {} MiB of it for notes that save writing the recurrent states at every step", self.notes >> 20)
            } else if self.places > 0 {
                format!(", {} MiB of it for the recurrent states after guessed tokens", self.places.div_ceil(1 << 20))
            } else {
                String::new()
            },
            gb(self.work),
            if self.draft > 0 { format!(", {} for the draft model", gb(self.draft)) } else { String::new() },
            gb(self.reserve),
            gb(self.gpu_total()),
            self.gpu,
            gb(self.free),
        );
        if self.pass > 0 {
            s += &format!("; several prompts a pass, up to {} tokens of each", self.chunk);
        }
        if let Some(sp) = &self.spread {
            s += &if sp.across {
                format!("; every layer across GPUs {:?}", sp.devices)
            } else {
                let mut b = vec![0];
                b.extend(&sp.cuts);
                format!("; stages from layer {:?} on GPUs {:?}", b, sp.devices)
            };
            if let Some(w) = &sp.wide {
                s += &format!(
                    ", {} whole experts a layer of {} on each, {} of them beside its share ({} for the exchange of their rows)",
                    w.places,
                    w.experts,
                    w.copies,
                    gb(w.room)
                );
            }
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
            if sp.coded {
                s += ", FP8 matrices coded";
            }
        }
        if self.tables > 0 {
            s += &format!("; its tables read by rows ({}) from the checkpoint's files", gb(self.tables));
        }
        if self.embed > 0 {
            s += &format!("; its token embedding ({}, lossless) on the GPU, where there is room for it", gb(self.embed));
        }
        if self.layered > 0 {
            s += &format!("; its per-layer table ({}, lossless) on the GPU, where there is room for it", gb(self.layered));
        }
        if self.copies > 0 {
            s += &format!("; its smaller matrices once more in 16 bits ({}), where there is room for them", gb(self.copies));
        }
        match &self.head {
            Head::None => {}
            Head::Held(h) => {
                s += &format!("; its {} ({})", self.drafter(), gb(h.bytes));
                if h.places > 0 {
                    // (a model without recurrent states takes nothing for them: neither places nor notes)
                    let (what, room) = match (h.place, self.notes) {
                        (0, 0) => ("room", String::new()),
                        (0, _) => ("room", " (in the notes)".to_string()),
                        (place, _) => ("places", format!(" ({} of the cache)", gb(h.places as u64 * place))),
                    };
                    s += &format!(", with {what} for up to {} guesses a step{room}", h.places);
                }
                if let Some(ctx) = h.instead_of {
                    s += &format!(
                        ", loaded before the context took the memory: each user has {} tokens and not {ctx} (--context {ctx} gives them, without the {})",
                        self.context,
                        self.drafter()
                    );
                }
            }
            Head::Left(why) => s += &format!("; without its {}: {why}", self.drafter()),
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
            if let Some(ctx) = self.whole_at {
                s += &format!("; --context {ctx} has the whole model on the GPU, which is faster");
            }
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
    let (embed, dense) = sh.read_whole();
    let weights = ((sh.head.max(if sh.head == 0.0 { embed } else { 0.0 }) + dense) * bits + sh.routed_active() * chosen * ebits) / 8.0;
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
        + sh.row_layers as f64 * TABLE_LAYER_S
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
    (d.tflops > 0.0).then(|| 1.0 / d.consts.token_s(2.0 * (sh.read_whole().1 + sh.routed_active()), sh.layers as f64, attn_bytes(sh, n), d.rate()))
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
    let step =
        c.floor_s(sh.layers as f64, sh.hidden as f64, users as f64, if on_gpus { sh.moe_layers as f64 } else { 0.0 }) + sh.row_layers as f64 * TABLE_LAYER_S;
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
            + 0.1e-3 * (n - 1.0)
            + if sp.nccl { crate::nccl::step_s(sh.layers, sp.devices.len()) } else { 0.0 };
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
        "weight_bytes": w, "kv_bytes": kv, "layers": sh.layers, "hidden": sh.hidden, "prompt_flops": 2.0 * (sh.read_whole().1 + sh.routed_active()),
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

impl StepKind {
    /// Its name in `fit --json`.
    pub fn name(self) -> &'static str {
        match self {
            StepKind::ShorterContext => "shorter_context",
            StepKind::ExpertsInRam => "experts_in_ram",
            StepKind::DenseInRam => "dense_in_ram",
            StepKind::LowerLevel => "lower_level",
        }
    }
}

/// The slowest that `glyd code` offers a model at, or loads one at with no question, tokens a second as the planner says them. An edit with a word on it is about a
/// thousand tokens, which is a minute at this speed, and a task has several of them.
pub const AGENT_PACE: f64 = 15.0;

/// Whether `glyd code` takes a step of the ladder (`kind`: `StepKind::name`) without the user's yes: one that nobody is asked about (`asked`), or part of the experts in
/// the computer's memory at a cost that the planner knows (`priced`), where the plan keeps `AGENT_PACE` all the same (`pace`: its tokens a second). Whole layers there,
/// and a lower level, are the user's to take. It is read of the plan that `glyd code` makes, and again of the one that its server then loads (`Ladder::for_an_agent`).
pub fn taken_for_an_agent(kind: &str, asked: bool, priced: bool, pace: Option<f64>) -> bool {
    !asked || kind == StepKind::ExpertsInRam.name() && priced && pace.is_some_and(|p| p >= AGENT_PACE)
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

    /// Whether `glyd code` takes every step of it with no question (`taken_for_an_agent`), its plan at `pace` tokens a second (`pace_of`).
    pub fn for_an_agent(&self, pace: Option<f64>) -> bool {
        self.steps.iter().all(|s| taken_for_an_agent(s.kind.name(), s.confirm, !s.unpriced, pace))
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
                "kind": s.kind.name(),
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
    // (a dense model's hummingbird directory: its matrices, src/hb_dense.rs)
    let dense = crate::hb_dense::DenseDir::open(std::path::Path::new(levels::split_tag(model).0)).ok().flatten().is_some();
    let bits = match l.bits.strip_suffix(" on experts") {
        Some(b) => format!("its {} at {b} bits", if dense { "matrices" } else { "experts" }),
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
    // (a dense model's hummingbird is taken where it is named alone, `sizing::dense_hb_by_name`, and a release's whose directory its first run makes and has
    // not made, `sizing::hb_unmade` (`run` with no level named does not start that pass of its own accord, and `fit` chooses it only where named): no step
    // down to it, nor a lower level told of it. On an 8 GB card with no other level loading, the ladder said Qwen4 loaded at hummingbird after a yes, where
    // `fit`'s plan said none fits and `run` refused)
    let by_name = asked != "hummingbird" && (sizing::dense_hb_by_name(model, fam) || sizing::hb_unmade(model, fam));
    let levels: Vec<&'static str> = fam.levels_now(model).into_iter().filter(|l| *l != "hummingbird" || !by_name).collect();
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
                            "experts in the computer's memory: {} there, a cache of them on the GPU{}",
                            crate::ui::gib(lp.ram_bytes() + lp.disk_bytes()),
                            lp.whole_at
                                .map_or(String::new(), |c| format!(", for {} tokens of context (--context {c} has the whole model on the GPU)", lp.context))
                        ),
                        cost_pct: cost,
                        unpriced: copied,
                        // (and where the experts the GPU does not hold are copied in, not computed by the CPU: the cost above is the planner's model
                        // of the computing host, which a copying one does not keep to, so it is no ground to take the step unasked). Nobody is asked where the GPU holds the model with a short context: it
                        // loads either way, and the longer one is the planner's own choice
                        confirm: (cost > CONFIRM_COST_PCT || copied) && lp.whole_at.is_none(),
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
    let held = lp.tables as f64;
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

/// The option that a plan takes of `options` for a model of the row `fam` (`family`: its config's) that has `most` tokens of context, `asked` the context named: a GGUF as the file has it (`own`) by its rule
/// (`roomier_than_own`), any other by the goal's.
fn taken(
    options: &[Candidate],
    fam: &crate::support::Support,
    family: Option<crate::support::Family>,
    (most, asked): (usize, Option<usize>),
    goal: Goal,
    own: bool,
) -> Option<Candidate> {
    let most_of = fam.max_ctx.unwrap_or(usize::MAX);
    let max_ctx = asked.unwrap_or(fam.default_ctx.unwrap_or(TARGET_CTX).min(most)).min(most_of);
    // (as many as the model has, not the row's default, which is what the file as it is falls back to)
    own.then(|| roomier_than_own(options, most.min(most_of), &|l| crate::gguf_held::close(family, l))).flatten().or_else(|| choose_for(options, max_ctx, goal))
}

/// The option taken in the place of a GGUF as the file has it (the lossless level's of `options`), where that leaves a user less than `sizing::REST_CTX` tokens and another level has them: the first that the
/// ladder takes of those that are known to be close to the file (`close`): a short true answer is better than a long other one. None where the file as it is has them, or nothing such has.
fn roomier_than_own(options: &[Candidate], max_ctx: usize, close: &dyn Fn(&str) -> bool) -> Option<Candidate> {
    let least = sizing::REST_CTX.min(max_ctx);
    let own = options.iter().find(|o| o.level == "penguin" && o.placement.is_some())?;
    let whole = |o: &&Candidate| matches!(o.placement, Some(Placement::Gpu(_) | Placement::Split(_)));
    let roomy: Vec<Candidate> = options.iter().filter(whole).filter(|o| o.context >= least && close(o.level)).cloned().collect();
    (own.context < least).then(|| choose(&roomy, max_ctx)).flatten()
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

/// Where it is kept. (A ready-made download is its release at its level here too, whichever of the two names was given.)
fn memo_file(root: &std::path::Path, model: &str, level: &str, gpu: &str) -> std::path::PathBuf {
    memo_under(root, &crate::config::ident(crate::levels::split_tag(model).0).0, level, gpu)
}

fn memo_under(root: &std::path::Path, repo: &str, level: &str, gpu: &str) -> std::path::PathBuf {
    let slug: String =
        format!("{}-{level}-{gpu}", crate::cli::short_name(repo)).chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '_' }).collect();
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
    // (before 0.50.0 a ready-made download's was under its own name)
    let kept = std::fs::read_to_string(memo_file(root, model, level, gpu));
    let kept = kept.or_else(|_| std::fs::read_to_string(memo_under(root, crate::levels::split_tag(model).0, level, gpu)));
    serde_json::from_str(&kept.ok()?).ok()
}

/// How long the start took that has just ended, kept with the plan that loaded (`watch_in`'s), for `glyd tune` to say how long its starts will take.
pub fn note_start(seconds: f64) {
    note("start_s", serde_json::json!((seconds * 10.0).round() / 10.0));
}

/// The folder `files` the start's model was read from, kept beside it.
pub(crate) fn note_files(files: &str) {
    note("files", files.into());
}

/// The folder of the last start of `model` at `level` on the GPU `gpu` (`note_files`).
pub(crate) fn last_files(model: &str, level: &str, gpu: &str) -> Option<String> {
    Some(recall_in(&crate::store::cache_root(), model, level, gpu)?["files"].as_str()?.to_string())
}

fn note(key: &str, value: serde_json::Value) {
    let Some(file) = WATCH.lock().ok().and_then(|g| g.as_ref().map(|w| w.file.clone())) else { return };
    let Some(mut v) = std::fs::read_to_string(&file).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()) else { return };
    v[key] = value;
    let _ = std::fs::write(&file, v.to_string());
}

/// How long the last start of `model` at `level` on the GPU `gpu` took here, in seconds (`note_start`).
pub fn last_start(model: &str, level: &str, gpu: &str) -> Option<f64> {
    recall_in(&crate::store::cache_root(), model, level, gpu)?["start_s"].as_f64()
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

/// What this computer's GPU `ordinal` reads its memory at and the rates beside it: kept from its first use here, else measured now (`rates_in`); None where
/// `GLYD_NO_PROBE` is set, or they cannot be measured.
pub fn probed(name: &str, ordinal: i32) -> Option<Probed> {
    if std::env::var_os("GLYD_NO_PROBE").is_some() {
        return None;
    }
    let measure = || {
        // (an Apple GPU's memory is the computer's: one rate, a product's over its matrix)
        if let Some(r) = crate::runtime::metal::read_rate() {
            return Some(Probed { stream_gbs: r / GB, link_gbs: r / GB, ram_gbs: r / GB });
        }
        crate::costs::probe_rates(ordinal).ok().map(|r| Probed { stream_gbs: r.vram / GB, link_gbs: r.link / GB, ram_gbs: r.ram / GB })
    };
    rates_in(&crate::store::cache_root(), name, ordinal, &measure)
}

/// `Device::rate_known` of this computer's `gpu`.
fn rate_here(gpu: &crate::dev::Gpu) -> f64 {
    let vendor = crate::vendor::here().vendor;
    let mut d = Device::listed(gpu.name.clone(), vendor, gpu.cc, gpu.total, gpu.free, gpu.driver);
    d.stream = probed(&gpu.name, gpu.ordinal).map(|r| r.stream_gbs);
    d.rate_known()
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
        drafted: plan.draft > 0 || plan.head.held().is_some_and(|h| h.block),
        unmodelled,
        copied,
    })
}

/// On a model's first load on a GPU (no reply kept with its plan yet: `watch_in`'s), one reply timed right after the load and kept as its first run: a prompt of
/// up to 512 tokens and 33 made. From then on `fit`, `run` and `serve` predict this model on this GPU from what it measured, not from its class's figures.
pub fn first_use(e: &mut dyn crate::conv::Gen, vocab: usize) {
    // (an embedding model or a reranker writes no reply)
    if crate::runtime::context::Context::current().embedding.get().is_some() {
        return;
    }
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

/// Replies of one person that `glyd tune` timed with the setup `a` (`glyd fit`'s words for it), at `speeds` tokens a second, kept with the setup's plan as a run's own are: a server
/// of several places keeps none.
pub(crate) fn tried(a: &crate::args::Args, speeds: &[f64]) {
    // (a short question and as long a reply as `tune` asks for)
    const ASKED: (usize, usize) = (64, 256);
    let Ok(f) = planned(a) else { return };
    let Some(lp) = f.plan.chosen.and_then(|c| c.load) else { return };
    let Some(w) = watch_of(&crate::store::cache_root(), &f.model, &lp, f.shape, f.machine) else { return };
    speeds.iter().filter(|x| **x > 0.0).for_each(|x| keep(&w, ASKED.0, 0.0, ASKED.1, (ASKED.1 - 1) as f64 / x));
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

pub(crate) fn gb(b: u64) -> String {
    format!("{:.1} GiB", b as f64 / GIB)
}

fn where_(p: &Placement, m: &Machine) -> String {
    match p {
        Placement::Cpu => format!("the CPU ({} cores), every weight in RAM", m.cores),
        Placement::Metal { .. } => "the Mac's GPU (Metal), every weight in the memory it shares with the CPU".to_string(),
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
            // (the CPU backend's or a Mac's GPU's: what it holds of the computer's memory, and no speed)
            if let Some(f) = &c.host {
                s += &format!("  {}: {} left of {} free\n", f.text(), gb(m.ram_free.saturating_sub(f.need() - f.margin)), gb(m.ram_free));
            }
            match c.unmodelled {
                Some(why) if why == CPU_UNMODELLED || why == METAL_UNMODELLED => s += &format!("  speeds: {why}\n"),
                Some(why) if why == WIDE_UNMODELLED => s += &format!("  speeds: no estimate: {why}\n"),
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
        if p.chosen.as_ref().is_none_or(|c| !matches!(c.placement, Some(Placement::Metal { .. }))) {
            s += &format!("({CPU_SPEED_WORDS})\n");
        }
        if p.chosen.as_ref().is_some_and(|c| matches!(c.placement, Some(Placement::Metal { slow: true }))) {
            s += &format!("{}\n", slow_words(&crate::cli::short_name(model)));
        }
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

/// The GPUs `--devices` names (`--devices 2`, `--devices 0,1`): the command runs on these alone, a model that one GPU holds on the first of them
/// with room, one that none holds cut over them. None: every GPU the driver shows. Err, in words, where the flag is not a list of numbers.
pub(crate) fn devices_asked(a: &crate::args::Args) -> Result<Option<Vec<i32>>, crate::ui::Refusal> {
    let Some(v) = a.flag("devices") else { return Ok(None) };
    let list: Option<Vec<i32>> = v.split(',').map(|x| x.trim().parse::<i32>().ok().filter(|d| *d >= 0)).collect();
    match list {
        Some(l) if !l.is_empty() => Ok(Some(l)),
        _ => Err(crate::ui::Refusal::new(
            format!("--devices {v}: not a list of GPUs"),
            "Name GPUs by their numbers as nvidia-smi shows them: --devices 0, or --devices 0,1",
        )),
    }
}

/// What the loaders' sizing is given of a machine: its main GPU's number, that GPU as a target, the GPUs the dynamic route uses (Turing or newer) and whether they reach
/// each other directly (the driver's word for this computer's GPUs asked, else the machine's own: `Machine::peer`).
#[allow(clippy::type_complexity)]
pub(crate) fn sizing_inputs(a: &crate::args::Args, machine: &Machine, probed: bool) -> Option<(usize, Target, Vec<Target>, Box<dyn Fn(&[i32]) -> bool>)> {
    // (the GPUs `--devices` names alone, as `run` and `serve` look at them)
    let asked = devices_asked(a).ok().flatten();
    let named = |i: usize| asked.as_ref().is_none_or(|l| l.contains(&(i as i32)));
    let main = (0..machine.devices.len()).filter(|&i| named(i)).min_by_key(|&i| (std::cmp::Reverse(machine.devices[i].free), i))?;
    let target = Target::of(&machine.devices[main], main as i32, Some(machine.ram_free));
    // (the dynamic route's GPUs: NVIDIA's of Turing or newer, and a planned backend's (AMD's, Apple's), planned as the lossy route plans them on `target`.
    // An Apple GPU's compute capability is none (0.0): left out, the route counted no GPU of an Apple machine, and said penguin's "0 GPUs here have
    // 0.0 GiB free" and hummingbird's "0.0 GiB of memory is free" under a header listing the GPU and its free memory)
    let devs: Vec<Target> = machine
        .devices
        .iter()
        .enumerate()
        .filter(|(i, d)| named(*i) && (crate::machine::new_enough(d.cc) || d.vendor != Vendor::Nvidia))
        .map(|(i, d)| Target::of(d, i as i32, Some(machine.ram_free)))
        .collect();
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
    // (a cluster's machines as the daemons give them (`--machine`), planned as `--cluster`'s: `sizing::marked`)
    let clustered = (machine.name == CLUSTER_NAME && !a.has("cluster")).then(|| a.with(&["cluster"], String::new()));
    let a = clustered.as_ref().unwrap_or(a);
    let (main, target, devs, reach) = sizing_inputs(a, machine, probed)?;
    let tries: Vec<&'static str> = match level {
        Some(l) => vec![l],
        None => dense_levels(fam, model, sh.is_moe()),
    };
    let (mut refusals, mut options, mut sized) = (Vec::new(), Vec::new(), false);
    for l in tries {
        // (the hummingbird level of a release whose directory its first run makes, not made yet: where that run cannot make it here (no level of the release
        // loads for the pass that counts its experts' use: `sizing::hb_make`), the level does not load here, and is said so, not planned from the directory
        // it would make)
        let unmakeable = || {
            (l == "hummingbird" && sizing::hb_unmade(model, fam))
                .then(|| sizing::hb_make(model, config, &devs, &target, &reach, machine.cores).err())
                .flatten()
                .map(|r| crate::ui::Refusal { what: format!("its first run at this level makes its hummingbird directory here, and cannot: {}", r.what), ..r })
        };
        match sizing::size(a, model, config, l, &devs, &target, &reach, users).and_then(|p| match (p, unmakeable()) {
            (Some(_), Some(r)) => Err(r),
            (p, _) => Ok(p),
        }) {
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

/// The levels `fit` lists of `model` (`Support::levels_now`): a row whose hummingbird is made here by the dense loader (`Support::hummingbird_dense`) lists
/// it for a dense model (its matrices coded) and for one with experts (its routed experts coded, src/hb_pack.rs) alike.
fn dense_levels(fam: &crate::support::Support, model: &str, _moe: bool) -> Vec<&'static str> {
    fam.levels_now(model)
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
    let moe = Shape::from_model(config).is_ok_and(|s| s.is_moe());
    for l in dense_levels(fam, model, moe) {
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
    // (a dense model's hummingbird directory's coded matrices are files of their own too: src/hb_dense.rs)
    let hbd = crate::hb_dense::DenseDir::open(std::path::Path::new(levels::split_tag(model).0)).ok().flatten();
    Ok(match crate::sizes::Table::find(model) {
        Some(t) => {
            let mut sh = sh.with_table(&t).with_tables(&t, &crate::dynamic::tables::ngram_names(config));
            let by_token = crate::runtime::describe::described(config).ok().and_then(|d| d.desc.embed.per_layer).filter(|p| p.own);
            sh.row_layers = by_token.map_or(0, |p| p.layers);
            match (&hb, &hbd) {
                (Some(hb), _) => sh.with_hb_experts(hb),
                (None, Some(d)) => sh.with_hb_dense(d),
                (None, None) => sh,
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
    unmodelled_in(&*crate::runtime::describe::described(config).ok()?)
}

/// `unmodelled_of` of a model's description (`fit` has it already).
fn unmodelled_in(d: &crate::runtime::describe::Described) -> Option<&'static str> {
    use crate::runtime::kinds::{Body, IndexForm, Mixer};
    let dash = |b: &crate::runtime::kinds::Block| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, IndexForm::Dash(_))));
    // (a text diffusion model: the figures are of a pass that writes one token)
    if d.steps.is_some() {
        return Some(BLOCKS_UNMODELLED);
    }
    d.desc.blocks.iter().any(dash).then_some(DASH_UNMODELLED)
}

/// `unmodelled_of`'s reason for a text diffusion model.
pub const BLOCKS_UNMODELLED: &str =
    "it writes a block of tokens at a time over several passes, as many as the text needs, and the planner's figures are of a token a pass";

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

impl Planned {
    /// Why the plan has its keys and values in bf16 where the 12-bit lossless pages are asked for (`--kv lossless`), in words. None: they are not asked for, the plan
    /// has them, or there is no plan.
    pub(crate) fn why_bf16(&self, a: &crate::args::Args) -> Option<String> {
        if !sizing::twelve_pages(a) {
            return None;
        }
        if self.machine.devices.is_empty() {
            return Some("only an NVIDIA GPU keeps them so".into());
        }
        let lp = self.plan.chosen.as_ref()?.load.as_ref().filter(|lp| !lp.kv12)?;
        Some(if self.shape.kv12_rings.is_empty() {
            "the model's kind of attention has no such form".into()
        } else if lp.draft > 0 {
            "a draft model runs beside it (--no-draft leaves it out)".into()
        } else if lp.spread.as_ref().is_some_and(|s| s.devices.len() > 1) {
            "the model is spread over several GPUs".into()
        } else {
            let users = if lp.users == 1 { "one request at a time".to_string() } else { format!("{} requests at once", lp.users) };
            format!("with a chat length of {} tokens and {users} it saves no memory", crate::term::grouped(lp.context))
        })
    }

    /// What the chosen plan's load commits of Windows' memory for programs, and that memory as it is (`room::of_a_plan`): of this computer's own plan alone.
    pub(crate) fn programs(&self, a: &crate::args::Args) -> Option<(u64, crate::room::Programs)> {
        if a.has("machine") || a.has("cluster") {
            return None;
        }
        let load = self.plan.chosen.as_ref()?.load.as_ref()?;
        let main = sizing_inputs(a, &self.machine, true).map(|(main, ..)| (main as i32, self.machine.devices[main].free));
        crate::room::of_a_plan(load, main)
    }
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
    /// The release's published codes packs where its hummingbird level is one (`ExpertCache::Codes`): each pack's folder and its meta.json in the
    /// recorded form (`sizing::codes_meta`: tests/fixtures/qwen4x_packs.json's `packs`), which the plan reads in memory as `fit` reads the Hub's.
    pub packs: Option<serde_json::Value>,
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

/// The first of `items` with the most of `key`: of GPUs with equal room the lowest numbered, the one `machine::pick` gives a run, so that a plan for eight
/// equal GPUs puts a model one GPU holds on GPU 0 at every level (`Iterator::max_by_key` gives the last of equals: GPU 7).
pub(crate) fn first_most<T, K: Ord>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> K) -> Option<T> {
    let mut best: Option<(T, K)> = None;
    for x in items {
        let k = key(&x);
        if best.as_ref().is_none_or(|(_, b)| k > *b) {
            best = Some((x, k));
        }
    }
    best.map(|(x, _)| x)
}

/// The GPUs of a refusal and the memory they have free (`free`, said): "the GPU here has 15.2 GiB free" of one, "the 8 GPUs here have 640.0 GiB free"
/// of several.
pub(crate) fn gpus_free_words(n: usize, free: &str) -> String {
    if n == 1 {
        format!("the GPU here has {free} free")
    } else {
        format!("the {n} GPUs here have {free} free")
    }
}

/// The name the model of the folder `model` was given by, its level's tag aside (`ORG/NAME-GGUF:Q4_K_M`, `ORG/NAME-GPTQ`), where `model` is a folder of the
/// cache that stands for a model given otherwise (`note_folder`), with or without a level's tag; else None.
pub(crate) fn given_name(model: &str) -> Option<String> {
    let path = levels::split_tag(model).0;
    let s = STANDS_FOR.lock().ok()?;
    let found = s.iter().find(|(f, _)| f == model).or_else(|| s.iter().find(|(f, _)| levels::split_tag(f).0 == path));
    found.map(|(_, g)| crate::others::without_level(g).to_string())
}

/// What a line a user reads (the start lines of `run`, `serve` and `prepare`, their refusals) calls MODEL: the name it was given by where a folder of the
/// cache stands for it (`given_name`: a Hub id and its file's tag), never that folder, which is a path under the home folder; a file or a directory given by
/// its path, its last part (`levels::short_name`); a Hub id, the name after its org.
pub(crate) fn said_name(model: &str) -> String {
    match given_name(model) {
        Some(g) if !std::path::Path::new(&g).exists() => g,
        Some(g) => levels::short_name(&g),
        None => levels::short_name(model),
    }
}

/// MODEL as a user types it again with a level's tag (`Name a level to hold it: MODEL:kestrel`): the name it was given by where a folder of the cache stands
/// for it (`given_name`: `ORG/NAME-GGUF:Q4_K_M` takes `:kestrel` after its file's tag), else MODEL, its home folder written `~` (`os::tilde`).
pub(crate) fn typed_name(model: &str) -> String {
    let m = levels::split_tag(model).0;
    given_name(model).unwrap_or_else(|| crate::os::tilde(std::path::Path::new(m)))
}

/// The folder that stands for the model given as `name` (`note_folder`), where it was given so; else None.
pub(crate) fn folder_for(name: &str) -> Option<String> {
    STANDS_FOR.lock().ok()?.iter().find(|(_, g)| g == name).map(|(f, _)| f.clone())
}

/// What `fit` calls MODEL: the name it was given where a folder of the cache stands for it (its level's tag aside), else MODEL.
fn shown_name(model: &str) -> String {
    GIVEN_NAME.with(|g| g.borrow().as_deref().map(|n| crate::others::without_level(n).to_string())).unwrap_or_else(|| model.to_string())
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

/// The GPUs a look at them gave: none on a computer with no driver, or whose driver shows none; the driver's error where one is there and could not be read.
fn gpus_read(seen: crate::ffi::Result<Vec<crate::dev::Gpu>>) -> crate::ffi::Result<Vec<crate::dev::Gpu>> {
    seen.or_else(|e| if e.no_gpu() { Ok(Vec::new()) } else { Err(e) })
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
    sizing::kv_check(a)?;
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
    // (how a Mac's GPU holds that level: `metal_choice`)
    let held = HostWeights::of(layout.unwrap_or(crate::weights::Layout::Tiered), packed.is_some(), true);
    let described = given_release(None).and_then(|g| g.machine.clone());
    // (#194: `--cluster SPEC`, the machines of a `glyd cluster` planned for before they are joined: one GPU each, no direct reach between them)
    if a.flag("cluster").is_some() && a.flag("machine").is_some() {
        return Err(Refusal::new("--cluster and --machine: one or the other", "--cluster 16,16,24 plans for machines; --machine NAME for one computer"));
    }
    let machine = match a.flag("machine") {
        None if a.flag("cluster").is_some() => {
            Machine::cluster(a.flag("cluster").unwrap_or_default()).map_err(|e| Refusal::new(format!("--cluster: {e}"), CLUSTER_FIX))?
        }
        // (the CPU backend asked for: this computer's memory and cores, no GPU looked at)
        None if device_asked(a)?.is_some_and(RunsOn::in_host) => Machine::cpu_only(),
        // (a GPU that could not be read is refused in run's words)
        None => Machine::read().map_err(|e| crate::cli::unusable(&e))?,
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
    let machine = if device_asked(a)?.is_some_and(RunsOn::in_host) { Machine { devices: Vec::new(), ..machine } } else { machine };
    // (a GPU the machine does not have, named: refused, as `run` refuses it)
    if let Some(d) = devices_asked(a)?.and_then(|l| l.into_iter().find(|&d| !machine.devices.is_empty() && d as usize >= machine.devices.len())) {
        let last = machine.devices.len() - 1;
        return Err(Refusal::new(
            format!("--devices names GPU {d}: {} has {}", machine.name, if last == 0 { "GPU 0 alone".into() } else { format!("GPUs 0 to {last}") }),
            "Name GPUs by their numbers as nvidia-smi shows them: --devices 0, or --devices 0,1",
        ));
    }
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
    let mut sh = sh;
    // (a model a lowering runs only within the positions where its indexers keep every key, `dynamic::lower::whole_within`: its longest context here
    // is those positions, a longer one is refused below in the words of any context past a model's, and the plan says why)
    let described = crate::runtime::describe::described(&config).ok();
    sh.unmodelled = described.as_deref().and_then(unmodelled_in);
    let whole = described.as_deref().and_then(crate::dynamic::lower::whole_within);
    if let Some(most) = whole {
        sh.max_ctx = sh.max_ctx.min(most);
    }
    let context: Option<usize> = a.flag("context").map(|c| c.parse()).transpose().map_err(|_| Refusal::new("--context takes a number", "--context 8192"))?;
    crate::support::context_check(&name, fam, sh.max_ctx, context)?;
    let users: usize = a.num("users", 1usize)?;
    let positions = crate::tune!("GLYD_FIT_POSITIONS").and_then(|v| v.parse().ok()).unwrap_or(0);
    // (#194: what the plan is for, where no level is named: a level that is named is held whatever the goal)
    let goal = Goal::of(a)?;
    let ask = Ask { level, context, users, family: Some(fam), qat: levels::is_qat(model), positions, goal };
    // (this computer's Apple GPU where it runs the model: planned in the computer's memory, within the GPU's working-set limit)
    // (a machine or a cluster that is described is planned for as it is said, whatever this computer has)
    let here = a.flag("machine").is_none() && a.flag("cluster").is_none();
    let metal = if here { metal_choice(a, &config, held)? } else { None };
    let mut machine = match &metal {
        Some(g) => Machine { devices: Vec::new(), ram_free: crate::runtime::metal::budget(g, machine.ram_free), ..machine },
        None => machine,
    };
    // (the CPU's backend and a Mac's GPU keep them as they are, whatever is asked)
    let sh = if !machine.devices.is_empty() && takes_twelve(a, &sh) { sh.in_twelve() } else { sh };
    // (a GGUF as the file has it whose products of a few rows read it at the pace of the packs, `skinny::gguf_here`: at their share of the memory's rate, not the lossless layout's,
    // and the file's own bits a weight, not that layout's)
    let own = crate::gguf_held::of(std::path::Path::new(model)).filter(|h| level.is_none() && !sh.is_moe() && h.few_rows());
    if let Some((bf16, held)) = own.and_then(|_| sizing::dense_held(model, &config)).map(|s| s.all).filter(|a| a.0 > 0) {
        let bits = held as f64 * 16.0 / bf16 as f64;
        for d in machine.devices.iter_mut().filter(|d| crate::skinny::gguf_here(d.cc, d.sms)) {
            d.consts.wl = d.consts.w * bits / sizing::bits(crate::weights::Layout::Tiered);
        }
    }
    let sh = if metal.is_some() { metal_shape(&sh, &config, Some(std::path::Path::new(model)).filter(|p| p.is_dir())) } else { sh };
    // (a pass bounded by construction: a model and context whose one-token pass is too long on the Apple GPU is refused, as `run` refuses it)
    if let (Some(_), Some(d)) = (&metal, &described) {
        let ctx = context.unwrap_or(crate::runtime::cpu::CPU_CTX).min(sh.max_ctx);
        if let Err(e) = crate::runtime::metal::PassCost::of_shape(&d.desc, &sh).chunk(ctx, 512) {
            return Err(Refusal::unsupported(format!("{name} on the Metal backend: {}", e.msg), "A shorter context (--context), or --device cpu"));
        }
    }
    let mut p = match &metal {
        Some(g) => host_plan(&sh, &machine, ask, Some(g)),
        None => plan(&sh, &machine, ask),
    };
    // (this computer's Apple GPU where the Metal backend does not run this model: said, and the plan is the CPU backend's)
    if let Some(g) = here.then(crate::runtime::metal::probe).flatten().filter(|_| metal.is_none() && device_asked(a).ok().flatten() != Some(RunsOn::Gpu)) {
        if p.backend.starts_with("CPU") {
            let why = match (device_asked(a).ok().flatten(), metal_runs(&config, held)) {
                (Some(RunsOn::Cpu), _) | (_, Ok(())) => "--device cpu".to_string(),
                (_, Err(why)) => why,
            };
            p.backend = format!("CPU (the reference arithmetic of the layer kinds); not Metal on the {}: {why}", g.name);
            p.notes.retain(|n| !n.starts_with("no GPU found"));
            p.notes.insert(0, format!("the CPU backend runs the model here (correct and slow: the engine's reference arithmetic, not tuned): {why}"));
        }
        p.notes.push(format!("{} ({})", g.line(Some(machine.ram_total)), crate::runtime::metal::RAISE));
    }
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
        // (the hummingbird level of a release whose directory its first run makes, not made yet, is taken where it is named alone: a run with no level named
        // does not start the corpus pass and the pack of its own accord)
        // (and a dense model's hummingbird, made or not, is taken where it is named alone: `sizing::dense_hb_by_name`)
        let unmade = level.is_none() && (sizing::hb_unmade(model, fam) || sizing::dense_hb_by_name(model, fam));
        let pick: Vec<Candidate> = options.iter().filter(|o| !(unmade && o.level == "hummingbird")).cloned().collect();
        // (a GGUF whose blocks are held as the file has them)
        let own = level.is_none() && context.is_none() && goal == Goal::Quality && crate::gguf_held::of(std::path::Path::new(model)).is_some();
        p.chosen = taken(&pick, fam, config.family(), (sh.max_ctx, context), goal, own);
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
        if let Some(d) = first_most(&machine.devices, |d| d.free) {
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
    // (and a mixture's GGUF as the file has it: the class's time for a layer of experts is not that form's)
    if sh.is_moe() && crate::gguf_held::of(std::path::Path::new(model)).is_some() {
        for o in p.options.iter_mut().chain(p.chosen.as_mut()).filter(|o| o.level == "penguin" && !ran.contains(&o.level) && o.unmodelled.is_none()) {
            o.unmodelled = Some(HELD_UNMODELLED);
        }
    }
    // (and a plan of whole experts over a group's GPUs: measured nowhere, whatever ran here at the level)
    for o in p.options.iter_mut().chain(p.chosen.as_mut()) {
        if o.load.as_ref().and_then(|l| l.spread.as_ref()).is_some_and(|s| s.wide.is_some()) {
            o.unmodelled = Some(WIDE_UNMODELLED);
        }
    }
    // (the machine's refusal first: `run` checks the GPU before it sizes anything)
    let refusal = crate::support::machine(&machine).or(refusal).or_else(|| {
        p.chosen.is_none().then(|| {
            // (the CPU backend's one level: why it does not fit, in the words `run` gives, `cli::load_cpu`)
            let cpu = machine.devices.is_empty().then(|| p.options.iter().find(|o| o.level == CPU_LEVEL).and_then(|o| o.why.clone())).flatten();
            match cpu {
                Some(why) => cpu_refusal(&name, &why, context, users),
                None => Refusal::unsupported(
                    format!("{name} does not fit this machine at any level {} runs", fam.name),
                    "A smaller model, more memory, or less context: --context 4096",
                ),
            }
        })
    });
    // (whole experts over GPUs asked for, and a plan that has none: a level or a route that does not hold them)
    let spread_whole = |c: &Candidate| c.load.as_ref().and_then(|l| l.spread.as_ref()).is_some_and(|s| s.wide.is_some());
    let refusal = match (refusal, crate::dynamic::wide::asked(a)?) {
        (None, Some(_)) if !p.chosen.as_ref().is_some_and(spread_whole) => Some(Refusal::unsupported(
            format!("{name}: --wide-experts is not in this plan: it spreads the experts of the penguin level alone, on the description executor"),
            "Name that level (MODEL:penguin), or leave out --wide-experts",
        )),
        (r, _) => r,
    };
    // the ladder from the level asked for, as `run` takes it: the steps printed with their costs, and the plan it loads (what `fit` shows first of all)
    // (no level named: from the level the planner chose, which is the one `run`, `serve` and `prepare` take without asking, `cli::load_level`; the
    // ladder from the family's first level printed "a lower level: asks first" for a step those commands take unasked)
    let levels_now = fam.levels_now(model);
    let chosen = p.chosen.as_ref().and_then(|c| levels_now.iter().copied().find(|l| *l == c.level));
    let asked = level.or(chosen).or_else(|| levels_now.first().copied());
    let ladder = asked.and_then(|asked| {
        let (_, target, devs, reach) = sizing_inputs(a, &machine, probed)?;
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
        if let (Some(lp), Some((main, ..))) = (ladder.as_ref().and_then(|l| l.plan.clone()), sizing_inputs(a, &machine, probed)) {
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
    // (a hummingbird directory given by its path: which rounding made its experts, src/hb_pack.rs `HbDir::rounding`)
    if let Some(hb) = crate::hb_pack::HbDir::open(std::path::Path::new(levels::split_tag(model).0)).ok().flatten() {
        p.notes.push(crate::hb_pack::rounding_words(&hb.rounding).to_string());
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
        if measured_on(root, model, gpu, o) {
            ran.push(o.level);
        }
    }
    ran
}

/// `measured_here` of one plan: whether the model ran at its level on the GPU `gpu` before.
fn measured_on(root: &std::path::Path, model: &str, gpu: &str, o: &mut Candidate) -> bool {
    let copied = matches!(o.placement, Some(Placement::ExpertsInRam { copied: true, .. }));
    let Some((b, n)) = observed_for(root, model, o.level, gpu, copied) else { return false };
    (o.tok_s, o.range) = (o.prior * b[1], (o.prior * b[0], o.prior * b[2]));
    o.basis = format!("measured: {n} replies of this model at this level on this GPU");
    true
}

/// The tokens a second of the plan `lp` of `model`, on the GPU `main` first, as `fit --json` says them of it: by the model's own runs at the level where it ran here
/// (`here`: the machine is this computer), else the planner's. None where the planner has no figure.
pub(crate) fn pace_of(lp: &LoadPlan, sh: &Shape, m: &Machine, main: usize, model: &str, here: bool) -> Option<f64> {
    let mut c = candidate_of(lp.clone(), sh, m, main, POSITIONS);
    let ran = here && m.devices.get(main).is_some_and(|d| measured_on(&crate::store::cache_root(), model, &d.name, &mut c));
    let copied = matches!(c.placement, Some(Placement::ExpertsInRam { copied: true, .. }));
    (ran || sh.unmodelled.is_none() && !copied).then_some(c.tok_s)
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

/// The rates the stages of the plan `lp` were cut by, each GPU's (its index and bytes a second), where they differ (`sizing::plan_cuts_rated`); None where the
/// layers follow the GPUs' memory alone: about equally fast, a rate not known, no stages, or experts kept in the computer's memory (`places_plan`).
pub fn rates_cut_by(lp: &LoadPlan, m: &Machine) -> Option<Vec<(usize, f64)>> {
    let sp = lp.spread.as_ref().filter(|sp| !sp.across && sp.devices.len() > 1 && sp.places.is_empty())?;
    let of: Vec<(usize, f64)> = sp.devices.iter().filter_map(|&d| Some((d as usize, m.devices.get(d as usize)?.rate_known()))).collect();
    sizing::rate_classes(&of.iter().map(|r| r.1).collect::<Vec<_>>()).map(|_| of)
}

/// `fit`'s lines for where the chosen plan puts the model on a machine of several GPUs (`placement_of`): each GPU's part and bytes, how its stages or slices
/// meet (over the GPUs' direct links, or through the computer's memory), and what the computer's memory holds of the model. Empty on a machine of one GPU (the
/// plan's own line says it) or where no plan of the loader's was chosen.
pub fn placement_text(c: Option<&Candidate>, m: &Machine, nl: usize) -> String {
    let Some((c, lp)) = c.and_then(|c| c.load.as_ref().map(|l| (c, l))).filter(|_| m.devices.len() > 1) else { return String::new() };
    let parts = placement_of(lp, c.placement.as_ref(), m, nl);
    let used = parts.iter().filter(|p| p.holds != Holds::Nothing).count();
    // (the machines of a cluster, `Machine::cluster`: each line a machine, as `glyd cluster up` gives each its layers)
    let cluster = m.name == CLUSTER_NAME;
    let mut s = match cluster {
        true => format!("Plan for a cluster of {} machines, {used} of them with layers (glyd cluster up serves it so; one GPU each):\n", m.devices.len()),
        false => format!(
            "Placement on {used} of the {} GPUs ({}):\n",
            m.devices.len(),
            if m.peer { "they reach each other directly" } else { "they do not reach each other directly" }
        ),
    };
    if !m.pairs.is_empty() {
        s += &format!("  {}\n", crate::topology::pairs_words(&m.pairs));
    }
    for p in &parts {
        let d = &m.devices[p.gpu];
        let what = match &p.holds {
            Holds::Nothing => "nothing".to_string(),
            // (a dense model its GPU does not hold: its last layers' matrices are the computer's, each copied in before it runs, so the GPU holds the rest)
            Holds::Whole => match lp.spread.as_ref().filter(|sp| sp.dense > 0) {
                Some(sp) => {
                    format!("every layer but the last {} layers' dense matrices, which are copied in from the computer's memory as each runs", sp.dense)
                }
                None => "the whole model".to_string(),
            },
            Holds::Slice { n } => format!("a slice of every layer (1/{n} of the rows of each large matrix, the rest whole)"),
            Holds::Stages { layers, embedding, head } => {
                let ls: Vec<String> = layers.iter().map(|&(a, b)| format!("{a}-{}", b.max(a + 1) - 1)).collect();
                format!("layers {}{}{}", ls.join(" and "), if *embedding { ", the embedding" } else { "" }, if *head { ", the head" } else { "" })
            }
        };
        let bytes = p.bytes.map_or(String::new(), |b| format!(": {} of weights and cache", gb(b)));
        s += &match cluster {
            true => format!("  machine {} ({} free on its GPU): {what}{bytes}\n", p.gpu + 1, gb(d.free)),
            false => format!("  GPU {} ({}, {} free): {what}{bytes}\n", p.gpu, d.name, gb(d.free)),
        };
    }
    if let Some(r) = rates_cut_by(lp, m) {
        let each: Vec<String> =
            r.iter().map(|(g, r)| format!("{} {} at {:.0} GB/s", if cluster { "machine" } else { "GPU" }, g + cluster as usize, r / GB)).collect();
        s += &format!("  the faster hold more layers ({})\n", each.join(", "));
    }
    if cluster && used <= 1 {
        s += "  one machine holds the whole model: it needs no cluster\n";
    }
    if cluster && used > 1 {
        // (each with its keys and values, and its recurrent states twice where the model has them: `sizing::marked`)
        s += &format!(
            "  it holds {} at once, each with {} tokens of context\n",
            if lp.users == 1 { "1 request".into() } else { format!("{} requests", lp.users) },
            lp.context
        );
    }
    if let Some(sp) = lp.spread.as_ref().filter(|sp| sp.devices.len() > 1) {
        s += &if cluster {
            "  a machine hands its rows to the next over the network; the machines work at once on different chunks or users\n".to_string()
        } else if sp.across {
            let by = match m.peer {
                _ if sp.nccl => "by NCCL",
                true => "over their direct links",
                false => "through the computer's memory",
            };
            let experts = if sp.wide.is_some() { ", and the rows of the experts each GPU runs" } else { "" };
            format!("  each product's slices{experts} gathered on every GPU {by}\n")
        } else {
            "  a stage hands its rows to the next through the computer's memory; the stages work at once on different chunks or users\n".to_string()
        };
    }
    let (dense, tables) = (lp.spread.as_ref().map_or(0, |sp| sp.dense_bytes), lp.tables);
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
                "reads_gbs": Some(m.devices[p.gpu].rate_known() / GB).filter(|r| *r > 0.0),
            })
        })
        .collect();
    let pairs: Vec<_> = m.pairs.iter().map(crate::topology::Pair::json).collect();
    Some(serde_json::json!({"peer": m.peer, "pairs": pairs, "devices": parts}))
}

/// What `fit` says of a plan: its JSON (`--json`), its text, and the refusal `run` would give, which `fit` says after either (and exits 3 by).
pub struct FitReport {
    pub json: serde_json::Value,
    pub text: String,
    pub refusal: Option<crate::ui::Refusal>,
}

fn fit(a: &crate::args::Args) -> Result<(), crate::ui::Refusal> {
    fleet::flags_check(a)?;
    if a.has("fleet") {
        return fleet::fleet(a);
    }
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

/// A model's name or path as a word of a command: in quotes only where a shell would read it otherwise. A Windows path's separators are a path's own, not a
/// shell's, and so is the ~ inside a short name (`RUNNER~1`), which means the home folder only as a word's first character.
pub(crate) fn shell_word(word: &str) -> String {
    match !word.starts_with('~') && word.chars().all(|ch| ch.is_ascii_alphanumeric() || "/._-:@+\\~".contains(ch)) {
        true => word.to_string(),
        false => format!("'{}'", word.replace('\'', "'\\''")),
    }
}

/// The commands that run a plan as `fit` planned it (#194): the server's on one computer, the cluster's where the machines are a cluster's
/// (`Machine::cluster`), and the Helm chart's values for one pod. Each names the level, the context and the users of the plan, and the GPUs and the
/// cuts where the plan spreads the model over several GPUs of one computer, so that what loads is the plan and not what a later look at the
/// machine chooses.
#[derive(Clone, Debug, PartialEq)]
pub struct Launch {
    /// The plan's own command where it is a run's and a server's plan is another one (`Launch::of_both`): `serve` and `helm` are then the server's.
    pub run: Option<String>,
    pub serve: Option<String>,
    pub cluster: Option<String>,
    pub helm: Option<String>,
}

impl Launch {
    /// None where the plan has no loader's figures (an estimate alone) or runs nowhere (no GPU and no backend said).
    pub fn of(given: &str, c: &Candidate, m: &Machine) -> Option<Launch> {
        // (whole experts are a group of machines', whose commands name what a plan does not know: its secret, its network)
        let lp = c.load.as_ref().filter(|l| l.context > 0 && l.spread.as_ref().is_none_or(|s| s.wide.is_none()))?;
        let model = format!("{}:{}", levels::split_tag(given).0, lp.level);
        let quoted = shell_word(&model);
        let base = format!("{quoted} --context {} --users {}", lp.context, lp.users);
        let list = |v: &[String]| v.join(",");
        // (the GPUs and the cuts, where the plan uses more than one of a computer's, or one that is not the first)
        let place_on = |devices: &[i32]| match lp.spread.as_ref() {
            Some(sp) if !sp.across && devices.len() > 1 => {
                format!(
                    " --split {} --devices {}",
                    list(&sp.cuts.iter().map(usize::to_string).collect::<Vec<_>>()),
                    list(&devices.iter().map(i32::to_string).collect::<Vec<_>>())
                )
            }
            Some(sp) if sp.across => {
                format!(" --devices {}{}", list(&devices.iter().map(i32::to_string).collect::<Vec<_>>()), if sp.nccl { " --collectives nccl" } else { "" })
            }
            _ if m.devices.len() > 1 => format!(" --devices {}", devices[0]),
            _ => String::new(),
        };
        let devices = lp.spread.as_ref().map_or_else(|| vec![lp.first_gpu(c.placement.as_ref())], |sp| sp.devices.clone());
        let place = place_on(&devices);
        // (a pod is given its GPUs alone, numbered from 0 there)
        let mut own = devices.clone();
        own.sort_unstable();
        own.dedup();
        let in_pod: Vec<i32> = devices.iter().map(|d| own.iter().position(|o| o == d).unwrap_or(0) as i32).collect();
        if m.name == CLUSTER_NAME {
            let stages = lp.spread.as_ref().map_or(1, |sp| sp.devices.len());
            let cluster =
                (stages > 1).then(|| format!("glyd cluster up --model {quoted} --machines {stages} --context {} --sessions {}", lp.context, lp.users));
            return Some(Launch { run: None, serve: None, cluster, helm: None });
        }
        let gpus = if m.devices.is_empty() { 0 } else { own.len() };
        let kv = if lp.kv12 { " --kv lossless" } else { "" };
        let in_pod = if in_pod.len() < 2 || place.is_empty() { String::new() } else { place_on(&in_pod) };
        let words: Vec<String> = format!("{kv}{in_pod}").split_whitespace().map(|w| format!("\"{w}\"")).collect();
        let extra = if words.is_empty() { String::new() } else { format!(" --set-json 'server.extraArgs=[{}]'", words.join(",")) };
        // (the container's image has no NCCL)
        let helm = (gpus > 0 && !place.contains("nccl")).then(|| {
            format!("helm install glyd deploy/helm/glyd --set model.name={quoted} --set model.context={} --set model.users={} --set gpu.count={gpus}{extra} --set apiKey.secretName=SECRET", lp.context, lp.users)
        });
        Some(Launch { run: None, serve: Some(format!("glyd serve {base}{kv}{place}")), cluster: None, helm })
    }

    /// The commands of a run's plan `c` (`fit` without `--users`), where a server of one user is planned as `server`: a server keeps more beside each user's
    /// sequence than a run does (`sizing::pools_of`), so that the level and context a run just holds went to a server that put layers in the computer's
    /// memory (Qwen3.8-27B on a 24 GB card: linnet at 10,329 tokens for a run, wren for a server). `c`'s own command is then `glyd run`, and the server's are its own plan's.
    pub fn of_both(given: &str, c: &Candidate, server: &Candidate, m: &Machine) -> Option<Launch> {
        let (own, its) = (Launch::of(given, c, m)?, Launch::of(given, server, m)?);
        if own.serve == its.serve {
            return Some(own);
        }
        let run = own.serve.as_ref().map(|s| s.replacen("glyd serve ", "glyd run ", 1).replacen(" --users 1", "", 1));
        Some(Launch { run, ..its })
    }

    /// The commands of the model `given` with no level named: of a plan at its lossless level alone, which is the one it is planned at then too.
    fn with_no_level(self, given: &str) -> Launch {
        let bare = levels::split_tag(given).0;
        let (tagged, bare) = (shell_word(&format!("{bare}:penguin")), shell_word(bare));
        let of = |s: Option<String>| s.map(|s| s.replacen(&tagged, &bare, 1));
        Launch { run: of(self.run), serve: of(self.serve), cluster: of(self.cluster), helm: of(self.helm) }
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::json!({"run": self.run, "serve": self.serve, "cluster": self.cluster, "helm": self.helm})
    }

    /// The lines `fit` prints: none where there is nothing to run.
    pub fn text(&self) -> String {
        let lines: Vec<String> = [
            ("on this computer", &self.run),
            (if self.run.is_some() { "as a server, which keeps more for each user (glyd fit --users N plans one)" } else { "on this computer" }, &self.serve),
            ("on the first machine (the others: glyd cluster join)", &self.cluster),
            ("on Kubernetes, one pod (as a LeaderWorkerSet of such pods: add --set leaderWorkerSet.enabled=true)", &self.helm),
        ]
        .into_iter()
        .filter_map(|(what, c)| c.as_ref().map(|c| format!("  {what}: {c}\n")))
        .collect();
        match lines.is_empty() {
            true => String::new(),
            false => format!("To run this plan:\n{}", lines.concat()),
        }
    }
}

/// `fit`'s words for its arguments, both forms (the guide's calculator shows both: src/calculator.rs).
pub fn fit_report(a: &crate::args::Args) -> Result<FitReport, crate::ui::Refusal> {
    // (a machine of Apple GPUs alone, a cluster of Macs: each a stage on the Metal backend)
    if let Some(r) = metal_cluster::report(a)? {
        return Ok(r);
    }
    let mode = crate::load_mode::of(a)?;
    crate::nccl::wanted(a)?;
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
    // (the longest context the model reads, whatever fits: what a screen says beside the one that does)
    v["model_context"] = f.shape.max_ctx.into();
    // (the 12-bit pages asked for: null where the plan has them, else why it has bf16's)
    let bf16 = f.why_bf16(a);
    if sizing::twelve_pages(a) {
        v["kv_lossless"] = serde_json::json!({"taken": bf16.is_none(), "why": bf16});
    }
    v["parameters"] = serde_json::json!(f.shape.params().round());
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
    // (#194: the commands that run the chosen plan as it is planned: `glyd serve`, `glyd cluster up` where the machines are a cluster's, the chart's)
    // (a model with recurrent states, planned for a run: a server's plan of it is looked at too)
    let server = (f.shape.state > 0.0 && !sizing::served(a) && f.machine.name != CLUSTER_NAME)
        .then(|| planned(&a.with(&["users"], "1".to_string())).ok().and_then(|q| q.plan.chosen))
        .flatten();
    let launch = p.chosen.as_ref().and_then(|c| match &server {
        Some(q) => Launch::of_both(&given, c, q, &f.machine),
        None => Launch::of(&given, c, &f.machine),
    });
    // (a GGUF whose blocks are held as the file has them: a level that is named would unpack them, so the commands name none)
    let own = p.chosen.as_ref().and_then(|c| c.load.as_ref()).filter(|lp| crate::gguf_held::lossless(lp.layout));
    let held = own.and_then(|_| crate::gguf_held::of(std::path::Path::new(levels::split_tag(model).0)));
    let launch = if held.is_some() { launch.map(|l| l.with_no_level(&given)) } else { launch };
    if let Some(l) = &launch {
        v["launch"] = l.json();
    }
    let mut s = text(&given, &f.shape, &f.machine, p);
    s += &placement_text(p.chosen.as_ref(), &f.machine, f.shape.layers);
    if let Some(l) = &launch {
        s += &l.text();
        // (the plan reckons; the settings that are fastest are found by trying them, on the computer itself)
        if l.serve.is_some() && a.flag("machine").is_none() {
            s += &format!("  to find the fastest settings by trying them here: glyd tune {}\n", shell_word(&given));
        }
    }
    s += &host_text(p, &f.machine, f.margin);
    if let Some((need, programs)) = f.programs(a) {
        v["windows_memory"] = programs.json(need);
        s += &programs.line(need);
    }
    if let Some(why) = &bf16 {
        s += &format!("Keys and values in bf16, not in 12 bits: {why}.\n");
    }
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
    // (a GGUF whose blocks are held as the file has them: what is held, what is unpacked and why, and the memory of each)
    // (one that another level was taken for, with more room, and what a second rounding costs)
    if let Some(c) = p.chosen.as_ref().filter(|c| !crate::levels::by_name(c.level).is_some_and(|l| l.lossless)) {
        let dir = std::path::Path::new(levels::split_tag(model).0);
        let as_it_is = p.options.iter().find(|o| o.level == "penguin" && o.placement.is_some()).filter(|_| crate::gguf_held::of(dir).is_some());
        if let Some(own) = as_it_is {
            v["gguf"] = serde_json::json!({"as_it_is_context": own.context});
            let on_gpu = own.load.as_ref().map_or(own.weights, LoadPlan::weights_on_gpu);
            s += &format!("note: with --context {} this GGUF runs as the file has it, {} of weights on the GPU\n", own.context, crate::ui::gib(on_gpu));
        }
        if let Some(words) = crate::gguf::quantized_of(model).and_then(|_| crate::gguf_held::again(crate::cli::model_config(model).ok()?.family(), c.level)) {
            s += &format!("note: {words}\n");
        }
    }
    // (one that leaves less than a coding agent's first message takes, where another level has more: what it cannot do, and what the other costs)
    if let (Some(_), Some(c)) = (&held, p.chosen.as_ref().filter(|c| !a.has("context") && !a.has("ctx") && c.context < sizing::REST_CTX)) {
        let whole = |o: &&Candidate| matches!(o.placement, Some(Placement::Gpu(_) | Placement::Split(_)));
        if let Some(more) = p.options.iter().filter(whole).find(|o| o.level != "penguin" && o.context >= sizing::REST_CTX) {
            let costs = crate::cli::model_config(model).ok().and_then(|m| crate::gguf_held::again(m.family(), more.level));
            s += &format!("note: this GGUF has room for {} tokens of context as the file has it; {} has {}", c.context, more.level, more.context);
            s += &costs.map_or("\n".to_string(), |w| format!(", but {w}\n"));
        }
    }
    if let Some(held) = &held {
        let apart = matches!(p.chosen.as_ref().and_then(|c| c.placement.as_ref()), Some(Placement::ExpertsInRam { .. }));
        let account = held.account(apart);
        v["gguf"] = account.json();
        s += "This GGUF runs as the file has it:\n";
        let gpu = p.chosen.as_ref().and_then(|c| f.machine.devices.get(c.placement.as_ref()?.first_gpu()));
        let few = gpu.is_some_and(|d| crate::skinny::gguf_here(d.cc, d.sms));
        let fits = p.options.iter().any(|o| o.level == crate::gguf_held::FASTER && matches!(o.placement, Some(Placement::Gpu(_) | Placement::Split(_))));
        let faster = crate::cli::model_config(model).ok().filter(|_| fits && !f.shape.is_moe());
        let faster = faster.and_then(|c| crate::gguf_held::faster(held, &given, &c, few));
        v["gguf"]["faster"] = faster.is_some().then(|| format!("{}:{}", levels::split_tag(&given).0, crate::gguf_held::FASTER)).into();
        for l in account.lines().into_iter().chain(faster) {
            s += &format!("  {l}\n");
        }
    }
    if let Some(words) = p.chosen.as_ref().and_then(|c| c.load.as_ref()).and_then(|lp| {
        let dir = std::path::Path::new(model);
        crate::parts::said(dir.is_dir().then_some(dir), &*crate::cli::model_config(model).ok()?, lp.layout, lp.rest)
    }) {
        v["parts"] = serde_json::json!(words);
        s += &format!("note: at this level {words}\n");
        let others = p.chosen.as_ref().and_then(|c| c.load.as_ref()).map_or(&[][..], |lp| &lp.rest_else);
        if !others.is_empty() {
            v["parts_else"] = others.iter().map(|(t, ctx)| serde_json::json!({"parts": t.words(true), "context": ctx})).collect();
        }
        for (t, ctx) in others {
            s += &format!("note: with --context {ctx} this GPU has {}\n", t.words(true).unwrap_or_default());
        }
        if let Some((t, ctx)) = p.chosen.as_ref().and_then(|c| c.load.as_ref()).and_then(|lp| lp.rest_plain) {
            v["parts_without_draft_head"] = serde_json::json!({"parts": t.words(true), "context": ctx});
            s += &format!("note: without the draft head this GPU has {},\n", t.words(true).unwrap_or_default());
            s += &format!("      which is closer to the release: --no-draft --context {ctx}; replies are then written with no guesses ahead\n");
        }
    }
    // (a release on this computer, planned at a level `glyd pack` saves: what the save takes on the disk, said before one is asked for)
    let release = std::path::Path::new(model);
    if let Some((level, table, (own, shared))) =
        p.chosen.as_ref().and_then(|c| c.load.as_ref()).filter(|_| f.packed.is_none() && release.is_dir()).and_then(|lp| {
            let bytes = crate::pack::disk_bytes(release, &*crate::cli::model_config(model).ok()?, lp.layout, lp.rest)?;
            Some((lp.level, lp.rest, bytes))
        })
    {
        v["pack"] = serde_json::json!({"level": level, "disk_bytes": own, "shared_bytes": shared});
        let more = if shared > 0 { format!(", and {} more on another disk than the release's", gb(shared)) } else { String::new() };
        // (the table of its parts, where this GPU has the room for another than the family's: without it `glyd pack` makes the family's)
        let parts = table.map_or(String::new(), |t| format!(" --parts {t}"));
        s += &format!(
            "note: a pack of it at {level} (glyd pack {} OUT --level {level}{parts}) takes {} on the disk{more}\n",
            levels::split_tag(&given).0,
            gb(own)
        );
    }
    // (what the first start at the level writes by itself: the one copy of its routed experts, against the disk of this computer)
    let copy = p.chosen.as_ref().and_then(|c| c.load.as_ref()).filter(|_| f.packed.is_none());
    if let Some((level, n)) = copy.and_then(|lp| Some((lp.level, crate::cli::experts_copy_bytes(&*crate::cli::model_config(model).ok()?, lp.layout)?))) {
        let free = if a.has("machine") { None } else { crate::hub::disk_free(&crate::store::existing_ancestor(&crate::store::packed_root())) };
        v["experts_copy"] = serde_json::json!({"level": level, "disk_bytes": n, "disk_free_bytes": free});
        let room = free.map_or(String::new(), |f| format!(", of {} free there", gb(f)));
        s += &format!(
            "note: the first start at {level} packs its experts once into the cache, about {} on the disk{room}; without that room every start packs them\n",
            gb(n)
        );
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
    // (a release at hummingbird whose directory its first run makes: what that run does, and about how long it takes, on this machine)
    if p.chosen.as_ref().is_some_and(|c| c.level == "hummingbird") && sizing::hb_unmade(model, f.family) {
        let made = crate::cli::model_config(model).and_then(|c| {
            let (_, target, devs, reach) = sizing_inputs(a, &f.machine, a.flag("machine").is_none()).ok_or_else(|| crate::ui::Refusal::new("no GPU", ""))?;
            sizing::hb_make(model, &c, &devs, &target, &*reach, f.machine.cores)
        });
        match made {
            Ok(Some(m)) => {
                s += &format!("note: {}\n", sizing::hb_make_words(&f.name, &m));
                v["hummingbird_make"] = serde_json::json!({
                    "pass_level": m.pass.at.layout.map_or("penguin", crate::levels::name_of), "pass_places": m.pass.at.places, "pass_tokens": m.pass.tokens,
                    "pass_seconds": m.pass_secs.round(), "pack_seconds": m.pack_secs.round(), "bytes": m.bytes,
                });
            }
            Ok(None) => {}
            Err(r) => {
                s += &format!("note: the first run of {} at the hummingbird level makes its hummingbird directory here, and cannot: {}\n", f.name, r.what)
            }
        }
    }
    Ok(FitReport { json: v, text: s, refusal: f.refusal })
}

/// What `fit` says where the plan `lp` holds fewer sequences at once than the `asked` users (a plan never holds silently less than asked): a model in stages
/// over GPUs, or with every layer across them, where every user's sequence does not fit beside them (or its stages run one at a time), runs one sequence at
/// a time.
fn users_note(asked: usize, lp: &LoadPlan) -> Option<String> {
    let why = match &lp.spread {
        Some(s) if s.across => {
            ": every layer across GPUs holds one sequence here (every user's does not fit beside each GPU's share, or its experts are in the computer's memory)"
        }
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
pub mod metal_cluster;

mod fleet;

pub mod sizing {
    use super::{reserve_of, Head, HeadPlan, Kind, LoadPlan, Target, LOSSY_CTX, LOSSY_MIN_CTX, LOSSY_WORK, QWEN3_WORK};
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

    /// The bytes of a plain dense model's packs at the level `layout`, each part in its own layout (`parts::Parts`): of `bf16`, the bytes in bf16 of its feed-forwards, its
    /// attention, its embedding and its LM head.
    fn dense_packs(layout: Layout, bf16: [u64; 4]) -> u64 {
        use crate::parts::{Part, Parts};
        let parts = Parts::of(dense_row().family, false, layout);
        // (one layout: the sum's bytes at once, rounded once)
        if let Some(l) = parts.one() {
            return (bf16.iter().sum::<u64>() as f64 * bits(l) / 16.0) as u64;
        }
        let kinds = [Part::Mlp, Part::Attention, Part::Embedding, Part::Head];
        bf16.iter().zip(kinds).map(|(&b, part)| b as f64 * bits(parts.at(part)) / 16.0).sum::<f64>() as u64
    }

    /// The weights on the GPU in `layout` (every matrix packed, the embedding too), with the norms and tables.
    pub fn weights(cfg: &Config, layout: Layout) -> u64 {
        let (n, mlp, table) = (cfg.layers as u64, cfg.mlp_bytes(), 2 * cfg.vocab as u64 * cfg.hidden as u64);
        let head = cfg.matrix_bytes() - n * cfg.layer_matrix_bytes() - table;
        held_for(layout, dense_packs(layout, [n * mlp, n * (cfg.layer_matrix_bytes() - mlp), table, head]), cfg.held.as_ref().map(|h| h.all))
            + (cfg.layers * cfg.hidden * 4 * 2) as u64
            + (cfg.max_pos * cfg.head_dim * 4) as u64
    }

    /// Each layer's packed matrices in `layout`, as `weights` counts them: what the dense loader keeps in the computer's memory of a layer there
    /// (src/dense_ram.rs; the norms stay on the GPU).
    pub fn dense_layer_ram(cfg: &Config, layout: Layout) -> Vec<u64> {
        let layer = dense_packs(layout, [cfg.mlp_bytes(), cfg.layer_matrix_bytes() - cfg.mlp_bytes(), 0, 0]);
        (0..cfg.layers).map(|l| held_for(layout, layer, cfg.held.as_ref().and_then(|h| h.layers.get(l).copied()))).collect()
    }

    /// `packed` bytes of matrices in `layout`, those of `held` (their bytes in bf16, and on the GPU) at a GGUF file's or an FP4 release's own size in the place of
    /// the layout's (src/gguf_held.rs, src/fp4_held.rs: at a lossless level).
    fn held_for(layout: Layout, packed: u64, held: Option<(u64, u64)>) -> u64 {
        match held.filter(|_| crate::gguf_held::lossless(layout)) {
            Some((bf16, bytes)) => packed.saturating_sub((bf16 as f64 * bits(layout) / 16.0) as u64) + bytes,
            None => packed,
        }
    }

    /// What of the plain dense model `model` (its config.json `c`) is held at its GGUF file's or its FP4 release's own size, for `Config::held`.
    pub(crate) fn dense_held(model: &str, c: &ModelConfig) -> Option<crate::gguf_held::Sizes> {
        let dir = Path::new(levels::split_tag(model).0);
        let (gguf, fp4) = (crate::gguf_held::of(dir), crate::fp4_held::of(dir));
        if gguf.is_none() && fp4.is_none() {
            return None;
        }
        let d = crate::runtime::describe::described(c).ok()?;
        let nl = c.layers().unwrap_or(0);
        let low = crate::dynamic::split::lowered_described(&d, nl, c.shared.max_position_embeddings?).ok()?;
        let packs = crate::pack::described(&d, &low).ok()?.0;
        gguf.map(|h| h.sizes(&packs, nl)).or_else(|| fp4.map(|h| h.sizes(&packs, nl)))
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
        // (measured on NVIDIA's compute capabilities 8.0, 8.6 and 9.0; AMD's generations have numbers of their own, some of them the same)
        if crate::vendor::amd() || !(8..=9).contains(&cc.0) {
            return (Layout::Twelve, "mma12, as on every GPU but Ada (not measured on this one)".to_string());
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
        Ok(fit_table_with(
            &crate::sizes::Table::from_dir(dir).map_err(crate::ffi::Error)?,
            nl,
            room,
            &[],
            hbm,
            twelve,
            &split::hb_layer_bytes(dir, nl)?,
            &[],
            None,
        ))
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
        fit_table_with(table, nl, room, &[], hbm, twelve, &[], &[], None)
    }

    /// What a model cut over GPUs holds beside its layers, by the stage that holds it (`ModelDesc::wanted`): the first one the token embedding, the last one the head,
    /// which is the embedding again where the two are one matrix. What is neither (the final norm, a model's own small matrices) is counted with both: the
    /// tables of tensors do not say which has it. One of the two holds it, so a plan's sum over its GPUs has it once (`once`: its bytes, taken off that sum).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Ends {
        pub first: u64,
        pub last: u64,
        pub once: u64,
    }

    impl Ends {
        /// Of the bytes `rest` beside the layers, `embed` of them the token embedding's and `head` the head's (None: the embedding is the head too).
        pub(crate) fn of(rest: u64, embed: u64, head: Option<u64>) -> Ends {
            let other = rest.saturating_sub(embed + head.unwrap_or(0));
            Ends { first: embed + other, last: head.unwrap_or(embed) + other, once: other }
        }

        /// `of` the tensors of `table`, by the `names` of the embedding and the head, as `split::layer_bytes_table` counts them.
        fn in_table(table: &crate::sizes::Table, nl: usize, f8: u64, bf16: u64, names: (&str, Option<&str>), rest: u64) -> Ends {
            let bytes = |name: &str| split::layer_bytes_table(table, nl, f8, bf16, &|n| n == name).1;
            Ends::of(rest, bytes(names.0), names.1.map(bytes))
        }

        /// The layers' bytes `per` with them, on the first layer and the last.
        pub(crate) fn on(self, per: &[u64]) -> Vec<u64> {
            let mut per = per.to_vec();
            if let Some(b) = per.first_mut() {
                *b += self.first;
            }
            if let Some(b) = per.last_mut() {
                *b += self.last;
            }
            per
        }
    }

    /// What of an engine's work and rooms only one GPU of a model cut over several has, by the layer it goes with: each layer's own (`StepRoom::kept_by_layer`), and with
    /// the first the vision tower's room (`tower`), which the first stage keeps.
    pub(crate) fn on_one_gpu(steps: &crate::dynamic::StepRoom, layers: usize, tower: u64) -> Vec<u64> {
        let mut each = steps.kept_by_layer(layers);
        if let Some(b) = each.first_mut() {
            *b += tower;
        }
        each
    }

    /// The sums of two lists of bytes by layer.
    pub(crate) fn both(a: &[u64], b: &[u64]) -> Vec<u64> {
        a.iter().zip(b).map(|(a, b)| a + b).collect()
    }

    /// `fit_table`, each layer's bytes more by `extra`'s (a hummingbird directory's experts, which no table lists: `split::hb_layer_bytes`), a stage beginning
    /// only at a layer `starts` keeps (`plan_cuts_at`; every layer where it is empty), the GPUs' `rates` weighed (`plan_cuts_rated`; empty: not known). `ends`: the
    /// names of the token embedding and the head (None: the embedding is the head too), for a model that is cut: what is no layer's is then counted with the
    /// first and the last layer, whose stages hold it (`Ends`), and nothing is left beside the layers.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn fit_table_with(
        table: &crate::sizes::Table,
        nl: usize,
        room: &[(i32, u64)],
        rates: &[f64],
        hbm: bool,
        twelve: bool,
        extra: &[u64],
        starts: &[bool],
        ends: Option<(&str, Option<&str>)>,
    ) -> ((Vec<u64>, u64), Option<(Vec<usize>, Vec<i32>)>, bool, bool) {
        let bytes = |f8: u64, bf16: u64| {
            let (mut per, base) = split::layer_bytes_table(table, nl, f8, bf16, &|_| true);
            per.iter_mut().zip(extra).for_each(|(p, e)| *p += e);
            match ends.filter(|_| nl > 0) {
                Some(names) => (Ends::in_table(table, nl, f8, bf16, names, base).on(&per), 0),
                None => (per, base),
            }
        };
        if hbm {
            for (f8, twelve) in [(split::PLAIN_PCT, twelve), (split::PLAIN_PCT, false), (split::CODED_PCT, twelve)] {
                let b = bytes(f8, if twelve { split::TWELVE_PCT } else { split::TIERED_PCT });
                if let Some(c) = plan_cuts_rated(&b.0, b.1, room, rates, starts) {
                    return (b, Some(c), f8 == split::CODED_PCT, twelve);
                }
            }
        }
        let coded = bytes(split::CODED_PCT, split::TIERED_PCT);
        let cut = plan_cuts_rated(&coded.0, coded.1, room, rates, starts);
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

    /// `places_plan` where each GPU of `room` is in a computer of its own (a cluster's machines, in order): every one holds a layer at least, and the experts of
    /// its layers, `each` layer's bytes of them all, are at most what its computer's memory holds (`caps`). Of all such cuts, the one whose stage of the
    /// fewest places a layer has the most (and then the most places in all): the stages' GPUs may differ, so they are not filled in order as one computer's
    /// are. Each stage's places are the most its GPU's room holds beside its layers' other bytes. The cuts, the GPUs, each stage's places; None where no cut
    /// gives every machine its layers.
    #[allow(clippy::too_many_arguments)]
    pub fn places_plan_apart(
        dense: &[u64],
        base: u64,
        moe: &[bool],
        room: &[(i32, u64)],
        expert: u64,
        experts: usize,
        least: usize,
        may_start: &[bool],
        own: &[(usize, u64)],
        caps: &[u64],
        each: &[u64],
    ) -> Option<(Vec<usize>, Vec<i32>, Vec<usize>)> {
        let (n, gpus) = (dense.len(), room.len());
        let firsts: Vec<usize> = (0..n).filter(|&l| l == 0 || may_start.get(l).copied().unwrap_or(true)).chain(std::iter::once(n)).collect();
        let of = |l: usize| own.get(l).copied().unwrap_or((experts, expert));
        // (the most places a layer of the layers a..b on GPU g, and their count over the layers of experts; None where it does not hold them)
        let stage = |g: usize, a: usize, b: usize| -> Option<(usize, u64)> {
            let ends = if g == 0 { base / 2 } else { 0 } + if g + 1 == gpus { base - base / 2 } else { 0 };
            let left = room[g].1.checked_sub(dense[a..b].iter().sum::<u64>() + ends)?;
            if each[a..b].iter().sum::<u64>() > caps[g] {
                return None;
            }
            let with: Vec<(usize, u64)> = (a..b).filter(|&l| moe[l]).map(of).collect();
            let fits = |p: usize| with.iter().map(|&(count, bytes)| p.min(count) as u64 * bytes).sum::<u64>() <= left;
            if with.is_empty() {
                return Some((experts, 0));
            }
            let (mut lo, mut hi) = (least, experts.max(least));
            if !fits(lo) {
                return None;
            }
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                (lo, hi) = if fits(mid) { (mid, hi) } else { (lo, mid - 1) };
            }
            Some((lo, with.iter().map(|&(count, _)| lo.min(count) as u64).sum()))
        };
        // (best[i]: the layers before firsts[i] on the GPUs so far: the fewest places of a stage, the places in all, where each stage starts)
        let mut best: Vec<Option<(usize, u64, Vec<usize>)>> = vec![None; firsts.len()];
        best[0] = Some((usize::MAX, 0, Vec::new()));
        for g in 0..gpus {
            let mut next = vec![None; firsts.len()];
            for (i, from) in best.iter().enumerate() {
                let Some((fewest, all, starts)) = from else { continue };
                for (k, to) in next.iter_mut().enumerate().skip(i + 1) {
                    let Some((places, count)) = stage(g, firsts[i], firsts[k]) else { continue };
                    let (f, t) = ((*fewest).min(places), all + count);
                    if to.as_ref().is_none_or(|(a, b, _): &(usize, u64, Vec<usize>)| (f, t) > (*a, *b)) {
                        *to = Some((f, t, starts.iter().copied().chain([firsts[i]]).collect()));
                    }
                }
            }
            best = next;
        }
        let (_, _, starts) = best.pop()??;
        let bounds: Vec<usize> = starts.iter().copied().chain([n]).collect();
        let places = bounds.windows(2).enumerate().map(|(g, w)| stage(g, w[0], w[1]).map(|p| p.0)).collect::<Option<Vec<usize>>>()?;
        Some((starts[1..].to_vec(), room.iter().map(|r| r.0).collect(), places))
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
        let best = crate::plan::first_most(room, |r| r.1)?;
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

    /// How far apart two GPUs' memory rates are before the layers follow them: below it they are taken as equally fast (the same card measures a few percent apart
    /// from one computer to the next), and the layers follow the GPUs' memory alone.
    pub const RATES_APART: f64 = 1.15;

    /// The rates of `rates` in classes of equally fast GPUs (`RATES_APART` from each class's fastest), each its class's fastest; None where they are all of one
    /// class, or one of them is not known.
    pub(crate) fn rate_classes(rates: &[f64]) -> Option<Vec<f64>> {
        // (nor is a megabyte a second any GPU's)
        if rates.iter().any(|r| !r.is_finite() || *r < 1e6) {
            return None;
        }
        let mut order: Vec<usize> = (0..rates.len()).collect();
        order.sort_by(|&a, &b| rates[b].total_cmp(&rates[a]));
        let (mut classes, mut head) = (rates.to_vec(), f64::INFINITY);
        for k in order {
            if head > rates[k] * RATES_APART {
                head = rates[k];
            }
            classes[k] = head;
        }
        classes.iter().any(|c| *c != classes[0]).then_some(classes)
    }

    /// `plan_cuts_at` over GPUs that read their memory at `rates` bytes a second (the GPUs of `room`, in its order). A token goes through every stage, one after the
    /// other, and each reads its layers' bytes once, so where the GPUs differ (`rate_classes`) the cuts are those of the least time a token takes in all: a
    /// faster GPU holds as many layers as its room takes. Every GPU keeps a layer, and between GPUs equally fast the fullest is as empty as it can be. Where
    /// they are equally fast, or a rate is not known, or one GPU holds the whole model: `plan_cuts_at`'s own.
    pub fn plan_cuts_rated(per: &[u64], base: u64, room: &[(i32, u64)], rates: &[f64], starts: &[bool]) -> Option<(Vec<usize>, Vec<i32>)> {
        let by_room = plan_cuts_at(per, base, room, starts);
        if by_room.as_ref().is_some_and(|(cuts, _)| cuts.is_empty()) || rates.len() != room.len() {
            return by_room;
        }
        let Some(classes) = rate_classes(rates) else { return by_room };
        by_time(per, base, room, &classes, starts).or(by_room)
    }

    /// The cuts of `plan_cuts_rated` where the rates differ: of every way to cut the layers over all the GPUs in order that their rooms hold, the one of the
    /// least time in all, and of those the one whose fullest GPU is the least full. None where no way holds them.
    pub(crate) fn by_time(per: &[u64], base: u64, room: &[(i32, u64)], rates: &[f64], starts: &[bool]) -> Option<(Vec<usize>, Vec<i32>)> {
        let n = per.len();
        let mut upto = vec![0u64; n + 1];
        for l in 0..n {
            upto[l + 1] = upto[l].saturating_add(per[l]);
        }
        let held = |k: usize, from: usize, end: usize| {
            (upto[end] - upto[from]).saturating_add(if k == 0 { base / 2 } else { 0 }).saturating_add(if end == n { base - base / 2 } else { 0 })
        };
        let caps: Vec<u64> = room.iter().map(|r| r.1).collect();
        Some((cheapest(n, &caps, rates, starts, true, &held)?, room.iter().map(|r| r.0).collect()))
    }

    /// Of every way to cut `n` layers into one stage a GPU of `caps` bytes, in order, a stage beginning only where `starts` lets it: the cuts of the least time
    /// in all where GPU `k` reads what its stage of the layers `from..end` holds (`held(k, from, end)`, in bytes) at `rates[k]` bytes a second (`rates` empty:
    /// no time told apart), and of those the way whose fullest GPU is the least full. A stage that holds more than its GPU has is no way where `within`.
    pub(crate) fn cheapest(
        n: usize,
        caps: &[u64],
        rates: &[f64],
        starts: &[bool],
        within: bool,
        held: &dyn Fn(usize, usize, usize) -> u64,
    ) -> Option<Vec<usize>> {
        let stages = caps.len();
        if stages == 0 || stages > n {
            return None;
        }
        // (picoseconds a megabyte: whole numbers, so that two ways of one time are one time)
        let slow: Vec<u128> = (0..stages).map(|k| rates.get(k).map_or(0, |r| (1e18 / r).round() as u128)).collect();
        // best[l]: the layers before `l` on the stages so far: their time, the fullest GPU's share of its room (in parts of 2^32), and where the last stage began
        let mut best: Vec<Option<(u128, u128)>> = vec![None; n + 1];
        best[0] = Some((0, 0));
        let mut began = vec![vec![0usize; n + 1]; stages];
        for (k, &cap) in caps.iter().enumerate() {
            let mut next: Vec<Option<(u128, u128)>> = vec![None; n + 1];
            for end in k + 1..=n + k + 1 - stages {
                if end < n && !starts.get(end).copied().unwrap_or(true) || (k + 1 == stages && end != n) {
                    continue;
                }
                for from in k..end {
                    let Some((time, full)) = best[from] else { continue };
                    let held = held(k, from, end);
                    if within && held > cap {
                        continue;
                    }
                    let way = (time + held as u128 * slow[k], full.max(((held as u128) << 32) / cap.max(1) as u128));
                    if next[end].is_none_or(|b| way < b) {
                        (next[end], began[k][end]) = (Some(way), from);
                    }
                }
            }
            best = next;
        }
        best[n]?;
        let (mut cuts, mut at) = (Vec::new(), n);
        for k in (1..stages).rev() {
            at = began[k][at];
            cuts.push(at);
        }
        cuts.reverse();
        Some(cuts)
    }

    /// The layers a stage of the model whose config.json is `c` (parsed once) may begin at, of its `nl`: every one but a layer whose latent attention takes the
    /// picks of the one before it (its indexer `shared`: `lower::latent_moe` keeps the two in one stage), and but a layer at or after which a compressed attention
    /// reads a part of a layer before it (`CompShare`: its entries, picks or candidate blocks; `lower_comp::lower` keeps a source and its readers in one stage)
    /// or a latent attention attends to the latents of a layer before it (`Mla::kv_from`, Mistral Large's sharing layers: none of the layers after the one
    /// that makes the latents up to the last that reads them), or a layer's experts read a bank of a layer before it (`Moe::experts_from`, Intern-S2-Mobius's:
    /// none of the layers after the bank's holder up to its last reader); empty (every one) where the config describes no such layer.
    pub fn stage_starts(c: &ModelConfig, nl: usize) -> Vec<bool> {
        use crate::runtime::kinds::{Body, Mixer};
        let Ok(d) = crate::runtime::describe::described(c) else { return Vec::new() };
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
        /// What every user's sequence holds where they share pools of one context (`fewer`), whatever its tokens: its recurrent states and their copy at its
        /// mark (src/dynamic/rows.rs `SeqRoom::fixed`), of `per_seq`.
        pub per_user: u64,
        /// What the keys and values take once whatever the users, at the context (the 12-bit pages' pools': `kv12::once_bytes`; nothing for bf16 rings).
        pub once: Once,
        pub users: usize,
        /// The engine takes fewer sequences where the room holds fewer than `users` of the context (rooms its scheduler gives out), so a context is sized for one;
        /// else every one of them holds it.
        pub fewer: bool,
        pub draft: u64,
        /// Of every chunk's work, the room of a round of guesses (`LoadPlan::guesses`; `Needs::guessing`).
        pub guesses: u64,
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
        // (the keys, values and states a plan holds at the least: every user's context, or where the users share pools of blocks, every user's states and one
        // context, as the engine sizes its pools (src/dynamic/rows.rs `page`: the plan's bytes less every user's states, then one sequence's context in every group))
        let least = |ctx: usize| if n.fewer { n.kv_shared(users, ctx) } else { kv(users, ctx) };
        // (the tokens of context `need` has room for beside `fixed`, `seqs` sequences holding them; where something is once and grows with the context, the most
        // that fits, found by halves below the bound without it)
        let most = |seqs: u64, need: &dyn Fn(usize) -> u64| -> usize {
            let top = (free.saturating_sub(fixed + need(0)) / (per * seqs)) as usize;
            if n.once.rings.is_empty() {
                return top;
            }
            let (mut lo, mut hi) = (0usize, top);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if fixed + need(mid) <= free {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo
        };
        // (the tokens each sequence has room for where all `users` hold the context, and where they share one's)
        let (all, one) = (most(users, &|c| kv(users, c)), most(1, &least));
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
            // (a scheduler of rooms is refused where its users' states and one context do not fit)
            return Err(Short { need: fixed + least(at), at, most });
        }
        let left = free.saturating_sub(n.weights + n.draft + reserve + kv(users, ctx));
        let chunk = n.chunks.iter().copied().find(|c| c.1 <= left).or(n.chunks.last().copied()).unwrap_or((512, 0));
        Ok(n.pooled_at(ctx, chunk, free, gpu))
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

    /// The plan `p` of the needs `n` with the model's own draft head `h` beside it, for a server's sequences (its states `state` bytes a sequence): the head's weights, its passes' work, its keys and
    /// values of every token the pools hold, and places for the states after its guesses. It is loaded only where the pools then hold as many whole contexts as they did, so no user and no token of
    /// context is given up for it; else it is left out, and the plan says why. The places come from what those contexts leave: one a user first, then, where every user's whole context is held, as many
    /// as can ride in a step (`head_places`) and take no more than one part in `GUESS_SHARE` of the room the GPU has for conversations: a model of small states has places for every guess, one of large
    /// states for some. Fewer places are fewer guesses a step, never a refusal; a model with experts has one a user at least, or no head (`HeadOf::experts`). A plan of a context that
    /// nobody named gives it its room first: `head_first`. States whose rows can be held beside them (`HeadOf::held`) take that room, for every user and as many guesses as can ride, for a
    /// sequence's held rows take the same room whatever it guesses; where there is not so much, places as the others.
    pub(crate) fn with_head(p: LoadPlan, n: &Needs, h: &HeadOf, state: u64) -> LoadPlan {
        let (users, ctx) = (n.users.max(1) as u64, p.context as u64);
        let most = h.places(users as usize) as u64;
        let bytes = |places: u64| h.bytes(users as usize, p.context, places as usize);
        // (the bytes of the pools with `held` whole contexts in them beside every user's states, and with the head's keys and values of as many)
        let whole = n.per_seq.saturating_sub(n.per_user) + ctx * n.per_token.max(1);
        let plain = |held: u64| n.kv_shared(users, p.context) + (held - 1) * whole;
        let headed = |held: u64| plain(held) + held * h.sequence(ctx) + h.zero;
        let held = (1..=users).rev().find(|&c| plain(c) <= p.kv).unwrap_or(1);
        let room = |places: u64| p.free.saturating_sub(p.weights + p.draft + p.work + p.reserve + bytes(places));
        let notes = h.notes(users as usize);
        // (past one a user the guesses take what no conversation uses: where the pools hold fewer whole contexts than users, all the GPU has left is the pools')
        let one = users.min(most);
        let top = if held == users { most } else { one };
        if let Some(places) = (one..=top).rev().find(|&x| notes > 0 && headed(held) + notes <= room(x)) {
            let kv = if held == users { headed(users) + notes } else { room(places) };
            let head = HeadPlan { bytes: bytes(places), guesses: h.each(), places: places as usize, place: 0, instead_of: None, block: h.block };
            return LoadPlan { kv, notes, head: Head::Held(head), ..p };
        }
        // (the rows its sequences hold beside their states, or a place for the states after a guess of each, or of one)
        let fewest = if h.held_alone || h.experts || state == 0 { one } else { 1 };
        let least = headed(held) + if h.held_alone { notes } else { fewest * state };
        if least > room(fewest) {
            let whole = if held < users { format!("the {held} whole contexts its {users} users share") } else { "every user's whole context".to_string() };
            let why = format!("it takes {} more than the GPU has beside {whole}", gib(least - room(fewest)));
            return LoadPlan { head: Head::Left(why), ..p };
        }
        // (past those that come first, no more than their share of the room)
        let (first, share) = (places_first(users as usize, h) as u64, crate::dynamic::GUESS_SHARE as u64);
        let fits = |x: u64| headed(held) + x * state <= room(x) && (x <= first || x * state <= room(x) / share);
        let places = (fewest..=top).rev().find(|&x| fits(x)).unwrap_or(fewest);
        let kv = if held == users { headed(users) + places * state } else { room(places) };
        let head = HeadPlan { bytes: bytes(places), guesses: h.each(), places: places as usize, place: state, instead_of: None, block: h.block };
        LoadPlan { kv, head: Head::Held(head), ..p }
    }

    /// The places a head has before a context that nobody named grows (`head_first`), of those `head_places` says: `HEAD_FIRST` a user, and never too few for one user alone to have all its guesses; with
    /// experts one a user, for they take as much time a row whatever the step's rows, and how much a second guess brings there is the text's. More come of what the contexts leave.
    fn places_first(users: usize, h: &HeadOf) -> usize {
        h.places(users).min(if h.experts { users } else { (users * super::HEAD_FIRST).max(h.each()) })
    }

    /// Whether the head `x` has `places` guesses a step, and none of them at the cost of a context that nobody named: past `places_first` only guesses beside held rows are such, for one of them takes
    /// no states, only its part of a step.
    fn has_places(x: &HeadPlan, places: usize, users: usize, h: &HeadOf) -> bool {
        x.places >= places && (x.place == 0 || places <= places_first(users, h))
    }

    /// The plan `p` (`with_head`'s others are its) at the most context at which the head has its places (`places_first`; where its guesses ride beside held rows, as many as can ride), or as many of
    /// them as leave every user `least` tokens, one a user at the least. None: no such context below the plan's own.
    fn head_room(p: &LoadPlan, n: &Needs, h: &HeadOf, state: u64, least: usize) -> Option<LoadPlan> {
        let users = n.users.max(1);
        let at = |ctx: usize| with_head(n.pooled_at(ctx, (p.chunk, p.work), p.free, &p.gpu), n, h, state);
        let has = |ctx: usize, places: usize| at(ctx).head.held().is_some_and(|x| state == 0 || has_places(x, places, users, h));
        if least >= p.context {
            return None;
        }
        let places = (users..=h.places(users).max(places_first(users, h))).rev().find(|&x| has(least, x))?;
        // (the most context that keeps them, by halves: a longer one never has more places)
        let (mut lo, mut hi) = (least / n.grain, p.context / n.grain);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if has(mid * n.grain, places) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let ctx = (lo * n.grain / n.page * n.page).max(least);
        (ctx < p.context).then(|| at(ctx))
    }

    /// `with_head` for a plan whose context was `asked`, or not. Asked: it is held first, and a head it leaves no room for is left out, the plan saying which context has one. Not asked: the head and its
    /// places come before the context grows over the GPU (`head_room`): with a context that fills the card first, a card a model just fits would never guess, and nobody asked for the last tokens. But every
    /// user keeps `REST_CTX` tokens, or the head is left out: a GPU with a little more memory never has a clearly shorter context for it.
    pub(crate) fn head_first(p: LoadPlan, n: &Needs, h: &HeadOf, state: u64, asked: bool) -> LoadPlan {
        let kept = with_head(p.clone(), n, h, state);
        let users = n.users.max(1);
        let first = |x: &HeadPlan| if x.place == 0 { h.places(users) } else { places_first(users, h) };
        if kept.head.held().is_some_and(|x| asked || state == 0 || x.places >= first(x)) {
            return kept;
        }
        // (one it leaves out is had by asking for a shorter context: the longest that has it is said)
        let said = |why: String| match head_room(&p, n, h, state, REST_CTX).or_else(|| head_room(&p, n, h, state, super::PREFERRED_CTX)) {
            Some(r) => Head::Left(format!("{why} (--context {} makes room for it)", r.context)),
            None => Head::Left(why),
        };
        match (head_room(&p, n, h, state, REST_CTX), kept.head) {
            (room, Head::Left(why)) if asked || room.is_none() => {
                let head = said(why);
                LoadPlan { head, ..p }
            }
            (Some(mut r), _) => {
                if let Head::Held(x) = &mut r.head {
                    x.instead_of = Some(p.context);
                }
                r
            }
            (None, head) => LoadPlan { kv: kept.kv, notes: kept.notes, head, ..p },
        }
    }

    /// The plan `p` of a server of the model `low` (`head`: the rings of its own draft head's keys and values) with the notes its sequences keep beside their recurrent states, where they have room
    /// (`SeqRoom::noted`, the engine's own rule). But for those of a head whose guesses ride in the steps, which `with_head` has counted, they come last: of what the GPU has left after all the plan counts, every user's whole context and the reserve among it, so that no context, user or
    /// level is given up for them. Where the GPU is full they are of the conversations' room, a small part of it at most, and the plan's bytes are what they were. A server's only sequence that is guessed ahead
    /// in the steps alone has room for the states after its guesses the same way. Not for two models that share the GPU
    /// (`--with`), of which the first is to leave the second its part; not beside 12-bit pages.
    pub(crate) fn with_notes(a: &Args, p: LoadPlan, low: &crate::dynamic::ModelDesc, head: &[crate::dynamic::Ring]) -> LoadPlan {
        let whole = p.spread.as_ref().is_none_or(|s| s.devices.len() <= 1 && s.cuts.is_empty() && !s.across);
        // (exact replies of experts that are in the expert cache or in the hummingbird level's block are a pass a sequence: `Dyn::rows_apart`)
        let apart = a.has("exact-replies") && (p.experts.is_some() || p.level == "hummingbird");
        // (a head's guesses that ride in the steps have had their room: in the notes, which are counted, or in places for the states after each, beside which there are none: `with_head`)
        let headed = p.notes > 0 || p.head.held().is_some_and(|h| h.place > 0);
        if !served(a) || !whole || apart || headed || p.draft > 0 || p.kv12 || a.has("with") {
            return p;
        }
        // (a loader of the dynamic route turns no guessing on: `cli::open_dynamic`)
        let guessed = p.head.held().is_some() || p.kind != Kind::Dynamic && guesses_asked(a);
        let head = if p.head.held().is_some() { head } else { &[] };
        let spare = p.free.saturating_sub(p.gpu_total());
        let more = crate::dynamic::notes_planned(low, p.users, guessed)
            .and_then(|notes| Some((notes, crate::dynamic::SeqRoom::beside(low, head, p.context, p.chunk).noted(p.users, p.kv, notes, spare)?)));
        // (a server's only sequence that is guessed ahead in the steps alone (`dynamic::guessed_in_steps_alone`): its cache is one whole context, so the states after its guesses have room of their own,
        // the notes of them or places)
        let one = p.users == 1 && more.is_none() && guessed && p.head.held().is_none() && crate::dynamic::guessed_in_steps_alone(low);
        let (notes, places, more) = match more {
            Some((notes, more)) => (notes, 0, more),
            None if one => {
                let room = crate::dynamic::SeqRoom::beside(low, head, p.context, p.chunk);
                let held = crate::dynamic::notes_of_one(low).and_then(|notes| Some((notes, 0, room.noted(1, p.kv, notes, spare)?)));
                let Some(x) = held.or_else(|| room.placed(p.kv, spare).map(|(all, more)| (0, all, more))) else { return p };
                x
            }
            None => return p,
        };
        let mut noted = LoadPlan { kv: p.kv + more, notes, places, ..p };
        // (the bytes of its one GPU, where the plan says them a GPU)
        noted.spread.iter_mut().flat_map(|s| s.stage_bytes.first_mut()).for_each(|b| *b += more);
        noted
    }

    /// The plan `p` with the token embedding `e` on the GPU, where the room it leaves free besides what it keeps holds it: the last thing to be given room, so that no user, no context, no guess and
    /// no level is given up for it. There a prompt's rows are read on the GPU and not gathered by the host. Not
    /// where the experts or layers are in the computer's memory, whose places on the GPU are worth more, nor across GPUs; and not where the development switch keeps every table on the host.
    pub(crate) fn with_embedding(p: LoadPlan, e: Option<Embedding>) -> LoadPlan {
        match e.filter(|e| table_fits(&p, e)) {
            Some(e) => LoadPlan { weights: p.weights - e.stored + e.held, tables: p.tables - e.stored, embed: e.held, ..p },
            None => p,
        }
    }

    /// The plan `p` with the per-layer inputs' table by token `e` on the GPU, by the rule of the token embedding (`with_embedding`): the last thing to be given room, once every user has its context.
    /// There a step's rows are read by the ids the GPU has, and the step is launched before the host has the token; from the host each step waits for the one before it.
    pub(crate) fn with_layered(p: LoadPlan, e: Option<Embedding>) -> LoadPlan {
        match e.filter(|e| table_fits(&p, e)) {
            Some(e) => LoadPlan { weights: p.weights - e.stored + e.held, tables: p.tables - e.stored, layered: e.held, ..p },
            None => p,
        }
    }

    /// Whether the table `e`, which the plan `p` has on the host, can be on the GPU in what is left of it: one GPU that holds the whole model, and no switch that keeps every table on the host.
    fn table_fits(p: &LoadPlan, e: &Embedding) -> bool {
        let whole = p.experts.is_none() && p.spread.is_none();
        whole && p.tables >= e.stored && p.free >= p.gpu_total() + e.held && crate::dynamic::tables::forced() != Some(crate::runtime::kinds::TableAt::Host)
    }

    /// The context a user keeps before what every token goes through is in more bits (`rest_is_short`), and before a draft head has its room (`head_first`): what a coding agent's first message takes, its tools and rules among it.
    pub(crate) const REST_CTX: usize = 16384;

    /// Whether the plan `short`, by the table of `parts::steps` that takes the least memory, is taken before the plan `full`, by one closer to the release: where one GPU holds the whole model at `short` and
    /// `full` puts experts in the computer's memory, or has fewer users, no draft head where `short` has one, or a context that is under the one a plan prefers to anything it could have for less, or under
    /// `REST_CTX` where `short` has more than a third more.
    fn rest_is_short(full: &LoadPlan, short: &LoadPlan) -> bool {
        let as_good = same_but_context(full, short)
            && full.context >= short.context.min(crate::plan::PREFERRED_CTX)
            && (full.context >= REST_CTX || full.context * 4 >= short.context * 3);
        whole_on_one(short) && !as_good
    }

    /// Whether both plans hold the whole model on one GPU, for as many users, with the same guesses of a draft head.
    fn same_but_context(a: &LoadPlan, b: &LoadPlan) -> bool {
        whole_on_one(a) && whole_on_one(b) && a.users == b.users && a.head.held().map(|h| h.guesses) == b.head.held().map(|h| h.guesses)
    }

    /// The plan to load of `all`, those of the tables of `parts::steps` in their order, each with what it was made of: the first that is not short beside the last (`rest_is_short`), with the others that a person
    /// may have by asking for their context (`LoadPlan::rest_else`). Where none of them loads, what refuses the last. `own`: the family's table, which the plan does not say (`LoadPlan::rest`).
    fn step_of<T>(all: Vec<(crate::parts::Parts, Done<(T, LoadPlan)>)>, own: crate::parts::Parts) -> Done<(T, LoadPlan)> {
        let least = all.last().and_then(|(_, r)| r.as_ref().ok()).map(|(_, p)| p.clone());
        let taken = all.iter().position(|(_, r)| r.as_ref().is_ok_and(|(_, p)| least.as_ref().is_none_or(|l| p == l || !rest_is_short(p, l))));
        let at = taken.unwrap_or(all.len() - 1);
        let (mut others, mut plain): (Vec<(crate::parts::Parts, usize)>, _) = (Vec::new(), None);
        if let Some(Ok((_, p))) = all.get(at).map(|x| &x.1) {
            for (i, (t, r)) in all.iter().enumerate().filter(|x| x.0 != at) {
                let Ok((_, o)) = r else { continue };
                if same_but_context(p, o) && o.context >= crate::plan::PREFERRED_CTX && if i < at { o.context < p.context } else { o.context > p.context } {
                    others.push((*t, o.context));
                }
                // (one closer to the release that has no room for the head this plan has)
                let same = whole_on_one(p) && whole_on_one(o) && o.users == p.users;
                if i < at && plain.is_none() && same && p.head.held().is_some() && o.head.held().is_none() && o.context >= crate::plan::PREFERRED_CTX {
                    plain = Some((*t, o.context));
                }
            }
        }
        // (the longest context of the whole model on the GPU, by whichever table)
        let whole_at = all.iter().filter_map(|(_, r)| r.as_ref().ok().and_then(|(_, o)| o.whole_at)).max();
        let (table, plan) = all.into_iter().nth(at).expect("a table");
        plan.map(|(x, p)| {
            (
                x,
                LoadPlan {
                    rest: (!table.same_as(&own)).then_some(table),
                    rest_else: others,
                    rest_plain: plain,
                    whole_at: whole_at.filter(|_| p.experts.is_some()),
                    ..p
                },
            )
        })
    }

    /// The plan `p` with `copies` bytes of its smaller matrices once more in bf16 (`LevelOf::copies`), where the room it leaves free besides what it keeps holds them: after the embedding, so that nothing else
    /// that a plan has is given up for them. All of them or none, on one GPU that holds the whole model.
    pub(crate) fn with_copies(p: LoadPlan, copies: u64) -> LoadPlan {
        if copies == 0 || p.spread.is_some() || !whole_on_one(&p) || p.free < p.gpu_total() + copies {
            return p;
        }
        LoadPlan { copies, ..p }
    }

    /// Whether a load on the GPU `t` is asked for those copies: by the switch of the products that read them, on the GPU class that has these products (the plan knows a GPU's compute capability and not its processors, so a
    /// slice of a Hopper GPU goes by its memory), and not for exact replies, which keep the products they had, nor for two models that share the GPU.
    fn copies_asked(a: &Args, t: Option<&Target>) -> bool {
        use crate::skinny::whole::{here, Reads};
        here().is_some_and(|w| w.reads == Reads::Copy) && t.is_some_and(whole_hopper) && !a.has("exact-replies") && !a.has("with")
    }

    /// Whether a GPU is a whole Hopper one, as far as a plan can tell.
    fn whole_hopper(t: &Target) -> bool {
        t.cc == (9, 0) && t.total >= 64 << 30
    }

    /// Whether replies are guessed ahead, by what is asked (`--no-draft`, `--exact-replies`) and for a model that writes any (not an embedding model or a reranker).
    fn guesses_asked(a: &Args) -> bool {
        !(a.has("no-draft") || a.has("exact-replies") || crate::runtime::context::Context::current().embedding.get().is_some())
    }

    /// The room of a round of guesses that the plan of `a` has for the model `low` (`dynamic::guess_room`): none where no reply is guessed ahead (`guesses_asked`).
    pub(crate) fn guess_room(a: &Args, low: &crate::dynamic::ModelDesc) -> u64 {
        if guesses_asked(a) {
            crate::dynamic::guess_room(low)
        } else {
            0
        }
    }

    /// The plan with the room of a round of guesses, `guessed`, where that room takes little that a reply needs more: as many users as `plain`, the plan without it, no more layers in the
    /// computer's memory, `plain`'s context or at least the one a plan keeps before it takes a lower level (`PREFERRED_CTX`), and at most one part in `GUESS_SHARE` of the memory for the
    /// conversations. Else `plain` with the `room` bytes out of what it keeps free, where they are at most its part of that (`KEPT_FOR_GUESSES`), and without them where they are more:
    /// guessing ahead refuses no model and lowers no level.
    fn guessed_or_plain(guessed: Option<LoadPlan>, mut plain: LoadPlan, room: u64) -> LoadPlan {
        let there = |p: &LoadPlan| p.spread.as_ref().map_or(0, |s| s.dense);
        let worth = |g: &LoadPlan| {
            g.users >= plain.users
                && there(g) <= there(&plain)
                && (g.context >= plain.context || g.context >= crate::plan::PREFERRED_CTX)
                && plain.kv.saturating_sub(g.kv) <= plain.kv / crate::dynamic::GUESS_SHARE as u64
        };
        if let Some(g) = guessed.filter(worth) {
            return g;
        }
        if !plain.kv12 && room <= plain.reserve / crate::plan::KEPT_FOR_GUESSES {
            plain.guesses = room;
            plain.work += room;
            plain.reserve -= room;
        }
        plain
    }

    impl Needs {
        /// The same with `room` more of work for a round of guesses, whatever the chunk.
        pub(crate) fn guessing(&self, room: u64) -> Needs {
            Needs { guesses: room, chunks: self.chunks.iter().map(|&(c, w)| (c, w + room)).collect(), ..self.clone() }
        }

        /// The keys and values of `seqs` sequences at `ctx` tokens: each one's, and what the 12-bit pages take once whatever the sequences (`Once`).
        pub(crate) fn kv(&self, seqs: u64, ctx: usize) -> u64 {
            seqs * (self.per_seq + ctx as u64 * self.per_token.max(1)) + self.once.at(ctx)
        }

        /// The keys, values and states of `seqs` sequences that share pools of one sequence's `ctx` tokens (`fewer`): one sequence's, and every other one's
        /// states (`per_user`), which the engine holds for each user whatever the pools hold (src/dynamic/rows.rs `SeqRoom::least_bytes`).
        pub(crate) fn kv_shared(&self, seqs: u64, ctx: usize) -> u64 {
            self.kv(1, ctx) + seqs.saturating_sub(1) * self.per_user
        }

        /// Whether the keys and values are in the executor's 12-bit pages (a ring of them takes the pages: what they spend once is counted).
        pub(crate) fn twelve(&self) -> bool {
            !self.once.rings.is_empty()
        }

        /// `plan_at`, its keys, values and states what the pools hold of the GPU's memory where the users share them (`fewer`).
        pub(crate) fn pooled_at(&self, ctx: usize, chunk: (usize, u64), free: u64, gpu: &str) -> LoadPlan {
            let mut p = self.plan_at(ctx, chunk, free, gpu);
            if self.fewer {
                // (a scheduler of rooms in pools of blocks holds what the GPU has left, at most every user's context, at least every user's states and one context:
                // src/dynamic/rows.rs `page`. On an A10 (23 GB) a dense model of 36 layers of 4,096 for 8 users at 16,384 tokens was planned at 31,867 MiB, the
                // context of all eight; the server took 21,889. On an L4, Qwen4 at wren for 4 users at 4,096 tokens was planned at one user's states and the rest:
                // the pools held 178 of the 256 blocks of one context beside the four users' states, refused after an 11-minute load, #1076)
                p.kv = p.kv.min(free.saturating_sub(p.weights + p.draft + p.work + p.reserve)).max(self.kv_shared(self.users.max(1) as u64, ctx));
            }
            p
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
                pass: 0,
                weights: self.weights,
                bf16: self.bf16,
                kv: self.kv(users, ctx),
                kv12: self.twelve(),
                notes: 0,
                places: 0,
                work: chunk.1,
                draft: self.draft,
                head: Head::None,
                guesses: self.guesses,
                reserve: reserve_of(free),
                free,
                gpu: gpu.to_string(),
                experts: None,
                spread: None,
                tables: 0,
                embed: 0,
                layered: 0,
                rest: None,
                rest_else: Vec::new(),
                rest_plain: None,
                whole_at: None,
                copies: 0,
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
    /// tokens fill, so the context is sized for one), its chunks' work with cuBLAS (`cublas`) or without. `steps`: the context its steps' buffers are counted at, and whether prompt lookup guesses its replies' tokens (`work_with`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense_needs(
        cfg: &Config,
        family: &'static str,
        layout: Layout,
        users: usize,
        cublas: bool,
        twelve: bool,
        served: bool,
        steps: (usize, bool),
    ) -> Needs {
        let first = if cublas { 4096 } else { 2048 };
        let of = |c: usize| {
            let floor = work(cfg, c, cublas);
            super::work_with(
                floor,
                &crate::dynamic::StepRoom::dense(cfg, floor - QWEN3_WORK).of_server(served),
                users,
                steps.1,
                steps.0.min(cfg.max_pos),
                twelve,
            )
        };
        Needs {
            kind: Kind::Qwen3,
            family,
            layout,
            weights: weights(cfg, layout),
            bf16: cfg.matrix_bytes(),
            per_seq: 0,
            per_token: kv_per_token(cfg, twelve),
            per_user: 0,
            once: Once { rings: dense_rings(cfg, twelve), chunk: first, fixed: pools_of(0, &[kv_per_token(cfg, false)], served).1 },
            users: users.max(1),
            fewer: true,
            draft: 0,
            guesses: 0,
            chunks: [first, 2048, 1024, 512].into_iter().filter(|&c| c <= first).map(|c| (c, of(c))).collect(),
            want: dense_want(cfg).min(cfg.max_pos),
            least: CTX_MIN,
            cap: cfg.max_pos,
            grain: 256,
            page: 1,
        }
    }

    /// The context a plain dense model's plan begins from where none is named: `CTX_WANT`, and `TARGET_CTX` for a GGUF as the file has it, as its lossy levels have.
    fn dense_want(cfg: &Config) -> usize {
        if cfg.held.as_ref().is_some_and(|h| h.gguf) {
            super::TARGET_CTX
        } else {
            CTX_WANT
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
        lookup: bool,
    ) -> Result<LoadPlan, Refusal> {
        let steps = (asked.unwrap_or(dense_want(cfg)), served && lookup);
        let n = dense_needs(cfg, row.name, layout, users, cublas, false, served, steps);
        let pages = twelve.then(|| dense_needs(cfg, row.name, layout, users, cublas, true, served, steps));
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
        dense_fit(cfg, dense_row(), name, gpu, free, layout, asked, users, cublas, false, false, false)
    }

    /// Whether the plan of `a` may put its keys and values in the executor's 12-bit lossless pages (src/dynamic/kvpages.rs): `--kv lossless` asks for them, and the
    /// plan is a server's (`served`: `serve`, or `fit --users`), whose scheduler holds its sequences in pools of blocks, which the pages are (`Dyn::page`); `run`
    /// answers one prompt by itself, in rings of its own. Each path's plan takes them where its description's rings take them and they reserve no more than bf16
    /// (`one_gpu_pages`, `size_dynamic_at`).
    pub(crate) fn twelve_pages(a: &Args) -> bool {
        lossless_asked(a) && served(a)
    }

    /// `--kv` of `a`, refused where it is no format of the keys and values. The words the variable had before it was a flag's (auto, off) are bf16, as they were.
    pub fn kv_check(a: &Args) -> Done<()> {
        match a.flag("kv") {
            None | Some("bf16" | "lossless" | "auto" | "off") => Ok(()),
            Some(v) => Err(Refusal::new(format!("--kv {v}: not a format of the keys and values"), "Give bf16 (the default) or lossless (12 bits a value)")),
        }
    }

    /// Whether `--kv lossless` asks for the executor's 12-bit lossless pages, or GLYD_KV does where no flag is given: `serve` and `service` have the variable as the
    /// flag (src/config.rs), `fit` reads it here (a test's thread says so for itself alone: `asking_lossless`).
    pub(crate) fn lossless_asked(a: &Args) -> bool {
        if let Some(v) = a.flag("kv") {
            return v == "lossless";
        }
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
        // (of several GPUs, the rate a plan over them cuts its layers by: the one `Machine::probe` read, kept from the GPU's first use here)
        let rate = if gpu.count > 1 { crate::plan::rate_here(gpu) } else { 0.0 };
        Target {
            ordinal: gpu.ordinal,
            name: gpu.name.clone(),
            cc: gpu.cc,
            total: gpu.total,
            free: gpu.free,
            host: crate::offload::host_memory(),
            cublas: None,
            rate,
            own_host: None,
        }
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
        let mut fit = match dense_fit(cfg, row, name, &t.name, free, layout, asked, users, cublas, twelve, served, !a.has("no-draft")) {
            Ok(p) => p,
            Err(r) if row.route.dense_in_ram => {
                let steps = (asked.unwrap_or(dense_want(cfg)), served && !a.has("no-draft"));
                let n = dense_needs(cfg, row.name, layout, users, cublas, false, served, steps);
                let pages = twelve.then(|| dense_needs(cfg, row.name, layout, users, cublas, true, served, steps));
                dense_in_ram(&n, pages.as_ref(), &dense_layer_ram(cfg, layout), free, asked, &t.name, t.ordinal, t.host, served)
                    .map_err(|why| dense_refused(r, &why, true))?
            }
            Err(r) => return Err(r),
        };
        // (the room of passes that hold several whole prompts, where its GPU's do and the conversations lose little for it: `several_on`)
        if several_on(a, &fit, Some(t)) {
            let mut n = dense_needs(cfg, row.name, layout, users, cublas, false, served, (asked.unwrap_or(dense_want(cfg)), !a.has("no-draft")));
            let chunks: Vec<(usize, u64)> = n.chunks.iter().filter(|c| c.0 == fit.chunk).copied().collect();
            for pass in crate::plan::PASSES {
                let more = work(cfg, pass, cublas).saturating_sub(work(cfg, fit.chunk, cublas));
                n.chunks = chunks.iter().map(|&(c, w)| (c, w + more)).collect();
                if let Some(w) = one_gpu(&n, free, asked, &t.name).ok().filter(|w| costs_little(w, &fit)) {
                    fit = LoadPlan { pass, ..w };
                    break;
                }
            }
        }
        calibrated(&mut fit, t.free, extra);
        // (this plan counts no draft model, for one user or for several: a block draft model that is named is left out, and the plan says so)
        if draft_dir(a, None).is_some_and(|d| crate::cli::block_draft_kind(&d)) {
            fit.head = Head::Left(format!("a model of the {} kind is not run with a draft model yet", row.name));
        }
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
                let cfg = Config { held: dense_held(model, c), ..Config::of(c, "config.json", None).map_err(cannot)? };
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
                if (layout == Layout::Tiered && row.penguin_dynamic()) || (layout == Layout::Hummingbird && row.hummingbird_dynamic()) {
                    // (the release at hummingbird: the directory its first run makes, or made, sized as it is (`hb_planned`))
                    if layout == Layout::Hummingbird && hb_release(model, row) {
                        return match hb_planned(model)? {
                            Some((dir, _)) => size_hb_dir(a, &name, &dir, c, row.name, devs, reach).map(Some),
                            None => {
                                lowered(&name, c, LOSSY_MIN_CTX + DYN_CHUNK + 16)?;
                                Ok(None)
                            }
                        };
                    }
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
                Some(Layout::Tiered) if row.penguin_dynamic() => dynamic(),
                // (a release loads as the hummingbird directory its first run at that level makes: `Support::hummingbird_made_here`)
                Some(Layout::Hummingbird) if row.hummingbird_dynamic() && hb_release(model, row) => dynamic().map(|l| l.map(|_| "hummingbird")),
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
    /// it does not fit at LOSSY_MIN_CTX. A pack is sized in its part's layout (`parts::Parts`: Nemotron's experts alone are four-bit at wren). `c`: its config.json, parsed once; `packed`: the glyd-v7 directory the model is,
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
        /// The tokens a block of its coarsest pool covers (src/dynamic/rows.rs `ring_groups`: 16 a block, a compressed ring's entries `ratio` tokens each):
        /// a server's context is cut to whole blocks of it, as the pools hold a context (`Dyn::page`).
        pub cover: usize,
        pub draft: Option<u64>,
        /// That draft model as the drafter of several users, where it can follow them (`HeadOf::beside`); the reason in words where the server's replies are not drafted.
        pub beside: Option<Result<HeadOf, String>>,
        /// The bytes of a draft model of any family beside it (`draft_model_bytes`; 0: none), for any number of users.
        pub draft_model: u64,
        /// The model's own draft head, where it has one its loader takes (`split::lowered_head`) and `--no-draft` does not leave it out; the reason in words where the directory holds none of it.
        pub head: Option<Result<HeadOf, String>>,
        pub smaller: Option<Smaller>,
        pub experts: Option<Result<CacheOf, String>>,
        /// Its layers' bytes, where a stage of the layers loads at this level (`lossy_stages`; None where its loader loads it whole alone).
        pub layers: Option<LayerBytes>,
        /// What its engine's steps take by its description, at the context `needs` counts them for (the one asked, else the longest a plan takes unasked), and whether a server
        /// of it guesses tokens by prompt lookup (`work_with`).
        pub steps: (crate::dynamic::StepRoom, usize, bool),
        /// The tables its description reads by rows on the host, at the bytes they are stored in (`host_tables`; none of `weights`, which are the GPU's
        /// rule's), and the GPU memory its vision tower takes for an image of the most pixels (`tower_room`), which the executor keeps free beside its pools.
        pub tables: u64,
        pub tower: u64,
        /// The token embedding, where it is one of those tables and its loader can hold it on the GPU instead (`split::OneGpu::embeds`): its bytes as stored, among `tables`, and what the GPU
        /// takes for it (`with_embedding`).
        pub embed: Option<Embedding>,
        /// The per-layer inputs' table by token, likewise (`with_layered`).
        pub layered: Option<Embedding>,
        /// The bytes that its smaller matrices take once more in bf16 (`with_copies`): those of its layers, without its routed experts, whose shape has the products that read such a copy (`skinny::whole::shape`).
        pub copies: u64,
        /// What passes of each of `PASSES` rows take more of the GPU than those of a chunk: the model, and beside it a draft head whose guesses ride in a server's steps. None: its description has an operation whose
        /// prompts share no longer pass (`dynamic::longer_pass`).
        pub longer: Option<[(u64, u64); 2]>,
        /// Those bytes where its needs are to count them (`pass_for_several`), else 0.
        pub wider: u64,
    }

    /// The token embedding, or the per-layer inputs' table by token, that a description reads by rows on the host: its bytes as stored there, and on the GPU, where it is lossless at every level, for the host reads the release's own values.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Embedding {
        pub stored: u64,
        pub held: u64,
    }

    /// What a model's own draft head takes at a level: its weights (the embedding and the LM head it reads are the model's), and a token's keys and values in its attention.
    #[derive(Clone, Debug)]
    pub(crate) struct HeadOf {
        pub weights: u64,
        /// What its passes take, by the server's users and context. None: a draft model still to come, whose `weights` stand for all of it.
        pub room: Option<crate::dynamic::HeadRoom>,
        /// The most rows of a step with its guesses (`dynamic::guess_rows`), which go by the model it guesses for.
        pub rows: usize,
        pub per_token: u64,
        /// The same of its keys and values that are kept for the last tokens alone: the most of those a sequence holds, and a token's bytes.
        pub last: Vec<(u64, u64)>,
        /// A block draft model of a checkpoint of its own (`HeadPlan::block`).
        pub block: bool,
        /// The rings of its keys and values, which are in the pools of the model's.
        pub rings: Vec<crate::dynamic::Ring>,
        /// Its keys' and values' block 0 in the pools (`block_zero`), taken once: a row of a ring of compressed entries stands for several tokens.
        pub zero: u64,
        /// The bytes of the rows a sequence holds beside its recurrent states, its own and its guesses' (`dynamic::notes_planned`); 0: its model has none, or an operation on them that takes no such rows.
        pub held: u64,
        /// The same of a server's only sequence, whose steps have more guesses.
        pub held_one: u64,
        /// Its guesses ride only where those rows are held, and take no places for the states after them (`dynamic::held_alone`).
        pub held_alone: bool,
        /// Whether the model's feed-forwards are experts: each row of a step takes experts of its own, so a step's time grows with its rows, and guesses for some of the users alone cost more than
        /// they save, where a dense model gains by them too.
        pub experts: bool,
    }

    impl HeadOf {
        /// The bytes of its keys and values of a sequence of `ctx` tokens: of those kept for the last tokens alone, whole blocks and one more, which a window ends inside of (`rows::seq_blocks`).
        pub(crate) fn sequence(&self, ctx: u64) -> u64 {
            let blocks = |tokens: u64| crate::dynamic::seq_blocks(Some(tokens as usize), ctx as usize, crate::dynamic::pages::BLOCK) as u64;
            ctx * self.per_token + self.last.iter().map(|&(most, bytes)| blocks(most) * crate::dynamic::pages::BLOCK as u64 * bytes).sum::<u64>()
        }

        /// What it takes of the GPU beside its keys and values, for a server of `users` sequences of `ctx` tokens
        /// whose steps take up to `beside` guesses.
        pub(crate) fn bytes(&self, users: usize, ctx: usize, beside: usize) -> u64 {
            self.weights + self.room.as_ref().map_or(0, |r| r.bytes(users, ctx, beside))
        }

        /// The bytes of the rows that `users` sequences hold beside their states: none where a server of one takes places for the states after its guesses.
        pub(crate) fn notes(&self, users: usize) -> u64 {
            match users {
                0 | 1 if self.held_alone => self.held_one,
                0 | 1 => 0,
                n => n as u64 * self.held,
            }
        }

        /// The most guesses for a sequence that places are planned for (`HeadRoom::each`).
        pub(crate) fn each(&self) -> usize {
            self.room.as_ref().map_or(super::HEAD_GUESSES, |r| r.each())
        }

        /// The most guesses that ride in a step of a server of `users` sequences (`HeadRoom::places`): of a draft model still to come as many as with it.
        pub(crate) fn places(&self, users: usize) -> usize {
            self.room.as_ref().map_or_else(|| super::guess_places(users, self.rows, super::HEAD_GUESSES, super::COPY_GUESSES), |r| r.places(users))
        }

        /// The same on a GPU that takes every guess of a head (`dynamic::takes_every_guess`), in steps of as many rows as a block draft model's.
        pub(crate) fn every_guess(&self) -> HeadOf {
            HeadOf { rows: crate::dynamic::BLOCK_ROWS, room: self.room.clone().map(|r| r.on(true)), ..self.clone() }
        }

        /// The draft model in `dir` (None: one that comes with the download, of `flat` bytes at the most) beside `model` (its description and its config), lowered as `low`: what it takes as the drafter that follows every
        /// sequence of a server (`Dyn::head_follows`). It is packed at 6.5 bits whatever the model's level, and has no keys or values: it reads the model's. None for a draft model of another kind, and why where one of this kind does not follow them.
        fn beside(
            dir: Option<&Path>,
            model: (&crate::runtime::describe::Described, &ModelConfig),
            low: &crate::dynamic::ModelDesc,
            chunk: usize,
            flat: u64,
        ) -> Option<std::result::Result<HeadOf, String>> {
            let (weights, room) = match dir {
                None => (flat, None),
                Some(dir) => {
                    // (a draft model of another kind has keys and values of its own: `draft_model_bytes`)
                    let h = match crate::cli::own_draft_kind(dir).then(|| crate::dynamic::split::described_draft(model.0, dir, model.1)).flatten()? {
                        Ok(h) if crate::dynamic::follows_rings(&h) => h,
                        Ok(_) => return Some(Err("it does not guess for several requests at once".to_string())),
                        Err(e) => return Some(Err(format!("the one found does not fit this model ({})", e.msg))),
                    };
                    let values: usize = h.mats.iter().map(|m| m.rows * m.cols).sum();
                    ((values as f64 * bits(Layout::Int6) / 8.0) as u64, Some(crate::dynamic::HeadRoom::of(&h, low, chunk)))
                }
            };
            let rows = crate::dynamic::guess_rows(low, false);
            Some(Ok(HeadOf {
                weights,
                room,
                rows,
                per_token: 0,
                last: Vec::new(),
                block: false,
                rings: Vec::new(),
                zero: 0,
                held: 0,
                held_one: 0,
                held_alone: false,
                experts: false,
            }))
        }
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
        /// The bytes of the token embedding on the GPU at this level (0: it is read on the host) and of the head (None: the embedding is the head too): `Ends`.
        pub embed: u64,
        pub head: Option<u64>,
        pub low: crate::dynamic::ModelDesc,
    }

    /// Why a lossless level keeps no layer's matrices in the computer's memory where the release's are FP8 (`LayerBytes::ram_refused`).
    pub(crate) const RAM_F8_LOSSLESS: &str =
        "its layers' matrices are released in FP8, which the lossless level holds as released on the GPU: in the computer's \
         memory each would be packed from the bf16 it dequantises to, another product than the one on the GPU, so they stay there (a lossy level keeps them \
         in the computer's memory)";

    impl LevelOf {
        /// Its engine's work on a GPU for `users` sequences of `ctx` tokens (`work_with`): `drafts`, one whose replies' tokens prompt lookup may guess, unless the server says not.
        pub(crate) fn work(&self, users: usize, drafts: bool, ctx: usize, twelve: bool) -> u64 {
            super::work_with(LOSSY_WORK, &self.steps.0, users, drafts && self.steps.2, ctx, twelve)
        }

        /// `work` of each GPU's stage of the layers, for `seqs` sequences in bf16: what every stage has whatever its layers, and what goes with a layer (`on_one_gpu`).
        fn staged_work(&self, seqs: usize, layers: usize) -> (u64, Vec<u64>) {
            let kept: u64 = self.steps.0.kept_by_layer(layers).iter().sum();
            (self.work(seqs, seqs > 1, self.steps.1, false) - kept, on_one_gpu(&self.steps.0, layers, self.tower))
        }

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
                per_user: state,
                once: Once { rings: if twelve { self.rings12.clone() } else { Vec::new() }, chunk: self.chunk, fixed },
                users,
                fewer: true,
                draft,
                guesses: 0,
                // (the engine's work, and its vision tower's room where it reads images)
                chunks: vec![(self.chunk, self.work(users, served && draft == 0, self.steps.1, twelve) + self.tower + self.wider)],
                want: LOSSY_CTX,
                least: LOSSY_MIN_CTX,
                cap: self.max_pos.max(LOSSY_MIN_CTX),
                grain: 1,
                // (a server's pools hold its context in whole blocks of every group (src/dynamic/rows.rs `page`: the engine's context rounded up to 16, then
                // its blocks a group): its context is cut to whole blocks of the coarsest, so the plan's bytes a token hold it. Cut to single tokens, Qwen4's
                // context of 5,319 tokens left its pools a block short in both groups)
                page: if served { lcm(self.page.max(1), self.cover.max(1)) } else { self.page },
            }
        }
    }

    /// The least common multiple of two counts of tokens.
    fn lcm(a: usize, b: usize) -> usize {
        let (mut x, mut y) = (a, b);
        while y > 0 {
            (x, y) = (y, x % y);
        }
        a / x.max(1) * b
    }

    /// The weights of packs `packs` (each at the layout `own` gives it) and tensors `kept` as they are, as a lossy level holds them, each with its bytes
    /// and its bf16 bytes (named by its first part): a glyd-v7 directory's own bytes where `packed` is one (a matrix it holds as bf16 is packed as it loads:
    /// sized as without one).
    fn packed_items(
        packs: Vec<Pack35>,
        kept: Vec<crate::qwen35::Tensor35>,
        packed: Option<&Path>,
        own: &dyn Fn(&Pack35) -> Layout,
    ) -> Done<Vec<(String, u64, u64)>> {
        let ck = packed.map(|d| glyd_gpu::safetensors::Checkpoint::open(d).map_err(cannot)).transpose()?;
        let mut items = Vec::with_capacity(packs.len() + kept.len());
        for p in packs {
            let b = (p.rows() * p.cols * 2) as u64;
            let saved = ck.as_ref().map_or(0, |ck| p.parts.iter().filter_map(|x| packed_bytes(ck, Pack35::saved(&x.0))).sum::<u64>());
            let w = if saved > 0 {
                saved
            } else if p.packable() {
                (b as f64 * bits(own(&p)) / 16.0) as u64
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
    /// (`pack::described`: every matrix in the layout its part has at the level, `parts::Parts`, a glyd-v7 directory's own bytes where `packed` is
    /// one; the tensors kept as they are), a sequence's states, its rings' keys and values (a sliding window's fixed at the context asked, else LOSSY_CTX:
    /// `ring_bytes`), its longest context, its row's prompt chunk and page, its row's draft model where one is found or comes with the
    /// download, the smaller download a penguin refusal names (`qat_wren`), its experts where its feed-forwards are the Moe kind's (`experts_of`), and each
    /// layer's bytes for its stages. Refused in the table's words for a level its row does not run (`support::check_in`), in its family's reader's for a config
    /// the engine does not run (`Lossy::reads`), and in its experts' for a level they are not held at.

    /// Whether a plan of `users` holds a draft model of the row's own kind (Gemma 4's "-assistant"): for one user it drafts in rounds of its own, and for up to `DRAFT_USERS` it follows them all and
    /// guesses what rides in their steps (src/dynamic/follow.rs). A step of more users is left without its guesses, so a plan of them does not pay for it. What a server says at its start is by this
    /// rule too (`cli::draft_left`). A block draft model that guesses for every user is planned as a draft head is (`HeadOf::block`).
    pub(crate) fn own_draft_for(users: usize, every: bool) -> bool {
        users <= draft_users(every)
    }

    /// The most users that rule has a draft model of the row's own kind guess for, on a GPU that takes `every` guess (`dynamic::takes_every_guess`) or on another.
    pub(crate) fn draft_users(every: bool) -> usize {
        if every {
            super::DRAFT_USERS_EVERY
        } else {
            super::DRAFT_USERS
        }
    }

    /// The GPU bytes a draft model of any family takes beside the model (`--draft DIR`, or the model directory's `draft/`; not a row's own draft kind,
    /// `cli::own_draft_kind`, which its row's `Lossy::draft` counts): its weights at the model's level (`level_of` of its own config: refused in its words
    /// where this route does not run it at that level), one sequence's states and keys and values at the context asked (else `LOSSY_CTX`; its own longest
    /// where that is shorter: src/cli.rs `draft_model` loads it so), and an engine's work. 0: none, or `--no-draft`.
    pub(crate) fn draft_model_bytes(a: &Args, packed: Option<&Path>, layout: Layout, asked: Option<usize>) -> Done<u64> {
        let Some(d) = draft_dir(a, packed).filter(|d| !crate::cli::own_draft_kind(d)) else { return Ok(0) };
        let said = d.display().to_string();
        let c =
            ModelConfig::load(&d).map_err(|e| Refusal::unsupported(format!("the draft model {said}: {}", e.msg), "Name a model's directory: --draft DIR"))?;
        let name = d.file_name().map_or_else(|| said.clone(), |n| n.to_string_lossy().into_owned());
        let lv = level_of(&Args::from(["run".to_string(), said.clone()]), &said, &name, layout, &c, None, None, asked)?;
        let n = lv.needs(layout, 1, false, false, 0);
        let ctx = asked.unwrap_or(LOSSY_CTX).min(lv.max_pos) as u64;
        Ok(n.weights + n.per_seq + ctx * n.per_token + n.chunks.first().map_or(0, |c| c.1))
    }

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
        level_at(a, model, name, layout, c, gen, packed, asked, 0, None, false)
    }

    /// `level_of` with prompts read in chunks of `part` tokens where the family's are shorter, and by the table `rest` in the place of the family's where that is given (`parts::steps`); `as_released`: at the lossless level the experts of any family are held as the dynamic route's loader holds them.
    #[allow(clippy::too_many_arguments)]
    fn level_at(
        a: &Args,
        model: &str,
        name: &str,
        layout: Layout,
        c: &ModelConfig,
        gen: Option<&str>,
        packed: Option<&Path>,
        asked: Option<usize>,
        part: usize,
        rest: Option<crate::parts::Parts>,
        as_released: bool,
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
        let lossy = crate::support::Lossy { chunk: lossy.chunk.max(part), ..lossy };
        crate::support::check_in(c, model, name, tag)?;
        let refuse = |e: crate::ffi::Error| Refusal::unsupported(format!("{name}: {}", e.msg), unrun_fix());
        (lossy.reads)(c, gen).map_err(refuse)?;
        let d = crate::runtime::describe::described(c).map_err(refuse)?;
        // (experts stacked a layer in FP8 with an fp32 scale a block, Step5's release: as released at penguin, no block level of them)
        if !matches!(layout, Layout::Tiered | Layout::Twelve) && crate::dynamic::lower::stacked_f8_blocks(&d) {
            return Err(refuse(crate::ffi::Error(crate::dynamic::lower::STACKED_F8_BLOCKS_PENGUIN_ONLY.into())));
        }
        // (a text diffusion model, before its files are packed at a level its loader refuses)
        if !matches!(layout, Layout::Tiered | Layout::Twelve) && d.steps.is_some() {
            return Err(refuse(crate::ffi::Error(crate::denoise::PENGUIN_ONLY.into())));
        }
        // (a lossy level is a save's: one of experts stacked in one tensor a layer, as stored, turned or with their gate and up rows interleaved (Granite
        // Swash's, Ergo's, Inkling's), holds them a pack an expert, `pack::walk`)
        let max_pos = c.shared.max_position_embeddings.ok_or_else(|| refuse(crate::ffi::Error("no max_position_embeddings".into())))?;
        let low = crate::dynamic::split::lowered_described(&d, c.layers().unwrap_or(0), max_pos).map_err(refuse)?;
        // (its experts at this level, refused where they are not held at it)
        let mut moe = MoeShape::of(&d, c);
        // (the dense engine holds a described family's experts lossless: penguin is a level of theirs, every expert on the GPU or in the expert cache)
        if let Some(x) = moe.as_mut() {
            x.lossless = lossy.lossless_experts || as_released;
        }
        // (the hummingbird level of this path (`Support::hummingbird_dense`): a dense model's products coded, the rest at kestrel (src/hb_dense.rs); a model
        // with experts' routed experts coded (src/hb_pack.rs), every other matrix lossless as penguin holds it, its experts the directory's (`hb_experts_of`))
        let hb_here = layout == Layout::Hummingbird && row.hummingbird_dense();
        let hb_dense = hb_here && moe.is_none();
        let hb_experts = match (hb_here, &moe) {
            (true, Some(x)) => Some(
                hb_experts_of(model, &d, x, packed)
                    .map_err(|why| Refusal::unsupported(format!("{name}: {why}"), format!("Run it at wren: glyd run {}:wren", levels::split_tag(model).0)))?,
            ),
            _ => None,
        };
        if let Some(Err(e)) = moe.as_ref().filter(|_| hb_experts.is_none()).map(|x| x.place(layout)) {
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
        // (which the plan counts in the computer's memory at the bytes they are stored in, #970; and what an image takes of the GPU while the tower reads it,
        // which the executor keeps free beside its pools, #996)
        let (stored, tower_gpu) = (host_tables(model, packed, &host, &d), tower_room(&d, c));
        let tables = stored.values().sum::<u64>();
        // (its token embedding, where it is one of them and the level's loader can hold it on the GPU instead: `with_embedding`)
        let on_gpu = |name: &String| {
            stored.get(name).zip(d.shapes.get(name)).map(|(&stored, s)| {
                let bf16 = 2 * s.iter().product::<usize>() as u64;
                Embedding { stored, held: (bf16 as f64 * bits(Layout::Tiered) / 16.0) as u64 }
            })
        };
        let one = crate::dynamic::split::one_gpu(&d);
        let embed = on_gpu(&d.embed).filter(|_| one.as_ref().is_ok_and(|g| g.embeds));
        // (and its per-layer inputs' table by token: `with_layered`)
        let layered = crate::dynamic::tables::layer_names(&d).first().and_then(on_gpu).filter(|_| one.as_ref().is_ok_and(|g| g.layered));
        let kept: Vec<_> = kept.into_iter().filter(|t| !tower.contains(&t.name) && !host.contains(&t.name)).collect();
        let packs: Vec<_> = packs.into_iter().filter(|p| !p.parts.iter().all(|(n, _)| host.contains(n))).collect();
        let typed = a.pos.get(1).map_or(name, |m| level(m, false).map_or(m.as_str(), |(m, _)| m));
        // (the smaller download a penguin refusal names, its weights at its layout)
        let smaller = match qat_wren(typed).filter(|_| layout == Layout::Tiered) {
            Some(repo) => {
                let at = packed_items(packs.clone(), kept.clone(), None, &|_| Layout::Int4H)?;
                let weights = at.iter().map(|x| x.1).sum();
                Some(Smaller { repo, level: "wren", what: "Google's QAT checkpoint, bit for bit", weights, draft: lossy.draft })
            }
            None => None,
        };
        // (experts stacked a layer in FP8 with an fp32 scale a block of each expert's matrix, which penguin holds as released (`dynamic::experts::F8`):
        // each expert's matrix the FP8 format's share of its bytes as stored, a byte a weight, and its scales, an fp32 a block; not a bf16 matrix's)
        let mut as_stored = stored_f8_stacks(&d, &packs);
        // (and the matrices held at a GGUF file's own size: src/gguf_held.rs)
        let gguf = crate::gguf_held::of(Path::new(levels::split_tag(model).0)).filter(|_| packed.is_none() && crate::gguf_held::lossless(layout));
        if let Some(h) = &gguf {
            as_stored.extend(h.packs(&packs));
        }
        // (and the matrices held at the release's own size, FP4: src/fp4_held.rs)
        let fp4 = crate::fp4_held::of(Path::new(levels::split_tag(model).0)).filter(|_| packed.is_none() && crate::fp4_held::lossless(layout));
        if let Some(h) = &fp4 {
            as_stored.extend(h.packs(&packs));
        }
        // (the matrices the packer packs, which come first in the items: a layer in the computer's memory keeps those there)
        let packable: Vec<bool> = packs.iter().map(Pack35::packable).collect();
        // (none there at a lossless level of a layer's matrices released in FP8, read from the release: the loader refuses them, src/dense_ram.rs
        // `refuse_released_f8`)
        let f8_layer = |p: &Pack35| p.packable() && p.parts.iter().any(|(n, _)| d.scales.contains_key(n) && crate::sizes::layer_of(n).is_some());
        let lossless = matches!(layout, Layout::Tiered | Layout::Twelve) || hb_experts.is_some();
        let ram_refused = if hb_dense {
            Some(crate::hb_dense::RAM_NOT_RUN)
        } else if hb_experts.is_some() {
            Some(crate::hb_pack::RAM_NOT_RUN)
        } else if d.looped.is_some() {
            // (nor of looped depth, whose passes run the same matrices again as other layers: src/dynamic/mod.rs `load_part`)
            Some(crate::runtime::kinds::Looped::RAM_NOT_RUN)
        } else {
            (lossless && packed.is_none() && d.fp8_block.is_some() && packs.iter().any(f8_layer)).then_some(RAM_F8_LOSSLESS)
        };
        let at = if hb_dense {
            crate::hb_dense::REST
        } else if hb_experts.is_some() {
            Layout::Tiered
        } else {
            layout
        };
        // (each matrix in the layout its part has at the level, as the loader packs it and a save holds it: src/parts.rs)
        // (a save made by another table says it: the matrices it keeps in bf16 are packed by that one)
        let made = match packed.map(crate::weights::v7_manifest).transpose().map_err(refuse)?.flatten() {
            Some((level, manifest)) => crate::parts::Parts::of_save(&manifest, level).map_err(refuse)?,
            None => None,
        };
        let family = if packed.is_some() { crate::parts::Parts::silent } else { crate::parts::Parts::of };
        let (parts, of) = (made.unwrap_or_else(|| rest.unwrap_or_else(|| family(row.family, moe.is_some(), at))), d.parts());
        let part_at = |p: &Pack35| parts.at(crate::parts::of_members(&of, p.parts.iter().map(|x| &x.0)));
        // (as `Dyn::unpack_small` makes them: neither the embedding's nor the head's, which other kernels read, nor those of a level that codes whole matrices)
        let of_a_layer = |p: &Pack35| p.parts.iter().all(|(n, _)| *n != d.embed && Some(n) != d.head.as_ref() && !n.contains(".experts."));
        let in_blocks = |p: &Pack35| p.packable() && matches!(part_at(p), Layout::Int4 | Layout::Int4H | Layout::Int5 | Layout::Int6);
        let small = packs.iter().filter(|p| !hb_dense && of_a_layer(p) && in_blocks(p) && crate::skinny::whole::shape(p.rows(), p.cols));
        let copies = small.map(|p| crate::skinny::whole::copy_bytes(p.rows(), p.cols)).sum();
        let mut items = packed_items(packs, kept, packed, &part_at)?;
        // (each coded matrix at its bytes: the directory's where `packed` is one (src/hb_dense.rs `DenseDir`), else at the recipe's share)
        if hb_dense {
            let coded = crate::hb_dense::planned(&low);
            if coded.is_empty() {
                return Err(refuse(crate::ffi::Error("no matrix the hummingbird level codes".into())));
            }
            let made = packed.and_then(|p| crate::hb_dense::DenseDir::open(p).ok().flatten());
            for x in items.iter_mut() {
                if let Some(c) = coded.iter().find(|c| c.0 == x.0) {
                    let own = made.as_ref().and_then(|h| h.mats.iter().find(|r| r.members.first() == Some(&x.0)));
                    x.1 = own.map_or(c.1, crate::hb_dense::DenseDir::bytes_of);
                }
            }
        }
        for x in items.iter_mut() {
            if let Some(&w) = as_stored.get(&x.0) {
                x.1 = w;
            }
        }
        let (mut weights, bf16) = items.iter().fold((0, 0), |(w, b), x| (w + x.1, b + x.2));
        let (mut whole, dense) = layer_items(&items, low.layers.len(), &d.bank_tensors(low.layers.len()));
        // (the experts at their codes' bytes, a layer's in its place of the items' lossless ones)
        if let Some(hb) = &hb_experts {
            for (l, w) in whole.iter_mut().enumerate() {
                let coded = hb.layers.get(l).copied().unwrap_or(0);
                weights = (weights + coded).saturating_sub(*w - dense[l]);
                *w = dense[l] + coded;
            }
        }
        let bytes_of = |name: &String| items.iter().filter(|x| x.0 == *name).map(|x| x.1).sum::<u64>();
        let (embedding, head_bytes) = (bytes_of(&d.embed), d.head.as_ref().map(bytes_of));
        let packs_alone: Vec<(String, u64, u64)> = items.iter().zip(&packable).filter(|(_, p)| **p).map(|(x, _)| x.clone()).collect();
        let ram = layer_items(&packs_alone, low.layers.len(), &Default::default()).1;
        // (a model not on this computer yet comes as its pre-packed repo, which holds its draft model: planned with it, the larger of the two plans)
        let draft_to_come = packed.is_none() && !a.has("no-draft") && levels::draft_repo(typed).is_some(); // (the one rule that says which downloads bring a draft model: src/levels.rs)
        let own = draft_dir(a, packed);
        let never = crate::dynamic::never_follows(a.has("exact-replies"));
        // (a block draft model that guesses for every sequence of a server, in the place of a head of the model's own: `Dyn::head_follows`)
        let (block, mut following) = (own.as_deref().filter(|d| crate::cli::block_draft_kind(d)), None);
        let draft = match block {
            // (a block draft model of a checkpoint of its own, by its description beside the model's, where the model's loader takes one: `OneGpu::blocks`)
            Some(b) if crate::dynamic::split::one_gpu(&d).is_ok_and(|o| o.blocks) => {
                let (ctx, h) = (asked.unwrap_or(LOSSY_CTX).min(max_pos), crate::dynamic::block::lowered_in(b, &d, &low).map_err(refuse)?);
                if served(a) && never.is_none() && crate::dynamic::follows_in(&low, &h) {
                    following = Some(h);
                    None
                } else {
                    // (for one sequence alone, in rounds of its own, which not every model takes: `cli::open_lossy` says so)
                    crate::dynamic::takes_rounds(&low).then(|| crate::dynamic::block::planned(&h, ctx, lossy.chunk, bits(layout)))
                }
            }
            Some(_) => None,
            None => (lossy.draft > 0 && (own.is_some() || draft_to_come)).then_some(lossy.draft),
        };
        let (rings, per, groups) = ring_bytes(&low, lossy.chunk, asked.unwrap_or(LOSSY_CTX));
        // (a head's keys and values: a token's bytes, those of the last tokens alone, and block 0)
        let keys = |h: &crate::dynamic::ModelDesc| {
            let bytes: Vec<u64> = h.rings.iter().map(|r| r.token_bytes() as u64).collect();
            let of = |window: bool| h.rings.iter().zip(&bytes).filter(move |x| (x.0.window > 0) == window);
            let last = of(true).map(|(r, &b)| ((r.window + lossy.chunk) as u64, b)).collect::<Vec<_>>();
            (
                of(false).map(|x| x.1).sum::<u64>(),
                last,
                block_zero(&h.rings.iter().map(|r| ((1 + r.values as usize) * r.nk * r.d * 2) as u64).collect::<Vec<_>>()),
            )
        };
        // (the model's own draft head, its matrices in the layouts the model's take at the level, as a save keeps them; a directory saved before saves kept it holds none)
        let head = match crate::dynamic::split::lowered_head(&d, max_pos).map_err(refuse)?.filter(|_| !a.has("no-draft")) {
            _ if following.is_some() => following
                .map(|h| {
                    let most = crate::dynamic::block::guesses_beside(&low, &h);
                    let asked = a.num("draft-tokens", most).map_err(|x| Refusal::new(x.msg, "--draft-tokens takes a number: --draft-tokens 4"))?;
                    let room = crate::dynamic::HeadRoom::of(&h, &low, lossy.chunk).of_guesses(asked.max(1));
                    let (per_token, last, zero) = keys(&h);
                    let weights = crate::dynamic::block::held(&h, bits(layout));
                    Done::Ok(Ok(HeadOf {
                        weights,
                        per_token,
                        last,
                        block: true,
                        held: crate::dynamic::notes_planned(&low, 2, true).map_or(0, |n| n / 2),
                        held_one: crate::dynamic::notes_planned(&low, 1, true).unwrap_or(0),
                        held_alone: crate::dynamic::held_alone(&low),
                        zero,
                        experts: moe.is_some(),
                        room: Some(room),
                        rows: crate::dynamic::guess_rows(&low, true),
                        rings: h.rings,
                    }))
                })
                .transpose()?,
            // (for one sequence alone the block draft model named is loaded, planned above, in the place of a head of the model's own)
            _ if block.is_some() && draft.is_some() && users_asked(a)? <= 1 => None,
            // (one that drafts for one sequence alone, which a server of more says)
            None if block.is_some() && users_asked(a)? > 1 => Some(Err(never.unwrap_or("it guesses for one request at a time beside this model").to_string())),
            None => None,
            Some(_) if never.is_some() => never.map(|why| Err(why.to_string())),
            Some(_) if packed.is_some_and(|p| !crate::runtime::describe::holds_head_in(p, &d)) => {
                Some(Err("the copy on this computer was saved without it".to_string()))
            }
            Some(h) => {
                let (packs, kept) = crate::pack::described_head(&d).map_err(refuse)?;
                let held = gguf.as_ref().map(|h| h.packs(&packs)).or_else(|| fp4.as_ref().map(|h| h.packs(&packs))).unwrap_or_default();
                let mut items = packed_items(packs, kept, packed, &part_at)?;
                items.iter_mut().for_each(|x| x.1 = held.get(&x.0).copied().unwrap_or(x.1));
                let room = crate::dynamic::HeadRoom::of(&h, &low, lossy.chunk);
                let (per_token, last, zero) = keys(&h);
                Some(Ok(HeadOf {
                    weights: items.iter().map(|x| x.1).sum(),
                    per_token,
                    last,
                    block: false,
                    held: crate::dynamic::notes_planned(&low, 2, true).map_or(0, |n| n / 2),
                    held_one: crate::dynamic::notes_planned(&low, 1, true).unwrap_or(0),
                    held_alone: crate::dynamic::held_alone(&low),
                    zero,
                    experts: moe.is_some(),
                    room: Some(room),
                    rows: crate::dynamic::guess_rows(&low, false),
                    rings: h.rings,
                }))
            }
        };
        // (its draft model, where it has no keys of its own and so follows several sequences as a head does)
        let beside = draft.filter(|_| head.is_none() && block.is_none()).and_then(|flat| {
            let dir = draft_dir(a, packed);
            let of = HeadOf::beside(dir.as_deref(), (&d, c), &low, lossy.chunk, flat)?;
            Some(of.and_then(|of| never.map_or(Ok(of), |why| Err(why.to_string()))))
        });
        // (experts every token takes beside the routed ones, Inkling's: the expert cache places none of them, `experts::held`)
        let sink = d.desc.blocks.iter().any(|b| matches!(&b.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.sink > 0));
        // (a bank several layers read is one layer of the cache, its holder's: `MoeShape::moe` names the holders' layers alone, each bank's experts once)
        let experts = moe.map(|x| match (sink, &hb_experts) {
            (true, _) => Err("the expert cache places no expert every token takes beside the routed ones (shared experts in the router)".to_string()),
            // (a hummingbird directory's: places at the mean of its experts' bytes, those the computer's memory does not hold read from its expert files)
            (false, Some(hb)) => {
                x.cache_of(c, Layout::Tiered, weights, &dense).map(|k| CacheOf { place: hb.place, all: hb.all, disk: true, ..k }).map_err(|e| e.msg)
            }
            (false, None) => x.cache_of(c, layout, weights, &dense).map_err(|e| e.msg),
        });
        // (lossless, a place is the tiered layout's bound (`MoeShape::place`) where the level's items count the experts at its mean bits: the rest is what the
        // layers leave of the weights, the embedding, the head and the final norm, not the weights less the places' bytes of every expert)
        let rest = weights.saturating_sub(whole.iter().sum());
        let experts = experts.map(|x| x.map(|k| if lossless { CacheOf { base: rest, ..k } } else { k }));
        // (the head that guesses for several users: the model's own or a block draft model's, or else the draft model that reads the model's keys)
        let guesses = head.as_ref().or(beside.as_ref());
        let guesses = guesses.and_then(|h| h.as_ref().ok()?.room.as_ref());
        let longer_head = crate::plan::PASSES.map(|pass| guesses.map_or(0, |r| r.longer(lossy.chunk, pass)));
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
            cover: low.rings.iter().map(|r| crate::dynamic::pages::BLOCK * r.ratio.max(1)).max().unwrap_or(crate::dynamic::pages::BLOCK),
            draft,
            beside,
            draft_model: 0,
            head,
            smaller,
            experts,
            steps: (crate::dynamic::StepRoom::of(&low, lossy.chunk).of_server(served(a)), asked.unwrap_or(LOSSY_CTX).max(LOSSY_MIN_CTX), !a.has("no-draft")),
            longer: if layout == Layout::Hummingbird { None } else { pass_more(&d, &low, lossy.chunk, longer_head) },
            wider: 0,
            layers: Some(LayerBytes { whole, dense, ram, ram_refused, embed: embedding, head: head_bytes, low: marked(a, low) }),
            tables,
            tower: tower_gpu,
            embed,
            layered,
            copies,
        })
    }

    /// The bytes the tables a description reads by rows on the host (`host`: `tables::host_names`, of the description `d`) are stored in, which a load maps
    /// and the load mode `lock` locks (src/dynamic/tables.rs): the glyd-v7 directory's own where `packed` is one that holds them, else the release's files'
    /// headers where they are had (`sizes::Table::find`: here, or the Hub's by ranges), else their shapes, a value in bf16 (a table stored in FP8 a byte, with
    /// its scales' four); each tensor's by its name.
    fn host_tables(
        model: &str,
        packed: Option<&Path>,
        host: &std::collections::HashSet<String>,
        d: &crate::runtime::describe::Described,
    ) -> std::collections::HashMap<String, u64> {
        type Each = std::collections::HashMap<String, u64>;
        if host.is_empty() {
            return Each::new();
        }
        // (a table at 4 bits stands for its bf16 name: `formats::stands_for`)
        let of = |t: &crate::sizes::Table| -> Each {
            let mut each = Each::new();
            for r in &t.rows {
                let name = crate::formats::stands_for(&r.name);
                if host.contains(name.as_ref()) {
                    *each.entry(name.into_owned()).or_default() += r.bytes;
                }
            }
            each
        };
        let some = |e: &Each| e.values().sum::<u64>() > 0;
        if let Some(e) = packed.and_then(|p| crate::sizes::Table::from_dir(p).ok()).map(|t| of(&t)).filter(some) {
            return e;
        }
        if let Some(e) = crate::sizes::Table::find(model).map(|t| of(&t)).filter(some) {
            return e;
        }
        let scales: std::collections::HashSet<&String> = d.scales.values().collect();
        host.iter()
            .filter_map(|n| {
                let values = d.shapes.get(n)?.iter().product::<usize>() as u64;
                let each = if d.scales.contains_key(n) {
                    1
                } else if scales.contains(n) {
                    4
                } else {
                    2
                };
                Some((n.clone(), values * each))
            })
            .collect()
    }

    /// The GPU memory the vision tower of the description `d` (of the config `m`) takes while it reads an image of the most pixels a run takes
    /// (`--image-pixels`, else 1,048,576: src/dynamic/images.rs `MAX_PIXELS`), which the executor keeps free beside its pools from the load on (src/dynamic/
    /// images.rs `Images::reserve`, src/dynamic/rows.rs) and takes for each image: the buffer of one step's weights, copied from the files mapped, and the
    /// image's rows (`vision::Tower::bytes`, `tower::Stages::bytes`). No GPU holds the tower's weights between images (Qwen4's tower is 0.83 GiB in its
    /// files; an image of 1,024 tokens took 148 MiB at its peak on an RTX 4080 SUPER). The most pixels are the processor's reading's (src/vision.rs
    /// `Prep::load_stages`): a tower of slices' thumbnail and slices, a tower of tiles' largest grid and its base tile, the tiles of a page or the crops run at once, else the run's bound (a processor
    /// whose own is lower makes the room smaller). 0 where the description has no tower the executor runs (`Images::open`'s choice, `takes`).
    pub(crate) fn tower_room(d: &crate::runtime::describe::Described, m: &ModelConfig) -> u64 {
        if !m.has_vision() || d.vision.is_none() {
            return 0;
        }
        let patches = most_patches(d);
        if let Some(t) = &d.tower {
            return if crate::tower::takes(t).is_err() { 0 } else { crate::tower::Stages::bytes(t, patches) as u64 };
        }
        match &d.desc.vision {
            Some(v) if crate::vision::Tower::takes(v).is_ok() => crate::vision::Tower::bytes(v, patches) as u64,
            _ => 0,
        }
    }

    /// The most patches the vision tower of the description `d` has on the GPU at once (`tower_room`'s rule); 0 where it has no tower.
    pub(crate) fn most_patches(d: &crate::runtime::describe::Described) -> usize {
        let most = crate::dynamic::images::MAX_PIXELS.get().copied().unwrap_or(1 << 20);
        let Some(t) = &d.tower else {
            return d.desc.vision.as_ref().map_or(0, |v| most / (v.patch.max(1) * v.patch.max(1)));
        };
        let pixels = match (&t.slices, &t.tiles) {
            _ if t.patches.frame_major => most,
            // (crops and an overview, some of them on the GPU at once)
            _ if t.crops.is_some() => t.crops.map_or(most, |c| c.at_once(t.patches.patch) * t.patches.patch * t.patches.patch),
            (Some(s), _) => (s.most + 1) * 2 * s.scale * s.scale,
            // (a page of tiles, some of them on the GPU at once: `tower::TILES`)
            (None, Some(tiles)) if tiles.grids.is_empty() => crate::tower::TILES * tiles.side * tiles.side,
            (None, Some(tiles)) => tiles.grids.iter().map(|g| g.0 * g.1).max().unwrap_or(0) + tiles.side * tiles.side,
            (None, None) => most,
        };
        let side = t.patches.patch.max(1);
        pixels / (side * side)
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
        let asked = if a.has("context") || a.has("ctx") { Some(a.either("context", "ctx", 0usize)?) } else { None };
        // (`rest`: a table in the place of the family's, `step_of`)
        let level = |part: usize, rest: Option<crate::parts::Parts>| -> Done<LevelOf> {
            let mut lv = level_at(a, model, &name, layout, c, gen, packed, asked, part, rest, false)?;
            lv.draft_model = draft_model_bytes(a, packed, layout, asked)?;
            lv.steps.0 = lv.steps.0.on_gpus(devs.iter().map(|t| t.cc), a.has("exact-replies"));
            Ok(lv)
        };
        // (the GPU's rule sizes the weights the GPUs hold; the tables read by rows on the host are the plan's too, #970)
        let plan = |lv: &LevelOf| lossy_plan_of(a, &name, layout, c, free, gpu, host, devs, asked, lv);
        let planned = |rest: Option<crate::parts::Parts>| -> Done<(LevelOf, LoadPlan)> {
            let lv = level(0, rest)?;
            let p = plan(&lv)?;
            let (lv, p) = pass_for_several(a, lv, p, devs, plan);
            Ok(longer_part(lv, p, |part| {
                let lv = level(part, rest)?;
                let p = plan(&lv)?;
                Ok(pass_for_several(a, lv, p, devs, plan))
            }))
        };
        // (a saved directory holds what it says)
        let own = packed.is_some() || crate::tune!("GLYD_ENGINE_PARTS").is_some();
        let by_token = || crate::runtime::describe::described(c).is_ok_and(|d| d.desc.embed.per_layer.is_some_and(|p| p.own));
        let by_token = layout == Layout::Int4 && by_token();
        let steps = c.family().filter(|_| !own).map_or(Vec::new(), |f| crate::parts::steps(f, layout, by_token));
        let (lv, p) = match steps.first() {
            None => planned(None)?,
            // (the family's own table, which a plan does not say: the first of its steps, or of a model with a table by token the last)
            Some(&first) => {
                let family = if by_token { crate::parts::Parts::of_config(c, layout) } else { first };
                step_of(steps.into_iter().map(|t| (t, planned(Some(t)))).collect(), family)?
            }
        };
        let rings = lv.head.as_ref().and_then(|h| h.as_ref().ok()).map_or(&[][..], |h| &h.rings);
        let p = with_embedding(lv.layers.iter().fold(p, |p, l| with_notes(a, p, &l.low, rings)).with_tables(lv.tables), lv.embed);
        let p = with_layered(p, lv.layered);
        let p = if copies_asked(a, devs.iter().max_by_key(|t| t.free)) { with_copies(p, lv.copies) } else { p };
        tables_locked(a, &name, &p, host)?;
        Ok(p)
    }

    /// `LevelOf::longer` of the model `d`, lowered to `low`, whose prompts are read in chunks of `chunk`; `head`: its draft head's.
    fn pass_more(d: &crate::runtime::describe::Described, low: &crate::dynamic::ModelDesc, chunk: usize, head: [u64; 2]) -> Option<[(u64, u64); 2]> {
        use crate::runtime::kinds::{Body, Ffn};
        let mut moe = Vec::new();
        for (blk, roles) in d.desc.blocks.iter().zip(&d.blocks) {
            let Body::Ffn(Ffn::Moe(e)) = &blk.body else { continue };
            // (the widest side of the matrices that a role's name begins with: an expert's own, and the shared expert's)
            let widest = |of: &str, all: bool| {
                let names = roles.iter().filter(|(r, _)| r.starts_with(of)).flat_map(|(_, s)| s.names().into_iter().take(if all { usize::MAX } else { 1 }));
                names.filter_map(|n| d.shapes.get(&*n)).filter(|s| s.len() > 1).flat_map(|s| s.iter().rev().take(2).copied()).max().unwrap_or(0)
            };
            let width = e.latent.as_ref().map_or(low.hidden, |l| l.dim.max(1));
            let row = crate::dynamic::ExpertRow {
                experts: e.experts + e.zero_experts,
                top_k: e.router.top_k,
                inter: widest("experts_down", false),
                width,
                gated: e.expert.gated,
                shared: widest("shared", true),
            };
            if !moe.iter().any(|m| *m == row) {
                moe.push(row);
            }
        }
        let [most, half] = crate::plan::PASSES.map(|pass| crate::dynamic::longer_pass(low, &moe, chunk, pass));
        Some([(most?, head[0]), (half?, head[1])])
    }

    /// Whether the plan `p` has the whole model on one GPU: no stages, no layers across GPUs, and none of its matrices in the computer's memory.
    fn whole_on_one(p: &LoadPlan) -> bool {
        p.experts.is_none() && p.spread.as_ref().is_none_or(|s| s.devices.len() <= 1 && s.cuts.is_empty() && s.dense == 0 && !s.across)
    }

    /// Whether the passes of the plan `p` on the GPU `t` hold several whole prompts where they have the room (`ModelStep::pass_fixed`): a server's of more users than one, whose whole model is on a GPU of a
    /// class that was measured, a whole Hopper GPU. Not where every reply is to be the reply alone, nor for two models that share the GPU, nor in 12-bit pages, nor for an input read both ways.
    fn several_on(a: &Args, p: &LoadPlan, t: Option<&Target>) -> bool {
        let hopper = crate::dynamic::by_cost_asked().unwrap_or_else(|| t.is_some_and(whole_hopper));
        let writes = crate::runtime::context::Context::current().embedding.get().is_none();
        hopper && whole_on_one(p) && writes && served(a) && p.users > 1 && p.draft == 0 && !p.kv12 && !a.has("exact-replies") && !a.has("with")
    }

    /// Whether the plan `w`, with a room that `p` has not, takes little for it that a reply needs more: as many users, a draft head's guesses as before, `p`'s context or at least the one a plan keeps before it
    /// takes a lower level, and at most one part in `GUESS_SHARE` of the memory for the conversations (as for a round of guesses, `guessed_or_plain`).
    fn costs_little(w: &LoadPlan, p: &LoadPlan) -> bool {
        let guesses = |x: &LoadPlan| x.head.held().map(|h| h.places);
        w.users >= p.users
            && whole_on_one(w)
            && guesses(w) == guesses(p)
            && (w.context >= p.context || w.context >= crate::plan::PREFERRED_CTX)
            && p.kv.saturating_sub(w.kv) <= p.kv / crate::dynamic::GUESS_SHARE as u64
    }

    /// The plan `p` of the level `lv` with room for passes of several whole prompts (the most of `PASSES` that fits), where its passes hold them (`several_on`) and the room costs its conversations little (`costs_little`). Else
    /// `p` as it is. `plan` makes the plan of a level's needs.
    fn pass_for_several(a: &Args, mut lv: LevelOf, p: LoadPlan, devs: &[Target], plan: impl Fn(&LevelOf) -> Done<LoadPlan>) -> (LevelOf, LoadPlan) {
        if !several_on(a, &p, devs.iter().max_by_key(|t| t.free)) {
            return (lv, p);
        }
        for ((model, head), pass) in lv.longer.into_iter().flatten().zip(crate::plan::PASSES) {
            lv.wider = model + if p.head.held().is_some() { head } else { 0 };
            if let Some(w) = plan(&lv).ok().filter(|w| costs_little(w, &p)) {
                return (lv, LoadPlan { pass, ..w });
            }
        }
        (LevelOf { wider: 0, ..lv }, p)
    }

    /// The plan `p` of the level `lv` with the longest part of a prompt in a pass (`PARTS`) that costs no user anything, where its passes hold several whole prompts (`LoadPlan::pass`) and the family's own chunk is
    /// shorter: as many users, the same guesses, as many rows a pass and no shorter context. Else `p` as it is. `plan` makes the plan of a part, whose needs count what it takes more of every user's
    /// memory before the context is given out.
    fn longer_part(lv: LevelOf, p: LoadPlan, plan: impl Fn(usize) -> Done<(LevelOf, LoadPlan)>) -> (LevelOf, LoadPlan) {
        // (GLYD_ENGINE_SEQ_PART=N, a development build's: a part of N tokens alone is asked for, and of none more than the family's chunk where N is no more)
        let asked = crate::tune!("GLYD_ENGINE_SEQ_PART").and_then(|v| v.parse::<usize>().ok());
        let guesses = |x: &LoadPlan| x.head.held().map(|h| h.places);
        for part in asked.map_or(crate::plan::PARTS.to_vec(), |n| vec![n]).into_iter().filter(|&n| p.pass > 0 && n > p.chunk) {
            let Ok((l, w)) = plan(part) else { continue };
            if w.pass >= p.pass && w.users >= p.users && w.context >= p.context && guesses(&w) == guesses(&p) && whole_on_one(&w) {
                return (l, w);
            }
        }
        (lv, p)
    }

    /// Under `--load-mode lock` (#970), the computer's memory the plan `p` of the model `name` takes with the tables it reads by rows locked there: those, the
    /// experts and dense layers it keeps there, the server's own besides those (`host_own`) and the margin kept for the system; refused in words where `host`
    /// (the computer's free memory; None: it does not say, and is taken to have enough) holds less. The other modes leave the tables in the page cache, which
    /// the system takes back as it needs.
    pub(crate) fn tables_locked(a: &Args, name: &str, p: &LoadPlan, host: Option<u64>) -> Done<()> {
        let Some(h) = host.filter(|_| p.tables > 0) else { return Ok(()) };
        if crate::load_mode::of(a)? != crate::load_mode::Mode::Lock {
            return Ok(());
        }
        let held = p.host_tier().saturating_sub(p.tables);
        let need = p.host_tier() + super::host_own(held) + super::host_margin();
        if need <= h {
            return Ok(());
        }
        // (beside the experts and dense layers it keeps there, and the server's own besides those, where it keeps any)
        let besides = match held {
            0 => String::new(),
            _ => format!(" beside the {} of weights it keeps there and {} the server's own", gib(held), gib(super::host_own(held))),
        };
        Err(Refusal::unsupported(
            format!(
                "{name} at the {} level with --load-mode lock locks its {} of tables read by rows in the computer's memory{besides}: {} with {} kept \
                 for the system (--host-margin GIB sets that), and this computer has {} free",
                p.level,
                gib(p.tables),
                gib(need),
                gib(super::host_margin()),
                gib(h)
            ),
            "Leave out --load-mode lock: the tables are then read through the page cache, which the system takes back as it needs; or free the computer's memory",
        ))
    }

    /// `lossy_plan_inner` of the level `lv` of the model `name`, at the context `asked` (None: the most that fits).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lossy_plan_of(
        a: &Args,
        name: &str,
        layout: Layout,
        c: &ModelConfig,
        free: u64,
        gpu: &str,
        host: Option<u64>,
        devs: &[Target],
        asked: Option<usize>,
        lv: &LevelOf,
    ) -> Done<LoadPlan> {
        let name = name.to_string();
        let tag = level_name(layout);
        crate::support::context_check(&name, lv.row, lv.max_pos, asked)?;
        // (its layers in stages at this level: where its row cuts them and its loader loads a stage, `LevelOf::layers`; the GPUs, this one where none are given)
        let stages = lv.layers.as_ref().filter(|_| lv.row.cuts_at(tag));
        let one = [Target { ordinal: 0, name: gpu.to_string(), cc: (0, 0), total: free, free, host, cublas: None, rate: 0.0, own_host: None }];
        let devs = if devs.is_empty() { &one[..] } else { devs };
        if a.flag("split").is_some() {
            let Some(cut) = stages else {
                return Err(Refusal::unsupported(
                    format!("{name} ({}) loads on one GPU at {tag}: its layers are not cut over GPUs at this level", lv.row.name),
                    "Leave out --split",
                ));
            };
            return lossy_chosen(a, &name, layout, &lv, cut, c, devs, asked, staged_seqs(a, &lv, cut)?);
        }
        // (served, the executor gives each of --users a sequence of its own in pools of blocks that hold up to the context of each (src/dynamic/rows.rs `page`): the
        // plan counts them. Measured on an A100: Qwen3.5-0.8B served to 8 took 5,054 MiB, planned for one at 3,037)
        let users = users_asked(a)?;
        // (one user's draft model drafts in rounds of its own, of which an engine runs one sequence's at a time (src/dynamic/rows.rs `serve_rows`). That of more users than one is planned as a draft head
        // that follows them is, where it can follow them (`LevelOf::beside`). For more users than it guesses for (`own_draft_for`), or where it cannot follow, the plan has none, and the loader loads
        // none (src/cli.rs `open_lossy`))
        let draft = lv.draft.filter(|_| users == 1).unwrap_or(0) + lv.draft_model;
        // (on a GPU that takes every guess a head has steps of more rows. A plan has the GPU's compute capability and not its processors: a slice of a Hopper GPU keeps room that it does not use)
        let every = devs.iter().any(|d| d.name == gpu && crate::dynamic::takes_every_guess(crate::fold::gpu_code(d.cc, &d.name), i32::MAX));
        let head = lv.head.as_ref().or(lv.beside.as_ref().filter(|_| users > 1 && own_draft_for(users, every)));
        let wider = head.filter(|_| every).map(|h| h.as_ref().map(HeadOf::every_guess).map_err(String::clone));
        let head = wider.as_ref().or(head);
        // (a server's keys and values in the executor's 12-bit pages where GLYD_KV=lossless asks for them, it has no draft model and its description has rings they
        // take, by its attention kinds: those rings at the pages' bytes a token, the others bf16, and what their pools spend once; taken by `one_gpu_pages`' rule)
        let twelve = twelve_pages(a) && draft == 0 && !lv.rings12.is_empty();
        let (n, pages) = (lv.needs(layout, users, false, served(a), draft), twelve.then(|| lv.needs(layout, users, true, served(a), draft)));
        // (the room of a round of guesses where it is worth it (`guessed_or_plain`). The 12-bit pages are not guessed ahead)
        let room = lv.layers.as_ref().map_or(0, |l| guess_room(a, &l.low));
        let guessing = (room > 0).then(|| n.guessing(room));
        let with_room = |p: LoadPlan| guessed_or_plain(guessing.as_ref().and_then(|g| one_gpu_pages(g, pages.as_ref(), free, asked, gpu).ok()), p, room);
        // (the model's own draft head beside a server's plan of the whole model on this GPU, where no other draft model is, and its keys and values are bf16: `Dyn::head_follows`. Its guesses ride
        // in the steps, and one that is not kept leaves its sequence the states of the place before it: such a plan has the head's places, a row's each, and no room for a round; a plan without
        // the head has the room and none of its places)
        let fitted = one_gpu_pages(&n, pages.as_ref(), free, asked, gpu).map(|p| match head {
            Some(Ok(h)) if served(a) && draft == 0 && !p.kv12 => match head_first(p.clone(), &n, h, lv.state, asked.is_some()) {
                w if w.head.held().is_some() => w,
                w => LoadPlan { head: w.head, ..with_room(p) },
            },
            Some(Ok(_)) if served(a) && draft == 0 => {
                LoadPlan { head: Head::Left("its guesses are not taken back from 12-bit pages (--kv lossless)".into()), ..with_room(p) }
            }
            Some(Err(why)) if served(a) && draft == 0 => LoadPlan { head: Head::Left(why.clone()), ..with_room(p) },
            _ => with_room(p),
        });
        // (a plan of anything else: it says that the head is left out)
        let apart = |p: LoadPlan| match head {
            Some(_) if served(a) && draft == 0 => LoadPlan { head: Head::Left("the whole model is not on one GPU".into()), ..p },
            _ => p,
        };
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
            match lossy_stages(&lv, cut, layout, c, devs, asked, host, host_asked, staged_seqs(a, &lv, cut)?) {
                Ok(p) => return Ok(apart(p)),
                Err(why) => also = format!("; in stages over its {} GPUs {why}", devs.len()),
            }
        }
        // (at penguin too, where the dense engine holds the experts lossless: the expert cache holds them as it holds the release's on the dynamic route, each
        // stack's tiered pack cut per expert, every one in the computer's memory and copied to a place as the router asks: src/dynamic/experts.rs `held`)
        // (the whole model on the GPU with less context than a conversation takes, where neither that nor a cache of experts was asked for: its experts go to the computer's memory where they fit there, slower and with the longer context)
        let least = crate::plan::PREFERRED_CTX.min(lv.max_pos);
        let short = fitted.as_ref().ok().filter(|p| asked.is_none() && cache.is_none() && whole_on_one(p) && p.context < least).map(|p| p.context);
        if let Some(src) = lv.experts.as_ref().filter(|_| fitted.is_err() || cache.is_some() || short.is_some()) {
            // (its context the one asked, else LOSSY_CTX, every one of its users holding it)
            let ctx = asked.unwrap_or(LOSSY_CTX).min(lv.max_pos.max(LOSSY_MIN_CTX));
            match src.as_ref().map_err(String::clone).and_then(|src| {
                experts_in_ram(src, n.kv(n.users as u64, ctx), n.chunks[0].1, layout, free, host, cache, host_asked, gpu).map(|plan| (plan, src))
            }) {
                Ok((plan, src)) => {
                    let p = apart(LoadPlan { experts: Some(plan), whole_at: short, ..n.plan_at(ctx, n.chunks[0], free, gpu) });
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
        // (a row whose penguin stays the one-GPU route's (`Route::penguin_one_gpu`), where its stages over several do not hold it either: one GPU, with layers
        // in the computer's memory, as its plan was before its row cut its layers)
        let one_gpu = devs.len() == 1 || stages.is_none() || lv.row.route.penguin_one_gpu;
        let ram = lv.layers.as_ref().filter(|_| lv.row.route.dense_in_ram && one_gpu);
        if let (Err(_), Some(cut), None, Some(t)) = (&fitted, ram, lv.experts.as_ref(), main) {
            match cut.ram_refused {
                // (none may be there at this level (looped depth; a lossless level of matrices released in FP8): the computer's memory is not what it lacks)
                Some(why) => dense_why = Some((why.to_string(), false)),
                None => {
                    let there = |x: &Needs| dense_in_ram(x, pages.as_ref(), &cut.ram, free, asked, gpu, t.ordinal, host, served(a));
                    match there(&n) {
                        Ok(p) => return Ok(apart(guessed_or_plain(guessing.as_ref().and_then(|g| there(g).ok()), p, room))),
                        Err(why) => dense_why = Some((why, true)),
                    }
                }
            }
        }
        fitted.map_err(|s| {
            // (a level that does not fit, of a model with a smaller download that does: that one first, with its draft model, at the shortest context a plan takes)
            let alt = lv.smaller.as_ref().and_then(|d| {
                let need = d.weights + n.per_seq + d.draft + n.chunks[0].1 + reserve_of(free) + LOSSY_MIN_CTX as u64 * n.per_token;
                (need <= free)
                    .then(|| format!("glyd run {} fits: the {} level, about {} at {LOSSY_MIN_CTX} tokens of context ({})", d.repo, d.level, gib(need), d.what))
            });
            // (the need is one sequence's context and, where the users have states, every user's states: the scheduler shares one context's pools, `Needs::fewer`)
            let mut r = too_big(&name, tag, gpu, free, if n.per_user > 0 { n.users } else { 1 }, &s, asked, draft > 0, alt);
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
        // (a server's pools hold every user's states and one user's context at the least (src/dynamic/rows.rs `page`; the one-GPU rule's least too,
        // `Needs::kv_shared`), here every other user's sliding rings too (`per_seq`): as few layers there as leave the room for that. On the RTX 4080 SUPER,
        // Qwen3.8-27B served to 4 at wren with the fewest layers the rule took was refused at its pools, 0 MiB of them beside the states)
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
                 them and {} kept for the system, which {} sets), and this computer has {} free",
                gib(all + super::host_keep(all)),
                gib(all),
                gib(super::host_own(all)),
                gib(super::host_margin()),
                super::margin_way(),
                gib(h)
            ));
        }
        p.weights = n.weights;
        calibrated(&mut p, free, keep);
        p.spread = Some(crate::plan::Spread {
            cuts: Vec::new(),
            devices: vec![ordinal],
            across: false,
            nccl: false,
            wide: None,
            coded: false,
            twelve: false,
            places: Vec::new(),
            experts_per_layer: 0,
            host_bytes: 0,
            host_per_stage: vec![0],
            gpu_bytes: on_gpu(k),
            dense: k,
            dense_bytes: all,
            stage_bytes: vec![on_gpu(k) + p.kv],
        });
        Ok(p)
    }

    /// The sequences a lossy level's stages hold (`lossy_stages`, `lossy_chosen`): a server's users (`--users`), each one's own in every stage as the
    /// executor's stages keep them (`Dyn::add_seqs`, #614), where its layers hold several sequences (no operation that keeps a sequence's data outside its rings
    /// and states: `rows::one_sequence_op`) and its row has no drafting head; else one, as a run's.
    fn staged_seqs(a: &Args, lv: &LevelOf, cut: &LayerBytes) -> Done<usize> {
        let users = users_asked(a)?;
        Ok(if served(a) && users > 1 && !lv.row.drafts && crate::dynamic::one_sequence_op(&cut.low).is_none() { users } else { 1 })
    }

    /// A lossy level's layers cut into stages over the GPUs `devs` by the dynamic route's rule (`size_dynamic_held`'s): each GPU's room its free memory less the
    /// reserve and the lossy engine's work (each stage is one engine); each layer its bytes at the level and its share of one sequence's keys, values and states
    /// at the context (`rows::layer_rooms`: stages hold one sequence, as the dynamic route's do), and what of an engine's work goes with it (`on_one_gpu`); the
    /// rest (the embedding, the head) with the stage that holds it (`Ends`), a stage beginning only where one may (`stage_starts`); every expert on the GPUs where they hold them (`plan_cuts_at`), else the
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
        seqs: usize,
    ) -> Result<LoadPlan, String> {
        let nl = cut.whole.len();
        // (each GPU's room less what every stage's engine works in; what goes with a layer, and the vision tower's room with the first, is planned with the layers)
        let (work, lone) = lv.staged_work(seqs, nl);
        let room: Vec<(i32, u64)> = devs.iter().map(|t| (t.ordinal, t.free.saturating_sub(work + reserve_of(t.free)))).collect();
        let rates: Vec<f64> = devs.iter().map(|t| t.rate).collect();
        let (starts, rest) = (stage_starts(c, nl), lv.weights.saturating_sub(cut.whole.iter().sum()));
        let top = LOSSY_CTX.min(lv.max_pos.max(LOSSY_MIN_CTX));
        let tries: Vec<usize> = match asked {
            Some(x) => vec![x],
            None => std::iter::successors(Some(top), |&x| (x / 2 >= LOSSY_MIN_CTX).then_some(x / 2)).collect(),
        };
        let (free, fixed) = (devs.iter().map(|t| t.free).sum::<u64>(), lone.iter().sum::<u64>() + devs.iter().map(|t| work + reserve_of(t.free)).sum::<u64>());
        // (the whole model on the GPU with the most room where that holds it; else cut, each end's matrices with the stage that holds them)
        let ends = Ends::of(rest, cut.embed, cut.head);
        let over = |kv: &[u64]| {
            let per = both(&both(&cut.whole, kv), &lone);
            let whole = plan_cuts_rated(&per, rest, &room, &rates, &starts).filter(|(cuts, _)| cuts.is_empty());
            whole.or_else(|| plan_cuts_rated(&ends.on(&per), 0, &room, &rates, &starts))
        };
        let mut why = String::new();
        // (a server's users each a sequence of its own in every stage, each user's keys, values and states of its layers at the context (`Dyn::add_seqs`, #614), as
        // the dynamic route's stages hold them: at the longest context where they fit so, every expert on the GPUs; else one sequence, as before)
        if seqs > 1 {
            for &ctx in &tries {
                let kv: Vec<u64> = crate::dynamic::layer_rooms(&cut.low, ctx, lv.chunk).iter().map(|k| k * seqs as u64).collect();
                if let Some((cuts, devices)) = over(&kv) {
                    return Ok(staged(lv, cut, layout, ctx, &kv, devs, cuts, devices, None, seqs));
                }
            }
        }
        for ctx in tries {
            let kv = crate::dynamic::layer_rooms(&cut.low, ctx, lv.chunk);
            if let Some((cuts, devices)) = over(&kv) {
                return Ok(staged(lv, cut, layout, ctx, &kv, devs, cuts, devices, None, 1));
            }
            let seq = kv.iter().sum::<u64>();
            // (a row whose stages keep no expert cache (`Support::stages_cache_experts`): every expert on the GPUs, or not in stages)
            let Some(src) = lv.experts.as_ref().filter(|_| lv.row.stages_cache_experts()) else {
                why = format!("it needs about {} of GPU memory at {ctx} tokens of context, and they have {} free", gib(lv.weights + seq + fixed), gib(free));
                continue;
            };
            let src = &CacheOf { apart: apart(devs), ..src.as_ref().map_err(String::clone)?.clone() };
            let least = 2 * src.top_k;
            let ask = CacheAsk { least: Some(least), ram_least: Some(least), host_memory: asked_host };
            match cached_or_cut(src, &src.cut(cut.embed, cut.head), &room, &kv, &lone, &|src, kv| expert_cache_with(src, ask, &room, kv, host)) {
                Ok((src, k)) => return Ok(staged(lv, cut, layout, ctx, &kv, devs, k.cuts.clone(), k.devices.clone(), Some((&src, k)), 1)),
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
                Err(CacheShort::Apart { hold }) => why = apart_words(src.all, hold),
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
    /// (`split::split_args`: GPU 0 for each where none are named; a GPU named twice holds both stages), every expert on them, `seqs` sequences (a server's
    /// users, `staged_seqs`) where each GPU holds its stages with them, else one, at the context asked (else LOSSY_CTX, the model's longest where shorter); refused in words where the cuts are not inside the layers in order with one GPU more than cuts, a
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
        seqs: usize,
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
        let one = crate::dynamic::layer_rooms(&cut.low, ctx, lv.chunk);
        let rest = lv.weights.saturating_sub(cut.whole.iter().sum());
        let bounds: Vec<usize> = std::iter::once(0).chain(cuts.iter().copied()).chain(std::iter::once(nl)).collect();
        // (each GPU's stages: their layers' bytes and their share of the sequences, with what is no layer's by the stage that holds it (`Ends`) and what of the
        // engine's work goes with a layer; the first GPU whose stages take more than its room, with what they take and what it has)
        let (work, lone) = lv.staged_work(seqs, nl);
        let whole = Ends { first: rest, last: 0, once: 0 };
        let ends = if cuts.is_empty() { whole } else { Ends::of(rest, cut.embed, cut.head) };
        let over = |kv: &[u64]| -> Option<(i32, u64, u64)> {
            let per = ends.on(&both(&both(&cut.whole, kv), &lone));
            devs.iter().filter(|t| devices.contains(&t.ordinal)).find_map(|t| {
                let on = devices.iter().filter(|&&d| d == t.ordinal).count() as u64;
                let held: u64 = (0..devices.len()).filter(|&k| devices[k] == t.ordinal).map(|k| per[bounds[k]..bounds[k + 1]].iter().sum::<u64>()).sum();
                // (each stage its own engine's work: a GPU named twice holds two)
                let room = t.free.saturating_sub(on * work + reserve_of(t.free));
                (held > room).then_some((t.ordinal, held, room))
            })
        };
        // (a server's users where every GPU holds its stages with each user's sequence, as the plan's own cut holds them (`lossy_stages`))
        let many: Vec<u64> = one.iter().map(|k| k * seqs as u64).collect();
        if seqs > 1 && over(&many).is_none() {
            return Ok(staged(lv, cut, layout, ctx, &many, devs, cuts, devices, None, seqs));
        }
        let kv = one;
        if let Some((gpu, held, room)) = over(&kv) {
            return Err(Refusal::unsupported(
                format!(
                    "{name} at the {} level cut before {cuts:?}: GPU {gpu} takes about {} of its stages' weights and sequence at {ctx} tokens of context, and has {} for them",
                    level_name(layout),
                    gib(held),
                    gib(room)
                ),
                "Cut elsewhere, or leave out --split: the plan cuts the layers as the GPUs hold them",
            ));
        }
        Ok(staged(lv, cut, layout, ctx, &kv, devs, cuts, devices, None, 1))
    }

    /// The plan of a lossy level in stages (`lossy_stages`, `lossy_chosen`): stage k the layers from its cut on `devices[k]`, `seqs` sequences of `ctx` tokens
    /// (`kv` each layer's share of them all), each GPU the lossy engine's work and the reserve; every expert on the GPUs, or (`cached`: its source and the rule's plan) in the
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
        seqs: usize,
    ) -> LoadPlan {
        let used: Vec<&Target> = devs.iter().filter(|t| devices.contains(&t.ordinal)).collect();
        let seq = kv.iter().sum::<u64>();
        let (work, lone) = lv.staged_work(seqs, cut.whole.len());
        // (what is no layer's: on the one GPU, or with the stages that hold it (`Ends`), the embedding with two of them where it is the head too)
        let rest = lv.weights.saturating_sub(cut.whole.iter().sum());
        let ends = Ends::of(rest, cut.embed, cut.head);
        let weights = if cuts.is_empty() { lv.weights } else { lv.weights + (ends.first + ends.last).saturating_sub(rest + ends.once) };
        let routed: Vec<u64> = cut.whole.iter().zip(&cut.dense).map(|(w, d)| w.saturating_sub(*d)).collect();
        let (gpu_bytes, experts, places, per_layer, host_bytes) = match &cached {
            Some((src, k)) => {
                (k.on_gpus.saturating_sub(seq), Some(src.plan(k.places.iter().min().copied().unwrap_or(0), false, k.ram)), k.places.clone(), k.experts, k.all)
            }
            None => (weights, None, Vec::new(), 0, 0),
        };
        // (each stage's bytes: its layers' at the level with their share of the sequence, the rest with the stages that hold it; where the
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
                let per = both(&cut.whole, kv);
                match cuts.is_empty() {
                    true => crate::plan::stage_bytes_of(&per, rest, &cuts, devices.len()),
                    false => crate::plan::stage_bytes_of(&ends.on(&per), 0, &cuts, devices.len()),
                }
            }
        };
        LoadPlan {
            kind: lv.kind,
            family: lv.row.name,
            level: level_name(layout),
            layout,
            context: ctx,
            users: seqs,
            chunk: lv.chunk,
            pass: 0,
            weights,
            bf16: lv.bf16,
            kv: seq,
            kv12: false,
            notes: 0,
            places: 0,
            // (each stage its engine's work: a GPU named twice works for two; what goes with a layer once, the vision tower's room with the first, `on_one_gpu`)
            work: devices.len() as u64 * work + lone.iter().sum::<u64>(),
            draft: 0,
            head: Head::None,
            guesses: 0,
            reserve: used.iter().map(|t| reserve_of(t.free)).sum(),
            free: used.iter().map(|t| t.free).sum(),
            gpu: used.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "),
            experts,
            spread: Some(crate::plan::Spread {
                host_per_stage: stage_shares(&routed, &cuts, host_bytes),
                cuts,
                devices,
                across: false,
                nccl: false,
                wide: None,
                coded: false,
                twelve: false,
                places,
                experts_per_layer: per_layer,
                host_bytes,
                gpu_bytes,
                dense: 0,
                dense_bytes: 0,
                stage_bytes,
            }),
            tables: 0,
            embed: 0,
            layered: 0,
            rest: None,
            rest_else: Vec::new(),
            rest_plain: None,
            whole_at: None,
            copies: 0,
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
        work: u64,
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
        let rest = held + work + reserve_of(free) + kv;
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
        let room = cache.map_or(free.saturating_sub(work + reserve_of(free)), |b| held + kv + b);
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
            Err(CacheShort::Apart { hold }) => Err(apart_words(src.all, hold)),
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
                apart: Vec::new(),
            })
        }
    }

    /// An expert cache of `budget` bytes of a GPU's memory and nothing else on it (a development check's `--expert-cache GIB`) for the model of the config `m` at
    /// `layout`: the places a layer the one expert-cache rule gives (`expert_cache_with`), at least `least`, every expert in the computer's memory; None where fewer
    /// than `least` fit; an error where it has no experts.
    pub fn budget_cache(m: &ModelConfig, layout: Layout, budget: u64, least: usize) -> crate::ffi::Result<Option<CachePlan>> {
        let d = crate::runtime::describe::described(m)?;
        let x = MoeShape::of(&d, m).ok_or_else(|| crate::ffi::Error("no experts to cache".into()))?;
        let src = x.cache_of(m, layout, 0, &[])?;
        let ask = CacheAsk { least: Some(least), ram_least: None, host_memory: None };
        Ok(expert_cache_with(&src, ask, &[(0, budget)], &[], None)
            .ok()
            .map(|c| src.plan(c.places.first().copied().unwrap_or(0), layout == Layout::Hummingbird, src.all)))
    }

    /// What the planner counts of the model in `dir` with every expert on one GPU, and with its experts in the expert cache at `places` a layer: the GPU's
    /// weights each way (the places' bytes on it with the cache), the cache's layers (a bank several layers read one of them, its holder's) and every
    /// expert's bytes there. At penguin (`layout` None) the dynamic route's figures (`release_experts`, tiered bf16 at its share), at a block level the lossy route's
    /// (`level_of`, `MoeShape::cache_of`: an expert's packs' bytes). A development check's (src/tiering.rs `tiercheck --held`), against what a load holds.
    #[cfg(feature = "dev")]
    pub(crate) fn held_plan(dir: &Path, layout: Option<Layout>, places: usize) -> crate::ffi::Result<HeldPlan> {
        let c = ModelConfig::load(dir)?;
        let nl = c.layers().unwrap_or(0);
        let refused = |r: Refusal| crate::ffi::Error(r.what);
        let src = match layout {
            None => release_experts(&crate::sizes::Table::from_dir(dir).map_err(crate::ffi::Error)?, &c, nl, false).map_err(refused)?,
            Some(l) => {
                let name = dir.display().to_string();
                let gen = ModelConfig::generation(dir);
                let lv =
                    level_of(&Args::from(["run".to_string(), name.clone()]), &name, &short_name(&name), l, &c, gen.as_deref(), None, None).map_err(refused)?;
                lv.experts.ok_or_else(|| crate::ffi::Error(format!("{name}: no experts to keep in the expert cache")))?.map_err(crate::ffi::Error)?
            }
        };
        let (rest, at) = (src.base + src.dense.iter().sum::<u64>(), src.places_bytes(0..src.moe.len(), places));
        Ok(HeldPlan { resident: rest + src.all, cached: rest + at, layers: src.layers(), experts: src.all })
    }

    /// `held_plan`'s figures, in bytes.
    #[cfg(feature = "dev")]
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct HeldPlan {
        pub resident: u64,
        pub cached: u64,
        pub layers: usize,
        pub experts: u64,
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
        /// Where the GPUs are of several computers (a cluster's machines, `apart`): each GPU's number and its computer's free memory, which holds the experts of
        /// that GPU's layers alone. Empty: the GPUs share one computer's memory.
        pub apart: Vec<(i32, u64)>,
    }

    /// `CacheOf::apart` of the GPUs `devs`: more than one, each with the free memory of its own computer said.
    pub(crate) fn apart(devs: &[Target]) -> Vec<(i32, u64)> {
        let own: Vec<(i32, u64)> = devs.iter().filter_map(|t| Some((t.ordinal, t.own_host?))).collect();
        if devs.len() > 1 && own.len() == devs.len() {
            own
        } else {
            Vec::new()
        }
    }

    impl CacheOf {
        /// The source of a model that is cut over GPUs: what is no layer's with the first layer and the last (`Ends`: `embed` and `head` as `Ends::of` takes them).
        /// And `Ends::once` of it, for `cached_or_cut`.
        pub(crate) fn cut(&self, embed: u64, head: Option<u64>) -> (CacheOf, u64) {
            let ends = Ends::of(self.base, embed, head);
            (CacheOf { dense: ends.on(&self.dense), base: 0, ..self.clone() }, ends.once)
        }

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
    /// holds the rest is less than the least (`least` bytes); the GPUs leave too little room for the least places beside the layers' weights and sequences;
    /// the GPUs are of several computers (`CacheOf::apart`), whose memories, `hold` bytes of experts in all, do not hold each its own layers' experts.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum CacheShort {
        Memory { free: u64 },
        Asked { ram: u64, free: u64 },
        Held { ram: u64, least: u64 },
        Gpu,
        Apart { hold: u64 },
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
        // (the GPUs of several computers: each computer's memory holds the experts of its own layers, less its margin and the server's own there)
        let apart = !c.apart.is_empty() && !c.disk && c.across <= 1;
        if let Some(h) = host.filter(|&h| !apart && !c.disk && c.all + super::host_keep(c.all) > h) {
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
        let (cuts, devices, places, held, freed) = if apart {
            let caps: Vec<u64> = room
                .iter()
                .map(|r| c.apart.iter().find(|a| a.0 == r.0).map_or(0, |a| super::host_holds(a.1.saturating_sub(super::margin_there(a.1)))))
                .collect();
            let each: Vec<u64> = (0..nl).map(|l| c.places_bytes(l..l + 1, c.experts)).collect();
            let plan = |caps: &[u64]| places_plan_apart(&dense, c.base, &c.moe, room, c.place, c.experts, least, &c.starts, &c.own, caps, &each);
            match plan(&caps) {
                Some((cuts, devices, places)) => (cuts, devices, places, 0, 0),
                None if plan(&vec![u64::MAX; room.len()]).is_some() => return Err(CacheShort::Apart { hold: caps.iter().sum() }),
                None => return Err(CacheShort::Gpu),
            }
        } else {
            places_plan_dense_own(&dense, c.base, &c.moe, at, c.place, c.experts, least, ram_of, &c.starts, &c.own).ok_or(CacheShort::Gpu)?
        };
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

    /// The expert cache of `src` by `plan` (the one rule on the GPUs of `room`, given a source and each layer's other bytes), with the bytes `lone` that go with a layer (`on_one_gpu`)
    /// planned beside its sequences' `kv`, and left out of what the plan says is on the GPUs: a plan's work has them. Where no one GPU holds it, planned as `apart`, the source
    /// as a model that is cut holds it (`CacheOf::cut`). The source that was planned, and its plan.
    pub(crate) fn cached_or_cut<E>(
        src: &CacheOf,
        (apart, once): &(CacheOf, u64),
        room: &[(i32, u64)],
        kv: &[u64],
        lone: &[u64],
        plan: &dyn Fn(&CacheOf, &[u64]) -> Result<Cached, E>,
    ) -> Result<(CacheOf, Cached), E> {
        let kv = both(kv, lone);
        let less = |k: Cached, more: u64| Cached { on_gpus: k.on_gpus - lone.iter().sum::<u64>() - more, ..k };
        match plan(src, &kv) {
            Ok(k) if k.cuts.is_empty() => Ok((src.clone(), less(k, 0))),
            Err(e) if room.len() == 1 => Err(e),
            _ => plan(apart, &kv).map(|k| (apart.clone(), less(k, *once))),
        }
    }

    /// `CacheShort::Apart` in words: every expert's bytes, and what the computers' memories hold of them.
    pub(crate) fn apart_words(all: u64, hold: u64) -> String {
        format!(
            "each machine keeps the experts of its own layers in its memory: they take {} in all, and the machines hold at most {} beside what each keeps for \
             its system ({}) and the server's own",
            gib(all),
            gib(hold),
            gib(super::host_margin())
        )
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
            CacheShort::Apart { hold } => Refusal::unsupported(
                format!("{name}: {}", apart_words(c.all, hold)),
                "Add a machine, or start it on machines with more memory free",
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
        let d = crate::runtime::describe::described(m).map_err(cannot)?;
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
            apart: Vec::new(),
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

    /// The routed experts of a model at the hummingbird level of the dense loader's row (`Support::hummingbird_dense`; src/hb_pack.rs): each decoder layer's
    /// experts' bytes as the expert store holds them (`hbg_store::layer_store_bytes`), a place's bytes their mean, and all of them.
    pub(crate) struct HbExperts {
        pub layers: Vec<u64>,
        pub place: u64,
        pub all: u64,
    }

    /// Why the hummingbird block (`dynamic::experts::held` over src/moe_hbg.rs) does not take the experts of the description `d`, in words; None where it does.
    pub(crate) fn hb_experts_refused(d: &crate::runtime::describe::Described) -> Option<String> {
        use crate::runtime::kinds::{Body, Ffn};
        d.desc.blocks.iter().find_map(|b| match &b.body {
            Body::Ffn(Ffn::Moe(m)) if m.out_norm.is_some() => {
                Some("its experts' outputs are each normed by a weight of their own, which the hummingbird level's experts are not".to_string())
            }
            Body::Ffn(Ffn::Moe(m)) if m.sink > 0 => {
                Some("experts every token takes sit beside its routed ones in the router, which the hummingbird level's experts do not".to_string())
            }
            Body::Ffn(Ffn::Moe(m)) if m.experts_from.is_some() => {
                Some("its layers read banks of experts other layers hold, which a hummingbird directory's layers do not".to_string())
            }
            _ => None,
        })
    }

    /// The experts of the model `model` (its description `d`, their shape `x`) at the hummingbird level of the dense loader's row: the directory's where `packed`
    /// is one made, or `model` is its path, else the planning directory of the one its first run makes (`hb_planned`: its release's headers, here or the Hub's),
    /// else the recipe's (hb40: a layer's 40% at 3 bits, the rest at 2) of its shape. Refused in words where the hummingbird block does not take its experts
    /// (`hb_experts_refused`), its layers' experts differ, or their width is not in runs of the rotation's.
    pub(crate) fn hb_experts_of(model: &str, d: &crate::runtime::describe::Described, x: &MoeShape, packed: Option<&Path>) -> Result<HbExperts, String> {
        if let Some(why) = hb_experts_refused(d) {
            return Err(why);
        }
        if x.differ() {
            return Err(crate::runtime::kinds::Mamba2::MOE_LAYERS_DIFFER_HB_NOT_RUN.to_string());
        }
        let Some(rot) = crate::hb_codec::block_of(x.width) else {
            return Err(format!(
                "its experts read a width of {}, and the hummingbird level's rotation takes widths in runs of {}",
                x.width,
                crate::hb_codec::MIN_BLOCK
            ));
        };
        let own = packed.map(Path::to_path_buf).or_else(|| local_dir(levels::split_tag(model).0));
        let made = own.and_then(|p| crate::hb_pack::HbDir::open(&p).ok().flatten());
        let planned = || hb_planned(model).ok().flatten().and_then(|(p, _)| crate::hb_pack::HbDir::open(&p).ok().flatten());
        let recs = match made.or_else(planned) {
            Some(h) => h.layers,
            None => (0..x.moe.len())
                .filter(|&l| x.moe[l])
                .map(|l| crate::hb_pack::LayerRec {
                    block: l,
                    layer: l,
                    file: String::new(),
                    width: x.width,
                    rot,
                    inter: x.inter,
                    gated: x.gated,
                    bits: crate::hb_codec::bits_by_use(&vec![0; x.experts], crate::hb_codec::HB40_PERCENT),
                })
                .collect(),
        };
        let mut layers = vec![0u64; x.moe.len()];
        let (mut all, mut count) = (0u64, 0usize);
        for r in &recs {
            let b = crate::hbg_store::layer_store_bytes(r).map_err(|e| e.msg)?;
            if let Some(v) = layers.get_mut(r.layer) {
                *v += b;
            }
            all += b;
            count += r.bits.len();
        }
        Ok(HbExperts { layers, place: all / count.max(1) as u64, all })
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
        Ok(CacheOf {
            dense,
            base,
            ram,
            moe,
            own: Vec::new(),
            place,
            experts,
            top_k: sh.topk,
            all,
            disk: true,
            across: 1,
            starts: stage_starts(m, nl),
            apart: Vec::new(),
        })
    }

    /// A release's experts as the cache takes them, each the same bytes (src/tiering.rs, R12: DeepSeek-V4's FP4 experts; GLM-5.3-Flash's FP8 ones, each packed on
    /// its own in places of the largest's bytes: about 7 bits a value where the release's bytes, which size the places here, are 8; bf16 ones (Muse Spark's, the
    /// Qwen3.5 layout's) in the lossless tiered layout, about 11 bits of 16, sized at a bf16 matrix's share as held): a place the mean of the experts' bytes as
    /// held, every one in the computer's memory (the disk holds hummingbird directories' experts alone). `m`: its config, parsed once.
    pub(crate) fn release_experts(table: &crate::sizes::Table, m: &ModelConfig, nl: usize, twelve: bool) -> Done<CacheOf> {
        let expert = routed;
        let bf16 = if twelve { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
        // (a bank several layers read, its tensors in no layer's name: its holder's layer's, once (`Described::bank_tensors`); its readers' layers hold none)
        let banks = crate::runtime::describe::described(m).map(|d| d.bank_tensors(nl)).unwrap_or_default();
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
        Ok(CacheOf {
            dense,
            base,
            ram,
            moe,
            own: Vec::new(),
            place,
            experts,
            top_k: sh.topk,
            all,
            disk: false,
            across: 1,
            starts: stage_starts(m, nl),
            apart: Vec::new(),
        })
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
        let p = codes_plan_with(name, table, c, row, pack, devs, host, &ask)?;
        tables_locked(a, name, &p, host)?;
        Ok(p)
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
            apart: Vec::new(),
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
            Some(_) => Some(crate::runtime::describe::described(c).map_err(cannot)?.attention_and_head()),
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
        let used: Vec<&Target> = if k.cut { devs.iter().collect() } else { crate::plan::first_most(devs, |t| t.free).into_iter().collect() };
        if used.is_empty() {
            return Err(Refusal::unsupported(format!("{name}: no GPU to plan it on"), ""));
        }
        // (each part's room: its GPU's free memory less the floor, shared by the parts named on it, less a part's scratch; the vision tower's room for an image,
        // which the first part's GPU keeps (#996), goes with the first layer)
        let tower = crate::runtime::describe::described(c).map_or(0, |d| tower_room(&d, c));
        let room: Vec<(i32, u64)> = used
            .iter()
            .map(|t| {
                let on = used.iter().filter(|x| x.ordinal == t.ordinal).count().max(1) as u64;
                (t.ordinal, (t.free.saturating_sub(floor) / on).saturating_sub(work))
            })
            .collect();
        let ask = CacheAsk { least: Some(k.places.unwrap_or(1)), ram_least: None, host_memory: k.host_memory };
        let first = |kv: u64| -> Vec<u64> { std::iter::once(kv).chain(std::iter::repeat_n(0, nl.saturating_sub(1))).collect() };
        let lone = first(tower);
        // (as a model that is cut holds what is no layer's: the embedding in the first part, the head in the last, each at its own layout)
        let apart = {
            let d = crate::runtime::describe::described(c).map_err(cannot)?;
            let bytes = |name: &str| {
                let at = hi.as_ref().filter(|(_, names)| names.contains(name)).map_or(layout_pct(k.layout), |h| h.0);
                crate::dynamic::split::layer_bytes_table(&on_gpu, nl, 100, at, &|n| n == name).1
            };
            src.cut(bytes(&d.embed), d.head.as_ref().map(|h| bytes(h)))
        };
        let seq = crate::dynamic::SeqRoom::of(&low, ctx, chunk);
        let served_kv = if k.served { seq.plan(k.users, u64::MAX).unwrap_or((k.users, 0)) } else { (1, one.iter().sum()) };
        // (the most users one GPU holds beside a place a layer, where the users asked do not fit: the way out a refusal names)
        let fewer = || {
            (1..k.users).rev().find(|&u| {
                let kv = seq.plan(u, u64::MAX).map_or(0, |p| p.1);
                k.served && !k.cut && expert_cache_with(&src, ask, &room, &first(kv + tower), host).is_ok()
            })
        };
        let planned = match &k.split {
            Some(cuts) => codes_stages(&apart.0, cuts, &room, &both(&one, &lone), ask, host).map(|c| ((1, one.iter().sum::<u64>()), c)),
            None => match expert_cache_with(&src, ask, &room, &first(served_kv.1 + tower), host) {
                Ok(c) if c.cuts.is_empty() => Ok((served_kv, c)),
                // (more than one GPU's layers: each part holds its share of one sequence)
                Ok(_) => cached_or_cut(&src, &apart, &room, &one, &lone, &|src, kv| expert_cache_with(src, ask, &room, kv, host))
                    .map(|(_, c)| ((1, one.iter().sum()), c)),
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
                CacheShort::Memory { .. } | CacheShort::Gpu | CacheShort::Apart { .. } => Refusal::unsupported(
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
        // (what the parts hold besides the experts: a tied embedding is in two of them)
        let held = if cache.cuts.is_empty() { always } else { apart.0.dense.iter().sum::<u64>() + apart.0.base - apart.1 };
        let gpu_bytes = held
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
            pass: 0,
            weights: held + src.all + tables,
            bf16: 0,
            kv,
            kv12: false,
            notes: 0,
            places: 0,
            work: work * cache.devices.len() as u64 + tower,
            draft: 0,
            head: Head::None,
            guesses: 0,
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
                nccl: false,
                wide: None,
                coded: false,
                twelve: false,
                places: cache.places,
                experts_per_layer: src.experts,
                host_bytes: src.all,
                host_per_stage,
                gpu_bytes,
                dense: 0,
                dense_bytes: 0,
                stage_bytes: Vec::new(),
            }),
            tables,
            embed: 0,
            layered: 0,
            rest: None,
            rest_else: Vec::new(),
            rest_plain: None,
            whole_at: None,
            copies: 0,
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
        let repo = format!("glyd/{}-hummingbird", short_name(model));
        // (where each pack's meta.json is held in memory: no directory on a disk, #449)
        let held = |folder: &str| Path::new(crate::hb_pack::PLANNED_ROOT).join("codes").join(&repo).join(folder);
        // (a release given by its files with its published packs: the guide's calculator plans them as `fit` plans the Hub's)
        if let Some(packs) = super::given_release(Some(model)).and_then(|g| g.packs.clone()) {
            return [format!("{mode}-v2"), mode.to_string()].into_iter().find_map(|folder| {
                let text = codes_meta(packs.get(&folder)?)?;
                let at = held(&folder);
                crate::cb_pack::hold_meta(&at, &text);
                Some(at)
            });
        }
        // (the published download where the Hub's cache holds it: the pack `run` loads)
        if let Some((_, pack)) = crate::qwen4x::PackMode::by_name(mode).and_then(|m| published_pack(model, m)) {
            return Some(pack);
        }
        if crate::hub::offline() || model.matches('/').count() != 1 {
            return None;
        }
        let hub = crate::hub::Hub::from_env();
        for folder in [format!("{mode}-v2"), mode.to_string()] {
            let at = store::cache_root().join("codes").join(&repo).join(&folder);
            if at.join("meta.json").exists() {
                return Some(at);
            }
            // (the Hub's meta.json held in memory, not written into the cache)
            if let Ok(text) = hub.text(&repo, "main", &format!("{folder}/meta.json")) {
                let at = held(&folder);
                crate::cb_pack::hold_meta(&at, &text);
                return Some(at);
            }
        }
        None
    }

    /// A codes pack's meta.json (glyd-x/1) of its recorded form (tests/fixtures/qwen4x_packs.json, a pack's entry: `hidden`, `intermediate`, `q` where it
    /// has one, and each layer's count of each format of its experts, the layers in order): each layer's file, its rotation's signs (all 1: a plan reads
    /// none) and its experts' formats in the order of the counts. What a plan reads of a published pack (`cb_pack::CbPack::open_dims`); None where the
    /// form is not one.
    pub fn codes_meta(recorded: &serde_json::Value) -> Option<String> {
        let hidden = recorded.get("hidden")?.as_u64()? as usize;
        let mut layers = serde_json::Map::new();
        for (l, counts) in recorded.get("layers")?.as_array()?.iter().enumerate() {
            let mut f: Vec<&str> = Vec::new();
            for (fmt, n) in counts.as_object()? {
                f.extend(std::iter::repeat_n(fmt.as_str(), n.as_u64()? as usize));
            }
            layers.insert(l.to_string(), serde_json::json!({"file": format!("layer-{l:03}.safetensors"), "s": vec![1; hidden], "f": f}));
        }
        let mut meta = serde_json::json!({"format": "glyd-x/1", "hidden": hidden, "intermediate": recorded.get("intermediate")?.as_u64(), "layers": layers});
        if let Some(q) = recorded.get("q").and_then(serde_json::Value::as_u64) {
            meta["q"] = q.into();
        }
        Some(meta.to_string())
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

    /// Each GPU's room for weights on the dynamic route: its free memory less the reserve and the route's work for one sequence (`dynamic_work_of`; a
    // plan's own counts its users at its context, `dynamic_work_for`. ponytail: measured figures for every model; the description's own numbers where a
    // model proves them too little)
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
        let p = size_dynamic_row(a, name, table, dir, c, row, devs, host, reach)?;
        tables_locked(a, name, &p, host)?;
        Ok(p)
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
        let as_it_is = !asked && row.default_ctx.is_some() && dir.is_some_and(|d| crate::gguf_held::of(d).is_some());
        let tries: Vec<usize> = if as_it_is {
            // (a GGUF as the file has it: the longest that fits, as its lossy levels have it, and the row's where none of these does)
            held_contexts(ctx, model_max.min(row.max_ctx.unwrap_or(usize::MAX)))
        } else if asked || row.default_ctx.is_some() {
            vec![ctx]
        } else {
            std::iter::successors(Some(ctx), |&c| (c / 2 >= LOSSY_MIN_CTX).then_some(c / 2)).collect()
        };
        let users = users_asked(a)?;
        let (mut first, last) = (None, tries.last().copied().unwrap_or(ctx));
        for ctx in tries {
            let plan = |wider: u64| size_dynamic_at(a, name, table, dir, c, row, devs, host, reach, ctx, users, wider);
            match plan(0) {
                // (a GGUF's longer context takes no user's place: the row's own is the last that is tried)
                Ok(p) if as_it_is && p.users < users && ctx != last => continue,
                Ok(p) => return Ok(own_head(a, name, dir, c, devs, several_dynamic(a, name, c, devs, p, plan)?)),
                Err(r) => {
                    first.get_or_insert(r);
                }
            }
        }
        Err(first.expect("a context was tried"))
    }

    /// The contexts tried for a GGUF as the file has it where none is named: `TARGET_CTX`, `REST_CTX` and three quarters of that where they are longer than the row's own, `ctx`, and no longer than `most`; then that one.
    pub(crate) fn held_contexts(ctx: usize, most: usize) -> Vec<usize> {
        [super::TARGET_CTX, REST_CTX, REST_CTX / 4 * 3].into_iter().filter(|&c| c > ctx && c <= most).chain([ctx]).collect()
    }

    /// The dynamic route's plan `p` of the model `c` with room for passes of several whole prompts, as `pass_for_several` gives a level's: `plan` makes the plan whose engine works in so many bytes more. Each
    /// prompt is read in chunks of `DYN_CHUNK` as before, those of several users in one pass. Not at the hummingbird level, whose experts' own buffers `ExpertRow` does not count.
    fn several_dynamic(a: &Args, name: &str, c: &ModelConfig, devs: &[Target], p: LoadPlan, plan: impl Fn(u64) -> Done<LoadPlan>) -> Done<LoadPlan> {
        let on = p.spread.as_ref().and_then(|s| s.devices.first()).and_then(|d| devs.iter().find(|t| t.ordinal == *d));
        if p.level == "hummingbird" || !several_on(a, &p, on) {
            return Ok(p);
        }
        let d = crate::runtime::describe::described(c).map_err(cannot)?;
        let more = pass_more(&d, &lowered(name, c, p.context + DYN_CHUNK + 16)?, DYN_CHUNK, [0; 2]);
        for ((more, _), pass) in more.into_iter().flatten().zip(crate::plan::PASSES) {
            if let Some(w) = plan(more).ok().filter(|w| costs_little(w, &p)) {
                return Ok(LoadPlan { pass, ..w });
            }
        }
        Ok(p)
    }

    /// The dynamic route's plan `p` of the model `c` with the model's own draft head beside it, for a server's sequences, where the whole model is on one GPU: at the lossless level as at the others, by the
    /// same rule (`with_head`: no user and no token of context is given up for it). Where it is left out the plan says why. A run, a server told not to draft and one with a draft model say nothing.
    fn own_head(a: &Args, name: &str, dir: Option<&Path>, c: &ModelConfig, devs: &[Target], p: LoadPlan) -> LoadPlan {
        if !served(a) || a.has("no-draft") || p.draft > 0 || p.head != Head::None {
            return p;
        }
        let left = |why: String, p: LoadPlan| LoadPlan { head: Head::Left(why), ..p };
        let Ok(d) = crate::runtime::describe::described(c) else { return p };
        // (a copy that was saved without it, or a checkpoint whose maker left it out)
        let there = dir.is_none_or(|x| !glyd_gpu::safetensors::holds_checkpoint(x) || crate::runtime::describe::holds_head_in(x, &d));
        if !there || !matches!(crate::dynamic::split::lowered_head(&d, p.context), Ok(Some(_))) {
            return p;
        }
        if p.level == "hummingbird" {
            return left(format!("a server does not load it at the {} level yet", p.level), p);
        }
        if p.kv12 {
            return left("its guesses are not taken back from 12-bit pages (--kv lossless)".into(), p);
        }
        let whole = |s: &crate::plan::Spread| s.devices.len() == 1 && s.cuts.is_empty() && !s.across && !s.coded && s.host_bytes == 0 && s.dense == 0;
        let Some(gpu) = p.spread.as_ref().filter(|s| whole(s)).and_then(|s| devs.iter().find(|t| s.devices.first() == Some(&t.ordinal))) else {
            return left("the whole model is not on one GPU".into(), p);
        };
        let model = a.pos.get(1).map_or(name, String::as_str);
        let lv = match level_at(a, model, name, p.layout, c, None, None, Some(p.context), p.chunk, None, true) {
            Ok(lv) => lv,
            Err(r) => return left(r.what, p),
        };
        let h = match &lv.head {
            Some(Ok(h)) if crate::dynamic::takes_every_guess(crate::fold::gpu_code(gpu.cc, &gpu.name), i32::MAX) => h.every_guess(),
            Some(Ok(h)) => h.clone(),
            Some(Err(why)) => return left(why.clone(), p),
            None => return p,
        };
        // (the rule counts what the GPU holds, and the rows held beside the states itself)
        // (and the head reads a pass of several prompts as the model does)
        let longer = h.room.as_ref().filter(|_| p.pass > lv.chunk).map_or(0, |r| r.longer(lv.chunk, p.pass));
        let (n, kv) = (lv.needs(p.layout, p.users, false, true, 0), p.kv.saturating_sub(p.notes));
        // (this route's room for the users' whole contexts is by the block (`SeqRoom`), some bytes more than the rule reckons a context: kept free beside the head, and theirs)
        let (users, ctx) = (n.users.max(1) as u64, p.context as u64);
        let reckoned = n.kv_shared(users, p.context) + (users - 1) * (n.per_seq.saturating_sub(n.per_user) + ctx * n.per_token.max(1));
        let blocks = kv.saturating_sub(reckoned);
        let bare = LoadPlan { weights: p.weights_on_gpu(), kv, notes: 0, work: p.work + longer + blocks, ..p.clone() };
        let mut with = with_head(bare, &n, &h, lv.state);
        (with.work, with.kv) = (with.work - blocks, with.kv + blocks);
        let Some(held) = with.head.held() else { return LoadPlan { head: with.head, ..p } };
        let more = (with.kv + held.bytes).saturating_sub(p.kv);
        let mut p = LoadPlan { kv: with.kv, notes: with.notes, work: with.work, head: with.head, ..p };
        // (the bytes of its one GPU, where the plan says them a GPU)
        p.spread.iter_mut().flat_map(|s| s.stage_bytes.first_mut()).for_each(|b| *b += more);
        p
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
        wider: u64,
    ) -> Done<LoadPlan> {
        // (the sequences' keys, values and states: the description's lowered as the loader lowers it, at the context, for the users)
        let low = marked(a, lowered(name, c, ctx + DYN_CHUNK + 16)?);
        let bf16 = Some(crate::dynamic::SeqRoom::of(&low, ctx, DYN_CHUNK));
        let held = |seq: Option<crate::dynamic::SeqRoom>, pages: bool| {
            size_dynamic_held(a, name, table, dir, c, row, devs, host, reach, ctx, users, wider, &low, seq, pages)
        };
        let Some(t) = (if twelve_pages(a) { crate::dynamic::SeqRoom::pages(&low, ctx, DYN_CHUNK) } else { None }) else {
            return held(bf16, false).map(|p| with_notes(a, p, &low, &[]));
        };
        let fewer = bf16.as_ref().is_some_and(|b| t.most_bytes(users) <= b.most_bytes(users));
        match (held(bf16, false), held(Some(t), true)) {
            (Ok(b), Ok(p)) => Ok(if twelve_always() || fewer { p } else { b }),
            (Err(_), Ok(p)) => Ok(p),
            (b, _) => b,
        }
        .map(|p| with_notes(a, p, &low, &[]))
    }

    /// The description `low` as a plan counts its sequences: where the plan is for a cluster's machines (`a`: `--cluster`), each recurrent state twice, for a stage there
    /// keeps a session's states a second time as they were at its mark (`Dyn::stage_seqs`), which the stages of one computer do not.
    fn marked(a: &Args, mut low: crate::dynamic::ModelDesc) -> crate::dynamic::ModelDesc {
        if a.has("cluster") {
            low.states.iter_mut().for_each(|s| *s *= 2);
        }
        low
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

    /// Whether `model` is a release whose hummingbird directory a run makes (`Support::hummingbird_made_here` of its row `row`), not such a directory itself.
    pub(crate) fn hb_release(model: &str, row: &Support) -> bool {
        let local = local_dir(levels::split_tag(model).0);
        // (the dense loader's row's: a release, not its directory, a dense model's (src/hb_dense.rs) or one with experts' (src/hb_pack.rs))
        if row.hummingbird_dense() {
            return local.as_deref().is_none_or(|d| crate::hb_dense::DenseDir::open(d).ok().flatten().is_none() && dynamic_level(Some(d)).0.is_none());
        }
        row.hummingbird_made_here() && dynamic_level(local.as_deref()).0.is_none()
    }

    /// The directory `fit` plans the hummingbird level of the release `model` by (`hb_release`): the one a run made here (`store::hb_made`), else the
    /// planning directory of the one it would make (`hb_pack::plan_dir`, from the release's files' headers, here, the Hub's by ranges or given: held in
    /// memory, so that the guide's calculator, which writes no file, plans the level as `fit` does, #449); with whether it is made. None where the headers
    /// cannot be had (the planner's estimate stands).
    pub(crate) fn hb_planned(model: &str) -> Done<Option<(PathBuf, bool)>> {
        let name = levels::split_tag(model).0;
        if let Some(d) = Source::find(name).ok().and_then(|s| store::hb_made(&s)) {
            return Ok(Some((d, true)));
        }
        let Some(table) = crate::sizes::Table::find(name) else { return Ok(None) };
        let text = crate::cli::config_text(name)?;
        let dir = crate::hb_pack::plan_dir(&text, &table, &short_name(name)).map_err(cannot)?;
        Ok(Some((dir, false)))
    }

    /// Whether `model` at the hummingbird level is a level of the dense loader's row that only a run naming it takes (`Support::hummingbird_dense`: a dense
    /// model's, or one with experts'; a hummingbird directory given by its path is at that level already): its quality is not held to a published bar yet
    /// (Granite 4.2 30B: KL 0.64 from wren), so the planner never chooses it, nor steps down to it, of its own accord; `fit` lists it.
    pub(crate) fn dense_hb_by_name(model: &str, row: &Support) -> bool {
        let dir = Path::new(levels::split_tag(model).0);
        row.hummingbird_dense() && crate::hb_dense::DenseDir::open(dir).ok().flatten().is_none() && dynamic_level(Some(dir)).0.is_none()
    }

    /// Whether the model of config `c` is dense (no block of the Moe kind): the dense loader's row makes its hummingbird directory of its products
    /// (src/hb_dense.rs), and of its routed experts where it has experts (src/hb_pack.rs).
    pub(crate) fn hb_dense_model(c: &ModelConfig) -> bool {
        crate::runtime::describe::described(c).ok().and_then(|d| crate::hb_pack::moe_layers(&d).ok()).is_none_or(|v| v.is_empty())
    }

    /// Whether `model` is a release whose hummingbird directory a run makes (`hb_release`) and has not made here (`store::hb_made`).
    pub(crate) fn hb_unmade(model: &str, row: &Support) -> bool {
        hb_release(model, row) && Source::find(levels::split_tag(model).0).ok().and_then(|s| store::hb_made(&s)).is_none()
    }

    /// `size_dynamic` of a hummingbird directory `dir` (made, or a planning directory: `hb_planned`) as the model `name`, of config `c` (the release's).
    fn size_hb_dir(a: &Args, name: &str, dir: &Path, c: &ModelConfig, family: &'static str, devs: &[Target], reach: &dyn Fn(&[i32]) -> bool) -> Done<LoadPlan> {
        let table = crate::sizes::Table::from_dir(dir).map_err(cannot)?;
        let host = devs.first().and_then(|t| t.host);
        size_dynamic(a, name, &table, Some(dir), c, family, devs, host, reach)
    }

    /// How a run counts the release `model`'s experts' use (its config `c`, parsed once) on the GPUs `devs` (`t` the one with the most free memory) before it
    /// packs its hummingbird directory (src/store.rs `hummingbird`): at penguin where its plan holds every expert on the GPUs, else at the first block level of
    /// its row whose plan loads, every expert on the GPU or in that level's expert cache of the plan's places a layer (Qwen4's release on a 16 GB card:
    /// kestrel, the rest copied in from the computer's memory as each pass asks for them). The plans are `size`'s, as `fit` prints them; where none loads,
    /// the refusal says the pass needs one, and the first level's reason.
    pub(crate) fn corpus_plan(model: &str, c: &ModelConfig, devs: &[Target], t: &Target, reach: &dyn Fn(&[i32]) -> bool) -> Done<crate::hb_usage::Plan> {
        let name = short_name(model);
        let row = crate::support::row(crate::support::family_in(c, &name)?);
        let release = levels::split_tag(model).0;
        // (one sequence at the row's context: the pass's documents are 4,096 tokens, whatever the run that makes it asks for itself)
        let a = Args::from(["fit".to_string(), release.to_string()]);
        let a = &a;
        let tokens = crate::hb_usage::TOKENS;
        let gpus = |n: usize| if n == 1 { "the GPU" } else { "the GPUs" };
        let mut first = None;
        for level in ["penguin", "kestrel", "linnet", "wren"].into_iter().filter(|l| row.allows(l)) {
            let lp = match size(a, release, c, level, devs, t, reach, 1) {
                Ok(Some(lp)) => lp,
                Ok(None) => continue,
                Err(r) => {
                    first.get_or_insert(r);
                    continue;
                }
            };
            let layout = levels::layout_of(level).filter(|l| *l != Layout::Tiered);
            let sp = lp.spread.as_ref();
            let (cuts, devices) = sp.filter(|s| !s.devices.is_empty()).map_or((Vec::new(), vec![t.ordinal]), |s| (s.cuts.clone(), s.devices.clone()));
            let at = |places| crate::hb_usage::At { layout, places, dense: 0 };
            let plan = |at, words: String| crate::hb_usage::Plan { at, devices: devices.clone(), cuts: cuts.clone(), tokens, words };
            // (a dense model's pass, src/hb_dense.rs `pass_watched`: one GPU, its last layers' matrices in the computer's memory where the plan keeps them there)
            if row.hummingbird_dense() && hb_dense_model(c) {
                if sp.is_some_and(|s| s.across || !s.cuts.is_empty() || !s.dense_only() && s.dense > 0) {
                    continue;
                }
                let dense = sp.filter(|s| s.dense_only()).map_or(0, |s| s.dense);
                let words = match dense {
                    0 => format!("at {level} on the GPU"),
                    n => format!("at {level}, the matrices of its last {n} layers in the computer's memory"),
                };
                return Ok(plan(crate::hb_usage::At { layout, places: None, dense }, words));
            }
            // (the pass loads as the run's loaders load: no layer across GPUs, no dense layer in the computer's memory)
            if sp.is_some_and(|s| s.across || s.dense > 0) {
                continue;
            }
            let in_ram = lp.experts.is_some() || sp.is_some_and(|s| s.host_bytes > 0);
            if !in_ram {
                // (every expert on the GPUs: one, or the layers cut over several)
                return Ok(plan(at(None), format!("at {level}, every expert on {}", gpus(devices.len()))));
            }
            // (a block level on one GPU, its experts in the expert cache's places: the plan's)
            let places = lp.experts.map(|k| (k.slots, k.experts)).or_else(|| sp.map(|s| (s.places.iter().min().copied().unwrap_or(0), s.experts_per_layer)));
            if let (Some((k, n)), Some(_), true) = (places, layout, cuts.is_empty() && devices.len() == 1) {
                let words = format!("at {level}, {k} of its {n} experts a layer on the GPU and the rest copied in from the computer's memory");
                return Ok(plan(at(Some(k)), words));
            }
        }
        Err(Refusal::unsupported(
            format!(
                "{name}'s hummingbird directory is made from a count of its experts' use, a pass of the release with every expert on this machine's GPUs or a block \
                 level's expert cache on one, and no level of it loads so here{}",
                first.map_or(String::new(), |r| format!(" ({})", r.what))
            ),
            format!("Pack it on a machine that runs it: glyd-engine calibrate-experts {release} usage.json, then glyd-engine pack {release} DIR --layout hummingbird --usage usage.json, and run DIR"),
        ))
    }

    /// The release bytes a second the corpus pass loads at its level (the release read and its experts packed at the block level as the loader packs them):
    /// Qwen4's release (113.7 GB) at kestrel on an RTX 4080 SUPER and a Ryzen 9 7950X3D, the pass of its first `serve` at hummingbird: 66 s (2026-12-09).
    /// An L4 machine of 16 vCPUs reading a network disk took 8 min 4 s: this is that machine's figure, not every machine's.
    pub const HB_LOAD_BYTES_S: f64 = 1.72e9;
    /// The corpus tokens a second the pass counts, its experts in a block level's expert cache on one 16 GB GPU: Qwen4's release at kestrel, 97 of 256
    /// experts a layer on the RTX 4080 SUPER, 32,768 tokens in 38 s (documents of 4,096 tokens in chunks of 256); an L4 with 176 places counted 248 a second.
    pub const HB_PASS_TOKENS_S: f64 = 850.0;
    /// The routed experts' weights a thread codes a second (read, rotated, rounded to the row's codebook: src/hb_codec.rs): Qwen4's 10,240 experts of 3 x
    /// 2,048 x 512 in 94 s on 24 threads of a Ryzen 9 7950X3D (2026-12-09).
    pub const HB_CODE_WEIGHTS_S: f64 = 14.3e6;
    /// The release's other tensors copied a second: Qwen4's 49.22 GB on that machine's NVMe disk, 107 s in the pack's first run and about 185 s in the
    /// first `serve`'s, its CPU shared with CI's jobs (2026-12-09).
    pub const HB_COPY_BYTES_S: f64 = 0.35e9;

    /// What the first run of the release `model` at the hummingbird level does on a machine of the GPUs `devs` (`t` the one with the most free memory)
    /// and `cores` cores, as `fit` says it before that run (`hb_make_words`): the corpus pass's plan (`corpus_plan`), about how long it and the pack take
    /// (from the release's bytes, its routed experts' weights and the rates measured on Qwen4's release above: a rough figure, said as one), and the
    /// directory's bytes (`hb_planned`'s planning directory: the release's tensors but the routed experts, and the experts at the recipe's bits).
    pub(crate) fn hb_make(model: &str, c: &ModelConfig, devs: &[Target], t: &Target, reach: &dyn Fn(&[i32]) -> bool, cores: usize) -> Done<Option<HbMake>> {
        // (a dense model's, src/hb_dense.rs: its products coded from the description, the rest copied; the bytes from the release's header and the recipe's share)
        let row = crate::support::row(crate::support::family_in(c, &short_name(model))?);
        if row.hummingbird_dense() && hb_dense_model(c) {
            let Some(table) = crate::sizes::Table::find(levels::split_tag(model).0) else { return Ok(None) };
            let pass = corpus_plan(model, c, devs, t, reach)?;
            let d = crate::runtime::describe::described(c).map_err(cannot)?;
            let low =
                crate::dynamic::split::lowered_described(&d, c.layers().unwrap_or(0), c.shared.max_position_embeddings.unwrap_or(4096)).map_err(cannot)?;
            let coded = crate::hb_dense::planned(&low);
            let release: u64 = table.rows.iter().map(|r| r.bytes).sum();
            let coded_release: u64 = coded.iter().map(|x| 2 * x.2).sum();
            let weights: f64 = coded.iter().map(|x| x.2 as f64).sum();
            let rest = release.saturating_sub(coded_release);
            let pass_secs = release as f64 / HB_LOAD_BYTES_S + pass.tokens as f64 / HB_PASS_TOKENS_S;
            // (each matrix's sampled rows coded at both widths first: about a quarter more than its rows alone)
            let pack_secs = 1.25 * weights / (HB_CODE_WEIGHTS_S * cores.max(1) as f64) + rest as f64 / HB_COPY_BYTES_S;
            return Ok(Some(HbMake { pass, pass_secs, pack_secs, bytes: rest + coded.iter().map(|x| x.1).sum::<u64>(), dense: true }));
        }
        let Some((dir, false)) = hb_planned(model)? else { return Ok(None) };
        let pass = corpus_plan(model, c, devs, t, reach)?;
        let hb = crate::hb_pack::HbDir::open(&dir).map_err(cannot)?.ok_or_else(|| cannot(format!("{}: no planning directory", dir.display())))?;
        let rest: u64 = crate::sizes::Table::from_dir(&dir).map_err(cannot)?.rows.iter().map(|r| r.bytes).sum();
        let release: u64 = crate::sizes::Table::find(levels::split_tag(model).0).map_or(0, |t| t.rows.iter().map(|r| r.bytes).sum());
        let weights: f64 = hb.layers.iter().map(|r| (r.bits.len() * (if r.gated { 3 } else { 2 }) * r.inter * r.width) as f64).sum();
        let pass_secs = release as f64 / HB_LOAD_BYTES_S + pass.tokens as f64 / HB_PASS_TOKENS_S;
        let pack_secs = weights / (HB_CODE_WEIGHTS_S * cores.max(1) as f64) + rest as f64 / HB_COPY_BYTES_S;
        Ok(Some(HbMake { pass, pass_secs, pack_secs, bytes: rest + hb.experts_bytes(), dense: false }))
    }

    /// What making a release's hummingbird directory here takes (`hb_make`).
    #[derive(Clone, Debug)]
    pub struct HbMake {
        pub pass: crate::hb_usage::Plan,
        pub pass_secs: f64,
        pub pack_secs: f64,
        pub bytes: u64,
        /// A dense model's (src/hb_dense.rs): its products' inputs summed, its matrices coded, where a mixture of experts' counts its experts' use.
        pub dense: bool,
    }

    /// `fit`'s words for `hb_make`'s figures, of the release `name`: what its first run at the hummingbird level does.
    pub fn hb_make_words(name: &str, m: &HbMake) -> String {
        format!("the first run of {name} at the hummingbird level makes its hummingbird directory here, once {}", hb_make_steps(m))
    }

    /// The steps of making a hummingbird directory, and about how long each takes (`hb_make`): what `fit` says before the first run and that run says as
    /// it starts.
    pub fn hb_make_steps(m: &HbMake) -> String {
        let mins = |s: f64| (s / 60.0).round().max(1.0);
        if m.dense {
            return format!(
                "(about {:.0} minutes): it sums each product's input over {} tokens of text with the release {} (about {:.0} minutes), then codes each \
                 matrix at 2 or 3 bits by how much its error falls with the third and copies the rest (about {:.0} minutes), {} on the disk in the engine's cache",
                mins(m.pass_secs + m.pack_secs),
                m.pass.tokens,
                m.pass.words,
                mins(m.pass_secs),
                mins(m.pack_secs),
                crate::ui::gb(m.bytes)
            );
        }
        format!(
            "(about {:.0} minutes): it counts its experts' use over {} tokens of text with the release {} (about {:.0} minutes), then codes each expert at 2 \
             or 3 bits by its use and copies the rest (about {:.0} minutes), {} on the disk in the engine's cache",
            mins(m.pass_secs + m.pack_secs),
            m.pass.tokens,
            m.pass.words,
            mins(m.pass_secs),
            mins(m.pack_secs),
            crate::ui::gb(m.bytes)
        )
    }

    /// The level a model of the dynamic route loads as from `dir` (its files here, where they are), whatever level is asked: a hummingbird directory's
    /// (src/hb_pack.rs: its routed experts are files of their own, which no table of tensors lists), with that directory, else penguin's (a release's
    /// files as stored, or none here yet).
    pub(crate) fn dynamic_level(dir: Option<&Path>) -> (Option<&Path>, &'static str) {
        let hb = dir.filter(|d| matches!(crate::hb_pack::HbDir::open(d), Ok(Some(_))));
        (hb, if hb.is_some() { "hummingbird" } else { "penguin" })
    }

    /// `size_dynamic_at` (`wider`: the bytes its engine works in beside what a pass of one chunk takes) with the sequences' rule `seq` of the lowered description `low`, its keys and values in 12-bit pages where `pages` (a server's pools with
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
        wider: u64,
        low: &crate::dynamic::ModelDesc,
        seq: Option<crate::dynamic::SeqRoom>,
        pages: bool,
    ) -> Done<LoadPlan> {
        let (family, route) = (row.name, row.route);
        // (the tables its description reads on the host take none of the GPUs' memory: their bytes are the computer's, the checkpoint's files mapped)
        let (table, tables) = crate::dynamic::tables::off_gpu(table, c);
        // (the matrices held at a GGUF file's own size or an FP4 release's, at it: src/gguf_held.rs, src/fp4_held.rs; `cached`: where the expert cache holds the
        // experts, which it holds decoded)
        let (gguf, fp4) = (dir.and_then(crate::gguf_held::of), dir.and_then(crate::fp4_held::of));
        let (cached, table) = match (&gguf, &fp4) {
            (Some(h), _) => {
                let items = crate::dynamic::packed_mats(low, &table);
                (h.table(&table, &items, false), h.table(&table, &items, true))
            }
            (None, Some(h)) => {
                let cached = h.table(&table, false);
                let whole = h.table(&cached, true);
                (cached, whole)
            }
            (None, None) => (table.clone(), table),
        };
        let table = &table;
        let nl = c.layers().unwrap_or(0);
        // (the executor's work on each GPU for the sequences a server holds, each its share at the context; a run's one: `dynamic_work_for`)
        let work_users = if served(a) && seq.is_some() { users } else { 1 };
        let steps = crate::dynamic::StepRoom::of(low, DYN_CHUNK).of_server(served(a)).on_gpus(devs.iter().map(|t| t.cc), a.has("exact-replies"));
        let lookup = served(a) && !a.has("no-draft");
        let work_for = |k: usize| crate::plan::work_with(crate::plan::dynamic_work_for(k, ctx), &steps, k, lookup, ctx, pages) + wider;
        let room_on = |free: u64| crate::plan::room_of(free).saturating_sub(work_for(work_users));
        let room: Vec<(i32, u64)> = devs.iter().map(|t| (t.ordinal, room_on(t.free))).collect();
        let hbm = hbm_of(devs);
        // (a hummingbird directory, src/hb_pack.rs: its routed experts are files of their own, which no table of tensors lists)
        let (hb_dir, level) = dynamic_level(dir);
        let hb = hb_dir.is_some();
        // (a family whose layers are not cut over GPUs at this level (`Support::split_levels`) loads on one GPU: the one with the most room)
        let one_gpu = !row.split_levels.contains(&level);
        let mut room: Vec<(i32, u64)> = if one_gpu { crate::plan::first_most(room.iter().copied(), |r| r.1).into_iter().collect() } else { room };
        // (the vision tower's room for an image, which the GPU of the first stage keeps free beside its pools (#996): any of them may be that one)
        let tower = crate::runtime::describe::described(c).map_or(0, |d| tower_room(&d, c));
        room.iter_mut().for_each(|r| r.1 = r.1.saturating_sub(tower));
        let rates: Vec<f64> = room.iter().map(|r| devs.iter().find(|t| t.ordinal == r.0).map_or(0.0, |t| t.rate)).collect();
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
        // (where the layers are cut over the GPUs, each GPU's room without what goes with one layer, which is planned with that layer: `on_one_gpu`)
        let kept = steps.kept_by_layer(nl).iter().sum::<u64>();
        let lone = on_one_gpu(&steps, nl, tower);
        let stage_work = work_for(work_users) - kept;
        let stage_room: Vec<(i32, u64)> = room
            .iter()
            .map(|&(o, r)| (o, devs.iter().find(|t| t.ordinal == o).map_or(r, |t| crate::plan::room_of(t.free).saturating_sub(stage_work))))
            .collect();
        let ends = crate::runtime::describe::described(c).ok().map(|d| (d.embed.clone(), d.head.clone()));
        // (each layer's bytes with its share of the sequences': one sequence's, each layer its own (`layer_rooms`), and `more` beside them with the first layer)
        let by_layer = |rooms: &[u64]| -> Vec<u64> {
            let all = rooms.iter().sum::<u64>();
            if rooms.len() == nl {
                rooms.to_vec()
            } else {
                (0..nl).map(|l| all / nl.max(1) as u64 + (l == 0) as u64 * (all % nl.max(1) as u64)).collect()
            }
        };
        let with = |more: u64| -> Vec<u64> {
            let mut kv = by_layer(&rooms);
            if let Some(k) = kv.first_mut() {
                *k += more;
            }
            kv
        };
        // (the whole model on the GPU with the most room where that holds it; else, and where a cut is given by hand, its layers with each end's matrices on the stage
        // that holds them (`Ends`))
        let place = |kv: &[u64]| {
            let extra: Vec<u64> = (0..nl).map(|l| kv[l] + lone[l] + hb_experts.get(l).copied().unwrap_or(0)).collect();
            let with = |ends| crate::dynamic::split::fit_table_with(table, nl, &stage_room, &rates, twelve_faster, takes_twelve, &extra, &starts, ends);
            let (mut fitted, mut twice) = (with(None), (0, 0));
            let whole = matches!(&fitted.1, Some((c, _)) if c.is_empty());
            if let Some((embed, head)) = ends.as_ref().filter(|_| a.has("split") || (!whole && stage_room.len() > 1)) {
                let cut = with(Some((embed, head.as_deref())));
                // (nothing holds them: the refusal says what the model takes, each matrix once)
                if a.has("split") || cut.1.is_some() || fitted.1.is_some() {
                    // (the ends at the bytes the cut was made at: `fit_table_with`)
                    let f8 = if twelve_faster && cut.1.is_some() && !cut.2 { crate::dynamic::split::PLAIN_PCT } else { crate::dynamic::split::CODED_PCT };
                    let bf16 = if cut.3 { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
                    let rest = crate::dynamic::split::layer_bytes_table(table, nl, f8, bf16, &|_| true).1;
                    let e = Ends::in_table(table, nl, f8, bf16, (embed, head.as_deref()), rest);
                    (fitted, twice) = (cut, ((e.first + e.last).saturating_sub(rest), e.once));
                }
            }
            fitted.0 .0.iter_mut().zip(&lone).for_each(|(b, l)| *b -= l);
            (fitted, twice)
        };
        // (a server's users are held where one GPU holds the whole model beside their least (`SeqRoom::least_bytes`: one sequence's context and every user's states
        // beside); where it does not, the layers cut over GPUs hold one sequence, as a run's)
        let serving = served(a) && seq.is_some();
        let mut served = serving;
        let mut kv_layers = with(seq.as_ref().filter(|_| serving).map_or(0, |s| s.least_bytes(users).saturating_sub(one_seq)));
        let (mut fitted, mut twice) = place(&kv_layers);
        // (where no one GPU holds them, the layers cut into stages that hold every user's sequence, each stage each user's keys, values and states of its
        // layers at the context (`Dyn::add_seqs`, #614): where they fit so, and the stages can hold several (no operation that keeps a sequence's data
        // outside its rings and states, no draft of the model's own); else one sequence, as a run's)
        let mut staged_users = false;
        if served && !matches!(&fitted.1, Some((c, d)) if c.is_empty() && d.len() == 1) {
            served = false;
            let many = users > 1 && !row.drafts && crate::dynamic::one_sequence_op(low).is_none();
            let each: Vec<u64> = with(0).iter().map(|b| b * users as u64).collect();
            let staged = if many { Some(place(&each)) } else { None };
            match staged.filter(|f| matches!(&f.0 .1, Some((c, d)) if !c.is_empty() && d.len() > 1)) {
                Some((f, t)) => (staged_users, kv_layers, fitted, twice) = (true, each, f, t),
                None => {
                    kv_layers = with(0);
                    (fitted, twice) = place(&kv_layers);
                    // (a server holds that one in pools too where one GPU has the whole model, with a copy of its states at its prompt's end that a run makes none of, and with as many as fit of the pool of
                    // copies that saves reading a prompt again, `SeqRoom::copies`: the context comes before those. Where it fits so, the plan is a server's, of as many of its users as have room)
                    let whole = |cut: &Option<(Vec<usize>, Vec<i32>)>| matches!(cut, Some((c, d)) if c.is_empty() && d.len() == 1);
                    if whole(&fitted.1) {
                        kv_layers = with(seq.as_ref().map_or(0, |s| s.bare_bytes().saturating_sub(one_seq)));
                        (fitted, twice) = place(&kv_layers);
                        served = whole(&fitted.1);
                    }
                }
            }
        }
        let ((per, base), cut, coded, mut twelve) = fitted;
        // (a cut given by hand. `--devices` alone names the GPUs the plan is made over, which `devs` already is: taken as a hand-made cut it was stages
        // over them with no layer to cut at, which `fit` stopped at)
        let chosen = a.flag("split").is_some();
        // (one GPU where one holds the model: more only where it does not, #194)
        let on_one = matches!(&cut, Some((c, d)) if c.is_empty() && d.len() == 1);
        // (every layer across the GPUs, src/dynamic/tp.rs: by default on datacenter GPUs that reach each other directly, where no split is asked for and no
        // one GPU holds the model; a development build's GLYD_TP=1 or 0 says so itself, GLYD_TP_GPUS which GPUs)
        // (over several machines (src/dynamic/span/) every layer goes across all their GPUs, also where one of them would hold the model)
        let (nccl, group) = (crate::nccl::wanted(a)?, crate::dynamic::span::wanted(a));
        let on_one = on_one && !group;
        let tp_room: Vec<(i32, u64)> = match crate::tune!("GLYD_TP_GPUS") {
            Some(v) => room.iter().copied().filter(|r| v.split(',').any(|x| x.trim().parse::<i32>().ok() == Some(r.0))).collect(),
            // (what NCCL's communicators take of each GPU is not the model's)
            None if nccl => room.iter().map(|&(d, b)| (d, b.saturating_sub(crate::nccl::GPU_BYTES))).collect(),
            None => room.clone(),
        };
        let tp_devs: Vec<i32> = tp_room.iter().map(|r| r.0).collect();
        let across = route.across != Across::No
            && tp_room.len() > 1
            && !chosen
            && match crate::tune!("GLYD_TP").as_deref() {
                Some("1") => true,
                Some(_) => false,
                // (and by `--collectives nccl` on any GPUs, whether or not they reach each other: NCCL finds the way)
                None if nccl => !on_one,
                None => route.across == Across::Default && hbm && reach(&tp_devs) && !on_one,
            };
        // the expert cache where the GPUs do not hold the model whole, its experts read by one rule whatever their source (`expert_cache`): a hummingbird directory's
        // for any family, its layers cut over the GPUs, never every layer across them; a release's as released (src/tiering.rs, `ExpertCache::Release`: FP4 experts,
        // FP8 ones, lossless bf16 ones; a release of such a row with no experts, the Qwen3.5 layout's dense one, has none to keep there); a family's whose loader packs
        // its experts itself (`ExpertCache::Packed`), every layer across the GPUs where they take it so (`packed_experts` of each GPU's share, `CacheOf::across`)
        // (experts every token takes beside the routed ones, Inkling's: the expert cache places none of them (`experts::held`), so none is kept there. A bank
        // several layers read is one layer of the cache, its holder's (`release_experts`: its experts once, in its first reader's layer; the readers' calls
        // go through its places, src/dynamic/mod.rs `moe_bank`), its readers in its stage (`stage_starts`))
        let described = crate::runtime::describe::described(c).ok();
        let banked = described.as_ref().is_some_and(|d| !d.bank_reads().is_empty());
        let has_experts = table.rows.iter().any(|r| r.name.contains(".experts."))
            && !described.as_ref().is_some_and(|d| {
                d.desc.blocks.iter().any(|b| matches!(&b.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.sink > 0))
            });
        let release_cached = route.expert_cache == ExpertCache::Release && has_experts && !hb && cut.is_none() && !chosen;
        let packed = match route.expert_cache {
            ExpertCache::Packed(tags) if !hb && cut.is_none() && !chosen && has_experts => Some(tags),
            _ => None,
        };
        let across = across && !hb && !release_cached;
        if let Some(d) = dir.filter(|_| across) {
            crate::gguf_held::whole_only(d).map_err(cannot)?;
            crate::fp4_held::whole_only(d).map_err(cannot)?;
        }
        // (one sequence's bytes on each GPU of a group: its heads' part of an attention's cache where the heads share out among them, the rest whole, as the
        // loader makes them (`heads::by_heads`))
        let tp_rooms = if across {
            let mut own = low.clone();
            crate::dynamic::planned_heads(&mut own, tp_room.len(), !no_f8);
            crate::dynamic::layer_rooms(&own, ctx, DYN_CHUNK)
        } else {
            rooms.clone()
        };
        let tp_seq = tp_rooms.iter().sum::<u64>();
        if nccl && !across && !on_one && tp_room.len() > 1 {
            return Err(Refusal::unsupported(
                match chosen {
                    true => "--collectives nccl puts every layer across the GPUs, and --split cuts the layers over them".to_string(),
                    false => format!("{name} ({family}) at {level} is not put across GPUs a layer at a time, so there is nothing for NCCL to gather"),
                },
                match group {
                    true => "Leave out the --group options: one machine runs it, where its GPUs hold it",
                    false => "Leave out --collectives: the plan spreads the model over the GPUs",
                },
            ));
        }
        // (`--wide-experts`: every GPU of the group whole experts of each layer in place of a slice of every one's rows, src/dynamic/wide.rs. A model whose experts are not
        // held so, and a plan that puts no layer across GPUs, are refused in words)
        let wide_copies = crate::dynamic::wide::asked(a)?;
        if wide_copies.is_some() {
            let fix = "Leave out --wide-experts, and --expert-copies and --expert-counts with it";
            let f8 = table.rows.iter().any(|r| routed(&r.name) && r.dtype == "F8_E4M3");
            let why = match &described {
                Some(d) => crate::dynamic::wide::refused(d),
                None => Some("its description is not known".to_string()),
            };
            let why = why.or(f8.then(|| crate::dynamic::wide::FP8.to_string())).or(crate::dynamic::wide::refused_ops(low).map(str::to_string));
            let why =
                why.or((!across).then(|| "the plan puts no layer across GPUs: one GPU holds the model, or its family's layers are not sliced".to_string()));
            if let Some(why) = why {
                return Err(Refusal::unsupported(format!("{name}: --wide-experts: {why}"), fix));
            }
        }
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
            Some(release_experts(&cached, c, nl, hbm)?)
        } else if let Some(tags) = packed.filter(|_| !across) {
            Some(packed_experts(&cached, c, nl, hbm, 1, tags)?)
        } else {
            None
        }
        .map(|s| CacheOf { apart: apart(devs), ..s });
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
                    // (each fewer count of users with the executor's work of its own: `work_for`)
                    let room_for = |k: usize| -> Vec<(i32, u64)> {
                        let more = work_for(work_users).saturating_sub(work_for(k));
                        room.iter().map(|&(o, r)| (o, r + more)).collect()
                    };
                    let most = (1..users).rev().find(|&k| expert_cache(src, &room_for(k), name, &users_kv(k), host, hb).is_ok());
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
        let mut planned_of = None;
        let cache = match (cache, &source) {
            (Some(c), _) => Some(c),
            (None, Some(src)) => {
                let bf16 = if hbm { crate::dynamic::split::TWELVE_PCT } else { crate::dynamic::split::TIERED_PCT };
                let bytes = |name: &str| crate::dynamic::split::layer_bytes_table(table, nl, crate::dynamic::split::CODED_PCT, bf16, &|n| n == name).1;
                let apart = match &ends {
                    Some((embed, head)) => src.cut(bytes(embed), head.as_deref().map(bytes)),
                    None => (src.clone(), 0),
                };
                let rule = |src: &CacheOf, kv: &[u64]| expert_cache(src, &stage_room, name, kv, host, hb);
                let (planned, k) = cached_or_cut(src, &apart, &stage_room, &kv_layers, &lone, &rule)?;
                planned_of = Some(planned);
                Some(k)
            }
            // (every layer across the GPUs: each its slice of the big matrices, its part of the sequence's bytes, and a slice of each place)
            (None, None) => match packed.filter(|_| across) {
                Some(tags) => Some(expert_cache(&packed_experts(table, c, nl, hbm, tp_room.len(), tags)?, &tp_room, name, &by_layer(&tp_rooms), host, hb)?),
                None => None,
            },
        };
        // (the source as it was planned: one GPU's, or that of a model that is cut)
        let source = planned_of.or(source);
        let held = kv_layers.iter().sum::<u64>();
        // (the weights alone: the sequences' bytes held with them where the layers were cut are counted apart)
        let mut total = (per.iter().sum::<u64>() + base).saturating_sub(held);
        // (`twice`: what the first and the last stage's rooms both count of the ends, and what of it one of the two holds: `Ends::once`)
        total -= if across { twice.0 } else { twice.1 };
        // (the last layers' dense matrices in the computer's memory where a token's experts do not fit beside them on one GPU: how many, their bytes)
        let dense_ram = cache.as_ref().map_or((0, 0), |k| k.dense);
        if let Some(k) = &cache {
            // (the places' plans hold the sequences' bytes with the layers' weights too: every GPU its own across them)
            total = k.on_gpus.saturating_sub(if across { tp_room.len() as u64 * tp_seq } else { held });
            twelve = hbm;
        }
        // (whole experts over the GPUs: each its places of every layer's in the tiered layout, where the bytes above count every expert once, and the exchange's buffers)
        let wide = match (wide_copies, &described) {
            (Some(copies), Some(d)) if cache.is_none() => {
                use crate::dynamic::split::{layer_bytes_table, CODED_PCT, TIERED_PCT, TWELVE_PCT};
                let layers = crate::hb_pack::moe_layers(d).map_err(cannot)?;
                let once = |pct: u64| layer_bytes_table(table, nl, CODED_PCT, pct, &|t| routed(t)).0;
                let (as_counted, each) = (once(if twelve { TWELVE_PCT } else { TIERED_PCT }), once(TIERED_PCT));
                let gpus = tp_room.len();
                let each: Vec<u64> = each.into_iter().filter(|b| *b > 0).collect();
                if each.len() != layers.len() {
                    return Err(cannot(format!(
                        "{name}: {} layers list tensors of experts, and its description has {} blocks of them",
                        each.len(),
                        layers.len()
                    )));
                }
                let mut held = 0;
                for (m, b) in layers.iter().zip(each) {
                    held += b.div_ceil(m.experts.max(1) as u64) * (gpus * crate::dynamic::wide::places(m.experts, gpus, copies)) as u64;
                }
                total = total.saturating_sub(as_counted.iter().sum()) + held;
                let experts = layers.iter().map(|m| m.experts).max().unwrap_or(0);
                let choices = MoeShape::of(d, c).map_or(0, |x| x.top_k);
                let room = crate::dynamic::wide::room_bytes(DYN_CHUNK * choices, gpus);
                let w = crate::plan::WideExperts { places: crate::dynamic::wide::places(experts, gpus, copies), experts, copies, room };
                let share = total / gpus.max(1) as u64 + room + tp_seq;
                if let Some((gpu, left)) = tp_room.iter().find(|r| r.1 < share) {
                    return Err(Refusal::unsupported(
                        format!(
                            "{name} takes about {} of each of {gpus} GPUs with {} whole experts of a layer's {experts} on each ({copies} beside its share), and GPU {gpu} has room for {}",
                            gib(share),
                            w.places,
                            gib(*left)
                        ),
                        "Ask for fewer copies (--expert-copies) or less context (--context 4096), or add GPUs",
                    ));
                }
                Some(w)
            }
            (Some(_), _) => {
                return Err(Refusal::unsupported(
                    format!("{name}: --wide-experts holds every expert on the GPUs, and they do not hold them"),
                    "Add GPUs, or leave out --wide-experts",
                ))
            }
            _ => None,
        };
        let wide_room = wide.map_or(0, |w| w.room);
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
            // (a bank several layers read: its layers in one stage, every expert of it on the GPU where no expert cache is planned)
            return Err(Refusal::unsupported(
                format!(
                    "{name} needs about {} of GPU memory at {level} on one GPU (its layers read banks of experts, which are not cut over GPUs), and the GPU \
                     here with the most has {} free",
                    gib(need),
                    gib(devs.iter().map(|t| t.free).max().unwrap_or(0))
                ),
                "A GPU with that much memory free runs it (nvidia-smi lists what uses them)",
            ));
        } else {
            cut.ok_or_else(|| {
                Refusal::unsupported(
                    format!(
                        "{name} needs about {} of GPU memory at {level}, and {}",
                        gib(need),
                        crate::plan::gpus_free_words(devs.len(), &gib(devs.iter().map(|t| t.free).sum::<u64>()))
                    ),
                    "A machine whose GPUs have that much memory free runs it (nvidia-smi lists what uses them)",
                )
            })?
        };
        // the sequences: on one GPU the whole model is one engine (`split::Run::One`), a server's users in pools of what the GPU leaves them (`SeqRoom::plan`); a
        // run's one sequence, and stages and layers across GPUs, one sequence at a time, its rings and states as each part loads them (across: every GPU its heads' part or the whole)
        let whole = cuts.is_empty() && devices.len() == 1 && !across;
        if pages && !(whole && served) {
            return Err(Refusal::unsupported(
                format!("{name}: 12-bit KV pages are a server's pools with the whole model on one GPU; this plan holds one sequence in each part"),
                "Its plan in bf16",
            ));
        }
        // (stages that hold every user's sequence: what their cut was given, `staged_users`, where it is the plan's cut)
        // (a cut given by hand, --split and --devices, holds them as the plan's own does where each of its GPUs holds its stages with every user's share:
        // before, a hand-made cut served one user at a time whatever --users said, seen on four A10Gs)
        let chosen_holds = chosen && {
            let mut on: Vec<(i32, u64)> = Vec::new();
            for (d, b) in devices.iter().zip(crate::plan::stage_bytes_of(&both(&per, &lone), base, &cuts, devices.len())) {
                match on.iter_mut().find(|o| o.0 == *d) {
                    Some(o) => o.1 += b,
                    None => on.push((*d, b)),
                }
            }
            on.iter().all(|&(d, b)| stage_room.iter().any(|r| r.0 == d && b <= r.1))
        };
        let staged_users = staged_users && cache.is_none() && !across && (!chosen || chosen_holds) && !whole;
        // (every layer across the GPUs holds a server's users, as many as every GPU holds beside its share of the weights (#614: each GPU
        // keeps each sequence's keys and values, its heads' part where they share out among the GPUs, and its states whole), where the engine can hold several; else one sequence, as a run's. Not with the expert
        // cache across them, whose places are planned for one)
        let across_users = if across && cache.is_none() && serving && users > 1 && !row.drafts && crate::dynamic::one_sequence_op(low).is_none() {
            let share = total / devices.len().max(1) as u64 + wide_room;
            devices
                .iter()
                .map(|d| room.iter().find(|r| r.0 == *d).map_or(0, |r| r.1.saturating_sub(share) / tp_seq.max(1)))
                .min()
                .unwrap_or(0)
                .min(users as u64) as usize
        } else {
            0
        };
        let (users, kv) = if staged_users {
            (users, kv_layers.iter().sum::<u64>())
        } else if across_users > 1 {
            (across_users, tp_seq * across_users as u64 * devices.len() as u64)
        } else if let Some(seq) = seq.as_ref().filter(|_| whole && served) {
            let gpu = devs.iter().find(|t| t.ordinal == devices[0]);
            let left = gpu.map_or(0, |t| room_on(t.free)).saturating_sub(total + tower);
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
            (1, if across { tp_seq * devices.len() as u64 } else { one_seq })
        };
        let used: Vec<&Target> = devs.iter().filter(|t| devices.contains(&t.ordinal)).collect();
        let (free, work) = (
            used.iter().map(|t| t.free).sum::<u64>(),
            tower + used.len() as u64 * stage_work + if across { used.len() as u64 * (kept + wide_room) } else { kept },
        );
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
        // (each GPU's bytes: across, its share of the weights and its part of the sequence's bytes; one GPU, all of them; stages, each its layers' (with their
        // places of the experts, where the expert cache holds them) and its share of the sequence, as the cut counted them)
        let stage_bytes = if across {
            vec![total / devices.len().max(1) as u64 + wide_room + tp_seq * across_users.max(1) as u64; devices.len()]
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
            pass: 0,
            weights: total + host_bytes + dense_ram.1 + tables,
            bf16: 0,
            kv,
            kv12: pages,
            notes: 0,
            places: 0,
            work,
            draft: 0,
            head: Head::None,
            // (this route's loader turns no guessing on: `cli::open_dynamic`)
            guesses: 0,
            reserve: used.len() as u64 * crate::plan::CONTEXT_FLOOR,
            free,
            gpu: used.iter().map(|t| t.name.as_str()).collect::<Vec<_>>().join(", "),
            experts,
            spread: Some(crate::plan::Spread {
                cuts,
                devices,
                across,
                nccl: across && nccl,
                wide,
                coded,
                twelve,
                places: cache.as_ref().map_or(Vec::new(), |k| k.places.clone()),
                experts_per_layer: cache.as_ref().map_or(0, |k| k.experts),
                host_bytes,
                host_per_stage,
                gpu_bytes: total,
                dense: dense_ram.0,
                dense_bytes: dense_ram.1,
                stage_bytes,
            }),
            tables,
            embed: 0,
            layered: 0,
            rest: None,
            rest_else: Vec::new(),
            rest_plain: None,
            whole_at: None,
            copies: 0,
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
                held: None,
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
            // (and says "measured" only of a GPU whose kind was)
            for (cc, measured) in [((8, 0), true), ((8, 6), true), ((9, 0), true), ((7, 5), false), ((10, 0), false), ((12, 0), false)] {
                assert_eq!(best_layout(cc, 80 * gib, m, 1_000_000).1.ends_with("on this GPU (measured)"), measured, "{cc:?}");
            }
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

        /// #145: a draft model of any family (`--draft DIR`, not a row's own draft kind) is in the plan: its weights at the model's level, one sequence's keys,
        /// values and states at the context, and an engine's work (`draft_model_bytes`), so the context left is less than without it; `--no-draft` plans none.
        #[test]
        fn a_draft_model_of_any_family_is_in_the_plan() {
            let q35 = crate::runtime::config::ModelConfig::parse(
                &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35_configs.json")).unwrap(),
            )
            .unwrap();
            let text = |m: &str| serde_json::Value::Object(q35.top[m].as_object().unwrap().clone()).to_string();
            let dir = std::env::temp_dir().join(format!("glyd-draftplan-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), text("Qwen/Qwen3.5-0.8B")).unwrap();
            let d = dir.display().to_string();
            let a = |more: &[&str]| crate::args::Args::from(["run", "Qwen/Qwen3.5-9B"].iter().chain(more).map(|s| s.to_string()));
            let plan = |x: &crate::args::Args| {
                lossy_plan_with(
                    x,
                    "Qwen/Qwen3.5-9B",
                    Layout::Int4,
                    &mc(&text("Qwen/Qwen3.5-9B")),
                    None,
                    15 << 30,
                    "NVIDIA GeForce RTX 4080 SUPER",
                    None,
                    Some(0),
                )
                .unwrap()
            };
            let (with, without, off) = (plan(&a(&["--draft", &d])), plan(&a(&[])), plan(&a(&["--draft", &d, "--no-draft"])));
            let bytes = draft_model_bytes(&a(&["--draft", &d]), None, Layout::Int4, None).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            // (the 0.8B model's weights at four bits (its embedding and head of 248,320 tokens in bf16), its keys, values and states at the default context and
            // an engine's work: between 0.5 and 3 GiB)
            assert!(bytes > 512 << 20 && bytes < 3 << 30, "{bytes}");
            assert_eq!((with.draft, without.draft, off.draft), (bytes, 0, 0));
            assert!(with.gpu_total() <= 15 << 30 && with.context <= without.context, "{with:?} against {without:?}");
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
                per_user: 0,
                once: Once::default(),
                users,
                fewer,
                draft: 0,
                guesses: 0,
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

    /// #194, `--goal`: among the levels that load, the fastest for latency (in GPU memory alone, with a predicted speed), the fastest that holds
    /// the preferred context for throughput, the longest context for max-context; equals go to the higher level; a goal no level qualifies for,
    /// and no goal, are the ladder's own choice. The flag's words and its refusal.
    #[test]
    fn a_goal_chooses_among_the_levels_that_load() {
        let d = Machine::preset("rtx4090").unwrap().devices[0].clone();
        let opt = |level: &'static str, placement: Option<Placement>, context: usize, tok_s: f64| Candidate {
            level,
            placement,
            context,
            tok_s,
            ..Candidate::speeds(tok_s, &d, None)
        };
        let gpu = || Some(Placement::Gpu(0));
        let levels = |v: &[Candidate], goal: Goal| choose_for(v, 32768, goal).map(|c| c.level);
        let all = [
            opt("penguin", gpu(), 32768, 20.0),
            opt("kestrel", gpu(), 32768, 35.0),
            opt("linnet", gpu(), PREFERRED_CTX / 2, 50.0),
            opt("wren", gpu(), 65536, 50.0),
        ];
        assert_eq!(levels(&all, Goal::Quality), Some("penguin"));
        assert_eq!(levels(&all, Goal::Latency), Some("linnet"), "the fastest; of equals the higher level");
        assert_eq!(levels(&all, Goal::Throughput), Some("wren"), "the fastest that holds the preferred context");
        assert_eq!(levels(&all, Goal::MaxContext), Some("wren"));
        let short = [opt("penguin", gpu(), PREFERRED_CTX / 2, 20.0), opt("kestrel", gpu(), PREFERRED_CTX / 2, 35.0)];
        assert_eq!(
            (levels(&short, Goal::MaxContext), levels(&short, Goal::Throughput)),
            (Some("penguin"), Some("penguin")),
            "equals and none that qualifies: the ladder's"
        );
        // (a level with no predicted speed is not chosen for speed; one that does not load is not chosen at all)
        let mut unknown = opt("kestrel", gpu(), 32768, 90.0);
        unknown.unmodelled = Some("no estimate");
        let mixed = [opt("penguin", gpu(), 32768, 20.0), unknown, opt("wren", None, 131072, 99.0)];
        assert_eq!((levels(&mixed, Goal::Latency), levels(&mixed, Goal::MaxContext)), (Some("penguin"), Some("penguin")));
        assert_eq!(levels(&[], Goal::Latency), None);
        // (a GGUF as the file has it, the lossless level's option: it gives way where it leaves a user less than 16,384 tokens and another level has them, and not where none has)
        let own = |held: usize, others: [usize; 2]| {
            let v = [opt("penguin", gpu(), held, 20.0), opt("kestrel", gpu(), others[0], 35.0), opt("wren", gpu(), others[1], 50.0)];
            roomier_than_own(&v, 32768, &|l| l != "linnet").map(|c| c.level)
        };
        assert_eq!((own(16384, [32768; 2]), own(32768, [32768; 2])), (None, None));
        assert_eq!((own(8192, [32768; 2]), own(8192, [12288, 20608]), own(16368, [16384; 2])), (Some("kestrel"), Some("wren"), Some("kestrel")));
        assert_eq!(own(8192, [4096, 12288]), None, "none has the room: the file as it is");
        let no_own = [opt("penguin", None, 0, 0.0), opt("kestrel", gpu(), 32768, 35.0)];
        assert!(roomier_than_own(&no_own, 32768, &|_| true).is_none(), "the ladder's own choice");
        // (as `fit` and `serve` take it, by the row of a family whose own context, 8,192 tokens, is under those 16,384: that context is no reason to stay with the file as it is)
        let of = |family, held: usize, own: bool, asked: Option<usize>| {
            let v = [opt("penguin", gpu(), held, 20.0), opt("wren", gpu(), 20608, 50.0)];
            taken(&v, crate::support::row(family), Some(family), (1 << 20, asked), Goal::Quality, own).map(|c| (c.level, c.context))
        };
        use crate::support::Family::{Qwen3, Qwen4};
        assert_eq!(crate::support::row(Qwen4).default_ctx, Some(8192));
        assert_eq!((of(Qwen4, 8192, true, None), of(Qwen4, 12288, true, None)), (Some(("wren", 20608)), Some(("wren", 20608))));
        assert_eq!((of(Qwen4, 16384, true, None), of(Qwen4, 32768, true, None)), (Some(("penguin", 16384)), Some(("penguin", 32768))));
        let mut in_ram = opt("wren", gpu(), 32768, 20.0);
        in_ram.placement = Some(Placement::ExpertsInRam { gpu: 0, cache: 1 << 30, hit: 0.9, disk: 0, copied: true });
        assert!(
            roomier_than_own(&[opt("penguin", gpu(), 8192, 20.0), in_ram], 32768, &|_| true).is_none(),
            "no level that keeps its experts in the computer's memory"
        );
        assert_eq!(of(Qwen3, 8192, true, None), Some(("penguin", 8192)), "wren is far from a file of the family");
        assert_eq!(
            (of(Qwen4, 8192, false, None), of(Qwen4, 8192, false, Some(8192))),
            (Some(("penguin", 8192)), Some(("penguin", 8192))),
            "no GGUF as it is, or a context that is named"
        );
        // (its contexts, where the row's own is short: the longest first, none past the model's, and the row's last)
        assert_eq!((sizing::held_contexts(8192, 1 << 20), sizing::held_contexts(8192, 16384)), (vec![32768, 16384, 12288, 8192], vec![16384, 12288, 8192]));
        assert_eq!((sizing::held_contexts(32768, 1 << 20), sizing::held_contexts(4096, 4096)), (vec![32768], vec![4096]));
        // (a level that is not known to be close to the file is no form of it, whatever its room)
        let far = [opt("penguin", gpu(), 8192, 20.0), opt("wren", gpu(), 20608, 50.0)];
        assert!(roomier_than_own(&far, 32768, &|l| l == "kestrel").is_none());
        let close = |l: &str| crate::gguf_held::close(Some(crate::support::Family::Qwen3), l);
        assert!(close("kestrel") && !close("linnet") && !close("wren") && !close("hummingbird"));
        assert!(crate::gguf_held::close(Some(crate::support::Family::Qwen4), "wren") && crate::gguf_held::close(None, "kestrel"), "its own figures first");
        let goal = |w: &[&str]| Goal::of(&crate::args::Args::from(w.iter().map(|x| x.to_string()).collect::<Vec<_>>()));
        assert_eq!(
            (goal(&["fit", "m"]).unwrap(), goal(&["fit", "m", "--goal", "latency"]).unwrap(), goal(&["fit", "m", "--goal", "max-context"]).unwrap()),
            (Goal::Quality, Goal::Latency, Goal::MaxContext)
        );
        assert!(goal(&["fit", "m", "--goal", "cheap"]).unwrap_err().fix.contains("latency (the fastest level for one user), throughput"));
    }

    /// A Mac's GPU holds the vision tower of a model whose pictures it reads from the load on: the plan of every recorded release counts the tower's own bytes and
    /// the room of a picture of the most pixels, and of a model whose pictures it does not read neither.
    #[test]
    fn a_models_vision_tower_is_planned_on_the_apple_gpu() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
        let (mut read, mut blind) = (0, 0);
        for f in std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == "json")) {
            let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let (Some(text), Some(groups)) = (v["config"].as_str(), crate::sizes::groups_of(&v)) else { continue };
            let (Ok(c), Ok(sh)) = (crate::runtime::config::ModelConfig::parse(text), Shape::from_config(text)) else { continue };
            let table = crate::sizes::Table::expand(&groups);
            let sh = sh.with_table(&table);
            let own = |sh: &Shape| metal_shape(sh, &c, None).own.unwrap();
            let (with, without) = (own(&sh), own(&Shape { pictures: 0.0, ..sh.clone() }));
            let Some(room) = crate::runtime::metal::pictures(&c) else {
                assert_eq!(with, without, "{}", f.display());
                blind += 1;
                continue;
            };
            // (the tensors classed as a tower's: its sound's among them, where the release has both)
            let of = |r: &&crate::sizes::Row| crate::sizes::classify(&r.name, sh.layers) == crate::sizes::Part::Vision;
            let stored: u64 = table.rows.iter().filter(of).map(|r| r.bytes).sum();
            let planned = with - without;
            println!("PICTURES {} | {} MB of tower stored, {} planned, {} for a picture", f.display(), stored >> 20, planned >> 20, room >> 20);
            assert!(room > 0 && stored > 0 && planned >= stored && planned <= 5 * stored, "{}: {planned} planned for {stored} stored", f.display());
            read += 1;
        }
        println!("{read} releases with pictures, {blind} without");
        assert!(read >= 5 && blind > 0, "{read}, {blind}");
    }

    /// The plan of a model on the Apple GPU is what it loads there (#188; measured on an M1 Max, 2026-12-19): a tied head that the release's file
    /// stores beside the embedding is counted once, the server's own memory is the measured figure and not the rule for experts kept in the
    /// computer's memory, and a release that is not bf16 is held as f32. A head that is not tied, or not the embedding's size, is counted.
    #[test]
    fn a_model_on_the_apple_gpu_is_planned_as_it_loads() {
        let cfg = |tied: bool, dtype: &str| {
            crate::runtime::config::ModelConfig::parse(&format!(
                r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"max_position_embeddings":40960,"tie_word_embeddings":{tied},"torch_dtype":"{dtype}"}}"#
            ))
            .unwrap()
        };
        let c = cfg(true, "bfloat16");
        let sh = Shape::from_model(&c).unwrap();
        assert_eq!(sh.head, 0.0, "a tied head is the embedding");
        // (the release's file stores the head too: the table's sizes count it, as Qwen3-0.6B's does)
        let stored = Shape { head: sh.embed, ..sh.clone() };
        let m = metal_shape(&stored, &c, None);
        assert_eq!((m.head, m.own, m.release_bits), (0.0, Some(METAL_OWN), stored.release_bits));
        let (weights, _) = cpu_bytes(&m, 8192);
        assert_eq!(weights, ((sh.embed + sh.dense) * 2.0) as u64);
        let fit = cpu_fit_at(&m, 32 << 30, Some(8192), 40960, HostWeights::Stored, 1).unwrap();
        assert_eq!(fit.own, METAL_OWN);
        assert!(cpu_fit_at(&stored, 32 << 30, Some(8192), 40960, HostWeights::Stored, 1).unwrap().own >= 1 << 30, "the CPU backend's plan is as it was");
        // (not tied: both are held)
        let untied = cfg(false, "bfloat16");
        let both = Shape::from_model(&untied).unwrap();
        assert_eq!(metal_shape(&both, &untied, None).head, both.head);
        assert!(both.head > 0.0);
        // (an f16 release is held as f32)
        assert_eq!(metal_shape(&sh, &cfg(true, "float16"), None).release_bits, 32.0);
    }
    use crate::runtime::config::mc;

    #[test]
    fn a_machine_of_any_free_memory_has_a_total() {
        // (a machine file may say any number; found by the fuzzer: the top of u64 overflowed)
        assert_eq!(total_of_free(56 << 30), 64 << 30);
        assert_eq!(total_of_free(0), 0);
        assert_eq!(total_of_free(u64::MAX), u64::MAX);
        assert_eq!(total_of_free(u64::MAX / 8 * 7), u64::MAX / 8 * 7 / 7 * 8);
    }

    // (the tests by subject, a file each in src/plan/tests/)
    mod dense;
    mod dynamic;
    mod experts;
    mod fit;
    mod headers;
    mod loads;
    mod packs;
    mod pools;
    mod qwen4;
    mod releases;
    mod shapes;
    mod speed;
    mod stages;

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

    fn fixture(name: &str) -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)).unwrap()
    }

    fn qwen35(name: &str) -> Shape {
        let all = json::parse(&fixture("qwen35_configs.json")).unwrap();
        let c = all.get(name).unwrap();
        Shape::from_config(&json::to_compact(c)).unwrap()
    }

    /// The plain dense kind, large: hidden 5,120, 64 layers of 64 query heads over 8 KV heads of 128, MLP 25,600, a vocabulary of 151,936 (the kind's
    /// architecture key, as the planner tells it apart).
    const DENSE_64L: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 5120, "intermediate_size": 25600, "num_hidden_layers": 64, "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936, "tie_word_embeddings": false, "max_position_embeddings": 40960}"#;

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

    fn chosen(p: &Plan) -> &Candidate {
        p.chosen.as_ref().expect("a plan")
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
            pass: 0,
            weights: 0,
            bf16: 0,
            kv: 0,
            kv12: false,
            notes: 0,
            places: 0,
            work: 0,
            draft: 0,
            head: Head::None,
            guesses: 0,
            reserve: 0,
            free: 0,
            gpu: String::new(),
            experts: None,
            spread: None,
            tables: 0,
            embed: 0,
            layered: 0,
            rest: None,
            rest_else: Vec::new(),
            rest_plain: None,
            whole_at: None,
            copies: 0,
        }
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

    // ---- the plan is what loads ----------------------------------------------------------------------------------------------------------------------------------------------------------------

    fn args(v: &[&str]) -> crate::args::Args {
        crate::args::Args::from(v.iter().map(|s| s.to_string()))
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

    // (#970, #996: Qwen4's tables on the host and its tower's room, a file of their own)
    mod qwen4_host;

    // (Gemma 4's smallest sizes: their per-layer table by token)
    mod gemma;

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
        let (text, table) = (v["config"].as_str().unwrap().to_string(), crate::sizes::Table::expand(&groups));
        // (a release the engine decodes to 16 bits at load, an MLX one: the directory it is decoded into, its config and its tensors in bf16)
        let stored: crate::quantized::Tensors = table.rows.iter().map(|r| (r.name.clone(), (r.dtype.clone(), r.shape.clone()))).collect();
        match crate::quantized::decoded_record(&v, &stored) {
            Some((made, t)) => {
                let rows = t
                    .into_iter()
                    .map(|(name, (dtype, shape))| {
                        let bytes = shape.iter().product::<u64>() * glyd_gpu::safetensors::dtype_bytes(&dtype).unwrap_or(2);
                        crate::sizes::Row { name, dtype, shape, bytes }
                    })
                    .collect();
                (made.to_string(), crate::sizes::Table { rows })
            }
            None => (text, table),
        }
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

    /// The release's codes pack `name` (tests/fixtures/qwen4x_packs.json: glyd/Qwen3.8-Flash-Next-hummingbird's, each layer's count of each format) written as a
    /// pack's meta.json in `dir`, its signs all +1: the planner reads a pack's formats alone.
    fn release_pack(dir: &std::path::Path, name: &str) {
        let v: serde_json::Value = serde_json::from_str(&fixture("qwen4x_packs.json")).unwrap();
        let meta = sizing::codes_meta(&v["packs"][name]).unwrap_or_else(|| panic!("no pack {name}"));
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("meta.json"), meta).unwrap();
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

    /// A plan's JSON has the fields and the values of the file `the_plans_are_the_recorded_ones` holds it to: three of its cases, planned in a moment, so that
    /// a field added to the plan and not to the file is seen before a merge (the whole file takes minutes and is held after one).
    #[test]
    fn a_plan_has_the_fields_of_the_recorded_ones() {
        let want: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&fixture("plans_p2a.json")).unwrap();
        let dir = model_dir("p2a-few", "dense-64l", &with_rope(DENSE_64L));
        if let Some(t) = released_tensors("dense-64l") {
            header_only_checkpoint(&dir, &t);
        }
        let model = format!("{}:penguin", dir.to_str().unwrap());
        for more in [&[][..], &["--users", "4"], &["--context", "8192"]] {
            let words = [&["fit", &model, "--machine", "rtx4080s"], more].concat();
            let plan = planned(&args(&words)).unwrap().plan.chosen.and_then(|c| c.load).expect("a plan");
            let said: serde_json::Value = serde_json::from_str(&plan.json("dense-64l")).unwrap();
            let case = format!("dense-64l rtx4080s penguin {}", more.join(" "));
            assert_eq!(Some(&said), want.get(case.trim_end()), "{case}");
        }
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
    /// Written anew 2026-12-10 for Intern-S2-Mobius's plans alone: its banks of experts in the expert cache, each once, where the GPU does not hold them;
    /// and 2026-12-11 for granite-swash-3b-a600m's hummingbird plans alone (#429: its experts' level, refused before as the dense level's); and
    /// (2026-12-11) Qwen4-35B-A3B on the L4 at its block levels, served to 4 and to 8 at 4,096 tokens (#1076: the case `serve` refused after its load);
    /// and 2026-12-22 for the field that says NCCL gathers the slices (`Spread::nccl`, #193), false in every plan of the file;
    /// and 2026-12-25 for gemma-4-12B's plans of 4 users, and on an H100 of 16, which have its draft model beside them (`LevelOf::beside`),
    /// and for the served plans on an H100, whose passes hold several whole prompts (`LoadPlan::pass`) and whose steps have room
    /// for every guess (`HeadOf::every_guess`), and for the room of the lists that a draft head's passes are queued with, and its guesses for sampled replies drawn from.
    /// Written anew 2026-12-26 for the room of a row's parts, 33 places for each of up to 16 rows (`StepRoom::parts`), for the lists of all of a draft head's passes,
    /// and for the mixes of gated residual streams that are held as plain matrices (`StepRoom::mixes`); and for gemma-4-12B's plans on an H100 for 4 users and for 16, whose passes
    /// take 2,048 tokens of a prompt in place of 512 (`PARTS`).
    /// Written anew 2026-12-29 for the plans cut over GPUs: the mixes' plain matrices are with the GPU of their layer, the tower's room is the first GPU's, and each end's
    /// matrices are with the stage that holds them (`sizing::Ends`).
    /// Written anew 2026-12-31 for three served plans on the RTX 4080 SUPER that had one sequence as a run holds it, which a server's pools did not hold (`SeqRoom::copies`): Qwen3.5-9B's at penguin has the
    /// copies of its states that fit, at the same context; GLM-5.3-Flash's at penguin and hummingbird hold three of the four users.
    /// Written anew 2027-01-01 for the machine of 16 GiB (the L4's), whose system keeps 4 GiB and not 6 (`HOST_MARGIN_PART`).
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
            ("Qwen4-35B-A3B", recorded_release("Qwen4-35B-A3B").0),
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
                | "DeepSeek-V4-Pro-DSpark"
                | "Qwen4-35B-A3B" => recorded_release(name).1.write(&dir.join(crate::sizes::GGUF_TENSORS)),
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
            // (#1076: Qwen4's release on the L4 at its block levels, served to 4 and to 8 at 4,096 tokens: every user's states beside one context; its
            // penguin and hummingbird, the dynamic route's, are the releases' above)
            let qwen4 = *name == "Qwen4-35B-A3B";
            let variants: Vec<Vec<&str>> =
                if qwen4 { vec![vec!["--users", "4", "--context", "4096"], vec!["--users", "8", "--context", "4096"]] } else { variants };
            let presets = Machine::PRESETS.into_iter().filter(|p| if qwen4 { *p == "l4" } else { !big || ["rtx4080s", "l4", "h100", "8xh100"].contains(p) });
            // (Gemma 4's draft model comes with the download: on one card for more users too than have all their guesses in a step's rows)
            let many = vec!["--users", "16"];
            for preset in presets {
                let nvidia = Machine::preset(preset).unwrap().devices.iter().all(|d| d.vendor == Vendor::Nvidia);
                let more = (*name == "gemma-4-12B" && preset == "h100").then_some(&many);
                for level in crate::levels::names_now().into_iter().filter(|l| !qwen4 || ["kestrel", "linnet", "wren"].contains(l)) {
                    for v in variants.iter().filter(|v| v.is_empty() || nvidia).chain(more) {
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
}
