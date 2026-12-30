//! `glyd-engine rowcheck`: the row kernels (kernels/row_steps.cu) on random rows, list by list (`kern::steps::lists`). Two things are held. A list that is compiled gives
//! the bits of the kernel that reads it as it runs. And each list gives what the host makes of it a step at a time (`host`), a sum added in the order the kernels add it:
//! every value to the bit where a list's steps are IEEE operations alone; where a step is a function of the GPU's library (its reciprocal root, its exponential, its tanh)
//! all but one value in a hundred to the bit, and those a place of bf16 away, or no further than that function may be off by. Exit status 1 where one is not held.

use crate::dev::{copy_d2d_async, Buf, Dev, Timer};
use crate::dynamic::residual::{Inject, KernRes};
use crate::ffi::Result;
use crate::kern::steps::{lists, Step, StepList};
use crate::kern::{Kern35, RowKern, Rows};

pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A normal value of deviation `s`.
    pub fn normal(&mut self, s: f32) -> f32 {
        let (u, v) = (((self.next() >> 11) + 1) as f64 / (1u64 << 53) as f64, (self.next() >> 11) as f64 / (1u64 << 53) as f64);
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32 * s
    }
}

fn round(x: f32) -> f32 {
    f32::from_bits((round_bits(x) as u32) << 16)
}

/// bf16's bits of `x`, rounded to nearest, ties to even; the GPU's NaN.
pub(crate) fn round_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fff;
    }
    ((b as u64 + 0x7fff + ((b >> 16) & 1) as u64) >> 16) as u16
}

/// Whose the rows of a slot are, in a call on rows of groups (`Rows::groups`; one group where a call names none).
#[derive(Clone, Copy, PartialEq)]
enum Of {
    /// Every group's of every row.
    Each,
    /// A row's, for all of its groups.
    Row,
    /// A group's, for every row: a weight.
    Group,
    /// Every row's the same: a weight, a scalar.
    All,
    /// One value for each group of each row.
    Value,
}

impl Of {
    /// Which of the slot's rows (or values) group `g` of row `r` reads, and how many there are, in a call of `rows` rows of `groups`.
    fn at(self, r: usize, g: usize, (rows, groups): (usize, usize)) -> (usize, usize) {
        match self {
            Of::Each | Of::Value => (r * groups + g, rows * groups),
            Of::Row => (r, rows),
            Of::Group => (g, groups),
            Of::All => (0, 1),
        }
    }

    /// The values from a row to the next and from a group to the next.
    fn strides(self, groups: usize, k: usize) -> (i32, i32) {
        let (row, group) = match self {
            Of::Each => (groups * k, k),
            Of::Row => (k, 0),
            Of::Group => (0, k),
            Of::All => (0, 0),
            Of::Value => (groups, 1),
        };
        (row as i32, group as i32)
    }
}

/// What a list reads and writes on the host: each slot's rows as the call holds them (`held`), and as each group of each row has them (`slots`); the call's numbers and
/// epsilon; the threads that sum a row.
struct Call {
    k: usize,
    threads: usize,
    eps: f32,
    num: [f32; 4],
    held: Vec<Vec<f32>>,
    slots: Vec<Vec<f32>>,
}

/// The sum of a block (kernels/engine.cu's `block_sum`): each warp's lanes added in halves, then the warps', or those one after another (`in_turn`: row_steps.cu's
/// `line_sum`).
fn block_sum(parts: &[f32], in_turn: bool) -> f32 {
    let warp = |v: &[f32]| -> f32 {
        let mut a = [0f32; 32];
        a[..v.len()].copy_from_slice(v);
        for o in [16, 8, 4, 2, 1] {
            let was = a;
            (0..32).for_each(|i| a[i] = was[i] + was[i ^ o]);
        }
        a[0]
    };
    let warps: Vec<f32> = parts.chunks(32).map(warp).collect();
    if in_turn {
        warps.iter().fold(0.0, |t, x| t + x)
    } else {
        warp(&warps)
    }
}

/// Each thread's sum of its values (every `threads`-th), then the block's.
fn row_sum(v: &[f32], threads: usize, in_turn: bool, add: impl Fn(f32, f32) -> f32) -> f32 {
    let mut parts = vec![0f32; threads];
    v.iter().enumerate().for_each(|(i, &x)| parts[i % threads] = add(parts[i % threads], x));
    block_sum(&parts, in_turn)
}

/// What a function of the GPU's library may be off by, of the largest number it is added to or is a factor of: four places of fp32 (CUDA's own bound is two for the
/// reciprocal root, the exponential, tanh and the error function).
const LIBRARY: f32 = 1.0 / (1 << 21) as f32;

/// The list `steps` on row `r` of `c` (a group of a row, where rows have several): the slots' rows after it, and how far from each the GPU may be by its library's functions
/// alone (`slack`). That is more than a place of bf16 only where a sum cancels: a LayerNorm's v w + b near zero, a GELU's 1 + erf(v) far below it.
fn host(steps: &[Step], c: &Call, r: usize, out: &mut [Vec<f32>], slack: &mut [Vec<f32>]) {
    let at = r * c.k;
    let read: Vec<&[f32]> = c.slots.iter().map(|s| if s.is_empty() { &s[..] } else { &s[at..at + c.k] }).collect();
    let (mut v, mut off) = (read[0].to_vec(), vec![0f32; c.k]);
    let (sigmoid, silu) = (|x: f32| 1.0 / (1.0 + (-x).exp()), |x: f32| x / (1.0 + (-x).exp()));
    let (a, b) = (c.num[0], c.num[1]);
    let k = c.k as f32;
    for &step in steps {
        // (what a step takes from the whole row)
        let whole = match step {
            Step::Rms | Step::RmsRoot | Step::RmsInTurn => 1.0 / (row_sum(&v, c.threads, step == Step::RmsInTurn, |s, x| x.mul_add(x, s)) / k + c.eps).sqrt(),
            Step::Center => row_sum(&v, c.threads, false, |s, x| s + x) / k,
            _ => 0.0,
        };
        let m = |s: u8, i: usize| read[s as usize][i];
        for (i, x) in v.iter_mut().enumerate() {
            let u = *x;
            off[i] = match step {
                Step::Rms | Step::RmsRoot | Step::RmsInTurn => off[i] * whole + (u * whole).abs() * LIBRARY,
                Step::Gelu | Step::GeluErf => u.abs() * LIBRARY,
                Step::Mul(s) | Step::MulAdd(s) => off[i] * m(s, i).abs(),
                Step::MulPlusOne(s) => off[i] * (1.0 + m(s, i)).abs(),
                Step::MulClamped(s) | Step::MulClampedDown(s) => off[i] * m(s, i).abs().min(a),
                _ => off[i],
            };
            *x = match step {
                Step::Round => round(u),
                Step::Store(s) => {
                    (out[s as usize][at + i], slack[s as usize][at + i]) = (round(u), off[i]);
                    u
                }
                Step::Add(s) => u + m(s, i),
                Step::Mul(s) => u * m(s, i),
                Step::MulPlusOne(s) => u * (1.0 + m(s, i)),
                Step::MulAdd(s) => u.mul_add(m(s, i), m(s + 1, i)),
                Step::AddProduct(s) => u + m(s, i) * m(s + 1, i),
                Step::Scale(n) => u * c.num[n as usize],
                Step::Divide(n) => u / c.num[n as usize],
                Step::ScaleBy(s) => u * m(s, 0),
                Step::Min(n) => u.min(c.num[n as usize]),
                Step::MulClamped(s) => u * m(s, i).max(-a).min(a),
                Step::MulClampedDown(s) => u * m(s, i).min(a).max(-a),
                Step::MulClampedPlusOne(s) => u * (m(s, i).max(-a).min(a) + 1.0),
                Step::Silu => silu(u),
                Step::SiluProduct => u * sigmoid(u),
                Step::SiluBy(n) => u / (1.0 + (-c.num[n as usize] * u).exp()),
                Step::Sigmoid => sigmoid(u),
                Step::Gelu => 0.5 * u * (1.0 + (0.797_884_6 * (u + 0.044715 * u * u * u)).tanh()),
                Step::GeluErf => (0.5 * u as f64 * (1.0 + libm::erf(u as f64 * std::f64::consts::FRAC_1_SQRT_2))) as f32,
                Step::Relu2 => u.max(0.0) * u.max(0.0),
                Step::Situ(s) => a * (u / a).tanh() * sigmoid(u) * b * (m(s, i) / b).tanh(),
                Step::Xielu(s) => {
                    let p = &c.held[s as usize];
                    let soft = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
                    let (ap, an) = (soft(p[0]), p[2] + soft(p[1]));
                    if u > 0.0 {
                        ap * u * u + p[2] * u
                    } else {
                        (u.min(p[3]).exp_m1() - u) * an + p[2] * u
                    }
                }
                Step::Rms | Step::RmsRoot | Step::RmsInTurn => u * whole,
                Step::Center => u - whole,
            };
        }
    }
}

/// Whether a list holds a step the host computes otherwise than the GPU: its library's reciprocal root, exponential, tanh and error function.
fn near(steps: &[Step]) -> bool {
    use Step::*;
    steps.iter().any(|s| matches!(s, Rms | RmsInTurn | Silu | SiluProduct | SiluBy(_) | Sigmoid | Gelu | GeluErf | Situ(_) | Xielu(_)))
}

/// Places of bf16 between two of its values.
fn places(a: u16, b: u16) -> u32 {
    let key = |x: u16| if x & 0x8000 != 0 { -((x & 0x7fff) as i32) } else { x as i32 };
    (key(a) - key(b)).unsigned_abs()
}

/// The lists by name, with a bit for each slot that holds one row (a weight, a scalar) for every row of the call.
const LISTS: [(&str, StepList, u32); 31] = [
    ("norm", lists::NORM, 0b10),
    ("norm (1 + w)", lists::NORM_PLUS_ONE, 0b10),
    ("norm, root", lists::NORM_ROOT, 0b10),
    ("norm, root, no weight", lists::NORM_ROOT_BARE, 0),
    ("norm, rounded", lists::NORM_ROUNDED, 0b10),
    ("norm of the weighted row", lists::NORM_INPUT, 0b10),
    ("layer norm", lists::LAYER_NORM, 0b110),
    ("add, norm", lists::ADD_NORM, 0b100),
    ("add, norm (1 + w)", lists::ADD_NORM_PLUS_ONE, 0b100),
    ("scale, norm", lists::SCALE_NORM, 0b10),
    ("sandwich", lists::SANDWICH, 0b1100),
    ("sandwich, scaled", lists::SANDWICH_SCALED, 0b10_1100),
    ("add", lists::ADD, 0),
    ("gated add", lists::GATED_ADD, 0b110),
    ("silu gate", lists::SILU_GATE, 0),
    ("silu gate, rounded", lists::SILU_GATE_ROUNDED, 0),
    ("silu product gate, rounded", lists::SILU_PRODUCT_GATE_ROUNDED, 0),
    ("gelu gate, rounded", lists::GELU_GATE_ROUNDED, 0),
    ("silu gate, limited", lists::SILU_GATE_LIMITED, 0),
    ("gelu gate, limited", lists::GELU_GATE_LIMITED, 0),
    ("gelu (erf) gate, limited", lists::GELU_ERF_GATE_LIMITED, 0),
    ("limited silu gate", lists::SILU_LIMITED_GATE, 0),
    ("silu gate, rounded, limited", lists::SILU_GATE_ROUNDED_LIMITED, 0),
    ("sharp silu gate", lists::SHARP_SILU_GATE, 0),
    ("situ gate", lists::SITU_GATE, 0),
    ("relu2", lists::RELU2, 0),
    ("xielu", lists::XIELU, 0b10_0000),
    ("silu", lists::SILU, 0),
    ("silu of the mean", lists::MEAN_SILU, 0),
    ("sigmoid gate", lists::SIGMOID_GATE, 0),
    ("per-layer input", lists::LAYER_INPUT, 0),
];

/// Lists whose calls have slots of fp32, with a bit for each of those (the gated residual's factors, the experts' sum in fp32).
const WIDE: [(&str, StepList, u32, u32); 2] = [("gated add, fp32 factors", lists::GATED_ADD, 0b110, 0b110), ("add, fp32", lists::ADD, 0, 0b10)];

/// Lists on rows of four groups (a residual's streams), whose slots' rows are, and a bit for each slot of fp32.
const GROUPED: [(&str, StepList, [Of; 4], u32); 3] = [
    ("norm (1 + w), in turn, by group", lists::NORM_PLUS_ONE_IN_TURN, [Of::Each, Of::Group, Of::All, Of::All], 0),
    ("streams' update", lists::STREAM_UPDATE, [Of::Row, Of::Each, Of::Group, Of::Value], 0b1000),
    ("streams' update, norm", lists::STREAM_UPDATE_NORM, [Of::Row, Of::Each, Of::Group, Of::Value], 0b1000),
];

/// The slots `steps` read or store to, a bit each.
fn named(steps: &[Step]) -> u32 {
    use Step::*;
    steps.iter().fold(1, |m, s| {
        m | match *s {
            Store(k) | Add(k) | Mul(k) | MulPlusOne(k) | ScaleBy(k) | MulClamped(k) | MulClampedDown(k) | MulClampedPlusOne(k) | Situ(k) | Xielu(k) => 1 << k,
            MulAdd(k) | AddProduct(k) => 3 << k,
            _ => 0,
        }
    })
}

/// A list to check: its slots' rows and, a bit each, those of fp32; the groups of a row.
struct Case {
    name: &'static str,
    list: StepList,
    groups: usize,
    of: [Of; 8],
    wide: u32,
}

fn cases() -> Vec<Case> {
    let one =
        |name, list, one: u32, wide| Case { name, list, groups: 1, of: std::array::from_fn(|i| if one >> i & 1 == 1 { Of::All } else { Of::Each }), wide };
    let plain = LISTS.iter().map(|&(name, list, all)| one(name, list, all, 0)).chain(WIDE.iter().map(|&(name, list, all, wide)| one(name, list, all, wide)));
    let grouped =
        GROUPED.iter().map(|&(name, list, of, wide)| Case { name, list, groups: 4, of: std::array::from_fn(|i| *of.get(i).unwrap_or(&Of::Each)), wide });
    plain.chain(grouped).collect()
}

/// How a call runs (`call`): by the kernel a call of so few rows takes, by the one that reads the list, by the one for many rows, whose threads each make eight shares of a sum; and, planted, by the one
/// that reads the list with a sum shared out over half as many threads.
#[derive(Clone, Copy, PartialEq)]
enum Way {
    Few,
    Read,
    Eights,
    Halved,
}

/// One call of a list on random rows, a sum shared out over `threads` (None: as its layers do), by the kernels `ways`: (the values the two differ in, the values otherwise than the host's by the first of
/// them, the most places of bf16 between those past what the GPU's library may be off by, the values). None: the kernel for many rows does not take it.
fn call(
    dev: &Dev,
    kern: &RowKern,
    rng: &mut Rng,
    case: &Case,
    (rows, k): (usize, usize),
    threads: Option<u32>,
    ways: [Way; 2],
) -> Result<Option<(usize, usize, u32, usize)>> {
    let (steps, wide, groups) = (case.list.steps(), case.wide, case.groups);
    let used = named(steps);
    let held: Vec<Vec<f32>> = (0..8)
        .map(|i| {
            let (of, (_, n)) = (case.of[i], case.of[i].at(0, 0, (rows, groups)));
            let values = match of {
                _ if used >> i & 1 == 0 => 0,
                Of::Value => n,
                Of::All => k.max(4),
                _ => n * k,
            };
            let near_one = !matches!(of, Of::Each | Of::Row);
            let of = |x: f32| if wide >> i & 1 == 1 { x } else { round(x) };
            (0..values).map(|_| of(if near_one { 1.0 + rng.normal(0.3) } else { rng.normal(2.0) })).collect()
        })
        .collect();
    let slots = (held.iter().zip(case.of))
        .map(|(v, of)| {
            let each = (0..rows * groups).map(|r| of.at(r / groups, r % groups, (rows, groups)).0);
            match of {
                _ if v.is_empty() => Vec::new(),
                Of::Value => each.flat_map(|at| vec![v[at]; k]).collect(),
                _ => each.flat_map(|at| v[at * k..][..k].to_vec()).collect(),
            }
        })
        .collect();
    let summed = threads.unwrap_or(if groups > 1 { 256 } else { (k as u32).div_ceil(32).min(32) * 32 }) as usize;
    let c = Call { k, threads: summed, eps: 1e-6, num: [6.0, 1.7, 0.0, 0.0], held, slots };
    let bits = |v: &[f32]| v.iter().map(|&x| round_bits(x)).collect::<Vec<u16>>();
    let mut got: Vec<Vec<Vec<u16>>> = Vec::new();
    for way in ways {
        let bufs: Vec<Option<Buf>> = c
            .held
            .iter()
            .enumerate()
            .map(|(i, v)| {
                (!v.is_empty())
                    .then(|| {
                        let b = Buf::new(v.len() * 4)?;
                        if wide >> i & 1 == 1 {
                            b.write(0, v)?;
                        } else {
                            b.write(0, &bits(v))?;
                        }
                        Ok(b)
                    })
                    .transpose()
            })
            .collect::<Result<_>>()?;
        let mut r = Rows::new(case.list, rows as u32, k as i32).eps(c.eps).num(0, c.num[0]).num(1, c.num[1]);
        if groups > 1 {
            r = r.groups(groups as u32);
        }
        if let Some(threads) = threads {
            r = r.threads(threads);
        }
        for (i, b) in bufs.iter().enumerate() {
            if let Some(b) = b {
                let (row, group) = case.of[i].strides(groups, k);
                r = if wide >> i & 1 == 1 { r.slot_f32(i, b.ptr, row) } else { r.slot(i, b.ptr, row) }.group(i, group);
            }
        }
        // SAFETY: each slot's buffer holds the call's rows.
        let ran = unsafe {
            match way {
                Way::Few => kern.run(dev.stream, &r).map(|()| true)?,
                Way::Read => kern.run_reading(dev.stream, &r).map(|()| true)?,
                Way::Eights => kern.run_as(dev.stream, &r, true)?,
                Way::Halved => kern.run_reading(dev.stream, &r.threads(summed as u32 / 2)).map(|()| true)?,
            }
        };
        dev.sync()?;
        if !ran {
            return Ok(None);
        }
        got.push(
            bufs.iter()
                .zip(&c.slots)
                .enumerate()
                .map(|(i, (b, v))| {
                    // (an fp32 slot, or one whose rows several groups read, is read alone: no list stores to one)
                    let own = wide >> i & 1 == 0 && case.of[i] == Of::Each;
                    let mut out = if own { vec![0u16; v.len()] } else { bits(v) };
                    b.as_ref().filter(|_| own).map_or(Ok(()), |b| b.read(0, &mut out))?;
                    Ok(out)
                })
                .collect::<Result<_>>()?,
        );
    }
    let mut want = c.slots.clone();
    let mut slack: Vec<Vec<f32>> = c.slots.iter().map(|v| vec![0.0; v.len()]).collect();
    (0..rows * groups).for_each(|r| host(steps, &c, r, &mut want, &mut slack));
    let (mut apart, mut off, mut most, mut n) = (0, 0, 0, 0);
    for (((a, b), w), slack) in got[0].iter().zip(&got[1]).zip(&want).zip(&slack) {
        for (((&a, &b), &w), &slack) in a.iter().zip(b).zip(w).zip(slack) {
            let d = places(a, round_bits(w));
            // (a value within a place, or within its library's functions, is not counted among the places)
            let beyond = if d > 1 && (f32::from_bits((a as u32) << 16) - w).abs() <= slack { 1 } else { d };
            (apart, off, most, n) = (apart + (a != b) as usize, off + (d > 0) as usize, most.max(beyond), n + 1);
        }
    }
    Ok(Some((apart, off, most, n)))
}

/// The lists' kernels for many rows (`Way::Eights`) held to the bits of the ones a call of few rows takes: every list with a sum, or on rows of groups, at the widths layers have, a sum shared out over 1,024,
/// 512 and 256 threads. And that this sees a sum added in another order: planted (`Way::Halved`), it is to change a value of each list with a sum, which is what a share given to the wrong thread would do.
fn eights(dev: &Dev, kern: &RowKern, rng: &mut Rng, all: &[Case]) -> Result<bool> {
    let mut ok = true;
    for case in all {
        let summed = case.list.steps().iter().any(|s| matches!(s, Step::Rms | Step::RmsRoot | Step::RmsInTurn | Step::Center));
        let (mut apart, mut n, mut calls) = (0, 0, 0);
        for k in [256, 512, 1000, 1024, 1032, 2048, 2560, 3840, 4096, 6656, 8192] {
            for rows in [1, 3, 17, 40] {
                for threads in [None, Some(512), Some(256)].into_iter().filter(|t| t.is_none_or(|t| k >= t as usize)) {
                    let Some(r) = call(dev, kern, rng, case, (rows, k), threads, [Way::Eights, Way::Read])? else { continue };
                    (apart, n, calls) = (apart + r.0, n + r.3, calls + 1);
                }
            }
        }
        if calls > 0 {
            ok &= apart == 0;
            println!(
                "{} {}, eight shares a thread: {calls} calls, {apart} of {n} values not the bits of a share a thread",
                if apart == 0 { "ok  " } else { "FAIL" },
                case.name
            );
        } else if summed && kern.compiled(&case.list) {
            ok = false;
            println!("FAIL {}: no kernel of eight shares a thread took it", case.name);
        }
        if calls > 0 && summed {
            // (most sums of bf16 values' squares are the same in every order, and a factor's last bit moves a value of bf16 in some hundred thousand)
            let mut seen = 0;
            for _ in 0..600 {
                seen += call(dev, kern, rng, case, (64, 8192), None, [Way::Eights, Way::Halved])?.unwrap_or_default().0;
                if seen > 0 {
                    break;
                }
            }
            ok &= seen > 0;
            println!("{} {}, planted: a sum shared out over half as many threads", if seen > 0 { "seen" } else { "FAIL NOT SEEN" }, case.name);
        }
    }
    Ok(ok)
}

/// The development command `rowcheck`.
pub fn run() -> Result<bool> {
    let dev = Dev::new(0)?;
    let kern = RowKern::load(&dev)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut ok = true;
    let (mut calls, mut values) = (0, 0);
    let all = cases();
    for case in &all {
        let (name, list) = (case.name, &case.list);
        let (mut apart, mut off, mut most, mut n) = (0, 0, 0, 0);
        for k in [1, 7, 32, 33, 100, 256, 1000, 1024, 1025, 2048, 2560, 4095, 4096, 8192] {
            for rows in [1, 2, 3, 4, 5, 8, 16, 17] {
                let r = call(&dev, &kern, &mut rng, case, (rows, k), None, [Way::Few, Way::Read])?.unwrap_or_default();
                (apart, off, most, n) = (apart + r.0, off + r.1, most.max(r.2), n + r.3);
                calls += 1;
            }
        }
        let good = apart == 0 && if near(list.steps()) { most <= 1 && off * 100 <= n } else { off == 0 };
        ok &= good;
        values += n;
        let how = if kern.compiled(list) { "compiled, the bits of the list read" } else { "read" };
        println!("{} {name}: {how} ({apart} apart); {off} of {n} values not the host's, at most {most} places of bf16", if good { "ok  " } else { "FAIL" });
    }
    ok &= eights(&dev, &kern, &mut rng, &all)?;
    ok &= crate::kcheck_prep::run(&dev, &mut rng)?;
    println!("{}: {calls} calls of {} lists, {values} values", if ok { "the row kernels: ok" } else { "the row kernels: FAIL" }, all.len());
    Ok(ok)
}

/// Random bf16 values, `RING` bytes, handed out a piece after another and from the start again: what a launch reads there was last touched `RING` bytes ago, so it comes from
/// the GPU's memory and not from its L2. A model reads each matrix once a pass, and rows that were written some products ago are gone from the L2 too.
pub(crate) struct Ring(Buf, std::cell::Cell<usize>);

/// More than five times the largest L2 there is (96 MiB, on 142 multiprocessors of Ada).
const RING: usize = 640 << 20;

impl Ring {
    pub fn new(dev: &Dev, rng: &mut Rng) -> Result<Ring> {
        const PART: usize = 16 << 20;
        let b = Buf::new(RING)?;
        let some: Vec<u16> = (0..1 << 16).map(|_| round_bits(rng.normal(1.0))).collect();
        b.write(0, &(0..PART / 2).map(|i| some[i % some.len()]).collect::<Vec<u16>>())?;
        for at in (PART..RING).step_by(PART) {
            // SAFETY: two parts of the buffer that do not meet.
            unsafe { copy_d2d_async(b.ptr + at as u64, b.ptr, PART, dev.stream)? };
        }
        dev.sync()?;
        Ok(Ring(b, Default::default()))
    }

    /// The next `bytes` of it.
    fn next(&self, bytes: usize) -> u64 {
        let at = if self.1.get() + bytes > RING { 0 } else { self.1.get() };
        self.1.set((at + bytes).next_multiple_of(4096));
        self.0.ptr + at as u64
    }

    /// The addresses of a launch's operands, of `bytes` each: the same ones at every call, but for those of `cold` (a bit an operand), which move on.
    pub fn places<const N: usize>(&self, bytes: [usize; N], cold: u32) -> impl Fn() -> [u64; N] + '_ {
        let same = bytes.map(|b| self.next(b));
        move || std::array::from_fn(|i| if cold >> i & 1 == 1 { self.next(bytes[i]) } else { same[i] })
    }
}

/// What keeps the stream busy while the host queues a timing's runs (`us`): a buffer, and how many times it is filled for 16 ms, longer than the queueing takes.
pub(crate) fn held(dev: &Dev, t: &Timer) -> Result<(Buf, usize)> {
    let big = Buf::new(256 << 20)?;
    t.start(dev.stream)?;
    (0..4).try_for_each(|_| big.fill_async(0, dev.stream))?;
    let one = (t.stop(dev.stream)? as f64 / 4.0).max(0.01);
    Ok((big, (16.0 / one).ceil() as usize))
}

/// The microseconds of one `run` among many queued one after another, the least of three: the stream is kept busy by `hold` until they are all queued, so that the GPU
/// never waits for the host.
pub(crate) fn us(dev: &Dev, t: &Timer, hold: &(Buf, usize), run: impl Fn() -> Result<()>) -> Result<f64> {
    const RUNS: usize = 200;
    let mut least = f64::INFINITY;
    for _ in 0..3 {
        for _ in 0..hold.1 {
            hold.0.fill_async(0, dev.stream)?;
        }
        t.start(dev.stream)?;
        for _ in 0..RUNS {
            run()?;
        }
        least = least.min(t.stop(dev.stream)? as f64 * 1e3 / RUNS as f64);
    }
    Ok(least)
}

/// `rowcheck --speed`: what the row kernels' choices are made from, on this GPU, in microseconds a launch, with the operands in the L2 and with them out of it (`Ring`). The
/// short lists of a decode step in each form they have (what `SPREAD` and `row_one` are set by), and the gated residual streams' launches apart and joined (what
/// src/dynamic/fuse.rs joins). A whole step of a model decides where the two differ.
pub fn speed() -> Result<()> {
    let dev = Dev::new(0)?;
    let (rows_of, k35, res, t) = (RowKern::load(&dev)?, Kern35::load(&dev)?, KernRes::load(&dev)?, Timer::new()?);
    println!("{} (sm_{}{}), {} multiprocessors; microseconds a launch", dev.name, dev.cc.0, dev.cc.1, dev.sms);
    let s = dev.stream;
    let ring = Ring::new(&dev, &mut Rng(0x9e37_79b9_7f4a_7c15))?;
    let hold = held(&dev, &t)?;

    println!("\nthe norms of many rows, in the L2 and out of it: a share of a row's sum a thread, and eight (*: what the engine takes); rows: for each multiprocessor");
    println!("{:<18} {:>6} {:>5} {:>6} | {:>8} {:>8} | {:>8} {:>8}", "list", "width", "rows", "rows", "one", "eight", "one", "eight");
    // A line of the table: a call's kernels by the bytes of its slots and the call at their places.
    let both = |name: &str, (k, rows): (usize, usize), bytes: [usize; 8], call: &dyn Fn([u64; 8]) -> Rows| -> Result<()> {
        let mut line = format!("{name:<18} {k:>6} {rows:>5} {:>6.1}", rows as f64 / dev.sms as f64);
        for cold in [0, u32::MAX] {
            let at = ring.places(bytes, cold);
            let takes = rows_of.takes_eights(&call(at()))?;
            // SAFETY: each slot's place holds the call's rows.
            let of = |eights| us(&dev, &t, &hold, || unsafe { rows_of.run_as(s, &call(at()), eights).map(|_| ()) });
            let (a, b) = (of(false)?, of(true)?);
            line += &format!(" | {a:>7.2}{} {b:>7.2}{}", if takes { ' ' } else { '*' }, if takes { '*' } else { ' ' });
        }
        println!("{line}");
        Ok(())
    };
    for (name, list) in [("norm", lists::NORM), ("add, norm", lists::ADD_NORM), ("sandwich", lists::SANDWICH), ("layer norm", lists::LAYER_NORM)] {
        for k in [2560usize, 3840, 6656] {
            let sms = dev.sms as usize;
            for rows in [16, 32, 64, 128, sms, 2 * sms, 3 * sms, 512, 1024, 2048] {
                let used = named(list.steps());
                let weight = |i: usize| i < 4 && LISTS.iter().any(|&(_, l, one)| l == list && one >> i & 1 == 1);
                let bytes: [usize; 8] = std::array::from_fn(|i| if used >> i & 1 == 0 { 0 } else { 2 * k * if weight(i) { 1 } else { rows } });
                let call = |at: [u64; 8]| {
                    let r = Rows::new(list, rows as u32, k as i32).eps(1e-6);
                    // (its layers sum it by so many, `Rows::layer_norm`)
                    let r = if list == lists::LAYER_NORM { r.threads(256) } else { r };
                    (0..8).filter(|i| used >> i & 1 == 1).fold(r, |r, i| r.slot(i, at[i], if weight(i) { 0 } else { k as i32 }))
                };
                both(name, (k, rows), bytes, &call)?;
            }
        }
    }
    // (the gated residual streams, four a row: a stream is a row of its own to the kernels)
    for d in [2048usize, 2560] {
        for rows in [16, 32, 64, 128, 256, 512, 1024, 2048] {
            let (x, nu, di) = (2 * 4 * rows * d, rows as u32, d as i32);
            both("four streams, norm", (d, rows), [x, 2 * 4 * d, 0, 0, 0, 0, 0, x], &|a| Rows::stream_norm(a[0], a[1], a[7], nu, di, 4, 1e-6))?;
            both("their update", (d, rows), [2 * rows * d, x, 0, 4 * 4 * rows, 0, 0, 0, 0], &|a| Rows::stream_update(a[1], a[0], a[3], nu, di, 4))?;
        }
    }

    crate::kcheck_prep::speed(&dev, (&ring, &t, &hold))?;

    println!("\nthe short lists, in the L2 and out of it: a value a thread by the kernel for it, the same by the kernel for every call, 8 values a thread (*: what the engine takes);");
    println!("blocks: of a value a thread, for each multiprocessor");
    println!(
        "{:<27} {:>6} {:>5} {:>6} | {:>8} {:>8} {:>8} | {:>8} {:>8} {:>8}",
        "list", "width", "rows", "blocks", "one", "general", "eight", "one", "general", "eight"
    );
    const FEW: [(&str, StepList, bool); 9] = [
        ("add", lists::ADD, false),
        ("gated add, fp32 factors", lists::GATED_ADD, true),
        ("silu gate", lists::SILU_GATE, false),
        ("silu product gate, rounded", lists::SILU_PRODUCT_GATE_ROUNDED, false),
        ("gelu gate, rounded", lists::GELU_GATE_ROUNDED, false),
        ("relu2", lists::RELU2, false),
        ("xielu", lists::XIELU, false),
        ("silu", lists::SILU, false),
        ("silu of the mean", lists::MEAN_SILU, false),
    ];
    // (a decode step's rows, then those about where a value a thread stops to pay)
    let near = |k: usize| [6, 8, 10, 13, 16, 20].map(|b| (k, (b * dev.sms as usize * 256).div_ceil(k)));
    let calls = [&[(2048, 1), (2048, 16), (8192, 1), (8192, 4), (8192, 16)][..], &near(4096), &near(16384)].concat();
    for (name, list, factors) in FEW {
        let used = named(list.steps());
        for &(k, rows) in &calls {
            // (the gated add's factors: one row of fp32 for all)
            let of_fp32 = |i: usize| factors && (i == 1 || i == 2);
            let bytes: [usize; 8] = std::array::from_fn(|i| {
                if used >> i & 1 == 0 {
                    0
                } else if of_fp32(i) {
                    4 * k
                } else {
                    2 * rows * k
                }
            });
            let call = |at: [u64; 8]| {
                let r = Rows::new(list, rows as u32, k as i32).num(0, 4.0);
                (0..8).filter(|i| used >> i & 1 == 1).fold(r, |r, i| if of_fp32(i) { r.slot_f32(i, at[i], 0) } else { r.slot(i, at[i], k as i32) })
            };
            let mut line = format!("{name:<27} {k:>6} {rows:>5} {:>6.1}", (rows * k.div_ceil(256)) as f64 / dev.sms as f64);
            for cold in [0, u32::MAX] {
                let at = ring.places(bytes, cold);
                let takes = rows_of.values_a_thread(&call(at()))? == 1;
                // SAFETY: each slot's place holds the call's rows.
                let of = |per, one| us(&dev, &t, &hold, || unsafe { rows_of.run_so(s, &call(at()), per, one) });
                let (a, b, c) = (of(1, true)?, of(1, false)?, of(8, false)?);
                line += &format!(" | {a:>7.2}{} {b:>8.2} {c:>7.2}{}", if takes { '*' } else { ' ' }, if takes { ' ' } else { '*' });
            }
            println!("{line}");
        }
    }

    println!("\nfour gated residual streams, the operands in the L2, only the weights out of it, and all of them: the update and the next norm by two launches and by one; the inject");
    println!("product and the mix by two and by one");
    println!("{:>6} {:>5} | {:>25} | {:>25}", "width", "rows", "update and norm", "product and mix");
    const HC: usize = 4;
    for d in [2048usize, 2560] {
        for rows in [1usize, 4, 16, 32, 48, 64, 128, 512, 1024, 2048] {
            let (n, nu, di, hc, k) = (2 * rows * HC * d, rows as u32, d as i32, HC as u32, (HC * d) as i32);
            let mut line = [String::new(), String::new()];
            // (the operands: the streams, a block's output, the norms' weight, the normed streams, the gate, the inject matrix; what is small is the same at every call)
            let small = (Buf::zeroed(rows * HC * 4)?, Buf::zeroed(rows * HC * 2)?, Buf::zeroed(rows * d * 2)?);
            for cold in [0, 0b100100, u32::MAX] {
                let at = ring.places([n, 2 * rows * d, 2 * HC * d, n, n, 2 * HC * HC * d], cold);
                let lists = |[x, o, w, xn, ..]: [u64; 6]| {
                    let (update, norm) = (Rows::stream_update(x, o, small.0.ptr, nu, di, hc), Rows::stream_norm(x, w, xn, nu, di, hc, 1e-6));
                    let both = update.then(&[Step::Round, Step::RmsInTurn, Step::MulPlusOne(2), Step::Store(crate::kern::steps::OUT as u8)]).eps(1e-6);
                    (update, norm, both.slot(2, w, 0).group(2, di).slot(crate::kern::steps::OUT, xn, k).group(crate::kern::steps::OUT, di))
                };
                // SAFETY: places and buffers of the sizes the kernels read and write.
                let apart = us(&dev, &t, &hold, || unsafe {
                    let (update, norm, _) = lists(at());
                    rows_of.run(s, &update).and_then(|()| rows_of.run(s, &norm))
                })?;
                let joined = us(&dev, &t, &hold, || unsafe { rows_of.run(s, &lists(at()).2) })?;
                let mix = |[.., xn, gw, _]: [u64; 6], inject| unsafe { res.gated(s, gw, xn, inject, small.2.ptr, small.0.ptr, nu, di, HC) };
                let before = us(&dev, &t, &hold, || {
                    let p = at();
                    // SAFETY: as above.
                    unsafe { k35.small_linear(s, p[3], k, p[5], small.1.ptr, HC as i32, nu, HC as i32, k)? };
                    mix(p, Inject::Made(small.1.ptr))
                })?;
                let beside = us(&dev, &t, &hold, || {
                    let p = at();
                    mix(p, Inject::By(p[5]))
                })?;
                line[0] += &format!(" {apart:>7.2} {joined:>7.2}");
                line[1] += &format!(" {before:>7.2} {beside:>7.2}");
            }
            println!("{d:>6} {rows:>5} |{} |{}", line[0], line[1]);
        }
    }
    Ok(())
}
