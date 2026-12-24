//! `glyd-engine rowcheck`: the row kernels (kernels/row_steps.cu) on random rows, list by list (`kern::steps::lists`). Two things are held. A list that is compiled gives
//! the bits of the kernel that reads it as it runs. And each list gives what the host makes of it a step at a time (`host`), a sum added in the order the kernels add it:
//! every value to the bit where a list's steps are IEEE operations alone; where a step is a function of the GPU's library (its reciprocal root, its exponential, its tanh)
//! all but one value in a hundred to the bit, and those a place of bf16 away, or no further than that function may be off by. Exit status 1 where one is not held.

use crate::dev::{Buf, Dev};
use crate::ffi::Result;
use crate::kern::steps::{lists, Step, StepList};
use crate::kern::{RowKern, Rows};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A normal value of deviation `s`.
    fn normal(&mut self, s: f32) -> f32 {
        let (u, v) = (((self.next() >> 11) + 1) as f64 / (1u64 << 53) as f64, (self.next() >> 11) as f64 / (1u64 << 53) as f64);
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32 * s
    }
}

fn round(x: f32) -> f32 {
    f32::from_bits((round_bits(x) as u32) << 16)
}

/// bf16's bits of `x`, rounded to nearest, ties to even; the GPU's NaN.
fn round_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return 0x7fff;
    }
    ((b as u64 + 0x7fff + ((b >> 16) & 1) as u64) >> 16) as u16
}

/// What a list reads and writes on the host: each slot's rows (every row its own, a weight's repeated), the call's numbers and epsilon.
struct Call {
    k: usize,
    threads: usize,
    eps: f32,
    num: [f32; 4],
    slots: Vec<Vec<f32>>,
}

/// The sum of a block (kernels/engine.cu's `block_sum`): each warp's lanes added in halves, then the warps'.
fn block_sum(parts: &[f32]) -> f32 {
    let warp = |v: &[f32]| -> f32 {
        let mut a = [0f32; 32];
        a[..v.len()].copy_from_slice(v);
        for o in [16, 8, 4, 2, 1] {
            let was = a;
            (0..32).for_each(|i| a[i] = was[i] + was[i ^ o]);
        }
        a[0]
    };
    warp(&parts.chunks(32).map(warp).collect::<Vec<f32>>())
}

/// Each thread's sum of its values (every `threads`-th), then the block's.
fn row_sum(v: &[f32], threads: usize, add: impl Fn(f32, f32) -> f32) -> f32 {
    let mut parts = vec![0f32; threads];
    v.iter().enumerate().for_each(|(i, &x)| parts[i % threads] = add(parts[i % threads], x));
    block_sum(&parts)
}

/// What a function of the GPU's library may be off by, of the largest number it is added to or is a factor of: four places of fp32 (CUDA's own bound is two for the
/// reciprocal root, the exponential, tanh and the error function).
const LIBRARY: f32 = 1.0 / (1 << 21) as f32;

/// The list `steps` on row `r` of `c`: the slots' rows after it, and how far from each the GPU may be by its library's functions alone (`slack`). That is more than a place
/// of bf16 only where a sum cancels: a LayerNorm's v w + b near zero, a GELU's 1 + erf(v) far below it.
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
            Step::Rms => 1.0 / (row_sum(&v, c.threads, |s, x| x.mul_add(x, s)) / k + c.eps).sqrt(),
            Step::RmsRoot => 1.0 / (row_sum(&v, c.threads, |s, x| x.mul_add(x, s)) / k + c.eps).sqrt(),
            Step::Center => row_sum(&v, c.threads, |s, x| s + x) / k,
            _ => 0.0,
        };
        let m = |s: u8, i: usize| read[s as usize][i];
        for (i, x) in v.iter_mut().enumerate() {
            let u = *x;
            off[i] = match step {
                Step::Rms | Step::RmsRoot => off[i] * whole + (u * whole).abs() * LIBRARY,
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
                Step::ScaleBy(s) => u * c.slots[s as usize][0],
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
                Step::Tanh => u.tanh(),
                Step::Situ(s) => a * (u / a).tanh() * sigmoid(u) * b * (m(s, i) / b).tanh(),
                Step::Xielu(s) => {
                    let p = &c.slots[s as usize];
                    let soft = |x: f32| if x > 20.0 { x } else { x.exp().ln_1p() };
                    let (ap, an) = (soft(p[0]), p[2] + soft(p[1]));
                    if u > 0.0 {
                        ap * u * u + p[2] * u
                    } else {
                        (u.min(p[3]).exp_m1() - u) * an + p[2] * u
                    }
                }
                Step::Rms | Step::RmsRoot => u * whole,
                Step::Center => u - whole,
            };
        }
    }
}

/// Whether a list holds a step the host computes otherwise than the GPU: its library's reciprocal root, exponential, tanh and error function.
fn near(steps: &[Step]) -> bool {
    use Step::*;
    steps.iter().any(|s| matches!(s, Rms | Silu | SiluProduct | SiluBy(_) | Sigmoid | Gelu | GeluErf | Tanh | Situ(_) | Xielu(_)))
}

/// Places of bf16 between two of its values.
fn places(a: u16, b: u16) -> u32 {
    let key = |x: u16| if x & 0x8000 != 0 { -((x & 0x7fff) as i32) } else { x as i32 };
    (key(a) - key(b)).unsigned_abs()
}

/// The lists by name, with a bit for each slot that holds one row (a weight, a scalar) for every row of the call.
const LISTS: [(&str, StepList, u32); 33] = [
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
    ("soft cap", lists::SOFT_CAP, 0),
    ("scale, soft cap", lists::SCALE_SOFT_CAP, 0),
    ("scale", lists::SCALE, 0),
];

/// Lists whose calls have slots of fp32, with a bit for each of those (the gated residual's factors, the experts' sum in fp32).
const WIDE: [(&str, StepList, u32, u32); 2] = [("gated add, fp32 factors", lists::GATED_ADD, 0b110, 0b110), ("add, fp32", lists::ADD, 0, 0b10)];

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

/// One call of `list` on random rows, the slots of `one` a row for all and those of `wide` in fp32, by the kernel a call takes and by the one that reads the list: (the
/// values the two differ in, the values otherwise than the host's, the most places of bf16 between them past what the GPU's library may be off by, the values).
fn call(dev: &Dev, kern: &RowKern, rng: &mut Rng, list: &StepList, (one, wide): (u32, u32), rows: usize, k: usize) -> Result<(usize, usize, u32, usize)> {
    let steps = list.steps();
    let used = named(steps);
    let c = Call {
        k,
        threads: (k as u32).div_ceil(32).min(32) as usize * 32,
        eps: 1e-6,
        num: [6.0, 1.7, 0.0, 0.0],
        slots: (0..8)
            .map(|i| match (used >> i & 1, one >> i & 1) {
                (0, _) => Vec::new(),
                (_, 0) => (0..rows * k).map(|_| rng.normal(2.0)).map(|x| if wide >> i & 1 == 1 { x } else { round(x) }).collect(),
                _ => {
                    let w: Vec<f32> = (0..k.max(4)).map(|_| 1.0 + rng.normal(0.3)).map(|x| if wide >> i & 1 == 1 { x } else { round(x) }).collect();
                    (0..rows.max(4)).flat_map(|_| w[..k].to_vec()).collect()
                }
            })
            .collect(),
    };
    let bits = |v: &[f32]| v.iter().map(|&x| round_bits(x)).collect::<Vec<u16>>();
    let mut got: Vec<Vec<Vec<u16>>> = Vec::new();
    for read in [false, true] {
        let bufs: Vec<Option<Buf>> = c
            .slots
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
        let mut r = Rows::new(*list, rows as u32, k as i32).eps(c.eps).num(0, c.num[0]).num(1, c.num[1]);
        for (i, b) in bufs.iter().enumerate() {
            if let Some(b) = b {
                let stride = if one >> i & 1 == 1 { 0 } else { k as i32 };
                r = if wide >> i & 1 == 1 { r.slot_f32(i, b.ptr, stride) } else { r.slot(i, b.ptr, stride) };
            }
        }
        // SAFETY: each slot's buffer holds the call's rows.
        unsafe {
            if read {
                kern.run_reading(dev.stream, &r)?
            } else {
                kern.run(dev.stream, &r)?
            }
        };
        dev.sync()?;
        got.push(
            bufs.iter()
                .zip(&c.slots)
                .enumerate()
                .map(|(i, (b, v))| {
                    // (an fp32 slot is read alone: no list stores to one)
                    let mut out = if wide >> i & 1 == 1 { bits(v) } else { vec![0u16; v.len()] };
                    b.as_ref().filter(|_| wide >> i & 1 == 0).map_or(Ok(()), |b| b.read(0, &mut out))?;
                    Ok(out)
                })
                .collect::<Result<_>>()?,
        );
    }
    let mut want = c.slots.clone();
    let mut slack: Vec<Vec<f32>> = c.slots.iter().map(|v| vec![0.0; v.len()]).collect();
    (0..rows).for_each(|r| host(steps, &c, r, &mut want, &mut slack));
    let (mut apart, mut off, mut most, mut n) = (0, 0, 0, 0);
    for (((a, b), w), slack) in got[0].iter().zip(&got[1]).zip(&want).zip(&slack) {
        for (((&a, &b), &w), &slack) in a.iter().zip(b).zip(w).zip(slack) {
            let d = places(a, round_bits(w));
            // (a value within a place, or within its library's functions, is not counted among the places)
            let beyond = if d > 1 && (f32::from_bits((a as u32) << 16) - w).abs() <= slack { 1 } else { d };
            (apart, off, most, n) = (apart + (a != b) as usize, off + (d > 0) as usize, most.max(beyond), n + 1);
        }
    }
    Ok((apart, off, most, n))
}

/// The development command `rowcheck`.
pub fn run() -> Result<bool> {
    let dev = Dev::new(0)?;
    let kern = RowKern::load(&dev)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut ok = true;
    let (mut calls, mut values) = (0, 0);
    let all: Vec<(&str, StepList, u32, u32)> = LISTS.iter().map(|&(name, list, one)| (name, list, one, 0)).chain(WIDE).collect();
    for (name, list, one, wide) in &all {
        let (mut apart, mut off, mut most, mut n) = (0, 0, 0, 0);
        for k in [1, 7, 32, 33, 100, 256, 1000, 1024, 1025, 2048, 2560, 4095, 4096, 8192] {
            for rows in [1, 2, 3, 4, 5, 8, 16, 17] {
                let r = call(&dev, &kern, &mut rng, list, (*one, *wide), rows, k)?;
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
    println!("{}: {calls} calls of {} lists, {values} values", if ok { "the row kernels: ok" } else { "the row kernels: FAIL" }, all.len());
    Ok(ok)
}
