//! `glyd-engine kcheck35`: Qwen3.5's kernels (kernels/qwen35.cu, delta.cu, held.cu) against the CPU reference (src/qwen35_ref.rs, and the plain formulas here) on random inputs of the 2026
//! models' head sizes. Each line says how far the GPU is from the CPU and the bound it must keep. What is exact on both sides is required equal (the residual sum, the convolution's
//! state, the values copied into the cache). A bf16 output both sides compute with the same roundings, in another order of a sum or with another `exp`, is bounded in places of
//! bf16 on every value. A bf16 output of a long sum (the delta rule, the attention) is bounded relative to the largest value, its places shown but not bounded: where such a sum
//! cancels, a small output is many places off while the difference stays small. The attention rounds its probabilities to bf16 for the values (as FlashAttention does), the fp64
//! CPU does not; a decode step's attention sums its keys in parts, so it is not the prompt kernel's bits. The fp32 states are bounded relative to their largest value. Exit status
//! 1 where a bound is not kept. The causal convolutions of the other layer kinds are held here too, cut into runs of rows (`conv_runs_cases`), the delta rule with a decay for each
//! key channel (`channels`), and several prompts of a pass in one launch (`prompts`). The gated attention is the attention kind's kernels (kernels/attn.cu) with the Qwen3.5 layout's parameters (`dynamic::qwen35::attention`).

use crate::dev::{Buf, Dev};
use crate::dynamic::attn::{AttnArgs, KernAttn, SPLITS};
use crate::ffi::{err, Result};
use crate::kern::prompts::Run;
use crate::kern::qwen35::Forms;
use crate::kern::{
    held_word, noted_bytes, scan_noted_bytes, GdnWs, Kern35, KernGlm, KernMamba2, KernShortConv, HELD, MAMBA2_HEAD, MAMBA2_STATE, SHORT_CONV_TAPS,
};
use crate::qwen35_ref::{bf16, conv_step, delta_step, gated_norm, l2norm, sigmoid, softplus};

mod channels;
mod prompts;

struct Rng(u64);

impl Rng {
    /// Uniform in [lo, hi).
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        lo + (hi - lo) * ((self.0 >> 40) as f32 / (1u64 << 24) as f32)
    }

    /// n bf16 values in [lo, hi), as f32.
    fn v(&mut self, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..n).map(|_| bf16(self.f(lo, hi))).collect()
    }
}

fn bits(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| (bf16(*x).to_bits() >> 16) as u16).collect()
}

fn floats(v: &[u16]) -> Vec<f32> {
    v.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect()
}

fn up(v: &[f32]) -> Result<Buf> {
    let b = Buf::new(v.len() * 2)?;
    b.write(0, &bits(v))?;
    Ok(b)
}

fn up32(v: &[f32]) -> Result<Buf> {
    let b = Buf::new(v.len() * 4)?;
    b.write(0, v)?;
    Ok(b)
}

fn down(b: &Buf, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0u16; n];
    b.read(0, &mut v)?;
    Ok(floats(&v))
}

fn down32(b: &Buf, n: usize) -> Result<Vec<f32>> {
    let mut v = vec![0f32; n];
    b.read(0, &mut v)?;
    Ok(v)
}

/// Places of bf16 between two bf16 values (as f32), and how many are equal.
fn ulps(a: &[f32], b: &[f32]) -> (u32, usize) {
    let key = |x: f32| {
        let u = (x.to_bits() >> 16) as i32;
        if u & 0x8000 != 0 {
            -(u & 0x7fff)
        } else {
            u
        }
    };
    let mut worst = 0u32;
    let mut same = 0usize;
    for (x, y) in a.iter().zip(b) {
        let d = (key(*x) - key(*y)).unsigned_abs();
        worst = worst.max(d);
        same += (d == 0) as usize;
    }
    (worst, same)
}

/// The largest difference relative to the largest value of `b`.
fn rel(a: &[f32], b: &[f32]) -> f64 {
    let scale = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-30) as f64;
    a.iter().zip(b).map(|(x, y)| (x - y).abs() as f64).fold(0.0, f64::max) / scale
}

/// The distance from the largest value of `b` to its neighbour in bf16, relative to it: from 1/256 (a value just below a power of two) to 1/128 (a power of two). Two sums a hair
/// apart that round to two neighbours differ by it.
fn place(b: &[f32]) -> f64 {
    let m = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(f32::MIN_POSITIVE) as f64;
    m.log2().floor().exp2() / 128.0 / m
}

/// Where a state [heads, 128, 128] differs by more than `past` of its largest value: how many values, in how many (head, row) and (head, column) pairs.
fn spots(a: &[f32], b: &[f32], past: f64) -> (usize, usize, usize) {
    let m = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(f32::MIN_POSITIVE) as f64;
    let at: Vec<usize> = a.iter().zip(b).enumerate().filter(|(_, (x, y))| ((*x - *y).abs() as f64) > past * m).map(|(i, _)| i).collect();
    let of = |f: fn(usize) -> usize| at.iter().map(|&i| f(i)).collect::<std::collections::BTreeSet<_>>().len();
    (at.len(), of(|i| i / 128), of(|i| i / (128 * 128) * 128 + i % 128))
}

/// The bound of a state a chunked kernel leaves, against the CPU's: a key's normed value that lies between two bf16 numbers may be rounded to the one here and to the other there
/// (their norms differ in the last bit of fp32), which moves a line of the state by a place of that key (at most 2^-10 for a value under 1/4) times the value it is stored with.
const KEY_PLACE: f64 = 1.0 / 1024.0;

struct Tally {
    failed: Vec<String>,
}

impl Tally {
    fn keep(&mut self, ok: bool, name: &str) -> &'static str {
        if !ok {
            self.failed.push(name.to_string());
        }
        if ok {
            "ok  "
        } else {
            "FAIL"
        }
    }

    /// Every value within `bound` places of bf16.
    fn ulp(&mut self, name: &str, gpu: &[f32], cpu: &[f32], bound: u32) {
        let (w, same) = ulps(gpu, cpu);
        let v = self.keep(w <= bound && gpu.iter().all(|x| x.is_finite()), name);
        println!(
            "{v} {name}: {} values, {same} equal ({:.2}%), at most {w} bf16 places apart (bound {bound})",
            gpu.len(),
            100.0 * same as f64 / gpu.len().max(1) as f64
        );
    }

    /// The largest difference within `bound` of the largest value; for bf16 outputs (`bf16_out`) the places are shown too, not bounded.
    fn rel(&mut self, name: &str, gpu: &[f32], cpu: &[f32], bound: f64, bf16_out: bool) {
        let r = rel(gpu, cpu);
        let v = self.keep(r <= bound && gpu.iter().all(|x| x.is_finite()), name);
        let places = if bf16_out {
            let (w, same) = ulps(gpu, cpu);
            format!(", {same} equal ({:.2}%), at most {w} bf16 places apart (not bounded)", 100.0 * same as f64 / gpu.len().max(1) as f64)
        } else {
            String::new()
        };
        println!("{v} {name}: {} values, largest difference {r:.2e} of the largest value (bound {bound:.1e}){places}", gpu.len());
    }

    /// What was found, in words, and whether it is as it has to be.
    fn say(&mut self, name: &str, ok: bool) {
        let v = self.keep(ok, name);
        println!("{v} {name}");
    }

    fn exact(&mut self, name: &str, gpu: &[f32], cpu: &[f32]) {
        let ok = gpu.len() == cpu.len() && gpu.iter().zip(cpu).all(|(a, b)| a.to_bits() == b.to_bits());
        let v = self.keep(ok, name);
        println!("{v} {name}: {} values, {}", gpu.len(), if ok { "bit for bit" } else { "NOT bit for bit" });
    }
}

/// The causal convolutions of every layer kind that has one (kernels/causal_conv.h), whose passes are cut into runs of rows: a sequence's passes against the same tokens a row a
/// launch, which has no runs. Every row's outputs and the state after, bit for bit; 1,000 channels (the last block's are not all there), the gated one at the least and the most
/// taps and between.
fn conv_runs_cases(t: &mut Tally, k: &Kern35, dev: &Dev, r: &mut Rng) -> Result<()> {
    const C: usize = 1000;
    let passes = [5usize, 2043, 1, 17, 600];
    let rows: usize = passes.iter().sum();
    let (short, glm, mamba, s) = (KernShortConv::load(dev)?, KernGlm::load(dev)?, KernMamba2::load(dev)?, dev.stream);
    let (x, bias, xs) = (up(&r.v(rows * (3 * C + 8), -3.0, 3.0))?, up(&r.v(C, -0.5, 0.5))?, (3 * C + 8) as i32);
    let (norm, gated) = (up(&r.v(rows * C, -3.0, 3.0))?, up(&r.v(rows * C, -3.0, 3.0))?);
    let c = C as i32;
    let mut case = |name: &str, taps: usize, wide: bool, conv: &dyn Fn(u64, u64, u64, u64, i32) -> Result<()>| -> Result<()> {
        let w = r.v(C * taps, -0.6, 0.6);
        let w = if wide { up32(&w)? } else { up(&w)? };
        // (the gated convolution's state is fp32, the others' bf16: random values of either)
        let st0 = r.v(C * taps, -3.0, 3.0);
        let run = |lens: &mut dyn Iterator<Item = usize>| -> Result<(Vec<f32>, Vec<f32>)> {
            let (st, y, mut at) = (up32(&st0)?, Buf::zeroed(rows * C * 2)?, 0);
            for n in lens {
                conv(x.ptr + (at * xs as usize * 2) as u64, w.ptr, st.ptr, y.ptr + (at * C * 2) as u64, n as i32)?;
                at += n;
            }
            dev.sync()?;
            Ok((down(&y, rows * C)?, down32(&st, C * taps)?))
        };
        let (y, st) = run(&mut passes.iter().copied())?;
        let (want, want_st) = run(&mut std::iter::repeat_n(1, rows))?;
        t.exact(&format!("{name}: passes of {passes:?} rows against a row a launch"), &y, &want);
        t.exact(&format!("{name}: the state after"), &st, &want_st);
        // (a prompt's pass timed, the median of 5 times 40 launches: what a class of GPU joins the table by, `causal_conv::across_rows`)
        let (st, y) = (up32(&st0)?, Buf::zeroed(rows * C * 2)?);
        let mut us = Vec::new();
        for _ in 0..5 {
            dev.sync()?;
            let t0 = std::time::Instant::now();
            for _ in 0..40 {
                conv(x.ptr, w.ptr, st.ptr, y.ptr, 2048)?;
            }
            dev.sync()?;
            us.push(t0.elapsed().as_secs_f64() * 1e6 / 40.0);
        }
        us.sort_by(f64::total_cmp);
        let (runs, _) = crate::kern::causal_conv::conv_runs(2048, taps as i32);
        println!("time {name}: {:.1} us a pass of 2,048 rows of {C} channels, in {runs} run{}", us[2], if runs == 1 { "" } else { "s" });
        Ok(())
    };
    // SAFETY (each): live buffers of `case`'s, of the sizes the kernels read and write; the stream orders the launches and is synchronized before they are read.
    for taps in [1usize, 3, 7, SHORT_CONV_TAPS] {
        case(&format!("gated short convolution, {taps} taps"), taps, false, &|x, w, st, y, n| unsafe { short.conv(s, x, xs, w, st, y, n, c, taps as i32) })?;
    }
    case("convolution and SiLU", 4, false, &|x, w, st, y, n| unsafe { k.conv(s, x, xs, w, st, y, n, c) })?;
    case("convolution and SiLU, fp32 weights", 4, true, &|x, w, st, y, n| unsafe { glm.conv(s, x, xs, w, true, st, y, n, c) })?;
    case("Mamba-2's convolution", 4, false, &|x, w, st, y, n| unsafe { mamba.conv(s, x, xs, w, bias.ptr, st, y, n, c) })?;
    // (the n-gram embedding's: 4 taps 3 rows apart, so 9 rows of history, its sum with a gated value added into the output. A row alone goes by the decode step's kernel, one of its own, whose
    // table of states is a sequence's one address: what the passes are held to is not the kernel they run)
    let (qx, taps, tables) = (crate::kern::qwen4x::KernQx::load(dev)?, (4usize, 3usize), std::cell::RefCell::new(std::collections::HashMap::<u64, Buf>::new()));
    case("n-gram embedding's convolution, 4 taps 3 apart", (taps.0 - 1) * taps.1 + 1, false, &|at, w, st, y, n| {
        let at = (at - x.ptr) / (xs as u64) * C as u64;
        let (gvn, gv) = (norm.ptr + at, gated.ptr + at);
        if n > 1 {
            return unsafe { qx.ple_conv(s, gvn, gv, w, st, y, n as usize, C, taps) };
        }
        let mut tables = tables.borrow_mut();
        if let std::collections::hash_map::Entry::Vacant(e) = tables.entry(st) {
            e.insert(Buf::new(8)?).write(0, &[st])?;
        }
        unsafe { qx.ple_conv_rows(s, gvn, gv, w, (tables[&st].ptr, 1), y, 1, C, taps) }
    })
}

/// The gated delta rule's inputs for `n` tokens of `nk` key heads and `nv` value heads (128 dims each): the convolution's outputs [n, C], b and a [n, 2 nv], A_log, dt_bias.
struct Delta {
    n: usize,
    nk: usize,
    nv: usize,
    xc: Vec<f32>,
    ba: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    s0: Vec<f32>,
}

/// Which of the gated delta rule's kernels run: a token after another, the chunks in one pass, the chunks in two, and those two by the kernels of a form.
#[derive(Clone, Copy)]
enum By {
    Token,
    OnePass,
    TwoPass,
    Form(Forms),
}

impl Delta {
    fn new(r: &mut Rng, n: usize, nk: usize, nv: usize) -> Delta {
        let c = 2 * nk * 128 + nv * 128;
        Delta {
            n,
            nk,
            nv,
            xc: r.v(n * c, -1.0, 1.0),
            ba: r.v(n * 2 * nv, -3.0, 3.0),
            a_log: (0..nv).map(|_| r.f(-1.0, 1.0)).collect(),
            dt_bias: r.v(nv, -1.0, 1.0),
            s0: (0..nv * 128 * 128).map(|_| r.f(-0.1, 0.1)).collect(),
        }
    }

    fn c(&self) -> usize {
        2 * self.nk * 128 + self.nv * 128
    }

    /// The CPU's outputs [n, nv 128] (bf16) and final state, token by token (`round_qk`: the normed queries and keys rounded to bf16 first, as the chunked kernel keeps them).
    fn cpu(&self, round_qk: bool) -> (Vec<f32>, Vec<f32>) {
        let (c, kd, r) = (self.c(), self.nk * 128, self.nv / self.nk);
        let mut s = self.s0.clone();
        let mut out = vec![0f32; self.n * self.nv * 128];
        let scale = 1.0 / (128f32).sqrt();
        for t in 0..self.n {
            let x = &self.xc[t * c..(t + 1) * c];
            for h in 0..self.nv {
                let kh = h / r;
                let mut q = x[kh * 128..(kh + 1) * 128].to_vec();
                let mut k = x[kd + kh * 128..kd + (kh + 1) * 128].to_vec();
                l2norm(&mut q);
                l2norm(&mut k);
                if round_qk {
                    q.iter_mut().for_each(|e| *e = bf16(*e));
                    k.iter_mut().for_each(|e| *e = bf16(*e));
                }
                q.iter_mut().for_each(|e| *e *= scale);
                let v = &x[2 * kd + h * 128..2 * kd + (h + 1) * 128];
                let beta = sigmoid(self.ba[t * 2 * self.nv + h]);
                let g = -self.a_log[h].exp() * softplus(self.ba[t * 2 * self.nv + self.nv + h] + self.dt_bias[h]);
                let o = delta_step(&mut s[h * 128 * 128..(h + 1) * 128 * 128], &q, &k, v, g, beta);
                for (j, x) in o.into_iter().enumerate() {
                    out[(t * self.nv + h) * 128 + j] = bf16(x);
                }
            }
        }
        (out, s)
    }

    /// The GPU's outputs and final state, by the recurrent kernel or the chunked one.
    fn gpu(&self, k: &Kern35, dev: &Dev, chunked: bool) -> Result<(Vec<f32>, Vec<f32>)> {
        self.gpu_by(k, dev, if chunked { By::OnePass } else { By::Token }).map(|(o, s, _)| (o, s))
    }

    /// `gpu` by one of the rule's kernels, and the milliseconds they took (the least of three runs from the same state).
    fn gpu_by(&self, k: &Kern35, dev: &Dev, by: By) -> Result<(Vec<f32>, Vec<f32>, f64)> {
        let (xc, ba, al, dt) = (up(&self.xc)?, up(&self.ba)?, up32(&self.a_log)?, up(&self.dt_bias)?);
        let core = Buf::zeroed(self.n * self.nv * 128 * 2)?;
        let ws = matches!(by, By::TwoPass | By::Form(_)).then(|| GdnWs::sized(self.nk, self.nv, self.n)).transpose()?;
        let (c, sba, n, nk, nv) = (self.c() as i32, 2 * self.nv as i32, self.n as i32, self.nk as i32, self.nv as i32);
        let (mut least, mut end) = (f64::MAX, None);
        for _ in 0..3 {
            let st = up32(&self.s0)?;
            dev.sync()?;
            let t = std::time::Instant::now();
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            unsafe {
                match by {
                    By::Token => k.delta(dev.stream, false, xc.ptr, c, ba.ptr, sba, al.ptr, dt.ptr, st.ptr, core.ptr, n, nk, nv)?,
                    By::Form(form) => {
                        let (ws, whole) = (ws.as_ref().expect("made above"), Run { row: 0, rows: self.n, state: st.ptr });
                        k.delta_prompts_by(form, dev.stream, ws, (xc.ptr, c), (ba.ptr, sba), (al.ptr, dt.ptr), core.ptr, &[whole], (nk, nv))?
                    }
                    _ => k.delta_prompt(dev.stream, ws.as_ref(), xc.ptr, c, ba.ptr, sba, al.ptr, dt.ptr, st.ptr, core.ptr, n, nk, nv)?,
                }
            };
            dev.sync()?;
            least = least.min(1e3 * t.elapsed().as_secs_f64());
            end = Some(st);
        }
        let st = end.map_or_else(|| Ok(Vec::new()), |st| down32(&st, self.s0.len()))?;
        Ok((down(&core, self.n * self.nv * 128)?, st, least))
    }
}

/// The Qwen3.5 layout's attention arguments for n rows of nq query heads over nk key-value heads (heads of 256, the rotary on 2 `half` dims), the pointers null.
fn args35(n: usize, nq: usize, nk: usize, half: usize, eps: f32) -> AttnArgs {
    crate::dynamic::qwen35::attention(256, nq, nk, 2 * half, (0, 0), 0).args(n, eps)
}

/// Head-256 attention of `n` rows at positions p0 .. over random keys (nq query heads over nk key-value heads), times sigmoid(gate), against a plain fp64 softmax: the prompt's
/// kernels (on the tensor cores, and a warp a head), and each row as a decode step of its own (the keys in SPLITS parts, then combined).
#[allow(clippy::too_many_arguments)]
fn attn_case(t: &mut Tally, k: &KernAttn, lib: &crate::ffi::Lib, dev: &Dev, r: &mut Rng, p0: usize, n: usize, nq: usize, nk: usize, what: &str) -> Result<()> {
    let stride = nq * 512 + 2 * nk * 256;
    let (keys, vals) = (r.v((p0 + n) * nk * 256, -2.0, 2.0), r.v((p0 + n) * nk * 256, -2.0, 2.0));
    let q = r.v(n * nq * 256, -2.0, 2.0);
    let gate = r.v(n * stride, -4.0, 4.0);
    let pos: Vec<i32> = (0..n).map(|i| (p0 + i) as i32).collect();
    let g = nq / nk;
    let mut want = vec![0f32; n * nq * 256];
    for i in 0..n {
        for h in 0..nq {
            let kvh = h / g;
            let qr = &q[(i * nq + h) * 256..][..256];
            let sc: Vec<f64> =
                (0..=p0 + i).map(|j| qr.iter().zip(&keys[(j * nk + kvh) * 256..][..256]).map(|(a, b)| (*a as f64) * (*b as f64)).sum::<f64>() / 16.0).collect();
            let m = sc.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = e.iter().sum();
            for d in 0..256 {
                let o: f64 = e.iter().enumerate().map(|(j, p)| p * vals[(j * nk + kvh) * 256 + d] as f64).sum::<f64>() / l;
                let gt = gate[i * stride + h * 512 + 256 + d];
                want[(i * nq + h) * 256 + d] = bf16(bf16(o as f32) * sigmoid(gt));
            }
        }
    }
    let (qb, gb, kb, vb, pb) = (up(&q)?, up(&gate)?, up(&keys)?, up(&vals)?, Buf::new(4 * n)?);
    pb.write(0, &pos)?;
    let outs = [Buf::zeroed(want.len() * 2)?, Buf::zeroed(want.len() * 2)?, Buf::zeroed(want.len() * 2)?];
    let part = Buf::zeroed(n * nq * SPLITS * 258 * 4)?;
    let mut a = args35(n, nq, nk, 32, 1e-6);
    (a.qo, a.kc, a.vc, a.cap, a.kpos, a.gate, a.part) = (qb.ptr, kb.ptr, vb.ptr, (p0 + n) as i32, pb.ptr, gb.ptr + 512, part.ptr);
    // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
    unsafe {
        k.prompt(lib, dev.stream, &AttnArgs { out: outs[0].ptr, ..a }, p0, crate::dynamic::attn::PromptSums::Any)?;
        k.rows(dev.stream, &AttnArgs { out: outs[1].ptr, ..a })?;
        k.decode(dev.stream, &AttnArgs { out: outs[2].ptr, ..a })?;
    }
    dev.sync()?;
    for (o, how) in outs.iter().zip([
        "a prompt's rows on the tensor cores (the GPU library's kernel)".to_string(),
        "a prompt's rows, a warp a head".to_string(),
        format!("each row a decode step (the keys in {SPLITS} parts, combined: not the prompt kernels' bits)"),
    ]) {
        t.rel(&format!("attention {what}: {how}, times sigmoid(gate), against the CPU"), &down(o, want.len())?, &want, 1e-2, true);
    }
    Ok(())
}

/// The second forms of the two passes' kernels (kernels/delta.cu) against the first ones, bit for bit, and the times of each. GLYD_ENGINE_GDN_AHEAD=swapped plants a mistake, the queries and keys
/// taken for one another, which every line has to say FAIL of.
fn forms_case(t: &mut Tally, k: &Kern35, dev: &Dev, d: &Delta, what: &str) -> Result<()> {
    let (want, want_s, first) = d.gpu_by(k, dev, By::Form(Forms::First))?;
    for (form, how) in [(Forms::Tri, "the triangular preparation"), (Forms::Ahead, "the triangular preparation and the loads a chunk ahead")] {
        let said = format!("gated delta rule {what}, {} tokens in two passes with {how}", d.n);
        if !k.has(form) {
            println!("not checked: {said} (no such shared memory a block on this GPU)");
            continue;
        }
        let (got, got_s, ms) = d.gpu_by(k, dev, By::Form(form))?;
        t.exact(&format!("{said} ({ms:.3} ms) against without ({first:.3} ms): outputs"), &got, &want);
        t.exact(&format!("{said} against without: the state after"), &got_s, &want_s);
    }
    Ok(())
}

/// The gated delta rule of nk key heads and nv value heads: 150 tokens token by token and in chunks of 64 against the CPU, the chunks against token by token, one decode step.
fn delta_case(t: &mut Tally, k: &Kern35, dev: &Dev, r: &mut Rng, nk: usize, nv: usize, what: &str) -> Result<()> {
    let d = Delta::new(r, 150, nk, nv);
    let (want, want_s) = d.cpu(false);
    let (got, got_s) = d.gpu(k, dev, false)?;
    t.rel(&format!("gated delta rule {what}, token by token: outputs (150 tokens)"), &got, &want, place(&want), true);
    t.rel(&format!("gated delta rule {what}, token by token: the state after"), &got_s, &want_s, 1e-4, false);
    // (a GPU whose blocks have 64 KiB runs the chunks token by token: the kernel for chunks takes more)
    let chunks = !crate::dev::smem64();
    let (want_r, want_rs) = d.cpu(chunks);
    let (got_c, got_cs) = d.gpu(k, dev, true)?;
    let of = if chunks { "in chunks of 64 (normed q, k in bf16)" } else { "asked in chunks of 64, run token by token (64 KiB of shared memory a block)" };
    t.rel(&format!("gated delta rule {what} {of}: outputs (150 tokens: two chunks and 22)"), &got_c, &want_r, place(&want_r), true);
    t.rel(&format!("gated delta rule {what} in chunks: the state after"), &got_cs, &want_rs, KEY_PLACE, false);
    t.rel(&format!("gated delta rule {what}: chunks against token by token (q, k in fp32), outputs"), &got_c, &got, 2e-2, true);
    if chunks {
        let (got_2, got_2s, _) = d.gpu_by(k, dev, By::TwoPass)?;
        t.rel(&format!("gated delta rule {what} in chunks, two passes: outputs (150 tokens: two chunks and 22)"), &got_2, &want_r, place(&want_r), true);
        t.rel(&format!("gated delta rule {what} in chunks, two passes: the state after"), &got_2s, &want_rs, KEY_PLACE, false);
        for (how, s) in [("one pass", &got_cs), ("two passes", &got_2s)] {
            let (n, rows, cols) = spots(s, &want_rs, 1e-4);
            println!("     {what}, {how}: {n} values of the state past 1e-4 of the largest, in {rows} rows and {cols} columns of its heads");
        }
        forms_case(t, k, dev, &d, what)?;
        for n in [65, 256, 1024, 2048] {
            let long = Delta::new(r, n, nk, nv);
            let ((o1, s1, ms1), (o2, s2, ms2)) = (long.gpu_by(k, dev, By::OnePass)?, long.gpu_by(k, dev, By::TwoPass)?);
            t.rel(&format!("gated delta rule {what}, {n} tokens: two passes ({ms2:.3} ms) against one ({ms1:.3} ms), outputs"), &o2, &o1, place(&o1), true);
            t.rel(&format!("gated delta rule {what}, {n} tokens: two passes against one, the state after"), &s2, &s1, 1e-4, false);
            forms_case(t, k, dev, &long, what)?;
        }
    }
    let one = Delta::new(r, 1, nk, nv);
    let (w1, ws1) = one.cpu(false);
    let (g1, gs1) = one.gpu(k, dev, false)?;
    t.rel(&format!("gated delta rule {what}, a decode step: outputs"), &g1, &w1, place(&w1), true);
    t.rel(&format!("gated delta rule {what}, a decode step: the state after"), &gs1, &ws1, 1e-5, false);
    Ok(())
}

/// The most new rows of a sequence in a step of the checks below (its own and seven guesses, as a server's: src/sched.rs), and the rows of a ring: those, and the most run again.
const NEW: usize = 8;
const RING: usize = HELD + NEW;

/// A kind of layer whose two states, its convolution's and its recurrence's, are written now and then: the gated delta rule of `nk` key heads and `nv` value heads, the selective scan of `nh`
/// heads in `ng` groups.
#[derive(Clone, Copy)]
enum HeldKind {
    Delta { nk: usize, nv: usize },
    Scan { nh: usize, ng: usize },
}

impl HeldKind {
    fn say(&self) -> String {
        match *self {
            HeldKind::Delta { nk, nv } => format!("gated delta rule ({nk} key heads, {nv} value heads)"),
            HeldKind::Scan { nh, ng } => format!("selective scan ({nh} heads in {ng} groups)"),
        }
    }

    /// A row's values: the convolution's, the recurrence's other inputs (the gates, or dt), and its outputs.
    fn widths(&self) -> (usize, usize, usize) {
        match *self {
            HeldKind::Delta { nk, nv } => ((2 * nk + nv) * 128, 2 * nv, nv * 128),
            HeldKind::Scan { nh, ng } => (nh * MAMBA2_HEAD + 2 * ng * MAMBA2_STATE, nh, nh * MAMBA2_HEAD),
        }
    }

    /// The bytes of the two states, and of a row's notes for each.
    fn bytes(&self) -> ([usize; 2], [usize; 2]) {
        let c = self.widths().0;
        let (state, note) = match *self {
            HeldKind::Delta { nk, nv } => (4 * nv * 128 * 128, noted_bytes(nk, nv)),
            HeldKind::Scan { nh, ng } => (4 * nh * MAMBA2_HEAD * MAMBA2_STATE, scan_noted_bytes(nh, ng)),
        };
        ([3 * c * 2, state], [2 * c, note])
    }
}

/// Such a layer with its kernels and its random parameters: the convolution's taps and biases, and the recurrence's log A, dt's bias and D.
struct HeldLayer<'a> {
    kind: HeldKind,
    k: &'a Kern35,
    m: &'a KernMamba2,
    s: crate::ffi::Stream,
    w: Buf,
    bias: Buf,
    a_log: Buf,
    dt: Buf,
    d: Buf,
}

impl<'a> HeldLayer<'a> {
    fn new(kind: HeldKind, (k, m): (&'a Kern35, &'a KernMamba2), dev: &Dev, r: &mut Rng) -> Result<HeldLayer<'a>> {
        let (c, heads) = (kind.widths().0, if let HeldKind::Delta { nv, .. } = kind { nv } else { kind.widths().1 });
        let a_log = r.v(heads, -1.0, 1.0);
        // (the delta rule's is fp32)
        let a_log = if let HeldKind::Delta { .. } = kind { up32(&a_log)? } else { up(&a_log)? };
        let (dt, w, bias, d) = (up(&r.v(heads, -1.0, 1.0))?, up(&r.v(c * 4, -0.6, 0.6))?, up(&r.v(c, -0.3, 0.3))?, up(&r.v(heads, -1.0, 1.0))?);
        Ok(HeldLayer { kind, k, m, s: dev.stream, w, bias, a_log, dt, d })
    }

    /// The convolution of `rows` rows at `x`, their states written after each (`sts`, a table `ss` entries a row).
    ///
    /// # Safety
    /// Live buffers of the sizes the kernels read and write.
    unsafe fn conv_each(&self, x: u64, (sts, ss): (u64, i32), y: u64, rows: u32) -> Result<()> {
        let c = self.kind.widths().0 as i32;
        match self.kind {
            HeldKind::Delta { .. } => self.k.conv_rows(self.s, x, c, self.w.ptr, sts, ss, y, rows, c),
            HeldKind::Scan { .. } => self.m.conv_rows(self.s, x, c, self.w.ptr, self.bias.ptr, sts, ss, y, rows, c),
        }
    }

    /// The recurrence of `rows` rows, the convolution's at `xc` and the other inputs at `b`, their states written after each.
    ///
    /// # Safety
    /// As `conv_each`.
    unsafe fn each(&self, (xc, b): (u64, u64), (sts, ss): (u64, i32), y: u64, rows: u32) -> Result<()> {
        let (c, sb) = (self.kind.widths().0 as i32, self.kind.widths().1 as i32);
        let (al, dt) = (self.a_log.ptr, self.dt.ptr);
        match self.kind {
            HeldKind::Delta { nk, nv } => self.k.delta_rows(self.s, xc, c, b, sb, al, dt, sts, ss, y, rows, nk as i32, nv as i32),
            HeldKind::Scan { nh, ng } => self.m.ssm_rows(self.s, xc, c, b, sb, dt, al, self.d.ptr, sts, ss, y, rows, nh as i32, ng as i32, 0.0),
        }
    }

    /// `conv_each` with the states written now and then, by the table of states, rings and words.
    ///
    /// # Safety
    /// As `conv_each`.
    unsafe fn conv_held(&self, x: u64, table: (u64, i32, i32), y: u64, rows: u32) -> Result<()> {
        let c = self.kind.widths().0 as i32;
        match self.kind {
            HeldKind::Delta { .. } => self.k.conv_held(self.s, x, c, self.w.ptr, table, y, rows, c),
            HeldKind::Scan { .. } => self.m.conv_held(self.s, x, c, (self.w.ptr, self.bias.ptr), table, y, rows, c),
        }
    }

    /// `each` with the states written now and then.
    ///
    /// # Safety
    /// As `conv_each`.
    unsafe fn held(&self, (xc, b): (u64, u64), table: (u64, i32, i32), y: u64, rows: u32) -> Result<()> {
        let (x, b) = ((xc, self.kind.widths().0 as i32), (b, self.kind.widths().1 as i32));
        let (al, dt) = (self.a_log.ptr, self.dt.ptr);
        match self.kind {
            HeldKind::Delta { nk, nv } => self.k.delta_held(self.s, x, b, al, dt, table, y, rows, nk as i32, nv as i32),
            HeldKind::Scan { nh, ng } => self.m.ssm_held(self.s, x, b, (dt, al, self.d.ptr), table, y, rows, (nh as i32, ng as i32), 0.0),
        }
    }

    /// Both states after the held rows `word` names, from those at `st` and the rings at `notes`, written to `to`.
    ///
    /// # Safety
    /// As `conv_each`.
    unsafe fn states(&self, st: [u64; 2], notes: [u64; 2], word: u64, to: [u64; 2]) -> Result<()> {
        self.k.inputs_held_state(self.s, st[0], notes[0], word, to[0], self.kind.widths().0, 3)?;
        match self.kind {
            HeldKind::Delta { nk, nv } => self.k.delta_held_state(self.s, st[1], notes[1], word, to[1], nk as i32, nv as i32),
            HeldKind::Scan { nh, ng } => self.m.scan_held_state(self.s, st[1], notes[1], word, to[1], nh as i32, ng as i32),
        }
    }
}

/// What `held_bits` ran and found.
#[derive(Default)]
struct HeldRun {
    /// The rows run, those run again from their notes, the states written in a step, and those made from held rows for a copy.
    rows: usize,
    again: usize,
    wrote: usize,
    copies: usize,
    /// The values that differ, of the outputs and of the states.
    differ: usize,
}

/// A layer's convolution and recurrence with states written now and then (`HeldLayer::held`) against states written after every row (`HeldLayer::each`), bit for bit, on random rows: `users` sequences over `steps` steps, each step 1 to 8 rows of each (its own token, then guesses), of which 1 to all are kept; the states written after the sequence's own token,
/// after its held rows, after all but the last of them or not at all, by chance, another for each sequence. Now and then a sequence's states after its held rows are written to a copy too.
/// `skip`: a planted mistake, the oldest held row left out.
fn held_bits(l: &HeldLayer, dev: &Dev, r: &mut Rng, users: usize, steps: usize, skip: bool) -> Result<HeldRun> {
    // (a sequence: a place of its two states after each of a step's rows and one more, the place they are in; the states written now and then, their rings, the first held row and how many)
    struct Seq {
        places: Vec<[Buf; 2]>,
        at: usize,
        states: [Buf; 2],
        rings: [Buf; 2],
        first: usize,
        held: usize,
    }
    let ((c, b, out), (sizes, notes)) = (l.kind.widths(), l.kind.bytes());
    let mut pick = |n: usize| (r.f(0.0, n as f32) as usize).min(n - 1);
    let mut start = Rng(0x2026_1224_0035_0002);
    let two = |n: [usize; 2]| -> Result<[Buf; 2]> { Ok([Buf::zeroed(n[0])?, Buf::zeroed(n[1])?]) };
    let mut seqs = (0..users)
        .map(|_| {
            let (s0, s1): (Vec<f32>, Vec<f32>) = (start.v(3 * c, -3.0, 3.0), (0..sizes[1] / 4).map(|_| start.f(-0.1, 0.1)).collect());
            let mut places = vec![[up(&s0)?, up32(&s1)?]];
            for _ in 0..NEW {
                places.push(two(sizes)?);
            }
            Ok(Seq { places, at: 0, states: [up(&s0)?, up32(&s1)?], rings: two(notes.map(|b| b * RING))?, first: 0, held: 0 })
        })
        .collect::<Result<Vec<_>>>()?;
    let copy = two(sizes)?;
    let read = |b: &Buf, bytes: usize| -> Result<Vec<u16>> {
        let mut v = vec![0u16; bytes / 2];
        b.read(0, &mut v)?;
        Ok(v)
    };
    let differ = |a: &Buf, b: &Buf, bytes: usize| -> Result<usize> { Ok(read(a, bytes)?.iter().zip(&read(b, bytes)?).filter(|(x, y)| x != y).count()) };
    let at = |b: &[Buf; 2]| [b[0].ptr, b[1].ptr];
    let mut n = HeldRun::default();
    for step in 0..steps {
        let (mut sts, mut words) = (Vec::<u64>::new(), Vec::<u64>::new());
        // (each sequence's rows, the rows after which its states are written, the places its rows' states are left in)
        let mut did = Vec::new();
        for (i, q) in seqs.iter_mut().enumerate() {
            // (a row of padding in some steps, as a graph wider than its rows has)
            if (step + i) % 5 == 4 {
                sts.extend([0; 4]);
                words.extend([0; 5]);
            }
            let rows = 1 + pick(NEW);
            // (no more rows held after it than a step runs again)
            let mut keeps = vec![q.held + 1, q.held, q.held.saturating_sub(1), 0];
            keeps.retain(|k| q.held + rows - k <= HELD);
            let keep = keeps[pick(keeps.len())];
            let free: Vec<usize> = (0..=NEW).filter(|p| *p != q.at).collect();
            let mut from = q.at;
            for t in 0..rows {
                let (a, b) = (&q.places[from], &q.places[free[t]]);
                sts.extend([a[0].ptr, a[1].ptr, b[0].ptr, b[1].ptr]);
                from = free[t];
                let lost = (skip && q.held > 0) as usize;
                let word = if t == 0 { held_word((q.first + lost) % RING, q.held - lost, rows, keep.saturating_sub(lost), RING) } else { 0 };
                words.extend([q.states[0].ptr, q.states[1].ptr, q.rings[0].ptr, q.rings[1].ptr, word]);
            }
            // (its states after its held rows, in a copy)
            if q.held > 0 && pick(3) == 0 {
                let word = held_word(q.first, q.held, 0, q.held, RING);
                // SAFETY: the sequence's states and rings, and the copy's buffers, of the sizes the kernels read and write; read after a synchronize.
                unsafe { l.states(at(&q.states), at(&q.rings), word, at(&copy))? };
                dev.sync()?;
                n.copies += 1;
                n.differ += differ(&copy[0], &q.places[q.at][0], sizes[0])? + differ(&copy[1], &q.places[q.at][1], sizes[1])?;
            }
            did.push((rows, keep, free));
        }
        let rows = sts.len() / 4;
        let (x, ba) = (up(&start.v(rows * c, -3.0, 3.0))?, up(&start.v(rows * b, -3.0, 3.0))?);
        let (places, table) = (Buf::new(8 * sts.len())?, Buf::new(8 * words.len())?);
        places.write(0, &sts)?;
        table.write(0, &words)?;
        let (want, got) = (two([rows * c * 2, rows * out * 2])?, two([rows * c * 2, rows * out * 2])?);
        let ru = rows as u32;
        // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
        unsafe {
            l.conv_each(x.ptr, (places.ptr, 4), want[0].ptr, ru)?;
            l.each((want[0].ptr, ba.ptr), (places.ptr + 8, 4), want[1].ptr, ru)?;
            l.conv_held(x.ptr, (table.ptr, 0, 2), got[0].ptr, ru)?;
            l.held((got[0].ptr, ba.ptr), (table.ptr, 1, 2), got[1].ptr, ru)?;
        }
        dev.sync()?;
        n.differ += differ(&want[0], &got[0], rows * c * 2)? + differ(&want[1], &got[1], rows * out * 2)?;
        for (q, (rows, keep, free)) in seqs.iter_mut().zip(did) {
            let kept = 1 + pick(rows);
            n.rows += rows;
            n.again += q.held;
            if keep > 0 {
                let of = &q.places[if keep == q.held { q.at } else { free[0] }];
                // (written after fewer than its held rows: no place has those states any more; the steps after go on from them)
                if keep >= q.held {
                    n.wrote += 1;
                    n.differ += differ(&of[0], &q.states[0], sizes[0])? + differ(&of[1], &q.states[1], sizes[1])?;
                }
            }
            q.at = free[kept - 1];
            q.first = (q.first + keep) % RING;
            q.held = q.held + kept - keep;
        }
    }
    Ok(n)
}

/// `held_bits` of a kind of layer, and with its planted mistake, which it has to see.
fn held_case(t: &mut Tally, k: (&Kern35, &KernMamba2), dev: &Dev, r: &mut Rng, kind: HeldKind) -> Result<()> {
    let l = HeldLayer::new(kind, k, dev, r)?;
    let n = held_bits(&l, dev, r, 5, 60, false)?;
    let tried = n.again > 0 && n.wrote > 0 && n.copies > 0;
    let what = format!(
        "convolution and {}, states written now and then: {} rows, {} run again, {} states written, {} made for a copy: {} values not those of states written after every row",
        kind.say(),
        n.rows,
        n.again,
        n.wrote,
        n.copies,
        n.differ
    );
    t.say(&what, tried && n.differ == 0);
    let n = held_bits(&l, dev, r, 5, 12, true)?;
    t.say(&format!("the same with the oldest held row left out, a planted mistake: {} values differ", n.differ), n.differ > 0);
    Ok(())
}

/// The selective scan's states written now and then (`held_case`), at a small model's heads and at large ones' (`scancheck`).
pub(crate) fn held_scans(dev: &Dev) -> Result<()> {
    let (k, m) = (Kern35::load(dev)?, KernMamba2::load(dev)?);
    let mut t = Tally { failed: Vec::new() };
    let mut r = Rng(0x2026_1225_0035_0001);
    // (the heads of a group are whole ones: a model of others is refused as it is read, `runtime::describe`)
    for (nh, ng) in [(64, 8), (3, 1), (128, 8), (24, 4)] {
        held_case(&mut t, (&k, &m), dev, &mut r, HeldKind::Scan { nh, ng })?;
    }
    match t.failed.is_empty() {
        true => Ok(()),
        false => err("a scan with states written now and then: not the same bits"),
    }
}

/// `glyd-engine deltabench [--users 1,4,8,16] [--heads 16x48 | --scan 64x8] [--layers 48] [--mb 604] [--rounds 5] [--no-check]`: a decode step's gated delta rule (or its selective scan, of so many
/// heads in so many groups) over `--layers` layers, the state written after every row (guesses each to a place of its own) against states written now and then, the rows since run again from their notes. The bits first. Then the times, ms a step: graphs of as many calls
/// as make `--mb` megabytes of states (each call its own, so that they come from the card's memory), the ways in turn, the median of `--rounds`.
pub fn time_held(a: &crate::args::Args) -> Result<()> {
    use crate::dev::{Graph, Timer};
    let dev = Dev::new(0)?;
    let (k, m) = (Kern35::load(&dev)?, KernMamba2::load(&dev)?);
    let s = dev.stream;
    let mut r = Rng(0x2026_1224_0035_0001);
    let two = |v: &str| {
        v.split_once('x')
            .and_then(|(x, y)| Some((x.parse::<usize>().ok()?, y.parse::<usize>().ok()?)))
            .ok_or_else(|| crate::ffi::Error(format!("{v}: two numbers, as 16x48")))
    };
    let kind = match a.flag("scan") {
        Some(v) => match two(v)? {
            (nh, ng) if ng > 0 && nh >= ng && nh % ng == 0 => HeldKind::Scan { nh, ng },
            _ => return err(format!("--scan {v}: heads in whole groups, as 64x8")),
        },
        None => two(a.flag("heads").unwrap_or("16x48")).map(|(nk, nv)| HeldKind::Delta { nk, nv })?,
    };
    let (layers, mb, rounds) = (a.num("layers", 48usize)?, a.num("mb", 604usize)?, a.num("rounds", 5usize)?);
    let users: Vec<usize> = a.flag("users").unwrap_or("1,4,8,16").split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let ((c, b, out), ([_, size], [_, note])) = (kind.widths(), kind.bytes());
    println!(
        "{} (sm_{}{}): the {}; a state {size} bytes a layer, a row's notes {note} ({:.2}%); {layers} layers: {:.1} MB and {:.2} MB",
        dev.name,
        dev.cc.0,
        dev.cc.1,
        kind.say(),
        100.0 * note as f64 / size as f64,
        (layers * size) as f64 / 1e6,
        (layers * note) as f64 / 1e6
    );
    if !a.has("no-check") {
        let mut t = Tally { failed: Vec::new() };
        let others = match kind {
            HeldKind::Delta { .. } => [(4, 8), (16, 32)].map(|(nk, nv)| HeldKind::Delta { nk, nv }),
            HeldKind::Scan { .. } => [(3, 1), (24, 4)].map(|(nh, ng)| HeldKind::Scan { nh, ng }),
        };
        for of in std::iter::once(kind).chain(others) {
            held_case(&mut t, (&k, &m), &dev, &mut r, of)?;
        }
        if !t.failed.is_empty() {
            return Err(crate::ffi::Error("deltabench: not the same bits".into()));
        }
    }
    let layer = HeldLayer::new(kind, (&k, &m), &dev, &mut r)?;
    let most = 4 * users.iter().max().copied().unwrap_or(1);
    let (xc, ba, core) = (up(&r.v(most * c, -1.0, 1.0))?, up(&r.v(most * b, -3.0, 3.0))?, Buf::zeroed(most * out * 2)?);
    for &u in &users {
        let calls = (mb * 1_000_000 / (u * size)).max(1);
        // (a place more than the most rows: the one read is not written)
        let states = Buf::zeroed(5 * calls * u * size)?;
        let notes = Buf::zeroed(calls * u * RING * note)?;
        let state = |l: usize, i: usize, p: usize| states.ptr + ((p * calls + l) * u + i) as u64 * size as u64;
        let mut tabs = Vec::new();
        let mut graph = |words: Vec<u64>, way: usize, rows: usize| -> Result<Graph> {
            let tab = Buf::new(8 * words.len())?;
            tab.write(0, &words)?;
            let at = |l: usize| tab.ptr + (l * rows * way * 8) as u64;
            // SAFETY: buffers made here of the sizes the kernels read and write, alive while the graphs run.
            let g = dev.capture(|| {
                (0..calls).try_for_each(|l| unsafe {
                    if way == 2 {
                        layer.each((xc.ptr, ba.ptr), (at(l), 2), core.ptr, rows as u32)
                    } else {
                        layer.held((xc.ptr, ba.ptr), (at(l), 0, 1), core.ptr, rows as u32)
                    }
                })
            })?;
            tabs.push(tab);
            Ok(g)
        };
        // (every row's state written: in place with no guesses, else each to a place)
        let mut each = |rows: usize| -> Result<Graph> {
            let mut w = Vec::new();
            for (l, i, t) in (0..calls).flat_map(|l| (0..u).flat_map(move |i| (0..rows).map(move |t| (l, i, t)))) {
                w.extend([state(l, i, t), state(l, i, if rows == 1 { 0 } else { t + 1 })]);
            }
            graph(w, 2, u * rows)
        };
        let today = (1..=4).map(&mut each).collect::<Result<Vec<_>>>()?;
        let mut with = |held: usize, rows: usize, keep: usize| -> Result<Graph> {
            let mut w = Vec::new();
            for (l, i, t) in (0..calls).flat_map(|l| (0..u).flat_map(move |i| (0..rows).map(move |t| (l, i, t)))) {
                w.extend([state(l, i, 0), notes.ptr + ((l * u + i) * RING * note) as u64, if t == 0 { held_word(0, held, rows, keep, RING) } else { 0 }]);
            }
            graph(w, 3, u * rows)
        };
        // (a row's graphs and then 2 to 4 rows', by the rows run again: the state not written, and written after the sequence's own token)
        let by = (1..=4usize)
            .map(|n| (0..if n == 1 { 8 } else { 5 }).map(|h| Ok([with(h, n, 0)?, with(h, n, h + 1)?])).collect::<Result<Vec<_>>>())
            .collect::<Result<Vec<_>>>()?;
        // (what is timed: its name, the steps of its cycle, and the states and the rows' notes a sequence moves in the cycle)
        let mut ways: Vec<(String, Vec<&Graph>, usize, usize)> = vec![("1 row, written at each".into(), vec![&today[0]], 2, 0)];
        for n in [1usize, 2, 4, 8] {
            ways.push((format!("1 row, written every {n}"), (0..n).map(|h| &by[0][h][usize::from(h + 1 == n)]).collect(), n + 1, n * (n + 1) / 2));
        }
        ways.extend([0usize, 1, 3, 7].map(|h| (format!("1 row, {h} again, not written"), vec![&by[0][h][0]], 1, h + 1)));
        for n in 2..=4usize {
            ways.push((format!("{n} rows, written at each"), vec![&today[n - 1]], 1 + n, 0));
            ways.extend((0..=4).map(|h| (format!("{n} rows, {h} again, written once"), vec![&by[n - 1][h][1]], 2, h + n)));
            ways.push((format!("{n} rows, 4 again, not written"), vec![&by[n - 1][4][0]], 1, 4 + n));
        }
        let mut ms = vec![Vec::new(); ways.len()];
        for round in 0..=rounds {
            for (w, (_, cycle, _, _)) in ways.iter().enumerate() {
                let turns = 8usize.div_ceil(cycle.len());
                let t = Timer::new()?;
                // SAFETY: the graphs' buffers are alive (above).
                unsafe {
                    cycle.iter().try_for_each(|g| g.launch(s))?;
                    t.start(s)?;
                    (0..turns).try_for_each(|_| cycle.iter().try_for_each(|g| g.launch(s)))?;
                }
                let x = t.stop(s)? as f64 / (turns * cycle.len()) as f64 * layers as f64 / calls as f64;
                // (the first round warms up)
                if round > 0 {
                    ms[w].push(x);
                }
            }
        }
        let mut base = 0.0;
        for ((name, cycle, moved, notes), mut x) in ways.iter().zip(ms) {
            x.sort_by(f64::total_cmp);
            let m = x[x.len() / 2];
            if name.ends_with("at each") {
                base = m;
            }
            let bytes = (u * layers * (moved * size + notes * note)) as f64 / cycle.len() as f64;
            println!(
                "{u:>3} users, {name:<30} {m:>8.3} ms ({:+.1}%), {:.3} to {:.3}; {:.1} MB, {:.0} GB/s",
                100.0 * (m / base - 1.0),
                x[0],
                x[x.len() - 1],
                bytes / 1e6,
                bytes / m / 1e6
            );
        }
    }
    println!("deltabench: done, at most {HELD} rows run again");
    Ok(())
}

pub fn run() -> Result<bool> {
    let dev = Dev::new(0)?;
    let k = Kern35::load(&dev)?;
    let (ka, lib) = (KernAttn::load(&dev)?, crate::ffi::Lib::find()?);
    let s = dev.stream;
    let mut r = Rng(0x2026_1006_0035_0001);
    let mut t = Tally { failed: Vec::new() };
    println!("{} (sm_{}{}): Qwen3.5's kernels against the CPU", dev.name, dev.cc.0, dev.cc.1);

    // the zero-centered norms, over the 9B's hidden size
    {
        let (rows, kk, eps) = (5usize, 4096usize, 1e-6f32);
        let (x, y, w) = (r.v(rows * kk, -4.0, 4.0), r.v(rows * kk, -4.0, 4.0), r.v(kk, -0.5, 0.5));
        let mut want = Vec::new();
        let mut want_add = Vec::new();
        let mut want_x = Vec::new();
        for i in 0..rows {
            let xr = &x[i * kk..(i + 1) * kk];
            let sc = 1.0 / (xr.iter().map(|v| v * v).sum::<f32>() / kk as f32 + eps).sqrt();
            want.extend(xr.iter().zip(&w).map(|(v, ww)| bf16(v * sc * (1.0 + ww))));
            let z: Vec<f32> = xr.iter().zip(&y[i * kk..(i + 1) * kk]).map(|(a, b)| a + b).collect();
            let sc = 1.0 / (z.iter().map(|v| v * v).sum::<f32>() / kk as f32 + eps).sqrt();
            want_add.extend(z.iter().zip(&w).map(|(v, ww)| bf16(v * sc * (1.0 + ww))));
            want_x.extend(z.iter().map(|v| bf16(*v)));
        }
        let (xb, yb, wb, out) = (up(&x)?, up(&y)?, up(&w)?, Buf::new(rows * kk * 2)?);
        // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
        unsafe { k.rmsnorm(s, xb.ptr, wb.ptr, out.ptr, rows as u32, kk as i32, eps)? };
        dev.sync()?;
        t.ulp("norm (1 + w)", &down(&out, rows * kk)?, &want, 1);
        // SAFETY: as above.
        unsafe { k.rmsnorm_add(s, xb.ptr, yb.ptr, wb.ptr, out.ptr, rows as u32, kk as i32, eps)? };
        dev.sync()?;
        t.ulp("norm (1 + w) with the residual: the norm", &down(&out, rows * kk)?, &want_add, 1);
        t.exact("norm (1 + w) with the residual: the sum", &down(&xb, rows * kk)?, &want_x);
    }

    // the queries' and keys' norm and rotary, the cache's writes (the 9B's heads: 16 query, 4 key-value)
    {
        let (n, nq, nk, half, eps, p0) = (7usize, 16usize, 4usize, 32usize, 1e-6f32, 40usize);
        let stride = nq * 512 + 2 * nk * 256;
        let qkv = r.v(n * stride, -3.0, 3.0);
        let (qw, kw) = (r.v(256, -0.5, 0.5), r.v(256, -0.5, 0.5));
        let (cs, sn) = crate::weights::rope_tables(1e7, 2 * half, p0 + n);
        let (cf, sf) = (floats(&cs), floats(&sn));
        let pos: Vec<i32> = (0..n).map(|i| (p0 + i) as i32).collect();
        let head = |x: &[f32], w: &[f32], p: usize| -> Vec<f32> {
            let sc = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / 256.0 + eps).sqrt();
            let nrm: Vec<f32> = x.iter().zip(w).map(|(v, ww)| v * sc * (1.0 + ww)).collect();
            (0..256)
                .map(|i| {
                    let v = if i < half {
                        nrm[i] * cf[p * half + i] - nrm[i + half] * sf[p * half + i]
                    } else if i < 2 * half {
                        nrm[i] * cf[p * half + i - half] + nrm[i - half] * sf[p * half + i - half]
                    } else {
                        nrm[i]
                    };
                    bf16(v)
                })
                .collect()
        };
        let (mut wq, mut wk, mut wv) = (Vec::new(), vec![0f32; (p0 + n) * nk * 256], vec![0f32; (p0 + n) * nk * 256]);
        for i in 0..n {
            let row = &qkv[i * stride..(i + 1) * stride];
            for h in 0..nq {
                wq.extend(head(&row[h * 512..h * 512 + 256], &qw, p0 + i));
            }
            for h in 0..nk {
                let kk = head(&row[nq * 512 + h * 256..nq * 512 + (h + 1) * 256], &kw, p0 + i);
                wk[((p0 + i) * nk + h) * 256..][..256].copy_from_slice(&kk);
                wv[((p0 + i) * nk + h) * 256..][..256].copy_from_slice(&row[nq * 512 + nk * 256 + h * 256..][..256]);
            }
        }
        let (qb, qwb, kwb, cb, sb) = (up(&qkv)?, up(&qw)?, up(&kw)?, Buf::new(cs.len() * 2)?, Buf::new(sn.len() * 2)?);
        cb.write(0, &cs)?;
        sb.write(0, &sn)?;
        let pb = Buf::new(4 * n)?;
        pb.write(0, &pos)?;
        let (qo, kc, vc) = (Buf::zeroed(n * nq * 256 * 2)?, Buf::zeroed(wk.len() * 2)?, Buf::zeroed(wv.len() * 2)?);
        let mut a = args35(n, nq, nk, half, eps);
        (a.src, a.qw, a.kw, a.cs, a.sn, a.qpos) = (qb.ptr, qwb.ptr, kwb.ptr, cb.ptr, sb.ptr, pb.ptr);
        (a.qo, a.kc, a.vc, a.cap) = (qo.ptr, kc.ptr, vc.ptr, (p0 + n) as i32);
        // SAFETY: as above.
        unsafe { ka.prep(s, &a, nq + nk)? };
        dev.sync()?;
        t.ulp("query norm and rotary (64 of 256 dims)", &down(&qo, wq.len())?, &wq, 1);
        t.ulp("key norm and rotary into the cache", &down(&kc, wk.len())?, &wk, 1);
        t.exact("values into the cache", &down(&vc, wv.len())?, &wv);
    }

    // the attention: a short context (the keys in 2 of the 16 parts), then 1,500 positions (every part holds keys), with the 9B's 4 query heads to a key-value head and the 27B's 6
    attn_case(&mut t, &ka, &lib, &dev, &mut r, 40, 7, 16, 4, "(16 over 4 heads, positions 40 to 46)")?;
    attn_case(&mut t, &ka, &lib, &dev, &mut r, 1500, 3, 16, 4, "(16 over 4 heads, positions 1,500 to 1,502)")?;
    attn_case(&mut t, &ka, &lib, &dev, &mut r, 1500, 3, 24, 4, "(24 over 4 heads, positions 1,500 to 1,502)")?;

    // the convolution and SiLU (the 0.8B's channels: 6,144), 37 tokens from a random state; the reference sums in the kernel's order and rounds once, after SiLU (vLLM's)
    {
        let (n, c, xs) = (37usize, 6144usize, 6144 + 2048);
        let x = r.v(n * xs, -3.0, 3.0);
        let w = r.v(c * 4, -0.6, 0.6);
        let st0 = r.v(3 * c, -3.0, 3.0);
        // the reference keeps a channel's state [kernel - 1] together; the kernel keeps [3, C]
        let mut st: Vec<f32> = (0..c).flat_map(|ch| (0..3).map(move |j| (ch, j))).map(|(ch, j)| st0[j * c + ch]).collect();
        let mut want = Vec::new();
        for i in 0..n {
            want.extend(conv_step(&w, &mut st, &x[i * xs..i * xs + c], 4));
        }
        let want_st: Vec<f32> = (0..3).flat_map(|j| (0..c).map(move |ch| (ch, j))).map(|(ch, j)| st[ch * 3 + j]).collect();
        let (xb, wb, sb, yb) = (up(&x)?, up(&w)?, up(&st0)?, Buf::zeroed(n * c * 2)?);
        // SAFETY: as above.
        unsafe { k.conv(s, xb.ptr, xs as i32, wb.ptr, sb.ptr, yb.ptr, n as i32, c as i32)? };
        dev.sync()?;
        t.ulp("causal convolution and SiLU (one rounding, vLLM's)", &down(&yb, n * c)?, &want, 1);
        t.exact("causal convolution: the state after", &down(&sb, 3 * c)?, &want_st);
    }
    conv_runs_cases(&mut t, &k, &dev, &mut r)?;

    // the gated delta rule, a few heads at each ratio of value heads to key heads of the 2026 models: 1 (0.8B, 2B), 2 (4B, 9B), 3 (27B)
    delta_case(&mut t, &k, &dev, &mut r, 2, 2, "(2 value heads over 2 key heads)")?;
    delta_case(&mut t, &k, &dev, &mut r, 2, 4, "(4 over 2)")?;
    delta_case(&mut t, &k, &dev, &mut r, 2, 6, "(6 over 2)")?;
    delta_case(&mut t, &k, &dev, &mut r, 16, 32, "(32 over 16)")?;
    prompts::cases(&mut t, &k, &dev)?;
    channels::cases(&mut t, &KernGlm::load(&dev)?, &dev, &mut r)?;
    // (the states written now and then, the rows since run again from their notes: the 27B's heads, a small model's, the 35B's)
    let mamba = KernMamba2::load(&dev)?;
    for (nk, nv) in [(16, 48), (4, 8), (16, 32)] {
        held_case(&mut t, (&k, &mamba), &dev, &mut r, HeldKind::Delta { nk, nv })?;
    }

    // the gated norm (32 value heads; its weight in bf16, as the loader holds it) and the small product
    {
        let (n, nv, eps) = (9usize, 32usize, 1e-6f32);
        let (o, z, w) = (r.v(n * nv * 128, -2.0, 2.0), r.v(n * nv * 128, -4.0, 4.0), r.v(128, 0.5, 1.5));
        let mut want = Vec::new();
        for i in 0..n * nv {
            want.extend(gated_norm(&o[i * 128..(i + 1) * 128], &z[i * 128..(i + 1) * 128], &w, eps));
        }
        let (ob, zb, wb) = (up(&o)?, up(&z)?, up32(&w)?);
        // SAFETY: as above.
        unsafe { k.gated_norm(s, ob.ptr, zb.ptr, (nv * 128) as i32, wb.ptr, n as u32, nv as i32, eps)? };
        dev.sync()?;
        t.ulp("gated norm (the weight in bf16, one rounding: vLLM's RMSNormGated)", &down(&ob, n * nv * 128)?, &want, 1);

        let (m, rows, cols) = (11usize, 32usize, 1024usize);
        let (x, w) = (r.v(m * cols, -2.0, 2.0), r.v(rows * cols, -0.2, 0.2));
        let want: Vec<f32> = (0..m * rows).map(|e| bf16((0..cols).map(|c| x[(e / rows) * cols + c] * w[(e % rows) * cols + c]).sum())).collect();
        let (xb, wb, yb) = (up(&x)?, up(&w)?, Buf::zeroed(m * rows * 2)?);
        // SAFETY: as above.
        unsafe { k.small_linear(s, xb.ptr, cols as i32, wb.ptr, yb.ptr, rows as i32, m as u32, rows as i32, cols as i32)? };
        dev.sync()?;
        t.ulp("the small product (b and a of the 0.8B)", &down(&yb, m * rows)?, &want, 1);
        // the same product of a pass of many rows: 8 of them a block, held to the bits of the kernel above; rows and outputs that fill no block among them
        for (m, rows, cols, xs) in [
            (995usize, 96usize, 5120usize, 5120usize),
            (1000, 64, 4096, 4104),
            (2048, 96, 2560, 2560),
            (2048, 128, 2048, 2048),
            (17, 33, 264, 264),
            (9, 5, 1024, 1024),
            (512, 256, 2048, 2048),
        ] {
            let (x, w, ys) = (r.v(m * xs, -2.0, 2.0), r.v(rows * cols, -0.2, 0.2), rows + 3);
            let (xb, wb, a, b) = (up(&x)?, up(&w)?, Buf::zeroed(m * ys * 2)?, Buf::zeroed(m * ys * 2)?);
            let mut us = [0f64; 2];
            for (i, y) in [&a, &b].into_iter().enumerate() {
                let mut each = Vec::new();
                for _ in 0..5 {
                    dev.sync()?;
                    let at = std::time::Instant::now();
                    for _ in 0..40 {
                        // SAFETY: live buffers of these sizes; the stream orders the launches and is synchronized before they are read.
                        unsafe { k.small.by(i == 1, s, xb.ptr, xs as i32, wb.ptr, (y.ptr, false), ys as i32, m as u32, rows as i32, cols as i32)? };
                    }
                    dev.sync()?;
                    each.push(at.elapsed().as_secs_f64() * 1e6 / 40.0);
                }
                each.sort_by(f64::total_cmp);
                us[i] = each[2];
            }
            for (many, y) in [(false, &a), (true, &b)] {
                let f = Buf::zeroed(m * ys * 4)?;
                // SAFETY: as above, of floats.
                unsafe { k.small.by(many, s, xb.ptr, xs as i32, wb.ptr, (f.ptr, true), ys as i32, m as u32, rows as i32, cols as i32)? };
                dev.sync()?;
                let rounded: Vec<f32> = down32(&f, m * ys)?.into_iter().map(bf16).collect();
                t.exact(
                    &format!("the small product in floats, {m} rows by {rows} outputs, {}: rounded", if many { "8 rows a block" } else { "a row a block" }),
                    &rounded,
                    &down(y, m * ys)?,
                );
            }
            t.exact(
                &format!("the small product, {m} rows by {rows} outputs of {cols} columns: 8 rows a block against one"),
                &down(&b, m * ys)?,
                &down(&a, m * ys)?,
            );
            println!("time small product {m} x {rows} x {cols}: {:.1} us a row a block, {:.1} us 8 rows a block", us[0], us[1]);
        }
    }

    // the prompt kernel's wide block against the narrow one
    {
        let (n, bad) = crate::fold::wide_check(&dev)?;
        let ok = t.keep(bad.is_empty(), "the prompt kernel's wide block");
        println!("{ok} the prompt kernel's wide block: {n} products, {} differ{}", bad.len(), bad.first().map_or(String::new(), |b| format!(" (first: {b})")));
    }

    // a head's products, their sums as they are, against the same products rounded
    {
        let (n, bad) = crate::fold::floats_check(&dev, &lib)?;
        let ok = t.keep(bad.is_empty() && n > 0, "the products in floats");
        println!(
            "{ok} the products in floats: {n}, {} not the rounded product's{}",
            bad.len(),
            bad.first().map_or(String::new(), |b| format!(" (first: {b})"))
        );
    }

    if t.failed.is_empty() {
        println!("all of Qwen3.5's kernels within their bounds");
        Ok(true)
    } else {
        println!("FAILED: {}", t.failed.join("; "));
        Ok(false)
    }
}
