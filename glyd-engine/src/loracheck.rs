//! `kindcheck --lora [CASE...] [--level L] [--tokens N] [--scratch DIR] [--fixtures DIR]` (F4, issue 179): LoRA adapters held to their references on this GPU.
//!
//! 1. The adapters' kernels (kernels/lora.cu) on random rows against the CPU reference of the adapted product (`lora::reference_add`), and against the merged
//!    product (x (W + s B A)^T in f32) within the MLP kind's bound (`kindcheck::bound`): three adapters of ranks 4, 16 and 8 in one stack (rsLoRA's scale
//!    on one), rows of each, rows of none and rows of an adapter that does not adapt the product, whose outputs must be the base product's to the bit.
//! 2. Each case's random model (`lfm3`, `gemma4` and `dense` where none is named: products of one matrix, q, k and v stacked with a gate, gate and up
//!    stacked, with its SiLU fused or not) with eight random PEFT adapters written as PEFT writes them (`adapter_config.json`, `adapter_model.safetensors`;
//!    ranks 4 to 32, alphas, rsLoRA on some, fp32 and bf16 files, each adapting a different set of the model's products), and for each adapter a merged
//!    copy of the model (W + s B A folded into its weights, rounded to bf16, the rest of the checkpoint as it is). The base model served with all eight
//!    adapters runs 64 requests in one batch, request j with adapter j mod 9 (0: none), greedy, through the scheduler; every merged model, and the base
//!    model alone, runs the same 64 prompts in the same batch (so every product sees the rows it saw), and each request is held to its own reference row
//!    by row (each token's whole row of logits) up to the first token the two choose apart: an adapter's rows to its merged model's within four times
//!    the case's logits bound (tests/logits: KL mean and max of the engine against its f32 reference; two runs that each round otherwise than the truth,
//!    the merged weights to bf16 and the unmerged update's output once more, are within twice its square root of each other) and with the best token's
//!    share of the case's bound, a base request's rows to the base model's to the bit. The adapters' effect is held to be visible: the merged models'
//!    rows are far from the base's.
//!
//! At a lossy level (`--level wren` ...) the merged models are packed from merged weights, which the level rounds otherwise than it rounds the base: the
//! adapters' figures are printed, not judged, and the base requests are held to the bit. Exit status 1 where one is not kept.

use crate::args::Args;
use crate::dynamic::Opts as DynOpts;
use crate::ffi::{err, Error, Result};
use crate::lora::{self, Adapter};
use std::path::{Path, PathBuf};

/// The kinds of products a random model's adapters target, by the end of their matrices' names (a module's last part).
const MODULES: &[&str] =
    &["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "in_proj", "out_proj", "w1", "w2", "w3", "qkv_proj", "gate_up_proj"];

/// The cases checked where none is named.
const CASES: &[&str] = &["lfm3", "gemma4", "dense"];

/// A random number in [-1, 1) (xorshift).
fn rnd(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

pub fn run(a: &Args) -> Result<()> {
    let level = a.flag("level").unwrap_or("penguin");
    let tokens: usize = a.num("tokens", 4usize)?;
    let named: Vec<&str> = a.pos.iter().skip(1).map(String::as_str).collect();
    let cases: Vec<&str> = if named.is_empty() { CASES.to_vec() } else { named };
    // (the logits cases' bounds, said beside the figures: the source tree's tests/logits, or --fixtures DIR)
    let fixtures = a.flag("fixtures").map_or_else(|| crate::packcheck::source_dir().join("tests/logits"), PathBuf::from);
    let scratch = a.flag("scratch").map_or_else(|| std::env::temp_dir().join(format!("glyd-loracheck-{}", std::process::id())), PathBuf::from);
    let mut ok = kernels()?;
    for case in cases {
        let dir = scratch.join(case);
        let _ = std::fs::remove_dir_all(&dir);
        io(std::fs::create_dir_all(&dir))?;
        let r = case_check(case, level, tokens, &dir, &fixtures);
        let _ = std::fs::remove_dir_all(&dir);
        ok &= r?;
    }
    let _ = std::fs::remove_dir(&scratch);
    if ok {
        println!("kindcheck --lora: every check kept");
        Ok(())
    } else {
        err("kindcheck --lora: a check was not kept")
    }
}

/// Part 1: the kernels against the CPU reference and the merged product.
fn kernels() -> Result<bool> {
    use crate::dev::Buf;
    let bf = crate::kern35::bf16_round;
    let (n, cols, rows, stride, col) = (40usize, 96usize, 72usize, 100usize, 12usize);
    let ranks = [4usize, 16, 8];
    let rank = 16usize;
    let mut s = 0x2026_1207_0000_0179u64;
    let w: Vec<f32> = (0..stride * cols).map(|_| bf(rnd(&mut s) * 0.15)).collect();
    let x: Vec<f32> = (0..n * cols).map(|_| bf(rnd(&mut s))).collect();
    // (adapter 2 does not adapt this product: its scale is 0)
    let scales = [lora::scale_of(4, 8.0, false), lora::scale_of(16, 16.0, true), 0.0f32];
    let mats: Vec<(Vec<f32>, Vec<f32>)> =
        ranks.iter().map(|&r| ((0..r * cols).map(|_| bf(rnd(&mut s) * 0.2)).collect(), (0..rows * r).map(|_| bf(rnd(&mut s) * 0.2)).collect())).collect();
    let ids: Vec<i32> = (0..n).map(|r| [0, 1, -1, 2, 1][r % 5]).collect();
    let base: Vec<f32> = (0..n * stride).map(|i| bf((0..cols).map(|c| x[(i / stride) * cols + c] * w[(i % stride) * cols + c]).sum())).collect();
    // (the stacks as the engine holds them: zeros past an adapter's own rank)
    let (mut a_st, mut b_st) = (vec![0u16; ranks.len() * rank * cols], vec![0u16; ranks.len() * rows * rank]);
    let w16 = crate::weights::bf16_bits;
    for (k, (a, b)) in mats.iter().enumerate() {
        let r = ranks[k];
        for j in 0..r {
            for c in 0..cols {
                a_st[(k * rank + j) * cols + c] = w16(a[j * cols + c]);
            }
        }
        for o in 0..rows {
            for j in 0..r {
                b_st[(k * rows + o) * rank + j] = w16(b[o * r + j]);
            }
        }
    }
    let dev = crate::dev::Dev::new(0)?;
    let kern = crate::kern::KernLora::load(&dev)?;
    let up = |bytes: &[u8]| -> Result<Buf> {
        let b = Buf::new(bytes.len().max(4))?;
        b.write(0, bytes)?;
        Ok(b)
    };
    let xs: Vec<u16> = x.iter().map(|&v| w16(v)).collect();
    let ys: Vec<u16> = base.iter().map(|&v| w16(v)).collect();
    let (bx, by, ba, bb, bi, bs) = (
        up(crate::weights::as_bytes(&xs))?,
        up(crate::weights::as_bytes(&ys))?,
        up(crate::weights::as_bytes(&a_st))?,
        up(crate::weights::as_bytes(&b_st))?,
        up(crate::weights::as_bytes(&ids))?,
        up(crate::weights::as_bytes(&scales))?,
    );
    let bt = Buf::zeroed(4 * n * rank)?;
    // SAFETY: the buffers above, of the sizes the kernels read and write (x [n, cols], y [n, stride], the stacks, n ids below 3, t [n, rank]).
    unsafe {
        kern.shrink(dev.stream, bx.ptr, cols as i32, ba.ptr, bi.ptr, bs.ptr, bt.ptr, n as u32, rank as u32, cols as i32)?;
        kern.expand(dev.stream, bt.ptr, bb.ptr, bi.ptr, bs.ptr, by.ptr, stride as i32, col as i32, n as u32, rank as i32, rows as u32)?;
    }
    dev.sync()?;
    let mut got16 = vec![0u16; n * stride];
    by.read(0, &mut got16)?;
    let got: Vec<f32> = got16.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
    let mut want = base.clone();
    let refs: Vec<(&[f32], &[f32], f32)> = mats.iter().zip(scales).map(|((a, b), sc)| (&a[..], &b[..], sc)).collect();
    let id_of: Vec<Option<usize>> = ids.iter().map(|&k| usize::try_from(k).ok()).collect();
    lora::reference_add(&x, cols, &mut want, stride, col, &id_of, &refs);
    let (mut worst_ref, mut worst_merged, mut base_moved) = (0f32, 0f32, 0usize);
    for r in 0..n {
        let k = id_of[r].filter(|&k| scales[k] != 0.0);
        let merged: Vec<f32> = (0..stride)
            .map(|o| {
                let mut wr = w[o * cols..(o + 1) * cols].to_vec();
                if let (Some(k), true) = (k, (col..col + rows).contains(&o)) {
                    let (a, b) = &mats[k];
                    for (c, v) in wr.iter_mut().enumerate() {
                        *v += scales[k] * (0..ranks[k]).map(|j| b[(o - col) * ranks[k] + j] * a[j * cols + c]).sum::<f32>();
                    }
                }
                (0..cols).map(|c| x[r * cols + c] * wr[c]).sum()
            })
            .collect();
        let big = merged.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        for o in 0..stride {
            let (g, i) = (got[r * stride + o], r * stride + o);
            worst_ref = worst_ref.max((g - want[i]).abs() / big);
            worst_merged = worst_merged.max((g - merged[o]).abs() / big);
            if (k.is_none() || !(col..col + rows).contains(&o)) && g.to_bits() != base[i].to_bits() {
                base_moved += 1;
            }
        }
    }
    let bound = crate::dynamic::kindcheck::bound(crate::dynamic::kindcheck::Class::Mlp);
    // (the kernels' sums are fp32 in another order than the reference's: a bf16 output may round the other way, one step of its 8 bits)
    let ok = worst_ref <= 2f32.powi(-7) && worst_merged <= bound && base_moved == 0;
    println!(
        "{} the adapters' kernels, {n} rows of 3 adapters (ranks 4, 16 and 8; rsLoRA's scale on one, one that does not adapt the product) and none: against the \
         CPU reference {worst_ref:.2e} of the largest output, against the merged product {worst_merged:.2e} (the MLP kind's bound {bound:.0e}); outputs \
         of rows of no adapter moved: {base_moved}",
        if ok { "PASS" } else { "FAIL" }
    );
    Ok(ok)
}

/// A matrix of the checkpoint an adapter may target: a layer's 2-D weight whose module is one of `MODULES` (not an expert's, not a tower's).
fn targets(dir: &Path) -> Result<Vec<(String, usize, usize)>> {
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(dir))?;
    let mut out: Vec<(String, usize, usize)> = ck
        .names()
        .filter(|n| n.contains(".layers.") && !n.contains("expert") && !n.contains("vision") && !n.contains("mtp"))
        .filter_map(|n| {
            let m = n.strip_suffix(".weight")?;
            let last = m.rsplit('.').next()?;
            let (_, t) = ck.get(n)?;
            (MODULES.contains(&last) && t.shape.len() == 2 && t.dtype == "BF16").then(|| (m.to_string(), t.shape[0] as usize, t.shape[1] as usize))
        })
        .collect();
    out.sort();
    Ok(out)
}

/// The f32 values of a bf16 tensor of the checkpoint.
fn read_f32(ck: &glyd_gpu::safetensors::Checkpoint, name: &str) -> Result<Vec<f32>> {
    let b = io(ck.read(name))?;
    Ok(b.chunks_exact(2).map(|h| f32::from_bits((u16::from_le_bytes([h[0], h[1]]) as u32) << 16)).collect())
}

/// Adapter k's (rank, alpha, rsLoRA, written in fp32) and the modules (of `all`) it adapts: ranks 4 to 32, alpha 2r or 16, rsLoRA on every third, a
/// different two thirds of the modules each (the first all of them).
fn shape_of(k: usize, all: usize) -> (usize, f64, bool, bool, Vec<usize>) {
    let r = [8usize, 16, 4, 32, 8, 16, 4, 8][k % 8];
    let alpha = if k % 2 == 0 { 2.0 * r as f64 } else { 16.0 };
    let pick: Vec<usize> = (0..all).filter(|&i| k == 0 || (i + k) % 3 != 0).collect();
    (r, alpha, k % 3 == 2, k % 2 == 0, pick)
}

/// Adapter k written as PEFT writes one into `out` (its config and its safetensors file of A [r, in] and B [out, r] a module), drawn so that its update's
/// size is about half the matrix's (`w_rms`, each matrix's own).
fn write_adapter(out: &Path, k: usize, mods: &[(String, usize, usize)], w_rms: &[f32]) -> Result<()> {
    let (r, alpha, rslora, f32_file, pick) = shape_of(k, mods.len());
    let scale = lora::scale_of(r, alpha, rslora);
    let mut s = 0x1790_0000_0000_0001u64 ^ ((k as u64 + 1) << 32);
    let mut tensors: Vec<(String, &'static str, Vec<u64>, Vec<u8>)> = Vec::new();
    let mut names = std::collections::BTreeSet::new();
    for &i in &pick {
        let (m, rows, cols) = &mods[i];
        names.insert(m.rsplit('.').next().unwrap_or(m).to_string());
        // (A's values about 1 / sqrt(cols) wide; B's so that s B A is about half the matrix's spread: var(s B A) = s^2 r var(a) var(b))
        let a_w = 1.0 / (*cols as f32).sqrt();
        let b_w = 0.5 * w_rms[i] * 3.0 / (scale * (r as f32).sqrt() * a_w);
        let a: Vec<f32> = (0..r * cols).map(|_| crate::kern35::bf16_round(rnd(&mut s) * a_w)).collect();
        let b: Vec<f32> = (0..rows * r).map(|_| crate::kern35::bf16_round(rnd(&mut s) * b_w)).collect();
        let bytes = |v: &[f32]| -> (Vec<u8>, &'static str) {
            if f32_file {
                (v.iter().flat_map(|x| x.to_le_bytes()).collect(), "F32")
            } else {
                (v.iter().flat_map(|x| crate::weights::bf16_bits(*x).to_le_bytes()).collect(), "BF16")
            }
        };
        let ((ab, ad), (bb, bd)) = (bytes(&a), bytes(&b));
        tensors.push((format!("base_model.model.{m}.lora_A.weight"), ad, vec![r as u64, *cols as u64], ab));
        tensors.push((format!("base_model.model.{m}.lora_B.weight"), bd, vec![*rows as u64, r as u64], bb));
    }
    io(std::fs::create_dir_all(out))?;
    let cfg = serde_json::json!({
        "peft_type": "LORA", "r": r, "lora_alpha": alpha, "use_rslora": rslora, "use_dora": false, "bias": "none", "modules_to_save": null,
        "target_modules": names.into_iter().collect::<Vec<_>>(), "lora_dropout": 0.0, "fan_in_fan_out": false, "task_type": "CAUSAL_LM",
    });
    io(std::fs::write(out.join(lora::CONFIG), cfg.to_string()))?;
    let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, sh, b)| (n.as_str(), *d, sh.clone(), &b[..])).collect();
    crate::pack::write_safetensors(&out.join(lora::WEIGHTS), &[], &refs)
}

/// The first `n` random adapters of the model in `base`, written into `out` and read as a server reads them.
pub(crate) fn random_adapters(base: &Path, out: &Path, n: usize) -> Result<Vec<Adapter>> {
    let mods = targets(base)?;
    if mods.is_empty() {
        return err(format!("{}: no product an adapter targets", base.display()));
    }
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(base))?;
    let w_rms: Vec<f32> = mods
        .iter()
        .map(|(m, _, _)| read_f32(&ck, &format!("{m}.weight")).map(|w| (w.iter().map(|v| v * v).sum::<f32>() / w.len().max(1) as f32).sqrt()))
        .collect::<Result<_>>()?;
    (0..n)
        .map(|k| {
            let d = out.join(format!("adapter-{k}"));
            write_adapter(&d, k, &mods, &w_rms)?;
            lora::read_dir(&format!("a{k}"), &d.display().to_string(), &d).map_err(Error)
        })
        .collect()
}

/// The model of `base` with adapter `a`'s updates folded into its weights, written to `out`: each adapted matrix W + s B A (in f32, from the adapter's bf16
/// A and B as the engine holds them) rounded to bf16 once; every other tensor and file as it is.
fn write_merged(base: &Path, out: &Path, a: &Adapter) -> Result<()> {
    io(std::fs::create_dir_all(out))?;
    let ck = io(glyd_gpu::safetensors::Checkpoint::open(base))?;
    for e in io(std::fs::read_dir(base))?.flatten() {
        let p = e.path();
        if p.is_file() && p.extension().is_none_or(|x| x != "safetensors") && !crate::records::is_one(&e.file_name().to_string_lossy()) {
            io(std::fs::copy(&p, out.join(e.file_name())))?;
        }
    }
    let f = |h: u16| f32::from_bits((h as u32) << 16);
    for file in &ck.files {
        let mut tensors: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        for (name, t) in &file.tensors {
            let mut bytes = io(file.read(t))?;
            if let Some(p) = a.pairs.iter().find(|p| p.matrix == *name) {
                let w = read_f32(&ck, name)?;
                let merged: Vec<u8> = (0..p.rows * p.cols)
                    .flat_map(|i| {
                        let (o, c) = (i / p.cols, i % p.cols);
                        let d: f32 = (0..p.rank).map(|j| f(p.b[o * p.rank + j]) * f(p.a[j * p.cols + c])).sum();
                        crate::weights::bf16_bits(w[i] + p.scale * d).to_le_bytes()
                    })
                    .collect();
                bytes = merged;
            }
            tensors.push((name.clone(), t.dtype.clone(), t.shape.clone(), bytes));
        }
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = tensors.iter().map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.clone(), &b[..])).collect();
        let fname = file.path.file_name().ok_or_else(|| Error("a shard with no name".into()))?;
        crate::pack::write_safetensors(&out.join(fname), &[], &refs)?;
    }
    Ok(())
}

/// One run's tokens and rows (each token's whole row of logits), a request each, in the order given.
type Ran = Vec<(Vec<u32>, Vec<Vec<f32>>)>;

/// The 64 prompts through the scheduler on `e`, request j with `adapter(j)`, greedy, `tokens` each, all submitted before the first round.
fn serve(e: &mut crate::dynamic::Dyn, prompts: &[Vec<u32>], adapter: &dyn Fn(usize) -> u32, tokens: usize) -> Result<Ran> {
    use crate::conv::Gen;
    use crate::sched::{Ev, Finish, Reply, Sched, Submit};
    let Some((k, step)) = e.as_step(prompts.len())? else { return err("no scheduler's step") };
    if k < prompts.len() {
        return err(format!("the step holds {k} sequences of the {} asked", prompts.len()));
    }
    let mut s = Sched::new(step, k).keeping(false).recording(true).recording_rows(true);
    let mut rx = Vec::new();
    for (j, p) in prompts.iter().enumerate() {
        let (tx, r) = std::sync::mpsc::channel();
        let reply = Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: tokens,
            ignore_eos: true,
            adapter: adapter(j),
            ..Default::default()
        };
        s.submit(Submit {
            prompt: p.clone(),
            reply,
            out: tx,
            abort: Default::default(),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        rx.push(r);
    }
    while !s.idle() {
        s.tick()?;
    }
    let mut by: std::collections::BTreeMap<u64, Vec<Vec<f32>>> = Default::default();
    for (id, row, _) in s.rows.take().into_iter().flatten() {
        by.entry(id).or_default().push(row);
    }
    let rows: Vec<Vec<Vec<f32>>> = by.into_values().collect();
    if rows.len() != prompts.len() {
        return err(format!("{} sequences' rows recorded of {}", rows.len(), prompts.len()));
    }
    let mut out = Vec::new();
    for (r, rows) in rx.iter().zip(rows) {
        let mut t = Vec::new();
        loop {
            match r.recv().map_err(|_| Error("the scheduler dropped a sequence".into()))? {
                Ev::Token(x) => t.push(x),
                Ev::Lp(_) | Ev::Progress(_) => {}
                Ev::End(Ok(Finish::Length)) => break,
                Ev::End(f) => return err(format!("a sequence ended {f:?} before its {tokens} tokens")),
            }
        }
        out.push((t, rows));
    }
    Ok(out)
}

/// KL(p || q) of two rows of logits (f64), and whether their best tokens are one.
pub(crate) fn kl(p: &[f32], q: &[f32]) -> (f64, bool) {
    let lse = |l: &[f32]| {
        let m = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
        m + l.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    let k = p.iter().zip(q).map(|(&a, &b)| ((a as f64 - lp).exp()) * ((a as f64 - lp) - (b as f64 - lq))).sum::<f64>();
    let best = |l: &[f32]| l.iter().enumerate().fold((0, f32::NEG_INFINITY), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0;
    (k.max(0.0), best(p) == best(q))
}

/// Part 2 for one case at `level` in the empty directory `dir`.
fn case_check(case: &str, level: &str, tokens: usize, dir: &Path, fixtures: &Path) -> Result<bool> {
    const ADAPTERS: usize = 8;
    const REQUESTS: usize = 64;
    const POOL_GPU: usize = 3;
    const POOL_HOST: usize = 4;
    let base = dir.join("base");
    crate::logits::random_model(case, &base)?;
    let mods = targets(&base)?;
    if mods.is_empty() {
        println!("FAIL {case}: its random model has no product an adapter targets");
        return Ok(false);
    }
    let adapters = random_adapters(&base, dir, ADAPTERS)?;
    let layout = crate::logits::level_layout(level)?;
    let o = DynOpts { ctx: 512, chunk: 128, part: 0, graph: true, device: 0, layout };
    let m = crate::runtime::config::ModelConfig::load(&base)?;
    let which = |j: usize| (j % (ADAPTERS + 1)) as u32;
    // (the base model served with every adapter: 64 requests at once, request j with adapter j mod 9, prompts of 8 to 20 tokens of its vocabulary)
    let mut e = crate::logits::load_dyn(case, &base, &o, level)?;
    let mut s = 0x0179_0000_0000_0064u64;
    let vocab = e.desc().vocab.min(4000) as f32;
    let prompts: Vec<Vec<u32>> = (0..REQUESTS).map(|j| (0..8 + 3 * (j % 5)).map(|_| ((rnd(&mut s) + 1.0) * 0.5 * (vocab - 1.0)) as u32).collect()).collect();
    e.adapt(&base, &m, &adapters, lora::Pool::default())?;
    let adapted = serve(&mut e, &prompts, &which, tokens)?;
    drop(e);
    // (each reference alone: the base model, then each adapter's merged model, the same 64 prompts at once)
    let mut refs: Vec<Ran> = Vec::new();
    for k in 0..=ADAPTERS {
        let d = if k == 0 {
            base.clone()
        } else {
            let d = dir.join(format!("merged-{k}"));
            write_merged(&base, &d, &adapters[k - 1])?;
            d
        };
        let mut e = crate::logits::load_dyn(case, &d, &o, level)?;
        refs.push(serve(&mut e, &prompts, &|_| 0, tokens)?);
        if k > 0 {
            let _ = std::fs::remove_dir_all(&d);
        }
    }
    // (the same 64 requests with POOL_GPU of the adapters on the GPU at once and POOL_HOST in host memory (lora::Pool): the scheduler lets in no request
    // whose adapter would pass the slots, the engine copies an adapter into a slot as a request of it takes its place, the host reads one it let go again
    // from its directory. The batches are not the first run's, so each request is held to its reference within the bound, the base's too, not to the bit)
    let mut e = crate::logits::load_dyn(case, &base, &o, level)?;
    e.adapt(&base, &m, &adapters, lora::Pool { gpu: POOL_GPU, host: POOL_HOST, hold: std::time::Duration::ZERO, more: false })?;
    let pooled = serve(&mut e, &prompts, &which, tokens)?;
    let (loads, reads) = e.adapter_loads();
    drop(e);
    // (an adapter loaded while the engine serves, #179 (`POST /v1/load_lora_adapter`): the last adapter's files read again as a version of their own,
    // number ADAPTERS + 1, which that adapter's requests run with now: each held to that adapter's merged model; the version let go after)
    let mut e = crate::logits::load_dyn(case, &base, &o, level)?;
    e.adapt(&base, &m, &adapters, lora::Pool { more: true, ..lora::Pool::default() })?;
    let again = lora::read_dir("again", "again", &adapters[ADAPTERS - 1].dir).map_err(Error)?;
    let live_k = ADAPTERS as u32 + 1;
    crate::sched::ModelStep::adapter_add(&mut e, &again, live_k)?;
    let moved = |j: usize| if which(j) as usize == ADAPTERS { live_k } else { which(j) };
    let live = serve(&mut e, &prompts, &moved, tokens)?;
    crate::sched::ModelStep::adapter_drop(&mut e, live_k);
    let dropped = !crate::sched::ModelStep::adapter_ready(&e, live_k) || crate::sched::ModelStep::adapter(&mut e, 0, live_k).is_err();
    drop(e);
    let (mut lkl, mut llive) = (Vec::new(), 0usize);
    for j in (0..REQUESTS).filter(|&j| which(j) as usize == ADAPTERS) {
        let (got, want) = (&live[j], &refs[ADAPTERS][j]);
        let same = got.0.iter().zip(&want.0).take_while(|(a, b)| a == b).count();
        for t in 0..(same + 1).min(got.1.len()).min(want.1.len()) {
            lkl.push(kl(&want.1[t], &got.1[t]).0);
        }
        llive += 1;
    }
    let lmax = lkl.iter().fold(0f64, |a, &b| a.max(b));
    let (mut pkl, mut ptop, mut papart) = (Vec::new(), (0usize, 0usize), 0usize);
    for j in 0..REQUESTS {
        let (got, want) = (&pooled[j], &refs[which(j) as usize][j]);
        let same = got.0.iter().zip(&want.0).take_while(|(a, b)| a == b).count();
        papart += usize::from(same < tokens);
        for t in 0..(same + 1).min(got.1.len()).min(want.1.len()) {
            let (d, top) = kl(&want.1[t], &got.1[t]);
            pkl.push(d);
            ptop.0 += usize::from(top);
            ptop.1 += 1;
        }
    }
    // (each request to its own reference, row by row up to the first token they choose apart; and each adapter's merged rows against the base's: its effect)
    let (mut kls, mut tops, mut effect, mut base_rows, mut base_moved, mut apart) = (Vec::new(), (0usize, 0usize), Vec::new(), 0usize, 0usize, 0usize);
    let mut rel = 0f32;
    for j in 0..REQUESTS {
        let k = which(j) as usize;
        let (got, want) = (&adapted[j], &refs[k][j]);
        let same = got.0.iter().zip(&want.0).take_while(|(a, b)| a == b).count();
        apart += usize::from(same < tokens);
        let upto = (same + 1).min(got.1.len()).min(want.1.len());
        for t in 0..upto {
            if k == 0 {
                base_rows += 1;
                base_moved += usize::from(got.1[t].iter().zip(&want.1[t]).any(|(a, b)| a.to_bits() != b.to_bits()));
            } else {
                let (d, top) = kl(&want.1[t], &got.1[t]);
                kls.push(d);
                let big = want.1[t].iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                rel = rel.max(got.1[t].iter().zip(&want.1[t]).fold(0f32, |m, (a, b)| m.max((a - b).abs())) / big);
                tops.0 += usize::from(top);
                tops.1 += 1;
                effect.push(kl(&refs[0][j].1[0], &want.1[0]).0);
            }
        }
    }
    let mean = kls.iter().sum::<f64>() / kls.len().max(1) as f64;
    let max = kls.iter().fold(0f64, |a, &b| a.max(b));
    let effect_mean = effect.iter().sum::<f64>() / effect.len().max(1) as f64;
    let top1 = tops.0 as f64 / tops.1.max(1) as f64;
    let (bound_mean, bound_max, bound_top) = case_bound(case, fixtures);
    // (two runs on the GPU, each rounding otherwise than the f32 truth: the merged model rounds W + s B A to bf16, the unmerged update rounds each adapted
    // product's output once more. Each is within the case's bound of the truth where the engine is (tests/logits: the engine against its f32 reference),
    // and where KL is this small it acts as a squared distance, so the two are within twice its square root of each other: each row's KL is held to four
    // times the case's bound, the best token's share to the case's own. The largest logit difference is said beside it)
    let judged = level == "penguin";
    let kept = mean <= 4.0 * bound_mean && max <= 4.0 * bound_max && top1 >= bound_top;
    let pmean = pkl.iter().sum::<f64>() / pkl.len().max(1) as f64;
    let pmax = pkl.iter().fold(0f64, |a, &b| a.max(b));
    let ptop1 = ptop.0 as f64 / ptop.1.max(1) as f64;
    // (the pool was used: more copies into the slots than there are slots, and adapters read again from their directories)
    let pooled_ok = pmean <= 4.0 * bound_mean && pmax <= 4.0 * bound_max && ptop1 >= bound_top && loads > POOL_GPU && reads > 0;
    let visible = effect_mean > 100.0 * mean;
    let live_ok = llive > 0 && lmax <= 4.0 * bound_max && dropped;
    let ok = base_moved == 0 && (!judged || (kept && visible && pooled_ok && live_ok));
    println!(
        "{} {case} at {level}: {REQUESTS} requests in one batch over {ADAPTERS} adapters and the base ({} modules of the model adapted, ranks 4 to 32): \
         the adapters' rows against their merged models' KL mean {mean:.2e} max {max:.2e}, best token {top1:.3} ({}four times the case's bound of the \
         engine against its f32 reference: {:.1e} / {:.1e}, and its best token's {bound_top}), largest logit difference {rel:.2e} of the largest logit; the \
         merged models' first rows from the base's KL mean {effect_mean:.2e} (the adapters' effect); the base requests' {base_rows} rows {}; {apart} requests \
         chose a token apart from their reference within {tokens}",
        if ok { "PASS" } else { "FAIL" },
        mods.len(),
        if judged { "" } else { "not judged at a lossy level; " },
        4.0 * bound_mean,
        4.0 * bound_max,
        if base_moved == 0 { "the base model's to the bit".to_string() } else { format!("{base_moved} not the base model's bits") }
    );
    println!(
        "{} {case} at {level}: the same {REQUESTS} requests with {POOL_GPU} of the {ADAPTERS} adapters on the GPU at once and {POOL_HOST} in host memory: \
         KL mean {pmean:.2e} max {pmax:.2e}, best token {ptop1:.3} against their references ({}four times the case's bound); {loads} copies into the GPU's \
         slots, {reads} adapters read again from their directories; {papart} requests chose a token apart from their reference within {tokens}",
        if pooled_ok || !judged { "PASS" } else { "FAIL" },
        if judged { "" } else { "not judged at a lossy level; " },
    );
    println!(
        "{} {case} at {level}: adapter {ADAPTERS} loaded again while the engine serves, as a version of its own: its {llive} requests against its merged          model KL max {lmax:.2e} ({}four times the case's bound); the version let go after{}",
        if live_ok || !judged { "PASS" } else { "FAIL" },
        if judged { "" } else { "not judged at a lossy level; " },
        if dropped { ", a sequence of it refused" } else { ", and a sequence of it still let in" },
    );
    Ok(ok)
}

/// The case's logits bound at penguin (`fixtures`/CASE.json.gz: KL mean, max, the best token's share).
fn case_bound(case: &str, fixtures: &Path) -> (f64, f64, f64) {
    let held = crate::logits::Fixture::read(&fixtures.join(format!("{case}.json.gz"))).ok().and_then(|f| f.bounds.into_iter().find(|b| b.level == "penguin"));
    match held.map(|b| b.bound) {
        Some(crate::logits::Bound::Kl { mean, max, top1 }) => (mean, max, top1),
        _ => (1e-4, 2.5e-4, 0.85),
    }
}
