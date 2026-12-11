//! `glyd-engine hbstudy`: where hummingbird's error comes from and what each way of rounding does to it (#429), on a release and its corpus pass's
//! kept inputs (`calibrate-experts --inputs`, src/hb_usage.rs).
//!
//! - `hbstudy errors MODEL USAGE [--tokens N] [--threads T] [--out FILE]`: each expert of each MoE layer coded at 2 and 3 bits, to nearest and by GPTQ,
//!   and its output measured on the first N tokens of the kept inputs that chose it (each weighted by its router weight squared), the GPTQ moments
//!   taken from the other tokens: the error of the expert's output with only `gate_up` coded, only `down`, and both, over the output's power; summed
//!   by layer and printed, each expert's figures in FILE (JSON).
//! - `hbstudy fake MODEL USAGE OUT [--share P] [--rounding nearest|gptq|weighted] [--only gate_up|down] [--layers A-B] [--bits 2|3|4] [--experts 2|3]`:
//!   a copy of the release whose routed experts are what the level's rounding makes of them, decoded back to the model's basis in the release's own
//!   dtype and names (the rest of the release as it is): the level's error with nothing else changed, run at penguin by any route. `--only`,
//!   `--layers` and `--experts` (only the experts given that many bits) code a part and leave the rest exact; `--bits` gives every coded expert
//!   that many bits; `--share` the recipe's share at 3 bits.

use crate::ffi::{err, Error, Result};
use crate::hb_codec::{self, block_of, signs, unrotate, Rounding};
use crate::hb_pack::{self, Experts, MoeLayer};
use crate::hb_usage::{inputs_dir, read_kept, LayerInputs};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::describe_dir_of;
use crate::runtime::kinds::{Body, Ffn, Mlp};
use glyd_gpu::json::{self, Value};
use glyd_gpu::safetensors::Checkpoint;
use std::path::Path;

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// How a study codes: the rounding, and which parts.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub share: usize,
    pub rounding: String,
    pub only: Option<String>,
    pub layers: Option<(usize, usize)>,
    pub bits: Option<u32>,
    pub experts_at: Option<u32>,
    pub prior: f64,
    pub least_down: usize,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            share: hb_codec::HB40_PERCENT,
            rounding: "nearest".into(),
            only: None,
            layers: None,
            bits: None,
            experts_at: None,
            prior: hb_pack::PRIOR_TOKENS,
            least_down: hb_pack::LEAST_DOWN,
        }
    }
}

/// A layer's experts in the model's basis after rounding: gate_up [U, W] and down [W, I], each expert's.
fn decoded(c: &hb_codec::CodedExpert, width: usize, inter: usize, s: &[i8], rot: usize) -> (Vec<f32>, Vec<f32>) {
    let mut gu = c.gate_up.q.clone();
    unrotate(&mut gu, s, rot);
    let mut dt = c.down_t.q.clone();
    unrotate(&mut dt, s, rot);
    let mut dn = vec![0f32; width * inter];
    for n in 0..inter {
        for o in 0..width {
            dn[o * inter + n] = dt[n * width + o];
        }
    }
    (gu, dn)
}

fn mlp_of(d: &crate::runtime::describe::Described, block: usize) -> Result<Mlp> {
    match &d.desc.blocks[block].body {
        Body::Ffn(Ffn::Moe(m)) => Ok(m.expert),
        _ => err(format!("block {block}: not a block of experts")),
    }
}

/// The tokens of `taken` at or past `from` (the moments' share) and before it (the measured share).
fn split(taken: &[(u32, f32)], from: u32) -> (Vec<(u32, f32)>, Vec<(u32, f32)>) {
    (taken.iter().copied().filter(|t| t.0 >= from).collect(), taken.iter().copied().filter(|t| t.0 < from).collect())
}

fn rows_of(x: &[f32], width: usize, taken: &[(u32, f32)]) -> Vec<f32> {
    taken.iter().flat_map(|&(t, _)| x[t as usize * width..(t as usize + 1) * width].iter().copied()).collect()
}

/// sum over tokens of g^2 |a - b|^2, and of g^2 |b|^2.
fn weighed(a: &[f32], b: &[f32], width: usize, g: &[f32]) -> (f64, f64) {
    let (mut e, mut p) = (0f64, 0f64);
    for (t, gw) in g.iter().enumerate() {
        let w2 = (*gw as f64) * (*gw as f64);
        for j in 0..width {
            let (x, y) = (a[t * width + j] as f64, b[t * width + j] as f64);
            e += w2 * (x - y) * (x - y);
            p += w2 * y * y;
        }
    }
    (e, p)
}

/// `hbstudy errors`: see the module's words.
pub fn errors(model: &str, usage: &Path, plan: &Plan, eval: usize, threads: usize, out: Option<&Path>) -> Result<()> {
    let source = io(glyd_gpu::save::Source::find(model))?;
    let (d, _) = describe_dir_of(&source.dir, &ModelConfig::load(&source.dir)?)?;
    let layers = hb_pack::moe_layers(&d)?;
    let ck = io(Checkpoint::open(&source.dir))?;
    let inputs = inputs_dir(usage);
    let mut all = Vec::new();
    let variants: Vec<String> = plan.rounding.split(',').map(str::to_string).collect();
    let insample = plan.only.as_deref() == Some("insample");
    println!(
        "layer  bits  rounding      gate_up  down    both    (relative output error of the experts, weighted; {})",
        if insample { "in sample" } else { "held out" }
    );
    for l in &layers {
        if plan.layers.is_some_and(|(a, b)| !(a..=b).contains(&l.layer)) {
            continue;
        }
        let Some(inp) = read_kept(&inputs, l.layer, usize::MAX)? else { return err(format!("{}: no inputs of layer {}", inputs.display(), l.layer)) };
        let mlp = mlp_of(&d, l.block)?;
        let rows = study_layer(&ck, l, &d.scales, &inp, &mlp, eval, threads, &variants, insample)?;
        for bits in [2u32, 3] {
            for r in &variants {
                let sum = |k: usize| -> f64 {
                    let e: f64 = rows.iter().filter(|x| x.bits == bits && &x.rounding == r).map(|x| x.err[k]).sum();
                    let p: f64 = rows.iter().filter(|x| x.bits == bits && &x.rounding == r).map(|x| x.power).sum();
                    e / p.max(1e-30)
                };
                println!("{:5}  {bits}     {r:12}  {:.4}  {:.4}  {:.4}", l.layer, sum(0), sum(1), sum(2));
            }
        }
        all.extend(rows.into_iter().map(|x| (l.layer, x)));
    }
    if let Some(o) = out {
        let v: Vec<Value> = all
            .iter()
            .map(|(layer, x)| {
                Value::Object(vec![
                    ("layer".into(), Value::from(*layer as u64)),
                    ("expert".into(), Value::from(x.expert as u64)),
                    ("tokens".into(), Value::from(x.tokens as u64)),
                    ("measured".into(), Value::from(x.measured as u64)),
                    ("bits".into(), Value::from(x.bits as u64)),
                    ("rounding".into(), Value::from(x.rounding.as_str())),
                    ("power".into(), Value::Number(format!("{:e}", x.power))),
                    ("gate_up".into(), Value::Number(format!("{:e}", x.err[0]))),
                    ("down".into(), Value::Number(format!("{:e}", x.err[1]))),
                    ("both".into(), Value::Number(format!("{:e}", x.err[2]))),
                    ("w_gate_up".into(), Value::Number(format!("{:e}", x.werr[0]))),
                    ("w_down".into(), Value::Number(format!("{:e}", x.werr[1]))),
                ])
            })
            .collect();
        io(std::fs::write(o, json::to_compact(&Value::Array(v))))?;
    }
    Ok(())
}

struct Row {
    expert: usize,
    tokens: usize,
    measured: usize,
    bits: u32,
    rounding: String,
    power: f64,
    /// gate_up alone, down alone, both
    err: [f64; 3],
    /// the weights' relative error: gate_up's, down's
    werr: [f64; 2],
}

#[allow(clippy::too_many_arguments)]
fn study_layer(
    ck: &Checkpoint,
    l: &MoeLayer,
    scales: &std::collections::BTreeMap<String, String>,
    inp: &LayerInputs,
    mlp: &Mlp,
    eval: usize,
    threads: usize,
    variants: &[String],
    insample: bool,
) -> Result<Vec<Row>> {
    let (gu0, u, w) = hb_pack::expert_f32(ck, &l.gate_up, 0, scales)?;
    let (_, _, inter) = hb_pack::expert_f32(ck, &l.down, 0, scales)?;
    drop(gu0);
    let rot = block_of(w).ok_or_else(|| Error(format!("width {w}")))?;
    let s = signs(l.block, w);
    let taken = hb_codec::tokens_by_expert(&inp.ids, &inp.wts, inp.k, l.experts);
    let from = eval.min(inp.tokens()) as u32;
    // (the layer's moment from the moments' share of the tokens)
    let rest: Vec<f32> = inp.x[from as usize * w..].to_vec();
    let layer_h = hb_codec::layer_moment(&rest, w, &s, rot, 1 << 15);
    let act = |f: &[f32]| crate::runtime::reference::ffn::activated(mlp, f);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let out = std::sync::Mutex::new(Vec::new());
    let failed: std::sync::Mutex<Option<Error>> = std::sync::Mutex::new(None);
    std::thread::scope(|sc| {
        for _ in 0..threads.clamp(1, l.experts) {
            sc.spawn(|| loop {
                let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if e >= l.experts || failed.lock().is_ok_and(|f| f.is_some()) {
                    return;
                }
                let r = (|| -> Result<Vec<Row>> {
                    let (gu, _, _) = hb_pack::expert_f32(ck, &l.gate_up, e, scales)?;
                    let (dn, _, _) = hb_pack::expert_f32(ck, &l.down, e, scales)?;
                    let (fit, held) = split(&taken[e], from);
                    // (in sample: the first of the moments' tokens, as many as are held out)
                    let meas = if insample { fit.iter().copied().take(held.len().max(64)).collect() } else { held };
                    let x = rows_of(&inp.x, w, &meas);
                    let g: Vec<f32> = meas.iter().map(|t| t.1).collect();
                    let h_of = |gup: &[f32]| -> Vec<f32> { hb_codec::matmul_t(&x, gup, u, w).chunks_exact(u).flat_map(act).collect() };
                    let h = h_of(&gu);
                    let y = hb_codec::matmul_t(&h, &dn, w, inter);
                    // (the moments for each prior the roundings ask)
                    let mut priors: Vec<f64> = variants.iter().map(|v| prior_of(v)).collect();
                    priors.dedup();
                    let moments: Vec<(f64, (Vec<f64>, Vec<f64>))> =
                        priors.iter().map(|&p| (p, hb_codec::expert_moments(&inp.x, &fit, &gu, w, &s, rot, &act, Some(&layer_h), p))).collect();
                    let (hi, _) = &moments[0].1;
                    let wrel = |a: &[f32], b: &[f32]| {
                        a.iter().zip(b).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / b.iter().map(|q| (*q as f64).powi(2)).sum::<f64>().max(1e-30)
                    };
                    let mut rows = Vec::new();
                    let book: Vec<f32> = (0..w).map(|j| hi[j * w + j] as f32).collect();
                    let down_ok = fit.len() >= hb_pack::LEAST_DOWN;
                    for bits in [2u32, 3] {
                        for name in variants {
                            let (hi, ha) = &moments.iter().find(|m| m.0 == prior_of(name)).expect("made").1;
                            let how = variant(name, hi, ha, &book, down_ok)?;
                            let c = hb_codec::code_expert_rows(&gu, &dn, w, inter, &s, rot, bits, &how)?;
                            let (gq, dq) = decoded(&c, w, inter, &s, rot);
                            let hq = h_of(&gq);
                            let y_gu = hb_codec::matmul_t(&hq, &dn, w, inter);
                            let y_dn = hb_codec::matmul_t(&h, &dq, w, inter);
                            let y_both = hb_codec::matmul_t(&hq, &dq, w, inter);
                            let (e0, p) = weighed(&y_gu, &y, w, &g);
                            let (e1, _) = weighed(&y_dn, &y, w, &g);
                            let (e2, _) = weighed(&y_both, &y, w, &g);
                            rows.push(Row {
                                expert: e,
                                tokens: taken[e].len(),
                                measured: meas.len(),
                                bits,
                                rounding: name.clone(),
                                power: p,
                                err: [e0, e1, e2],
                                werr: [wrel(&gq, &gu), wrel(&dq, &dn)],
                            });
                        }
                    }
                    Ok(rows)
                })();
                match r {
                    Ok(x) => out.lock().expect("a worker panicked").extend(x),
                    Err(x) => {
                        *failed.lock().expect("a worker panicked") = Some(Error(format!("block {} expert {e}: {}", l.block, x.msg)));
                        return;
                    }
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().expect("a worker panicked") {
        return Err(e);
    }
    let mut v = out.into_inner().expect("a worker panicked");
    v.sort_by(|a, b| (a.expert, a.bits, &a.rounding).cmp(&(b.expert, b.bits, &b.rounding)));
    Ok(v)
}

/// A rounding by its name in the study: `nearest`; `weighted` (nearest, `gate_up`'s codebooks weighted by its inputs' moment's diagonal); `gptq` (both
/// matrices); `gptq-gu` (`gate_up` alone, `down` to nearest); `gptq-dN` / `gptq-gN` (`down`'s / `gate_up`'s damping N percent of its mean diagonal).
fn variant<'a>(name: &str, hi: &'a [f64], ha: &'a [f64], book: &'a [f32], down_ok: bool) -> Result<Rounding<'a>> {
    let gptq = Rounding { inputs: Some(hi), acts: down_ok.then_some(ha), ..Rounding::default() };
    match name {
        "nearest" => return Ok(Rounding::default()),
        "weighted" => return Ok(Rounding { book_wt: Some(book), ..Rounding::default() }),
        _ => {}
    }
    let mut parts = name.split('-');
    if parts.next() != Some("gptq") {
        return err(format!("rounding {name}: nearest, weighted, or gptq with -gu, -dN, -gN, -pN parts"));
    }
    let mut how = gptq;
    for part in parts {
        let pct = |s: &str| s.parse::<f64>().map(|v| v / 100.0).map_err(|_| Error(format!("rounding {name}: {part}")));
        match part {
            "gu" => how.acts = None,
            p if p.starts_with('d') => how.damp.1 = pct(&p[1..])?,
            p if p.starts_with('g') => how.damp.0 = pct(&p[1..])?,
            // (the prior's tokens: taken by `prior_of`)
            p if p.starts_with('p') => {}
            _ => return err(format!("rounding {name}: {part} (gu, dN, gN or pN)")),
        }
    }
    Ok(how)
}

/// The tokens of the layer's moment beside an expert's that a rounding's name asks (`-pN`), else the packer's.
fn prior_of(name: &str) -> f64 {
    name.split('-').skip(1).find_map(|p| p.strip_prefix('p').and_then(|n| n.parse::<f64>().ok())).unwrap_or(hb_pack::PRIOR_TOKENS)
}

/// `hbstudy fake`: see the module's words.
pub fn fake(model: &str, usage: &Path, out: &Path, plan: &Plan, threads: usize) -> Result<()> {
    let t0 = std::time::Instant::now();
    let source = io(glyd_gpu::save::Source::find(model))?;
    let (d, _) = describe_dir_of(&source.dir, &ModelConfig::load(&source.dir)?)?;
    let layers = hb_pack::moe_layers(&d)?;
    let used = hb_codec::Usage::parse(&io(std::fs::read_to_string(usage))?)?;
    let ck = io(Checkpoint::open(&source.dir))?;
    if out.exists() {
        return err(format!("{}: there already", out.display()));
    }
    io(std::fs::create_dir_all(out))?;
    let skip = hb_pack::expert_tensors(&ck, &layers, &d.scales);
    hb_pack::copy_rest(&ck, out, &skip)?;
    hb_pack::copy_files(&source.dir, out)?;
    let inputs = inputs_dir(usage);
    // (`-awq` on a rounding's name: each `gate_up`'s input channel scaled by its importance before the rotation (AWQ's idea), the inputs by its inverse)
    let awq = plan.rounding.ends_with("awq");
    let base = plan.rounding.trim_end_matches("-awq").to_string();
    let base = if base == "awq" { "nearest".to_string() } else { base };
    let gptq = base.starts_with("gptq") || base == "weighted" || awq;
    let mut map: Vec<(String, String)> = Vec::new();
    let (mut coded, mut kept) = (0usize, 0usize);
    for l in &layers {
        let counts = &used.layer(l.block).ok_or_else(|| Error(format!("no counts of block {}", l.block)))?.counts;
        let by_use = hb_codec::bits_by_use(counts, plan.share);
        let in_layers = plan.layers.is_none_or(|(a, b)| (a..=b).contains(&l.layer));
        let mlp = mlp_of(&d, l.block)?;
        let act = |f: &[f32]| crate::runtime::reference::ffn::activated(&mlp, f);
        let inp = match gptq && in_layers {
            true => Some(read_kept(&inputs, l.layer, usize::MAX)?.ok_or_else(|| Error(format!("{}: no inputs of layer {}", inputs.display(), l.layer)))?),
            false => None,
        };
        let (gu0, _, w) = hb_pack::expert_f32(&ck, &l.gate_up, 0, &d.scales)?;
        let (_, _, inter) = hb_pack::expert_f32(&ck, &l.down, 0, &d.scales)?;
        drop(gu0);
        let rot = block_of(w).ok_or_else(|| Error(format!("width {w}")))?;
        let s = signs(l.block, w);
        // (AWQ's scales: s_j = E[x_j^2]^(1/4), their geometric mean 1; the kept inputs divided by them)
        let col: Option<Vec<f32>> = match (awq, &inp) {
            (true, Some(i)) => {
                let t = i.tokens().max(1);
                let ms: Vec<f64> = (0..w).map(|j| (0..t).map(|r| (i.x[r * w + j] as f64).powi(2)).sum::<f64>() / t as f64 + 1e-12).collect();
                let logm = ms.iter().map(|m| m.ln() / 4.0).sum::<f64>() / w as f64;
                Some(ms.iter().map(|m| (m.ln() / 4.0 - logm).exp() as f32).collect())
            }
            _ => None,
        };
        let inp = match (inp, &col) {
            (Some(mut i), Some(c)) => {
                i.x.chunks_exact_mut(w).for_each(|r| r.iter_mut().zip(c).for_each(|(v, sc)| *v /= sc));
                Some(i)
            }
            (i, _) => i,
        };
        let taken = inp.as_ref().map(|i| hb_codec::tokens_by_expert(&i.ids, &i.wts, i.k, l.experts));
        let layer_h = inp.as_ref().map(|i| hb_codec::layer_moment(&i.x, w, &s, rot, 1 << 15));
        let book_wt: Option<Vec<f32>> = match (base.as_str(), &layer_h) {
            ("weighted", Some(h)) => Some((0..w).map(|j| h[j * w + j] as f32).collect()),
            _ => None,
        };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let done = std::sync::Mutex::new(vec![None; l.experts]);
        let failed: std::sync::Mutex<Option<Error>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..threads.clamp(1, l.experts) {
                sc.spawn(|| loop {
                    let e = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if e >= l.experts || failed.lock().is_ok_and(|f| f.is_some()) {
                        return;
                    }
                    let r = (|| -> Result<(Vec<f32>, Vec<f32>, bool)> {
                        let (gu0, _, _) = hb_pack::expert_f32(&ck, &l.gate_up, e, &d.scales)?;
                        let (dn, _, _) = hb_pack::expert_f32(&ck, &l.down, e, &d.scales)?;
                        let bits = plan.bits.unwrap_or(by_use[e]);
                        if !in_layers || plan.experts_at.is_some_and(|b| b != by_use[e]) {
                            return Ok((gu0, dn, false));
                        }
                        let mut gu = gu0.clone();
                        if let Some(c) = &col {
                            gu.chunks_exact_mut(w).for_each(|r| r.iter_mut().zip(c).for_each(|(v, sc)| *v *= sc));
                        }
                        let moments = match (&inp, &taken) {
                            (Some(i), Some(t)) if base.starts_with("gptq") => {
                                hb_codec::expert_moments(&i.x, &t[e], &gu, w, &s, rot, &act, layer_h.as_deref(), prior_of(&base))
                            }
                            _ => (Vec::new(), Vec::new()),
                        };
                        let down_ok = taken.as_ref().is_some_and(|t| t[e].len() >= plan.least_down);
                        let how = variant(&base, &moments.0, &moments.1, book_wt.as_deref().unwrap_or(&[]), down_ok)?;
                        let c = hb_codec::code_expert_rows(&gu, &dn, w, inter, &s, rot, bits, &how)?;
                        let (mut gq, dq) = decoded(&c, w, inter, &s, rot);
                        if let Some(cs) = &col {
                            gq.chunks_exact_mut(w).for_each(|r| r.iter_mut().zip(cs).for_each(|(v, sc)| *v /= sc));
                        }
                        let gu = gu0;
                        Ok(match plan.only.as_deref() {
                            Some("gate_up") => (gq, dn, true),
                            Some("down") => (gu, dq, true),
                            _ => (gq, dq, true),
                        })
                    })();
                    match r {
                        Ok(x) => done.lock().expect("a coder panicked")[e] = Some(x),
                        Err(x) => {
                            *failed.lock().expect("a coder panicked") = Some(Error(format!("block {} expert {e}: {}", l.block, x.msg)));
                            return;
                        }
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().expect("a coder panicked") {
            return Err(e);
        }
        let all: Vec<(Vec<f32>, Vec<f32>, bool)> = done.into_inner().expect("a coder panicked").into_iter().map(|x| x.expect("every expert")).collect();
        coded += all.iter().filter(|x| x.2).count();
        kept += all.iter().filter(|x| !x.2).count();
        // (the layer's expert tensors in the release's names, shapes and dtype)
        let file = format!("fq-experts-{:04}.safetensors", l.block);
        let mut owned: Vec<(String, String, Vec<u64>, Vec<u8>)> = Vec::new();
        for (x, pick) in [(&l.gate_up, 0usize), (&l.down, 1)] {
            let rows_of_e = |e: usize| if pick == 0 { &all[e].0 } else { &all[e].1 };
            match x {
                Experts::Stacked(n) => {
                    let (_, t) = ck.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
                    let vals: Vec<f32> = (0..l.experts).flat_map(|e| rows_of_e(e).iter().copied()).collect();
                    owned.push((n.clone(), t.dtype.clone(), t.shape.clone(), encode(&vals, &t.dtype)?));
                }
                Experts::Each(v) => {
                    for (e, names) in v.iter().enumerate() {
                        let vals = rows_of_e(e);
                        let mut at = 0usize;
                        for n in names {
                            let (_, t) = ck.get(n).ok_or_else(|| Error(format!("no tensor {n}")))?;
                            let count: usize = t.shape.iter().product::<u64>() as usize;
                            owned.push((n.clone(), t.dtype.clone(), t.shape.clone(), encode(&vals[at..at + count], &t.dtype)?));
                            at += count;
                        }
                    }
                }
            }
        }
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = owned.iter().map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.clone(), &b[..])).collect();
        crate::pack::write_safetensors(&out.join(&file), &[("format", "pt".to_string())], &tensors)?;
        map.extend(owned.iter().map(|o| (o.0.clone(), file.clone())));
        eprintln!("layer {}: {} experts of {w} x {inter} ({:.0} s)", l.layer, l.experts, t0.elapsed().as_secs_f64());
    }
    // (the index: the copied tensors' and the experts')
    let idx = out.join("model.safetensors.index.json");
    let v = json::parse(&io(std::fs::read_to_string(&idx))?).map_err(|e| Error(format!("{}: {e}", idx.display())))?;
    let mut wm: Vec<(String, Value)> = v.get("weight_map").and_then(Value::as_object).map(|o| o.to_vec()).unwrap_or_default();
    wm.extend(map.into_iter().map(|(n, f)| (n, Value::from(f.as_str()))));
    let index = Value::Object(vec![("metadata".into(), Value::Object(vec![])), ("weight_map".into(), Value::Object(wm))]);
    io(std::fs::write(&idx, json::to_compact(&index)))?;
    eprintln!("{}: {coded} experts coded, {kept} exact ({:.0} s)", out.display(), t0.elapsed().as_secs_f64());
    Ok(())
}

fn encode(v: &[f32], dtype: &str) -> Result<Vec<u8>> {
    match dtype {
        "BF16" => Ok(v.iter().flat_map(|&x| hb_codec::bf16(x).to_le_bytes()).collect()),
        "F32" => Ok(v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        d => err(format!("experts of {d}: the study writes BF16 or F32")),
    }
}

/// `hbstudy ...` (devcmd).
pub fn cmd(sub: &str, model: &str, usage: &Path, out: Option<&Path>, plan: &Plan, eval: usize, threads: usize) -> Result<()> {
    match sub {
        "errors" => errors(model, usage, plan, eval, threads, out),
        "fake" => fake(model, usage, out.ok_or_else(|| Error("hbstudy fake MODEL USAGE OUT".into()))?, plan, threads),
        other => err(format!("hbstudy {other}: errors or fake")),
    }
}
