//! `glyd-engine hoppercheck CASE --dir DIR [--level wren] [--rows 256,512,1024,1100+100,2048] [--layers-every N (12)] [--reps N (9)] [--pairs N (48)]`: the experts of a pass of many rows on Hopper
//! (src/experts_hopper.rs) beside today's other route (the step products, or the experts' one launch), on what a model computes with: its text, its router's choices, its activations and its weights. A pass of each count of rows is run and what the experts of each
//! N-th layer were given is kept; then both ways compute the same call. For each: the time of the two products, kernel by kernel, and for a sample of pairs how far every output is from the exact product (summed in
//! fp64 from the weights as the pack holds them; a first product with its gate's activation in it from the exact gate and up). The router's launches are timed too, by themselves. `A+B` rows: a prompt's A rows and in the same call B rows from further on in another text, as the rows of replies come
//! beside a prompt, each kind with its own sample and distance. Then the rows alone, a few at a time, by the same kernels: the same bits as beside all the others.
//!
//! It ends red where these kernels took no call, where a sum is further from the exact one than twice the step products' or `BOUND`, or where a row's bits follow the rows beside it. A development build's
//! GLYD_ENGINE_EXPERTS_HOPPER_PLANT=1 leaves activations out of a call of many pairs, which it has to see.

use crate::args::Args;
use crate::dev::Buf;
use crate::dynamic::Opts;
use crate::experts_hopper;
use crate::ffi::{err, Error, Lib, Result};
use crate::moe::{MoeLayer, MoeScratch};
use crate::moe_rows::Down;
use glyd_gpu::pack::{unpack_int4, unpack_int5, unpack_int6, unpack_rows, Tiered};
use std::path::Path;

/// How far a pair's sums may be from the exact ones, by the root of their mean squares, over what the rounding to bf16 leaves: the second product's, which are fp32.
const BOUND: f64 = 2e-5;

fn f(w: u16) -> f32 {
    f32::from_bits((w as u32) << 16)
}

/// The bf16 nearest to a value, ties to even.
fn nearest(x: f64) -> u16 {
    let b = (x as f32).to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// One way's outputs of a call: the first product's rows before their activation, the activation's, the pairs' sums, and each kernel's launches and microseconds.
struct Way {
    up: Vec<u16>,
    a: Vec<u16>,
    part: Vec<f32>,
    took: bool,
    us: Vec<(String, f64)>,
}

/// The call of `t` rows by one way, `reps` times: `x`, and the choices in the scratch.
#[allow(clippy::too_many_arguments)]
fn way(e: &crate::dynamic::Dyn, lib: &Lib, l: &MoeLayer, sc: &MoeScratch, x: u64, t: usize, reps: usize, on: bool) -> Result<Way> {
    let (pairs, inter, hid, s) = (t * l.cfg.router.top_k, l.cfg.inter, l.cfg.hidden, e.dev.stream);
    let sums = if matches!(l.w.down, Down::Rows(_)) { &sc.part } else { sc.weighted() };
    experts_hopper::force(Some(on));
    let run = |reps: usize| -> Result<Way> {
        let before = experts_hopper::taken();
        let y = Buf::zeroed(t * hid * 2)?;
        // SAFETY: the layer's buffers are live while `e` is; the scratch and y hold `t` rows; read after a synchronize.
        unsafe { l.first_product(lib, sc, s, x, t)? };
        e.dev.sync()?;
        let mut up = vec![0u16; pairs * first_row(l)];
        sc.a.read(0, &mut up)?;
        if reps > 0 {
            crate::dev::kprof_start();
        }
        for _ in 0..reps.max(1) {
            // SAFETY: as above.
            unsafe { l.experts_products(lib, sc, s, x, t, y.ptr, None, 1)? };
        }
        let us = if reps > 0 { crate::dev::kprof_stop().into_iter().map(|(name, n, us)| (name, us / n.max(1) as f64)).collect() } else { Vec::new() };
        e.dev.sync()?;
        let (mut a, mut part) = (vec![0u16; pairs * inter], vec![0f32; pairs * hid]);
        l.rows(sc).read(0, &mut a)?;
        sums.read(0, &mut part)?;
        Ok(Way { up, a, part, took: experts_hopper::taken() > before, us })
    };
    let mut r = run(reps);
    if !on {
        // (timed as a pass of today's takes them; the values by the step products, whose bits the experts' one launch has too and which leave each pair's sums at its own place)
        crate::experts_core::force(Some(false));
        let steps = run(0);
        crate::experts_core::force(None);
        r = r.and_then(|r| steps.map(|s| Way { us: r.us, ..s }));
    }
    experts_hopper::force(None);
    r
}

/// The values the first product writes a pair: the activation's where it is applied in it.
fn first_row(l: &MoeLayer) -> usize {
    if l.cfg.fused() != 0 {
        l.cfg.inter
    } else {
        l.w.up.rows
    }
}

/// An expert's two matrices as their packs decode them: the first [outputs, hidden], the second's transpose [inter, hidden].
fn weights(l: &MoeLayer, expert: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let (inter, hid, up) = (l.cfg.inter, l.cfg.hidden, &l.w.up);
    let read = |[data, scales]: [u64; 2], ds: u64, ss: u64, tag: u32, rows: usize, cols: usize| -> Result<Tiered> {
        let (mut a, mut b) = (vec![0u8; ds as usize], vec![0u8; ss as usize]);
        // SAFETY: an expert's bytes of the stack's live buffers.
        unsafe {
            crate::dev::read_dev(data + expert as u64 * ds, &mut a)?;
            crate::dev::read_dev(scales + expert as u64 * ss, &mut b)?;
        }
        Ok(Tiered { rows, cols, data: a, blocks: b, block_base: vec![0; rows / 64 * (cols / 16) + 1], tiers: [tag << 24, 0, 0] })
    };
    let blocks = |st: &crate::moe::ExpertStack, cols: usize| -> Result<Vec<u16>> {
        let t = read(st.buffers(), st.data_stride, st.scale_stride, st.tag, st.rows, cols)?;
        let mut m = vec![0u16; st.rows * cols];
        if !(unpack_int4(&t, &mut m) || unpack_int5(&t, &mut m) || unpack_int6(&t, &mut m)) {
            return err(format!("expert {expert}: a pack of tag {} is not unpacked", st.tag));
        }
        Ok(m)
    };
    let u = blocks(up, hid)?;
    let v = match &l.w.down {
        Down::Rows(d) => {
            let mut v = vec![0u16; inter * hid];
            if !unpack_rows(&read(d.buffers(), d.data_stride, d.scale_stride, d.tag, inter, hid)?, &mut v) {
                return err(format!("expert {expert}: a pack by rows of tag {} is not unpacked", d.tag));
            }
            v
        }
        Down::Block(d) => {
            let m = blocks(d, inter)?;
            (0..inter * hid).map(|i| m[i % hid * inter + i / hid]).collect()
        }
    };
    Ok((u.into_iter().map(f).collect(), v.into_iter().map(f).collect()))
}

/// The gate's activation, as the first product applies it (1: SiLU, 2: GELU by tanh).
fn gated(act: i64, x: f64) -> f64 {
    if act == 1 {
        x / (1.0 + (-x).exp())
    } else {
        0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh())
    }
}

/// What a way's outputs are from the exact ones: the squares of the differences and of the exact values, the outputs that are not the exact value's nearest bf16 (the first product's), and how many.
#[derive(Default, Clone, Copy)]
struct Off {
    d2: f64,
    e2: f64,
    other: usize,
    n: usize,
    worst: f64,
}

impl Off {
    fn add(&mut self, got: f64, exact: f64, other: bool) {
        self.d2 += (got - exact) * (got - exact);
        self.e2 += exact * exact;
        self.other += other as usize;
        self.n += 1;
        self.worst = self.worst.max((got - exact).abs());
    }

    fn rel(&self) -> f64 {
        (self.d2 / self.e2.max(1e-300)).sqrt()
    }
}

/// The tokens read before the rows that come beside a prompt's (`A+B`).
const LEAD: usize = 512;

/// The launches of the layer's router for `t` rows of `x`, `reps` times: each kernel's microseconds.
fn routed(e: &crate::dynamic::Dyn, l: &MoeLayer, sc: &MoeScratch, x: u64, t: usize, reps: usize) -> Result<Vec<(String, f64)>> {
    if reps == 0 {
        return Ok(Vec::new());
    }
    // (a router that reads other rows than the experts do: rows of zeros, whose logits take as long)
    let width = l.cfg.router_hidden;
    let zeros = Buf::zeroed(if width == l.cfg.hidden { 16 } else { t * width * 2 })?;
    let x = if width == l.cfg.hidden { x } else { zeros.ptr };
    crate::dev::kprof_start();
    // SAFETY: the layer's buffers are live while `e` is; x holds `t` rows; the scratch is made for them.
    let ran = (0..reps).try_for_each(|_| unsafe { l.route(sc, e.dev.stream, x, width, t) });
    let us = crate::dev::kprof_stop().into_iter().map(|(name, n, us)| (name, us / n.max(1) as f64)).collect();
    ran?;
    e.dev.sync()?;
    Ok(us)
}

/// The router's choices for `t` rows of `x` and their logits, by today's kernel or by Hopper's.
fn choices(e: &crate::dynamic::Dyn, l: &MoeLayer, sc: &MoeScratch, x: u64, t: usize, on: bool) -> Result<(Vec<i64>, Vec<f32>)> {
    experts_hopper::force(Some(on));
    // SAFETY: the layer's buffers are live while `e` is; x holds `t` rows; the scratch is made for them.
    let ran = unsafe { l.route(sc, e.dev.stream, x, l.cfg.hidden, t) };
    experts_hopper::force(None);
    ran?;
    e.dev.sync()?;
    let (mut ids, mut logits) = (vec![0i64; t * l.cfg.router.top_k], vec![0f32; t * l.cfg.experts]);
    sc.ids.read(0, &mut ids)?;
    sc.logits.read(0, &mut logits)?;
    Ok((ids, logits))
}

/// What each layer's experts are given in the last of a sequence's passes, `passes` read one after another from an empty cache.
fn given(e: &mut crate::dynamic::Dyn, passes: &[&[u32]]) -> Result<Vec<experts_hopper::Given>> {
    e.reset()?;
    let mut last = Vec::new();
    for tokens in passes {
        experts_hopper::record(true);
        let ran = e.prefill(tokens);
        last = experts_hopper::recorded();
        experts_hopper::record(false);
        ran?;
        if let Some(g) = last.iter().find(|g| g.t != tokens.len()) {
            return err(format!("a layer's call of {} rows, of a pass of {}", g.t, tokens.len()));
        }
    }
    Ok(last)
}

/// `glyd-engine hoppercheck` (above): whether all of it held.
pub fn run(a: &Args) -> Result<bool> {
    let case = a.need(1, "CASE")?;
    let level = a.flag("level").unwrap_or("wren");
    let dir = a.flag("dir").ok_or_else(|| Error("--dir DIR: the model's directory".into()))?;
    let number = |r: &str| r.parse::<usize>().ok().filter(|&n| n > 0).ok_or_else(|| Error(format!("--rows {r}: rows, or rows+rows")));
    let rows: Vec<(usize, usize)> = a
        .flag("rows")
        .unwrap_or("256,512,1024,1100+100,2048")
        .split(',')
        .map(|r| r.split_once('+').map_or_else(|| Ok((number(r)?, 0)), |(p, b)| Ok((number(p)?, number(b)?))))
        .collect::<Result<_>>()?;
    let (every, reps, sample) = (a.num("layers-every", 12usize)?.max(1), a.num("reps", 9usize)?, a.num("pairs", 48usize)?);
    let most = rows.iter().map(|&(p, b)| p + b).max().unwrap_or(1);
    let o = Opts { ctx: most + 64 + LEAD, chunk: most.max(LEAD), part: 0, graph: false, device: 0, layout: crate::logits::level_layout(level)? };
    let mut e = crate::logits::load_dyn(case, Path::new(dir), &o, level)?;
    let text: Vec<u32> = crate::tok::Tok::load(Path::new(dir))?.encode(crate::quality::PARAGRAPHS)?;
    if text.len() < 2 * most + LEAD {
        return err(format!("--rows {most}: the text has {} tokens", text.len()));
    }
    println!("{case} {level} on {}: a pass of a text's first tokens, its router's choices and its rows; microseconds a launch, each alone on the stream ({reps} times)", e.dev.name);
    let (mut ok, mut calls) = (true, 0);
    for &(prompt, beside) in &rows {
        let t = prompt + beside;
        let mut seen = given(&mut e, &[&text[..prompt]])?;
        if beside > 0 {
            // (from further on in the text, with what comes before them read in a pass of its own)
            let at = text.len() - beside;
            for (g, b) in seen.iter_mut().zip(given(&mut e, &[&text[at - LEAD..at], &text[at..]])?) {
                g.t += b.t;
                g.x.extend(b.x);
                g.ids.extend(b.ids);
                g.wts.extend(b.wts);
            }
        }
        let (lib, layers) = e.moe_cores();
        if seen.len() != layers.len() {
            return err(format!("{t} rows: {} layers' calls seen, of {}", seen.len(), layers.len()));
        }
        // (of the prompt's rows and of those beside it, by the step products and on Hopper)
        let (mut up, mut down) = ([[Off::default(); 2]; 2], [[Off::default(); 2]; 2]);
        let mut us: [std::collections::BTreeMap<String, (f64, usize)>; 2] = Default::default();
        let mut router: std::collections::BTreeMap<String, (f64, usize)> = Default::default();
        // the router's logits by Hopper's kernel against today's, and the rows whose set of experts is another one, of how many
        let (mut routes, mut moved) = (Off::default(), (0, 0));
        let (mut fullest, mut apart, mut alone, mut layers_seen) = (0, 0usize, 0usize, 0);
        for (l, call) in layers.iter().zip(&seen).step_by(every) {
            let (k, hid, inter) = (l.cfg.router.top_k, l.cfg.hidden, l.cfg.inter);
            let sc = MoeScratch::new(&e.dev, lib, &[l], t)?;
            let x = Buf::new(t * hid * 2)?;
            x.write(0, &call.x)?;
            let route = routed(&e, l, &sc, x.ptr, t, reps)?;
            sc.ids.write(0, &call.ids)?;
            sc.wts.write(0, &call.wts)?;
            if l.cfg.router_hidden == l.cfg.hidden && l.cfg.router.routers == 1 && l.cfg.router.zero == 0 {
                let (was, now) = (choices(&e, l, &sc, x.ptr, t, false)?, choices(&e, l, &sc, x.ptr, t, true)?);
                for (&a, &b) in was.1.iter().zip(&now.1) {
                    routes.add(b as f64, a as f64, false);
                }
                let set = |v: &[i64]| v.iter().copied().collect::<std::collections::BTreeSet<_>>();
                moved.0 += was.0.chunks(k).zip(now.0.chunks(k)).filter(|(a, b)| set(a) != set(b)).count();
                moved.1 += t;
                for n in [1, 48].into_iter().filter(|&n| n < t) {
                    for at in [0, (t - n) / 2, t - n] {
                        let few = choices(&e, l, &sc, x.ptr + (at * hid * 2) as u64, n, true)?;
                        apart += few.1.iter().zip(&now.1[at * l.cfg.experts..]).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        alone += few.1.len();
                    }
                }
                sc.ids.write(0, &call.ids)?;
                sc.wts.write(0, &call.wts)?;
            }
            for (name, u) in route {
                let v = router.entry(name).or_insert((0.0, 0));
                *v = (v.0 + u, v.1 + 1);
            }
            let ways = [way(&e, lib, l, &sc, x.ptr, t, reps, false)?, way(&e, lib, l, &sc, x.ptr, t, reps, true)?];
            ok &= !ways[0].took && ways[1].took;
            calls += ways[1].took as usize;
            layers_seen += 1;
            for (w, m) in ways.iter().zip(&mut us) {
                w.us.iter().for_each(|(name, u)| {
                    let v = m.entry(name.clone()).or_default();
                    *v = (v.0 + u, v.1 + 1);
                });
            }
            // the plan's order: by expert, a pair's place among the choices
            let mut order: Vec<usize> = (0..t * k).filter(|&j| (0..l.cfg.experts as i64).contains(&call.ids[j])).collect();
            order.sort_by_key(|&j| (call.ids[j], j));
            let mut of = vec![0usize; l.cfg.experts];
            order.iter().for_each(|&j| of[call.ids[j] as usize] += 1);
            fullest = fullest.max(of.iter().copied().max().unwrap_or(0));
            // a sample of pairs, over the whole plan
            let mut held: Option<(usize, Vec<f32>, Vec<f32>)> = None;
            let of_kind = |kind: usize| -> Vec<usize> {
                let all: Vec<usize> = (0..order.len()).filter(|&i| (order[i] / k >= prompt) == (kind == 1)).collect();
                (0..sample.min(all.len())).map(|q| all[q * all.len() / sample.min(all.len())]).collect()
            };
            for (kind, i) in (0..2).flat_map(|kind| of_kind(kind).into_iter().map(move |i| (kind, i))) {
                let (j, expert) = (order[i], call.ids[order[i]] as usize);
                if held.as_ref().is_none_or(|h| h.0 != expert) {
                    let (u, d) = weights(l, expert)?;
                    held = Some((expert, u, d));
                }
                let (_, u, d) = held.as_ref().expect("read above");
                let row = &call.x[j / k * hid..(j / k + 1) * hid];
                let sum = |o: usize| -> f64 { u[o * hid..(o + 1) * hid].iter().zip(row).map(|(&w, &v)| w as f64 * f(v) as f64).sum() };
                let (act, wide) = (l.cfg.fused(), first_row(l));
                for o in 0..wide {
                    let exact = if act == 0 { sum(o) } else { gated(act, sum(o)) * sum(o + inter) };
                    for (w, off) in ways.iter().zip(&mut up[kind]) {
                        let got = w.up[i * wide + o];
                        off.add(f(got) as f64, exact, got != nearest(exact));
                    }
                }
                // (each way's second product from the activations it was given: they differ where the first product's rounding does)
                for (w, off) in ways.iter().zip(&mut down[kind]) {
                    let mut exact = vec![0f64; hid];
                    for (n, &v) in w.a[i * inter..(i + 1) * inter].iter().enumerate().filter(|(_, &v)| v & 0x7fff != 0) {
                        exact.iter_mut().zip(&d[n * hid..(n + 1) * hid]).for_each(|(s, &w)| *s += f(v) as f64 * w as f64);
                    }
                    // (a block layout's sums are times the pair's weight)
                    let by = if matches!(l.w.down, Down::Rows(_)) { 1.0 } else { call.wts[j] as f64 };
                    exact.iter().zip(&w.part[j * hid..(j + 1) * hid]).for_each(|(&e, &g)| off.add(g as f64, e * by, false));
                }
            }
            // rows alone and a few at a time by the same kernels, against the same rows beside all the others: every sum's bits
            for n in [1, 3, 48, beside].into_iter().filter(|&n| n > 0 && n < t) {
                for at in [0, (t - n) / 2, t - n] {
                    sc.ids.write(0, &call.ids[at * k..(at + n) * k])?;
                    sc.wts.write(0, &call.wts[at * k..(at + n) * k])?;
                    let few = way(&e, lib, l, &sc, x.ptr + (at * hid * 2) as u64, n, 0, true)?;
                    ok &= few.took;
                    for (j, id) in call.ids[at * k..(at + n) * k].iter().enumerate().filter(|(_, id)| (0..l.cfg.experts as i64).contains(id)) {
                        let _ = id;
                        let (one, all) = (&few.part[j * hid..(j + 1) * hid], &ways[1].part[(at * k + j) * hid..(at * k + j + 1) * hid]);
                        apart += one.iter().zip(all).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                        alone += hid;
                    }
                }
            }
        }
        println!("{prompt} rows of a prompt and {beside} beside, {layers_seen} layers, at most {fullest} pairs an expert:");
        for (name, m) in ["the router", "today's products", "on Hopper"].iter().zip([&router, &us[0], &us[1]]) {
            let all: f64 = m.values().map(|v| v.0 / v.1 as f64).sum();
            println!("  {name:<18} {all:8.1} us: {}", m.iter().map(|(n, v)| format!("{n} {:.1}", v.0 / v.1 as f64)).collect::<Vec<_>>().join(", "));
        }
        for (rows_of, kind) in [("the prompt's rows", 0), ("the rows beside", 1)].into_iter().take(1 + usize::from(beside > 0)) {
            for (what, off, bf) in [("first", &up[kind], true), ("second", &down[kind], false)] {
                let held = off[1].rel() <= if bf { off[0].rel() * 2.0 } else { BOUND } && off[1].n > 0;
                ok &= held;
                let others = |o: &Off| if bf { format!(" ({:.3}% not its nearest bf16)", 100.0 * o.other as f64 / o.n.max(1) as f64) } else { String::new() };
                println!(
                    "  {} {rows_of}, {what} product against the exact one, {} outputs: today's {:.3e} off{}, on Hopper {:.3e}{}; the furthest {:.3e} and {:.3e}",
                    if held { "ok  " } else { "FAIL" },
                    off[1].n,
                    off[0].rel(),
                    others(&off[0]),
                    off[1].rel(),
                    others(&off[1]),
                    off[0].worst,
                    off[1].worst
                );
            }
        }
        if moved.1 > 0 {
            let held = routes.rel() <= BOUND;
            ok &= held;
            println!(
                "  {} the router's logits on Hopper {:.3e} off today's, the furthest {:.3e}; {} of {} rows take another set of experts",
                if held { "ok  " } else { "FAIL" },
                routes.rel(),
                routes.worst,
                moved.0,
                moved.1
            );
        }
        ok &= apart == 0 && alone > 0;
        println!(
            "  {} rows alone, 3, 48 and all those beside at a time against the {t}: {apart} of {alone} sums have other bits",
            if apart == 0 && alone > 0 { "ok  " } else { "FAIL" }
        );
    }
    println!("{}: {calls} layers' calls took the kernels", if ok && calls > 0 { "HOPPER PASS" } else { "HOPPER FAIL" });
    Ok(ok && calls > 0)
}
