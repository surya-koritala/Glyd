//! Parts of `moecheck` for rows whose scores are not numbers, beside ordinary ones: what the router, the experts' sums and the indexers' pick give such a row, and that every other row keeps its bits.

use super::{floats, rd, up_bf, up_f32, Case, Fmt, Rng, Tally};
use crate::dev::{Buf, Dev};
use crate::ffi::{Lib, Result};
use crate::gpu_ops::GpuOps;
use crate::launch;
use crate::moe::{MoeKern, MoeLayer, MoeScratch, Router, Scoring};
use crate::moe_ref::scores;

/// A NaN of either sign, as bits.
const NAN: [u32; 2] = [0x7fc0_0000, 0xffc0_0000];

/// A line of the check: what it is of, and what was not as it has to be (none: it passed).
pub(super) fn say(tally: &mut Tally, name: String, wrong: &[String]) {
    if wrong.is_empty() {
        println!("ok   {name}");
    } else {
        println!("FAIL {name}: {}", wrong.join("; "));
        tally.failed.push(name);
    }
}

/// The rows of two buffers of rows of `w` values that differ.
fn apart<T: PartialEq>(a: &[T], b: &[T], w: usize) -> Vec<usize> {
    a.chunks(w).zip(b.chunks(w)).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect()
}

/// What is wrong with the experts `ids` a token of these logits took: by the router's own rule they are the largest scores that are numbers above minus infinity, each expert once, and -1 where there
/// are no more. (An expert whose score is within 1e-6 of the one the rule takes may stand for it: the host's exponentials and the GPU's differ in the last place.)
fn taken(r: &Router, logits: &[f32], bias: Option<&[f32]>, ids: &[i64]) -> Option<String> {
    let mut rank = scores(r, logits);
    // (a softmax's choice takes no bias: src/moe_ref.rs `route`)
    if let Some(b) = bias.filter(|_| !matches!(r.scoring, Scoring::Softmax | Scoring::SoftmaxChosen)) {
        rank.iter_mut().zip(b).for_each(|(v, b)| *v += b);
    }
    let mut order: Vec<usize> = (0..rank.len()).filter(|&e| rank[e] > f32::NEG_INFINITY).collect();
    order.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));
    let fits = |c: usize, id: i64| match order.get(c) {
        Some(&e) => id >= 0 && (id as usize) < rank.len() && !ids[..c].contains(&id) && (rank[id as usize] - rank[e]).abs() <= 1e-6 * rank[e].abs(),
        None => id == -1,
    };
    let good = ids.len() == r.top_k && ids.iter().enumerate().all(|(c, &id)| fits(c, id));
    (!good).then(|| format!("takes {ids:?}, where its scores leave {:?}", order.iter().take(r.top_k).collect::<Vec<_>>()))
}

/// `t` tokens through a layer, then again with the first one's logits all NaN and, where there are more, the last one's holding one +inf: each of the two takes what the router's own scores leave
/// (none where a softmax makes every one a NaN), a token that takes no expert has a sum of zero, and every other token keeps its experts, its weights and its sum bit for bit.
#[allow(clippy::too_many_arguments)]
pub(super) fn tokens(dev: &Dev, lib: &Lib, layer: &MoeLayer, sc: &MoeScratch, c: &Case, f: &Fmt, t: usize, r: &mut Rng, tally: &mut Tally) -> Result<()> {
    let (cfg, s) = (&layer.cfg, dev.stream);
    let (e, k, hr, hid) = (cfg.experts, cfg.router.top_k, cfg.router_hidden, cfg.hidden);
    let xr = r.uni(t * hr, -2.0, 2.0);
    let xe = if hr == hid { xr.clone() } else { r.uni(t * hid, -2.0, 2.0) };
    let (xr_b, xe_b, y) = (up_bf(&xr)?, up_bf(&xe)?, Buf::new(t * hid * 2)?);
    let kern = MoeKern::load(dev)?;
    let (bias_at, escale_at) = (layer.w.bias.as_ref().map_or(0, |b| b.ptr), layer.w.escale.as_ref().map_or(0, |b| b.ptr));
    let through = |route: bool| -> Result<(Vec<i64>, Vec<f32>, Vec<u16>)> {
        // (what was in the sum's buffer is not zero)
        y.fill_async(0x3c, s)?;
        // SAFETY: the layer's buffers and these, of the sizes its calls read and write.
        unsafe {
            match route {
                true => layer.route(sc, s, xr_b.ptr, hr, t)?,
                false => kern.select(s, sc.logits.ptr, bias_at, escale_at, sc.ids.ptr, sc.wts.ptr, t, e, k, &cfg.router)?,
            }
            layer.experts(lib, sc, s, xe_b.ptr, t, y.ptr)?;
        }
        dev.sync()?;
        Ok((rd(&sc.ids, t * k)?, rd(&sc.wts, t * k)?, rd(&y, t * hid)?))
    };
    let plain = through(true)?;
    let mut logits: Vec<f32> = rd(&sc.logits, t * e)?;
    logits[..e].iter_mut().enumerate().for_each(|(i, l)| *l = f32::from_bits(NAN[i % 2]));
    let odd: Vec<usize> = if t > 1 { vec![0, t - 1] } else { vec![0] };
    if t > 1 {
        logits[(t - 1) * e + e / 3] = f32::INFINITY;
    }
    sc.logits.write(0, &logits)?;
    let got = through(false)?;
    let bias: Option<Vec<f32>> = layer.w.bias.as_ref().map(|b| rd(b, e)).transpose()?;
    let mut wrong = Vec::new();
    for &o in &odd {
        let (ids, wts) = (&got.0[o * k..(o + 1) * k], &got.1[o * k..(o + 1) * k]);
        wrong.extend(taken(&cfg.router, &logits[o * e..(o + 1) * e], bias.as_deref(), ids).map(|w| format!("token {o} {w}")));
        if ids.iter().zip(wts).any(|(&i, &w)| i < 0 && w != 0.0) {
            wrong.push(format!("token {o}: a choice of no expert weighs something"));
        }
        if ids.iter().all(|&i| i < 0) && got.2[o * hid..(o + 1) * hid].iter().any(|&v| v != 0) {
            wrong.push(format!("token {o} takes no expert and its sum is not zero"));
        }
    }
    let others = |mut rows: Vec<usize>| {
        rows.retain(|i| !odd.contains(i));
        rows
    };
    let word = |w: &f32| w.to_bits();
    let (a, b): (Vec<u32>, Vec<u32>) = (plain.1.iter().map(word).collect(), got.1.iter().map(word).collect());
    for (what, rows) in [("experts", apart(&plain.0, &got.0, k)), ("weights", apart(&a, &b, k)), ("sums", apart(&plain.2, &got.2, hid))] {
        let rows = others(rows);
        if !rows.is_empty() {
            wrong.push(format!("the {what} of {} ordinary tokens have other bits, the first token {}", rows.len(), rows[0]));
        }
    }
    say(tally, format!("{} {} T={t}: tokens whose router scores are not numbers beside {} ordinary ones", c.name, f.name, t - odd.len()), &wrong);
    Ok(())
}

/// The sum of experts kept in FP8 as released (`MoeKern::wsum`): a token without an expert has a sum of zero, one with a choice of no expert the sum of its others.
/// Held to the same sum over pairs that all have an expert, the ones left out at a weight of 0.
pub(super) fn sums(dev: &Dev, lib: &Lib, tally: &mut Tally) -> Result<()> {
    let (t, k, e, h, s) = (5usize, 4usize, 16usize, 2560usize, dev.stream);
    let pairs = t * k;
    let mut r = Rng(0x2026_1224_0000_0001);
    let rows = r.uni(pairs * h, -2.0, 2.0);
    let full: Vec<i64> = (0..pairs).map(|j| ((j / k * 5 + j % k * 3) % e) as i64).collect();
    // (token 1 takes none, token 3 not its third)
    let none = |j: usize| j / k == 1 || j == 3 * k + 2;
    let wts: Vec<f32> = (0..pairs).map(|j| if none(j) { 0.0 } else { r.f(0.1, 1.0) }).collect();
    let holes: Vec<i64> = full.iter().enumerate().map(|(j, &x)| if none(j) { -1 } else { x }).collect();
    let kern = MoeKern::load(dev)?;
    let sum = |ids: &[i64]| -> Result<Vec<u16>> {
        let (ids_b, wts_b, plan, inv, y) =
            (Buf::new(pairs * 8)?, up_f32(&wts)?, Buf::new((2 + 2 * e + pairs) * 4)?, Buf::new(pairs * 4)?, Buf::new(t * h * 2)?);
        ids_b.write(0, ids)?;
        y.fill_async(0x3c, s)?;
        // SAFETY: buffers of the sizes the plan and the sum read and write.
        unsafe { lib.moe_way(ids_b.ptr, pairs as i64, e as i64, plan.ptr, s)? };
        dev.sync()?;
        let p: Vec<i32> = rd(&plan, 2 + 2 * e + pairs)?;
        let routed = p[1 + e + p[0] as usize] as usize;
        // (each pair's row where the plan has it; a row of no pair is infinite)
        let mut placed = vec![f32::INFINITY; pairs * h];
        for (at, &j) in p[2 + 2 * e..][..routed].iter().enumerate() {
            placed[at * h..(at + 1) * h].copy_from_slice(&rows[j as usize * h..(j as usize + 1) * h]);
        }
        inv.write(0, &vec![pairs as i32 - 1; pairs])?;
        let placed = up_bf(&placed)?;
        // SAFETY: as above, `inv` in the rows.
        unsafe { kern.wsum(s, placed.ptr, plan.ptr, inv.ptr, ids_b.ptr, wts_b.ptr, y.ptr, t, k, e, h)? };
        dev.sync()?;
        rd(&y, t * h)
    };
    let (want, got) = (sum(&full)?, sum(&holes)?);
    let mut wrong = Vec::new();
    for i in apart(&want, &got, h) {
        wrong.push(format!("token {i} is {:?} and on, where its experts' sum is {:?}", floats(&got[i * h..][..2]), floats(&want[i * h..][..2])));
    }
    if want[h..2 * h].iter().any(|&v| v != 0) {
        wrong.push("a token of weights of 0 has a sum that is not zero".into());
    }
    say(tally, "the sum of FP8 experts of tokens with choices of no expert, beside ordinary ones".into(), &wrong);
    Ok(())
}

/// A score's place in the order of the pick (kernels/mla.cu `gm_key`): the floats' own, a NaN above or below all of them by its sign.
fn key(f: f32) -> u32 {
    let u = f.to_bits();
    if u >> 31 != 0 {
        !u
    } else {
        u | 1 << 31
    }
}

/// The indexers' pick (kernels/mla.cu `idx_pick`) of rows whose scores are not numbers beside ordinary ones: each row's largest `k` by the order of the bits, in the entries' order.
/// Among every entry, and with those of a score of minus infinity left out (`masked`), where a row may have fewer than `k`.
pub(super) fn picks(dev: &Dev, tally: &mut Tally) -> Result<()> {
    const MARK: i32 = -7;
    let (emax, k, s) = (1200usize, 8usize, dev.stream);
    let mut r = Rng(0x2026_1224_0000_0002);
    // (of a row: the entries whose score is a number, and how a NaN's sign goes by the entry)
    let (all, none): (fn(usize) -> bool, fn(usize) -> bool) = (|_| true, |_| false);
    type Form = (&'static str, fn(usize) -> bool, fn(usize) -> usize);
    let forms: [Form; 9] = [
        ("ordinary", all, |_| 0),
        ("every score a NaN", none, |_| 0),
        ("ordinary, few entries", all, |_| 0),
        ("every score a NaN of the other sign", none, |_| 1),
        ("ordinary, few entries", all, |_| 0),
        ("NaNs of both signs among numbers", |e| !e.is_multiple_of(3), |e| e / 3 % 2),
        ("NaNs of both signs and few numbers", |e| e % 400 == 1, |e| e / 3 % 2),
        ("ordinary", all, |_| 0),
        ("every score a NaN", none, |_| 0),
    ];
    let n = forms.len();
    let pick: crate::kt::idx_pick = dev.typed()?;
    let (smem, room) = crate::kern::scores::held_keys(emax);
    for (masked, ratio, expand) in [(true, 1usize, false), (false, 1, false), (false, 4, true)] {
        let mut scores = vec![0f32; n * emax];
        for (i, (name, number, sign)) in forms.iter().enumerate() {
            for (e, v) in scores[i * emax..(i + 1) * emax].iter_mut().enumerate() {
                // (a masked row's candidates: every other block of 16 entries, or five of them)
                let candidate = if name.ends_with("few entries") { e % 239 == 7 && e < 1195 } else { e / 16 % 2 == 0 };
                let x = r.f(-1.0, 1.0);
                *v = match (masked && !candidate, number(e)) {
                    (true, _) => f32::NEG_INFINITY,
                    (_, true) => x,
                    _ => f32::from_bits(NAN[sign(e)]),
                };
            }
        }
        // (the pools' form takes each entry's tokens and then the open pool's)
        let (wide, open) = if expand { (ratio, 3usize) } else { (1, 0) };
        let sk = k * wide + open;
        let pos = vec![(emax * ratio + open) as i32 - 1; n];
        let mut want = vec![MARK; (n + 200) * sk];
        let mut count = vec![0i32; n];
        for (i, count) in count.iter_mut().enumerate() {
            let row = &scores[i * emax..(i + 1) * emax];
            let mut best: Vec<usize> = (0..emax).filter(|&e| !masked || key(row[e]) > key(f32::NEG_INFINITY)).collect();
            best.sort_by_key(|&e| (std::cmp::Reverse(key(row[e])), e));
            best.truncate(k);
            best.sort_unstable();
            let mut sel: Vec<i32> = best.iter().flat_map(|&e| (e * wide..(e + 1) * wide).map(|p| p as i32)).collect();
            sel.extend((0..open).map(|u| (emax * ratio + u) as i32));
            want[i * sk..][..sel.len()].copy_from_slice(&sel);
            *count = sel.len() as i32;
        }
        let up = |v: &[i32]| -> Result<Buf> {
            let b = Buf::new(v.len() * 4)?;
            b.write(0, v)?;
            Ok(b)
        };
        let (sc, po, sel, cnt) = (up_f32(&scores)?, up(&pos)?, up(&vec![MARK; want.len()])?, up(&vec![MARK; n])?);
        // SAFETY: buffers of the sizes the kernel reads and writes, the picks' with room behind the rows.
        unsafe {
            launch!(pick, [n as u32, 1, 1], [1024, 1, 1], smem smem, s; sc.ptr, emax as i32, po.ptr, ratio as i32, k as i32, wide as i32, expand as i32, sel.ptr, sk as i32, cnt.ptr, 0u64, masked as i32, 0i32, 0i32, room)?
        };
        dev.sync()?;
        let (got, counts): (Vec<i32>, Vec<i32>) = (rd(&sel, want.len())?, rd(&cnt, n)?);
        let mut wrong = Vec::new();
        for (i, form) in forms.iter().enumerate() {
            let (g, w) = (&got[i * sk..(i + 1) * sk], &want[i * sk..(i + 1) * sk]);
            if g != w || counts[i] != count[i] {
                wrong.push(format!("row {i} ({}) has {} picks {g:?}, where it takes {} {w:?}", form.0, counts[i], count[i]));
            }
        }
        if wrong.is_empty() && got != want {
            wrong.push("the picks are not the ones expected".into());
        }
        let name = match (masked, expand) {
            (true, _) => "among the entries a row is left",
            (_, true) => "of pools, with the open one's tokens",
            _ => "among every entry",
        };
        say(tally, format!("the indexers' pick {name}: rows whose scores are not numbers beside ordinary ones"), &wrong);
    }
    Ok(())
}
