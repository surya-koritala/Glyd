//! `glyd-engine kcheck IN_DIR OUT_DIR`: the engine's own kernels (norm, norm with the residual add, query/key norm with rotary,
//! SiLU product) run on inputs another program wrote, their outputs written back as bf16 bits: tools/kcheck.py compares them
//! with vLLM's own operations. Files are raw little-endian bf16 (u16) unless noted; *.txt hold the sizes.

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::Kern;
use std::path::Path;

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

fn nums(dir: &Path, name: &str) -> Result<Vec<f64>> {
    let t = io(std::fs::read_to_string(dir.join(name)))?;
    t.split_whitespace().map(|x| x.parse::<f64>().map_err(|_| Error(format!("{name}: {x}: not a number")))).collect()
}

fn load(dir: &Path, name: &str) -> Result<Buf> {
    let b = io(std::fs::read(dir.join(name)))?;
    let buf = Buf::new(b.len())?;
    buf.write(0, &b)?;
    Ok(buf)
}

fn save(dir: &Path, name: &str, b: &Buf) -> Result<()> {
    let mut v = vec![0u8; b.bytes];
    b.read(0, &mut v)?;
    io(std::fs::write(dir.join(name), v))
}

pub fn run(ind: &Path, outd: &Path) -> Result<()> {
    io(std::fs::create_dir_all(outd))?;
    let dev = Dev::new(0)?;
    let k = Kern::load(&dev)?;
    let s = dev.stream;
    // SAFETY (this whole function): buffers made here of the sizes the files give, used on the device's stream and read after a synchronize.
    unsafe {
        let m = nums(ind, "norm.txt")?;
        let (rows, kk, eps) = (m[0] as u32, m[1] as i32, m[2] as f32);
        let (x, y, w) = (load(ind, "norm_x.bin")?, load(ind, "norm_y.bin")?, load(ind, "norm_w.bin")?);
        let out = Buf::new(x.bytes)?;
        k.rmsnorm(s, x.ptr, w.ptr, out.ptr, rows, kk, eps)?;
        dev.sync()?;
        save(outd, "norm_out.bin", &out)?;
        let x2 = load(ind, "norm_x.bin")?;
        k.rmsnorm_add(s, x2.ptr, y.ptr, w.ptr, out.ptr, rows, kk, eps)?;
        dev.sync()?;
        save(outd, "add_x.bin", &x2)?;
        save(outd, "add_out.bin", &out)?;

        let m = nums(ind, "rope.txt")?;
        let (t, nq, nk, eps) = (m[0] as u32, m[1] as i32, m[2] as i32, m[4] as f32);
        // the engine's own rotary tables, for the caller to compare with torch's
        let (c, sn_) = crate::weights::rope_tables(m[5], 128, m[3] as usize);
        io(std::fs::write(outd.join("my_cos.bin"), crate::weights::as_bytes(&c)))?;
        io(std::fs::write(outd.join("my_sin.bin"), crate::weights::as_bytes(&sn_)))?;
        let (qkv, qw, kw, cs, sn, pos) = (
            load(ind, "rope_qkv.bin")?,
            load(ind, "rope_qw.bin")?,
            load(ind, "rope_kw.bin")?,
            load(ind, "rope_cos.bin")?,
            load(ind, "rope_sin.bin")?,
            load(ind, "rope_pos.bin")?,
        );
        let (qo, ko) = (Buf::new(t as usize * nq as usize * 128 * 2)?, Buf::new(t as usize * nk as usize * 128 * 2)?);
        k.qk_norm_rope(s, qkv.ptr, (nq + 2 * nk) * 128, qw.ptr, kw.ptr, cs.ptr, sn.ptr, pos.ptr, qo.ptr, ko.ptr, t, nq, nk, eps)?;
        dev.sync()?;
        save(outd, "rope_q.bin", &qo)?;
        save(outd, "rope_k.bin", &ko)?;

        let m = nums(ind, "silu.txt")?;
        let (t, inter) = (m[0] as u32, m[1] as i32);
        let gu = load(ind, "silu_gu.bin")?;
        let o = Buf::new(t as usize * inter as usize * 2)?;
        k.silu_mul(s, gu.ptr, o.ptr, t, inter)?;
        dev.sync()?;
        save(outd, "silu_out.bin", &o)?;
    }
    if !outd.join("silu_out.bin").exists() {
        return err("no output written");
    }
    Ok(())
}

/// The sum over a row of exp((x - max) / t), the host's way: the quotient in fp32, the exponential and the sum in fp64.
fn host_mass(row: &[f32], t: f32) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    row.iter().map(|&x| (((x - max) / t) as f64).exp()).sum()
}

/// A float's bits as the number that grows with the value (-0 and +0 the same), as the kernels order them.
fn key(x: f32) -> u32 {
    let b = x.to_bits();
    let b = if b == 0x8000_0000 { 0 } else { b };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// The largest 64 of a row as `topk64_f32` takes them, and the sampler its candidates: largest first, equal values by the smaller index.
fn host_top(w: &[f32]) -> Vec<(i32, f32)> {
    let mut idx: Vec<usize> = (0..w.len()).collect();
    idx.sort_by(|&a, &b| key(w[b]).cmp(&key(w[a])).then(a.cmp(&b)));
    idx[..crate::kern::TOPK].iter().map(|&i| (i as i32, w[i])).collect()
}

/// The kinds of `changes`.
const CHANGES: usize = 11;

/// A row's changes for the check (src/sampler.rs `Resolved`), of kind `kind` (of CHANGES), at random for a row of `v`: a mask of half the tokens; one of 5% with biases, the repetition
/// penalty and the times said; no mask and the three penalties on 500 tokens with biases of the server's bounds; ten tokens allowed and two others put back at 0 (a grammar's end under a
/// least length); none allowed and three put back; a repetition penalty below 1 and a negative frequency penalty on 300 tokens said up to 1,000 times; one token allowed and 64 changed;
/// then each change alone: a bias on 100 tokens, the repetition penalty on 400, the presence penalty on 300, the frequency penalty on 300 said up to 1,000 times.
fn changes(kind: usize, v: usize, rnd: &mut dyn FnMut() -> u64) -> crate::sampler::Resolved {
    use crate::sampler::{Entry, Resolved};
    let n = v.div_ceil(32);
    let pick = |rnd: &mut dyn FnMut() -> u64| (rnd() % v as u64) as u32;
    let dense = |density: f64, rnd: &mut dyn FnMut() -> u64| -> Vec<u32> {
        let mut w = vec![0u32; n];
        for t in 0..v {
            if (rnd() % 1_000_000) as f64 / 1e6 < density {
                w[t / 32] |= 1 << (t % 32);
            }
        }
        w
    };
    let mut ents: std::collections::BTreeMap<u32, Entry> = Default::default();
    let mut add = |t: u32, f: &dyn Fn(&mut Entry)| f(ents.entry(t).or_insert(Entry { token: t, bias: None, seen: false, said: 0, rescue: false }));
    let (mut words, mut rep, mut pres, mut freq) = (None, 1.0f32, 0.0f32, 0.0f32);
    match kind % CHANGES {
        0 => words = Some(dense(0.5, rnd)),
        1 => {
            words = Some(dense(0.05, rnd));
            (rep, pres, freq) = (1.2, 0.4, 0.1);
            for j in 0..40 {
                let (t, b, said) = (pick(rnd), (rnd() % 2001) as f32 / 10.0 - 100.0, (rnd() % 5) as u32);
                add(t, &|e| {
                    e.bias = (j % 3 == 0).then_some(b);
                    e.seen = j % 2 == 0;
                    e.said = said;
                });
            }
        }
        2 => {
            (rep, pres, freq) = (1.3, 0.5, 0.25);
            for j in 0..500 {
                let (t, said) = (pick(rnd), (rnd() % 50) as u32);
                add(t, &|e| {
                    e.seen = true;
                    e.said = if j % 3 == 0 { said } else { 0 };
                });
            }
            for j in 0..20 {
                let t = pick(rnd);
                add(t, &|e| e.bias = Some(if j % 2 == 0 { 100.0 } else { -100.0 }));
            }
        }
        3 | 4 => {
            let mut w = vec![0u32; n];
            for _ in 0..if kind % CHANGES == 3 { 10 } else { 0 } {
                let t = pick(rnd) as usize;
                w[t / 32] |= 1 << (t % 32);
            }
            words = Some(w);
            (rep, pres, freq) = (1.5, 0.3, 0.2);
            for j in 0..if kind % CHANGES == 3 { 2 } else { 3 } {
                let t = pick(rnd);
                add(t, &|e| {
                    e.rescue = true;
                    e.seen = j == 0;
                    e.said = j as u32;
                });
            }
        }
        5 => {
            (rep, freq) = (0.7, -0.3);
            for _ in 0..300 {
                let (t, said, b) = (pick(rnd), (rnd() % 1001) as u32, (rnd() % 7) as f32 - 3.0);
                add(t, &|e| {
                    e.seen = said % 2 == 0;
                    e.said = said;
                    e.bias = (said % 5 == 0).then_some(b);
                });
            }
        }
        7 => {
            for j in 0..100 {
                let (t, b) = (pick(rnd), if j % 4 == 0 { 100.0 } else { (rnd() % 2001) as f32 / 10.0 - 100.0 });
                add(t, &|e| e.bias = Some(b));
            }
        }
        8 => {
            rep = 1.3;
            for _ in 0..400 {
                let t = pick(rnd);
                add(t, &|e| e.seen = true);
            }
        }
        9 | 10 => {
            (pres, freq) = if kind % CHANGES == 9 { (0.7, 0.0) } else { (0.0, 0.35) };
            for _ in 0..300 {
                let (t, said) = (pick(rnd), 1 + (rnd() % 1000) as u32);
                add(t, &|e| e.said = said);
            }
        }
        _ => {
            let mut w = vec![0u32; n];
            let t = pick(rnd) as usize;
            w[t / 32] |= 1 << (t % 32);
            words = Some(w);
            (rep, pres) = (1.1, 1.0);
            add(t as u32, &|e| e.said = 3);
            for _ in 0..64 {
                let (t, b) = (pick(rnd), (rnd() % 100) as f32 / 7.0);
                add(t, &|e| {
                    e.bias = Some(b);
                    e.seen = true;
                });
            }
        }
    }
    Resolved { words, entries: ents.into_values().collect(), repetition: rep, presence: pres, frequency: freq }
}

/// The rows the draws see (`ProcGpu`: a row's mask, penalties and bias put on it, src/sampler.rs `Resolved`) of the rows `rows` (at `logits` on the device), a round of
/// changes for each kind (`changes`) so that every row has each: the GPU's row against the host's (`Resolved::apply`, which src/sampler.rs holds to `Sampler::processed`) bit for bit,
/// its 64 largest against the host's order of it, and a draw's questions of it at two temperatures (`draw_queries`: its total, bins and tokens, each the host's bit for bit).
/// Returns the rows checked, those that differ, the questions checked, those that differ, and 0.
fn proc_check(
    k: &Kern,
    dev: &Dev,
    logits: &Buf,
    v: usize,
    rows: &[(String, Vec<f32>)],
    name: &str,
    rnd: &mut dyn FnMut() -> u64,
) -> Result<(usize, usize, usize, usize, f64)> {
    let n = rows.len();
    let (mut checked, mut bad, mut sums, mut off, worst) = (0, 0, 0, 0, 0f64);
    let mut g = crate::kern::ProcGpu::new(v);
    let (tok, val) = (Buf::zeroed(4 * n * crate::kern::TOPK)?, Buf::zeroed(4 * n * crate::kern::TOPK)?);
    for round in 0..CHANGES {
        let res: Vec<crate::sampler::Resolved> = (0..n).map(|i| changes(i + round, v, rnd)).collect();
        let list: Vec<(usize, &crate::sampler::Resolved)> = res.iter().enumerate().collect();
        // SAFETY: n rows of v logits, and TOPK candidates' room for each; synchronized before anything is read
        unsafe { g.queue(k, dev, &list, logits.ptr, tok.ptr, val.ptr)? };
        dev.sync()?;
        let (mut gt, mut gv) = (vec![0i32; n * crate::kern::TOPK], vec![0f32; n * crate::kern::TOPK]);
        tok.read(0, &mut gt)?;
        val.read(0, &mut gv)?;
        for (i, (label, row)) in rows.iter().enumerate() {
            checked += 1;
            let what = format!("{name}, {label}, changes of kind {}", (i + round) % CHANGES);
            let host = res[i].apply(row);
            let mut w = vec![0f32; v];
            let at = g.row_of(i).expect("a row made");
            // SAFETY: W's row i holds v floats; the stream was synchronized above and is again before `w` is read
            unsafe { crate::dev::copy_d2h_async(w.as_mut_ptr() as *mut _, at, 4 * v, dev.stream)? };
            dev.sync()?;
            if let Some(t) = (0..v).find(|&t| w[t].to_bits() != host[t].to_bits()) {
                bad += 1;
                println!("DIFFERENT: {what}: the row's token {t} is {:?} on the GPU, {:?} on the host", w[t], host[t]);
                continue;
            }
            let wanted = host_top(&host);
            let got: Vec<(i32, f32)> = (0..crate::kern::TOPK).map(|j| (gt[i * crate::kern::TOPK + j], gv[i * crate::kern::TOPK + j])).collect();
            if let Some(j) = wanted.iter().zip(&got).position(|(a, b)| a.0 != b.0 || a.1.to_bits() != b.1.to_bits()) {
                bad += 1;
                println!("DIFFERENT: {what}: candidate {j}: host {:?}, kernel {:?}", wanted[j], got[j]);
                continue;
            }
            // (a draw's questions of a row whose largest is a number and that holds no other infinity or NaN)
            let max = wanted[0].1;
            if !max.is_finite() || host.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
                continue;
            }
            let maxv = val.ptr + (4 * crate::kern::TOPK * i) as u64;
            for t in [0.7f32, 1.0] {
                let (c, o) = draw_queries(k, dev, at, maxv, &host, t, &what)?;
                (sums, off) = (sums + c, off + o);
            }
        }
    }
    Ok((checked, bad, sums, off, worst))
}

/// The same changes put on the rows themselves (`LaidRows`), for the tokens that a step chooses where they are: of the rows `rows` (at `logits` on the device) all but one, in the other order than they
/// stand in, a round of changes for each kind (`changes`). Each row is then the host's bit for bit (`Resolved::apply`), with its largest logit and that one's token beside it, and the row left out is as it
/// was. And, as a fault, each row by the changes of the kind after its own: seen where the row is another. Returns the rows checked, those that differ, and those of the fault that were seen.
fn laid_check(k: &Kern, dev: &Dev, logits: &Buf, v: usize, rows: &[(String, Vec<f32>)], name: &str, rnd: &mut dyn FnMut() -> u64) -> Result<[usize; 3]> {
    use crate::sampler::Resolved;
    let n = rows.len();
    let mut told = [0usize; 3];
    let mut g = crate::kern::LaidRows::new(v);
    let (own, tok, val) = (Buf::zeroed(4 * n * v)?, Buf::zeroed(4 * n)?, Buf::zeroed(4 * n)?);
    for round in 0..CHANGES {
        let mut of = |more: usize| -> Vec<Resolved> { (0..n).map(|i| changes(i + round + more, v, rnd)).collect() };
        let (res, other) = (of(0), of(1));
        let out = if n > 1 { round % n } else { usize::MAX };
        for (fault, by) in [(false, &res), (true, &other)] {
            let list: Vec<(usize, &Resolved)> = by.iter().enumerate().rev().filter(|x| x.0 != out).collect();
            let (mut w, mut gt, mut gv) = (vec![0f32; n * v], vec![-7i32; n], vec![-7f32; n]);
            tok.write(0, &gt)?;
            val.write(0, &gv)?;
            // SAFETY: n rows of v logits, and a token and a logit for each; the stream was synchronized before the lists are written again and is before anything is read
            unsafe {
                crate::dev::copy_d2d_async(own.ptr, logits.ptr, 4 * n * v, dev.stream)?;
                g.queue(k, dev, &list, own.ptr, (val.ptr, tok.ptr))?;
            }
            dev.sync()?;
            own.read(0, &mut w)?;
            tok.read(0, &mut gt)?;
            val.read(0, &mut gv)?;
            for (i, (label, row)) in rows.iter().enumerate() {
                let (got, host) = (&w[i * v..(i + 1) * v], if i == out { row.clone() } else { res[i].apply(row) });
                let same = got.iter().zip(&host).position(|(a, b)| a.to_bits() != b.to_bits());
                if fault {
                    told[2] += (i != out && same.is_some()) as usize;
                    continue;
                }
                told[0] += (i != out) as usize;
                // (the largest of a row that has no NaN: the smaller token of equal ones. A row left out keeps what stood there)
                let best = if i == out { Some((-7, -7.0)) } else { host.iter().all(|x| !x.is_nan()).then(|| host_top(&host)[0]) };
                let off = best.is_some_and(|b| b.0 != gt[i] || b.1.to_bits() != gv[i].to_bits());
                if same.is_some() || off {
                    told[1] += 1;
                    println!(
                        "DIFFERENT: {name}, {label}, changes of kind {} put on the row itself{}: first token that differs {same:?}, the largest {:?} on the GPU, {best:?} on the host",
                        (i + round) % CHANGES,
                        if i == out { " (left out)" } else { "" },
                        (gt[i], gv[i])
                    );
                }
            }
        }
    }
    Ok(told)
}

/// A draw's questions of the row of `v` floats at `row` on the GPU (its largest at `maxv`) at temperature `t` against the host's of `host` (the
/// same row: `sampler::emu`): the total of its weights; its bins for every token, for a min-p's floor past the 100th token's key, and for the largest bin's range by its
/// keys' differing bits; and that range's tokens where they are SELECT_CAP or fewer. Each the host's bit for bit (whole numbers: no order of sums is the host's or the GPU's). The
/// questions asked and those that differ (each said).
pub fn draw_queries(k: &Kern, dev: &Dev, row: u64, maxv: u64, host: &[f32], t: f32, what: &str) -> Result<(usize, usize)> {
    use crate::sampler::{emu, Query, SELECT_CAP};
    let v = host.len();
    let (mut asked, mut bad) = (0, 0);
    let max = emu::top(host)[0].1;
    let out = Buf::zeroed(crate::kern::DRAW_BINS_BYTES.max(8 + 8 * (SELECT_CAP + 1)))?;
    // SAFETY: the row of v floats and its largest; one u64 at `out`, read after the synchronize
    unsafe { k.draw_total(dev.stream, row, v, 1, maxv, t, out.ptr)? };
    dev.sync()?;
    let mut got = [0u64; 1];
    out.read(0, &mut got)?;
    asked += 1;
    if got[0] != emu::total(host, max, t) {
        bad += 1;
        println!("DIFFERENT: {what}, temperature {t}: the total of the weights is {} on the GPU, {} on the host", got[0], emu::total(host, max, t));
    }
    let all = Query::all(max, t);
    let order = emu::tokens(host, &all);
    let mut keyed: Vec<u64> = order.iter().map(|&(tk, x)| crate::sampler::key(x, tk)).collect();
    keyed.sort_unstable_by(|a, b| b.cmp(a));
    let lo = keyed.get(100).copied().unwrap_or(0);
    let hb = emu::bins(host, &all);
    let big = (0..256).max_by_key(|&b| hb.count[b]).unwrap_or(0);
    let (least, most) = (hb.least[big], hb.most[big]);
    let narrow = Query { lo: least.min(most), hi: most, shift: (63 - (least ^ most).leading_zeros().min(63)).saturating_sub(7), ..all };
    for q in [all, Query { lo, floor: crate::sampler::min_floor(0.05), ..all }, narrow] {
        // SAFETY: as above; DRAW_BINS_BYTES at `out`
        unsafe { k.draw_bins(dev.stream, row, v, &q, out.ptr)? };
        dev.sync()?;
        let mut w = vec![0u32; crate::kern::DRAW_BINS_BYTES / 4];
        out.read(0, &mut w)?;
        asked += 1;
        let (g, h) = (crate::kern::bins_of_words(&w), emu::bins(host, &q));
        if g != h {
            bad += 1;
            let b = (0..256).find(|&b| (g.count[b], g.weight[b], g.least[b], g.most[b]) != (h.count[b], h.weight[b], h.least[b], h.most[b])).unwrap_or(0);
            println!(
                "DIFFERENT: {what}, temperature {t}, {q:?}: bin {b} is {:?} on the GPU, {:?} on the host",
                (g.count[b], g.weight[b], g.least[b], g.most[b]),
                (h.count[b], h.weight[b], h.least[b], h.most[b])
            );
        }
    }
    let mut want = emu::tokens(host, &narrow);
    if want.len() <= SELECT_CAP {
        let cap = SELECT_CAP + 1;
        // SAFETY: as above; a count, then `cap` tokens and logits at `out`
        unsafe { k.draw_tokens(dev.stream, row, v, &narrow, cap, out.ptr, out.ptr + 8, out.ptr + 8 + 4 * cap as u64)? };
        dev.sync()?;
        let mut n = [0u32; 1];
        out.read(0, &mut n)?;
        let n = n[0] as usize;
        let (mut tk, mut x) = (vec![0i32; n.min(cap)], vec![0f32; n.min(cap)]);
        out.read(8, &mut tk)?;
        out.read(8 + 4 * cap, &mut x)?;
        let mut got: Vec<(u32, f32)> = tk.into_iter().map(|a| a as u32).zip(x).collect();
        got.sort_by_key(|a| a.0);
        want.sort_by_key(|a| a.0);
        asked += 1;
        if n != want.len() || got.iter().zip(&want).any(|(a, b)| a.0 != b.0 || a.1.to_bits() != b.1.to_bits()) {
            bad += 1;
            println!("DIFFERENT: {what}, temperature {t}: the largest bin's range holds {n} tokens on the GPU, {} on the host (or others)", want.len());
        }
    }
    Ok((asked, bad))
}

/// The draws a step makes itself (`Kern::draw_rows`) on the `rows` of v floats at `logits`, all rows in one launch as a step's are: for every sampling with a temperature
/// (`sampler::emu::samplings`) and five seeds each row's token is the one the host draws from the row (`Sampler::sample`), and a row nobody draws for keeps its own. Rows with a
/// value that is not a number or +inf are left out. The draws made and those that differ (each said).
fn step_draws(k: &Kern, dev: &Dev, logits: u64, v: usize, rows: &[(String, Vec<f32>)], name: &str) -> Result<(usize, usize)> {
    use crate::sampler::{emu, Params, Sampler};
    let host: Vec<&Vec<f32>> = rows.iter().map(|r| &r.1).collect();
    let first: Vec<(u32, f32)> = host.iter().map(|h| emu::top(h)[0]).collect();
    let of: Vec<usize> = (0..rows.len()).filter(|&i| !host[i].iter().any(|x| x.is_nan() || *x == f32::INFINITY)).collect();
    let (maxv, tok, room) = (Buf::new(4 * rows.len())?, Buf::new(4 * rows.len())?, Buf::new(32 * rows.len())?);
    maxv.write(0, &first.iter().map(|x| x.1).collect::<Vec<f32>>())?;
    let (mut made, mut bad) = (0, 0);
    for (n, base) in emu::samplings().into_iter().enumerate().filter(|(_, p)| p.temperature > 0.0) {
        for seed in 0..5u64 {
            tok.write(0, &first.iter().map(|x| x.0 as i32).collect::<Vec<i32>>())?;
            // (one row of them, another each time, takes its largest logit)
            let kept = of[(n + seed as usize) % of.len()];
            let mut who: Vec<(usize, Sampler)> =
                of.iter().filter(|&&i| i != kept).map(|&i| (i, Sampler::new(Params { seed: seed * 1000 + i as u64, ..base.clone() }, &[]))).collect();
            let draws: Vec<crate::sampler::Draw> = who.iter().map(|(i, s)| crate::sampler::Draw { row: *i as i32, ..s.step_draw(0) }).collect();
            if draws.is_empty() {
                continue;
            }
            room.write(0, &draws)?;
            // SAFETY: the n rows of v values, their largest and tokens, and a draw for each of some of the rows, no two of one; synchronized before the tokens are read.
            unsafe { k.draw_rows(dev.stream, logits, v, room.ptr, draws.len(), (maxv.ptr, tok.ptr), 0)? };
            dev.sync()?;
            let mut got = vec![0i32; rows.len()];
            tok.read(0, &mut got)?;
            for (i, s) in who.iter_mut() {
                let want = s.sample(host[*i]) as i32;
                made += 1;
                if got[*i] != want {
                    bad += 1;
                    if bad <= 20 {
                        println!("DIFFERENT: {name}, {}, {base:?}, seed {seed}: the step drew token {}, the host {want}", rows[*i].0, got[*i]);
                    }
                }
            }
            if got[kept] != first[kept].0 as i32 {
                bad += 1;
                println!("DIFFERENT: {name}, {}: a row nobody draws for has token {} for {}", rows[kept].0, got[kept], first[kept].0);
            }
        }
    }
    Ok((made, bad))
}

/// The guesses drawn behind a drafter's pass (`Kern::guess_rows`) on the `rows` of v floats at `logits`, two sequences at each of them in the two ways the passes name their rows: for every sampling with a
/// temperature and three numbers each guess is the one the host draws from the row's largest logits (`sampler::emu::guess_of`), and its sum 1 over the share it was drawn with. A sequence that does not
/// draw, and one that has no number for its token, keep the row's largest. The guesses drawn and those that differ (each said).
fn guess_draws(k: &Kern, dev: &Dev, logits: u64, v: usize, rows: &[(String, Vec<f32>)], name: &str) -> Result<(usize, usize)> {
    use crate::sampler::{emu, GuessAsk, GuessDraws, Params, Sampler};
    let n = rows.len();
    let of: Vec<usize> = (0..n).filter(|&i| !rows[i].1.iter().any(|x| x.is_nan() || *x == f32::INFINITY)).collect();
    let (cand, val, tok, sums) = (Buf::new(4 * n * crate::kern::TOPK)?, Buf::new(4 * n * crate::kern::TOPK)?, Buf::new(4 * n)?, Buf::new(8 * n)?);
    let (src, asks, points, pos) = (Buf::new(4 * n)?, Buf::new(std::mem::size_of::<GuessAsk>() * n)?, Buf::new(8 * 3 * n)?, Buf::new(4 * n)?);
    // SAFETY: n rows of v values and room for their candidates; synchronized below.
    unsafe { k.topk_rows(dev.stream, logits, v as i32, n as u32, cand.ptr, val.ptr)? };
    let largest: Vec<i32> = rows.iter().map(|r| emu::top(&r.1)[0].0 as i32).collect();
    let (mut made, mut bad) = (0, 0);
    for (turn, base) in emu::samplings().into_iter().filter(|p| p.temperature > 0.0).enumerate() {
        for guess in 0..3usize {
            // (each sequence's guess is made at a row of another place, and at the first of them a sequence stands `turn` tokens past where its numbers begin)
            let at = |i: usize| (i + turn) % of.len();
            let seeded = |i: usize| Sampler::new(Params { seed: (1000 * turn + i) as u64, ..base.clone() }, &[]);
            let told: Vec<GuessDraws> = (0..of.len()).map(|i| seeded(i).guess_draws(10 + i, 0, 3).expect("a draw that turns on the row alone")).collect();
            // (two that keep their rows' largest: one that does not draw, one whose token is past its numbers)
            let ask = |i: usize| if i == 0 { GuessAsk::default() } else { told[i].ask(3 * i, 1.0) };
            asks.write(0, &(0..of.len()).map(ask).collect::<Vec<_>>())?;
            points.write(0, &told.iter().flat_map(|t| t.points.clone()).collect::<Vec<u64>>())?;
            src.write(0, &(0..of.len()).map(|i| -1 - of[at(i)] as i32).collect::<Vec<i32>>())?;
            let past = |i: usize| if i == 1 { 3 } else { 0 };
            pos.write(0, &(0..of.len()).map(|i| (8 + i + past(i)) as i32).collect::<Vec<i32>>())?;
            tok.write(0, &largest)?;
            sums.write(0, &vec![-1f64; n])?;
            // SAFETY: a list of each value for every sequence, their rows below n, three numbers each; synchronized before the guesses are read.
            unsafe { k.guess_rows(dev.stream, (cand.ptr, val.ptr), src.ptr, (asks.ptr, points.ptr), (pos.ptr, guess), of.len(), (tok.ptr, sums.ptr), 0)? };
            dev.sync()?;
            let (mut got, mut share) = (vec![0i32; n], vec![0f64; n]);
            tok.read(0, &mut got)?;
            sums.read(0, &mut share)?;
            for i in 0..of.len() {
                let (row, a) = (of[at(i)], told[i].ask(3 * i, 1.0));
                let (list, place) = emu::guess_of(&rows[row].1, &a, told[i].points[guess]);
                let all: u64 = list.iter().map(|x| x.1).sum();
                let (want, sum) = match i {
                    0 | 1 => (largest[row], -1.0),
                    _ if all == 0 => (largest[row], -1.0),
                    _ => (list[place].0 as i32, all as f64 / list[place].1 as f64),
                };
                made += 1;
                if got[row] != want || share[row] != sum {
                    bad += 1;
                    if bad <= 20 {
                        println!(
                            "DIFFERENT: {name}, {}, {base:?}, guess {guess}: {} at {} on the GPU, {want} at {sum} on the host",
                            rows[row].0, got[row], share[row]
                        );
                    }
                }
            }
        }
    }
    Ok((made, bad))
}

/// The guesses in a step's rows checked by what they were drawn from (`Kern::check_guesses`), on the `rows` of v floats at `logits`: for every sampling with a temperature a guess for each row, drawn by the
/// kernel from the row itself, from another and from another at twice the temperature; what it was drawn from, as the kernel kept it, and the row's token after the check are the host's
/// (`sampler::emu::guess_of`, `check_of`). A row with no guess, and one whose guess is not the token the kernel drew, have the row's own draw. The rows checked, the guesses kept and what differs (each said).
fn checked_guesses(k: &Kern, dev: &Dev, logits: u64, v: usize, rows: &[(String, Vec<f32>)], name: &str) -> Result<[usize; 3]> {
    use crate::sampler::{emu, Draw, GuessAsk, GuessCheck, GuessList, Params, Sampler};
    let n = rows.len();
    let of: Vec<usize> = (0..n).filter(|&i| !rows[i].1.iter().any(|x| x.is_nan() || *x == f32::INFINITY)).collect();
    let m = of.len();
    let room = |bytes: usize| Buf::zeroed(bytes * n);
    let (cand, val, tok, maxv, guessed) = (room(4 * crate::kern::TOPK)?, room(4 * crate::kern::TOPK)?, room(4)?, room(4)?, room(4)?);
    let (src, asks, points) = (room(4)?, room(std::mem::size_of::<GuessAsk>())?, room(8)?);
    let (lists, draws, checks, cuts) =
        (room(std::mem::size_of::<GuessList>())?, room(std::mem::size_of::<Draw>())?, room(std::mem::size_of::<GuessCheck>())?, room(16)?);
    let first: Vec<(u32, f32)> = rows.iter().map(|r| emu::top(&r.1)[0]).collect();
    maxv.write(0, &first.iter().map(|x| x.1).collect::<Vec<f32>>())?;
    // SAFETY: n rows of v values and room for their candidates; synchronized below.
    unsafe { k.topk_rows(dev.stream, logits, v as i32, n as u32, cand.ptr, val.ptr)? };
    let [mut made, mut kept, mut bad] = [0; 3];
    for (turn, base) in emu::samplings().into_iter().filter(|p| p.temperature > 0.0).enumerate() {
        for (by, heat) in [(0, 1.0), (1, 1.0), (2, 2.0)] {
            let at = |i: usize| of[(i + by) % m];
            let mut who: Vec<Sampler> =
                (0..m).map(|i| Sampler::new(Params { seed: (1000 * turn + 100 * by + i) as u64, any_seed: true, ..base.clone() }, &[])).collect();
            let told: Vec<_> = who.iter().map(|s| s.guess_draws(0, 0, 1).expect("a draw that turns on the row alone")).collect();
            asks.write(0, &(0..m).map(|i| GuessAsk { list: i as i32, ..told[i].ask(i, heat) }).collect::<Vec<_>>())?;
            points.write(0, &told.iter().map(|t| t.points[0]).collect::<Vec<u64>>())?;
            src.write(0, &(0..m).map(|i| -1 - at(i) as i32).collect::<Vec<i32>>())?;
            // SAFETY: a list of each value for every guess, their rows below n; synchronized before what was drawn from is read.
            unsafe { k.guess_rows(dev.stream, (cand.ptr, val.ptr), src.ptr, (asks.ptr, points.ptr), (0, 0), m, (guessed.ptr, 0), lists.ptr)? };
            dev.sync()?;
            let mut from = vec![GuessList { n: 0, tok: 0, sum: 0, w: [0; crate::kern::TOPK], id: [0; crate::kern::TOPK] }; m];
            lists.read(0, &mut from)?;
            let step: Vec<Draw> = (0..m).map(|i| Draw { row: of[i] as i32, ..who[i].step_draw(0) }).collect();
            // (the first row has no guess, and the second another than the one drawn)
            let coins: Vec<(u64, u64)> = who.iter_mut().map(|s| (s.coin(), s.coin())).collect();
            let check =
                |i: usize| GuessCheck { draw: i as i32, list: i as i32, guess: from[i].tok + (i == 1) as i32, seen: 0, coin: coins[i].0, point: coins[i].1 };
            draws.write(0, &step)?;
            checks.write(0, &(1..m).map(check).collect::<Vec<_>>())?;
            tok.write(0, &first.iter().map(|x| x.0 as i32).collect::<Vec<i32>>())?;
            // SAFETY: a draw a row, no two of one, and a check of each but the first; synchronized before the tokens are read.
            unsafe {
                k.draw_rows(dev.stream, logits, v, draws.ptr, m, (maxv.ptr, tok.ptr), cuts.ptr)?;
                k.check_guesses(dev.stream, (logits, v), (draws.ptr, cuts.ptr), (checks.ptr, lists.ptr), m - 1, (maxv.ptr, tok.ptr))?;
            }
            dev.sync()?;
            let mut got = vec![0i32; n];
            tok.read(0, &mut got)?;
            let mut said = vec![GuessCheck { draw: 0, list: 0, guess: 0, seen: 0, coin: 0, point: 0 }; m - 1];
            checks.read(0, &mut said)?;
            for i in 0..m {
                let (list, place) = emu::guess_of(&rows[at(i)].1, &told[i].ask(0, heat), told[i].points[0]);
                let (l, sum) = (&from[i], list.iter().map(|x| x.1).sum::<u64>());
                let same = (0..l.n as usize).all(|j| (l.id[j] as u32, l.w[j]) == list[j]);
                let as_kept = if sum == 0 { l.n == 0 } else { l.n as usize == list.len() && l.sum == sum && l.tok as u32 == list[place].0 && same };
                let row = &rows[of[i]].1;
                let want = if i < 2 { emu::draw_of(row, &step[i]) } else { emu::check_of(row, &step[i], &list, place, coins[i]) };
                // (what the kernel says of it: the rule decided over every guess that was drawn, where the row weighs anything)
                let decided = i > 1 && sum > 0 && emu::draw_and_cut(row, &step[i]).1.kept > 0;
                let as_kept = as_kept && (i == 0 || (said[i - 1].seen == 1) == decided);
                made += (i > 1) as usize;
                kept += (i > 1 && want == list[place].0) as usize;
                if !as_kept || got[of[i]] != want as i32 {
                    bad += 1;
                    if bad <= 20 {
                        println!(
                            "DIFFERENT: {name}, {}, {base:?}, a guess drawn from {} at {heat} temperatures: token {} on the GPU, {want} on the host; what it was drawn from {}",
                            rows[of[i]].0,
                            rows[at(i)].0,
                            got[of[i]],
                            if as_kept { "the same" } else { "another, or the kernel says another thing of the check" }
                        );
                    }
                }
            }
        }
    }
    Ok([made, kept, bad])
}

/// Every float from -0 down to -32 weighed on the GPU (`Kern::draw_weight_sums`) against the host's `sampler::weight`: the sums of the weights, and of each times its float's bits,
/// the same (mod 2^64; 1.1 billion floats). False where they differ.
pub fn weights_check(dev: &Dev) -> Result<bool> {
    let k = Kern::load(dev)?;
    let out = Buf::zeroed(16)?;
    let t = std::time::Instant::now();
    // SAFETY: two u64 at `out`, read after the synchronize
    unsafe { k.draw_weight_sums(dev.stream, out.ptr)? };
    dev.sync()?;
    let gpu_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut g = [0u64; 2];
    out.read(0, &mut g)?;
    let t = std::time::Instant::now();
    let (mut sw, mut sh) = (0u64, 0u64);
    for b in 0x8000_0001u32..=0xC200_0000 {
        let w = crate::sampler::weight(f32::from_bits(b));
        sw = sw.wrapping_add(w);
        sh = sh.wrapping_add(w.wrapping_mul(b as u64));
    }
    let same = g == [sw, sh];
    println!(
        "{} the draw's weights of every float from -0 to -32: GPU sums {:#x} {:#x}, host {:#x} {:#x} ({gpu_ms:.0} ms and {:.0} ms)",
        if same { "PASS" } else { "FAIL" },
        g[0],
        g[1],
        sw,
        sh,
        t.elapsed().as_secs_f64() * 1e3
    );
    Ok(same)
}

/// A step's candidates (what the sampler is given, `ModelStep::top`) against the row they were made from: the 64 largest as the host orders them, token and logit bit
/// for bit, and where `total` is given (a draw's total of the row's weights at its temperature, `ModelStep::total`), that the host's to the unit. The first difference, in words.
pub fn top_vs_row(cands: &[(u32, f32)], total: Option<(u64, f32)>, row: &[f32]) -> std::result::Result<(), String> {
    let want = host_top(row);
    if cands.len() != want.len() {
        return Err(format!("{} candidates, not {}", cands.len(), want.len()));
    }
    for (j, (w, g)) in want.iter().zip(cands).enumerate() {
        if w.0 as u32 != g.0 || !(w.1.to_bits() == g.1.to_bits() || (w.1 == 0.0 && g.1 == 0.0)) {
            return Err(format!("candidate {j}: the row's {w:?}, the GPU's {g:?}"));
        }
    }
    if let Some((got, t)) = total {
        let h = crate::sampler::emu::total(row, want[0].1, t);
        if got != h {
            return Err(format!("the total of the weights at temperature {t}: the row's {h}, the GPU's {got}"));
        }
    }
    Ok(())
}

/// The sampling kernel (the 64 largest logits of a row) on rows of every shape it has trouble with (many equal values at the boundary, all equal, both zeros, ramps, infinities, a vocabulary's size and the smallest ones), each against the
/// host's order, and its time for a step's 8 rows; and the kernel that sums a row's exponentials (the top-p cut's normalizer) on the finite ones at three temperatures, each against the host's sum in fp64, and its time for a row of
/// Nemotron 3 Super's vocabulary and of Qwen3.5's. False where any row differs.
pub fn topk_check(dev: &Dev) -> Result<bool> {
    let (k, blocks) = (Kern::load(dev)?, crate::kern::block_draft::KernBlockDraft::load(dev)?);
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    // (on bf16's grid, where many values are equal, which is what the orders and the draws have trouble with)
    let bf = |f: f32| f32::from_bits(f.to_bits() & 0xffff_0000);
    let mut bad = 0usize;
    let (mut checked, mut shapes) = (0usize, 0usize);
    let (mut sums, mut off, mut worst) = (0usize, 0usize, 0f64);
    let (mut pchecked, mut pbad, mut psums, mut poff, mut pworst) = (0usize, 0usize, 0usize, 0usize, 0f64);
    let (mut made, mut unlike) = (0usize, 0usize);
    let (mut guessed, mut astray) = (0usize, 0usize);
    let mut by_lists = [0usize; 3];
    let mut laid = [0usize; 3];
    for (v, name) in [(151_936usize, "a vocabulary"), (64, "64 values"), (72, "72 values"), (4096, "4,096 values")] {
        let mut rows: Vec<(String, Vec<f32>)> = Vec::new();
        // a spread of values (the sum of three uniforms: roughly a bell)
        rows.push(("a spread".into(), (0..v).map(|_| bf(((rnd() % 1000 + rnd() % 1000 + rnd() % 1000) as f32 / 150.0) - 10.0)).collect()));
        // 16 levels: the 64th largest has many equals
        rows.push(("16 levels".into(), (0..v).map(|_| bf((rnd() % 16) as f32 * 0.5 - 4.0)).collect()));
        rows.push(("all equal".into(), vec![bf(1.0); v]));
        rows.push(("both zeros".into(), (0..v).map(|_| if rnd() & 1 == 0 { 0.0 } else { -0.0 }).collect()));
        // exactly 70 values at the top, in places of the generator's: 64 of them are taken, the first by index
        let mut r = vec![bf(-3.0); v];
        for _ in 0..70.min(v) {
            r[(rnd() % v as u64) as usize] = bf(5.0);
        }
        rows.push(("a tie across the boundary".into(), r));
        // exactly 63 above and the rest equal
        let mut r = vec![bf(0.25); v];
        for i in 0..63 {
            r[(i * 7 + 3) % v] = bf(2.0 + i as f32);
        }
        rows.push(("63 above, the rest equal".into(), r));
        rows.push(("falling".into(), (0..v).map(|i| bf(-(i as f32) / 64.0)).collect()));
        rows.push(("rising".into(), (0..v).map(|i| bf(i as f32 / 64.0)).collect()));
        let mut r: Vec<f32> = (0..v).map(|_| bf((rnd() % 100) as f32 - 50.0)).collect();
        r[v / 3] = f32::INFINITY;
        r[v / 2] = f32::NEG_INFINITY;
        r[v - 1] = f32::INFINITY;
        rows.push(("infinities".into(), r));
        rows.push(("small and negative".into(), (0..v).map(|_| bf(-100.0 - (rnd() % 64) as f32)).collect()));
        // a third of them taken out (-inf)
        rows.push((
            "a third taken out".into(),
            (0..v).map(|_| if rnd() % 3 == 0 { f32::NEG_INFINITY } else { bf((rnd() % 2000) as f32 / 100.0 - 10.0) }).collect(),
        ));
        // floats as a head leaves them, no two alike as a rule: over a wide range, close together, and close together under a few far above
        let mut fine = |scale: f32| -> Vec<f32> {
            (0..v).map(|_| ((rnd() >> 40) as f32 / (1u64 << 24) as f32 + (rnd() >> 40) as f32 / (1u64 << 24) as f32 - 1.0) * scale).collect()
        };
        rows.push(("floats".into(), fine(12.0)));
        rows.push(("floats close together".into(), fine(0.01)));
        let mut r = fine(0.5);
        for i in 0..5 {
            r[(i * 11 + 2) % v] = 9.0 + i as f32 * 1e-6;
        }
        rows.push(("a few far above floats close together".into(), r));
        // the largest more than once, at the cuts between the blocks that share a row (`argmax_f32`, 4,096 entries a block in turn): on both sides of the first cut; first in the second
        // block's part and again in the row's last entry, which an earlier block may read; and on both sides of every cut but the first
        const CUT: usize = 4096;
        let mut tied = |at: &[usize]| -> Vec<f32> {
            let mut r = fine(3.0);
            at.iter().for_each(|&i| r[i % v] = 7.25);
            r
        };
        rows.push(("a tie across a cut".into(), tied(&[CUT - 1, CUT])));
        rows.push(("a tie of the second block and the row's end".into(), tied(&[CUT + 1, v - 1])));
        rows.push(("ties at every later cut".into(), tied(&(2..=v.div_ceil(CUT).max(2)).flat_map(|b| [b * CUT - 1, b * CUT]).collect::<Vec<_>>())));
        // a tail of thousands of places with the same first bytes: a place past a draw's list is found by its later bytes
        rows.push(("floats of one binade".into(), (0..v).map(|_| f32::from_bits(0x3f80_0000 | (rnd() % 5000) as u32)).collect()));
        let n = rows.len();
        shapes = n;
        let data: Vec<f32> = rows.iter().flat_map(|r| r.1.iter().copied()).collect();
        let logits = Buf::new(4 * data.len())?;
        logits.write(0, &data)?;
        let (tok, val) = (Buf::zeroed(4 * n * crate::kern::TOPK)?, Buf::zeroed(4 * n * crate::kern::TOPK)?);
        // SAFETY: live buffers of the sizes the kernel reads and writes; the stream is synchronized before they are read.
        unsafe { k.topk_rows(dev.stream, logits.ptr, v as i32, n as u32, tok.ptr, val.ptr)? };
        dev.sync()?;
        let (mut gt, mut gv) = (vec![0i32; n * crate::kern::TOPK], vec![0f32; n * crate::kern::TOPK]);
        tok.read(0, &mut gt)?;
        val.read(0, &mut gv)?;
        for (i, (label, row)) in rows.iter().enumerate() {
            checked += 1;
            let want = host_top(row);
            let got: Vec<(i32, f32)> = (0..crate::kern::TOPK).map(|j| (gt[i * crate::kern::TOPK + j], gv[i * crate::kern::TOPK + j])).collect();
            let same = want.iter().zip(&got).all(|(a, b)| a.0 == b.0 && (a.1.to_bits() == b.1.to_bits() || (a.1 == 0.0 && b.1 == 0.0)));
            if !same {
                bad += 1;
                let at = want.iter().zip(&got).position(|(a, b)| a.0 != b.0 || a.1.to_bits() != b.1.to_bits()).unwrap_or(0);
                println!("DIFFERENT: {name}, {label}: first at {at}: host {:?}, kernel {:?}", want[at], got[at]);
            }
        }
        // a block drafter's candidates, found in one reading of a row: the first of the same lists, for a choice among 5 and 16, and 17 as where a check leaves the best out
        for top in [5, 16, 17].into_iter().filter(|&top| crate::kern::block_draft::best_takes(v, top)) {
            tok.write(0, &vec![-1i32; n * crate::kern::TOPK])?;
            // SAFETY: as `topk_rows` above, whose places these are.
            unsafe { blocks.best(dev.stream, logits.ptr, v, n, top, (tok.ptr, val.ptr))? };
            dev.sync()?;
            tok.read(0, &mut gt)?;
            val.read(0, &mut gv)?;
            for (i, (label, row)) in rows.iter().enumerate() {
                checked += 1;
                let at = i * crate::kern::TOPK;
                let apart = host_top(row)[..top].iter().enumerate().find(|(j, x)| **x != (gt[at + j], gv[at + j])).map(|(j, x)| (j, *x));
                // (and nothing past them written)
                let past = gt[at + top..at + crate::kern::TOPK].iter().any(|&t| t != -1);
                if let Some((j, want)) = apart {
                    bad += 1;
                    println!(
                        "DIFFERENT: {name}, {label}: the {top} largest in one reading, first at {j}: host {want:?}, kernel {:?}",
                        (gt[at + j], gv[at + j])
                    );
                } else if past {
                    bad += 1;
                    println!("DIFFERENT: {name}, {label}: the {top} largest in one reading: more places written");
                }
            }
        }
        // the argmax of each row alone, of three rows and of all of them (a row is shared by as many blocks as the GPU has free), each twice, since the first leaves its room for the second
        for together in [1, 3.min(n), n] {
            let (at, top) = (Buf::zeroed(4 * together)?, Buf::zeroed(4 * together)?);
            for from in 0..=n - together {
                for _ in 0..2 {
                    checked += together;
                    // SAFETY: the rows from `from` on of the n rows of v floats, a token and a value for each; synchronized before they are read.
                    unsafe { k.argmax_rows(dev.stream, logits.ptr + (4 * v * from) as u64, v as i32, together as u32, at.ptr, top.ptr)? };
                    dev.sync()?;
                    let (mut t, mut x) = (vec![0i32; together], vec![0f32; together]);
                    at.read(0, &mut t)?;
                    top.read(0, &mut x)?;
                    for (j, (label, row)) in rows[from..from + together].iter().enumerate() {
                        let want = host_top(row)[0];
                        if (t[j], x[j]) != want {
                            bad += 1;
                            println!("DIFFERENT: {name}, {label}: the largest of row {j} of {together} is {want:?}, the argmax says {:?}", (t[j], x[j]));
                        }
                    }
                }
            }
        }
        // the gather (`Kern::gather_row`: a log-probability's token's own logit): on every row above, the first, the last and 100 tokens of the generator's
        // places, each the row's own value bit for bit (the zeros' signs and the infinities too)
        {
            let mut idx: Vec<i32> = vec![0, v as i32 - 1];
            idx.extend((0..100).map(|_| (rnd() % v as u64) as i32));
            let (ib, ob) = (Buf::new(4 * idx.len())?, Buf::zeroed(4 * idx.len())?);
            ib.write(0, &idx)?;
            for (i, (label, row)) in rows.iter().enumerate() {
                checked += 1;
                // SAFETY: row i of the n rows of v floats; idx holds its tokens below v and out room for as many f32; synchronized before out is read.
                unsafe { k.gather_row(dev.stream, logits.ptr + (4 * v * i) as u64, ib.ptr, idx.len(), ob.ptr)? };
                dev.sync()?;
                let mut got = vec![0f32; idx.len()];
                ob.read(0, &mut got)?;
                if let Some(j) = idx.iter().zip(&got).position(|(&t, g)| g.to_bits() != row[t as usize].to_bits()) {
                    bad += 1;
                    println!("DIFFERENT: {name}, {label}: gathered token {} is {:?}, the row has {:?}", idx[j], got[j], row[idx[j] as usize]);
                }
            }
        }
        // the rows the draws see (the penalties, a bias and the tokens taken out put on each row on the GPU), on every row above with changes of every kind
        {
            let (c, b, s, o, w) = proc_check(&k, dev, &logits, v, &rows, name, &mut rnd)?;
            (pchecked, pbad, psums, poff, pworst) = (pchecked + c, pbad + b, psums + s, poff + o, pworst.max(w));
            let c = laid_check(&k, dev, &logits, v, &rows, name, &mut rnd)?;
            laid = std::array::from_fn(|i| laid[i] + c[i]);
        }
        // a draw's questions of the model's rows, each of whose largest is a number, about the largest the argmax leaves
        for (i, (label, row)) in rows.iter().enumerate() {
            if row.iter().any(|x| x.is_nan() || x.is_infinite()) {
                continue;
            }
            let maxv = Buf::new(4)?;
            maxv.write(0, &[crate::sampler::emu::top(row)[0].1])?;
            for t in [0.6f32, 1.0] {
                let (c, o) = draw_queries(&k, dev, logits.ptr + (4 * v * i) as u64, maxv.ptr, row, t, &format!("{name}, {label}"))?;
                (psums, poff) = (psums + c, poff + o);
            }
        }
        // the draws a step makes itself, on all the rows at once
        let (c, o) = step_draws(&k, dev, logits.ptr, v, &rows, name)?;
        (made, unlike) = (made + c, unlike + o);
        // the guesses a drafter draws from them, where there are sequences enough for each case
        if rows.len() > 3 {
            let (c, o) = guess_draws(&k, dev, logits.ptr, v, &rows, name)?;
            (guessed, astray) = (guessed + c, astray + o);
            let c = checked_guesses(&k, dev, logits.ptr, v, &rows, name)?;
            by_lists = std::array::from_fn(|i| by_lists[i] + c[i]);
        }
        // the sum of the exponentials, on the rows with no infinity, at three temperatures (each row's largest, as the argmax leaves it, given)
        let maxes: Vec<f32> = rows.iter().map(|r| r.1.iter().copied().fold(f32::NEG_INFINITY, f32::max)).collect();
        let (maxv, out) = (Buf::new(4 * n)?, Buf::zeroed(8 * n)?);
        maxv.write(0, &maxes)?;
        for t in [0.6f32, 1.0, 1.7] {
            // SAFETY: live buffers of the sizes the kernel reads and writes; the stream is synchronized before they are read.
            unsafe { k.exp_sum_rows(dev.stream, logits.ptr, v as i32, n as u32, maxv.ptr, t, out.ptr)? };
            dev.sync()?;
            let mut got = vec![0f64; n];
            out.read(0, &mut got)?;
            for (i, (label, row)) in rows.iter().enumerate().filter(|(_, r)| r.1.iter().all(|x| x.is_finite())) {
                let want = host_mass(row, t);
                let rel = (got[i] / want - 1.0).abs();
                sums += 1;
                worst = worst.max(rel);
                if rel.is_nan() || rel >= 2e-6 {
                    off += 1;
                    println!(
                        "DIFFERENT: {name}, {label}, temperature {t}: the sum of the exponentials is {} on the host, {} on the GPU ({rel:.2e} apart)",
                        want, got[i]
                    );
                }
            }
        }
    }
    // the time of a step's 8 rows of a vocabulary's size
    let v = 151_936usize;
    let rows = 8usize;
    let logits = Buf::new(4 * v * rows)?;
    logits.write(0, &(0..v * rows).map(|_| (rnd() % 1_000_000) as f32 / 1e5).collect::<Vec<f32>>())?;
    let (tok, val) = (Buf::zeroed(4 * rows * crate::kern::TOPK)?, Buf::zeroed(4 * rows * crate::kern::TOPK)?);
    let t = crate::dev::Timer::new()?;
    // SAFETY: as above.
    let ms = unsafe {
        k.topk_rows(dev.stream, logits.ptr, v as i32, rows as u32, tok.ptr, val.ptr)?;
        t.start(dev.stream)?;
        for _ in 0..50 {
            k.topk_rows(dev.stream, logits.ptr, v as i32, rows as u32, tok.ptr, val.ptr)?;
        }
        t.stop(dev.stream)? / 50.0
    };
    println!(
        "top-64 kernel: {checked} rows of {shapes} shapes checked against the host's order, {bad} differ; {ms:.3} ms for a step's {rows} rows of {v} logits"
    );
    // the time of a step's argmax: a row, 8 rows, 16 and 64 of that size
    let mut took = Vec::new();
    for n in [1usize, 8, 16, 64] {
        let logits = Buf::zeroed(4 * v * n)?;
        // SAFETY: n rows of v floats, a token and a value for each.
        took.push(unsafe {
            k.argmax_rows(dev.stream, logits.ptr, v as i32, n as u32, tok.ptr, val.ptr)?;
            t.start(dev.stream)?;
            for _ in 0..200 {
                k.argmax_rows(dev.stream, logits.ptr, v as i32, n as u32, tok.ptr, val.ptr)?;
            }
            1e3 * t.stop(dev.stream)? / 200.0
        });
    }
    println!("a step's largest logits: {:.1} us for a row of {v}, {:.1} for 8, {:.1} for 16, {:.1} for 64", took[0], took[1], took[2], took[3]);
    // the time of a step's 16 draws of a vocabulary of 262,144, a spread of values: a plain one, and one with a top-k and a top-p
    {
        let (v, rows) = (262_144usize, 16usize);
        let data: Vec<f32> = (0..v * rows).map(|_| ((rnd() % 100_000 + rnd() % 100_000 + rnd() % 100_000) as f32 / 7500.0) - 20.0).collect();
        let logits = Buf::new(4 * data.len())?;
        logits.write(0, &data)?;
        let (maxv, tok, room) = (Buf::new(4 * rows)?, Buf::zeroed(4 * rows)?, Buf::new(32 * rows)?);
        let mut ms = [0f32; 2];
        for (i, (top_k, top_p)) in [(0, 1.0), (64, 0.95)].into_iter().enumerate() {
            let p = crate::sampler::Params { temperature: 1.0, top_k, top_p, ..Default::default() };
            let draw = |r: usize| crate::sampler::Draw {
                row: r as i32,
                ..crate::sampler::Sampler::new(crate::sampler::Params { seed: r as u64, ..p.clone() }, &[]).step_draw(0)
            };
            room.write(0, &(0..rows).map(draw).collect::<Vec<_>>())?;
            let t = crate::dev::Timer::new()?;
            // SAFETY: live buffers of the sizes the kernels read and write: 16 rows of v values, their largest and tokens, a draw a row.
            ms[i] = unsafe {
                k.argmax_rows(dev.stream, logits.ptr, v as i32, rows as u32, tok.ptr, maxv.ptr)?;
                k.draw_rows(dev.stream, logits.ptr, v, room.ptr, rows, (maxv.ptr, tok.ptr), 0)?;
                t.start(dev.stream)?;
                for _ in 0..50 {
                    k.draw_rows(dev.stream, logits.ptr, v, room.ptr, rows, (maxv.ptr, tok.ptr), 0)?;
                }
                t.stop(dev.stream)? / 50.0
            };
        }
        println!(
            "changes put on a step's rows themselves: {} rows against the host's, {} differ; by the changes of another kind, a fault: {} of {} seen",
            laid[0], laid[1], laid[2], laid[0]
        );
        println!("a drafter's drawn guesses: {guessed} against the host's, {astray} differ");
        println!("guesses checked by what they were drawn from: {} against the host's, {} of them kept, {} differ", by_lists[0], by_lists[1], by_lists[2]);
        println!(
            "a step's own draws: {made} against the host's, {unlike} differ; {rows} rows of {v} logits take {:.3} ms, with a top-k and a top-p {:.3} ms",
            ms[0], ms[1]
        );
    }
    // the sum of the exponentials: a row of Nemotron 3 Super's vocabulary and of Qwen3.5's
    let mut times = Vec::new();
    for v in [131_072usize, 248_320] {
        let logits = Buf::new(4 * v)?;
        logits.write(0, &(0..v).map(|_| (rnd() % 1_000_000) as f32 / 1e5).collect::<Vec<f32>>())?;
        let (maxv, out) = (Buf::new(4)?, Buf::zeroed(8)?);
        maxv.write(0, &[9.99f32])?;
        let t = crate::dev::Timer::new()?;
        // SAFETY: as above.
        let ms = unsafe {
            k.exp_sum_rows(dev.stream, logits.ptr, v as i32, 1, maxv.ptr, 1.0, out.ptr)?;
            t.start(dev.stream)?;
            for _ in 0..50 {
                k.exp_sum_rows(dev.stream, logits.ptr, v as i32, 1, maxv.ptr, 1.0, out.ptr)?;
            }
            t.stop(dev.stream)? / 50.0
        };
        times.push(format!("{ms:.3} ms for a row of {v}"));
    }
    println!("sum-of-exponentials kernel: {sums} sums (the rows with no infinity, 3 temperatures) checked against the host's in fp64, the worst {worst:.2e} apart (the bound is 2e-6), {off} beyond; {}", times.join(", "));
    // the rows the draws see, made for a step's 8 rows of a vocabulary's size: four with 500 tokens' logits changed and none taken out, four with half the tokens taken out
    let (v, rows) = (151_936usize, 8usize);
    let logits = Buf::new(4 * v * rows)?;
    logits.write(0, &(0..v * rows).map(|_| (rnd() % 1_000_000) as f32 / 1e5).collect::<Vec<f32>>())?;
    let res: Vec<crate::sampler::Resolved> = (0..rows).map(|i| changes(if i % 2 == 0 { 2 } else { 0 }, v, &mut rnd)).collect();
    let list: Vec<(usize, &crate::sampler::Resolved)> = res.iter().enumerate().collect();
    let (tok, val) = (Buf::zeroed(4 * rows * crate::kern::TOPK)?, Buf::zeroed(4 * rows * crate::kern::TOPK)?);
    let mut g = crate::kern::ProcGpu::new(v);
    let t = crate::dev::Timer::new()?;
    // SAFETY: as above; each queue's copies have run before the next is queued (the stream runs them in order, and its pinned bytes are rewritten only after a synchronize)
    let ms = unsafe {
        g.queue(&k, dev, &list, logits.ptr, tok.ptr, val.ptr)?;
        dev.sync()?;
        let mut total = 0.0;
        for _ in 0..20 {
            t.start(dev.stream)?;
            g.queue(&k, dev, &list, logits.ptr, tok.ptr, val.ptr)?;
            total += t.stop(dev.stream)?;
            dev.sync()?;
        }
        total / 20.0
    };
    println!(
        "the rows the draws see: {pchecked} rows with changes of {CHANGES} kinds (masks, penalties, biases, ends put back, each change alone) checked against the host's, {pbad} differ (the row bit for bit, its 64 largest); \
         {psums} draw's questions of those rows and the model's (totals, bins, tokens) checked, {poff} not the host's bit for bit; {ms:.3} ms to make a step's {rows} rows of {v} and their candidates"
    );
    Ok(bad == 0
        && off == 0
        && pbad == 0
        && poff == 0
        && unlike == 0
        && astray == 0
        && by_lists[2] == 0
        && by_lists[1] > 0
        && laid[1] == 0
        && 2 * laid[2] > laid[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `top_vs_row` holds the candidates a GPU gives to the row they come from, where the check of `nhtoy` and `topkcheck` can only be run on one: the row's own answer is accepted, and a
    /// candidate out of order, a logit a place off, a missing candidate and a total a unit off are each found, with the first difference said.
    #[test]
    fn the_candidates_are_held_to_the_row() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        // 5,000 values of bf16's grid, with many equal ones
        let row: Vec<f32> = (0..5000).map(|_| f32::from_bits(((next() % 4000) as f32 / 400.0 - 5.0).to_bits() & 0xffff_0000)).collect();
        let t = 0.8f32;
        let cands: Vec<(u32, f32)> = host_top(&row).iter().map(|&(i, v)| (i as u32, v)).collect();
        let total = crate::sampler::emu::total(&row, cands[0].1, t);
        assert_eq!(top_vs_row(&cands, Some((total, t)), &row), Ok(()));
        assert!(top_vs_row(&cands, Some((total + 1, t)), &row).unwrap_err().contains("total of the weights"));
        assert_eq!(top_vs_row(&cands, None, &row), Ok(()), "no total asked for");
        let mut swapped = cands.clone();
        swapped.swap(3, 4);
        assert!(top_vs_row(&swapped, None, &row).unwrap_err().starts_with("candidate 3"));
        let mut off = cands.clone();
        off[7].1 = f32::from_bits(off[7].1.to_bits() + 1);
        assert!(top_vs_row(&off, None, &row).unwrap_err().starts_with("candidate 7"));
        let mut short = cands.clone();
        short.pop();
        assert!(top_vs_row(&short, None, &row).unwrap_err().contains("63 candidates"));
    }
}
