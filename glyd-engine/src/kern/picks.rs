//! The attention of each row over the tokens an indexer picked for it, heads of 256 with an in-query gate, every family's whose indexer gives a row a list (src/dynamic/picked.rs). Which kernel a call takes
//! is chosen here by the heads to a key-value head and by the GPU; `Form` says why a call does not take the tensor cores' form, and in how many parts a row that decodes is read.

use crate::dev::Dev;
use crate::dynamic::attn::{AttnArgs, SPLITS};
use crate::ffi::{err, Result, Stream};
use crate::kern::step_attn::{class_takes, Others};
use crate::launch;

/// A head's values: the kernels' one width.
const D: usize = 256;
/// The most query heads to a key-value head of the form on the tensor cores (kernels/picks.cu `attn_picks`), and of its kernel of one tile of them (`attn_picks_8`).
const MOST: usize = 16;
const FEW: usize = 8;
/// The picks of a part of a row that decodes, in rounds of the tensor cores' form, which takes 64 at once. (Few parts leave a step of one row waiting for its longest, many write more than they
/// read: 1 to 32 rows were timed in 2 to 7 rounds a part, on two classes of GPU.)
const ROUNDS: usize = 3;
/// Keys a tile of `qx_attn_sel` and its padded row (kernels/qwen4x.cu).
const QX_KB: usize = 32;
const QX_KS: usize = 129;

/// The kernel of a call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Form {
    /// The tensor cores' (kernels/picks.cu `attn_picks`).
    Tiles,
    /// A warp a query head (kernels/qwen4x.cu `qx_attn_sel`), and why.
    Warps(&'static str),
}

impl Form {
    /// By the shape alone and never by how many rows a call has: a prompt cut in other pieces has the same kernel for the same row. (`cores`: the GPU has tensor cores for bf16.)
    pub(crate) fn of(nq: usize, nk: usize, cores: bool) -> Form {
        match nq / nk {
            _ if !cores => Form::Warps("this GPU has no tensor cores for bf16: their instructions would be done one product at a time"),
            0..=MOST => Form::Tiles,
            _ => Form::Warps("more than 16 query heads to a key-value head"),
        }
    }

    /// In how many parts a row that decodes has its picks read, of which it has `tmax` at most, where there are `room` places for them: by the shape again, so that a row's sums do not depend on the rows beside it. More places
    /// than `SPLITS` are a step's of a few rows, whose parts are of one round each (`StepTiles::room`).
    pub(crate) fn parts(self, tmax: usize, room: usize) -> usize {
        match self {
            Form::Tiles => tmax.div_ceil(64 * if room > SPLITS { 1 } else { ROUNDS }).clamp(1, room),
            Form::Warps(_) => SPLITS,
        }
    }
}

/// A call: `rows` rows of queries at `q` (rows `qs` values apart, head h at h 256), the rows its gates are in (`gate`, `gs` apart, head h's 256 gates at h 512 + 256), the cache (`kc`, `vc`), the block table it is
/// read through (0: none) and the entries from one row's table to the next's (0: one table for every row), each row's picks at `sel` (`tmax` apart) and their number at `cnt`, and the output at `out` (`os` apart).
/// A call of rows that decode gives room for their parts at `part` (`SPLITS` a row and query head, src/dynamic/attn.rs) and has each row read in `Form::parts` beside each other; a prompt's rows (`part` 0) are read
/// whole, one part each, as they fill the GPU by themselves.
pub(crate) struct Ask {
    pub q: u64,
    pub qs: usize,
    pub gate: u64,
    pub gs: usize,
    pub kc: u64,
    pub vc: u64,
    pub tab: u64,
    pub ts: usize,
    pub sel: u64,
    pub cnt: u64,
    pub tmax: usize,
    pub out: u64,
    pub os: usize,
    pub nq: usize,
    pub nk: usize,
    pub part: u64,
    pub rows: usize,
}

/// What an indexer's rows are prepared from and into beside their attention's (`Picks::prepare`; kernels/picks.cu `attn_picks_prep`): the index product `qk` ([rows, (`heads` + 1) `dim`]: the queries, then the token's
/// key), the norms' weights of the queries and the pools, the rotary table's cos and sin with its pairs, each row's M-RoPE positions with their map (`Dyn::rope3`), the queries out, the raw keys and the pools of `block` tokens
/// (each a cache, its rows' tables and the entries from one row's to the next's), and each row's sequence.
#[derive(Clone, Copy)]
pub(crate) struct Index {
    pub qk: u64,
    pub norms: (u64, u64),
    pub rope: (u64, u64, usize),
    pub rope3: (u64, u64),
    pub iq: u64,
    pub keys: (u64, u64, usize),
    pub pools: (u64, u64, usize),
    pub slots: u64,
    pub heads: usize,
    pub dim: usize,
    pub block: usize,
}

/// (development) How a check has a step's rows prepared from here on (`Picks::prepare_by`).
#[cfg(feature = "dev")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Prepared {
    /// as this engine does
    #[default]
    Taken,
    /// by three launches, as with GLYD_ENGINE_PICKS_PREP=0
    Apart,
    /// a planted fault: in one, the pools normed by the queries' weights
    PoolNorm,
    /// a planted fault: in one, every row as if its sequence had no other row in the launch, so that a pool's mean reads keys that are only now written
    Alone,
}

pub(crate) struct Picks {
    /// (a step's rows prepared for the indexer and for their attention in one launch; a development build's GLYD_ENGINE_PICKS_PREP=0: in three)
    prep: Option<crate::kt::attn_picks_prep>,
    #[cfg(feature = "dev")]
    prepared: std::cell::Cell<Prepared>,
    keep: crate::kt::keep_picks,
    tiles: crate::kt::attn_picks,
    /// (the same sums for no more than `FEW` heads to a key-value head, without the products of heads that are not there: on the GPUs whose steps' rows are read together)
    few: Option<crate::kt::attn_picks_8>,
    warps: crate::kt::qx_attn_sel,
    /// (the gated merge of an attention's parts: the attention kind's, src/dynamic/attn.rs)
    merge: crate::kt::attn_merge,
    cores: bool,
}

impl Picks {
    pub(crate) fn load(dev: &Dev) -> Result<Picks> {
        let few = if class_takes(dev.cc, dev.sms) { Some(dev.typed()?) } else { None };
        let prep = if crate::tune!("GLYD_ENGINE_PICKS_PREP").as_deref() == Some("0") { None } else { Some(dev.typed()?) };
        Ok(Picks {
            prep,
            #[cfg(feature = "dev")]
            prepared: Default::default(),
            keep: dev.typed()?,
            tiles: dev.typed()?,
            few,
            warps: dev.typed()?,
            merge: dev.typed()?,
            cores: !crate::vendor::amd() && dev.cc.0 >= 8,
        })
    }

    /// The lists of picks of the `n` rows that `pairs` names (each its place in `to`, and its row in `from`), with their counts: `from` and `to` each the lists of `room` tokens and the counts.
    ///
    /// # Safety
    /// `pairs` holds n pairs of rows of `from` and places below n; `to` n lists, none of them one of `from`'s.
    pub(crate) unsafe fn keep(&self, s: Stream, from: (u64, u64), room: usize, pairs: u64, n: usize, to: (u64, u64)) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        launch!(self.keep, [n as u32, 1, 1], [256, 1, 1], s; from.0, from.1, room as i32, pairs, to.0, to.1)
    }

    /// (development) A graph keeps the launches it was captured with.
    #[cfg(feature = "dev")]
    pub(crate) fn prepare_by(&self, what: Prepared) {
        self.prepared.set(what);
    }

    /// Whether `prepare` takes an attention of heads of `d` over the picks of index heads of `dim`.
    pub(crate) fn prepares(&self, d: usize, dim: usize) -> bool {
        #[cfg(feature = "dev")]
        if self.prepared.get() == Prepared::Apart {
            return false;
        }
        self.prep.is_some() && d == D && dim <= D / 2 && crate::kern::qwen4x::index_fits(dim, 1).is_ok()
    }

    /// `KernAttn::prep` of the rows `a`, `KernQx::ix_prep_at` and `KernQx::ix_cmp_at` of the same rows (`x`), in one launch and to the same bits.
    ///
    /// # Safety
    /// As theirs; `prepares` holds for them.
    pub(crate) unsafe fn prepare(&self, s: Stream, a: &AttnArgs, x: &Index) -> Result<()> {
        let Some(k) = &self.prep else { return err("an indexer's rows and their attention's prepared together in an engine that prepares them apart") };
        #[cfg(feature = "dev")]
        let x = &match self.prepared.get() {
            Prepared::PoolNorm => Index { norms: (x.norms.0, x.norms.0), ..*x },
            Prepared::Alone => Index { slots: 0, ..*x },
            _ => *x,
        };
        launch!(*k, [a.n as u32, (a.nq + a.nk) as u32 + x.heads as u32 + 1, 1], [D as u32 / 2, 1, 1], s; *a, x.qk, x.norms.0, x.norms.1, x.rope.0, x.rope.1, x.rope.2 as i32, x.rope3.0, x.rope3.1, x.iq,
            x.keys.0, x.keys.1, x.keys.2 as i64, x.pools.0, x.pools.1, x.pools.2 as i64, x.slots, x.heads as i32, x.dim as i32, x.block as i32)
    }

    /// The form this GPU's calls of a shape take.
    pub(crate) fn form(&self, nq: usize, nk: usize) -> Form {
        Form::of(nq, nk, self.cores)
    }

    /// out [rows, nq, 256] of `a`.
    ///
    /// # Safety
    /// Live device buffers of the sizes `a` gives, on the engine's stream; the queries, the gates, the cache and the output on 16 bytes; a table names a block for every position picked.
    pub(crate) unsafe fn run(&self, s: Stream, a: &Ask) -> Result<()> {
        self.run_as(s, a, self.form(a.nq, a.nk))
    }

    /// The tensor cores' launch of `a`'s rows in `splits` parts each. left: the parts are for another launch's merge, `left.2` places a row and query head, of the rows at the position `left.1` and past it alone
    /// (`left.0`: each row's position); None: every row, one part each written as its outputs, or the parts side by side.
    unsafe fn tiles(&self, s: Stream, a: &Ask, splits: usize, left: Option<(u64, usize, usize)>) -> Result<()> {
        let per = a.nq / a.nk;
        let (part, room, (pos, from)) = match left {
            Some((pos, from, room)) => (a.part, room, (pos, from)),
            None => (if splits > 1 { a.part } else { 0 }, splits, (0, 0)),
        };
        let kernel = match &self.few {
            Some(k) if per <= FEW => k.sig(),
            _ => self.tiles.sig(),
        };
        launch!(kernel, [(a.rows * a.nk * splits) as u32, 1, 1], [128, 1, 1], smem per as u32 * 2 * D as u32, s; a.q, a.qs as i32, a.gate, a.gs as i32, a.kc, a.vc, a.tab, a.ts as i64,
            a.sel, a.cnt, a.tmax as i32, a.out, a.os as i32, a.rows as i32, a.nq as i32, a.nk as i32, scale_log2(), part, splits as i32, room as i32, pos, from as i32)
    }

    /// The parts of those of `a`'s rows that are at the position `from` or past it (`pos`: each row's), for the merge of a step's rows to add (`StepTiles::launch`), which has the rows before that position from
    /// a launch of its own. room: the places a row and query head that merge has (`StepTiles::room`). None, and nothing done, for a shape the tensor cores' form does not take.
    ///
    /// # Safety
    /// As `run`; `a.part` has `room` places a row and query head.
    pub(crate) unsafe fn leave(&self, s: Stream, a: &Ask, pos: u64, from: usize, room: usize) -> Result<Option<Others>> {
        let form = self.form(a.nq, a.nk);
        if form != Form::Tiles {
            return Ok(None);
        }
        let parts = form.parts(a.tmax, room);
        self.tiles(s, a, parts, Some((pos, from, room)))?;
        Ok(Some(Others { from, parts }))
    }

    /// `run` in the form given.
    ///
    /// # Safety
    /// As `run`.
    pub(crate) unsafe fn run_as(&self, s: Stream, a: &Ask, form: Form) -> Result<()> {
        if a.nk == 0 || a.nq == 0 || a.nq % a.nk != 0 {
            return err(format!("an attention over an indexer's picks of {} heads over {}", a.nq, a.nk));
        }
        let (per, splits) = (a.nq / a.nk, if a.part == 0 { 1 } else { form.parts(a.tmax, SPLITS) });
        match form {
            Form::Tiles => self.tiles(s, a, splits, None)?,
            Form::Warps(_) => {
                let smem = (QX_KB * (QX_KS + D / 2) + D / 2 * per) * 4;
                launch!(self.warps, [a.rows as u32, a.nk as u32, splits as u32], [32 * per as u32, 1, 1], smem smem as u32, s; a.q, a.qs as i32, a.gate, a.gs as i32, a.kc, a.vc, a.tab,
                    a.ts as i64, a.sel, a.cnt, a.tmax as i32, a.out, a.os as i32, a.nq as i32, a.nk as i32, scale_log2(), a.part, splits as i32)?;
            }
        }
        // (one part has written its row's outputs itself)
        if splits > 1 {
            let m = AttnArgs {
                part: a.part,
                S: splits as i32,
                d: D as i32,
                nq: a.nq as i32,
                out: a.out,
                os: a.os as i32,
                gate: a.gate + 2 * D as u64,
                gs: a.gs as i32,
                g_step: 2 * D as i32,
                ..Default::default()
            };
            launch!(self.merge, [a.rows as u32, a.nq as u32, 1], [D as u32, 1, 1], s; m)?;
        }
        Ok(())
    }
}

/// What a dot product is multiplied by to be a score in log2 units.
pub(crate) fn scale_log2() -> f32 {
    (1.0f64 / (D as f64).sqrt() * std::f64::consts::LOG2_E) as f32
}

/// attncheck's rows prepared in one launch (`Picks::prepare`) against the three launches it stands for, bit for bit: the queries, keys and values of heads of 256 and what an indexer keeps of the same rows, those of sequences
/// of one to nine rows that begin and end pools at every place, with padding rows between and after them, at positions of their own and at M-RoPE's. Where a cache holds nothing yet it holds no numbers. Both planted
/// faults (`Prepared`) have to be seen; for the second each row writes its key to a place of its own, where no other row finds it, so that it does not turn on which block of the launch is the first.
#[cfg(feature = "dev")]
pub(crate) fn check_prepare(dev: &Dev, ka: &crate::dynamic::attn::KernAttn, rnd: &mut dyn FnMut(usize, f32, f32) -> Vec<f32>) -> Result<bool> {
    use crate::dev::Buf;
    // (each sequence's slot, the tokens before its rows, and its rows)
    const SEQS: [(usize, usize, usize); 6] = [(4, 3, 1), (1, 28, 4), (5, 61, 5), (0, 0, 9), (2, 254, 3), (3, 17, 2)];
    // (the blocks of a sequence's table, and its tokens)
    const TLEN: usize = 20;
    const MOST: usize = 16 * TLEN;
    // (index heads, their width, the tokens of a pool, query heads, key heads, whether the positions are M-RoPE's)
    const SHAPES: [(usize, usize, usize, usize, usize, bool); 4] =
        [(4, 128, 4, 16, 2, false), (4, 128, 4, 16, 2, true), (2, 64, 8, 8, 8, false), (1, 32, 1, 24, 2, false)];
    let k = crate::kern::qwen4x::KernQx::load(dev)?;
    let bits = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
    let up = |v: &[f32]| -> Result<Buf> {
        let b = Buf::new(v.len() * 2)?;
        b.write(0, &bits(v))?;
        Ok(b)
    };
    let ints = |v: Vec<i32>| -> Result<Buf> {
        let b = Buf::new(4 * v.len())?;
        b.write(0, &v)?;
        Ok(b)
    };
    let rows: Vec<Option<(usize, usize)>> = SEQS
        .iter()
        .enumerate()
        .flat_map(|(i, &(_, start, n))| (0..n).map(move |j| Some((i, start + j))).chain((i == 2).then_some(None)))
        .chain([None, None])
        .collect();
    let (n, eps) = (rows.len(), 1e-6);
    // (block b of whose table: of row t's sequence, or of row t alone)
    let block_of = |whose: usize, b: usize| whose * TLEN + TLEN - 1 - b;
    let table = |own: bool| {
        ints(rows.iter().enumerate().flat_map(|(t, r)| (0..TLEN).map(move |b| block_of(if own { t } else { r.map_or(0, |r| r.0) }, b) as i32)).collect())
    };
    let (tab, own_tab) = (table(false)?, table(true)?);
    let pos = ints(rows.iter().map(|r| r.map_or(-1, |r| r.1 as i32)).collect())?;
    let slots = ints(rows.iter().map(|r| r.map_or(-1, |r| SEQS[r.0].0 as i32)).collect())?;
    // (a row's M-RoPE positions, its token's three, then the three of its pool's first token)
    let rpos = ints(rows.iter().enumerate().flat_map(|(t, r)| (0..6).map(move |x| r.map_or(0, |r| (r.1 * (x % 3 + 1) + 5 * x + t) % MOST) as i32)).collect())?;
    let mut ok = true;
    for (heads, dim, block, nq, nk, turned) in SHAPES {
        let what = format!(
            "{nq} query heads of {D} over {nk} and {heads} index heads of {dim} over pools of {block}{}",
            if turned { ", at M-RoPE's positions" } else { "" }
        );
        if !k.picks.prepares(D, dim) {
            println!("     a step's rows of {what}: prepared in three launches here");
            continue;
        }
        let (stride, half, pairs) = ((nq + 2 * nk) * D, dim / 4, 32);
        // (the interleaved sections' map: kernels/attn.cu `mrope_ax`)
        let rope3 = if turned { (rpos.ptr, 15 | 12 << 16) } else { (0, 0) };
        let (src, qk) = (up(&rnd(n * stride, -2.0, 2.0))?, up(&rnd(n * (heads + 1) * dim, -2.0, 2.0))?);
        let (qw, kw, iw, pw) = (up(&rnd(D, -0.5, 0.5))?, up(&rnd(D, -0.5, 0.5))?, up(&rnd(dim, -0.5, 0.5))?, up(&rnd(dim, -0.5, 0.5))?);
        let (cs, sn) = (up(&rnd(MOST * pairs, -1.0, 1.0))?, up(&rnd(MOST * pairs, -1.0, 1.0))?);
        let (ics, isn) = (up(&rnd(MOST * half, -1.0, 1.0))?, up(&rnd(MOST * half, -1.0, 1.0))?);
        // the raw keys of the tokens before each sequence's rows, where its table has them, or in every row's own places
        let before = bits(&rnd(SEQS.len() * MOST * dim, -2.0, 2.0));
        let held = |own: bool| -> Vec<u16> {
            let mut held = vec![0xffffu16; n * MOST * dim];
            for (t, &(seq, _)) in rows.iter().enumerate().filter_map(|(t, r)| r.as_ref().map(|r| (t, r))) {
                for p in 0..SEQS[seq].1 {
                    let to = (block_of(if own { t } else { seq }, p / 16) * 16 + p % 16) * dim;
                    held[to..to + dim].copy_from_slice(&before[(seq * MOST + p) * dim..][..dim]);
                }
            }
            held
        };
        let (shared, apart) = (held(false), held(true));
        // the attention's queries, keys and values, the index queries, the raw keys and the pools
        let sizes = [n * nq * D, SEQS.len() * MOST * nk * D, SEQS.len() * MOST * nk * D, n * heads * dim, n * MOST * dim, SEQS.len() * MOST * dim];
        let outs: Vec<Buf> = sizes.iter().map(|&w| Buf::new(w * 2)).collect::<Result<_>>()?;
        let a = AttnArgs {
            src: src.ptr,
            qw: qw.ptr,
            kw: kw.ptr,
            cs: cs.ptr,
            sn: sn.ptr,
            qpos: pos.ptr,
            qo: outs[0].ptr,
            kc: outs[1].ptr,
            vc: outs[2].ptr,
            tab: tab.ptr,
            tstride: TLEN as i64,
            rpos: rope3.0,
            rax: rope3.1,
            d: D as i32,
            stride: stride as i32,
            q_step: D as i32,
            k_off: (nq * D) as i32,
            v_off: ((nq + nk) * D) as i32,
            norm: 2,
            span: 2 * pairs as i32,
            pairs: pairs as i32,
            cap: MOST as i32,
            n: n as i32,
            nq: nq as i32,
            nk: nk as i32,
            round: 1,
            q_scale: 1.0,
            eps,
            ..AttnArgs::default()
        };
        // Every output's bits. own: each row's raw key goes to a place of its own.
        let run = |how: Prepared, own: bool| -> Result<Vec<Vec<u16>>> {
            outs.iter().try_for_each(|b| b.fill_async(0xff, dev.stream))?;
            dev.sync()?;
            outs[4].write(0, if own { &apart } else { &shared })?;
            let keys = (outs[4].ptr, if own { own_tab.ptr } else { tab.ptr }, TLEN);
            let pools = (outs[5].ptr, tab.ptr, TLEN);
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            unsafe {
                if how == Prepared::Apart {
                    ka.prep(dev.stream, &a, nq + nk)?;
                    k.ix_prep_at(dev.stream, qk.ptr, iw.ptr, ics.ptr, isn.ptr, half, pos.ptr, rope3, outs[3].ptr, keys, n, heads, eps, dim)?;
                    k.ix_cmp_at(dev.stream, keys, pw.ptr, ics.ptr, isn.ptr, half, pos.ptr, rope3, pools, (1, n), eps, dim, block)?;
                } else {
                    let (norms, rope) = ((iw.ptr, pw.ptr), (ics.ptr, isn.ptr, half));
                    k.picks.prepare_by(how);
                    let r = k.picks.prepare(
                        dev.stream,
                        &a,
                        &Index { qk: qk.ptr, norms, rope, rope3, iq: outs[3].ptr, keys, pools, slots: slots.ptr, heads, dim, block },
                    );
                    k.picks.prepare_by(Prepared::Taken);
                    r?;
                }
            }
            dev.sync()?;
            outs.iter()
                .zip(sizes)
                .map(|(b, w)| {
                    let mut v = vec![0u16; w];
                    b.read(0, &mut v)?;
                    Ok(v)
                })
                .collect()
        };
        let three = run(Prepared::Apart, false)?;
        let differ = |x: &[Vec<u16>], of: std::ops::Range<usize>| -> usize { of.map(|i| x[i].iter().zip(&three[i]).filter(|(x, y)| x != y).count()).sum() };
        let one = differ(&run(Prepared::Taken, false)?, 0..6);
        let own = differ(&run(Prepared::Taken, true)?, 5..6);
        let norm = differ(&run(Prepared::PoolNorm, false)?, 0..6);
        let alone = differ(&run(Prepared::Alone, true)?, 5..6);
        let pools = rows.iter().flatten().filter(|r| (r.1 + 1) % block == 0).count();
        // (pools of one token have no other row's)
        let held = one == 0 && own == 0 && norm > 0 && (alone > 0) == (block > 1) && pools > 0;
        ok &= held;
        let seen = |n: usize| if n > 0 { "seen" } else { "NOT SEEN" };
        println!(
            "{} a step's {} rows of {what}, prepared in one launch: {one} values not the three launches' bits, {own} of its {pools} pools' where each row's key has a place of its own; the pools normed by the queries' weights: {}{}",
            if held { "ok  " } else { "FAIL" },
            rows.iter().flatten().count(),
            seen(norm),
            if block > 1 { format!("; a pool that takes the step's own keys from the cache: {}", seen(alone)) } else { String::new() },
        );
    }
    Ok(ok)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tensor cores' form is every shape's of up to 16 heads to a key-value head; what does not take it says why.
    #[test]
    fn an_indexers_picks_go_to_the_tensor_cores_by_shape_and_what_does_not_says_why() {
        for (nq, nk) in [(16, 2), (24, 2), (8, 8), (36, 4), (32, 2)] {
            assert_eq!(Form::of(nq, nk, true), Form::Tiles, "{nq} heads over {nk}");
        }
        let why = |f: Form| match f {
            Form::Warps(why) => why,
            f => panic!("{f:?}"),
        };
        assert!(why(Form::of(34, 2, true)).contains("more than 16"));
        assert!(why(Form::of(16, 2, false)).contains("no tensor cores"));
    }

    /// A row that decodes is read in whole rounds of the picks it can have, never in more parts than there is room for; the ordinary cores' parts are the attention kind's.
    #[test]
    fn a_row_that_decodes_is_read_in_parts_by_the_picks_it_can_have() {
        for (tmax, parts) in [(1, 1), (64 * ROUNDS, 1), (64 * ROUNDS + 1, 2), (2051, 2051usize.div_ceil(64 * ROUNDS)), (1 << 20, SPLITS)] {
            assert_eq!(Form::Tiles.parts(tmax, SPLITS), parts, "{tmax} picks");
        }
        assert_eq!(Form::Warps("").parts(1, SPLITS), SPLITS);
        // (a step of a few rows: a round a part, and a budget of 2,048 with the tokens after the last pool in as many places as there are)
        assert_eq!([64, 65, 2_051, 1 << 20].map(|tmax| Form::Tiles.parts(tmax, 33)), [1, 2, 33, 33]);
    }
}
