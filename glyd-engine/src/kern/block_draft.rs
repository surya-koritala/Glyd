//! A block draft model's own kernels (kernels/block_draft.cu) with typed launches: the convolutions over a drafted block's rows and the choice of its tokens
//! among pairs (`kinds::DFlash`).

use crate::dev::Dev;
use crate::ffi::{err, Result, Stream};
use crate::launch;
use crate::runtime::kinds::{BlockConv, PairPick};

/// The kernels of a block draft model with typed launches.
pub struct KernBlockDraft {
    conv: crate::kt::bd_conv,
    pairs: crate::kt::bd_pairs,
    best: crate::kt::bd_best,
    rows: crate::kt::bd_rows,
    own_rows: crate::kt::bd_own_rows,
}

/// Why the kernels do not run a convolution of the form `c` over rows `d` wide, where they do not.
pub fn conv_refused(c: &BlockConv, d: usize) -> Option<String> {
    let fits = c.taps > 0 && c.group > 0 && c.group.is_multiple_of(8) && d.is_multiple_of(c.group);
    (!fits).then(|| {
        format!("a convolution of {} taps in groups of {} over rows {d} wide: groups of a multiple of 8 channels that divide the row", c.taps, c.group)
    })
}

/// Why the kernels do not choose among pairs of the form `p`, where they do not.
pub fn pairs_refused(p: &PairPick) -> Option<String> {
    let fits = (1..=crate::kern::TOPK).contains(&p.top) && (1..=1024).contains(&p.rank);
    (!fits).then(|| format!("a choice among {} candidates at rank {}: 1 to {} candidates and a rank of 1 to 1,024", p.top, p.rank, crate::kern::TOPK))
}

/// The most of a row's largest that `KernBlockDraft::best` finds (kernels/block_draft.cu `BD_BEST`): the candidates of the releases, and one more for a check's planted fault.
pub const BEST: usize = 17;

/// Whether `KernBlockDraft::best` finds the `top` largest of rows of `v` logits: each of the `top` threads whose own largest are the largest has at most `v` / 8,192 loads to be read again, one a thread of the
/// block's 1,024. What it does not take, `Kern::topk_rows` does.
pub fn best_takes(v: usize, top: usize) -> bool {
    (1..=BEST).contains(&top) && v.is_multiple_of(8) && v >= 8 * top && top * v.div_ceil(8192) <= 1024
}

impl KernBlockDraft {
    pub fn load(dev: &Dev) -> Result<KernBlockDraft> {
        Ok(KernBlockDraft { conv: dev.typed()?, pairs: dev.typed()?, best: dev.typed()?, rows: dev.typed()?, own_rows: dev.typed()? })
    }

    /// The rows of the blocks of `n` sequences, `each` a block, behind a step of which the GPU finds the rows kept: of sequence b the slot, the place of its last row kept and that row, as
    /// `Kern::step_ids` reads it, are at `slots`, `pos` and `from` (an int32 each), and `tok` holds what the step chose after its rows. Into `out` three lists of n each int32 (the rows' slots, their places from
    /// the one after that row on, and their last keys' places), and into `ids` (int64) and `ids32` (or 0) their tokens: that row's, then `noise`.
    ///
    /// # Safety
    /// Live device buffers of the sizes said, `tok` every row that `from` names.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn rows(
        &self,
        s: Stream,
        (slots, pos, from): (u64, u64, u64),
        (tok, noise): (u64, u32),
        (n, each): (usize, usize),
        out: u64,
        (ids, ids32): (u64, u64),
    ) -> Result<()> {
        let rows = n * each;
        if rows == 0 {
            return Ok(());
        }
        launch!(self.rows, [(rows as u32).div_ceil(256), 1, 1], [256, 1, 1], s; slots, pos, from, tok, noise as i32, n as i32, each as i32, out, ids, ids32)
    }

    /// The `top` largest of each of `rows` rows of `v` logits (f32), the largest first and equal ones by the smaller token: the first `top` of what `Kern::topk_rows` gives, into the same places (`TOPK` apart).
    /// A row is read once, where that reads it several times over.
    ///
    /// # Safety
    /// Live device buffers of the sizes said, the logits at a multiple of 16 bytes.
    pub unsafe fn best(&self, s: Stream, logits: u64, v: usize, rows: usize, top: usize, (cand, val): (u64, u64)) -> Result<()> {
        if !best_takes(v, top) {
            return err(format!("the {top} largest of rows of {v} logits in one reading"));
        }
        if rows == 0 {
            return Ok(());
        }
        launch!(self.best, [rows as u32, 1, 1], [1024, 1, 1], s; logits, v as i32, top as i32, crate::kern::TOPK as i32, cand, val)
    }

    /// Row i of x [n, k], for the token `ids[i]` (int64), the row of `own` [count, k] of that token where it is one of the `count` in `tokens` (int32, each once, the smallest first), and as it is where it is none.
    ///
    /// # Safety
    /// Live device buffers of the sizes said, x and `own` at multiples of 16 bytes.
    pub unsafe fn own_rows(&self, s: Stream, (ids, n): (u64, usize), (tokens, count): (u64, usize), own: u64, k: usize, x: u64) -> Result<()> {
        if !k.is_multiple_of(8) {
            return err(format!("a drafter's own rows of {k} values: not a multiple of 8"));
        }
        if n == 0 || count == 0 {
            return Ok(());
        }
        launch!(self.own_rows, [n as u32, 1, 1], [256, 1, 1], s; ids, tokens, count as i32, own, k as i32, x)
    }

    /// Side `side` (0 before the body, 1 after it) of the convolutions `c` over the `n` rows x [n, d], blocks of `block` rows, into y (another buffer): `base` bf16
    /// [2, taps, d], `w` bf16 [n, 2 taps d / group] the rows' own weights.
    ///
    /// # Safety
    /// Live device buffers of the sizes said, x, `base` and y at multiples of 16 bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn conv(&self, s: Stream, c: &BlockConv, side: usize, (x, w, base): (u64, u64, u64), y: u64, n: usize, d: usize, block: usize) -> Result<()> {
        if let Some(why) = conv_refused(c, d) {
            return err(why);
        }
        if n == 0 || block == 0 || side > 1 || x == y {
            return err(format!("side {side} of a block's convolutions over {n} rows of blocks of {block}, not in place"));
        }
        let grid = [d.div_ceil(2048) as u32, n as u32, 1];
        launch!(self.conv, grid, [256, 1, 1], s; x, w, base, y, d as i32, c.taps as i32, c.group as i32, side as i32, block as i32)
    }

    /// The tokens of the guessing rows of `n` sequences' blocks, in one launch: sequence b's rows are named by two int32 of `spans` (its first and how many), and their tokens chosen one after another by
    /// `p`'s scores, the first after the token `last[b]` (int32; below 0: the one at `tok[-1 - last[b]]`). Each row's `TOPK` largest logits and their tokens (`Kern::topk_rows`'s `cand` int32 and `val` f32, of
    /// which the first `p.top` are candidates), `h` bf16 [., rank] the rows' states projected (0 where they are no part of a score: `PairPick::state`), `before` and `after` bf16 [vocab, rank]; `out` int32
    /// a row; `scores` f32 [., top], or 0: not kept; `sums` f64 a row, or 0: a row's sum of exp(score - the largest). `drawn`: the asks of the sequences whose replies draw, one each, the list their
    /// numbers are in (`sampler::GuessAsk`), and where what the guesses are drawn from goes, by which each row's token is drawn from the scores; 0, 0, 0: the token of the best. `pos` (int32 a sequence): its
    /// first guess is of the token two places after that one, and has the number that is for it; 0: its first guess has its ask's first number.
    ///
    /// # Safety
    /// Live device buffers of the sizes said, every row named one of theirs; every candidate below `vocab`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn pairs(
        &self,
        s: Stream,
        p: &PairPick,
        (cand, val): (u64, u64),
        h: u64,
        (before, after, vocab): (u64, u64, usize),
        (spans, last, tok): (u64, u64, u64),
        n: usize,
        (out, scores, sums): (u64, u64, u64),
        drawn: (u64, u64, u64),
        pos: u64,
    ) -> Result<()> {
        if let Some(why) = pairs_refused(p) {
            return err(why);
        }
        if p.state != (h != 0) {
            return err(format!("a choice among pairs whose scores {} the rows' states", if p.state { "lack" } else { "take none of" }));
        }
        if n == 0 {
            return Ok(());
        }
        let threads = p.rank.max(p.top).div_ceil(32) as u32 * 32;
        let (cs, rank, top) = (crate::kern::TOPK as i32, p.rank as i32, p.top as i32);
        launch!(self.pairs, [n as u32, 1, 1], [threads, 1, 1], s; cand, val, cs, h, before, after, vocab as i32, rank, top, spans, last, tok, out, scores, sums, drawn.0, drawn.1, pos, drawn.2)
    }
}
