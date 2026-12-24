//! A prompt's log-probabilities made in its own passes (`ModelStep::score`): the head on every row of a chunk, not on its last alone.
//!
//! A prompt pass leaves the last layer's output of all its rows on the GPU and reads the head on the last one. A request that asks for its prompt's
//! log-probabilities needs the head on each row: here it runs after the layers, a block of the vocabulary's entries at a time on all the rows (`COLS`). A
//! block's weights are decoded once for the chunk and its logits are one product; what a log-probability takes of a row (its largest logits, its sum of
//! exponentials, the logit of the token that follows) goes from block to block, so a row's whole logits are never held.
//!
//! The logits are fp32: the product's sums as they are. A step's are bf16, 8 bits of significand: between 16 and 32 they are 0.125 apart, past 32 0.25, and a
//! difference of two of them no finer. A figure that a text is judged by is not rounded so, though the reply's own (`logprobs`) are of the logits its token was
//! chosen from.
//!
//! A head whose matrix is not decoded a block at a time (`Dyn::head_source`) runs as a step's does, on `WHOLE` rows at a time, and its logits are a step's: bf16.
//!
//! The figures are the prompt pass's: a row's last bits are those of the pass that ran it, as in every engine that reads a prompt's log-probabilities from its
//! pass. Where replies are exact the prompt is read a token a step instead (`Dyn::score_refusal`).

use super::{Dyn, HeadAfter};
use crate::dev::{copy_d2h_async, Buf, Pinned};
use crate::ffi::Result;
use crate::gpu_ops::GpuOps;
use crate::kern::{HeadSteps, TOPK};
use crate::sampler::{rank_among, Lp};
use crate::sched::Sample;

/// The rows of a chunk the room is for: a longer chunk's are taken in groups of these.
const ROWS: usize = 2048;

/// The entries of the vocabulary a block has, at most. Whole scored prompts of 1,000 and 4,000 tokens were timed at 512 to 8,192 entries, on an RTX 4080 SUPER with two
/// models (heads of 100,352 entries, 2,560 wide, and of 128,000, 2,048 wide) and on an L4 with the second: each step up was faster, the last, from 4,096 to 8,192, by less
/// than a tenth for twice the memory. On the L4 2,048 were slower than whole rows, 4,096 were not.
const COLS: usize = 4096;

/// The most memory a block's weights take as they are decoded: a head too wide for `COLS` entries in it has fewer a block. Chosen, as much as the logits of a block of `COLS` for `ROWS` rows.
const WEIGHTS: usize = 32 << 20;

/// The rows a head that is not decoded by blocks takes at a time, at most: fewer where its product has a workspace for fewer. Each group reads the head's weights
/// once, so more rows read them fewer times. Whole scored prompts of 1,000 and 4,000 tokens were timed: on an L4 each step from 16 to 32 to 64 rows was faster,
/// and on an RTX 4080 SUPER, where the workspace held 24 rows of that model's head, 24 were faster than 16. Past 64 a product decodes its matrix first, and there
/// is no room for the head's. 64 rows of 262,144 logits are 32 MiB.
const WHOLE: usize = 64;

/// The entries a block has of a head of `vocab` entries, `hidden` wide: `COLS`, or as many as `WEIGHTS` holds, a multiple of 64.
fn cols_of(vocab: usize, hidden: usize) -> usize {
    COLS.min(WEIGHTS / (2 * hidden) / 64 * 64).max(64).min(vocab)
}

/// The bytes of a room for `rows` rows and blocks of `cols` entries of a head `hidden` wide: the blocks' weights, their logits, their largest, and the rows' figures
/// (`Room`).
fn room_bytes(hidden: usize, rows: usize, cols: usize) -> usize {
    2 * cols * hidden + 4 * rows * cols + rows * (4 * 4 * TOPK + 16)
}

/// The most memory a model's room takes on the GPU for prompts in chunks of `chunk`: by blocks, or whole rows where that is more. The planner counts it
/// (`super::rows::StepRoom`), which does not know how the head's matrix is held.
pub(super) fn most_bytes(vocab: usize, hidden: usize, chunk: usize) -> usize {
    let whole = 2 * vocab * WHOLE.min(chunk) + WHOLE.min(chunk) * (4 * 2 * TOPK + 16) + 4 * chunk;
    room_bytes(hidden, ROWS.min(chunk), cols_of(vocab, hidden)).max(whole)
}

/// `cols_of`; in a development build GLYD_ENGINE_SCORE_COLS, a multiple of 64, or 0: whole rows, whatever the head's matrix is held in.
fn cols_asked(vocab: usize, hidden: usize) -> usize {
    crate::tune!("GLYD_ENGINE_SCORE_COLS").and_then(|v| v.parse::<usize>().ok()).map_or(cols_of(vocab, hidden), |c| c.next_multiple_of(64).min(1 << 16))
}

/// How the head's logits are made for a group of rows.
enum Logits {
    /// A block of `cols` entries at a time: its weights (bf16; none where the matrix is held so), its logits (fp32), and its largest logits (the token's place
    /// in it, its value), `TOPK` a row.
    Blocks { cols: usize, weights: Option<Buf>, logits: Buf, top: [Buf; 2] },
    /// The step's own head on whole rows: their logits (bf16; none where the step's own room holds as many rows), each row's best token and its logit.
    Whole { logits: Option<Buf>, best: [Buf; 2] },
}

/// What a chunk's rows are read through.
pub(super) struct Room {
    /// The rows of a group.
    rows: usize,
    logits: Logits,
    /// The rows' figures: the largest logits' tokens and values (`TOPK` a row), the sums of exponentials, the logits of the tokens that follow.
    tok: Buf,
    val: Buf,
    sums: Buf,
    own: Buf,
    /// Each row's next token (a chunk's rows), or for whole rows where it is in its group's logits.
    next: Buf,
    /// The host's copies for a chunk's rows (`Host`).
    host: Pinned,
}

/// Where the head's weights come from where its logits are made by blocks.
enum Source<'a> {
    Decoded(&'a crate::weights::PackBuf),
    Held(u64),
}

/// Lists of more of the likeliest than the GPU's candidates (`TOPK`), made on the host from the rows' logits as each part of them is read, so that no row is held:
/// a row's list has the `k` largest so far, and of the next part only what is larger than the least of them is looked at.
struct Long {
    k: usize,
    lists: Vec<(Vec<(u32, f32)>, f32)>,
}

impl Long {
    fn new(k: usize, rows: usize) -> Long {
        Long { k, lists: vec![(Vec::new(), f32::NEG_INFINITY); rows] }
    }

    /// Row `j`'s logits from the vocabulary's entry `v0` on; the parts of a row come in order.
    fn add(&mut self, j: usize, v0: usize, part: &[f32]) {
        let (list, least) = &mut self.lists[j];
        for (i, &x) in part.iter().enumerate() {
            if x > *least || list.len() < self.k {
                list.push(((v0 + i) as u32, x));
            }
        }
        if list.len() > self.k {
            list.select_nth_unstable_by(self.k - 1, by_logit);
            list.truncate(self.k);
        }
        if list.len() == self.k {
            *least = list.iter().map(|x| x.1).fold(f32::INFINITY, f32::min);
        }
    }

    /// Row `j`'s list, largest first.
    fn take(&mut self, j: usize) -> Vec<(u32, f32)> {
        let mut l = std::mem::take(&mut self.lists[j].0);
        l.sort_unstable_by(by_logit);
        l
    }
}

/// The larger logit first, equal ones by the smaller token.
fn by_logit(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(a.0.cmp(&b.0))
}

/// Where a chunk's figures are in the host's room, for `n` rows: the candidates' tokens at 0, then their values, the sums, the next tokens' logits.
struct Host {
    val: usize,
    sums: usize,
    own: usize,
    bytes: usize,
}

impl Host {
    fn of(n: usize) -> Host {
        let (val, sums) = (4 * TOPK * n, 8 * TOPK * n);
        Host { val, sums, own: sums + 8 * n, bytes: sums + 12 * n }
    }
}

/// What a chunk's rows are asked for: the token after each (`ModelStep::score`), the likeliest beside it, and whether the rows themselves are read.
pub(super) struct Ask<'a> {
    pub next: &'a [u32],
    pub k: usize,
    pub words: bool,
    pub lps: Vec<Lp>,
    pub rows: Vec<Vec<f32>>,
    /// The time the head took on the rows, after the layers (`crate::sched::Scored::head`).
    pub head: std::time::Duration,
}

impl Dyn {
    /// The room for a prompt's log-probabilities, made as the step is made ready to serve (`reserve_draw_rooms`): none where `score_refusal` says why not.
    pub(super) fn score_room(&mut self) -> Result<()> {
        let v = self.big.d.vocab;
        if self.score.is_some() || self.host_sampling || !v.is_multiple_of(8) || v < TOPK || !self.whole_here() {
            return Ok(());
        }
        let b = |n: usize| Buf::zeroed(n);
        let cols = cols_asked(v, self.big.d.hidden);
        let (rows, logits) = match self.head_source().filter(|_| cols > 0) {
            Some(from) => {
                let (rows, cols) = (ROWS.min(self.chunk), cols.min(v));
                let weights = matches!(from, Source::Decoded(_)).then(|| b(2 * cols * self.big.d.hidden)).transpose()?;
                (rows, Logits::Blocks { cols, weights, logits: b(4 * cols * rows)?, top: [b(4 * TOPK * rows)?, b(4 * TOPK * rows)?] })
            }
            None => {
                let mut rows = WHOLE.min(self.chunk);
                if let Some(lm) = self.big.mats[self.big.d.lm].packed_opt() {
                    // (as many rows as the head's product has a workspace for: the step's is not made anew, its graphs were captured on it)
                    let fits = |m: usize| -> Result<bool> {
                        Ok(self.lib.linear_workspace(lm.pack.is_twelve(), lm.pack.rows, lm.pack.cols, m as i64)? <= self.ws.bytes)
                    };
                    let mut fit = 0;
                    while fit < rows && fits(fit + 1)? {
                        fit += 1;
                    }
                    rows = fit;
                }
                if rows == 0 {
                    return Ok(());
                }
                let logits = (self.head_room() < rows).then(|| b(2 * v * rows)).transpose()?;
                (rows, Logits::Whole { logits, best: [b(4 * rows)?, b(4 * rows)?] })
            }
        };
        if crate::tune!("GLYD_ENGINE_SCORE_COLS").is_some() {
            match &logits {
                Logits::Blocks { cols, .. } => eprintln!("glyd: a scored prompt's head on {cols} entries of {v} at a time, {rows} rows, fp32 logits"),
                Logits::Whole { .. } => eprintln!("glyd: a scored prompt's head on {rows} whole rows at a time, bf16 logits"),
            }
        }
        self.score = Some(Room {
            rows,
            logits,
            tok: b(4 * TOPK * rows)?,
            val: b(4 * TOPK * rows)?,
            sums: b(8 * rows)?,
            own: b(4 * rows)?,
            next: b(4 * self.chunk)?,
            host: Pinned::new(Host::of(self.chunk).bytes)?,
        });
        Ok(())
    }

    /// Whether this engine holds the whole model alone: its layers from the first to the last, on one GPU.
    fn whole_here(&self) -> bool {
        self.stage.first && self.stage.last && super::tp::comm().is_none()
    }

    /// Where a block of the head's weights comes from: its matrix held in a layout whose rows are decoded, or held as it is, of a shape the engine's own dense
    /// product takes. None: neither (FP8 with its scales, a rotated basis).
    fn head_source(&self) -> Option<Source<'_>> {
        let (v, hid) = (self.big.d.vocab, self.big.d.hidden);
        if !v.is_multiple_of(64) || !hid.is_multiple_of(64) {
            return None;
        }
        match &self.big.mats[self.big.d.lm] {
            crate::kern35::Mat::Packed(p) => (p.pack.rows == v as i64 && p.pack.cols == hid as i64 && p.tp_rows == 0).then_some(Source::Decoded(p)),
            crate::kern35::Mat::Dense(b, rows, cols) => (*rows == v && *cols == hid).then_some(Source::Held(b.ptr)),
            crate::kern35::Mat::F8(_) | crate::kern35::Mat::Hb(_) => None,
        }
    }

    /// Why a prompt's log-probabilities are read a token a step here; None: `score_rows` makes them.
    pub(super) fn score_refusal(&self) -> Option<&'static str> {
        if super::rows::exact() || self.exact_rows() {
            return Some("replies are exact here (--exact-replies)");
        }
        if !self.whole_here() {
            return Some("the model runs across several GPUs");
        }
        self.score.is_none().then_some("this model's head has no room for more rows than a step's")
    }

    /// What the big model's head does after its product.
    fn head_steps(&self) -> HeadSteps {
        let (d, small) = (&self.big.d, &self.big.small);
        let (mult, cap) = match super::head_after(d.softcap, d.logit_mult) {
            HeadAfter::Scaled { mult, cap } => (mult, cap),
            HeadAfter::Capped(cap) => (0.0, cap),
            HeadAfter::Nothing => (0.0, 0.0),
        };
        let at = |k: Option<usize>| k.map_or(0, |k| small[k].ptr);
        let masked = d.masked.map_or((0, 0), |(a, b)| (a as i32, (b as usize).min(d.vocab) as i32));
        HeadSteps { chan: at(d.logit_chan), mult, cap, fix: at(d.correction), masked }
    }

    /// The figures of `k` rows of the last pass from its row `a` on, into the room (`Room::{tok, val, sums, own}`), their next tokens at `next`: the head by blocks.
    /// It needs of the pass nothing but its rows' residual, so a decode step's rows go through it as a prompt's do. `each`: called after each block with its first
    /// entry, its entries and where its fp32 logits are, before the next block's are written over them.
    ///
    /// # Safety
    /// As `score_rows`; the stream runs what the room is read for before the next group.
    unsafe fn head_blocks(&self, r: &Room, a: usize, k: usize, next: u64, mut each: impl FnMut(usize, usize, u64) -> Result<()>) -> Result<()> {
        let (v, hid, s) = (self.big.d.vocab, self.big.d.hidden, self.dev.stream);
        let (Logits::Blocks { cols, weights, logits, top }, Some(from)) = (&r.logits, self.head_source()) else {
            return crate::ffi::err("a head that is not made by blocks");
        };
        let (hl, steps) = (self.head_rows_in(&self.big, a, k)?, self.head_steps());
        for v0 in (0..v).step_by(*cols) {
            let b = (*cols).min(v - v0);
            let w = match (&from, weights) {
                (Source::Decoded(p), Some(w)) => {
                    self.lib.unpack(&p.pack, v0 as i64, b as i64, w.ptr, s)?;
                    w.ptr
                }
                (Source::Held(at), _) => at + (2 * v0 * hid) as u64,
                (Source::Decoded(_), None) => return crate::ffi::err("no room for a block of the head's weights"),
            };
            self.kern.gemm_f32_wide(s, hl, w, logits.ptr, k as i32, b as i32, hid as i32)?;
            if !steps.none() {
                self.kern.logits_steps(s, logits.ptr, k, b, v0, &steps)?;
            }
            self.kern.topk_f32(s, logits.ptr, b, k, 0, top[0].ptr, top[1].ptr)?;
            self.kern.logits_fold(s, logits.ptr, k, b, v0, next, [top[0].ptr, top[1].ptr], [r.tok.ptr, r.val.ptr, r.sums.ptr, r.own.ptr])?;
            each(v0, b, logits.ptr)?;
        }
        Ok(())
    }

    /// The log-probabilities of the tokens after the first `ask.next.len()` rows of the pass of `n` rows that has run (its layers, not its head), into `ask`; then,
    /// where the prompt ends in it (`last`), the head on its last row, as a pass that is asked for nothing runs it: the reply's first token is drawn from it.
    ///
    /// # Safety
    /// As `forward`: right after such a pass of the big model, whose rows' last residual is on the GPU.
    pub(super) unsafe fn score_rows(&self, n: usize, last: bool, ask: &mut Ask) -> Result<()> {
        let (v, s, m) = (self.big.d.vocab, self.dev.stream, ask.next.len());
        let Some(r) = self.score.as_ref() else { return crate::ffi::err("no room for a prompt's log-probabilities") };
        if m > n || n > self.chunk {
            return crate::ffi::err(format!("the tokens after {m} rows of a pass of {n}, where a pass has {}", self.chunk));
        }
        let (host, h) = (Host::of(m), r.host.ptr as *mut u8);
        // (by blocks each row's next token; for whole rows its place in the group's logits, which lie row after row: a token past the vocabulary has no logit, the
        // row's first stands in)
        let whole = matches!(r.logits, Logits::Whole { .. });
        let place = |j: usize, t: usize| if whole { (j % r.rows) * v + if t < v { t } else { 0 } } else { t };
        r.next.write(0, &ask.next.iter().enumerate().map(|(j, &t)| place(j, t as usize) as i32).collect::<Vec<i32>>())?;
        let mut long = (ask.k > TOPK).then(|| Long::new(ask.k, m));
        // (the layers' rows are done here, so that what follows is the head's time alone)
        self.dev.sync()?;
        let t = std::time::Instant::now();
        for a in (0..m).step_by(r.rows) {
            let k = r.rows.min(m - a);
            if ask.words {
                ask.rows.extend((0..k).map(|_| Vec::with_capacity(v)));
            }
            // (a part of the group's logits on the host, `b` entries a row from `v0` on, its row `j` the first: for a check the rows, for longer lists than the
            // candidates what they take)
            let words = ask.words;
            let rows = &mut ask.rows;
            let mut read = |j: usize, v0: usize, b: usize, w: &[f32]| {
                for (j, part) in w.chunks(b).enumerate().map(|(i, x)| (a + j + i, x)) {
                    if words {
                        rows[j].extend_from_slice(part);
                    }
                    if let Some(l) = long.as_mut() {
                        part.chunks(COLS).enumerate().for_each(|(i, x)| l.add(j, v0 + i * COLS, x));
                    }
                }
            };
            let wanted = words || ask.k > TOPK;
            match &r.logits {
                Logits::Blocks { cols, .. } => {
                    let mut w = vec![0f32; if wanted { k * cols } else { 0 }];
                    self.head_blocks(r, a, k, r.next.ptr + (4 * a) as u64, |v0, b, at| {
                        if wanted {
                            self.dev.sync()?;
                            crate::dev::read_dev(at, &mut w[..k * b])?;
                            read(0, v0, b, &w[..k * b]);
                        }
                        Ok(())
                    })?;
                }
                Logits::Whole { logits, best } => {
                    let logits = logits.as_ref().map_or(self.big.logits.ptr, |b| b.ptr);
                    self.head_at(&self.big, a, k, [logits, best[0].ptr, best[1].ptr])?;
                    self.kern.topk_rows(s, logits, v as i32, k as u32, r.tok.ptr, r.val.ptr)?;
                    self.kern.exp_sum_rows(s, logits, v as i32, k as u32, best[1].ptr, 1.0, r.sums.ptr)?;
                    self.kern.gather_row(s, logits, v, 0, r.next.ptr + (4 * a) as u64, k, r.own.ptr)?;
                    if wanted {
                        self.dev.sync()?;
                        let mut w = vec![0u16; k * v];
                        crate::dev::read_dev(logits, &mut w)?;
                        let mut row = vec![0f32; v];
                        for (j, x) in w.chunks(v).enumerate() {
                            row.iter_mut().zip(x).for_each(|(y, &x)| *y = f32::from_bits((x as u32) << 16));
                            read(j, 0, v, &row);
                        }
                    }
                }
            }
            let out = [
                (4 * TOPK * a, r.tok.ptr, 4 * TOPK * k),
                (host.val + 4 * TOPK * a, r.val.ptr, 4 * TOPK * k),
                (host.sums + 8 * a, r.sums.ptr, 8 * k),
                (host.own + 4 * a, r.own.ptr, 4 * k),
            ];
            for (to, from, bytes) in out {
                copy_d2h_async(h.add(to) as *mut _, from, bytes, s)?;
            }
        }
        if last {
            self.logits_pass(&self.big, n, 1)?;
        }
        self.dev.sync()?;
        for (j, &t) in ask.next.iter().enumerate() {
            // SAFETY: the pinned room holds `m` rows' figures at `host`'s places, copied by the stream, which has run (synchronized above).
            let (c, sum, own) = (
                crate::kern::read_candidates(h as *const u8, 0, host.val, j),
                *(h.add(host.sums + 8 * j) as *const f64),
                *(h.add(host.own + 4 * j) as *const f32),
            );
            // (as `Sched::lp_of` reads a step's row; a token past the vocabulary has no logit)
            let lse = c[0].1 as f64 + sum.ln();
            let list = long.as_mut().map(|l| l.take(j));
            let list = list.as_deref().unwrap_or(&c);
            ask.lps.push(Lp {
                token: t,
                logprob: if (t as usize) < v { own as f64 - lse } else { f64::NEG_INFINITY },
                top: list[..ask.k.min(list.len())].iter().map(|&(u, y)| (u, y as f64 - lse)).collect(),
                rank: rank_among(list, t),
            });
        }
        ask.head = t.elapsed();
        Ok(())
    }

    /// `ModelStep::score`: `tokens` at `start` of sequence `slot`, a prompt's chunk alone, as `ModelStep::prefill` runs it.
    pub(super) fn score_chunk(&mut self, slot: usize, start: usize, tokens: &[u32], last: bool, ask: &mut Ask) -> Result<Option<Sample>> {
        if let Some(why) = self.score_refusal() {
            return crate::ffi::err(format!("a prompt's log-probabilities in its own passes: {why}"));
        }
        self.prefill_asked(slot, start, tokens, last, Some(ask))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Past the GPU's candidates each row's list is made from the row's parts as they are read: the tokens and the order that `logprobs_of` gives of the whole row,
    /// however it is cut, with no more held of a row than its list and a part's larger ones.
    #[test]
    fn a_long_list_is_the_whole_rows_however_it_is_cut() {
        let v = 5_000usize;
        // (few values, so that many are equal, and both zeros)
        let row = |j: usize| (0..v).map(|i| (((i * 7919 + j * 104_729) % 97) as f32 * 0.25 - 12.0) * if i % 5 == 0 { -1.0 } else { 1.0 }).collect::<Vec<f32>>();
        for (k, cut) in [(TOPK + 1, 2048), (TOPK + 1, 64), (200, 640), (3000, 2048), (v, 2048), (v + 10, 512)] {
            let mut l = Long::new(k, 3);
            for v0 in (0..v).step_by(cut) {
                (0..3).for_each(|j| l.add(j, v0, &row(j)[v0..(v0 + cut).min(v)]));
                assert!(l.lists.iter().all(|x| x.0.len() <= k && x.0.capacity() <= 2 * (k + cut)), "k {k}, cut {cut}");
            }
            for j in 0..3 {
                let (got, want) = (l.take(j), crate::sampler::logprobs_of(&row(j), 0, k, None).top);
                assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), want.iter().map(|x| x.0).collect::<Vec<_>>(), "k {k}, cut {cut}, row {j}");
                assert!(got.iter().all(|&(t, x)| row(j)[t as usize] == x), "k {k}, cut {cut}, row {j}");
            }
        }
    }

    /// A chunk's figures lie one after another in the host's room, the sums (f64) on their own size, and none past its end.
    #[test]
    fn the_hosts_room_holds_every_rows_figures() {
        for n in [1, 15, 512, 2048] {
            let h = Host::of(n);
            assert_eq!((h.val, h.sums - h.val, h.own - h.sums, h.bytes - h.own), (4 * TOPK * n, 4 * TOPK * n, 8 * n, 4 * n));
            assert_eq!(h.sums % 8, 0);
        }
    }

    /// The room of any head, beside the memory a server's blocks leave for the host tier through, is within what a plan holds for the executor's work past the most
    /// that work held of any model (`plan::DYNAMIC_WORK`: of 4 users of 32,768 tokens). A model whose steps' buffers are counted at more than that has the room in
    /// its count (`StepRoom`).
    #[test]
    fn the_room_for_scoring_is_within_the_plans_work() {
        const MOST_HELD: u64 = 1_423_060_216;
        for hidden in [576, 1_024, 2_560, 4_096, 7_168, 8_192, 16_384] {
            for vocab in [2_048, 32_000, 152_064, 262_144, 320_000] {
                let (more, cols) = (most_bytes(vocab, hidden, ROWS), cols_of(vocab, hidden));
                assert!(cols > 0 && 2 * cols * hidden <= WEIGHTS && (cols == vocab || cols.is_multiple_of(64)), "{vocab} by {hidden}: {cols}");
                let held = MOST_HELD + (super::super::kvhost::GATHER + more) as u64;
                assert!(held <= crate::plan::dynamic_work_for(4, 32_768), "{vocab} by {hidden}: {more}");
            }
        }
    }
}
