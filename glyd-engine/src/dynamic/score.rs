//! A prompt's log-probabilities made in its own passes (`ModelStep::score`): the head on every row of a chunk, not on its last alone.
//!
//! A prompt pass leaves the last layer's output of all its rows on the GPU and reads the head on the last one. A request that asks for its prompt's
//! log-probabilities needs the head on each row: here it runs after the layers on `Room::rows` rows at a time, each group's logits in one room, and what a
//! log-probability takes of a row (its largest logits, its sum of exponentials, the logit of the token that follows) is copied to the host before the next
//! group is written over it. The copies are in the stream's order, so the host waits once a chunk and not once a group.
//!
//! The figures are the prompt pass's: a row's last bits are those of the pass that ran it, as in every engine that reads a prompt's log-probabilities from its
//! pass. Where replies are exact the prompt is read a token a step instead (`Dyn::score_refusal`).

use super::Dyn;
use crate::dev::{copy_d2h_async, Buf, Pinned};
use crate::ffi::Result;
use crate::gpu_ops::GpuOps;
use crate::kern::TOPK;
use crate::sampler::{rank_among, Lp};
use crate::sched::Sample;

/// The rows the head takes at a time, at most (`Room::rows`: fewer where the head's product has a workspace for fewer). Each group reads the head's weights once,
/// so more rows read them fewer times. Whole scored prompts of 1,000 and 4,000 tokens were timed: on an L4 each step from 16 to 32 to 64 rows was faster, and on an
/// RTX 4080 SUPER, where the workspace held 24 rows of that model's head, 24 were faster than 16. Past 64 a product decodes its matrix first, and there is no room
/// for the head's. 64 rows of 262,144 logits are 32 MiB.
pub(super) const ROWS: usize = 64;

/// The bytes of logits held for groups of `rows` rows beside the `step` rows the step has for its users: none where those are as many. The planner counts them with
/// the step's buffers (`super::rows::StepRoom`).
pub(super) fn logits_bytes(vocab: usize, rows: usize, step: usize) -> usize {
    if step >= rows {
        0
    } else {
        2 * vocab * rows
    }
}

/// `ROWS`; in a development build GLYD_ENGINE_SCORE_ROWS, 1 to that.
fn rows_asked() -> usize {
    crate::tune!("GLYD_ENGINE_SCORE_ROWS").and_then(|v| v.parse().ok()).unwrap_or(ROWS).clamp(1, ROWS)
}

/// What the groups of a chunk's rows are read through.
pub(super) struct Room {
    /// The rows of a group.
    rows: usize,
    /// The rows' logits, where the step's own rows are fewer; else the step's own, which the prompt's last row is made in after the groups.
    logits: Option<Buf>,
    /// A group's largest logits (the token, its value) and its candidates (`TOPK` a row), its sums of exponentials, and the logits of the tokens that follow.
    best: [Buf; 2],
    top: [Buf; 2],
    sums: Buf,
    own: Buf,
    /// Where each row's next token is in its group's logits (a chunk's rows).
    at: Buf,
    /// The host's copies for a chunk's rows: the candidates' tokens, their values, the sums, the next tokens' logits (`Host`).
    host: Pinned,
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

/// The rows of one group at a time on the host, read where the GPU's figures do not say enough: more of the likeliest are listed than it has candidates (`TOPK`),
/// or a check asks for the rows. Each group is read over the one before, so a chunk of 2,048 rows holds no more of them than a group has.
struct Whole {
    vocab: usize,
    rows: Vec<u16>,
    /// How many of a row's logits have each value (`key`).
    seen: Vec<u32>,
    /// Of each row so far, its `k` largest logits, largest first and equal ones by the smaller token, and the next token's rank among all of them.
    lists: Vec<(Vec<(u32, f32)>, u32)>,
}

/// A bf16 value's bits as the number that grows with it, -0 and +0 the same (as `crate::sampler::key32`).
fn key(x: u16) -> usize {
    let x = if x == 0x8000 { 0 } else { x };
    (if x & 0x8000 != 0 { !x } else { x | 0x8000 }) as usize
}

fn float(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

impl Whole {
    fn new(rows: usize, vocab: usize) -> Whole {
        Whole { vocab, rows: vec![0; rows * vocab], seen: vec![0; 1 << 16], lists: Vec::new() }
    }

    /// The lists of the group's rows in `rows`, one for each of `next`, the tokens after them. bf16 has 65,536 values, so counting each finds the least one that is
    /// listed: a row is read through and not sorted, in about an eighth of the time `logprobs_of` took (100,352 and 262,144 logits, one core).
    fn list(&mut self, next: &[u32], k: usize) {
        for (row, &t) in self.rows.chunks(self.vocab).zip(next) {
            self.seen.fill(0);
            row.iter().for_each(|&x| self.seen[key(x)] += 1);
            let (mut n, mut least) = (0, 1 << 16);
            while n < k.min(row.len()) {
                least -= 1;
                n += self.seen[least] as usize;
            }
            let mut top: Vec<(u32, u16)> = row.iter().enumerate().filter(|x| key(*x.1) >= least).map(|(i, &x)| (i as u32, x)).collect();
            top.sort_by_key(|&(i, x)| (std::cmp::Reverse(key(x)), i));
            top.truncate(k);
            let rank = match row.get(t as usize).map(|&x| key(x)) {
                Some(own) => self.seen[own + 1..].iter().sum::<u32>() as usize + row[..t as usize].iter().filter(|&&x| key(x) == own).count() + 1,
                None => row.len() + 1,
            };
            self.lists.push((top.into_iter().map(|(i, x)| (i, float(x))).collect(), rank as u32));
        }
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
        let mut rows = rows_asked().min(self.chunk);
        if let Some(lm) = self.big.mats[self.big.d.lm].packed_opt() {
            // (as many rows as the head's product has a workspace for: the step's is not made anew, its graphs were captured on it)
            let fits =
                |m: usize| -> Result<bool> { Ok(self.lib.linear_workspace(lm.pack.is_twelve(), lm.pack.rows, lm.pack.cols, m as i64)? <= self.ws.bytes) };
            let mut fit = 0;
            while fit < rows && fits(fit + 1)? {
                fit += 1;
            }
            rows = fit;
        }
        if rows == 0 {
            return Ok(());
        }
        if crate::tune!("GLYD_ENGINE_SCORE_ROWS").is_some() {
            eprintln!("glyd: a scored prompt's head on {rows} rows at a time (a step has {})", self.head_room());
        }
        let (b, logits) = (|n: usize| Buf::zeroed(n), logits_bytes(v, rows, self.head_room()));
        self.score = Some(Room {
            rows,
            logits: (logits > 0).then(|| b(logits)).transpose()?,
            best: [b(4 * rows)?, b(4 * rows)?],
            top: [b(4 * TOPK * rows)?, b(4 * TOPK * rows)?],
            sums: b(8 * rows)?,
            own: b(4 * rows)?,
            at: b(4 * self.chunk)?,
            host: Pinned::new(Host::of(self.chunk).bytes)?,
        });
        Ok(())
    }

    /// Whether this engine holds the whole model alone: its layers from the first to the last, on one GPU.
    fn whole_here(&self) -> bool {
        self.stage.first && self.stage.last && super::tp::comm().is_none()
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

    /// The log-probabilities of the tokens after the first `ask.next.len()` rows of the pass of `n` rows that has run (its layers, not its head), into `ask`; then,
    /// where the prompt ends in it (`last`), the head on its last row, as a pass that is asked for nothing runs it: the reply's first token is drawn from it.
    ///
    /// # Safety
    /// As `forward`: right after such a pass of the big model, whose rows' last residual is on the GPU.
    pub(super) unsafe fn score_rows(&self, n: usize, last: bool, ask: &mut Ask) -> Result<()> {
        let (v, s, m) = (self.big.d.vocab, self.dev.stream, ask.next.len());
        let Some(r) = self.score.as_ref() else { return crate::ffi::err("no room for a prompt's log-probabilities") };
        if m > n {
            return crate::ffi::err(format!("the tokens after {m} rows of a pass of {n}"));
        }
        let (logits, host, h) = (r.logits.as_ref().map_or(self.big.logits.ptr, |b| b.ptr), Host::of(m), r.host.ptr as *mut u8);
        // (each row's next token as a place in its group's logits, which lie row after row; a token past the vocabulary has no logit: the row's first stands in)
        let at: Vec<i32> = ask.next.iter().enumerate().map(|(j, &t)| ((j % r.rows) * v + if (t as usize) < v { t as usize } else { 0 }) as i32).collect();
        r.at.write(0, &at)?;
        // (the layers' rows are done here, so that what follows is the head's time alone)
        self.dev.sync()?;
        let t = std::time::Instant::now();
        let mut whole = (ask.words || ask.k > TOPK).then(|| Whole::new(r.rows.min(m), v));
        for a in (0..m).step_by(r.rows) {
            let k = r.rows.min(m - a);
            self.head_at(&self.big, a, k, [logits, r.best[0].ptr, r.best[1].ptr])?;
            self.kern.topk_rows(s, logits, v as i32, k as u32, r.top[0].ptr, r.top[1].ptr)?;
            self.kern.exp_sum_rows(s, logits, v as i32, k as u32, r.best[1].ptr, 1.0, r.sums.ptr)?;
            self.kern.gather_row(s, logits, v, 0, r.at.ptr + (4 * a) as u64, k, r.own.ptr)?;
            let out = [
                (4 * TOPK * a, r.top[0].ptr, 4 * TOPK * k),
                (host.val + 4 * TOPK * a, r.top[1].ptr, 4 * TOPK * k),
                (host.sums + 8 * a, r.sums.ptr, 8 * k),
                (host.own + 4 * a, r.own.ptr, 4 * k),
            ];
            for (to, from, bytes) in out {
                copy_d2h_async(h.add(to) as *mut _, from, bytes, s)?;
            }
            if let Some(w) = whole.as_mut() {
                self.dev.sync()?;
                crate::dev::read_dev(logits, &mut w.rows[..k * v])?;
                if ask.words {
                    ask.rows.extend(w.rows[..k * v].chunks(v).map(|r| r.iter().map(|&x| float(x)).collect::<Vec<f32>>()));
                }
                if ask.k > TOPK {
                    w.list(&ask.next[a..a + k], ask.k);
                }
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
            // (as `Sched::lp_of` reads a step's row)
            let lse = c[0].1 as f64 + sum.ln();
            let x = c.iter().find(|x| x.0 == t).map_or(own, |x| x.1);
            let (top, rank) = match whole.as_mut().filter(|_| ask.k > TOPK) {
                Some(w) => std::mem::take(&mut w.lists[j]),
                None => (c[..ask.k].to_vec(), rank_among(&c, t)),
            };
            ask.lps.push(Lp {
                token: t,
                logprob: if (t as usize) < v { x as f64 - lse } else { f64::NEG_INFINITY },
                top: top.into_iter().map(|(u, y)| (u, y as f64 - lse)).collect(),
                rank,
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

    /// Past the GPU's candidates each row's list is read from the row: the tokens, their order and the rank that `logprobs_of` gives, with no more rows held at once
    /// than a group has, however long the chunk.
    #[test]
    fn the_rows_read_for_a_long_list_are_one_groups() {
        let (v, rows, chunk) = (700usize, 8usize, 100usize);
        // (few values, so that many are equal, and both zeros)
        let row = |j: usize| (0..v).map(|i| (((i * 7919 + j * 104_729) % 97) as f32 * 0.25 - 12.0) * if i % 5 == 0 { -1.0 } else { 1.0 }).collect::<Vec<f32>>();
        let next: Vec<u32> = (0..chunk).map(|j| ((j * 31) % (v + 3)) as u32).collect();
        for k in [TOPK + 1, 200, v, v + 10] {
            let mut w = Whole::new(rows, v);
            let held = w.rows.capacity();
            for a in (0..chunk).step_by(rows) {
                let n = rows.min(chunk - a);
                for j in 0..n {
                    let bits: Vec<u16> = row(a + j).iter().map(|x| (x.to_bits() >> 16) as u16).collect();
                    w.rows[j * v..(j + 1) * v].copy_from_slice(&bits);
                }
                w.list(&next[a..a + n], k);
            }
            assert_eq!((w.rows.capacity(), w.lists.len()), (held, chunk), "k {k}");
            assert!(held < (rows + 1) * v, "k {k}: {held}");
            for (j, (top, rank)) in w.lists.iter().enumerate() {
                let want = crate::sampler::logprobs_of(&row(j), next[j], k, None);
                assert_eq!((top.iter().map(|x| x.0).collect::<Vec<_>>(), *rank), (want.top.iter().map(|x| x.0).collect(), want.rank), "k {k}, row {j}");
                assert!(top.iter().all(|&(t, x)| row(j)[t as usize] == x), "k {k}, row {j}");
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

    /// The room of any model, beside the memory a server's blocks leave for the host tier through, is within what a plan holds for the executor's work past the most that
    /// work held of any model (`plan::DYNAMIC_WORK`: of 4 users of 32,768 tokens). A model whose steps' buffers are counted at more than that has the room in its
    /// count (`StepRoom`).
    #[test]
    fn the_logits_for_scoring_are_within_the_plans_work() {
        const MOST_HELD: u64 = 1_423_060_216;
        for vocab in [32_000, 152_064, 262_144, 320_000] {
            assert_eq!((logits_bytes(vocab, ROWS, ROWS), logits_bytes(vocab, ROWS, 2 * ROWS)), (0, 0));
            let more = logits_bytes(vocab, ROWS, 1);
            assert_eq!(more, 2 * vocab * ROWS);
            let held = MOST_HELD + (super::super::kvhost::GATHER + more) as u64;
            assert!(held <= crate::plan::dynamic_work_for(4, 32_768), "{vocab}: {more}");
        }
    }
}
