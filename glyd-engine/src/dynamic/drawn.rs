//! The guesses of a draft head or a draft model for the replies that draw (`sampler::GuessDraws`, kernels/guesses.cu).
//!
//! A pass of a drafter leaves the largest logit's token at each of its rows. For a reply that draws, a kernel queued behind the pass puts another in its place: a draw from the drafter's row at the
//! reply's temperature and cuts, with the number the model's own draw of that token takes. The host says those numbers before the pass (`ModelStep::guess_draws`), so that nothing waits for it, in the
//! rounds of one sequence (`Dyn::spec_round`) as in a server's steps. A sequence nothing was said of keeps the largest logits' tokens, as does a token there is no number for.
use super::{Draft, Dyn, ModelDesc};
use crate::dev::{copy_h2d_async, Buf, Pinned};
use crate::ffi::{err, Result};
use crate::kern::TOPK;
use crate::sampler::{GuessAsk, GuessDraws};

const ASK: usize = std::mem::size_of::<GuessAsk>();

/// The room the guesses of a pass are drawn in.
pub(super) struct Drawn {
    /// The most guesses of a pass, and the most numbers they take.
    rows: usize,
    numbers: usize,
    /// The largest logits of the pass's rows and their tokens, largest first. None for a block draft model that chooses among pairs, whose kernel has its own (`block::BlockRun`).
    top: Option<(Buf, Buf)>,
    /// The asks, the rows and the numbers of a pass, as the host writes them, and on the GPU.
    host: Pinned,
    lists: Buf,
    /// What each sequence's guesses are drawn with, by its slot.
    told: Vec<(usize, GuessDraws)>,
}

/// Where a pass's asks, rows (as `step_ids` reads them) and numbers are on the GPU (`Dyn::lay_draws`).
#[derive(Clone, Copy)]
pub(super) struct Laid {
    pub(super) asks: u64,
    pub(super) rows: u64,
    pub(super) points: u64,
}

impl Laid {
    /// Ask `j` and the numbers, as the kernel that chooses among pairs reads them (`KernBlockDraft::pairs`).
    pub(super) fn of(&self, j: usize) -> (u64, u64) {
        (self.asks + (ASK * j) as u64, self.points)
    }
}

/// Where the rows are that guesses are drawn at: a list of them and, where they are of other places than the asks', the places of the rows the first guesses are made at, with how many guesses were made
/// since (kernels/guesses.cu `guess_rows`).
#[derive(Clone, Copy)]
pub(super) struct Places {
    pub(super) rows: u64,
    pub(super) pos: u64,
    pub(super) guess: usize,
}

/// A development build's GLYD_ENGINE_GUESS_HEAT: the guesses are drawn at so many hundredths of the replies' temperatures (100 as it is, any above 0).
fn heat() -> f32 {
    crate::tune!("GLYD_ENGINE_GUESS_HEAT").and_then(|v| v.parse::<f32>().ok()).filter(|&v| v > 0.0).map_or(1.0, |v| v / 100.0)
}

/// Whether the replies that draw are guessed by draws, in a development build without GLYD_ENGINE_GUESS_DRAWN=0 and in a release; else by the drafter's largest logits, as every other.
pub(crate) fn asked() -> bool {
    crate::tune!("GLYD_ENGINE_GUESS_DRAWN").as_deref() != Some("0")
}

/// Whether the drafter `h` chooses its tokens among pairs, by a kernel that has their candidates.
fn among_pairs(h: &ModelDesc) -> bool {
    super::block::front(h).is_some_and(|f| f.3.is_some())
}

/// The bytes of the room (`Drawn::new`) for a guess of a pass of the drafter `h`, which makes `each` at most a sequence.
pub(super) fn row_bytes(h: &ModelDesc, each: usize) -> usize {
    (if among_pairs(h) { 0 } else { 8 * TOPK }) + ASK + 4 + 8 * (each + 1)
}

impl Drawn {
    /// The room for passes of up to `rows` guesses of the drafter `h`, `each` at most a sequence. None where its row is of a width whose largest logits no kernel gives.
    pub(super) fn new(h: &ModelDesc, rows: usize, each: usize) -> Result<Option<Drawn>> {
        let pairs = among_pairs(h);
        if !pairs && !h.vocab.is_multiple_of(8) {
            return Ok(None);
        }
        // (a sequence has a number for each of its rows in the step and each guess after them)
        let (rows, numbers) = (rows.max(1), rows.max(1) * (each + 1));
        let bytes = (ASK + 4) * rows + 8 + 8 * numbers;
        let top = if pairs { None } else { Some((Buf::zeroed(4 * TOPK * rows)?, Buf::zeroed(4 * TOPK * rows)?)) };
        Ok(Some(Drawn { rows, numbers, top, host: Pinned::new(bytes)?, lists: Buf::zeroed(bytes)?, told: Vec::new() }))
    }

    #[cfg(feature = "dev")]
    pub(super) fn bytes(&self) -> usize {
        self.lists.bytes + self.top.as_ref().map_or(0, |t| t.0.bytes + t.1.bytes)
    }
}

/// The asks of the guesses `at` (each its sequence's slot and the place of the token it is for) by what each sequence was `told`, `most` numbers in all: the asks, and the list of the numbers. A guess that
/// has none asks for no draw.
fn asks_of(told: &[(usize, GuessDraws)], at: impl Iterator<Item = (usize, usize)>, most: usize, heat: f32) -> (Vec<GuessAsk>, Vec<u64>) {
    let (mut points, mut first) = (Vec::new(), Vec::new());
    for (_, d) in told {
        first.push(points.len());
        points.extend(d.points.iter().take(most - points.len()));
    }
    first.push(points.len());
    let ask = |(slot, token): (usize, usize)| {
        let i = told.iter().position(|t| t.0 == slot)?;
        let (skip, n) = (token.checked_sub(told[i].1.from)?, first[i + 1] - first[i]);
        let a = told[i].1.ask(first[i] + skip, heat);
        (skip < n).then_some(GuessAsk { from: token as i32, n: (n - skip) as i32, ..a })
    };
    (at.map(|x| ask(x).unwrap_or_default()).collect(), points)
}

impl Dyn {
    /// `ModelStep::guess_draws`: what the guesses of the passes to come are drawn with, in place of what was said before.
    pub(super) fn tell_draws(&mut self, of: Vec<(i32, GuessDraws)>) {
        if let Some(x) = &mut self.drawn {
            x.told = of.into_iter().map(|(slot, d)| (slot as usize, d)).collect();
        }
    }

    /// The same for the one sequence of a round of its own, whose tokens `sampler` draws: `after` tokens of it are known, so the first guess is of the one behind them. None: no guess is drawn.
    pub(super) fn tell_round(&mut self, sampler: Option<&crate::sampler::Sampler>, after: usize, guesses: usize) {
        let of = sampler.filter(|_| asked()).and_then(|s| s.guess_draws(after, 0, guesses));
        self.tell_draws(of.map(|d| (self.seq as i32, d)).into_iter().collect());
    }

    /// The asks of the guesses `at` of a pass (each its sequence's slot, the place of the token it is for and its row) copied to the GPU, behind what is queued. None where none of them is drawn.
    ///
    /// # Safety
    /// The copy that this queued last has run.
    pub(super) unsafe fn lay_draws(&self, at: &[(usize, usize, usize)]) -> Result<Option<Laid>> {
        let Some(x) = self.drawn.as_ref().filter(|x| !x.told.is_empty()) else { return Ok(None) };
        let (asks, points) = asks_of(&x.told, at.iter().map(|a| (a.0, a.1)), x.numbers, heat());
        if asks.iter().all(|a| a.n == 0) {
            return Ok(None);
        }
        let n = at.len();
        if n > x.rows {
            return err(format!("{n} guesses drawn of a pass, where there is room for {}", x.rows));
        }
        let (rows_at, points_at) = (ASK * n, ((ASK + 4) * n).next_multiple_of(8));
        let host = x.host.ptr as *mut u8;
        std::ptr::copy_nonoverlapping(asks.as_ptr() as *const u8, host, ASK * n);
        at.iter().enumerate().for_each(|(i, a)| *(host.add(rows_at) as *mut i32).add(i) = -1 - a.2 as i32);
        std::ptr::copy_nonoverlapping(points.as_ptr() as *const u8, host.add(points_at), 8 * points.len());
        copy_h2d_async(x.lists.ptr, host as *const _, points_at + 8 * points.len(), self.dev.stream)?;
        let to = |b: usize| x.lists.ptr + b as u64;
        Ok(Some(Laid { asks: to(0), rows: to(rows_at), points: to(points_at) }))
    }

    /// The guesses of the drafter `dr`'s pass drawn by the asks `laid`, `n` of them at the rows that `at` says, counted from row `first` of its logits, of which the pass left `rows` from there on: each in
    /// the place of its row's largest logit's token.
    ///
    /// # Safety
    /// The pass is queued on the engine's stream; the lists hold n values, each row one of the `rows`.
    pub(super) unsafe fn draw_laid(&self, dr: &Draft, laid: Laid, at: Places, n: usize, (first, rows): (usize, usize)) -> Result<()> {
        let Some((cand, val)) = self.drawn.as_ref().and_then(|x| x.top.as_ref()) else { return err("guesses drawn with no room for their candidates") };
        if 4 * TOPK * rows > cand.bytes {
            return err(format!("guesses drawn among the candidates of {rows} rows, where there is room for {}", cand.bytes / (4 * TOPK)));
        }
        let s = self.dev.stream;
        self.kern.topk_rows(s, dr.p.logits.at(first, rows)?, dr.p.d.vocab as i32, rows as u32, cand.ptr, val.ptr)?;
        let tok = dr.p.tok.ptr + 4 * first as u64;
        self.kern.guess_rows(s, (cand.ptr, val.ptr), at.rows, (laid.asks, laid.points), (at.pos, at.guess), n, (tok, self.sums_at(first, rows)))
    }

    /// The guesses `at` of the drafter `dr`'s pass (each its sequence's slot, the place of the token it is for and its row, counted from row `first` of the pass's logits) drawn for the sequences whose
    /// replies draw, behind the pass.
    ///
    /// # Safety
    /// The pass is queued on the engine's stream, and the copy that `lay_draws` queued last has run.
    pub(super) unsafe fn draw_guesses(&self, dr: &Draft, at: &[(usize, usize, usize)], first: usize) -> Result<()> {
        let Some(laid) = self.lay_draws(at)? else { return Ok(()) };
        let rows = at.iter().map(|a| a.2 + 1).max().unwrap_or(0);
        self.draw_laid(dr, laid, Places { rows: laid.rows, pos: 0, guess: 0 }, at.len(), (first, rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each guess asks for the number that the model's draw of its token takes: the one its sequence was told for that place, whichever pass and row it is made at; and one with no number asks for none.
    #[test]
    fn a_guess_has_the_number_of_its_token() {
        let draw = crate::sampler::Draw { temperature: 0.8, floor: f32::NEG_INFINITY, top_k: 0, share: 0, shift: -1, row: 0, point: 0 };
        let told = [(3, GuessDraws { draw, from: 10, points: vec![100, 101, 102] }), (1, GuessDraws { draw, from: 50, points: vec![200, 201] })];
        let at = [(1, 50), (1, 51), (3, 12), (3, 13), (3, 9), (7, 10), (1, 52)];
        let (asks, points) = asks_of(&told, at.into_iter(), 64, 1.0);
        let number = |a: &GuessAsk| (a.n > 0).then(|| points[a.at as usize]);
        assert_eq!(asks.iter().map(number).collect::<Vec<_>>(), [Some(200), Some(201), Some(102), None, None, None, None]);
        assert!(asks.iter().all(|a| (a.temperature > 0.0) == (a.n > 0)));
        // (the numbers after it are those of the tokens after it: a pass that finds its row by itself counts on from the ask's place)
        assert_eq!((asks[0].from, asks[0].n, asks[1].from, asks[1].n), (50, 2, 51, 1));
        // (no room for all the numbers: those that have none are not drawn)
        let (asks, points) = asks_of(&told, [(3, 10), (1, 50), (1, 51)].into_iter(), 4, 1.0);
        assert_eq!((points.len(), asks[0].n, asks[1].n, asks[2].n), (4, 3, 1, 0));
    }
}
