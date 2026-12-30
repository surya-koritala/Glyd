//! The guesses of a draft head or a draft model for the replies that draw (`sampler::GuessDraws`, kernels/guesses.cu).
//!
//! A pass of a drafter leaves the largest logit's token at each of its rows. For a reply that draws, a kernel queued behind the pass puts another in its place: a draw from the drafter's row at the
//! reply's temperature and cuts, with the number the model's own draw of that token takes. The host says those numbers before the pass (`ModelStep::guess_draws`), so that nothing waits for it, in the
//! rounds of one sequence (`Dyn::spec_round`) as in a server's steps. A sequence nothing was said of keeps the largest logits' tokens, as does a token there is no number for.
//!
//! For a reply that nobody named a seed for (`Sampler::by_ratio`) what each guess was drawn from is kept on the GPU, and the step whose rows carry the guesses has their checks made behind its own draws
//! (`ModelStep::check_guesses`; `Kern::check_guesses`): the token at a guess's place is then the guess more often, and each token as likely as ever.
use super::{Draft, Dyn, ModelDesc};
use crate::dev::{copy_h2d_async, Buf, Pinned};
use crate::ffi::{err, Result};
use crate::kern::TOPK;
use crate::sampler::{Checked, Draw, GuessAsk, GuessCheck, GuessDraws, GuessList, Sampler};
use std::cell::RefCell;
use std::collections::HashMap;

const ASK: usize = std::mem::size_of::<GuessAsk>();
const LIST: usize = std::mem::size_of::<GuessList>();
const CHECK: usize = std::mem::size_of::<GuessCheck>();
const DRAW: usize = std::mem::size_of::<Draw>();
/// The bytes of a draw's cut of its row (kernels/engine.cu `DrawCut`).
const CUT: usize = 16;

/// In the place of a sequence's slot: the guess is a row's, of a step behind which the head guesses at every row, before it is known which of them is a sequence's last kept.
const ROW: usize = usize::MAX;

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
    /// What guesses were drawn from (`GuessList`), for the replies checked by it: `deep` for each of `users` sequences, then one for each row of a pass.
    from: Buf,
    deep: usize,
    users: usize,
    /// Which of those lists is that of a guess that the step to come may have: by its sequence's slot (or `ROW`) and which of the sequence's guesses it is (or its row).
    made: RefCell<HashMap<(usize, usize), usize>>,
    /// The checks the next step was asked for, by its sampled rows, and the most rows of a step.
    checks: Vec<Option<GuessCheck>>,
    steps: usize,
    /// A step's checks, and the draws of a round of one sequence, as the host writes them and on the GPU; and the cuts of its draws.
    asked: Pinned,
    asked_at: Buf,
    cuts: Buf,
    #[cfg(feature = "dev")]
    pub(super) counted: Counted,
}

/// A check's count of the guesses that were to be checked by what they were drawn from, and of those the kernel did check: where a guess is not what its list was made for, or there is none, the step's own
/// draw stands and the reply is as it should be, so that nothing else would show it.
#[cfg(feature = "dev")]
#[derive(Default)]
pub(super) struct Counted {
    on: std::cell::Cell<bool>,
    /// A fault: each guess is checked by the list beside its own.
    astray: std::cell::Cell<bool>,
    asked: std::cell::Cell<u64>,
    made: std::cell::Cell<u64>,
}

/// A guess of a drafter's pass: its sequence's slot, the place of the token it is for, the row it is made at, and which of the sequence's guesses since its last step it is, from 0 on (None: of a pass that
/// guesses at every row of a step). `many`: with those after it, where one ask is for all of them.
#[derive(Clone, Copy)]
pub(super) struct Guess {
    pub(super) slot: usize,
    pub(super) token: usize,
    pub(super) row: usize,
    pub(super) nth: Option<usize>,
    pub(super) many: usize,
}

impl Guess {
    /// By what the `k`th of its `many` guesses is known (`Drawn::made`).
    fn key(&self, k: usize) -> (usize, usize) {
        self.nth.map_or((ROW, self.row), |n| (self.slot, n + k))
    }
}

/// Where a pass's asks, rows (as `step_ids` reads them) and numbers are on the GPU (`Dyn::lay_draws`).
#[derive(Clone, Copy)]
pub(super) struct Laid {
    pub(super) asks: u64,
    pub(super) rows: u64,
    pub(super) points: u64,
    pub(super) lists: u64,
}

impl Laid {
    /// Ask `j`, the numbers and the lists, as the kernel that chooses among pairs takes them (`KernBlockDraft::pairs`).
    pub(super) fn of(&self, j: usize) -> (u64, u64, u64) {
        (self.asks + (ASK * j) as u64, self.points, self.lists)
    }

    /// The same without its first `n` asks: those of a pass whose sequences stand behind so many others.
    pub(super) fn after(&self, n: usize) -> Laid {
        Laid { asks: self.asks + (ASK * n) as u64, rows: self.rows + 4 * n as u64, ..*self }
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

/// The guesses that steps were given to check by what they were drawn from, for a development build's /stats (`given`).
#[cfg(feature = "dev")]
static GIVEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many guesses the process's steps were given to check by what they were drawn from (`Sampler::by_ratio`): none of a request that names a seed.
#[cfg(feature = "dev")]
pub(crate) fn given() -> u64 {
    GIVEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the replies that draw are guessed by draws, in a development build without GLYD_ENGINE_GUESS_DRAWN=0 and in a release; else by the drafter's largest logits, as every other.
pub(crate) fn asked() -> bool {
    crate::tune!("GLYD_ENGINE_GUESS_DRAWN").as_deref() != Some("0")
}

/// Whether the drafter `h` chooses its tokens among pairs, by a kernel that has their candidates.
fn among_pairs(h: &ModelDesc) -> bool {
    super::block::front(h).is_some_and(|f| f.3.is_some())
}

/// The bytes of the room (`Drawn::new`) for a guess of a pass of the drafter `h`, which makes `each` at most a sequence, and for the draw and the check of a step's row.
pub(super) fn row_bytes(h: &ModelDesc, each: usize) -> usize {
    (if among_pairs(h) { 0 } else { 8 * TOPK }) + ASK + 4 + 8 * (each + 1) + CHECK + DRAW + CUT
}

/// The bytes of what the guesses of passes of up to `rows` were drawn from, `each` at most a sequence of `users`.
pub(super) fn list_bytes(rows: usize, each: usize, users: usize) -> usize {
    LIST * (users * each + rows)
}

/// The bytes of that room on the GPU (`Drawn::new`), as it is made: a row's largest logits and as many tokens, where the drafter's own kernel does not choose them (`pairs`); the lists the host writes; what the guesses were drawn
/// from; and of a step's rows the draws and their checks, and the cuts.
struct Sizes {
    top: usize,
    lists: usize,
    from: usize,
    asked: usize,
    cuts: usize,
}

impl Sizes {
    fn of(pairs: bool, (rows, steps): (usize, usize), each: usize, users: usize) -> Sizes {
        // (a sequence has a number for each of its rows in the step and each guess after them)
        Sizes {
            top: if pairs { 0 } else { 4 * TOPK * rows },
            lists: (ASK + 4) * rows + 8 * rows * (each + 1),
            from: list_bytes(rows, each, users),
            asked: (CHECK + DRAW) * steps,
            cuts: CUT * steps,
        }
    }
}

/// All of it for the drafter `h`, passes and steps of up to `rows` rows.
#[cfg(all(test, feature = "dev"))]
pub(super) fn made(h: &ModelDesc, rows: usize, each: usize, users: usize) -> usize {
    let s = Sizes::of(among_pairs(h), (rows, rows), each, users);
    2 * s.top + s.lists + s.from + s.asked + s.cuts
}

impl Drawn {
    /// The room for passes of up to `rows` guesses of the drafter `h` beside steps of up to `steps` rows, `each` at most a sequence of `users`. None where its row is of a width whose largest logits no
    /// kernel gives.
    pub(super) fn new(h: &ModelDesc, (rows, steps): (usize, usize), each: usize, users: usize) -> Result<Option<Drawn>> {
        let pairs = among_pairs(h);
        if !pairs && !h.vocab.is_multiple_of(8) {
            return Ok(None);
        }
        let rows = rows.max(1);
        let z = Sizes::of(pairs, (rows, steps), each, users);
        let top = if pairs { None } else { Some((Buf::zeroed(z.top)?, Buf::zeroed(z.top)?)) };
        Ok(Some(Drawn {
            rows,
            numbers: rows * (each + 1),
            top,
            host: Pinned::new(z.lists)?,
            lists: Buf::zeroed(z.lists)?,
            told: Vec::new(),
            from: Buf::zeroed(z.from)?,
            deep: each,
            users,
            made: Default::default(),
            checks: Vec::new(),
            steps,
            asked: Pinned::new(z.asked)?,
            asked_at: Buf::zeroed(z.asked)?,
            cuts: Buf::zeroed(z.cuts)?,
            #[cfg(feature = "dev")]
            counted: Default::default(),
        }))
    }

    /// The place among the lists of the first of the guesses `g`: None where there is none for all of them.
    fn list_of(&self, g: &Guess) -> Option<usize> {
        match g.nth {
            Some(n) => (n + g.many <= self.deep).then_some((g.slot % self.users) * self.deep + n),
            None => (g.row < self.rows).then_some(self.users * self.deep + g.row),
        }
    }

    /// The guess made at the row `row` of a step is the first one for the sequence in `slot`, whose last token kept is that row's.
    pub(super) fn first_at(&self, row: usize, slot: usize) {
        let mut made = self.made.borrow_mut();
        match made.remove(&(ROW, row)) {
            Some(list) => made.insert((slot, 0), list),
            None => made.remove(&(slot, 0)),
        };
    }

    /// The checks the step was asked for, which are then its own.
    pub(super) fn take_checks(&mut self) -> Vec<Option<GuessCheck>> {
        std::mem::take(&mut self.checks)
    }

    /// The checks the step was asked for are not made: its rows' own draws stand.
    pub(super) fn drop_checks(&mut self) {
        let _dropped = self.take_checks();
        #[cfg(feature = "dev")]
        self.counted.asked.set(self.counted.asked.get() - _dropped.iter().flatten().count() as u64);
    }

    /// The lists `made` as the next step's checks find them, `asked` of them (`Counted`).
    #[cfg(feature = "dev")]
    fn counts(&self, mut made: HashMap<(usize, usize), usize>, asked: usize) -> HashMap<(usize, usize), usize> {
        self.counted.asked.set(self.counted.asked.get() + asked as u64);
        if self.counted.astray.get() {
            made.values_mut().for_each(|l| *l = l.checked_sub(1).unwrap_or(1));
        }
        made
    }

    #[cfg(feature = "dev")]
    pub(super) fn bytes(&self) -> usize {
        self.lists.bytes + self.from.bytes + self.asked_at.bytes + self.cuts.bytes + self.top.as_ref().map_or(0, |t| t.0.bytes + t.1.bytes)
    }
}

/// The asks of the guesses `at` (each its sequence's slot and the place of the token it is for) by what each sequence was `told`, `most` numbers in all: the asks, and the list of the numbers. A guess that
/// has none asks for no draw. An ask whose guesses are to be checked by what they are drawn from has 0 for the place of that (`Dyn::lay_draws` gives it), the others -1.
fn asks_of(told: &[(usize, GuessDraws)], at: impl Iterator<Item = (usize, usize)>, most: usize, heat: f32) -> (Vec<GuessAsk>, Vec<u64>) {
    let (mut points, mut first) = (Vec::new(), Vec::new());
    for (_, d) in told {
        first.push(points.len());
        points.extend(d.points.iter().take(most - points.len()));
    }
    first.push(points.len());
    let none = GuessAsk { list: -1, ..Default::default() };
    let ask = |(slot, token): (usize, usize)| {
        let i = told.iter().position(|t| t.0 == slot)?;
        let (skip, n) = (token.checked_sub(told[i].1.from)?, first[i + 1] - first[i]);
        let a = told[i].1.ask(first[i] + skip, heat);
        (skip < n).then_some(GuessAsk { from: token as i32, n: (n - skip) as i32, list: if told[i].1.ratio { 0 } else { -1 }, ..a })
    };
    (at.map(|x| ask(x).unwrap_or(none)).collect(), points)
}

impl Dyn {
    /// `ModelStep::guess_draws`: what the guesses of the passes to come are drawn with, in place of what was said before.
    pub(super) fn tell_draws(&mut self, of: Vec<(i32, GuessDraws)>) {
        if let Some(x) = &mut self.drawn {
            x.told = of.into_iter().map(|(slot, d)| (slot as usize, d)).collect();
        }
    }

    /// The same for the one sequence of a round of its own, whose tokens `sampler` draws: `after` tokens of it are known, so the first guess is of the one behind them. None: no guess is drawn.
    pub(super) fn tell_round(&mut self, sampler: Option<&Sampler>, after: usize, guesses: usize) {
        let of = sampler.filter(|_| asked()).and_then(|s| s.guess_draws(after, 0, guesses));
        self.tell_draws(of.map(|d| (self.seq as i32, d)).into_iter().collect());
    }

    /// `ModelStep::check_guesses`: the guesses of the next step's rows that are checked by what they were drawn from, where that was kept. What is kept from here on is for the step after it.
    pub(super) fn tell_checks(&mut self, of: Vec<Option<Checked>>) {
        let Some(x) = &mut self.drawn else { return };
        let made = std::mem::take(x.made.get_mut());
        #[cfg(feature = "dev")]
        let made = x.counts(made, of.iter().flatten().count());
        let check = |c: Checked| {
            Some(GuessCheck { draw: 0, list: *made.get(&(c.slot as usize, c.place))? as i32, guess: c.guess as i32, seen: 0, coin: c.coin, point: c.point })
        };
        x.checks = of.into_iter().map(|c| c.and_then(check)).collect();
    }

    /// The draws of the last pass's `rows` head rows that are at `draws` on the GPU, `n` of them, queued after its head, and behind them the `checks` of the guesses at those rows: each row's token in the
    /// place of its largest logit's.
    ///
    /// # Safety
    /// The pass's head is queued on the engine's stream and holds the rows; the copy of the checks that this queued last has run.
    pub(super) unsafe fn draw_checked(&self, (draws, n): (u64, usize), checks: &[GuessCheck], rows: usize) -> Result<()> {
        let (s, logits, v, of) = (self.dev.stream, self.big.logits.at(0, rows)?, self.big.d.vocab, (self.big.val.ptr, self.big.tok.ptr));
        let Some(x) = self.drawn.as_ref().filter(|x| !checks.is_empty() && n <= x.steps && v <= crate::kern::CHECKED_ROW) else {
            return self.kern.draw_rows(s, logits, v, draws, n, of, 0);
        };
        std::ptr::copy_nonoverlapping(checks.as_ptr() as *const u8, x.asked.ptr as *mut u8, CHECK * checks.len());
        copy_h2d_async(x.asked_at.ptr, x.asked.ptr as *const _, CHECK * checks.len(), s)?;
        self.kern.draw_rows(s, logits, v, draws, n, of, x.cuts.ptr)?;
        self.kern.check_guesses(s, (logits, v), (draws, x.cuts.ptr), (x.asked_at.ptr, x.from.ptr), checks.len(), of)?;
        #[cfg(feature = "dev")]
        GIVEN.fetch_add(checks.len() as u64, std::sync::atomic::Ordering::Relaxed);
        #[cfg(feature = "dev")]
        if x.counted.on.get() {
            self.dev.sync()?;
            let mut back = checks.to_vec();
            x.asked_at.read(0, &mut back)?;
            x.counted.made.set(x.counted.made.get() + back.iter().filter(|c| c.seen == 1).count() as u64);
        }
        Ok(())
    }

    /// The guesses checked by what they were drawn from counted from now on (`Counted`), each by the list beside its own where `astray`; and what was counted before: how many were to be, and were.
    #[cfg(feature = "dev")]
    pub(crate) fn count_checks(&self, on: bool, astray: bool) -> (u64, u64) {
        let Some(x) = &self.drawn else { return (0, 0) };
        x.counted.on.set(on);
        x.counted.astray.set(astray);
        (x.counted.asked.take(), x.counted.made.take())
    }

    /// The tokens of a round of one sequence whose pass over `seq` (the last token, then the guesses) has run, for a reply whose guesses are checked by what they were drawn from (`Sampler::by_ratio`):
    /// those of its rows up to the first one that is not the guess there, and how many guesses stand before the last of them. None: the reply is not one of those, or nothing was kept of its guesses.
    pub(super) fn round_tokens(&mut self, seq: &[u32], sampler: Option<&mut Sampler>) -> Result<Option<(Vec<u32>, usize)>> {
        let (n, v) = (seq.len(), self.big.d.vocab);
        let Some(x) = &mut self.drawn else { return Ok(None) };
        let made = std::mem::take(x.made.get_mut());
        #[cfg(feature = "dev")]
        let made = if sampler.as_ref().is_some_and(|s| s.by_ratio()) { x.counts(made, n - 1) } else { made };
        let Some(sampler) = sampler.filter(|s| s.by_ratio() && !made.is_empty() && n <= x.steps && v.is_multiple_of(8) && !self.host_sampling) else {
            return Ok(None);
        };
        let draws: Vec<Draw> = (0..n).map(|r| Draw { row: r as i32, ..sampler.step_draw(r) }).collect();
        let mut check = |(r, &guess): (usize, &u32)| {
            Some(GuessCheck {
                draw: r as i32,
                list: *made.get(&(self.seq, r))? as i32,
                guess: guess as i32,
                seen: 0,
                coin: sampler.coin(),
                point: sampler.coin(),
            })
        };
        let checks: Vec<GuessCheck> = seq[1..].iter().enumerate().filter_map(&mut check).collect();
        self.dev.sync()?;
        let mut tokens = vec![0i32; n];
        // SAFETY: the room holds a draw and a check for each of `steps` rows, and nothing queued reads it; the pass's head has the n rows.
        unsafe {
            let (host, at) = ((x.asked.ptr as *mut u8).add(CHECK * x.steps), x.asked_at.ptr + (CHECK * x.steps) as u64);
            std::ptr::copy_nonoverlapping(draws.as_ptr() as *const u8, host, DRAW * n);
            copy_h2d_async(at, host as *const _, DRAW * n, self.dev.stream)?;
            self.draw_checked((at, n), &checks, n)?;
        }
        self.dev.sync()?;
        self.big.tok.read(0, &mut tokens)?;
        let made: Vec<u32> = tokens.into_iter().map(|t| t as u32).collect();
        let kept = seq[1..].iter().zip(&made).take_while(|(d, t)| d == t).count();
        // (a token after which the rows are others than the model's own, as where it opens a call, is the round's last: those behind it were chosen without that)
        let mut out = Vec::with_capacity(kept + 1);
        for &t in &made[..=kept] {
            sampler.took(t);
            out.push(t);
            if sampler.changes() {
                break;
            }
        }
        let kept = out.len() - 1;
        Ok(Some((out, kept)))
    }

    /// The asks of the guesses `at` of a pass copied to the GPU, behind what is queued. None where none of them is drawn.
    ///
    /// # Safety
    /// The copy that this queued last has run.
    pub(super) unsafe fn lay_draws(&self, at: &[Guess]) -> Result<Option<Laid>> {
        let Some(x) = self.drawn.as_ref() else { return Ok(None) };
        // (what was kept of the guesses that these take the place of goes with them)
        let mut made = x.made.borrow_mut();
        at.iter().flat_map(|g| (0..g.many).map(|k| g.key(k))).for_each(|k| _ = made.remove(&k));
        if x.told.is_empty() {
            return Ok(None);
        }
        let (mut asks, points) = asks_of(&x.told, at.iter().map(|g| (g.slot, g.token)), x.numbers, heat());
        if asks.iter().all(|a| a.n == 0) {
            return Ok(None);
        }
        for (a, g) in asks.iter_mut().zip(at).filter(|(a, _)| a.n > 0 && a.list == 0) {
            let Some(list) = x.list_of(g) else {
                a.list = -1;
                continue;
            };
            a.list = list as i32;
            made.retain(|_, l| !(list..list + g.many).contains(l));
            made.extend((0..g.many).map(|k| (g.key(k), list + k)));
        }
        let n = at.len();
        if n > x.rows {
            return err(format!("{n} guesses drawn of a pass, where there is room for {}", x.rows));
        }
        // (the numbers first, which are read at multiples of 8: nothing stands between the parts, and the room is `row_bytes` a row)
        let (asks_at, rows_at) = (8 * points.len(), 8 * points.len() + ASK * n);
        let host = x.host.ptr as *mut u8;
        std::ptr::copy_nonoverlapping(points.as_ptr() as *const u8, host, asks_at);
        std::ptr::copy_nonoverlapping(asks.as_ptr() as *const u8, host.add(asks_at), ASK * n);
        at.iter().enumerate().for_each(|(i, a)| *(host.add(rows_at) as *mut i32).add(i) = -1 - a.row as i32);
        copy_h2d_async(x.lists.ptr, host as *const _, rows_at + 4 * n, self.dev.stream)?;
        let to = |b: usize| x.lists.ptr + b as u64;
        Ok(Some(Laid { asks: to(asks_at), rows: to(rows_at), points: to(0), lists: x.from.ptr }))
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
        // (by the head's first rows alone, a row's logits stand that much closer; such a pass's rows are its first)
        let vocab = self.short_now().map_or(dr.p.d.vocab, |x| x.turn.rows);
        self.kern.topk_rows(s, dr.p.logits.at(first, rows)?, vocab as i32, rows as u32, cand.ptr, val.ptr)?;
        let tok = dr.p.tok.ptr + 4 * first as u64;
        self.kern.guess_rows(s, (cand.ptr, val.ptr), at.rows, (laid.asks, laid.points), (at.pos, at.guess), n, (tok, self.sums_at(first, rows)), laid.lists)
    }

    /// The guesses of the drafter `dr`'s pass of blocks drawn by the asks `laid`, one for all of a sequence's: `spans` the first row of each sequence among the pass's logits, which the ask names too, and how
    /// many it has, those with the most first; `pos` the places of the rows they go on from (`Places::pos`). A launch for every first guess, one for every second, and so on, each a row further on.
    ///
    /// # Safety
    /// As `draw_laid`.
    pub(super) unsafe fn draw_spans(&self, dr: &Draft, laid: Laid, pos: u64, spans: &[(usize, usize)]) -> Result<()> {
        let Some((cand, val)) = self.drawn.as_ref().and_then(|x| x.top.as_ref()) else { return err("guesses drawn with no room for their candidates") };
        let (s, rows) = (self.dev.stream, spans.iter().map(|x| x.1).sum::<usize>());
        if 4 * TOPK * rows > cand.bytes {
            return err(format!("guesses drawn among the candidates of {rows} rows, where there is room for {}", cand.bytes / (4 * TOPK)));
        }
        self.kern.topk_rows(s, dr.p.logits.at(0, rows)?, dr.p.d.vocab as i32, rows as u32, cand.ptr, val.ptr)?;
        for d in 0..spans.first().map_or(0, |x| x.1) {
            let (n, by) = (spans.iter().take_while(|x| x.1 > d).count(), (4 * TOPK * d) as u64);
            let sums = match self.sums_at(0, rows) {
                0 => 0,
                at => at + 8 * d as u64,
            };
            let of = (dr.p.tok.ptr + 4 * d as u64, sums);
            self.kern.guess_rows(s, (cand.ptr + by, val.ptr + by), laid.rows, (laid.asks, laid.points), (pos, d), n, of, laid.lists)?;
        }
        Ok(())
    }

    /// The guesses `at` of the drafter `dr`'s pass, their rows counted from row `first` of its logits, drawn for the sequences whose replies draw, behind the pass.
    ///
    /// # Safety
    /// The pass is queued on the engine's stream, and the copy that `lay_draws` queued last has run.
    pub(super) unsafe fn draw_guesses(&self, dr: &Draft, at: &[Guess], first: usize) -> Result<()> {
        let Some(laid) = self.lay_draws(at)? else { return Ok(()) };
        let rows = at.iter().map(|a| a.row + 1).max().unwrap_or(0);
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
        let told = [
            (3, GuessDraws { draw, ratio: true, from: 10, points: vec![100, 101, 102] }),
            (1, GuessDraws { draw, ratio: false, from: 50, points: vec![200, 201] }),
        ];
        let at = [(1, 50), (1, 51), (3, 12), (3, 13), (3, 9), (7, 10), (1, 52)];
        let (asks, points) = asks_of(&told, at.into_iter(), 64, 1.0);
        let number = |a: &GuessAsk| (a.n > 0).then(|| points[a.at as usize]);
        assert_eq!(asks.iter().map(number).collect::<Vec<_>>(), [Some(200), Some(201), Some(102), None, None, None, None]);
        assert!(asks.iter().all(|a| (a.temperature > 0.0) == (a.n > 0)));
        // (what they are drawn from is kept for the first sequence alone)
        assert_eq!(asks.iter().map(|a| a.list).collect::<Vec<_>>(), [-1, -1, 0, -1, -1, -1, -1]);
        // (the numbers after it are those of the tokens after it: a pass that finds its row by itself counts on from the ask's place)
        assert_eq!((asks[0].from, asks[0].n, asks[1].from, asks[1].n), (50, 2, 51, 1));
        // (no room for all the numbers: those that have none are not drawn)
        let (asks, points) = asks_of(&told, [(3, 10), (1, 50), (1, 51)].into_iter(), 4, 1.0);
        assert_eq!((points.len(), asks[0].n, asks[1].n, asks[2].n), (4, 3, 1, 0));
    }
}
