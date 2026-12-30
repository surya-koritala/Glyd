//! A draft head's passes queued one behind the other, with nothing read between them (`Dyn::follow_rows`).
//!
//! A further guess goes on from the state the pass before left and from the token it chose, and both are on the GPU. So the host names the rows of every pass before the first has run, each pass's
//! token is read where the pass before left it, and the guesses of them all come back in one copy, for one wait.
//!
//! Behind a step of rows that decode and nothing else, whose tokens the step chooses itself, all of them are queued before the step is read (`Dyn::queue_behind`). What the host does not know yet is
//! which guesses of the step were kept, and with that the row a sequence goes on from: a kernel finds it by the rule the host has (`kept_rows`, `last_kept`), so the first pass makes a guess for that
//! row alone. The step's tokens are copied to the host before the head's first pass, so a request has them while the head runs.
//!
//! The host holds what it reads to what the scheduler kept (`Landed::answer`): the same row, the same tokens. Where they are others the passes are run again from the step's rows. The guesses belong
//! to the step they were made after and are read once, so none is left for a sequence that takes a slot later; and no sequence gives its blocks back before the passes that write them have run
//! (`Dyn::head_settle`).
//!
//! A block draft model's passes are queued there the same way (`Dyn::queue_blocks`): its context reads every row of the step, and the block of each sequence begins after the row that was kept, with the
//! token the step chose there. The host does not know that place yet, so it takes room for a block after every row of the step, and a sequence near the end of its context has none sooner than where the step
//! was read first.
use super::drawn::{Guess, Places};
use super::follow::{every_rows_slots, last_keys, Brief, Run, Said};
use super::{block, head, rows, Draft, Dyn, ModelDesc, Op, Slot};
use crate::dev::{copy_d2d_async, copy_d2h_async, copy_h2d_async, Buf, Ev, Pinned};
use crate::ffi::{err, Result};
use crate::sched::{Followed, ModelStep};

/// Why no passes are queued behind the steps of a model whose embedding is read on the host (`Dyn::behind_not`).
const EMBED_ON_HOST: &str = "its embedding is on the host, where a row is known only once the step was read";

/// A sequence the head guesses for after a step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Asked {
    pub(super) slot: usize,
    /// Its first row in the step's pass, how many it has there, and the first one's position.
    pub(super) row: usize,
    pub(super) rows: usize,
    pub(super) pos: usize,
    /// The guesses to make for it.
    pub(super) want: usize,
}

/// The sequences of the step's rows `ran`, a token each, a sequence's one after the other: each with the guesses `want` says of it, those that want the most first and else in the step's order, so that
/// the sequences of a pass are the first ones of the pass before.
pub(super) fn asked_of(ran: &[Run], want: impl Fn(usize, usize) -> usize) -> Vec<Asked> {
    let mut out: Vec<Asked> = Vec::new();
    for &(slot, row, pos, rows) in ran {
        match out.last_mut() {
            Some(a) if a.slot == slot && a.pos + a.rows == pos => a.rows += rows,
            _ => out.push(Asked { slot, row, rows, pos, want: 0 }),
        }
    }
    out.iter_mut().for_each(|a| a.want = want(a.slot, a.pos + a.rows));
    out.sort_by_key(|a| std::cmp::Reverse(a.want));
    out
}

/// Of a sequence's rows of a step, run with the tokens `given`, the last one kept, where the model chose `chosen` after each: a guess stays where it is the token chosen after the row before it, and
/// every guess before it stayed.
#[cfg(any(feature = "dev", test))]
pub(super) fn last_kept(given: &[u32], chosen: &[u32]) -> usize {
    given.iter().skip(1).zip(chosen).take_while(|(g, c)| g == c).count()
}

/// Where the lists of the passes are on the GPU (`Queue`), each a value for every row the head has room for.
#[derive(Clone, Copy)]
pub(super) struct Lists {
    pub(super) rows: usize,
    /// The rows a pass has tokens for, as ids of the embedding.
    pub(super) ids: u64,
    /// What the host says of a step: a sequence's first row, how many it has and the first one's position; the token each row was run with; and the sequences' slots.
    seqs: u64,
    given: u64,
    pub(super) slots: u64,
    /// The rows of a pass in their own order, as `step_ids` reads them.
    pub(super) own: u64,
    /// What `kept_rows` makes of that, or the host: each sequence's place in the next pass with the row it goes on from, the same rows as `step_ids` reads them, and the positions, a list for each guess.
    pairs: u64,
    pub(super) from: u64,
    pos: u64,
    /// The guesses, a list for each place, and their chances (f32), the same way. Of a drafter that guesses in blocks both are one list, a sequence's guesses after those of the one before it.
    pub(super) guesses: u64,
    pub(super) sure: u64,
    /// The faults that a check planted in the blocks behind a step: each begins with a wrong token, and is laid behind every row of the step, kept or not (`Plant`).
    pub(super) faults: (bool, bool),
}

impl Lists {
    pub(super) fn pos_of(&self, d: usize) -> u64 {
        self.pos + (4 * self.rows * d) as u64
    }

    fn guesses_of(&self, d: usize) -> u64 {
        self.guesses + (4 * self.rows * d) as u64
    }

    fn sure_of(&self, d: usize) -> u64 {
        self.sure + (4 * self.rows * d) as u64
    }
}

/// What the head's passes are queued with.
pub(super) struct Queue {
    rows: usize,
    /// The most guesses for a sequence, and whether they come in blocks (`Lists::guesses`).
    deep: usize,
    blocks: bool,
    /// Whether the passes are queued behind the step they follow, or once it was read (a check's: `Dyn::behind_steps`).
    pub(super) behind: bool,
    /// The host's side: the lists it writes before the passes, then those it reads after them, then the step's tokens and their logits. Written again only once the passes have run.
    host: Pinned,
    up: Buf,
    at: Buf,
    ids: Buf,
    /// The step's tokens are on the host; the guesses are.
    landed: Ev,
    done: Ev,
    /// The passes queued behind the step that ran last, until their guesses are read.
    out: Option<Behind>,
    /// The guesses asked of each slot's sequence last, which are those made behind its next step.
    asks: Asks,
    /// The guesses wanted of the sequences of the step to come, for which there is room (`Dyn::behind_room`): the slot, and how many.
    wants: Vec<(usize, usize)>,
    /// How deep the passes were whose guesses were read last, where they were queued behind their step.
    ran: Option<usize>,
    /// The steps with passes queued behind them, those whose guesses were taken, and those whose rows the head read again; and the slots given on before the passes that write their blocks had run, of which
    /// there are to be none (`Dyn::given_on`).
    counts: [u64; 4],
    /// Whether the passes behind the last step were waited for.
    #[cfg(feature = "dev")]
    waited: std::cell::Cell<bool>,
    /// A check's planted fault, and the guesses of the step before for the one that takes those.
    #[cfg(feature = "dev")]
    plant: Option<Plant>,
    #[cfg(feature = "dev")]
    before: Option<Landed>,
}

/// The guesses the scheduler asked for after the last step each slot's sequence was in. How many it wants after the next one it says once that step is read, when they are made already, so as many are
/// made as it wanted before: what they are worth changes slowly, and a reply near its end wants fewer, not more. One that wants more has them a step later.
#[derive(Default)]
struct Asks(Vec<Option<usize>>);

impl Asks {
    fn told(&mut self, slot: usize, guesses: usize) {
        if slot >= self.0.len() {
            self.0.resize(slot + 1, None);
        }
        self.0[slot] = Some(guesses);
    }

    /// The step of the sequences in the slots `ran` was read, and the scheduler goes on with those of `seqs`: each slot, and the guesses asked for there. None are made for the others from now on. One that is
    /// drafted no more is not named again, and would have as many as it wanted last made for it behind every step, while another one beside it is drafted.
    fn landed(&mut self, ran: impl Iterator<Item = usize>, seqs: impl Iterator<Item = (usize, usize)>) {
        ran.for_each(|slot| self.told(slot, 0));
        seqs.for_each(|(slot, guesses)| self.told(slot, guesses));
    }

    /// The guesses to make for the sequence in `slot`: `deep` where none were asked for there yet.
    fn of(&self, slot: usize, deep: usize) -> usize {
        self.0.get(slot).copied().flatten().unwrap_or(deep).min(deep)
    }
}

/// What is known of the passes queued behind a step: its sequences, and the token the step chose after each of its rows.
struct Behind {
    seqs: Vec<Asked>,
    chosen: Vec<u32>,
}

/// The guesses of the passes behind a step, read.
#[derive(Clone)]
pub(super) struct Landed {
    seqs: Vec<Asked>,
    chosen: Vec<u32>,
    /// Of each sequence the row the head went on from, and its guesses.
    kept: Vec<usize>,
    guesses: Vec<Vec<Said>>,
}

/// Faults a check plants in the passes behind a step.
#[cfg(feature = "dev")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plant {
    /// Every guess of the step is taken for one that was kept: a sequence goes on from its last row.
    Kept,
    /// The guesses after the first go on from a state taken one row further on. Of a drafter that guesses in blocks: a block begins with the token that the step chose for the sequence of the block after it.
    Astray,
    /// A sequence gets the guesses made for its slot after the step before.
    Stale,
    /// The keys that the rows not kept left are not written over: a block is laid behind every row of the step, and reads them. Of a drafter that guesses in blocks alone.
    Unkept,
    /// A slot is given on while the passes that write its blocks still run.
    Early,
}

#[cfg(feature = "dev")]
impl Plant {
    /// The fault GLYD_ENGINE_HEAD_BEHIND names, for a whole check to be run with it: `kept`, `astray`, `stale`, `unkept` or `early`.
    fn asked() -> Option<Plant> {
        match crate::tune!("GLYD_ENGINE_HEAD_BEHIND").as_deref() {
            Some("kept") => Some(Plant::Kept),
            Some("astray") => Some(Plant::Astray),
            Some("stale") => Some(Plant::Stale),
            Some("unkept") => Some(Plant::Unkept),
            Some("early") => Some(Plant::Early),
            _ => None,
        }
    }
}

impl Landed {
    /// The guesses of each of `seqs`, no more than it asks, where the head went on from the rows the scheduler kept: None where one of them has others. One for which none were made, because it asked for none
    /// last or had no room for them, has none now either.
    pub(super) fn answer(&self, seqs: &[Followed]) -> Option<Vec<Vec<Said>>> {
        let of = |q: &Followed| {
            let i = self.seqs.iter().position(|a| a.slot == q.slot as usize && a.pos == q.pos)?;
            let (a, n) = (&self.seqs[i], q.next.len());
            // (every row of the step had its keys made with the token chosen after it. A sequence that ended in the step can have fewer tokens than the head read)
            let read = self.chosen.get(a.row..a.row + n).is_some_and(|c| c == q.next);
            let same = read && if q.guesses > 0 && a.want > 0 { n > 0 && self.kept[i] == a.row + n - 1 } else { n <= a.rows };
            same.then(|| self.guesses[i].iter().copied().take(q.guesses).collect())
        };
        seqs.iter().map(of).collect()
    }
}

/// The bytes of the lists on the GPU that a row of a pass takes, where the passes make up to `each` guesses a sequence and are all queued (`Queue::new`). Those of a first pass queued alone are fewer
/// (`Dyn::first_room`).
pub(super) const fn row_bytes(each: usize) -> usize {
    4 * (Queue::UP + 1 + Queue::back(each)) + 8
}

/// The bytes of all of them, for passes of up to `rows` rows and `deep` guesses a sequence.
#[cfg(all(test, feature = "dev"))]
pub(super) fn made(rows: usize, deep: usize) -> usize {
    Queue::sizes(rows, deep).iter().sum()
}

impl Queue {
    /// Room for passes of up to `rows` rows and `deep` guesses a sequence, made in `blocks` or a pass each.
    fn new(rows: usize, deep: usize, blocks: bool) -> Result<Queue> {
        let [up, at, ids] = Self::sizes(rows, deep);
        let q = Queue {
            rows,
            deep,
            blocks,
            behind: true,
            host: Pinned::new(4 * rows * (Self::UP + Self::back(deep) + 2))?,
            up: Buf::zeroed(up)?,
            at: Buf::zeroed(at)?,
            ids: Buf::zeroed(ids)?,
            landed: Ev::untimed()?,
            done: Ev::untimed()?,
            out: None,
            asks: Asks::default(),
            wants: Vec::new(),
            ran: None,
            counts: [0; 4],
            #[cfg(feature = "dev")]
            waited: Default::default(),
            #[cfg(feature = "dev")]
            plant: Plant::asked(),
            #[cfg(feature = "dev")]
            before: None,
        };
        q.up.write(4 * rows * Self::UP, &(0..rows as i32).map(|i| -1 - i).collect::<Vec<i32>>())?;
        Ok(q)
    }

    /// The bytes of its lists on the GPU, as they are made: those the host writes with a row's own number, those that come back, and the tokens' ids.
    fn sizes(rows: usize, deep: usize) -> [usize; 3] {
        [4 * rows * (Self::UP + 1), 4 * rows * Self::back(deep), 8 * rows]
    }

    /// The same of the lists it holds, which a plan counts (`row_bytes`).
    #[cfg(feature = "dev")]
    pub(super) fn bytes(&self) -> usize {
        self.up.bytes + self.at.bytes + self.ids.bytes
    }

    /// The lists the host writes, in lists of a value a row: three of the sequences, the tokens given, the slots.
    const UP: usize = 5;

    /// The lists that come back for `deep` guesses, the same way: two of the pairs, their rows, a position for every guess and one more, the guesses and their chances.
    const fn back(deep: usize) -> usize {
        4 + 3 * deep
    }

    /// Which of those the guesses begin at, and which their chances: where the passes write them (`lists`) and where the host reads them (`said_at`).
    const fn guesses_at(deep: usize) -> [usize; 2] {
        [4 + deep, 4 + 2 * deep]
    }

    /// The guess at place `at` (`guess_places`) and its chance, in the lists that came back of `rows` values each.
    fn said_at(back: &[i32], rows: usize, deep: usize, at: usize) -> Said {
        let [token, sure] = Self::guesses_at(deep).map(|list| back[list * rows + at] as u32);
        (token, f32::from_bits(sure))
    }

    fn lists(&self) -> Lists {
        let (up, at) = (|k: usize| self.up.ptr + (4 * self.rows * k) as u64, |k: usize| self.at.ptr + (4 * self.rows * k) as u64);
        #[cfg(feature = "dev")]
        let faults = (self.plant == Some(Plant::Astray), self.plant == Some(Plant::Unkept));
        #[cfg(not(feature = "dev"))]
        let faults = (false, false);
        let [guesses, sure] = Self::guesses_at(self.deep).map(at);
        Lists {
            rows: self.rows,
            ids: self.ids.ptr,
            seqs: up(0),
            given: up(3),
            slots: up(4),
            own: up(Self::UP),
            pairs: at(0),
            from: at(2),
            pos: at(3),
            guesses,
            sure,
            faults,
        }
    }

    /// The host's lists from the `k`th on, `n` of them.
    ///
    /// # Safety
    /// No copy queued writes them, and none reads them where they are written.
    #[allow(clippy::mut_from_ref)]
    unsafe fn host(&self, k: usize, n: usize) -> &mut [i32] {
        std::slice::from_raw_parts_mut((self.host.ptr as *mut i32).add(k * self.rows), n * self.rows)
    }

    /// The host's lists the GPU's are copied from and to, and the step's tokens and logits.
    fn back_at(&self) -> usize {
        Self::UP
    }

    fn step_at(&self) -> usize {
        Self::UP + Self::back(self.deep)
    }

    /// The guesses of the passes behind the last step are nobody's any more.
    pub(super) fn forget(&mut self) {
        self.out = None;
    }

    /// The rows the passes behind a step were made at and their guesses, once they are there.
    fn landed(&self, b: Behind) -> Landed {
        // SAFETY: the copies to these lists have run (`done`).
        let back = unsafe { self.host(self.back_at(), Self::back(self.deep)) };
        let guess = |at: usize| Self::said_at(back, self.rows, self.deep, at);
        Landed {
            kept: (0..b.seqs.len()).map(|i| back[2 * i + 1] as usize).collect(),
            guesses: guess_places(&b.seqs, self.rows, self.blocks).into_iter().map(|of| of.into_iter().map(guess).collect()).collect(),
            seqs: b.seqs,
            chosen: b.chosen,
        }
    }
}

/// Where the guesses of each of `seqs` stand in `Lists::guesses`: guess d of sequence i in the list of that place, of `rows` values each; of a drafter that guesses in `blocks` one sequence's after the other's.
fn guess_places(seqs: &[Asked], rows: usize, blocks: bool) -> Vec<Vec<usize>> {
    let mut before = 0;
    let of = |(i, a): (usize, &Asked)| {
        let first = before;
        before += a.want;
        (0..a.want).map(|d| if blocks { first + d } else { d * rows + i }).collect()
    };
    seqs.iter().enumerate().map(of).collect()
}

/// Where a pass of the head left the states its next guesses go on from: the first rows of the slot at this address, or those `Lists::pairs` names there.
#[derive(Clone, Copy)]
enum Left {
    First(u64),
    Named(u64),
}

/// Whether the kernel that moves rows (`kern::Kern::copy_rows`) takes the widths of what the passes move: the head's state, and in a brief pass the slots its last attention finds every row in.
fn by_eights(h: &ModelDesc) -> bool {
    let brief = last_keys(h).map(|at| every_rows_slots(h, at));
    h.width(Slot::Hid).is_multiple_of(8) && brief.is_none_or(|every| every.iter().zip(&h.widths).all(|(all, w)| !all || w.is_multiple_of(8)))
}

/// What `Dyn::queues_none` finds against the head or draft model `h` in its description alone. Nothing in any that follows a server's sequences (`follow::follows_in`): those would wait for every guess.
pub(super) fn unqueued_by(h: &ModelDesc) -> Option<&'static str> {
    // (a block's convolutions read the rows before a row in its block, wherever that stands)
    let takes = |op: &Op| rows::capturable(op) || matches!(op, Op::BlockConv { .. });
    match () {
        _ if head::reads_staged(h) => Some("the head reads rows the host stages"),
        _ if !h.layers.iter().chain([&h.context]).flatten().all(takes) => Some("an operation of the head needs a row's position on the host"),
        _ if !by_eights(h) => Some("a slot of the head's is of no width that is copied by rows"),
        _ => None,
    }
}

impl Dyn {
    /// Why the head's passes are not queued behind steps of up to `rows` rows (`queue_room`), in words; None: nothing here is against it.
    fn queues_none(&self, rows: usize) -> Option<&'static str> {
        let Some(dr) = self.draft.as_ref() else { return Some("there is no draft head") };
        let rows = rows.max(block::pass_rows(&dr.p.d, rows));
        match () {
            _ if self.big.host_table(self.big.d.embed).is_some() => Some(EMBED_ON_HOST),
            _ if self.big.mats[self.big.d.embed].packed_opt().is_none() => Some("the embedding is not packed"),
            _ if unqueued_by(&dr.p.d).is_some() => unqueued_by(&dr.p.d),
            _ if !self.kern.has_step_ids() => Some("the kernels have no lookup of a step's tokens"),
            _ if self.lora.is_some() => Some("a row's adapter is named by the host"),
            _ if self.tok.as_ref().is_some_and(|b| b.bytes < 4 * rows) => Some("there is no room for the tokens of so many rows"),
            _ => None,
        }
    }

    /// The room to queue the head's passes (`Queue`), for steps of up to `rows` rows. None where a pass's tokens are not read on the GPU (an embedding or a table read on the host, one the library
    /// gives no rows of by ids there, adapters, whose rows the host names), or where an operation of the head needs a row's position on the host or its state is of no width `gather_rows` copies.
    pub(super) fn queue_room(&self, rows: usize) -> Result<Option<Queue>> {
        let (None, Some(e)) = (self.queues_none(rows), self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack)) else { return Ok(None) };
        // (the passes of a drafter's blocks have a whole block at least, however few rows a step has)
        let rows = rows.max(self.draft.as_ref().map_or(0, |x| block::pass_rows(&x.p.d, rows)));
        let q = Queue::new(rows, self.head_guesses_most().max(1), self.head_in_blocks())?;
        // SAFETY: the embedding's pack; ids holds one id (0, a row of it), the slot a chunk's rows of the hidden width.
        let ok = unsafe { self.lib.rows(&e, q.ids.ptr, 1, self.big.slot(Slot::X), self.dev.stream) }.is_ok() && self.dev.sync().is_ok();
        Ok(ok.then_some(q))
    }

    /// The rows `from` of `w` bytes that `pairs` names (each its place in `to`, and its row) copied to `to`, `n` of them, in one launch; by way of the model's X where they are moved within a slot. The
    /// model's X holds nothing then: a head's first operation has read the embedding there.
    ///
    /// # Safety
    /// `pairs` holds n pairs of rows of `from` and places below n; `to` n rows.
    pub(super) unsafe fn gather_rows(&self, to: u64, from: u64, pairs: u64, n: usize, w: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let s = self.dev.stream;
        if to != from {
            return self.kern.copy_rows(s, from, pairs, n as i32, (w / 2) as i32, to);
        }
        let x = &self.big.slots[Slot::X as usize];
        if n * w > x.bytes {
            return err(format!("{n} rows of {w} bytes moved by way of a slot of {}", x.bytes));
        }
        self.kern.copy_rows(s, from, pairs, n as i32, (w / 2) as i32, x.ptr)?;
        copy_d2d_async(to, x.ptr, n * w, s)
    }

    /// Room for the keys of the passes queued behind the step to come, before it is launched: each writes at the place of the guess it reads, which is behind the last row of the
    /// step at the most. A sequence for which there is none has its first guess alone. A block stands behind the last row kept, at the furthest behind all of them (`block::queued_from`), and one for whose block
    /// there is no room there has no guess. `slots`: the step's sequences, each with its rows.
    pub(super) fn behind_room(&mut self, slots: &[(usize, usize)]) -> Result<()> {
        let Some(q) = self.follows.as_ref().filter(|f| f.is_behind()).and_then(|f| f.queue.as_ref()) else { return Ok(()) };
        let asks: Vec<usize> = slots.iter().map(|&(slot, _)| q.asks.of(slot, q.deep)).collect();
        let writes = self.draft.as_ref().is_some_and(|x| !head::reads_rings(&x.p.d));
        // (no more than a block has whose length was chosen since they were asked for: `ModelStep::head_length`)
        let block = self.draft.as_ref().and_then(|x| block::front(&x.p.d)).map(|f| (f.0, self.block_guesses(f.0, f.2)));
        let mut wants = Vec::with_capacity(slots.len());
        for (&(slot, rows), asked) in slots.iter().zip(asks) {
            if let Some((each, most)) = block {
                let want = asked.min(most);
                let room = want > 0 && self.block_fits(slot, block::queued_from(self.seq_n(slot), rows), each)?;
                wants.push((slot, if room { want } else { 0 }));
                continue;
            }
            let n = self.seq_n(slot) + rows;
            let want = asked.min(self.ctx.saturating_sub(n + 1));
            wants.push((slot, if writes && want > 1 && !ModelStep::grow(self, slot as i32, n + want - 1)? { 1 } else { want }));
        }
        if let Some(q) = self.follows.as_mut().and_then(|f| f.queue.as_mut()) {
            q.wants = wants;
        }
        Ok(())
    }

    /// The head's passes queued behind the step that was (its `ran` rows, a token each that decodes, run with the tokens `given`, all sampled in order), where the scheduler asked for it. Whether they were.
    pub(super) fn follow_behind(&mut self, ran: &[Run], given: &[u32]) -> Result<bool> {
        if !self.follows.as_ref().is_some_and(|f| f.is_behind() && f.queue.is_some()) || ran.is_empty() || ran.iter().any(|r| r.3 != 1) {
            return Ok(false);
        }
        #[cfg(feature = "dev")]
        if let Some(f) = self.follows.as_ref().filter(|f| f.is_spoilt()) {
            // (a check's noise lies there before the first of the passes is queued: once the step has run, which reads what was staged)
            self.dev.sync()?;
            f.spoil(self);
        }
        let Some(dr) = self.draft.take() else { return Ok(false) };
        // SAFETY: the step's work is queued on the engine's stream: its rows are in the model's slots, their tokens in the head's.
        let r = unsafe { self.queue_behind(&dr, ran, given) };
        self.draft = Some(dr);
        r.map(|()| true)
    }

    /// # Safety
    /// The model's slots and the head's tokens hold the rows of the step queued last, `ran`, in order from row 0.
    unsafe fn queue_behind(&mut self, dr: &Draft, ran: &[Run], given: &[u32]) -> Result<()> {
        let (n, s, w) = (ran.len(), self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        let (Some(f), Some(rt)) = (self.follows.as_ref(), self.paged.as_ref().and_then(|pg| pg.rows.as_ref())) else {
            return err("a draft head's passes queued behind a step with no room for them");
        };
        let Some(q) = f.queue.as_ref() else { return err("a draft head's passes queued behind a step with no room for them") };
        let room = q.rows.min(dr.p.tok.bytes / 4).min(rt.rows);
        if n > room || given.len() != n {
            return err(format!("a draft head's passes behind a step of {n} rows and {} tokens, where their room holds {room}", given.len()));
        }
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack) else { return err("the embedding is not packed") };
        let seqs = asked_of(ran, |slot, _| q.wants.iter().find(|x| x.0 == slot).map_or(0, |x| x.1.min(q.deep)));
        let (at, asked) = (q.lists(), seqs.iter().filter(|a| a.want > 0).count());
        // (the step's tokens first, which the scheduler goes on with while the head runs)
        let step = q.host(q.step_at(), 2).as_mut_ptr();
        copy_d2h_async(step as *mut _, self.big.tok.ptr, 4 * n, s)?;
        copy_d2h_async(step.add(q.rows) as *mut _, self.big.val.ptr, 4 * n, s)?;
        q.landed.record(s)?;
        let up = q.host(0, Queue::UP);
        #[cfg(feature = "dev")]
        let all_kept = q.plant == Some(Plant::Kept);
        #[cfg(not(feature = "dev"))]
        let all_kept = false;
        for (i, a) in seqs.iter().enumerate() {
            // (the planted fault: the sequence's last row alone, which it then goes on from)
            let past = if all_kept { a.rows - 1 } else { 0 };
            [a.row + past, a.rows - past, a.pos + past].into_iter().zip(&mut up[3 * i..]).for_each(|(x, to)| *to = x as i32);
            up[4 * q.rows + i] = a.slot as i32;
        }
        given.iter().zip(&mut up[3 * q.rows..]).for_each(|(&t, to)| *to = t as i32);
        copy_h2d_async(at.seqs, up.as_ptr() as *const _, 4 * up.len(), s)?;
        self.kern.kept_rows(s, at.seqs, at.given, self.big.tok.ptr, asked, q.rows, q.deep + 1, at.pairs)?;
        let (deep, early) = (q.deep, f.asks_early());
        let (from, hid) = (self.big.slot(head::state(&dr.p.d)), dr.p.slot(Slot::Hid));
        let ids32 = self.tok.as_ref().map_or(0, |b| b.ptr);
        if block::front(&dr.p.d).is_some() {
            self.queue_blocks(dr, &at, ran, &seqs[..asked])?;
        } else if head::reads_rings(&dr.p.d) {
            // (a draft model with no keys of its own reads the last row kept and no other)
            if asked > 0 {
                self.gather_rows(hid, from, at.pairs, asked, w)?;
                self.kern.step_ids(s, at.from, self.big.tok.ptr, at.ids, ids32, asked)?;
                self.lib.rows(&e, at.ids, asked as i64, self.big.slot(Slot::X), s)?;
                self.queued_pass(dr, at, &seqs[..asked], (at.pos_of(!early as usize), at.pos_of(0)))?;
                let left = Left::First(dr.p.slot(head::left(&dr.p.d, asked, &(0..asked).collect::<Vec<_>>(), false).0));
                self.later_passes(dr, at, &seqs, (asked, left))?;
            }
        } else {
            copy_d2d_async(hid, from, n * w, s)?;
            self.kern.step_ids(s, at.own, self.big.tok.ptr, at.ids, ids32, n)?;
            self.lib.rows(&e, at.ids, n as i64, self.big.slot(Slot::X), s)?;
            // (the positions and the slots of the step's rows are the pass's: the step's own metadata. Of the rows no guess is asked at the keys alone are made, where the head has an end to them)
            // (nor where the model's X has no room to move a row asked for of every such slot by way of: passes of very few tokens)
            let by_way = |keys| {
                let every = super::follow::every_rows_slots(&dr.p.d, keys);
                let widest = every.iter().zip(&dr.p.d.widths).filter(|x| *x.0).map(|x| x.1 * 2).max().unwrap_or(0);
                asked * widest <= self.big.slots[Slot::X as usize].bytes
            };
            let (pp, last) = (rt.pos_at(), f.last_keys().filter(|&keys| asked < n && by_way(keys)));
            if let Some(keys) = last {
                f.set_brief(Some(Brief { at: keys, tabled: (n, n), asked: (at.slots, at.pos_of(0)), pairs: Some(at.pairs) }));
                self.guess_rows = (0..asked).collect();
            }
            self.parts = ran.iter().map(|&(slot, row0, start, rows)| self.part_of(slot, row0, rows, start)).collect::<Result<Vec<_>>>()?;
            self.lead.set(n);
            let r = self.row_tables(pp).and_then(|_| self.forward(&dr.p, n, (pp, pp), if last.is_some() { asked } else { n }));
            self.parts.clear();
            self.guess_rows.clear();
            self.lead.set(0);
            if let Some(f) = &self.follows {
                f.set_brief(None);
            }
            r?;
            let left = match last {
                Some(_) => Left::First(dr.p.slot(head::left(&dr.p.d, n, &(0..asked).collect::<Vec<_>>(), true).0)),
                None => Left::Named(dr.p.slot(head::left(&dr.p.d, n, &(0..n).collect::<Vec<_>>(), false).0)),
            };
            self.later_passes(dr, at, &seqs, (if last.is_some() { asked } else { n }, left))?;
        }
        let Some(q) = self.follows.as_mut().and_then(|f| f.queue.as_mut()) else { return err("a draft head's queue gone while it was used") };
        copy_d2h_async(q.host(q.back_at(), 1).as_mut_ptr() as *mut _, at.pairs, 4 * q.rows * Queue::back(deep), s)?;
        q.done.record(s)?;
        #[cfg(feature = "dev")]
        q.waited.set(false);
        q.out = Some(Behind { seqs, chosen: Vec::new() });
        q.counts[0] += 1;
        Ok(())
    }

    /// A pass of the head over a row of each of `seqs`, its states in Hid and its tokens' embeddings where the head reads them, at the positions `pos` (those of the queries, those of the keys).
    ///
    /// # Safety
    /// As `forward`: the lists hold the rows' slots and positions.
    unsafe fn queued_pass(&mut self, dr: &Draft, at: Lists, seqs: &[Asked], pos: (u64, u64)) -> Result<()> {
        let n = seqs.len();
        self.parts = seqs.iter().enumerate().map(|(i, a)| self.part_of(a.slot, i, 1, a.pos)).collect::<Result<Vec<_>>>()?;
        self.lead.set(n);
        let r = self.row_tables_of(at.slots, pos.1, n, 0).and_then(|_| self.forward(&dr.p, n, pos, n));
        self.parts.clear();
        self.lead.set(0);
        r
    }

    /// The passes after the head's first over `seqs`, those that want the most first: each reads its tokens where the pass before chose them and goes on from the states it left (`left`), and its
    /// guesses are kept in their list. `first`: the rows the first pass made guesses at.
    ///
    /// # Safety
    /// The first pass is queued on the engine's stream, its guesses in the head's tokens; the lists hold what `kept_rows` makes.
    unsafe fn later_passes(&mut self, dr: &Draft, at: Lists, seqs: &[Asked], (first, mut left): (usize, Left)) -> Result<()> {
        let (s, w, hid) = (self.dev.stream, dr.p.d.width(Slot::Hid) * 2, dr.p.slot(Slot::Hid));
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack) else { return err("the embedding is not packed") };
        let (one_place, early) = (head::reads_rings(&dr.p.d), self.follows.as_ref().is_some_and(|f| f.asks_early()));
        let wanted = |d: usize| seqs.iter().take_while(|a| a.want > d).count();
        #[cfg(feature = "dev")]
        let astray = self.follows.as_ref().and_then(|f| f.queue.as_ref()).is_some_and(|q| q.plant == Some(Plant::Astray));
        #[cfg(not(feature = "dev"))]
        let astray = false;
        // (for the replies that draw: a sequence's first row alone has a place the host knows, from which each pass counts on to the one it guesses at. The passes before these have run)
        let drawn = self.lay_draws(
            &seqs
                .iter()
                .take(wanted(0))
                .enumerate()
                .map(|(i, a)| Guess { slot: a.slot, token: a.pos + 2, row: i, nth: Some(0), many: a.want })
                .collect::<Vec<_>>(),
        )?;
        for d in 0.. {
            let (made, n) = (wanted(d), wanted(d + 1));
            if made == 0 {
                break;
            }
            // (the first pass may have made a guess at every row of the step)
            let (from, rows) = if let Left::Named(_) = left { (at.from, first) } else { (at.own, made) };
            if let Some(laid) = drawn {
                self.draw_laid(dr, laid, Places { rows: from, pos: at.pos_of(0), guess: d }, made, (0, rows))?;
            }
            self.kern.step_ids(s, from, dr.p.tok.ptr, at.ids, at.guesses_of(d), made)?;
            // (the rows of a pass whose chances nobody makes: the list keeps the zeros it was made with)
            match self.sums_at(0, dr.p.tok.bytes / 4) {
                0 => {}
                sums => self.kern.row_chances(s, from, sums, made, at.sure_of(d))?,
            }
            if n == 0 {
                break;
            }
            match left {
                // (the planted fault: the states a row further on)
                Left::First(x) | Left::Named(x) if astray && n < at.rows => {
                    let by = self.big.slot(Slot::X);
                    copy_d2d_async(by, x + w as u64, n * w, s)?;
                    copy_d2d_async(hid, by, n * w, s)?
                }
                Left::Named(x) => self.gather_rows(hid, x, at.pairs, n, w)?,
                Left::First(x) if x != hid => copy_d2d_async(hid, x, n * w, s)?,
                Left::First(_) => {}
            }
            match left {
                Left::Named(_) => self.keep_picks(n, at.pairs)?,
                Left::First(_) => self.keep_picks_of(&(0..n).collect::<Vec<_>>(), d == 0)?,
            }
            if let Some(t) = &self.tok {
                copy_d2d_async(t.ptr, at.guesses_of(d), 4 * n, s)?;
            }
            self.lib.rows(&e, at.ids, n as i64, self.big.slot(Slot::X), s)?;
            // (the guess before stands behind the last token kept; a draft model with no keys of its own is asked again at the last row kept)
            let pos = if one_place { (at.pos_of(!early as usize), at.pos_of(0)) } else { (at.pos_of(d + 1), at.pos_of(d + 1)) };
            self.reads_kept(true);
            let ran = self.queued_pass(dr, at, &seqs[..n], pos);
            self.reads_kept(false);
            ran?;
            left = Left::First(dr.p.slot(head::left(&dr.p.d, n, &(0..n).collect::<Vec<_>>(), false).0));
        }
        Ok(())
    }

    /// The guesses after the head's first pass, which the host launched over rows it knows: `seqs` the sequences in the order the pass was asked for them, each with the position of its last row and
    /// the guesses it wants; `left` the slot the pass left their states in, and each one's row there. The guesses of each, the first pass's too.
    ///
    /// # Safety
    /// The first pass is queued on the engine's stream, its guesses in the head's tokens in the order of `seqs`.
    pub(super) unsafe fn passes_after(&mut self, dr: &Draft, seqs: &[(usize, usize, usize)], left: (Slot, &[usize])) -> Result<Vec<Vec<Said>>> {
        let s = self.dev.stream;
        let Some(q) = self.follows.as_ref().and_then(|f| f.queue.as_ref()) else { return err("a draft head's passes queued with no room for them") };
        if seqs.len() > q.rows || left.1.len() != seqs.len() || seqs.iter().any(|x| x.2 > q.deep) {
            return err(format!("a draft head's passes for {} sequences, where their room holds {} and {} guesses each", seqs.len(), q.rows, q.deep));
        }
        let (at, r, deep) = (q.lists(), q.rows, q.deep);
        let mut order: Vec<usize> = (0..seqs.len()).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(seqs[j].2));
        let asked: Vec<Asked> = order.iter().map(|&j| Asked { slot: seqs[j].0, row: j, rows: 1, pos: seqs[j].1, want: seqs[j].2 }).collect();
        // (what `kept_rows` makes behind a step, by the host. Nothing queued reads or writes these lists: the head's last passes were waited for)
        let (up, back) = (q.host(4, 1), q.host(q.back_at(), 4 + deep));
        for (i, &j) in order.iter().enumerate() {
            up[i] = seqs[j].0 as i32;
            (back[2 * i], back[2 * i + 1], back[2 * r + i]) = (i as i32, left.1[j] as i32, -1 - j as i32);
            (0..=deep).for_each(|d| back[(3 + d) * r + i] = (seqs[j].1 + d) as i32);
        }
        copy_h2d_async(at.slots, up.as_ptr() as *const _, 4 * r, s)?;
        copy_h2d_async(at.pairs, back.as_ptr() as *const _, 4 * back.len(), s)?;
        self.later_passes(dr, at, &asked, (asked.len(), Left::Named(dr.p.slot(left.0))))?;
        let Some(q) = self.follows.as_ref().and_then(|f| f.queue.as_ref()) else { return err("a draft head's queue gone while it was used") };
        copy_d2h_async(q.host(q.back_at(), 1).as_mut_ptr() as *mut _, at.pairs, 4 * r * Queue::back(deep), s)?;
        self.dev.sync()?;
        let mut out = vec![Vec::new(); seqs.len()];
        for (&j, g) in order.iter().zip(q.landed(Behind { seqs: asked, chosen: Vec::new() }).guesses) {
            out[j] = g;
        }
        Ok(out)
    }

    /// The tokens a step chose after its `rows` rows and their logits, where the head's passes are queued behind it: read as soon as the step has run.
    pub(super) fn step_landed(&mut self, rows: usize) -> Result<Vec<(u32, f32)>> {
        // (the step's work is queued: the host tier's copies it may make beside it, before the wait)
        self.host_window()?;
        if self.gaps.is_some() || self.prof.is_some() || !self.stores().is_empty() {
            // (a step whose events are read as it lands, a profile's or an expert cache's, runs to its end with the passes behind it)
            self.dev.sync()?;
        }
        let Some(q) = self.follows.as_mut().and_then(|f| f.queue.as_mut()) else { return err("a step's tokens read behind a draft head that queues nothing") };
        q.landed.wait_host()?;
        // SAFETY: the copies to these lists have run, and none is queued to them before the next step's.
        let step = unsafe { q.host(q.step_at(), 2) };
        let out: Vec<(u32, f32)> = (0..rows).map(|i| (step[i] as u32, f32::from_bits(step[q.rows + i] as u32))).collect();
        if let Some(b) = &mut q.out {
            b.chosen = out.iter().map(|x| x.0).collect();
        }
        Ok(out)
    }

    /// The passes queued behind the last step waited for, where there are any: before the host changes a table they read or gives a block back that they write. Their guesses stay to be read.
    pub(super) fn head_settle(&self) -> Result<()> {
        match self.follows.as_ref().and_then(|f| f.queue.as_ref()) {
            Some(q) if q.out.is_some() => {
                #[cfg(feature = "dev")]
                q.waited.set(true);
                q.done.wait_host()
            }
            _ => Ok(()),
        }
    }

    /// `head_settle` before a slot is given on: its sequence ended, was given up on or is sent back to wait, and nobody may ask for its guesses.
    pub(super) fn head_let_go(&self) -> Result<()> {
        #[cfg(feature = "dev")]
        if self.follows.as_ref().and_then(|f| f.queue.as_ref()).is_some_and(|q| q.plant == Some(Plant::Early)) {
            // (a check's planted fault)
            return Ok(());
        }
        self.head_settle()
    }

    /// A slot's blocks are given back now: counted where the passes queued behind the last step were not waited for, or still run (`behind_counts`).
    #[cfg(feature = "dev")]
    pub(super) fn given_on(&mut self) -> Result<()> {
        if let Some(q) = self.follows.as_mut().and_then(|f| f.queue.as_mut()).filter(|q| q.out.is_some()) {
            q.counts[3] += (!q.waited.get() || !q.done.done()?) as u64;
        }
        Ok(())
    }

    /// The guesses of the passes queued behind the last step, for `seqs`: None where none were queued, or where the head has to read the step's rows again.
    pub(super) fn behind_answer(&mut self, seqs: &[Followed]) -> Result<Option<Vec<Vec<Said>>>> {
        self.head_settle()?;
        let Some(q) = self.follows.as_mut().and_then(|f| f.queue.as_mut()) else { return Ok(None) };
        let out = q.out.take();
        q.asks.landed(out.iter().flat_map(|b| &b.seqs).map(|a| a.slot), seqs.iter().map(|x| (x.slot as usize, x.guesses)));
        q.ran = None;
        let Some(b) = out else { return Ok(None) };
        let l = q.landed(b);
        let out = l.answer(seqs);
        q.ran = out.is_some().then(|| l.seqs.iter().map(|a| a.want).max().unwrap_or(0));
        #[cfg(feature = "dev")]
        let out = match (q.before.replace(l), q.plant) {
            (Some(old), Some(Plant::Stale)) => Some(seqs.iter().map(|x| old.by_slot(x.slot as usize, x.guesses)).collect()),
            _ => out,
        };
        q.counts[1 + out.is_none() as usize] += 1;
        Ok(out)
    }

    /// The rows `kept_rows` finds of a step of as many sequences as `rows` has numbers, each with that many rows, whose tokens `given` and `chosen` hold, against those the host finds (`last_kept`), with
    /// the lists the kernel makes of them: how many of its values are others.
    #[cfg(feature = "dev")]
    pub(crate) fn kept_rows_apart(&self, rows: &[usize], given: &[u32], chosen: &[u32]) -> Result<usize> {
        let (n, all, places) = (rows.len(), rows.iter().sum::<usize>(), 3);
        if given.len() != all || chosen.len() != all {
            return err(format!("{} and {} tokens of a step of {all} rows", given.len(), chosen.len()));
        }
        let (mut seqs, mut want, mut first) = (Vec::new(), vec![-7i32; (3 + places) * n], 0);
        for (i, &m) in rows.iter().enumerate() {
            seqs.extend([first as i32, m as i32, 100 * i as i32]);
            let k = last_kept(&given[first..first + m], &chosen[first..first + m]);
            (want[2 * i], want[2 * i + 1], want[2 * n + i]) = (i as i32, (first + k) as i32, -1 - (first + k) as i32);
            (0..places).for_each(|d| want[(3 + d) * n + i] = (100 * i + k + d) as i32);
            first += m;
        }
        let ints = |v: &[u32]| v.iter().map(|&t| t as i32).collect::<Vec<i32>>();
        let on = |v: &[i32]| -> Result<Buf> {
            let b = Buf::zeroed(4 * v.len().max(1))?;
            b.write(0, v)?;
            Ok(b)
        };
        let (at, given, chosen, out) = (on(&seqs)?, on(&ints(given))?, on(&ints(chosen))?, on(&vec![-7; want.len()])?);
        // SAFETY: the lists hold the sequences and their rows, the output the lists of n values.
        unsafe { self.kern.kept_rows(self.dev.stream, at.ptr, given.ptr, chosen.ptr, n, n, places, out.ptr)? };
        self.dev.sync()?;
        let mut got = vec![0i32; want.len()];
        out.read(0, &mut got)?;
        Ok(got.iter().zip(&want).filter(|(a, b)| a != b).count())
    }

    /// `ModelStep::follow_deep`.
    pub(super) fn behind_deep(&self) -> Option<usize> {
        self.follows.as_ref().and_then(|f| f.queue.as_ref()).and_then(|q| q.ran)
    }

    /// The steps the head's passes were queued behind so far, those whose guesses were taken, and those whose rows the head read again; and the slots given on while such passes ran, which is a fault.
    #[cfg(feature = "dev")]
    pub(crate) fn behind_counts(&self) -> [u64; 4] {
        self.follows.as_ref().and_then(|f| f.queue.as_ref()).map_or([0; 4], |q| q.counts)
    }

    /// The head's passes queued behind the steps to come, or each step read first. Whether they were.
    #[cfg(feature = "dev")]
    pub(crate) fn behind_steps(&mut self, on: bool) -> bool {
        self.follows.as_mut().and_then(|f| f.queue.as_mut()).is_some_and(|q| std::mem::replace(&mut q.behind, on))
    }

    /// Why no passes of the head are queued behind this engine's steps, in words, once it was found that none are.
    #[cfg(feature = "dev")]
    pub(crate) fn behind_not(&self) -> &'static str {
        match self.queues_none(self.head_room()) {
            Some(why) => why,
            None if super::follow::queues_behind(self.head_in_blocks()).is_ok_and(|on| !on) => {
                "not on this GPU, or not asked for (GLYD_ENGINE_HEAD_BEHIND, and GLYD_ENGINE_BLOCK_BEHIND of a block draft model)"
            }
            None => "the library gives no rows of the embedding by tokens on the GPU",
        }
    }

    /// Whether no passes are queued because of where the model's embedding is: what a check has no fault to find in.
    #[cfg(feature = "dev")]
    pub(crate) fn behind_never(&self) -> bool {
        self.queues_none(self.head_room()) == Some(EMBED_ON_HOST)
    }

    /// A sequence of a model with recurrent states goes on from a guess that it did not keep from now on, or from its own token again: a planted fault, for checks. False where the model has no such states,
    /// so that there is nothing to plant.
    #[cfg(feature = "dev")]
    pub(crate) fn plant_refused(&mut self, on: bool) -> bool {
        self.held.plant_refused(on);
        self.places.plant_refused(on);
        self.held.on() || self.places.len() > 0
    }

    /// A fault planted in the passes behind a step from now on, or none but the one the whole run has (`Plant::asked`).
    #[cfg(feature = "dev")]
    pub(crate) fn behind_plant(&mut self, plant: Option<Plant>) {
        if let Some(q) = self.follows.as_mut().and_then(|f| f.queue.as_mut()) {
            q.plant = plant.or(Plant::asked());
        }
    }
}

#[cfg(feature = "dev")]
impl Landed {
    /// The guesses made for whichever sequence was in `slot`, whatever it held.
    fn by_slot(&self, slot: usize, n: usize) -> Vec<Said> {
        self.seqs.iter().position(|a| a.slot == slot).map_or(Vec::new(), |i| self.guesses[i].iter().copied().take(n).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The draft heads of the releases' configs that have one, each by its release's name, behind its model.
    #[cfg(feature = "dev")]
    fn heads_of_releases() -> Vec<(String, ModelDesc, ModelDesc)> {
        use super::super::split;
        use crate::runtime::{config::ModelConfig, describe::describe_config};
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).unwrap();
        let mut configs: Vec<(String, String)> = ["nemotron_h_config.json", "qwen4x_config.json"].map(|f| (f.to_string(), read(f))).to_vec();
        let many: std::collections::BTreeMap<String, serde_json::Value> = serde_json::from_str(&read("qwen35_configs.json")).unwrap();
        configs.extend(many.into_iter().map(|(name, c)| (name, c.to_string())));
        let of = |(name, text): (String, String)| {
            let c = ModelConfig::parse(&text).unwrap();
            let mut h = split::lowered_head(&describe_config(&c).unwrap(), 4096).unwrap()?;
            head::norm_rows(&mut h);
            Some((name, split::lowered_of(&c, 4096).unwrap(), h))
        };
        let all: Vec<_> = configs.into_iter().filter_map(of).collect();
        assert_eq!(all.len(), 11, "the configs of releases whose head follows");
        all
    }

    /// Whatever follows a server's sequences by its description has its passes queued behind the steps by it too, so no model waits for guesses that others have queued: the heads of the releases'
    /// configs, and a draft model that reads the model's rings.
    #[cfg(feature = "dev")]
    #[test]
    fn what_follows_a_servers_sequences_is_queued_behind_its_steps() {
        use super::super::{
            follow::{follows_in, in_one_pass},
            gemma4, split,
        };
        use crate::runtime::config::ModelConfig;
        for (name, big, h) in heads_of_releases() {
            assert!(follows_in(&big, &h), "{name}: its head follows no sequences");
            assert_eq!(unqueued_by(&h), None, "{name}");
        }
        let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen4x_config.json")).unwrap();
        let c = crate::gemma4::ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, false).unwrap();
        let (big, mut h) = (gemma4::describe(&c), gemma4::describe_draft(&c, &c));
        assert!(head::reads_rings(&h) && in_one_pass(&big, &h));
        assert_eq!(unqueued_by(&h), None);
        // (each of the three is told where it is so; and what holds such an operation follows no sequences)
        let with = |op: Op| {
            let mut x = h.clone();
            x.layers[0].push(op);
            x
        };
        let table = split::lowered_of(&ModelConfig::parse(&text).unwrap(), 4096).unwrap();
        let table = table.layers.into_iter().flatten().find(|op| matches!(op, Op::NgramRows(_))).expect("rows the host stages");
        for (x, why) in [(with(table), "stages"), (with(Op::DraftIn { scale: 1.0 }), "position")] {
            assert!(unqueued_by(&x).is_some_and(|w| w.contains(why)) && !in_one_pass(&big, &x), "{why}");
        }
        h.widths[Slot::Hid as usize] = 12;
        assert!(unqueued_by(&h).is_some_and(|w| w.contains("width")));
    }

    /// A plan counts the lists of whatever guesses for a server's sequences as the engine makes them, for every number of guesses it can be loaded with, also where a server's steps have places for fewer: the releases' own
    /// heads, a draft model that reads the model's rings, and the block drafters.
    #[cfg(feature = "dev")]
    #[test]
    fn a_plan_counts_the_lists_of_every_guess_a_drafter_is_loaded_with() {
        use super::super::{follow, gemma4, rows::HeadRoom};
        let mut all = heads_of_releases();
        let c = crate::gemma4::ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, false).unwrap();
        all.push(("a draft model that reads the model's rings".into(), gemma4::describe(&c), gemma4::describe_draft(&c, &c)));
        all.extend(block::tests::drafters());
        for (name, big, h) in &all {
            // (a block drafter makes no more guesses than its block has)
            let most = if block::front(h).is_some() { block::guesses_beside(big, h) } else { usize::MAX };
            // (a server of more sequences than a step had rows for before has a row of logits for each of them)
            let of = |users| HeadRoom::of(h, big, 2048).bytes(users, 4096, 0);
            assert!(of(128) >= of(64) + 64 * 4 * h.vocab as u64, "{name}: {} bytes for 64 users, {} for 128", of(64), of(128));
            for guesses in [1, 3, 7, 15] {
                let plain = HeadRoom::of(h, big, 2048);
                let (room, deep) = (plain.clone().of_guesses(guesses), guesses.min(most));
                for (users, rows) in [(1, 1 + deep), (1, 4), (4, 16), (16, 48), (64, 64), (64, 256)] {
                    let (made, counted) = (follow::made(h, rows, deep, users), room.lists(rows, users));
                    // (what is counted besides: the lists for as many guesses as places are planned for, a sum for a head that says no chances, and a block drafter's for a whole block)
                    let least = follow::made(h, rows, deep.max(plain.each()), users) + 8 * rows;
                    let over = if most == usize::MAX { least } else { 2 * least };
                    assert!((made..=over).contains(&counted), "{name}, {guesses} guesses, {users} users, {rows} rows: {made} bytes made, {counted} counted");
                    // (a count that goes by the places alone is short of them)
                    assert_eq!(plain.lists(rows, users) < made, deep > plain.each(), "{name}, {guesses} guesses, {users} users, {rows} rows");
                }
                assert_eq!(room.each(), guesses.min(plain.each()), "{name}: places are planned as before");
            }
        }
    }

    /// The guesses that come back of a step: of a head a list for each place of a guess, of a drafter's blocks one sequence's after the other's, which nothing else says where one wants fewer than another.
    #[test]
    fn the_guesses_come_back_by_their_place_or_a_sequence_after_the_other() {
        let of = |slot, want| Asked { slot, row: 0, rows: 1, pos: 9, want };
        let seqs = [of(4, 3), of(0, 1), of(2, 1), of(1, 0)];
        assert_eq!(guess_places(&seqs, 16, false), [vec![0, 16, 32], vec![1], vec![2], vec![]]);
        assert_eq!(guess_places(&seqs, 16, true), [vec![0, 1, 2], vec![3], vec![4], vec![]]);
    }

    #[test]
    fn a_step_keeps_the_guesses_up_to_the_first_the_model_did_not_choose() {
        // (the token of the sequence's own row, then its guesses; and what the model chose after each)
        assert_eq!(last_kept(&[5], &[9]), 0);
        assert_eq!(last_kept(&[5, 9, 4], &[9, 4, 7]), 2);
        assert_eq!(last_kept(&[5, 9, 4], &[9, 3, 7]), 1);
        // (one that is right behind one that is not stays out)
        assert_eq!(last_kept(&[5, 8, 4], &[9, 4, 7]), 0);
    }

    #[test]
    fn a_steps_sequences_are_those_that_want_the_most_first() {
        // (slot 3 with two guesses, slot 0 with none, slot 1 with one)
        let ran: Vec<Run> = vec![(3, 0, 10, 1), (3, 1, 11, 1), (3, 2, 12, 1), (0, 3, 40, 1), (1, 4, 7, 1), (1, 5, 8, 1)];
        let of = |slot, row, rows, pos, want| Asked { slot, row, rows, pos, want };
        assert_eq!(asked_of(&ran, |slot, _| [3, 1, 0, 1][slot]), [of(0, 3, 1, 40, 3), of(3, 0, 3, 10, 1), of(1, 4, 2, 7, 1)]);
        assert_eq!(asked_of(&ran, |_, n| 20usize.saturating_sub(n)), [of(1, 4, 2, 7, 11), of(3, 0, 3, 10, 7), of(0, 3, 1, 40, 0)]);
        assert_eq!(asked_of(&[], |_, _| 1), []);
    }

    #[test]
    fn a_guess_is_read_where_the_passes_wrote_it() {
        // (three guesses of up to two rows: the pairs, their rows, a position for every guess and one more, and only then the guesses and their chances)
        let (rows, deep) = (2, 3);
        let chances = [0.5f32, 0.25, 0.75, 1.0, 0.125, 0.375];
        let mut back = vec![0, 4, 1, 6, 4, 6];
        back.extend([11, 41, 12, 42, 13, 43, 14, 44]);
        back.extend([500, 900, 501, 901, 502, 902]);
        back.extend(chances.map(|c| c.to_bits() as i32));
        assert_eq!(back.len(), rows * Queue::back(deep));
        let read: Vec<Said> = (0..rows * deep).map(|at| Queue::said_at(&back, rows, deep, at)).collect();
        assert_eq!(read, [500, 900, 501, 901, 502, 902].into_iter().zip(chances).collect::<Vec<Said>>());
    }

    #[test]
    fn a_sequence_has_the_guesses_it_asked_for_last() {
        let mut a = Asks::default();
        assert_eq!(a.of(2, 3), 3);
        a.told(2, 1);
        a.told(0, 0);
        assert_eq!([a.of(0, 3), a.of(1, 3), a.of(2, 3), a.of(7, 3)], [0, 3, 1, 3]);
        a.told(2, 5);
        assert_eq!(a.of(2, 3), 3);
    }

    /// Of 32 sequences a server drafts one: guesses are made for that one alone, once a step has shown which it is, and for another as soon as it is drafted. (Blocks of a drafter have all their rows for whoever wants a single
    /// guess, so that 31 sequences no longer drafted would cost a pass of some 500 rows behind every step.)
    #[test]
    fn no_guesses_are_made_for_sequences_that_are_drafted_no_more() {
        for deep in [3, 15] {
            let mut a = Asks::default();
            let slots = || 0..32usize;
            // (the rows of the passes behind a step of a token each: a head's later passes have a row for each guess after the first, a drafter's blocks one more than the most guesses)
            let rows = |a: &Asks| {
                let ran: Vec<Run> = slots().map(|slot| (slot, slot, 100, 1)).collect();
                let seqs = asked_of(&ran, |slot, _| a.of(slot, deep));
                let drafted = seqs.iter().filter(|x| x.want > 0).count();
                (seqs.iter().map(|x| x.want.saturating_sub(1)).sum::<usize>(), drafted * (deep + 1))
            };
            // (all are drafted at first, and each asked for as many as there are)
            a.landed(slots(), slots().map(|slot| (slot, deep)));
            assert_eq!(rows(&a), (32 * (deep - 1), 32 * (deep + 1)));
            // (the head is left for all but the request that came last)
            a.landed(slots(), [(7, deep)].into_iter());
            assert_eq!(rows(&a), (deep - 1, deep + 1), "one of 32 is drafted");
            // (a new request in another one's slot, whose prompt was read: it asks, and has them)
            a.landed(slots(), [(7, deep), (9, deep)].into_iter());
            assert_eq!(rows(&a), (2 * (deep - 1), 2 * (deep + 1)));
            // (a step of other sequences says nothing of those that sat it out)
            a.landed(0..4, std::iter::empty());
            assert_eq!([a.of(3, deep), a.of(7, deep), a.of(9, deep)], [0, deep, deep]);
        }
    }

    fn landed() -> Landed {
        // (slot 2 ran the token 5 at position 10 and the guesses 6 and 7, the model chose 6, 8 and 1; slot 0 ran 3 at position 4)
        let seqs = vec![Asked { slot: 2, row: 0, rows: 3, pos: 10, want: 3 }, Asked { slot: 0, row: 3, rows: 1, pos: 4, want: 1 }];
        Landed { seqs, chosen: vec![6, 8, 1, 9], kept: vec![1, 3], guesses: vec![said(&[20, 21, 22]), said(&[30])] }
    }

    /// Guesses with a chance each that says which one it is.
    fn said(tokens: &[u32]) -> Vec<Said> {
        tokens.iter().map(|&t| (t, 1.0 / t as f32)).collect()
    }

    #[test]
    fn the_guesses_are_those_of_the_row_the_scheduler_kept() {
        let q = |slot, pos, next, guesses| Followed { slot, pos, next, guesses };
        let l = landed();
        // (in the order asked, and no more than asked)
        assert_eq!(l.answer(&[q(0, 4, &[9], 3), q(2, 10, &[6, 8], 2)]), Some(vec![said(&[30]), said(&[20, 21])]));
        assert_eq!(l.answer(&[]), Some(vec![]));
        // (a reply that ended at its first token wants none, whatever row the head went on from)
        assert_eq!(l.answer(&[q(2, 10, &[6], 0)]), Some(vec![vec![]]));
        // (another row than the head's, another token, another place, a sequence that was not in the step)
        assert_eq!(l.answer(&[q(2, 10, &[6], 2)]), None);
        assert_eq!(l.answer(&[q(2, 10, &[6, 7], 2)]), None);
        assert_eq!(l.answer(&[q(0, 5, &[9], 1)]), None);
        assert_eq!(l.answer(&[q(1, 4, &[9], 1)]), None);
        assert_eq!(l.answer(&[q(0, 4, &[9], 1), q(2, 10, &[6, 8, 1], 1)]), None);
        assert_eq!(l.answer(&[q(2, 10, &[], 1)]), None);
        // (one that asked for none before the step, or had no room for a block behind it, has none now, whichever row was kept; its tokens are held to all the same)
        let mut none = landed();
        (none.seqs[0].want, none.kept[0], none.guesses[0]) = (0, 77, Vec::new());
        assert_eq!(none.answer(&[q(0, 4, &[9], 1), q(2, 10, &[6, 8], 2)]), Some(vec![said(&[30]), vec![]]));
        assert_eq!(none.answer(&[q(2, 10, &[6, 7], 2)]), None);
    }
}
