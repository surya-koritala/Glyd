//! A draft head of the model's own beside the scheduler's steps of several sequences (`ModelStep::follow`).
//!
//! The head is one block or two that reads the model's last state at a position and the token after it, and guesses the token after that. So it runs once a step's tokens are known: one pass over
//! the step's rows, each its sequence's own (the rows a prompt's chunk ran too, so that the head's keys have no holes), whose last row of each sequence makes its first guess; then a pass a further
//! guess, a row a sequence, each reading the head's own state and the guess before. The guesses ride in the next step as prompt lookup's do (`sched::Row::drafts`): the model's own rows say which are
//! kept, and a head that guesses wrong costs time and changes no token.
//!
//! Beside rows that decode and nothing else, whose tokens the step chooses itself (the largest logit, or a draw it makes), the first pass is queued right behind the step (`Dyn::first_behind`): over
//! every row of it, kept or not, each with the token the step left on the GPU, so that the GPU does not wait for the host to read them. The host then takes the guess after the last row kept.
//!
//! On Hopper all of the passes are queued there, one behind the other, and the first makes a guess for the last row kept alone, which the GPU finds itself (`Dyn::follow_behind`, src/dynamic/behind.rs). So
//! are those of a block draft model, whose blocks begin after that row.
//!
//! The head's keys and values are in the pools of the model's (`Dyn::page`), in the same blocks, so what becomes of a sequence's blocks (shared by name, swapped, given back) becomes of the head's
//! with them. A row the model runs again at a position writes the head's over again too: what a guess past the kept ones left there is never read.
//!
//! Of a row no guess is asked at (all of a prompt's but its last, and those before the last one kept of a step) only its keys and values are read again, so nothing else of it is made (`Brief`): not
//! the head's attention, nor what stands after it.
//!
//! A model some of whose operations take no guessed row beside others' (`rides`) has no head that follows: it drafts one sequence alone (`ModelStep::draft`).
//!
//! A draft model with no keys of its own, whose attentions read the model's rings (`head::reads_rings`), follows the sequences in the same rounds. A pass of it is a row a sequence, the last one kept: it
//! goes on from the model's state there and the token after it, its query stands at that token's place and reads the keys up to the row before. Every further guess of the round is asked at the same
//! place, over the same keys, from the state the pass before left. So a prompt costs it nothing, a row it did not see leaves no hole, and no block has to be there for its guesses.
use super::behind::Queue;
use super::drawn::Guess;
use super::picked::KeptPicks;
use super::{head, op_rides, pools_ride, rides, rows, Draft, Dyn, LogitRows, ModelDesc, MtpFront, Op, Slot, SLOTS};
use crate::dev::{copy_d2d_async, Buf};
use crate::ffi::{err, Error, Result};
use crate::gpu_ops::GpuOps;
use crate::sched::{Followed, Following, ModelStep};

/// A sequence's rows of a pass: its slot, their first row in the pass, the first one's position, and how many.
pub(super) type Run = (usize, usize, usize, usize);

/// The row of `ran` that ran position `p` of the sequence in `slot`: the last one that did, for in the steps since the head read last the slot can have been another sequence's before.
fn row_of(ran: &[Run], slot: usize, p: usize) -> Option<usize> {
    ran.iter().rev().find(|r| r.0 == slot && (r.2..r.2 + r.3).contains(&p)).map(|r| r.1 + p - r.2)
}

/// A pass of the head most of whose rows no guess is asked at (`Dyn::launch_pass`): the others end at the head's last attention, once their keys and values are made (`Dyn::attn_brief`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Brief {
    /// The head's last attention: its layer, and its place in it (`last_keys`).
    pub(super) at: (usize, usize),
    /// The leading rows whose keys and values are made in one launch, each through its own sequence's table, and the parts they are.
    pub(super) tabled: (usize, usize),
    /// Where the slots of the rows asked for a guess are on the GPU, and their positions.
    pub(super) asked: (u64, u64),
    /// Where the rows themselves are named there, each behind its place among them (`kern::Kern::copy_rows`), in a pass queued before the host knows them; None: they are `Dyn::guess_rows`.
    pub(super) pairs: Option<u64>,
}

/// The last operation of a head by which a row reads another (its layer, and its place in it): what a row leaves after it is read by the row's own guess alone. That is the head's last attention,
/// before which every row runs whole. None for a head whose rows act on each other otherwise than by an attention over the keys each writes (a recurrent state, a sliding convolution, a latent
/// attention, one that reads another's keys): such an operation takes a sequence's rows in their order, and every row runs whole through all of it.
pub(super) fn last_keys(d: &ModelDesc) -> Option<(usize, usize)> {
    if super::block::front(d).is_some() {
        // (a block draft model's rows are of two passes, its context's and its blocks')
        return None;
    }
    let mut last = None;
    for (l, ops) in d.layers.iter().enumerate() {
        for (i, op) in ops.iter().enumerate() {
            match op {
                Op::Attn(a) if op_rides(op) && a.writes && !a.two_sided => last = Some((l, i)),
                _ if rows::row_wise(op) && op.rings().is_empty() && op.states().is_empty() => {}
                _ => return None,
            }
        }
    }
    last
}

/// The slots (by `Slot as usize`) that hold every row of a brief pass whose last attention is at `at`: the head's input and what the operations up to that attention's keys leave. The others hold the
/// rows asked for a guess alone. Every slot, where one of those operations is of a kind whose slots are not named here.
pub(super) fn every_rows_slots(d: &ModelDesc, at: (usize, usize)) -> [bool; SLOTS] {
    let mut held = [false; SLOTS];
    let mut hold = |slots: &[Slot]| slots.iter().for_each(|&s| held[s as usize] = true);
    hold(&[Slot::Hid]);
    let before = d.layers.iter().enumerate().flat_map(|(l, ops)| ops.iter().enumerate().map(move |(i, op)| ((l, i), op))).take_while(|x| x.0 < at).map(|x| x.1);
    for op in std::iter::once(&d.first).chain(before) {
        match *op {
            Op::MtpIn { front: MtpFront::Joined { .. }, .. } => hold(&[Slot::In, Slot::X]),
            Op::RmsNorm { y, .. } | Op::Norm { y, .. } | Op::LayerNorm { y, .. } | Op::Linear { y, .. } | Op::F8Lin { y, .. } => hold(&[y]),
            // (one before the last: its rows are all read on)
            Op::Attn(_) => hold(&[Slot::Qo, Slot::Att]),
            _ => return [true; SLOTS],
        }
    }
    held
}

/// A guess and the chance the draft head gives it: its share of the softmax of the row it was chosen at (0: not known).
pub(super) type Said = (u32, f32);

/// What the head needs of the step before it.
pub(super) struct Follows {
    /// Of each row whose guess was chosen, the sum of exp(x - max) over the logits it was chosen among (f64): its chance is one over that. None: no chance is made (`says_chances`).
    sums: Option<Buf>,
    /// The chances of the guesses of the last `follow`, sequence by sequence; none where they are not known.
    pub(super) sure: Vec<Vec<f32>>,
    /// The last pass's rows, in its order.
    ran: Vec<Run>,
    /// The state of the last pass's every row where the pass moved some of its rows to its end for the LM head (`logits_pass`), and whether it did; else they are in the model's own slot.
    /// None: a head that goes on from the model's streams, which no row is moved in.
    states: Option<Buf>,
    moved: bool,
    /// The rows of the steps the head reads later (`Following::Later`), and their states, a step's after those of the step before.
    later: Vec<Run>,
    kept: Buf,
    /// The sequences left out of a pass of the head because one of their rows was kept nowhere, since the scheduler asked last.
    lost: std::cell::Cell<u64>,
    /// What the head does with the rows of the step to come (`ModelStep::following`), and the room to queue its passes, behind that step or behind its first one.
    how: Following,
    /// The room to queue the head's passes behind the step to come (`behind::Queue`); where that is not made, the room to queue the first of them there and what it read: the token chosen after each of the
    /// step's rows with the head's guess after that one, None where no pass was queued behind the last step.
    pub(super) queue: Option<Queue>,
    first: Option<First>,
    read: Option<Vec<(u32, Said)>>,
    draws: Draws,
    /// When the next passes, of one sequence, make no further guess (`ModelStep::follow_until`).
    pub(super) until: Option<crate::draft::Halt>,
    /// The LM head's first rows, by which one sequence's guesses are chosen (`Short`); None: by all of them.
    pub(super) short: Option<Short>,
    /// Whether a pass is given its tokens' embeddings and nothing the host stages for the model's own operations (`Dyn::embed_head`): every head's but one whose pass is a block. A development build's GLYD_ENGINE_HEAD_BARE=0: as the model's own pass, for the times before and after.
    pub(super) bare: bool,
    /// Where a brief pass's other rows end (`last_keys`; None: every pass runs its rows whole), and the brief pass that runs now.
    last_keys: Option<(usize, usize)>,
    now: std::cell::Cell<Option<Brief>>,
    /// Whether the guesses after the first go on from the wrong rows: a check's planted fault (`Dyn::head_astray`).
    pub(super) astray: std::cell::Cell<bool>,
    /// Whether a draft model that reads the model's rings asks a place early: a check's planted fault (`Dyn::head_early`).
    early: std::cell::Cell<bool>,
    /// The bytes staged for the model's steps that were spoilt before the head's passes, where a check asked for it (`Dyn::head_noise`).
    #[cfg(feature = "dev")]
    noise: std::cell::Cell<Option<usize>>,
    /// The states the first guesses go on from, a sequence's after the other, where a check asked for them (`Dyn::head_saw`).
    saw: std::cell::RefCell<Option<Vec<Vec<u16>>>>,
    /// The slots, then the positions, of the rows a brief pass is asked a guess at; of a block drafter's rows, their last keys' positions too.
    pub(super) asked: Buf,
    /// The picks of a head's indexer that its later passes read again. None: a head whose passes each pick for themselves, or that picks nothing.
    pub(super) picks: Option<KeptPicks>,
    /// The GPU's waits for the host around the head's passes, for measures: from a step's samples read to the head's first pass queued, and from its last guesses read to the next step queued. Each
    /// the moment it began, if it runs, then how many there were and their time in ns.
    waits: [std::cell::Cell<(Option<std::time::Instant>, u64, u64)>; 2],
}

/// The room of the head's first pass queued behind a step without a wait: the sources of its rows' tokens, written by the host before each step and read by a copy that the step's end waits for,
/// and the same with the tokens' ids on the GPU.
struct First {
    host: crate::dev::Pinned,
    src: Buf,
    ids: Buf,
    /// The places the queries of a draft model that reads the model's rings are asked at: behind the sources in `host`.
    at: Buf,
}

/// The room of the draws a step makes of its own rows, written by the host before each step and read by a copy that the step's end waits for. Every head that follows has it, whether or not a pass
/// is queued behind the step: rows that carry guesses run to their end, and their draws are made there.
struct Draws {
    host: crate::dev::Pinned,
    at: Buf,
}

/// The bytes of a draw a step makes itself.
const DRAW: usize = std::mem::size_of::<crate::sampler::Draw>();

/// Whether the draft head or draft model `h` says how sure it is of each guess it makes for a server's sequences: 1 over the sum of its row's exponentials, which is made of rows of a multiple of 8
/// logits (`exp_sum_rows`), or of the candidates its own kernel chooses among. GLYD_ENGINE_HEAD_SURE=0 turns it off: how many guesses ride then goes by their places alone.
fn says_chances(h: &ModelDesc) -> bool {
    let pairs = super::block::front(h).is_some_and(|f| f.3.is_some());
    (pairs || h.vocab.is_multiple_of(8)) && crate::tune!("GLYD_ENGINE_HEAD_SURE").as_deref() != Some("0")
}

/// The bytes of `Follows` that a row of a step takes beside its states, for a draft head or draft model `h` that makes up to `each` guesses a sequence: the sum its guess's chance is made of, the draw
/// the step makes itself, the lists the passes are queued with and the picks its later passes read again; and of all but a block drafter its place among the rows asked. (A block has its rows' places counted by the pass.)
pub(super) fn row_bytes(h: &ModelDesc, each: usize) -> usize {
    8 + DRAW + if super::block::front(h).is_some() { 0 } else { 8 } + super::behind::row_bytes(each) + KeptPicks::row_bytes(h)
}

/// The bytes of the lists that `Dyn::follow_room` makes for the head `h` with steps of up to `rows` rows of `users` sequences, `deep` guesses each: those of `Follows`, of the passes queued behind the steps, of a block drafter's
/// own passes, and of what its guesses are drawn from.
#[cfg(all(test, feature = "dev"))]
pub(super) fn made(h: &ModelDesc, rows: usize, deep: usize, users: usize) -> usize {
    let pass = super::block::pass_rows(h, rows);
    let asked = if pass > 0 { 12 * pass } else { 8 * rows };
    let own = (8 * says_chances(h) as usize + DRAW + KeptPicks::row_bytes(h) + super::block::row_bytes(h)) * rows + asked;
    own + super::behind::made(rows.max(pass), deep) + super::drawn::made(h, rows, deep, users)
}

/// The first rows of the model's LM head, by which a draft head chooses the guesses of one sequence: a vocabulary's ids stand in the order in which its tokenizer made its pieces, the commonest first, so that
/// most of a text is of them, and a product of a few of the rows takes that much less time. A guess is the model's own choice or it is not kept, whichever rows it was chosen among, and the chance it has here is
/// mended by what is kept, as any is (`draft::Sure`). A text that has many others is guessed by the whole head while it does (`Turn::MOST`).
pub(super) struct Short {
    pub(super) mat: super::Mat,
    pub(super) turn: Turn,
}

/// Whether the passes that run are by the first `rows` rows of the head (`Short`).
pub(super) struct Turn {
    pub(super) rows: usize,
    /// The share of the reply's last tokens that are not among the rows, and whether the pass that runs is by these rows.
    out: std::cell::Cell<f32>,
    pub(super) on: std::cell::Cell<bool>,
}

impl Short {
    /// The rows of a head that are worth a choice among fewer: the product of a smaller one is a small part of a pass.
    const FROM: usize = 1 << 17;

    /// The part of the rows a choice is among: a third where the time and the replies were read, by a head of the model's `streams` on a whole Ada GPU of 142 processors that has no kernel tile of its own (code 89);
    /// 0, all of them, on every other GPU and for every other head.
    fn part(code: i64, sms: i32, streams: bool) -> usize {
        if streams && code == 89 && sms == 142 {
            3
        } else {
            0
        }
    }

    /// How many of a head's `rows` rows, a `part`th of them in whole blocks of 64 and of the 8 logits a chance is made of; None: all.
    fn rows_of(rows: usize, part: usize) -> Option<usize> {
        (rows >= Self::FROM && part > 1).then(|| (rows / part).next_multiple_of(64))
    }
}

impl Turn {
    /// The most tokens in one of a text guessed by these rows that are not among them. One is a guess lost, a few rounds in a hundred of a round's gain each; the whole head's passes make every round longer.
    const MOST: f32 = 0.1;

    /// How many tokens back the share goes, about.
    const BACK: f32 = 32.0;

    /// The passes of a step begin: of `one` sequence or of several, whose replies went on by the tokens `next`. (Not a prompt's: a chat's marks stand at the end of the vocabulary, and say nothing of the reply.)
    fn begin(&self, one: bool, next: &[u32]) {
        self.out.set(next.iter().fold(self.out.get(), |out, &t| out + ((t as usize >= self.rows) as u8 as f32 - out) / Self::BACK));
        self.on.set(one && self.out.get() < Self::MOST);
    }
}

impl Follows {
    /// The bytes of its states and lists on the GPU, which a plan counts (`HeadRoom`).
    #[cfg(feature = "dev")]
    pub(super) fn held(&self) -> usize {
        let queued = self.queue.as_ref().map_or(0, |q| q.bytes()) + self.first.as_ref().map_or(0, |q| q.src.bytes + q.ids.bytes + q.at.bytes);
        let lists = self.asked.bytes + self.draws.at.bytes + self.sums.as_ref().map_or(0, |b| b.bytes) + queued;
        self.states.as_ref().map_or(0, |b| b.bytes) + self.kept.bytes + lists
    }

    /// Whether the head says how sure it is of its guesses.
    pub(super) fn says(&self) -> bool {
        self.sums.is_some()
    }

    /// The brief pass the head runs now, where it is one.
    pub(super) fn brief(&self) -> Option<Brief> {
        self.now.get()
    }

    /// The brief pass the head runs next, or that it runs whole ones again.
    pub(super) fn set_brief(&self, b: Option<Brief>) {
        self.now.set(b);
    }

    /// Where a brief pass's other rows end; None: every pass runs its rows whole.
    pub(super) fn last_keys(&self) -> Option<(usize, usize)> {
        self.last_keys
    }

    /// Whether the head's passes are queued behind the step to come.
    pub(super) fn is_behind(&self) -> bool {
        self.how == Following::Behind
    }

    /// Whether a draft model that reads the model's rings asks a place early (`Dyn::head_early`).
    pub(super) fn asks_early(&self) -> bool {
        self.early.get()
    }

    /// Whether the head's slots that not every row of a brief pass needs hold a step's rows alone (`Dyn::follow_room`).
    pub(super) fn is_brief(&self) -> bool {
        self.last_keys.is_some()
    }

    /// Whether a check asked for what is staged to be spoilt before the head's passes (`Dyn::head_noise`).
    #[cfg(feature = "dev")]
    pub(super) fn is_spoilt(&self) -> bool {
        self.noise.get().is_some()
    }

    /// What was staged for the model's step spoilt, where a check asked for it (`Dyn::head_noise`). The step has run.
    #[cfg(feature = "dev")]
    pub(super) fn spoil(&self, e: &Dyn) {
        if let Some(n) = self.noise.get() {
            self.noise.set(Some(n + e.spoil_staged()));
        }
    }

    /// Wait `i` (`waits`) begins now.
    pub(super) fn wait(&self, i: usize) {
        let (_, n, ns) = self.waits[i].get();
        self.waits[i].set((Some(std::time::Instant::now()), n, ns));
    }

    /// Wait `i` ends now, where it had begun.
    pub(super) fn waited(&self, i: usize) {
        if let (Some(t), n, ns) = self.waits[i].get() {
            self.waits[i].set((None, n + 1, ns + t.elapsed().as_nanos() as u64));
        }
    }

    /// Whether the rows moved for the LM head are moved in the slot the head reads (`states`).
    pub(super) fn reads_moved(&self) -> bool {
        self.states.is_some()
    }

    /// The states of a pass's `n` rows kept, before some are moved.
    ///
    /// # Safety
    /// The model's state slot holds the pass's rows (its layers are queued on the engine's stream).
    pub(super) unsafe fn keep_states(&self, e: &Dyn, n: usize) -> Result<()> {
        match &self.states {
            Some(b) => copy_d2d_async(b.ptr, e.big.slot(Slot::H), n * e.big.d.hidden * 2, e.dev.stream),
            None => Ok(()),
        }
    }
}

/// The parts of a head's pass over the rows `(row in the step's pass, slot, position)`, in the pass's order: a sequence's rows that follow one another as one run, except where the step ran them
/// as rows that decode (`single`), each a run of its own, which one launch then takes together.
pub(super) fn runs_of(rows: &[(usize, usize, usize)], single: impl Fn(usize) -> bool) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    for (i, &(row, slot, pos)) in rows.iter().enumerate() {
        match out.last_mut() {
            Some(r) if r.0 == slot && r.2 + r.3 == pos && !single(row) && !single(rows[i - 1].0) => r.3 += 1,
            _ => out.push((slot, i, pos, 1)),
        }
    }
    out
}

/// Whether a GPU of this code (`fold::gpu_code`) and so many processors queues all of the head's passes behind the step they follow by itself: a whole Hopper GPU, an H100 PCIe's 114 or more. (A server
/// of 1 to 16 users on a large GeForce card of the Ada generation gained nothing by it.)
pub(crate) fn behind_on(code: i64, sms: i64) -> bool {
    crate::fold::whole_hopper(code, sms)
}

/// Whether all of the head's passes are queued behind the step they follow, on the current GPU (`behind_on`). On the others, and with a development build's GLYD_ENGINE_HEAD_BEHIND=0, the first of them is,
/// where it can be, and each further one is queued once the guess before it was read (GLYD_ENGINE_HEAD_BEHIND=1: all of them on any GPU). `blocks`: of a drafter that guesses in blocks, whose passes follow each
/// step once it was read where they are not queued so, and with GLYD_ENGINE_BLOCK_BEHIND=0, which leaves the other heads' as they are.
pub(super) fn queues_behind(blocks: bool) -> Result<bool> {
    #[cfg(feature = "dev")]
    if BEHIND_ANYWHERE.with(std::cell::Cell::get) {
        return Ok(true);
    }
    if blocks && crate::tune!("GLYD_ENGINE_BLOCK_BEHIND").as_deref() == Some("0") {
        return Ok(false);
    }
    match crate::tune!("GLYD_ENGINE_HEAD_BEHIND") {
        Some(v) => Ok(v != "0"),
        None => Ok(behind_on(crate::fold::this_gpu()?, crate::fold::sm_count()?)),
    }
}

#[cfg(feature = "dev")]
thread_local! {
    /// The engines this thread loads queue all of the head's passes behind the steps on any GPU: for checks.
    pub(crate) static BEHIND_ANYWHERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Why no model's own draft head follows the sequences of a server started so, in words (`Dyn::head_follows` says the rest, of a model that is loaded): with exact replies (`exact`: `--exact-replies`), and where
/// a setting has the scheduler's steps run in more than one pass or its keys in no pools. A plan leaves the head out there: loaded beside such a server it would have the model refused, or serve one request at a time.
pub(crate) fn never_follows(exact: bool) -> Option<&'static str> {
    match () {
        _ if exact => Some("exact replies (--exact-replies) are not drafted"),
        _ if !rows::batch_prefill() => Some("prompts run one a pass (GLYD_ENGINE_BATCH_PREFILL=0)"),
        _ if !Dyn::one_step_asked() => Some("a step's prompts run in a pass of their own (GLYD_ENGINE_ONE_STEP=0)"),
        _ if !rows::paging_asked() => Some("the keys and values are not in pools (GLYD_ENGINE_PAGED=0)"),
        _ => None,
    }
}

/// Whether a head of the description `h` follows the sequences of a server of the model `big`, by what the two are: what the plan has room for by and the loaded engine takes it by
/// (`Dyn::head_follows`, which has the rest: how this engine was started). A block draft model's windows are its own, whose pools are groups of their own; its guesses ride in the steps of a model with
/// recurrent states as a head's do, by the rows held beside those or by a place for the states after each.
pub(crate) fn follows_in(big: &ModelDesc, h: &ModelDesc) -> bool {
    (super::block::rides(h) || head::by_rows(h) && in_one_pass(big, h)) && rows::pages_all(big) && rides(big)
}

/// Whether a pass of the head or draft model `h` takes rows of several sequences of the model `big`: every operation of it does, and its keys are in rings of the kinds the model has.
pub(super) fn in_one_pass(big: &ModelDesc, h: &ModelDesc) -> bool {
    let kind = |r: &super::Ring| (r.window, r.ratio.max(1));
    h.layers.iter().flatten().all(|op| (op_rides(op) || pools_ride(op)) && op.states().is_empty())
        && h.rings.iter().all(|r| big.rings.iter().any(|b| kind(b) == kind(r)))
}

impl Dyn {
    /// Whether the engine drafts with a head of the model's own that can follow the sequences of the scheduler's steps: one whose rows each go on from the state the model left at a token (its last
    /// normed state, or its streams: every row of a pass leaves both), with no state of a sequence's but its keys, in rings of the kinds the model has; the whole model on one GPU, its keys in pools,
    /// its steps one pass whose rows take guesses.
    /// Or a block draft model of its own checkpoint, whose context is what the model leaves at every row and whose blocks of several sequences are one pass (`block::rides`).
    /// So does a draft model that reads the model's rings and has none of its own (`head::reads_rings`), on a server of more than one sequence (`drafts_beside`): one alone it drafts in rounds of its own,
    /// of more guesses than ride in a step.
    /// Any other head or draft model, and one beside 12-bit pages (whose stored blocks a guess not kept cannot be taken from), drafts one sequence alone (`ModelStep::draft`).
    pub(crate) fn head_follows(&self) -> bool {
        let several = |x: &Draft| self.drafts_beside && head::reads_rings(&x.p.d) && rows::pages_all(&self.big.d) && rides(&self.big.d);
        self.draft.as_ref().is_some_and(|x| if x.head.is_some() { follows_in(&self.big.d, &x.p.d) } else { several(x) })
            && self.stage.first
            && self.stage.last
            && super::tp::comm().is_none()
            && Dyn::one_step_asked()
            && self.prompts_together()
            && !self.holds_12bit_pages()
            && rows::paging_asked()
    }

    /// The most guesses the head makes for a sequence after a step.
    pub(super) fn head_guesses_most(&self) -> usize {
        self.draft.as_ref().map_or(0, |x| x.k)
    }

    /// Whether the head's guesses for a sequence come in one pass, however many (`Dyn::follow_blocks`).
    pub(super) fn head_in_blocks(&self) -> bool {
        self.draft.as_ref().is_some_and(|x| super::block::front(&x.p.d).is_some())
    }

    /// Whether a block has the rows of the guesses asked of it and no more (`block::BlockRun::rows_for`), so that a pass for fewer guesses is a shorter one.
    pub(super) fn head_blocks_cut(&self) -> bool {
        self.kblock.as_ref().is_some_and(|b| b.is_cut())
    }

    /// The most guesses that ride in a step of `users` sequences: as many as its steps have rows for (`plan::guess_places`), and no more than the plan has places for (`take_guesses`; a development
    /// build's GLYD_ENGINE_GUESS_PLACES says how many) or the head makes.
    pub(crate) fn head_beside(&self, users: usize) -> usize {
        let planned = self.planned_guesses.map_or(usize::MAX, |p| p.0);
        let places = crate::tune!("GLYD_ENGINE_GUESS_PLACES").and_then(|v| v.parse().ok()).unwrap_or(planned);
        // (a block drafter makes all its guesses in one pass: as many each as the step has rows for)
        let each = if self.head_in_blocks() { self.head_guesses_most() } else { crate::plan::head_guesses() };
        places.min(crate::plan::guess_places(users, self.guess_rows_most(), each)).min((users * self.head_guesses_most()).max(crate::plan::COPY_GUESSES))
    }

    /// The head's room to follow the scheduler's `users` sequences: its logits and guesses for as many rows as the model's own, and the states of a pass's rows. Before the pools of keys and values take
    /// what is left.
    pub(super) fn follow_room(&mut self, users: usize) -> Result<()> {
        let rows = self.head_room();
        let blocks = self.head_in_blocks();
        let all = queues_behind(blocks)?;
        let queue = if all { self.queue_room(rows)? } else { None };
        let first = if blocks || queue.is_some() { None } else { self.first_room(rows)? };
        // (a development build says which way its guesses are made: a time measured is one or the other's)
        #[cfg(feature = "dev")]
        match (&queue, &first) {
            (Some(_), _) => eprintln!("HEAD_BEHIND: the draft head's passes are queued behind the steps"),
            (None, Some(_)) => eprintln!("HEAD_BEHIND: the draft head's first pass alone is queued behind the steps: {}", self.behind_not()),
            (None, None) => eprintln!("HEAD_BEHIND: the draft head's passes follow each step once it was read: {}", self.behind_not()),
        }
        #[cfg(feature = "dev")]
        if blocks {
            eprintln!(
                "HEAD_BLOCK: a block has {}",
                if self.head_blocks_cut() { "the rows of the guesses asked of it" } else { "all its rows, however many guesses are asked" }
            );
        }
        self.draft_workspace(rows)?;
        let short = if blocks || queue.is_some() { None } else { self.short_head()? };
        let Some(dr) = self.draft.as_mut() else { return err("room to follow several sequences for an engine without a draft head") };
        if dr.p.tok.bytes < 4 * rows {
            dr.p.logits = LogitRows::new(dr.p.d.vocab, rows)?;
            (dr.p.tok, dr.p.val) = (Buf::zeroed(4 * rows)?, Buf::zeroed(4 * rows)?);
        }
        if let Some(kb) = self.kblock.as_mut().filter(|_| blocks) {
            kb.grow(&dr.p.d, rows)?;
        }
        if head::reads_rings(&dr.p.d) {
            // (loaded for the one row a round of its own has: its activations for a row of every sequence, or of every row of a step it is queued behind)
            for (b, w) in dr.p.slots.iter_mut().zip(&dr.p.d.widths) {
                *b = Buf::zeroed((*w).max(1) * rows * 2)?;
            }
        }
        let keys = last_keys(&dr.p.d).filter(|_| !self.head_whole);
        if let Some(at) = keys {
            let (every, rows) = (every_rows_slots(&dr.p.d, at), dr.p.tok.bytes / 4);
            for (k, b) in dr.p.slots.iter_mut().enumerate().filter(|(k, _)| !every[*k]) {
                // (the chunk's rows given back before the few are made)
                *b = Buf::zeroed(2)?;
                *b = Buf::zeroed(dr.p.d.widths[k].max(1) * rows * 2)?;
            }
        }
        // (before the room there is given back: a pass's guesses, those queued behind a step a row of it each)
        self.drawn = None;
        self.drawn = super::drawn::Drawn::new(&dr.p.d, (dr.p.tok.bytes / 4, rows), dr.k, users)?;
        let (normed, w) = (head::state(&dr.p.d) == Slot::H, dr.p.d.width(Slot::Hid) * 2);
        let sums = says_chances(&dr.p.d).then(|| Buf::zeroed(8 * (dr.p.tok.bytes / 4))).transpose()?;
        self.follows = Some(Follows {
            sums,
            sure: Vec::new(),
            ran: Vec::new(),
            states: normed.then(|| Buf::new(self.chunk * w)).transpose()?,
            moved: false,
            later: Vec::new(),
            kept: Buf::new(self.chunk * w)?,
            lost: Default::default(),
            how: Following::Not,
            queue,
            first,
            read: None,
            draws: Draws { host: crate::dev::Pinned::new(DRAW * rows)?, at: Buf::zeroed(DRAW * rows)? },
            until: None,
            short,
            bare: !blocks && crate::tune!("GLYD_ENGINE_HEAD_BARE").as_deref() != Some("0"),
            last_keys: keys,
            now: Default::default(),
            astray: Default::default(),
            early: Default::default(),
            #[cfg(feature = "dev")]
            noise: Default::default(),
            saw: Default::default(),
            asked: Buf::zeroed(if blocks { 12 * super::block::pass_rows(&dr.p.d, rows) } else { 8 * rows })?,
            picks: KeptPicks::new(&dr.p.d, rows)?,
            waits: Default::default(),
        });
        Ok(())
    }

    /// The LM head's first rows for the guesses of one sequence (`Short`): of a head shared with the model whose blocks of 64 rows stand one after another, and whose logits nothing is done to.
    /// (`Short::part`; a development build's GLYD_ENGINE_HEAD_SHORT=N: the first Nth of them on any GPU and of any such head, 0 for all of them.)
    fn short_head(&self) -> Result<Option<Short>> {
        let streams = self.draft.as_ref().is_some_and(|x| matches!(x.p.d.first, super::Op::MtpIn { front: super::MtpFront::Streams { .. }, .. }));
        let part = crate::tune!("GLYD_ENGINE_HEAD_SHORT").and_then(|x| x.parse().ok()).unwrap_or_else(|| Short::part(self.gpu_code, self.dev.sms, streams));
        let Some(dr) = self.draft.as_ref().filter(|x| matches!(x.p.d.first, super::Op::MtpIn { .. }) && self.head_steps(&x.p).none()) else { return Ok(None) };
        let super::Mat::Packed(p) = &self.big.mats[self.big.d.lm] else { return Ok(None) };
        let whole = p.tp_rows == 0 && p.pack.rows as usize == dr.p.d.vocab && crate::skinny::SkinnyKern::takes(&p.pack);
        let Some(rows) = Short::rows_of(p.pack.rows as usize, part).filter(|_| whole && !self.even_sums()) else { return Ok(None) };
        let mat = super::Mat::Packed(crate::weights::PackBuf::view(crate::ffi::Pack { rows: rows as i64, ..p.pack })?);
        #[cfg(feature = "dev")]
        eprintln!("HEAD_SHORT: one sequence's guesses are chosen among the first {rows} of {} tokens", p.pack.rows);
        Ok(Some(Short { mat, turn: Turn { rows, out: Default::default(), on: Default::default() } }))
    }

    /// The rows of the LM head that the draft head's pass is chosen among now, where they are not all.
    pub(super) fn short_now(&self) -> Option<&Short> {
        self.follows.as_ref().and_then(|f| f.short.as_ref()).filter(|x| x.turn.on.get())
    }

    /// The products' workspace for passes of up to `rows` rows of a draft model that was loaded for the one row a round of its own has (`head::reads_rings`).
    fn draft_workspace(&mut self, rows: usize) -> Result<()> {
        let Some(dr) = self.draft.as_ref().filter(|x| head::reads_rings(&x.p.d)) else { return Ok(()) };
        let mut need = 0;
        for m in dr.p.mats.iter().filter_map(super::Mat::packed_opt) {
            for n in 1..=rows as i64 {
                need = need.max(self.lib.linear_workspace(m.pack.is_twelve(), m.pack.rows, m.pack.cols, n)?);
            }
        }
        if need > self.ws.bytes {
            self.dev.sync()?;
            self.ws = Buf::zeroed(need)?;
            // (a graph of one sequence's step was captured on the workspace before)
            if self.graph.take().is_some() {
                self.capture_graph()?;
            }
        }
        Ok(())
    }

    /// The room to queue the head's first pass behind a step of up to `rows` rows (`First`). None where the step's tokens are not read on the GPU: an embedding or a table read on the host, one the
    /// library gives no rows of by ids on the GPU, or kernels that make no such ids.
    fn first_room(&self, rows: usize) -> Result<Option<First>> {
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack) else { return Ok(None) };
        if self.reads_host_tables() || !self.kern.has_step_ids() || self.lora.is_some() || self.tok.as_ref().is_some_and(|b| b.bytes < 4 * rows) {
            return Ok(None);
        }
        let q = First { host: crate::dev::Pinned::new(8 * rows)?, src: Buf::zeroed(4 * rows)?, ids: Buf::zeroed(8 * rows)?, at: Buf::zeroed(4 * rows)? };
        // SAFETY: the embedding's pack; ids holds one id (0, a row of it), the slot a chunk's rows of the hidden width.
        let ok = unsafe { self.lib.rows(&e, q.ids.ptr, 1, self.big.slot(Slot::X), self.dev.stream) }.is_ok() && self.dev.sync().is_ok();
        Ok(ok.then_some(q))
    }

    /// A draft head's logits made anew with room for `rows` rows, and nothing else of it: what a room of the wrong size does is a check's.
    #[cfg(feature = "dev")]
    pub(crate) fn head_logits_for(&mut self, rows: usize) -> Result<()> {
        self.dev.sync()?;
        let Some(dr) = self.draft.as_mut() else { return err("a draft head's room for an engine without one") };
        dr.p.logits = LogitRows::new(dr.p.d.vocab, rows)?;
        Ok(())
    }

    /// Every pass of a head that is to follow a scheduler's sequences runs its rows whole (`head_whole`).
    #[cfg(feature = "dev")]
    pub(crate) fn head_reads_whole(&mut self) {
        self.head_whole = true;
    }

    /// The guesses after the first go on from other rows than their own from now on, or from their own again: the planted fault of the check that they are those of a sequence followed alone.
    #[cfg(feature = "dev")]
    pub(crate) fn head_astray(&self, on: bool) {
        if let Some(f) = &self.follows {
            f.astray.set(on);
        }
    }

    /// Of a draft head that multiplies several rows a token (`Dyn::lin_streams`): how many, and for each number of tokens up to `EXACT_ROWS` the most rows a launch of that product had in the passes so far.
    #[cfg(feature = "dev")]
    pub(crate) fn stream_launches(&self) -> Option<(usize, Vec<usize>)> {
        let d = &self.draft.as_ref()?.p.d;
        let several = matches!(d.first, super::Op::MtpIn { front: super::MtpFront::Streams { .. }, .. });
        several.then(|| (d.streams(), self.stream_most.get().iter().map(|&most| most as usize).collect()))
    }

    /// The rows the host staged for a step are written over with noise before each pass of the head from now on, or left again: the bytes written since this was called last.
    #[cfg(feature = "dev")]
    pub(crate) fn head_noise(&self, on: bool) -> usize {
        self.follows.as_ref().and_then(|f| f.noise.replace(on.then_some(0))).unwrap_or(0)
    }

    /// The states the first guesses of the sequences went on from since this was called last, in the order they were read; nothing the first time, from which on they are kept.
    #[cfg(feature = "dev")]
    pub(crate) fn head_saw(&self) -> Vec<Vec<u16>> {
        self.follows.as_ref().and_then(|f| f.saw.replace(Some(Vec::new()))).unwrap_or_default()
    }

    /// A draft model that reads the model's rings is asked for the token a place before the one it is to guess from now on, or for its own again: a planted fault of the same check.
    #[cfg(feature = "dev")]
    pub(crate) fn head_early(&self, on: bool) {
        if let Some(f) = &self.follows {
            f.early.set(on);
        }
    }

    /// The draft head's keys and values of the first `n` positions of the sequence in `slot`, a position after the other. `later`: only what a pass after them can still read, so of a layer with a
    /// window its last positions alone; the blocks of those before may be another sequence's by then.
    #[cfg(feature = "dev")]
    pub(crate) fn head_kv(&self, slot: usize, n: usize, later: bool) -> Result<Vec<Vec<u8>>> {
        use super::pages::BLOCK;
        let Some(dr) = &self.draft else { return err("the keys of a draft head of an engine without one") };
        self.dev.sync()?;
        let (first, mut out) = (self.big.d.rings.len(), vec![Vec::new(); n]);
        for (r, ring) in dr.p.d.rings.iter().enumerate() {
            // (a ring of pools has a row for each `ratio` positions, read with the last of them; one of keys alone has no values)
            let ratio = ring.ratio.max(1);
            let blocks = self.block_table(slot, first + r, (n / ratio).div_ceil(BLOCK))?;
            let (at, row) = (self.ring_off[first + r], ring.nk * ring.d * 2);
            let gone = |p: usize| later && ![0, usize::MAX].contains(&ring.window) && (p + 1) * ratio + ring.window <= n;
            for (p, out) in out.iter_mut().skip(ratio - 1).step_by(ratio).enumerate().filter(|x| !gone(x.0)) {
                let place = blocks[p / BLOCK] as usize * BLOCK + p % BLOCK;
                self.kc.read_onto(at.0 as usize + place * row, row, out)?;
                if ring.values {
                    self.vc.read_onto(at.1 as usize + place * row, row, out)?;
                }
            }
        }
        Ok(out)
    }

    /// The named blocks no sequence holds forgotten, and every byte of the pools zero: what a check finds in them after that was brought there.
    #[cfg(feature = "dev")]
    pub(crate) fn forget_pools(&mut self) -> Result<()> {
        self.dev.sync()?;
        if let Some(pg) = self.paged.as_mut() {
            (0..pg.pages.groups()).for_each(|g| drop(pg.pages.drop_idle(g)));
        }
        self.kc.zero()?;
        self.vc.zero()
    }

    /// Whether a head follows the scheduler's sequences: a step then makes the draws of its rows itself, those with guesses too (`Draws`).
    pub(super) fn follows_any(&self) -> bool {
        self.follows.is_some()
    }

    /// Whether the head's passes can be queued behind a step (`behind::Queue`).
    pub(super) fn follows_behind(&self) -> bool {
        self.follows.as_ref().is_some_and(|f| f.queue.is_some())
    }

    /// `ModelStep::follow_lost`.
    pub(super) fn rows_lost(&self) -> u64 {
        self.follows.as_ref().map_or(0, |f| f.lost.take())
    }

    /// `ModelStep::following`.
    pub(super) fn set_following(&mut self, how: Following) {
        if let Some(f) = &mut self.follows {
            f.how = if how == Following::Behind && f.first.is_none() && f.queue.as_ref().is_none_or(|q| !q.behind) { Following::Landed } else { how };
            if how != Following::Later {
                f.later.clear();
            }
            if matches!(how, Following::Not | Following::Later) {
                // (no step waits for the head, nor the head for it)
                f.waits.iter().for_each(|w| w.set((None, w.get().1, w.get().2)));
            }
        }
    }

    /// Whether the head reads the rows of the step to come as it lands: the step is then run to its end (`ModelStep::launch`).
    pub(super) fn follows_landed(&self) -> bool {
        self.follows.as_ref().is_some_and(|f| matches!(f.how, Following::Landed | Following::Behind))
    }

    /// The states of the pass just queued, `ran` its rows from row 0 on, kept for the head to read later where the scheduler asked for that (`Following::Later`: steps of a trial, which hold no
    /// prompt, for one that comes ends the trial before its first step). `moved`: the pass moved some rows for the LM head, and its states are read where they were kept before that (`Follows::states`).
    ///
    /// # Safety
    /// The model's state slot, or the kept one, holds the pass's rows (its work is queued on the engine's stream, and the next pass's is not).
    pub(super) unsafe fn keep_for_later(&mut self, ran: impl Iterator<Item = Run>, moved: bool) -> Result<()> {
        let Some((from, w)) = self.draft.as_ref().map(|dr| (self.big.slot(head::state(&dr.p.d)), dr.p.d.width(Slot::Hid) * 2)) else { return Ok(()) };
        let s = self.dev.stream;
        let Some(f) = self.follows.as_mut().filter(|f| f.how == Following::Later) else { return Ok(()) };
        let (at, mut n) = (f.later.iter().map(|r| r.3).sum::<usize>(), 0);
        for (slot, row, pos, rows) in ran {
            f.later.push((slot, at + row, pos, rows));
            n += rows;
        }
        if (at + n) * w > f.kept.bytes {
            return err(format!("{} rows for a draft head to read later, where {} are kept", at + n, f.kept.bytes / w));
        }
        // (rows that moved in a slot the head does not read are where they were for it)
        let from = f.states.as_ref().filter(|_| moved).map_or(from, |b| b.ptr);
        copy_d2d_async(f.kept.ptr + (at * w) as u64, from, n * w, s)
    }

    /// What the scheduler asked of the last pass's `rows` head rows queued after its head: what is put on them (`ModelStep::lay`), then the draws of them (`ModelStep::draw_rows`), each in the place of its
    /// row's largest logit's token. Whether there was any.
    pub(super) fn queue_draws(&mut self, rows: usize) -> Result<bool> {
        let told = self.drawn.as_mut().map_or(Vec::new(), |x| x.take_checks());
        let (mut draws, mut checks) = (Vec::new(), Vec::new());
        for (r, d) in std::mem::take(&mut self.row_draws).into_iter().take(rows).enumerate().filter_map(|(r, d)| Some((r, d?))) {
            checks.extend(told.get(r).copied().flatten().map(|c| crate::sampler::GuessCheck { draw: draws.len() as i32, ..c }));
            draws.push(crate::sampler::Draw { row: r as i32, ..d });
        }
        let laid: Vec<_> = std::mem::take(&mut self.row_laid).into_iter().take(rows).enumerate().filter_map(|(r, p)| Some((r, p?))).collect();
        // SAFETY: the pass's head is queued and holds `rows` rows; the step before this one, which laid the rows it had, was waited for.
        unsafe { self.lay_on(&laid, rows)? };
        if draws.is_empty() {
            return Ok(!laid.is_empty());
        }
        let Some(q) = self.follows.as_ref().map(|f| &f.draws) else { return err("draws asked of a step that makes none") };
        let bytes = DRAW * draws.len();
        if bytes > q.at.bytes {
            return err(format!("{} draws, where the head has {} rows", draws.len(), q.at.bytes / DRAW));
        }
        // SAFETY: the room holds the draws of the head's rows, last read by a copy that the step before waited for; the head's logits, val and tok hold the rows (`rows` of them, the pass's head's,
        // queued before this).
        unsafe {
            let host = q.host.ptr as *mut u8;
            std::ptr::copy_nonoverlapping(draws.as_ptr() as *const u8, host, bytes);
            crate::dev::copy_h2d_async(q.at.ptr, host as *const _, bytes, self.dev.stream)?;
            self.draw_checked((q.at.ptr, draws.len()), &checks, rows)?;
        }
        Ok(true)
    }

    /// The head's first pass queued behind the step that was (its `ran` rows, a token each that decodes, all sampled in order), where the scheduler asked for it: every row with the token the step
    /// left at it. Whether it was.
    pub(super) fn first_behind(&mut self, ran: &[Run]) -> Result<bool> {
        if !self.follows.as_ref().is_some_and(|f| f.how == Following::Behind && f.first.is_some()) || ran.is_empty() || ran.iter().any(|r| r.3 != 1) {
            return Ok(false);
        }
        let Some(dr) = self.draft.take() else { return Ok(false) };
        // SAFETY: the step's work is queued on the engine's stream: its rows are in the model's slots, their tokens in the head's.
        let r = unsafe { self.queue_first(&dr, ran) };
        self.draft = Some(dr);
        r.map(|()| true)
    }

    /// # Safety
    /// The model's slots and the head's tokens hold the rows of the step queued last, `ran`, in order from row 0.
    unsafe fn queue_first(&mut self, dr: &Draft, ran: &[Run]) -> Result<()> {
        let (n, s, w) = (ran.len(), self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        let (Some(q), Some(rt)) = (self.follows.as_ref().and_then(|f| f.first.as_ref()), self.paged.as_ref().and_then(|pg| pg.rows.as_ref())) else {
            return err("a draft head's pass queued behind a step with no room for it");
        };
        if 4 * n > q.src.bytes.min(dr.p.tok.bytes) || n > rt.rows {
            return err(format!("a draft head's pass of {n} rows behind a step, where its room holds {}", q.src.bytes.min(dr.p.tok.bytes) / 4));
        }
        let Some(e) = self.big.mats[self.big.d.embed].packed_opt().map(|p| p.pack) else { return err("the embedding is not packed") };
        copy_d2d_async(dr.p.slot(Slot::Hid), self.big.slot(head::state(&dr.p.d)), n * w, s)?;
        let host = q.host.ptr as *mut i32;
        (0..n).for_each(|i| *host.add(i) = -1 - i as i32);
        crate::dev::copy_h2d_async(q.src.ptr, host as *const _, 4 * n, s)?;
        self.kern.step_ids(s, q.src.ptr, self.big.tok.ptr, q.ids.ptr, self.tok.as_ref().map_or(0, |b| b.ptr), n)?;
        self.lib.rows(&e, q.ids.ptr, n as i64, self.big.slot(Slot::X), s)?;
        // (the positions and the slots of the step's rows are the pass's: the step's own metadata)
        let pp = rt.pos_at();
        let mut queries = pp;
        if head::reads_rings(&dr.p.d) {
            // (each row's query stands at the place of the token after it)
            let at = (q.host.ptr as *mut u8).add(q.src.bytes) as *mut i32;
            ran.iter().enumerate().for_each(|(i, r)| *at.add(i) = r.2 as i32 + 1);
            crate::dev::copy_h2d_async(q.at.ptr, at as *const _, 4 * n, s)?;
            queries = q.at.ptr;
        }
        self.parts = ran.iter().map(|&(slot, row0, start, rows)| self.part_of(slot, row0, rows, start)).collect::<Result<Vec<_>>>()?;
        self.lead.set(n);
        let r = self.row_tables(pp).and_then(|_| self.forward(&dr.p, n, (queries, pp), n));
        self.parts.clear();
        self.lead.set(0);
        r?;
        // (every row of the step guesses the token after the one it chose: the number of each is that of its own place)
        self.draw_guesses(
            dr,
            &ran.iter().enumerate().map(|(row, &(slot, _, pos, _))| Guess { slot, token: pos + 2, row, nth: None, many: 1 }).collect::<Vec<_>>(),
            0,
        )
    }

    /// A step's samples were read, and with them the guesses of the head's pass behind it (`queued`), `rows` of each: `tokens` those the step chose.
    pub(super) fn behind_read(&mut self, queued: bool, tokens: impl Iterator<Item = u32>, rows: usize) -> Result<()> {
        let guesses = match self.draft.as_ref().filter(|_| queued) {
            Some(dr) => self.said(dr, rows)?,
            None => Vec::new(),
        };
        if let Some(f) = &mut self.follows {
            f.read = queued.then(|| tokens.zip(guesses).collect());
            f.wait(0);
            f.wait(1);
        }
        Ok(())
    }

    /// Where the sums of the `rows` guesses of a draft head's pass from its `at`th on go (`Follows::sums`); 0: none are made.
    pub(super) fn sums_at(&self, at: usize, rows: usize) -> u64 {
        let sums = self.follows.as_ref().and_then(|f| f.sums.as_ref()).filter(|b| 8 * (at + rows) <= b.bytes);
        sums.map_or(0, |b| b.ptr + 8 * at as u64)
    }

    /// The first `n` guesses of the pass of the draft head `dr` that ran last, each with its chance.
    pub(super) fn said(&self, dr: &Draft, n: usize) -> Result<Vec<Said>> {
        let (mut tok, mut sums) = (vec![0i32; n], vec![f64::INFINITY; n]);
        dr.p.tok.read(0, &mut tok)?;
        if let Some(b) = self.follows.as_ref().and_then(|f| f.sums.as_ref()) {
            b.read(0, &mut sums)?;
        }
        Ok(tok.into_iter().zip(sums).map(|(t, s)| (t as u32, (1.0 / s) as f32)).collect())
    }

    /// A pass of the model ran `ran`'s rows; `moved`: it moved some to its end for the LM head. Nothing where no head follows. Each pass of a step that is not launched ahead comes by here, so its rows
    /// are kept here where the head reads them later.
    pub(super) fn pass_ran(&mut self, ran: Vec<Run>, moved: bool) -> Result<()> {
        // SAFETY: the pass's work is queued on the engine's stream, and no other's is since.
        unsafe { self.keep_for_later(ran.iter().copied(), moved)? };
        if let Some(f) = &mut self.follows {
            (f.ran, f.moved, f.read) = (ran, moved && f.reads_moved(), None);
            // (guesses nobody read belong to the step before)
            if let Some(q) = &mut f.queue {
                q.forget();
            }
        }
        Ok(())
    }

    /// `ModelStep::follow` with a draft head that follows (`head_follows`): `seqs` in the order of the last pass's rows.
    pub(super) fn follow_rows(&mut self, seqs: &[Followed]) -> Result<Vec<Vec<u32>>> {
        let said = self.follow_said(seqs)?;
        if let Some(f) = &mut self.follows {
            let known = f.sums.is_some();
            f.sure = said.iter().map(|g| g.iter().filter(|_| known).map(|x| x.1).collect()).collect();
        }
        Ok(said.into_iter().map(|g| g.into_iter().map(|x| x.0).collect()).collect())
    }

    /// The guesses of `follow_rows`, each with its chance.
    fn follow_said(&mut self, seqs: &[Followed]) -> Result<Vec<Vec<Said>>> {
        // (the passes queued behind the step waited for first, whoever is still there to take their guesses: what they write is done before anything is given back)
        if let Some(out) = self.behind_answer(seqs)? {
            if let Some(f) = &self.follows {
                f.wait(1);
            }
            return Ok(out);
        }
        if self.follows.is_none() || seqs.iter().all(|q| q.next.is_empty()) {
            return Ok(vec![Vec::new(); seqs.len()]);
        }
        // (room for the keys of the passes after the first: each writes at the place of the guess it reads. Where there is none a sequence has its first guess alone)
        let writes = self.draft.as_ref().is_some_and(|x| !head::reads_rings(&x.p.d));
        let mut want = Vec::with_capacity(seqs.len());
        // (a block drafter: the rows of a block, and those of them before the first guess)
        let block = self.draft.as_ref().and_then(|dr| super::block::front(&dr.p.d)).map(|f| (f.0, f.2));
        for q in seqs {
            if let Some((each, first)) = block {
                let (n, most) = (q.pos + q.next.len(), q.guesses.min(each.saturating_sub(first)));
                // (every row of a block writes its keys: a sequence with no room for them all has no guess)
                let room = most > 0 && !q.next.is_empty() && self.block_fits(q.slot as usize, n, each)?;
                want.push(if room { most } else { 0 });
                continue;
            }
            let (n, most) = (q.pos + q.next.len(), q.guesses.min(self.head_guesses_most()));
            let most = most.min(self.ctx.saturating_sub(n + 1));
            want.push(if writes && most > 1 && !ModelStep::grow(self, q.slot, n + most - 1)? { 1 } else { most });
        }
        let Some(dr) = self.draft.take() else { return err("a step followed by no draft head") };
        // SAFETY: the last pass's rows are in the model's slots (no pass ran since: the scheduler calls this as the step lands), and the head's passes hold at most a pass's rows.
        let r = unsafe { self.follow_passes(&dr, seqs, &want) };
        self.draft = Some(dr);
        if let Some(f) = &mut self.follows {
            f.later.clear();
            f.until = None;
            if let Some(x) = &f.short {
                x.turn.on.set(false);
            }
        }
        r
    }

    /// The head's passes after a step (`follow_rows`): the first over every row of `seqs`, then one a further guess, over the sequences that want it (`want`: the guesses of each). A block
    /// drafter's are of its blocks (`Dyn::follow_blocks`).
    ///
    /// # Safety
    /// The model's slots hold the last pass's rows.
    unsafe fn follow_passes(&mut self, dr: &Draft, seqs: &[Followed], want: &[usize]) -> Result<Vec<Vec<Said>>> {
        let (s, w) = (self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        let f = self.follows.as_ref().ok_or_else(|| Error("a step followed by a head with no room for it".into()))?;
        let at = |p: u64, row: usize| p + (row * w) as u64;
        // (the rows of the steps since the head read last, where it was to read them later; else the last step's)
        let later = !f.later.is_empty();
        let ran = if later { &f.later } else { &f.ran };
        // the step's rows whose next token is known, in the pass's order, and each sequence's last. A draft model with no keys of its own has no use for the others
        let one_place = head::reads_rings(&dr.p.d);
        let (mut rows, mut next, mut last) = (Vec::new(), Vec::new(), Vec::new());
        for (i, q) in seqs.iter().enumerate() {
            let slot = q.slot as usize;
            let of = match one_place {
                true if want[i] == 0 || q.next.is_empty() => continue,
                true => q.next.len() - 1,
                false => 0,
            };
            let own: Option<Vec<_>> = (q.pos + of..q.pos + q.next.len()).map(|p| row_of(ran, slot, p).map(|row| (row, slot, p))).collect();
            let Some(own) = own else {
                // (a row nobody kept: a fault of who was to keep it, and no reason to end the step for all its sequences. This one is left out and counted (`ModelStep::follow_lost`): it has no guess,
                // and later ones that read the hole in the head's keys are guesses all the same)
                f.lost.set(f.lost.get() + 1);
                continue;
            };
            rows.extend(own);
            next.extend_from_slice(&q.next[of..]);
            if want[i] > 0 && !q.next.is_empty() {
                last.push((i, rows.len() - 1));
            }
        }
        if rows.is_empty() {
            return Ok(vec![Vec::new(); seqs.len()]);
        }
        if !later && rows.windows(2).any(|r| r[0].0 >= r[1].0) {
            return err("a draft head's rows in another order than the step's");
        }
        // (the pass queued behind the step read these rows, with these tokens: its guesses are the first. A row whose token the host chose otherwise is read again, with all the others)
        let read = f.read.as_ref().filter(|r| !later && rows.iter().zip(&next).all(|(row, &t)| r.get(row.0).is_some_and(|x| x.0 == t)));
        let behind: Option<Vec<(usize, Said)>> = read.map(|r| last.iter().map(|&(_, l)| (rows[l].0, r[rows[l].0].1)).collect());
        let from = match (later, f.moved) {
            (true, _) => f.kept.ptr,
            (_, true) => f.states.as_ref().ok_or_else(|| Error("rows moved for a head that keeps none of them".into()))?.ptr,
            _ => self.big.slot(head::state(&dr.p.d)),
        };
        if super::block::front(&dr.p.d).is_some() {
            let asks: Vec<(usize, usize)> = last.iter().map(|&(i, _)| (i, want[i])).collect();
            return self.follow_blocks(dr, seqs, &asks, &rows, from);
        }
        let mut out: Vec<Vec<Said>> = vec![Vec::new(); seqs.len()];
        // (one sequence's guesses are chosen among the vocabulary's first tokens, while its own text has no others)
        let one = seqs.len() == 1 && !self.follows_behind();
        if let Some(x) = &f.short {
            x.turn.begin(one, if next.len() <= 1 + self.head_guesses_most() { &next } else { &[] });
        }
        // (a sequence's first guess is of the token behind those it has, made at row `j` of a pass's guesses)
        let first_of = |q: &Followed, row: usize| Guess { slot: q.slot as usize, token: q.pos + q.next.len() + 1, row, nth: Some(0), many: 1 };
        // (the guesses of the pass that ran last, the sequences that asked for them, and the rows of that pass they were made at)
        let (mut guessed, mut at_rows) = if let Some(b) = behind {
            if let Some(x) = &self.drawn {
                last.iter().zip(&b).for_each(|(&(i, _), g)| x.first_at(g.0, seqs[i].slot as usize));
            }
            (b.iter().map(|x| x.1).collect::<Vec<Said>>(), b.iter().map(|x| x.0).collect::<Vec<usize>>())
        } else {
            // (the rows not kept leave gaps: the runs between them copied one after another)
            let mut i = 0;
            while i < rows.len() {
                let n = (i..rows.len()).take_while(|&j| rows[j].0 == rows[i].0 + j - i).count();
                copy_d2d_async(at(dr.p.slot(Slot::Hid), i), at(from, rows[i].0), n * w, s)?;
                i += n;
            }
            if let Some(saw) = f.saw.borrow_mut().as_mut() {
                self.dev.sync()?;
                for &(_, row) in &last {
                    let mut state = vec![0u16; w / 2];
                    crate::dev::copy_d2h_async(state.as_mut_ptr() as *mut _, at(dr.p.slot(Slot::Hid), row), w, s)?;
                    self.dev.sync()?;
                    saw.push(state);
                }
            }
            let runs = runs_of(&rows, |row| !later && ran.iter().any(|r| r.1 == row && r.3 == 1));
            // (a pass all of whose rows are asked for a guess has none to end early)
            let (ask, brief): (Vec<usize>, bool) = (last.iter().map(|l| l.1).collect(), f.is_brief() && last.len() < rows.len());
            let astray = f.astray.get();
            let (slot, left) = head::left(&dr.p.d, rows.len(), &ask, brief);
            // (`astray`, a check's planted fault: a state that stays where it was made is looked for where the others go, and one that goes there where it was made; where the two are one, a
            // sequence goes on from the next one's)
            let wrong = || {
                let mut other = if left == ask { (rows.len() - ask.len()..rows.len()).collect() } else { ask.clone() };
                if other == left {
                    other.rotate_left(1);
                }
                other
            };
            let left = if astray { wrong() } else { left };
            self.launch_pass(dr, &runs, &next, ask.clone(), brief)?;
            // (the passes after it queued behind it, where they can be)
            if !ask.is_empty() && self.follows_behind() {
                let asked: Vec<(usize, usize, usize)> =
                    last.iter().map(|&(i, _)| (seqs[i].slot as usize, seqs[i].pos + seqs[i].next.len() - 1, want[i])).collect();
                let guesses = self.passes_after(dr, &asked, (slot, &left))?;
                if let Some(f) = &self.follows {
                    f.wait(1);
                }
                last.iter().zip(guesses).for_each(|(&(i, _), g)| out[i] = g);
                return Ok(out);
            }
            let guesses: Vec<Guess> = last.iter().enumerate().map(|(j, &(i, _))| first_of(&seqs[i], j)).collect();
            self.draw_guesses(dr, &guesses, 0)?;
            (self.head_said(dr, ask.len())?, left)
        };
        // (the slot is one for all passes; of the later ones every row is asked for)
        let left = head::left(&dr.p.d, 0, &[], false).0;
        let mut asked: Vec<usize> = last.iter().map(|l| l.0).collect();
        loop {
            asked.iter().zip(&guessed).for_each(|(&i, &t)| out[i].push(t));
            // (the sequences that want another, each going on from its row of the pass that ran)
            let halted =
                |i: usize| self.follows.as_ref().and_then(|f| f.until.as_ref()).is_some_and(|h| !h.goes_on(&out[i].iter().map(|x| x.1).collect::<Vec<f32>>()));
            let more: Vec<usize> = (0..asked.len()).filter(|&j| out[asked[j]].len() < want[asked[j]] && !(one && halted(asked[j]))).collect();
            if more.is_empty() {
                return Ok(out);
            }
            // (the head's first pass has made one guess a sequence, and every one after it one more)
            self.keep_picks_of(&more.iter().map(|&j| at_rows[j]).collect::<Vec<_>>(), out[asked[0]].len() == 1)?;
            for (to, &j) in more.iter().enumerate() {
                // (of a state left where the next pass reads it, a row stands behind its new place or in it)
                if (left, to) != (Slot::Hid, at_rows[j]) {
                    copy_d2d_async(at(dr.p.slot(Slot::Hid), to), at(dr.p.slot(left), at_rows[j]), w, s)?;
                }
            }
            asked = more.iter().map(|&j| asked[j]).collect();
            let n = asked.len();
            // (the guess before stands behind the last token kept; a draft model with no keys of its own is asked again at the last row kept)
            let further = |i: usize| if one_place { 0 } else { out[i].len() };
            let runs: Vec<Run> =
                asked.iter().enumerate().map(|(row, &i)| (seqs[i].slot as usize, row, seqs[i].pos + seqs[i].next.len() + further(i) - 1, 1)).collect();
            let tokens: Vec<u32> = asked.iter().map(|&i| out[i][out[i].len() - 1].0).collect();
            self.reads_kept(true);
            let ran = self.launch_pass(dr, &runs, &tokens, (0..n).collect(), false);
            self.reads_kept(false);
            ran?;
            let further = |g: Guess, made: usize| Guess { token: g.token + made, nth: Some(made), ..g };
            let guesses: Vec<Guess> = asked.iter().enumerate().map(|(j, &i)| further(first_of(&seqs[i], j), out[i].len())).collect();
            self.draw_guesses(dr, &guesses, 0)?;
            guessed = self.head_said(dr, n)?;
            at_rows = (0..n).collect();
        }
    }

    /// One pass of the head over `runs` (their states in its Hid, row 0 on), each row with the token after it (`next`), queued: the guesses of its rows `ask` are the head's tokens, in order. `brief`: of
    /// the others only their keys and values are made (`Brief`).
    ///
    /// # Safety
    /// The head's Hid holds the pass's rows (copies on the engine's stream queued before this).
    unsafe fn launch_pass(&mut self, dr: &Draft, runs: &[Run], next: &[u32], ask: Vec<usize>, brief: bool) -> Result<()> {
        let (n, asked) = (next.len(), ask.len());
        let room = dr.p.tok.bytes / 4;
        if n > self.chunk || asked > room {
            return err(format!("a draft head's pass of {n} rows and {asked} guesses, where a pass holds {} and its logits {room}", self.chunk));
        }
        let parts = runs.iter().map(|&(slot, row0, start, rows)| self.part_of(slot, row0, rows, start)).collect::<Result<Vec<_>>>()?;
        let pos: Vec<i32> = runs.iter().flat_map(|r| (r.2..r.2 + r.3).map(|p| p as i32)).collect();
        self.dev.sync()?;
        let Some(rt) = self.paged.as_ref().and_then(|pg| pg.rows.as_ref()) else {
            return err("a draft head that follows several sequences, whose keys are not in pools");
        };
        let lead = runs.iter().take_while(|r| r.3 == 1).count().min(rt.rows);
        // (the rows with a table: those that decode, and in a brief pass as many whole runs of the first as there are tables)
        let mut tabled = (lead, lead);
        for r in runs[lead..].iter().take_while(|_| brief) {
            if tabled.0 + r.3 > rt.rows {
                break;
            }
            tabled = (tabled.0 + r.3, tabled.1 + 1);
        }
        let slots: Vec<i32> = runs[..tabled.1].iter().flat_map(|r| std::iter::repeat_n(r.0 as i32, r.3)).collect();
        rt.write(&pos, &slots, &[])?;
        let pp = rt.pos_at();
        let mut queries = pp;
        if let Some(f) = &self.follows {
            f.waited(0);
            if head::reads_rings(&dr.p.d) {
                // (a row's query stands at the place of the token after the row whose keys it reads up to)
                let after = !f.early.get() as i32;
                f.asked.write(0, &pos.iter().map(|p| p + after).collect::<Vec<i32>>())?;
                queries = f.asked.ptr;
            }
            if let Some(at) = f.last_keys.filter(|_| brief) {
                if asked > rt.rows {
                    return err(format!("{asked} guesses asked of a draft head's pass, where {} rows have tables", rt.rows));
                }
                let of = |i: usize| runs.iter().find(|r| (r.1..r.1 + r.3).contains(&i)).map_or(0, |r| r.0 as i32);
                let meta: Vec<i32> = ask.iter().map(|&i| of(i)).chain(ask.iter().map(|&i| pos[i])).collect();
                f.asked.write(0, &meta)?;
                f.now.set(Some(Brief { at, tabled, asked: (f.asked.ptr, f.asked.ptr + 4 * asked as u64), pairs: None }));
            }
        }
        (self.parts, self.guess_rows) = (parts, ask);
        self.lead.set(tabled.0);
        let r = self.embed_head(&dr.p.d, next).and_then(|_| if tabled.0 > 0 { self.row_tables(pp) } else { Ok(()) });
        // (the tables are of every row whose keys are made through them; an attention before the head's last takes the rows that decode)
        self.lead.set(lead);
        let r = r.and_then(|_| self.forward(&dr.p, n, (queries, pp), asked));
        self.parts.clear();
        self.guess_rows.clear();
        self.lead.set(0);
        if let Some(f) = &self.follows {
            f.now.set(None);
        }
        r
    }

    /// The `asked` guesses of the head's pass queued last, once it has run.
    fn head_said(&self, dr: &Draft, asked: usize) -> Result<Vec<Said>> {
        self.dev.sync()?;
        let said = self.said(dr, asked)?;
        if let Some(f) = &self.follows {
            f.wait(1);
        }
        Ok(said)
    }

    /// What the guesses in the steps' rows take on this engine, in words, for its start: the head that follows its sequences, and the guessed rows held beside the states, or the places for the states
    /// after them, with their bytes.
    /// None where no guess rides in a step.
    pub fn guess_note(&self) -> Option<String> {
        let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
        let state: usize = self.states.iter().map(|b| b.bytes).sum();
        let places = match (state, self.places.len()) {
            (0, _) => None,
            _ if self.held.on() => {
                Some(format!("{} guesses a step held beside the sequences' states, {:.2} GiB in all", self.guessed_most(), gib(self.held.room())))
            }
            (_, n) => Some(format!("{n} places for the states after a guess, {:.3} GiB each, {:.2} GiB in all", gib(state), gib(state * n))),
        };
        let head = self.follows.as_ref().and(self.draft.as_ref()).map(|dr| {
            let (users, k) = (self.seqs.len(), self.head_guesses_most());
            // (a block draft model of its own checkpoint runs as a head does, and is none of the model's)
            let what = if dr.head.is_some() && super::block::front(&dr.p.d).is_none() { "the model's draft head" } else { "the draft model" };
            // (what a step has, not what it was planned to: past the rows that keep their own bits a model without experts guesses nothing)
            let rows = (users > 1).then(|| match ModelStep::draft_rows(self, users, false).saturating_sub(users) {
                0 => format!(", none in a step of all {users}"),
                n => format!(", {n} in all in a step of all {users}"),
            });
            format!("{what} follows {users} sequences, at most {k} guesses each{}, {:.2} GiB of weights", rows.unwrap_or_default(), gib(dr.p.bytes()))
        });
        match (head, places) {
            (Some(h), Some(p)) => Some(format!("{h}; {p}")),
            (Some(h), None) => Some(h),
            (None, p) => p.filter(|_| self.guessed_most() > 0),
        }
    }
}

/// The guesses a sequence that say "as many as pay" (`headusers --k auto`).
#[cfg(feature = "dev")]
const AUTO: usize = usize::MAX;
/// And none, the head reading every row all the same (`--k read`).
#[cfg(feature = "dev")]
const READ: usize = usize::MAX - 1;

/// What `headusers`'s command line asks for.
#[cfg(feature = "dev")]
struct Asked {
    /// Each load: the kind of its prompts and its users.
    loads: Vec<(String, usize)>,
    /// The guesses a sequence of each run with the head, and the most the head is loaded for.
    ks: Vec<usize>,
    deep: usize,
    tokens: usize,
    temperature: f32,
    rounds: usize,
}

#[cfg(feature = "dev")]
impl Asked {
    fn of(a: &crate::args::Args) -> Result<Asked> {
        let numbers = |flag: &str, text: &str| -> Result<Vec<usize>> {
            text.split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{flag} {x}: a number")))).collect()
        };
        let mut loads: Vec<(String, usize)> = Vec::new();
        for l in a.flag("loads").unwrap_or("chat:1,4,8,16").split(';') {
            let (kind, users) = l.split_once(':').ok_or_else(|| Error(format!("--loads {l}: KIND:USERS,...")))?;
            loads.extend(numbers("loads", users)?.into_iter().map(|n| (kind.trim().to_string(), n)));
        }
        let mut ks = Vec::new();
        for k in a.flag("k").unwrap_or("1,2,auto").split(',') {
            ks.extend(match k {
                "auto" => vec![AUTO],
                "read" => vec![READ],
                _ => numbers("k", k)?,
            });
        }
        let deep = ks.iter().copied().filter(|&k| k < READ).max().unwrap_or(3);
        Ok(Asked { loads, ks, deep, tokens: a.num("tokens", 128usize)?, temperature: a.num("temperature", 0.0f32)?, rounds: a.num("rounds", 2usize)? })
    }
}

/// `glyd-engine headusers DIR PROMPTS.json [--loads chat:1,4,8,16] [--k 1,2,auto] [--rounds 2] [--tokens 128] [--temperature 0] [--ctx 8192] [--chunk N] [--level L] [--prompts-first] [--score]`
/// (development): the tokens a second of the model in DIR through the scheduler for several users at once, by plain steps (its engine without the head) and with its draft head (or the draft model in its
/// `draft` directory, which one user alone has in rounds of its own, where no load has more), K guesses a sequence
/// (`auto`: as many as pay, at most the largest K beside it; `read`: none, though the head reads every row). Each engine is loaded alone, the two in turn, `rounds` times. A load is a kind of PROMPTS.json's (`headkeep`'s) and the numbers of users,
/// several of them with `;` between; each user has a prompt of the kind, the first ones again where there are fewer. The rate is of the time in which every user has its first token and none its last;
/// beside it the median first token, the guesses made and kept, the head's time, the GPU's waits for the host around it, and how many of the replies are the plain ones of the first round. Last, the
/// runs of each load side by side.
///
/// `--chunk`: the tokens of a prompt read in one step; where it is not given, those of the plan a server makes of the model, for the most users asked. The first line says which.
/// `--prompts-first`: no guess is made before every prompt is read, so that the runs are the same steps until then: a prompt's tokens beside rows that decode take other kernels than the rows alone,
/// and which rows stand beside which prompt turns on how many tokens were kept. `--score`: how many of the replies of the first round are the plain ones, the lead the plain model has where
/// each of the others parts, and the mean log-probability it gives a token of theirs and of the plain ones; and the same of the plain replies the same users have among more users, and with the users in
/// the other order, which says what parts them besides guesses.
#[cfg(feature = "dev")]
pub fn speed(a: &crate::args::Args) -> Result<()> {
    use crate::sampler::Params;
    let (dir, file) = (std::path::Path::new(a.need(1, "DIR")?), a.need(2, "PROMPTS.json")?);
    let Asked { loads, ks, deep, tokens, temperature: t, rounds } = Asked::of(a)?;
    let (first, score) = (a.has("prompts-first"), a.has("score"));
    let most = loads.iter().map(|l| l.1).max().unwrap_or(1);
    let (ctx, layout) = (a.num("ctx", 8192usize)?, a.layout()?);
    // (what is paid once a piece of a prompt weighs by the piece, so it is the one a server takes)
    let (chunk, whose) = match a.flag("chunk") {
        Some(_) => (a.num("chunk", 0usize)?, "as asked"),
        None => (served_chunk(dir, layout.unwrap_or(super::Layout::Tiered), most, ctx)?, "a server's plan"),
    };
    println!("prompts read in pieces of {chunk} tokens ({whose})");
    let o = super::Opts { ctx, chunk, part: 0, graph: true, device: 0, layout };
    let prompts = prompts_of(dir, file)?;
    for (kind, _) in &loads {
        let Some(of) = prompts.get(kind) else { return err(format!("{file}: no prompt of the kind {kind:?}")) };
        let long = of.iter().map(Vec::len).max().unwrap_or(0);
        println!("{kind}: prompts of {:?} tokens", of.iter().map(Vec::len).collect::<Vec<_>>());
        if long + tokens > o.ctx {
            return err(format!(
                "a prompt of {long} tokens and {tokens} more, where the context holds {}: --ctx {}",
                o.ctx,
                (long + tokens).next_multiple_of(1024)
            ));
        }
    }
    let of_user = |kind: &str, u: usize| -> &Vec<u32> { &prompts[kind][u % prompts[kind].len()] };
    // (`turned`: the users in the other order, their replies in the first)
    let run = |e: &mut Dyn, (kind, n): &(String, usize), k: usize, turned: bool| -> Result<Ran> {
        let Some((slots, step)) = crate::conv::Gen::as_step(e, most)? else { return err("no scheduler's step") };
        if slots < *n {
            return err(format!("{n} users at once, where the GPU holds {slots}"));
        }
        let mut s = crate::sched::Sched::new(step, slots).keeping(false);
        // (`read`: no request is drafted, and the head reads all their rows)
        s.heads_most((k != AUTO).then_some(if k == READ { 1 } else { k }));
        s.heads_by_place();
        s.heads_wait(first);
        let reply = |u: usize| crate::sched::Reply {
            params: Params { temperature: t, seed: 1 + u as u64, no_draft: k == READ, ..Params::default() },
            max_new: tokens,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        let mut users: Vec<usize> = (0..*n).collect();
        if turned {
            users.reverse();
        }
        let mut r = ran(&mut s, users.into_iter().map(|u| (of_user(kind, u).clone(), reply(u))).collect(), tokens)?;
        if turned {
            r.replies.reverse();
        }
        if k == AUTO {
            println!("     {}", s.heads_learnt(*n));
        }
        drop(s);
        if let Some(f) = &e.follows {
            r.waits = std::array::from_fn(|i| {
                let (_, n, ns) = f.waits[i].replace((None, 0, 0));
                ns as f64 / 1e6 / n.max(1) as f64
            });
        }
        Ok(r)
    };
    let named = |k: usize| match k {
        0 => "plain steps".to_string(),
        1 => "1 guess".to_string(),
        AUTO => "as many guesses as pay".to_string(),
        READ => "the head reads, no guess".to_string(),
        k => format!("{k} guesses"),
    };
    // (by load, then by the guesses: each round's rate, first token and share of guesses kept; and the first round's replies)
    let mut runs: std::collections::BTreeMap<(usize, usize), Vec<(f64, f64, f64)>> = std::collections::BTreeMap::new();
    let mut said: std::collections::BTreeMap<(usize, usize), Vec<Vec<u32>>> = std::collections::BTreeMap::new();
    let mut turned = vec![0; loads.len()];
    for round in 0..rounds {
        for head in [false, true] {
            let t0 = std::time::Instant::now();
            let mut e = super::head::load_of(dir, &o, head.then_some(deep))?;
            println!("round {round}, {}: loaded in {:.1} s", if head { "with the head" } else { "plain steps" }, t0.elapsed().as_secs_f64());
            for (i, l) in loads.iter().enumerate() {
                for &k in if head { &ks[..] } else { &[0] } {
                    // (GLYD_PROF=1: each run with its own profile under it)
                    if super::prof::on() {
                        super::prof::snapshot(true);
                    }
                    let r = run(&mut e, l, k, false)?;
                    let plain = said.entry((i, 0)).or_insert_with(|| r.replies.clone());
                    let same = r.replies.iter().zip(plain).filter(|(a, b)| a == b).count();
                    println!("{}, {} users, {}: {}; {same} of {} replies the plain ones", l.0, l.1, named(k), r.line(), l.1);
                    if tokens > PART && k != 0 && k != READ {
                        r.parts.iter().for_each(|p| println!("     {p}"));
                    }
                    if super::prof::on() {
                        print!("{}", super::prof::text(&super::prof::snapshot(true)));
                    }
                    runs.entry((i, k)).or_default().push((r.rate, r.first, r.drafts[2] as f64 / r.drafts[1].max(1) as f64));
                    said.entry((i, k)).or_insert(r.replies);
                }
                if score && round == 0 && !head {
                    let r = run(&mut e, l, 0, true)?;
                    turned[i] = r.replies.iter().zip(&said[&(i, 0)]).filter(|(a, b)| a == b).count();
                }
            }
            println!(
                "     guesses a step beside the states: {}, {}",
                e.guessed_most(),
                if e.held.on() { "their rows held" } else { "a place for the states after each" }
            );
        }
    }
    if score {
        let mut e = super::head::load_of(dir, &o, None)?;
        for (i, (kind, n)) in loads.iter().enumerate() {
            println!("{kind}, {n} users: {} of {n} plain replies written again with the users in the other order", turned[i]);
            let texts = |of: &[Vec<u32>]| -> Vec<(Vec<u32>, Vec<u32>)> { (0..*n).map(|u| (of_user(kind, u).clone(), of[u].clone())).collect() };
            let plain = texts(&said[&(i, 0)]);
            // (the plain replies of the same users among more, whose steps have more rows, held to the plain ones as those with guesses are)
            let among = loads
                .iter()
                .enumerate()
                .filter(|(_, l)| l.0 == *kind && l.1 > *n)
                .map(|(j, l)| (format!("plain steps among {} users", l.1), texts(&said[&(j, 0)])));
            let guessed = ks.iter().map(|&k| (named(k), texts(&said[&(i, k)])));
            for (name, other) in among.chain(guessed).collect::<Vec<_>>() {
                parted(&mut e, most, &format!("{kind}, {n} users, {name}"), &plain, &other)?;
            }
        }
    }
    for (i, l) in loads.iter().enumerate() {
        let of = |k: usize| &runs[&(i, k)];
        let mean = |r: &[(f64, f64, f64)]| r.iter().map(|x| x.0).sum::<f64>() / r.len() as f64;
        let each: Vec<String> = std::iter::once(&0)
            .chain(&ks)
            .map(|&k| {
                let r = of(k);
                let [rates, firsts] =
                    [|x: &(f64, f64, f64)| format!("{:.1}", x.0), |x: &(f64, f64, f64)| format!("{:.0}", x.1)].map(|f| r.iter().map(f).collect::<Vec<_>>());
                format!(
                    "{} {} tokens/s ({:.2} times), first token {} ms, {:.1}% kept",
                    named(k),
                    rates.join(" and "),
                    mean(r) / mean(of(0)),
                    firsts.join(" and "),
                    100.0 * r[0].2
                )
            })
            .collect();
        println!("RATE temperature {t}, {}, {} users: {}", l.0, l.1, each.join(" | "));
    }
    Ok(())
}

/// Says how many of the replies `other` (each prompt and its reply) part from those of `plain`, what the plain engine `e` gives a token of either on the mean, and the lead it has where each pair parts.
#[cfg(feature = "dev")]
fn parted(e: &mut Dyn, most: usize, name: &str, plain: &[(Vec<u32>, Vec<u32>)], other: &[(Vec<u32>, Vec<u32>)]) -> Result<()> {
    let apart: Vec<usize> = (0..plain.len()).filter(|&u| plain[u].1 != other[u].1).collect();
    let of = |t: &'_ [(Vec<u32>, Vec<u32>)]| -> Vec<(Vec<u32>, Vec<u32>)> { apart.iter().map(|&u| t[u].clone()).collect() };
    let (a, b) = (scored(e, most, &of(plain))?, scored(e, most, &of(other))?);
    let mean = |x: &[Vec<crate::sampler::Lp>]| x.iter().flatten().map(|l| l.logprob).sum::<f64>() / x.iter().map(Vec::len).sum::<usize>().max(1) as f64;
    // (where each pair parts: the token's place, and the plain model's lead of its likeliest token over the next there)
    let mut leads: Vec<(usize, f64)> = Vec::new();
    for (j, &u) in apart.iter().enumerate() {
        let at = plain[u].1.iter().zip(&other[u].1).take_while(|(x, y)| x == y).count();
        if let Some(x) = a[j].get(at) {
            leads.push((at, x.top.first().zip(x.top.get(1)).map_or(f64::NAN, |(p, q)| p.1 - q.1)));
        }
    }
    let said: Vec<String> = leads.iter().map(|(at, l)| format!("{l:.3} at {at}")).collect();
    println!(
        "{name}: {} of {} replies the plain ones; of those that part the plain model gives a token {:.4} on the mean, and one of the plain ones {:.4}; its lead where they part: {}",
        plain.len() - apart.len(),
        plain.len(),
        mean(&b),
        mean(&a),
        if said.is_empty() { "-".to_string() } else { said.join(", ") }
    );
    Ok(())
}

/// The prompts of `file` by their kinds, each as the model in `dir` is asked it.
#[cfg(feature = "dev")]
fn prompts_of(dir: &std::path::Path, file: &str) -> Result<std::collections::BTreeMap<String, Vec<Vec<u32>>>> {
    let bad = |e: String| Error(format!("{file}: {e}"));
    let asked: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| bad(e.to_string()))?).map_err(|e| bad(e.to_string()))?;
    let (tok, chat) = (crate::tok::Tok::load(dir)?, crate::chat::Chat::load(dir)?.ok_or_else(|| Error(format!("{}: no chat template", dir.display())))?);
    let mut prompts: std::collections::BTreeMap<String, Vec<Vec<u32>>> = std::collections::BTreeMap::new();
    for p in &asked {
        let (kind, text) = (p["kind"].as_str().unwrap_or("text").to_string(), p["text"].as_str().unwrap_or_default());
        let ids = tok.encode_with(&chat.render(&[crate::chat::Message::new("user", text)], true, p["thinking"].as_bool())?, false)?;
        prompts.entry(kind).or_default().push(ids);
    }
    Ok(prompts)
}

/// The replies of the model in `dir` to PROMPTS.json's prompts, `--loads` as `speed` takes them, by plain steps through the scheduler: each one's load and user, its prompt and its `tokens` tokens.
#[cfg(feature = "dev")]
#[allow(clippy::type_complexity)]
pub(super) fn plain_replies(a: &crate::args::Args, dir: &std::path::Path, o: &super::Opts, tokens: usize) -> Result<Vec<(String, Vec<u32>, Vec<u32>)>> {
    let (prompts, loads) = (prompts_of(dir, a.need(2, "PROMPTS.json")?)?, Asked::of(a)?.loads);
    let most = loads.iter().map(|l| l.1).max().unwrap_or(1);
    let mut e = super::head::load_of(dir, o, None)?;
    let mut out = Vec::new();
    for (kind, n) in &loads {
        let of = prompts.get(kind).ok_or_else(|| Error(format!("no prompt of the kind {kind:?}")))?;
        let Some((slots, step)) = crate::conv::Gen::as_step(&mut e, most)? else { return err("no scheduler's step") };
        let mut s = crate::sched::Sched::new(step, slots).keeping(false);
        let asks: Vec<(Vec<u32>, crate::sched::Reply)> = (0..*n)
            .map(|u| {
                let params = crate::sampler::Params { temperature: 0.0, ..Default::default() };
                let reply =
                    crate::sched::Reply { params, max_new: tokens, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
                (of[u % of.len()].clone(), reply)
            })
            .collect();
        let r = ran(&mut s, asks.clone(), tokens)?;
        out.extend(asks.into_iter().zip(r.replies).enumerate().map(|(u, ((p, _), r))| (format!("{kind}, {n} users, user {u}"), p, r)));
    }
    Ok(out)
}

/// What the plain engine `e` gives each token of the replies of `texts` (a prompt and its reply), with the two likeliest at its place: the texts read as prompts a token a step (`Params::prompt_logprobs`),
/// `most` at a time.
#[cfg(feature = "dev")]
fn scored(e: &mut Dyn, most: usize, texts: &[(Vec<u32>, Vec<u32>)]) -> Result<Vec<Vec<crate::sampler::Lp>>> {
    let Some((slots, step)) = crate::conv::Gen::as_step(e, most)? else { return err("no scheduler's step") };
    let mut s = crate::sched::Sched::new(step, slots).keeping(false);
    let mut out = Vec::new();
    for some in texts.chunks(slots) {
        let asks = some.iter().map(|(p, r)| {
            let params = crate::sampler::Params { temperature: 0.0, prompt_logprobs: Some(2), ..Default::default() };
            let reply = crate::sched::Reply { params, max_new: 1, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
            (p.iter().chain(r).copied().collect(), reply)
        });
        let r = ran(&mut s, asks.collect(), 1)?;
        for (lps, (_, reply)) in r.lps.into_iter().zip(some) {
            if lps.len() < reply.len() {
                return err(format!("{} log-probabilities of a text whose reply has {} tokens", lps.len(), reply.len()));
            }
            out.push(lps[lps.len() - reply.len()..].to_vec());
        }
    }
    Ok(out)
}

/// What `speed` reads of one run.
#[cfg(feature = "dev")]
struct Ran {
    replies: Vec<Vec<u32>>,
    /// The log-probabilities sent beside them, where they were asked for.
    lps: Vec<Vec<crate::sampler::Lp>>,
    /// Tokens a second while every user decodes (`common`), or of the whole run where there was no such time; and the time to a first token in ms, the median and the users' mean.
    rate: f64,
    common: bool,
    first: f64,
    mean: f64,
    drafts: [u64; 3],
    /// The head's passes and all rounds, in ms, and the rounds.
    follow: f64,
    all: f64,
    rounds: usize,
    /// The GPU's mean waits for the host around the head's passes (`Follows::waits`), in ms.
    waits: [f64; 2],
    /// The run in parts of `PART` tokens a user, from the round every user has a token (`parts_of`).
    parts: Vec<String>,
}

/// A part of a run (`Ran::parts`), in tokens a user.
#[cfg(feature = "dev")]
const PART: usize = 128;

/// What the rounds of a run did, in parts of `PART` tokens a user: `marks` the ends of its rounds from the one in which every user had a token, each the time in seconds, the tokens made by then, and
/// the guesses run and kept by then. Of each part its rounds, those that ran no guess, the guesses a user in the others, the share kept and the tokens a second: what the scheduler chose over time, and
/// what that made.
#[cfg(feature = "dev")]
fn parts_of(marks: &[(f64, usize, u64, u64)], users: usize) -> Vec<String> {
    let part = |m: &(f64, usize, u64, u64)| (m.1.saturating_sub(1) / users) / PART;
    let mut out = Vec::new();
    let mut from = 0;
    while from + 1 < marks.len() {
        let at = part(&marks[from + 1]);
        let to = (from + 1..marks.len()).take_while(|&i| part(&marks[i]) == at).last().unwrap_or(from + 1);
        let (a, b) = (marks[from], marks[to]);
        let rounds = to - from;
        let none = marks[from..=to].windows(2).filter(|w| w[0].2 == w[1].2).count();
        let (run, kept) = (b.2 - a.2, b.3 - a.3);
        out.push(format!(
            "tokens {} to {}: {rounds} rounds, {none} with no guess, {:.2} guesses a user in the others, {:.0}% kept, {:.1} tokens a second",
            at * PART + 1,
            (at + 1) * PART,
            run as f64 / ((rounds - none).max(1) * users) as f64,
            100.0 * kept as f64 / run.max(1) as f64,
            (b.1 - a.1) as f64 / (b.0 - a.0).max(1e-9)
        ));
        from = to;
    }
    out
}

#[cfg(feature = "dev")]
impl Ran {
    fn line(&self) -> String {
        let [_, made, kept] = self.drafts;
        let guesses = match made {
            0 => String::new(),
            _ => format!(
                ", {kept} of {made} guesses kept ({:.1}%), the head {:.2} ms of a round's {:.2}, the GPU waiting {:.2} ms before the head and {:.2} after",
                100.0 * kept as f64 / made as f64,
                self.follow / self.rounds.max(1) as f64,
                self.all / self.rounds.max(1) as f64,
                self.waits[0],
                self.waits[1]
            ),
        };
        let whole = if self.common { "" } else { " (of the whole run: no round had every user decoding)" };
        format!("{:.1} tokens a second{whole}, the first token in {:.0} ms (median; {:.0} the mean){guesses}", self.rate, self.first, self.mean)
    }
}

/// The tokens of a prompt that `serve` reads in one step, by the plan it makes of the model in `dir` at `layout`'s level on this machine, for `users` with `ctx` tokens each.
#[cfg(feature = "dev")]
fn served_chunk(dir: &std::path::Path, layout: super::Layout, users: usize, ctx: usize) -> Result<usize> {
    let model = format!("{}:{}", dir.display(), crate::levels::name_of(layout));
    let words = ["serve", &model, "--users", &users.to_string(), "--context", &ctx.to_string()].map(str::to_string);
    let f = crate::plan::planned(&crate::args::Args::from(words)).map_err(|r| Error(format!("the planner: {}", r.what)))?;
    if let Some(r) = f.refusal {
        return err(format!("the planner refuses {model} for {users} users of {ctx} tokens: {} (--chunk N names the piece)", r.what));
    }
    let chunk = f.plan.chosen.and_then(|c| c.load).map(|l| l.chunk).filter(|&c| c > 0);
    chunk.ok_or_else(|| Error(format!("the planner has no plan of the loader for {model} (--chunk N names the piece)")))
}

/// Every request of `asks` given to the scheduler at once and run to its end, `tokens` each.
#[cfg(feature = "dev")]
fn ran<B: ModelStep>(s: &mut crate::sched::Sched<B>, asks: Vec<(Vec<u32>, crate::sched::Reply)>, tokens: usize) -> Result<Ran> {
    use crate::sched::{Ev, Finish, Submit};
    let t0 = std::time::Instant::now();
    let (mut from, mut came) = (Vec::new(), Vec::new());
    for (prompt, reply) in asks {
        // (a user's first token is timed as it comes, not at the end of its round: the scheduler sends it before the head reads that round's rows)
        let ((out, sent), (on, rx)) = (std::sync::mpsc::channel(), std::sync::mpsc::channel());
        let at = std::sync::Arc::new(std::sync::OnceLock::new());
        let to = at.clone();
        std::thread::spawn(move || {
            for ev in sent {
                if matches!(ev, Ev::Token(_)) {
                    to.get_or_init(|| t0.elapsed().as_secs_f64() * 1e3);
                }
                if on.send(ev).is_err() {
                    return;
                }
            }
        });
        came.push(at);
        s.submit(Submit {
            prompt,
            reply,
            out,
            abort: Default::default(),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        from.push(rx);
    }
    let n = from.len();
    let (mut replies, mut lps) = (vec![Vec::new(); n], vec![Vec::new(); n]);
    // (the rounds in which every user has a token and none all of them: the time they begin and end, and the tokens there were. A thread of the scheduler's sends the tokens, so the last ones may come
    // after the last round: the time is that round's end)
    let (mut begun, mut ended, mut rounds, mut done) = (None, None, 0, vec![false; n]);
    let (mut now, mut marks) = (0.0, Vec::new());
    while !done.iter().all(|&d| d) {
        let last = s.idle();
        if !last {
            s.tick()?;
            rounds += 1;
            now = t0.elapsed().as_secs_f64();
        }
        for (u, rx) in from.iter().enumerate() {
            while !done[u] {
                let ev = match last {
                    true => rx.recv_timeout(std::time::Duration::from_secs(10)).map_err(|_| Error(format!("user {u}'s reply has no end")))?,
                    false => match rx.try_recv() {
                        Ok(ev) => ev,
                        Err(_) => break,
                    },
                };
                match ev {
                    Ev::Token(t) => replies[u].push(t),
                    Ev::End(Ok(Finish::Length)) => done[u] = true,
                    Ev::Lp(l) => lps[u].push(l),
                    Ev::Progress(_) => {}
                    Ev::End(f) => return err(format!("user {u}'s reply ended {f:?} after {} tokens", replies[u].len())),
                }
            }
        }
        let read: usize = replies.iter().map(Vec::len).sum();
        if ended.is_none() {
            if begun.is_none() && replies.iter().all(|r| !r.is_empty()) {
                begun = Some((now, read));
            }
            if replies.iter().any(|r| r.len() >= tokens) {
                ended = Some((now, read));
            }
        }
        if begun.is_some() && !last && ended.is_none_or(|e| e.0 == now) {
            marks.push((now, read, s.stats.drafts[1], s.stats.drafts[2]));
        }
    }
    let every: usize = replies.iter().map(Vec::len).sum();
    let common = begun.zip(ended).filter(|((a, x), (b, y))| b > a && y > x);
    let ((a, x), (b, y)) = common.unwrap_or(((0.0, 0), (now, every)));
    let mut first: Vec<f64> = came.iter().map(|at| at.get().copied().unwrap_or(now * 1e3)).collect();
    first.sort_by(f64::total_cmp);
    Ok(Ran {
        replies,
        lps,
        common: common.is_some(),
        rate: (y - x) as f64 / (b - a).max(1e-9),
        first: first[n / 2],
        mean: first.iter().sum::<f64>() / n as f64,
        drafts: s.stats.drafts,
        follow: s.stats.follow_ns as f64 / 1e6,
        all: now * 1e3,
        rounds,
        waits: [0.0; 2],
        parts: parts_of(&marks, n),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A large head's guesses are chosen among whole blocks of its first rows, a small one's among all; a token of the reply past them has the whole head for the steps after it, and so have several sequences.
    #[test]
    fn a_text_with_many_tokens_past_the_first_rows_has_the_whole_head() {
        assert_eq!((Short::rows_of(248_320, 4), Short::rows_of(248_320, 1), Short::rows_of(32_000, 4)), (Some(62_080), None, None));
        assert!(Short::rows_of(151_936, 5).is_some_and(|n| n % 64 == 0 && n * 5 >= 151_936));
        assert_eq!(
            [(89, 142, true), (89, 142, false), (89, 128, true), (4089, 142, true), (90, 114, true)].map(|(c, n, s)| Short::part(c, n, s)),
            [3, 0, 0, 0, 0]
        );
        let x = Turn { rows: 64, out: Default::default(), on: Default::default() };
        let on = |one: bool, next: &[u32]| {
            x.begin(one, next);
            x.on.get()
        };
        assert!(on(true, &[3, 63]) && !on(false, &[3]) && on(true, &[3, 64]), "one among many costs a guess");
        // (one token in twenty, as in most texts, and then half of them)
        assert!((0..200).all(|i| on(true, &[3, if i % 10 == 0 { 64 } else { 3 }])));
        (0..7).for_each(|_| x.begin(true, &[3, 64]));
        assert!(!on(true, &[3, 64]));
        let whole = (0..100).take_while(|_| !on(true, &[3, 5])).count();
        assert!((3..40).contains(&whole), "{whole}: and these rows again once the text is of them");
    }

    /// Of the rows kept for the head to read later, a sequence's are its own, also where its slot was another's in the steps before and that one ran the same positions.
    #[test]
    fn a_row_read_later_is_the_last_that_ran_in_its_slot() {
        let ran = [(2, 0, 100, 1), (1, 1, 7, 1), (2, 2, 99, 1), (1, 3, 8, 1), (2, 4, 100, 3)];
        let of = |slot, at: std::ops::Range<usize>| at.map(|p| row_of(&ran, slot, p)).collect::<Vec<_>>();
        assert_eq!(of(2, 98..104), [None, Some(2), Some(4), Some(5), Some(6), None]);
        assert_eq!(of(1, 7..9), [Some(1), Some(3)]);
        assert_eq!(row_of(&ran, 0, 100), None);
    }

    /// A speed run reads every reply to its end, one user's and several': the last tokens come from another thread than the scheduler's rounds. (The fake's rounds are over before
    /// their tokens are read, so its tokens a second say nothing.)
    #[cfg(feature = "dev")]
    #[test]
    fn a_speed_run_reads_every_reply_to_its_end() {
        for users in [1, 4] {
            for _ in 0..50 {
                let mut s = crate::sched::Sched::new(crate::sched::tests::SlotFake::new(users, 256, 16), users);
                let reply = |_| crate::sched::Reply {
                    params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
                    max_new: 24,
                    ignore_eos: true,
                    logprobs: None,
                    stop_ids: Vec::new(),
                    progress: false,
                    adapter: 0,
                };
                let r = ran(&mut s, (0..users).map(|u| (vec![5 + u as u32; 9 + u], reply(u))).collect(), 24).unwrap();
                assert!(
                    r.replies.iter().all(|x| x.len() == 24) && r.rate >= 0.0 && r.first > 0.0 && r.rounds >= 24,
                    "{users} users: {} tokens a second",
                    r.rate
                );
            }
        }
    }

    /// A run's parts: the rounds of each `PART` tokens a user, with the choice and what it made. Two users: 64 rounds of no guess and one token each, then 32 of three guesses, all kept.
    #[cfg(feature = "dev")]
    #[test]
    fn a_speed_runs_parts_say_what_was_chosen_over_time() {
        let mut marks = vec![(0.0, 2, 0, 0)];
        for i in 1..=128u64 {
            marks.push((i as f64 * 0.01, 2 + 2 * i as usize, 0, 0));
        }
        let (at, made) = (1.28, 258);
        for i in 1..=32u64 {
            marks.push((at + i as f64 * 0.02, made + 8 * i as usize, 6 * i, 6 * i));
        }
        let parts = parts_of(&marks, 2);
        assert_eq!(parts.len(), 3, "{parts:?}");
        assert_eq!(parts[0], "tokens 1 to 128: 127 rounds, 127 with no guess, 0.00 guesses a user in the others, 0% kept, 200.0 tokens a second");
        assert!(parts[1].starts_with("tokens 129 to 256: 32 rounds, 1 with no guess, 3.00 guesses a user in the others, 100% kept,"), "{parts:?}");
        assert!(parts_of(&marks[..1], 2).is_empty() && parts_of(&[], 1).is_empty());
    }

    /// A first token is timed as it comes: the time the head takes after it, in the same round, is not in it.
    #[cfg(feature = "dev")]
    #[test]
    fn a_speed_runs_first_token_does_not_wait_for_the_head() {
        let mut f = crate::sched::tests::SlotFake::new(1, 256, 16);
        (f.head, f.one_step, f.rides) = (1, true, 4);
        f.follow_takes = std::time::Duration::from_millis(400);
        let mut s = crate::sched::Sched::new(f, 1);
        s.heads_most(Some(1));
        let reply = crate::sched::Reply {
            params: crate::sampler::Params { temperature: 0.0, ..Default::default() },
            max_new: 2,
            ignore_eos: true,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        };
        let r = ran(&mut s, vec![(vec![5; 9], reply)], 2).unwrap();
        assert!(r.follow >= 400.0 && r.first < 400.0, "{} ms, the head {} ms", r.first, r.follow);
    }

    /// `headusers` reads its command line as its documentation writes it: each option takes the word after it, each is one that commands read, and what is not said is the documented default.
    #[cfg(feature = "dev")]
    #[test]
    fn a_speed_run_reads_its_command_line_as_documented() {
        let asked = |words: &[&str]| {
            let a = crate::args::Args::from(["headusers", "DIR", "PROMPTS.json"].iter().chain(words).map(|w| w.to_string()));
            assert!(a.unknown().is_none() && a.pos.len() == 3, "{words:?}: {:?}", a.pos);
            Asked::of(&a)
        };
        let x = asked(&["--loads", "chat:1,4;long documents:8", "--k", "1,auto", "--rounds", "3", "--tokens", "64", "--temperature", "0.7", "--ctx", "4096"])
            .unwrap();
        assert_eq!(x.loads, [("chat".to_string(), 1), ("chat".into(), 4), ("long documents".into(), 8)]);
        assert_eq!((x.ks, x.deep, x.tokens, x.temperature, x.rounds), (vec![1, AUTO], 1, 64, 0.7, 3));
        assert!(asked(&["--prompts-first", "--score", "--k", "3"]).is_ok_and(|x| x.ks == [3]));
        let x = asked(&[]).unwrap();
        assert_eq!(x.loads.iter().map(|l| l.1).collect::<Vec<_>>(), [1, 4, 8, 16]);
        assert_eq!((x.ks, x.deep, x.tokens, x.temperature, x.rounds), (vec![1, 2, AUTO], 2, 128, 0.0, 2));
        assert!(asked(&["--loads", "chat"]).is_err() && asked(&["--k", "two"]).is_err());
    }

    /// The rows a step ran as rows that decode are each a run of the head's pass; a prompt's chunk is one, less the row whose next token is not known; a row not kept is no run's.
    #[test]
    fn a_followed_steps_rows_are_the_runs_the_step_had() {
        // (slot 3's row and its two guesses, of which the first was kept; slot 0's row; a chunk of slot 5's)
        let ran = [(3usize, 0usize, 10usize, 1usize), (3, 1, 11, 1), (3, 2, 12, 1), (0, 3, 40, 1), (5, 4, 100, 6)];
        let single = |row: usize| ran.iter().any(|r| r.1 == row && r.3 == 1);
        let rows: Vec<(usize, usize, usize)> = [(0, 3, 10), (1, 3, 11), (3, 0, 40)].into_iter().chain((0..5).map(|i| (4 + i, 5, 100 + i))).collect();
        assert_eq!(runs_of(&rows, single), [(3, 0, 10, 1), (3, 1, 11, 1), (0, 2, 40, 1), (5, 3, 100, 5)]);
        assert!(runs_of(&[], single).is_empty());
    }

    /// The rows a head reads are moved only where they are not the pass's last in order.
    #[test]
    fn rows_already_at_the_passs_end_are_not_moved() {
        assert!(!super::super::moves(&[], 7) && !super::super::moves(&[0, 1, 2], 3) && !super::super::moves(&[5, 6], 7));
        assert!(super::super::moves(&[0, 1], 7) && super::super::moves(&[0, 6], 7));
    }
}
