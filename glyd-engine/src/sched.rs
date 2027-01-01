//! Several sequences at once on the paged cache: sequences wait, take pages (a prompt that begins as a finished one did finds its pages in the cache), run their prompt a chunk at a time, and decode together, one
//! step for all of them. Where the pages run out, the newest sequence gives its pages back and goes to the head of the queue with what it has made; it is run again from its tokens (recomputed) and its stream goes on.
//! Served by priority (vLLM's `--scheduling-policy priority`, `ops::Admission::priority`), the queue is in the order of the requests' `priority` (the lower first), then
//! of their arrival, and the one that gives its pages back is the least preferred running sequence (the newest among equals), which goes back to its place in that order.
//! A slot step that can swap (`ModelStep::swap_out`, the description executor's) copies such a sequence's blocks and recurrent states to the host instead, where that costs less than its recompute
//! (`Sched::swap_pays`), and copies them back when there is room again: it goes on from where it was, with the same cache bit for bit (R4d, docs/design/runtime.md section 5, "Preemption").
//!
//! The cache's extra memory is shared and finite. After every step the backend says which blocks the step could not store exactly (they are named lost) and which it kept in the scarce second extra memory (heavy). A sequence
//! that holds a lost block has the step's output taken back, never used or sent: it gives its pages back and waits until the sequences that were running with it have finished, then runs again from its tokens; one that is lost
//! alone twice, or six times, ends with an error in words. Lost and heavy blocks are never kept in the prefix cache.
//!
//! The scheduler is the same for every model: it drives a `ModelStep` (docs/design/runtime.md, section 2). A step keeps its cache one of two ways: pages shared by every sequence (with the prefix cache and
//! preemption above: the scheduler's own tests' steps, since the earlier dense engine went onto the executor), or a room of the whole context for each of a few sequences (`ModelStep::slots`: the description executor, `src/dynamic`), where a sequence holds one slot from
//! its admission to its end, nothing is shared and nothing is preempted for room.

use crate::ffi::{Error, Kind, Result};
use crate::kv::{block_hash_at, block_names, block_root, shown_apart, Lost, Pager, Shown, ALONE_MESSAGE, PAGE};
use crate::runtime::context::Context;
use crate::sampler::{logprobs_of, Lp, Sampler};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::Sender;
use std::sync::Arc;

/// The decode steps counted by their rows (`Stats::by_rows`: 0 to 7, and 8 or more in the last): a figure's buckets, not a bound on the rows a step takes
/// (the users a scheduler runs at once are its caller's, the plan's: at most `MAX_USERS`).
pub const ROWS_COUNTED: usize = 8;

/// The most rows of a product the library's own route takes whatever the GPU (`decoded_way`: past it a product may take the decoded matrix's way): prompt chunks of at most this many
/// tokens each are run together in one pass, as many as a pass holds (such a pass is the weights read once; a longer chunk joins others by `PROMPTS_TOGETHER`).
pub const FUSED_ROWS: usize = 64;

/// The most prompt tokens a pass has in all for a chunk of more than `FUSED_ROWS` tokens to share it with other prompts' (`ModelStep::prefill_shared`): prompts that wait
/// together are read in passes of up to this many tokens, the oldest first, and not one pass each. What bounds it is time, not room (a pass holds a chunk's tokens whoever they
/// are of): the oldest prompt's first token and the rows that decode beside it wait for the whole pass, and past a few hundred rows a pass costs its rows (it is compute-bound),
/// so one pass of everything gives every prompt the last one's time. benchmarks/gpu/rtx4080s-prompts-together-2026-12-05 has the measurement that set it.
pub const PROMPTS_TOGETHER: usize = 512;

/// What a request is sent when its sequence runs: each token as it is chosen, and last how the sequence ended. Where the request asks for log-probabilities, an `Lp` of a token comes before the token
/// (the end-of-sequence token's, which is no token of the reply, before the end).
pub enum Ev {
    Token(u32),
    Lp(Lp),
    /// How far the prompt has been read, where the reply asks (`Reply::progress`): after each of its chunks, and as the sequence is let in where the cache holds
    /// some of it. Never after the reply's first token.
    Progress(Progress),
    End(std::result::Result<Finish, crate::ffi::Error>),
}

/// How far a sequence's prompt has been read (`Ev::Progress`): its tokens whose keys and values are in the cache, of the prompt's `total`, and `cached` of them found
/// in the cache as the sequence was let in (no pass of its own ran them: they count as done at once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub cached: usize,
}

/// A sequence to run: its prompt, what the reply is asked to be, where its tokens go, and a flag that ends it (the request has all it wants, or has gone).
pub struct Submit {
    pub prompt: Vec<u32>,
    pub reply: Reply,
    pub out: Sender<Ev>,
    pub abort: Arc<AtomicBool>,
    /// Counts the times the sequence is sent back to wait and run again (for room, or for a block the cache lost); the caller may read it.
    pub resumed: Arc<AtomicU32>,
    /// The prompt tokens found in the cache when the sequence was first let in (a kept sequence's, or pages of an earlier prompt), which were not run again: set before
    /// the sequence's first event; the caller may read it (a request's usage).
    pub cached: Arc<AtomicU32>,
    /// A request with a cache marker (`pin`): the prompt tokens it left findable in the cache that it did not find there (Anthropic's `cache_creation_input_tokens`), set
    /// once its prompt has run; 0 for any other request, and on a step that does not find blocks by name.
    pub created: Arc<AtomicU32>,
    /// The request's cache scope (its `cache_salt`'s digest; 0: none): it finds in the cache only what requests of its scope left, and what it leaves is found by them alone.
    /// A server several callers share gives each its own, so that no caller learns from what is found, or how soon its first token comes, how another's prompt begins.
    pub scope: u64,
    /// Seconds what this request leaves in a slot is held before other kept sequences when a slot or room is wanted (Anthropic's `cache_control`: 300, or 3,600 with
    /// `ttl: "1h"`; 0: no longer than any other). A preference among kept sequences, never a refusal: a request that needs the slot has it.
    pub pin: u32,
    /// The request's priority (vLLM's `priority`: the lower number is served first; 0 where it names none). Read where the operator serves by priority
    /// (`ops::Admission::priority`): the waiting sequences in its order, then their arrival's, and the least preferred running sequence the one sent back for room.
    pub priority: i32,
    /// The request's API key as the scheduler tells keys apart (`ops::key_id`; 0: none): where the operator gives rules of the keys (`ops::Admission::keys`),
    /// each priority's turns are shared among the keys, and the metrics label its sequences by its key's rule.
    pub key: u64,
    /// The prompt's images in order (their places in it their tokens), for an engine that reads images (src/vision.rs); none for the rest.
    pub images: Vec<Arc<crate::vision::Image>>,
}

/// One sequence's prompt chunk in a batch of them: `tokens` at positions `start` on, into `pages` (a slot step: `[slot]`); where `last`, the token after the chunk is wanted.
pub struct PrefillJob<'a> {
    pub pages: &'a [i32],
    pub start: usize,
    pub tokens: &'a [u32],
    pub last: bool,
}

/// One sequence's row of a decode step: the token whose keys and values are written at `pos` (the sequence's next position) and the pages of the sequence (at least pos / 16 + 1; a slot step: `[slot]`).
pub struct Row<'a> {
    pub token: u32,
    pub pos: usize,
    pub pages: &'a [i32],
    /// Some(r): the token is the one the step launched before this one chooses in its head row r (its largest logit), which the host does not have yet: the step
    /// reads it on the GPU (`ModelStep::launch`, a step that `overlaps`), and `token` is not used.
    pub after: Option<usize>,
    /// Tokens guessed to follow the row's (`ModelStep::rides`): each a row of its own at the next position of the sequence, in the same pass, whose sample comes
    /// after this row's among the step's. Empty: the row's token alone.
    pub drafts: &'a [u32],
}

impl<'a> Row<'a> {
    /// A row whose token the host has.
    pub fn new(token: u32, pos: usize, pages: &'a [i32]) -> Row<'a> {
        Row { token, pos, pages, after: None, drafts: &[] }
    }

    /// A row whose token the step launched before this one chooses in its head row `r` (`after`).
    pub fn after(r: usize, pos: usize, pages: &'a [i32]) -> Row<'a> {
        Row { token: 0, pos, pages, after: Some(r), drafts: &[] }
    }

    /// The rows of the pass it takes, each with a sample: its token's and its drafts'.
    pub fn heads(&self) -> usize {
        1 + self.drafts.len()
    }

    /// The tokens it writes, in the order of their positions.
    pub fn tokens(&self) -> impl Iterator<Item = u32> + '_ {
        std::iter::once(self.token).chain(self.drafts.iter().copied())
    }
}

/// A sequence's rows of a step that landed, for a draft head that follows it (`ModelStep::follow`).
pub struct Followed<'a> {
    pub slot: i32,
    /// The position of the first of them.
    pub pos: usize,
    /// The token after each, in order: as many rows as there are of these (a row whose next token no one has yet is left out, as is a drafted row that was not kept).
    pub next: &'a [u32],
    /// The tokens to guess after the last of `next`, at most.
    pub guesses: usize,
}

/// What a draft head does with the rows of a step (`ModelStep::following`), told before the step is launched.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Following {
    /// Nothing: a step as an engine without the head runs it. Rows kept before it are read no more.
    #[default]
    Not,
    /// Nothing yet: as such a step, and what the head reads of its rows is kept for the next `follow`, which reads those of every step since.
    Later,
    /// `follow` reads them once the step has landed.
    Landed,
    /// The head's first pass is queued behind the step, before its tokens are read: the step chooses every one of them itself (a largest logit, `draw_rows`); then as `Landed`.
    Behind,
}

/// The samples of a step: each decode row's (its token's, then its drafts': `Row::drafts`), then each prompt chunk's that is `last` (None for the others).
pub type Samples = (Vec<Sample>, Vec<Option<Sample>>);

/// A step `ModelStep::launch` queued: its samples where it ran to its end at its launch, else the step's own note of where they will be (`finish` reads them).
pub struct Launched {
    pub done: Option<Samples>,
    pub tag: usize,
}

/// A sampled token with its logit and, where asked, its logprob.
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub token: u32,
    pub logit: f32,
    pub logprob: Option<f32>,
}

/// A prompt's chunk read for its log-probabilities (`ModelStep::score`): the sample after it where it is the prompt's last, its rows' log-probabilities, and the
/// rows' logits where they were asked for.
pub struct Scored {
    pub sample: Option<Sample>,
    pub lps: Vec<Lp>,
    pub rows: Vec<Vec<f32>>,
    /// The part of the pass's time that the head took on its rows, which a plain prompt's pass has not (`Sched::score_part`).
    pub head: std::time::Duration,
}

/// What a reply is asked to be: sampling, length, and whether the end-of-sequence token ends it.
#[derive(Clone, Debug, Default)]
pub struct Reply {
    pub params: crate::sampler::Params,
    pub max_new: usize,
    pub ignore_eos: bool,
    /// Log-probabilities asked for: the number of likeliest tokens with each (0: the chosen token's alone).
    pub logprobs: Option<usize>,
    /// Tokens besides the end-of-sequence tokens that end the reply (vLLM's `stop_token_ids`); not part of its text.
    pub stop_ids: Vec<u32>,
    /// Progress events asked for while the prompt is read (`Ev::Progress`; llama.cpp's `return_progress`).
    pub progress: bool,
    /// The LoRA adapter the reply runs with (src/lora.rs): 0 the base model, k the server's k-th adapter (`lora::Set::select`, by the request's `model`).
    /// Its sequence's cache scope is the adapter's too: what one adapter's sequences leave in the cache is found by that adapter's alone.
    pub adapter: u32,
}

/// A reply's thinking as the scheduler follows it: the tokens of the mark that opens it and of the mark that closes it (the family's own: `tools::Row::reasoning`),
/// whether the prompt ends inside it, and the most tokens it may be. Past `budget` tokens of thinking the closing mark's tokens stand for the steps' samples, one a
/// step, and the reply goes on from there to its answer (llama.cpp's `--reasoning-budget`, vLLM's `thinking_token_budget`); a budget of 0 closes a thinking the
/// moment it is open. With no budget nothing is put in the reply: its thinking is counted alone. `count` is that count, for the request's usage: every token from
/// the opening mark (where the reply wrote it) to the closing mark.
#[derive(Clone, Debug, Default)]
pub struct Thinking {
    pub open: Vec<u32>,
    pub close: Vec<u32>,
    pub inside: bool,
    pub budget: Option<usize>,
    pub count: Arc<AtomicU32>,
    /// Tokens put in before the closing mark where the budget ends the thinking (llama.cpp's `--reasoning-budget-message`): none, the mark alone.
    pub message: Vec<u32>,
    /// Tokens put in after the closing mark, however the thinking closed, one a step in the place of the steps' samples: what the family writes between its thinking
    /// and its answer, where the answer is held to a grammar that waits for them (Kimi-K3's response opening, Muse's message to the user: `sampler::Gate`). None
    /// for a reply that is not held: the model writes what follows its thinking itself.
    pub after: Vec<u32>,
}

/// Where a sequence is in its thinking (`Thinking`), token by token.
pub(crate) struct Think {
    spec: Thinking,
    inside: bool,
    /// The thinking has closed: the rest of the reply is its answer, and nothing more is followed.
    over: bool,
    /// The tokens of thinking so far, the marks not among them.
    thought: usize,
    /// The reply's last tokens, as many as the longer mark has.
    tail: Vec<u32>,
    /// The closing mark's tokens still to be put in the reply, once the budget is spent.
    closing: VecDeque<u32>,
    forcing: bool,
}

impl Think {
    pub(crate) fn new(spec: &Thinking) -> Think {
        let mut t = Think { spec: spec.clone(), inside: spec.inside, over: false, thought: 0, tail: Vec::new(), closing: VecDeque::new(), forcing: false };
        t.arm();
        t
    }

    /// The budget is spent: the closing mark is put next (what the reply has already written of it, at its very end, is not written again), the operator's
    /// message before it where there is one (then the mark is put whole, as llama.cpp puts it).
    fn arm(&mut self) {
        if self.inside && !self.over && !self.forcing && self.spec.budget.is_some_and(|b| self.thought >= b) {
            let close = &self.spec.close;
            self.closing = if self.spec.message.is_empty() {
                let written = (1..close.len()).rev().find(|&k| self.tail.ends_with(&close[..k])).unwrap_or(0);
                close[written..].iter().copied().collect()
            } else {
                self.spec.message.iter().chain(close).copied().collect()
            };
            self.forcing = true;
        }
    }

    /// The token that stands for the step's sample, where the closing mark is being put.
    pub(crate) fn force(&mut self) -> Option<u32> {
        self.closing.pop_front()
    }

    /// The token `force` gives next: what is put in the reply in the place of its next choice.
    pub(crate) fn puts(&self) -> Option<u32> {
        self.closing.front().copied()
    }

    /// The budget closed the thinking, or is closing it: the model did not.
    pub(crate) fn cut(&self) -> bool {
        self.forcing
    }

    /// The budget is spent and the thinking is not closed yet: the closing mark is what the reply writes next (`force`).
    pub(crate) fn spent(&self) -> bool {
        self.forcing && !self.over
    }

    /// The tokens of thinking the budget still has while the reply is inside it, None where nothing bounds them now.
    pub(crate) fn left(&self) -> Option<usize> {
        self.spec.budget.filter(|_| self.inside && !self.over && !self.forcing).map(|b| b.saturating_sub(self.thought))
    }

    /// A token the reply now holds.
    pub(crate) fn saw(&mut self, tok: u32) {
        if self.over {
            return;
        }
        let keep = self.spec.open.len().max(self.spec.close.len());
        self.tail.push(tok);
        if self.tail.len() > keep {
            self.tail.remove(0);
        }
        if self.inside {
            self.spec.count.fetch_add(1, Relaxed);
            if self.tail.ends_with(&self.spec.close) {
                (self.inside, self.over) = (false, true);
                // (what follows the mark where the answer is held: `Thinking::after`)
                self.closing = self.spec.after.iter().copied().collect();
            } else if !self.forcing {
                self.thought += 1;
                self.arm();
            }
        } else if self.tail.ends_with(&self.spec.open) {
            self.inside = true;
            self.spec.count.fetch_add(self.spec.open.len() as u32, Relaxed);
            self.tail.clear();
            self.arm();
        }
    }
}

/// How a reply ended: the model ended it, `max_new` or the context was reached, or the caller stopped it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    Stop,
    Length,
    Stopped,
}

/// What a scheduler runs on: the model's steps on its cache (docs/design/runtime.md: `ModelStep`).
pub trait ModelStep {
    /// The longest sequence, in tokens.
    fn window(&self) -> usize;
    /// The most prompt tokens a pass takes, whoever they are of.
    fn chunk(&self) -> usize;
    /// The most of them that are one sequence's (its chunk).
    fn part(&self) -> usize {
        self.chunk()
    }
    /// Pages in the cache (a slot step: unused).
    fn pages(&self) -> usize;
    /// Some(k) where the cache is a room of `window()` tokens for each of k sequences, not shared pages: a row's and a chunk's `pages` is then `[slot]`, and `release(&[slot])` makes the slot empty
    /// (position 0, recurrent states zeroed). None: shared pages.
    fn slots(&self) -> Option<usize> {
        None
    }
    /// A slot step whose rooms take memory as they fill (pages behind them): room for the sequence in `slot` to hold its first `upto` tokens, taken now; false where the memory has none
    /// (nothing taken). The scheduler then gives the newest sequence's room back and asks again. A room of the whole window from the start: always true.
    fn grow(&mut self, _slot: i32, _upto: usize) -> Result<bool> {
        Ok(true)
    }
    /// A step that swaps (`swap_out`): the room the plan gives its sequences' images in the host store (`plan::swap_area`), and how the store makes the memory they
    /// are copied into (`kv_host::Maker`: pinned and mapped into the GPU's addresses). None: it swaps nothing.
    fn swap_memory(&self) -> Option<(u64, crate::kv_host::Maker)> {
        None
    }
    /// The bytes `swap_out` would move of the sequence in `slot` (its blocks and recurrent states; the same again back), and the link's rate in bytes a second (measured on the swaps so far). None: the
    /// step cannot swap it (no room for images, nothing held), and a sequence sent back for room is run again from its tokens.
    fn swap_cost(&self, _slot: i32) -> Option<(usize, f64)> {
        None
    }
    /// The sequence in `slot` copied into an image the host store holds for it (`kv_host::HostPages::hold`) on a copy stream and its slot emptied as `release` empties it (the steps after wait for the
    /// copy before they write what it read): a ticket for `swap_in`, the image's number. None where the store has no room for it (nothing changes).
    fn swap_out(&mut self, _slot: i32, _host: &mut crate::kv_host::HostPages) -> Result<Option<u64>> {
        Ok(None)
    }
    /// The sequence of `ticket` copied back into the empty slot `slot` on the copy stream, beside the steps that run meanwhile, with room for its first `upto` tokens: the tokens it holds. None where the
    /// memory has no room for it now (nothing taken, the ticket kept). It steps once `swap_ready` says its copy is done.
    fn swap_in(&mut self, _slot: i32, _ticket: u64, _upto: usize, _host: &mut crate::kv_host::HostPages) -> Result<Option<usize>> {
        Ok(None)
    }
    /// Whether the copy back into `slot` is done; with `wait`, once it is. Done, its image is let go in the store.
    fn swap_ready(&mut self, _slot: i32, _wait: bool, _host: &mut crate::kv_host::HostPages) -> Result<bool> {
        Ok(true)
    }
    /// The image of `ticket` let go in the store: its request ended while it was swapped, or it runs again from its tokens.
    fn swap_drop(&mut self, _ticket: u64, _host: &mut crate::kv_host::HostPages) {}
    /// The bytes a block takes in the host tier of KV pages (src/kv_host.rs, #569), where the step copies its blocks to the host and back: a step on shared pages
    /// by `host_block` and `load_host_block`, a slot step that finds blocks by name by `host_spill`, `host_spilled`, `host_reach` and `adopt_host`. None where it does
    /// not: its blocks that leave the GPU are let go as before, and the tier is off with `kv_host::NO_HOST_COPY`'s words.
    fn host_block_bytes(&self) -> Option<usize> {
        None
    }
    /// What `blocks` blocks another engine of this step's form sends may take on the host, the last with a recurrent model's states: the most bytes of one, and of
    /// all. None: `host_block_bytes` each.
    fn host_room(&self, _blocks: usize) -> Option<(usize, u64)> {
        None
    }
    /// The block in page `page` (a cached page no one holds, about to be taken for another use) copied to the host in the form it is held: bf16 pages as their bytes,
    /// lossless 12-bit pages as they are, with a recurrent model's states where it marks the block. None where it cannot be had.
    fn host_block(&mut self, _page: i32) -> Result<Option<crate::kv_host::HostBlock>> {
        Ok(None)
    }
    /// A block the host holds copied into page `page` (taken for it, empty): false where it cannot be.
    fn load_host_block(&mut self, _page: i32, _block: &crate::kv_host::HostBlock) -> Result<bool> {
        Ok(false)
    }
    /// A slot step that finds blocks by name (`shares_starts`): from now on each named block it lets go for another use is copied to the host first, in the
    /// form it holds it (with a recurrent model's states where they are kept at its end), for `host_spilled` to give to the host tier, of `limit` bytes; 0: they are
    /// let go as before.
    fn host_spill(&mut self, _limit: u64) {}
    /// The named blocks a slot step copied to the host since the last call (`host_spill`): each one's name and its bytes.
    fn host_spilled(&mut self) -> Vec<(u128, crate::kv_host::HostBlock)> {
        Vec::new()
    }
    /// A slot step that finds blocks by name: the tokens of the start named `keys` (a prompt's full blocks' names, in order) it would hold with the blocks `host`
    /// gives by name (the host tier's) copied back, as `held_by_name` counts them; and the indices among `keys` of the blocks to copy back. (0, none): nothing more than
    /// it holds.
    fn host_reach<'a>(&self, _keys: &[u128], _host: &dyn Fn(u128) -> Option<&'a crate::kv_host::HostBlock>) -> (usize, Vec<usize>) {
        (0, Vec::new())
    }
    /// The empty slot `slot` given the start named `keys` that the step holds by name with `blocks` (names and bytes: the host tier's, `host_reach`'s) copied back and
    /// named as they were: the tokens it then holds. Where the copies reach no further than it holds by name, the start it holds alone (`adopt`). None, the slot
    /// still empty and nothing changed: it has no room for the copies now beside what its sequences hold (a kept one's blocks are no one's to take until its slot is
    /// emptied): the caller gives room and asks again, or takes `adopt`.
    fn adopt_host(&mut self, slot: i32, keys: &[u128], _blocks: &[(u128, Arc<crate::kv_host::HostBlock>)]) -> Result<Option<usize>> {
        self.adopt(slot, keys).map(Some)
    }
    /// A slot step may copy a named block it lets go to the host later than it lets it go, before the step that writes over it and beside the steps it runs
    /// (the description executor's: src/dynamic/kvhost.rs), so that the request that took the block does not wait for the copy; `host_spilled` gives a block
    /// once it is copied. `host_settle`: the blocks named among `keys` whose copy is still owed, copied now (a prompt that begins with them is being let in).
    fn host_settle(&mut self, _keys: &[u128]) -> Result<()> {
        Ok(())
    }
    /// Whether the block named `key` is let go and its copy to the host still owed (`host_spilled` will give it).
    fn host_owes(&self, _key: u128) -> bool {
        false
    }
    /// The host tier let the blocks named `keys` go for room: a block of one of those names that the step holds, and held as on the host already (copied
    /// back from it, or copied ahead), is copied again once a request has asked for it since.
    fn host_dropped(&mut self, _keys: &[u128]) {}
    /// Whether the host tier has no place for what the sequence in `slot` adds (`kv_host::HostPages::let_in`), told each time a sequence takes a slot: the step does not copy the blocks named for
    /// it from now on, until a later request begins with them.
    fn host_spare(&mut self, _slot: i32, _on: bool) {}
    /// The sequences that give their blocks up next, the first first (the scheduler's kept ones, the oldest first, then those writing their replies): a step
    /// that copies blocks to the host ahead of their going copies the ends of the first of these beside its steps, so that the prompt that takes their
    /// blocks finds them copied.
    fn host_ahead(&mut self, _slots: &[i32]) {}
    /// What copying back the start `host_reach` gave (`tokens` of the start named `keys`) moves: the bytes copied back, and the bytes of the blocks the copies
    /// take the place of, which are copied to the host first. None: the step does not say (each block priced at `host_block_bytes`, both ways).
    fn host_price(&self, _keys: &[u128], _tokens: usize) -> Option<(usize, usize)> {
        None
    }
    /// The step's own copies to the host and back: the blocks whose copy is still owed, those a step waited for, and the rates they have gone at. None: it
    /// does not make them.
    fn host_copies(&self) -> Option<crate::kv_host::Copies> {
        None
    }
    /// The rates of the step's own copies measured again now, a few blocks there and back, and taken in the place of those before (`Sched::price_again`): the bytes a second a copy back was priced
    /// at and is from now on. None: it does not make them.
    fn host_measure(&mut self) -> Result<Option<(f64, f64)>> {
        Ok(None)
    }
    /// #594 (a conversation's blocks saved to a file): the blocks named among `keys` that a slot step holds by name copied to the host now, as a block that
    /// leaves is, without letting them go, for `host_spilled` to give.
    fn host_save(&mut self, _keys: &[u128]) -> Result<()> {
        Ok(())
    }
    /// Whether `block`, named `key`, is one this step can copy back: its whole layout read against the step's shape (a length, a layout, a name or a
    /// fingerprint not its own is refused, in words). Every block of a file is checked so before any enters the host tier (`Sched::kv_restore`), and a block
    /// the tier holds before it is copied back (`Sched::adopt_named`).
    fn host_check(&self, _key: u128, block: &crate::kv_host::HostBlock) -> std::result::Result<(), String> {
        match self.host_block_bytes() {
            Some(b) if block.bytes.len() != b => Err(format!("a block of {} bytes, where this engine's are {b}", block.bytes.len())),
            _ => Ok(()),
        }
    }
    /// Whether a layer group reads through a sliding window: a request goes on from a conversation by the last window of it, whole or not at all, and the host tier keeps whole conversations then
    /// (`HostTier::whole`).
    fn slides(&self) -> bool {
        false
    }
    /// What the step's host blocks are, said so that a file of them is restored only by a step whose blocks are the same: its fingerprint of their form (its
    /// description, its rings' groups and forms, its 12-bit tables, its states' sizes) where it makes one, else their size. None: it makes none.
    fn host_form(&self) -> Option<String> {
        self.host_block_bytes().map(|b| format!("bytes-{b}"))
    }
    /// A slot step that can keep a finished sequence in its slot for a request that begins with its tokens (`resume`): a conversation's next turn, which sends the turns before it again.
    /// False: a finished sequence's slot is emptied at once.
    fn keeps(&self) -> bool {
        false
    }
    /// The finished sequence in `slot` cut back to go on within its first `upto` tokens, as if it had run no further: the tokens it still holds. That is `upto` where it can be cut
    /// anywhere; a model with a recurrent state (the state after the sequence's last token and no other) goes on from its end or from its mark (`mark`), the nearest before `upto`;
    /// 0, the slot as it was, where it cannot go on from any place (no mark within, or blocks a cut needs were given back).
    fn resume(&mut self, _slot: i32, _upto: usize) -> Result<usize> {
        Ok(0)
    }
    /// The first `upto` tokens of the sequence in slot `from` (running or kept) made the start of the empty slot `to` as well, without running them again: the tokens `to`
    /// then holds (0 where nothing can be shared; fewer than `upto` where it is shared by whole blocks, or from a recurrent model's mark). The two go on apart: neither
    /// writes what the other reads.
    fn share(&mut self, _from: i32, _to: i32, _upto: usize) -> Result<usize> {
        Ok(0)
    }
    /// Whether the step finds a sequence's full blocks by their names (`name`, `adopt`), so that a start of any length that it holds is had without running it, whoever ran
    /// it, and a request is worth holding back while a running sequence still runs the start the two have in common. False: nothing is found by name; a start is shared
    /// from a sequence in a slot (`share`), if at all.
    fn shares_starts(&self) -> bool {
        false
    }
    /// A step that finds blocks by name and keeps a sequence's recurrent states only at boundaries, every so many tokens: that spacing (a multiple of PAGE), at which a
    /// prompt's pieces end, so that the states kept there are the states after that token. 0: no boundaries.
    fn snap_every(&self) -> usize {
        0
    }
    /// The sequence in `slot` holds the full blocks `first`, `first + 1`, ... (PAGE tokens each), whose names are `keys` (`kv::block_hash`: of a block's tokens and all
    /// before them, in the request's scope). A step that finds blocks by name finds these by them from now on, while it holds them: a sequence need not.
    fn name(&mut self, _slot: i32, _first: usize, _keys: &[u128]) -> Result<()> {
        Ok(())
    }
    /// The sequence in `slot`, whose block that ends at its first `upto` tokens is named `key` (told by `name`), is near the end of a question there: the next question goes
    /// on from it. A step that keeps states at boundaries keeps them there too, and longer than a boundary's.
    fn keep_question(&mut self, _slot: i32, _upto: usize, _key: u128) -> Result<()> {
        Ok(())
    }
    /// The empty slot `slot` given the longest start of a sequence whose full blocks are named `keys`, in order, that the step holds by name and can go on from: the
    /// tokens the slot then holds (whole blocks; 0: none).
    fn adopt(&mut self, _slot: i32, _keys: &[u128]) -> Result<usize> {
        Ok(0)
    }
    /// The tokens `adopt` would find for `keys` now.
    fn held_by_name(&self, _keys: &[u128]) -> usize {
        0
    }
    /// The block of the first layer group that `key` names in the step's own pools: a check's look at where a conversation came back to.
    #[cfg(feature = "dev")]
    fn block_named(&self, _key: u128) -> Option<u32> {
        None
    }
    /// The block of the first layer group the step's pools would give `n` blocks from now, with no sequence giving one up before: the check's look at where one will come back to.
    #[cfg(feature = "dev")]
    fn block_next(&self, _n: usize) -> Option<u32> {
        None
    }
    /// The sequence that takes `slot` holds `held` tokens of the start named `keys`: the tokens past them that the step's full-attention layers hold by name and that are
    /// run again, a sliding layer having lost the window a step there reads (0: none). Asked once as the sequence takes the slot, before its room is taken, so that the
    /// step keeps that window this time.
    fn window_lost(&mut self, _slot: i32, _keys: &[u128], _held: usize) -> usize {
        0
    }
    /// The names of blocks the step no longer finds by them, since the last call (each taken for another use): the cache's removed blocks (src/kv_events.rs).
    fn take_removed(&mut self) -> Vec<u128> {
        Vec::new()
    }
    /// The sequence in `slot` holds `n` tokens and is at a place a later request may go on from (its prompt's end: a reply asked for again, or a next turn whose template leaves out
    /// part of this reply, begins with these tokens and no more). A step that cannot cut a sequence back anywhere keeps what `resume` needs to go on from here.
    fn mark(&mut self, _slot: i32, _n: usize) -> Result<()> {
        Ok(())
    }
    fn eos(&self) -> Vec<i64>;
    /// The sequence that takes `slot` begins with `prompt`, whose images are `images` in order (each one's place in it as many image tokens as its rows; none: a
    /// text): told before its first chunk runs, each time it takes a slot. A step whose model reads images reads them as the chunks reach their rows and turns
    /// the rows by their positions (src/dynamic/images.rs); any other refuses a prompt with images.
    fn images(&mut self, _slot: i32, _prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<()> {
        if images.is_empty() {
            Ok(())
        } else {
            Err(crate::ffi::Error::of(Kind::Request, "this model reads no images".to_string()))
        }
    }
    /// What `prompt` shows beside its token ids, its images `images`, in the order of their places: what tells its blocks from another prompt's. A step that knows where they lie says each one's
    /// runs (`vision::shown`), so that the tokens before an image are found by any prompt that begins with them. Where it does not, or where a token's row turns on the images after it, all of
    /// them stand before the first token (`vision::shown_whole`).
    fn shown(&mut self, _prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<Vec<Shown>> {
        Ok(crate::vision::shown_whole(images).into_iter().collect())
    }
    /// The sequence that takes `slot` runs with LoRA adapter `k` (src/lora.rs: 1-based, 0 the base model): told beside `images`, each time it takes a slot.
    /// A step that serves adapters runs each of its rows with its sequence's; any other refuses an adapter.
    fn adapter(&mut self, _slot: i32, k: u32) -> Result<()> {
        if k == 0 {
            Ok(())
        } else {
            Err(crate::ffi::Error::of(Kind::Request, "this model serves no LoRA adapters".to_string()))
        }
    }
    /// The most LoRA adapters the rows of one pass may run with (src/lora.rs `Pool`: the GPU's slots for adapters; None: no bound). The scheduler lets in
    /// no sequence whose adapter would take the sequences running past it: it waits, and those behind it whose adapters fit go first (vLLM's `max_loras`).
    fn adapter_slots(&self) -> Option<usize> {
        None
    }
    /// Whether a sequence of LoRA adapter `k` may be let in now (src/lora.rs `Lora::ready`): its adapter on the GPU, or its copy made and a slot it may
    /// take. Where its copy is not made the step has it made off the scheduler's thread; the sequence waits meanwhile and the others step on.
    fn adapter_ready(&self, _k: u32) -> bool {
        true
    }
    /// The step's adapters' copies made since the last call taken in (`Lora::poll`): called as each admission begins.
    fn adapter_poll(&mut self) {}
    /// Whether adapter `k` is on the GPU now: a sequence let in with one that is not costs a copy into a slot, charged to its key (`ADAPTER_SWITCH`).
    fn adapter_resident(&self, _k: u32) -> bool {
        true
    }
    /// Adapter `a`, read while the server runs, served from now on as adapter `k` (src/lora.rs `Lora::add`). Err in words: a step that serves no
    /// adapters, or an adapter that does not fit the adapters' stacks.
    fn adapter_add(&mut self, _a: &crate::lora::Adapter, _k: u32) -> Result<()> {
        Err(crate::ffi::Error::of(Kind::Request, "this model serves no LoRA adapters (glyd serve MODEL --lora NAME=PATH serves one)".to_string()))
    }
    /// Adapter version `k` let go (`Lora::drop_version`): no sequence runs with it.
    fn adapter_drop(&mut self, _k: u32) {}
    /// Whether the step holds replies exact (`--exact-replies`, src/dynamic/rows.rs `exact`): a token's keys and values are then one thing as a prompt's row and
    /// another as a decode step's, so the scheduler keeps, names and shares a sequence's prompt alone, and a sequence run again reads what it wrote a step each
    /// (`Sched::exact`).
    fn exact(&self) -> bool {
        false
    }
    /// Whether a sequence run again from its tokens (sent back for room, or for the cache made another size) reads its prompt as a prompt and what it wrote a
    /// step each (`Seq::replay`), so that the keys and values of its tokens are a decode step's again, as they first were: where every reply is to be the reply
    /// alone, bit for bit (exact replies, and the engine's prompts one a pass, GLYD_ENGINE_BATCH_PREFILL=0). Elsewhere what it wrote runs again in its prompt
    /// pass, whose kernels round its sums otherwise than its decode steps did, and its reply may part from the reply alone where two tokens are near level.
    fn replays(&self) -> bool {
        self.exact()
    }
    /// The sequence that takes `slot` runs a request whose prompt is its first `n` tokens (all of them: those whose log-probabilities are read a step
    /// each too): told beside `images`, each time it takes a slot, a sequence run again from its tokens and one copied back from the host as well. A
    /// step whose model masks a written token's keys by its prompt reads it (an attention whose window keeps the prompt, `kinds::Attn::prompt_kept`:
    /// `Dyn::prompt_is`), and one with sliding layers keeps the window there for a next turn (`Pages::prompt_ends`); any other needs nothing of it.
    fn prompt_len(&mut self, _slot: i32, _n: usize) -> Result<()> {
        Ok(())
    }
    /// The sequence that takes `slot` holds `tokens` of its reply already, from position `at` on, after its prompt: copied back from the host, or found in the
    /// cache as it is run again from its tokens. Told after `images` and `prompt_len`; no pass runs them again. A step whose rows turn by what the tokens
    /// before them are reads them (a reply's page markers, src/vision/walk.rs); any other needs nothing of them.
    fn replied(&mut self, _slot: i32, _at: usize, _tokens: &[u32]) -> Result<()> {
        Ok(())
    }
    /// The blocks a text diffusion model writes in, a slot step's: its sequences then run by `block_pass` and `block_keep` alone, and no prompt pass or decode step is
    /// asked for. None: a model that writes a token at a time.
    fn blocks(&self) -> Option<crate::runtime::kinds::BlockSteps> {
        None
    }
    /// `tokens` at `start` of the sequence in `slot`, which holds that many: whole blocks, each row reading every key up to its block's end. What `read` asks of
    /// the rows. The sequence is as long after it as before: the same places may be run again.
    fn block_pass(&mut self, _slot: i32, _start: usize, _tokens: &[u32], _read: crate::denoise::Read) -> Result<crate::denoise::Rows> {
        Err(Error("this engine runs no model that writes in blocks".into()))
    }
    /// The `n` tokens at `start` that the sequence's last pass ran are the sequence's: it goes on after them.
    fn block_keep(&mut self, _slot: i32, _start: usize, _n: usize) -> Result<()> {
        Err(Error("this engine runs no model that writes in blocks".into()))
    }
    /// `tokens` at positions `start` on into `pages`; with `last`, the sample after the final token.
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>>;
    /// Whether a prompt's log-probabilities are made in its own passes (`score`), or why each of its tokens is read a step instead (`Seq::scoring`).
    fn scores(&self) -> std::result::Result<(), &'static str> {
        Err("this engine reads the head on a pass's last row alone")
    }
    /// `prefill` of one prompt's chunk alone that reads the head on every row: with the chunk's sample, the log-probability of `next[j]`, the token after row j,
    /// for each of them, with the `k` likeliest at its place (`Lp`, as `Sched::lp_of` makes them of a step's row). `words`: those rows' logits too. Asked for
    /// only where `scores` says so and no launched step is in flight.
    fn score(&mut self, _job: &PrefillJob, _next: &[u32], _k: usize, _words: bool) -> Result<Scored> {
        Err(crate::ffi::Error("this engine reads the head on a pass's last row alone".into()))
    }
    /// The most sequences whose prompt chunks `prefill_many` runs in one pass (1: one at a time, as `prefill`).
    fn prefill_rows(&self) -> usize {
        1
    }
    /// The most tokens a chunk has to run in a pass with others whatever the pass's tokens come to (each of the others' too; a longer one by `prefill_shared`, or alone).
    fn prefill_together(&self) -> usize {
        usize::MAX
    }
    /// The most prompt tokens a pass of several prompts has in all where a chunk of it is longer than `prefill_together` (0: such a chunk is run alone).
    fn prefill_shared(&self) -> usize {
        0
    }
    /// The chunks of several sequences' prompts in one pass: the sample after each that is `last`, in order (the logits and candidates of the j-th of them are row j, as a decode step's).
    fn prefill_many(&mut self, jobs: &[PrefillJob]) -> Result<Vec<Option<Sample>>> {
        jobs.iter().map(|j| self.prefill(j.pages, j.start, j.tokens, j.last)).collect()
    }
    /// The prompt tokens that take as long as all a pass takes whatever its tokens, on a GPU whose passes hold several whole prompts: prompts longer than `prefill_shared` has room for share a pass there
    /// where that is the sooner for them (`Together::pays`), by this until the passes that ran say it (`Ahead::fixed`). 0: not here.
    fn pass_fixed(&self) -> usize {
        0
    }
    /// Whether `round` runs a round's decode rows and prompt chunks in one pass, each weight read once for both (docs/design/runtime.md section 5, "A round is one step"). False: a round is a
    /// prompt pass and then a decode step (`prefill_many`, `decode`).
    fn one_step(&self) -> bool {
        false
    }
    /// The most prompt tokens a step takes beside `rows` decode rows (`one_step`): what the step's workspace holds after them, or fewer where the rows are not to wait long for the prompts.
    fn prompt_budget(&self, rows: usize) -> usize {
        self.chunk().saturating_sub(rows)
    }
    /// A round as one step over a flat batch (`one_step`): the decode rows, then the prompt chunks; the sample after each row, and after each chunk that is `last`. The logits and candidates of the
    /// decode rows are rows 0 on, then those of the chunks that are `last`, in order (the masks given before it are in that order too).
    fn round(&mut self, _rows: &[Row], _jobs: &[PrefillJob]) -> Result<Samples> {
        Err(crate::ffi::Error("this model's rounds are a prompt pass and a decode step, not one step".into()))
    }
    /// Whether `launch` returns with the step queued on the GPU and not run, so that the host's work between steps (the scheduler's, the sampler's, the server's) runs while the
    /// GPU runs the step, and the next step may be launched before this one's `finish`, its rows reading this step's greedy tokens on the GPU (`Row::after`). SGLang's overlap
    /// loop and vLLM's async scheduling. A sequence's blocks are named (`name`) and its prompt's end marked (`mark`) when the next step is launched
    /// (before its work), for the step in flight's tokens, never after a later step was launched over it. False: `launch` runs `round` to its end.
    fn overlaps(&self) -> bool {
        false
    }
    /// A step queued: `round`'s rows and chunks (a step that is not `one_step`: rows alone, a decode step, or chunks alone, a prompt pass), whose samples `finish` gives.
    /// Between the two the scheduler calls nothing that reads this step's rows (`top`, `logits`, `gather`) once a later step is launched, and nothing that changes a sequence
    /// of the step but `grow` (room for its next tokens), `release` (it ended) and `name` (its blocks named for the cache). By default the step runs to its end here.
    fn launch(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Launched> {
        let done = match (self.one_step(), rows.is_empty(), jobs.is_empty()) {
            (true, _, _) => self.round(rows, jobs)?,
            (false, _, true) => (self.decode(rows)?, Vec::new()),
            (false, true, false) => (Vec::new(), self.prefill_many(jobs)?),
            (false, false, false) => return Err(crate::ffi::Error("a step of rows and prompt chunks, on a model whose rounds are two passes".into())),
        };
        Ok(Launched { done: Some(done), tag: 0 })
    }
    /// What the sampled rows of the next step `launch` queues ask of it, one for each in the order of their samples: None where the row takes its largest logit; Some(sum)
    /// where it draws from its candidates or reads its log-probabilities, and asks for a sum beside them (`Sum`: a draw's total of the row it sees, `total`; the model's
    /// row's sum of exponentials, `mass`). A step that makes them on the GPU queues them with its work and copies them with its samples, so `top`, `total` and `mass` wait
    /// for nothing.
    fn draws(&mut self, _asks: &[Option<Sum>]) {}
    /// Whether a step it launches can draw its rows' tokens itself (`draw_rows`): the next step then reads them where it reads a largest logit's, and is launched before
    /// this one lands.
    fn draws_rows(&self) -> bool {
        false
    }
    /// The draws the next step `launch` queues makes itself, one for each of its sampled rows in the order of their samples (None: the largest logit): the token of the
    /// row's sample is then the draw's, its logit still the row's largest.
    fn draw_rows(&mut self, _draws: Vec<Option<crate::sampler::Draw>>) {}
    /// Whether a step that draws its rows' tokens (`draws_rows`) can also put on a row what the request changes there, and choose its token behind that: with the step (`lay`), or once the token before it
    /// is known (`choose`). A request with a grammar, a penalty or an open call then keeps no other's token waiting for the host.
    fn lays_rows(&self) -> bool {
        false
    }
    /// What the next step `launch` queues puts on its sampled rows itself, before it chooses their tokens, one for each in the order of their samples (None: nothing, the model's row): the largest logit
    /// and the draw (`draw_rows`) are then of the row so changed.
    fn lay(&mut self, _laid: Vec<Option<crate::sampler::Proc>>) {}
    /// The tokens of rows of the step `l`, the last one launched, whose changes turn on the tokens of the step before it, which has landed since: chosen now, behind the step's work and before the next
    /// step is launched, whose rows read them on the GPU as they read the others (`Row::after`). `finish` gives them with the rest.
    fn choose(&mut self, _l: &Launched, _rows: Vec<Choice>) -> Result<()> {
        Err(crate::ffi::Error("tokens to choose in a step that is out, on a model whose steps choose none".into()))
    }
    /// The samples of a step `launch` queued, once its work has run (the wait is for that step, not for the GPU's whole queue).
    fn finish(&mut self, l: Launched) -> Result<Samples> {
        l.done.ok_or_else(|| crate::ffi::Error("a step launched to run at once has no samples".into()))
    }
    /// Whether a launched step's work has run, asked without a wait (true where it cannot be told: nothing is then waited for).
    fn landed(&self, _l: &Launched) -> bool {
        true
    }
    /// The steps launched and not finished given up (the scheduler ends every sequence: `Sched::fail`): their samples are not asked for.
    fn abandon(&mut self) {}
    /// Whether the next step is to be launched after the step in flight lands, though it could be launched before (host work between steps that no queued step may run
    /// beside: an expert cache's end of a step).
    fn quiet(&self) -> bool {
        false
    }
    /// A check's: the expert cache's places, counts and planner's times back to where they started (`ExpertStore::cold`), so that two runs begin from one state.
    fn cold(&mut self) -> Result<()> {
        Ok(())
    }
    /// The step's GPU made current on this thread before the scheduler's work: a model on one GPU launches and allocates on the thread that runs it, and a look
    /// at another GPU there (its free memory, a rate measured, another engine opened) would leave that one's context current. A step whose GPUs each run on a
    /// thread of their own (stages, every layer across GPUs) has none to make.
    fn make_current(&mut self) -> Result<()> {
        Ok(())
    }
    /// What other programs (and the driver's own context) hold of the step's GPU now, in bytes: its total less what is free and what the engine's buffers hold.
    /// None where the step cannot say (no GPU, several of them). The scheduler reads it once a second for the status (`Context::pressure`).
    fn others_hold(&self) -> Option<u64> {
        None
    }
    /// The bytes of GPU memory the step's pools of keys and values hold now, and what its plan gave them (`resize_cache` makes them another size). None: they
    /// cannot be made another size (not in pools a plan sized).
    fn cache_size(&self) -> Option<(u64, u64)> {
        None
    }
    /// The step's pools of keys and values made again at `share` of what its plan gave them (1.0: all of it), as much of it as the GPU's free memory leaves and
    /// never less than one sequence's whole context, every block they held let go: asked only while no sequence holds any (`Sched::resize_cache`). The bytes
    /// they then hold.
    fn resize_cache(&mut self, _share: f64) -> Result<u64> {
        Err(Error("this step's cache is not made another size".into()))
    }
    /// #451: the names of the blocks the step's own pools hold, for a scheduler that keeps them in the host tier before the pools go (`Sched::rest`).
    fn names_held(&self) -> Vec<u128> {
        Vec::new()
    }
    /// #451: the step's pools of keys and values given back to the GPU and none made in their place, with the room its dense products decode into: asked only
    /// while no sequence holds any, and no pass runs until `resize_cache` made them again. The bytes given back.
    fn let_go_cache(&mut self) -> Result<u64> {
        Err(Error("this step's cache is not given back while it is loaded".into()))
    }
    /// The bytes of GPU memory the places of the step's expert cache hold now, and those they held as loaded (#247: `resize_experts` makes them another
    /// number). None: it has no places that are made another number.
    fn expert_cache_size(&self) -> Option<(u64, u64)> {
        None
    }
    /// How many more sequences of `tokens` tokens each the step's own cache holds now beside the ones it holds (#589: blocks free, or kept by name and held by
    /// no sequence, in every group of the cache), the blocks the slots `giving` alone hold (finished sequences kept for a next turn, given up for room) counted as
    /// had. None: the step's cache is its slots (or the scheduler's pages), each a whole sequence's.
    fn room_for(&self, _tokens: usize, _giving: &[i32]) -> Option<usize> {
        None
    }
    /// The step's expert cache's places made again at `share` of the number it was loaded with (1.0: all of them), at least the experts a token takes: asked
    /// between steps, with no step in flight, and no sequence sent back for it (the experts the places no longer hold are copied in from the computer's
    /// memory as they are asked for, the products over the places the same). The bytes they then hold. A GPU without the memory for a layer's new places
    /// leaves that layer and those after it as they were (an out-of-memory error).
    fn resize_experts(&mut self, _share: f64) -> Result<u64> {
        Err(Error("this step's expert cache is not made another number".into()))
    }
    /// The GPU's free memory now, in bytes; None where the step cannot say.
    fn gpu_free(&self) -> Option<u64> {
        None
    }
    /// A check's: the routers' choices of the rows run from now on kept by sequence and place (`on`, what was kept before forgotten), or no longer (`row_choices`). A
    /// step with no view of them keeps none.
    fn trace_choices(&mut self, _on: bool) {}
    /// A check's: the routers' choices of row `pos` of the sequence in `slot`, the last pass's that ran it while traced (`trace_choices`), a mixture-of-experts layer
    /// each (the layer, the experts taken, the router's input row); None where none was kept.
    fn row_choices(&self, _slot: i32, _pos: usize) -> Option<Vec<crate::dynamic::RowRoute>> {
        None
    }
    /// A drafting step's decode of the one sequence that decodes (a drafter proposes tokens and the model checks them in one pass: src/draft.rs, src/dynamic/mod.rs
    /// `spec_round`): the tokens after the row's, 1 to the draft's length and one more, as steps one at a time would choose them (drawn by `sampler` where given, else the
    /// largest logits); the cache then holds the row's token and each of them but the last. `ctx` is the sequence's tokens, the row's token the last (what prompt lookup
    /// reads). None: the step does not draft this row (its decode is then one token, a plain step).
    fn draft(&mut self, _row: &Row, _ctx: &[u32], _sampler: Option<&mut Sampler>) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// Whether `draft` would draft the sequence of tokens `ctx`, the one that decodes, as far as can be said before its next token is known: the scheduler then lands the
    /// step in flight before it plans the next, which may be a drafting round. False: nothing is lost by launching a plain step ahead.
    fn would_draft(&mut self, _ctx: &[u32]) -> bool {
        false
    }
    /// How a sequence's drafts are looked up where a step's rows may carry them (`Row::drafts`): several sequences drafted in one pass, beside the rows with none and
    /// a prompt's chunk. None: no row carries drafts (a sequence that decodes alone may be drafted still, `draft`). Only a step whose passes compute each drafted row
    /// from the sequence's rows before it, those of the same pass among them, and whose caches can be cut back (`keep_first`).
    fn rides(&self) -> Option<crate::draft::PromptLookup> {
        None
    }
    /// How a sequence's guesses are looked up in its own text beside those of the step's draft head (`head_most`), where they are: of the two the one worth more tokens rides. None: the head's alone.
    fn rides_beside(&self) -> Option<crate::draft::PromptLookup> {
        None
    }
    /// The most rows a step has whose samples are asked for, where `rows` sequences decode in it, some with drafts (`rides`), beside a prompt's chunk or not
    /// (`prompt`): no more than leave each of them the token it would have with no drafts there. `rows` or fewer: none carries any.
    fn draft_rows(&self, _rows: usize, _prompt: bool) -> usize {
        0
    }
    /// Of the sequence in `pages`, the first `n` tokens stay in the cache: what a step wrote past them were drafts not kept.
    fn keep_first(&mut self, _pages: &[i32], _n: usize) -> Result<()> {
        Ok(())
    }
    /// The drafting rounds the step ran itself (`draft`), the tokens they drafted, and those kept.
    fn drafted(&self) -> [u64; 3] {
        [0; 3]
    }
    /// The rows up to which a step of rows that decode is run in the sizes that not every GPU has steps of (`draft::BETWEEN`), each with a time of its own, and is not padded to 128 or 192 (`draft::Pace::between_to`); 0: none.
    fn steps_between(&self) -> usize {
        0
    }
    /// The rows of the graph that a step of `rows` rows that decode, and nothing else, runs in: at least as many. None: it has none, and runs launch by launch.
    fn graph_of(&self, _rows: usize) -> Option<usize> {
        None
    }
    /// The most tokens the step guesses for a sequence by a draft head that follows them all (`follow`), which ride in the next step's rows (`Row::drafts`); 0: it has none.
    fn head_most(&self) -> usize {
        0
    }
    /// The draft head's passes after a step that landed: `seqs` the sequences whose rows ran in it, in the order of its rows, each with the tokens after them now that they are chosen. Called once a
    /// step, with none where no sequence is left for the head, before the next step and before a sequence that ended gives its room back. The tokens guessed for each, as many as it asks or fewer.
    fn follow(&mut self, seqs: &[Followed]) -> Result<Vec<Vec<u32>>> {
        Ok(vec![Vec::new(); seqs.len()])
    }
    /// How sure the draft head is of each guess of the last `follow`, sequence by sequence as that gave them: the token's share of the softmax it was chosen by. None: it does not say, and which guesses
    /// ride goes by their places alone.
    fn follow_sure(&mut self) -> Vec<Vec<f32>> {
        Vec::new()
    }
    /// Whether the passes of the draft head for one sequence run one after another, each once the guess before it was read, so that they can end between two of them (`follow_until`).
    fn head_halts(&self) -> bool {
        false
    }
    /// When the next `follow`, of one sequence, makes no further guess, fewer than it asks (`head_halts`); None: it makes as many as it asks.
    fn follow_until(&mut self, _halt: Option<crate::draft::Halt>) {}
    /// Whether the draft head's guesses for a sequence come of one pass, however many it makes (a block draft model's); else each further one takes a pass.
    fn head_in_one_pass(&self) -> bool {
        false
    }
    /// Whether that pass takes as long however many guesses a sequence are asked of it; else a pass for fewer is a shorter one, and each number of them has a time of its own (`draft::HeadPace`).
    fn head_pass_fixed(&self) -> bool {
        self.head_in_one_pass()
    }
    /// The guesses of a block of each length the draft head may guess in, the shortest first, where which of them it is goes by what the rounds with each make (`draft::Lengths`); none for a head that does
    /// not guess in blocks, or whose blocks have one length.
    fn head_lengths(&self) -> Vec<usize> {
        Vec::new()
    }
    /// The blocks from now on are those of `guesses`, one of `head_lengths` (or whole ones, where it is none of them); no more are asked of one. Those of a pass that is queued already stay as they are.
    fn head_length(&mut self, _guesses: usize) {}
    /// The guesses of the blocks whose guesses the last `follow` gave.
    fn head_ran(&self) -> usize {
        0
    }
    /// Whether each of `rows` sequences has all the guesses the head makes for it in a step, but where fewer make clearly more tokens by the steps' times (`draft::each_all`); else as many as pay
    /// (`draft::ahead`).
    fn every_guess(&self, _rows: usize) -> bool {
        false
    }
    /// The sequences the passes of `follow` left out since this was asked last, because a row of theirs to read was kept nowhere: none, or a fault.
    fn follow_lost(&mut self) -> u64 {
        0
    }
    /// How many guesses deep the passes of the last `follow` ran, where they were queued before it was known how many are asked (`Following::Behind`); None: as deep as it asked.
    fn follow_deep(&self) -> Option<usize> {
        None
    }
    /// What the draft head does with the rows of the step launched next.
    fn following(&mut self, _how: Following) {}
    /// What the draft head's guesses for the replies that draw are drawn with, by their slots (`sampler::GuessDraws`), in place of what was said before: before the step launched next where the head's passes
    /// are queued behind it (`Following::Behind`), and before each `follow`. The guesses of a slot that is not named are the head's likeliest tokens. A step may leave it: any guess leaves the reply as it is.
    fn guess_draws(&mut self, _of: Vec<(i32, crate::sampler::GuessDraws)>) {}
    /// The draft head's guesses in the rows of the step launched next that the step is to check by what each was drawn from, one for each of its sampled rows in the order of their samples (the guess of the
    /// row after it; None: none): the row's token is then the guess, or one drawn in its place, by the rule of `sampler::GuessCheck`. Said before every step beside a draft head, and before the guesses of
    /// the step after it are (`guess_draws`). A step may leave any of them: the row's own draw (`draw_rows`) is then its token.
    fn check_guesses(&mut self, _of: Vec<Option<crate::sampler::Checked>>) {}
    /// What the draws of the rows the next `decode`, `prefill_many` or `round` samples put on their rows (one for each, in order; None: nothing, `Sampler::proc`), for a backend
    /// that makes the sampler's candidates on the GPU: of the row each draw sees, the changes put on it there first (`processed`), so that no row is read for them.
    fn procs(&mut self, _procs: Vec<Option<crate::sampler::Proc>>) {}
    /// Whether row `row`'s candidates, totals, bins and tokens (`top`, `total`, `bins`, `tokens`, `logit`) are of the row its draw sees (its `procs` put on it); the model's own
    /// otherwise.
    fn processed(&mut self, _row: usize) -> bool {
        false
    }
    /// Row `row`'s candidates made again of the model's row, or of the row with `proc` put on it (a drafted row's, whose draw is checked after the rows before it changed the
    /// request's penalties): false where they cannot be made (its draw then reads the row).
    fn remake(&mut self, _row: usize, _proc: Option<crate::sampler::Proc>) -> bool {
        false
    }
    /// One step of the rows: the sample after each.
    fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>>;
    /// What the last step's mixture-of-experts layers did with the expert cache, layer by layer (src/offload.rs `LayerStats`: hits, copies, the host's pairs, bytes, waits); none where no layer's experts
    /// are in a cache.
    fn expert_stats(&self) -> Vec<crate::offload::LayerStats> {
        Vec::new()
    }
    /// The logits behind the last sample of row `row`.
    fn logits(&mut self, row: usize) -> Result<Vec<f32>>;
    /// Pages no sequence holds and nothing names, cleared.
    fn release(&mut self, pages: &[i32]) -> Result<()>;
    /// Full pages about to be given back, checked against what was written (where the backend does that).
    fn verify(&mut self, _pages: &[i32]) -> Result<()> {
        Ok(())
    }
    /// The blocks the steps since the last call could not store exactly (lost) or kept in the scarce second extra memory (heavy).
    fn lost(&mut self) -> Lost {
        Lost::default()
    }
    /// The sampler's candidates for row `row` of the last step: the largest logits of its row (of the row its draw sees where `processed`), largest first (None: the backend has
    /// none, the logits are read).
    fn top(&mut self, _row: usize) -> Option<Vec<(u32, f32)>> {
        None
    }
    /// The sum of the weights (`sampler::weight`) of row `row`'s tokens about its largest `max` at `temperature` (`sampler::View::total`), of the row its draw sees; made with the
    /// step where `draws` asked for it. None: the backend has none, the row is read.
    fn total(&mut self, _row: usize, _max: f32, _temperature: f32) -> Option<u64> {
        None
    }
    /// A query of row `row`'s row its draw sees (`sampler::Query`): its tokens' bins (`sampler::View::bins`), made where the logits are.
    fn bins(&mut self, _row: usize, _q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        None
    }
    /// A query's tokens of row `row`'s row its draw sees (token and logit, any order), where they are `cap` or fewer.
    fn tokens(&mut self, _row: usize, _q: &crate::sampler::Query, _cap: usize) -> Option<Vec<(u32, f32)>> {
        None
    }
    /// The model's row's own largest logits, as `top` gives them where the row is not `processed` (the log-probabilities' top). By default `top`'s.
    fn top_raw(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        self.top(row)
    }
    /// The model's row's sum at temperature 1 about its largest logit (the log-probabilities' log-sum-exp), `mass`'s.
    fn raw_mass(&mut self, row: usize) -> Option<f64> {
        self.mass(row, 1.0)
    }
    /// The sum over the model's row `row`'s logits of exp((logit - largest) / temperature) about its largest (the first of `top_raw`), made where the logits are. None: the
    /// backend has none, the logits are read.
    fn mass(&mut self, _row: usize, _temperature: f32) -> Option<f64> {
        None
    }
    /// The model's row `row`'s logits at `tokens` (those in the vocabulary, with them): a log-probability's logit. By default from the whole row; a GPU backend reads those tokens alone.
    fn gather(&mut self, row: usize, tokens: &[u32]) -> Result<Vec<(u32, f32)>> {
        let l = self.logits(row)?;
        Ok(tokens.iter().filter_map(|&t| l.get(t as usize).map(|&x| (t, x))).collect())
    }
    /// Whether `hidden` can be asked of this step, its rows reading every key of their input where `both_ways` (an embedding model whose attention is not
    /// causal): Err with why not. By default none: the step gives no hidden states.
    fn embeds(&self, _both_ways: bool) -> Result<()> {
        Err(Error("this engine gives no hidden states: an embedding model is served on one GPU by the description executor".into()))
    }
    /// The final normed hidden state of each of `tokens`, f32 [tokens, the model's width] row after row: an embedding model's input, run as a sequence
    /// alone in an empty slot and let go after (nothing of it is kept for later prompts). `both_ways`: every row reads every key of the input, those after
    /// it too (the model's attention is not causal), so the input runs in one pass of at most `chunk` tokens. Asked only while no sequence runs.
    fn hidden(&mut self, _tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
        self.embeds(both_ways).and_then(|_| Err(Error("this engine gives no hidden states".into())))
    }
    /// `hidden` of an input with images in it, in the order of their places (each one's place in `tokens` as long as its rows: `vision::expand_media`):
    /// their rows are the vision tower's, read as a prompt's are. Refused by a step that reads none.
    fn hidden_seen(&mut self, tokens: &[u32], images: &[Arc<crate::vision::Image>], both_ways: bool) -> Result<Vec<f32>> {
        match images.is_empty() {
            true => self.hidden(tokens, both_ways),
            false => Err(Error("this engine reads no images in an embedding input".into())),
        }
    }
    /// The most tokens an input read both ways may have (`hidden`): by default one pass's (`chunk`); a step that runs such an input whole however long
    /// (the CPU backend's reference) says its context.
    fn both_most(&self) -> usize {
        self.chunk()
    }
    /// `hidden` of several inputs in one pass where the step makes one (`hidden_room`), each input's rows its own (what each gives alone, within the
    /// kernels' sums of more rows): by default one after another.
    fn hidden_batch(&mut self, inputs: &[Vec<u32>], both_ways: bool) -> Result<Vec<Vec<f32>>> {
        inputs.iter().map(|t| self.hidden(t, both_ways)).collect()
    }
    /// The most inputs, and their tokens together, one `hidden_batch` pass takes (an input longer runs alone): by default one input.
    fn hidden_room(&self) -> (usize, usize) {
        (1, self.chunk())
    }
    /// Whether the step gives hidden states while it runs sequences (a test's made-up model): an engine's embedding passes take its slots, so it gives
    /// them only while it runs none (`Sched::embed_round`).
    fn embeds_beside(&self) -> bool {
        false
    }
    /// The route of the page `img` picked where the model has a router and nothing has said one (src/tower/tiled.rs `Stages::look`), between the scheduler's
    /// rounds: a step with none does nothing.
    fn look(&mut self, _img: &crate::vision::Image) -> Result<()> {
        Ok(())
    }
}

/// What the scheduler has done (read by the server's /stats): prompt tokens run or found in the cache, sequences sent back to wait for pages, steps and the rows in them.
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub prompt: u64,
    pub hit: u64,
    pub preempted: u64,
    pub steps: u64,
    pub rows: u64,
    /// Time (ns) in the model's decode steps, in its prompt chunks, and in all the scheduler's rounds.
    pub decode_ns: u64,
    pub prefill_ns: u64,
    pub tick_ns: u64,
    /// Time (ns) clearing the pages of sequences that ended.
    pub release_ns: u64,
    /// Time (ns) in taking sequences in, in the work after each decode step on each row, and in the pages before it.
    pub admit_ns: u64,
    pub after_ns: u64,
    pub before_ns: u64,
    /// Blocks named lost (not stored exactly) and blocks kept in the second extra memory, sequences whose step was taken back, and sequences ended with an error for it.
    pub lost_blocks: u64,
    pub heavy_blocks: u64,
    pub taken_back: u64,
    pub ended_lost: u64,
    /// Of those ended, the ones lost alone with nothing kept for later prompts to give up, and the ones that had been taken back MAX_TRIES times.
    pub ended_alone: u64,
    pub ended_tries: u64,
    /// Steps by the number of rows they had (index 0 unused: 1 to 8), and the rounds that ran a prompt chunk.
    /// Decode steps by their rows: 0 to 7, and 8 or more in the last.
    pub by_rows: [u64; ROWS_COUNTED + 1],
    pub prefill_rounds: u64,
    /// Steps that held both rows that decode and a prompt's chunk (a round that is one step, `ModelStep::one_step`).
    pub both: u64,
    /// Of the sequences sent back for room, those swapped to the host (`ModelStep::swap_out`) and not run again from their tokens.
    pub swapped: u64,
    /// And those whose swap would have taken less time than running them again (`Sched::swap_pays`), and which run again all the same: the computer's memory for swaps had no room for them.
    pub swap_no_room: u64,
    /// The prompt tokens the passes that ran prompts ran, and their time (ns): the rate a recompute is priced at (`Sched::swap_pays`).
    pub pass_tokens: u64,
    pub pass_ns: u64,
    /// The passes that held several prompts past `ModelStep::prefill_shared` (`Together::pays`), and the most prompts and prompt tokens one of them had.
    pub wide_passes: u64,
    pub wide_prompts: u64,
    pub wide_tokens: u64,
    /// Draws that read their whole row of logits (what the GPU made of it did not show the draw, or it made none).
    pub row_reads: u64,
    /// The pauses of sequences sent back for room (swapped, or run again from their tokens): from the moment one is sent back to its next token sent, how many,
    /// their time in all and the longest (ns). A check's figure: a regression in the time a preempted request waits shows here.
    pub paused: u64,
    pub paused_ns: u64,
    pub paused_most_ns: u64,
    /// The sequences sent back to wait, by why (`ops::SENT_BACK`: room, priority, memory, taken back); they add up to `preempted`.
    pub sent_back: [u64; 4],
    /// The sequences let in that found less of their start than the step's full-attention layers held, a sliding layer having lost the window there, and the tokens
    /// run again for it (`ModelStep::window_lost`).
    pub window_lost: u64,
    pub window_lost_tokens: u64,
    /// The rows that carried drafts (`Row::drafts`), the tokens drafted, and those kept.
    pub drafts: [u64; 3],
    /// The tokens that a step chose on a row its request changes: what was put on it known as the step was launched (`ModelStep::lay`), and known once the step before had landed (`ModelStep::choose`);
    /// and the rows behind guesses that had what the request changes there put on them (`Sampler::procs_ahead`).
    pub laid: [u64; 3],
    /// Of the drafts, the ones looked up in the sequence's own text beside a draft head (`ModelStep::rides_beside`).
    pub copies: [u64; 3],
    /// The time of the draft head's passes between the steps (`ModelStep::follow`).
    pub follow_ns: u64,
    /// The sequences left out of a pass of the draft head because their rows were not to be had: kept of a slot they run in no more (`Trial`), or not kept (`ModelStep::follow_lost`). 0, or a fault,
    /// which costs guesses and no reply.
    pub follow_lost: u64,
    /// The trials of plain steps beside a draft head (`Trial`) whose rows it read after them.
    pub trials: u64,
}

/// Why a sequence is sent back to wait (`Stats::sent_back`, `ops::SENT_BACK`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sent {
    Room = 0,
    Priority = 1,
    Memory = 2,
    TakenBack = 3,
}

/// A step as it was launched (`Sched::steps`), in the order of its rows: each row that decodes, its sequence and position; each prompt's piece, its sequence, its first position, its
/// tokens and whether it ends the prompt. `guesses`: the tokens guessed to follow each row's, run beside it.
#[cfg(feature = "dev")]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct StepMade {
    pub rows: Vec<(u64, usize)>,
    pub guesses: Vec<usize>,
    pub jobs: Vec<(u64, usize, usize, bool)>,
}

/// How a sequence sent back for room gives its cache up (docs/design/runtime.md section 5, "Preemption").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwapMode {
    /// Its blocks are let go and its tokens run again (recompute).
    Never,
    /// Swapped to the host where its bytes over the link, out and back, take less time than its tokens' recompute (the default).
    ByCost,
    /// Swapped wherever the step can (a check of the swap itself).
    Always,
}

/// The scheduler's figures as the last round left them (one scheduler runs in a process), for the server's /stats.
/// How many figures a scheduler leaves each round (`Sched::gauges`): the length of a context's `sched`.
pub const FIGURES: usize = 41;

/// The figures as JSON: prompt tokens run or found in the cache, those found, sequences sent back to wait for pages, steps, rows in them, sequences running and waiting.
pub fn stats_json() -> String {
    stats_json_of(Context::process())
}

/// `stats_json` of the scheduler of the context `rt`.
pub fn stats_json_of(rt: &Context) -> String {
    let v: Vec<u64> = rt.sched.iter().map(|a| a.load(Relaxed)).collect();
    // (what was found in the cache is told only where the server tells its requests: `Context::tell_cached`. A caller who could read it here before and after a request of
    // its own would learn what that request found, which its usage does not say; null otherwise)
    // (and what was not found for a window lost, which says as much of what others ran)
    let (hit, rate, lost, lost_tokens) = match rt.tell_cached.load(Relaxed) {
        true => (v[1].to_string(), format!("{:.2}", if v[0] > 0 { 100.0 * v[1] as f64 / v[0] as f64 } else { 0.0 }), v[35].to_string(), v[36].to_string()),
        false => ["null"; 4].map(str::to_string).into(),
    };
    // (the expert cache's layers since the process started, where a model has experts in one: src/offload.rs `stats_field`)
    let experts = crate::offload::stats_field();
    // (the host tier of KV pages, where it was asked for: on with its figures, or off with why; src/kv_host.rs)
    let experts = format!("{experts}{}", rt.figures.kv_host.stats_field(rt.tell_cached.load(Relaxed)));
    // (prompts read by one process and answered by another, where this one is either: src/server/apart.rs)
    let apart = rt.apart.get().map(|a| a.stats_field(rt.tell_cached.load(Relaxed), rt.figures.kv_host.reserved.load(Relaxed))).unwrap_or_default();
    let experts = format!("{experts}{apart}");
    // (the scheduler's steps and the sequences sent back by why, #589: the same figures as /metrics')
    let experts = format!("{experts}{}", steps_field(&rt.figures));
    // a development build's figures are all of them; a release build's are the counts a user reads
    if cfg!(feature = "dev") {
        // (what a comparison of the experts' two ways through a server reads, to know that the one launch ran, or Hopper's products of many rows: a graph's calls count once, as it is captured)
        let (one, tile, many) = (crate::experts_core::taken(), crate::experts_tile::taken(), crate::experts_hopper::taken());
        let experts = format!("{experts},\"experts_in_one_launch\":{one},\"experts_by_tile\":{tile},\"experts_on_hopper\":{many}");
        // (and what one of requests that draw reads: beside `drafts`, how many of the guesses were checked by what they were drawn from; and how many products of a draft model's own matrices the shared tile made)
        #[cfg(feature = "dev")]
        let experts = format!("{experts},\"guesses_by_ratio\":{},\"drafts_by_tile\":{}", crate::dynamic::guesses_given(), crate::skinny::guesses_tiled());
        format!(
            "{{\"prompt_tokens\":{},\"prefix_hit_tokens\":{hit},\"prefix_hit_rate_percent\":{rate},\"prefix_window_lost\":{lost},\"prefix_window_lost_tokens\":{lost_tokens},\"preemptions\":{},\"swapped\":{},\"swap_no_room\":{},\"steps\":{},\"rows\":{},\"running\":{},\"waiting\":{},\"queue_uncached_prompt_tokens\":{},\"decode_ms\":{},\"prefill_ms\":{},\"rounds_ms\":{},\"release_ms\":{},\"admit_ms\":{},\"after_ms\":{},\"before_ms\":{},\"lost_blocks\":{},\"heavy_blocks\":{},\"taken_back\":{},\"ended_for_loss\":{},\"steps_by_rows\":[{}],\"prefill_rounds\":{},\"wide_passes\":{},\"wide_prompts\":{},\"wide_tokens\":{}{experts}}}",
            v[0], v[2], v[29], v[37], v[3], v[4], v[5], v[6], v[34], v[7] / 1_000_000, v[8] / 1_000_000, v[9] / 1_000_000, v[10] / 1_000_000, v[11] / 1_000_000, v[12] / 1_000_000, v[13] / 1_000_000, v[14], v[15], v[16], v[17], v[18..27].iter().map(u64::to_string).collect::<Vec<_>>().join(","), v[27], v[38], v[39], v[40]
        )
    } else {
        format!(
            "{{\"prompt_tokens\":{},\"prefix_hit_tokens\":{hit},\"prefix_hit_rate_percent\":{rate},\"prefix_window_lost\":{lost},\"prefix_window_lost_tokens\":{lost_tokens},\"preemptions\":{},\"swapped\":{},\"swap_no_room\":{},\"steps\":{},\"rows\":{},\"running\":{},\"waiting\":{},\"queue_uncached_prompt_tokens\":{}{experts}}}",
            v[0], v[2], v[29], v[37], v[3], v[4], v[5], v[6], v[34]
        )
    }
}

/// The scheduler's steps in /stats (#589), as `,"step":{...},"sent_back":{...},"drafts":{...}`: the steps, their time in all (ms), their prompt tokens, their rows
/// that decode and those rows' KV tokens, and the last step's figures with the queue it left; the sequences sent back by why; the rounds of drafts, the tokens
/// they drafted and those kept.
pub(crate) fn steps_field(f: &crate::ops::Figures) -> String {
    let (n, secs, prefill, rows, kv) = f.steps.totals();
    let l = f.steps.last();
    let why: Vec<String> = crate::ops::SENT_BACK.iter().zip(&f.sent_back).map(|(r, c)| format!("\"{r}\":{}", c.load(Relaxed))).collect();
    format!(
        ",\"step\":{{\"count\":{n},\"ms\":{:.3},\"prefill_tokens\":{prefill},\"decode_rows\":{rows},\"decode_kv_tokens\":{kv},\"last\":{{\"ms\":{:.3},\"prefill_tokens\":{},\"decode_rows\":{},\"decode_kv_tokens\":{},\"queued\":{},\"queued_uncached_tokens\":{}}}}},\"sent_back\":{{{}}},\"drafts\":{{\"rounds\":{},\"tokens\":{},\"kept\":{}}}",
        secs * 1e3,
        l.ns as f64 / 1e6,
        l.prefill_tokens,
        l.decode_rows,
        l.decode_kv_tokens,
        l.queued,
        l.queued_uncached,
        why.join(","),
        f.drafts[0].load(Relaxed),
        f.drafts[1].load(Relaxed),
        f.drafts[2].load(Relaxed)
    )
}

/// A step behind a reference (an engine handed over as `conv::Gen::as_step` gives it).
impl ModelStep for &mut dyn ModelStep {
    fn window(&self) -> usize {
        (**self).window()
    }
    fn blocks(&self) -> Option<crate::runtime::kinds::BlockSteps> {
        (**self).blocks()
    }
    fn block_pass(&mut self, slot: i32, start: usize, tokens: &[u32], read: crate::denoise::Read) -> Result<crate::denoise::Rows> {
        (**self).block_pass(slot, start, tokens, read)
    }
    fn block_keep(&mut self, slot: i32, start: usize, n: usize) -> Result<()> {
        (**self).block_keep(slot, start, n)
    }
    fn exact(&self) -> bool {
        (**self).exact()
    }
    fn replays(&self) -> bool {
        (**self).replays()
    }
    fn images(&mut self, slot: i32, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<()> {
        (**self).images(slot, prompt, images)
    }
    fn shown(&mut self, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<Vec<Shown>> {
        (**self).shown(prompt, images)
    }
    fn adapter(&mut self, slot: i32, k: u32) -> Result<()> {
        (**self).adapter(slot, k)
    }
    fn adapter_slots(&self) -> Option<usize> {
        (**self).adapter_slots()
    }
    fn adapter_ready(&self, k: u32) -> bool {
        (**self).adapter_ready(k)
    }
    fn adapter_poll(&mut self) {
        (**self).adapter_poll()
    }
    fn adapter_resident(&self, k: u32) -> bool {
        (**self).adapter_resident(k)
    }
    fn adapter_add(&mut self, a: &crate::lora::Adapter, k: u32) -> Result<()> {
        (**self).adapter_add(a, k)
    }
    fn adapter_drop(&mut self, k: u32) {
        (**self).adapter_drop(k)
    }
    fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
        (**self).prompt_len(slot, n)
    }
    fn replied(&mut self, slot: i32, at: usize, tokens: &[u32]) -> Result<()> {
        (**self).replied(slot, at, tokens)
    }
    fn chunk(&self) -> usize {
        (**self).chunk()
    }
    fn part(&self) -> usize {
        (**self).part()
    }
    fn pages(&self) -> usize {
        (**self).pages()
    }
    fn slots(&self) -> Option<usize> {
        (**self).slots()
    }
    fn grow(&mut self, slot: i32, upto: usize) -> Result<bool> {
        (**self).grow(slot, upto)
    }
    fn swap_memory(&self) -> Option<(u64, crate::kv_host::Maker)> {
        (**self).swap_memory()
    }
    fn swap_cost(&self, slot: i32) -> Option<(usize, f64)> {
        (**self).swap_cost(slot)
    }
    fn swap_out(&mut self, slot: i32, host: &mut crate::kv_host::HostPages) -> Result<Option<u64>> {
        (**self).swap_out(slot, host)
    }
    fn swap_in(&mut self, slot: i32, ticket: u64, upto: usize, host: &mut crate::kv_host::HostPages) -> Result<Option<usize>> {
        (**self).swap_in(slot, ticket, upto, host)
    }
    fn swap_ready(&mut self, slot: i32, wait: bool, host: &mut crate::kv_host::HostPages) -> Result<bool> {
        (**self).swap_ready(slot, wait, host)
    }
    fn swap_drop(&mut self, ticket: u64, host: &mut crate::kv_host::HostPages) {
        (**self).swap_drop(ticket, host)
    }
    fn host_block_bytes(&self) -> Option<usize> {
        (**self).host_block_bytes()
    }
    fn host_room(&self, blocks: usize) -> Option<(usize, u64)> {
        (**self).host_room(blocks)
    }
    fn host_block(&mut self, page: i32) -> Result<Option<crate::kv_host::HostBlock>> {
        (**self).host_block(page)
    }
    fn load_host_block(&mut self, page: i32, block: &crate::kv_host::HostBlock) -> Result<bool> {
        (**self).load_host_block(page, block)
    }
    fn host_spill(&mut self, limit: u64) {
        (**self).host_spill(limit)
    }
    fn host_spilled(&mut self) -> Vec<(u128, crate::kv_host::HostBlock)> {
        (**self).host_spilled()
    }
    fn host_reach<'a>(&self, keys: &[u128], host: &dyn Fn(u128) -> Option<&'a crate::kv_host::HostBlock>) -> (usize, Vec<usize>) {
        (**self).host_reach(keys, host)
    }
    fn adopt_host(&mut self, slot: i32, keys: &[u128], blocks: &[(u128, Arc<crate::kv_host::HostBlock>)]) -> Result<Option<usize>> {
        (**self).adopt_host(slot, keys, blocks)
    }
    fn host_settle(&mut self, keys: &[u128]) -> Result<()> {
        (**self).host_settle(keys)
    }
    fn host_owes(&self, key: u128) -> bool {
        (**self).host_owes(key)
    }
    fn host_dropped(&mut self, keys: &[u128]) {
        (**self).host_dropped(keys)
    }
    fn host_spare(&mut self, slot: i32, on: bool) {
        (**self).host_spare(slot, on)
    }
    fn host_ahead(&mut self, slots: &[i32]) {
        (**self).host_ahead(slots)
    }
    fn host_price(&self, keys: &[u128], tokens: usize) -> Option<(usize, usize)> {
        (**self).host_price(keys, tokens)
    }
    fn host_save(&mut self, keys: &[u128]) -> Result<()> {
        (**self).host_save(keys)
    }
    fn slides(&self) -> bool {
        (**self).slides()
    }
    fn host_form(&self) -> Option<String> {
        (**self).host_form()
    }
    fn host_check(&self, key: u128, block: &crate::kv_host::HostBlock) -> std::result::Result<(), String> {
        (**self).host_check(key, block)
    }
    fn host_copies(&self) -> Option<crate::kv_host::Copies> {
        (**self).host_copies()
    }
    fn host_measure(&mut self) -> Result<Option<(f64, f64)>> {
        (**self).host_measure()
    }
    fn keeps(&self) -> bool {
        (**self).keeps()
    }
    fn resume(&mut self, slot: i32, upto: usize) -> Result<usize> {
        (**self).resume(slot, upto)
    }
    fn mark(&mut self, slot: i32, n: usize) -> Result<()> {
        (**self).mark(slot, n)
    }
    fn share(&mut self, from: i32, to: i32, upto: usize) -> Result<usize> {
        (**self).share(from, to, upto)
    }
    fn shares_starts(&self) -> bool {
        (**self).shares_starts()
    }
    fn snap_every(&self) -> usize {
        (**self).snap_every()
    }
    fn name(&mut self, slot: i32, first: usize, keys: &[u128]) -> Result<()> {
        (**self).name(slot, first, keys)
    }
    fn keep_question(&mut self, slot: i32, upto: usize, key: u128) -> Result<()> {
        (**self).keep_question(slot, upto, key)
    }
    fn adopt(&mut self, slot: i32, keys: &[u128]) -> Result<usize> {
        (**self).adopt(slot, keys)
    }
    fn window_lost(&mut self, slot: i32, keys: &[u128], held: usize) -> usize {
        (**self).window_lost(slot, keys, held)
    }
    fn held_by_name(&self, keys: &[u128]) -> usize {
        (**self).held_by_name(keys)
    }
    #[cfg(feature = "dev")]
    fn block_named(&self, key: u128) -> Option<u32> {
        (**self).block_named(key)
    }
    #[cfg(feature = "dev")]
    fn block_next(&self, n: usize) -> Option<u32> {
        (**self).block_next(n)
    }
    fn take_removed(&mut self) -> Vec<u128> {
        (**self).take_removed()
    }
    fn eos(&self) -> Vec<i64> {
        (**self).eos()
    }
    fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
        (**self).prefill(pages, start, tokens, last)
    }
    fn prefill_rows(&self) -> usize {
        (**self).prefill_rows()
    }
    fn prefill_together(&self) -> usize {
        (**self).prefill_together()
    }
    fn prefill_shared(&self) -> usize {
        (**self).prefill_shared()
    }
    fn pass_fixed(&self) -> usize {
        (**self).pass_fixed()
    }
    fn prefill_many(&mut self, jobs: &[PrefillJob]) -> Result<Vec<Option<Sample>>> {
        (**self).prefill_many(jobs)
    }
    fn one_step(&self) -> bool {
        (**self).one_step()
    }
    fn prompt_budget(&self, rows: usize) -> usize {
        (**self).prompt_budget(rows)
    }
    fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Samples> {
        (**self).round(rows, jobs)
    }
    fn overlaps(&self) -> bool {
        (**self).overlaps()
    }
    fn launch(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Launched> {
        (**self).launch(rows, jobs)
    }
    fn draws_rows(&self) -> bool {
        (**self).draws_rows()
    }
    fn draw_rows(&mut self, draws: Vec<Option<crate::sampler::Draw>>) {
        (**self).draw_rows(draws)
    }
    fn lays_rows(&self) -> bool {
        (**self).lays_rows()
    }
    fn lay(&mut self, laid: Vec<Option<crate::sampler::Proc>>) {
        (**self).lay(laid)
    }
    fn choose(&mut self, l: &Launched, rows: Vec<Choice>) -> Result<()> {
        (**self).choose(l, rows)
    }
    fn finish(&mut self, l: Launched) -> Result<Samples> {
        (**self).finish(l)
    }
    fn landed(&self, l: &Launched) -> bool {
        (**self).landed(l)
    }
    fn abandon(&mut self) {
        (**self).abandon()
    }
    fn quiet(&self) -> bool {
        (**self).quiet()
    }
    fn cold(&mut self) -> Result<()> {
        (**self).cold()
    }
    fn make_current(&mut self) -> Result<()> {
        (**self).make_current()
    }
    fn others_hold(&self) -> Option<u64> {
        (**self).others_hold()
    }
    fn cache_size(&self) -> Option<(u64, u64)> {
        (**self).cache_size()
    }
    fn resize_cache(&mut self, share: f64) -> Result<u64> {
        (**self).resize_cache(share)
    }
    fn names_held(&self) -> Vec<u128> {
        (**self).names_held()
    }
    fn let_go_cache(&mut self) -> Result<u64> {
        (**self).let_go_cache()
    }
    fn expert_cache_size(&self) -> Option<(u64, u64)> {
        (**self).expert_cache_size()
    }
    fn room_for(&self, tokens: usize, giving: &[i32]) -> Option<usize> {
        (**self).room_for(tokens, giving)
    }
    fn resize_experts(&mut self, share: f64) -> Result<u64> {
        (**self).resize_experts(share)
    }
    fn gpu_free(&self) -> Option<u64> {
        (**self).gpu_free()
    }
    fn trace_choices(&mut self, on: bool) {
        (**self).trace_choices(on)
    }
    fn row_choices(&self, slot: i32, pos: usize) -> Option<Vec<crate::dynamic::RowRoute>> {
        (**self).row_choices(slot, pos)
    }
    fn draws(&mut self, asks: &[Option<Sum>]) {
        (**self).draws(asks)
    }
    fn draft(&mut self, row: &Row, ctx: &[u32], sampler: Option<&mut Sampler>) -> Result<Option<Vec<u32>>> {
        (**self).draft(row, ctx, sampler)
    }
    fn would_draft(&mut self, ctx: &[u32]) -> bool {
        (**self).would_draft(ctx)
    }
    fn rides(&self) -> Option<crate::draft::PromptLookup> {
        (**self).rides()
    }
    fn rides_beside(&self) -> Option<crate::draft::PromptLookup> {
        (**self).rides_beside()
    }
    fn draft_rows(&self, rows: usize, prompt: bool) -> usize {
        (**self).draft_rows(rows, prompt)
    }
    fn keep_first(&mut self, pages: &[i32], n: usize) -> Result<()> {
        (**self).keep_first(pages, n)
    }
    fn drafted(&self) -> [u64; 3] {
        (**self).drafted()
    }
    fn steps_between(&self) -> usize {
        (**self).steps_between()
    }
    fn graph_of(&self, rows: usize) -> Option<usize> {
        (**self).graph_of(rows)
    }
    fn head_most(&self) -> usize {
        (**self).head_most()
    }
    fn follow(&mut self, seqs: &[Followed]) -> Result<Vec<Vec<u32>>> {
        (**self).follow(seqs)
    }
    fn follow_sure(&mut self) -> Vec<Vec<f32>> {
        (**self).follow_sure()
    }
    fn head_halts(&self) -> bool {
        (**self).head_halts()
    }
    fn follow_until(&mut self, halt: Option<crate::draft::Halt>) {
        (**self).follow_until(halt)
    }
    fn head_in_one_pass(&self) -> bool {
        (**self).head_in_one_pass()
    }
    fn head_pass_fixed(&self) -> bool {
        (**self).head_pass_fixed()
    }
    fn head_lengths(&self) -> Vec<usize> {
        (**self).head_lengths()
    }
    fn head_length(&mut self, guesses: usize) {
        (**self).head_length(guesses)
    }
    fn head_ran(&self) -> usize {
        (**self).head_ran()
    }
    fn every_guess(&self, rows: usize) -> bool {
        (**self).every_guess(rows)
    }
    fn follow_lost(&mut self) -> u64 {
        (**self).follow_lost()
    }
    fn follow_deep(&self) -> Option<usize> {
        (**self).follow_deep()
    }
    fn following(&mut self, how: Following) {
        (**self).following(how)
    }
    fn guess_draws(&mut self, of: Vec<(i32, crate::sampler::GuessDraws)>) {
        (**self).guess_draws(of)
    }
    fn check_guesses(&mut self, of: Vec<Option<crate::sampler::Checked>>) {
        (**self).check_guesses(of)
    }
    fn procs(&mut self, procs: Vec<Option<crate::sampler::Proc>>) {
        (**self).procs(procs)
    }
    fn processed(&mut self, row: usize) -> bool {
        (**self).processed(row)
    }
    fn raw_mass(&mut self, row: usize) -> Option<f64> {
        (**self).raw_mass(row)
    }
    fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
        (**self).decode(rows)
    }
    fn expert_stats(&self) -> Vec<crate::offload::LayerStats> {
        (**self).expert_stats()
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        (**self).logits(row)
    }
    fn release(&mut self, pages: &[i32]) -> Result<()> {
        (**self).release(pages)
    }
    fn verify(&mut self, pages: &[i32]) -> Result<()> {
        (**self).verify(pages)
    }
    fn lost(&mut self) -> Lost {
        (**self).lost()
    }
    fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        (**self).top(row)
    }
    fn mass(&mut self, row: usize, temperature: f32) -> Option<f64> {
        (**self).mass(row, temperature)
    }
    fn top_raw(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        (**self).top_raw(row)
    }
    fn total(&mut self, row: usize, max: f32, temperature: f32) -> Option<u64> {
        (**self).total(row, max, temperature)
    }
    fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        (**self).bins(row, q)
    }
    fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
        (**self).tokens(row, q, cap)
    }
    fn remake(&mut self, row: usize, proc: Option<crate::sampler::Proc>) -> bool {
        (**self).remake(row, proc)
    }
    fn gather(&mut self, row: usize, tokens: &[u32]) -> Result<Vec<(u32, f32)>> {
        (**self).gather(row, tokens)
    }
    fn embeds(&self, both_ways: bool) -> Result<()> {
        (**self).embeds(both_ways)
    }
    fn scores(&self) -> std::result::Result<(), &'static str> {
        (**self).scores()
    }
    fn score(&mut self, job: &PrefillJob, next: &[u32], k: usize, words: bool) -> Result<Scored> {
        (**self).score(job, next, k, words)
    }
    fn hidden(&mut self, tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
        (**self).hidden(tokens, both_ways)
    }
    fn hidden_seen(&mut self, tokens: &[u32], images: &[Arc<crate::vision::Image>], both_ways: bool) -> Result<Vec<f32>> {
        (**self).hidden_seen(tokens, images, both_ways)
    }
    fn both_most(&self) -> usize {
        (**self).both_most()
    }
    fn hidden_batch(&mut self, inputs: &[Vec<u32>], both_ways: bool) -> Result<Vec<Vec<f32>>> {
        (**self).hidden_batch(inputs, both_ways)
    }
    fn hidden_room(&self) -> (usize, usize) {
        (**self).hidden_room()
    }
    fn embeds_beside(&self) -> bool {
        (**self).embeds_beside()
    }
    fn look(&mut self, img: &crate::vision::Image) -> Result<()> {
        (**self).look(img)
    }
}

/// An embedding request's inputs for the engine's thread (`Sched::embed`): each input's tokens, whether the model reads both ways, and where the hidden
/// states of each go (f32 [tokens, width] an input, in order), or the error that stopped them. With `pool`, what goes is what it makes of each input's
/// rows as soon as their pass gives them (#1443): a request of many inputs then holds a vector for each while the others run, not every token's row.
/// `images`: each input's, in the order of their places in it (none where no input has any); an input with images runs alone (`ModelStep::hidden_seen`).
pub struct Embed {
    pub inputs: Vec<Vec<u32>>,
    pub images: Vec<Vec<Arc<crate::vision::Image>>>,
    pub both_ways: bool,
    pub out: Sender<Result<Vec<Vec<f32>>>>,
    pub pool: Option<Pool>,
}

/// An input's rows made into what is kept of them (`Embed::pool`): its number in the request, its rows. An error ends the request.
pub type Pool = Box<dyn Fn(usize, Vec<f32>) -> Result<Vec<f32>> + Send>;

impl Embed {
    /// The images of input `i`.
    fn seen(&self, i: usize) -> &[Arc<crate::vision::Image>] {
        self.images.get(i).map_or(&[], |x| x.as_slice())
    }
}

/// An embedding request in the scheduler's queue (`Sched::embed`): when it came, its inputs' rows as their passes give them, and its next input to run.
struct Queued {
    e: Embed,
    at: std::time::Instant,
    rows: Vec<Option<Vec<f32>>>,
    next: usize,
}

/// The longest an embedding input waits for others to fill a pass with it where the operator says no other (`--embed-batch-wait`): none, from a
/// measurement (EmbeddingGemma 2 on an L4, its server on the GPU: a lone request of one input took 4.6 ms with no wait and 6.8 ms with 2 ms; eight
/// clients at once, an input each, 16.7 ms and 15.4 ms for the eight). The inputs that came while a pass ran share the next all the same.
pub const EMBED_WAIT: std::time::Duration = std::time::Duration::ZERO;

/// The tokens of a counted reply (`sampler::Params::counted`) the scheduler makes before the request has counted them: the token of the step that runs as
/// the count passes its budget, and the one already made when it does. A sequence that many ahead of its count is left out of the steps (`held`) until the
/// count reaches it, so a stop the count sets is seen within this many tokens of the piece that set it, however late the request's thread runs.
pub const AHEAD: usize = 2;

/// The longest a counted reply's sequence waits for its count (`held`) before it is ended with an error: the count is made by the request's own thread a token
/// at a time, so a count that has not moved for this long is a thread that has gone or is stuck, and the sequence would otherwise hold its place and its
/// cache for ever.
pub const HELD_MOST: std::time::Duration = std::time::Duration::from_secs(30);

/// Sequence `s` is left out of the next step: its reply is counted, and `AHEAD` of its tokens (with `flying`, its token in the step in flight) are not yet.
/// What a copy of an adapter into a GPU slot is charged to the key whose request made it (`Sched::charge_switch`), in prompt tokens: a copy of a
/// rank-512 adapter of a small model took 17 ms on an RTX 4080 SUPER, the time of a prompt of a couple of thousand tokens there.
const ADAPTER_SWITCH: i64 = 2048;

fn held(s: &Seq, flying: usize) -> bool {
    s.reply.params.counted.as_ref().is_some_and(|c| s.generated + flying >= c.load(std::sync::atomic::Ordering::Acquire) + AHEAD)
}

struct Seq {
    id: u64,
    out: Sender<Ev>,
    abort: Arc<AtomicBool>,
    resumed: Arc<AtomicU32>,
    cached: Arc<AtomicU32>,
    created: Arc<AtomicU32>,
    scope: u64,
    pin: u32,
    /// `Submit::priority`, `Submit::key`.
    priority: i32,
    key: u64,
    /// Its prompt tokens not found in the cache as the scheduler last looked (`Sched::look`; None: not looked yet): the queue's uncached tokens, and what a
    /// cache-aware order and the fairness among keys read.
    uncached: Option<usize>,
    reply: Reply,
    greedy: bool,
    sampler: Sampler,
    /// Its thinking, followed where the request gives its marks (`Thinking`).
    think: Option<Think>,
    /// The prompt and what has been chosen so far. While decoding, the last token is the one the next step takes (its keys and values are not in the cache yet).
    tokens: Vec<u32>,
    /// The prompt's tokens (the first of `tokens`), and its images in order (`Submit::images`), told to the step each time the sequence takes a slot.
    prompt: usize,
    /// What the prompt shows beside its token ids: its images (`ModelStep::shown`).
    shown: Vec<Shown>,
    /// The request's whole prompt in tokens: `prompt`, and the tokens after its first whose log-probabilities are read a step each (`scoring`, as
    /// submitted). Told to the step each time the sequence takes a slot (`ModelStep::prompt_len`).
    asked: usize,
    images: Vec<Arc<crate::vision::Image>>,
    generated: usize,
    pages: Vec<i32>,
    /// Tokens whose keys and values are in the pages.
    done: usize,
    /// The prompt's tokens the last progress event said were done (`tell`).
    told: usize,
    /// Full pages given to the cache (a slot step that finds blocks by name: full blocks told to it), and the name of the last (`kv::block_hash`; the scope's root with none).
    published: usize,
    chain: u128,
    /// The names of the full blocks its tokens but the last begin with, once a slot step that finds blocks by name has asked for them (worked out once while it waits).
    head_names: Option<Vec<u128>>,
    prefilling: bool,
    /// Times a step of this sequence was taken back for a lost block, and the sequences that must have ended before it runs again (they were running when it lost one).
    tries: u32,
    after: Vec<u64>,
    /// Hit twice while others ran: it runs alone next (nothing else is let in until it ends).
    solo: bool,
    /// Sent back for room with its cache copied to the host (`ModelStep::swap_out`): the ticket it is copied back by; its `done`, `published` and `prefilling` are as they were.
    swapped: Option<u64>,
    /// When it was sent to the scheduler and when its last token was written (the metrics' first-token and between-token times).
    began: std::time::Instant,
    last_token: Option<std::time::Instant>,
    /// When it was first let in to run (None: it has not run yet): the operator's running bound is from here, the waiting bound from `began` until then.
    ran: Option<std::time::Instant>,
    /// The sequence's clock for its trace (queue, prompt pass, decode).
    trace: crate::otel::Clock,
    /// The prompt's tokens still to be read a step at a time where the request asks for the prompt's log-probabilities (`Params::prompt_logprobs`, #576): its
    /// prompt pass runs its first token alone, and each step after stands for the next of these (not drawn), its log-probability and the likeliest at that place
    /// read from the model's row as a reply's token's are and sent as an `Ev::Lp`, until the prompt is read and the reply begins. A prompt read so is read whole:
    /// a cached block holds no logits. Empty where the prompt's own passes make them (`scored`).
    scoring: VecDeque<u32>,
    /// The prompt's log-probabilities asked for and made in its own passes (`ModelStep::score`): how many of them were sent (its tokens' after the first, in
    /// order), until the prompt has run; None: not asked for, had already, or read a step each (`scoring`). Until then it takes nothing from the cache, and a
    /// sequence sent back to wait on the way runs its prompt again and sends those it has not sent.
    scored: Option<usize>,
    /// Exact replies and prompts one a pass (`Sched::replay`): the tokens it had written when it was sent back to run again, read again a step each after its prompt, each standing for its
    /// step's sample (not drawn, not sent, not counted: the request has them), so that their keys and values are a decode step's as they were. Empty otherwise.
    replay: VecDeque<u32>,
    /// The places of its tokens, for the lookup of its drafts, and what the tokens looked up were worth so far (`Sched::guess`).
    index: crate::draft::Index,
    trust: crate::draft::Trust,
    /// The tokens the step's draft head guessed to follow its first so many (`Sched::follow`), with their chances where it says them, and the guesses of their block (`draft::Guess::block`): of no use once
    /// it has more.
    ahead: (usize, Vec<u32>, Vec<f32>, usize),
    /// What a lookup in its own text found to follow its first so many, beside a draft head (`Sched::copied`).
    copy: (usize, crate::draft::Guess),
    /// How many of its draft head's guesses were kept, by the length of their blocks (`draft::Lengths::place`), and the steps on end in which none was worth its row (`Sched::heads_ask`): after `SILENT` of them the head does not read this sequence's
    /// rows any more, so it guesses nothing for it from then on.
    kept: [crate::draft::Kept; crate::draft::LENGTHS],
    silent: usize,
    /// How often its tokens begin to be guessed right, by which a step of it is launched ahead or not (`Sched::guessable`).
    starts: crate::ahead::Starts,
    /// The tokens from its first whose blocks may be named and whose start a request may share: all of them, or with exact replies its prompt's (`prompt`).
    nameable: usize,
    /// Where its question ends, near enough (`question_end`); 0: nowhere to keep.
    question: usize,
    /// When it was let in, by the host store's clock: the use its blocks have (`Named::used`). 0 where the store has no place for them (`Sched::host_used`).
    used: u64,
    /// When a step first found no GPU memory while it ran (`Sched::squeeze`): it waits for memory until MEMORY_PATIENCE after it.
    short: Option<std::time::Instant>,
    /// When it was last sent back for room (`Sched::preempt`), until its next token is sent (`Stats::paused`).
    paused: Option<std::time::Instant>,
    /// Since when a counted reply has waited for its count (`held`), where it waits now (`Sched::count_late`).
    held_since: Option<std::time::Instant>,
    /// Of a model that writes in blocks: the block it is on (`Sched::block_round`). It stands while the sequence waits, whose tokens it turns on alone.
    writer: Option<crate::denoise::Writer>,
}

/// The least tokens of a scored prompt's piece beside rows that decode, whatever its head took before (`Sched::score_part`): a slow pass starves no prompt. A shorter
/// piece, a prompt's last, does not say how much of a long one its head takes.
const SCORED_LEAST: usize = 128;

/// The whole eighths of a pass of `took` that are left without the `head` of it, 1 at least.
fn eighths_without(head: f64, took: f64) -> usize {
    ((8.0 * (1.0 - head / took.max(1.0))) as usize).clamp(1, 8)
}

/// The tokens of a waiting sequence the cache may be asked for: all but its last, which is run for its logits. None while its prompt is to be read for its
/// log-probabilities in its own passes (`Seq::scored`): a cached block holds no logits.
fn head_of(s: &Seq) -> &[u32] {
    match s.scored {
        Some(_) => &[],
        None => &s.tokens[..s.tokens.len().saturating_sub(1)],
    }
}

/// Whether a sequence's next sample is read for log-probabilities (its reply's, or its prompt's while it is read a token a step).
fn reads_lp(s: &Seq) -> bool {
    s.reply.logprobs.is_some() || !s.scoring.is_empty()
}

/// Whether a sequence may be drafted: not one that asks for log-probabilities or a least length (a round reads no row's whole logits), nor one whose thinking has
/// a budget (the closing mark is put a token a step), nor a counted reply (`AHEAD`: a round makes several tokens at once), nor one whose request turned drafting
/// off (`Params::no_draft`), nor one with an adapter (a verify pass runs the model's own weights).
fn draftable(s: &Seq) -> bool {
    let p = &s.reply.params;
    !(reads_lp(s) || p.no_draft || s.reply.adapter != 0 || p.min_tokens > 0 || p.counted.is_some() || p.thinking.as_ref().is_some_and(|t| t.budget.is_some()))
}

/// Whether a sequence's row may carry drafts in a step of several (`ModelStep::rides`): a drafted one whose draws all see the model's own rows. What a request puts
/// on its rows (penalties, a grammar) turns on the tokens before each, so the rows of its drafts would each wait for the draw before; and a sequence that reads
/// again what it wrote (`Seq::replay`) reads it a step each. `masked`: the step puts masks on its rows (`Sched::masks_rides`), and the masks behind a grammar's guesses are the grammar's to make
/// before any of them is chosen.
/// `counted`: the host chooses the tokens of the rows, each asked for with what the penalties change there (`Sched::counts_ride`), which the guesses before it say (`Sampler::counted_ahead`).
fn rides(s: &Seq, (masked, counted): (bool, bool)) -> bool {
    draftable(s) && s.replay.is_empty() && (!s.sampler.changes() || masked && s.sampler.guided() || counted && s.sampler.counted())
}

/// Whether the draft head's guesses for `s` are checked by what they were drawn from (`Sampler::by_ratio`). Which of them ride is then chosen by nothing that turns on the tokens guessed, not even by how
/// sure the head is of each: the rule holds for a guess as it was drawn, and those the head is sure of would not be that.
fn by_ratio(s: &Seq) -> bool {
    !s.greedy && s.sampler.by_ratio()
}

/// A finished sequence kept in its slot (a slot step that `keeps`): the tokens whose keys and values, and states, the slot holds.
struct Kept {
    slot: i32,
    tokens: Vec<u32>,
    shown: Vec<Shown>,
    /// The scope of the request that left it (`Submit::scope`): a request of another scope does not go on in it.
    scope: u64,
    /// Held before the others until then (`Submit::pin`).
    pinned: Option<std::time::Instant>,
    /// The tokens of its start that another request of its scope was seen to begin with (0: none): a prefix conversations share, a system prompt's, which
    /// outlives the tails of old answers (`victim`).
    shared: usize,
}

/// The kept sequence that gives its slot, of `kept` (oldest first; each one's tokens, scope, shared start and whether it may go: not spared, not held by a
/// request's pin): what a prefix is for decides before age, as mlx-lm's prompt cache evicts an answer's cache before a system prompt's. The oldest whose
/// going loses only its own tail (no start that requests share, or one that another kept sequence of its scope holds too); with none such, the oldest
/// that may go. None: none may.
fn victim(kept: &[(Text, u64, usize, bool)]) -> Option<usize> {
    let tail_only = |i: usize| {
        let (tokens, scope, shared, _) = kept[i];
        shared == 0 || kept.iter().enumerate().any(|(j, o)| j != i && o.1 == scope && common(tokens, o.0) >= shared)
    };
    let may: Vec<usize> = (0..kept.len()).filter(|&i| kept[i].3).collect();
    may.iter().copied().find(|&i| tail_only(i)).or(may.first().copied())
}

/// The fewest tokens of a kept sequence a request must begin with to go on in its slot. It must also begin with half of what the slot holds: a kept conversation is not cut down for
/// the few tokens every prompt of a template begins with, nor for a system prompt that another conversation shares, unless that is most of it.
const KEEP_LEAST: usize = 32;

/// The tokens at the end of a question's prompt that the next prompt may not begin with: the reply's opening, whose thinking a template opens in one and closes in the other.
const OPENING: usize = 8;

/// The place near the end of a question's prompt of `n` tokens at which a recurrent model's states are kept for the next question: the last whole block before the reply's
/// opening. 0: none, where the step keeps no states (`every` 0) or the prompt is no longer than the spacing of its boundaries: reading that again is one pass, as keeping
/// the place is.
fn question_end(n: usize, every: usize) -> usize {
    if every == 0 || n <= every {
        return 0;
    }
    n.saturating_sub(OPENING) / PAGE * PAGE
}

/// A request's cache scope (`Submit::scope`) with its adapter (`Reply::adapter`): the same where it has none, as an adapter's keys and values are not the base model's.
fn adapter_scope(scope: u64, adapter: u32) -> u64 {
    if adapter == 0 {
        return scope;
    }
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (scope, "lora", adapter).hash(&mut h);
    h.finish() | 1
}

/// Tokens and what they show (`kv::Shown`).
type Text<'a> = (&'a [u32], &'a [Shown]);

/// The tokens `a` and `b` both begin with, each showing the same.
fn common(a: Text, b: Text) -> usize {
    let ids = a.0.iter().zip(b.0).take_while(|(x, y)| x == y).count();
    ids.min(shown_apart(a.1, b.1))
}

impl Kept {
    fn text(&self) -> Text<'_> {
        (&self.tokens, &self.shown)
    }
}

impl Seq {
    /// Its first `n` tokens, and what they show.
    fn text(&self, n: usize) -> Text<'_> {
        (&self.tokens[..n.min(self.tokens.len())], &self.shown)
    }

    /// The names of the full blocks `tokens` begins with, its own first ones.
    fn names_of(&self, tokens: &[u32]) -> Vec<u128> {
        block_names(block_root(self.scope), tokens, &self.shown)
    }

    /// `n` of its prompt's tokens were in the cache as it is let in: told to the request, the first time (one sent back to wait finds its own tokens again, which it ran).
    fn found(&self, n: usize) {
        if self.resumed.load(Relaxed) == 0 {
            self.cached.store(n as u32, Relaxed);
        }
    }
}

/// What a sampled row of a step asks of it beside its candidates (`ModelStep::draws`): nothing, the total of its draw's weights at a temperature (`Sampler::total_need`, of the
/// row its draw sees), or the model's row's sum of exponentials at temperature 1 (its log-probabilities').
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Sum {
    None,
    Total(f32),
    Lse,
}

/// What a draw reads of a pass's sampled rows (`draw_row`): a backend's step (`Step`), or a split's last stage (src/dynamic/split.rs). The methods are
/// `ModelStep`'s of these names.
pub trait Rows {
    fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>>;
    fn processed(&mut self, row: usize) -> bool;
    fn remake(&mut self, row: usize, proc: Option<crate::sampler::Proc>) -> bool;
    fn total(&mut self, row: usize, max: f32, temperature: f32) -> Option<u64>;
    fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins>;
    fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>>;
    fn logits(&mut self, row: usize) -> Result<Vec<f32>>;
}

/// A backend's step as the rows a draw reads.
pub struct Step<'a>(pub &'a mut dyn ModelStep);

impl Rows for Step<'_> {
    fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
        self.0.top(row)
    }
    fn processed(&mut self, row: usize) -> bool {
        self.0.processed(row)
    }
    fn remake(&mut self, row: usize, proc: Option<crate::sampler::Proc>) -> bool {
        self.0.remake(row, proc)
    }
    fn total(&mut self, row: usize, max: f32, temperature: f32) -> Option<u64> {
        self.0.total(row, max, temperature)
    }
    fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        self.0.bins(row, q)
    }
    fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
        self.0.tokens(row, q, cap)
    }
    fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
        self.0.logits(row)
    }
}

/// Row `row` of a pass's rows as the GPU's view of it (`sampler::View`): its candidates, total, bins, tokens and a token's logit, of the row its draw sees.
pub struct StepView<'a> {
    pub be: &'a mut dyn Rows,
    pub row: usize,
}

impl crate::sampler::View for StepView<'_> {
    fn cands(&mut self) -> Option<Vec<(u32, f32)>> {
        self.be.top(self.row)
    }
    fn total(&mut self, max: f32, temperature: f32) -> Option<u64> {
        self.be.total(self.row, max, temperature)
    }
    fn bins(&mut self, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
        self.be.bins(self.row, q)
    }
    fn tokens(&mut self, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
        self.be.tokens(self.row, q, cap)
    }
}

/// The token the sampled row `row` of `be`'s last pass stands for, drawn by `s` from what the backend makes of the row on its GPU (`Sampler::sample_view`: of the row with the
/// request's changes put on it where `s` changes it, which `procs` or `remake` asked for), else from the row read (`Sampler::sample`); and whether it read it
/// (`sampler::DRAWS` counts both). Every route draws here: one GPU's scheduler and reply, a split's last stage, the group's first GPU.
pub fn draw_row(be: &mut dyn Rows, row: usize, s: &mut Sampler) -> Result<(u32, bool)> {
    use crate::sampler::DRAWS;
    let seen = be.top(row).is_some() && be.processed(row) == s.changes();
    if let Some(t) = if seen { s.sample_view(&mut StepView { be: &mut *be, row }) } else { None } {
        DRAWS[1].fetch_add(1, Relaxed);
        return Ok((t, false));
    }
    DRAWS[0].fetch_add(1, Relaxed);
    Ok((s.sample(&be.logits(row)?), true))
}

/// `draw_row` of a row whose candidates are made again first, of the row the draw sees now (`Rows::remake`: a drafted row, after the rows before it changed the request's
/// penalties).
pub fn draw_row_again(be: &mut dyn Rows, row: usize, s: &mut Sampler) -> Result<(u32, bool)> {
    if be.top(row).is_some() {
        be.remake(row, s.proc());
    }
    draw_row(be, row, s)
}

/// The most sequences a step runs at once, on slots or on pages: half of the most rows a step's head has (`dynamic::BLOCK_ROWS`), so that guesses have rows beside them. How many of them a server has is its plan's to say, by the GPU's memory.
pub const MAX_USERS: usize = crate::dynamic::BLOCK_ROWS / 2;

/// Times a sequence's step may be taken back for a lost block before it ends with an error (the extra memory is shared: one that is still lost after this many waits does not fit it).
pub const MAX_TRIES: u32 = 6;

/// The name of how a sequence ended, as the metrics count it.
fn finish_name(f: Finish) -> &'static str {
    match f {
        Finish::Stop => "stop",
        Finish::Length => "length",
        Finish::Stopped => "stopped",
    }
}

/// How the token of a sampled row is chosen by the step it is in, once the token before it is known (`ModelStep::choose`): what the request changes on the row then, and its draw. Neither: the row's largest
/// logit, which it has already.
#[derive(Clone)]
pub struct Choice {
    pub row: usize,
    pub draw: Option<crate::sampler::Draw>,
    pub proc: Option<crate::sampler::Proc>,
}

/// A step launched and not landed yet (`ModelStep::launch`): the sequences it runs, in its order, for `land` to take its samples to. A sequence that leaves the running ones
/// before then (it ended, or went back to wait) has its id here made 0, so that its row's output is not taken.
struct Flight {
    l: Launched,
    /// The decode rows (their samples are the head's rows 0 on, each row's drafts' after its own).
    rows: Vec<Riding>,
    /// The prompt chunks: sequence, tokens, and whether the chunk ends the prompt (its sample the head's next row after the rows' and the earlier last chunks').
    picks: Vec<(u64, usize, bool)>,
    used: usize,
    /// Its rows' tokens in the KV cache, each row's sequence's length at its step (`ops::Step::decode_kv_tokens`).
    kv: u64,
    t: std::time::Instant,
    t0: f64,
    /// How long its launch took the host (the trace says it).
    launched: std::time::Duration,
    /// Whether every sequence that samples in it takes the token the step chose (its largest logit, or a draw the step made itself: `ModelStep::draw_rows`; no
    /// log-probabilities): the next step can then read the tokens on the GPU and be launched before this one lands.
    on_device: bool,
    /// Whether the step made its rows' draws: the samples of the rows that draw are their tokens.
    drawn: bool,
    /// The head rows whose tokens wait for the landing of the step before, each with its sequence (`Sched::choose_late`): what their requests change on them turns on the tokens of that one.
    late: Vec<(usize, u64)>,
    /// What the draft head does with its rows.
    how: Following,
}

impl Flight {
    /// What sequence `id` has in the step: its tokens there, and the head row of its sample (a decode row's, or its prompt's last chunk's).
    fn of(&self, id: u64) -> (usize, Option<usize>) {
        if let Some(r) = self.rows.iter().position(|x| x.id == id) {
            return (1, Some(heads(&self.rows[..r])));
        }
        let mut row = heads(&self.rows);
        for &(x, n, last) in &self.picks {
            if x == id {
                return (n, last.then_some(row));
            }
            row += last as usize;
        }
        (0, None)
    }

    /// Sequence `id`'s output not to be taken.
    fn strike(&mut self, id: u64) {
        let ids = self.rows.iter_mut().map(|r| &mut r.id).chain(self.picks.iter_mut().map(|p| &mut p.0)).chain(self.late.iter_mut().map(|l| &mut l.1));
        ids.filter(|x| **x == id).for_each(|x| *x = 0);
    }
}

/// A row that decodes in a round's step: its sequence, the head row of the step in flight whose sample is its token (where it is not had yet), the tokens guessed to
/// follow it, and how many of them the step runs as its drafts (`Row::drafts`).
#[derive(Default)]
struct Riding {
    id: u64,
    after: Option<usize>,
    guess: crate::draft::Guess,
    run: usize,
    /// The guess that was worth less, of a draft head and a lookup that both had one: what it was worth is learnt from the step's tokens as well.
    other: Option<crate::draft::Guess>,
    /// Of a sequence in a grammar (`Sampler::guided`), whether a grammar's mask is on the row behind each of its guesses (`Sampler::procs_ahead`), as many as were to be had: none where the host chooses.
    /// None: a sequence whose rows are the model's own.
    laid: Option<Vec<bool>>,
}

impl Riding {
    fn drafts(&self) -> &[u32] {
        &self.guess.toks[..self.run]
    }
}

/// The rows of a step's head that `rows` take, their drafts' among them.
fn heads(rows: &[Riding]) -> usize {
    rows.iter().map(|r| 1 + r.run).sum()
}

/// The most tokens drafted for a sequence in a step: past seven a guess is seldom kept to its end, and the rows are better given to another sequence's first.
const DRAFT_MOST: usize = 7;
/// The same beside a draft head for a server's only sequence, where its steps have rows for them (`ModelStep::draft_rows`).
const COPY_MOST: usize = crate::dynamic::EXACT_ROWS - 1;

/// The steps on end in which none of a sequence's draft head guesses was worth its row, after which the head reads its rows no more: a stretch of a reply that is hard to guess is shorter.
const SILENT: usize = 64;

/// A trial of plain steps beside a draft head (`HeadWorth::trial`), and all that the head has not read because of it: nothing else keeps rows for later. It begins once (`begin`) and ends once (`end`):
/// when the last of its steps has landed or a prompt comes, and the head then reads the rows (`Sched::read_trial`); or when nothing is sure of the slots any more, and they are dropped. The rows are
/// those of the slots they ran in, so a sequence that leaves its slot has none here from then on. There are two ways out of a slot: `Sched::unrun`, of one sequence, and `Sched::empty_all`, of all.
/// What else is read after its step by the slot it ran in, for who keeps more: the backend's rows for the head (`Follows` in dynamic/follow.rs: those of the step that landed, of the steps of a trial,
/// and the guesses of a pass still behind its step), the tokens those guesses are held against (`Seq::ahead`), and the places of the states after a guess (dynamic/places.rs).
#[derive(Default)]
struct Trial {
    /// The steps still to launch.
    steps: usize,
    /// The sequences that ran in the steps that landed: each one's id, the slot it ran in, and the position of its first row there.
    rows: Vec<(u64, i32, usize)>,
}

impl Trial {
    fn begin(&mut self, steps: usize) {
        debug_assert!(self.rows.is_empty(), "a trial begun with rows of another not read");
        self.steps = steps;
    }

    fn on(&self) -> bool {
        self.steps > 0
    }

    fn launched(&mut self) {
        self.steps = self.steps.saturating_sub(1);
    }

    /// One of its steps landed: `ran` as `rows`.
    fn landed(&mut self, ran: impl Iterator<Item = (u64, i32, usize)>) {
        for r in ran {
            if !self.rows.iter().any(|x| x.0 == r.0) {
                self.rows.push(r);
            }
        }
    }

    /// No more of its steps are launched: it ends as the one in flight lands.
    fn cut(&mut self) {
        self.steps = 0;
    }

    /// Sequence `id` is in its slot no more.
    fn gone(&mut self, id: u64) {
        self.rows.retain(|r| r.0 != id);
    }

    /// It is over: the rows not read, for the head to read now or to be dropped.
    fn end(&mut self) -> Vec<(u64, i32, usize)> {
        self.steps = 0;
        std::mem::take(&mut self.rows)
    }
}

/// A round's step as `plan` chose it: the rows that decode and the prompts' chunks.
struct Plan {
    rows: Vec<Riding>,
    picks: Vec<(u64, usize)>,
    used: usize,
}

/// Whether a step that can be launched before the one before it lands (`ModelStep::overlaps`) is, where it pays: GLYD_ENGINE_OVERLAP=0 lands each step before the next is
/// launched (the round as it was).
pub(crate) fn overlap_asked() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GLYD_ENGINE_OVERLAP").is_none_or(|v| v != "0"))
}

/// Whether launching steps ahead is asked for outright (GLYD_ENGINE_OVERLAP=1): whatever it saves, and also beside a profile of each operation (GLYD_PROF=1), which has a replayed graph's times only
/// where no later replay has written over them (src/dynamic/rows.rs `make_lanes`).
pub(crate) fn overlap_forced() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("GLYD_ENGINE_OVERLAP").is_some_and(|v| v == "1"))
}

/// The operator's settings of the scheduler (`Sched::knobs`), each off where it is not set: vLLM's `--max-num-active-seqs` (the sequences let in to run, below
/// `users`, which sizes the step), `--long-prefill-token-threshold` (the most tokens of one prompt in a pass where another sequence is there to wait on it) and
/// `--prefill-schedule-interval` (prompts run in one round of every so many while a sequence decodes), and TensorRT-LLM's `--batch-wait-timeout-ms` (new sequences
/// are let in once as many wait as there are places, or once the first has waited so long). With the threshold, vLLM's `--long-prefill-token-threshold-adaptive`
/// (`fair_share`: the bound is at least an equal share of the pass's prompt tokens among the sequences there, so that long prompts that read together move on
/// together) and `--max-long-partial-prefills` (`max_long`: the most prompts longer than the threshold in one pass; a shorter one goes beside them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Knobs {
    pub max_active: Option<usize>,
    pub long_prefill: Option<usize>,
    pub prefill_interval: Option<u64>,
    pub batch_wait: Option<std::time::Duration>,
    pub fair_share: bool,
    pub max_long: Option<usize>,
}

/// Which prompts' chunks share a pass (`Sched::prefill_step`, `Sched::plan`), the oldest first: chunks of at most `short` tokens each, as many as the pass holds
/// (`ModelStep::prefill_together`: the weights are read once for them all); and a longer chunk where the pass's prompt tokens stay within `shared` in all
/// (`ModelStep::prefill_shared`); and on a GPU whose passes hold several whole prompts any chunk that is the sooner read there than in the next pass (`pays`). The first chunk is always
/// taken, whatever its length; a chunk that does not join ends the pass's prompts (no later one goes before it).
///
/// How many whole prompts go together in a pass, up to the pass's room, is by what a pass costs on the GPU at hand.
#[derive(Clone, Copy)]
struct Together {
    short: usize,
    shared: usize,
    /// The prompt tokens that take as long as a pass's fixed part (`ModelStep::pass_fixed`, `Ahead::fixed`); 0: prompts share by the two bounds alone.
    fixed: f32,
}

impl Together {
    fn of<B: ModelStep>(be: &B, ahead: &crate::ahead::Ahead) -> Together {
        let class = be.pass_fixed();
        Together { short: be.prefill_together(), shared: be.prefill_shared(), fixed: if class > 0 { ahead.fixed(class) } else { 0.0 } }
    }

    /// Whether a chunk of `n` tokens joins the pass that has `picks` (each a sequence and its chunk's tokens), of `used` tokens in all; `wait`: the prompts that are not in it, this one with them.
    fn joins(&self, picks: &[(u64, usize)], used: usize, n: usize, wait: usize) -> bool {
        picks.is_empty() || (n <= self.short && picks.iter().all(|p| p.1 <= self.short)) || used + n <= self.shared || self.pays(picks.len(), n, wait)
    }

    /// Whether `n` more tokens are better read in a pass that has `m` prompts than in the next one, `wait` prompts waiting with them.
    ///
    /// A pass takes a fixed time and its tokens' time. More prompts a pass are fewer passes, which every prompt behind them waits for, the last one for all of them; but each prompt of a pass has its first
    /// token only when the whole pass ends. The mean of the first tokens' times and the last one's together are the least where m (m + 1) prompts' tokens take three times the fixed time of all `m + wait`:
    /// so a few prompts that wait are read one or two a pass, and many of them in fewer and longer passes.
    fn pays(&self, m: usize, n: usize, wait: usize) -> bool {
        (m * (m + 1) * n) as f32 <= 3.0 * (m + wait) as f32 * self.fixed
    }
}

/// The parts of a pass where a long prompt is being read and shorter ones wait behind it: each a prompt (its place in `rests`) and its tokens in the pass, the oldest first.
///
/// `rests` are the tokens each prompt has yet to run, the oldest first; `total` the most prompt tokens of a pass that prompts share (`ModelStep::prefill_shared`), `most` the most
/// prompts. The shorter ones (at most a quarter of what the oldest has yet to run) take up to half of the pass, the least rest first, and the oldest has all the others: at least
/// half of every pass whatever comes, so that no stream of short prompts holds it up for good, and a short prompt never waits for the whole of a long one. None where the oldest
/// ends in the pass, or nothing that much shorter waits, or prompts share no pass: the pass is filled as they came.
fn beside_long(rests: &[usize], total: usize, most: usize) -> Option<Vec<(usize, usize)>> {
    let oldest = *rests.first()?;
    if oldest <= total {
        return None;
    }
    let mut shorter: Vec<usize> = (1..rests.len()).filter(|&k| rests[k] > 0 && rests[k] <= oldest / 4).collect();
    shorter.sort_by_key(|&k| rests[k]); // (a stable sort: the older of two alike goes first)
    let mut parts = vec![(0, total)];
    let mut room = total / 2;
    for k in shorter.into_iter().take(most.saturating_sub(1)) {
        let n = rests[k].min(room);
        if n == 0 {
            break;
        }
        parts.push((k, n));
        parts[0].1 -= n;
        room -= n;
    }
    (parts.len() > 1).then_some(parts)
}

/// The order in which prompts are taken into a pass that holds several whole ones (`Together::pays`), as places in `rests` (the tokens each has yet to run, the oldest first): as they came; but where the
/// oldest goes on past its `part` of the pass, the ones at most a quarter as long go right behind it, the least first, so that none of them waits for the whole of the long ones (as in `beside_long`).
fn behind_long(rests: &[usize], part: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..rests.len()).collect();
    if let Some(&oldest) = rests.first().filter(|&&r| r > part) {
        order[1..].sort_by_key(|&k| if rests[k] <= oldest / 4 { rests[k] } else { usize::MAX });
        // (a stable sort: the older of two alike goes first)
    }
    order
}

/// The most tokens a prompt pass has for the round's decode step to wait on the prompts that are coming in, and the most rounds in a row it does.
const SHORT_PASS: usize = 256;

/// How long nothing is let in after a step found no GPU memory (`Sched::squeeze`), at first: doubled at each such step while the squeeze lasts, up to MEMORY_WAIT_MOST.
const MEMORY_WAIT: std::time::Duration = std::time::Duration::from_millis(250);
const MEMORY_WAIT_MOST: std::time::Duration = std::time::Duration::from_secs(4);
/// A squeeze is over once the steps have had their memory this long: as many sequences run together as before it.
const MEMORY_CLEAR: std::time::Duration = std::time::Duration::from_secs(10);
/// The longest a sequence is sent back to wait for GPU memory: one that memory still holds back this long after it first did ends with MEMORY_TAKEN.
pub const MEMORY_PATIENCE: std::time::Duration = std::time::Duration::from_secs(30);
/// The words a sequence ends with when GPU memory held it back past MEMORY_PATIENCE: answered 503 with `Retry-After`, as a server that is busy.
pub const MEMORY_TAKEN: &str = "another program has taken the GPU memory this request needs: it waited 30 seconds for the memory to be free; try again later";
/// The GPU's free memory under which memory another program holds is taken as wanted: the pools of keys and values are made smaller (`Sched::resize_cache`),
/// to half their share of the plan's bytes at a time, at most once every CACHE_EVERY, down to CACHE_LEAST of them (and never under one sequence's whole
/// context). A step that finds no memory makes them smaller too (`Sched::squeeze`).
pub const CACHE_FREE_LOW: u64 = 512 << 20;
const CACHE_EVERY: std::time::Duration = std::time::Duration::from_secs(5);
pub const CACHE_LEAST: f64 = 1.0 / 16.0;
/// How often the scheduler reads what other programs hold of the GPU (`ModelStep::others_hold`): in its rounds, and while nothing runs (the server's
/// loop waits this long at most for a job, then reads it: `Sched::read_idle`).
pub const MEMORY_READ: std::time::Duration = std::time::Duration::from_secs(1);

/// GPU memory another program took (`Sched::squeeze`): when the squeeze began and when a step last found no memory, nothing let in until `until`, the wait before
/// the next try, and the sequences that may run together until it is over.
#[derive(Clone, Copy, Debug)]
struct Short {
    last: std::time::Instant,
    until: std::time::Instant,
    wait: std::time::Duration,
    cap: usize,
}

/// The scheduler's side of GPU memory other programs take: the squeeze now (None: the steps have their memory), its bounds (the tests' are short), and the last reading.
struct Memory {
    short: Option<Short>,
    wait: std::time::Duration,
    patience: std::time::Duration,
    read_every: std::time::Duration,
    read_at: Option<std::time::Instant>,
    /// The share of its plan's bytes the cache holds (`Sched::resize_cache`; 1.0: all of them) and when it was last made another size; and the bounds the
    /// tests make short: how long after one the next smaller one waits, and the memory the cache is made whole again after.
    share: f64,
    resized_at: Option<std::time::Instant>,
    every: std::time::Duration,
    clear: std::time::Duration,
    /// A development build's GLYD_ENGINE_RESIZE=A,B: the cache made a quarter of its size at round A and whole again at round B, whatever the memory
    /// says (a check that replies run on through both are the replies alone: `usercheck`).
    resize_at: Option<(u64, u64)>,
    /// The cache was made no smaller by its last smaller share (it holds one sequence's whole context and no less): no smaller one is asked until it is
    /// made whole again.
    floor: bool,
    /// The pools were given back and another program took their memory before they were made again (`Sched::remake`): the share they are made at once
    /// there is memory, every second; nothing is let in meanwhile.
    unmade: Option<f64>,
    /// #247: the share of the places it was loaded with the expert cache holds (`Sched::resize_places`; 1.0: all of them), when it was last made another
    /// number, and whether its last smaller share made it no smaller (a token's experts a layer: the KV cache is made smaller next). A development build's
    /// GLYD_ENGINE_PLACES=A,B: the places made a quarter at round A and as many as loaded at round B, whatever the memory says (`usercheck`).
    places: f64,
    places_at: Option<std::time::Instant>,
    places_floor: bool,
    places_rounds: Option<(u64, u64)>,
}
const MAX_SKIPS: u32 = 4;
const MAX_LONG_SKIPS: u32 = 2;

pub struct Sched<B: ModelStep> {
    be: B,
    /// The runtime context its figures and its sequences' counts go to (the process's own unless `in_context` gave another).
    rt: Arc<Context>,
    /// The blocks named in this step, with their tokens, for the cache's events (`Context::kv_events`; empty where they are off).
    kv_out: Vec<crate::kv_events::Event>,
    pager: Pager,
    users: usize,
    waiting: VecDeque<Seq>,
    active: Vec<Seq>,
    /// Sequences being copied back from the host into their slots (`ModelStep::swap_in`): they join `active` when the copy is done, the steps going on meanwhile.
    loading: Vec<Seq>,
    /// How a sequence sent back for room gives its cache up.
    swap: SwapMode,
    /// A check's: every copy back is waited for where it would be asked after (`join_loaded`), so that the same requests take the same steps each time.
    #[cfg(feature = "dev")]
    pub(crate) copies_waited: bool,
    next_id: u64,
    eos: Vec<i64>,
    pub stats: Stats,
    /// Events for the requests, sent in batches by a thread of their own.
    pending: Vec<(Sender<Ev>, Ev)>,
    emit: Sender<Vec<(Sender<Ev>, Ev)>>,
    /// GLYD_ENGINE_TRACE_SCHED: a line to stderr for every step taken back and every request ended for it (to see why), for every prompt pass, and for every step, with the replies in it, the rows it ran and the size of their graph. It changes nothing but the
    /// host's time: a line's printing counts as the host's part of a step, so that steps of less than a millisecond are launched ahead of each other where they would not be without the lines.
    #[cfg_attr(not(feature = "dev"), allow(dead_code))]
    trace: bool,
    /// The tokens of the last prompt pass, and the rounds in a row that gave their decode step up for the prompts that came in (see `tick`).
    pass_tokens: usize,
    skips: u32,
    /// The waiting sequence that holds the adapters' slots for itself (`adapter_block`): (its id, its adapter, its priority, whether it has waited past the
    /// admission's aging bound), set as each admission looks.
    block: Option<(u64, u32, i32, bool)>,
    /// A slot step's free slots, the lowest last (None: the cache is pages).
    free: Option<Vec<i32>>,
    /// A slot step's finished sequences kept in their slots, the oldest first: neither free nor running. A request that begins with one's tokens goes on in its slot; a request that
    /// finds no free slot, or no room, has the oldest emptied.
    kept: VecDeque<Kept>,
    /// Whether finished sequences are kept (a slot step that `keeps`, unless `keeping(false)`).
    keep: bool,
    /// Exact replies (`ModelStep::exact`): a reply is the same bits alone, beside others and going on from the cache. The step computes a prompt's rows and the rows
    /// that decode by different kernels, each the same whatever shares its pass, so what the cache may be gone on from is prompts alone: a finished sequence is kept
    /// cut back to its prompt (`finish`), blocks are named and a running sequence's start shared within its prompt (`Seq::nameable`), and a sequence sent back and
    /// run again reads its prompt as a prompt and what it wrote a step each, as it was first computed (`Seq::replay`).
    exact: bool,
    /// A sequence run again from its tokens reads what it wrote a step each (`ModelStep::replays`: with exact replies, and with prompts one a pass).
    replay: bool,
    /// The step launched and not landed (a step that `overlaps`), and whether the next may be launched before it lands; whether it landed while the next step was planned
    /// (a sequence of it swapped for room: `ensure_pages`), which then plans again.
    flight: Option<Flight>,
    /// A check's texts, from which the sequences that begin one are guessed and not from their own tokens (`knowing`).
    known: Vec<Vec<u32>>,
    /// Beside them, the bits turned over in every token guessed from them (`knowing_wrong`); 0: guessed as they are.
    known_wrong: u32,
    /// For checks: texts from which a sequence's own text is said to offer what follows, beside a draft head (`offering`).
    #[cfg(feature = "dev")]
    offered: Vec<Vec<u32>>,
    /// A check's record of each step launched (`swapcheck`: the same steps run again where nothing is swapped); None: not kept.
    #[cfg(feature = "dev")]
    pub(crate) steps: Option<Vec<StepMade>>,
    /// A check's record of every token chosen, with its sample's logit, by sequence (`recording`): two runs compared logit for logit.
    pub chosen: Option<Vec<(u64, u32, f32)>>,
    /// Beside `chosen`, the tokens it has not: by sequence, how many came of guessing rounds of a sequence's own (`draft_step`), which give tokens and no logits.
    pub chosen_apart: std::collections::BTreeMap<u64, usize>,
    /// A check's record of what the draft head guessed and the tokens it followed (`recording`).
    pub guessed: Option<Vec<(Vec<u32>, Vec<u32>)>>,
    /// A check's record of the whole row of logits each token was chosen from, by sequence, with the routers' choices of that row where the step keeps them
    /// (`recording_rows`): two runs held to a bound row for row where their last bits may part (experts computed on the host).
    pub rows: Option<Vec<(u64, Vec<f32>, Option<Vec<Vec<crate::dynamic::RowRoute>>>)>>,
    /// A check's: a prompt's log-probabilities read a step a token whatever the step can (`scoring_by_steps`).
    score_by_steps: bool,
    /// Whether the log says already why they are read so here (`own_passes`).
    said_scores: bool,
    /// The eighths of a plain prompt's chunk a scored one has beside sequences that decode (`score_pass`): the part of the last scored pass that was not its head on
    /// every row, both timed in that pass, so that such a pass is about as long as a plain one and holds them up about as long; a half until a pass has said.
    score_part: usize,
    /// Whether this round's prompt pass was read for its prompt's log-probabilities (`score_round`): the round's step then takes no other prompt.
    scored_now: bool,
    /// A check's tokens given for the sequences submitted after `forcing`, each sequence's in order, in the place of its step's samples (the first id before
    /// them, and each one's tokens left).
    forced: Option<(u64, Vec<VecDeque<u32>>)>,
    overlap: bool,
    /// The tokens its steps drew themselves (`ModelStep::draw_rows`).
    pub(crate) by_step: u64,
    /// Whether a step chooses the tokens of requests that change their rows too, where it can (`ModelStep::lays_rows`): not with GLYD_ENGINE_LAY_ROWS=0 in a development build.
    lays: bool,
    /// A check's planted fault: nothing is put on such a row, and its token is chosen from the model's own.
    #[cfg(any(feature = "dev", test))]
    lays_nothing: bool,
    /// Another: the rows behind a grammar's guesses have the mask of the row before them.
    #[cfg(any(feature = "dev", test))]
    lays_late: bool,
    /// Whether steps are launched ahead whatever that saves (`overlapping`, GLYD_ENGINE_OVERLAP=1), and not only where it pays (`Sched::ahead_pays`).
    always: bool,
    relanded: bool,
    /// How the drafts that ride in a step's rows are looked up (`ModelStep::rides`); None: no row carries any.
    lookup: Option<crate::draft::PromptLookup>,
    /// How they are looked up beside a draft head's (`ModelStep::rides_beside`).
    copies: Option<crate::draft::PromptLookup>,
    /// The most tokens the step's draft head guesses for a sequence (`ModelStep::head_most`; 0: the step has no head that follows its sequences).
    heads: usize,
    /// How many of its guesses are made a sequence: `heads` for every one (`heads_most`), or as many as pay (`Sched::heads_ask`), by what every sequence kept of them and the times of its passes.
    heads_all: bool,
    heads_kept: [crate::draft::Kept; crate::draft::LENGTHS],
    /// How well the chances the head gives its guesses say what is kept of them, of the replies that take the likeliest token and of those that draw it, and whether it gave any after the last step. As
    /// `heads_kept` by the length of the blocks they were made in.
    heads_sure: [[crate::draft::Sure; 2]; crate::draft::LENGTHS],
    heads_say: bool,
    /// A check's planted fault (a development build's GLYD_ENGINE_HEAD_TRUSTED=1): a guess that is not the model's token counts as kept, so that the rows behind it stand on another text than the reply's.
    heads_trusted: bool,
    /// When the head's next passes, of one sequence, make no further guess (`ModelStep::head_halts`); None: they make as many as are asked.
    halt: Option<crate::draft::Halt>,
    /// The chances are left out (`Sched::heads_by_place`).
    heads_mute: bool,
    heads_pace: crate::draft::HeadPace,
    /// How long the blocks are that a head guesses in, and the guesses of those that made the guesses of the step to come (0: none ran, or the length is not chosen).
    lengths: crate::draft::Lengths,
    block_ran: usize,
    /// For a test: what a round takes beside `heads_price` by the guesses of its blocks.
    #[cfg(test)]
    block_price: Option<fn(usize) -> f32>,
    /// Whether the head is worth following at all, and the trial of plain steps that says so.
    worth: crate::draft::HeadWorth,
    trial: Trial,
    /// The last landing of a step of rows that decode alone, and whether the head read its rows: the time from it to the next one's is a round's.
    round_from: Option<(std::time::Instant, bool)>,
    /// The time of the draft head's pass after the last step that landed (0: none ran), which is in the round of the step to come.
    passed: u64,
    /// For checks: no guess while a prompt waits or is read (`Sched::heads_wait`).
    heads_wait: bool,
    /// For checks: what a round with the draft head takes beside its step, by its sequences, as a share of their plain step, whose time is `pace`'s own (`Sched::heads_priced`).
    heads_price: Option<fn(usize) -> f32>,
    /// The times of the steps of rows that decode, by their rows: what a draft's row costs.
    pace: crate::draft::Pace,
    /// The host's part of a step and the time of the passes that hold prompts, by which the next step is planned while one runs (`spare`, `guessable`); when the last step
    /// landed, and the host's work since its samples were read that was not the next step's.
    ahead: crate::ahead::Ahead,
    landed: Option<std::time::Instant>,
    wrote: std::time::Duration,
    /// The host store of KV pages (src/kv_host.rs, #569): the one place they are kept off the GPU, the host tier's blocks by name (where `host` is on) and the
    /// images of the sequences swapped for room (`ModelStep::swap_out`), within one limit. Dropped after the step (`be`), whose copies read and write it.
    store: crate::kv_host::HostPages,
    /// The host tier of KV pages (`host_tier`; None: off).
    host: Option<HostTier>,
    /// The rooms open for blocks other engines send (`kv_reserve`), by their numbers.
    rooms: std::collections::HashMap<u64, Room>,
    /// The operator's settings (`knobs`), and the rounds that ran a step (`Knobs::prefill_interval` counts them).
    knobs: Knobs,
    rounds: u64,
    /// GPU memory other programs take while it serves (`squeeze`, `read_memory`).
    memory: Memory,
    /// The fairness among keys (`ops::Admission::keys`), and the priorities the metrics have labels for (`ops::Admission::label_of`).
    fair: Fair,
    labels: Vec<i32>,
    /// The longest a counted reply waits for its count (`HELD_MOST`; a test's shorter).
    held_most: std::time::Duration,
    /// The embedding requests that wait for a pass (`embed`, `embed_round`), in the order they came.
    embeds: VecDeque<Queued>,
    /// A test's work between the room a step's rows are given and the rows it runs (where a request's thread may count a token).
    #[cfg(test)]
    between: Option<Box<dyn FnMut() + Send>>,
}

/// Deficit round robin among the API keys that wait (Dynamo's router's, `ops::KeyPolicy`): each key a flow with a deficit of tokens, in a ring the scheduler
/// visits from its cursor (the front). A key whose deficit covers its head request's cost has it let in without more credit; else it is given a quantum
/// (`ops::FAIR_QUANTUM` times its weight) and has it let in where that covers it; a ring that lets none in gives every key the rounds the first of them needs at
/// once (no loop a round at a time). A request costs its prompt tokens not found in the cache when it is let in, and each token it makes as it is made (the
/// deficit may go below 0: the key waits its rounds). A key with nothing waiting keeps no credit (a debt it keeps), and goes once nothing of it runs either.
#[derive(Default)]
struct Fair {
    deficit: std::collections::HashMap<u64, i64>,
    ring: VecDeque<u64>,
    /// The key let in last: it keeps the cursor while its deficit covers its next request, else goes to the back without another quantum.
    last: Option<u64>,
}

impl Fair {
    /// The key whose head request is let in next, of `heads` (each key that has one waiting, its cost, its weight): a key not in the ring yet joins at the back.
    fn choose(&mut self, heads: &[(u64, i64, i64)]) -> Option<u64> {
        if heads.is_empty() {
            return None;
        }
        for &(k, _, _) in heads {
            if !self.ring.contains(&k) {
                self.ring.push_back(k);
            }
        }
        let head = |k: u64| heads.iter().find(|h| h.0 == k).copied();
        // (the key let in last that cannot pay for its next: its turn is over)
        if let Some(k) = self.last.take() {
            if self.ring.front() == Some(&k) && head(k).is_some_and(|(_, cost, _)| self.deficit.get(&k).copied().unwrap_or(0) < cost) {
                self.ring.rotate_left(1);
            }
        }
        for _ in 0..2 {
            for i in 0..self.ring.len() {
                let k = self.ring[i];
                let Some((_, cost, w)) = head(k) else { continue };
                let d = self.deficit.entry(k).or_insert(0);
                if *d < cost {
                    *d += crate::ops::FAIR_QUANTUM * w;
                }
                if *d >= cost {
                    self.ring.rotate_left(i);
                    self.last = Some(k);
                    return Some(k);
                }
            }
            // (no key could pay: as many rounds at once as the first that can needs, each key's credit by its weight)
            let rounds = heads
                .iter()
                .map(|&(k, cost, w)| {
                    let (need, q) = ((cost - self.deficit.get(&k).copied().unwrap_or(0)).max(0), crate::ops::FAIR_QUANTUM * w);
                    (need + q - 1) / q
                })
                .min()
                .unwrap_or(0);
            for &(k, _, w) in heads {
                *self.deficit.entry(k).or_insert(0) += rounds * crate::ops::FAIR_QUANTUM * w;
            }
        }
        // (not reached: the rounds given make the first key that needed fewest able to pay)
        heads.first().map(|h| h.0)
    }

    /// `tokens` charged to the key `k`.
    fn charge(&mut self, k: u64, tokens: i64) {
        *self.deficit.entry(k).or_insert(0) -= tokens;
    }

    /// The keys with nothing waiting (`waiting` says which do) keep no credit, and those with nothing running either (`alive`) leave the ring and their deficit.
    fn settle(&mut self, waiting: &[u64], alive: &[u64]) {
        for (k, d) in self.deficit.iter_mut() {
            if !waiting.contains(k) {
                *d = (*d).min(0);
            }
        }
        self.deficit.retain(|k, _| waiting.contains(k) || alive.contains(k));
        self.ring.retain(|k| waiting.contains(k));
    }
}

/// The key (`Submit::key`) of the prompts an engine reads for another (src/server/apart.rs): they take turns among the keys as one key's do, and are counted
/// to none here, for the engine that writes the answers charges the request's own.
pub const FOR_ANOTHER: u64 = u64::MAX;

/// Room kept in the host tier for a prompt's blocks that another engine reads (`Sched::kv_reserve`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Space {
    pub room: u64,
    /// The prompt's blocks to be read: from the block `from` (those before are held here) up to the block `upto`.
    pub from: usize,
    pub upto: usize,
    /// The most bytes of one of them, and of all.
    pub block_bytes: usize,
    pub bytes: u64,
    /// This engine's form of its blocks (`ModelStep::host_form`).
    pub form: String,
}

/// An open room: the bytes kept free still, the names of the prompt's blocks and how many were held here before, the blocks in the tier that stay while it is
/// open, and the stop flag of the sequence it was given to.
struct Room {
    /// The priority and the key of the request it is for (`Submit`'s).
    who: (i32, u64),
    /// The tokens of the blocks that came, until they are charged to that key: as its sequence is let in, or as the room closes without.
    owed: usize,
    bytes: u64,
    keys: Vec<u128>,
    from: usize,
    pinned: Vec<u128>,
    seq: Option<Arc<AtomicBool>>,
}

/// The scheduler's host tier of KV pages (its blocks by name in the store, `Sched::store`): the bytes a block takes there, and the rates of the copies the scheduler
/// makes itself (shared pages' blocks: `spill`, `copy_back`; a slot step's are its own, `ModelStep::host_copies`), which a copy back is priced at.
struct HostTier {
    bytes: usize,
    rates: crate::kv_host::Rates,
    /// A slot step's blocks named to it (`ModelStep::name`) while it finds them by those names: each one's parent, whether it holds a reply's tokens and its tokens,
    /// for the store and the cache's events when the step copies it to the host as it lets it go (`ModelStep::host_spilled`). Each goes as the step says it no
    /// longer finds the name (`ModelStep::take_removed`), or, where the step still owes the block's copy then (`ModelStep::host_owes`), when it comes (`late`).
    named: std::collections::HashMap<u128, Named>,
    late: std::collections::HashMap<u128, Named>,
    /// The store is ordered by whole conversations, the one asked for longest ago first (`Sched::host_used`): on a model a layer group of which slides (`ModelStep::slides`), where a conversation
    /// without its last blocks is found no more. On the others every part of a conversation's start is found, and the store takes the deepest blocks of all that was kept between two copies back.
    whole: bool,
    /// When the rates are measured again, where copies back are declined for their price (`Sched::price_again`).
    again: crate::kv_host::Again,
}

/// A slot step's named block, as the host tier keeps it (`HostTier::named`).
struct Named {
    parent: Option<u128>,
    reply: bool,
    toks: [u32; PAGE],
    /// How many blocks come before it, and when a request last asked for a conversation that goes over it (`HostPages::clock`): what the store orders it by, however long after that its copy comes.
    depth: u32,
    used: u64,
}

/// A scheduler that goes (a check's between its runs, a server's at its end) has the copies of its sequences off the GPU finished and their images let go
/// first: the step may outlive it (an engine lent to it), and the images are the store's memory, which goes with the scheduler.
impl<B: ModelStep> Drop for Sched<B> {
    fn drop(&mut self) {
        for s in &self.loading {
            let _ = self.be.swap_ready(s.pages[0], true, &mut self.store);
        }
        for s in &self.waiting {
            if let Some(t) = s.swapped {
                self.be.swap_drop(t, &mut self.store);
            }
        }
    }
}

impl<B: ModelStep> Sched<B> {
    /// A scheduler for up to `users` sequences at a step (the caller's: a plan's users), 1 to MAX_USERS, at most a slot step's slots (their rooms are what the
    /// memory holds); on pages the pages hold what they hold, a sequence that does not fit waiting its turn.
    pub fn new(be: B, users: usize) -> Sched<B> {
        let slots = be.slots();
        let pager = Pager::new(if slots.is_some() { 0 } else { be.pages() });
        let users = match slots {
            Some(k) => users.min(k).clamp(1, MAX_USERS),
            None => users.clamp(1, MAX_USERS),
        };
        let eos = be.eos();
        // (the host store: room for the step's images where it swaps, none for blocks by name until the tier is on, `host_tier`)
        let store = match be.swap_memory() {
            Some((room, make)) => crate::kv_host::HostPages::new(0).with_images(room, crate::kv_host::SEGMENT, make),
            None => crate::kv_host::HostPages::new(0),
        };
        let keep = slots.is_some() && be.keeps();
        let (exact, replay) = (be.exact(), be.replays());
        let overlap = be.one_step() && be.overlaps() && overlap_asked() && !exact;
        let lookup = if be.one_step() { be.rides() } else { None };
        let copies = if be.one_step() && be.head_most() > 0 { be.rides_beside() } else { None };
        let between = be.steps_between();
        let whole_blocks = be.blocks().is_some();
        let (heads, one_pass) = (if be.one_step() { be.head_most() } else { 0 }, be.head_pass_fixed());
        let lengths = if heads > 0 { be.head_lengths() } else { Vec::new() };
        let (emit, batches) = std::sync::mpsc::channel::<Vec<(Sender<Ev>, Ev)>>();
        std::thread::spawn(move || {
            for batch in batches {
                for (to, ev) in batch {
                    let _ = to.send(ev);
                }
            }
        });
        Sched {
            pending: Vec::new(),
            emit,
            be,
            rt: Context::current(),
            kv_out: Vec::new(),
            pager,
            users,
            waiting: VecDeque::new(),
            active: Vec::new(),
            loading: Vec::new(),
            // (a development build's GLYD_ENGINE_SWAP: 0 recompute only, as before; 1 swap wherever the step can)
            #[cfg(feature = "dev")]
            copies_waited: false,
            swap: match crate::tune!("GLYD_ENGINE_SWAP").as_deref() {
                // (a sequence written in blocks is run again from its tokens: a swap's room is counted a token at a time)
                _ if whole_blocks => SwapMode::Never,
                Some("0") => SwapMode::Never,
                Some("1") => SwapMode::Always,
                _ => SwapMode::ByCost,
            },
            next_id: 0,
            eos,
            stats: Stats::default(),
            trace: crate::tune!("GLYD_ENGINE_TRACE_SCHED").is_some(),
            pass_tokens: 0,
            skips: 0,
            block: None,
            free: slots.map(|k| (0..k as i32).rev().collect()),
            kept: VecDeque::new(),
            keep,
            exact,
            replay,
            flight: None,
            #[cfg(feature = "dev")]
            steps: None,
            chosen: None,
            chosen_apart: Default::default(),
            guessed: None,
            known: Vec::new(),
            known_wrong: 0,
            #[cfg(feature = "dev")]
            offered: Vec::new(),
            rows: None,
            // (GLYD_SCORE_STEPS=1, a development build's: a prompt's log-probabilities read a token a step, so that the products of a few rows are what is scored)
            score_by_steps: crate::tune!("GLYD_SCORE_STEPS").as_deref() == Some("1"),
            said_scores: false,
            score_part: 4,
            scored_now: false,
            forced: None,
            overlap,
            by_step: 0,
            lays: crate::tune!("GLYD_ENGINE_LAY_ROWS").as_deref() != Some("0"),
            #[cfg(any(feature = "dev", test))]
            lays_nothing: false,
            #[cfg(any(feature = "dev", test))]
            lays_late: false,
            always: overlap_forced(),
            relanded: false,
            lookup,
            copies,
            heads,
            // (a development build's GLYD_ENGINE_EVERY_GUESS=all: every guess of the head at any number of users, whatever the steps' times say, to hold the choice by them against it)
            heads_all: crate::tune!("GLYD_ENGINE_EVERY_GUESS").as_deref() == Some("all"),
            heads_kept: Default::default(),
            heads_sure: Default::default(),
            heads_say: false,
            halt: None,
            heads_trusted: crate::tune!("GLYD_ENGINE_HEAD_TRUSTED").as_deref() == Some("1"),
            heads_mute: false,
            heads_pace: crate::draft::HeadPace::by_passes(one_pass, &lengths)
                .after(crate::tune!("GLYD_ENGINE_HEAD_TRIES").and_then(|x| x.parse().ok()).unwrap_or(1)),
            lengths: crate::draft::Lengths::new(lengths).asked(),
            block_ran: 0,
            #[cfg(test)]
            block_price: None,
            worth: Default::default(),
            trial: Trial::default(),
            round_from: None,
            passed: 0,
            heads_wait: false,
            heads_price: None,
            pace: if heads > 0 { crate::draft::Pace::of_heads() } else { crate::draft::Pace::default() }.between_to(between),
            ahead: Default::default(),
            landed: None,
            wrote: Default::default(),
            store,
            host: None,
            rooms: Default::default(),
            knobs: Knobs::default(),
            rounds: 0,
            memory: Memory {
                short: None,
                wait: MEMORY_WAIT,
                patience: MEMORY_PATIENCE,
                read_every: MEMORY_READ,
                read_at: None,
                share: 1.0,
                resized_at: None,
                every: CACHE_EVERY,
                clear: MEMORY_CLEAR,
                resize_at: crate::tune!("GLYD_ENGINE_RESIZE").and_then(|v| {
                    let (a, b) = v.split_once(',')?;
                    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
                }),
                floor: false,
                unmade: None,
                places: 1.0,
                places_at: None,
                places_floor: false,
                places_rounds: crate::tune!("GLYD_ENGINE_PLACES").and_then(|v| {
                    let (a, b) = v.split_once(',')?;
                    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
                }),
            },
            fair: Fair::default(),
            labels: Vec::new(),
            held_most: HELD_MOST,
            embeds: VecDeque::new(),
            #[cfg(test)]
            between: None,
        }
    }

    /// The scheduler with the operator's settings (`Knobs`).
    pub fn knobs(mut self, k: Knobs) -> Sched<B> {
        self.knobs = k;
        self
    }

    /// Whether this round's prompts wait (`Knobs::prefill_interval`, vLLM's: a round of every N runs them while a sequence decodes, the others decode alone).
    fn prompts_wait(&self) -> bool {
        self.knobs.prefill_interval.is_some_and(|n| n > 1 && self.rounds % n != 0) && self.active.iter().any(|s| !s.prefilling)
    }

    /// The most tokens of one prompt in a pass of `budget` prompt tokens (`Knobs::long_prefill`, vLLM's): its bound where another sequence is there to wait on
    /// it, else none; with `Knobs::fair_share` (vLLM's adaptive form) at least an equal share of the budget among the sequences there, running and waiting.
    fn prompt_cap(&self, budget: usize) -> usize {
        let there = self.active.len() + self.waiting.len() + self.loading.len();
        match self.knobs.long_prefill {
            Some(t) if there > 1 && self.knobs.fair_share => t.max(budget / there),
            Some(t) if there > 1 => t,
            _ => usize::MAX,
        }
    }

    /// Whether a prompt is a long one (`Knobs::max_long`, vLLM's): longer than the threshold of `Knobs::long_prefill`.
    fn long(&self, s: &Seq) -> bool {
        self.knobs.long_prefill.is_some_and(|t| s.tokens.len() > t)
    }

    /// The host tier of KV pages (src/kv_host.rs, #569), of `limit` bytes (0: off): the blocks of the cached pages taken for other uses kept in the computer's memory by
    /// name, and copied back for a prompt that begins with them where that costs less than running their tokens again. On shared pages, the pages the scheduler
    /// takes back (`ModelStep::host_block`); on a slot step that finds blocks by name (the description executor's), the named blocks it lets go (`host_spill`).
    /// A step that does not copy its blocks to the host (`ModelStep::host_block_bytes`), or a slot step that finds none by name, has it off, and /stats says why
    /// (`kv_host::Gauges::off`).
    pub fn host_tier(mut self, limit: u64) -> Sched<B> {
        if self.host.take().is_some() && self.free.is_some() {
            self.be.host_spill(0);
        }
        self.store.set_named_limit(0);
        let g = &self.rt.figures.kv_host;
        if limit == 0 {
            return self;
        }
        let why = match (self.free.is_some(), self.be.host_block_bytes()) {
            (_, None) => crate::kv_host::NO_HOST_COPY,
            (true, Some(_)) if !self.names() => crate::kv_host::NOT_BY_NAME,
            (slots, Some(bytes)) => {
                if slots {
                    self.be.host_spill(limit);
                }
                self.store.set_named_limit(limit);
                let whole = slots && self.be.slides();
                let again = crate::kv_host::Again::new(std::time::Instant::now());
                self.host = Some(HostTier { bytes, rates: Default::default(), named: Default::default(), late: Default::default(), whole, again });
                g.limit.store(limit, Relaxed);
                // (the rates measured as the tier was turned on are told before the first round)
                if let Some(c) = self.be.host_copies() {
                    g.set_copies(&c);
                }
                return self;
            }
        };
        let _ = g.off.set(why.to_string());
        self
    }

    /// The tokens of the start named `keys` the step's own pools hold by name (`ModelStep::held_by_name`): a check's look at them.
    #[cfg(feature = "dev")]
    pub(crate) fn held_by_name(&self, keys: &[u128]) -> usize {
        self.be.held_by_name(keys)
    }

    /// Whether the host tier of KV pages is on, and why it is off where it was asked for and is not.
    pub fn host_tier_state(&self) -> (bool, Option<&str>) {
        (self.host.is_some(), self.rt.figures.kv_host.off.get().map(String::as_str))
    }

    /// The scheduler recording each token chosen with its sample's logit (`chosen`), and what a draft head guessed (`guessed`), or not.
    pub fn recording(mut self, on: bool) -> Sched<B> {
        self.chosen = on.then(Vec::new);
        self.guessed = on.then(Vec::new);
        self
    }

    /// The draft head's guesses `most` a sequence whatever they are worth, for measures and checks (None: as many as pay); never more than the step has (`ModelStep::head_most`).
    pub fn heads_most(&mut self, most: Option<usize>) {
        self.heads = most.unwrap_or(usize::MAX).min(self.be.head_most());
        self.heads_all = most.is_some();
        // (and all of them come of whole blocks)
        if self.heads_all {
            self.be.head_length(usize::MAX);
        }
    }

    /// For measures: what the choice of a draft head's guesses learnt of the rounds of `users` sequences (`HeadWorth`, `Pace`).
    #[cfg(feature = "dev")]
    pub fn heads_learnt(&self, users: usize) -> String {
        let ms = |t: Option<f32>| t.map_or("no".to_string(), |t| format!("{:.2} ms", t / 1e6));
        let sizes: Vec<String> = [1, 2, 3].map(|k| ms(self.pace.seen(k * users))).to_vec();
        let on = if self.worth.on(users) { "followed" } else { "left" };
        let blocks = self.lengths.kept(users).map_or(String::new(), |g| format!(", in blocks of {g} guesses"));
        format!(
            "a plain round {}, a step of 1, 2 and 3 rows a user {}, the head {on} at the end{blocks}",
            ms(self.worth.plain(users, &self.pace)),
            sizes.join(", ")
        )
    }

    /// For checks: the draft head guesses for no sequence while a prompt waits or is read (`on`), so that a run with guesses and one without are the same steps until every prompt is.
    #[cfg(feature = "dev")]
    pub fn heads_wait(&mut self, on: bool) {
        self.heads_wait = on;
    }

    /// For checks: the choice of a draft head's guesses as if its passes and the rows of its guesses took no time, so that a small random model's run does not say by the machine's speed how many
    /// guesses ride and whether the head is left. Plain steps are still timed beside it, after as many rounds as ever.
    #[cfg(feature = "dev")]
    pub fn heads_cost_nothing(&mut self) {
        self.heads_priced(|_| 1e6, |_| 0.0);
    }

    /// For checks: the choice of a draft head's guesses by given times in place of the machine's: a step's by its rows (`step`), in ns, and what a round with
    /// the head takes beside its step, by its sequences (`beside`), as a share of the time of a step of theirs without a guess.
    /// Plain steps are still run beside it, after as many rounds as ever, and take their step's time alone.
    #[cfg(any(test, feature = "dev"))]
    pub fn heads_priced(&mut self, step: impl Fn(usize) -> f32, beside: fn(usize) -> f32) {
        (self.pace, self.heads_pace) = (crate::draft::Pace::still(step), crate::draft::HeadPace::still(0.0));
        self.heads_price = Some(beside);
        // (nor a prompt's pass by the machine's clock: beside a slow one more guesses pay)
        #[cfg(test)]
        {
            self.ahead.still = true;
        }
        self.worth.given();
    }

    /// For checks: which of the head's guesses ride goes by their places, as where it does not say how sure it is of them: a random model's says of nearly none that it is worth a row, and a check of the
    /// rounds with guesses would have none.
    #[cfg(feature = "dev")]
    pub fn heads_by_place(&mut self) {
        self.heads_mute = true;
    }

    /// For checks: the head guesses alone, as beside a model whose sequences' own texts are not looked up (`copied`). A random model's replies soon say one thing over and over, so that nearly every guess from
    /// them is kept, whatever the head's are worth.
    #[cfg(feature = "dev")]
    pub fn heads_alone(&mut self) {
        self.copies = None;
    }

    /// For checks: whether a request that comes while `users` run with it has the draft head (`HeadWorth::on`).
    #[cfg(feature = "dev")]
    pub fn heads_on(&self, users: usize) -> bool {
        self.worth.on(users)
    }

    /// The sequences that go on as one of `texts` does (a prompt and its reply) guessed from that text (`draft::known`), and as ever again where `texts` is empty: for checks,
    /// whose random models seldom write what their prompts say. These guesses run as far as the step has room, whatever its steps have taken (`portion`): a check's count of them says what the
    /// engine did with them, not how fast the machine was.
    pub fn knowing(&mut self, texts: Vec<Vec<u32>>) {
        (self.known, self.known_wrong) = (texts, 0);
    }

    /// `knowing` with every guess another token than the text's, by the bits `wrong` (not 0): none is kept while a reply is the text, so two runs with other bits have the same rows in every step, and only
    /// what stands in the guessed ones is another.
    pub fn knowing_wrong(&mut self, texts: Vec<Vec<u32>>, wrong: u32) {
        (self.known, self.known_wrong) = (texts, wrong);
    }

    /// For checks: beside a draft head, a sequence that writes one of `texts` is offered what follows there, one token in five another, as if a lookup in its own text had found it (`copied`); any other
    /// sequence has what its text offers, which is often nothing: a random model's replies seldom come back to two tokens their prompts hold.
    #[cfg(feature = "dev")]
    pub fn offering(&mut self, texts: Vec<Vec<u32>>) {
        self.offered = texts;
    }

    /// The scheduler recording the whole row of logits each token is chosen from, and the routers' choices of that row (`rows`, `ModelStep::trace_choices`), or not;
    /// recording, it lands each step before it launches the next (a row is read when its token is chosen, before another step writes the logits).
    pub fn recording_rows(mut self, on: bool) -> Sched<B> {
        self.rows = on.then(Vec::new);
        self.overlap &= !on;
        self.be.trace_choices(on);
        self
    }

    /// The scheduler reading a prompt's log-probabilities a step a token (`Seq::scoring`) though the step makes them in the prompt's own passes, or not: for the
    /// check that holds the two ways to each other.
    pub fn scoring_by_steps(mut self, on: bool) -> Sched<B> {
        self.score_by_steps = on;
        self
    }

    /// Whether the step makes a prompt's log-probabilities in its own passes (`ModelStep::scores`); where it does not, the log says why, once.
    fn own_passes(&mut self) -> bool {
        let Err(why) = self.be.scores() else { return true };
        if !std::mem::replace(&mut self.said_scores, true) {
            eprintln!("glyd: a prompt's log-probabilities are read a step a token here, a step for each of its tokens: {why}");
        }
        false
    }

    /// The routers' choices traced (`ModelStep::trace_choices`) or not, whatever `recording_rows` asked: rows recorded without them run as a server's do (a
    /// traced pass runs eager).
    pub fn tracing_choices(mut self, on: bool) -> Sched<B> {
        self.be.trace_choices(on);
        self
    }

    /// A check's: the k-th sequence submitted from now on takes `tokens[k]` in order in the place of its step's samples (its rows are then the step's logits at
    /// tokens given beforehand: `usercheck --ref-from` holds them to a reference's rows recorded at those tokens); one whose tokens run out takes its samples.
    pub fn forcing(mut self, tokens: Vec<Vec<u32>>) -> Sched<B> {
        self.forced = Some((self.next_id, tokens.into_iter().map(VecDeque::from).collect()));
        self
    }

    /// The rows no longer recorded, nor the routers' choices traced.
    pub fn stop_rows(&mut self) {
        if self.rows.take().is_some() {
            self.be.trace_choices(false);
        }
    }

    /// A check's: the step in flight landed, then the step's expert cache back to its start (`ModelStep::cold`).
    pub fn cold(&mut self) -> Result<()> {
        self.be.make_current()?;
        if let Some(f) = self.flight.take() {
            self.land(f)?;
        }
        self.be.cold()
    }

    /// The scheduler with every step launched before the one before it lands where the step can (`ModelStep::overlaps`; the executor's: src/dynamic/rows.rs `make_lanes`),
    /// or none. Without it a step is launched ahead where that pays (`ahead_pays`); GLYD_ENGINE_OVERLAP=1 and 0 are the same two for the server.
    pub fn overlapping(mut self, on: bool) -> Sched<B> {
        self.overlap = on && self.be.one_step() && self.be.overlaps() && self.rows.is_none() && !self.exact;
        self.always = on;
        self
    }

    /// Whether the steps choose the tokens of requests that change their rows, where they can (GLYD_ENGINE_LAY_ROWS), for a check that runs the same requests each way.
    #[cfg(any(feature = "dev", test))]
    pub(crate) fn laying(mut self, on: bool) -> Sched<B> {
        self.lays = on;
        self
    }

    /// Whether the steps choose the tokens of requests that change their rows (`laying`), where the backend's can.
    #[cfg(feature = "dev")]
    pub(crate) fn lays(&self) -> bool {
        self.lays && self.be.lays_rows()
    }

    /// A check's planted fault from here on, or none: those tokens are chosen with nothing put on their rows.
    #[cfg(any(feature = "dev", test))]
    pub(crate) fn lay_nothing(&mut self, on: bool) {
        self.lays_nothing = on;
    }

    /// The same: the rows behind a grammar's guesses have the mask of the row before them, or no more.
    #[cfg(feature = "dev")]
    pub(crate) fn lay_late(&mut self, on: bool) {
        self.lays_late = on;
    }

    /// Whether a step is launched and not landed (a check's count of them).
    #[cfg(feature = "dev")]
    pub(crate) fn step_in_flight(&self) -> bool {
        self.flight.is_some()
    }

    /// Whether the next step is launched before the one in hand lands: where the host's part of a step, which the GPU then does not wait for, is a share of the step worth
    /// having (`Ahead::pays`). A large model's step is not: there a step in flight only holds back a prompt that comes, and the first token guessed.
    fn ahead_pays(&self) -> bool {
        self.overlap && !self.followed() && (self.always || self.ahead.pays(self.pace_of(self.active.iter().filter(|s| !s.prefilling).count())))
    }

    /// Whether a draft head follows a sequence that runs, and reads its rows as each step lands: the step after waits for it, and is not launched ahead. Not while plain steps are timed (`trial`).
    fn followed(&self) -> bool {
        self.heads > 0 && !self.trial.on() && self.active.iter().any(|s| s.silent < SILENT)
    }

    /// The time of a step of `rows` rows that decode, by those that ran so: a plain one's beside a draft head that follows none.
    fn pace_of(&self, rows: usize) -> f32 {
        self.worth.plain(rows, &self.pace).filter(|_| self.heads > 0 && !self.followed()).unwrap_or_else(|| self.pace.of(rows))
    }

    /// The scheduler with finished sequences kept in their slots or not (kept by default where the step keeps): off for a check of what runs when every prompt begins at its
    /// first token.
    pub fn keeping(mut self, on: bool) -> Sched<B> {
        self.keep = on && self.free.is_some() && self.be.keeps();
        self
    }

    /// The scheduler with sequences sent back for room swapped as `mode` says (by cost, unless a development build's GLYD_ENGINE_SWAP says otherwise).
    pub fn swapping(mut self, mode: SwapMode) -> Sched<B> {
        self.swap = mode;
        self
    }

    /// `swapping` of a scheduler at work (a check that runs the same requests each way).
    pub fn set_swapping(&mut self, mode: SwapMode) {
        self.swap = mode;
    }

    /// A check's: the cache made a quarter of its size `a` rounds from now and whole again `b` rounds from now, whatever the memory says, as a
    /// development build's GLYD_ENGINE_RESIZE=A,B does from the scheduler's first round (every sequence that runs then is sent back and run again).
    #[cfg(feature = "dev")]
    pub fn resize_in(&mut self, a: u64, b: u64) {
        self.memory.resize_at = Some((self.rounds + a, self.rounds + b));
    }

    /// The scheduler with `rt` as its runtime context: a model of a process that serves more than one, or a test's.
    pub fn in_context(mut self, rt: Arc<Context>) -> Sched<B> {
        self.rt = rt;
        self
    }

    /// Its runtime context.
    pub fn context(&self) -> &Arc<Context> {
        &self.rt
    }

    /// `in_context` of a scheduler that is already at work for a server (`server::work_with` gives it the server's).
    /// `ids` are end tokens too, beside the engine's own (its config's): the tokenizer's end token and the chat template's end of turn
    /// (`Tok::turn_ends`), which a reply ends at as it ends at the others (not with `ignore_eos`, and not before `min_tokens`).
    pub fn end_also(&mut self, ids: &[u32]) {
        for &id in ids {
            if !self.eos.contains(&(id as i64)) {
                self.eos.push(id as i64);
            }
        }
    }

    /// The scheduler at work for a server in `rt` (`server::work_with`): its figures there from now on, the capacity answer before its first round too.
    pub fn set_context(&mut self, rt: Arc<Context>) {
        self.rt = rt;
        self.gauges();
    }

    /// The sequences that run at once at most.
    pub fn users(&self) -> usize {
        self.users
    }

    pub fn idle(&self) -> bool {
        self.active.is_empty() && self.waiting.is_empty() && self.loading.is_empty() && self.flight.is_none()
    }

    /// A progress event for running sequence `i` (`Ev::Progress`), where its reply asks for them and more of its prompt is done than it was last told; none once
    /// it has a token (a sequence sent back runs its tokens again unseen).
    fn tell(&mut self, i: usize) {
        let s = &mut self.active[i];
        let done = s.done.min(s.prompt);
        if s.reply.progress && s.generated == 0 && done > s.told {
            s.told = done;
            let p = Progress { done, total: s.prompt, cached: s.cached.load(Relaxed) as usize };
            self.pending.push((s.out.clone(), Ev::Progress(p)));
        }
    }

    /// Running sequence `i` taken out of the running ones: its output in the step in flight is not taken.
    fn unrun(&mut self, i: usize) -> Seq {
        let mut s = self.active.remove(i);
        if let Some(f) = &mut self.flight {
            f.strike(s.id);
        }
        // (what the draft head guessed to follow it was for the step after: it is guessed for anew when it runs again)
        s.ahead = Default::default();
        // (nor does a draft head read what it ran while plain steps were timed: those rows are its slot's, and it may come back in another before the head reads them)
        self.trial.gone(s.id);
        s
    }

    /// Whether sequence `id` has tokens in the step in flight.
    fn flying(&self, id: u64) -> bool {
        self.flight.as_ref().is_some_and(|f| f.of(id).0 > 0)
    }

    /// Pages that can be had now (free or only cached); a slot step's slots that are free or only kept.
    pub fn available(&self) -> usize {
        match &self.free {
            Some(f) => f.len() + self.kept.len(),
            None => self.pager.available(),
        }
    }

    /// The finished sequences kept in their slots (a slot step that keeps them).
    pub fn kept(&self) -> usize {
        self.kept.len()
    }

    /// A slot step that keeps: sequence `i`'s prompt is all in its slot, a place a later request may go on from.
    fn mark_prompt(&mut self, i: usize) -> Result<()> {
        // (not where its next tokens are in a step launched since: it was marked as that step was launched, `launch`)
        if self.keep && !self.flying(self.active[i].id) {
            let s = &self.active[i];
            self.be.mark(s.pages[0], s.done)?;
        }
        // (a request with a cache marker: the prompt tokens it left findable by name that it did not find, the first time it runs)
        let s = &self.active[i];
        if s.pin > 0 && self.names() && s.resumed.load(Relaxed) == 0 {
            let keys = s.names_of(&s.tokens[..s.tokens.len().saturating_sub(1)]);
            let findable = self.be.held_by_name(&keys);
            s.created.store(findable.saturating_sub(s.cached.load(Relaxed) as usize) as u32, Relaxed);
        }
        Ok(())
    }

    /// The oldest kept sequence's slot emptied and free again; false where none is kept.
    fn drop_kept(&mut self) -> Result<bool> {
        self.drop_kept_but(None)
    }

    /// `drop_kept`, sparing the kept sequence in slot `spare` (one a request is about to share the start of). The oldest that no request asked to be held (`Submit::pin`),
    /// or whose time is over; with none such, the oldest.
    fn drop_kept_but(&mut self, spare: Option<i32>) -> Result<bool> {
        let now = std::time::Instant::now();
        let free = |k: &Kept| Some(k.slot) != spare && k.pinned.is_none_or(|t| t <= now);
        // (among those that may go, an old answer's tail before the last holder of a start that requests share: `victim`)
        let all: Vec<(Text, u64, usize, bool)> = self.kept.iter().map(|k| (k.text(), k.scope, k.shared, free(k))).collect();
        let Some(i) = victim(&all).or_else(|| self.kept.iter().position(|k| Some(k.slot) != spare)) else { return Ok(false) };
        let k = self.kept.remove(i).expect("a kept sequence");
        self.be.release(&[k.slot])?;
        let free = self.free.as_mut().expect("a slot step");
        free.push(k.slot);
        free.sort_unstable_by(|a, b| b.cmp(a));
        Ok(true)
    }

    /// A slot for a sequence of `tokens` in the scope `scope`, and the tokens of it the slot already holds.
    ///
    /// The kept sequence of its scope it begins with the most of is gone on in, cut back to those tokens, where they are at least KEEP_LEAST and half of what is kept (and
    /// never the prompt's last token, which is run for its logits): a conversation's next turn. Otherwise it has a slot of its own (a free one, else the oldest kept one's,
    /// emptied), and what the step holds of its start is had without running it. A step that finds blocks by name (`ModelStep::adopt`) is asked for the full blocks the
    /// prompt begins with, in its scope: a system prompt another conversation ran, whether that one still runs, is kept, has grown far past it or has ended. Another step
    /// shares from a sequence in a slot (`ModelStep::share`), where the prompt begins with at least KEEP_LEAST tokens of one of its scope, kept or running. None: every slot
    /// is running.
    ///
    /// Where the host tier holds more of the start and the copy back is priced over running those tokens again (`host_weigh`), the copy is counted as declined, whichever way the sequence came to
    /// what its slot holds.
    fn take_slot(&mut self, text: Text, scope: u64, keys: &[u128]) -> Result<Option<(i32, usize)>> {
        let weighed = if self.names() { self.host_weigh(keys) } else { None };
        let taken = self.slot_for(text, scope, keys, weighed.as_ref().filter(|w| w.2).map_or(0, |w| w.0))?;
        if let (Some((reach, _, false)), Some((_, held))) = (weighed, taken) {
            self.store.stats.declined += (held < reach) as u64;
        }
        Ok(taken)
    }

    /// `take_slot`, with the tokens of the start the host tier's blocks bring where their copy back pays (0: none does).
    fn slot_for(&mut self, (tokens, shown): Text, scope: u64, keys: &[u128], copied: usize) -> Result<Option<(i32, usize)>> {
        let head = (&tokens[..tokens.len().saturating_sub(1)], shown);
        let best = self.kept.iter().enumerate().filter(|(_, k)| k.scope == scope).map(|(i, k)| (common(k.text(), head), i)).max();
        // where the step finds blocks by name (`keys`: the names of the full blocks `head` begins with): the tokens held by them. A kept sequence is gone on in only where
        // that is no fewer tokens (its last block, not full, is its own alone): a conversation's next turn; not a prompt whose start is held longer by name than any kept
        // one has it.
        let names = self.names();
        // (with the host tier, what it holds of the start copied back where that pays: #569)
        let by_name = self.be.held_by_name(keys).max(copied);
        if let Some((n, i)) = best.filter(|&(n, i)| n >= KEEP_LEAST && 2 * n >= self.kept[i].tokens.len() && n >= by_name) {
            let slot = self.kept[i].slot;
            let held = self.be.resume(slot, n)?;
            if held > 0 {
                self.kept.remove(i);
                return Ok(Some((slot, held)));
            }
            // (it cannot be gone on with from there, and for the same cause its start is not shared: it stays as it is, for its own next turn, while a slot is free, and is
            // the first to give its slot when none is, before another conversation's)
            if self.free.as_ref().is_some_and(Vec::is_empty) {
                self.kept.remove(i);
                self.be.release(&[slot])?;
                self.free.as_mut().expect("a slot step").push(slot);
            }
        }
        // where the step finds blocks by name the start is looked for so (below), whoever holds it. Else: the sequence whose start it shares the most of, (tokens, its slot)
        let running = self.active.iter().filter(|a| a.scope == scope && a.pages.len() == 1).map(|a| (common(a.text(a.done.min(a.nameable)), head), a.pages[0]));
        let source = self
            .kept
            .iter()
            .filter(|k| k.scope == scope)
            .map(|k| (common(k.text(), head), k.slot))
            .chain(running)
            .max()
            .filter(|&(n, _)| n >= KEEP_LEAST && self.keep && (!names || (self.be.snap_every() > 0 && n > by_name)));
        let slot = match self.free.as_mut().and_then(Vec::pop) {
            Some(slot) => slot,
            None if self.drop_kept_but(source.map(|x| x.1))? => self.free.as_mut().and_then(Vec::pop).expect("the slot just emptied"),
            None => {
                // (no slot but the kept source's own: it is gone on in after all, cut back to what the two share)
                let Some(i) = source.and_then(|(_, from)| self.kept.iter().position(|k| k.slot == from)) else { return Ok(None) };
                let k = self.kept.remove(i).expect("a kept sequence");
                let held = self.be.resume(k.slot, source.expect("a source").0)?;
                if held == 0 {
                    // (nothing of it to go on from: the slot, emptied)
                    self.be.release(&[k.slot])?;
                }
                return Ok(Some((k.slot, held)));
            }
        };
        // (the kept sequence whose start this request begins with: that start is one requests share, which the cache gives up last)
        if let Some((n, from)) = source {
            if let Some(k) = self.kept.iter_mut().find(|k| k.slot == from) {
                k.shared = k.shared.max(n);
            }
        }
        let held = match source {
            // (a step that keeps states at boundaries shares another's mark where that is more than a name finds; where it is not, the slot is emptied and the name taken)
            Some((n, from)) => match self.be.share(from, slot, n)? {
                h if names && h < by_name => {
                    if h > 0 {
                        self.be.release(&[slot])?;
                    }
                    self.adopt_named(slot, keys, tokens)?
                }
                h => h,
            },
            None if names => self.adopt_named(slot, keys, tokens)?,
            None => 0,
        };
        Ok(Some((slot, held)))
    }

    /// Every cached page that no sequence holds given up and cleared (the extra memory they hold goes back): of a scheduler that is idle, nothing is held.
    pub fn clear_cache(&mut self) -> Result<()> {
        self.be.make_current()?;
        while self.drop_kept()? {}
        // (their blocks kept on the host first, where the tier is on: an idle server's cache goes to the computer's memory, not away)
        let mut clear = Vec::new();
        for (p, spill) in self.pager.drop_cache_spill() {
            if let Some(sp) = spill {
                self.spill(p, sp)?;
            }
            clear.push(p);
        }
        if clear.is_empty() {
            return Ok(());
        }
        self.be.release(&clear)
    }

    /// #594 (src/server/kvfile.rs): the longest start of `tokens` in the scope `scope` (a request's `cache_salt` as the server keys it) that the engine holds
    /// by name, on the GPU or in the host tier, each of its full blocks as the host tier holds it (one held on the GPU alone copied there first, and left on the
    /// GPU): the form they are in (`ModelStep::host_form`) and the names and blocks, in order. Err where the host tier is off: its blocks are what a file holds.
    pub fn kv_save(&mut self, tokens: &[u32], scope: u64) -> Result<(String, Vec<(u128, crate::kv_host::HostBlock)>)> {
        self.kv_read(tokens, scope, 0, usize::MAX)
    }

    /// `kv_save` of at most `most` blocks, those from the block `from` on: none where that block is not held (yet).
    pub fn kv_read(&mut self, tokens: &[u32], scope: u64, from: usize, most: usize) -> Result<(String, Vec<(u128, crate::kv_host::HostBlock)>)> {
        let off = || {
            Error(format!(
                "KV blocks are saved from the host tier of KV pages, which is off: {}",
                self.rt.figures.kv_host.off.get().map_or("--kv-host-memory 0", String::as_str)
            ))
        };
        if self.host.is_none() {
            return Err(off());
        }
        let form = self.be.host_form().ok_or_else(off)?;
        let root = block_root(scope);
        // (a text: a conversation with images is not saved, src/server/kvfile.rs)
        let keys = block_names(root, tokens, &[]);
        let upto = from.saturating_add(most).min(keys.len());
        let asked = keys.get(from..upto).unwrap_or_default();
        self.be.make_current()?;
        if self.free.is_some() {
            let missing: Vec<u128> = asked.iter().copied().filter(|&k| !self.store.contains(k)).collect();
            self.be.host_save(&missing)?;
            self.host_keep();
        } else {
            let pages = self.pager.lookup_in(root, tokens, &[], upto);
            let mut copied = Ok(());
            for (i, &p) in pages.iter().enumerate().skip(from) {
                if self.store.contains(keys[i]) {
                    continue;
                }
                match self.be.host_block(p) {
                    Ok(Some(b)) => {
                        let parent = (i > 0).then(|| keys[i - 1]);
                        let _ = self.store.put(keys[i], parent, crate::kv_host::Part::Prompt, b);
                    }
                    Ok(None) => break,
                    Err(e) => {
                        copied = Err(e);
                        break;
                    }
                }
            }
            let freed = self.pager.release(&pages);
            self.be.release(&freed)?;
            copied?;
        }
        let held = asked.iter().map_while(|&k| self.store.peek(k).map(|b| (k, b.clone()))).collect();
        Ok((form, held))
    }

    /// #202 (src/server/apart.rs): room in the host tier for the blocks of a prompt that another engine reads, before it reads them. The prompt's whole blocks
    /// but its last token's, up to the last place this engine can go on from; those it holds already, on the GPU or in the tier, are not asked for, and stay in the
    /// tier while the room is open. None: fewer than `least` blocks are left to read. Err, why there is no room. The room is open until `kv_release`, or until
    /// the sequence it was given to (`kv_handed`) waits no more. `who`: the priority and the key of the request.
    pub fn kv_reserve(&mut self, tokens: &[u32], scope: u64, least: usize, who: (i32, u64)) -> std::result::Result<Option<Space>, String> {
        let Some(each) = self.host.as_ref().map(|h| h.bytes) else {
            return Err(format!("the host tier of KV pages is off: {}", self.rt.figures.kv_host.off.get().map_or("--kv-host-memory 0", String::as_str)));
        };
        let Some(form) = self.be.host_form() else { return Err(crate::kv_host::NO_HOST_COPY.into()) };
        let unit = self.be.snap_every().max(PAGE);
        let upto = tokens.len().saturating_sub(1) / unit * unit / PAGE;
        // (a text: a prompt with images is read here, src/server/apart.rs)
        let keys = block_names(block_root(scope), &tokens[..upto * PAGE], &[]);
        let from = self.start_held(&keys);
        if upto < from + least.max(1) {
            return Ok(None);
        }
        let blocks = upto - from;
        let (block_bytes, bytes) = self.be.host_room(blocks).unwrap_or((each, (each * blocks) as u64));
        let pinned: Vec<u128> = keys[..from].iter().copied().filter(|&k| self.store.contains(k)).collect();
        for &k in &pinned {
            self.store.pin(k, true);
        }
        static ROOMS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = ROOMS.fetch_add(1, Relaxed);
        self.rooms.insert(id, Room { who, owed: 0, bytes: 0, keys, from, pinned, seq: None });
        if let Err(why) = self.store.reserve(bytes) {
            self.kv_release(id);
            return Err(why);
        }
        self.rooms.get_mut(&id).expect("just made").bytes = bytes;
        self.gauges();
        Ok(Some(Space { room: id, from, upto, block_bytes, bytes, form }))
    }

    /// The blocks room `id` was kept for, all of them, put in the host tier: each read against the step's shape before any enters it. Err: why none did (the
    /// room is open still, for `kv_release`).
    pub fn kv_fill(&mut self, id: u64, form: &str, blocks: Vec<(u128, crate::kv_host::HostBlock)>) -> std::result::Result<(), String> {
        let Some(room) = self.rooms.get_mut(&id) else { return Err("the room for these blocks was given back".into()) };
        let ours = self.be.host_form().unwrap_or_default();
        if ours != form {
            return Err(format!("the blocks are of another engine's form ({form}; this one's is {ours})"));
        }
        if !blocks.iter().map(|b| b.0).eq(room.keys[room.from..].iter().copied()) {
            return Err("the blocks are not those of the prompt the room was kept for".into());
        }
        let size: u64 = blocks.iter().map(|b| b.1.size()).sum();
        if size > room.bytes {
            return Err(format!("the blocks are {size} bytes, where {} were kept for them", room.bytes));
        }
        for (i, (k, b)) in blocks.iter().enumerate() {
            self.be.host_check(*k, b).map_err(|why| format!("block {i} is not one this engine reads: {why}"))?;
        }
        self.store.unreserve(std::mem::take(&mut room.bytes));
        let mut parent = room.from.checked_sub(1).map(|i| room.keys[i]);
        for (k, b) in blocks {
            self.store.put(k, parent, crate::kv_host::Part::Prompt, b)?;
            self.store.pin(k, true);
            room.pinned.push(k);
            room.owed += PAGE;
            parent = Some(k);
        }
        self.gauges();
        Ok(())
    }

    /// The request room `id` was kept for, submitted: its blocks stay while it waits, and are copied to the GPU whatever the copy is priced at.
    pub fn kv_handed(&mut self, id: u64, sub: Submit) {
        if let Some(r) = self.rooms.get_mut(&id) {
            r.seq = Some(sub.abort.clone());
        }
        self.submit(sub);
        self.settle_rooms();
    }

    /// Room `id` closed, where it is open: what was kept free is the tier's again, and its blocks may go as any others.
    pub fn kv_release(&mut self, id: u64) {
        let Some(room) = self.rooms.remove(&id) else { return };
        if room.owed > 0 {
            self.charge_prompt(room.who, room.owed);
        }
        self.store.unreserve(room.bytes);
        for k in room.pinned {
            if !self.rooms.values().any(|r| r.pinned.contains(&k)) {
                self.store.pin(k, false);
            }
        }
        self.gauges();
    }

    /// Whether a room is open for blocks on their way (the server does not sleep then).
    pub fn rooms_open(&self) -> bool {
        !self.rooms.is_empty()
    }

    /// The rooms of the sequences that wait no more (let in, ended or stopped) closed.
    fn settle_rooms(&mut self) {
        if self.rooms.is_empty() {
            return;
        }
        let waits = |seq: &Arc<AtomicBool>| self.waiting.iter().any(|s| Arc::ptr_eq(&s.abort, seq));
        let done: Vec<u64> = self.rooms.iter().filter(|(_, r)| r.seq.as_ref().is_some_and(|s| !waits(s))).map(|(&id, _)| id).collect();
        for id in done {
            self.kv_release(id);
        }
    }

    /// Where another engine read the prompt of the sequence whose stop flag is `seq`: the tokens of it that were held here before.
    fn handed(&self, seq: &Arc<AtomicBool>) -> Option<usize> {
        self.rooms.values().find(|r| r.seq.as_ref().is_some_and(|s| Arc::ptr_eq(s, seq))).map(|r| r.from * PAGE)
    }

    /// How many of the blocks `keys` names, from the first on, this engine holds a start of that it can go on from: on the GPU, with the host tier's after them.
    fn start_held(&self, keys: &[u128]) -> usize {
        if self.free.is_some() {
            return self.be.held_by_name(keys).max(self.be.host_reach(keys, &|k| self.store.peek(k)).0) / PAGE;
        }
        let gpu = self.pager.cached_by_names(keys);
        gpu + self.store.resume(&keys[gpu..], false)
    }

    /// #594: the blocks of a file (`kv_save`'s, in order, each after the one before it) put in the host tier under their names, so that a request that begins
    /// with their tokens has them copied back; `form` must be this step's (`ModelStep::host_form`), and every block is read against the step's shape
    /// (`ModelStep::host_check`) before any enters the tier: a file with one this engine cannot read is refused whole, and nothing of it is kept. How many it
    /// holds of them now (a store too small for the rest keeps the first ones). Err: the status and why (409 another engine's form or the tier off, 400 a
    /// block that is not this engine's).
    pub fn kv_restore(&mut self, form: &str, blocks: Vec<(u128, crate::kv_host::HostBlock)>) -> std::result::Result<usize, (u16, String)> {
        if self.host.is_none() {
            return Err((409, "KV blocks are restored into the host tier of KV pages, which is off (--kv-host-memory)".into()));
        }
        let ours = self.be.host_form().unwrap_or_default();
        if ours != form {
            return Err((409, format!("the file's blocks are of another engine's form ({form}; this one's is {ours}): another model, level or KV form")));
        }
        for (i, (k, b)) in blocks.iter().enumerate() {
            if let Err(why) = self.be.host_check(*k, b) {
                return Err((400, format!("block {i} of the file is not one this engine reads: {why}; nothing of the file is kept")));
            }
        }
        let (mut parent, mut n) = (None, 0);
        for (k, b) in blocks {
            if !self.store.contains(k) && !self.store.put(k, parent, crate::kv_host::Part::Prompt, b).unwrap_or(false) {
                break;
            }
            self.store.touch(k);
            (parent, n) = (Some(k), n + 1);
        }
        self.gauges();
        Ok(n)
    }

    /// An embedding request's inputs run on the step one after the other (`ModelStep::hidden`), between the scheduler's rounds: each one's hidden states
    /// sent back, or the first error. Asked of an embedding model's engine, on which no sequence runs; one that runs sequences refuses it.
    pub fn embed(&mut self, e: Embed) {
        if e.inputs.is_empty() {
            let _ = e.out.send(Ok(Vec::new()));
            return;
        }
        let rows = vec![None; e.inputs.len()];
        self.embeds.push_back(Queued { e, at: std::time::Instant::now(), rows, next: 0 });
    }

    /// The route of a page picked by the model's router (`ModelStep::look`), between the scheduler's rounds.
    pub fn look_page(&mut self, img: &crate::vision::Image) -> Result<()> {
        self.be.look(img)
    }

    /// Whether embedding inputs wait for a pass (`embed_round`).
    pub fn embeds_waiting(&self) -> bool {
        !self.embeds.is_empty()
    }

    /// How long until the oldest embedding input's pass is due (`embed_round`): zero where it is due now (it has waited the operator's wait,
    /// `ops::Admission::embed_wait`, or the inputs that wait fill a pass); None where none waits.
    pub fn embed_due(&self) -> Option<std::time::Duration> {
        let first = self.embeds.front()?;
        let (most, rows) = self.be.hidden_room();
        let (mut n, mut tokens) = (0usize, 0usize);
        for q in &self.embeds {
            for t in &q.e.inputs[q.next..] {
                (n, tokens) = (n + 1, tokens + t.len());
                if n >= most || tokens >= rows {
                    return Some(std::time::Duration::ZERO);
                }
            }
        }
        Some(self.rt.admission().embed_wait.saturating_sub(first.at.elapsed()))
    }

    /// One pass of the embedding inputs that wait, where it is due (`embed_due`): the oldest inputs in the order they came, as many as the step takes in one
    /// pass (`ModelStep::hidden_room`: inputs and their tokens; an input longer than a pass alone), of one way of reading (both ways or in order); each
    /// request answered once its inputs' rows are all there, an error to each request the pass held. One pass at most, so that the rounds of the sequences
    /// that run go on between passes. While sequences run, an engine that gives hidden states only on its own (`ModelStep::embeds_beside`) answers
    /// every waiting request with an error at once. Whether a pass ran.
    pub fn embed_round(&mut self) -> bool {
        if self.embed_due() != Some(std::time::Duration::ZERO) {
            return false;
        }
        if !self.idle() && !self.be.embeds_beside() {
            for q in self.embeds.drain(..) {
                let _ = q.e.out.send(Err(Error("the engine is writing replies: an embedding model's engine runs no sequence".into())));
            }
            return false;
        }
        let (most, rows) = self.be.hidden_room();
        let both = self.embeds[0].e.both_ways;
        // (the inputs of the pass: (request, input) in order)
        let mut take: Vec<(usize, usize)> = Vec::new();
        let mut tokens = 0usize;
        'fill: for (k, q) in self.embeds.iter().enumerate() {
            if q.e.both_ways != both {
                break;
            }
            for i in q.next..q.e.inputs.len() {
                let (len, sees) = (q.e.inputs[i].len(), !q.e.seen(i).is_empty());
                if !take.is_empty() && (take.len() >= most || tokens + len > rows || sees) {
                    break 'fill;
                }
                take.push((k, i));
                tokens += len;
                if len > rows || sees {
                    break 'fill;
                }
            }
        }
        let inputs: Vec<Vec<u32>> = take.iter().map(|&(k, i)| self.embeds[k].e.inputs[i].clone()).collect();
        let r = match (&inputs[..], take[0]) {
            ([one], (k, i)) => self.be.hidden_seen(one, self.embeds[k].e.seen(i), both).map(|v| vec![v]),
            _ => self.be.hidden_batch(&inputs, both),
        };
        // (each input's rows, or the error of its own pass: where a pass of several fails, each of its inputs is run once more alone, so that the error goes
        // to the request whose input fails alone and to no other; an input is tried in one pass of several and one of its own at most, so a failing input
        // costs the others one pass of their own each, and an engine that fails every pass ends them all with its error)
        let rows: Vec<Result<Vec<f32>>> = match r {
            Ok(out) if out.len() == take.len() => out.into_iter().map(Ok).collect(),
            Ok(_) if inputs.len() == 1 => vec![Err(Error("the engine gave another count of rows than the pass's inputs".into()))],
            Err(e) if inputs.len() == 1 => vec![Err(e)],
            _ => inputs.iter().map(|t| self.be.hidden(t, both)).collect(),
        };
        let mut failed: std::collections::BTreeMap<usize, Error> = std::collections::BTreeMap::new();
        for (&(k, i), v) in take.iter().zip(rows) {
            match v {
                // (pooled here, once, before the next pass runs: what the request holds of this input from now on)
                Ok(v) => match self.embeds[k].e.pool.as_ref().map_or(Ok(v.clone()), |pool| pool(i, v)) {
                    Ok(kept) => self.embeds[k].rows[i] = Some(kept),
                    Err(e) => {
                        failed.entry(k).or_insert(e);
                    }
                },
                Err(e) => {
                    failed.entry(k).or_insert(e);
                }
            }
            let q = &mut self.embeds[k];
            q.next = q.next.max(i + 1);
        }
        for (&k, e) in failed.iter().rev() {
            if let Some(q) = self.embeds.remove(k) {
                let _ = q.e.out.send(Err(e.clone()));
            }
        }
        // (the requests whose every input has its rows: answered, in the order they came)
        while self.embeds.front().is_some_and(|q| q.next == q.e.inputs.len()) {
            let q = self.embeds.pop_front().expect("a request");
            let _ = q.e.out.send(Ok(q.rows.into_iter().map(|r| r.unwrap_or_default()).collect()));
        }
        true
    }

    pub fn submit(&mut self, mut s: Submit) {
        self.next_id += 1;
        // (a model that writes in blocks: what a request asks that is not so written is refused by name, before it waits)
        let writer = match self.be.blocks().map(|b| match crate::denoise::refusal(&s.reply, !s.images.is_empty()) {
            Some(why) => Err(Error::of(Kind::Request, why)),
            None => crate::denoise::Writer::new(b, !s.reply.params.greedy()),
        }) {
            Some(Err(e)) => {
                self.pending.push((s.out, Ev::End(Err(e))));
                self.flush();
                return;
            }
            w => w.and_then(Result::ok),
        };
        let greedy = s.reply.params.greedy();
        let mut sampler = Sampler::new(s.reply.params.clone(), &s.prompt);
        if s.reply.params.min_tokens > 0 {
            // (the end tokens, unless the reply goes on past them, and the request's stop tokens: not before the least length)
            let ends = if s.reply.ignore_eos { Vec::new() } else { self.eos.iter().map(|&t| t as u32).collect() };
            sampler.set_suppress(ends.into_iter().chain(s.reply.stop_ids.iter().copied()).collect());
        }
        if self.trace {
            eprintln!("sched {:.4} submit {} ({} tokens)", crate::monitor::clock(), self.next_id, s.prompt.len());
        }
        // (a reply another server began: the sampler as after its tokens, each held by the answer as a drawn one is and a draw of the generator
        // passed for each, so that the next token is the one the first server would have drawn: #583)
        let resume = std::mem::take(&mut s.reply.params.resume);
        for &t in &resume {
            sampler.forced(t);
        }
        if !greedy {
            sampler.skip(resume.len() as u64);
        }
        // (the prompt's log-probabilities: made in its own passes, `Seq::scored`, where the step can and a check does not ask for the other way; else its first
        // token is its prompt pass, and the rest are read a step each, `Seq::scoring`. A prompt with images is read whole)
        let mut prompt = s.prompt;
        let asks = s.reply.params.prompt_logprobs.is_some() && s.images.is_empty() && prompt.len() > 1;
        let own = asks && !self.score_by_steps && self.own_passes();
        let scoring: VecDeque<u32> = if asks && !own { prompt.split_off(1).into() } else { VecDeque::new() };
        let (prompt_len, asked) = (prompt.len(), prompt.len() + scoring.len());
        let scope = adapter_scope(s.scope, s.reply.adapter);
        // (images that the step does not place in the prompt: it ends in words as it is let in, and is told from every other until then)
        let mut shown = self.be.shown(&prompt, &s.images).unwrap_or_default();
        if shown.is_empty() {
            shown.extend(crate::vision::shown_whole(&s.images));
        }
        // (the span of the caller's its request came under, where traces are on and it carried one: its spans go under it)
        let caller = crate::otel::adopted(&s.abort);
        let mut seq = Seq {
            scoring,
            scored: own.then_some(0),
            replay: VecDeque::new(),
            index: Default::default(),
            trust: Default::default(),
            ahead: Default::default(),
            copy: Default::default(),
            kept: Default::default(),
            silent: if self.worth.on((self.active.len() + self.loading.len() + self.waiting.len() + 1).min(self.users)) { 0 } else { SILENT },
            starts: Default::default(),
            nameable: if self.exact { prompt_len } else { usize::MAX },
            question: if s.reply.params.question && self.names() { question_end(prompt_len, self.be.snap_every()) } else { 0 },
            used: 0,
            id: self.next_id,
            out: s.out,
            abort: s.abort,
            resumed: s.resumed,
            cached: s.cached,
            created: s.created,
            scope,
            pin: s.pin,
            priority: s.priority,
            key: s.key,
            uncached: None,
            think: s.reply.params.thinking.as_ref().filter(|t| !t.open.is_empty() && !t.close.is_empty()).map(Think::new),
            reply: s.reply,
            greedy,
            sampler,
            tokens: prompt,
            prompt: prompt_len,
            asked,
            images: s.images,
            shown,
            generated: 0,
            pages: Vec::new(),
            done: 0,
            told: 0,
            published: 0,
            chain: 0,
            head_names: None,
            prefilling: true,
            tries: 0,
            after: Vec::new(),
            solo: false,
            swapped: None,
            began: std::time::Instant::now(),
            last_token: None,
            ran: None,
            trace: crate::otel::Clock::new(prompt_len).under(caller),
            short: None,
            paused: None,
            held_since: None,
            writer,
        };
        // (its tokens follow the prompt as tokens it wrote: run with the prompt, or read a step each where replies are exact, as a sequence sent
        // back for room is; its thinking followed through them)
        if !resume.is_empty() {
            if let Some(t) = seq.think.as_mut() {
                resume.iter().for_each(|&tok| t.saw(tok));
            }
            seq.generated = resume.len();
            seq.tokens.extend_from_slice(&resume);
            self.replays(&mut seq);
        }
        // (the operator's bounds of the queue (#578), held here exactly: the queue has one owner, this thread, so no two requests pass for its last place as they
        // may at the server's door (`server::over_bounds`, which refuses what it can before the prompt is made). Its requests, its prompt tokens once this prompt is
        // counted (the bound the operator set, or the one a first-token target makes at the rate prompts run at here), and the cache's free pages while others
        // wait: each refused at once, 503 with `Retry-After` (`server::retry_headers`).)
        let over = self.rt.admission().over_queue(&self.queue(), seq.tokens.len() as u64, self.rt.prefill_rate());
        if let Some((reason, words)) = over {
            self.rt.figures.refused_for(503, reason);
            self.pending.push((seq.out.clone(), Ev::End(Err(Error::of(Kind::Busy, words)))));
            self.flush();
            self.gauges();
            return;
        }
        // (served by priority, under the operator's bound of the queue (SGLang's `--max-queued-requests` with priority scheduling): a queue that is full has its least
        // preferred waiting sequence (the last in its order: the highest number, the newest among equals) end for one that comes more preferred, else the one that comes
        // is refused, 503 in SGLang's words.)
        let (priority, full) = {
            let a = self.rt.admission();
            (a.priority, a.max_queued.is_some_and(|n| self.waiting.len() >= n))
        };
        if priority && full {
            if !self.waiting.back().is_some_and(|w| w.priority > seq.priority) {
                self.rt.figures.refused_for(503, "queue_full");
                self.pending.push((seq.out.clone(), Ev::End(Err(Error::of(Kind::Busy, crate::ops::QUEUE_FULL)))));
                self.flush();
                self.gauges();
                return;
            }
            let w = self.waiting.pop_back().expect("a full queue");
            if let Some(t) = w.swapped {
                self.be.swap_drop(t, &mut self.store);
            }
            self.rt.figures.refused_for(503, "queue_full");
            self.rt.figures.finished("error", w.began, &w.trace, w.generated);
            self.pending.push((w.out.clone(), Ev::End(Err(Error::of(Kind::Busy, crate::ops::GAVE_WAY)))));
        }
        let at = self.place(&seq, false);
        self.waiting.insert(at, seq);
        // (what the cache holds of its prompt as it comes: the queue's tokens not found there, which a router and the planner read)
        self.look(at);
        self.gauges();
    }

    /// What the operator's bounds of the queue read of it now (`ops::Admission::over_queue`).
    fn queue(&self) -> crate::ops::Queue {
        let pages = self.be.slots().unwrap_or_else(|| self.pager.pages()) as u64;
        crate::ops::Queue { waiting: self.waiting.len() as u64, prompt_tokens: self.queued_tokens(), pages, free_pages: self.available() as u64 }
    }

    /// The prompt tokens still to run before their first tokens: of the sequences waiting and of those whose prompt is being read (a start the cache holds
    /// counted until it is found).
    fn queued_tokens(&self) -> u64 {
        self.waiting.iter().chain(self.active.iter().filter(|s| s.prefilling)).map(|s| s.tokens.len().saturating_sub(s.done) as u64).sum()
    }

    /// `queued_tokens` less what the cache holds of the waiting ones as it was last looked at (`look`).
    fn queued_uncached(&self) -> u64 {
        let waiting: u64 = self.waiting.iter().map(|s| s.uncached.unwrap_or(s.tokens.len()).min(s.tokens.len().saturating_sub(s.done)) as u64).sum();
        waiting + self.active.iter().filter(|s| s.prefilling).map(|s| s.tokens.len().saturating_sub(s.done) as u64).sum::<u64>()
    }

    /// A step landed (#589): its time (ns), its prompt tokens, its rows that decode and their tokens in the KV cache, told to the figures with the queue as
    /// it stands (`ops::Steps`).
    fn stepped(&self, ns: u64, prefill: usize, rows: usize, kv: u64) {
        let (queued, queued_uncached) = (self.waiting.len() as u64, self.queued_uncached());
        self.rt.figures.steps.step(crate::ops::Step {
            ns,
            prefill_tokens: prefill as u64,
            decode_rows: rows as u64,
            decode_kv_tokens: kv,
            queued,
            queued_uncached,
        });
    }

    /// How many more sequences of `tokens` tokens fit now beside the running ones (#589, `ops::Capacity`): the scheduler's places left (its users less
    /// those running; a kept sequence gives its slot up), and the room the cache has for them: the step's own (`ModelStep::room_for`), else the scheduler's
    /// pages, else a slot each. Waiting sequences take it first.
    pub fn room_for(&self, tokens: usize) -> usize {
        let places = self.users.saturating_sub(self.active.len() + self.loading.len());
        let kept: Vec<i32> = self.kept.iter().map(|k| k.slot).collect();
        let room = match (&self.free, self.be.room_for(tokens, &kept)) {
            (_, Some(n)) => n,
            (Some(_), None) => places,
            (None, None) => self.pager.available() / tokens.div_ceil(PAGE).max(1),
        };
        room.min(places)
    }

    /// The tokens of a waiting sequence's prompt the cache holds now, without taking them (`Seq::uncached` is the rest): on shared pages the run of named pages
    /// it begins with, on a slot step that finds blocks by name what it holds by them, else the start a kept sequence of its scope holds (at least KEEP_LEAST
    /// tokens and half of what it keeps, as `take_slot` goes on in one). A sequence swapped to the host has its own cache to copy back: none of it is run again.
    fn look(&mut self, k: usize) {
        if (self.free.is_none() || self.names()) && self.waiting[k].head_names.is_none() && self.waiting[k].swapped.is_none() {
            let s = &self.waiting[k];
            let v = s.names_of(head_of(s));
            self.waiting[k].head_names = Some(v);
        }
        let s = &self.waiting[k];
        if s.swapped.is_some() {
            self.waiting[k].uncached = Some(0);
            return;
        }
        let head = s.tokens.len().saturating_sub(1);
        let found = if self.free.is_none() {
            self.pager.cached_by_names(s.head_names.as_deref().unwrap_or(&[])) * PAGE
        } else if self.names() {
            self.be.held_by_name(s.head_names.as_deref().unwrap_or(&[]))
        } else {
            self.kept
                .iter()
                .filter(|k| k.scope == s.scope)
                .map(|k| (common(k.text(), (head_of(s), &s.shown)), k.tokens.len()))
                .filter(|&(n, kept)| n >= KEEP_LEAST && 2 * n >= kept)
                .map(|x| x.0)
                .max()
                .unwrap_or(0)
        };
        self.waiting[k].uncached = Some(s.tokens.len().saturating_sub(found.min(head)));
    }

    /// Whether the waiting sequences are served by their requests' priority (vLLM's `--scheduling-policy priority`, `ops::Admission::priority`), else in arrival order.
    fn by_priority(&self) -> bool {
        self.rt.admission().priority
    }

    /// A sequence's place in the order it is served in, the least first: by priority its request's priority, then its arrival (vLLM's `(priority, arrival_time)`);
    /// else its arrival alone. The running sequence of the greatest is the one sent back for room.
    fn rank(&self, s: &Seq) -> (i32, u64) {
        (if self.by_priority() { s.priority } else { 0 }, s.id)
    }

    /// Where sequence `s` goes in the waiting queue: by priority after every one that ranks before it (`rank`); in arrival order last where it comes, first where it is
    /// sent back (`back`) to run again.
    fn place(&self, s: &Seq, back: bool) -> usize {
        if self.by_priority() {
            let r = self.rank(s);
            self.waiting.partition_point(|w| self.rank(w) <= r)
        } else if back {
            0
        } else {
            self.waiting.len()
        }
    }

    fn gauges(&self) {
        let st = &self.stats;
        // (a slot step's cache is its rooms: their count, and those in use)
        let pages = self.be.slots().unwrap_or_else(|| self.pager.pages());
        self.rt.figures.kv_pages.store(pages as u64, Relaxed);
        // (in blocks of a page's tokens, which a router sizes its index by: a room holds a sequence of the window's length)
        self.rt.figures.kv_blocks.store((self.be.slots().map_or(pages, |n| n * (self.be.window() / PAGE))) as u64, Relaxed);
        self.rt.figures.kv_pages_held.store(pages.saturating_sub(self.available()) as u64, Relaxed);
        if let Some(h) = &self.host {
            self.rt.figures.kv_host.set(&self.store);
            self.rt.figures.kv_host.reserved.store(self.store.reserved(), Relaxed);
            let copies = self.be.host_copies().unwrap_or(crate::kv_host::Copies { rates: h.rates, ..Default::default() });
            self.rt.figures.kv_host.set_copies(&copies);
        }
        for (a, v) in self.rt.figures.sent_back.iter().zip(st.sent_back) {
            a.store(v, Relaxed);
        }
        // (the drafts of a sequence alone that the step's own rounds check, and those that ride in its rows)
        for ((a, v), own) in self.rt.figures.drafts.iter().zip(st.drafts).zip(self.be.drafted()) {
            a.store(v + own, Relaxed);
        }
        // (the caches' sizes and how many more sequences of a few lengths fit now, #589: the longest one holds, and 32,768, 8,192 and 2,048 tokens below it)
        let c = &self.rt.figures.capacity;
        c.users.store(self.users as u64, Relaxed);
        let (kv, kv_full) = self.be.cache_size().unwrap_or((0, 0));
        let (ex, ex_full) = self.be.expert_cache_size().unwrap_or((0, 0));
        for (a, v) in [(&c.kv_bytes, kv), (&c.kv_planned_bytes, kv_full), (&c.expert_bytes, ex), (&c.expert_planned_bytes, ex_full)] {
            a.store(v, Relaxed);
        }
        let window = self.be.window();
        let lengths = std::iter::once(window).chain([32_768, 8_192, 2_048].into_iter().filter(|&t| t < window));
        c.set_lengths(&lengths.take(crate::ops::CAPACITY_LENGTHS).map(|t| (t as u64, self.room_for(t) as u64)).collect::<Vec<_>>());
        for (a, v) in self.rt.sched.iter().zip([
            st.prompt,
            st.hit,
            st.preempted,
            st.steps,
            st.rows,
            (self.active.len() + self.loading.len()) as u64,
            self.waiting.len() as u64,
            st.decode_ns,
            st.prefill_ns,
            st.tick_ns,
            st.release_ns,
            st.admit_ns,
            st.after_ns,
            st.before_ns,
            st.lost_blocks,
            st.heavy_blocks,
            st.taken_back,
            st.ended_lost,
            st.by_rows[0],
            st.by_rows[1],
            st.by_rows[2],
            st.by_rows[3],
            st.by_rows[4],
            st.by_rows[5],
            st.by_rows[6],
            st.by_rows[7],
            st.by_rows[8],
            st.prefill_rounds,
            st.both,
            st.swapped,
            // (what a router compares engines by: the prompt tokens still to run before their first tokens, of the sequences waiting and of those whose prompt is
            // being read (a start the prefix cache holds is counted until it is found), the tokens the running sequences hold in the cache, and the rate prompts
            // have run at, the queue's time from it)
            self.queued_tokens(),
            self.active.iter().map(|s| s.done as u64).sum(),
            st.pass_tokens,
            st.pass_ns,
            self.queued_uncached(),
            st.window_lost,
            st.window_lost_tokens,
            st.swap_no_room,
            st.wide_passes,
            st.wide_prompts,
            st.wide_tokens,
        ]) {
            a.store(v, Relaxed);
        }
        // (the waiting sequences by their request's class: its priority and its key, bounded labels; counted by the two first, labelled once a class)
        let a = self.rt.admission();
        let mut raw: std::collections::BTreeMap<(i32, u64), u64> = Default::default();
        for s in &self.waiting {
            let key = if a.keys.is_some() { s.key } else { s.key.min(1) };
            *raw.entry((if a.priority { s.priority } else { 0 }, key)).or_insert(0) += 1;
        }
        let mut by: std::collections::BTreeMap<(String, String), u64> = Default::default();
        let mut seen = self.labels.clone();
        for ((p, k), n) in raw {
            *by.entry(a.label_of(p, k, &mut seen)).or_insert(0) += n;
        }
        self.rt.figures.waiting_by(&by);
    }

    /// One round: the sequences that are asked to end end, waiting ones are taken in while there is room, one prompt chunk, one decode step. On an error nothing is sure of the pages: the caller sends every sequence back where the GPU had no memory for the step (`squeeze`), else ends them all (`fail`).
    pub fn tick(&mut self) -> Result<()> {
        self.rounds += 1;
        let t = std::time::Instant::now();
        let ta = std::time::Instant::now();
        // (the step's GPU current on this thread, whatever looked at another GPU since the last round)
        self.be.make_current()?;
        self.read_memory();
        match self.memory.resize_at {
            Some((a, _)) if self.rounds == a => self.resize_cache(0.25),
            Some((_, b)) if self.rounds == b => self.resize_cache(1.0),
            _ => {}
        }
        match self.memory.places_rounds {
            Some((a, _)) if self.rounds == a => _ = self.resize_places(0.25),
            Some((_, b)) if self.rounds == b => _ = self.resize_places(1.0),
            _ => {}
        }
        self.reap()?;
        self.join_loaded(false)?;
        self.price_again();
        let came = self.stats.prompt;
        let gathering = self.admit()?;
        self.settle_rooms();
        if gathering && self.active.is_empty() && self.loading.is_empty() {
            // (nothing runs while a batch gathers: the round waits a moment, not a spin)
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if self.active.is_empty() && !self.loading.is_empty() {
            // (nothing else to step: the first copy back is waited for)
            self.join_loaded(true)?;
        }
        if self.flight.is_none() && self.loading.is_empty() && !self.active.is_empty() && self.active.iter().all(|s| !s.prefilling && held(s, 0)) {
            // (every sequence waits for its request to count what it made: the round waits a moment for it, not a spin that takes its thread's time)
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
        let admitted = self.stats.prompt != came;
        self.stats.admit_ns += ta.elapsed().as_nanos() as u64;
        if self.be.blocks().is_some() {
            self.block_round()?;
            self.flush();
            self.stats.tick_ns += t.elapsed().as_nanos() as u64;
            self.gauges();
            return Ok(());
        }
        if self.be.one_step() {
            // (a round is one step: a token for every sequence that is decoding and, beside them, the prompts' chunks; nothing waits for the other's pass)
            self.round_one_step()?;
            self.flush();
            self.kv_flush();
            self.stats.tick_ns += t.elapsed().as_nanos() as u64;
            self.gauges();
            return Ok(());
        }
        let passes = self.stats.prefill_rounds;
        self.pass_tokens = 0;
        self.prefill_step()?;
        // (the first token of a prompt that ended goes to its request now, not after the round's decode step)
        self.flush();
        // Requests that come in together are taken in over a few milliseconds: after a short pass for prompts that were taken in this round, the next round takes in the rest before the decode step
        // (which would be 17 ms of the earlier prompts' decoding between the passes), at most MAX_SKIPS rounds in a row so that a sequence that is decoding is never left for long.
        // After a pass of a long prompt (a first token is 350 ms of it) with more prompts still to run, the decode step likewise waits for up to MAX_LONG_SKIPS passes: a decode step between each two of 8 prompts of
        // 2,000 tokens put 7 x 17 ms into their mean first token (3.5% of it), and the sequences that are decoding wait two passes longer, not seven steps' worth.
        let more = self.active.iter().any(|s| s.prefilling) || !self.waiting.is_empty();
        let ran = self.stats.prefill_rounds != passes;
        if ran
            && ((admitted && self.pass_tokens <= SHORT_PASS && self.skips < MAX_SKIPS)
                || (more && self.pass_tokens > SHORT_PASS && self.skips < MAX_LONG_SKIPS))
        {
            self.skips += 1;
            self.kv_flush();
            self.stats.tick_ns += t.elapsed().as_nanos() as u64;
            self.gauges();
            return Ok(());
        }
        self.skips = 0;
        self.decode_step()?;
        self.flush();
        self.kv_flush();
        self.stats.tick_ns += t.elapsed().as_nanos() as u64;
        self.gauges();
        Ok(())
    }

    fn flush(&mut self) {
        if !self.pending.is_empty() {
            let _ = self.emit.send(std::mem::take(&mut self.pending));
        }
    }

    /// Returns once every request has what the rounds so far gave it: `flush` hands that to a thread of its own, which may come later than the next round.
    #[cfg(feature = "dev")]
    pub fn delivered(&self) {
        let (last, came) = std::sync::mpsc::channel();
        if self.emit.send(vec![(last, Ev::End(Ok(Finish::Stopped)))]).is_ok() {
            let _ = came.recv();
        }
    }

    /// Every sequence ended with `msg`, the pages all free again.
    pub fn fail(&mut self, err: &crate::ffi::Error) {
        // (its GPU current for what it lets go: where that fails, the error the sequences end with says what went wrong)
        let _ = self.be.make_current();
        // (a step in flight: its samples are not taken)
        if self.flight.take().is_some() {
            self.be.abandon();
        }
        for s in &self.loading {
            let _ = self.be.swap_ready(s.pages[0], true, &mut self.store);
        }
        // (the embedding requests that wait: the error too)
        for q in self.embeds.drain(..) {
            let _ = q.e.out.send(Err(err.clone()));
        }
        let all: Vec<Seq> = self.active.drain(..).chain(self.waiting.drain(..)).chain(self.loading.drain(..)).collect();
        for s in all {
            if let Some(t) = s.swapped {
                self.be.swap_drop(t, &mut self.store);
            }
            self.rt.figures.finished("error", s.began, &s.trace, s.generated);
            self.pending.push((s.out.clone(), Ev::End(Err(err.clone()))));
        }
        self.settle_rooms();
        self.empty_all();
        self.flush();
        self.gauges();
    }

    /// Every slot emptied, or every page cleared and free (nothing is sure of them after a step that failed), kept sequences and cached pages with them.
    fn empty_all(&mut self) {
        let _ = self.be.lost();
        // (nor of the rows a draft head was to read later, which are their slots', nor of a round's time)
        self.trial.end();
        self.round_from = None;
        if let Some(k) = self.be.slots() {
            // (every slot emptied)
            let all: Vec<i32> = (0..k as i32).collect();
            let _ = self.be.release(&all);
            self.kept.clear();
            self.free = Some(all.into_iter().rev().collect());
            return;
        }
        self.pager = Pager::new(self.be.pages());
        // (nothing is sure of the pages: every one is cleared, so that the extra memory they hold goes back)
        let all: Vec<i32> = (0..self.be.pages() as i32).collect();
        let _ = self.be.release(&all);
    }

    /// A step found no GPU memory (`err`, `Error::out_of_memory`: another program took what was free since the load). Unlike `fail`, nothing ends for it but a
    /// sequence memory has held back for longer than MEMORY_PATIENCE: the step in flight is given up, every sequence that ran (or was being copied back) is sent back
    /// to wait, first in its place, and runs again from its tokens (its stream goes on whole, as one sent back for room does), nothing is let in for a while (MEMORY_WAIT,
    /// doubled at each such step up to MEMORY_WAIT_MOST), and half as many run together as did until the steps have had their memory for MEMORY_CLEAR. One held back past
    /// MEMORY_PATIENCE ends with MEMORY_TAKEN (answered 503 with `Retry-After`). The server goes on serving; `Context::pressure` says what happened.
    pub fn squeeze(&mut self, err: &crate::ffi::Error) {
        let _ = self.be.make_current();
        let now = std::time::Instant::now();
        let cap = self.memory.short.map_or(usize::MAX, |s| s.cap).min((self.active.len() + self.loading.len()).div_ceil(2)).max(1);
        let wait = self.memory.short.map_or(self.memory.wait, |s| (s.wait * 2).min(MEMORY_WAIT_MOST));
        let short = Short { last: now, until: now + wait, wait, cap };
        self.memory.short = Some(short);
        let (sent, ended) = self.send_back(Some(now));
        eprintln!(
            "glyd: a step found no GPU memory ({err}): another program may have taken it. {sent} requests sent back to wait, {ended} ended; at most {} run together until it is free",
            short.cap
        );
        let t = crate::monitor::clock();
        self.rt.press(|p| {
            p.shorts += 1;
            p.short_at = Some(t);
            p.short_error = Some(err.msg.clone());
            p.sent_back += sent;
            p.ended += ended;
            p.holding = true;
        });
        // (and the cache made smaller, where it can be: the memory the step did not find is the GPU's again)
        self.shrink_cache();
        self.flush();
        self.gauges();
    }

    /// Every sequence that runs (or is being copied back) sent back to wait, first in its place, to run again from its tokens (its stream goes on whole, as one
    /// sent back for room does), the step in flight given up and every slot emptied. `short`: for a step that found no GPU memory at that time (`squeeze`): a
    /// sequence memory has held back for longer than MEMORY_PATIENCE ends with MEMORY_TAKEN instead. The sequences sent back and those ended.
    fn send_back(&mut self, short: Option<std::time::Instant>) -> (u64, u64) {
        if self.flight.take().is_some() {
            self.be.abandon();
        }
        // (the copies back in flight finished and their images let go in the store, before their slots are emptied)
        for s in &self.loading {
            let _ = self.be.swap_ready(s.pages[0], true, &mut self.store);
        }
        let back: Vec<Seq> = self.active.drain(..).chain(self.loading.drain(..)).collect();
        self.empty_all();
        let (mut sent, mut ended) = (0u64, 0u64);
        for mut s in back {
            if let Some(t) = s.swapped.take() {
                self.be.swap_drop(t, &mut self.store);
            }
            if let Some(now) = short {
                let first = *s.short.get_or_insert(now);
                if now.duration_since(first) >= self.memory.patience {
                    ended += 1;
                    self.rt.figures.refused_for(503, "gpu_memory");
                    self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                    self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Busy, MEMORY_TAKEN)))));
                    continue;
                }
            }
            s.pages.clear();
            s.done = 0;
            s.published = 0;
            s.chain = block_root(s.scope);
            s.head_names = None;
            // (as `unrun` has it)
            s.ahead = Default::default();
            s.prefilling = true;
            self.replays(&mut s);
            s.resumed.fetch_add(1, Relaxed);
            self.stats.preempted += 1;
            self.stats.sent_back[Sent::Memory as usize] += 1;
            sent += 1;
            let at = self.place(&s, true);
            self.waiting.insert(at, s);
        }
        (sent, ended)
    }

    /// Memory given back to the GPU: the expert cache's places first, half their share at a time down to CACHE_LEAST of them and a token's experts
    /// (`resize_places`: no sequence is sent back for them, the experts they no longer hold are copied in as they are asked for); where they are at their
    /// least, or there are none, or the GPU has no memory for a layer's new places, the KV cache made half its share of the plan's bytes (`resize_cache`),
    /// down to CACHE_LEAST of them, where the step can make it another size and the last smaller share made it smaller.
    fn shrink_cache(&mut self) {
        if self.memory.unmade.is_some() {
            return;
        }
        if self.memory.places > CACHE_LEAST
            && !self.memory.places_floor
            && self.be.expert_cache_size().is_some()
            && self.resize_places(self.memory.places / 2.0)
        {
            return;
        }
        if self.memory.share > CACHE_LEAST && !self.memory.floor && self.be.cache_size().is_some() {
            self.resize_cache((self.memory.share / 2.0).max(CACHE_LEAST));
        }
    }

    /// #247: the step's expert cache's places made again at `share` of the number they were loaded with (`ModelStep::resize_experts`; at least CACHE_LEAST
    /// of it and a token's experts a layer): fewer, so that memory another program wants is the GPU's again while it holds it; as many as loaded once it gave
    /// it back. Between steps, and no sequence is sent back for it: the experts the places no longer hold are copied in from the computer's memory as calls
    /// ask for them, as on a smaller GPU, and the products over the places are the same, so every reply is the one it was to be. Not while a step launched
    /// ahead is in flight (the next reading's). `Context::pressure` says what the places hold. Whether they were made another number: a GPU without the
    /// memory for a layer's new places leaves the layers as they are (the KV cache then gives memory back first: `shrink_cache`); any other failure is an
    /// engine's, and every sequence ends.
    fn resize_places(&mut self, share: f64) -> bool {
        let Some((before, full)) = self.be.expert_cache_size() else { return false };
        if self.flight.is_some() {
            return false;
        }
        let share = share.clamp(CACHE_LEAST, 1.0);
        let _ = self.be.make_current();
        self.memory.places_at = Some(std::time::Instant::now());
        let t = crate::monitor::clock();
        let made = match self.be.resize_experts(share) {
            Ok(now) => {
                self.memory.places_floor = share < 1.0 && now >= before;
                self.memory.places = share;
                self.rt.press(|p| p.places_resized(now, full, t));
                let how = match now.cmp(&before) {
                    std::cmp::Ordering::Less => "holds fewer places",
                    std::cmp::Ordering::Greater => "holds more places",
                    std::cmp::Ordering::Equal => "holds as many places",
                };
                eprintln!(
                    "glyd: the expert cache {how}: {} MiB of its {} MiB on the GPU, the other experts copied in as they are asked for",
                    now >> 20,
                    full >> 20
                );
                true
            }
            Err(e) if e.out_of_memory() => {
                // (the layers made again so far hold their new places, the others their old: what they hold now is said)
                if let Some((now, full)) = self.be.expert_cache_size() {
                    self.rt.press(|p| p.places_resized(now, full, t));
                }
                eprintln!("glyd: the expert cache's places could not be made again at {:.0}% ({e}): the GPU has no memory for them now", share * 100.0);
                false
            }
            Err(e) => {
                let e = Error(format!("the expert cache's places could not be made again at {:.0}% of them: {e}", share * 100.0));
                self.rt.fail(&e.msg);
                self.fail(&e);
                false
            }
        };
        self.gauges();
        made
    }

    /// #247: the step's pools of keys and values made again at `share` of the plan's bytes (`ModelStep::resize_cache`): smaller, so that memory another
    /// program wants is the GPU's again while it holds it; whole again once it gave it back. Every sequence that runs is sent back to wait first and runs again
    /// from its tokens (`send_back`), and those copied to the host are run again from theirs too (their copies name the old pools' places): their streams go on
    /// whole. `Context::pressure` says what the cache holds. Where another program takes the memory the old pools gave back before the new are made (their
    /// allocation finds none), the pools are made once there is memory (`remake`), the requests waiting meanwhile; any other failure is an engine's: every
    /// sequence ends.
    fn resize_cache(&mut self, share: f64) {
        let Some((before, full)) = self.be.cache_size() else { return };
        let _ = self.be.make_current();
        let (sent, _) = self.send_back(None);
        let replay = self.replay;
        for s in self.waiting.iter_mut() {
            if let Some(t) = s.swapped.take() {
                self.be.swap_drop(t, &mut self.store);
                (s.done, s.published, s.chain, s.head_names, s.prefilling) = (0, 0, block_root(s.scope), None, true);
                if replay {
                    Self::replay_of(s);
                }
            }
        }
        // (the blocks kept by name, and the sequences kept in slots, go with the pools)
        self.empty_all();
        let was = self.memory.share;
        match self.be.resize_cache(share) {
            Ok(now) => self.resized(share, before, now, full, sent),
            Err(e) if e.out_of_memory() => {
                // (what is made again is the share the cache served at, or the smaller one asked)
                self.memory.unmade = Some(share.min(was));
                let now = std::time::Instant::now();
                for s in self.waiting.iter_mut() {
                    s.short.get_or_insert(now);
                }
                eprintln!(
                    "glyd: the KV cache's memory was taken by another program before it was made again ({e}): it is made once there is memory; requests wait"
                );
                let t = crate::monitor::clock();
                self.rt.press(|p| {
                    p.shorts += 1;
                    p.short_at = Some(t);
                    p.short_error = Some(e.msg.clone());
                    p.sent_back += sent;
                    p.holding = true;
                });
            }
            Err(e) => {
                let e = Error(format!("the KV cache could not be made again at {:.0}% of its plan's memory: {e}", share * 100.0));
                self.rt.fail(&e.msg);
                self.fail(&e);
            }
        }
        self.flush();
        self.gauges();
    }

    /// #451: every block the step holds by name copied to the host tier, where it is on (within its bytes, the least recently used let go): a few at a time,
    /// so that what is copied and not yet in the store never comes to more than KEEP_AT_ONCE blocks.
    fn keep_named(&mut self) -> Result<()> {
        const KEEP_AT_ONCE: usize = 64;
        self.be.make_current()?;
        if self.host.is_none() || self.free.is_none() {
            return Ok(());
        }
        let names: Vec<u128> = self.be.names_held().into_iter().filter(|&k| !self.store.contains(k)).collect();
        for some in names.chunks(KEEP_AT_ONCE) {
            self.be.host_save(some)?;
            self.host_keep();
        }
        Ok(())
    }

    /// #451, a server's first level of sleep, asked while nothing runs or waits (`idle`): the blocks of the conversations kept go to the host tier
    /// (`keep_named`), and the step's pools of keys and values are the GPU's again. The weights stay. Nothing runs until `wake`. The bytes given back.
    pub fn rest(&mut self) -> Result<u64> {
        if self.be.cache_size().is_none() {
            return Err(Error(
                "this model's engine does not give its KV cache back while it is loaded (its keys and values are not in pools made for serving)".into(),
            ));
        }
        self.keep_named()?;
        self.empty_all();
        let given = self.be.let_go_cache()?;
        self.kv_flush();
        self.gauges();
        Ok(given)
    }

    /// Whether the step's pools are given back and not made again.
    pub fn unmade(&self) -> bool {
        self.memory.unmade.is_some()
    }

    /// The pools `rest` gave back made again, whole. An error leaves the step without them: `wake` may be asked again (the GPU's memory was another
    /// program's), and nothing runs before.
    pub fn wake(&mut self) -> Result<()> {
        self.be.make_current()?;
        self.be.resize_cache(1.0)?;
        (self.memory.share, self.memory.floor, self.memory.unmade) = (1.0, false, None);
        self.gauges();
        Ok(())
    }

    /// #451, a server's second level, whose engine is let go after this: the blocks of the conversations kept, those the step held by name among them, for
    /// the scheduler of the engine loaded in its place (`take_in`). None: the host tier is off.
    pub fn hand_over(&mut self) -> Result<Option<crate::kv_host::HostPages>> {
        let saved = self.keep_named();
        self.kv_flush();
        let kept = (saved.is_ok() && self.host.is_some()).then(|| std::mem::replace(&mut self.store, crate::kv_host::HostPages::new(0)).named_only());
        if let Some(log) = &self.rt.kv_events {
            // (the engine goes with the blocks its GPU holds: what is found by name from now on is what is handed over)
            use crate::kv_events::{Event, Medium::Gpu};
            let gone = self.be.names_held();
            match kept {
                Some(_) if gone.is_empty() => {}
                Some(_) => log.push(vec![Event::Removed { blocks: gone, medium: Gpu }]),
                None => log.push(vec![Event::Cleared]),
            }
        }
        saved.map(|()| kept)
    }

    /// The blocks an earlier scheduler of the same model kept (`hand_over`), where this one's host tier is on.
    pub fn take_in(&mut self, kept: crate::kv_host::HostPages) {
        if self.host.is_some() {
            self.store.take_in(kept);
        } else if let Some(log) = &self.rt.kv_events {
            // (no tier to hold them: they are found no more)
            log.push(vec![crate::kv_events::Event::Removed { blocks: kept.names(), medium: crate::kv_events::Medium::Cpu }]);
        }
        self.gauges();
    }

    /// The cache made at `share` (it holds `now` of the `full` bytes the plan gave it; `before` before), said in the status and the log.
    fn resized(&mut self, share: f64, before: u64, now: u64, full: u64, sent: u64) {
        self.memory.floor = share < 1.0 && now >= before;
        (self.memory.share, self.memory.resized_at, self.memory.unmade) = (share, Some(std::time::Instant::now()), None);
        let t = crate::monitor::clock();
        // (the requests sent back for it are counted as those a step that found no memory sends back are: the log below says the same number)
        self.rt.press(|p| {
            p.resized(now, full, t);
            p.sent_back += sent;
        });
        let how = match now.cmp(&before) {
            std::cmp::Ordering::Less => "was made smaller",
            std::cmp::Ordering::Greater => "was made larger",
            std::cmp::Ordering::Equal => "was made again",
        };
        eprintln!("glyd: the KV cache {how} at {} MiB of its {} MiB ({sent} requests sent back to wait, run again from their tokens)", now >> 20, full >> 20);
    }

    /// The pools given back and not made again (`Memory::unmade`): made at their share where there is memory now; else the requests that have waited past
    /// MEMORY_PATIENCE end with MEMORY_TAKEN (503), as those a step without memory holds back.
    fn remake(&mut self, share: f64) {
        let _ = self.be.make_current();
        match self.be.resize_cache(share) {
            Ok(now) => {
                let full = self.rt.pressure().cache_full;
                self.resized(share, 0, now, full, 0);
                self.rt.press(|p| p.holding = false);
            }
            Err(e) if e.out_of_memory() => {
                let now = std::time::Instant::now();
                let patience = self.memory.patience;
                let mut kept = VecDeque::new();
                for mut s in std::mem::take(&mut self.waiting) {
                    if now.duration_since(*s.short.get_or_insert(now)) >= patience {
                        self.rt.figures.refused_for(503, "gpu_memory");
                        self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                        self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Busy, MEMORY_TAKEN)))));
                        self.rt.press(|p| p.ended += 1);
                    } else {
                        kept.push_back(s);
                    }
                }
                self.waiting = kept;
                self.flush();
            }
            Err(e) => {
                let e = Error(format!("the KV cache could not be made again at {:.0}% of its plan's memory: {e}", share * 100.0));
                self.rt.fail(&e.msg);
                self.fail(&e);
            }
        }
        self.gauges();
    }

    /// While nothing runs: what other programs hold of the GPU read as a round reads it (`read_memory`, once a second at most), the step's GPU made current
    /// first. A server whose model is idle still sees memory another program takes (`glyd ps`, `/v1/glyd/info`'s `memory.pressure`); before, nothing was
    /// read until the next request. An error making the GPU current is the next round's to meet and say.
    pub fn read_idle(&mut self) {
        if self.be.make_current().is_ok() {
            self.read_memory();
        }
    }

    /// Once a second: what other programs hold of the GPU read for the status (`Context::pressure`), and a squeeze whose steps have had their memory for MEMORY_CLEAR over.
    fn read_memory(&mut self) {
        let now = std::time::Instant::now();
        if self.memory.short.is_some_and(|s| now.duration_since(s.last) >= MEMORY_CLEAR) {
            self.memory.short = None;
            // (a later squeeze is a new one: a sequence waits MEMORY_PATIENCE from its first step without memory in it)
            self.active.iter_mut().chain(self.waiting.iter_mut()).chain(self.loading.iter_mut()).for_each(|s| s.short = None);
            self.rt.press(|p| p.holding = false);
            eprintln!("glyd: the GPU's steps have had their memory for {} seconds: as many requests run together as before", MEMORY_CLEAR.as_secs());
        }
        if self.memory.read_at.is_some_and(|t| now.duration_since(t) < self.memory.read_every) {
            return;
        }
        self.memory.read_at = Some(now);
        if let Some(others) = self.be.others_hold() {
            let t = crate::monitor::clock();
            let mut said = None;
            self.rt.press(|p| {
                let was = p.since.is_some();
                p.read(others, t);
                if p.since.is_some() != was {
                    said = p.words();
                }
            });
            if let Some(w) = said {
                eprintln!("glyd: {w}");
            }
        }
        self.weigh_cache(now);
    }

    /// #247: the cache weighed at each reading of the memory (`read_memory`): made smaller where other programs hold memory past the floor and the GPU has less
    /// than CACHE_FREE_LOW free (the memory is wanted), half its share at a time and CACHE_EVERY apart; made whole again once they have held none past the
    /// floor for MEMORY_CLEAR and no step went short meanwhile: at once where nothing runs, else MEMORY_PATIENCE after it was last made smaller (the
    /// sequences that run are sent back for it, as for a smaller one).
    fn weigh_cache(&mut self, now: std::time::Instant) {
        if let Some(share) = self.memory.unmade {
            self.remake(share);
            return;
        }
        let (kv, experts) = (self.be.cache_size(), self.be.expert_cache_size());
        if kv.is_none() && experts.is_none() {
            return;
        }
        let mut p = self.rt.pressure();
        if p.cache_full == 0 && p.expert_full == 0 {
            // (what the caches hold said from the first reading on, as the plan made them)
            self.rt.press(|p| {
                if let Some((bytes, full)) = kv {
                    (p.cache_bytes, p.cache_full) = (bytes, full);
                }
                if let Some((bytes, full)) = experts {
                    (p.expert_bytes, p.expert_full) = (bytes, full);
                }
            });
            p = self.rt.pressure();
        }
        let since = self.memory.resized_at.map(|t| now.duration_since(t));
        let places_since = self.memory.places_at.map(|t| now.duration_since(t));
        let wanted = p.since.is_some() && self.be.gpu_free().is_some_and(|f| f < CACHE_FREE_LOW);
        if wanted {
            // (CACHE_EVERY after the last time either was made smaller)
            if since.is_none_or(|d| d >= self.memory.every) && places_since.is_none_or(|d| d >= self.memory.every) {
                self.shrink_cache();
            }
            return;
        }
        let clock = crate::monitor::clock();
        let quiet = p.since.is_none() && self.memory.short.is_none() && p.last_seen.is_none_or(|t| clock - t >= self.memory.clear.as_secs_f64());
        // (the places as many as loaded again at once: no sequence is sent back for them)
        if self.memory.places < 1.0 && quiet && places_since.is_some_and(|d| d >= self.memory.clear) {
            self.resize_places(1.0);
        }
        let idle = self.active.is_empty() && self.loading.is_empty();
        if self.memory.share < 1.0 && quiet && since.is_some_and(|d| d >= self.memory.clear && (idle || d >= self.memory.patience)) {
            self.resize_cache(1.0);
        }
    }

    fn reap(&mut self) -> Result<()> {
        self.time_out()?;
        self.count_late()?;
        let mut i = 0;
        while i < self.active.len() {
            if self.active[i].abort.load(Relaxed) {
                self.finish(i, Finish::Stopped)?;
            } else {
                i += 1;
            }
        }
        let mut i = 0;
        while i < self.loading.len() {
            if self.loading[i].abort.load(Relaxed) {
                let mut s = self.loading.remove(i);
                // (its copy back finished and its image let go in the store, before its slot is emptied)
                self.be.swap_ready(s.pages[0], true, &mut self.store)?;
                self.give_back(&mut s)?;
                self.rt.figures.finished("stopped", s.began, &s.trace, s.generated);
                self.pending.push((s.out.clone(), Ev::End(Ok(Finish::Stopped))));
            } else {
                i += 1;
            }
        }
        let gone: Vec<usize> = self.waiting.iter().enumerate().filter(|(_, s)| s.abort.load(Relaxed)).map(|(i, _)| i).collect();
        for i in gone.into_iter().rev() {
            if let Some(s) = self.waiting.remove(i) {
                // (one swapped to the host lets its copy go)
                if let Some(t) = s.swapped {
                    self.be.swap_drop(t, &mut self.store);
                }
                self.rt.figures.finished("stopped", s.began, &s.trace, s.generated);
                self.pending.push((s.out.clone(), Ev::End(Ok(Finish::Stopped))));
            }
        }
        Ok(())
    }

    /// The counted replies whose count has not come for `held_most` ended with an error (`HELD_MOST`): their request's thread, which counts their tokens,
    /// has gone or is stuck, and they would otherwise wait for ever, their place and their cache held.
    fn count_late(&mut self) -> Result<()> {
        let now = std::time::Instant::now();
        let mut i = 0;
        while i < self.active.len() {
            let flying = self.flight.as_ref().is_some_and(|f| f.of(self.active[i].id).1.is_some()) as usize;
            let s = &mut self.active[i];
            if s.prefilling || !held(s, flying) {
                s.held_since = None;
                i += 1;
                continue;
            }
            if now.duration_since(*s.held_since.get_or_insert(now)) < self.held_most {
                i += 1;
                continue;
            }
            let mut s = self.unrun(i);
            self.give_back(&mut s)?;
            self.rt.figures.finished("error", s.began, &s.trace, s.generated);
            let words = format!("the reply's tokens were not counted by its request for {} s: it was ended", self.held_most.as_secs());
            self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Other, words)))));
        }
        Ok(())
    }

    /// The sequences past the operator's bounds ended (`ops::Admission`, SGLang's waiting and running timeouts): one that has waited `waiting_timeout` since it
    /// came and has not run, and one that has run `running_timeout` since it was first let in (running, being copied back, or sent back to wait), each with an
    /// error of the kind answered 503 in SGLang's words, counted by its bound (`glyd_requests_refused_total`).
    fn time_out(&mut self) -> Result<()> {
        let (wait, run) = {
            let a = self.rt.admission();
            (a.waiting_timeout, a.running_timeout)
        };
        if wait.is_none() && run.is_none() {
            return Ok(());
        }
        let now = std::time::Instant::now();
        let over = |s: &Seq| -> Option<(&'static str, &'static str)> {
            match s.ran {
                Some(t) => run.filter(|&r| now.duration_since(t) >= r).map(|_| ("running_timeout", crate::ops::RUNNING_TIMEOUT)),
                None => wait.filter(|&w| now.duration_since(s.began) >= w).map(|_| ("waiting_timeout", crate::ops::WAITING_TIMEOUT)),
            }
        };
        let mut ended = Vec::new();
        let mut i = 0;
        while i < self.active.len() {
            match over(&self.active[i]) {
                Some(why) => {
                    let mut s = self.unrun(i);
                    self.give_back(&mut s)?;
                    ended.push((s, why));
                }
                None => i += 1,
            }
        }
        let mut i = 0;
        while i < self.loading.len() {
            match over(&self.loading[i]) {
                Some(why) => {
                    let mut s = self.loading.remove(i);
                    self.be.swap_ready(s.pages[0], true, &mut self.store)?;
                    self.give_back(&mut s)?;
                    ended.push((s, why));
                }
                None => i += 1,
            }
        }
        let mut i = 0;
        while i < self.waiting.len() {
            match over(&self.waiting[i]) {
                Some(why) => {
                    let s = self.waiting.remove(i).expect("a waiting sequence");
                    // (one swapped to the host lets its copy go)
                    if let Some(t) = s.swapped {
                        self.be.swap_drop(t, &mut self.store);
                    }
                    ended.push((s, why));
                }
                None => i += 1,
            }
        }
        for (s, (reason, words)) in ended {
            self.rt.figures.refused_for(503, reason);
            self.rt.figures.finished("error", s.began, &s.trace, s.generated);
            self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Busy, words)))));
        }
        Ok(())
    }

    /// The sequences whose copy back from the host is done (`ModelStep::swap_ready`) join the running ones, in the order they came back; with `wait`, the first is waited for.
    fn join_loaded(&mut self, wait: bool) -> Result<()> {
        #[cfg(feature = "dev")]
        let every = self.copies_waited;
        #[cfg(not(feature = "dev"))]
        let every = false;
        let mut i = 0;
        while i < self.loading.len() {
            if self.be.swap_ready(self.loading[i].pages[0], every || wait && i == 0, &mut self.store)? {
                let s = self.loading.remove(i);
                self.active.push(s);
            } else {
                i += 1;
            }
        }
        Ok(())
    }

    /// Whether the sequence with this id is still there (running, waiting, or being copied back).
    fn alive(&self, id: u64) -> bool {
        self.active.iter().chain(&self.loading).any(|s| s.id == id) || self.waiting.iter().any(|s| s.id == id)
    }

    /// A waiting sequence that lost a block waits until the sequences that were running with it are gone. And one whose start a running sequence of its scope is still
    /// running as its own prompt waits for that, to share it (`take_slot`) and not run the same tokens beside it, where the step shares starts of any length: while at
    /// least a chunk of what the two have in common is not run yet. (A round runs a chunk of the other's prompt, so waiting for less than a chunk costs more than
    /// running those tokens does; the last of the common start, less than a chunk, the two run side by side.) It waits no longer than its own prompt would take.
    fn held(&self, s: &Seq) -> bool {
        if s.after.iter().any(|&id| self.alive(id)) {
            return true;
        }
        if self.adapter_held(s) {
            return true;
        }
        // (a swapped one has its own cache to copy back: it shares no start)
        if s.swapped.is_some() || !self.keep || !self.be.shares_starts() {
            return false;
        }
        let chunk = self.be.part().max(KEEP_LEAST);
        let head = &s.tokens[..s.tokens.len().saturating_sub(1)];
        self.active.iter().any(|a| {
            let upto = a.done + chunk;
            a.scope == s.scope && a.prefilling && upto <= a.tokens.len().min(head.len()) && common(a.text(upto), (head, &s.shown)) >= upto
        })
    }

    /// The sequences waiting or running with adapter version `k` (src/server/adapters.rs: an unload waits for them, a version replaced is let go once there
    /// are none).
    pub fn adapter_users(&self, k: u32) -> usize {
        self.waiting.iter().chain(&self.active).chain(&self.loading).filter(|s| s.reply.adapter == k).count()
    }

    /// Adapter `a`, read while the server runs, served as adapter `k` from now on (`ModelStep::adapter_add`).
    pub fn adapter_add(&mut self, a: &crate::lora::Adapter, k: u32) -> Result<()> {
        self.be.adapter_add(a, k)
    }

    /// The adapter versions of `ks` that no sequence waits or runs with let go (`ModelStep::adapter_drop`): those let go.
    pub fn adapter_let_go(&mut self, ks: &[u32]) -> Vec<u32> {
        let free: Vec<u32> = ks.iter().copied().filter(|&k| self.adapter_users(k) == 0).collect();
        for &k in &free {
            self.be.adapter_drop(k);
        }
        free
    }

    /// The adapters of the sequences running (0, the base, left out), each once.
    fn adapters_running(&self) -> Vec<u32> {
        let mut running: Vec<u32> = self.active.iter().chain(&self.loading).map(|a| a.reply.adapter).filter(|&a| a > 0).collect();
        running.sort_unstable();
        running.dedup();
        running
    }

    /// Whether a sequence of adapter `k` (0: the base) would take the adapters of the sequences running past the step's slots for them
    /// (`ModelStep::adapter_slots`): its adapter is not one of theirs and they hold every slot. It waits for one of them to end.
    fn adapter_full(&self, k: u32) -> bool {
        let Some(slots) = self.be.adapter_slots().filter(|_| k > 0) else { return false };
        let running = self.adapters_running();
        !running.contains(&k) && running.len() >= slots
    }

    /// The waiting sequence that the adapters' slots are drained for (`block`): of those whose adapter finds no slot (`adapter_full`), the first that came
    /// among those of the best priority (served by priority), whether it has waited past the admission's aging bound. Without it a steady stream of
    /// requests for the adapters running would keep one for another adapter waiting for ever.
    fn adapter_block(&self) -> Option<(u64, u32, i32, bool)> {
        self.be.adapter_slots()?;
        let a = self.rt.admission();
        let band = |s: &Seq| if a.priority { s.priority } else { 0 };
        let s = self.waiting.iter().filter(|s| s.reply.adapter > 0 && self.adapter_full(s.reply.adapter)).min_by_key(|s| (band(s), s.id))?;
        Some((s.id, s.reply.adapter, band(s), s.began.elapsed() >= a.aging))
    }

    /// Whether waiting sequence `s` is held back for the adapters' slots: its adapter finds none (`adapter_full`); or another sequence waits for a slot
    /// (`block`) and `s`, of another adapter and no better priority, would take a slot that is free (a new adapter's) or, once that one has waited past the
    /// aging bound, keep one in use (an adapter running already). So the slots drain and the one waiting gets one. A base model's sequence is never held.
    fn adapter_held(&self, s: &Seq) -> bool {
        let k = s.reply.adapter;
        if k == 0 {
            return false;
        }
        if self.adapter_full(k) {
            return true;
        }
        if let Some((id, kb, band, aged)) = self.block {
            let mine = if self.rt.admission().priority { s.priority } else { 0 };
            if id != s.id && kb != k && mine >= band && (aged || !self.adapters_running().contains(&k)) {
                return true;
            }
        }
        // (last, so that only a sequence that may otherwise go asks for its adapter's copy: the oldest first)
        !self.be.adapter_ready(k)
    }

    /// Waiting sequences taken in, the oldest first (those that are not held back), while there are places and pages for the whole prompt and a page for each running sequence to grow into.
    /// The places are `users`, or the operator's fewer (`Knobs::max_active`); true where the sequences that have not run were held for the batch wait (`Knobs::batch_wait`).
    fn admit(&mut self) -> Result<bool> {
        self.be.adapter_poll();
        let mut cap = self.knobs.max_active.map_or(self.users, |m| m.clamp(1, self.users));
        if self.memory.unmade.is_some() {
            // (the cache's pools are not made: nothing runs until they are, `remake`)
            return Ok(!self.waiting.is_empty());
        }
        if let Some(short) = self.memory.short {
            // (GPU memory another program took: nothing is let in for a while after a step found none, and fewer run together until the squeeze is over)
            if std::time::Instant::now() < short.until {
                return Ok(!self.waiting.is_empty());
            }
            cap = cap.min(short.cap);
        }
        // (TensorRT-LLM's batch wait: sequences that have not run are let in once as many wait as there are places, or once the first of them has waited the bound)
        let held = self.knobs.batch_wait.is_some_and(|w| {
            let places = cap.saturating_sub(self.active.len() + self.loading.len());
            let fresh: Vec<&Seq> = self.waiting.iter().filter(|s| s.ran.is_none()).collect();
            !fresh.is_empty() && fresh.len() < places && fresh.iter().all(|s| s.began.elapsed() < w)
        });
        // (SGLang's preemption on arrival, served by priority: a sequence that finds no place or no room may have a less preferred one sent back for it)
        let preempts = self.by_priority() && self.rt.admission().preempt_over.is_some();
        loop {
            let full = self.active.len() + self.loading.len() >= cap;
            if full && !preempts {
                break;
            }
            // a sequence that must run alone runs when nothing else does, and nothing else is let in while it waits or runs
            if self.active.iter().any(|s| s.solo) {
                break;
            }
            let k = match self.waiting.iter().position(|s| s.solo) {
                Some(k) if self.active.is_empty() => k,
                Some(_) => break,
                None => match self.next_waiting(held) {
                    Some(k) => k,
                    None => break,
                },
            };
            if full {
                if !self.preempt_for(k)? {
                    break;
                }
                continue;
            }
            if self.free.is_some() {
                if !self.admit_slot(k)? {
                    if self.preempt_for(k)? {
                        continue;
                    }
                    break;
                }
                continue;
            }
            let need = self.waiting[k].tokens.len().div_ceil(PAGE) + 1;
            if self.pager.available() < need + self.active.len() {
                if !self.active.is_empty() && self.preempt_for(k)? {
                    continue;
                }
                if self.active.is_empty() {
                    // nothing will free a page: this one never fits
                    let s = self.waiting.remove(k).expect("a waiting sequence");
                    self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                    self.pending.push((
                        s.out.clone(),
                        Ev::End(Err(Error::of(Kind::Request, format!("{} tokens, where the cache holds {} blocks", s.tokens.len(), self.pager.pages())))),
                    ));
                    continue;
                }
                break;
            }
            let mut s = self.waiting.remove(k).expect("a waiting sequence");
            // (a step on shared pages reads no images: a prompt with them ends in words)
            if let Err(e) = self
                .be
                .images(-1, &s.tokens[..s.prompt], &s.images)
                .and_then(|_| self.be.adapter(-1, s.reply.adapter))
                .and_then(|_| self.be.prompt_len(-1, s.asked))
            {
                self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                self.pending.push((s.out.clone(), Ev::End(Err(e))));
                continue;
            }
            s.trace.admit();
            let first = s.ran.is_none();
            s.ran.get_or_insert_with(std::time::Instant::now);
            // the pages of an earlier sequence with the same first tokens (at least the last token is run, for the logits)
            let root = block_root(s.scope);
            let most = head_of(&s).len() / PAGE;
            let mut hit = self.pager.lookup_in(root, &s.tokens, &s.shown, most);
            // (and after them, the blocks the host tier holds of it, copied back where that costs less than their recompute)
            if hit.len() < most && self.host.is_some() {
                self.copy_back(&s, root, most, &mut hit)?;
            }
            s.chain = s.names_of(&s.tokens[..hit.len() * PAGE]).last().copied().unwrap_or(root);
            s.published = hit.len();
            s.done = hit.len() * PAGE;
            // (what another engine read for it was not found in the cache)
            let found = self.handed(&s.abort).map_or(s.done, |n| n.min(s.done));
            s.found(found);
            s.pages = hit;
            s.prefilling = true;
            s.after.clear();
            self.stats.prompt += s.tokens.len() as u64;
            self.stats.hit += found as u64;
            if first {
                self.let_in(&s, s.tokens.len() - found);
            }
            // (the names its start was looked for by while it waited: not needed while it runs)
            s.head_names = None;
            self.active.push(s);
            self.tell(self.active.len() - 1);
        }
        Ok(held)
    }

    /// Sequence `s` let in to run for the first time, `uncached` of its prompt's tokens not found in the cache: counted by its class (`ops::Figures::admitted`),
    /// and those tokens charged to its key where the operator shares the turns among keys (`Fair`).
    fn let_in(&mut self, s: &Seq, uncached: usize) {
        let rt = self.rt.clone();
        let a = rt.admission();
        let (p, k) = a.label_of(s.priority, s.key, &mut self.labels);
        rt.figures.admitted(&p, &k);
        // (with them what another engine read for it: charged here, once)
        if let Some(r) = self.rooms.values_mut().find(|r| r.seq.as_ref().is_some_and(|q| Arc::ptr_eq(q, &s.abort))) {
            r.owed = 0;
        }
        self.charge_prompt((s.priority, s.key), uncached);
    }

    /// `tokens` of a prompt charged to the key of a request (`who`: its priority and its key), where the operator shares the turns among keys. A prompt read for
    /// another engine (`FOR_ANOTHER`) takes its turns and is counted to no key.
    fn charge_prompt(&mut self, who: (i32, u64), tokens: usize) {
        let rt = self.rt.clone();
        let a = rt.admission();
        if a.keys.is_none() {
            return;
        }
        self.fair.charge(who.1, tokens as i64);
        if who.1 != FOR_ANOTHER {
            let (_, k) = a.label_of(who.0, who.1, &mut self.labels);
            rt.figures.charged(&k, tokens as u64);
            rt.key_limits.spend(who.1, tokens as u64, std::time::Instant::now());
        }
    }

    /// A copy of sequence `s`'s adapter into a GPU slot, charged to its key as ADAPTER_SWITCH tokens where the operator shares the turns among keys
    /// (`Fair`): a key whose requests keep changing the slots waits behind the others for as many turns as that work takes.
    fn charge_switch(&mut self, s: &Seq) {
        let rt = self.rt.clone();
        let a = rt.admission();
        if a.keys.is_some() {
            self.fair.charge(s.key, ADAPTER_SWITCH);
            let (_, k) = a.label_of(s.priority, s.key, &mut self.labels);
            rt.figures.charged(&k, ADAPTER_SWITCH as u64);
        }
    }

    /// A token made for a sequence of the key `key`, charged to it where the operator shares the turns among keys.
    fn made(&mut self, priority: i32, key: u64) {
        self.charge_prompt((priority, key), 1);
    }

    /// The waiting sequence let in next (`admit`), of those not held back (`held`; with the batch wait, `batch`, of those that have run). With none of the
    /// operator's orders (#579, #580) the first of them in the queue's order, as it always was. With them:
    /// 1. TensorRT-LLM's wait cap (`ops::Admission::wait_cap`): of those that have waited past it, the one that came first, whatever its priority, key or order.
    /// 2. The best priority of those that may go (the queue is in its order: the first's); within it, one sent back to wait (it has run) first, as it was.
    /// 3. The key whose turn it is (`Fair`), where the operator gives rules of the keys (`ops::Admission::keys`) and more than one key waits.
    /// 4. Within it, the order (`ops::Order`) over the first ORDER_WINDOW of the priority's queue, one that has waited past the aging bound first.
    fn next_waiting(&mut self, batch: bool) -> Option<usize> {
        let rt = self.rt.clone();
        let a = rt.admission();
        let may = |s: &Seq| !(batch && s.ran.is_none());
        self.block = self.adapter_block();
        if a.wait_cap.is_none() && a.order == crate::ops::Order::Fcfs && a.keys.is_none() {
            return (0..self.waiting.len()).find(|&k| may(&self.waiting[k]) && !self.held(&self.waiting[k]));
        }
        if a.keys.is_some() {
            // (a key with nothing waiting keeps no credit, and one with nothing running either is forgotten)
            let waiting: Vec<u64> = self.waiting.iter().map(|s| s.key).collect();
            let alive: Vec<u64> = self.active.iter().chain(&self.loading).map(|s| s.key).collect();
            self.fair.settle(&waiting, &alive);
        }
        let free: Vec<usize> = (0..self.waiting.len()).filter(|&k| may(&self.waiting[k]) && !self.held(&self.waiting[k])).collect();
        let &first = free.first()?;
        let now = std::time::Instant::now();
        if let Some(cap) = a.wait_cap {
            let over = free.iter().copied().filter(|&k| self.waiting[k].ran.is_none() && now.duration_since(self.waiting[k].began) >= cap);
            if let Some(k) = over.min_by_key(|&k| self.waiting[k].id) {
                return Some(k);
            }
        }
        let band = |s: &Seq| if a.priority { s.priority } else { 0 };
        let b = band(&self.waiting[first]);
        let in_band: Vec<usize> = free.into_iter().filter(|&k| band(&self.waiting[k]) == b).collect();
        if let Some(&k) = in_band.iter().find(|&&k| self.waiting[k].ran.is_some()) {
            return Some(k);
        }
        // (the window an order looks at: the priority's first ORDER_WINDOW in arrival order; where the turns are shared among keys, each key's own first ones)
        let mut band = in_band;
        band.sort_by_key(|&k| self.waiting[k].id);
        let mut windows: Vec<(u64, Vec<usize>)> = Vec::new();
        for k in band {
            let key = if a.keys.is_some() { self.waiting[k].key } else { 0 };
            match windows.iter_mut().find(|w| w.0 == key) {
                Some(w) if w.1.len() < crate::ops::ORDER_WINDOW => w.1.push(k),
                Some(_) => {}
                None => windows.push((key, vec![k])),
            }
        }
        if a.order != crate::ops::Order::Fcfs {
            for k in windows.iter().flat_map(|w| w.1.clone()).collect::<Vec<_>>() {
                self.look(k);
            }
        }
        let pick = |me: &Self, set: &[usize]| -> usize {
            if a.order != crate::ops::Order::Fcfs {
                // (aging: one that has waited past the bound goes before those the order put ahead of it, the first that came first)
                if let Some(&k) = set.iter().find(|&&k| now.duration_since(me.waiting[k].began) >= a.aging) {
                    return k;
                }
            }
            let s = |k: usize| &me.waiting[k];
            let uncached = |k: usize| s(k).uncached.unwrap_or(s(k).tokens.len());
            match a.order {
                crate::ops::Order::Fcfs => set[0],
                crate::ops::Order::Lpm => {
                    *set.iter().max_by_key(|&&k| (s(k).tokens.len() - uncached(k).min(s(k).tokens.len()), std::cmp::Reverse(s(k).id))).expect("one")
                }
                crate::ops::Order::ShortestPrefill => *set.iter().min_by_key(|&&k| (uncached(k), s(k).id)).expect("one"),
            }
        };
        if let (Some(policy), true) = (&a.keys, windows.len() > 1) {
            let mut heads: Vec<(u64, i64, i64, usize)> = windows
                .iter()
                .map(|(key, set)| {
                    let k = pick(self, set);
                    let s = &self.waiting[k];
                    (*key, s.uncached.unwrap_or(s.tokens.len()).max(1) as i64, policy.rule(*key).weight as i64, k)
                })
                .collect();
            heads.sort_unstable_by_key(|h| h.0);
            let chosen = self.fair.choose(&heads.iter().map(|h| (h.0, h.1, h.2)).collect::<Vec<_>>())?;
            return heads.iter().find(|h| h.0 == chosen).map(|h| h.3);
        }
        Some(pick(self, &windows[0].1))
    }

    /// SGLang's preemption on arrival (`ops::Admission::preempt_over`, served by priority): waiting sequence `k`, which finds no place or no room, has the least
    /// preferred running sequence sent back for it (`preempt`: copied to the host or run again from its tokens, its stream going on whole once it is let in again)
    /// where its priority is lower than that one's by more than the operator's threshold. False where none is sent back.
    fn preempt_for(&mut self, k: usize) -> Result<bool> {
        let Some(over) = self.rt.admission().preempt_over.filter(|_| self.by_priority()) else { return Ok(false) };
        if self.active.is_empty() {
            return Ok(false);
        }
        let v = self.victim();
        if self.active[v].priority as i64 - self.waiting[k].priority as i64 <= over {
            return Ok(false);
        }
        // (one with tokens in the step in flight: that step lands first, as for room, and the choice is made again)
        if self.flying(self.active[v].id) {
            let f = self.flight.take().expect("a step in flight");
            self.land(f)?;
            return Ok(true);
        }
        self.preempt(v, true, Sent::Priority)?;
        Ok(true)
    }

    /// The block in the cached page `page`, which the GPU still holds and is about to be written again (`sp`: its name, the name before it, its tokens), kept in the
    /// host tier where it is on and does not hold it already (a block it holds is touched). A block the step cannot copy, or the store refuses, is let go as before.
    fn spill(&mut self, page: i32, sp: crate::kv::Spill) -> Result<()> {
        if self.host.is_none() {
            return Ok(());
        }
        if self.store.contains(sp.key) {
            self.store.touch(sp.key);
            return Ok(());
        }
        let t = std::time::Instant::now();
        let Some(block) = self.be.host_block(page)? else { return Ok(()) };
        let part = if sp.reply { crate::kv_host::Part::Reply } else { crate::kv_host::Part::Prompt };
        let h = self.host.as_mut().expect("on");
        h.rates.out(block.size() as usize, t.elapsed().as_secs_f64());
        if self.store.put(sp.key, sp.parent, part, block).unwrap_or(false) {
            if self.rt.kv_events.is_some() {
                let medium = crate::kv_events::Medium::Cpu;
                self.kv_out.push(crate::kv_events::Event::Stored { blocks: vec![sp.key], parent: sp.parent, tokens: sp.toks.to_vec(), medium });
            }
        }
        Ok(())
    }

    /// The named blocks a slot step copied to the host as it let them go (`ModelStep::host_spilled`) kept in the host tier, each with its parent and part as it was
    /// named (`HostTier::named`; `late` where the step no longer found the name when its copy came), where the tier is on and does not hold it already (a
    /// block it holds is touched); one the store refuses is let go as before.
    fn host_keep(&mut self) {
        let Some(h) = self.host.as_mut().filter(|_| self.free.is_some()) else { return };
        let mut refused = Vec::new();
        for (key, block) in self.be.host_spilled() {
            let late = h.late.remove(&key);
            // (one it knows no name of any more: as a prompt's first, used now)
            let (parent, reply, depth, used, tokens) = match h.named.get(&key).or(late.as_ref()) {
                Some(m) => (m.parent, m.reply, m.depth, m.used, m.toks.to_vec()),
                None => (None, false, 0, self.store.clock(), Vec::new()),
            };
            if self.store.contains(key) && !self.store.lacks_states(key, &block) {
                match h.whole {
                    true => self.store.used(&[key], used),
                    false => self.store.touch(key),
                }
                continue;
            }
            let part = if reply { crate::kv_host::Part::Reply } else { crate::kv_host::Part::Prompt };
            let kept = match h.whole {
                true => self.store.put_used(key, parent, part, block, used, depth),
                false => self.store.put(key, parent, part, block),
            };
            if kept.unwrap_or(false) && self.rt.kv_events.is_some() {
                self.kv_out.push(crate::kv_events::Event::Stored { blocks: vec![key], parent, tokens, medium: crate::kv_events::Medium::Cpu });
            }
            if !self.store.contains(key) {
                refused.push(key);
            }
        }
        // (a block the store had no place for is as one it let go: copied again once a request has asked for it since)
        if !refused.is_empty() {
            self.be.host_dropped(&refused);
        }
        // (a block that was owed and left without a copy after all: what it was named with goes too)
        if h.late.len() > self.be.host_copies().map_or(0, |c| c.owed) {
            h.late.retain(|k, _| self.be.host_owes(*k));
        }
    }

    /// A request for the conversation whose start is named `keys` was let in, and goes on from the first `held` of them: the last use, on the store's clock, of every block of that start, those the
    /// store holds and those the step does (their copies come later), whether the request goes on from the GPU's blocks, from the store's or from none. Eviction then takes the conversation asked
    /// for longest ago, and all of it before any of the next. That use, which the blocks named for the request have. 0, before every use, where the full store has no place for the conversation
    /// (`HostPages::let_in`): nothing it adds takes the place of what the store holds. Nothing where the store is not ordered so (`HostTier::whole`).
    fn host_used(&mut self, keys: &[u128], held: usize) -> u64 {
        let Some(h) = self.host.as_mut().filter(|h| h.whole) else { return 0 };
        if !self.store.let_in(keys, held, self.be.snap_every() / PAGE) {
            return 0;
        }
        let now = self.store.clock();
        self.store.used(keys, now);
        for k in keys {
            if let Some(n) = h.named.get_mut(k) {
                n.used = now;
            }
        }
        now
    }

    /// The rates copies back are priced at measured again where copies were declined for their price (`kv_host::Again`): between two rounds, at the first where no prompt waits or is read, and in the
    /// end at any, for a few blocks there and back. The server's log says once that the tier's copies are priced out, and when a new reading lets them in again.
    fn price_again(&mut self) {
        let declined = self.store.stats.declined;
        let quiet = self.waiting.is_empty() && self.loading.is_empty() && self.active.iter().all(|s| !s.prefilling);
        let Some(h) = self.host.as_mut().filter(|h| h.again.due(declined, quiet, std::time::Instant::now())) else { return };
        let read = self.be.host_measure().map(|r| {
            r.unwrap_or_else(|| {
                // (copies the scheduler makes itself: the next is priced at the rate of the copies out, which are measured all along, and is measured itself)
                let was = h.rates.back_rate().unwrap_or(0.0);
                h.rates.back = (0.0, 0.0);
                (was, h.rates.back_rate().unwrap_or(0.0))
            })
        });
        let first = h.again.wait == crate::kv_host::Again::FIRST;
        // (a GPU that refuses the copies refuses the steps too, which say so)
        let (was, is) = read.unwrap_or((1.0, 0.0));
        h.again.measured(declined, std::time::Instant::now(), was, is);
        self.rt.figures.kv_host.measured_again.fetch_add(1, Relaxed);
        let so_far = format!(
            "glyd: the conversations kept in the computer's memory: {} blocks copied back to the GPU so far, {declined} copies back declined",
            self.store.stats.returned
        );
        if is > 2.0 * was {
            eprintln!("{so_far}, priced at {}. Measured again, they go at {}.", crate::kv_host::rate_text(was), crate::kv_host::rate_text(is));
        } else if first {
            eprintln!(
                "{so_far}: they go at {}, and running those tokens again is faster. The rate is measured again from time to time.",
                crate::kv_host::rate_text(is)
            );
        }
    }

    /// With the host tier on a slot step that finds blocks by name: the tokens of the start named `keys` the step would hold with the blocks the store holds copied
    /// back (`ModelStep::host_reach`), and those blocks (their indices among `keys`), where that is more than the step holds by name now; and whether the copy is
    /// priced under running their tokens again (`kv_host::pays`): the bytes the step says it moves, back and of the blocks the copies take the place of
    /// (`ModelStep::host_price`), at the rates its copies have gone at (`ModelStep::host_copies`), against the tokens the copy saves at the rate the prompt
    /// passes have run at. None: the host holds nothing more of it.
    fn host_weigh(&self, keys: &[u128]) -> Option<(usize, Vec<usize>, bool)> {
        let h = self.host.as_ref().filter(|_| self.free.is_some() && self.store.blocks() > 0)?;
        if keys.is_empty() {
            return None;
        }
        let (n, want) = self.be.host_reach(keys, &|k| self.store.peek(k));
        let gpu = self.be.held_by_name(keys);
        if want.is_empty() || n <= gpu {
            return None;
        }
        let (back, out) = self.be.host_price(keys, n).unwrap_or((want.len() * h.bytes, want.len() * h.bytes));
        let rates = self.be.host_copies().map_or(h.rates, |c| c.rates);
        let copy = rates.secs(back, out);
        // (blocks another engine sent for this very prompt were asked for: they are not weighed against reading it here)
        let sent = self.rooms.values().any(|r| r.seq.is_some() && r.keys.last().is_some_and(|k| keys.contains(k)));
        let paid = sent || crate::kv_host::pays(copy, n - gpu, self.stats.pass_tokens, self.stats.pass_ns);
        if self.trace {
            eprintln!(
                "sched {:.4} host tier: {} blocks back for {} tokens ({gpu} on the GPU): {back} bytes back and {out} out at {:.3e} and {:.3e} bytes/s, {:?} s; the prompts ran {} tokens in {} ns: {}",
                crate::monitor::clock(),
                want.len(),
                n,
                rates.back_rate().unwrap_or(0.0),
                rates.out_rate().unwrap_or(0.0),
                copy,
                self.stats.pass_tokens,
                self.stats.pass_ns,
                if paid { "copied back" } else { "run again" }
            );
        }
        Some((n, want, paid))
    }

    /// The empty slot `slot` given the longest start of `tokens` (whose full blocks are named `keys`) the step finds by name (`adopt`), with the host tier's blocks of
    /// it copied back first where that pays (`host_weigh`, `ModelStep::adopt_host`): the tokens it holds. The blocks copied back are counted as returned, and kept
    /// named for when the step lets them go again; a copy priced out (`take_slot` counts it) costs the request nothing: its prompt runs as
    /// with the tier off. Where the step has no room for the copies beside what the kept sequences hold, those give theirs up, the oldest
    /// first, as they do for a prompt's room (`admit_slot`: the prompt's tokens take those blocks whether they are copied back or run again); with none left to
    /// give, the start the step holds by name alone.
    fn adopt_named(&mut self, slot: i32, keys: &[u128], tokens: &[u32]) -> Result<usize> {
        let (reach, want) = match self.host_weigh(keys) {
            Some((reach, want, true)) => (reach, want),
            _ => return self.be.adopt(slot, keys),
        };
        if self.host.as_ref().is_some_and(|h| !h.whole) {
            self.store.tick();
        }
        let names: Vec<u128> = want.iter().map(|&i| keys[i]).collect();
        let got = self.store.take(&names);
        if got.len() != names.len() {
            self.store.unreturned(got.len());
            return self.be.adopt(slot, keys);
        }
        let blocks: Vec<(u128, Arc<crate::kv_host::HostBlock>)> = names.iter().copied().zip(got).collect();
        // (a block this engine cannot read is let go from the tier and the prompt runs as with the tier off: it fails no request, and no round)
        let bad: Vec<u128> = blocks.iter().filter(|(k, b)| self.be.host_check(*k, b).is_err()).map(|(k, _)| *k).collect();
        if !bad.is_empty() {
            eprintln!("glyd: {} KV blocks of the host tier this engine cannot read: let go, and their tokens run again", bad.len());
            for k in &bad {
                self.store.remove(*k);
            }
            self.store.unreturned(blocks.len());
            return self.be.adopt(slot, keys);
        }
        let held = loop {
            match self.be.adopt_host(slot, keys, &blocks)? {
                Some(held) => break held,
                None if self.drop_kept()? => {}
                None => break self.be.adopt(slot, keys)?,
            }
        };
        if held < reach {
            // (not copied back after all: the step held what it finds by name alone)
            self.store.unreturned(blocks.len());
            return Ok(held);
        }
        let h = self.host.as_mut().expect("on");
        for &i in &want {
            if let Ok(toks) = tokens[i * PAGE..(i + 1) * PAGE].try_into() {
                h.named.entry(keys[i]).or_insert(Named {
                    parent: i.checked_sub(1).map(|p| keys[p]),
                    reply: false,
                    toks,
                    depth: i as u32,
                    used: self.store.clock(),
                });
            }
        }
        Ok(held)
    }

    /// The blocks of `s`'s prompt after the `pages` the GPU's cache gave it (of its first `most`, in the scope whose chains begin at `root`) that the host tier holds,
    /// copied back into pages of their own and given to the cache, where copying them is priced under running their tokens again (`kv_host::pays`): the pages are
    /// added to `pages`. The admission's check left room for the whole prompt.
    fn copy_back(&mut self, s: &Seq, root: u128, most: usize, pages: &mut Vec<i32>) -> Result<()> {
        let names = s.names_of(&s.tokens[..most * PAGE]);
        let have = pages.len();
        let sent = self.handed(&s.abort).is_some();
        let h = self.host.as_mut().expect("on");
        self.store.tick();
        let n = self.store.resume(&names[have..], false);
        if n == 0 {
            return Ok(());
        }
        // (each block's bytes back, and as many out first: a page a copy takes may hold a block that goes to the host)
        if !sent && !crate::kv_host::pays(h.rates.secs(n * h.bytes, n * h.bytes), n * PAGE, self.stats.pass_tokens, self.stats.pass_ns) {
            self.store.stats.declined += 1;
            return Ok(());
        }
        let blocks = self.store.take(&names[have..have + n]);
        let mut loaded = 0;
        for (j, b) in blocks.iter().enumerate() {
            let k = have + j;
            // (a block this engine cannot read is let go from the tier, and its tokens run again: it fails no request)
            if self.be.host_check(names[k], b).is_err() {
                eprintln!("glyd: a KV block of the host tier this engine cannot read: let go, and its tokens run again");
                for gone in &names[k..have + n] {
                    self.store.remove(*gone);
                }
                break;
            }
            let Some((p, spill)) = self.pager.alloc_spill() else { break };
            if let Some(sp) = spill {
                self.spill(p, sp)?;
            }
            let t = std::time::Instant::now();
            if !self.be.load_host_block(p, b)? {
                let freed = self.pager.release(&[p]);
                self.be.release(&freed)?;
                break;
            }
            self.host.as_mut().expect("on").rates.back(b.size() as usize, t.elapsed().as_secs_f64());
            let prev = if k == 0 { root } else { names[k - 1] };
            self.pager.publish_in(p, prev, &s.tokens[k * PAGE..(k + 1) * PAGE], (k * PAGE, &s.shown), k == 0, (k + 1) * PAGE > s.prompt);
            pages.push(p);
            loaded += 1;
        }
        self.store.unreturned(blocks.len() - loaded);
        Ok(())
    }

    /// Waiting sequence `k` given a slot of its own (a slot step); false where none is free. A prompt the slot cannot hold with a token after it ends at once with an error in words.
    fn admit_slot(&mut self, k: usize) -> Result<bool> {
        if let Some(ticket) = self.waiting[k].swapped {
            return self.admit_swapped(k, ticket);
        }
        let window = self.be.window();
        if self.waiting[k].tokens.len() >= window {
            let s = self.waiting.remove(k).expect("a waiting sequence");
            self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Request, format!("{} tokens, where the context holds {window}", s.tokens.len()))))));
            return Ok(true);
        }
        if self.names() && self.waiting[k].head_names.is_none() {
            let s = &self.waiting[k];
            let v = s.names_of(head_of(s));
            self.waiting[k].head_names = Some(v);
        }
        let keys = self.waiting[k].head_names.clone().unwrap_or_default();
        if let Some(whole) = self.host.as_ref().map(|h| h.whole) {
            // (the blocks of this start the step let go and has not copied to the host yet: copied now, so that the store is asked for what it will hold)
            if !keys.is_empty() {
                self.be.host_settle(&keys)?;
                self.host_keep();
            }
            // (a use of the store of its own, whatever comes of it)
            if whole {
                self.store.tick();
            }
        }
        let held_by = if self.waiting[k].scored.is_some() { Vec::new() } else { self.waiting[k].tokens.clone() };
        let (scope, shown) = (self.waiting[k].scope, self.waiting[k].shown.clone());
        let Some((slot, held)) = self.take_slot((&held_by, &shown), scope, &keys)? else { return Ok(false) };
        let lost = self.be.window_lost(slot, &keys, held);
        // (room for the whole prompt and a token after it now: an admitted prompt runs; where there is none the kept sequences give theirs up, the oldest first, then it waits for
        // the running ones, and with nothing running it never fits)
        let need = self.waiting[k].tokens.len() + 1;
        let mut room = self.be.grow(slot, need)?;
        while !room && self.drop_kept()? {
            room = self.be.grow(slot, need)?;
        }
        if !room {
            // (what the slot held of a kept sequence goes with it, and what the step noted of a window lost)
            if held > 0 || lost > 0 {
                self.be.release(&[slot])?;
            }
            self.free.as_mut().expect("a slot step").push(slot);
            if self.active.is_empty() && self.loading.is_empty() {
                let s = self.waiting.remove(k).expect("a waiting sequence");
                self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                self.pending.push((
                    s.out.clone(),
                    Ev::End(Err(Error::of(Kind::Request, format!("{} tokens, where the cache holds fewer with nothing else running", s.tokens.len())))),
                ));
                return Ok(true);
            }
            return Ok(false);
        }
        let mut s = self.waiting.remove(k).expect("a waiting sequence");
        // (a sequence whose adapter is copied into a GPU slot for it: the copy is charged to its key)
        let switch = s.reply.adapter > 0 && !self.be.adapter_resident(s.reply.adapter);
        // (its images told to the step: a step that cannot read them ends the request in words, its slot given back)
        if let Err(e) = self
            .be
            .images(slot, &s.tokens[..s.prompt], &s.images)
            .and_then(|_| self.be.adapter(slot, s.reply.adapter))
            .and_then(|_| self.be.prompt_len(slot, s.asked))
            .and_then(|_| if held > s.prompt { self.be.replied(slot, s.prompt, &s.tokens[s.prompt..held]) } else { Ok(()) })
        {
            self.be.release(&[slot])?;
            self.free.as_mut().expect("a slot step").push(slot);
            self.rt.figures.finished("error", s.began, &s.trace, s.generated);
            self.pending.push((s.out.clone(), Ev::End(Err(e))));
            return Ok(true);
        }
        s.trace.admit();
        let first = s.ran.is_none();
        s.ran.get_or_insert_with(std::time::Instant::now);
        s.pages = vec![slot];
        // (what it holds in full blocks has its names already: they are the names of these tokens)
        s.published = if self.names() { held / PAGE } else { 0 };
        s.chain = s.published.checked_sub(1).and_then(|b| keys.get(b)).copied().unwrap_or_else(|| block_root(s.scope));
        s.head_names = None;
        (s.done, s.prefilling) = (held, true);
        // (what another engine read for it was not found in the cache)
        let found = self.handed(&s.abort).map_or(held, |n| n.min(held));
        s.found(found);
        s.after.clear();
        self.stats.prompt += s.tokens.len() as u64;
        self.stats.hit += found as u64;
        self.stats.window_lost += (lost > 0) as u64;
        self.stats.window_lost_tokens += lost as u64;
        if first {
            // (one sent back for room asks for nothing new)
            s.used = self.host_used(&keys, held / PAGE);
            self.let_in(&s, s.tokens.len().saturating_sub(found));
        }
        if self.host.as_ref().is_some_and(|h| h.whole) {
            self.be.host_spare(slot, s.used == 0);
        }
        if switch {
            self.charge_switch(&s);
        }
        self.active.push(s);
        self.tell(self.active.len() - 1);
        Ok(true)
    }

    /// Waiting sequence `k`, swapped to the host (`ticket`), copied back into an empty slot (a free one, else a kept one's) with room for its next step (its next token, or its prompt's next chunk):
    /// it waits in `loading` until the copy is done, the steps going on meanwhile. False where there is no slot or no room now. Where nothing runs or comes back that would give memory back, it is
    /// run again from its tokens instead (its copy let go), as one sent back is without a swap.
    fn admit_swapped(&mut self, k: usize, ticket: u64) -> Result<bool> {
        let slot = match self.free.as_mut().and_then(Vec::pop) {
            Some(slot) => slot,
            None if self.drop_kept()? => self.free.as_mut().and_then(Vec::pop).expect("the slot just emptied"),
            None => return Ok(false),
        };
        let s = &self.waiting[k];
        let upto = if s.prefilling { s.done + (s.tokens.len() - s.done).min(self.be.part()) } else { s.done + 1 };
        let held = loop {
            if let Some(n) = self.be.swap_in(slot, ticket, upto, &mut self.store)? {
                break n;
            }
            if self.drop_kept()? {
                continue;
            }
            let free = self.free.as_mut().expect("a slot step");
            free.push(slot);
            free.sort_unstable_by(|a, b| b.cmp(a));
            if !self.active.is_empty() || !self.loading.is_empty() {
                return Ok(false);
            }
            self.be.swap_drop(ticket, &mut self.store);
            let replay = self.replay;
            let s = &mut self.waiting[k];
            (s.swapped, s.done, s.published, s.chain, s.head_names, s.prefilling) = (None, 0, 0, block_root(s.scope), None, true);
            if replay {
                Self::replay_of(s);
            }
            return Ok(true);
        };
        let mut s = self.waiting.remove(k).expect("a waiting sequence");
        if held != s.done {
            return Err(Error(format!("a sequence of {} tokens came back from the host with {held}", s.done)));
        }
        // (its images told to the step again, in this slot: the rows it has not run yet read them, all turn by their positions)
        self.be.images(slot, &s.tokens[..s.prompt], &s.images)?;
        // (an adapter that cannot be had now, its files changed since the server started: the request ends in words, its slot given back)
        if let Err(e) = self.be.adapter(slot, s.reply.adapter) {
            if !matches!(e.kind, Kind::Request | Kind::Refused(_)) {
                return Err(e);
            }
            self.be.release(&[slot])?;
            self.free.as_mut().expect("a slot step").push(slot);
            self.rt.figures.finished("error", s.began, &s.trace, s.generated);
            self.pending.push((s.out.clone(), Ev::End(Err(e))));
            return Ok(true);
        }
        self.be.prompt_len(slot, s.asked)?;
        // (what of its reply it holds: no pass runs those tokens again)
        if held > s.prompt {
            self.be.replied(slot, s.prompt, &s.tokens[s.prompt..held])?;
        }
        s.trace.admit();
        s.ran.get_or_insert_with(std::time::Instant::now);
        s.pages = vec![slot];
        s.swapped = None;
        s.after.clear();
        self.loading.push(s);
        Ok(true)
    }

    /// The running sequence that gives its room back first: the one of the greatest `rank`, the newest (by priority: the least preferred, the newest among equals,
    /// vLLM's `max(running, key=(priority, arrival_time))`).
    fn victim(&self) -> usize {
        self.active.iter().enumerate().max_by_key(|(_, s)| self.rank(s)).map(|(v, _)| v).expect("an active sequence")
    }

    /// Pages for the sequence `id`'s first `upto` tokens, the newest sequences (by priority, the least preferred: `victim`) giving theirs back where there are none
    /// to take. False where `id` itself was sent back to wait. (A slot step's room grows the same way, `ModelStep::grow`.)
    fn ensure_pages(&mut self, id: u64, upto: usize) -> Result<bool> {
        if self.free.is_some() {
            loop {
                let Some(i) = self.active.iter().position(|s| s.id == id) else { return Ok(false) };
                if self.be.grow(self.active[i].pages[0], upto)? {
                    return Ok(true);
                }
                // (a kept sequence's room before a running one's)
                if self.drop_kept()? {
                    continue;
                }
                if self.active.len() == 1 && self.loading.is_empty() {
                    // alone, nothing kept or coming back: no room will come. Sent back, it would be let in again to the same end, without end: it ends with the reason
                    let mut s = self.unrun(i);
                    self.give_back(&mut s)?;
                    self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                    let msg = format!("{upto} tokens, where the cache holds fewer with nothing else running");
                    self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Request, msg)))));
                    return Ok(false);
                }
                let victim = self.victim();
                // (one with tokens in the step in flight that would be swapped: that step lands first, so that its cache is what its tokens say when it is copied; then the room is
                // asked for again, the step's own having ended or grown)
                if self.flying(self.active[victim].id) && self.swap_pays(&self.active[victim]) {
                    let f = self.flight.take().expect("a step in flight");
                    self.land(f)?;
                    self.relanded = true;
                    continue;
                }
                self.preempt(victim, true, Sent::Room)?;
            }
        }
        loop {
            let Some(i) = self.active.iter().position(|s| s.id == id) else { return Ok(false) };
            if self.active[i].pages.len() >= upto.div_ceil(PAGE) {
                return Ok(true);
            }
            match self.pager.alloc_spill() {
                Some((p, spill)) => {
                    // (a cached page's block kept on the host before it is written again)
                    if let Some(sp) = spill {
                        self.spill(p, sp)?;
                    }
                    self.active[i].pages.push(p)
                }
                None => {
                    let victim = self.victim();
                    self.preempt(victim, true, Sent::Room)?;
                }
            }
        }
    }

    /// After a step: what the cache could not store exactly in it (lost blocks) and what it kept in the second extra memory (heavy blocks). Both are taken out of the prefix cache and kept out (an idle one is cleared at once, a
    /// held one when its holders go); where the status's rings overflowed any block may be lost, and the prefix cache is dropped. The ids of the sequences whose step must be taken back: those that hold a lost block (every
    /// running sequence where the rings overflowed).
    fn after_step(&mut self) -> Result<Vec<u64>> {
        let l = self.be.lost();
        if l.is_empty() {
            return Ok(Vec::new());
        }
        self.stats.lost_blocks += l.void.len() as u64;
        self.stats.heavy_blocks += l.raw.len() as u64;
        let mut clear = Vec::new();
        for &b in l.raw.iter().chain(&l.void) {
            if self.pager.evict(b, true) {
                clear.push(b);
            }
        }
        if l.overflow {
            clear.extend(self.pager.drop_cache());
        }
        if !clear.is_empty() {
            self.be.release(&clear)?;
        }
        let void: std::collections::HashSet<i32> = l.void.iter().copied().collect();
        // (a sequence being copied back is hit too where a block it is copied into could not be stored exactly)
        Ok(self.active.iter().chain(&self.loading).filter(|s| l.overflow || s.pages.iter().any(|p| void.contains(p))).map(|s| s.id).collect())
    }

    /// The sequences `hit` (the step's output of each is not to be used) given back their pages and sent to wait, to run again from their tokens when the sequences still running that were not hit have ended (and the ones hit
    /// before them): they have the cache's extra memory to themselves then. A sequence hit twice while others ran is sent to run alone, with nothing else let in. One hit while it runs alone has the cache of finished prompts (which
    /// holds extra memory too) given up and runs again from nothing; hit alone with that cache empty, it does not fit the cache's extra memory, and ends with an error in words (as does one that has been hit MAX_TRIES times, whatever
    /// ran with it).
    fn take_back(&mut self, hit: &[u64]) -> Result<()> {
        if hit.is_empty() {
            return Ok(());
        }
        let mut hit = hit.to_vec();
        hit.sort_unstable();
        // (one hit while it was copied back has its copy finished and is taken back as a running one is: its cache is not what it was)
        let mut i = 0;
        while i < self.loading.len() {
            if hit.contains(&self.loading[i].id) {
                self.be.swap_ready(self.loading[i].pages[0], true, &mut self.store)?;
                let s = self.loading.remove(i);
                self.active.push(s);
            } else {
                i += 1;
            }
        }
        let others: Vec<u64> = self.active.iter().map(|s| s.id).filter(|id| !hit.contains(id)).collect();
        let alone = others.is_empty() && hit.len() == 1;
        let mut before: Vec<u64> = Vec::new();
        for &id in &hit {
            let Some(i) = self.active.iter().position(|s| s.id == id) else { continue };
            self.stats.taken_back += 1;
            self.active[i].tries += 1;
            let mut end = self.active[i].tries > MAX_TRIES;
            if end {
                self.stats.ended_tries += 1;
            }
            #[cfg(feature = "dev")]
            if self.trace {
                let s = &self.active[i];
                eprintln!(
                    "sched: step taken back: sequence {} ({} tokens, {} done, {} pages held, tries {}, solo {}), {} others running, {} hit together, alone {alone}, idle cached pages {}, pages free or idle {}, {} waiting",
                    s.id, s.tokens.len(), s.done, s.pages.len(), s.tries, s.solo, others.len(), hit.len(), self.pager.idle_pages(), self.pager.available(), self.waiting.len()
                );
            }
            if alone && !end {
                // nothing else runs: what else holds the extra memory is pages kept for later prompts: given up, and the sequence's own pages are not kept (it runs again from nothing); with none to give up it is alone with the cache
                self.active[i].done = 0;
                let clear = self.pager.drop_cache();
                if clear.is_empty() {
                    end = true;
                    self.stats.ended_alone += 1;
                } else {
                    self.be.release(&clear)?;
                }
            }
            if end {
                // it does not fit the cache's extra memory: ended, with the reason
                #[cfg(feature = "dev")]
                if self.trace {
                    eprintln!("sched: sequence {} ended for the cache's extra memory (tries {}, alone {alone})", id, self.active[i].tries);
                }
                self.stats.ended_lost += 1;
                let mut s = self.unrun(i);
                self.give_back(&mut s)?;
                self.rt.figures.finished("error", s.began, &s.trace, s.generated);
                self.pending.push((s.out.clone(), Ev::End(Err(Error::of(Kind::Request, ALONE_MESSAGE)))));
                continue;
            }
            let solo = !alone && self.active[i].tries >= 2;
            let at = self.preempt(i, false, Sent::TakenBack)?;
            let s = &mut self.waiting[at];
            s.solo |= solo;
            s.after = if s.solo { Vec::new() } else { others.iter().chain(before.iter()).copied().collect() };
            before.push(id);
        }
        Ok(())
    }

    /// A sequence sent back to wait, first in the queue (by priority: in its place by `rank`), and its place there. With `swap` (sent back for room, its cache whole), where `swap_pays`: its cache copied to the host (`ModelStep::swap_out`; its full blocks
    /// named first, as `give_back` names them), to be copied back and go on from where it is. Otherwise, or where the host's area has no room: its full pages go to the cache, the rest are cleared,
    /// and it is run again from its tokens.
    fn preempt(&mut self, i: usize, swap: bool, why: Sent) -> Result<usize> {
        self.stats.sent_back[why as usize] += 1;
        // (not one with tokens in the step in flight, whose cache is not what its tokens say until that step lands: `ensure_pages` lands it first where a swap would pay)
        if swap && !self.flying(self.active[i].id) && self.swap_pays(&self.active[i]) {
            let slot = self.active[i].pages[0];
            if self.names() {
                Self::name_blocks(&mut self.be, &mut self.active[i], self.rt.kv_events.as_ref().map(|_| &mut self.kv_out), self.host.as_mut())?;
            }
            let t = std::time::Instant::now();
            let out = self.be.swap_out(slot, &mut self.store)?;
            self.stats.release_ns += t.elapsed().as_nanos() as u64;
            if let Some(ticket) = out {
                let mut s = self.unrun(i);
                s.pages.clear();
                let free = self.free.as_mut().expect("a slot step");
                free.push(slot);
                free.sort_unstable_by(|a, b| b.cmp(a));
                s.swapped = Some(ticket);
                s.paused.get_or_insert_with(std::time::Instant::now);
                s.resumed.fetch_add(1, Relaxed);
                self.stats.preempted += 1;
                self.stats.swapped += 1;
                let at = self.place(&s, true);
                self.waiting.insert(at, s);
                return Ok(at);
            }
            self.stats.swap_no_room += 1;
        }
        let mut s = self.unrun(i);
        self.give_back(&mut s)?;
        s.done = 0;
        s.published = 0;
        s.chain = block_root(s.scope);
        // (its tokens are more than they were when it came)
        s.head_names = None;
        s.prefilling = true;
        self.replays(&mut s);
        if swap {
            s.paused.get_or_insert_with(std::time::Instant::now);
        }
        s.resumed.fetch_add(1, Relaxed);
        self.stats.preempted += 1;
        let at = self.place(&s, true);
        self.waiting.insert(at, s);
        Ok(at)
    }

    /// Exact replies, and prompts one a pass (`ModelStep::replays`): a sequence to be run again from its tokens runs its prompt again as a prompt and reads what it
    /// wrote after it a step each (`Seq::replay`).
    fn replays(&self, s: &mut Seq) {
        if self.replay {
            Self::replay_of(s);
        }
    }

    /// `replays`: the tokens after the prompt, the ones read so already and not yet read again first, taken off the sequence to be read a step each.
    fn replay_of(s: &mut Seq) {
        if s.tokens.len() > s.prompt {
            let mut tail: VecDeque<u32> = s.tokens.split_off(s.prompt).into();
            tail.extend(s.replay.drain(..));
            s.replay = tail;
        }
    }

    /// Whether sequence `s`, sent back for room, is swapped to the host rather than run again from its tokens (`SwapMode`): a slot step's sequence that holds tokens and that the step can swap
    /// (`ModelStep::swap_cost`), and by cost where its bytes over the link, out and back, take less time than its tokens' recompute at the rate the prompt passes have run at so far (every token it
    /// holds: a recurrent model's states are had only by running all of them; no pass run yet: swapped).
    fn swap_pays(&self, s: &Seq) -> bool {
        if self.swap == SwapMode::Never || self.free.is_none() || s.pages.len() != 1 || s.done == 0 {
            return false;
        }
        let Some((bytes, rate)) = self.be.swap_cost(s.pages[0]) else { return false };
        if self.swap == SwapMode::Always {
            return true;
        }
        let st = &self.stats;
        let again = if st.pass_tokens == 0 { f64::INFINITY } else { s.done as f64 * st.pass_ns as f64 / st.pass_tokens as f64 * 1e-9 };
        2.0 * bytes as f64 / rate.max(1.0) < again
    }

    /// The sequence's full pages given to the cache and all its pages released; those nothing names are cleared on the GPU. A slot step's slot is emptied and free again.
    fn give_back(&mut self, s: &mut Seq) -> Result<()> {
        if self.names() {
            // (its full blocks stay findable by name when the slot is emptied)
            Self::name_blocks(&mut self.be, s, self.rt.kv_events.as_ref().map(|_| &mut self.kv_out), self.host.as_mut())?;
        }
        if let Some(free) = &mut self.free {
            let slots = std::mem::take(&mut s.pages);
            free.extend(slots.iter().copied());
            free.sort_unstable_by(|a, b| b.cmp(a));
            let t = std::time::Instant::now();
            let r = self.be.release(&slots);
            self.stats.release_ns += t.elapsed().as_nanos() as u64;
            return r;
        }
        while (s.published + 1) * PAGE <= s.done {
            let k = s.published;
            s.chain = self.pager.publish_in(s.pages[k], s.chain, &s.tokens[k * PAGE..(k + 1) * PAGE], (k * PAGE, &s.shown), k == 0, (k + 1) * PAGE > s.prompt);
            s.published += 1;
        }
        self.be.verify(&s.pages[..(s.done / PAGE).min(s.pages.len())])?;
        let freed = self.pager.release(&s.pages);
        s.pages.clear();
        let t = std::time::Instant::now();
        let r = self.be.release(&freed);
        self.stats.release_ns += t.elapsed().as_nanos() as u64;
        r
    }

    fn finish(&mut self, i: usize, f: Finish) -> Result<()> {
        let mut s = self.unrun(i);
        if self.keep && s.done >= KEEP_LEAST && s.pages.len() == 1 {
            // (kept in its slot: the conversation's next turn begins with these tokens)
            if self.names() {
                Self::name_blocks(&mut self.be, &mut s, self.rt.kv_events.as_ref().map(|_| &mut self.kv_out), self.host.as_mut())?;
            }
            let slot = s.pages.pop().expect("its slot");
            let pinned = (s.pin > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.pin as u64));
            // (exact replies: kept cut back to its prompt, whose keys and values a later request's prompt has too; what it wrote was computed a step each, and the
            // same tokens in a later prompt are a prompt's rows. Where the step cannot cut it there, or too little is left, nothing is kept)
            let held = match self.exact && s.done > s.prompt {
                true => self.be.resume(slot, s.prompt)?,
                false => s.done,
            };
            if held >= KEEP_LEAST {
                // (a kept sequence runs no rows until it is gone on in, its adapter told again then: it holds none of the adapters' slots meanwhile)
                self.be.adapter(slot, 0)?;
                // (the start it has in common with another conversation of its scope, kept or running: a start requests share)
                let tokens = s.tokens[..held].to_vec();
                let shown = std::mem::take(&mut s.shown);
                let text = (&tokens[..], &shown[..]);
                let others = self.kept.iter().filter(|k| k.scope == s.scope).map(|k| common(k.text(), text));
                let running = self.active.iter().filter(|a| a.scope == s.scope).map(|a| common(a.text(a.done), text));
                let shared = others.chain(running).max().filter(|&n| n >= KEEP_LEAST).unwrap_or(0);
                for k in self.kept.iter_mut().filter(|k| k.scope == s.scope) {
                    let n = common(k.text(), text);
                    if n >= KEEP_LEAST {
                        k.shared = k.shared.max(n);
                    }
                }
                self.kept.push_back(Kept { slot, tokens, shown, scope: s.scope, pinned, shared });
            } else {
                self.be.release(&[slot])?;
                let free = self.free.as_mut().expect("a slot step");
                free.push(slot);
                free.sort_unstable_by(|a, b| b.cmp(a));
            }
        } else {
            self.give_back(&mut s)?;
        }
        self.rt.figures.finished(finish_name(f), s.began, &s.trace, s.generated);
        self.pending.push((s.out.clone(), Ev::End(Ok(f))));
        Ok(())
    }

    /// A prompt piece of `n` tokens from `done`, cut at the next boundary the step keeps a sequence's states at (`ModelStep::snap_every`), or at its
    /// question's end (`Seq::question`): the states it keeps there are then the states after that token.
    fn snap_cut(&self, done: usize, n: usize, question: usize) -> usize {
        let every = if self.names() { self.be.snap_every() } else { 0 };
        if every == 0 {
            return n;
        }
        let next = (done / every + 1) * every;
        let next = if question > done { next.min(question) } else { next };
        if done + n > next {
            next - done
        } else {
            n
        }
    }

    /// Whether the full blocks of the sequences are told to the step by name and a prompt's start is looked for by name: a slot step that finds blocks so, keeping on.
    fn names(&self) -> bool {
        self.keep && self.free.is_some() && self.be.shares_starts()
    }

    /// The full blocks of a slot step's sequence that the step has not been told the names of yet, told (`ModelStep::name`).
    /// With `out` (the cache's events are kept): the blocks told, their parent's name and their tokens, as a stored event.
    fn name_blocks(be: &mut B, s: &mut Seq, out: Option<&mut Vec<crate::kv_events::Event>>, host: Option<&mut HostTier>) -> Result<()> {
        let done = s.done;
        Self::name_blocks_to(be, s, done, out, host)
    }

    /// `name_blocks` of the blocks of its first `upto` tokens (more than it has done where the step in flight writes the rest: `launch`). With the host tier on
    /// (`host`), each block's parent, part and tokens kept for when the step lets it go (`HostTier::named`).
    fn name_blocks_to(be: &mut B, s: &mut Seq, upto: usize, out: Option<&mut Vec<crate::kv_events::Event>>, host: Option<&mut HostTier>) -> Result<()> {
        // (exact replies: the blocks of its prompt alone, `Seq::nameable`)
        let upto = upto.min(s.nameable);
        let first = s.published;
        let parent = (first > 0).then_some(s.chain);
        let mut keys = Vec::new();
        while (s.published + 1) * PAGE <= upto {
            let at = s.published * PAGE;
            s.chain = block_hash_at(s.chain, at, &s.tokens[at..at + PAGE], &s.shown);
            keys.push(s.chain);
            s.published += 1;
        }
        match (keys.is_empty(), &s.pages[..]) {
            (false, &[slot]) => {
                if let Some(h) = host {
                    for (j, &k) in keys.iter().enumerate() {
                        let b = first + j;
                        let toks: [u32; PAGE] = s.tokens[b * PAGE..(b + 1) * PAGE].try_into().expect("a block's tokens");
                        let parent = if j == 0 { parent } else { Some(keys[j - 1]) };
                        let used = s.used;
                        h.named.entry(k).and_modify(|n| n.used = n.used.max(used)).or_insert(Named {
                            parent,
                            reply: (b + 1) * PAGE > s.prompt,
                            toks,
                            depth: b as u32,
                            used,
                        });
                    }
                }
                be.name(slot, first, &keys)?;
                if s.published * PAGE == s.question {
                    be.keep_question(slot, s.question, s.chain)?;
                }
                if let Some(out) = out {
                    out.push(crate::kv_events::Event::Stored {
                        blocks: keys,
                        parent,
                        tokens: s.tokens[first * PAGE..s.published * PAGE].to_vec(),
                        medium: crate::kv_events::Medium::Gpu,
                    });
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// The step's events as one batch, where the cache's events are kept: the blocks no longer found by their names first (taken while sequences were let in, before
    /// the step ran), then those named.
    fn kv_flush(&mut self) {
        // (a slot step's named blocks copied to the host as it let them go: into the store, before the names it no longer finds are read)
        self.host_keep();
        let removed = self.be.take_removed();
        if let Some(h) = self.host.as_mut() {
            for k in &removed {
                // (a block whose copy the step still owes: what it was named with is kept until the copy comes)
                match h.named.remove(k) {
                    Some(m) if self.be.host_owes(*k) => drop(h.late.insert(*k, m)),
                    _ => {}
                }
            }
        }
        // (the host tier's blocks evicted for room: no longer found on the host, and the step's blocks of those names no longer held as copied there)
        let off_host = if self.host.is_some() { self.store.take_removed() } else { Vec::new() };
        if !off_host.is_empty() && self.free.is_some() {
            self.be.host_dropped(&off_host);
        }
        if self.host.is_some() && self.free.is_some() {
            // (whose blocks go next: the kept sequences', the oldest first, then those of the sequences writing their replies)
            let next: Vec<i32> =
                self.kept.iter().map(|k| k.slot).chain(self.active.iter().filter(|s| !s.prefilling && s.pages.len() == 1).map(|s| s.pages[0])).collect();
            self.be.host_ahead(&next);
        }
        if let Some(log) = &self.rt.kv_events {
            let mut ev = Vec::with_capacity(self.kv_out.len() + 2);
            if !removed.is_empty() {
                ev.push(crate::kv_events::Event::Removed { blocks: removed, medium: crate::kv_events::Medium::Gpu });
            }
            if !off_host.is_empty() {
                ev.push(crate::kv_events::Event::Removed { blocks: off_host, medium: crate::kv_events::Medium::Cpu });
            }
            ev.append(&mut self.kv_out);
            log.push(ev);
        }
    }

    /// Full pages of the prompt as far as it has run, offered to the cache at once (a request with the same first tokens that comes now finds them).
    fn publish(&mut self, i: usize) -> Result<()> {
        if self.free.is_some() {
            return if self.names() {
                Self::name_blocks(&mut self.be, &mut self.active[i], self.rt.kv_events.as_ref().map(|_| &mut self.kv_out), self.host.as_mut())
            } else {
                Ok(())
            };
        }
        let s = &mut self.active[i];
        while (s.published + 1) * PAGE <= s.done {
            let k = s.published;
            s.chain = self.pager.publish_in(s.pages[k], s.chain, &s.tokens[k * PAGE..(k + 1) * PAGE], (k * PAGE, &s.shown), k == 0, (k + 1) * PAGE > s.prompt);
            s.published += 1;
        }
        Ok(())
    }

    /// `pick` of a launched step's sample: the token the step drew where it made the draws itself (`Flight::drawn`), which the sequence's generator then goes on past.
    fn pick_landed(&mut self, i: usize, sample: Sample, row: usize, drawn: bool) -> Result<(u32, Option<Lp>)> {
        if !drawn || self.active[i].greedy {
            return self.pick(i, sample, row);
        }
        if let Some(c) = self.chosen.as_mut() {
            c.push((self.active[i].id, sample.token, sample.logit));
        }
        // (a token that is put in the reply whatever was chosen, as `pick` puts it: the closing mark of a thinking past its budget, what is written between a thinking and an answer that a grammar holds)
        if let Some(t) = self.active[i].think.as_mut().and_then(Think::force) {
            self.active[i].sampler.forced(t);
            return Ok((t, None));
        }
        self.active[i].sampler.took(sample.token);
        self.by_step += 1;
        crate::sampler::DRAWS[1].fetch_add(1, Relaxed);
        Ok((sample.token, None))
    }

    /// The token the sample after row `row` of the step stands for: the largest logit, or a draw from the logits as the request's sampling says; with it, its log-probabilities where the request asks for them.
    /// Both from what the step makes on the GPU: the draw from the row's candidates and, where its cut or its point lies past them, the weights and tokens of ranges of the row
    /// (`draw_row`; of the row the draw sees where the request changes it: its penalties, bias, allowed tokens, grammar's mask and tokens held back put on the row there first,
    /// `ModelStep::processed`); the log-probabilities from the model's row's candidates, the token's logit and the row's sum of exponentials. The whole row is read only where the
    /// backend makes none of them (`Stats::row_reads`).
    fn pick(&mut self, i: usize, sample: Sample, row: usize) -> Result<(u32, Option<Lp>)> {
        // (a sequence run again that reads what it wrote a step each: the token it wrote here before stands for the sample; nothing is chosen, so a check's record of the rows tokens were
        // chosen from has this row once, from when it was)
        if let Some(t) = self.active[i].replay.front().copied() {
            return Ok((t, None));
        }
        if let Some(c) = self.chosen.as_mut() {
            c.push((self.active[i].id, sample.token, sample.logit));
        }
        if self.rows.is_some() {
            // (the row's token is the sequence's last in the cache; on a slot step its first page is its slot: the sequence's discrete choices up to the row, the
            // history a check judges the row by)
            let l = self.be.logits(row)?;
            let s = &self.active[i];
            let choices = match (self.free.is_some(), s.done.checked_sub(1)) {
                (true, Some(at)) => {
                    let h: Vec<Option<Vec<crate::dynamic::RowRoute>>> = (0..=at).map(|p| self.be.row_choices(s.pages[0], p)).collect();
                    h.iter().any(Option::is_some).then(|| h.into_iter().map(Option::unwrap_or_default).collect())
                }
                _ => None,
            };
            if let Some(r) = self.rows.as_mut() {
                r.push((s.id, l, choices));
            }
        }
        // (the prompt read a token a step: its next token stands for the sample, with its log-probability and the likeliest at its place, of the model's row)
        if let Some(t) = self.active[i].scoring.front().copied() {
            let k = self.active[i].reply.params.prompt_logprobs.unwrap_or(0);
            return Ok((t, Some(self.lp_of(row, t, k)?)));
        }
        // (a token given for the sequence stands for the sample: `forcing`)
        let id = self.active[i].id;
        if let Some(t) = self.forced.as_mut().and_then(|(base, f)| f.get_mut(id.checked_sub(*base + 1)? as usize)).and_then(VecDeque::pop_front) {
            return Ok((t, None));
        }
        let want = self.active[i].reply.logprobs;
        if self.active[i].greedy && want.is_none() {
            return Ok((sample.token, None));
        }
        // (a thinking past its budget: the next token of the mark that closes it stands for the sample; its log-probability is the model's row's, as any token's)
        let closing = self.active[i].think.as_mut().and_then(Think::force);
        let tok = match (closing, self.active[i].greedy) {
            (Some(t), _) => {
                self.active[i].sampler.forced(t);
                t
            }
            (None, true) => sample.token,
            (None, false) => {
                let (t, read) = draw_row(&mut Step(&mut self.be), row, &mut self.active[i].sampler)?;
                self.stats.row_reads += read as u64;
                t
            }
        };
        let Some(k) = want else { return Ok((tok, None)) };
        let ids = &self.active[i].reply.params.logprob_ids;
        if !ids.is_empty() {
            let ids = ids.clone();
            return Ok((tok, Some(self.lp_of_ids(row, tok, &ids)?)));
        }
        Ok((tok, Some(self.lp_of(row, tok, k)?)))
    }

    /// `lp_of` where the request names the tokens its log-probabilities list (vLLM's `logprob_token_ids`): the chosen token's first, then each of `ids` once, in
    /// place of the likeliest; their logits gathered and the log-sum-exp the row's (the whole row read where the backend makes none).
    fn lp_of_ids(&mut self, row: usize, tok: u32, ids: &[u32]) -> Result<Lp> {
        let mut want = vec![tok];
        for &t in ids {
            if !want.contains(&t) {
                want.push(t);
            }
        }
        let lse = match (self.be.top_raw(row), self.be.raw_mass(row)) {
            (Some(c), Some(m)) if m > 0.0 && !c.is_empty() => Some(c[0].1 as f64 + m.ln()),
            _ => None,
        };
        let (top, rank): (Vec<(u32, f64)>, u32) = match lse {
            Some(lse) => {
                let rank = self.be.top_raw(row).map_or(1, |c| crate::sampler::rank_among(&c, tok));
                (self.be.gather(row, &want)?.into_iter().map(|(u, x)| (u, x as f64 - lse)).collect(), rank)
            }
            None => {
                let logits = self.be.logits(row)?;
                self.stats.row_reads += 1;
                let lse = crate::sampler::log_sum_exp(&logits);
                (want.iter().filter_map(|&u| logits.get(u as usize).map(|&x| (u, x as f64 - lse))).collect(), crate::sampler::rank_in(&logits, tok))
            }
        };
        let logprob = top.first().filter(|x| x.0 == tok).map_or(f64::NEG_INFINITY, |x| x.1);
        Ok(Lp { token: tok, logprob, top, rank })
    }

    /// Token `tok`'s log-probability in row `row` of the step, of the model's row, and the `k` likeliest tokens': the token's logit and the k likeliest from the row's own
    /// candidates, the log-sum-exp from the model's row's sum at temperature 1 about its largest logit, the first's; the whole row read where the backend makes none.
    fn lp_of(&mut self, row: usize, tok: u32, k: usize) -> Result<Lp> {
        if let Some(c) = self.be.top_raw(row).filter(|c| k <= c.len()) {
            let x = match c.iter().find(|x| x.0 == tok) {
                Some(x) => Some(x.1),
                None => self.be.gather(row, &[tok])?.first().map(|x| x.1),
            };
            if let (Some(x), Some(m)) = (x, self.be.raw_mass(row)) {
                if m > 0.0 {
                    let lse = c[0].1 as f64 + m.ln();
                    let top = c[..k].iter().map(|&(u, y)| (u, y as f64 - lse)).collect();
                    return Ok(Lp { token: tok, logprob: x as f64 - lse, top, rank: crate::sampler::rank_among(&c, tok) });
                }
            }
        }
        let logits = self.be.logits(row)?;
        self.stats.row_reads += 1;
        Ok(logprobs_of(&logits, tok, k, None))
    }

    /// A token chosen for sequence `i`: sent to its request and added; Some(how it ends) where it ends (the end-of-sequence token is not a token of the reply).
    fn accept(&mut self, i: usize, tok: u32, lp: Option<Lp>) -> Option<Finish> {
        let window = self.be.window();
        let s = &mut self.active[i];
        // (a sequence run again that reads what it wrote a step each: a token it wrote before, read again: the request has it, with its log-probability, and it was counted then)
        if s.replay.front() == Some(&tok) {
            s.replay.pop_front();
            s.tokens.push(tok);
            if s.abort.load(Relaxed) {
                return Some(Finish::Stopped);
            }
            return (s.tokens.len() > window).then_some(Finish::Length);
        }
        if let Some(lp) = lp {
            self.pending.push((s.out.clone(), Ev::Lp(lp)));
        }
        // (a token of the prompt read a step at a time: its log-probability is sent, and it is the prompt's, not the reply's: no token of the reply, no end)
        if s.scoring.front() == Some(&tok) {
            s.scoring.pop_front();
            s.tokens.push(tok);
            if s.abort.load(Relaxed) {
                return Some(Finish::Stopped);
            }
            return (s.tokens.len() > window).then_some(Finish::Length);
        }
        if (!s.reply.ignore_eos && self.eos.contains(&(tok as i64))) || s.reply.stop_ids.contains(&tok) {
            if let Some(e) = &s.reply.params.end_token {
                e.store(tok, Relaxed);
            }
            return Some(Finish::Stop);
        }
        if s.abort.load(Relaxed) {
            return Some(Finish::Stopped);
        }
        self.pending.push((s.out.clone(), Ev::Token(tok)));
        if let Some(t) = s.paused.take() {
            let ns = t.elapsed().as_nanos() as u64;
            (self.stats.paused, self.stats.paused_ns, self.stats.paused_most_ns) =
                (self.stats.paused + 1, self.stats.paused_ns + ns, self.stats.paused_most_ns.max(ns));
        }
        self.rt.figures.token(s.began, &mut s.last_token);
        s.trace.token();
        s.tokens.push(tok);
        s.generated += 1;
        if let Some(t) = s.think.as_mut() {
            t.saw(tok);
        }
        let ends = s.generated >= s.reply.max_new || s.tokens.len() > window;
        let (priority, key) = (s.priority, s.key);
        self.made(priority, key);
        ends.then_some(Finish::Length)
    }

    /// The prompts' chunks of a pass of at most `budget` prompt tokens, with room for each: of `cands`, the sequences that are on their prompts, the oldest first, each with its tokens
    /// that have run (or are in the step in flight). The oldest first, as many as the pass takes together (`Together`); where the oldest is a long one that shorter ones wait behind,
    /// those have a part of the pass beside it (`beside_long`), unless the operator set how much of a pass a long prompt has (`Knobs::long_prefill`).
    /// `rows`: the rows that decode beside them.
    fn fill(&mut self, cands: &[(u64, usize)], budget: usize, rows: usize) -> Result<Vec<(u64, usize)>> {
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        let most = self.be.prefill_rows().max(1);
        let together = Together::of(&self.be, &self.ahead);
        let part = self.be.part();
        let mut picks: Vec<(u64, usize)> = Vec::new();
        let mut ordered = Vec::new();
        if self.knobs.long_prefill.is_none() {
            let rests: Vec<usize> = cands.iter().map(|&(id, done)| at(&self.active, id).map_or(0, |i| self.active[i].tokens.len() - done)).collect();
            if together.fixed > 0.0 {
                ordered.extend(behind_long(&rests, part).into_iter().map(|k| cands[k]));
            } else if let Some(parts) = beside_long(&rests, budget.min(together.shared), most) {
                for (k, n) in parts {
                    let (id, done) = cands[k];
                    let n = self.snap_cut(done, n, at(&self.active, id).map_or(0, |i| self.active[i].question));
                    // (one that went back to wait, its pages given to an older one, has no part)
                    if at(&self.active, id).is_some() && self.ensure_pages(id, done + n)? {
                        picks.push((id, n));
                    }
                }
                return Ok(picks);
            }
        }
        let cands = if ordered.is_empty() { cands } else { &ordered[..] };
        // (a sequence's part is its own: the rows that decode beside it are other sequences', so they take room of the pass, which `budget` has less of, and none of the part.
        // GLYD_ENGINE_WHOLE_PIECES=0, a development build's: of the part too, for the times before and after)
        let less = if crate::tune!("GLYD_ENGINE_WHOLE_PIECES").as_deref() == Some("0") { rows } else { 0 };
        let cap = self.prompt_cap(budget).min(part.saturating_sub(less).max(1));
        let mut used = 0;
        // (vLLM's bound of the long prompts in a pass: one past it waits, and a shorter one after it goes, so every prompt is looked at)
        let looked = if self.knobs.max_long.is_some() { usize::MAX } else { most };
        let mut longs = 0;
        for (k, &(id, done)) in cands.iter().enumerate().take(looked) {
            if picks.len() >= most {
                break;
            }
            let Some(i) = at(&self.active, id) else { continue };
            if self.long(&self.active[i]) {
                if self.knobs.max_long.is_some_and(|m| longs >= m) {
                    continue;
                }
                longs += 1;
            }
            let left = self.active[i].tokens.len() - done;
            let n = self.snap_cut(done, if picks.is_empty() { left.min(budget) } else { left }.min(cap), self.active[i].question);
            if n == 0 || used + n > budget || !together.joins(&picks, used, n, cands.len() - k) {
                break;
            }
            if !self.ensure_pages(id, done + n)? {
                continue;
            }
            picks.push((id, n));
            used += n;
        }
        if picks.len() > 1 && used > together.shared && picks.iter().any(|p| p.1 > together.short) {
            self.stats.wide_passes += 1;
            self.stats.wide_prompts = self.stats.wide_prompts.max(picks.len() as u64);
            self.stats.wide_tokens = self.stats.wide_tokens.max(used as u64);
        }
        Ok(picks)
    }

    /// A round of a model that writes in blocks (`ModelStep::blocks`): a pass for every running sequence, the oldest first, each its own: whole blocks of its prompt, or its
    /// block once more (`denoise::Writer::turn`). A counted reply that is ahead of its count waits, as in a decode step; the count then trails by a block at the most.
    fn block_round(&mut self) -> Result<()> {
        let ids: Vec<u64> = self.active.iter().filter(|s| !held(s, 0)).map(|s| s.id).collect();
        ids.into_iter().try_for_each(|id| self.block_turn(id))
    }

    /// Sequence `id`'s pass of the round. A block that is settled is sent whole, a token after another, up to the token that ends the reply; what the block holds after it is
    /// no part of the reply.
    fn block_turn(&mut self, id: u64) -> Result<()> {
        use crate::denoise::Turn;
        let (most, window) = (self.be.part(), self.be.window());
        // (a sequence sent back to wait for another's room is not here any more)
        let Some(i) = self.active.iter().position(|s| s.id == id) else { return Ok(()) };
        let s = &self.active[i];
        let done = s.done;
        let Some(w) = s.writer.as_ref() else { return Err(Error("a sequence with no block, of a model that writes in them".into())) };
        let Some(n) = w.next(s.tokens.len(), done, most, window) else { return self.finish(i, Finish::Length) };
        let size = w.size();
        if !self.ensure_pages(id, done + n)? {
            return Ok(());
        }
        let Some(i) = self.active.iter().position(|s| s.id == id) else { return Ok(()) };
        let t = std::time::Instant::now();
        let s = &mut self.active[i];
        let sampler = if s.greedy { None } else { Some(&mut s.sampler) };
        let turn = s.writer.as_mut().expect("above").turn(&mut self.be, s.pages[0], &s.tokens, done, n, sampler)?;
        let ns = t.elapsed().as_nanos() as u64;
        self.stats.steps += 1;
        match turn {
            Turn::Known(n) => {
                let prompt = n.min(s.prompt.saturating_sub(done));
                s.done += n;
                self.stats.prefill_ns += ns;
                self.stats.pass_ns += ns;
                self.stats.pass_tokens += n as u64;
                self.stats.prefill_rounds += 1;
                self.stepped(ns, prompt, 0, 0);
                self.tell(i);
            }
            Turn::Again => {
                self.stats.decode_ns += ns;
                self.stepped(ns, 0, 0, 0);
            }
            Turn::Wrote { tokens, stands } => {
                s.prefilling = false;
                self.stats.decode_ns += ns;
                self.stats.rows += tokens.len() as u64;
                self.stepped(ns, 0, tokens.len(), (done + size) as u64);
                for tok in tokens {
                    if let Some(f) = self.accept(i, tok, None) {
                        return self.finish(i, f);
                    }
                }
                if stands {
                    self.be.block_keep(self.active[i].pages[0], done, size)?;
                    self.active[i].done += size;
                }
            }
        }
        Ok(())
    }

    /// One chunk of the oldest sequence that is still on its prompt, and with it the prompts of the next ones that are still on theirs, as many as the backend runs in one pass and a chunk's tokens hold (each of those
    /// a whole rest of its prompt, so that no sequence is cut differently for it); at a prompt's end, its first token.
    fn prefill_step(&mut self) -> Result<()> {
        if self.prompts_wait() || self.score_round()? {
            return Ok(());
        }
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        let cands: Vec<(u64, usize)> = self.active.iter().filter(|s| s.prefilling && s.scored.is_none()).map(|s| (s.id, s.done)).collect();
        let mut picks = self.fill(&cands, self.be.chunk(), 0)?;
        // (the pages of a later one may have been taken from an earlier one, which went back to wait)
        let slots = self.free.is_some();
        picks.retain(|&(id, n)| {
            at(&self.active, id).is_some_and(|i| self.active[i].prefilling && (slots || self.active[i].pages.len() * PAGE >= self.active[i].done + n))
        });
        if picks.is_empty() {
            return Ok(());
        }
        let used: usize = picks.iter().map(|p| p.1).sum();
        // (what the draws of the sequences whose prompt ends in this pass put on their rows, in the order of their samples)
        let ending: Vec<usize> =
            picks.iter().filter_map(|&(id, n)| at(&self.active, id).filter(|&i| self.active[i].done + n == self.active[i].tokens.len())).collect();
        let procs: Vec<_> = ending.iter().map(|&i| self.active[i].sampler.proc()).collect();
        let jobs: Vec<PrefillJob> = picks
            .iter()
            .map(|&(id, n)| {
                let s = &self.active[at(&self.active, id).expect("a picked sequence")];
                PrefillJob { pages: &s.pages, start: s.done, tokens: &s.tokens[s.done..s.done + n], last: s.done + n == s.tokens.len() }
            })
            .collect();
        let t = std::time::Instant::now();
        let t0 = crate::monitor::clock();
        self.be.procs(procs);
        #[cfg(feature = "dev")]
        if let Some(steps) = self.steps.as_mut() {
            steps.push(StepMade {
                rows: Vec::new(),
                guesses: Vec::new(),
                jobs: picks.iter().zip(&jobs).map(|(p, j)| (p.0, j.start, j.tokens.len(), j.last)).collect(),
            });
        }
        let samples = self.be.launch(&[], &jobs).and_then(|l| self.be.finish(l))?.1;
        if self.trace {
            eprintln!(
                "sched {:.4} pass from {:.4} of {} sequences {:?}, {} tokens, {:.1} ms; {} active, {} waiting",
                crate::monitor::clock(),
                t0,
                jobs.len(),
                picks.iter().map(|p| p.0).collect::<Vec<_>>(),
                used,
                t.elapsed().as_secs_f64() * 1e3,
                self.active.len(),
                self.waiting.len()
            );
        }
        drop(jobs);
        self.stepped(t.elapsed().as_nanos() as u64, used, 0, 0);
        self.stats.prefill_ns += t.elapsed().as_nanos() as u64;
        self.stats.pass_ns += t.elapsed().as_nanos() as u64;
        self.stats.pass_tokens += used as u64;
        self.stats.prefill_rounds += 1;
        self.pass_tokens = used;
        // what the chunks could not store exactly: not used, whatever they were told (the sequence is sent back, with any other that holds such a block)
        let hit = self.after_step()?;
        let mine: Vec<bool> = picks.iter().map(|(id, _)| hit.contains(id)).collect();
        self.take_back(&hit)?;
        let mut row = 0;
        for (k, &(id, n)) in picks.iter().enumerate() {
            let sample = samples.get(k).copied().flatten();
            let my_row = row;
            row += sample.is_some() as usize;
            if mine[k] {
                continue;
            }
            let Some(i) = at(&self.active, id) else { continue };
            self.active[i].done += n;
            self.tell(i);
            self.publish(i)?;
            if let Some(sample) = sample {
                self.active[i].prefilling = false;
                self.mark_prompt(i)?;
                let (tok, lp) = self.pick(i, sample, my_row)?;
                if let Some(f) = self.accept(i, tok, lp) {
                    self.finish(i, f)?;
                }
            }
        }
        Ok(())
    }

    /// The prompt whose next chunk is read for its log-probabilities (`Seq::scored`): the oldest that is on its prompt, where it asks for them. `just`: the round
    /// before had such a pass, and this one is the other prompts' where any wait, so that a long prompt read so leaves them turns as a plain one leaves them a
    /// part of its passes (`beside_long`).
    fn score_due(&self, just: bool) -> Option<u64> {
        let ends = |id: u64| self.flight.as_ref().is_some_and(|f| f.of(id).1.is_some());
        let mut on = self.active.iter().filter(|s| s.prefilling && !ends(s.id));
        let first = on.next().filter(|s| s.scored.is_some())?;
        (!just || on.all(|s| s.scored.is_some())).then_some(first.id)
    }

    /// The round's prompt pass where it is one read for log-probabilities (`score_due`), whether it was: that prompt's chunk alone, after the step in flight has landed.
    fn score_round(&mut self) -> Result<bool> {
        let just = std::mem::take(&mut self.scored_now);
        if self.prompts_wait() || self.score_due(just).is_none() {
            return Ok(false);
        }
        if let Some(f) = self.flight.take() {
            self.land(f)?;
            // (its tokens go to their requests now, not after the pass)
            self.flush();
        }
        // (a sequence that ended as the step landed may have been that prompt's)
        if let Some(id) = self.score_due(just) {
            self.scored_now = self.score_pass(id)?;
        }
        Ok(self.scored_now)
    }

    /// One chunk of sequence `id`'s prompt with the head on every row (`ModelStep::score`): a plain prompt's chunk, or where other rows decode the part of one that
    /// takes about a plain one's time (`score_part`), so that they wait about as long for it. Its tokens' log-probabilities are sent in order, those sent before it was run again left out; at the prompt's end, its first token.
    /// False: it had no room, or was sent back for it.
    fn score_pass(&mut self, id: u64) -> Result<bool> {
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        let Some(i) = at(&self.active, id) else { return Ok(false) };
        let rows = self.active.iter().filter(|s| !s.prefilling && !held(s, 0)).count();
        let plain = match self.be.one_step() && rows > 0 {
            true => self.be.prompt_budget(rows).min(self.be.part().saturating_sub(rows)),
            false => self.be.part(),
        };
        let budget = if rows > 0 { (plain * self.score_part / 8).max(SCORED_LEAST).min(plain) } else { plain };
        let done = self.active[i].done;
        let n = self.snap_cut(done, (self.active[i].tokens.len() - done).min(budget).min(self.prompt_cap(budget)), self.active[i].question);
        if n == 0 || !self.ensure_pages(id, done + n)? {
            return Ok(false);
        }
        // (the room may have been taken from a sequence before it in the list)
        let Some(i) = at(&self.active, id) else { return Ok(false) };
        let (end, len) = (done + n, self.active[i].tokens.len());
        let procs = if end == len { vec![self.active[i].sampler.proc()] } else { Vec::new() };
        // (a draft head reads this pass's rows as any prompt's, for its keys to have no holes; and the time to the next step's landing is not a round's)
        self.tell_following(if self.heads > 0 && self.active[i].silent < SILENT { Following::Landed } else { Following::Not });
        self.round_from = None;
        let s = &self.active[i];
        let job = PrefillJob { pages: &s.pages, start: done, tokens: &s.tokens[done..end], last: end == len };
        let next = &s.tokens[done + 1..(end + 1).min(len)];
        let (t, t0) = (std::time::Instant::now(), crate::monitor::clock());
        self.be.procs(procs);
        let got = self.be.score(&job, next, s.reply.params.prompt_logprobs.unwrap_or(0), self.rows.is_some())?;
        let took = t.elapsed().as_nanos() as u64;
        if self.trace {
            eprintln!(
                "sched {:.4} pass from {t0:.4} of sequence {id}, {n} tokens, each row's log-probabilities, {:.1} ms; {} active, {} waiting",
                crate::monitor::clock(),
                took as f64 / 1e6,
                self.active.len(),
                self.waiting.len()
            );
        }
        // (the next piece goes by this one's: where the head costs more than in the pass before it, one piece is longer than it should be)
        if n >= SCORED_LEAST {
            self.score_part = eighths_without(got.head.as_nanos() as f64, took as f64);
        }
        self.stepped(took, n, 0, 0);
        self.stats.prefill_ns += took;
        self.stats.pass_ns += took;
        self.stats.pass_tokens += n as u64;
        self.stats.prefill_rounds += 1;
        self.pass_tokens = n;
        // (as after any prompt pass: what it could not store exactly sends the sequence back, its figures not used)
        let hit = self.after_step()?;
        self.take_back(&hit)?;
        if hit.contains(&id) {
            return Ok(true);
        }
        let Some(i) = at(&self.active, id) else { return Ok(true) };
        self.active[i].done = end;
        self.tell(i);
        self.publish(i)?;
        if let Some(r) = self.rows.as_mut() {
            r.extend(got.rows.into_iter().map(|w| (id, w, None)));
        }
        let s = &mut self.active[i];
        let (sent, had) = (s.scored.unwrap_or(0), done + got.lps.len());
        self.pending.extend(got.lps.into_iter().skip(sent.saturating_sub(done)).map(|lp| (s.out.clone(), Ev::Lp(lp))));
        s.scored = (end < len).then_some(sent.max(had));
        let mut ended = None;
        if let Some(sample) = got.sample {
            s.prefilling = false;
            self.mark_prompt(i)?;
            let (tok, lp) = self.pick(i, sample, 0)?;
            ended = self.accept(i, tok, lp).map(|f| (id, f));
        }
        if self.heads > 0 {
            self.follow(&[(id, done)], ended.as_slice(), false)?;
        }
        if let (Some((_, f)), Some(i)) = (ended, at(&self.active, id)) {
            self.finish(i, f)?;
        }
        Ok(true)
    }

    /// A round as one step (`ModelStep::one_step`): a token for every sequence that is decoding and, in the same pass, chunks of the prompts of those still on theirs, the oldest first: as
    /// many tokens as the backend takes beside those rows (`prompt_budget`; with no row decoding, a chunk's). The first prompt's chunk is cut to that; a later prompt joins only with its whole
    /// rest, as in `prefill_step`. A sequence that is decoding gets a token every round whatever prompts come in, and a prompt's first token does not wait for a decode step between its chunks.
    ///
    /// Where the step `overlaps` (docs/design/runtime.md section 5, "Launch and finish"), the round's step is launched before the step before it lands: the rows whose token that step chose
    /// read it on the GPU (`Row::after`), and the host takes that step's samples, sends its tokens and ends its sequences while the GPU runs this one. That is so only where the step before chose the
    /// token of every sequence that samples in it: the largest logit of a greedy one, or the draw of one that draws from its own row alone, where the step makes the draw (`ModelStep::draws_rows`). Otherwise
    /// (log-probabilities, a sampler that reads the row on the host) that step lands first, its tokens drawn on the host, and this one is launched after. A sequence that ends in a step has had its row in
    /// the next one run too (the end is seen only when it lands); that row's output is not taken. What a grammar, a penalty or an open call changes on a row turns on the token before: such a sequence has
    /// its row in this step as the others have, and its token is chosen there once the step before has landed (`choose_late`), before the next is launched.
    fn round_one_step(&mut self) -> Result<()> {
        let from = std::time::Instant::now();
        // (a trial's steps are of rows that decode alone: a prompt that comes ends it, and the head reads the rows of those that ran, as the one in flight lands or now)
        if self.trial.on() && self.active.iter().any(|s| s.prefilling) {
            match self.flight {
                Some(_) => self.trial.cut(),
                None => self.read_trial(&[])?,
            }
        }
        if self.flight.as_ref().is_some_and(|f| !(self.ahead_pays() && f.on_device) || self.be.quiet()) || (self.flight.is_some() && self.guessable()) {
            let f = self.flight.take().expect("a step in flight");
            self.land(f)?;
        }
        self.score_round()?;
        // (one sequence alone, decoding, with no step in flight and no prompt to run or let in: its step may be a drafting round, `draft_step`; one whose drafts
        // ride in its row, `rides`, needs none)
        let lone = match &self.active[..] {
            [s] if self.flight.is_none()
                && self.waiting.is_empty()
                && self.loading.is_empty()
                && !s.prefilling
                && !held(s, 0)
                && !((self.riding().is_some() || self.heads > 0) && self.be.draft_rows(1, false) > 1 && rides(s, self.masks_rides())) =>
            {
                Some((s.id, s.done + 1))
            }
            _ => None,
        };
        if let Some((id, upto)) = lone {
            let tb = std::time::Instant::now();
            self.flush();
            self.ensure_pages(id, upto)?;
            if self.active.len() == 1 && self.active[0].id == id && self.draft_step(0, tb)? {
                return Ok(());
            }
        }
        let Some(plan) = self.plan()? else {
            if let Some(f) = self.flight.take() {
                self.land(f)?;
            }
            return Ok(());
        };
        // (a step whose rows carry drafts lands at once: how many tokens each sequence has after it, and which row its next one reads, is known when it lands)
        let drafted = plan.rows.iter().any(|r| r.run > 0);
        if drafted {
            // (and it runs inside its launch: the tokens of a step that landed in this round are sent before it, not once it has run)
            self.flush();
        }
        // (the host's part of the step: its plan and launch, and what the landing before them did once it had the samples)
        let (begun, more) = match self.landed.filter(|l| *l > from) {
            Some(landed) => (landed, Default::default()),
            None => (from, self.wrote),
        };
        let idle = begun.elapsed() + more;
        let f = self.launch(plan)?;
        if f.used == 0 {
            self.ahead.gpu_waited(idle.as_nanos() as u64);
        }
        if f.l.done.is_none() {
            self.ahead.host_took(f.used > 0, (begun.elapsed() + more).as_nanos() as u64);
        }
        if self.flight.is_none() && (drafted || !self.ahead_pays()) {
            return self.land(f);
        }
        debug_assert!(!drafted, "drafts ride in a step with none in flight");
        match self.flight.replace(f) {
            Some(before) => {
                self.land(before)?;
                self.choose_late()
            }
            None => Ok(()),
        }
    }

    /// The tokens of the step in flight that waited for the one before it (`Flight::late`), which has landed: what each request changes on its row is known now, and the step chooses them behind its work,
    /// which the GPU still runs (`ModelStep::choose`). So the next step finds them there, and a request with a grammar or a penalty has a token of every step, as the others have, and holds none of them up.
    fn choose_late(&mut self) -> Result<()> {
        let late = self.flight.as_mut().map(|f| std::mem::take(&mut f.late)).unwrap_or_default();
        let mut rows = Vec::with_capacity(late.len());
        for (row, id) in late {
            // (one that ended with the step before, or went back to wait: its row is taken by nobody)
            let Some(i) = self.active.iter().position(|s| s.id == id) else { continue };
            let proc = self.laid(i);
            let s = &self.active[i];
            let draw = (s.reply.params.temperature > 0.0).then(|| s.sampler.step_draw(0));
            self.stats.laid[1] += proc.is_some() as u64;
            rows.extend((draw.is_some() || proc.is_some()).then_some(Choice { row, draw, proc }));
        }
        let Some(f) = self.flight.as_ref().filter(|_| !rows.is_empty()) else { return Ok(()) };
        if self.trace {
            eprintln!("sched {:.4} {} tokens chosen in the step in flight, by what the one before it chose", crate::monitor::clock(), rows.len());
        }
        self.be.choose(&f.l, rows)?;
        // (a part of the host's work between two steps, as what the landing did)
        self.wrote = self.landed.map_or(self.wrote, |l| l.elapsed());
        Ok(())
    }

    /// Whether the rows of guesses may be those of a sequence in a grammar: beside a draft head, whose steps choose the tokens of rows with guesses, where they put on the rows what a request changes.
    /// And whether they may be those of a sequence with penalties: with no draft head, where the host chooses every row's token in turn.
    fn masks_rides(&self) -> (bool, bool) {
        (self.heads > 0 && self.lays && self.be.lays_rows(), self.heads == 0)
    }

    /// What a step puts on the rows behind the guesses `toks` of sequence `i`, which is in a grammar, and whether a grammar holds each (`Sampler::procs_ahead`). `first`: what is on the row before them.
    #[cfg_attr(not(any(feature = "dev", test)), allow(unused_variables))]
    fn laid_ahead(&mut self, i: usize, toks: &[u32], first: &Option<crate::sampler::Proc>) -> Vec<(Option<crate::sampler::Proc>, bool)> {
        #[allow(unused_mut)]
        let mut rows = self.active[i].sampler.procs_ahead(toks);
        #[cfg(any(feature = "dev", test))]
        if self.lays_nothing {
            rows.iter_mut().for_each(|r| r.0 = None);
        } else if self.lays_late {
            for j in (0..rows.len()).rev() {
                rows[j].0 = if j > 0 { rows[j - 1].0.clone() } else { first.clone() };
            }
        }
        rows
    }

    /// What a step puts on the row of sequence `i`'s next token before it chooses that token: a token alone that is put in the reply in the place of a choice (`Think::puts`), else what the request changes.
    fn laid(&mut self, i: usize) -> Option<crate::sampler::Proc> {
        let s = &mut self.active[i];
        let proc = match s.think.as_ref().and_then(Think::puts) {
            Some(t) => Some(crate::sampler::Proc::only(t)),
            None => s.sampler.proc(),
        };
        #[cfg(any(feature = "dev", test))]
        if self.lays_nothing {
            return None;
        }
        proc
    }

    /// The round's step (`round_one_step`): room for the next token of each sequence that is decoding (the newest give theirs back where there is none), and the prompts' chunks beside them.
    /// A sequence with tokens in the step in flight goes on after them: a decode row there (or its prompt's last chunk) makes this one's row a token not had yet (the head row it is in).
    fn plan(&mut self) -> Result<Option<Plan>> {
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        let tb = std::time::Instant::now();
        let ahead = |f: &Option<Flight>, id: u64| f.as_ref().map_or((0, None), |f| f.of(id));
        // (a sequence is decoding when its prompt has run, or its last chunk is in flight; one whose token in flight is its last by its length or the window's has no row,
        // nor anything else, in this step)
        let window = self.be.window();
        let ends = |f: &Option<Flight>, s: &Seq| ahead(f, s.id).1.is_some() && (s.generated + 1 >= s.reply.max_new || s.tokens.len() + 1 > window);
        // (a counted reply that is `AHEAD` of its count, its token in flight with the rest, sits the step out. Which sit out is read once, here: the count is
        // the request's thread's to move, and one read again after the rows are given their room could let in a row that has none)
        let free: Vec<u64> = self.active.iter().filter(|s| !held(s, ahead(&self.flight, s.id).1.is_some() as usize)).map(|s| s.id).collect();
        let decoding = |f: &Option<Flight>, s: &Seq| (!s.prefilling || ahead(f, s.id).1.is_some()) && !ends(f, s) && free.contains(&s.id);
        let prompting = |f: &Option<Flight>, s: &Seq| s.prefilling && s.scored.is_none() && ahead(f, s.id).1.is_none();
        let ids: Vec<u64> = self.active.iter().filter(|s| decoding(&self.flight, s)).map(|s| s.id).collect();
        for id in ids {
            let Some(s) = self.active.iter().find(|s| s.id == id) else { continue };
            let upto = s.done + ahead(&self.flight, id).0 + 1;
            self.ensure_pages(id, upto)?;
        }
        #[cfg(test)]
        if let Some(b) = self.between.as_mut() {
            b();
        }
        let mut rows: Vec<Riding> = self
            .active
            .iter()
            .filter(|s| decoding(&self.flight, s))
            .map(|s| Riding { id: s.id, after: ahead(&self.flight, s.id).1, ..Default::default() })
            .collect();
        // (as many prompts as a pass of prompts takes: with the rows that are decoding they are no more than the sequences the scheduler runs at once, which the step's head holds)
        let cands: Vec<(u64, usize)> = match self.prompts_wait() || self.scored_now {
            true => Vec::new(),
            false => self.active.iter().filter(|s| prompting(&self.flight, s)).map(|s| (s.id, s.done + ahead(&self.flight, s.id).0)).collect(),
        };
        // (the rows the drafts take are the prompts' tokens' no more: a prompt's chunk is cut to what is left)
        self.guess(&mut rows, !cands.is_empty());
        let n_rows = heads(&rows);
        let budget = if n_rows == 0 { self.be.chunk() } else { self.be.prompt_budget(n_rows).min(self.be.chunk().saturating_sub(n_rows)) };
        let mut picks = self.fill(&cands, budget, n_rows)?;
        // (the room of a later one may have been taken from an earlier one, or from one that was decoding: those went back to wait)
        let slots = self.free.is_some();
        picks.retain(|&(id, n)| {
            at(&self.active, id).is_some_and(|i| {
                let s = &self.active[i];
                s.prefilling && (slots || s.pages.len() * PAGE >= s.done + ahead(&self.flight, id).0 + n)
            })
        });
        rows.retain(|r| at(&self.active, r.id).is_some());
        self.seat(&mut rows, &picks)?;
        self.stats.before_ns += tb.elapsed().as_nanos() as u64;
        if std::mem::take(&mut self.relanded) {
            // (the step in flight landed on the way: its tokens are the host's now, and what ended in it has gone; the room taken stays taken)
            return self.plan();
        }
        let used = picks.iter().map(|p| p.1).sum();
        Ok((!rows.is_empty() || !picks.is_empty()).then_some(Plan { rows, picks, used }))
    }

    /// How long the thread that takes requests in may wait for one (`next_job`) before the next step is to be planned: a step in flight that has long to run is no reason to
    /// plan the next one now, which a request that comes meanwhile would then miss, to wait for two passes and not one. None: it is time, or nothing runs.
    pub fn spare(&self) -> Option<std::time::Duration> {
        let f = self.flight.as_ref()?;
        let ns = if f.used == 0 { self.pace_of(heads(&f.rows)) } else { self.ahead.pass(f.used)? };
        let since = self.landed.map_or(f.t, |l| l.max(f.t)).elapsed();
        let prompts = !self.waiting.is_empty() || self.active.iter().any(|s| s.prefilling);
        self.ahead.rest(ns, since, prompts).filter(|_| !self.be.landed(&f.l))
    }

    /// The next job of `rx`, waited for while the step in flight leaves time (`spare`); None: none came, or no more will.
    pub fn next_job<T>(&self, rx: &std::sync::mpsc::Receiver<T>) -> Option<T> {
        while let Some(d) = self.spare() {
            match rx.recv_timeout(d) {
                Ok(job) => return Some(job),
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => std::thread::sleep(d),
            }
        }
        rx.try_recv().ok()
    }

    /// How the rows' drafts are looked up, where they may carry any: not in a step launched before the one before it lands, whose rows' tokens the host does not have to
    /// look a guess up by (`guessable` says when that one is to land first).
    fn riding(&self) -> Option<crate::draft::PromptLookup> {
        self.lookup.filter(|_| self.flight.is_none())
    }

    /// Whether a sequence with a token in the step in flight would be drafted in the next step, by the tokens it has: that token is most likely the first one guessed, so
    /// what is worth landing the step for is a guess of more than it. The guess that runs is looked up again once the token is known. Where the sequences begin to repeat
    /// themselves so often that the first guess of each run, a step late, costs more than launching ahead saves (`Ahead::delays_guesses`), every step lands first.
    fn guessable(&mut self) -> bool {
        // (a draft head's guesses are made of the rows of a step that landed: `followed`)
        if self.heads > 0 {
            return false;
        }
        let alone = matches!(&self.active[..], [s] if self.waiting.is_empty() && self.loading.is_empty() && draftable(s));
        let flying = self.flight.as_ref().map_or(0, |f| f.rows.len());
        if flying > 0 && (alone || self.lookup.is_some() && self.be.draft_rows(flying, false) > flying) {
            let starts = self.active.iter().filter(|s| draftable(s)).map(|s| s.starts.rate()).sum();
            if self.ahead.delays_guesses(starts, flying, self.pace.of(flying)) {
                return true;
            }
        }
        if let Some(l) = self.lookup {
            let ids: Vec<u64> = self.flight.iter().flat_map(|f| f.rows.iter().map(|r| r.id)).collect();
            let mut rows: Vec<Riding> = ids.into_iter().map(|id| Riding { id, ..Default::default() }).collect();
            let masked = self.masks_rides();
            for r in rows.iter_mut() {
                if let Some(s) = self.active.iter_mut().find(|s| s.id == r.id).filter(|s| rides(s, masked)) {
                    r.guess =
                        crate::draft::known(&self.known, &s.tokens, DRAFT_MOST, self.known_wrong).unwrap_or_else(|| s.index.guess(&s.tokens, l, DRAFT_MOST));
                }
            }
            let n = rows.len();
            let room = self.be.draft_rows(n, false).saturating_sub(n).min(self.be.chunk().saturating_sub(n));
            self.portion(&mut rows, room);
            if rows.iter().any(|r| r.run > 1) {
                return true;
            }
        }
        // (one sequence alone, whose step may be a drafting round of its own: `round_one_step`)
        match &self.active[..] {
            [s] if alone => {
                let decodes = !s.prefilling || self.flight.as_ref().is_some_and(|f| f.of(s.id).1.is_some());
                decodes && self.be.would_draft(&s.tokens)
            }
            _ => false,
        }
    }

    /// The drafts of the rows of the step to come (`rows`: those that decode): the tokens guessed to follow each, looked up in its sequence's own tokens
    /// (`draft::Index`), of which those run that pay for their rows (`Sched::portion`), as many as the step has rows for (`ModelStep::draft_rows`): `prompts` says whether
    /// prompts wait to run beside them, which keep at least half of what the rows leave of the pass.
    fn guess(&mut self, rows: &mut [Riding], prompts: bool) {
        let l = self.riding();
        if l.is_none() && self.heads == 0 {
            return;
        }
        let masked = self.masks_rides();
        for r in rows.iter_mut().filter(|r| r.after.is_none()) {
            let copy = self.copied(r.id);
            if let Some(s) = self.active.iter_mut().find(|s| s.id == r.id).filter(|s| rides(s, masked)) {
                let known = crate::draft::known(&self.known, &s.tokens, if self.heads > 0 { self.heads } else { DRAFT_MOST }, self.known_wrong);
                r.other = copy;
                r.guess = match (known, l) {
                    // (a head's guess has no match to be counted by)
                    (Some(g), _) => crate::draft::Guess { len: if self.heads > 0 { 0 } else { g.len }, ..g },
                    // (the draft head's, made as the step before landed)
                    (None, _) if self.heads > 0 => match s.ahead.0 == s.tokens.len() {
                        true => crate::draft::Guess {
                            toks: std::mem::take(&mut s.ahead.1),
                            sure: std::mem::take(&mut s.ahead.2),
                            block: s.ahead.3,
                            ..Default::default()
                        },
                        false => Default::default(),
                    },
                    (None, Some(l)) => s.index.guess(&s.tokens, l, DRAFT_MOST),
                    (None, None) => Default::default(),
                };
            }
            // (of the head's guess and the one from the sequence's own text the one worth more tokens)
            if let Some(s) = self.active.iter().find(|s| s.id == r.id) {
                let worth = |g: &crate::draft::Guess| self.gains(s, g).iter().sum::<f32>();
                if let Some(o) = r.other.as_mut().filter(|o| worth(o) > worth(&r.guess)) {
                    std::mem::swap(o, &mut r.guess);
                }
            }
        }
        let n = rows.len();
        let left = self.be.chunk().saturating_sub(n);
        let one_pass = self.be.head_in_one_pass();
        // (a sequence none of whose guesses was worth its row, however much room there was, and how many steps on end: `SILENT`)
        if !prompts && !self.heads_all && self.active.iter().all(|s| !s.prefilling) {
            if let Some(gains) = self.worths(rows) {
                for (r, worth) in rows.iter().zip(crate::draft::ahead(&gains, usize::MAX, self.round_time(n, Self::deep(rows)))) {
                    let chosen = |s: &Seq| !r.guess.sure.is_empty() || one_pass && by_ratio(s) && !r.guess.toks.is_empty();
                    if let Some(s) = self.active.iter_mut().find(|s| s.id == r.id).filter(|s| chosen(s)) {
                        s.silent = if worth > 0 { 0 } else { s.silent + 1 };
                    }
                }
            }
        }
        self.portion(rows, self.be.draft_rows(n, prompts).saturating_sub(n).min(if prompts { left / 2 } else { left }));
    }

    /// How many guesses deep the head's passes went that made the guesses of `rows`: as deep as their blocks are, however few of a block's were asked for.
    fn deep(rows: &[Riding]) -> usize {
        rows.iter().flat_map(|r| [Some(&r.guess), r.other.as_ref()]).flatten().filter(|g| g.len == 0).map(|g| g.toks.len().max(g.block)).max().unwrap_or(0)
    }

    /// What each token of the guess `g` at what follows `s` is expected to add to its reply, up to the most it may still have: one looked up by how often such a match gave the model's own token, a draft
    /// head's by how sure the head was of each, or where it does not say by how often those at their places were kept.
    fn gains(&self, s: &Seq, g: &crate::draft::Guess) -> Vec<f32> {
        let most = self.drafts_most(s).min(g.toks.len());
        if g.len > 0 {
            return s.trust.gains(g, most);
        }
        let of = self.lengths.place(g.block);
        if g.sure.len() < most {
            return s.kept[of].gains(&self.heads_kept[of], most);
        }
        crate::draft::Sure::gains(&self.heads_sure[of][!s.greedy as usize].each(&g.sure[..most]))
    }

    /// `gains` of the guess of each of `rows` beside a draft head; None where all are the head's and it does not say how sure it is of them, or where all are to run (a check's, `knowing`, too).
    fn worths(&self, rows: &[Riding]) -> Option<Vec<Vec<f32>>> {
        // (a head that makes them all in one pass says nothing of a reply's that are checked by what they were drawn from, of which those ride that pay by their places)
        let unsaid = |r: &Riding| !r.guess.toks.is_empty() && self.active.iter().any(|s| s.id == r.id && by_ratio(s));
        let told = |r: &Riding| r.guess.len > 0 || !r.guess.sure.is_empty() || self.be.head_in_one_pass() && unsaid(r);
        let said = self.heads > 0 && !self.heads_all && self.known.is_empty() && rows.iter().any(told);
        let of = |r: &Riding| self.active.iter().find(|s| s.id == r.id).map_or(Vec::new(), |s| self.gains(s, &r.guess));
        said.then(|| rows.iter().map(of).collect())
    }

    /// What a lookup in the own text of the sequence `id` finds to follow its tokens, beside a draft head (`ModelStep::rides_beside`): looked up once a token. None: nothing, or where all the head's
    /// guesses or a check's are to run, which are then what is looked at, and while plain steps are timed (`trial`): no guesses ride while a draft head's worth is timed.
    fn copied(&mut self, id: u64) -> Option<crate::draft::Guess> {
        let l = self.copies.filter(|_| !self.heads_all && self.known.is_empty() && !self.trial.on())?;
        let masked = self.masks_rides();
        let most = if self.users == 1 { COPY_MOST } else { DRAFT_MOST };
        let s = self.active.iter_mut().find(|s| s.id == id).filter(|s| rides(s, masked))?;
        #[cfg(feature = "dev")]
        if let Some(g) = crate::draft::known(&self.offered, &s.tokens, DRAFT_MOST, 0) {
            return Some(g);
        }
        if s.copy.0 != s.tokens.len() {
            s.copy = (s.tokens.len(), s.index.guess(&s.tokens, l, most));
        }
        Some(s.copy.1.clone()).filter(|g| !g.toks.is_empty())
    }

    /// The most tokens guessed ahead for `s` that its reply may still have after its row's own, and its context.
    fn drafts_most(&self, s: &Seq) -> usize {
        s.reply.max_new.saturating_sub(s.generated + 1).min(self.be.window().saturating_sub(s.tokens.len() + 1))
    }

    /// The time of a round of `n` sequences by the rows of its step, the head's passes made `deep` guesses deep: beside a prompt that is read in the same step, whose rows take their time whatever rides
    /// beside them, more guesses pay; and so do they where the host's part of a round is long, which is the same however many there are.
    fn round_time(&self, n: usize, deep: usize) -> impl Fn(usize, usize) -> f32 + '_ {
        let followed = self.active.iter().filter(|s| !s.prefilling && s.silent < SILENT).count();
        let fixed = self.beside(n).0 + self.heads_pace.host() + self.heads_pace.of(deep, followed);
        move |rows, _| fixed + self.pace.of(rows)
    }

    /// The time that the prompts read in the next step take beside its `n` rows that decode, and their rows.
    fn beside(&self, n: usize) -> (f32, usize) {
        let prompt: usize = self.active.iter().filter(|s| s.prefilling).map(|s| s.tokens.len().saturating_sub(s.done)).sum();
        let prompt = prompt.min(self.be.chunk().saturating_sub(n));
        (if prompt > 0 { self.ahead.pass(prompt).map_or(0.0, |t| (t - self.pace.of(n)).max(0.0)) } else { 0.0 }, prompt)
    }

    /// How many tokens of its guess each row runs, `room` in all at most (`draft::spread`): by what the sequence's guesses were worth so far, and no more than the
    /// tokens its reply may still have after the row's own, and its context. A draft head's guesses go by how sure it is of each (`ModelStep::follow_sure`).
    fn portion(&self, rows: &mut [Riding], room: usize) {
        if room == 0 || rows.iter().all(|r| r.guess.toks.is_empty()) {
            rows.iter_mut().for_each(|r| r.run = 0);
            return;
        }
        let most = |s: &Seq| self.drafts_most(s);
        if self.heads > 0 {
            // (by what each is worth, the surest of all sequences first and as many as make the most tokens in the round's time; where the head does not say how sure it is, or a check has them all run,
            // every sequence's first, then every one's second)
            if let Some(gains) = self.worths(rows) {
                let runs = crate::draft::ahead(&gains, room, self.round_time(rows.len(), Self::deep(rows)));
                rows.iter_mut().zip(runs).for_each(|(r, k)| r.run = k);
                return;
            }
            let of = |r: &Riding| self.active.iter().find(|s| s.id == r.id).map_or(0, |s| r.guess.toks.len().min(most(s)));
            let runs = crate::draft::even(&rows.iter().map(of).collect::<Vec<_>>(), room);
            rows.iter_mut().zip(runs).for_each(|(r, k)| r.run = k);
            return;
        }
        let gains: Vec<Vec<f32>> = rows
            .iter()
            .map(|r| {
                let Some(s) = self.active.iter().find(|s| s.id == r.id) else { return Vec::new() };
                s.trust.gains(&r.guess, most(s))
            })
            .collect();
        let even = (!self.known.is_empty()).then(crate::draft::Pace::even);
        for (r, k) in rows.iter_mut().zip(crate::draft::spread(&gains, room, even.as_ref().unwrap_or(&self.pace))) {
            r.run = k;
        }
    }

    /// The drafts of the step's rows given their places, once its prompts' chunks (`picks`) are known: cut to the rows and samples they leave, and room in the cache
    /// taken for them only where there is some. Nothing is sent back to wait for a guess: a row whose sequence finds no room keeps its token alone.
    fn seat(&mut self, rows: &mut [Riding], picks: &[(u64, usize)]) -> Result<()> {
        if rows.iter().all(|r| r.run == 0) {
            return Ok(());
        }
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        let used: usize = picks.iter().map(|p| p.1).sum();
        let ends = picks.iter().filter(|p| at(&self.active, p.0).is_some_and(|i| self.active[i].done + p.1 == self.active[i].tokens.len())).count();
        let n = rows.len();
        let room = self.be.draft_rows(n, !picks.is_empty()).saturating_sub(n + ends).min(self.be.chunk().saturating_sub(n + used));
        if heads(rows) > n + room {
            self.portion(rows, room);
        }
        for r in rows.iter_mut().filter(|r| r.run > 0) {
            let s = &self.active[at(&self.active, r.id).expect("a decoding sequence")];
            if self.free.is_none() {
                // (shared pages: the places its last page has left)
                r.run = r.run.min((s.pages.len() * PAGE).saturating_sub(s.done + 1));
            } else if !self.be.grow(s.pages[0], s.done + r.run + 1)? {
                r.run = 0;
            }
        }
        Ok(())
    }

    /// The planned step launched (`ModelStep::launch`), with the grammar masks of the rows that are sampled (the decode rows, then the prompts that end in it).
    ///
    /// Where the step in flight lands after it, what landing would ask of the step for that one's sequences is asked first, so that it is queued before this step's work:
    /// the blocks that step fills named (a model that keeps states at boundaries copies the states there), and each prompt that ends in it marked (a recurrent model's states
    /// at the prompt's end copied aside). Those are the states after that step's tokens, which this step's rows go on from.
    fn launch(&mut self, mut plan: Plan) -> Result<Flight> {
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        // (no guesses ride while a draft head's worth is timed, whoever made them: each row then has its own token alone)
        if self.trial.on() {
            plan.rows.iter_mut().for_each(|r| r.run = 0);
        }
        if let Some(f) = &self.flight {
            let ahead: Vec<(u64, usize, bool)> = f.rows.iter().map(|r| (r.id, 1, false)).chain(f.picks.iter().copied()).collect();
            for (id, n, last) in ahead {
                let Some(i) = at(&self.active, id) else { continue };
                let upto = self.active[i].done + n;
                if self.names() {
                    Self::name_blocks_to(&mut self.be, &mut self.active[i], upto, self.rt.kv_events.as_ref().map(|_| &mut self.kv_out), self.host.as_mut())?;
                }
                if last && self.keep {
                    let slot = self.active[i].pages[0];
                    self.be.mark(slot, upto)?;
                }
            }
        }
        let ahead = |f: &Option<Flight>, id: u64| f.as_ref().map_or(0, |f| f.of(id).0);
        let picks: Vec<(u64, usize, bool)> = plan
            .picks
            .iter()
            .map(|&(id, n)| {
                let s = &self.active[at(&self.active, id).expect("a picked sequence")];
                (id, n, s.done + ahead(&self.flight, id) + n == s.tokens.len())
            })
            .collect();
        let sampled: Vec<usize> = plan
            .rows
            .iter()
            .flat_map(|r| std::iter::repeat_n(r.id, 1 + r.run))
            .chain(picks.iter().filter(|p| p.2).map(|p| p.0))
            .filter_map(|id| at(&self.active, id))
            .collect();
        // (a row that draws has its token from the step too where the draw turns on that row alone, which the step then makes: `Sampler::step_draw`, one ahead where the
        // step in flight has the sequence's draw before it. Rows with drafts are chosen as they land, one after another)
        // (where a draft head's pass is queued behind the step, which reads its tokens there, the step makes the draws of rows with drafts too: each the draw after the one of the row before it,
        // taken only where that row's token is the draft)
        let behind = self.heads > 0 && picks.is_empty() && self.forced.is_none() && self.rows.is_none();
        // (and beside a draft head it makes them where a prompt is read in it too: a guess is checked by what it was drawn from where the draw is made)
        let own =
            self.forced.is_none() && self.rows.is_none() && self.be.draws_rows() && (self.heads > 0 || self.overlap && plan.rows.iter().all(|r| r.run == 0));
        // (with none in flight a step beside a draft head chooses for every request whose next row is the model's own as it is, if not every row after it: `Sampler::chosen_by_the_step`. The next step
        // then waits for its tokens)
        let now = self.heads > 0 && self.flight.is_none();
        // (where the step can put on a row what its request changes there, it chooses for every request but one whose draw or whose log-probabilities are the host's to make: a grammar, an open call or a
        // penalty is then one row's own matter, and the others' steps are launched ahead and their draft head's passes queued behind them as without it)
        let lays = own && self.lays && self.be.lays_rows();
        let on_device = sampled.iter().all(|&i| {
            let s = &self.active[i];
            let stands = s.sampler.drawn_by_the_step() || now && s.sampler.chosen_by_the_step() || lays && s.sampler.laid_by_the_step();
            (s.greedy || (own && stands && s.replay.is_empty())) && !reads_lp(s)
        });
        // (what turns on the tokens so far: with a step in flight it is known once that one landed, `choose_late`)
        let turns = |s: &Seq| !s.greedy && !s.sampler.drawn_by_the_step();
        let ahead_of = on_device && (lays || !sampled.iter().any(|&i| turns(&self.active[i])));
        let drawn = on_device && sampled.iter().any(|&i| !self.active[i].greedy);
        let waits = self.flight.is_some();
        let late: Vec<(usize, u64)> = match drawn && waits {
            true => sampled.iter().enumerate().map(|(r, &i)| (r, &self.active[i])).filter(|(_, s)| turns(s)).map(|(r, s)| (r, s.id)).collect(),
            false => Vec::new(),
        };
        // (a sequence in a grammar whose guesses ride: `land` takes nothing behind its first token but what the masks below stand for)
        for r in plan.rows.iter_mut().filter(|r| r.run > 0) {
            r.laid = at(&self.active, r.id).filter(|&i| self.active[i].sampler.changes()).map(|_| Vec::new());
        }
        if drawn && lays && !waits {
            let mut put = Vec::with_capacity(sampled.len());
            while put.len() < sampled.len() {
                let i = sampled[put.len()];
                let first = if turns(&self.active[i]) { self.laid(i) } else { None };
                // (behind it the rows of its guesses, where any ride: of a request that a grammar holds the grammar's masks behind each, else the model's own rows, and `land` takes nothing behind a token
                // that changes the next one)
                let ridden = plan.rows.iter_mut().find(|r| r.id == self.active[i].id && r.run > 0);
                let run = ridden.as_ref().map_or(0, |r| r.run);
                let mut behind = Vec::new();
                if let Some(r) = ridden.filter(|r| r.laid.is_some()) {
                    let rows = self.laid_ahead(i, r.drafts(), &first);
                    r.laid = Some(rows.iter().map(|x| x.1).collect());
                    behind = rows.into_iter().map(|x| x.0).collect();
                }
                behind.resize(run, None);
                self.stats.laid[0] += first.is_some() as u64;
                self.stats.laid[2] += behind.iter().flatten().count() as u64;
                put.push(first);
                put.extend(behind);
            }
            self.be.lay(put);
        }
        if drawn {
            // (its rows in the step stand one after another)
            let mut before = (usize::MAX, 0);
            let draws = sampled.iter().map(|&i| {
                before = (i, if before.0 == i { before.1 + 1 } else { 0 });
                let s = &self.active[i];
                (!s.greedy && s.reply.params.temperature > 0.0 && !(waits && turns(s)))
                    .then(|| s.sampler.step_draw(self.flight.as_ref().is_some_and(|f| f.of(s.id).1.is_some()) as usize + before.1))
            });
            let draws = draws.collect();
            self.be.draw_rows(draws);
        }
        if self.heads > 0 {
            let mut checks = Vec::with_capacity(sampled.len());
            for r in &plan.rows {
                // (the head's own guesses, not those a sequence's text gave or a check said)
                let own = drawn && r.guess.len == 0 && self.known.is_empty();
                let mut s = self.active.iter_mut().find(|s| s.id == r.id).filter(|s| own && by_ratio(s));
                checks.extend((0..=r.run).map(|j| {
                    let s = s.as_mut().filter(|_| j < r.run)?;
                    Some(crate::sampler::Checked {
                        slot: *s.pages.first()?,
                        place: j,
                        guess: *r.guess.toks.get(j)?,
                        coin: s.sampler.coin(),
                        point: s.sampler.coin(),
                    })
                }));
            }
            self.be.check_guesses(checks);
        }
        let read = |id: u64| at(&self.active, id).is_some_and(|i| self.active[i].silent < SILENT);
        let how = match self.heads > 0 && plan.rows.iter().map(|r| r.id).chain(picks.iter().map(|p| p.0)).any(read) {
            false => Following::Not,
            true if self.trial.on() => Following::Later,
            true if behind && on_device && plan.rows.iter().any(|r| read(r.id)) => Following::Behind,
            true => Following::Landed,
        };
        self.tell_following(how);
        if self.heads > 0 {
            // (a guess behind row `j` of a sequence is of the token after the one that row chooses, by the draw after that row's: which of its rows is the last kept the step finds by itself)
            let of = |r: &Riding| {
                let s = at(&self.active, r.id).map(|i| &self.active[i]).filter(|s| how == Following::Behind && !s.greedy)?;
                Some((*s.pages.first()?, s.sampler.guess_draws(s.done + 2, 1, r.run + self.heads)?))
            };
            let told = plan.rows.iter().filter_map(of).filter(|_| crate::dynamic::guesses_drawn()).collect();
            self.be.guess_draws(told);
        }
        // (what each sampled row asks of the step beside its token: its candidates (of the row its draw sees where the request changes it: what is put on it, `procs`), and the total
        // of that row's weights a draw with no top-k takes, or the model's row's sum of exponentials for log-probabilities)
        let (mut procs, mut asks) = (Vec::with_capacity(sampled.len()), Vec::with_capacity(sampled.len()));
        // (what a request with penalties changes on the rows of its guesses, by its sequence: `land` then takes them as they stand)
        let mut behind: Vec<(usize, std::vec::IntoIter<Option<crate::sampler::Proc>>)> = Vec::new();
        if self.heads == 0 {
            for r in plan.rows.iter_mut().filter(|r| r.run > 0) {
                let Some(i) = at(&self.active, r.id).filter(|&i| self.active[i].sampler.counted()) else { continue };
                let made = self.active[i].sampler.counted_ahead(r.drafts());
                r.laid = Some(vec![false; made.len()]);
                behind.push((i, made.into_iter()));
            }
        }
        let mut last = usize::MAX;
        for &i in &sampled {
            let s = &mut self.active[i];
            let chosen = s.greedy || drawn;
            let (total, mut proc) = if chosen { (None, None) } else { s.sampler.gpu_ask() };
            // (a sequence's rows stand one after another: past its first those of its guesses)
            if let Some(b) = behind.iter_mut().find(|b| b.0 == i && last == i && !chosen) {
                proc = b.1.next().flatten();
            }
            last = i;
            asks.push((!(chosen && !reads_lp(s))).then(|| match total {
                Some(t) => Sum::Total(t),
                None if reads_lp(s) => Sum::Lse,
                None => Sum::None,
            }));
            procs.push(proc);
        }
        let rows: Vec<Row> = plan
            .rows
            .iter()
            .map(|r| {
                let s = &self.active[at(&self.active, r.id).expect("a decoding sequence")];
                let pos = s.done + ahead(&self.flight, r.id);
                Row { token: if r.after.is_some() { 0 } else { s.tokens[pos] }, pos, pages: &s.pages, after: r.after, drafts: r.drafts() }
            })
            .collect();
        let jobs: Vec<PrefillJob> = picks
            .iter()
            .map(|&(id, n, last)| {
                let s = &self.active[at(&self.active, id).expect("a picked sequence")];
                let start = s.done + ahead(&self.flight, id);
                PrefillJob { pages: &s.pages, start, tokens: &s.tokens[start..start + n], last }
            })
            .collect();
        let (t, t0) = (std::time::Instant::now(), crate::monitor::clock());
        self.be.procs(procs);
        self.be.draws(&asks);
        let kv = rows.iter().map(|r| r.pos as u64 + 1).sum();
        #[cfg(feature = "dev")]
        if let Some(steps) = self.steps.as_mut() {
            steps.push(StepMade {
                rows: plan.rows.iter().zip(&rows).map(|(r, row)| (r.id, row.pos)).collect(),
                guesses: rows.iter().map(|row| row.drafts.len()).collect(),
                jobs: picks.iter().zip(&jobs).map(|(p, j)| (p.0, j.start, j.tokens.len(), j.last)).collect(),
            });
        }
        let l = self.be.launch(&rows, &jobs)?;
        drop((rows, jobs));
        Ok(Flight { l, rows: plan.rows, picks, used: plan.used, kv, t, t0, launched: t.elapsed(), on_device: ahead_of, drawn, late, how })
    }

    /// A launched step's samples (`ModelStep::finish`) taken: each decode row's token chosen and sent, each prompt chunk's tokens counted (a prompt's first token at its last), and the sequences
    /// that ended given their slot back; a sequence that holds a block the step could not store exactly is sent back instead (`after_step`).
    fn land(&mut self, f: Flight) -> Result<()> {
        let at = |a: &Vec<Seq>, id: u64| a.iter().position(|s| s.id == id);
        debug_assert!(f.late.is_empty(), "a step that lands has chosen every token");
        // (as before a drafted step's launch: what landed earlier in this round is sent now)
        self.flush();
        let (decoded, prompted) = self.be.finish(f.l)?;
        // (its own time: from its launch, or from the landing of the step before it where it was launched ahead of that)
        let now = std::time::Instant::now();
        let took = now.duration_since(self.landed.map_or(f.t, |l| l.max(f.t)));
        let waited = self.landed.is_none_or(|l| f.t >= l);
        self.landed = Some(now);
        let n_rows = f.rows.len();
        if self.trace {
            // (all rows it ran, the replies' guesses and the prompts' tokens too, and the graph they ran in, by the rule of its launch: rows that decode alone, or prompts whose last token is all that is left)
            let ran = heads(&f.rows) + f.used;
            // (one prompt's last token by itself has none: the graph of one row is a reply's)
            let graph = if (ran > 1 || f.used == 0) && f.picks.iter().all(|&(_, n, last)| n == 1 && last) { self.be.graph_of(ran) } else { None };
            eprintln!(
                "sched {:.4} step from {:.4}: {} rows, {} prompts {:?} of {} tokens, {:.1} ms; {} active, {} waiting; launched in {:.1} ms; {ran} rows with the guesses and the prompts, {}",
                crate::monitor::clock(),
                f.t0,
                n_rows,
                f.picks.len(),
                f.picks.iter().map(|p| p.0).collect::<Vec<_>>(),
                f.used,
                took.as_secs_f64() * 1e3,
                self.active.len(),
                self.waiting.len(),
                f.launched.as_secs_f64() * 1e3,
                graph.map_or("no graph".to_string(), |k| format!("a graph of {k}"))
            );
        }
        let took = took.as_nanos() as u64;
        self.stepped(took, f.used, n_rows, f.kv);
        let plain = matches!(f.how, Following::Not | Following::Later);
        match f.used {
            0 if self.heads > 0 && plain => {}
            0 => self.pace.saw(heads(&f.rows), took),
            n => {
                self.ahead.pass_took(n, took);
                self.lengths.with_prompts();
            }
        }
        // (a step no sequence had a guess in says what a plain one takes at the most, whether it is a trial's first or came so by itself)
        if self.heads > 0 && waited && n_rows > 0 && f.used == 0 && heads(&f.rows) == n_rows {
            // (a check's step takes the time `heads_priced` says, or the machine's own would stand beside given ones)
            let took = self.heads_price.map_or(took, |_| self.pace.of(n_rows) as u64);
            self.worth.saw_waited(n_rows, took, &self.pace);
        }
        // (a round's whole time, the host's part and the head's passes in it: from the landing before, of a step of the same kind)
        let round = self.round_from.take().filter(|r| r.1 == plain && f.used == 0).map(|r| now.duration_since(r.0).as_nanos() as u64);
        let (passed, block) = (std::mem::take(&mut self.passed), std::mem::take(&mut self.block_ran));
        if let Some(ns) = round.filter(|_| self.heads > 0 && !plain) {
            self.heads_pace.waited(ns.saturating_sub(took + passed));
        }
        if n_rows > 0 {
            self.stats.decode_ns += took;
            self.stats.steps += 1;
            self.stats.rows += n_rows as u64;
            self.stats.by_rows[n_rows.min(ROWS_COUNTED)] += 1;
        } else {
            self.stats.prefill_ns += took;
        }
        if !f.picks.is_empty() {
            self.stats.prefill_rounds += 1;
            self.stats.both += (n_rows > 0) as u64;
            // (the step's whole time, its rows' share too: a recompute is priced no cheaper than it is)
            self.stats.pass_ns += took;
            self.stats.pass_tokens += f.used as u64;
        }
        self.pass_tokens = f.used;
        // what the step could not store exactly: the output of the sequences that hold such a block is not used (they are sent back below)
        let hit = self.after_step()?;
        let tc = std::time::Instant::now();
        let mut ended: Vec<(u64, Finish)> = Vec::new();
        // (the rows a draft head follows: each sequence's first position in the step)
        let mut ran: Vec<(u64, usize)> = Vec::new();
        let (mut row, mut made) = (0, 0);
        // (and what they would have made with a draft model's shorter blocks: `Lengths::count`)
        let mut counted = [0; crate::draft::LENGTHS];
        for r in &f.rows {
            let first = row;
            row += 1 + r.run;
            if hit.contains(&r.id) {
                continue;
            }
            let Some(i) = at(&self.active, r.id) else { continue };
            // (the row's token, then its drafts up to the first the model would not have chosen: each row's sample is chosen as a step's is, seed for seed, and
            // the next row stands only where it is the token that row was run with. The tokens the cache holds are counted one more before each, as a step's are)
            let (base, mut kept) = (self.active[i].done, 0);
            // (the guesses that a token of the model was held to: a round broken off with those before kept says nothing of the ones behind)
            let mut asked = r.run;
            // (of the guess that ran and of the one that did not: whether the tokens so far are its own, how many of it a token of the model stands beside, and how many are that token)
            let guesses = [Some(&r.guess), r.other.as_ref()];
            let mut held = [(true, 0, 0); 2];
            ran.push((r.id, base));
            for (j, &sample) in decoded[first..row].iter().enumerate() {
                self.active[i].done = base + j + 1;
                self.publish(i)?;
                let put = self.active[i].think.as_ref().is_some_and(|t| t.puts().is_some());
                let (tok, lp) = self.pick_landed(i, sample, first + j, f.drawn)?;
                let fin = self.accept(i, tok, lp);
                // (every token a guess was made at says what such guesses are worth, the first one that did not run too)
                for (g, (on, seen, right)) in guesses.iter().zip(&mut held) {
                    let Some((g, &t)) = g.filter(|_| *on).and_then(|g| Some((g, g.toks.get(j)?))) else { continue };
                    (*on, *seen, *right) = (t == tok, *seen + 1, *right + (t == tok) as usize);
                    if g.len > 0 {
                        self.active[i].trust.saw(g.len + j, g.others, t == tok);
                    }
                }
                let same = j < r.run && (held[0].0 || self.heads_trusted);
                kept += same as usize;
                made += 1;
                if let Some(fin) = fin {
                    ended.push((r.id, fin));
                    break;
                }
                if !same {
                    break;
                }
                // (nor do the step's own choices stand behind a token that changes the rows after it, as where it opens a call, nor beside one that is put in the reply, which takes no number of the
                // request's as the draws of the rows behind it count on)
                let s = &self.active[i];
                let stands = match &r.laid {
                    // (the row behind a grammar's guess: with the mask that the grammar has there)
                    Some(laid) => laid.get(j).is_some_and(|&held| held == s.sampler.in_a_grammar()),
                    None => !(f.drawn && !s.greedy && s.sampler.changes()),
                };
                if !stands || f.drawn && !s.greedy && (put || s.think.as_ref().is_some_and(|t| t.puts().is_some())) {
                    asked = kept;
                    break;
                }
            }
            self.active[i].starts.saw(asked, kept);
            self.lengths.count(&mut counted, self.active[i].done - base, r.guess.len > 0);
            // (a reply that ended among its guesses says nothing of those after its end)
            let goes_on = ended.last().is_none_or(|e| e.0 != r.id);
            for (g, (_, seen, right)) in guesses.into_iter().zip(held).filter_map(|(g, h)| Some((g.filter(|g| goes_on && !g.sure.is_empty())?, h))) {
                let of = self.lengths.place(g.block);
                let sure = &mut self.heads_sure[of][!self.active[i].greedy as usize];
                let each = sure.each(&g.sure);
                sure.saw(&g.sure, seen, right);
                self.active[i].kept[of].saw_some(seen, right, &each, crate::draft::Kept::OWN);
                self.heads_kept[of].saw_some(seen, right, &each, crate::draft::Kept::ALL);
            }
            if r.run > 0 {
                if self.active[i].done < base + 1 + r.run {
                    self.be.keep_first(&self.active[i].pages, self.active[i].done)?;
                }
                for (c, v) in self.stats.drafts.iter_mut().zip([1, r.run, kept]) {
                    *c += v as u64;
                }
                if self.heads > 0 && r.guess.len > 0 {
                    for (c, v) in self.stats.copies.iter_mut().zip([1, r.run, kept]) {
                        *c += v as u64;
                    }
                } else if self.heads > 0 && r.guess.sure.is_empty() && goes_on {
                    let of = self.lengths.place(r.guess.block);
                    self.active[i].kept[of].saw(asked, kept, crate::draft::Kept::OWN);
                    self.heads_kept[of].saw(asked, kept, crate::draft::Kept::ALL);
                }
            }
        }
        for (k, &(id, n, _)) in f.picks.iter().enumerate() {
            let sample = prompted.get(k).copied().flatten();
            let my_row = row;
            row += sample.is_some() as usize;
            if hit.contains(&id) {
                continue;
            }
            let Some(i) = at(&self.active, id) else { continue };
            ran.push((id, self.active[i].done));
            self.active[i].done += n;
            self.tell(i);
            self.publish(i)?;
            if let Some(sample) = sample {
                self.active[i].prefilling = false;
                self.mark_prompt(i)?;
                let (tok, lp) = self.pick_landed(i, sample, my_row, f.drawn)?;
                if let Some(fin) = self.accept(i, tok, lp) {
                    ended.push((id, fin));
                }
            }
        }
        if self.heads > 0 {
            if let Some(ns) = round.filter(|_| n_rows > 0 && !self.heads_all) {
                // (a check's round takes the time `heads_priced` says)
                #[cfg(test)]
                let own = self.block_price.map_or(0.0, |t| t(block));
                #[cfg(not(test))]
                let own = 0.0;
                let priced =
                    self.heads_price.map(|beside| self.pace.of(heads(&f.rows)) + if plain { 0.0 } else { (beside(n_rows) + own) * self.pace.of(n_rows) });
                let ns = priced.map_or(ns, |t| t as u64);
                let kind = match plain {
                    true => crate::draft::Round::Kept,
                    false => self.lengths.saw(n_rows, self.drafted(&f.rows), block, ns, (made, counted), &self.pace, self.worth.plain(n_rows, &self.pace)),
                };
                self.weigh(&f.rows, ns, plain, made, kind);
            }
            match f.how {
                Following::Not => {}
                Following::Later => {
                    let slot = |id: u64| self.active.iter().find(|s| s.id == id).and_then(|s| s.pages.first().copied());
                    self.trial.landed(ran.iter().filter_map(|&(id, from)| Some((id, slot(id)?, from))));
                }
                _ => self.follow(&ran, &ended, true)?,
            }
            // (the last step of a trial landed: its rows, with those of the steps before it)
            if f.how == Following::Later && self.flight.is_none() && self.followed() {
                self.read_trial(&ended)?;
            }
            if n_rows > 0 && f.used == 0 {
                self.round_from = Some((now, plain));
            }
        }
        // (every row's token is chosen before a sequence gives its room back: the step's logits are the backend's until then)
        for (id, fin) in ended {
            if let Some(i) = at(&self.active, id) {
                self.finish(i, fin)?;
            }
        }
        self.take_back(&hit)?;
        self.stats.after_ns += tc.elapsed().as_nanos() as u64;
        self.wrote = now.elapsed();
        Ok(())
    }

    /// The step told what the draft head does with the rows of the pass to come (`ModelStep::following`): before every pass, a prompt's own too.
    fn tell_following(&mut self, how: Following) {
        if self.heads > 0 {
            self.be.following(how);
        }
        match how {
            Following::Later => self.trial.launched(),
            // (the backend keeps no rows for later past such a step)
            _ => drop(self.trial.end()),
        }
    }

    /// How many tokens the draft head is to guess for each sequence that decodes in the next step (`draft::ahead`), after a step that landed with `ended` at their end: by what was kept of its
    /// guesses so far, and the times of the steps by their rows and of the head's passes. Counts the steps in which a sequence's were worth nothing, however much room there was (`Seq::silent`).
    fn heads_ask(&mut self, ended: &[(u64, Finish)]) -> Vec<(u64, usize)> {
        let window = self.be.window();
        // (what the sequences' own texts say to come: where that is worth as many tokens as the head could guess, it makes none)
        let own: Vec<(u64, f32)> = self
            .active
            .iter()
            .map(|s| s.id)
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|id| {
                let g = self.copied(id)?;
                let s = self.active.iter().find(|s| s.id == id)?;
                Some((id, self.gains(s, &g).iter().sum()))
            })
            .collect();
        let spared = |id: u64, k: usize| if own.iter().any(|o| o.0 == id && o.1 >= k as f32) { (id, 0) } else { (id, k) };
        let next: Vec<&Seq> = self.active.iter().filter(|s| !s.prefilling && !ended.iter().any(|e| e.0 == s.id)).collect();
        if self.heads_wait && (!self.waiting.is_empty() || self.active.iter().any(|s| s.prefilling)) {
            return next.iter().map(|s| (s.id, 0)).collect();
        }
        let masked = self.masks_rides();
        let most = |s: &Seq| match rides(s, masked) && s.silent < SILENT {
            true => self.heads.min(s.reply.max_new.saturating_sub(s.generated + 1)).min(window.saturating_sub(s.tokens.len() + 1)),
            false => 0,
        };
        if self.heads_all {
            // (of a block whose length is held, all that it has)
            let long = self.lengths.held().unwrap_or(usize::MAX);
            self.be.head_length(long);
            return next.iter().map(|s| (s.id, most(s).min(long))).collect();
        }
        // (plain steps timed first, or again: no guess rides in them, and the head reads their rows after the last)
        if !next.is_empty() && !self.active.iter().any(|s| s.prefilling) && self.worth.trial(next.len()) {
            self.trial.begin(crate::draft::HeadWorth::TRIAL.min(self.be.chunk() / next.len()));
            return next.iter().map(|s| (s.id, 0)).collect();
        }
        // (how long the blocks are, of a head that guesses in blocks: no more is asked of a sequence than its block has)
        let followed = next.iter().filter(|s| s.silent < SILENT).count();
        let long = self.lengths.pick(next.len().max(1), followed, self.worth.slips(next.len().max(1)));
        self.be.head_length(long);
        let most = |s: &Seq| most(s).min(long);
        // (one pass makes all of a sequence's guesses, and says how sure it is of each: which of them are worth their rows is chosen then, `Sched::portion`)
        if self.heads_say && self.be.head_in_one_pass() {
            return next.iter().map(|s| spared(s.id, most(s))).collect();
        }
        let n = next.len();
        let (of, chosen) = (self.lengths.place(long), self.lengths.chosen());
        let gains: Vec<Vec<f32>> = next.iter().map(|s| s.kept[of].gains(&self.heads_kept[of], most(s))).collect();
        // (a prompt read in the same step takes its time whatever rows ride beside it, so that more guesses pay there)
        let (beside, prompt) = self.beside(n);
        // (the host's part of a round is the same however many guesses it has: where it is long, more of them pay)
        // (and a block takes its time however few of its guesses are asked for)
        let deep = |depth: usize| if chosen && depth > 0 { long } else { depth };
        let time = |rows: usize, depth: usize| beside + self.heads_pace.host() + self.pace.of(rows) + self.heads_pace.of(deep(depth), followed);
        let room = self.be.draft_rows(n, false).saturating_sub(n).min(self.be.chunk().saturating_sub(n));
        let (free, asks) = if self.be.every_guess(n) {
            crate::draft::each_all(&gains, room, |rows| self.pace.knows(rows), time)
        } else {
            (crate::draft::ahead(&gains, usize::MAX, time), crate::draft::ahead(&gains, room, time))
        };
        let ids: Vec<u64> = next.iter().map(|s| s.id).collect();
        for ((id, &worth), _) in ids.iter().zip(&free).zip(&gains).filter(|x| !x.1.is_empty() && prompt == 0) {
            let s = self.active.iter_mut().find(|s| s.id == *id).expect("a sequence that decodes");
            s.silent = match worth {
                0 => s.silent + 1,
                // (what they are worth is said by the chances they are given: `Sched::guess`)
                _ if self.heads_say && !by_ratio(s) => s.silent,
                _ => 0,
            };
        }
        let mut asks: Vec<(u64, usize)> = ids.into_iter().zip(asks).map(|(id, k)| spared(id, k)).collect();
        // (one sequence, whose guesses each take a pass that can be the last: it is asked for all of them, and they end where the next no longer pays by the chances of those made)
        self.halt = None;
        if let ([(id, k @ 1..)], true) = (&mut asks[..], self.heads_say && self.be.head_halts()) {
            let s = self.active.iter().find(|s| s.id == *id).expect("a sequence that decodes");
            let all = self.heads.min(self.drafts_most(s)).min(room);
            if !by_ratio(s) && all > 0 {
                let times = (0..=all).map(|j| beside + self.heads_pace.host() + self.pace.of(n + j) + self.heads_pace.of(j, followed)).collect();
                let sure = self.heads_sure[of][!s.greedy as usize].clone();
                self.halt = Some(crate::draft::Halt { times, next: s.kept[of].chances(&self.heads_kept[of], all), sure });
                *k = all;
            }
        }
        asks
    }

    /// A round of the sequences of `rows` that took `ns` and made `made` tokens, `plain` or with the draft head, weighed (`HeadWorth`): where the head has fallen behind plain steps it follows none of
    /// the sequences any more, nor those that come until it is tried again. `kind`: whether its blocks were of the length that is kept.
    fn weigh(&mut self, rows: &[Riding], ns: u64, plain: bool, made: usize, kind: crate::draft::Round) {
        if plain {
            // (a round in which guesses from the replies' own texts rode is no plain one by its time)
            let again = match heads(rows) == rows.len() {
                true => self.worth.saw_plain(rows.len(), ns, &mut self.pace),
                false => self.worth.passed(rows.len()),
            };
            if again {
                self.heads_kept = Default::default();
                self.lengths.anew();
            }
            return;
        }
        let open = self.lengths.open(rows.len());
        if self.worth.saw_blocks(rows.len(), self.drafted(rows), ns, made, &self.pace, kind, open) {
            self.active.iter_mut().for_each(|s| s.silent = SILENT);
        }
    }

    /// How many of the sequences of `rows` the draft head follows.
    fn drafted(&self, rows: &[Riding]) -> usize {
        rows.iter().filter(|r| self.active.iter().any(|s| s.id == r.id && s.silent < SILENT)).count()
    }

    /// The trial is over, with none of its steps in flight: the head reads their rows. `ended`: the sequences the last of them ended.
    fn read_trial(&mut self, ended: &[(u64, Finish)]) -> Result<()> {
        // (of the sequences that run, in the slots they run in, as they all are: one that is not is a fault of what is kept here, and would be an error in the step for every sequence of it. A server
        // leaves it out, says so once and counts it; a check fails for the count)
        let here = |r: &(u64, i32, usize)| self.active.iter().any(|s| s.id == r.0 && s.pages.first() == Some(&r.1));
        let (ran, lost): (Vec<_>, Vec<_>) = self.trial.end().into_iter().partition(here);
        self.left_out(lost.len() as u64);
        let ran: Vec<(u64, usize)> = ran.into_iter().map(|r| (r.0, r.2)).collect();
        if ran.is_empty() {
            return Ok(());
        }
        self.stats.trials += 1;
        self.follow(&ran, ended, false)
    }

    /// `n` sequences were left out of a pass of the draft head, whose rows were not to be had: said once, and counted.
    fn left_out(&mut self, n: u64) {
        if n > 0 && self.stats.follow_lost == 0 {
            eprintln!("glyd: rows the draft head was to read were not kept: {n} requests go on with no guess there. Their replies are whole; this is a fault of the engine's");
        }
        self.stats.follow_lost += n;
    }

    /// Whether plain steps are timed beside the draft head now (`Trial`), for a check that has a request come then.
    #[cfg(feature = "dev")]
    pub fn in_trial(&self) -> bool {
        self.trial.on()
    }

    /// The step's draft head run after a step that landed (`ModelStep::follow`): `ran` the sequences whose rows ran in it, in its rows' order, each with the position of its first. The head reads
    /// every row whose next token is known, so that its keys have no holes, and guesses for the sequences that go on decoding and take drafts (`rides`) the tokens their next rows carry. The tokens
    /// the step chose are sent first: a request does not wait for the guesses of its next ones.
    /// `one`: the rows are one step's, whose head's pass is a round's.
    fn follow(&mut self, ran: &[(u64, usize)], ended: &[(u64, Finish)], one: bool) -> Result<()> {
        self.flush();
        let asks = self.heads_ask(ended);
        let (mut ids, mut seqs) = (Vec::with_capacity(ran.len()), Vec::with_capacity(ran.len()));
        for &(id, from) in ran {
            let Some(s) = self.active.iter().find(|s| s.id == id).filter(|s| s.silent < SILENT) else { continue };
            // (none of a sequence that was sent back to run again since)
            let Some(next) = s.tokens.get(from + 1..(s.done + 1).min(s.tokens.len())).filter(|n| !n.is_empty()) else { continue };
            ids.push(id);
            seqs.push(Followed { slot: s.pages[0], pos: from, next, guesses: asks.iter().find(|a| a.0 == id).map_or(0, |a| a.1) });
        }
        if seqs.is_empty() {
            // (what was queued behind the step for sequences that are gone runs to its end before their room is given back)
            return self.be.follow(&seqs).map(drop);
        }
        // (the guesses for a reply that draws are of the tokens behind its last, by the draws it makes next)
        let drawn = |q: &Followed, id: u64| {
            let s = self.active.iter().find(|s| s.id == id).filter(|s| q.guesses > 0 && !s.greedy)?;
            Some((q.slot, s.sampler.guess_draws(q.pos + q.next.len() + 1, 0, q.guesses)?))
        };
        let told = seqs.iter().zip(&ids).filter_map(|(q, &id)| drawn(q, id)).filter(|_| crate::dynamic::guesses_drawn()).collect();
        self.be.guess_draws(told);
        let halts = self.halt.is_some() && seqs.len() == 1;
        self.be.follow_until(self.halt.take().filter(|_| halts));
        let t = std::time::Instant::now();
        let guessed = self.be.follow(&seqs)?;
        let mut sure = self.be.follow_sure();
        if self.heads_mute {
            sure.clear();
        }
        self.heads_say = !sure.is_empty() && (self.heads_say || sure.iter().any(|x| !x.is_empty()));
        sure.resize(guessed.len(), Vec::new());
        let asked = || seqs.iter().map(|q| q.guesses).max().unwrap_or(0);
        // (passes that may end early are as deep as the guesses they made)
        let depth = self.be.follow_deep().unwrap_or_else(|| if halts { guessed[0].len() } else { asked() });
        // (a block takes its time whatever was asked of it)
        self.block_ran = if self.lengths.chosen() && depth > 0 { self.be.head_ran() } else { 0 };
        let depth = depth.max(self.block_ran);
        let lost = self.be.follow_lost();
        let ns = t.elapsed().as_nanos() as u64;
        self.stats.follow_ns += ns;
        self.passed = ns;
        if self.trace {
            let rows: usize = seqs.iter().map(|q| q.next.len()).sum();
            let read: usize = seqs.iter().filter(|q| q.next.len() > 1 + self.heads).map(|q| q.next.len()).sum();
            eprintln!("sched {:.4} the draft head: {rows} rows, {read} of prompts, {depth} deep, {:.2} ms", crate::monitor::clock(), ns as f64 / 1e6);
        }
        // (a pass that read a prompt's rows too is not the time beside a step of rows that decode)
        if one && seqs.iter().all(|q| q.next.len() <= 1 + self.heads) {
            self.heads_pace.saw(depth, seqs.len(), ns);
        }
        for ((id, toks), sure) in ids.into_iter().zip(guessed).zip(sure) {
            if let Some(s) = self.active.iter_mut().find(|s| s.id == id) {
                if let Some(g) = self.guessed.as_mut().filter(|_| !toks.is_empty()) {
                    g.push((s.tokens.clone(), toks.clone()));
                }
                // (how sure the head is of a token it drew says which token it is)
                s.ahead = (s.tokens.len(), toks, if by_ratio(s) { Vec::new() } else { sure }, self.block_ran);
            }
        }
        self.left_out(lost);
        Ok(())
    }

    /// One step for every sequence that is decoding (each needs a page for its next token first).
    fn decode_step(&mut self) -> Result<()> {
        let tb = std::time::Instant::now();
        // (a counted reply that is `AHEAD` of its count sits the step out. Which sit out is read once, here: the count is the request's thread's to move, and
        // one read again after the rows are given their room could let in a row that has none)
        let ids: Vec<u64> = self.active.iter().filter(|s| !s.prefilling && !held(s, 0)).map(|s| s.id).collect();
        for &id in &ids {
            let Some(s) = self.active.iter().find(|s| s.id == id) else { continue };
            let upto = s.done + 1;
            self.ensure_pages(id, upto)?;
        }
        #[cfg(test)]
        if let Some(b) = self.between.as_mut() {
            b();
        }
        // (the rows given room, in their order now: room for one may have sent another back)
        let idx: Vec<usize> = self.active.iter().enumerate().filter(|(_, s)| !s.prefilling && ids.contains(&s.id)).map(|(i, _)| i).collect();
        if idx.is_empty() {
            return Ok(());
        }
        if let [i] = idx[..] {
            if self.draft_step(i, tb)? {
                return Ok(());
            }
        }
        let procs: Vec<_> = idx.iter().map(|&i| self.active[i].sampler.proc()).collect();
        let rows: Vec<Row> = idx.iter().map(|&i| Row::new(self.active[i].tokens[self.active[i].done], self.active[i].done, &self.active[i].pages)).collect();
        self.stats.before_ns += tb.elapsed().as_nanos() as u64;
        let t = std::time::Instant::now();
        self.be.procs(procs);
        #[cfg(feature = "dev")]
        if let Some(steps) = self.steps.as_mut() {
            steps.push(StepMade {
                rows: idx.iter().zip(&rows).map(|(&i, r)| (self.active[i].id, r.pos)).collect(),
                guesses: rows.iter().map(|r| r.drafts.len()).collect(),
                jobs: Vec::new(),
            });
        }
        let samples = self.be.launch(&rows, &[]).and_then(|l| self.be.finish(l))?.0;
        self.stepped(t.elapsed().as_nanos() as u64, 0, rows.len(), rows.iter().map(|r| r.pos as u64 + 1).sum());
        self.stats.decode_ns += t.elapsed().as_nanos() as u64;
        self.stats.steps += 1;
        self.stats.rows += rows.len() as u64;
        self.stats.by_rows[rows.len().min(ROWS_COUNTED)] += 1;
        // (a row whose token could not be stored exactly has the step's output taken back below: its token is not used)
        let hit = self.after_step()?;
        let tc = std::time::Instant::now();
        let mut ended = Vec::new();
        for (row, (&i, sample)) in idx.iter().zip(samples).enumerate() {
            if hit.contains(&self.active[i].id) {
                continue;
            }
            self.active[i].done += 1;
            self.publish(i)?;
            let (tok, lp) = self.pick(i, sample, row)?;
            if let Some(f) = self.accept(i, tok, lp) {
                ended.push((i, f));
            }
        }
        // the indices shift as sequences are taken out: from the last
        for (i, f) in ended.into_iter().rev() {
            self.finish(i, f)?;
        }
        self.take_back(&hit)?;
        self.stats.after_ns += tc.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// The decode step of the one sequence `i` that decodes, where the step drafts (`ModelStep::draft`): the tokens a drafting round gives, each sent and added as a step's
    /// would be, up to the sequence's end. Not for a sequence that is not to be drafted (`draftable`): its step is the plain one. False: the step does not draft.
    fn draft_step(&mut self, i: usize, tb: std::time::Instant) -> Result<bool> {
        let s = &mut self.active[i];
        if !draftable(s) {
            return Ok(false);
        }
        let row = Row::new(s.tokens[s.done], s.done, &s.pages);
        let (t, kv) = (std::time::Instant::now(), row.pos as u64 + 1);
        let Some(toks) = self.be.draft(&row, &s.tokens[..=s.done], if s.greedy { None } else { Some(&mut s.sampler) })? else { return Ok(false) };
        self.stats.before_ns += t.duration_since(tb).as_nanos() as u64;
        self.stepped(t.elapsed().as_nanos() as u64, 0, 1, kv);
        self.stats.decode_ns += t.elapsed().as_nanos() as u64;
        (self.stats.steps, self.stats.rows) = (self.stats.steps + 1, self.stats.rows + 1);
        self.stats.by_rows[1] += 1;
        // (the cache holds the row's token and every token of the round but its last, which the next round takes: each token taken as a plain step's is, the
        // tokens the cache holds counted one more before it, so that what is published (named) never runs past the tokens the sequence has)
        let base = self.active[i].done;
        self.active[i].starts.saw(toks.len(), toks.len().saturating_sub(1));
        for (j, tok) in toks.into_iter().enumerate() {
            self.active[i].done = base + j + 1;
            self.publish(i)?;
            if self.chosen.is_some() {
                *self.chosen_apart.entry(self.active[i].id).or_default() += 1;
            }
            if let Some(f) = self.accept(i, tok, None) {
                return self.finish(i, f).map(|_| true);
            }
        }
        Ok(true)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::sampler::Params;
    use std::sync::mpsc::{channel, Receiver};

    /// A model that is a function of the tokens in its pages: the token after a sequence is a hash of all of it, so a wrong page, a lost token or a stale cache entry changes every token after.
    /// It models the cache's extra memory too: a page that holds a token for which `heavy` is true needs one of `slabs` slabs (it is then raw: held exactly, and named heavy); a page that finds no slab is void: what it
    /// holds reads back wrong, and it is named lost (a token the scheduler used from a void page changes every token after it).
    pub struct Fake {
        pub store: Vec<[u32; PAGE]>,
        pub chunk: usize,
        pub released: usize,
        pub steps: usize,
        pub eos: Vec<i64>,
        pub heavy: fn(u32) -> bool,
        pub slabs: usize,
        pub slabs_used: usize,
        /// The first extra memory: a page that holds a heavy token takes a unit of it where there is one (it stays an ordinary page, kept for later prompts like any other), else a slab.
        pub chunks: usize,
        pub chunks_used: usize,
        /// Pages: 0 plain, 1 raw (holds a slab), 2 void, 3 plain and holding a unit of the first extra memory.
        pub state: Vec<u8>,
        pub pending: Lost,
        /// At this step the status's rings are said to have overflowed.
        pub overflow_at: Option<usize>,
        pub voided: usize,
        /// A decode step takes this long (to see when a token reaches its request).
        pub decode_delay: std::time::Duration,
        /// A model split over several GPUs: each stage's step timer and how long its part of a decode step takes, one after another (the watchdog's
        /// stages, `server::watchdog::Watch::stage`).
        pub stages: Vec<(Arc<crate::server::watchdog::StageTimer>, std::time::Duration)>,
        /// The embedding passes it ran, each its inputs' count (`hidden`, `hidden_batch`), and the most inputs and tokens a pass takes (`hidden_room`).
        pub embed_passes: Vec<usize>,
        pub embed_room: (usize, usize),
        /// A token whose embedding pass fails (u32::MAX: every pass fails, the engine's own fault).
        pub embed_fails: Option<u32>,
        /// The logits of each row of the last step (`row_of` the token it chose), what `logits` gives; the GPU's largest 64 of them where `gpu_top` (else `top` has none: the draws read the row), and how often a row was read.
        pub rows: Vec<Vec<f32>>,
        pub gpu_top: bool,
        pub logit_reads: usize,
        /// The queries past the candidates the draws asked (`total`, `bins`, `tokens`).
        pub queries: usize,
        /// What the draws of the step's rows put on them (`ModelStep::procs`): where `gpu_top`, the candidates, totals, bins and tokens are of the rows the draws see, as a GPU's are.
        pub procs: Vec<Option<crate::sampler::Proc>>,
        /// The prompt tokens the model has run (a prompt that finds its blocks in the cache runs fewer).
        pub prefilled: Arc<std::sync::atomic::AtomicUsize>,
        /// The tokens its decode steps have made, a row a token (a test reads it after the fake has moved into its server's thread).
        pub decoded: Arc<std::sync::atomic::AtomicUsize>,
        /// A model that says these tokens after any prompt (then the end token 0), for the tests of what is made of a reply's text; `script_from` is the length of the prompt it was begun after.
        pub script: Option<Vec<u32>>,
        /// A model that says the first of these scripts, the second after a prompt that has the token here once, the third where it has it twice, and so on: a
        /// chat whose tool results each begin with that token.
        pub rounds: Option<(u32, Vec<Vec<u32>>)>,
        pub script_from: usize,
        /// A model that goes on to its answer once its thinking is closed: after the reply's first of these tokens (the closing mark's last), it says the tokens
        /// that follow here, then the end token 0, whatever the script holds for those places.
        pub answer: Option<(u32, Vec<u32>)>,
        /// How many sequences' prompt chunks `prefill_many` takes in one pass (1: one at a time), and the passes of more than one it has made.
        pub batch: usize,
        pub batches: usize,
        /// A round is one step (`one_step`): the prompt tokens it takes beside decode rows (None: what a chunk holds after them), and each step's rows and prompt tokens.
        pub one_step: bool,
        pub beside: Option<usize>,
        pub stepped: Vec<(usize, usize)>,
        /// The decode step that fails as a call of the driver does, and with what status (700: an illegal address, after which the context is lost; 1: an invalid value, after which it is not).
        pub fault: Option<(usize, i32)>,
        /// The decode steps that find no GPU memory, as a step does whose buffer another program's memory left no room for (status 2: the context lives).
        pub no_memory: std::ops::Range<usize>,
        /// What other programs hold of the GPU (`ModelStep::others_hold`), shared so that a test changes it while the scheduler runs.
        pub others: Option<Arc<std::sync::atomic::AtomicU64>>,
        /// The LoRA adapters it serves (`ModelStep::adapter`): a sequence may run with adapter 1 to this; 0, none. Its tokens are the same with one.
        pub adapters: u32,
        /// Adapter versions let go (`adapter_drop`).
        pub gone: Vec<u32>,
        /// It makes a prompt's log-probabilities in its passes (`ModelStep::score`), and those passes: where each begins and its tokens.
        pub scores: bool,
        pub scored: Vec<(usize, usize)>,
        /// It takes a prompt's images (`ModelStep::images`); its tokens are its prompt's alone, so what tells two images apart is the names of the cache's blocks. `places`: it says where they lie
        /// (`seen_places`); else they stand before the first token.
        pub sees: bool,
        pub places: bool,
        /// Its rows may carry drafts (`ModelStep::rides`), this many rows a step at most, and it repeats what it read (`echo_of`): 0, neither.
        pub rides: usize,
    }

    /// A row of logits (2,048 tokens) in which `token` is the largest and the one after it the second.
    pub fn row_of(token: u32) -> Vec<f32> {
        let mut r = vec![-5.0f32; 2048];
        r[token as usize] = 10.0;
        r[token as usize + 1] = 5.0;
        r
    }

    /// What a made-up model's pass over `toks` from `start` on gives where it is read for the log-probabilities of the tokens after its rows (`ModelStep::score`).
    fn scored_of(toks: &[u32], start: usize, sample: Option<Sample>, next: &[u32], k: usize, words: bool) -> Scored {
        assert!(next.len() == toks.len() - start - sample.is_some() as usize, "{} tokens after the rows from {start} of {}", next.len(), toks.len());
        let rows: Vec<Vec<f32>> = (0..next.len()).map(|j| row_of(next_of(&toks[..start + j + 1]))).collect();
        let lps = rows.iter().zip(next).map(|(r, &t)| logprobs_of(r, t, k, None)).collect();
        Scored { sample, lps, rows: if words { rows } else { Vec::new() }, head: Default::default() }
    }

    /// How far back a made-up model that repeats what it read looks (`echo_of`).
    pub const ECHO: usize = 11;

    /// The token after `toks` of a made-up model that mostly says again what stands `ECHO` tokens before, as an edit of a file does, and one time in six (and
    /// where that token is past `row_of`'s) a word of its own: which it is, and the word, turn on every token before it (`next_of`), so a lost token or a draft left in
    /// the cache changes the reply.
    pub fn echo_of(toks: &[u32]) -> u32 {
        let own = next_of(toks);
        match toks.len().checked_sub(ECHO) {
            Some(at) if own % 6 != 0 && toks[at] < 2000 => toks[at],
            _ => own,
        }
    }

    /// What a model that repeats (`echo_of`) says after `prompt`, `n` tokens.
    pub fn echoed(prompt: &[u32], n: usize) -> Vec<u32> {
        let mut t = prompt.to_vec();
        for _ in 0..n {
            t.push(echo_of(&t));
        }
        t[prompt.len()..].to_vec()
    }

    /// The width of the made-up model's hidden states (`hidden_of`).
    pub const FAKE_WIDTH: usize = 4;

    /// The made-up model's hidden states of `tokens` (`FAKE_WIDTH` values a token): token t at place i has ((t (j + 1) + i) mod 13) + 1 at dimension j, and
    /// where it reads both ways each value has the input's token count added (a row that reads the tokens after it), so that the two differ.
    pub fn hidden_of(tokens: &[u32], both_ways: bool) -> Vec<f32> {
        let after = if both_ways { tokens.len() as f32 } else { 0.0 };
        tokens.iter().enumerate().flat_map(|(i, &t)| (0..FAKE_WIDTH).map(move |j| ((t as usize * (j + 1) + i) % 13) as f32 + 1.0 + after)).collect()
    }

    pub fn next_of(toks: &[u32]) -> u32 {
        let mut h = 17u64;
        for &t in toks {
            h = h.wrapping_mul(1_315_423_911).wrapping_add(t as u64 + 7);
            h ^= h >> 13;
        }
        (h % 1000) as u32 + 1
    }

    impl Fake {
        /// Row `row` of the last step as its draw sees it (`procs` put on it, as a GPU makes it) where the fake has a GPU's candidates, and whether anything was put on it.
        fn drawn(&self, row: usize) -> Option<(Vec<f32>, bool)> {
            let r = self.rows.get(row).filter(|_| self.gpu_top)?;
            Some(match self.procs.get(row) {
                Some(Some(p)) => (p.resolve(r.len()).apply(r), true),
                _ => (r.clone(), false),
            })
        }

        pub fn new(pages: usize, chunk: usize) -> Fake {
            Fake {
                store: vec![[0; PAGE]; pages],
                chunk,
                released: 0,
                steps: 0,
                eos: vec![0],
                heavy: |_| false,
                slabs: usize::MAX,
                slabs_used: 0,
                chunks: 0,
                chunks_used: 0,
                state: vec![0; pages],
                pending: Lost::default(),
                overflow_at: None,
                voided: 0,
                decode_delay: std::time::Duration::ZERO,
                stages: Vec::new(),
                embed_passes: Vec::new(),
                embed_room: (1, chunk),
                embed_fails: None,
                rows: Vec::new(),
                gpu_top: false,
                logit_reads: 0,
                queries: 0,
                procs: Vec::new(),
                prefilled: Default::default(),
                decoded: Default::default(),
                script: None,
                rounds: None,
                script_from: 0,
                answer: None,
                batch: 1,
                batches: 0,
                one_step: false,
                beside: None,
                stepped: Vec::new(),
                fault: None,
                no_memory: 0..0,
                others: None,
                adapters: 0,
                gone: Vec::new(),
                scores: false,
                scored: Vec::new(),
                sees: false,
                places: false,
                rides: 0,
            }
        }
        /// The token after `toks` (`n` of them): the hash, or the script's word for this place.
        fn said(&self, toks: &[u32], n: usize) -> u32 {
            if self.rides > 0 {
                return echo_of(toks);
            }
            if let Some((mark, answer)) = &self.answer {
                if let Some(at) = toks[self.script_from.min(n)..n].iter().position(|t| t == mark) {
                    return answer.get(n - self.script_from - at - 1).copied().unwrap_or(0);
                }
            }
            if let Some((result, rounds)) = &self.rounds {
                let k = toks[..self.script_from.min(n)].iter().filter(|t| *t == result).count();
                return rounds.get(k).and_then(|s| s.get(n - self.script_from)).copied().unwrap_or(0);
            }
            match &self.script {
                Some(s) => s.get(n - self.script_from).copied().unwrap_or(0),
                None => next_of(toks),
            }
        }
        fn clear(&mut self, page: usize) {
            match self.state[page] {
                1 => self.slabs_used -= 1,
                3 => self.chunks_used -= 1,
                _ => {}
            }
            self.state[page] = 0;
        }
        fn write(&mut self, page: usize, off: usize, tok: u32) {
            if off == 0 {
                self.clear(page);
            }
            if self.state[page] == 2 {
                return;
            }
            self.store[page][off] = tok;
            if (self.heavy)(tok) && self.state[page] == 0 {
                if self.chunks_used < self.chunks {
                    self.chunks_used += 1;
                    self.state[page] = 3;
                } else if self.slabs_used < self.slabs {
                    self.slabs_used += 1;
                    self.state[page] = 1;
                    self.pending.raw.push(page as i32);
                } else {
                    self.state[page] = 2;
                    self.voided += 1;
                    self.pending.void.push(page as i32);
                }
            }
        }
        fn read(&self, pages: &[i32], n: usize) -> Vec<u32> {
            (0..n)
                .map(|p| {
                    let page = pages[p / PAGE] as usize;
                    let t = self.store[page][p % PAGE];
                    if self.state[page] == 2 {
                        t ^ 0xDEAD_0000
                    } else {
                        t
                    }
                })
                .collect()
        }
    }

    impl ModelStep for Fake {
        fn window(&self) -> usize {
            self.store.len() * PAGE
        }
        fn images(&mut self, _slot: i32, _prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<()> {
            if images.is_empty() || self.sees {
                Ok(())
            } else {
                Err(crate::ffi::Error::of(Kind::Request, "this model reads no images".to_string()))
            }
        }
        fn shown(&mut self, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<Vec<Shown>> {
            Ok(if self.places { seen_places(prompt, images) } else { crate::vision::shown_whole(images).into_iter().collect() })
        }
        fn adapter(&mut self, _slot: i32, k: u32) -> Result<()> {
            if k == crate::lora::UNLOADED || self.gone.contains(&k) {
                return Err(crate::ffi::Error::of(Kind::Refused(404), format!("adapter {k}: it was unloaded from this server")));
            }
            if k <= self.adapters {
                Ok(())
            } else {
                Err(crate::ffi::Error::of(Kind::Request, "this model serves no LoRA adapters".to_string()))
            }
        }
        fn adapter_add(&mut self, _a: &crate::lora::Adapter, k: u32) -> Result<()> {
            if self.adapters == 0 || k != self.adapters + 1 {
                return Err(crate::ffi::Error::of(Kind::Request, format!("adapter {k}: this fake serves {}", self.adapters)));
            }
            self.adapters = k;
            Ok(())
        }
        fn adapter_drop(&mut self, k: u32) {
            self.gone.push(k);
        }
        fn chunk(&self) -> usize {
            self.chunk
        }
        fn pages(&self) -> usize {
            self.store.len()
        }
        fn eos(&self) -> Vec<i64> {
            self.eos.clone()
        }
        fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
            self.prefilled.fetch_add(tokens.len(), Relaxed);
            for (k, &t) in tokens.iter().enumerate() {
                let p = start + k;
                self.write(pages[p / PAGE] as usize, p % PAGE, t);
            }
            if last {
                self.script_from = start + tokens.len();
            }
            let sample = last.then(|| Sample { token: self.said(&self.read(pages, start + tokens.len()), start + tokens.len()), logit: 0.0, logprob: None });
            if let Some(s) = &sample {
                self.rows = vec![row_of(s.token)];
            }
            Ok(sample)
        }
        fn scores(&self) -> std::result::Result<(), &'static str> {
            self.scores.then_some(()).ok_or("this made-up model scores no prompt")
        }
        fn score(&mut self, job: &PrefillJob, next: &[u32], k: usize, words: bool) -> Result<Scored> {
            self.scored.push((job.start, job.tokens.len()));
            let sample = self.prefill(job.pages, job.start, job.tokens, job.last)?;
            Ok(scored_of(&self.read(job.pages, job.start + job.tokens.len()), job.start, sample, next, k, words))
        }
        fn prefill_rows(&self) -> usize {
            self.batch
        }
        fn prefill_many(&mut self, jobs: &[PrefillJob]) -> Result<Vec<Option<Sample>>> {
            let (mut out, mut rows) = (Vec::new(), Vec::new());
            for j in jobs {
                let s = self.prefill(j.pages, j.start, j.tokens, j.last)?;
                rows.extend(s.map(|x| row_of(x.token)));
                out.push(s);
            }
            if !rows.is_empty() {
                self.rows = rows;
            }
            self.batches += (jobs.len() > 1) as usize;
            Ok(out)
        }
        fn one_step(&self) -> bool {
            self.one_step
        }
        fn prompt_budget(&self, rows: usize) -> usize {
            self.beside.unwrap_or(self.chunk.saturating_sub(rows))
        }
        fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<(Vec<Sample>, Vec<Option<Sample>>)> {
            assert!(self.one_step, "a step of both, of a model whose rounds are two passes");
            let tokens: usize = jobs.iter().map(|j| j.tokens.len()).sum();
            let n: usize = rows.iter().map(Row::heads).sum();
            assert!(n + tokens <= self.chunk, "{n} rows and {tokens} prompt tokens in a step that holds {}", self.chunk);
            self.stepped.push((n, tokens));
            let decoded = if rows.is_empty() { Vec::new() } else { self.decode(rows)? };
            let mut all = if rows.is_empty() { Vec::new() } else { std::mem::take(&mut self.rows) };
            let mut prompted = Vec::new();
            for j in jobs {
                let s = self.prefill(j.pages, j.start, j.tokens, j.last)?;
                all.extend(s.map(|x| row_of(x.token)));
                prompted.push(s);
            }
            self.rows = all;
            Ok((decoded, prompted))
        }
        fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
            std::thread::sleep(self.decode_delay);
            for (timer, took) in &self.stages {
                let _step = timer.step();
                std::thread::sleep(*took);
            }
            self.steps += 1;
            self.decoded.fetch_add(rows.len(), Relaxed);
            if let Some((_, status)) = self.fault.filter(|f| f.0 == self.steps) {
                return Err(crate::ffi::Error::of(
                    crate::ffi::Kind::of_status(status),
                    format!("cuLaunchKernel: the made-up model's step {} failed ({status})", self.steps),
                ));
            }
            if self.no_memory.contains(&self.steps) {
                return Err(crate::ffi::Error::of(
                    crate::ffi::Kind::OutOfMemory,
                    "cuMemAlloc of 64 MiB (12 MiB of the GPU's 16376 MiB free): out of memory (2)",
                ));
            }
            if self.overflow_at == Some(self.steps) {
                self.pending.overflow = true;
            }
            for r in rows {
                for (p, t) in (r.pos..).zip(r.tokens()) {
                    self.write(r.pages[p / PAGE] as usize, p % PAGE, t);
                }
            }
            let out: Vec<Sample> = rows
                .iter()
                .flat_map(|r| (r.pos + 1..).take(r.heads()).map(move |n| (r.pages, n)))
                .map(|(pages, n)| Sample { token: self.said(&self.read(pages, n), n), logit: 0.0, logprob: None })
                .collect();
            self.rows = out.iter().map(|s| row_of(s.token)).collect();
            Ok(out)
        }
        fn rides(&self) -> Option<crate::draft::PromptLookup> {
            (self.rides > 0).then(crate::draft::PromptLookup::default)
        }
        fn draft_rows(&self, _rows: usize, _prompt: bool) -> usize {
            self.rides
        }
        fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
            self.logit_reads += 1;
            self.rows.get(row).cloned().ok_or_else(|| crate::ffi::Error("no logits".into()))
        }
        fn procs(&mut self, procs: Vec<Option<crate::sampler::Proc>>) {
            self.procs = procs;
        }
        fn processed(&mut self, row: usize) -> bool {
            self.gpu_top && matches!(self.procs.get(row), Some(Some(_)))
        }
        fn top(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
            let (r, _) = self.drawn(row)?;
            Some(crate::sampler::emu::top(&r))
        }
        fn top_raw(&mut self, row: usize) -> Option<Vec<(u32, f32)>> {
            let r = self.rows.get(row).filter(|_| self.gpu_top)?.clone();
            Some(crate::sampler::emu::top(&r))
        }
        // (as a GPU's: those tokens alone, not a read of the row)
        fn gather(&mut self, row: usize, tokens: &[u32]) -> Result<Vec<(u32, f32)>> {
            let r = self.rows.get(row).ok_or_else(|| crate::ffi::Error("no logits".into()))?;
            Ok(tokens.iter().filter_map(|&t| r.get(t as usize).map(|&x| (t, x))).collect())
        }
        fn embeds(&self, _both_ways: bool) -> Result<()> {
            Ok(())
        }
        /// `hidden_of`'s rows: an input of more tokens than a chunk refused where it reads both ways, as the executor refuses it. Each input's pass takes
        /// `decode_delay`, as a step does.
        fn hidden(&mut self, tokens: &[u32], both_ways: bool) -> Result<Vec<f32>> {
            if tokens.is_empty() || (both_ways && tokens.len() > self.chunk) {
                return Err(crate::ffi::Error(format!("an input of {} tokens, where a pass holds {}", tokens.len(), self.chunk)));
            }
            std::thread::sleep(self.decode_delay);
            self.embed_passes.push(1);
            if let Some(t) = tokens.iter().find(|&&t| Some(t) == self.embed_fails || self.embed_fails == Some(u32::MAX)) {
                return Err(crate::ffi::Error(format!("a pass with token {t}, which the made-up model fails")));
            }
            Ok(hidden_of(tokens, both_ways))
        }
        /// An input with images: `hidden`'s rows, the images' count added to each value, so that an answer says they came with it.
        fn hidden_seen(&mut self, tokens: &[u32], images: &[Arc<crate::vision::Image>], both_ways: bool) -> Result<Vec<f32>> {
            Ok(self.hidden(tokens, both_ways)?.into_iter().map(|x| x + images.len() as f32).collect())
        }
        /// Several inputs in one pass that takes `decode_delay`, each its rows alone (`hidden_of`).
        fn hidden_batch(&mut self, inputs: &[Vec<u32>], both_ways: bool) -> Result<Vec<Vec<f32>>> {
            let n: usize = inputs.iter().map(Vec::len).sum();
            if let Some(t) = inputs.iter().flatten().find(|&&t| Some(t) == self.embed_fails || self.embed_fails == Some(u32::MAX)) {
                std::thread::sleep(self.decode_delay);
                self.embed_passes.push(inputs.len());
                return Err(crate::ffi::Error(format!("a pass with token {t}, which the made-up model fails")));
            }
            if inputs.len() > self.embed_room.0 || n > self.embed_room.1 || inputs.iter().any(|t| t.is_empty()) {
                return Err(crate::ffi::Error(format!("a pass of {} inputs of {n} tokens, where a pass takes {:?}", inputs.len(), self.embed_room)));
            }
            std::thread::sleep(self.decode_delay);
            self.embed_passes.push(inputs.len());
            Ok(inputs.iter().map(|t| hidden_of(t, both_ways)).collect())
        }
        fn hidden_room(&self) -> (usize, usize) {
            self.embed_room
        }
        /// The made-up model gives hidden states beside the sequences it runs (a test of the scheduler's turns between the two).
        fn embeds_beside(&self) -> bool {
            true
        }
        // (as a GPU's totals, bins and tokens of the row the draw sees, where it has candidates: a token taken out in none)
        fn total(&mut self, row: usize, max: f32, temperature: f32) -> Option<u64> {
            let (r, _) = self.drawn(row)?;
            self.queries += 1;
            Some(crate::sampler::emu::total(&r, max, temperature))
        }
        fn bins(&mut self, row: usize, q: &crate::sampler::Query) -> Option<crate::sampler::Bins> {
            let (r, _) = self.drawn(row)?;
            self.queries += 1;
            Some(crate::sampler::emu::bins(&r, q))
        }
        fn tokens(&mut self, row: usize, q: &crate::sampler::Query, cap: usize) -> Option<Vec<(u32, f32)>> {
            let (r, _) = self.drawn(row)?;
            self.queries += 1;
            Some(crate::sampler::emu::tokens(&r, q)).filter(|v| v.len() <= cap)
        }
        // (as a GPU's sum of the model's row, about its largest)
        fn mass(&mut self, row: usize, temperature: f32) -> Option<f64> {
            let r = self.rows.get(row).filter(|_| self.gpu_top)?;
            let max = r.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            Some(r.iter().map(|&x| (((x - max) / temperature) as f64).exp()).sum())
        }
        fn release(&mut self, pages: &[i32]) -> Result<()> {
            self.released += pages.len();
            for &p in pages {
                self.clear(p as usize);
            }
            Ok(())
        }
        fn lost(&mut self) -> Lost {
            std::mem::take(&mut self.pending)
        }
        fn others_hold(&self) -> Option<u64> {
            self.others.as_ref().map(|o| o.load(Relaxed))
        }
        // (the host tier: a page's tokens are its keys and values, copied as their bytes; a void page has nothing to copy)
        fn host_block_bytes(&self) -> Option<usize> {
            Some(4 * PAGE)
        }
        fn host_block(&mut self, page: i32) -> Result<Option<crate::kv_host::HostBlock>> {
            let p = page as usize;
            Ok((self.state[p] != 2).then(|| crate::kv_host::HostBlock {
                form: crate::kv_host::Form::Bf16,
                bytes: self.store[p].iter().flat_map(|t| t.to_le_bytes()).collect(),
                states: None,
            }))
        }
        fn load_host_block(&mut self, page: i32, b: &crate::kv_host::HostBlock) -> Result<bool> {
            let p = page as usize;
            if b.bytes.len() != 4 * PAGE {
                return Ok(false);
            }
            self.clear(p);
            for (k, c) in b.bytes.chunks_exact(4).enumerate() {
                self.store[p][k] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            Ok(true)
        }
    }

    /// What the model says after `prompt`, `n` tokens (it stops at `eos` unless told to go on).
    pub fn reference(prompt: &[u32], n: usize) -> Vec<u32> {
        let mut t = prompt.to_vec();
        for _ in 0..n {
            let x = next_of(&t);
            t.push(x);
        }
        t[prompt.len()..].to_vec()
    }

    fn reply(max_new: usize) -> Reply {
        Reply {
            params: Params { temperature: 0.0, ..Params::default() },
            max_new,
            ignore_eos: false,
            logprobs: None,
            stop_ids: Vec::new(),
            progress: false,
            adapter: 0,
        }
    }

    pub fn add<B: ModelStep>(s: &mut Sched<B>, prompt: Vec<u32>, max_new: usize) -> (Receiver<Ev>, Arc<AtomicBool>) {
        let (tx, rx) = channel();
        let abort = Arc::new(AtomicBool::new(false));
        crate::otel::adopt(&abort); // (the request `otel::with_caller` names, where a test follows one: as the server sends a sequence)
        s.submit(Submit {
            prompt,
            reply: reply(max_new),
            out: tx,
            abort: abort.clone(),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        (rx, abort)
    }

    /// What a router reads of the scheduler each round (the metrics' `glyd_queue_prompt_tokens`, `glyd_batch_tokens` and the prefill rate the queue's time is
    /// estimated from): the prompt tokens still to run of the sequences waiting, and the tokens the running ones hold, as sequences are taken in and end.
    #[test]
    fn the_queues_prompt_tokens_and_the_batchs_tokens_are_left_each_round() {
        let mut s = Sched::new(Fake::new(64, 32), 1);
        let rt = Context::new();
        s.set_context(rt.clone());
        let fig = |i: usize| rt.sched[i].load(Relaxed);
        let rx: Vec<_> = [20usize, 30, 40].iter().map(|&n| add(&mut s, (1..=n as u32).collect(), 4).0).collect();
        assert_eq!((fig(30), fig(31)), (90, 0), "three prompts waiting, none running");
        s.tick().unwrap();
        // (one is taken in and its prompt runs: the queue is the others', the batch holds its prompt)
        assert!(fig(30) == 70 && fig(31) >= 20, "{} {}", fig(30), fig(31));
        assert!(fig(32) >= 20 && fig(33) > 0, "the prompts' rate");
        run(&mut s);
        assert_eq!((fig(30), fig(31)), (0, 0));
        drop(rx);
    }

    /// #589: each step's figures (`ops::Steps`) add up, over a run, to the requests' own: the steps' prompt tokens to the prompts' tokens, their rows that
    /// decode to the tokens written less each sequence's first (its prompt's pass wrote it), their rows' KV tokens to each row's sequence's length at its step;
    /// every sequence's queue, prompt, decode and whole time observed once; and /stats and /metrics say them. With a prompt's pass apart from the rows that
    /// decode, and with rounds that are one step of both.
    #[test]
    fn the_steps_add_up_to_the_requests() {
        for one_step in [false, true] {
            let rt = Context::new();
            let mut f = Fake::new(128, 32);
            f.one_step = one_step;
            let mut s = Sched::new(f, 4).in_context(rt.clone());
            let lens = [20usize, 45, 7, 70, 33, 12];
            let rx: Vec<_> = lens.iter().enumerate().map(|(k, &n)| add(&mut s, prompt(k as u32 + 900, n), 9).0).collect();
            run(&mut s);
            let outs: Vec<Vec<u32>> = rx.iter().map(|r| collect(r).0).collect();
            let (steps, secs, prefill, rows, kv) = rt.figures.steps.totals();
            let written: usize = outs.iter().map(Vec::len).sum();
            let kv_want: u64 = lens.iter().zip(&outs).map(|(&p, o)| (1..o.len()).map(|j| (p + j) as u64).sum::<u64>()).sum();
            assert_eq!((prefill, rows, kv), (lens.iter().sum::<usize>() as u64, (written - lens.len()) as u64, kv_want), "one step {one_step}");
            assert!(steps >= s.stats.steps && steps > 0 && secs >= 0.0, "{steps} {}", s.stats.steps);
            assert_eq!(rt.figures.steps.tokens.count(), steps);
            assert_eq!(rt.figures.steps.tokens.sum() as u64, prefill + rows);
            let f = &rt.figures;
            assert_eq!(
                [f.queue_time.count(), f.prefill_time.count(), f.decode_time.count(), f.inference_time.count()],
                [lens.len() as u64; 4],
                "a phase each sequence"
            );
            // (the last step's queue: none waits at the end)
            let last = f.steps.last();
            assert!(last.queued == 0 && last.queued_uncached == 0 && last.ns > 0 || last.ns == 0, "{last:?}");
            let stats = stats_json_of(&rt);
            let v: serde_json::Value = serde_json::from_str(&stats).unwrap_or_else(|e| panic!("{e}: {stats}"));
            assert_eq!(
                (v["step"]["count"].as_u64(), v["step"]["prefill_tokens"].as_u64(), v["step"]["decode_rows"].as_u64()),
                (Some(steps), Some(prefill), Some(rows))
            );
            assert_eq!(v["sent_back"]["room"].as_u64(), Some(0), "{stats}");
            let life = crate::ops::Life::default();
            let text = crate::ops::render_of(&rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
            for line in [
                format!("glyd_step_prefill_tokens_total {prefill}\n"),
                format!("glyd_step_decode_rows_total {rows}\n"),
                format!("glyd_step_decode_kv_tokens_total {kv}\n"),
                format!("glyd_step_duration_seconds_count {steps}\n"),
                format!("glyd_iteration_tokens_total_count {steps}\n"),
                format!("glyd_request_queue_time_seconds_count {}\n", lens.len()),
                "glyd_sequences_sent_back_total{reason=\"room\"} 0\n".to_string(),
            ] {
                assert!(text.contains(&line), "{line} in {text}");
            }
        }
    }

    /// #589: sequences sent back for room are counted by why (`glyd_sequences_sent_back_total{reason="room"}`), and the reasons add up to the preempted.
    #[test]
    fn sequences_sent_back_for_room_are_counted_by_why() {
        let rt = Context::new();
        // (12 pages of 16 tokens: four sequences of 60 tokens do not fit at once, each alone does)
        let mut s = Sched::new(Fake::new(12, 16), 4).in_context(rt.clone());
        let rx: Vec<_> = (0..4).map(|k| add(&mut s, prompt(k + 300, 30), 30).0).collect();
        run(&mut s);
        for r in &rx {
            collect(r);
        }
        let room = s.stats.sent_back[Sent::Room as usize];
        assert!(
            room > 0 && room == s.stats.preempted && s.stats.sent_back.iter().sum::<u64>() == s.stats.preempted,
            "{:?} {}",
            s.stats.sent_back,
            s.stats.preempted
        );
        assert_eq!(rt.figures.sent_back[0].load(Relaxed), room);
    }

    /// #589: how many more sequences of a few lengths fit now (`ops::Capacity`, /v1/glyd/status' `capacity`, /metrics' `glyd_capacity_sequences`): the pages the
    /// scheduler's cache has free over a sequence's pages, at most the places its users leave; the longest a sequence holds first. Each round says it again.
    #[test]
    fn the_capacity_is_the_room_and_the_places_left() {
        let rt = Context::new();
        // (64 pages of 16 tokens: a sequence holds 1,024 tokens at most; said as the server sets the scheduler to work, before its first round)
        let mut s = Sched::new(Fake::new(64, 32), 4);
        s.set_context(rt.clone());
        let c = &rt.figures.capacity;
        assert_eq!(c.users.load(Relaxed), 4);
        // (empty: a sequence of 1,024 tokens takes the 64 pages; one of the scheduler's 4 places for each)
        assert_eq!(c.lengths(), [(1024, 1)]);
        assert_eq!(s.room_for(100), 4, "the places bound it");
        assert_eq!(s.room_for(16 * 20), 3, "64 pages over 20 a sequence");
        // (a sequence of 100 prompt tokens running, its first chunk run: its pages are not had, and its place)
        let rx = add(&mut s, prompt(5, 100), 40).0;
        s.tick().unwrap();
        let held = s.pager.pages() - s.pager.available();
        assert!(held > 0, "{held}");
        assert_eq!(s.room_for(64), ((64 - held) / 4).min(3));
        assert_eq!(c.lengths(), [(1024, s.room_for(1024) as u64)]);
        assert_eq!(s.room_for(1024), 0, "a whole sequence's pages are not free beside one");
        let status = crate::monitor::json("m", 1024, false, &rt);
        let v: serde_json::Value = serde_json::from_str(&status).unwrap_or_else(|e| panic!("{e}: {status}"));
        assert_eq!(
            (v["capacity"]["sequences_most"].as_u64(), v["capacity"]["running"].as_u64(), v["capacity"]["by_length"][0]["tokens"].as_u64()),
            (Some(4), Some(1), Some(1024)),
            "{status}"
        );
        run(&mut s);
        collect(&rx);
        assert_eq!(c.lengths(), [(1024, 1)], "all given back");
        // (the profile fitted from the run's own steps: a step's terms, and a step's time for one row and for the most rows at the length above)
        let status = crate::monitor::json("m", 1024, false, &rt);
        let v: serde_json::Value = serde_json::from_str(&status).unwrap();
        let p = &v["capacity"]["profile"];
        assert!(p["decode_steps"].as_f64().unwrap() >= 8.0 && p["decode_step_ms"]["base"].as_f64().is_some(), "{status}");
        assert_eq!(
            p["decode"].as_array().unwrap().iter().map(|d| (d["rows"].as_u64(), d["context"].as_u64())).collect::<Vec<_>>(),
            [(Some(1), Some(1024)), (Some(4), Some(1024))],
            "{status}"
        );
    }

    /// The tokens a request got and how its sequence ended.
    pub fn collect(rx: &Receiver<Ev>) -> (Vec<u32>, Finish) {
        let mut out = Vec::new();
        loop {
            match rx.recv().expect("the sequence ends") {
                Ev::Token(t) => out.push(t),
                Ev::Lp(_) | Ev::Progress(_) => {}
                Ev::End(f) => return (out, f.expect("no error")),
            }
        }
    }

    pub fn run<B: ModelStep>(s: &mut Sched<B>) {
        let mut guard = 0;
        while !s.idle() {
            s.tick().unwrap();
            guard += 1;
            assert!(guard < 100_000, "the scheduler does not finish");
        }
    }

    fn prompt(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| 1 + (seed * 7919 + i * 104_729) % 4000).collect()
    }

    /// #573: a reply that asks for progress has an event after each chunk of its prompt, rising to the prompt's length before its first token; the tokens found in
    /// the cache count as done at once (an event as the sequence is let in, before any pass of its own); a reply that does not ask has none, and the same tokens.
    #[test]
    fn a_long_prompt_says_how_far_it_is_read() {
        let p = prompt(3, 100);
        let mut s = Sched::new(Fake::new(64, 32), 4);
        let mut ask = |progress: bool| -> (Vec<Progress>, Vec<u32>) {
            let (tx, rx) = channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: Reply { progress, ..reply(5) },
                out: tx,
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
            run(&mut s);
            let (mut told, mut toks) = (Vec::new(), Vec::new());
            loop {
                match rx.recv().expect("the sequence ends") {
                    Ev::Progress(x) => {
                        assert!(toks.is_empty(), "progress after a token: {x:?}");
                        told.push(x);
                    }
                    Ev::Token(t) => toks.push(t),
                    Ev::Lp(_) => {}
                    Ev::End(f) => {
                        f.expect("no error");
                        return (told, toks);
                    }
                }
            }
        };
        // the first: nothing in the cache, a chunk of 32 tokens a pass
        let (told, toks) = ask(true);
        assert_eq!(told.iter().map(|x| (x.done, x.total, x.cached)).collect::<Vec<_>>(), [(32, 100, 0), (64, 100, 0), (96, 100, 0), (100, 100, 0)]);
        assert_eq!(toks, reference(&p, 5));
        // the same prompt again: its full pages are in the cache, told at once, then the rest
        let (told, again) = ask(true);
        assert_eq!(told.iter().map(|x| (x.done, x.total, x.cached)).collect::<Vec<_>>(), [(96, 100, 96), (100, 100, 96)]);
        assert_eq!(again, toks);
        // not asked: none
        let (told, plain) = ask(false);
        assert_eq!((told, plain), (Vec::new(), toks));
    }

    /// Prompts run several to a pass give every sequence the tokens it has alone, whatever the mix of lengths, a shared start, sampling from the logits' rows, and a pool too small for all of them.
    #[test]
    fn prompts_run_together_give_the_tokens_they_give_alone() {
        for (pages, chunk, batch) in [(64, 32, 8), (64, 200, 8), (64, 200, 3), (14, 64, 8)] {
            let mut be = Fake::new(pages, chunk);
            be.batch = batch;
            be.gpu_top = batch == 3;
            let mut s = Sched::new(be, 8);
            let mut prompts: Vec<Vec<u32>> = (0..8).map(|k| prompt(k, 3 + 11 * k as usize)).collect();
            prompts.push(prompts[3].clone()); // (one that begins as an earlier one does: its pages are found)
            prompts.push(prompt(50, 90)); // (longer than a chunk where the chunk is 32)
            let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 20).0).collect();
            run(&mut s);
            for (p, rx) in prompts.iter().zip(&rxs) {
                let (got, f) = collect(rx);
                assert_eq!(got, reference(p, 20), "{pages} pages, chunk {chunk}, {batch} to a pass");
                assert_eq!(f, Finish::Length);
            }
            assert!(s.be.batches > 0, "no pass took more than one prompt ({pages} pages, chunk {chunk}, {batch} to a pass)");
        }
    }

    /// #138: a draw and its log-probabilities from what the GPU makes, never the whole row (the fake counts its reads): a top-k draw from the candidates, a top-p with no top-k
    /// from the candidates and the row's total, and where a cut or the draw lies past the candidates (the row's 2,046 equal logits: a flat top-p, a min-p, a top-k of 200, a draw over
    /// all of it, penalties with a top-p) from the weights and tokens of ranges of the row; log-probabilities from the candidates and the row's log-sum-exp: the same as the whole row
    /// gives them; where the backend has no candidates the row is read.
    #[test]
    fn draws_and_log_probabilities_read_no_row_where_the_gpu_makes_them() {
        let asks = [
            Reply { logprobs: Some(3), ..reply(6) },
            Reply { params: Params { temperature: 0.7, top_k: 5, seed: 3, ..Params::default() }, logprobs: Some(2), ..reply(6) },
            Reply { params: Params { temperature: 0.9, top_p: 0.9, seed: 5, ..Params::default() }, ..reply(6) },
            // (over all of the row: temperature alone, and a top-k past the candidates; hot enough that the draws land in the bucket of the row's 2,046 equal logits)
            Reply { params: Params { temperature: 8.0, seed: 9, ..Params::default() }, ..reply(8) },
            Reply { params: Params { temperature: 6.0, top_k: 100, seed: 13, ..Params::default() }, ..reply(8) },
            Reply { params: Params { temperature: 4.0, top_p: 0.999, seed: 21, ..Params::default() }, ..reply(8) },
            Reply { params: Params { temperature: 6.0, min_p: 0.01, seed: 23, ..Params::default() }, ..reply(8) },
            Reply { params: Params { temperature: 6.0, top_k: 200, top_p: 0.9, seed: 25, ..Params::default() }, ..reply(8) },
            Reply {
                params: Params { temperature: 5.0, top_p: 0.97, repetition_penalty: 1.2, presence_penalty: 0.3, seed: 27, ..Params::default() },
                logprobs: Some(3),
                ..reply(8)
            },
        ];
        let run_with = |gpu_top: bool| {
            let mut be = Fake::new(64, 32);
            be.gpu_top = gpu_top;
            let mut s = Sched::new(be, 9);
            let rx: Vec<_> = asks.iter().enumerate().map(|(k, r)| add_reply(&mut s, prompt(k as u32 + 1, 9), r.clone())).collect();
            run(&mut s);
            let queries = s.be.queries;
            let got: Vec<(Vec<u32>, Vec<(u32, f64, Vec<(u32, f64)>)>)> = rx
                .iter()
                .map(|r| {
                    let (mut toks, mut lps) = (Vec::new(), Vec::new());
                    loop {
                        match r.recv().unwrap() {
                            Ev::Token(t) => toks.push(t),
                            Ev::Lp(l) => lps.push((l.token, l.logprob, l.top)),
                            Ev::Progress(_) => {}
                            Ev::End(_) => return (toks, lps),
                        }
                    }
                })
                .collect();
            (got, s.be.logit_reads, queries)
        };
        let ((on, reads_on, queries), (off, reads_off, _)) = (run_with(true), run_with(false));
        assert_eq!(reads_on, 0, "a row read where the GPU's view holds the draw");
        assert!(queries > 0, "no draw asked past the candidates");
        assert!(reads_off > 0);
        for ((a, la), (b, lb)) in on.iter().zip(&off) {
            assert_eq!(a, b, "the tokens drawn");
            assert_eq!(la.len(), lb.len());
            for (x, y) in la.iter().zip(lb) {
                assert_eq!((x.0, x.2.iter().map(|t| t.0).collect::<Vec<_>>()), (y.0, y.2.iter().map(|t| t.0).collect::<Vec<_>>()));
                assert!((x.1 - y.1).abs() < 1e-9 && x.2.iter().zip(&y.2).all(|(p, q)| (p.1 - q.1).abs() < 1e-9), "{x:?} {y:?}");
            }
        }
        assert!(on[0].1.len() == 6 && on[1].1.len() == 6 && on[2].1.is_empty() && on[8].1.len() == 8);
        // (the hot draws reached the row's low tokens past its 64 candidates: equal logits in the order of their tokens, two hot ones among the first)
        for r in [3, 4, 5, 6, 7, 8] {
            assert!(on[r].0.iter().any(|&t| t > 70), "request {r}: {:?}", on[r].0);
        }
    }

    /// A round that is one step (`ModelStep::one_step`): every sequence gives the tokens it gives alone, whatever the mix of lengths, a shared start, sampling from the logits' rows and a pool
    /// too small for all of them; some step held both rows that decode and a prompt's chunk, none held more than a chunk's tokens, and none more prompt tokens beside rows than the budget.
    #[test]
    fn a_round_of_one_step_gives_the_tokens_each_sequence_gives_alone() {
        for (pages, chunk, batch, beside) in [(64, 32, 8, None), (64, 200, 8, Some(24)), (64, 200, 3, Some(1)), (14, 64, 8, None)] {
            let mut be = Fake::new(pages, chunk);
            (be.one_step, be.batch, be.beside) = (true, batch, beside);
            be.gpu_top = batch == 3;
            let mut s = Sched::new(be, 8);
            let mut prompts: Vec<Vec<u32>> = (0..8).map(|k| prompt(k, 3 + 11 * k as usize)).collect();
            prompts.push(prompts[3].clone());
            prompts.push(prompt(50, 90));
            let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 20).0).collect();
            run(&mut s);
            for (p, rx) in prompts.iter().zip(&rxs) {
                assert_eq!(collect(rx), (reference(p, 20), Finish::Length), "{pages} pages, chunk {chunk}, {batch} to a pass, {beside:?} beside");
            }
            let st = &s.be.stepped;
            assert!(st.iter().any(|&(r, t)| r > 0 && t > 0), "no step held rows and a prompt's chunk ({pages} pages, chunk {chunk})");
            assert!(st.iter().all(|&(r, t)| r + t <= chunk && r + t > 0));
            if let Some(b) = beside {
                assert!(st.iter().all(|&(r, t)| r == 0 || t <= b), "more than {b} prompt tokens beside rows: {st:?}");
            }
        }
    }

    /// The same on a slot step, the description executor's kind of cache: every reply as alone, no two parts of a step in one slot, every slot empty at the end.
    #[test]
    fn a_round_of_one_step_on_slots_gives_the_tokens_each_sequence_gives_alone() {
        for (slots, users, batch, chunk, beside) in
            [(1, 4, 1, 16, None), (3, 4, 3, 16, Some(5)), (4, 8, 4, 64, None), (8, 8, 8, 7, Some(2)), (24, 64, 24, 512, Some(64))]
        {
            let mut f = SlotFake::new(slots, 256, chunk);
            (f.one_step, f.batch, f.beside) = (true, batch, beside);
            let mut s = Sched::new(f, users);
            let reqs: Vec<(Vec<u32>, usize)> = (0..slots.max(9) + 3).map(|k| (prompt(k as u32 + 1, 3 + 11 * (k % 9)), 5 + 3 * (k % 9))).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rx) {
                assert_eq!(collect(rx), (reference(p, *n), Finish::Length), "slots {slots}, batch {batch}, chunk {chunk}, {beside:?} beside");
            }
            assert!(s.be.most <= slots && s.be.rooms.iter().all(Vec::is_empty) && s.be.emptied == reqs.len());
            assert_eq!(s.available(), slots);
            let st = &s.be.stepped;
            if slots > 1 {
                assert!(st.iter().any(|&(r, t)| r > 0 && t > 0), "no step held rows and a prompt's chunk (slots {slots}, chunk {chunk})");
            }
            if let Some(b) = beside {
                assert!(st.iter().all(|&(r, t)| r == 0 || t <= b), "more than {b} prompt tokens beside rows: {st:?}");
            }
        }
    }

    /// A request with its own reply's asks.
    /// #570: a sequence's thinking followed token by token. With no budget nothing is put in the reply and the thinking is counted, its marks with it. With a
    /// budget, the closing mark's tokens stand for the samples once that many tokens of thinking are written, a token a step: the whole mark, or what the model
    /// had not yet written of it; a thinking that closes by itself within the budget is left as it is. A budget of 0 closes a thinking the moment it is open,
    /// whether the prompt left it open or the model opens it.
    #[test]
    fn the_thinking_is_followed_token_by_token() {
        let spec =
            |inside, budget| Thinking { open: vec![7], close: vec![8, 9], inside, budget, count: Arc::default(), message: Vec::new(), after: Vec::new() };
        // what the reply holds where the model would say `model`: each token, or the mark's where it is put
        let says = |spec: Thinking, model: &[u32]| {
            let mut t = Think::new(&spec);
            let said: Vec<u32> = model
                .iter()
                .map(|&m| {
                    let tok = t.force().unwrap_or(m);
                    t.saw(tok);
                    tok
                })
                .collect();
            (said, spec.count.load(Relaxed))
        };
        assert_eq!(
            says(spec(false, None), &[1, 7, 2, 3, 8, 9, 4, 7, 5]),
            (vec![1, 7, 2, 3, 8, 9, 4, 7, 5], 5),
            "counted: the mark, two tokens, the closing mark's two"
        );
        assert_eq!(says(spec(true, Some(3)), &[1, 2, 3, 4, 5, 6, 7]), (vec![1, 2, 3, 8, 9, 6, 7], 5), "three tokens of thinking, then the mark");
        assert_eq!(says(spec(true, Some(3)), &[1, 2, 8, 4, 5]), (vec![1, 2, 8, 9, 5], 4), "the model had begun the mark: its rest alone");
        assert_eq!(says(spec(true, Some(3)), &[1, 8, 9, 2, 3, 4, 5]), (vec![1, 8, 9, 2, 3, 4, 5], 3), "closed by itself within the budget");
        assert_eq!(says(spec(false, Some(2)), &[1, 7, 2, 3, 4, 5, 6]), (vec![1, 7, 2, 3, 8, 9, 6], 5), "the model opens its thinking itself");
        assert_eq!(says(spec(true, Some(0)), &[1, 2, 3]), (vec![8, 9, 3], 2), "no thinking: closed at once");
        assert_eq!(says(spec(false, Some(0)), &[7, 1, 2, 3]), (vec![7, 8, 9, 3], 3), "no thinking: closed as soon as it is opened");
        assert_eq!(says(spec(false, Some(3)), &[1, 2, 3, 4, 5]), (vec![1, 2, 3, 4, 5], 0), "a reply with no thinking");
        // (#568: what a family writes between its thinking and an answer held to a grammar is put after the mark, however the thinking closed, and is not counted)
        let then = |inside, budget| Thinking { after: vec![20, 21], ..spec(inside, budget) };
        assert_eq!(says(then(true, None), &[1, 2, 8, 9, 3, 4, 5, 6]), (vec![1, 2, 8, 9, 20, 21, 5, 6], 4), "closed by itself: the family's words follow");
        assert_eq!(says(then(true, Some(1)), &[1, 2, 3, 4, 5, 6, 7]), (vec![1, 8, 9, 20, 21, 6, 7], 3), "closed by the budget: the same");
        assert_eq!(says(then(false, None), &[1, 2, 3]), (vec![1, 2, 3], 0), "no thinking, nothing put");
    }

    /// #570: through the scheduler, on a model that thinks for six tokens and answers once its thinking is closed. With a budget of three the reply is three
    /// tokens of thinking, the closing mark and the answer, well formed and ended by the model: the thinking is never longer than the budget and the mark. With
    /// no budget, or with one the thinking is within, the reply is that of a request that says nothing of its thinking, token for token. Log-probabilities come
    /// with every token, the mark's too; the count for the usage is the thinking's with its marks; and a request with no budget that runs beside one with a
    /// budget is not touched.
    #[test]
    fn a_thinking_past_its_budget_is_closed_and_the_answer_follows() {
        let model = || {
            let mut f = Fake::new(64, 32);
            f.script = Some(vec![7, 11, 12, 13, 14, 15, 16, 8, 9, 99, 99, 99]);
            f.answer = Some((9, vec![60, 61]));
            f
        };
        let thinking =
            |budget| Thinking { open: vec![7], close: vec![8, 9], inside: false, budget, count: Arc::default(), message: Vec::new(), after: Vec::new() };
        let with = |t: Option<Thinking>, logprobs| Reply { params: Params { thinking: t, ..Params::default() }, logprobs, ..reply(40) };
        let (own, bounded) = (vec![7, 11, 12, 13, 14, 15, 16, 8, 9, 60, 61], vec![7, 11, 12, 13, 8, 9, 60, 61]);
        // no word of the thinking, the thinking followed with no budget, and budgets it is within: the model's own reply
        for t in [None, Some(thinking(None)), Some(thinking(Some(6))), Some(thinking(Some(50)))] {
            let count = t.as_ref().map(|t| t.count.clone());
            let mut s = Sched::new(model(), 2);
            let rx = add_reply(&mut s, vec![100, 101], with(t, None));
            run(&mut s);
            assert_eq!(collect(&rx), (own.clone(), Finish::Stop));
            assert_eq!(count.map_or(9, |c| c.load(Relaxed)), 9, "the mark, six tokens, the closing mark's two");
        }
        // a budget of three, and of none at all
        for (budget, want, counted) in [(3, bounded.clone(), 6), (0, vec![7, 8, 9, 60, 61], 3), (1, vec![7, 11, 8, 9, 60, 61], 4)] {
            let t = thinking(Some(budget));
            let count = t.count.clone();
            let mut s = Sched::new(model(), 2);
            let rx = add_reply(&mut s, vec![100, 101], with(Some(t), None));
            run(&mut s);
            assert_eq!((collect(&rx), count.load(Relaxed)), ((want, Finish::Stop), counted), "a budget of {budget}");
        }
        // the operator's message before the closing mark (llama.cpp's --reasoning-budget-message), counted as the thinking's
        let t = Thinking { message: vec![40, 41], ..thinking(Some(3)) };
        let count = t.count.clone();
        let mut s = Sched::new(model(), 2);
        let rx = add_reply(&mut s, vec![100, 101], with(Some(t), None));
        run(&mut s);
        assert_eq!((collect(&rx), count.load(Relaxed)), ((vec![7, 11, 12, 13, 40, 41, 8, 9, 60, 61], Finish::Stop), 8));
        // the prompt ends inside the thinking (the template opened it), and the reply's length is reached while the mark is put: it ends there
        let mut f = model();
        f.script = Some(vec![11, 12, 13, 14, 15, 16, 8, 9, 99]);
        let mut s = Sched::new(f, 2);
        let rx = add_reply(&mut s, vec![100, 7], with(Some(Thinking { inside: true, ..thinking(Some(2)) }), None));
        let cut = add_reply(&mut s, vec![100, 7], Reply { max_new: 3, ..with(Some(Thinking { inside: true, ..thinking(Some(2)) }), None) });
        run(&mut s);
        assert_eq!((collect(&rx), collect(&cut)), ((vec![11, 12, 8, 9, 60, 61], Finish::Stop), (vec![11, 12, 8], Finish::Length)));
        // log-probabilities: one with every token of the reply, the mark's two among them, and the end token's
        let mut s = Sched::new(model(), 2);
        let (tx, rx) = channel();
        s.submit(Submit {
            prompt: vec![100, 101],
            reply: with(Some(thinking(Some(3))), Some(1)),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        run(&mut s);
        let (mut tokens, mut lps) = (Vec::new(), Vec::new());
        while let Ok(ev) = rx.recv() {
            match ev {
                Ev::Token(t) => tokens.push(t),
                Ev::Lp(lp) => lps.push(lp.token),
                Ev::Progress(_) => {}
                Ev::End(_) => break,
            }
        }
        assert_eq!((tokens, lps), (bounded.clone(), bounded.iter().copied().chain([0]).collect::<Vec<u32>>()));
        // beside a request with no budget: each as alone
        let mut s = Sched::new(model(), 2);
        let a = add_reply(&mut s, vec![100, 101], with(Some(thinking(Some(3))), None));
        let b = add_reply(&mut s, vec![102, 103], with(None, None));
        run(&mut s);
        assert_eq!((collect(&a).0, collect(&b).0), (bounded, own));
    }

    fn add_reply<B: ModelStep>(s: &mut Sched<B>, prompt: Vec<u32>, reply: Reply) -> Receiver<Ev> {
        let (tx, rx) = channel();
        s.submit(Submit {
            prompt,
            reply,
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        rx
    }

    /// A slot fake whose round is one step and whose steps are launched before the step before them is read (`overlaps`).
    fn launching(slots: usize, chunk: usize, beside: Option<usize>) -> SlotFake {
        let mut f = SlotFake::new(slots, 256, chunk);
        (f.one_step, f.batch, f.beside, f.overlap) = (true, slots, beside, true);
        f
    }

    /// #138, a step's launch and its finish (docs/design/runtime.md section 5, "Launch and finish"): where the step overlaps, each round's step is launched before the step before it
    /// lands, its rows reading the tokens that step chose on the GPU (the fake: from the head rows of its last launch). Every reply is the one it gives alone, whatever comes in and
    /// when; no step's rows are read after a later launch (the fake panics); every slot is empty at the end. With `overlapping(false)` no step is launched before the one before lands.
    #[test]
    fn a_step_launched_before_the_one_before_lands_gives_the_replies_alone() {
        for (slots, chunk, beside, on) in [(1, 16, None, true), (3, 16, Some(5), true), (8, 7, Some(2), true), (4, 64, None, true), (4, 64, None, false)] {
            let mut s = Sched::new(launching(slots, chunk, beside), slots).overlapping(on);
            let reqs: Vec<(Vec<u32>, usize)> = (0..slots + 6).map(|k| (prompt(k as u32 + 1, 3 + 11 * (k % 9)), 1 + 3 * (k % 9))).collect();
            // (half the requests at once, the rest one a round while those run)
            let half = reqs.len() / 2;
            let mut rx: Vec<_> = reqs[..half].iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            for (p, n) in &reqs[half..] {
                s.tick().unwrap();
                rx.push(add(&mut s, p.clone(), *n).0);
            }
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rx) {
                assert_eq!(collect(rx), (reference(p, *n), Finish::Length), "slots {slots}, chunk {chunk}, {beside:?} beside, overlap {on}");
            }
            assert!(s.be.rooms.iter().all(Vec::is_empty) && s.be.emptied == reqs.len() && s.be.out.is_empty() && s.idle());
            assert_eq!(s.be.ahead > 0, on, "steps launched ahead: {} (slots {slots}, overlap {on})", s.be.ahead);
            // (a sequence whose last token by its length is in flight has no row in the next step: no room holds a token past its reply)
            assert_eq!(s.be.ran, reqs.iter().map(|(p, _)| p.len()).sum::<usize>());
        }
    }

    /// A sequence that ends where a launched step chose its end (a stop token) has had its row in the next step run too: that row's output is not taken, and the reply is the
    /// one it gives alone, ended by the stop. A sequence that draws from its logits (not its largest) has its step land before the next is launched: its rows are read on the
    /// host; the replies are those of the same requests with no step launched ahead.
    #[test]
    fn a_stop_or_a_draw_in_a_launched_step() {
        let greedy = |n: usize, stop: Vec<u32>| Reply { stop_ids: stop, ..reply(n) };
        let mut s = Sched::new(launching(4, 32, None), 4).overlapping(true);
        let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 3, 9 + 5 * k as usize)).collect();
        let full: Vec<Vec<u32>> = ps.iter().map(|p| reference(p, 30)).collect();
        // (each stops at its reply's 6th + k token, where that token first comes)
        let stops: Vec<u32> = full.iter().enumerate().map(|(k, r)| r[5 + k]).collect();
        let rx: Vec<_> = ps.iter().zip(&stops).map(|(p, &t)| add_reply(&mut s, p.clone(), greedy(30, vec![t]))).collect();
        run(&mut s);
        for ((r, &t), rx) in full.iter().zip(&stops).zip(&rx) {
            let upto = r.iter().position(|&x| x == t).expect("the stop is in the reply");
            assert_eq!(collect(rx), (r[..upto].to_vec(), Finish::Stop));
        }
        assert!(s.be.ahead > 0 && s.be.rooms.iter().all(Vec::is_empty));
        // drawn: the same with and without launching ahead, and nothing launched ahead while a draw's step was out
        let drawn = |on: bool| {
            let mut s = Sched::new(launching(4, 32, None), 4).overlapping(on);
            let sampled = Reply { params: Params { temperature: 0.9, seed: 7, ..Params::default() }, ..reply(12) };
            let rx: Vec<_> = ps.iter().map(|p| add_reply(&mut s, p.clone(), sampled.clone())).collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), s.be.ahead)
        };
        let (on, ahead) = drawn(true);
        assert_eq!((on, ahead), (drawn(false).0, 0));
    }

    /// A step that draws its rows' tokens itself (`ModelStep::draws_rows`) is launched ahead with replies that draw in it, beside greedy ones: every reply is the one it is with
    /// each step landed first and drawn on the host, seed for seed, through stops, prompts that come in between and sequences sent back for room. A reply whose draw is not
    /// the step's to make (a penalty, log-probabilities) has the steps it is in land first, and its neighbours' draws are the same then too.
    #[test]
    fn steps_that_draw_are_launched_ahead() {
        let ps: Vec<Vec<u32>> = (0..7).map(|k| prompt(k + 3, 9 + 5 * k as usize)).collect();
        let with = |k: usize, other: Option<usize>| {
            let base = Params { seed: 40 + k as u64, ..Params::default() };
            let mut r = reply(24 + k);
            r.params = match k {
                0 => base,
                1 => Params { temperature: 1.0, ..base },
                2 => Params { temperature: 6.0, top_p: 0.95, ..base },
                3 => Params { temperature: 8.0, top_k: 200, ..base },
                4 => Params { temperature: 9.0, min_p: 0.05, ..base },
                _ => Params { temperature: 7.0, ..base },
            };
            match other {
                Some(0) if k == 6 => r.params.repetition_penalty = 1.2,
                Some(1) if k == 6 => r.logprobs = Some(2),
                _ => {}
            }
            r
        };
        let served = |own: bool, other: Option<usize>, tight: bool| {
            let mut f = launching(4, 32, Some(5));
            f.own_draws = own;
            if tight {
                f.budget = Some(130);
            }
            let mut s = Sched::new(f, 4).overlapping(own);
            let mut rx = Vec::new();
            for (k, p) in ps.iter().enumerate() {
                rx.push(add_reply(&mut s, p.clone(), with(k, other)));
                s.tick().unwrap();
            }
            run(&mut s);
            assert!(s.be.rooms.iter().all(Vec::is_empty) && s.idle());
            (rx.iter().map(collect).collect::<Vec<_>>(), s.be.ahead, s.be.made_draws, s.stats.preempted)
        };
        for tight in [false, true] {
            for other in [None, Some(0), Some(1)] {
                let (host, step) = (served(false, other, tight), served(true, other, tight));
                assert_eq!(host.0, step.0, "{other:?}, tight {tight}");
                assert_eq!((host.1, host.2), (0, 0));
                assert!(!tight || (host.3 > 0 && step.3 > 0), "the rooms were enough");
                assert!(step.1 > 20 && step.2 > 50, "{other:?}, tight {tight}: {} launched ahead, {} drawn by the step", step.1, step.2);
            }
        }
    }

    /// A recording scheduler keeps every token chosen with its sample's logit, by sequence (`chosen`, a check's comparison of two runs), launched ahead or not; `cold` lands the
    /// step in flight before the step's expert cache is made cold.
    #[test]
    fn a_recording_keeps_each_chosen_token_with_its_logit() {
        for ahead in [false, true] {
            let mut s = Sched::new(launching(3, 16, None), 3).overlapping(ahead).recording(true);
            let reqs: Vec<(Vec<u32>, usize)> = (0..3).map(|k| (prompt(k + 1, 9 + 7 * k as usize), 6)).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            s.cold().unwrap();
            assert!(s.flight.is_none());
            let chosen = s.chosen.as_ref().unwrap();
            for (k, rx) in rx.iter().enumerate() {
                let mine: Vec<u32> = chosen.iter().filter(|c| c.0 == k as u64 + 1).map(|c| c.1).collect();
                assert_eq!(mine, collect(rx).0, "sequence {k}, ahead {ahead}");
            }
        }
    }

    /// A sequence left alone that is guessed in rounds of its own has tokens without logits: a recording says how many (`chosen_apart`), and with those it keeps (`chosen`) they are the whole
    /// reply. One that never ran alone has none.
    #[test]
    fn a_recording_counts_the_tokens_of_a_round_of_its_own() {
        let mut f = SlotFake::new(2, 256, 16);
        (f.drafts, f.one_step, f.batch) = (3, true, 2);
        let mut s = Sched::new(f, 2).recording(true);
        let reqs = [(prompt(5, 9), 40usize), (prompt(6, 9), 10)];
        let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
        run(&mut s);
        for (id, ((p, n), rx)) in (1u64..).zip(reqs.iter().zip(&rx)) {
            assert_eq!(collect(rx), (reference(p, *n), Finish::Length));
            let (kept, apart) = (s.chosen.iter().flatten().filter(|c| c.0 == id).count(), s.chosen_apart.get(&id).copied().unwrap_or(0));
            assert_eq!((kept + apart, apart > 0, kept > 0), (*n, id == 1, true), "sequence {id}: {kept} with a logit, {apart} without");
        }
    }

    /// A scheduler recording rows keeps, beside every token chosen, the row of logits it was chosen from, by sequence (`rows`: a check's comparison at a bound), and lands
    /// each step before it launches the next, asked to launch ahead or not (the fake step refuses a row read after a later step was launched over it).
    #[test]
    fn a_recording_of_rows_keeps_each_tokens_row_and_launches_nothing_ahead() {
        for ahead in [false, true] {
            let mut s = Sched::new(launching(3, 16, None), 3).recording(true).recording_rows(true).overlapping(ahead);
            let reqs: Vec<(Vec<u32>, usize)> = (0..3).map(|k| (prompt(k + 1, 9 + 7 * k as usize), 6)).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            assert!(!s.overlap && s.be.ahead == 0, "ahead {ahead}");
            let rows = s.rows.as_ref().unwrap();
            for (k, rx) in rx.iter().enumerate() {
                let mine = rows.iter().filter(|r| r.0 == k as u64 + 1).count();
                assert_eq!(mine, collect(rx).0.len(), "sequence {k}, ahead {ahead}");
            }
        }
    }

    /// A step that asks to be quiet (`ModelStep::quiet`: an expert cache's end of a step owed) has the step in flight land before the next is launched: the same replies, none
    /// launched ahead.
    #[test]
    fn a_quiet_step_lands_before_the_next_is_launched() {
        let mut f = launching(3, 16, None);
        f.quiet = true;
        let mut s = Sched::new(f, 3).overlapping(true);
        let reqs: Vec<(Vec<u32>, usize)> = (0..5).map(|k| (prompt(k + 1, 9 + 7 * k as usize), 12)).collect();
        let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
        run(&mut s);
        for ((p, n), rx) in reqs.iter().zip(&rx) {
            assert_eq!(collect(rx), (reference(p, *n), Finish::Length));
        }
        assert_eq!(s.be.ahead, 0);
    }

    /// A conversation's next turn goes on in the slot its last turn finished in where steps are launched ahead too, with the same replies and the same tokens found; and a
    /// scheduler that fails while a step is out gives that step up (`abandon`), every request ending with the error and every slot empty.
    #[test]
    fn launched_steps_keep_a_conversation_and_are_given_up_on_a_failure() {
        let mut runs = Vec::new();
        for on in [false, true] {
            let mut f = launching(2, 16, None);
            (f.window, f.keeps) = (512, true);
            let mut s = Sched::new(f, 2).overlapping(on);
            let p1 = prompt(1, 40);
            let r1 = turn(&mut s, &p1, 8);
            let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
            let r2 = turn(&mut s, &p2, 8);
            assert_eq!((r1, r2), (reference(&p1, 8), reference(&p2, 8)));
            runs.push((s.be.resumed.clone(), s.stats.hit, s.be.ahead > 0));
        }
        assert_eq!((runs[0].0.clone(), runs[0].1), (runs[1].0.clone(), runs[1].1));
        assert_eq!((runs[0].2, runs[1].2), (false, true));
        let mut s = Sched::new(launching(3, 16, None), 3).overlapping(true);
        let rx: Vec<_> = (0..3).map(|k| add(&mut s, prompt(k + 1, 20), 50).0).collect();
        for _ in 0..6 {
            s.tick().unwrap();
        }
        assert!(s.flight.is_some());
        s.fail(&crate::ffi::Error("a made-up failure".into()));
        assert!(s.idle() && s.be.abandoned == 1 && s.be.out.is_empty());
        for rx in &rx {
            while !matches!(rx.recv().expect("an end"), Ev::End(Err(_))) {}
        }
    }

    /// #138: the models that ran one request at a time through a loop of their own are the scheduler's steps of one slot. A drafted model's decode
    /// step is a drafting round (`ModelStep::draft`), its tokens each sent and added as a step's would be; a request that asks for log-probabilities or a least length has plain
    /// steps (a round reads no row's whole logits); a request that draws gives the round its sampler. Every reply is the one it gives alone, ended by its length or a stop.
    #[test]
    fn a_drafted_model_is_a_step_of_one_slot_whose_decode_is_a_round() {
        let mut f = SlotFake::new(1, 256, 16);
        f.drafts = 3;
        let mut s = Sched::new(f, 4);
        assert_eq!(s.users(), 1);
        let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 11, 7 + 9 * k as usize)).collect();
        let full = reference(&ps[1], 30);
        let rx = [
            add(&mut s, ps[0].clone(), 25).0,
            add_reply(&mut s, ps[1].clone(), Reply { stop_ids: vec![full[13]], ..reply(30) }),
            add_reply(&mut s, ps[2].clone(), Reply { logprobs: Some(0), ..reply(9) }),
            add_reply(&mut s, ps[3].clone(), Reply { params: Params { temperature: 0.5, top_k: 1, ..Params::default() }, ..reply(11) }),
        ];
        run(&mut s);
        assert_eq!(collect(&rx[0]), (reference(&ps[0], 25), Finish::Length));
        let stop = full.iter().position(|&t| t == full[13]).expect("the stop");
        assert_eq!(collect(&rx[1]), (full[..stop].to_vec(), Finish::Stop));
        assert_eq!(collect(&rx[2]), (reference(&ps[2], 9), Finish::Length));
        assert_eq!(collect(&rx[3]), (reference(&ps[3], 11), Finish::Length));
        // (the plain steps are the log-probabilities' request's alone: 8 tokens after its first; the rounds gave the others' tokens, more than one a round)
        assert_eq!(s.be.steps.len(), 8);
        assert!(s.be.rounds > 0 && s.be.rounds < 24 + stop + 10, "{} rounds", s.be.rounds);
        assert!(s.be.drawn_rounds > 0 && s.be.rooms[0].is_empty() && s.be.emptied == 4);
    }

    /// #145: where a round is one step of the rows that decode and the prompts (`one_step`), a sequence that decodes alone has its decode steps drafted
    /// (`ModelStep::draft`: prompt lookup on the executor), its reply its own; sequences that decode together step plainly, their replies their own; a request
    /// that turns drafting off (`Params::no_draft`) steps plainly when alone too.
    #[test]
    fn a_sequence_that_decodes_alone_in_one_step_rounds_is_drafted_unless_its_request_says_no() {
        let mut f = SlotFake::new(4, 256, 16);
        (f.drafts, f.one_step, f.batch) = (3, true, 4);
        let mut s = Sched::new(f, 4);
        let p = prompt(5, 9);
        let rx = add(&mut s, p.clone(), 20).0;
        run(&mut s);
        assert_eq!(collect(&rx), (reference(&p, 20), Finish::Length));
        let alone = s.be.rounds;
        assert!(alone > 0 && alone < 19, "{alone} rounds");
        // (turned off by the request: no round)
        let rx = add_reply(&mut s, p.clone(), Reply { params: Params { no_draft: true, ..Params::default() }, ..reply(20) });
        run(&mut s);
        assert_eq!(collect(&rx), (reference(&p, 20), Finish::Length));
        assert_eq!(s.be.rounds, alone);
        // (four at once: each its own reply; rounds only where one is left decoding)
        let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 21, 5 + 4 * k as usize)).collect();
        let rx: Vec<_> = ps.iter().enumerate().map(|(k, p)| add(&mut s, p.clone(), 6 + 5 * k).0).collect();
        run(&mut s);
        for (k, r) in rx.iter().enumerate() {
            assert_eq!(collect(r), (reference(&ps[k], 6 + 5 * k), Finish::Length), "request {k}");
        }
        assert!(s.be.rounds > alone, "the last sequence left decoding drafts");
    }

    /// #145: a drafted reply alone that ends mid-round: at a stop token a round made (the tokens after it in the round not sent), and aborted between rounds
    /// (what it sent a prefix of its own reply); the next request in the slot is drafted from its own first token and its reply is its own.
    #[test]
    fn a_drafted_reply_alone_stops_or_is_aborted_mid_round_and_the_next_is_its_own() {
        let mut f = SlotFake::new(4, 256, 16);
        (f.drafts, f.one_step, f.batch) = (3, true, 4);
        let mut s = Sched::new(f, 4);
        let p = prompt(7, 11);
        let full = reference(&p, 30);
        let rx = add_reply(&mut s, p.clone(), Reply { stop_ids: vec![full[13]], ..reply(30) });
        run(&mut s);
        let stop = full.iter().position(|&t| t == full[13]).expect("the stop");
        assert_eq!(collect(&rx), (full[..stop].to_vec(), Finish::Stop));
        let rounds = s.be.rounds;
        assert!(rounds > 0, "drafted");
        let (rx, abort) = add(&mut s, p.clone(), 30);
        for _ in 0..6 {
            s.tick().expect("a tick");
        }
        abort.store(true, Relaxed);
        run(&mut s);
        let (got, end) = collect(&rx);
        assert!(end == Finish::Stopped && got.len() < 30 && got[..] == full[..got.len()], "{got:?} {end:?}");
        let q = prompt(9, 6);
        let rx = add(&mut s, q.clone(), 20).0;
        run(&mut s);
        assert_eq!(collect(&rx), (reference(&q, 20), Finish::Length));
        assert!(s.be.rounds > rounds);
    }

    /// A made-up step of `slots` slots whose rows carry drafts, `rides` rows a step (`SlotFake::rides`).
    fn riding(slots: usize, window: usize, chunk: usize, rides: usize) -> SlotFake {
        let mut f = SlotFake::new(slots, window, chunk);
        (f.rides, f.one_step, f.batch) = (rides, true, slots);
        f
    }

    /// The scheduler of `f` for `users`, a row of a step costing next to nothing: every guess with some chance is run.
    fn drafting<B: ModelStep>(f: B, users: usize) -> Sched<B> {
        let mut s = Sched::new(f, users);
        s.pace = crate::draft::Pace::still(|rows| 1.0 + 0.01 * (rows as f32).log2());
        s
    }

    /// Several sequences drafted in the same steps: each one's rows carry its guesses beside the others', every reply is the one the model gives a token a step, some
    /// guesses kept and some not, in fewer steps than tokens. A request that turned drafting off, one that asks for log-probabilities, and one with a least length
    /// ride beside them with no draft; one with a penalty has its own, and every reply is its own.
    #[test]
    fn several_sequences_are_drafted_in_one_pass_and_their_replies_are_their_own() {
        for plain in [false, true] {
            let mut s = drafting(riding(6, 512, 64, 32), 6);
            let ps: Vec<Vec<u32>> = (0..6).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let params = [
                Params::default(),
                Params::default(),
                Params { no_draft: true, ..Params::default() },
                Params::default(),
                Params { presence_penalty: 0.5, ..Params::default() },
                Params { min_tokens: 3, ..Params::default() },
            ];
            let ask = |k: usize| Reply {
                params: Params { temperature: 0.0, no_draft: params[k].no_draft || plain, ..params[k].clone() },
                logprobs: (k == 3).then_some(0),
                ..reply(60)
            };
            let rx: Vec<_> = (0..6).map(|k| add_reply(&mut s, ps[k].clone(), ask(k))).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 60), Finish::Length), "request {k}, plain {plain}");
            }
            let [rounds, drafted, kept] = s.stats.drafts;
            if plain {
                assert_eq!(([rounds, drafted, kept], s.be.carried.iter().sum::<usize>()), ([0; 3], 0));
                continue;
            }
            assert!(rounds > 0 && kept > 0 && kept < drafted, "{rounds} rounds, {kept} of {drafted} kept");
            assert_eq!(drafted, s.be.carried.iter().sum::<usize>() as u64);
            // (three of the six drafted: some steps carry several's guesses)
            assert!(s.be.carried.iter().any(|&c| c > DRAFT_MOST), "{:?}", s.be.carried);
            assert_eq!(s.stats.rows, s.be.steps.iter().sum::<usize>() as u64, "a row that carries drafts is one row of the step's figures");
        }
    }

    /// A release may set a penalty for every reply (its generation_config.json): a text that repeats itself is guessed ahead under one too, alone and with others beside it, and the words are
    /// those with no guesses. A bound on how far a penalty looks back, or a least length, has none.
    #[test]
    fn a_reply_under_penalties_is_guessed_ahead() {
        let penalties = [
            Params { repetition_penalty: 1.1, ..Params::default() },
            Params { presence_penalty: 0.4, frequency_penalty: 0.2, ..Params::default() },
            Params { repetition_penalty: 1.1, temperature: 0.7, seed: 5, ..Params::default() },
        ];
        for users in [1, 3] {
            let served = |plain: bool| {
                let mut s = drafting(riding(users.max(2), 512, 64, 32), users.max(2));
                let ask = |k: usize| Reply { params: Params { no_draft: plain, ..penalties[k].clone() }, ..reply(60) };
                let rx: Vec<_> = (0..users).map(|k| add_reply(&mut s, prompt(k as u32 + 31, 14 + 5 * k), ask(k))).collect();
                run(&mut s);
                (rx.iter().map(collect).collect::<Vec<_>>(), s.stats.drafts)
            };
            let (guessed, plain) = (served(false), served(true));
            assert_eq!(guessed.0, plain.0, "{users} at once");
            assert_eq!(plain.1, [0; 3]);
            assert!(guessed.1[0] > 0 && guessed.1[2] > 0, "{users} at once: {:?} rounds, guesses, kept", guessed.1);
        }
        let mut s = drafting(riding(2, 512, 64, 32), 2);
        let rx =
            add_reply(&mut s, prompt(31, 14), Reply { params: Params { repetition_penalty: 1.1, repeat_last_n: Some(16), ..Params::default() }, ..reply(60) });
        run(&mut s);
        assert!(collect(&rx).0.len() == 60 && s.stats.drafts == [0; 3]);
    }

    /// A draft head that follows every sequence of the steps: it reads each row the model kept, once and in order, a prompt's too and a sequence's that takes no drafts; its guesses ride in the next
    /// step's rows, some kept and some not, every sequence's first before any one's second where the step has room for few; and every reply is the one with none. A sequence alone is drafted the same way.
    #[test]
    fn a_draft_head_follows_every_sequence_and_the_replies_are_their_own() {
        for (users, rides, plain) in [(6, 32, false), (6, 9, false), (6, 32, true), (1, 32, false)] {
            let mut f = riding(users, 512, 64, rides);
            f.head = 2;
            let mut s = Sched::new(f, users);
            s.heads_most(Some(2));
            let ps: Vec<Vec<u32>> = (0..users).map(|k| prompt(k as u32 + 31, 14 + 25 * k)).collect();
            let ask = |k: usize| {
                let penalty = if k == 4 { 0.5 } else { 0.0 };
                let params = Params { temperature: 0.0, no_draft: plain || k == 2, presence_penalty: penalty, ..Params::default() };
                Reply { params, logprobs: (k == 3).then_some(0), ..reply(60 - 7 * k) }
            };
            let rx: Vec<_> = (0..users).map(|k| add_reply(&mut s, ps[k].clone(), ask(k))).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 60 - 7 * k), Finish::Length), "request {k} of {users}, {rides} rows, plain {plain}");
            }
            let [rounds, drafted, kept] = s.stats.drafts;
            // (every row whose next token the reply has)
            let rows: usize = ps.iter().enumerate().map(|(k, p)| p.len() + 59 - 7 * k).sum();
            assert_eq!(s.be.follows.iter().sum::<usize>(), rows);
            assert_eq!(drafted, s.be.carried.iter().sum::<usize>() as u64);
            if plain {
                assert_eq!([rounds, drafted, kept], [0; 3]);
                continue;
            }
            assert!(rounds > 0 && kept > 0 && kept < drafted, "{rounds} rounds, {kept} of {drafted} kept");
        }
    }

    /// A prompt read for its log-probabilities in passes of its own (`score_pass`) is a prompt like any other to a draft head: it reads each row once and in order (the fake holds that), and the
    /// same guesses are kept in the reply and in the conversation's next turn as where nothing was asked of the prompt; at once too, where every second request asks, no request lacks a row.
    #[test]
    fn a_draft_head_reads_the_rows_of_a_prompt_scored_in_its_own_passes() {
        for overlap in [false, true] {
            let served = |asks: bool| {
                let mut f = riding(4, 512, 64, 32);
                (f.head, f.overlap, f.scores) = (2, overlap, true);
                let mut s = Sched::new(f, 4).overlapping(overlap);
                s.heads_most(Some(2));
                let ask = |scored: bool| {
                    let params = Params { temperature: 0.0, prompt_logprobs: scored.then_some(0), ..Params::default() };
                    Reply { params, ..reply(40) }
                };
                // (longer than two chunks, so that the scored passes are several)
                let first = prompt(31, 150);
                let rx = add_reply(&mut s, first.clone(), ask(asks));
                run(&mut s);
                assert_eq!(collect(&rx), (echoed(&first, 40), Finish::Length), "scored {asks}, launched ahead {overlap}");
                let next: Vec<u32> = first.iter().copied().chain(echoed(&first, 40)).chain(prompt(7, 12)).collect();
                let rx = add_reply(&mut s, next.clone(), ask(false));
                run(&mut s);
                assert_eq!(collect(&rx), (echoed(&next, 40), Finish::Length), "the next turn, scored {asks}, launched ahead {overlap}");
                let alone = s.stats.drafts;
                let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 41, 20 + 45 * k as usize)).collect();
                let rx: Vec<_> = ps.iter().enumerate().map(|(k, p)| add_reply(&mut s, p.clone(), ask(asks && k % 2 == 1))).collect();
                run(&mut s);
                for (k, r) in rx.iter().enumerate() {
                    assert_eq!(collect(r), (echoed(&ps[k], 40), Finish::Length), "request {k}, scored {asks}, launched ahead {overlap}");
                }
                assert_eq!((s.stats.follow_lost, s.be.scored.is_empty()), (0, !asks));
                (alone, s.be.follows.iter().sum::<usize>())
            };
            let (plain, scored) = (served(false), served(true));
            assert!(plain.0[2] > 0, "no guess was kept");
            assert_eq!(scored, plain, "launched ahead {overlap}: the guesses and the rows the head read");
        }
    }

    /// Beside a draft head the step draws the tokens of rows with guesses too, each row's the draw after the one of the row before it: the replies are those the host draws a token a step, whichever
    /// guesses were kept, and the head's pass can stand behind every step of rows that decode. A reply whose draws only the host makes keeps it from none but its own steps.
    #[test]
    fn a_step_draws_the_tokens_of_rows_with_a_heads_guesses() {
        let served = |head: usize, own: bool, host: bool| {
            let mut f = riding(4, 512, 64, 32);
            (f.head, f.own_draws) = (head, own);
            let mut s = Sched::new(f, 4);
            s.heads_most(Some(head));
            let rx: Vec<_> = (0..4)
                .map(|k| {
                    let mut r = reply(if host && k == 3 { 12 } else { 60 });
                    r.params = Params { temperature: if k == 0 { 0.0 } else { 0.5 + k as f32 }, seed: 40 + k as u64, ..Params::default() };
                    r.logprobs = (host && k == 3).then_some(2);
                    add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), r)
                })
                .collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), s.be.made_draws, s.be.behind, s.stats.drafts)
        };
        for host in [false, true] {
            let (plain, by_host, by_step) = (served(0, false, host), served(2, false, host), served(2, true, host));
            assert_eq!((&plain.0, &plain.0), (&by_host.0, &by_step.0), "a reply with log-probabilities beside: {host}");
            assert_eq!((plain.1, by_host.1), (0, 0));
            assert!(by_step.1 > 60 && by_step.2 > 10, "{} draws made by the step, the head behind {}", by_step.1, by_step.2);
            assert!(by_step.3[2] > 10 && by_step.3[2] < by_step.3[1], "{:?}", by_step.3);
        }
    }

    /// A request that draws has the same tokens with a draft head and without, for its seed, alone and with others beside it, whether the host makes its draws (penalties, a grammar) or the step does, and
    /// with steps launched ahead or not. A step that drops the draws asked of it is seen: its replies are others.
    #[test]
    fn a_request_that_draws_has_the_same_tokens_with_a_draft_head_and_without() {
        const V: usize = 2048;
        let mut bytes: Vec<Vec<u8>> = (0..V).map(|t| if t < 256 { vec![t as u8] } else { format!("w{t}").into_bytes() }).collect();
        bytes[V - 1] = [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat();
        let g = crate::constrain::Grammars::new(bytes, &[V as u32 - 1], V).unwrap();
        let grammar = g.compile(&crate::constrain::Spec::Regex("[a-z0-9 ]{2000}".into())).unwrap();
        // (this made-up model is sure of its tokens: at temperature 3 most draws are others)
        let base = |k: usize, temperature: f32| Params { temperature, top_p: 0.9, seed: 60 + k as u64, ..Params::default() };
        let params = |k: usize| match k {
            0 => Params { temperature: 0.0, ..Params::default() },
            1 => base(k, 1.0),
            2 => base(k, 3.0),
            3 => Params { repetition_penalty: 1.3, presence_penalty: 0.5, ..base(k, 1.0) },
            4 => Params { constraint: Some(grammar.clone()), ..base(k, 1.0) },
            _ => Params { top_p: 1.0, ..base(k, 1.0) },
        };
        let served = |which: &[usize], head: usize, own: bool, ahead: bool, drops: bool| {
            let mut f = riding(6, 512, 64, 32);
            (f.head, f.own_draws, f.overlap, f.drops_draws) = (head, own, ahead, drops);
            let mut s = Sched::new(f, 6).overlapping(ahead);
            // (guesses in every round, whatever a made-up model's times say they are worth)
            s.heads_most((head > 0).then_some(head));
            let ask = |&k: &usize| add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), Reply { params: params(k), ..reply(60) });
            let rx: Vec<_> = which.iter().map(ask).collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), s.stats.drafts, s.be.made_draws)
        };
        let all: Vec<usize> = (0..6).collect();
        for which in all.chunks(1).chain([&all[..]]) {
            let plain = served(which, 0, false, false, false);
            for (own, ahead) in [(false, false), (true, false), (true, true)] {
                let got = served(which, 2, own, ahead, false);
                assert_eq!(plain.0, got.0, "requests {which:?}, draws made by the step {own}, launched ahead {ahead}");
                // (beside a draft head a request with a penalty carries no guesses: `rides`)
                assert_eq!(got.1[1] > 0, which.iter().any(|k| ![3, 4].contains(k)), "requests {which:?}: {} guesses", got.1[1]);
                assert!(which.len() == 1 || got.1[2] > 10 && got.1[2] < got.1[1], "{:?}", got.1);
            }
        }
        // (one request whose draws the host makes has it draw for the whole step, so the steps' own draws are those of the others)
        let own = [0, 1, 2, 5];
        let (draws, dropped) = (served(&own, 2, true, false, false), served(&own, 2, true, false, true));
        assert!(draws.2 > 60, "{} tokens drawn by the steps", draws.2);
        assert_eq!(draws.0, served(&own, 0, false, false, false).0);
        assert_ne!(draws.0, dropped.0, "a step that drops its draws gives the same replies");
    }

    /// A request whose tokens the host chooses, as in a grammar (a JSON reply, a tool call that is open), beside others and a draft head: no pass of the head is queued behind a step that has a row of it, whose
    /// token the host has not chosen when the pass would read it. The others have theirs queued again once it has ended, and every reply is the one with no head. Where the step chooses that request's
    /// tokens too, with what it changes laid on its row (`Sched::laying`), the passes behind the step read them like any other's, so steps with a row of it have them.
    #[test]
    fn nothing_is_queued_behind_a_step_with_a_request_the_host_chooses_for() {
        const V: usize = 2048;
        let mut bytes: Vec<Vec<u8>> = (0..V).map(|t| if t < 256 { vec![t as u8] } else { format!("w{t}").into_bytes() }).collect();
        bytes[V - 1] = [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat();
        let g = crate::constrain::Grammars::new(bytes, &[V as u32 - 1], V).unwrap();
        let grammar = g.compile(&crate::constrain::Spec::Regex("[a-z0-9 ]{2000}".into())).unwrap();
        let asked = |k: usize| prompt(k as u32 + 3, 9 + 5 * k);
        let served = |head: usize, lays: bool| {
            let mut f = riding(3, 512, 64, 32);
            (f.head, f.own_draws, f.lays) = (head, true, lays);
            let mut s = Sched::new(f, 3).laying(lays);
            s.heads_most((head > 0).then_some(head));
            let params = |k: usize| Params { temperature: k as f32, seed: 80 + k as u64, constraint: (k == 2).then(|| grammar.clone()), ..Params::default() };
            let rx: Vec<_> = (0..3).map(|k| add_reply(&mut s, asked(k), Reply { params: params(k), ..reply(if k == 2 { 12 } else { 60 }) })).collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), std::mem::take(&mut s.be.queued))
        };
        let plain = served(0, false);
        assert!(plain.1.is_empty());
        for lays in [false, true] {
            let beside = served(2, lays);
            assert_eq!(plain.0, beside.0, "the step chooses for all: {lays}");
            let steps = |k: usize| beside.1.iter().filter(|&&t| t == asked(k)[0]).count();
            let had = [0, 1, 2].map(steps);
            assert!(
                had[0] > 5 && had[1] > 5 && (had[2] > 0) == lays,
                "steps with a pass behind them that have a row of each, where the step chooses for all ({lays}): {had:?}"
            );
        }
    }

    /// A request that changes its rows as its reply goes (a grammar, a call that opens and closes, penalties, tokens it may not say, a thinking that is closed for it before a held answer) has its tokens
    /// from the steps as the others have: every reply is the one the host's choices give, its own too, and the steps are launched ahead of each other, and a draft head's passes queued behind them, as
    /// often as with a plain request in its place. Where the step does not do that, one such request has every step of all of them wait for the host. A step that leaves the changes off a row is seen.
    #[test]
    fn a_request_that_changes_its_rows_holds_none_of_the_others_up() {
        const V: usize = 2048;
        let mut bytes: Vec<Vec<u8>> = (0..V).map(|t| if t < 256 { vec![t as u8] } else { format!("w{t}").into_bytes() }).collect();
        bytes[V - 1] = [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat();
        let g = crate::constrain::Grammars::new(bytes, &[V as u32 - 1], V).unwrap();
        let grammar = g.compile(&crate::constrain::Spec::Regex("[a-z0-9 ]{2000}".into())).unwrap();
        // (a call begins behind a token that ends with a 7 and is over with one that ends with a 3: some of a reply's tokens are held, some are not)
        let calls = Arc::new(g.calls("start: /[a-z0-9 ]{2000}/", "7", "3", &[]).unwrap());
        let draws = |k: usize| Params { temperature: 1.0, top_p: 0.9, seed: 60 + k as u64, ..Params::default() };
        let thinking = Thinking { open: vec![1500], close: vec![1501, 1502], inside: true, budget: Some(15), after: vec![1503, 1504], ..Thinking::default() };
        let kinds = [
            ("a grammar", Params { constraint: Some(grammar.clone()), ..draws(3) }),
            ("a grammar, the likeliest tokens", Params { constraint: Some(grammar.clone()), temperature: 0.0, ..Params::default() }),
            ("calls", Params { calls: Some(calls), ..draws(3) }),
            ("penalties", Params { repetition_penalty: 1.3, presence_penalty: 0.5, frequency_penalty: 0.2, ..draws(3) }),
            ("words it may not say", Params { bad_words: (1..1000).step_by(3).map(|t| vec![t]).collect(), ..draws(3) }),
            ("allowed tokens", Params { allowed: (1..1000).step_by(2).collect(), ..draws(3) }),
            ("a thinking past its budget, and a held answer", Params { constraint: Some(grammar.clone()), thinking: Some(thinking), ..draws(3) }),
        ];
        /// Where the tokens are chosen: by the host; by the steps, but not a request's that changes its rows; by the steps, all of them; and so with the changes left off (the planted fault).
        #[derive(Clone, Copy, PartialEq)]
        enum By {
            Host,
            Plain,
            Steps,
            Fault,
        }
        // (three plain requests and the one asked; its reply is as long as theirs)
        let served = |last: &Params, by: By, head: usize| {
            let mut f = riding(4, 512, 64, 32);
            (f.head, f.own_draws, f.overlap, f.lays) = (head, by != By::Host, by != By::Host, by != By::Plain);
            let mut s = Sched::new(f, 4).overlapping(by != By::Host).laying(by != By::Plain);
            s.lay_nothing(by == By::Fault);
            s.heads_most((head > 0).then_some(head));
            // (this made-up model says again what it read, and a step with guesses from the text lands before the next one: without a draft head there are none)
            let no_draft = head == 0;
            let params = |k: usize| match k {
                0 => Params { temperature: 0.0, no_draft, ..Params::default() },
                3 => Params { no_draft, ..last.clone() },
                k => Params { temperature: 2.0 * k as f32 - 1.0, no_draft, ..draws(k) },
            };
            let rx: Vec<_> = (0..4).map(|k| add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), Reply { params: params(k), ..reply(60) })).collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), s)
        };
        for (what, p) in &kinds {
            let host = served(p, By::Host, 0).0;
            // (a plain request in its place: how often a step is launched ahead of the one before it, and the head's pass queued behind it)
            let (_, free) = served(&draws(3), By::Steps, 0);
            let ((held, waits), (got, s)) = (served(p, By::Plain, 0), served(p, By::Steps, 0));
            assert_eq!((&host, &host), (&held, &got), "{what}");
            assert!(
                free.be.ahead > 50 && waits.be.ahead < 10,
                "{what}: {} steps launched ahead with a plain request, {} where the host chooses",
                free.be.ahead,
                waits.be.ahead
            );
            assert!(s.be.ahead + 3 >= free.be.ahead, "{what}: {} steps launched ahead, {} with a plain request in its place", s.be.ahead, free.be.ahead);
            assert!(
                s.be.chosen_late > 40 && s.stats.laid[1] > 10 && waits.be.chosen_late == 0,
                "{what}: {} tokens chosen late, {:?}",
                s.be.chosen_late,
                s.stats.laid
            );
            let (faulty, _) = served(p, By::Fault, 0);
            assert_eq!(host[..3], faulty[..3], "{what}: the plain requests, with the changes of the other left off");
            assert_ne!(host[3], faulty[3], "{what}: its changes left off are not seen");
            // (beside a draft head each step waits for its guesses: what the request changes is then put on its row as the step is launched)
            let (_, free) = served(&draws(3), By::Steps, 2);
            let ((held, waits), (got, s)) = (served(p, By::Plain, 2), served(p, By::Steps, 2));
            assert_eq!((&host, &host), (&held, &got), "{what}, beside a draft head");
            assert!(s.stats.laid[0] > 10 && s.stats.drafts[2] > 10, "{what}: {:?} rows changed, drafts {:?}", s.stats.laid, s.stats.drafts);
            assert!(
                2 * s.be.behind > free.be.behind && 2 * waits.be.behind < s.be.behind,
                "{what}: the head's pass queued behind {} steps, {} with a plain request in its place, {} where the host chooses",
                s.be.behind,
                free.be.behind,
                waits.be.behind
            );
            assert_ne!(host[3], served(p, By::Fault, 2).0[3], "{what}: its changes left off are not seen beside a draft head");
        }
    }

    /// Beside a draft head a request in a grammar is guessed for as the others are: the grammar's mask behind each guess is on the guess's row, a guess it bars falls, and the reply is the one of the host's
    /// choices with no guess. So is one in a call that opens and closes among the guesses, and one with a bias or an allowed list. A row with the mask of the row before it is seen, and one that has none.
    #[test]
    fn a_request_in_a_grammar_is_guessed_for_as_the_others_are() {
        const V: usize = 2048;
        let word = |t: usize| format!("w{t}{}", if t.is_multiple_of(3) { "q" } else { "" }).into_bytes();
        let mut bytes: Vec<Vec<u8>> = (0..V).map(|t| if t < 256 { vec![t as u8] } else { word(t) }).collect();
        bytes[V - 1] = [&[toktrie::TokTrie::SPECIAL_TOKEN_MARKER][..], b"<|end|>"].concat();
        let g = crate::constrain::Grammars::new(bytes, &[V as u32 - 1], V).unwrap();
        // (behind a q, which every third word ends with, there is an x and nothing else: a row's mask is another one than that of the row before it)
        let grammar = g.compile(&crate::constrain::Spec::Regex("([a-pr-z0-9 ]|qx){2000}".into())).unwrap();
        // (a call begins behind a word that ends with a 9 and is over with one that ends with a 3, as this made-up model's reply has them)
        let calls = Arc::new(g.calls("start: /([a-pr-z0-9 ]|qx){2000}/", "9", "3", &[]).unwrap());
        let draws = |k: usize| Params { temperature: 1.0, top_p: 0.9, seed: 60 + k as u64, ..Params::default() };
        let kinds = [
            ("a grammar", true, Params { constraint: Some(grammar.clone()), ..draws(3) }),
            ("a grammar, the likeliest tokens", true, Params { constraint: Some(grammar.clone()), temperature: 0.0, ..Params::default() }),
            (
                "a grammar and a bias",
                true,
                Params { constraint: Some(grammar.clone()), logit_bias: (256..1000).step_by(3).map(|t| (t, 1.5)).collect(), ..draws(3) },
            ),
            ("calls", true, Params { calls: Some(calls), ..draws(3) }),
            ("allowed tokens", false, Params { allowed: (1..1000).filter(|t| t % 4 > 0).collect(), ..draws(3) }),
        ];
        #[derive(Clone, Copy, PartialEq)]
        enum By {
            Host,
            Steps,
            Late,
            Nothing,
        }
        // (one request, or that one among three plain ones)
        let served = |last: &Params, by: By, users: usize| {
            let mut f = riding(users, 512, 64, 32);
            (f.head, f.own_draws, f.overlap) = (if by == By::Host { 0 } else { 3 }, by != By::Host, by != By::Host);
            (f.lays, f.head_knows) = (by != By::Host, true);
            let mut s = Sched::new(f, users).overlapping(by != By::Host).laying(by != By::Host);
            (s.lays_nothing, s.lays_late) = (by == By::Nothing, by == By::Late);
            s.heads_most((by != By::Host).then_some(3));
            let params = |k: usize| if k == 0 { last.clone() } else { draws(k) };
            let rx: Vec<_> = (0..users).map(|k| add_reply(&mut s, prompt(k as u32 + 3, 30 + 5 * k), Reply { params: params(k), ..reply(120) })).collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), s.stats.drafts, s.stats.laid)
        };
        for (what, masks, p) in &kinds {
            for users in [1, 4] {
                let (host, got) = (served(p, By::Host, users), served(p, By::Steps, users));
                assert_eq!(host.0, got.0, "{what}, {users} requests");
                assert!(got.2[2] > 30, "{what}, {users} requests: {:?} rows changed", got.2);
                // (alone, every guess is of this request: more than a token of each step is taken)
                assert!(users > 1 || got.1[2] > 30, "{what}: drafts {:?}", got.1);
                assert!(users > 1 || !masks || got.1[2] < got.1[1], "{what}: no guess fell, of {:?}", got.1);
                assert_ne!(host.0[0], served(p, By::Nothing, users).0[0], "{what}, {users} requests: rows with nothing put on them are not seen");
                assert!(!masks || host.0[0] != served(p, By::Late, users).0[0], "{what}, {users} requests: a mask a row late is not seen");
            }
        }
    }

    /// The guesses for a reply that draws are drawn too, each with the number that the model's own draw of its token takes: of a head whose rows are the model's own, all of them are the tokens drawn, where
    /// of its likeliest tokens a good part is not; each number is said the same before a step and after it; and the replies are those with no guesses. A number that belongs to the token after is seen.
    #[test]
    fn a_drawn_reply_is_guessed_by_its_own_draws() {
        // (this made-up model's second token weighs a third of its first here, and no other is drawn)
        let params = |k: u64| Params { temperature: 5.0, top_k: 2, seed: 70 + k, ..Params::default() };
        let served = |head: usize, knows: bool, off: usize| {
            let mut f = riding(4, 1024, 64, 32);
            (f.head, f.own_draws, f.head_knows, f.numbers_off) = (head, true, knows, off);
            let mut s = Sched::new(f, 4);
            s.heads_most((head > 0).then_some(head));
            let rx: Vec<_> = (0..4).map(|k| add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), Reply { params: params(k as u64), ..reply(150) })).collect();
            run(&mut s);
            let [_, run, kept] = s.stats.drafts;
            (rx.iter().map(collect).collect::<Vec<_>>(), kept as f32 / run.max(1) as f32, s.be.drawn_guesses)
        };
        let (plain, drawn, off) = (served(0, true, 0), served(3, true, 0), served(3, true, 1));
        assert_eq!((&plain.0, &plain.0), (&drawn.0, &off.0));
        assert!(drawn.2 > 300 && drawn.1 == 1.0, "{} guesses drawn, {} of those that ran kept", drawn.2, drawn.1);
        assert!(off.1 < 0.8, "{} of the guesses drawn with another token's number kept", off.1);
    }

    /// A request with words it may not say has its tokens from the steps beside a draft head, up to a token that begins one of them: what is behind that is chosen without the word's end, as with no guesses,
    /// where the step's own choice may be that end.
    #[test]
    fn a_token_that_changes_the_rows_after_it_ends_a_steps_choices() {
        let served = |head: usize, words: &[Vec<Vec<u32>>]| {
            let mut f = riding(4, 1024, 64, 32);
            (f.head, f.own_draws, f.head_knows) = (head, true, true);
            let mut s = Sched::new(f, 4);
            s.heads_most((head > 0).then_some(head));
            let params = |k: usize| Params {
                temperature: 5.0,
                top_k: 2,
                seed: 70 + k as u64,
                bad_words: words.get(k).cloned().unwrap_or_default(),
                ..Params::default()
            };
            let rx: Vec<_> = (0..4).map(|k| add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), Reply { params: params(k), ..reply(150) })).collect();
            run(&mut s);
            (rx.iter().map(collect).map(|r| r.0).collect::<Vec<_>>(), s.be.made_draws, s.stats.drafts[2])
        };
        // (each reply's own pairs of tokens are what it may not say)
        let free = served(0, &[]).0;
        let words: Vec<Vec<Vec<u32>>> = free.iter().map(|r| (9..140).step_by(17).map(|at| r[at..at + 2].to_vec()).collect()).collect();
        let (plain, headed) = (served(0, &words), served(3, &words));
        assert!(plain.0.iter().zip(&free).all(|(a, b)| a != b), "no word was in the way");
        assert_eq!(plain.0, headed.0);
        assert!(headed.1 > 150 && headed.2 > 60, "{} tokens drawn by the steps, {} guesses kept", headed.1, headed.2);
    }

    /// What a reply writes behind its thinking (`Thinking::after`) stands there beside a draft head too, whose steps choose for requests that change no row yet: the tokens put in are not the step's.
    #[test]
    fn what_stands_behind_the_thinking_is_no_choice_of_a_step() {
        let served = |head: usize, close: &[u32]| {
            let mut f = riding(4, 1024, 64, 32);
            (f.head, f.own_draws, f.head_knows) = (head, true, true);
            let mut s = Sched::new(f, 4);
            s.heads_most((head > 0).then_some(head));
            let thinking = |k: usize| {
                let close = vec![*close.get(k)?];
                Some(Thinking { open: vec![0], close, inside: true, budget: None, count: Arc::default(), message: Vec::new(), after: vec![20, 21] })
            };
            // (a word none of them says, so that a step launched ahead of the request is not what draws for it)
            let params =
                |k: usize| Params { temperature: 5.0, top_k: 2, seed: 70 + k as u64, bad_words: vec![vec![5; 9]], thinking: thinking(k), ..Params::default() };
            let rx: Vec<_> = (0..4).map(|k| add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), Reply { params: params(k), ..reply(150) })).collect();
            run(&mut s);
            rx.iter().map(collect).map(|r| r.0).collect::<Vec<_>>()
        };
        let free = served(3, &[]);
        let close: Vec<u32> = free.iter().map(|r| r[40]).collect();
        let (plain, headed) = (served(0, &close), served(3, &close));
        for ((r, close), free) in headed.iter().zip(&close).zip(&free) {
            let at = free.iter().position(|t| t == close).unwrap();
            assert_eq!((&r[..=at], &r[at + 1..at + 3]), (&free[..=at], &[20, 21][..]));
        }
        assert_eq!(plain, headed);
    }

    /// The guesses for a reply that no seed was named for are checked by what each was drawn from, wherever the step draws: of a head whose rows are the model's own every one of them is then kept, with
    /// whatever numbers it is checked. A reply whose request names its seed has none of that.
    #[test]
    fn a_reply_no_seed_was_named_for_has_its_guesses_checked_by_their_draws() {
        let served = |any_seed: bool| {
            let params = |k: u64| Params { temperature: 5.0, top_k: 2, seed: 70 + k, any_seed, ..Params::default() };
            let mut f = riding(4, 1024, 64, 32);
            (f.head, f.own_draws, f.head_knows) = (3, true, true);
            let mut s = Sched::new(f, 4);
            s.heads_most(Some(3));
            let rx: Vec<_> = (0..4).map(|k| add_reply(&mut s, prompt(k as u32 + 3, 9 + 5 * k), Reply { params: params(k as u64), ..reply(150) })).collect();
            run(&mut s);
            let [_, run, kept] = s.stats.drafts;
            assert!(rx.iter().map(collect).all(|r| r.0.len() == 150));
            (s.be.made_checks as u64, run, kept)
        };
        let ((none, _, _), (checks, run, kept)) = (served(false), served(true));
        assert!(none == 0 && checks == run && run == kept && run > 300, "{none} checks with the seeds named; {checks} of {run} guesses without, {kept} kept");
    }

    /// Which guesses ride for a reply whose guesses are checked by what they were drawn from does not turn on how sure the head says it is of each, which says what token it drew: a head that is sure of the
    /// right ones alone and one that is sure of all have the same steps. (For a reply that names its seed they are others.)
    #[test]
    fn guesses_checked_by_their_draws_ride_whatever_the_head_says_of_them() {
        let served = |any_seed: bool, sure: [f32; 2]| {
            let mut f = riding(8, 1024, 64, 48);
            (f.head, f.sure, f.own_draws, f.head_knows) = (3, Some(sure), true, true);
            let mut s = Sched::new(f, 8);
            s.pace = crate::draft::Pace::still(|rows| 8.0 + rows as f32);
            s.heads_pace = crate::draft::HeadPace::still(0.0);
            s.worth = crate::draft::HeadWorth::known(1e15);
            let params = |k: u64| Params { temperature: 5.0, top_k: 2, seed: 170 + k, any_seed, ..Params::default() };
            let rx: Vec<_> = (0..8).map(|k| add_reply(&mut s, prompt(k as u32 + 31, 14 + 5 * k), Reply { params: params(k as u64), ..reply(200) })).collect();
            run(&mut s);
            (rx.iter().map(collect).collect::<Vec<_>>(), s.stats.drafts, s.stats.steps)
        };
        let (one, other) = (served(true, [0.95, 0.05]), served(true, [0.6, 0.6]));
        assert_eq!(one, other);
        assert!(one.1[0] > 100, "{:?}", one.1);
        let (one, other) = (served(false, [0.95, 0.05]), served(false, [0.6, 0.6]));
        assert!(one.0 == other.0 && one.1 != other.1, "{:?}, {:?}", one.1, other.1);
    }

    /// A draft head's guesses are run where they pay: with rows that cost nothing next to a step every sequence has them; with rows as dear as steps none is run, and once a sequence's were worth
    /// nothing for `SILENT` steps on end the head reads its rows no more, whatever the times are by then. The replies are the ones with none, always.
    #[test]
    fn a_draft_heads_guesses_are_run_where_they_pay() {
        for dear in [false, true] {
            // (four sequences: a step of three is padded to four rows, whose last costs nothing)
            let mut f = riding(4, 1024, 64, 32);
            f.head = 2;
            let mut s = Sched::new(f, 4);
            s.pace = crate::draft::Pace::still(|rows| if dear { rows as f32 } else { 1.0 + 0.001 * rows as f32 });
            s.heads_pace = crate::draft::HeadPace::still(0.01);
            // (no plain step is ever as fast)
            s.worth = crate::draft::HeadWorth::known(1e15);
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 200).0).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 200), Finish::Length), "request {k}, dear rows {dear}");
            }
            let read: usize = s.be.follows.iter().sum();
            let every: usize = ps.iter().map(|p| p.len() + 199).sum();
            assert_eq!((s.stats.drafts[2] > 100, read < every), (!dear, dear), "{:?}, {read} of {every} rows read", s.stats.drafts);
        }
    }

    /// Where a draft head says how sure it is of each guess, the ones that are worth their rows ride, whichever sequence's they are: more of those that run are kept, and the same replies take less
    /// time than by the guesses' places alone. A head that says the same of every guess says nothing. (One that says the contrary of the truth of each is what the plain steps timed beside a head are for:
    /// `HeadWorth`.) The replies are the ones with none, always.
    #[test]
    fn the_guesses_a_draft_head_is_sure_of_ride() {
        for every in [false, true] {
            // (one guess of the fake's head in three is wrong. A step takes the time of 24 rows besides its own, which are padded to the next of `LADDER`: eight sequences have room for 8 guesses or 16)
            let served = |sure: Option<[f32; 2]>| {
                let mut f = riding(8, 1024, 64, 48);
                (f.head, f.every, f.sure, f.wrong_every) = (3, every, sure, 3);
                let mut s = Sched::new(f, 8);
                let time = |rows: usize| 24.0 + rows as f32;
                s.pace = crate::draft::Pace::still(time);
                s.heads_pace = crate::draft::HeadPace::still(0.0);
                s.worth = crate::draft::HeadWorth::known(1e15);
                let ps: Vec<Vec<u32>> = (0..8).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
                let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 200).0).collect();
                run(&mut s);
                for (k, r) in rx.iter().enumerate() {
                    assert_eq!(collect(r), (echoed(&ps[k], 200), Finish::Length), "request {k}, sure {sure:?}, every guess {every}");
                }
                let [_, run, kept] = s.stats.drafts.map(|n| n as f32);
                assert_eq!(s.be.steps.len(), s.be.carried.len());
                let took: f32 = s.be.steps.iter().zip(&s.be.carried).map(|(n, k)| time(crate::draft::LADDER.into_iter().find(|&l| l >= n + k).unwrap())).sum();
                (kept / run, kept, took)
            };
            let [none, same, sure, wrong] = [None, Some([0.7; 2]), Some([0.95, 0.05]), Some([0.05, 0.95])].map(served);
            // (not all of them: a row that is padded in any case has the next best guess, however unsure. Of a head that says the same of all, fewer may run where a GPU takes every guess, in the same time)
            assert!(
                sure.0 > 1.25 * none.0 && sure.1 > 400.0 && sure.2 < 0.96 * none.2 && (same.2 / none.2 - 1.0).abs() < 0.02,
                "every guess {every}, kept of those that ran, kept, and the time: {none:?} by their places, {same:?}, {sure:?}, {wrong:?}"
            );
        }
    }

    /// A head whose passes for one reply can end between two guesses makes no more once one it is unsure of was made: fewer guesses, more of them kept, as many tokens a step or nearly, and the reply with none.
    #[test]
    fn a_heads_passes_for_one_reply_end_at_a_guess_it_is_unsure_of() {
        let served = |halts: bool| {
            let mut f = riding(1, 1024, 64, 48);
            (f.head, f.sure, f.wrong_every, f.halts) = (3, Some([0.95, 0.05]), 3, halts);
            // (as a server has its step: behind a reference that passes each call on)
            let mut s = Sched::new(&mut f as &mut dyn ModelStep, 1);
            s.pace = crate::draft::Pace::still(|rows| 24.0 + rows as f32);
            s.heads_pace = crate::draft::HeadPace::still(3.0);
            s.worth = crate::draft::HeadWorth::known(1e15);
            let p = prompt(31, 14);
            let rx = add(&mut s, p.clone(), 400).0;
            run(&mut s);
            assert_eq!(collect(&rx), (echoed(&p, 400), Finish::Length), "ends early {halts}");
            let (kept, steps) = (s.stats.drafts[2], s.stats.steps);
            drop(s);
            (f.guessed, kept, steps)
        };
        let (every, ending) = (served(false), served(true));
        assert!(
            ending.0 * 10 < every.0 * 9 && ending.1 * 20 >= every.1 * 19 && ending.1 > 100,
            "guesses made, kept, steps: {every:?}, ending early {ending:?}"
        );
    }

    /// Beside a draft head a sequence's own text is looked up, and of the two guesses the one worth more tokens rides: replies that repeat what they read are made in fewer steps than with the head's
    /// guesses alone, one of which in three is wrong and which are no more than three, and where the text says as much as the head could the head makes none. The replies are the ones with none, always.
    #[test]
    fn a_sequences_own_text_is_looked_up_beside_a_draft_head() {
        let served = |copies: bool, sure: Option<[f32; 2]>| {
            let mut f = riding(4, 1024, 64, 48);
            (f.head, f.own_text, f.sure, f.wrong_every) = (3, copies, sure, 3);
            let mut s = Sched::new(f, 4);
            s.pace = crate::draft::Pace::still(|rows| 1.0 + 0.001 * rows as f32);
            s.heads_pace = crate::draft::HeadPace::still(0.0);
            s.worth = crate::draft::HeadWorth::known(1e15);
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 300).0).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 300), Finish::Length), "request {k}, copies {copies}, sure {sure:?}");
            }
            (s.stats.steps, s.stats.copies, s.be.guessed)
        };
        for sure in [None, Some([0.95, 0.05])] {
            let ((alone, none, all), (both, copies, some)) = (served(false, sure), served(true, sure));
            assert_eq!(none, [0; 3]);
            // (a word of its own ends a copy one time in six: of the seven tokens of one some three are kept, more than the head's three are worth)
            assert!(
                both * 20 < alone * 19 && copies[0] > 50 && copies[2] > 2 * copies[0] && some * 10 < all * 9,
                "{both} steps against {alone}, {copies:?}, the head made {some} guesses against {all}"
            );
        }
    }

    /// No guess rides while plain steps are timed beside a draft head: not what is looked up in a sequence's own text, however often that repeats, nor what a check says will come (`Sched::knowing`),
    /// where the rows kept for the head are few (the fake holds a timed step to rows without guesses, and those kept to their room). Between the trials they ride. The replies are the ones with none.
    #[test]
    fn no_guess_rides_while_a_draft_heads_worth_is_timed() {
        for (overlap, told) in [(false, false), (true, false), (false, true), (true, true)] {
            let what = format!("launched ahead {overlap}, the texts told {told}");
            // (room for the rows of a trial's four steps of four sequences, and for four more)
            let mut f = riding(4, 1024, 20, 32);
            (f.head, f.own_text, f.overlap) = (3, true, overlap);
            let mut s = Sched::new(f, 4).overlapping(overlap).keeping(false);
            (s.pace, s.heads_pace) = (crate::draft::Pace::still(|_| 1e6), crate::draft::HeadPace::still(0.0));
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            if told {
                s.knowing(ps.iter().map(|p| [p.clone(), echoed(p, 300)].concat()).collect());
            }
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 300).0).collect();
            with_trials(
                &mut s,
                |_| true,
                |s| {
                    let ids: Vec<u64> = s.active.iter().map(|s| s.id).collect();
                    assert!(ids.into_iter().all(|id| s.copied(id).is_none()), "{what}: a sequence's text looked up in a trial");
                },
            );
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 300), Finish::Length), "request {k}, {what}");
            }
            let rode = s.be.carried.iter().any(|&n| n > 4);
            assert!(s.stats.trials > 1 && rode && (told || s.stats.copies[0] > 0), "{what}: {} trials, copies {:?}", s.stats.trials, s.stats.copies);
        }
    }

    /// On a GPU that takes every guess each of 16 and of 32 sequences has all that its head makes in the steps, though one each makes a little more by the times (and is what another GPU has); where one
    /// each was seen to make clearly more, the steps have no more. The replies are the ones with none, always.
    #[test]
    fn every_sequence_of_a_step_has_all_its_guesses_where_the_gpu_takes_them() {
        // (a step of up to one guess each in 1, and one of more in `most`. Two each, for the fake's head has every third guess wrong: of three each the last would be, always. So the first is kept two times
        // in three and both one time in three: 2 tokens a step in place of 1.67)
        let served = |users: usize, every: bool, most: f32| {
            let mut f = riding(users, 1024, 256, 3 * users);
            (f.head, f.every) = (2, every);
            let mut s = Sched::new(f, users);
            s.pace = crate::draft::Pace::still(|rows| if rows <= 2 * users { 1.0 } else { most });
            s.heads_pace = crate::draft::HeadPace::still(0.0);
            s.worth = crate::draft::HeadWorth::known(1e15);
            let ps: Vec<Vec<u32>> = (0..users).map(|k| prompt(k as u32 + 31, 14 + k)).collect();
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 200).0).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 200), Finish::Length), "request {k} of {users}, every guess {every}, {most}");
            }
            // (the steps in which every sequence has all its guesses, of those with any)
            let some: Vec<usize> = s.be.carried.iter().copied().filter(|&n| n > 0).collect();
            some.iter().filter(|&&n| n == 2 * users).count() as f32 / some.len() as f32
        };
        for users in [16, 32] {
            let shares = [(true, 1.0), (true, 1.26), (false, 1.26), (true, 4.0)].map(|(every, most)| served(users, every, most));
            assert!(shares[0] > 0.5 && shares[1] > 0.5 && shares[2] < 0.1 && shares[3] < 0.1, "{users} users: {shares:?}");
        }
    }

    /// A draft head beside steps launched ahead. A few plain steps are timed first, launched before the ones before them land, and the head reads their rows after the last: every row once and in order.
    /// A head that falls behind plain steps is left: the sequences that run have plain steps launched ahead from then on. A request that then comes alone has it from its prompt on, for it was left with
    /// four; of four that come later it reads no more once they run in one step. The replies are the ones with none, always.
    #[test]
    fn a_draft_head_that_falls_behind_plain_steps_is_left() {
        for (known, overlap) in [(None, true), (None, false), (Some(1.0), true), (Some(1.0), false), (Some(1e15), true)] {
            let mut f = riding(4, 1024, 64, 32);
            (f.head, f.overlap) = (2, overlap);
            let mut s = Sched::new(f, 4).overlapping(overlap);
            if let Some(ns) = known {
                s.worth = crate::draft::HeadWorth::known(ns);
            }
            if known == Some(1e15) {
                // (rows that cost nothing: by a made-up model's own times its guesses may be worth nothing for so long that the head stops reading)
                (s.pace, s.heads_pace) = (crate::draft::Pace::still(|_| 1e6), crate::draft::HeadPace::still(0.0));
            }
            let ps: Vec<Vec<u32>> = (0..9).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let mut rx: Vec<_> = ps[..4].iter().map(|p| add(&mut s, p.clone(), 100).0).collect();
            run(&mut s);
            let read: usize = s.be.follows.iter().sum();
            let left = [1, 4].map(|users| !s.worth.on(users));
            // (one that comes alone, then four at once again)
            let [alone, four] = [4..5, 5..9].map(|some| {
                let before: usize = s.be.follows.iter().sum();
                rx.extend(ps[some].iter().map(|p| add(&mut s, p.clone(), 100).0));
                run(&mut s);
                s.be.follows.iter().sum::<usize>() - before
            });
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 100), Finish::Length), "request {k}, a plain round's time {known:?}, launched ahead {overlap}");
            }
            let every: usize = ps[..4].iter().map(|p| p.len() + 99).sum();
            match known {
                Some(ns) if ns < 2.0 => {
                    assert!(read < every && left == [false, true], "{read} of {every} rows read, left with one and with four: {left:?}");
                    // (of the four that come later the first two are the head's until they run in a step of four: their prompts and little more)
                    let later: usize = ps[5..].iter().map(|p| p.len() + 99).sum();
                    assert!(
                        alone >= ps[4].len() && 4 * four < later && !s.worth.on(4),
                        "{alone} rows read of the request alone, {four} of the {later} of four"
                    );
                    assert_eq!(s.be.ahead > 100, overlap, "{} steps launched ahead", s.be.ahead);
                }
                Some(_) => assert_eq!((read, s.be.ahead), (every, 0)),
                None => {
                    assert!(s.worth.plain(4, &s.pace).is_some() && s.stats.drafts[2] > 0);
                    assert_eq!(s.be.ahead > 0, overlap, "{} steps launched ahead", s.be.ahead);
                }
            }
        }
    }

    /// How long the blocks are that a draft model guesses in is found by the rounds with each length: the shortest where a longer one's pass costs more than its guesses bring, the longest where it costs no more,
    /// the one between them, and where none pays the head is left; from whatever length it begins with, and whether the head says how sure it is or not. The replies are the ones with none, always.
    #[test]
    fn the_length_of_a_drafters_blocks_is_found_by_its_rounds() {
        // (what a round takes beside its step by the guesses of its blocks, one guess in how many is wrong, and the length that makes the most tokens in its time)
        type Case = (&'static str, fn(usize) -> f32, usize, Option<usize>);
        let cases: [Case; 4] = [
            ("the short one", |g| 0.1 * (g * g) as f32 / 9.0, 3, Some(3)),
            ("the long one", |_| 0.1, 16, Some(15)),
            ("the one between", |g| if g > 7 { 4.0 } else { 0.1 }, 16, Some(7)),
            ("none", |g| 6.0 + g as f32, 3, None),
        ];
        for (name, price, wrong, want) in cases {
            for (first, sure) in [(3, None), (7, None), (15, None), (3, Some([0.9, 0.6])), (15, Some([0.9, 0.6]))] {
                let what = format!("{name}, begun with {first}, sure {sure:?}");
                let mut f = riding(4, 1024, 128, 64);
                (f.head, f.head_blocks, f.wrong_every, f.sure) = (15, vec![3, 7, 15], wrong, sure);
                let mut s = Sched::new(f, 4).keeping(false);
                s.heads_priced(|_| 1e6, |_| 0.0);
                s.block_price = Some(price);
                s.lengths.begin(4, first);
                let mut all = 0;
                for wave in 0..4 {
                    let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(10 * wave + k + 31, 14 + 5 * k as usize)).collect();
                    let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 900).0).collect();
                    run(&mut s);
                    for (k, r) in rx.iter().enumerate() {
                        assert_eq!(collect(r), (echoed(&ps[k], 900), Finish::Length), "request {k} of wave {wave}, {what}");
                    }
                    all = s.be.block_passes.len();
                }
                match want {
                    Some(want) => {
                        assert!(s.worth.on(4) && s.lengths.kept(4) == Some(want), "{what}: blocks of {:?} at the end", s.lengths.kept(4));
                        // (the tries of the others are few)
                        let (tail, now) = (&s.be.block_passes[all / 2..], |g: usize| s.be.block_passes[all / 2..].iter().filter(|&&x| x == g).count());
                        assert!(now(want) * 10 >= tail.len() * 8, "{what}: {} of the last {} passes", now(want), tail.len());
                    }
                    None => assert!(!s.worth.on(4), "{what}: a head that costs six steps a round is followed on, after {all} passes"),
                }
            }
        }
    }

    /// With every guess asked for and the length of the blocks held, each round has all the guesses of a block of that length for every reply, however little they are worth by the times: the bases that two forms
    /// of a kernel are compared on. The replies are the ones with none.
    #[test]
    fn a_block_of_a_held_length_runs_whole_where_every_guess_is_asked_for() {
        for (held, want) in [(3, 3), (7, 7), (5, 15)] {
            let mut f = riding(4, 1024, 128, 64);
            (f.head, f.head_blocks, f.wrong_every, f.sure) = (15, vec![3, 7, 15], 3, Some([0.9, 0.1]));
            let mut s = Sched::new(f, 4).keeping(false);
            // (a row that costs ten steps: by the times no guess would run)
            s.heads_priced(|rows| if rows > 4 { 1e7 } else { 1e6 }, |_| 0.2);
            (s.heads_all, s.lengths) = (true, s.lengths.clone().hold(held));
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 200).0).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 200), Finish::Length), "request {k}, held at {held}");
            }
            let whole = s.be.block_passes.iter().filter(|&&g| g == want).count();
            assert!(whole > 20 && whole == s.be.block_passes.len(), "held at {held}: {whole} of {} blocks have {want} guesses", s.be.block_passes.len());
            // (all but the last of a reply, which has no room for them)
            let (rows, guesses) = (s.stats.drafts[0] as usize, s.stats.drafts[1] as usize);
            assert!(rows > 80 && guesses * 10 >= 9 * rows * want, "held at {held}: {guesses} guesses in {rows} rows");
        }
    }

    /// A draft model whose guesses never pay is left with lengths of its blocks to choose from as with one, by one user, by four and by sixteen, and by the four that come after sixteen, whether it says how sure it
    /// is or not: after at most twenty rounds more, for each length has its try before, and with at most twice as many guesses in vain. So it is where no guess is worth its row, and no length has a round that says anything of it.
    #[test]
    fn a_draft_model_that_never_pays_is_left_as_soon_with_lengths_to_choose() {
        for sure in [None, Some([0.9, 0.6])] {
            for waves in [&[1][..], &[4], &[16], &[16, 4]] {
                let of = |lengths: Vec<usize>, steep: bool| -> Vec<(usize, usize, bool)> {
                    let mut f = riding(16, 1024, 512, 256);
                    (f.head, f.head_blocks, f.wrong_every, f.sure) = (15, lengths, 2, sure);
                    let mut s = Sched::new(f, 16).keeping(false);
                    // (steep: a guess's row costs ten steps, and the pass a fifth of one)
                    let most = waves.iter().copied().min().unwrap_or(0);
                    s.heads_priced(move |rows| if steep && rows > most { 1e7 } else { 1e6 }, if steep { |_| 0.2 } else { |_| 0.0 });
                    // (0: whole blocks, whose length is not chosen)
                    s.block_price = if steep { None } else { Some(|g| 2.0 + 0.1 * if g == 0 { 15.0 } else { g as f32 }) };
                    let (mut seen, mut all) = ((0, 0), Vec::new());
                    for (w, &users) in waves.iter().enumerate() {
                        let ps: Vec<Vec<u32>> = (0..users).map(|k| prompt((40 * w + k) as u32 + 31, 14 + 3 * k)).collect();
                        let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 300).0).collect();
                        run(&mut s);
                        for (k, r) in rx.iter().enumerate() {
                            assert_eq!(collect(r), (echoed(&ps[k], 300), Finish::Length), "request {k} of {users}");
                        }
                        let now = (s.be.block_passes.len(), (s.stats.drafts[1] - s.stats.drafts[2]) as usize);
                        all.push((now.0 - seen.0, now.1 - seen.1, s.worth.on(users)));
                        seen = now;
                    }
                    assert!(s.stats.trials > 0, "no plain step was timed, {waves:?}");
                    all
                };
                for (one, some) in of(vec![15], false).into_iter().zip(of(vec![3, 7, 15], false)) {
                    assert!(
                        !one.2 && !some.2 && some.0 <= one.0 + 20 && some.1 <= 2 * one.1,
                        "{waves:?}, sure {sure:?}: passes, guesses in vain and whether it is followed {some:?} with lengths to choose, {one:?} with one"
                    );
                }
                // (with one wave: after sixteen users a step of four has rows to spare)
                if waves.len() == 1 {
                    let (one, some) = (of(vec![15], true), of(vec![3, 7, 15], true));
                    assert!(!one[0].2 && !some[0].2, "{waves:?}, sure {sure:?}, no guess worth its row: {some:?} with lengths to choose, {one:?} with one");
                }
            }
        }
    }

    /// A head that does not guess in blocks is asked for no length, and what is launched with it is what was before there was one to choose: its steps, with the rows and guesses of each, in a digest taken
    /// of the engine then.
    #[test]
    fn a_head_that_makes_no_blocks_launches_what_it_did() {
        let mut all: Vec<u8> = Vec::new();
        for (users, sure, every, beside) in
            [(1, None, false, 0.2), (4, Some([0.95, 0.05]), false, 0.2), (16, None, true, 0.3), (16, Some([0.7, 0.4]), false, 0.4), (4, None, false, 5.0)]
        {
            let mut f = riding(users, 1024, 256, 4 * users);
            (f.head, f.sure, f.every, f.wrong_every) = (3, sure, every, 3);
            let mut s = Sched::new(f, users).keeping(false);
            s.heads_priced(|rows| 1e6 * (1.0 + 0.01 * rows as f32), if beside > 1.0 { |_| 5.0 } else { |users| 0.1 + 0.01 * users as f32 });
            let ps: Vec<Vec<u32>> = (0..users).map(|k| prompt(k as u32 + 31, 14 + 3 * k)).collect();
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 300).0).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 300), Finish::Length), "request {k} of {users}");
            }
            for x in s.be.steps.iter().chain(&s.be.carried).chain(&s.be.follows).chain([&s.be.guessed]) {
                all.extend((*x as u32).to_le_bytes());
            }
        }
        // (FNV-1a)
        let digest = all.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3));
        assert_eq!((all.len(), digest), (8800, 378_266_654_037_678_745), "the steps with a head that makes a pass a guess are others");
    }

    /// Once the head was left, guesses from the replies' own texts ride in the steps without it. Such a step has their rows and takes longer: it says nothing of a plain round's time, which stays the one
    /// that was taken with no guess in it.
    #[test]
    fn a_step_with_copies_after_a_head_was_left_is_not_a_plain_rounds_time() {
        let mut f = riding(4, 1024, 64, 48);
        (f.head, f.own_text) = (3, true);
        let mut s = Sched::new(f, 4);
        // (each row beside the first a tenth of its step, and beside a step with the head four times its time: it is left)
        (s.pace, s.heads_pace) = (crate::draft::Pace::still(|rows| 1e6 * (1.0 + 0.1 * rows as f32)), crate::draft::HeadPace::still(0.0));
        s.heads_price = Some(|_| 4.0);
        let one = s.pace.of(4);
        let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
        let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 400).0).collect();
        let mut rode = 0;
        while !s.idle() {
            let (left, steps) = (!s.worth.on(4), s.be.carried.len());
            s.tick().unwrap();
            rode += (left && s.be.carried[steps..].iter().any(|&n| n > 0)) as usize;
            let plain = s.worth.plain(4, &s.pace);
            assert!(!left || plain.is_some_and(|t| (t / one - 1.0).abs() < 1e-3), "after {steps} steps: {plain:?}, a plain step takes {one}");
        }
        for (k, r) in rx.iter().enumerate() {
            assert_eq!(collect(r), (echoed(&ps[k], 400), Finish::Length), "request {k}");
        }
        assert!(rode > 20, "copies rode in {rode} steps after the head was left");
    }

    /// The scheduler `s` run to its end with a trial of plain steps (`Sched::trial`) again and again, whatever a made-up model's times say; `at` is called once, at a trial some of whose rows the head
    /// has not read, when `when` holds.
    fn with_trials(s: &mut Sched<SlotFake>, when: impl Fn(&Sched<SlotFake>) -> bool, at: impl FnOnce(&mut Sched<SlotFake>)) {
        let (mut at, mut over) = (Some(at), 0);
        while !s.idle() {
            if s.trial.on() {
                over = 3;
                if !s.trial.rows.is_empty() && when(s) {
                    if let Some(at) = at.take() {
                        at(s);
                    }
                }
            } else if over > 0 {
                // (nothing was timed yet: the next trial is a few rounds on, and the head is never left)
                over -= 1;
                s.worth = Default::default();
            }
            s.tick().unwrap();
        }
        assert!(at.is_none(), "no such trial");
        assert_eq!(s.stats.follow_lost, 0, "rows kept for the head of a sequence that left its slot");
    }

    /// A sequence that leaves its slot while plain steps are timed, and runs in another before the head reads their rows: sent to the computer's memory for room, sent back by a step that found no GPU
    /// memory, or by the cache made another size. The head is asked for none of the rows it ran in the slot it had, and reads the ones it runs from then on, also after the trials that follow. The
    /// replies are the ones with no head.
    #[test]
    fn a_draft_head_reads_no_row_of_a_sequence_that_left_its_slot_in_a_trial() {
        for (left, overlap) in ["swapped", "squeezed", "resized"].into_iter().flat_map(|x| [(x, false), (x, true)]) {
            let mut f = riding(4, 512, 64, 32);
            (f.head, f.gaps, f.overlap, f.budget, f.cache_full, f.host_room) = (2, true, overlap, Some(2048), Some(2048), 1 << 20);
            let mut s = Sched::new(f, 4).overlapping(overlap).swapping(SwapMode::Always).keeping(false);
            (s.pace, s.heads_pace) = (crate::draft::Pace::still(|_| 1e6), crate::draft::HeadPace::still(0.0));
            (s.memory.wait, s.memory.clear) = (std::time::Duration::from_millis(1), std::time::Duration::ZERO);
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let n = |k: usize| 60 + 60 * k;
            let rx: Vec<_> = (0..4).map(|k| add(&mut s, ps[k].clone(), n(k)).0).collect();
            // (the first has ended: its slot is the one the next to come takes)
            with_trials(
                &mut s,
                |s| s.active.len() == 3 && s.free.as_ref().is_some_and(|f| f.contains(&0)),
                |s| match left {
                    "swapped" => {
                        if let Some(f) = s.flight.take() {
                            s.land(f).unwrap();
                        }
                        s.preempt(s.victim(), true, Sent::Room).unwrap();
                        assert_eq!(s.stats.swapped, 1);
                    }
                    "squeezed" => s.squeeze(&Error::of(Kind::OutOfMemory, "out of memory (2)")),
                    _ => s.resize_cache(0.5),
                },
            );
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], n(k)), Finish::Length), "request {k}, {left}, launched ahead {overlap}");
            }
            assert!(s.stats.drafts[2] > 0 && s.stats.preempted > 0, "{left}, launched ahead {overlap}: {:?}, {} sent back", s.stats.drafts, s.stats.preempted);
        }
    }

    /// A prompt that comes while plain steps are timed ends the trial, and the head reads the rows of those that ran: every row once and in order (the fake holds that), a later trial's too, whether the
    /// steps are launched ahead or not. Only a sequence that ends in a trial has its last rows not read.
    #[test]
    fn a_draft_head_reads_the_rows_of_a_trial_that_a_prompt_ends() {
        for overlap in [false, true] {
            let mut f = riding(4, 512, 64, 32);
            (f.head, f.overlap) = (2, overlap);
            let mut s = Sched::new(f, 4).overlapping(overlap).keeping(false);
            (s.pace, s.heads_pace) = (crate::draft::Pace::still(|_| 1e6), crate::draft::HeadPace::still(0.0));
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let mut rx: Vec<_> = ps[..3].iter().map(|p| add(&mut s, p.clone(), 150).0).collect();
            with_trials(&mut s, |_| true, |s| rx.push(add(s, ps[3].clone(), 150).0));
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 150), Finish::Length), "request {k}, launched ahead {overlap}");
            }
            let every: usize = ps.iter().map(|p| p.len() + 149).sum();
            let left = every - s.be.follows.iter().sum::<usize>();
            assert!(left < ps.len() * crate::draft::HeadWorth::TRIAL, "launched ahead {overlap}: {left} of {every} rows not read");
        }
    }

    /// Requests that come, end and are cancelled, sequences swapped out and back, steps that find no GPU memory, caches made another size and failures of the engine, at random (a fixed seed) and most of
    /// them in a trial of plain steps. After each of them and after every round, the rows kept for the draft head (`Trial`) are of sequences that run, in the slots they run in, and the model still holds
    /// them. The head is asked for no row that was not run (`SlotFake::follow` fails there), and every reply is the one the model gives alone, or its beginning where it was cut off.
    #[test]
    fn whatever_happens_in_a_trial_its_rows_are_of_sequences_that_run_in_their_slots() {
        const KINDS: [&str; 7] = ["a request", "a cancel", "a swap", "a squeeze", "a resize", "a step with no memory", "a failure"];
        let holds = |s: &Sched<SlotFake>, seed: u64, after: &str| {
            for &(id, slot, from) in &s.trial.rows {
                let Some(q) = s.active.iter().find(|q| q.id == id && q.pages[..] == [slot]) else {
                    panic!("seed {seed}, after {after}: rows of sequence {id} in slot {slot}, where it does not run");
                };
                let held = (from..q.done).all(|p| s.be.unread.contains(&(slot as usize, p)));
                assert!(from < q.done && held, "seed {seed}, after {after}: rows {from} to {} of slot {slot} are not all held", q.done);
            }
        };
        // (a round, and another trial soon after the last, as in `with_trials`)
        let round = |s: &mut Sched<SlotFake>, over: &mut usize, seed: u64| {
            match s.trial.on() {
                true => *over = 3,
                false if *over > 0 => (*over, s.worth) = (*over - 1, Default::default()),
                false => {}
            }
            if let Err(e) = s.tick() {
                assert!(e.out_of_memory(), "seed {seed}: {e}");
                (s.be.no_memory, s.memory.floor) = (0..0, true);
                s.squeeze(&e);
            }
            holds(s, seed, "a round");
        };
        let (mut in_trial, mut swapped, mut kept) = ([0usize; KINDS.len()], 0, 0);
        for seed in 1..=2000u64 {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut random = |n: usize| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 33) as usize % n
            };
            let (slots, overlap) = (2 + random(4), random(2) == 0);
            let mut f = riding(slots, 512, 64, 32);
            (f.head, f.gaps, f.overlap, f.budget, f.cache_full) = (2, true, overlap, Some(1024), Some(1024));
            (f.host_room, f.load_polls) = (1 << 20, random(4));
            let swap = if random(4) == 0 { SwapMode::Never } else { SwapMode::Always };
            let mut s = Sched::new(f, slots).overlapping(overlap).swapping(swap).keeping(false);
            (s.pace, s.heads_pace) = (crate::draft::Pace::still(|_| 1e6), crate::draft::HeadPace::still(0.0));
            (s.memory.wait, s.memory.clear) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
            let (mut sent, mut over) = (Vec::new(), 0);
            for _ in 0..16 {
                // (three in four wait for a trial some of whose steps have landed)
                for _ in 0..if random(4) > 0 { 24 } else { random(4) } {
                    if s.trial.rows.is_empty() {
                        round(&mut s, &mut over, seed);
                    }
                }
                let trial = !s.trial.rows.is_empty();
                let kind = [0, 0, 0, 0, 1, 2, 2, 3, 4, 5, 6][random(11)];
                match kind {
                    0 => {
                        let (p, n) = (prompt(seed as u32 + sent.len() as u32, 1 + random(80)), 1 + random(120));
                        let (rx, abort) = add(&mut s, p.clone(), n);
                        sent.push((p, n, rx, abort, false));
                    }
                    1 if !sent.is_empty() => {
                        let k = random(sent.len());
                        sent[k].3.store(true, Relaxed);
                        sent[k].4 = true;
                    }
                    2 => {
                        if let Some(f) = s.flight.take() {
                            s.land(f).unwrap();
                        }
                        if !s.active.is_empty() {
                            s.preempt(random(s.active.len()), true, Sent::Room).unwrap();
                        }
                    }
                    3 => {
                        s.memory.floor = true;
                        s.squeeze(&Error::of(Kind::OutOfMemory, "out of memory (2)"));
                    }
                    4 => s.resize_cache([0.5, 1.0][random(2)]),
                    5 => {
                        let next = s.be.steps.len() + 1;
                        s.be.no_memory = next..next + 1;
                    }
                    6 => {
                        s.fail(&Error("a step failed".into()));
                        sent.iter_mut().for_each(|r| r.4 = true);
                    }
                    _ => {}
                }
                in_trial[kind] += trial as usize;
                holds(&s, seed, KINDS[kind]);
            }
            let mut rounds = 0;
            while !s.idle() {
                round(&mut s, &mut over, seed);
                rounds += 1;
                assert!(rounds < 10_000, "seed {seed}: the scheduler does not finish");
            }
            assert_eq!(s.stats.follow_lost, 0, "seed {seed}: rows kept for the head of a sequence that left its slot");
            (swapped, kept) = (swapped + s.stats.swapped, kept + s.stats.drafts[2]);
            for (k, (p, n, rx, _, cut)) in sent.iter().enumerate() {
                let (mut got, mut end) = (Vec::new(), None);
                while let (None, Ok(ev)) = (&end, rx.recv()) {
                    match ev {
                        Ev::Token(t) => got.push(t),
                        Ev::End(e) => end = Some(e),
                        Ev::Lp(_) | Ev::Progress(_) => {}
                    }
                }
                let whole = got.len() == *n && matches!(end, Some(Ok(Finish::Length)));
                assert!(echoed(p, *n).starts_with(&got) && (whole || *cut), "seed {seed}, request {k}: {} of {n} tokens, {end:?}", got.len());
            }
        }
        assert!(in_trial.iter().all(|&n| n > 200) && swapped > 200 && kept > 200, "{in_trial:?} in a trial, {swapped} swapped, {kept} guesses kept");
    }

    /// A check's given guesses (`knowing`) run whatever the steps took: with a row that costs as much as a step of its own nothing the sequences' own text guesses is run, and the same requests, told what
    /// their replies are, have the same guesses run as where a row costs nothing, some kept and some not.
    #[test]
    fn given_guesses_run_whatever_the_steps_took() {
        let ran = |row: f32, told: bool| {
            let mut s = Sched::new(riding(4, 512, 64, 32), 4);
            s.pace = crate::draft::Pace::still(|rows| 1.0 + row * rows as f32);
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            if told {
                s.knowing(ps.iter().map(|p| [&p[..], &echoed(p, 60)].concat()).collect());
            }
            let rx: Vec<_> = ps.iter().map(|p| add_reply(&mut s, p.clone(), reply(60))).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 60), Finish::Length), "request {k}, a row at {row}, told {told}");
            }
            s.stats.drafts
        };
        assert_eq!(ran(100.0, false), [0; 3]);
        let [rounds, drafted, kept] = ran(100.0, true);
        assert!(rounds > 0 && kept > 0 && kept < drafted, "{rounds} rounds, {kept} of {drafted} kept");
        assert_eq!(ran(0.0, true), [rounds, drafted, kept]);
    }

    /// Drafts where steps are launched ahead: a step is launched before the one before it lands while no sequence has a guess worth its rows, and lands first where one has;
    /// the replies are the ones a token a step gives, and both ways ran. With nothing to guess every step but the first is launched ahead, as with no drafts.
    #[test]
    fn drafts_and_steps_launched_ahead_take_turns() {
        for no_draft in [false, true] {
            let mut f = riding(4, 512, 64, 32);
            f.overlap = true;
            let mut s = drafting(f, 4).overlapping(true);
            let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 31, 14 + 5 * k as usize)).collect();
            let ask = || Reply { params: Params { no_draft, ..Params::default() }, ..reply(60) };
            let rx: Vec<_> = ps.iter().map(|p| add_reply(&mut s, p.clone(), ask())).collect();
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (echoed(&ps[k], 60), Finish::Length), "request {k}, no drafts {no_draft}");
            }
            let [rounds, _, kept] = s.stats.drafts;
            assert!(s.be.ahead > 0, "no step launched ahead, no drafts {no_draft}");
            assert_eq!((rounds > 0, kept > 0), (!no_draft, !no_draft), "{rounds} rounds, {kept} kept");
        }
        // (a sequence alone whose step may be a round of its own, `ModelStep::draft`: drafted where the step says it would be, launched ahead where not)
        for would in [true, false] {
            let mut f = SlotFake::new(2, 256, 16);
            (f.drafts, f.one_step, f.batch, f.overlap, f.would) = (3, true, 2, true, would);
            let mut s = Sched::new(f, 2).overlapping(true);
            let p = prompt(5, 9);
            let rx = add(&mut s, p.clone(), 20).0;
            run(&mut s);
            assert_eq!(collect(&rx), (reference(&p, 20), Finish::Length));
            assert_eq!((s.be.rounds > 0, s.be.ahead > 0), (would, !would), "{} rounds, {} ahead", s.be.rounds, s.be.ahead);
        }
    }

    /// A step that lands and one with drafts after it in the same round: the first's tokens are the client's before the second runs, not once it has.
    #[test]
    fn tokens_are_sent_before_a_drafted_step_runs() {
        let mut f = riding(1, 512, 64, 32);
        f.overlap = true;
        let mut s = drafting(f, 1).overlapping(true);
        let p = prompt(31, 14);
        let rx = add(&mut s, p.clone(), 60).0;
        let drafted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (steps, first, mut n) = (drafted.clone(), p.len(), 0);
        s.be.drafting = Some(Box::new(move |at| {
            // (the row's token is the sequence's last: every token up to it, sent by the scheduler's thread for that)
            while n < at + 1 - first {
                match rx.recv_timeout(std::time::Duration::from_secs(5)) {
                    Ok(Ev::Token(_)) => n += 1,
                    Ok(_) => {}
                    Err(e) => panic!("a drafted step runs with {n} of {} tokens sent: {e}", at + 1 - first),
                }
            }
            steps.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }));
        run(&mut s);
        let drafted = drafted.load(std::sync::atomic::Ordering::Relaxed);
        assert!(drafted > 0 && s.be.ahead > 0, "{drafted} drafted steps, {} launched ahead", s.be.ahead);
    }

    /// While a long pass runs the next step is not planned: a request that comes meanwhile is taken in at once and is in the next step, beside the rows. Once the pass has run,
    /// or where no pass of its size was seen before, nothing is waited for.
    #[test]
    fn a_request_that_comes_while_a_long_pass_runs_is_in_the_next_step() {
        let mut s = Sched::new(launching(4, 64, Some(64)), 4).overlapping(true);
        let (a, b) = (prompt(3, 40), prompt(4, 9));
        let ra = add(&mut s, a.clone(), 12).0;
        s.tick().unwrap();
        let used = s.flight.as_ref().expect("a pass in flight").used;
        assert!(used == 40 && s.spare().is_none(), "no pass of its size was seen, and it has run");
        s.be.busy = true;
        assert!(s.spare().is_none());
        s.ahead.pass_took(used, 400_000_000);
        let (tx, rx) = channel();
        tx.send(b.clone()).unwrap();
        let came = s.next_job(&rx).expect("the request sent");
        let rb = add(&mut s, came, 12).0;
        assert!(s.spare().is_some(), "others may come yet");
        s.be.busy = false;
        assert!(s.spare().is_none() && s.next_job(&rx).is_none());
        s.tick().unwrap();
        let next = s.flight.as_ref().expect("the next step");
        assert!(next.rows.len() == 1 && next.picks.len() == 1, "{} rows, {} prompts", next.rows.len(), next.picks.len());
        run(&mut s);
        assert_eq!((collect(&ra).0, collect(&rb).0), (reference(&a, 12), reference(&b, 12)));
    }

    /// A step's time is its own: launched ahead it does not count the step before it, which it waited for.
    #[test]
    fn a_step_launched_ahead_is_timed_from_the_landing_before_it() {
        let mut s = Sched::new(launching(2, 64, None), 2).overlapping(true);
        let rx = add(&mut s, prompt(3, 9), 30).0;
        let t = std::time::Instant::now();
        run(&mut s);
        let all = t.elapsed().as_nanos() as u64;
        assert_eq!(collect(&rx).0.len(), 30);
        assert!(s.be.ahead > 20 && s.stats.decode_ns <= all, "{} launched ahead, {} ns of steps in {all}", s.be.ahead, s.stats.decode_ns);
    }

    /// A prompt read beside rows that carry drafts: the steps hold both within a chunk, the prompt keeps at least half of what the rows leave of it, and every reply is
    /// its own; so with the executor's blocks, a sliding group's among them.
    #[test]
    fn a_prompt_is_read_beside_rows_that_carry_drafts() {
        for paged in [false, true] {
            let mut f = if paged { SlotFake::paged(4, 512, 32, 40) } else { SlotFake::new(4, 512, 32) };
            (f.rides, f.one_step, f.batch) = (24, true, 4);
            let mut s = drafting(f, 4);
            let ps: Vec<Vec<u32>> = [(41, 20), (42, 33), (43, 200), (44, 90)].iter().map(|&(k, n)| prompt(k, n)).collect();
            let mut rx: Vec<_> = ps[..2].iter().map(|p| add(&mut s, p.clone(), 120).0).collect();
            for _ in 0..40 {
                s.tick().unwrap();
            }
            rx.extend(ps[2..].iter().map(|p| add(&mut s, p.clone(), 40).0));
            let from = s.be.stepped.len();
            run(&mut s);
            for ((p, r), n) in ps.iter().zip(&rx).zip([120, 120, 40, 40]) {
                assert_eq!(collect(r), (echoed(p, n), Finish::Length), "paged {paged}");
            }
            let beside: Vec<_> = s.be.stepped[from..].iter().filter(|x| x.1 > 0).collect();
            assert!(beside.iter().any(|x| x.0 > 4), "no step had drafts beside a prompt: {beside:?}");
            assert!(beside.iter().all(|x| x.0 <= 4 + 14), "{beside:?}");
        }
    }

    /// A drafted request that ends inside a round's kept drafts: at a stop token (the tokens the round kept after it not sent), at its length, and cancelled in the
    /// middle of it all, with others decoding beside; what the slot held past the end is gone, and a next request in it, or a turn that goes on in it, is its own.
    #[test]
    fn a_drafted_sequence_ends_inside_its_drafts_and_leaves_its_slot_as_a_plain_one() {
        let mut f = riding(3, 512, 64, 24);
        f.keeps = true;
        let mut s = drafting(f, 3);
        let ps: Vec<Vec<u32>> = (0..3).map(|k| prompt(k + 51, 17 + 4 * k as usize)).collect();
        for stop in 20..32 {
            let full = echoed(&ps[0], 60);
            let rx = add_reply(&mut s, ps[0].clone(), Reply { stop_ids: vec![full[stop]], ..reply(60) });
            let (cancelled, abort) = add(&mut s, ps[1].clone(), 200);
            let long = add(&mut s, ps[2].clone(), stop).0;
            for _ in 0..stop / 4 {
                s.tick().unwrap();
            }
            abort.store(true, Relaxed);
            run(&mut s);
            let first = full.iter().position(|&t| t == full[stop]).unwrap();
            assert_eq!(collect(&rx), (full[..first].to_vec(), Finish::Stop));
            assert_eq!(collect(&long), (echoed(&ps[2], stop), Finish::Length));
            let (got, end) = collect(&cancelled);
            assert!(end == Finish::Stopped && got[..] == echoed(&ps[1], 200)[..got.len()], "{got:?} {end:?}");
            // (a turn that goes on where the drafted one ended: the kept slot holds its tokens and no draft's)
            let next: Vec<u32> = [&ps[0][..], &full[..first], &prompt(stop as u32, 6)[..]].concat();
            let rx = add(&mut s, next.clone(), 30).0;
            run(&mut s);
            assert_eq!(collect(&rx), (echoed(&next, 30), Finish::Length));
        }
        assert!(s.stats.hit > 0 && s.stats.drafts[2] > 0);
    }

    /// A cache with room for every reply and no more: guesses take room only where some is left, so none is sent back to wait for them. With too little, the
    /// sequences sent back run again to their own replies, drafted or not; so on shared pages, where a guess has the places of the sequence's last page.
    #[test]
    fn drafts_take_no_room_a_sequence_needs() {
        let ps: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 61, 13 + 7 * k as usize)).collect();
        let fits: usize = ps.iter().map(|p| (p.len() + 70).div_ceil(PAGE) * PAGE).sum();
        for (budget, waits) in [(fits, false), (fits / 2, true)] {
            let mut f = riding(4, 512, 64, 32);
            f.budget = Some(budget);
            let mut s = drafting(f, 4);
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 70).0).collect();
            run(&mut s);
            for (p, r) in ps.iter().zip(&rx) {
                assert_eq!(collect(r), (echoed(p, 70), Finish::Length), "budget {budget}");
            }
            assert_eq!(s.stats.preempted > 0, waits, "budget {budget}: {} sent back", s.stats.preempted);
            assert!(s.stats.drafts[2] > 0);
        }
        for pages in [40, 14] {
            let mut f = Fake::new(pages, 64);
            (f.rides, f.one_step, f.batch) = (32, true, 4);
            let mut s = drafting(f, 4);
            let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 70).0).collect();
            run(&mut s);
            for (p, r) in ps.iter().zip(&rx) {
                assert_eq!(collect(r), (echoed(p, 70), Finish::Length), "{pages} pages");
            }
            assert!(s.stats.drafts[2] > 0);
        }
    }

    /// Sampled requests drafted beside each other: each row's token is drawn as a step's is, so a seed gives the reply it gives with no drafts, token for token.
    #[test]
    fn a_seed_gives_the_reply_it_gives_with_no_drafts() {
        let ps: Vec<Vec<u32>> = (0..3).map(|k| prompt(k + 71, 15 + 6 * k as usize)).collect();
        let runs: Vec<Vec<(Vec<u32>, Finish)>> = [true, false]
            .map(|plain| {
                let mut s = drafting(riding(3, 512, 64, 24), 3);
                let ask = |k: u64| Reply { params: Params { temperature: 4.0, top_k: 2, seed: k + 1, no_draft: plain, ..Params::default() }, ..reply(80) };
                let rx: Vec<_> = ps.iter().zip(0..).map(|(p, k)| add_reply(&mut s, p.clone(), ask(k))).collect();
                run(&mut s);
                assert_eq!(s.stats.drafts[2] > 0, !plain);
                rx.iter().map(collect).collect()
            })
            .into();
        assert_eq!(runs[0], runs[1]);
        assert!(runs[0].iter().zip(&ps).any(|(r, p)| r.0 != echoed(p, 80)), "some draws are not the largest");
    }

    /// A sequence whose guesses keep missing falls silent: its text has the same two tokens again and again and another one after them each time, so every third
    /// token has a guess and none is right. After some tens of them no step carries its drafts, though it is looked up still; and one beside it that says again
    /// what it read is drafted all the while. Where a row costs what a step does, neither is.
    #[test]
    fn a_sequence_whose_drafts_keep_missing_falls_silent() {
        for dear in [false, true] {
            let mut s = drafting(riding(2, 1024, 64, 16), 2);
            // (a row for some twentieth of a step)
            let row = if dear { 1.0 } else { 0.05 };
            s.pace = crate::draft::Pace::still(|rows| 1.0 + row * rows as f32);
            let misses: Vec<u32> = (0..80u32).flat_map(|k| [1991, 1992, 1100 + k]).collect();
            s.be.says = Some((misses[0], misses[8..].to_vec()));
            let missing = add(&mut s, misses[..8].to_vec(), 200).0;
            let mut carried = Vec::new();
            for step in 0..90 {
                s.tick().unwrap();
                carried.push((step, s.stats.drafts));
            }
            let [rounds, _, _] = s.stats.drafts;
            assert_eq!(rounds > 0, !dear, "{carried:?}");
            let last = carried.iter().rev().find(|c| c.1[0] < rounds).map_or(0, |c| c.0);
            assert!(last < 60, "drafts run at step {last} still: {carried:?}");
            let copies = add(&mut s, prompt(33, 20), 100).0;
            run(&mut s);
            assert_eq!(collect(&missing), (misses[8..208].to_vec(), Finish::Length));
            assert_eq!(collect(&copies), (echoed(&prompt(33, 20), 100), Finish::Length));
            assert_eq!(s.stats.drafts[2] > 20, !dear, "{:?}", s.stats.drafts);
        }
    }

    /// #179: with fewer GPU slots for LoRA adapters than the adapters the requests ask for (`ModelStep::adapter_slots`, vLLM's `max_loras`), the
    /// scheduler lets in no request whose adapter would take the running sequences past the slots: it waits, and a request behind it whose adapter is
    /// running already, or the base model's, goes first. Every reply is the one it gives alone, and never more adapters run at once than the slots; with
    /// no bound the same requests run with every adapter at once.
    #[test]
    fn a_request_whose_adapter_would_pass_the_slots_waits_and_those_that_fit_go_first() {
        for slots in [Some(2), None] {
            let mut f = SlotFake::new(6, 256, 16);
            f.batch = 6;
            f.adapter_slots = Some(slots.unwrap_or(6));
            let mut s = Sched::new(f, 6);
            // (adapters 1, 2, 3, the base, and again: with two slots the third adapter's requests wait while 1 and 2 run, those behind them go)
            let asked = [1u32, 2, 3, 0, 1, 2, 3, 0];
            let ps: Vec<Vec<u32>> = (0..asked.len()).map(|k| prompt(k as u32 + 3, 5 + 3 * k)).collect();
            let rx: Vec<_> = asked.iter().zip(&ps).map(|(&a, p)| add_reply(&mut s, p.clone(), Reply { adapter: a, ..reply(12 + a as usize) })).collect();
            s.tick().unwrap();
            if slots.is_some() {
                // (after the first round: adapter 3's two requests wait, the five others run)
                let waiting: Vec<u32> = s.waiting.iter().map(|w| w.reply.adapter).collect();
                assert_eq!(waiting, [3, 3], "{slots:?}");
            }
            run(&mut s);
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (reference(&ps[k], 12 + asked[k] as usize), Finish::Length), "request {k}");
            }
            assert_eq!(s.be.adapters_most, slots.unwrap_or(3), "{slots:?}");
        }
    }

    /// #179: a steady stream of requests for the two adapters that hold the two slots does not keep a request for a third adapter waiting for ever. Once
    /// it has waited past the admission's aging bound (0 here), no new sequence of another adapter is let in: those running end, a slot drains, and it
    /// runs; base model requests go on meanwhile. Without the bound it waited all 200 rounds.
    #[test]
    fn a_stream_for_the_running_adapters_does_not_keep_another_adapter_waiting() {
        let rt = Context::new();
        rt.admission.set(crate::ops::Admission { aging: std::time::Duration::ZERO, ..Default::default() }).unwrap();
        let mut f = SlotFake::new(7, 256, 16);
        f.batch = 7;
        f.adapter_slots = Some(2);
        let mut s = Sched::new(f, 7);
        s.set_context(rt);
        let mut rx = Vec::new();
        let mut n = 0u32;
        let mut more = |s: &mut Sched<SlotFake>, a: u32, rx: &mut Vec<Receiver<Ev>>| {
            n += 1;
            // (lengths of 10 to 30 tokens: the sequences of one adapter end at different rounds, so one of them is always running)
            rx.push(add_reply(s, prompt(n, 6), Reply { adapter: a, ..reply(10 + (n as usize * 7) % 21) }));
        };
        for _ in 0..3 {
            more(&mut s, 1, &mut rx);
            more(&mut s, 2, &mut rx);
        }
        s.tick().unwrap();
        more(&mut s, 3, &mut rx);
        more(&mut s, 0, &mut rx);
        let mut admitted = None;
        for round in 0..200 {
            // (always two waiting for each of the running adapters)
            for a in [1, 2] {
                while s.waiting.iter().filter(|w| w.reply.adapter == a).count() < 2 {
                    more(&mut s, a, &mut rx);
                }
            }
            s.tick().unwrap();
            if !s.waiting.iter().any(|w| w.reply.adapter == 3) {
                admitted = Some(round);
                break;
            }
        }
        let round = admitted.expect("the third adapter's request was never let in");
        assert!(round <= 40, "let in after {round} rounds");
        assert_eq!(s.be.adapters_most, 2);
        run(&mut s);
        for r in &rx {
            assert_eq!(collect(r).1, Finish::Length);
        }
    }

    /// #179, the review of #1186: a client that cycles through more adapters than the GPU's slots does not hold up another's base model requests. Each
    /// copy the loader makes takes 10 passes off the step's thread (`Lora::ready`, `poll`): the requests that wait for theirs are held and the sequences
    /// running step on, so a base sequence waits 3 passes at most between two of its own (the cycling requests' prompt passes between). An adapter stays 20 passes in its slot once
    /// put there, so the slots change at most twice in 20 passes. Before, the copy was made on the step's thread as the request was let in: the passes
    /// stood 10 ticks a copy and the base sequences' gaps were 11 and more.
    #[test]
    fn a_client_cycling_adapters_does_not_hold_up_the_base_models_requests() {
        let mut f = SlotFake::new(6, 256, 16);
        f.batch = 6;
        (f.adapter_slots, f.load_time, f.hold) = (Some(2), 10, 20);
        let mut s = Sched::new(f, 6);
        let base: Vec<_> = (0..2).map(|k| add_reply(&mut s, prompt(k + 1, 6), reply(150))).collect();
        let mut rx = Vec::new();
        let mut n = 0u32;
        for _ in 0..200 {
            while s.waiting.iter().filter(|w| w.reply.adapter > 0).count() < 3 {
                n += 1;
                rx.push(add_reply(&mut s, prompt(100 + n, 4), Reply { adapter: n % 8 + 1, ..reply(2) }));
            }
            s.tick().unwrap();
        }
        let (gap, clock, switches) = (s.be.base_gap, s.be.clock, s.be.switches);
        assert!(gap <= 3, "a base sequence waited {gap} passes");
        assert!(switches as u64 <= 2 + 2 * clock / 20, "{switches} copies into the slots in {clock} passes");
        assert!(switches >= 4, "the cycling client's requests ran: {switches} copies");
        // (the fake's loader keeps time by passes, and with nothing running none pass: the rest are let in with their copies made at once and no hold)
        (s.be.load_time, s.be.hold) = (0, 0);
        run(&mut s);
        for r in base.iter().chain(&rx) {
            assert_eq!(collect(r).1, Finish::Length);
        }
    }

    /// An embedding request's inputs and those of the requests after it share passes (`Sched::embed_round`): with a wait of 0, each pass takes the oldest
    /// inputs in order, as many as the step's pass takes (4 inputs, 64 tokens here), and each request is answered once its inputs' rows are all there, each
    /// row the input's alone; with a wait, a lone input is not due until it has waited it, and inputs that fill a pass are due at once.
    #[test]
    fn embedding_inputs_share_passes() {
        let mut f = Fake::new(64, 32);
        f.embed_room = (4, 64);
        let mut s = Sched::new(f, 2);
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { embed_wait: std::time::Duration::ZERO, ..Default::default() }).unwrap();
        s.set_context(rt);
        let ask = |s: &mut Sched<Fake>, inputs: Vec<Vec<u32>>| {
            let (out, back) = std::sync::mpsc::channel();
            s.embed(Embed { inputs, images: Vec::new(), both_ways: true, out, pool: None });
            back
        };
        let input = |k: u32, n: usize| (0..n as u32).map(|i| (k * 7 + i) % 50 + 1).collect::<Vec<u32>>();
        let reqs = [vec![input(1, 5), input(2, 3)], vec![input(3, 4), input(4, 9), input(5, 2)], vec![input(6, 6)]];
        let backs: Vec<_> = reqs.iter().map(|r| ask(&mut s, r.clone())).collect();
        assert_eq!(s.embed_due(), Some(std::time::Duration::ZERO));
        assert!(s.embed_round() && s.embed_round() && !s.embed_round());
        assert_eq!(s.be.embed_passes, vec![4, 2]);
        // (an input with images runs in a pass of its own, its images with it; the inputs before and after it share theirs)
        let picture = Arc::new(crate::vision::Image::made_up(1, 4, 4));
        let (out, back) = std::sync::mpsc::channel();
        let five = [&reqs[1][..], &reqs[0][..]].concat();
        s.be.embed_passes.clear();
        s.embed(Embed { inputs: five.clone(), images: vec![vec![], vec![], vec![picture.clone(), picture], vec![], vec![]], both_ways: true, out, pool: None });
        while s.embed_round() {}
        assert_eq!(s.be.embed_passes, vec![2, 1, 2]);
        let seen = |i: usize| hidden_of(&five[i], true).into_iter().map(|x| if i == 2 { x + 2.0 } else { x }).collect::<Vec<_>>();
        assert_eq!(back.try_recv().unwrap().unwrap(), (0..5).map(seen).collect::<Vec<_>>());
        for (r, b) in reqs.iter().zip(&backs) {
            let rows = b.try_recv().unwrap().unwrap();
            assert_eq!(rows, r.iter().map(|t| hidden_of(t, true)).collect::<Vec<_>>());
        }
        // (#1443: with a pooling, each input's rows are made into what is kept of them once, as their pass gives them, and the request is answered with
        // those; a pooling that fails ends its own request and no other)
        let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let pooled = |s: &mut Sched<Fake>, inputs: Vec<Vec<u32>>, fail: Option<usize>| {
            let (out, back) = std::sync::mpsc::channel();
            let log = seen.clone();
            let pool: Pool = Box::new(move |i, rows: Vec<f32>| {
                log.lock().unwrap().push((i, rows.len()));
                if fail == Some(i) {
                    Err(Error("no pooling".into()))
                } else {
                    Ok(vec![i as f32, rows.len() as f32])
                }
            });
            s.embed(Embed { inputs, images: Vec::new(), both_ways: true, out, pool: Some(pool) });
            back
        };
        let (good, bad, plain) = (pooled(&mut s, reqs[1].clone(), None), pooled(&mut s, reqs[0].clone(), Some(1)), ask(&mut s, reqs[2].clone()));
        while s.embed_round() {}
        let width = |t: &Vec<u32>| hidden_of(t, true).len() as f32;
        assert_eq!(good.try_recv().unwrap().unwrap(), reqs[1].iter().enumerate().map(|(i, t)| vec![i as f32, width(t)]).collect::<Vec<_>>());
        assert!(bad.try_recv().unwrap().unwrap_err().msg.contains("no pooling"));
        assert_eq!(plain.try_recv().unwrap().unwrap(), vec![hidden_of(&reqs[2][0], true)]);
        let mut calls = seen.lock().unwrap().clone();
        calls.sort_unstable();
        calls.dedup();
        assert_eq!(calls.len(), seen.lock().unwrap().len(), "each input pooled once");
        s.be.embed_passes.clear();
        s.be.embed_passes.extend([4, 2]);
        // (a wait: one input waits it out; four fill a pass at once)
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { embed_wait: std::time::Duration::from_millis(200), ..Default::default() }).unwrap();
        s.set_context(rt);
        let one = ask(&mut s, vec![input(7, 3)]);
        assert!(s.embed_due().is_some_and(|d| d > std::time::Duration::from_millis(100)) && !s.embed_round());
        let more = ask(&mut s, vec![input(8, 3), input(9, 3), input(10, 3)]);
        assert_eq!(s.embed_due(), Some(std::time::Duration::ZERO));
        assert!(s.embed_round());
        assert_eq!(s.be.embed_passes[2..], [4]);
        assert_eq!(one.try_recv().unwrap().unwrap(), vec![hidden_of(&input(7, 3), true)]);
        assert_eq!(more.try_recv().unwrap().unwrap().len(), 3);
        // (an input longer than a pass's tokens runs alone; a pass that fails answers each request it held with the error, and the rest wait on)
        let long = ask(&mut s, vec![input(11, 70)]);
        assert!(s.embed_round());
        assert!(long.try_recv().unwrap().unwrap_err().msg.contains("a pass holds"));
        assert!(!s.embeds_waiting());
    }

    /// A pass of several inputs that fails is run again an input at a time, and the error goes to the request whose input fails alone: of four requests
    /// of one input each, the third's failing, three are answered with their rows alone and the third with its error, in one pass of four and four of one.
    /// Where every pass fails (the engine's own fault) each request gets the error and the queue ends, in the same five passes.
    #[test]
    fn a_failing_input_fails_its_own_request_alone() {
        for every in [false, true] {
            let mut f = Fake::new(64, 32);
            (f.embed_room, f.embed_fails) = ((4, 64), Some(if every { u32::MAX } else { 33 }));
            let mut s = Sched::new(f, 2);
            let rt = crate::runtime::context::Context::new();
            rt.admission.set(crate::ops::Admission { embed_wait: std::time::Duration::ZERO, ..Default::default() }).unwrap();
            s.set_context(rt);
            let inputs = [vec![3u32, 4], vec![5, 6, 7], vec![8, 33, 9], vec![10]];
            let backs: Vec<_> = inputs
                .iter()
                .map(|t| {
                    let (out, back) = std::sync::mpsc::channel();
                    s.embed(Embed { inputs: vec![t.clone()], images: Vec::new(), both_ways: true, out, pool: None });
                    back
                })
                .collect();
            assert!(s.embed_round());
            assert!(!s.embeds_waiting() && !s.embed_round(), "the queue ends");
            assert_eq!(s.be.embed_passes, vec![4, 1, 1, 1, 1]);
            for (k, (t, b)) in inputs.iter().zip(&backs).enumerate() {
                match (every || k == 2, b.try_recv().unwrap()) {
                    (true, Err(e)) => assert!(e.msg.contains("the made-up model fails"), "{e}"),
                    (false, Ok(rows)) => assert_eq!(rows, vec![hidden_of(t, true)]),
                    (want, got) => panic!("request {k}: an error {want}, got {got:?}"),
                }
            }
        }
    }

    /// Embedding passes and the rounds of the sequences that run take turns (`embed_round`, then `tick`, as the engine's thread runs them): a stream of
    /// embedding requests that never ends does not hold a reply back (it gets a token every round), and the reply does not hold the requests back (each
    /// is answered within the rounds it takes its passes).
    #[test]
    fn embedding_passes_and_replies_take_turns() {
        let mut f = Fake::new(64, 32);
        f.embed_room = (2, 32);
        let mut s = Sched::new(f, 2);
        let rt = crate::runtime::context::Context::new();
        rt.admission.set(crate::ops::Admission { embed_wait: std::time::Duration::ZERO, ..Default::default() }).unwrap();
        s.set_context(rt);
        let (rx, _) = add(&mut s, prompt(3, 6), 40);
        let mut answered = 0;
        let mut waiting = std::collections::VecDeque::new();
        for k in 0..60u32 {
            let (out, back) = std::sync::mpsc::channel();
            s.embed(Embed { inputs: vec![vec![k % 40 + 1, 5], vec![7, k % 30 + 2], vec![9]], images: Vec::new(), both_ways: false, out, pool: None });
            waiting.push_back(back);
            s.embed_round();
            s.tick().unwrap();
            while waiting.front().is_some_and(|b: &std::sync::mpsc::Receiver<_>| matches!(b.try_recv(), Ok(Ok(_)))) {
                waiting.pop_front();
                answered += 1;
            }
        }
        // (the reply's 40 tokens came within 41 rounds, every pass of embeddings between them)
        let (toks, fin) = collect(&rx);
        assert_eq!((toks, fin), (reference(&prompt(3, 6), 40), Finish::Length));
        assert!(answered >= 25, "{answered} embedding requests answered beside the reply");
        assert!(s.be.embed_passes.iter().all(|&n| n <= 2) && s.be.embed_passes.len() >= 55, "{:?}", s.be.embed_passes);
    }

    /// What the one step is for: while a long prompt comes in, every sequence that is decoding still gets a token every round (the prompt's chunk rides in their step, as many tokens as the
    /// budget beside them), and the prompt takes the rounds its length over that budget asks, with no decode step between its chunks to wait for.
    #[test]
    fn a_prompt_runs_in_the_steps_of_the_sequences_that_decode() {
        let mut f = SlotFake::new(4, 4096, 64);
        (f.one_step, f.batch, f.beside) = (true, 4, Some(16));
        let mut s = Sched::new(f, 4);
        let rx: Vec<_> = (0..3).map(|k| add(&mut s, prompt(k + 1, 8), 400).0).collect();
        // (the three prompts in one step of prompts alone, then a few steps of their rows)
        for _ in 0..4 {
            s.tick().unwrap();
        }
        assert_eq!(s.be.stepped[0], (0, 24));
        assert!(s.be.stepped[1..].iter().all(|&st| st == (3, 0)), "{:?}", s.be.stepped);
        let from = s.be.stepped.len();
        let late = add(&mut s, prompt(9, 100), 5).0;
        // 100 tokens at 16 a step: 7 steps, each with the three rows; the 8th has its first decode row with theirs
        for _ in 0..8 {
            s.tick().unwrap();
        }
        assert_eq!(s.be.stepped[from..], [(3, 16), (3, 16), (3, 16), (3, 16), (3, 16), (3, 16), (3, 4), (4, 0)]);
        assert_eq!(s.stats.both, 7);
        run(&mut s);
        assert_eq!(collect(&late), (reference(&prompt(9, 100), 5), Finish::Length));
        for (k, r) in rx.iter().enumerate() {
            assert_eq!(collect(r), (reference(&prompt(k as u32 + 1, 8), 400), Finish::Length));
        }
    }

    /// A counted reply's submission with its count (`Params::counted`) and its stop flag.
    fn add_counted(s: &mut Sched<Fake>, p: Vec<u32>, max_new: usize) -> (Receiver<Ev>, Arc<std::sync::atomic::AtomicUsize>, Arc<AtomicBool>) {
        let counted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (tx, rx) = channel();
        let abort = Arc::new(AtomicBool::new(false));
        let mut r = reply(max_new);
        r.params.counted = Some(counted.clone());
        s.submit(Submit {
            prompt: p,
            reply: r,
            out: tx,
            abort: abort.clone(),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        (rx, counted, abort)
    }

    /// The hang of a platform route's test under load (the scheduler's thread ended by a panic, its requests waiting for ever): a counted reply's count,
    /// which its request's thread moves at any time, was read once to give the step's rows their room and again to choose the rows, so a count that came
    /// between let in a row with no room for its token (a page past its pages). The count is now read once a step: a count that comes between the two
    /// is seen at the next step. Here it comes there, in the plain decode step and in the round as one step, and the reply is whole.
    #[test]
    fn a_count_that_comes_between_a_steps_room_and_its_rows_adds_no_row() {
        for one_step in [false, true] {
            let mut f = Fake::new(64, 32);
            f.one_step = one_step;
            let mut s = Sched::new(f, 4);
            let (rx, counted, _abort) = add_counted(&mut s, prompt(3, 15), 120);
            // (a token counted at every second step, between the rows' room and the rows: the reply waits for its count at most steps, and the count that
            // lets it go on comes there)
            let (c, mut k) = (counted.clone(), 0);
            s.between = Some(Box::new(move || {
                k += 1;
                if k % 2 == 0 {
                    c.fetch_add(1, std::sync::atomic::Ordering::Release);
                }
            }));
            run(&mut s);
            assert_eq!(collect(&rx), (reference(&prompt(3, 15), 120), Finish::Length), "one_step {one_step}");
        }
    }

    /// A counted reply whose count never comes (its request's thread gone or stuck: nothing else will count its tokens) is ended with an error once it has
    /// waited `held_most`, its place given back, and the scheduler is idle: before, it waited for ever, and the scheduler's rounds with it. A reply beside
    /// it is whole.
    #[test]
    fn a_counted_reply_whose_count_never_comes_is_ended() {
        for one_step in [false, true] {
            let mut f = Fake::new(64, 32);
            f.one_step = one_step;
            let mut s = Sched::new(f, 4);
            s.held_most = std::time::Duration::from_millis(50);
            let (rx, _counted, _abort) = add_counted(&mut s, prompt(4, 8), 400);
            let (other, _) = add(&mut s, prompt(5, 8), 40);
            let t = std::time::Instant::now();
            while !s.idle() && t.elapsed() < std::time::Duration::from_secs(10) {
                s.tick().unwrap();
            }
            assert!(s.idle(), "one_step {one_step}: still waiting after {:?}", t.elapsed());
            assert_eq!(collect(&other), (reference(&prompt(5, 8), 40), Finish::Length), "one_step {one_step}");
            // (the events come through the scheduler's sender thread: read until the end, which may come after the scheduler is idle)
            let mut evs: Vec<Ev> = Vec::new();
            while let Ok(e) = rx.recv_timeout(std::time::Duration::from_secs(10)) {
                let end = matches!(e, Ev::End(_));
                evs.push(e);
                if end {
                    break;
                }
            }
            let made = evs.iter().filter(|e| matches!(e, Ev::Token(_))).count();
            let end = match evs.last() {
                Some(Ev::End(Err(e))) => e.msg.clone(),
                _ => String::new(),
            };
            assert!(made == AHEAD && end.contains("were not counted"), "one_step {one_step}: {made} tokens, the end: {end:?}");
        }
    }

    /// A counted reply (`Params::counted`, a budget's meter) is made no more than `AHEAD` tokens ahead of its count, in the plain decode step and in the
    /// round as one step, while a reply beside it goes on; it goes on as the count comes, and stops at once where its stop is set while it waits.
    #[test]
    fn a_counted_reply_is_made_no_more_than_ahead_of_its_count() {
        for one_step in [false, true] {
            let mut f = Fake::new(64, 32);
            f.one_step = one_step;
            let mut s = Sched::new(f, 4);
            let counted = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let (tx, rx) = channel();
            let abort = Arc::new(AtomicBool::new(false));
            let mut r = reply(400);
            r.params.counted = Some(counted.clone());
            s.submit(Submit {
                prompt: prompt(1, 8),
                reply: r,
                out: tx,
                abort: abort.clone(),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            let (other, _) = add(&mut s, prompt(2, 8), 400);
            let made = |s: &Sched<Fake>, k: usize| s.active.iter().map(|q| q.generated).nth(k).unwrap_or(usize::MAX);
            for _ in 0..20 {
                s.tick().unwrap();
            }
            assert_eq!(made(&s, 0), AHEAD, "one_step {one_step}: made before any is counted");
            assert!(made(&s, 1) >= 15, "one_step {one_step}: the other goes on: {}", made(&s, 1));
            counted.store(3, std::sync::atomic::Ordering::Release);
            for _ in 0..20 {
                s.tick().unwrap();
            }
            assert_eq!(made(&s, 0), 3 + AHEAD, "one_step {one_step}: made as the count comes");
            abort.store(true, Relaxed);
            for _ in 0..3 {
                s.tick().unwrap();
            }
            assert_eq!(s.active.len(), 1, "one_step {one_step}: the stopped one ends while it waits");
            drop(other);
            run(&mut s);
            let (tokens, end) = collect(&rx);
            assert_eq!((tokens, end), (reference(&prompt(1, 8), 3 + AHEAD), Finish::Stopped), "one_step {one_step}");
        }
    }

    /// The cache's size in blocks, as a router's index of it is sized (`glyd_cache_config_info`): the pages, or what the rooms hold together, never the rooms' count.
    #[test]
    fn the_cache_says_its_size_in_blocks() {
        let fig = crate::ops::figures();
        // (the gauges are the process's, and the other tests' schedulers write them too: written again just before each read, until a read sees its own)
        let s = Sched::new(SlotFake::new(3, 4096, 16), 3);
        assert!((0..1000).any(|_| {
            s.gauges();
            fig.kv_blocks.load(Relaxed) == 3 * 256
        }));
        let s = Sched::new(Fake::new(77, 32), 4);
        assert!((0..1000).any(|_| {
            s.gauges();
            fig.kv_blocks.load(Relaxed) == 77
        }));
    }

    /// The metrics see what a sequence did: its first token and the gaps after it, its tokens, how it ended, and the cache's pages while it holds some (the counters are the process's, other tests add to them: at least these).
    #[test]
    fn a_sequence_is_counted_in_the_metrics() {
        use crate::ops;
        let fig = ops::figures();
        let (first, gaps, whole) = (fig.ttft.count(), fig.token_gap.count(), fig.request_time.count());
        let mut s = Sched::new(Fake::new(64, 32), 4);
        let (rx, _) = add(&mut s, prompt(2, 20), 6);
        s.tick().unwrap();
        // (the gauges are the process's, and the other tests' schedulers write them too: this one's written again just before it is read, until a read sees its own)
        let seen = (0..1000).any(|_| {
            s.gauges();
            fig.kv_pages.load(Relaxed) >= 64 && fig.kv_pages_held.load(Relaxed) > 0
        });
        assert!(seen, "the sequence holds pages while it runs");
        run(&mut s);
        let (tokens, f) = collect(&rx);
        assert_eq!((tokens.len(), f), (6, Finish::Length));
        assert!(fig.ttft.count() > first, "the first token was not counted");
        assert!(fig.token_gap.count() >= gaps + 5, "the gaps of the five tokens after the first were not counted");
        assert!(fig.request_time.count() > whole, "the end was not counted");
        let text = ops::render(&ops::State { model: "m", ready: true, life: &ops::Life::default(), engine: true });
        assert!(text.contains("glyd_sequences_finished_total{reason=\"length\"} "), "{text}");
        // a request that is asked to end before it runs is counted as stopped
        let (rx, abort) = add(&mut s, prompt(3, 20), 6);
        abort.store(true, Relaxed);
        run(&mut s);
        assert_eq!(collect(&rx).1, Finish::Stopped);
    }

    /// With a collector configured, a sequence run on the scheduler comes out of it as a request span with its queue, prompt pass and decode beneath (the process's exporter is the test's own collector: other
    /// tests' sequences send spans there too, so the sequence is found by its prompt's length).
    #[test]
    fn a_sequence_is_traced_to_a_local_collector() {
        use crate::otel;
        let col = otel::testing::installed();
        let _ = crate::runtime::context::Context::process().figures.model.set("fake/model".into());
        let mut s = Sched::new(Fake::new(64, 32), 4);
        // another request with a prompt as long goes first: a request is found by its name, as the tests beside this one send their spans to the same collector
        let (other, _) = add(&mut s, prompt(4, 57), 9);
        run(&mut s);
        assert_eq!(collect(&other).0.len(), 9);
        let named = otel::Caller { request: Some("sched-trace-1".into()), ..otel::Caller::default() };
        let (rx, _) = otel::with_caller(Some(named), || add(&mut s, prompt(5, 57), 6));
        run(&mut s);
        let (tokens, f) = collect(&rx);
        assert_eq!((tokens.len(), f), (6, Finish::Length));
        otel::flush(std::time::Duration::from_secs(5));
        let all: Vec<serde_json::Value> = col
            .bodies
            .lock()
            .unwrap()
            .iter()
            .flat_map(|(b, _)| serde_json::from_str::<serde_json::Value>(b).unwrap()["resourceSpans"][0]["scopeSpans"][0]["spans"].as_array().unwrap().clone())
            .collect();
        let attr = |sp: &serde_json::Value, k: &str| sp["attributes"].as_array().and_then(|a| a.iter().find(|x| x["key"] == k).map(|x| x["value"].clone()));
        let root = all
            .iter()
            .find(|sp| sp["name"] == "glyd.request" && attr(sp, "gen_ai.request.id").is_some_and(|v| v["stringValue"] == "sched-trace-1"))
            .expect("the sequence's request span");
        let of = |k: &str| attr(root, k).unwrap();
        assert_eq!(
            (of("glyd.prompt_tokens")["intValue"].as_str(), of("glyd.generated_tokens")["intValue"].as_str(), of("glyd.finish_reason")["stringValue"].as_str()),
            (Some("57"), Some("6"), Some("length"))
        );
        let parts: Vec<&str> =
            all.iter().filter(|sp| sp["traceId"] == root["traceId"] && sp["parentSpanId"] == root["spanId"]).map(|sp| sp["name"].as_str().unwrap()).collect();
        assert_eq!(parts, ["glyd.queue", "glyd.prefill", "glyd.decode"], "{parts:?}");
        // the parts end where the next begins, inside the whole
        let t = |sp: &serde_json::Value, k: &str| sp[k].as_str().unwrap().parse::<u64>().unwrap();
        let kids: Vec<_> = all.iter().filter(|sp| sp["parentSpanId"] == root["spanId"]).collect();
        assert!(t(kids[0], "startTimeUnixNano") >= t(root, "startTimeUnixNano") && t(kids[2], "endTimeUnixNano") <= t(root, "endTimeUnixNano"));
        assert_eq!((t(kids[0], "endTimeUnixNano"), t(kids[1], "endTimeUnixNano")), (t(kids[1], "startTimeUnixNano"), t(kids[2], "startTimeUnixNano")));
    }

    #[test]
    fn the_first_token_goes_out_before_the_decode_step_of_its_round() {
        let mut be = Fake::new(64, 32);
        be.decode_delay = std::time::Duration::from_millis(400);
        let mut s = Sched::new(be, 4);
        let (rx, _) = add(&mut s, prompt(1, 20), 3);
        let t0 = std::time::Instant::now();
        let first = std::thread::spawn(move || (rx.recv().expect("a first token"), t0.elapsed(), rx));
        run(&mut s);
        let (ev, at, rx) = first.join().unwrap();
        assert!(matches!(ev, Ev::Token(_)));
        assert!(at < std::time::Duration::from_millis(300), "the first token came {at:?} after the request: it waited for a decode step");
        let (rest, f) = collect(&rx);
        assert_eq!(rest.len(), 2);
        assert_eq!(f, Finish::Length);
    }

    #[test]
    fn sequences_together_as_each_alone() {
        let mut s = Sched::new(Fake::new(64, 32), 8);
        let prompts: Vec<Vec<u32>> = (0..8).map(|k| prompt(k, 5 + 13 * k as usize)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 40).0).collect();
        run(&mut s);
        for (p, rx) in prompts.iter().zip(&rxs) {
            let (got, f) = collect(rx);
            assert_eq!(got, reference(p, 40));
            assert_eq!(f, Finish::Length);
        }
        // every page is back (the full ones cached, the rest cleared)
        assert_eq!(s.available(), 64);
    }

    /// A scheduler on pages runs the users its caller gives (a plan's), past eight: twelve sequences decode in the same steps, each its tokens alone.
    #[test]
    fn a_page_scheduler_runs_the_users_it_is_given() {
        let mut s = Sched::new(Fake::new(256, 32), 12);
        assert_eq!(s.users, 12);
        let prompts: Vec<Vec<u32>> = (0..12).map(|k| prompt(k, 5 + 3 * k as usize)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 40).0).collect();
        run(&mut s);
        for (p, rx) in prompts.iter().zip(&rxs) {
            assert_eq!(collect(rx), (reference(p, 40), Finish::Length));
        }
        assert!(s.stats.rows > 8 * s.stats.steps, "{} rows in {} steps", s.stats.rows, s.stats.steps);
        assert_eq!(Sched::new(Fake::new(64, 32), 1000).users, MAX_USERS);
    }

    #[test]
    fn pages_run_out_and_every_stream_goes_on_whole() {
        // 3 sequences of 20 tokens, each to grow to 50 (4 pages): the 6 pages hold one of them and part of the next
        let mut s = Sched::new(Fake::new(6, 16), 8);
        let prompts: Vec<Vec<u32>> = (0..3).map(|k| prompt(k + 20, 20)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 30).0).collect();
        run(&mut s);
        assert!(s.stats.preempted > 0, "the pages were enough");
        for (p, rx) in prompts.iter().zip(&rxs) {
            let (got, f) = collect(rx);
            assert_eq!(got.len(), 30, "all of max_tokens");
            assert_eq!(got, reference(p, 30), "no gap and no repeat");
            assert_eq!(f, Finish::Length);
        }
        assert_eq!(s.available(), 6);
    }

    /// The scheduler's loop as the server's thread runs it (`server::work_with`): a step that finds no GPU memory sends its sequences back (`squeeze`), any other error ends them all.
    fn run_squeezed<B: ModelStep>(s: &mut Sched<B>) {
        let mut guard = 0;
        while !s.idle() {
            if let Err(e) = s.tick() {
                assert!(e.out_of_memory(), "{e}");
                s.squeeze(&e);
            }
            guard += 1;
            assert!(guard < 1_000_000, "the scheduler does not finish");
        }
    }

    /// #247: another program takes the GPU's memory while four requests run, and two decode steps find none. Nothing ends and nothing is lost: the sequences that
    /// ran are sent back, run again from their tokens, and every reply is whole, the one each gives alone; fewer run together meanwhile, and the status says so.
    /// After the squeeze, as many run together again. Shared pages and slots alike.
    #[test]
    fn a_step_that_finds_no_gpu_memory_sends_its_sequences_back_and_every_reply_is_whole() {
        use crate::runtime::context::Context;
        for slots in [false, true] {
            let rt = Context::new();
            let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 40, 20)).collect();
            let replies = |s: &mut dyn FnMut(Vec<u32>) -> Receiver<Ev>| prompts.iter().map(|p| s(p.clone())).collect::<Vec<_>>();
            let (rxs, preempted, cap) = if slots {
                let mut f = SlotFake::new(4, 512, 16);
                f.no_memory = 5..7;
                let mut s = Sched::new(f, 4).in_context(rt.clone());
                s.memory.wait = std::time::Duration::from_millis(1);
                let rxs = replies(&mut |p| add(&mut s, p, 30).0);
                run_squeezed(&mut s);
                (rxs, s.stats.preempted, s.memory.short.map(|m| m.cap))
            } else {
                let mut f = Fake::new(64, 16);
                f.no_memory = 5..7;
                let mut s = Sched::new(f, 4).in_context(rt.clone());
                s.memory.wait = std::time::Duration::from_millis(1);
                let rxs = replies(&mut |p| add(&mut s, p, 30).0);
                run_squeezed(&mut s);
                assert_eq!(s.available(), 64, "every page free again");
                (rxs, s.stats.preempted, s.memory.short.map(|m| m.cap))
            };
            for (p, rx) in prompts.iter().zip(&rxs) {
                assert_eq!(collect(rx), (reference(p, 30), Finish::Length), "slots {slots}: no gap and no repeat");
            }
            assert!(preempted >= 4, "slots {slots}: the four that ran were sent back ({preempted})");
            // (#589: counted by why, for the GPU's memory)
            assert_eq!(rt.figures.sent_back[Sent::Memory as usize].load(Relaxed), preempted, "slots {slots}");
            assert_eq!(cap, Some(1), "slots {slots}: half of four, then half of two, run together until the squeeze is over");
            let p = rt.pressure();
            assert_eq!((p.shorts, p.ended, p.holding), (2, 0, true), "slots {slots}: {p:?}");
            assert!(p.sent_back >= 4 && p.short_error.as_deref().is_some_and(|e| e.contains("out of memory")), "slots {slots}: {p:?}");
            assert!(p.words().unwrap().contains("2 steps found no GPU memory"), "{:?}", p.words());
        }
    }

    /// #247: memory another program holds for longer than a sequence waits for it (`MEMORY_PATIENCE`; none here) ends that sequence alone, with MEMORY_TAKEN (a
    /// 503, `Kind::Busy`), never the scheduler; once the memory is free again, the next requests run and the squeeze is over. What other programs hold is read
    /// for the status meanwhile.
    #[test]
    fn memory_taken_for_too_long_ends_the_sequence_with_a_busy_error_and_serving_goes_on() {
        use crate::runtime::context::Context;
        let rt = Context::new();
        let others = Arc::new(std::sync::atomic::AtomicU64::new(700 << 20));
        let mut f = Fake::new(64, 16);
        (f.no_memory, f.others) = (1..usize::MAX, Some(others.clone()));
        let mut s = Sched::new(f, 4).in_context(rt.clone());
        (s.memory.wait, s.memory.patience, s.memory.read_every) = (std::time::Duration::from_millis(1), std::time::Duration::ZERO, std::time::Duration::ZERO);
        s.tick().unwrap();
        others.store((700 << 20) + (6 << 30), Relaxed);
        let rxs: Vec<_> = (0..3).map(|k| add(&mut s, prompt(k + 60, 20), 10).0).collect();
        run_squeezed(&mut s);
        for rx in &rxs {
            // (at most the prompt pass's first token, sent before the first decode step found no memory)
            let (got, end) = outcome(rx);
            assert!(got.len() <= 1 && end == Err(MEMORY_TAKEN.to_string()), "{got:?} {end:?}");
        }
        let p = rt.pressure();
        assert_eq!((p.ended, p.taken >> 20), (3, 6 << 10), "{p:?}");
        assert!(p.words().unwrap().starts_with("GPU memory taken by another process: 6144 MiB since"), "{:?}", p.words());
        // the memory is free again: the next request is served, and once the steps have had their memory for MEMORY_CLEAR the squeeze is over
        s.be.no_memory = 0..0;
        others.store(700 << 20, Relaxed);
        let p1 = prompt(70, 20);
        let rx = add(&mut s, p1.clone(), 10).0;
        run_squeezed(&mut s);
        assert_eq!(collect(&rx), (reference(&p1, 10), Finish::Length));
        assert!(rt.pressure().since.is_none() && rt.pressure().words().unwrap().contains("given back"), "{:?}", rt.pressure());
        if let Some(m) = &mut s.memory.short {
            m.last -= MEMORY_CLEAR;
        }
        s.tick().unwrap();
        assert!(s.memory.short.is_none() && !rt.pressure().holding);
    }

    /// #247: another program takes GPU memory and leaves the GPU short while four requests run: the cache is made half its size (the memory goes back to the GPU),
    /// the requests are sent back and run again from their tokens, every reply whole; the status says what the cache gave back. A step that then finds no
    /// memory makes it smaller again. Once the program has given its memory back the cache is made whole, and the next request is served. Before, the cache
    /// kept every byte of its plan whatever another program wanted.
    #[test]
    fn the_cache_gives_memory_back_while_another_program_wants_it_and_takes_it_again_after() {
        use crate::runtime::context::Context;
        let rt = Context::new();
        let (others, free) = (Arc::new(std::sync::atomic::AtomicU64::new(700 << 20)), Arc::new(std::sync::atomic::AtomicU64::new(8 << 30)));
        let mut f = SlotFake::new(4, 512, 16);
        (f.budget, f.cache_full, f.others, f.free) = (Some(2048), Some(2048), Some(others.clone()), Some(free.clone()));
        let mut s = Sched::new(f, 4).in_context(rt.clone());
        (s.memory.read_every, s.memory.wait, s.memory.every, s.memory.clear, s.memory.patience) = (
            std::time::Duration::ZERO,
            std::time::Duration::from_millis(1),
            std::time::Duration::from_secs(3600),
            std::time::Duration::ZERO,
            std::time::Duration::from_secs(3600),
        );
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 80, 20)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 30).0).collect();
        for _ in 0..4 {
            s.tick().unwrap();
        }
        // another program takes 6 GiB and leaves 100 MiB free: the cache is made half its size at the next reading, the four sent back
        others.store((700 << 20) + (6 << 30), Relaxed);
        free.store(100 << 20, Relaxed);
        s.tick().unwrap();
        assert_eq!(s.be.resizes, [0.5]);
        assert_eq!(s.be.budget, Some(1024));
        let p = rt.pressure();
        assert_eq!((p.cache_bytes, p.cache_full, p.resizes), (1024 << 20, 2048 << 20, 1), "{p:?}");
        // (the four that ran were sent back to wait for it, and the status says so as the log does: it said 0)
        assert_eq!(p.sent_back, 4, "{p:?}");
        assert!(
            p.smaller_since.is_some() && p.words().unwrap().contains("the KV cache gave 1024 MiB of its 2048 MiB back to the GPU since"),
            "{:?}",
            p.words()
        );
        assert!(p.json().contains("\"cache_given_back_bytes\":1073741824"), "{}", p.json());
        // (not again before CACHE_EVERY, though the GPU is still short: 100 MiB and the 1024 given back are free)
        run_squeezed(&mut s);
        assert_eq!(s.be.resizes, [0.5]);
        for (p, rx) in prompts.iter().zip(&rxs) {
            assert_eq!(collect(rx), (reference(p, 30), Finish::Length), "no gap and no repeat");
        }
        // a step that finds no memory: the cache is made smaller again
        let next = s.be.steps.len() + 2;
        s.be.no_memory = next..next + 1;
        let p2 = prompt(90, 20);
        let rx = add(&mut s, p2.clone(), 10).0;
        run_squeezed(&mut s);
        assert_eq!(collect(&rx), (reference(&p2, 10), Finish::Length));
        assert_eq!((s.be.resizes.clone(), s.be.budget), (vec![0.5, 0.25], Some(512)));
        // the program gives its memory back: the cache is whole again at the next reading (nothing runs), and serves
        others.store(700 << 20, Relaxed);
        free.store(8 << 30, Relaxed);
        s.memory.short = None;
        s.tick().unwrap();
        assert_eq!((s.be.resizes.clone(), s.be.budget), (vec![0.5, 0.25, 1.0], Some(2048)));
        let p = rt.pressure();
        assert!(
            p.smaller_since.is_none() && p.words().unwrap().contains("the KV cache was made smaller (down to 512 MiB) and holds its 2048 MiB again since"),
            "{:?}",
            p.words()
        );
        let p3 = prompt(95, 20);
        let rx = add(&mut s, p3.clone(), 10).0;
        run_squeezed(&mut s);
        assert_eq!(collect(&rx), (reference(&p3, 10), Finish::Length));
        assert_eq!(s.be.resizes.len(), 3, "nothing made another size without a reason");
        // the program wants the memory again, and takes what the old rooms give back before the new are made: nothing fails; the requests wait and the
        // rooms are made once there is memory, at the next readings
        others.store((700 << 20) + (6 << 30), Relaxed);
        free.store(100 << 20, Relaxed);
        s.memory.every = std::time::Duration::ZERO;
        s.be.resize_fails = 2;
        let p4 = prompt(97, 20);
        let rx = add(&mut s, p4.clone(), 10).0;
        s.tick().unwrap();
        assert!(s.memory.unmade.is_some() && s.be.unmade, "the rooms are not made: {:?}", s.memory.unmade);
        s.tick().unwrap();
        assert!(s.memory.unmade.is_some() && s.active.is_empty(), "nothing runs while they are not");
        run_squeezed(&mut s);
        assert_eq!(collect(&rx), (reference(&p4, 10), Finish::Length), "it waited and ran whole");
        assert!(s.memory.unmade.is_none() && !s.be.unmade && rt.failed.lock().unwrap().is_none());
        // and one that waits past MEMORY_PATIENCE for rooms that are never made ends with 503's words, the server serving on
        (s.be.resize_fails, s.be.budget) = (usize::MAX, Some(2048));
        (s.memory.share, s.memory.floor, s.memory.patience) = (1.0, false, std::time::Duration::ZERO);
        let rx = add(&mut s, prompt(99, 20), 10).0;
        for _ in 0..4 {
            s.tick().unwrap();
        }
        assert_eq!(outcome(&rx).1, Err(MEMORY_TAKEN.to_string()));
    }

    /// #247: a model whose experts are in the expert cache, served while another program takes GPU memory: the cache's places on the GPU are given back first,
    /// half at a time (the other experts copied in from the computer's memory as they are asked for), with no request sent back and every reply whole, down to
    /// a token's experts; only then is the KV cache made smaller. The status says what the places hold now and as loaded. Once the program has given its
    /// memory back the places are as many as loaded again at once, requests running, and the KV cache whole once none runs. Before, the places kept every
    /// byte whatever another program wanted.
    #[test]
    fn the_expert_cache_gives_its_places_back_first_while_another_program_wants_the_memory_and_takes_them_again_after() {
        use crate::runtime::context::Context;
        let rt = Context::new();
        let (others, free) = (Arc::new(std::sync::atomic::AtomicU64::new(700 << 20)), Arc::new(std::sync::atomic::AtomicU64::new(8 << 30)));
        let mut f = SlotFake::new(4, 512, 16);
        // (64 places of 4 MiB as loaded, a token's 8 experts the least)
        (f.budget, f.cache_full, f.others, f.free, f.places, f.places_now) =
            (Some(2048), Some(2048), Some(others.clone()), Some(free.clone()), Some((64, 8, 4)), 64);
        let mut s = Sched::new(f, 4).in_context(rt.clone());
        (s.memory.read_every, s.memory.wait, s.memory.every, s.memory.clear, s.memory.patience) = (
            std::time::Duration::ZERO,
            std::time::Duration::from_millis(1),
            std::time::Duration::ZERO,
            std::time::Duration::ZERO,
            std::time::Duration::from_secs(3600),
        );
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 80, 20)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 60).0).collect();
        for _ in 0..4 {
            s.tick().unwrap();
        }
        // (as loaded, said from the first reading on)
        let p = rt.pressure();
        assert_eq!((p.expert_bytes, p.expert_full), (256 << 20, 256 << 20), "{p:?}");
        assert!(p.json().contains("\"expert_cache_bytes\":268435456,\"expert_cache_planned_bytes\":268435456"), "{}", p.json());
        // another program takes 6 GiB and leaves 100 MiB free: the places are made half as many, the requests run on
        others.store((700 << 20) + (6 << 30), Relaxed);
        free.store(100 << 20, Relaxed);
        s.tick().unwrap();
        assert_eq!((s.be.place_shares.clone(), s.be.places_now, s.be.resizes.clone()), (vec![0.5], 32, vec![]));
        let p = rt.pressure();
        assert_eq!((p.expert_bytes, p.expert_full, s.stats.preempted, s.active.len()), (128 << 20, 256 << 20, 0, 4), "{p:?}");
        let w = p.words().unwrap();
        assert!(w.contains("; the expert cache holds 128 MiB of its 256 MiB on the GPU since ") && !w.contains("KV cache"), "{w}");
        assert!(p.json().contains("\"expert_cache_bytes\":134217728,\"expert_cache_planned_bytes\":268435456"), "{}", p.json());
        // (still short: a quarter, an eighth; a sixteenth is 4, held at the 8 a token takes, which makes them no fewer; then the KV cache, its requests sent back)
        for _ in 0..4 {
            s.tick().unwrap();
        }
        assert_eq!((s.be.place_shares.clone(), s.be.places_now), (vec![0.5, 0.25, 0.125, 0.0625], 8));
        assert_eq!((s.be.resizes.clone(), s.be.budget), (vec![0.5], Some(1024)));
        assert!(s.stats.preempted > 0, "the KV cache made smaller sends its requests back");
        // the program gives its memory back: as many places as loaded at the next reading, requests running; the KV cache once none runs
        others.store(700 << 20, Relaxed);
        free.store(8 << 30, Relaxed);
        s.memory.short = None;
        s.tick().unwrap();
        assert_eq!((s.be.place_shares.last().copied(), s.be.places_now, s.be.budget), (Some(1.0), 64, Some(1024)));
        let p = rt.pressure();
        assert_eq!((p.expert_bytes, p.expert_least, p.expert_smaller_since), (256 << 20, 32 << 20, None), "{p:?}");
        assert!(
            p.words().unwrap().contains("the expert cache was made smaller (down to 32 MiB) and holds its 256 MiB on the GPU again since "),
            "{:?}",
            p.words()
        );
        run_squeezed(&mut s);
        for (p, rx) in prompts.iter().zip(&rxs) {
            assert_eq!(collect(rx), (reference(p, 60), Finish::Length), "no gap and no repeat");
        }
        s.tick().unwrap();
        assert_eq!((s.be.resizes.clone(), s.be.budget), (vec![0.5, 1.0], Some(2048)));
        // a GPU with no memory for a layer's new places: the KV cache gives memory back instead, in the same reading
        others.store((700 << 20) + (6 << 30), Relaxed);
        free.store(100 << 20, Relaxed);
        s.be.place_fails = 1;
        s.tick().unwrap();
        assert_eq!((s.be.places_now, s.be.resizes.clone(), s.be.budget), (64, vec![0.5, 1.0, 0.5], Some(1024)));
        assert!(rt.failed.lock().unwrap().is_none());
    }

    /// #247: an engine whose expert cache's places are made another number and whose keys and values are not: the places alone are made fewer for memory another
    /// program wants, down to a token's experts and no fewer (a smaller share that makes them no fewer asks for none after it), and as many as loaded once the
    /// memory is free; the status says the places alone, and a reply runs whole meanwhile.
    #[test]
    fn the_expert_cache_alone_is_made_fewer_places_down_to_a_tokens_experts() {
        use crate::runtime::context::Context;
        let rt = Context::new();
        let (others, free) = (Arc::new(std::sync::atomic::AtomicU64::new(700 << 20)), Arc::new(std::sync::atomic::AtomicU64::new(8 << 30)));
        let mut f = SlotFake::new(4, 512, 16);
        (f.others, f.free, f.places, f.places_now) = (Some(others.clone()), Some(free.clone()), Some((64, 8, 4)), 64);
        let mut s = Sched::new(f, 4).in_context(rt.clone());
        (s.memory.read_every, s.memory.every, s.memory.clear, s.memory.patience) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::from_secs(3600));
        s.tick().unwrap();
        others.store((700 << 20) + (6 << 30), Relaxed);
        free.store(100 << 20, Relaxed);
        let r = prompt(81, 20);
        let rx = add(&mut s, r.clone(), 10).0;
        for _ in 0..8 {
            s.tick().unwrap();
        }
        assert_eq!((s.be.place_shares.clone(), s.be.places_now), (vec![0.5, 0.25, 0.125, 0.0625], 8));
        let p = rt.pressure();
        assert_eq!((p.cache_full, p.expert_bytes, p.expert_full, s.stats.preempted), (0, 32 << 20, 256 << 20, 0), "{p:?}");
        let w = p.words().unwrap();
        assert!(!w.contains("KV cache") && w.contains("the expert cache holds 32 MiB of its 256 MiB on the GPU since "), "{w}");
        run_squeezed(&mut s);
        assert_eq!(collect(&rx), (reference(&r, 10), Finish::Length));
        others.store(700 << 20, Relaxed);
        free.store(8 << 30, Relaxed);
        s.tick().unwrap();
        assert_eq!((s.be.place_shares.last().copied(), s.be.places_now), (Some(1.0), 64));
        assert!(rt.pressure().words().unwrap().contains("the expert cache was made smaller (down to 32 MiB) and holds its 256 MiB on the GPU again since "));
    }

    #[test]
    fn a_prompt_that_begins_as_an_earlier_one_finds_its_pages() {
        let mut s = Sched::new(Fake::new(32, 64), 4);
        let a = prompt(3, 100);
        let ra = add(&mut s, a.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&ra).0, reference(&a, 10));
        let mut b = a[..70].to_vec();
        b.extend(prompt(9, 30));
        let hits = s.stats.hit;
        let rb = add(&mut s, b.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&rb).0, reference(&b, 10));
        assert_eq!(s.stats.hit - hits, 64, "four pages of the first 70 tokens");
        // the same prompt again: all but the last page (its last token is run for the logits)
        let hits = s.stats.hit;
        let rc = add(&mut s, a.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&rc).0, reference(&a, 10));
        assert!(s.stats.hit - hits >= 96);
    }

    #[test]
    fn a_request_that_is_done_gives_its_pages_back() {
        let mut s = Sched::new(Fake::new(16, 32), 4);
        let (rx, abort) = add(&mut s, prompt(1, 40), 1000);
        for _ in 0..5 {
            s.tick().unwrap();
        }
        assert!(s.available() < 16);
        abort.store(true, Relaxed);
        run(&mut s);
        assert_eq!(collect(&rx).1, Finish::Stopped);
        assert_eq!(s.available(), 16);
        // a request that is gone before its turn
        let (rx, abort) = add(&mut s, prompt(2, 40), 10);
        abort.store(true, Relaxed);
        run(&mut s);
        assert_eq!(collect(&rx), (vec![], Finish::Stopped));
    }

    #[test]
    fn the_end_token_ends_a_sequence_unless_told_to_go_on() {
        let p = prompt(5, 30);
        let r = reference(&p, 50);
        let at = r.len() / 2;
        let mut s = Sched::new(Fake::new(32, 32), 4);
        s.eos = vec![r[at] as i64];
        let (rx, _) = add(&mut s, p.clone(), 50);
        run(&mut s);
        let (got, f) = collect(&rx);
        let first = r.iter().position(|&t| t == r[at]).unwrap();
        assert_eq!((got, f), (r[..first].to_vec(), Finish::Stop));
        let (tx, rx) = channel();
        s.submit(Submit {
            prompt: p.clone(),
            reply: Reply { ignore_eos: true, ..reply(50) },
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        run(&mut s);
        assert_eq!(collect(&rx), (r, Finish::Length));
    }

    #[test]
    fn a_prompt_that_cannot_fit_is_refused_and_the_rest_go_on() {
        let mut s = Sched::new(Fake::new(4, 32), 4);
        let (big, _) = add(&mut s, prompt(1, 100), 5);
        let (ok, _) = add(&mut s, prompt(2, 10), 5);
        run(&mut s);
        // (the request's own doing: a server answers it 400, not 500)
        assert!(matches!(big.recv().unwrap(), Ev::End(Err(e)) if e.kind == Kind::Request));
        assert_eq!(collect(&ok).0, reference(&prompt(2, 10), 5));
    }

    /// The operator's bounds of a sequence's time (`ops::Admission`, SGLang's waiting and running timeouts): one that has waited past its bound and not run ends
    /// with an error of the kind a server answers 503, in SGLang's words, while the one that runs goes on to its end; one that has run past its bound ends so too;
    /// each is counted by its bound. (The sleeps are longer than the bounds: what they wait for is sure, not a race.)
    #[test]
    fn a_sequence_past_the_operators_waiting_or_running_bound_ends_as_busy() {
        let busy = |rx: &Receiver<Ev>| loop {
            match rx.recv().expect("the sequence ends") {
                Ev::End(Err(e)) => return (e.kind, e.msg),
                Ev::End(Ok(f)) => panic!("ended {f:?}"),
                _ => {}
            }
        };
        let counted = |rt: &Context, reason: &str| {
            let life = crate::ops::Life::default();
            let text = crate::ops::render_of(rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
            text.contains(&format!("glyd_requests_refused_total{{code=\"503\",reason=\"{reason}\"}} 1\n"))
        };
        let bound = |wait: Option<u64>, run: Option<u64>| {
            let rt = Context::new();
            let bounds = crate::ops::Admission {
                waiting_timeout: wait.map(std::time::Duration::from_millis),
                running_timeout: run.map(std::time::Duration::from_millis),
                ..Default::default()
            };
            rt.admission.set(bounds).unwrap();
            rt
        };
        // waiting: one user, so the second waits while the first runs
        let rt = bound(Some(500), None);
        let mut s = Sched::new(Fake::new(64, 32), 1);
        s.set_context(rt.clone());
        let (first, _) = add(&mut s, prompt(1, 20), 30);
        s.tick().unwrap();
        let (second, _) = add(&mut s, prompt(2, 20), 30);
        std::thread::sleep(std::time::Duration::from_millis(600));
        s.tick().unwrap();
        assert_eq!(busy(&second), (Kind::Busy, crate::ops::WAITING_TIMEOUT.to_string()));
        run(&mut s);
        assert_eq!(collect(&first), (reference(&prompt(1, 20), 30), Finish::Length), "the one that runs is not the waiting bound's");
        assert!(counted(&rt, "waiting_timeout"));
        // running: from the time it was let in
        let rt = bound(None, Some(1));
        let mut s = Sched::new(Fake::new(64, 32), 1);
        s.set_context(rt.clone());
        let (long, _) = add(&mut s, prompt(3, 20), 1000);
        s.tick().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        s.tick().unwrap();
        assert_eq!(busy(&long), (Kind::Busy, crate::ops::RUNNING_TIMEOUT.to_string()));
        assert!(s.idle() && counted(&rt, "running_timeout"));
    }

    /// The operator's settings of the scheduler (`Knobs`), each with the replies the same as without it: vLLM's active sequences below the users, its bound of a
    /// prompt's tokens in a step where another sequence is there (none alone), its rounds that run prompts while a sequence decodes, and TensorRT-LLM's batch wait
    /// (new sequences let in once as many wait as there are places, or once the first has waited its bound).
    #[test]
    fn the_operators_settings_of_the_scheduler() {
        let same = |rx: &[(Receiver<Ev>, Vec<u32>, usize)]| {
            for (r, p, n) in rx {
                assert_eq!(collect(r).0, reference(p, *n));
            }
        };
        let add_ref = |s: &mut Sched<Fake>, seed: u32, len: usize, n: usize| (add(s, prompt(seed, len), n).0, prompt(seed, len), n);
        // fewer run at once than the users
        let mut s = Sched::new(Fake::new(64, 32), 4).knobs(Knobs { max_active: Some(2), ..Knobs::default() });
        let rx: Vec<_> = (0..3).map(|i| add_ref(&mut s, i, 20, 5)).collect();
        s.tick().unwrap();
        assert_eq!((s.active.len(), s.waiting.len()), (2, 1));
        run(&mut s);
        same(&rx);
        // a prompt's tokens in a step: the bound where another sequence is there, the step's whole chunk where it is alone
        let bounded = || {
            let mut f = Fake::new(64, 32);
            f.one_step = true;
            Sched::new(f, 4).knobs(Knobs { long_prefill: Some(8), ..Knobs::default() })
        };
        let mut s = bounded();
        let rx = vec![add_ref(&mut s, 1, 40, 3)];
        s.tick().unwrap();
        assert_eq!(s.be.stepped.last().map(|x| x.1), Some(32), "alone");
        run(&mut s);
        same(&rx);
        let mut s = bounded();
        let rx: Vec<_> = (1..3).map(|i| add_ref(&mut s, i, 40, 3)).collect();
        s.tick().unwrap();
        assert!(s.be.stepped.last().is_some_and(|x| x.1 <= 16), "{:?}", s.be.stepped);
        run(&mut s);
        same(&rx);
        // prompts in one round of three while a sequence decodes: a prompt of four chunks has at most two of them in six rounds
        let mut s = Sched::new(Fake::new(64, 32), 4).knobs(Knobs { prefill_interval: Some(3), ..Knobs::default() });
        let mut rx = vec![add_ref(&mut s, 1, 10, 30)];
        while s.active.iter().all(|x| x.prefilling) {
            s.tick().unwrap();
        }
        rx.push(add_ref(&mut s, 2, 100, 3));
        let passes = s.stats.prefill_rounds;
        for _ in 0..6 {
            s.tick().unwrap();
        }
        assert!(s.stats.prefill_rounds - passes <= 2, "{} passes", s.stats.prefill_rounds - passes);
        run(&mut s);
        same(&rx);
        // the batch wait: one alone waits (its bound far off), three together run; one alone past its bound runs
        let mut s = Sched::new(Fake::new(64, 32), 3).knobs(Knobs { batch_wait: Some(std::time::Duration::from_secs(600)), ..Knobs::default() });
        let mut rx = vec![add_ref(&mut s, 1, 20, 4)];
        s.tick().unwrap();
        assert!(s.active.is_empty());
        rx.extend((2..4).map(|i| add_ref(&mut s, i, 20, 4)));
        s.tick().unwrap();
        assert_eq!(s.active.len(), 3);
        run(&mut s);
        same(&rx);
        let mut s = Sched::new(Fake::new(64, 32), 3).knobs(Knobs { batch_wait: Some(std::time::Duration::from_millis(1)), ..Knobs::default() });
        let rx = vec![add_ref(&mut s, 1, 20, 4)];
        std::thread::sleep(std::time::Duration::from_millis(10));
        s.tick().unwrap();
        assert_eq!(s.active.len(), 1);
        run(&mut s);
        same(&rx);
    }
    /// A sequence submitted with `priority`, its resumed count kept.
    fn add_at(s: &mut Sched<Fake>, prompt: Vec<u32>, max_new: usize, priority: i32) -> (Receiver<Ev>, Arc<AtomicU32>) {
        let (tx, rx) = channel();
        let resumed = Arc::new(AtomicU32::new(0));
        s.submit(Submit {
            prompt,
            reply: reply(max_new),
            out: tx,
            abort: Default::default(),
            resumed: resumed.clone(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority,
            key: 0,
            images: Vec::new(),
        });
        (rx, resumed)
    }

    /// A scheduler in a context of its own whose operator serves by priority (vLLM's `--scheduling-policy priority`), with SGLang's bound of the queue where given.
    fn by_priority(pages: usize, users: usize, max_queued: Option<usize>) -> Sched<Fake> {
        let rt = Context::new();
        rt.admission.set(crate::ops::Admission { priority: true, max_queued, ..Default::default() }).unwrap();
        let mut s = Sched::new(Fake::new(pages, 16), users);
        s.set_context(rt);
        s
    }

    /// Served by priority (vLLM's `--scheduling-policy priority`): the waiting sequences in the order of their requests' priority, the lower first, then of their
    /// arrival; the one that gives its pages back for room the least preferred running (the mirror of arrival order's newest: the most preferred is never sent
    /// back); every reply the one it has alone. Served in arrival order, the same requests wait as they came.
    #[test]
    fn by_priority_the_lower_number_runs_first_and_the_least_preferred_gives_its_pages_back() {
        let mut s = by_priority(64, 1, None);
        let rx: Vec<_> = [(1, 0), (2, 5), (3, -1), (4, 5)].iter().map(|&(k, p)| (add_at(&mut s, prompt(k, 20), 6, p).0, prompt(k, 20))).collect();
        assert_eq!(s.waiting.iter().map(|w| (w.priority, w.id)).collect::<Vec<_>>(), [(-1, 3), (0, 1), (5, 2), (5, 4)]);
        s.tick().unwrap();
        assert_eq!(s.active.iter().map(|a| a.id).collect::<Vec<_>>(), [3]);
        run(&mut s);
        for (r, p) in &rx {
            assert_eq!(collect(r), (reference(p, 6), Finish::Length));
        }
        let mut fcfs = Sched::new(Fake::new(64, 16), 1);
        for (k, p) in [(1, 0), (2, 5), (3, -1)] {
            add_at(&mut fcfs, prompt(k, 20), 6, p);
        }
        assert_eq!(fcfs.waiting.iter().map(|w| w.id).collect::<Vec<_>>(), [1, 2, 3], "arrival order reads no priority");
        // pages that run out: the newest is the most preferred, and never goes back (arrival order's oldest: `the_newest_sequence_gives_its_pages_back`)
        let mut s = by_priority(12, 4, None);
        let subs: Vec<_> = (0..4u32).map(|k| add_at(&mut s, prompt(k + 1, 20), 30, 3 - k as i32)).collect();
        run(&mut s);
        for (k, (rx, _)) in subs.iter().enumerate() {
            assert_eq!(collect(rx), (reference(&prompt(k as u32 + 1, 20), 30), Finish::Length));
        }
        let resumed: Vec<u32> = subs.iter().map(|(_, r)| r.load(Relaxed)).collect();
        assert!(s.stats.preempted > 0 && resumed[3] == 0, "{resumed:?}");
    }

    /// SGLang's bound of the queue served by priority: a full queue has its least preferred waiting sequence (the highest number, the newest among equals) end,
    /// 503 in SGLang's words, for one that comes strictly more preferred; one that comes no more preferred is refused, 503 `The request queue is full.`; both are
    /// counted by the bound's reason, and the rest run to their replies.
    #[test]
    fn by_priority_a_full_queue_lets_a_more_preferred_request_take_the_least_preferreds_place() {
        let busy = |rx: &Receiver<Ev>| loop {
            if let Ev::End(e) = rx.recv().expect("the sequence ends") {
                return e.map_err(|e| (e.kind, e.msg)).err();
            }
        };
        let mut s = by_priority(64, 1, Some(2));
        let (a, _) = add_at(&mut s, prompt(1, 20), 4, 0);
        s.tick().unwrap();
        let (b, _) = add_at(&mut s, prompt(2, 20), 4, 5);
        let (c, _) = add_at(&mut s, prompt(3, 20), 4, 5);
        let (d, _) = add_at(&mut s, prompt(4, 20), 4, 1);
        let (e, _) = add_at(&mut s, prompt(5, 20), 4, 5);
        assert_eq!(s.waiting.iter().map(|w| w.id).collect::<Vec<_>>(), [4, 2]);
        run(&mut s);
        assert_eq!(busy(&c), Some((Kind::Busy, crate::ops::GAVE_WAY.to_string())), "the newest of the least preferred gives way");
        assert_eq!(busy(&e), Some((Kind::Busy, crate::ops::QUEUE_FULL.to_string())), "no more preferred than the least: refused");
        for (r, k) in [(&a, 1), (&d, 4), (&b, 2)] {
            assert_eq!(collect(r), (reference(&prompt(k, 20), 4), Finish::Length));
        }
        let life = crate::ops::Life::default();
        let text = crate::ops::render_of(&s.rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
        assert!(text.contains("glyd_requests_refused_total{code=\"503\",reason=\"queue_full\"} 2\n"), "{text}");
    }

    /// A sequence submitted with `priority` and as the API key `key` (`Submit::key`), its resumed count kept.
    fn add_as(s: &mut Sched<Fake>, prompt: Vec<u32>, max_new: usize, priority: i32, key: u64) -> (Receiver<Ev>, Arc<AtomicU32>) {
        let (tx, rx) = channel();
        let resumed = Arc::new(AtomicU32::new(0));
        s.submit(Submit {
            prompt,
            reply: reply(max_new),
            out: tx,
            abort: Default::default(),
            resumed: resumed.clone(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority,
            key,
            images: Vec::new(),
        });
        (rx, resumed)
    }

    /// A scheduler on the made-up model in a context of its own whose operator set `bounds`.
    fn bounded(f: Fake, users: usize, bounds: crate::ops::Admission) -> Sched<Fake> {
        let rt = Context::new();
        rt.admission.set(bounds).unwrap();
        let mut s = Sched::new(f, users);
        s.set_context(rt);
        s
    }

    /// How a sequence that was refused or ended by a bound ended: (its kind, its words); None where it ended well.
    fn ended_as(rx: &Receiver<Ev>) -> Option<(Kind, String)> {
        loop {
            if let Ev::End(e) = rx.recv_timeout(std::time::Duration::from_secs(5)).expect("the sequence ends") {
                return e.err().map(|e| (e.kind, e.msg));
            }
        }
    }

    /// #578: the queue's bounds held where the queue is owned (`Sched::submit`), however the requests come: it never holds more sequences or prompt tokens than
    /// they allow (a prompt alone longer than the token bound is let in where nothing else is counted: it would never run), each refused one is ended at once (no
    /// round of the scheduler between), 503 in the reference servers' words and counted by its reason, and the others' replies are whole. A sequence a timeout
    /// ends gives its pages back.
    #[test]
    fn the_queue_never_passes_its_bounds_and_a_timed_out_sequence_frees_its_pages() {
        let b = crate::ops::Admission { max_queued: Some(3), max_queued_tokens: Some(100), ..Default::default() };
        let mut s = bounded(Fake::new(64, 16), 1, b);
        let (mut kept, mut refused) = (Vec::new(), 0);
        for k in 0..40u32 {
            let len = 10 + (k as usize * 7) % 35;
            let before = s.waiting.len();
            let (rx, _) = add_at(&mut s, prompt(k + 1, len), 3, 0);
            let counted = s.waiting.len() + s.active.iter().filter(|x| x.prefilling).count();
            assert!(s.waiting.len() <= 3, "{} waiting", s.waiting.len());
            assert!(s.queued_tokens() <= 100 || counted <= 1, "{} prompt tokens queued", s.queued_tokens());
            if s.waiting.len() == before {
                // (refused: its end is sent with no round of the scheduler)
                let why = ended_as(&rx).expect("refused");
                assert!(why == (Kind::Busy, crate::ops::QUEUE_FULL.into()) || why == (Kind::Busy, crate::ops::QUEUED_TOKENS.into()), "{why:?}");
                refused += 1;
            } else {
                kept.push((rx, prompt(k + 1, len)));
            }
            if k % 3 == 0 {
                s.tick().unwrap();
            }
        }
        run(&mut s);
        assert!(refused > 10 && kept.len() > 5, "{refused} refused, {} kept", kept.len());
        for (rx, p) in &kept {
            assert_eq!(collect(rx), (reference(p, 3), Finish::Length));
        }
        let life = crate::ops::Life::default();
        let text = crate::ops::render_of(&s.rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
        let count = |reason: &str| {
            text.lines()
                .find_map(|l| l.strip_prefix(&format!("glyd_requests_refused_total{{code=\"503\",reason=\"{reason}\"}} ")))
                .map_or(0, |n| n.parse::<usize>().unwrap())
        };
        assert_eq!(count("queue_full") + count("queued_tokens"), refused, "{text}");
        // a timed-out sequence, running with pages or waiting, frees them: every page can be had again
        let b = crate::ops::Admission { running_timeout: Some(std::time::Duration::from_millis(5)), ..Default::default() };
        let mut s = bounded(Fake::new(16, 16), 1, b);
        let (long, _) = add_at(&mut s, prompt(1, 100), 1000, 0);
        s.tick().unwrap();
        assert!(s.available() < 16, "it holds pages");
        std::thread::sleep(std::time::Duration::from_millis(20));
        s.tick().unwrap();
        assert_eq!(ended_as(&long), Some((Kind::Busy, crate::ops::RUNNING_TIMEOUT.into())));
        assert!(s.idle() && s.available() == 16, "{} of 16 pages to be had", s.available());
    }

    /// #578: a first-token target bounds the queue's prompt tokens at the rate this model's prompts run at here: the rate its plan's runs measured
    /// (`Context::recorded_prefill`) until the server's own passes have read enough, then theirs; with `--max-queued-tokens` the lower of the two. And the floor
    /// of the cache's free pages: while requests wait and less than it is free, a new one is refused, 503.
    #[test]
    fn a_first_token_target_and_a_floor_of_free_pages_bound_the_queue() {
        let b = crate::ops::Admission { first_token_target: Some(std::time::Duration::from_secs(1)), ..Default::default() };
        let mut s = bounded(Fake::new(64, 16), 1, b);
        assert_eq!(s.rt.prefill_rate(), None, "no rate yet: no bound");
        s.rt.recorded_prefill.set(100.0).unwrap();
        let (a, _) = add_at(&mut s, prompt(1, 40), 2, 0);
        let (b2, _) = add_at(&mut s, prompt(2, 40), 2, 0);
        let (c, _) = add_at(&mut s, prompt(3, 40), 2, 0);
        assert_eq!(ended_as(&c), Some((Kind::Busy, crate::ops::QUEUED_TOKENS.into())), "40 + 40 + 40 tokens past the 100 a second runs");
        run(&mut s);
        assert!(ended_as(&a).is_none() && ended_as(&b2).is_none());
        // (the server's own passes, once they have read enough: their rate, and the operator's token bound where it is lower)
        let rt = s.rt.clone();
        rt.sched[32].store(4000, Relaxed);
        rt.sched[33].store(1_000_000_000, Relaxed);
        assert_eq!(rt.prefill_rate(), Some(4000.0));
        assert_eq!(rt.admission().queued_token_limit(rt.prefill_rate()), Some(4000));
        let both = crate::ops::Admission { max_queued_tokens: Some(500), ..rt.admission().clone() };
        assert_eq!(both.queued_token_limit(rt.prefill_rate()), Some(500));
        // the floor: one running holds 7 of the 8 pages, one waits; the next is refused while less than a quarter is free, and taken once it is
        let b = crate::ops::Admission { kv_free_floor: Some(0.25), ..Default::default() };
        let mut s = bounded(Fake::new(8, 128), 1, b);
        let (first, _) = add_at(&mut s, prompt(1, 100), 4, 0);
        s.tick().unwrap();
        let (second, _) = add_at(&mut s, prompt(2, 10), 4, 0);
        let (third, _) = add_at(&mut s, prompt(3, 10), 4, 0);
        assert_eq!(ended_as(&third), Some((Kind::Busy, crate::ops::KV_FLOOR.into())));
        run(&mut s);
        let (fourth, _) = add_at(&mut s, prompt(4, 10), 4, 0);
        run(&mut s);
        for (rx, k, n) in [(&first, 1, 100), (&second, 2, 10), (&fourth, 4, 10)] {
            assert_eq!(collect(rx), (reference(&prompt(k, n), 4), Finish::Length));
        }
    }

    /// #579: TensorRT-LLM's wait cap: served by priority, a request of the least preferred priority under a steady stream of more preferred ones is let in once it
    /// has waited the cap (without it, not while they come); the replies are whole.
    #[test]
    fn a_wait_cap_lets_a_low_priority_request_in_under_a_stream_of_high_ones() {
        let cap = std::time::Duration::from_millis(40);
        let first_token = |with: Option<std::time::Duration>| -> Option<std::time::Duration> {
            let b = crate::ops::Admission { priority: true, wait_cap: with, ..Default::default() };
            let mut f = Fake::new(256, 16);
            f.decode_delay = std::time::Duration::from_millis(1);
            let mut s = bounded(f, 1, b);
            let mut highs = vec![add_at(&mut s, prompt(1000, 20), 3, 0).0];
            let t = std::time::Instant::now();
            let (low, _) = add_at(&mut s, prompt(1, 20), 3, 9);
            let mut k = 0;
            while t.elapsed() < std::time::Duration::from_millis(400) {
                if s.waiting.iter().filter(|w| w.priority == 0).count() < 2 {
                    k += 1;
                    highs.push(add_at(&mut s, prompt(2000 + k, 20), 3, 0).0);
                }
                s.tick().unwrap();
                if s.active.iter().any(|a| a.priority == 9) {
                    let waited = t.elapsed();
                    run(&mut s);
                    assert_eq!(collect(&low), (reference(&prompt(1, 20), 3), Finish::Length));
                    return Some(waited);
                }
            }
            run(&mut s);
            None
        };
        let waited = first_token(Some(cap)).expect("let in under the cap");
        assert!(waited >= cap && waited < cap * 5, "{waited:?}");
        assert_eq!(first_token(None), None, "without the cap the more preferred ones keep coming first");
    }

    /// #579: deficit round robin among API keys within a priority: two keys of equal weight, one of them flooding, share the tokens let in (each request's prompt
    /// tokens not found in the cache and its tokens made) within 10% of half while both wait; a key of twice the weight has about two thirds. The replies are whole.
    #[test]
    fn keys_of_equal_weight_share_the_admitted_tokens() {
        let share = |weights: (u32, u32)| -> f64 {
            let rule = |label: &str, weight: u32| crate::ops::KeyRule { weight, ..crate::ops::KeyRule::new(label) };
            let keys = crate::ops::KeyPolicy { keys: vec![(1, rule("a", weights.0)), (2, rule("b", weights.1))], other: rule("other", 1) };
            let mut s = bounded(Fake::new(256, 256), 1, crate::ops::Admission { keys: Some(keys), ..Default::default() });
            // (key 1 floods: three times as many requests, all sent first)
            let a: Vec<_> = (0..120u32).map(|k| (add_as(&mut s, prompt(k + 1, 200), 40, 0, 1).0, prompt(k + 1, 200))).collect();
            let b: Vec<_> = (0..40u32).map(|k| (add_as(&mut s, prompt(500 + k, 200), 40, 0, 2).0, prompt(500 + k, 200))).collect();
            let mut guard = 0;
            while s.waiting.iter().any(|w| w.key == 2) {
                s.tick().unwrap();
                guard += 1;
                assert!(guard < 100_000);
            }
            let life = crate::ops::Life::default();
            let text = crate::ops::render_of(&s.rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
            let tokens = |k: &str| {
                text.lines().find_map(|l| l.strip_prefix(&format!("glyd_key_tokens_total{{key=\"{k}\"}} "))).map_or(0.0, |n| n.parse::<f64>().unwrap())
            };
            let (ta, tb) = (tokens("a"), tokens("b"));
            run(&mut s);
            for (rx, p) in a.iter().take(10).chain(b.iter().take(10)) {
                assert_eq!(collect(rx), (reference(p, 40), Finish::Length));
            }
            tb / (ta + tb)
        };
        let even = share((1, 1));
        assert!((even - 0.5).abs() <= 0.05, "the other key's share {even:.3}");
        let twice = share((1, 2));
        assert!((twice - 2.0 / 3.0).abs() <= 0.07, "the share of the key of twice the weight {twice:.3}");
    }

    /// #579: SGLang's preemption on arrival, served by priority: with every place taken by less preferred requests, a request more preferred by more than the
    /// threshold has the least preferred running one sent back for it and runs at once; the one sent back goes on once there is room, its stream whole (no token
    /// missing or sent twice: the made-up model's next token is a function of every token before it). Not past the threshold: it waits.
    #[test]
    fn a_more_preferred_request_has_a_running_one_sent_back_for_it() {
        let b = crate::ops::Admission { priority: true, preempt_over: Some(3), ..Default::default() };
        let mut s = bounded(Fake::new(64, 16), 2, b);
        let (l1, r1) = add_at(&mut s, prompt(1, 20), 30, 5);
        let (l2, r2) = add_at(&mut s, prompt(2, 20), 30, 5);
        for _ in 0..6 {
            s.tick().unwrap();
        }
        assert_eq!(s.active.len(), 2);
        // (within the threshold: it waits its turn)
        let (near, rn) = add_at(&mut s, prompt(3, 20), 5, 3);
        s.tick().unwrap();
        assert!(s.waiting.iter().any(|w| w.priority == 3) && r1.load(Relaxed) + r2.load(Relaxed) == 0);
        let (high, rh) = add_at(&mut s, prompt(4, 20), 5, 0);
        s.tick().unwrap();
        assert!(s.active.iter().any(|a| a.priority == 0), "the more preferred one runs at once");
        assert_eq!(r1.load(Relaxed) + r2.load(Relaxed), 1, "one less preferred one was sent back");
        run(&mut s);
        for (rx, k, n) in [(&l1, 1, 30), (&l2, 2, 30), (&near, 3, 5), (&high, 4, 5)] {
            assert_eq!(collect(rx), (reference(&prompt(k, 20), n), Finish::Length), "request {k}");
        }
        assert_eq!(rn.load(Relaxed) + rh.load(Relaxed), 0);
        assert!(s.stats.preempted >= 1);
    }

    /// #580: the order within a priority (`ops::Order`): by arrival; the most prompt tokens found in the cache first (`lpm`); the fewest not found there first
    /// (`shortest-prefill-first`); and the aging bound: one that has waited past it goes before those the order put ahead of it. The replies are whole.
    #[test]
    fn each_admission_order_lets_in_in_its_order_and_the_aging_bound_holds() {
        let shared = prompt(7, 64);
        let warm: Vec<u32> = shared.iter().copied().chain(prompt(8, 16)).collect();
        // three wait behind one that runs: a cold long prompt, a short one, and one whose 64 first tokens a finished request left in the cache
        let order = |o: crate::ops::Order, aging: std::time::Duration| -> Vec<u64> {
            let mut s = bounded(Fake::new(64, 128), 1, crate::ops::Admission { order: o, aging, ..Default::default() });
            let (r0, _) = add_at(&mut s, shared.clone(), 2, 0);
            run(&mut s);
            collect(&r0);
            let (r1, _) = add_at(&mut s, prompt(1, 30), 20, 0);
            s.tick().unwrap();
            let (cold, _) = add_at(&mut s, prompt(2, 96), 2, 0);
            let (short, _) = add_at(&mut s, prompt(3, 12), 2, 0);
            let (warm_rx, _) = add_at(&mut s, warm.clone(), 2, 0);
            let ids: Vec<u64> = s.waiting.iter().map(|w| w.id).collect();
            let mut admitted = Vec::new();
            while !s.idle() {
                s.tick().unwrap();
                for a in &s.active {
                    if ids.contains(&a.id) && !admitted.contains(&a.id) {
                        admitted.push(a.id);
                    }
                }
            }
            collect(&r1);
            for (rx, p) in [(&cold, prompt(2, 96)), (&short, prompt(3, 12)), (&warm_rx, warm.clone())] {
                assert_eq!(collect(rx), (reference(&p, 2), Finish::Length));
            }
            admitted.iter().map(|id| id - ids[0]).collect()
        };
        let long = std::time::Duration::from_secs(600);
        assert_eq!(order(crate::ops::Order::Fcfs, long), [0, 1, 2], "arrival");
        assert_eq!(order(crate::ops::Order::Lpm, long), [2, 0, 1], "the warm one first, then by arrival");
        assert_eq!(order(crate::ops::Order::ShortestPrefill, long), [1, 2, 0], "12 tokens, then the warm one's 16 not cached, then 96");
        // aging: past the bound, the cold one that came first goes first
        assert_eq!(order(crate::ops::Order::ShortestPrefill, std::time::Duration::ZERO), [0, 1, 2]);
    }

    /// #581: with a threshold of long prompts (vLLM's), a short prompt's first token does not wait for a long prompt to end: the long one's chunk is cut and the
    /// short one runs beside it; without the threshold the long one takes the step's whole budget until it ends. vLLM's adaptive floor gives long prompts read
    /// together an equal share of the step, and its bound of long prompts in a step lets a short one go beside the first long one while the next long one waits.
    #[test]
    fn a_short_prompts_first_token_does_not_wait_for_a_long_prompt() {
        let three = |k: Knobs| -> Sched<Fake> {
            let mut f = Fake::new(128, 32);
            f.batch = 4;
            let mut s = Sched::new(f, 4).knobs(k);
            add(&mut s, prompt(1, 400), 3);
            add(&mut s, prompt(2, 400), 3);
            add(&mut s, prompt(3, 6), 3);
            s
        };
        let state = |s: &Sched<Fake>| -> Vec<(usize, bool)> { s.active.iter().map(|a| (a.done, a.prefilling)).collect() };
        // without the threshold: the first long prompt alone, its whole budget
        let mut s = three(Knobs::default());
        s.tick().unwrap();
        assert_eq!(state(&s), [(32, true), (0, true), (0, true)]);
        // the threshold, one long prompt in a step at most: the first long one's 8 tokens and the short one's whole prompt (its first token), the other long one waits
        let mut s = three(Knobs { long_prefill: Some(8), max_long: Some(1), ..Knobs::default() });
        s.tick().unwrap();
        assert_eq!(state(&s), [(8, true), (0, true), (6, false)]);
        assert!(s.active[2].generated >= 1, "the short prompt's first token");
        // the adaptive floor: an equal share of the 32 tokens among the three
        let mut s = three(Knobs { long_prefill: Some(1), fair_share: true, ..Knobs::default() });
        s.tick().unwrap();
        assert_eq!(state(&s), [(10, true), (10, true), (6, false)]);
        run(&mut s);
    }

    /// The figures of /stats are one JSON object: a development build's name what the cache lost, a release build's are the counts a user reads and no more.
    #[test]
    fn stats_are_json_with_the_losses() {
        let v = glyd_gpu::json::parse(&stats_json()).expect("valid JSON");
        let user = [
            "prompt_tokens",
            "prefix_hit_tokens",
            "prefix_hit_rate_percent",
            "prefix_window_lost",
            "prefix_window_lost_tokens",
            "preemptions",
            "swapped",
            "swap_no_room",
            "steps",
            "rows",
            "running",
            "waiting",
        ];
        let dev = ["before_ms", "lost_blocks", "heavy_blocks", "taken_back", "ended_for_loss", "prefill_rounds", "wide_passes", "wide_tokens"];
        for k in user {
            assert!(v.get(k).is_some(), "no {k}");
        }
        for k in dev {
            assert_eq!(v.get(k).is_some(), cfg!(feature = "dev"), "{k}");
        }
    }

    /// The tokens a request got and how its sequence ended, an error included.
    fn outcome(rx: &Receiver<Ev>) -> (Vec<u32>, std::result::Result<Finish, String>) {
        let mut out = Vec::new();
        loop {
            match rx.recv().expect("the sequence ends") {
                Ev::Token(t) => out.push(t),
                Ev::Lp(_) | Ev::Progress(_) => {}
                Ev::End(f) => return (out, f.map_err(|e| e.msg)),
            }
        }
    }

    fn heavy_quarter(t: u32) -> bool {
        t.is_multiple_of(4)
    }

    fn heavy_all(_: u32) -> bool {
        true
    }

    /// The extra memory is too small for the sequences together: sequences hold blocks it could not store exactly, their steps are taken back, and every stream is what it would be alone, whole, with no token from a lost block.
    #[test]
    fn a_full_extra_memory_takes_steps_back_and_every_stream_goes_on_whole() {
        let mut f = Fake::new(64, 16);
        f.heavy = heavy_quarter;
        f.slabs = 10;
        let mut s = Sched::new(f, 4);
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 40, 60)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 20).0).collect();
        run(&mut s);
        assert!(s.be.voided > 0, "the extra memory was enough: the test says nothing");
        assert!(s.stats.taken_back > 0);
        for (p, rx) in prompts.iter().zip(&rxs) {
            let (got, f) = collect(rx);
            assert_eq!(got, reference(p, 20), "a token came from a lost block, or the stream has a gap");
            assert_eq!(f, Finish::Length);
        }
        assert_eq!(s.be.slabs_used, 0, "the extra memory the sequences held is back");
        assert_eq!(s.available(), 64);
    }

    /// The same where the blocks run out while the sequences decode (short prompts, long replies, a new block for every 16 tokens): a row whose token was stored in a lost block has its output taken back.
    #[test]
    fn a_full_extra_memory_during_decode_steps_takes_the_rows_back() {
        let mut f = Fake::new(64, 16);
        f.heavy = heavy_all;
        f.slabs = 10;
        let mut s = Sched::new(f, 4);
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 80, 10)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 100).0).collect();
        run(&mut s);
        assert!(s.be.voided > 0, "the extra memory was enough: the test says nothing");
        for (p, rx) in prompts.iter().zip(&rxs) {
            let (got, f) = collect(rx);
            assert_eq!(got, reference(p, 100), "a token came from a lost block, or the stream has a gap");
            assert_eq!(f, Finish::Length);
        }
        assert_eq!(s.be.slabs_used, 0);
        assert_eq!(s.available(), 64);
    }

    /// Requests that fit the extra memory alone are never ended for the others' use of it: however often they are lost while others run, they end up running alone, and are served.
    #[test]
    fn requests_that_fit_alone_are_served_however_the_others_use_the_extra_memory() {
        let mut f = Fake::new(64, 16);
        f.heavy = heavy_all;
        f.slabs = 7;
        let mut s = Sched::new(f, 4);
        // each needs 6 blocks: it fits alone (7), two never fit together
        let prompts: Vec<Vec<u32>> = (0..8).map(|k| prompt(k + 100, 70)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 20).0).collect();
        run(&mut s);
        assert!(s.stats.taken_back > 3, "taken back {}: the test says nothing", s.stats.taken_back);
        for (p, rx) in prompts.iter().zip(&rxs) {
            assert_eq!(outcome(rx), (reference(p, 20), Ok(Finish::Length)), "a request that fits alone was ended, or has a wrong token");
        }
        assert_eq!(s.stats.ended_lost, 0);
        assert_eq!(s.be.slabs_used, 0);
    }

    /// What finished prompts keep in the cache holds extra memory too: a request that is lost while others run, and again alone because of what they left, runs a third time with the cache given up, and is served.
    #[test]
    fn pages_kept_for_later_prompts_do_not_end_a_request_that_fits_alone() {
        let mut f = Fake::new(64, 16);
        f.heavy = heavy_all;
        f.chunks = 7;
        f.slabs = 0;
        let mut s = Sched::new(f, 2);
        // a big request (6 blocks: the whole of the first extra memory but one) and a small one (3 blocks, kept in the cache when it ends): together they do not fit
        let (pa, pb) = (prompt(120, 90), prompt(121, 40));
        let ra = add(&mut s, pa.clone(), 5).0;
        let rb = add(&mut s, pb.clone(), 5).0;
        run(&mut s);
        assert_eq!(outcome(&rb), (reference(&pb, 5), Ok(Finish::Length)));
        assert_eq!(outcome(&ra), (reference(&pa, 5), Ok(Finish::Length)), "ended for what another request left in the cache");
        assert!(s.stats.taken_back >= 1);
        assert_eq!(s.stats.ended_lost, 0);
    }

    /// Whatever the mix of requests and however the cache's pages and the others' use of the extra memory fall, a request that fits alone is served whole (random requests, the first extra memory the size of the biggest, pages kept for later prompts holding it).
    #[test]
    fn no_request_that_fits_alone_is_ended_whatever_the_mix() {
        for seed in 1..=std::env::var("GLYD_TEST_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(12u64) {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            let mut rnd = move |m: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % m
            };
            let mut f = Fake::new(96, 16);
            f.heavy = heavy_all;
            f.chunks = 8;
            f.slabs = 0;
            // (every other seed with a round that is one step of the rows and the prompts' chunks)
            (f.one_step, f.batch) = (seed % 2 == 0, if seed % 2 == 0 { 4 } else { 1 });
            let users = 2 + (seed % 3) as usize;
            let mut s = Sched::new(f, users);
            // 8 blocks at the most a request (prompt and reply): each fits alone; some begin as an earlier one, so that finished prompts are kept
            let bases: Vec<Vec<u32>> = (0..3).map(|k| prompt(200 + k, 48)).collect();
            let reqs: Vec<(Vec<u32>, usize)> = (0..24)
                .map(|_| {
                    let mut p = if rnd(3) == 0 { bases[rnd(3) as usize].clone() } else { Vec::new() };
                    p.extend(prompt(300 + rnd(50) as u32, 16 + rnd(60) as usize));
                    p.truncate(100);
                    let n = 1 + rnd(120 - p.len() as u64 - 1).min(20) as usize;
                    (p, n)
                })
                .collect();
            let rxs: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rxs) {
                assert_eq!(outcome(rx), (reference(p, *n), Ok(Finish::Length)), "seed {seed}: a request that fits alone was ended or has a wrong token");
            }
            assert_eq!(s.stats.ended_lost, 0, "seed {seed}");
            assert_eq!(s.be.chunks_used, s.be.state.iter().filter(|&&st| st == 3).count(), "seed {seed}: the first extra memory is held by pages that hold it");
        }
    }

    /// Requests stopped at random moments (waiting, running, held back, sent to run alone) while the extra memory runs out leave nothing behind: every page is back, every unit of the extra memory held is held by a page that holds it, no request
    /// that fits alone is ended with an error, and a stopped request has a first part of its tokens and nothing wrong in it.
    #[test]
    fn requests_stopped_at_random_moments_leave_nothing_behind() {
        for seed in 1..=std::env::var("GLYD_TEST_SEEDS").ok().and_then(|v| v.parse().ok()).unwrap_or(12u64) {
            let mut x = seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) | 1;
            let mut rnd = move |m: u64| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x % m
            };
            let mut f = Fake::new(80, 16);
            f.heavy = heavy_all;
            f.chunks = 6;
            f.slabs = 2;
            let mut s = Sched::new(f, 2 + (seed % 4) as usize);
            let reqs: Vec<(Vec<u32>, usize)> = (0..20).map(|_| (prompt(400 + rnd(40) as u32, 16 + rnd(40) as usize), 1 + rnd(25) as usize)).collect();
            let made: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n)).collect();
            let mut ticks = 0;
            while !s.idle() {
                s.tick().unwrap();
                ticks += 1;
                assert!(ticks < 100_000, "seed {seed}: the scheduler does not finish");
                if rnd(7) == 0 {
                    made[rnd(reqs.len() as u64) as usize].1.store(true, Relaxed);
                }
            }
            for ((p, n), (rx, _)) in reqs.iter().zip(&made) {
                let (got, end) = outcome(rx);
                let want = reference(p, *n);
                match end {
                    Ok(Finish::Length) => assert_eq!(got, want, "seed {seed}"),
                    Ok(Finish::Stopped) => assert!(want.starts_with(&got), "seed {seed}: a stopped request has a wrong token"),
                    other => panic!("seed {seed}: ended {other:?}"),
                }
            }
            assert_eq!(s.available(), 80, "seed {seed}");
            s.clear_cache().unwrap();
            assert_eq!((s.be.chunks_used, s.be.slabs_used), (0, 0), "seed {seed}: extra memory is held by nothing");
        }
    }

    /// A request that does not fit the extra memory even alone ends with an error in words; the others are served, and their streams are whole.
    #[test]
    fn a_request_that_cannot_fit_the_extra_memory_alone_ends_with_an_error_in_words() {
        let mut f = Fake::new(64, 16);
        f.heavy = heavy_all;
        f.slabs = 3;
        let mut s = Sched::new(f, 4);
        let (big, _) = add(&mut s, prompt(1, 100), 5);
        let (small, _) = add(&mut s, prompt(2, 30), 5);
        run(&mut s);
        let (got, f) = outcome(&big);
        assert!(got.is_empty(), "no token of a request that never fit");
        assert_eq!(f, Err(ALONE_MESSAGE.to_string()));
        assert!(ALONE_MESSAGE.contains("cannot hold this request"));
        let (got, f) = outcome(&small);
        assert_eq!((got, f), (reference(&prompt(2, 30), 5), Ok(Finish::Length)));
        assert_eq!(s.stats.ended_lost, 1);
        assert_eq!(s.be.slabs_used, 0);
        assert_eq!(s.available(), 64);
    }

    /// A block kept in the second extra memory is not kept for a later prompt (the scarce memory goes back as soon as its sequence ends), and a block that is not is.
    #[test]
    fn heavy_blocks_are_not_kept_for_later_prompts_and_their_memory_goes_back() {
        let mut f = Fake::new(32, 64);
        f.heavy = heavy_all;
        f.slabs = 100;
        let mut s = Sched::new(f, 2);
        let a = prompt(7, 100);
        let ra = add(&mut s, a.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&ra).0, reference(&a, 10));
        assert_eq!(s.be.slabs_used, 0, "the extra memory the ended sequence held is back");
        assert!(s.stats.heavy_blocks > 0);
        let hits = s.stats.hit;
        let rb = add(&mut s, a.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&rb).0, reference(&a, 10));
        assert_eq!(s.stats.hit, hits, "heavy blocks were found in the cache");
        // blocks with nothing heavy in them are kept as before
        s.be.heavy = |_| false;
        let b = prompt(9, 100);
        let rc = add(&mut s, b.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&rc).0, reference(&b, 10));
        let hits = s.stats.hit;
        let rd = add(&mut s, b.clone(), 10).0;
        run(&mut s);
        assert_eq!(collect(&rd).0, reference(&b, 10));
        assert!(s.stats.hit - hits >= 80);
    }

    /// Where the status's rings have overflowed any block may be lost: every running sequence's step is taken back, the cache of finished prompts is dropped, and every stream still goes on whole.
    #[test]
    fn a_ring_that_overflowed_takes_back_every_running_sequence() {
        let mut f = Fake::new(64, 16);
        f.overflow_at = Some(5);
        let mut s = Sched::new(f, 4);
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 60, 40)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 30).0).collect();
        run(&mut s);
        assert!(s.stats.taken_back >= 4, "taken back: {}", s.stats.taken_back);
        for (p, rx) in prompts.iter().zip(&rxs) {
            assert_eq!(collect(rx), (reference(p, 30), Finish::Length));
        }
        assert_eq!(s.available(), 64);
    }

    /// A logit bias acts where the draws come from the GPU's 64 largest logits and where they come from the row: a token that is last of the row, which no candidate shows, is the choice whatever the sampling
    /// is, and a request with no bias still takes its draw from the candidates (it reads no row).
    #[test]
    fn a_logit_bias_acts_on_the_gpu_path_and_the_host_path_alike() {
        for gpu_top in [true, false] {
            let mut f = Fake::new(64, 32);
            f.gpu_top = gpu_top;
            let mut s = Sched::new(f, 4);
            let p = prompt(3, 40);
            let ask = |s: &mut Sched<Fake>, params: Params| {
                let (tx, rx) = channel();
                s.submit(Submit {
                    prompt: p.clone(),
                    reply: Reply { params, max_new: 12, ignore_eos: false, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 },
                    out: tx,
                    abort: Arc::new(AtomicBool::new(false)),
                    resumed: Default::default(),
                    cached: Default::default(),
                    created: Default::default(),
                    scope: 0,
                    pin: 0,
                    priority: 0,
                    key: 0,
                    images: Vec::new(),
                });
                run(s);
                collect(&rx)
            };
            let base = Params { temperature: 1.0, top_k: 20, seed: 4, ..Params::default() };
            // no bias: drawn from the candidates (the row is not read where there are candidates)
            let reads = s.be.logit_reads;
            let (plain, _) = ask(&mut s, base.clone());
            assert_eq!(plain.len(), 12);
            assert_eq!(s.be.logit_reads - reads > 0, !gpu_top, "gpu_top {gpu_top}: the row is read {} times", s.be.logit_reads - reads);
            // a bias of 100 on token 2000, last of the 2,048: every token of the reply, drawn and greedy
            for t in [1.0f32, 0.0] {
                let (got, finish) = ask(&mut s, Params { temperature: t, logit_bias: vec![(2000, 100.0)], ..base.clone() });
                assert_eq!((got, finish), (vec![2000; 12], Finish::Length), "gpu_top {gpu_top}, temperature {t}");
            }
            // a bias that is not enough leaves the greedy choice (the model's token has 10.0, the biased one -5.0 + 8.0 = 3.0), and one that is enough moves it
            let (got, _) = ask(&mut s, Params { temperature: 0.0, logit_bias: vec![(1500, 8.0)], ..Params::default() });
            assert!(got.iter().all(|&t| t != 1500), "gpu_top {gpu_top}: a bias that does not overtake");
            let (got, _) = ask(&mut s, Params { temperature: 0.0, logit_bias: vec![(1500, 16.0)], ..Params::default() });
            assert_eq!(got, vec![1500; 12], "gpu_top {gpu_top}: a bias that overtakes");
        }
    }

    /// #576: a request that asks for its prompt's log-probabilities has an `Lp` of each of its prompt's tokens after the first before the reply's own, each of the
    /// model's row after the tokens before it (on the GPU's candidates and on the row), though the cache holds the prompt from a request before: the prompt is read
    /// a token a step. The reply is the same tokens as without, with its own log-probabilities; the prompt's sum is the same on a second run.
    #[test]
    fn the_prompts_log_probabilities_come_first_and_change_no_token() {
        let p: Vec<u32> = (0..40u32).map(|i| 1 + (i * 37 + 11) % 2000).collect();
        /// The events of one request for `p` (its prompt's log-probabilities where `prompt_lps` asks, the reply's always) on `s`.
        fn go<B: ModelStep>(s: &mut Sched<B>, p: &[u32], prompt_lps: Option<usize>) -> (Vec<Lp>, Vec<u32>, Finish) {
            let (tx, rx) = channel();
            let params = Params { temperature: 0.0, prompt_logprobs: prompt_lps, ..Params::default() };
            s.submit(Submit {
                prompt: p.to_vec(),
                reply: Reply { params, max_new: 6, logprobs: Some(1), ..reply(6) },
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(s);
            let (mut lps, mut toks) = (Vec::new(), Vec::new());
            loop {
                match rx.recv().expect("the sequence ends") {
                    Ev::Lp(l) => lps.push(l),
                    Ev::Progress(_) => {}
                    Ev::Token(t) => toks.push(t),
                    Ev::End(f) => return (lps, toks, f.expect("no error")),
                }
            }
        }
        fn check<B: ModelStep>(s: &mut Sched<B>, p: &[u32], by_top: bool, what: &str) {
            let (plain_lps, plain, finish) = go(s, p, None);
            assert_eq!((plain.clone(), finish), (reference(p, 6), Finish::Length), "{what}");
            let (lps, toks, _) = go(s, p, Some(2));
            assert_eq!(toks, plain, "asking for the prompt's log-probabilities changed a token ({what})");
            let (prompt_part, reply_part) = lps.split_at(p.len() - 1);
            assert_eq!(reply_part, plain_lps.as_slice(), "the reply's own log-probabilities follow the prompt's ({what})");
            for (j, lp) in prompt_part.iter().enumerate() {
                let at = j + 1;
                let whole = crate::sampler::logprobs_of(&row_of(next_of(&p[..at])), p[at], 2, None);
                assert_eq!(*lp, Lp { rank: lp.rank, ..whole.clone() }, "place {at} ({what})");
                // (past the candidates the GPU gave, the rank is the least it can be: one past them)
                let given = if by_top { crate::sampler::emu::top(&row_of(next_of(&p[..at]))).len() as u32 } else { u32::MAX };
                assert_eq!(lp.rank, whole.rank.min(given.saturating_add(1)), "place {at}'s rank ({what})");
            }
            let sum = |l: &[Lp]| l.iter().map(|x| x.logprob).sum::<f64>();
            assert_eq!(sum(prompt_part), sum(&go(s, p, Some(0)).0[..p.len() - 1]), "a second run scores the text the same ({what})");
        }
        for gpu_top in [true, false] {
            let mut f = Fake::new(64, 32);
            f.gpu_top = gpu_top;
            check(&mut Sched::new(f, 4), &p, gpu_top, &format!("two passes, gpu_top {gpu_top}"));
        }
        let mut f = Fake::new(64, 32);
        (f.one_step, f.batch) = (true, 8);
        check(&mut Sched::new(f, 4), &p, false, "one step");
        let mut f = SlotFake::new(2, 256, 16);
        (f.one_step, f.batch) = (true, 2);
        check(&mut Sched::new(f, 2), &p, false, "slots");
        // (a step that makes them in the prompt's own passes: the same figures and tokens, each pass a chunk of the prompt with the head on its rows, the prompt read
        // whole each time though the cache holds it; and asked to read them a step a token, it does)
        let chunks: Vec<(usize, usize)> = vec![(0, 32), (32, 8)];
        for one_step in [false, true] {
            let mut f = Fake::new(64, 32);
            (f.scores, f.one_step, f.batch) = (true, one_step, 8);
            let mut s = Sched::new(f, 4);
            check(&mut s, &p, false, &format!("own passes, one_step {one_step}"));
            assert_eq!(s.be.scored, [&chunks[..], &chunks[..]].concat());
            let mut f = Fake::new(64, 32);
            (f.scores, f.one_step, f.batch) = (true, one_step, 8);
            let mut s = Sched::new(f, 4).scoring_by_steps(true);
            check(&mut s, &p, false, &format!("own passes not asked for, one_step {one_step}"));
            assert!(s.be.scored.is_empty());
            let mut f = SlotFake::new(2, 256, 16);
            (f.scores, f.one_step, f.keeps, f.batch) = (true, one_step, true, 2);
            let mut s = Sched::new(f, 2);
            check(&mut s, &p, false, &format!("slots, own passes, one_step {one_step}"));
            assert_eq!(s.be.scored, [(0, 16), (16, 16), (32, 8), (0, 16), (16, 16), (32, 8)]);
        }
    }

    /// A request for `p` greedily, its prompt's log-probabilities asked for where `lps`, `max` tokens of reply.
    fn ask_scored<B: ModelStep>(s: &mut Sched<B>, p: &[u32], lps: bool, max: usize) -> (Receiver<Ev>, Arc<AtomicU32>) {
        let ((tx, rx), cached) = (channel(), Arc::new(AtomicU32::new(0)));
        s.submit(Submit {
            prompt: p.to_vec(),
            reply: Reply { params: Params { temperature: 0.0, prompt_logprobs: lps.then_some(1), ..Params::default() }, ..reply(max) },
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        (rx, cached)
    }

    /// A finished request's log-probabilities and tokens.
    fn collect_both(rx: &Receiver<Ev>) -> (Vec<Lp>, Vec<u32>) {
        let (mut lps, mut toks) = (Vec::new(), Vec::new());
        loop {
            match rx.recv().expect("the sequence ends") {
                Ev::Lp(l) => lps.push(l),
                Ev::Token(t) => toks.push(t),
                Ev::Progress(_) => {}
                Ev::End(f) => {
                    f.expect("no error");
                    return (lps, toks);
                }
            }
        }
    }

    /// What a prompt's own log-probabilities are to be on the made-up models.
    fn lps_of(p: &[u32]) -> Vec<Lp> {
        (1..p.len()).map(|at| logprobs_of(&row_of(next_of(&p[..at])), p[at], 1, None)).collect()
    }

    /// A prompt whose log-probabilities are made in its own passes runs alone in them, a chunk a round: a sequence that is decoding has a token every round
    /// meanwhile, and a short prompt that comes after it is read between its passes, as beside a plain long prompt, not after all of them.
    #[test]
    fn a_scored_prompt_holds_up_no_other_request() {
        for one_step in [false, true] {
            let mut f = SlotFake::new(3, 1024, 32);
            (f.scores, f.one_step, f.batch) = (true, one_step, 3);
            let mut s = Sched::new(f, 3);
            let (run_p, long, short) = (prompt(1, 20), prompt(2, 300), prompt(3, 20));
            let (running, _) = ask_scored(&mut s, &run_p, false, 60);
            s.tick().unwrap();
            s.tick().unwrap();
            let (scored, _) = ask_scored(&mut s, &long, true, 4);
            s.tick().unwrap();
            let (after, _) = ask_scored(&mut s, &short, false, 4);
            // (events are sent by a thread of their own, so the rounds are counted by what the step ran; a step of two passes may leave a round without its decode
            // step after a prompt was let in, `MAX_SKIPS`)
            let (mut most, mut idle) = (0, 0);
            while !s.be.begun.contains(&short[0]) {
                let (steps, passes) = (s.be.steps.len(), s.be.scored.len());
                s.tick().unwrap();
                idle += (s.be.steps.len() == steps) as usize;
                assert!(s.be.scored.len() <= passes + 1, "two passes of the scored prompt in a round");
                most += 1;
            }
            assert!(
                idle <= if one_step { 0 } else { MAX_SKIPS as usize },
                "{idle} rounds without a token for the sequence that is decoding (one_step {one_step})"
            );
            assert!(most <= 3, "the short prompt began {most} rounds after it came (one_step {one_step})");
            assert!(s.be.scored.len() < 10, "the scored prompt is still on its passes");
            run(&mut s);
            assert_eq!(collect(&running).0, reference(&run_p, 60));
            assert_eq!(collect(&after).0, reference(&short, 4));
            assert_eq!(collect_both(&scored), (lps_of(&long), reference(&long, 4)), "one_step {one_step}");
            assert_eq!(s.be.scored.iter().map(|x| x.1).sum::<usize>(), long.len());
        }
    }

    /// The part of a plain chunk that a scored prompt has beside rows that decode is what its last pass took without its head, rounded down, never none of it.
    #[test]
    fn a_scored_chunk_is_as_long_as_a_plain_one() {
        for (head, took, eighths) in [(0.0, 100.0, 8), (25.0, 100.0, 6), (26.0, 100.0, 5), (50.0, 100.0, 4), (99.0, 100.0, 1), (100.0, 100.0, 1), (0.0, 0.0, 8)]
        {
            assert_eq!(eighths_without(head, took), eighths, "{head} of {took}");
        }
    }

    /// A sequence sent back to wait while its prompt is read for its log-probabilities runs the prompt again from its start and sends each of them once, in order;
    /// and what its passes wrote is in the cache for the next request with the same prompt.
    #[test]
    fn a_scored_prompt_sent_back_sends_each_figure_once() {
        for one_step in [false, true] {
            let mut f = Fake::new(64, 32);
            (f.scores, f.one_step, f.batch) = (true, one_step, 8);
            let mut s = Sched::new(f, 4);
            let p = prompt(5, 150);
            let (rx, _) = ask_scored(&mut s, &p, true, 5);
            s.tick().unwrap();
            s.tick().unwrap();
            assert_eq!((s.active[0].done, s.active[0].scored), (64, Some(64)));
            s.preempt(0, false, Sent::Room).unwrap();
            run(&mut s);
            assert_eq!(s.stats.preempted, 1);
            assert_eq!(s.be.scored.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 32, 0, 32, 64, 96, 128], "one_step {one_step}");
            let got = collect_both(&rx);
            assert_eq!(got, (lps_of(&p), reference(&p, 5)), "one_step {one_step}");
            let (rx, cached) = ask_scored(&mut s, &p, false, 5);
            run(&mut s);
            assert_eq!((collect(&rx).0, cached.load(Relaxed)), (reference(&p, 5), 144), "the next request finds the prompt's blocks");
        }
    }

    /// The step is told each sequence's prompt length as it takes a slot (`ModelStep::prompt_len`), before its first chunk: the request's whole prompt,
    /// also where its log-probabilities are asked and all but its first token run a step each, as written tokens do; and a next turn that goes on in a
    /// kept slot is told its own, longer one. A model whose attention masks a written token's keys by its prompt reads it (`Dyn::prompt_is`).
    #[test]
    fn a_step_is_told_each_sequences_whole_prompt_as_it_takes_a_slot() {
        let ask = |s: &mut Sched<SlotFake>, p: &[u32], prompt_lps: Option<usize>| -> Vec<u32> {
            let (tx, rx) = channel();
            let params = Params { temperature: 0.0, prompt_logprobs: prompt_lps, ..Params::default() };
            s.submit(Submit {
                prompt: p.to_vec(),
                reply: Reply { params, max_new: 5, ..reply(5) },
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(s);
            let mut toks = Vec::new();
            loop {
                match rx.recv().expect("the sequence ends") {
                    Ev::Token(t) => toks.push(t),
                    Ev::End(f) => {
                        f.expect("no error");
                        return toks;
                    }
                    _ => {}
                }
            }
        };
        let p: Vec<u32> = (0..40u32).map(|i| 1 + (i * 37 + 11) % 2000).collect();
        for scores in [false, true] {
            let mut f = SlotFake::new(1, 256, 16);
            (f.keeps, f.scores) = (true, scores);
            let mut s = Sched::new(f, 1);
            // (a prompt of three chunks: told once, its 40 tokens, in the one slot)
            let first = ask(&mut s, &p, None);
            assert_eq!(s.be.told, [(0, 40)]);
            // (the prompt's log-probabilities asked: one token is its prompt pass and 39 run a step each, or its own passes make them, and the step is told all 40)
            let scored = ask(&mut s, &p, Some(1));
            assert_eq!((scored == first, &s.be.told[1..]), (true, &[(0, 40)][..]));
            // (the next turn, the first with its reply and three tokens more: its own prompt's length, though it goes on in the kept slot)
            let next: Vec<u32> = p.iter().chain(&first).copied().chain([7, 8, 9]).collect();
            ask(&mut s, &next, None);
            assert_eq!(s.be.told.last(), Some(&(0, p.len() + first.len() + 3)));
            assert!(s.be.told.len() >= 3, "{:?}", s.be.told);
        }
    }

    /// Every token of a request that asks for log-probabilities comes with its own (an `Ev::Lp` before it, the end-of-sequence token's before the end), from the row as the model made it (the same on the
    /// GPU's candidates and on the row), whatever the sampling is, and asking for them changes no token.
    #[test]
    fn log_probabilities_ride_with_the_tokens() {
        let events = |rx: &Receiver<Ev>| {
            let (mut lps, mut toks) = (Vec::new(), Vec::new());
            loop {
                match rx.recv().expect("the sequence ends") {
                    Ev::Lp(l) => lps.push(l),
                    Ev::Progress(_) => {}
                    Ev::Token(t) => toks.push(t),
                    Ev::End(f) => return (lps, toks, f.expect("no error")),
                }
            }
        };
        for gpu_top in [true, false] {
            let p = prompt(8, 30);
            let go = |logprobs: Option<usize>, params: Params, eos: Vec<i64>| {
                let mut f = Fake::new(64, 32);
                f.gpu_top = gpu_top;
                f.eos = eos;
                let mut s = Sched::new(f, 4);
                s.eos = s.be.eos.clone();
                let (tx, rx) = channel();
                s.submit(Submit {
                    prompt: p.clone(),
                    reply: Reply { params, max_new: 10, ignore_eos: false, logprobs, stop_ids: Vec::new(), progress: false, adapter: 0 },
                    out: tx,
                    abort: Arc::new(AtomicBool::new(false)),
                    resumed: Default::default(),
                    cached: Default::default(),
                    created: Default::default(),
                    scope: 0,
                    pin: 0,
                    priority: 0,
                    key: 0,
                    images: Vec::new(),
                });
                run(&mut s);
                (events(&rx), s.be.logit_reads)
            };
            let greedy = Params { temperature: 0.0, ..Params::default() };
            let drawn = Params { temperature: 0.9, top_k: 20, seed: 12, ..Params::default() };
            for params in [greedy, drawn] {
                let ((none_lps, none_toks, _), _) = go(None, params.clone(), vec![0]);
                assert!(none_lps.is_empty(), "no log-probabilities were asked for");
                let ((lps, toks, finish), _) = go(Some(3), params.clone(), vec![0]);
                assert_eq!((toks.clone(), finish), (none_toks, Finish::Length), "asking for log-probabilities changed a token (gpu_top {gpu_top}, {params:?})");
                assert_eq!(lps.len(), toks.len());
                for (lp, &t) in lps.iter().zip(&toks) {
                    assert_eq!(lp.token, t);
                    assert_eq!(*lp, crate::sampler::logprobs_of(&row_of(t), t, 3, None), "gpu_top {gpu_top}");
                    // the row has 10.0 for the token the model chose, 5.0 for the next, and -5.0 for 2,046 others
                    let lse = (10f64.exp() + 5f64.exp() + 2046.0 * (-5f64).exp()).ln();
                    let x = row_of(t)[t as usize] as f64;
                    assert!((lp.logprob - (x - lse)).abs() < 1e-9, "{} against {}", lp.logprob, x - lse);
                    assert_eq!(lp.top.len(), 3);
                }
            }
            // the end-of-sequence token is a token with its own log-probability, before the end, and no token event
            let r = reference(&p, 10);
            let (lps, toks, finish) = go(Some(1), Params { temperature: 0.0, ..Params::default() }, vec![r[4] as i64]).0;
            let first = r.iter().position(|&t| t == r[4]).unwrap();
            assert_eq!((toks.clone(), finish), (r[..first].to_vec(), Finish::Stop));
            assert_eq!(lps.len(), toks.len() + 1, "the end token's log-probability comes too");
            assert_eq!(lps.last().unwrap().token, r[4]);
        }
        // with the candidates of the GPU, a request that asks for log-probabilities and draws reads the row (its log-sum-exp is the row's); one that does not, does not
        let mut f = Fake::new(64, 32);
        f.gpu_top = true;
        let mut s = Sched::new(f, 4);
        let (tx, rx) = channel();
        s.submit(Submit {
            prompt: prompt(2, 20),
            reply: Reply {
                params: Params { temperature: 1.0, top_k: 20, seed: 3, ..Params::default() },
                max_new: 6,
                ignore_eos: false,
                logprobs: None,
                stop_ids: Vec::new(),
                progress: false,
                adapter: 0,
            },
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        run(&mut s);
        let _ = events(&rx);
        assert_eq!(s.be.logit_reads, 0, "a draw from the candidates reads no row");
        // penalties change some logits: the candidates and those tokens' own give the tokens the whole row gives, and no row is read (a top-k of 2: the made-up
        // rows tie most tokens at -5, the last candidate's, so a top-k reaching them would be the row's)
        let penalised = |gpu_top: bool| {
            let mut f = Fake::new(64, 32);
            f.gpu_top = gpu_top;
            let mut s = Sched::new(f, 4);
            let (tx, rx) = channel();
            s.submit(Submit {
                prompt: prompt(2, 20),
                reply: Reply {
                    params: Params { temperature: 1.0, top_k: 2, repetition_penalty: 1.3, frequency_penalty: 0.2, seed: 3, ..Params::default() },
                    max_new: 8,
                    ignore_eos: true,
                    logprobs: None,
                    stop_ids: Vec::new(),
                    progress: false,
                    adapter: 0,
                },
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(&mut s);
            let toks = events(&rx).1;
            (toks, s.be.logit_reads)
        };
        let ((by_cands, reads), (by_row, _)) = (penalised(true), penalised(false));
        assert_eq!(by_cands.len(), 8);
        assert_eq!(by_cands, by_row, "the candidates' draw is the row's");
        assert_eq!(reads, 0, "penalties drawn from the candidates read no row");
    }

    /// Requests that change their rows (penalties, a bias, an allowed list, a least length) and requests that do not, in the same steps, on a fake whose candidates, sums and buckets are
    /// a GPU's of the rows the draws see (`ModelStep::procs`): every request's tokens are the ones it has alone, and the ones the host's draws from the whole rows give, and no row is
    /// read: greedy, a top-k, a top-p, a min-p, a draw over the whole row (its buckets) and a top-k past the candidates (its buckets too).
    #[test]
    fn requests_that_change_their_rows_draw_on_the_gpu_as_on_the_host() {
        let kinds = [
            Params { temperature: 0.0, ..Params::default() },
            Params { temperature: 0.9, top_k: 20, seed: 5, ..Params::default() },
            Params { temperature: 0.0, repetition_penalty: 1.4, ..Params::default() },
            Params { temperature: 1.0, top_p: 0.9, presence_penalty: 0.8, frequency_penalty: 0.3, seed: 7, ..Params::default() },
            Params { temperature: 0.8, min_p: 0.05, logit_bias: vec![(3, 6.0), (900, -100.0)], seed: 9, ..Params::default() },
            Params { temperature: 1.2, allowed: (1..1001).step_by(3).collect(), seed: 11, ..Params::default() },
            Params { temperature: 0.7, top_k: 100, repetition_penalty: 1.2, seed: 13, ..Params::default() },
            Params { temperature: 0.0, min_tokens: 6, frequency_penalty: 0.5, ..Params::default() },
        ];
        let go = |gpu_top: bool, which: &[usize]| {
            let mut f = Fake::new(64, 32);
            f.gpu_top = gpu_top;
            f.batch = 8;
            let mut s = Sched::new(f, 8);
            s.eos = vec![0];
            let rxs: Vec<_> = which
                .iter()
                .map(|&k| {
                    let reply =
                        Reply { params: kinds[k].clone(), max_new: 12, ignore_eos: false, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
                    add_reply(&mut s, prompt(k as u32 + 3, 9 + 4 * k), reply)
                })
                .collect();
            run(&mut s);
            assert_eq!(s.stats.row_reads as usize, s.be.logit_reads);
            (rxs.iter().map(|r| collect(r).0).collect::<Vec<_>>(), s.be.logit_reads)
        };
        let all: Vec<usize> = (0..kinds.len()).collect();
        let (together, reads) = go(true, &all);
        let (host, host_reads) = go(false, &all);
        assert_eq!(together, host, "the GPU's draws against the host's");
        assert_eq!(reads, 0, "no row read");
        assert!(host_reads > 0);
        for k in all {
            assert_eq!(go(true, &[k]).0[0], together[k], "{:?} alone", kinds[k]);
        }
    }

    /// vLLM's stop_token_ids and min_tokens in the scheduler: a stop token ends the reply as the end token does (counted, not in the reply), and no end or stop token may be chosen before min_tokens tokens: the reply is
    /// at least as long, though the model would have ended it sooner.
    #[test]
    fn stop_tokens_and_a_least_length() {
        let p = prompt(11, 30);
        let r = reference(&p, 12);
        let run_with = |stop_ids: Vec<u32>, min_tokens: usize, eos: Vec<i64>| {
            let mut f = Fake::new(64, 32);
            f.eos = eos;
            f.gpu_top = true;
            // (the model's tokens are hashes: with the row of logits the fake gives, a token that is not the model's has a logit of -5 and is chosen only where the largest is taken out)
            let mut s = Sched::new(f, 4);
            s.eos = s.be.eos.clone();
            let (tx, rx) = channel();
            s.submit(Submit {
                prompt: p.clone(),
                reply: Reply {
                    params: Params { temperature: 0.0, min_tokens, ..Params::default() },
                    max_new: 12,
                    ignore_eos: false,
                    logprobs: None,
                    stop_ids,
                    progress: false,
                    adapter: 0,
                },
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(&mut s);
            collect(&rx)
        };
        // a stop token: the reply ends where the model says it, before it
        let at = 4;
        let (got, f) = run_with(vec![r[at]], 0, vec![0]);
        let first = r.iter().position(|&t| t == r[at]).unwrap();
        assert_eq!((got, f), (r[..first].to_vec(), Finish::Stop));
        // a least length: the end token the model says at `first` is not chosen before the length asked for (the model's next token, the second of its row, is then)
        let (got, f) = run_with(vec![], first + 3, vec![r[first] as i64]);
        assert_eq!(f, Finish::Length, "{got:?}");
        assert!(got.len() >= first + 3 && !got[..first + 3].contains(&r[first]), "{got:?}");
        // with no least length, the end token ends it where the model says
        assert_eq!(run_with(vec![], 0, vec![r[first] as i64]), (r[..first].to_vec(), Finish::Stop));
        // a stop token is held back by the least length as the end token is
        let (got, _) = run_with(vec![r[first]], first + 3, vec![0]);
        assert!(got.len() >= first + 3 && !got[..first + 3].contains(&r[first]), "{got:?}");
    }

    // ---- a slot step: a room of the whole context for each sequence (the description executor's cache), driven by the same scheduler ------------------------------------------------------------------

    /// A model with a cache of `slots` rooms of `window` tokens each: the token after a sequence is `next_of` all of its tokens, read from its own room, so a token written to another sequence's room, at a
    /// wrong place, or left from a sequence that ended changes every token after it. It checks what the scheduler hands it: a chunk or a row goes on exactly where its slot's sequence is.
    pub struct SlotFake {
        pub rooms: Vec<Vec<u32>>,
        pub window: usize,
        pub chunk: usize,
        pub batch: usize,
        /// It makes a prompt's log-probabilities in its passes (`ModelStep::score`), and those passes: where each begins and its tokens.
        pub scores: bool,
        pub scored: Vec<(usize, usize)>,
        /// Slots emptied (`release`), passes of several prompts, decode steps by their rows, and the most slots in use at once.
        pub emptied: usize,
        pub batches: usize,
        pub steps: Vec<usize>,
        pub most: usize,
        /// The first token of each prompt as it begins (at position 0), in order.
        pub begun: Vec<u32>,
        /// Each `prompt_len` the scheduler told: the slot and the request's prompt in tokens, in order.
        pub told: Vec<(i32, usize)>,
        /// The sequences the scheduler told a part of the reply of as they took a slot (`replied`: each what the slot holds after the prompt).
        pub replied: usize,
        /// Rooms that take memory as they fill: the tokens all the rooms may hold together (in blocks of PAGE), and each room's now. None: rooms of the whole window.
        pub budget: Option<usize>,
        pub held: Vec<usize>,
        pub rows: Vec<Vec<f32>>,
        /// A round is one step (`one_step`): the prompt tokens it takes beside decode rows (None: what a chunk holds after them), and each step's rows and prompt tokens.
        pub one_step: bool,
        pub beside: Option<usize>,
        pub stepped: Vec<(usize, usize)>,
        /// Which prompts share a pass (`prefill_together`, `prefill_shared`; None: any that a pass holds), and each pass's prompt chunks in tokens, in order.
        pub together: Option<(usize, usize)>,
        /// The prompt tokens that take as long as a pass's fixed part (`pass_fixed`; 0: prompts share a pass by `together` alone), and the most of a pass that are one sequence's (`part`; None: all).
        pub fixed: usize,
        pub part: Option<usize>,
        pub chunks: Vec<Vec<usize>>,
        /// A finished sequence is kept in its slot (`keeps`); one whose state is only what it is after its last token (`whole_only`: a recurrent model) goes on from its end or not at
        /// all. Each `resume`: the slot, the tokens asked for, the tokens kept.
        pub keeps: bool,
        pub whole_only: bool,
        pub resumed: Vec<(i32, usize, usize)>,
        /// A recurrent model that keeps its state at a mark: each slot's mark (0: none).
        pub marking: bool,
        pub marks: Vec<usize>,
        /// Each `share`: from, to, the tokens asked for, the tokens shared (whole pages; a recurrent model's mark).
        pub shared: Vec<(i32, i32, usize, usize)>,
        /// Blocks found by name: each named block's tokens (they stay when a slot is emptied, as a pool's do until it needs them), and each `adopt`: the slot and the
        /// tokens found.
        pub named: std::collections::HashMap<u128, Vec<u32>>,
        pub adopted: Vec<(i32, usize)>,
        /// A recurrent model that keeps its states at boundaries every `snap_every` tokens (0: none) by the name of the block ending there: each kept state (the tokens
        /// it stands for). No prompt piece may run across a boundary.
        pub snap_every: usize,
        pub snaps: std::collections::HashMap<u128, Vec<u32>>,
        /// The places the scheduler said are questions' ends, and the most boundaries' states kept (0: all): the oldest go.
        pub questions: Vec<usize>,
        pub snap_most: usize,
        pub snap_order: Vec<u128>,
        /// The tokens the step says a sequence runs again for a window lost (`window_lost`), as a test sets them.
        pub lost: usize,
        /// Names the step says it no longer finds blocks by (`take_removed`), as a test sets them.
        pub removed: Vec<u128>,
        /// #569, the host tier as the executor's pools give it: at most `name_cap` names are kept (None: all), the oldest let go first (`name_order`) and told removed;
        /// with the tier on (`host_spill`), each copied to the host as it goes (`spilled`, its tokens as bytes); and the blocks copied back from it (`back`).
        pub name_cap: Option<usize>,
        pub name_order: VecDeque<u128>,
        pub hosting: bool,
        pub spilled: Vec<(u128, crate::kv_host::HostBlock)>,
        pub back: usize,
        /// The executor's copies as it makes them now: with `late`, a block let go is `owed` and copied (given by `host_spilled`) only when the scheduler asks
        /// for its name (`host_settle`); the rates it says its copies went at and what it says a copy back moves (`host_copies`,
        /// `host_price`: None, as a step that does not say); and the names the host tier told it it no longer holds (`host_dropped`).
        pub late: bool,
        pub owed: Vec<(u128, crate::kv_host::HostBlock)>,
        pub rates: Option<crate::kv_host::Rates>,
        /// The rates its copies are found to go at when they are measured again (`host_measure`), and how often they were.
        pub measures: Option<crate::kv_host::Rates>,
        pub measured: usize,
        pub price: Option<(usize, usize)>,
        pub host_gone: Vec<u128>,
        /// [slot]: whether the tier has no place for what its sequence adds (`host_spare`), and the names given since, whose blocks are not copied.
        pub spare: Vec<bool>,
        pub not_copied: std::collections::HashSet<u128>,
        /// [slot]: the names its sequence's blocks were given or found by, from its first on (`name`, `adopt`).
        pub names_of: Vec<Vec<u128>>,
        /// It reads images (`seen_places`), each of them held as its own tokens where the prompt has PICTURE: a start found under another image is a wrong one, and says other tokens after it.
        /// [slot]: its sequence's.
        pub sees: bool,
        pub sight: Vec<Vec<Shown>>,
        /// A model with a sliding group (`slides`), as the host tier orders it: this step finds any part of a start all the same.
        pub sliding: bool,
        /// The decode steps (counted from 1) that find no GPU memory, failing before they write anything.
        pub no_memory: std::ops::Range<usize>,
        /// A test's work as a step of rows with drafts begins, given its first row's place.
        pub drafting: Option<Box<dyn FnMut(usize) + Send>>,
        /// The copies back refused for room (`adopt_host` with a `budget` the other slots hold).
        pub no_room: usize,
        /// Swapping (`swap_out`, `swap_in`) into images the host store holds (#569: each a room's tokens and its mark, written into the image's bytes and read back
        /// from them): the tokens of each image held by its ticket, the tokens the store's room for images holds at most (0: the step cannot swap), the bytes a
        /// token takes (in the image, and over the link: `swap_cost`) and the link's bytes a second, the polls a copy back takes before `swap_ready` says it is done,
        /// each slot's polls left and the image it is copied back from (let go once done), the tickets given and those let go (`swap_drop`), and the prompt
        /// tokens run (a sequence swapped and copied back runs none again).
        pub host: std::collections::HashMap<u64, usize>,
        pub copying: Vec<u64>,
        pub host_room: usize,
        pub token_bytes: usize,
        pub link: f64,
        pub load_polls: usize,
        pub loading: Vec<usize>,
        pub tickets: u64,
        pub dropped: usize,
        pub ran: usize,
        /// Steps that ran while a copy back was in flight.
        pub beside_copies: usize,
        /// Rooms of the executor's blocks (`dynamic::pages::Pages`, group 0 full, group 1 sliding with a window of `slide` tokens and a chunk) in place of `budget`, grown as `Dyn::grow`
        /// grows them, or with `jumps` as `Pages::grow` does (to `upto`'s own window: a step whose room for a prompt does not hold its first pass); each group's blocks' tokens, which every
        /// pass is checked to read.
        pub paged: Option<crate::dynamic::pages::Pages>,
        pub slide: usize,
        pub jumps: bool,
        pub blocks: [std::collections::HashMap<u32, [u32; PAGE]>; 2],
        /// R4b's deterministic capacity on values that never compress: every page written is raw and takes a slab of a pool of `slabs` (None: no such pool), each slot's
        /// raw pages, the slabs this step's growths promised (`Dyn::kv12_room`'s rule), and the pages written with no slab free (void: what the rule is to make none).
        pub slabs: Option<usize>,
        pub raw: Vec<usize>,
        pub promised: usize,
        /// The pages (first, end) this step's growths promised each slot: a slot asked twice is promised once, and one emptied or swapped out takes its promise with it.
        pub asked: std::collections::HashMap<i32, (usize, usize)>,
        pub voided: usize,
        /// A step launched before the step before it is read (`overlaps`, as the executor's on a model with no recurrent state): each step runs at its launch, as a stream runs
        /// what is queued in order, and its samples wait for `finish`; a row's token the step before chose is read from that step's head rows. The steps launched while
        /// another was out, and the steps given up (`abandon`).
        pub overlap: bool,
        pub out: VecDeque<(usize, Samples)>,
        pub heads: Vec<u32>,
        pub launches: usize,
        pub ahead: usize,
        pub abandoned: usize,
        /// A drafting step (`draft`): the most draft tokens a round has (0: it does not draft; a round at position p keeps p mod (drafts + 1) of them), the rounds run, and
        /// those given a sampler.
        pub drafts: usize,
        /// What `would_draft` says; where steps are launched ahead, false: `draft` drafts nothing.
        pub would: bool,
        pub rounds: usize,
        pub drawn_rounds: usize,
        /// Asks that the next step be launched after the step in flight lands (`quiet`: an expert cache's end of a step).
        pub quiet: bool,
        /// A step that holds replies exact (`ModelStep::exact`): a prompt pass may read no token past the prompt of the request its slot runs (what a sequence wrote
        /// is read a step each when it runs again), which every pass is checked for.
        pub exact: bool,
        /// A step whose replies are each the reply alone without exact replies (prompts one a pass, `ModelStep::replays`): what a sequence wrote is read a step
        /// each when it runs again, which every prompt pass is checked for as an exact step's is.
        pub replays: bool,
        /// #247, as the executor's pools under memory pressure: what other programs hold of the GPU and what is free on it (shared, a test changes them; what
        /// the rooms give back is free too), the `budget` the plan gives the rooms where it can be made another size (`resize_cache`: a MiB a token, as bytes),
        /// and each share it was made at.
        pub others: Option<Arc<std::sync::atomic::AtomicU64>>,
        pub free: Option<Arc<std::sync::atomic::AtomicU64>>,
        pub cache_full: Option<usize>,
        pub resizes: Vec<f64>,
        /// The next makings of the rooms that find no memory (another program took what the old rooms gave back), and whether the rooms are unmade now.
        pub resize_fails: usize,
        pub unmade: bool,
        /// #247, as the executor's expert cache: its places as loaded, the least it is made with (a token's experts) and a MiB a place (what is given back
        /// is free too); the places now, each share they were made at (`resize_experts`), and the next makings that find no memory.
        pub places: Option<(usize, usize, usize)>,
        pub places_now: usize,
        pub place_shares: Vec<f64>,
        pub place_fails: usize,
        /// LoRA adapters as the executor's (src/lora.rs `Pool`): the GPU's slots for them (None: no adapters served), each slot's sequence's adapter as
        /// told, and the most adapters its sequences ran with at once.
        pub adapter_slots: Option<usize>,
        pub adapter_of: Vec<u32>,
        pub adapters_most: usize,
        /// The executor's adapter pool as time on a clock of passes (each prompt or decode pass one tick): each GPU slot's adapter and the tick it was
        /// put there, the ticks an adapter stays (`hold`), the ticks a copy takes the loader (`load_time`; 0: none), the copies asked of the loader (at
        /// which tick) and made, and the copies into a slot. A copy the scheduler did not wait for is made in `adapter` on the step's thread: the clock
        /// stands `load_time` ticks while it is made. `base_gap`: the most ticks between two passes of a base model's sequence.
        pub clock: u64,
        pub on_gpu: Vec<(u32, u64)>,
        pub hold: u64,
        pub load_time: u64,
        pub load_asked: std::cell::RefCell<std::collections::HashMap<u32, u64>>,
        pub copies: std::cell::RefCell<std::collections::HashSet<u32>>,
        pub switches: usize,
        pub base_last: Vec<u64>,
        pub base_gap: u64,
        /// A sequence that begins with this token says these after its prompt of 8 tokens, whatever it reads.
        pub says: Option<(u32, Vec<u32>)>,
        /// Its rows may carry drafts (`ModelStep::rides`), this many rows a step at most, and it repeats what it read (`echo_of`): 0, neither. The drafts of each step.
        pub rides: usize,
        pub carried: Vec<usize>,
        /// A draft head that follows its sequences (`ModelStep::follow`), this many guesses at most for each (0: none), every third of them wrong; the tokens it read after each slot's
        /// positions (every one of them, in order, once), the rows of each of its passes, and the guesses it made.
        pub head: usize,
        /// The chance the head gives a guess that is what the model goes on with, and one that is not; None: it says none. Those of the last pass's guesses.
        pub sure: Option<[f32; 2]>,
        /// Its head's passes for one sequence can end between two guesses (`ModelStep::head_halts`), and when the next ones do.
        pub halts: bool,
        pub until: Option<crate::draft::Halt>,
        pub said: Vec<Vec<f32>>,
        /// Its sequences' own texts are looked up beside its draft head (`ModelStep::rides_beside`).
        pub own_text: bool,
        /// Every sequence has all its guesses (`ModelStep::every_guess`).
        pub every: bool,
        pub followed: Vec<Vec<u32>>,
        pub follows: Vec<usize>,
        /// The rows run since the head could read them last, by their slots and positions: it is asked for no other. `gaps`: its keys may have holes, where sequences are sent back with rows it has
        /// not read.
        pub unread: Vec<(usize, usize)>,
        /// The rows of the last pass (each a slot and a position), and what the head does with those of the steps to come: as the executor's, the fake holds the last pass's rows and, of steps the head
        /// reads later, every pass's (`unread`).
        pub last_ran: Vec<(usize, usize)>,
        pub how: Following,
        /// Of the sequences with a row in a step that a pass of the head was queued behind, the first token of each, step by step.
        pub queued: Vec<u32>,
        pub gaps: bool,
        /// How long each of its passes takes.
        pub follow_takes: std::time::Duration,
        /// Its head guesses in blocks: the guesses of each length, the length asked for last, and that of every pass that guessed.
        pub head_blocks: Vec<usize>,
        pub head_block: usize,
        pub block_passes: Vec<usize>,
        pub guessed: usize,
        /// Its launched steps are still running when asked (`ModelStep::landed`).
        pub busy: bool,
        /// Its launched steps draw their rows' tokens themselves (`ModelStep::draws_rows`), as the executor's kernel does (`sampler::emu::draw_of`): the next step's draws,
        /// and how many were made so.
        pub own_draws: bool,
        /// The steps its draft head's first pass could be queued behind (`ModelStep::follow_behind`).
        pub behind: usize,
        pub to_draw: Vec<Option<crate::sampler::Draw>>,
        /// Whether its steps put what a request changes on its row before they choose the row's token (`ModelStep::lays_rows`): what the next step puts there, and the tokens chosen once the step before
        /// had landed (`ModelStep::choose`).
        pub lays: bool,
        pub to_lay: Vec<Option<crate::sampler::Proc>>,
        pub chosen_late: usize,
        /// A fault: it drops the draws asked of it, each row's token its largest logit's.
        pub drops_draws: bool,
        pub made_draws: usize,
        /// Its draft head has the model's own rows, so that no guess of its is wrong but for the draws, and draws its guesses for the replies that draw as the executor's does (`ModelStep::guess_draws`,
        /// `sampler::emu::guess_of`); what it was told last, and the number of each token of a slot's sequence, which every telling has to agree on.
        pub head_knows: bool,
        /// Which of the head's guesses are wrong: one in so many, by the tokens it stands behind, so that no place of a guess is wrong more often than another (0: every third the head makes, of all
        /// sequences together).
        pub wrong_every: usize,
        pub guess_told: Vec<(i32, crate::sampler::GuessDraws)>,
        pub numbers: std::collections::HashMap<(i32, usize), u64>,
        pub drawn_guesses: usize,
        /// A fault: each guess is drawn with the number of the token so many after its own (0: none).
        pub numbers_off: usize,
        /// What the guesses for replies that are checked by it were drawn from, by their slots and places, with the place of each in it (`check_guesses`); the checks of the next step's rows, with their
        /// numbers; and how many were made.
        pub lists: std::collections::HashMap<(i32, usize), (Vec<(u32, u64)>, usize)>,
        pub to_check: Vec<Option<(Vec<(u32, u64)>, usize, (u64, u64))>>,
        pub made_checks: usize,
    }

    impl SlotFake {
        /// What requests change put on row `r` of the last step itself, as the executor's kernel puts it: the row's largest logit and its token.
        fn lay_row(&mut self, r: usize, p: &crate::sampler::Proc) -> (u32, f32) {
            self.rows[r] = p.resolve(self.rows[r].len()).apply(&self.rows[r]);
            crate::sampler::emu::top(&self.rows[r])[0]
        }

        /// The changes and the draws asked of the step (`ModelStep::lay`, `ModelStep::draw_rows`) made of its rows, as the executor's kernels make them.
        fn make_draws(&mut self, out: &mut Samples) {
            for (r, p) in std::mem::take(&mut self.to_lay).into_iter().enumerate() {
                let Some(p) = p else { continue };
                let best = self.lay_row(r, &p);
                let x = out.0.iter_mut().chain(out.1.iter_mut().flatten()).nth(r).expect("changes of a row the step samples");
                (x.token, x.logit) = best;
            }
            let mut checks = std::mem::take(&mut self.to_check);
            for (r, d) in std::mem::take(&mut self.to_draw).into_iter().enumerate() {
                let Some(d) = d else { continue };
                let x = out.0.iter_mut().chain(out.1.iter_mut().flatten()).nth(r).expect("a draw of a row the step samples");
                x.token = match checks.get_mut(r).and_then(Option::take) {
                    Some((list, at, numbers)) => {
                        self.made_checks += 1;
                        crate::sampler::emu::check_of(&self.rows[r], &d, &list, at, numbers)
                    }
                    None => crate::sampler::emu::draw_of(&self.rows[r], &d),
                };
                self.made_draws += 1;
            }
        }
    }

    impl SlotFake {
        pub fn new(slots: usize, window: usize, chunk: usize) -> SlotFake {
            SlotFake {
                rooms: vec![Vec::new(); slots],
                sees: false,
                sight: vec![Vec::new(); slots],
                window,
                chunk,
                batch: 1,
                emptied: 0,
                batches: 0,
                steps: Vec::new(),
                most: 0,
                rows: Vec::new(),
                begun: Vec::new(),
                told: Vec::new(),
                replied: 0,
                budget: None,
                held: vec![0; slots],
                one_step: false,
                beside: None,
                stepped: Vec::new(),
                together: None,
                fixed: 0,
                part: None,
                chunks: Vec::new(),
                keeps: false,
                whole_only: false,
                resumed: Vec::new(),
                marking: false,
                marks: vec![0; slots],
                shared: Vec::new(),
                named: Default::default(),
                adopted: Vec::new(),
                snap_every: 0,
                snaps: Default::default(),
                questions: Vec::new(),
                snap_most: 0,
                snap_order: Vec::new(),
                lost: 0,
                removed: Vec::new(),
                scores: false,
                scored: Vec::new(),
                name_cap: None,
                name_order: VecDeque::new(),
                hosting: false,
                spilled: Vec::new(),
                late: false,
                owed: Vec::new(),
                rates: None,
                measures: None,
                measured: 0,
                price: None,
                host_gone: Vec::new(),
                spare: vec![false; slots],
                not_copied: Default::default(),
                names_of: vec![Vec::new(); slots],
                sliding: false,
                no_memory: 0..0,
                drafting: None,
                no_room: 0,
                back: 0,
                host: Default::default(),
                host_room: 0,
                token_bytes: 1000,
                link: 1e15,
                load_polls: 0,
                loading: vec![0; slots],
                copying: vec![0; slots],
                tickets: 0,
                dropped: 0,
                ran: 0,
                beside_copies: 0,
                paged: None,
                slide: 0,
                jumps: false,
                blocks: Default::default(),
                slabs: None,
                raw: vec![0; slots],
                promised: 0,
                asked: std::collections::HashMap::new(),
                voided: 0,
                overlap: false,
                out: VecDeque::new(),
                heads: Vec::new(),
                launches: 0,
                ahead: 0,
                abandoned: 0,
                drafts: 0,
                would: false,
                rounds: 0,
                drawn_rounds: 0,
                quiet: false,
                exact: false,
                replays: false,
                others: None,
                free: None,
                cache_full: None,
                resizes: Vec::new(),
                resize_fails: 0,
                unmade: false,
                places: None,
                places_now: 0,
                place_shares: Vec::new(),
                place_fails: 0,
                adapter_slots: None,
                adapter_of: vec![0; slots],
                adapters_most: 0,
                clock: 0,
                on_gpu: Vec::new(),
                hold: 0,
                load_time: 0,
                load_asked: Default::default(),
                copies: Default::default(),
                switches: 0,
                base_last: vec![0; slots],
                base_gap: 0,
                rides: 0,
                carried: Vec::new(),
                head: 0,
                sure: None,
                halts: false,
                until: None,
                said: Vec::new(),
                own_text: false,
                every: false,
                followed: vec![Vec::new(); slots],
                follows: Vec::new(),
                unread: Vec::new(),
                last_ran: Vec::new(),
                how: Following::Not,
                queued: Vec::new(),
                gaps: false,
                follow_takes: std::time::Duration::ZERO,
                head_blocks: Vec::new(),
                head_block: usize::MAX,
                block_passes: Vec::new(),
                guessed: 0,
                busy: false,
                own_draws: false,
                behind: 0,
                to_draw: Vec::new(),
                lays: false,
                to_lay: Vec::new(),
                chosen_late: 0,
                drops_draws: false,
                made_draws: 0,
                head_knows: false,
                wrong_every: 0,
                guess_told: Vec::new(),
                numbers: Default::default(),
                drawn_guesses: 0,
                numbers_off: 0,
                lists: Default::default(),
                to_check: Vec::new(),
                made_checks: 0,
                says: None,
            }
        }
        /// A step that holds replies exact, or replays (`replays`): the tokens of a prompt pass in `slot` are within the prompt the scheduler told the slot last
        /// (`prompt_len`).
        fn within_prompt(&self, slot: i32, start: usize, n: usize) {
            if !self.exact && !self.replays {
                return;
            }
            let prompt = self.told.iter().rev().find(|t| t.0 == slot).map_or(0, |t| t.1);
            assert!(start + n <= prompt, "exact replies: a prompt pass of tokens {start} to {} in slot {slot}, whose request's prompt is {prompt}", start + n);
        }
        /// `new` on the executor's blocks: pools as `Dyn::page` sizes them for `slots` sequences of `window` tokens, a full group and a sliding one of `slide` tokens.
        pub fn paged(slots: usize, window: usize, chunk: usize, slide: usize) -> SlotFake {
            let mut f = SlotFake::new(slots, window, chunk);
            let most = |keep: usize| (slots * (keep.div_ceil(PAGE) + 1) + 1) as u32;
            f.paged = Some(crate::dynamic::pages::Pages::new(&[most(window), most(slide + chunk)], &[None, Some(slide + chunk)], slots, window));
            f.slide = slide;
            f
        }
        /// Paged: the tokens from `start` on of the slot's room written to its blocks, and every token the pass reads (a full group's all, a sliding group's the window before `start`
        /// on) found in the block its table names.
        fn write_blocks(&mut self, slot: usize, start: usize) {
            let Some(p) = &self.paged else { return };
            let room = &self.rooms[slot];
            for g in 0..2 {
                let t = p.table(slot, g);
                for (i, &tok) in room.iter().enumerate().skip(start) {
                    assert!(t[i / PAGE] != 0, "token {i} of slot {slot} written to no block of group {g}");
                    self.blocks[g].entry(t[i / PAGE]).or_default()[i % PAGE] = tok;
                }
                let from = if g == 0 { 0 } else { start.saturating_sub(self.slide) };
                for (i, &tok) in room.iter().enumerate().skip(from) {
                    let b = t[i / PAGE];
                    assert!(
                        b != 0 && self.blocks[g].get(&b).map(|x| x[i % PAGE]) == Some(tok),
                        "a pass at {start} of slot {slot} reads token {i} from a block of group {g} that does not hold it"
                    );
                }
            }
        }
        /// A step of these slots: none of them is being copied back; counted where another is.
        fn stepping(&mut self, slots: impl Iterator<Item = i32>) {
            for s in slots {
                assert_eq!(self.loading[s as usize], 0, "a step of slot {s}, whose copy back is not done");
            }
            self.beside_copies += self.loading.iter().any(|&l| l > 0) as usize;
            self.last_ran.clear();
        }
        fn put(&mut self, slot: &[i32], start: usize, tokens: &[u32]) -> u32 {
            assert_eq!(slot.len(), 1, "a slot step's pages are its slot");
            let tokens = &as_seen(tokens, start, &self.sight[slot[0] as usize])[..];
            if start == 0 {
                self.begun.push(tokens[0]);
            }
            if self.budget.is_some() {
                assert!(start + tokens.len() <= self.held[slot[0] as usize], "tokens past the room the slot was given");
            }
            if self.whole_only && self.snap_every > 0 {
                let next = (start / self.snap_every + 1) * self.snap_every;
                assert!(start + tokens.len() <= next, "{} tokens from {start}, past the boundary at {next}", tokens.len());
            }
            if let Some(slabs) = self.slabs {
                // (every page the tokens are in raw: a slab for each the slot has none for yet, where one is free; else void)
                let s = slot[0] as usize;
                for _ in self.raw[s]..(start + tokens.len()).div_ceil(PAGE) {
                    if self.raw.iter().sum::<usize>() < slabs {
                        self.raw[s] += 1;
                    } else {
                        self.voided += 1;
                    }
                }
                self.promised = 0;
                self.asked.clear();
            }
            if self.head > 0 {
                let ran = (start..start + tokens.len()).map(|p| (slot[0] as usize, p));
                if self.how == Following::Later {
                    self.unread.extend(ran.clone());
                    assert!(self.unread.len() <= self.chunk, "{} rows for the head to read later, where {} are kept", self.unread.len(), self.chunk);
                }
                self.last_ran.extend(ran);
            }
            let room = &mut self.rooms[slot[0] as usize];
            assert_eq!(room.len(), start, "tokens at {start} where the slot holds {}", room.len());
            room.extend_from_slice(tokens);
            assert!(room.len() <= self.window, "past the slot's room");
            let next = match &self.says {
                Some((first, says)) if room[0] == *first => says[room.len().saturating_sub(8).min(says.len() - 1)],
                _ if self.rides > 0 => echo_of(room),
                _ => next_of(room),
            };
            self.write_blocks(slot[0] as usize, start);
            self.most = self.most.max(self.rooms.iter().filter(|r| !r.is_empty()).count());
            next
        }
    }

    /// The token an image's places are in the prompts of these tests.
    const PICTURE: u32 = 4500;

    /// Where `images` lie in `prompt`, as a step says it (`vision::Places::shown`): nowhere in a text, whatever its token ids.
    fn seen_places(prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Vec<Shown> {
        if images.is_empty() {
            return Vec::new();
        }
        let wanted: Vec<(usize, u32)> = images.iter().map(|i| (i.tokens(), PICTURE)).collect();
        let at = crate::vision::places_of(prompt, |t| t == PICTURE, &wanted);
        assert_eq!(at.len(), images.len(), "each image has a place");
        at.into_iter().zip(images).map(|((at, n, _), i)| Shown { at, n, key: i.seen_key(), run: 0 }).collect()
    }

    /// `tokens` from `start` on as a model that sees reads them: an image's are its own.
    fn as_seen(tokens: &[u32], start: usize, sight: &[Shown]) -> Vec<u32> {
        let of = |p: usize| sight.iter().find(|s| (s.at..s.at + s.n).contains(&p)).map(|s| 10_000 + 1000 * s.key[0] as u32 + (p - s.at) as u32);
        (start..).zip(tokens).map(|(p, &t)| of(p).unwrap_or(t)).collect()
    }

    impl ModelStep for SlotFake {
        fn window(&self) -> usize {
            self.window
        }
        fn images(&mut self, slot: i32, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<()> {
            if !images.is_empty() && !self.sees {
                return Err(crate::ffi::Error::of(Kind::Request, "this model reads no images".to_string()));
            }
            self.sight[slot as usize] = seen_places(prompt, images);
            Ok(())
        }
        fn shown(&mut self, prompt: &[u32], images: &[Arc<crate::vision::Image>]) -> Result<Vec<Shown>> {
            Ok(seen_places(prompt, images))
        }
        fn adapter(&mut self, slot: i32, k: u32) -> Result<()> {
            let Some(n) = self.adapter_slots else {
                return if k == 0 { Ok(()) } else { Err(crate::ffi::Error::of(Kind::Request, "this model serves no LoRA adapters".to_string())) };
            };
            let t = usize::try_from(slot).expect("a slot");
            self.adapter_of[t] = 0;
            self.base_last[t] = 0;
            if k > 0 && !self.on_gpu.iter().any(|g| g.0 == k) {
                if !self.copies.borrow().contains(&k) {
                    // (not waited for: read on the step's thread, the clock standing meanwhile)
                    self.clock += self.load_time;
                    self.copies.borrow_mut().insert(k);
                }
                let used: Vec<u32> = self.adapter_of.clone();
                let free = |g: &(u32, u64), aged: bool| g.0 == 0 || (!used.contains(&g.0) && (!aged || self.clock >= g.1 + self.hold));
                let g = match self.on_gpu.iter().position(|g| free(g, true)).or_else(|| self.on_gpu.iter().position(|g| free(g, false))) {
                    Some(g) => g,
                    None if self.on_gpu.len() < n => {
                        self.on_gpu.push((0, 0));
                        self.on_gpu.len() - 1
                    }
                    None => panic!("adapter {k}: every GPU slot's adapter runs"),
                };
                self.on_gpu[g] = (k, self.clock);
                self.switches += 1;
            }
            self.adapter_of[t] = k;
            let mut on: Vec<u32> = self.adapter_of.iter().copied().filter(|&a| a > 0).collect();
            on.sort_unstable();
            on.dedup();
            self.adapters_most = self.adapters_most.max(on.len());
            // (the executor refuses a sequence whose adapter finds every GPU slot held by running sequences' adapters)
            assert!(on.len() <= n, "{} adapters run at once, where the GPU has slots for {n}: {:?}", on.len(), self.adapter_of);
            Ok(())
        }
        fn adapter_slots(&self) -> Option<usize> {
            self.adapter_slots
        }
        fn adapter_ready(&self, k: u32) -> bool {
            let Some(n) = self.adapter_slots else { return true };
            if k == 0 || self.on_gpu.iter().any(|g| g.0 == k) {
                return true;
            }
            if self.load_time == 0 {
                self.copies.borrow_mut().insert(k);
            }
            if !self.copies.borrow().contains(&k) {
                let mut asked = self.load_asked.borrow_mut();
                if asked.is_empty() {
                    asked.insert(k, self.clock);
                }
                return false;
            }
            self.on_gpu.len() < n || self.on_gpu.iter().any(|g| g.0 == 0 || (!self.adapter_of.contains(&g.0) && self.clock >= g.1 + self.hold))
        }
        fn adapter_poll(&mut self) {
            let clock = self.clock;
            let done: Vec<u32> = self.load_asked.borrow().iter().filter(|(_, &at)| clock >= at + self.load_time).map(|(&k, _)| k).collect();
            for k in done {
                self.load_asked.borrow_mut().remove(&k);
                self.copies.borrow_mut().insert(k);
            }
        }
        fn adapter_resident(&self, k: u32) -> bool {
            k == 0 || self.on_gpu.iter().any(|g| g.0 == k)
        }
        fn chunk(&self) -> usize {
            self.chunk
        }
        fn pages(&self) -> usize {
            0
        }
        fn slots(&self) -> Option<usize> {
            Some(self.rooms.len())
        }
        fn eos(&self) -> Vec<i64> {
            vec![0]
        }
        fn prompt_len(&mut self, slot: i32, n: usize) -> Result<()> {
            self.told.push((slot, n));
            Ok(())
        }
        fn replied(&mut self, slot: i32, at: usize, tokens: &[u32]) -> Result<()> {
            assert!(!tokens.is_empty() && self.rooms[slot as usize][at..] == *tokens, "slot {slot}: not the reply it holds from {at} on");
            self.replied += 1;
            Ok(())
        }
        fn exact(&self) -> bool {
            self.exact
        }
        fn replays(&self) -> bool {
            self.exact || self.replays
        }
        fn prefill(&mut self, pages: &[i32], start: usize, tokens: &[u32], last: bool) -> Result<Option<Sample>> {
            self.clock += 1;
            self.within_prompt(pages[0], start, tokens.len());
            self.stepping(pages.iter().copied());
            self.ran += tokens.len();
            self.chunks.push(vec![tokens.len()]);
            let t = self.put(pages, start, tokens);
            let s = last.then_some(Sample { token: t, logit: 0.0, logprob: None });
            if let Some(s) = s {
                self.rows = vec![row_of(s.token)];
            }
            Ok(s)
        }
        fn scores(&self) -> std::result::Result<(), &'static str> {
            self.scores.then_some(()).ok_or("this made-up model scores no prompt")
        }
        fn score(&mut self, job: &PrefillJob, next: &[u32], k: usize, words: bool) -> Result<Scored> {
            self.scored.push((job.start, job.tokens.len()));
            let sample = self.prefill(job.pages, job.start, job.tokens, job.last)?;
            Ok(scored_of(&self.rooms[job.pages[0] as usize], job.start, sample, next, k, words))
        }
        fn prefill_rows(&self) -> usize {
            self.batch
        }
        fn prefill_together(&self) -> usize {
            self.together.map_or(usize::MAX, |t| t.0)
        }
        fn prefill_shared(&self) -> usize {
            self.together.map_or(0, |t| t.1)
        }
        fn pass_fixed(&self) -> usize {
            self.fixed
        }
        fn part(&self) -> usize {
            self.part.unwrap_or(self.chunk)
        }
        fn prefill_many(&mut self, jobs: &[PrefillJob]) -> Result<Vec<Option<Sample>>> {
            self.clock += 1;
            jobs.iter().for_each(|j| self.within_prompt(j.pages[0], j.start, j.tokens.len()));
            assert!(jobs.iter().map(|j| j.tokens.len()).sum::<usize>() <= self.chunk && jobs.iter().all(|j| j.tokens.len() <= self.part()));
            self.stepping(jobs.iter().map(|j| j.pages[0]));
            self.chunks.push(jobs.iter().map(|j| j.tokens.len()).collect());
            self.ran += jobs.iter().map(|j| j.tokens.len()).sum::<usize>();
            let mut rows = Vec::new();
            let out: Vec<Option<Sample>> = jobs
                .iter()
                .map(|j| {
                    let t = self.put(j.pages, j.start, j.tokens);
                    j.last.then(|| {
                        rows.push(row_of(t));
                        Sample { token: t, logit: 0.0, logprob: None }
                    })
                })
                .collect();
            self.batches += (jobs.len() > 1) as usize;
            if !rows.is_empty() {
                self.rows = rows;
            }
            Ok(out)
        }
        fn one_step(&self) -> bool {
            self.one_step
        }
        fn prompt_budget(&self, rows: usize) -> usize {
            self.beside.unwrap_or(self.chunk.saturating_sub(rows))
        }
        fn round(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<(Vec<Sample>, Vec<Option<Sample>>)> {
            assert!(self.one_step, "a step of both, of a model whose rounds are two passes");
            jobs.iter().for_each(|j| self.within_prompt(j.pages[0], j.start, j.tokens.len()));
            let tokens: usize = jobs.iter().map(|j| j.tokens.len()).sum();
            let n: usize = rows.iter().map(Row::heads).sum();
            assert!(n + tokens <= self.chunk, "{n} rows and {tokens} prompt tokens in a step that holds {}", self.chunk);
            assert!(jobs.iter().all(|j| j.tokens.len() <= self.part()), "one sequence's tokens past {} in a step", self.part());
            let mut seen: Vec<i32> = rows.iter().map(|r| r.pages[0]).chain(jobs.iter().map(|j| j.pages[0])).collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), rows.len() + jobs.len(), "two parts of a step in one slot");
            self.stepped.push((n, tokens));
            self.chunks.push(jobs.iter().map(|j| j.tokens.len()).collect());
            self.ran += tokens;
            // (the rows are checked and counted by `decode`)
            match rows.is_empty() {
                true => self.stepping(jobs.iter().map(|j| j.pages[0])),
                false => assert!(jobs.iter().all(|j| self.loading[j.pages[0] as usize] == 0), "a prompt's chunk in a slot whose copy back is not done"),
            }
            let decoded = if rows.is_empty() { Vec::new() } else { self.decode(rows)? };
            let mut all = if rows.is_empty() { Vec::new() } else { std::mem::take(&mut self.rows) };
            let prompted: Vec<Option<Sample>> = jobs
                .iter()
                .map(|j| {
                    let t = self.put(j.pages, j.start, j.tokens);
                    j.last.then(|| {
                        all.push(row_of(t));
                        Sample { token: t, logit: 0.0, logprob: None }
                    })
                })
                .collect();
            self.rows = all;
            Ok((decoded, prompted))
        }
        fn decode(&mut self, rows: &[Row]) -> Result<Vec<Sample>> {
            self.clock += 1;
            if self.adapter_slots.is_some() {
                for r in rows {
                    let t = r.pages[0] as usize;
                    if self.adapter_of[t] == 0 {
                        if self.base_last[t] > 0 {
                            self.base_gap = self.base_gap.max(self.clock - self.base_last[t]);
                        }
                        self.base_last[t] = self.clock;
                    }
                }
            }
            if self.no_memory.contains(&(self.steps.len() + 1)) {
                self.steps.push(0);
                return Err(crate::ffi::Error::of(
                    crate::ffi::Kind::OutOfMemory,
                    "cuMemAlloc of 64 MiB (12 MiB of the GPU's 16376 MiB free): out of memory (2)",
                ));
            }
            let mut seen: Vec<i32> = rows.iter().map(|r| r.pages[0]).collect();
            seen.sort_unstable();
            seen.dedup();
            assert_eq!(seen.len(), rows.len(), "two rows of a step in one slot");
            self.stepping(rows.iter().map(|r| r.pages[0]));
            self.steps.push(rows.len());
            self.carried.push(rows.iter().map(|r| r.drafts.len()).sum());
            assert!(self.how != Following::Later || self.carried.last() == Some(&0), "guesses in a step that is timed as a plain one");
            assert!(self.carried.last() == Some(&0) || rows.iter().map(Row::heads).sum::<usize>() <= self.rides, "more rows with drafts than the step has");
            if self.how == Following::Behind {
                self.queued.extend(rows.iter().map(|r| self.rooms[r.pages[0] as usize][0]));
            }
            let mut out: Vec<Sample> = Vec::new();
            for r in rows {
                for (p, t) in (r.pos..).zip(r.tokens()) {
                    out.push(Sample { token: self.put(r.pages, p, &[t]), logit: 0.0, logprob: None });
                }
            }
            self.rows = out.iter().map(|s| row_of(s.token)).collect();
            Ok(out)
        }
        fn logits(&mut self, row: usize) -> Result<Vec<f32>> {
            assert!(self.out.is_empty(), "a step's logits read after a later step was launched over them");
            self.rows.get(row).cloned().ok_or_else(|| crate::ffi::Error("no logits".into()))
        }
        fn rides(&self) -> Option<crate::draft::PromptLookup> {
            (self.rides > 0 && self.head == 0).then(crate::draft::PromptLookup::default)
        }
        fn head_most(&self) -> usize {
            self.head
        }
        fn rides_beside(&self) -> Option<crate::draft::PromptLookup> {
            self.own_text.then(crate::draft::PromptLookup::default)
        }
        fn every_guess(&self, _rows: usize) -> bool {
            self.every
        }
        fn head_in_one_pass(&self) -> bool {
            !self.head_blocks.is_empty()
        }
        fn head_lengths(&self) -> Vec<usize> {
            self.head_blocks.clone()
        }
        fn head_length(&mut self, guesses: usize) {
            self.head_block = guesses;
        }
        fn head_ran(&self) -> usize {
            *self.block_passes.last().expect("a pass that guessed")
        }
        fn following(&mut self, how: Following) {
            self.behind += (how == Following::Behind) as usize;
            self.how = how;
            if how != Following::Later {
                self.unread.clear();
            }
        }
        fn follow(&mut self, seqs: &[Followed]) -> Result<Vec<Vec<u32>>> {
            if seqs.is_empty() {
                return Ok(Vec::new());
            }
            self.follows.push(seqs.iter().map(|q| q.next.len()).sum());
            std::thread::sleep(self.follow_takes);
            if !self.head_blocks.is_empty() && seqs.iter().any(|q| q.guesses > 0) {
                let block = self.head_block.min(self.head_blocks[self.head_blocks.len() - 1]);
                assert!(self.head_blocks.contains(&block) && seqs.iter().all(|q| q.guesses <= block), "more guesses than a block of {block} has");
                self.block_passes.push(block);
            }
            let mut out = Vec::new();
            for q in seqs {
                let (slot, n) = (q.slot as usize, q.pos + q.next.len());
                if q.pos == 0 {
                    self.followed[slot].clear();
                }
                assert!(self.gaps || self.followed[slot].len() == q.pos, "slot {slot}: the head's rows have a hole or run twice");
                let held = if self.unread.is_empty() { &self.last_ran } else { &self.unread };
                if let Some(p) = (q.pos..n).find(|&p| !held.contains(&(slot, p))) {
                    return Err(Error(format!("a draft head's row at {p} of slot {slot}, which no step ran since it read last")));
                }
                assert!(
                    self.rooms[slot].len() >= n && self.rooms[slot][q.pos + 1..n] == q.next[..q.next.len() - 1],
                    "slot {slot}: not the tokens after the step's rows"
                );
                self.followed[slot].extend(q.next);
                let mut read = self.rooms[slot][..n].to_vec();
                read.extend(q.next.last());
                let (mut toks, mut said) = (Vec::new(), Vec::new());
                let told = self.guess_told.iter().find(|t| t.0 == q.slot).map(|t| t.1.clone()).filter(|_| self.head_knows);
                for g in 0..q.guesses {
                    self.guessed += 1;
                    let number = told.as_ref().and_then(|d| Some((d, *d.points.get((n + 1 + g + self.numbers_off).checked_sub(d.from)?)?)));
                    self.drawn_guesses += number.is_some() as usize;
                    let t = match number {
                        Some((d, point)) => {
                            let (list, at) = crate::sampler::emu::guess_of(&row_of(echo_of(&read)), &d.ask(0, 1.0), point);
                            let t = list[at].0;
                            if d.ratio {
                                self.lists.insert((q.slot, g), (list, at));
                            }
                            t
                        }
                        None => {
                            let wrong = match self.wrong_every {
                                0 => self.guessed % 3 == 0,
                                // (by other digits of the number than `echo_of` takes its own words by)
                                every => next_of(&read) as usize / 6 % every == 0,
                            };
                            echo_of(&read) + (wrong && !self.head_knows) as u32
                        }
                    };
                    let right = t == echo_of(&read);
                    read.push(t);
                    toks.push(t);
                    if let (Some(halt), Some([yes, no])) = (&self.until, self.sure) {
                        said.push(if right { yes } else { no });
                        if !halt.goes_on(&said) {
                            break;
                        }
                    }
                }
                out.push(toks);
            }
            self.unread.clear();
            let right = |read: &[u32], toks: &[u32]| (0..toks.len()).map(|i| echo_of(&[read, &toks[..i]].concat()) == toks[i]).collect::<Vec<bool>>();
            self.said = match self.sure {
                Some([yes, no]) => {
                    let of = |(q, toks): (&Followed, &Vec<u32>)| {
                        let read = [&self.rooms[q.slot as usize][..q.pos + q.next.len()], &q.next[q.next.len() - 1..]].concat();
                        right(&read, toks).into_iter().map(|r| if r { yes } else { no }).collect()
                    };
                    seqs.iter().zip(&out).map(of).collect()
                }
                None => Vec::new(),
            };
            Ok(out)
        }
        fn follow_sure(&mut self) -> Vec<Vec<f32>> {
            std::mem::take(&mut self.said)
        }
        fn head_halts(&self) -> bool {
            self.halts
        }
        fn follow_until(&mut self, halt: Option<crate::draft::Halt>) {
            assert!(halt.is_none() || self.halts, "a head whose passes do not end early told when to");
            self.until = halt;
        }
        fn draft_rows(&self, _rows: usize, _prompt: bool) -> usize {
            self.rides
        }
        fn keep_first(&mut self, pages: &[i32], n: usize) -> Result<()> {
            let room = &mut self.rooms[pages[0] as usize];
            assert!(n < room.len(), "slot {} cut back to {n} of its {} tokens", pages[0], room.len());
            room.truncate(n);
            Ok(())
        }
        fn overlaps(&self) -> bool {
            self.overlap
        }
        fn would_draft(&mut self, _ctx: &[u32]) -> bool {
            self.would
        }
        fn launch(&mut self, rows: &[Row], jobs: &[PrefillJob]) -> Result<Launched> {
            if !self.overlap {
                assert!(rows.iter().all(|r| r.after.is_none()), "a row whose token the step before chose, on a step that does not overlap");
                let mut done = match (self.one_step, jobs.is_empty()) {
                    (true, _) => self.round(rows, jobs)?,
                    (false, true) => (self.decode(rows)?, Vec::new()),
                    (false, false) => (Vec::new(), self.prefill_many(jobs)?),
                };
                self.make_draws(&mut done);
                return Ok(Launched { done: Some(done), tag: 0 });
            }
            if rows.iter().any(|r| !r.drafts.is_empty()) {
                // (as the executor's: rows with drafts run to their end, with no step out before them)
                assert!(self.out.is_empty() && rows.iter().all(|r| r.after.is_none()), "drafts in a step launched before the one before it landed");
                if let Some(f) = self.drafting.as_mut() {
                    f(rows[0].pos as usize);
                }
                let mut out = self.round(rows, jobs)?;
                self.make_draws(&mut out);
                return Ok(Launched { done: Some(out), tag: 0 });
            }
            let toks: Vec<u32> = rows.iter().map(|r| r.after.map_or(r.token, |h| self.heads[h])).collect();
            let rows: Vec<Row> = rows.iter().zip(&toks).map(|(r, &t)| Row::new(t, r.pos, r.pages)).collect();
            let mut out = self.round(&rows, jobs)?;
            self.make_draws(&mut out);
            self.heads = out.0.iter().map(|x| x.token).chain(out.1.iter().flatten().map(|x| x.token)).collect();
            self.launches += 1;
            self.ahead += !self.out.is_empty() as usize;
            self.out.push_back((self.launches, out));
            Ok(Launched { done: None, tag: self.launches })
        }
        fn landed(&self, _l: &Launched) -> bool {
            !self.busy
        }
        fn finish(&mut self, l: Launched) -> Result<Samples> {
            if let Some(d) = l.done {
                return Ok(d);
            }
            let (tag, out) = self.out.pop_front().expect("a step launched");
            assert_eq!(tag, l.tag, "steps finished out of their order");
            Ok(out)
        }
        fn draws_rows(&self) -> bool {
            self.own_draws
        }
        fn draw_rows(&mut self, draws: Vec<Option<crate::sampler::Draw>>) {
            self.to_draw = if self.drops_draws { Vec::new() } else { draws };
        }
        fn lays_rows(&self) -> bool {
            self.lays
        }
        fn lay(&mut self, laid: Vec<Option<crate::sampler::Proc>>) {
            assert!(self.out.is_empty(), "changes put on rows while a step was out whose tokens they may turn on");
            self.to_lay = laid;
        }
        fn choose(&mut self, l: &Launched, rows: Vec<Choice>) -> Result<()> {
            assert_eq!(self.out.len(), 1, "tokens chosen before the step before had landed");
            let (tag, mut out) = self.out.pop_back().expect("a step that is out");
            assert_eq!(tag, l.tag, "tokens chosen in a step that is not the last one launched");
            for c in rows {
                let best = c.proc.as_ref().map(|p| self.lay_row(c.row, p));
                let drawn = c.draw.as_ref().map(|d| crate::sampler::emu::draw_of(&self.rows[c.row], d));
                self.made_draws += drawn.is_some() as usize;
                self.chosen_late += 1;
                let x = out.0.iter_mut().chain(out.1.iter_mut().flatten()).nth(c.row).expect("a row the step samples");
                if let Some(b) = best {
                    (x.token, x.logit) = b;
                }
                x.token = drawn.unwrap_or(x.token);
                self.heads[c.row] = x.token;
            }
            self.out.push_back((tag, out));
            Ok(())
        }
        fn guess_draws(&mut self, of: Vec<(i32, crate::sampler::GuessDraws)>) {
            for (slot, d) in &of {
                for (at, &point) in (d.from..).zip(&d.points) {
                    let was = *self.numbers.entry((*slot, at)).or_insert(point);
                    assert_eq!(was, point, "slot {slot}: the token at {at} has another number than it was told with before");
                }
            }
            self.guess_told = of;
        }
        fn check_guesses(&mut self, of: Vec<Option<crate::sampler::Checked>>) {
            let made = std::mem::take(&mut self.lists);
            let check = |c: crate::sampler::Checked| {
                let (list, at) = made.get(&(c.slot, c.place)).filter(|l| self.head_knows && l.0[l.1].0 == c.guess)?;
                Some((list.clone(), *at, (c.coin, c.point)))
            };
            self.to_check = of.into_iter().map(|c| c.and_then(check)).collect();
        }
        fn abandon(&mut self) {
            self.abandoned += self.out.len();
            self.out.clear();
        }
        fn quiet(&self) -> bool {
            self.quiet
        }
        fn draft(&mut self, row: &Row, _ctx: &[u32], sampler: Option<&mut Sampler>) -> Result<Option<Vec<u32>>> {
            if self.overlap && !self.would {
                return Ok(None);
            }
            if self.drafts == 0 {
                return Ok(None);
            }
            (self.rounds, self.drawn_rounds) = (self.rounds + 1, self.drawn_rounds + sampler.is_some() as usize);
            let m = 1 + row.pos % (self.drafts + 1);
            let mut out = vec![self.put(row.pages, row.pos, &[row.token])];
            while out.len() < m {
                let (at, t) = (self.rooms[row.pages[0] as usize].len(), out[out.len() - 1]);
                out.push(self.put(row.pages, at, &[t]));
            }
            Ok(Some(out))
        }
        fn release(&mut self, pages: &[i32]) -> Result<()> {
            for &p in pages {
                self.rooms[p as usize].clear();
                self.numbers.retain(|k, _| k.0 != p);
                self.adapter_of[p as usize] = 0;
                self.base_last[p as usize] = 0;
                self.held[p as usize] = 0;
                self.marks[p as usize] = 0;
                assert_eq!(self.copying[p as usize], 0, "slot {p} emptied while its image was being copied back");
                self.loading[p as usize] = 0;
                // (its pages cleared: their slabs back, `kv12_release_blocks`; what the step promised it with them, `kv12_unpromise`)
                self.raw[p as usize] = 0;
                if let Some((a, b)) = self.asked.remove(&p) {
                    self.promised -= b - a;
                }
                self.emptied += 1;
                if let Some(pg) = &mut self.paged {
                    pg.release(p as usize);
                }
            }
            Ok(())
        }
        fn swap_memory(&self) -> Option<(u64, crate::kv_host::Maker)> {
            (self.host_room > 0)
                .then(|| ((self.host_room * self.token_bytes) as u64, Box::new(|b| Some(crate::kv_host::Seg::plain(b))) as crate::kv_host::Maker))
        }
        fn swap_cost(&self, slot: i32) -> Option<(usize, f64)> {
            (self.host_room > 0 && !self.rooms[slot as usize].is_empty()).then(|| (self.rooms[slot as usize].len() * self.token_bytes, self.link))
        }
        fn others_hold(&self) -> Option<u64> {
            self.others.as_ref().map(|o| o.load(Relaxed))
        }
        fn gpu_free(&self) -> Option<u64> {
            let given = self.cache_full.map_or(0, |full| full.saturating_sub(self.budget.unwrap_or(full)) as u64) << 20;
            let places = (self.places.map_or(0, |(loaded, _, mib)| (loaded - self.places_now) * mib) as u64) << 20;
            self.free.as_ref().map(|f| f.load(Relaxed) + given + places)
        }
        fn expert_cache_size(&self) -> Option<(u64, u64)> {
            self.places.map(|(loaded, _, mib)| (((self.places_now * mib) as u64) << 20, ((loaded * mib) as u64) << 20))
        }
        fn resize_experts(&mut self, share: f64) -> Result<u64> {
            let (loaded, least, mib) = self.places.ok_or_else(|| Error("no expert cache".into()))?;
            // (between steps: no slot is in a step, and the sequences keep their rooms)
            if self.place_fails > 0 {
                self.place_fails -= 1;
                return Err(Error::of(Kind::OutOfMemory, "cuMemAlloc of 80 MiB (143 MiB of the GPU's 22614 MiB free): out of memory (2)"));
            }
            // (the places at the share, rounded up, and at least a token's experts: as the executor makes them)
            self.places_now = ((loaded as f64 * share).ceil() as usize).clamp(least.min(loaded), loaded);
            self.place_shares.push(share);
            Ok(((self.places_now * mib) as u64) << 20)
        }
        fn cache_size(&self) -> Option<(u64, u64)> {
            let full = self.cache_full.filter(|_| !self.unmade)?;
            Some(((self.budget.unwrap_or(full) as u64) << 20, (full as u64) << 20))
        }
        fn let_go_cache(&mut self) -> Result<u64> {
            let (now, _) = self.cache_size().ok_or_else(|| Error("no plan".into()))?;
            if let Some(s) = (0..self.rooms.len()).find(|&s| !self.rooms[s].is_empty() || self.held[s] > 0) {
                return Err(Error(format!("the cache given back while slot {s} holds {} tokens", self.rooms[s].len())));
            }
            (self.unmade, self.named) = (true, Default::default());
            Ok(now)
        }
        fn resize_cache(&mut self, share: f64) -> Result<u64> {
            let full = self.cache_full.ok_or_else(|| Error("no plan".into()))?;
            if let Some(s) = (0..self.rooms.len()).find(|&s| !self.rooms[s].is_empty() || self.held[s] > 0) {
                return Err(Error(format!("the cache made again while slot {s} holds {} tokens", self.rooms[s].len())));
            }
            if self.resize_fails > 0 {
                (self.resize_fails, self.unmade) = (self.resize_fails - 1, true);
                return Err(Error::of(Kind::OutOfMemory, "cuMemAlloc of 1280 MiB (143 MiB of the GPU's 22614 MiB free): out of memory (2)"));
            }
            self.unmade = false;
            // (one sequence's whole window at the least, as the executor's pools)
            let b = ((full as f64 * share) as usize / PAGE * PAGE).max(self.window).min(full);
            (self.budget, self.named) = (Some(b), Default::default());
            self.resizes.push(share);
            Ok((b as u64) << 20)
        }
        fn swap_out(&mut self, slot: i32, host: &mut crate::kv_host::HostPages) -> Result<Option<u64>> {
            let s = slot as usize;
            assert_eq!(self.loading[s], 0, "slot {s} swapped out while it was copied back");
            let n = self.rooms[s].len();
            if n == 0 {
                return Ok(None);
            }
            let Some(at) = host.hold(n * self.token_bytes) else { return Ok(None) };
            // (the image: the room's length and mark, then its tokens, in the store's bytes)
            let words: Vec<u32> = [n as u32, self.marks[s] as u32].into_iter().chain(self.rooms[s].iter().copied()).collect();
            let img = host.image(at.id).expect("the image just held");
            for (i, w) in words.iter().enumerate() {
                img[4 * i..4 * i + 4].copy_from_slice(&w.to_le_bytes());
            }
            self.rooms[s].clear();
            self.tickets += 1;
            self.host.insert(at.id, n);
            (self.held[s], self.marks[s], self.raw[s]) = (0, 0, 0);
            if let Some((a, b)) = self.asked.remove(&slot) {
                self.promised -= b - a;
            }
            Ok(Some(at.id))
        }
        fn swap_in(&mut self, slot: i32, ticket: u64, upto: usize, host: &mut crate::kv_host::HostPages) -> Result<Option<usize>> {
            let s = slot as usize;
            assert!(self.rooms[s].is_empty() && self.held[s] == 0, "a copy back into slot {s}, which holds {} tokens", self.rooms[s].len());
            let n = *self.host.get(&ticket).expect("a ticket given");
            assert!(upto > n, "room for {upto} tokens asked for a sequence of {n}");
            // (its raw pages take their slabs as they load: not now where the pool has too few)
            if let Some(slabs) = self.slabs {
                let have = slabs as i64 - self.raw.iter().sum::<usize>() as i64;
                if !crate::dynamic::pages::room(&[n.div_ceil(PAGE) as i64], &[have], &[self.promised as i64]) {
                    return Ok(None);
                }
                self.raw[s] = n.div_ceil(PAGE);
            }
            if let Some(budget) = self.budget {
                if self.held.iter().sum::<usize>() + upto.div_ceil(PAGE) * PAGE > budget {
                    return Ok(None);
                }
                self.held[s] = upto.div_ceil(PAGE) * PAGE;
            }
            self.host.remove(&ticket).expect("a ticket given");
            // (read back from the image's bytes, which the store kept)
            let img = host.image(ticket).expect("the image of a ticket given");
            let word = |i: usize| u32::from_le_bytes(img[4 * i..4 * i + 4].try_into().expect("4 bytes"));
            assert_eq!(word(0) as usize, n, "the image's length");
            let (mark, room) = (word(1) as usize, (0..n).map(|i| word(2 + i)).collect());
            (self.rooms[s], self.marks[s], self.loading[s], self.copying[s]) = (room, mark, self.load_polls, ticket);
            Ok(Some(n))
        }
        fn swap_ready(&mut self, slot: i32, wait: bool, host: &mut crate::kv_host::HostPages) -> Result<bool> {
            let s = slot as usize;
            if wait || self.loading[s] == 0 {
                self.loading[s] = 0;
                // (done: the image goes back to the store)
                if self.copying[s] != 0 {
                    host.let_go(std::mem::take(&mut self.copying[s]));
                }
                return Ok(true);
            }
            self.loading[s] -= 1;
            Ok(false)
        }
        fn swap_drop(&mut self, ticket: u64, host: &mut crate::kv_host::HostPages) {
            self.host.remove(&ticket).expect("a ticket given");
            host.let_go(ticket);
            self.dropped += 1;
        }
        fn shares_starts(&self) -> bool {
            // (paged: no start is shared, the rooms are the blocks' alone)
            self.keeps && self.paged.is_none() && (!self.whole_only || self.snap_every > 0)
        }
        fn snap_every(&self) -> usize {
            if self.whole_only {
                self.snap_every
            } else {
                0
            }
        }
        fn take_removed(&mut self) -> Vec<u128> {
            std::mem::take(&mut self.removed)
        }
        fn name(&mut self, slot: i32, first: usize, keys: &[u128]) -> Result<()> {
            let room = &self.rooms[slot as usize];
            assert!((first + keys.len()) * PAGE <= room.len(), "blocks {first} to {} named of a slot that holds {} tokens", first + keys.len(), room.len());
            for (i, &k) in keys.iter().enumerate() {
                if let std::collections::hash_map::Entry::Vacant(v) = self.named.entry(k) {
                    v.insert(room[(first + i) * PAGE..(first + i + 1) * PAGE].to_vec());
                    self.name_order.push_back(k);
                    if self.spare[slot as usize] {
                        self.not_copied.insert(k);
                    }
                }
            }
            self.names_of[slot as usize].truncate(first);
            self.names_of[slot as usize].extend_from_slice(keys);
            // (the state at a boundary the last block named ends on, where the slot ends there too)
            let end = (first + keys.len()) * PAGE;
            if let Some(&k) = keys.last().filter(|_| self.whole_only && self.snap_every > 0 && end == room.len() && end % self.snap_every == 0) {
                let state = room.clone();
                if self.snaps.insert(k, state).is_none() {
                    self.snap_order.push(k);
                }
                if self.snap_most > 0 && self.snap_order.len() > self.snap_most {
                    let k = self.snap_order.remove(0);
                    self.snaps.remove(&k);
                }
            }
            // (past the cap, the oldest names let go: to the host first where the tier is on)
            while self.name_cap.is_some_and(|c| self.named.len() > c) {
                let k = self.name_order.pop_front().expect("a name kept");
                let toks = self.named.remove(&k).expect("a name kept");
                if !self.not_copied.remove(&k) && self.hosting {
                    let bytes = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
                    let block = (k, crate::kv_host::HostBlock { form: crate::kv_host::Form::Bf16, bytes, states: None });
                    if self.late {
                        self.owed.push(block)
                    } else {
                        self.spilled.push(block)
                    }
                }
                self.removed.push(k);
            }
            Ok(())
        }
        fn keep_question(&mut self, slot: i32, upto: usize, key: u128) -> Result<()> {
            let room = &self.rooms[slot as usize];
            assert_eq!((room.len(), self.named.contains_key(&key)), (upto, true), "a question's end that is not the slot's");
            // (for good, whatever boundaries come after)
            self.snaps.insert(key, room.clone());
            self.snap_order.retain(|&k| k != key);
            self.questions.push(upto);
            Ok(())
        }
        fn host_block_bytes(&self) -> Option<usize> {
            self.name_cap.map(|_| 4 * PAGE)
        }
        fn host_spill(&mut self, limit: u64) {
            self.hosting = limit > 0;
        }
        fn host_spilled(&mut self) -> Vec<(u128, crate::kv_host::HostBlock)> {
            std::mem::take(&mut self.spilled)
        }
        fn names_held(&self) -> Vec<u128> {
            self.named.keys().copied().collect()
        }
        fn host_save(&mut self, keys: &[u128]) -> Result<()> {
            for &k in keys.iter().filter(|_| self.hosting) {
                if let Some(toks) = self.named.get(&k) {
                    let bytes = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
                    self.spilled.push((k, crate::kv_host::HostBlock { form: crate::kv_host::Form::Bf16, bytes, states: None }));
                }
            }
            Ok(())
        }
        fn host_settle(&mut self, keys: &[u128]) -> Result<()> {
            let (now, later) = std::mem::take(&mut self.owed).into_iter().partition(|o| keys.contains(&o.0));
            self.owed = later;
            self.spilled.extend::<Vec<_>>(now);
            Ok(())
        }
        fn host_owes(&self, key: u128) -> bool {
            self.owed.iter().any(|o| o.0 == key)
        }
        fn host_dropped(&mut self, keys: &[u128]) {
            self.host_gone.extend_from_slice(keys);
        }
        fn host_spare(&mut self, slot: i32, on: bool) {
            self.spare[slot as usize] = on;
        }
        fn slides(&self) -> bool {
            self.sliding
        }
        fn host_price(&self, _keys: &[u128], _tokens: usize) -> Option<(usize, usize)> {
            self.price
        }
        fn host_copies(&self) -> Option<crate::kv_host::Copies> {
            self.rates.map(|rates| crate::kv_host::Copies { owed: self.owed.len(), waited: 0, uncopied: 0, rates })
        }
        fn host_measure(&mut self) -> Result<Option<(f64, f64)>> {
            let Some(now) = self.measures else { return Ok(None) };
            self.measured += 1;
            let was = self.rates.replace(now).and_then(|r| r.back_rate()).unwrap_or(0.0);
            Ok(Some((was, now.back_rate().unwrap_or(0.0))))
        }
        fn host_reach<'a>(&self, keys: &[u128], host: &dyn Fn(u128) -> Option<&'a crate::kv_host::HostBlock>) -> (usize, Vec<usize>) {
            let n = keys.iter().take_while(|&&k| self.named.contains_key(&k) || host(k).is_some()).count();
            (n * PAGE, (0..n).filter(|&i| !self.named.contains_key(&keys[i])).collect())
        }
        fn adopt_host(&mut self, slot: i32, keys: &[u128], blocks: &[(u128, Arc<crate::kv_host::HostBlock>)]) -> Result<Option<usize>> {
            // (rooms of a budget, as the executor's pools are: a copy takes a block of its own, and what the other slots hold, a kept sequence's too, is not to take)
            if let Some(budget) = self.budget {
                if self.held.iter().sum::<usize>() + blocks.len() * PAGE > budget {
                    self.no_room += 1;
                    return Ok(None);
                }
                self.held[slot as usize] = blocks.len() * PAGE;
            }
            for (k, b) in blocks {
                if b.bytes.len() != 4 * PAGE {
                    return Err(crate::ffi::Error(format!("a host block of {} bytes", b.bytes.len())));
                }
                let toks = b.bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if self.named.insert(*k, toks).is_none() {
                    self.name_order.push_back(*k);
                }
                self.back += 1;
            }
            self.adopt(slot, keys).map(Some)
        }
        fn window_lost(&mut self, _slot: i32, _keys: &[u128], _held: usize) -> usize {
            self.lost
        }
        fn held_by_name(&self, keys: &[u128]) -> usize {
            if self.whole_only {
                return (1..=keys.len())
                    .rev()
                    .find(|&j| self.snaps.contains_key(&keys[j - 1]) && keys[..j].iter().all(|k| self.named.contains_key(k)))
                    .map_or(0, |j| j * PAGE);
            }
            keys.iter().take_while(|k| self.named.contains_key(k)).count() * PAGE
        }
        fn adopt(&mut self, slot: i32, keys: &[u128]) -> Result<usize> {
            assert!(self.rooms[slot as usize].is_empty(), "a start looked for into slot {slot}, which holds {}", self.rooms[slot as usize].len());
            if self.whole_only {
                let n = self.held_by_name(keys);
                let state = if n > 0 { self.snaps[&keys[n / PAGE - 1]].clone() } else { Vec::new() };
                let blocks: Vec<u32> = keys[..n / PAGE].iter().flat_map(|k| self.named[k].iter().copied()).collect();
                assert_eq!(state, blocks, "a kept state that is not its blocks' tokens");
                self.adopted.push((slot, n));
                self.rooms[slot as usize] = state;
                return Ok(n);
            }
            let found: Vec<u32> = keys.iter().map_while(|k| self.named.get(k)).flatten().copied().collect();
            // (asked for again: copied as they go)
            keys[..found.len() / PAGE].iter().for_each(|k| {
                self.not_copied.remove(k);
            });
            self.names_of[slot as usize] = keys[..found.len() / PAGE].to_vec();
            self.adopted.push((slot, found.len()));
            self.rooms[slot as usize] = found;
            Ok(self.rooms[slot as usize].len())
        }
        fn share(&mut self, from: i32, to: i32, upto: usize) -> Result<usize> {
            assert!(from != to && self.rooms[to as usize].is_empty(), "a start shared into slot {to}, which holds {}", self.rooms[to as usize].len());
            assert!(upto <= self.rooms[from as usize].len(), "{upto} tokens shared of a slot that holds {}", self.rooms[from as usize].len());
            let mark = self.marks[from as usize];
            let n = match (self.whole_only, mark > 0 && mark <= upto) {
                (false, _) => upto / PAGE * PAGE,
                (true, true) => mark,
                (true, false) => 0,
            };
            self.rooms[to as usize] = self.rooms[from as usize][..n].to_vec();
            if self.whole_only {
                self.marks[to as usize] = n;
            }
            self.shared.push((from, to, upto, n));
            Ok(n)
        }
        fn mark(&mut self, slot: i32, n: usize) -> Result<()> {
            assert_eq!(self.rooms[slot as usize].len(), n, "a mark at {n} of a slot that holds {}", self.rooms[slot as usize].len());
            if self.marking {
                self.marks[slot as usize] = n;
            }
            Ok(())
        }
        fn keeps(&self) -> bool {
            self.keeps
        }
        fn resume(&mut self, slot: i32, upto: usize) -> Result<usize> {
            let room = &mut self.rooms[slot as usize];
            assert!(upto > 0 && upto <= room.len(), "a slot of {} tokens resumed at {upto}", room.len());
            let mark = self.marks[slot as usize];
            let kept = match (self.whole_only && upto < room.len(), mark > 0 && mark <= upto) {
                (false, _) => upto,
                (true, true) => mark,
                (true, false) => 0,
            };
            // (paged: where its blocks hold what a step there reads, as `Dyn::resume`)
            let kept = self.paged.as_mut().map_or(kept, |p| p.shrink(slot as usize, kept, self.chunk));
            if kept > 0 {
                room.truncate(kept);
                // (asked for again, as `Pages::goes_on`: copied as they go)
                self.names_of[slot as usize].truncate(kept / PAGE);
                self.names_of[slot as usize].iter().for_each(|k| {
                    self.not_copied.remove(k);
                });
            }
            self.resumed.push((slot, upto, kept));
            Ok(kept)
        }
        fn grow(&mut self, slot: i32, upto: usize) -> Result<bool> {
            if let Some(slabs) = self.slabs {
                // (`Dyn::kv12_room`: a slab for every page the next pass writes, beside what this step promised; else the newest is paused)
                let n = self.rooms[slot as usize].len();
                let (more, pages) = crate::dynamic::pages::pages_more(self.asked.get(&slot).copied(), n, upto.min(n + self.chunk));
                let have = slabs as i64 - self.raw.iter().sum::<usize>() as i64;
                if !crate::dynamic::pages::room(&[more as i64], &[have], &[self.promised as i64]) {
                    return Ok(false);
                }
                self.promised += more;
                self.asked.insert(slot, pages);
            }
            if let Some(p) = &mut self.paged {
                let (s, n) = (slot as usize, self.rooms[slot as usize].len());
                return Ok(if self.jumps { p.grow(s, upto) } else { p.grow_from(s, n, upto, self.chunk) });
            }
            let Some(budget) = self.budget else { return Ok(true) };
            let want = upto.div_ceil(PAGE) * PAGE;
            let have = self.held[slot as usize];
            if want <= have {
                return Ok(true);
            }
            if self.held.iter().sum::<usize>() + want - have > budget {
                return Ok(false);
            }
            self.held[slot as usize] = want;
            Ok(true)
        }
    }

    /// Every sequence on a slot step gives the tokens it gives alone, however many run together, with prompts one a pass or several in one; no more run at once than there are slots, and every slot is
    /// empty again at the end.
    #[test]
    fn a_slot_step_gives_each_sequence_its_tokens_alone() {
        for (slots, users, batch, chunk) in [(1, 4, 1, 16), (3, 4, 1, 16), (4, 4, 4, 16), (4, 8, 4, 64), (8, 8, 8, 7), (24, 64, 24, 512)] {
            let mut f = SlotFake::new(slots, 256, chunk);
            f.batch = batch;
            let mut s = Sched::new(f, users);
            assert_eq!(s.users(), users.min(slots));
            let reqs: Vec<(Vec<u32>, usize)> = (0..slots.max(9) + 3).map(|k| (prompt(k as u32 + 1, 3 + 11 * (k % 9)), 5 + 3 * (k % 9))).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rx) {
                assert_eq!(collect(rx), (reference(p, *n), Finish::Length), "slots {slots}, batch {batch}, chunk {chunk}");
            }
            assert!(s.be.most <= slots);
            assert!(s.be.rooms.iter().all(Vec::is_empty) && s.be.emptied == reqs.len());
            assert_eq!(s.available(), slots);
            if batch > 1 && slots > 1 && chunk >= 64 {
                assert!(s.be.batches > 0, "prompts ran together");
            }
            if slots > 1 {
                assert!(s.be.steps.iter().any(|&r| r > 1), "decode steps of several rows");
            }
        }
    }

    /// Prompts that wait together share passes, the oldest first: chunks of at most `prefill_together` tokens each as many as a pass holds, longer ones while the pass's
    /// prompt tokens stay within `prefill_shared`, and a chunk that does not join keeps the later ones behind it. With no such bound a longer chunk is alone, as it was. A round
    /// of two passes and a round of one step cut alike, and every reply is the reply alone.
    #[test]
    fn prompts_that_wait_together_share_a_pass_within_its_bound() {
        let cases: [(&[usize], (usize, usize), &[&[usize]]); 6] = [
            (&[100; 8], (64, 512), &[&[100; 5], &[100; 3]]),
            (&[100; 3], (64, 0), &[&[100], &[100], &[100]]),
            (&[30; 8], (64, 0), &[&[30; 8]]),
            (&[30, 30, 100, 30], (64, 100), &[&[30, 30], &[100], &[30]]),
            (&[300, 300, 30, 400], (64, 512), &[&[300], &[300, 30], &[400]]),
            (&[3000, 100, 100], (64, 0), &[&[2048], &[952], &[100], &[100]]),
        ];
        for one_step in [false, true] {
            for (lens, together, passes) in cases {
                let mut f = SlotFake::new(8, 4096, 2048);
                (f.batch, f.together, f.one_step) = (8, Some(together), one_step);
                let mut s = Sched::new(f, 8);
                let reqs: Vec<Vec<u32>> = lens.iter().enumerate().map(|(k, &n)| prompt(k as u32 + 1, n)).collect();
                let rx: Vec<_> = reqs.iter().map(|p| add(&mut s, p.clone(), 4).0).collect();
                run(&mut s);
                for (p, rx) in reqs.iter().zip(&rx) {
                    assert_eq!(collect(rx), (reference(p, 4), Finish::Length), "{lens:?} with {together:?}, one step {one_step}");
                }
                let ran: Vec<Vec<usize>> = s.be.chunks.iter().filter(|c| !c.is_empty()).cloned().collect();
                let want: Vec<Vec<usize>> = passes.iter().map(|p| p.to_vec()).collect();
                assert_eq!(ran, want, "{lens:?} with {together:?}, one step {one_step}");
            }
        }
    }

    /// On a GPU whose passes hold several whole prompts (`pass_fixed`) as many go together as are the sooner read so, whatever the bound of the short ones: many that wait in a few long passes, two that wait
    /// one after the other where a pass's fixed part is small beside them; one sequence has its part of a pass at most, and the short ones go right behind a long one. Every reply is the reply alone, and
    /// the figures of /stats say how many passes were such.
    #[test]
    fn whole_prompts_share_a_pass_where_they_are_the_sooner_read() {
        // (the prompts' tokens, the fixed part in tokens, the passes)
        let cases: [(&[usize], usize, &[&[usize]]); 7] = [
            (&[1100; 16], 1024, &[&[1100; 7], &[1100; 5], &[1100; 3], &[1100]]),
            (&[1100; 2], 1024, &[&[1100; 2]]),
            (&[1100; 2], 300, &[&[1100], &[1100]]),
            (&[1100; 3], 0, &[&[1100], &[1100], &[1100]]),
            (&[1100], 1024, &[&[1100]]),
            (&[3000], 1024, &[&[2048], &[952]]),
            (&[5000, 1000, 1000], 1024, &[&[2048, 1000, 1000], &[2048], &[904]]),
        ];
        for one_step in [false, true] {
            for (lens, fixed, passes) in cases {
                let mut f = SlotFake::new(16, 8192, 8192);
                (f.batch, f.together, f.one_step, f.fixed, f.part) = (16, Some((64, 512)), one_step, fixed, Some(2048));
                let mut s = Sched::new(f, 16);
                let reqs: Vec<Vec<u32>> = lens.iter().enumerate().map(|(k, &n)| prompt(k as u32 + 1, n)).collect();
                let rx: Vec<_> = reqs.iter().map(|p| add(&mut s, p.clone(), 4).0).collect();
                run(&mut s);
                for (p, rx) in reqs.iter().zip(&rx) {
                    assert_eq!(collect(rx), (reference(p, 4), Finish::Length), "{lens:?} at {fixed}, one step {one_step}");
                }
                let ran: Vec<Vec<usize>> = s.be.chunks.iter().filter(|c| !c.is_empty()).cloned().collect();
                // (the last case in one step: the two short prompts' replies are in the steps of the long one's next parts, which are as long as without them)
                let want: Vec<Vec<usize>> = passes.iter().map(|p| p.to_vec()).collect();
                assert_eq!(ran, want, "{lens:?} at {fixed}, one step {one_step}");
                let wide: Vec<&[usize]> = passes.iter().copied().filter(|p| p.len() > 1).collect();
                let most = |of: &dyn Fn(&[usize]) -> usize| wide.iter().map(|p| of(p)).max().unwrap_or(0) as u64;
                let st = &s.stats;
                assert_eq!((st.wide_passes, st.wide_prompts, st.wide_tokens), (wide.len() as u64, most(&|p| p.len()), most(&|p| p.iter().sum())), "{lens:?}");
            }
        }
    }

    /// Where a long prompt goes on past its part of the pass the ones at most a quarter as long go right behind it, the least first; else all as they came.
    #[test]
    fn the_short_prompts_go_right_behind_a_long_one() {
        assert_eq!(behind_long(&[9000, 3000, 2000, 100, 2000], 2048), [0, 3, 2, 4, 1]);
        assert_eq!(behind_long(&[2048, 3000, 100], 2048), [0, 1, 2]);
        assert!(behind_long(&[], 2048).is_empty());
    }

    /// A pass's parts where a long prompt is being read and shorter ones wait (`beside_long`): half of it for them at most, the least rest first, and the oldest has the others.
    #[test]
    fn a_long_prompt_has_at_least_half_of_every_pass_and_shorter_ones_the_rest() {
        assert_eq!(beside_long(&[30_000, 100, 60], 512, 8), Some(vec![(0, 352), (2, 60), (1, 100)]));
        // (more than half: cut, and the next waits; two alike in the order they came)
        assert_eq!(beside_long(&[30_000, 900, 200, 200], 512, 8), Some(vec![(0, 256), (2, 200), (3, 56)]));
        assert_eq!(beside_long(&[30_000, 10, 10, 10], 512, 3), Some(vec![(0, 492), (1, 10), (2, 10)]));
        // (as they came: the oldest ends in the pass; nothing a quarter of it waits; prompts that share no pass, or a pass of one prompt; nothing else, nothing at all)
        for (rests, total, most) in
            [(&[512, 10][..], 512, 8), (&[4000, 1001], 512, 8), (&[30_000, 100], 0, 8), (&[30_000, 100], 512, 1), (&[30_000], 512, 8), (&[], 512, 8)]
        {
            assert_eq!(beside_long(rests, total, most), None, "{rests:?} in {total} of {most}");
        }
    }

    /// Short prompts that keep coming while a long one is read: each has its first token within a few passes of its coming, the long one goes on in every pass and ends, and every
    /// reply is the reply alone, in rounds of two passes and of one step, with a reply decoding beside them and without.
    #[test]
    fn short_prompts_do_not_wait_for_a_long_one_nor_hold_it_up() {
        for (one_step, beside) in [(false, false), (true, false), (true, true)] {
            let mut f = SlotFake::new(8, 40_000, 2048);
            (f.batch, f.together, f.one_step) = (8, Some((64, 512)), one_step);
            let mut s = Sched::new(f, 8);
            let first = beside.then(|| add(&mut s, prompt(1, 8), 400).0);
            if beside {
                (0..3).for_each(|_| s.tick().map(|_| ()).unwrap());
            }
            let long = add(&mut s, prompt(2, 30_000), 4).0;
            s.tick().unwrap();
            let mut shorts = Vec::new();
            let reads = |s: &Sched<SlotFake>| s.active.iter().any(|q| q.prefilling && q.tokens.len() >= 30_000);
            while reads(&s) {
                let req = prompt(100 + shorts.len() as u32, 100);
                let rx = add(&mut s, req.clone(), 4).0;
                let before = s.active.iter().find(|q| q.tokens.len() >= 30_000).expect("the long prompt").done;
                let mut rounds = 0;
                while s.waiting.iter().chain(&s.active).any(|q| q.tokens[..] == req[..]) {
                    s.tick().unwrap();
                    rounds += 1;
                    assert!(rounds <= 4, "a prompt of 100 tokens has waited {rounds} rounds");
                }
                assert!(!reads(&s) || s.active.iter().any(|q| q.tokens.len() >= 30_000 && q.done >= before + 256), "the long prompt goes on");
                shorts.push((req, rx));
            }
            assert!(shorts.len() > 5, "{} short prompts beside the long one", shorts.len());
            run(&mut s);
            assert_eq!(collect(&long), (reference(&prompt(2, 30_000), 4), Finish::Length));
            for (p, rx) in &shorts {
                assert_eq!(collect(rx), (reference(p, 4), Finish::Length));
            }
            if let Some(rx) = first {
                assert_eq!(collect(&rx), (reference(&prompt(1, 8), 400), Finish::Length));
            }
        }
    }

    /// A long prompt with short ones behind it: they have a part of its next pass (`beside_long`), and it has whole passes again after them, less a token for each of their
    /// replies where those decode in the same step.
    #[test]
    fn a_long_prompt_takes_whole_passes_again_after_the_short_ones() {
        for (one_step, passes) in [(false, [vec![312, 100, 100], vec![2048], vec![640]]), (true, [vec![312, 100, 100], vec![2046], vec![642]])] {
            let mut f = SlotFake::new(8, 4096, 2048);
            (f.batch, f.together, f.one_step) = (8, Some((64, 512)), one_step);
            let mut s = Sched::new(f, 8);
            let reqs: Vec<Vec<u32>> = [3000, 100, 100].iter().enumerate().map(|(k, &n)| prompt(k as u32 + 1, n)).collect();
            let rx: Vec<_> = reqs.iter().map(|p| add(&mut s, p.clone(), 4).0).collect();
            run(&mut s);
            for (p, rx) in reqs.iter().zip(&rx) {
                assert_eq!(collect(rx), (reference(p, 4), Finish::Length), "one step {one_step}");
            }
            let ran: Vec<Vec<usize>> = s.be.chunks.iter().filter(|c| !c.is_empty()).cloned().collect();
            assert_eq!(ran, passes, "one step {one_step}");
        }
    }

    /// Admission is first come, first served: with one slot each sequence's prompt begins when the one before it has ended, in the order the requests came; a later short one does not pass an earlier
    /// long one. (The order is the step's, as it sees each prompt begin: the events reach the requests on a thread of their own.)
    #[test]
    fn admission_is_in_the_order_requests_come() {
        let mut s = Sched::new(SlotFake::new(1, 256, 16), 4);
        let lens = [40usize, 2, 30, 1];
        let prompts: Vec<Vec<u32>> = lens.iter().map(|&n| prompt(n as u32, 5)).collect();
        let rx: Vec<_> = prompts.iter().zip(lens).map(|(p, n)| add(&mut s, p.clone(), n).0).collect();
        run(&mut s);
        let begun: Vec<usize> = s.be.begun.iter().map(|t| prompts.iter().position(|p| p[0] == *t).expect("a prompt")).collect();
        assert_eq!(begun, vec![0, 1, 2, 3]);
        for ((p, n), r) in prompts.iter().zip(lens).zip(&rx) {
            assert_eq!(collect(r), (reference(p, n), Finish::Length));
        }
    }

    /// Fairness while decoding: every round with a decode step gives every sequence that is decoding one token, so the replies of sequences that started together never differ by more than a token
    /// until one ends; a new prompt runs beside them (they wait for it at most a few rounds, never until it is done). (Counted in the step's rooms, which the rounds fill, not by the events, which reach
    /// the requests on a thread of their own.)
    #[test]
    fn every_decoding_sequence_gets_a_token_each_step() {
        let mut s = Sched::new(SlotFake::new(4, 4096, 32), 4);
        let rx: Vec<_> = (0..3).map(|k| add(&mut s, prompt(k + 1, 8), 200).0).collect();
        let mut late: Option<Receiver<Ev>> = None;
        let (mut rounds_waited, mut longest_wait) = (0, 0);
        // (slots 0, 1 and 2 are the three's: the lowest free slot is taken first)
        let made = |s: &Sched<SlotFake>| -> Vec<usize> { (0..3).map(|k| s.be.rooms[k].len().saturating_sub(8)).collect() };
        for round in 0..400 {
            if s.idle() {
                break;
            }
            if round == 20 {
                // a long prompt comes while the three decode: 2,000 tokens, 63 chunks
                late = Some(add(&mut s, prompt(99, 2000), 4).0);
            }
            let before = made(&s);
            s.tick().unwrap();
            let got = made(&s);
            if got.iter().all(|&g| g > 0 && g < 199) {
                let (lo, hi) = (got.iter().min().unwrap(), got.iter().max().unwrap());
                assert!(hi - lo <= 1, "round {round}: {got:?}");
            }
            if got == before && got.iter().any(|&g| g > 0 && g < 199) {
                rounds_waited += 1;
                longest_wait = longest_wait.max(rounds_waited);
            } else {
                rounds_waited = 0;
            }
        }
        run(&mut s);
        assert!(longest_wait <= MAX_LONG_SKIPS as usize + 1, "decoding sequences waited {longest_wait} rounds in a row");
        for (k, r) in rx.iter().enumerate() {
            assert_eq!(collect(r), (reference(&prompt(k as u32 + 1, 8), 200), Finish::Length));
        }
        assert_eq!(collect(&late.unwrap()).0, reference(&prompt(99, 2000), 4));
    }

    /// What a prefix is for decides which kept conversation gives its slot (#1274; mlx-lm's order): an old answer's tail before the last holder of a
    /// start that requests share; among tails, the oldest; a start another kept one holds too is a tail; a pinned or spared one does not go while
    /// another may; nothing shared: the oldest, as before.
    #[test]
    fn a_shared_start_outlives_the_tails_of_old_answers() {
        let sys: Vec<u32> = (0..40).collect();
        let conv = |tail: u32| sys.iter().copied().chain(1000 * tail..1000 * tail + 20).collect::<Vec<u32>>();
        let (a, b, other): (Vec<u32>, Vec<u32>, Vec<u32>) = (conv(1), conv(2), (500..560).collect());
        // (the oldest is the one holder of a start requests share: the old answer after it goes first)
        assert_eq!(victim(&[((&a, &[]), 7, 40, true), ((&other, &[]), 7, 0, true)]), Some(1));
        // (two hold the start: the oldest of them is a tail)
        assert_eq!(victim(&[((&a, &[]), 7, 40, true), ((&b, &[]), 7, 40, true), ((&other, &[]), 7, 0, true)]), Some(0));
        // (the same tokens in another scope do not hold it for this one)
        assert_eq!(victim(&[((&a, &[]), 7, 40, true), ((&b, &[]), 8, 40, true), ((&other, &[]), 7, 0, true)]), Some(2));
        // (nothing shared: the oldest)
        assert_eq!(victim(&[((&a, &[]), 7, 0, true), ((&other, &[]), 7, 0, true)]), Some(0));
        // (only holders of shared starts are left: the oldest of them)
        assert_eq!(victim(&[((&a, &[]), 7, 40, true), ((&other, &[]), 7, 45, true)]), Some(0));
        // (one that may not go does not, while another may; none may: none)
        assert_eq!(victim(&[((&other, &[]), 7, 0, false), ((&a, &[]), 7, 40, true)]), Some(1));
        assert_eq!(victim(&[((&other, &[]), 7, 0, false)]), None);
        assert_eq!(victim(&[]), None);
    }

    /// A step that keeps: a slot fake of `slots` rooms whose finished sequences stay in them.
    fn keeping(slots: usize) -> Sched<SlotFake> {
        let mut f = SlotFake::new(slots, 512, 16);
        f.keeps = true;
        Sched::new(f, slots)
    }

    /// One request run to its end: its reply.
    fn turn(s: &mut Sched<SlotFake>, prompt: &[u32], max_new: usize) -> Vec<u32> {
        let (rx, _) = add(s, prompt.to_vec(), max_new);
        run(s);
        let (got, f) = collect(&rx);
        assert_eq!(f, Finish::Length);
        got
    }

    /// R4c's first step, a conversation: its next turn sends the turns before it again and goes on in the slot the last one finished in, from the tokens the slot holds; every reply is
    /// the reply the whole prompt gives from its first token (the fake's next token is a function of every token before it, and it refuses tokens that are not put where its slot
    /// ends). The prompt tokens found are counted; a regenerated reply (the same prompt again) goes on from the prompt's end.
    #[test]
    fn a_conversations_next_turn_goes_on_in_its_slot() {
        let mut s = keeping(2);
        let p1 = prompt(1, 40);
        let r1 = turn(&mut s, &p1, 8);
        assert_eq!(r1, reference(&p1, 8));
        assert_eq!((s.kept(), s.be.emptied, s.available()), (1, 0, 2), "the finished sequence stays in its slot, which can still be had");
        // the next turn: the prompt, the reply, and more
        let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
        let r2 = turn(&mut s, &p2, 8);
        assert_eq!(r2, reference(&p2, 8));
        // (the slot held the prompt and the reply but its last token, whose keys and values no step wrote)
        assert_eq!(s.be.resumed, vec![(0, 47, 47)]);
        assert_eq!((s.stats.prompt, s.stats.hit), (40 + 58, 47));
        assert_eq!(s.be.begun, vec![p1[0]], "the second turn did not begin at its first token");
        // a third turn, and the second's reply asked for again (from the end of its prompt: the slot is cut back)
        let p3: Vec<u32> = [&p2[..], &r2[..], &prompt(3, 5)[..]].concat();
        assert_eq!(turn(&mut s, &p3, 4), reference(&p3, 4));
        assert_eq!(s.be.resumed[1], (0, 65, 65));
        assert_eq!(turn(&mut s, &p3, 6), reference(&p3, 6));
        assert_eq!(s.be.resumed[2], (0, 70, 70), "the prompt but its last token, which is run for its logits");
        assert_eq!((s.be.emptied, s.be.begun.len(), s.kept()), (0, 1, 1));
    }

    /// Exact replies (`ModelStep::exact`): a finished sequence is kept cut back to its prompt, so a conversation's next turn goes on from the first turn's prompt and
    /// reads the first reply as a prompt's tokens, as the same conversation sent whole does; the same request again goes on from its prompt but the last token. Every
    /// reply is the reply the whole prompt gives.
    #[test]
    fn exact_replies_keep_a_finished_sequence_to_its_prompt() {
        for one_step in [false, true] {
            let mut f = SlotFake::new(2, 512, 16);
            (f.keeps, f.exact, f.one_step) = (true, true, one_step);
            let mut s = Sched::new(f, 2);
            let p1 = prompt(1, 40);
            let r1 = turn(&mut s, &p1, 8);
            assert_eq!(r1, reference(&p1, 8));
            assert_eq!((s.be.resumed.clone(), s.kept(), s.be.emptied), (vec![(0, 40, 40)], 1, 0), "kept, cut back to its prompt as it ended");
            let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
            assert_eq!(turn(&mut s, &p2, 8), reference(&p2, 8));
            // (the next turn found the first prompt and ran the first reply and what follows it as its prompt's tokens)
            assert_eq!((s.stats.prompt, s.stats.hit, s.be.ran), (40 + 58, 40, 40 + 18));
            assert_eq!(s.be.begun, vec![p1[0]], "the second turn did not begin at its first token");
            // the same request again: from its prompt but the last token, which is run for its logits
            assert_eq!(turn(&mut s, &p2, 8), reference(&p2, 8));
            assert_eq!((s.stats.hit, s.be.ran), (40 + 57, 40 + 18 + 1));
        }
        // (the blocks named and found by name are a prompt's too: a second conversation that begins as the first's prompt and reply do finds the prompt's full blocks)
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.exact) = (true, true);
        let mut s = Sched::new(f, 2);
        let p1 = prompt(1, 40);
        let r1 = turn(&mut s, &p1, 24);
        let named: Vec<usize> = s.be.named.values().map(Vec::len).collect();
        assert_eq!(named.iter().sum::<usize>(), 40 / PAGE * PAGE, "the prompt's full blocks named, none of the reply's: {named:?}");
        let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
        assert_eq!(turn(&mut s, &p2, 8), reference(&p2, 8));
    }

    /// Exact replies: a sequence sent back for room runs again as it first ran, its prompt as a prompt and each token it wrote a step (the fake refuses a prompt pass past
    /// the request's prompt); the request is sent each token once, and every reply is the one it has alone. A sequence that shares a running one's start shares its
    /// prompt's tokens alone.
    #[test]
    fn exact_replies_run_a_sequence_sent_back_as_it_first_ran() {
        for (slots, budget, one_step) in [(4, 160, false), (8, 256, true), (8, 96, false), (8, 96, true)] {
            let mut f = SlotFake::new(slots, 512, 16);
            (f.budget, f.exact, f.one_step) = (Some(budget), true, one_step);
            let mut s = Sched::new(f, slots);
            let reqs: Vec<(Vec<u32>, usize)> = (0..10).map(|k| (prompt(k as u32 + 7, 5 + 7 * k), 20 + 3 * k)).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rx) {
                match outcome(rx) {
                    (got, Ok(f)) => assert_eq!((got, f), (reference(p, *n), Finish::Length), "budget {budget}"),
                    (_, Err(e)) => assert!(p.len() + n + 1 > budget && e.contains("fewer with nothing else running"), "budget {budget}: {e}"),
                }
            }
            assert!(s.stats.preempted > 0, "budget {budget}: the rooms ran out");
            assert!(s.be.held.iter().all(|&h| h == 0) && s.be.rooms.iter().all(Vec::is_empty));
        }
        // a running sequence's start shared: within its prompt, though it has written the tokens the other's prompt goes on with
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.exact) = (true, true);
        let mut s = Sched::new(f, 2);
        let p1 = prompt(1, 48);
        let r1 = reference(&p1, 40);
        let (rx1, _) = add(&mut s, p1.clone(), 40);
        for _ in 0..30 {
            s.tick().unwrap();
        }
        let p2: Vec<u32> = [&p1[..], &r1[..20], &prompt(2, 10)[..]].concat();
        let (rx2, _) = add(&mut s, p2.clone(), 8);
        run(&mut s);
        assert_eq!(collect(&rx1), (r1, Finish::Length));
        assert_eq!(collect(&rx2), (reference(&p2, 8), Finish::Length));
        assert!(s.be.shared.iter().all(|x| x.3 <= 48) && s.be.adopted.iter().all(|x| x.1 <= 48), "{:?} {:?}", s.be.shared, s.be.adopted);
    }

    /// #1075: a step whose every reply is the reply alone without exact replies (prompts one a pass, GLYD_ENGINE_BATCH_PREFILL=0: `ModelStep::replays`) runs a
    /// sequence sent back as it first ran, its prompt as a prompt and each token it wrote a step (the fake refuses a prompt pass past the request's prompt): sent back
    /// for room, and sent back for the KV cache made smaller while another program wants the memory, one swapped to the host before it too. Before, what it wrote
    /// ran again in its prompt pass, whose kernels can round a model's sums otherwise, and a random Qwen3.5-layout model's reply parted from the reply alone.
    #[test]
    fn prompts_one_a_pass_run_a_sequence_sent_back_as_it_first_ran() {
        for (slots, budget) in [(4, 160), (8, 96)] {
            let mut f = SlotFake::new(slots, 512, 16);
            (f.budget, f.replays) = (Some(budget), true);
            let mut s = Sched::new(f, slots);
            let reqs: Vec<(Vec<u32>, usize)> = (0..10).map(|k| (prompt(k as u32 + 7, 5 + 7 * k), 20 + 3 * k)).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rx) {
                match outcome(rx) {
                    (got, Ok(f)) => assert_eq!((got, f), (reference(p, *n), Finish::Length), "budget {budget}"),
                    (_, Err(e)) => assert!(p.len() + n + 1 > budget && e.contains("fewer with nothing else running"), "budget {budget}: {e}"),
                }
            }
            assert!(s.stats.preempted > 0 && s.stats.swapped == 0, "budget {budget}: sequences ran again from their tokens");
        }
        // the cache made a quarter of its size while four run, one of them swapped to the host before: all four run again from their tokens, each reply its own
        let mut f = SlotFake::new(4, 512, 16);
        (f.budget, f.cache_full, f.host_room, f.replays) = (Some(2048), Some(2048), 1 << 20, true);
        let mut s = Sched::new(f, 4);
        s.set_swapping(SwapMode::Always);
        let prompts: Vec<Vec<u32>> = (0..4).map(|k| prompt(k + 80, 20)).collect();
        let rxs: Vec<_> = prompts.iter().map(|p| add(&mut s, p.clone(), 30).0).collect();
        for _ in 0..14 {
            s.tick().unwrap();
        }
        assert!(s.active.len() == 4 && s.active.iter().all(|q| q.tokens.len() > q.prompt), "four decoding");
        s.preempt(0, true, Sent::Room).unwrap();
        assert_eq!((s.stats.swapped, s.waiting.iter().filter(|q| q.swapped.is_some()).count()), (1, 1), "one swapped to the host");
        s.resize_cache(0.25);
        assert_eq!((s.be.resizes.clone(), s.stats.preempted), (vec![0.25], 4));
        assert!(s.waiting.iter().all(|q| q.swapped.is_none() && q.tokens.len() == q.prompt && !q.replay.is_empty()), "each reads what it wrote a step each");
        run(&mut s);
        for (p, rx) in prompts.iter().zip(&rxs) {
            assert_eq!(collect(rx), (reference(p, 30), Finish::Length), "no gap and no repeat");
        }
    }

    /// What a request found of its prompt is told to it (`Submit::cached`, for its usage): nothing the first time, the kept tokens on the next turn; and on pages, the full
    /// pages an earlier prompt left.
    #[test]
    fn a_request_is_told_the_prompt_tokens_it_found() {
        let told = |s: &mut dyn FnMut(Submit), prompt: &[u32]| -> (Receiver<Ev>, Arc<AtomicU32>) {
            let (tx, rx) = channel();
            let cached = Arc::new(AtomicU32::new(0));
            s(Submit {
                prompt: prompt.to_vec(),
                reply: reply(8),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: cached.clone(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            (rx, cached)
        };
        // a slot step that keeps
        let mut s = keeping(2);
        let p1 = prompt(1, 40);
        let (rx, c1) = told(&mut |x| s.submit(x), &p1);
        run(&mut s);
        let r1 = collect(&rx).0;
        let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
        let (rx, c2) = told(&mut |x| s.submit(x), &p2);
        run(&mut s);
        assert_eq!(collect(&rx).0, reference(&p2, 8));
        assert_eq!((c1.load(Relaxed), c2.load(Relaxed)), (0, 47));
        // pages: what an earlier prompt left is found a full page at a time
        let mut s = Sched::new(Fake::new(64, 32), 2);
        let (rx, c1) = told(&mut |x| s.submit(x), &p1);
        run(&mut s);
        collect(&rx);
        let (rx, c2) = told(&mut |x| s.submit(x), &p2);
        run(&mut s);
        assert_eq!(collect(&rx).0, reference(&p2, 8));
        // (the first left 47 tokens in the cache, the prompt and the reply but its last: 2 full pages, and 15 tokens of a third, which is not kept)
        assert_eq!((c1.load(Relaxed), c2.load(Relaxed)), (0, 2 * PAGE as u32));
    }

    /// A sequence that runs again what the step's full-attention layers hold of its start, for a window a sliding layer lost (`ModelStep::window_lost`), is counted once, as
    /// it is let in and not while it waits for room; /stats tells the count where the server tells what is found in the cache, and says null elsewhere.
    #[test]
    fn a_start_run_again_for_a_window_lost_is_counted_as_it_is_let_in() {
        let rt = Context::new();
        rt.tell_cached.store(true, Relaxed);
        let mut f = SlotFake::new(2, 512, 16);
        (f.budget, f.lost) = (Some(160), 32);
        let mut s = Sched::new(f, 2).in_context(rt.clone());
        let (a, b) = (prompt(1, 100), prompt(2, 100));
        let (ra, rb) = (add(&mut s, a.clone(), 20).0, add(&mut s, b.clone(), 20).0);
        for _ in 0..10 {
            s.tick().unwrap();
        }
        assert_eq!((s.active.len(), s.waiting.len(), s.stats.window_lost, s.stats.window_lost_tokens), (1, 1, 1, 32));
        run(&mut s);
        assert_eq!((collect(&ra).0, collect(&rb).0, s.stats.preempted), (reference(&a, 20), reference(&b, 20), 0));
        s.be.lost = 0;
        turn(&mut s, &prompt(3, 40), 4);
        assert_eq!((s.stats.window_lost, s.stats.window_lost_tokens), (2, 64));
        assert!(stats_json_of(&rt).contains(r#""prefix_window_lost":2,"prefix_window_lost_tokens":64"#), "{}", stats_json_of(&rt));
        rt.tell_cached.store(false, Relaxed);
        assert!(stats_json_of(&rt).contains(r#""prefix_window_lost":null,"prefix_window_lost_tokens":null"#), "{}", stats_json_of(&rt));
    }

    /// R4c: a prompt that begins as another conversation's does finds that start's full blocks by name and runs the rest, in a slot of its own; the other conversation
    /// stays whole for its own next turn. Every reply is the one the whole prompt gives from its first token.
    #[test]
    fn a_prompt_shares_the_start_of_another_conversation() {
        let mut s = keeping(3);
        let system = prompt(1, 60);
        let pa: Vec<u32> = [&system[..], &prompt(2, 100)[..]].concat();
        let ra = turn(&mut s, &pa, 8);
        assert_eq!((ra.clone(), s.kept()), (reference(&pa, 8), 1));
        // another conversation with the same system prompt: 60 tokens of the 167 kept, so the kept one is not cut down for it; its 3 full blocks are found by name
        let pb: Vec<u32> = [&system[..], &prompt(3, 30)[..]].concat();
        assert_eq!(turn(&mut s, &pb, 8), reference(&pb, 8));
        assert_eq!((s.be.adopted.clone(), s.be.resumed.len(), s.stats.hit, s.kept()), (vec![(0, 0), (1, 48)], 0, 48, 2));
        assert_eq!(s.be.begun, vec![pa[0]], "the second did not begin at its first token");
        // the first conversation's next turn goes on from all it left
        let a2: Vec<u32> = [&pa[..], &ra[..], &prompt(4, 9)[..]].concat();
        assert_eq!(turn(&mut s, &a2, 8), reference(&a2, 8));
        assert_eq!((s.be.resumed.clone(), s.stats.hit), (vec![(0, 167, 167)], 48 + 167));
        // a third conversation: the longest start that is held (90 tokens of the first, which holds 191 now; 60 of the second)
        let pc: Vec<u32> = [&a2[..90], &prompt(5, 40)[..]].concat();
        assert_eq!(turn(&mut s, &pc, 8), reference(&pc, 8));
        assert_eq!(s.be.adopted[2], (2, 80));
        // another scope shares nothing
        let (tx, rx) = channel();
        s.submit(Submit {
            prompt: pb.clone(),
            reply: reply(8),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 5,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        run(&mut s);
        assert_eq!((collect(&rx).0, s.be.adopted.last().map(|x| x.1), s.be.shared.len()), (reference(&pb, 8), Some(0), 0));
    }

    /// #241: a request with a cache marker is told the prompt tokens it left findable by name that it did not find (Anthropic's cache creation); the next with the same
    /// start finds those and is told the rest it left; a request with no marker is told none.
    #[test]
    fn a_request_with_a_cache_marker_is_told_what_it_left_findable() {
        let mut s = keeping(3);
        let go = |s: &mut Sched<SlotFake>, p: &[u32], pin: u32| -> (u32, u32) {
            let (tx, rx) = channel();
            let (cached, created) = (Arc::new(AtomicU32::new(0)), Arc::new(AtomicU32::new(0)));
            s.submit(Submit {
                prompt: p.to_vec(),
                reply: reply(8),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: cached.clone(),
                created: created.clone(),
                scope: 0,
                pin,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(s);
            collect(&rx);
            (cached.load(Relaxed), created.load(Relaxed))
        };
        let system = prompt(1, 64);
        // (94 tokens: the 93 before its last, 5 full blocks)
        let pa: Vec<u32> = [&system[..], &prompt(2, 30)[..]].concat();
        assert_eq!(go(&mut s, &pa, 300), (0, 80));
        let pb: Vec<u32> = [&system[..], &prompt(3, 30)[..]].concat();
        assert_eq!(go(&mut s, &pb, 300), (64, 16));
        let pc: Vec<u32> = [&system[..], &prompt(4, 30)[..]].concat();
        assert_eq!(go(&mut s, &pc, 0).1, 0);
    }

    /// #142: the cache's events where the context keeps them: a request's full blocks stored as they are named, with their tokens and their names (the chain of its
    /// scope's), each sequence's first stored block with no parent; a step's removed blocks first in its batch. Where the context does not keep them, nothing is kept.
    #[test]
    fn the_cache_tells_its_stored_and_removed_blocks() {
        use crate::kv_events::Event;
        let mut f = SlotFake::new(2, 512, 16);
        f.keeps = true;
        let rt = Context::with_kv_events();
        let mut s = Sched::new(f, 2).in_context(rt.clone());
        let p = prompt(1, 40);
        let r = turn(&mut s, &p, 8);
        let log = rt.kv_events.as_ref().unwrap();
        let (batches, gap, _) = log.since(1, std::time::Duration::ZERO);
        let stored: Vec<(Vec<u128>, Option<u128>, Vec<u32>)> = batches
            .iter()
            .flat_map(|b| b.events.iter())
            .filter_map(|e| match e {
                Event::Stored { blocks, parent, tokens, .. } => Some((blocks.clone(), *parent, tokens.clone())),
                _ => None,
            })
            .collect();
        let tokens: Vec<u32> = stored.iter().flat_map(|x| x.2.iter().copied()).collect();
        let names: Vec<u128> = stored.iter().flat_map(|x| x.0.iter().copied()).collect();
        // (the prompt and its reply but the last token: 47 tokens, 2 full blocks)
        let seq: Vec<u32> = [&p[..], &r[..r.len() - 1]].concat();
        assert_eq!((gap, tokens.len(), &tokens[..]), (false, 2 * PAGE, &seq[..2 * PAGE]));
        assert_eq!(names, crate::kv::block_names(crate::kv::block_root(0), &tokens, &[]));
        assert_eq!(stored[0].1, None, "a sequence's first block has no parent");
        assert!(stored.windows(2).all(|w| w[1].1 == w[0].0.last().copied()), "each later stored run's parent is the block before it");
        // a step's removed blocks: first in its batch
        let before = log.since(0, std::time::Duration::ZERO).2;
        s.be.removed = vec![9, 7];
        turn(&mut s, &prompt(2, 40), 8);
        let (batches, _, _) = log.since(before, std::time::Duration::ZERO);
        let with = batches.iter().find(|b| b.events.iter().any(|e| matches!(e, Event::Removed { .. }))).expect("a batch with the removed blocks");
        assert_eq!(with.events[0], Event::Removed { blocks: vec![9, 7], medium: crate::kv_events::Medium::Gpu });
        // a context that does not keep them: nothing kept
        let mut f = SlotFake::new(2, 512, 16);
        f.keeps = true;
        let mut s = Sched::new(f, 2).in_context(Context::new());
        turn(&mut s, &p, 8);
        assert!(s.kv_out.is_empty() && s.rt.kv_events.is_none());
    }

    /// #142: a recurrent model that keeps its states at boundaries (every 32 tokens here, prompts in chunks of 64) has a start another conversation ran found by name to
    /// the newest boundary within it, where the other's mark is past what the two share; no prompt piece runs across a boundary (the step's own check); the other
    /// conversation still goes on from all it left at its next turn. Every reply is the one the whole prompt gives from its first token.
    #[test]
    fn a_recurrent_model_finds_a_start_at_its_newest_kept_boundary() {
        for ahead in [false, true] {
            recurrent_starts(ahead);
        }
    }

    /// `a_recurrent_model_finds_a_start_at_its_newest_kept_boundary`, with steps launched before the one before lands (`ahead`): the states at a boundary and at a prompt's
    /// end are copied as the next step is launched, and are the same states.
    fn recurrent_starts(ahead: bool) {
        let mut f = SlotFake::new(3, 512, 64);
        (f.keeps, f.whole_only, f.marking, f.snap_every) = (true, true, true, 32);
        (f.one_step, f.batch, f.overlap) = (ahead, 3, ahead);
        let mut s = Sched::new(f, 3).overlapping(ahead);
        let system = prompt(1, 70);
        let pa: Vec<u32> = [&system[..], &prompt(2, 100)[..]].concat();
        let ra = turn(&mut s, &pa, 8);
        assert_eq!(ra, reference(&pa, 8));
        // 70 tokens in common, the other's mark at its prompt's end (170): the boundary at 64, by name
        let pb: Vec<u32> = [&system[..], &prompt(3, 30)[..]].concat();
        assert_eq!(turn(&mut s, &pb, 8), reference(&pb, 8));
        assert_eq!((s.be.adopted.last(), s.stats.hit), (Some(&(1, 64)), 64));
        // the first conversation's next turn: from all it left, in its own slot
        let a2: Vec<u32> = [&pa[..], &ra[..], &prompt(4, 9)[..]].concat();
        assert_eq!(turn(&mut s, &a2, 8), reference(&a2, 8));
        assert_eq!(s.be.resumed.last().map(|r| r.2), Some(pa.len() + ra.len() - 1));
        // a start shorter than a boundary: nothing found
        let pc: Vec<u32> = [&system[..20], &prompt(5, 10)[..]].concat();
        assert_eq!(turn(&mut s, &pc, 8), reference(&pc, 8));
        assert_eq!(s.be.adopted.last().map(|a| a.1), Some(0));
        assert_eq!(s.be.ahead > 0, ahead, "steps launched ahead");
    }

    /// An agent's long work on one question passes more boundaries than a recurrent model has copies for; the next question, whose prompt leaves out what the model
    /// thought on the way and so begins as the last one did and no further, goes on from that one's end all the same, with the reply its whole prompt gives. A
    /// tool's answer and a short prompt are no such places.
    #[test]
    fn a_recurrent_model_goes_on_from_the_end_of_the_last_question() {
        for (ahead, question) in [(false, true), (true, true), (false, false)] {
            let mut f = SlotFake::new(2, 1024, 64);
            (f.keeps, f.whole_only, f.marking, f.snap_every, f.snap_most) = (true, true, true, 32, 2);
            (f.one_step, f.batch, f.overlap) = (ahead, 2, ahead);
            let mut s = Sched::new(f, 2).overlapping(ahead);
            let ask = |s: &mut Sched<SlotFake>, p: &[u32], question: bool| {
                let rx = add_reply(s, p.to_vec(), Reply { params: Params { question, ..Params::default() }, ..reply(8) });
                run(s);
                let got = collect(&rx).0;
                assert_eq!(got, reference(p, 8));
                got
            };
            // the question, and three rounds of the work on it, each prompt all that was said before and a tool's answer
            let q = prompt(1, 90);
            let mut p = q.clone();
            for k in 0..4 {
                let r = ask(&mut s, &p, question && k == 0);
                p.extend(r);
                p.extend(prompt(10 + k, 100));
            }
            assert_eq!(s.be.questions, if question { vec![80] } else { Vec::new() });
            // the next question: the last one's words but the reply's opening, the answer without the thinking
            let next = [&q[..86], &prompt(20, 60)[..]].concat();
            ask(&mut s, &next, question);
            assert_eq!(s.be.adopted.last().map(|a| a.1), Some(if question { 80 } else { 0 }), "ahead {ahead}");
        }
        assert_eq!([question_end(90, 32), question_end(32, 32), question_end(33, 32), question_end(90, 0)], [80, 0, 16, 0]);
    }

    /// A request that comes while another with the same start still runs finds what that one has run; and where the only slot holds a kept conversation whose start it
    /// shares, the slot is emptied for it and the start is found still: blocks are found by their names, not by who holds them.
    #[test]
    fn a_start_is_found_while_its_sequence_runs_and_after_its_slot_was_taken() {
        let mut s = keeping(2);
        let system = prompt(1, 100);
        let pa: Vec<u32> = [&system[..], &prompt(2, 20)[..]].concat();
        let (rx_a, _) = add(&mut s, pa.clone(), 60);
        // (the first's prompt runs, and some of its reply)
        for _ in 0..12 {
            s.tick().unwrap();
        }
        let pb: Vec<u32> = [&system[..], &prompt(3, 20)[..]].concat();
        let (rx_b, _) = add(&mut s, pb.clone(), 8);
        run(&mut s);
        assert_eq!((collect(&rx_a).0, collect(&rx_b).0), (reference(&pa, 60), reference(&pb, 8)));
        assert_eq!(s.be.adopted, vec![(0, 0), (1, 96)]);
        // one slot, and a kept conversation in it: a prompt that shares its start (too little of it to be its next turn) has the slot, emptied, and the start by name
        let mut s = keeping(1);
        let long: Vec<u32> = [&system[..], &prompt(4, 150)[..]].concat();
        let rl = turn(&mut s, &long, 8);
        assert_eq!(turn(&mut s, &pb, 8), reference(&pb, 8));
        assert_eq!((s.be.resumed.len(), s.be.adopted.last(), s.be.emptied, s.be.begun.len()), (0, Some(&(0, 96)), 1, 1));
        // and the conversation whose slot was taken finds its own full blocks, all 16 of them, at its next turn
        let next: Vec<u32> = [&long[..], &rl[..], &prompt(5, 6)[..]].concat();
        assert_eq!(turn(&mut s, &next, 8), reference(&next, 8));
        assert_eq!((s.be.adopted.last(), s.be.begun.len()), (Some(&(0, 256)), 1));
    }

    /// Requests that begin alike and come together: the first runs the start, the others wait while at least a chunk of it is left to run and share what is run by
    /// then, each running only the rest, where the step shares starts of any length; a request with another start is not kept waiting by them. A recurrent model, which shares at a mark alone, holds nothing back.
    #[test]
    fn requests_that_begin_alike_wait_for_the_first_to_run_the_start() {
        let system = prompt(1, 200);
        let ps: Vec<Vec<u32>> = (0..3).map(|k| [&system[..], &prompt(10 + k, 20)[..]].concat()).collect();
        let other = prompt(50, 60);
        let mut s = keeping(4);
        let rx: Vec<_> = ps.iter().chain([&other]).map(|p| add(&mut s, p.clone(), 8).0).collect();
        // (one round: the first of the three and the other prompt are in; the two that begin as the first wait)
        s.tick().unwrap();
        assert_eq!((s.active.len(), s.waiting.len()), (2, 2));
        run(&mut s);
        for (p, r) in ps.iter().chain([&other]).zip(&rx) {
            assert_eq!(collect(r), (reference(p, 8), Finish::Length));
        }
        // the start was run once but for its end: the two were let in when less than a chunk (32 tokens) of it was left to run, and shared the 176 tokens run by then
        assert_eq!(s.be.adopted.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 0, 176, 176]);
        assert_eq!((s.be.begun.len(), s.stats.hit), (2, 2 * 176));
        // a recurrent model: all three begin at their first token, at once
        let mut s = keeping(4);
        (s.be.whole_only, s.be.marking) = (true, true);
        let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 8).0).collect();
        s.tick().unwrap();
        assert_eq!((s.active.len(), s.waiting.len()), (3, 0));
        run(&mut s);
        for (p, r) in ps.iter().zip(&rx) {
            assert_eq!(collect(r), (reference(p, 8), Finish::Length));
        }
        assert_eq!(s.be.begun.len(), 3);
    }

    /// A recurrent model shares a start only at a mark (its states as they were at a prompt's end): a request that begins with a running sequence's whole prompt goes
    /// on from there; one that leaves it before its end shares nothing.
    #[test]
    fn a_recurrent_model_shares_a_start_at_a_mark_only() {
        let mut s = keeping(3);
        (s.be.whole_only, s.be.marking) = (true, true);
        let pa = prompt(1, 70);
        let (rx_a, _) = add(&mut s, pa.clone(), 60);
        for _ in 0..12 {
            s.tick().unwrap();
        }
        // the same prompt and more, while the first is still writing its reply: from the first's prompt's end
        let pb: Vec<u32> = [&pa[..], &prompt(2, 20)[..]].concat();
        let (rx_b, _) = add(&mut s, pb.clone(), 8);
        // a prompt that shares 40 tokens: before the mark, nothing
        let pc: Vec<u32> = [&pa[..40], &prompt(3, 20)[..]].concat();
        let (rx_c, _) = add(&mut s, pc.clone(), 8);
        run(&mut s);
        assert_eq!((collect(&rx_a).0, collect(&rx_b).0, collect(&rx_c).0), (reference(&pa, 60), reference(&pb, 8), reference(&pc, 8)));
        // (the third shares 40 tokens with both the others; either way it is before their mark)
        assert_eq!(s.be.shared, vec![(0, 1, 70, 70), (1, 2, 40, 0)]);
        assert_eq!(s.stats.hit, 70);
    }

    /// A request that begins as a kept sequence does, with most of it, where the sequence cannot be gone on with from there (here a recurrent model with no mark): the
    /// kept sequence stays as it is while a slot is free, and its own next turn still goes on in it; when no slot is free it is the one that gives its slot, before
    /// another conversation's.
    #[test]
    fn a_kept_sequence_that_cannot_be_cut_stays_while_a_slot_is_free() {
        fn ask(s: &mut Sched<SlotFake>, p: &[u32]) -> Vec<u32> {
            let (rx, _) = add(s, p.to_vec(), 8);
            run(s);
            let (out, end) = collect(&rx);
            assert_eq!((&out, end), (&reference(p, 8), Finish::Length));
            out
        }
        let (pa, pb) = (prompt(1, 60), prompt(2, 60));
        let mut s = keeping(3);
        s.be.whole_only = true;
        let ra = ask(&mut s, &pa);
        ask(&mut s, &pb);
        // 50 of the first's 67 tokens and others: refused, a free slot taken, both conversations kept still
        let edit: Vec<u32> = [&pa[..50], &prompt(3, 20)[..]].concat();
        ask(&mut s, &edit);
        assert_eq!((s.be.resumed.clone(), s.be.emptied, s.kept()), (vec![(0, 50, 0)], 0, 3));
        // the first conversation's next turn goes on in its slot, whole
        let next: Vec<u32> = [&pa[..], &ra[..], &prompt(4, 5)[..]].concat();
        ask(&mut s, &next);
        assert_eq!(s.be.resumed.last(), Some(&(0, 67, 67)));
        // no slot free now: a request that begins as the second does and cannot go on in it has that one's slot, not the oldest's
        let edit: Vec<u32> = [&pb[..50], &prompt(5, 20)[..]].concat();
        ask(&mut s, &edit);
        assert_eq!((s.be.resumed.last(), s.be.emptied, s.kept()), (Some(&(1, 50, 0)), 1, 3));
        assert!(s.kept.iter().any(|k| k.slot == 1 && k.tokens[..50] == pb[..50] && k.tokens[50] != pb[50]), "the slot of the sequence that refused, taken");
    }

    /// A request of `n` tokens after `prompt` with its `images`, run to its end: its tokens, and the prompt tokens it found in the cache.
    pub(crate) fn ask_seeing<B: ModelStep>(s: &mut Sched<B>, prompt: &[u32], n: usize, images: Vec<Arc<crate::vision::Image>>) -> (Vec<u32>, u32) {
        let (tx, rx) = channel();
        let cached = Arc::new(AtomicU32::new(0));
        s.submit(Submit {
            prompt: prompt.to_vec(),
            reply: reply(n),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images,
        });
        run(s);
        (collect(&rx).0, cached.load(Relaxed))
    }

    /// A request of `n` tokens after `prompt` in the scope `scope`, run to its end: its tokens, and the prompt tokens it found in the cache.
    fn ask_in<B: ModelStep>(s: &mut Sched<B>, prompt: &[u32], n: usize, scope: u64) -> (Vec<u32>, u32) {
        let (tx, rx) = channel();
        let cached = Arc::new(AtomicU32::new(0));
        s.submit(Submit {
            prompt: prompt.to_vec(),
            reply: reply(n),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            scope,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        run(s);
        (collect(&rx).0, cached.load(Relaxed))
    }

    /// #569: a conversation whose pages the GPU's cache gave to another request has its blocks kept in the host tier, and its next turn has them copied back where that
    /// costs less than running them again: it goes on with the same tokens as the turn whose pages never left (they come back bit for bit) and runs only the tokens after
    /// them. A request of another scope finds none of them. The cache's events say the blocks are on the host (`medium` "cpu").
    /// #594: a conversation's blocks saved (held on the GPU: copied to the host tier for it, and left on the GPU), put in another scheduler's host tier (a
    /// restart), and the conversation goes on from them: the same tokens as one that never stopped, its start copied back and not run again. Another form
    /// is refused; a scheduler with the tier off saves and restores nothing.
    #[test]
    fn a_conversation_saved_and_restored_goes_on_as_one_never_stopped() {
        let p = prompt(1, 64);
        let mut s = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        let (r, _) = ask_in(&mut s, &p, 20, 0);
        assert_eq!(r, reference(&p, 20));
        let conv: Vec<u32> = [&p[..], &r[..]].concat();
        let (form, blocks) = s.kv_save(&conv, 0).unwrap();
        let names = crate::kv::block_names(crate::kv::block_root(0), &conv, &[]);
        assert_eq!(
            (form.as_str(), blocks.iter().map(|b| b.0).collect::<Vec<_>>()),
            ("bytes-64", names.clone()),
            "the prompt's four blocks and the reply's first"
        );
        assert_eq!(s.pager.cached_by_names(&names), 5, "still held on the GPU");
        // (another scope's names find nothing to save)
        assert!(s.kv_save(&conv, 9).unwrap().1.is_empty());
        let mut t = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        assert_eq!(t.kv_restore(&form, blocks.clone()).unwrap(), 5);
        let next: Vec<u32> = [&p[..], &r[..], &prompt(3, 10)[..]].concat();
        (t.stats.pass_tokens, t.stats.pass_ns) = (1000, 1_000_000_000);
        let ran = t.be.prefilled.load(Relaxed);
        assert_eq!(ask_in(&mut t, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
        assert_eq!((t.be.prefilled.load(Relaxed) - ran, t.store.stats.returned), (next.len() - 5 * PAGE, 5));
        assert!(t.kv_restore("bytes-1", blocks.clone()).unwrap_err().1.contains("another engine's form"));
        // a file with one block this engine cannot read: refused whole (400), nothing of it kept
        let mut u = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        let mut bad = blocks.clone();
        bad[3].1.bytes.pop();
        let refused = u.kv_restore(&form, bad).unwrap_err();
        assert!(refused.0 == 400 && refused.1.contains("block 3"), "{refused:?}");
        assert_eq!(u.store.blocks(), 0);
        let mut off = Sched::new(Fake::new(64, 32), 1);
        assert!(off.kv_save(&conv, 0).is_err() && off.kv_restore(&form, blocks).is_err());
    }

    /// #202: a prompt another engine read goes on here as one read here: room kept, the blocks put in it, the sequence let in on them (the same tokens; only what
    /// is after the last whole block run; none of it counted as cached), and the room closed. On shared pages and on a slot step.
    #[test]
    fn a_prompt_read_by_another_engine_goes_on_as_one_read_here() {
        fn go<A: ModelStep, B: ModelStep>(mut reads: Sched<A>, mut writes: Sched<B>) {
            let p = prompt(1, 70);
            ask_in(&mut reads, &p[..64], 1, 5);
            let space = writes.kv_reserve(&p, 5, 1, (0, 0)).unwrap().unwrap();
            assert_eq!((space.from, space.upto, writes.store.reserved()), (0, 4, space.bytes));
            assert!(space.bytes > 0 && writes.rooms_open());
            // (as they are sent: from a block on, so many at once)
            let (form, mut blocks) = reads.kv_read(&p[..64], 5, 0, 3).unwrap();
            assert_eq!(blocks.len(), 3);
            blocks.extend(reads.kv_read(&p[..64], 5, 3, 32).unwrap().1);
            assert_eq!((form.as_str(), blocks.len()), (space.form.as_str(), 4));
            assert!(reads.kv_read(&p[..64], 6, 0, 32).unwrap().1.is_empty(), "another scope's names find nothing");
            writes.kv_fill(space.room, &form, blocks).unwrap();
            assert_eq!((writes.store.reserved(), writes.store.blocks()), (0, 4));
            let (tx, rx) = channel();
            let cached = Arc::new(AtomicU32::new(9));
            let sub = Submit {
                prompt: p.clone(),
                reply: reply(8),
                out: tx,
                abort: Default::default(),
                resumed: Default::default(),
                cached: cached.clone(),
                created: Default::default(),
                scope: 5,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            };
            writes.kv_handed(space.room, sub);
            assert!(writes.rooms_open(), "its sequence waits still");
            // (prompts priced at next to nothing: the copy is made all the same, for it was asked for)
            (writes.stats.pass_tokens, writes.stats.pass_ns) = (1_000_000_000, 1);
            run(&mut writes);
            assert_eq!((collect(&rx).0, cached.load(Relaxed)), (reference(&p, 8), 0));
            assert_eq!((writes.store.stats.returned, writes.rooms_open(), writes.store.reserved()), (4, false, 0));
            // (and it is found by the next request of its scope as any prompt read here, by no other's)
            assert!(writes.kv_reserve(&p, 5, 1, (0, 0)).unwrap().is_none());
            let other = writes.kv_reserve(&p, 6, 1, (0, 0)).unwrap().unwrap();
            assert_eq!(other.from, 0);
            writes.kv_release(other.room);
        }
        let pages = || Sched::new(Fake::new(64, 32), 1).in_context(Context::new()).host_tier(1 << 20);
        go(pages(), pages());
        let slots = || {
            let mut f = SlotFake::new(3, 512, 16);
            (f.keeps, f.name_cap) = (true, Some(64));
            Sched::new(f, 3).in_context(Context::new()).host_tier(1 << 20)
        };
        go(slots(), slots());
    }

    /// A request of the key `key` for `n` tokens after `p`, not sent yet, and its events.
    fn asked(p: &[u32], n: usize, key: u64) -> (Submit, Receiver<Ev>) {
        let (out, rx) = channel();
        let sub = Submit {
            prompt: p.to_vec(),
            reply: reply(n),
            out,
            abort: Default::default(),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key,
            images: Vec::new(),
        };
        (sub, rx)
    }

    /// #202: a prompt another engine read is charged to its key where its answer is written, once and whole: as it is let in, as one read here is (on shared pages
    /// and on a slot step); and where its request ends before that, or its room is given back, as the room closes. The reading side counts it to no key.
    #[test]
    fn a_prompt_another_engine_read_is_charged_once_to_its_key() {
        fn go<B: ModelStep>(make: impl Fn(Arc<Context>) -> Sched<B>) {
            let engine = || {
                let rt = Context::new();
                let keys = crate::ops::KeyPolicy { keys: vec![(1, crate::ops::KeyRule::new("a"))], other: crate::ops::KeyRule::new("other") };
                rt.admission.set(crate::ops::Admission { keys: Some(keys), ..Default::default() }).unwrap();
                make(rt)
            };
            let charged = |s: &Sched<B>| -> u64 {
                let life = crate::ops::Life::default();
                let text = crate::ops::render_of(&s.rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
                let of = |l: &str| l.starts_with("glyd_key_tokens_total{").then(|| l.rsplit(' ').next().unwrap().parse::<f64>().unwrap() as u64);
                text.lines().filter_map(of).sum()
            };
            let p = prompt(1, 70);
            let mut reads = engine();
            let (sub, rx) = asked(&p[..64], 1, FOR_ANOTHER);
            reads.submit(sub);
            run(&mut reads);
            assert_eq!((collect(&rx).0.len(), charged(&reads)), (1, 0));
            let (form, blocks) = reads.kv_read(&p[..64], 0, 0, 32).unwrap();
            assert_eq!(blocks.len(), 4);
            // one engine's charge for the request, and for the same one again
            let mut one = engine();
            let whole = |s: &mut Sched<B>| {
                let (sub, rx) = asked(&p, 8, 1);
                s.submit(sub);
                run(s);
                assert_eq!(collect(&rx).0, reference(&p, 8));
            };
            whole(&mut one);
            let first = charged(&one);
            assert!(first >= 70, "{first}");
            whole(&mut one);
            let second = charged(&one) - first;
            assert!(second < first);
            // handed over and let in
            let mut s = engine();
            let space = s.kv_reserve(&p, 0, 1, (0, 1)).unwrap().unwrap();
            s.kv_fill(space.room, &form, blocks.clone()).unwrap();
            assert_eq!(charged(&s), 0, "not before it is let in");
            let (sub, rx) = asked(&p, 8, 1);
            s.kv_handed(space.room, sub);
            run(&mut s);
            assert_eq!((collect(&rx).0, charged(&s), s.rooms_open()), (reference(&p, 8), first, false));
            whole(&mut s);
            assert_eq!(charged(&s), first + second);
            // the blocks came and the request ended before it was let in, or the room was given back: what was read for it is charged
            for ended in [true, false] {
                let mut s = engine();
                let space = s.kv_reserve(&p, 0, 1, (0, 1)).unwrap().unwrap();
                s.kv_fill(space.room, &form, blocks.clone()).unwrap();
                if ended {
                    let (sub, _rx) = asked(&p, 8, 1);
                    sub.abort.store(true, Relaxed);
                    s.kv_handed(space.room, sub);
                    run(&mut s);
                } else {
                    s.kv_release(space.room);
                }
                assert_eq!((charged(&s), s.rooms_open()), (64, false));
            }
            // no block came: the prompt is read here, and charged as any
            let mut s = engine();
            let space = s.kv_reserve(&p, 0, 1, (0, 1)).unwrap().unwrap();
            s.kv_release(space.room);
            assert_eq!(charged(&s), 0);
            whole(&mut s);
            assert_eq!(charged(&s), first);
        }
        go(|rt| Sched::new(Fake::new(64, 32), 1).in_context(rt).host_tier(1 << 20));
        go(|rt| {
            let mut f = SlotFake::new(3, 512, 16);
            (f.keeps, f.name_cap) = (true, Some(64));
            Sched::new(f, 3).in_context(rt).host_tier(1 << 20)
        });
    }

    /// #202: each way a room ends leaves nothing kept: blocks that are not the prompt's, of another form, damaged or too large are refused and none enters the tier; a
    /// sequence that ends before it is let in closes its room; no room is no room, and says so; a room given back twice is given back once.
    #[test]
    fn a_room_that_is_not_filled_is_given_back() {
        let p = prompt(1, 70);
        let mut reads = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        ask_in(&mut reads, &p[..64], 1, 0);
        let (form, blocks) = reads.kv_read(&p[..64], 0, 0, 32).unwrap();
        let mut s = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        let mut cut = blocks.clone();
        cut.pop();
        let mut short = blocks.clone();
        short[2].1.bytes.pop();
        let mut large = blocks.clone();
        large[2].1.bytes = vec![0; 4096];
        let mut turned = blocks.clone();
        turned.swap(0, 1);
        for (form, blocks) in [("bytes-1", blocks.clone()), (form.as_str(), cut), (form.as_str(), short), (form.as_str(), large), (form.as_str(), turned)] {
            let space = s.kv_reserve(&p, 0, 1, (0, 0)).unwrap().unwrap();
            assert!(s.kv_fill(space.room, form, blocks).is_err());
            assert_eq!((s.store.blocks(), s.store.reserved()), (0, space.bytes));
            s.kv_release(space.room);
            s.kv_release(space.room);
            assert_eq!((s.store.reserved(), s.rooms_open()), (0, false));
            assert!(s.kv_fill(space.room, "", Vec::new()).is_err(), "a room given back takes nothing");
        }
        // stopped before it is let in: its room closes, its blocks stay as any others, free to go
        let space = s.kv_reserve(&p, 0, 1, (0, 0)).unwrap().unwrap();
        s.kv_fill(space.room, &form, blocks.clone()).unwrap();
        let (sub, rx) = asked(&p, 8, 0);
        sub.abort.store(true, Relaxed);
        s.kv_handed(space.room, sub);
        run(&mut s);
        assert_eq!((collect(&rx).1, s.rooms_open(), s.store.blocks()), (Finish::Stopped, false, 4));
        s.store.set_named_limit(0);
        assert_eq!(s.store.blocks(), 0, "none is held once the room is closed");
        // no room: a tier of two blocks for a prompt of four; and one whose blocks two rooms share keeps them until both are closed
        let mut small = Sched::new(Fake::new(64, 32), 1).host_tier(2 * 4 * PAGE as u64);
        assert!(small.kv_reserve(&p, 0, 1, (0, 0)).unwrap_err().contains("the host tier holds"));
        assert_eq!((small.store.reserved(), small.rooms_open()), (0, false));
        let mut both = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        both.kv_restore(&form, blocks[..2].to_vec()).unwrap();
        let (a, b) = (both.kv_reserve(&p, 0, 1, (0, 0)).unwrap().unwrap(), both.kv_reserve(&p, 0, 1, (0, 0)).unwrap().unwrap());
        assert_eq!((a.from, b.from), (2, 2));
        both.kv_release(a.room);
        both.store.set_named_limit(0);
        assert_eq!(both.store.blocks(), 2);
        both.kv_release(b.room);
        both.store.set_named_limit(0);
        assert_eq!(both.store.blocks(), 0);
        assert!(Sched::new(Fake::new(64, 32), 1).kv_reserve(&p, 0, 1, (0, 0)).unwrap_err().contains("is off"));
    }

    #[test]
    fn a_conversation_whose_pages_left_the_gpu_comes_back_from_the_host() {
        use crate::kv_events::{Event, Medium};
        let (p, other) = (prompt(1, 64), prompt(2, 200));
        let rt = Context::with_kv_events();
        rt.tell_cached.store(true, Relaxed);
        let mut s = Sched::new(Fake::new(14, 32), 1).in_context(rt.clone()).host_tier(1 << 20);
        assert_eq!(s.host_tier_state(), (true, None));
        let (r, _) = ask_in(&mut s, &p, 20, 0);
        assert_eq!(r, reference(&p, 20));
        // the other request takes every page: the conversation's five full blocks (its prompt and the reply's first 16 tokens) go to the host
        assert_eq!(ask_in(&mut s, &other, 20, 0).0, reference(&other, 20));
        let kept = crate::kv::block_names(crate::kv::block_root(0), &[&p[..], &r[..16]].concat(), &[]);
        assert_eq!((s.store.run(&kept), s.store.stats.stored), (5, 5));
        // the next turn: the five blocks copied back, the tokens after them run (prompts priced at 1,000 tokens a second: the copy pays)
        let next: Vec<u32> = [&p[..], &r[..], &prompt(3, 10)[..]].concat();
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let ran = s.be.prefilled.load(Relaxed);
        assert_eq!(ask_in(&mut s, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
        assert_eq!((s.be.prefilled.load(Relaxed) - ran, s.store.stats.returned), (next.len() - 5 * PAGE, 5));
        // the same turn where the pages never left: the same tokens
        let mut never = Sched::new(Fake::new(64, 32), 1);
        assert_eq!(ask_in(&mut never, &p, 20, 0).0, r);
        ask_in(&mut never, &other, 20, 0);
        assert_eq!(ask_in(&mut never, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
        // another scope: the same tokens find nothing, on the GPU or the host
        assert_eq!(ask_in(&mut s, &next, 12, 9), (reference(&next, 12), 0));
        // the events: each block stored on the host as it left the GPU, the first with no parent
        let (batches, _, _) = rt.kv_events.as_ref().unwrap().since(0, std::time::Duration::ZERO);
        let on_host: Vec<(u128, Option<u128>)> = batches
            .iter()
            .flat_map(|b| b.events.iter())
            .filter_map(|e| match e {
                Event::Stored { blocks, parent, medium: Medium::Cpu, .. } => Some((blocks[0], *parent)),
                _ => None,
            })
            .collect();
        for (i, k) in kept.iter().enumerate() {
            assert!(on_host.contains(&(*k, (i > 0).then(|| kept[i - 1]))), "block {i} stored on the host: {on_host:?}");
        }
        // the figures /stats and /metrics read: the bytes held, the blocks returned, the evictions
        s.gauges();
        let stats: serde_json::Value = serde_json::from_str(&stats_json_of(&rt)).unwrap();
        let h = &stats["kv_host"];
        assert_eq!(
            (h["state"].as_str(), h["returned"].as_u64(), h["limit_bytes"].as_u64(), h["evicted"].as_u64()),
            (Some("on"), Some(5), Some(1 << 20), Some(0))
        );
        assert_eq!(h["held_bytes"].as_u64(), Some(s.store.held()));
        // (a server that does not tell its requests what they found says nothing here from which a caller could tell: no block that came back, no copy priced out, no rate, in /stats and in
        // /v1/glyd/info alike; the rest it says as before)
        rt.tell_cached.store(false, Relaxed);
        let quiet: serde_json::Value = serde_json::from_str(&stats_json_of(&rt)).unwrap();
        for (all, told) in [(&quiet["kv_host"], h), (&rt.figures.kv_host.info(false), &rt.figures.kv_host.info(true))] {
            for (k, v) in told.as_object().unwrap() {
                let found = ["returned", "unread", "declined", "measured_again", "out_bytes_per_s", "back_bytes_per_s"].contains(&k.as_str());
                assert_eq!(all.get(k), Some(if found { &serde_json::Value::Null } else { v }), "{k}");
            }
        }
        let life = crate::ops::Life::default();
        let m = crate::ops::render_of(&rt, &crate::ops::State { model: "m", ready: true, life: &life, engine: true });
        for line in ["glyd_kv_host_blocks_returned_total 5", "glyd_kv_host_evictions_total 0", "glyd_kv_host_limit_bytes 1048576", "glyd_kv_host_bytes "] {
            assert!(m.contains(line), "{line} in {m}");
        }
    }

    /// #569 on a slot step that finds blocks by name (the description executor's way; src/dynamic/kvhost.rs is its side of it): a conversation whose named blocks the
    /// step let go for other conversations' has them kept in the host tier as they went, each with its parent and part as it was named, and its next turn, its slot
    /// long given to another, finds them there: copied back (the step holds them by name again), it goes on with the same tokens as the turn whose blocks never left,
    /// and runs only the tokens after them. Another scope finds none of them. The cache's events say each block went from the GPU to the host, with its parent and
    /// its tokens; /stats says the tier is on, with the blocks returned. A slot step that finds no block by name has the tier off, and says why.
    /// #594: a block in the host tier this engine cannot read (one a file brought, made by another build) is let go when a prompt meets it, and the
    /// prompt runs as with the tier off: it fails no request and no round (before, the step's error failed every sequence and the server for good, and the
    /// block stayed to fail the next).
    #[test]
    fn a_host_block_the_engine_cannot_read_is_let_go_and_fails_nothing() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.name_cap) = (true, Some(8));
        let mut s = Sched::new(f, 2).host_tier(1 << 20);
        let p = prompt(1, 64);
        let names = crate::kv::block_names(crate::kv::block_root(0), &p, &[]);
        let bad = crate::kv_host::HostBlock { form: crate::kv_host::Form::Bf16, bytes: vec![0; 7], states: None };
        s.store.put(names[0], None, crate::kv_host::Part::Prompt, bad).unwrap();
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        assert_eq!(ask_in(&mut s, &p, 8, 0).0, reference(&p, 8));
        assert!(!s.store.contains(names[0]), "let go");
        let q = prompt(2, 40);
        assert_eq!(ask_in(&mut s, &q, 8, 0).0, reference(&q, 8), "the next request is served");
        // (a step on shared pages: the same)
        let mut t = Sched::new(Fake::new(64, 32), 1).host_tier(1 << 20);
        let bad = crate::kv_host::HostBlock { form: crate::kv_host::Form::Bf16, bytes: vec![0; 7], states: None };
        t.store.put(names[0], None, crate::kv_host::Part::Prompt, bad).unwrap();
        assert_eq!(ask_in(&mut t, &p, 8, 0).0, reference(&p, 8));
        assert!(!t.store.contains(names[0]), "let go on shared pages too");
    }

    #[test]
    fn a_slot_steps_named_blocks_that_left_come_back_from_the_host() {
        use crate::kv_events::{Event, Medium};
        let rt = Context::with_kv_events();
        rt.tell_cached.store(true, Relaxed);
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.name_cap) = (true, Some(8));
        let mut s = Sched::new(f, 2).in_context(rt.clone()).host_tier(1 << 20);
        assert_eq!(s.host_tier_state(), (true, None));
        let p = prompt(1, 64);
        let (r, _) = ask_in(&mut s, &p, 20, 0);
        assert_eq!(r, reference(&p, 20));
        // two other conversations take both slots (the first's, kept, is emptied for the second of them), and their names push the first's out of the step
        for k in 2..4 {
            let q = prompt(k, 100);
            assert_eq!(ask_in(&mut s, &q, 20, 0).0, reference(&q, 20));
        }
        // (the first left its prompt and its reply but the last token: 83 tokens, five full blocks)
        let kept = crate::kv::block_names(crate::kv::block_root(0), &[&p[..], &r[..r.len() - 1]].concat(), &[]);
        assert_eq!(kept.len(), 5);
        assert!(kept.iter().all(|k| !s.be.named.contains_key(k)), "the step still finds a block of the first conversation");
        assert_eq!(s.store.run(&kept), 5);
        // its next turn: the five blocks copied back, the tokens after them run (prompts priced at 1,000 tokens a second: the copy pays)
        let next: Vec<u32> = [&p[..], &r[..], &prompt(5, 10)[..]].concat();
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let ran = s.be.ran;
        assert_eq!(ask_in(&mut s, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
        assert_eq!((s.be.ran - ran, s.be.back, s.store.stats.returned), (next.len() - 5 * PAGE, 5, 5));
        // another scope: the same tokens find nothing, on the GPU or the host
        assert_eq!(ask_in(&mut s, &next, 12, 9), (reference(&next, 12), 0));
        // the events: each block of the first conversation removed from the GPU, then stored on the host with its parent and its tokens
        let (batches, _, _) = rt.kv_events.as_ref().unwrap().since(0, std::time::Duration::ZERO);
        let events: Vec<&Event> = batches.iter().flat_map(|b| b.events.iter()).collect();
        let tokens: Vec<u32> = [&p[..], &r[..]].concat();
        for (i, k) in kept.iter().enumerate() {
            let gone = events.iter().position(|e| matches!(e, Event::Removed { blocks, medium: Medium::Gpu } if blocks.contains(k)));
            let host = events.iter().position(|e| match e {
                Event::Stored { blocks, parent, tokens: t, medium: Medium::Cpu } => {
                    blocks == &[*k] && *parent == i.checked_sub(1).map(|j| kept[j]) && t[..] == tokens[i * PAGE..(i + 1) * PAGE]
                }
                _ => false,
            });
            assert!(gone.is_some() && host.is_some(), "block {i}: removed from the GPU {gone:?}, stored on the host {host:?}");
        }
        s.gauges();
        let stats: serde_json::Value = serde_json::from_str(&stats_json_of(&rt)).unwrap();
        assert_eq!((stats["kv_host"]["state"].as_str(), stats["kv_host"]["returned"].as_u64()), (Some("on"), Some(5)));
        // a slot step that finds no block by name (finished sequences not kept): off, with why
        let rt = Context::new();
        let mut f = SlotFake::new(2, 512, 16);
        f.name_cap = Some(8);
        let off = Sched::new(f, 2).in_context(rt.clone()).host_tier(1 << 20);
        assert_eq!(off.host_tier_state(), (false, Some(crate::kv_host::NOT_BY_NAME)));
    }

    /// #451: a server that sleeps gives its KV cache back with every block it held by name in the host tier first, so a conversation that comes back after the
    /// wake finds its blocks there and runs only the tokens after them, with the tokens it would have had; and where the engine is let go and another made in
    /// its place, the same through `hand_over` and `take_in`. A wake that finds no GPU memory leaves it asleep and may be asked again. A step whose cache is
    /// not made again does not sleep, and serves on.
    #[test]
    fn a_conversation_goes_on_after_a_sleep_from_the_blocks_the_host_kept() {
        let made = || {
            let mut f = SlotFake::new(2, 512, 16);
            (f.keeps, f.name_cap, f.cache_full, f.budget) = (true, Some(64), Some(1024), Some(1024));
            Sched::new(f, 2).in_context(Context::new()).host_tier(1 << 20)
        };
        let p = prompt(1, 64);
        for replaced in [false, true] {
            let mut s = made();
            let (r, _) = ask_in(&mut s, &p, 20, 0);
            assert_eq!(r, reference(&p, 20));
            let kept = crate::kv::block_names(crate::kv::block_root(0), &[&p[..], &r[..r.len() - 1]].concat(), &[]);
            assert_eq!((kept.len(), s.store.run(&kept)), (5, 0), "the step holds them, the host none yet");
            if replaced {
                let blocks = s.hand_over().unwrap().expect("the tier is on");
                s = made();
                s.take_in(blocks);
            } else {
                assert_eq!(s.rest().unwrap(), 1024 << 20);
                assert!(s.be.unmade && s.kept.is_empty() && s.be.named.is_empty());
                s.be.resize_fails = 1;
                assert!(s.wake().unwrap_err().out_of_memory() && s.be.unmade, "another program has the memory: it sleeps on");
                s.wake().unwrap();
                assert!(!s.be.unmade && s.be.budget == Some(1024));
            }
            assert_eq!(s.store.run(&kept), 5, "replaced {replaced}");
            let next: Vec<u32> = [&p[..], &r[..], &prompt(5, 10)[..]].concat();
            (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
            let ran = s.be.ran;
            assert_eq!(ask_in(&mut s, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
            assert_eq!((s.be.ran - ran, s.be.back), (next.len() - 5 * PAGE, 5), "replaced {replaced}");
        }
        let mut s = Sched::new(SlotFake::new(2, 512, 16), 2);
        assert!(s.rest().is_err() && !s.unmade());
        assert_eq!(ask_in(&mut s, &p, 20, 0).0, reference(&p, 20));
    }

    /// A router that reads the cache's events knows what a server asleep without its engine still finds: the blocks handed over to the host's memory, and none
    /// of those that were on the GPU; nothing where no tier keeps them, or where the engine that wakes has none to take them in.
    #[test]
    fn the_events_say_what_a_sleep_without_the_engine_leaves() {
        use crate::kv_events::{Event, Medium};
        let holds = |rt: &Context| {
            let mut held = std::collections::BTreeSet::new();
            for e in rt.kv_events.as_ref().unwrap().replay(0).0.iter().flat_map(|b| b.events.clone()) {
                match e {
                    Event::Cleared => held.clear(),
                    Event::Stored { blocks, medium, .. } => held.extend(blocks.into_iter().map(|k| (medium == Medium::Gpu, k))),
                    Event::Removed { blocks, medium } => held.retain(|(gpu, k)| *gpu != (medium == Medium::Gpu) || !blocks.contains(k)),
                }
            }
            held
        };
        let p = prompt(1, 64);
        for tier in [true, false] {
            let rt = Context::with_kv_events();
            let made = |tier: bool| {
                let mut f = SlotFake::new(2, 512, 16);
                (f.keeps, f.name_cap, f.cache_full, f.budget) = (true, Some(64), Some(1024), Some(1024));
                let s = Sched::new(f, 2).in_context(rt.clone());
                if tier {
                    s.host_tier(1 << 20)
                } else {
                    s
                }
            };
            let mut s = made(tier);
            let (r, _) = ask_in(&mut s, &p, 20, 0);
            let names = crate::kv::block_names(crate::kv::block_root(0), &[&p[..], &r[..r.len() - 1]].concat(), &[]);
            assert!(names.iter().all(|k| holds(&rt).contains(&(true, *k))), "on the GPU while it runs");
            let kept = s.hand_over().unwrap();
            assert_eq!(kept.is_some(), tier);
            let on_host: std::collections::BTreeSet<_> = names.iter().filter(|_| tier).map(|k| (false, *k)).collect();
            assert_eq!(holds(&rt), on_host, "tier {tier}");
            if let Some(kept) = kept {
                made(false).take_in(kept);
                assert!(holds(&rt).is_empty(), "an engine with no tier took none of them in");
            }
        }
    }

    /// #569 where the step's memory is held by a kept sequence when the conversation comes back (rooms of a budget, as the executor's pools are on a GPU; a step
    /// with room to spare never showed it): the copies back take blocks of their own, which the kept sequence of another conversation holds, so the step has no room
    /// for them until that one's slot is emptied. It is emptied, as it would be for the prompt's room, and the blocks are copied back: the turn finds its five
    /// blocks and runs only the tokens after them, where it once found none and ran them all again.
    #[test]
    fn a_copy_back_from_the_host_takes_the_room_a_kept_sequence_holds() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.name_cap, f.budget) = (true, Some(8), Some(160));
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(1 << 20);
        assert_eq!(s.host_tier_state(), (true, None));
        let p = prompt(1, 64);
        let (r, _) = ask_in(&mut s, &p, 20, 0);
        assert_eq!(r, reference(&p, 20));
        // (each of the others needs the room the one kept before it holds: that one's slot is emptied, and their names push the first's out of the step)
        for k in 2..4 {
            let q = prompt(k, 100);
            assert_eq!(ask_in(&mut s, &q, 20, 0).0, reference(&q, 20));
        }
        let kept = crate::kv::block_names(crate::kv::block_root(0), &[&p[..], &r[..r.len() - 1]].concat(), &[]);
        assert_eq!((kept.len(), s.store.run(&kept)), (5, 5));
        // (the last of the others is kept, with 128 of the 160 tokens of room: none for five blocks beside it)
        assert_eq!((s.kept.len(), s.be.held.iter().sum::<usize>()), (1, 128));
        let next: Vec<u32> = [&p[..], &r[..], &prompt(5, 10)[..]].concat();
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let ran = s.be.ran;
        assert_eq!(ask_in(&mut s, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
        assert_eq!((s.be.ran - ran, s.be.back, s.be.no_room), (next.len() - 5 * PAGE, 5, 1));
        assert_eq!(s.store.stats.returned, 5);
    }

    /// #569, a step that copies a block to the host after it lets it go (the description executor: beside the steps it runs, so that the request that took the
    /// block does not wait for the copy). Each block is still kept as it was named, with its parent and its tokens, though the step no longer found the name
    /// when its copy came; and a conversation that comes back while its blocks' copies are owed has them copied first (`host_settle`), finds them all and goes
    /// on with the same tokens. What it was named with waits for no copy that never comes.
    #[test]
    fn a_block_copied_to_the_host_after_its_name_went_is_kept_as_it_was_named() {
        use crate::kv_events::{Event, Medium};
        let rt = Context::with_kv_events();
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.name_cap, f.late) = (true, Some(8), true);
        let mut s = Sched::new(f, 2).in_context(rt.clone()).host_tier(1 << 20);
        let p = prompt(1, 64);
        let (tx, rx) = channel();
        s.submit(Submit {
            prompt: p.clone(),
            reply: reply(20),
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: Default::default(),
            created: Default::default(),
            scope: 0,
            pin: 0,
            priority: 0,
            key: 0,
            images: Vec::new(),
        });
        run(&mut s);
        let r = collect(&rx).0;
        let kept = crate::kv::block_names(crate::kv::block_root(0), &[&p[..], &r[..r.len() - 1]].concat(), &[]);
        // two other conversations take both slots (the first's, kept, is emptied for the second) and are stepped until the first's names have left the step:
        // their copies are owed, the store holds none of them, and what each was named with waits for its copy
        let mut others = Vec::new();
        for k in 2..4 {
            let (tx, rx) = channel();
            s.submit(Submit {
                prompt: prompt(k, 100),
                reply: reply(20),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            others.push((k, rx));
        }
        while kept.iter().any(|k| s.be.named.contains_key(k)) {
            assert!(!s.idle(), "the first conversation's names never left the step");
            s.tick().unwrap();
        }
        let h = s.host.as_ref().unwrap();
        assert!(
            !s.idle() && kept.iter().all(|k| s.be.host_owes(*k)) && s.store.run(&kept) == 0 && kept.iter().all(|k| h.late.contains_key(k)),
            "owed, and named late"
        );
        // the first comes back while they are owed: copied first, found, copied back; the same tokens as the turn whose blocks never left
        let next: Vec<u32> = [&p[..], &r[..], &prompt(5, 10)[..]].concat();
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        assert_eq!(ask_in(&mut s, &next, 12, 0), (reference(&next, 12), 5 * PAGE as u32));
        for (k, rx) in &others {
            assert_eq!(collect(rx).0, reference(&prompt(*k, 100), 20));
        }
        let h = s.host.as_ref().unwrap();
        assert_eq!((s.be.back, s.store.stats.returned, s.store.run(&kept)), (5, 5, 5));
        // what a block was named with is kept for as long as its copy is owed, and no longer
        assert!(
            h.late.keys().all(|k| s.be.host_owes(*k)) && kept.iter().all(|k| !h.late.contains_key(k)),
            "{} owed, {} named late",
            s.be.owed.len(),
            h.late.len()
        );
        // each of the first's blocks was stored on the host with its parent and its tokens
        let (batches, _, _) = rt.kv_events.as_ref().unwrap().since(0, std::time::Duration::ZERO);
        let events: Vec<&Event> = batches.iter().flat_map(|b| b.events.iter()).collect();
        let tokens: Vec<u32> = [&p[..], &r[..]].concat();
        for (i, k) in kept.iter().enumerate() {
            let stored = events.iter().any(|e| match e {
                Event::Stored { blocks, parent, tokens: t, medium: Medium::Cpu } => {
                    blocks == &[*k] && *parent == i.checked_sub(1).map(|j| kept[j]) && t[..] == tokens[i * PAGE..(i + 1) * PAGE]
                }
                _ => false,
            });
            assert!(stored, "block {i} stored on the host as it was named");
        }
    }

    /// #569, the price of a copy back: at the rates the step says its copies have gone at, for the bytes it says the copy moves (back, and to the host first
    /// for the blocks whose place it takes), against the tokens it saves at the rate the prompt passes ran at. A copy priced over that is declined, and the
    /// turn is the turn with the tier off: every token run, no block taken from the store or given to the step, nothing counted as returned; /stats counts
    /// the copy declined. The same turn at rates that make the copy cheap is copied back. (The measured case this is for: a 1,000-token prefix of gemma-4-12B
    /// on an RTX 4080 SUPER, priced at the planner's 25 GB/s where its copies ran at 1.4, was copied back in 0.40 s where running it again took 0.29 s.)
    #[test]
    fn a_copy_back_priced_over_its_recompute_is_declined_and_costs_nothing() {
        let turn = |rates: crate::kv_host::Rates, price: Option<(usize, usize)>| {
            let rt = Context::telling();
            let mut f = SlotFake::new(2, 512, 16);
            (f.keeps, f.name_cap, f.rates, f.price) = (true, Some(8), Some(rates), price);
            let mut s = Sched::new(f, 2).in_context(rt.clone()).host_tier(1 << 20);
            let p = prompt(1, 64);
            let (r, _) = ask_in(&mut s, &p, 20, 0);
            for k in 2..4 {
                ask_in(&mut s, &prompt(k, 100), 20, 0);
            }
            let next: Vec<u32> = [&p[..], &r[..], &prompt(5, 10)[..]].concat();
            // (prompts at 1,000 tokens a second: the five blocks' 80 tokens are 80 ms to run again, and a copy is taken under 64 ms)
            (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
            let ran = s.be.ran;
            let (reply, found) = ask_in(&mut s, &next, 12, 0);
            assert_eq!(reply, reference(&next, 12));
            s.gauges();
            let stats: serde_json::Value = serde_json::from_str(&stats_json_of(&rt)).unwrap();
            let st = s.store.stats;
            (found, s.be.ran - ran, s.be.back, st.returned, st.declined, stats["kv_host"].clone(), next.len())
        };
        // 320 bytes back at 4,000 bytes a second: 80 ms, over 64: declined
        let mut slow = crate::kv_host::Rates::default();
        slow.out(4000, 1.0);
        let (found, ran, back, returned, declined, stats, all) = turn(slow, None);
        assert_eq!((found, ran, back, returned, declined), (0, all, 0, 0, 1));
        assert_eq!((stats["declined"].as_u64(), stats["returned"].as_u64(), stats["out_bytes_per_s"].as_u64()), (Some(1), Some(0), Some(4000)));
        // the same bytes at 8,000 a second, but as many again to copy out first for the blocks whose place they take (the step's own count): 80 ms, declined
        let mut mid = crate::kv_host::Rates::default();
        mid.out(8000, 1.0);
        assert_eq!(turn(mid, Some((320, 320))).4, 1);
        // with nothing to copy out first, 40 ms: copied back, the tokens after the five blocks run
        let (found, ran, back, returned, declined, _, all) = turn(mid, Some((320, 0)));
        assert_eq!((found, ran, back, returned, declined), (5 * PAGE as u32, all - 5 * PAGE, 5, 5, 0));
        // a step that does not say what a copy moves is priced at a block's bytes both ways: at 8,000 a second 80 ms, declined; at 80,000, taken
        assert_eq!(turn(mid, None).4, 1);
        let mut fast = crate::kv_host::Rates::default();
        fast.out(80_000, 1.0);
        assert_eq!(turn(fast, None).3, 5);
    }

    /// A copy back that is priced out is counted where a kept sequence begins with the same tokens too, which a step that keeps states at boundaries cannot always give the start of: the request
    /// runs all of its prompt, and its copy was declined as any other. (The rates are measured again only where a copy was counted as declined.)
    #[test]
    fn a_copy_back_priced_out_is_counted_where_a_kept_sequence_has_the_start_too() {
        let mut slow = crate::kv_host::Rates::default();
        slow.out(4000, 1.0);
        let mut f = SlotFake::new(5, 512, 16);
        (f.keeps, f.name_cap, f.rates) = (true, Some(8), Some(slow));
        let mut s = Sched::new(f, 5).in_context(Context::new()).host_tier(1 << 20);
        let p = prompt(1, 64);
        for (k, n) in [(1, 64), (2, 100), (3, 100)] {
            ask_in(&mut s, &prompt(k, n), 20, 0);
        }
        // (from here on a step with recurrent states, none kept of the first conversation, whose slot is its own still and whose blocks have gone to the host)
        (s.be.whole_only, s.be.snap_every) = (true, 32);
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let next: Vec<u32> = [&p[..48], &prompt(5, 30)[..]].concat();
        let (reply, found) = ask_in(&mut s, &next, 12, 0);
        assert_eq!((reply, found), (reference(&next, 12), 0));
        let from_kept = s.be.shared.iter().filter(|x| x.2 == 48).count();
        assert_eq!(
            (from_kept, s.store.stats.declined, s.store.stats.returned),
            (1, 1, 0),
            "asked of the kept sequence, which has none to give, and the copy declined"
        );
    }

    /// One poor reading of the copies' rates, as a start beside another program's work gives, does not turn the tier off for good: the first copies are priced out, the rates are measured again once a
    /// wait is over at a round where no prompt is read, and the next turn's blocks come back. Nothing is measured before that, nor where no copy was declined; where the rates turn out as they were
    /// the copies stay declined and the wait doubles. /stats counts it.
    #[test]
    fn a_poor_first_reading_of_the_copies_rates_mends_itself() {
        let rate = |r: f64| {
            let mut x = crate::kv_host::Rates::default();
            x.out(r as usize, 1.0);
            x.back(r as usize, 1.0);
            x
        };
        let run = |measures: f64| {
            let rt = Context::telling();
            let mut f = SlotFake::new(2, 512, 16);
            (f.keeps, f.name_cap, f.rates, f.measures) = (true, Some(8), Some(rate(7.0)), Some(rate(measures)));
            let mut s = Sched::new(f, 2).in_context(rt.clone()).host_tier(1 << 20);
            // (a turn of the conversation, whose blocks then leave; the prompts at 1,000 tokens a second, which a copy at seven bytes a second is far over)
            let turn = |s: &mut Sched<SlotFake>, so_far: &[u32], k: u32| {
                (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
                let (reply, found) = ask_in(s, so_far, 20, 0);
                assert_eq!(reply, reference(so_far, 20));
                for k in [k, k + 1] {
                    ask_in(s, &prompt(k, 100), 20, 0);
                }
                ([so_far, &reply[..], &prompt(5, 10)[..]].concat(), found, s.store.stats.declined, s.be.measured)
            };
            let first = prompt(1, 64);
            let (second, ..) = turn(&mut s, &first, 10);
            let (third, found, declined, measured) = turn(&mut s, &second, 20);
            assert_eq!((found, declined, measured), (0, 1, 0), "priced out, and not measured before the wait is over");
            s.host.as_mut().unwrap().again.wait = std::time::Duration::ZERO;
            ask_in(&mut s, &prompt(30, 40), 4, 0);
            let wait = s.host.as_ref().unwrap().again.wait;
            let (_, found, declined, measured) = turn(&mut s, &third, 40);
            s.gauges();
            let stats: serde_json::Value = serde_json::from_str(&stats_json_of(&rt)).unwrap();
            assert_eq!(
                (stats["kv_host"]["measured_again"].as_u64(), stats["kv_host"]["back_bytes_per_s"].as_u64()),
                (Some(measured as u64), Some(measures as u64))
            );
            (found > 0, declined, measured, wait, second.len(), found as usize)
        };
        let (came_back, declined, measured, wait, held, found) = run(1e6);
        assert_eq!((came_back, declined, measured, wait), (true, 1, 1, crate::kv_host::Again::FIRST));
        assert_eq!(found, (held + 19) / PAGE * PAGE, "every whole block of what was read and written");
        // (as slow as before: declined again, and once more measured, since the wait was none; twice nothing is nothing, so the doubling is held in kv_host's own test)
        let (came_back, declined, ..) = run(7.0);
        assert_eq!((came_back, declined), (false, 2));
    }

    /// #569: a block the host tier lets go for room is told to the step (`host_dropped`), which may hold a block of that name as on the host already and
    /// would then let it go without a copy.
    #[test]
    fn the_step_is_told_the_names_the_host_tier_lets_go() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.name_cap) = (true, Some(8));
        // (three blocks' room: the conversation's five and the others' each push earlier ones out)
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(3 * 4 * PAGE as u64);
        for k in 1..4 {
            ask_in(&mut s, &prompt(k, 100), 20, 0);
        }
        let st = s.store.stats;
        assert!(st.evicted > 0 && s.be.host_gone.len() as u64 == st.evicted, "{} evicted, {} told", st.evicted, s.be.host_gone.len());
        assert!(s.be.host_gone.iter().all(|k| !s.store.contains(*k)));
    }

    /// #569: on a model with a sliding group a full host tier lets the conversation asked for longest ago go first, all of it before any of the next, though nothing was copied back from it.
    #[test]
    fn a_full_host_tier_lets_the_conversation_asked_for_longest_ago_go_first() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.sliding, f.name_cap) = (true, true, Some(4));
        // (room for sixteen blocks: the last two conversations, of eight and seven, and the first block of one more)
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(16 * 4 * PAGE as u64);
        let texts: Vec<Vec<u32>> = [4, 5, 6, 7, 8].iter().enumerate().map(|(k, n)| prompt(k as u32 + 1, n * PAGE + 1)).collect();
        texts.iter().for_each(|p| assert_eq!(ask_in(&mut s, p, 2, 0).0, reference(p, 2)));
        ask_in(&mut s, &prompt(9, 5 * PAGE + 1), 2, 0);
        assert!(s.store.stats.evicted > 0 && s.store.stats.returned == 0, "{:?}", s.store.stats);
        assert_eq!(texts.iter().map(|p| in_store(&s, p)).collect::<Vec<_>>(), [0, 0, 0, 7, 8]);
    }

    /// #569: a model without a sliding group has the host tier's order it had before whole conversations were kept on the others: a full store takes the deepest blocks of all that came between two copies
    /// back, so the beginning of each conversation stays, which its next request finds. After every request the blocks found, and what the store holds of each of the seven; the numbers are those
    /// that the scheduler gave for these same calls before that change.
    #[test]
    fn a_full_host_tier_keeps_the_beginnings_of_all_where_no_group_slides() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.name_cap) = (true, Some(6));
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(16 * 4 * PAGE as u64);
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let mut talks: Vec<Vec<u32>> = (0..7).map(|k| prompt(k + 1, (2 + k as usize % 4) * PAGE + 1)).collect();
        let was = "0:0000000 0:0000000 0:2100000 0:2330000 0:2341000 0:2344000 0:2344210 2:2344210 4:2114134 1:2114134 4:2114134 1:2315014 1:2315014 0:0335014 2:0344014 3:0344014 0:0341134 3:1330423 3:3330421 0:3450400 0:3454000 0:3333030 3:3212043";
        let mut now = Vec::new();
        for t in [0, 1, 2, 3, 4, 5, 6, 0, 3, 1, 6, 2, 5, 4, 4, 4, 0, 1, 2, 3, 5, 6, 0] {
            let (r, found) = ask_in(&mut s, &talks[t], 2, 0);
            assert_eq!(r, reference(&talks[t], 2));
            let held: String = talks.iter().map(|p| in_store(&s, p).to_string()).collect();
            now.push(format!("{}:{held}", found as usize / PAGE));
            // (each goes on: its reply and a new question)
            talks[t].extend(r.into_iter().chain(prompt(50 + t as u32, 10)));
        }
        assert_eq!(now.join(" "), was);
        let st = &s.store.stats;
        assert!(st.evicted > 0 && st.returned > 0 && st.refused == 0, "{st:?}");
    }

    /// #569: a conversation gone on with on the GPU is in use in the host tier too: another that was asked for before it goes first, though the blocks of both leave the GPU together.
    #[test]
    fn a_conversation_gone_on_with_on_the_gpu_is_in_use_in_the_host_tier() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.sliding, f.name_cap) = (true, true, Some(8));
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(12 * 4 * PAGE as u64);
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let talks: Vec<Vec<u32>> = [3, 3, 8, 8, 8].iter().enumerate().map(|(k, n)| prompt(k as u32 + 1, n * PAGE + 1)).collect();
        for t in [0, 1, 2] {
            ask_in(&mut s, &talks[t], 2, 0);
        }
        // (both come back from the store, then the first is asked for again and found on the GPU)
        for (t, back) in [(0, 3), (1, 6), (0, 6)] {
            assert_eq!((ask_in(&mut s, &talks[t], 2, 0).1, s.store.stats.returned), (3 * PAGE as u32, back));
        }
        for t in [3, 4] {
            ask_in(&mut s, &talks[t], 2, 0);
        }
        assert_eq!(talks[..4].iter().map(|p| in_store(&s, p)).collect::<Vec<_>>(), [3, 1, 0, 8]);
    }

    /// #569: a start that many conversations share (a system prompt) is used with each of them: it stays in a full host tier while the oldest of them go, one after the other and each whole. The first
    /// one asked again then has it back, and nothing of its own.
    #[test]
    fn a_start_many_share_stays_in_the_host_tier_while_the_oldest_of_them_go() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.sliding, f.name_cap) = (true, true, Some(8));
        // (room for the start's three blocks and those of six conversations, two each)
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier((3 + 6 * 2) * 4 * PAGE as u64);
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let system = prompt(1, 3 * PAGE);
        let talks: Vec<Vec<u32>> = (0..24).map(|k| [&system[..], &prompt(k + 2, 2 * PAGE + 1)[..]].concat()).collect();
        for (k, p) in talks.iter().enumerate() {
            assert_eq!(ask_in(&mut s, p, 2, 0), (reference(p, 2), if k == 0 { 0 } else { 3 * PAGE as u32 }), "conversation {k}");
        }
        let held: Vec<usize> = talks.iter().map(|p| in_store(&s, p)).collect();
        // (the last four's own blocks are on the GPU still)
        assert_eq!(held, [vec![3; 14], vec![5; 6], vec![3; 4]].concat());
        assert_eq!(ask_in(&mut s, &talks[0], 2, 0), (reference(&talks[0], 2), 3 * PAGE as u32));
    }

    /// #569: a full host tier does not stay with what it holds: conversations asked for once each push the older ones out as they come, and one longer than the whole tier does too, of which the
    /// beginning stays, until others come.
    #[test]
    fn a_full_host_tier_takes_what_is_new() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.sliding, f.name_cap) = (true, true, Some(4));
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(9 * 4 * PAGE as u64);
        let talks: Vec<Vec<u32>> = (1..13).map(|k| prompt(k, 3 * PAGE + 1)).collect();
        for p in &talks {
            ask_in(&mut s, p, 2, 0);
        }
        let held: Vec<usize> = talks.iter().map(|p| in_store(&s, p)).collect();
        assert!(held[..7].iter().all(|&n| n == 0) && held[8..11].iter().all(|&n| n > 0) && s.store.stats.refused == 0, "{held:?}");
        let long = prompt(20, 24 * PAGE + 1);
        ask_in(&mut s, &long, 2, 0);
        ask_in(&mut s, &prompt(21, 4 * PAGE + 1), 2, 0);
        assert!(in_store(&s, &long) == 9 && talks.iter().all(|p| in_store(&s, p) == 0), "{} of the long one", in_store(&s, &long));
        ask_in(&mut s, &prompt(22, 4 * PAGE + 1), 2, 0);
        assert_eq!((in_store(&s, &long), in_store(&s, &prompt(21, 4 * PAGE + 1))), (5, 4));
    }

    /// #569: conversations that take turns, more than the host tier has room for: those it holds are found at every turn, the others have no place there (`kv_host::HostPages::let_in`), and
    /// every reply is the one it would have been.
    #[test]
    fn a_full_host_tier_is_found_when_conversations_take_turns() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.sliding, f.name_cap) = (true, true, Some(8));
        // (room for some three of the six)
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(24 * 4 * PAGE as u64);
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let mut talks: Vec<Vec<u32>> = (1..7).map(|k| prompt(k, 96)).collect();
        let (mut turns, mut refused) = (Vec::new(), Vec::new());
        for _ in 0..4 {
            let mut found = 0;
            for t in talks.iter_mut() {
                let (r, n) = ask_in(&mut s, t, 4, 0);
                assert_eq!(r, reference(t, 4));
                found += n;
                t.extend(r);
            }
            turns.push(found);
            refused.push(s.store.stats.refused);
        }
        assert_eq!(turns[0], 0);
        assert!(turns[1..].iter().all(|n| *n >= 2 * 96), "{turns:?}");
        assert!(turns[3] >= turns[1], "{turns:?}");
        // (nothing is copied for the conversations without a place. The third had one, with four of its blocks there; its last two left the GPU a round later, when the store was full of blocks asked
        // for since and of the four before them: refused then, once, and not copied again. With the step not told, `host_spare`, 32 were refused in these rounds)
        assert_eq!((refused, s.store.blocks()), (vec![0, 0, 2, 2], 24), "{:?}", s.store.stats);
        // (one without a place: asked again at once it has one, and its blocks are copied as the others take theirs)
        let t = talks.iter().position(|t| in_store(&s, t) == 0).expect("one without a place");
        for t in [t, t, (t + 1) % 6, (t + 2) % 6] {
            let (r, _) = ask_in(&mut s, &talks[t], 4, 0);
            talks[t].extend(r);
        }
        assert!(in_store(&s, &talks[t]) >= 5, "{} of its blocks, {:?}", in_store(&s, &talks[t]), s.store.stats);
    }

    /// #569: conversations that come back after a long break to a host tier full of others nobody asks for any more. The first is found at its second question and at its third, also where the GPU
    /// has let it go in between. One that comes right after it has no place at its first question, is found on the GPU at the next one, and in the tier from then on.
    #[test]
    fn a_conversation_that_comes_back_after_a_long_break_is_found_from_its_second_question_on() {
        let mut f = SlotFake::new(2, 512, 16);
        (f.keeps, f.sliding, f.name_cap) = (true, true, Some(12));
        let mut s = Sched::new(f, 2).in_context(Context::new()).host_tier(40 * 4 * PAGE as u64);
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        let mut back: Vec<Vec<u32>> = (1..3).map(|k| prompt(k, 64)).collect();
        let mut ask = |s: &mut Sched<SlotFake>, t: usize| {
            let (r, n) = ask_in(s, &back[t], 8, 0);
            assert_eq!(r, reference(&back[t], 8));
            // (what it could find: the full blocks of its last question's prompt)
            let all = n as usize >= back[t].len() / PAGE * PAGE - PAGE;
            back[t].extend(r.iter().copied().chain(prompt(90 + t as u32, 8)));
            all
        };
        let mut new = 100;
        let mut others = |s: &mut Sched<SlotFake>, n: u32| {
            (0..n).for_each(|_| {
                new += 1;
                ask_in(s, &prompt(new, 64), 8, 0);
            });
        };
        assert!(!ask(&mut s, 0) && !ask(&mut s, 1));
        others(&mut s, 40);
        assert!(s.store.stats.evicted > 0 && s.store.stats.returned == 0);
        // (three others between two questions: the GPU keeps the names of twelve blocks, two of theirs)
        assert!(!ask(&mut s, 0));
        assert!(!ask(&mut s, 1) && ask(&mut s, 1), "the second one: found on the GPU at its next question");
        others(&mut s, 3);
        let gpu = s.store.stats.returned;
        assert!(ask(&mut s, 0));
        others(&mut s, 3);
        assert!(ask(&mut s, 1));
        others(&mut s, 3);
        assert!(ask(&mut s, 0));
        assert!(s.store.stats.returned >= gpu + 3 * 4, "from the tier: {:?}", s.store.stats);
    }

    /// The blocks of `p`'s start the host store of `s` holds one after the other from its first.
    fn in_store<B: ModelStep>(s: &Sched<B>, p: &[u32]) -> usize {
        s.store.run(&block_names(block_root(0), &p[..p.len() - 1], &[]))
    }

    /// #569: the host tier holds no more than its limit: the conversation's blocks come to it from the end of its chain back, and where three fit, the three that begin it
    /// stay (the tail goes first); its next turn has those three copied back and the same tokens. A step that does not copy its blocks to the host (a slot step with
    /// no pages: a model in stages over GPUs) has the tier off, and /stats says why.
    #[test]
    fn the_host_tier_keeps_a_chains_start_within_its_limit() {
        let (p, other) = (prompt(1, 64), prompt(2, 200));
        let mut s = Sched::new(Fake::new(14, 32), 1).in_context(Context::new()).host_tier(3 * 4 * PAGE as u64);
        let (r, _) = ask_in(&mut s, &p, 20, 0);
        ask_in(&mut s, &other, 20, 0);
        let h = &s.store;
        assert!(h.held() <= h.limit() && h.blocks() == 3 && h.stats.evicted == 2, "{} held, {} blocks, {} evicted", h.held(), h.blocks(), h.stats.evicted);
        let next: Vec<u32> = [&p[..], &r[..], &prompt(3, 10)[..]].concat();
        (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
        assert_eq!(ask_in(&mut s, &next, 12, 0), (reference(&next, 12), 3 * PAGE as u32));
        // slots: off, with why
        let rt = Context::new();
        let mut f = SlotFake::new(2, 512, 16);
        f.keeps = true;
        let slots = Sched::new(f, 2).in_context(rt.clone()).host_tier(1 << 30);
        assert_eq!(slots.host_tier_state(), (false, Some(crate::kv_host::NO_HOST_COPY)));
        assert!(rt.figures.kv_host.stats_field(false).contains("\"state\":\"off\""));
        // none asked for: nothing said
        assert_eq!(Sched::new(Fake::new(12, 32), 1).in_context(Context::new()).host_tier(0).host_tier_state(), (false, None));
    }

    /// A kept sequence is its scope's (`Submit::scope`): a request of another scope that begins with its very tokens runs from its first token in another slot, and is told
    /// it found nothing; the next request of the scope still goes on in it. On pages the same: a scope's pages are not another's.
    #[test]
    fn a_kept_sequence_is_found_by_its_scope_alone() {
        fn ask<B: ModelStep>(s: &mut Sched<B>, prompt: &[u32], scope: u64) -> (Vec<u32>, u32) {
            let (tx, rx) = channel();
            let cached = Arc::new(AtomicU32::new(0));
            s.submit(Submit {
                prompt: prompt.to_vec(),
                reply: reply(8),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: cached.clone(),
                created: Default::default(),
                scope,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(s);
            (collect(&rx).0, cached.load(Relaxed))
        }
        let p1 = prompt(1, 40);
        let mut s = keeping(3);
        let (r1, _) = ask(&mut s, &p1, 7);
        let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
        // another scope, and no scope: the same tokens, nothing found
        assert_eq!(ask(&mut s, &p2, 9), (reference(&p2, 8), 0));
        assert_eq!(ask(&mut s, &p2, 0), (reference(&p2, 8), 0));
        assert_eq!((s.be.resumed.len(), s.be.begun.len(), s.kept()), (0, 3, 3));
        // its own scope: from what the first left
        assert_eq!(ask(&mut s, &p2, 7), (reference(&p2, 8), 47));
        assert_eq!(s.be.resumed, vec![(0, 47, 47)]);
        // pages
        let mut s = Sched::new(Fake::new(64, 32), 2);
        ask(&mut s, &p1, 7);
        assert_eq!(ask(&mut s, &p2, 9), (reference(&p2, 8), 0));
        assert_eq!(ask(&mut s, &p2, 7), (reference(&p2, 8), 2 * PAGE as u32));
        assert_eq!(ask(&mut s, &p2, 0), (reference(&p2, 8), 0));
    }

    /// A picture of `made_up`'s, `n` tokens wide.
    fn picture(key: u64, n: usize) -> Arc<crate::vision::Image> {
        Arc::new(crate::vision::Image::made_up(key, 2, 2 * n))
    }

    /// One request run to its end: its reply of 8 tokens, and the prompt tokens it found in the cache.
    fn ask_as<B: ModelStep>(s: &mut Sched<B>, prompt: &[u32], images: &[Arc<crate::vision::Image>], scope: u64, adapter: u32) -> (Vec<u32>, usize) {
        let (tx, rx) = channel();
        let cached = Arc::new(AtomicU32::new(0));
        s.submit(Submit {
            prompt: prompt.to_vec(),
            reply: Reply { adapter, ..reply(8) },
            out: tx,
            abort: Arc::new(AtomicBool::new(false)),
            resumed: Default::default(),
            cached: cached.clone(),
            created: Default::default(),
            scope,
            pin: 0,
            priority: 0,
            key: 0,
            images: images.to_vec(),
        });
        run(s);
        (collect(&rx).0, cached.load(Relaxed) as usize)
    }

    /// `ask_as` of a model that sees. The reply is held to what the model says of these very images, whatever was found.
    fn ask_seen(s: &mut Sched<SlotFake>, prompt: &[u32], images: &[Arc<crate::vision::Image>], scope: u64, adapter: u32) -> (Vec<u32>, usize) {
        let (got, found) = ask_as(s, prompt, images, scope, adapter);
        assert_eq!(got, reference(&as_seen(prompt, 0, &seen_places(prompt, images)), 8), "a reply to other images than its own");
        (got, found)
    }

    /// A model that sees, its finished sequences kept or found by their blocks' names alone (`slots`: how many it has), recurrent (its states kept every 32 tokens and at a prompt's end) or not.
    fn seeing(slots: usize, recurrent: bool) -> Sched<SlotFake> {
        let mut f = SlotFake::new(slots, 2048, 64);
        (f.sees, f.keeps, f.adapter_slots) = (true, true, Some(2));
        (f.whole_only, f.marking, f.snap_every) = (recurrent, recurrent, if recurrent { 32 } else { 0 });
        Sched::new(f, slots)
    }

    /// Whether `found` is all that may be found before token `at`: whole blocks of it (a recurrent model's to its boundary), or up to that very token in a kept sequence cut back to there; none after it.
    fn up_to(found: usize, at: usize, recurrent: bool) -> bool {
        let every = if recurrent { 32 } else { PAGE };
        (at / every * every..=at).contains(&found)
    }

    /// A chat in which images are added turn by turn: each turn finds all that the turn before it left, and reads its own tokens alone, an image's among them. So for a model with states, up to the
    /// boundary before its end. The next prompt with the same images finds them; with one of them another, what is before that one's first token and no more.
    #[test]
    fn a_new_image_costs_its_own_tokens_alone() {
        for recurrent in [false, true] {
            let mut s = seeing(3, recurrent);
            let (mut chat, mut images) = (prompt(1, 100), Vec::new());
            let mut left = 0;
            // (images of 5, 40 and 16 tokens, the first of them inside a block, the second over three; and turns without one)
            for (turn, wide) in [None, Some(5), None, Some(40), Some(16), None].into_iter().enumerate() {
                chat.extend(prompt(10 + turn as u32, 21));
                if let Some(n) = wide {
                    images.push(picture(turn as u64, n));
                    chat.extend(std::iter::repeat_n(PICTURE, n));
                    chat.extend(prompt(30 + turn as u32, 13));
                }
                let (said, found) = ask_seen(&mut s, &chat, &images, 0, 0);
                assert_eq!(found, left, "turn {turn}, recurrent {recurrent}: {} tokens", chat.len());
                chat.extend(said);
                left = chat.len() - 1;
            }
            // the same chat with another second image, in a room of its own: the start up to that image, whole blocks (a recurrent model's: to its boundary)
            let first = chat.iter().position(|&t| t == PICTURE).unwrap();
            let second = first + 5 + chat[first + 5..].iter().position(|&t| t == PICTURE).unwrap();
            let mut other = images.clone();
            other[1] = picture(77, 40);
            let found = ask_seen(&mut s, &chat, &other, 0, 0).1;
            assert!(up_to(found, second, recurrent), "recurrent {recurrent}: {found} tokens, the image at {second}");
            // and with another first one
            other[0] = picture(78, 5);
            let found = ask_seen(&mut s, &chat, &other, 0, 0).1;
            assert!(up_to(found, first, recurrent), "recurrent {recurrent}: {found} tokens, the image at {first}");
        }
    }

    /// What a prompt shows is never found by one that shows something else in that place: another image, the same one elsewhere, two that changed places, one cut by a block's end; and nothing by
    /// another scope or another adapter. Found by name alone, by a kept sequence, and by one that still runs.
    #[test]
    fn no_block_is_found_under_another_image() {
        let (a, b) = (picture(1, 7), picture(2, 7));
        let places = |before: usize, between: usize| -> Vec<u32> {
            [&prompt(1, before)[..], &[PICTURE; 7], &prompt(2, between)[..], &[PICTURE; 7], &prompt(3, 60)[..]].concat()
        };
        for recurrent in [false, true] {
            // (both in one block, each in one of its own, the first over a block's end, both over one)
            for (before, between) in [(64, 1), (66, 0), (64, 20), (76, 3), (92, 9), (0, 2)] {
                let p = places(before, between);
                let mut s = seeing(4, recurrent);
                ask_seen(&mut s, &p, &[a.clone(), b.clone()], 7, 1);
                let mut asks =
                    |images: [&Arc<crate::vision::Image>; 2], scope: u64, adapter: u32| ask_seen(&mut s, &p, &images.map(Clone::clone), scope, adapter).1;
                let second = before + 7 + between;
                let what = format!("{before} tokens before, {between} between, recurrent {recurrent}");
                assert!(up_to(asks([&a, &a], 7, 1), second, recurrent), "{what}: another second image");
                assert!(up_to(asks([&b, &a], 7, 1), before, recurrent), "{what}: the two changed places");
                assert_eq!(asks([&a, &b], 8, 1), 0, "another scope");
                assert_eq!(asks([&a, &b], 7, 2), 0, "another adapter");
                assert_eq!(asks([&a, &b], 7, 0), 0, "no adapter");
                assert!(up_to(asks([&a, &b], 7, 1), p.len() - 1, recurrent), "{what}: its own");
                // (the tokens an image's places are, with no image there)
                let mut text = p.clone();
                text.iter_mut().filter(|t| **t == PICTURE).for_each(|t| *t = PICTURE + 1);
                assert!(up_to(ask_seen(&mut s, &text, &[], 7, 1).1, before, recurrent), "{what}: a text");
            }
        }
    }

    /// A prompt that was asked with the images `first` in the scope 7 with adapter 1, and what others find of it: each case its name, images, scope and adapter, the tokens in whole blocks that it has in
    /// common with it, and the most that any way may find: up to the first token that is not its own.
    struct Table {
        prompt: Vec<u32>,
        first: Vec<Arc<crate::vision::Image>>,
        cases: Vec<(&'static str, Vec<Arc<crate::vision::Image>>, u64, u32, usize, usize)>,
    }

    /// The table through one way the cache is kept (`make`), which goes on from every `every`-th token; `between`: as many tokens of another prompt come first, so that it is found by its blocks' names
    /// alone or, where there is a host tier, in the computer's memory. `sees`: its model reads the images, and its reply is held to them.
    fn walk<B: ModelStep>(t: &Table, (way, every, sees): (&str, usize, bool), between: usize, make: impl Fn() -> Sched<B>) {
        for (what, images, scope, adapter, blocks, most) in &t.cases {
            let mut s = make();
            let says = |of: &[Arc<crate::vision::Image>]| match sees {
                true => reference(&as_seen(&t.prompt, 0, &seen_places(&t.prompt, of)), 8),
                false => reference(&t.prompt, 8),
            };
            assert_eq!(ask_as(&mut s, &t.prompt, &t.first, 7, 1), (says(&t.first), 0), "{way}: the first");
            if between > 0 {
                ask_as(&mut s, &prompt(9, between), &[], 7, 1);
            }
            // (prompts priced at 1,000 tokens a second: a copy back from the computer's memory pays)
            (s.stats.pass_tokens, s.stats.pass_ns) = (1000, 1_000_000_000);
            let (got, found) = ask_as(&mut s, &t.prompt, images, *scope, *adapter);
            assert!(found <= *most, "{way}, {what}: {found} tokens found, of which {} are another's", found - most);
            assert!(found >= blocks / every * every, "{way}, {what}: {found} tokens found of {blocks} in common");
            assert_eq!(got, says(images), "{way}, {what}: its reply");
            if s.host.is_some() && *blocks == 48 {
                assert!(s.store.stats.returned > 0, "{way}, {what}: nothing came from the computer's memory");
            }
        }
    }

    /// Who finds what of another's prompt, the same table through every way the cache is kept: a request that shows something else in an image's place finds the blocks before the one that holds that
    /// image's first token, and none that holds a token of it or comes after; one of another scope or adapter finds nothing. A new way to keep the cache has its line here. (Images are not saved with a
    /// conversation nor read by another engine: src/server/kvfile.rs, src/server/apart.rs.)
    #[test]
    fn every_way_the_cache_is_kept_tells_prompts_apart() {
        use crate::vision::{Image, Page};
        // (one file, a page of four tokens, read by its one route and by the other)
        let page = |fine: bool| {
            let p = Page::of_tiles(1, 1, 2, Some(2), false);
            p.decide(fine).unwrap();
            Arc::new(Image { page: Some(p), ..Image::made_up(1, 4, 4) })
        };
        let (a, b, c) = (page(false), picture(2, 4), picture(3, 4));
        let first = vec![a.clone(), b.clone()];
        // (the images' tokens are 20 to 23, in the second block of 16, and 40 to 43, in the third)
        let t = Table {
            prompt: [&prompt(1, 20)[..], &[PICTURE; 4], &prompt(2, 16)[..], &[PICTURE; 4], &prompt(3, 20)[..]].concat(),
            first: first.clone(),
            cases: vec![
                ("the same", first.clone(), 7, 1, 48, 63),
                ("another second image", vec![a.clone(), c.clone()], 7, 1, 32, 40),
                ("another first image", vec![c, b.clone()], 7, 1, 16, 20),
                ("the first one read another way", vec![page(true), b.clone()], 7, 1, 16, 20),
                ("each in the other's place", vec![b, a], 7, 1, 16, 20),
                ("the same token ids and no image", Vec::new(), 7, 1, 16, 20),
                ("another scope", first.clone(), 8, 1, 0, 0),
                ("another adapter", first.clone(), 7, 2, 0, 0),
                ("no adapter", first, 7, 0, 0, 0),
            ],
        };
        let slots = |n: usize, set: fn(&mut SlotFake)| {
            let mut f = SlotFake::new(n, 2048, 64);
            (f.sees, f.keeps, f.adapter_slots) = (true, true, Some(2));
            set(&mut f);
            Sched::new(f, n)
        };
        let pages = |n: usize| {
            let mut f = Fake::new(n, 32);
            (f.sees, f.places, f.adapters) = (true, true, 2);
            Sched::new(f, 1)
        };
        walk(&t, ("slots, a conversation kept in its own", PAGE, true), 0, || slots(3, |_| {}));
        walk(&t, ("slots, by the blocks' names alone", PAGE, true), 200, || slots(1, |_| {}));
        walk(&t, ("slots, a recurrent model", 32, true), 0, || slots(3, |f| (f.whole_only, f.marking, f.snap_every) = (true, true, 32)));
        walk(&t, ("slots, from the computer's memory", PAGE, true), 200, || slots(1, |f| f.name_cap = Some(4)).host_tier(1 << 20));
        walk(&t, ("shared pages", PAGE, false), 0, || pages(64));
        walk(&t, ("shared pages, from the computer's memory", PAGE, false), 200, || pages(14).host_tier(1 << 20));
    }

    /// A request that begins with too little of a kept sequence does not take its slot: fewer than KEEP_LEAST tokens, or less than half of what is kept. It runs in a slot of
    /// its own (with the start's full blocks, found by name), and the kept conversation's next turn still finds its own.
    #[test]
    fn a_kept_sequence_is_not_cut_down_for_a_short_shared_start() {
        let mut s = keeping(3);
        let p1 = prompt(1, 100);
        let r1 = turn(&mut s, &p1, 8);
        // the same first 40 tokens (less than half of the 107 kept), then another prompt's: a slot of its own, the start's 2 full blocks found by name
        let other: Vec<u32> = [&p1[..40], &prompt(9, 30)[..]].concat();
        assert_eq!(turn(&mut s, &other, 8), reference(&other, 8));
        assert!(s.be.resumed.is_empty() && s.be.adopted.last() == Some(&(1, 32)) && s.kept() == 2);
        // a short one that shares all of its 20 tokens but the last (fewer than KEEP_LEAST): a slot of its own too, its one full block found
        let short = p1[..20].to_vec();
        assert_eq!(turn(&mut s, &short, 4), reference(&short, 4));
        assert!(s.be.resumed.is_empty() && s.be.adopted.last() == Some(&(2, 16)) && s.be.begun.len() == 1);
        // the first conversation's next turn finds its slot as it left it
        let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 6)[..]].concat();
        assert_eq!(turn(&mut s, &p2, 8), reference(&p2, 8));
        assert_eq!(s.be.resumed, vec![(0, 107, 107)]);
        assert_eq!(s.stats.hit, 32 + 16 + 107);
    }

    /// Kept sequences never keep a request waiting: with no slot free the oldest is emptied for it. Of two kept, the one a request begins with more of is the one it goes on in.
    #[test]
    fn the_oldest_kept_sequence_gives_its_slot_to_a_request_that_needs_one() {
        let mut s = keeping(2);
        let (pa, pb) = (prompt(1, 50), prompt(2, 50));
        let (ra, rb) = (turn(&mut s, &pa, 8), turn(&mut s, &pb, 8));
        assert_eq!((s.kept(), s.be.emptied), (2, 0));
        // a third conversation: a's slot (the oldest) is emptied for it
        let pc = prompt(3, 50);
        assert_eq!(turn(&mut s, &pc, 8), reference(&pc, 8));
        assert_eq!((s.kept(), s.be.emptied, s.be.begun.len()), (2, 1, 3));
        // b's next turn still goes on in its slot; a's has c's slot (now the oldest), and finds its 3 full blocks by name though its own slot was emptied
        let b2: Vec<u32> = [&pb[..], &rb[..], &prompt(5, 4)[..]].concat();
        assert_eq!(turn(&mut s, &b2, 8), reference(&b2, 8));
        assert_eq!(s.be.resumed, vec![(1, 57, 57)]);
        let a2: Vec<u32> = [&pa[..], &ra[..], &prompt(6, 4)[..]].concat();
        assert_eq!(turn(&mut s, &a2, 8), reference(&a2, 8));
        assert_eq!((s.be.resumed.len(), s.be.emptied, s.be.begun.len(), s.be.adopted.last().map(|x| x.1)), (1, 2, 3, Some(48)));
        // several at once, more than the slots: every reply right, none waits on a kept slot
        let ps: Vec<Vec<u32>> = (10..15).map(|k| prompt(k, 30 + k as usize)).collect();
        let rx: Vec<_> = ps.iter().map(|p| add(&mut s, p.clone(), 12).0).collect();
        run(&mut s);
        for (p, r) in ps.iter().zip(&rx) {
            assert_eq!(collect(r), (reference(p, 12), Finish::Length));
        }
    }

    /// A model whose state is only what it is after a sequence's last token (a recurrent one): the next turn goes on where the whole of the slot is its start; a prompt that leaves
    /// the kept tokens before their end (a reply asked for again) has the slot emptied and runs from its first token. The replies are right either way.
    #[test]
    fn a_recurrent_models_kept_sequence_goes_on_from_its_end_or_not_at_all() {
        let mut s = keeping(1);
        s.be.whole_only = true;
        let p1 = prompt(1, 40);
        let r1 = turn(&mut s, &p1, 8);
        let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 10)[..]].concat();
        let r2 = turn(&mut s, &p2, 8);
        assert_eq!(r2, reference(&p2, 8));
        assert_eq!((s.be.resumed.clone(), s.be.emptied, s.stats.hit), (vec![(0, 47, 47)], 0, 47));
        // the same prompt again: the slot holds 65 tokens, the prompt shares 57 of them
        assert_eq!(turn(&mut s, &p2, 8), r2);
        assert_eq!((s.be.resumed[1], s.be.emptied, s.stats.hit, s.be.begun.len()), ((0, 57, 0), 1, 47, 2));
    }

    /// P5e: what a request with a pin left (`Submit::pin`: Anthropic's `cache_control`) is held before the other kept sequences when a slot is wanted, for the pin's time;
    /// with only pinned ones kept, the oldest of them gives its slot: a pin never keeps a request waiting.
    #[test]
    fn a_pinned_kept_sequence_is_emptied_after_the_others() {
        fn ask(s: &mut Sched<SlotFake>, prompt: &[u32], pin: u32) -> Vec<u32> {
            let (tx, rx) = channel();
            s.submit(Submit {
                prompt: prompt.to_vec(),
                reply: reply(8),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: Default::default(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            run(s);
            collect(&rx).0
        }
        let ps: Vec<Vec<u32>> = (1..=4).map(|k| prompt(k, 50)).collect();
        let mut s = keeping(2);
        // the first is pinned, the second is not: a third request takes the second's slot though the first is older
        let r0 = ask(&mut s, &ps[0], 300);
        ask(&mut s, &ps[1], 0);
        assert_eq!(ask(&mut s, &ps[2], 300), reference(&ps[2], 8));
        assert_eq!((s.kept(), s.be.emptied), (2, 1));
        let next: Vec<u32> = [&ps[0][..], &r0[..], &prompt(9, 5)[..]].concat();
        assert_eq!(ask(&mut s, &next, 300), reference(&next, 8));
        assert_eq!(s.be.resumed, vec![(0, 57, 57)], "the pinned conversation was still there");
        // both kept are pinned now: a request that needs a slot has the oldest of them
        assert_eq!(ask(&mut s, &ps[3], 0), reference(&ps[3], 8));
        assert_eq!((s.kept(), s.be.emptied), (2, 2));
        // a pin whose time is over is as none
        let mut s = keeping(2);
        ask(&mut s, &ps[0], 300);
        ask(&mut s, &ps[1], 0);
        s.kept[0].pinned = Some(std::time::Instant::now() - std::time::Duration::from_secs(1));
        ask(&mut s, &ps[2], 0);
        assert!(s.kept.iter().all(|k| k.slot != 0 || k.tokens[0] == ps[2][0]), "the oldest, its pin over, gave its slot");
    }

    /// A recurrent model that keeps its state at each prompt's end (a mark): a reply asked for again, and a next turn that leaves the reply's first tokens out (a template that
    /// drops the thinking), go on from the mark, the prompt's end; the turn that sends the whole reply goes on from the slot's end.
    #[test]
    fn a_recurrent_models_kept_sequence_goes_on_from_its_prompts_end() {
        for ahead in [false, true] {
            from_the_prompts_end(ahead);
        }
    }

    /// `a_recurrent_models_kept_sequence_goes_on_from_its_prompts_end`, with steps launched ahead or not: a prompt that ends in the step in flight is marked as the next step
    /// is launched, at the same place.
    fn from_the_prompts_end(ahead: bool) {
        let mut s = keeping(1);
        (s.be.whole_only, s.be.marking) = (true, true);
        if ahead {
            (s.be.one_step, s.be.overlap) = (true, true);
            s = s.overlapping(true);
        }
        let p1 = prompt(1, 40);
        assert_eq!(turn(&mut s, &p1, 12), reference(&p1, 12));
        assert_eq!(s.be.marks, vec![40], "the prompt's end is marked");
        // a next turn that leaves the reply out: from the mark (the slot holds 51 tokens, the prompt shares the first 40)
        let longer = [&p1[..], &prompt(7, 20)[..]].concat();
        assert_eq!(turn(&mut s, &longer, 8), reference(&longer, 8));
        assert_eq!((s.be.resumed[0], s.stats.hit, s.be.emptied, s.be.begun.len()), ((0, 40, 40), 40, 0, 1));
        assert_eq!(s.be.marks, vec![60], "and its own prompt's end is the mark now");
        // a turn that sends a prompt and its whole reply goes on from the slot's end, past the mark
        let r = reference(&longer, 8);
        let next: Vec<u32> = [&longer[..], &r[..], &prompt(8, 9)[..]].concat();
        assert_eq!(turn(&mut s, &next, 8), reference(&next, 8));
        assert_eq!((s.be.resumed[1], s.stats.hit), ((0, 67, 67), 107));
        // a prompt that leaves the kept tokens before the mark: nothing to go on from
        let early = [&next[..50], &prompt(9, 40)[..]].concat();
        assert_eq!(turn(&mut s, &early, 4), reference(&early, 4));
        assert_eq!((s.be.resumed[2], s.be.emptied, s.be.begun.len()), ((0, 50, 0), 1, 2));
        assert_eq!(s.be.ahead > 0, ahead, "steps launched ahead");
    }

    /// Rooms that take memory as they fill: a kept sequence's room is given up before a request waits for room or a running sequence is sent back.
    #[test]
    fn kept_sequences_give_their_room_up_first() {
        let mut f = SlotFake::new(3, 512, 16);
        (f.keeps, f.budget) = (true, Some(160));
        let mut s = Sched::new(f, 3);
        let pa = prompt(1, 90);
        assert_eq!(turn(&mut s, &pa, 8), reference(&pa, 8));
        assert_eq!((s.kept(), s.be.held.iter().sum::<usize>()), (1, 112));
        // a prompt that needs more than what is left beside the kept one: the kept one goes, nothing waits
        let pb = prompt(2, 100);
        assert_eq!(turn(&mut s, &pb, 8), reference(&pb, 8));
        assert_eq!((s.kept(), s.be.emptied, s.stats.preempted), (1, 1, 0));
        // a reply that grows past what is left while another is kept: the kept one's room, not a running sequence's
        let pc = prompt(3, 30);
        assert_eq!(turn(&mut s, &pc, 60), reference(&pc, 60));
        assert_eq!((s.be.emptied, s.stats.preempted), (2, 0));
    }

    /// Cancellation: a waiting request asked to end ends stopped without running; a running one ends stopped at its next round, its slot emptied and given to the next.
    #[test]
    fn a_cancelled_request_frees_its_slot_for_the_next() {
        let mut s = Sched::new(SlotFake::new(2, 256, 16), 2);
        let (rx_a, stop_a) = add(&mut s, prompt(1, 10), 100);
        let (rx_b, _) = add(&mut s, prompt(2, 10), 20);
        let (rx_c, stop_c) = add(&mut s, prompt(3, 10), 20);
        let (rx_d, _) = add(&mut s, prompt(4, 10), 20);
        stop_c.store(true, Relaxed);
        for _ in 0..5 {
            s.tick().unwrap();
        }
        assert!(s.be.rooms.iter().all(|r| !r.is_empty()), "a and b run");
        stop_a.store(true, Relaxed);
        run(&mut s);
        let (a, fa) = collect(&rx_a);
        assert_eq!(fa, Finish::Stopped);
        assert!(!a.is_empty() && a.len() < 100 && a[..] == reference(&prompt(1, 10), a.len())[..]);
        assert_eq!(collect(&rx_b), (reference(&prompt(2, 10), 20), Finish::Length));
        assert_eq!(collect(&rx_c), (Vec::new(), Finish::Stopped));
        assert_eq!(collect(&rx_d), (reference(&prompt(4, 10), 20), Finish::Length));
        assert_eq!(s.be.emptied, 3, "a, b and d emptied their slots; c never had one");
        assert!(s.be.rooms.iter().all(Vec::is_empty));
    }

    /// A prompt a slot cannot hold with a token after it ends with an error in words; the others run. A reply ends at the slot's end (the length: the slot full, and the token after it).
    #[test]
    fn a_slot_step_refuses_a_prompt_past_its_window() {
        let mut s = Sched::new(SlotFake::new(2, 64, 16), 2);
        let (big, _) = add(&mut s, prompt(1, 64), 4);
        let (ok, _) = add(&mut s, prompt(2, 60), 10);
        run(&mut s);
        let (none, e) = outcome(&big);
        assert!(none.is_empty() && e.as_ref().is_err_and(|m| m.contains("64 tokens")), "{e:?}");
        assert_eq!(collect(&ok), (reference(&prompt(2, 60), 5), Finish::Length));
    }

    /// Preemption on pages: where pages run out the newest sequence is the one sent back (it is resumed, the oldest never is), and every reply is still whole.
    #[test]
    fn the_newest_sequence_gives_its_pages_back() {
        let mut s = Sched::new(Fake::new(12, 16), 4);
        let mut subs = Vec::new();
        for k in 0..4u32 {
            let (tx, rx) = channel();
            let resumed = Arc::new(AtomicU32::new(0));
            s.submit(Submit {
                prompt: prompt(k + 1, 20),
                reply: reply(30),
                out: tx,
                abort: Arc::new(AtomicBool::new(false)),
                resumed: resumed.clone(),
                cached: Default::default(),
                created: Default::default(),
                scope: 0,
                pin: 0,
                priority: 0,
                key: 0,
                images: Vec::new(),
            });
            subs.push((rx, resumed));
        }
        run(&mut s);
        for (k, (rx, _)) in subs.iter().enumerate() {
            assert_eq!(collect(rx), (reference(&prompt(k as u32 + 1, 20), 30), Finish::Length));
        }
        let resumed: Vec<u32> = subs.iter().map(|(_, r)| r.load(Relaxed)).collect();
        assert!(s.stats.preempted > 0 && resumed[0] == 0, "{resumed:?}");
        assert!(resumed[3] >= resumed[1], "the newest goes back first: {resumed:?}");
    }

    /// Rooms that fill as their sequences grow: where the memory runs out the newest sequence gives its room back and runs again later, and every reply is still the one it has alone; a
    /// prompt that cannot fit even with nothing else running ends with an error in words, and the rest run.
    #[test]
    fn rooms_that_run_out_take_back_the_newest_and_every_reply_is_whole() {
        for (slots, budget) in [(4, 160), (8, 256), (8, 96)] {
            let mut f = SlotFake::new(slots, 512, 16);
            f.budget = Some(budget);
            let mut s = Sched::new(f, slots);
            let reqs: Vec<(Vec<u32>, usize)> = (0..10).map(|k| (prompt(k as u32 + 7, 5 + 7 * k), 20 + 3 * k)).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), rx) in reqs.iter().zip(&rx) {
                match outcome(rx) {
                    (got, Ok(f)) => assert_eq!((got, f), (reference(p, *n), Finish::Length), "budget {budget}"),
                    (_, Err(e)) => assert!(p.len() + n + 1 > budget && e.contains("fewer with nothing else running"), "budget {budget}: {e}"),
                }
            }
            assert!(s.stats.preempted > 0, "budget {budget}: the rooms ran out");
            assert!(s.be.held.iter().all(|&h| h == 0) && s.be.rooms.iter().all(Vec::is_empty));
        }
        let mut f = SlotFake::new(2, 512, 16);
        f.budget = Some(64);
        let mut s = Sched::new(f, 2);
        let (big, _) = add(&mut s, prompt(1, 100), 4);
        let (ok, _) = add(&mut s, prompt(2, 20), 8);
        run(&mut s);
        assert!(outcome(&big).1.is_err_and(|e| e.contains("100 tokens")));
        assert_eq!(collect(&ok), (reference(&prompt(2, 20), 8), Finish::Length));
    }

    /// One sequence alone on the executor's blocks, in pools of one sequence's (a full group of the context, a sliding group of its window and a chunk): a prompt of several windows
    /// runs to its reply, and so does a conversation's next turn that adds more than a chunk to the kept one, each pass reading every token from the block that holds it. (The room for a
    /// whole prompt held the sliding group's blocks of the prompt's last window, so its first pass found none: the sequence went back to wait and was let in again, without end. Gemma 4
    /// served to one user never answered a prompt of 4,000 tokens. In pools of two, the next turn's first pass read the window before it from blocks given back and taken again.)
    #[test]
    fn a_prompt_of_several_windows_runs_alone_in_a_pool_of_one_window() {
        for (slots, one_step) in [(1, false), (1, true), (2, true)] {
            // (a window of 64 tokens and a chunk of 32, as Gemma 4's 1,024 and 512)
            let mut f = SlotFake::paged(slots, 512, 32, 64);
            (f.one_step, f.keeps) = (one_step, true);
            let mut s = Sched::new(f, slots);
            let p1 = prompt(1, 300);
            let r1 = turn(&mut s, &p1, 8);
            assert_eq!(r1, reference(&p1, 8));
            let p2: Vec<u32> = [&p1[..], &r1[..], &prompt(2, 100)[..]].concat();
            assert_eq!(turn(&mut s, &p2, 8), reference(&p2, 8));
            assert_eq!((s.be.resumed.clone(), s.stats.preempted), (vec![(0, 307, 307)], 0), "the next turn went on in its slot");
            s.clear_cache().unwrap();
            let p = s.be.paged.as_ref().expect("paged");
            assert!((0..2).all(|g| p.free(g).0 == p.free(g).1), "every block back");
        }
    }

    /// A sequence alone that its step has no room for, for its next pass, ends at once with an error in words: sent back to wait, it was let in again to the same end, without end.
    /// (A step whose room for a prompt holds a sliding group's blocks of the prompt's last window, as `Pages::grow` gives them: its first pass has none.) The scheduler is idle then,
    /// and the next request is answered.
    #[test]
    fn a_sequence_that_cannot_grow_alone_ends_with_an_error() {
        let mut f = SlotFake::paged(1, 512, 32, 64);
        f.jumps = true;
        let mut s = Sched::new(f, 1);
        let (rx, _) = add(&mut s, prompt(1, 300), 8);
        for _ in 0..3 {
            if !s.idle() {
                s.tick().unwrap();
            }
        }
        assert!(s.idle() && s.stats.preempted == 0, "{} preempted", s.stats.preempted);
        assert!(outcome(&rx).1.is_err_and(|e| e.contains("fewer with nothing else running")));
        let p = prompt(2, 50);
        assert_eq!(turn(&mut s, &p, 8), reference(&p, 8));
    }

    // ---- preemption by swapping (R4d) ----------------------------------------------------------------------------------------------------------------------------------------------------------------

    /// Ten requests on rooms that run out (each fits alone), swapped as `mode` says: the replies, the prompt tokens the model ran, and the scheduler's figures, the slots and the host's area
    /// checked empty at the end.
    fn squeezed(slots: usize, budget: usize, mode: SwapMode, set: impl Fn(&mut SlotFake)) -> (Vec<(Vec<u32>, usize)>, Vec<(Vec<u32>, Finish)>, usize, Stats) {
        let mut f = SlotFake::new(slots, 512, 16);
        (f.budget, f.host_room) = (Some(budget), 1 << 20);
        set(&mut f);
        let mut s = Sched::new(f, slots).swapping(mode).overlapping(true);
        let reqs: Vec<(Vec<u32>, usize)> = (0..10).map(|k| (prompt(k as u32 + 7, 5 + 7 * k), 20 + 3 * k)).collect();
        assert!(reqs.iter().all(|(p, n)| p.len() + n < budget), "a request that does not fit alone");
        let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
        run(&mut s);
        let got = rx.iter().map(collect).collect();
        let f = &s.be;
        assert!(f.held.iter().all(|&h| h == 0) && f.rooms.iter().all(Vec::is_empty) && f.loading.iter().all(|&l| l == 0));
        assert!(f.host.is_empty() && s.store.images() == 0, "copies left in the host store");
        // (each sequence copied back whose reply had begun is told to the step with what it wrote)
        assert!(f.replied <= s.stats.swapped as usize && (f.replied > 0 || mode != SwapMode::Always), "{} told of {} swapped", f.replied, s.stats.swapped);
        assert_eq!(s.available(), slots);
        (reqs, got, f.ran, s.stats)
    }

    /// R4b's deterministic capacity on the made-up model, with values that never compress (every page raw, a slab each) and slabs for one sequence's pages and a pass
    /// more: an admitted request is never refused for its values. Where the slabs run short the newest sequence is paused (swapped, or run again from its tokens), no page
    /// is written without a slab, and every reply is the reply alone, token for token.
    #[test]
    fn incompressible_values_pause_the_newest_and_fail_no_request() {
        for (slots, mode) in [(8, SwapMode::Always), (8, SwapMode::Never), (4, SwapMode::ByCost), (3, SwapMode::Always)] {
            let (window, chunk) = (512usize, 16usize);
            let mut f = SlotFake::new(slots, window, chunk);
            (f.slabs, f.host_room) = (Some(window / PAGE + crate::dynamic::pages::pages_written(0, chunk) + 1), 1 << 20);
            let mut s = Sched::new(f, slots).swapping(mode);
            let reqs: Vec<(Vec<u32>, usize)> = (0..10).map(|k| (prompt(k as u32 + 3, 30 + 9 * k), 60 + 11 * k)).collect();
            let rx: Vec<_> = reqs.iter().map(|(p, n)| add(&mut s, p.clone(), *n).0).collect();
            run(&mut s);
            for ((p, n), r) in reqs.iter().zip(&rx) {
                assert_eq!(collect(r), (reference(p, *n), Finish::Length), "{slots} slots, {mode:?}");
            }
            assert_eq!(s.be.voided, 0, "{slots} slots, {mode:?}: pages written with no slab");
            assert!(s.stats.preempted > 0, "{slots} slots, {mode:?}: no sequence paused for the slabs");
            assert!(s.be.raw.iter().all(|&r| r == 0), "slabs left held");
        }
    }

    /// The acceptance of R4d on the made-up model: where the rooms run out, the sequences sent back are swapped to the host and copied back, and every reply is the reply alone, token for
    /// token; no prompt token is run twice (recompute-only runs the ones sent back again).
    #[test]
    fn swapped_sequences_go_on_with_the_tokens_they_have_alone() {
        // (and where steps are launched before the one before lands: a sequence of the step in flight that is swapped has that step land first)
        for (slots, budget, ahead) in [(4, 160, false), (8, 256, false), (8, 128, false), (2, 128, false), (4, 160, true), (8, 128, true), (2, 128, true)] {
            let launched = |f: &mut SlotFake| {
                if ahead {
                    (f.one_step, f.batch, f.overlap) = (true, slots, true);
                }
            };
            let (reqs, got, ran, st) = squeezed(slots, budget, SwapMode::Always, launched);
            for ((p, n), g) in reqs.iter().zip(&got) {
                assert_eq!(g, &(reference(p, *n), Finish::Length), "{slots} slots, budget {budget}, launched ahead {ahead}");
            }
            let prompts: usize = reqs.iter().map(|(p, _)| p.len()).sum();
            // (every one that held tokens: one sent back before its first chunk has nothing to copy, nor to run again)
            assert!(st.swapped > 0, "{slots} slots, budget {budget}, launched ahead {ahead}: {} sent back, none swapped", st.preempted);
            assert_eq!(ran, prompts, "{slots} slots, budget {budget}, launched ahead {ahead}: prompt tokens run again");
            let (_, again, ran_again, st_again) = squeezed(slots, budget, SwapMode::Never, launched);
            assert_eq!(again, got);
            assert!(st_again.preempted > 0 && st_again.swapped == 0 && ran_again > prompts, "recompute ran {ran_again} prompt tokens, swap {ran}");
        }
    }

    /// Each sequence sent back is swapped where its bytes over the link, out and back, cost less than its tokens' recompute at the rate the prompt passes ran at, and run again where they cost
    /// more; every reply whole either way. (The two rates are a million times apart, so the choice does not turn on the test's timings.)
    #[test]
    fn the_cheaper_way_back_is_chosen_for_each_sequence() {
        for (link, swaps) in [(1e15, true), (1.0, false)] {
            let (reqs, got, _, st) = squeezed(4, 160, SwapMode::ByCost, |f| f.link = link);
            for ((p, n), g) in reqs.iter().zip(&got) {
                assert_eq!(g, &(reference(p, *n), Finish::Length));
            }
            assert!(st.preempted > 0 && st.pass_tokens > 0 && st.pass_ns > 0);
            assert_eq!(st.swapped > 0, swaps, "link {link} B/s: {} sent back, {} swapped", st.preempted, st.swapped);
        }
    }

    /// #569: a sequence swapped for room is an image in the host store, the one store of KV pages off the GPU (the host tier's blocks are its other form): the
    /// step copies the sequence into the bytes the store holds for it and back out of them. At every round the store holds an image for each sequence that
    /// waits swapped or is being copied back and no other, within its one limit; each is let go once its copy back is done (or its request stopped), and every
    /// reply is the reply alone. The pauses of the sequences sent back are counted, each to its next token.
    #[test]
    fn a_swapped_sequence_is_an_image_in_the_one_host_store() {
        for polls in [0, 3] {
            let mut f = SlotFake::new(4, 512, 16);
            (f.budget, f.host_room, f.load_polls) = (Some(160), 1 << 20, polls);
            let mut s = Sched::new(f, 4).swapping(SwapMode::Always);
            assert!(s.store.holds_images() && s.store.whole_limit() == (1u64 << 20) * 1000 && s.store.limit() == 0);
            let rx: Vec<_> = (0..6).map(|k| add(&mut s, prompt(k + 3, 30), 40).0).collect();
            let (mut most, mut guard) = (0, 0);
            while !s.idle() {
                s.tick().unwrap();
                let held = s.waiting.iter().filter(|w| w.swapped.is_some()).count() + s.loading.len();
                assert_eq!(s.store.images(), held, "images in the store against sequences off the GPU");
                assert!(s.store.held() + s.store.image_bytes() <= s.store.whole_limit());
                most = most.max(held);
                guard += 1;
                assert!(guard < 100_000, "the scheduler does not finish");
            }
            for (k, r) in rx.iter().enumerate() {
                assert_eq!(collect(r), (reference(&prompt(k as u32 + 3, 30), 40), Finish::Length));
            }
            assert!(most > 0 && s.stats.swapped > 0 && s.store.images() == 0 && s.be.host.is_empty(), "polls {polls}");
            assert!(s.stats.paused > 0 && s.stats.paused_most_ns > 0 && s.stats.paused_ns >= s.stats.paused_most_ns);
        }
        // a scheduler that goes while sequences are swapped lets their images go: the step lent to it holds none after, and none is copied back
        let mut f = SlotFake::new(4, 512, 16);
        (f.budget, f.host_room, f.load_polls) = (Some(160), 1 << 20, 3);
        {
            let mut s = Sched::new(&mut f as &mut dyn ModelStep, 4).swapping(SwapMode::Always);
            let _rx: Vec<_> = (0..6).map(|k| add(&mut s, prompt(k + 3, 30), 40).0).collect();
            let mut guard = 0;
            while s.store.images() == 0 {
                s.tick().unwrap();
                guard += 1;
                assert!(guard < 10_000, "nothing swapped");
            }
        }
        assert!(f.tickets > 0 && f.host.is_empty() && f.copying.iter().all(|&c| c == 0));
    }

    /// A host area too small for every sequence sent back: those it cannot take are run again from their tokens, and every reply is still whole.
    #[test]
    fn a_full_swap_area_sends_the_rest_back_to_recompute() {
        let (reqs, got, ran, st) = squeezed(8, 128, SwapMode::Always, |f| f.host_room = 40);
        for ((p, n), g) in reqs.iter().zip(&got) {
            assert_eq!(g, &(reference(p, *n), Finish::Length));
        }
        assert!(st.swapped > 0 && st.swapped < st.preempted, "{} sent back, {} swapped", st.preempted, st.swapped);
        assert!(st.swap_no_room > 0 && st.swapped + st.swap_no_room <= st.preempted, "{} sent back, {} without room", st.preempted, st.swap_no_room);
        assert!(ran > reqs.iter().map(|(p, _)| p.len()).sum::<usize>());
    }

    /// A copy back takes a while (`swap_ready` says no for a few polls): the sequence steps only once it is done, and the others' steps go on meanwhile.
    #[test]
    fn a_sequence_copied_back_steps_once_its_copy_is_done() {
        let (reqs, got, _, st) = squeezed(4, 160, SwapMode::Always, |f| f.load_polls = 3);
        for ((p, n), g) in reqs.iter().zip(&got) {
            assert_eq!(g, &(reference(p, *n), Finish::Length));
        }
        assert!(st.swapped > 0);
        let mut f = SlotFake::new(4, 512, 16);
        (f.budget, f.host_room, f.load_polls) = (Some(160), 1 << 20, 3);
        let mut s = Sched::new(f, 4).swapping(SwapMode::Always);
        let rx: Vec<_> = (0..6).map(|k| add(&mut s, prompt(k + 3, 30), 40).0).collect();
        run(&mut s);
        for (k, r) in rx.iter().enumerate() {
            assert_eq!(collect(r), (reference(&prompt(k as u32 + 3, 30), 40), Finish::Length));
        }
        assert!(s.stats.swapped > 0 && s.be.beside_copies > 0, "no step ran while a copy back was in flight");
    }

    /// A request stopped while its sequence is swapped (waiting, or being copied back) lets its copy go; the others' replies are whole and the host's area is empty at the end.
    #[test]
    fn a_request_stopped_while_swapped_lets_its_copy_go() {
        for polls in [0, 50] {
            let mut f = SlotFake::new(2, 512, 16);
            (f.budget, f.host_room, f.load_polls) = (Some(64), 1 << 20, polls);
            let mut s = Sched::new(f, 2).swapping(SwapMode::Always);
            let (ra, _) = add(&mut s, prompt(1, 20), 30);
            let (rb, stop_b) = add(&mut s, prompt(2, 20), 30);
            let mut guard = 0;
            while s.stats.swapped == 0 {
                s.tick().unwrap();
                guard += 1;
                assert!(guard < 1000, "nothing swapped");
            }
            stop_b.store(true, Relaxed);
            run(&mut s);
            assert_eq!(collect(&ra), (reference(&prompt(1, 20), 30), Finish::Length));
            let (b, fb) = collect(&rb);
            assert_eq!(fb, Finish::Stopped);
            assert!(b.len() < 30 && b[..] == reference(&prompt(2, 20), b.len())[..]);
            assert!(s.be.host.is_empty() && s.store.images() == 0 && s.be.loading.iter().all(|&l| l == 0) && s.be.rooms.iter().all(Vec::is_empty));
        }
    }
}
