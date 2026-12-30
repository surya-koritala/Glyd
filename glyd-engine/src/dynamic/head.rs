//! A draft head of the model itself on the executor (`kinds::MtpHead`, `lower::draft_head`: Qwen3.8-Flash-Next's MTP layer of the model's streams, GLM-5.3's
//! of DeepSeek-V3's joined form): a draft part whose input is the model's state of a row and the token after it (`Op::MtpIn`), its blocks the model's kinds,
//! its keys and values in rings after the model's, the model's own LM head. A head's row at position p reads the model's state at p (its last streams, or
//! its final normed hidden state: `state`) and the token at p + 1, and drafts the token at p + 2; its own state after its blocks is the next draft's input.
//!
//! The head runs a row behind the model: after each prompt chunk, on the chunk's rows whose next token is known (the row the last chunk left waiting, then this
//! chunk's but its last, which waits in the head's Hid for the token the model picks); a drafting round (`spec_round_head`) gives the waiting row that token
//! (or takes the draft the head made after the last round), drafts on its own streams, has the model check the drafts in one verify pass (each row as its
//! step: `Dyn::verify_rows`, the states gone back to after the rows kept: `Dyn::rewind`), and runs the head again on the kept rows' streams, its rows at those
//! positions in place of its drafts' (what its caches held past them is written again before a row reads it).
//!
//! A model split across GPUs (src/dynamic/split.rs) drafts with the head on its last stage, which holds the model's last state, its LM head and the embedding
//! the head reads: the same steps, a round's in its parts (`stage_chunk`, `stage_drafts`, every stage's verify pass and rewind, `stage_head_again`).

use super::drawn::Guess;
use super::{copy_d2d_async, copy_d2h_async, Draft, Dyn, HeadLast, IdxKeys, IdxPick, ModelDesc, MtpFront, Op, Slot};
use crate::ffi::{err, Error, Result};

/// One pass of the head as `Dyn::trace_head` keeps it: the position of its first row, each row's token (the one after the model's row it continues), the
/// state each row read (bf16, [rows, the state's width]: `state`), its experts' choices ([rows, k], the router's order; empty where the block leaves none),
/// its indexers' picks (`mla::PickTrace`, a latent attention's with an indexer), how many of its first rows its attention over an indexer's picks read as a prompt's that
/// read every token (`Dyn::whole_rows`), where that is all of them the last row's logits with every row reading its picks instead, the last row's logits and its draft.
#[derive(Clone, Debug)]
pub struct HeadPass {
    pub pos: usize,
    pub tokens: Vec<u32>,
    pub streams: Vec<u16>,
    pub routes: Vec<i64>,
    pub k: usize,
    pub picks: Vec<super::PickTrace>,
    pub whole: usize,
    pub by_picks: Option<Vec<f32>>,
    pub logits: Vec<f32>,
    pub draft: u32,
}

/// A block draft head's pass as `Dyn::trace_block` keeps it (`MtpFront::Block`, DSpark's): its context of rows the model kept (their first position, tokens and
/// taps, bf16 [rows, the taps' width]), or a block (the anchor's position and token, its drafts, each draft's logits with the Markov head's, and
/// each of its blocks of experts' choices of the block's rows: (its layer, [rows, k]); of a block draft model of its own checkpoint, its rows' logits by the model's
/// head alone, and each row's candidates with their scores after the token before them, where it chooses among pairs).
#[derive(Clone, Debug)]
pub enum BlockTrace {
    Context { pos: usize, tokens: Vec<u32>, taps: Vec<u16> },
    Block { pos: usize, anchor: u32, drafts: Vec<u32>, logits: Vec<Vec<f32>>, scores: Vec<Vec<(u32, f32)>>, routes: Vec<(usize, Vec<i64>)> },
}

/// A block draft head's front (`MtpFront::Block`): its block, noise token, Markov matrices and rank; None for another head.
fn block_of(h: &ModelDesc) -> Option<(usize, u32, (usize, usize), usize)> {
    match h.first {
        Op::MtpIn { front: MtpFront::Block { block, noise, markov, rank }, .. } => Some((block, noise, markov, rank)),
        _ => None,
    }
}

/// Whether a draft head drafts a block of tokens in one pass: DSpark's (`block_of`), or a block draft model's of its own checkpoint (src/dynamic/block.rs).
pub(super) fn by_blocks(h: &ModelDesc) -> bool {
    block_of(h).is_some() || super::block::front(h).is_some()
}

/// The slot of the state a draft head's row continues, the model's and the head's own alike: the residual streams (a head of the model's streams), or the
/// final normed hidden state (a joined head: its final norm's output, which the LM head reads). Of a block draft model of its own checkpoint, what the model
/// leaves for its context (`Op::Tap`). Of a draft model that reads the model's rings (`reads_rings`) the model's: the normed state.
pub(super) fn state(h: &ModelDesc) -> Slot {
    match h.first {
        _ if super::block::front(h).is_some() => Slot::Blk,
        Op::DraftIn { .. } => Slot::H,
        _ if joined(h) => Slot::H,
        _ => Slot::S,
    }
}

/// Where a pass of the draft head or draft model `h` over `rows` rows leaves the state its next guesses go on from: the slot, and in it the row of each row `ask` that was asked for a guess, in order.
/// `brief`: the pass moved those rows to its first, with all that is left at them.
pub(super) fn left(h: &ModelDesc, rows: usize, ask: &[usize], brief: bool) -> (Slot, Vec<usize>) {
    let k = ask.len();
    match h.post {
        // (a state projected back to the model's width is written for the rows asked for alone, from the first row on, where the next pass reads it)
        Some(_) => (Slot::Hid, (0..k).collect()),
        None if brief => (state(h), (0..k).collect()),
        // (the final normed state is what the logits are made from, and moves with it to the pass's last rows)
        None if joined(h) => (state(h), (rows - k..rows).collect()),
        // (the residual streams stay at the rows they were made at)
        None => (state(h), ask.to_vec()),
    }
}

/// Whether `h` is a draft model with no keys of its own: its rows each go on from the model's state at a token (`Op::DraftIn`), and each of its attentions reads a ring of the model's, which holds the
/// rows up to that token, and writes none. So all its guesses after a token are asked at one position and read the same keys, and a row no guess is asked at is nothing to it.
pub(crate) fn reads_rings(h: &ModelDesc) -> bool {
    let reads = |op: &Op| super::op_rides(op) && op.states().is_empty() && if let Op::Attn(a) = op { !a.writes && !a.two_sided } else { true };
    matches!(h.first, Op::DraftIn { .. }) && h.rings.is_empty() && h.layers.iter().flatten().all(reads)
}

/// Whether an operation of the head or draft model `h` reads rows the host stages for a pass from its tokens (an n-gram embedding's, `Dyn::ngram_last`, `Dyn::ngram_gather`). None of a head that
/// follows a server's sequences does: such an operation keeps the last tokens of a sequence, and a head with a state of its own follows none (`Dyn::head_follows`). So a pass of one that does not is
/// given its tokens' embeddings and nothing else (`Dyn::embed_head`).
pub(super) fn reads_staged(h: &ModelDesc) -> bool {
    h.layers.iter().flatten().chain([&h.first]).any(|op| matches!(op, Op::NgramRows(_)))
}

/// Whether a draft head's description is of the joined form (`MtpFront::Joined`).
pub(super) fn joined(h: &ModelDesc) -> bool {
    matches!(h.first, Op::MtpIn { front: MtpFront::Joined { .. }, .. })
}

/// Whether a draft head's rows are each a token's of the model, which go on from the state the model left at it: a head of either form, not a block head.
pub(super) fn by_rows(h: &ModelDesc) -> bool {
    matches!(h.first, Op::MtpIn { front: MtpFront::Joined { .. } | MtpFront::Streams { .. }, .. })
}

/// The final norm of `d` as the last operation of its last layer, on every row of a pass into H, where the description leaves it to the LM head's rows
/// (`ModelDesc::final_norm`, whose arithmetic `Op::NormAdd` is): the state a joined head reads is every row's (`state`), the model's and the head's own.
pub(super) fn norm_rows(d: &mut ModelDesc) {
    if let (Some((w, y, plus1)), Some(last)) = (d.final_norm, d.layers.last_mut()) {
        last.push(Op::NormAdd { y, w, plus1 });
        d.final_norm = None;
    }
}

/// A joined head's description as a model of its own, whose passes take the rows of several sequences as any model's do: its front in operations of a row
/// each, the embedding's norm, the state's (which the caller writes to Hid's rows before a pass) and the product of the two side by side, before its blocks.
#[cfg(feature = "dev")]
pub(super) fn alone(mut h: ModelDesc) -> Result<ModelDesc> {
    let Op::MtpIn { norm_embed, norm_hidden, front: MtpFront::Joined { eh, norm: weight } } = h.first else {
        return err(format!("{}: a head alone is of the joined form", h.family));
    };
    norm_rows(&mut h);
    let eps = h.eps;
    h.widths[Slot::Blk as usize] = 2 * h.hidden;
    h.first = Op::RmsNorm { x: Slot::X, w: norm_embed, y: Slot::X, weight, eps };
    let front = [
        Op::Tap { at: 0, of: 2, mixed: false },
        Op::RmsNorm { x: Slot::Hid, w: norm_hidden, y: Slot::X, weight, eps },
        Op::Tap { at: 1, of: 2, mixed: false },
        Op::Linear { w: eh, x: Slot::Blk, y: Slot::X, name: "draft head: input" },
    ];
    h.layers.first_mut().ok_or_else(|| Error("a draft head of no layers".into()))?.splice(0..0, front);
    Ok(h)
}

/// Whether a draft head's description `h` runs beside the model's `big`: the model's width, vocabulary and streams (a block draft model of its own checkpoint has one, whatever the model's: its
/// context is one row of them, `Op::Tap`), its rotary tables the model's (it names them by index), no per-sequence state (its caches are rings), every ring an operation of it names one it holds.
pub(super) fn fits(big: &ModelDesc, h: &ModelDesc) -> Result<()> {
    let streams = if super::block::front(h).is_some() { 1 } else { big.streams() };
    if (h.hidden, h.vocab, h.streams()) != (big.hidden, big.vocab, streams) {
        return err(format!(
            "{}: a width of {}, a vocabulary of {} and {} streams beside a model of {}, {} and {}",
            h.family,
            h.hidden,
            h.vocab,
            h.streams(),
            big.hidden,
            big.vocab,
            streams
        ));
    }
    // (a block draft model of its own checkpoint: its rotary tables are after the model's, `block::shift_ropes`)
    if super::block::front(h).is_some() && h.states.is_empty() {
        return Ok(());
    }
    if !h.states.is_empty() || h.ropes.len() > big.ropes.len() || h.ropes.iter().zip(&big.ropes).any(|(a, b)| format!("{a:?}") != format!("{b:?}")) {
        return err(format!("{}: per-sequence states, or rotary tables that are not the model's", h.family));
    }
    Ok(())
}

/// The rings `d`'s operations name moved `by` places (a draft head's after the model's): its attention's, its indexer's keys and pools, a latent attention's
/// latents and its indexer's keys, a compressed attention's window (its context's keys too). An operation of another ring kind is refused.
pub(super) fn shift_rings(d: &mut ModelDesc, by: usize) -> Result<()> {
    let family = d.family;
    let moved = |k: &mut IdxKeys| match k {
        IdxKeys::Ring(r) | IdxKeys::Entries(r) | IdxKeys::Pools(r) | IdxKeys::BlockMax { ring: r, .. } | IdxKeys::Regions { ring: r, .. } => *r += by,
        IdxKeys::Dash { ring, keys, .. } => (*ring, *keys) = (*ring + by, *keys + by),
    };
    for op in std::iter::once(&mut d.first).chain(d.layers.iter_mut().flatten()).chain(d.context.iter_mut()) {
        match op {
            Op::Attn(a) => a.ring += by,
            Op::Mla(a) => {
                a.ring += by;
                if let super::MlaIn::Borrowed { from } = &mut a.input {
                    *from += by;
                }
                for p in a.indexer.as_mut().map(|x| &mut x.pick).into_iter().chain(a.lent.as_mut()) {
                    moved(&mut p.keys);
                }
            }
            Op::IdxMean { keys, pools, .. } => (*keys, *pools) = (*keys + by, *pools + by),
            Op::IdxRegions(x) => (x.keys, x.sums) = (x.keys + by, x.sums + by),
            Op::IdxDash(x) => (x.keys, x.sums) = (x.keys + by, x.sums + by),
            Op::IdxPick(IdxPick { keys: IdxKeys::Dash { ring, keys, .. }, .. }) => (*ring, *keys) = (*ring + by, *keys + by),
            Op::IdxPick(IdxPick { keys: IdxKeys::Pools(r) | IdxKeys::BlockMax { ring: r, .. } | IdxKeys::Regions { ring: r, .. }, .. }) => *r += by,
            Op::CompKv { ring, .. } | Op::CompAttn { ring, cache: None, .. } => *ring += by,
            op if !op.rings().is_empty() => return err(format!("{family}: a draft head's {} names rings of a kind not moved", super::rows::op_name(op))),
            _ => {}
        }
    }
    Ok(())
}

/// The model `d`'s taps for its block draft head (`kinds::DSpark::targets` of the description `kinds`), the k-th target's in its place of Blk (`Op::Tap`): the
/// mean of the streams the target layer leaves (`DSpark::after`: DeepSeek-V4's; `block::taps`), or of those its attention collapses, after an n-gram block
/// before it (DeepSeek-V4.1's). A target past the model's layers, or a layer of no attention on the streams, is refused.
pub(super) fn tap(d: &mut ModelDesc, kinds: &crate::runtime::describe::Described) -> Result<()> {
    let ds = kinds.desc.mtp.first().and_then(|h| h.dspark.as_ref()).ok_or_else(|| Error(format!("{}: taps for a draft head of no DSpark form", d.family)))?;
    if ds.after {
        return super::block::taps(d, &ds.targets, false);
    }
    let of = ds.targets.len();
    for (at, &l) in ds.targets.iter().enumerate() {
        let layers = d.layers.len();
        let ops = d.layers.get_mut(l).ok_or_else(|| Error(format!("{}: a draft head's target layer {l}, past the model's {layers}", d.family)))?;
        let i = ops
            .iter()
            .position(|op| matches!(op, Op::StreamsPre { .. }))
            .ok_or_else(|| Error(format!("{}: layer {l}'s input is no streams' mix", d.family)))?;
        ops.insert(i, Op::Tap { at, of, mixed: false });
    }
    d.widths[Slot::Blk as usize] = of * d.hidden;
    Ok(())
}

impl Dyn {
    /// A draft's part of a prompt chunk the model just ran (its `tokens` from position `start`; `last`: the prompt's last chunk): a draft model's first input,
    /// the hidden state of the prompt's last row; a draft head's rows whose next token is known (the row the last chunk left waiting, this chunk's but its
    /// last), its last row then waiting in the head's Hid.
    ///
    /// # Safety
    /// The model's slots hold the chunk's rows (its pass just ran on the engine's stream).
    pub(super) unsafe fn draft_after_chunk(&self, start: usize, tokens: &[u32], last: bool) -> Result<()> {
        let Some(dr) = &self.draft else { return Ok(()) };
        let n = tokens.len();
        let Some(hs) = &dr.head else {
            if last {
                // (the draft model's first input: the hidden state of the prompt's last position)
                self.kern.copy_row(self.dev.stream, self.big.slot(Slot::H), n as i32 - 1, self.big.d.hidden as i32, dr.p.slot(Slot::Hid))?;
            }
            return Ok(());
        };
        if n == 0 {
            return Ok(());
        }
        // (a block head: its context of the chunk's rows, every one's next token known or not)
        if by_blocks(&dr.p.d) {
            return self.head_context(dr, start, tokens);
        }
        let (s, w, at) = (self.dev.stream, dr.p.d.width(Slot::Hid) * 2, self.big.slot(state(&dr.p.d)));
        let pend = hs.pending.take();
        if pend.is_some_and(|p| p + 1 != start) {
            return err(format!("a draft head's row at {pend:?} waits, where the chunk begins at {start}"));
        }
        let first = pend.is_some() as usize;
        let next: Vec<u32> = pend.map(|_| tokens[0]).into_iter().chain(tokens[1..].iter().copied()).collect();
        if !next.is_empty() {
            copy_d2d_async(dr.p.slot(Slot::Hid) + (first * w) as u64, at, (n - 1) * w, s)?;
            self.head_pass(dr, pend.unwrap_or(start), &next)?;
        }
        copy_d2d_async(dr.p.slot(Slot::Hid), at + ((n - 1) * w) as u64, w, s)?;
        hs.pending.set(Some(start + n - 1));
        Ok(())
    }

    /// The head on the rows whose streams are in its Hid (row 0 on), at positions `pos`.., each with the token after the model's row it continues (`next`): the
    /// last row's draft (and the pass kept as the head's last, `HeadState::last`).
    ///
    /// # Safety
    /// The head's Hid holds `next.len()` rows of streams (copies on the engine's stream queued before this).
    pub(super) unsafe fn head_pass(&self, dr: &Draft, pos: usize, next: &[u32]) -> Result<u32> {
        let hs = dr.head.as_ref().ok_or_else(|| Error("a head's pass on a draft model".into()))?;
        let (m, s) = (next.len(), self.dev.stream);
        // (a head that follows a scheduler's sequences has room for a step's rows alone behind its attention: `Dyn::follow_room`)
        let room = if self.follows.as_ref().is_some_and(super::follow::Follows::is_brief) { dr.p.tok.bytes / 4 } else { self.chunk };
        if m == 0 || m > room {
            return err(format!("a draft head's pass of {m} rows, where it has room for {room}"));
        }
        self.dev.sync()?;
        self.pos.write(0, &(0..m).map(|i| (pos + i) as i32).collect::<Vec<i32>>())?;
        self.start.set(pos);
        let traced = hs.trace.borrow().is_some();
        let mut streams = Vec::new();
        if traced {
            streams = vec![0u16; m * dr.p.d.width(Slot::Hid)];
            copy_d2h_async(streams.as_mut_ptr() as *mut _, dr.p.slot(Slot::Hid), streams.len() * 2, s)?;
        }
        let pp = self.pos.ptr;
        // (a traced pass whose rows all read every token without a pick runs once before with every row reading its picks: the same tokens, so the same logits to the last bits. The pass
        // proper then writes all of it again)
        let mut by_picks = None;
        if let Some(r) = self.picks.as_ref().filter(|_| traced && self.whole_rows(&dr.p, m) == m) {
            let whole = r.whole.replace(0);
            let run = self.embed(next).and_then(|_| self.forward(&dr.p, m, (pp, pp), 1)).and_then(|_| self.dev.sync());
            r.whole.set(whole);
            run?;
            let mut l = vec![0f32; dr.p.d.vocab];
            dr.p.logits.read(0, &mut l)?;
            by_picks = Some(l);
        }
        self.embed(next)?;
        // (a traced pass records its indexers' picks apart from any the model's passes record)
        let others = traced.then(|| self.pick_trace.replace(Some(Vec::new())));
        let took = || self.picks.as_ref().map_or(0, |r| r.took.get());
        let before = took();
        let run = self.forward(&dr.p, m, (pp, pp), 1);
        let picks = others.map_or(Vec::new(), |o| self.pick_trace.replace(o).unwrap_or_default());
        run?;
        // (the first guess is of the token after the next one)
        let token = pos + m + 1;
        self.draw_guesses(dr, &[Guess { slot: self.seq, token, row: 0, nth: Some(token.saturating_sub(self.n + 1)), many: 1 }], 0)?;
        copy_d2h_async(self.host.ptr, dr.p.tok.ptr, 4, s)?;
        self.dev.sync()?;
        let draft = *(self.host.ptr as *const i32) as u32;
        hs.last.set(Some(HeadLast { pos: pos + m - 1, row: m - 1, token: next[m - 1], draft }));
        if traced {
            let k = dr.p.moe.first().and_then(|b| b.top_k()).unwrap_or(0);
            let mut routes = vec![0i64; m * k];
            if let (true, Some(sc)) = (k > 0, self.moe_sc.get()) {
                sc.ids.read(0, &mut routes)?;
            }
            let mut logits = vec![0f32; dr.p.d.vocab];
            dr.p.logits.read(0, &mut logits)?;
            if let Some(t) = hs.trace.borrow_mut().as_mut() {
                t.push(HeadPass { pos, tokens: next.to_vec(), streams, routes, k, picks, whole: took() - before, by_picks, logits, draft });
            }
        }
        Ok(draft)
    }

    /// The draft head's passes run between `trace_head(true)` and `trace_head(false)`, which returns them (`HeadPass`); none where the engine has no draft head.
    /// A block head's are `trace_block`'s, which this turns on and off with them.
    pub fn trace_head(&self, on: bool) -> Vec<HeadPass> {
        let Some(hs) = self.draft.as_ref().and_then(|d| d.head.as_ref()) else { return Vec::new() };
        *hs.blocks.borrow_mut() = on.then(Vec::new);
        std::mem::replace(&mut *hs.trace.borrow_mut(), on.then(Vec::new)).unwrap_or_default()
    }

    /// A block draft head's passes (its contexts and its blocks: `BlockTrace`) run since `trace_head(true)` (which begins them again), taken (the trace goes on
    /// where it was on).
    pub fn trace_block(&self) -> Vec<BlockTrace> {
        let Some(hs) = self.draft.as_ref().and_then(|d| d.head.as_ref()) else { return Vec::new() };
        hs.blocks.borrow_mut().as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// A block draft head's context of the rows the model's last pass ran (`tokens` from position `start`; their taps, Blk's first rows): its operations on
    /// them (`ModelDesc::context`), each layer's keys of main_x into its window at the rows' positions. The context then holds the positions to `start` +
    /// the rows; a row at a position past what it holds is an error (a pass the head did not see).
    ///
    /// # Safety
    /// The model's Blk holds the rows' taps (its pass ran on the engine's stream).
    pub(super) unsafe fn head_context(&self, dr: &Draft, start: usize, tokens: &[u32]) -> Result<()> {
        let hs = dr.head.as_ref().ok_or_else(|| Error("a block head's context on a draft model".into()))?;
        let (n, s) = (tokens.len(), self.dev.stream);
        if n == 0 {
            return Ok(());
        }
        if start > hs.ctx.get() || n > self.chunk {
            return err(format!("a block draft head's context of {n} rows at {start}, where it holds {} positions and a chunk {}", hs.ctx.get(), self.chunk));
        }
        let w = dr.p.d.width(Slot::Hid);
        self.dev.sync()?;
        self.pos.write(0, &(start..start + n).map(|x| x as i32).collect::<Vec<i32>>())?;
        copy_d2d_async(dr.p.slot(Slot::Hid), self.big.slot(Slot::Blk), n * w * 2, s)?;
        let pp = self.pos.ptr;
        for (i, op) in dr.p.d.context.iter().enumerate() {
            self.op(&dr.p, 0, i, op, n, (pp, pp))?;
        }
        self.gap_end()?;
        hs.ctx.set(start + n);
        if hs.blocks.borrow().is_some() {
            let mut taps = vec![0u16; n * w];
            copy_d2h_async(taps.as_mut_ptr() as *mut _, dr.p.slot(Slot::Hid), taps.len() * 2, s)?;
            self.dev.sync()?;
            if let Some(t) = hs.blocks.borrow_mut().as_mut() {
                t.push(BlockTrace::Context { pos: start, tokens: tokens.to_vec(), taps });
            }
        }
        Ok(())
    }

    /// A block draft head's drafts after `last` (the token after the cache's, at its position): one pass of the block, `last` then the noise tokens, its rows
    /// seeing each other (`Dyn::ahead`), each draft's logits by the model's LM head; then the Markov head's, one draft after another: the embedding of the token
    /// before it (`last`, then the draft before) by the Markov head's product added to its logits, the draft their largest. The first `k` of the block's.
    fn block_drafts(&self, dr: &Draft, last: u32, k: usize) -> Result<Vec<u32>> {
        let hs = dr.head.as_ref().ok_or_else(|| Error("a block head's drafts from a draft model".into()))?;
        let own = super::block::front(&dr.p.d);
        let block = own.map(|f| f.0).or_else(|| block_of(&dr.p.d).map(|b| b.0)).ok_or_else(|| Error("a block's drafts of a head of no block".into()))?;
        let (n0, s, vocab) = (self.n, self.dev.stream, dr.p.d.vocab);
        if hs.ctx.get() != n0 {
            return err(format!("a block draft head's context holds {} positions, where the sequence holds {n0} (a pass the head did not see?)", hs.ctx.get()));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        self.block_within(n0, block)?;
        if own.is_some() {
            let mut seen = hs.blocks.borrow().is_some().then(super::block::Seen::default);
            let drafts = self.flash_drafts(dr, last, k, seen.as_mut())?;
            if let (Some(t), Some(super::block::Seen { logits, scores })) = (hs.blocks.borrow_mut().as_mut(), seen) {
                t.push(BlockTrace::Block { pos: n0, anchor: last, drafts: drafts.clone(), logits, scores, routes: Vec::new() });
            }
            return Ok(drafts);
        }
        let (block, noise, (me, mh), rank) = block_of(&dr.p.d).ok_or_else(|| Error("a block's drafts of a head of no block".into()))?;
        let toks: Vec<u32> = std::iter::once(last).chain(std::iter::repeat_n(noise, block - 1)).collect();
        self.dev.sync()?;
        self.pos.write(0, &(n0..n0 + block).map(|x| x as i32).collect::<Vec<i32>>())?;
        self.start.set(n0);
        let traced = hs.blocks.borrow().is_some();
        if traced {
            *self.head_routes.borrow_mut() = Some(Vec::new());
        }
        // SAFETY: live buffers of the engine, sized for a chunk (the block is at most one); the head's slots are its own.
        let run = unsafe {
            self.embed(&toks)?;
            let pp = self.pos.ptr;
            self.ahead.set(true);
            let r = self.forward(&dr.p, block, (pp, pp), block);
            self.ahead.set(false);
            r
        };
        let routes = self.head_routes.borrow_mut().take().unwrap_or_default();
        run?;
        let (table, Some(markov)) = (&dr.p.mats[me], dr.p.mats.get(mh)) else { return err("a block head's Markov matrices are not loaded") };
        let crate::kern35::Mat::Dense(table, rows, cols) = table else { return err("a block head's Markov embedding is not a table held as it is") };
        if (*rows, *cols) != (vocab, rank) || dr.p.d.width(Slot::Proj) < rank {
            return err(format!(
                "a block head's Markov embedding of {rows}x{cols} (a row into Proj of {}), where its rank is {rank}",
                dr.p.d.width(Slot::Proj)
            ));
        }
        let bias = dr.p.logits.at(block, 1)?;
        let (mut drafts, mut prev, mut logits) = (Vec::with_capacity(k), last, Vec::new());
        for j in 0..k.min(block) {
            let row = dr.p.logits.at(j, 1)?;
            // SAFETY: the table's row `prev` (prev below the vocabulary: a token), the head's slots and its logits' rows (block + 1 of them); synchronized below.
            unsafe {
                copy_d2d_async(dr.p.slot(Slot::Proj), table.ptr + (prev as usize * rank * 2) as u64, rank * 2, s)?;
                self.lin_wide(markov, dr.p.slot(Slot::Proj), 1, bias, true)?;
                self.kern.logits_add(s, row, bias, vocab)?;
                self.kern.argmax_rows(s, row, vocab as i32, 1, dr.p.tok.ptr + (j * 4) as u64, dr.p.val.ptr + (j * 4) as u64)?;
                self.draw_guesses(dr, &[Guess { slot: self.seq, token: n0 + 1 + j, row: 0, nth: Some(j), many: 1 }], j)?;
                copy_d2h_async(self.host.ptr, dr.p.tok.ptr + (j * 4) as u64, 4, s)?;
            }
            self.dev.sync()?;
            // SAFETY: the pinned host buffer holds the token just copied (synchronized).
            prev = unsafe { *(self.host.ptr as *const i32) } as u32;
            if prev as usize >= vocab {
                return err(format!("a block head's draft {j}: token {prev} past the vocabulary"));
            }
            drafts.push(prev);
            if traced {
                let mut w = vec![0f32; vocab];
                dr.p.logits.read(j, &mut w)?;
                logits.push(w);
            }
        }
        if let Some(t) = hs.blocks.borrow_mut().as_mut() {
            t.push(BlockTrace::Block { pos: n0, anchor: last, drafts: drafts.clone(), logits, scores: Vec::new(), routes });
        }
        Ok(drafts)
    }

    /// Whether the engine drafts with a head of the model itself (`lower::draft_head`).
    pub fn drafts_with_head(&self) -> bool {
        self.draft.as_ref().is_some_and(|d| d.head.is_some())
    }

    /// A draft head's state forgotten (a new sequence: `reset`).
    pub(super) fn head_reset(&self) {
        if let Some(hs) = self.draft.as_ref().and_then(|d| d.head.as_ref()) {
            (hs.pending.set(None), hs.last.set(None), hs.ctx.set(0));
        }
    }

    /// One drafting round with a draft head: from `last` (the token after the cache's, not in it yet), the head's first draft (its waiting row given `last`, or
    /// the draft it made after `last` at the end of the round before), its next ones each from its own streams (`head_drafts`); the model checks `last` and the
    /// drafts in one verify pass (`verify_drafts`). The tokens returned (1 to k + 1) are what steps would give one by one; the cache then holds `last` and the
    /// kept drafts.
    pub(super) fn spec_round_head(&mut self, dr: &Draft, last: u32, sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        let n0 = self.n;
        if n0 == 0 {
            return err("spec_round before a prompt");
        }
        let k = dr.k.min(self.checked - 1).min(self.ctx.saturating_sub(n0 + 1));
        let k = self.guesses_that_fit(dr, k)?;
        self.tell_round(sampler.as_deref(), n0 + 1, k);
        let drafts = self.head_drafts(dr, last, k);
        self.tell_round(None, 0, 0);
        self.verify_drafts(dr, last, &drafts?, sampler)
    }

    /// How many of `k` guesses the head may make after the tokens the selected sequence holds, in a round of its own: all of them, but none where it guesses in blocks and has no room for a whole one
    /// (`Dyn::block_fits`). The round then runs the model's own row alone.
    fn guesses_that_fit(&mut self, dr: &Draft, k: usize) -> Result<usize> {
        let block = super::block::front(&dr.p.d).map(|f| f.0).or_else(|| block_of(&dr.p.d).map(|b| b.0));
        let Some(block) = block.filter(|_| k > 0) else { return Ok(k) };
        // (outside the scheduler's steps: what the pass before promised, then what the host tier is owed of the blocks taken, as `hold_blocks` has it)
        self.kv12_stepped();
        let fits = self.block_fits(self.seq, self.n, block)?;
        self.host_out()?;
        Ok(if fits { k } else { 0 })
    }

    /// The head's k drafts after `last`: its first from its waiting row given `last` (a prompt's last row), or the one it made after `last` at the end of the round
    /// before; each next from its own streams of the draft before, at the next position.
    fn head_drafts(&self, dr: &Draft, last: u32, k: usize) -> Result<Vec<u32>> {
        if by_blocks(&dr.p.d) {
            return self.block_drafts(dr, last, k);
        }
        let hs = dr.head.as_ref().ok_or_else(|| Error("a head's drafts from a draft model".into()))?;
        let (n0, s, w) = (self.n, self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        let mut drafts = Vec::with_capacity(k);
        if k == 0 {
            return Ok(drafts);
        }
        let mut at = match hs.pending.take() {
            Some(p) if p + 1 == n0 => {
                // SAFETY: the waiting row's streams are in the head's Hid (`draft_after_chunk`).
                unsafe { self.head_pass(dr, p, &[last])? };
                hs.last.get().ok_or_else(|| Error("a head's pass that left no draft".into()))?
            }
            Some(p) => return err(format!("a draft head's row at {p} waits, where the sequence holds {n0}")),
            None => match hs.last.get() {
                Some(l) if l.token == last && l.pos + 1 == n0 => l,
                l => return err(format!("no draft after token {last} at {n0}: the head's last pass {l:?} (a prompt not run through `prefill`?)")),
            },
        };
        drafts.push(at.draft);
        while drafts.len() < k {
            // SAFETY: the head's last pass left its rows' state in its slot (`state`); its Hid takes the last of them.
            unsafe {
                copy_d2d_async(dr.p.slot(Slot::Hid), dr.p.slot(state(&dr.p.d)) + (at.row * w) as u64, w, s)?;
                self.head_pass(dr, at.pos + 1, &[at.draft])?;
            }
            at = hs.last.get().ok_or_else(|| Error("a head's pass that left no draft".into()))?;
            drafts.push(at.draft);
        }
        Ok(drafts)
    }

    /// `last` and `drafts` checked by the model in one verify pass (each row as its step: `verify_rows`), kept up to its first disagreement and its own token there
    /// (greedy), or each by `sampler`; the states go back to after the rows kept (`rewind`), and the head runs again on those rows' streams with the token after
    /// each, its rows there in place of its drafts', its last row's draft the next round's first.
    fn verify_drafts(&mut self, dr: &Draft, last: u32, drafts: &[u32], sampler: Option<&mut crate::sampler::Sampler>) -> Result<Vec<u32>> {
        let n0 = self.n;
        let seq: Vec<u32> = std::iter::once(last).chain(drafts.iter().copied()).collect();
        let n = seq.len();
        let mut io = Vec::new();
        self.verify_rows(&seq, n0, &mut io, n)?;
        let (rows, _) = self.head_out(n, false)?;
        let big: Vec<u32> = rows.iter().map(|r| r.0).collect();
        // (each draft's check made of its row of the pass's head rows on the GPU: `verify_rows` marked them)
        let mut sampler = sampler;
        let (out, kept) = match self.round_tokens(&seq, sampler.as_deref_mut())? {
            Some(made) => made,
            None => super::accept(&seq, &big, &mut crate::sched::Step(self), sampler.as_deref_mut())?,
        };
        self.rewind(kept + 1)?;
        self.count_round(n - 1, kept);
        if by_blocks(&dr.p.d) {
            // (a block head: its context of the kept rows, the round's last token and the kept drafts)
            // SAFETY: the model's Blk holds the verify pass's rows (`rewind` writes other buffers).
            unsafe { self.head_context(dr, n0, &seq[..=kept])? };
        } else {
            let next: Vec<u32> = seq[1..=kept].iter().copied().chain(out.last().copied()).collect();
            // (its last row's draft is the first of the round to come)
            self.tell_round(sampler.as_deref(), n0 + kept + 2, 1);
            let again = self.head_again(dr, n0, kept, &next);
            self.tell_round(None, 0, 0);
            again?;
        }
        self.prof_pass(n, 0)?;
        Ok(out)
    }

    /// After a round's verify pass at `n0` and `rewind` to its `kept` drafts and the row before them: the head again on those rows' streams, each with the token
    /// after it (`next`), its rows there in place of its drafts', its last row's draft the next round's first. Not a block head's (its context of the kept rows
    /// is `verify_drafts`').
    fn head_again(&self, dr: &Draft, n0: usize, kept: usize, next: &[u32]) -> Result<()> {
        if by_blocks(&dr.p.d) {
            return err(format!("a block draft head's rows again at {n0} ({kept} kept): its context is the verify pass's rows (`verify_drafts`), on one GPU"));
        }
        let (s, w) = (self.dev.stream, dr.p.d.width(Slot::Hid) * 2);
        // SAFETY: the model's state slot holds the verify pass's rows (`rewind` writes other slots); the copy is queued before the head's pass.
        unsafe {
            copy_d2d_async(dr.p.slot(Slot::Hid), self.big.slot(state(&dr.p.d)), (kept + 1) * w, s)?;
            self.head_pass(dr, n0, next)?;
        }
        Ok(())
    }

    /// A prompt chunk's rows through this stage of a model split across GPUs (`stage_rows`), and on the stage that drafts with a head of the model (the last) the
    /// head's rows of the chunk, as `prefill` hands them on one GPU (`draft_after_chunk`).
    pub fn stage_chunk(&mut self, tokens: &[u32], at: usize, io: &mut Vec<u16>, head: usize) -> Result<()> {
        // (a prompt's rows, as `prefill` says them: exact replies' kernels go by it, `Dyn::dec`)
        self.dec.set(0);
        let r = self.stage_rows(tokens, at, io, head);
        self.dec.set(usize::MAX);
        r?;
        // SAFETY: the stage's slots hold the chunk's rows (its pass just ran; `stage_rows` synchronized the stream).
        unsafe { self.draft_after_chunk(at, tokens, head > 0) }
    }

    /// The drafts of a round across GPUs, on the stage that drafts with a head of the model (the last): k after `last` (the head's and the context's most), as
    /// `spec_round` drafts them on one GPU; or `given`, after the head's own first pass all the same (`spec_round_given`'s way to every count kept).
    pub fn stage_drafts(&mut self, last: u32, given: Option<&[u32]>) -> Result<Vec<u32>> {
        let Some(dr) = self.draft.take() else { return err("drafts asked of a stage that does not draft") };
        let most = dr.k.min(self.checked - 1).min(self.ctx.saturating_sub(self.n + 1));
        let r = match (&dr.head, given) {
            _ if by_blocks(&dr.p.d) => err("a block draft head's round across GPUs"),
            (None, _) => err("drafts across GPUs are a draft head's of the model (a draft model's are not split)"),
            _ if self.n == 0 => err("a drafting round before a prompt"),
            (Some(_), None) => self.head_drafts(&dr, last, most),
            (Some(_), Some(d)) if !d.is_empty() && d.len() <= most => self.head_drafts(&dr, last, 1).map(|_| d.to_vec()),
            (Some(_), Some(d)) => err(format!("{} drafts given after {} tokens: 1 to {most}", d.len(), self.n)),
        };
        self.draft = Some(dr);
        r
    }

    /// The stage that drafts after a round's verify pass at `n0` and every stage's `rewind` to the `kept` drafts: the head again on the kept rows (`head_again`).
    pub fn stage_head_again(&mut self, n0: usize, kept: usize, next: &[u32]) -> Result<()> {
        let Some(dr) = self.draft.take() else { return err("the head asked of a stage that does not draft") };
        let r = if dr.head.is_some() { self.head_again(&dr, n0, kept, next) } else { err("a draft model's round across GPUs") };
        self.draft = Some(dr);
        r
    }

    /// A drafting round with `drafts` in place of the head's (its waiting row given `last` all the same, as a round takes it): a check's way to every count of drafts
    /// kept, which a random head's own drafts seldom reach.
    #[cfg(feature = "dev")]
    pub fn spec_round_given(&mut self, last: u32, drafts: &[u32]) -> Result<Vec<u32>> {
        let Some(dr) = self.draft.take() else { return err("no draft model") };
        let r = match &dr.head {
            None => err("drafts given to a round of a draft model: a draft head's round takes them"),
            Some(_) if self.n == 0 || drafts.len() > dr.k.min(self.checked - 1) => {
                err(format!("{} drafts given after {} tokens: 1 to {} after a prompt", drafts.len(), self.n, dr.k.min(self.checked - 1)))
            }
            Some(_) => self.guesses_that_fit(&dr, 1).and_then(|k| self.head_drafts(&dr, last, k)).and_then(|_| self.verify_drafts(&dr, last, drafts, None)),
        };
        self.draft = Some(dr);
        r
    }
}

#[cfg(feature = "dev")]
impl Dyn {
    /// `step(token)`, its row then waiting for the head as a prompt's last row waits (`draft_after_chunk`): the head follows the model's plain steps, which no
    /// verify pass checks (`head_guesses`). What a model whose verify pass is refused (`verify_rows`) has its head held and measured by.
    pub fn step_followed(&mut self, token: u32) -> Result<super::Sample> {
        let at = self.n;
        let s = self.step(token)?;
        let Some((dr, hs)) = self.draft.as_ref().and_then(|d| d.head.as_ref().map(|h| (d, h))) else { return err("a step followed by no draft head") };
        if by_blocks(&dr.p.d) {
            // SAFETY: the step's one row left its taps in Blk's first row, and has run (its sample was read).
            unsafe { self.head_context(dr, at, &[token])? };
            return Ok(s);
        }
        let w = dr.p.d.width(Slot::Hid) * 2;
        // SAFETY: the step's row is the first of the model's state slot (its pass ran on the engine's stream); the head's Hid holds a row at least.
        unsafe { copy_d2d_async(dr.p.slot(Slot::Hid), self.big.slot(state(&dr.p.d)), w, self.dev.stream)? };
        (hs.last.set(None), hs.pending.set(Some(at)));
        Ok(s)
    }

    /// The head's guesses of the `k` tokens after `last` (the token after the cache's, which `step_followed` or a prompt gave), the model's own passes left to say
    /// which are right. `step_followed(last)` is the next call.
    pub fn head_guesses(&mut self, last: u32, k: usize) -> Result<Vec<u32>> {
        let Some(dr) = self.draft.take() else { return err("guesses asked of an engine without a draft head") };
        let most = k.min(self.ctx.saturating_sub(self.n + 1));
        let r = self.guesses_that_fit(&dr, most).and_then(|k| self.head_drafts(&dr, last, k));
        self.draft = Some(dr);
        r
    }
}

/// How often a draft head's guesses are the tokens the model then writes (`headkeep`): of the places asked, the places whose first j guesses all are (`kept[j - 1]`),
/// and the rounds drafting j a round would have run over the same tokens (`rounds[j - 1]`, of `tokens` tokens written in them).
#[cfg(feature = "dev")]
#[derive(Clone, Debug, Default)]
struct Kept {
    places: usize,
    kept: Vec<usize>,
    rounds: Vec<usize>,
    tokens: usize,
}

#[cfg(feature = "dev")]
impl Kept {
    /// The counts of a reply `tokens` whose place i's guesses (of tokens i + 1 on) are `guesses[i]`, k of them: the places with k tokens after them alone, so that
    /// each count of guesses is asked of the same places. A round begins at a place, writes its kept guesses and the model's token after them, and the next begins there.
    fn of(tokens: &[u32], guesses: &[Vec<u32>], k: usize) -> Kept {
        let places = guesses.len().min(tokens.len().saturating_sub(k));
        let right: Vec<usize> = (0..places).map(|i| guesses[i].iter().zip(&tokens[i + 1..]).take(k).take_while(|(a, b)| a == b).count()).collect();
        let kept = (1..=k).map(|j| right.iter().filter(|&&r| r >= j).count()).collect();
        let rounds = (1..=k)
            .map(|j| {
                let (mut at, mut n) = (0, 0);
                while at < places {
                    (at, n) = (at + right[at].min(j) + 1, n + 1);
                }
                n
            })
            .collect();
        Kept { places, kept, rounds, tokens: places }
    }

    fn add(&mut self, o: &Kept) {
        let k = o.kept.len();
        (self.kept.resize(k, 0), self.rounds.resize(k, 0));
        (self.places, self.tokens) = (self.places + o.places, self.tokens + o.tokens);
        self.kept.iter_mut().zip(&o.kept).for_each(|(a, b)| *a += b);
        self.rounds.iter_mut().zip(&o.rounds).for_each(|(a, b)| *a += b);
    }

    fn line(&self) -> String {
        let of = |a: usize, b: usize| a as f64 / b.max(1) as f64;
        let kept: Vec<String> = self.kept.iter().map(|&n| format!("{:.1}%", 100.0 * of(n, self.places))).collect();
        let round: Vec<String> = self.rounds.iter().map(|&n| format!("{:.2}", of(self.tokens, n))).collect();
        format!(
            "{} places: the first {} guesses kept {}; tokens a round drafting 1 to {}: {}",
            self.places,
            kept.len(),
            kept.join(", "),
            kept.len(),
            round.join(", ")
        )
    }
}

/// The model in `dir` with the block draft model in `at` beside it making `k` guesses after each of its steps, none of them checked (`block::checks_its_guesses`): its experts in the expert cache of
/// `places` a layer, those not there in the computer's memory; all on the GPU where None.
#[cfg(feature = "dev")]
fn load_unchecked(dir: &std::path::Path, at: &std::path::Path, o: &super::Opts, k: usize, places: Option<usize>) -> Result<Dyn> {
    use super::split::{Kept as Apart, KeptIn, OneGpuLoad};
    let m = crate::runtime::config::ModelConfig::load(dir)?;
    let one = super::split::one_gpu(&crate::runtime::describe::describe_dir_of(dir, &m)?.0)?;
    let (level, store) = (o.layout.unwrap_or(super::Layout::Tiered), crate::offload::ExpertStore::new());
    let experts = match (places, one.kept) {
        (None, _) => None,
        (Some(places), KeptIn::Cache) => Some(Apart::Cache(crate::hbg_store::HbCaching { places, ram: None, offload: Default::default(), dense: 0 })),
        (Some(places), KeptIn::Store) => Some(Apart::Store(places, &store)),
        (Some(_), KeptIn::Gpu) => return err("--places: this model's loader keeps every expert on the GPU"),
    };
    super::block::UNCHECKED.with(|u| u.set(true));
    let load = OneGpuLoad {
        o: super::Opts { layout: Some(level), ..o.clone() },
        level,
        draft: Some((at, k)),
        head: None,
        experts,
        saved: None,
        embed: false,
        layered: false,
        rest: None,
    };
    let e = (one.load)(dir, &m, &load);
    super::block::UNCHECKED.with(|u| u.set(false));
    e
}

/// The Markov head of a block draft model of a checkpoint of its own, both tables (tokens x rank) read from it: its choice among the whole vocabulary, which the engine makes among the largest
/// logits of a row (`runtime::drafter`).
#[cfg(feature = "dev")]
struct Markov {
    before: Vec<f32>,
    after: Vec<f32>,
    rank: usize,
    /// The rows looked at, and those whose choice among the whole vocabulary was the engine's.
    of: usize,
    same: usize,
}

#[cfg(feature = "dev")]
impl Markov {
    fn of(at: &std::path::Path) -> Result<Option<Markov>> {
        let c = crate::runtime::config::ModelConfig::load(at)?;
        let Some(rank) = c.num("markov_rank").filter(|&r| r > 0) else { return Ok(None) };
        let ck = glyd_gpu::safetensors::Checkpoint::open(at).map_err(|e| Error(format!("{}: {e}", at.display())))?;
        let read = |n: usize| crate::hb_pack::read_f32(&ck, &format!("markov_head.markov_w{n}.weight"), &Default::default()).map(|x| x.0);
        Ok(Some(Markov { before: read(1)?, after: read(2)?, rank, of: 0, same: 0 }))
    }

    /// The rows of a block whose guesses after `anchor` were `drafts`, from their `logits`: each row's largest sum of its logit and the Markov head's part after the token before it.
    fn add(&mut self, anchor: u32, drafts: &[u32], logits: &[Vec<f32>]) {
        let r = self.rank;
        for (j, (&chosen, z)) in drafts.iter().zip(logits).enumerate() {
            let last = if j == 0 { anchor } else { drafts[j - 1] } as usize;
            let p = &self.before[last * r..(last + 1) * r];
            let score = |t: usize| z[t] + self.after[t * r..(t + 1) * r].iter().zip(p).map(|(a, b)| a * b).sum::<f32>();
            let best = (0..z.len()).map(|t| (t, score(t))).fold((0, f32::NEG_INFINITY), |b, x| if x.1 > b.1 { x } else { b });
            self.of += 1;
            self.same += (best.0 == chosen as usize || best.1 == score(chosen as usize)) as usize;
        }
    }
}

/// `glyd-engine headkeep DIR PROMPTS.json [--k 3] [--tokens 256] [--temperature 0,0.7] [--ctx N] [--draft DIR [--places N] [--every-token N] [--against RELEASE]]` (development): how many of its draft head's guesses the
/// model in DIR keeps. `--draft`: a block draft model's in the head's place, beside experts in an expert cache of `--places` a layer too; and of the first `--every-token` places of each reply, how often a
/// Markov head's choice among the row's largest logits is the one among the whole vocabulary. `--against`: the first greedy replies' blocks held to the CPU reference on the draft model's own weights, its own
/// embedding among them where it holds one, with the head (and else the embedding) of the model's release in RELEASE, and the guesses of other readings of its config (`apart`); `--plant mask`: the engine
/// reads the model's row of the mask token in the place of the draft model's own, which those blocks have to show. PROMPTS.json: a list of {"kind", "text"}, or of texts alone (a user's message each, through the model's chat template; "thinking": the template's own way
/// where it is absent). For each prompt and temperature the model writes a reply by its plain steps, and before each step its head guesses the next k tokens from the
/// state a drafting round would give it (`head_guesses`): a guess is kept where it and every guess before it is the token the model then writes, greedy or drawn, which is
/// a drafting round's own rule (`accept`). The counts by prompt as each reply ends, then by kind and temperature.
#[cfg(feature = "dev")]
pub fn keep(a: &crate::args::Args) -> Result<()> {
    use crate::sampler::{Params, Sampler};
    let t0 = std::time::Instant::now();
    let dir = std::path::Path::new(a.need(1, "DIR")?);
    let file = a.need(2, "PROMPTS.json")?;
    let asked: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| Error(format!("{file}: {e}")))?).map_err(|e| Error(format!("{file}: {e}")))?;
    let (k, tokens): (usize, usize) = (a.num("k", 3usize)?, a.num("tokens", 256usize)?);
    let temperatures: Vec<f32> = a
        .flag("temperature")
        .unwrap_or("0,0.7")
        .split(',')
        .map(|x| x.trim().parse().map_err(|_| Error(format!("--temperature {x}: a number"))))
        .collect::<Result<_>>()?;
    let o = super::Opts { ctx: a.num("ctx", 8192usize)?, chunk: a.num("chunk", 512usize)?, part: 0, graph: true, device: 0, layout: a.layout()? };
    let tok = crate::tok::Tok::load(dir)?;
    let chat = crate::chat::Chat::load(dir)?.ok_or_else(|| Error(format!("{}: no chat template", dir.display())))?;
    // (one stored quantized is read as its 16-bit copy, as a user's start reads it)
    let named = a.flag("draft").map(|d| crate::quantized::resolve(d, &|s: &str| println!("{s}"), false).map(|r| r.unwrap_or_else(|| d.to_string())));
    let named = named.transpose().map_err(|r| Error(r.what))?;
    let beside = named.as_deref().map(std::path::Path::new);
    let whole: usize = a.num("every-token", 0usize)?;
    let mut markov = beside.filter(|_| whole > 0).map(Markov::of).transpose()?.flatten();
    let mut e = match beside {
        Some(at) => load_unchecked(dir, at, &o, k, a.flag("places").map(|_| a.num("places", 0usize)).transpose()?)?,
        None => load_joined(dir, &o, k)?,
    };
    println!("{}: loaded in {:.1} s", dir.display(), t0.elapsed().as_secs_f64());
    let mut against = match (beside, a.flag("against")) {
        (Some(at), Some(release)) => Some(super::apart::Against::of(dir, at, std::path::Path::new(release))?),
        (None, Some(_)) => return err("--against: of a block draft model beside the model (--draft DIR)"),
        _ => None,
    };
    match (a.flag("plant"), &e.kblock) {
        (None, _) => {}
        (Some("mask"), Some(b)) if against.is_some() && b.has_own_rows() => b.astray.set(Some(super::block::Astray::Mask)),
        (Some(x), _) => return err(format!("headkeep --plant {x}: mask, beside --against, of a draft model with a row of the embedding of its own")),
    }
    let eos = e.big.d.eos.clone();
    let mut by: std::collections::BTreeMap<(String, String), Kept> = std::collections::BTreeMap::new();
    for (i, p) in asked.iter().enumerate() {
        let (kind, text) = (p["kind"].as_str().unwrap_or("text").to_string(), p["text"].as_str().or(p.as_str()).unwrap_or_default());
        let ids = tok.encode_with(&chat.render(&[crate::chat::Message::new("user", text)], true, p["thinking"].as_bool())?, false)?;
        for &t in &temperatures {
            e.reset()?;
            let mut sampler = Sampler::new(Params { temperature: t, seed: 1 + i as u64, ..Params::default() }, &ids);
            let draw = |e: &mut Dyn, s: &mut Sampler| crate::sched::draw_row(&mut crate::sched::Step(e), 0, s).map(|x| x.0);
            e.row_procs = vec![sampler.proc()];
            let mut read = against.as_mut().filter(|x| t == 0.0 && x.reads(0));
            e.trace_head(read.is_some());
            let mut s = e.prefill(&ids)?;
            let (mut out, mut guesses) = (Vec::new(), Vec::new());
            while out.len() < tokens && e.n + k + 1 < e.ctx {
                let next = if t == 0.0 { s.token } else { draw(&mut e, &mut sampler)? };
                out.push(next);
                if eos.contains(&(next as i64)) {
                    break;
                }
                // (the contexts of the prompt and of the step before)
                let reads = read.as_ref().is_some_and(|x| x.reads(out.len()));
                if let Some(x) = read.as_mut().filter(|_| reads) {
                    x.add(e.trace_block(), out.len())?;
                }
                let marks = markov.is_some() && guesses.len() < whole;
                e.trace_head(reads || marks);
                guesses.push(e.head_guesses(next, k)?);
                let blocks = e.trace_block();
                if let (Some(m), true) = (markov.as_mut(), marks) {
                    for b in &blocks {
                        if let BlockTrace::Block { anchor, drafts, logits, .. } = b {
                            m.add(*anchor, drafts, logits);
                        }
                    }
                }
                if let Some(x) = read.as_mut().filter(|_| reads) {
                    x.add(blocks, out.len())?;
                }
                e.trace_head(reads);
                e.row_procs = vec![sampler.proc()];
                s = e.step_followed(next)?;
            }
            let c = Kept::of(&out, &guesses, k);
            println!("{kind} [{i}] of {} tokens at temperature {t}, {} written: {}", ids.len(), out.len(), c.line());
            if let Some(x) = read {
                e.trace_head(false);
                x.end(&out)?;
            }
            by.entry((kind.clone(), format!("{t}"))).or_default().add(&c);
        }
    }
    for ((kind, t), c) in &by {
        println!("KEPT {kind}, temperature {t}: {}", c.line());
    }
    if let Some(m) = markov {
        println!("WHOLE the Markov head's choice among a row's largest logits is the one among the vocabulary in {} of {} rows", m.same, m.of);
    }
    let held = against.is_none_or(|x| x.say());
    println!("done in {:.1} s", t0.elapsed().as_secs_f64());
    match held {
        true => Ok(()),
        false => err("the draft model's rows are not the reference's"),
    }
}

/// A sequence as the draft head read it: each row's token and the model's state there, and the head's guess after the rows a pass ended at.
#[cfg(feature = "dev")]
#[derive(Default)]
struct Read {
    tokens: Vec<u32>,
    states: Vec<u16>,
    guess: std::collections::BTreeMap<usize, u32>,
}

/// `glyd-engine headcost DIR PROMPTS.json [--users 1,4,8,16] [--steps 64] [--ctx 1024] [--model]` (development): the time of one pass of the
/// model's draft head for that many users at once, a row each. The model first writes a reply a user (temperature 0.7, seeds apart) to the file's chat
/// prompts, its head following, and the tokens and states the head read are kept. The head then runs alone (`alone`) on them, the users' sequences side by side in the
/// scheduler's own step, and each pass is timed from its launch to its guesses read; the guesses it gives are counted against the ones it made of a sequence
/// alone. With `--model`, the model's own step at the same users and at twice as many rows, on the same tokens: what a round of a guess a user is made of.
#[cfg(feature = "dev")]
pub fn cost(a: &crate::args::Args) -> Result<()> {
    use crate::sampler::{Params, Sampler};
    const WARM: usize = 8;
    let dir = std::path::Path::new(a.need(1, "DIR")?);
    let file = a.need(2, "PROMPTS.json")?;
    let asked: Vec<serde_json::Value> =
        serde_json::from_str(&std::fs::read_to_string(file).map_err(|e| Error(format!("{file}: {e}")))?).map_err(|e| Error(format!("{file}: {e}")))?;
    let users: Vec<usize> = a
        .flag("users")
        .unwrap_or("1,4,8,16")
        .split(',')
        .map(|x| x.trim().parse().map_err(|_| Error(format!("--users {x}: a number"))))
        .collect::<Result<_>>()?;
    let (most, steps) = (users.iter().copied().max().unwrap_or(1).max(1), a.num("steps", 64usize)?);
    let o = super::Opts { ctx: a.num("ctx", 1024usize)?, chunk: a.num("chunk", 256usize)?, part: 0, graph: true, device: 0, layout: a.layout()? };
    let (tok, chat) = (crate::tok::Tok::load(dir)?, crate::chat::Chat::load(dir)?.ok_or_else(|| Error(format!("{}: no chat template", dir.display())))?);
    let prompts: Vec<Vec<u32>> = asked
        .iter()
        .filter(|p| p["kind"].as_str() == Some("chat"))
        .map(|p| {
            let text = p["text"].as_str().unwrap_or_default();
            tok.encode_with(&chat.render(&[crate::chat::Message::new("user", text)], true, p["thinking"].as_bool())?, false)
        })
        .collect::<Result<_>>()?;
    if prompts.is_empty() {
        return err(format!("{file}: no prompt of the kind \"chat\""));
    }
    let mut e = load_joined(dir, &o, 1)?;
    let mut read: Vec<Read> = Vec::new();
    for u in 0..most {
        let ids = &prompts[u % prompts.len()];
        e.reset()?;
        e.trace_head(true);
        let mut sampler = Sampler::new(Params { temperature: 0.7, seed: 1 + u as u64, ..Params::default() }, ids);
        e.row_procs = vec![sampler.proc()];
        e.prefill(ids)?;
        // (a reply past its end goes on: the rows are wanted, not the words)
        for _ in 0..WARM + steps {
            let next = crate::sched::draw_row(&mut crate::sched::Step(&mut e), 0, &mut sampler).map(|x| x.0)?;
            e.head_guesses(next, 1)?;
            e.row_procs = vec![sampler.proc()];
            e.step_followed(next)?;
        }
        let mut r = Read::default();
        for p in e.trace_head(false) {
            if p.pos != r.tokens.len() {
                return err(format!("the head's pass at {} of a sequence of {} rows", p.pos, r.tokens.len()));
            }
            r.tokens.extend(&p.tokens);
            r.states.extend(&p.streams);
            r.guess.insert(r.tokens.len() - 1, p.draft);
        }
        read.push(r);
    }
    drop(e);
    let line = |what: &str, n: usize, mut ms: Vec<f64>| {
        ms.sort_by(f64::total_cmp);
        println!(
            "{what}, {n} rows: {:.3} ms a pass (median; {:.3} the fastest, {:.3} the mean of {})",
            ms[ms.len() / 2],
            ms[0],
            ms.iter().sum::<f64>() / ms.len() as f64,
            ms.len()
        );
    };
    let mut h = if mamba(dir)? { super::nemotron::load_head(dir, &o, o.layout.unwrap_or(super::Layout::Tiered))? } else { super::qwen35::load_head(dir, &o)? };
    for &n in &users {
        let (ms, same, of) = rows_timed(&mut h, &read, n, WARM, true)?;
        line("the draft head", n, ms);
        println!("     its guesses the ones it made of each sequence alone: {same} of {of}");
    }
    drop(h);
    if a.has("model") {
        let mut m = load_of(dir, &o, None)?;
        let rows: std::collections::BTreeSet<usize> = users.iter().flat_map(|&n| [n, 2 * n]).collect();
        // (every number's sequences in one engine, made ready for the most of them)
        for &n in rows.iter().rev() {
            line("the model's step", n, rows_timed(&mut m, &read, n, WARM, false)?.0);
        }
    }
    Ok(())
}

/// `n` sequences of `read` (the first again where there are fewer) side by side through `e`'s scheduler's step: each one's rows but its last as its prompt, then a row
/// a sequence a step, its token the one that was read, where `states` with the state that was read in the row's place of Hid. The time of each step after `warm` of
/// them, from its launch to its samples read, and of those steps' samples how many are the guess kept there, of how many.
#[cfg(feature = "dev")]
fn rows_timed(e: &mut Dyn, read: &[Read], n: usize, warm: usize, states: bool) -> Result<(Vec<f64>, usize, usize)> {
    use crate::sched::{ModelStep, Row};
    // (made ready once, for the most rows it is asked for: the first call's)
    let room = e.serve_rows(64)?.unwrap_or(0);
    if room < n {
        return err(format!("{n} sequences at once, where the GPU holds {room}"));
    }
    let w = e.big.d.width(Slot::Hid);
    let put = |e: &Dyn, rows: &[u16]| -> Result<()> {
        if states {
            // SAFETY: Hid holds a chunk's rows, `rows` no more of them; the copy ends before the next line (synchronized).
            unsafe { super::copy_h2d_async(e.big.slot(Slot::Hid), rows.as_ptr() as *const _, rows.len() * 2, e.dev.stream)? };
            e.dev.sync()?;
        }
        Ok(())
    };
    let seqs: Vec<&Read> = (0..n).map(|u| &read[u % read.len()]).collect();
    let timed = seqs.iter().map(|r| r.guess.len().saturating_sub(1)).min().unwrap_or(0).min(e.ctx.saturating_sub(1));
    if timed <= warm {
        return err(format!("{timed} steps kept, where {warm} go before the timed ones"));
    }
    let slots: Vec<[i32; 1]> = (0..n as i32).map(|s| [s]).collect();
    let starts: Vec<usize> = seqs.iter().map(|r| r.tokens.len() - timed).collect();
    for ((r, slot), &start) in seqs.iter().zip(&slots).zip(&starts) {
        for (k, c) in r.tokens[..start].chunks(ModelStep::chunk(e)).enumerate() {
            let at = k * ModelStep::chunk(e);
            e.grow(slot[0], at + c.len())?;
            put(e, if states { &r.states[at * w..(at + c.len()) * w] } else { &[] })?;
            ModelStep::prefill(e, slot, at, c, at + c.len() == start)?;
        }
    }
    let (mut ms, mut same, mut of) = (Vec::new(), 0, 0);
    for i in 0..timed {
        let mut hid = Vec::new();
        for ((r, slot), &start) in seqs.iter().zip(&slots).zip(&starts) {
            e.grow(slot[0], start + i + 1)?;
            if states {
                hid.extend_from_slice(&r.states[(start + i) * w..(start + i + 1) * w]);
            }
        }
        put(e, &hid)?;
        let rows: Vec<Row> = seqs.iter().zip(&slots).zip(&starts).map(|((r, slot), &s)| Row::new(r.tokens[s + i], s + i, slot)).collect();
        let t0 = std::time::Instant::now();
        let out = ModelStep::decode(e, &rows)?;
        if i >= warm {
            ms.push(t0.elapsed().as_secs_f64() * 1e3);
            for ((r, s), &start) in seqs.iter().zip(&out).zip(&starts) {
                if let Some(&g) = r.guess.get(&(start + i)) {
                    (same, of) = (same + (g == s.token) as usize, of + 1);
                }
            }
        }
    }
    for slot in &slots {
        ModelStep::release(e, slot)?;
    }
    Ok((ms, same, of))
}

/// Whether the model in `dir` has Mamba-2 layers: the Nemotron-H lowering's, whose experts' level is given apart; the rest here the Qwen3.5 layout's.
#[cfg(feature = "dev")]
fn mamba(dir: &std::path::Path) -> Result<bool> {
    use crate::runtime::kinds::{Body, Mixer};
    let (kinds, label) = crate::runtime::describe::describe_dir(dir)?;
    if !kinds.joined_head() {
        return err(format!("{label}: no draft head of the joined form in {}", dir.display()));
    }
    Ok(kinds.desc.blocks.iter().any(|b| matches!(b.body, Body::Mixer(Mixer::Mamba2(_)))))
}

/// The model in `dir` with its joined draft head drafting `k` tokens a round, by its layout's loader.
#[cfg(feature = "dev")]
fn load_joined(dir: &std::path::Path, o: &super::Opts, k: usize) -> Result<Dyn> {
    load_of(dir, o, Some(k))
}

/// The model in `dir`, which has a joined draft head or a draft model of its own kind in its `draft` directory, with it drafting `k` tokens a round or without it (None: a dense decoder with no head too).
#[cfg(feature = "dev")]
pub(super) fn load_of(dir: &std::path::Path, o: &super::Opts, k: Option<usize>) -> Result<Dyn> {
    let level = o.layout.unwrap_or(super::Layout::Tiered);
    let beside = dir.join("draft");
    if beside.join("config.json").exists() && crate::cli::own_draft_kind(&beside) {
        return super::gemma4::load_of(dir, &crate::runtime::config::ModelConfig::load(dir)?, k.map(|k| (beside.as_path(), k)), o);
    }
    if k.is_none() && !crate::runtime::describe::describe_dir(dir)?.0.joined_head() {
        return super::dense::load(dir, o);
    }
    match (mamba(dir)?, k) {
        (true, Some(k)) => super::nemotron::load_drafting(dir, o, level, k),
        (true, None) => super::nemotron::load(dir, o, level),
        (false, Some(k)) => super::qwen35::load_drafting(dir, o, k),
        (false, None) => super::qwen35::load(dir, o),
    }
}

/// `glyd-engine draftcheck CASE [--level L] [--k K] [--tokens N] [--chunk C] [--sim] [--split CUT,.. --devices GPU,..]`: a family's draft head on the executor (`lower::draft_head`),
/// on its random case with its MTP layer: CASE `qwen4x` (`logits::qwen4x_mtp_random`: the `qwen4x` case's model to the bit and its head of the model's
/// streams), `glm-dsa` and `glm-dsa-f8` (`logits::glm_dsa_mtp_random`: those cases' models to the bit, bf16 and as released in FP8, and their joined head: a
/// latent attention with an indexer of its own and the experts), `deepseek-v4` and `deepseek-v41` (`logits::deepseek_v4_dspark_random`, `deepseek_v41_random`:
/// those cases' models to the bit and their DSpark drafters, a block head over the compressed attention: its verify pass and rewind, the windows' and the
/// compressors' across their blocks' boundaries), `qwen35` (`logits::qwen35_mtp_random`: a full-attention layer and its MLP) and `nemotron-h`
/// (`kcheck_nh::random_mtp`: an attention and a mixture of experts), those cases' models to the bit and their joined heads (`--sim`: deepseek-v4 and deepseek-v41 with their releases' simulated quantizations, the head's figures said, not judged,
/// as logitscheck's third part). A model whose verify pass is refused (`verify_rows`) is stepped, its head following (`step_followed`), in place of (1)'s
/// rounds. For a short prompt and one past two chunks: (1) the drafted greedy generation against the model alone, N tokens:
/// every token and every one of its rows of logits the same bits (the round's verify rows are the steps'), the drafts and how many were kept said (the
/// acceptance of a random head's own drafts: no quality); (2) the head held to the CPU reference of the kinds (`RefMtp::step_streams`, `RefMtp::step`,
/// `RefDSpark::draft_taking`) on the states and tokens it read: each of its passes' last row (a block's every draft) against the reference's on the head's
/// own choices (its experts, its indexer's picks, a block's Markov tokens), at the bound the family is held to (the case's fixture's,
/// tests/logits/CASE.json.gz), the figures on the reference's own choices printed beside them. The prompts are read C tokens a pass (64). The head's row of a pass that is held is its last,
/// so the rows its attention reads by no pick (`Dyn::whole_rows`: under the indexer's budget, 8 tokens in the `qwen4x` case) are held where whole passes of a prompt lie there: `--k 1 --chunk 4`,
/// whose passes begin at positions 0, 3 and 7. Those rows are held to the same rows read by their picks too, and such a run that holds none of them fails. With `--split` (the `qwen4x` case), (1) again with the model's
/// layers in stages (src/dynamic/split.rs; GPU 0 for each where `--devices` is not given), its head on the last: the tokens and rows the model's alone, and
/// each round's tokens the one-GPU drafted engine's (the head drafts there as on one GPU). `CASE+q4`: the case's model with its tables on the host stored
/// at 4 bits (the reference reads the values they decode to). `CASE+block`, `+block-mean`, `+spark` and `+wide` (`logits::block_beside`): a small random block draft model beside the case's model in
/// the head's place, plain, reading the mean of several residual streams, causal with a Markov head and sinks, and that one in a release's shapes; `CASE+own`: the causal one with an embedding in its own
/// files whose row of the mask token is not the model's. `--plant` (`block::Astray`): a mistake in what such a draft model reads or chooses among, which has to be seen. An error where any fails.
#[cfg(feature = "dev")]
pub fn check(a: &crate::args::Args) -> Result<()> {
    // (CASE+q4: its tables on the host stored at 4 bits, `logits::tables_at_4_bits`)
    let (case, q4) = crate::logits::q4_case(a.need(1, "CASE")?);
    let beside = crate::logits::block_beside(case).is_some();
    let make: fn(&std::path::Path) -> Result<()> = match case {
        "qwen4x" => crate::logits::qwen4x_mtp_random,
        "glm-dsa" => |d| crate::logits::glm_dsa_mtp_random(d, false),
        "glm-dsa-f8" => |d| crate::logits::glm_dsa_mtp_random(d, true),
        "deepseek-v4" => crate::logits::deepseek_v4_dspark_random,
        "deepseek-v41" => crate::logits::deepseek_v41_random,
        "qwen35" => crate::logits::qwen35_mtp_random,
        "nemotron-h" => crate::kcheck_nh::random_mtp,
        "dense" => |d| crate::logits::dense_random(d).and_then(|_| crate::logits::block_drafter_random(d, &d.join(DRAFTER))),
        "muse-glimmer" => |d| crate::logits::muse_glimmer_random(d).and_then(|_| crate::logits::plain_block_drafter_random(d, &d.join(DRAFTER))),
        // (CASE+block: the case's model and a block draft model beside it, made below)
        _ if beside => |_| Ok(()),
        _ => {
            return err(format!(
                "draftcheck {case}: the draft heads' cases are qwen4x, glm-dsa, glm-dsa-f8, deepseek-v4, deepseek-v41, qwen35 and nemotron-h (each family's random model with its MTP layer or DSpark drafter), dense and muse-glimmer (with a block draft model of its own), and CASE+block (the model of the logits case CASE with one)"
            ))
        }
    };
    let level = a.flag("level").unwrap_or("penguin");
    let (k, tokens): (usize, usize) = (a.num("k", 3usize)?, a.num("tokens", 24usize)?);
    let chunk: usize = a.num("chunk", 64usize)?;
    let split = super::split::split_args(a)?;
    let sim = a.has("sim");
    let plant = match a.flag("plant") {
        None => None,
        Some("candidates") => Some(super::block::Astray::Candidates),
        Some("scores") => Some(super::block::Astray::Scores),
        Some("taps") => Some(super::block::Astray::Taps),
        Some("mask") => Some(super::block::Astray::Mask),
        Some("cut") => Some(super::block::Astray::Cut),
        Some(x) => {
            return err(format!(
                "draftcheck --plant {x}: candidates (each row's best token left out of them), scores (the two tables of pairs changed about), taps (each read before its layer's output is added), mask (the \
                 model's row of the mask token in the place of the draft model's own) or cut (a block whose rows read each other in both directions cut to the guesses asked)"
            ))
        }
    };
    if sim && !["deepseek-v4", "deepseek-v41"].contains(&case) {
        return err(format!("draftcheck {case} --sim: the release's simulated quantizations are the compressed attention's (deepseek-v4, deepseek-v41)"));
    }
    let dir = std::env::temp_dir().join(format!("glyd-draftcheck-{}", std::process::id()));
    make(&dir)?;
    if beside {
        crate::logits::draft_model(case, &dir)?;
    }
    if q4 {
        crate::logits::tables_at_4_bits(&dir, &|_| true)?;
    }
    let r = check_on(case, &dir, level, (k, tokens, chunk), &split, sim, plant);
    std::fs::remove_dir_all(&dir).ok();
    let (bits_ok, held_ok) = r?;
    if !(bits_ok && held_ok) {
        return err(format!(
            "draftcheck {case} at {level}: {}{}",
            if bits_ok { "" } else { "the drafted tokens are not the model's alone; " },
            if held_ok { "" } else { "the head is past its bound" }
        ));
    }
    println!("PASS draftcheck {case}{} at {level}", if q4 { ", its tables on the host at 4 bits" } else { "" });
    Ok(())
}

/// A drafted engine as `draftcheck` drives it: the model on one GPU (`Dyn`), or its layers in stages with the head on the last (`split::Split`).
#[cfg(feature = "dev")]
trait Drafted {
    /// A new sequence's prompt: the token after it and that row's logits.
    fn begin(&mut self, prompt: &[u32]) -> Result<(u32, Vec<f32>)>;
    /// A round from `last`, of the head's drafts or of those `given`: its tokens and their rows' logits.
    fn round(&mut self, last: u32, given: Option<&[u32]>) -> Result<(Vec<u32>, Vec<f32>)>;
}

#[cfg(feature = "dev")]
impl Drafted for Dyn {
    fn begin(&mut self, prompt: &[u32]) -> Result<(u32, Vec<f32>)> {
        self.reset()?;
        let s = self.prefill(prompt)?;
        Ok((s.token, self.logits()?))
    }
    fn round(&mut self, last: u32, given: Option<&[u32]>) -> Result<(Vec<u32>, Vec<f32>)> {
        let out = match given {
            Some(d) => self.spec_round_given(last, d)?,
            None => self.spec_round(last, None)?,
        };
        let words = self.head_out(out.len(), true)?.1;
        Ok((out, words))
    }
}

#[cfg(feature = "dev")]
impl Drafted for super::split::Split {
    fn begin(&mut self, prompt: &[u32]) -> Result<(u32, Vec<f32>)> {
        self.reset()?;
        let s = self.prefill(prompt)?;
        Ok((s.token, self.logits()?))
    }
    fn round(&mut self, last: u32, given: Option<&[u32]>) -> Result<(Vec<u32>, Vec<f32>)> {
        let out = self.spec_round_with(last, given, None)?;
        let words = self.head_out(out.len(), true)?.1;
        Ok((out, words))
    }
}

/// `tokens` greedy tokens of `e` drafting after `prompt` (round r at token `at` of `given(r, at)`'s drafts where it gives some, else the head's): the tokens, their
/// rows of logits and each round's tokens.
#[cfg(feature = "dev")]
#[allow(clippy::type_complexity)]
fn drafted_run(
    e: &mut dyn Drafted,
    prompt: &[u32],
    tokens: usize,
    given: &dyn Fn(usize, usize) -> Option<Vec<u32>>,
) -> Result<(Vec<u32>, Vec<Vec<f32>>, Vec<Vec<u32>>)> {
    let (t, row) = e.begin(prompt)?;
    let (mut got, mut rows, mut rounds) = (vec![t], vec![row], Vec::new());
    while got.len() < tokens {
        let (out, words) = e.round(*got.last().unwrap_or(&0), given(rounds.len(), got.len()).as_deref())?;
        rows.extend(words.chunks(words.len() / out.len().max(1)).map(<[f32]>::to_vec));
        got.extend(&out);
        rounds.push(out);
    }
    got.truncate(tokens);
    rows.truncate(tokens);
    Ok((got, rows, rounds))
}

/// Drafted replies with a sampler (each draft kept where it is the token drawn: `super::accept`): with the draws made of each verify
/// row on the GPU (`sched::draw_row_again`: the row's candidates and its weights and tokens by range, no row read) against the same reply with every row read on the host
/// (GLYD_ENGINE_HOST_SAMPLING's), seed for seed, at a top-p with penalties and at a min-p with a bias; and across the stages, the one GPU's. Whether every one holds, and no
/// row was read on the host but the host's runs'.
#[cfg(feature = "dev")]
fn sampled_drafts(drafted: &mut Dyn, staged: Option<&mut super::split::Split>, prompts: &[&[u32]], tokens: usize) -> Result<bool> {
    use crate::conv::Gen;
    use crate::sampler::{Params, DRAWS};
    use std::sync::atomic::Ordering::Relaxed;
    let mut ok_all = true;
    let mut staged = staged;
    for (i, prompt) in prompts.iter().enumerate() {
        for (what, params) in [
            ("top-p 0.95, repetition 1.1", Params { temperature: 0.9, top_p: 0.95, repetition_penalty: 1.1, seed: 11 + i as u64, ..Params::default() }),
            (
                "min-p 0.05, presence 0.4, a bias",
                Params { temperature: 1.1, min_p: 0.05, presence_penalty: 0.4, logit_bias: vec![(3, 2.0)], seed: 21 + i as u64, ..Params::default() },
            ),
        ] {
            let reply = crate::sched::Reply { params, max_new: tokens, ignore_eos: true, logprobs: None, stop_ids: Vec::new(), progress: false, adapter: 0 };
            let read = || DRAWS[0].load(Relaxed);
            let r0 = read();
            drafted.host_sampling = false;
            let (gpu, _) = drafted.reply(prompt, &reply, &mut |_| true)?;
            let gpu_reads = read() - r0;
            drafted.host_sampling = true;
            let r1 = read();
            let host = drafted.reply(prompt, &reply, &mut |_| true);
            drafted.host_sampling = false;
            let (host, _) = host?;
            let host_reads = read() - r1;
            let (staged_toks, staged_reads) = match staged.as_mut() {
                Some(st) => {
                    let r2 = read();
                    let (t, _) = st.reply(prompt, &reply, &mut |_| true)?;
                    (Some(t), read() - r2)
                }
                None => (None, 0),
            };
            let ok = gpu == host && gpu_reads == 0 && host_reads > 0 && staged_toks.as_ref().is_none_or(|t| *t == gpu) && staged_reads == 0;
            ok_all &= ok;
            println!(
                "{} drafted with a sampler ({what}), a prompt of {}: {} tokens, {} the host's draws from the rows, seed for seed; rows read on the host {gpu_reads} (the host's run {host_reads}){}",
                if ok { "PASS" } else { "FAIL" },
                prompt.len(),
                gpu.len(),
                if gpu == host { "every token" } else { "NOT" },
                staged_toks.map_or(String::new(), |t| format!("; across the stages {} the one GPU's, {staged_reads} rows read", if t == gpu { "every token" } else { "NOT" }))
            );
        }
    }
    Ok(ok_all)
}

/// How far a row that the model leaves a block draft model may be from the reference model's own, a share of its size, in the middle one of a run's rows.
#[cfg(feature = "dev")]
const TAPS_OFF: f64 = 0.1;

/// Where a case's block draft model of its own checkpoint is, in the case's directory (`draftcheck`'s `dense`, `muse-glimmer`).
#[cfg(feature = "dev")]
const DRAFTER: &str = "drafter";

/// The model of `case` in `dir` alone, and drafting with its head `k` tokens a round, each by its family's loader (`sim`: the compressed attention's model
/// with the release's simulated quantizations, else without).
#[cfg(feature = "dev")]
fn engines(case: &str, dir: &std::path::Path, o: &super::Opts, k: usize, sim: bool) -> Result<(Dyn, Dyn)> {
    Ok(match case {
        "qwen4x" => {
            let experts = super::qwen4x::experts_at(o.layout);
            (super::qwen4x::load_level(dir, o, experts)?, super::qwen4x::load_drafting(dir, o, experts, k)?)
        }
        "deepseek-v4" | "deepseek-v41" => (super::deepseek_v4::load_sim(dir, o, sim)?, super::deepseek_v4::load_drafting(dir, o, k, Some(sim))?),
        "qwen35" => (super::qwen35::load(dir, o)?, super::qwen35::load_drafting(dir, o, k)?),
        "nemotron-h" => {
            let level = o.layout.unwrap_or(super::Layout::Tiered);
            (super::nemotron::load(dir, o, level)?, super::nemotron::load_drafting(dir, o, level, k)?)
        }
        "dense" | "muse-glimmer" => {
            let m = crate::runtime::config::ModelConfig::load(dir)?;
            (super::dense::load_of(dir, &m, o)?, super::dense::load_drafting(dir, &m, o, &dir.join(DRAFTER), k)?)
        }
        // (at the level the options hold: `load_dyn` asks a name for the families whose experts have one of their own)
        _ if crate::logits::block_beside(case).is_some() => {
            let level = match o.layout {
                Some(super::Layout::Int6) => "kestrel",
                Some(super::Layout::Int5) => "linnet",
                Some(super::Layout::Int4) => "wren",
                _ => "penguin",
            };
            (crate::logits::load_dyn(case, dir, o, level)?, crate::logits::load_drafting_dyn(case, dir, o, k)?)
        }
        _ => (super::glm::load_plain(dir, o)?, super::glm::load_plain_drafting(dir, o, k)?),
    })
}

/// `check`'s parts on the model of `case` in `dir`: whether the drafted generations are the model's alone, bit for bit (and across the stages of `split`
/// where it cuts any: the one GPU's rounds too), and whether the head is within its bound.
#[cfg(feature = "dev")]
fn check_on(
    case: &str,
    dir: &std::path::Path,
    level: &str,
    (k, tokens, chunk): (usize, usize, usize),
    split: &(Vec<usize>, Vec<i32>),
    sim: bool,
    plant: Option<super::block::Astray>,
) -> Result<(bool, bool)> {
    use crate::logits::{compare, level_layout, Bound, Fixture, HeadRef, HeadRow, Row};
    let layout = level_layout(level)?;
    let o = super::Opts { ctx: 1024, chunk, part: 0, graph: true, device: 0, layout };
    let fx = Fixture::read(&crate::packcheck::source_dir().join(format!("tests/logits/{}.json.gz", crate::logits::case_of_form(case))))?;
    let bound = fx.bounds.first().map(|b| b.bound.clone()).ok_or_else(|| Error(format!("the {case} fixture has no bound")))?;
    let (mut plain, mut drafted) = engines(case, dir, &o, k, sim)?;
    // (a head that goes on from every row's state has a prompt's pass run all its rows to the end: the model alone does too, else its last row is made by the kernels of a few rows, whose last bits are others)
    if !drafted.reads_few() {
        plain.few.way.set(super::read_rows::Way::Whole);
    }
    // (a block head drafts at most its block a round)
    let own_k = match drafted.draft.as_ref().map(|x| &x.p.d) {
        Some(h) => block_of(h).map(|b| b.0).or(super::block::front(h).map(|(b, _, first, _)| b - first)).map_or(k, |b| k.min(b)),
        None => k,
    };
    if plant == Some(super::block::Astray::Taps) {
        if !dir.join(DRAFTER).is_dir() {
            return err(format!("draftcheck {case} --plant taps: the taps of a block draft model of a checkpoint of its own"));
        }
        super::block::taps_before_the_add(&mut drafted.big.d);
    } else if plant == Some(super::block::Astray::Mask) {
        match &drafted.kblock {
            Some(b) if b.has_own_rows() => b.astray.set(plant),
            _ => return err(format!("draftcheck {case} --plant mask: its draft model has no row of the embedding of its own (CASE+own's has)")),
        }
    } else if plant == Some(super::block::Astray::Cut) {
        let front = drafted.draft.as_ref().and_then(|x| super::block::front(&x.p.d).map(|f| (f.0 - f.2, super::block::cuts(&x.p.d))));
        match (&drafted.kblock, front) {
            (Some(b), Some((guesses, false))) if own_k < guesses => b.astray.set(plant),
            _ => return err(format!("draftcheck {case} --plant cut: a drafter whose rows read each other in both directions (CASE+block's do) and fewer guesses than its block makes")),
        }
    } else if plant.is_some() {
        match &drafted.kblock {
            Some(b) if drafted.draft.as_ref().and_then(|x| super::block::front(&x.p.d)).is_some_and(|f| f.3.is_some()) => b.astray.set(plant),
            _ => return err(format!("draftcheck {case} --plant: its drafter chooses among no pairs (the dense case's does)")),
        }
    }
    let vocab = plain.big.d.vocab;
    let mut staged = match split {
        (cuts, _) if cuts.is_empty() => None,
        (cuts, devices) if case == "qwen4x" => match super::qwen4x::open_split(dir, &o, super::qwen4x::experts_at(o.layout), cuts, devices, Some(k))? {
            super::split::Run::Split(s) if s.drafting() => Some(s),
            _ => return err(format!("draftcheck --split {cuts:?}: the stages do not draft")),
        },
        _ => return err(format!("draftcheck {case} --split: the check across stages takes the qwen4x case")),
    };
    let (short, _, long) = crate::logits::standard_tokens(vocab);
    // (the compressed attention's compressors' ratios past 1: their windows' boundaries)
    let ratios: std::collections::BTreeSet<usize> =
        plain.big.d.layers.iter().flatten().filter_map(|op| if let Op::Compress { ratio, .. } = *op { Some(ratio) } else { None }).filter(|&r| r > 1).collect();
    let (mut bits_ok, mut held_ok) = (true, true);
    drafted.trace_head(true);
    // (a model whose verify pass is refused, a state in it that `rewind` does not go back in: its head follows the model's steps, and the steps' rows are held to
    // the model's alone)
    let follows = super::unverifiable_op(&drafted.big.d).map(super::rows::op_name);
    for (what, prompt) in [("a prompt of 24", &short), ("a prompt of 150", &long)] {
        // the model alone: its greedy tokens and each one's row of logits
        plain.reset()?;
        let mut s = plain.prefill(prompt)?;
        let (mut want, mut want_rows) = (vec![s.token], vec![plain.logits()?]);
        // (k more than asked: the drafts given below)
        while want.len() < tokens + k + 1 {
            s = plain.step(s.token)?;
            want.push(s.token);
            want_rows.push(plain.logits()?);
        }
        if let Some(op) = &follows {
            drafted.reset()?;
            let mut s = drafted.prefill(prompt)?;
            let (mut got, mut rows) = (vec![s.token], vec![drafted.logits()?]);
            while got.len() < tokens {
                drafted.head_guesses(s.token, k)?;
                s = drafted.step_followed(s.token)?;
                got.push(s.token);
                rows.push(drafted.logits()?);
            }
            let same = rows.iter().zip(&want_rows).filter(|(a, b)| a == b).count();
            let ok = got == want[..tokens] && same == tokens;
            bits_ok &= ok;
            println!(
                "{} followed by its head (no verify pass: {op}), {what}, {tokens} tokens: {} the model's alone, rows of logits the same bits {same} of {tokens}",
                if ok { "PASS" } else { "FAIL" },
                if ok { "every token" } else { "NOT" }
            );
            continue;
        }
        // (the drafts given: the model's own next tokens, round r's (r mod (k + 1))-th changed (none where that is k), so that every count of drafts kept, 0 to
        // k, is gone back to: a random head's own drafts are seldom the model's)
        let given = |r: usize, at: usize| -> Option<Vec<u32>> {
            let mut d: Vec<u32> = want[at..at + k].to_vec();
            if let Some(x) = d.get_mut(r % (k + 1)) {
                *x = (*x + 1) % vocab as u32;
            }
            Some(d)
        };
        // (a run against the model alone: every token and row of logits; the rows the same and the first token apart)
        let judge = |got: &[u32], rows: &[Vec<f32>]| {
            let same = rows.iter().zip(&want_rows).filter(|(a, b)| a == b).count();
            (got == &want[..tokens] && same == tokens, same, got.iter().zip(&want).position(|(a, b)| a != b))
        };
        let tokens_said = |got: &[u32]| if got == &want[..tokens] { "every token" } else { "NOT" };
        // drafted: the prompt's row, then each round's tokens and its verify rows' logits
        let (got, rows, own) = drafted_run(&mut drafted, prompt, tokens, &|_, _| None)?;
        let ((ok, same, first), kept) = (judge(&got, &rows), own.iter().map(|r| r.len() - 1).sum::<usize>());
        bits_ok &= ok;
        if !ok {
            // (where a round's verify rows part from the steps': the first operation whose rows do, layer by layer)
            match first_apart(&mut plain, &mut drafted, prompt) {
                Ok(Some(at)) => println!("     the first round's verify pass parts from the steps at {at}"),
                Ok(None) => println!("     the first round's verify pass is the steps' at every operation of every layer"),
                Err(e) => println!("     the first round's operations not compared: {}", e.msg),
            }
            drafted.trace_head(true);
        }
        // (the acceptance of the head's own drafts: of the random model, no quality)
        let made = own.len() * own_k;
        println!(
            "{} drafted {what}, {tokens} tokens: {} the model's alone, rows of logits the same bits {same} of {tokens}{}; {} rounds of {own_k} drafts, {kept} drafts kept ({:.2} tokens a round; acceptance {kept} of {made}, {:.1}%)",
            if ok { "PASS" } else { "FAIL" },
            tokens_said(&got),
            first.map_or(String::new(), |i| format!(" (the first token apart: {i}, {} against {})", got[i], want[i])),
            own.len(),
            tokens as f64 / own.len().max(1) as f64,
            100.0 * kept as f64 / made.max(1) as f64
        );
        let kept_by = |rounds: &[Vec<u32>]| {
            let mut by = vec![0usize; k + 1];
            rounds.iter().for_each(|r| by[(r.len() - 1).min(k)] += 1);
            by
        };
        let (got, rows, rounds) = drafted_run(&mut drafted, prompt, tokens, &given)?;
        let ((ok, same, _), by) = (judge(&got, &rows), kept_by(&rounds));
        // (a compressed attention's: the rounds whose refused rows completed a window of one of its compressors (its ratios past 1), which `rewind` went back
        // across; a round at n0 checks k drafts, keeps the tokens it gives but the last, and refuses the rows after them)
        let (mut n0, mut crossed) = (prompt.len(), 0);
        for r in &rounds {
            crossed += (n0 + r.len()..=n0 + k).any(|q| ratios.iter().any(|&x| (q + 1) % x == 0)) as usize;
            n0 += r.len();
        }
        let ok = ok && by.iter().all(|&c| c > 0) && (ratios.is_empty() || crossed > 0);
        bits_ok &= ok;
        println!(
            "{} drafts given, {what}, {tokens} tokens: {} the model's alone, rows of logits the same bits {same} of {tokens}; {} rounds, of each count of drafts kept 0 to {k}: {by:?}{}",
            if ok { "PASS" } else { "FAIL" },
            tokens_said(&got),
            rounds.len(),
            if ratios.is_empty() { String::new() } else { format!("; {crossed} rounds went back across a compressed block's boundary (ratios {ratios:?})") }
        );
        // across the stages: the head's own drafts (each round the one GPU's), then the drafts given
        if let Some(st) = staged.as_mut() {
            let (got, rows, rounds) = drafted_run(st, prompt, tokens, &|_, _| None)?;
            let (ok, same, first) = judge(&got, &rows);
            let ok = ok && rounds == own;
            bits_ok &= ok;
            println!(
                "{} drafted across the stages {:?} on GPUs {:?}, {what}: {} the model's alone, rows of logits the same bits {same} of {tokens}{}; {} rounds, {} the one GPU's round for round",
                if ok { "PASS" } else { "FAIL" },
                split.0,
                split.1,
                tokens_said(&got),
                first.map_or(String::new(), |i| format!(" (the first token apart: {i}, {} against {})", got[i], want[i])),
                rounds.len(),
                if rounds == own { "every one" } else { "NOT" }
            );
            let (got, rows, rounds) = drafted_run(st, prompt, tokens, &given)?;
            let ((ok, same, _), by) = (judge(&got, &rows), kept_by(&rounds));
            let ok = ok && by.iter().all(|&c| c > 0);
            bits_ok &= ok;
            println!(
                "{} drafts given across the stages, {what}: {} the model's alone, rows of logits the same bits {same} of {tokens}; {} rounds, of each count of drafts kept 0 to {k}: {by:?}",
                if ok { "PASS" } else { "FAIL" },
                tokens_said(&got),
                rounds.len()
            );
        }
    }
    // the head against the reference, a row of each pass on the state and the token it read, its experts and its indexer's picks the head's own
    let blocks = drafted.trace_block();
    let passes = drafted.trace_head(false);
    if follows.is_none() {
        bits_ok &= sampled_drafts(&mut drafted, staged.as_mut(), &[&short, &long], tokens)?;
    }
    if !blocks.is_empty() {
        held_ok &=
            blocks_held(dir, &blocks, &fx, &bound, sim, layout.filter(|l| matches!(l, super::Layout::Int6 | super::Layout::Int5 | super::Layout::Int4)))?;
        return Ok((bits_ok, held_ok));
    }
    let w = passes.first().map_or(0, |p| p.streams.len() / p.tokens.len().max(1));
    let widen = |v: &[u16]| -> Vec<f32> { v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect() };
    let mut rows = Vec::new();
    let mut last_of = Vec::new();
    for p in &passes {
        for (i, &t) in p.tokens.iter().enumerate() {
            let take = (p.k > 0).then(|| p.routes[i * p.k..(i + 1) * p.k].iter().map(|&e| e as usize).collect());
            let picks = p.picks.first().and_then(|x| x.picks.get(i).cloned());
            rows.push(HeadRow { pos: (p.pos + i) as u32, token: t, streams: widen(&p.streams[i * w..(i + 1) * w]), take, picks });
        }
        last_of.push(rows.len() - 1);
    }
    let engine: Vec<Vec<f32>> = passes.iter().map(|p| p.logits.clone()).collect();
    // (a prompt run after the other begins a new sequence: the reference's head too)
    // (at a lossy level the reference's matrices are the ones the engine holds, decoded: the bound is of the arithmetic, not of the level's codes, whose own
    // distance is said after it, against the reference with the release's values)
    let lossy = matches!(layout, Some(super::Layout::Int6 | super::Layout::Int5 | super::Layout::Int4));
    let packed = if lossy { crate::pack::packed_layouts(dir, layout.unwrap_or(super::Layout::Tiered))? } else { Default::default() };
    let mut on_choices = Vec::new();
    let mut on_release = Vec::new();
    let mut own = Vec::new();
    let (mut apart, mut picks_apart) = (0, 0);
    for part in split_sequences(&rows, &last_of) {
        let HeadRef { logits: r, routes, .. } = crate::logits::ref_head_at(dir, &part.rows, |_| {}, &packed)?;
        if lossy {
            let r = crate::logits::ref_head(dir, &part.rows, |_| {})?.logits;
            on_release.extend(part.last.iter().map(|&i| r[i].clone()));
        }
        let free: Vec<HeadRow> = part.rows.iter().map(|x| HeadRow { take: None, picks: None, ..x.clone() }).collect();
        let HeadRef { logits: f, routes: froutes, picks: fpicks, .. } = crate::logits::ref_head_at(dir, &free, |_| {}, &packed)?;
        let set = |v: &[usize]| {
            let mut v = v.to_vec();
            v.sort_unstable();
            v
        };
        apart += routes.iter().zip(&froutes).filter(|(a, b)| set(&a.1) != set(&b.0)).count();
        picks_apart += part.rows.iter().zip(&fpicks).filter(|(x, p)| x.picks.as_ref().is_some_and(|e| *e != p.0)).count();
        on_choices.extend(part.last.iter().map(|&i| r[i].clone()));
        own.extend(part.last.iter().map(|&i| f[i].clone()));
    }
    let held = |refs: &[Vec<f32>]| -> Result<crate::logits::Verdict> {
        let f = Fixture { rows: refs.iter().map(|l| Row::from_logits(l)).collect::<Result<_>>()?, ..fx.clone() };
        Ok(compare(&f, &bound, &engine))
    };
    let (v, raw) = (held(&on_choices)?, held(&own)?);
    held_ok &= v.ok;
    let bound_s = match &bound {
        Bound::Kl { mean, max, top1 } => format!("KL mean {mean:.1e}, max {max:.1e}, top-1 {top1}"),
        Bound::Bits => "bits".into(),
    };
    println!(
            "{} the draft head against the CPU reference on its own choices, {} passes ({} rows): KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}; bound {bound_s}{}",
            if v.ok { "PASS" } else { "FAIL" },
            passes.len(),
            rows.len(),
            v.mean_kl,
            v.max_kl,
            v.top1.0,
            v.top1.1,
            v.max_dlogit,
            if v.notes.is_empty() { String::new() } else { format!(" ({})", v.notes.join("; ")) }
        );
    println!(
        "     on the reference's own choices: KL mean {:.2e} max {:.2e}, best token {}/{}; its experts apart from the head's at {apart} of {} rows, its indexer's picks at {picks_apart}",
        raw.mean_kl,
        raw.max_kl,
        raw.top1.0,
        raw.top1.1,
        rows.len()
    );
    // (the rows held that the head's attention read by no pick, though it has an indexer: a run whose passes are short enough for one to lie wholly under the budget holds some. A row that read one
    // token too many or too few is still within the bound above, so each is held to itself read by its picks. The two kernels add a row's tokens in groups of their own, so a sum's last bit may
    // differ: at most 1 in 10 of the logits may. On an RTX 4080 SUPER 0 of 24,576 did; with the start of the pass before in place of the pass's own 7,120 of 16,384, and with one position
    // too many 15,061 of 16,384. Those were counted on logits of 16 bits, and so they are here: as floats, one last bit in a row's sum moves most of that row's logits by a little)
    if let Some(below) = drafted.picks.as_ref().map(|r| r.whole.get()).filter(|&w| w > 1) {
        let whole: Vec<(&HeadPass, &Vec<f32>)> =
            passes.iter().filter(|p| p.whole == p.tokens.len()).filter_map(|p| p.by_picks.as_ref().map(|l| (p, l))).collect();
        let (n, after) = (whole.len(), whole.iter().filter(|(p, _)| p.pos > 0).count());
        let values = n * drafted.big.d.vocab;
        let both = || whole.iter().flat_map(|(p, l)| p.logits.iter().zip(l.iter()));
        let other = both().filter(|&(&a, &b)| crate::hb_codec::bf16(a) != crate::hb_codec::bf16(b)).count();
        let most = both().map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let due = chunk > k + 1 && 2 * chunk <= below;
        let ok = other * 10 <= values && (!due || after > 0);
        held_ok &= ok;
        println!(
            "{} the head's rows that read every token by plain attention, under its indexer's budget (positions below {below}), against the same rows by their picks: {n} rows, {after} of them in passes that begin after position 0, {other} of {values} logits with other bits at 16, the largest difference {most:.2e}",
            match (ok, n) {
                (true, 0) => "    ",
                (true, _) => "PASS",
                _ => "FAIL",
            }
        );
    }
    if lossy {
        let v = held(&on_release)?;
        println!(
            "     (the reference's {} matrices as {level} holds them; with the release's values: KL mean {:.2e} max {:.2e}, best token {}/{})",
            packed.len(),
            v.mean_kl,
            v.max_kl,
            v.top1.0,
            v.top1.1
        );
    }
    Ok((bits_ok, held_ok))
}

/// Where the first drafting round's verify pass after `prompt` parts from the model's steps over the same tokens: for each layer in turn, each operation's
/// slots (`TRACED`) the step wrote, row j of the pass against step j's row; the first (layer, operation, slot, row) apart. None: none.
#[cfg(feature = "dev")]
fn first_apart(plain: &mut Dyn, drafted: &mut Dyn, prompt: &[u32]) -> Result<Option<String>> {
    for l in 0..plain.big.d.layers.len() {
        drafted.reset()?;
        let t0 = drafted.prefill(prompt)?.token;
        drafted.trace_head(true);
        drafted.trace_ops(Some(l));
        drafted.spec_round(t0, None)?;
        let pass = drafted.trace_ops(None);
        // (the round's tokens: the last one, then the head's drafts in the order it made them; a block head's block's)
        let block: Vec<u32> =
            drafted.trace_block().into_iter().find_map(|b| if let BlockTrace::Block { drafts, .. } = b { Some(drafts) } else { None }).unwrap_or_default();
        let heads = drafted.trace_head(false);
        let k = pass.first().map_or(0, |(_, sl)| sl[0].len() / plain.big.d.width(Slot::H).max(1));
        let drafts: Vec<u32> = if block.is_empty() { heads.iter().map(|h| h.draft).collect() } else { block };
        let seq: Vec<u32> = std::iter::once(t0).chain(drafts).take(k).collect();
        plain.reset()?;
        plain.prefill(prompt)?;
        plain.trace_ops(Some(l));
        for &t in &seq {
            plain.step(t)?;
        }
        let steps = plain.trace_ops(None);
        let per = pass.len();
        if steps.len() != per * seq.len() {
            return err(format!("layer {l}: {} operations in the steps, {per} in the verify pass of {} rows", steps.len(), seq.len()));
        }
        for i in 0..per {
            for (j, step) in steps.chunks(per).enumerate() {
                for (si, slot) in super::TRACED.iter().enumerate() {
                    let w = plain.big.d.width(*slot);
                    let now = &step[i].1[si];
                    let wrote = i == 0 || step[i - 1].1[si] != *now;
                    let got = pass[i].1[si].get(j * w..(j + 1) * w);
                    if w > 0 && wrote && got != now.get(..w) {
                        return Ok(Some(format!("layer {l} operation {i} ({}), slot {slot:?}, row {j}", pass[i].0)));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// A block head's passes (`trace_block`: its contexts and its blocks) held to the CPU reference of the kinds (`RefDSpark::draft_taking`): each block on the
/// context of the taps it read (each position's latest context row: a row the model kept), every draft's logits against the reference's on the head's own
/// choices (each of its blocks of experts' choices, the Markov head's tokens before each draft), at the case's `bound` (judged where the release's quantizations
/// are not simulated: `sim` says the figures alone, as logitscheck's third part); the figures on the reference's own choices said beside them, and the model's
/// taps against the reference model's own of each sequence's tokens (`logits::ref_taps`: where the taps are) with the head on those.
#[cfg(feature = "dev")]
fn blocks_held(
    dir: &std::path::Path,
    blocks: &[BlockTrace],
    fx: &crate::logits::Fixture,
    bound: &crate::logits::Bound,
    sim: bool,
    lossy: Option<super::Layout>,
) -> Result<bool> {
    use crate::logits::{compare, Bound, Fixture, Row};
    use crate::runtime::kinds::{Body, Ffn};
    // (a block draft model of its own checkpoint, `draftcheck`'s: the logits held are those of the model's head alone, `Drafted::base`)
    let own_dir = Some(dir.join(DRAFTER)).filter(|d| d.is_dir());
    let (embed, head, mut ds) = match &own_dir {
        // (at a lossy level its matrices are the ones the engine holds, decoded, as `check_on` has a head's)
        Some(x) => crate::logits::ref_drafter(dir, x, lossy)?,
        None => crate::logits::ref_dspark(dir)?,
    };
    let form = ds.head.dspark.clone().ok_or_else(|| Error("a block head without its form".into()))?;
    let widen = |v: &[u16]| -> Vec<f32> { v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect() };
    let block = ds.head.dspark.as_ref().map_or(1, |x| x.block).max(1);
    let width = ds.head.dspark.as_ref().map_or(0, |x| x.targets.len()) * ds.hidden;
    let moe: Vec<usize> = (0..ds.blocks.len()).filter(|&b| matches!(ds.blocks[b].block.body, Body::Ffn(Ffn::Moe(_)))).collect();
    // (each sequence: its tokens and the model's taps by position, and its blocks (the context they read, their trace))
    struct SeqOf<'a> {
        tokens: Vec<u32>,
        taps: Vec<Vec<f32>>,
        blocks: Vec<(Vec<Vec<f32>>, &'a BlockTrace)>,
    }
    let mut seqs: Vec<SeqOf> = Vec::new();
    for t in blocks {
        match t {
            BlockTrace::Context { pos, tokens, taps } => {
                if *pos == 0 || seqs.is_empty() {
                    seqs.push(SeqOf { tokens: Vec::new(), taps: Vec::new(), blocks: Vec::new() });
                }
                let s = seqs.last_mut().expect("a sequence");
                // (a context row takes its position's place: the rows the model kept)
                if *pos > s.taps.len() || width == 0 || taps.len() != tokens.len() * width {
                    return err(format!("a block head's context at {pos}, where {} positions were held before it (taps {width} wide)", s.taps.len()));
                }
                (s.taps.truncate(*pos), s.tokens.truncate(*pos));
                s.taps.extend(taps.chunks(width).map(widen));
                s.tokens.extend(tokens);
            }
            BlockTrace::Block { pos, .. } => {
                let s = seqs.last_mut().ok_or_else(|| Error("a block before any context".into()))?;
                if *pos > s.taps.len() {
                    return err(format!("a block at {pos} on a context of {}", s.taps.len()));
                }
                s.blocks.push((s.taps[..*pos].to_vec(), t));
            }
        }
    }
    #[derive(Default)]
    struct PairsSeen {
        rows: usize,
        chosen: usize,
        candidates: usize,
        others: usize,
        /// The largest difference of the reference's logits between a candidate only it has and one only the head has.
        apart: f32,
        most: f32,
    }
    let mut pairs = PairsSeen::default();
    let mut rows_of = std::collections::BTreeSet::new();
    // (the head on a context: each draft's logits on the head's own choices, on the reference's own, and the counts apart; `take`: on the head's choices)
    let mut draft_on = |c: &[Vec<f32>], t: &BlockTrace, take: bool| -> Result<(Vec<Vec<f32>>, usize, usize, Vec<u32>)> {
        let BlockTrace::Block { anchor, drafts, logits, scores, routes, .. } = t else { unreachable!() };
        if routes.len() != moe.len() {
            return err(format!("{} blocks of experts traced of the head's {}", routes.len(), moe.len()));
        }
        for (&b, (_, ids)) in moe.iter().zip(routes) {
            let k = (ids.len() / block).max(1);
            ds.blocks[b].take = if take { ids.chunks(k).map(|r| r.iter().map(|&e| e as usize).collect()).collect() } else { Default::default() };
            ds.blocks[b].routed = Some(Vec::new());
        }
        // (the reference's block is whole, so that one the engine cut has to be the first rows of it; where a drafter that reads both ways is cut by hand, the reference is cut with it)
        if let Some(x) = ds.head.dspark.as_mut().filter(|_| own_dir.is_some() && super::block::cut_asked() == Some(2)) {
            x.block = form.block - form.guesses() + logits.len();
        }
        rows_of.insert(logits.len());
        let r = ds.draft_taking(c, *anchor, &embed, &head, if take { drafts } else { &[] })?;
        let (mut rows, mut apart) = (0, 0);
        for &b in &moe {
            let rt = ds.blocks[b].routed.take().unwrap_or_default();
            rows += rt.len();
            apart += rt.iter().filter(|x| x.own.iter().collect::<std::collections::BTreeSet<_>>() != x.ids.iter().collect()).count();
            ds.blocks[b].take.clear();
        }
        // (a choice among pairs: the engine's candidates and their scores after its own token before them against the reference's; its token its best one's)
        for (j, s) in scores.iter().enumerate().take(if take { drafts.len() } else { 0 }) {
            let best = s.iter().fold(None, |b: Option<&(u32, f32)>, x| if b.is_none_or(|b| x.1 > b.1) { Some(x) } else { b });
            pairs.rows += 1;
            pairs.chosen += (best.map(|b| b.0) == Some(drafts[j])) as usize;
            let own: std::collections::BTreeSet<usize> = s.iter().map(|x| x.0 as usize).collect();
            let only =
                r.logits[j].iter().enumerate().filter(|x| x.1.is_finite() && !own.contains(&x.0)).map(|x| r.base[j][x.0]).fold(f32::NEG_INFINITY, f32::max);
            for &(c, z) in s {
                match r.logits[j].get(c as usize) {
                    Some(w) if w.is_finite() => pairs.most = pairs.most.max((z - w).abs()),
                    _ => {
                        pairs.others += 1;
                        pairs.apart = pairs.apart.max(only - r.base[j].get(c as usize).copied().unwrap_or(f32::NEG_INFINITY));
                    }
                }
            }
            pairs.candidates += s.len();
        }
        let r_logits = if own_dir.is_some() { r.base } else { r.logits };
        let m = logits.len().min(r_logits.len());
        Ok((r_logits[..m].to_vec(), rows, apart, r.tokens))
    };
    let (mut engine, mut on_choices, mut own, mut on_ref) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // (a long run's blocks: about 64 of them, evenly spread over the run)
    let every = (seqs.iter().map(|s| s.blocks.len()).sum::<usize>() / 64).max(1);
    let mut of_run = 0;
    let (mut passes, mut routes_apart, mut routed, mut tokens_apart, mut taps_rel) = (0, 0, 0, 0, Vec::new());
    for s in &seqs {
        // (the reference model's own taps of the sequence's tokens: each row's difference from the model's relative to its size, L2)
        let want = match &own_dir {
            Some(_) => crate::logits::ref_taps_beside(dir, &s.tokens, &form)?,
            None => crate::logits::ref_taps(dir, &s.tokens)?,
        };
        for (a, b) in s.taps.iter().zip(&want) {
            let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (x, y)| (d + ((x - y) as f64).powi(2), n + (*y as f64).powi(2)));
            taps_rel.push((d / n.max(1e-30)).sqrt());
        }
        for (c, t) in &s.blocks {
            let BlockTrace::Block { pos, drafts, logits, .. } = t else { unreachable!() };
            of_run += 1;
            if of_run % every != 0 {
                continue;
            }
            passes += 1;
            let (r, rows, apart, _) = draft_on(c, t, true)?;
            (routed, routes_apart) = (routed + rows, routes_apart + apart);
            engine.extend(logits[..r.len()].iter().cloned());
            let (f, _, _, toks) = draft_on(c, t, false)?;
            tokens_apart += toks.iter().zip(drafts).filter(|(a, b)| a != b).count();
            own.extend(f[..r.len()].iter().cloned());
            on_ref.extend(draft_on(&want[..*pos], t, false)?.0[..r.len()].iter().cloned());
            on_choices.extend(r);
        }
    }
    let held = |refs: &[Vec<f32>]| -> Result<crate::logits::Verdict> {
        let f = Fixture { rows: refs.iter().map(|l| Row::from_logits(l)).collect::<Result<_>>()?, ..fx.clone() };
        Ok(compare(&f, bound, &engine))
    };
    let (v, raw, taps) = (held(&on_choices)?, held(&own)?, held(&on_ref)?);
    let bound_s = match bound {
        Bound::Kl { mean, max, top1 } => format!("KL mean {mean:.1e}, max {max:.1e}, top-1 {top1}"),
        Bound::Bits => "bits".into(),
    };
    println!(
        "{} the {} against the CPU reference on its own choices, {passes} blocks ({} drafts): KL mean {:.2e} max {:.2e}, best token {}/{}, largest logit difference {:.4}; bound {bound_s}{}{}",
        if sim { "SAID" } else if v.ok { "PASS" } else { "FAIL" },
        if own_dir.is_some() { "block draft model" } else { "DSpark head" },
        engine.len(),
        v.mean_kl,
        v.max_kl,
        v.top1.0,
        v.top1.1,
        v.max_dlogit,
        if sim { " (the release's quantizations simulated: not judged)" } else { "" },
        if v.notes.is_empty() { String::new() } else { format!(" ({})", v.notes.join("; ")) }
    );
    println!("     the rows of a block that guess: {rows_of:?} of {}", form.guesses());
    println!(
        "     on the reference's own choices: KL mean {:.2e} max {:.2e}, best token {}/{}; its experts apart from the head's at {routes_apart} of {routed} rows, its drafts at {tokens_apart} of {}",
        raw.mean_kl,
        raw.max_kl,
        raw.top1.0,
        raw.top1.1,
        engine.len()
    );
    taps_rel.sort_by(f64::total_cmp);
    let at = |q: f64| taps_rel.get(((taps_rel.len() as f64 - 1.0) * q) as usize).copied().unwrap_or(0.0);
    println!(
        "     the model's taps against the reference model's own on its own choices ({} sequences, {} rows): a row's difference relative to its size: median {:.2e}, 90% {:.2e}, largest {:.2e}; the head on those taps and its own choices: KL mean {:.2e} max {:.2e}, best token {}/{}",
        seqs.len(),
        taps_rel.len(),
        at(0.5),
        at(0.9),
        at(1.0),
        taps.mean_kl,
        taps.max_kl,
        taps.top1.0,
        taps.top1.1
    );
    // (a block draft model's taps are placed in the model's own operations, whatever its layers are (`block::taps`): where the model's matrices are the release's they are held to the reference's)
    let taps_ok = own_dir.is_none() || lossy.is_some() || !taps_rel.is_empty() && at(0.5) <= TAPS_OFF;
    if own_dir.is_some() && lossy.is_none() {
        println!(
            "{} the model's taps are the reference model's: a row's median difference {:.2e} of its size, of {TAPS_OFF} at most",
            if taps_ok { "PASS" } else { "FAIL" },
            at(0.5)
        );
    }
    // (a score is a logit and a product of rank values: its difference is held to the logits' own largest, a product's beside it. Of two
    // tokens that the head and the reference rank the other way about, the logits lie no farther apart than both differ from the reference's together: twice it)
    let pairs_ok = pairs.chosen == pairs.rows && pairs.apart <= 2.0 * v.max_dlogit && pairs.most <= 4.0 * v.max_dlogit.max(0.01);
    if form.flash.as_ref().is_some_and(|f| f.pairs.is_some()) {
        println!(
            "{} the choice among pairs on its own choices: {} rows, the token its best candidate's in {}; {} of {} candidates not the reference's, the farthest {:.4} apart from one it has in its place (at most {:.4}), the largest difference of a score {:.4} (at most {:.4})",
            if pairs_ok && pairs.rows > 0 { "PASS" } else { "FAIL" },
            pairs.rows,
            pairs.chosen,
            pairs.others,
            pairs.candidates,
            pairs.apart,
            2.0 * v.max_dlogit,
            pairs.most,
            4.0 * v.max_dlogit.max(0.01)
        );
        return Ok(v.ok && pairs_ok && pairs.rows > 0 && taps_ok);
    }
    Ok(sim || v.ok && taps_ok)
}

/// The head's rows of each sequence (a row at position 0 begins one), and where each pass's last row is among them.
#[cfg(feature = "dev")]
struct Seq {
    rows: Vec<crate::logits::HeadRow>,
    last: Vec<usize>,
}

#[cfg(feature = "dev")]
fn split_sequences(rows: &[crate::logits::HeadRow], last_of: &[usize]) -> Vec<Seq> {
    let mut out: Vec<Seq> = Vec::new();
    let mut from = 0;
    for (i, r) in rows.iter().enumerate() {
        if r.pos == 0 || out.is_empty() {
            out.push(Seq { rows: Vec::new(), last: Vec::new() });
            from = i;
        }
        let s = out.last_mut().expect("a sequence");
        s.rows.push(r.clone());
        if last_of.contains(&i) {
            s.last.push(i - from);
        }
    }
    out
}

#[cfg(all(test, feature = "dev"))]
mod tests {
    use super::{left, reads_rings, state, Kept};
    use crate::dynamic::{gemma4, MtpFront, NormW, Op, Slot};

    /// Which draft model follows several sequences with no keys of its own: Gemma 4's, each of whose attentions reads a ring of the model's. Not one of which a layer writes keys, as every layer of the
    /// model itself does.
    #[test]
    fn a_draft_model_follows_where_it_only_reads_the_models_keys() {
        let c = crate::gemma4::ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, false).unwrap();
        let mut d = gemma4::describe_draft(&c, &c);
        assert!(reads_rings(&d) && !reads_rings(&gemma4::describe(&c)));
        // (it goes on from the model's normed state, and leaves the next guess's where its own input is)
        assert!(state(&d) == Slot::H && left(&d, 9, &[2, 5, 8], false) == (Slot::Hid, vec![0, 1, 2]));
        let writes = d.layers.iter_mut().flatten().find_map(|op| if let Op::Attn(a) = op { Some(&mut a.writes) } else { None });
        *writes.expect("an attention") = true;
        assert!(!reads_rings(&d));
    }

    /// Where the next guesses go on from, by what a head goes on from: the residual streams stay at the rows they were made at, the final normed state moves with the logits' input to the pass's last
    /// rows, and a brief pass moves the rows asked for to its first with all that is left at them.
    #[test]
    fn a_next_guess_goes_on_from_its_own_row() {
        let c = crate::gemma4::ConfigG4::parse(crate::logits::GEMMA4_RANDOM_CONFIG, None, false).unwrap();
        let with = |front: MtpFront| {
            let mut d = gemma4::describe_draft(&c, &c);
            d.post = None;
            d.first = Op::MtpIn { norm_embed: 0, norm_hidden: 1, front };
            d
        };
        let (streams, joined) = (MtpFront::Streams { embed: 0, hidden: 1 }, MtpFront::Joined { eh: 0, norm: NormW::Plain });
        let ask = [2, 5, 8];
        for (d, slot, whole) in [(with(streams), Slot::S, vec![2, 5, 8]), (with(joined), Slot::H, vec![9, 10, 11])] {
            assert!(left(&d, 12, &ask, false) == (slot, whole) && left(&d, 12, &ask, true) == (slot, vec![0, 1, 2]) && state(&d) == slot);
        }
    }

    /// The counts of a reply of seven tokens and the guesses made before each: a guess counts where it and those before it are the tokens written, the places without
    /// all their tokens after them left out, and a round goes on from the token after its kept guesses.
    #[test]
    fn the_guesses_kept_are_the_tokens_written() {
        let tokens = [5, 6, 7, 8, 9, 10, 11];
        // (places 0 to 6: both right; the first right; none, though the second is; both; one; and two past the last place that has two tokens after it)
        let guesses: Vec<Vec<u32>> = [[6, 7], [7, 0], [0, 9], [9, 10], [10, 0], [11, 0], [0, 0]].iter().map(|g| g.to_vec()).collect();
        let k = Kept::of(&tokens, &guesses, 2);
        assert_eq!((k.places, k.kept.clone(), k.tokens), (5, vec![4, 2], 5));
        // (a guess a round: from place 0 to 2, 3, 5; two guesses a round: from 0 to 3, then past the end)
        assert_eq!(k.rounds, [3, 2]);
        let mut sum = Kept::default();
        (sum.add(&k), sum.add(&k));
        assert_eq!((sum.places, sum.kept, sum.rounds, sum.tokens), (10, vec![8, 4], vec![6, 4], 10));
        assert_eq!(Kept::of(&tokens[..2], &guesses[..2], 2).places, 0);
    }
}
