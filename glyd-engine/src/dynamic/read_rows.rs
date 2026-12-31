//! The end of a pass for the rows that something reads: of a prompt's rows only the last one's scores are read, and of a chunk in the middle of a prompt none. What every row has to leave is its keys and
//! values, or its part of a recurrent state. So after the last operation that writes any (`End::at`) the rows that are read move to the pass's first, and the operations after it, the head's too, run on
//! those alone; an attention there makes every row's keys and values and has the rows that are read attend.
//!
//! The rows that are read are then few, so their products are a decode step's (`Dyn::dec`): another kernel than a prompt's many rows take, with sums rounded elsewhere. So it is not done where replies are
//! exact, nor where something reads the other rows after the pass (`Dyn::reads_few`): a draft head that goes on from every row's state, a check, a record. A pass whose scores are all asked for (a
//! prompt's log-probabilities, an embedding) never asks for it.

use super::attn::AttnOp;
use super::follow::Run;
use super::{copy_d2d_async, head, pieces, Dyn, HeadMix, ModelDesc, Op, Part, Slot, StreamsMix, View};
use crate::ffi::Result;
use std::cell::Cell;

/// Where the rows that nothing reads end.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct End {
    /// The layer and the operation: the last one whose slots `uses` does not name, so every one that writes keys or a state. Every row runs up to it.
    pub(super) at: (usize, usize),
    /// What the operations after it read of what was there before them, the head's too, and how many values apart its rows lie.
    pub(super) slots: Vec<(Slot, usize)>,
    /// The bytes a row of the streams' weights (`Dyn::hcp`), where an operation after it reads them.
    weights: Option<usize>,
}

/// The engine's place in it.
#[derive(Default)]
pub(crate) struct Few {
    /// Whether the pass being made may end for the rows its head reads alone (`Dyn::ask_few`), and whether the last one did.
    asked: Cell<bool>,
    pub(super) ended: Cell<bool>,
    /// In its last attention: the rows of the sequence that are before the one that attends (`Dyn::attn_last`).
    pub(super) past: Cell<usize>,
    /// A check's: how its passes run, how many of them ended so, and how many could not, being one graph of all their rows (`Dyn::end_of`).
    #[cfg(feature = "dev")]
    pub(crate) way: Cell<Way>,
    #[cfg(feature = "dev")]
    pub(crate) passes: Cell<usize>,
    #[cfg(feature = "dev")]
    pub(crate) whole: Cell<usize>,
}

/// How a check has an engine's passes run: as they do, every row to the end, or with a fault that it has to find: the row before each one that is read taken for it, and the keys and values of the rows
/// that nothing reads not stored.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(not(feature = "dev"), allow(dead_code))]
pub(crate) enum Way {
    #[default]
    Few,
    Whole,
    RowBefore,
    KeysOfOne,
}

impl Few {
    pub(super) fn end(&self) {
        self.ended.set(true);
        #[cfg(feature = "dev")]
        self.passes.set(self.passes.get() + 1);
    }

    fn way(&self) -> Way {
        #[cfg(feature = "dev")]
        return self.way.get();
        #[cfg(not(feature = "dev"))]
        Way::Few
    }
}

/// What an operation that takes each row by itself reads, and the slots it writes whole rows of. None: every other operation, and one whose slots are not named here, which then runs on every row.
fn uses(op: &Op) -> Option<(Vec<Slot>, Vec<Slot>)> {
    use Slot::*;
    // (one row's part of a fused product is read in the product's own rows: `View::at`)
    let view = |v: &View| if v.at.is_some() { vec![v.slot, Mix] } else { vec![v.slot] };
    Some(match op {
        Op::Nop => (vec![], vec![]),
        Op::Linear { x, y, .. } | Op::F8Lin { x, y, .. } | Op::Norm { x, y, .. } | Op::RmsNorm { x, y, .. } | Op::LayerNorm { x, y, .. } => {
            (vec![*x], vec![*y])
        }
        Op::Fp8 { x, y, .. } => (vec![*x], vec![*y]),
        Op::LinearAt { x, y, .. } => (view(x), vec![*y]),
        Op::AddNorm { y, .. } | Op::NormAdd { y, .. } => (vec![X, *y], vec![X, H]),
        Op::GeluMul { .. } | Op::GatedAct { .. } | Op::Xielu { .. } => (vec![Gu], vec![M]),
        Op::GateUpSilu { .. } => (vec![H], vec![Gu, M]),
        Op::GatedNorm { .. } | Op::MambaNorm { .. } => (vec![Core, Mix], vec![Core]),
        Op::KdaOut { iq, .. } => ([vec![Core], view(iq)].concat(), vec![Att]),
        Op::Parts { parts, .. } => (vec![Mix], parts.iter().map(|p| p.2).collect()),
        Op::Add { x } => (vec![X, *x], vec![X]),
        Op::GatherHeads { .. } => (vec![Att], vec![Att]),
        Op::GatedResidual { .. } => (vec![X, O], vec![X]),
        // (some columns of a row: the others stay what they were)
        Op::Blend { x, y, .. } | Op::Rows { x, y, .. } | Op::SigmoidGate { x, g: y, .. } => (vec![*x, *y], vec![]),
        Op::NormGate { x, .. } => (vec![*x], vec![]),
        Op::LayerInput { x, y, .. } => (vec![In, *x, *y], vec![]),
        // (a block routed by its tokens reads the pass's, which stay where they are)
        Op::Moe(m) if m.hash.is_none() => (vec![m.x, m.router_input()], vec![m.y]),
        // (their weights over the streams: `weights`)
        Op::StreamsPost { .. } => (vec![S, O], vec![S]),
        Op::StreamsPre { mix: StreamsMix::Gated { .. } | StreamsMix::Hc { .. } | StreamsMix::HcOutside { .. } | StreamsMix::Apart { .. }, .. } => {
            (vec![S], vec![H])
        }
        Op::StreamsHead { mix: HeadMix::Mean | HeadMix::Weighted(_) | HeadMix::WeightedOutside(_) | HeadMix::Gated { .. }, .. } => (vec![S], vec![H]),
        _ => return None,
    })
}

/// How many values apart the rows of slot `s` lie where the operation `op` of the layer `ops` reads them: a slot is as wide as the widest of its operations, and one of narrower rows has them one after
/// another. `cols`: the columns of the matrix a product reads (None: of an FP8 one, where the description alone is at hand, which does not say).
fn apart(d: &ModelDesc, cols: &dyn Fn(&Op) -> Option<usize>, ops: &[Op], op: &Op, s: Slot) -> usize {
    let fused = || ops.iter().find_map(|o| if let Op::Parts { row, .. } = o { Some(*row) } else { None });
    // (what an attention's grouped low rank leaves for the product after it, in a slot that an n-gram block of another layer may have wider rows in)
    let grouped = || {
        ops.iter().find_map(|o| match *o {
            Op::OGroupLora { groups, ol, y, .. } | Op::OGroupLoraStack { groups, ol, y, .. } if y == s => Some(groups * ol),
            _ => None,
        })
    };
    match op {
        Op::LinearAt { x, .. } | Op::KdaOut { iq: x, .. } if s == Slot::Mix && x.at.is_some() => fused().unwrap_or(d.width(s)),
        Op::Linear { .. } | Op::LinearAt { .. } | Op::GateUpSilu { .. } | Op::F8Lin { .. } => cols(op).or_else(grouped).unwrap_or(d.width(s)),
        Op::GeluMul { inter } | Op::Xielu { inter, .. } => 2 * inter,
        Op::GatedAct { inter, act } => inter * (1 + act.gated() as usize),
        Op::GatedNorm { row, .. } | Op::MambaNorm { row, .. } | Op::Parts { row, .. } if s == Slot::Mix => *row,
        Op::GatedNorm { nv, .. } => nv * 128,
        Op::MambaNorm { di, .. } => *di,
        Op::Blend { width, .. } | Op::SigmoidGate { width, .. } => *width,
        Op::Rows { x, from, to, .. } => *if s == *x { from } else { to },
        Op::GatherHeads { own, .. } => *own,
        Op::LayerInput { x, dim, .. } if s == *x => *dim,
        Op::LayerInput { y, y_row, .. } if s == *y => *y_row,
        _ => d.width(s),
    }
}

/// The matrix of the products whose matrices a description names.
fn matrix(op: &Op) -> Option<usize> {
    match *op {
        Op::Linear { w, .. } | Op::LinearAt { w, .. } | Op::GateUpSilu { w, .. } => Some(w),
        _ => None,
    }
}

/// The columns of the matrix that the product `op` reads, by the description `d`, where that names it.
pub(super) fn described(d: &ModelDesc, op: &Op) -> Option<usize> {
    d.mats.get(matrix(op)?).map(|m| m.cols)
}

impl End {
    /// Where the rows that nothing reads end in a pass of the model `d`, whose head runs; `also`: a slot that is read after the pass beside the head's. `cols`: a product's columns
    /// (`apart`), which the description of a family with a loader of its own does not have (`of_part`).
    pub(super) fn of(d: &ModelDesc, cols: &dyn Fn(&Op) -> Option<usize>, also: Option<Slot>) -> Option<End> {
        let mut live = match d.final_norm {
            Some((_, y, _)) => vec![Slot::X, y],
            None => vec![Slot::H],
        };
        live.extend(also);
        let mut live: Vec<(Slot, usize)> = live.into_iter().map(|s| (s, d.width(s))).collect();
        let mut weights = None;
        for (l, ops) in d.layers.iter().enumerate().rev() {
            for (i, op) in ops.iter().enumerate().rev() {
                let Some((reads, writes)) = uses(op) else {
                    live.retain(|&(s, _)| d.width(s) > 0);
                    return Some(End { at: (l, i), slots: live, weights });
                };
                // (the operation that reads a slot first says how its rows lie)
                live.retain(|(s, _)| !writes.contains(s) && !reads.contains(s));
                for s in reads {
                    if !live.iter().any(|l| l.0 == s) {
                        live.push((s, apart(d, cols, ops, op, s)));
                    }
                }
                match op {
                    Op::StreamsPre { .. } => weights = None,
                    // (a weight a stream, or the 24 values the mixing of four streams is made of)
                    Op::StreamsPost { gated, .. } => weights = Some(4 * if *gated { d.streams() } else { 24 }),
                    _ => {}
                }
            }
        }
        None
    }

    /// `of` the loaded part `p`.
    fn of_part(p: &Part, also: Option<Slot>) -> Option<End> {
        let cols = |op: &Op| match *op {
            Op::F8Lin { w, .. } => Some(p.f8[w].k),
            _ => described(&p.d, op).or_else(|| matrix(op).map(|w| p.mats[w].whole_shape().1)),
        };
        End::of(&p.d, &cols, also)
    }
}

impl Dyn {
    /// Whether a pass of this engine may end for the rows its head reads alone: nothing reads the others after it. A development build's GLYD_ENGINE_READ_ROWS=0 runs every row to the end, to compare.
    /// (The last stage of a model cut across GPUs, each GPU of a group that shares every layer, and experts in the expert cache, whose calls copy in what their own rows choose, end theirs too, so that
    /// their scores are the bits of one GPU that holds everything.)
    pub(crate) fn reads_few(&self) -> bool {
        let off = self.few.way() == Way::Whole || crate::tune!("GLYD_ENGINE_READ_ROWS").as_deref() == Some("0") || crate::tune!("GLYD_OP_PROBE").is_some();
        // (a draft model that reads the model's keys has the state of each sequence's last row, which the head reads too; every other draft goes on from each row's)
        let drafts = self.draft.as_ref().is_none_or(|dr| self.follows.is_some() && head::reads_rings(&dr.p.d));
        // (a development build's planted mistake, which `splitcheck`, `tpcheck`, `nhoffload` and `tiercheck` have to see: every row to the end on one GPU of several, or beside experts in the
        // expert cache, whose scores then have other last bits than those of one GPU that holds everything)
        let planted = crate::tune!("GLYD_ENGINE_STAGE_FAULT").as_deref() == Some("every-row");
        let faulty = planted && !(self.whole_here() && self.big.moe.iter().all(|b| b.store().is_none()));
        !off && !faulty
            && drafts
            && !self.even_sums()
            && !self.verifying.get()
            && !self.both.get()
            && !self.capturing.get()
            && self.stage.last
            && self.lora.is_none()
            && self.dump.is_none()
            && !crate::hb_usage::recording()
            && !crate::calibrate::reading()
            && !self.tracing()
            && !self.products_held()
    }

    /// Where the rows of a pass of which few are read end (`End`), whatever pass runs.
    pub(super) fn rows_end(&self) -> Option<End> {
        End::of_part(&self.big, self.follows.as_ref().and(self.draft.as_ref()).map(|dr| head::state(&dr.p.d)))
    }

    /// Where the rows that nothing reads end in this pass of part `p` over `n` rows, whose head reads `head`; None: every row runs to the end.
    pub(super) fn end_of(&self, p: &Part, n: usize, head: usize, mode: pieces::Mode) -> Option<End> {
        if !self.few.asked.get() || head >= n || !std::ptr::eq(p, &self.big) {
            return None;
        }
        let end = self.rows_end()?;
        // (a pass of pieces, whose graphs are of all its rows, can leave them between two)
        let between = || pieces::role(&p.d.layers[end.at.0][end.at.1]) == pieces::Role::Cut;
        match mode {
            pieces::Mode::Eager => Some(end),
            pieces::Mode::Replay(_) if between() => Some(end),
            _ => {
                #[cfg(feature = "dev")]
                self.few.whole.set(self.few.whole.get() + 1);
                None
            }
        }
    }

    /// A check's: where this engine's passes end for the rows that are read, in words.
    #[cfg(feature = "dev")]
    pub(crate) fn ends_at(&self) -> String {
        match End::of_part(&self.big, None) {
            None => "which have no end".to_string(),
            Some(End { at: (l, i), slots, weights }) => {
                let op = &self.big.d.layers[l][i];
                let how = if matches!(op, Op::Attn(a) if Dyn::asks_few(a)) { "whose last rows attend" } else { "whose every row runs" };
                let name = format!("{op:?}").split([' ', '(']).next().unwrap_or_default().to_string();
                format!("after {name} of layer {l} {how}, with {slots:?}{}", if weights.is_some() { " and the streams' weights" } else { "" })
            }
        }
    }

    /// The rows of a pass of `n` that its head reads, in order: those named (`Dyn::head_rows`), or its last `head`.
    pub(super) fn rows_read(&self, n: usize, head: usize) -> Vec<usize> {
        match self.head_rows.is_empty() {
            true => (n - head..n).collect(),
            false => self.head_rows.clone(),
        }
    }

    /// The rows `read` moved to the pass's first, in every slot that is read after `end`.
    ///
    /// # Safety
    /// The slots hold the pass's rows, and every operation up to `end` is queued.
    pub(super) unsafe fn keep_read(&self, p: &Part, end: &End, read: &[usize]) -> Result<()> {
        let slots = end.slots.iter().map(|&(s, w)| (p.slot(s), w * 2)).chain(end.weights.map(|w| (self.hcp.ptr, w)));
        let before = (self.few.way() == Way::RowBefore) as usize;
        for (at, w) in slots {
            // (in order, each to a place no later one is read from)
            for (to, &from) in read.iter().enumerate().filter(|(to, from)| to != *from) {
                copy_d2d_async(at + (to * w) as u64, at + (from.saturating_sub(before) * w) as u64, w, self.dev.stream)?;
            }
        }
        self.mark("the rows that are read")
    }

    /// Whether an attention can be asked for some of a pass's rows (`attn_last`): its queries read their keys by their positions, with no list or mask made for the whole pass.
    pub(super) fn asks_few(a: &AttnOp) -> bool {
        !a.keys_alone && !a.picked && !a.two_sided && a.kept.is_none() && a.prompt_kept.is_none() && a.dash.is_none()
    }

    /// The attention `a` over the `n` rows of one sequence that an operation runs on now, of which only the last is read (`read`; false: none is): every row's keys and values, and the last row's queries,
    /// which attend as a decode step's do. (12-bit pages in a pass of several sequences: the preparation is made for every row of the pass before, `Dyn::prepped`.)
    ///
    /// # Safety
    /// As `Dyn::attn`.
    pub(super) unsafe fn attn_last(&self, p: &Part, a: &AttnOp, n: usize, pos: (u64, u64), read: bool) -> Result<()> {
        // (as `attn`: a layer whose rows read none after them)
        let pos = if a.in_order { (pos.0, pos.0) } else { pos };
        let prepped = self.prepped.get();
        if a.writes && !prepped {
            self.attn_prep_of(p, a, if self.few.way() == Way::KeysOfOne { 1 } else { n }, pos, (false, true))?;
        }
        if !read {
            return Ok(());
        }
        let (start, by) = (self.start.get(), 4 * (n - 1) as u64);
        self.few.past.set(n - 1);
        self.start.set(start + n - 1);
        let at = (pos.0 + by, pos.1 + by);
        let made = if prepped { Ok(()) } else { self.attn_prep_of(p, a, 1, at, (true, false)) };
        let r = made.and_then(|()| self.attn_read(p, a, 1, at));
        self.few.past.set(0);
        self.start.set(start);
        r
    }

    /// The next pass is one whose head's rows alone are read after it, unless something of this engine reads the others (`reads_few`): said before it, and taken back after it (`false`).
    pub(super) fn ask_few(&self, on: bool) {
        self.few.asked.set(on && self.reads_few());
        if on {
            self.few.ended.set(false);
        }
    }

    /// The rows a draft model that reads the model's keys goes on from after a pass over `spans` (`Run`): each sequence's own, or, where the pass ended for the
    /// rows its head read (`read`), those, at the pass's first.
    pub(super) fn rows_left(&self, spans: &[Run], read: &[usize]) -> Vec<Run> {
        match self.few.ended.get() {
            false => spans.to_vec(),
            true => left(spans, read),
        }
    }
}

/// Whether the last of the `n` rows from row `from` on is among the rows `read` of a pass, where no other of them is; None where one is.
pub(super) fn last_alone(read: &[usize], from: usize, n: usize) -> Option<bool> {
    let mut of = read.iter().filter(|r| (from..from + n).contains(r));
    match (of.next(), of.next()) {
        (None, _) => Some(false),
        (Some(&r), None) if r + 1 == from + n => Some(true),
        _ => None,
    }
}

/// Of the rows of `spans` those of `read`, each at its place there.
fn left(spans: &[Run], read: &[usize]) -> Vec<Run> {
    let of = |row: usize| spans.iter().find(|s| (s.1..s.1 + s.3).contains(&row)).map(|s| (s.0, s.2 + row - s.1));
    read.iter().enumerate().filter_map(|(at, &row)| of(row).map(|(slot, pos)| (slot, at, pos, 1))).collect()
}

#[cfg(test)]
mod tests {
    use super::super::rows;
    use super::*;

    /// Every release's config that lowers, as its loader lowers it: the rows that nothing reads end in one of its last layers, at an operation that is not a row's own, and every operation after it is;
    /// what is moved is what those read. In a model of attention alone that is its last attention.
    #[test]
    fn a_pass_ends_for_the_rows_that_are_read_after_the_last_state() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers");
        let (mut ends, mut shared) = (std::collections::BTreeMap::new(), 0);
        for f in std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).filter(|p| p.extension().is_some_and(|e| e == "json")) {
            let name = f.file_stem().unwrap().to_string_lossy().into_owned();
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
            let Some(c) = h["config"].as_str().and_then(|c| serde_json::from_str(c).ok()) else { continue };
            let Ok(c) = crate::runtime::config::ModelConfig::from_value(&c) else { continue };
            let Ok(d) = super::super::split::lowered_of(&c, 4096) else { continue };
            let cols = |op: &Op| described(&d, op);
            let end = End::of(&d, &cols, None).unwrap_or_else(|| panic!("{name}: no operation that is not a row's own"));
            // (a description that names no matrix, as those of the families with a loader of their own, ends where the matrices say)
            assert_eq!(End::of(&super::super::lower::nameless(&d), &cols, None).as_ref(), Some(&end), "{name}");
            let (l, i) = end.at;
            let after = || d.layers[l][i + 1..].iter().chain(d.layers[l + 1..].iter().flatten());
            assert!(after().all(rows::row_wise), "{name}: an operation on a sequence's state after {:?}", end.at);
            assert!(l + 2 >= d.layers.len(), "{name}: layer {l} of {}", d.layers.len());
            assert!(!end.slots.is_empty() && end.slots.iter().all(|&(s, w)| w > 0 && w <= d.width(s)), "{name}: {end:?}");
            // (the rows lie as the operation that wrote them last laid them)
            for &(s, w) in &end.slots {
                let laid = d.layers[l][..=i].iter().rev().find_map(|op| match *op {
                    Op::Linear { w, y, .. } | Op::LinearAt { w, y, .. } if y == s => Some(d.mats[w].rows),
                    Op::Cols { to, to_row, .. } if to == s => Some(to_row),
                    Op::OGroupLora { groups, ol, y, .. } | Op::OGroupLoraStack { groups, ol, y, .. } if y == s => Some(groups * ol),
                    _ => None,
                });
                assert!(laid.is_none_or(|laid| laid == w), "{name}: rows of {s:?} {w} values apart, written {laid:?} apart");
            }
            assert_eq!(
                end.weights.is_some(),
                after().any(|op| matches!(op, Op::StreamsPost { .. }))
                    && !matches!(after().find(|op| matches!(op, Op::StreamsPre { .. } | Op::StreamsPost { .. })), Some(Op::StreamsPre { .. })),
                "{name}: {end:?}"
            );
            let name_of = |op: &Op| format!("{op:?}").split([' ', '(']).next().unwrap().to_string();
            let what = name_of(&d.layers[l][i]);
            // (a GPU of a group that shares an attention's heads out ends its pass where one GPU does, and gathers the heads' outputs for the rows that are read)
            let mut part = super::super::split::lowered_of(&c, 4096).unwrap();
            if super::super::heads::by_heads(&mut part, &super::super::tp::Slicer::of(2), &|_| 64).iter().any(Option::is_some) {
                let own = End::of(&part, &|op| described(&part, op), None).unwrap();
                assert_eq!((own.at.0, name_of(&part.layers[own.at.0][own.at.1])), (l, what.clone()), "{name}: a group's GPU");
                shared += 1;
            }
            ends.insert(name, (what, end.slots.into_iter().map(|s| s.0).collect::<Vec<_>>(), end.weights));
        }
        assert!(ends.len() > 60 && shared > 10, "{} releases, {shared} with heads shared out", ends.len());
        for name in ["Muse-Glimmer-30B", "Mellum2.1-12B-A2.5B-Instruct", "Nanbeige4.3-3B"] {
            assert_eq!(ends[name].0, "Attn", "{name}");
        }
        // (a recurrent layer's, a latent attention's and a compressed one's)
        for (name, op) in [
            ("NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "MambaScan"),
            ("Ling-3.2-air", "Mla"),
            ("DeepSeek-V4-Flash-0731", "OGroupLoraStack"),
            ("LFM3-1.7B", "ShortConv"),
        ] {
            assert_eq!(ends[name].0, op, "{name}");
        }
        // (a head that mixes the streams in a way `uses` does not name runs on every row, and so does everything before it)
        assert_eq!(ends["DeepSeek-V4.1-Flash-1017"], ("StreamsHead".to_string(), vec![Slot::H], None));
        // (an attention's rows are its output beside the residual)
        assert!(ends["Nanbeige4.3-3B"].1.contains(&Slot::Att) && ends["Nanbeige4.3-3B"].1.contains(&Slot::X), "{:?}", ends["Nanbeige4.3-3B"]);
    }

    /// Of a pass's sequences those with a row that is read go on from it, at its place among the rows that are read.
    #[test]
    fn a_sequence_goes_on_from_its_row_that_is_read() {
        let spans = [(3, 0, 9, 1), (1, 1, 0, 40), (4, 41, 64, 64), (0, 105, 7, 5)];
        assert_eq!(left(&spans, &[0, 40, 109]), [(3, 0, 9, 1), (1, 1, 39, 1), (0, 2, 11, 1)]);
        assert!(left(&spans, &[]).is_empty());
        // (a sequence whose last row alone is read, one with none, and two that have every row attend: guesses, whose rows are all read, and a row before the last)
        assert_eq!([(1, 40), (41, 64), (105, 5)].map(|(from, n)| last_alone(&[0, 40, 109], from, n)), [Some(true), Some(false), Some(true)]);
        assert_eq!([last_alone(&[4, 5, 6], 4, 3), last_alone(&[5], 4, 3)], [None, None]);
    }
}
