//! The fuse pass: a layer's operations (`Op`) made the stages the executor runs. A stage is one core (a matrix product, an attention, a block of experts, a recurrence)
//! with the row steps joined to it (src/kern/steps.rs): those on each value the core reads (`head`), those on each value it writes (`tail`), and those that need a whole row of
//! its output (`finish`: a norm). What is joined follows from the operations, the shapes, how the matrices are held, the rows of the pass and the GPU. No name of a model or a
//! family is among the pass's inputs, so a speed step made here is every family's that has such a layer.
//!
//! One join is made so far (`finish`), in a pass of few rows: the gated residual streams' update after a block ends with the norm that the next block, or the head, takes of the
//! streams first. No core takes a head or a tail yet. Every other operation is a stage of its own, in its place.

use super::{HeadMix, Op, Slot, StreamsMix};
use crate::kern::steps::{Step, OUT};
use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

/// How a matrix is held on the GPU: what a product's core can read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// A block layout (`ffi::Words::Tiered`), by its tag: the top byte of its first word.
    Blocks(u32),
    /// The 12-bit lossless layout.
    Twelve,
    /// bf16 as the checkpoint has it.
    Dense,
    /// FP8 as released.
    Fp8,
    /// Codebook rows.
    Codebook,
}

/// A matrix of the model: its shape and how it is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub level: Level,
}

/// What the pass knows of the model beside its operations: the slots' widths, the norms' epsilon and the matrices the operations name by number.
#[derive(Clone, Copy, Debug)]
pub struct Shapes<'a> {
    pub widths: &'a [usize],
    pub eps: f32,
    pub mats: &'a [Matrix],
}

/// What the pass knows of the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gpu {
    /// The compute capability, as (major, minor).
    pub cc: (i32, i32),
    /// The multiprocessors.
    pub sms: i32,
}

/// Where the rows of a list's slot are: an activation of the pass, or a small tensor of the model (a norm's weight), by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Rows(Slot),
    Small(usize),
}

/// Row steps joined to a core: the list, where its slots' rows are (a slot's number, then its operand), its numbers and its norms' eps, as a call of the row kernels
/// takes them (`kern::Rows`). Empty: the core reads or writes its values as they are.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Joined {
    pub steps: Vec<Step>,
    pub slots: Vec<(usize, Operand)>,
    pub num: [f32; 4],
    pub eps: f32,
}

/// A stage: the operations of its layer that it does (`ops`, places in the layer's list, one after another), the one of them that is its core, and the row steps that the
/// others became. `begun`: what the core does first, a norm of the rows the stage before it wrote, is that stage's finish, and the core goes on from there.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub ops: Range<usize>,
    pub core: usize,
    pub head: Joined,
    pub tail: Joined,
    pub finish: Joined,
    pub begun: bool,
}

impl Stage {
    /// Operation `i` by itself, with nothing joined to it.
    pub fn alone(i: usize) -> Stage {
        Stage { ops: i..i + 1, core: i, head: Joined::default(), tail: Joined::default(), finish: Joined::default(), begun: false }
    }

    /// Whether the stage is its core and nothing else, the whole of it.
    pub fn is_alone(&self) -> bool {
        !self.begun && self.ops.len() == 1 && [&self.head, &self.tail, &self.finish].iter().all(|j| j.steps.is_empty())
    }

    /// Whether the executor's core for `op`, the stage's, takes what is joined to it.
    pub fn runs(&self, op: &Op) -> bool {
        let bare = self.ops.len() == 1 && self.head.steps.is_empty() && self.tail.steps.is_empty();
        bare && (self.finish.steps.is_empty() || takes_finish(op)) && (!self.begun || begins(op).is_some())
    }
}

/// Whether the core of `op` can end with steps on whole rows of what it wrote: the update of the gated residual streams, a row of the row kernels itself.
fn takes_finish(op: &Op) -> bool {
    matches!(op, Op::StreamsPost { gated: true, .. })
}

/// The weight of the norm that `op` takes of each of the gated residual streams before all else, its rows into Hq.
fn begins(op: &Op) -> Option<usize> {
    match *op {
        Op::StreamsPre { mix: StreamsMix::Gated { .. }, norm, .. } | Op::StreamsHead { mix: HeadMix::Gated { .. }, norm, .. } => Some(norm),
        _ => None,
    }
}

/// What the stage of `op` ends with of `next`, the operation after it: the norm of the streams that `op` updates. The kernel holds the streams' values as it writes them, so
/// the norm reads nothing again and is no launch of its own. (The list goes on from the update's, `lists::STREAM_UPDATE`.)
fn finish(op: &Op, next: &Op, eps: f32) -> Option<Joined> {
    let norm = begins(next).filter(|_| takes_finish(op))?;
    Some(Joined {
        steps: vec![Step::Round, Step::RmsInTurn, Step::MulPlusOne(2), Step::Store(OUT as u8)],
        slots: vec![(2, Operand::Small(norm)), (OUT, Operand::Rows(Slot::Hq))],
        eps,
        ..Joined::default()
    })
}

/// The most rows of a pass whose streams' updates end with the next norm. Timed with four streams of 2,048 and of 2,560 on 58 and 80 multiprocessors, the rows taken out of the
/// L2 by copies in turn (`rowcheck --speed`): up to here the one launch ends before the two on both, at 64 rows by little on the 58, and at 128 rows after them there.
const JOINED_ROWS: usize = 48;

/// The stages of each layer's operations for a pass of `rows` rows (`class`) over the layers `own`, those this GPU runs. Every operation is in one stage, and a layer's
/// stages are in its operations' order. Steps may be joined across the end of a layer, not across the end of `own`: the layer after it is another GPU's.
pub fn fuse(layers: &[Vec<Op>], own: Range<usize>, shapes: Shapes, rows: usize, _gpu: Gpu) -> Vec<Vec<Stage>> {
    let mut plan: Vec<Vec<Stage>> = layers.iter().map(|ops| (0..ops.len()).map(Stage::alone).collect()).collect();
    if rows > JOINED_ROWS {
        return plan;
    }
    let mut before: Option<(usize, usize)> = None;
    for l in own {
        for (i, op) in layers[l].iter().enumerate().filter(|(_, op)| !matches!(op, Op::Nop)) {
            if let Some((m, j)) = before.replace((l, i)) {
                if let Some(steps) = finish(&layers[m][j], op, shapes.eps) {
                    (plan[m][j].finish, plan[l][i].begun) = (steps, true);
                }
            }
        }
    }
    plan
}

/// The most rows that passes are told apart by: a pass of more rows (a prompt's) has the plan of this many. One more than the 64 rows of the largest product for a few rows.
pub const MOST_ROWS: usize = 65;

/// The rows a plan is made for: a pass's own, or `MOST_ROWS`.
pub fn class(rows: usize) -> usize {
    rows.clamp(1, MOST_ROWS)
}

/// The stages of each layer.
pub type Plan = Rc<Vec<Vec<Stage>>>;

/// A model's plans by the rows of a pass, each made when a pass first asks for it; two numbers of rows with the same stages hold one plan.
pub struct Plans {
    mats: Vec<Matrix>,
    made: RefCell<Vec<Option<Plan>>>,
}

impl Plans {
    /// No plan yet, for a model with the matrices `mats`.
    pub fn new(mats: Vec<Matrix>) -> Plans {
        Plans { mats, made: RefCell::new(vec![None; MOST_ROWS + 1]) }
    }

    /// The plan of a pass of `rows` rows on `gpu` over `layers`, of which this GPU runs `own`, their slots `widths` wide and their norms' epsilon `eps`: the model's own at
    /// every call.
    pub fn of(&self, layers: &[Vec<Op>], own: Range<usize>, (widths, eps): (&[usize], f32), rows: usize, gpu: Gpu) -> Plan {
        let (at, mut made) = (class(rows), self.made.borrow_mut());
        if let Some(plan) = &made[at] {
            return plan.clone();
        }
        let plan = fuse(layers, own, Shapes { widths, eps, mats: &self.mats }, at, gpu);
        let plan = made.iter().flatten().find(|p| ***p == plan).cloned().unwrap_or_else(|| Rc::new(plan));
        made[at] = Some(plan.clone());
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kern::steps::{lists, StepList};
    use crate::runtime::kinds::Rounding;

    const GPU: Gpu = Gpu { cc: (8, 9), sms: 80 };
    const EPS: f32 = 1e-6;

    /// A gated MLP and its residual, the operations of any dense model's.
    fn layer() -> Vec<Op> {
        vec![
            Op::GateUpSilu { w: 0, inter: 512 },
            Op::Linear { w: 1, x: Slot::M, y: Slot::O, name: "MLP: down" },
            Op::NormAdd { y: Slot::O, w: 3, plus1: false },
        ]
    }

    fn mats(level: Level) -> Vec<Matrix> {
        vec![Matrix { rows: 1024, cols: 256, level }, Matrix { rows: 256, cols: 512, level }]
    }

    fn shapes(mats: &[Matrix]) -> Shapes<'_> {
        Shapes { widths: &[256; 24], eps: EPS, mats }
    }

    /// A block inside gated residual streams, its norm the small tensor `norm`: the mix, a product, the update.
    fn block(norm: usize) -> [Op; 3] {
        [
            Op::StreamsPre { mix: StreamsMix::Gated { down: 0, up: 1, inject: 2 }, norm, round: Rounding::Twice },
            Op::Linear { w: 3, x: Slot::H, y: Slot::O, name: "a block" },
            Op::StreamsPost { round: Rounding::Twice, gated: true },
        ]
    }

    fn head(norm: usize) -> Op {
        Op::StreamsHead { mix: HeadMix::Gated { down: 0, up: 1 }, norm, round: Rounding::Twice }
    }

    /// The norm of the small tensor `norm` at the end of a streams' update.
    fn normed(norm: usize) -> Joined {
        Joined {
            steps: vec![Step::Round, Step::RmsInTurn, Step::MulPlusOne(2), Step::Store(7)],
            slots: vec![(2, Operand::Small(norm)), (7, Operand::Rows(Slot::Hq))],
            eps: EPS,
            ..Joined::default()
        }
    }

    /// The operations of `plan` that end with a norm and those that find theirs done, each as (layer, place).
    fn joins(plan: &[Vec<Stage>]) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let at = |of: fn(&Stage) -> bool| {
            plan.iter().enumerate().flat_map(|(l, v)| v.iter().filter(|s| of(s)).map(move |s| (l, s.core)).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        (at(|s| !s.finish.steps.is_empty()), at(|s| s.begun))
    }

    /// Whatever the rows, the layouts and the GPU, each operation that nothing can be joined to is one stage, in its place, alone.
    #[test]
    fn each_operation_is_a_stage_of_its_own() {
        let ops = [layer(), Vec::new(), layer()];
        for level in [Level::Blocks(8), Level::Twelve, Level::Dense, Level::Fp8, Level::Codebook] {
            for gpu in [GPU, Gpu { cc: (12, 0), sms: 170 }] {
                for rows in [1, 2, 4, 16, 64, 65, 2048] {
                    let plan = fuse(&ops, 0..3, shapes(&mats(level)), rows, gpu);
                    assert_eq!(plan.iter().map(Vec::len).collect::<Vec<_>>(), [3, 0, 3]);
                    for (i, s) in plan.iter().flat_map(|v| v.iter().enumerate()) {
                        assert!(s.is_alone() && s.core == i && s.ops == (i..i + 1), "{s:?}");
                    }
                }
            }
        }
        assert!(fuse(&[], 0..0, shapes(&[]), 1, GPU).is_empty());
    }

    /// The streams' update ends with the norm the next block takes of them, inside a layer, across the end of one and before the head, and with no other's.
    #[test]
    fn a_streams_update_ends_with_the_next_blocks_norm() {
        let layers = vec![[block(10), block(11)].concat(), [&block(12)[..], &block(13)[..], &[head(14)]].concat()];
        let plan = fuse(&layers, 0..2, shapes(&[]), 1, GPU);
        assert_eq!(joins(&plan), (vec![(0, 2), (0, 5), (1, 2), (1, 5)], vec![(0, 3), (1, 0), (1, 3), (1, 6)]));
        assert_eq!([(0, 2), (0, 5), (1, 2), (1, 5)].map(|(l, i): (usize, usize)| plan[l][i].finish.clone()), [11, 12, 13, 14].map(normed));
        for (ops, stages) in layers.iter().zip(&plan) {
            assert!(ops.iter().zip(stages).enumerate().all(|(i, (op, s))| s.core == i && s.ops == (i..i + 1) && s.runs(op)));
        }
        // (the two lists together are the one compiled for a decode step)
        let all = [lists::STREAM_UPDATE.steps(), &plan[0][2].finish.steps].concat();
        assert_eq!(StepList::of(&all), lists::STREAM_UPDATE_NORM);
    }

    /// A prompt's pass keeps the update and the norm apart; every number of rows of a decode step joins them.
    #[test]
    fn a_prompts_pass_joins_nothing() {
        let layers = vec![block(10).to_vec(), vec![head(11)]];
        for rows in 1..=JOINED_ROWS {
            assert_eq!(joins(&fuse(&layers, 0..2, shapes(&[]), rows, GPU)), (vec![(0, 2)], vec![(1, 0)]), "{rows}");
        }
        for rows in [JOINED_ROWS + 1, MOST_ROWS - 1, MOST_ROWS, 2048] {
            assert!(fuse(&layers, 0..2, shapes(&[]), rows, GPU).iter().flatten().all(Stage::is_alone), "{rows}");
        }
    }

    /// Where the layers after are another GPU's, or an operation stands between the update and the norm, the norm is a launch of its own.
    #[test]
    fn a_norm_is_not_joined_across_another_operation_or_the_last_layer() {
        let one = || block(10).to_vec();
        let layers = vec![one(), one(), one(), one()];
        let of = |own| joins(&fuse(&layers, own, shapes(&[]), 1, GPU));
        assert_eq!(of(0..2), (vec![(0, 2)], vec![(1, 0)]));
        assert_eq!(of(2..4), (vec![(2, 2)], vec![(3, 0)]));
        assert_eq!(of(3..3), (vec![], vec![]));
        let between = |op: Op| joins(&fuse(&[one(), [vec![op], one()].concat()], 0..2, shapes(&[]), 1, GPU)).0;
        assert!(between(layer()[1].clone()).is_empty());
        assert_eq!(between(Op::Nop), [(0, 2)]);
        // (streams that mix, whose collapse takes no norm of each)
        let mixing = Op::StreamsPost { round: Rounding::Twice, gated: false };
        assert_eq!(joins(&fuse(&[vec![mixing, head(1)]], 0..1, shapes(&[]), 1, GPU)), (vec![], vec![]));
    }

    /// A stage with something joined to it is not its core alone, and the executor refuses it where the core does not take it.
    #[test]
    fn a_core_runs_only_what_it_takes() {
        let (product, [pre, _, post]) = (layer()[1].clone(), block(10));
        assert!(Stage::alone(2).is_alone() && Stage::alone(2).runs(&product));
        let (finished, begun) = (Stage { finish: normed(3), ..Stage::alone(2) }, Stage { begun: true, ..Stage::alone(2) });
        assert!(!finished.is_alone() && finished.runs(&post) && !finished.runs(&product) && !finished.runs(&pre));
        assert!(!begun.is_alone() && begun.runs(&pre) && begun.runs(&head(1)) && !begun.runs(&product) && !begun.runs(&post));
        for s in [Stage { ops: 1..3, ..Stage::alone(2) }, Stage { head: normed(3), ..Stage::alone(2) }, Stage { tail: normed(3), ..Stage::alone(2) }] {
            assert!(!s.is_alone() && ![&product, &pre, &post].iter().any(|op| s.runs(op)));
        }
    }

    /// A pass's rows are told apart up to 64; numbers of rows with the same stages hold one plan, made once.
    #[test]
    fn the_same_plan_is_held_once() {
        assert_eq!([0, 1, 16, 64, 65, 4096].map(class), [1, 1, 16, 64, 65, 65]);
        let (layers, plans) = (vec![layer(), layer()], Plans::new(mats(Level::Dense)));
        let of = |rows| plans.of(&layers, 0..2, (&[256; 24], EPS), rows, GPU);
        let one = of(1);
        assert_eq!((one.len(), one[1].len()), (2, 3));
        assert!(Rc::ptr_eq(&one, &of(1)));
        assert!(Rc::ptr_eq(&one, &of(4096)));
    }
}
