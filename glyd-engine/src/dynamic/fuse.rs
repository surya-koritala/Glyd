//! The fuse pass: a layer's operations (`Op`) made the stages the executor runs. A stage is one core (a matrix product, an attention, a block of experts, a recurrence)
//! with the row steps joined to it (src/kern/steps.rs): those on each value the core reads (`head`), those on each value it writes (`tail`), and those that need a whole row of
//! its output (`finish`: a norm). What is joined follows from the operations, the shapes, how the matrices are held, the rows of the pass and the GPU. No name of a model or a
//! family is among the pass's inputs, so a speed step made here is every family's that has such a layer.
//!
//! No core takes a head, a tail or a finish yet, so nothing is joined: each operation is a stage of its own, in its place, and the executor runs what it ran.

use super::{Op, Slot};
use crate::kern::steps::Step;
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

/// What the pass knows of the model beside its operations: the slots' widths and the matrices the operations name by number.
#[derive(Clone, Copy, Debug)]
pub struct Shapes<'a> {
    pub widths: &'a [usize],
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
/// others became.
#[derive(Clone, Debug, PartialEq)]
pub struct Stage {
    pub ops: Range<usize>,
    pub core: usize,
    pub head: Joined,
    pub tail: Joined,
    pub finish: Joined,
}

impl Stage {
    /// Operation `i` by itself, with nothing joined to it.
    pub fn alone(i: usize) -> Stage {
        Stage { ops: i..i + 1, core: i, head: Joined::default(), tail: Joined::default(), finish: Joined::default() }
    }

    /// Whether the stage is its core and nothing else: what the executor can run today.
    pub fn is_alone(&self) -> bool {
        self.ops.len() == 1 && [&self.head, &self.tail, &self.finish].iter().all(|j| j.steps.is_empty())
    }
}

/// The stages of a layer's operations for a pass of `rows` rows (`class`). Every operation is in one stage, and the stages are in the operations' order.
pub fn fuse(ops: &[Op], _shapes: Shapes, _rows: usize, _gpu: Gpu) -> Vec<Stage> {
    (0..ops.len()).map(Stage::alone).collect()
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

    /// The plan of a pass of `rows` rows over `layers`, the model's own at every call, its slots `widths` wide, on `gpu`.
    pub fn of(&self, layers: &[Vec<Op>], widths: &[usize], rows: usize, gpu: Gpu) -> Plan {
        let (at, mut made) = (class(rows), self.made.borrow_mut());
        if let Some(plan) = &made[at] {
            return plan.clone();
        }
        let shapes = Shapes { widths, mats: &self.mats };
        let plan: Vec<Vec<Stage>> = layers.iter().map(|ops| fuse(ops, shapes, at, gpu)).collect();
        let plan = made.iter().flatten().find(|p| ***p == plan).cloned().unwrap_or_else(|| Rc::new(plan));
        made[at] = Some(plan.clone());
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GPU: Gpu = Gpu { cc: (8, 9), sms: 80 };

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

    /// Whatever the rows, the layouts and the GPU, each operation is in one stage, in its place, with nothing joined to it.
    #[test]
    fn each_operation_is_a_stage_of_its_own() {
        let ops = layer();
        for level in [Level::Blocks(8), Level::Twelve, Level::Dense, Level::Fp8, Level::Codebook] {
            for gpu in [GPU, Gpu { cc: (12, 0), sms: 170 }] {
                for rows in [1, 2, 4, 16, 64, 65, 2048] {
                    let stages = fuse(&ops, Shapes { widths: &[256; 24], mats: &mats(level) }, rows, gpu);
                    assert_eq!(stages.len(), ops.len());
                    for (i, s) in stages.iter().enumerate() {
                        assert!(s.is_alone() && s.core == i && s.ops == (i..i + 1), "{s:?}");
                        assert!(s.head.steps.is_empty() && s.tail.steps.is_empty() && s.finish.steps.is_empty(), "{s:?}");
                    }
                }
            }
        }
        assert!(fuse(&[], Shapes { widths: &[], mats: &[] }, 1, GPU).is_empty());
    }

    /// A stage with a step joined to its core is not one the executor may run as its core alone.
    #[test]
    fn a_joined_stage_is_not_its_core_alone() {
        let mut s = Stage::alone(2);
        assert!(s.is_alone());
        s.ops = 1..3;
        assert!(!s.is_alone());
        s = Stage::alone(2);
        s.finish = Joined {
            steps: vec![Step::Rms, Step::Mul(1), Step::Store(2)],
            slots: vec![(1, Operand::Small(3)), (2, Operand::Rows(Slot::H))],
            ..Joined::default()
        };
        assert!(!s.is_alone());
    }

    /// A pass's rows are told apart up to 64; numbers of rows with the same stages hold one plan, made once.
    #[test]
    fn the_same_plan_is_held_once() {
        assert_eq!([0, 1, 16, 64, 65, 4096].map(class), [1, 1, 16, 64, 65, 65]);
        let (layers, plans) = (vec![layer(), layer()], Plans::new(mats(Level::Dense)));
        let one = plans.of(&layers, &[256; 24], 1, GPU);
        assert_eq!((one.len(), one[1].len()), (2, 3));
        assert!(Rc::ptr_eq(&one, &plans.of(&layers, &[256; 24], 1, GPU)));
        assert!(Rc::ptr_eq(&one, &plans.of(&layers, &[256; 24], 4096, GPU)));
    }
}
