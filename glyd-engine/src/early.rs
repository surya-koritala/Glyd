//! The launches of a step that begin before the launch before them has ended, counted, and the planted fault of `earlycheck` (src/logits/early.rs): the launches of one kernel begun without their wait. A development
//! build's only.
//!
//! A kernel whose first statement is its wait (kernels/engine.cu `waits_first`) is launched before the one before it has ended. What goes wrong where that wait is missing depends on which of the two is the sooner, so
//! a check that finds nothing has not shown that it would see it. Here the fault shows every time: a kernel that only spins stands before every launch, and a launch without its wait goes to a second stream, which goes
//! on from before the spinning, so that it has read what the launch before it writes while that one has not begun. The same in a graph that is being captured, whose replays then have the fault too.

use crate::dev::{Ev, Side};
use crate::ffi::{Result, Stream};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// How long the kernel before every launch spins, in nanoseconds: longer than a small kernel takes from its launch to its last read, so that a launch without its wait has read before the one before it begins.
const HELD_BACK: i64 = 30_000;

/// What this thread's launches on the engine's stream are watched for.
struct Watch {
    stream: Stream,
    /// The launches that began early, or would have, by their kernel.
    begun: BTreeMap<usize, usize>,
    without: Option<Without>,
    forced: Option<Forced>,
}

/// A fault that is planted in the launches watched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plant {
    /// The launches of this kernel, which begin early, begun without their wait.
    Unwaited(usize),
    /// The launches of every kernel that has no wait of its own (`launch`), begun early all the same where the kernel before them lets the next one begin: the driver's attribute set on a launch that must not have it.
    Forced,
}

/// The launches begun early by force, by their kernel, and whether the last launch lets the next one begin.
#[derive(Default)]
struct Forced {
    begun: BTreeMap<usize, usize>,
    lets: bool,
}

/// The launches of one kernel begun without their wait.
struct Without {
    kernel: usize,
    side: Side,
    spin: crate::kt::gap_wait,
    /// Before the spinning that holds the last launch back, and after a launch without its wait.
    before: Ev,
    after: Ev,
    /// Whether the last launch was held back (else it was one without its wait, and the next has none to run ahead of).
    held_back: bool,
}

thread_local! {
    static WATCH: RefCell<Option<Watch>> = const { RefCell::new(None) };
}

/// A kernel whose launches begin early.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Kind {
    pub kernel: usize,
    pub name: String,
    pub launches: usize,
}

/// `f`, whose launches on `stream` from this thread are watched: what it gave, and the kernels whose launches began before the one before them had ended, by name (with `Plant::Forced`, those that were made to).
pub(crate) fn watch<R>(stream: Stream, plant: Option<Plant>, f: impl FnOnce() -> Result<R>) -> Result<(R, Vec<Kind>)> {
    let without = match plant {
        Some(Plant::Unwaited(kernel)) => {
            Some(Without { kernel, side: Side::new()?, spin: crate::dev::here()?, before: Ev::untimed()?, after: Ev::untimed()?, held_back: false })
        }
        _ => None,
    };
    let forced = (plant == Some(Plant::Forced)).then(Forced::default);
    WATCH.set(Some(Watch { stream, begun: BTreeMap::new(), without, forced }));
    let r = f();
    let begun = WATCH.take().map(|w| w.forced.map_or(w.begun, |f| f.begun)).unwrap_or_default();
    let mut kinds: Vec<Kind> = begun.into_iter().map(|(kernel, launches)| Kind { kernel, name: crate::dev::kernel_name(kernel), launches }).collect();
    kinds.sort_by(|a, b| a.name.cmp(&b.name));
    Ok((r?, kinds))
}

/// Whether this thread's launches are watched.
pub(crate) fn watched() -> bool {
    WATCH.with_borrow(Option::is_some)
}

/// The launch `go` of `kernel` on `s`, which may begin early (`early`), as it is watched: `go` is told whether to begin early, and on which stream.
pub(crate) fn launch(kernel: usize, early: bool, s: Stream, go: &mut dyn FnMut(bool, Stream) -> Result<()>) -> Result<()> {
    // (taken out while it is used: the spinning kernel is a launch of its own, and is not watched)
    let Some(mut w) = WATCH.take() else { return go(early, s) };
    let r = w.launch(kernel, early, s, go);
    WATCH.set(Some(w));
    r
}

impl Watch {
    fn launch(&mut self, kernel: usize, early: bool, s: Stream, go: &mut dyn FnMut(bool, Stream) -> Result<()>) -> Result<()> {
        if s != self.stream {
            return go(early, s);
        }
        let (waits, behind_a_kernel) = (early, crate::device::begins_early_on(s));
        let early = waits && behind_a_kernel;
        if early {
            *self.begun.entry(kernel).or_default() += 1;
        }
        if let Some(f) = &mut self.forced {
            let forced = !waits && behind_a_kernel && f.lets;
            f.lets = waits;
            if forced {
                *f.begun.entry(kernel).or_default() += 1;
            }
            return go(early || forced, s);
        }
        let Some(p) = &mut self.without else { return go(early, s) };
        if early && kernel == p.kernel && p.held_back {
            p.held_back = false;
            let side = p.side.stream;
            p.before.wait(side)?;
            go(false, side)?;
            p.after.record(side)?;
            return p.after.wait(s);
        }
        p.before.record(s)?;
        // SAFETY: a kernel that reads the clock and touches no memory.
        unsafe { crate::launch!(p.spin, [1, 1, 1], [1, 1, 1], s; HELD_BACK)? };
        p.held_back = true;
        go(false, s)
    }
}
