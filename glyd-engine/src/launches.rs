//! The kernels a thread launches, counted for the profile (GLYD_PROF=1, src/dynamic/prof.rs). A launch costs the GPU a few microseconds whatever it computes, so
//! a layer of many small operations is paid by the launch, and a time by operation does not say how many there are.
//!
//! Every kernel of the engine's goes through `dev::Kernel` and every graph through `dev::Graph`, so the count is taken there and misses none: a kernel queued on
//! a stream is counted as it is launched, and a graph counts, each time it is replayed, the kernels captured in it. What a library launches of its own is not
//! seen (cuBLAS's dense products, where a GPU's prompt passes take them). A copy or a fill is not a kernel launch, though the driver may run one for it.
//!
//! The counts are a thread's: the thread that runs a pass launches all of its kernels, those of its side stream too, and each GPU of a model split over several
//! has a thread of its own. Off (`dev::count_launches` not called), a launch does not reach this file.

use std::cell::Cell;

/// The graphs replayed and the kernels that ran as their nodes.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Replays {
    pub graphs: u32,
    pub kernels: u32,
}

/// A thread's counts.
#[derive(Clone, Copy, Default, Debug)]
struct Count {
    /// Launches since `stage` was last asked: queued on a stream, or captured where a graph is being captured.
    since: u32,
    /// While a graph is being captured, `since` as it was before: a captured kernel has not run, so the count goes on from there when the capture ends.
    aside: Option<u32>,
    /// The kernels captured so far in the graph being captured.
    nodes: u32,
    replays: Replays,
}

impl Count {
    fn launched(&mut self) {
        self.since += 1;
        self.nodes += self.aside.is_some() as u32;
    }

    fn capture_begins(&mut self) {
        (self.aside, self.since, self.nodes) = (Some(self.since), 0, 0);
    }

    fn capture_ends(&mut self) -> u32 {
        self.since = self.aside.take().unwrap_or(self.since);
        std::mem::take(&mut self.nodes)
    }

    fn replayed(&mut self, kernels: u32) {
        self.replays.graphs += 1;
        self.replays.kernels += kernels;
    }
}

thread_local!(static COUNT: Cell<Count> = const { Cell::new(Count { since: 0, aside: None, nodes: 0, replays: Replays { graphs: 0, kernels: 0 } }) });

fn with<R>(f: impl FnOnce(&mut Count) -> R) -> R {
    COUNT.with(|c| {
        let mut n = c.get();
        let r = f(&mut n);
        c.set(n);
        r
    })
}

/// A kernel was launched on this thread (queued, or captured into the graph being captured).
pub(crate) fn launched() {
    with(Count::launched)
}

/// A graph's capture begins on this thread.
pub(crate) fn capture_begins() {
    with(Count::capture_begins)
}

/// The capture ends: the kernels in its graph.
pub(crate) fn capture_ends() -> u32 {
    with(Count::capture_ends)
}

/// A graph of `kernels` kernels was replayed.
pub(crate) fn replayed(kernels: u32) {
    with(|c| c.replayed(kernels))
}

/// The kernels launched since this was last asked, a replayed graph's not among them: an operation's, where it is asked after each.
pub(crate) fn stage() -> u32 {
    with(|c| std::mem::take(&mut c.since))
}

/// The graphs replayed since this was last asked.
pub(crate) fn replays() -> Replays {
    with(|c| std::mem::take(&mut c.replays))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pass as the executor runs one with its count taken after each operation: launches go to the operation that made them, once.
    #[test]
    fn a_launch_is_counted_for_the_operation_that_made_it() {
        (stage(), replays());
        launched();
        launched();
        assert_eq!(stage(), 2);
        assert_eq!(stage(), 0, "counted once");
        launched();
        assert_eq!((stage(), replays()), (1, Replays::default()));
    }

    /// Kernels captured into a graph have not run: they are the graph's, counted at each replay, and the launches before the capture stay as they were.
    #[test]
    fn a_graph_counts_its_kernels_at_each_replay_and_not_at_its_capture() {
        (stage(), replays());
        launched();
        capture_begins();
        for _ in 0..3 {
            launched();
        }
        assert_eq!(stage(), 3, "an operation captured has its launches too");
        launched();
        assert_eq!(capture_ends(), 4);
        assert_eq!(stage(), 1, "the launch before the capture, and none of the captured ones");
        assert_eq!(replays(), Replays::default(), "captured, not replayed");
        replayed(4);
        replayed(4);
        launched();
        assert_eq!((stage(), replays()), (1, Replays { graphs: 2, kernels: 8 }));
        assert_eq!(replays(), Replays::default());
    }

    /// Two threads (a model's GPUs) count apart.
    #[test]
    fn a_thread_counts_its_own_launches() {
        (stage(), replays());
        launched();
        std::thread::spawn(|| {
            launched();
            launched();
            assert_eq!(stage(), 2);
        })
        .join()
        .expect("the other thread");
        assert_eq!(stage(), 1);
    }
}
