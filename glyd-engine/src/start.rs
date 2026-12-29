//! Where a start's time goes: the seconds of each part of a model's load, one after another as the loading thread runs them, so that their sum is the time from the
//! program's beginning (or a wake's) to the last of them. /v1/glyd/info says them as `load.parts`.
//!
//! A part that runs on threads of its own beside the load is counted where the loading thread waits for it, and nowhere else.

use std::sync::Mutex;
use std::time::Instant;

/// The program up to the load: its arguments, its settings.
pub const PROGRAM: &str = "program";
/// The driver's first call, the GPUs looked at and a context on each.
pub const GPU: &str = "gpu";
/// The model's files found (downloaded and packed where they were not here).
pub const FILES: &str = "files";
/// The plan.
pub const PLAN: &str = "plan";
/// The kernels' package read and loaded by the driver.
pub const KERNELS: &str = "kernels";
/// The weights read, as the loading thread waits for them.
pub const READ: &str = "read";
/// The weights copied to the GPU.
pub const COPY: &str = "copy";
/// The experts of the host tier copied to pinned memory, which the driver makes for them.
pub const PIN: &str = "pin";
/// What of laying those experts out a second time, as the processor computes them, was still to be done once they were pinned.
pub const HOST_ROWS: &str = "host_rows";
/// The executor made: its tables, its working memory.
pub const EXECUTOR: &str = "executor";
/// The model's first reply on this GPU, timed for the plan.
pub const TIMED: &str = "first_reply";
/// The tokenizer and the chat template.
pub const TOKENIZER: &str = "tokenizer";
/// The sequences' keys, values and states, and the server up to where it listens.
pub const SERVER: &str = "server";

/// A model's start: when its last part ended, and the parts so far.
#[derive(Default)]
pub struct Clock(Mutex<(Option<Instant>, Vec<(&'static str, f64)>)>);

impl Clock {
    /// A load begins: the process's first is counted from the program's beginning (`from`), one after it (a wake) from now.
    pub fn begin(&self, from: Instant) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let first = g.0.is_none();
        *g = (Some(if first { from } else { Instant::now() }), Vec::new());
    }

    /// `part` ends here: the time since the part before it ended is its own, added to what it had. Nothing before a load begins.
    pub fn lap(&self, part: &'static str) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let Some(was) = g.0.replace(now) else {
            g.0 = None;
            return;
        };
        let s = now.saturating_duration_since(was).as_secs_f64();
        match g.1.iter_mut().find(|p| p.0 == part) {
            Some(p) => p.1 += s,
            None => g.1.push((part, s)),
        }
    }

    /// The parts in the order they first ended, each its seconds.
    pub fn parts(&self) -> Vec<(&'static str, f64)> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).1.clone()
    }
}

/// `part` of this thread's model's start ends here (`Clock::lap`).
pub fn lap(part: &'static str) {
    crate::runtime::context::Context::current().start.lap(part);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn the_parts_add_up_and_a_wake_begins_again() {
        let c = Clock::default();
        c.lap(PLAN);
        assert!(c.parts().is_empty(), "no load has begun");
        let from = Instant::now() - Duration::from_secs(2);
        c.begin(from);
        c.lap(PROGRAM);
        c.lap(READ);
        c.lap(COPY);
        c.lap(READ);
        let p = c.parts();
        assert_eq!(p.iter().map(|x| x.0).collect::<Vec<_>>(), [PROGRAM, READ, COPY]);
        let sum: f64 = p.iter().map(|x| x.1).sum();
        assert!(p[0].1 >= 2.0 && sum <= from.elapsed().as_secs_f64(), "{p:?}");
        // a wake counts from its own beginning, not the program's
        c.begin(from);
        c.lap(READ);
        assert!(c.parts().len() == 1 && c.parts()[0].1 < 2.0, "{:?}", c.parts());
    }
}
