//! When a step is launched before the one before it lands (src/sched.rs `Sched::round_one_step`): late enough that a request which comes while a long pass runs is in the
//! next one, early enough that the GPU does not wait, and not at all where what it saves is less than the guesses it delays. By what this model's steps took on this
//! machine, not by a GPU's name or a constant of one.

use std::time::Duration;

/// The share of a step's expected time that may pass before the next is planned: the rest is for a step quicker than the ones before it.
const MOST: f32 = 0.9;
/// The host's times the plan and the launch are given, of their mean.
const SPARE: f32 = 1.5;
/// The longest wait before the step in flight is looked at again (one that ended early is not waited for longer than this), and the shortest worth a wait.
const LOOK: Duration = Duration::from_millis(4);
const LEAST: Duration = Duration::from_micros(500);
/// The host's share of a step from which the next is launched ahead of its landing: one part in so many.
const SHARE: f32 = 32.0;

/// A mean of the last some 16 values, one far off the others counted as four times the mean.
fn mean(m: &mut f32, x: f32) {
    *m = if *m > 0.0 { *m + (x.min(4.0 * *m) - *m) / 16.0 } else { x };
}

/// What the last steps took (ns): the host's part of a step, and the passes that hold prompts (those of rows alone are `draft::Pace`'s).
#[derive(Clone, Debug, Default)]
pub struct Ahead {
    /// The host's work from one step's samples to the next one launched: of a step of rows alone, and of one that holds prompts.
    host: [f32; 2],
    /// The part of it before the launch begins, of a step of rows alone: what the GPU waits for where each step lands first (once the first kernel is queued it runs, while
    /// the host queues the others).
    idle: f32,
    /// A pass's time a prompt token, by the power of two of its prompt tokens.
    passes: [f32; 20],
    /// The straight line of the passes' times by their prompt tokens.
    line: Line,
    /// For checks that give the steps their times: a pass's own is not taken.
    #[cfg(test)]
    pub still: bool,
}

/// The straight line through the last some 32 passes that hold prompts, by the least squares: their number, prompt tokens, time and products, each pass counting less than the one after it.
#[derive(Clone, Copy, Debug, Default)]
struct Line {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    xy: f64,
}

impl Line {
    const KEPT: f64 = 31.0 / 32.0;

    fn saw(&mut self, tokens: f64, ns: f64) {
        let new = [1.0, tokens, ns, tokens * tokens, tokens * ns];
        for (sum, v) in [&mut self.n, &mut self.x, &mut self.y, &mut self.xx, &mut self.xy].into_iter().zip(new) {
            *sum = *sum * Self::KEPT + v;
        }
    }

    /// The prompt tokens that take as long as a pass's part that is the same whatever its tokens. None: too few passes, or of too like sizes, to tell the two apart.
    fn fixed(&self) -> Option<f64> {
        let spread = self.n * self.xx - self.x * self.x;
        if self.n < 4.0 || spread < self.x * self.x / 16.0 {
            return None;
        }
        let token = (self.n * self.xy - self.x * self.y) / spread;
        (token > 0.0).then(|| (self.y / token - self.x) / self.n)
    }
}

impl Ahead {
    fn size(tokens: usize) -> usize {
        (tokens.max(1).ilog2() as usize).min(19)
    }

    /// The host's work around a step's launch took `ns`, the launch with it; `prompts`: the step holds prompts. (Not of a step that ran to its end inside its launch.)
    pub fn host_took(&mut self, prompts: bool, ns: u64) {
        mean(&mut self.host[prompts as usize], ns as f32);
    }

    /// The host's work before the launch of a step of rows alone took `ns`.
    pub fn gpu_waited(&mut self, ns: u64) {
        mean(&mut self.idle, ns as f32);
    }

    /// A pass of `tokens` prompt tokens (and its rows) took `ns`.
    pub fn pass_took(&mut self, tokens: usize, ns: u64) {
        #[cfg(test)]
        if self.still {
            return;
        }
        let seen = &mut self.passes[Self::size(tokens)];
        // (one far off the others counts here too as four times what a pass of its size takes)
        let most = if *seen > 0.0 { 4.0 * *seen as f64 * tokens as f64 } else { f64::MAX };
        mean(seen, ns as f32 / tokens.max(1) as f32);
        self.line.saw(tokens as f64, (ns as f64).min(most));
    }

    /// The prompt tokens that take as long as the part of a pass that is the same whatever its tokens (the weights read once), by the passes that ran; `class`, what is known of the GPU's class, until they
    /// say it, and never further from it than four times either way.
    pub fn fixed(&self, class: usize) -> f32 {
        let class = class as f64;
        self.line.fixed().map_or(class, |f| f.clamp(class / 4.0, class * 4.0)) as f32
    }

    /// The time a pass of `tokens` prompt tokens is expected to take; None: none of its size was seen.
    pub fn pass(&self, tokens: usize) -> Option<f32> {
        let a = self.passes[Self::size(tokens)];
        (a > 0.0).then_some(a * tokens as f32)
    }

    /// How long the next step's plan can wait, where the step in flight is expected to take `ns` and has run for `since`; `prompts`: the next one will hold prompts.
    /// None: it is time.
    pub fn rest(&self, ns: f32, since: Duration, prompts: bool) -> Option<Duration> {
        let host = self.host[prompts as usize].max(self.host[0]);
        let left = MOST * ns - SPARE * host - since.as_nanos() as f32;
        (left >= LEAST.as_nanos() as f32).then(|| LOOK.min(Duration::from_nanos(left as u64)))
    }

    /// Whether launching ahead saves a share of a step of `ns` worth having: what the GPU waits for the host otherwise.
    pub fn pays(&self, ns: f32) -> bool {
        self.idle * SHARE >= ns
    }

    /// Whether a step of `rows` rows (`ns` long) is better launched once the one before it has landed, where its sequences begin to repeat themselves `starts` times a step in
    /// all: launched ahead, the first guesses of each such run come a step late, and that is a step of one row lost; what is saved is the GPU's wait for the host, of every row's step.
    pub fn delays_guesses(&self, starts: f32, rows: usize, ns: f32) -> bool {
        starts * ns > rows as f32 * self.idle
    }
}

/// How often a sequence begins a run of guesses that are kept, of its last some 64 steps.
#[derive(Clone, Copy, Debug, Default)]
pub struct Starts {
    rate: f32,
    guessed: bool,
}

impl Starts {
    /// A step of the sequence ran `run` guesses, of which `kept` were its tokens.
    pub fn saw(&mut self, run: usize, kept: usize) {
        let starts = kept > 0 && !self.guessed;
        self.rate += (starts as u8 as f32 - self.rate) / 64.0;
        self.guessed = run > 0;
    }

    pub fn rate(&self) -> f32 {
        self.rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    /// The plan of the step after a long pass waits until most of the pass's expected time is over, less the host's own; after a short step, or a pass of a size none was
    /// seen of, not at all.
    #[test]
    fn the_next_plan_waits_while_a_long_pass_runs() {
        let mut a = Ahead::default();
        assert_eq!((a.pass(1000), a.rest(1.0, Duration::ZERO, false)), (None, None));
        for _ in 0..20 {
            a.host_took(false, MS / 2);
            a.host_took(true, 20 * MS);
            a.pass_took(1000, 400 * MS);
        }
        let ns = a.pass(1000).unwrap();
        assert!((ns / 4e8 - 1.0).abs() < 0.01 && a.pass(100).is_none());
        assert_eq!(a.rest(ns, Duration::ZERO, true), Some(LOOK));
        let near = a.rest(ns, Duration::from_millis(328), true).unwrap();
        assert!(near < LOOK && near > Duration::from_millis(1), "{near:?}");
        assert!(a.rest(ns, Duration::from_millis(331), true).is_none() && a.rest(ns, Duration::from_millis(331), false).is_some());
        assert!(a.rest(1e6, Duration::ZERO, false).is_none());
    }

    /// The part of a pass that is the same whatever its tokens, in prompt tokens: the class's word until passes of unlike sizes say it, and then no further from it than four times.
    #[test]
    fn the_fixed_part_of_a_pass_is_told_by_passes_of_unlike_sizes() {
        let seen = |passes: &[(usize, u64)]| {
            let mut a = Ahead::default();
            passes.iter().cycle().take(12).for_each(|&(n, ns)| a.pass_took(n, ns));
            a.fixed(1024)
        };
        assert_eq!((Ahead::default().fixed(1024), Ahead::default().fixed(0)), (1024.0, 0.0));
        assert_eq!(seen(&[(1000, 40 * MS)]), 1024.0);
        // (15 ms and 20 us a token: 750 tokens)
        let line = [500, 1000, 1500, 2000].map(|n| (n, 15 * MS + n as u64 * MS / 50));
        assert!((seen(&line) - 750.0).abs() < 1.0, "{}", seen(&line));
        // (no fixed part, and nearly nothing else)
        assert_eq!(seen(&[500, 1000, 2000].map(|n| (n, n as u64 * MS / 50))), 256.0);
        assert_eq!(seen(&[500, 1000, 2000].map(|n| (n, 100 * MS + n as u64 * MS / 1000))), 4096.0);
    }

    /// A step of 3 ms with a tenth of one on the host is launched ahead, one of 20 ms is not, and none is before the host's part is known.
    #[test]
    fn launching_ahead_pays_where_the_hosts_part_is_a_share_of_the_step() {
        let mut a = Ahead::default();
        assert!(!a.pays(MS as f32));
        // (a long launch is not a wait: the GPU runs what is queued)
        a.host_took(false, MS);
        assert!(!a.pays(MS as f32));
        a.gpu_waited(MS / 10);
        assert!(a.pays(3.0 * MS as f32) && !a.pays(20.0 * MS as f32));
    }

    /// One slow launch does not move the mean by more than four of its like.
    #[test]
    fn one_slow_step_is_not_the_rule() {
        let mut a = Ahead::default();
        a.host_took(false, MS);
        a.host_took(false, 1000 * MS);
        assert!(a.host[0] < 1.2 * MS as f32, "{}", a.host[0]);
    }

    /// A sequence that begins to repeat itself often is landed first where its steps are long beside the host's part; one that never does is not, nor many rows for one's sake.
    #[test]
    fn guesses_are_waited_for_where_they_are_worth_it() {
        let (mut a, mut s) = (Ahead::default(), Starts::default());
        a.gpu_waited(MS / 10);
        assert!(!a.delays_guesses(s.rate(), 1, 10.0 * MS as f32));
        for k in 0..64 {
            // (runs of three rounds, eight steps apart)
            s.saw(if k % 8 < 3 { 7 } else { 0 }, if k % 8 < 3 { 5 } else { 0 });
        }
        assert!((0.05..0.13).contains(&s.rate()), "{}", s.rate());
        assert!(a.delays_guesses(s.rate(), 1, 10.0 * MS as f32));
        assert!(!a.delays_guesses(s.rate(), 16, 10.0 * MS as f32) && !a.delays_guesses(s.rate(), 1, MS as f32 / 2.0));
        (0..400).for_each(|_| s.saw(0, 0));
        assert!(!a.delays_guesses(s.rate(), 1, 10.0 * MS as f32));
    }
}
