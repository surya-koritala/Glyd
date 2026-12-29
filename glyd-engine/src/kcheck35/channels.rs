//! `kcheck35`'s cases of the delta rule with a decay for each key channel (Kimi delta attention): a prompt's chunks in one pass (kernels/glm.cu) and in two (kernels/delta_channels.cu) against the rule in 64
//! bits on the host, token after token, on random rows whose decays run from next to none to the steepest a bounded gate has. What the two passes are held to beside the bounds is the one pass itself: their
//! error may be no larger than its by more than a hundredth, and they may lean no more, since they compute the same sums in another order.

use super::{bf16, down, down32, place, rel, up, up32, Rng, Tally, KEY_PLACE};
use crate::dev::{Buf, Dev};
use crate::ffi::Result;
use crate::kern::{KdaWs, KernGlm};

const D: usize = 128;
/// The bound of the decays' gate that the models have.
const BOUND: f32 = -5.0;

/// The rule's inputs for `n` tokens of `heads` heads.
struct Rows {
    n: usize,
    heads: usize,
    bound: f32,
    xc: Vec<f32>,
    fg: Vec<f32>,
    dtb: Vec<f32>,
    alog: Vec<f32>,
    bb: Vec<f32>,
    s0: Vec<f32>,
}

/// Which kernel runs a prompt's rows.
#[derive(Clone, Copy, PartialEq)]
enum By {
    Token,
    OnePass,
    TwoPass,
}

/// The outputs (bf16), the state after, and the milliseconds of the fastest of three runs.
type Ran = (Vec<f32>, Vec<f32>, f64);

impl Rows {
    /// Head h's decays lean to a side: the first heads' are the steepest there are, the second ones' next to none, the others' between.
    fn new(r: &mut Rng, n: usize, heads: usize, bound: f32) -> Rows {
        let qd = heads * D;
        let side = |h: usize| [8.0, -8.0, 0.0, -2.0][h % 4];
        Rows {
            n,
            heads,
            bound,
            xc: r.v(n * 3 * qd, -1.0, 1.0),
            fg: r.v(n * qd, -3.0, 3.0),
            dtb: (0..qd).map(|i| side(i / D) + r.f(-1.0, 1.0)).collect(),
            alog: (0..heads).map(|_| r.f(-0.5, 0.5)).collect(),
            bb: r.v(n * heads, -3.0, 3.0),
            s0: (0..qd * D).map(|_| r.f(-0.1, 0.1)).collect(),
        }
    }

    /// The rule in 64 bits, a token after another: the outputs, not rounded, and the state after.
    fn exact(&self) -> (Vec<f64>, Vec<f64>) {
        let (qd, sig) = (self.heads * D, |x: f64| 1.0 / (1.0 + (-x).exp()));
        let mut out = vec![0f64; self.n * qd];
        let mut s: Vec<f64> = self.s0.iter().map(|&x| x as f64).collect();
        for h in 0..self.heads {
            let s = &mut s[h * D * D..][..D * D];
            let a = (self.alog[h] as f64).exp();
            for t in 0..self.n {
                let x = |part: usize| self.xc[(t * 3 + part) * qd + h * D..][..D].iter().map(|&x| x as f64);
                let normed = |part: usize| -> Vec<f64> {
                    let by = 1.0 / (x(part).map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
                    x(part).map(|v| v * by).collect()
                };
                let (q, k) = (normed(0), normed(1));
                let beta = bf16(sig(self.bb[t * self.heads + h] as f64) as f32) as f64;
                let mut d: Vec<f64> = x(2).collect();
                for i in 0..D {
                    let at = self.fg[t * qd + h * D + i] as f64 + self.dtb[h * D + i] as f64;
                    let g = if self.bound < 0.0 { self.bound as f64 * sig(a * at) } else { -a * at.exp().ln_1p() }.exp();
                    for (sv, dv) in s[i * D..][..D].iter_mut().zip(&mut d) {
                        *sv *= g;
                        *dv -= *sv * k[i];
                    }
                }
                let o = &mut out[t * qd + h * D..][..D];
                for i in 0..D {
                    for ((sv, dv), ov) in s[i * D..][..D].iter_mut().zip(&d).zip(o.iter_mut()) {
                        *sv += k[i] * beta * dv;
                        *ov += *sv * q[i];
                    }
                }
                o.iter_mut().for_each(|v| *v /= (D as f64).sqrt());
            }
        }
        (out, s)
    }

    fn gpu(&self, k: &KernGlm, dev: &Dev, by: By) -> Result<Ran> {
        let (xc, fg, dtb, alog, bb) = (up(&self.xc)?, up(&self.fg)?, up32(&self.dtb)?, up32(&self.alog)?, up(&self.bb)?);
        let core = Buf::zeroed(self.n * self.heads * D * 2)?;
        let ws = (by == By::TwoPass).then(|| KdaWs::sized(self.heads)).transpose()?;
        let (n, heads, s) = (self.n as i32, self.heads as i32, dev.stream);
        let (mut least, mut end) = (f64::MAX, Vec::new());
        for _ in 0..3 {
            let st = up32(&self.s0)?;
            dev.sync()?;
            let t = std::time::Instant::now();
            // SAFETY: buffers made here of the sizes the kernels read and write; read after a synchronize.
            unsafe {
                match by {
                    By::TwoPass => k.delta_prompt(s, ws.as_ref(), xc.ptr, fg.ptr, dtb.ptr, alog.ptr, bb.ptr, st.ptr, core.ptr, n, heads, self.bound)?,
                    _ => k.delta(s, by == By::OnePass, xc.ptr, fg.ptr, dtb.ptr, alog.ptr, bb.ptr, st.ptr, core.ptr, n, heads, self.bound)?,
                }
            }
            dev.sync()?;
            least = least.min(1e3 * t.elapsed().as_secs_f64());
            end = down32(&st, self.s0.len())?;
        }
        Ok((down(&core, self.n * self.heads * D)?, end, least))
    }
}

/// The error of `got` against the exact values (the root of the mean square, relative to theirs), and how far it leans: the part of the difference along the exact values.
fn error(got: &[f32], exact: &[f64]) -> (f64, f64) {
    let (mut off, mut along, mut all) = (0f64, 0f64, 0f64);
    for (&g, &e) in got.iter().zip(exact) {
        let d = g as f64 - e;
        off += d * d;
        along += d * e;
        all += e * e;
    }
    ((off / all).sqrt(), along / all)
}

/// The head whose outputs are furthest from the exact ones (`want`, rounded to bf16), in places of bf16 of that head's own largest value: a head that keeps little is not lost beside one that keeps all of its state.
fn by_head(got: &[f32], want: &[f32], heads: usize) -> f64 {
    let of = |x: &[f32], h: usize| x.chunks(D).skip(h).step_by(heads).flatten().copied().collect::<Vec<f32>>();
    (0..heads).map(|h| (of(got, h), of(want, h))).map(|(g, w)| rel(&g, &w) / place(&w)).fold(0.0, f64::max)
}

/// Whether `two` may stand for `one`: no more than a hundredth more error, and a lean no larger than its by more than three standard errors of a mean of so many values (or a millionth).
fn as_good(one: (f64, f64), two: (f64, f64), values: usize) -> bool {
    two.0 <= 1.01 * one.0 && two.1.abs() <= one.1.abs() + (3.0 * one.0 / (values as f64).sqrt()).max(1e-6)
}

pub(super) fn cases(t: &mut Tally, k: &KernGlm, dev: &Dev, r: &mut Rng) -> Result<()> {
    let two = k.has_two_passes();
    if !two {
        println!("--   decay a channel, two passes: not on this GPU (their second takes more shared memory than its blocks have); the chunks in one pass are held alone");
    }
    // (lengths about a chunk's of both kernels and about the rows both passes take at once)
    let mut held = 0;
    for n in [65usize, 145, 512, 700] {
        let rows = Rows::new(r, n, 4, BOUND);
        let (want, want_s) = rows.exact();
        let (want_o, want_s): (Vec<f32>, Vec<f32>) = (want.iter().map(|&x| bf16(x as f32)).collect(), want_s.iter().map(|&x| x as f32).collect());
        let hold = |t: &mut Tally, how: &str, (o, s, _): &Ran| {
            t.rel(&format!("decay a channel, {n} tokens, {how}: outputs"), o, &want_o, place(&want_o), true);
            let far = by_head(o, &want_o, 4);
            t.say(&format!("decay a channel, {n} tokens, {how}: the furthest head's outputs {far:.2} places of its own largest value (bound 1)"), far <= 1.0);
            t.rel(&format!("decay a channel, {n} tokens, {how}: the state after"), s, &want_s, KEY_PLACE / 64.0, false);
        };
        let one = rows.gpu(k, dev, By::OnePass)?;
        hold(t, "one pass", &one);
        if !two {
            continue;
        }
        let both = rows.gpu(k, dev, By::TwoPass)?;
        hold(t, "two passes", &both);
        let (a, b) = (error(&one.0, &want), error(&both.0, &want));
        t.say(
            &format!("decay a channel, {n} tokens: two passes' error {:.4e} (one pass {:.4e}), their lean {:.1e} ({:.1e})", b.0, a.0, b.1, a.1),
            as_good(a, b, want.len()),
        );
        held += 1;
        // (what this must see: the decays of one token turned about. It is the first of a block of 16, where the two sides of a product are split, and the last of the pass: the heads whose decays it changes most
        // forget a token within a few more, and nothing of it would be left in the state after)
        if n == 145 {
            let mut other = Rows {
                n,
                heads: 4,
                bound: BOUND,
                xc: rows.xc.clone(),
                fg: rows.fg.clone(),
                dtb: rows.dtb.clone(),
                alog: rows.alog.clone(),
                bb: rows.bb.clone(),
                s0: rows.s0.clone(),
            };
            other.fg[144 * 4 * D..].iter_mut().for_each(|x| *x = -*x);
            let (o, s, _) = other.gpu(k, dev, By::TwoPass)?;
            let (far, state, whole) = (by_head(&o, &want_o, 4), rel(&s, &want_s), error(&o, &want));
            t.say(
                &format!("decay a channel: one token's decays turned about, a mistake planted: seen (the furthest head's outputs {far:.1} places, the state after {state:.1e}, the error {:.4e})", whole.0),
                far > 1.0 && state > KEY_PLACE / 64.0 && !as_good(a, whole, want.len()),
            );
        }
    }
    // (a gate with no bound: a block of 16 tokens' decays may be past fp32's range, so both roads are the one pass)
    let rows = Rows::new(r, 150, 4, 0.0);
    let (one, asked) = (rows.gpu(k, dev, By::OnePass)?, rows.gpu(k, dev, By::TwoPass)?);
    t.exact("decay a channel without a bound: asked in two passes, run in one: outputs", &asked.0, &one.0);
    t.exact("decay a channel without a bound: asked in two passes, run in one: the state after", &asked.1, &one.1);
    if two {
        t.say(&format!("decay a channel: two passes held to the rule at {held} lengths"), held > 0);
        for heads in [32usize, 96] {
            for n in [65usize, 256, 1024, 2048] {
                let rows = Rows::new(r, n, heads, BOUND);
                let (one, both, step) = (rows.gpu(k, dev, By::OnePass)?, rows.gpu(k, dev, By::TwoPass)?, rows.gpu(k, dev, By::Token)?);
                t.rel(&format!("decay a channel, {heads} heads, {n} tokens: two passes against one, outputs"), &both.0, &one.0, place(&one.0), true);
                println!("time decay a channel, {heads} heads, {n} tokens: two passes {:.3} ms, one {:.3} ms, token by token {:.3} ms", both.2, one.2, step.2);
            }
        }
    }
    Ok(())
}
