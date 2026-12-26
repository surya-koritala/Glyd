//! `glyd-engine moecheck --choice all|plant`: a router's choice by the warp's own reductions (kernels/moe.cu `moe_choose8` to `moe_choose80`) against the choice by exchanges between its lanes (`moe_select8` to
//! `moe_select80`): the same experts and every bit of their weights, for every kind of score a family has, 1 to 2,560 experts, one choice to every expert there is, and rows whose scores are ordinary, many equal ones,
//! zeros of both signs, some not a number, and all but three out of the choice. Then the microseconds of a launch of either.
//!
//! `plant`: the best expert of the first row is made the worst for the reductions alone, and every kind has to give a FAIL line.

use super::{odd::say, rd, up_f32, Rng, Tally};
use crate::dev::{Buf, Dev, Timer};
use crate::ffi::Result;
use crate::moe::{select_index, selects, Router, Scoring, Selects};

/// Rows of a call: some full blocks of four, and one that is not.
const ROWS: usize = 67;
const EXPERTS: [usize; 9] = [1, 5, 48, 128, 256, 288, 512, 1000, 2560];

/// The kinds of choice, with whether each has a bias and a scale an expert.
fn kinds() -> [(&'static str, Router, bool, bool); 10] {
    let (soft, sig) = (Router::softmax(8), Router::sigmoid(22, 5.0));
    let grouped = Router { groups: Some((8, 4)), ..sig };
    [
        ("softmax", soft, false, false),
        ("softmax, a scale for each expert", soft, false, true),
        ("softmax of fp32 logits with a bias, not divided by the sum", Router { bf16_logits: false, renorm: false, ..soft }, true, false),
        ("softmax over the chosen", Router { scoring: Scoring::SoftmaxChosen, ..soft }, false, false),
        ("sigmoid with a bias", sig, true, false),
        ("sigmoid, the bias on the logits", Router { bias_on_logits: true, ..sig }, true, false),
        ("sqrt(softplus) with a bias, weights in bf16", Router { scoring: Scoring::SqrtSoftplus, bf16_weights: true, ..sig }, true, false),
        ("two routers", Router { routers: 2, ..sig }, true, false),
        ("sigmoid, the best groups", grouped, true, false),
        ("sigmoid, the best groups and zeros", Router { groups_zero: true, ..grouped }, true, false),
    ]
}

/// A row of `n` logits of one of the forms.
fn row(r: &mut Rng, form: usize, n: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..n).map(|_| (r.f(-1.0, 1.0) + r.f(-1.0, 1.0) + r.f(-1.0, 1.0)) * 1.3).collect();
    for (i, x) in v.iter_mut().enumerate() {
        *x = match form {
            0 | 1 => *x,
            2 | 3 => (*x * 4.0).round() / 4.0,
            4 => [0.0, -0.0][i % 2],
            5 => [*x, f32::NAN, -f32::NAN, *x][i % 4],
            6 => [f32::NEG_INFINITY, *x][usize::from(i % n.div_ceil(3) == 0)],
            _ => f32::NAN,
        };
    }
    v
}

/// One launch's operands: the rows, the experts and the choices of each, and the buffers.
struct Call<'a> {
    rows: usize,
    experts: usize,
    k: usize,
    router: &'a Router,
    logits: u64,
    bias: u64,
    escale: u64,
    ids: &'a Buf,
    wts: &'a Buf,
}

impl Call<'_> {
    fn launch(&self, dev: &Dev, by: &Selects) -> Result<()> {
        let (t, e, k) = (self.rows as i32, self.experts as i32, self.k as i32);
        // SAFETY: live device buffers of the sizes the kernel reads and writes for these counts.
        unsafe {
            crate::launch!(by[select_index(self.experts)?], [(self.rows as u32).div_ceil(4), 1, 1], [128, 1, 1], dev.stream;
                self.logits, self.bias, self.escale, self.ids.ptr, self.wts.ptr, t, e, k, self.router.flags(), self.router.scale)
        }
    }

    /// The experts and the bits of their weights.
    fn run(&self, dev: &Dev, by: &Selects) -> Result<(Vec<i64>, Vec<u32>)> {
        // (what was there before is no expert and no weight)
        self.ids.fill_async(0x5a, dev.stream)?;
        self.wts.fill_async(0x5a, dev.stream)?;
        self.launch(dev, by)?;
        dev.sync()?;
        Ok((rd(self.ids, self.rows * self.k)?, rd(self.wts, self.rows * self.k)?))
    }
}

pub(super) fn check(dev: &Dev, plant: bool, tally: &mut Tally) -> Result<()> {
    let (lanes, warp) = (selects(dev, false)?, selects(dev, true)?);
    let mut r = Rng(0x2026_1226_0000_0001);
    for (name, router, biased, scaled) in kinds() {
        let (mut wrong, mut calls) = (Vec::new(), 0);
        for e in EXPERTS.into_iter().filter(|e| router.groups.is_none_or(|(g, _)| e % g == 0 && e / g > 1)) {
            // (some experts out of the choice, as a pack that left them out has them, and one with no score to be chosen by)
            let bias: Vec<f32> = (0..e)
                .map(|i| match i % 41 {
                    7 => -1e30,
                    23 => f32::NEG_INFINITY,
                    _ => (r.f(-0.5, 0.5) * 8.0).round() / 8.0,
                })
                .collect();
            let (bias, escale) = (up_f32(&bias)?, up_f32(&(0..e).map(|_| r.f(0.5, 1.5)).collect::<Vec<_>>())?);
            let wide = e * router.routers;
            let mut logits: Vec<f32> = (0..ROWS).flat_map(|t| row(&mut r, t % 8, wide)).collect();
            let given = up_f32(&logits)?;
            let mut ks = [1, router.top_k.min(e), e.min(crate::moe::MAX_TOPK)].to_vec();
            ks.dedup();
            for k in ks {
                let (ids, wts) = (Buf::new(ROWS * k * 8)?, Buf::new(ROWS * k * 4)?);
                let (bias, escale) = (if biased { bias.ptr } else { 0 }, if scaled { escale.ptr } else { 0 });
                let mut call = Call { rows: ROWS, experts: e, k, router: &router, logits: given.ptr, bias, escale, ids: &ids, wts: &wts };
                let want = call.run(dev, &lanes)?;
                let other = if plant {
                    let best = want.0[0].max(0) as usize;
                    let was: Vec<f32> = (0..router.routers).map(|i| std::mem::replace(&mut logits[i * e + best], -1e9)).collect();
                    let other = up_f32(&logits)?;
                    was.into_iter().enumerate().for_each(|(i, x)| logits[i * e + best] = x);
                    Some(other)
                } else {
                    None
                };
                call.logits = other.as_ref().map_or(given.ptr, |b| b.ptr);
                let got = call.run(dev, &warp)?;
                calls += 1;
                let differs = |t: &usize| want.0[t * k..][..k] != got.0[t * k..][..k] || want.1[t * k..][..k] != got.1[t * k..][..k];
                let rows: Vec<usize> = (0..ROWS).filter(differs).collect();
                if let Some(&t) = rows.first() {
                    let of = |x: &(Vec<i64>, Vec<u32>)| format!("{:?} by {:08x?}", &x.0[t * k..][..k.min(4)], &x.1[t * k..][..k.min(4)]);
                    wrong.push(format!("{k} of {e}: {} of {ROWS} rows (row {t}: {}, not {})", rows.len(), of(&got), of(&want)));
                }
            }
        }
        wrong.truncate(4);
        say(tally, format!("the choice by reductions, {name}: {calls} calls of {ROWS} rows"), &wrong);
    }
    if plant {
        println!("{} of {} planted faults were seen", tally.failed.len(), kinds().len());
        return Ok(());
    }
    times(dev, &lanes, &warp, &mut r)
}

/// The microseconds of a launch of each form, one behind another and each waiting for the end of the one before.
fn times(dev: &Dev, lanes: &Selects, warp: &Selects, r: &mut Rng) -> Result<()> {
    const LAUNCHES: usize = 200;
    let timer = Timer::new()?;
    let (soft, sig) = (Router::softmax(8), Router::sigmoid(22, 5.0));
    println!("experts    k  rows   by exchanges  by reductions, us a launch");
    for (e, k, router) in [(48, 4, &soft), (128, 8, &soft), (256, 8, &soft), (512, 22, &sig)] {
        for rows in [1, 4, 16, 64, 1024] {
            let logits = up_f32(&(0..rows).flat_map(|_| row(r, 0, e)).collect::<Vec<_>>())?;
            let (ids, wts) = (Buf::new(rows * k * 8)?, Buf::new(rows * k * 4)?);
            let call = Call { rows, experts: e, k, router, logits: logits.ptr, bias: 0, escale: 0, ids: &ids, wts: &wts };
            let mut us = [f32::MAX; 2];
            crate::device::hold_early(true);
            let timed = (0..6).try_for_each(|turn| -> Result<()> {
                timer.start(dev.stream)?;
                (0..LAUNCHES).try_for_each(|_| call.launch(dev, [lanes, warp][turn % 2]))?;
                us[turn % 2] = us[turn % 2].min(timer.stop(dev.stream)? * 1e3 / LAUNCHES as f32);
                Ok(())
            });
            crate::device::hold_early(false);
            timed?;
            println!("{e:>7} {k:>4} {rows:>5} {:>14.2} {:>14.2}", us[0], us[1]);
        }
    }
    Ok(())
}
