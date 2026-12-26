//! `kcheck35`'s cases of several prompts in one launch (src/kern/prompts.rs): the gated delta rule's two passes and the convolution before it, over the prompts of a pass together, held to a launch of
//! each kernel for every prompt by itself. A block takes one prompt's rows and state in both, so every output, every state and every row of the pass that is none of theirs has to be the same, bit for
//! bit. GLYD_ENGINE_PROMPTS_AT_ONCE=astray plants a mistake, two prompts with a wrong state, which every case has to say FAIL of.

use super::{down, down32, up, up32, Delta, Rng, Tally};
use crate::dev::{Buf, Dev};
use crate::ffi::Result;
use crate::kern::prompts::{Run, PROMPTS};
use crate::kern::{GdnWs, Kern35};

/// The rows before each prompt that are none of theirs: a decode step's, or a prompt's that is too short for two passes.
const OTHERS: usize = 3;

/// What a run leaves: the convolution's outputs and the rule's of the whole pass, and each prompt's states after, the convolution's and the rule's.
type Left = [Vec<f32>; 4];

/// Prompts of `lens` tokens in one pass, for `nk` key heads and `nv` value heads, with the scratch of a pass of `room` rows.
fn case(t: &mut Tally, k: &Kern35, dev: &Dev, r: &mut Rng, (nk, nv): (usize, usize), lens: &[usize], room: usize) -> Result<()> {
    let s = dev.stream;
    let mut rows = 0;
    let mut place = |&n: &usize| {
        rows += OTHERS + n;
        (rows - n, n)
    };
    let places: Vec<(usize, usize)> = lens.iter().map(&mut place).collect();
    let d = Delta::new(r, rows, nk, nv);
    let (c, vd) = (d.c(), nv * 128);
    let (xc, ba, al, dt, w) = (up(&d.xc)?, up(&d.ba)?, up32(&d.a_log)?, up(&d.dt_bias)?, up(&r.v(c * 4, -0.6, 0.6))?);
    let last: Vec<Vec<f32>> = lens.iter().map(|_| r.v(3 * c, -3.0, 3.0)).collect();
    let states: Vec<Vec<f32>> = lens.iter().map(|_| (0..vd * 128).map(|_| r.f(-0.1, 0.1)).collect()).collect();
    let ws = GdnWs::sized(nk, nv, room)?;
    let (ci, sba, heads) = (c as i32, 2 * nv as i32, (nk as i32, nv as i32));
    // (the pass by either way, and its least milliseconds of three from the same states: the convolution's, the rule's)
    let run = |together: bool| -> Result<(Left, [f64; 2])> {
        let (mut ms, mut left) = ([f64::MAX; 2], None);
        for _ in 0..3 {
            let last: Vec<Buf> = last.iter().map(|v| up(v)).collect::<Result<_>>()?;
            let states: Vec<Buf> = states.iter().map(|v| up32(v)).collect::<Result<_>>()?;
            let runs = |of: &[Buf]| -> Vec<Run> { places.iter().zip(of).map(|(&(row, rows), b)| Run { row, rows, state: b.ptr }).collect() };
            let (convs, rules) = (runs(&last), runs(&states));
            // (a value no kernel makes here, so that a row written that is no prompt's is seen)
            let (y, core) = (up(&vec![7f32; rows * c])?, up(&vec![7f32; rows * vd])?);
            let at = |p: u64, row: usize, width: usize| p + (row * width * 2) as u64;
            dev.sync()?;
            let begun = std::time::Instant::now();
            // SAFETY: live buffers made here of the sizes the kernels read and write; the stream orders the launches and is synchronized before they are read.
            unsafe {
                if together {
                    k.conv_prompts(s, xc.ptr, ci, w.ptr, y.ptr, ci, &convs)?;
                } else {
                    for r in &convs {
                        k.conv(s, at(xc.ptr, r.row, c), ci, w.ptr, r.state, at(y.ptr, r.row, c), r.rows as i32, ci)?;
                    }
                }
            }
            dev.sync()?;
            let between = begun.elapsed();
            // SAFETY: as above.
            unsafe {
                if together {
                    k.delta_prompts(s, &ws, (xc.ptr, ci), (ba.ptr, sba), (al.ptr, dt.ptr), core.ptr, &rules, heads)?;
                } else {
                    for r in &rules {
                        let (x, b, o) = (at(xc.ptr, r.row, c), at(ba.ptr, r.row, 2 * nv), at(core.ptr, r.row, vd));
                        k.delta_prompt(s, Some(&ws), x, ci, b, sba, al.ptr, dt.ptr, r.state, o, r.rows as i32, heads.0, heads.1)?;
                    }
                }
            }
            dev.sync()?;
            let spent = [between, begun.elapsed() - between].map(|t| 1e3 * t.as_secs_f64());
            ms = [ms[0].min(spent[0]), ms[1].min(spent[1])];
            left = Some((y, core, last, states));
        }
        let (y, core, last, states) = left.expect("three runs");
        let last: Vec<Vec<f32>> = last.iter().map(|b| down(b, 3 * c)).collect::<Result<_>>()?;
        let states: Vec<Vec<f32>> = states.iter().map(|b| down32(b, vd * 128)).collect::<Result<_>>()?;
        Ok(([down(&y, rows * c)?, down(&core, rows * vd)?, last.concat(), states.concat()], ms))
    };
    let ((want, each), (got, once)) = (run(false)?, run(true)?);
    let said = if lens.len() > 6 {
        format!("{} prompts of {} to {} tokens", lens.len(), lens[0], lens[lens.len() - 1])
    } else {
        format!("prompts of {lens:?} tokens")
    };
    let said = format!("{said} in one launch ({nv} value heads over {nk} key heads, scratch for {room} rows)");
    for (what, (g, w)) in
        ["the convolution's outputs", "the delta rule's outputs", "the convolution's states", "the delta rule's states"].iter().zip(got.iter().zip(&want))
    {
        t.exact(&format!("{said} against a launch each: {what}"), g, w);
    }
    println!("time {said}: convolution {:.3} ms, a launch each {:.3}; delta rule {:.3} ms, a launch each {:.3}", once[0], each[0], once[1], each[1]);
    Ok(())
}

pub(super) fn cases(t: &mut Tally, k: &Kern35, dev: &Dev) -> Result<()> {
    if crate::dev::smem64() {
        println!("not checked: several prompts in one launch of the delta rule (64 KiB of shared memory a block, where its two passes do not run)");
        return Ok(());
    }
    // (random numbers of its own: the cases after it keep theirs)
    let mut r = Rng(0x2026_1226_0035_0007);
    // two prompts of one length, and of three the longest last: what the times are read for
    case(t, k, dev, &mut r, (16, 32), &[1024, 1024], 2048)?;
    case(t, k, dev, &mut r, (16, 32), &[300, 300, 1100], 2048)?;
    // the shortest that takes two passes, last chunks of 1 to 64 rows, and scratch for fewer than all of them, so that the launches are several
    case(t, k, dev, &mut r, (16, 48), &[65, 128, 1000, 191], 2048)?;
    case(t, k, dev, &mut r, (2, 4), &[1100, 65, 300, 129, 640], 1152)?;
    // more prompts than a launch takes
    let many: Vec<usize> = (0..PROMPTS + 3).map(|i| 65 + 7 * i).collect();
    case(t, k, dev, &mut r, (4, 8), &many, 4096)
}
