//! The experts of a decode step in one launch (kernels/experts.cu): both products of every chosen expert, the activation between them and each token's weighted sum, for up to
//! `ROWS` rows of any layer whose two stacks are in the four-bit block layout. A small launch before it makes the plan of the pairs by expert (`fold`'s route, bit for bit) and
//! the board its blocks take their work from. What it writes is what the step products (`fold::moe` twice and their sum) write, bit for bit: the activation's rows in the plan's
//! order, each pair's weighted row and the tokens' sums.
//!
//! No step takes it yet: `glyd-engine expertsbench [--rows 1,4,8,16] [--shapes all|NAME,...] [--reps N (200)] [--mb N (2000)] [--no-speed]` (a development build's) holds it to
//! the step products' bits on random layers, then times a layer's expert part both ways.

use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;
use glyd_gpu::pack::INT4_TAG;

/// The most rows of a call: as far as it was measured. (A unit has 8 pairs of an expert at most, so an expert many rows choose is read once for each 8 of them.)
pub const ROWS: usize = 16;
/// The most pairs of a call (a pair: a row and one of its choices), which the tables in a block's shared memory have room for.
const PAIRS: usize = 512;
/// The shared memory a launch may ask for with no more said (CUDA's own limit for a kernel nobody allowed more), which the plan's keeps to.
const PLAIN_SHARED: u32 = 48 << 10;
/// A block's threads.
const THREADS: u32 = 256;

/// The two launches.
pub struct ExpertsCore {
    plan: crate::kt::experts_plan,
    core: crate::kt::experts_core_int4,
}

/// The shared memory a block of the plan's launch takes (kernels/experts.cu: experts_plan): the experts' counts, the pairs' ids and the plan.
fn plan_shared(experts: usize, pairs: usize) -> u32 {
    (experts.div_ceil(2) * 8 + pairs * 8 + (2 + 2 * experts + pairs) * 4) as u32
}

/// The shared memory a block of the second launch takes beside its own arrays: its 8 warps' decodes (glib::S2_BYTES each) and the tables of the pairs (a group, a place, an
/// expert and a weight a pair).
fn core_shared(pairs: usize) -> u32 {
    (8 * 1040 + pairs * (16 + 4 + 4 + 4)) as u32
}

/// A layer's call: its stacks (experts end to end: [experts 2 inter, hidden], the gate's rows and then the up's an expert, and [experts hidden, inter]), the activation (1 SiLU,
/// 2 GELU), `t` rows of `k` choices, and the device addresses of what is read (x bf16 [t, hidden], ids int64 [t, k], wts fp32 [t, k]) and written.
pub struct Call<'a> {
    pub up: &'a Pack,
    pub down: &'a Pack,
    pub experts: usize,
    pub act: i64,
    pub t: usize,
    pub k: usize,
    pub x: u64,
    pub ids: u64,
    pub wts: u64,
    /// int32 [2 + 2 experts + pairs]: `Lib::moe_way`'s plan
    pub plan: u64,
    /// int32 [`board_ints`]
    pub board: u64,
    /// bf16 [pairs, inter], in the plan's order
    pub a: u64,
    /// fp32 [pairs, hidden]
    pub slots: u64,
    /// bf16 [t, hidden]
    pub y: u64,
}

/// The int32 words of the board of a call of `t` rows of `k` choices (kernels/experts.cu: Board).
pub fn board_ints(t: usize, k: usize, hidden: usize) -> usize {
    64 + 5 * t * k + t + t * (hidden / 64)
}

/// The hidden width and the experts' inner one of two stacks this launch takes: the four-bit block layout, whole experts, 64-row blocks. None: the step products'.
pub fn shape(up: &Pack, down: &Pack, experts: usize) -> Option<(usize, usize)> {
    let int4 = |p: &Pack| matches!(p.words, Words::Tiered { tiers, .. } if tiers[0] >> 24 == INT4_TAG);
    let (e, h, i) = (experts as i64, up.cols, down.cols);
    let fits = e > 0 && h > 0 && i > 0 && h % 64 == 0 && i % 64 == 0 && up.rows == e * 2 * i && down.rows == e * h;
    (int4(up) && int4(down) && fits).then_some((h as usize, i as usize))
}

impl ExpertsCore {
    /// The kernels in the current context's module.
    pub fn load() -> Result<ExpertsCore> {
        Ok(ExpertsCore { plan: crate::dev::here()?, core: crate::dev::here()? })
    }

    /// The blocks of the second launch the GPU holds at once, for a call of `pairs` pairs. (The kernel is allowed the largest call's shared memory at every size asked for: the
    /// allowance is the kernel's, so that a smaller one set after it would refuse the larger calls to come.)
    fn blocks(pairs: usize) -> Result<usize> {
        let (a_sm, sms) = crate::fold::per_sm_most(<crate::kt::experts_core_int4 as crate::dev::Typed>::NAME, THREADS, core_shared(pairs), core_shared(PAIRS))?;
        Ok((a_sm * sms) as usize)
    }

    /// Whether this launch takes a call: `shape`'s stacks, a fused activation, up to `ROWS` rows and `PAIRS` pairs, and products whose K the step products leave whole (few experts of few rows:
    /// they split it over blocks, and the parts' sum has another order).
    pub fn takes(up: &Pack, down: &Pack, experts: usize, act: i64, t: usize, k: usize) -> Result<bool> {
        let Some((h, i)) = shape(up, down, experts) else { return Ok(false) };
        let fits = (1..=ROWS).contains(&t) && (1..=PAIRS).contains(&(t * k)) && plan_shared(experts, t * k) <= PLAIN_SHARED;
        Ok(fits && matches!(act, 1 | 2) && crate::fold::moe_whole_k(experts, i / 64, h)? && crate::fold::moe_whole_k(experts, h / 64, i)?)
    }

    /// The layer's experts queued on `s`.
    ///
    /// # Safety
    /// Live device buffers of the sizes `Call` says, the board alone in use by this call; the context of `load` is current.
    pub unsafe fn run(&self, s: Stream, c: &Call) -> Result<()> {
        let (Some((h, i)), true) = (shape(c.up, c.down, c.experts), ExpertsCore::takes(c.up, c.down, c.experts, c.act, c.t, c.k)?) else {
            return err(format!("the experts' one launch does not take {} rows of {} choices over {} experts, activation {}", c.t, c.k, c.experts, c.act));
        };
        let (Words::Tiered { blocks: up_scales, .. }, Words::Tiered { blocks: down_scales, .. }) = (&c.up.words, &c.down.words) else {
            return err("the experts' one launch takes the block words of the four-bit layout");
        };
        let pairs = c.t * c.k;
        // (a block for every unit at most: a group of pairs has a unit for each 64 rows of its two products, and there are as many groups as pairs where all have experts of their own)
        let blocks = ExpertsCore::blocks(pairs)?.min(pairs * (i / 64 + h / 64));
        let (e, t, k, h, i) = (c.experts as i32, c.t as i32, c.k as i32, h as i32, i as i32);
        launch!(self.plan, [1, 1, 1], [32, 1, 1], smem plan_shared(c.experts, pairs), s; c.ids, t, k, e, h, c.plan, c.board, c.y)?;
        launch!(self.core, [blocks as u32, 1, 1], [THREADS, 1, 1], smem core_shared(pairs), s;
            c.up.data, *up_scales, c.down.data, *down_scales, e, h, i, t, k, c.act as i32, c.ids, c.plan, c.board, c.x, c.wts, c.a, c.slots, c.y)
    }
}

#[cfg(feature = "dev")]
pub use bench::run;

#[cfg(feature = "dev")]
mod bench {
    use super::*;
    use crate::args::Args;
    use crate::dev::{Buf, Dev, Timer};
    use crate::ffi::{Error, Lib};
    use crate::gpu_ops::GpuOps;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        /// Under `n`.
        fn below(&mut self, n: usize) -> usize {
            ((self.next() >> 32) as usize * n) >> 32
        }

        /// bf16 words of either sign, from 2^-6 to 2.
        fn rows(&mut self, n: usize) -> Vec<u16> {
            (0..n)
                .map(|_| {
                    let u = self.next() >> 20;
                    ((u & 1) << 15 | (121 + (u >> 1 & 7)) << 7 | (u >> 4 & 127)) as u16
                })
                .collect()
        }
    }

    /// The layers timed: two families' published shapes (experts, hidden, inner width, choices a token).
    const SHAPES: [(&str, usize, usize, usize, usize); 2] = [("256x2048x512", 256, 2048, 512, 8), ("48x1280x512", 48, 1280, 512, 4)];
    /// The layers whose bits are held: experts, hidden, inner width, choices, activation. Row blocks that fill a second unit and that do not, ranges of K that are whole and
    /// that are not, a token that takes every expert.
    const CHECKS: [(usize, usize, usize, usize, i64); 8] = [
        (256, 512, 256, 8, 1),
        (48, 1280, 512, 4, 1),
        (128, 704, 192, 8, 2),
        (64, 576, 320, 6, 1),
        (32, 1088, 448, 1, 2),
        (40, 2048, 512, 2, 1),
        (36, 640, 128, 3, 2),
        (72, 256, 64, 7, 1),
    ];

    /// A stack of experts on the device.
    struct Stack {
        _bufs: [Buf; 2],
        pack: Pack,
    }

    /// `r`: random codes and scales (bf16 of 2^-7 to 2^-5); none: one byte's pattern, for a time alone.
    fn stack(dev: &Dev, experts: usize, rows: usize, cols: usize, r: Option<&mut Rng>) -> Result<Stack> {
        let (n, m) = (experts * rows * cols / 2, experts * rows * cols / 16);
        let (data, scales) = (Buf::new(n)?, Buf::new(m)?);
        match r {
            Some(r) => {
                data.write(0, &(0..n / 8).map(|_| r.next()).collect::<Vec<u64>>())?;
                scales.write(0, &(0..m / 2).map(|_| (r.next() >> 40) as u16 & 0xff | 120 << 7).collect::<Vec<u16>>())?;
            }
            None => {
                data.fill_async(0xA5, dev.stream)?;
                scales.fill_async(0x3C, dev.stream)?;
                dev.sync()?;
            }
        }
        let pack = Pack {
            data: data.ptr,
            words: Words::Tiered { blocks: scales.ptr, block_base: 0, tiers: [INT4_TAG << 24, 0, 0] },
            rows: (experts * rows) as i64,
            cols: cols as i64,
        };
        Ok(Stack { _bufs: [data, scales], pack })
    }

    /// A call's choices: every token's experts drawn evenly, the same ones for every token, or drawn evenly with some routed to no expert (one token wholly).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Choice {
        Even,
        Same,
        Holes,
    }

    fn choices(r: &mut Rng, how: Choice, experts: usize, t: usize, k: usize) -> Vec<i64> {
        let mut ids = Vec::with_capacity(t * k);
        for tok in 0..t {
            let mut row: Vec<i64> = Vec::with_capacity(k);
            while row.len() < k {
                let e = if how == Choice::Same { (row.len() * 5 + 1) % experts } else { r.below(experts) } as i64;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            if how == Choice::Holes {
                row.iter_mut().for_each(|e| {
                    if tok == 1 || r.below(4) == 0 {
                        *e = -1;
                    }
                });
            }
            ids.extend(row);
        }
        ids
    }

    /// What one way of a call writes, and the buffers it needs.
    struct Out {
        plan: Buf,
        board: Buf,
        a: Buf,
        slots: Buf,
        y: Buf,
    }

    impl Out {
        fn new(experts: usize, h: usize, i: usize, t: usize, k: usize) -> Result<Out> {
            let p = t * k;
            Ok(Out {
                plan: Buf::zeroed((2 + 2 * experts + p) * 4)?,
                board: Buf::zeroed(board_ints(t, k, h) * 4)?,
                a: Buf::new(p * i * 2)?,
                slots: Buf::new(p * h * 4)?,
                y: Buf::new(t * h * 2)?,
            })
        }

        /// Every byte the same, not a value a product makes: what a kernel leaves unwritten is seen.
        fn blank(&self, s: Stream) -> Result<()> {
            [&self.a, &self.slots, &self.y].into_iter().try_for_each(|b| b.fill_async(0xFF, s))
        }

        /// The activation's rows and the weighted rows of the pairs that have an expert, and the sums.
        fn read(&self, held: usize) -> Result<(Vec<u16>, Vec<u32>, Vec<u16>)> {
            let (mut a, mut w, mut y) = (vec![0u16; held], vec![0u32; self.slots.bytes / 4], vec![0u16; self.y.bytes / 2]);
            self.a.read(0, &mut a)?;
            self.slots.read(0, &mut w)?;
            self.y.read(0, &mut y)?;
            Ok((a, w, y))
        }
    }

    /// A layer's experts by the launches a step makes today: the plan, the two step products, their sum.
    unsafe fn steps(lib: &Lib, s: Stream, c: &Call, h: usize) -> Result<()> {
        let (e, t, k) = (c.experts as i64, c.t as i64, c.k as i64);
        lib.moe_way(c.ids, t * k, e, c.plan, s)?;
        lib.moe(c.up, e, c.x, t, k, true, c.plan, c.act, 0, 0, c.a, 0, 0, 0, s, (0, 0))?;
        lib.moe(c.down, e, c.a, t, k, false, c.plan, 0, c.wts, c.ids, c.y, c.slots, c.t * c.k * h * 4, 0, s, (0, 0))
    }

    /// The new launch's bits against the step products' on random layers, and one input `reps` times.
    fn check(dev: &Dev, lib: &Lib, core: &ExpertsCore, reps: usize) -> Result<()> {
        let mut r = Rng(0x2026_1223_0F2A_0001);
        let mut seen = 0usize;
        for (experts, h, i, k, act) in CHECKS {
            let (up, down) = (stack(dev, experts, 2 * i, h, Some(&mut r))?, stack(dev, experts, h, i, Some(&mut r))?);
            for t in [1usize, 2, 3, 4, 8, 9, 16] {
                for how in [Choice::Even, Choice::Same, Choice::Holes] {
                    let ids = choices(&mut r, how, experts, t, k);
                    let held = ids.iter().filter(|&&e| e >= 0).count() * i;
                    let (x, idb, wb) = (Buf::new(t * h * 2)?, Buf::new(t * k * 8)?, Buf::new(t * k * 4)?);
                    x.write(0, &r.rows(t * h))?;
                    idb.write(0, &ids)?;
                    wb.write(0, &(0..t * k).map(|_| (1 + r.below(1000)) as f32 / 4000.0).collect::<Vec<f32>>())?;
                    let (old, new) = (Out::new(experts, h, i, t, k)?, Out::new(experts, h, i, t, k)?);
                    let call = |o: &Out| Call {
                        up: &up.pack,
                        down: &down.pack,
                        experts,
                        act,
                        t,
                        k,
                        x: x.ptr,
                        ids: idb.ptr,
                        wts: wb.ptr,
                        plan: o.plan.ptr,
                        board: o.board.ptr,
                        a: o.a.ptr,
                        slots: o.slots.ptr,
                        y: o.y.ptr,
                    };
                    let what = format!("{experts} experts of {h} by {i}, {k} a token, activation {act}, {t} rows, {how:?} choices");
                    if !ExpertsCore::takes(&up.pack, &down.pack, experts, act, t, k)? {
                        return err(format!("{what}: a call the launch does not take, so nothing was held"));
                    }
                    old.blank(dev.stream)?;
                    // SAFETY: live device buffers of the sizes the products read and write.
                    unsafe { steps(lib, dev.stream, &call(&old), h)? };
                    dev.sync()?;
                    let want = old.read(held)?;
                    for rep in 0..if how == Choice::Even && t == 16 { reps.max(1) } else { 1 } {
                        new.blank(dev.stream)?;
                        // SAFETY: as above.
                        unsafe { core.run(dev.stream, &call(&new))? };
                        dev.sync()?;
                        if new.read(held)? != want {
                            println!("FAIL {what}, run {rep}: not the step products' bits");
                            return err("the experts' one launch does not give the step products' bits");
                        }
                        seen += 1;
                    }
                }
            }
            println!("ok   {experts} experts of {h} by {i}, {k} a token, activation {act}: 1 to 16 rows, the step products' bits");
        }
        println!("{seen} runs, every value the step products' bit for bit");
        Ok(())
    }

    /// Microseconds a layer of `calls` layers replayed as a graph: the median of 7 after one not timed.
    fn time(dev: &Dev, calls: usize, body: impl Fn(usize) -> Result<()>) -> Result<f64> {
        let g = dev.capture(|| (0..calls).try_for_each(&body))?;
        let t = Timer::new()?;
        let mut us = Vec::new();
        for rep in 0..8 {
            t.start(dev.stream)?;
            // SAFETY: the buffers and kernels captured are alive and unchanged since.
            unsafe { g.launch(dev.stream) }?;
            let ms = t.stop(dev.stream)? as f64;
            if rep > 0 {
                us.push(ms * 1e3 / calls as f64);
            }
        }
        us.sort_by(f64::total_cmp);
        Ok(us[us.len() / 2])
    }

    pub fn run(a: &Args) -> Result<()> {
        let (dev, lib) = (Dev::new(0)?, Lib::find()?);
        let core = ExpertsCore::load()?;
        println!("{} (sm_{}{}): the experts of a decode step in one launch, up to {} blocks at once", dev.name, dev.cc.0, dev.cc.1, ExpertsCore::blocks(1)?);
        check(&dev, &lib, &core, a.num("reps", 200usize)?)?;
        if a.has("no-speed") {
            return Ok(());
        }
        let rows: Vec<usize> = a
            .flag("rows")
            .unwrap_or("1,4,8,16")
            .split(',')
            .map(|x| x.trim().parse().map_err(|_| Error(format!("--rows {x}: not a number"))))
            .collect::<Result<_>>()?;
        let want: Vec<&str> = a.flag("shapes").filter(|s| *s != "all").map(|s| s.split(',').collect()).unwrap_or_default();
        let mb = a.num("mb", 2000usize)?;
        let mut r = Rng(0x2026_1223_0F2A_0002);
        println!("a layer's experts alone, layers of their own weights one after the other (so that they come from memory), as a step's graph replays them:");
        println!("{:<13} {:>4} {:>9} {:>8} | {:>9} {:>9} {:>7}", "layer", "rows", "experts", "MB", "today us", "one us", "ratio");
        for (name, experts, h, i, k) in SHAPES.into_iter().filter(|s| want.is_empty() || want.contains(&s.0)) {
            let expert = 3 * h * i * 9 / 16;
            let layers = (mb * 1_000_000).div_ceil(expert * experts);
            let stacks = (0..layers).map(|_| Ok((stack(&dev, experts, 2 * i, h, None)?, stack(&dev, experts, h, i, None)?))).collect::<Result<Vec<_>>>()?;
            for &t in &rows {
                let calls = layers.max(24);
                let ids: Vec<Vec<i64>> = (0..calls).map(|_| choices(&mut r, Choice::Even, experts, t, k)).collect();
                let read: usize = ids.iter().map(|v| v.iter().collect::<std::collections::HashSet<_>>().len()).sum();
                let (x, idb, wb) = (Buf::new(calls * t * h * 2)?, Buf::new(calls * t * k * 8)?, Buf::new(calls * t * k * 4)?);
                x.write(0, &r.rows(calls * t * h))?;
                idb.write(0, &ids.concat())?;
                wb.write(0, &vec![1.0f32 / k as f32; calls * t * k])?;
                let o = Out::new(experts, h, i, t, k)?;
                let call = |c: usize| Call {
                    up: &stacks[c % layers].0.pack,
                    down: &stacks[c % layers].1.pack,
                    experts,
                    act: 1,
                    t,
                    k,
                    x: x.ptr + (c * t * h * 2) as u64,
                    ids: idb.ptr + (c * t * k * 8) as u64,
                    wts: wb.ptr + (c * t * k * 4) as u64,
                    plan: o.plan.ptr,
                    board: o.board.ptr,
                    a: o.a.ptr,
                    slots: o.slots.ptr,
                    y: o.y.ptr,
                };
                // SAFETY: live device buffers of the sizes the products read and write.
                let old = time(&dev, calls, |c| unsafe { steps(&lib, dev.stream, &call(c), h) })?;
                // SAFETY: as above.
                let new = time(&dev, calls, |c| unsafe { core.run(dev.stream, &call(c)) })?;
                let each = read as f64 / calls as f64;
                println!("{name:<13} {t:>4} {each:>9.1} {:>8.1} | {old:>9.1} {new:>9.1} {:>7.2}", each * expert as f64 / 1e6, new / old);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn int4(rows: i64, cols: i64) -> Pack {
        Pack { data: 0, words: Words::Tiered { blocks: 0, block_base: 0, tiers: [INT4_TAG << 24, 0, 0] }, rows, cols }
    }

    #[test]
    fn the_largest_call_fits_a_blocks_shared_memory() {
        // (its own arrays: 8 warps' sums and the decode's table, kernels/experts.cu. Two blocks an SM in the 100 KB that Ampere and later GPUs give)
        let own = 8 * 64 * 8 * 4 + 256 * 4;
        assert!(2 * (own + core_shared(PAIRS)) <= 100 << 10, "{}", core_shared(PAIRS));
        assert!(plan_shared(512, PAIRS) <= PLAIN_SHARED, "{}", plan_shared(512, PAIRS));
    }

    #[test]
    fn stacks_of_whole_experts_in_the_four_bit_layout_are_taken() {
        let (e, h, i) = (48i64, 1280i64, 512i64);
        assert_eq!(shape(&int4(e * 2 * i, h), &int4(e * h, i), e as usize), Some((1280, 512)));
        assert_eq!(shape(&int4(e * i, h), &int4(e * h, i), e as usize), None, "a first matrix with no gate");
        assert_eq!(shape(&int4(e * 2 * i, h), &int4(e * h, i), 0), None);
        let mut other = int4(e * h, i);
        other.words = Words::Tiered { blocks: 0, block_base: 0, tiers: [glyd_gpu::pack::INT5_TAG << 24, 0, 0] };
        assert_eq!(shape(&int4(e * 2 * i, h), &other, e as usize), None, "another level");
    }
}
