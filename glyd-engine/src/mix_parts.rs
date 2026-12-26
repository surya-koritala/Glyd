//! The gated residuals' mix (`Residual::GatedStreams`) with its low-rank products cut over the GPU's processors (kernels/mix_parts.cu): the down product with the activation and the inject product in one launch, a part of
//! the columns a block, and the up product with the mix in another. Where the products of whole rows of blocks (src/skinny.rs, the library's) leave most processors without work on matrices this short, these give each a piece.
//!
//! A row's bits are its own at any number of rows (the parts are cut by the matrix's shape, a row is a column of its own of the tensor cores' tile), and not those of the launches they replace, which add the columns up in
//! another order: `--exact-replies` keeps those. `most_rows` says on which GPU classes and up to how many rows a mix runs so.
//!
//! `glyd-engine mixcheck [--bits 4,5,6,13] [--m 1,4,8,16,32,48,64] [--mb N (512)] [--no-speed] [--plant part]` (a development build's; no model needed): on random matrices of several shapes every sum against the exact one beside the
//! launches they replace, a row's bits beside others and however its parts are added, and the time of both. `--plant part`: one part of one row's sums is lost in one of the runs, which it has to see.

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;

/// The layouts' numbers (tiers[0] >> 24), in the order of the kernels.
const LAYOUTS: [u32; 4] = [glyd_gpu::pack::INT4_TAG, glyd_gpu::pack::INT5_TAG, glyd_gpu::pack::INT6_TAG, glyd_gpu::pack::INT4H_TAG];

/// The columns of a part (kernels/mix_parts.cu, `MIX_PAIRS`), and the values of a stream a block of the up product mixes.
const PART: usize = 640;
const VALUES: usize = 32;

/// The rows a block takes on one read of its weights, the most last (kernels/mix_parts.cu, `MIX_ROWS`).
const ROWS: [usize; 3] = [16, 32, 64];

/// The rows a block of a launch of `n` takes, whose matrix is cut into `cuts` blocks: the fewest at which each block has a processor to itself, for a second round of blocks costs more than more rows in one.
fn a_block(n: usize, cuts: usize, processors: usize) -> usize {
    ROWS.into_iter().find(|&r| n.div_ceil(r) * cuts <= processors).unwrap_or(ROWS[2])
}

/// The most rows by parts on any class: a block's most rows on one read of its weights. With more of them the launches these replace were the faster ones for the largest matrices.
pub(crate) const ROWS_MOST: usize = ROWS[2];

/// The most rows of a pass whose mixes run by parts on a GPU of the code `code` (`fold::gpu_code`) with `sms` processors; 0: none do. A class belongs here once these take less time than the launches they replace
/// (`mixcheck`) and their sums are no further from the exact ones. That holds for a whole Hopper GPU, where a whole model's replies were read against the release's own too, and for a large GeForce card of the Ada
/// generation (there but for four streams of 4,096 values at a rank of 512, the largest mix of the check, which takes a little more from 32 rows on). A GPU of a class with fewer processors gives each more of the
/// blocks, which is another measurement: it keeps the launches it had, as every other class does.
pub(crate) fn rows_of(code: i64, sms: i64) -> usize {
    if crate::fold::whole_hopper(code, sms) || crate::fold::large_geforce_ada(code, sms) {
        ROWS_MOST
    } else {
        0
    }
}

/// `rows_of` this GPU. A development build's GLYD_ENGINE_MIX_PARTS=1 has them run so on any, 0 on none: for checks of a class, and for the time and the replies before and after.
pub(crate) fn most_rows(dev: &Dev) -> usize {
    match crate::tune!("GLYD_ENGINE_MIX_PARTS").as_deref() {
        Some("0") => 0,
        Some(_) => ROWS_MOST,
        None => rows_of(crate::fold::gpu_code(dev.cc_pair(), &dev.name), dev.sms.into()),
    }
}

/// The mixes launched by parts so far (a replayed graph's are not told apart from its other launches: a count of the passes that were launched).
#[cfg(feature = "dev")]
static RUNS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many mixes were launched by parts, where GLYD_ENGINE_MIX_PARTS=1 asks for them.
#[cfg(feature = "dev")]
pub fn asked_for() -> Option<u64> {
    (crate::tune!("GLYD_ENGINE_MIX_PARTS").as_deref() == Some("1")).then(|| RUNS.load(std::sync::atomic::Ordering::Relaxed))
}

/// Up to this many rows the last block of 64 outputs to end adds the parts' sums; more rows have a launch of its own for it, in which every processor adds some.
const LAST: usize = 8;

type By<T> = crate::dev::ByArgs<crate::dev::ArgsOf<T>>;

/// The matrices of a mix and its sizes: `down` [rank, streams d], `up` [streams d, rank], and the inject matrix [streams, streams d] in bf16 (0: none, a model's last mix).
#[derive(Clone, Copy)]
pub(crate) struct Mats<'a> {
    pub down: &'a Pack,
    pub up: &'a Pack,
    pub inject: u64,
    pub d: usize,
    pub streams: usize,
}

/// A mix's rows on the device: the normed streams x [n, streams, d], and what it writes: mid [n, rank], h [n, d], inj [n, streams] fp32.
#[derive(Clone, Copy)]
pub(crate) struct Rows {
    pub x: u64,
    pub mid: u64,
    pub h: u64,
    pub inj: u64,
}

pub(crate) struct MixParts {
    // (by `LAYOUTS`)
    down: [By<crate::kt::mix_downl4>; 4],
    up: [By<crate::kt::mix_upl4>; 4],
    sums: crate::kt::mix_sums,
    /// The parts' sums and the blocks' counts, for the mixes `new` was told of.
    parts: Buf,
    done: Buf,
    processors: usize,
    /// The most rows of a mix there is room for.
    pub(crate) most: usize,
}

/// The layout's place among the kernels, and the exponent the exact four-bit layout's scales count from.
fn layout(w: &Pack) -> Option<(usize, u32)> {
    let Words::Tiered { tiers, .. } = w.words else { return None };
    LAYOUTS.iter().position(|&l| l == tiers[0] >> 24).map(|i| (i, if i == 3 { tiers[1] } else { 0 }))
}

/// The bytes of the parts' sums and the counts for `n` rows of a mix of `k` columns and rank `r`: 64 outputs a group, the inject product a group more.
fn room(n: usize, k: usize, r: usize) -> (usize, usize) {
    let (groups, parts) = (r / 64 + 1, k.div_ceil(PART));
    (n.next_multiple_of(ROWS[2]) * groups * parts * 64 * 4, n.div_ceil(ROWS[0]) * groups * 4)
}

impl MixParts {
    /// The kernels with room for mixes of up to `n` rows of `k` columns (streams times d) and rank `r`.
    pub(crate) fn new(dev: &Dev, n: usize, k: usize, r: usize) -> Result<MixParts> {
        let (parts, done) = room(n, k, r);
        Ok(MixParts {
            down: [
                dev.by_args::<crate::kt::mix_downl4>()?,
                dev.by_args::<crate::kt::mix_downl5>()?,
                dev.by_args::<crate::kt::mix_downl6>()?,
                dev.by_args::<crate::kt::mix_downl4h>()?,
            ],
            up: [
                dev.by_args::<crate::kt::mix_upl4>()?,
                dev.by_args::<crate::kt::mix_upl5>()?,
                dev.by_args::<crate::kt::mix_upl6>()?,
                dev.by_args::<crate::kt::mix_upl4h>()?,
            ],
            sums: dev.typed()?,
            parts: Buf::new(parts.max(4))?,
            done: Buf::zeroed(done.max(4))?,
            processors: dev.sms as usize,
            most: n,
        })
    }

    /// Whether these kernels take such a mix: whole matrices of a layout they read, one to four streams of a multiple of 64 values, and a rank of a multiple of 64.
    pub(crate) fn takes(m: &Mats) -> bool {
        let (k, r) = ((m.streams * m.d) as i64, m.down.rows);
        layout(m.down).is_some()
            && layout(m.up).is_some()
            && (1..=4).contains(&m.streams)
            && m.d % 64 == 0
            && r > 0
            && r % 64 == 0
            && (m.down.cols, m.up.rows, m.up.cols) == (k, k, r)
    }

    /// The mix of `n` rows: the activated down product into `mid`, the gated mean into `h` and, with an inject matrix, the weights of the block's output into `inj`.
    ///
    /// # Safety
    /// Live device buffers of those sizes on the engine's stream, x and mid on 16 bytes; `takes` said yes to `m`; one stream runs a MixParts' mixes in turn.
    pub(crate) unsafe fn run(&self, s: Stream, m: &Mats, rows: Rows, n: usize) -> Result<()> {
        #[cfg(feature = "dev")]
        RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.by(n > LAST, s, m, rows, n)
    }

    unsafe fn by(&self, apart: bool, s: Stream, m: &Mats, rows: Rows, n: usize) -> Result<()> {
        self.down(apart, s, m, rows, n)?;
        self.up(s, m, rows, n)
    }

    /// The down product, its activation and the inject product; `apart`: the parts added in a launch of their own (the same bits).
    unsafe fn down(&self, apart: bool, s: Stream, m: &Mats, w: Rows, n: usize) -> Result<()> {
        let (Some((l, base)), Words::Tiered { blocks, .. }) = (layout(m.down), m.down.words) else {
            return err("a mix by parts of a layout its kernels do not read");
        };
        let (k, r) = (m.streams * m.d, m.down.rows as usize);
        let need = room(n, k, r);
        if w.x % 16 != 0 || need.0 > self.parts.bytes || need.1 > self.done.bytes {
            return err(format!("a mix by parts of {n} rows of {k}: more than it has room for, or rows off 16 bytes"));
        }
        let (parts, groups) = (k.div_ceil(PART), r / 64 + usize::from(m.inject != 0));
        let per = a_block(n, parts * groups, self.processors);
        let grid = [parts as u32, groups as u32, n.div_ceil(per) as u32];
        launch!(
            self.down[l], grid, [320, 1, 1], s;
            m.down.data, blocks, m.inject, w.x, w.mid, w.inj, self.parts.ptr, self.done.ptr, k as i32, r as i32, m.streams as i32, n as i32, base, apart as i32, 0i32, per as i32
        )?;
        if !apart {
            return Ok(());
        }
        #[cfg(feature = "dev")]
        check::plant(&self.parts, s, (n, per), r / 64, parts)?;
        let inj = if m.inject != 0 { w.inj } else { 0 };
        launch!(self.sums, [n as u32, groups.div_ceil(4) as u32, 1], [256, 1, 1], s; self.parts.ptr, w.mid, inj, parts as i32, r as i32, m.streams as i32, per as i32)
    }

    /// The up product and the mix.
    unsafe fn up(&self, s: Stream, m: &Mats, w: Rows, n: usize) -> Result<()> {
        let (Some((l, base)), Words::Tiered { blocks, .. }) = (layout(m.up), m.up.words) else {
            return err("a mix by parts of a layout its kernels do not read");
        };
        if w.mid % 16 != 0 {
            return err("a mix by parts: its rows off 16 bytes");
        }
        let per = a_block(n, m.d / VALUES, self.processors);
        let grid = [(m.d / VALUES) as u32, n.div_ceil(per) as u32, 1];
        launch!(self.up[l], grid, [256, 1, 1], s; m.up.data, blocks, w.mid, w.x, w.h, m.d as i32, m.up.cols as i32, m.streams as i32, n as i32, base, per as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The room is for the rows as the blocks take them, and for the inject product beside the outputs.
    #[test]
    fn a_mix_has_room_for_whole_tiles_of_rows() {
        // (four streams of 2,560 at rank 320: 16 parts of 6 groups)
        assert_eq!(room(64, 10240, 320), (64 * 6 * 16 * 64 * 4, 4 * 6 * 4));
        assert_eq!(room(1, 10240, 320), (64 * 6 * 16 * 64 * 4, 6 * 4));
        assert_eq!(room(65, 2048, 128), (128 * 3 * 4 * 64 * 4, 5 * 3 * 4));
    }

    /// By parts only where it was measured: the class, and as many processors at the least.
    #[test]
    fn a_mix_runs_by_parts_only_on_the_gpus_it_was_measured_on() {
        use crate::fold::{ADA, GEFORCE, HOPPER, L4, L40S};
        assert_eq!([114, 132, 60].map(|sms| rows_of(HOPPER, sms)), [64, 64, 0]);
        assert_eq!([80, 128, 24].map(|sms| rows_of(GEFORCE + ADA, sms)), [64, 64, 0]);
        assert_eq!([80, 86, ADA, L4 + ADA, L40S + ADA, 120].map(|code| rows_of(code, 192)), [0; 6]);
    }

    /// As few rows a block as leave each block a processor, and never more blocks for want of processors than the most rows make.
    #[test]
    fn a_block_takes_the_fewest_rows_that_leave_it_a_processor() {
        assert_eq!([1, 16, 17, 64].map(|n| a_block(n, 96, 114)), [16, 16, 32, 64]);
        assert_eq!([16, 48, 64].map(|n| a_block(n, 21, 114)), [16, 16, 16]);
        assert_eq!([16, 64, 128].map(|n| a_block(n, 96, 80)), [64, 64, 64]);
    }
}

#[cfg(feature = "dev")]
pub use check::run;

#[cfg(feature = "dev")]
mod check {
    use super::*;
    use crate::args::Args;
    use crate::dev::Timer;
    use crate::ffi::{Error, Lib};
    use crate::gpu_ops::GpuOps;
    use crate::skinny::SkinnyKern;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn f(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (self.next() >> 40) as f32 / (1u64 << 24) as f32 * (hi - lo)
        }
    }

    fn bf16(v: f32) -> u16 {
        let b = v.to_bits();
        ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
    }

    fn of(b: u16) -> f64 {
        f32::from_bits((b as u32) << 16) as f64
    }

    fn sigmoid(x: f64) -> f64 {
        1.0 / (1.0 + (-x).exp())
    }

    /// A pack on the device of random codes under scales about `scale` (bits 13: the exact four-bit layout, whose random scales are of any size under its base).
    struct Held {
        _bufs: [Buf; 2],
        pack: Pack,
    }

    fn pack(bits: usize, rows: usize, cols: usize, scale: f32, r: &mut Rng) -> Result<Held> {
        let (l, step) = match bits {
            4 => (0, 512),
            5 => (1, 640),
            6 => (2, 768),
            13 => (3, 512),
            _ => return err(format!("--bits {bits}: 4, 5, 6 or 13")),
        };
        let steps = rows / 64 * (cols / 16);
        let mut data = vec![0u8; steps * step];
        data.chunks_mut(8).for_each(|c| c.copy_from_slice(&r.next().to_le_bytes()));
        // (the exact layout's: a sign, four bits of an exponent over the base, of which the lowest two values, and eleven of a significand)
        let scales: Vec<u16> = (0..steps / 2 * 64).map(|_| if l == 3 { (r.next() & 0x8FFF) as u16 } else { bf16(r.f(0.5 * scale, 2.0 * scale)) }).collect();
        let base = (scale.log2().floor() as i32 + 127) as u32;
        let (a, b) = (Buf::new(data.len())?, Buf::new(scales.len() * 2)?);
        a.write(0, &data)?;
        b.write(0, &scales)?;
        let words = Words::Tiered { blocks: b.ptr, block_base: 0, tiers: [LAYOUTS[l] << 24, if l == 3 { base } else { 0 }, 0] };
        let pack = Pack { data: a.ptr, words, rows: rows as i64, cols: cols as i64 };
        Ok(Held { _bufs: [a, b], pack })
    }

    /// (d, streams, rank): the shape the kernels were cut for, smaller ones, and other counts of streams and ranks.
    const SHAPES: &[(usize, usize, usize)] =
        &[(2560, 4, 320), (4096, 4, 512), (1536, 4, 192), (1024, 4, 128), (512, 4, 64), (2560, 2, 320), (2560, 3, 256), (2560, 1, 320)];

    /// The launches the mix by parts replaces, as the engine picks them for rows that decode.
    struct Before {
        lib: Lib,
        skinny: SkinnyKern,
        kres: crate::dynamic::residual::KernRes,
        kqx: crate::kern::qwen4x::KernQx,
        gates: Buf,
        ws: Buf,
        done: Buf,
    }

    impl Before {
        unsafe fn lin(&self, s: Stream, w: &Pack, x: u64, n: usize, y: u64) -> Result<()> {
            let few = self.skinny.chosen(w, w.rows as usize, false);
            if few && self.skinny.tiled(w, w.rows as usize, n) {
                return self.skinny.tile(s, w, x, (y, false), n);
            }
            if few && n <= self.skinny.most() && !self.skinny.lags(w.rows as usize, w.cols as usize, n) {
                return self.skinny.gemv(s, w, x, y, n);
            }
            self.lib.linear(w, x, n as i64, y, self.ws.ptr, self.ws.bytes, self.done.ptr, s)
        }

        unsafe fn run(&self, s: Stream, m: &Mats, w: Rows, n: usize) -> Result<()> {
            self.lin(s, m.down, w.x, n, w.mid)?;
            self.kqx.silu4(s, w.mid, n * m.down.rows as usize, m.streams)?;
            self.lin(s, m.up, w.mid, n, self.gates.ptr)?;
            let inject = if m.inject != 0 { crate::dynamic::residual::Inject::By(m.inject) } else { crate::dynamic::residual::Inject::None };
            self.kres.gated(s, self.gates.ptr, w.x, inject, w.h, w.inj, n as u32, m.d as i32, m.streams)
        }
    }

    /// Whether the next mix whose parts are added apart loses one of them, once (`--plant part`).
    static PLANT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    /// The planted fault, between the parts and their adding: of one row of the `n` (`per` a block), the second of the `parts` of its last 64 of `outs` times 64 outputs.
    pub(super) fn plant(sums: &Buf, s: Stream, (n, per): (usize, usize), outs: usize, parts: usize) -> Result<()> {
        if PLANT.swap(false, std::sync::atomic::Ordering::Relaxed) {
            use crate::device::{CudaDevice, Device};
            CudaDevice::stream_sync(s)?;
            let row = n * 3 / 4;
            let group = row / per * (outs + 1) + outs - 1;
            sums.write(((group * parts + 1) * per + row % per) * 64 * 4, &[0f32; 64])?;
        }
        Ok(())
    }

    /// What a mix wrote: h and inj of its rows.
    #[derive(PartialEq, Clone)]
    struct Out {
        mid: Vec<u16>,
        h: Vec<u16>,
        inj: Vec<f32>,
    }

    /// `glyd-engine mixcheck` (above): whether all of it held.
    pub fn run(a: &Args) -> Result<bool> {
        let dev = Dev::new(0)?;
        let list = |name: &str, default: &str| -> Result<Vec<usize>> {
            a.flag(name).unwrap_or(default).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (bits, ms, cycle) = (list("bits", "4,5,6,13")?, list("m", "1,4,8,16,32,48,64")?, a.num("mb", 512usize)? << 20);
        let most = ms.iter().copied().max().unwrap_or(1).max(64);
        let s = dev.stream;
        println!("{} (sm_{}{}, {} processors): the gated residuals' mix by parts beside the launches it replaces", dev.name, dev.cc.0, dev.cc.1, dev.sms);
        let (mut ok, mut tried) = (true, 0);
        for &(d, streams, rank) in SHAPES {
            let k = d * streams;
            let mix = MixParts::new(&dev, most, k, rank)?;
            for &b in &bits {
                let mut r = Rng(0x5EED_0000_0000_0011 + (b * 131 + k + rank) as u64);
                // (weights whose sums are of a few units, as a trained mix's are: gates neither shut nor open)
                let spread = [8.0, 16.0, 32.0, 8.0][[4, 5, 6, 13].iter().position(|&x| x == b).ok_or_else(|| Error(format!("--bits {b}")))?] / 2.0;
                let scale = |cols: usize| 1.5 / (cols as f32).sqrt() / spread;
                let bytes = 2 * k * rank * if b == 13 { 4 } else { b } / 8;
                let copies = if a.has("no-speed") { 1 } else { (cycle / bytes).clamp(1, 256) };
                let held: Vec<(Held, Held)> = (0..copies)
                    .map(|_| Ok((pack(b, rank, k, streams as f32 * scale(k), &mut r)?, pack(b, k, rank, 3.0 * scale(rank), &mut r)?)))
                    .collect::<Result<_>>()?;
                let wi: Vec<u16> = (0..streams * k).map(|_| bf16(r.f(-1.0, 1.0) * 4.0 / (k as f32).sqrt() * streams as f32)).collect();
                let xs: Vec<u16> = (0..most * k).map(|_| bf16((0..4).map(|_| r.f(-1.0, 1.0)).sum::<f32>())).collect();
                let (w, x) = (Buf::new(wi.len() * 2)?, Buf::new(xs.len() * 2)?);
                w.write(0, &wi)?;
                x.write(0, &xs)?;
                let lib = Lib::find()?;
                let mut room = 16;
                for n in 1..=most {
                    room = room.max(lib.linear_workspace(false, rank as i64, k as i64, n as i64)?).max(lib.linear_workspace(
                        false,
                        k as i64,
                        rank as i64,
                        n as i64,
                    )?);
                }
                let before = Before {
                    lib,
                    skinny: SkinnyKern::load(&dev)?,
                    kres: crate::dynamic::residual::KernRes::load(&dev)?,
                    kqx: crate::kern::qwen4x::KernQx::load(&dev)?,
                    gates: Buf::zeroed(most * k * 2)?,
                    ws: Buf::zeroed(room)?,
                    done: Buf::zeroed(1 << 20)?,
                };
                let (mid, h, inj) = (Buf::zeroed(most * rank * 2)?, Buf::zeroed(most * d * 2)?, Buf::zeroed(most * streams * 4)?);
                let mats = |i: usize, inject: bool| Mats { down: &held[i].0.pack, up: &held[i].1.pack, inject: if inject { w.ptr } else { 0 }, d, streams };
                let at = |row: usize| Rows { x: x.ptr + (row * k * 2) as u64, mid: mid.ptr, h: h.ptr, inj: inj.ptr };
                if !MixParts::takes(&mats(0, true)) {
                    println!("FAIL {d} x {streams}, rank {rank}, {b} bits: not taken");
                    ok = false;
                    continue;
                }
                // (rows no launch may write keep a value none writes)
                let clear = || -> Result<()> {
                    mid.write(0, &vec![0x7FC1u16; most * rank])?;
                    h.write(0, &vec![0x7FC1u16; most * d])?;
                    inj.write(0, &vec![7e7f32; most * streams])
                };
                let read = || -> Result<Out> {
                    dev.sync()?;
                    let mut o = Out { mid: vec![0; most * rank], h: vec![0; most * d], inj: vec![0.0; most * streams] };
                    mid.read(0, &mut o.mid)?;
                    h.read(0, &mut o.h)?;
                    inj.read(0, &mut o.inj)?;
                    Ok(o)
                };
                // SAFETY (all of these): live device buffers of the sizes the launches read and write.
                clear()?;
                unsafe { mix.run(s, &mats(0, true), at(0), 64)? };
                let all = read()?;
                clear()?;
                unsafe { before.run(s, &mats(0, true), at(0), 64)? };
                let old = read()?;
                // every form and number of rows, from the first row and from a later one: the bits of the row beside 63 others, and nothing written past the rows
                let (mut other, mut forms) = (0usize, 0usize);
                for n in [1usize, 3, 8, 9, 16, 17, 31, 32, 33, 48, 63, 64] {
                    for apart in [false, true] {
                        let from = (64 - n) / 2;
                        clear()?;
                        if a.flag("plant").is_some() && apart && n == 48 {
                            PLANT.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        unsafe { mix.by(apart, s, &mats(0, true), at(from), n)? };
                        let got = read()?;
                        let same = got.mid[..n * rank] == all.mid[from * rank..(from + n) * rank]
                            && got.h[..n * d] == all.h[from * d..(from + n) * d]
                            && got.inj[..n * streams].iter().zip(&all.inj[from * streams..]).all(|(p, q)| p.to_bits() == q.to_bits());
                        let past = got.mid[n * rank..].iter().chain(&got.h[n * d..]).any(|&v| v != 0x7FC1) || got.inj[n * streams..].iter().any(|&v| v != 7e7);
                        other += usize::from(!same || past);
                        forms += 1;
                    }
                }
                // (the last mix of a model: no inject matrix, no weights written)
                clear()?;
                unsafe { mix.run(s, &mats(0, false), at(0), 64)? };
                let last = read()?;
                other += usize::from(last.h != all.h || last.inj.iter().any(|&v| v != 7e7));
                // against the exact mix of the matrices as the library decodes them
                let hat = |p: &Pack| -> Result<Vec<u16>> {
                    let (rows, cols) = (p.rows as usize, p.cols as usize);
                    let (u, mut v) = (Buf::new(rows * cols * 2)?, vec![0u16; rows * cols]);
                    unsafe { before.lib.unpack(p, 0, p.rows, u.ptr, s)? };
                    dev.sync()?;
                    u.read(0, &mut v)?;
                    Ok(v)
                };
                let (dh, uh) = (hat(&held[0].0.pack)?, hat(&held[0].1.pack)?);
                // (of each way: the error's square, and its part along the exact values, which is where a kernel that leans to one side shows)
                let mut off = [[(0f64, 0f64); 2]; 3];
                let add = |e: &mut (f64, f64), got: f64, want: f64| *e = (e.0 + (got - want).powi(2), e.1 + (got - want) * want);
                let mut norm = [0f64; 3];
                for row in [0usize, 7, 8, 31, 40, 63] {
                    let xr: Vec<f64> = xs[row * k..(row + 1) * k].iter().map(|&v| of(v)).collect();
                    let sum = |m: &[u16], o: usize| -> f64 { m[o * k..(o + 1) * k].iter().zip(&xr).map(|(&p, &q)| of(p) * q).sum() };
                    let low: Vec<f64> = (0..rank).map(|o| sum(&dh, o) / streams as f64).map(|v| v * sigmoid(v)).collect();
                    for (o, &want) in low.iter().enumerate() {
                        [&all, &old].iter().zip(&mut off[0]).for_each(|(g, e)| add(e, of(g.mid[row * rank + o]), want));
                        norm[0] += want * want;
                    }
                    for o in 0..streams {
                        let want = 2.0 * sigmoid(sum(&wi, o) / streams as f64);
                        [&all, &old].iter().zip(&mut off[1]).for_each(|(g, e)| add(e, g.inj[row * streams + o] as f64, want));
                        norm[1] += want * want;
                    }
                    for v in 0..d {
                        let gate = |q: usize| sigmoid(uh[(q * d + v) * rank..(q * d + v + 1) * rank].iter().zip(&low).map(|(&p, &l)| of(p) * l).sum());
                        let want = (0..streams).map(|q| gate(q) * xr[q * d + v]).sum::<f64>() / streams as f64;
                        [&all, &old].iter().zip(&mut off[2]).for_each(|(g, e)| add(e, of(g.h[row * d + v]), want));
                        norm[2] += want * want;
                    }
                }
                let rel = |i: usize| off[i].map(|e| (e.0 / norm[i]).sqrt());
                let lean = |i: usize| off[i].map(|e| e.1 / norm[i]);
                // (no further off than the launches replaced, the inject weights' few values within twice)
                let near =
                    rel(0)[0] <= rel(0)[1] * 1.02 && rel(1)[0] <= rel(1)[1] * 2.0 + 1e-6 && rel(2)[0] <= rel(2)[1] * 1.02 && norm.iter().all(|n| *n > 0.0);
                tried += 1;
                ok &= other == 0 && near && forms > 0;
                println!(
                    "{} {d} x {streams}, rank {rank}, {b} bits: {other} of {} runs with other bits; off the exact mix, by parts and before: activation {:.2e} {:.2e}, weights {:.2e} {:.2e}, mix {:.2e} {:.2e}; of it along the exact values: activation {:+.1e} {:+.1e}, weights {:+.1e} {:+.1e}, mix {:+.1e} {:+.1e}",
                    if other == 0 && near { "ok  " } else { "FAIL" },
                    forms + 1,
                    rel(0)[0],
                    rel(0)[1],
                    rel(1)[0],
                    rel(1)[1],
                    rel(2)[0],
                    rel(2)[1],
                    lean(0)[0],
                    lean(0)[1],
                    lean(1)[0],
                    lean(1)[1],
                    lean(2)[0],
                    lean(2)[1]
                );
                if a.has("no-speed") {
                    continue;
                }
                let t = Timer::new()?;
                for &n in &ms {
                    let reps = (copies * 3).max(60);
                    let time = |one: &dyn Fn(usize) -> Result<()>| -> Result<f64> {
                        let mut best = f64::MAX;
                        for _ in 0..3 {
                            (0..4).try_for_each(|i| one(i % copies))?;
                            dev.sync()?;
                            t.start(s)?;
                            (0..reps).try_for_each(|i| one(i % copies))?;
                            best = best.min(t.stop(s)? as f64 * 1e3 / reps as f64);
                        }
                        Ok(best)
                    };
                    let whole = time(&|i| unsafe { before.run(s, &mats(i, true), at(0), n) })?;
                    let split = |one: &dyn Fn(usize) -> Result<()>| -> Result<String> {
                        crate::dev::kprof_start();
                        (0..reps).try_for_each(|i| one(i % copies))?;
                        Ok(crate::dev::kprof_stop().iter().map(|(k, c, us)| format!("{k} {:.1}", us / *c as f64)).collect::<Vec<_>>().join(", "))
                    };
                    println!("  {n:>3} rows: before {whole:6.1} us ({})", split(&|i| unsafe { before.run(s, &mats(i, true), at(0), n) })?);
                    for apart in [false, true] {
                        let us = time(&|i| unsafe { mix.by(apart, s, &mats(i, true), at(0), n) })?;
                        println!(
                            "      {}by parts, added {}: {us:6.1} us ({})",
                            if apart == (n > LAST) { "*" } else { " " },
                            if apart { "apart  " } else { "by last" },
                            split(&|i| unsafe { mix.by(apart, s, &mats(i, true), at(0), n) })?
                        );
                    }
                }
            }
        }
        println!("{}: {tried} shapes and layouts", if ok && tried > 0 { "MIX PASS" } else { "MIX FAIL" });
        Ok(ok && tried > 0)
    }
}
