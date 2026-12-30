//! The gated residuals' mix (`Residual::GatedStreams`) with its low-rank products cut over the GPU's processors (kernels/mix_parts.cu): the down product with the activation and the inject product in one launch, a part of
//! the columns a block, and the up product with the mix in another. Where the products of whole rows of blocks (src/skinny.rs, the library's) leave most processors without work on matrices this short, these give each a piece.
//!
//! A row's bits are its own at any number of rows (the parts are cut by the matrix's shape, a row is a column of its own of the tensor cores' tile), and not those of the launches they replace, which add the columns up in
//! another order: `--exact-replies` keeps those. `most_rows` says on which GPU classes and up to how many rows a mix runs so; the passes of more rows are mix_parts/many.rs's.
//!
//! `glyd-engine mixcheck [--bits 4,5,6,13] [--m 1,4,...,2048] [--mb N (512)] [--shapes 2048x4x256,...] [--no-speed] [--plant part|block|plain]` (a development build's; no model needed): on random matrices of
//! several shapes every sum against the exact one beside the launches they replace, a row's bits beside others and however its parts are added, and the time of both; then the same of passes of more rows
//! (mix_parts/check/many.rs; times for the rows of --m above 64), and on a whole Hopper GPU of a mix whose matrices are in plain bf16 (mix_parts/plain.rs, its check beside that one's). `--plant part`: one part of one row's sums is lost in one of the runs, which it has to see; `--plant block`: a block's part of the inject product in one
//! of the runs of many rows; `--plant plain`: an eighth of the columns of one output in one of the runs by plain matrices.

use crate::dev::{Buf, Dev};
use crate::ffi::{err, Pack, Result, Stream, Words};
use crate::launch;

pub(crate) mod many;
pub(crate) mod plain;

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

/// The most rows by parts on any class: a block's most rows on one read of its weights. With more of them the launches these replace were the faster ones for the largest matrices; what passes of more rows have is `many`'s.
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

/// A class's rows (`rows_of`), or those of a GPU that takes its choices by its chip (`fold::by_chip`): there a whole model's texts, read a token a step with the mix by parts and without it, lay no further from the
/// release's own next words.
pub(crate) fn rows_with(class: usize, by_chip: bool) -> usize {
    if by_chip {
        ROWS_MOST
    } else {
        class
    }
}

/// `rows_of` this GPU. A development build's GLYD_ENGINE_MIX_PARTS=1 has them run so on any, 0 on none: for checks of a class, and for the time and the replies before and after.
pub(crate) fn most_rows(dev: &Dev) -> usize {
    match crate::tune!("GLYD_ENGINE_MIX_PARTS").as_deref() {
        Some("0") => 0,
        Some(_) => ROWS_MOST,
        None => rows_with(rows_of(crate::fold::gpu_code(dev.cc_pair(), &dev.name), dev.sms.into()), crate::fold::by_chip().unwrap_or(false)),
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
    many: many::Many,
    /// The mixes whose matrices are held in plain bf16 as well, where an engine has them so (`plain::wanted`): they run by those, at any number of rows.
    plain: Option<plain::Plain>,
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
            many: many::Many::load(dev)?,
            plain: if plain::wanted() && plain::here(dev) { Some(plain::Plain::load(dev)?) } else { None },
            parts: Buf::new(parts.max(4))?,
            done: Buf::zeroed(done.max(4))?,
            processors: dev.sms as usize,
            most: n,
        })
    }

    /// The mix `m` made ready in plain bf16, where this engine has its mixes so and those kernels take it (`own`: `plain::Plain::hold`).
    pub(crate) fn hold(&mut self, s: Stream, m: &Mats, own: Option<[&[u16]; 2]>) -> Result<()> {
        self.plain.as_mut().map_or(Ok(()), |p| p.hold(s, m, own))
    }

    /// The kernels that run `m` by its matrices in plain bf16, where `hold` made them.
    pub(crate) fn plain(&self, m: &Mats) -> Option<&plain::Plain> {
        self.plain.as_ref().filter(|p| p.has(m))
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
        self.down(apart, s, m, rows, n, (&self.parts, &self.done))?;
        self.up(s, m, rows, n)
    }

    /// The down product, its activation and the inject product; `apart`: the parts added in a launch of their own (the same bits). `sums`, `done`: the parts' sums and the blocks' counts (`room`).
    unsafe fn down(&self, apart: bool, s: Stream, m: &Mats, w: Rows, n: usize, (sums, done): (&Buf, &Buf)) -> Result<()> {
        let (Some((l, base)), Words::Tiered { blocks, .. }) = (layout(m.down), m.down.words) else {
            return err("a mix by parts of a layout its kernels do not read");
        };
        let (k, r) = (m.streams * m.d, m.down.rows as usize);
        let need = room(n, k, r);
        if w.x % 16 != 0 || need.0 > sums.bytes || need.1 > done.bytes {
            return err(format!("a mix by parts of {n} rows of {k}: more than it has room for, or rows off 16 bytes"));
        }
        let (parts, groups) = (k.div_ceil(PART), r / 64 + usize::from(m.inject != 0));
        let per = a_block(n, parts * groups, self.processors);
        let grid = [parts as u32, groups as u32, n.div_ceil(per) as u32];
        launch!(
            self.down[l], grid, [320, 1, 1], s;
            m.down.data, blocks, m.inject, w.x, w.mid, w.inj, sums.ptr, done.ptr, k as i32, r as i32, m.streams as i32, n as i32, base, apart as i32, 0i32, per as i32
        )?;
        if !apart {
            return Ok(());
        }
        #[cfg(feature = "dev")]
        check::plant(sums, s, (n, per), r / 64, parts)?;
        let inj = if m.inject != 0 { w.inj } else { 0 };
        launch!(self.sums, [n as u32, groups.div_ceil(4) as u32, 1], [256, 1, 1], s; sums.ptr, w.mid, inj, parts as i32, r as i32, m.streams as i32, per as i32)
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
    use crate::dense_hopper::DenseHopper;
    use crate::dev::Timer;
    use crate::ffi::{Error, Lib};
    use crate::gpu_ops::GpuOps;
    use crate::skinny::SkinnyKern;

    mod many;
    mod plain;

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
        &[(2560, 4, 320), (2048, 4, 256), (4096, 4, 512), (1536, 4, 192), (1024, 4, 128), (512, 4, 64), (2560, 2, 320), (2560, 3, 256), (2560, 1, 320)];

    /// The launches the mix by parts replaces, as the engine picks them for rows that decode, and for a pass of many.
    struct Before {
        lib: Lib,
        skinny: SkinnyKern,
        many: Option<DenseHopper>,
        kres: crate::dynamic::residual::KernRes,
        kqx: crate::kern::qwen4x::KernQx,
        gates: Buf,
        ws: Buf,
        done: Buf,
    }

    impl Before {
        /// With room for the passes of each count of `rows`, of mixes of `k` columns and rank `rank`.
        fn new(dev: &Dev, k: usize, rank: usize, rows: impl Iterator<Item = usize>, held: &[(Held, Held)]) -> Result<Before> {
            let (lib, mut many) = (Lib::find()?, DenseHopper::load(dev)?);
            if let Some(m) = &mut many {
                m.read_scales(dev.stream, held.iter().flat_map(|h| [((), &h.0.pack), ((), &h.1.pack)]), std::iter::empty())?;
            }
            let (mut bytes, mut most) = (many.as_ref().map_or(16, DenseHopper::room), 1);
            for n in rows {
                most = most.max(n);
                bytes = bytes.max(room(n, k, rank).0);
                for (o, i) in [(rank, k), (k, rank)] {
                    bytes = bytes.max(lib.linear_workspace(false, o as i64, i as i64, n as i64)?);
                }
            }
            Ok(Before {
                lib,
                skinny: SkinnyKern::load(dev)?,
                many,
                kres: crate::dynamic::residual::KernRes::load(dev)?,
                kqx: crate::kern::qwen4x::KernQx::load(dev)?,
                gates: Buf::zeroed(most * k * 2)?,
                ws: Buf::zeroed(bytes)?,
                done: Buf::zeroed(1 << 20)?,
            })
        }

        unsafe fn lin(&self, s: Stream, w: &Pack, x: u64, n: usize, y: u64) -> Result<()> {
            if let Some(k) = self.many.as_ref().filter(|k| k.takes_step(w, n)) {
                return k.run_step(s, w, x, y, n, &self.ws, &self.done);
            }
            if let Some(k) = self.many.as_ref().filter(|k| k.takes(w, n)) {
                return k.run(s, w, x, y, n, &self.ws, &self.done);
            }
            let few = self.skinny.chosen(w, w.rows as usize, false);
            if few && self.skinny.tiled(w, w.rows as usize, n) {
                return self.skinny.tile(s, w, x, (y, false), n);
            }
            if few && n <= self.skinny.most() && !self.skinny.lags(w.rows as usize, w.cols as usize, n) {
                return self.skinny.gemv(s, w, x, y, n);
            }
            self.lib.linear(w, x, n as i64, y, self.ws.ptr, self.ws.bytes, self.done.ptr, s)
        }

        unsafe fn down(&self, s: Stream, m: &Mats, w: Rows, n: usize) -> Result<()> {
            self.lin(s, m.down, w.x, n, w.mid)?;
            self.kqx.silu4(s, w.mid, n * m.down.rows as usize, m.streams)
        }

        unsafe fn run(&self, s: Stream, m: &Mats, w: Rows, n: usize) -> Result<()> {
            self.down(s, m, w, n)?;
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

    /// A value no launch writes, in the rows it may not: of mid and h, and of inj.
    const NONE: (u16, f32) = (0x7FC1, 7e7);

    /// Where the mixes of up to `most` rows write, with the widths of a row's mid, h and inj.
    struct Outs {
        bufs: [Buf; 3],
        most: usize,
        wide: [usize; 3],
    }

    impl Outs {
        fn new(most: usize, (d, streams, rank): (usize, usize, usize)) -> Result<Outs> {
            Ok(Outs { bufs: [Buf::zeroed(most * rank * 2)?, Buf::zeroed(most * d * 2)?, Buf::zeroed(most * streams * 4)?], most, wide: [rank, d, streams] })
        }

        /// The rows of the launches that read their streams at `x`.
        fn rows(&self, x: u64) -> Rows {
            Rows { x, mid: self.bufs[0].ptr, h: self.bufs[1].ptr, inj: self.bufs[2].ptr }
        }

        fn clear(&self) -> Result<()> {
            self.bufs[0].write(0, &vec![NONE.0; self.most * self.wide[0]])?;
            self.bufs[1].write(0, &vec![NONE.0; self.most * self.wide[1]])?;
            self.bufs[2].write(0, &vec![NONE.1; self.most * self.wide[2]])
        }

        fn read(&self, dev: &Dev) -> Result<Out> {
            dev.sync()?;
            let [mid, h, inj] = self.wide.map(|w| self.most * w);
            let mut o = Out { mid: vec![0; mid], h: vec![0; h], inj: vec![0.0; inj] };
            self.bufs[0].read(0, &mut o.mid)?;
            self.bufs[1].read(0, &mut o.h)?;
            self.bufs[2].read(0, &mut o.inj)?;
            Ok(o)
        }

        /// Whether the `n` rows of `got` have the bits of those of `all` from row `from` on, and nothing was written past them.
        fn same(&self, got: &Out, all: &Out, from: usize, n: usize) -> bool {
            let [rank, d, streams] = self.wide;
            got.mid[..n * rank] == all.mid[from * rank..(from + n) * rank]
                && got.h[..n * d] == all.h[from * d..(from + n) * d]
                && got.inj[..n * streams].iter().zip(&all.inj[from * streams..]).all(|(p, q)| p.to_bits() == q.to_bits())
                && got.mid[n * rank..].iter().chain(&got.h[n * d..]).all(|&v| v == NONE.0)
                && got.inj[n * streams..].iter().all(|&v| v == NONE.1)
        }
    }

    /// The time of launches over `copies` matrices in turn, `reps` of them a reading.
    struct Clock<'a> {
        dev: &'a Dev,
        timer: Timer,
        copies: usize,
        reps: usize,
    }

    impl Clock<'_> {
        /// Microseconds of one, the best of three readings.
        fn time(&self, one: &dyn Fn(usize) -> Result<()>) -> Result<f64> {
            let (s, mut best) = (self.dev.stream, f64::MAX);
            for _ in 0..3 {
                (0..4).try_for_each(|i| one(i % self.copies))?;
                self.dev.sync()?;
                self.timer.start(s)?;
                (0..self.reps).try_for_each(|i| one(i % self.copies))?;
                best = best.min(self.timer.stop(s)? as f64 * 1e3 / self.reps as f64);
            }
            Ok(best)
        }

        /// The same by kernel.
        fn split(&self, one: &dyn Fn(usize) -> Result<()>) -> Result<String> {
            crate::dev::kprof_start();
            (0..self.reps).try_for_each(|i| one(i % self.copies))?;
            Ok(crate::dev::kprof_stop().iter().map(|(k, c, us)| format!("{k} {:.1}", us / *c as f64)).collect::<Vec<_>>().join(", "))
        }
    }

    /// How far each of `N` ways is off the exact mix, over the rows it was told: the error's square, and its part along the exact values, which is where a kernel that leans to one side shows; of the activation, the
    /// block's weights and the mix.
    struct Off<const N: usize> {
        of: [[(f64, f64); N]; 3],
        norm: [f64; 3],
    }

    impl<const N: usize> Off<N> {
        fn new() -> Off<N> {
            Off { of: [[(0.0, 0.0); N]; 3], norm: [0.0; 3] }
        }

        fn add(&mut self, part: usize, want: f64, got: [f64; N]) {
            self.norm[part] += want * want;
            for (e, g) in self.of[part].iter_mut().zip(got) {
                *e = (e.0 + (g - want).powi(2), e.1 + (g - want) * want);
            }
        }

        /// The row `row` of each way's output against the exact mix of the streams `xr` by the matrices as decoded (down, up) and the inject matrix.
        fn row(&mut self, (d, streams, rank): (usize, usize, usize), [down, up, inject]: [&[u16]; 3], xr: &[u16], row: usize, ways: [&Out; N]) {
            let k = d * streams;
            let xr: Vec<f64> = xr.iter().map(|&v| of(v)).collect();
            let sum = |m: &[u16], o: usize| -> f64 { m[o * k..(o + 1) * k].iter().zip(&xr).map(|(&p, &q)| of(p) * q).sum() };
            let low: Vec<f64> = (0..rank).map(|o| sum(down, o) / streams as f64).map(|v| v * sigmoid(v)).collect();
            for (o, &want) in low.iter().enumerate() {
                self.add(0, want, ways.map(|g| of(g.mid[row * rank + o])));
            }
            for o in 0..streams {
                let want = 2.0 * sigmoid(sum(inject, o) / streams as f64);
                self.add(1, want, ways.map(|g| g.inj[row * streams + o] as f64));
            }
            for v in 0..d {
                let gate = |q: usize| sigmoid(up[(q * d + v) * rank..(q * d + v + 1) * rank].iter().zip(&low).map(|(&p, &l)| of(p) * l).sum());
                let want = (0..streams).map(|q| gate(q) * xr[q * d + v]).sum::<f64>() / streams as f64;
                self.add(2, want, ways.map(|g| of(g.h[row * d + v])));
            }
        }

        fn rel(&self, part: usize) -> [f64; N] {
            self.of[part].map(|e| (e.0 / self.norm[part]).sqrt())
        }

        fn lean(&self, part: usize) -> [f64; N] {
            self.of[part].map(|e| e.1 / self.norm[part])
        }

        /// Whether way `i` is no further off than the last, the launches replaced; the weights' few values within twice.
        fn near(&self, i: usize) -> bool {
            let no_more = |part: usize, times: f64, least: f64| self.rel(part)[i] <= self.rel(part)[N - 1] * times + least;
            no_more(0, 1.02, 0.0) && no_more(1, 2.0, 1e-6) && no_more(2, 1.02, 0.0) && self.norm.iter().all(|n| *n > 0.0)
        }
    }

    /// `glyd-engine mixcheck` (above): whether all of it held.
    pub fn run(a: &Args) -> Result<bool> {
        let dev = Dev::new(0)?;
        let list = |name: &str, default: &str| -> Result<Vec<usize>> {
            a.flag(name).unwrap_or(default).split(',').map(|x| x.trim().parse().map_err(|_| Error(format!("--{name} {x}: not a number")))).collect()
        };
        let (bits, ms, cycle) = (list("bits", "4,5,6,13")?, list("m", "1,4,8,16,32,48,64,65,96,128,192,256,512,1024,2048")?, a.num("mb", 512usize)? << 20);
        let (ms, longer): (Vec<usize>, Vec<usize>) = ms.into_iter().partition(|&n| n <= ROWS_MOST);
        let planted = |what: &str| a.flag("plant") == Some(what);
        if a.flag("plant").is_some() && !planted("part") && !planted("block") && !planted("plain") {
            return err("--plant part, block or plain");
        }
        let most = ROWS_MOST;
        let s = dev.stream;
        println!("{} (sm_{}{}, {} processors): the gated residuals' mix by parts beside the launches it replaces", dev.name, dev.cc.0, dev.cc.1, dev.sms);
        let (mut ok, mut tried) = (true, 0);
        let named =
            |&(d, streams, rank): &(usize, usize, usize)| a.flag("shapes").is_none_or(|l| l.split(',').any(|w| w.trim() == format!("{d}x{streams}x{rank}")));
        for &(d, streams, rank) in SHAPES.iter().filter(|s| named(s)) {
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
                let before = Before::new(&dev, k, rank, 1..=most, &held)?;
                let outs = Outs::new(most, (d, streams, rank))?;
                let mats = |i: usize, inject: bool| Mats { down: &held[i].0.pack, up: &held[i].1.pack, inject: if inject { w.ptr } else { 0 }, d, streams };
                let at = |row: usize| outs.rows(x.ptr + (row * k * 2) as u64);
                if !MixParts::takes(&mats(0, true)) {
                    println!("FAIL {d} x {streams}, rank {rank}, {b} bits: not taken");
                    ok = false;
                    continue;
                }
                // SAFETY (all of these): live device buffers of the sizes the launches read and write.
                outs.clear()?;
                unsafe { mix.run(s, &mats(0, true), at(0), 64)? };
                let all = outs.read(&dev)?;
                outs.clear()?;
                unsafe { before.run(s, &mats(0, true), at(0), 64)? };
                let old = outs.read(&dev)?;
                // every form and number of rows, from the first row and from a later one: the bits of the row beside 63 others, and nothing written past the rows
                let (mut other, mut forms) = (0usize, 0usize);
                for n in [1usize, 3, 8, 9, 16, 17, 31, 32, 33, 48, 63, 64] {
                    for apart in [false, true] {
                        let from = (64 - n) / 2;
                        outs.clear()?;
                        if planted("part") && apart && n == 48 {
                            PLANT.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        unsafe { mix.by(apart, s, &mats(0, true), at(from), n)? };
                        other += usize::from(!outs.same(&outs.read(&dev)?, &all, from, n));
                        forms += 1;
                    }
                }
                // (the last mix of a model: no inject matrix, no weights written)
                outs.clear()?;
                unsafe { mix.run(s, &mats(0, false), at(0), 64)? };
                let last = outs.read(&dev)?;
                other += usize::from(last.h != all.h || last.inj.iter().any(|&v| v != NONE.1));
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
                let hats = [&dh[..], &uh[..], &wi[..]];
                let mut off = Off::<2>::new();
                for row in [0usize, 7, 8, 31, 40, 63] {
                    off.row((d, streams, rank), hats, &xs[row * k..(row + 1) * k], row, [&all, &old]);
                }
                let (near, rel, lean) = (off.near(0), |i: usize| off.rel(i), |i: usize| off.lean(i));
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
                let clock = if a.has("no-speed") { None } else { Some(Clock { dev: &dev, timer: Timer::new()?, copies, reps: (copies * 3).max(60) }) };
                if let Some(c) = &clock {
                    for &n in &ms {
                        let whole = |i: usize| unsafe { before.run(s, &mats(i, true), at(0), n) };
                        println!("  {n:>3} rows: before {:6.1} us ({})", c.time(&whole)?, c.split(&whole)?);
                        for apart in [false, true] {
                            let by = |i: usize| unsafe { mix.by(apart, s, &mats(i, true), at(0), n) };
                            println!(
                                "      {}by parts, added {}: {:6.1} us ({})",
                                if apart == (n > LAST) { "*" } else { " " },
                                if apart { "apart  " } else { "by last" },
                                c.time(&by)?,
                                c.split(&by)?
                            );
                        }
                    }
                }
                let case = many::Case { mix: &mix, held: &held, inject: (&w, &wi), hats, shape: (d, streams, rank), bits: b };
                ok &= many::check(&dev, &case, &longer, planted("block"), clock.as_ref())?;
                ok &= plain::check(&dev, &case, &[&ms[..], &longer].concat(), planted("plain"), clock.as_ref())?;
            }
        }
        println!("{}: {tried} shapes and layouts", if ok && tried > 0 { "MIX PASS" } else { "MIX FAIL" });
        Ok(ok && tried > 0)
    }
}
