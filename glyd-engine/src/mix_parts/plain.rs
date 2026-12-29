//! The mix of four streams on whole Hopper GPUs with its matrices in plain bf16 (kernels/mix_plain.cu), after vLLM's kernels for the same residual: the down product, its activation and the inject product in one launch, the up
//! product with its gates and the mean in another, for a step's rows and for a prompt's.
//!
//! The matrices of a mix are the smallest of a layer and its launches the most of a step: read as the pack's codes they are cut where a layout has its blocks, and what a block saves in memory it spends in turning codes into
//! weights. In bf16 they are cut where the rows want it. A model's take little room beside its other weights (`bytes`), and a plan counts it (`StepRoom::mix_bytes`). The values are the checkpoint's own where it holds these
//! matrices in 16 bits, as a release does and every save of `glyd pack` (`hold`): no codes stand between them and the rows, whatever the level of the matrices beside them. Of a save that packed them they are those its codes
//! stand for. `--exact-replies` keeps the launches whose sums it was held to, and with them the packed matrices.

use super::*;
use crate::dev::KernelArgs;
use crate::device::{CudaDevice, Device};

/// The streams of a mix these kernels take.
pub(crate) const STREAMS: usize = 4;

/// The most rows whose first product a block an output makes where a development build asks for that (`first_few`), as vLLM has it; more go to the tiles (`FORMS`).
const FEW: usize = 4;

/// The most rows whose first product is not the tiles': none, since the two kernels add in another order, and a row would have other bits in a step of 4 rows than with the guesses beside it. GLYD_ENGINE_MIX_FEW=1 (a
/// development build's): `FEW`, to time and to read the one beside the other.
fn first_few() -> usize {
    if crate::tune!("GLYD_ENGINE_MIX_FEW").as_deref() == Some("1") {
        FEW
    } else {
        0
    }
}

/// The most rows of the up product in blocks of 16 values, a warp a stream; more go to a block a processor.
const GATE_FEW: usize = 64;

/// The rows a block of those takes at the most, and the values of a stream of either kind of block.
const GATE_ROWS: usize = 32;
const FEW_VALUES: usize = 16;

/// A tile of the first product: the 64 rows and outputs a cluster of `CLUSTER` blocks multiplies, a block's threads and its shared memory (kernels/mix_plain.cu, `MIX_LOW`).
struct Form {
    rows: usize,
    outs: usize,
    threads: u32,
    shared: u32,
}
const FORMS: [Form; 5] = [
    Form { rows: 64, outs: 48, threads: 160, shared: 87136 },
    Form { rows: 128, outs: 48, threads: 288, shared: 91200 },
    Form { rows: 128, outs: 88, threads: 288, shared: 111680 },
    Form { rows: 128, outs: 112, threads: 288, shared: 93232 },
    Form { rows: 128, outs: 136, threads: 288, shared: 102448 },
];
const CLUSTER: usize = 8;

/// The shared memory of a block of the up product's many rows (there, `Gate`).
const GATE_SHARED: u32 = 230560;
const GATE_THREADS: u32 = 288;

impl Form {
    fn blocks(&self, n: usize, outs: usize) -> usize {
        n.div_ceil(self.rows) * outs.div_ceil(self.outs) * CLUSTER
    }
}

/// The form for `n` rows by `outs` outputs: the smallest tile whose blocks each have a processor, and past the last the one that has the fewest blocks.
fn form(n: usize, outs: usize, processors: usize) -> usize {
    let blocks = |i: &usize| FORMS[*i].blocks(n, outs);
    (0..FORMS.len()).find(|i| blocks(i) <= processors).unwrap_or_else(|| (0..FORMS.len()).min_by_key(blocks).unwrap_or(0))
}

/// Which kinds of launches a mix of `n` rows has, each with bits of its own: whether the first is the one of a few rows, and whether the second is. For the test that holds a step's first rows to one kernel each
/// (`dynamic::choice`).
#[cfg(test)]
pub(crate) fn of_a_step(n: usize) -> (bool, bool) {
    (n <= first_few(), n <= GATE_FEW)
}

/// The rows' tiles of the up product of `n` rows, `GATE_FEW` at most, and the eights of rows a block of them has.
fn gate_tiles(n: usize) -> (usize, usize) {
    let tiles = n.div_ceil(GATE_ROWS);
    (tiles, n.div_ceil(8 * tiles))
}

/// Whether a GPU of the code `code` (`fold::gpu_code`) with `sms` processors has its mixes so: a whole Hopper GPU, which alone has the tensor cores' instruction of these tiles.
pub(crate) fn plain_on(code: i64, sms: i64) -> bool {
    crate::fold::whole_hopper(code, sms)
}

/// `plain_on` this GPU.
pub(crate) fn here(dev: &Dev) -> bool {
    plain_on(crate::fold::gpu_code(dev.cc_pair(), &dev.name), dev.sms.into())
}

/// Whether an engine on such a GPU has them. GLYD_ENGINE_MIX_PLAIN=0 (a development build's): the mixes read the packed matrices, as before them, and none is held twice.
pub(crate) fn wanted() -> bool {
    crate::tune!("GLYD_ENGINE_MIX_PLAIN").as_deref() != Some("0")
}

/// Whether an engine on this GPU gives them the checkpoint's own values. GLYD_ENGINE_MIX_PLAIN=codes (a development build's): those of the packed matrices, to read the words of the one beside the other's.
pub(crate) fn own_values(dev: &Dev) -> bool {
    wanted() && here(dev) && crate::tune!("GLYD_ENGINE_MIX_PLAIN").as_deref() != Some("codes")
}

/// Whether these kernels take a mix of `streams` streams of `d` values at rank `rank`.
pub(crate) fn takes(d: usize, streams: usize, rank: usize) -> bool {
    // (a cluster's blocks have equal shares of the columns, in stages of 64; the few rows' blocks have registers for as many columns, and either gate kernel for as wide a rank)
    streams == STREAMS && d % 128 == 0 && (1..=2560).contains(&d) && rank % 64 == 0 && (1..=320).contains(&rank)
}

/// The bytes of a mix's matrices in bf16: the down product's with the inject product's behind it (`inject`; none of a model's last mix), and the up product's.
pub(crate) fn bytes(d: usize, rank: usize, inject: bool) -> usize {
    let k = STREAMS * d;
    ((rank + if inject { STREAMS } else { 0 }) * k + k * rank) * 2
}

/// A mix's matrices on the device.
struct Held {
    low: Buf,
    up: Buf,
}

/// The kernels, and the matrices of the mixes `hold` was told of, by where their packed down matrix lies.
pub(crate) struct Plain {
    low_few: crate::kt::mix_low_few,
    /// The most rows that take it (`first_few`).
    few: usize,
    low: [By<crate::kt::mix_low_64x48>; 5],
    gate_few: [By<crate::kt::mix_gate_few1>; 4],
    gate_tile: crate::kt::mix_gate_tile,
    held: std::collections::HashMap<u64, Held>,
    processors: usize,
}

impl Plain {
    pub(super) fn load(dev: &Dev) -> Result<Plain> {
        let low = [
            dev.by_args::<crate::kt::mix_low_64x48>()?,
            dev.by_args::<crate::kt::mix_low_128x48>()?,
            dev.by_args::<crate::kt::mix_low_128x88>()?,
            dev.by_args::<crate::kt::mix_low_128x112>()?,
            dev.by_args::<crate::kt::mix_low_128x136>()?,
        ];
        let gate_few = [
            dev.by_args::<crate::kt::mix_gate_few1>()?,
            dev.by_args::<crate::kt::mix_gate_few2>()?,
            dev.by_args::<crate::kt::mix_gate_few3>()?,
            dev.by_args::<crate::kt::mix_gate_few4>()?,
        ];
        let gate_tile: crate::kt::mix_gate_tile = dev.typed()?;
        // (the machine code of another class has nothing in these kernels, and may not be given a block's most shared memory)
        if here(dev) {
            for (k, f) in low.iter().zip(&FORMS) {
                k.allow_smem(f.shared)?;
            }
            gate_tile.allow_smem(GATE_SHARED)?;
        }
        Ok(Plain { low_few: dev.typed()?, few: first_few(), low, gate_few, gate_tile, held: Default::default(), processors: dev.sms as usize })
    }

    /// Whether the mix `m` is one of those `hold` was told of.
    pub(crate) fn has(&self, m: &Mats) -> bool {
        self.held.contains_key(&m.down.data)
    }

    /// The matrices of `m` made in bf16, where these kernels take it: of the checkpoint's own values where the caller has them (`own`: the down product's and the up product's), else of what the packed codes stand for.
    pub(crate) fn hold(&mut self, s: Stream, m: &Mats, own: Option<[&[u16]; 2]>) -> Result<()> {
        let (k, rank) = (m.streams * m.d, m.down.rows as usize);
        if !takes(m.d, m.streams, rank) || (m.down.cols, m.up.rows, m.up.cols) != (k as i64, k as i64, rank as i64) || self.has(m) {
            return Ok(());
        }
        let row = k * 2;
        let (low, up) = (Buf::new((rank + if m.inject != 0 { STREAMS } else { 0 }) * row)?, Buf::new(k * rank * 2)?);
        for (i, (w, to)) in [(m.down, &low), (m.up, &up)].into_iter().enumerate() {
            match own.map(|x| x[i]) {
                Some(v) if v.len() == k * rank => to.write(0, v)?,
                Some(v) => return err(format!("a mix's matrix of {k} by {rank}, given {} values", v.len())),
                // SAFETY: a live pack of that size, and a buffer for all its rows.
                None => unsafe { crate::fold::unpack(crate::fold::unpacker(w)?, w, 0, w.rows, to.ptr, s)? },
            }
        }
        // SAFETY: the inject matrix is [streams, k] in bf16, its rows' place behind the down product's.
        unsafe {
            if m.inject != 0 {
                crate::dev::copy_d2d_async(low.ptr + (rank * row) as u64, m.inject, STREAMS * row, s)?;
            }
        }
        self.held.insert(m.down.data, Held { low, up });
        Ok(())
    }

    /// The mix of `n` rows by the matrices held for `m`: what `MixParts::run` writes.
    ///
    /// # Safety
    /// As `MixParts::run`.
    pub(crate) unsafe fn run(&self, s: Stream, m: &Mats, w: Rows, n: usize) -> Result<()> {
        let Some(held) = self.held.get(&m.down.data) else { return err("a mix whose matrices are not there in bf16") };
        let (k, rank) = (m.streams * m.d, m.down.rows as usize);
        if (w.x | w.mid | w.h) % 16 != 0 {
            return err("a mix by plain matrices: its rows off 16 bytes");
        }
        #[cfg(feature = "dev")]
        RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let (outs, inj) = if m.inject != 0 { (rank + STREAMS, w.inj) } else { (rank, 0) };
        let (kc, r, rows, d) = (k as i32, rank as i32, n as i32, m.d as i32);
        let map = |at: u64, rows: usize, cols: usize, tile: usize| CudaDevice::tensor_map(at, (cols as u64, rows as u64, cols as u64 * 2), (64, tile as u32));
        if n <= self.few {
            launch!(self.low_few, [outs as u32, 1, 1], [128, 1, 1], smem 0, early true, s; held.low.ptr, w.x, w.mid, inj, kc, r, rows)?;
        } else {
            let i = form(n, outs, self.processors);
            let f = &FORMS[i];
            let mut args = (map(w.x, n, k, 64)?, map(held.low.ptr, outs, k, f.outs)?, w.mid, inj, kc, r, rows);
            crate::dev::kernel_for(&self.low[i], &args).launch_clusters(
                f.blocks(n, outs) as u32,
                f.threads,
                f.shared,
                CLUSTER as u32,
                s,
                &mut KernelArgs::ptrs(&mut args),
            )?;
        }
        if n <= GATE_FEW {
            let (tiles, eights) = gate_tiles(n);
            let grid = [(m.d / FEW_VALUES) as u32, tiles as u32, 1];
            return launch!(self.gate_few[eights - 1], grid, [128, 1, 1], smem 0, early true, s; held.up.ptr, w.mid, w.x, w.h, d, r, rows);
        }
        let blocks = (n.div_ceil(64) * (m.d / VALUES)).min(self.processors);
        let (rows_of, weights) = (map(w.mid, n, rank, 64)?, map(held.up.ptr, k, rank, VALUES)?);
        launch!(self.gate_tile, [blocks as u32, 1, 1], [GATE_THREADS, 1, 1], smem GATE_SHARED, s; rows_of, weights, w.x, w.h, d, r, rows)
    }

    /// The first product of up to `FEW` rows by a block an output from here on, or by the tiles as at any other number: for a check that reads and times both.
    #[cfg(feature = "dev")]
    pub(super) fn few_by_outputs(&mut self, on: bool) {
        self.few = if on { FEW } else { 0 };
    }

    /// An eighth of the columns of the output `out` of the down matrix held for `m` zeroed: what is lost with one block's part of a cluster (`mixcheck --plant plain`).
    #[cfg(feature = "dev")]
    pub(super) fn lose(&self, m: &Mats, out: usize) -> Result<()> {
        let k = m.streams * m.d;
        match self.held.get(&m.down.data) {
            Some(h) => h.low.write((out * k + 3 * k / 8) * 2, &vec![0u16; k / 8]),
            None => err("no matrices to lose a part of"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step's rows have small tiles, a prompt's wide ones, and no number of rows more blocks than two a processor of the smallest GPU that has them.
    #[test]
    fn a_tile_grows_with_the_rows() {
        // (four streams of 2,048 at rank 256 with the inject product, on an H100 of 114 processors and of 132)
        let of = |n: usize| form(n, 260, 114);
        assert!((1..=16).all(|n| of(n) == of(16)), "a row's sums are cut alike in every step of a few rows");
        assert_eq!([5, 32, 64, 65, 128, 129, 256, 257, 512, 513, 1000].map(of), [0, 0, 0, 0, 0, 1, 1, 2, 2, 4, 4]);
        assert_eq!([64, 128, 192, 1000, 1024].map(|n| form(n, 260, 132)), [0, 0, 1, 4, 4]);
        // (of 2,560 at rank 320)
        assert_eq!([64, 128, 256, 1000].map(|n| form(n, 324, 114)), [0, 0, 1, 3]);
        for (n, outs) in (5..=2048).flat_map(|n| [68, 260, 320, 324].map(|outs| (n, outs))) {
            let f = &FORMS[form(n, outs, 114)];
            assert!(f.blocks(n, outs) <= 114 || f.rows == 128, "{n} rows by {outs}");
        }
        assert!(FORMS[form(1000, 260, 114)].blocks(1000, 260) <= 2 * 114);
    }

    /// Two blocks of the first product have a processor's shared memory together, one of the second alone, and a tile's stages lie on whole thousands of bytes.
    #[test]
    fn blocks_have_their_shared_memory() {
        const MOST: u32 = 227 * 1024;
        for f in &FORMS {
            assert!(2 * f.shared <= MOST, "{} by {}", f.rows, f.outs);
            assert_eq!(((f.rows + f.outs) * 128 % 1024, f.threads as usize), (0, 2 * f.rows + 32));
        }
        const { assert!(GATE_SHARED <= MOST) };
    }

    /// Blocks of up to 32 rows, as few eights a block as hold the rows.
    #[test]
    fn a_steps_rows_are_shared_out_in_eights() {
        assert_eq!([1, 8, 9, 24, 32, 33, 48, 49, 64].map(gate_tiles), [(1, 1), (1, 1), (1, 2), (1, 3), (1, 4), (2, 3), (2, 3), (2, 4), (2, 4)]);
        for n in 1..=GATE_FEW {
            let (tiles, eights) = gate_tiles(n);
            assert!((1..=4).contains(&eights) && tiles * eights * 8 >= n && (tiles - 1) * eights * 8 < n, "{n} rows");
        }
    }

    /// The mixes these kernels take, and what one takes of the memory.
    #[test]
    fn a_mix_in_bf16_is_small() {
        assert!(takes(2048, 4, 256) && takes(2560, 4, 320) && takes(512, 4, 64));
        assert!(!takes(4096, 4, 512) && !takes(2560, 3, 256) && !takes(2560, 4, 384) && !takes(2112, 4, 256) && !takes(2048, 4, 0));
        assert_eq!((bytes(2048, 256, true), bytes(2048, 256, false)), (8_454_144, 8_388_608));
        assert_eq!(bytes(2560, 320, true), 13_189_120);
    }

    /// Whole Hopper GPUs alone.
    #[test]
    fn only_a_whole_hopper_gpu_has_them() {
        use crate::fold::{ADA, GEFORCE, HOPPER, L40S};
        assert_eq!([114, 132, 60].map(|sms| plain_on(HOPPER, sms)), [true, true, false]);
        assert!([80, GEFORCE + ADA, L40S + ADA, 120].iter().all(|&code| !plain_on(code, 192)));
    }
}
