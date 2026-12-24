//! A dense model's matrix at the hummingbird level on the GPU (src/hb_dense.rs, #636): `HbMat`, a matrix of codebook rows of its input width in the basis of
//! its own rotation, and the executor's product by it (kernels/dense_hb.cu, `HbdKern`). A product of a few tokens rotates each token's input once (`hbg_rot_in`,
//! fp32) and multiplies every row by it (`hbd_lin2`, `hbd_lin3`): the output is in the model's basis. A product of more tokens (a prompt's chunk) decodes the
//! rows a slice at a time to bf16 (`hbd_unpack`), rotates the inputs to bf16 (`hbd_rot16`) and runs the dense product of bf16 matrices, each slice's outputs put
//! into their columns (`hbd_put`): the weights rounded to bf16 there, where the few-token product reads them exactly.

use crate::dev::{ArgsOf, Buf, ByArgs, Dev};
use crate::ffi::{err, Result, Stream};
use crate::hb_codec::RUN;
use crate::launch;
use crate::moe_hbg::scale_of;
use crate::weights::upload_bytes;
use glyd_gpu::codebook::CbRows;

/// Rows a block of `hbd_lin` takes (kernels/dense_hb.cu `HBD_ROWS`).
pub const LIN_ROWS: usize = 64;
/// Tokens a launch of the few-token product takes at most; a product of more, where it does not take the decoded way, in launches of this many.
pub const FEW: usize = 16;
/// Values of a slice of decoded rows at most (bf16: 32 MiB).
pub const SLICE_VALUES: usize = 16 << 20;

/// A matrix of codebook rows on the GPU: `rows` rows of `cols` values at `bits` bits, rotated in blocks of `rot` by its `signs`.
pub struct HbMat {
    pub rows: usize,
    pub cols: usize,
    pub rot: usize,
    pub bits: u32,
    pub signs: Buf,
    pub codes: Buf,
    pub scales: Buf,
    pub book: Buf,
}

impl HbMat {
    /// The rows `r` (its signs `signs`, blocks of `rot`) uploaded.
    pub fn upload(signs: &[i8], r: &CbRows, rot: usize) -> Result<HbMat> {
        // (any width in runs of 32: the product stages its input a piece at a time; the rotation's block a power of two from 32 to 1,024 that divides it)
        if r.cols == 0 || !r.cols.is_multiple_of(RUN) || !rot.is_power_of_two() || !(RUN..=1024).contains(&rot) || !r.cols.is_multiple_of(rot) {
            return err(format!(
                "rows of {} values in rotation blocks of {rot}: a width in runs of {RUN}, a block a power of two from {RUN} to 1,024 that divides it",
                r.cols
            ));
        }
        if signs.len() != r.cols || !(2..=3).contains(&r.bits) {
            return err(format!("{} signs for rows of {} at {} bits", signs.len(), r.cols, r.bits));
        }
        let s: Vec<u8> = signs.iter().map(|&x| x as u8).collect();
        Ok(HbMat {
            rows: r.rows,
            cols: r.cols,
            rot,
            bits: r.bits,
            signs: upload_bytes(&s)?,
            codes: upload_bytes(&r.codes)?,
            scales: upload_bytes(&r.scales)?,
            book: upload_bytes(&r.codebook)?,
        })
    }

    /// Its bytes on the GPU.
    pub fn bytes(&self) -> usize {
        self.signs.bytes + self.codes.bytes + self.scales.bytes + self.book.bytes
    }

    /// Rows of a slice of its decoded rows: all where they fit `SLICE_VALUES`, else a multiple of 128 that does (the dense product's tile).
    pub fn slice_rows(&self) -> usize {
        let most = (SLICE_VALUES / self.cols.max(1)) / 128 * 128;
        self.rows.min(most.max(128))
    }
}

/// The kernels (kernels/dense_hb.cu) with typed launches, and the scratch every product of a model's matrices works in.
pub struct HbdKern {
    rot: crate::kt::hbg_rot_in,
    rot16: crate::kt::hbd_rot16,
    lin: [ByArgs<ArgsOf<crate::kt::hbd_lin2>>; 2],
    unpack: [ByArgs<ArgsOf<crate::kt::hbd_unpack2>>; 2],
    put: crate::kt::hbd_put,
    colsq: crate::kt::hbd_colsq,
    /// fp32 [FEW, widest]: the few-token product's rotated inputs.
    xr: Buf,
    /// bf16 [chunk, widest], bf16 [the largest slice], bf16 [chunk, the largest slice's rows]: the decoded way's inputs, rows and outputs (none: no such way).
    x16: Buf,
    w16: Buf,
    tmp: Buf,
    chunk: usize,
    /// fp32 [widest]: a product's input's columns' sums of squares (the corpus pass).
    sq: Buf,
}

/// The block of a rotation kernel (moe_hbg.rs `rot_grid`): threads of 4 values each, at least a warp, and the blocks a row takes.
fn rot_grid(width: usize, rot: usize) -> (u32, u32) {
    let threads = (rot / 4).max(32);
    (threads as u32, width.div_ceil(4 * threads) as u32)
}

impl HbdKern {
    /// The kernels and the scratch for products of up to `chunk` tokens by the matrices of the shapes `mats` (rows, cols); `decoded`: whether products of
    /// more than `FEW` tokens take the decoded way (its scratch made).
    pub fn new(dev: &Dev, mats: &[(usize, usize)], chunk: usize, decoded: bool) -> Result<HbdKern> {
        let widest = mats.iter().map(|m| m.1).max().unwrap_or(RUN).max(RUN);
        let slice = mats.iter().map(|&(r, c)| r.min(((SLICE_VALUES / c.max(1)) / 128 * 128).max(128)) * c).max().unwrap_or(0);
        let slice_rows = mats.iter().map(|&(r, c)| r.min(((SLICE_VALUES / c.max(1)) / 128 * 128).max(128))).max().unwrap_or(0);
        let on = decoded && chunk > FEW;
        Ok(HbdKern {
            rot: dev.typed()?,
            rot16: dev.typed()?,
            lin: [dev.by_args::<crate::kt::hbd_lin2>()?, dev.by_args::<crate::kt::hbd_lin3>()?],
            unpack: [dev.by_args::<crate::kt::hbd_unpack2>()?, dev.by_args::<crate::kt::hbd_unpack3>()?],
            put: dev.typed()?,
            colsq: dev.typed()?,
            xr: Buf::new(FEW * widest * 4)?,
            x16: if on { Buf::new(chunk * widest * 2)? } else { Buf::none() },
            w16: if on { Buf::new(slice * 2)? } else { Buf::none() },
            tmp: if on { Buf::new(chunk * slice_rows * 2)? } else { Buf::none() },
            chunk: if on { chunk } else { 0 },
            sq: Buf::new(widest * 4)?,
        })
    }

    /// The scratch's bytes.
    pub fn bytes(&self) -> usize {
        self.xr.bytes + self.x16.bytes + self.w16.bytes + self.tmp.bytes + self.sq.bytes
    }

    /// y [m, rows] (bf16) = x [m, cols] (bf16, rows `cols` apart) W^T by the few-token product, in launches of `FEW` tokens.
    ///
    /// # Safety
    /// Live device buffers of those sizes, on the stream `s`.
    pub unsafe fn few(&self, s: Stream, h: &HbMat, x: u64, m: usize, y: u64) -> Result<()> {
        self.few_to(s, h, x, m, (y, false))
    }

    /// `few` with its sums not rounded: y [m, rows] of floats.
    ///
    /// # Safety
    /// As `few`.
    pub unsafe fn few_wide(&self, s: Stream, h: &HbMat, x: u64, m: usize, y: u64) -> Result<()> {
        self.few_to(s, h, x, m, (y, true))
    }

    unsafe fn few_to(&self, s: Stream, h: &HbMat, x: u64, m: usize, (y, wide): (u64, bool)) -> Result<()> {
        let (threads, blocks) = rot_grid(h.cols, h.rot);
        let mut at = 0;
        while at < m {
            let n = FEW.min(m - at);
            let (xa, ya) = (x + (at * h.cols * 2) as u64, y + (at * h.rows * if wide { 4 } else { 2 }) as u64);
            launch!(self.rot, [n as u32, blocks, 1], [threads, 1, 1], s; xa, h.cols as i32, h.signs.ptr, self.xr.ptr, h.cols as i32, h.rot as i32, scale_of(h.rot))?;
            launch!(self.lin[(h.bits - 2) as usize], [n as u32, h.rows.div_ceil(LIN_ROWS) as u32, 1], [256, 1, 1], s;
                self.xr.ptr, h.codes.ptr, h.scales.ptr, h.book.ptr, ya, h.rows as i32, h.cols as i32, h.rows as i32, wide as i32)?;
            at += n;
        }
        Ok(())
    }

    /// Whether a product of `m` tokens by `h` takes the decoded way: more than `FEW` tokens, its scratch made for as many, and a shape the dense product
    /// takes (a slice's rows in tiles of 128, a width in runs of 64).
    pub fn decoded_takes(&self, h: &HbMat, m: usize) -> bool {
        m > FEW && m <= self.chunk && h.cols.is_multiple_of(64) && h.slice_rows().is_multiple_of(128) && h.rows.is_multiple_of(128)
    }

    /// y [m, rows] = x W^T the decoded way: x rotated to bf16 once, then each slice of `slice_rows` rows decoded to bf16 and multiplied by `gemm`
    /// (Y [m, n] = X [m, k] W^T, bf16), its outputs put into their columns of y.
    ///
    /// # Safety
    /// As `few`; `decoded_takes(h, m)`.
    pub unsafe fn decoded(
        &self,
        s: Stream,
        h: &HbMat,
        x: u64,
        m: usize,
        y: u64,
        gemm: &dyn Fn(u64, u64, u64, usize, usize, usize) -> Result<()>,
    ) -> Result<()> {
        let (threads, blocks) = rot_grid(h.cols, h.rot);
        launch!(self.rot16, [m as u32, blocks, 1], [threads, 1, 1], s; x, h.cols as i32, h.signs.ptr, self.x16.ptr, h.cols as i32, h.rot as i32, scale_of(h.rot))?;
        let sr = h.slice_rows();
        let mut r0 = 0;
        while r0 < h.rows {
            let n = sr.min(h.rows - r0);
            launch!(self.unpack[(h.bits - 2) as usize], [n as u32, (h.cols / RUN).div_ceil(8) as u32, 1], [256, 1, 1], s;
                h.codes.ptr, h.scales.ptr, h.book.ptr, self.w16.ptr, r0 as i32, h.cols as i32)?;
            if n == h.rows {
                return gemm(self.x16.ptr, self.w16.ptr, y, m, n, h.cols);
            }
            gemm(self.x16.ptr, self.w16.ptr, self.tmp.ptr, m, n, h.cols)?;
            launch!(self.put, [m as u32, n.div_ceil(256) as u32, 1], [256, 1, 1], s; self.tmp.ptr, n as i32, y + (r0 * 2) as u64, h.rows as i32)?;
            r0 += n;
        }
        Ok(())
    }

    /// The sums of squares of each column of x [m, cols] (bf16), read back (the stream synchronized): a product's input for the corpus pass.
    ///
    /// # Safety
    /// A live device buffer of those sizes, on the stream `s`.
    pub unsafe fn colsq(&self, s: Stream, x: u64, m: usize, cols: usize) -> Result<Vec<f32>> {
        if cols * 4 > self.sq.bytes {
            return err(format!("an input of {cols} columns, past the scratch's {}", self.sq.bytes / 4));
        }
        launch!(self.colsq, [cols.div_ceil(256) as u32, 1, 1], [256, 1, 1], s; x, m as i32, cols as i32, self.sq.ptr)?;
        crate::dev::sync_stream(s)?;
        let mut out = vec![0f32; cols];
        self.sq.read(0, &mut out)?;
        Ok(out)
    }
}

/// `hbdcheck [--rows N]` (a development build's): the dense product of `HbMat` on GPU 0 against the host's, for rows of 4,096 and of 32,768 values at
/// both widths: random rows coded (src/hb_dense.rs `code_matrix`), then y = W x for 1, 5 and 16 tokens (the few-token product) and for 40 and 200 (the
/// decoded way, where the GPU takes it), each against the host's decoded rows times the rotated input in f64. Prints each case's largest error over the
/// largest output; exit 1 where one is past 2e-2 (the decoded way rounds the weights and the inputs to bf16; the few-token product, its output alone).
#[cfg(feature = "dev")]
pub fn check(a: &crate::args::Args) -> Result<()> {
    use crate::hb_codec::{bf16, block_of, decode, f32_of, rotate, signs_keyed};
    let rows = a.num("rows", 384usize)?;
    let dev = Dev::new(0)?;
    let kern = crate::kern::Kern::load(&dev)?;
    let s = dev.stream;
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
    };
    let mut worst = 0f64;
    for cols in [4096usize, 32768] {
        for bits in [2u32, 3] {
            let w: Vec<u16> = (0..rows * cols).map(|_| bf16(rnd() * 0.05)).collect();
            let signs = signs_keyed("glyd-hbd/check", cols);
            let rot = block_of(cols).expect("a width in runs of 32");
            let cb = crate::hb_dense::code_matrix(&w, rows, cols, &signs, rot, bits, 16)?;
            let q = decode(&cb)?;
            let h = HbMat::upload(&signs, &cb, rot)?;
            let k = HbdKern::new(&dev, &[(rows, cols)], 256, true)?;
            for m in [1usize, 5, 16, 40, 200] {
                let xs: Vec<u16> = (0..m * cols).map(|_| bf16(rnd())).collect();
                let xb = upload_bytes(crate::weights::as_bytes(&xs))?;
                let yb = Buf::zeroed(m * rows * 2)?;
                let decoded = k.decoded_takes(&h, m);
                // SAFETY: the buffers are of the sizes the products read and write, on this device's stream.
                unsafe {
                    if decoded {
                        let gemm =
                            |x16: u64, w16: u64, out: u64, m: usize, n: usize, kk: usize| kern.gemm_fill(s, x16, w16, out, m as i32, n as i32, kk as i32);
                        k.decoded(s, &h, xb.ptr, m, yb.ptr, &gemm)?;
                    } else {
                        k.few(s, &h, xb.ptr, m, yb.ptr)?;
                    }
                }
                dev.sync()?;
                let mut y = vec![0u16; m * rows];
                yb.read(0, &mut y)?;
                if !decoded {
                    // (the same product with its sums as they are, a head's: rounded, these bits)
                    let (fb, mut f) = (Buf::zeroed(m * rows * 4)?, vec![0f32; m * rows]);
                    // SAFETY: as above, y of floats.
                    unsafe { k.few_wide(s, &h, xb.ptr, m, fb.ptr)? };
                    dev.sync()?;
                    fb.read(0, &mut f)?;
                    if let Some(i) = (0..m * rows).find(|&i| bf16(f[i]) != y[i]) {
                        return err(format!("{rows} rows of {cols} at {bits} bits, {m} tokens: value {i} is {} in floats, {} rounded", f[i], f32_of(y[i])));
                    }
                }
                let (mut worst_of, mut top) = (0f64, 0f64);
                for t in 0..m {
                    let mut xr: Vec<f32> = xs[t * cols..(t + 1) * cols].iter().map(|&b| f32_of(b)).collect();
                    rotate(&mut xr, &signs, rot);
                    for n in 0..rows {
                        let want: f64 = q[n * cols..(n + 1) * cols].iter().zip(&xr).map(|(&a, &b)| a as f64 * b as f64).sum();
                        worst_of = worst_of.max((f32_of(y[t * rows + n]) as f64 - want).abs());
                        top = top.max(want.abs());
                    }
                }
                let rel = worst_of / top.max(1e-30);
                worst = worst.max(rel);
                println!(
                    "{} rows of {cols} at {bits} bits, {m:3} tokens ({}): largest error {worst_of:.3e} of {top:.3e} ({rel:.2e})",
                    rows,
                    if decoded { "decoded" } else { "few-token" }
                );
            }
        }
    }
    if worst > 2e-2 {
        println!("OFF: an error of {worst:.2e} of the largest output");
        std::process::exit(1);
    }
    println!("every product within 2e-2 of its largest output (worst {worst:.2e})");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoded way's slices: a matrix whose decoded rows fit 32 MiB is one slice; a wider one is cut in multiples of 128 rows.
    #[test]
    fn a_slice_is_the_whole_matrix_or_tiles_of_128_rows() {
        let m =
            |rows: usize, cols: usize| HbMat { rows, cols, rot: 1024, bits: 2, signs: Buf::none(), codes: Buf::none(), scales: Buf::none(), book: Buf::none() };
        assert_eq!(m(1024, 4096).slice_rows(), 1024);
        assert_eq!(m(65536, 4096).slice_rows(), 4096);
        assert_eq!(m(4096, 32768).slice_rows(), 512);
        assert_eq!(m(100, 1 << 20).slice_rows(), 100);
    }
}
