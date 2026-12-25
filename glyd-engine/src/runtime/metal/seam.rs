//! The Metal backend behind the layer-kind seam (`runtime::backend`): the dense MLP block (its input norm, the gated product, the residual) built from a
//! description's weights and run by the engine's Metal kernels, held to the reference by `seam::check_mlp`. The other kinds are refused by `supports`
//! here; a whole dense model runs through `model::MetalModel`, which holds its stream on the GPU from the embedding to the head.
use super::gpu::{Buf, Gpu};
use crate::ffi::{err, Result};
use crate::runtime::backend::{
    Arenas, Backend, Captured, Collective, DeviceId, DeviceInfo, Format, HostTensor, KindRef, LayerDesc, LayerImpl, Placement, StepCx, StepShape, Support,
    WeightSource,
};
use std::sync::Arc;

/// The Metal backend: the Apple GPU, its kernels compiled once.
pub struct Metal {
    pub gpu: Arc<Gpu>,
    devices: Vec<DeviceInfo>,
}

impl Metal {
    /// The system's GPU, or why there is none.
    pub fn open() -> Result<Metal> {
        let gpu = Gpu::open()?;
        let g = super::probe();
        let devices = vec![DeviceInfo {
            vendor: "apple".into(),
            arch: gpu.name.clone(),
            memory: g.as_ref().map_or(0, |g| g.working_set),
            unified: g.as_ref().is_none_or(|g| g.unified),
        }];
        Ok(Metal { gpu: Arc::new(gpu), devices })
    }
}

/// A weight matrix on the GPU: bf16 where every value is one (the release's bf16 tensors), else f32; [rows, cols], a row an output.
pub struct Mat {
    pub buf: Buf,
    pub rows: usize,
    pub cols: usize,
    pub bf16: bool,
}

impl Mat {
    /// `data` ([rows, cols]) put on the GPU as `Mat` says.
    pub fn new(gpu: &Gpu, rows: usize, cols: usize, data: &[f32]) -> Result<Mat> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return err(format!("Metal: {} values for a matrix of [{rows}, {cols}]", data.len()));
        }
        let bf16 = data.iter().all(|x| x.to_bits() & 0xffff == 0);
        let buf = match bf16 {
            true => gpu.upload(&data.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?,
            false => gpu.upload(data)?,
        };
        Ok(Mat { buf, rows, cols, bf16 })
    }

    /// A host tensor of two dimensions put on the GPU.
    pub fn of(gpu: &Gpu, t: &HostTensor) -> Result<Mat> {
        match t.shape[..] {
            [r, c] => Mat::new(gpu, r, c, &t.data),
            _ => err(format!("Metal: a matrix of the shape {:?}", t.shape)),
        }
    }

    /// y [tokens, rows] = x [tokens, cols] times this matrix turned, in `p`.
    pub fn product(&self, p: &mut super::gpu::Pass, x: &Buf, y: &Buf, tokens: usize) -> Result<()> {
        p.matmul(x, &self.buf, self.bf16, y, self.rows, self.cols, tokens)
    }

    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }

    pub fn dense_ref(&self) -> super::gpu::DenseRef<'_> {
        super::gpu::DenseRef { buf: &self.buf, bf16: self.bf16, rows: self.rows, cols: self.cols }
    }
}

/// The dense MLP block on Metal: x + down(silu(gate(h)) up(h)), h the RMS norm of x.
struct MlpBlock {
    gpu: Arc<Gpu>,
    hidden: usize,
    inter: usize,
    eps: f32,
    norm: Buf,
    gate: Mat,
    up: Mat,
    down: Mat,
}

impl LayerImpl<Metal> for MlpBlock {
    fn workspace(&self, s: &StepShape) -> u64 {
        (4 * s.tokens * (2 * self.hidden + 3 * self.inter)) as u64
    }

    fn run(&mut self, _: &mut StepCx<Metal>, x: &mut Vec<f32>) -> Result<()> {
        let (d, i) = (self.hidden, self.inter);
        if x.len() % d != 0 {
            return err(format!("Metal: {} values, not rows of {d}", x.len()));
        }
        let t = x.len() / d;
        let g = &self.gpu;
        let (xb, h, gb, ub, o) = (g.upload(x)?, g.buffer(4 * t * d)?, g.buffer(4 * t * i)?, g.buffer(4 * t * i)?, g.buffer(4 * t * d)?);
        let mut p = g.pass()?;
        p.rms_norm(&xb, 0, &self.norm, &h, 0, d, t, self.eps, 0)?;
        self.gate.product(&mut p, &h, &gb, t)?;
        self.up.product(&mut p, &h, &ub, t)?;
        p.silu_mul(&gb, &ub, &gb, t * i)?;
        self.down.product(&mut p, &gb, &o, t)?;
        p.add_scaled(&xb, &o, t * d, 1.0)?;
        p.wait()?;
        x.copy_from_slice(&xb.read::<f32>()[..t * d]);
        Ok(())
    }
}

impl Backend for Metal {
    type Queue = ();
    type Fence = ();
    type Tensor = Vec<f32>;

    fn devices(&self) -> &[DeviceInfo] {
        &self.devices
    }

    /// The dense MLP alone through the seam, of bf16 or f32 weights (a whole dense model: `model::MetalModel`).
    fn supports(&self, kind: &KindRef, fmt: &Format) -> Support {
        match (kind, fmt) {
            (KindRef::Mlp, Format::F32 | Format::Bf16) => Support::Yes { rate: 1.0 },
            (KindRef::Mlp, f) => Support::No(format!("{f:?} weights: the Metal backend reads bf16 and f32 (Glyd's formats as Metal kernels: #187)")),
            (k, _) => Support::No(format!("{k:?}: the Metal backend's seam runs the dense MLP block alone; a dense model runs whole (MetalModel)")),
        }
    }

    fn build(&self, layer: &LayerDesc, w: &dyn WeightSource, _: &Placement, _: &mut Arenas<Self>) -> Result<Box<dyn LayerImpl<Self>>> {
        let fmt = w.format("gate").unwrap_or(Format::F32);
        if let Support::No(why) = self.supports(&KindRef::of(layer.block), &fmt) {
            return err(format!("layer {}: {why}", layer.index));
        }
        let p = crate::runtime::seam::mlp_parts(layer, w, "the Metal backend's seam")?;
        let g = &self.gpu;
        Ok(Box::new(MlpBlock {
            gpu: self.gpu.clone(),
            hidden: p.hidden,
            inter: p.inter,
            eps: p.eps,
            norm: g.upload(&p.norm.data)?,
            gate: Mat::of(g, &p.gate)?,
            up: Mat::of(g, &p.up)?,
            down: Mat::of(g, &p.down)?,
        }))
    }

    fn queue(&self, _: DeviceId) -> Result<()> {
        Ok(())
    }

    fn capture(&self, _: &(), body: &mut dyn FnMut() -> Result<()>) -> Result<Option<Captured>> {
        body()?;
        Ok(None)
    }

    fn collective(&self) -> Option<&dyn Collective> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::reference::testing::{fill, rel};

    /// The product kernel against the reference's (`reference::matvec`, sums in f64) on the same values: bf16 weights (as a release stores them) and f32
    /// ones, a decode row and a prompt's rows, widths that are and are not a multiple of 32. Bound: 1e-5 of the reference's largest magnitude (f32 sums
    /// of up to 2,880 products).
    #[test]
    fn the_product_kernel_is_the_references() {
        let m = Metal::open().unwrap();
        let g = &m.gpu;
        for (rows, cols, tokens, bf16) in [(64, 256, 1, true), (300, 2880, 5, true), (77, 1000, 3, false), (1, 32, 2, false)] {
            let mut w = fill("w", rows * cols, -0.1, 0.1);
            if bf16 {
                w.iter_mut().for_each(|v| *v = f32::from_bits(v.to_bits() & 0xffff_0000));
            }
            let x = fill("x", tokens * cols, -1.0, 1.0);
            let mat = Mat::new(g, rows, cols, &w).unwrap();
            assert_eq!(mat.bf16, bf16);
            let (xb, yb) = (g.upload(&x).unwrap(), g.buffer(4 * tokens * rows).unwrap());
            let mut p = g.pass().unwrap();
            mat.product(&mut p, &xb, &yb, tokens).unwrap();
            p.wait().unwrap();
            let want: Vec<f32> = x.chunks(cols).flat_map(|r| crate::runtime::reference::matvec(&w, cols, r)).collect();
            let r = rel(&yb.read::<f32>()[..tokens * rows], &want);
            assert!(r <= 1e-5, "[{rows}, {cols}] on {tokens} tokens (bf16 {bf16}): off by {r:.2e}");
        }
    }

    /// A row's norm is x / sqrt(mean(x^2) + eps) times its weight, one plus it, or neither (sums in f64), to 1e-6 of the row's largest value, for rows of one
    /// value to more than eight SIMD groups share and widths that are no multiple of 4, 32 or 128; it has the same bits alone, among other rows and written
    /// over its own input; and nothing past the rows is written.
    #[test]
    fn a_rows_norm_is_its_definition_and_its_own() {
        let m = Metal::open().unwrap();
        let g = &m.gpu;
        for dim in [1usize, 3, 32, 64, 100, 127, 130, 256, 511, 768, 1024, 1027, 2048, 2560, 3000, 4099] {
            let rows = 5;
            let (x, w) = (fill("x", rows * dim, -3.0, 3.0), fill("w", dim, 0.5, 1.5));
            let wb = g.upload(&w).unwrap();
            for mode in 0..3u32 {
                let xb = g.upload(&x).unwrap();
                let yb = g.upload(&vec![7.0f32; (rows + 1) * dim]).unwrap();
                let one = g.upload(&vec![7.0f32; rows * dim]).unwrap();
                let mut p = g.pass().unwrap();
                p.rms_norm(&xb, 0, &wb, &yb, 0, dim, rows, 1e-5, mode).unwrap();
                for r in 0..rows {
                    p.rms_norm(&xb, 4 * r * dim, &wb, &one, 4 * r * dim, dim, 1, 1e-5, mode).unwrap();
                }
                p.rms_norm(&xb, 0, &wb, &xb, 0, dim, rows, 1e-5, mode).unwrap();
                p.wait().unwrap();
                let got = &yb.read::<f32>()[..(rows + 1) * dim];
                assert!(got[rows * dim..].iter().all(|&v| v == 7.0), "{dim} values, mode {mode}: written past the rows");
                assert!(got[..rows * dim] == one.read::<f32>()[..rows * dim], "{dim} values, mode {mode}: a row alone has other bits");
                assert!(got[..rows * dim] == xb.read::<f32>()[..rows * dim], "{dim} values, mode {mode}: a row over its input has other bits");
                for (r, (row, got)) in x.chunks(dim).zip(got.chunks(dim)).enumerate() {
                    let mean = row.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / dim as f64;
                    let by = 1.0 / (mean + 1e-5f32 as f64).sqrt();
                    let times = |i: usize| [w[i] as f64, 1.0 + w[i] as f64, 1.0][mode as usize];
                    let want: Vec<f32> = row.iter().enumerate().map(|(i, &v)| (v as f64 * by * times(i)) as f32).collect();
                    let off = rel(got, &want);
                    assert!(off <= 1e-6, "{dim} values, mode {mode}, row {r}: off by {off:.2e}");
                }
            }
        }
    }

    /// Every launcher holds its buffers to what the kernel reaches: a product into an output of fewer than rows x tokens values, or from an input of fewer
    /// than cols x tokens, is refused before it runs; so are a cache write and an attention at a position at or past the cache's context, and key heads
    /// of none.
    #[test]
    fn a_launch_past_a_buffer_is_refused() {
        use crate::runtime::metal::gpu::AttnShape;
        let m = Metal::open().unwrap();
        let g = &m.gpu;
        let mat = Mat::new(g, 64, 32, &vec![0.5; 64 * 32]).unwrap();
        let (x, y) = (g.buffer(4 * 2 * 32).unwrap(), g.buffer(4 * 2 * 64).unwrap());
        let mut p = g.pass().unwrap();
        mat.product(&mut p, &x, &y, 2).unwrap();
        assert!(mat.product(&mut p, &x, &y, 3).unwrap_err().msg.contains("needs"));
        assert!(mat.product(&mut p, &x, &g.buffer(4 * 2 * 64 - 4).unwrap(), 2).is_err());
        let (src, cache) = (g.buffer(4 * 16).unwrap(), g.buffer(2 * 8 * 16).unwrap());
        let shape = AttnShape { heads: 2, kv: 1, hd: 8, vd: 8, scale: 1.0 };
        // (a buffer of positions each: what a pass reads is the buffer as it is when the pass runs)
        let at: Vec<Buf> = [7u32, 8, u32::MAX].iter().map(|&a| g.upload(&[a]).unwrap()).collect();
        for (pos, ok) in at.iter().zip([true, false, false]) {
            assert_eq!(p.kv_store(&src, &cache, pos, 16, 0..1, 8).is_ok(), ok);
            assert_eq!(p.attention(&src, &cache, &cache, &src, pos, shape, 0..1, 8, 0, None).is_ok(), ok);
        }
        let none = AttnShape { kv: 0, ..shape };
        assert!(p.attention(&src, &cache, &cache, &src, &at[0], none, 0..1, 8, 0, None).is_err());
        p.wait().unwrap();
        // (a pass dropped after a refused launch, never committed: nothing waits on it; the next pass runs)
        let mut p = g.pass().unwrap();
        assert!(mat.product(&mut p, &x, &y, 3).is_err());
        drop(p);
        let mut p = g.pass().unwrap();
        mat.product(&mut p, &x, &y, 2).unwrap();
        p.wait().unwrap();
    }

    /// The cache's store rounds each value once to the nearest bf16, ties to even, to the bit of the CPU's rounding: every value of both signs halfway
    /// between two bf16 ones, one f32 step to either side of it and at it, over the whole range of normal values; each row at its token's position and
    /// nothing written beside them.
    #[test]
    fn a_stored_key_is_its_value_rounded_once() {
        let m = Metal::open().unwrap();
        let g = &m.gpu;
        let (width, ctx) = (3 * 1024, 80);
        let src: Vec<f32> =
            (0x0080u32..0x7f7f).flat_map(|b| [0x0000, 0x0001, 0x7fff, 0x8000, 0x8001, 0xffff].map(|low| f32::from_bits(b << 16 | low))).collect();
        let mut src: Vec<f32> = src.iter().copied().chain(src.iter().map(|x| -x)).collect();
        src.truncate(src.len() / width * width);
        let tokens = src.len() / width;
        for rows in (0..tokens).collect::<Vec<_>>().chunks(ctx - 9) {
            let part = &src[rows[0] * width..(rows[rows.len() - 1] + 1) * width];
            let pos: Vec<u32> = (0..rows.len()).map(|i| (9 + i) as u32).collect();
            let (xb, pb) = (g.upload(part).unwrap(), g.upload(&pos).unwrap());
            let cache = g.upload(&vec![0x1234u16; ctx * width]).unwrap();
            let mut p = g.pass().unwrap();
            p.kv_store(&xb, &cache, &pb, width, 0..rows.len(), ctx).unwrap();
            p.wait().unwrap();
            let got = cache.read::<u16>();
            assert!(got[..9 * width].iter().chain(&got[(9 + rows.len()) * width..ctx * width]).all(|&x| x == 0x1234), "a row beside the tokens' was written");
            for (i, (&x, &y)) in part.iter().zip(&got[9 * width..]).enumerate() {
                assert_eq!(y, crate::hb_codec::bf16(x), "value {i} of the rows from {}: {x:e} ({:08x})", rows[0], x.to_bits());
            }
        }
    }

    /// Attention of a run of a batch's tokens over their sequence's caches is the sum its definition gives (in f64), to 1e-5 of the largest value: heads of
    /// 32 to 128 values and of 36 (no whole eights: the kernel of a few tokens alone), values of another width than the keys, one to eight query heads
    /// a key head (at 1,003 positions too, where the parts are bounded by the threadgroup memory or by the largest group this GPU gives the kernel), a window and learned sinks; runs of 1 to 29 tokens that begin inside the batch, at positions whose blocks are not whole.
    #[test]
    fn attention_on_metal_is_the_softmax_of_its_scores() {
        // (in both forms of the kernels: `Gpu::registers`)
        [Gpu::open().unwrap(), Gpu::built(false).unwrap()].iter().for_each(softmax_of_the_scores);
    }

    fn softmax_of_the_scores(g: &Gpu) {
        use crate::runtime::metal::gpu::{cache_rows, AttnShape};
        for (heads, kv, hd, vd, window, sunk, ctx) in [
            (16, 2, 32, 32, 0, false, 203),
            (4, 4, 64, 64, 0, true, 203),
            (7, 1, 128, 64, 50, false, 203),
            (6, 2, 36, 36, 50, true, 203),
            (2, 2, 64, 128, 7, true, 203),
            (8, 2, 128, 128, 0, false, 1003),
            (16, 2, 128, 128, 0, false, 1003),
            (16, 2, 32, 32, 0, false, 1003),
            (40, 8, 64, 64, 0, false, 1003),
            (12, 2, 64, 64, 50, true, 203),
            (12, 2, 128, 64, 0, true, 1003),
            (10, 1, 64, 128, 0, true, 1003),
        ] {
            let shape = AttnShape { heads, kv, hd, vd, scale: 0.125 };
            let bf16 = |x: Vec<f32>| x.into_iter().map(crate::hb_codec::bf16).collect::<Vec<u16>>();
            let (kept_k, kept_v) = (bf16(fill("keys", ctx * kv * hd, -2.0, 2.0)), bf16(fill("values", ctx * kv * vd, -2.0, 2.0)));
            let wide = |x: &[u16]| x.iter().map(|&b| crate::hb_codec::f32_of(b)).collect::<Vec<f32>>();
            let (k, v) = (wide(&kept_k), wide(&kept_v));
            let sinks = fill("sinks", heads, -1.0, 1.0);
            let sb = g.upload(&sinks).unwrap();
            let cache = |x: &[u16], width: usize| {
                let mut b = g.buffer(2 * cache_rows(ctx) * width).unwrap();
                b.write(0, x);
                b
            };
            let (kb, vb) = (cache(&kept_k, kv * hd), cache(&kept_v, kv * vd));
            for (tokens, last) in [(1usize, ctx - 1), (7, 60), (8, 7), (29, ctx - 1), (24, 131)] {
                let q = fill("queries", (tokens + 3) * heads * hd, -2.0, 2.0);
                let pos: Vec<u32> = [0u32; 3].into_iter().chain((last + 1 - tokens..=last).map(|p| p as u32)).collect();
                let (qb, pb, ob) = (g.upload(&q).unwrap(), g.upload(&pos).unwrap(), g.buffer(4 * (tokens + 3) * heads * vd).unwrap());
                let mut p = g.pass().unwrap();
                p.attention(&qb, &kb, &vb, &ob, &pb, shape, 3..tokens + 3, ctx, window, sunk.then_some(&sb)).unwrap();
                p.wait().unwrap();
                let mut want = vec![0f32; 3 * heads * vd];
                for t in 3..tokens + 3 {
                    for h in 0..heads {
                        let (at, head) = (pos[t] as usize, h / (heads / kv));
                        let from = if window == 0 { 0 } else { (at + 1).saturating_sub(window) };
                        let query = &q[(t * heads + h) * hd..][..hd];
                        let score = |i: usize| query.iter().zip(&k[(i * kv + head) * hd..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * 0.125;
                        let weights: Vec<f64> = (from..=at).map(|i| score(i).exp()).collect();
                        let sum = weights.iter().sum::<f64>() + if sunk { (sinks[h] as f64).exp() } else { 0.0 };
                        want.extend((0..vd).map(|d| {
                            let x: f64 = weights.iter().zip(from..).map(|(w, i)| w * v[(i * kv + head) * vd + d] as f64).sum();
                            (x / sum) as f32
                        }));
                    }
                }
                let off = rel(&ob.read::<f32>()[..want.len()], &want);
                assert!(off <= 1e-5, "{heads} heads over {kv} of {hd} and {vd}, window {window}, {tokens} tokens to {last}: off by {off:.2e}");
            }
        }
    }

    /// The dense MLP block through the seam on Metal gives the reference's stream (five tokens of a 256-wide model, and three of 1,024), to 1e-5 of the
    /// reference's scale; the other kinds and formats are refused.
    #[test]
    fn the_dense_mlp_block_through_the_seam_is_the_references() {
        let m = Metal::open().unwrap();
        for (hidden, inter, tokens) in [(256, 704, 5), (1024, 2816, 3)] {
            let r = crate::runtime::seam::check_mlp(&m, hidden, inter, tokens).unwrap();
            assert!(r <= 1e-5, "{tokens} tokens of {hidden}: off by {r:.2e} of the reference's scale");
        }
        assert!(matches!(m.supports(&KindRef::Attention, &Format::Bf16), Support::No(_)));
        assert!(matches!(m.supports(&KindRef::Mlp, &Format::Fp8Block), Support::No(_)));
        assert!(m.devices()[0].unified && m.devices()[0].vendor == "apple");
    }
}
