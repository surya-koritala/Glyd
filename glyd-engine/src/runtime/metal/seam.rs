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
        p.rms_norm(&xb, 0, &self.norm, &h, d, t, self.eps, 0)?;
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
        let (src, cache) = (g.buffer(4 * 16).unwrap(), g.buffer(4 * 8 * 16).unwrap());
        let shape = AttnShape { heads: 2, kv: 1, hd: 8, vd: 8, scale: 1.0 };
        // (a buffer of positions each: what a pass reads is the buffer as it is when the pass runs)
        let at: Vec<Buf> = [7u32, 8, u32::MAX].iter().map(|&a| g.upload(&[a]).unwrap()).collect();
        for (pos, ok) in at.iter().zip([true, false, false]) {
            assert_eq!(p.kv_store(&src, &cache, pos, 16, 1, 8).is_ok(), ok);
            assert_eq!(p.attention(&src, &cache, &cache, &src, pos, shape, 1, 8).is_ok(), ok);
        }
        let none = AttnShape { kv: 0, ..shape };
        assert!(p.attention(&src, &cache, &cache, &src, &at[0], none, 1, 8).is_err());
        p.wait().unwrap();
        // (a pass dropped after a refused launch, never committed: nothing waits on it; the next pass runs)
        let mut p = g.pass().unwrap();
        assert!(mat.product(&mut p, &x, &y, 3).is_err());
        drop(p);
        let mut p = g.pass().unwrap();
        mat.product(&mut p, &x, &y, 2).unwrap();
        p.wait().unwrap();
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
