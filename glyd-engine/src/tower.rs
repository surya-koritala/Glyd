//! A vision tower of described stages (`runtime::kinds::TowerDesc`, LFM3-VL's the first) on the GPU: the description lowered to a list of steps
//! (`lower`), each a product of the engine's dense kernels or a kernel of kernels/tower.cu (and the LayerNorm, the bias and the attention over an image's
//! patches of kernels/vision.cu), run in order on an image's patches (`vision::Image`: the Qwen-VL processors' cut, which the description's `Patches`
//! says). The tower's tensors are read from the checkpoint's mapped files for each image (no GPU memory between images), a step's set at a time. The
//! CPU reference is src/runtime/reference/tower.rs; `towercheck` (src/tower_check.rs) holds each stage to it on the engine's own input.

use crate::dev::{copy_h2d_async, Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::Kern;
use crate::launch;
use crate::mapped::Mapping;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{Act, PatchEmbed, TowerDesc, TowerMixer};
use crate::vision::Image;
use glyd_gpu::safetensors::Checkpoint;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// The widest head the attention kernel takes (kernels/vision.cu VHD: a head's channels padded to it).
const MAX_HEAD: usize = 80;
/// vis_attn's dynamic shared memory: 320 rows of 88 bf16.
const ATTN_SMEM: u32 = 320 * 88 * 2;
/// The products' step: every width the tower's products take is a multiple of it.
const STEP: usize = 128;
/// The most taps a side the convolution's kernel is given.
const MAX_KERNEL: usize = 7;

/// A step of a lowered tower. A product names the tensors its matrix is, stacked by rows in order (roles of the tower's own or of the layer), its rows
/// and its columns; the patches' rows are X, and a step reads and writes the buffers its kind says (`Stages::run_seen`).
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// The patches' pixels through the patch product, then the RMS norm: X.
    Embed { patch: String, norm: String, eps: f32 },
    /// H = rms(X) by the layer's norm.
    Norm { norm: String, eps: f32 },
    /// X += o(attention(heads of the q, k, v products of H)).
    Attention { qkv: [String; 3], o: String, q_norm: String, k_norm: String, heads: usize, kv_heads: usize, theta: f64, eps: f32 },
    /// X += out(output gate * conv(input gate * input)) of the input product's rows of H.
    Conv { inp: String, taps: String, out: String, kernel: usize },
    /// X += down(silu(gate H) * (up H)).
    Mlp { gate_up: [String; 2], down: String, inter: usize },
    /// The patches' rows after a layer are whole: a check may read them (stage `after`).
    Seen { after: usize },
    /// The projector: a LayerNorm of X, a block's rows as one, two products with the activation between: the image's rows.
    Project { norm: [String; 2], up: [String; 2], down: [String; 2], hidden: usize, act: Act, eps: f32 },
}

/// The steps of the tower `t` whose tensors `roles` names: what the executor runs, in order. A tower the kernels do not take is refused in words
/// (`takes`).
pub fn lower(t: &TowerDesc, roles: &VisionRoles) -> Result<Vec<Step>> {
    takes(t)?;
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let PatchEmbed::LinearRms { eps } = t.embed;
    let mut steps = vec![Step::Embed { patch: own("patch")?, norm: own("embed_norm")?, eps }];
    for (l, layer) in t.layers.iter().enumerate() {
        let of = |r: &str| roles.tensor(Some(l), r).map(str::to_string);
        steps.push(Step::Norm { norm: of("norm_in")?, eps: layer.eps });
        steps.push(match layer.mixer {
            TowerMixer::Attention { heads, kv_heads, theta } => Step::Attention {
                qkv: [of("q")?, of("k")?, of("v")?],
                o: of("o")?,
                q_norm: of("q_norm")?,
                k_norm: of("k_norm")?,
                heads,
                kv_heads,
                theta,
                eps: layer.eps,
            },
            TowerMixer::GatedConv { kernel } => Step::Conv { inp: of("conv_in")?, taps: of("conv")?, out: of("conv_out")?, kernel },
        });
        steps.push(Step::Norm { norm: of("norm_ffn")?, eps: layer.eps });
        steps.push(Step::Mlp { gate_up: [of("gate")?, of("up")?], down: of("down")?, inter: layer.inter });
        steps.push(Step::Seen { after: l + 1 });
    }
    let p = &t.projector;
    steps.push(Step::Project {
        norm: [own("proj_norm")?, own("proj_norm_bias")?],
        up: [own("proj_up")?, own("proj_up_bias")?],
        down: [own("proj_down")?, own("proj_down_bias")?],
        hidden: p.hidden,
        act: p.act,
        eps: p.norm_eps,
    });
    Ok(steps)
}

/// Whether this engine's kernels run `t`: heads of up to 80 channels (a multiple of 4), every product's widths multiples of 128, kernels of an odd
/// side up to 7, a projector with its biases and a GELU, RGB patches; else why not, in words.
pub fn takes(t: &TowerDesc) -> Result<()> {
    let h = t.hidden;
    let mut widths = vec![h, t.patches.dim(), h * t.patches.merge * t.patches.merge, t.projector.hidden, t.projector.out];
    for (l, layer) in t.layers.iter().enumerate() {
        widths.extend([layer.inter, 2 * layer.inter]);
        match layer.mixer {
            TowerMixer::Attention { heads, kv_heads, .. } => {
                let hd = if heads > 0 { h / heads } else { 0 };
                if heads == 0 || kv_heads == 0 || heads * hd != h || heads % kv_heads != 0 || hd > MAX_HEAD || hd % 4 != 0 {
                    return err(format!(
                        "a vision tower whose layer {l} has {heads} heads to {kv_heads} over {h}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 4"
                    ));
                }
                widths.push((heads + 2 * kv_heads) * hd);
            }
            TowerMixer::GatedConv { kernel } => {
                if kernel % 2 == 0 || kernel > MAX_KERNEL {
                    return err(format!("a vision tower whose layer {l} convolves {kernel} x {kernel} taps: the kernels take an odd side up to {MAX_KERNEL}"));
                }
                widths.push(3 * h);
            }
        }
    }
    if widths.iter().any(|&x| x == 0 || x % STEP != 0) {
        return err(format!("a vision tower whose products are {widths:?} wide: the engine's products take multiples of {STEP}"));
    }
    if !matches!(t.projector.act, Act::GeluTanh | Act::Gelu) || !t.projector.bias || t.patches.channels != 3 {
        return err(format!(
            "a vision tower whose projector is of {:?} (biases: {}) over patches of {} channels: not this engine's",
            t.projector.act, t.projector.bias, t.patches.channels
        ));
    }
    Ok(())
}

struct Kerns {
    rms: crate::kt::tw_rms,
    add: crate::kt::tw_add,
    gate: crate::kt::tw_gate,
    heads: crate::kt::tw_heads,
    conv: crate::kt::tw_conv,
    ln: crate::kt::vis_ln,
    bias: crate::kt::vis_bias,
    attn: crate::kt::vis_attn,
}

/// A lowered tower on the GPU: its steps, its tensors (by name: the file mapped, the offset, the bytes), its kernels.
pub struct Stages {
    pub t: TowerDesc,
    pub steps: Vec<Step>,
    src: HashMap<String, (Arc<Mapping>, usize, usize)>,
    k: Kerns,
}

/// The widest row a product writes or a step holds beside X and H, a patch.
fn wide(t: &TowerDesc) -> usize {
    let h = t.hidden;
    let layers = t.layers.iter().map(|l| match l.mixer {
        TowerMixer::Attention { heads, kv_heads, .. } => ((heads + 2 * kv_heads) * (h / heads)).max(2 * l.inter),
        TowerMixer::GatedConv { .. } => (3 * h).max(2 * l.inter),
    });
    let block = t.patches.merge * t.patches.merge;
    layers.fold(t.patches.dim().max(t.projector.hidden.div_ceil(block)), usize::max)
}

/// Elements of the weights' buffer: the largest step's tensors, each from a multiple of 256 bytes.
fn weight_elems(t: &TowerDesc) -> usize {
    let h = t.hidden;
    let m = h * t.patches.merge * t.patches.merge;
    let p = &t.projector;
    let own = (h * t.patches.dim() + h).max(2 * h + p.hidden * m + p.hidden + p.out * p.hidden + p.out);
    t.layers
        .iter()
        .map(|l| {
            let mix = match l.mixer {
                TowerMixer::Attention { heads, kv_heads, .. } => (heads + 2 * kv_heads) * (h / heads) * h + h * h + 2 * (h / heads),
                TowerMixer::GatedConv { kernel } => 3 * h * h + h * kernel * kernel + h * h,
            };
            mix.max(3 * l.inter * h) + h
        })
        .fold(own, usize::max)
}

impl Stages {
    /// The tower `t` of the checkpoint at `dir`, lowered, its tensors (`roles`) mapped, each checked for its type and its size (the shape the
    /// description says, `shapes`, where it says one).
    pub fn open(dir: &Path, t: &TowerDesc, roles: &VisionRoles, shapes: &std::collections::BTreeMap<String, Vec<usize>>, dev: &Dev) -> Result<Stages> {
        let steps = lower(t, roles)?;
        let ck = Checkpoint::open(dir).map_err(|e| Error(e.to_string()))?;
        let mut maps: HashMap<std::path::PathBuf, Arc<Mapping>> = HashMap::new();
        let mut src = HashMap::new();
        for (_, s) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(name) = s else { return err(format!("the vision tower's tensor {s:?}: not one tensor")) };
            let (f, x) = ck.get(name).ok_or_else(|| Error(format!("{}: no tensor {name} (the vision tower's)", dir.display())))?;
            let want = shapes.get(name).ok_or_else(|| Error(format!("the vision tower's {name}: the description says no shape")))?;
            let (have, wanted) = (x.shape.iter().product::<u64>(), want.iter().product::<usize>() as u64);
            if x.dtype != "BF16" || have != wanted || x.bytes != 2 * wanted {
                return err(format!("{name}: {} {:?}, where BF16 {want:?} is wanted", x.dtype, x.shape));
            }
            let map = match maps.get(&f.path) {
                Some(m) => m.clone(),
                None => {
                    let m = Arc::new(Mapping::open(&f.path)?);
                    maps.insert(f.path.clone(), m.clone());
                    m
                }
            };
            if (x.offset + x.bytes) as usize > map.len {
                return err(format!("{name}: past the end of {}", f.path.display()));
            }
            src.insert(name.clone(), (map, x.offset as usize, x.bytes as usize));
        }
        let attn = dev.typed::<crate::kt::vis_attn>()?;
        attn.allow_smem(ATTN_SMEM)?;
        let k = Kerns {
            rms: dev.typed()?,
            add: dev.typed()?,
            gate: dev.typed()?,
            heads: dev.typed()?,
            conv: dev.typed()?,
            ln: dev.typed()?,
            bias: dev.typed()?,
            attn,
        };
        Ok(Stages { t: t.clone(), steps, src, k })
    }

    /// GPU memory an image of `patches` patches takes while the tower `t` runs: the weights' buffer and the activations.
    pub fn bytes(t: &TowerDesc, patches: usize) -> usize {
        let h = t.hidden;
        let inter = t.layers.iter().map(|l| l.inter).max().unwrap_or(0);
        let heads = t.layers.iter().filter_map(|l| if let TowerMixer::Attention { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
        2 * weight_elems(t) + (64 << 10) + patches * (2 * (h.max(t.projector.out) + h + wide(t) + inter.max(h) + 3 * heads * MAX_HEAD) + 8) + (1 << 20)
    }

    /// The image's rows for the text: bf16 [tokens, out], its blocks in order.
    pub fn run(&self, dev: &Dev, kern: &Kern, img: &Image) -> Result<Vec<u16>> {
        self.run_seen(dev, kern, img, None)
    }

    /// `run`, with `seen` (a check's) given the patches' rows (bf16 [patches, hidden]) after the patch stage (stage 0) and after each layer (stage l + 1).
    pub fn run_seen(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let t = &self.t;
        let (hid, mg, pd) = (t.hidden, t.patches.merge, t.patches.dim());
        let n = img.gh * img.gw;
        if img.merge != mg || img.patches.len() != n * pd || n == 0 || img.gh % mg != 0 || img.gw % mg != 0 {
            return err("an image whose patches are not its grid's, or not this tower's");
        }
        let s = dev.stream;
        let inter = t.layers.iter().map(|l| l.inter).max().unwrap_or(0);
        let heads_most = t.layers.iter().filter_map(|l| if let TowerMixer::Attention { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
        let wb = Buf::new(2 * weight_elems(t) + (64 << 10))?;
        let (x, h) = (Buf::new(n * hid.max(t.projector.out) * 2)?, Buf::new(n * hid * 2)?);
        let (big, mid) = (Buf::new(n * wide(t) * 2)?, Buf::new(n * inter.max(hid) * 2)?);
        let qkv: Vec<Buf> = (0..3).map(|_| Buf::new((heads_most * n * MAX_HEAD * 2).max(2))).collect::<Result<_>>()?;
        // each patch's (row, column) in the image, in its blocks' order
        let pos: Vec<i32> = crate::runtime::reference::tower::places(img.gh, img.gw, mg).into_iter().flat_map(|(r, c)| [r as i32, c as i32]).collect();
        let pos_b = Buf::new(pos.len() * 4)?;
        let (ni, ci) = (n as i32, hid as i32);
        let grid = |total: usize| [(total as u64).div_ceil(256).min(8192) as u32, 1, 1];
        let rows = [n as u32, 1, 1];
        // (a step's tensors at fixed places in the weights' buffer, copied in for the step: `put` gives the next place)
        let at = std::cell::Cell::new(0usize);
        let put = |name: &str| -> Result<u64> {
            let (m, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
            let p = at.get();
            if p + bytes > wb.bytes {
                return err("the vision weights' buffer is too small");
            }
            at.set((p + bytes).next_multiple_of(256));
            // SAFETY: the mapped tensor's bytes (within its file, checked at `open`) into the weights' buffer at a place within it (checked above); the
            // copy has read them when it returns.
            unsafe { copy_h2d_async(wb.ptr + p as u64, (m.ptr as *const u8).add(*off) as *const _, *bytes, s)? };
            Ok(wb.ptr + p as u64)
        };
        // (tensors stacked by rows as one matrix: each begins where the one before ends, their bytes multiples of 256 or the last)
        let stack = |names: &[String]| -> Result<u64> {
            let first = put(&names[0])?;
            for (i, nm) in names.iter().enumerate().skip(1) {
                let before: usize = names[..i].iter().map(|x| self.src.get(x).map_or(0, |s| s.2)).sum();
                if put(nm)? != first + before as u64 {
                    return err(format!("the vision tower's {nm}: its rows do not follow the matrix's before it"));
                }
            }
            Ok(first)
        };
        let mut look = |stage: usize| -> Result<()> {
            let Some(f) = seen.as_mut() else { return Ok(()) };
            let mut r = vec![0u16; n * hid];
            dev.sync()?;
            x.read(0, &mut r)?;
            f(stage, r)
        };
        // SAFETY: the buffers above, of the sizes the kernels and products read and write (X and H [n, hidden], the wide buffer [n, the widest product's
        // row], the gated MLP's [n, the wider of inter and hidden], the heads' [heads, n, 80]); the host's vectors are read by the copies before they return; synchronized before a read.
        unsafe {
            copy_h2d_async(pos_b.ptr, pos.as_ptr() as *const _, pos.len() * 4, s)?;
            for step in &self.steps {
                at.set(0);
                match step {
                    Step::Embed { patch, norm, eps } => {
                        let (pw, nw) = (put(patch)?, put(norm)?);
                        copy_h2d_async(big.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
                        kern.gemm_fill(s, big.ptr, pw, h.ptr, ni, ci, pd as i32)?;
                        launch!(self.k.rms, rows, [256, 1, 1], s; h.ptr, nw, x.ptr, ci, *eps)?;
                        look(0)?;
                    }
                    Step::Norm { norm, eps } => {
                        let nw = put(norm)?;
                        launch!(self.k.rms, rows, [256, 1, 1], s; x.ptr, nw, h.ptr, ci, *eps)?;
                    }
                    Step::Attention { qkv: names, o, q_norm, k_norm, heads, kv_heads, theta, eps } => {
                        let hd = hid / heads;
                        let width = (heads + 2 * kv_heads) * hd;
                        let (w, ow, qn, kn) = (stack(names)?, put(o)?, put(q_norm)?, put(k_norm)?);
                        // the rotary's cos and sin of each row or column position on each of its head / 4 frequencies, fp32 as the reference makes them
                        let q4 = hd / 4;
                        let inv: Vec<f32> = (0..q4).map(|j| 1.0f32 / (*theta as f32).powf((2 * j) as f32 / (hd / 2) as f32)).collect();
                        let rot: Vec<f32> = (0..img.gh.max(img.gw))
                            .flat_map(|p| {
                                inv.iter().flat_map(move |&f| {
                                    let a = p as f32 * f;
                                    [a.cos(), a.sin()]
                                })
                            })
                            .collect();
                        let rot_b = Buf::new(rot.len() * 4)?;
                        copy_h2d_async(rot_b.ptr, rot.as_ptr() as *const _, rot.len() * 4, s)?;
                        kern.gemm_fill(s, h.ptr, w, big.ptr, ni, width as i32, ci)?;
                        launch!(self.k.heads, rows, [64, 1, 1], s; big.ptr, qn, kn, pos_b.ptr, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, ni, *heads as i32, *kv_heads as i32, hd as i32, *eps)?;
                        let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                        launch!(self.k.attn, [(n as u32).div_ceil(64), *heads as u32, 1], [128, 1, 1], smem ATTN_SMEM, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, ni, sl2, hd as i32)?;
                        kern.gemm_fill(s, h.ptr, ow, big.ptr, ni, ci, ci)?;
                        launch!(self.k.add, grid(n * hid), [256, 1, 1], s; x.ptr, big.ptr, (n * hid) as i64)?;
                        // (the stream's work done before the rotary's table is let go)
                        dev.sync()?;
                    }
                    Step::Conv { inp, taps, out, kernel } => {
                        let (iw, tw, ow) = (put(inp)?, put(taps)?, put(out)?);
                        kern.gemm_fill(s, h.ptr, iw, big.ptr, ni, 3 * ci, ci)?;
                        launch!(self.k.conv, rows, [256, 1, 1], s; big.ptr, tw, h.ptr, ci, img.gh as i32, img.gw as i32, mg as i32, *kernel as i32)?;
                        kern.gemm_fill(s, h.ptr, ow, mid.ptr, ni, ci, ci)?;
                        launch!(self.k.add, grid(n * hid), [256, 1, 1], s; x.ptr, mid.ptr, (n * hid) as i64)?;
                    }
                    Step::Mlp { gate_up, down, inter } => {
                        let (gw, dw) = (stack(gate_up)?, put(down)?);
                        kern.gemm_fill(s, h.ptr, gw, big.ptr, ni, 2 * *inter as i32, ci)?;
                        launch!(self.k.gate, grid(n * inter), [256, 1, 1], s; big.ptr, mid.ptr, *inter as i32, (n * inter) as i64)?;
                        kern.gemm_fill(s, mid.ptr, dw, h.ptr, ni, ci, *inter as i32)?;
                        launch!(self.k.add, grid(n * hid), [256, 1, 1], s; x.ptr, h.ptr, (n * hid) as i64)?;
                    }
                    Step::Seen { after } => look(*after)?,
                    Step::Project { norm, up, down, hidden, act, eps } => {
                        let (m, mw, out) = (n / (mg * mg), hid * mg * mg, t.projector.out);
                        let (nw, nb, uw, ub, dw, db) = (put(&norm[0])?, put(&norm[1])?, put(&up[0])?, put(&up[1])?, put(&down[0])?, put(&down[1])?);
                        let code = if *act == Act::GeluTanh { 1i32 } else { 2i32 };
                        launch!(self.k.ln, rows, [256, 1, 1], s; x.ptr, nw, nb, h.ptr, ci, *eps)?;
                        kern.gemm_fill(s, h.ptr, uw, big.ptr, m as i32, *hidden as i32, mw as i32)?;
                        launch!(self.k.bias, grid(m * hidden), [256, 1, 1], s; big.ptr, ub, 0u64, *hidden as i32, code, (m * hidden) as i64)?;
                        kern.gemm_fill(s, big.ptr, dw, x.ptr, m as i32, out as i32, *hidden as i32)?;
                        launch!(self.k.bias, grid(m * out), [256, 1, 1], s; x.ptr, db, 0u64, out as i32, 0i32, (m * out) as i64)?;
                    }
                }
            }
        }
        dev.sync()?;
        let mut out = vec![0u16; img.tokens() * t.projector.out];
        x.read(0, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::{ImagePositions, Patches, Projector, Splice, TowerLayer};

    fn tower() -> TowerDesc {
        let conv = TowerLayer { mixer: TowerMixer::GatedConv { kernel: 3 }, inter: 256, eps: 1e-5 };
        let attn = TowerLayer { mixer: TowerMixer::Attention { heads: 2, kv_heads: 1, theta: 1e6 }, inter: 256, eps: 1e-5 };
        TowerDesc {
            patches: Patches { channels: 3, patch: 8, frames: 2, merge: 2 },
            hidden: 128,
            embed: PatchEmbed::LinearRms { eps: 1e-5 },
            layers: vec![conv, attn],
            projector: Projector { norm_eps: 1e-6, hidden: 256, act: Act::Gelu, out: 512, bias: true },
            splice: Splice { image_token: 9, place: "<i>", positions: ImagePositions::Sequence },
        }
    }

    fn roles(t: &TowerDesc) -> VisionRoles {
        use crate::runtime::names::{part, roles};
        let mut own = roles(part::TOWER, "t", 0, |_| true);
        own.extend(roles(part::TOWER_PROJECTOR, "p", 0, |_| true));
        let blocks = t
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let at = format!("t.layers.{l}");
                let mut r = roles(part::TOWER_LAYER, &at, 0, |_| true);
                r.extend(roles(if matches!(layer.mixer, TowerMixer::Attention { .. }) { part::TOWER_ATTENTION } else { part::TOWER_CONV }, &at, 0, |_| true));
                r
            })
            .collect();
        VisionRoles { own, blocks }
    }

    /// A tower lowers to its stages in order: the patch stage, each layer's norm, mixer, norm and MLP with the place a check reads after it, the
    /// projector; each step names the layer's own tensors, a product's rows stacked in the order its kernel reads them.
    #[test]
    fn a_tower_lowers_to_its_steps() {
        let t = tower();
        let steps = lower(&t, &roles(&t)).unwrap();
        assert_eq!(steps.len(), 1 + 5 * 2 + 1);
        assert_eq!(steps[0], Step::Embed { patch: "t.patchifier.weight".into(), norm: "t.embedding_norm.weight".into(), eps: 1e-5 });
        assert_eq!(steps[1], Step::Norm { norm: "t.layers.0.operator_norm.weight".into(), eps: 1e-5 });
        assert!(matches!(&steps[2], Step::Conv { inp, kernel: 3, .. } if inp == "t.layers.0.conv.in_proj.weight"));
        assert_eq!(
            steps[4],
            Step::Mlp {
                gate_up: ["t.layers.0.feed_forward.w1.weight".into(), "t.layers.0.feed_forward.w3.weight".into()],
                down: "t.layers.0.feed_forward.w2.weight".into(),
                inter: 256
            }
        );
        assert_eq!(steps[5], Step::Seen { after: 1 });
        let Step::Attention { qkv, heads: 2, kv_heads: 1, .. } = &steps[7] else { panic!("{:?}", steps[7]) };
        assert_eq!(qkv[1], "t.layers.1.self_attn.k_proj.weight");
        assert!(matches!(&steps[11], Step::Project { hidden: 256, act: Act::Gelu, up, .. } if up[1] == "p.linear_1.bias"));
    }

    /// What the kernels do not take is refused in words: a product whose width is no multiple of 128, a head wider than 80, an even kernel, a projector
    /// with no bias.
    #[test]
    fn a_tower_the_kernels_do_not_take_is_refused() {
        let t = tower();
        assert!(takes(&t).is_ok());
        let refused = |t: TowerDesc, word: &str| {
            let e = takes(&t).unwrap_err().msg;
            assert!(e.contains(word), "{e}");
        };
        refused(TowerDesc { hidden: 96, ..t.clone() }, "multiples of 128");
        let mut wide_head = t.clone();
        wide_head.layers[1].mixer = TowerMixer::Attention { heads: 1, kv_heads: 1, theta: 1e6 };
        refused(wide_head, "heads of up to 80");
        let mut even = t.clone();
        even.layers[0].mixer = TowerMixer::GatedConv { kernel: 4 };
        refused(even, "an odd side");
        refused(TowerDesc { projector: Projector { bias: false, ..t.projector }, ..t.clone() }, "not this engine's");
        // (the buffers hold what the steps write: the widest row is the gated MLP's two products)
        assert_eq!(wide(&t), 512);
        assert!(Stages::bytes(&t, 64) > 2 * weight_elems(&t));
    }
}
