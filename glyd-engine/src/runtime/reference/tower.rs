//! A vision tower of described stages (`kinds::TowerDesc`) on the CPU, written for clarity: an image's patches through the patch stage, the layers and
//! the projector, as the description says each. Its rounding points are a bf16 reader's (each tensor a release's own code makes is bf16), `Rounding::Once`:
//! each product (the f64 sum, a bias where there is one in f32, one rounding); an RMS norm's normed row and then its weight's product; a LayerNorm's
//! output; a gate's product; the convolution's sum; the rotary's output (in f32 from the bf16 q and k); the attention's probabilities for the values
//! (unnormalized, against the row's largest score; the sum that divides them f32) and its output; each activation; each residual sum.
//! `Rounding::F32`: none of them (the tower in f32 on the same weights: its noise floor).
//!
//! The image's patches are in its blocks' order (`kinds::Patches`), each patch's pixels as the patch product reads them (channel, frame, row, column);
//! the output is a row of the projector's `out` for each block, in the same order.

mod deep;
mod routes;
pub use deep::{line_table, square_table, DeepWeights};
pub use routes::{RouteWeights, RouterWeights};

use super::Libm;
use super::{act, bf16, dot, matvec, silu, softmax};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{bucket, Angles, DeepStem, PatchEmbed, Pick, Rounding, TowerDesc, TowerMixer, TowerOut};

/// A layer's mixer's weights (f32 values of the checkpoint's bf16).
enum Mix {
    Attention {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        o: Vec<f32>,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
        /// The q, k and v products' biases, stacked (`TowerMixer::Clamped`'s; else empty), and the output product's.
        qkv_bias: Vec<f32>,
        o_bias: Vec<f32>,
    },
    Conv {
        inp: Vec<f32>,
        taps: Vec<f32>,
        out: Vec<f32>,
    },
    /// A plain layer's, the whole of it (`TowerMixer::Plain`): the layer's own norms and MLP are then empty.
    Plain(Box<Plain>),
    /// The window merge's, the whole of it (`TowerMixer::WindowMerge`): its MLP's norm, products and biases are `Plain`'s, of the windows' rows.
    Merge(Box<Plain>),
    /// A windowed layer's, the whole of it (`TowerMixer::Windowed`), one's with layer scales (`TowerMixer::Scaled`), or Kimi-K3's or MiniMax-M3.1's
    /// (`TowerMixer::Slim`, `TowerMixer::Triaxial`): a plain layer's weights.
    Windowed(Box<Plain>),
}

/// A weight and its bias (empty: none).
type Wb = (Vec<f32>, Vec<f32>);

/// A plain layer's weights: its two LayerNorms, its attention's four products and its MLP's two, each with a bias (`TowerMixer::Slim`'s: two RMS norms
/// and products with none, each bias empty).
struct Plain {
    norm_in: Wb,
    q: Wb,
    k: Wb,
    v: Wb,
    o: Wb,
    norm_ffn: Wb,
    up: Wb,
    down: Wb,
    /// The numbers a channel its attention's output and its MLP's are taken times (`TowerMixer::Scaled`'s).
    scales: Option<[Vec<f32>; 2]>,
}

/// An attention of a window Q-Former: its three products, its output's product and the LayerNorm after its sum with its input.
struct Att {
    q: Wb,
    k: Wb,
    v: Wb,
    o: Wb,
    norm: Wb,
}

/// A window Q-Former projector's weights (`kinds::Windows`).
struct Window {
    norm: Wb,
    places: Vec<f32>,
    query: Vec<f32>,
    q_norm: Wb,
    own: Att,
    cross: Att,
    up: Wb,
    down: Wb,
    ffn_norm: Wb,
    out: Wb,
}

struct Layer {
    norm_in: Vec<f32>,
    norm_ffn: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    /// The MLP's biases (`TowerMixer::Clamped`'s: the gate's, the up's, the down's; else none) and its limit.
    mlp_bias: Option<[Vec<f32>; 3]>,
    limit: Option<f32>,
    /// The routed experts in the MLP's place (`TowerMixer::Fused`'s; then the three products above are empty).
    routed: Option<Box<Routed>>,
    mix: Mix,
}

/// A layer's routed experts (`kinds::TowerExperts`): the router's matrix, each expert's own number, each expert's gate, up and down products.
struct Routed {
    kind: crate::runtime::kinds::TowerExperts,
    router: Vec<f32>,
    bias: Vec<f32>,
    experts: Vec<[Vec<f32>; 3]>,
}

/// GLM-5.3's convolution and merger (`kinds::Downsample`): the 2 x 2 convolution read as a product and its bias, the merger's first product, its
/// LayerNorm, its gate's and up's products and its last.
struct GlmProj {
    merge: Wb,
    up: Vec<f32>,
    ln: Wb,
    gate: Vec<f32>,
    mid: Vec<f32>,
    down: Vec<f32>,
}

/// The tower's weights by its description's roles.
pub struct RefTower {
    pub t: TowerDesc,
    patch: Vec<f32>,
    /// The patch stage's second tensor: the RMS norm's weight, or the patch product's bias (`PatchEmbed::LinearTable`: its LayerNorm's weight).
    embed_norm: Vec<f32>,
    /// `PatchEmbed::LinearTable`'s LayerNorm's bias, or `PatchEmbed::BiasRms`'s product's (else empty).
    embed_bias: Vec<f32>,
    /// The learned rows of a tile's places (`PatchEmbed::BiasPositions`; else empty).
    pos: Vec<f32>,
    layers: Vec<Layer>,
    proj_norm: (Vec<f32>, Vec<f32>),
    /// The norm of a block's row before the projector's first product (`Projector::merged_norm`).
    proj_merged: Option<Wb>,
    /// The tower's own last norm before the projector's (`Projector::post_norm`).
    post_norm: Option<Wb>,
    proj_up: (Vec<f32>, Option<Vec<f32>>),
    /// The adapter's second product (`TowerOut::Adapter`: `proj_up` its first and `proj_down` the projection), or the merger's newline row
    /// (`TowerOut::Merger`), or the weight of the norm after the last product (`Projector::out_rms`); else empty.
    proj_mid: Vec<f32>,
    proj_down: (Vec<f32>, Option<Vec<f32>>),
    /// The window projectors, a tap each (`TowerOut::Windows`; else none, and the three tensors above are its MLP projector's).
    windows: Vec<Window>,
    /// The learned rows before an image's patches (`PatchEmbed::LinearCropTable`; else empty).
    prefix: Vec<f32>,
    /// GLM-5.3's convolution and merger (`TowerOut::Downsample`; `proj_norm` its RMS norm's weight).
    glm: Option<Box<GlmProj>>,
    /// The connector of routes and its router (`TowerOut::Routes`).
    routes: Option<Box<RouteWeights>>,
    /// Two products, each with its bias, before the others: Step 5's convolutions (`TowerOut::Convs`; `proj_down` the product after them), or a patch's
    /// own MLP (`TowerOut::Twofold`; `proj_up` and `proj_down` the block's).
    pair: Option<Box<[Wb; 2]>>,
    /// The tower before the layers and the product after them (`PatchEmbed::Deep`, `TowerOut::Beside`; the fields of the patch stage and the projector are then
    /// empty).
    deep: Option<Box<DeepWeights>>,
}

/// What `RefTower::run` gives: the rows of the image's tokens (f32 values, bf16 where the rounding is), and the patches' rows after the patch stage and
/// after each layer (a check holds each stage of an engine to the reference on the engine's own input: `RefTower::layer_at`, `project_at`). A tower of
/// window projectors: `out` is each tap's rows in turn (`RefTower::window_at`), a tile's in its row order, before an image's rows are packed.
pub struct TowerRows {
    pub out: Vec<f32>,
    pub embedded: Vec<f32>,
    pub after: Vec<Vec<f32>>,
}

impl RefTower {
    /// The tower `t` whose tensors `roles` names, read by `src` (a name to its shape and f32 values); each at the size the kind says.
    pub fn load(t: &TowerDesc, roles: &VisionRoles, src: &dyn Fn(&str) -> Option<(Vec<usize>, Vec<f32>)>) -> Result<RefTower> {
        let h = t.hidden;
        let get = |layer: Option<usize>, r: &str, size: usize| -> Result<Vec<f32>> {
            let n = roles.tensor(layer, r)?;
            let (s, x) = src(n).ok_or_else(|| Error(format!("the vision tower's {n}: not in the checkpoint")))?;
            if s.iter().product::<usize>() != size || x.len() != size {
                return err(format!("the vision tower's {n}: {s:?}, where {size} values are wanted"));
            }
            Ok(x)
        };
        let layers = t
            .layers
            .iter()
            .enumerate()
            .map(|(l, layer)| {
                let at = Some(l);
                let mix = match layer.mixer {
                    TowerMixer::Attention { heads, kv_heads, .. } => {
                        let (hd, kvw) = (h / heads, kv_heads * (h / heads));
                        Mix::Attention {
                            q: get(at, "q", h * h)?,
                            k: get(at, "k", kvw * h)?,
                            v: get(at, "v", kvw * h)?,
                            o: get(at, "o", h * h)?,
                            q_norm: get(at, "q_norm", hd)?,
                            k_norm: get(at, "k_norm", hd)?,
                            qkv_bias: Vec::new(),
                            o_bias: Vec::new(),
                        }
                    }
                    // (GLM-5.3's: q, k and v one product a third each, every product with a bias)
                    TowerMixer::Clamped { heads, .. } => {
                        let (qkv, b) = (get(at, "qkv", 3 * h * h)?, get(at, "qkv_bias", 3 * h)?);
                        Mix::Attention {
                            q: qkv[..h * h].to_vec(),
                            k: qkv[h * h..2 * h * h].to_vec(),
                            v: qkv[2 * h * h..].to_vec(),
                            o: get(at, "o", h * h)?,
                            q_norm: get(at, "q_norm", h / heads)?,
                            k_norm: get(at, "k_norm", h / heads)?,
                            qkv_bias: b,
                            o_bias: get(at, "o_bias", h)?,
                        }
                    }
                    // (dots3.note's: q, k and v one product a third each, no bias)
                    TowerMixer::Fused { heads, .. } => {
                        let qkv = get(at, "qkv", 3 * h * h)?;
                        Mix::Attention {
                            q: qkv[..h * h].to_vec(),
                            k: qkv[h * h..2 * h * h].to_vec(),
                            v: qkv[2 * h * h..].to_vec(),
                            o: get(at, "o", h * h)?,
                            q_norm: get(at, "q_norm", h / heads)?,
                            k_norm: get(at, "k_norm", h / heads)?,
                            qkv_bias: Vec::new(),
                            o_bias: Vec::new(),
                        }
                    }
                    // (Pixtral's: no norm of a head, as many key heads as query heads)
                    TowerMixer::Axial { .. } => Mix::Attention {
                        q: get(at, "q", h * h)?,
                        k: get(at, "k", h * h)?,
                        v: get(at, "v", h * h)?,
                        o: get(at, "o", h * h)?,
                        q_norm: Vec::new(),
                        k_norm: Vec::new(),
                        qkv_bias: Vec::new(),
                        o_bias: Vec::new(),
                    },
                    TowerMixer::GatedConv { kernel } => {
                        Mix::Conv { inp: get(at, "conv_in", 3 * h * h)?, taps: get(at, "conv", h * kernel * kernel)?, out: get(at, "conv_out", h * h)? }
                    }
                    TowerMixer::Plain { .. }
                    | TowerMixer::WindowMerge { .. }
                    | TowerMixer::Windowed { .. }
                    | TowerMixer::Scaled { .. }
                    | TowerMixer::Triaxial { .. }
                    | TowerMixer::Slim { .. } => {
                        // (the window merge's MLP reads a window's rows side by side)
                        let wide = match layer.mixer {
                            TowerMixer::WindowMerge { window, .. } => window * window * h,
                            _ => h,
                        };
                        // (Kimi-K3's: no bias anywhere, and heads together of a width of their own)
                        let (biased, own) = match layer.mixer {
                            TowerMixer::Slim { width, .. } => (false, width),
                            _ => (true, h),
                        };
                        let wb = |r: &str, rows: usize, cols: usize| -> Result<Wb> {
                            Ok((get(at, r, rows * cols)?, if biased { get(at, &format!("{r}_bias"), rows)? } else { Vec::new() }))
                        };
                        // (q, k and v three tensors, or one that holds the three a third each, RADIO's and Kimi-K3's)
                        let (q, k, v) = match roles.tensor(at, "qkv") {
                            Ok(_) => {
                                let (w, b) = wb("qkv", 3 * own, h)?;
                                let part = |i: usize| (w[i * own * h..(i + 1) * own * h].to_vec(), b.chunks(own).nth(i).unwrap_or(&[]).to_vec());
                                (part(0), part(1), part(2))
                            }
                            Err(_) => (wb("q", h, h)?, wb("k", h, h)?, wb("v", h, h)?),
                        };
                        let plain = Box::new(Plain {
                            norm_in: wb("norm_in", h, 1)?,
                            q,
                            k,
                            v,
                            o: wb("o", h, own)?,
                            norm_ffn: wb("norm_ffn", wide, 1)?,
                            up: wb("up", layer.inter, wide)?,
                            down: wb("down", h, layer.inter)?,
                            scales: match layer.mixer {
                                TowerMixer::Scaled { .. } => Some([get(at, "scale_in", h)?, get(at, "scale_ffn", h)?]),
                                _ => None,
                            },
                        });
                        return Ok(Layer {
                            norm_in: Vec::new(),
                            norm_ffn: Vec::new(),
                            gate: Vec::new(),
                            up: Vec::new(),
                            down: Vec::new(),
                            mlp_bias: None,
                            limit: None,
                            routed: None,
                            mix: match layer.mixer {
                                TowerMixer::WindowMerge { .. } => Mix::Merge(plain),
                                TowerMixer::Windowed { .. } | TowerMixer::Scaled { .. } | TowerMixer::Slim { .. } | TowerMixer::Triaxial { .. } => {
                                    Mix::Windowed(plain)
                                }
                                _ => Mix::Plain(plain),
                            },
                        });
                    }
                };
                let (mlp_bias, limit) = match layer.mixer {
                    TowerMixer::Clamped { limit, .. } => {
                        (Some([get(at, "gate_bias", layer.inter)?, get(at, "up_bias", layer.inter)?, get(at, "down_bias", h)?]), Some(limit))
                    }
                    _ => (None, None),
                };
                let mlp = |tail: &str| -> Result<[Vec<f32>; 3]> {
                    let of = |r: &str| get(at, &format!("{r}{tail}"), layer.inter * h);
                    Ok([of("gate")?, of("up")?, of("down")?])
                };
                let routed = match layer.mixer {
                    TowerMixer::Fused { experts: Some(kind), .. } => Some(Box::new(Routed {
                        kind,
                        router: get(at, "router", kind.count * h)?,
                        bias: get(at, "router_bias", kind.count)?,
                        experts: (0..kind.count).map(|e| mlp(&format!(".{e}"))).collect::<Result<_>>()?,
                    })),
                    _ => None,
                };
                let [gate, up, down] = if routed.is_some() { [Vec::new(), Vec::new(), Vec::new()] } else { mlp("")? };
                Ok(Layer { norm_in: get(at, "norm_in", h)?, norm_ffn: get(at, "norm_ffn", h)?, gate, up, down, mlp_bias, limit, routed, mix })
            })
            .collect::<Result<_>>()?;
        if let (PatchEmbed::Deep(s), TowerOut::Beside(o)) = (&t.embed, &t.projector) {
            let none = || (Vec::new(), Vec::new());
            return Ok(RefTower {
                t: t.clone(),
                patch: Vec::new(),
                embed_norm: Vec::new(),
                embed_bias: Vec::new(),
                pos: Vec::new(),
                layers,
                proj_norm: none(),
                proj_merged: None,
                post_norm: None,
                proj_up: (Vec::new(), None),
                proj_mid: Vec::new(),
                proj_down: (Vec::new(), None),
                windows: Vec::new(),
                prefix: Vec::new(),
                glm: None,
                routes: None,
                pair: None,
                deep: Some(Box::new(DeepWeights::load(s, t.patches.dim(), h, o.out, &|r, size| get(None, r, size))?)),
            });
        }
        let mut patch = get(None, "patch", h * t.patches.dim())?;
        // (MiniMax-M3.1's release holds it in f32 and its class reads it in bf16, as the rest)
        if let PatchEmbed::LinearNorm { .. } = t.embed {
            patch.iter_mut().for_each(|x| *x = bf16(*x));
        }
        let (embed_norm, pos, embed_bias) = match t.embed {
            PatchEmbed::LinearRms { .. } => (get(None, "embed_norm", h)?, Vec::new(), Vec::new()),
            // (dots3.note's: the norm's weight, and the product's bias)
            PatchEmbed::BiasRms { .. } => (get(None, "embed_norm", h)?, Vec::new(), get(None, "patch_bias", h)?),
            // (GLM-5.3's: the product's bias alone)
            PatchEmbed::LinearBias => (get(None, "patch_bias", h)?, Vec::new(), Vec::new()),
            PatchEmbed::BiasPositions { side } | PatchEmbed::BiasBuckets { side } | PatchEmbed::BiasSmooth { side } => {
                (get(None, "patch_bias", h)?, get(None, "pos", side * side * h)?, Vec::new())
            }
            // (MiniMax-M3.1's: the LayerNorm's two)
            PatchEmbed::LinearNorm { .. } => (get(None, "embed_norm", h)?, Vec::new(), get(None, "embed_norm_bias", h)?),
            // (Kimi-K3's: the table alone)
            PatchEmbed::LinearEdgeTable { side, eps: None, .. } => (Vec::new(), get(None, "pos", side * side * h)?, Vec::new()),
            PatchEmbed::LinearTable { side, .. } | PatchEmbed::LinearEdgeTable { side, .. } => {
                (get(None, "embed_norm", h)?, get(None, "pos", side * side * h)?, get(None, "embed_norm_bias", h)?)
            }
            // (Hy4's: the product's bias, and the table with the first row its class drops)
            PatchEmbed::BiasTable { side } => (get(None, "patch_bias", h)?, get(None, "pos", (side * side + 1) * h)?, Vec::new()),
            // (RADIO's: the table alone; its prefix's rows below)
            PatchEmbed::LinearCropTable { side, .. } => (Vec::new(), get(None, "pos", side * side * h)?, Vec::new()),
            PatchEmbed::Deep(_) => return err("a vision tower after a tower of its own whose rows go into the text by another way than beside its rows"),
        };
        let p = match &t.projector {
            TowerOut::Mlp(p) => p,
            TowerOut::Beside(_) => return err("a vision tower whose rows go into the text beside a tower's before it, and that has none"),
            TowerOut::Downsample(g) => {
                let (m, out) = (h * t.patches.merge * t.patches.merge, g.out);
                let glm = GlmProj {
                    merge: (get(None, "proj_merge", out * m)?, get(None, "proj_merge_bias", out)?),
                    up: get(None, "proj_up", out * out)?,
                    ln: (get(None, "proj_merged_norm", out)?, get(None, "proj_merged_norm_bias", out)?),
                    gate: get(None, "proj_gate", g.inter * out)?,
                    mid: get(None, "proj_mid", g.inter * out)?,
                    down: get(None, "proj_down", out * g.inter)?,
                };
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (get(None, "proj_norm", h)?, Vec::new()),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: (Vec::new(), None),
                    proj_mid: Vec::new(),
                    proj_down: (Vec::new(), None),
                    windows: Vec::new(),
                    prefix: Vec::new(),
                    glm: Some(Box::new(glm)),
                    routes: None,
                    pair: None,
                    deep: None,
                });
            }
            TowerOut::Routes(g) => {
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (Vec::new(), Vec::new()),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: (Vec::new(), None),
                    proj_mid: Vec::new(),
                    proj_down: (Vec::new(), None),
                    windows: Vec::new(),
                    prefix: Vec::new(),
                    glm: None,
                    routes: Some(Box::new(RouteWeights::load(g, h, &|r, size| get(None, r, size))?)),
                    pair: None,
                    deep: None,
                });
            }
            TowerOut::Convs(g) => {
                let wb = |r: &str, rows: usize, cols: usize| -> Result<Wb> { Ok((get(None, r, rows * cols)?, get(None, &format!("{r}_bias"), rows)?)) };
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (Vec::new(), Vec::new()),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: (Vec::new(), None),
                    proj_mid: Vec::new(),
                    proj_down: (get(None, "proj_down", g.out * g.wide)?, None),
                    windows: Vec::new(),
                    prefix: Vec::new(),
                    glm: None,
                    routes: None,
                    pair: Some(Box::new([wb("conv1", g.mid, 9 * h)?, wb("conv2", g.wide, 9 * g.mid)?])),
                    deep: None,
                });
            }
            TowerOut::Twofold(g) => {
                let wb = |r: &str, rows: usize, cols: usize| -> Result<Wb> { Ok((get(None, r, rows * cols)?, get(None, &format!("{r}_bias"), rows)?)) };
                let some = |(w, b): Wb| (w, Some(b));
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (Vec::new(), Vec::new()),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: some(wb("proj_up", g.hidden, g.out * t.patches.merge * t.patches.merge)?),
                    proj_mid: Vec::new(),
                    proj_down: some(wb("proj_down", g.out, g.hidden)?),
                    windows: Vec::new(),
                    prefix: Vec::new(),
                    glm: None,
                    routes: None,
                    pair: Some(Box::new([wb("each_up", g.hidden, h)?, wb("each_down", g.out, g.hidden)?])),
                    deep: None,
                });
            }
            TowerOut::Shuffle(g) => {
                let m = h * t.patches.merge * t.patches.merge;
                let pre = t.embed.prefix();
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: match g.norm_eps {
                        Some(_) => (get(None, "proj_norm", h)?, get(None, "proj_norm_bias", h)?),
                        None => (Vec::new(), Vec::new()),
                    },
                    proj_merged: Some((get(None, "proj_merged_norm", m)?, Vec::new())),
                    post_norm: None,
                    proj_up: (get(None, "proj_up", g.hidden * m)?, None),
                    proj_mid: Vec::new(),
                    proj_down: (get(None, "proj_down", g.out * g.hidden)?, None),
                    windows: Vec::new(),
                    prefix: if pre > 0 { get(None, "prefix", pre * h)? } else { Vec::new() },
                    glm: None,
                    routes: None,
                    pair: None,
                    deep: None,
                });
            }
            TowerOut::Merger(g) => {
                let m = h * t.patches.merge * t.patches.merge;
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (get(None, "proj_norm", h)?, Vec::new()),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: (get(None, "proj_up", g.hidden * m)?, Some(get(None, "proj_up_bias", g.hidden)?)),
                    proj_mid: get(None, "newline", g.out)?,
                    proj_down: (get(None, "proj_down", g.out * g.hidden)?, Some(get(None, "proj_down_bias", g.out)?)),
                    windows: Vec::new(),
                    prefix: Vec::new(),
                    glm: None,
                    routes: None,
                    pair: None,
                    deep: None,
                });
            }
            TowerOut::Adapter(a) => {
                let m = h * t.patches.merge * t.patches.merge;
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (get(None, "proj_norm", h)?, get(None, "proj_norm_bias", h)?),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: (get(None, "proj_up", a.hidden * m)?, None),
                    proj_mid: get(None, "proj_mid", a.hidden * a.hidden)?,
                    proj_down: (get(None, "proj_down", a.out * a.hidden)?, None),
                    windows: Vec::new(),
                    prefix: Vec::new(),
                    glm: None,
                    routes: None,
                    pair: None,
                    deep: None,
                });
            }
            TowerOut::Windows(w) => {
                let windows = (0..w.taps.len())
                    .map(|k| {
                        let wb = |r: &str, rows: usize, cols: usize| -> Result<Wb> {
                            Ok((get(None, &format!("p{k}.{r}"), rows * cols)?, get(None, &format!("p{k}.{r}_bias"), rows)?))
                        };
                        let att = |a: &str| -> Result<Att> {
                            Ok(Att {
                                q: wb(&format!("{a}_q"), h, h)?,
                                k: wb(&format!("{a}_k"), h, h)?,
                                v: wb(&format!("{a}_v"), h, h)?,
                                o: wb(&format!("{a}_o"), h, h)?,
                                norm: wb(&format!("{a}_norm"), h, 1)?,
                            })
                        };
                        Ok(Window {
                            norm: wb("norm", h, 1)?,
                            places: get(None, &format!("p{k}.places"), w.window * w.window * h)?,
                            query: get(None, &format!("p{k}.query"), w.queries * w.queries * h)?,
                            q_norm: wb("q_norm", h, 1)?,
                            own: att("self")?,
                            cross: att("cross")?,
                            up: wb("up", w.inter, h)?,
                            down: wb("down", h, w.inter)?,
                            ffn_norm: wb("ffn_norm", h, 1)?,
                            out: wb("out", w.out, h)?,
                        })
                    })
                    .collect::<Result<_>>()?;
                let none = || (Vec::new(), None);
                return Ok(RefTower {
                    t: t.clone(),
                    patch,
                    embed_norm,
                    embed_bias,
                    pos,
                    layers,
                    proj_norm: (Vec::new(), Vec::new()),
                    proj_merged: None,
                    post_norm: None,
                    proj_up: none(),
                    proj_mid: Vec::new(),
                    proj_down: none(),
                    windows,
                    prefix: Vec::new(),
                    glm: None,
                    routes: None,
                    pair: None,
                    deep: None,
                });
            }
        };
        let m = h * t.patches.merge * t.patches.merge;
        let bias = |r: &str, size: usize| -> Result<Option<Vec<f32>>> {
            if p.bias {
                get(None, r, size).map(Some)
            } else {
                Ok(None)
            }
        };
        let proj_merged = match p.merged_norm {
            Some(_) => Some((get(None, "proj_merged_norm", m)?, get(None, "proj_merged_norm_bias", m)?)),
            None => None,
        };
        // (Mistral 3's: an RMS norm's weight alone, the merging product into the tower's width (kept as `proj_mid`), the first product from it)
        if p.merging {
            return Ok(RefTower {
                t: t.clone(),
                patch,
                embed_norm,
                embed_bias,
                pos,
                layers,
                proj_norm: (get(None, "proj_norm", h)?, Vec::new()),
                proj_merged: None,
                post_norm: None,
                proj_up: (get(None, "proj_up", p.hidden * h)?, bias("proj_up_bias", p.hidden)?),
                proj_mid: get(None, "proj_merge", h * m)?,
                proj_down: (get(None, "proj_down", p.out * p.hidden)?, bias("proj_down_bias", p.out)?),
                windows: Vec::new(),
                prefix: Vec::new(),
                glm: None,
                routes: None,
                pair: None,
                deep: None,
            });
        }
        Ok(RefTower {
            t: t.clone(),
            patch,
            embed_norm,
            embed_bias,
            pos,
            layers,
            proj_norm: if p.bare { (Vec::new(), Vec::new()) } else { (get(None, "proj_norm", h)?, get(None, "proj_norm_bias", h)?) },
            proj_merged,
            post_norm: match p.post_norm {
                Some(_) => Some((get(None, "post_norm", h)?, get(None, "post_norm_bias", h)?)),
                // (dots3.note's: an RMS norm's weight alone)
                None if p.post_rms.is_some() => Some((get(None, "post_norm", h)?, Vec::new())),
                None => None,
            },
            proj_up: (get(None, "proj_up", p.hidden * m)?, bias("proj_up_bias", p.hidden)?),
            proj_mid: if p.out_rms.is_some() { get(None, "out_norm", p.out)? } else { Vec::new() },
            proj_down: (get(None, "proj_down", p.out * p.hidden)?, bias("proj_down_bias", p.out)?),
            windows: Vec::new(),
            // (Inkling 2's class row: its two learned rows, one after the other)
            prefix: match t.embed {
                PatchEmbed::LinearEdgeTable { class: true, .. } => [get(None, "class", h)?, get(None, "class_pos", h)?].concat(),
                _ => Vec::new(),
            },
            glm: None,
            routes: None,
            pair: None,
            deep: None,
        })
    }

    /// The patch stage: the patches' rows (`patches`: [n, a patch's pixels]) after it, rounded at `r`'s points.
    pub fn embed_at(&self, patches: &[f32], r: Rounding) -> Vec<f32> {
        let n = patches.len() / self.t.patches.dim();
        self.embed_crops(patches, &[(n, 1)], r).unwrap_or_default()
    }

    /// The patch stage on an image of crops (`crops`: each crop's patches, rows and columns, one crop after another, each in the cut of
    /// `kinds::Slices`; for the other patch stages one crop of all the patches): the patches' rows after it, rounded at `r`'s points.
    pub fn embed_crops(&self, patches: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<Vec<f32>> {
        let (pd, h) = (self.t.patches.dim(), self.t.hidden);
        // (Step 5's: each crop an image of its own to the resized table)
        if self.t.crops.is_some() {
            return self.each(crops, patches, pd, |part, gh, gw| self.embed_grid(part, gh, gw, r));
        }
        let n = patches.len() / pd;
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        // (each patch's row of the learned table: its place in its tile, or its bucketed place in its crop)
        let table: Vec<usize> = match self.t.embed {
            PatchEmbed::LinearRms { eps } => {
                return Ok(rows(n, |i| rms(&product(&self.patch, None, &patches[i * pd..(i + 1) * pd], r), &self.embed_norm, eps, r)).concat())
            }
            PatchEmbed::BiasRms { eps } => {
                let bias = Some(&self.embed_bias[..]);
                return Ok(rows(n, |i| rms(&product(&self.patch, bias, &patches[i * pd..(i + 1) * pd], r), &self.embed_norm, eps, r)).concat());
            }
            PatchEmbed::LinearNorm { eps } => {
                let wb = (self.embed_norm.clone(), self.embed_bias.clone());
                return Ok(rows(n, |i| layer_norm(&product(&self.patch, None, &patches[i * pd..(i + 1) * pd], r), &wb, eps, r)).concat());
            }
            PatchEmbed::LinearBias => return Ok(rows(n, |i| product(&self.patch, Some(&self.embed_norm), &patches[i * pd..(i + 1) * pd], r)).concat()),
            PatchEmbed::LinearTable { .. }
            | PatchEmbed::BiasTable { .. }
            | PatchEmbed::BiasSmooth { .. }
            | PatchEmbed::LinearEdgeTable { .. }
            | PatchEmbed::LinearCropTable { .. } => return err("a patch stage of a resampled table: its image's grid is wanted (`embed_grid`)"),
            PatchEmbed::Deep(_) => return err("a patch stage of a tower before the layers: its squares are wanted (`stem_at`, `deep_embed`)"),
            PatchEmbed::BiasPositions { side } => (0..n).map(|i| i % (side * side)).collect(),
            PatchEmbed::BiasBuckets { side } => {
                let cell = self.cell();
                crops
                    .iter()
                    .flat_map(|&(gh, gw)| {
                        crate::vision::slice_places(gh, gw, cell).into_iter().map(move |(row, col)| bucket(row, gh, side) * side + bucket(col, gw, side))
                    })
                    .collect()
            }
        };
        if table.len() != n || patches.len() != n * pd {
            return err(format!("{} values of patches of {pd} for crops of {crops:?}", patches.len()));
        }
        Ok(rows(n, |i| {
            let at = table[i] * h;
            let e = product(&self.patch, Some(&self.embed_norm), &patches[i * pd..(i + 1) * pd], r);
            e.iter().zip(&self.pos[at..at + h]).map(|(&e, &p)| rd(e + p)).collect()
        })
        .concat())
    }

    /// The patch stage of `PatchEmbed::LinearTable` on an image of `gh` x `gw` patches (`patches`: [n, a patch's pixels], in its blocks' order): each
    /// patch's product (no bias, rounded), plus the table's four taps of its place (`kinds::table_taps`: their weighted sum in f32, rounded), the sum
    /// rounded, then the LayerNorm with its bias; rounded at `r`'s points.
    /// Hy4's (`PatchEmbed::BiasTable`): each patch's product with its bias (rounded), plus the resized table's four taps (`kinds::scaled_taps`: their
    /// weighted sum in f32, rounded), the sum rounded; no norm. SigLIP 2's (`PatchEmbed::BiasSmooth`): the same with the smoothed resize's taps
    /// (`kinds::smooth_taps`).
    /// RADIO's (`PatchEmbed::LinearCropTable`): each patch's product (no bias, rounded), plus the table resized and cut (`kinds::crop_taps`: the four
    /// taps' weighted sum in f32, rounded), the sum rounded; the prefix's learned rows before the patches' rows.
    /// Inkling 2's (`PatchEmbed::LinearEdgeTable`): `LinearTable`'s with the taps of `kinds::edge_taps`, the class row (its two learned rows' sum,
    /// rounded) before the patches' rows where it has one, the LayerNorm over every row.
    pub fn embed_grid(&self, patches: &[f32], gh: usize, gw: usize, r: Rounding) -> Result<Vec<f32>> {
        let (pd, h) = (self.t.patches.dim(), self.t.hidden);
        if let PatchEmbed::LinearCropTable { side, .. } = self.t.embed {
            let n = gh * gw;
            if patches.len() != n * pd {
                return err(format!("{} values of patches of {pd} for {gh} x {gw} patches", patches.len()));
            }
            let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
            let rc = places(gh, gw, self.t.patches.merge);
            let rows_of = rows(n, |i| {
                let (row, col) = rc[i];
                let taps = crate::runtime::kinds::crop_taps(row, col, gh, gw, side);
                let e = product(&self.patch, None, &patches[i * pd..(i + 1) * pd], r);
                (0..h).map(|c| rd(e[c] + rd(taps.iter().fold(0f32, |a, &(at, w)| a + self.pos[at * h + c] * w)))).collect()
            });
            return Ok(self.prefix.iter().copied().chain(rows_of.concat()).collect());
        }
        if let PatchEmbed::BiasTable { side } | PatchEmbed::BiasSmooth { side } = self.t.embed {
            let smooth = matches!(self.t.embed, PatchEmbed::BiasSmooth { .. });
            let n = gh * gw;
            if patches.len() != n * pd {
                return err(format!("{} values of patches of {pd} for {gh} x {gw} patches", patches.len()));
            }
            let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
            let rc = places(gh, gw, self.t.patches.merge);
            return Ok(rows(n, |i| {
                let (row, col) = rc[i];
                let taps = match smooth {
                    true => crate::runtime::kinds::smooth_taps(row, col, gh, gw, side),
                    false => crate::runtime::kinds::scaled_taps(row, col, gh, gw, side).to_vec(),
                };
                let e = product(&self.patch, Some(&self.embed_norm), &patches[i * pd..(i + 1) * pd], r);
                (0..h).map(|c| rd(e[c] + rd(taps.iter().fold(0f32, |a, &(at, w)| a + self.pos[at * h + c] * w)))).collect()
            })
            .concat());
        }
        let (side, eps, edge) = match self.t.embed {
            PatchEmbed::LinearTable { side, eps } => (side, Some(eps), false),
            PatchEmbed::LinearEdgeTable { side, eps, .. } => (side, eps, true),
            _ => return err("not a patch stage of a resampled table"),
        };
        let n = gh * gw;
        if patches.len() != n * pd {
            return err(format!("{} values of patches of {pd} for {gh} x {gw} patches", patches.len()));
        }
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let rc = places(gh, gw, self.t.patches.merge);
        let wb = (self.embed_norm.clone(), self.embed_bias.clone());
        // (the stage's LayerNorm, where it has one)
        let normed = |x: Vec<f32>| match eps {
            Some(eps) => layer_norm(&x, &wb, eps, r),
            None => x,
        };
        let class: Vec<f32> = match self.t.embed.prefix() {
            0 => Vec::new(),
            _ => normed(self.prefix[..h].iter().zip(&self.prefix[h..]).map(|(&a, &b)| rd(a + b)).collect()),
        };
        let patches = rows(n, |i| {
            let (row, col) = rc[i];
            let taps = match edge {
                true => crate::runtime::kinds::edge_taps(row, col, gh, gw, side),
                false => crate::runtime::kinds::table_taps(row, col, gh, gw, side),
            };
            let e = product(&self.patch, None, &patches[i * pd..(i + 1) * pd], r);
            let summed: Vec<f32> = (0..h)
                .map(|c| {
                    let p = taps.iter().fold(0f32, |a, &(at, w)| a + self.pos[at * h + c] * w);
                    rd(e[c] + rd(p))
                })
                .collect();
            normed(summed)
        });
        Ok(class.into_iter().chain(patches.concat()).collect())
    }

    /// `f` of each crop's rows of `x` ([patches, wide], a crop after a crop) with its patches' rows and columns, one after another.
    fn each(&self, crops: &[(usize, usize)], x: &[f32], wide: usize, f: impl Fn(&[f32], usize, usize) -> Result<Vec<f32>>) -> Result<Vec<f32>> {
        if crops.iter().map(|&(gh, gw)| gh * gw).sum::<usize>() * wide != x.len() {
            return err(format!("{} values for crops of {crops:?} patches of {wide}", x.len()));
        }
        let (mut out, mut at) = (Vec::new(), 0);
        for &(gh, gw) in crops {
            let n = gh * gw * wide;
            out.extend(f(&x[at..at + n], gh, gw)?);
            at += n;
        }
        Ok(out)
    }

    /// The rows of an image of crops through the projector (`project_grid`), a crop after a crop.
    pub fn project_crops(&self, x: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<Vec<f32>> {
        match self.t.crops {
            Some(_) => self.each(crops, x, self.t.hidden, |part, _, gw| Ok(self.project_grid(part, gw, r))),
            None => Ok(self.project_at(x, r)),
        }
    }

    /// A token's patches a side of a tower of slices (`kinds::Slices::cell`; 4 where the description says no slices, the first tower of slices'), or
    /// of a tower of crops, its blocks'.
    fn cell(&self) -> usize {
        if self.t.crops.is_some() {
            return self.t.patches.merge;
        }
        self.t.slices.as_ref().map_or(DeepStem::CELL, |s| s.cell(self.t.patches.patch))
    }

    /// An image of crops (`crops`, each its patches' rows and columns; `patches`: bf16 values [patches, patch dim], a crop after a crop, each in the cut
    /// of `kinds::Slices`) through the tower of slices, rounded at `r`'s points: each crop's rows after the projector one crop after another (a crop's
    /// in its blocks' row order).
    pub fn run_crops(&self, patches: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<TowerRows> {
        let cell = self.cell();
        if crops.iter().any(|&(gh, gw)| gh == 0 || gw == 0 || gh % cell != 0 || gw % cell != 0) {
            return err(format!("crops of {crops:?} patches, where a tower of slices takes whole blocks of {cell} x {cell}"));
        }
        if self.deep.is_some() {
            return self.run_deep(patches, crops, r);
        }
        let mut x = self.embed_crops(patches, crops, r)?;
        let embedded = x.clone();
        let mut after = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            x = self.layer_at_crops(l, &x, crops, r)?;
            after.push(x.clone());
        }
        Ok(TowerRows { out: self.project_crops(&x, crops, r)?, embedded, after })
    }

    /// Layer `l` of a tower of slices or crops on the patches' rows `x` of an image of `crops` (each crop's patches at the patch stage, rows and columns; the
    /// rows as the layers before it left them, a window merge's grid the smaller), rounded at `r`'s points: its rows after it.
    pub fn layer_at_crops(&self, l: usize, x: &[f32], crops: &[(usize, usize)], r: Rounding) -> Result<Vec<f32>> {
        let layer = self.layers.get(l).ok_or_else(|| Error(format!("the tower has no layer {l}")))?;
        let k = if l == 0 { 1 } else { self.t.shrunk_after(l - 1) };
        let units: Vec<usize> = match self.t.embed.deep() {
            Some(_) => crops.iter().map(|&(gh, gw)| (gh / DeepStem::CELL) * (gw / DeepStem::CELL) + self.t.embed.prefix()).collect(),
            None => crops.iter().map(|&(gh, gw)| (gh / k) * (gw / k)).collect(),
        };
        if units.iter().sum::<usize>() * self.t.hidden != x.len() {
            return err(format!("{} values for crops of {crops:?} patches a {k}th a side", x.len()));
        }
        match &layer.mix {
            Mix::Plain(p) => self.plain_at(p, self.t.layers[l], x, &units, r),
            Mix::Merge(p) => self.merge_at(p, self.t.layers[l], x, r),
            Mix::Windowed(p) => self.each(crops, x, self.t.hidden, |part, gh, gw| self.windowed_at(p, self.t.layers[l], part, gh, gw, r)),
            _ => err(format!("the tower's layer {l} is not a layer of a tower of slices")),
        }
    }

    /// The window merge (`TowerMixer::WindowMerge`) on the rows `x`, each window's rows consecutive: the attention within each window, then each
    /// window one row, its mean plus the MLP of its rows side by side. The attention's rounding points are a plain layer's.
    fn merge_at(&self, p: &Plain, kind: crate::runtime::kinds::TowerLayer, x: &[f32], r: Rounding) -> Result<Vec<f32>> {
        let h = self.t.hidden;
        let TowerMixer::WindowMerge { heads, window, act: a } = kind.mixer else { return err("not a window merge") };
        let w = window * window;
        if x.len() % (w * h) != 0 {
            return err(format!("{} values, where whole windows of {w} rows of {h} are wanted", x.len()));
        }
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let x1 = self.attend(p, heads, kind.eps, x, &vec![w; x.len() / (w * h)], r);
        Ok(rows(x1.len() / w, |i| {
            let flat: Vec<f32> = x1[i * w..(i + 1) * w].concat();
            let mean: Vec<f32> = (0..h).map(|d| rd(x1[i * w..(i + 1) * w].iter().map(|row| row[d]).sum::<f32>() / w as f32)).collect();
            let up: Vec<f32> = product(&p.up.0, Some(&p.up.1), &layer_norm(&flat, &p.norm_ffn, kind.eps, r), r).iter().map(|&u| rd(act(a, u))).collect();
            product(&p.down.0, Some(&p.down.1), &up, r).iter().zip(&mean).map(|(&d, &m)| rd(m + d)).collect()
        })
        .concat())
    }

    /// The image of `gh` x `gw` patches (`patches`: bf16 values [gh gw, patch dim] in its blocks' order) through the tower, rounded at `r`'s points.
    pub fn run(&self, patches: &[f32], gh: usize, gw: usize, r: Rounding) -> Result<TowerRows> {
        let t = &self.t;
        let (n, pd, mg) = (gh * gw, t.patches.dim(), t.patches.merge);
        if gh % mg != 0 || gw % mg != 0 || patches.len() != n * pd || n == 0 {
            return err(format!("an image of {gh} x {gw} patches and {} values, where the tower takes whole blocks of {mg} x {mg}", patches.len()));
        }
        let mut x: Vec<f32> = match t.embed {
            PatchEmbed::LinearTable { .. }
            | PatchEmbed::BiasTable { .. }
            | PatchEmbed::BiasSmooth { .. }
            | PatchEmbed::LinearEdgeTable { .. }
            | PatchEmbed::LinearCropTable { .. } => self.embed_grid(patches, gh, gw, r)?,
            _ => self.embed_at(patches, r),
        };
        let embedded = x.clone();
        let mut after = Vec::with_capacity(self.layers.len());
        for l in 0..self.layers.len() {
            x = self.layer_at(l, &x, gh, gw, r)?;
            after.push(x.clone());
        }
        let out = match &t.projector {
            TowerOut::Mlp(_)
            | TowerOut::Adapter(_)
            | TowerOut::Merger(_)
            | TowerOut::Shuffle(_)
            | TowerOut::Downsample(_)
            | TowerOut::Convs(_)
            | TowerOut::Twofold(_) => self.project_grid(&x, gw, r),
            TowerOut::Routes(_) => self.routed(&after, &embedded, None, r)?,
            TowerOut::Beside(_) => return err("a tower after a tower of its own reads squares (`run_crops`)"),
            TowerOut::Windows(w) => {
                let mut out = Vec::new();
                for (k, tap) in w.taps.iter().enumerate() {
                    out.extend(self.window_at(k, if tap.after == 0 { &embedded } else { &after[tap.after - 1] }, r)?);
                }
                out
            }
        };
        Ok(TowerRows { out, embedded, after })
    }

    /// Window projector `k` (`kinds::Windows`) on the tiles' rows `x` ([tiles side side, hidden], a tile after a tile, each in row order), rounded at
    /// `r`'s points: its rows ([tiles per per, out], per the queries a side of a tile, a tile's in row order). The attention's rounding points are
    /// the release's own operations': the scores (their scale, a division by a power of two where a head is 64, exact), the probabilities, the sum.
    pub fn window_at(&self, k: usize, x: &[f32], r: Rounding) -> Result<Vec<f32>> {
        let (t, h) = (&self.t, self.t.hidden);
        let (TowerOut::Windows(w), PatchEmbed::BiasPositions { side }) = (&t.projector, t.embed) else { return err("the tower has no window projectors") };
        let (p, tap) = (self.windows.get(k).ok_or_else(|| Error(format!("the tower has no window projector {k}")))?, w.taps[k]);
        let (tile, win, qs) = (side * side, w.window, w.queries);
        if x.len() % (tile * h) != 0 || x.is_empty() {
            return err(format!("{} values, where whole tiles of {side} x {side} rows of {h} are wanted", x.len()));
        }
        let (tiles, nw, b, per) = (x.len() / (tile * h), side / win, win / qs, side / win * qs);
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let (hd, scale) = (h / w.heads, ((h / w.heads) as f32).lpowf(-0.5));
        let ln = |row: &[f32], wb: &Wb, eps: f32| layer_norm(row, wb, eps, r);
        let lin = |wb: &Wb, row: &[f32]| product(&wb.0, Some(&wb.1), row, r);
        let sum = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(&a, &b)| rd(a + b)).collect() };
        // the queries `q` over the keys' rows `kv` by `a`: its output's product
        let attend = |a: &Att, q: &[Vec<f32>], kv: &[Vec<f32>]| -> Vec<Vec<f32>> {
            let (qs, ks, vs): (Vec<_>, Vec<_>, Vec<_>) =
                (q.iter().map(|x| lin(&a.q, x)).collect(), kv.iter().map(|x| lin(&a.k, x)).collect(), kv.iter().map(|x| lin(&a.v, x)).collect());
            qs.iter()
                .map(|qr| {
                    let mut out = vec![0f32; h];
                    for hh in 0..w.heads {
                        let at = hh * hd..(hh + 1) * hd;
                        let mut s: Vec<f32> = ks.iter().map(|kr| rd(rd(dot(&qr[at.clone()], &kr[at.clone()])) * scale)).collect();
                        softmax(&mut s);
                        let mut acc = vec![0f64; hd];
                        for (u, &p) in s.iter().enumerate() {
                            let p = rd(p) as f64;
                            for (d, a) in acc.iter_mut().enumerate() {
                                *a += p * vs[u][hh * hd + d] as f64;
                            }
                        }
                        for (d, a) in acc.iter().enumerate() {
                            out[hh * hd + d] = rd(*a as f32);
                        }
                    }
                    lin(&a.o, &out)
                })
                .collect()
        };
        let windows = rows(tiles * nw * nw, |i| {
            let (tl, wr, wc) = (i / (nw * nw), i / nw % nw, i % nw);
            let normed = |row: usize, col: usize| ln(&x[(tl * tile + row * side + col) * h..][..h], &p.norm, w.norm_eps);
            let keys: Vec<Vec<f32>> = (0..win * win).map(|j| sum(&normed(wr * win + j / win, wc * win + j % win), &p.places[j * h..(j + 1) * h])).collect();
            let q0: Vec<Vec<f32>> = (0..qs * qs)
                .map(|j| {
                    let (r0, c0) = (wr * win + j / qs * b, wc * win + j % qs * b);
                    let down: Vec<f32> = match tap.pick {
                        Pick::Corner(o) => normed(r0 + o / 2, c0 + o % 2),
                        Pick::Mean => {
                            let block: Vec<Vec<f32>> = (0..b * b).map(|u| normed(r0 + u / b, c0 + u % b)).collect();
                            (0..h).map(|d| rd(block.iter().map(|row| row[d]).sum::<f32>() / (b * b) as f32)).collect()
                        }
                    };
                    ln(&sum(&p.query[j * h..(j + 1) * h], &down), &p.q_norm, w.eps)
                })
                .collect();
            let q1: Vec<Vec<f32>> = attend(&p.own, &q0, &q0).iter().zip(&q0).map(|(o, q)| ln(&sum(o, q), &p.own.norm, w.eps)).collect();
            let q2: Vec<Vec<f32>> = attend(&p.cross, &q1, &keys).iter().zip(&q1).map(|(o, q)| ln(&sum(o, q), &p.cross.norm, w.eps)).collect();
            q2.iter()
                .flat_map(|q| {
                    let up: Vec<f32> = lin(&p.up, q).iter().map(|&u| rd(act(w.act, u))).collect();
                    lin(&p.out, &ln(&sum(&lin(&p.down, &up), q), &p.ffn_norm, w.eps))
                })
                .collect()
        });
        // (a window's queries back in their tile's row order)
        let mut out = vec![0f32; tiles * per * per * w.out];
        for (i, rows) in windows.iter().enumerate() {
            let (tl, wr, wc) = (i / (nw * nw), i / nw % nw, i % nw);
            for j in 0..qs * qs {
                let to = (tl * per * per + (wr * qs + j / qs) * per + wc * qs + j % qs) * w.out;
                out[to..to + w.out].copy_from_slice(&rows[j * w.out..(j + 1) * w.out]);
            }
        }
        Ok(out)
    }

    /// A plain layer (`TowerMixer::Plain`) on the rows `x`, in units of `units` rows (tiles, or crops): each unit's patches over that unit's alone.
    fn plain_at(&self, p: &Plain, kind: crate::runtime::kinds::TowerLayer, x: &[f32], units: &[usize], r: Rounding) -> Result<Vec<f32>> {
        let h = self.t.hidden;
        let TowerMixer::Plain { heads, act: a } = kind.mixer else { return err("not a plain layer") };
        if units.iter().sum::<usize>() * h != x.len() {
            return err(format!("{} rows, where units of {units:?} are wanted", x.len() / h));
        }
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let lin = |wb: &Wb, row: &[f32]| product(&wb.0, Some(&wb.1), row, r);
        let x1 = self.attend(p, heads, kind.eps, x, units, r);
        Ok(rows(x1.len(), |i| {
            let up: Vec<f32> = lin(&p.up, &layer_norm(&x1[i], &p.norm_ffn, kind.eps, r)).iter().map(|&u| rd(act(a, u))).collect();
            lin(&p.down, &up).iter().zip(&x1[i]).map(|(&d, &x)| rd(x + d)).collect()
        })
        .concat())
    }

    /// x + o(attention(the q, k, v products of the LayerNorm of x)) of a plain layer's or a window merge's weights `p`, `heads` heads, each of `units`
    /// consecutive rows over that unit's alone; a row each.
    fn attend(&self, p: &Plain, heads: usize, eps: f32, x: &[f32], units: &[usize], r: Rounding) -> Vec<Vec<f32>> {
        let h = self.t.hidden;
        let (n, hd) = (x.len() / h, h / heads);
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let lin = |wb: &Wb, row: &[f32]| product(&wb.0, Some(&wb.1), row, r);
        let normed = rows(n, |i| layer_norm(&x[i * h..(i + 1) * h], &p.norm_in, eps, r));
        let (qs, ks, vs) = (rows(n, |i| lin(&p.q, &normed[i])), rows(n, |i| lin(&p.k, &normed[i])), rows(n, |i| lin(&p.v, &normed[i])));
        let scale = (hd as f32).lpowf(-0.5);
        // (each row's unit: its first row and its length)
        let mut unit_of = Vec::with_capacity(n);
        let mut first = 0;
        for &u in units {
            unit_of.extend(std::iter::repeat_n((first, u), u));
            first += u;
        }
        rows(n, |i| {
            let (t0, tile) = unit_of[i];
            let mut out = vec![0f32; h];
            for hh in 0..heads {
                let at = hh * hd..(hh + 1) * hd;
                let mut s: Vec<f32> = (t0..t0 + tile).map(|u| dot(&qs[i][at.clone()], &ks[u][at.clone()]) * scale).collect();
                if r == Rounding::F32 {
                    softmax(&mut s);
                    for (u, p) in s.iter().enumerate() {
                        for d in 0..hd {
                            out[hh * hd + d] += p * vs[t0 + u][hh * hd + d];
                        }
                    }
                } else {
                    // (the probabilities unnormalized against the row's largest score, rounded for the values, the sum divided in f32: as `layer_at`'s)
                    let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let pr: Vec<f32> = s.iter().map(|&x| (x - mx).lexp()).collect();
                    let total: f32 = pr.iter().sum();
                    let mut acc = vec![0f64; hd];
                    for (u, &p) in pr.iter().enumerate() {
                        let p = bf16(p) as f64;
                        for (d, a) in acc.iter_mut().enumerate() {
                            *a += p * vs[t0 + u][hh * hd + d] as f64;
                        }
                    }
                    for (d, a) in acc.iter().enumerate() {
                        out[hh * hd + d] = bf16((*a as f32) / total);
                    }
                }
            }
            lin(&p.o, &out).iter().zip(&x[i * h..(i + 1) * h]).map(|(&o, &x)| rd(x + o)).collect()
        })
    }

    /// Layer `l` on the patches' rows `x` ([gh gw, hidden], in the blocks' order), rounded at `r`'s points: its rows after it. A tower of tiles: `gh`
    /// x `gw` its tiles' patches, its plain layers' attention a tile at a time.
    pub fn layer_at(&self, l: usize, x: &[f32], gh: usize, gw: usize, r: Rounding) -> Result<Vec<f32>> {
        let (t, h) = (&self.t, self.t.hidden);
        let layer = self.layers.get(l).ok_or_else(|| Error(format!("the tower has no layer {l}")))?;
        let (kind, n) = (t.layers[l], gh * gw + t.embed.prefix());
        if x.len() != n * h {
            return err(format!("{} values for {gh} x {gw} patches of {h} and {} rows before them", x.len(), t.embed.prefix()));
        }
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        if let Mix::Windowed(p) = &layer.mix {
            return self.windowed_at(p, kind, x, gh, gw, r);
        }
        if let Mix::Plain(p) = &layer.mix {
            let PatchEmbed::BiasPositions { side } = t.embed else { return err("a plain layer of a tower whose patch stage says no tile") };
            let tile = side * side;
            if n % tile != 0 {
                return err(format!("{n} rows, where whole tiles of {tile} are wanted"));
            }
            return self.plain_at(p, kind, x, &vec![tile; n / tile], r);
        }
        if let Mix::Merge(_) = &layer.mix {
            return err("a window merge outside a tower of slices");
        }
        let normed = rows(n, |i| rms(&x[i * h..(i + 1) * h], &layer.norm_in, kind.eps, r));
        let rc = places(gh, gw, t.patches.merge);
        let mixed: Vec<Vec<f32>> = match (&layer.mix, kind.mixer) {
            (
                Mix::Attention { q, k, v, o, q_norm, k_norm, qkv_bias, o_bias },
                TowerMixer::Attention { .. } | TowerMixer::Axial { .. } | TowerMixer::Clamped { .. } | TowerMixer::Fused { .. },
            ) => {
                let (heads, kv_heads, theta, axial, pairs) = match kind.mixer {
                    TowerMixer::Attention { heads, kv_heads, theta } => (heads, kv_heads, theta, false, false),
                    TowerMixer::Clamped { heads, theta, .. } | TowerMixer::Fused { heads, theta, .. } => (heads, heads, theta, false, false),
                    TowerMixer::Axial { heads, theta, interleaved } => (heads, heads, theta, true, interleaved),
                    _ => unreachable!("matched above"),
                };
                let (hd, group) = (h / heads, heads / kv_heads);
                // the rotary's cos and sin of each patch: a quarter of a head's channels by its row, a quarter by its column, twice over (Pixtral's:
                // the column on the odd frequencies, the cos and sin rounded to bf16 at a bf16 reader's points)
                let q4 = hd / 4;
                let inv: Vec<f32> = if axial {
                    axial_freqs(hd, theta)
                } else {
                    let f: Vec<f32> = (0..q4).map(|j| 1.0f32 / (theta as f32).lpowf((2 * j) as f32 / (hd / 2) as f32)).collect();
                    f.iter().chain(&f).copied().collect()
                };
                let cast = |x: f32| if axial && r != Rounding::F32 { bf16(x) } else { x };
                let rot: Vec<(Vec<f32>, Vec<f32>)> = rc
                    .iter()
                    .map(|&(row, col)| {
                        let a: Vec<f32> = (0..hd / 2).map(|j| if j < q4 { row as f32 * inv[j] } else { col as f32 * inv[j] }).collect();
                        (a.iter().map(|a| cast(a.lcos())).collect(), a.iter().map(|a| cast(a.lsin())).collect())
                    })
                    .collect();
                // (a product's bias where the layer has them: q's, k's or v's third of the stacked biases)
                let bias = |third: usize| (!qkv_bias.is_empty()).then(|| &qkv_bias[third * h..(third + 1) * h]);
                // each head normed by its own weight, then turned (rotate_half over the head), rounded once
                let turned = |w: &[f32], b: Option<&[f32]>, norm: &[f32], i: usize| -> Vec<f32> {
                    let (c, s) = &rot[i];
                    product(w, b, &normed[i], r)
                        .chunks(hd)
                        .flat_map(|head| {
                            let y = if norm.is_empty() { head.to_vec() } else { rms(head, norm, kind.eps, r) };
                            (0..hd)
                                .map(|d| {
                                    // (rotate_half's halves; or the interleaved pairs, channel 2j + p the half p's channel of angle j)
                                    let (j, other) = match pairs {
                                        false => (d % (hd / 2), if d < hd / 2 { -y[d + hd / 2] } else { y[d - hd / 2] }),
                                        true => (d / 2, if d % 2 == 0 { -y[d + 1] } else { y[d - 1] }),
                                    };
                                    rd(y[d] * c[j] + other * s[j])
                                })
                                .collect::<Vec<f32>>()
                        })
                        .collect()
                };
                let qs = rows(n, |i| turned(q, bias(0), q_norm, i));
                let ks = rows(n, |i| turned(k, bias(1), k_norm, i));
                let vs = rows(n, |i| product(v, bias(2), &normed[i], r));
                let scale = (hd as f32).lpowf(-0.5);
                let att = rows(n, |i| {
                    let mut out = vec![0f32; h];
                    for hh in 0..heads {
                        let (qh, kv) = (&qs[i][hh * hd..(hh + 1) * hd], hh / group);
                        let mut s: Vec<f32> = (0..n).map(|u| dot(qh, &ks[u][kv * hd..(kv + 1) * hd]) * scale).collect();
                        if r == Rounding::F32 {
                            softmax(&mut s);
                            for (u, p) in s.iter().enumerate() {
                                for d in 0..hd {
                                    out[hh * hd + d] += p * vs[u][kv * hd + d];
                                }
                            }
                        } else {
                            let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                            let p: Vec<f32> = s.iter().map(|&x| (x - mx).lexp()).collect();
                            let total: f32 = p.iter().sum();
                            let mut acc = vec![0f64; hd];
                            for (u, &p) in p.iter().enumerate() {
                                let p = bf16(p) as f64;
                                for (d, a) in acc.iter_mut().enumerate() {
                                    *a += p * vs[u][kv * hd + d] as f64;
                                }
                            }
                            for (d, a) in acc.iter().enumerate() {
                                out[hh * hd + d] = bf16((*a as f32) / total);
                            }
                        }
                    }
                    out
                });
                rows(n, |i| product(o, (!o_bias.is_empty()).then_some(&o_bias[..]), &att[i], r))
            }
            (Mix::Conv { inp, taps, out }, TowerMixer::GatedConv { kernel }) => {
                // the three rows of the input product: the input gate, the output gate, the input
                let z = rows(n, |i| product(inp, None, &normed[i], r));
                let gated: Vec<Vec<f32>> = z.iter().map(|z| (0..h).map(|c| rd(z[c] * z[2 * h + c])).collect()).collect();
                let at = index(gh, gw, t.patches.merge);
                let half = (kernel / 2) as isize;
                rows(n, |i| {
                    let (row, col) = rc[i];
                    let y: Vec<f32> = (0..h)
                        .map(|c| {
                            let mut acc = 0f32;
                            for dy in 0..kernel {
                                for dx in 0..kernel {
                                    let (y, x) = (row as isize + dy as isize - half, col as isize + dx as isize - half);
                                    if y >= 0 && x >= 0 && (y as usize) < gh && (x as usize) < gw {
                                        acc += taps[(c * kernel + dy) * kernel + dx] * gated[at[y as usize * gw + x as usize]][c];
                                    }
                                }
                            }
                            rd(z[i][h + c] * rd(acc))
                        })
                        .collect();
                    product(out, None, &y, r)
                })
            }
            _ => return err(format!("the tower's layer {l}: its weights are not its mixer's")),
        };
        let x1: Vec<Vec<f32>> = (0..n).map(|i| mixed[i].iter().zip(&x[i * h..(i + 1) * h]).map(|(&m, &x)| rd(x + m)).collect()).collect();
        Ok(rows(n, |i| {
            let xn = rms(&x1[i], &layer.norm_ffn, kind.eps, r);
            if let Some(m) = &layer.routed {
                // (the picked experts' outputs times their weights, each rounded, added in the experts' order)
                let mut sum = vec![0f32; h];
                for (e, w) in m.kind.expert_picks(&matvec(&m.router, h, &xn), &m.bias) {
                    let [gate, up, down] = &m.experts[e];
                    let mid: Vec<f32> =
                        product(gate, None, &xn, r).iter().zip(&product(up, None, &xn, r)).map(|(&g, &u)| clamped_silu(g, u, None, r)).collect();
                    for (s, d) in sum.iter_mut().zip(product(down, None, &mid, r)) {
                        *s = rd(*s + rd(d * w));
                    }
                }
                return sum.iter().zip(&x1[i]).map(|(&d, &x)| rd(x + d)).collect();
            }
            let b = |k: usize| layer.mlp_bias.as_ref().map(|b| &b[k][..]);
            let (g, u) = (product(&layer.gate, b(0), &xn, r), product(&layer.up, b(1), &xn, r));
            let m: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| clamped_silu(g, u, layer.limit, r)).collect();
            product(&layer.down, b(2), &m, r).iter().zip(&x1[i]).map(|(&d, &x)| rd(x + d)).collect()
        })
        .concat())
    }

    /// A windowed layer (`TowerMixer::Windowed`) on the rows `x` of an image of `gh` x `gw` patches in its blocks' order: x += o(attention of each patch
    /// over the patches of its window (or of the image), the queries and keys turned by the 2-D rotary) of LayerNorm(x); then x += down(act(up(
    /// LayerNorm(x)))), every product with a bias; rounded at `r`'s points (the attention's as `attend`'s, the rotary's cos and sin rounded as the
    /// release's tables are). One with layer scales (`TowerMixer::Scaled`): over the whole image, each part's output times its scale, rounded, before it
    /// is added; the queries and keys turned in the pairs of channels 2i and 2i + 1, the rows before the patches at place 0, which turns nothing.
    /// Kimi-K3's (`TowerMixer::Slim`): RMS norms in the LayerNorms' places, no bias, heads of a width of their own, the pairs' angles by the column and
    /// the row in turn, not rounded. MiniMax-M3.1's (`TowerMixer::Triaxial`): the head's first 6 f channels turned by a frame, a row and a column.
    fn windowed_at(&self, p: &Plain, kind: crate::runtime::kinds::TowerLayer, x: &[f32], gh: usize, gw: usize, r: Rounding) -> Result<Vec<f32>> {
        let h = self.t.hidden;
        let (heads, a, theta, window, pairs) = match kind.mixer {
            TowerMixer::Windowed { heads, act, theta, window } => (heads, act, theta, window, None),
            TowerMixer::Scaled { heads, act, theta, first, angles } => (heads, act, theta, 0, Some((first, angles))),
            TowerMixer::Slim { heads, act, theta, .. } => (heads, act, theta, 0, Some((0, Angles::Exact))),
            TowerMixer::Triaxial { heads, act, theta } => (heads, act, theta, 0, None),
            _ => return err("not a windowed layer"),
        };
        let slim = matches!(kind.mixer, TowerMixer::Slim { .. });
        let wide = if let TowerMixer::Slim { width, .. } = kind.mixer { width } else { h };
        // (three axes' frequencies: the channels they turn are 6 f, the others as they are)
        let thirds = matches!(kind.mixer, TowerMixer::Triaxial { .. });
        // (the prefix's rows before the patches' (RADIO's): read over the whole image, unturned: place (0, 0) in window 0)
        let pre = self.t.embed.prefix();
        let (n, hd) = (gh * gw + pre, wide / heads);
        if x.len() != n * h
            || heads == 0
            || hd % if thirds { 2 } else { 4 } != 0
            || (thirds && hd < 6)
            || (pre > 0 && pairs.is_none() && (window != 0 || theta != 0.0))
        {
            return err(format!("{} values for {gh} x {gw} patches of {h} in {heads} heads, {pre} rows before them", x.len()));
        }
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        let lin = |wb: &Wb, row: &[f32]| product(&wb.0, (!wb.1.is_empty()).then_some(&wb.1[..]), row, r);
        let norm = |row: &[f32], wb: &Wb| if slim { rms_once(row, &wb.0, kind.eps, r) } else { layer_norm(row, wb, kind.eps, r) };
        let rc: Vec<(usize, usize)> = std::iter::repeat_n((0, 0), pre).chain(places(gh, gw, self.t.patches.merge)).collect();
        let unit: Vec<usize> = rc.iter().map(|&(row, col)| if window == 0 { 0 } else { crate::runtime::kinds::window_of(row, col, gw, window) }).collect();
        // the rotary's cos and sin of each patch: a quarter of a head's channels by its column + 1, a quarter by its row + 1, twice over
        let (q4, f) = (hd / 4, hd / 6);
        let inv: Vec<f32> = match thirds {
            true => (0..f).map(|j| 1.0f32 / (theta as f32).lpowf((2 * j) as f32 / (2 * f) as f32)).collect(),
            false => (0..q4).map(|j| 1.0f32 / (theta as f32).lpowf((2 * j) as f32 / (hd / 2) as f32)).collect(),
        };
        // (the angles of a head: half its turned channels)
        let half = if thirds { 3 * f } else { hd / 2 };
        let from = pairs.map_or(1, |p| p.0);
        let rot: Vec<(Vec<f32>, Vec<f32>)> = rc
            .iter()
            .enumerate()
            .map(|(i, &(row, col))| {
                // (no rotary where theta is 0: every angle 0, its cos 1 and sin 0, the heads left as they are)
                let ang: Vec<f32> = (0..half)
                    .map(|j| match theta == 0.0 {
                        true => 0.0,
                        // (by the frame, 0 of a picture; the row; the column)
                        false if thirds => [0, row, col][j / f] as f32 * inv[j % f],
                        // (the pairs in turn by the column and the row)
                        false if slim => [col, row][j % 2] as f32 * inv[j / 2],
                        // (a row before the patches': place 0)
                        false if i < pre => 0.0,
                        false if j < q4 => (col + from) as f32 * inv[j],
                        false => (row + from) as f32 * inv[j - q4],
                    })
                    .collect();
                let rd = |x: f32| if pairs.is_some_and(|p| p.1 == Angles::Exact) { x } else { rd(x) };
                let ang: Vec<f32> = if pairs.is_some_and(|p| p.1 == Angles::Rounded) { ang.iter().map(|&a| rd(a)).collect() } else { ang };
                (ang.iter().map(|a| rd(a.lcos())).collect(), ang.iter().map(|a| rd(a.lsin())).collect())
            })
            .collect();
        let turn = |v: &[f32], i: usize| -> Vec<f32> {
            let (c, s) = &rot[i];
            v.chunks(hd)
                .flat_map(|y| {
                    (0..hd).map(|d| {
                        if d >= 2 * half {
                            return y[d];
                        }
                        let (j, other) = match pairs {
                            Some(_) => (d / 2, if d % 2 == 0 { -y[d + 1] } else { y[d - 1] }),
                            None => (d % half, if d < half { -y[d + half] } else { y[d - half] }),
                        };
                        rd(y[d] * c[j] + other * s[j])
                    })
                })
                .collect()
        };
        // (a part's output times its scale, where the layer has one)
        let scaled = |o: Vec<f32>, k: usize| match &p.scales {
            Some(g) => o.iter().zip(&g[k]).map(|(&o, &g)| rd(o * g)).collect(),
            None => o,
        };
        let normed = rows(n, |i| norm(&x[i * h..(i + 1) * h], &p.norm_in));
        let qs = rows(n, |i| turn(&lin(&p.q, &normed[i]), i));
        let ks = rows(n, |i| turn(&lin(&p.k, &normed[i]), i));
        let vs = rows(n, |i| lin(&p.v, &normed[i]));
        let scale = (hd as f32).lpowf(-0.5);
        let x1 = rows(n, |i| {
            let keys: Vec<usize> = (0..n).filter(|&u| unit[u] == unit[i]).collect();
            let mut out = vec![0f32; wide];
            for hh in 0..heads {
                let at = hh * hd..(hh + 1) * hd;
                let mut s: Vec<f32> = keys.iter().map(|&u| dot(&qs[i][at.clone()], &ks[u][at.clone()]) * scale).collect();
                if r == Rounding::F32 {
                    softmax(&mut s);
                    for (j, pr) in s.iter().enumerate() {
                        for d in 0..hd {
                            out[hh * hd + d] += pr * vs[keys[j]][hh * hd + d];
                        }
                    }
                } else {
                    // (the probabilities unnormalized against the row's largest score, rounded for the values, the sum divided in f32: as `attend`'s)
                    let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    let pr: Vec<f32> = s.iter().map(|&x| (x - mx).lexp()).collect();
                    let total: f32 = pr.iter().sum();
                    let mut acc = vec![0f64; hd];
                    for (j, &q) in pr.iter().enumerate() {
                        let q = bf16(q) as f64;
                        for (d, a) in acc.iter_mut().enumerate() {
                            *a += q * vs[keys[j]][hh * hd + d] as f64;
                        }
                    }
                    for (d, a) in acc.iter().enumerate() {
                        out[hh * hd + d] = bf16((*a as f32) / total);
                    }
                }
            }
            scaled(lin(&p.o, &out), 0).iter().zip(&x[i * h..(i + 1) * h]).map(|(&o, &x)| rd(x + o)).collect()
        });
        Ok(rows(n, |i| {
            let up: Vec<f32> = lin(&p.up, &norm(&x1[i], &p.norm_ffn)).iter().map(|&u| rd(act(a, u))).collect();
            scaled(lin(&p.down, &up), 1).iter().zip(&x1[i]).map(|(&d, &x)| rd(x + d)).collect()
        })
        .concat())
    }

    /// The projector on the patches' rows `x` ([n, hidden], n whole blocks in order): a LayerNorm, a block of patches as one row, its two products with
    /// the activation between; rounded at `r`'s points. An adapter (`TowerOut::Adapter`): the LayerNorm, a block's rows' channels interleaved as one
    /// row, its three products with no bias, the activation after the first two.
    pub fn project_at(&self, x: &[f32], r: Rounding) -> Vec<f32> {
        let (t, h) = (&self.t, self.t.hidden);
        let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
        // (GLM-5.3's: the RMS norm with its weight, the block's channels interleaved through the 2 x 2 convolution and its bias, the merger's product,
        // its LayerNorm, the GELU, the clamped gated MLP)
        if let (TowerOut::Downsample(g), Some(p)) = (&t.projector, &self.glm) {
            let m = t.patches.merge * t.patches.merge;
            let normed: Vec<f32> = x.chunks(h).flat_map(|row| rms(row, &self.proj_norm.0, g.rms_eps, r)).collect();
            return rows(x.len() / h / m, |i| {
                let block = &normed[i * m * h..(i + 1) * m * h];
                let row: Vec<f32> = (0..h * m).map(|j| block[(j % m) * h + j / m]).collect();
                let merged = product(&p.merge.0, Some(&p.merge.1), &row, r);
                let up = product(&p.up, None, &merged, r);
                let normed: Vec<f32> = layer_norm(&up, &p.ln, g.ln_eps, r).iter().map(|&u| rd(act(crate::runtime::kinds::Act::Gelu, u))).collect();
                let (gate, mid) = (product(&p.gate, None, &normed, r), product(&p.mid, None, &normed, r));
                let mlp: Vec<f32> = gate.iter().zip(&mid).map(|(&gt, &u)| clamped_silu(gt, u, Some(g.limit), r)).collect();
                product(&p.down, None, &mlp, r)
            })
            .concat();
        }
        // (a merger, Hy4's: the RMS norm with its weight, the block's channels interleaved as the adapter's are, two products with their biases and the
        // activation between; its newline rows are `project_grid`'s)
        if let TowerOut::Merger(g) = &t.projector {
            let m = t.patches.merge * t.patches.merge;
            let normed: Vec<f32> = x.chunks(h).flat_map(|row| rms(row, &self.proj_norm.0, g.norm_eps, r)).collect();
            return rows(x.len() / h / m, |i| {
                let block = &normed[i * m * h..(i + 1) * m * h];
                let row: Vec<f32> = (0..h * m).map(|j| block[(j % m) * h + j / m]).collect();
                let up: Vec<f32> = product(&self.proj_up.0, self.proj_up.1.as_deref(), &row, r).iter().map(|&u| rd(act(g.act, u))).collect();
                product(&self.proj_down.0, self.proj_down.1.as_deref(), &up, r)
            })
            .concat();
        }
        // (the pixel shuffle's, Nemotron's: the prefix's rows dropped, the final LayerNorm where it has one, a block's rows side by side, the RMS norm
        // rounded once, two products with no bias and the activation between)
        if let TowerOut::Shuffle(g) = &t.projector {
            let m = t.patches.merge * t.patches.merge;
            let x = &x[t.embed.prefix() * h..];
            let normed: Vec<f32> = match g.norm_eps {
                Some(eps) => x.chunks(h).flat_map(|row| layer_norm(row, &self.proj_norm, eps, r)).collect(),
                None => x.to_vec(),
            };
            let w = self.proj_merged.as_ref().map_or(&[][..], |wb| &wb.0[..]);
            return rows(x.len() / h / m, |i| {
                let block = &normed[i * m * h..(i + 1) * m * h];
                let rs = 1.0 / (block.iter().map(|v| v * v).sum::<f32>() / block.len() as f32 + g.rms_eps).sqrt();
                let row: Vec<f32> = block.iter().zip(w).map(|(&v, &w)| rd(v * rs * w)).collect();
                let up: Vec<f32> = product(&self.proj_up.0, None, &row, r).iter().map(|&u| rd(act(g.act, u))).collect();
                product(&self.proj_down.0, None, &up, r)
            })
            .concat();
        }
        if let TowerOut::Adapter(a) = &t.projector {
            let m = t.patches.merge * t.patches.merge;
            let normed: Vec<f32> = x.chunks(h).flat_map(|row| layer_norm(row, &self.proj_norm, a.norm_eps, r)).collect();
            return rows(x.len() / h / m, |i| {
                let block = &normed[i * m * h..(i + 1) * m * h];
                // (channel c of the block's patch k at c m + k: the release's pixel shuffle)
                let row: Vec<f32> = (0..h * m).map(|j| block[(j % m) * h + j / m]).collect();
                let up: Vec<f32> = product(&self.proj_up.0, None, &row, r).iter().map(|&u| rd(act(a.act, u))).collect();
                let mid: Vec<f32> = product(&self.proj_mid, None, &up, r).iter().map(|&u| rd(act(a.act, u))).collect();
                product(&self.proj_down.0, None, &mid, r)
            })
            .concat();
        }
        // (MiniMax-M3.1's: each patch's row through its own two products, then a block's rows side by side through two more)
        if let (TowerOut::Twofold(g), Some(own)) = (&t.projector, &self.pair) {
            let m = t.patches.merge * t.patches.merge;
            let two = |up: (&[f32], Option<&[f32]>), down: (&[f32], Option<&[f32]>), row: &[f32]| {
                let mid: Vec<f32> = product(up.0, up.1, row, r).iter().map(|&u| rd(act(g.act, u))).collect();
                product(down.0, down.1, &mid, r)
            };
            let each = rows(x.len() / h, |i| two((&own[0].0, Some(&own[0].1)), (&own[1].0, Some(&own[1].1)), &x[i * h..(i + 1) * h]));
            let (up, down) = ((&self.proj_up.0[..], self.proj_up.1.as_deref()), (&self.proj_down.0[..], self.proj_down.1.as_deref()));
            return rows(each.len() / m, |i| two(up, down, &each[i * m..(i + 1) * m].concat())).concat();
        }
        let Some(p) = t.projector.mlp() else { return Vec::new() };
        let m = t.patches.merge * t.patches.merge;
        // (Mistral 3's: the RMS norm with its weight, the block's channels interleaved (torch's unfold) through the merging product, then the two)
        if p.merging {
            let normed: Vec<f32> = x.chunks(h).flat_map(|row| rms(row, &self.proj_norm.0, p.norm_eps, r)).collect();
            return rows(x.len() / h / m, |i| {
                let block = &normed[i * m * h..(i + 1) * m * h];
                let row: Vec<f32> = (0..h * m).map(|j| block[(j % m) * h + j / m]).collect();
                let merged = product(&self.proj_mid, None, &row, r);
                let up: Vec<f32> = product(&self.proj_up.0, self.proj_up.1.as_deref(), &merged, r).iter().map(|&u| rd(act(p.act, u))).collect();
                product(&self.proj_down.0, self.proj_down.1.as_deref(), &up, r)
            })
            .concat();
        }
        // (the rows before the patches' dropped, where the tower has them)
        let x = &x[t.embed.prefix() * h..];
        let normed: Vec<f32> = x
            .chunks(h)
            .flat_map(|row| match (&self.post_norm, p.post_norm) {
                // (no norm of the rows: Inkling 2's; Kimi-K3's: the tower's own last norm alone)
                (Some(wb), None) if p.bare => rms_once(row, &wb.0, p.post_rms.unwrap_or(0.0), r),
                _ if p.bare => row.to_vec(),
                // (the tower's own last norm first, where it has one)
                (Some(wb), Some(eps)) => layer_norm(&layer_norm(row, wb, eps, r), &self.proj_norm, p.norm_eps, r),
                (Some(wb), None) => layer_norm(&rms(row, &wb.0, p.post_rms.unwrap_or(0.0), r), &self.proj_norm, p.norm_eps, r),
                _ => layer_norm(row, &self.proj_norm, p.norm_eps, r),
            })
            .collect();
        rows(x.len() / h / m, |i| {
            let block = &normed[i * m * h..(i + 1) * m * h];
            // (the block's row through its own norm, where the projector has one)
            let row = match (&self.proj_merged, p.merged_norm) {
                (Some(wb), Some(eps)) => layer_norm(block, wb, eps, r),
                _ => block.to_vec(),
            };
            let up: Vec<f32> = product(&self.proj_up.0, self.proj_up.1.as_deref(), &row, r).iter().map(|&u| rd(act(p.act, u))).collect();
            let out = product(&self.proj_down.0, self.proj_down.1.as_deref(), &up, r);
            // (the image's rows through a norm of their own, where the projector has one)
            match p.out_rms {
                Some(eps) => rms_once(&out, &self.proj_mid, eps, r),
                None => out,
            }
        })
        .concat()
    }
}

impl RefTower {
    /// `project_at` on the rows of an image `gw` patches wide; a merger's rows with its newline row after each row of blocks (`with_newlines`).
    /// Step 5's two convolutions (`TowerOut::Convs`), which read the rows by their places in the image, then their product.
    pub fn project_grid(&self, x: &[f32], gw: usize, r: Rounding) -> Vec<f32> {
        if let (TowerOut::Convs(_), Some(c)) = (&self.t.projector, &self.pair) {
            let h = self.t.hidden;
            let gh = x.len() / h / gw.max(1);
            // (the patches' rows in the image's row order, then each convolution's as it makes them)
            let picture: Vec<f32> = index(gh, gw, self.t.patches.merge).iter().flat_map(|&i| x[i * h..(i + 1) * h].iter().copied()).collect();
            let first = conv_rows(&c[0], &picture, gh, gw, r);
            let second = conv_rows(&c[1], &first, gh.div_ceil(2), gw.div_ceil(2), r);
            let wide = c[1].1.len();
            return rows(second.len() / wide, |i| product(&self.proj_down.0, None, &second[i * wide..(i + 1) * wide], r)).concat();
        }
        let out = self.project_at(x, r);
        match self.t.projector.merger() {
            Some(_) => with_newlines(&out, &self.proj_mid, gw / self.t.patches.merge),
            None => out,
        }
    }
}

/// A convolution of 3 x 3, stride 2 and a border of one row of zeros (`kinds::Convs`; its weight [out, in, 3, 3] and its bias) over the picture `x` of
/// `gh` x `gw` rows in row order: its rows in row order, each sum and the bias rounded once at `r`'s points.
fn conv_rows(c: &Wb, x: &[f32], gh: usize, gw: usize, r: Rounding) -> Vec<f32> {
    let inp = x.len() / (gh * gw).max(1);
    let taps = crate::runtime::kinds::conv_taps(gh, gw);
    rows(taps.len(), |i| {
        let row: Vec<f32> = (0..inp * 9).map(|j| taps[i][j % 9].map_or(0.0, |(y, col)| x[(y * gw + col) * inp + j / 9])).collect();
        product(&c.0, Some(&c.1), &row, r)
    })
    .concat()
}

/// The rows `rows` (each `newline.len()` wide) of an image `cols` blocks wide in its blocks' row order, with the row `newline` after each row of blocks
/// (`kinds::Merger`'s line ends).
pub fn with_newlines<T: Copy>(rows: &[T], newline: &[T], cols: usize) -> Vec<T> {
    let w = newline.len();
    let mut out = Vec::with_capacity(rows.len() + rows.len() / (cols * w).max(1) * w);
    for line in rows.chunks(cols * w) {
        out.extend_from_slice(line);
        out.extend_from_slice(newline);
    }
    out
}

/// Pixtral's rotary frequencies (`kinds::TowerMixer::Axial`; transformers' `PixtralVisionRotaryEmbedding`): of 1 / theta^(2i / head) for i < head / 2
/// (the exponent's quotient and the power in f32, as torch makes them), the even ones (the row's, a quarter of a head) then the odd ones (the column's).
pub fn axial_freqs(hd: usize, theta: f64) -> Vec<f32> {
    let all: Vec<f32> = (0..hd / 2).map(|i| 1.0f32 / (theta as f32).lpowf((2 * i) as f32 / hd as f32)).collect();
    all.iter().step_by(2).chain(all.iter().skip(1).step_by(2)).copied().collect()
}

/// `x` rounded to bf16 (round to nearest even), as an f32.
pub fn bf16_value(x: f32) -> f32 {
    bf16(x)
}

/// Each patch's (row, column) of an image of `gh` x `gw` patches, in its `merge` x `merge` blocks' order.
pub fn places(gh: usize, gw: usize, merge: usize) -> Vec<(usize, usize)> {
    let mut rc = Vec::with_capacity(gh * gw);
    for br in 0..gh / merge {
        for bc in 0..gw / merge {
            for ir in 0..merge {
                for ic in 0..merge {
                    rc.push((br * merge + ir, bc * merge + ic));
                }
            }
        }
    }
    rc
}

/// The place in the blocks' order of the patch at each (row, column): `places` turned round, [gh gw] by row * gw + column.
pub fn index(gh: usize, gw: usize, merge: usize) -> Vec<usize> {
    let mut at = vec![0; gh * gw];
    for (i, (r, c)) in places(gh, gw, merge).into_iter().enumerate() {
        at[r * gw + c] = i;
    }
    at
}

/// A gated MLP's middle: bf16(bf16(silu(gate)) * up), where `limit` says one the gate first clamped above at it and the up to within +-it (GLM-5.3's
/// `swiglu_limit`), rounded at `r`'s points.
fn clamped_silu(g: f32, u: f32, limit: Option<f32>, r: Rounding) -> f32 {
    let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
    let (g, u) = match limit {
        Some(l) => (g.min(l), u.clamp(-l, l)),
        None => (g, u),
    };
    rd(rd(silu(g)) * u)
}

/// An RMS norm with a weight: the square mean in f32 (`eps` inside the root), the normed row rounded, then the weight's product rounded (`r`'s points).
fn rms(x: &[f32], w: &[f32], eps: f32, r: Rounding) -> Vec<f32> {
    let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
    let rs = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &w)| rd(w * rd(v * rs))).collect()
}

/// An RMS norm with a weight, the normed row times the weight in f32 and rounded once at `r`'s points (torch's `RMSNorm`).
fn rms_once(x: &[f32], w: &[f32], eps: f32, r: Rounding) -> Vec<f32> {
    let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
    let rs = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &w)| rd(v * rs * w)).collect()
}

/// LayerNorm (mean and the biased variance in f32, `eps` inside the root) with its weight and bias, rounded once at `r`'s points.
fn layer_norm(x: &[f32], wb: &Wb, eps: f32, r: Rounding) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let rs = 1.0 / (var + eps).sqrt();
    x.iter().zip(&wb.0).zip(&wb.1).map(|((&v, &w), &b)| (v - mean) * rs * w + b).map(|y| if r == Rounding::F32 { y } else { bf16(y) }).collect()
}

/// W x (each sum in f64, then f32) plus the bias where there is one (in f32), rounded once at `r`'s points.
fn product(w: &[f32], bias: Option<&[f32]>, x: &[f32], r: Rounding) -> Vec<f32> {
    let y = matvec(w, x.len(), x);
    let rd = |x: f32| if r == Rounding::F32 { x } else { bf16(x) };
    match bias {
        Some(b) => y.iter().zip(b).map(|(&y, &b)| rd(y + b)).collect(),
        None => y.into_iter().map(rd).collect(),
    }
}

/// `f` of each of `n` rows, on the computer's cores (at most `super::threads()`).
fn rows<F: Fn(usize) -> Vec<f32> + Sync>(n: usize, f: F) -> Vec<Vec<f32>> {
    let threads = super::threads().min(n.max(1));
    let step = n.div_ceil(threads).max(1);
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); n];
    std::thread::scope(|s| {
        for (k, part) in out.chunks_mut(step).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (i, o) in part.iter_mut().enumerate() {
                    *o = f(k * step + i);
                }
            });
        }
    });
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::runtime::kinds::{Act, ImagePositions, Patches, Projector, Splice, TowerLayer, TowerOut};

    /// A small tower of the kind (two convolution layers and an attention layer between them, patches of 2 x 2 pixels two frames deep) and its roles.
    pub(crate) fn tiny() -> (TowerDesc, VisionRoles) {
        use crate::runtime::names::{part, roles};
        let conv = TowerLayer { mixer: TowerMixer::GatedConv { kernel: 3 }, inter: 40, eps: 1e-5 };
        let attn = TowerLayer { mixer: TowerMixer::Attention { heads: 4, kv_heads: 2, theta: 1e6 }, inter: 40, eps: 1e-5 };
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 2, frames: 2, merge: 2, frame_major: false, channel_last: false },
            hidden: 32,
            embed: PatchEmbed::LinearRms { eps: 1e-5 },
            layers: vec![conv, attn, conv],
            projector: TowerOut::Mlp(Projector {
                norm_eps: 1e-6,
                hidden: 48,
                act: Act::Gelu,
                out: 24,
                bias: true,
                merged_norm: None,
                merging: false,
                post_norm: None,
                post_rms: None,
                bare: false,
                out_rms: None,
            }),
            splice: Splice { image_token: 9, place: "<i>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
            tiles: None,
            slices: None,
            crops: None,
            views: None,
        };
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
        (t, VisionRoles { own, blocks })
    }

    /// The size of each tensor of `tiny`'s tower, by its name.
    fn size(n: &str) -> usize {
        let (h, i, hd) = (32, 40, 8);
        match () {
            _ if n.ends_with("patchifier.weight") => h * 24,
            _ if n.ends_with("linear_1.weight") => 48 * 4 * h,
            _ if n.ends_with("linear_1.bias") => 48,
            _ if n.ends_with("linear_2.weight") => 24 * 48,
            _ if n.ends_with("linear_2.bias") => 24,
            _ if n.ends_with("w1.weight") || n.ends_with("w3.weight") || n.ends_with("w2.weight") => i * h,
            _ if n.ends_with("q_proj.weight") || n.ends_with("out_proj.weight") => h * h,
            _ if n.ends_with("k_proj.weight") || n.ends_with("v_proj.weight") => 2 * hd * h,
            _ if n.ends_with("layernorm.weight") => hd,
            _ if n.ends_with("in_proj.weight") => 3 * h * h,
            _ if n.ends_with("spatial_conv.weight") => h * 9,
            _ => h,
        }
    }

    /// `tiny`'s tower with weights drawn from `seed`.
    pub(crate) fn tiny_tower(seed: u64) -> RefTower {
        let (t, roles) = tiny();
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = n.contains("norm") && n.ends_with("weight");
            let vals: Vec<f32> = (0..size(n))
                .map(|_| {
                    bf16(if norm {
                        1.0 + u() * 0.2
                    } else if n.ends_with("bias") {
                        u() * 0.2
                    } else {
                        u() * 0.6
                    })
                })
                .collect();
            w.insert(n.clone(), vals);
        }
        RefTower::load(&t, &roles, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// A small Pixtral tower as Mistral Large's release names it (two layers 32 wide of two heads of 16, an MLP of 40, patches of 2 x 2 pixels in blocks
    /// of 2 x 2, Mistral 3's projector into 24 with no bias), its q and k in the release's interleaved pairs (`interleaved`) or permuted into halves
    /// for `rotate_half` as transformers' conversion permutes them; drawn from `seed`.
    fn tiny_pixtral(seed: u64, interleaved: bool) -> RefTower {
        use crate::runtime::names::{part, roles};
        let (h, i, heads, out) = (32usize, 40usize, 2usize, 24usize);
        let layer = TowerLayer { mixer: TowerMixer::Axial { heads, theta: 10_000.0, interleaved }, inter: i, eps: 1e-5 };
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 2, frames: 1, merge: 2, frame_major: false, channel_last: false },
            hidden: h,
            embed: PatchEmbed::LinearRms { eps: 1e-5 },
            layers: vec![layer; 2],
            projector: TowerOut::Mlp(Projector {
                norm_eps: 1e-5,
                hidden: out,
                act: Act::Gelu,
                out,
                bias: false,
                merged_norm: None,
                merging: true,
                post_norm: None,
                post_rms: None,
                bare: false,
                out_rms: None,
            }),
            splice: Splice { image_token: 9, place: "[IMG]", positions: ImagePositions::Lines, marks: Some(["[B]", "[E]"]), after_norm: false },
            tiles: None,
            slices: None,
            crops: None,
            views: None,
        };
        let mut own = roles(part::PIXTRAL_NATIVE, part::PIXTRAL_NATIVE_AT, 0, |_| true);
        own.extend(roles(part::MISTRAL_PROJECTOR, "", 0, |r| !r.ends_with("_bias")));
        let blocks = (0..2).map(|l| roles(part::PIXTRAL_NATIVE_LAYER, &format!("vision_encoder.transformer.layers.{l}"), 0, |_| true)).collect();
        let roles = VisionRoles { own, blocks };
        let size = |n: &str| -> usize {
            match () {
                _ if n.ends_with("patch_conv.weight") => h * 12,
                _ if n.ends_with("merging_layer.weight") => h * 4 * h,
                _ if n.ends_with("w_in.weight") => out * h,
                _ if n.ends_with("w_out.weight") => out * out,
                _ if n.contains("feed_forward.") => i * h,
                _ if n.contains(".attention.w") => h * h,
                _ => h,
            }
        };
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = n.contains("norm") && n.ends_with("weight");
            let mut vals: Vec<f32> = (0..size(n)).map(|_| bf16(if norm { 1.0 + u() * 0.2 } else { u() * 0.6 })).collect();
            // (the halves' form: each head's rows of pair p of angle j moved to row p half + j, as transformers' PermuteForRope moves them)
            if !interleaved && (n.contains(".attention.wq.") || n.contains(".attention.wk.")) {
                let (hd, half) = (h / heads, h / heads / 2);
                let src = vals.clone();
                for hh in 0..heads {
                    for j in 0..half {
                        for pair in 0..2 {
                            let (from, to) = (hh * hd + 2 * j + pair, hh * hd + pair * half + j);
                            vals[to * h..(to + 1) * h].copy_from_slice(&src[from * h..(from + 1) * h]);
                        }
                    }
                }
            }
            w.insert(n.clone(), vals);
        }
        RefTower::load(&t, &roles, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// Pixtral's tower turns the release's q and k in their interleaved pairs as transformers turns them permuted into halves: the same rows in f32
    /// (each score's sum in another order); rounded at the bf16 reader's points it is within bf16's rounding of itself in f32; its frequencies are
    /// torch's (the even ones of 1 / theta^(2i / head) for the row, the odd for the column).
    #[test]
    fn a_tiny_pixtral_tower_turns_its_pairs_as_the_class_turns_its_halves() {
        let f: Vec<f64> = axial_freqs(8, 10_000.0).into_iter().map(f64::from).collect();
        for (got, want) in f.iter().zip([1.0, 0.01, 0.1, 0.001]) {
            assert!((got - want).abs() < want * 1e-6, "{f:?}");
        }
        let (gh, gw) = (4, 6);
        let mut s = 7u64;
        let px: Vec<f32> = (0..gh * gw * 12)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let (pairs, halves) = (tiny_pixtral(3, true), tiny_pixtral(3, false));
        let (a, b) = (pairs.run(&px, gh, gw, Rounding::F32).unwrap(), halves.run(&px, gh, gw, Rounding::F32).unwrap());
        assert_eq!(a.out.len(), (gh / 2) * (gw / 2) * 24);
        let scale = b.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&b.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 1e-5, "{far}");
        let once = pairs.run(&px, gh, gw, Rounding::Once).unwrap();
        let far = once.out.iter().zip(&a.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 3e-2 && far > 0.0, "{far}");
        assert_eq!(pairs.layer_at(1, &once.after[0], gh, gw, Rounding::Once).unwrap(), once.after[1]);
        assert_eq!(pairs.project_at(&once.after[1], Rounding::Once), once.out);
    }

    /// A patch's experts (`kinds::TowerExperts`): the best by score plus each one's own number, in the experts' order, of two alike the earlier; their
    /// weights by the scores alone, a share of their sum times the scale.
    #[test]
    fn a_patchs_experts_are_the_best_by_score_and_number() {
        let kind = crate::runtime::kinds::TowerExperts { count: 4, picks: 2, scale: 1.0 };
        // (scores 0.5, 0.75, 0.25 and 0.5)
        let sums = [0.0, 3f32.ln(), -(3f32.ln()), 0.0];
        let near = |got: Vec<(usize, f32)>, want: [(usize, f32); 2]| {
            assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), want.map(|x| x.0));
            assert!(got.iter().zip(want).all(|(g, w)| (g.1 - w.1).abs() < 1e-6), "{got:?} {want:?}");
        };
        near(kind.expert_picks(&sums, &[0.0; 4]), [(0, 0.4), (1, 0.6)]);
        // (the third's own number brings it in: its weight is still by its score)
        near(kind.expert_picks(&sums, &[0.0, 0.0, 1.0, 0.0]), [(1, 0.75), (2, 0.25)]);
        let twice = crate::runtime::kinds::TowerExperts { scale: 2.0, ..kind };
        near(twice.expert_picks(&sums, &[-1.0, 0.0, 0.0, 0.0]), [(1, 1.2), (3, 0.8)]);
    }

    /// The blocks' order and its index are each other's inverse, a block's patches together.
    #[test]
    fn places_and_their_index() {
        let rc = places(4, 6, 2);
        assert_eq!(&rc[..8], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]);
        let at = index(4, 6, 2);
        for (i, &(r, c)) in rc.iter().enumerate() {
            assert_eq!(at[r * 6 + c], i);
        }
    }

    /// The tower on a tiny random checkpoint: rounded at the bf16 reader's points it is within bf16's rounding of itself in f32, a layer alone on its
    /// input is the tower's own step, the projector alone its last, and other pixels are other rows.
    #[test]
    fn a_tiny_tower() {
        let t = tiny_tower(11);
        let (gh, gw) = (4, 6);
        let mut s = 5u64;
        let px: Vec<f32> = (0..gh * gw * 24)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let a = t.run(&px, gh, gw, Rounding::Once).unwrap();
        let f = t.run(&px, gh, gw, Rounding::F32).unwrap();
        assert_eq!((a.out.len(), a.after.len()), (6 * 24, 3));
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&f.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 3e-2 && far > 0.0, "{far}");
        assert_eq!(t.layer_at(1, &a.after[0], gh, gw, Rounding::Once).unwrap(), a.after[1]);
        assert_eq!(t.layer_at(2, &a.after[1], gh, gw, Rounding::Once).unwrap(), a.after[2]);
        assert_eq!(t.project_at(&a.after[2], Rounding::Once), a.out);
        let other: Vec<f32> = px.iter().map(|x| -x).collect();
        assert_ne!(t.run(&other, gh, gw, Rounding::F32).unwrap().out, f.out);
    }

    /// A small tower of tiles with window projectors (tiles of 4 x 4 patches of 2 x 2 pixels, two plain layers, windows of 2 x 2 with one query: a
    /// mean after the first layer, two corners after the second) and its roles.
    pub(crate) fn tiny_tiles() -> (TowerDesc, VisionRoles) {
        use crate::runtime::kinds::{Pick, Tap, Tiles, Windows};
        use crate::runtime::names::{part, roles};
        let plain = TowerLayer { mixer: TowerMixer::Plain { heads: 2, act: Act::GeluTanh }, inter: 40, eps: 1e-6 };
        let taps = vec![
            Tap { after: 1, pick: Pick::Mean, layer: 0 },
            Tap { after: 2, pick: Pick::Corner(0), layer: 1 },
            Tap { after: 2, pick: Pick::Corner(3), layer: 2 },
        ];
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 2, frames: 1, merge: 1, frame_major: false, channel_last: false },
            hidden: 32,
            embed: PatchEmbed::BiasPositions { side: 4 },
            layers: vec![plain; 2],
            projector: TowerOut::Windows(Windows { norm_eps: 1e-6, window: 2, queries: 1, heads: 2, inter: 48, act: Act::Gelu, eps: 1e-12, out: 24, taps }),
            splice: Splice { image_token: 9, place: "<i>", positions: ImagePositions::Sequence, marks: None, after_norm: false },
            tiles: Some(Tiles { side: 8, grids: vec![(8, 8), (8, 16)] }),
            slices: None,
            crops: None,
            views: None,
        };
        let mut own = roles(part::TILE_TOWER, "t", 0, |_| true);
        for k in 0..3 {
            own.extend(roles(part::WINDOW, &format!("w.{k}"), 0, |_| true).into_iter().map(|(r, s)| (format!("p{k}.{r}"), s)));
        }
        let blocks = (0..2).map(|l| roles(part::TILE_LAYER, &format!("t.layers.{l}"), 0, |_| true)).collect();
        (t, VisionRoles { own, blocks })
    }

    /// `tiny_tiles`'s tower with weights drawn from `seed`.
    pub(crate) fn tiny_tiles_tower(seed: u64) -> RefTower {
        let (t, roles) = tiny_tiles();
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let (h, i, qi, out) = (32, 40, 48, 24);
        let size = |n: &str| -> usize {
            match () {
                _ if n.ends_with("patch_embedding.weight") => h * 12,
                _ if n.ends_with("position_embedding.weight") => 16 * h,
                _ if n.ends_with("image_positions") => 4 * h,
                _ if n.ends_with("fc1.weight") || n.ends_with("fc2.weight") => i * h,
                _ if n.ends_with("fc1.bias") => i,
                _ if n.ends_with("intermediate_query.dense.weight") || n.ends_with("output_query.dense.weight") => qi * h,
                _ if n.ends_with("intermediate_query.dense.bias") => qi,
                _ if n.ends_with("out_linear.weight") => out * h,
                _ if n.ends_with("out_linear.bias") => out,
                _ if n.ends_with("_proj.weight") || n.ends_with("y.weight") || n.ends_with("value.weight") || n.ends_with("output.dense.weight") => h * h,
                _ => h,
            }
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = (n.to_lowercase().contains("norm") || n.contains("layer_norm")) && n.ends_with("weight");
            let scale = if n.ends_with("bias") { 0.2 } else { 0.6 };
            let vals: Vec<f32> = (0..size(n)).map(|_| bf16(if norm { 1.0 + u() * 0.2 } else { u() * scale })).collect();
            w.insert(n.clone(), vals);
        }
        RefTower::load(&t, &roles, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// A tower of tiles on a tiny random checkpoint, three tiles: rounded at the bf16 reader's points it is within bf16's rounding of itself in f32;
    /// a layer alone on its input is the tower's own step and each projector alone on the rows its tap reads is its part of the tower's rows; a
    /// tile's rows are of that tile's patches alone; a window's query is of its window's rows alone, and a corner's of other rows than the mean's.
    #[test]
    fn a_tiny_tower_of_tiles() {
        let t = tiny_tiles_tower(17);
        let (tiles, tile, pd, h, out) = (3, 16, 12, 32, 24);
        let mut s = 5u64;
        let px: Vec<f32> = (0..tiles * tile * pd)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let a = t.run(&px, tiles * 4, 4, Rounding::Once).unwrap();
        let f = t.run(&px, tiles * 4, 4, Rounding::F32).unwrap();
        // (three projectors, each a row a window: four a tile)
        assert_eq!((a.out.len(), a.after.len(), a.embedded.len()), (3 * tiles * 4 * out, 2, tiles * tile * h));
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&f.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 5e-2 && far > 0.0, "{far}");
        assert_eq!(t.embed_at(&px, Rounding::Once), a.embedded);
        assert_eq!(t.layer_at(1, &a.after[0], tiles * 4, 4, Rounding::Once).unwrap(), a.after[1]);
        let set = tiles * 4 * out;
        assert_eq!(t.window_at(0, &a.after[0], Rounding::Once).unwrap(), a.out[..set]);
        assert_eq!(t.window_at(2, &a.after[1], Rounding::Once).unwrap(), a.out[2 * set..]);
        assert_ne!(a.out[set..2 * set], a.out[2 * set..], "two corners are two rows");
        // (a tile's patches changed: the other tiles' rows are the ones they were, every stage)
        let mut other = px.clone();
        other[tile * pd..2 * tile * pd].reverse();
        let b = t.run(&other, tiles * 4, 4, Rounding::Once).unwrap();
        for (x, y, row) in [(&a.after[1], &b.after[1], tile * h), (&a.out, &b.out, 4 * out)] {
            let sets = x.len() / (tiles * row);
            for k in 0..sets {
                let at = |tl: usize| (k * tiles + tl) * row..(k * tiles + tl + 1) * row;
                assert_eq!((x[at(0)] == y[at(0)], x[at(1)] == y[at(1)], x[at(2)] == y[at(2)]), (true, false, true), "set {k}");
            }
        }
        // (one row of the first tile's top right window changed, at the tower's rows the projectors read: the first projector's other three rows of
        // the tile, its other windows', are the ones they were; and the corner that does not read the row is not moved by it through its query, only
        // through the window's keys)
        let mut moved = a.after[0].clone();
        moved[3 * h..4 * h].reverse();
        let (w0, w1) = (t.window_at(0, &a.after[0], Rounding::Once).unwrap(), t.window_at(0, &moved, Rounding::Once).unwrap());
        let differ: Vec<usize> = (0..tiles * 4).filter(|&i| w0[i * out..(i + 1) * out] != w1[i * out..(i + 1) * out]).collect();
        assert_eq!(differ, [1]);
        assert!(t.window_at(3, &a.after[0], Rounding::Once).is_err() && t.window_at(0, &a.after[0][..h], Rounding::Once).is_err());
    }

    /// A small tower of slices (patches of 2 x 2 pixels, a table of 4 x 4 places, a plain layer, the window merge, a plain layer, the merger into 24)
    /// and its roles.
    pub(crate) fn tiny_slices() -> (TowerDesc, VisionRoles) {
        use crate::runtime::describe::Source;
        use crate::runtime::kinds::{SliceMarks, Slices};
        use crate::runtime::names::{part, roles};
        let plain = TowerLayer { mixer: TowerMixer::Plain { heads: 2, act: Act::GeluTanh }, inter: 40, eps: 1e-6 };
        let merge = TowerLayer { mixer: TowerMixer::WindowMerge { heads: 2, window: 2, act: Act::GeluTanh }, inter: 64, eps: 1e-6 };
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 2, frames: 1, merge: 2, frame_major: false, channel_last: false },
            hidden: 32,
            embed: PatchEmbed::BiasBuckets { side: 4 },
            layers: vec![plain, merge, plain],
            projector: TowerOut::Mlp(Projector {
                norm_eps: 1e-6,
                hidden: 48,
                act: Act::Gelu,
                out: 24,
                bias: true,
                merged_norm: Some(1e-6),
                merging: false,
                post_norm: None,
                post_rms: None,
                bare: false,
                out_rms: None,
            }),
            splice: Splice { image_token: 9, place: "<i>", positions: ImagePositions::Canvas, marks: None, after_norm: false },
            tiles: None,
            slices: Some(Slices { scale: 8, most: 4, block: 8, marks: Some(SliceMarks { image: [1, 2], slice: [3, 4], newline: 5 }) }),
            crops: None,
            views: None,
        };
        let mut own = roles(part::TILE_TOWER, "t", 0, |_| true);
        own.extend(roles(part::SLICE_TOWER_NORM, "t", 0, |_| true));
        own.extend(roles(part::SLICE_MERGER, "m", 0, |_| true));
        let blocks: Vec<Vec<(String, Source)>> = vec![
            roles(part::TILE_LAYER, "t.encoder.layers.0", 0, |_| true),
            roles(part::WINDOW_MERGE, "t.vit_merger", 0, |_| true),
            roles(part::TILE_LAYER, "t.encoder.layers.1", 0, |_| true),
        ];
        (t, VisionRoles { own, blocks })
    }

    /// `tiny_slices`'s tower with weights drawn from `seed`.
    pub(crate) fn tiny_slices_tower(seed: u64) -> RefTower {
        let (t, roles) = tiny_slices();
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let (h, i, mi) = (32, 40, 64);
        let size = |n: &str| -> usize {
            match () {
                _ if n.ends_with("patch_embedding.weight") => h * 12,
                _ if n.ends_with("position_embedding.weight") => 16 * h,
                _ if n.ends_with("fc1.weight") || n.ends_with("fc2.weight") => i * h,
                _ if n.ends_with("fc1.bias") => i,
                _ if n == "t.vit_merger.pre_norm.weight" || n == "t.vit_merger.pre_norm.bias" => 4 * h,
                _ if n == "t.vit_merger.linear_1.weight" => mi * 4 * h,
                _ if n == "t.vit_merger.linear_1.bias" => mi,
                _ if n == "t.vit_merger.linear_2.weight" => h * mi,
                _ if n == "m.pre_norm.weight" || n == "m.pre_norm.bias" => 4 * h,
                _ if n == "m.linear_1.bias" => 48,
                _ if n == "m.linear_1.weight" => 48 * 4 * h,
                _ if n == "m.linear_2.weight" => 24 * 48,
                _ if n == "m.linear_2.bias" => 24,
                _ if n.ends_with("_proj.weight") => h * h,
                _ => h,
            }
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = (n.contains("norm") || n.contains("layer_norm")) && n.ends_with("weight");
            let scale = if n.ends_with("bias") { 0.2 } else { 0.6 };
            let vals: Vec<f32> = (0..size(n)).map(|_| bf16(if norm { 1.0 + u() * 0.2 } else { u() * scale })).collect();
            w.insert(n.clone(), vals);
        }
        RefTower::load(&t, &roles, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// A tower of slices on a tiny random checkpoint, a thumbnail of 4 x 4 patches and a slice of 8 x 4: rounded at the bf16 reader's points it is
    /// within bf16's rounding of itself in f32; a layer alone on its input is the tower's own step, the window merge's grid a quarter as many rows and
    /// the projector a row of each block of 2 x 2 of them; a crop's rows are of that crop's patches alone; the bucketed places are each crop's own.
    #[test]
    fn a_tiny_tower_of_slices() {
        let t = tiny_slices_tower(23);
        let (crops, pd, out) = ([(4usize, 4usize), (8, 4)], 12, 24);
        let n = 16 + 32;
        let mut s = 7u64;
        let px: Vec<f32> = (0..n * pd)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let a = t.run_crops(&px, &crops, Rounding::Once).unwrap();
        let f = t.run_crops(&px, &crops, Rounding::F32).unwrap();
        // (a row of 24 for each block of 4 x 4 patches: one for the thumbnail, two for the slice)
        assert_eq!((a.out.len(), a.after.len(), a.after[0].len(), a.after[1].len(), a.after[2].len()), (3 * out, 3, n * 32, n * 8, n * 8));
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&f.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 5e-2 && far > 0.0, "{far}");
        assert_eq!(t.layer_at_crops(1, &a.after[0], &crops, Rounding::Once).unwrap(), a.after[1]);
        assert_eq!(t.layer_at_crops(2, &a.after[1], &crops, Rounding::Once).unwrap(), a.after[2]);
        assert_eq!(t.project_at(&a.after[2], Rounding::Once), a.out);
        // (the slice's patches changed: the thumbnail's rows are the ones they were, every stage)
        let mut other = px.clone();
        other[16 * pd..].reverse();
        let b = t.run_crops(&other, &crops, Rounding::Once).unwrap();
        for (x, y, first) in
            [(&a.after[0], &b.after[0], 16 * 32), (&a.after[1], &b.after[1], 4 * 32), (&a.after[2], &b.after[2], 4 * 32), (&a.out, &b.out, out)]
        {
            assert!(x[..first] == y[..first] && x[first..] != y[first..]);
        }
        // (a crop's places are bucketed over its own grid: the same patches as a crop of 8 x 4 and as two of 4 x 4 take other rows of the table)
        let two = t.embed_crops(&px[16 * pd..], &[(4, 4), (4, 4)], Rounding::Once).unwrap();
        assert_ne!(two, a.embedded[16 * 32..]);
        assert!(t.run_crops(&px, &[(4, 4), (4, 6)], Rounding::Once).is_err() && t.layer_at_crops(3, &a.after[2], &crops, Rounding::Once).is_err());
    }

    /// The convolution reads a patch's neighbours in the grid, not in the blocks' order: a tower whose first layer's taps are the centre alone gives a
    /// patch's row from its own pixels, and with the tap to the right alone, from the patch on its right (zeros past the image's edge).
    #[test]
    fn the_convolution_is_over_the_grid() {
        let mut t = tiny_tower(3);
        let (gh, gw, h) = (2, 4, 32);
        let x: Vec<f32> = (0..gh * gw * h).map(|i| bf16(((i * 7 + 3) % 23) as f32 / 23.0 - 0.4)).collect();
        let set = |t: &mut RefTower, tap: usize| {
            let Mix::Conv { taps, .. } = &mut t.layers[0].mix else { unreachable!() };
            taps.iter_mut().enumerate().for_each(|(i, w)| *w = if i % 9 == tap { 1.0 } else { 0.0 });
        };
        // (the centre alone: a patch's output is of its own row, so two images that differ in another patch agree at this one)
        set(&mut t, 4);
        let a = t.layer_at(0, &x, gh, gw, Rounding::F32).unwrap();
        let mut y = x.clone();
        // (another row, not its negative: a gate times its input is the same for a row and its negative)
        y[..h].reverse();
        let b = t.layer_at(0, &y, gh, gw, Rounding::F32).unwrap();
        assert_ne!(a[..h], b[..h]);
        assert_eq!(a[h..], b[h..]);
        // (the tap to the right alone: patch (0, 1), second in the blocks' order, reads (0, 2), fifth; patch (0, 0)'s change reaches no one)
        set(&mut t, 5);
        let a = t.layer_at(0, &x, gh, gw, Rounding::F32).unwrap();
        let mut y = x.clone();
        y[4 * h..5 * h].reverse();
        let b = t.layer_at(0, &y, gh, gw, Rounding::F32).unwrap();
        let differ: Vec<usize> = (0..gh * gw).filter(|&i| a[i * h..(i + 1) * h] != b[i * h..(i + 1) * h]).collect();
        // (the changed patch itself, through the residual, and its left neighbour, through the tap)
        assert_eq!(differ, [1, 4]);
    }

    /// Step 5's convolution read as a product (`conv_rows`) is the convolution written out: 3 x 3 weights over a picture with a border of zeros, stride 2,
    /// a place every second row and column; over a picture whose sides are odd too (52 patches a side are 26, then 13, then 7).
    #[test]
    fn a_convolution_read_as_a_product_is_the_convolution() {
        let (inp, out) = (3usize, 2usize);
        for (gh, gw) in [(4usize, 6usize), (5, 3), (2, 2)] {
            let x: Vec<f32> = (0..gh * gw * inp).map(|i| ((i * 37) % 11) as f32 - 5.0).collect();
            let w: Vec<f32> = (0..out * inp * 9).map(|i| ((i * 13) % 7) as f32 - 3.0).collect();
            let b = vec![0.5f32, -1.5];
            let got = conv_rows(&(w.clone(), b.clone()), &x, gh, gw, Rounding::F32);
            let (oh, ow) = ((gh + 2 - 3) / 2 + 1, (gw + 2 - 3) / 2 + 1);
            assert_eq!(got.len(), oh * ow * out, "{gh} x {gw}");
            for (r, c, o) in (0..oh).flat_map(|r| (0..ow).flat_map(move |c| (0..out).map(move |o| (r, c, o)))) {
                let mut want = b[o];
                for (ch, y, z) in (0..inp).flat_map(|ch| (0..3).flat_map(move |y| (0..3).map(move |z| (ch, y, z)))) {
                    let (py, pz) = (2 * r as i64 + y as i64 - 1, 2 * c as i64 + z as i64 - 1);
                    if (0..gh as i64).contains(&py) && (0..gw as i64).contains(&pz) {
                        want += w[((o * inp + ch) * 3 + y) * 3 + z] * x[(py as usize * gw + pz as usize) * inp + ch];
                    }
                }
                assert_eq!(got[(r * ow + c) * out + o], want, "{gh} x {gw}: ({r}, {c}) channel {o}");
            }
        }
    }

    /// A small tower of windowed layers (Muse Spark's kind: patches of 2 x 2 pixels two frames deep, a frame's channels in turn, in blocks of 2 x 2; a
    /// table of 2 x 2; a layer over windows of 2 x 2 patches, one over the image and one over windows again, heads of 16; an adapter) and its roles.
    pub(crate) fn tiny_windowed() -> (TowerDesc, VisionRoles) {
        use crate::runtime::kinds::Adapter;
        use crate::runtime::names::{part, roles};
        let layer = |window: usize| TowerLayer { mixer: TowerMixer::Windowed { heads: 2, act: Act::Gelu, theta: 10_000.0, window }, inter: 40, eps: 1e-5 };
        let t = TowerDesc {
            patches: Patches { channels: 3, patch: 2, frames: 2, merge: 2, frame_major: true, channel_last: false },
            hidden: 32,
            embed: PatchEmbed::LinearTable { side: 2, eps: 1e-5 },
            layers: vec![layer(2), layer(0), layer(2)],
            projector: TowerOut::Adapter(Adapter { norm_eps: 1e-5, hidden: 48, act: Act::Gelu, out: 24 }),
            splice: Splice { image_token: 9, place: "<i>", positions: ImagePositions::Sequence, marks: Some(["<s>", "<e>"]), after_norm: false },
            tiles: None,
            slices: None,
            crops: None,
            views: None,
        };
        let mut own = roles(part::MUSE_TOWER, "t", 0, |_| true);
        own.extend(roles(part::MUSE_ADAPTER, "m", 0, |_| true));
        let blocks = (0..3).map(|l| roles(part::MUSE_TOWER_LAYER, &format!("t.layers.{l}"), 0, |_| true)).collect();
        (t, VisionRoles { own, blocks })
    }

    /// `tiny_windowed`'s tower with weights drawn from `seed`.
    pub(crate) fn tiny_windowed_tower(seed: u64) -> RefTower {
        let (t, roles) = tiny_windowed();
        let mut s = seed;
        let mut u = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let (h, i) = (32, 40);
        let size = |n: &str| -> usize {
            match () {
                _ if n.ends_with("patch_embedding.weight") => h * 24,
                _ if n.ends_with("position_embedding_table.weight") => 4 * h,
                _ if n.ends_with("fc1.weight") && n.starts_with("m.") => 48 * 4 * h,
                _ if n.ends_with("fc2.weight") && n.starts_with("m.") => 48 * 48,
                _ if n.ends_with("vision_projection.weight") => 24 * 48,
                _ if n.ends_with("fc1.weight") || n.ends_with("fc2.weight") => i * h,
                _ if n.ends_with("fc1.bias") => i,
                _ if n.ends_with("proj.weight") => h * h,
                _ => h,
            }
        };
        let mut w = std::collections::HashMap::new();
        for (_, src) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(n) = src else { unreachable!() };
            let norm = (n.contains("norm") || n.contains("ln_")) && n.ends_with("weight");
            let scale = if n.ends_with("bias") { 0.2 } else { 0.6 };
            let vals: Vec<f32> = (0..size(n)).map(|_| bf16(if norm { 1.0 + u() * 0.2 } else { u() * scale })).collect();
            w.insert(n.clone(), vals);
        }
        RefTower::load(&t, &roles, &|n: &str| w.get(n).map(|x| (vec![x.len()], x.clone()))).unwrap()
    }

    /// A tower of windowed layers on a tiny random checkpoint, an image of 4 x 6 patches: rounded at the bf16 reader's points it is within bf16's
    /// rounding of itself in f32; a layer alone on its input is the tower's own step and the adapter alone its last; after a windowed layer a patch's
    /// row is of its window's patches alone, after the layer over the image of every patch; a block of four patches is one row of the adapter.
    #[test]
    fn a_tiny_tower_of_windows() {
        let t = tiny_windowed_tower(23);
        let (gh, gw) = (4, 6);
        let mut s = 7u64;
        let px: Vec<f32> = (0..gh * gw * 24)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                bf16((s >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0)
            })
            .collect();
        let a = t.run(&px, gh, gw, Rounding::Once).unwrap();
        let f = t.run(&px, gh, gw, Rounding::F32).unwrap();
        assert_eq!((a.out.len(), a.after.len()), (6 * 24, 3));
        let scale = f.out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let far = a.out.iter().zip(&f.out).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / scale;
        assert!(far < 3e-2 && far > 0.0, "{far}");
        for l in 1..3 {
            assert_eq!(t.layer_at(l, &a.after[l - 1], gh, gw, Rounding::Once).unwrap(), a.after[l], "layer {l}");
        }
        assert_eq!(t.project_at(&a.after[2], Rounding::Once), a.out);
        // (the patches of the window of 2 x 2 at the top right, blocks 2 of the blocks' order, their pixels changed: after the first layer, a windowed
        // one, the rows of every other window's patches are as they were; after the second, over the image, none of them is)
        let mut other = px.clone();
        for v in &mut other[2 * 4 * 24..3 * 4 * 24] {
            *v = -*v;
        }
        let b = t.run(&other, gh, gw, Rounding::Once).unwrap();
        let rows = |x: &[f32], p: usize| x[p * 32..(p + 1) * 32].to_vec();
        for p in 0..gh * gw {
            let inside = (8..12).contains(&p);
            assert_eq!(rows(&a.after[0], p) == rows(&b.after[0], p), !inside, "patch {p} after the windowed layer");
            assert_ne!(rows(&a.after[1], p), rows(&b.after[1], p), "patch {p} after the layer over the image");
        }
    }

    /// The table's taps of Muse Spark's patch stage are transformers 5.18.0's (`get_vision_interpolation_indices_and_weights` of the grid with its
    /// sides crossed, as its patch embedder asks for them, over a table of 4 x 4), taken apart from this code: on grids of 6 x 10 and 2 x 8 patches a
    /// tap outside the table weighs nothing and the picture's place is read crossed; on a square one each patch takes its own row of the table.
    #[test]
    fn the_tables_taps_are_the_releases() {
        use crate::runtime::kinds::table_taps;
        let want: [(usize, usize, usize, [usize; 4], [f32; 4]); 10] = [
            (6, 10, 0, [0, 0, 0, 0], [0.0, 0.0, 0.0, 0.5833333730697632]),
            (6, 10, 1, [0, 1, 0, 1], [0.0, 0.0, 0.3499999940395355, 0.3499999940395355]),
            (6, 10, 7, [0, 1, 4, 5], [0.44999998807907104, 0.44999998807907104, 0.050000011920928955, 0.050000011920928955]),
            (6, 10, 13, [0, 1, 4, 5], [0.25, 0.25, 0.25, 0.25]),
            (6, 10, 29, [7, 7, 11, 11], [0.5833333134651184, 0.0, 0.24999994039535522, 0.0]),
            (6, 10, 59, [15, 15, 15, 15], [0.5833333134651184, 0.0, 0.0, 0.0]),
            (2, 8, 0, [0, 1, 0, 1], [0.0, 0.0, 0.375, 0.375]),
            (2, 8, 1, [2, 3, 2, 3], [0.0, 0.0, 0.375, 0.375]),
            (2, 8, 7, [6, 7, 10, 11], [0.375, 0.375, 0.125, 0.125]),
            (2, 8, 13, [10, 11, 14, 15], [0.125, 0.125, 0.375, 0.375]),
        ];
        for (gh, gw, i, at, w) in want {
            let got = table_taps(i / gw, i % gw, gh, gw, 4);
            assert_eq!((got.map(|x| x.0), got.map(|x| x.1)), (at, w), "{gh} x {gw}, patch {i}");
        }
        for i in 0..16 {
            assert_eq!(table_taps(i / 4, i % 4, 4, 4, 4)[0], (i, 1.0), "patch {i}");
        }
    }

    /// Inkling 2's learned table (`kinds::edge_taps`) against transformers 5.23.0's `get_vision_interpolation_indices_and_weights` (a table of 32 rows a
    /// side, bilinear, corners not aligned): grids under the table's rows, of them and past them, a corner's taps held in the table. The same places in the
    /// same order, each weight within 1e-6.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn inkling_2s_table_is_read_as_transformers_does_it() {
        use crate::runtime::kinds::edge_taps;
        type Case = ((usize, usize), (usize, usize), [(usize, f32); 4]);
        let want: [Case; 9] = [
            ((10, 26), (0, 0), [(32, 0.7961537837982178), (33, 0.10384617000818253), (64, 0.08846155554056168), (65, 0.011538466438651085)]),
            ((10, 26), (5, 8), [(553, 0.03461550176143646), (554, 0.8653841018676758), (585, 0.0038461831863969564), (586, 0.09615419805049896)]),
            ((10, 26), (9, 25), [(958, 0.011538549326360226), (959, 0.08846183121204376), (990, 0.10384650528430939), (991, 0.7961531281471252)]),
            ((32, 32), (16, 10), [(522, 1.0), (523, 0.0), (554, 0.0), (555, 0.0)]),
            ((32, 32), (31, 31), [(1023, 1.0), (1023, 0.0), (1023, 0.0), (1023, 0.0)]),
            ((4, 80), (0, 0), [(96, 0.15000000596046448), (96, 0.3499999940395355), (128, 0.15000000596046448), (128, 0.3499999940395355)]),
            ((4, 80), (3, 79), [(895, 0.35000038146972656), (895, 0.14999961853027344), (927, 0.35000038146972656), (927, 0.14999961853027344)]),
            ((50, 2), (0, 0), [(7, 0.09000000357627869), (8, 0.09000000357627869), (7, 0.4099999964237213), (8, 0.4099999964237213)]),
            ((50, 2), (49, 1), [(1015, 0.4099998474121094), (1016, 0.4099998474121094), (1015, 0.09000015258789062), (1016, 0.09000015258789062)]),
        ];
        for ((gh, gw), (row, col), taps) in want {
            let got = edge_taps(row, col, gh, gw, 32);
            for (a, b) in got.iter().zip(&taps) {
                assert!(a.0 == b.0 && (a.1 - b.1).abs() < 1e-6, "{gh} x {gw}, ({row}, {col}): {got:?} for {taps:?}");
            }
        }
    }

    /// How a rotary's angle is taken (`kinds::Angles`): its cos and sin in f32, or the angle rounded to bf16 first (ties to even) and each of the two after.
    #[test]
    fn a_rotarys_angles_are_exact_or_rounded_first() {
        use crate::runtime::kinds::Angles;
        for a in [0.0f32, 1.0, 13.7, 401.3] {
            assert_eq!(Angles::Exact.of(a), [a.cos(), a.sin()]);
            let r = Angles::Rounded.of(a);
            assert!(r.iter().all(|v| v.to_bits() & 0xffff == 0), "{a}: {r:?}");
        }
        // (13.7 in bf16 is 13.6875; 257 is halfway between 256 and 258, to the even one)
        assert!((Angles::Rounded.of(13.7)[0] - 13.6875f32.cos()).abs() < 4e-3);
        assert!((Angles::Rounded.of(257.0)[1] - 256f32.sin()).abs() < 4e-3);
    }

    /// SigLIP 2's table resized with antialiasing (`kinds::smooth_taps`) against torch 2.13's own weights, read off its `interpolate` of a 16 x 16 table of
    /// unit rows (bilinear, corners not aligned, antialias on): a grid of 10 x 24 patches, whose rows are under the table's (six taps) and whose columns
    /// are past them; one of 4 x 40 (sixteen); the table's own size, each patch its own row. The same places, each weight within 1e-6, their sum 1.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn siglip_2s_table_is_resized_as_torch_does_it() {
        use crate::runtime::kinds::smooth_taps;
        type Case = ((usize, usize), (usize, usize), Vec<(usize, f32)>);
        let want: Vec<Case> = vec![
            ((10, 24), (0, 0), vec![(0, 0.590909064), (16, 0.409090906)]),
            (
                (10, 24),
                (5, 8),
                vec![(117, 0.0999999046), (118, 0.0200000256), (133, 0.433333158), (134, 0.0866668299), (149, 0.299999982), (150, 0.0600001328)],
            ),
            ((10, 24), (9, 23), vec![(239, 0.409090996), (255, 0.590909004)]),
            ((16, 16), (8, 5), vec![(133, 1.0)]),
            ((4, 40), (0, 0), vec![(0, 0.178571433), (16, 0.25), (32, 0.25), (48, 0.178571433), (64, 0.107142858), (80, 0.0357142873)]),
            ((4, 40), (3, 39), vec![(175, 0.0357142873), (191, 0.107142858), (207, 0.178571433), (223, 0.25), (239, 0.25), (255, 0.178571433)]),
            ((18, 30), (9, 10), vec![(117, 0.0499997884), (118, 0.00555555569), (133, 0.849999845), (134, 0.0944448262)]),
        ];
        for ((gh, gw), (row, col), taps) in want {
            let got = smooth_taps(row, col, gh, gw, 16);
            assert_eq!(got.iter().map(|x| x.0).collect::<Vec<_>>(), taps.iter().map(|x| x.0).collect::<Vec<_>>(), "{gh} x {gw}, ({row}, {col})");
            for (a, b) in got.iter().zip(&taps) {
                assert!((a.1 - b.1).abs() < 1e-6, "{gh} x {gw}, ({row}, {col}): {a:?} for {b:?}");
            }
        }
        assert_eq!(smooth_taps(2, 13, 4, 40, 16).len(), 16);
        for (gh, gw) in [(3, 5), (16, 16), (7, 90)] {
            for i in 0..gh * gw {
                let s: f32 = smooth_taps(i / gw, i % gw, gh, gw, 16).iter().map(|x| x.1).sum();
                assert!((s - 1.0).abs() < 1e-6, "{gh} x {gw}, patch {i}: {s}");
            }
        }
    }

    /// RADIO's table resized and cut (`kinds::crop_taps`) against torch 2.13's `interpolate` of the same 4 x 4 table (row r, column c: 10 r + c + a quarter
    /// of (7 r + 3 c) mod 5) to a square of the grid's longer side, bilinear, corners not aligned, in f32, its top left kept: every place within 1e-5
    /// (the four taps' sums in another order).
    #[test]
    #[allow(clippy::excessive_precision)]
    fn radios_table_is_resized_and_cut_as_torch_does_it() {
        use crate::runtime::kinds::crop_taps;
        let side = 4;
        let table: Vec<f32> = (0..side * side).map(|i| (10 * (i / side) + i % side) as f32 + 0.25 * ((7 * (i / side) + 3 * (i % side)) % 5) as f32).collect();
        let torch: [((usize, usize), &[f32]); 3] = [
            (
                (3, 5),
                &[
                    0.0,
                    1.2250001430511475,
                    2.0,
                    2.7749998569488525,
                    4.0,
                    7.350000381469727,
                    7.96250057220459,
                    8.912500381469727,
                    9.862500190734863,
                    10.475000381469727,
                    15.75,
                    16.100000381469727,
                    16.8125,
                    17.712499618530273,
                    18.5,
                ],
            ),
            (
                (7, 2),
                &[
                    0.0,
                    0.6250000596046448,
                    3.750000476837158,
                    4.215561389923096,
                    9.75,
                    9.96045970916748,
                    15.750000953674316,
                    15.928571701049805,
                    21.660717010498047,
                    21.871173858642578,
                    26.946430206298828,
                    27.411991119384766,
                    30.25,
                    30.875,
                ],
            ),
            ((2, 2), &[5.8125, 8.0625, 26.1875, 27.8125]),
        ];
        for ((gh, gw), want) in torch {
            for (i, &w) in want.iter().enumerate() {
                let got = crop_taps(i / gw, i % gw, gh, gw, side).iter().fold(0f32, |a, &(at, x)| a + table[at] * x);
                assert!((got - w).abs() <= 1e-5, "{gh} x {gw}, place {i}: {got} against {w}");
            }
        }
        // (a square of the table's own side is the table)
        assert!((0..side * side).all(|i| crop_taps(i / side, i % side, side, side, side)[0] == (i, 1.0)));
    }

    /// Hy4's table resized to a grid (`kinds::scaled_taps`) against torch 2.13's `interpolate` of the same 4 x 4 table (row r, column c: 10 r + c + a
    /// quarter of (7 r + 3 c) mod 5) with `scale_factor` (size + 0.1) / 4, bilinear, corners not aligned, in f32: every place within 1e-5 (the
    /// four taps' sums in another order).
    #[test]
    #[allow(clippy::excessive_precision)]
    fn hy4s_table_is_resized_as_torch_resizes_it() {
        use crate::runtime::kinds::scaled_taps;
        let side = 4;
        // (the role's tensor: a first row the class drops, then the table)
        let mut table = vec![-1000.0f32];
        table.extend((0..side * side).map(|i| (10 * (i / side) + i % side) as f32 + 0.25 * ((7 * (i / side) + 3 * (i % side)) % 5) as f32));
        let torch: [((usize, usize), &[f32]); 3] = [
            (
                (3, 5),
                &[
                    1.524193286895752,
                    2.585270404815674,
                    3.4067440032958984,
                    4.158641815185547,
                    5.3427414894104,
                    15.072580337524414,
                    15.410816192626953,
                    16.128122329711914,
                    17.034194946289062,
                    17.822580337524414,
                    27.713706970214844,
                    28.66567611694336,
                    29.35135841369629,
                    29.827518463134766,
                    30.463706970214844,
                ],
            ),
            (
                (7, 2),
                &[
                    0.7916666865348816,
                    2.875,
                    4.2197771072387695,
                    6.34419059753418,
                    9.816692352294922,
                    12.008174896240234,
                    15.68041706085205,
                    17.50364875793457,
                    21.571805953979492,
                    22.9789981842041,
                    27.101652145385742,
                    28.642982482910156,
                    31.04166603088379,
                    32.67856979370117,
                ],
            ),
            ((4, 4), &[0.0, 1.75, 2.25, 4.0, 10.5, 11.0, 12.75, 13.25, 21.0, 21.5, 22.0, 23.75, 30.25, 32.0, 32.5, 33.0]),
        ];
        for ((gh, gw), want) in torch {
            for (i, &w) in want.iter().enumerate() {
                let got: f32 = scaled_taps(i / gw, i % gw, gh, gw, side).iter().map(|&(at, wt)| table[at] * wt).sum();
                assert!((got - w).abs() < 1e-5, "{gh} x {gw}, place {i}: {got} where torch gives {w}");
            }
        }
    }
}
