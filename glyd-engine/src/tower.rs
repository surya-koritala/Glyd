//! A vision tower of described stages (`runtime::kinds::TowerDesc`, LFM3-VL's the first) on the GPU: the description lowered to a list of steps
//! (`lower`), each a product of the engine's dense kernels or a kernel of kernels/tower.cu (and the LayerNorm, the bias and the attention over an image's
//! patches of kernels/vision.cu), run in order on an image's patches (`vision::Image`: the Qwen-VL processors' cut, which the description's `Patches`
//! says). The tower's tensors are read from the checkpoint's mapped files for each image (no GPU memory between images), a step's set at a time. The
//! CPU reference is src/runtime/reference/tower.rs; `towercheck` (src/tower_check.rs) holds each stage to it on the engine's own input.
//!
//! A tower of tiles (`kinds::Tiles`, Granite Vision's the first) runs its steps on every tile's patches at once (`Stages::run_tiles`): the plain
//! layers' attention a tile at a time, each window projector where its tap is, its rows read back and packed into the image's set for the text
//! (`vision::TileGrid::pack`). What it returns is every set's rows, one set after another.
//!
//! A tower of slices (`kinds::Slices`, MiniCPM-V 4.7's the first) runs its steps on every crop's patches at once (`Stages::run_slices`): the plain
//! layers' attention a crop at a time, the window merge's a window at a time, after which there are a quarter as many rows; the projector's rows are
//! each crop's in its blocks' row order, a crop after a crop.
//!
//! A page of tiles (`kinds::Routes`, Granite Docling's) runs its plain layers as a tower of tiles does, some of its tiles at a time, and its rows by one of
//! two routes that a router picks (src/tower/tiled.rs). An image of squares whose tower has another before it (`kinds::DeepStem`, Unlimited OCR's) runs a
//! size of them at a time (src/tower/deep.rs).

mod deep;
mod tiled;
pub use deep::DeepNames;
pub use tiled::TILES;
use tiled::{code, ints, Flat, Seen};

use crate::dev::{copy_h2d_async, memset_async, Buf, Dev};
use crate::ffi::{err, Error, Result};
use crate::kern::{lists, Kern, RowKern, Rows};
use crate::launch;
use crate::mapped::Mapping;
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{Act, Angles, PatchEmbed, Pick, TowerDesc, TowerMixer, TowerOut};
use crate::vision::Image;
use glyd_gpu::safetensors::Checkpoint;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// The widest head the attention kernel takes (kernels/vision.cu VHD: a head's channels padded to it).
const MAX_HEAD: usize = 80;
/// vis_attn's dynamic shared memory: 320 rows of 88 bf16.
const ATTN_SMEM: u32 = 320 * 88 * 2;
/// The widest head of a tower of a whole image's Pixtral attention (kernels/vision.cu vis_attn128, kernels/tower.cu tw_heads), and its attention's
/// dynamic shared memory: 320 rows of 136 bf16.
const MAX_HEAD128: usize = 128;
const ATTN128_SMEM: u32 = 320 * 136 * 2;
/// The two's on a GPU of `Dev::block64`, one tile of keys and values deep: 192 rows.
const ATTN128_SMEM64: u32 = 192 * 136 * 2;
const ATTN96_SMEM64: u32 = 192 * 104 * 2;
/// The widest head of a windowed layer (kernels/vision.cu vis_attn96, vis_rope96: a head's channels padded to it), and its attention's dynamic shared
/// memory: 320 rows of 104 bf16.
const MAX_HEAD96: usize = 96;
const ATTN96_SMEM: u32 = 320 * 104 * 2;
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
    /// dots3.note's patch stage (`PatchEmbed::BiasRms`): the patches' pixels (padded to the products' step) through the patch product, its f32 sums and
    /// its bias rounded once, then the RMS norm: X.
    EmbedBiasRms { patch: String, bias: String, norm: String, eps: f32 },
    /// H = rms(X) by the layer's norm.
    Norm { norm: String, eps: f32 },
    /// X += o(attention(heads of the q, k, v products of H)): each query and key head normed by its own weight where the layer has one; turned by the
    /// 2-D rotary of `kinds::TowerMixer::Attention` or, `axial`, Pixtral's (`kinds::TowerMixer::Axial`: the columns on the odd frequencies, the cos and
    /// sin rounded to bf16); `pairs`, each head's q and k channels in the interleaved pairs of `kinds::TowerMixer::Axial::interleaved`. `qkv` is the
    /// three products' tensors stacked by rows, or the one that holds the three (`kinds::TowerMixer::Fused`).
    Attention {
        qkv: Vec<String>,
        o: String,
        q_norm: Option<String>,
        k_norm: Option<String>,
        heads: usize,
        kv_heads: usize,
        theta: f64,
        eps: f32,
        axial: bool,
        pairs: bool,
    },
    /// X += out(output gate * conv(input gate * input)) of the input product's rows of H.
    Conv { inp: String, taps: String, out: String, kernel: usize },
    /// X += down(silu(gate H) * (up H)).
    Mlp { gate_up: [String; 2], down: String, inter: usize },
    /// X += the routed experts of H (`kinds::TowerExperts`): the router's f32 sums read back and each patch's experts and weights chosen on the CPU; then
    /// an expert at a time its patches' rows gathered through its gated MLP (`experts`: its gate, up and down products), each times its weight, added.
    Experts { router: String, bias: String, experts: Vec<[String; 3]>, kind: crate::runtime::kinds::TowerExperts, inter: usize },
    /// The patches' rows after a layer are whole: a check may read them (stage `after`).
    Seen { after: usize },
    /// The projector: a LayerNorm of X (of X through the tower's own last RMS norm first, `post`: its weight and eps, where it has one), a block's rows
    /// as one, two products with the activation between: the image's rows.
    Project { post: Option<(String, f32)>, norm: [String; 2], up: [String; 2], down: [String; 2], hidden: usize, act: Act, eps: f32 },
    /// Mistral 3's projector (`kinds::Projector::merging`): an RMS norm of X by its weight, a block's rows' channels interleaved as one row, the merging
    /// product (no bias) into the tower's width, then two products (each with its bias where it has one) with the activation between: the image's rows.
    ProjectMerging { norm: String, merge: String, up: (String, Option<String>), down: (String, Option<String>), hidden: usize, act: Act, eps: f32 },
    /// A tower of tiles: the patches' pixels through the patch product, its bias and the learned row of each patch's place in its tile: X.
    EmbedPos { patch: String, bias: String, pos: String, side: usize },
    /// H = LayerNorm(X) by the layer's norm and its bias.
    Ln { norm: [String; 2], eps: f32 },
    /// X += o(attention(heads of the q, k and v products of H)) + its bias, each tile's patches over that tile's: every product with a bias.
    /// `qkv` and `biases` are the three products' tensors stacked by rows, or the one that holds the three.
    PlainAttention { qkv: Vec<String>, biases: Vec<String>, o: [String; 2], heads: usize },
    /// X += down(act(up H)), both products with a bias; with `scale` (`TowerMixer::Scaled`), the output times that number a channel.
    PlainMlp { up: [String; 2], down: [String; 2], inter: usize, act: Act, scale: Option<String> },
    /// Window projector `k` (`kinds::Windows`) on X as it stands (X is left): its rows, a set of the image's.
    Window { k: usize, pick: Pick, w: Box<WindowNames> },
    /// A tower of slices: the patches' pixels (padded to the products' step) through the patch product, its bias and the learned row of each patch's
    /// bucketed place in its crop: X.
    EmbedBuckets { patch: String, bias: String, pos: String, side: usize },
    /// The window merge (`kinds::TowerMixer::WindowMerge`): X += o(attention within each window of LayerNorm(X)); then X = each window's mean plus
    /// down(act(up(LayerNorm(its rows side by side)))), a window's rows consecutive: the grid `window` times smaller a side.
    WindowMerge { names: Box<MergeNames>, heads: usize, window: usize, inter: usize, act: Act, eps: f32 },
    /// A tower of slices' projector: `Project`'s, the block's row through its own LayerNorm (`merged`: its weight, its bias and eps) before the first
    /// product.
    ProjectMerged { norm: [String; 2], merged: [String; 2], merged_eps: f32, up: [String; 2], down: [String; 2], hidden: usize, act: Act, eps: f32 },
    /// A tower of windowed layers' patch stage (`PatchEmbed::LinearTable`): the patches' pixels (padded to the products' step) through the patch
    /// product, the resampled table's taps of each patch's place added, then the LayerNorm (`norm`: its weight and bias): X.
    EmbedTable { patch: String, pos: String, norm: [String; 2], eps: f32 },
    /// A windowed layer's attention (`TowerMixer::Windowed`): X += o(attention of each patch over its window's patches, or its image's where `window`
    /// is 0, the q and k turned by the 2-D rotary) of H, every product with a bias. `qkv` and `biases` are the q, k and v products' tensors stacked by
    /// rows (three, or one that holds the three: RADIO's `qkv`). With `scale` (`TowerMixer::Scaled`), the output times that number a channel; with
    /// `pairs`, a head's q and k channels in interleaved pairs, its places from the first number and its angles' cos and sin as the second says.
    WindowedAttention {
        qkv: Vec<String>,
        biases: Vec<String>,
        o: [String; 2],
        heads: usize,
        theta: f64,
        window: usize,
        scale: Option<String>,
        pairs: Option<(usize, Angles)>,
    },
    /// Inkling 2's patch stage (`PatchEmbed::LinearEdgeTable`): as `EmbedTable`, a tap past the table's edge the edge's row; before the patches' rows, where
    /// it has one, the class row, the sum of the two tensors of `class`; the LayerNorm of every row: X, the class row first.
    /// With no `norm` (Kimi-K3's), the sums are X.
    EmbedEdgeTable { patch: String, pos: String, class: Option<[String; 2]>, norm: Option<([String; 2], f32)> },
    /// MiniMax-M3.1's patch stage (`PatchEmbed::LinearNorm`): the patches' pixels (padded to the products' step) through the patch product (no bias; its
    /// tensor bf16, or f32 rounded to it here), then the LayerNorm: X.
    EmbedNorm { patch: String, norm: [String; 2], eps: f32 },
    /// H = the RMS norm of X by its weight, rounded once (`kinds::TowerMixer::Slim`'s).
    RmsOnce { norm: String, eps: f32 },
    /// An attention over the whole image (`kinds::TowerMixer::Slim`, `kinds::TowerMixer::Triaxial`): X += o(attention of the heads, `width` channels
    /// together, of the q, k and v products of H, stacked by rows), the q and k turned as `turn` says; the products with biases where it has them.
    TurnedAttention { qkv: Vec<String>, biases: Vec<String>, o: (String, Option<String>), heads: usize, width: usize, theta: f64, turn: Turn },
    /// X += down(act(up H)), both products with no bias, `inter` neurons a multiple of the products' step.
    SlimMlp { up: String, down: String, inter: usize, act: Act },
    /// The adapter (`kinds::Adapter`): a LayerNorm of X, a block's rows' channels interleaved as one row, three products with no bias, the activation
    /// after the first two: the image's rows.
    Adapt { norm: [String; 2], up: String, mid: String, down: String, hidden: usize, act: Act, eps: f32 },
    /// Hy4's patch stage (`PatchEmbed::BiasTable`) and SigLIP 2's (`PatchEmbed::BiasSmooth`): the patches' pixels (padded to the products' step) through the patch product with its bias (the
    /// f32 sums and the bias rounded once), the resized table's taps of each patch's place added: X.
    EmbedBiasTable { patch: String, bias: String, pos: String },
    /// The merger (`kinds::Merger`): an RMS norm of X by its weight, a block's rows' channels interleaved as one row, two products with a bias and the
    /// activation between: the image's rows, a row of the `newline` tensor after each row of blocks.
    Merge { norm: String, up: [String; 2], down: [String; 2], newline: String, hidden: usize, act: Act, eps: f32 },
    /// RADIO's patch stage (`PatchEmbed::LinearCropTable`): the patches' pixels (padded to the products' step) through the patch product (no bias), the
    /// resized and cut table's taps of each patch's place added; the learned rows of `prefix` before them: X, the prefix's rows first.
    EmbedCropTable { patch: String, pos: String, prefix: String },
    /// GLM-5.3's patch stage (`PatchEmbed::LinearBias`): the patches' pixels (padded to the products' step) through the patch product, its f32 sums and
    /// its bias rounded once: X.
    EmbedBias { patch: String, bias: String },
    /// GLM-5.3's attention (`kinds::TowerMixer::Clamped`): X += o(attention(heads of the one q, k and v product of H with its bias, each query and key
    /// head normed by its weight and turned by `Attention`'s 2-D rotary)) with o's bias; each biased product's f32 sums and bias rounded once.
    ClampedAttention { qkv: String, qkv_bias: String, o: [String; 2], q_norm: String, k_norm: String, heads: usize, theta: f64, eps: f32 },
    /// GLM-5.3's MLP: X += down(bf16(silu(min(gate, limit))) * clamp(up, +-limit)) of H, every product with its bias (each rounded once with its sums).
    ClampedMlp { gate_up: [String; 2], biases: [String; 2], down: [String; 2], inter: usize, limit: f32 },
    /// GLM-5.3's way into the text (`kinds::Downsample`): the RMS norm of X, a block's rows' channels interleaved through the 2 x 2 convolution and its
    /// bias, the merger's product, its LayerNorm, the GELU, the clamped gated MLP: the image's rows.
    ProjectDownsample {
        norm: String,
        merge: [String; 2],
        up: String,
        ln: [String; 2],
        gate_mid: [String; 2],
        down: String,
        inter: usize,
        limit: f32,
        rms_eps: f32,
        ln_eps: f32,
    },
    /// A windowed tower's MLP projector (`kinds::Projector`, Cosmos3-Edge's): the tower's own last LayerNorm of X (`post`: its weight and bias, and its
    /// eps) where it has one, the projector's, a block's rows side by side as one row, two products with their biases and the activation between: the
    /// image's rows. With no `norm` (`Projector::bare`, Inkling 2's), the block's row is X's rows as they are; a product with no bias has none named.
    /// `post_rms`: the tower's own last norm an RMS norm instead, rounded once, and no projector's after it; `out`: an RMS norm of the image's rows after
    /// the last product, rounded once (a weight and its eps each: Kimi-K3's).
    ProjectBlocks {
        post: Option<([String; 2], f32)>,
        post_rms: Option<(String, f32)>,
        out: Option<(String, f32)>,
        norm: Option<[String; 2]>,
        up: (String, Option<String>),
        down: (String, Option<String>),
        hidden: usize,
        act: Act,
        eps: f32,
    },
    /// MiniMax-M3.1's way into the text (`kinds::Twofold`): each patch's row of X through two products with their biases and the activation between, then
    /// a block's rows side by side as one row through two more: the image's rows.
    ProjectTwice { each_up: [String; 2], each_down: [String; 2], up: [String; 2], down: [String; 2], hidden: usize, act: Act },
    /// Step 5's way into the text (`kinds::Convs`): each square's rows of X as a picture through two convolutions of 3 x 3 and stride 2 (a weight and a
    /// bias each, into `mid` channels and into `wide`), read as products of the nine rows about each place, then the product `down`, no bias: the
    /// squares' rows, each in its row order.
    ProjectConvs { first: [String; 2], second: [String; 2], down: String, mid: usize, wide: usize },
    /// The pixel shuffle's projector (`kinds::Shuffle`): the LayerNorm of X's patches' rows where it has one (`norm`: its weight and bias, `eps`), a
    /// block's rows side by side as one row, the RMS norm of that row by `merged` (`rms_eps`), two products with no bias and the activation between:
    /// the image's rows. X's prefix rows are not read.
    Shuffle { norm: Option<[String; 2]>, eps: f32, merged: String, rms_eps: f32, up: String, down: String, hidden: usize, act: Act },
    /// Tap `k`'s merger of a route (`kinds::Routes`) on X as it stands (X is left): blocks of `block` x `block` patches' rows side by side, their LayerNorm,
    /// two products with their biases and the GELU between: a set of the page's rows, by the fine route or the coarse one.
    RouteTap { fine: bool, k: usize, block: usize, norm: [String; 2], up: [String; 2], down: [String; 2] },
    /// The page's router (`kinds::PageRouter`) reads H, the rows after the tower's last norm.
    Router,
    /// The main set by a route, of H: a LayerNorm, the blocks' rows side by side, their product with no bias, the sines of their places, a LayerNorm, the
    /// GELU, a product with no bias, a LayerNorm.
    RouteMain { fine: bool, block: usize, norm: [String; 2], up: String, mid: [String; 2], down: String, out: [String; 2] },
    /// The tower before the layers (`kinds::DeepStem`): its patch stage on the squares' pixels, the patch product with its bias and the learned rows of the
    /// places.
    DeepEmbed { patch: [String; 2], pos: String },
    /// Its layer `i`: attention over windows or the whole square with learned rows of relative places, then the MLP.
    DeepLayer { i: usize, names: Box<DeepNames> },
    /// Its neck: the 1 x 1 convolution and the 3 x 3 one, each with its norm after, and the two of stride 2: a row every 4 x 4 patches.
    DeepNeck { neck: String, norm: [String; 2], mix: String, mix_norm: [String; 2], half: String, quarter: String },
    /// X = the class's row and that tower's rows, each with its learned place, through the LayerNorm.
    DeepClass { class: String, pos: String, norm: [String; 2] },
    /// The way into the text of a tower after another (`kinds::Beside`): X's rows but the class's, beside that tower's, through one product with its bias;
    /// `newline` and `closing` the learned rows the image is laid out with.
    ProjectBeside { down: [String; 2], newline: String, closing: String },
}

/// How `Step::TurnedAttention` turns a head's channels: the even pairs by the patch's column and the odd by its row, from 0, the angles' cos and sin exact
/// (`kinds::TowerMixer::Slim`); or by the frame, the row and the column on a third of the angles each, their cos and sin rounded to bf16
/// (`kinds::TowerMixer::Triaxial`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Turn {
    InTurn,
    Thirds,
}

/// The window merge's tensors: each product's weight and its bias, its norms'.
#[derive(Clone, Debug, PartialEq)]
pub struct MergeNames {
    pub norm_in: [String; 2],
    pub qkv: [String; 3],
    pub biases: [String; 3],
    pub o: [String; 2],
    pub norm_ffn: [String; 2],
    pub up: [String; 2],
    pub down: [String; 2],
}

/// A window projector's tensors, each product's weight and its bias.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowNames {
    pub norm: [String; 2],
    pub places: String,
    pub query: String,
    pub q_norm: [String; 2],
    /// The queries' own attention: q, k and v (stacked by rows as one product), then their biases; its output's product; the norm after.
    pub own_qkv: [String; 6],
    pub own_o: [String; 2],
    pub own_norm: [String; 2],
    /// The attention over the window's keys: the queries' product; the keys' and values' (stacked), then their biases; the output's; the norm after.
    pub cross_q: [String; 2],
    pub cross_kv: [String; 4],
    pub cross_o: [String; 2],
    pub cross_norm: [String; 2],
    pub up: [String; 2],
    pub down: [String; 2],
    pub ffn_norm: [String; 2],
    pub out: [String; 2],
}

/// The steps of the tower `t` whose tensors `roles` names: what the executor runs, in order. A tower the kernels do not take is refused in words
/// (`takes`).
pub fn lower(t: &TowerDesc, roles: &VisionRoles) -> Result<Vec<Step>> {
    takes(t)?;
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let eps = match (t.embed, &t.projector) {
        (PatchEmbed::LinearRms { eps } | PatchEmbed::BiasRms { eps }, TowerOut::Mlp(_)) => eps,
        (PatchEmbed::LinearBias, TowerOut::Downsample(g)) => return lower_glm(t, roles, g),
        (PatchEmbed::BiasPositions { side }, TowerOut::Windows(w)) => return lower_tiles(t, roles, side, w),
        (PatchEmbed::BiasPositions { side }, TowerOut::Routes(g)) => return tiled::lower_page(t, roles, side, g),
        (PatchEmbed::Deep(d), TowerOut::Beside(_)) => return deep::lower(t, roles, &d),
        (PatchEmbed::BiasBuckets { side }, TowerOut::Mlp(p)) => return lower_slices(t, roles, side, p),
        (PatchEmbed::LinearTable { .. }, TowerOut::Adapter(_))
        | (PatchEmbed::BiasTable { .. }, TowerOut::Merger(_))
        | (PatchEmbed::BiasSmooth { .. } | PatchEmbed::LinearEdgeTable { .. }, TowerOut::Mlp(_))
        | (PatchEmbed::LinearEdgeTable { .. }, TowerOut::Convs(_))
        | (PatchEmbed::LinearNorm { .. }, TowerOut::Twofold(_))
        | (PatchEmbed::LinearCropTable { .. }, TowerOut::Shuffle(_)) => return lower_windowed(t, roles),
        (e, _) => return err(format!("a vision tower whose patch stage is {e:?} beside its projector: not lowered")),
    };
    let mut steps = vec![match t.embed {
        PatchEmbed::BiasRms { .. } => Step::EmbedBiasRms { patch: own("patch")?, bias: own("patch_bias")?, norm: own("embed_norm")?, eps },
        _ => Step::Embed { patch: own("patch")?, norm: own("embed_norm")?, eps },
    }];
    for (l, layer) in t.layers.iter().enumerate() {
        let of = |r: &str| roles.tensor(Some(l), r).map(str::to_string);
        steps.push(Step::Norm { norm: of("norm_in")?, eps: layer.eps });
        steps.push(match layer.mixer {
            TowerMixer::Plain { .. }
            | TowerMixer::WindowMerge { .. }
            | TowerMixer::Windowed { .. }
            | TowerMixer::Scaled { .. }
            | TowerMixer::Slim { .. }
            | TowerMixer::Triaxial { .. }
            | TowerMixer::Clamped { .. } => {
                return err(format!(
                    "a vision tower whose layer {l} is a plain layer, a window merge, a windowed layer, or Kimi-K3's, MiniMax-M3.1's or GLM-5.3's after a patch stage with an RMS norm: not lowered"
                ))
            }
            TowerMixer::Attention { heads, kv_heads, theta } => Step::Attention {
                qkv: vec![of("q")?, of("k")?, of("v")?],
                o: of("o")?,
                q_norm: Some(of("q_norm")?),
                k_norm: Some(of("k_norm")?),
                heads,
                kv_heads,
                theta,
                eps: layer.eps,
                axial: false,
                pairs: false,
            },
            TowerMixer::Axial { heads, theta, interleaved } => Step::Attention {
                qkv: vec![of("q")?, of("k")?, of("v")?],
                o: of("o")?,
                q_norm: None,
                k_norm: None,
                heads,
                kv_heads: heads,
                theta,
                eps: layer.eps,
                axial: true,
                pairs: interleaved,
            },
            TowerMixer::Fused { heads, theta, .. } => Step::Attention {
                qkv: vec![of("qkv")?],
                o: of("o")?,
                q_norm: Some(of("q_norm")?),
                k_norm: Some(of("k_norm")?),
                heads,
                kv_heads: heads,
                theta,
                eps: layer.eps,
                axial: false,
                pairs: false,
            },
            TowerMixer::GatedConv { kernel } => Step::Conv { inp: of("conv_in")?, taps: of("conv")?, out: of("conv_out")?, kernel },
        });
        steps.push(Step::Norm { norm: of("norm_ffn")?, eps: layer.eps });
        steps.push(match layer.mixer {
            TowerMixer::Fused { experts: Some(kind), .. } => Step::Experts {
                router: of("router")?,
                bias: of("router_bias")?,
                experts: (0..kind.count).map(|e| Ok([of(&format!("gate.{e}"))?, of(&format!("up.{e}"))?, of(&format!("down.{e}"))?])).collect::<Result<_>>()?,
                kind,
                inter: layer.inter,
            },
            _ => Step::Mlp { gate_up: [of("gate")?, of("up")?], down: of("down")?, inter: layer.inter },
        });
        steps.push(Step::Seen { after: l + 1 });
    }
    let Some(p) = t.projector.mlp() else { unreachable!("matched above") };
    if p.merging {
        let opt = |r: &str| -> Result<Option<String>> {
            if p.bias {
                own(r).map(Some)
            } else {
                Ok(None)
            }
        };
        steps.push(Step::ProjectMerging {
            norm: own("proj_norm")?,
            merge: own("proj_merge")?,
            up: (own("proj_up")?, opt("proj_up_bias")?),
            down: (own("proj_down")?, opt("proj_down_bias")?),
            hidden: p.hidden,
            act: p.act,
            eps: p.norm_eps,
        });
        return Ok(steps);
    }
    steps.push(Step::Project {
        post: p.post_rms.map(|eps| Ok::<_, Error>((own("post_norm")?, eps))).transpose()?,
        norm: [own("proj_norm")?, own("proj_norm_bias")?],
        up: [own("proj_up")?, own("proj_up_bias")?],
        down: [own("proj_down")?, own("proj_down_bias")?],
        hidden: p.hidden,
        act: p.act,
        eps: p.norm_eps,
    });
    Ok(steps)
}

/// The steps of a tower of tiles with window projectors: the patch stage, each plain layer up to the last one a projector reads (its norm, its
/// attention, its norm, its MLP, the place a check reads), and each projector after the layer its tap says.
fn lower_tiles(t: &TowerDesc, roles: &VisionRoles, side: usize, w: &crate::runtime::kinds::Windows) -> Result<Vec<Step>> {
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let pair = |layer: Option<usize>, r: &str| -> Result<[String; 2]> {
        Ok([roles.tensor(layer, r)?.to_string(), roles.tensor(layer, &format!("{r}_bias"))?.to_string()])
    };
    let mut steps = vec![Step::EmbedPos { patch: own("patch")?, bias: own("patch_bias")?, pos: own("pos")?, side }];
    let windows = |after: usize, steps: &mut Vec<Step>| -> Result<()> {
        for (k, tap) in w.taps.iter().enumerate().filter(|(_, tap)| tap.after == after) {
            let p = |r: &str| pair(None, &format!("p{k}.{r}"));
            let one = |r: &str| own(&format!("p{k}.{r}"));
            let ([sq, sqb], [sk, skb], [sv, svb]) = (p("self_q")?, p("self_k")?, p("self_v")?);
            let ([ck, ckb], [cv, cvb]) = (p("cross_k")?, p("cross_v")?);
            steps.push(Step::Window {
                k,
                pick: tap.pick,
                w: Box::new(WindowNames {
                    norm: p("norm")?,
                    places: one("places")?,
                    query: one("query")?,
                    q_norm: p("q_norm")?,
                    own_qkv: [sq, sk, sv, sqb, skb, svb],
                    own_o: p("self_o")?,
                    own_norm: p("self_norm")?,
                    cross_q: p("cross_q")?,
                    cross_kv: [ck, cv, ckb, cvb],
                    cross_o: p("cross_o")?,
                    cross_norm: p("cross_norm")?,
                    up: p("up")?,
                    down: p("down")?,
                    ffn_norm: p("ffn_norm")?,
                    out: p("out")?,
                }),
            });
        }
        Ok(())
    };
    windows(0, &mut steps)?;
    let last = w.taps.iter().map(|tap| tap.after).max().unwrap_or(0);
    for l in 0..last {
        lower_plain(t, roles, l, &mut steps)?;
        windows(l + 1, &mut steps)?;
    }
    Ok(steps)
}

/// Plain layer `l` of a tower of tiles: its norm, its attention, its norm, its MLP, the place a check reads.
fn lower_plain(t: &TowerDesc, roles: &VisionRoles, l: usize, steps: &mut Vec<Step>) -> Result<()> {
    let pair = |r: &str| -> Result<[String; 2]> { Ok([roles.tensor(Some(l), r)?.to_string(), roles.tensor(Some(l), &format!("{r}_bias"))?.to_string()]) };
    let layer = t.layers.get(l).ok_or_else(|| Error(format!("the tower has no layer {l}")))?;
    let TowerMixer::Plain { heads, act } = layer.mixer else { return err(format!("a tower of tiles whose layer {l} is {:?}: not lowered", layer.mixer)) };
    // (q, k and v three tensors, or one that holds the three)
    let products = if roles.tensor(Some(l), "qkv").is_ok() { vec![pair("qkv")?] } else { vec![pair("q")?, pair("k")?, pair("v")?] };
    let (qkv, biases) = products.into_iter().map(|[w, b]| (w, b)).unzip();
    steps.push(Step::Ln { norm: pair("norm_in")?, eps: layer.eps });
    steps.push(Step::PlainAttention { qkv, biases, o: pair("o")?, heads });
    steps.push(Step::Ln { norm: pair("norm_ffn")?, eps: layer.eps });
    steps.push(Step::PlainMlp { up: pair("up")?, down: pair("down")?, inter: layer.inter, act, scale: None });
    steps.push(Step::Seen { after: l + 1 });
    Ok(())
}

/// The steps of a tower of slices: the patch stage, each plain layer (its norm, its attention, its norm, its MLP, the place a check reads) and the
/// window merge where it is (the place a check reads after it), the projector with its block's norm.
fn lower_slices(t: &TowerDesc, roles: &VisionRoles, side: usize, p: &crate::runtime::kinds::Projector) -> Result<Vec<Step>> {
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let pair = |layer: Option<usize>, r: &str| -> Result<[String; 2]> {
        Ok([roles.tensor(layer, r)?.to_string(), roles.tensor(layer, &format!("{r}_bias"))?.to_string()])
    };
    let mut steps = vec![Step::EmbedBuckets { patch: own("patch")?, bias: own("patch_bias")?, pos: own("pos")?, side }];
    for (l, layer) in t.layers.iter().enumerate() {
        let at = Some(l);
        let ([q, qb], [k, kb], [v, vb]) = (pair(at, "q")?, pair(at, "k")?, pair(at, "v")?);
        match layer.mixer {
            TowerMixer::Plain { heads, act } => {
                steps.push(Step::Ln { norm: pair(at, "norm_in")?, eps: layer.eps });
                steps.push(Step::PlainAttention { qkv: vec![q, k, v], biases: vec![qb, kb, vb], o: pair(at, "o")?, heads });
                steps.push(Step::Ln { norm: pair(at, "norm_ffn")?, eps: layer.eps });
                steps.push(Step::PlainMlp { up: pair(at, "up")?, down: pair(at, "down")?, inter: layer.inter, act, scale: None });
            }
            TowerMixer::WindowMerge { heads, window, act } => steps.push(Step::WindowMerge {
                names: Box::new(MergeNames {
                    norm_in: pair(at, "norm_in")?,
                    qkv: [q, k, v],
                    biases: [qb, kb, vb],
                    o: pair(at, "o")?,
                    norm_ffn: pair(at, "norm_ffn")?,
                    up: pair(at, "up")?,
                    down: pair(at, "down")?,
                }),
                heads,
                window,
                inter: layer.inter,
                act,
                eps: layer.eps,
            }),
            other => return err(format!("a tower of slices whose layer {l} is {other:?}: not lowered")),
        }
        steps.push(Step::Seen { after: l + 1 });
    }
    let merged_eps = p.merged_norm.ok_or_else(|| Error("a tower of slices whose projector has no norm of its blocks: not lowered".into()))?;
    steps.push(Step::ProjectMerged {
        norm: [own("proj_norm")?, own("proj_norm_bias")?],
        merged: [own("proj_merged_norm")?, own("proj_merged_norm_bias")?],
        merged_eps,
        up: [own("proj_up")?, own("proj_up_bias")?],
        down: [own("proj_down")?, own("proj_down_bias")?],
        hidden: p.hidden,
        act: p.act,
        eps: p.norm_eps,
    });
    Ok(steps)
}

/// The steps of a tower of windowed layers (Muse Spark's): the patch stage with its table and norm, each layer (its norm, its attention, its norm,
/// its MLP, the place a check reads), the adapter.
fn lower_windowed(t: &TowerDesc, roles: &VisionRoles) -> Result<Vec<Step>> {
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let pair = |layer: Option<usize>, r: &str| -> Result<[String; 2]> {
        Ok([roles.tensor(layer, r)?.to_string(), roles.tensor(layer, &format!("{r}_bias"))?.to_string()])
    };
    let mut steps = vec![match t.embed {
        PatchEmbed::LinearTable { eps, .. } => Step::EmbedTable { patch: own("patch")?, pos: own("pos")?, norm: pair(None, "embed_norm")?, eps },
        PatchEmbed::LinearCropTable { .. } => Step::EmbedCropTable { patch: own("patch")?, pos: own("pos")?, prefix: own("prefix")? },
        PatchEmbed::LinearEdgeTable { eps, class, .. } => Step::EmbedEdgeTable {
            patch: own("patch")?,
            pos: own("pos")?,
            class: if class { Some([own("class")?, own("class_pos")?]) } else { None },
            norm: eps.map(|eps| Ok::<_, Error>((pair(None, "embed_norm")?, eps))).transpose()?,
        },
        PatchEmbed::LinearNorm { eps } => Step::EmbedNorm { patch: own("patch")?, norm: pair(None, "embed_norm")?, eps },
        _ => Step::EmbedBiasTable { patch: own("patch")?, bias: own("patch_bias")?, pos: own("pos")? },
    }];
    for (l, layer) in t.layers.iter().enumerate() {
        let at = Some(l);
        let of = |r: &str| roles.tensor(at, r).map(str::to_string);
        match layer.mixer {
            // (Kimi-K3's: RMS norms, no bias, q, k and v one product)
            TowerMixer::Slim { heads, width, act, theta } => {
                steps.push(Step::RmsOnce { norm: of("norm_in")?, eps: layer.eps });
                let (qkv, biases, o) = (vec![of("qkv")?], Vec::new(), (of("o")?, None));
                steps.push(Step::TurnedAttention { qkv, biases, o, heads, width, theta, turn: Turn::InTurn });
                steps.push(Step::RmsOnce { norm: of("norm_ffn")?, eps: layer.eps });
                steps.push(Step::SlimMlp { up: of("up")?, down: of("down")?, inter: layer.inter, act });
                steps.push(Step::Seen { after: l + 1 });
                continue;
            }
            // (MiniMax-M3.1's: a plain layer's norms and products, the heads turned by three axes)
            TowerMixer::Triaxial { heads, act, theta } => {
                let ([q, qb], [k, kb], [v, vb], [o, ob]) = (pair(at, "q")?, pair(at, "k")?, pair(at, "v")?, pair(at, "o")?);
                let (qkv, biases, o) = (vec![q, k, v], vec![qb, kb, vb], (o, Some(ob)));
                steps.push(Step::Ln { norm: pair(at, "norm_in")?, eps: layer.eps });
                steps.push(Step::TurnedAttention { qkv, biases, o, heads, width: t.hidden, theta, turn: Turn::Thirds });
                steps.push(Step::Ln { norm: pair(at, "norm_ffn")?, eps: layer.eps });
                steps.push(Step::PlainMlp { up: pair(at, "up")?, down: pair(at, "down")?, inter: layer.inter, act, scale: None });
                steps.push(Step::Seen { after: l + 1 });
                continue;
            }
            _ => {}
        }
        let (heads, act, theta, window, pairs) = match layer.mixer {
            TowerMixer::Windowed { heads, act, theta, window } => (heads, act, theta, window, None),
            TowerMixer::Scaled { heads, act, theta, first, angles } => (heads, act, theta, 0, Some((first, angles))),
            other => return err(format!("a tower of windowed layers whose layer {l} is {other:?}: not lowered")),
        };
        let scale = |r: &str| if pairs.is_some() { roles.tensor(at, r).map(|n| Some(n.to_string())) } else { Ok(None) };
        // (q, k and v three tensors, or one that holds the three, RADIO's)
        let (qkv, biases) = match pair(at, "qkv") {
            Ok([w, b]) => (vec![w], vec![b]),
            Err(_) => {
                let ([q, qb], [k, kb], [v, vb]) = (pair(at, "q")?, pair(at, "k")?, pair(at, "v")?);
                (vec![q, k, v], vec![qb, kb, vb])
            }
        };
        steps.push(Step::Ln { norm: pair(at, "norm_in")?, eps: layer.eps });
        steps.push(Step::WindowedAttention { qkv, biases, o: pair(at, "o")?, heads, theta, window, scale: scale("scale_in")?, pairs });
        steps.push(Step::Ln { norm: pair(at, "norm_ffn")?, eps: layer.eps });
        steps.push(Step::PlainMlp { up: pair(at, "up")?, down: pair(at, "down")?, inter: layer.inter, act, scale: scale("scale_ffn")? });
        steps.push(Step::Seen { after: l + 1 });
    }
    steps.push(match (&t.projector, t.projector.merger()) {
        (TowerOut::Adapter(a), _) => Step::Adapt {
            norm: pair(None, "proj_norm")?,
            up: own("proj_up")?,
            mid: own("proj_mid")?,
            down: own("proj_down")?,
            hidden: a.hidden,
            act: a.act,
            eps: a.norm_eps,
        },
        (_, Some(m)) => Step::Merge {
            norm: own("proj_norm")?,
            up: pair(None, "proj_up")?,
            down: pair(None, "proj_down")?,
            newline: own("newline")?,
            hidden: m.hidden,
            act: m.act,
            eps: m.norm_eps,
        },
        (TowerOut::Shuffle(m), _) => Step::Shuffle {
            norm: match m.norm_eps {
                Some(_) => Some(pair(None, "proj_norm")?),
                None => None,
            },
            eps: m.norm_eps.unwrap_or(0.0),
            merged: own("proj_merged_norm")?,
            rms_eps: m.rms_eps,
            up: own("proj_up")?,
            down: own("proj_down")?,
            hidden: m.hidden,
            act: m.act,
        },
        (TowerOut::Mlp(p), _) => Step::ProjectBlocks {
            post: p.post_norm.map(|eps| Ok::<_, Error>((pair(None, "post_norm")?, eps))).transpose()?,
            post_rms: p.post_rms.map(|eps| Ok::<_, Error>((own("post_norm")?, eps))).transpose()?,
            out: p.out_rms.map(|eps| Ok::<_, Error>((own("out_norm")?, eps))).transpose()?,
            norm: if p.bare { None } else { Some(pair(None, "proj_norm")?) },
            up: (own("proj_up")?, if p.bias { Some(own("proj_up_bias")?) } else { None }),
            down: (own("proj_down")?, if p.bias { Some(own("proj_down_bias")?) } else { None }),
            hidden: p.hidden,
            act: p.act,
            eps: p.norm_eps,
        },
        (TowerOut::Twofold(p), _) => Step::ProjectTwice {
            each_up: pair(None, "each_up")?,
            each_down: pair(None, "each_down")?,
            up: pair(None, "proj_up")?,
            down: pair(None, "proj_down")?,
            hidden: p.hidden,
            act: p.act,
        },
        (TowerOut::Convs(c), _) => {
            Step::ProjectConvs { first: pair(None, "conv1")?, second: pair(None, "conv2")?, down: own("proj_down")?, mid: c.mid, wide: c.wide }
        }
        (p, _) => return err(format!("a tower of windowed layers whose last stage is {p:?}: not lowered")),
    });
    Ok(steps)
}

/// Whether `t` is a tower of windowed layers, which `run_windowed` runs: its way into the text an adapter, a merger or a pixel shuffle, or an MLP after
/// SigLIP 2's patch stage or Inkling 2's and Kimi-K3's, or Step 5's two convolutions, or MiniMax-M3.1's two MLPs.
fn is_windowed(t: &TowerDesc) -> bool {
    let p = &t.projector;
    p.adapter().is_some()
        || p.merger().is_some()
        || p.shuffle().is_some()
        || p.convs().is_some()
        || p.twofold().is_some()
        || (p.mlp().is_some() && matches!(t.embed, PatchEmbed::BiasSmooth { .. } | PatchEmbed::LinearEdgeTable { .. }))
}

/// The heads of a tower's layer that `run_windowed` runs (`TowerMixer::Windowed`, `TowerMixer::Scaled`, `TowerMixer::Slim`, `TowerMixer::Triaxial`); None
/// of any other.
fn windowed_heads(l: &crate::runtime::kinds::TowerLayer) -> Option<usize> {
    match l.mixer {
        TowerMixer::Windowed { heads, .. } | TowerMixer::Scaled { heads, .. } | TowerMixer::Slim { heads, .. } | TowerMixer::Triaxial { heads, .. } => {
            Some(heads)
        }
        _ => None,
    }
}

/// The channels of a layer's heads together: the tower's width, or a layer's own (`TowerMixer::Slim`'s).
fn heads_width(t: &TowerDesc) -> usize {
    t.layers.iter().map(|l| if let TowerMixer::Slim { width, .. } = l.mixer { width } else { t.hidden }).fold(t.hidden, usize::max)
}

/// The width the kernels pad a head of `hd` channels to where a layer's heads are turned over one picture (`Step::TurnedAttention`): vis_attn's 80, or
/// vis_attn128's for a wider head.
fn turned_room(hd: usize) -> usize {
    if hd > MAX_HEAD {
        MAX_HEAD128
    } else {
        MAX_HEAD
    }
}

/// The width a head's values are padded to in the buffers of a tower of windowed layers, the most any of its layers' kernels writes: vis_attn96's 96,
/// which holds vis_attn's 80 too, or a turned layer's (`turned_room`).
fn windowed_room(t: &TowerDesc) -> usize {
    let layer = |m: TowerMixer| match m {
        TowerMixer::Slim { heads, width, .. } => turned_room(width / heads.max(1)),
        TowerMixer::Triaxial { heads, .. } => turned_room(t.hidden / heads.max(1)),
        _ => MAX_HEAD96,
    };
    t.layers.iter().map(|l| layer(l.mixer)).fold(MAX_HEAD96, usize::max)
}

/// Whether the kernels run the tower of windowed layers `t` (`takes`'s): RGB patches in blocks, a patch stage of a resampled table, windowed layers
/// of heads of up to 96 channels (a multiple of 8) and an MLP of GELU, an adapter of GELU, every product's widths multiples of 128 (the patch and a
/// layer's MLP padded to it).
fn takes_windowed(t: &TowerDesc) -> Result<()> {
    let h = t.hidden;
    let (hidden, out, act) = match (&t.projector, t.embed) {
        (TowerOut::Adapter(a), PatchEmbed::LinearTable { .. }) => (a.hidden, a.out, a.act),
        (TowerOut::Merger(m), PatchEmbed::BiasTable { .. }) => (m.hidden, m.out, m.act),
        (TowerOut::Shuffle(m), PatchEmbed::LinearCropTable { .. }) => (m.hidden, m.out, m.act),
        (TowerOut::Mlp(p), PatchEmbed::BiasSmooth { .. }) if p.bias && !p.merging && p.merged_norm.is_none() => (p.hidden, p.out, p.act),
        (TowerOut::Mlp(p), PatchEmbed::LinearEdgeTable { .. })
            if !p.merging && p.merged_norm.is_none() && (p.post_rms.is_none() || p.bare && p.post_norm.is_none()) =>
        {
            (p.hidden, p.out, p.act)
        }
        // (MiniMax-M3.1's: a patch stage of no table)
        (TowerOut::Twofold(p), PatchEmbed::LinearNorm { .. }) => (p.hidden, p.out, p.act),
        // (Step 5's: no activation of its own; its buffers are sized for a width doubled by each convolution)
        (TowerOut::Convs(c), PatchEmbed::LinearEdgeTable { class: false, .. }) if t.patches.merge == 4 && c.mid == 2 * h && c.wide == 4 * h => {
            (c.wide, c.out, Act::Gelu)
        }
        _ => return err(format!("a vision tower whose patch stage is {:?} beside its last stage {:?}: not this engine's", t.embed, t.projector)),
    };
    if t.patches.channels != 3 || t.patches.merge == 0 {
        return err(format!("a vision tower of windowed layers over patches of {:?}: not this engine's", t.patches));
    }
    // (an image of crops: each a square of whole blocks, its layers over the square)
    if let Some(c) = &t.crops {
        let block = t.patches.patch * t.patches.merge;
        let over = |m: TowerMixer| matches!(m, TowerMixer::Windowed { window: 0, .. } | TowerMixer::Scaled { .. });
        if block == 0
            || c.side == 0
            || c.side > c.whole
            || c.side % block != 0
            || c.whole % block != 0
            || t.embed.prefix() > 0
            || t.layers.iter().any(|l| !over(l.mixer))
        {
            return err(format!("a vision tower of crops of {} pixels and an overview of {} in blocks of {block}: not this engine's", c.side, c.whole));
        }
    }
    let mut widths = vec![h, 3 * h, h * t.patches.merge * t.patches.merge, hidden, out];
    for (l, layer) in t.layers.iter().enumerate() {
        // (Kimi-K3's and MiniMax-M3.1's: heads of up to 128 channels, over one picture)
        let turned = match layer.mixer {
            TowerMixer::Slim { heads, width, act, .. } => {
                widths.extend([width, 3 * width, layer.inter]);
                Some((heads, width, act))
            }
            TowerMixer::Triaxial { heads, act, .. } => {
                widths.push(layer.inter.next_multiple_of(STEP));
                Some((heads, h, act))
            }
            _ => None,
        };
        if let Some((heads, width, act)) = turned {
            let hd = if heads > 0 { width / heads } else { 0 };
            let fits = heads > 0 && heads * hd == width && (8..=MAX_HEAD128).contains(&hd) && hd % 8 == 0;
            if !fits || !matches!(act, Act::GeluTanh | Act::Gelu) || layer.inter == 0 || t.crops.is_some() || t.embed.prefix() > 0 {
                return err(format!(
                    "a vision tower whose layer {l} has {heads} heads over {width} and an MLP of {act:?}: the kernels take heads of up to {MAX_HEAD128} channels, a multiple of 8, and a GELU, over one picture with no rows before its patches"
                ));
            }
            continue;
        }
        let (heads, act, window) = match layer.mixer {
            TowerMixer::Windowed { heads, act, window, .. } => (heads, act, window),
            TowerMixer::Scaled { heads, act, .. } => (heads, act, 0),
            other => return err(format!("a vision tower with an adapter whose layer {l} is {other:?}: not this engine's")),
        };
        let hd = if heads > 0 { h / heads } else { 0 };
        if heads == 0 || heads * hd != h || hd > MAX_HEAD96 || hd % 8 != 0 || !matches!(act, Act::GeluTanh | Act::Gelu | Act::QuickGelu) || layer.inter == 0 {
            return err(format!(
                "a vision tower whose layer {l} has {heads} heads over {h} and an MLP of {act:?}: the kernels take heads of up to {MAX_HEAD96} channels, a multiple of 8, and a GELU"
            ));
        }
        if window % t.patches.merge != 0 {
            return err(format!("a vision tower whose layer {l} has windows of {window} patches, where its blocks are {} a side", t.patches.merge));
        }
        widths.push(layer.inter.next_multiple_of(STEP));
    }
    // (the pixel shuffle's projector: relu2, Nemotron's)
    let shuffle = t.projector.shuffle().is_some();
    if !(matches!(act, Act::GeluTanh | Act::Gelu) || (shuffle && act == Act::Relu2)) {
        return err(format!("a vision tower whose adapter or merger is of {act:?}: not this engine's"));
    }
    // (the prefix's rows are read by layers over the whole image alone, unturned: a layer in pairs gives them place 0, where nothing turns)
    let unturned = |m: TowerMixer| matches!(m, TowerMixer::Windowed { window: 0, theta, .. } if theta == 0.0) || matches!(m, TowerMixer::Scaled { .. });
    if t.embed.prefix() > 0 && t.layers.iter().any(|l| !unturned(l.mixer)) {
        return err("a vision tower whose rows before the patches are read by windows or turned by a rotary: not this engine's");
    }
    widths.retain(|&x| x == 0 || x % STEP != 0);
    if !widths.is_empty() {
        return err(format!("a vision tower with products {widths:?} wide: the engine's products take multiples of {STEP}"));
    }
    Ok(())
}

/// The steps of GLM-5.3's tower (`kinds::TowerMixer::Clamped` layers, `kinds::Downsample`) whose tensors `roles` names.
fn lower_glm(t: &TowerDesc, roles: &VisionRoles, g: &crate::runtime::kinds::Downsample) -> Result<Vec<Step>> {
    let own = |r: &str| roles.tensor(None, r).map(str::to_string);
    let mut steps = vec![Step::EmbedBias { patch: own("patch")?, bias: own("patch_bias")? }];
    for (l, layer) in t.layers.iter().enumerate() {
        let of = |r: &str| roles.tensor(Some(l), r).map(str::to_string);
        let TowerMixer::Clamped { heads, theta, limit } = layer.mixer else {
            return err(format!("GLM-5.3's tower whose layer {l} is {:?}: not lowered", layer.mixer));
        };
        steps.push(Step::Norm { norm: of("norm_in")?, eps: layer.eps });
        steps.push(Step::ClampedAttention {
            qkv: of("qkv")?,
            qkv_bias: of("qkv_bias")?,
            o: [of("o")?, of("o_bias")?],
            q_norm: of("q_norm")?,
            k_norm: of("k_norm")?,
            heads,
            theta,
            eps: layer.eps,
        });
        steps.push(Step::Norm { norm: of("norm_ffn")?, eps: layer.eps });
        steps.push(Step::ClampedMlp {
            gate_up: [of("gate")?, of("up")?],
            biases: [of("gate_bias")?, of("up_bias")?],
            down: [of("down")?, of("down_bias")?],
            inter: layer.inter,
            limit,
        });
        steps.push(Step::Seen { after: l + 1 });
    }
    steps.push(Step::ProjectDownsample {
        norm: own("proj_norm")?,
        merge: [own("proj_merge")?, own("proj_merge_bias")?],
        up: own("proj_up")?,
        ln: [own("proj_merged_norm")?, own("proj_merged_norm_bias")?],
        gate_mid: [own("proj_gate")?, own("proj_mid")?],
        down: own("proj_down")?,
        inter: g.inter,
        limit: g.limit,
        rms_eps: g.rms_eps,
        ln_eps: g.ln_eps,
    });
    Ok(steps)
}

/// Whether the kernels run GLM-5.3's tower `t` (`takes`'s): RGB patches through a product with a bias, layers of `kinds::TowerMixer::Clamped` of heads
/// of up to 80 channels (a multiple of 8) as many key heads as query heads, the merger of `kinds::Downsample` over blocks of 2 x 2; every product's
/// widths multiples of 128 (the patch padded to it).
fn takes_glm(t: &TowerDesc, g: &crate::runtime::kinds::Downsample) -> Result<()> {
    let h = t.hidden;
    if t.embed != PatchEmbed::LinearBias || t.patches.channels != 3 || t.patches.merge != 2 || t.tiles.is_some() || t.slices.is_some() {
        return err(format!("GLM-5.3's merger beside a patch stage {:?} over patches {:?}: not this engine's", t.embed, t.patches));
    }
    let mut widths = vec![h, 3 * h, 4 * h, g.out, g.inter];
    for (l, layer) in t.layers.iter().enumerate() {
        let TowerMixer::Clamped { heads, .. } = layer.mixer else {
            return err(format!("GLM-5.3's tower whose layer {l} is {:?}: not this engine's", layer.mixer));
        };
        let hd = if heads > 0 { h / heads } else { 0 };
        if heads == 0 || heads * hd != h || hd > MAX_HEAD || hd % 8 != 0 {
            return err(format!(
                "a vision tower whose layer {l} has {heads} heads over {h}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 8"
            ));
        }
        widths.push(layer.inter);
    }
    widths.retain(|&x| x == 0 || x % STEP != 0);
    if !widths.is_empty() {
        return err(format!("a vision tower with products {widths:?} wide: the engine's products take multiples of {STEP}"));
    }
    Ok(())
}

/// Whether the kernels run the tower of slices `t` (`takes`'s): RGB patches of a bias and bucketed places, cut as `kinds::Slices` says (a window merge
/// of 2 x 2 and a projector of blocks of 2 x 2, or the projector's blocks alone), plain layers of heads of up to 80 channels (a multiple of 8) and an
/// MLP of GELU, one window merge of the same heads or none, a projector with its blocks' norm, its biases and a GELU, every product's widths multiples
/// of 128 (an MLP's neurons and the patch padded to it).
fn takes_slices(t: &TowerDesc, s: &crate::runtime::kinds::Slices) -> Result<()> {
    let h = t.hidden;
    let (PatchEmbed::BiasBuckets { .. }, Some(p)) = (t.embed, t.projector.mlp()) else {
        return err("a vision tower of slices whose patch stage has no bucketed places, or with no MLP projector: not this engine's");
    };
    let merges = t.layers.iter().filter(|l| matches!(l.mixer, TowerMixer::WindowMerge { .. })).count();
    // (a token's patches a side: the window merge's 2 times the projector's 2, or the projector's alone)
    let cell = if merges > 0 { 4 } else { 2 };
    if t.patches.channels != 3 || t.patches.frames != 1 || t.patches.merge != 2 || s.block != cell * t.patches.patch {
        return err(format!("a vision tower of slices in blocks of {} pixels over patches of {:?}: not this engine's", s.block, t.patches));
    }
    for (l, layer) in t.layers.iter().enumerate() {
        let (heads, act) = match layer.mixer {
            TowerMixer::Plain { heads, act } => (heads, act),
            TowerMixer::WindowMerge { heads, window: 2, act } => (heads, act),
            other => return err(format!("a vision tower of slices whose layer {l} is {other:?}: not this engine's")),
        };
        let hd = if heads > 0 { h / heads } else { 0 };
        if heads == 0 || heads * hd != h || hd > MAX_HEAD || hd % 8 != 0 || !matches!(act, Act::GeluTanh | Act::Gelu) || layer.inter == 0 {
            return err(format!(
                "a vision tower whose layer {l} has {heads} heads over {h} and an MLP of {act:?}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 8, and a GELU"
            ));
        }
    }
    if merges > 1 || p.merged_norm.is_none() || !p.bias || !matches!(p.act, Act::GeluTanh | Act::Gelu) {
        return err(format!("a vision tower of slices with {merges} window merges and a projector of {p:?}: one merge or none and a projector with its blocks' norm and biases are this engine's"));
    }
    let widths: Vec<usize> = [h, 3 * h, 4 * h, p.hidden, p.out].into_iter().filter(|&x| x == 0 || x % STEP != 0).collect();
    if !widths.is_empty() {
        return err(format!("a vision tower with products {widths:?} wide: the engine's products take multiples of {STEP}"));
    }
    Ok(())
}

/// Whether the kernels run the tower of tiles `t` (`takes`'s): a patch stage of a bias and places, plain layers of heads of up to 80 channels (a
/// multiple of 8) and an MLP of GELU, window projectors of windows of up to 256 keys, heads of up to 128 channels and an MLP of GELU, or a connector
/// of routes of whole blocks of patches, every product's widths multiples of 128 (a plain layer's MLP padded to it).
fn takes_tiles(t: &TowerDesc, tiles: &crate::runtime::kinds::Tiles) -> Result<()> {
    let h = t.hidden;
    let PatchEmbed::BiasPositions { side } = t.embed else { return err("a vision tower of tiles whose patch stage has no places: not this engine's") };
    if tiles.side != side * t.patches.patch || t.patches.frames != 1 || t.patches.merge != 1 || t.patches.channels != 3 {
        return err(format!("a vision tower of tiles of {} pixels over {side} x {side} patches of {:?}: not this engine's", tiles.side, t.patches));
    }
    let mut widths = vec![h, 3 * h, t.patches.dim()];
    match &t.projector {
        TowerOut::Windows(w) => widths.extend([w.inter, w.out]),
        TowerOut::Routes(g) => widths.extend([g.out, h * g.block * g.block, g.fine.map_or(h, |b| h * b * b)].map(|x| if g.out % 4 == 0 { x } else { 0 })),
        _ => return err("a vision tower of tiles with no window projectors and no connector of routes: not this engine's"),
    }
    for (l, layer) in t.layers.iter().enumerate() {
        let TowerMixer::Plain { heads, act } = layer.mixer else {
            return err(format!("a vision tower of tiles whose layer {l} is {:?}: not this engine's", layer.mixer));
        };
        let hd = if heads > 0 { h / heads } else { 0 };
        if heads == 0 || heads * hd != h || hd > MAX_HEAD || hd % 8 != 0 || !matches!(act, Act::GeluTanh | Act::Gelu) || layer.inter == 0 {
            return err(format!(
                "a vision tower whose layer {l} has {heads} heads over {h} and an MLP of {act:?}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 8, and a GELU"
            ));
        }
    }
    widths.retain(|&x| x == 0 || x % STEP != 0);
    if !widths.is_empty() {
        return err(format!("a vision tower with products {widths:?} wide: the engine's products take multiples of {STEP}"));
    }
    let w = match &t.projector {
        TowerOut::Windows(w) => w,
        // (a page's: whole blocks of patches a tile, each tap after a layer of the tower's)
        TowerOut::Routes(g) => {
            let whole = |b: usize| b > 0 && side % b == 0;
            if !whole(g.block) || !g.fine.is_none_or(whole) || g.taps.iter().any(|tap| tap.after == 0 || tap.after > t.layers.len()) {
                return err(format!(
                    "a connector of blocks of {} and {:?} patches a side, taps {:?}, over tiles of {side}: not this engine's",
                    g.block, g.fine, g.taps
                ));
            }
            return Ok(());
        }
        _ => unreachable!("matched above"),
    };
    let hd = if w.heads > 0 { h / w.heads } else { 0 };
    if w.heads == 0 || w.heads * hd != h || hd > 128 || w.window * w.window > MAX_KEYS || !matches!(w.act, Act::GeluTanh | Act::Gelu) {
        return err(format!(
            "window projectors of {} heads over {h}, windows of {} x {} keys and an MLP of {:?}: the kernels take heads of up to 128 channels, {MAX_KEYS} keys and a GELU",
            w.heads, w.window, w.window, w.act
        ));
    }
    if w.window == 0 || w.queries == 0 || side % w.window != 0 || w.window % w.queries != 0 {
        return err(format!("window projectors of {} queries a side of windows of {} over tiles of {side}: not whole", w.queries, w.window));
    }
    if w.taps.iter().any(|tap| matches!(tap.pick, Pick::Corner(o) if o > 3 || w.window != 2 * w.queries) || tap.after > t.layers.len()) {
        return err(format!("window projectors of taps {:?} over a tower of {} layers: not this engine's", w.taps, t.layers.len()));
    }
    Ok(())
}

/// Whether this engine's kernels run `t`: heads of up to 80 channels (a multiple of 4), every product's widths multiples of 128, kernels of an odd
/// side up to 7, a projector with its biases and a GELU, RGB patches; a tower of tiles as `takes_tiles` says; else why not, in words.
pub fn takes(t: &TowerDesc) -> Result<()> {
    let h = t.hidden;
    if let Some(d) = t.embed.deep() {
        return deep::takes(t, d);
    }
    if let Some(g) = t.projector.downsample() {
        return takes_glm(t, g);
    }
    if let Some(s) = &t.slices {
        return takes_slices(t, s);
    }
    if let Some(tiles) = &t.tiles {
        return takes_tiles(t, tiles);
    }
    if is_windowed(t) {
        return takes_windowed(t);
    }
    let Some(proj) = t.projector.mlp() else { return err("a vision tower of window projectors over no tiles: not this engine's") };
    // (the patch product's columns are padded to the products' step: a patch's pixels need not be a multiple of it, but no wider than the tower, whose
    // buffer they are padded from; a product with a bias before the first norm pads its own from the middle buffer, which holds them: `middle`)
    if t.patches.dim() % STEP != 0 && t.patches.dim() > h && !matches!(t.embed, PatchEmbed::BiasRms { .. }) {
        return err(format!("a vision tower of {h} channels whose patches are {} values: not this engine's", t.patches.dim()));
    }
    let mut widths = vec![h, h * t.patches.merge * t.patches.merge, proj.hidden, proj.out];
    for (l, layer) in t.layers.iter().enumerate() {
        match layer.mixer {
            // (an expert's neurons are padded to the products' step where the down product reads them)
            TowerMixer::Fused { experts: Some(_), .. } => widths.push(2 * layer.inter),
            _ => widths.extend([layer.inter, 2 * layer.inter]),
        }
        match layer.mixer {
            TowerMixer::Plain { .. }
            | TowerMixer::WindowMerge { .. }
            | TowerMixer::Windowed { .. }
            | TowerMixer::Scaled { .. }
            | TowerMixer::Slim { .. }
            | TowerMixer::Triaxial { .. }
            | TowerMixer::Clamped { .. } => {
                return err(format!(
                    "a vision tower whose layer {l} is a plain layer, a window merge, a windowed layer, or Kimi-K3's, MiniMax-M3.1's or GLM-5.3's over no tiles, slices, adapter or merger of its own: not this engine's"
                ))
            }
            TowerMixer::Attention { heads, kv_heads, .. } => {
                let hd = if heads > 0 { h / heads } else { 0 };
                if heads == 0 || kv_heads == 0 || heads * hd != h || heads % kv_heads != 0 || hd > MAX_HEAD || hd % 4 != 0 {
                    return err(format!(
                        "a vision tower whose layer {l} has {heads} heads to {kv_heads} over {h}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 4"
                    ));
                }
                widths.push((heads + 2 * kv_heads) * hd);
            }
            TowerMixer::Fused { heads, experts, .. } => {
                let hd = if heads > 0 { h / heads } else { 0 };
                if heads == 0 || heads * hd != h || hd > MAX_HEAD || hd % 4 != 0 {
                    return err(format!(
                        "a vision tower whose layer {l} has {heads} heads over {h}: the kernels take heads of up to {MAX_HEAD} channels, a multiple of 4"
                    ));
                }
                if experts.is_some_and(|x| x.count == 0 || x.picks == 0 || x.picks > x.count) {
                    return err(format!("a vision tower whose layer {l} picks {experts:?}: not this engine's"));
                }
                widths.push(3 * h);
            }
            TowerMixer::Axial { heads, .. } => {
                let hd = if heads > 0 { h / heads } else { 0 };
                if heads == 0 || heads * hd != h || hd > MAX_HEAD128 || hd % 8 != 0 {
                    return err(format!(
                        "a vision tower whose layer {l} has {heads} heads over {h}: the kernels take heads of up to {MAX_HEAD128} channels, a multiple of 8"
                    ));
                }
                widths.push(3 * h);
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
    if !matches!(proj.act, Act::GeluTanh | Act::Gelu) || !(proj.bias || proj.merging) || t.patches.channels != 3 {
        return err(format!(
            "a vision tower whose projector is of {:?} (biases: {}) over patches of {} channels: not this engine's",
            proj.act, proj.bias, t.patches.channels
        ));
    }
    Ok(())
}

/// The most keys a window's attention takes (kernels/tower.cu TWK).
const MAX_KEYS: usize = 256;

struct Kerns {
    rows: RowKern,
    heads: crate::kt::tw_heads,
    conv: crate::kt::tw_conv,
    bias: crate::kt::vis_bias,
    attn: crate::kt::vis_attn,
    // (a tower of tiles': the patch stage's bias and places, the heads of a plain attention, a matrix's columns padded, a window's picks and attention)
    embed: crate::kt::vis_embed,
    rope: crate::kt::vis_rope,
    pad: crate::kt::vis_pad,
    pick: crate::kt::tw_pick,
    wattn: crate::kt::tw_wattn,
    // (a tower of slices': the patch stage and a product with its bias from the f32 product's sums)
    embed32: crate::kt::tw_embed32,
    bias32: crate::kt::tw_bias32,
    // (a product with its bias times a layer scale, added)
    scale32: crate::kt::tw_scale32,
    // (the nine rows a convolution reads at each place)
    nine: crate::kt::tw_nine,
    wattn_f: crate::kt::tw_wattn_f,
    // (a tower of windowed layers': the heads and the attention of heads of up to 96 over segments, the adapter's pixel shuffle)
    rope96: crate::kt::vis_rope96,
    attn96: crate::kt::vis_attn96,
    /// (its shared memory on this GPU, and the next one's)
    smem96: u32,
    smem128: u32,
    shuffle: crate::kt::tw_shuffle,
    // (a tower of a whole image's Pixtral attention, heads of up to 128)
    attn128: crate::kt::vis_attn128,
    // (dots3.note's routed experts: an expert's rows times their weights, added)
    route_add: crate::kt::tw_route_add,
    // (the tower before Unlimited OCR's layers: its attention with relative places; its rows beside the layers')
    rel: crate::kt::tw_rel,
    beside: crate::kt::tw_beside,
}

/// A lowered tower on the GPU: its steps, its tensors (by name: the file mapped, the offset, the bytes), its kernels.
pub struct Stages {
    pub t: TowerDesc,
    pub steps: Vec<Step>,
    src: HashMap<String, (Arc<Mapping>, usize, usize)>,
    /// The tensor of the row that ends a row of an image's tiles (a tower of tiles'; else empty).
    newline: String,
    /// The tensors of a page's router by their roles (`kinds::PageRouter`; else none), which the CPU reads.
    router: HashMap<String, String>,
    k: Kerns,
}

/// The width a head's values are padded to for a tower of a whole image's attention: vis_attn's 80, or vis_attn128's for a wider head.
fn head_room(t: &TowerDesc) -> usize {
    if t.head_dim() > MAX_HEAD {
        MAX_HEAD128
    } else {
        MAX_HEAD
    }
}

/// The widest row a product writes or a step holds beside X and H, a patch.
fn wide(t: &TowerDesc) -> usize {
    let h = t.hidden;
    let layers = t.layers.iter().map(|l| match l.mixer {
        TowerMixer::Attention { heads, kv_heads, .. } => ((heads + 2 * kv_heads) * (h / heads)).max(2 * l.inter),
        TowerMixer::Axial { .. } => (3 * h).max(2 * l.inter),
        TowerMixer::GatedConv { .. } => (3 * h).max(2 * l.inter),
        TowerMixer::Plain { .. } => (3 * h).max(l.inter.next_multiple_of(STEP)),
        // (the MLP of a window's rows side by side: a row a window)
        TowerMixer::WindowMerge { window, .. } => (3 * h).max(l.inter.next_multiple_of(STEP).div_ceil(window * window)),
        TowerMixer::Windowed { .. } | TowerMixer::Scaled { .. } | TowerMixer::Triaxial { .. } => (3 * h).max(l.inter.next_multiple_of(STEP)),
        TowerMixer::Slim { width, .. } => (3 * width).max(l.inter),
        // (the gate's and the up's products side by side)
        TowerMixer::Clamped { .. } => (3 * h).max(2 * l.inter),
        // (and an expert's neurons padded to the products' step)
        TowerMixer::Fused { .. } => (3 * h).max(2 * l.inter).max(l.inter.next_multiple_of(STEP)),
    });
    let block = t.patches.merge * t.patches.merge;
    let last = match &t.projector {
        TowerOut::Mlp(p) => p.hidden.div_ceil(block),
        TowerOut::Windows(w) => w.inter.max(3 * h),
        // (a route's blocks' rows side by side: as many values as their patches')
        TowerOut::Routes(_) => h,
        TowerOut::Adapter(a) => (h * block).max(a.hidden).max(a.out).div_ceil(block),
        TowerOut::Merger(m) => (h * block).max(m.hidden).max(m.out).div_ceil(block),
        TowerOut::Shuffle(m) => (h * block).max(m.hidden).max(m.out).div_ceil(block),
        // (GLM-5.3's: a block's rows side by side, and the merger's gate and up side by side, a row a block)
        TowerOut::Downsample(g) => (h * block).max(2 * g.inter).max(g.out).div_ceil(block),
        // (each convolution's nine rows a place: a place every 2 x 2 patches, then every 4 x 4)
        TowerOut::Convs(c) => (9 * h).div_ceil(4).max((9 * c.mid).max(c.out).div_ceil(16)),
        // (each patch's own MLP)
        TowerOut::Twofold(p) => p.hidden.max(p.out),
        // (a row beside another)
        TowerOut::Beside(_) => 2 * h,
    };
    layers.fold(t.patches.dim().next_multiple_of(STEP).max(last), usize::max)
}

/// The middle buffer's bf16 values a patch, of a tower with an MLP projector: an MLP's gated neurons or a row of the tower, and the patch's own pixels
/// where the patch stage pads them from there (`Step::EmbedBiasRms`).
fn middle(t: &TowerDesc) -> usize {
    let pixels = if let PatchEmbed::BiasRms { .. } = t.embed { t.patches.dim() } else { 0 };
    t.layers.iter().map(|l| l.inter).fold(t.hidden.max(pixels), usize::max)
}

/// The f32 sums a tower of slices' products leave, a patch: a row of the tower's width, or of a window merge's MLP a row a window.
fn sums(t: &TowerDesc) -> usize {
    // (GLM-5.3's: a layer's q, k and v and its MLP's gate and up, the merger's convolution a row a block)
    let glm = match t.projector.downsample() {
        Some(g) => t.layers.iter().map(|l| (3 * t.hidden).max(2 * l.inter)).fold(g.out.div_ceil(4), usize::max),
        None => 0,
    };
    // (a tower of slices' projector: its two products' sums of a block's row, a block of 2 x 2 rows at the least)
    let slices = match (&t.slices, t.projector.mlp()) {
        (Some(_), Some(p)) => p.hidden.max(p.out).div_ceil(4),
        _ => 0,
    };
    let projector = glm.max(slices);
    t.layers
        .iter()
        .filter_map(
            |l| if let TowerMixer::WindowMerge { window, .. } = l.mixer { Some(l.inter.next_multiple_of(STEP).div_ceil(window * window)) } else { None },
        )
        .fold(t.hidden.max(projector), usize::max)
}

/// The f32 sums a tower of a whole image reads back or adds a bias to, a patch: its patch product's (`PatchEmbed::BiasRms`), its routers' (their experts
/// padded to the products' step).
fn read_sums(t: &TowerDesc) -> usize {
    let embed = if matches!(t.embed, PatchEmbed::BiasRms { .. }) { t.hidden } else { 0 };
    t.layers
        .iter()
        .filter_map(|l| if let TowerMixer::Fused { experts: Some(x), .. } = l.mixer { Some(x.count.next_multiple_of(STEP)) } else { None })
        .fold(embed, usize::max)
}

/// A row of H of a tower of slices, in elements: a patch's row as read or the tower's, or the projector's row for the text of a block of 2 x 2 rows
/// at the least.
fn slice_row(t: &TowerDesc) -> usize {
    t.hidden.max(t.patches.dim()).max(t.projector.mlp().map_or(0, |p| p.out.div_ceil(4)))
}

/// Elements of the weights' buffer: the largest step's tensors, each from a multiple of 256 bytes.
fn weight_elems(t: &TowerDesc) -> usize {
    let h = t.hidden;
    let m = h * t.patches.merge * t.patches.merge;
    let own = match (&t.projector, t.embed) {
        // (a tower of slices': the patch product as read and padded, its bias and places; the projector with its blocks' norm)
        (TowerOut::Mlp(p), PatchEmbed::BiasBuckets { side }) => (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + h + side * side * h)
            .max(2 * h + 2 * m + p.hidden * m + p.hidden + p.out * p.hidden + p.out),
        // (Cosmos3-Edge's: the patch product as read and padded, its bias and the table; the tower's last norm and the projector's, its two products with
        // their biases)
        (TowerOut::Mlp(p), PatchEmbed::BiasSmooth { side }) => (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + h + side * side * h)
            .max(4 * h + p.hidden * m + p.hidden + p.out * p.hidden + p.out + (4 << 10)),
        // (Inkling 2's: the patch product as read and padded, the table, the norm and the class row's two; the projector's two products)
        (TowerOut::Mlp(p), PatchEmbed::LinearEdgeTable { side, .. }) => {
            (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + side * side * h + 4 * h)
                .max(2 * h + p.hidden * m + p.hidden + p.out * p.hidden + p.out + (4 << 10))
        }
        // (Mistral 3's: the patch product as read and padded, and its norm; the projector's norm, its merging product and two products with their biases)
        (TowerOut::Mlp(p), _) if p.merging => (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + h)
            .max(h + h * m + p.hidden * h + p.hidden + p.out * p.hidden + p.out + (4 << 10)),
        // (dots3.note's: the patch product as read and padded, its bias and norm; the tower's last norm and the projector's, its two products with biases)
        (TowerOut::Mlp(p), PatchEmbed::BiasRms { .. }) => (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + 2 * h + (4 << 10))
            .max(3 * h + p.hidden * m + p.hidden + p.out * p.hidden + p.out + (4 << 10)),
        (TowerOut::Mlp(p), _) => (h * t.patches.dim() + h).max(2 * h + p.hidden * m + p.hidden + p.out * p.hidden + p.out),
        // (a window projector's: its norms, places and queries, eight products of the tower's width with their biases, its MLP and its last product)
        (TowerOut::Windows(w), PatchEmbed::BiasPositions { side }) => (h * t.patches.dim() + h + side * side * h)
            .max(10 * h + (w.window * w.window + w.queries * w.queries) * h + 8 * (h * h + h) + 2 * w.inter * h + w.inter + h + w.out * h + w.out),
        (TowerOut::Windows(_), _) => 0,
        (TowerOut::Routes(g), PatchEmbed::BiasPositions { side }) => tiled::page_weights(t, g, side),
        (TowerOut::Routes(_), _) => 0,
        (TowerOut::Beside(_), PatchEmbed::Deep(d)) => deep::deep_weights(t, &d),
        (TowerOut::Beside(_), _) => 0,
        // (a tower of windowed layers': the patch product as read and padded, the table and the norm; the adapter's three products)
        (TowerOut::Adapter(a), PatchEmbed::LinearTable { side, .. }) => {
            (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + side * side * h + 2 * h)
                .max(2 * h + a.hidden * m + a.hidden * a.hidden + a.out * a.hidden + a.hidden.max(a.out))
        }
        (TowerOut::Adapter(_), _) => 0,
        // (Hy4's: the patch product as read and padded, its bias and the table with its dropped row; the merger's norm, two products with their
        // biases and the newline row)
        (TowerOut::Merger(g), PatchEmbed::BiasTable { side }) => (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + h + (side * side + 1) * h)
            .max(h + g.hidden * m + g.hidden + g.out * g.hidden + 2 * g.out),
        (TowerOut::Merger(_), _) => 0,
        // (RADIO's: the patch product as read and padded, the table and the prefix's rows; the projector's norm, its row's norm and two products)
        (TowerOut::Shuffle(g), PatchEmbed::LinearCropTable { side, prefix }) => {
            (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + side * side * h + prefix * h)
                .max(2 * h + m + g.hidden * m + g.out * g.hidden + (4 << 10))
        }
        (TowerOut::Shuffle(_), _) => 0,
        // (Step 5's: the patch product as read and padded, the table and the norm; each convolution with its bias, then the last product, one at a time)
        (TowerOut::Convs(c), PatchEmbed::LinearEdgeTable { side, .. }) => {
            (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + side * side * h + 2 * h)
                .max(c.mid * (9 * h + 1))
                .max(c.wide * (9 * c.mid + 1))
                .max(c.out * c.wide)
        }
        (TowerOut::Convs(_), _) => 0,
        // (MiniMax-M3.1's: the patch product as read, an f32's two values each, rounded and padded, and the norm; each of the four products with its bias,
        // one at a time)
        (TowerOut::Twofold(p), _) => (h * t.patches.dim().next_multiple_of(STEP) + 3 * h * t.patches.dim() + 2 * h + (4 << 10))
            .max(p.hidden * (h + 1))
            .max(p.out * (p.hidden + 1))
            .max(p.hidden * (p.out * t.patches.merge * t.patches.merge + 1)),
        // (GLM-5.3's: the patch product as read and padded, its bias; the merger's step holds all of its tensors)
        (TowerOut::Downsample(g), _) => (h * t.patches.dim().next_multiple_of(STEP) + h * t.patches.dim() + h)
            .max(h + g.out * m + g.out + g.out * g.out + 2 * g.out + 2 * g.inter * g.out + g.out * g.inter + (8 << 10)),
    };
    t.layers
        .iter()
        .map(|l| {
            let pad = l.inter.next_multiple_of(STEP);
            let mix = match l.mixer {
                TowerMixer::Attention { heads, kv_heads, .. } => (heads + 2 * kv_heads) * (h / heads) * h + h * h + 2 * (h / heads),
                TowerMixer::Axial { .. } => 4 * h * h,
                TowerMixer::GatedConv { kernel } => 3 * h * h + h * kernel * kernel + h * h,
                // (a plain layer's step holds one of its parts at a time: the attention's four products, or the MLP's two padded and the second as read)
                TowerMixer::Plain { .. } => return (4 * h * h + 4 * h).max(2 * pad * h + pad + h + h * l.inter) + 2 * h,
                // (the window merge's step holds all of its tensors: its four products with their biases, its norms, its MLP's two padded and the
                // second as read)
                TowerMixer::WindowMerge { window, .. } => {
                    let wide = window * window * h;
                    return 4 * h * h + 4 * h + 2 * h + 2 * wide + pad * wide + pad + 2 * h * pad + h + (16 << 10);
                }
                // (a windowed layer's step holds one of its parts at a time: the attention's four products with their biases, or the MLP's two)
                // (two padded where its neurons are no multiple of the products' step, and the second as read)
                TowerMixer::Windowed { .. } | TowerMixer::Scaled { .. } | TowerMixer::Triaxial { .. } => {
                    let raw = if pad == l.inter { 0 } else { h * l.inter };
                    return (4 * h * h + 4 * h).max(2 * pad * h + pad + h + raw) + 3 * h + (4 << 10);
                }
                // (Kimi-K3's: the attention's two products, or the MLP's two)
                TowerMixer::Slim { width, .. } => return (4 * width * h).max(2 * l.inter * h) + h + (4 << 10),
                // (GLM-5.3's: the attention's two products with their biases and the heads' norms; or the MLP's three with theirs)
                // (dots3.note's: the attention's two products and the heads' norms; or the MLP's three; or the router as read into the products' step of
                // rows; or an expert's three, the last as read and padded)
                TowerMixer::Fused { heads, experts, .. } => {
                    let ffn = match experts {
                        Some(x) => (x.count.next_multiple_of(STEP) * h).max((3 * l.inter + pad) * h),
                        None => 3 * l.inter * h,
                    };
                    return (4 * h * h + 2 * (h / heads)).max(ffn) + h + (8 << 10);
                }
                TowerMixer::Clamped { heads, .. } => return (4 * h * h + 4 * h + 2 * (h / heads)).max(3 * l.inter * h + 2 * l.inter + h) + h + (8 << 10),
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
        let mut maps = crate::mapped::Maps::new();
        let mut src = HashMap::new();
        for (role, s) in roles.own.iter().chain(roles.blocks.iter().flatten()) {
            let crate::runtime::describe::Source::Tensor(name) = s else { return err(format!("the vision tower's tensor {s:?}: not one tensor")) };
            let (f, x) = ck.get(name).ok_or_else(|| Error(format!("{}: no tensor {name} (the vision tower's)", dir.display())))?;
            let want = shapes.get(name).ok_or_else(|| Error(format!("the vision tower's {name}: the description says no shape")))?;
            let (have, wanted) = (x.shape.iter().product::<u64>(), want.iter().product::<usize>() as u64);
            // (a router's own number an expert is f32, and read on the CPU)
            // (MiniMax-M3.1's patch product too: rounded to bf16 where the patch stage reads it)
            let single =
                (role == "router_bias" || role == "patch" && matches!(t.embed, PatchEmbed::LinearNorm { .. })) && x.dtype == "F32" && x.bytes == 4 * wanted;
            if have != wanted || !(single || x.dtype == "BF16" && x.bytes == 2 * wanted) {
                return err(format!("{name}: {} {:?}, where BF16 {want:?} is wanted", x.dtype, x.shape));
            }
            src.insert(name.clone(), Mapping::tensor(&mut maps, f, x).map_err(|e| Error(format!("{name}: {}", e.msg)))?);
        }
        let attn = dev.typed::<crate::kt::vis_attn>()?;
        attn.allow_smem(ATTN_SMEM)?;
        let attn96 = dev.typed::<crate::kt::vis_attn96>()?;
        let (smem96, smem128) = if dev.block64() { (ATTN96_SMEM64, ATTN128_SMEM64) } else { (ATTN96_SMEM, ATTN128_SMEM) };
        attn96.allow_smem(smem96)?;
        let attn128 = dev.typed::<crate::kt::vis_attn128>()?;
        attn128.allow_smem(smem128)?;
        let k = Kerns {
            rows: RowKern::load(dev)?,
            heads: dev.typed()?,
            conv: dev.typed()?,
            bias: dev.typed()?,
            attn,
            embed: dev.typed()?,
            rope: dev.typed()?,
            pad: dev.typed()?,
            pick: dev.typed()?,
            wattn: dev.typed()?,
            embed32: dev.typed()?,
            bias32: dev.typed()?,
            scale32: dev.typed()?,
            nine: dev.typed()?,
            wattn_f: dev.typed()?,
            rope96: dev.typed()?,
            attn96,
            smem96,
            shuffle: dev.typed()?,
            attn128,
            smem128,
            route_add: dev.typed()?,
            rel: dev.typed()?,
            beside: dev.typed()?,
        };
        let newline =
            if t.projector.windows().is_some() || t.projector.merger().is_some() { roles.tensor(None, "newline")?.to_string() } else { String::new() };
        let router = roles.own.iter().filter(|(r, _)| r.starts_with("router.")).map(|(r, _)| Ok((r.clone(), roles.tensor(None, r)?.to_string())));
        Ok(Stages { t: t.clone(), steps, src, newline, router: router.collect::<Result<_>>()?, k })
    }

    /// GPU memory an image of `patches` patches takes while the tower `t` runs: the weights' buffer and the activations.
    pub fn bytes(t: &TowerDesc, patches: usize) -> usize {
        let h = t.hidden;
        if let Some(d) = t.embed.deep() {
            return deep::deep_bytes(t, d);
        }
        if is_windowed(t) {
            // (a tower of windowed layers: X, H, the middle rows and the wide buffer, the f32 sums and the window order's rows of every patch and of
            // the rows before them; the heads of every patch; each patch's taps and places; an MLP projector's rows a block)
            // (an image of crops is read some of them at a time: no more patches at once than two overviews')
            let patches = t.crops.map_or(patches, |c| patches.min(c.at_once(t.patches.patch)));
            let block = patches.div_ceil(t.patches.merge * t.patches.merge);
            let own = match (&t.projector, t.projector.mlp()) {
                (_, Some(p)) => block * 2 * (p.hidden + if p.out_rms.is_some() { 2 } else { 1 } * p.out),
                (TowerOut::Twofold(p), _) => patches * 2 * (p.hidden.max(p.out) + p.out) + block * 2 * p.out,
                (TowerOut::Convs(c), _) => block * 2 * (4 * c.mid + 2 * c.wide + c.out),
                _ => 0,
            };
            let patches = patches + t.embed.prefix();
            let heads = t.layers.iter().filter_map(windowed_heads).max().unwrap_or(0);
            return 2 * weight_elems(t)
                + (256 << 10)
                + own
                + patches * (2 * (2 * h + heads_width(t).max(t.patches.dim()) + wide(t) + 3 * h) + 4 * wide(t) + 3 * heads * windowed_room(t) * 2 + 64)
                + (1 << 20);
        }
        let inter = t.layers.iter().map(|l| l.inter).max().unwrap_or(0);
        if let Some(g) = t.projector.downsample() {
            // (GLM-5.3's: X, H, the wide buffer and the MLP's middle of every patch, the f32 sums, the heads of every patch, each patch's place)
            let heads = t.layers.iter().filter_map(|l| if let TowerMixer::Clamped { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
            return 2 * weight_elems(t)
                + (256 << 10)
                + patches * (2 * (2 * h + wide(t) + inter.max(h).max(g.inter.div_ceil(4))) + 4 * sums(t) + 3 * heads * MAX_HEAD * 2 + 8)
                + (1 << 20);
        }
        let heads = t
            .layers
            .iter()
            .filter_map(|l| match l.mixer {
                TowerMixer::Attention { heads, .. } | TowerMixer::Axial { heads, .. } | TowerMixer::Fused { heads, .. } => Some(heads),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        if t.slices.is_some() {
            // (a tower of slices: X, H, the wide buffer and the window merge's means of every patch, each patch's place in the table and its weights;
            // a crop's heads, a crop at most every patch)
            let plain = t.layers.iter().filter_map(|l| if let TowerMixer::Plain { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
            return 2 * weight_elems(t)
                + (256 << 10)
                + patches * (2 * (2 * h + slice_row(t) + wide(t)) + 4 * sums(t) + 16)
                + 3 * plain * patches * MAX_HEAD * 2
                + (1 << 20);
        }
        if let (Some(g), PatchEmbed::BiasPositions { side }) = (t.projector.routes(), t.embed) {
            return tiled::page_bytes(t, g, side, patches);
        }
        if let (Some(w), PatchEmbed::BiasPositions { side }) = (t.projector.windows(), t.embed) {
            // (a tower of tiles: X, H and the wide buffer of every patch; a tile's heads; a projector's keys, their products, four buffers of its
            // queries and its rows, a patch at most each)
            let plain = t.layers.iter().filter_map(|l| if let TowerMixer::Plain { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(0);
            return 2 * weight_elems(t)
                + (256 << 10)
                + patches * (2 * (h + h.max(t.patches.dim()) + wide(t) + h + 2 * h + 4 * h + w.out) + 48)
                + 3 * plain * side * side * MAX_HEAD * 2
                + (1 << 20);
        }
        // (routed experts: each patch's experts and weights beside it)
        let picks =
            t.layers.iter().filter_map(|l| if let TowerMixer::Fused { experts: Some(x), .. } = l.mixer { Some(x.picks) } else { None }).max().unwrap_or(0);
        2 * weight_elems(t)
            + (64 << 10)
            + patches * (2 * (h.max(t.projector.out()) + h + wide(t) + middle(t) + 3 * heads * head_room(t)) + 8 + 4 * read_sums(t) + 8 * picks)
            + (1 << 20)
    }

    /// The image's rows for the text: bf16 [tokens, out], its blocks in order; of a tower with several sets of rows (`TowerDesc::sets`), each set's
    /// [tokens, out] in turn.
    pub fn run(&self, dev: &Dev, kern: &Kern, img: &Image) -> Result<Vec<u16>> {
        self.run_seen(dev, kern, img, None)
    }

    /// The window projectors' stages as `run_seen` shows them: projector k's rows are stage `WINDOW_STAGE + k`.
    pub const WINDOW_STAGE: usize = 1 << 16;

    /// A tower of tiles on the GPU (`run_seen`'s): every tile's patches through the patch stage and the plain layers, each window projector where
    /// its tap is; `seen` is given the patches' rows after the patch stage and each layer ([tiles side side, hidden]) and each projector's rows
    /// (stage `WINDOW_STAGE + k`: [tiles per per, out], a tile's in row order). Each set packed for the text (`vision::TileGrid::pack`), one after
    /// another.
    fn run_tiles(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Seen) -> Result<Vec<u16>> {
        let t = &self.t;
        let (Some(w), PatchEmbed::BiasPositions { side }, Some(grid)) = (t.projector.windows(), t.embed, img.tiles.as_ref()) else {
            return err("an image that is not of tiles, or a tower of tiles with no window projectors");
        };
        let (hid, pd, tile) = (t.hidden, t.patches.dim(), side * side);
        let n = img.gh * img.gw;
        let tiles = 1 + grid.rows * grid.cols;
        let (nw, win, qs) = (side / w.window, w.window, w.queries);
        let (per, b) = (nw * qs, win / qs);
        if n != tiles * tile || img.patches.len() != n * pd || grid.per != per {
            return err("an image whose patches are not its tiles', or not this tower's");
        }
        let m = tiles * per * per;
        let s = dev.stream;
        let flat = Flat::new(self, dev, kern, tiles, tile)?;
        let (x, h, big) = (&flat.x, &flat.h, &flat.big);
        // (a projector's: the windows' keys, their two products, the queries three times over, an attention's output, its rows)
        let (enc, kv) = (Buf::new(n * hid * 2)?, Buf::new(n * 2 * hid * 2)?);
        let (qa, qb, qc, att) = (Buf::new(m * hid * 2)?, Buf::new(m * hid * 2)?, Buf::new(m * hid * 2)?, Buf::new(m * hid * 2)?);
        let outp = Buf::new(m * w.out * 2)?;
        // a window's keys in the windows' order (a tile's windows in row order, a window's rows in theirs), each with its place in the window
        let at = |tl: usize, row: usize, col: usize| (tl * tile + row * side + col) as i32;
        let (mut enc_idx, mut enc_at) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..tiles * nw * nw {
            let (tl, wr, wc) = (i / (nw * nw), i / nw % nw, i % nw);
            for j in 0..win * win {
                enc_idx.push(at(tl, wr * win + j / win, wc * win + j % win));
                enc_at.push(j as i32);
            }
        }
        // a window's queries: the rows each is brought down from (its block's, or one corner of it)
        let picks = |pick: Pick| -> (Vec<i32>, i32) {
            let mut v = Vec::new();
            for i in 0..tiles * nw * nw {
                let (tl, wr, wc) = (i / (nw * nw), i / nw % nw, i % nw);
                for j in 0..qs * qs {
                    let (r0, c0) = (wr * win + j / qs * b, wc * win + j % qs * b);
                    match pick {
                        Pick::Corner(o) => v.push(at(tl, r0 + o / 2, c0 + o % 2)),
                        Pick::Mean => v.extend((0..b * b).map(|u| at(tl, r0 + u / b, c0 + u % b))),
                    }
                }
            }
            (v, if matches!(pick, Pick::Mean) { (b * b) as i32 } else { 1 })
        };
        let q_at: Vec<i32> = (0..m).map(|i| (i % (qs * qs)) as i32).collect();
        let (enc_idx_b, enc_at_b, q_at_b) = (ints(&enc_idx)?, ints(&enc_at)?, ints(&q_at)?);
        let pick_b = Buf::new(m * b * b * 4)?;
        let ci = hid as i32;
        let (put, stack) = (|name: &str| flat.put(name), |names: &[String]| flat.stack(names));
        let mut sets: Vec<Option<Vec<u16>>> = vec![None; w.taps.len()];
        let newline = {
            let (map, off, bytes) = self.src.get(&self.newline).ok_or_else(|| Error("the tower names no newline row".into()))?;
            // SAFETY: the mapped tensor's bytes, within its file (checked at `open`), read as they are.
            let b = unsafe { std::slice::from_raw_parts((map.ptr as *const u8).add(*off), *bytes) };
            b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect::<Vec<u16>>()
        };
        // (a check's look at the patches' rows as they stand)
        let look = |seen: &mut Seen, stage: usize| -> Result<()> {
            match seen.as_mut() {
                Some(f) => f(stage, flat.read(x, n, hid)?),
                None => Ok(()),
            }
        };
        // SAFETY: the buffers above, of the sizes the kernels and products read and write (`Flat`'s of its patches, the keys
        // [n, hidden], their products [n, 2 hidden], the queries' [m, hidden], a projector's rows [m, out]); a step's tensors within the weights'
        // buffer (`Flat::room`); synchronized before a read.
        unsafe {
            for step in &self.steps {
                flat.begin();
                if flat.step(step, &img.patches)? {
                    if let Step::EmbedPos { .. } = step {
                        look(&mut seen, 0)?;
                    }
                    continue;
                }
                match step {
                    Step::Seen { after } => look(&mut seen, *after)?,
                    Step::Window { k, pick, w: nm } => {
                        let hd = hid / w.heads;
                        let (keys, own) = ((win * win) as i32, (qs * qs) as i32);
                        let scale = 1.0 / (hd as f32).sqrt();
                        let (pv, pk) = picks(*pick);
                        // (the work queued so far done before the picks' buffer is written anew)
                        dev.sync()?;
                        pick_b.write(0, &pv)?;
                        let ln = |from: u64, to: u64, norm: &[String; 2], rows: usize, eps: f32| flat.ln(from, to, norm, rows, hid, eps);
                        // y = x W^T + its bias, `rows` rows of `cols`, then `act` (0: none); with `plus`, plus += that and y is left
                        let lin = |from: u64, wgt: u64, bias: u64, to: u64, rows: usize, cols: usize, inp: usize, act: i32, plus: u64| {
                            flat.lin(from, wgt, bias, to, rows, cols, inp, act, plus)
                        };
                        // the tile's rows normed; the windows' keys with their places; the queries with their rows brought down, normed
                        ln(x.ptr, h.ptr, &nm.norm, n, w.norm_eps)?;
                        let (places, query) = (put(&nm.places)?, put(&nm.query)?);
                        launch!(self.k.pick, [n as u32, 1, 1], [256, 1, 1], s; h.ptr, enc_idx_b.ptr, 1i32, places, enc_at_b.ptr, enc.ptr, ci)?;
                        launch!(self.k.pick, [m as u32, 1, 1], [256, 1, 1], s; h.ptr, pick_b.ptr, pk, query, q_at_b.ptr, qa.ptr, ci)?;
                        ln(qa.ptr, qb.ptr, &nm.q_norm, m, w.eps)?;
                        // the queries' own attention, its output's product added to them, the norm: qc
                        let (qw, qbias) = (stack(&nm.own_qkv[..3])?, stack(&nm.own_qkv[3..])?);
                        lin(qb.ptr, qw, qbias, big.ptr, m, 3 * hid, hid, 0, 0)?;
                        let (kp, vp) = (big.ptr + (hid * 2) as u64, big.ptr + (2 * hid * 2) as u64);
                        launch!(self.k.wattn, [m as u32, w.heads as u32, 1], [128, 1, 1], s; big.ptr, 3 * ci, kp, vp, 3 * ci, att.ptr, own, own, hd as i32, scale)?;
                        let (ow, ob) = (put(&nm.own_o[0])?, put(&nm.own_o[1])?);
                        lin(att.ptr, ow, ob, qa.ptr, m, hid, hid, 0, qb.ptr)?;
                        ln(qb.ptr, qc.ptr, &nm.own_norm, m, w.eps)?;
                        // their attention over the window's keys, likewise: qb
                        let (cq, cqb) = (put(&nm.cross_q[0])?, put(&nm.cross_q[1])?);
                        lin(qc.ptr, cq, cqb, big.ptr, m, hid, hid, 0, 0)?;
                        let (kw, kbias) = (stack(&nm.cross_kv[..2])?, stack(&nm.cross_kv[2..])?);
                        lin(enc.ptr, kw, kbias, kv.ptr, n, 2 * hid, hid, 0, 0)?;
                        launch!(self.k.wattn, [m as u32, w.heads as u32, 1], [128, 1, 1], s; big.ptr, ci, kv.ptr, kv.ptr + (hid * 2) as u64, 2 * ci, att.ptr, own, keys, hd as i32, scale)?;
                        let (ow, ob) = (put(&nm.cross_o[0])?, put(&nm.cross_o[1])?);
                        lin(att.ptr, ow, ob, qa.ptr, m, hid, hid, 0, qc.ptr)?;
                        ln(qc.ptr, qb.ptr, &nm.cross_norm, m, w.eps)?;
                        // the MLP, likewise: qc; then the last product: the projector's rows, in the windows' order
                        let (uw, ub, dw, db) = (put(&nm.up[0])?, put(&nm.up[1])?, put(&nm.down[0])?, put(&nm.down[1])?);
                        lin(qb.ptr, uw, ub, big.ptr, m, w.inter, hid, code(w.act), 0)?;
                        lin(big.ptr, dw, db, qa.ptr, m, hid, w.inter, 0, qb.ptr)?;
                        ln(qb.ptr, qc.ptr, &nm.ffn_norm, m, w.eps)?;
                        let (lw, lb) = (put(&nm.out[0])?, put(&nm.out[1])?);
                        lin(qc.ptr, lw, lb, outp.ptr, m, w.out, hid, 0, 0)?;
                        dev.sync()?;
                        let mut got = vec![0u16; m * w.out];
                        outp.read(0, &mut got)?;
                        // (a window's queries back in their tile's row order)
                        let mut rows = vec![0u16; m * w.out];
                        for i in 0..tiles * nw * nw {
                            let (tl, wr, wc) = (i / (nw * nw), i / nw % nw, i % nw);
                            for j in 0..qs * qs {
                                let (from, to) = ((i * qs * qs + j) * w.out, (tl * per * per + (wr * qs + j / qs) * per + wc * qs + j % qs) * w.out);
                                rows[to..to + w.out].copy_from_slice(&got[from..from + w.out]);
                            }
                        }
                        if let Some(f) = seen.as_mut() {
                            f(Self::WINDOW_STAGE + k, rows.clone())?;
                        }
                        sets[*k] = Some(grid.pack(&rows, w.out, &newline)?);
                    }
                    other => return err(format!("a tower of tiles has no step {other:?}")),
                }
            }
        }
        dev.sync()?;
        let mut out = Vec::with_capacity(sets.len() * img.tokens() * w.out);
        for (k, set) in sets.into_iter().enumerate() {
            out.extend(set.ok_or_else(|| Error(format!("the tower's steps made no rows of its projector {k}")))?);
        }
        Ok(out)
    }

    /// A tower of slices on the GPU (`run_seen`'s): every crop's patches through the patch stage and the layers at once, a plain layer's attention a
    /// crop at a time, the window merge's a window at a time; `seen` is given the patches' rows after the patch stage and each layer ([rows, hidden],
    /// a crop after a crop, the window merge's rows a quarter as many). The rows for the text: each crop's, in its blocks' row order, a crop after a
    /// crop.
    fn run_slices(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let t = &self.t;
        let (Some(g), Some(proj), PatchEmbed::BiasBuckets { side }) = (img.slices.as_ref(), t.projector.mlp(), t.embed) else {
            return err("an image that is not of slices, or a tower of slices with no MLP projector");
        };
        let (hid, pd) = (t.hidden, t.patches.dim());
        let pdp = pd.next_multiple_of(STEP);
        let n: usize = g.crops.iter().map(|c| c.0 * c.1).sum();
        let cell = g.cell;
        if n == 0 || img.patches.len() != n * pd || !matches!(cell, 2 | 4) || g.crops.iter().any(|c| c.0 % cell != 0 || c.1 % cell != 0) {
            return err("an image whose patches are not its crops', or not this tower's");
        }
        let s = dev.stream;
        let heads_most = t.layers.iter().filter_map(|l| if let TowerMixer::Plain { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(1);
        let crop_most = g.crops.iter().map(|c| c.0 * c.1).max().unwrap_or(0);
        let wb = Buf::new(2 * weight_elems(t) + (256 << 10))?;
        // (H holds the patches as read, before they are padded, and the projector's rows for the text)
        let (x, h, mid) = (Buf::new(n * hid * 2)?, Buf::new(n * slice_row(t) * 2)?, Buf::new(n * hid * 2)?);
        let big = Buf::new(n * wide(t) * 2)?;
        // (the f32 sums of the patch product and of the projector's two: a patch's row at most)
        let sums = Buf::new(n * self::sums(t) * 4)?;
        let qkv: Vec<Buf> = (0..3).map(|_| Buf::new(heads_most * crop_most * MAX_HEAD * 2)).collect::<Result<_>>()?;
        // each patch's row of the learned table (its bucketed place in its crop), and no rotary: every angle 0
        let idx: Vec<i32> = g
            .crops
            .iter()
            .flat_map(|&(gh, gw)| {
                crate::vision::slice_places(gh, gw, cell)
                    .into_iter()
                    .flat_map(move |(r, c)| [(crate::runtime::kinds::bucket(r, gh, side) * side + crate::runtime::kinds::bucket(c, gw, side)) as i32])
            })
            .collect();
        let pos = vec![0i32; 2 * crop_most];
        let rot: Vec<f32> = (0..MAX_HEAD / 4).flat_map(|_| [1.0f32, 0.0]).collect();
        // (a window's rows: four consecutive ones)
        let quads: Vec<i32> = (0..n as i32).collect();
        let ints = |v: &[i32]| -> Result<Buf> {
            let b = Buf::new(v.len().max(1) * 4)?;
            b.write(0, v)?;
            Ok(b)
        };
        let (idx_b, pos_b, quads_b) = (ints(&idx)?, ints(&pos)?, ints(&quads)?);
        let rot_b = Buf::new(rot.len() * 4)?;
        rot_b.write(0, &rot)?;
        let grid_of = |total: usize| [(total as u64).div_ceil(256).min(8192) as u32, 1, 1];
        let code = |a: Act| if a == Act::GeluTanh { 1i32 } else { 2i32 };
        let ci = hid as i32;
        let cur = std::cell::Cell::new(0usize);
        let room = |elems: usize| -> Result<u64> {
            let p = cur.get();
            if p + elems * 2 > wb.bytes {
                return err("the vision weights' buffer is too small");
            }
            cur.set((p + elems * 2).next_multiple_of(256));
            Ok(wb.ptr + p as u64)
        };
        let copy = |name: &str, to: u64| -> Result<usize> {
            let (map, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
            // SAFETY: the mapped tensor's bytes (within its file, checked at `open`) into the weights' buffer at a place `room` gave of at least its
            // size (each caller's); the copy has read them when it returns.
            unsafe { copy_h2d_async(to, (map.ptr as *const u8).add(*off) as *const _, *bytes, s)? };
            Ok(*bytes)
        };
        let put = |name: &str| -> Result<u64> {
            let bytes = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?.2;
            let to = room(bytes / 2)?;
            copy(name, to)?;
            Ok(to)
        };
        let stack = |names: &[String]| -> Result<u64> {
            let total: usize = names.iter().map(|x| self.src.get(x).map_or(0, |s| s.2)).sum();
            let to = room(total / 2)?;
            let mut at = 0;
            for nm in names {
                at += copy(nm, to + at as u64)?;
            }
            Ok(to)
        };
        // a matrix [rows, cols] as read, its columns padded with zeros to `pad`; its rows padded with zero rows to `rows_pad` (and its bias likewise)
        let padded = |w: &[String; 2], rows: usize, rows_pad: usize, cols: usize, pad: usize| -> Result<(u64, u64)> {
            let (dw, db) = (room(rows_pad * pad)?, room(rows_pad)?);
            // SAFETY: the two places `room` gave, of the sizes written.
            unsafe {
                memset_async(dw, 0, rows_pad * pad * 2, s)?;
                memset_async(db, 0, rows_pad * 2, s)?;
            }
            if pad == cols {
                copy(&w[0], dw)?;
            } else {
                let raw = room(rows * cols)?;
                copy(&w[0], raw)?;
                // SAFETY: the raw matrix [rows, cols] and the padded one [rows_pad, pad] within the weights' buffer.
                unsafe { launch!(self.k.pad, grid_of(rows * pad), [256, 1, 1], s; raw, dw, cols as i32, pad as i32, (rows * pad) as i64)? };
            }
            copy(&w[1], db)?;
            Ok((dw, db))
        };
        // (the rows as they stand: `rows` of them; each crop's, its attention's unit)
        let mut rows = n;
        let mut units: Vec<usize> = g.crops.iter().map(|c| c.0 * c.1).collect();
        let look = |seen: &mut Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>, stage: usize, rows: usize| -> Result<()> {
            let Some(f) = seen.as_mut() else { return Ok(()) };
            let mut r = vec![0u16; rows * hid];
            dev.sync()?;
            x.read(0, &mut r)?;
            f(stage, r)
        };
        // SAFETY: the buffers above, of the sizes the kernels and products read and write (X, H and the means [n, hidden] at most, the wide buffer [n,
        // the widest row a patch], a crop's heads [heads, a crop's patches, 80]); a step's tensors within the weights' buffer (`room`); synchronized
        // before a read.
        unsafe {
            for step in &self.steps {
                cur.set(0);
                match step {
                    Step::EmbedBuckets { patch, bias, pos, .. } => {
                        let (pw, pb) = padded(&[patch.clone(), bias.clone()], hid, hid, pd, pdp)?;
                        let table = put(pos)?;
                        // (the patches as read into H, padded to the product's step into the wide buffer)
                        copy_h2d_async(h.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
                        launch!(self.k.pad, grid_of(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_f32(s, big.ptr, pw, sums.ptr, n as i32, ci, pdp as i32)?;
                        launch!(self.k.embed32, [n as u32, 1, 1], [256, 1, 1], s; sums.ptr, pb, table, idx_b.ptr, x.ptr, ci)?;
                        look(&mut seen, 0, rows)?;
                    }
                    Step::Ln { norm, eps } => {
                        let (a, b) = (put(&norm[0])?, put(&norm[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (a, b), (h.ptr, ci), rows as u32, ci, *eps))?;
                    }
                    Step::PlainAttention { qkv: names, biases, o, heads } => {
                        let hd = hid / heads;
                        let (qw, qbias, ow, ob) = (stack(names)?, stack(biases)?, put(&o[0])?, put(&o[1])?);
                        kern.gemm_fill(s, h.ptr, qw, big.ptr, rows as i32, 3 * ci, ci)?;
                        launch!(self.k.bias, grid_of(rows * 3 * hid), [256, 1, 1], s; big.ptr, qbias, 0u64, 3 * ci, 0i32, (rows * 3 * hid) as i64)?;
                        let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                        let mut first = 0;
                        for &u in &units {
                            let (from, to) = (big.ptr + (first * 3 * hid * 2) as u64, h.ptr + (first * hid * 2) as u64);
                            launch!(self.k.rope, [u as u32, 1, 1], [256, 1, 1], s; from, pos_b.ptr, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, u as i32, *heads as i32, hd as i32)?;
                            launch!(self.k.attn, [(u as u32).div_ceil(64), *heads as u32, 1], [128, 1, 1], smem ATTN_SMEM, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, to, u as i32, sl2, hd as i32)?;
                            first += u;
                        }
                        kern.gemm_fill(s, h.ptr, ow, big.ptr, rows as i32, ci, ci)?;
                        launch!(self.k.bias, grid_of(rows * hid), [256, 1, 1], s; big.ptr, ob, x.ptr, ci, 0i32, (rows * hid) as i64)?;
                    }
                    Step::PlainMlp { up, down, inter, act, .. } => {
                        let pad = inter.next_multiple_of(STEP);
                        let (uw, ub) = padded(up, *inter, pad, hid, hid)?;
                        let (dw, db) = padded(down, hid, hid, *inter, pad)?;
                        kern.gemm_fill(s, h.ptr, uw, big.ptr, rows as i32, pad as i32, ci)?;
                        launch!(self.k.bias, grid_of(rows * pad), [256, 1, 1], s; big.ptr, ub, 0u64, pad as i32, code(*act), (rows * pad) as i64)?;
                        kern.gemm_fill(s, big.ptr, dw, h.ptr, rows as i32, ci, pad as i32)?;
                        launch!(self.k.bias, grid_of(rows * hid), [256, 1, 1], s; h.ptr, db, x.ptr, ci, 0i32, (rows * hid) as i64)?;
                    }
                    Step::WindowMerge { names, heads, window, inter, act, eps } => {
                        let (w, hd) = (window * window, hid / heads);
                        let (m, wide_row) = (rows / w, w * hid);
                        if rows % w != 0 {
                            return err(format!("{rows} rows, where whole windows of {w} are wanted"));
                        }
                        // the attention within each window, its output's product added to X
                        let (a, b) = (put(&names.norm_in[0])?, put(&names.norm_in[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (a, b), (h.ptr, ci), rows as u32, ci, *eps))?;
                        let (qw, qbias, ow, ob) = (stack(&names.qkv)?, stack(&names.biases)?, put(&names.o[0])?, put(&names.o[1])?);
                        kern.gemm_fill(s, h.ptr, qw, big.ptr, rows as i32, 3 * ci, ci)?;
                        launch!(self.k.bias, grid_of(rows * 3 * hid), [256, 1, 1], s; big.ptr, qbias, 0u64, 3 * ci, 0i32, (rows * 3 * hid) as i64)?;
                        let (kp, vp) = (big.ptr + (hid * 2) as u64, big.ptr + (2 * hid * 2) as u64);
                        let scale = 1.0 / (hd as f32).sqrt();
                        launch!(self.k.wattn_f, [rows as u32, *heads as u32, 1], [128, 1, 1], s; big.ptr, 3 * ci, kp, vp, 3 * ci, h.ptr, w as i32, w as i32, hd as i32, scale)?;
                        // (the output's product, its bias and the residual from the f32 sums: the reference's rounding points)
                        kern.gemm_f32(s, h.ptr, ow, sums.ptr, rows as i32, ci, ci)?;
                        launch!(self.k.bias32, grid_of(rows * hid), [256, 1, 1], s; sums.ptr, ob, 0u64, x.ptr, ci, 0i32, (rows * hid) as i64)?;
                        // each window's mean; its rows side by side through the norm and the MLP, added to the mean: the window's row
                        launch!(self.k.pick, [m as u32, 1, 1], [256, 1, 1], s; x.ptr, quads_b.ptr, w as i32, 0u64, 0u64, mid.ptr, ci)?;
                        let (a, b) = (put(&names.norm_ffn[0])?, put(&names.norm_ffn[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, wide_row as i32), (a, b), (h.ptr, wide_row as i32), m as u32, wide_row as i32, *eps))?;
                        let pad = inter.next_multiple_of(STEP);
                        let (uw, ub) = padded(&names.up, *inter, pad, wide_row, wide_row)?;
                        let (dw, db) = padded(&names.down, hid, hid, *inter, pad)?;
                        kern.gemm_f32(s, h.ptr, uw, sums.ptr, m as i32, pad as i32, wide_row as i32)?;
                        launch!(self.k.bias32, grid_of(m * pad), [256, 1, 1], s; sums.ptr, ub, big.ptr, 0u64, pad as i32, code(*act), (m * pad) as i64)?;
                        kern.gemm_f32(s, big.ptr, dw, sums.ptr, m as i32, ci, pad as i32)?;
                        launch!(self.k.bias32, grid_of(m * hid), [256, 1, 1], s; sums.ptr, db, 0u64, mid.ptr, ci, 0i32, (m * hid) as i64)?;
                        crate::dev::copy_d2d_async(x.ptr, mid.ptr, m * hid * 2, s)?;
                        rows = m;
                        units.iter_mut().for_each(|u| *u /= w);
                    }
                    Step::Seen { after } => look(&mut seen, *after, rows)?,
                    Step::ProjectMerged { norm, merged, merged_eps, up, down, hidden, act, eps } => {
                        let (blk, out) = (t.patches.merge * t.patches.merge, proj.out);
                        let (m, wide_row) = (rows / blk, blk * hid);
                        let (a, b) = (put(&norm[0])?, put(&norm[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (a, b), (h.ptr, ci), rows as u32, ci, *eps))?;
                        let (a, b) = (put(&merged[0])?, put(&merged[1])?);
                        self.k
                            .rows
                            .run(s, &Rows::layer_norm((h.ptr, wide_row as i32), (a, b), (x.ptr, wide_row as i32), m as u32, wide_row as i32, *merged_eps))?;
                        // (each product's f32 sums with its bias rounded once: the rows for the text at the reference's rounding points)
                        let (uw, ub, dw, db) = (put(&up[0])?, put(&up[1])?, put(&down[0])?, put(&down[1])?);
                        kern.gemm_f32(s, x.ptr, uw, sums.ptr, m as i32, *hidden as i32, wide_row as i32)?;
                        launch!(self.k.bias32, grid_of(m * hidden), [256, 1, 1], s; sums.ptr, ub, big.ptr, 0u64, *hidden as i32, code(*act), (m * hidden) as i64)?;
                        kern.gemm_f32(s, big.ptr, dw, sums.ptr, m as i32, out as i32, *hidden as i32)?;
                        launch!(self.k.bias32, grid_of(m * out), [256, 1, 1], s; sums.ptr, db, h.ptr, 0u64, out as i32, 0i32, (m * out) as i64)?;
                        rows = m;
                    }
                    other => return err(format!("a tower of slices has no step {other:?}")),
                }
            }
        }
        dev.sync()?;
        let mut rows_out = vec![0u16; rows * proj.out];
        h.read(0, &mut rows_out)?;
        if rows != img.tokens() {
            return err(format!("the tower made {rows} rows for an image of {} tokens", img.tokens()));
        }
        Ok(rows_out)
    }

    /// GLM-5.3's tower on the GPU (`run_seen`'s): the image's patches through the patch stage and every layer at once, each layer's attention over the
    /// whole image; `seen` is given the patches' rows after the patch stage and each layer ([patches, hidden], in the blocks' order). The rows for the
    /// text: a block's each, in the blocks' row order. Every product with a bias takes its f32 sums and its bias rounded once (`tw_bias32`).
    fn run_glm(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let t = &self.t;
        let Some(g) = t.projector.downsample() else { return err("not GLM-5.3's tower") };
        let (hid, mg, pd) = (t.hidden, t.patches.merge, t.patches.dim());
        let (n, pdp) = (img.gh * img.gw, pd.next_multiple_of(STEP));
        if img.merge != mg || img.patches.len() != n * pd || n == 0 || img.gh % mg != 0 || img.gw % mg != 0 {
            return err("an image whose patches are not its grid's, or not this tower's");
        }
        let (m, blk) = (n / (mg * mg), mg * mg);
        let s = dev.stream;
        let inter = t.layers.iter().map(|l| l.inter).max().unwrap_or(0);
        let heads_most = t.layers.iter().filter_map(|l| if let TowerMixer::Clamped { heads, .. } = l.mixer { Some(heads) } else { None }).max().unwrap_or(1);
        let wb = Buf::new(2 * weight_elems(t) + (256 << 10))?;
        // (X and H hold a patch's row, and the merger's rows of a block; the middle buffer the MLP's, and the merger's of a block)
        let row = hid.max(g.out.div_ceil(blk));
        let (x, h) = (Buf::new(n * row * 2)?, Buf::new(n * row.max(pd) * 2)?);
        // (the GELU after the merger's norm: a bias of zeros, the activation's code)
        let zeros = Buf::new(2 * g.out)?;
        // SAFETY: the buffer just made, its whole length.
        unsafe { crate::dev::memset_async(zeros.ptr, 0, zeros.bytes, s)? };
        let mid = Buf::new(n * inter.max(hid).max(g.inter.div_ceil(blk)) * 2)?;
        let big = Buf::new(n * wide(t) * 2)?;
        let sums = Buf::new(n * self::sums(t) * 4)?;
        let qkv: Vec<Buf> = (0..3).map(|_| Buf::new(heads_most * n * MAX_HEAD * 2)).collect::<Result<_>>()?;
        let pos: Vec<i32> = crate::runtime::reference::tower::places(img.gh, img.gw, mg).into_iter().flat_map(|(r, c)| [r as i32, c as i32]).collect();
        let pos_b = Buf::new(pos.len() * 4)?;
        let (ni, ci) = (n as i32, hid as i32);
        let grid = |total: usize| [(total as u64).div_ceil(256).min(8192) as u32, 1, 1];
        let rows = [n as u32, 1, 1];
        let at = std::cell::Cell::new(0usize);
        let put = |name: &str| -> Result<u64> {
            let (mp, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
            let p = at.get();
            if p + bytes > wb.bytes {
                return err("the vision weights' buffer is too small");
            }
            at.set((p + bytes).next_multiple_of(256));
            // SAFETY: the mapped tensor's bytes (within its file, checked at `open`) into the weights' buffer at a place within it (checked above); the
            // copy has read them when it returns.
            unsafe { copy_h2d_async(wb.ptr + p as u64, (mp.ptr as *const u8).add(*off) as *const _, *bytes, s)? };
            Ok(wb.ptr + p as u64)
        };
        // (tensors stacked by rows as one matrix: each begins where the one before ends, their bytes multiples of 256)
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
        // SAFETY: the buffers above, of the sizes the kernels and products read and write (X [n, hidden], H [n, the wider of hidden and a patch], the
        // wide buffer [n, wide(t)], the middle [n, the MLP's], the f32 sums [n, sums(t)], the heads' [heads, n, 80]); a block's rows of the merger
        // (m = n / 4 of them) are within each; the host's vectors are read by the copies before they return; synchronized before a read.
        unsafe {
            copy_h2d_async(pos_b.ptr, pos.as_ptr() as *const _, pos.len() * 4, s)?;
            for step in &self.steps {
                at.set(0);
                match step {
                    Step::EmbedBias { patch, bias } => {
                        // (the patch product's columns and the pixels padded with zeros to the products' step)
                        let (raw, pb) = (put(patch)?, put(bias)?);
                        let pw = at.get();
                        if pw + hid * pdp * 2 > wb.bytes {
                            return err("the vision weights' buffer is too small");
                        }
                        let pw = wb.ptr + pw as u64;
                        launch!(self.k.pad, grid(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        copy_h2d_async(h.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
                        launch!(self.k.pad, grid(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_f32(s, big.ptr, pw, sums.ptr, ni, ci, pdp as i32)?;
                        launch!(self.k.bias32, grid(n * hid), [256, 1, 1], s; sums.ptr, pb, x.ptr, 0u64, ci, 0i32, (n * hid) as i64)?;
                        look(0)?;
                    }
                    Step::Norm { norm, eps } => {
                        let nw = put(norm)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x.ptr, ci), nw, (h.ptr, ci), n as u32, ci, *eps).threads(256))?;
                    }
                    Step::ClampedAttention { qkv: w, qkv_bias, o, q_norm, k_norm, heads, theta, eps } => {
                        let hd = hid / heads;
                        let (qw, qb, ow, ob, qn, kn) = (put(w)?, put(qkv_bias)?, put(&o[0])?, put(&o[1])?, put(q_norm)?, put(k_norm)?);
                        // the rotary's cos and sin of each row or column position on each of a half's head / 2 angles (the first quarter the row's
                        // frequencies, the second the column's), fp32 as the reference makes them
                        let inv: Vec<f32> = (0..hd / 4).map(|j| 1.0f32 / (*theta as f32).powf((2 * j) as f32 / (hd / 2) as f32)).collect();
                        let freqs: Vec<f32> = inv.iter().chain(&inv).copied().collect();
                        let rot: Vec<f32> =
                            (0..img.gh.max(img.gw)).flat_map(|p| freqs.iter().flat_map(move |&f| [(p as f32 * f).cos(), (p as f32 * f).sin()])).collect();
                        let rot_b = Buf::new(rot.len() * 4)?;
                        copy_h2d_async(rot_b.ptr, rot.as_ptr() as *const _, rot.len() * 4, s)?;
                        kern.gemm_f32(s, h.ptr, qw, sums.ptr, ni, 3 * ci, ci)?;
                        launch!(self.k.bias32, grid(n * 3 * hid), [256, 1, 1], s; sums.ptr, qb, big.ptr, 0u64, 3 * ci, 0i32, (n * 3 * hid) as i64)?;
                        launch!(self.k.heads, rows, [64, 1, 1], s; big.ptr, qn, kn, pos_b.ptr, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, ni, *heads as i32, *heads as i32, hd as i32, *eps, MAX_HEAD as i32, 0i32)?;
                        let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                        launch!(self.k.attn, [(n as u32).div_ceil(64), *heads as u32, 1], [128, 1, 1], smem ATTN_SMEM, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, ni, sl2, hd as i32)?;
                        kern.gemm_f32(s, h.ptr, ow, sums.ptr, ni, ci, ci)?;
                        launch!(self.k.bias32, grid(n * hid), [256, 1, 1], s; sums.ptr, ob, 0u64, x.ptr, ci, 0i32, (n * hid) as i64)?;
                        // (the stream's work done before the rotary's table is let go)
                        dev.sync()?;
                    }
                    Step::ClampedMlp { gate_up, biases, down, inter, limit } => {
                        let (gw, gb, dw, db) = (stack(gate_up)?, stack(biases)?, put(&down[0])?, put(&down[1])?);
                        let wi = 2 * *inter;
                        kern.gemm_f32(s, h.ptr, gw, sums.ptr, ni, wi as i32, ci)?;
                        launch!(self.k.bias32, grid(n * wi), [256, 1, 1], s; sums.ptr, gb, big.ptr, 0u64, wi as i32, 0i32, (n * wi) as i64)?;
                        self.k.rows.run(s, &Rows::gate(lists::SILU_GATE_ROUNDED_LIMITED, big.ptr, mid.ptr, n as u32, *inter as i32).num(0, *limit))?;
                        kern.gemm_f32(s, mid.ptr, dw, sums.ptr, ni, ci, *inter as i32)?;
                        launch!(self.k.bias32, grid(n * hid), [256, 1, 1], s; sums.ptr, db, 0u64, x.ptr, ci, 0i32, (n * hid) as i64)?;
                    }
                    Step::Seen { after } => look(*after)?,
                    Step::ProjectDownsample { norm, merge, up, ln, gate_mid, down, inter, limit, rms_eps, ln_eps } => {
                        let (out, mi) = (g.out as i32, m as i32);
                        // the RMS norm of each patch's row into H, a block's rows' channels interleaved into the wide buffer
                        let nw = put(norm)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x.ptr, ci), nw, (h.ptr, ci), n as u32, ci, *rms_eps).threads(256))?;
                        launch!(self.k.shuffle, [m as u32, 1, 1], [256, 1, 1], s; h.ptr, big.ptr, ci, blk as i32)?;
                        // the 2 x 2 convolution with its bias into H, the merger's product into X, its LayerNorm into H, the GELU in place
                        let (mw, mb) = (put(&merge[0])?, put(&merge[1])?);
                        kern.gemm_f32(s, big.ptr, mw, sums.ptr, mi, out, (hid * blk) as i32)?;
                        launch!(self.k.bias32, grid(m * g.out), [256, 1, 1], s; sums.ptr, mb, h.ptr, 0u64, out, 0i32, (m * g.out) as i64)?;
                        at.set(0);
                        let uw = put(up)?;
                        kern.gemm_fill(s, h.ptr, uw, x.ptr, mi, out, out)?;
                        let (lw, lb) = (put(&ln[0])?, put(&ln[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, out), (lw, lb), (h.ptr, out), m as u32, out, *ln_eps))?;
                        launch!(self.k.bias, grid(m * g.out), [256, 1, 1], s; h.ptr, zeros.ptr, 0u64, out, 2i32, (m * g.out) as i64)?;
                        // the gate's and the up's products side by side, clamped and gated into the middle, the last product into X
                        at.set(0);
                        let gm = stack(gate_mid)?;
                        kern.gemm_fill(s, h.ptr, gm, big.ptr, mi, 2 * *inter as i32, out)?;
                        self.k.rows.run(s, &Rows::gate(lists::SILU_GATE_ROUNDED_LIMITED, big.ptr, mid.ptr, m as u32, *inter as i32).num(0, *limit))?;
                        let dw = put(down)?;
                        kern.gemm_fill(s, mid.ptr, dw, x.ptr, mi, out, *inter as i32)?;
                    }
                    other => return err(format!("GLM-5.3's tower has no step {other:?}")),
                }
            }
        }
        dev.sync()?;
        let mut rows_out = vec![0u16; m * g.out];
        x.read(0, &mut rows_out)?;
        if m != img.tokens() {
            return err(format!("the tower made {m} rows for an image of {} tokens", img.tokens()));
        }
        Ok(rows_out)
    }

    /// The tensor `name` of `n` numbers, f32 or bf16, read on the CPU as f32.
    fn numbers(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let (map, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
        if *bytes != 4 * n {
            return Ok(self.values(name, n)?.into_iter().map(|x| f32::from_bits((x as u32) << 16)).collect());
        }
        // SAFETY: the mapped tensor's bytes, within its file (checked at `open`), f32 values.
        let raw = unsafe { std::slice::from_raw_parts((map.ptr as *const u8).add(*off), *bytes) };
        Ok(raw.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// The tensor `name` of `n` bf16 values, read on the CPU.
    fn values(&self, name: &str, n: usize) -> Result<Vec<u16>> {
        let (map, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
        if *bytes != 2 * n {
            return err(format!("{name}: {bytes} bytes, where a row of {n} is"));
        }
        // SAFETY: the mapped tensor's bytes, within its file (checked at `open`), bf16 values.
        Ok(unsafe { std::slice::from_raw_parts((map.ptr as *const u8).add(*off), *bytes) }.chunks(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    }

    /// A tower of windowed layers on the GPU (`run_seen`'s; Muse Spark's): the image's patches through the patch stage and every layer at once, a windowed
    /// layer's attention a window at a time (the rows of each window gathered together for it, and its output put back in the blocks' order); `seen` is
    /// given the patches' rows after the patch stage and each layer ([patches, hidden], in the blocks' order). The rows for the text: a block's each, in
    /// the blocks' row order. An image of crops (`kinds::Crops`): each of its squares alone, as many at a time as `Crops::at_once` says, their rows
    /// one square's after another's.
    fn run_windowed(&self, dev: &Dev, kern: &Kern, img: &Image, seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let (t, pd) = (&self.t, self.t.patches.dim());
        if img.merge != t.patches.merge || img.patches.len() != img.gh * img.gw * pd || img.tiles.is_some() {
            return err("an image whose patches are not its grid's, or not this tower's");
        }
        let out = t.projector.out();
        let rows = match (&t.crops, &img.slices) {
            (None, None) => self.run_grids(dev, kern, &[(img.gh, img.gw)], &img.patches, seen)?,
            (Some(c), Some(g)) if g.crops.iter().map(|&(gh, gw)| gh * gw).sum::<usize>() == img.gh * img.gw => {
                let most = c.at_once(t.patches.patch);
                let (mut rows, mut stages): (Vec<u16>, std::collections::BTreeMap<usize, Vec<u16>>) = Default::default();
                let (mut from, mut at) = (0, 0);
                while from < g.crops.len() {
                    let (mut to, mut n) = (from, 0);
                    while to < g.crops.len() && (to == from || n + g.crops[to].0 * g.crops[to].1 <= most) {
                        n += g.crops[to].0 * g.crops[to].1;
                        to += 1;
                    }
                    let mut keep = |stage: usize, r: Vec<u16>| -> Result<()> {
                        stages.entry(stage).or_default().extend(r);
                        Ok(())
                    };
                    let part = &img.patches[at * pd..(at + n) * pd];
                    let some: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>> = if seen.is_some() { Some(&mut keep) } else { None };
                    rows.extend(self.run_grids(dev, kern, &g.crops[from..to], part, some)?);
                    (from, at) = (to, at + n);
                }
                if let Some(f) = seen {
                    for (stage, r) in stages {
                        f(stage, r)?;
                    }
                }
                rows
            }
            _ => return err("an image of crops for a tower that takes none, or of none for one of crops"),
        };
        if rows.len() != img.tokens() * out {
            return err(format!("the tower made {} rows for an image of {} tokens", rows.len() / out, img.tokens()));
        }
        Ok(rows)
    }

    /// `run_windowed` on the patches (`patches`: bf16 [patches, a patch's pixels]) of the pictures `grids` (each its patches' rows and columns), a picture
    /// after a picture, each in its blocks' order: a layer's attention within each picture. More than one: a tower whose layers have no windows and
    /// whose patch stage puts no rows before the patches'.
    fn run_grids(&self, dev: &Dev, kern: &Kern, grids: &[(usize, usize)], patches: &[u16], mut seen: Seen) -> Result<Vec<u16>> {
        let t = &self.t;
        // (the last stage's widths: the adapter's or the merger's; the patch stage's table and how it is read)
        let (a_hidden, a_out) = match (t.projector.adapter(), t.projector.merger(), t.projector.shuffle()) {
            (Some(a), _, _) => (a.hidden, a.out),
            (_, Some(g), _) => (g.hidden, g.out),
            (_, _, Some(g)) => (g.hidden, g.out),
            _ => match t.projector.mlp() {
                Some(p) => (p.hidden, p.out),
                // (Step 5's: the first convolution's rows, four places a token)
                None => match (t.projector.convs(), t.projector.twofold()) {
                    (Some(c), _) => (4 * c.mid, c.out),
                    // (each patch's own MLP: a block's patches)
                    (_, Some(p)) => (t.patches.merge * t.patches.merge * p.hidden.max(p.out), p.out),
                    _ => return err("a tower of windowed layers with no adapter, merger, pixel shuffle, MLP, convolutions or MLP a patch"),
                },
            },
        };
        // (how the table is read: Muse's taps (0), Hy4's resize (1), RADIO's resize and cut (2), SigLIP 2's smoothed resize (3), Inkling 2's to the edge (4))
        let (side, taps_of) = match t.embed {
            PatchEmbed::LinearTable { side, .. } => (side, 0),
            PatchEmbed::BiasTable { side } => (side, 1),
            PatchEmbed::LinearCropTable { side, .. } => (side, 2),
            PatchEmbed::BiasSmooth { side } => (side, 3),
            PatchEmbed::LinearEdgeTable { side, .. } => (side, 4),
            // (no table)
            PatchEmbed::LinearNorm { .. } => (0, 5),
            _ => return err("a tower of windowed layers with no patch stage of a resampled table"),
        };
        let (hid, pd, mg) = (t.hidden, t.patches.dim(), t.patches.merge);
        let (pdp, blk) = (pd.next_multiple_of(STEP), mg * mg);
        let n: usize = grids.iter().map(|&(gh, gw)| gh * gw).sum();
        if patches.len() != n * pd || grids.is_empty() || grids.iter().any(|&(gh, gw)| gh * gw == 0 || gh % mg != 0 || gw % mg != 0) {
            return err("an image whose patches are not its grid's, or not this tower's");
        }
        let windowed = t.layers.iter().any(|l| matches!(l.mixer, TowerMixer::Windowed { window, .. } if window > 0));
        if grids.len() > 1 && (windowed || t.embed.prefix() > 0 || t.projector.merger().is_some()) {
            return err("several pictures at once for a tower of windows, of rows before the patches' or of line ends");
        }
        let (gw, longer) = (grids[0].1, grids.iter().map(|&(gh, gw)| gh.max(gw)).max().unwrap_or(0));
        let m = n / blk;
        // (the rows the layers read: the prefix's learned rows, then the patches'; `nn` of them)
        let pre = t.embed.prefix();
        let nn = n + pre;
        let s = dev.stream;
        let heads_most = t.layers.iter().filter_map(windowed_heads).max().unwrap_or(1);
        let inter = t.layers.iter().map(|l| l.inter.next_multiple_of(STEP)).max().unwrap_or(0);
        // (the heads together, where they are wider than the tower; a head's padded width)
        let (across, headw) = (heads_width(t), windowed_room(t));
        let rowmax = (3 * across).max(inter).max(pdp);
        let wb = Buf::new(2 * weight_elems(t) + (256 << 10))?;
        let (x, h, mid) = (Buf::new(nn * hid * 2)?, Buf::new(nn * across.max(pd) * 2)?, Buf::new(nn * hid * 2)?);
        let (big, gathered) = (Buf::new(nn * rowmax * 2)?, Buf::new(nn * 3 * hid * 2)?);
        // (the f32 sums of a product: a row's widest, or the adapter's rows a block's)
        let sums = Buf::new((nn * (3 * across).max(inter)).max(m * a_hidden.max(a_out)) * 4)?;
        // (the adapter's second product's rows, where there is one)
        // (or Step 5's second convolution's, or the rows of each patch's own MLP, or the rows an RMS norm reads after the last product)
        let a2_elems = match (&t.projector, t.projector.mlp()) {
            (TowerOut::Adapter(_), _) => m * a_hidden,
            (TowerOut::Convs(c), _) => m * c.wide,
            (TowerOut::Twofold(p), _) => n * p.out,
            (_, Some(p)) if p.out_rms.is_some() => m * p.out,
            _ => 1,
        };
        let (a1, a2, out) = (Buf::new(m * a_hidden * 2)?, Buf::new(a2_elems * 2)?, Buf::new(m * a_out * 2)?);
        let qkv: Vec<Buf> = (0..3).map(|_| Buf::new(heads_most * nn * headw * 2)).collect::<Result<_>>()?;
        // (no bias: zeros, for the kernels that add one)
        let zeros = Buf::zeroed(2 * rowmax.max(a_hidden).max(a_out))?;
        // each patch's place, its table's taps and their weights; the rotary's places (its column + 1, its row + 1, or from the first place that layers in
        // pairs say) in the blocks' order
        let of_grid = |&(gh, gw): &(usize, usize)| crate::runtime::reference::tower::places(gh, gw, mg);
        let rc: Vec<(usize, usize)> = grids.iter().flat_map(of_grid).collect();
        let grid_of_patch = grids.iter().flat_map(|&(gh, gw)| std::iter::repeat_n((gh, gw), gh * gw));
        let of_patch: Vec<Vec<(usize, f32)>> = rc
            .iter()
            .zip(grid_of_patch)
            .map(|(&(r, c), (gh, gw))| match taps_of {
                1 => crate::runtime::kinds::scaled_taps(r, c, gh, gw, side).to_vec(),
                2 => crate::runtime::kinds::crop_taps(r, c, gh, gw, side).to_vec(),
                3 => crate::runtime::kinds::smooth_taps(r, c, gh, gw, side),
                4 => crate::runtime::kinds::edge_taps(r, c, gh, gw, side).to_vec(),
                5 => Vec::new(),
                _ => crate::runtime::kinds::table_taps(r, c, gh, gw, side).to_vec(),
            })
            .collect();
        // (as many taps a patch as the patch with the most has, the others' past theirs weighing nothing)
        let taps = of_patch.iter().map(Vec::len).max().unwrap_or(0);
        let mut idx = vec![0i32; taps * n];
        let mut wt = vec![0f32; taps * n];
        for (i, own) in of_patch.iter().enumerate() {
            for (k, &(at, w)) in own.iter().enumerate() {
                (idx[i * taps + k], wt[i * taps + k]) = (at as i32, w);
            }
        }
        let taps = taps as i32;
        let first_of = |l: &crate::runtime::kinds::TowerLayer| match l.mixer {
            TowerMixer::Scaled { first, .. } => Some(first),
            TowerMixer::Slim { .. } | TowerMixer::Triaxial { .. } => Some(0),
            _ => None,
        };
        let from = t.layers.iter().find_map(first_of).unwrap_or(1);
        if t.layers.iter().any(|l| first_of(l).is_some_and(|first| first != from)) {
            return err("a tower whose layers' rotaries begin at different places: not this engine's");
        }
        let place = |i: usize| [(rc[i].1 + from) as i32, (rc[i].0 + from) as i32];
        // (the prefix's rows take place 0: they are read only by layers that turn nothing, or that turn nothing at place 0)
        let pos_blk: Vec<i32> = std::iter::repeat_n(0, 2 * pre).chain((0..n).flat_map(place)).collect();
        // each window size's order: the rows of each window together (windows in their row order, a window's rows in the blocks' order), the place of
        // each row of the blocks' order in it, the windows' first rows and the patches' rotary places in it
        let mut orders: HashMap<usize, (Buf, Buf, Buf, Buf, usize, usize)> = HashMap::new();
        let ints = |v: &[i32]| -> Result<Buf> {
            let b = Buf::new(v.len().max(1) * 4)?;
            b.write(0, v)?;
            Ok(b)
        };
        for l in &t.layers {
            let TowerMixer::Windowed { window, .. } = l.mixer else { continue };
            if window == 0 || orders.contains_key(&window) {
                continue;
            }
            let of: Vec<usize> = rc.iter().map(|&(r, c)| crate::runtime::kinds::window_of(r, c, gw, window)).collect();
            let windows = of.iter().max().map_or(0, |w| w + 1);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by_key(|&i| (of[i], i));
            let mut back = vec![0i32; n];
            for (j, &i) in order.iter().enumerate() {
                back[i] = j as i32;
            }
            let mut seg = vec![0i32];
            let mut longest = 0;
            for w in 0..windows {
                let len = of.iter().filter(|&&x| x == w).count();
                if len > 0 {
                    seg.push(seg.last().copied().unwrap_or(0) + len as i32);
                    longest = longest.max(len);
                }
            }
            let pos: Vec<i32> = order.iter().flat_map(|&i| place(i)).collect();
            let order_i: Vec<i32> = order.iter().map(|&i| i as i32).collect();
            let segs = seg.len() - 1;
            orders.insert(window, (ints(&order_i)?, ints(&back)?, ints(&seg)?, ints(&pos)?, segs, longest));
        }
        // (the pictures' first rows: a layer over the whole image reads each picture's alone; the rows before the patches' are one picture's)
        let mut firsts = vec![0i32];
        for (gh, gw) in grids {
            firsts.push(firsts[firsts.len() - 1] + (gh * gw + pre) as i32);
        }
        let most = grids.iter().map(|&(gh, gw)| gh * gw + pre).max().unwrap_or(0);
        let whole = ints(&firsts)?;
        let (idx_b, pos_b) = (ints(&idx)?, ints(&pos_blk)?);
        let wt_b = Buf::new((wt.len() * 4).max(4))?;
        wt_b.write(0, &wt)?;
        // the rotary's cos and sin of each place on each frequency, rounded to bf16 as the release's tables are (a place up to the grid's longer side + 1)
        let round = |v: f32| f32::from_bits(((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) << 16);
        let rot_of = |theta: f64, hd: usize, angles: Option<Angles>| -> Vec<f32> {
            let q4 = hd / 4;
            // (no rotary: every angle's cos 1 and sin 0, which leaves the heads as they are)
            if theta == 0.0 {
                return (0..=longer + 1).flat_map(|_| (0..q4).flat_map(|_| [1.0f32, 0.0])).collect();
            }
            let inv: Vec<f32> = (0..q4).map(|j| 1.0f32 / (theta as f32).powf((2 * j) as f32 / (hd / 2) as f32)).collect();
            let turned = |x: f32| angles.map_or_else(|| [round(x.cos()), round(x.sin())], |a| a.of(x));
            (0..=longer + 1).flat_map(|p| inv.iter().flat_map(|&f| turned(p as f32 * f)).collect::<Vec<_>>()).collect()
        };
        // (the table of `Step::TurnedAttention`: each place's angles of a head, tw_heads' third and fourth ways)
        let turned_of = |theta: f64, hd: usize, turn: Turn| -> Vec<f32> {
            let angles: Vec<Option<f32>> = match turn {
                Turn::InTurn => (0..hd / 2).map(|j| Some(1.0f32 / (theta as f32).powf((4 * (j / 2)) as f32 / hd as f32))).collect(),
                // (a picture's frame is 0: its third turns nothing)
                Turn::Thirds => {
                    let f = hd / 6;
                    (0..3 * f).map(|j| (j >= f).then(|| 1.0f32 / (theta as f32).powf((2 * (j % f)) as f32 / (2 * f) as f32))).collect()
                }
            };
            let of = |x: f32| match turn {
                Turn::InTurn => [x.cos(), x.sin()],
                Turn::Thirds => [round(x.cos()), round(x.sin())],
            };
            (0..=longer).flat_map(|p| angles.iter().flat_map(|a| a.map_or([1.0, 0.0], |f| of(p as f32 * f))).collect::<Vec<_>>()).collect()
        };
        let grid_of = |total: usize| [(total as u64).div_ceil(256).min(8192) as u32, 1, 1];
        let code = |a: Act| match a {
            Act::GeluTanh => 1i32,
            Act::Relu2 => 3,
            Act::QuickGelu => 4,
            _ => 2,
        };
        let ci = hid as i32;
        let cur = std::cell::Cell::new(0usize);
        let room = |elems: usize| -> Result<u64> {
            let p = cur.get();
            if p + elems * 2 > wb.bytes {
                return err("the vision weights' buffer is too small");
            }
            cur.set((p + elems * 2).next_multiple_of(256));
            Ok(wb.ptr + p as u64)
        };
        let copy = |name: &str, to: u64| -> Result<usize> {
            let (map, off, bytes) = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?;
            // SAFETY: the mapped tensor's bytes (within its file, checked at `open`) into the weights' buffer at a place `room` gave of at least its
            // size (each caller's); the copy has read them when it returns.
            unsafe { copy_h2d_async(to, (map.ptr as *const u8).add(*off) as *const _, *bytes, s)? };
            Ok(*bytes)
        };
        let put = |name: &str| -> Result<u64> {
            let bytes = self.src.get(name).ok_or_else(|| Error(format!("no tensor {name}")))?.2;
            let to = room(bytes / 2)?;
            copy(name, to)?;
            Ok(to)
        };
        let stack = |names: &[String]| -> Result<u64> {
            let total: usize = names.iter().map(|x| self.src.get(x).map_or(0, |s| s.2)).sum();
            let to = room(total / 2)?;
            let mut at = 0;
            for nm in names {
                at += copy(nm, to + at as u64)?;
            }
            Ok(to)
        };
        let look = |seen: &mut Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>, stage: usize| -> Result<()> {
            let Some(f) = seen.as_mut() else { return Ok(()) };
            let mut r = vec![0u16; nn * hid];
            dev.sync()?;
            x.read(0, &mut r)?;
            f(stage, r)
        };
        // (a product's f32 sums and its bias rounded once, `act` after it (0: none), into `to`; with `plus`, plus += it and `to` is left)
        let lin = |from: u64, wgt: u64, bias: u64, to: u64, rows: usize, cols: usize, inp: usize, act: i32, plus: u64| -> Result<()> {
            // SAFETY: `from` [rows, inp] and the weight [cols, inp] (each caller's), the sums [rows, cols] within their buffer (sized for the widest
            // product above), the bias [cols], and `to` or `plus` of [rows, cols].
            unsafe {
                kern.gemm_f32(s, from, wgt, sums.ptr, rows as i32, cols as i32, inp as i32)?;
                launch!(self.k.bias32, grid_of(rows * cols), [256, 1, 1], s; sums.ptr, bias, to, plus, cols as i32, act, (rows * cols) as i64)
            }
        };
        // (a layer part's output product added to X: its f32 sums and its bias rounded once, times the part's scale where it has one)
        let add = |from: u64, wgt: u64, bias: u64, inp: usize, scale: &Option<String>| -> Result<()> {
            let Some(g) = scale else { return lin(from, wgt, bias, 0, nn, hid, inp, 0, x.ptr) };
            let g = put(g)?;
            // SAFETY: as `lin`'s, the scale [hidden] within the weights' buffer, X [nn, hidden].
            unsafe {
                kern.gemm_f32(s, from, wgt, sums.ptr, nn as i32, hid as i32, inp as i32)?;
                launch!(self.k.scale32, grid_of(nn * hid), [256, 1, 1], s; sums.ptr, bias, g, x.ptr, hid as i32, (nn * hid) as i64)
            }
        };
        // SAFETY: the buffers above, of the sizes the kernels and products read and write (X, H and the middle rows [n, hidden] (H the patches as read),
        // the wide buffer [n, the widest row a patch], the window order's rows [n, 3 hidden], the heads [heads, n, 96], the adapter's rows [n / block,
        // its widths]); a step's tensors within the weights' buffer (`room`); synchronized before a read.
        unsafe {
            for step in &self.steps {
                cur.set(0);
                match step {
                    Step::EmbedTable { patch, pos, norm, eps } => {
                        // (the patch product padded with zero columns to the products' step; the patches as read into H, padded into the wide buffer)
                        let (raw, pw) = (room(hid * pd)?, room(hid * pdp)?);
                        copy(patch, raw)?;
                        launch!(self.k.pad, grid_of(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        let (table, nw_, nb_) = (put(pos)?, put(&norm[0])?, put(&norm[1])?);
                        copy_h2d_async(h.ptr, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                        launch!(self.k.pad, grid_of(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_fill(s, big.ptr, pw, mid.ptr, n as i32, ci, pdp as i32)?;
                        launch!(self.k.embed, [n as u32, 1, 1], [256, 1, 1], s; mid.ptr, zeros.ptr, table, idx_b.ptr, wt_b.ptr, h.ptr, ci, taps)?;
                        self.k.rows.run(s, &Rows::layer_norm((h.ptr, ci), (nw_, nb_), (x.ptr, ci), n as u32, ci, *eps))?;
                        look(&mut seen, 0)?;
                    }
                    Step::EmbedNorm { patch, norm, eps } => {
                        // (the patch product's tensor as read, an f32 one rounded to bf16 as its class holds it; padded with zero columns to the products'
                        // step, as the pixels are)
                        let pw = room(hid * pdp)?;
                        let raw = match self.src.get(patch).map(|s| s.2) {
                            Some(b) if b == 4 * hid * pd => {
                                let (single, raw) = (room(2 * hid * pd)?, room(hid * pd)?);
                                copy(patch, single)?;
                                launch!(self.k.bias32, grid_of(hid * pd), [256, 1, 1], s; single, zeros.ptr, raw, 0u64, ci, 0i32, (hid * pd) as i64)?;
                                raw
                            }
                            _ => put(patch)?,
                        };
                        launch!(self.k.pad, grid_of(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        let (nw_, nb_) = (put(&norm[0])?, put(&norm[1])?);
                        copy_h2d_async(h.ptr, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                        launch!(self.k.pad, grid_of(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_fill(s, big.ptr, pw, mid.ptr, n as i32, ci, pdp as i32)?;
                        self.k.rows.run(s, &Rows::layer_norm((mid.ptr, ci), (nw_, nb_), (x.ptr, ci), n as u32, ci, *eps))?;
                        look(&mut seen, 0)?;
                    }
                    Step::RmsOnce { norm, eps } => {
                        let nw_ = put(norm)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM, (x.ptr, ci), nw_, (h.ptr, ci), nn as u32, ci, *eps).threads(256))?;
                    }
                    Step::TurnedAttention { qkv: names, biases, o, heads, width, theta, turn } => {
                        let hd = width / heads;
                        if grids.len() != 1 {
                            return err("several pictures at once for a tower whose attention reads one");
                        }
                        let (qw, ow) = (stack(names)?, put(&o.0)?);
                        let qbias = if biases.is_empty() { zeros.ptr } else { stack(biases)? };
                        let ob = o.1.as_ref().map_or(Ok(zeros.ptr), |b| put(b))?;
                        lin(h.ptr, qw, qbias, big.ptr, nn, 3 * width, hid, 0, 0)?;
                        let rot = turned_of(*theta, hd, *turn);
                        let rot_b = Buf::new(rot.len() * 4)?;
                        rot_b.write(0, &rot)?;
                        let how = match turn {
                            Turn::InTurn => 2i32,
                            Turn::Thirds => 3,
                        };
                        let to = turned_room(hd);
                        launch!(self.k.heads, [nn as u32, 1, 1], [64, 1, 1], s; big.ptr, 0u64, 0u64, pos_b.ptr, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, nn as i32, *heads as i32, *heads as i32, hd as i32, 0f32, to as i32, how)?;
                        let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                        let blocks = [(nn as u32).div_ceil(64), *heads as u32, 1];
                        if to == MAX_HEAD128 {
                            launch!(self.k.attn128, blocks, [128, 1, 1], smem self.k.smem128, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, nn as i32, sl2, hd as i32)?;
                        } else {
                            launch!(self.k.attn, blocks, [128, 1, 1], smem ATTN_SMEM, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, nn as i32, sl2, hd as i32)?;
                        }
                        lin(h.ptr, ow, ob, 0, nn, hid, *width, 0, x.ptr)?;
                        // (the rotary's table is read by the queued kernels before it is let go)
                        dev.sync()?;
                    }
                    Step::SlimMlp { up, down, inter, act } => {
                        let (uw, dw) = (put(up)?, put(down)?);
                        lin(h.ptr, uw, zeros.ptr, big.ptr, nn, *inter, hid, code(*act), 0)?;
                        lin(big.ptr, dw, zeros.ptr, 0, nn, hid, *inter, 0, x.ptr)?;
                    }
                    Step::ProjectTwice { each_up, each_down, up, down, hidden, act } => {
                        // (each product alone in the weights' buffer: the block's first is a row of four of the text's rows wide)
                        let rows = |from: u64, w: &[String; 2], to: u64, rows: usize, cols: usize, inp: usize, act: i32| -> Result<()> {
                            cur.set(0);
                            let (pw, pb) = (put(&w[0])?, put(&w[1])?);
                            lin(from, pw, pb, to, rows, cols, inp, act, 0)
                        };
                        rows(x.ptr, each_up, a1.ptr, n, *hidden, hid, code(*act))?;
                        rows(a1.ptr, each_down, a2.ptr, n, a_out, *hidden, 0)?;
                        rows(a2.ptr, up, a1.ptr, m, *hidden, a_out * blk, code(*act))?;
                        rows(a1.ptr, down, out.ptr, m, a_out, *hidden, 0)?;
                    }
                    Step::EmbedEdgeTable { patch, pos, class, norm } => {
                        // (as `EmbedTable`, the class row before the patches' where the tower has one: its two tensors' sum, made here, beside the
                        // patches' sums in H; then every row's norm)
                        let (raw, pw) = (room(hid * pd)?, room(hid * pdp)?);
                        copy(patch, raw)?;
                        launch!(self.k.pad, grid_of(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        let table = put(pos)?;
                        copy_h2d_async(h.ptr, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                        launch!(self.k.pad, grid_of(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_fill(s, big.ptr, pw, mid.ptr, n as i32, ci, pdp as i32)?;
                        // (the sums: X where no norm follows them)
                        let summed = if norm.is_some() { h.ptr } else { x.ptr };
                        let rows = summed + (pre * hid * 2) as u64;
                        launch!(self.k.embed, [n as u32, 1, 1], [256, 1, 1], s; mid.ptr, zeros.ptr, table, idx_b.ptr, wt_b.ptr, rows, ci, taps)?;
                        if let Some([a, b]) = class {
                            let (a, b) = (self.values(a, hid)?, self.values(b, hid)?);
                            let row: Vec<u16> = a
                                .iter()
                                .zip(&b)
                                .map(|(&a, &b)| (round(f32::from_bits((a as u32) << 16) + f32::from_bits((b as u32) << 16)).to_bits() >> 16) as u16)
                                .collect();
                            copy_h2d_async(summed, row.as_ptr() as *const _, hid * 2, s)?;
                        }
                        if let Some(([w, b], eps)) = norm {
                            let (nw_, nb_) = (put(w)?, put(b)?);
                            self.k.rows.run(s, &Rows::layer_norm((h.ptr, ci), (nw_, nb_), (x.ptr, ci), nn as u32, ci, *eps))?;
                        }
                        look(&mut seen, 0)?;
                    }
                    Step::EmbedBiasTable { patch, bias, pos } => {
                        // (as `EmbedTable`, the product's bias added and no norm after it: the sum is X)
                        let (raw, pw) = (room(hid * pd)?, room(hid * pdp)?);
                        copy(patch, raw)?;
                        launch!(self.k.pad, grid_of(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        let (table, b) = (put(pos)?, put(bias)?);
                        copy_h2d_async(h.ptr, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                        launch!(self.k.pad, grid_of(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        // (the product and its bias rounded once, as the release's convolution is; then the table's taps, the sum rounded)
                        lin(big.ptr, pw, b, mid.ptr, n, hid, pdp, 0, 0)?;
                        launch!(self.k.embed, [n as u32, 1, 1], [256, 1, 1], s; mid.ptr, zeros.ptr, table, idx_b.ptr, wt_b.ptr, x.ptr, ci, taps)?;
                        look(&mut seen, 0)?;
                    }
                    Step::EmbedCropTable { patch, pos, prefix } => {
                        // (as `EmbedTable`, no norm after it: the product rounded, the table's taps added, the sum after the prefix's rows in X)
                        let (raw, pw) = (room(hid * pd)?, room(hid * pdp)?);
                        copy(patch, raw)?;
                        launch!(self.k.pad, grid_of(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        let table = put(pos)?;
                        copy_h2d_async(h.ptr, patches.as_ptr() as *const _, patches.len() * 2, s)?;
                        launch!(self.k.pad, grid_of(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_fill(s, big.ptr, pw, mid.ptr, n as i32, ci, pdp as i32)?;
                        launch!(self.k.embed, [n as u32, 1, 1], [256, 1, 1], s; mid.ptr, zeros.ptr, table, idx_b.ptr, wt_b.ptr, x.ptr + (pre * hid * 2) as u64, ci, taps)?;
                        let bytes = copy(prefix, x.ptr)?;
                        if bytes != pre * hid * 2 {
                            return err(format!("{prefix}: {bytes} bytes, where {pre} rows of {hid} are"));
                        }
                        look(&mut seen, 0)?;
                    }
                    Step::Shuffle { norm, eps, merged, rms_eps, up, down, hidden, act } => {
                        // (the patches' rows, past the prefix's: normed where the tower has its final norm; a block's rows side by side are its rows as
                        // they lie, the blocks' order's; the row's RMS norm, the two products)
                        let rows = x.ptr + (pre * hid * 2) as u64;
                        let from = match norm {
                            Some([w, b]) => {
                                let (nw_, nb_) = (put(w)?, put(b)?);
                                self.k.rows.run(s, &Rows::layer_norm((rows, ci), (nw_, nb_), (h.ptr, ci), n as u32, ci, *eps))?;
                                h.ptr
                            }
                            None => rows,
                        };
                        let mw = put(merged)?;
                        self.k.rows.run(
                            s,
                            &Rows::norm(lists::NORM, (from, (hid * blk) as i32), mw, (big.ptr, (hid * blk) as i32), m as u32, (hid * blk) as i32, *rms_eps)
                                .threads(256),
                        )?;
                        let (uw, dw) = (put(up)?, put(down)?);
                        lin(big.ptr, uw, zeros.ptr, a1.ptr, m, *hidden, hid * blk, code(*act), 0)?;
                        lin(a1.ptr, dw, zeros.ptr, out.ptr, m, a_out, *hidden, 0, 0)?;
                    }
                    Step::Ln { norm, eps } => {
                        let (nw_, nb_) = (put(&norm[0])?, put(&norm[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (nw_, nb_), (h.ptr, ci), nn as u32, ci, *eps))?;
                    }
                    Step::WindowedAttention { qkv: names, biases, o, heads, theta, window, scale, pairs } => {
                        let hd = hid / heads;
                        let (qw, qbias, ow, ob) = (stack(names)?, stack(biases)?, put(&o[0])?, put(&o[1])?);
                        lin(h.ptr, qw, qbias, big.ptr, nn, 3 * hid, hid, 0, 0)?;
                        // (a window's rows together where the layer is windowed: its rows, its places and its windows' first rows)
                        let (from, pos, seg, segs, longest) = match orders.get(window) {
                            Some((order, _, seg, pos, segs, longest)) => {
                                launch!(self.k.pick, [n as u32, 1, 1], [256, 1, 1], s; big.ptr, order.ptr, 1i32, 0u64, 0u64, gathered.ptr, 3 * ci)?;
                                (gathered.ptr, pos.ptr, seg.ptr, *segs, *longest)
                            }
                            None => (big.ptr, pos_b.ptr, whole.ptr, grids.len(), most),
                        };
                        let rot = rot_of(*theta, hd, pairs.map(|p| p.1));
                        let rot_b = Buf::new(rot.len() * 4)?;
                        rot_b.write(0, &rot)?;
                        launch!(self.k.rope96, [nn as u32, 1, 1], [256, 1, 1], s; from, pos, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, nn as i32, *heads as i32, hd as i32, i32::from(pairs.is_some()))?;
                        let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                        let to = if orders.contains_key(window) { mid.ptr } else { h.ptr };
                        launch!(self.k.attn96, [(longest as u32).div_ceil(64), *heads as u32, segs as u32], [128, 1, 1], smem self.k.smem96, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, to, nn as i32, sl2, hd as i32, seg)?;
                        // (the windows' rows back in the blocks' order)
                        if let Some((_, back, ..)) = orders.get(window) {
                            launch!(self.k.pick, [n as u32, 1, 1], [256, 1, 1], s; mid.ptr, back.ptr, 1i32, 0u64, 0u64, h.ptr, ci)?;
                        }
                        add(h.ptr, ow, ob, hid, scale)?;
                        // (the rotary's table is read by the queued kernels before it is let go)
                        dev.sync()?;
                    }
                    Step::PlainMlp { up, down, inter, act, scale } => {
                        // (neurons that are no multiple of the products' step: the first product's rows and bias, and the second's columns, padded with
                        // zeros to it: a padded neuron is act(0) of a zero row, which the second's zero column leaves out)
                        let pad = inter.next_multiple_of(STEP);
                        let (uw, ub) = (room(pad * hid)?, room(pad)?);
                        if pad != *inter {
                            memset_async(uw, 0, pad * hid * 2, s)?;
                            memset_async(ub, 0, pad * 2, s)?;
                        }
                        copy(&up[0], uw)?;
                        copy(&up[1], ub)?;
                        let dw = match pad == *inter {
                            true => put(&down[0])?,
                            false => {
                                let (dw, raw) = (room(hid * pad)?, room(hid * inter)?);
                                copy(&down[0], raw)?;
                                launch!(self.k.pad, grid_of(hid * pad), [256, 1, 1], s; raw, dw, *inter as i32, pad as i32, (hid * pad) as i64)?;
                                dw
                            }
                        };
                        let db = put(&down[1])?;
                        lin(h.ptr, uw, ub, big.ptr, nn, pad, hid, code(*act), 0)?;
                        add(big.ptr, dw, db, pad, scale)?;
                    }
                    Step::Seen { after } => look(&mut seen, *after)?,
                    Step::Adapt { norm, up, mid: mid_w, down, hidden, act, eps } => {
                        let (nw_, nb_) = (put(&norm[0])?, put(&norm[1])?);
                        self.k.rows.run(s, &Rows::layer_norm((x.ptr, ci), (nw_, nb_), (h.ptr, ci), n as u32, ci, *eps))?;
                        launch!(self.k.shuffle, [m as u32, 1, 1], [256, 1, 1], s; h.ptr, big.ptr, ci, blk as i32)?;
                        let (uw, mw, dw) = (put(up)?, put(mid_w)?, put(down)?);
                        lin(big.ptr, uw, zeros.ptr, a1.ptr, m, *hidden, hid * blk, code(*act), 0)?;
                        lin(a1.ptr, mw, zeros.ptr, a2.ptr, m, *hidden, *hidden, code(*act), 0)?;
                        lin(a2.ptr, dw, zeros.ptr, out.ptr, m, a_out, *hidden, 0, 0)?;
                    }
                    Step::Merge { norm, up, down, hidden, act, eps, .. } => {
                        let nw_ = put(norm)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x.ptr, ci), nw_, (h.ptr, ci), n as u32, ci, *eps).threads(256))?;
                        launch!(self.k.shuffle, [m as u32, 1, 1], [256, 1, 1], s; h.ptr, big.ptr, ci, blk as i32)?;
                        let (uw, ub, dw, db) = (put(&up[0])?, put(&up[1])?, put(&down[0])?, put(&down[1])?);
                        lin(big.ptr, uw, ub, a1.ptr, m, *hidden, hid * blk, code(*act), 0)?;
                        lin(a1.ptr, dw, db, out.ptr, m, a_out, *hidden, 0, 0)?;
                    }
                    Step::ProjectBlocks { post, post_rms, out: last, norm, up, down, hidden, act, eps } => {
                        // (the tower's last norm of X into H and the projector's of that back into X, which nothing reads after it; or the projector's
                        // alone, or neither: X's rows past the prefix's as they are; a block's rows side by side are its rows as they lie)
                        let rows = x.ptr + (pre * hid * 2) as u64;
                        let norm = match norm {
                            Some([w, b]) => Some((put(w)?, put(b)?)),
                            None => None,
                        };
                        let from = match (post, norm) {
                            (Some((w, post_eps)), Some((nw_, nb_))) => {
                                let (pw_, pb_) = (put(&w[0])?, put(&w[1])?);
                                self.k.rows.run(s, &Rows::layer_norm((rows, ci), (pw_, pb_), (h.ptr, ci), n as u32, ci, *post_eps))?;
                                self.k.rows.run(s, &Rows::layer_norm((h.ptr, ci), (nw_, nb_), (x.ptr, ci), n as u32, ci, *eps))?;
                                x.ptr
                            }
                            (None, Some((nw_, nb_))) => {
                                self.k.rows.run(s, &Rows::layer_norm((rows, ci), (nw_, nb_), (h.ptr, ci), n as u32, ci, *eps))?;
                                h.ptr
                            }
                            (None, None) => match post_rms {
                                Some((w, eps)) => {
                                    let nw_ = put(w)?;
                                    self.k.rows.run(s, &Rows::norm(lists::NORM, (rows, ci), nw_, (h.ptr, ci), n as u32, ci, *eps).threads(256))?;
                                    h.ptr
                                }
                                None => rows,
                            },
                            (Some(_), None) => return err("a projector with no norm after a tower's last norm: not this engine's"),
                        };
                        let bias = |b: &Option<String>| b.as_ref().map_or(Ok(zeros.ptr), |b| put(b));
                        let (uw, ub, dw, db) = (put(&up.0)?, bias(&up.1)?, put(&down.0)?, bias(&down.1)?);
                        lin(from, uw, ub, a1.ptr, m, *hidden, hid * blk, code(*act), 0)?;
                        match last {
                            // (the image's rows through a norm of their own)
                            Some((w, eps)) => {
                                let nw_ = put(w)?;
                                lin(a1.ptr, dw, db, a2.ptr, m, a_out, *hidden, 0, 0)?;
                                self.k.rows.run(
                                    s,
                                    &Rows::norm(lists::NORM, (a2.ptr, a_out as i32), nw_, (out.ptr, a_out as i32), m as u32, a_out as i32, *eps).threads(256),
                                )?;
                            }
                            None => lin(a1.ptr, dw, db, out.ptr, m, a_out, *hidden, 0, 0)?,
                        }
                    }
                    Step::ProjectConvs { first, second, down, mid: mid_c, wide } => {
                        // (each convolution's nine rows a place gathered side by side, the patches' by their places in the blocks' order and the first's
                        // own in row order; each product's weight alone in the weights' buffer)
                        let (mut of_x, mut of_a1) = (Vec::with_capacity(n / 4 * 9), Vec::with_capacity(m * 9));
                        let (mut at_x, mut at_a1) = (0, 0);
                        for &(gh, gw) in grids {
                            let at = crate::runtime::reference::tower::index(gh, gw, mg);
                            let (oh, ow) = (gh / 2, gw / 2);
                            let near = |gh: usize, gw: usize| crate::runtime::kinds::conv_taps(gh, gw).into_iter().flatten();
                            of_x.extend(near(gh, gw).map(|p| p.map_or(-1, |(r, c)| (at_x + at[r * gw + c]) as i32)));
                            of_a1.extend(near(oh, ow).map(|p| p.map_or(-1, |(r, c)| (at_a1 + r * ow + c) as i32)));
                            (at_x, at_a1) = (at_x + gh * gw, at_a1 + oh * ow);
                        }
                        let (of_x, of_a1) = (ints(&of_x)?, ints(&of_a1)?);
                        let (cw, cb) = (put(&first[0])?, put(&first[1])?);
                        launch!(self.k.nine, [(n / 4) as u32, 1, 1], [256, 1, 1], s; x.ptr, of_x.ptr, big.ptr, ci)?;
                        lin(big.ptr, cw, cb, a1.ptr, n / 4, *mid_c, 9 * hid, 0, 0)?;
                        cur.set(0);
                        let (cw, cb) = (put(&second[0])?, put(&second[1])?);
                        launch!(self.k.nine, [m as u32, 1, 1], [256, 1, 1], s; a1.ptr, of_a1.ptr, big.ptr, *mid_c as i32)?;
                        lin(big.ptr, cw, cb, a2.ptr, m, *wide, 9 * mid_c, 0, 0)?;
                        cur.set(0);
                        let dw = put(down)?;
                        lin(a2.ptr, dw, zeros.ptr, out.ptr, m, a_out, *wide, 0, 0)?;
                        // (the places are read by the queued kernels before they are let go)
                        dev.sync()?;
                    }
                    other => return err(format!("a tower of windowed layers has no step {other:?}")),
                }
            }
        }
        dev.sync()?;
        let mut rows_out = vec![0u16; m * a_out];
        out.read(0, &mut rows_out)?;
        // (a merger's: the newline row after each row of blocks)
        if t.projector.merger().is_some() {
            let nl = self.values(&self.newline, a_out)?;
            rows_out = crate::runtime::reference::tower::with_newlines(&rows_out, &nl, gw / mg);
        }
        Ok(rows_out)
    }

    /// `run`, with `seen` (a check's) given the patches' rows (bf16 [patches, hidden]) after the patch stage (stage 0) and after each layer (stage l + 1).
    pub fn run_seen(&self, dev: &Dev, kern: &Kern, img: &Image, mut seen: Option<&mut dyn FnMut(usize, Vec<u16>) -> Result<()>>) -> Result<Vec<u16>> {
        let t = &self.t;
        if t.embed.deep().is_some() {
            return self.run_deep(dev, kern, img, seen);
        }
        if is_windowed(t) {
            return self.run_windowed(dev, kern, img, seen);
        }
        if t.slices.is_some() {
            return self.run_slices(dev, kern, img, seen);
        }
        if t.projector.downsample().is_some() {
            return self.run_glm(dev, kern, img, seen);
        }
        if t.projector.routes().is_some() {
            return self.run_page(dev, kern, img, seen);
        }
        if t.tiles.is_some() {
            return self.run_tiles(dev, kern, img, seen);
        }
        let Some(proj) = t.projector.mlp() else { return err("a vision tower of window projectors over no tiles") };
        let (hid, mg, pd) = (t.hidden, t.patches.merge, t.patches.dim());
        let n = img.gh * img.gw;
        if img.merge != mg || img.patches.len() != n * pd || n == 0 || img.gh % mg != 0 || img.gw % mg != 0 {
            return err("an image whose patches are not its grid's, or not this tower's");
        }
        let s = dev.stream;
        let heads_most = t
            .layers
            .iter()
            .filter_map(|l| match l.mixer {
                TowerMixer::Attention { heads, .. } | TowerMixer::Axial { heads, .. } | TowerMixer::Fused { heads, .. } => Some(heads),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let room = head_room(t);
        let wb = Buf::new(2 * weight_elems(t) + (64 << 10))?;
        let (x, h) = (Buf::new(n * hid.max(proj.out) * 2)?, Buf::new(n * hid * 2)?);
        let (big, mid) = (Buf::new(n * wide(t) * 2)?, Buf::new(n * middle(t) * 2)?);
        let qkv: Vec<Buf> = (0..3).map(|_| Buf::new((heads_most * n * room * 2).max(2))).collect::<Result<_>>()?;
        let sums = Buf::new((n * read_sums(t) * 4).max(4))?;
        // (a projector of no biases adds this row of zeros: its product's rows as they are)
        let zeros = Buf::new(2 * proj.hidden.max(proj.out))?;
        // SAFETY: the buffer just made, its whole length.
        unsafe { crate::dev::memset_async(zeros.ptr, 0, zeros.bytes, s)? };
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
                    Step::Embed { patch, norm, eps } if pd % STEP != 0 => {
                        // (a patch's pixels not a multiple of the products' step: the product's columns and the pixels padded with zeros to it)
                        let pdp = pd.next_multiple_of(STEP);
                        let (raw, nw) = (put(patch)?, put(norm)?);
                        let pw = at.get();
                        if pw + hid * pdp * 2 > wb.bytes {
                            return err("the vision weights' buffer is too small");
                        }
                        let pw = wb.ptr + pw as u64;
                        launch!(self.k.pad, grid(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        copy_h2d_async(h.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
                        launch!(self.k.pad, grid(n * pdp), [256, 1, 1], s; h.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_fill(s, big.ptr, pw, h.ptr, ni, ci, pdp as i32)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (h.ptr, ci), nw, (x.ptr, ci), n as u32, ci, *eps).threads(256))?;
                        look(0)?;
                    }
                    Step::EmbedBiasRms { patch, bias, norm, eps } => {
                        // (the patch product's columns and the pixels padded with zeros to the products' step)
                        let pdp = pd.next_multiple_of(STEP);
                        let (raw, pb, nw) = (put(patch)?, put(bias)?, put(norm)?);
                        let pw = at.get();
                        if pw + hid * pdp * 2 > wb.bytes {
                            return err("the vision weights' buffer is too small");
                        }
                        let pw = wb.ptr + pw as u64;
                        launch!(self.k.pad, grid(hid * pdp), [256, 1, 1], s; raw, pw, pd as i32, pdp as i32, (hid * pdp) as i64)?;
                        // (the pixels in the middle buffer, which is as wide as a patch's: `middle`)
                        copy_h2d_async(mid.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
                        launch!(self.k.pad, grid(n * pdp), [256, 1, 1], s; mid.ptr, big.ptr, pd as i32, pdp as i32, (n * pdp) as i64)?;
                        kern.gemm_f32(s, big.ptr, pw, sums.ptr, ni, ci, pdp as i32)?;
                        launch!(self.k.bias32, grid(n * hid), [256, 1, 1], s; sums.ptr, pb, h.ptr, 0u64, ci, 0i32, (n * hid) as i64)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (h.ptr, ci), nw, (x.ptr, ci), n as u32, ci, *eps).threads(256))?;
                        look(0)?;
                    }
                    Step::Embed { patch, norm, eps } => {
                        let (pw, nw) = (put(patch)?, put(norm)?);
                        copy_h2d_async(big.ptr, img.patches.as_ptr() as *const _, img.patches.len() * 2, s)?;
                        kern.gemm_fill(s, big.ptr, pw, h.ptr, ni, ci, pd as i32)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (h.ptr, ci), nw, (x.ptr, ci), n as u32, ci, *eps).threads(256))?;
                        look(0)?;
                    }
                    Step::Norm { norm, eps } => {
                        let nw = put(norm)?;
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x.ptr, ci), nw, (h.ptr, ci), n as u32, ci, *eps).threads(256))?;
                    }
                    Step::Attention { qkv: names, o, q_norm, k_norm, heads, kv_heads, theta, eps, axial, pairs } => {
                        let hd = hid / heads;
                        let width = (heads + 2 * kv_heads) * hd;
                        let (w, ow) = (stack(names)?, put(o)?);
                        let (qn, kn) = match (q_norm, k_norm) {
                            (Some(a), Some(b)) => (put(a)?, put(b)?),
                            _ => (0, 0),
                        };
                        // the rotary's cos and sin of each row or column position on each of a half's head / 2 angles (the first quarter the row's
                        // frequencies, the second the column's), fp32 as the reference makes them (Pixtral's rounded to bf16, as its class's tables are)
                        let freqs: Vec<f32> = if *axial {
                            crate::runtime::reference::tower::axial_freqs(hd, *theta)
                        } else {
                            let inv: Vec<f32> = (0..hd / 4).map(|j| 1.0f32 / (*theta as f32).powf((2 * j) as f32 / (hd / 2) as f32)).collect();
                            inv.iter().chain(&inv).copied().collect()
                        };
                        let axial = *axial;
                        let rot: Vec<f32> = (0..img.gh.max(img.gw))
                            .flat_map(|p| {
                                freqs.iter().flat_map(move |&f| {
                                    let a = p as f32 * f;
                                    if axial {
                                        [crate::runtime::reference::tower::bf16_value(a.cos()), crate::runtime::reference::tower::bf16_value(a.sin())]
                                    } else {
                                        [a.cos(), a.sin()]
                                    }
                                })
                            })
                            .collect();
                        let rot_b = Buf::new(rot.len() * 4)?;
                        copy_h2d_async(rot_b.ptr, rot.as_ptr() as *const _, rot.len() * 4, s)?;
                        kern.gemm_fill(s, h.ptr, w, big.ptr, ni, width as i32, ci)?;
                        launch!(self.k.heads, rows, [64, 1, 1], s; big.ptr, qn, kn, pos_b.ptr, rot_b.ptr, qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, ni, *heads as i32, *kv_heads as i32, hd as i32, *eps, room as i32, i32::from(*pairs))?;
                        let sl2 = (1.0 / (hd as f32).sqrt()) * std::f32::consts::LOG2_E;
                        let blocks = [(n as u32).div_ceil(64), *heads as u32, 1];
                        if room == MAX_HEAD128 {
                            launch!(self.k.attn128, blocks, [128, 1, 1], smem self.k.smem128, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, ni, sl2, hd as i32)?;
                        } else {
                            launch!(self.k.attn, blocks, [128, 1, 1], smem ATTN_SMEM, s; qkv[0].ptr, qkv[1].ptr, qkv[2].ptr, h.ptr, ni, sl2, hd as i32)?;
                        }
                        kern.gemm_fill(s, h.ptr, ow, big.ptr, ni, ci, ci)?;
                        self.k.rows.run(s, &Rows::add(x.ptr, big.ptr, n * hid))?;
                        // (the stream's work done before the rotary's table is let go)
                        dev.sync()?;
                    }
                    Step::Conv { inp, taps, out, kernel } => {
                        let (iw, tw, ow) = (put(inp)?, put(taps)?, put(out)?);
                        kern.gemm_fill(s, h.ptr, iw, big.ptr, ni, 3 * ci, ci)?;
                        launch!(self.k.conv, rows, [256, 1, 1], s; big.ptr, tw, h.ptr, ci, img.gh as i32, img.gw as i32, mg as i32, *kernel as i32)?;
                        kern.gemm_fill(s, h.ptr, ow, mid.ptr, ni, ci, ci)?;
                        self.k.rows.run(s, &Rows::add(x.ptr, mid.ptr, n * hid))?;
                    }
                    Step::Mlp { gate_up, down, inter } => {
                        let (gw, dw) = (stack(gate_up)?, put(down)?);
                        kern.gemm_fill(s, h.ptr, gw, big.ptr, ni, 2 * *inter as i32, ci)?;
                        self.k.rows.run(s, &Rows::gate(lists::SILU_GATE_ROUNDED, big.ptr, mid.ptr, n as u32, *inter as i32))?;
                        kern.gemm_fill(s, mid.ptr, dw, h.ptr, ni, ci, *inter as i32)?;
                        self.k.rows.run(s, &Rows::add(x.ptr, h.ptr, n * hid))?;
                    }
                    Step::Experts { router, bias, experts, kind, inter } => {
                        // (the router as the first rows of a matrix of the products' step of rows, zeros after them; its sums read back)
                        let (wide, own) = (kind.count.next_multiple_of(STEP), self.numbers(bias, kind.count)?);
                        crate::dev::memset_async(wb.ptr, 0, wide * hid * 2, s)?;
                        let rw = put(router)?;
                        kern.gemm_f32(s, h.ptr, rw, sums.ptr, ni, wide as i32, ci)?;
                        dev.sync()?;
                        let mut scores = vec![0f32; n * wide];
                        sums.read(0, &mut scores)?;
                        let mut of: Vec<(Vec<i32>, Vec<f32>)> = vec![(Vec::new(), Vec::new()); kind.count];
                        for (i, row) in scores.chunks(wide).enumerate() {
                            for (e, w) in kind.expert_picks(&row[..kind.count], &own) {
                                of[e].0.push(i as i32);
                                of[e].1.push(w);
                            }
                        }
                        // (every expert's patches and their weights side by side; the heads' buffers hold an expert's rows and the sum, n rows each at least)
                        let places: Vec<i32> = of.iter().flat_map(|(p, _)| p.iter().copied()).collect();
                        let weights: Vec<f32> = of.iter().flat_map(|(_, w)| w.iter().copied()).collect();
                        let (places_b, weights_b) = (Buf::new(places.len() * 4)?, Buf::new(weights.len() * 4)?);
                        copy_h2d_async(places_b.ptr, places.as_ptr() as *const _, places.len() * 4, s)?;
                        copy_h2d_async(weights_b.ptr, weights.as_ptr() as *const _, weights.len() * 4, s)?;
                        let (own_rows, sum) = (qkv[0].ptr, qkv[1].ptr);
                        crate::dev::memset_async(sum, 0, n * hid * 2, s)?;
                        let (mut from, padded) = (0usize, inter.next_multiple_of(STEP));
                        for ([gate, up, down], (rows_of, _)) in experts.iter().zip(&of) {
                            let m = rows_of.len();
                            if m == 0 {
                                continue;
                            }
                            at.set(0);
                            let (gw, raw) = (stack(&[gate.clone(), up.clone()])?, put(down)?);
                            let dw = wb.ptr + at.get() as u64;
                            if at.get() + hid * padded * 2 > wb.bytes {
                                return err("the vision weights' buffer is too small");
                            }
                            let (idx, mi) = (places_b.ptr + 4 * from as u64, m as i32);
                            launch!(self.k.pick, [m as u32, 1, 1], [256, 1, 1], s; h.ptr, idx, 1i32, 0u64, 0u64, own_rows, ci)?;
                            kern.gemm_fill(s, own_rows, gw, big.ptr, mi, 2 * *inter as i32, ci)?;
                            self.k.rows.run(s, &Rows::gate(lists::SILU_GATE_ROUNDED, big.ptr, mid.ptr, m as u32, *inter as i32))?;
                            let (values, dw) = if padded == *inter {
                                (mid.ptr, raw)
                            } else {
                                launch!(self.k.pad, grid(hid * padded), [256, 1, 1], s; raw, dw, *inter as i32, padded as i32, (hid * padded) as i64)?;
                                launch!(self.k.pad, grid(m * padded), [256, 1, 1], s; mid.ptr, big.ptr, *inter as i32, padded as i32, (m * padded) as i64)?;
                                (big.ptr, dw)
                            };
                            kern.gemm_fill(s, values, dw, own_rows, mi, ci, padded as i32)?;
                            launch!(self.k.route_add, [m as u32, 1, 1], [256, 1, 1], s; own_rows, idx, weights_b.ptr + 4 * from as u64, sum, ci)?;
                            from += m;
                        }
                        self.k.rows.run(s, &Rows::add(x.ptr, sum, n * hid))?;
                        // (the stream's work done before the patches' places and weights are let go)
                        dev.sync()?;
                    }
                    Step::Seen { after } => look(*after)?,
                    Step::Project { post, norm, up, down, hidden, act, eps } => {
                        let (m, mw, out) = (n / (mg * mg), hid * mg * mg, proj.out);
                        let (nw, nb, uw, ub, dw, db) = (put(&norm[0])?, put(&norm[1])?, put(&up[0])?, put(&up[1])?, put(&down[0])?, put(&down[1])?);
                        let code = if *act == Act::GeluTanh { 1i32 } else { 2i32 };
                        let last = match post {
                            Some((w, e)) => {
                                let pw = put(w)?;
                                self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x.ptr, ci), pw, (big.ptr, ci), n as u32, ci, *e).threads(256))?;
                                big.ptr
                            }
                            None => x.ptr,
                        };
                        self.k.rows.run(s, &Rows::layer_norm((last, ci), (nw, nb), (h.ptr, ci), n as u32, ci, *eps))?;
                        kern.gemm_fill(s, h.ptr, uw, big.ptr, m as i32, *hidden as i32, mw as i32)?;
                        launch!(self.k.bias, grid(m * hidden), [256, 1, 1], s; big.ptr, ub, 0u64, *hidden as i32, code, (m * hidden) as i64)?;
                        kern.gemm_fill(s, big.ptr, dw, x.ptr, m as i32, out as i32, *hidden as i32)?;
                        launch!(self.k.bias, grid(m * out), [256, 1, 1], s; x.ptr, db, 0u64, out as i32, 0i32, (m * out) as i64)?;
                    }
                    Step::ProjectMerging { norm, merge, up, down, hidden, act, eps } => {
                        // (each block's rows' channels interleaved into the wide buffer, the merging product into H, then the projector's two)
                        let (m, out) = (n / (mg * mg), proj.out);
                        let nw = put(norm)?;
                        let code = if *act == Act::GeluTanh { 1i32 } else { 2i32 };
                        self.k.rows.run(s, &Rows::norm(lists::NORM_ROUNDED, (x.ptr, ci), nw, (h.ptr, ci), n as u32, ci, *eps).threads(256))?;
                        launch!(self.k.shuffle, [m as u32, 1, 1], [256, 1, 1], s; h.ptr, big.ptr, ci, (mg * mg) as i32)?;
                        let mw = put(merge)?;
                        kern.gemm_fill(s, big.ptr, mw, h.ptr, m as i32, ci, (hid * mg * mg) as i32)?;
                        let (uw, dw) = (put(&up.0)?, put(&down.0)?);
                        let ub = match &up.1 {
                            Some(b) => put(b)?,
                            None => zeros.ptr,
                        };
                        let db = match &down.1 {
                            Some(b) => put(b)?,
                            None => zeros.ptr,
                        };
                        kern.gemm_fill(s, h.ptr, uw, big.ptr, m as i32, *hidden as i32, ci)?;
                        launch!(self.k.bias, grid(m * hidden), [256, 1, 1], s; big.ptr, ub, 0u64, *hidden as i32, code, (m * hidden) as i64)?;
                        kern.gemm_fill(s, big.ptr, dw, x.ptr, m as i32, out as i32, *hidden as i32)?;
                        launch!(self.k.bias, grid(m * out), [256, 1, 1], s; x.ptr, db, 0u64, out as i32, 0i32, (m * out) as i64)?;
                    }
                    other => return err(format!("a tower of a whole image has no step {other:?}")),
                }
            }
        }
        dev.sync()?;
        let mut out = vec![0u16; img.tokens() * proj.out];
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
            patches: Patches { channels: 3, patch: 8, frames: 2, merge: 2, frame_major: false, channel_last: false },
            hidden: 128,
            embed: PatchEmbed::LinearRms { eps: 1e-5 },
            layers: vec![conv, attn],
            projector: TowerOut::Mlp(Projector {
                norm_eps: 1e-6,
                hidden: 256,
                act: Act::Gelu,
                out: 512,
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

    /// A tower of tiles lowers to its patch stage, each plain layer up to the last a projector reads (a norm, the attention, a norm, the MLP, the
    /// place a check reads) and each window projector after the layer its tap says, the corners' after the mean's of the same layer; the layers past
    /// the last tap are not run. Granite Vision's small model's: the mean after layers 2 and 4, two corners after 4.
    #[cfg(feature = "dev")]
    #[test]
    fn a_tower_of_tiles_lowers_to_its_steps() {
        let dir = std::env::temp_dir().join(format!("glyd-tower-tiles-{}", std::process::id()));
        crate::logits::random_model("granite-vision", &dir).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{}", e.msg));
        let _ = std::fs::remove_dir_all(&dir);
        let (t, roles) = (d.tower.as_ref().expect("its tower"), d.vision.as_ref().expect("its roles"));
        takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
        let steps = lower(t, roles).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(steps.len(), 1 + 4 * 5 + 4);
        assert!(matches!(&steps[0], Step::EmbedPos { side: 4, pos, .. } if pos == "model.vision_tower.vision_model.embeddings.position_embedding.weight"));
        assert!(matches!(&steps[1], Step::Ln { norm, .. } if norm[1] == "model.vision_tower.vision_model.encoder.layers.0.layer_norm1.bias"));
        let Step::PlainAttention { qkv, biases, heads: 2, .. } = &steps[2] else { panic!("{:?}", steps[2]) };
        assert!(qkv[2].ends_with("layers.0.self_attn.v_proj.weight") && biases[0].ends_with("layers.0.self_attn.q_proj.bias"));
        assert!(matches!(&steps[4], Step::PlainMlp { inter: 256, act: Act::GeluTanh, .. }) && steps[5] == Step::Seen { after: 1 });
        let windows: Vec<(usize, usize, Pick)> =
            steps.iter().enumerate().filter_map(|(i, s)| if let Step::Window { k, pick, .. } = s { Some((i, *k, *pick)) } else { None }).collect();
        assert_eq!(windows, [(11, 0, Pick::Mean), (22, 1, Pick::Mean), (23, 2, Pick::Corner(0)), (24, 3, Pick::Corner(1))]);
        let Step::Window { w, .. } = &steps[23] else { unreachable!() };
        assert_eq!(w.own_qkv[1], "model.spatial_projectors.0.qformer.encoder.layer.0.attention.attention.key.weight");
        assert_eq!(w.cross_kv[3], "model.spatial_projectors.0.qformer.encoder.layer.0.crossattention.attention.value.bias");
        // (a tower whose last tap is after its second layer runs two layers)
        let mut short = t.clone();
        let TowerOut::Windows(w) = &mut short.projector else { unreachable!() };
        w.taps.truncate(1);
        assert_eq!(lower(&short, roles).unwrap().len(), 1 + 2 * 5 + 1);
        // (what the kernels do not take, in words)
        let refused = |t: TowerDesc, word: &str| {
            let e = takes(&t).unwrap_err().msg;
            assert!(e.contains(word), "{e}");
        };
        refused(TowerDesc { hidden: 96, ..t.clone() }, "multiples of 128");
        let mut keys = t.clone();
        let TowerOut::Windows(w) = &mut keys.projector else { unreachable!() };
        w.window = 3;
        refused(keys, "not whole");
        refused(TowerDesc { tiles: None, ..t.clone() }, "over no tiles");
        assert!(Stages::bytes(t, 3 * 16) > 2 * weight_elems(t));
    }

    /// dots3.note's tower lowers to its patch stage with a bias, and each layer to a norm, the attention of one product, a norm, the MLP or the routed experts,
    /// and the place a check reads; its projector norms the rows twice. Its small model's: two layers of an MLP, one of 4 experts, one of 8. The buffer
    /// its pixels go through is as wide as a patch's, which here is wider than the tower and its MLPs; a tower that pads them from its rows' own buffer
    /// is refused where they are wider than it.
    #[cfg(feature = "dev")]
    #[test]
    fn a_tower_of_routed_experts_lowers_to_its_steps() {
        let dir = std::env::temp_dir().join(format!("glyd-tower-routed-{}", std::process::id()));
        crate::logits::random_model("dots-vl", &dir).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{}", e.msg));
        let _ = std::fs::remove_dir_all(&dir);
        let (t, roles) = (d.tower.as_ref().expect("its tower"), d.vision.as_ref().expect("its roles"));
        takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
        let steps = lower(t, roles).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(steps.len(), 1 + 4 * 5 + 1);
        assert!(matches!(&steps[0], Step::EmbedBiasRms { bias, .. } if bias.starts_with("vision_encoder.") && bias.ends_with(".bias")), "{:?}", steps[0]);
        assert!(matches!(&steps[2], Step::Attention { qkv, heads: 2, kv_heads: 2, q_norm: Some(_), .. } if qkv.len() == 1), "{:?}", steps[2]);
        assert!(matches!(&steps[4], Step::Mlp { inter: 256, .. }) && steps[5] == Step::Seen { after: 1 });
        for (at, count) in [(14, 4), (19, 8)] {
            let Step::Experts { bias, experts, kind, inter: 192, .. } = &steps[at] else { panic!("{:?}", steps[at]) };
            assert_eq!((experts.len(), kind.count, kind.picks), (count, count, 2));
            assert!(bias.starts_with("vision_encoder.") && experts[count - 1].iter().all(|n| n.contains(&format!(".experts.{}.", count - 1))), "{experts:?}");
        }
        assert!(matches!(&steps[21], Step::Project { post: Some(_), hidden: 512, .. }), "{:?}", steps[21]);
        assert!(Stages::bytes(t, 4 * 6) > 2 * weight_elems(t));
        assert_eq!((t.hidden, t.patches.dim(), middle(t)), (128, 588, 588));
        let mut own = t.clone();
        own.patches.patch = 8;
        assert_eq!(middle(&own), 256);
        own = TowerDesc { embed: PatchEmbed::LinearRms { eps: 1e-5 }, ..t.clone() };
        assert!(takes(&own).unwrap_err().msg.contains("whose patches are 588 values"));
    }

    /// Kimi-K3's tower lowers to its patch stage with the bilinear table, each layer to a norm, the attention of one product wider than the tower, a norm,
    /// the MLP with no gate and the place a check reads, and its projector with a norm of the rows before and one of its outputs after. MiniMax-M3.1's to its
    /// patch stage with a LayerNorm, each layer the same way in three products and biases, and its two MLPs. Their small models'.
    #[cfg(feature = "dev")]
    #[test]
    fn kimis_and_minimaxs_towers_lower_to_their_steps() {
        let of = |case: &str| {
            let dir = std::env::temp_dir().join(format!("glyd-tower-{case}-{}", std::process::id()));
            crate::logits::random_model(case, &dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let _ = std::fs::remove_dir_all(&dir);
            let t = d.tower.clone().expect("its tower");
            takes(&t).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let steps = lower(&t, d.vision.as_ref().expect("its roles")).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            (t, steps)
        };
        for (case, own) in [("kimi-vl", "vision_tower.encoder.blocks."), ("minimax-vl", "vision_tower.vision_model.encoder.layers.")] {
            let (t, steps) = of(case);
            assert_eq!((t.layers.len(), steps.len()), (2, 1 + 2 * 5 + 1), "{case}: {steps:?}");
            assert_eq!((&steps[5], &steps[10]), (&Step::Seen { after: 1 }, &Step::Seen { after: 2 }), "{case}");
            assert!(format!("{:?}", steps[2]).contains(&format!("{own}0.")) && format!("{:?}", steps[7]).contains(&format!("{own}1.")), "{case}: {steps:?}");
            // (the buffers hold what the steps write)
            assert!(Stages::bytes(&t, 4 * 6) > 2 * weight_elems(&t), "{case}");
        }
        let (t, _) = of("kimi-vl");
        assert!(matches!(t.layers[0].mixer, TowerMixer::Slim { heads: 2, width: 256, .. }) && t.hidden == 128, "{:?}", t.layers[0]);
        let (t, _) = of("minimax-vl");
        assert!(matches!(t.layers[0].mixer, TowerMixer::Triaxial { heads: 16, .. }) && t.hidden == 1280, "{:?}", t.layers[0]);
    }

    /// The buffers of a tower's queries, keys and values are as wide as the kernels pad a head to, whatever its channels: heads of 88 and 96 are padded to
    /// 128 where a layer's are turned over one picture, and a windowed layer's of 96 to 96.
    #[test]
    fn the_heads_buffers_hold_what_the_kernels_pad_them_to() {
        let c: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/headers/MiniMax-M3.1-Flash.json")).unwrap();
        let c: serde_json::Value = serde_json::from_str(c["config"].as_str().unwrap()).unwrap();
        let released = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg)).tower.expect("its tower");
        let (heads, act, theta) = (16, Act::Gelu, 1e4);
        let room = |hidden: usize, mixer: TowerMixer| {
            let mut t = released.clone();
            t.hidden = hidden;
            t.layers.iter_mut().for_each(|l| l.mixer = mixer);
            windowed_room(&t)
        };
        for (hd, want) in [(64, 96), (80, 96), (88, 128), (96, 128), (104, 128), (128, 128)] {
            assert!(want >= turned_room(hd), "{hd}");
            assert_eq!(room(heads * hd, TowerMixer::Triaxial { heads, act, theta }), want, "{hd}");
            // (a layer's own width beside a narrower tower's)
            assert_eq!(room(1024, TowerMixer::Slim { heads, width: heads * hd, act, theta }), want, "{hd}");
        }
        assert_eq!(room(heads * 96, TowerMixer::Windowed { heads, act, theta, window: 0 }), 96);
        assert_eq!(windowed_room(&released), 96);
    }

    /// Unlimited OCR's towers lower to the first's patch stage, its layers and its neck, the class's row and the table before the second's layers, each of
    /// these as a plain tower's, and one product at the end: its small model's. The buffers hold what the steps write, however few squares an image is.
    #[cfg(feature = "dev")]
    #[test]
    fn a_tower_after_a_tower_lowers_to_its_steps() {
        let d = crate::runtime::describe::describe(&crate::logits::unlimited_vl_config(false)).unwrap_or_else(|e| panic!("{}", e.msg));
        let (t, roles) = (d.tower.as_ref().expect("its tower"), d.vision.as_ref().expect("its roles"));
        takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
        let steps = lower(t, roles).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(steps.len(), (1 + 2 + 1) + 1 + 2 * 5 + 1, "{steps:?}");
        assert!(matches!(&steps[0], Step::DeepEmbed { pos, .. } if pos == "model.sam_model.pos_embed"));
        let Step::DeepLayer { i: 1, names } = &steps[2] else { panic!("{:?}", steps[2]) };
        assert_eq!(names.rel, ["h", "w"].map(|x| format!("model.sam_model.blocks.1.attn.rel_pos_{x}")));
        assert!(matches!((&steps[3], &steps[4]), (Step::DeepNeck { .. }, Step::DeepClass { .. })) && steps[9] == Step::Seen { after: 1 });
        assert!(matches!(steps.last(), Some(Step::ProjectBeside { closing, .. }) if closing == "model.view_seperator"));
        assert!(Stages::bytes(t, 1) == Stages::bytes(t, 1 << 16) && Stages::bytes(t, 1) > 2 * weight_elems(t));
        // (a stem whose convolutions are wider than its rows and its pixels: refused or held, never short)
        let mut c = crate::logits::unlimited_vl_config(false);
        c["vision_config"]["width"]["sam_vit_b"]["downsample_channels"] = serde_json::json!([8192, 128]);
        let wide = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg)).tower.expect("its tower");
        assert!(takes(&wide).is_ok() && Stages::bytes(&wide, 1) > Stages::bytes(t, 1) + 2 * 2 * (4096 / 4) * (8192 - 768));
    }

    /// A tower of slices lowers to its patch stage, each plain layer (a norm, the attention, a norm, the MLP, the place a check reads), the window
    /// merge where it is (and the place a check reads after it) and the projector with its blocks' norm: MiniCPM-V 4.7's small model's, three plain
    /// layers with the window merge after the second. The buffers hold what the steps write: the patch padded to the products' step, the window
    /// merge's MLP a row a window.
    #[cfg(feature = "dev")]
    #[test]
    fn a_tower_of_slices_lowers_to_its_steps() {
        let dir = std::env::temp_dir().join(format!("glyd-tower-slices-{}", std::process::id()));
        crate::logits::random_model("minicpm-v", &dir).unwrap();
        let (d, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{}", e.msg));
        let _ = std::fs::remove_dir_all(&dir);
        let (t, roles) = (d.tower.as_ref().expect("its tower"), d.vision.as_ref().expect("its roles"));
        takes(t).unwrap_or_else(|e| panic!("{}", e.msg));
        let steps = lower(t, roles).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(steps.len(), 1 + 3 * 5 + 2 + 1);
        assert!(matches!(&steps[0], Step::EmbedBuckets { side: 70, pos, .. } if pos == "model.vision_tower.embeddings.position_embedding.weight"));
        assert!(matches!(&steps[4], Step::PlainMlp { inter: 256, act: Act::GeluTanh, .. }) && steps[5] == Step::Seen { after: 1 });
        let Step::WindowMerge { names, heads: 2, window: 2, inter: 1024, .. } = &steps[11] else { panic!("{:?}", steps[11]) };
        assert_eq!(
            (names.up[0].as_str(), names.norm_ffn[1].as_str()),
            ("model.vision_tower.vit_merger.linear_1.weight", "model.vision_tower.vit_merger.pre_norm.bias")
        );
        assert_eq!(steps[12], Step::Seen { after: 3 });
        let Step::ProjectMerged { merged, hidden: 512, act: Act::Gelu, .. } = &steps[18] else { panic!("{:?}", steps[18]) };
        assert_eq!(merged[0], "model.merger.mlp.0.pre_norm.weight");
        assert_eq!(wide(t), 640);
        assert!(Stages::bytes(t, 3 * 1024) > 2 * weight_elems(t));
        // (what the kernels do not take, in words)
        let mut two = t.clone();
        two.layers.push(two.layers[2]);
        two.layers.swap(3, 2);
        assert!(takes(&two).unwrap_err().msg.contains("one merge"));
        let refused = |t: TowerDesc, word: &str| {
            let e = takes(&t).unwrap_err().msg;
            assert!(e.contains(word), "{e}");
        };
        refused(TowerDesc { hidden: 96, ..t.clone() }, "multiples of 128");
        let Some(&proj) = t.projector.mlp() else { unreachable!() };
        refused(TowerDesc { projector: TowerOut::Mlp(crate::runtime::kinds::Projector { merged_norm: None, ..proj }), ..t.clone() }, "blocks' norm");
    }

    /// Step 5's release's tower (its recorded config) lowers to its patch stage, five steps a layer and the two convolutions; Inkling 2's to the same with
    /// its class row and its two bare products. The weights' buffer holds the largest step: Step 5's second convolution. Its images take what two
    /// overviews do, however many crops they are.
    #[test]
    fn the_towers_with_layer_scales_lower_to_their_steps() {
        let of = |file: &str| {
            let h: serde_json::Value = serde_json::from_str(file).unwrap();
            let c: serde_json::Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
            let d = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
            (d.tower.expect("a tower"), d.vision.expect("its roles"))
        };
        let (t, roles) = of(include_str!("../tests/fixtures/headers/Step-5-Preview.json"));
        let steps = lower(&t, &roles).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(steps.len(), 1 + 47 * 5 + 1);
        assert!(matches!(&steps[0], Step::EmbedEdgeTable { class: None, patch, .. } if patch == "vision_model.conv1.weight"), "{:?}", steps[0]);
        let one = |w: &str| vec![format!("vision_model.transformer.resblocks.0.attn.in_proj_{w}")];
        assert!(
            matches!(&steps[2], Step::WindowedAttention { qkv, biases, heads: 16, window: 0, scale: Some(s), pairs: Some((0, Angles::Rounded)), .. }
                if *qkv == one("weight") && *biases == one("bias") && s == "vision_model.transformer.resblocks.0.ls_1.gamma"),
            "{:?}",
            steps[2]
        );
        assert!(matches!(&steps[4], Step::PlainMlp { inter: 8960, act: Act::QuickGelu, scale: Some(_), .. }), "{:?}", steps[4]);
        assert!(
            matches!(steps.last(), Some(Step::ProjectConvs { mid: 3072, wide: 6144, down, .. }) if down == "vit_large_projector.weight"),
            "{:?}",
            steps.last()
        );
        assert_eq!(weight_elems(&t), 6144 * (9 * 3072 + 1));
        assert_eq!(Stages::bytes(&t, 36 * 36 * 30 + 52 * 52), Stages::bytes(&t, 2 * 52 * 52));
        assert!(Stages::bytes(&t, 52 * 52) < Stages::bytes(&t, 2 * 52 * 52));
        let mut odd = t.clone();
        odd.crops.as_mut().expect("crops").side = 500;
        assert!(takes(&odd).unwrap_err().msg.contains("crops of 500 pixels"));
        let mut odd = t;
        odd.patches.merge = 2;
        assert!(takes(&odd).unwrap_err().msg.contains("not this engine's"));
        let (t, roles) = of(include_str!("../tests/fixtures/headers/Inkling-2-Small-MXFP8.json"));
        let steps = lower(&t, &roles).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(steps.len(), 1 + 23 * 5 + 1);
        assert!(matches!(&steps[0], Step::EmbedEdgeTable { class: Some(_), .. }), "{:?}", steps[0]);
        assert!(matches!(steps.last(), Some(Step::ProjectBlocks { post: None, norm: None, up: (_, None), down: (_, None), .. })), "{:?}", steps.last());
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
        let Some(&proj) = t.projector.mlp() else { unreachable!() };
        refused(TowerDesc { projector: TowerOut::Mlp(Projector { bias: false, ..proj }), ..t.clone() }, "not this engine's");
        // (the buffers hold what the steps write: the widest row is the gated MLP's two products)
        assert_eq!(wide(&t), 512);
        assert!(Stages::bytes(&t, 64) > 2 * weight_elems(&t));
    }
}
