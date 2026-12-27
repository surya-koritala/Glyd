//! A picture through a model's vision tower on the Apple GPU: `kinds::VisionDesc` (the Qwen-VL vision transformer) and `kinds::TowerDesc` (a tower of stages),
//! each made into the same few parts when it is opened: a patch stage, layers of a mixer and a feed-forward, and sets of rows for the text, each a list of steps
//! (`Do`). A part is chosen by what the description says of it, never by a model's name, and what it computes is the CPU reference's (runtime/reference/tower.rs,
//! runtime/reference/vision.rs) in f32 on the release's 16-bit weights (`Rounding::F32`), the rows
//! for the text rounded to bf16 at the end, as the release's are. A tower with a part this backend does not run is refused in words when it is opened.
use super::gpu::{Buf, Flying, Gpu, Pass, DEADLINE};
use super::launch::{Map, NormShape, Through, With};
use super::pictures::{Apart, Beside, Look, HEAD, NO_ROW, SIDE};
use super::towers::AT_ONCE;
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::VisionRoles;
use crate::runtime::kinds::{self, Act, Clamp, PatchEmbed, Pick, Rounding, TowerDesc, TowerMixer, TowerOut, VisionDesc};
use crate::runtime::reference::tower as rt;
use crate::runtime::reference::Libm;
use crate::vision::Image;
use std::sync::Arc;

/// How the tower's tensors are read: a name and how many values are wanted of it, to its shape and its values.
pub type Tensors<'a> = &'a dyn Fn(&str, usize) -> Option<(Vec<usize>, Vec<f32>)>;

/// The stage `run_seen` shows the rows of a tower before the layers (`Stem`) as, plus the count of its own stages before it.
pub const STEM: usize = 1 << 17;

/// A matrix [rows, cols] on the GPU, bf16 where each of its values is one, and its bias.
struct Mat {
    w: Buf,
    bf16: bool,
    rows: usize,
    cols: usize,
    bias: Option<Buf>,
}

/// A norm of rows of `dim` values: a LayerNorm with its bias, or an RMS norm (none).
struct Norm {
    w: Buf,
    bias: Option<Buf>,
    dim: usize,
    eps: f32,
}

/// An attention's products, the norms of a query's and a key's heads, and its heads.
struct Heads {
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    norms: Option<[Norm; 2]>,
    look: Look,
}

/// How a rotary turns a head by a patch's row and column.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// A quarter of the head by the row, a quarter by the column.
    RowCol,
    /// Pixtral's: the row on the even frequencies, the column on the odd ones.
    Pixtral,
    /// The column plus one, then the row plus one.
    ColRow,
    /// The column and then the row, each plus this.
    Scaled(usize),
    /// The pairs in turn by the column and the row.
    InTurn,
    /// A frame, the row and the column, a third each.
    Thirds,
}

/// A layer's rotary: its base, the way it reads a place, and whether a pair is two values side by side.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Turn {
    theta: f64,
    way: Way,
    pairs: bool,
}

/// What a layer's rows are mixed with.
enum Mix {
    /// Attention over a patch's own picture (its tile, its crop), or its window of so many patches a side (`windows`), or of so many rows one after another
    /// (`quads`).
    Heads { a: Heads, turn: Option<Turn>, windows: usize, quads: usize },
    /// A gated convolution a channel over the picture's grid.
    Conv { inp: Mat, taps: Buf, kernel: usize, out: Mat },
}

/// A layer's feed-forward.
enum Ffn {
    Mlp { up: Mat, act: Act, down: Mat },
    Gated { m: [Mat; 3], limit: Option<f32> },
    Experts { kind: kinds::TowerExperts, router: Mat, bias: Vec<f32>, each: Vec<[Mat; 3]> },
}

struct Layer {
    norm_in: Norm,
    mix: Mix,
    scale_in: Option<Buf>,
    norm_ffn: Norm,
    ffn: Ffn,
    scale_ffn: Option<Buf>,
    /// The rows that are one after the layer (a window merge's: their mean, and the feed-forward of them side by side).
    merges: usize,
}

/// How a learned table's rows are read for a patch's place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Table {
    /// The row of the patch's place in its square.
    Place,
    /// The row of its place's bucket.
    Buckets,
    /// `kinds::table_taps`, `scaled_taps`, `crop_taps`, `smooth_taps`, `edge_taps`, and the Qwen-VL tower's, corners aligned.
    Crossed,
    Scaled,
    Cut,
    Smooth,
    Edge,
    Corners,
}

/// The patch stage: its product, its table, the rows it puts before a picture's patches and its norm.
struct Embed {
    patch: Mat,
    table: Option<(Buf, usize, Table)>,
    before: Vec<f32>,
    norm: Option<Norm>,
}

/// A layer of the tower before the layers: attention over windows or the whole square by one product of the queries, keys and values, the learned rows of a
/// key's distance from the query down and across, and an MLP.
struct Block {
    norm_in: Norm,
    a: Heads,
    down: Vec<f32>,
    across: Vec<f32>,
    norm_ffn: Norm,
    ffn: [Mat; 2],
}

/// A tower before the layers (`kinds::DeepStem`), which reads a square's pixels; its rows are the layers' patches.
struct Stem {
    s: kinds::DeepStem,
    places: Vec<f32>,
    blocks: Vec<Block>,
    neck: (Mat, Norm),
    mix: (Mat, Norm),
    half: Mat,
    quarter: Mat,
    /// The layers' own learned places.
    table: Vec<f32>,
}

/// A step of a set of rows for the text.
enum Do {
    /// Each row beside the one the tower before the layers gave them for its patch.
    Beside,
    Norm(Norm),
    Mat(Mat),
    Act(Act),
    /// The two products `m` of a row, the first's activation times the second, held to `limit`.
    Gated {
        m: [Mat; 2],
        limit: f32,
    },
    /// So many rows one after another made one, side by side or (`woven`) their channels in turn.
    Block {
        each: usize,
        woven: bool,
    },
    /// The blocks of `block` x `block` patches of squares of `side` a side in row order, each one row, side by side.
    Cells {
        side: usize,
        block: usize,
    },
    /// The nine rows about each second place of a picture, as a 3 x 3 convolution reads them; `first`: the patches' rows, in their blocks' order.
    Nine {
        first: bool,
    },
    /// The rows [places, width] added to a square's rows, each at its place.
    Places(Buf, usize),
    /// Every value times a number.
    Times(f32),
    Queries(Box<Queries>),
}

/// A window Q-Former projector (`kinds::Windows`).
struct Queries {
    side: usize,
    window: usize,
    per: usize,
    pick: Pick,
    norm: Norm,
    places: Buf,
    query: Buf,
    q_norm: Norm,
    own: (Heads, Norm),
    cross: (Heads, Norm),
    up: Mat,
    act: Act,
    down: Mat,
    ffn_norm: Norm,
    out: Mat,
}

/// A set of rows for the text: made of the patches' rows after so many layers by its steps.
struct Set {
    after: usize,
    steps: Vec<Do>,
}

/// How a page's route is picked (`kinds::Routes`): the router's own numbers, the tower's last norm before it, and the fine route's sets.
struct Fine {
    sets: Vec<Set>,
    router: Option<(crate::runtime::reference::tower::RouterWeights, Vec<Do>)>,
}

/// A tower on the GPU.
pub struct Tower {
    hidden: usize,
    /// A patch's pixels, and the patches a side a block is.
    dim: usize,
    merge: usize,
    stem: Option<Box<Stem>>,
    embed: Embed,
    layers: Vec<Layer>,
    sets: Vec<Set>,
    fine: Option<Fine>,
    /// The learned row that ends a line of a picture's rows, where the text has one, and the one that closes a picture laid out as lines of squares.
    newline: Vec<u16>,
    closing: Vec<u16>,
    out: usize,
    bytes: usize,
    /// The most patches of one go (`AT_ONCE`).
    pub at_once: usize,
    /// The most memory the rows of one go have taken so far (what `towers::room` plans).
    pub most: std::sync::atomic::AtomicUsize,
}

/// The names and values of a tower's tensors, made into its parts.
struct Load<'a> {
    gpu: &'a Gpu,
    roles: &'a VisionRoles,
    src: Tensors<'a>,
    bytes: std::cell::Cell<usize>,
}

impl Load<'_> {
    fn get(&self, layer: Option<usize>, role: &str, n: usize) -> Result<Vec<f32>> {
        let name = self.roles.tensor(layer, role)?;
        let (shape, v) = (self.src)(name, n).ok_or_else(|| Error(format!("the vision tower's {name} is not among the model's weights")))?;
        if v.len() != n || shape.iter().product::<usize>() != n {
            return err(format!("the vision tower's {name}: {shape:?}, where {n} values are wanted"));
        }
        Ok(v)
    }

    fn put<T: Copy>(&self, v: &[T]) -> Result<Buf> {
        self.bytes.set(self.bytes.get() + std::mem::size_of_val(v));
        self.gpu.upload(v)
    }

    fn made(&self, w: &[f32], rows: usize, bias: Option<&[f32]>) -> Result<Mat> {
        let bf16 = w.iter().all(|x| x.to_bits() & 0xffff == 0);
        let buf = match bf16 {
            true => self.put(&w.iter().map(|x| (x.to_bits() >> 16) as u16).collect::<Vec<u16>>())?,
            false => self.put(w)?,
        };
        Ok(Mat { w: buf, bf16, rows, cols: w.len() / rows.max(1), bias: bias.map(|b| self.put(b)).transpose()? })
    }

    fn mat(&self, layer: Option<usize>, role: &str, rows: usize, cols: usize, bias: bool) -> Result<Mat> {
        let b = if bias { Some(self.get(layer, &format!("{role}_bias"), rows)?) } else { None };
        self.made(&self.get(layer, role, rows * cols)?, rows, b.as_deref())
    }

    /// The matrices `n` of them stacked by rows in one tensor, `rows` rows each.
    fn stacked(&self, layer: Option<usize>, role: &str, n: usize, rows: usize, cols: usize, bias: bool) -> Result<Vec<Mat>> {
        let w = self.get(layer, role, n * rows * cols)?;
        let b = if bias { self.get(layer, &format!("{role}_bias"), n * rows)? } else { Vec::new() };
        (0..n).map(|i| self.made(&w[i * rows * cols..(i + 1) * rows * cols], rows, bias.then(|| &b[i * rows..(i + 1) * rows]))).collect()
    }

    fn norm(&self, layer: Option<usize>, role: &str, dim: usize, eps: f32, bias: bool) -> Result<Norm> {
        let b = if bias { Some(self.put(&self.get(layer, &format!("{role}_bias"), dim)?)?) } else { None };
        Ok(Norm { w: self.put(&self.get(layer, role, dim)?)?, bias: b, dim, eps })
    }

    fn row(&self, layer: Option<usize>, role: &str, n: usize) -> Result<Buf> {
        self.put(&self.get(layer, role, n)?)
    }

    /// The queries', keys' and values' products of `own` values from rows of `h`: three tensors, or one that holds them a third each.
    fn three(&self, l: usize, own: usize, h: usize, bias: bool) -> Result<[Mat; 3]> {
        let at = Some(l);
        let all = match self.roles.tensor(at, "qkv") {
            Ok(_) => self.stacked(at, "qkv", 3, own, h, bias)?,
            Err(_) => ["q", "k", "v"].iter().map(|r| self.mat(at, r, own, h, bias)).collect::<Result<_>>()?,
        };
        all.try_into().map_err(|_| Error("the vision tower's queries, keys and values are not three products".into()))
    }

    /// A layer of the plain vision transformer's shape: `biased` its LayerNorms' and products' biases (RMS norms where it has none), `own` values of all heads.
    fn plain(&self, l: usize, h: usize, own: usize, layer: &kinds::TowerLayer, biased: bool, m: Plain) -> Result<Layer> {
        let (at, Plain { heads, act, turn, windows, merges, scales }) = (Some(l), m);
        let wide = merges * h;
        let [q, k, v] = self.three(l, own, h, biased)?;
        let scale = |r: &str| scales.then(|| self.row(at, r, h)).transpose();
        Ok(Layer {
            norm_in: self.norm(at, "norm_in", h, layer.eps, biased)?,
            mix: Mix::Heads {
                a: Heads { q, k, v, o: self.mat(at, "o", h, own, biased)?, norms: None, look: Look { heads, kv: heads, hd: own / heads.max(1) } },
                turn,
                windows,
                quads: if merges > 1 { merges } else { 0 },
            },
            scale_in: scale("scale_in")?,
            norm_ffn: self.norm(at, "norm_ffn", wide, layer.eps, biased)?,
            ffn: Ffn::Mlp { up: self.mat(at, "up", layer.inter, wide, biased)?, act, down: self.mat(at, "down", h, layer.inter, biased)? },
            scale_ffn: scale("scale_ffn")?,
            merges,
        })
    }

    /// A layer of RMS norms, heads that are normed and turned, and a gated feed-forward.
    fn gated(&self, l: usize, h: usize, layer: &kinds::TowerLayer) -> Result<Layer> {
        let at = Some(l);
        let turned = |theta: f64, way: Way, pairs: bool| Some(Turn { theta, way, pairs });
        let heads = |heads: usize, kv: usize, bias: bool, normed: bool| -> Result<Heads> {
            let hd = h / heads.max(1);
            let [q, k, v] = match self.roles.tensor(at, "qkv") {
                Ok(_) => self.three(l, h, h, bias)?,
                Err(_) => [self.mat(at, "q", h, h, bias)?, self.mat(at, "k", kv * hd, h, bias)?, self.mat(at, "v", kv * hd, h, bias)?],
            };
            let norms = match normed {
                true => Some([self.norm(at, "q_norm", hd, layer.eps, false)?, self.norm(at, "k_norm", hd, layer.eps, false)?]),
                false => None,
            };
            Ok(Heads { q, k, v, o: self.mat(at, "o", h, h, bias)?, norms, look: Look { heads, kv, hd } })
        };
        let whole = |a: Heads, turn| Mix::Heads { a, turn, windows: 0, quads: 0 };
        let (mix, bias, limit) = match layer.mixer {
            TowerMixer::Attention { heads: n, kv_heads, theta } => (whole(heads(n, kv_heads, false, true)?, turned(theta, Way::RowCol, false)), false, None),
            TowerMixer::Clamped { heads: n, theta, limit } => (whole(heads(n, n, true, true)?, turned(theta, Way::RowCol, false)), true, Some(limit)),
            TowerMixer::Fused { heads: n, theta, .. } => (whole(heads(n, n, false, true)?, turned(theta, Way::RowCol, false)), false, None),
            TowerMixer::Axial { heads: n, theta, interleaved } => (whole(heads(n, n, false, false)?, turned(theta, Way::Pixtral, interleaved)), false, None),
            TowerMixer::GatedConv { kernel } => {
                let (inp, out) = (self.mat(at, "conv_in", 3 * h, h, false)?, self.mat(at, "conv_out", h, h, false)?);
                (Mix::Conv { inp, taps: self.row(at, "conv", h * kernel * kernel)?, kernel, out }, false, None)
            }
            other => return err(format!("a tower's layer of {other:?} with a gated feed-forward")),
        };
        let three = |tail: &str| -> Result<[Mat; 3]> {
            let of = |r: &str, rows: usize, cols: usize| self.mat(at, &format!("{r}{tail}"), rows, cols, bias);
            Ok([of("gate", layer.inter, h)?, of("up", layer.inter, h)?, of("down", h, layer.inter)?])
        };
        let ffn = match layer.mixer {
            TowerMixer::Fused { experts: Some(kind), .. } => Ffn::Experts {
                kind,
                router: self.mat(at, "router", kind.count, h, false)?,
                bias: self.get(at, "router_bias", kind.count)?,
                each: (0..kind.count).map(|e| three(&format!(".{e}"))).collect::<Result<_>>()?,
            },
            _ => Ffn::Gated { m: three("")?, limit },
        };
        let norm = |r: &str| self.norm(at, r, h, layer.eps, false);
        Ok(Layer { norm_in: norm("norm_in")?, mix, scale_in: None, norm_ffn: norm("norm_ffn")?, ffn, scale_ffn: None, merges: 1 })
    }

    fn layer(&self, l: usize, h: usize, layer: &kinds::TowerLayer) -> Result<Layer> {
        let of = |heads: usize, act: Act| Plain { heads, act, turn: None, windows: 0, merges: 1, scales: false };
        let turned = |theta: f64, way: Way, pairs: bool| (theta != 0.0).then_some(Turn { theta, way, pairs });
        match layer.mixer {
            TowerMixer::Plain { heads, act } => self.plain(l, h, h, layer, true, of(heads, act)),
            TowerMixer::WindowMerge { heads, window, act } => self.plain(l, h, h, layer, true, Plain { merges: window * window, ..of(heads, act) }),
            TowerMixer::Windowed { heads, act, theta, window } => {
                self.plain(l, h, h, layer, true, Plain { turn: turned(theta, Way::ColRow, false), windows: window, ..of(heads, act) })
            }
            TowerMixer::Scaled { heads, act, theta, first, .. } => {
                self.plain(l, h, h, layer, true, Plain { turn: turned(theta, Way::Scaled(first), true), scales: true, ..of(heads, act) })
            }
            TowerMixer::Slim { heads, width, act, theta } => {
                self.plain(l, h, width, layer, false, Plain { turn: turned(theta, Way::InTurn, true), ..of(heads, act) })
            }
            TowerMixer::Triaxial { heads, act, theta } => self.plain(l, h, h, layer, true, Plain { turn: turned(theta, Way::Thirds, false), ..of(heads, act) }),
            _ => self.gated(l, h, layer),
        }
    }

    fn embed(&self, t: &TowerDesc) -> Result<Embed> {
        let (h, dim) = (t.hidden, t.patches.dim());
        let biased = matches!(
            t.embed,
            PatchEmbed::BiasPositions { .. }
                | PatchEmbed::BiasBuckets { .. }
                | PatchEmbed::BiasTable { .. }
                | PatchEmbed::BiasSmooth { .. }
                | PatchEmbed::BiasRms { .. }
                | PatchEmbed::LinearBias
        );
        let table = |rows: usize, side: usize, how: Table| -> Result<Option<(Buf, usize, Table)>> { Ok(Some((self.row(None, "pos", rows * h)?, side, how))) };
        let ln = |eps: f32| self.norm(None, "embed_norm", h, eps, true);
        let rms = |eps: f32| self.norm(None, "embed_norm", h, eps, false);
        let mut before = Vec::new();
        let (table, norm) = match t.embed {
            PatchEmbed::LinearRms { eps } | PatchEmbed::BiasRms { eps } => (None, Some(rms(eps)?)),
            PatchEmbed::LinearNorm { eps } => (None, Some(ln(eps)?)),
            PatchEmbed::LinearBias => (None, None),
            PatchEmbed::BiasPositions { side } => (table(side * side, side, Table::Place)?, None),
            PatchEmbed::BiasBuckets { side } => (table(side * side, side, Table::Buckets)?, None),
            PatchEmbed::LinearTable { side, eps } => (table(side * side, side, Table::Crossed)?, Some(ln(eps)?)),
            PatchEmbed::BiasTable { side } => (table(1 + side * side, side, Table::Scaled)?, None),
            PatchEmbed::BiasSmooth { side } => (table(side * side, side, Table::Smooth)?, None),
            PatchEmbed::LinearCropTable { side, prefix } => {
                before = self.get(None, "prefix", prefix * h)?;
                (table(side * side, side, Table::Cut)?, None)
            }
            PatchEmbed::LinearEdgeTable { side, eps, class } => {
                if class {
                    before = self.get(None, "class", h)?.iter().zip(self.get(None, "class_pos", h)?).map(|(a, b)| a + b).collect();
                }
                (table(side * side, side, Table::Edge)?, eps.map(ln).transpose()?)
            }
            // (the layers' own stage on the rows of the tower before them, whose stage the product below is: `Stem`)
            PatchEmbed::Deep(s) => {
                let places = self.get(None, "class_pos", (s.table * s.table + 1) * h)?;
                before = self.get(None, "class", h)?.iter().zip(&places).map(|(a, b)| a + b).collect();
                return Ok(Embed { patch: self.mat(None, "patch", s.hidden, dim, true)?, table: None, before, norm: Some(ln(s.pre_eps)?) });
            }
        };
        Ok(Embed { patch: self.mat(None, "patch", h, dim, biased)?, table, before, norm })
    }

    /// The tower `s` before layers of `h` values.
    fn stem(&self, s: &kinds::DeepStem, h: usize) -> Result<Stem> {
        let (own, hd) = (s.hidden, s.hidden / s.heads.max(1));
        if s.layers == 0 || hd == 0 || hd > HEAD || s.window == 0 || s.window > SIDE {
            return err(format!(
                "a tower before the vision tower's layers of {s:?}, where the Metal backend's have heads of at most {HEAD} values and windows of {SIDE}"
            ));
        }
        let block = |i: usize| -> Result<Block> {
            let of = |r: &str| format!("stem.{i}.{r}");
            let span = 2 * if s.whole(i) { s.side } else { s.window } - 1;
            let three: [Mat; 3] = self.stacked(None, &of("qkv"), 3, own, own, true)?.try_into().map_err(|_| Error("three products of one".into()))?;
            let [q, k, v] = three;
            Ok(Block {
                norm_in: self.norm(None, &of("norm_in"), own, s.eps, true)?,
                a: Heads { q, k, v, o: self.mat(None, &of("o"), own, own, true)?, norms: None, look: Look { heads: s.heads, kv: s.heads, hd } },
                down: self.get(None, &of("rel_h"), span * hd)?,
                across: self.get(None, &of("rel_w"), span * hd)?,
                norm_ffn: self.norm(None, &of("norm_ffn"), own, s.eps, true)?,
                ffn: [self.mat(None, &of("up"), s.inter, own, true)?, self.mat(None, &of("down"), own, s.inter, true)?],
            })
        };
        Ok(Stem {
            s: *s,
            places: self.get(None, "pos", s.side * s.side * own)?,
            blocks: (0..s.layers).map(block).collect::<Result<_>>()?,
            neck: (self.mat(None, "neck", s.neck, own, false)?, self.norm(None, "neck_norm", s.neck, s.eps, true)?),
            mix: (self.mat(None, "neck_mix", s.neck, 9 * s.neck, false)?, self.norm(None, "neck_mix_norm", s.neck, s.eps, true)?),
            half: self.mat(None, "half", s.mid, 9 * s.neck, false)?,
            quarter: self.mat(None, "quarter", h, 9 * s.mid, false)?,
            table: self.get(None, "class_pos", (s.table * s.table + 1) * h)?.split_off(h),
        })
    }

    /// The steps of the main set, and the rows it is (the tower's own way into the text).
    fn steps(&self, t: &TowerDesc) -> Result<Vec<Do>> {
        let (h, blk) = (t.hidden, t.patches.merge * t.patches.merge);
        let mat = |r: &str, rows: usize, cols: usize, bias: bool| self.mat(None, r, rows, cols, bias).map(Do::Mat);
        let norm = |r: &str, dim: usize, eps: f32, bias: bool| self.norm(None, r, dim, eps, bias).map(Do::Norm);
        let block = |woven: bool| Do::Block { each: blk, woven };
        Ok(match &t.projector {
            TowerOut::Mlp(p) => {
                let mut s = Vec::new();
                if p.merging {
                    s.extend([norm("proj_norm", h, p.norm_eps, false)?, block(true), mat("proj_merge", h, h * blk, false)?]);
                } else {
                    match (p.post_norm, p.post_rms) {
                        (Some(eps), _) if !p.bare => s.push(norm("post_norm", h, eps, true)?),
                        (_, Some(eps)) => s.push(norm("post_norm", h, eps, false)?),
                        _ => {}
                    }
                    if !p.bare {
                        s.push(norm("proj_norm", h, p.norm_eps, true)?);
                    }
                    s.push(block(false));
                    if let Some(eps) = p.merged_norm {
                        s.push(norm("proj_merged_norm", h * blk, eps, true)?);
                    }
                }
                let from = if p.merging { h } else { h * blk };
                s.extend([mat("proj_up", p.hidden, from, p.bias)?, Do::Act(p.act), mat("proj_down", p.out, p.hidden, p.bias)?]);
                if let Some(eps) = p.out_rms {
                    s.push(norm("out_norm", p.out, eps, false)?);
                }
                s
            }
            TowerOut::Adapter(a) => vec![
                norm("proj_norm", h, a.norm_eps, true)?,
                block(true),
                mat("proj_up", a.hidden, h * blk, false)?,
                Do::Act(a.act),
                mat("proj_mid", a.hidden, a.hidden, false)?,
                Do::Act(a.act),
                mat("proj_down", a.out, a.hidden, false)?,
            ],
            TowerOut::Merger(g) => vec![
                norm("proj_norm", h, g.norm_eps, false)?,
                block(true),
                mat("proj_up", g.hidden, h * blk, true)?,
                Do::Act(g.act),
                mat("proj_down", g.out, g.hidden, true)?,
            ],
            TowerOut::Shuffle(g) => {
                let mut s = Vec::new();
                if let Some(eps) = g.norm_eps {
                    s.push(norm("proj_norm", h, eps, true)?);
                }
                s.extend([block(false), norm("proj_merged_norm", h * blk, g.rms_eps, false)?]);
                s.extend([mat("proj_up", g.hidden, h * blk, false)?, Do::Act(g.act), mat("proj_down", g.out, g.hidden, false)?]);
                s
            }
            TowerOut::Downsample(g) => vec![
                norm("proj_norm", h, g.rms_eps, false)?,
                block(true),
                mat("proj_merge", g.out, h * blk, true)?,
                mat("proj_up", g.out, g.out, false)?,
                norm("proj_merged_norm", g.out, g.ln_eps, true)?,
                Do::Act(Act::Gelu),
                Do::Gated { m: [self.mat(None, "proj_gate", g.inter, g.out, false)?, self.mat(None, "proj_mid", g.inter, g.out, false)?], limit: g.limit },
                mat("proj_down", g.out, g.inter, false)?,
            ],
            TowerOut::Convs(c) => vec![
                Do::Nine { first: true },
                mat("conv1", c.mid, 9 * h, true)?,
                Do::Nine { first: false },
                mat("conv2", c.wide, 9 * c.mid, true)?,
                mat("proj_down", c.out, c.wide, false)?,
            ],
            TowerOut::Twofold(g) => vec![
                mat("each_up", g.hidden, h, true)?,
                Do::Act(g.act),
                mat("each_down", g.out, g.hidden, true)?,
                block(false),
                mat("proj_up", g.hidden, g.out * blk, true)?,
                Do::Act(g.act),
                mat("proj_down", g.out, g.hidden, true)?,
            ],
            TowerOut::Beside(b) => vec![Do::Beside, mat("proj_down", b.out, 2 * h, true)?],
            TowerOut::Windows(_) | TowerOut::Routes(_) => return err("a way into the text of several sets of rows, asked for as one"),
        })
    }

    /// The window Q-Former projector `k`.
    fn queries(&self, w: &kinds::Windows, k: usize, h: usize, side: usize) -> Result<Do> {
        let r = |n: &str| format!("p{k}.{n}");
        let mat = |n: &str, rows: usize, cols: usize| self.mat(None, &r(n), rows, cols, true);
        let norm = |n: &str, eps: f32| self.norm(None, &r(n), h, eps, true);
        let att = |p: &str| -> Result<(Heads, Norm)> {
            let of = |x: &str| mat(&format!("{p}_{x}"), h, h);
            let look = Look { heads: w.heads, kv: w.heads, hd: h / w.heads.max(1) };
            Ok((Heads { q: of("q")?, k: of("k")?, v: of("v")?, o: of("o")?, norms: None, look }, norm(&format!("{p}_norm"), w.eps)?))
        };
        Ok(Do::Queries(Box::new(Queries {
            side,
            window: w.window,
            per: w.queries,
            pick: w.taps[k].pick,
            norm: norm("norm", w.norm_eps)?,
            places: self.row(None, &r("places"), w.window * w.window * h)?,
            query: self.row(None, &r("query"), w.queries * w.queries * h)?,
            q_norm: norm("q_norm", w.eps)?,
            own: att("self")?,
            cross: att("cross")?,
            up: mat("up", w.inter, h)?,
            act: w.act,
            down: mat("down", h, w.inter)?,
            ffn_norm: norm("ffn_norm", w.eps)?,
            out: mat("out", w.out, h)?,
        })))
    }

    /// The sets of a page of tiles by the route `name`, whose blocks are `block` patches a side.
    fn route(&self, g: &kinds::Routes, name: &str, block: usize, h: usize, side: usize, last: usize) -> Result<Vec<Set>> {
        let wide = h * block * block;
        let norm = |r: &str, dim: usize, eps: f32| self.norm(None, r, dim, eps, true).map(Do::Norm);
        let cells = || Do::Cells { side, block };
        let main = vec![
            norm("proj_norm", h, g.norm_eps)?,
            norm("route_in", h, g.eps)?,
            cells(),
            Do::Mat(self.mat(None, &format!("{name}.up"), g.out, wide, false)?),
            // (the places of a tile)
            Do::Places(self.put(&kinds::sincos_rows(side / block, g.out))?, (side / block).pow(2)),
            norm("route_mid", g.out, g.eps)?,
            Do::Act(Act::Gelu),
            Do::Mat(self.mat(None, "route_down", g.out, g.out, false)?),
            norm("route_out", g.out, g.eps)?,
            Do::Times(g.scale),
        ];
        let mut sets = vec![Set { after: last, steps: main }];
        for (k, tap) in g.taps.iter().enumerate() {
            let r = |n: &str| format!("{name}.{k}.{n}");
            let steps = vec![
                cells(),
                norm(&r("norm"), wide, g.eps)?,
                Do::Mat(self.mat(None, &r("up"), g.out, wide, true)?),
                Do::Act(Act::Gelu),
                Do::Mat(self.mat(None, &r("down"), g.out, g.out, true)?),
            ];
            sets.push(Set { after: tap.after, steps });
        }
        Ok(sets)
    }
}

/// What a layer of the plain vision transformer's shape says beside its sizes (`Load::plain`).
struct Plain {
    heads: usize,
    act: Act,
    turn: Option<Turn>,
    windows: usize,
    merges: usize,
    scales: bool,
}

impl Tower {
    /// The tower of stages `t` on the GPU, its tensors named by `roles` and read by `src`.
    pub fn of_stages(gpu: &Gpu, t: &TowerDesc, roles: &VisionRoles, src: Tensors) -> Result<Tower> {
        let load = Load { gpu, roles, src, bytes: Default::default() };
        let stem = match (&t.embed, &t.projector) {
            (PatchEmbed::Deep(s), TowerOut::Beside(_)) => Some(Box::new(load.stem(s, t.hidden)?)),
            (PatchEmbed::Deep(_), _) | (_, TowerOut::Beside(_)) => return err("a tower before the vision tower's layers whose rows do not go beside theirs"),
            _ => None,
        };
        let embed = load.embed(t)?;
        let layers = t.layers.iter().enumerate().map(|(l, x)| load.layer(l, t.hidden, x)).collect::<Result<Vec<_>>>()?;
        let last = layers.len();
        let square = match t.embed {
            PatchEmbed::BiasPositions { side } => side,
            _ => 0,
        };
        let (sets, fine) = match &t.projector {
            TowerOut::Windows(w) => {
                let of = |(k, tap): (usize, &kinds::Tap)| Ok(Set { after: tap.after, steps: vec![load.queries(w, k, t.hidden, square)?] });
                (w.taps.iter().enumerate().map(of).collect::<Result<_>>()?, None)
            }
            TowerOut::Routes(g) => {
                let get = |r: &str, n: usize| load.get(None, r, n);
                let fine = match g.fine {
                    Some(b) => Some(Fine {
                        sets: load.route(g, "fine", b, t.hidden, square, last)?,
                        router: match g.router {
                            Some(k) => Some((
                                rt::RouterWeights::load(k, g.eps, t.hidden, &get)?,
                                vec![Do::Norm(load.norm(None, "proj_norm", t.hidden, g.norm_eps, true)?)],
                            )),
                            None => None,
                        },
                    }),
                    None => None,
                };
                (load.route(g, "coarse", g.block, t.hidden, square, last)?, fine)
            }
            _ => (vec![Set { after: last, steps: load.steps(t)? }], None),
        };
        let newline = match &t.projector {
            TowerOut::Windows(_) | TowerOut::Merger(_) => load.get(None, "newline", t.projector.out())?.into_iter().map(half).collect(),
            _ if t.views.is_some() => load.get(None, "newline", t.projector.out())?.into_iter().map(half).collect(),
            _ => Vec::new(),
        };
        let closing = match t.views {
            Some(_) => load.get(None, "closing", t.projector.out())?.into_iter().map(half).collect(),
            None => Vec::new(),
        };
        let bytes = load.bytes.get();
        let tower = Tower {
            hidden: t.hidden,
            dim: t.patches.dim(),
            merge: t.patches.merge,
            stem,
            embed,
            layers,
            sets,
            fine,
            newline,
            closing,
            out: t.projector.out(),
            bytes,
            at_once: AT_ONCE,
            most: Default::default(),
        };
        tower.fits()?;
        Ok(tower)
    }

    /// The Qwen-VL vision transformer `v` on the GPU.
    pub fn of_vit(gpu: &Gpu, v: &VisionDesc, roles: &VisionRoles, src: Tensors) -> Result<Tower> {
        let load = Load { gpu, roles, src, bytes: Default::default() };
        let (h, wide) = (v.hidden, v.hidden * v.merge * v.merge);
        let layer = |l: usize| -> Result<Layer> {
            let at = Some(l);
            let [q, k, w] = load.three(l, h, h, true)?;
            Ok(Layer {
                norm_in: load.norm(at, "norm1", h, v.eps, true)?,
                mix: Mix::Heads {
                    a: Heads { q, k, v: w, o: load.mat(at, "o", h, h, true)?, norms: None, look: Look { heads: v.heads, kv: v.heads, hd: v.head_dim() } },
                    turn: Some(Turn { theta: v.theta, way: Way::RowCol, pairs: false }),
                    windows: 0,
                    quads: 0,
                },
                scale_in: None,
                norm_ffn: load.norm(at, "norm2", h, v.eps, true)?,
                ffn: Ffn::Mlp { up: load.mat(at, "up", v.inter, h, true)?, act: v.act, down: load.mat(at, "down", h, v.inter, true)? },
                scale_ffn: None,
                merges: 1,
            })
        };
        let layers = (0..v.blocks).map(layer).collect::<Result<Vec<_>>>()?;
        let block = || Do::Block { each: v.merge * v.merge, woven: false };
        let main = vec![
            Do::Norm(load.norm(None, "merge_norm", h, v.eps, true)?),
            block(),
            Do::Mat(load.mat(None, "merge_up", v.mid, wide, true)?),
            Do::Act(Act::Gelu),
            Do::Mat(load.mat(None, "merge_down", v.out, v.mid, true)?),
        ];
        let mut sets = vec![Set { after: v.blocks, steps: main }];
        for (k, &l) in v.deep.iter().enumerate() {
            let r = |n: &str| format!("deep{k}_{n}");
            let steps = vec![
                block(),
                Do::Norm(load.norm(None, &r("norm"), wide, v.eps, true)?),
                Do::Mat(load.mat(None, &r("up"), wide, wide, true)?),
                Do::Act(Act::Gelu),
                Do::Mat(load.mat(None, &r("down"), v.out, wide, true)?),
            ];
            sets.push(Set { after: l + 1, steps });
        }
        let embed = Embed {
            patch: load.mat(None, "patch", h, v.patch_dim(), true)?,
            table: Some((load.row(None, "pos", v.table * v.table * h)?, v.table, Table::Corners)),
            before: Vec::new(),
            norm: None,
        };
        let bytes = load.bytes.get();
        let tower = Tower {
            hidden: h,
            dim: v.patch_dim(),
            merge: v.merge,
            stem: None,
            embed,
            layers,
            sets,
            fine: None,
            newline: Vec::new(),
            closing: Vec::new(),
            out: v.out,
            bytes,
            at_once: AT_ONCE,
            most: Default::default(),
        };
        tower.fits()?;
        Ok(tower)
    }

    /// The sets of rows a picture gives, one after another.
    pub fn sets(&self) -> usize {
        self.sets.len()
    }

    /// The bytes its weights take on the GPU.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Every head of a size the attention takes, every layer's rows of a picture that a prefix goes before attended whole.
    fn fits(&self) -> Result<()> {
        for (l, x) in self.layers.iter().enumerate() {
            if let Mix::Heads { a, windows, quads, .. } = &x.mix {
                let Look { heads, kv, hd } = a.look;
                if heads == 0 || kv == 0 || heads % kv != 0 || hd == 0 || hd > HEAD {
                    return err(format!(
                        "its vision tower's layer {l} has {heads} heads of {hd} values over {kv}, where the Metal backend's have at most {HEAD}"
                    ));
                }
                if !self.embed.before.is_empty() && (*windows != 0 || *quads != 0) {
                    return err(format!("its vision tower's layer {l} has windows and rows before the picture's: not the Metal backend's"));
                }
            }
        }
        Ok(())
    }
}

/// The bf16 nearest `x`, as its bits.
fn half(x: f32) -> u16 {
    (rt::bf16_value(x).to_bits() >> 16) as u16
}

/// Rows of the GPU's while a picture is read: `n` rows of `w` values. A buffer goes to other rows once nothing holds it.
#[derive(Clone)]
struct Rows {
    buf: Arc<Buf>,
    n: usize,
    w: usize,
}

/// The squares or the whole of a picture whose rows are read together: each one's patches, rows and columns, and their order in it.
struct Cut {
    parts: Vec<(usize, usize)>,
    /// The order of `vision::slice_places` for a token's so many patches a side; else a block of `merge` after a block.
    cell: Option<usize>,
    merge: usize,
}

impl Cut {
    fn patches(&self) -> usize {
        self.parts.iter().map(|p| p.0 * p.1).sum()
    }

    fn places(&self, (gh, gw): (usize, usize)) -> Vec<(usize, usize)> {
        match self.cell {
            Some(c) => crate::vision::slice_places(gh, gw, c),
            None => rt::places(gh, gw, self.merge),
        }
    }
}

/// A picture on its way through the tower.
struct Run<'g> {
    gpu: &'g Gpu,
    pass: Option<Pass<'g>>,
    made: Vec<Arc<Buf>>,
    flying: Vec<Flying>,
}

impl<'g> Run<'g> {
    fn p(&mut self) -> Result<&mut Pass<'g>> {
        if self.pass.is_none() {
            self.pass = Some(self.gpu.pass()?);
        }
        self.pass.as_mut().ok_or_else(|| Error("Metal: no pass".into()))
    }

    /// What was asked for so far is given to the GPU, which begins it while the rest is written down.
    fn go(&mut self) {
        if let Some(p) = self.pass.take() {
            self.flying.push(p.commit());
        }
    }

    /// Everything asked for is done, its rows there to be read.
    fn done(&mut self) -> Result<()> {
        self.go();
        self.flying.drain(..).try_for_each(|f| f.wait(DEADLINE))
    }

    /// Room for `n` rows of `w` values: a buffer nothing holds any more, or a new one. The passes run in the order they are written down, so a buffer's next rows
    /// are written after its last ones were read.
    fn room(&mut self, n: usize, w: usize) -> Result<Rows> {
        let bytes = n.checked_mul(w).and_then(|x| x.checked_mul(4)).ok_or_else(|| Error(format!("a picture's {n} rows of {w} values")))?;
        let free = self.made.iter().filter(|b| Arc::strong_count(b) == 1 && b.bytes() >= bytes && b.bytes() <= 4 * bytes.max(1 << 16));
        let buf = match free.min_by_key(|b| b.bytes()) {
            Some(b) => b.clone(),
            None => {
                let b = Arc::new(self.gpu.buffer(bytes)?);
                self.made.push(b.clone());
                b
            }
        };
        Ok(Rows { buf, n, w })
    }

    /// Rows the host has.
    fn given(&mut self, v: &[f32], w: usize) -> Result<Rows> {
        Ok(Rows { buf: Arc::new(self.gpu.upload(v)?), n: v.len() / w.max(1), w })
    }

    fn read(&mut self, x: &Rows) -> Result<Vec<f32>> {
        self.done()?;
        Ok(x.buf.read::<f32>()[..x.n * x.w].to_vec())
    }

    fn mat(&mut self, x: &Rows, m: &Mat) -> Result<Rows> {
        if x.w != m.cols {
            return err(format!("a tower's product of {} columns over rows of {}", m.cols, x.w));
        }
        let y = self.room(x.n, m.rows)?;
        let p = self.p()?;
        p.matmul(&x.buf, &m.w, m.bf16, &y.buf, m.rows, m.cols, x.n)?;
        if let Some(b) = &m.bias {
            p.map(b, Some(&y.buf), &y.buf, x.n * m.rows, &Map::plain(With::Plus, 1, m.rows))?;
        }
        Ok(y)
    }

    fn norm(&mut self, x: &Rows, n: &Norm) -> Result<Rows> {
        if n.dim == 0 || x.w % n.dim != 0 {
            return err(format!("a tower's norm of {} values over rows of {}", n.dim, x.w));
        }
        let y = self.room(x.n, x.w)?;
        let shape = NormShape { dim: n.dim, kind: if n.bias.is_some() { 2 } else { 0 }, mode: 1, many: x.w / n.dim, stride: x.w, cycle: 1, eps: n.eps };
        self.p()?.norm(&x.buf, 0, Some(&n.w), n.bias.as_ref(), &y.buf, 0, x.n, &shape)?;
        Ok(y)
    }

    /// x's values through `a`, in their place.
    fn act(&mut self, x: Rows, a: Act) -> Result<Rows> {
        let n = x.n * x.w;
        self.p()?.map(&x.buf, None, &x.buf, n, &Map::alone(Through::of(a, None)?, n, 1.0))?;
        Ok(x)
    }

    fn gated(&mut self, x: &Rows, gate: &Mat, up: &Mat, limit: Option<f32>) -> Result<Rows> {
        let (g, u) = (self.mat(x, gate)?, self.mat(x, up)?);
        let n = g.n * g.w;
        self.p()?.map(&g.buf, Some(&u.buf), &g.buf, n, &Map::gated(Act::Silu, limit.map(Clamp::Gate), n)?)?;
        Ok(g)
    }

    /// o times a number a channel where there is one, plus x: x stays as it is.
    fn plus(&mut self, x: &Rows, o: Rows, scale: Option<&Buf>) -> Result<Rows> {
        if (x.n, x.w) != (o.n, o.w) {
            return err(format!("a tower's {} rows of {} added to {} of {}", o.n, o.w, x.n, x.w));
        }
        let n = o.n * o.w;
        let p = self.p()?;
        if let Some(s) = scale {
            p.map(s, Some(&o.buf), &o.buf, n, &Map::plain(With::Times, 1, o.w))?;
        }
        p.add_scaled(&o.buf, &x.buf, n, 1.0)?;
        Ok(o)
    }

    /// The rows of x that `idx` names, `each` of them made one.
    fn pick(&mut self, x: &Rows, idx: &[u32], each: usize, woven: bool) -> Result<Rows> {
        let list = self.gpu.upload(idx)?;
        let y = self.room(idx.len() / each.max(1), x.w * each)?;
        self.p()?.rows(&x.buf, &list, &y.buf, y.n, Beside { wide: x.w, each, woven })?;
        Ok(y)
    }

    /// `each` rows of the table t a row, by their weights: a new set of rows, or added to `onto`.
    fn taps(&mut self, t: &Buf, w: usize, idx: &[u32], by: &[f32], each: usize, onto: Option<Rows>) -> Result<Rows> {
        let (list, weights) = (self.gpu.upload(idx)?, self.gpu.upload(by)?);
        let (plus, n) = (onto.is_some(), idx.len() / each.max(1));
        let y = match onto {
            Some(y) if y.n == n && y.w == w => y,
            Some(y) => return err(format!("a table's {n} rows of {w} added to {} of {}", y.n, y.w)),
            None => self.room(n, w)?,
        };
        self.p()?.taps(t, &list, &weights, &y.buf, n, w, each, plus)?;
        Ok(y)
    }

    /// The attention `a` of the rows x over the rows `kv`: `turned` the angles of both (cosines, sines, how many, whether in pairs), `span` each row of x its
    /// stretch of keys, in the order `order` puts the rows of `kv` (None: as they are); `apart`: what a key's distance adds, for stretches that are squares.
    #[allow(clippy::too_many_arguments)]
    fn attend(&mut self, a: &Heads, x: &Rows, kv: &Rows, turned: Option<&Turned>, span: &[u32], order: Option<&[u32]>, apart: Option<Apart>) -> Result<Rows> {
        let Look { heads, kv: kh, hd } = a.look;
        let mut q = self.mat(x, &a.q)?;
        let (mut k, mut v) = (self.mat(kv, &a.k)?, self.mat(kv, &a.v)?);
        if let Some([qn, kn]) = &a.norms {
            (q, k) = (self.norm(&q, qn)?, self.norm(&k, kn)?);
        }
        if let Some(t) = turned {
            let p = self.p()?;
            p.turn(&q.buf, &t.cos, &t.sin, q.n, heads, hd, t.half, t.pairs)?;
            p.turn(&k.buf, &t.cos, &t.sin, k.n, kh, hd, t.half, t.pairs)?;
        }
        if let Some(order) = order {
            (k, v) = (self.pick(&k, order, 1, false)?, self.pick(&v, order, 1, false)?);
        }
        let spans = self.gpu.upload(span)?;
        let y = self.room(x.n, heads * hd)?;
        self.p()?.look(&q.buf, &k.buf, &v.buf, &spans, &y.buf, x.n, kv.n, a.look, apart)?;
        self.mat(&y, &a.o)
    }
}

/// The angles of each row's rotary on the GPU.
struct Turned {
    cos: Buf,
    sin: Buf,
    half: usize,
    pairs: bool,
}

impl Turn {
    /// The cosines and sines of the rows at `places` (None: a row before the picture's, which nothing turns) for heads of `hd` values.
    fn angles(&self, gpu: &Gpu, places: &[Option<(usize, usize)>], hd: usize) -> Result<Turned> {
        let (theta, q4, f) = (self.theta as f32, hd / 4, hd / 6);
        let half = if self.way == Way::Thirds { 3 * f } else { hd / 2 };
        if half == 0 || (self.way != Way::Thirds && hd % 4 != 0) {
            return err(format!("a tower's rotary of heads of {hd} values"));
        }
        let quarter: Vec<f32> = (0..q4).map(|j| 1.0 / theta.lpowf((2 * j) as f32 / (hd / 2) as f32)).collect();
        let third: Vec<f32> = (0..f).map(|j| 1.0 / theta.lpowf((2 * j) as f32 / (2 * f) as f32)).collect();
        let pixtral = if self.way == Way::Pixtral { rt::axial_freqs(hd, self.theta) } else { Vec::new() };
        let angle = |(row, col): (usize, usize), j: usize| -> f32 {
            let two = |a: usize, b: usize| if j < q4 { a as f32 * quarter[j] } else { b as f32 * quarter[j - q4] };
            match self.way {
                Way::RowCol => two(row, col),
                Way::Pixtral => (if j < q4 { row } else { col }) as f32 * pixtral[j],
                Way::ColRow => two(col + 1, row + 1),
                Way::Scaled(first) => two(col + first, row + first),
                Way::InTurn => [col, row][j % 2] as f32 * quarter[j / 2],
                Way::Thirds => [0, row, col][j / f] as f32 * third[j % f],
            }
        };
        let (mut cos, mut sin) = (Vec::with_capacity(places.len() * half), Vec::with_capacity(places.len() * half));
        for at in places {
            for j in 0..half {
                let a = at.map_or(0.0, |at| angle(at, j));
                cos.push(a.lcos());
                sin.push(a.lsin());
            }
        }
        Ok(Turned { cos: gpu.upload(&cos)?, sin: gpu.upload(&sin)?, half, pairs: self.pairs })
    }
}

/// What a check looks at on the way: a stage (0 the patch stage, l + 1 layer l, and after the layers each set of rows, a route's after a route's) and its rows.
pub type Seen<'a> = Option<&'a mut dyn FnMut(usize, Vec<f32>)>;

impl Tower {
    /// The rows of the picture `img` for the text, bf16 [sets, its tokens, the text's width]: the main set, then those added before the text's later layers.
    pub fn run(&self, gpu: &Gpu, img: &Image) -> Result<Vec<u16>> {
        self.run_seen(gpu, img, None)
    }

    /// `run` with `seen` shown the patches' rows of each stage (a picture read in several goes: each go's).
    pub fn run_seen(&self, gpu: &Gpu, img: &Image, mut seen: Seen) -> Result<Vec<u16>> {
        let dim = self.dim;
        let n = match (&img.slices, &img.tiles, &img.page) {
            (Some(g), ..) => g.crops.iter().map(|c| c.0 * c.1).sum(),
            _ => img.gh * img.gw,
        };
        if n == 0 || img.patches.len() != n * dim || img.clip.is_some() {
            return err(format!("a picture of {n} patches with {} values, where the tower reads patches of {dim}", img.patches.len()));
        }
        // (the squares it is read as, each knowing nothing of another, or the whole of it)
        let square = match &self.embed.table {
            Some((_, side, Table::Place)) => Some(*side),
            _ => None,
        };
        let (parts, cell): (Vec<(usize, usize)>, Option<usize>) = match (&img.slices, square) {
            (Some(g), _) => (g.crops.clone(), matches!(&self.embed.table, Some((_, _, Table::Buckets))).then_some(g.cell)),
            (None, Some(side)) if n % (side * side) == 0 => (vec![(side, side); n / (side * side)], None),
            (None, Some(side)) => return err(format!("a picture of {n} patches, where the tower reads squares of {side} x {side}")),
            (None, None) => (vec![(img.gh, img.gw)], None),
        };
        if self.stem.is_some() && (img.slices.is_none() || parts.iter().any(|p| p.0 != p.1 || p.0 % kinds::DeepStem::CELL != 0)) {
            return err(format!("a picture of {parts:?} patches, where the tower reads squares of blocks of {0} x {0}", kinds::DeepStem::CELL));
        }
        let at_once = if self.stem.is_some() { 1 } else { self.at_once };
        let merge = if square.is_some() { 1 } else { self.merge };
        if let Some(p) = parts.iter().find(|p| p.0 == 0 || p.1 == 0 || p.0 % cell.unwrap_or(merge) != 0 || p.1 % cell.unwrap_or(merge) != 0) {
            return err(format!("{} x {} patches, where the tower reads whole blocks of {}", p.0, p.1, cell.unwrap_or(merge)));
        }
        // (which of a page's routes: the fine one, the coarse one, or both until the router has read every tile)
        let (open, fine) = match &img.page {
            Some(p) if p.open() && self.fine.as_ref().is_some_and(|f| f.router.is_some()) => (true, true),
            Some(p) => (false, p.is_fine()),
            None => (false, false),
        };
        let other = self.fine.as_ref().map(|f| &f.sets).filter(|_| fine);
        if fine && other.is_none() {
            return err("a page to be read finely by a tower with no fine route");
        }
        let routes: Vec<&Vec<Set>> = match (open, other) {
            (true, Some(f)) => vec![&self.sets, f],
            (false, Some(f)) => vec![f],
            _ => vec![&self.sets],
        };
        let mut out: Vec<Vec<Vec<f32>>> = routes.iter().map(|r| vec![Vec::new(); r.len()]).collect();
        let mut pools: Vec<Vec<f32>> = Vec::new();
        let (mut from, mut at) = (0, 0);
        while from < parts.len() {
            let (mut to, mut n) = (from, 0);
            while to < parts.len() && (to == from || n + parts[to].0 * parts[to].1 <= at_once) {
                n += parts[to].0 * parts[to].1;
                to += 1;
            }
            let cut = Cut { parts: parts[from..to].to_vec(), cell, merge };
            let values: Vec<f32> = img.patches[at * dim..(at + n) * dim].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            let mut run = Run { gpu, pass: None, made: Vec::new(), flying: Vec::new() };
            let router = self.fine.as_ref().filter(|_| open).and_then(|f| f.router.as_ref());
            self.go(&mut run, &cut, &values, &routes, &mut out, router.map(|r| (r, &mut pools)), &mut seen)?;
            self.most.fetch_max(run.made.iter().map(|b| b.bytes()).sum(), std::sync::atomic::Ordering::Relaxed);
            (from, at) = (to, at + n);
        }
        let which = match (open, self.fine.as_ref().and_then(|f| f.router.as_ref()), &img.page) {
            (true, Some((r, _)), Some(page)) => page.decide(r.fine(r.score(&pools, Rounding::F32)))? as usize,
            _ => 0,
        };
        let sets = out.swap_remove(which);
        let mut rows = Vec::new();
        for s in sets {
            let s: Vec<u16> = s.into_iter().map(half).collect();
            if let Some(g) = img.slices.as_ref().filter(|_| !self.closing.is_empty()) {
                rows.extend(g.lay(&s, &self.newline, &self.closing)?);
                continue;
            }
            match &img.tiles {
                Some(g) => rows.extend(g.pack(&s, self.out, &self.newline)?),
                None if !self.newline.is_empty() => rows.extend(rt::with_newlines(&s, &self.newline, img.gw / self.merge)),
                None => rows.extend(s),
            }
        }
        if rows.len() != self.sets() * img.tokens() * self.out {
            return err(format!(
                "the vision tower made {} rows for a picture of {} tokens in {} sets",
                rows.len() / self.out.max(1),
                img.tokens(),
                self.sets()
            ));
        }
        Ok(rows)
    }

    /// One go: the patches of `cut` through the stages, each route's sets put after what `out` holds of them.
    #[allow(clippy::type_complexity)]
    fn go(
        &self,
        run: &mut Run,
        cut: &Cut,
        patches: &[f32],
        routes: &[&Vec<Set>],
        out: &mut [Vec<Vec<f32>>],
        mut router: Option<(&(rt::RouterWeights, Vec<Do>), &mut Vec<Vec<f32>>)>,
        seen: &mut Seen,
    ) -> Result<()> {
        let mut parts = cut.parts.clone();
        let first = match &self.stem {
            Some(s) => {
                let first = s.run(run, &self.embed.patch, patches, parts[0].0, seen)?;
                parts.iter_mut().for_each(|p| *p = (p.0 / kinds::DeepStem::CELL, p.1 / kinds::DeepStem::CELL));
                Some(first)
            }
            None => None,
        };
        let mut x = self.embedded(run, cut, patches, first.as_ref())?;
        let before = self.embed.before.len() / self.hidden;
        let mut ready: Vec<(usize, usize, Rows)> = Vec::new();
        for l in 0..=self.layers.len() {
            if let Some(f) = seen.as_mut() {
                f(l, run.read(&x)?);
            }
            for (r, sets) in routes.iter().enumerate() {
                for (k, set) in sets.iter().enumerate().filter(|(_, s)| s.after == l) {
                    ready.push((r, k, self.set(run, &set.steps, (&x, first.as_ref()), before, &parts, cut.merge)?));
                }
            }
            if let (Some((w, pools)), true) = (router.as_mut(), l == self.layers.len()) {
                let last = self.set(run, &w.1, (&x, None), before, &parts, cut.merge)?;
                let (rows, mut from) = (run.read(&last)?, 0);
                for (gh, gw) in &parts {
                    let n = gh * gw * self.hidden;
                    pools.push(w.0.pool(&rows[from..from + n], Rounding::F32));
                    from += n;
                }
            }
            let Some(layer) = self.layers.get(l) else { break };
            x = self.layer(run, layer, &x, before, cut, &mut parts)?;
            run.go();
        }
        run.done()?;
        for (r, k, rows) in ready {
            let of = &rows.buf.read::<f32>()[..rows.n * rows.w];
            if let Some(f) = seen.as_mut() {
                f(self.layers.len() + 1 + r * self.sets.len() + k, of.to_vec());
            }
            out[r][k].extend_from_slice(of);
        }
        Ok(())
    }

    /// The patch stage; `first`: on the rows of the tower before the layers, in the pixels' place.
    fn embedded(&self, run: &mut Run, cut: &Cut, patches: &[f32], first: Option<&Rows>) -> Result<Rows> {
        let e = &self.embed;
        let mut x = match (first, &self.stem) {
            (Some(first), Some(s)) => {
                let side = (first.n as f64).sqrt() as usize;
                let places = run.given(&rt::square_table(&s.table, s.s.table, side, self.hidden), self.hidden)?;
                run.plus(first, places, None)?
            }
            _ => {
                let from = run.given(patches, self.dim)?;
                run.mat(&from, &e.patch)?
            }
        };
        if let Some((t, side, how)) = &e.table {
            let side = *side;
            let mut taps: Vec<Vec<(usize, f32)>> = Vec::with_capacity(x.n);
            for &(gh, gw) in &cut.parts {
                if *how == Table::Corners {
                    taps.extend(crate::runtime::reference::vision::grid(gh, gw, cut.merge, side).1);
                    continue;
                }
                taps.extend(cut.places((gh, gw)).into_iter().map(|(r, c)| match how {
                    Table::Place => vec![(r * side + c, 1.0)],
                    Table::Buckets => vec![(kinds::bucket(r, gh, side) * side + kinds::bucket(c, gw, side), 1.0)],
                    Table::Crossed => kinds::table_taps(r, c, gh, gw, side).to_vec(),
                    Table::Scaled => kinds::scaled_taps(r, c, gh, gw, side).to_vec(),
                    Table::Cut => kinds::crop_taps(r, c, gh, gw, side).to_vec(),
                    Table::Edge => kinds::edge_taps(r, c, gh, gw, side).to_vec(),
                    Table::Smooth | Table::Corners => kinds::smooth_taps(r, c, gh, gw, side),
                }));
            }
            let each = taps.iter().map(Vec::len).max().unwrap_or(1).max(1);
            let at = |k: usize| {
                taps.iter().flat_map(move |t| (0..each).map(move |i| t.get(i).copied().unwrap_or((t[0].0, 0.0)))).map(move |p| (p.0 as u32, p.1)).skip(k)
            };
            let (idx, by): (Vec<u32>, Vec<f32>) = at(0).unzip();
            x = run.taps(t, self.hidden, &idx, &by, each, Some(x))?;
        }
        if !e.before.is_empty() {
            let first = run.given(&e.before, self.hidden)?;
            let all = run.room(first.n + x.n, self.hidden)?;
            let (a, b) = (first.n * first.w, x.n * x.w);
            let p = run.p()?;
            p.part(&first.buf, (a, 0), &all.buf, (a + b, 0), 1, a, false)?;
            p.part(&x.buf, (b, 0), &all.buf, (a + b, a), 1, b, false)?;
            x = all;
        }
        match &e.norm {
            Some(n) => run.norm(&x, n),
            None => Ok(x),
        }
    }

    /// Layer `y` on the rows x, `before` of them before the picture's, of the pictures `parts` (fewer patches after a layer that merges them).
    fn layer(&self, run: &mut Run, y: &Layer, x: &Rows, before: usize, cut: &Cut, parts: &mut [(usize, usize)]) -> Result<Rows> {
        let normed = run.norm(x, &y.norm_in)?;
        let mixed = match &y.mix {
            Mix::Heads { a, turn, windows, quads } => {
                let places = || -> Vec<Option<(usize, usize)>> {
                    std::iter::repeat_n(None, before).chain(parts.iter().flat_map(|&p| cut.places(p)).map(Some)).collect()
                };
                let turned = turn.map(|t| t.angles(run.gpu, &places(), a.look.hd)).transpose()?;
                let (span, order) = spans(x.n, before, cut, parts, *windows, *quads);
                run.attend(a, &normed, &normed, turned.as_ref(), &span, order.as_deref(), None)?
            }
            Mix::Conv { inp, taps, kernel, out } => {
                let h = self.hidden;
                let z = run.mat(&normed, inp)?;
                let (gate, give) = (run.room(z.n, h)?, run.room(z.n, h)?);
                let (near, n) = (run.gpu.upload(&near(cut, parts, *kernel))?, z.n * h);
                let y = run.room(z.n, h)?;
                let p = run.p()?;
                p.part(&z.buf, (3 * h, 0), &gate.buf, (h, 0), z.n, h, false)?;
                p.part(&z.buf, (3 * h, 2 * h), &give.buf, (h, 0), z.n, h, false)?;
                p.map(&gate.buf, Some(&give.buf), &gate.buf, n, &Map::plain(With::Times, 1, n))?;
                p.near(&gate.buf, taps, &near, &y.buf, z.n, h, kernel * kernel)?;
                p.part(&z.buf, (3 * h, h), &give.buf, (h, 0), z.n, h, false)?;
                p.map(&give.buf, Some(&y.buf), &y.buf, n, &Map::plain(With::Times, 1, n))?;
                run.mat(&y, out)?
            }
        };
        let x1 = run.plus(x, mixed, y.scale_in.as_ref())?;
        // (a layer that merges: its windows' rows side by side for the feed-forward, their mean for what it is added to)
        let (inner, onto) = match y.merges {
            1 => (x1.clone(), x1),
            w => {
                let n = x1.n / w;
                let idx: Vec<u32> = (0..(n * w) as u32).collect();
                let mean = run.taps(&x1.buf, x1.w, &idx, &vec![1.0 / w as f32; n * w], w, None)?;
                let side = (w as f64).sqrt() as usize;
                parts.iter_mut().for_each(|p| *p = (p.0 / side, p.1 / side));
                (Rows { n, w: x1.w * w, buf: x1.buf }, mean)
            }
        };
        let normed = run.norm(&inner, &y.norm_ffn)?;
        let made = match &y.ffn {
            Ffn::Mlp { up, act, down } => {
                let u = run.mat(&normed, up)?;
                let u = run.act(u, *act)?;
                run.mat(&u, down)?
            }
            Ffn::Gated { m: [gate, up, down], limit } => {
                let g = run.gated(&normed, gate, up, *limit)?;
                run.mat(&g, down)?
            }
            Ffn::Experts { kind, router, bias, each } => {
                let sums = run.mat(&normed, router)?;
                let sums = run.read(&sums)?;
                let mut of: Vec<(Vec<u32>, Vec<f32>)> = vec![Default::default(); kind.count];
                for (i, s) in sums.chunks(kind.count).enumerate() {
                    for (e, w) in kind.expert_picks(s, bias) {
                        of[e].0.push(i as u32);
                        of[e].1.push(w);
                    }
                }
                let all = run.given(&vec![0f32; normed.n * self.hidden], self.hidden)?;
                for (e, (idx, w)) in of.iter().enumerate().filter(|(_, o)| !o.0.is_empty()) {
                    let [gate, up, down] = &each[e];
                    let own = run.pick(&normed, idx, 1, false)?;
                    let g = run.gated(&own, gate, up, None)?;
                    let y = run.mat(&g, down)?;
                    let (list, w) = (run.gpu.upload(idx)?, run.gpu.upload(w)?);
                    run.p()?.give(&all.buf, &y.buf, &list, &w, y.n, self.hidden)?;
                }
                all
            }
        };
        run.plus(&onto, made, y.scale_ffn.as_ref())
    }

    /// The rows that `steps` make of the patches' rows x, the `before` first of them dropped; `first` those of the tower before the layers.
    fn set(&self, run: &mut Run, steps: &[Do], (x, first): (&Rows, Option<&Rows>), before: usize, parts: &[(usize, usize)], merge: usize) -> Result<Rows> {
        let mut x = match before {
            0 => x.clone(),
            b => run.pick(x, &(b as u32..x.n as u32).collect::<Vec<_>>(), 1, false)?,
        };
        let mut grids = parts.to_vec();
        for step in steps {
            x = match step {
                Do::Beside => {
                    let Some(f) = first.filter(|f| (f.n, f.w) == (x.n, x.w)) else { return err("rows with none of a tower before them to go beside") };
                    let (y, w) = (run.room(x.n, 2 * x.w)?, x.w);
                    let p = run.p()?;
                    p.part(&x.buf, (w, 0), &y.buf, (2 * w, 0), x.n, w, false)?;
                    p.part(&f.buf, (w, 0), &y.buf, (2 * w, w), x.n, w, false)?;
                    y
                }
                Do::Norm(n) => run.norm(&x, n)?,
                Do::Mat(m) => run.mat(&x, m)?,
                // (rows a step made are its own; the patches' rows, which others read too, are never what an activation is given)
                Do::Act(a) => run.act(x, *a)?,
                Do::Gated { m: [gate, up], limit } => run.gated(&x, gate, up, Some(*limit))?,
                Do::Block { each, .. } if x.n % each != 0 => return err(format!("{} rows of a picture in blocks of {each}", x.n)),
                Do::Block { each, woven: false } => Rows { n: x.n / each, w: x.w * each, buf: x.buf },
                Do::Block { each, woven: true } => run.pick(&x, &(0..x.n as u32).collect::<Vec<_>>(), *each, true)?,
                Do::Cells { side, block } => {
                    let (per, tile) = (side / block, side * side);
                    let of = |i: usize| {
                        let (t, r, c) = (i / (per * per), i / per % per, i % per);
                        (0..block * block).map(move |j| (t * tile + (r * block + j / block) * side + c * block + j % block) as u32)
                    };
                    run.pick(&x, &(0..x.n / (block * block)).flat_map(of).collect::<Vec<_>>(), block * block, false)?
                }
                Do::Nine { first } => {
                    let (mut idx, mut at) = (Vec::new(), 0);
                    for g in grids.iter_mut() {
                        let own = first.then(|| rt::index(g.0, g.1, merge));
                        let row = |(r, c): (usize, usize)| (at + own.as_ref().map_or(r * g.1 + c, |o| o[r * g.1 + c])) as u32;
                        idx.extend(kinds::conv_taps(g.0, g.1).into_iter().flatten().map(|p| p.map_or(NO_ROW, row)));
                        at += g.0 * g.1;
                        *g = (g.0.div_ceil(2), g.1.div_ceil(2));
                    }
                    run.pick(&x, &idx, 9, true)?
                }
                Do::Places(rows, n) => {
                    let idx: Vec<u32> = (0..x.n).map(|i| (i % n) as u32).collect();
                    run.taps(rows, x.w, &idx, &vec![1.0; x.n], 1, Some(x))?
                }
                Do::Times(s) => {
                    let n = x.n * x.w;
                    run.p()?.map(&x.buf, None, &x.buf, n, &Map::alone(Through::ITSELF, n, *s))?;
                    x
                }
                Do::Queries(q) => q.run(run, &x)?,
            };
        }
        Ok(x)
    }
}

impl Stem {
    /// The rows of a square of `g` x `g` patches, a row a block of `DeepStem::CELL` patches a side.
    fn run(&self, run: &mut Run, patch: &Mat, patches: &[f32], g: usize, seen: &mut Seen) -> Result<Rows> {
        let s = &self.s;
        let (h, hd, n) = (s.hidden, s.hidden / s.heads, g * g);
        if g > SIDE {
            return err(format!("a square of {g} patches a side, where the Metal backend's have at most {SIDE}"));
        }
        let mut show = |run: &mut Run, k: usize, x: &Rows| -> Result<()> {
            if let Some(f) = seen.as_mut() {
                f(STEM + k, run.read(x)?);
            }
            Ok(())
        };
        let from = run.given(patches, patch.cols)?;
        let own = run.mat(&from, patch)?;
        let places = run.given(&rt::square_table(&self.places, s.side, g, h), h)?;
        let mut x = run.plus(&places, own, None)?;
        show(run, 0, &x)?;
        // (each window's patches, NO_ROW past the square's edges, and the place of each patch among them)
        let windows: Vec<u32> = s.windows(g).into_iter().map(|p| p.map_or(NO_ROW, |p| p as u32)).collect();
        let mut place = vec![0; n];
        windows.iter().enumerate().filter(|(_, &p)| p != NO_ROW).for_each(|(i, &p)| place[p as usize] = i);
        for (i, b) in self.blocks.iter().enumerate() {
            let whole = s.whole(i);
            let side = if whole { g } else { s.window };
            let area = side * side;
            let normed = run.norm(&x, &b.norm_in)?;
            let keys = if whole { normed.clone() } else { run.pick(&normed, &windows, 1, false)? };
            let at = |p: usize| if whole { p } else { place[p] };
            let span: Vec<u32> = (0..n).flat_map(|p| [(at(p) / area * area) as u32, area as u32]).collect();
            let table = |t: &[f32]| rt::line_table(t, 2 * side - 1, hd);
            let rel = run.gpu.upload(&[table(&b.down), table(&b.across)].concat())?;
            let at = run.gpu.upload(&(0..n).map(|p| (at(p) % area) as u32).collect::<Vec<u32>>())?;
            let y = run.attend(&b.a, &normed, &keys, None, &span, None, Some(Apart { rel: &rel, at: &at, side }))?;
            let mid = run.plus(&x, y, None)?;
            let y = run.norm(&mid, &b.norm_ffn)?;
            let y = run.mat(&y, &b.ffn[0])?;
            let y = run.act(y, Act::Gelu)?;
            let y = run.mat(&y, &b.ffn[1])?;
            x = run.plus(&mid, y, None)?;
            run.go();
            show(run, i + 1, &x)?;
        }
        // (a 3 x 3 convolution of the `g` x `g` rows x, every `by`th place)
        let conv = |run: &mut Run, x: &Rows, g: usize, by: usize, w: &Mat| -> Result<Rows> {
            let near: Vec<u32> = kinds::conv_taps_by(g, g, by).into_iter().flatten().map(|p| p.map_or(NO_ROW, |(r, c)| (r * g + c) as u32)).collect();
            let y = run.pick(x, &near, 9, true)?;
            run.mat(&y, w)
        };
        let y = run.mat(&x, &self.neck.0)?;
        let y = run.norm(&y, &self.neck.1)?;
        let y = conv(run, &y, g, 1, &self.mix.0)?;
        let y = run.norm(&y, &self.mix.1)?;
        let y = conv(run, &y, g, 2, &self.half)?;
        let y = conv(run, &y, g / 2, 2, &self.quarter)?;
        show(run, self.blocks.len() + 1, &y)?;
        Ok(y)
    }
}

/// Each row's stretch of keys (the first and how many) and the order the keys are put in for it (None: as they are): the rows of its own picture of `parts`, or
/// of its window of `windows` patches a side, or of the `quads` rows one after another that its own is among; `before` rows before the one picture's.
fn spans(n: usize, before: usize, cut: &Cut, parts: &[(usize, usize)], windows: usize, quads: usize) -> (Vec<u32>, Option<Vec<u32>>) {
    if quads > 0 {
        return ((0..n).flat_map(|i| [(i / quads * quads) as u32, quads as u32]).collect(), None);
    }
    if windows == 0 {
        if before > 0 {
            return ((0..n).flat_map(|_| [0, n as u32]).collect(), None);
        }
        let (mut out, mut at) = (Vec::with_capacity(2 * n), 0);
        for &(gh, gw) in parts {
            out.extend((0..gh * gw).flat_map(|_| [at as u32, (gh * gw) as u32]));
            at += gh * gw;
        }
        return (out, None);
    }
    // (each row's window, counted through the pictures; the rows put together window by window)
    let (mut of, mut base) = (Vec::with_capacity(n), 0);
    for &(gh, gw) in parts {
        of.extend(cut.places((gh, gw)).into_iter().map(|(r, c)| base + kinds::window_of(r, c, gw, windows)));
        base += gh.div_ceil(windows) * gw.div_ceil(windows);
    }
    let mut order: Vec<u32> = (0..of.len() as u32).collect();
    order.sort_by_key(|&i| of[i as usize]);
    let mut stretch = vec![[0u32, 0]; base];
    for (at, &i) in order.iter().enumerate() {
        let s = &mut stretch[of[i as usize]];
        if s[1] == 0 {
            s[0] = at as u32;
        }
        s[1] += 1;
    }
    (of.iter().flat_map(|&w| stretch[w]).collect(), Some(order))
}

/// The `kernel` x `kernel` neighbours of each patch in its picture's grid, in the rows' order; NO_ROW past an edge.
fn near(cut: &Cut, parts: &[(usize, usize)], kernel: usize) -> Vec<u32> {
    let (mut out, mut at, half) = (Vec::new(), 0, (kernel / 2) as isize);
    for &(gh, gw) in parts {
        let places = cut.places((gh, gw));
        let mut index = vec![0; gh * gw];
        places.iter().enumerate().for_each(|(i, &(r, c))| index[r * gw + c] = at + i);
        for &(r, c) in &places {
            for j in 0..(kernel * kernel) as isize {
                let (y, x) = (r as isize + j / kernel as isize - half, c as isize + j % kernel as isize - half);
                let inside = y >= 0 && x >= 0 && (y as usize) < gh && (x as usize) < gw;
                out.push(if inside { index[y as usize * gw + x as usize] as u32 } else { NO_ROW });
            }
        }
        at += gh * gw;
    }
    out
}

impl Queries {
    /// The projector on the tiles' rows x (a tile's in row order): each window's queries, back in their tile's row order.
    fn run(&self, run: &mut Run, x: &Rows) -> Result<Rows> {
        let Queries { side, window: win, per: qs, .. } = *self;
        let (tile, nw, b, w) = (side * side, side / win.max(1), win / qs.max(1), x.w);
        if nw * win != side || b * qs != win || x.n % tile != 0 || x.n == 0 {
            return err(format!("{} rows in windows of {win} of tiles of {side} a side", x.n));
        }
        let count = x.n / tile * nw * nw;
        // (window i's rows: its place j's)
        let row = |i: usize, r: usize, c: usize| (i / (nw * nw) * tile + (i / nw % nw * win + r) * side + i % nw * win + c) as u32;
        let normed = run.norm(x, &self.norm)?;
        let keys: Vec<u32> = (0..count * win * win).map(|k| row(k / (win * win), k % (win * win) / win, k % win)).collect();
        let keys = run.pick(&normed, &keys, 1, false)?;
        let cycle = |n: usize, of: usize| (0..n).map(|k| (k % of) as u32).collect::<Vec<u32>>();
        let keys = run.taps(&self.places, w, &cycle(keys.n, win * win), &vec![1.0; count * win * win], 1, Some(keys))?;
        // (each query's block of rows brought down to one, its own learned row added)
        let n = count * qs * qs;
        let of = |k: usize| (k / (qs * qs), k % (qs * qs) / qs * b, k % qs * b);
        let (idx, by, each): (Vec<u32>, Vec<f32>, usize) = match self.pick {
            Pick::Corner(o) => ((0..n).map(|k| (of(k), o)).map(|((i, r, c), o)| row(i, r + o / 2, c + o % 2)).collect(), vec![1.0; n], 1),
            Pick::Mean => {
                let all = (0..n).flat_map(|k| (0..b * b).map(move |u| (k, u))).map(|(k, u)| (of(k), u)).map(|((i, r, c), u)| row(i, r + u / b, c + u % b));
                (all.collect(), vec![1.0 / (b * b) as f32; n * b * b], b * b)
            }
        };
        let q = run.taps(&normed.buf, w, &idx, &by, each, None)?;
        let q = run.taps(&self.query, w, &cycle(n, qs * qs), &vec![1.0; n], 1, Some(q))?;
        let q = run.norm(&q, &self.q_norm)?;
        let stretch = |of: usize| (0..n).flat_map(|k| [(k / (qs * qs) * of) as u32, of as u32]).collect::<Vec<u32>>();
        let y = run.attend(&self.own.0, &q, &q, None, &stretch(qs * qs), None, None)?;
        let y = run.plus(&q, y, None)?;
        let q = run.norm(&y, &self.own.1)?;
        let y = run.attend(&self.cross.0, &q, &keys, None, &stretch(win * win), None, None)?;
        let y = run.plus(&q, y, None)?;
        let q = run.norm(&y, &self.cross.1)?;
        let u = run.mat(&q, &self.up)?;
        let u = run.act(u, self.act)?;
        let y = run.mat(&u, &self.down)?;
        let y = run.plus(&q, y, None)?;
        let y = run.norm(&y, &self.ffn_norm)?;
        let y = run.mat(&y, &self.out)?;
        // (query j of window i to its place among its tile's)
        let side = nw * qs;
        let back = |k: usize| {
            let (t, r, c) = (k / (side * side), k / side % side, k % side);
            ((t * nw * nw + r / qs * nw + c / qs) * qs * qs + r % qs * qs + c % qs) as u32
        };
        run.pick(&y, &(0..n).map(back).collect::<Vec<_>>(), 1, false)
    }
}
