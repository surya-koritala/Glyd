//! A block of a description as the launches that run it (`Op`): each layer kind is a few of them over the pass's registers (`Reg`, a row a token), and what
//! a kind keeps a sequence (keys and values, recurrent states) is said beside them. `lower` makes a block's from its description and its weights by role, the
//! rules those of the CPU reference (src/runtime/reference), and everything else a pass has to know is read from the launches: the registers' widths, the
//! weights' bytes, the work.
use super::forms::{Asked, AttendShape, Beside, ByPos, HeadsShape};
use super::gpu::{AttnShape, Buf, Gpu, Pairs, Pass, Plan, Three};
use super::launch::{ConvShape, DeltaShape, MambaShape, Map, NormShape, RouteShape, Stretch, Through, With};
use super::pools::{ClosedShape, PickShape, PoolForm, PoolShape, ScoreShape};
use super::quant::AfMat;
use super::saved::Lin;
use super::seam::Mat;
use super::streams::{DepthShape, Onto, Rows, WeighShape};
use super::takes::PLAIN_EXPERTS;
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::Source;
use crate::runtime::kinds::{
    self, Act, Attn, Body, Collapse, Comp, ConvRes, Decay, DepthMixP, Ffn, GateFrom, IndexForm, Indexer, Linear, LinearKind, Mamba2, Mixer, Mla, Mlp, Moe,
    Ngram, NgramForm, Norm, NormKind, NormWeight, OutGate, Residual, Rope, RopeStyle, RouterScore, ShortConv, StreamsP,
};
use crate::runtime::reference::model::Tensors;
use crate::weights::member_of;
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

/// A register of a pass: a buffer of a row a token, as wide as the widest value a launch writes there. X is the residual.
pub type Reg = usize;
pub const X: Reg = 0;
pub const H: Reg = 1;
pub const Q: Reg = 2;
pub const K: Reg = 3;
pub const V: Reg = 4;
pub const A: Reg = 5;
pub const O: Reg = 6;
pub const G: Reg = 7;
pub const U: Reg = 8;
/// A mixture of experts': the router's logits, the experts chosen and their weights, the pairs' first products, their activations and the experts' outputs, the
/// shared expert's output, and the experts' own input and sum where they are on a latent space.
const LOGITS: Reg = 9;
const IDS: Reg = 10;
const W: Reg = 11;
const GU: Reg = 12;
const ACT: Reg = 13;
const EY: Reg = 14;
const SH: Reg = 15;
const Z: Reg = 16;
const S: Reg = 17;
/// Products joined before their parts go on, a value a token, and a feed-forward's output after its convolution.
const JOINT: Reg = 18;
const ONE: Reg = 19;
const AFTER: Reg = 20;
/// The first products of low-rank pairs, and the parts of a product held apart (`Make::products`).
const TEMPS: Reg = 21;
const TEMPS_END: Reg = 27;
/// A latent attention's: the query's latent, the queries over the key-value latents, the weighed latents, and a rotary part apart.
const QL: Reg = 27;
const OVER: Reg = 28;
const LZ: Reg = 29;
const TURNED: Reg = 30;
/// The model's value source (`Attn::v_res`), an attention's relative states, its tokens' own sinks and their own taps.
pub const SOURCE: Reg = 31;
const REL: Reg = 32;
const SINK: Reg = 33;
const KTAPS: Reg = 34;
const VTAPS: Reg = 35;
/// Keys and values after their convolutions, and the inputs they have of their own.
const KC: Reg = 36;
const VC: Reg = 37;
const HK: Reg = 38;
const HV: Reg = 39;
/// Every layer's own inputs of a token, made at the embedding, and the token's part of them; the rows the final norm reads where a pass makes them apart.
const LAYERED: Reg = 40;
const LOOKED: Reg = 41;
pub const TOP: Reg = 42;
/// Of a residual of several rows a token: its streams normed, a block's weights of them (or of the depth's sums), which its output reads again, and the
/// weights the block before left for this one's input.
const NORMED: Reg = 43;
const WEIGHTS: Reg = 44;
const BEFORE: Reg = 45;
/// An n-gram memory's rows of a token.
const MEMO: Reg = 46;
/// A sparse attention's index queries, its key of a token, that key's gate, its heads' weights, the input its queries have of their own, and the addends its
/// choice makes for the attention, which a layer that shares it reads again.
const IQ: Reg = 47;
const IK: Reg = 48;
const IG: Reg = 49;
const IW: Reg = 50;
const IH: Reg = 51;
const ADDS: Reg = 52;
/// What the experts that every token takes are numbered by, their weights and their weighed sum; the normed input a block leaves for a later one's; and a looped
/// run's entry, normed.
const EVERY: Reg = 53;
const THEIRS: Reg = 54;
const SUNK: Reg = 55;
const LENT: Reg = 56;
pub const ENTRY: Reg = 57;
/// Which runs of its pools a sparse attention leaves the ones after it to choose among.
const RUNS: Reg = 58;
pub const REGS: usize = 59;

/// A norm on the GPU.
pub struct NormW {
    w: Buf,
    b: Option<Buf>,
    shape: NormShape,
}

impl NormW {
    /// The norm `n` of `many` rows of `dim` values a token, `stride` apart from the next token's, each by its own of the weight's rows; or why its weight is not.
    pub fn new(gpu: &Gpu, n: &Norm, w: Option<Vec<f32>>, b: Option<Vec<f32>>, dim: usize, many: usize, stride: usize) -> Result<NormW> {
        let mode = match n.weight {
            NormWeight::None => 0,
            NormWeight::Plain => 1,
            NormWeight::PlusOne => 2,
            NormWeight::InputPlusOne => 3,
        };
        let kind = match n.kind {
            NormKind::Rms => 0,
            NormKind::GatedRms => return err("a norm with a gate where a plain one is made"),
            NormKind::L2 => 1,
            NormKind::Layer => 2,
            NormKind::Identity => 3,
        };
        let w = match w {
            _ if mode == 0 => vec![0.0; dim],
            Some(w) if dim > 0 && w.len() % dim == 0 && !w.is_empty() => w,
            w => return err(format!("a norm's weight of {} values for {dim}", w.map_or(0, |w| w.len()))),
        };
        if b.as_ref().is_some_and(|b| b.len() != w.len()) {
            return err(format!("a norm's bias of {} values beside a weight of {}", b.map_or(0, |b| b.len()), w.len()));
        }
        let shape = NormShape { dim, kind, mode, many, stride, cycle: w.len() / dim.max(1), eps: n.eps };
        Ok(NormW { w: gpu.upload(&w)?, b: b.map(|b| gpu.upload(&b)).transpose()?, shape })
    }

    /// `dim` values a token over their root mean square, `eps` in the root or (`outside`) beside it.
    fn flat(gpu: &Gpu, dim: usize, eps: f32, outside: bool) -> Result<NormW> {
        let shape = NormShape { dim, kind: if outside { 5 } else { 0 }, mode: 0, many: 1, stride: dim, cycle: 1, eps };
        Ok(NormW { w: gpu.upload(&vec![0f32; dim])?, b: None, shape })
    }

    /// Rows held to the length `most` (times min(1, most / (length + 1e-6))), `many` of `dim` values a token, end to end.
    fn clip(gpu: &Gpu, most: f32, dim: usize, many: usize) -> Result<NormW> {
        let shape = NormShape { dim, kind: 4, mode: 0, many, stride: many * dim, cycle: 1, eps: most };
        Ok(NormW { w: gpu.upload(&[0f32])?, b: None, shape })
    }

    /// y = the norm of x, `tokens` tokens' rows from byte `at` of x to byte `to` of y (which may be x).
    pub fn launch(&self, p: &mut Pass, x: &Buf, at: usize, y: &Buf, to: usize, tokens: usize) -> Result<()> {
        let n = &self.shape;
        let whole = n.many * n.dim == n.stride && n.cycle == 1;
        match (n.kind, n.mode) {
            // (the RMS norm of whole rows has a kernel of its own)
            (0, 0..=2) if whole && self.b.is_none() => p.rms_norm(x, at, &self.w, y, to, n.dim, tokens * n.many, n.eps, [2, 0, 1][n.mode as usize]),
            _ => p.norm(x, at, (n.mode != 0).then_some(&self.w), self.b.as_ref(), y, to, tokens, n),
        }
    }
}

/// The rotary as the `rope` kernel reads it.
pub struct RopeW {
    inv: Arc<Buf>,
    dim: u32,
    style: u32,
    af: f32,
    /// Which of a token's three positions each angle turns by, where the rotary has three (`Rope::mrope`): read for the sequences with pictures alone.
    axis: Option<Arc<Buf>>,
}

impl RopeW {
    /// The rotary `r` of the frequencies `inv`.
    fn new(gpu: &Gpu, r: &Rope, inv: &[f32], af: f32) -> Result<RopeW> {
        let axis = match r.mrope {
            Some(_) => Some(Arc::new(gpu.upload(&(0..inv.len()).map(|i| r.mrope_axis(i) as u32).collect::<Vec<u32>>())?)),
            None => None,
        };
        Ok(RopeW { inv: Arc::new(gpu.upload(inv)?), dim: r.dim as u32, style: (r.style == RopeStyle::Interleaved) as u32, af, axis })
    }

    /// The three positions the run's rows turn by, where its sequence has pictures and the rotary three positions.
    fn three<'a>(&'a self, run: &Seen<'a>, ctx: usize) -> Option<Three<'a>> {
        run.turns.zip(self.axis.as_deref()).map(|(turns, axis)| Three { turns, ctx, axis })
    }
}

/// A layer's experts on the GPU, every expert of a matrix end to end: each expert's gate rows then its up's in one matrix (a save's packs joined, or a
/// release's 16-bit tensors; its up's alone where its MLP has no gate), or an MLX checkpoint's three stacks as its file stores them.
pub enum Experts {
    Joined { gate_up: Lin, down: Lin },
    Affine { gate: AfMat, up: AfMat, down: AfMat },
}

impl Experts {
    /// An expert's inner width, its matrices held to `e` experts on `d`, `halves` 2 where they have a gate, else 1; or why they are not.
    fn inter(&self, e: usize, d: usize, halves: usize) -> Result<usize> {
        let (gate_up, down) = match self {
            Experts::Joined { gate_up, down } => (gate_up, down),
            Experts::Affine { gate, up, down } => {
                let inter = gate.rows / e;
                let ok = halves == 2 && inter > 0 && [gate, up].iter().all(|m| m.rows == e * inter && m.cols == d) && down.rows == e * d && down.cols == inter;
                return match ok {
                    true => Ok(inter),
                    false => err(format!(
                        "experts of [{}, {}], [{}, {}] and [{}, {}] for {e} experts on {d}: each two of [inter, {d}] and one of [{d}, inter]",
                        gate.rows, gate.cols, up.rows, up.cols, down.rows, down.cols
                    )),
                };
            }
        };
        let inter = gate_up.rows() / e / halves;
        if inter == 0 || gate_up.rows() != halves * e * inter || gate_up.cols() != d || down.rows() != e * d || down.cols() != inter {
            return err(format!(
                "experts of [{}, {}] and [{}, {}] for {e} experts on {d}: each [{halves} inter, {d}] and [{d}, inter]",
                gate_up.rows(),
                gate_up.cols(),
                down.rows(),
                down.cols()
            ));
        }
        Ok(inter)
    }

    /// The weights of every expert.
    fn weights(&self) -> usize {
        match self {
            Experts::Joined { gate_up, down } => gate_up.weights() + down.weights(),
            Experts::Affine { gate, up, down } => [gate, up, down].iter().map(|m| m.rows * m.cols).sum(),
        }
    }

    /// Every expert's weights as a pass's cost counts them (`PassCost::params`).
    fn work(&self) -> f64 {
        match self {
            Experts::Joined { gate_up, down } => gate_up.gather_work() + down.gather_work(),
            Experts::Affine { .. } => super::PLAIN_PACK * self.weights() as f64,
        }
    }

    /// Whether their products take the pairs of one expert together (`Lin::takes_plans`).
    fn takes_plans(&self) -> bool {
        matches!(self, Experts::Joined { gate_up, down } if gate_up.takes_plans() || down.takes_plans())
    }

    /// The bytes they hold.
    fn bytes(&self) -> usize {
        match self {
            Experts::Joined { gate_up, down } => gate_up.bytes() + down.bytes(),
            Experts::Affine { gate, up, down } => gate.bytes() + up.bytes() + down.bytes(),
        }
    }

    /// The first products of the pairs of the tokens' rows `x`, each its expert's: y [pairs, 2 inter], the gate's then the up's ([pairs, inter] with no gate).
    fn gate_up(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs, inter: usize) -> Result<()> {
        let of = &Pairs { each: of.topk, ..*of };
        match self {
            Experts::Joined { gate_up, .. } => gate_up.gather(p, x, y, of),
            Experts::Affine { gate, up, .. } => {
                gate.gather(p, x, y, of, (2 * inter, 0))?;
                up.gather(p, x, y, of, (2 * inter, inter))
            }
        }
    }

    /// The experts' outputs of the pairs' activations `x` [pairs, inter]: y [pairs, d].
    fn down(&self, p: &mut Pass, x: &Buf, y: &Buf, of: &Pairs, d: usize) -> Result<()> {
        let of = &Pairs { each: 1, ..*of };
        match self {
            Experts::Joined { down, .. } => down.gather(p, x, y, of),
            Experts::Affine { down, .. } => down.gather(p, x, y, of, (d, 0)),
        }
    }
}

/// The name of the stack that holds every expert's rows of a matrix, `first` the first expert's tensor of it (`MetalModel::affine_packs`, `model::places`).
pub fn every_expert(first: &str) -> String {
    format!("{first}[every expert]")
}

/// The names in `packed` of the stacks that hold every expert's matrices, `first` the first expert's tensors: one where a pack holds all of an expert's
/// tensors (a save's, penguin's decoded to 16 bits), one a tensor where each matrix has a stack of its own (an MLX checkpoint's); None where they are held in
/// none.
fn stacks_of(packed: &HashMap<String, Lin>, first: &[String]) -> Option<Vec<String>> {
    let names: Vec<String> = first.iter().map(|n| every_expert(n)).collect();
    match packed.get(names.first()?) {
        Some(Lin::Packed { .. } | Lin::Dense(_)) => Some(names[..1].to_vec()),
        _ => names.iter().all(|n| packed.contains_key(n)).then_some(names),
    }
}

/// A mixture of experts' choice and its experts, as its launches share them.
pub struct Bank {
    held: Experts,
    experts: usize,
    topk: usize,
    inter: usize,
    /// 2 where an expert's MLP has a gate, else 1.
    halves: usize,
    /// The experts' width: the model's, or their latent space's.
    width: usize,
    /// The registers of a token's experts here and of their weights.
    ids: Reg,
    w: Reg,
}

/// A block's router and experts, as the blocks that read them (`Moe::experts_from`) share them.
pub struct Shared {
    router: Arc<Lin>,
    bias: Option<Arc<Buf>>,
    bank: Arc<Bank>,
    learned: f32,
}

impl Shared {
    fn bytes(&self) -> usize {
        self.router.bytes() + self.bank.held.bytes()
    }
}

/// What a value of `Op::Map` is taken from: a register, or a weight's own values.
pub enum In {
    Reg(Reg),
    Weight(Buf),
}

/// An index cache: one of the block's own, or of the block it reads (`Block::index_from`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kept {
    Own(usize),
    Other(usize),
}

/// A launch of a pass, or a few beside one another. Its widths are a token's.
pub enum Op {
    /// Launches that read nothing of one another's.
    Beside(Vec<Op>),
    Product {
        m: Arc<Lin>,
        from: Reg,
        to: Reg,
    },
    /// The tokens' rows of the table `m`.
    Look {
        m: Lin,
        to: Reg,
    },
    Norm {
        n: NormW,
        from: Reg,
        to: Reg,
    },
    /// g = silu(g) u, `n` values.
    Swiglu {
        g: Reg,
        u: Reg,
        n: usize,
    },
    /// `Pass::map` of `n` values.
    Map {
        m: Map,
        a: In,
        b: Option<Reg>,
        to: Reg,
        n: usize,
    },
    /// x = a p + b q (`Pass::mix`), `n` values, the factors' own number of them.
    Mix {
        a: Buf,
        p: Reg,
        b: Buf,
        q: Reg,
        to: Reg,
        n: usize,
    },
    /// The residual plus `by` times `o`.
    Add {
        o: Reg,
        by: f32,
        n: usize,
    },
    /// `wide` columns of each of `many` rows a token: from a register's (rows of so many values, from so far on) into another's.
    Part {
        from: (Reg, usize, usize),
        to: (Reg, usize, usize),
        many: usize,
        wide: usize,
    },
    /// `wide` columns of a token's row (rows of so many values, from so far on) added to another's.
    Plus {
        from: (Reg, usize, usize),
        to: (Reg, usize, usize),
        wide: usize,
    },
    /// Each token's rows weighed into one (`Pass::into_one`): the weights' register, how many a token has there and the first of these.
    Into {
        r: Rows,
        w: Option<(Reg, usize, usize)>,
        from: Reg,
        to: Reg,
        by: f32,
    },
    /// A block's output `o` back to the residual's streams.
    Onto {
        s: Onto,
        o: Reg,
    },
    /// The streams' weights of their products `from`.
    Weights {
        s: WeighShape,
        base: Buf,
        scale: Buf,
        from: Reg,
    },
    /// The weights of the depth's sums, the residual's rows, by a query.
    Depth {
        s: DepthShape,
        q: Buf,
    },
    /// The block's n-gram memory's rows of the tokens, which the host gathered.
    Memo {
        n: usize,
        to: Reg,
    },
    /// An n-gram memory's value `v` to each of the streams `q` by its key `k`.
    Recall {
        d: usize,
        streams: usize,
        k: Reg,
        q: Reg,
        v: Reg,
        scale: Option<Buf>,
        still: bool,
        to: Reg,
    },
    /// `w` values a token into the sequence's index cache `to` of the block's.
    KeepIndex {
        x: Reg,
        to: usize,
        w: usize,
    },
    /// The keys of the pools a run completes, from the index caches of its positions' keys and gates (with the places' own terms), into another.
    Pool {
        s: PoolShape,
        keys: usize,
        gates: Option<(usize, Option<Buf>)>,
        norm: Option<NormW>,
        rope: Option<Arc<RopeW>>,
        to: usize,
    },
    /// The index queries' scores of the pools whose keys an index cache holds, and which of them a token keeps, as addends.
    Score {
        s: ScoreShape,
        keys: Kept,
        w: Option<Reg>,
    },
    Pick(Reg, PickShape),
    /// The key of the pool that each token closes, of the index cache `from`.
    Closed {
        from: usize,
        to: Reg,
        d: usize,
        block: usize,
    },
    /// The runs of so many pools of so many positions, of so many pools (`Pass::runs`): made of the scores, or told to them.
    Runs {
        of: (usize, usize, usize),
        tell: bool,
    },
    /// The attention over a window's keys and the closed pools' an index cache holds, chosen among them by the addends or every one.
    AttendClosed {
        q: Reg,
        to: Reg,
        shape: ClosedShape,
        pools: Option<Kept>,
        chosen: bool,
        sinks: Buf,
    },
    Turn {
        x: Reg,
        heads: usize,
        hd: usize,
        r: Arc<RopeW>,
        /// The first of a head's values that turn.
        at: usize,
    },
    /// The keys and values into each sequence's own.
    Keep {
        k: Reg,
        v: Reg,
        kv: usize,
        hd: usize,
        vd: usize,
    },
    /// The attention of the queries to the sequence's keys and values: a sliding window's positions (0: every one), a learned sink a head where it has them.
    Attend {
        q: Reg,
        to: Reg,
        shape: AttnShape,
        window: usize,
        sinks: Option<Buf>,
    },
    /// The attention of another form (`Pass::attend`) of the queries to the sequence's keys and values (`latents`: what the keys' cache holds is weighed): a
    /// learned sink a head or a register of each token's own; the relative states and their table; the addends a block and how many lists of them.
    Weigh {
        q: Reg,
        to: Reg,
        shape: AttendShape,
        sinks: Option<In>,
        rel: Option<(Reg, Buf)>,
        adds: Option<(Reg, usize)>,
        prompt: bool,
        latents: bool,
    },
    /// A matrix a head (`Pass::heads`).
    Heads {
        h: HeadsShape,
        m: Arc<Mat>,
        from: Reg,
        to: Reg,
    },
    /// The `heads` outputs of `d` values mixed with each other.
    MixHeads {
        m: Buf,
        heads: usize,
        d: usize,
        from: Reg,
        to: Reg,
    },
    /// The rows of `heads` heads times a factor of their token's position.
    ByPos {
        by: ByPos,
        x: Reg,
        heads: usize,
        hd: usize,
    },
    /// The router's choice: `score` 0 softmax, 1 sigmoid, 2 softmax over the chosen (`Pass::moe_route`).
    Route {
        bank: Arc<Bank>,
        score: u32,
        renorm: bool,
        scale: f32,
    },
    /// The router's choice in its other forms (`Pass::route`): a bias an expert, groups, several routers, factors of the logits and of the weights.
    Choose {
        bank: Arc<Bank>,
        r: RouteShape,
        bias: Option<Arc<Buf>>,
        each: Option<Buf>,
        /// The experts by token and the vocabulary's entries.
        table: Option<(Buf, usize)>,
    },
    /// The pairs of the bank's experts by their experts, where its products take them so.
    Plan(Arc<Bank>),
    /// Each expert's output normed by its own weight.
    Own {
        bank: Arc<Bank>,
        w: Buf,
        eps: f32,
    },
    /// The token's row `from` times the weights of its experts that are the identity, added to `to`.
    Itself {
        bank: Arc<Bank>,
        from: Reg,
        to: Reg,
    },
    /// The chosen experts' first products of the rows `from`, and their second.
    First {
        bank: Arc<Bank>,
        from: Reg,
    },
    Second {
        bank: Arc<Bank>,
    },
    /// The first products' halves put through a SwiGLU.
    Halves {
        bank: Arc<Bank>,
    },
    /// The chosen experts' outputs weighed and summed, the shared expert's added.
    Sum {
        bank: Arc<Bank>,
        shared: Option<Reg>,
        to: Reg,
    },
    /// A causal convolution a channel over each sequence's rows, its state the block's `state`th; the taps of each token's own, of so many heads.
    Conv {
        c: ConvShape,
        w: Buf,
        bias: Option<Buf>,
        own: Option<(Reg, usize)>,
        from: Reg,
        to: Reg,
        state: usize,
    },
    Decay {
        d: DeltaShape,
        bound: Option<f32>,
        a_log: Buf,
        dt: Buf,
        x: Reg,
    },
    /// The delta rule: the queries, keys and values `x`, the rates, the decays.
    Delta {
        d: DeltaShape,
        x: Reg,
        beta: Reg,
        decay: Reg,
        to: Reg,
        state: usize,
    },
    /// Mamba-2's scan of the convolution's channels `x` by the steps `dt`.
    Scan {
        m: MambaShape,
        x: Reg,
        dt: Reg,
        dt_bias: Buf,
        a_log: Buf,
        d: Buf,
        to: Reg,
        state: usize,
    },
}

/// A block as a pass runs it, and what it keeps a sequence.
pub struct Block {
    pub ops: Vec<Op>,
    /// Its own keys and values: the key heads, a key's and a value's width.
    pub kv: Option<(usize, usize, usize)>,
    /// The block whose keys and values it reads, where it has none of its own.
    pub kv_from: Option<usize>,
    /// The values of each recurrent state it keeps, f32.
    pub states: Vec<usize>,
    /// What its sparse attention's index keeps, f32: the positions a row stands for and a row's values.
    pub index: Vec<(usize, usize)>,
    /// The block whose index caches it reads too.
    pub index_from: Option<usize>,
    /// Those of its index caches that hold its closed pools' keys, and an indexer's keys of them, for the blocks that read them.
    pub pools: Option<(usize, Option<usize>)>,
    /// Its router and experts, for the blocks that read them too; and the bytes of those it reads of another block.
    pub shared: Option<Shared>,
    pub elsewhere: usize,
}

/// The registers of a pass of up to `rows` tokens, the rows whose logits are asked, and the pairs by their experts.
pub struct Scratch {
    pub rows: usize,
    pub regs: Vec<Buf>,
    pub last: Buf,
    plan: Option<Plan>,
}

/// The sequences' runs of a batch as a launch reads them.
pub struct Batch<'a> {
    /// Its tokens, which they are, each one's position, and the positions a sequence may have.
    pub tokens: usize,
    pub token: &'a Buf,
    pub pos: &'a Buf,
    pub ctx: usize,
    pub runs: Vec<Seen<'a>>,
    /// The tokens' rows of the block's n-gram memory.
    pub memo: Option<&'a Buf>,
}

/// A sequence's run of the batch at one block: its rows, the keys and values the block reads (and writes, where they are its own), its states (`Stretch`);
/// the tokens of its prompt, all of the context where they were never told.
pub struct Seen<'a> {
    pub rows: Range<usize>,
    /// The position of its first token.
    pub start: usize,
    pub prompt: usize,
    pub kv: Option<&'a (Buf, Buf)>,
    pub states: Vec<Stretch<'a>>,
    pub index: &'a [Buf],
    /// The three positions each of its sequence's places turns by, [ctx, 3], where it has pictures (`sight::Pictures`).
    pub turns: Option<&'a Buf>,
    /// Those of the block it reads.
    pub other: &'a [Buf],
}

impl Seen<'_> {
    fn kv(&self) -> Result<&(Buf, Buf)> {
        self.kv.ok_or_else(|| Error("a slot's keys and values for fewer blocks than the model's".into()))
    }

    fn state(&self, i: usize) -> Result<&Stretch<'_>> {
        self.states.get(i).ok_or_else(|| Error("a slot's states for fewer blocks than the model's".into()))
    }

    fn kept(&self, k: Kept) -> Result<&Buf> {
        match k {
            Kept::Own(i) => self.index(i),
            Kept::Other(i) => self.other.get(i).ok_or_else(|| Error("a block's index keys that another reads and that are not held".into())),
        }
    }

    fn index(&self, i: usize) -> Result<&Buf> {
        self.index.get(i).ok_or_else(|| Error("a slot's index keys for fewer blocks than the model's".into()))
    }
}

impl Op {
    /// The registers it writes and how many values of each a token's row has.
    fn writes(&self, put: &mut impl FnMut(Reg, usize)) {
        match self {
            Op::Beside(v) => v.iter().for_each(|o| o.writes(put)),
            Op::Product { m, to, .. } => put(*to, m.rows()),
            Op::Look { m, to } => put(*to, m.cols()),
            Op::Norm { n, to, .. } => put(*to, n.shape.stride),
            Op::Swiglu { g, n, .. } => put(*g, *n),
            Op::Map { to, n, .. } | Op::Mix { to, n, .. } => put(*to, *n),
            Op::Add { n, .. } => put(X, *n),
            Op::Part { to, many, .. } => put(to.0, many * to.1),
            Op::Plus { to, .. } => put(to.0, to.1),
            Op::Into { r, to, .. } => put(*to, r.d),
            Op::Onto { s, .. } => put(X, s.rows * s.d),
            Op::Weights { s, .. } => put(WEIGHTS, s.each()),
            Op::Depth { s, .. } => put(WEIGHTS, s.sums),
            Op::Memo { n, to } => put(*to, *n),
            Op::Recall { d, streams, to, .. } => put(*to, d * streams),
            Op::KeepIndex { .. } | Op::Pool { .. } => {}
            Op::Score { s, .. } => put(ADDS, s.lists * s.pools),
            Op::Pick(to, s) => put(*to, s.lists * s.pools),
            Op::Closed { to, d, .. } => put(*to, *d),
            Op::Runs { of, .. } => put(RUNS, of.0.div_ceil(of.2.max(1))),
            Op::AttendClosed { to, shape, .. } => put(*to, shape.heads * shape.d),
            Op::Turn { x, heads, hd, .. } => put(*x, heads * hd),
            Op::Keep { .. } => {}
            Op::Attend { to, shape, .. } => put(*to, shape.heads * shape.vd),
            Op::Weigh { to, shape, .. } => put(*to, shape.heads * shape.vd),
            Op::Heads { h, to, .. } => put(*to, h.heads * h.to),
            Op::MixHeads { heads, d, to, .. } => put(*to, heads * d),
            Op::ByPos { x, heads, hd, .. } => put(*x, heads * hd),
            Op::Route { bank, .. } | Op::Choose { bank, .. } => {
                put(IDS, bank.topk);
                put(W, bank.topk);
                if let Op::Choose { r, .. } = self {
                    put(EVERY, r.sink);
                    put(THEIRS, r.sink);
                }
            }
            Op::Plan(_) => {}
            Op::First { bank, .. } => put(GU, bank.topk * bank.halves * bank.inter),
            Op::Second { bank } | Op::Own { bank, .. } => put(EY, bank.topk * bank.width),
            Op::Halves { bank } => put(ACT, bank.topk * bank.inter),
            Op::Sum { bank, to, .. } | Op::Itself { bank, to, .. } => put(*to, bank.width),
            Op::Conv { c, to, .. } => put(*to, c.channels),
            Op::Decay { d, x, .. } => put(*x, d.decays()),
            Op::Delta { d, to, .. } => put(*to, d.vh * d.dv),
            Op::Scan { m, to, .. } => put(*to, m.inner()),
        }
    }

    /// The bytes of its matrices.
    fn bytes(&self) -> usize {
        match self {
            Op::Beside(v) => v.iter().map(Op::bytes).sum(),
            Op::Product { m, .. } => m.bytes(),
            Op::Look { m, .. } => m.bytes(),
            Op::First { bank, .. } => bank.held.bytes(),
            // (a latent attention's matrix is its two products', the rows of each)
            Op::Heads { h, m, .. } => m.bytes() / h.rows * h.take,
            _ => 0,
        }
    }

    /// Its part of a pass's cost (`PassCost`): the weights a token's products read (of experts, the chosen ones' share), a recurrence's state read a few times
    /// over, an attention's query width and window.
    fn cost(&self, c: &mut super::PassCost) {
        match self {
            Op::Beside(v) => v.iter().for_each(|o| o.cost(c)),
            Op::Product { m, .. } => c.params += m.work(),
            Op::Look { m, .. } => c.params += m.cols() as f64,
            Op::First { bank, .. } => c.params += bank.held.work() * bank.topk as f64 / bank.experts.max(1) as f64,
            Op::Attend { shape, window, .. } => c.attn.push((super::PassCost::attn_width(shape.heads, shape.hd, shape.vd), *window)),
            // (the kernel of the other forms reads its positions 32 at a time, each lane's own: `PLAIN` of what the fast ones take)
            Op::Weigh { shape: s, .. } => c.attn.push((super::PLAIN * super::PassCost::attn_width(s.heads, s.hd, s.vd), s.window)),
            // (of the pools' keys, f32, a row each)
            Op::Score { s, .. } => {
                let per = if s.best { 1 } else { s.block };
                c.attn.push((super::PLAIN * 2.0 * (s.heads * s.d) as f64 / per as f64, 0));
            }
            Op::AttendClosed { shape: s, chosen, .. } => {
                let width = super::PLAIN * super::PassCost::attn_width(s.heads, s.d, s.d);
                c.attn.push((width, s.window));
                if s.block > 0 && !chosen {
                    c.attn.push((width / s.block as f64, 0));
                }
            }
            Op::Heads { h, m, .. } => c.params += super::PLAIN * (h.heads * h.take * m.cols) as f64,
            Op::Delta { d, .. } => c.params += super::PLAIN * 4.0 * d.state() as f64,
            Op::Scan { m, .. } => c.params += super::PLAIN * 4.0 * m.state() as f64,
            _ => {}
        }
    }

    /// The most pairs of a token and an expert a token has here.
    fn pairs(&self) -> usize {
        match self {
            Op::Beside(v) => v.iter().map(Op::pairs).max().unwrap_or(0),
            Op::Route { bank, .. } | Op::Choose { bank, .. } | Op::Plan(bank) => bank.topk,
            _ => 0,
        }
    }

    /// Its matrices of a token's own row, and its launches of one sequence's run.
    #[cfg(test)]
    pub fn products<'a>(&'a self, out: &mut Vec<&'a Lin>) {
        match self {
            Op::Beside(v) => v.iter().for_each(|o| o.products(out)),
            Op::Product { m, .. } => out.push(m),
            _ => {}
        }
    }

    #[cfg(test)]
    pub fn launches(&self) -> usize {
        match self {
            Op::Beside(v) => v.iter().map(Op::launches).sum(),
            Op::Keep { .. } => 2,
            _ => 1,
        }
    }

    /// The launch over the batch `b`, each of its buffers held to what its kernel reaches (the launchers' own checks).
    pub fn launch(&self, p: &mut Pass, s: &Scratch, b: &Batch) -> Result<()> {
        let (t, r) = (b.tokens, |i: Reg| &s.regs[i]);
        let pairs = |bank: &Bank| -> Result<(usize, Option<&Plan>)> {
            let plan = s.plan.as_ref().ok_or_else(|| Error("a mixture of experts with no scratch of its own".into()))?;
            Ok((t * bank.topk, bank.held.takes_plans().then_some(plan)))
        };
        match self {
            Op::Beside(v) => p.beside(|p| v.iter().try_for_each(|o| o.launch(p, s, b))),
            Op::Product { m, from, to } => m.product(p, r(*from), r(*to), t),
            Op::Look { m, to } => m.embed(p, b.token, r(*to), t, 1.0),
            Op::Norm { n, from, to } => n.launch(p, r(*from), 0, r(*to), 0, t),
            Op::Swiglu { g, u, n } => p.silu_mul(r(*g), r(*u), r(*g), t * n),
            Op::Map { m, a, b, to, n } => {
                let n = t * n;
                let (a, m) = match a {
                    In::Reg(a) => (r(*a), Map { of: n.div_ceil(m.each.max(1)), ..*m }),
                    In::Weight(w) => (w, *m),
                };
                p.map(a, b.map(r), r(*to), n, &m)
            }
            Op::Mix { a, p: x, b, q, to, n } => {
                if a.bytes() != b.bytes() {
                    return err("a residual of two factors of different widths");
                }
                p.mix(a, r(*x), b, r(*q), r(*to), t * n, a.bytes() / 4)
            }
            Op::Add { o, by, n } => p.add_scaled(r(X), r(*o), t * n, *by),
            Op::Part { from, to, many, wide } => p.part(r(from.0), (from.1, from.2), r(to.0), (to.1, to.2), t * many, *wide, false),
            Op::Plus { from, to, wide } => p.part(r(from.0), (from.1, from.2), r(to.0), (to.1, to.2), t, *wide, true),
            Op::Into { r: rows, w, from, to, by } => p.into_one(r(*from), rows, w.map(|(w, each, at)| (r(w), each, at)), r(*to), *by, t),
            Op::Onto { s, o } => p.onto(r(X), r(*o), r(WEIGHTS), s, t),
            Op::Weights { s, base, scale, from } => p.stream_weights(s, r(*from), base, scale, r(WEIGHTS), t),
            Op::Depth { s, q } => p.depth(s, r(X), q, r(WEIGHTS), t),
            Op::Memo { n, to } => {
                let rows = b.memo.ok_or_else(|| Error("an n-gram memory's block with none of its rows".into()))?;
                p.map(rows, None, r(*to), t * n, &Map::alone(Through::ITSELF, t * n, 1.0))
            }
            Op::Recall { d, streams, k, q, v, scale, still, to } => p.recall((*d, *streams), r(*k), r(*q), r(*v), scale.as_ref(), *still, r(*to), t),
            Op::KeepIndex { x, to, w } => {
                p.beside(|p| b.runs.iter().try_for_each(|run| p.keep_rows(r(*x), run.index(*to)?, b.pos, *w, run.rows.clone(), b.ctx)))
            }
            Op::Pool { s, keys, gates, norm, rope, to } => p.beside(|p| {
                b.runs.iter().try_for_each(|run| {
                    let gates = match gates {
                        Some((g, ape)) => Some((run.index(*g)?, ape.as_ref())),
                        None => None,
                    };
                    let norm = norm.as_ref().map(|n| (&n.shape, (n.shape.mode != 0).then_some(&n.w), n.b.as_ref()));
                    let which = run.start / s.block.max(1)..(run.start + run.rows.len()) / s.block.max(1);
                    let inv = rope.as_ref().map(|r| (&*r.inv, r.three(run, b.ctx)));
                    p.pool(s, run.index(*keys)?, gates, norm, inv, run.index(*to)?, which, b.ctx)
                })
            }),
            Op::Score { s, keys, w } => {
                p.beside(|p| b.runs.iter().try_for_each(|run| p.score(s, r(IQ), run.kept(*keys)?, w.map(r), b.pos, r(ADDS), run.rows.clone(), b.ctx)))
            }
            Op::Pick(to, s) => p.pick(s, r(*to), b.pos, t),
            Op::Closed { from, to, d, block } => {
                p.beside(|p| b.runs.iter().try_for_each(|run| p.closed(run.index(*from)?, r(*to), b.pos, *d, *block, run.rows.clone(), b.ctx)))
            }
            Op::Runs { of, tell } => p.runs(r(ADDS), r(RUNS), b.pos, *of, *tell, t),
            Op::AttendClosed { q, to, shape, pools, chosen, sinks } => p.beside(|p| {
                b.runs.iter().try_for_each(|run| {
                    let (keys, _) = run.kv()?;
                    let pools = pools.map(|k| run.kept(k)).transpose()?;
                    p.attend_closed(shape, r(*q), keys, pools, chosen.then(|| r(ADDS)), sinks, r(*to), b.pos, run.rows.clone(), b.ctx)
                })
            }),
            Op::Turn { x, heads, hd, r: w, at } => {
                let turn = |p: &mut Pass, rows, three| p.rope(r(*x), b.pos, &w.inv, (*heads, *hd, *at), w.dim as usize, w.style, w.af, rows, three);
                match b.runs.iter().any(|run| w.three(run, b.ctx).is_some()) {
                    false => turn(p, 0..t, None),
                    // (a sequence with pictures turns by its own positions: a launch a sequence)
                    true => p.beside(|p| b.runs.iter().try_for_each(|run| turn(p, run.rows.clone(), w.three(run, b.ctx)))),
                }
            }
            Op::Keep { k, v, kv, hd, vd } => p.beside(|p| {
                b.runs.iter().try_for_each(|run| {
                    let (kc, vc) = run.kv()?;
                    p.kv_store(r(*k), kc, b.pos, kv * hd, run.rows.clone(), b.ctx)?;
                    match vd {
                        0 => Ok(()),
                        _ => p.kv_store(r(*v), vc, b.pos, kv * vd, run.rows.clone(), b.ctx),
                    }
                })
            }),
            Op::Attend { q, to, shape, window, sinks } => p.beside(|p| {
                b.runs.iter().try_for_each(|run| {
                    let (kc, vc) = run.kv()?;
                    p.attention(r(*q), kc, vc, r(*to), b.pos, *shape, run.rows.clone(), b.ctx, *window, sinks.as_ref())
                })
            }),
            Op::Weigh { q, to, shape, sinks, rel, adds, prompt, latents } => p.beside(|p| {
                let beside = Beside {
                    sinks: sinks.as_ref().map(|s| match s {
                        In::Reg(s) => (r(*s), true),
                        In::Weight(w) => (w, false),
                    }),
                    rel: rel.as_ref().map(|(s, table)| (r(*s), table)),
                    adds: adds.map(|(s, lists)| (r(s), lists)),
                };
                b.runs.iter().try_for_each(|run| {
                    let (kc, vc) = run.kv()?;
                    let vc = if *latents { kc } else { vc };
                    let asked = Asked { rows: run.rows.clone(), pos: b.pos, ctx: b.ctx, prompt: if *prompt { run.prompt } else { 0 } };
                    p.attend(shape, r(*q), kc, vc, r(*to), &beside, &asked)
                })
            }),
            Op::Heads { h, m, from, to } => p.heads(h, m, r(*from), r(*to), t),
            Op::MixHeads { m, heads, d, from, to } => p.mix_heads(r(*from), m, r(*to), *heads, *d, t),
            Op::ByPos { by, x, heads, hd } => p.by_pos(r(*x), b.pos, by, *heads, *hd, t),
            Op::Route { bank, score, renorm, scale } => {
                p.moe_route(r(LOGITS), r(IDS), r(W), bank.experts, bank.topk, *score, *renorm, *scale, t, pairs(bank)?.1)
            }
            Op::Choose { bank, r: shape, bias, each, table } => {
                let sinks = (shape.sink > 0).then(|| (r(EVERY), r(THEIRS)));
                p.route(
                    shape,
                    r(LOGITS),
                    bias.as_deref(),
                    each.as_ref(),
                    r(IDS),
                    r(W),
                    sinks,
                    table.as_ref().map(|(w, n)| (b.token, w, *n)),
                    t,
                    bank.experts,
                    pairs(bank)?.1,
                )
            }
            Op::Plan(bank) => match pairs(bank)? {
                (n, Some(plan)) => p.moe_plan(r(bank.ids), plan, n, bank.experts),
                _ => Ok(()),
            },
            Op::Own { bank, w, eps } => p.norm_of(r(EY), w, r(bank.ids), pairs(bank)?.0, bank.width, bank.experts, *eps),
            Op::Itself { bank, from, to } => p.itself(r(*from), r(bank.w), r(bank.ids), r(*to), t, bank.width, bank.topk, bank.experts),
            Op::First { bank, from } => {
                let (n, plan) = pairs(bank)?;
                let of = Pairs { ids: r(bank.ids), plan, n, experts: bank.experts, topk: bank.topk, each: bank.topk };
                bank.held.gate_up(p, r(*from), r(GU), &of, bank.inter)
            }
            Op::Second { bank } => {
                let (n, plan) = pairs(bank)?;
                let of = Pairs { ids: r(bank.ids), plan, n, experts: bank.experts, topk: bank.topk, each: 1 };
                bank.held.down(p, r(ACT), r(EY), &of, bank.width)
            }
            Op::Halves { bank } => p.silu_halves(r(GU), r(ACT), t * bank.topk, bank.inter),
            Op::Sum { bank, shared, to } => p.moe_sum(r(EY), r(bank.w), shared.map(r), r(*to), bank.width, bank.topk, t),
            Op::Conv { c, w, bias, own, from, to, state } => {
                let own = own.map(|(o, heads)| (r(o), heads));
                p.beside(|p| b.runs.iter().try_for_each(|run| p.conv(c, r(*from), w, bias.as_ref(), own, r(*to), run.state(*state)?)))
            }
            Op::Decay { d, bound, a_log, dt, x } => p.decay(d, *bound, r(*x), a_log, dt, r(*x), t),
            Op::Delta { d, x, beta, decay, to, state } => {
                p.beside(|p| b.runs.iter().try_for_each(|run| p.delta(d, r(*x), r(*beta), r(*decay), r(*to), run.state(*state)?)))
            }
            Op::Scan { m, x, dt, dt_bias, a_log, d, to, state } => {
                p.beside(|p| b.runs.iter().try_for_each(|run| p.mamba(m, r(*x), r(*dt), dt_bias, a_log, d, r(*to), run.state(*state)?)))
            }
        }
    }
}

impl Block {
    /// The bytes its matrices hold, those it reads of another block not among them.
    pub fn bytes(&self) -> usize {
        self.ops.iter().map(Op::bytes).sum::<usize>() - self.elsewhere
    }

    pub fn cost(&self, c: &mut super::PassCost) {
        self.ops.iter().for_each(|o| o.cost(c));
    }

    /// The values a token's keys and values have.
    pub fn kv_values(&self) -> usize {
        self.kv.map_or(0, |(n, hd, vd)| n * (hd + vd))
    }

    /// The bytes its recurrent states hold.
    pub fn state_bytes(&self) -> usize {
        self.states.iter().map(|n| 4 * n).sum()
    }

    /// The bytes its index caches hold for a context of `ctx` positions, each cache's.
    pub fn index_bytes(&self, ctx: usize) -> impl Iterator<Item = usize> + '_ {
        self.index.iter().map(move |&(per, w)| 4 * ctx.div_ceil(per) * w)
    }
}

impl Scratch {
    /// The registers of passes of up to `rows` tokens through `blocks` on `d` values, `heads` of them asked for logits.
    pub fn new(gpu: &Gpu, d: usize, blocks: &[Block], around: &Around, rows: usize, heads: usize) -> Result<Scratch> {
        let mut wide = [1usize; REGS];
        [H, O].iter().for_each(|&r| wide[r] = d);
        // (the residual's rows, as many as the model's streams or its depth's sums are)
        wide[X] = d * around.rows;
        if around.enters {
            wide[ENTRY] = d;
        }
        let ops = || blocks.iter().flat_map(|b| &b.ops).chain(&around.first).chain(&around.last);
        ops().for_each(|o| o.writes(&mut |r, n| wide[r] = wide[r].max(n)));
        let pairs = ops().map(Op::pairs).max().unwrap_or(0);
        Ok(Scratch {
            rows,
            regs: wide.iter().map(|&n| gpu.buffer(4 * rows * n)).collect::<Result<_>>()?,
            last: gpu.buffer(4 * d * heads)?,
            plan: (pairs > 0).then(|| Plan::new(gpu, rows * pairs)).transpose()?,
        })
    }
}

/// A block's weights by role, each taken once: a matrix as the pack that holds it (a save's, penguin's, an MLX checkpoint's), else as the release stores it.
pub struct Roles<'a> {
    gpu: &'a Gpu,
    of: &'a [(String, Source)],
    /// The model's packs by the tensor each holds, taken from as a block's matrices are.
    packed: &'a mut HashMap<String, Lin>,
    /// The roles read as tensors.
    read: HashMap<&'a str, (Vec<usize>, Vec<f32>)>,
}

/// A role's matrix: whole, or its rows held in several, end to end.
enum Held {
    Whole(Lin),
    Parts(Vec<Lin>),
}

impl<'a> Roles<'a> {
    /// The block's roles `of`, those no pack in `packed` holds read from `src`.
    pub fn new(gpu: &'a Gpu, of: &'a [(String, Source)], packed: &'a mut HashMap<String, Lin>, src: Tensors) -> Result<Roles<'a>> {
        let mut read = HashMap::new();
        for (role, s) in of {
            let held = match s {
                Source::Tensor(_) | Source::RowsOf(..) | Source::Transposed(_) | Source::Deinterleaved(_) => {
                    member_of(s).is_some_and(|n| packed.contains_key(&*n))
                }
                Source::Rows(v) => !v.is_empty() && v.iter().all(|n| packed.contains_key(n)),
                // (experts held as stacks: a save's packs, the gate's and up's rows in one (`model::places`), or an MLX checkpoint's, a stack a matrix
                // (`MetalModel::affine_packs`); any others are read as tensors)
                Source::Experts(v) => v.first().is_some_and(|e| stacks_of(packed, e).is_some()),
            };
            if !held {
                read.insert(role.as_str(), crate::runtime::reference::model::load(src, role, s)?);
            }
        }
        Ok(Roles { gpu, of, packed, read })
    }

    fn source(&self, role: &str) -> Option<&'a Source> {
        self.of.iter().find(|(r, _)| r == role).map(|(_, s)| s)
    }

    fn has(&self, role: &str) -> bool {
        self.source(role).is_some()
    }

    /// Whether the block has the product `role`, whole or as a pair of a lower rank.
    fn has_product(&self, role: &str) -> bool {
        self.has(role) || (self.has(&format!("{role}_a")) && self.has(&format!("{role}_b")))
    }

    /// The outputs of the matrix `role` on `cols` inputs, in whichever form it is held (0: none).
    fn rows(&self, role: &str, cols: usize) -> usize {
        let of = |n: &str| self.packed.get(n).map_or(0, Lin::rows);
        match (self.read.get(role), self.source(role)) {
            (Some((s, _)), _) => s.iter().product::<usize>() / cols.max(1),
            (None, Some(Source::Rows(v))) => v.iter().map(|n| of(n)).sum(),
            (None, Some(Source::RowsOf(_, r))) => r.iter().map(|(a, b)| b.saturating_sub(*a)).sum(),
            (None, Some(s)) => member_of(s).map_or(0, |n| of(&n)),
            (None, None) => 0,
        }
    }

    /// The outputs of the product `role` (`has_product`).
    fn outputs(&self, role: &str, cols: usize) -> usize {
        if self.has(role) {
            return self.rows(role, cols);
        }
        let rank = self.rows(&format!("{role}_a"), cols);
        self.rows(&format!("{role}_b"), rank)
    }

    /// The matrix `role`, held to [rows, cols] and, of a pack, to whole row blocks of it.
    fn matrix(&mut self, role: &str, rows: usize, cols: usize) -> Result<Held> {
        if let Some((s, v)) = self.read.remove(role) {
            if s.iter().product::<usize>() != rows * cols {
                return err(format!("{role}: {s:?}, not [{rows}, {cols}]"));
            }
            return Ok(Held::Whole(Lin::Dense(Mat::new(self.gpu, rows, cols, &v)?)));
        }
        let whole = |name: &str, l: Lin| -> Result<Lin> {
            match &l {
                Lin::Packed { row0, rows, .. } if row0 % 64 != 0 || rows % 64 != 0 => {
                    err(format!("{name}: rows {row0} to {} of its pack, not whole row blocks of 64", row0 + rows))
                }
                l if l.cols() != cols => err(format!("{name}: a pack of [{}, {}], not of {cols} columns", l.rows(), l.cols())),
                _ => Ok(l),
            }
        };
        let mut lins = Vec::new();
        match self.source(role) {
            Some(s @ (Source::Tensor(_) | Source::Transposed(_) | Source::Deinterleaved(_))) => {
                let n = member_of(s).unwrap_or_default();
                lins.push(whole(&n, self.packed.remove(&*n).ok_or_else(|| Error(format!("{n}: a pack taken twice")))?)?);
            }
            Some(Source::Rows(v)) => {
                for n in v {
                    lins.push(whole(n, self.packed.remove(n).ok_or_else(|| Error(format!("{n}: a pack taken twice")))?)?);
                }
            }
            // (rows of a packed matrix: a shared expert's gate and up, one stored matrix; whole row blocks)
            Some(Source::RowsOf(n, ranges)) => {
                let Some(Lin::Packed { m, row0, rows }) = self.packed.get(n) else { return err(format!("{n}: rows of a matrix that is no pack")) };
                for &(a, b) in ranges {
                    if a > b || b > *rows || a % 64 != 0 || b % 64 != 0 {
                        return err(format!("{n}: rows {a} to {b} of a pack of {rows}, not whole row blocks of 64 inside it"));
                    }
                    lins.push(whole(n, Lin::Packed { m: m.clone(), row0: row0 + a, rows: b - a })?);
                }
            }
            _ => return err(format!("no weight for role {role}")),
        }
        // (rows that follow one another in one pack are one matrix)
        let mut out: Vec<Lin> = Vec::new();
        for l in lins {
            match (out.last_mut(), l) {
                (Some(Lin::Packed { m, row0, rows }), Lin::Packed { m: n, row0: at, rows: more }) if Arc::ptr_eq(m, &n) && *row0 + *rows == at => *rows += more,
                (_, l) => out.push(l),
            }
        }
        let held: usize = out.iter().map(Lin::rows).sum();
        if held != rows {
            return err(format!("{role}: a pack of [{held}, {cols}], not [{rows}, {cols}]"));
        }
        Ok(match out.len() {
            1 => Held::Whole(out.remove(0)),
            _ => Held::Parts(out),
        })
    }

    /// The values of the vector `role` where the block has it.
    fn opt(&mut self, role: &str) -> Option<Vec<f32>> {
        self.read.remove(role).map(|x| x.1)
    }

    /// The `n` values of the vector `role`.
    fn vector(&mut self, role: &str, n: usize) -> Result<Vec<f32>> {
        match self.opt(role) {
            Some(v) if v.len() == n => Ok(v),
            Some(v) => err(format!("{role}: {} values, not {n}", v.len())),
            None => err(format!("no weight for role {role}")),
        }
    }

    fn upload(&mut self, role: &str, n: usize) -> Result<Buf> {
        let v = self.vector(role, n)?;
        self.gpu.upload(&v)
    }

    /// The matrix `role` of [rows, cols] whole and dense, whatever holds it.
    fn dense(&mut self, role: &str, rows: usize, cols: usize) -> Result<Arc<Mat>> {
        let gpu = self.gpu;
        match self.matrix(role, rows, cols)? {
            Held::Whole(m) => Ok(Arc::new(m.decoded(gpu).map_err(|e| e.context(role))?)),
            Held::Parts(_) => err(format!("{role}: held in several packs")),
        }
    }

    /// The matrix `role` as a reader that holds it in bf16 has it, where it is read from the release's tensors.
    fn round(&mut self, role: &str) {
        if let Some((_, v)) = self.read.get_mut(role) {
            v.iter_mut().for_each(|x| *x = crate::runtime::reference::bf16(*x));
        }
    }

    /// The stacks of every expert's matrices of `role`, `experts` of them.
    fn experts(&mut self, role: &str, experts: usize) -> Result<Vec<Lin>> {
        let first = match self.source(role) {
            Some(Source::Experts(v)) => v.first(),
            _ => None,
        };
        if let Some(names) = first.and_then(|e| stacks_of(self.packed, e)) {
            return Ok(names.iter().filter_map(|n| self.packed.remove(n)).collect());
        }
        // (as the release stores them, 16-bit: [experts, rows, columns])
        let (s, v) = self.read.remove(role).ok_or_else(|| Error(format!("no weight for role {role}")))?;
        match s[..] {
            [e, rows, cols] if e == experts => Ok(vec![Lin::Dense(Mat::new(self.gpu, e * rows, cols, &v)?)]),
            _ => err(format!("{role}: {s:?}, where the matrices of {experts} experts are stacked")),
        }
    }
}

/// What a pass runs before its first block, once the residual is the tokens' scaled rows of the embedding, and after its last, before the final norm, which
/// then reads the register `end`: what a model makes of its embedding for its layers to read, and of its last residual for its head.
pub struct Around {
    pub first: Vec<Op>,
    pub last: Vec<Op>,
    pub end: Reg,
    /// The rows a token's residual has in X.
    pub rows: usize,
    /// A looped run keeps its normed entry through a pass (`ENTRY`).
    pub enters: bool,
}

impl Around {
    /// The bytes its matrices hold.
    pub fn bytes(&self) -> usize {
        self.first.iter().chain(&self.last).map(Op::bytes).sum()
    }

    pub fn cost(&self, c: &mut super::PassCost) {
        self.first.iter().chain(&self.last).for_each(|o| o.cost(c));
    }

    /// Whether a pass's layers read more than a residual of one row a token: what is made at the embedding, several rows, the tokens themselves, the choice of
    /// the layer before. Such a model runs whole, not in stages.
    pub fn beside(m: &kinds::ModelDesc) -> bool {
        let own = |b: &kinds::Block| match &b.body {
            Body::Mixer(Mixer::Attention(a)) => a.v_res,
            Body::Mixer(Mixer::Mla(a)) => a.indexer.as_ref().is_some_and(|i| i.shared),
            Body::Ngram(_) => true,
            _ => false,
        };
        m.embed.per_layer.is_some() || m.embed.ngram.is_some() || Many::of(m, 0) != Many::One || m.blocks.iter().any(own)
    }

    /// Those of the model `m`, its own weights by role `r` (`Described::extra`); `embeds`, `ends`: whether the layers held begin at the embedding and end
    /// at the head.
    pub fn of(m: &kinds::ModelDesc, r: Roles, embeds: bool, ends: bool) -> Result<Around> {
        let d = m.hidden;
        let mut k = Make::new(d, r, Place { rows: Many::of(m, m.blocks.len()), ..Place::default() });
        if embeds {
            if let Some(g) = &m.embed.ngram {
                k.averaged(g.tables(), crate::runtime::reference::bf16(m.embed.scale))?;
            }
            if let Some(n) = &m.embed.norm {
                k.norm(n, "embed_norm", X, X)?;
            }
            if m.blocks.iter().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.v_res)) {
                k.ops.push(Op::Part { from: (X, d, 0), to: (SOURCE, d, 0), many: 1, wide: d });
            }
            if let Some(l) = &m.embed.per_layer {
                k.layered(l, m.embed.scale)?;
            }
            k.spread(m)?;
        }
        let first = std::mem::take(&mut k.ops);
        let end = if ends { k.collapse(m)? } else { X };
        Ok(Around { first, last: k.ops, end, rows: Many::of(m, m.blocks.len()).rows(), enters: false })
    }
}

/// The rows a token's residual has, end to end in X: one; a stream each; or the sums of the depth's groups of layers, `room` of them in the whole model and
/// `held` of them at a block, the last the group's that is open.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Many {
    #[default]
    One,
    Streams(usize),
    Sums {
        room: usize,
        held: usize,
    },
}

impl Many {
    /// Those of the model `m` where its block `at` begins.
    pub fn of(m: &kinds::ModelDesc, at: usize) -> Many {
        let starts = |b: &[kinds::Block]| b.iter().filter(|b| matches!(b.residual, Residual::DepthMix(DepthMixP { starts: true, .. }))).count();
        if m.blocks.iter().any(|b| matches!(b.residual, Residual::DepthMix(_))) {
            return Many::Sums { room: 1 + starts(&m.blocks), held: 1 + starts(&m.blocks[..at]) };
        }
        let streams = m.blocks.iter().any(|b| matches!(b.residual, Residual::Streams(_) | Residual::GatedStreams(_)));
        match m.embed.streams {
            0 | 1 if !streams => Many::One,
            n => Many::Streams(n.max(1)),
        }
    }

    fn rows(self) -> usize {
        match self {
            Many::One => 1,
            Many::Streams(n) => n,
            Many::Sums { room, .. } => room,
        }
    }
}

/// What a block is told of the model around it: whether the block before it is a parallel one, whose normed input is this one's too, and the inputs a layer
/// has of its own (how many layers', of how many values); the residual's rows a token; the positions a sequence may have; the
/// choice of the latent attention before it (its lists, and the positions a pool has).
#[derive(Clone, Copy, Default)]
pub struct Place {
    pub after_parallel: bool,
    pub layered: (usize, usize),
    pub rows: Many,
    pub ctx: usize,
    pub lent: Option<(usize, usize)>,
    /// A later block reads this one's normed input (`Moe::input_of`).
    pub lends: bool,
    /// Of a compressed attention that reads another's closed pools: where that block keeps them (`Block::pools`).
    pub pools: Option<(usize, Option<usize>)>,
    /// Of one that reads another's choice, or chooses in the runs another left: that choice is in its register;
    /// the runs are, of so many pools of so many positions.
    pub chosen: bool,
    pub runs: Option<(usize, usize)>,
}

/// The block `b` of a model on `d` values, its weights `r`, as a pass runs it; `bank`: the router and the experts of the block whose it reads
/// (`Moe::experts_from`).
pub fn lower(d: usize, b: &kinds::Block, at: Place, r: Roles, bank: Option<&Shared>) -> Result<Block> {
    let mut m = Make { bank, ..Make::new(d, r, at) };
    let mut h = match &b.body {
        Body::Ffn(Ffn::Moe(Moe { input_of: Some(_), .. })) => LENT,
        _ => m.input(b)?,
    };
    if at.lends {
        m.ops.push(Op::Part { from: (h, d, 0), to: (LENT, d, 0), many: 1, wide: d });
    }
    if b.residual == Residual::Parallel && h == X {
        // (the next block reads this one's input, which the residual no longer is by then)
        m.ops.push(Op::Part { from: (X, d, 0), to: (H, d, 0), many: 1, wide: d });
        h = H;
    }
    let mut o = match &b.body {
        Body::PerLayer(x) => m.per_layer(x, at.layered)?,
        Body::Mixer(Mixer::Attention(a)) => m.attention(a, h)?,
        Body::Mixer(Mixer::Mla(a)) => m.latent(a, h)?,
        Body::Mixer(Mixer::Compressed(c)) => m.compressed(c, h)?,
        Body::Mixer(Mixer::Linear(l)) => m.linear(l, h)?,
        Body::Mixer(Mixer::Mamba2(x)) => m.mamba(x, h)?,
        Body::Mixer(Mixer::ShortConv(c)) => m.short_conv(c, h)?,
        Body::Ffn(Ffn::Mlp(x)) => {
            m.mlp(x, "", h, O)?;
            m.out_conv(x.conv, O)?
        }
        Body::Ffn(Ffn::Moe(x)) => {
            m.moe(x, h)?;
            m.out_conv(x.conv, O)?
        }
        Body::Ngram(n) => m.memory(n, h)?,
    };
    if let Some(n) = &b.norm_out {
        o = m.norm(n, "norm_out", o, o)?;
    }
    m.residual(b, h, o)?;
    Ok(Block {
        ops: m.ops,
        kv: m.kv,
        kv_from: m.kv_from,
        states: m.states,
        index: m.index,
        index_from: m.index_from,
        pools: m.pools,
        shared: m.shared,
        elsewhere: m.elsewhere,
    })
}

/// A block's launches being made.
struct Make<'a> {
    d: usize,
    r: Roles<'a>,
    at: Place,
    ops: Vec<Op>,
    kv: Option<(usize, usize, usize)>,
    kv_from: Option<usize>,
    states: Vec<usize>,
    index: Vec<(usize, usize)>,
    index_from: Option<usize>,
    pools: Option<(usize, Option<usize>)>,
    bank: Option<&'a Shared>,
    shared: Option<Shared>,
    elsewhere: usize,
}

/// A product to make: its role, its outputs and inputs, the register it reads and the one it writes.
type Prod<'s> = (&'s str, usize, usize, Reg, Reg);

impl<'a> Make<'a> {
    fn new(d: usize, r: Roles<'a>, at: Place) -> Make<'a> {
        Make {
            d,
            r,
            at,
            ops: Vec::new(),
            kv: None,
            kv_from: None,
            states: Vec::new(),
            index: Vec::new(),
            index_from: None,
            pools: None,
            bank: None,
            shared: None,
            elsewhere: 0,
        }
    }

    fn beside(&mut self, mut v: Vec<Op>) {
        match v.len() {
            0 => {}
            1 => self.ops.extend(v.pop()),
            _ => self.ops.push(Op::Beside(v)),
        }
    }

    fn state(&mut self, values: usize) -> usize {
        self.states.push(values);
        self.states.len() - 1
    }

    /// An index cache of `w` values a row, a row for each `per` positions.
    fn cache(&mut self, per: usize, w: usize) -> usize {
        self.index.push((per, w));
        self.index.len() - 1
    }

    /// The products `of`, each its matrix or its pair of a lower rank, plus its bias where it has one.
    fn products(&mut self, of: &[Prod]) -> Result<()> {
        let (mut first, mut second, mut biases, mut temp) = (Vec::new(), Vec::new(), Vec::new(), TEMPS);
        let mut next = || {
            temp += 1;
            if temp > TEMPS_END {
                err("more products at once than a pass has registers for")
            } else {
                Ok(temp - 1)
            }
        };
        for &(role, rows, cols, from, to) in of {
            let (rank, a, b) = (self.r.rows(&format!("{role}_a"), cols), format!("{role}_a"), format!("{role}_b"));
            let (from, last) = match self.r.has(role) {
                true => (from, role.to_string()),
                false => {
                    let mid = next()?;
                    match self.r.matrix(&a, rank, cols).map_err(|_| Error(format!("no weight for role {role}")))? {
                        Held::Whole(m) => first.push(Op::Product { m: Arc::new(m), from, to: mid }),
                        Held::Parts(_) => return err(format!("{a}: held in several packs")),
                    }
                    (mid, b)
                }
            };
            let paired = last != role;
            let cols = if paired { rank } else { cols };
            match self.r.matrix(&last, rows, cols)? {
                Held::Whole(m) => (if paired { &mut second } else { &mut first }).push(Op::Product { m: Arc::new(m), from, to }),
                Held::Parts(_) if paired => return err(format!("{last}: held in several packs")),
                Held::Parts(v) => {
                    let mut at = 0;
                    for m in v {
                        let (mid, wide) = (next()?, m.rows());
                        first.push(Op::Product { m: Arc::new(m), from, to: mid });
                        second.push(Op::Part { from: (mid, wide, 0), to: (to, rows, at), many: 1, wide });
                        at += wide;
                    }
                }
            }
            if self.r.has(&format!("{role}_bias")) {
                let w = self.r.upload(&format!("{role}_bias"), rows)?;
                biases.push(Op::Map { m: Map::plain(With::Plus, 1, rows), a: In::Weight(w), b: Some(to), to, n: rows });
            }
        }
        [first, second, biases].into_iter().for_each(|v| self.beside(v));
        Ok(())
    }

    /// The norm `n` of role `role` of the rows of `from` into `to`, with its gate where it has one; the register that holds its value (none: `from` as it is).
    fn norm(&mut self, n: &Norm, role: &str, from: Reg, to: Reg) -> Result<Reg> {
        if n.kind == NormKind::Identity && n.weight == NormWeight::None {
            return Ok(from);
        }
        let d = self.d;
        let (w, b) = (self.r.opt(role), self.r.opt(&format!("{role}_bias")));
        let gated = n.kind == NormKind::GatedRms;
        let plain = if gated { Norm { kind: NormKind::Rms, ..*n } } else { *n };
        let w = NormW::new(self.r.gpu, &plain, w, b, d, 1, d).map_err(|e| e.context(role))?;
        self.ops.push(Op::Norm { n: w, from, to });
        if gated {
            // (y sigmoid(up silu(down y)))
            let (down, up) = (format!("{role}_gate_down"), format!("{role}_gate_up"));
            let rank = self.r.outputs(&down, d);
            self.products(&[(&down, rank, d, to, G)])?;
            self.map(Map::alone(Through::of(Act::Silu, None)?, 0, 1.0), G, None, G, rank);
            self.products(&[(&up, d, rank, G, U)])?;
            self.map(Map::gated(Act::Sigmoid, None, 0)?, U, Some(to), to, d);
        }
        Ok(to)
    }

    fn map(&mut self, m: Map, a: Reg, b: Option<Reg>, to: Reg, n: usize) {
        self.ops.push(Op::Map { m, a: In::Reg(a), b, to, n });
    }

    /// The block's normed input, made of the residual's rows as its rule reads them; the register that holds it.
    fn input(&mut self, b: &kinds::Block) -> Result<Reg> {
        let (d, many) = (self.d, self.at.rows);
        match (&b.residual, many) {
            // (an n-gram memory reads every stream, each normed by its own part of the weight, and adds to each)
            (Residual::Add, Many::One | Many::Streams(_)) if matches!(b.body, Body::Ngram(_)) => {
                let (n, w) = (many.rows(), self.r.opt("norm_in"));
                self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, &b.norm_in, w, None, d, n, n * d).map_err(|e| e.context("norm_in"))?, from: X, to: H });
                Ok(H)
            }
            (Residual::Streams(s), Many::Streams(n)) if s.streams == n => {
                let (shape, wide) = (weigh_shape(s), n * d);
                self.ops.push(Op::Norm { n: NormW::flat(self.r.gpu, wide, s.norm_eps, s.eps_outside)?, from: X, to: NORMED });
                self.products(&[("hc_fn", shape.each(), wide, NORMED, G)])?;
                let (base, scale) = (self.r.upload("hc_base", shape.each())?, self.r.upload("hc_scale", if s.apart.is_some() { 2 } else { 3 })?);
                self.ops.push(Op::Weights { s: shape, base, scale, from: G });
                let w = if s.lagged { (BEFORE, n, 0) } else { (WEIGHTS, shape.each(), 0) };
                self.ops.push(Op::Into { r: Rows { d, rows: n, from: wide }, w: Some(w), from: X, to: H, by: 1.0 });
                if s.lagged {
                    self.ops.push(Op::Part { from: (WEIGHTS, shape.each(), 0), to: (BEFORE, n, 0), many: 1, wide: n });
                }
                self.norm(&b.norm_in, "norm_in", H, H)
            }
            // (the gated residuals take the block's norm on each stream, before the mix)
            (Residual::GatedStreams(g), Many::Streams(n)) if g.streams == n => {
                self.gated_in(n, &b.norm_in, "norm_in", ("mix_down", "mix_up"), H)?;
                self.products(&[("inject", n, n * d, NORMED, WEIGHTS)])?;
                self.map(Map::alone(Through::of(Act::Sigmoid, None)?, 0, 2.0), WEIGHTS, None, WEIGHTS, n);
                Ok(H)
            }
            (Residual::DepthMix(p), Many::Sums { room, held }) => {
                let own = matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.kv_in);
                let regs: &[(Reg, &str)] = match (p.queries, own) {
                    (3, true) => &[(H, "norm_in"), (HK, "k_in_norm"), (HV, "v_in_norm")],
                    (0 | 1, false) => &[(H, "norm_in")],
                    _ => return err(format!("{} mixes of the depth's sums into a block with inputs of its keys' and values' own: {own}", p.queries)),
                };
                if held == 1 {
                    // (the embedding itself, before any group of layers closes)
                    let part = |&(to, _): &(Reg, &str)| Op::Part { from: (X, room * d, 0), to: (to, d, 0), many: 1, wide: d };
                    self.beside(regs.iter().map(part).collect());
                } else {
                    let q = match p.normed {
                        true => self.r.vector("mix_query", regs.len() * d)?,
                        false => times(&self.r.vector("mix_norm", d)?, &self.r.vector("mix_proj", d)?),
                    };
                    for (q, &(to, _)) in q.chunks(d).zip(regs) {
                        self.mix_sums(q, p.normed, b.norm_in.eps, (room, held), to)?;
                    }
                }
                for &(x, role) in regs {
                    self.norm(&b.norm_in, role, x, x)?;
                }
                Ok(H)
            }
            (Residual::Streams(_) | Residual::GatedStreams(_) | Residual::DepthMix(_), _) | (_, Many::Streams(_) | Many::Sums { .. }) => {
                err("a block whose residual has other rows than its model's")
            }
            _ => self.norm(&b.norm_in, "norm_in", if self.at.after_parallel { H } else { X }, H),
        }
    }

    /// The gated residuals' mix of `n` streams into `to`: each stream normed by its part of the weight `role` and taken over n (which NORMED holds after), then
    /// the sum of the streams, each value times its gate, sigmoid(up silu(down of them all)).
    fn gated_in(&mut self, n: usize, norm: &Norm, role: &str, (down, up): (&str, &str), to: Reg) -> Result<()> {
        let (d, wide, w) = (self.d, n * self.d, self.r.opt(role));
        self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, norm, w, None, d, n, wide).map_err(|e| e.context(role))?, from: X, to: NORMED });
        self.map(Map::alone(Through::ITSELF, 0, 1.0 / n as f32), NORMED, None, NORMED, wide);
        let rank = self.r.outputs(down, wide);
        self.products(&[(down, rank, wide, NORMED, G)])?;
        self.map(Map::alone(Through::of(Act::Silu, None)?, 0, 1.0), G, None, G, rank);
        self.products(&[(up, wide, rank, G, U)])?;
        self.map(Map::gated(Act::Sigmoid, None, 0)?, U, Some(NORMED), U, wide);
        self.ops.push(Op::Into { r: Rows { d, rows: n, from: wide }, w: None, from: U, to, by: 1.0 });
        Ok(())
    }

    /// The mix of the first `held` of the residual's `room` sums by the query `q` into `to`: their softmax by the query against each sum over its root mean
    /// square, weighing the sums as they are, or (`normed`) as they are over it, the scores then over the root of the width.
    fn mix_sums(&mut self, q: &[f32], normed: bool, eps: f32, (room, held): (usize, usize), to: Reg) -> Result<()> {
        use crate::runtime::reference::Libm;
        let d = self.d;
        let (eps, by) = if normed { (kinds::NORMED_MIX_EPS, (d as f32).lpowf(-0.5)) } else { (eps, 1.0) };
        self.ops.push(Op::Depth { s: DepthShape { d, sums: held, room, normed, eps, by }, q: self.r.gpu.upload(q)? });
        self.ops.push(Op::Into { r: Rows { d, rows: held, from: room * d }, w: Some((WEIGHTS, held, 0)), from: X, to, by: 1.0 });
        Ok(())
    }

    /// The embedding's row of each token in X made the residual's rows: every stream's, or the depth's first sum.
    fn spread(&mut self, m: &kinds::ModelDesc) -> Result<()> {
        let d = self.d;
        let (wide, copies) = match self.at.rows {
            Many::One => return Ok(()),
            Many::Streams(n) => (n * d, n),
            Many::Sums { room, .. } => (room * d, 1),
        };
        self.ops.push(Op::Part { from: (X, d, 0), to: (H, d, 0), many: 1, wide: d });
        self.beside((0..copies).map(|s| Op::Part { from: (H, d, 0), to: (X, wide, s * d), many: 1, wide: d }).collect());
        if m.blocks.iter().any(|b| matches!(b.residual, Residual::Streams(StreamsP { lagged: true, .. }))) {
            // (before the first block no weights were left: the first stream alone)
            let one: Vec<f32> = (0..copies).map(|s| if s == 0 { 1.0 } else { 0.0 }).collect();
            self.ops.push(Op::Map { m: Map::alone(Through::ITSELF, copies, 1.0), a: In::Weight(self.r.gpu.upload(&one)?), b: None, to: BEFORE, n: copies });
        }
        Ok(())
    }

    /// The residual's rows of a token made the one the final norm reads (`Collapse`); the register that holds it.
    fn collapse(&mut self, m: &kinds::ModelDesc) -> Result<Reg> {
        let (d, many) = (self.d, self.at.rows);
        let n = many.rows();
        let all = Rows { d, rows: n, from: n * d };
        match (m.head.collapse, many) {
            (Collapse::None, Many::One) => return Ok(X),
            (Collapse::Mean, Many::Streams(_)) => self.ops.push(Op::Into { r: all, w: None, from: X, to: TOP, by: 1.0 / n as f32 }),
            (Collapse::Weighted { eps, norm_eps }, Many::Streams(_)) => {
                let outside = m.blocks.iter().any(|b| matches!(b.residual, Residual::Streams(StreamsP { eps_outside: true, .. })));
                self.ops.push(Op::Norm { n: NormW::flat(self.r.gpu, n * d, norm_eps, outside)?, from: X, to: NORMED });
                self.products(&[("out_hc_fn", n, n * d, NORMED, G)])?;
                let (scale, base) = (self.r.vector("out_hc_scale", 1)?[0], self.r.upload("out_hc_base", n)?);
                self.map(Map::alone(Through::ITSELF, 0, scale), G, None, G, n);
                self.ops.push(Op::Map { m: Map::plain(With::Plus, 1, n), a: In::Weight(base), b: Some(G), to: G, n });
                self.map(Map::alone(Through::of(Act::Sigmoid, None)?, 0, 1.0), G, None, G, n);
                let eps = self.r.gpu.upload(&[eps])?;
                self.ops.push(Op::Map { m: Map::plain(With::Plus, n, 1), a: In::Weight(eps), b: Some(G), to: G, n });
                self.ops.push(Op::Into { r: all, w: Some((G, n, 0)), from: X, to: TOP, by: 1.0 });
            }
            (Collapse::LastPre, Many::Streams(_)) => self.ops.push(Op::Into { r: all, w: Some((BEFORE, n, 0)), from: X, to: TOP, by: 1.0 }),
            (Collapse::GatedMix, Many::Streams(_)) => self.gated_in(n, &m.final_norm, "final_norm", ("out_mix_down", "out_mix_up"), TOP)?,
            (Collapse::DepthMix, Many::Sums { room, held }) => {
                let q = times(&self.r.vector("out_mix_norm", d)?, &self.r.vector("out_mix_proj", d)?);
                self.mix_sums(&q, false, m.final_norm.eps, (room, held), TOP)?;
            }
            (Collapse::NormedMix, Many::Sums { room, held }) => {
                let q = self.r.vector("out_mix_query", d)?;
                self.mix_sums(&q, true, 0.0, (room, held), TOP)?;
            }
            (c, many) => return err(format!("a residual of {many:?} into the head by {c:?}")),
        }
        Ok(TOP)
    }

    /// The embedding's row in X (which took the factor `scale`) and a row of each of `tables` tables of the token's last ones through its projection: their mean.
    fn averaged(&mut self, tables: usize, scale: f32) -> Result<()> {
        let d = self.d;
        if tables == 0 || d % tables != 0 {
            return err(format!("an averaged n-gram embedding of {tables} tables for a width of {d}"));
        }
        self.ops.push(Op::Memo { n: d, to: MEMO });
        let h = HeadsShape { heads: tables, rows: d, at: 0, take: d, turned: false, from: d / tables, to: d };
        let m = self.r.dense("ngram_proj", tables * d, d / tables)?;
        self.ops.push(Op::Heads { h, m, from: MEMO, to: JOINT });
        self.ops.push(Op::Into { r: Rows { d, rows: tables, from: tables * d }, w: None, from: JOINT, to: G, by: scale });
        self.map(Map::plain(With::Plus, 1, 0), G, Some(X), X, d);
        self.map(Map::alone(Through::ITSELF, 0, 1.0 / (1 + tables) as f32), X, None, X, d);
        Ok(())
    }

    /// An n-gram memory's output for each of the residual's streams `h`, normed: the rows its tables hold for a token's last ones (the host's to gather), a
    /// key a stream and one value of them, the value by each stream's gate; then, where it has one, the same through a convolution a channel, added.
    fn memory(&mut self, n: &Ngram, h: Reg) -> Result<Reg> {
        let (d, s, gpu) = (self.d, n.streams, self.r.gpu);
        let (wide, tables) = (s * d, (n.order - 1) * n.heads);
        if s != self.at.rows.rows() || tables == 0 || n.dim % tables != 0 {
            return err(format!("an n-gram memory of {s} streams and {} values of {tables} tables beside a residual of {:?}", n.dim, self.at.rows));
        }
        let normed = n.form == NgramForm::EngramNormed;
        // (the normed form's rows end in whether the token adds anything: its pad does not, `memory::Memory::rows`)
        let read = n.dim + normed as usize;
        if normed {
            self.ops.push(Op::Memo { n: read, to: JOINT });
            let part = |at: usize, wide: usize, to: Reg| Op::Part { from: (JOINT, read, at), to: (to, wide, 0), many: 1, wide };
            self.ops.push(Op::Beside(vec![part(0, n.dim, MEMO), part(n.dim, 1, IG)]));
        } else {
            self.ops.push(Op::Memo { n: read, to: MEMO });
        }
        let unit = Norm { weight: NormWeight::Plain, ..Norm::rms_bare(f32::EPSILON) };
        if normed {
            let w = self.r.vector("ngram_norm", n.dim)?;
            self.ops.push(Op::Norm { n: NormW::new(gpu, &unit, Some(w), None, n.dim / tables, tables, n.dim)?, from: MEMO, to: MEMO });
        }
        if self.r.has_product("kv") {
            self.products(&[("kv", wide + d, n.dim, MEMO, JOINT)])?;
            let part = |at: usize, wide_: usize, to: Reg| Op::Part { from: (JOINT, wide + d, at), to: (to, wide_, 0), many: 1, wide: wide_ };
            self.ops.push(Op::Beside(vec![part(0, wide, K), part(wide, d, V)]));
        } else {
            self.products(&[("key", wide, n.dim, MEMO, K), ("value", d, n.dim, MEMO, V)])?;
        }
        let w = self.r.opt("norm_key");
        let mut norms = vec![Op::Norm { n: NormW::new(gpu, &n.norm, w, None, d, s, wide).map_err(|e| e.context("norm_key"))?, from: K, to: K }];
        let mut scale = None;
        if normed {
            let w = self.r.vector("value_gamma", d)?;
            norms.push(Op::Norm { n: NormW::new(gpu, &unit, Some(w), None, d, 1, d)?, from: V, to: V });
            scale = Some(self.r.upload("stream_scale", wide)?);
        }
        self.beside(norms);
        self.ops.push(Op::Recall { d, streams: s, k: K, q: h, v: V, scale, still: n.form != NgramForm::Engram, to: A });
        if n.conv > 0 && !normed {
            let w = self.r.opt("norm_conv");
            self.ops.push(Op::Norm { n: NormW::new(gpu, &n.norm, w, None, d, s, wide).map_err(|e| e.context("norm_conv"))?, from: A, to: G });
            let c = ConvShape { channels: wide, taps: n.conv, act: 2, residual: None, apart: n.dilation };
            let (w, state) = (self.r.upload("conv", wide * n.conv)?, self.state(c.state()));
            self.ops.push(Op::Conv { c, w, bias: None, own: None, from: G, to: U, state });
            self.map(Map::plain(With::Plus, 1, 0), U, Some(A), A, wide);
        }
        if normed {
            self.map(Map::plain(With::Times, wide, 0), IG, Some(A), A, wide);
        }
        Ok(A)
    }

    /// The residual rule: the block's output `o` into the residual; `h` holds the block's normed input.
    fn residual(&mut self, b: &kinds::Block, h: Reg, o: Reg) -> Result<()> {
        let d = self.d * if matches!(b.body, Body::Ngram(_)) { self.at.rows.rows() } else { 1 };
        let (keep, add, from) = match &b.residual {
            // (a parallel block's output: the next block reads this one's normed input, not the residual)
            Residual::Add | Residual::Parallel | Residual::AddScaled(_) => {
                let by = if let Residual::AddScaled(s) = b.residual { s } else { 1.0 };
                self.ops.push(Op::Add { o, by, n: d });
                return Ok(());
            }
            Residual::Mixed { keep, add } => (vec![*keep], vec![*add], X),
            Residual::AddThenScale => {
                let s = self.r.vector("res_scale", 1)?;
                (s.clone(), s, X)
            }
            Residual::Gated(g) => {
                let (a, b) = crate::runtime::reference::residual_gate_of(&self.r.vector("res_gate", d)?, *g);
                (a, b, X)
            }
            // (n + a (o - n), n the residual's norm, which is the block's normed input, and a the rate a channel)
            Residual::Lerp { scale } => {
                let rate: Vec<f32> = self.r.vector("rate", d)?.iter().map(|r| (r * scale).abs()).collect();
                (rate.iter().map(|a| 1.0 - a).collect(), rate, h)
            }
            Residual::Streams(s) => {
                let n = s.streams;
                let shape = weigh_shape(s);
                let s = Onto { d, rows: n, each: shape.each(), post: n, comb: shape.rounds.map(|_| 2 * n) };
                self.ops.push(Op::Onto { s, o });
                return Ok(());
            }
            Residual::GatedStreams(g) => {
                self.ops.push(Op::Onto { s: Onto { d, rows: g.streams, each: g.streams, post: 0, comb: None }, o });
                return Ok(());
            }
            Residual::DepthMix(p) => {
                let Many::Sums { room, held } = self.at.rows else { return err("a mix over the depth's sums where the residual is one row") };
                let to = |row: usize| (X, room * d, row * d);
                self.ops.push(match p.starts {
                    true => Op::Part { from: (o, d, 0), to: to(held), many: 1, wide: d },
                    false => Op::Plus { from: (o, d, 0), to: to(held - 1), wide: d },
                });
                return Ok(());
            }
        };
        let (a, b) = (self.r.gpu.upload(&keep)?, self.r.gpu.upload(&add)?);
        self.ops.push(Op::Mix { a, p: from, b, q: o, to: X, n: d });
        Ok(())
    }

    /// Every layer's own inputs of the tokens: their scaled rows (the residual's, `scale` in 16 bits there) through a product of the model's, each layer's
    /// part normed, and half of its energy the token's own row of a table where the model has one.
    fn layered(&mut self, l: &kinds::PerLayerIn, scale: f32) -> Result<()> {
        let (n, d) = (l.layers * l.dim, self.d);
        self.products(&[("ple_proj", n, d, X, LAYERED)])?;
        let s = (d as f32).powf(-0.5) * scale / crate::runtime::reference::bf16(scale);
        self.map(Map::alone(Through::ITSELF, 0, s), LAYERED, None, LAYERED, n);
        let w = self.r.opt("ple_norm");
        self.ops.push(Op::Norm {
            n: NormW::new(self.r.gpu, &l.norm, w, None, l.dim, l.layers, n).map_err(|e| e.context("ple_norm"))?,
            from: LAYERED,
            to: LAYERED,
        });
        if l.own {
            let Held::Whole(m) = self.r.matrix("ple_embed", l.vocab, n)? else { return err("ple_embed: held in several packs") };
            self.ops.push(Op::Look { m: m.as_embedding(self.r.gpu)?, to: LOOKED });
            let k = std::f32::consts::FRAC_1_SQRT_2;
            let (a, b) = (self.r.gpu.upload(&[k])?, self.r.gpu.upload(&[(l.dim as f32).sqrt() * k])?);
            self.ops.push(Op::Mix { a, p: LAYERED, b, q: LOOKED, to: LAYERED, n });
        }
        Ok(())
    }

    /// The branch of a layer's own input: its values through the residual's gate and back to the model's width.
    fn per_layer(&mut self, x: &kinds::PerLayer, (layers, dim): (usize, usize)) -> Result<Reg> {
        if x.layer >= layers {
            return err(format!("the own input of layer {} of {layers}", x.layer));
        }
        self.products(&[("gate", dim, self.d, X, G)])?;
        self.ops.push(Op::Part { from: (LAYERED, layers * dim, x.layer * dim), to: (U, dim, 0), many: 1, wide: dim });
        self.map(Map::gated(x.act, None, 0)?, G, Some(U), U, dim);
        self.products(&[("proj", self.d, dim, U, O)])?;
        Ok(O)
    }

    fn attention(&mut self, a: &Attn, h: Reg) -> Result<Reg> {
        let (nh, nk, hd, vd, d) = (a.heads, a.kv_heads, a.head_dim, a.v_head_dim, self.d);
        let from = a.gate.map(|g| g.from);
        // (a gate among the queries: each head's queries, then its gate, a value a channel)
        let joint = from == Some(GateFrom::InQuery);
        let mut of: Vec<Prod> = vec![("q", if joint { 2 } else { 1 } * nh * hd, d, h, if joint { JOINT } else { Q })];
        // (the keys and the values of inputs of their own, which the residual's rule made)
        let (hk, hv) = if a.kv_in { (HK, HV) } else { (h, h) };
        if a.kv_from.is_none() {
            of.push(("k", nk * hd, d, hk, K));
            if !a.k_eq_v {
                of.push(("v", nk * vd, d, hv, V));
            }
        }
        let taps = a.conv.map_or(0, |c| c.taps);
        if a.kv_dyn {
            of.extend([("k_dconv_proj", nk * taps, d, hk, KTAPS), ("v_dconv_proj", nk * taps, d, hv, VTAPS)]);
        }
        match from {
            None | Some(GateFrom::InQuery) => {}
            Some(GateFrom::Own | GateFrom::OwnBias) => of.push(("g", nh * vd, d, h, G)),
            Some(GateFrom::Head) => of.push(("g", nh, d, h, G)),
            Some(GateFrom::Latent) => return err("an output gate from a query latent, where the queries are one product of the block's input"),
        }
        if let Some(r) = &a.rel {
            of.push(("rel", nh * r.dim, d, h, REL));
        }
        if a.token_sinks {
            of.push(("sink_proj", nh, d, h, SINK));
        }
        if a.v_res {
            // (the values read the blend of the block's input and the model's value source)
            let s = crate::runtime::reference::sigmoid(self.r.vector("v_res", 1)?[0]);
            let (keep, add) = (self.r.gpu.upload(&[1.0 - s])?, self.r.gpu.upload(&[s])?);
            self.ops.push(Op::Mix { a: keep, p: SOURCE, b: add, q: h, to: TURNED, n: d });
            of.iter_mut().filter(|p| p.0 == "v").for_each(|p| p.3 = TURNED);
        }
        self.products(&of)?;
        if joint {
            let part = |at: usize, to: Reg| Op::Part { from: (JOINT, 2 * hd, at), to: (to, hd, 0), many: nh, wide: hd };
            self.ops.push(Op::Beside(vec![part(0, Q), part(hd, G)]));
        }
        if a.kv_from.is_none() && a.k_eq_v {
            self.map(Map::alone(Through::ITSELF, 0, 1.0), K, None, V, nk * hd);
        }
        let own = a.kv_from.is_none();
        let (mut kr, mut vr) = (K, V);
        if let Some(c) = a.conv.filter(|_| own) {
            // (the keys and the values each through their convolution with its residual)
            (kr, vr) = (KC, VC);
            if a.kv_dyn {
                self.conv_dynamic(&c, "k_dconv", (nk, hd), KTAPS, K, kr)?;
                self.conv_dynamic(&c, "v_dconv", (nk, vd), VTAPS, V, vr)?;
            } else {
                self.conv_residual(&c, "k_conv", nk * hd, K, kr)?;
                self.conv_residual(&c, "v_conv", nk * vd, V, vr)?;
            }
        }
        let mut norms = Vec::new();
        for (n, role, reg, many, dim) in [(&a.q_norm, "q_norm", Q, nh, hd), (&a.k_norm, "k_norm", kr, nk, hd), (&a.v_norm, "v_norm", vr, nk, vd)] {
            if let (Some(n), true) = (n, own || reg == Q) {
                let w = self.r.opt(role);
                norms.push(Op::Norm { n: NormW::new(self.r.gpu, n, w, None, dim, many, many * dim).map_err(|e| e.context(role))?, from: reg, to: reg });
            }
        }
        self.beside(norms);
        if own && a.v_scale != 1.0 {
            self.map(Map::alone(Through::ITSELF, 0, a.v_scale), vr, None, vr, nk * vd);
        }
        if let Some(c) = &a.clip {
            // (each query head and each head's relative states times their factors, then no longer than their length; the keys as they are)
            let mut times = vec![self.factors("q_scale", 1.0, Q, nh * hd)?];
            let mut clips = vec![(Q, c.qk, hd, nh)];
            if let Some(r) = &a.rel {
                times.push(self.factors("rel_scale", 1.0, REL, nh * r.dim)?);
                clips.push((REL, c.rel, r.dim, nh));
            }
            if own {
                clips.push((kr, c.qk, hd, nk));
            }
            self.beside(times);
            let gpu = self.r.gpu;
            let of = |(x, most, dim, many): (Reg, f32, usize, usize)| Ok(Op::Norm { n: NormW::clip(gpu, most, dim, many)?, from: x, to: x });
            let clips = clips.into_iter().map(of).collect::<Result<Vec<_>>>()?;
            self.beside(clips);
        }
        if let Some(r) = &a.rope {
            let w = Arc::new(rope_w(self.r.gpu, r)?);
            let mut turns = vec![Op::Turn { x: Q, heads: nh, hd, r: w.clone(), at: 0 }];
            if own {
                turns.push(Op::Turn { x: kr, heads: nk, hd, r: w, at: 0 });
            }
            self.beside(turns);
        }
        if let Some((base, power)) = a.q_pos_scale {
            self.ops.push(Op::ByPos { by: ByPos::Power { base, power }, x: Q, heads: nh, hd });
        }
        if let Some((alpha, floor)) = a.log_scale {
            self.ops.push(Op::ByPos { by: ByPos::Log { alpha, floor }, x: Q, heads: nh, hd });
        }
        if let Some(f) = a.q_chan {
            let w = self.squares("q_chan", f, Q, nh * hd)?;
            self.ops.push(w);
        }
        match a.kv_from {
            Some(j) => self.kv_from = Some(j),
            None => {
                self.kv = Some((nk, hd, vd));
                self.ops.push(Op::Keep { k: kr, v: vr, kv: nk, hd, vd });
            }
        }
        let chosen = match &a.indexer {
            Some(x) if !own || a.window.is_some() => return err(format!("an indexer {x:?} over another block's keys or within a window")),
            Some(x) => Some(self.index(x, a.rope.as_ref(), nk, h)?),
            None => None,
        };
        let sinks = if a.sinks { Some(self.r.upload("sinks", nh)?) } else { None };
        let window = match a.window {
            Some(0) => return err("a window of 0 positions"),
            Some(w) => u32::try_from(w).map_err(|_| Error(format!("a window of {w} positions")))? as usize,
            None => 0,
        };
        let plain = a.softcap.is_none() && a.rel.is_none() && !a.token_sinks && !a.prompt_kept && vd <= 256 && chosen.is_none();
        if plain {
            self.ops.push(Op::Attend { q: Q, to: A, shape: AttnShape { heads: nh, kv: nk, hd, vd, scale: a.scale }, window, sinks });
        } else {
            let shape = AttendShape {
                heads: nh,
                kv: nk,
                hd,
                vd,
                kw: nk * hd,
                vw: nk * vd,
                window,
                scale: a.scale,
                cap: a.softcap,
                rel: a.rel.map(|r| (r.dim, r.extent)),
                tau: a.log_scale.filter(|_| a.rel.is_some()),
                block: chosen.map_or(1, |c| c.1),
            };
            let rel = match &a.rel {
                Some(r) => Some((REL, self.r.upload("rel_table", r.dim * r.extent)?)),
                None => None,
            };
            let sinks = if a.token_sinks { Some(In::Reg(SINK)) } else { sinks.map(In::Weight) };
            let adds = chosen.map(|c| (ADDS, c.0));
            self.ops.push(Op::Weigh { q: Q, to: A, shape, sinks, rel, adds, prompt: a.prompt_kept, latents: false });
        }
        if let Some(f) = a.gate_scale {
            let w = self.squares("g_scale", f, G, nh * vd)?;
            self.ops.push(w);
        }
        if let Some(g) = &a.gate {
            self.out_gate(g, nh, vd, A)?;
        }
        if let Some(n) = &a.o_norm {
            self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, n, None, None, nh * vd, 1, nh * vd)?, from: A, to: A });
        }
        self.products(&[("o", d, nh * vd, A, O)])?;
        match &a.conv {
            Some(c) => {
                self.conv_residual(c, "o_conv", d, O, AFTER)?;
                Ok(AFTER)
            }
            None => Ok(O),
        }
    }

    /// The output gate `g` of `nh` heads of `vd` values in `a`, its values in G.
    fn out_gate(&mut self, g: &OutGate, nh: usize, vd: usize, a: Reg) -> Result<()> {
        if let Some(n) = &g.norm {
            self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, n, None, None, vd, nh, nh * vd)?, from: a, to: a });
        }
        if g.from == GateFrom::OwnBias {
            let w = self.r.upload("g_head_bias", nh)?;
            self.ops.push(Op::Map { m: Map::plain(With::Plus, vd, nh), a: In::Weight(w), b: Some(G), to: G, n: nh * vd });
        }
        let each = if g.from == GateFrom::Head { vd } else { 1 };
        self.map(Map { through: Through::of(g.act, None)?, ..Map::plain(With::Times, each, 0) }, G, Some(a), a, nh * vd);
        Ok(())
    }

    /// The `n` values of `x` times the weight `role`, each times `f`.
    fn factors(&mut self, role: &str, f: f32, x: Reg, n: usize) -> Result<Op> {
        let w: Vec<f32> = self.r.vector(role, n)?.iter().map(|w| w * f).collect();
        Ok(Op::Map { m: Map::plain(With::Times, 1, n), a: In::Weight(self.r.gpu.upload(&w)?), b: Some(x), to: x, n })
    }

    /// The `n` values of `x` times the square of the weight `role` times `f`.
    fn squares(&mut self, role: &str, f: f32, x: Reg, n: usize) -> Result<Op> {
        let w: Vec<f32> = self.r.vector(role, n)?.iter().map(|w| (w * f) * (w * f)).collect();
        Ok(Op::Map { m: Map::plain(With::Times, 1, n), a: In::Weight(self.r.gpu.upload(&w)?), b: Some(x), to: x, n })
    }

    /// `channels` channels of `from` through the convolution with its residual whose taps are `role`, into `to`.
    fn conv_residual(&mut self, c: &ConvRes, role: &str, channels: usize, from: Reg, to: Reg) -> Result<()> {
        let s = ConvShape { channels, taps: c.taps, act: 0, residual: Some(c.divisor(false)), apart: 1 };
        let (w, state) = (self.r.upload(role, channels * c.taps)?, self.state(s.state()));
        self.ops.push(Op::Conv { c: s, w, bias: None, own: None, from, to, state });
        Ok(())
    }

    /// The keys or the values `from` through their dynamic convolution: the static taps `role` [taps, channels], the token's own first, beside each token's taps
    /// a head in `taps`.
    fn conv_dynamic(&mut self, c: &ConvRes, role: &str, (heads, each): (usize, usize), taps: Reg, from: Reg, to: Reg) -> Result<()> {
        let (channels, k) = (heads * each, c.taps);
        let s = ConvShape { channels, taps: k, act: 0, residual: Some(c.divisor(true)), apart: 1 };
        let w = self.r.vector(role, channels * k)?;
        // (a channel's taps together, the oldest first, as the kernel reads them)
        let w: Vec<f32> = (0..channels * k).map(|i| w[(k - 1 - i % k) * channels + i / k]).collect();
        let (w, state) = (self.r.gpu.upload(&w)?, self.state(s.state()));
        self.ops.push(Op::Conv { c: s, w, bias: None, own: Some((taps, heads)), from, to, state });
        Ok(())
    }

    /// `x`'s rows, `many` a token of `dim` values, normed in place as `n` says, its weight and (a LayerNorm's) bias the roles `role` and `role`_bias.
    fn index_norm(&mut self, n: &Norm, role: &str, x: Reg, dim: usize, many: usize, to: Reg) -> Result<()> {
        let b = if n.kind == NormKind::Layer { Some(self.r.vector(&format!("{role}_bias"), dim)?) } else { None };
        let n = NormW::new(self.r.gpu, n, self.r.opt(role), b, dim, many, many * dim).map_err(|e| e.context(role))?;
        self.ops.push(Op::Norm { n, from: x, to });
        Ok(())
    }

    /// The pools' scores by the index queries, and the best of them kept, as addends; how many lists there are and the positions a pool has.
    fn choose(&mut self, s: ScoreShape, keys: usize, w: Option<Reg>, (open, near, keep): (usize, usize, usize)) -> (usize, usize) {
        self.ops.push(Op::Score { s, keys: Kept::Own(keys), w });
        self.ops.push(Op::Pick(ADDS, PickShape { lists: s.lists, pools: s.pools, block: s.block, open, near, keep }));
        (s.lists, s.block)
    }

    /// What a sparse attention's queries read, of its block's normed input `h` (the attention's keys kept already): its index queries and the token's index key,
    /// the key into its cache, the pools the run completes, their scores and the choice (`Make::choose`), a list for every head or one a key head.
    fn index(&mut self, x: &Indexer, rope: Option<&Rope>, nk: usize, h: Reg) -> Result<(usize, usize)> {
        let (n, dim, block, d, ctx) = (x.heads, x.head_dim, x.block.max(1), self.d, self.at.ctx);
        let (gpu, keep) = (self.r.gpu, x.top_k / block);
        let shape = ScoreShape { heads: n, d: dim, lists: 1, pools: ctx.div_ceil(block), block, best: false, by: 1.0 };
        if n == 0 || dim == 0 || ctx == 0 || x.shared {
            return err(format!("an attention's indexer of {n} heads of {dim} over {ctx} positions, another's choice: {}", x.shared));
        }
        match &x.form {
            IndexForm::Mean { norm } => {
                self.products(&[("index_qk", (n + 1) * dim, d, h, JOINT)])?;
                let part = |at: usize, wide: usize, to: Reg| Op::Part { from: (JOINT, (n + 1) * dim, at), to: (to, wide, 0), many: 1, wide };
                self.ops.push(Op::Beside(vec![part(0, n * dim, IQ), part(n * dim, dim, IK)]));
                self.index_norm(norm, "index_q_norm", IQ, dim, n, IQ)?;
                let r = rope.map(|r| rope_w(gpu, r)).transpose()?.map(Arc::new);
                if let Some(r) = &r {
                    self.ops.push(Op::Turn { x: IQ, heads: n, hd: dim, r: r.clone(), at: 0 });
                }
                let (keys, pools) = (self.cache(1, dim), self.cache(block, dim));
                self.ops.push(Op::KeepIndex { x: IK, to: keys, w: dim });
                let turned = r.as_ref().map_or((0, 0, 1.0), |r| (r.dim as usize, r.style, r.af));
                let s = PoolShape { d: dim, block, form: PoolForm::Mean, dim: turned.0, at: 0, style: turned.1, af: turned.2 };
                let norm = NormW::new(gpu, norm, self.r.opt("index_k_norm"), None, dim, 1, dim).map_err(|e| e.context("index_k_norm"))?;
                self.ops.push(Op::Pool { s, keys, gates: None, norm: Some(norm), rope: r, to: pools });
                Ok(self.choose(ScoreShape { by: 1.0 / (dim as f32).sqrt(), ..shape }, pools, None, (1, 0, keep)))
            }
            IndexForm::Max { norm, local } => {
                if n != nk || *local == 0 || keep < *local {
                    return err(format!("an indexer of {n} heads for {nk} key heads that keeps {local} blocks of {keep} whatever they score"));
                }
                self.products(&[("index_q", n * dim, d, h, IQ), ("index_k", dim, d, h, IK)])?;
                self.index_norm(norm, "index_q_norm", IQ, dim, n, IQ)?;
                self.index_norm(norm, "index_k_norm", IK, dim, 1, IK)?;
                if let Some(r) = rope {
                    let r = Arc::new(rope_w(gpu, r)?);
                    self.beside(vec![Op::Turn { x: IQ, heads: n, hd: dim, r: r.clone(), at: 0 }, Op::Turn { x: IK, heads: 1, hd: dim, r, at: 0 }]);
                }
                // (held as bf16, whatever the attention's own rounding)
                self.rounded(&[(IQ, n * dim), (IK, dim)]);
                let keys = self.cache(1, dim);
                self.ops.push(Op::KeepIndex { x: IK, to: keys, w: dim });
                Ok(self.choose(ScoreShape { lists: n, best: true, ..shape }, keys, None, (0, local - 1, keep - local)))
            }
            IndexForm::Regions { query, key } => {
                let Some(r) = rope.filter(|_| n % nk == 0 && x.rope > 0 && x.rope <= dim) else {
                    return err(format!("an indexer of regions of {n} heads for {nk} key heads that turns {} of {dim} channels", x.rope));
                };
                let of = [("index_q", n * dim, d, h, IQ), ("index_k", dim, d, h, IK), ("index_z", dim, d, h, IG), ("index_w", n, d, h, IW)];
                self.products(&of)?;
                self.rounded(&[(IQ, n * dim), (IK, dim), (IG, dim), (IW, n)]);
                let held = |w: Option<Vec<f32>>| w.map(|w| w.into_iter().map(crate::runtime::reference::bf16).collect::<Vec<f32>>());
                let (wq, wk) = (held(self.r.opt("index_q_norm")), held(self.r.opt("index_k_norm")));
                let bias = if key.kind == NormKind::Layer { held(Some(self.r.vector("index_k_norm_bias", dim)?)) } else { None };
                let of = [(query, wq, None, n, IQ, "index_q_norm"), (key, wk, bias, 1, IK, "index_k_norm")];
                for (norm, w, b, many, x, role) in of {
                    let n = NormW::new(gpu, norm, w, b, dim, many, many * dim).map_err(|e| e.context(role))?;
                    self.ops.push(Op::Norm { n, from: x, to: x });
                }
                self.rounded(&[(IQ, n * dim), (IK, dim)]);
                // (the indexer's own table: the attention's theta over its own channels, in halves, its cos and sin bf16)
                let own = Rope { dim: x.rope, freqs: x.rope / 2, freq_dim: x.rope, style: RopeStyle::Half, mrope: None, ..r.clone() };
                let r = Arc::new(RopeW { style: 2, ..rope_w(gpu, &own)? });
                self.beside(vec![Op::Turn { x: IQ, heads: n, hd: dim, r: r.clone(), at: 0 }, Op::Turn { x: IK, heads: 1, hd: dim, r, at: 0 }]);
                self.rounded(&[(IQ, n * dim), (IK, dim)]);
                let (keys, gates, pools) = (self.cache(1, dim), self.cache(1, dim), self.cache(block, dim));
                self.beside(vec![Op::KeepIndex { x: IK, to: keys, w: dim }, Op::KeepIndex { x: IG, to: gates, w: dim }]);
                let s = PoolShape { d: dim, block, form: PoolForm::Region, dim: 0, at: 0, style: 0, af: 1.0 };
                self.ops.push(Op::Pool { s, keys, gates: Some((gates, None)), norm: None, rope: None, to: pools });
                self.map(Map::alone(Through::E4M3, 0, 1.0), IQ, None, IQ, n * dim);
                let by = 1.0 / ((n / nk) as f32).sqrt();
                Ok(self.choose(ScoreShape { lists: nk, by, ..shape }, pools, Some(IW), (0, 0, keep)))
            }
            IndexForm::Dash(_) => err("an indexer by the entmax of its blocks"),
            IndexForm::Gated { .. } | IndexForm::Grouped { .. } => err("an indexer of a latent attention's form on an attention of keys"),
        }
    }

    /// `Make::index` of a latent attention: the index queries of its query latent, or of the block's input through a norm of their own, the heads' scores
    /// weighed by a product of that input. An indexer that shares the choice of the latent attention before it makes none: the addends are still there.
    fn index_latent(&mut self, x: &Indexer, a: &Mla, h: Reg, turns: Option<&RopeW>) -> Result<(usize, usize)> {
        let (n, dim, block, d, ctx) = (x.heads, x.head_dim, x.block.max(1), self.d, self.at.ctx);
        if x.shared {
            return match self.at.lent {
                Some(c) => Ok(c),
                None => err("a latent attention that shares the choice of one before it, and there is none"),
            };
        }
        let (gpu, keep, grouped) = (self.r.gpu, x.top_k / block, matches!(x.form, IndexForm::Grouped { .. }));
        let own = grouped && (x.q_in.is_some() || x.pos_scale || a.rope_learned || a.window.is_some());
        if n == 0 || dim == 0 || ctx == 0 || own || (a.window.is_some() && block > 1) || a.window == Some(0) {
            return err(format!("a latent attention's indexer {x:?} over {ctx} positions with a window of {:?}", a.window));
        }
        let (from, width) = match (&x.q_in, a.q_lora) {
            (Some(q), _) => {
                self.index_norm(q, "indexer_q_norm", h, d, 1, IH)?;
                (IH, d)
            }
            (None, Some(r)) => (QL, r),
            (None, None) => return err("an indexer of the query latent, where the queries have none"),
        };
        let mut of: Vec<Prod> = vec![("indexer_wq_b", n * dim, width, from, IQ), ("indexer_weights", n, d, h, IW), ("indexer_wk", dim, d, h, IK)];
        if block > 1 && !grouped {
            of.push(("indexer_pool_gate", dim, d, h, IG));
        }
        self.products(&of)?;
        // (the attention's angles, those a layer learned too; the channels they pair may be the indexer's own)
        let rope = match turns {
            _ if x.rope == 0 => None,
            Some(r) if r.dim as usize == x.rope && x.rope <= dim => {
                let style = x.rope_style.map_or(r.style, |s| (s == RopeStyle::Interleaved) as u32);
                let own = RopeW { inv: r.inv.clone(), dim: r.dim, style, af: r.af, axis: r.axis.clone() };
                Some((Arc::new(own), if x.rope_tail || grouped { dim - x.rope } else { 0 }))
            }
            r => return err(format!("an indexer that turns {} channels by a rotary of {:?}", x.rope, r.map(|r| r.dim))),
        };
        if x.pos_scale {
            let mut s = self.r.vector("indexer_scale_s", n)?;
            s.extend(self.r.vector("indexer_scale_b", n)?);
            self.ops.push(Op::ByPos { by: ByPos::Heads(gpu.upload(&s)?), x: IQ, heads: n, hd: dim });
        }
        if let Some((r, at)) = &rope {
            self.ops.push(Op::Turn { x: IQ, heads: n, hd: dim, r: r.clone(), at: *at });
        }
        let ape = if block > 1 || grouped { Some(self.r.upload("indexer_pool_ape", block * dim)?) } else { None };
        let shape =
            ScoreShape { heads: n, d: dim, lists: 1, pools: ctx.div_ceil(block), block, best: false, by: 1.0 / ((n as f32).sqrt() * (dim as f32).sqrt()) };
        match &x.form {
            IndexForm::Gated { key } => {
                self.index_norm(key, "indexer_k_norm", IK, dim, 1, IK)?;
                if let Some((r, at)) = &rope {
                    self.ops.push(Op::Turn { x: IK, heads: 1, hd: dim, r: r.clone(), at: *at });
                }
                let keys = self.cache(1, dim);
                self.ops.push(Op::KeepIndex { x: IK, to: keys, w: dim });
                let mut pools = keys;
                if block > 1 {
                    let gates = self.cache(1, dim);
                    self.ops.push(Op::KeepIndex { x: IG, to: gates, w: dim });
                    pools = self.cache(block, dim);
                    let s = PoolShape { d: dim, block, form: PoolForm::Gated, dim: 0, at: 0, style: 0, af: 1.0 };
                    self.ops.push(Op::Pool { s, keys, gates: Some((gates, ape)), norm: None, rope: None, to: pools });
                }
                Ok(self.choose(shape, pools, Some(IW), (1, a.window.unwrap_or(0), keep)))
            }
            IndexForm::Grouped { key, pool } => {
                // (a pool's gates and values are products of the tokens' normed keys)
                self.index_norm(key, "indexer_k_norm", IK, dim, 1, IK)?;
                self.products(&[("indexer_pool_gate", dim, dim, IK, IG), ("indexer_pool_value", dim, dim, IK, IH)])?;
                let (keys, gates, pools) = (self.cache(1, dim), self.cache(1, dim), self.cache(block, dim));
                self.beside(vec![Op::KeepIndex { x: IH, to: keys, w: dim }, Op::KeepIndex { x: IG, to: gates, w: dim }]);
                let w = self.r.opt("indexer_pool_norm");
                let norm = NormW::new(gpu, pool, w, None, dim, 1, dim).map_err(|e| e.context("indexer_pool_norm"))?;
                let (at, of) = rope.as_ref().map_or((0, (0, 0, 1.0)), |(r, at)| (*at, (r.dim as usize, r.style, r.af)));
                let s = PoolShape { d: dim, block, form: PoolForm::Gated, dim: of.0, at, style: of.1, af: of.2 };
                self.ops.push(Op::Pool { s, keys, gates: Some((gates, ape)), norm: Some(norm), rope: rope.map(|r| r.0), to: pools });
                Ok(self.choose(shape, pools, Some(IW), (0, 0, keep.saturating_sub(1))))
            }
            form => err(format!("an indexer of an attention's keys, {form:?}, on a latent attention")),
        }
    }

    /// The registers' values rounded to bf16, so many a token of each.
    fn rounded(&mut self, of: &[(Reg, usize)]) {
        let one = |&(x, n): &(Reg, usize)| Op::Map { m: Map::alone(Through::ROUNDED, n, 1.0), a: In::Reg(x), b: None, to: x, n };
        self.beside(of.iter().map(one).collect());
    }

    /// A latent attention, absorbed: the queries carried over to the key-value latents by the transpose of each head's part of `kv_b`, the attention over the
    /// latents a sequence keeps (with the shared key part after each), the weighed latents through the values' part of `kv_b`.
    fn latent(&mut self, a: &Mla, h: Reg) -> Result<Reg> {
        let (nh, kr, nope, rd, vd, d) = (a.heads, a.kv_lora, a.nope, a.rope_dim, a.v_dim, self.d);
        let (qw, wide) = (nope + rd, kr + rd);
        let from = a.gate.map(|g| g.from);
        let joint = from == Some(GateFrom::InQuery);
        let own = a.kv_from.is_none();
        let gpu = self.r.gpu;
        // (each head's queries, and its gate's values after them where they are one product)
        let head = qw + if joint { vd } else { 0 };
        let queries = if joint { JOINT } else { Q };
        let mut first: Vec<Prod> = Vec::new();
        match a.q_lora {
            Some(r) => first.push(("q_a", r, d, h, SH)),
            None if joint || a.q_raw || from == Some(GateFrom::Latent) => return err("a query latent's gate or raw form on queries that have no latent"),
            None => first.push(("q", nh * head, d, h, queries)),
        }
        if own {
            first.push(("kv_a", wide, d, h, K));
        }
        match from {
            Some(GateFrom::Own | GateFrom::OwnBias) => first.push(("g", nh * vd, d, h, G)),
            Some(GateFrom::Head) => first.push(("g", nh, d, h, G)),
            None | Some(GateFrom::InQuery | GateFrom::Latent) => {}
        }
        self.products(&first)?;
        let (fq, fkv) = a.lora_scales.unwrap_or((1.0, 1.0));
        if let Some(r) = a.q_lora {
            let w = self.r.opt("q_a_norm");
            self.ops.push(Op::Norm { n: NormW::new(gpu, &a.q_norm, w, None, r, 1, r).map_err(|e| e.context("q_a_norm"))?, from: SH, to: QL });
            // (a gate of the latent reads it before its factor)
            if from == Some(GateFrom::Latent) {
                self.products(&[("g", nh * vd, r, QL, G)])?;
            }
            if fq != 1.0 {
                self.map(Map::alone(Through::ITSELF, 0, fq), QL, None, QL, r);
            }
            if a.q_raw {
                let part = |from: Reg, at: usize| Op::Part { from: (from, r, 0), to: (LZ, 2 * r, at), many: 1, wide: r };
                self.ops.push(Op::Beside(vec![part(QL, 0), part(SH, r)]));
                self.products(&[("q_b", nh * head, 2 * r, LZ, queries)])?;
            } else {
                self.products(&[("q_b", nh * head, r, QL, queries)])?;
            }
        }
        if joint {
            let part = |at: usize, wide: usize, to: Reg| Op::Part { from: (JOINT, head, at), to: (to, wide, 0), many: nh, wide };
            self.ops.push(Op::Beside(vec![part(0, qw, Q), part(qw, vd, G)]));
        }
        let rope = match &a.rope {
            Some(r) if rd > 0 => {
                let (mut inv, af) = crate::runtime::reference::rope::inv_freq(r);
                if a.rope_learned {
                    let alpha = self.r.vector("rope_alpha", inv.len())?;
                    inv.iter_mut().zip(alpha).for_each(|(f, a)| *f *= a.exp());
                }
                Some(Arc::new(RopeW::new(gpu, r, &inv, af)?))
            }
            _ => None,
        };
        // (the queries' part with positions and the shared key part, each turned apart from the rest of its row)
        if rd > 0 {
            let mut apart = vec![Op::Part { from: (Q, qw, nope), to: (TURNED, rd, 0), many: nh, wide: rd }];
            if own {
                apart.push(Op::Part { from: (K, wide, kr), to: (V, rd, 0), many: 1, wide: rd });
            }
            self.beside(apart);
        }
        if own {
            let w = self.r.opt("kv_a_norm");
            let mut norms = vec![Op::Norm { n: NormW::new(gpu, &a.kv_norm, w, None, kr, 1, wide).map_err(|e| e.context("kv_a_norm"))?, from: K, to: K }];
            if let (Some(n), true) = (&a.k_rope_norm, rd > 0) {
                let w = self.r.vector("k_rope_norm", rd)?;
                norms.push(Op::Norm { n: NormW::new(gpu, n, Some(w), None, rd, 1, rd)?, from: V, to: V });
            }
            self.beside(norms);
        }
        if let Some(r) = &rope {
            let mut turns = vec![Op::Turn { x: TURNED, heads: nh, hd: rd, r: r.clone(), at: 0 }];
            if own {
                turns.push(Op::Turn { x: V, heads: 1, hd: rd, r: r.clone(), at: 0 });
            }
            self.beside(turns);
        }
        let m = self.r.dense("kv_b", nh * (nope + vd), kr)?;
        let carried = HeadsShape { heads: nh, rows: nope + vd, at: 0, take: nope, turned: true, from: qw, to: wide };
        let mut over = vec![Op::Heads { h: carried, m: m.clone(), from: Q, to: OVER }];
        if own && fkv != 1.0 {
            let w: Vec<f32> = (0..wide).map(|i| if i < kr { fkv } else { 1.0 }).collect();
            over.push(Op::Map { m: Map::plain(With::Times, 1, wide), a: In::Weight(gpu.upload(&w)?), b: Some(K), to: K, n: wide });
        }
        self.beside(over);
        if rd > 0 {
            let mut join = vec![Op::Part { from: (TURNED, rd, 0), to: (OVER, wide, kr), many: nh, wide: rd }];
            if own {
                join.push(Op::Part { from: (V, rd, 0), to: (K, wide, kr), many: 1, wide: rd });
            }
            self.beside(join);
        }
        if a.pos_scale {
            let mut s = self.r.vector("q_scale_s", nh)?;
            s.extend(self.r.vector("q_scale_b", nh)?);
            self.ops.push(Op::ByPos { by: ByPos::Heads(gpu.upload(&s)?), x: OVER, heads: nh, hd: wide });
        }
        match a.kv_from {
            Some(j) => self.kv_from = Some(j),
            None => {
                self.kv = Some((1, wide, 0));
                self.ops.push(Op::Keep { k: K, v: K, kv: 1, hd: wide, vd: 0 });
            }
        }
        let chosen = match &a.indexer {
            Some(x) => Some(self.index_latent(x, a, h, rope.as_deref())?),
            None => None,
        };
        let sinks = if a.sinks { Some(In::Weight(self.r.upload("sinks", nh)?)) } else { None };
        let shape = AttendShape {
            heads: nh,
            kv: 1,
            hd: wide,
            vd: kr,
            kw: wide,
            vw: wide,
            // (an indexer's choice has the window's positions in it)
            window: if chosen.is_some() { 0 } else { a.window.unwrap_or(0) },
            scale: a.scale,
            cap: None,
            rel: None,
            tau: None,
            block: chosen.map_or(1, |c| c.1),
        };
        self.ops.push(Op::Weigh { q: OVER, to: LZ, shape, sinks, rel: None, adds: chosen.map(|c| (ADDS, c.0)), prompt: false, latents: true });
        let values = HeadsShape { heads: nh, rows: nope + vd, at: nope, take: vd, turned: false, from: kr, to: vd };
        self.ops.push(Op::Heads { h: values, m, from: LZ, to: A });
        let mut out = A;
        if let Some(mix) = self.head_mix(nh, a.head_mix, a.mix_whole)? {
            self.ops.push(Op::MixHeads { m: mix, heads: nh, d: vd, from: A, to: AFTER });
            out = AFTER;
        }
        if let Some(g) = &a.gate {
            self.out_gate(g, nh, vd, out)?;
        }
        self.products(&[("o", d, nh * vd, out, O)])?;
        Ok(O)
    }

    /// A compressed attention (`kinds::Comp`): one key a token, its own value, over a window; the closed pools of so many tokens, each a key too, made of
    /// products of their own; an indexer that keeps the best of them; learned sinks. The heads' outputs are mixed with each other where the kind says,
    /// turned back by their position, and go through a low-rank product a group of heads, gated by the query latent where it is, and one that joins them.
    fn compressed(&mut self, c: &Comp, h: Reg) -> Result<Reg> {
        let (nh, hd, d, ctx, r) = (c.heads, c.head_dim, self.d, self.at.ctx, c.ratio);
        let (gpu, share) = (self.r.gpu, c.share.as_ref());
        let groups = c.o_groups;
        if nh == 0 || hd == 0 || groups == 0 || (nh * hd) % groups != 0 || c.window == 0 || c.rope.dim > hd || (c.overlap && r < 2) {
            return err(format!("a compressed attention of another shape than its kernels take: {c:?}"));
        }
        let source = share.and_then(|s| s.entries);
        let own = r > 0 && source.is_none();
        let halves = 1 + c.overlap as usize;
        let picks = match (&c.indexer, r) {
            (Some(x), r) if r > 0 && share.is_none_or(|s| s.picks.is_none()) => Some(x),
            _ => None,
        };
        if let Some(x) = &c.indexer {
            if x.head_dim < c.rope.dim || x.rope_style.is_some() || !matches!(x.form, IndexForm::Gated { .. }) {
                return err(format!("a compressed attention's indexer {x:?}"));
            }
        }
        // (V4.1's indexer keys are made of the pools' own keys, V4's by products of their own)
        let keyed = own && c.indexer.is_some() && self.r.has("idx_k");
        let apart = picks.filter(|_| share.is_none());
        let mut of: Vec<Prod> = vec![("q_a", c.q_lora, d, h, SH), ("kv", hd, d, h, K)];
        if own {
            of.push(("comp_kv", halves * hd, d, h, V));
            if r > 1 {
                of.push(("comp_gate", halves * hd, d, h, U));
            }
        }
        if let Some(x) = picks {
            of.push(("idx_weights", x.heads, d, h, IW));
        }
        if let Some(x) = apart {
            of.push(("idx_kv", halves * x.head_dim, d, h, IK));
            if r > 1 {
                of.push(("idx_gate", halves * x.head_dim, d, h, IG));
            }
        }
        self.products(&of)?;
        let rms = Norm::rms(c.norm_eps);
        let normed = |m: &mut Self, role: &str, n: &Norm, dim: usize| -> Result<NormW> {
            let w = m.r.opt(role);
            NormW::new(gpu, n, w, None, dim, 1, dim).map_err(|e| e.context(role))
        };
        let (nq, nk) = (normed(self, "q_a_norm", &rms, c.q_lora)?, normed(self, "kv_norm", &rms, hd)?);
        self.beside(vec![Op::Norm { n: nq, from: SH, to: QL }, Op::Norm { n: nk, from: K, to: K }]);
        let mut of: Vec<Prod> = vec![("q_b", nh * hd, c.q_lora, QL, Q)];
        if let Some(g) = &c.gate {
            if g.from != GateFrom::Latent || g.norm.is_some() {
                return err(format!("a compressed attention's gate of {g:?}"));
            }
            of.push(("g", groups * c.o_lora, c.q_lora, QL, G));
        }
        if let Some(x) = picks {
            of.push(("idx_q_b", x.heads * x.head_dim, c.q_lora, QL, IQ));
        }
        self.products(&of)?;
        if c.q_head_norm {
            self.ops.push(Op::Norm { n: NormW::new(gpu, &Norm::rms_bare(c.norm_eps), None, None, hd, nh, nh * hd)?, from: Q, to: Q });
        }
        let turn = Arc::new(rope_w(gpu, &c.rope)?);
        let mut turns =
            vec![Op::Turn { x: Q, heads: nh, hd, r: turn.clone(), at: hd - c.rope.dim }, Op::Turn { x: K, heads: 1, hd, r: turn.clone(), at: hd - c.rope.dim }];
        if let Some(x) = picks {
            turns.push(Op::Turn { x: IQ, heads: x.heads, hd: x.head_dim, r: turn.clone(), at: x.head_dim - c.rope.dim });
        }
        self.beside(turns);
        self.kv = Some((1, hd, 0));
        self.ops.push(Op::Keep { k: K, v: K, kv: 1, hd, vd: 0 });
        if own {
            let made = self.closed("comp", c, V, U, hd, &rms, &turn, keyed)?;
            let mut keys = None;
            if let (true, Some(x)) = (keyed, &c.indexer) {
                let IndexForm::Gated { key } = &x.form else { return err("a compressed attention's indexer") };
                let n = x.head_dim;
                // (a pool's key before its turn, as the token that closes it has it)
                if let Some(raw) = made.1 {
                    self.ops.push(Op::Closed { from: raw, to: IH, d: hd, block: r });
                }
                self.products(&[("idx_k", n, hd, IH, IK)])?;
                let w = normed(self, "idx_k_norm", key, n)?;
                self.ops.push(Op::Norm { n: w, from: IK, to: IK });
                keys = Some(self.turned_pools(IK, n, r, &turn));
            }
            self.pools = Some((made.0, keys));
        }
        let kept = |at: Option<usize>| at.map(|i| if own { Kept::Own(i) } else { Kept::Other(i) });
        let held = if own { self.pools } else { self.at.pools };
        if r > 0 && held.is_none() {
            return err(format!("the closed pools of block {source:?}, which a compressed attention reads and that block has not"));
        }
        self.index_from = source.filter(|_| r > 0);
        let mut chosen = r > 0 && self.at.chosen;
        if share.is_some_and(|s| s.picks.is_some()) != self.at.chosen {
            return err("a compressed attention that reads another's choice, and it is not the last made before it");
        }
        if let Some(x) = picks {
            let (n, pools) = (x.head_dim, ctx.div_ceil(r));
            let keys = match apart {
                Some(_) => {
                    let IndexForm::Gated { key } = &x.form else { return err("a compressed attention's indexer") };
                    Some(Kept::Own(self.closed("idx", c, IK, IG, n, key, &turn, false)?.0))
                }
                None => kept(held.and_then(|p| p.1)),
            };
            let Some(keys) = keys else { return err("an indexer of closed pools with no keys of them") };
            let by = (n as f32).powf(-0.5) * (x.heads as f32).powf(-0.5);
            self.ops.push(Op::Score { s: ScoreShape { heads: x.heads, d: n, lists: 1, pools, block: r, best: false, by }, keys, w: Some(IW) });
            match share.map(|s| (s.publish, s.candidates)) {
                // (the runs left to the ones after it: the newest, and the best of the others)
                Some((Some((each, top)), _)) if each > 0 && top > 0 => {
                    self.ops.push(Op::Runs { of: (pools, r, each), tell: false });
                    let s = PickShape { lists: 1, pools: pools.div_ceil(each), block: r * each, open: 1 + r * (each - 1), near: 0, keep: top };
                    self.ops.push(Op::Pick(RUNS, s));
                }
                Some((None, Some(b))) => match self.at.runs {
                    Some((of, each)) if of == r => self.ops.push(Op::Runs { of: (pools, r, each), tell: true }),
                    _ => return err(format!("a compressed attention that chooses in the runs of block {b}, which left none of its pools")),
                },
                None | Some((None, None)) => {}
                Some(p) => return err(format!("a compressed attention that leaves the runs {p:?}")),
            }
            self.ops.push(Op::Pick(ADDS, PickShape { lists: 1, pools, block: r, open: 1, near: 0, keep: x.top_k }));
            chosen = true;
        }
        let sinks = self.r.upload("sinks", nh)?;
        let shape = ClosedShape { heads: nh, d: hd, window: c.window, block: r, scale: (hd as f32).powf(-0.5) };
        self.ops.push(Op::AttendClosed { q: Q, to: A, shape, pools: held.filter(|_| r > 0).and_then(|p| kept(Some(p.0))), chosen, sinks });
        let mut out = A;
        if let Some(mix) = self.head_mix(nh, c.head_mix, c.mix_whole)? {
            self.ops.push(Op::MixHeads { m: mix, heads: nh, d: hd, from: A, to: AFTER });
            out = AFTER;
        }
        let (inv, af) = crate::runtime::reference::rope::inv_freq(&c.rope);
        let back =
            RopeW { inv: Arc::new(gpu.upload(&inv.iter().map(|f| -f).collect::<Vec<f32>>())?), dim: turn.dim, style: turn.style, af, axis: turn.axis.clone() };
        self.ops.push(Op::Turn { x: out, heads: nh, hd, r: Arc::new(back), at: hd - c.rope.dim });
        let (wide, low) = (nh * hd / groups, groups * c.o_lora);
        let m = self.r.dense("o_a", low, wide)?;
        self.ops.push(Op::Heads {
            h: HeadsShape { heads: groups, rows: c.o_lora, at: 0, take: c.o_lora, turned: false, from: wide, to: c.o_lora },
            m,
            from: out,
            to: JOINT,
        });
        if let Some(g) = &c.gate {
            self.map(Map { through: Through::of(g.act, None)?, ..Map::plain(With::Times, 1, 0) }, G, Some(JOINT), JOINT, low);
        }
        self.products(&[("o_b", d, low, JOINT, O)])?;
        Ok(O)
    }

    /// The keys of a compressed attention's closed pools into an index cache, of the products `kv` and `gate` of its tokens (`pre`: the attention's own or its
    /// indexer's), `d` values each: weighed by their gates, normed by `norm`, turned to their pool's first position. The cache; and, where `raw`, the one of
    /// the keys before their turn, which pools of one token have in IH instead.
    #[allow(clippy::too_many_arguments)]
    fn closed(&mut self, pre: &str, c: &Comp, kv: Reg, gate: Reg, d: usize, norm: &Norm, turn: &Arc<RopeW>, raw: bool) -> Result<(usize, Option<usize>)> {
        let (r, role) = (c.ratio, format!("{pre}_norm"));
        let w = self.r.opt(&role);
        let made = |k: &Self, w: Option<Vec<f32>>| NormW::new(k.r.gpu, norm, w, None, d, 1, d).map_err(|e| e.context(&role));
        if r == 1 {
            let n = made(self, w)?;
            self.ops.push(Op::Norm { n, from: kv, to: kv });
            if raw {
                self.ops.push(Op::Part { from: (kv, d, 0), to: (IH, d, 0), many: 1, wide: d });
            }
            return Ok((self.turned_pools(kv, d, 1, turn), None));
        }
        let wide = d * (1 + c.overlap as usize);
        let (keys, gates) = (self.cache(1, wide), self.cache(1, wide));
        self.beside(vec![Op::KeepIndex { x: kv, to: keys, w: wide }, Op::KeepIndex { x: gate, to: gates, w: wide }]);
        let form = if c.overlap { PoolForm::Overlapped } else { PoolForm::Gated };
        let ape = if c.ape { Some(self.r.upload(&format!("{pre}_ape"), r * wide)?) } else { None };
        let bare = PoolShape { d, block: r, form, dim: 0, at: 0, style: 0, af: 1.0 };
        let mut before = None;
        if raw {
            if ape.is_some() {
                return err("a compressed attention's indexer keys of pools whose places have terms");
            }
            let (norm, to) = (Some(made(self, w.clone())?), self.cache(r, d));
            self.ops.push(Op::Pool { s: bare, keys, gates: Some((gates, None)), norm, rope: None, to });
            before = Some(to);
        }
        let (norm, to) = (Some(made(self, w)?), self.cache(r, d));
        let s = PoolShape { dim: turn.dim as usize, at: d - turn.dim as usize, style: turn.style, af: turn.af, ..bare };
        self.ops.push(Op::Pool { s, keys, gates: Some((gates, ape)), norm, rope: Some(turn.clone()), to });
        Ok((to, before))
    }

    /// The keys `x` of `d` values that the tokens closing a pool of `block` positions have, turned to the pool's first position, into an index cache.
    fn turned_pools(&mut self, x: Reg, d: usize, block: usize, turn: &Arc<RopeW>) -> usize {
        let at = d - turn.dim as usize;
        if block == 1 {
            self.ops.push(Op::Turn { x, heads: 1, hd: d, r: turn.clone(), at });
            let to = self.cache(1, d);
            self.ops.push(Op::KeepIndex { x, to, w: d });
            return to;
        }
        let (keys, to) = (self.cache(1, d), self.cache(block, d));
        self.ops.push(Op::KeepIndex { x, to: keys, w: d });
        let s = PoolShape { d, block, form: PoolForm::Last, dim: turn.dim as usize, at, style: turn.style, af: turn.af };
        self.ops.push(Op::Pool { s, keys, gates: None, norm: None, rope: Some(turn.clone()), to });
        to
    }

    /// The heads' mix I + V U^T of a low rank (or as it is held whole), [heads, heads]; None where there is none.
    fn head_mix(&mut self, nh: usize, rank: usize, whole: bool) -> Result<Option<Buf>> {
        if whole {
            return self.r.upload("mix", nh * nh).map(Some);
        }
        if rank == 0 {
            return Ok(None);
        }
        let (u, v) = (self.r.vector("mix_u", nh * rank)?, self.r.vector("mix_v", nh * rank)?);
        let at = |h: usize, g: usize| (0..rank).map(|r| v[h * rank + r] as f64 * u[g * rank + r] as f64).sum::<f64>() + (h == g) as usize as f64;
        let m: Vec<f32> = (0..nh * nh).map(|i| at(i / nh, i % nh) as f32).collect();
        self.r.gpu.upload(&m).map(Some)
    }

    /// Gated DeltaNet and Kimi delta attention: the queries, keys and values through their convolution and SiLU; the queries and keys at length one; the
    /// state's decays and rates; the rule; each value head normed and gated; the output's product.
    fn linear(&mut self, l: &Linear, h: Reg) -> Result<Reg> {
        let s =
            DeltaShape { kh: l.k_heads, vh: l.v_heads, dk: l.k_dim, dv: l.v_dim, per: l.kind == LinearKind::KimiDelta, scale: 1.0 / (l.k_dim as f32).sqrt() };
        let (d, qk, wide, out) = (self.d, s.kh * s.dk, s.wide(), s.vh * s.dv);
        let mut of: Vec<Prod> = vec![("beta", s.vh, d, h, K), ("decay", s.decays(), d, h, V), ("gate", out, d, h, G)];
        if self.r.has_product("qkv") {
            of.push(("qkv", wide, d, h, JOINT));
            self.products(&of)?;
        } else {
            of.extend([("q", qk, d, h, Q), ("k", qk, d, h, U), ("v", out, d, h, A)]);
            self.products(&of)?;
            let part = |from: Reg, n: usize, at: usize| Op::Part { from: (from, n, 0), to: (JOINT, wide, at), many: 1, wide: n };
            self.ops.push(Op::Beside(vec![part(Q, qk, 0), part(U, qk, qk), part(A, out, 2 * qk)]));
        }
        let c = ConvShape { channels: wide, taps: l.conv, act: 2, residual: None, apart: 1 };
        let (w, state) = (self.r.upload("conv", wide * l.conv)?, self.state(c.state()));
        self.ops.push(Op::Conv { c, w, bias: None, own: None, from: JOINT, to: Q, state });
        let unit = Norm { kind: NormKind::L2, eps: 1e-6, ..Norm::rms_bare(1e-6) };
        let unit = NormW::new(self.r.gpu, &unit, None, None, s.dk, 2 * s.kh, wide)?;
        let (a_log, dt) = (self.r.upload("a_log", s.vh)?, self.r.upload("dt_bias", s.decays())?);
        let bound = match l.decay {
            Decay::Softplus => None,
            Decay::Bounded(b) => Some(b),
        };
        let rate = Op::Map { m: Map::alone(Through::of(Act::Sigmoid, None)?, 0, 1.0), a: In::Reg(K), b: None, to: K, n: s.vh };
        self.ops.push(Op::Beside(vec![Op::Norm { n: unit, from: Q, to: Q }, rate, Op::Decay { d: s, bound, a_log, dt, x: V }]));
        let state = self.state(s.state());
        self.ops.push(Op::Delta { d: s, x: Q, beta: K, decay: V, to: A, state });
        let n = Norm { weight: NormWeight::Plain, ..Norm::rms_bare(l.norm_eps) };
        let w = self.r.vector("norm", s.dv)?;
        self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, &n, Some(w), None, s.dv, s.vh, out)?, from: A, to: A });
        self.map(Map::gated(l.gate_act, None, 0)?, G, Some(A), A, out);
        self.products(&[("o", d, out, A, O)])?;
        Ok(O)
    }

    /// Mamba-2: the input's product cut into its gate, the convolution's channels and the steps; the convolution and SiLU; the scan; the gated norm, a group of
    /// channels at a time; the output's product.
    fn mamba(&mut self, m: &Mamba2, h: Reg) -> Result<Reg> {
        let s = MambaShape { heads: m.heads, head_dim: m.head_dim, state: m.state, groups: m.groups };
        let (d, inner, cd) = (self.d, s.inner(), s.wide());
        if m.groups == 0 || inner % m.groups != 0 {
            return err(format!("Mamba-2's {inner} channels in {} groups", m.groups));
        }
        let all = inner + cd + m.heads;
        self.products(&[("in", all, d, h, JOINT)])?;
        let part = |at: usize, wide: usize, to: Reg| Op::Part { from: (JOINT, all, at), to: (to, wide, 0), many: 1, wide };
        self.ops.push(Op::Beside(vec![part(0, inner, G), part(inner, cd, U), part(inner + cd, m.heads, K)]));
        let c = ConvShape { channels: cd, taps: m.conv, act: 2, residual: None, apart: 1 };
        let (w, bias, state) = (self.r.upload("conv", cd * m.conv)?, self.r.upload("conv_bias", cd)?, self.state(c.state()));
        self.ops.push(Op::Conv { c, w, bias: Some(bias), own: None, from: U, to: Q, state });
        let (dt_bias, a_log, dd) = (self.r.upload("dt_bias", m.heads)?, self.r.upload("a_log", m.heads)?, self.r.upload("d", m.heads)?);
        let state = self.state(s.state());
        self.ops.push(Op::Scan { m: s, x: Q, dt: K, dt_bias, a_log, d: dd, to: A, state });
        self.map(Map::gated(Act::Silu, None, 0)?, G, Some(A), A, inner);
        let n = Norm { weight: NormWeight::Plain, ..Norm::rms_bare(m.norm_eps) };
        let w = self.r.vector("norm", inner)?;
        self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, &n, Some(w), None, inner / m.groups, m.groups, inner)?, from: A, to: A });
        self.products(&[("o", d, inner, A, O)])?;
        Ok(O)
    }

    /// The gated short convolution: B x through a causal convolution a channel, times C, then the output's product.
    fn short_conv(&mut self, c: &ShortConv, h: Reg) -> Result<Reg> {
        let d = self.d;
        self.products(&[("in", 3 * d, d, h, JOINT)])?;
        let part = |at: usize, to: Reg| Op::Part { from: (JOINT, 3 * d, at), to: (to, d, 0), many: 1, wide: d };
        self.ops.push(Op::Beside(vec![part(0, G), part(d, K), part(2 * d, U)]));
        self.map(Map::plain(With::Times, 1, 0), G, Some(U), U, d);
        let s = ConvShape { channels: d, taps: c.taps, act: 0, residual: None, apart: 1 };
        let bias = if self.r.has("conv_bias") { Some(self.r.upload("conv_bias", d)?) } else { None };
        let (w, state) = (self.r.upload("conv", d * c.taps)?, self.state(s.state()));
        self.ops.push(Op::Conv { c: s, w, bias, own: None, from: U, to: A, state });
        self.map(Map::plain(With::Times, 1, 0), K, Some(A), A, d);
        self.products(&[("o", d, d, A, O)])?;
        Ok(O)
    }

    /// The dense MLP of roles `{prefix}gate`, `{prefix}up` (or `{prefix}gate_up`) and `{prefix}down` on `h` into `to`.
    fn mlp(&mut self, m: &Mlp, prefix: &str, h: Reg, to: Reg) -> Result<()> {
        let d = self.d;
        let role = |r: &str| format!("{prefix}{r}");
        let (gate, up, both, down) = (role("gate"), role("up"), role("gate_up"), role("down"));
        let i = if self.r.has_product(&both) {
            let i = self.r.outputs(&both, d) / 2;
            self.products(&[(&both, 2 * i, d, h, JOINT)])?;
            let part = |at: usize, to: Reg| Op::Part { from: (JOINT, 2 * i, at), to: (to, i, 0), many: 1, wide: i };
            self.ops.push(Op::Beside(vec![part(0, G), part(i, U)]));
            i
        } else {
            let i = self.r.outputs(&up, d);
            match m.gated {
                true => self.products(&[(&gate, i, d, h, G), (&up, i, d, h, U)])?,
                false => self.products(&[(&up, i, d, h, U)])?,
            }
            i
        };
        if let Some(f) = m.scales {
            let mut of = Vec::new();
            for (r, reg) in [("gate_scale", G), ("up_scale", U)] {
                let w: Vec<f32> = self.r.vector(&role(r), i)?.iter().map(|w| w * f).collect();
                of.push(Op::Map { m: Map::plain(With::Times, 1, i), a: In::Weight(self.r.gpu.upload(&w)?), b: Some(reg), to: reg, n: i });
            }
            self.beside(of);
        }
        match (m.gated, m.act, m.clamp) {
            (true, Act::Silu, None) => self.ops.push(Op::Swiglu { g: G, u: U, n: i }),
            (true, act, clamp) => self.map(Map::gated(act, clamp, 0)?, G, Some(U), G, i),
            (false, act, _) => {
                let x = match act {
                    Act::Xielu => {
                        let mut x = [0f32; 4];
                        for (v, r) in x.iter_mut().zip(["act_alpha_p", "act_alpha_n", "act_beta", "act_eps"]) {
                            *v = self.r.vector(&role(r), 1)?[0];
                        }
                        Some(x)
                    }
                    _ => None,
                };
                self.map(Map::alone(Through::of(act, x)?, 0, 1.0), U, None, G, i);
            }
        }
        if let Some(n) = &m.norm {
            self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, n, None, None, i, 1, i)?, from: G, to: G });
        }
        self.products(&[(&down, d, i, G, to)])?;
        if m.out_scale {
            let s = self.r.vector(&role("out_scale"), 1)?[0];
            self.map(Map::alone(Through::ITSELF, 0, s), to, None, to, d);
        }
        Ok(())
    }

    /// A feed-forward's output `o` through its short convolution with its residual, where it has one: the register that holds it then.
    fn out_conv(&mut self, c: Option<ConvRes>, o: Reg) -> Result<Reg> {
        let Some(c) = c else { return Ok(o) };
        self.conv_residual(&c, "out_conv", self.d, o, AFTER)?;
        Ok(AFTER)
    }

    /// A mixture of experts on `h` into O: the experts' own input where they are in a latent space, the router's choice, the chosen experts, their sum brought back
    /// to the model's width, and the shared expert with its gate.
    /// The outputs of the experts `bank` that each token has on its row of `z`: their MLP `x`, a row a pair.
    fn experts(&mut self, x: &Mlp, bank: &Arc<Bank>, z: Reg) -> Result<()> {
        self.ops.push(Op::First { bank: bank.clone(), from: z });
        let pairs = bank.topk * bank.inter;
        match (x.gated, x.act, x.clamp) {
            (true, Act::Silu, None) => self.ops.push(Op::Halves { bank: bank.clone() }),
            (true, act, clamp) => self.map(Map { halves: bank.inter, ..Map::gated(act, clamp, 0)? }, GU, None, ACT, pairs),
            (false, act, _) => self.map(Map::alone(Through::of(act, None)?, 0, 1.0), GU, None, ACT, pairs),
        }
        self.ops.push(Op::Second { bank: bank.clone() });
        Ok(())
    }

    fn moe(&mut self, m: &Moe, h: Reg) -> Result<()> {
        let (d, e) = (self.d, m.experts);
        let width = m.latent.as_ref().map_or(d, |l| l.dim);
        let z = if m.latent.is_some() { Z } else { h };
        let r = &m.router;
        let scored = e + m.zero_experts;
        if m.experts_from.is_some() != self.bank.is_some() || (m.experts_from.is_some() && (m.latent.is_some() || m.out_norm.is_some())) {
            return err(format!("experts of block {:?} beside a latent or norms of the block's own, or without that block's", m.experts_from));
        }
        if r.rounded {
            self.r.round("router");
        }
        // (a router read by other blocks too is one matrix that they share)
        let router = match self.bank {
            Some(b) => b.router.clone(),
            None => match self.r.matrix("router", r.routers * scored + m.sink, d)? {
                Held::Whole(m) => Arc::new(m),
                Held::Parts(_) => return err("router: held in several packs"),
            },
        };
        let mut first = vec![Op::Product { m: router.clone(), from: h, to: LOGITS }];
        if m.latent.is_some() {
            match self.r.matrix("latent_down", width, d)? {
                Held::Whole(m) => first.push(Op::Product { m: Arc::new(m), from: h, to: Z }),
                Held::Parts(_) => return err("latent_down: held in several packs"),
            }
        }
        self.beside(first);
        let latent_norm = |m: &mut Self, n: &Option<Norm>, role: &str, reg: Reg, many: usize| -> Result<()> {
            if let Some(n) = n {
                let w = m.r.opt(role);
                let n = NormW::new(m.r.gpu, n, w, None, width, many, many * width).map_err(|e| e.context(role))?;
                m.ops.push(Op::Norm { n, from: reg, to: reg });
            }
            Ok(())
        };
        if let Some(l) = &m.latent {
            latent_norm(self, &l.norm_in, "latent_norm_in", Z, 1)?;
        }
        let halves = if m.expert.gated { 2 } else { 1 };
        let of = |k: &mut Self, up: &str, down: &str, n: usize, topk: usize, (ids, w): (Reg, Reg)| -> Result<Arc<Bank>> {
            let (mut gate_up, mut down) = (k.r.experts(up, n)?, k.r.experts(down, n)?);
            let held = match (gate_up.pop(), gate_up.pop(), down.pop()) {
                (Some(gate_up), None, Some(down)) => Experts::Joined { gate_up, down },
                (Some(Lin::Affine(up)), Some(Lin::Affine(gate)), Some(Lin::Affine(down))) => Experts::Affine { gate, up, down },
                _ => return err("experts whose gate, up and down are not held in one form"),
            };
            let inter = held.inter(n, width, halves)?;
            Ok(Arc::new(Bank { held, experts: n, topk, inter, halves, width, ids, w }))
        };
        let bank = match self.bank {
            Some(b) if (b.bank.experts, b.bank.topk, b.bank.halves, b.bank.width) == (e, r.top_k, halves, width) => b.bank.clone(),
            Some(_) => return err("experts of another block of another shape than this one's"),
            None => of(self, if m.expert.gated { "experts_gate_up" } else { "experts_up" }, "experts_down", e, r.top_k, (IDS, W))?,
        };
        let sunk = match m.sink {
            0 => None,
            _ if m.latent.is_some() || m.zero_experts > 0 || self.bank.is_some() || m.out_norm.is_some() => {
                return err("experts every token takes beside a latent, experts that are the identity, another block's or a norm of each one's output")
            }
            n => Some(of(self, "sink_gate_up", "sink_down", n, n, (EVERY, THEIRS))?),
        };
        let score = match m.router.score {
            RouterScore::Softmax => 0,
            RouterScore::Sigmoid => 1,
            RouterScore::SoftmaxChosen => 2,
            RouterScore::SqrtSoftplus => 3,
        };
        let learned = match self.bank {
            Some(b) => b.learned,
            None if r.learned_scale => self.r.vector("router_scale", 1)?[0],
            None => 1.0,
        };
        let plain = score < 3
            && !r.bias
            && r.groups.is_none()
            && r.routers == 1
            && !r.expert_scale
            && !r.rounded
            && r.logit_scale == 1.0
            && scored == e
            && !r.hash
            && e <= PLAIN_EXPERTS
            && m.sink == 0;
        // (the bias ranks the routed experts alone, where every token takes others too)
        let bias = match self.bank {
            Some(b) => b.bias.clone(),
            None if r.bias => Some(Arc::new(self.r.upload("choice_bias", scored)?)),
            None => None,
        };
        match self.bank {
            Some(_) if r.expert_scale || m.zero_experts > 0 => {
                return err("experts of another block with factors of the router's or experts that are the identity")
            }
            Some(b) => self.elsewhere = b.bytes(),
            None => self.shared = Some(Shared { router, bias: bias.clone(), bank: bank.clone(), learned }),
        }
        if plain {
            self.ops.push(Op::Route { bank: bank.clone(), score, renorm: r.renorm, scale: r.scale * learned });
        } else {
            let each = if r.expert_scale { Some(self.r.upload("expert_scale", scored)?) } else { None };
            let table = match r.hash {
                false => None,
                true if r.groups.is_some() || m.zero_experts > 0 || m.sink > 0 => {
                    return err("experts chosen by a table beside groups or experts every token takes")
                }
                true => {
                    let w = self.r.opt("hash").unwrap_or_default();
                    if w.is_empty() || w.len() % r.top_k.max(1) != 0 || w.iter().any(|&x| x < 0.0 || x >= e as f32 || x.fract() != 0.0) {
                        return err(format!("a table of {} experts by token, {} a token of {e}", w.len(), r.top_k));
                    }
                    let n = w.len() / r.top_k;
                    Some((self.r.gpu.upload(&w.iter().map(|&x| x as u32).collect::<Vec<u32>>())?, n))
                }
            };
            let r = RouteShape {
                experts: scored,
                topk: r.top_k,
                score,
                routers: r.routers,
                renorm: r.renorm,
                groups: r.groups,
                zero: r.groups_zero,
                on_logits: r.bias_on_logits,
                rounded: r.rounded,
                factor: r.logit_scale,
                scale: r.scale * learned,
                sink: m.sink,
            };
            self.ops.push(Op::Choose { bank: bank.clone(), r, bias, each, table });
        }
        if let Some(sunk) = sunk {
            self.ops.push(Op::Plan(sunk.clone()));
            self.experts(&m.expert, &sunk, z)?;
            self.ops.push(Op::Sum { bank: sunk, shared: None, to: SUNK });
            self.ops.push(Op::Plan(bank.clone()));
        }
        self.experts(&m.expert, &bank, z)?;
        if let Some(l) = &m.latent {
            latent_norm(self, &l.expert_norm, "expert_norm", EY, bank.topk)?;
        }
        if let Some(n) = &m.out_norm {
            own_norm(n)?;
            let w = self.r.upload("expert_out_norm", e * width)?;
            self.ops.push(Op::Own { bank: bank.clone(), w, eps: n.eps });
        }
        if let Some(s) = &m.shared {
            self.mlp(s, "shared_", h, SH)?;
            if m.shared_gate {
                self.products(&[("shared_router", 1, d, h, ONE)])?;
                self.map(Map { through: Through::of(Act::Sigmoid, None)?, ..Map::plain(With::Times, d, 0) }, ONE, Some(SH), SH, d);
            }
            if let Some(n) = &m.out_norm {
                let w = self.r.vector("shared_out_norm", d)?;
                self.ops.push(Op::Norm { n: NormW::new(self.r.gpu, n, Some(w), None, d, 1, d)?, from: SH, to: SH });
            }
        }
        let shared = m.shared.as_ref().map(|_| SH);
        match &m.latent {
            None => {
                self.ops.push(Op::Sum { bank: bank.clone(), shared, to: O });
                if m.sink > 0 {
                    self.map(Map::plain(With::Plus, 1, 0), SUNK, Some(O), O, d);
                }
                if scored > e {
                    self.ops.push(Op::Itself { bank, from: h, to: O });
                }
            }
            Some(l) => {
                self.ops.push(Op::Sum { bank, shared: None, to: S });
                latent_norm(self, &l.norm_out, "latent_norm_out", S, 1)?;
                self.products(&[("latent_up", d, width, S, O)])?;
                if let Some(s) = shared {
                    self.map(Map::plain(With::Plus, 1, 0), s, Some(O), O, d);
                }
            }
        }
        if m.shared_average {
            self.map(Map::alone(Through::ITSELF, 0, 0.5), O, None, O, d);
        }
        Ok(())
    }
}

/// How a block's products make its streams' weights (`WeighShape`).
fn weigh_shape(s: &StreamsP) -> WeighShape {
    WeighShape { streams: s.streams, rounds: s.apart.is_none().then_some(s.sinkhorn_iters), eps: s.eps, most: s.apart.unwrap_or(2.0) }
}

fn times(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(a, b)| a * b).collect()
}

/// An expert's own norm as `kind_norm_of` reads it: RMS, times a weight; or the refusal of another.
fn own_norm(n: &Norm) -> Result<()> {
    match (n.kind, n.weight) {
        (NormKind::Rms, NormWeight::Plain) => Ok(()),
        _ => err("a norm of each expert's output that is not the RMS norm times a weight"),
    }
}

fn rope_w(gpu: &Gpu, r: &Rope) -> Result<RopeW> {
    let (inv, af) = crate::runtime::reference::rope::inv_freq(r);
    RopeW::new(gpu, r, &inv, af)
}
