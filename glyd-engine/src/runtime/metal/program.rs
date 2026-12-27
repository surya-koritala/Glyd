//! A block of a description as the launches that run it (`Op`): each layer kind is a few of them over the pass's registers (`Reg`, a row a token), and what
//! a kind keeps a sequence (keys and values, recurrent states) is said beside them. `lower` makes a block's from its description and its weights by role, the
//! rules those of the CPU reference (src/runtime/reference), and everything else a pass has to know is read from the launches: the registers' widths, the
//! weights' bytes, the work.
use super::forms::{Asked, AttendShape, Beside, ByPos, HeadsShape};
use super::gpu::{AttnShape, Buf, Gpu, Pairs, Pass, Plan};
use super::launch::{ConvShape, DeltaShape, MambaShape, Map, NormShape, RouteShape, Stretch, Through, With};
use super::quant::AfMat;
use super::saved::Lin;
use super::seam::Mat;
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::Source;
use crate::runtime::kinds::{
    self, Act, Attn, Body, ConvRes, Decay, Ffn, GateFrom, Linear, LinearKind, Mamba2, Mixer, Mla, Mlp, Moe, Norm, NormKind, NormWeight, OutGate, Residual,
    Rope, RopeStyle, RouterScore, ShortConv,
};
use crate::runtime::reference::model::Tensors;
use std::borrow::Cow;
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
pub const REGS: usize = 43;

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
    inv: Buf,
    dim: u32,
    style: u32,
    af: f32,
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
/// tensors (a save's), one a tensor where each matrix has a stack of its own (an MLX checkpoint's); None where they are held in none.
fn stacks_of(packed: &HashMap<String, Lin>, first: &[String]) -> Option<Vec<String>> {
    let names: Vec<String> = first.iter().map(|n| every_expert(n)).collect();
    match packed.get(names.first()?) {
        Some(Lin::Packed { .. }) => Some(names[..1].to_vec()),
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
}

/// What a value of `Op::Map` is taken from: a register, or a weight's own values.
pub enum In {
    Reg(Reg),
    Weight(Buf),
}

/// A launch of a pass, or a few beside one another. Its widths are a token's.
pub enum Op {
    /// Launches that read nothing of one another's.
    Beside(Vec<Op>),
    Product {
        m: Lin,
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
    Turn {
        x: Reg,
        heads: usize,
        hd: usize,
        r: Arc<RopeW>,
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
        bias: Option<Buf>,
        each: Option<Buf>,
    },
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
}

/// A sequence's run of the batch at one block: its rows, the keys and values the block reads (and writes, where they are its own), its states (`Stretch`);
/// the tokens of its prompt, all of the context where they were never told.
pub struct Seen<'a> {
    pub rows: Range<usize>,
    pub prompt: usize,
    pub kv: Option<&'a (Buf, Buf)>,
    pub states: Vec<Stretch<'a>>,
}

impl Seen<'_> {
    fn kv(&self) -> Result<&(Buf, Buf)> {
        self.kv.ok_or_else(|| Error("a slot's keys and values for fewer blocks than the model's".into()))
    }

    fn state(&self, i: usize) -> Result<&Stretch<'_>> {
        self.states.get(i).ok_or_else(|| Error("a slot's states for fewer blocks than the model's".into()))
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
            }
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
            Op::Product { m, .. } | Op::Look { m, .. } => m.bytes(),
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
            Op::Route { bank, .. } | Op::Choose { bank, .. } => bank.topk,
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
            Op::Part { from, to, many, wide } => p.part(r(from.0), (from.1, from.2), r(to.0), (to.1, to.2), t * many, *wide),
            Op::Turn { x, heads, hd, r: w } => p.rope(r(*x), b.pos, &w.inv, *heads, *hd, w.dim as usize, w.style, w.af, t),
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
            Op::Choose { bank, r: shape, bias, each } => p.route(shape, r(LOGITS), bias.as_ref(), each.as_ref(), r(IDS), r(W), t, bank.experts, pairs(bank)?.1),
            Op::Own { bank, w, eps } => p.norm_of(r(EY), w, r(IDS), pairs(bank)?.0, bank.width, bank.experts, *eps),
            Op::Itself { bank, from, to } => p.itself(r(*from), r(W), r(IDS), r(*to), t, bank.width, bank.topk, bank.experts),
            Op::First { bank, from } => {
                let (n, plan) = pairs(bank)?;
                let of = Pairs { ids: r(IDS), plan, n, experts: bank.experts, topk: bank.topk, each: bank.topk };
                bank.held.gate_up(p, r(*from), r(GU), &of, bank.inter)
            }
            Op::Second { bank } => {
                let (n, plan) = pairs(bank)?;
                let of = Pairs { ids: r(IDS), plan, n, experts: bank.experts, topk: bank.topk, each: 1 };
                bank.held.down(p, r(ACT), r(EY), &of, bank.width)
            }
            Op::Halves { bank } => p.silu_halves(r(GU), r(ACT), t * bank.topk, bank.inter),
            Op::Sum { bank, shared, to } => p.moe_sum(r(EY), r(W), shared.map(r), r(*to), bank.width, bank.topk, t),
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
    /// The bytes its matrices hold.
    pub fn bytes(&self) -> usize {
        self.ops.iter().map(Op::bytes).sum()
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
}

impl Scratch {
    /// The registers of passes of up to `rows` tokens through `blocks` on `d` values, `heads` of them asked for logits.
    pub fn new(gpu: &Gpu, d: usize, blocks: &[Block], around: &Around, rows: usize, heads: usize) -> Result<Scratch> {
        let mut wide = [1usize; REGS];
        [X, H, O].iter().for_each(|&r| wide[r] = d);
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

/// The name a save's pack holds the one matrix `s` by: its tensor's; of one the release stores turned, or with its rows two halves interleaved, that of the
/// matrix as the product reads it, which is how the packer packs it (`weights::turned_member`, `weights::halves_member`). None for a matrix of several tensors.
fn pack_name(s: &Source) -> Option<Cow<'_, str>> {
    match s {
        Source::Tensor(n) | Source::RowsOf(n, _) => Some(Cow::Borrowed(n)),
        Source::Transposed(n) => Some(Cow::Owned(crate::weights::turned_member(n))),
        Source::Deinterleaved(n) => Some(Cow::Owned(crate::weights::halves_member(n))),
        Source::Rows(_) | Source::Experts(_) => None,
    }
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
                    pack_name(s).is_some_and(|n| packed.contains_key(&*n))
                }
                Source::Rows(v) => !v.is_empty() && v.iter().all(|n| packed.contains_key(n)),
                // (experts held as stacks: a save's packs, the gate's and up's rows in one (`model::places`), or an MLX checkpoint's, a stack a matrix
                // (`MetalModel::affine_packs`); any others are read as tensors)
                Source::Experts(v) => v.first().is_some_and(|e| stacks_of(packed, e).is_some()),
                _ => false,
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
            (None, Some(s)) => pack_name(s).map_or(0, |n| of(&n)),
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
                let n = pack_name(s).unwrap_or_default();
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
}

impl Around {
    /// The bytes its matrices hold.
    pub fn bytes(&self) -> usize {
        self.first.iter().chain(&self.last).map(Op::bytes).sum()
    }

    pub fn cost(&self, c: &mut super::PassCost) {
        self.first.iter().chain(&self.last).for_each(|o| o.cost(c));
    }

    /// Whether a pass's layers read what is made at the embedding, beside the residual: such a model runs whole, not in stages.
    pub fn beside(m: &kinds::ModelDesc) -> bool {
        m.embed.per_layer.is_some() || m.blocks.iter().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.v_res))
    }

    /// Those of the model `m`, its own weights by role `r` (`Described::extra`); `embeds`, `ends`: whether the layers held begin at the embedding and end
    /// at the head.
    pub fn of(m: &kinds::ModelDesc, r: Roles, embeds: bool, ends: bool) -> Result<Around> {
        let d = m.hidden;
        let mut k = Make { d, r, ops: Vec::new(), kv: None, kv_from: None, states: Vec::new() };
        if embeds {
            if let Some(n) = &m.embed.norm {
                k.norm(n, "embed_norm", X, X)?;
            }
            if m.blocks.iter().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.v_res)) {
                k.ops.push(Op::Part { from: (X, d, 0), to: (SOURCE, d, 0), many: 1, wide: d });
            }
            if let Some(l) = &m.embed.per_layer {
                k.layered(l, m.embed.scale)?;
            }
        }
        let first = std::mem::take(&mut k.ops);
        let _ = ends;
        Ok(Around { first, last: k.ops, end: X })
    }
}

/// What a block is told of the model around it: whether the block before it is a parallel one, whose normed input is this one's too, and the inputs a layer
/// has of its own (how many layers', of how many values).
#[derive(Clone, Copy, Default)]
pub struct Place {
    pub after_parallel: bool,
    pub layered: (usize, usize),
}

/// The block `b` of a model on `d` values, its weights `r`, as a pass runs it.
pub fn lower(d: usize, b: &kinds::Block, at: Place, r: Roles) -> Result<Block> {
    let mut m = Make { d, r, ops: Vec::new(), kv: None, kv_from: None, states: Vec::new() };
    let mut h = m.norm(&b.norm_in, "norm_in", if at.after_parallel { H } else { X }, H)?;
    if b.residual == Residual::Parallel && h == X {
        // (the next block reads this one's input, which the residual no longer is by then)
        m.ops.push(Op::Part { from: (X, d, 0), to: (H, d, 0), many: 1, wide: d });
        h = H;
    }
    let mut o = match &b.body {
        Body::PerLayer(x) => m.per_layer(x, at.layered)?,
        Body::Mixer(Mixer::Attention(a)) => m.attention(a, h)?,
        Body::Mixer(Mixer::Mla(a)) => m.latent(a, h)?,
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
        _ => return err("a block the Metal backend does not run"),
    };
    if let Some(n) = &b.norm_out {
        o = m.norm(n, "norm_out", o, o)?;
    }
    m.residual(b, h, o)?;
    Ok(Block { ops: m.ops, kv: m.kv, kv_from: m.kv_from, states: m.states })
}

/// A block's launches being made.
struct Make<'a> {
    d: usize,
    r: Roles<'a>,
    ops: Vec<Op>,
    kv: Option<(usize, usize, usize)>,
    kv_from: Option<usize>,
    states: Vec<usize>,
}

/// A product to make: its role, its outputs and inputs, the register it reads and the one it writes.
type Prod<'s> = (&'s str, usize, usize, Reg, Reg);

impl Make<'_> {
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
                        Held::Whole(m) => first.push(Op::Product { m, from, to: mid }),
                        Held::Parts(_) => return err(format!("{a}: held in several packs")),
                    }
                    (mid, b)
                }
            };
            let paired = last != role;
            let cols = if paired { rank } else { cols };
            match self.r.matrix(&last, rows, cols)? {
                Held::Whole(m) => (if paired { &mut second } else { &mut first }).push(Op::Product { m, from, to }),
                Held::Parts(_) if paired => return err(format!("{last}: held in several packs")),
                Held::Parts(v) => {
                    let mut at = 0;
                    for m in v {
                        let (mid, wide) = (next()?, m.rows());
                        first.push(Op::Product { m, from, to: mid });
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

    /// The residual rule: the block's output `o` into the residual; `h` holds the block's normed input.
    fn residual(&mut self, b: &kinds::Block, h: Reg, o: Reg) -> Result<()> {
        let d = self.d;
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
            _ => return err("a residual rule the Metal backend does not run"),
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
            let mut turns = vec![Op::Turn { x: Q, heads: nh, hd, r: w.clone() }];
            if own {
                turns.push(Op::Turn { x: kr, heads: nk, hd, r: w });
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
        let sinks = if a.sinks { Some(self.r.upload("sinks", nh)?) } else { None };
        let window = match a.window {
            Some(0) => return err("a window of 0 positions"),
            Some(w) => u32::try_from(w).map_err(|_| Error(format!("a window of {w} positions")))? as usize,
            None => 0,
        };
        let plain = a.softcap.is_none() && a.rel.is_none() && !a.token_sinks && !a.prompt_kept && vd <= 256;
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
                block: 1,
            };
            let rel = match &a.rel {
                Some(r) => Some((REL, self.r.upload("rel_table", r.dim * r.extent)?)),
                None => None,
            };
            let sinks = if a.token_sinks { Some(In::Reg(SINK)) } else { sinks.map(In::Weight) };
            self.ops.push(Op::Weigh { q: Q, to: A, shape, sinks, rel, adds: None, prompt: a.prompt_kept, latents: false });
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
        let s = ConvShape { channels, taps: c.taps, act: 0, residual: Some(c.divisor(false)) };
        let (w, state) = (self.r.upload(role, channels * c.taps)?, self.state(s.state()));
        self.ops.push(Op::Conv { c: s, w, bias: None, own: None, from, to, state });
        Ok(())
    }

    /// The keys or the values `from` through their dynamic convolution: the static taps `role` [taps, channels], the token's own first, beside each token's taps
    /// a head in `taps`.
    fn conv_dynamic(&mut self, c: &ConvRes, role: &str, (heads, each): (usize, usize), taps: Reg, from: Reg, to: Reg) -> Result<()> {
        let (channels, k) = (heads * each, c.taps);
        let s = ConvShape { channels, taps: k, act: 0, residual: Some(c.divisor(true)) };
        let w = self.r.vector(role, channels * k)?;
        // (a channel's taps together, the oldest first, as the kernel reads them)
        let w: Vec<f32> = (0..channels * k).map(|i| w[(k - 1 - i % k) * channels + i / k]).collect();
        let (w, state) = (self.r.gpu.upload(&w)?, self.state(s.state()));
        self.ops.push(Op::Conv { c: s, w, bias: None, own: Some((taps, heads)), from, to, state });
        Ok(())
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
                Some(Arc::new(RopeW { inv: gpu.upload(&inv)?, dim: r.dim as u32, style: (r.style == RopeStyle::Interleaved) as u32, af }))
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
            let mut turns = vec![Op::Turn { x: TURNED, heads: nh, hd: rd, r: r.clone() }];
            if own {
                turns.push(Op::Turn { x: V, heads: 1, hd: rd, r: r.clone() });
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
        let sinks = if a.sinks { Some(In::Weight(self.r.upload("sinks", nh)?)) } else { None };
        let shape = AttendShape {
            heads: nh,
            kv: 1,
            hd: wide,
            vd: kr,
            kw: wide,
            vw: wide,
            window: a.window.unwrap_or(0),
            scale: a.scale,
            cap: None,
            rel: None,
            tau: None,
            block: 1,
        };
        self.ops.push(Op::Weigh { q: OVER, to: LZ, shape, sinks, rel: None, adds: None, prompt: false, latents: true });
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
        let c = ConvShape { channels: wide, taps: l.conv, act: 2, residual: None };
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
        let c = ConvShape { channels: cd, taps: m.conv, act: 2, residual: None };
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
        let s = ConvShape { channels: d, taps: c.taps, act: 0, residual: None };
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
    fn moe(&mut self, m: &Moe, h: Reg) -> Result<()> {
        let (d, e) = (self.d, m.experts);
        let width = m.latent.as_ref().map_or(d, |l| l.dim);
        let z = if m.latent.is_some() { Z } else { h };
        let r = &m.router;
        let scored = e + m.zero_experts;
        if r.rounded {
            self.r.round("router");
        }
        let mut first: Vec<Prod> = vec![("router", r.routers * scored, d, h, LOGITS)];
        if m.latent.is_some() {
            first.push(("latent_down", width, d, h, Z));
        }
        self.products(&first)?;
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
        let mut gate_up = self.r.experts(if m.expert.gated { "experts_gate_up" } else { "experts_up" }, e)?;
        let mut down = self.r.experts("experts_down", e)?;
        let held = match (gate_up.pop(), gate_up.pop(), down.pop()) {
            (Some(gate_up), None, Some(down)) => Experts::Joined { gate_up, down },
            (Some(Lin::Affine(up)), Some(Lin::Affine(gate)), Some(Lin::Affine(down))) => Experts::Affine { gate, up, down },
            _ => return err("experts whose gate, up and down are not held in one form"),
        };
        let inter = held.inter(e, width, halves)?;
        let bank = Arc::new(Bank { held, experts: e, topk: m.router.top_k, inter, halves, width });
        let score = match m.router.score {
            RouterScore::Softmax => 0,
            RouterScore::Sigmoid => 1,
            RouterScore::SoftmaxChosen => 2,
            RouterScore::SqrtSoftplus => 3,
        };
        let learned = if r.learned_scale { self.r.vector("router_scale", 1)?[0] } else { 1.0 };
        let plain = score < 3 && !r.bias && r.groups.is_none() && r.routers == 1 && !r.expert_scale && !r.rounded && r.logit_scale == 1.0 && scored == e;
        if plain {
            self.ops.push(Op::Route { bank: bank.clone(), score, renorm: r.renorm, scale: r.scale * learned });
        } else {
            let bias = if r.bias { Some(self.r.upload("choice_bias", scored)?) } else { None };
            let each = if r.expert_scale { Some(self.r.upload("expert_scale", scored)?) } else { None };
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
            };
            self.ops.push(Op::Choose { bank: bank.clone(), r, bias, each });
        }
        self.ops.push(Op::First { bank: bank.clone(), from: z });
        let (x, pairs) = (&m.expert, bank.topk * inter);
        match (x.gated, x.act, x.clamp) {
            (true, Act::Silu, None) => self.ops.push(Op::Halves { bank: bank.clone() }),
            (true, act, clamp) => self.map(Map { halves: inter, ..Map::gated(act, clamp, 0)? }, GU, None, ACT, pairs),
            (false, act, _) => self.map(Map::alone(Through::of(act, None)?, 0, 1.0), GU, None, ACT, pairs),
        }
        self.ops.push(Op::Second { bank: bank.clone() });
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

/// An expert's own norm as `kind_norm_of` reads it: RMS, times a weight; or the refusal of another.
fn own_norm(n: &Norm) -> Result<()> {
    match (n.kind, n.weight) {
        (NormKind::Rms, NormWeight::Plain) => Ok(()),
        _ => err("a norm of each expert's output that is not the RMS norm times a weight"),
    }
}

fn rope_w(gpu: &Gpu, r: &Rope) -> Result<RopeW> {
    let (inv, af) = crate::runtime::reference::rope::inv_freq(r);
    Ok(RopeW { inv: gpu.upload(&inv)?, dim: r.dim as u32, style: (r.style == RopeStyle::Interleaved) as u32, af })
}
