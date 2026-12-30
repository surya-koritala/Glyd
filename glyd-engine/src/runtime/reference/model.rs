//! A whole model on the reference backend: a description (`describe::Described`) loaded from a tensor source, one sequence's tokens to
//! logits. The per-model check of the design (§3): tiny models built from a family's real config, logits against transformers.

use super::Libm;
use super::{depth_mix, norm::norm, Held, Params, RefLayer, SeqState};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{Body, Collapse, Comp, Head, Mixer, Mla, ModelDesc, Residual, Rounding, StreamsP};

/// A checkpoint's tensors by name: (shape, values as f32).
pub type Tensors<'a> = &'a dyn Fn(&str) -> Option<(Vec<usize>, Vec<f32>)>;

fn get(src: Tensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    src(name).ok_or_else(|| Error(format!("the checkpoint has no tensor {name}")))
}

/// Stacks of experts' matrices that are the parts of each expert's matrix in order ([experts, rows, cols] each, of one count of experts and one width:
/// Step5's gate and up): each expert's rows of the first, then its rows of the next, [experts, the rows' sum, cols]. None where `names` are not two
/// or more tensors all three-dimensional.
fn stacks(src: Tensors, names: &[String]) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
    if names.len() < 2 {
        return Ok(None);
    }
    let all = names.iter().map(|n| get(src, n)).collect::<Result<Vec<_>>>()?;
    if all.iter().any(|(s, _)| s.len() != 3) {
        return Ok(None);
    }
    let (e, c) = (all[0].0[0], all[0].0[2]);
    if let Some((n, (s, _))) = names.iter().zip(&all).find(|(_, (s, _))| s[0] != e || s[2] != c) {
        return err(format!("{n}: {s:?} is no stack of {e} experts' matrices of {c} columns, as {} is", names[0]));
    }
    let mut data = Vec::with_capacity(all.iter().map(|(_, v)| v.len()).sum());
    for x in 0..e {
        for (s, v) in &all {
            data.extend_from_slice(&v[x * s[1] * c..(x + 1) * s[1] * c]);
        }
    }
    Ok(Some((vec![e, all.iter().map(|(s, _)| s[1]).sum(), c], data)))
}

/// Matrices stacked along their rows.
fn rows(src: Tensors, names: &[String]) -> Result<(Vec<usize>, Vec<f32>)> {
    let (mut shape, mut data) = (Vec::new(), Vec::new());
    for n in names {
        let (s, v) = get(src, n)?;
        if shape.is_empty() {
            shape = s;
        } else if s.len() != shape.len() || s[1..] != shape[1..] {
            return err(format!("{n}: {s:?} does not stack under {shape:?}"));
        } else {
            shape[0] += s[0];
        }
        data.extend(v);
    }
    Ok((shape, data))
}

pub fn load(src: Tensors, role: &str, s: &Source) -> Result<(Vec<usize>, Vec<f32>)> {
    let (mut shape, data) = match s {
        Source::Tensor(n) => get(src, n)?,
        // (the routed experts' role of stacks that are the parts of each expert's matrix: each expert's rows of each in turn; any other role's
        // tensors one under the other, whatever their dimensions: a mixer's convolutions [channels, 1, taps] are so)
        Source::Rows(v) => match if role.starts_with("experts_") { stacks(src, v)? } else { None } {
            Some(stacked) => stacked,
            None => rows(src, v)?,
        },
        Source::RowsOf(n, ranges) => {
            let (shape, v) = get(src, n)?;
            let [r, c] = shape[..] else { return err(format!("{n}: {shape:?}, where rows are cut from a matrix")) };
            if let Some((a, b)) = ranges.iter().find(|(a, b)| a > b || *b > r) {
                return err(format!("{n}: rows {a}..{b} of a matrix of {r}"));
            }
            let data: Vec<f32> = ranges.iter().flat_map(|&(a, b)| v[a * c..b * c].iter().copied()).collect();
            (vec![data.len() / c.max(1), c], data)
        }
        Source::Transposed(n) => {
            let (shape, v) = get(src, n)?;
            // (a matrix [c, r] turned; a stack of experts' [experts, c, r] each expert's turned, Ergo's)
            let (lead, c, r) = match shape[..] {
                [c, r] => (None, c, r),
                [e, c, r] => (Some(e), c, r),
                _ => return err(format!("{n}: {shape:?}, where a matrix (or a stack of experts' matrices) is stored transposed")),
            };
            if r * c == 0 {
                return err(format!("{n}: {shape:?}, an empty matrix stored transposed"));
            }
            let turned: Vec<f32> = v.chunks(r * c).flat_map(|m| (0..r).flat_map(move |i| (0..c).map(move |j| m[j * r + i]))).collect();
            (lead.into_iter().chain([r, c]).collect(), turned)
        }
        Source::Deinterleaved(n) => {
            let (shape, v) = get(src, n)?;
            (shape.clone(), deinterleaved(n, &shape, &v)?)
        }
        Source::Experts(v) => {
            let (mut shape, mut data) = (Vec::new(), Vec::new());
            for e in v {
                let (s, d) = rows(src, e)?;
                shape = s;
                data.extend(d);
            }
            shape.insert(0, v.len());
            (shape, data)
        }
    };
    // (a conv1d weight [channels, 1, taps] is [channels, taps]: a mixer's `conv`, and a short convolution's with its residual, `k_conv`, `v_conv`, `o_conv`,
    // `out_conv`)
    if role == "conv" || role.ends_with("_conv") {
        shape.retain(|&d| d != 1);
    }
    Ok((shape, data))
}

/// The values of a matrix [.., rows, cols] (a stack of experts' too) whose rows the checkpoint holds as two halves interleaved (`Source::Deinterleaved`),
/// each matrix's rows put back in order: the even rows (the first half's), then the odd ones.
pub fn deinterleaved(n: &str, shape: &[usize], v: &[f32]) -> Result<Vec<f32>> {
    let (rows, cols) = match shape {
        [.., r, c] if r % 2 == 0 && *r > 0 => (*r, *c),
        _ => return err(format!("{n}: {shape:?}, where a matrix of two halves interleaved by rows is read")),
    };
    let mut out = Vec::with_capacity(v.len());
    for m in v.chunks(rows * cols) {
        for half in 0..2 {
            for i in 0..rows / 2 {
                out.extend_from_slice(&m[(2 * i + half) * cols..][..cols]);
            }
        }
    }
    Ok(out)
}

/// A checkpoint's tensor as f32, by the type it is stored in (`formats::tensor`): bf16 and f32 as stored, a hash table's expert ids (int64), and a
/// quantized matrix decoded with the scales stored beside it (FP8 a block a power-of-two scale, FP4 a run of 32 one, as a release names them or as
/// compressed-tensors packs them), whatever the model is called. Another type: none.
pub fn checkpoint_tensor(ck: &glyd_gpu::safetensors::Checkpoint, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    crate::formats::tensor(ck, name)
}

/// A described model's tensors from its checkpoint, as f32: `checkpoint_tensor`, and a quantized matrix whose scales the description names
/// (`Described::scales`) decoded with those, under whatever name the release stores them (`formats::Stored::tensor`).
pub fn described_source<'a>(ck: &'a glyd_gpu::safetensors::Checkpoint, d: &Described) -> impl Fn(&str) -> Option<(Vec<usize>, Vec<f32>)> + 'a {
    let stored = d.stored();
    move |name: &str| stored.tensor(ck, name)
}

/// One logit from the head's product `z`: times the head's scale, through its soft-cap, rounded where the head rounds (`Head::rounding`).
pub fn logit(h: &Head, z: f32) -> f32 {
    logit_scaled(h, z, None)
}

/// `logit`, the product (rounded where the head rounds it) times `chan` where given: a vocabulary entry's own factor (`Head::vocab_scale`), in fp32,
/// before the head's scale and its soft-cap.
pub fn logit_scaled(h: &Head, z: f32, chan: Option<f32>) -> f32 {
    let (product, ops) = match h.rounding {
        Rounding::F32 => (false, false),
        Rounding::Once => (true, false),
        Rounding::Twice => (true, true),
    };
    let r = |v: f32, at: bool| if at { super::bf16(v) } else { v };
    let z = r(z, product);
    let z = chan.map_or(z, |c| r(z * c, ops));
    let z = r(z * h.scale, ops);
    h.softcap.map_or(z, |c| r(c * r(r(z / c, ops).ltanh(), ops), ops))
}

/// The logits' four-part correction of one logit `x` (`Head::correction`; `ranges` r and `ts` t, four values each): x + t0 relu(r0 - x) + t1 relu(x - r1) +
/// t2 relu(r2 - x)^2 + t3 relu(x - r3)^2, the terms added in that order; where the head rounds `Twice`, each relu, square, product and sum rounded to bf16.
/// A relu keeps a NaN.
pub fn correct(h: &Head, ranges: &[f32], ts: &[f32], x: f32) -> f32 {
    let twice = h.rounding == Rounding::Twice;
    let r = |v: f32| if twice { super::bf16(v) } else { v };
    let relu = |v: f32| if v > 0.0 || v.is_nan() { v } else { 0.0 };
    let (lower, upper) = (r(relu(ranges[0] - x)), r(relu(x - ranges[1])));
    let (lower_sq, upper_sq) = (r(relu(ranges[2] - x)), r(relu(x - ranges[3])));
    let y = r(x + r(ts[0] * lower));
    let y = r(y + r(ts[1] * upper));
    let y = r(y + r(ts[2] * r(lower_sq * lower_sq)));
    r(y + r(ts[3] * r(upper_sq * upper_sq)))
}

/// A head's logits from its products: each through the head's scale, cap and rounding (`logit`), then the four-part correction where the head has one
/// (`fix`: its ranges and its factors).
#[derive(Clone, Debug)]
pub struct Logits {
    pub head: Head,
    pub fix: Option<(Vec<f32>, Vec<f32>)>,
    /// Each vocabulary entry's factor where the head scales the logits so (`Head::vocab_scale`): the model's role `logit_scale` times the factor, fp32.
    pub chan: Option<Vec<f32>>,
}

impl Logits {
    /// The head `h` with the correction's roles from `p` (the model's own: `logit_ranges`, `logit_ts`) where it has one.
    pub fn of(h: &Head, p: &Params) -> Result<Logits> {
        let fix = if h.correction {
            let (r, t) = (p.vec("logit_ranges")?.to_vec(), p.vec("logit_ts")?.to_vec());
            if r.len() != 4 || t.len() != 4 {
                return err(format!("the logits' correction: {} ranges and {} factors, where each is four", r.len(), t.len()));
            }
            Some((r, t))
        } else {
            None
        };
        let chan = match h.vocab_scale {
            Some(f) => Some(p.vec("logit_scale")?.iter().map(|&v| v * f).collect()),
            None => None,
        };
        Ok(Logits { head: *h, fix, chan })
    }

    /// One logit from the head's product `z`.
    pub fn one(&self, z: f32) -> f32 {
        let x = logit(&self.head, z);
        self.fix.as_ref().map_or(x, |(r, t)| correct(&self.head, r, t, x))
    }

    /// The logit of vocabulary entry `v` from the head's product `z`: `one`, with the entry's own factor where the head scales the logits a vocabulary
    /// entry (`chan`); `Head::MASKED` for an entry the head never writes (`Head::masked`).
    pub fn one_at(&self, v: usize, z: f32) -> f32 {
        if self.head.masked.is_some_and(|(from, to)| (from as usize..to as usize).contains(&v)) {
            return Head::MASKED;
        }
        let Some(c) = &self.chan else { return self.one(z) };
        let x = logit_scaled(&self.head, z, Some(c.get(v).copied().unwrap_or(f32::NAN)));
        self.fix.as_ref().map_or(x, |(r, t)| correct(&self.head, r, t, x))
    }
}

/// Kimi-K3's depth mix for one token: the completed groups' sums (the sources) and the open group's partial sum.
#[derive(Clone, Debug)]
pub struct Depth {
    pub sources: Vec<Vec<f32>>,
    pub partial: Option<Vec<f32>>,
}

impl Depth {
    /// The mix of the sources and the partial sum by the query `wn` * `wp`, each normed with `eps`.
    pub fn mix(&self, wn: &[f32], wp: &[f32], eps: f32) -> Vec<f32> {
        let mut all: Vec<&[f32]> = self.sources.iter().map(|s| &s[..]).collect();
        all.extend(self.partial.as_deref());
        depth_mix(&all, wn, wp, eps)
    }

    /// A block's input: the partial sum itself while there are no sources, else the mix; a block that `starts` a group then closes the
    /// partial sum into a source.
    pub fn input(&mut self, starts: bool, wn: &[f32], wp: &[f32], eps: f32) -> Vec<f32> {
        let input = match (&self.partial, self.sources.is_empty()) {
            (Some(p), true) => p.clone(),
            _ => self.mix(wn, wp, eps),
        };
        if starts {
            let p = self.partial.take();
            self.sources.extend(p);
        }
        input
    }

    /// Inkling 2's mix (`DepthMixP::normed`) of the sources and the partial sum by the query `q`.
    pub fn mix_normed(&self, q: &[f32]) -> Vec<f32> {
        let mut all: Vec<&[f32]> = self.sources.iter().map(|s| &s[..]).collect();
        all.extend(self.partial.as_deref());
        super::normed_mix(&all, q, crate::runtime::kinds::NORMED_MIX_EPS)
    }

    /// A block's input in Inkling 2's form: the partial sum itself while there are no sources, else the mix by each query of `qs` (a row of `d` values
    /// each), the mixes side by side; a block that `starts` a group then closes the partial sum into a source (every mix is of the sources before it).
    pub fn input_normed(&mut self, starts: bool, qs: &[f32], queries: usize, d: usize) -> Vec<f32> {
        let input: Vec<f32> = match (&self.partial, self.sources.is_empty()) {
            (Some(p), true) => (0..queries).flat_map(|_| p.iter().copied()).collect(),
            _ => qs.chunks(d.max(1)).take(queries).flat_map(|q| self.mix_normed(q)).collect(),
        };
        if starts {
            let p = self.partial.take();
            self.sources.extend(p);
        }
        input
    }

    /// The sources of the messages a looped run's next pass reads (`kinds::Between::Messages`), from the state a pass left: the groups it closed after
    /// its first (`before` groups were closed when the run was entered, and the pass's first is the residual it was entered with, every pass's alike),
    /// then its open group's partial sum, the residual it left.
    pub fn bank(&self, before: usize) -> Vec<Vec<f32>> {
        self.sources.iter().skip(before + 1).chain(self.partial.as_ref()).cloned().collect()
    }

    /// The block's output added to the partial sum (the output itself where a group just started).
    pub fn add(&mut self, o: &[f32]) {
        self.partial = Some(match self.partial.take() {
            Some(p) => p.iter().zip(o).map(|(a, b)| a + b).collect(),
            None => o.to_vec(),
        });
    }
}

/// What `RefModel::forward_rows` gives of each token: its logits, the last token's logits alone, or its head input (the final normed hidden state).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rows {
    Logits,
    Last,
    Hidden,
}

pub struct RefModel {
    pub desc: ModelDesc,
    /// The embedding [vocab, hidden], held as `Held` holds a tensor (bf16 where its values are).
    pub embed: Held,
    pub final_norm: Vec<f32>,
    /// The LM head's matrix; None where the head is the embedding (a tied head, held once).
    pub head: Option<Held>,
    pub layers: Vec<RefLayer>,
    /// The model's own roles (`Described::extra`).
    pub p: Params,
    /// Where Some: `forward` adds the residual (every token's streams) after each block that ends a layer (a feed-forward), a check's view of each layer.
    pub record: Option<Vec<Vec<f32>>>,
    /// The residual rounded to bf16 before each block and after the last, and a depth mix's partial sum after each block, as an engine that stores them so does
    /// (a check's: how far that rounding alone moves the logits). False everywhere else.
    pub rounds: bool,
    /// Each layer's description block and pass, as `layers` run them (`describe::Described::order`: a looped run's blocks again for each later pass).
    /// Empty where a model was put together by hand, whose layers are its blocks once.
    pub order: Vec<(usize, usize)>,
    /// The sequence's last tokens, which an averaged n-gram embedding reads (`kinds::NgramMean`: the last `order` - 1; empty where the model has none).
    pub before: Vec<u32>,
    /// The sequence the model runs now (`use_slot`) and the others' last tokens: each sequence's caches and states are kept by its slot in every layer.
    pub slot: Slot,
}

/// The sequence a `RefModel` runs (slot 0 unless `use_slot` says another), and the n-gram tokens of the sequences it does not run now.
#[derive(Clone, Debug, Default)]
pub struct Slot {
    pub at: u32,
    others: std::collections::HashMap<u32, Vec<u32>>,
}

impl RefModel {
    pub fn load(d: &Described, src: Tensors) -> Result<RefModel> {
        let desc = d.desc.clone();
        let (es, embed) = get(src, &d.embed)?;
        // (an embedding of more rows than the vocabulary where the head is its own and holds the vocabulary's first rows alone: Apertus 1.5's head, pruned
        // to the text's rows; a token past the vocabulary is refused, so the rows past it are never read)
        let wider = d.head.is_some() && es.len() == 2 && es[0] > desc.vocab && es[1] == desc.hidden;
        if es != [desc.vocab, desc.hidden] && !wider {
            return err(format!("{}: {es:?}, not [{}, {}]", d.embed, desc.vocab, desc.hidden));
        }
        let embed = Held::new(es, embed);
        let head = match &d.head {
            Some(h) => {
                let (s, v) = get(src, h)?;
                Some(Held::new(s, v))
            }
            None => None,
        };
        let mut layers = Vec::new();
        for (b, roles) in desc.blocks.iter().zip(&d.blocks) {
            let mut p = Params::new();
            for (role, s) in roles {
                let (shape, v) = load(src, role, s)?;
                p.put(role, &shape, v);
            }
            layers.push(RefLayer::new(b.clone(), desc.hidden, p));
        }
        let mut p = Params::new();
        for (role, s) in &d.extra {
            let (shape, v) = load(src, role, s)?;
            p.put(role, &shape, v);
        }
        // (a final norm with no weight names no tensor, Dory's: it holds none)
        let final_norm = if d.final_norm.is_empty() { Vec::new() } else { get(src, &d.final_norm)?.1 };
        let layers = match &d.looped {
            Some(lp) => Self::passes(lp, layers, &desc, &final_norm, &p)?,
            None => layers,
        };
        Ok(RefModel { final_norm, embed, head, layers, desc, p, record: None, rounds: false, order: d.order(), before: Vec::new(), slot: Slot::default() })
    }

    /// Each layer's description block and pass (`order`; a model put together by hand: its blocks once, each its own).
    fn layer_order(&self) -> Vec<(usize, usize)> {
        if self.order.len() == self.layers.len() {
            self.order.clone()
        } else {
            (0..self.layers.len()).map(|b| (b, 0)).collect()
        }
    }

    /// The description block layer `at` runs (a later pass of a looped run: the run's block it runs again).
    pub fn block_of(&self, at: usize) -> usize {
        self.layer_order().get(at).map_or(at, |x| x.0)
    }

    /// The layer whose router and routed experts layer `at`'s block of experts runs (`kinds::experts_owner`: a bank's holder, or the first pass's layer of
    /// the same block of a looped run, else `at` itself); None where `at` is no block of experts.
    pub fn experts_owner(&self, at: usize) -> Option<usize> {
        crate::runtime::kinds::experts_owner(&self.layer_order(), &self.desc.blocks, at)
    }

    /// The layers of a model with looped depth (`kinds::Looped`) as they run: `layers`, a block's each, in the loop's order (`Looped::order`), a later
    /// pass's layer its block again (`RefLayer::again`: the first pass's weights, shared, and a cache or a state of its own, so that each pass of an
    /// attention attends over what that pass wrote); where the loop norms the residual between passes (`Between::FinalNorm`), the last layer of each
    /// pass but the last takes the residual through the model's final norm after its rule (`RefLayer::after`). `forward` then runs them one after
    /// another, as it runs a model with no loop. `RefModel::desc` stays the description as given, its blocks once. A latent attention whose indexer is
    /// `shared` takes the picks of the mixer before it as the layers run (`share_into`): in the run, that pass's own, its lender being of the run too;
    /// after the run, the last pass's. Refused in words: a loop that is not one of this model (`Looped::held_by`), a form that is not run yet
    /// (`Looped::unbuilt`), a run whose first mixer takes the picks of the one before it (`Looped::SHARED_FIRST_NOT_RUN`: in a later pass that is the
    /// run's last, of the pass before), a run with a block that names another by its place (keys and values shared from a block, a compressed
    /// attention's shared parts, a bank of experts), with residual streams, or with a depth mix, whose rules span blocks, and a block after the run
    /// that names one of the run or after it by its place (its place among the layers that run is another).
    ///
    /// A run on the depth mix is the one whose later passes start again from its entry and read messages (`Between::Messages`, Inkling 2 Mini's), and
    /// that form is of no other run: every block of the run on the normed depth mix, an attention or a feed-forward, the run's first block one that
    /// opens a group of layers, after a block or more. Its first block of each pass says so (`RefLayer::restarts`), and each block of a later pass holds
    /// its messages' queries (`RefLayer::messages`), rows of the model's roles `msg_queries` and `msg_kv_queries` (`p`): the run's layer i (an attention's
    /// block and a feed-forward's) reads rows 2i and 2i + 1 of the first as its attention's queries' and its feed-forward's, and of the second as its
    /// keys' and its values'.
    fn passes(lp: &crate::runtime::kinds::Looped, layers: Vec<RefLayer>, desc: &ModelDesc, final_norm: &[f32], p: &Params) -> Result<Vec<RefLayer>> {
        use crate::runtime::kinds::{Between, Comp, DepthMixP, Indexer, Looped};
        lp.held_by(layers.len())?;
        if let Some(why) = lp.unbuilt() {
            return err(why);
        }
        let messages = matches!(lp.between, Between::Messages { .. });
        if messages {
            let (a, b) = lp.blocks;
            let normed = |l: &RefLayer| matches!(l.block.residual, Residual::DepthMix(DepthMixP { normed: true, .. }));
            let pairs = layers[a..b]
                .chunks(2)
                .all(|c| matches!(c, [x, y] if matches!(x.block.body, Body::Mixer(Mixer::Attention(_))) && matches!(y.block.body, Body::Ffn(_))));
            let opens = matches!(layers[a].block.residual, Residual::DepthMix(DepthMixP { starts: true, .. }));
            if a == 0 || !layers[a..b].iter().all(normed) || !pairs || !opens {
                return err(format!(
                    "looped depth over blocks {a}..{b} whose later passes read messages: a run of layers of an attention and a feed-forward on the normed \
                     depth mix, after a block or more, its first block opening a group of layers"
                ));
            }
            let d = desc.hidden;
            for r in ["msg_queries", "msg_kv_queries"] {
                if p.opt(r).map(<[f32]>::len) != Some((b - a) * d) {
                    return err(format!("looped depth over blocks {a}..{b} whose later passes read messages: the model's role {r} is not [{}, {d}]", b - a));
                }
            }
        }
        let shared = |l: &RefLayer| matches!(&l.block.body, Body::Mixer(Mixer::Mla(Mla { indexer: Some(Indexer { shared: true, .. }), .. })));
        let by_place = |l: &RefLayer| l.kv_from().is_some() || matches!(&l.block.body, Body::Mixer(Mixer::Compressed(Comp { share: Some(_), .. })));
        for (b, l) in layers.iter().enumerate().take(lp.blocks.1).skip(lp.blocks.0) {
            let mixed = matches!(l.block.residual, Residual::DepthMix(_));
            if by_place(l) || l.width() != l.hidden || mixed != messages || l.block.residual == Residual::Parallel {
                return err(format!(
                    "looped depth over block {b} ({:?}, {:?}): a block that reads another's by its place, residual streams, a depth mix or a parallel \
                     block in a looped run is not run yet",
                    l.block.body, l.block.residual
                ));
            }
            // (a shared indexer's lender: the mixer before it, of the run too, so that each pass lends it its own picks)
            let lender = (0..b).rev().find(|&s| matches!(layers[s].block.body, Body::Mixer(_)));
            if shared(l) && lender.is_none_or(|s| s < lp.blocks.0) {
                return err(format!("looped depth over block {b}: {}", Looped::SHARED_FIRST_NOT_RUN));
            }
        }
        let after_by_place = |l: &RefLayer| {
            let comp = match &l.block.body {
                Body::Mixer(Mixer::Compressed(Comp { share: Some(s), .. })) => {
                    [s.entries, s.picks, s.candidates].into_iter().flatten().any(|j| j >= lp.blocks.0)
                }
                _ => false,
            };
            comp || l.kv_from().is_some_and(|j| j >= lp.blocks.0)
        };
        if let Some(b) = (lp.blocks.1..layers.len()).find(|&b| after_by_place(&layers[b])) {
            return err(format!(
                "looped depth over blocks {}..{}: block {b}, after the run, reads a block of the run or after it by its place, which is not run yet",
                lp.blocks.0, lp.blocks.1
            ));
        }
        let order = lp.order(layers.len());
        let last = lp.passes - 1;
        let mut out: Vec<RefLayer> = Vec::with_capacity(order.len());
        let mut first: Vec<Option<RefLayer>> = layers.into_iter().map(Some).collect();
        for &(b, pass) in &order {
            let mut l = match pass {
                0 => first[b].take().ok_or_else(|| Error(format!("looped depth: block {b} runs twice in its first pass")))?,
                _ => Self::first_of(&out, &order, b)?.again(pass),
            };
            if lp.between == Between::FinalNorm && b + 1 == lp.blocks.1 && pass < last {
                l.after = Some((desc.final_norm, final_norm.to_vec()));
            }
            // (every pass, the first too, starts from the final norm of the residual plus the entry's: the run's first block, `RefLayer::enter`)
            if lp.between == Between::FinalNormPlusEntry && b == lp.blocks.0 {
                l.enters = Some((desc.final_norm, final_norm.to_vec(), pass == 0));
            }
            // (passes that start again from the entry and read messages: the run's first block of each pass, and a later pass's blocks' queries)
            if messages && b == lp.blocks.0 {
                l.restarts = Some(pass == 0);
            }
            if messages && pass > 0 {
                let (d, i) = (desc.hidden, (b - lp.blocks.0) / 2);
                let row = |role: &str, r: usize| p.vec(role).map(|v| v[r * d..][..d].to_vec());
                let q = match l.block.body {
                    Body::Mixer(_) => [row("msg_queries", 2 * i)?, row("msg_kv_queries", 2 * i)?, row("msg_kv_queries", 2 * i + 1)?].concat(),
                    _ => row("msg_queries", 2 * i + 1)?,
                };
                l.messages = Some((q, desc.final_norm.eps));
            }
            out.push(l);
        }
        Ok(out)
    }

    /// The first pass's layer of block `b` among `out`, the layers made so far in `order`.
    fn first_of<'a>(out: &'a [RefLayer], order: &[(usize, usize)], b: usize) -> Result<&'a RefLayer> {
        order.iter().position(|&x| x == (b, 0)).and_then(|i| out.get(i)).ok_or_else(|| Error(format!("looped depth: block {b}'s first pass has not run")))
    }

    /// Token `t`'s row of the embedding, as f32.
    pub fn embed_row(&self, t: usize) -> Vec<f32> {
        let d = self.desc.hidden;
        self.embed.w().row(t * d, d)
    }

    /// Token `t`'s value source (`Attn::v_res`): its embedding as the first block's norm reads it, times the embedding's scale and through the embedding's
    /// norm where it has one; the row every layer's value residual blends with.
    pub fn value_source(&self, t: u32) -> Result<Vec<f32>> {
        let e = &self.desc.embed;
        if t as usize >= self.desc.vocab {
            return err(format!("token {t} past the vocabulary of {}", self.desc.vocab));
        }
        let row: Vec<f32> = self.embed_row(t as usize).into_iter().map(|x| x * e.scale).collect();
        Ok(match e.norm {
            Some(nm) => norm(&nm, &row, self.p.opt("embed_norm"), None),
            None => row,
        })
    }

    /// The LM head's matrix as a product reads it: its own, or the embedding where the head is tied.
    pub fn head_w(&self) -> super::W<'_> {
        self.head.as_ref().unwrap_or(&self.embed).w()
    }

    /// Every weight held in f32, the tied head still the embedding (a check's: what the model held as stored is held to).
    #[cfg(test)]
    pub fn widen(&mut self) {
        self.layers.iter_mut().for_each(|l| l.p.widen());
        self.p.widen();
        self.embed = self.embed.widened();
        self.head = self.head.as_ref().map(Held::widened);
    }

    /// The bytes the model's weights hold (`Held::bytes`): every block's (once, however many passes of a looped run share them), the model's own roles,
    /// the embedding and the head once.
    pub fn bytes(&self) -> usize {
        self.layers.iter().filter(|l| l.pass == 0).map(|l| l.p.bytes()).sum::<usize>()
            + self.p.bytes()
            + self.embed.bytes()
            + self.head.as_ref().map_or(0, Held::bytes)
            + 4 * self.final_norm.len()
    }

    /// The model of `d` from here on with its release's simulated quantizations of its activations in the form of FP8 blocks of `block` (src/cpu_fp4.rs `Sim`;
    /// the kinds' reference simulates the form of 32s, src/dsv4_ref.rs `RefV4` that of 128s): every product whose matrix the checkpoint stores quantized (the
    /// description's `scales`) takes its input rounded as the release's act_quant rounds it, and the compressed attention's caches, indexer and output and the
    /// experts' activations are rounded as that release rounds them (`Params::sim`).
    pub fn simulate(&mut self, d: &Described, block: usize) -> Result<()> {
        if block != 32 {
            return err(format!("the kinds' reference simulates a release's quantizations of FP8 blocks of 32, not of {block}"));
        }
        // (a layer's roles are its block's: in a looped run, every pass's)
        for (l, (b, _)) in self.layers.iter_mut().zip(d.order()) {
            let roles = &d.blocks[b];
            l.p.sim = block;
            l.p.quantized = roles.iter().filter(|(_, s)| s.names().iter().any(|n| d.scales.contains_key(n))).map(|(r, _)| r.clone()).collect();
        }
        Ok(())
    }

    /// The sequence's (the slot in use's, `use_slot`) prompt is its first `n` tokens: told to every attention whose window keeps the prompt (`Attn::prompt_kept`,
    /// `RefLayer::prompt_is`), which a token after them reads; None: the prompt has not ended. A model with no such attention computes what it did.
    pub fn prompt_is(&mut self, n: Option<u32>) {
        let at = self.slot.at;
        self.layers.iter_mut().for_each(|l| l.prompt_is(at, n));
    }

    /// The sequence in `slot` is the one the calls after this run (`forward`, `prompt_is`): its caches and states are its own in every layer, kept by
    /// slot, and so are its last tokens where an n-gram embedding reads them. The CPU backend's sequences, one slot each (`runtime::cpu`).
    pub fn use_slot(&mut self, slot: u32) {
        if slot != self.slot.at {
            let mine = std::mem::take(&mut self.before);
            self.slot.others.insert(self.slot.at, mine);
            self.before = self.slot.others.remove(&slot).unwrap_or_default();
            self.slot.at = slot;
        }
    }

    /// The sequence in `slot` let go: its caches and states in every layer, its prompt's end and its last tokens; the other slots' are as they were.
    pub fn release_slot(&mut self, slot: u32) {
        for l in &mut self.layers {
            l.seqs.remove(&slot);
        }
        match slot == self.slot.at {
            true => self.before.clear(),
            false => drop(self.slot.others.remove(&slot)),
        }
    }

    /// Every sequence's caches and states let go, and the tokens an averaged n-gram embedding reads: the model as loaded, before any token ran (the CPU
    /// backend's sequence ended, `runtime::cpu`).
    pub fn clear(&mut self) {
        for l in &mut self.layers {
            l.seqs.clear();
            l.v0.clear();
            l.take.clear();
        }
        self.before.clear();
        self.slot.others.clear();
    }

    /// The tokens of one sequence (the slot in use, `use_slot`) from position `start`: each token's logits.
    pub fn forward(&mut self, tokens: &[u32], start: u32) -> Result<Vec<Vec<f32>>> {
        self.forward_seen(tokens, start, &mut |_| {})
    }

    /// `forward`, with the tokens' residual (each token's streams, one token after another) shown to `seen` before each block and after the last: what a
    /// check holds another backend's residual to, block by block, or rounds as another backend stores it. (A depth mix's residual is its sources and
    /// partial sums, which this does not show.)
    pub fn forward_seen(&mut self, tokens: &[u32], start: u32, seen: &mut dyn FnMut(&mut [f32])) -> Result<Vec<Vec<f32>>> {
        self.forward_rows(tokens, start, Rows::Logits, false, seen)
    }

    /// `forward`'s logits of the last token alone (the same bits as its last row): the blocks run on every token, the head on the last. What a prompt's
    /// pass needs, where the head over every token would multiply the vocabulary's matrix once a token (the CPU backend's prompts, `runtime::cpu`).
    pub fn forward_last(&mut self, tokens: &[u32], start: u32) -> Result<Vec<f32>> {
        self.forward_rows(tokens, start, Rows::Last, false, &mut |_| {})?.pop().ok_or_else(|| Error("no token to run".into()))
    }

    /// An embedding model's input (the slot in use's sequence, which holds nothing before it and keeps nothing after): each token's final normed hidden
    /// state, the head's input (`final_h`), in order. `both`: every token reads every other, those after it too (an encoder's attention, the release's
    /// `is_causal: false`; EmbeddingGemma 2's), each attention's keys and values made for the whole input before its queries are run
    /// (`RefLayer::forward_both`), within a two-sided window where the attention has one (`Attn::two_sided`). Only blocks of attention, feed-forward
    /// and per-layer inputs on one residual stream read both ways; any other is refused by name.
    pub fn hidden_rows(&mut self, tokens: &[u32], both: bool) -> Result<Vec<Vec<f32>>> {
        if both {
            self.reads_both_ways()?;
        }
        let rows = self.forward_rows(tokens, 0, Rows::Hidden, both, &mut |_| {});
        let at = self.slot.at;
        self.release_slot(at);
        rows
    }

    /// Whether its blocks run an input read both ways (`hidden_rows`, `block_rows`), or the refusal of the first that does not.
    fn reads_both_ways(&self) -> Result<()> {
        let e = self.desc.embed;
        if e.streams > 1 || e.ngram.is_some() {
            return err("a pass that reads both ways over several residual streams or an n-gram embedding: each reads the tokens before a token alone");
        }
        for (b, blk) in self.desc.blocks.iter().enumerate() {
            let plain_rule = !matches!(blk.residual, Residual::Streams(_) | Residual::GatedStreams(_) | Residual::DepthMix(_) | Residual::Parallel);
            let plain_body = matches!(blk.body, Body::Mixer(Mixer::Attention(_)) | Body::Ffn(_) | Body::PerLayer(_));
            if !plain_rule || !plain_body || self.layers[b].enters.is_some() || self.layers[b].input_of().is_some() {
                return err(format!(
                    "block {b}: a pass that reads both ways runs blocks of attention, feed-forward and per-layer inputs on one residual stream alone"
                ));
            }
        }
        Ok(())
    }

    /// A block step of a model that writes a block of tokens at a time (`kinds::BlockSteps`): the sequence `tokens` from its first, its last block as it
    /// stands (masked positions and all), each token attending to every token up to the end of its own block (`Attn::block`): each token's logits. The
    /// whole sequence is run and nothing is kept: a pass over the last block alone, on the keys the blocks before it left, computes these rows.
    pub fn block_rows(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        self.reads_both_ways()?;
        let rows = self.forward_rows(tokens, 0, Rows::Logits, true, &mut |_| {});
        let at = self.slot.at;
        self.release_slot(at);
        rows
    }

    /// A picture's row that stands in its token's embedding's place, as the first block reads it: through the embedding's norm, where the model has one, as the
    /// token's own row goes (`forward_rows`).
    #[cfg(test)]
    pub fn at_the_embedding(&self, row: &[f32]) -> Vec<f32> {
        self.desc.embed.norm.map_or(row.to_vec(), |n| norm(&n, row, self.p.opt("embed_norm"), None))
    }

    /// `forward_seen`, the head on every token's row, or on the last alone, or each token's head input with no head (`rows`); `both`: the input read both
    /// ways (`hidden_rows`).
    fn forward_rows(&mut self, tokens: &[u32], start: u32, rows: Rows, both: bool, seen: &mut dyn FnMut(&mut [f32])) -> Result<Vec<Vec<f32>>> {
        let (d, v, n) = (self.desc.hidden, self.desc.vocab, self.desc.embed.streams.max(1));
        let e = self.desc.embed;
        // (an attention over whole blocks reads the keys after a query's own: such a model runs whole blocks, `block_rows`, not a token after another)
        if !both && self.desc.blocks.iter().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.block.is_some())) {
            return err(crate::runtime::kinds::Attn::BLOCK_NOT_RUN);
        }
        let mut x: Vec<f32> = Vec::with_capacity(tokens.len() * n * d);
        for &t in tokens {
            if t as usize >= v {
                return err(format!("token {t} past the vocabulary of {v}"));
            }
            let mut row = self.embed_row(t as usize);
            // (hashed n-gram tables averaged with the token's row, LongCat-Flash-Lite's: the sequence's last tokens its state)
            if let Some(g) = e.ngram {
                row = super::ngram::mean(&g, &self.p, &self.before, t, &row)?;
                self.before.push(t);
                let keep = self.before.len().saturating_sub(g.order - 1);
                self.before.drain(..keep);
            }
            // (the factor in the activations' type, bf16, before the product: transformers casts Gemma's sqrt(hidden) to the weights' type, and a
            // number a bf16 tensor is multiplied by is taken in bf16; the GPU lowering rounds it the same, `lower::bf16_round`)
            let scale = super::bf16(e.scale);
            row.iter_mut().for_each(|x| *x *= scale);
            if let Some(nm) = e.norm {
                row = norm(&nm, &row, self.p.opt("embed_norm"), None);
            }
            for _ in 0..n {
                x.extend_from_slice(&row);
            }
        }
        let pos: Vec<u32> = (0..tokens.len() as u32).map(|i| start + i).collect();
        let seqs = vec![self.slot.at; tokens.len()];
        let rounds = self.rounds;
        let stored = |x: &mut [f32]| x.iter_mut().filter(|_| rounds).for_each(|v| *v = super::bf16(*v));
        // (before the first block all that is made of the embedding's rows is made of them as `seen` leaves them)
        if !self.layers.is_empty() {
            stored(&mut x);
            seen(&mut x);
        }
        // (the value source of the attentions with a value residual: the embedding's rows, kept where a block has one)
        let x0: Vec<f32> = if self.layers.iter().any(RefLayer::v_res) { x.clone() } else { Vec::new() };
        let ple: Vec<Vec<f32>> = tokens.iter().map(|&t| self.per_layer_input(t)).collect::<Result<_>>()?;
        let ple_dim = e.per_layer.map_or(0, |p| p.dim);
        // the depth mix's sources per token, and the open group's partial sum (the embedding to begin with)
        let mut depth: Vec<Depth> = x.chunks(n * d).map(|r| Depth { sources: Vec::new(), partial: Some(r[..d].to_vec()) }).collect();
        // (lagged mHC: each token's input weights from the last lagged block; one-hot on stream 0 before the first)
        let mut lag: Vec<Vec<f32>> = vec![(0..n).map(|j| (j == 0) as u32 as f32).collect(); tokens.len()];
        // (a parallel block's normed input, each token's, which the next block reads: `Residual::Parallel`)
        let mut parallel: Option<Vec<Vec<f32>>> = None;
        // (each token's entry of a looped run that starts every pass from it: the first pass's start takes it, `RefLayer::enter`)
        let mut entries: Vec<Option<Vec<f32>>> = vec![None; tokens.len()];
        // (a looped run whose later passes start again from its entry and read messages, `Between::Messages`: each token's depth state as the run's
        // first pass found it, and the sources of the messages its pass reads, which the pass before left)
        let mut kept: Vec<Option<Depth>> = vec![None; tokens.len()];
        let mut banks: Vec<Vec<Vec<f32>>> = vec![Vec::new(); tokens.len()];
        // (the normed inputs of the blocks a later block reads, `Moe::input_of`: each token's, held when the block runs)
        let sources: std::collections::BTreeSet<usize> = self.layers.iter().filter_map(RefLayer::input_of).collect();
        let mut held: std::collections::BTreeMap<usize, Vec<Vec<f32>>> = std::collections::BTreeMap::new();
        for b in 0..self.layers.len() {
            if b > 0 {
                stored(&mut x);
                seen(&mut x);
            }
            if self.layers[b].enters.is_some() {
                if n != 1 {
                    return err(format!("block {b}: a looped run's entry on {n} residual streams, where it is the one stream's"));
                }
                for (t, xt) in x.chunks_mut(d).enumerate() {
                    self.layers[b].enter(xt, &mut entries[t])?;
                }
            }
            if sources.contains(&b) {
                if n != 1 {
                    return err(format!("block {b}: a block whose normed input a later one reads, on {n} residual streams"));
                }
                held.insert(b, x.chunks(d).map(|xt| self.layers[b].norm_in(xt)).collect());
            }
            if let Some(SeqState::Mla(c)) = self.layers[b].seqs.get_mut(&self.slot.at) {
                c.made.clear();
            }
            self.share_into(b, self.slot.at)?;
            let (before, rest) = self.layers.split_at_mut(b);
            let l = &mut rest[0];
            // (an attention that shares an earlier block's keys and values reads that block's cache)
            let store = match l.kv_from() {
                Some(j) if j < b => Some(&before[j]),
                Some(j) => return err(format!("block {b} shares the keys and values of block {j}, not an earlier one")),
                None => None,
            };
            // (a per-layer input's branch: each token's residual and its layer's input)
            if let Body::PerLayer(pl) = l.block.body {
                for (t, xt) in x.chunks_mut(n * d).enumerate() {
                    let input = &ple[t][pl.layer * ple_dim..][..ple_dim];
                    let o = l.norm_out(super::ffn::per_layer(&pl, &l.p, xt, input)?);
                    l.post(xt, &o, None)?;
                }
                continue;
            }
            // (a parallel block: each token's input normed by its norm, its body's output added at once, the normed input kept for the next block; that
            // block's input is it, its own norm the identity: both bodies read the residual as it was before either, and x + o + o' is summed left to right)
            if l.block.residual == Residual::Parallel || parallel.is_some() {
                if n != 1 || parallel.is_some() == (l.block.residual == Residual::Parallel) || (parallel.is_some() && l.block.residual != Residual::Add) {
                    return err(format!("block {b}: a parallel block on one residual stream, before a block of the plain add that reads its normed input"));
                }
                let held = parallel.take();
                let mut normed = Vec::with_capacity(tokens.len());
                for (t, xt) in x.chunks_mut(d).enumerate() {
                    let h = match &held {
                        Some(h) => l.norm_in(&h[t]),
                        None => l.norm_in(xt),
                    };
                    let o = l.body_with(store, seqs[t], pos[t], tokens[t], &h)?;
                    let o = l.norm_out(o);
                    l.post(xt, &o, None)?;
                    normed.push(h);
                }
                if held.is_none() {
                    parallel = Some(normed);
                } else if let Some(r) = self.record.as_mut() {
                    r.push(x.clone());
                }
                continue;
            }
            // (a block that reads an earlier block's normed input (LongCat-Flash's shortcut experts): that block's, as it held it, its output added by its own
            // rule)
            if let Some(j) = l.input_of() {
                let h = held.get(&j).filter(|_| j < b).ok_or_else(|| Error(format!("block {b} reads the normed input of block {j}, not an earlier one")))?;
                for (t, xt) in x.chunks_mut(d).enumerate() {
                    let o = l.output_with(store, seqs[t], pos[t], tokens[t], &h[t])?;
                    l.post(xt, &o, None)?;
                }
                if let Some(r) = self.record.as_mut() {
                    r.push(x.clone());
                }
                continue;
            }
            if let Residual::Streams(s @ StreamsP { lagged: true, .. }) = l.block.residual {
                for (t, xt) in x.chunks_mut(n * d).enumerate() {
                    let (pre, post, comb) = super::hc_weights(&s, &l.p, xt)?;
                    let input = super::collapse(&s, &lag[t], xt, d);
                    let o = l.output_with(store, seqs[t], pos[t], tokens[t], &input)?;
                    l.post(xt, &o, Some((post, comb)))?;
                    lag[t] = pre;
                }
                continue;
            }
            let Residual::DepthMix(dm) = l.block.residual else {
                // (a value residual: each token's value source, the embedding's rows as the first block read them)
                if l.v_res() {
                    if n != 1 {
                        return err(format!("block {b}: a value residual on {n} residual streams, where its source is the one stream's embedding"));
                    }
                    l.v0 = x0.chunks(d).map(<[f32]>::to_vec).collect();
                }
                match both {
                    true => l.forward_both(&pos, seqs[0], tokens, &mut x)?,
                    false => l.forward_with(store, &pos, &seqs, tokens, &mut x)?,
                }
                if matches!(l.block.body, Body::Ffn(_)) {
                    if let Some(r) = self.record.as_mut() {
                        r.push(x.clone());
                    }
                }
                continue;
            };
            // (a block with no mix of its own reads the embedding as it is, before any group closes: AliceAI's first attention)
            let open = depth.iter().all(|dt| dt.sources.is_empty() && dt.partial.is_some());
            let (wn, wp) = l.mix_weights(open).map_err(|e| e.context(format!("block {b}")))?;
            let queries = l.mix_queries();
            for (t, dt) in depth.iter_mut().enumerate() {
                // (a pass's start of a run whose later passes start again from its entry: the first keeps the state; a later one takes its messages'
                // sources from the state the pass before left, and puts the kept state back)
                match (l.restarts, &kept[t]) {
                    (Some(true), _) => kept[t] = Some(dt.clone()),
                    (Some(false), Some(k)) => {
                        banks[t] = dt.bank(k.sources.len());
                        *dt = k.clone();
                    }
                    (Some(false), None) => return err(format!("block {b}: a later pass of a looped run that starts again from its entry, before its first")),
                    (None, _) => {}
                }
                // (Inkling 2's form: the normed mix by each of the block's queries, `wn` their rows)
                let input = match dm.normed {
                    true => dt.input_normed(dm.starts, &wn, queries, d),
                    false => dt.input(dm.starts, &wn, &wp, l.block.norm_in.eps),
                };
                // (a later pass's block: its inputs through the message gates)
                let input = l.gated(&input, &banks[t]).map_err(|e| e.context(format!("block {b}")))?;
                let o = l.output(seqs[t], pos[t], tokens[t], &input)?;
                dt.add(&o);
                if let Some(sum) = dt.partial.as_mut() {
                    stored(sum);
                }
            }
        }
        if parallel.is_some() {
            return err("the last block is a parallel block, whose normed input no block after it reads");
        }
        stored(&mut x);
        seen(&mut x);
        let mut out = Vec::with_capacity(tokens.len());
        let from = if rows == Rows::Last { tokens.len().saturating_sub(1) } else { 0 };
        for (t, xt) in x.chunks(n * d).enumerate().skip(from) {
            let y = self.final_h_with(xt, Some(&depth[t]), &lag[t])?;
            out.push(if rows == Rows::Hidden { y } else { self.logits_of(&y)? });
        }
        Ok(out)
    }

    /// The logits of the head's input `y` (a final-normed row; a draft head's output): the head's product, its scale, cap and rounding, and its
    /// four-part correction where it has one (`Logits`).
    pub fn logits_of(&self, y: &[f32]) -> Result<Vec<f32>> {
        self.logits_by(&self.desc.head, y)
    }

    /// `logits_of` with nothing rounded, wherever the release rounds: what an engine whose logits are floats computes.
    pub fn logits_unrounded(&self, y: &[f32]) -> Result<Vec<f32>> {
        self.logits_by(&Head { rounding: Rounding::F32, ..self.desc.head }, y)
    }

    fn logits_by(&self, head: &Head, y: &[f32]) -> Result<Vec<f32>> {
        let l = Logits::of(head, &self.p)?;
        Ok(super::matvec_w(self.head_w(), self.desc.hidden, y).into_iter().enumerate().map(|(v, z)| l.one_at(v, z)).collect())
    }

    /// The token's per-layer inputs (`kinds::PerLayerIn`), every layer's in order (none where the model has none): its row of `ple_embed` times sqrt(dim),
    /// plus its scaled embedding's product by `ple_proj` times hidden^-0.5 normed a layer at a time by `ple_norm`, the sum times 2^-0.5; without a
    /// token's own part (`PerLayerIn::own` false, EmbeddingGemma 2's) the normed product alone.
    pub fn per_layer_input(&self, token: u32) -> Result<Vec<f32>> {
        let (d, e) = (self.desc.hidden, &self.desc.embed);
        let Some(pl) = e.per_layer else { return Ok(Vec::new()) };
        let n = pl.layers * pl.dim;
        if token as usize >= pl.vocab {
            return err(format!("token {token} past the per-layer inputs' vocabulary of {}", pl.vocab));
        }
        let row: Vec<f32> = self.embed_row(token as usize).into_iter().map(|x| x * e.scale).collect();
        let s = (d as f32).lpowf(-0.5);
        let ctx: Vec<f32> = super::matvec(self.p.vec("ple_proj")?, d, &row).into_iter().map(|v| v * s).collect();
        let w = self.p.vec("ple_norm")?;
        if !pl.own {
            return Ok(ctx.chunks(pl.dim).flat_map(|c| norm(&pl.norm, c, Some(w), None)).collect());
        }
        let own = &self.p.vec("ple_embed")?[token as usize * n..][..n];
        let (r, k) = ((pl.dim as f32).sqrt(), std::f32::consts::FRAC_1_SQRT_2);
        Ok(ctx
            .chunks(pl.dim)
            .zip(own.chunks(pl.dim))
            .flat_map(|(c, o)| norm(&pl.norm, c, Some(w), None).into_iter().zip(o).map(move |(c, &o)| (c + o * r) * k))
            .collect())
    }

    /// Block `b`'s body on one token's normed input `h`, with the block whose keys and values it shares where it does (`Attn::kv_from`), a compressed
    /// attention with the parts it reads of other blocks (`CompShare`), and a per-layer input's branch with its token's input.
    pub fn body(&mut self, b: usize, seq: u32, pos: u32, token: u32, h: &[f32]) -> Result<Vec<f32>> {
        // (V4.1's compressed attention reading other blocks' parts: theirs as they stand, which ran before it)
        if matches!(self.layers.get(b).map(|l| &l.block.body), Some(Body::Mixer(Mixer::Compressed(Comp { share: Some(_), .. })))) {
            self.share_into(b, seq)?;
        }
        if let Some(Body::PerLayer(pl)) = self.layers.get(b).map(|l| l.block.body.clone()) {
            let dim = self.desc.embed.per_layer.map_or(0, |p| p.dim);
            let input = self.per_layer_input(token)?;
            return super::ffn::per_layer(&pl, &self.layers[b].p, h, &input[pl.layer * dim..][..dim]);
        }
        // (a value residual's source, the token's)
        let v0 = match self.layers.get(b).is_some_and(RefLayer::v_res) {
            true => Some(self.value_source(token)?),
            false => None,
        };
        let (before, rest) = self.layers.split_at_mut(b);
        let l = rest.first_mut().ok_or_else(|| Error(format!("no block {b}")))?;
        let store = match l.kv_from() {
            Some(j) if j < b => Some(&before[j]),
            Some(j) => return err(format!("block {b} shares the keys and values of block {j}, not an earlier one")),
            None => None,
        };
        l.v0 = v0.into_iter().collect();
        l.body_with(store, seq, pos, token, h)
    }

    /// V4.1's compressed attention of block `b` reading other blocks' parts (`kinds::CompShare`): sequence `seq`'s entries (and their indexer
    /// keys), picks and candidate blocks copied from the blocks that make them, which ran before it. A query reads only what its position sees.
    fn share_into(&mut self, b: usize, seq: u32) -> Result<()> {
        // (a latent attention whose indexer is `shared`: the picks the latent attention of the layer before it made for each token of this call, in order,
        // as transformers hands the next layer `prev_topk_indices` (a token's own each: a call of a prompt's tokens runs a layer for them all before the
        // next layer); a layer before it that picks nothing lends none. Each latent attention's picks of a call start empty: `forward_seen`)
        if let Body::Mixer(Mixer::Mla(Mla { indexer: Some(ix), .. })) = &self.layers[b].block.body {
            if ix.shared {
                let before = (0..b).rev().find(|&s| matches!(self.layers[s].block.body, Body::Mixer(_)));
                let lent = match before.and_then(|s| self.layers[s].seqs.get(&seq)) {
                    Some(SeqState::Mla(c)) if matches!(&self.layers[before.unwrap_or(0)].block.body, Body::Mixer(Mixer::Mla(Mla { indexer: Some(_), .. }))) => {
                        c.made.clone()
                    }
                    _ => return err(format!("block {b}: a shared indexer after a layer whose attention picks nothing")),
                };
                let st = self.layers[b].seqs.entry(seq).or_insert_with(|| SeqState::Mla(super::mla::LatentCache::default()));
                let SeqState::Mla(st) = st else { return err(format!("block {b}: a sequence's state is not a latent cache")) };
                st.lent = lent.into();
            }
            return Ok(());
        }
        let Body::Mixer(Mixer::Compressed(Comp { share: Some(sh), .. })) = &self.layers[b].block.body else { return Ok(()) };
        let sh = *sh;
        let entries = sh.entries.map(|e| self.comp_state(b, e, seq).map(|c| c.map(|c| (c.comp.clone(), c.ikeys.clone())))).transpose()?.flatten();
        let picks = sh.picks.map(|e| self.comp_state(b, e, seq).map(|c| c.map(|c| c.picks.clone()))).transpose()?.flatten();
        let cands = sh.candidates.map(|e| self.comp_state(b, e, seq).map(|c| c.map(|c| c.cands.clone()))).transpose()?.flatten();
        let st = self.layers[b].seqs.entry(seq).or_insert_with(|| SeqState::Comp(super::comp::CompState::default()));
        let SeqState::Comp(st) = st else { return err(format!("block {b}: a sequence's state is not a compressed attention's")) };
        if let Some((pool, keys)) = entries {
            (st.comp, st.ikeys) = (pool, keys);
        }
        if let Some(p) = picks {
            st.picks = p;
        }
        if let Some(c) = cands {
            st.cands = c;
        }
        Ok(())
    }

    /// Block `src`'s compressed attention state of sequence `seq`, which block `b` reads (None before the sequence reached it).
    fn comp_state(&self, b: usize, src: usize, seq: u32) -> Result<Option<&super::comp::CompState>> {
        match self.layers.get(src).map(|l| l.seqs.get(&seq)) {
            None => err(format!("block {b} reads block {src}'s compressed attention, which the model has not")),
            Some(None) => Ok(None),
            Some(Some(SeqState::Comp(c))) => Ok(Some(c)),
            Some(Some(_)) => err(format!("block {b} reads block {src}, which is no compressed attention")),
        }
    }

    /// The head's input for one token: its residual `xt` (its streams) collapsed into one (`Head::collapse`; Kimi-K3's from the depth mix's
    /// state), then the final norm.
    pub fn final_h(&self, xt: &[f32], depth: Option<&Depth>) -> Result<Vec<f32>> {
        self.final_h_with(xt, depth, &[])
    }

    /// The model's streams' kind (its blocks' first; the final collapse rounds as they do), or none's (F32) where it has no streams.
    fn streams_p(&self) -> StreamsP {
        self.desc.blocks.iter().find_map(|b| if let Residual::Streams(s) = b.residual { Some(s) } else { None }).unwrap_or(StreamsP {
            streams: 1,
            sinkhorn_iters: 0,
            eps: 0.0,
            norm_eps: 0.0,
            rounding: crate::runtime::kinds::Rounding::F32,
            lagged: false,
            eps_outside: false,
            apart: None,
        })
    }

    /// `final_h` with lagged mHC's last input weights `pre` (`Collapse::LastPre`).
    pub fn final_h_with(&self, xt: &[f32], depth: Option<&Depth>, pre: &[f32]) -> Result<Vec<f32>> {
        let (d, n) = (self.desc.hidden, self.desc.embed.streams.max(1));
        let r: Vec<f32> = match self.desc.head.collapse {
            Collapse::None if n == 1 => xt.to_vec(),
            Collapse::None => return err(format!("{n} residual streams and no collapse into the head")),
            Collapse::Mean => {
                // (streams that round `Twice`, transformers' bf16 tensors: the mean of the bf16 streams, summed in fp32, rounded once, as torch's mean of a bf16 tensor)
                let twice =
                    self.desc.blocks.iter().any(|b| matches!(b.residual, Residual::Streams(StreamsP { rounding: crate::runtime::kinds::Rounding::Twice, .. })));
                (0..d).map(|i| (0..n).map(|j| xt[j * d + i]).sum::<f32>() / n as f32).map(|v| if twice { super::bf16(v) } else { v }).collect()
            }
            Collapse::Weighted { eps, norm_eps } => {
                let (f, base, sc) = (self.p.vec("out_hc_fn")?, self.p.vec("out_hc_base")?, self.p.vec("out_hc_scale")?[0]);
                let sp = self.streams_p();
                let r = StreamsP { norm_eps, ..sp }.norm_factor(xt);
                // (over streams that keep apart, the product first and the norm's factor after: `StreamsP::apart`)
                let mixes: Vec<f32> = if sp.apart.is_some() {
                    super::matvec(f, xt.len(), xt).into_iter().map(|v| v * r).collect()
                } else {
                    let flat: Vec<f32> = xt.iter().map(|v| v * r).collect();
                    super::matvec(f, flat.len(), &flat)
                };
                let pre: Vec<f32> = (0..n).map(|j| super::sigmoid(mixes[j] * sc + base[j]) + eps).collect();
                super::collapse(&sp, &pre, xt, d)
            }
            Collapse::DepthMix => {
                let dp = depth.ok_or_else(|| Error("the depth mix's collapse without its sources".into()))?;
                dp.mix(self.p.vec("out_mix_norm")?, self.p.vec("out_mix_proj")?, self.desc.final_norm.eps)
            }
            // (Inkling 2's: the normed mix by the model's own query)
            Collapse::NormedMix => {
                let dp = depth.ok_or_else(|| Error("the normed depth mix's collapse without its sources".into()))?;
                dp.mix_normed(self.p.vec("out_mix_query")?)
            }
            Collapse::LastPre if pre.len() == n => super::collapse(&self.streams_p(), pre, xt, d),
            Collapse::LastPre => return err(format!("lagged mHC's collapse with {} weights for {n} streams", pre.len())),
            // (the streams normed by the final norm before the mix, none after it)
            Collapse::GatedMix => {
                let (down, up) = (self.p.vec("out_mix_down")?, self.p.vec("out_mix_up")?);
                return Ok(super::gated_mix(n, &self.desc.final_norm, &self.final_norm, down, up, None, xt)?.0);
            }
        };
        Ok(norm(&self.desc.final_norm, &r, self.final_w(), None))
    }

    /// The final norm's weight where it has one (a weightless norm's tensor is none: Dory's).
    fn final_w(&self) -> Option<&[f32]> {
        (!self.final_norm.is_empty()).then_some(&self.final_norm[..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::{Act, Block, Body, Embed, Ffn, Head, Mlp, Norm, Rounding, TableAt};
    use crate::runtime::reference::{ffn, hc_weights, matvec_w, testing::fill};

    const D: usize = 8;
    const N: usize = 4;

    fn streams(lagged: bool) -> StreamsP {
        StreamsP { streams: N, sinkhorn_iters: 20, eps: 1e-6, norm_eps: 1e-6, rounding: Rounding::F32, lagged, eps_outside: false, apart: None }
    }

    fn mlp() -> Mlp {
        Mlp { act: Act::Silu, gated: true, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None }
    }

    /// A block of a gated MLP over `N` streams, its weights by `k`.
    fn block(k: usize, s: StreamsP) -> RefLayer {
        let mut p = Params::new();
        for (role, shape) in [("gate", [12, D]), ("up", [12, D]), ("down", [D, 12]), ("hc_fn", [(2 + N) * N, N * D])] {
            p.put(role, &shape, fill(&format!("lag{k}.{role}"), shape[0] * shape[1], -0.5, 0.5));
        }
        p.put("hc_base", &[(2 + N) * N], fill(&format!("lag{k}.hc_base"), (2 + N) * N, -0.5, 0.5));
        p.put("hc_scale", &[3], vec![0.7, 0.9, 1.1]);
        p.put("norm_in", &[D], fill(&format!("lag{k}.norm_in"), D, 0.5, 1.5));
        RefLayer::new(Block { norm_in: Norm::rms(1e-6), body: Body::Ffn(Ffn::Mlp(mlp())), norm_out: None, residual: Residual::Streams(s) }, D, p)
    }

    fn model(s: StreamsP, collapse: Collapse) -> RefModel {
        let layers = vec![block(0, s), block(1, s)];
        let desc = ModelDesc {
            hidden: D,
            vocab: 16,
            embed: Embed { scale: 1.0, norm: None, streams: N, per_layer: None, table: TableAt::Gpu, ngram: None },
            blocks: layers.iter().map(|l| l.block.clone()).collect(),
            final_norm: Norm::rms(1e-6),
            head: Head { tied: false, softcap: None, scale: 1.0, collapse, rounding: Rounding::F32, correction: false, vocab_scale: None, masked: None },
            mtp: Vec::new(),
            vision: None,
            rope: None,
        };
        RefModel {
            desc,
            embed: Held::new(vec![16, D], fill("lag.embed", 16 * D, -1.0, 1.0)),
            final_norm: fill("lag.fn", D, 0.5, 1.5),
            head: Some(Held::new(vec![16, D], fill("lag.head", 16 * D, -0.5, 0.5))),
            layers,
            p: Params::new(),
            record: None,
            rounds: false,
            before: Vec::new(),
            slot: Slot::default(),
            order: Vec::new(),
        }
    }

    /// Streams that round `Twice` (GLM-5.3-Flash, as transformers' bf16 modeling rounds): the collapse of the bf16 streams in fp32 rounded once; the
    /// update bf16(bf16(bf16(post) bf16(out)) + bf16(sum of bf16(comb) x)), the streams staying bf16; the final mean rounded once before the norm. By
    /// hand against the block and the model; in fp32 (`F32`) none of it rounds.
    #[test]
    fn streams_that_round_twice_round_as_transformers_in_bf16() {
        use crate::runtime::reference::bf16;
        let s = StreamsP { rounding: Rounding::Twice, ..streams(false) };
        let l = block(0, s);
        let x: Vec<f32> = fill("twice.x", N * D, -2.0, 2.0).into_iter().map(bf16).collect();
        let o = fill("twice.o", D, -1.0, 1.0);
        let (pre, post, comb) = hc_weights(&s, &l.p, &x).unwrap();
        let (input, hc) = l.pre(&x).unwrap();
        let want: Vec<f32> = (0..D).map(|i| bf16((0..N).map(|j| pre[j] * x[j * D + i]).sum::<f32>())).collect();
        assert_eq!(input, want, "the collapse rounded once");
        let mut got = x.clone();
        l.post(&mut got, &o, hc).unwrap();
        for k in 0..N {
            for i in 0..D {
                let m: f32 = (0..N).map(|j| bf16(comb[j][k]) * x[j * D + i]).sum();
                assert_eq!(got[k * D + i], bf16(bf16(bf16(post[k]) * bf16(o[i])) + bf16(m)), "stream {k}, column {i}");
            }
        }
        assert!(got.iter().all(|&v| v == bf16(v)), "the streams stay bf16");
        let f = block(0, streams(false));
        let (fi, fh) = f.pre(&x).unwrap();
        let mut fx = x.clone();
        f.post(&mut fx, &o, fh).unwrap();
        assert!(fi != input && fx != got, "in fp32 nothing rounds");
        // (the final mean, rounded once before the norm)
        let m = model(s, Collapse::Mean);
        let mean: Vec<f32> = (0..D).map(|i| bf16((0..N).map(|j| x[j * D + i]).sum::<f32>() / N as f32)).collect();
        assert_eq!(m.final_h_with(&x, None, &[]).unwrap(), norm(&m.desc.final_norm, &mean, Some(&m.final_norm), None));
    }

    /// Streams that round `Once` (DeepSeek-V4's and V4.1's release: fp32 mixing of bf16 streams, `.to(x.dtype)` and `.type_as(x)`): the collapse summed in fp32 and
    /// rounded once, each stream's update post o + sum of comb x in fp32 rounded once, the streams staying bf16; lagged mHC's collapse and the head's last one
    /// (`Collapse::LastPre`) so too. By hand against the block and the model.
    #[test]
    fn streams_that_round_once_round_as_the_release() {
        use crate::runtime::reference::{bf16, collapse};
        let s = StreamsP { rounding: Rounding::Once, ..streams(false) };
        let l = block(0, s);
        let x: Vec<f32> = fill("once.x", N * D, -2.0, 2.0).into_iter().map(bf16).collect();
        let o = fill("once.o", D, -1.0, 1.0);
        let (pre, post, comb) = hc_weights(&s, &l.p, &x).unwrap();
        let (input, hc) = l.pre(&x).unwrap();
        let want: Vec<f32> = (0..D).map(|i| bf16((0..N).map(|j| pre[j] * x[j * D + i]).sum::<f32>())).collect();
        assert_eq!((input, collapse(&s, &pre, &x, D)), (want.clone(), want), "the collapse rounded once");
        let mut got = x.clone();
        l.post(&mut got, &o, hc).unwrap();
        for k in 0..N {
            for i in 0..D {
                assert_eq!(got[k * D + i], bf16(post[k] * o[i] + (0..N).map(|j| comb[j][k] * x[j * D + i]).sum::<f32>()), "stream {k}, column {i}");
            }
        }
        // (lagged: the head's collapse by the last weights, rounded once before the final norm)
        let m = model(StreamsP { lagged: true, ..s }, Collapse::LastPre);
        let w = [0.4f32, 0.3, 0.2, 0.1];
        let folded: Vec<f32> = (0..D).map(|i| bf16((0..N).map(|j| w[j] * x[j * D + i]).sum::<f32>())).collect();
        assert_eq!(m.final_h_with(&x, None, &w).unwrap(), norm(&m.desc.final_norm, &folded, Some(&m.final_norm), None));
    }

    /// Two layers of attention and a gated MLP, as parallel blocks (`parallel`: the attention's block of `Residual::Parallel`, the MLP's of no norm of its
    /// own) or one block after another (the MLP's own norm, of the attention's weight, of the residual after the attention's add).
    fn parallel_model(parallel: bool) -> RefModel {
        use crate::runtime::kinds::{Attn, AttnRounding, Mixer, Rope};
        let attn = Attn {
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            v_head_dim: 4,
            window: None,
            sinks: false,
            rope: Some(Rope::plain(1e4, 4)),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            gate: None,
            softcap: None,
            bias: false,
            scale: 0.5,
            k_eq_v: false,
            indexer: None,
            rounding: AttnRounding::F32,
            kv_from: None,
            v_scale: 1.0,
            q_pos_scale: None,
            v_res: false,
            q_chan: None,
            gate_scale: None,
            o_norm: None,
            rel: None,
            log_scale: None,
            conv: None,
            clip: None,
            kv_dyn: false,
            token_sinks: false,
            kv_in: false,
            prompt_kept: false,
            two_sided: false,
            block: None,
        };
        let mut layers = Vec::new();
        for k in 0..2 {
            let mut p = Params::new();
            for (role, shape) in [("q", [8, D]), ("k", [4, D]), ("v", [4, D]), ("o", [D, 8])] {
                p.put(role, &shape, fill(&format!("par{k}.{role}"), shape[0] * shape[1], -0.5, 0.5));
            }
            let w = fill(&format!("par{k}.norm"), D, 0.5, 1.5);
            p.put("norm_in", &[D], w.clone());
            let residual = if parallel { Residual::Parallel } else { Residual::Add };
            layers.push(RefLayer::new(Block { norm_in: Norm::rms(1e-6), body: Body::Mixer(Mixer::Attention(attn.clone())), norm_out: None, residual }, D, p));
            let mut f = Params::new();
            for (role, shape) in [("gate", [12, D]), ("up", [12, D]), ("down", [D, 12])] {
                f.put(role, &shape, fill(&format!("par{k}.{role}"), shape[0] * shape[1], -0.5, 0.5));
            }
            let norm = match parallel {
                true => Norm::identity(),
                false => {
                    f.put("norm_in", &[D], w);
                    Norm::rms(1e-6)
                }
            };
            layers.push(RefLayer::new(Block { norm_in: norm, body: Body::Ffn(Ffn::Mlp(mlp())), norm_out: None, residual: Residual::Add }, D, f));
        }
        let desc = ModelDesc {
            hidden: D,
            vocab: 16,
            embed: Embed { scale: 1.0, norm: None, streams: 1, per_layer: None, table: TableAt::Gpu, ngram: None },
            blocks: layers.iter().map(|l| l.block.clone()).collect(),
            final_norm: Norm::rms(1e-6),
            head: Head {
                tied: false,
                softcap: None,
                scale: 1.0,
                collapse: Collapse::None,
                rounding: Rounding::F32,
                correction: false,
                vocab_scale: None,
                masked: None,
            },
            mtp: Vec::new(),
            vision: None,
            rope: None,
        };
        RefModel {
            desc,
            embed: Held::new(vec![16, D], fill("par.embed", 16 * D, -1.0, 1.0)),
            final_norm: fill("par.fn", D, 0.5, 1.5),
            head: Some(Held::new(vec![16, D], fill("par.head", 16 * D, -0.5, 0.5))),
            layers,
            p: Params::new(),
            record: None,
            rounds: false,
            before: Vec::new(),
            slot: Slot::default(),
            order: Vec::new(),
        }
    }

    /// LongCat-Flash's shortcut experts (`Moe::input_of`) with experts that are the identity (`Moe::zero_experts`): a model of the parallel model's two
    /// layers (plain blocks) and a block of experts after them that reads the normed input of the first layer's MLP and adds its output last. By hand,
    /// token by token: the experts' router scores two routed experts and two identity ones by one softmax, chooses the best three of the scores plus the
    /// choice bias (which keeps an identity expert among them on every token), weighs each by its score times 2 with no renormalisation, and an identity
    /// expert adds its weight times that input; the logits over three tokens are the model's to the bit. The block run alone is refused (its input is
    /// another block's), and so is one that reads a later block's.
    #[test]
    fn shortcut_experts_read_an_earlier_input_and_identity_experts_add_it() {
        use crate::runtime::kinds::{Moe, Router, RouterScore};
        let (ne, nz, inter) = (2, 2, 6);
        let moe = Moe {
            router: Router {
                score: RouterScore::Softmax,
                logit_scale: 1.0,
                bias: true,
                groups: None,
                top_k: 3,
                renorm: false,
                scale: 2.0,
                hash: false,
                routers: 1,
                expert_scale: false,
                bias_on_logits: false,
                groups_zero: false,
                learned_scale: false,
                rounded: false,
                capacity: None,
            },
            experts: ne,
            expert: mlp(),
            shared: None,
            shared_gate: false,
            latent: None,
            shared_average: false,
            experts_from: None,
            zero_experts: nz,
            input_of: Some(1),
            sink: 0,
            out_norm: None,
            conv: None,
        };
        let mut p = Params::new();
        p.put("router", &[ne + nz, D], fill("sc.router", (ne + nz) * D, -1.0, 1.0));
        // (expert 3, an identity one, always among the chosen)
        p.put("choice_bias", &[ne + nz], vec![0.0, 0.0, 0.0, 1.0]);
        p.put("experts_gate_up", &[ne, 2 * inter, D], fill("sc.gu", ne * 2 * inter * D, -0.5, 0.5));
        p.put("experts_down", &[ne, D, inter], fill("sc.down", ne * D * inter, -0.5, 0.5));
        let block = Block { norm_in: Norm::identity(), body: Body::Ffn(Ffn::Moe(moe.clone())), norm_out: None, residual: Residual::Add };
        let mut m = parallel_model(false);
        m.layers.push(RefLayer::new(block.clone(), D, p.clone()));
        m.desc.blocks.push(block.clone());
        let tokens = [3u32, 9, 4];
        let got = m.forward(&tokens, 0).unwrap();
        let hand = parallel_model(false);
        let mut caches = [super::super::attention::KvCache::default(), super::super::attention::KvCache::default()];
        let rms = Norm::rms(1e-6);
        let mut zero_taken = 0;
        for (t, &id) in tokens.iter().enumerate() {
            let mut x = hand.embed_row(id as usize);
            let mut shortcut = Vec::new();
            for l in 0..2 {
                let (ab, fb) = (&hand.layers[2 * l], &hand.layers[2 * l + 1]);
                let Body::Mixer(Mixer::Attention(a)) = &ab.block.body else { unreachable!() };
                let h = norm(&rms, &x, ab.p.opt("norm_in"), None);
                let o = super::super::attention::step_valued(a, &ab.p, &mut caches[l], None, &h, None, t as u32).unwrap();
                x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
                let h = norm(&rms, &x, fb.p.opt("norm_in"), None);
                if l == 0 {
                    shortcut = h.clone();
                }
                let f = ffn::mlp(&mlp(), &fb.p, "", &h).unwrap();
                x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
            }
            // (the experts on the first MLP's input: the softmax over all four, the choice by score plus bias, the weights unnormalized times 2)
            let logits = p.prod("router", &shortcut).unwrap();
            let mut sc = logits.clone();
            super::super::softmax(&mut sc);
            let bias = p.vec("choice_bias").unwrap();
            let mut ids: Vec<usize> = (0..ne + nz).collect();
            ids.sort_by(|&a, &b| (sc[b] + bias[b]).total_cmp(&(sc[a] + bias[a])).then(a.cmp(&b)));
            ids.truncate(3);
            let mut y = vec![0f64; D];
            for &e in &ids {
                let w = (sc[e] * 2.0) as f64;
                let out: Vec<f32> = if e >= ne {
                    zero_taken += 1;
                    shortcut.clone()
                } else {
                    let first = matvec_w(p.w("experts_gate_up").unwrap().part(e * 2 * inter * D, 2 * inter * D), D, &shortcut);
                    let hh: Vec<f32> = (0..inter).map(|j| super::super::gated(Act::Silu, first[j], first[inter + j])).collect();
                    matvec_w(p.w("experts_down").unwrap().part(e * D * inter, D * inter), inter, &hh)
                };
                y.iter_mut().zip(&out).for_each(|(a, &v)| *a += w * v as f64);
            }
            x.iter_mut().zip(&y).for_each(|(x, &v)| *x += v as f32);
            assert_eq!(got[t], matvec_w(hand.head_w(), D, &norm(&rms, &x, Some(&hand.final_norm), None)), "token {t}");
        }
        assert!(zero_taken >= tokens.len(), "an identity expert on every token");
        // (alone, or reading a later block, refused)
        assert!(RefLayer::new(block.clone(), D, p.clone()).forward(&[0], &[0], &[3], &mut vec![0.5; D]).unwrap_err().msg.contains("normed input"));
        let mut later = parallel_model(false);
        let late = Block { body: Body::Ffn(Ffn::Moe(Moe { input_of: Some(7), ..moe })), ..block };
        later.layers.insert(0, RefLayer::new(late, D, p));
        assert!(later.forward(&tokens, 0).unwrap_err().msg.contains("not an earlier one"));
    }

    /// A parallel block (`Residual::Parallel`, Cohere's): the attention and the MLP both read the attention's norm of the residual as it was before either,
    /// and the residual takes both outputs, the attention's first, x + a + f; by hand, token by token, against the model's logits over three tokens of two
    /// layers, to the bit. The same blocks one after another (the MLP on its own norm of the residual after the attention's add) give other logits; a
    /// parallel block last, whose normed input no block reads, is refused, and so is one run alone (`RefLayer::forward`).
    #[test]
    fn a_parallel_block_reads_one_normed_input_and_adds_both() {
        let tokens = [3u32, 7, 1];
        let got = parallel_model(true).forward(&tokens, 0).unwrap();
        let mut hand = parallel_model(true);
        let rms = Norm::rms(1e-6);
        for (t, &id) in tokens.iter().enumerate() {
            let mut x = hand.embed_row(id as usize);
            for l in 0..2 {
                let h = norm(&rms, &x, hand.layers[2 * l].p.opt("norm_in"), None);
                let a = hand.layers[2 * l].body(0, t as u32, id, &h).unwrap();
                let f = ffn::mlp(&mlp(), &hand.layers[2 * l + 1].p, "", &h).unwrap();
                x.iter_mut().zip(a.iter().zip(&f)).for_each(|(x, (a, f))| *x = *x + a + f);
            }
            assert_eq!(got[t], matvec_w(hand.head_w(), D, &norm(&rms, &x, Some(&hand.final_norm), None)), "token {t}");
        }
        let one_after_another = parallel_model(false).forward(&tokens, 0).unwrap();
        assert!(one_after_another.iter().zip(&got).all(|(a, b)| a != b));
        let mut last = parallel_model(true);
        last.layers.pop();
        last.desc.blocks.pop();
        assert!(last.forward(&tokens, 0).is_err());
        // (and a parallel block alone, whose next block would read the residual after its add)
        assert!(parallel_model(true).layers[0].forward(&[0], &[0], &[3], &mut vec![0.5; D]).is_err());
    }

    /// A value residual in the model (`Attn::v_res`, Ricursive's): every layer's values read the blend of the layer's normed input and the token's value
    /// source, its embedding times the embedding's scale, the same row at every depth. By hand, token by token (the attention given the source), against
    /// the model's logits over three tokens of two layers, to the bit; `body`, which a check runs a block at a time, puts the token's source itself.
    /// The logits are not the model's without the residual; a layer alone, which has no embedding, is refused.
    #[test]
    fn a_value_residual_reads_the_scaled_embedding_at_every_depth() {
        let with = |on: bool| {
            let mut m = parallel_model(false);
            m.desc.embed.scale = 3.0;
            for (k, l) in m.layers.iter_mut().enumerate() {
                if let Body::Mixer(Mixer::Attention(a)) = &mut l.block.body {
                    a.v_res = on;
                    l.p.put("v_res", &[1], vec![0.3 - 0.5 * k as f32]);
                }
            }
            m.desc.blocks = m.layers.iter().map(|l| l.block.clone()).collect();
            m
        };
        let tokens = [3u32, 7, 1];
        let got = with(true).forward(&tokens, 0).unwrap();
        let (hand, mut by_body) = (with(true), with(true));
        let rms = Norm::rms(1e-6);
        let mut caches = [super::super::attention::KvCache::default(), super::super::attention::KvCache::default()];
        for (t, &id) in tokens.iter().enumerate() {
            let x0: Vec<f32> = hand.embed_row(id as usize).into_iter().map(|v| v * 3.0).collect();
            assert_eq!(hand.value_source(id).unwrap(), x0);
            let (mut x, mut y) = (x0.clone(), x0.clone());
            for l in 0..2 {
                let (ab, fb) = (&hand.layers[2 * l], &hand.layers[2 * l + 1]);
                let Body::Mixer(Mixer::Attention(a)) = &ab.block.body else { unreachable!() };
                let h = norm(&rms, &x, ab.p.opt("norm_in"), None);
                let o = super::super::attention::step_valued(a, &ab.p, &mut caches[l], None, &h, Some(&x0), t as u32).unwrap();
                x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
                let f = ffn::mlp(&mlp(), &fb.p, "", &norm(&rms, &x, fb.p.opt("norm_in"), None)).unwrap();
                x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
                // (and a block at a time through the model's `body`)
                let h = by_body.layers[2 * l].norm_in(&y);
                let o = by_body.body(2 * l, 0, t as u32, id, &h).unwrap();
                y.iter_mut().zip(&o).for_each(|(y, o)| *y += o);
                let h = by_body.layers[2 * l + 1].norm_in(&y);
                let f = by_body.body(2 * l + 1, 0, t as u32, id, &h).unwrap();
                y.iter_mut().zip(&f).for_each(|(y, f)| *y += f);
            }
            assert_eq!(got[t], matvec_w(hand.head_w(), D, &norm(&rms, &x, Some(&hand.final_norm), None)), "token {t}");
            assert_eq!(x, y, "token {t}");
        }
        let without = with(false).forward(&tokens, 0).unwrap();
        assert!(without.iter().zip(&got).all(|(a, b)| a != b));
        assert!(with(true).layers[0].forward(&[0], &[0], &[3], &mut vec![0.5; D]).is_err());
    }

    /// Looped depth (`kinds::Looped`, K4): a run of blocks runs again, pass after pass, over the same weights, each pass's attention with keys and values
    /// of its own, the residual through the model's final norm between passes where the loop says so. By hand, token by token, with a cache a pass and a
    /// layer, against the model's logits over four tokens, to the bit: the whole stack of two layers three times with the norm between passes (Nanbeige's
    /// rule), the same with nothing between, and the second layer alone twice (a section). A sequence fed a token at a time gives the same logits as
    /// the whole prompt (each pass reads its own cache of the positions before). The looped model's logits are not the model's with no loop, nor the
    /// other rule's. Its weights are held once (`bytes`). Every pass starting from the final norm of the residual plus that of the run's entry (Dory's
    /// rule) is the same by hand, the second layer alone run three times so. A loop that is not the model's, one of a single pass, a form not run yet
    /// and a run with a block that names another by its place are refused in words.
    #[test]
    fn a_looped_run_runs_its_blocks_again_with_a_cache_a_pass() {
        use super::super::attention::{step_valued, KvCache};
        use crate::runtime::kinds::{Between, Looped, PassCache};
        let looped = |lp: Looped| -> Result<RefModel> {
            let mut m = parallel_model(false);
            m.layers = RefModel::passes(&lp, std::mem::take(&mut m.layers), &m.desc, &m.final_norm, &m.p)?;
            Ok(m)
        };
        let rms = Norm::rms(1e-6);
        let tokens = [3u32, 7, 1, 5];
        let plain = parallel_model(false).forward(&tokens, 0).unwrap();
        let mut all = Vec::new();
        for lp in [
            Looped::whole(4, 3, Between::FinalNorm),
            Looped::whole(4, 3, Between::AsIs),
            Looped { blocks: (2, 4), passes: 2, between: Between::FinalNorm, cache: PassCache::Own },
            Looped { blocks: (2, 4), passes: 3, between: Between::FinalNormPlusEntry, cache: PassCache::Own },
        ] {
            let mut m = looped(lp).unwrap_or_else(|e| panic!("{lp:?}: {}", e.msg));
            assert_eq!(m.layers.len(), lp.run(4), "{lp:?}");
            assert_eq!(m.bytes(), parallel_model(false).bytes(), "{lp:?}: the weights once");
            let got = m.forward(&tokens, 0).unwrap();
            // (by hand: the model's four blocks, a cache a pass and a layer)
            let hand = parallel_model(false);
            let mut caches: Vec<Vec<KvCache>> = (0..lp.passes).map(|_| vec![KvCache::default(), KvCache::default()]).collect();
            let (first, last) = (lp.blocks.0 / 2, lp.blocks.1 / 2);
            for (t, &id) in tokens.iter().enumerate() {
                let mut x = hand.embed_row(id as usize);
                let mut layer = |x: &mut Vec<f32>, l: usize, pass: usize| {
                    let (ab, fb) = (&hand.layers[2 * l], &hand.layers[2 * l + 1]);
                    let Body::Mixer(Mixer::Attention(a)) = &ab.block.body else { unreachable!() };
                    let h = norm(&rms, x, ab.p.opt("norm_in"), None);
                    let o = step_valued(a, &ab.p, &mut caches[pass][l], None, &h, None, t as u32).unwrap();
                    x.iter_mut().zip(&o).for_each(|(x, o)| *x += o);
                    let f = ffn::mlp(&mlp(), &fb.p, "", &norm(&rms, x, fb.p.opt("norm_in"), None)).unwrap();
                    x.iter_mut().zip(&f).for_each(|(x, f)| *x += f);
                };
                (0..first).for_each(|l| layer(&mut x, l, 0));
                let entry = norm(&rms, &x, Some(&hand.final_norm), None);
                for pass in 0..lp.passes {
                    if lp.between == Between::FinalNormPlusEntry {
                        x = norm(&rms, &x, Some(&hand.final_norm), None).iter().zip(&entry).map(|(a, b)| a + b).collect();
                    }
                    (first..last).for_each(|l| layer(&mut x, l, pass));
                    if lp.between == Between::FinalNorm && pass + 1 < lp.passes {
                        x = norm(&rms, &x, Some(&hand.final_norm), None);
                    }
                }
                (last..2).for_each(|l| layer(&mut x, l, 0));
                assert_eq!(got[t], matvec_w(hand.head_w(), D, &norm(&rms, &x, Some(&hand.final_norm), None)), "{lp:?}: token {t}");
            }
            // (a token at a time: each pass's cache carried from call to call)
            let mut stepped = looped(lp).unwrap();
            for (t, &id) in tokens.iter().enumerate() {
                assert_eq!(stepped.forward(&[id], t as u32).unwrap()[0], got[t], "{lp:?}: token {t} alone");
            }
            assert!(got.iter().zip(&plain).all(|(a, b)| a != b), "{lp:?}: the model with no loop");
            all.push(got);
        }
        assert!(all[0].iter().zip(&all[1]).all(|(a, b)| a != b), "the norm between passes changes the logits");
        let refused = |lp: Looped, words: &str| {
            let e = looped(lp).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{words}: {e}");
        };
        refused(Looped { blocks: (2, 6), ..Looped::whole(4, 2, Between::AsIs) }, "blocks 2..6 of a model of 4");
        refused(Looped::whole(4, 1, Between::AsIs), "two or more");
        refused(Looped { cache: PassCache::Last, ..Looped::whole(4, 2, Between::FinalNorm) }, Looped::LAST_CACHE_NOT_RUN);
        let mut shares = parallel_model(false);
        if let Body::Mixer(Mixer::Attention(a)) = &mut shares.layers[2].block.body {
            a.kv_from = Some(0);
        }
        let e = RefModel::passes(&Looped::whole(4, 2, Between::AsIs), shares.layers, &shares.desc, &shares.final_norm, &shares.p).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("reads another's by its place"), "{e}");
        assert_eq!(Looped { blocks: (2, 4), ..Looped::whole(6, 2, Between::AsIs) }.order(6), [(0, 0), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (4, 0), (5, 0)]);
    }

    /// A model of four layers of an attention and a gated MLP on the normed depth mix, a group a layer, for a run with messages
    /// (`Between::Messages`): the parallel model's parts, layer 2's attention of three inputs (three mixes, a norm each), every layer of layers 1 and 2
    /// with gates of rank 3 (the attention's three and the MLP's), and the model's queries of the messages. `gates` 0 makes every gate's two last
    /// products zero: a gate that hands its input on.
    fn messages_model(gates: f32) -> RefModel {
        use crate::runtime::kinds::{DepthMixP, Mixer};
        let (two, rank) = (parallel_model(false), 3);
        let mut layers = Vec::new();
        for l in 0..4 {
            for (j, src) in two.layers[2 * (l % 2)..][..2].iter().enumerate() {
                let (mut block, mut p) = (src.block.clone(), Params::new());
                for (role, w) in &src.p.t {
                    p.put(
                        role,
                        &w.shape,
                        fill(&format!("msg{l}.{j}.{role}"), w.len(), if role == "norm_in" { 0.5 } else { -0.5 }, if role == "norm_in" { 1.5 } else { 0.5 }),
                    );
                }
                let three = l == 2 && j == 0;
                if let (true, Body::Mixer(Mixer::Attention(a))) = (three, &mut block.body) {
                    a.kv_in = true;
                    p.put("k_in_norm", &[D], fill("msg.kn", D, 0.5, 1.5));
                    p.put("v_in_norm", &[D], fill("msg.vn", D, 0.5, 1.5));
                }
                let queries = if three { 3 } else { 1 };
                block.residual = Residual::DepthMix(DepthMixP { starts: j == 0, normed: true, queries });
                if l > 0 || j == 1 {
                    p.put("mix_query", &[queries, D], fill(&format!("msg{l}.{j}.mix"), queries * D, -2.0, 2.0));
                }
                if l == 1 || l == 2 {
                    for g in if j == 0 { &["msg", "msg_k", "msg_v"][..] } else { &["msg"][..] } {
                        p.put(&format!("{g}_down"), &[rank, 2 * D], fill(&format!("msg{l}.{j}.{g}.down"), rank * 2 * D, -0.5, 0.5));
                        p.put(&format!("{g}_forget"), &[D, rank], fill(&format!("msg{l}.{j}.{g}.forget"), D * rank, -gates, gates));
                        p.put(&format!("{g}_gain"), &[D, rank], fill(&format!("msg{l}.{j}.{g}.gain"), D * rank, -gates, gates));
                    }
                }
                layers.push(RefLayer::new(block, D, p));
            }
        }
        let mut m = two;
        m.desc.blocks = layers.iter().map(|l| l.block.clone()).collect();
        m.desc.head.collapse = Collapse::NormedMix;
        m.p.put("out_mix_query", &[D], fill("msg.out", D, -2.0, 2.0));
        m.p.put("msg_queries", &[4, D], fill("msg.q", 4 * D, -2.0, 2.0));
        m.p.put("msg_kv_queries", &[4, D], fill("msg.kv", 4 * D, -2.0, 2.0));
        m.layers = layers;
        m
    }

    /// Inkling 2 Mini's looped run (`Between::Messages`) by hand, on a model of four layers on the normed depth mix whose layers 1 and 2 run three times.
    /// A token's first pass is the model's with no loop. Each later pass starts from the depth mix's state as layer 1 found it (the embedding a source,
    /// layer 0's output the open group), and every input of its layers takes a message: the normed mix, by a row of the model's queries, of the one
    /// group the pass before closed after its first (layer 1's output) and the residual it left (layer 2's). Layer 1's attention reads one mix, so its
    /// three inputs are that mix through three gates, under its one norm; layer 2's reads three mixes, each through its own gate and its own norm; a
    /// feed-forward's one mix goes through one gate. The gate is written out: the two normed and rounded to bf16 side by side, the first product
    /// rounded to bf16, one minus the tanh of the second times the input plus the tanh of the third times the message. The logits are the model's,
    /// in a batch and a token at a time. With gates that hand their input on (products of zeros) the model is the hand's with no message, which is not
    /// the gated one: the messages change the logits. Refused: a run from the model's first block, and one that does not start where a group does.
    #[test]
    fn a_run_with_messages_starts_each_pass_again_and_gates_a_message_into_every_input() {
        use super::super::attention::{step_valued, KvCache};
        use crate::runtime::kinds::{Attn, Between, Looped, Mixer, PassCache};
        let lp = Looped { blocks: (2, 6), passes: 3, between: Between::Messages { rank: 3 }, cache: PassCache::Own };
        let looped = |gates: f32| -> RefModel {
            let mut m = messages_model(gates);
            m.layers = RefModel::passes(&lp, std::mem::take(&mut m.layers), &m.desc, &m.final_norm, &m.p).unwrap_or_else(|e| panic!("{}", e.msg));
            m
        };
        let rms = Norm::rms(1e-6);
        let tokens = [3u32, 7, 1, 5];
        // (the normed mix by hand: each source over its RMS, scored by the query over sqrt(D), the softmax's weights of the normed sources)
        let mix = |srcs: &[&Vec<f32>], q: &[f32]| -> Vec<f32> {
            let n: Vec<Vec<f32>> =
                srcs.iter().map(|v| v.iter().map(|x| x / (v.iter().map(|x| x * x).sum::<f32>() / D as f32 + 1e-6).sqrt()).collect()).collect();
            let s: Vec<f32> = n.iter().map(|v| v.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() / (D as f32).sqrt()).collect();
            let top = s.iter().copied().fold(f32::MIN, f32::max);
            let z: f32 = s.iter().map(|x| (x - top).exp()).sum();
            (0..D).map(|i| n.iter().zip(&s).map(|(v, x)| (x - top).exp() / z * v[i]).sum()).collect()
        };
        // (the gate by hand)
        let gate = |h: &[f32], m: &[f32], p: &Params, g: &str| -> Vec<f32> {
            let unit = |v: &[f32]| {
                v.iter().map(|x| crate::runtime::reference::bf16(x / (v.iter().map(|x| x * x).sum::<f32>() / D as f32 + 1e-6).sqrt())).collect::<Vec<f32>>()
            };
            let pair = [unit(h), unit(m)].concat();
            let w = |role: &str| p.vec(&format!("{g}_{role}")).unwrap();
            let low: Vec<f32> =
                w("down").chunks(2 * D).map(|r| crate::runtime::reference::bf16(r.iter().zip(&pair).map(|(a, b)| a * b).sum::<f32>())).collect();
            let of = |m: &[f32], i: usize| m[i * low.len()..][..low.len()].iter().zip(&low).map(|(a, b)| a * b).sum::<f32>().tanh();
            (0..D).map(|i| (1.0 - of(w("forget"), i)) * h[i] + of(w("gain"), i) * m[i]).collect()
        };
        let by_hand = |with: bool, gates: f32| -> Vec<Vec<f32>> {
            let hand = messages_model(gates);
            let mut caches: Vec<Vec<KvCache>> = (0..3).map(|_| (0..4).map(|_| KvCache::default()).collect()).collect();
            let mut out = Vec::new();
            for (t, &id) in tokens.iter().enumerate() {
                let (mut sources, mut partial): (Vec<Vec<f32>>, Vec<f32>) = (Vec::new(), hand.embed_row(id as usize));
                let mut layer = |sources: &mut Vec<Vec<f32>>, partial: &mut Vec<f32>, l: usize, pass: usize, bank: Option<&[Vec<f32>]>| {
                    let (ab, fb) = (&hand.layers[2 * l], &hand.layers[2 * l + 1]);
                    let Body::Mixer(Mixer::Attention(a)) = &ab.block.body else { unreachable!() };
                    let all = |s: &Vec<Vec<f32>>, p: &Vec<f32>| s.iter().chain([p]).cloned().collect::<Vec<Vec<f32>>>();
                    let now = all(sources, partial);
                    let now: Vec<&Vec<f32>> = now.iter().collect();
                    let mut inputs: Vec<Vec<f32>> = match (sources.is_empty(), a.kv_in) {
                        (true, _) => vec![partial.clone()],
                        (false, false) => vec![mix(&now, ab.p.vec("mix_query").unwrap())],
                        (false, true) => ab.p.vec("mix_query").unwrap().chunks(D).map(|q| mix(&now, q)).collect(),
                    };
                    // (the layer opens a group: the open one closes)
                    sources.push(partial.clone());
                    let (rows, kv) = (hand.p.vec("msg_queries").unwrap(), hand.p.vec("msg_kv_queries").unwrap());
                    let i = l.wrapping_sub(1);
                    if let Some(bank) = bank {
                        let bank: Vec<&Vec<f32>> = bank.iter().collect();
                        let qs = [&rows[2 * i * D..][..D], &kv[2 * i * D..][..D], &kv[(2 * i + 1) * D..][..D]];
                        inputs = (0..3).map(|s| gate(&inputs[s.min(inputs.len() - 1)], &mix(&bank, qs[s]), &ab.p, ["msg", "msg_k", "msg_v"][s])).collect();
                    }
                    let roles = if a.kv_in { ["norm_in", "k_in_norm", "v_in_norm"] } else { ["norm_in"; 3] };
                    let h: Vec<f32> = inputs.iter().zip(roles).flat_map(|(x, r)| norm(&rms, x, ab.p.opt(r), None)).collect();
                    let o = step_valued(&Attn { kv_in: inputs.len() == 3, ..a.clone() }, &ab.p, &mut caches[pass][l], None, &h, None, t as u32).unwrap();
                    *partial = o;
                    let now = all(sources, partial);
                    let now: Vec<&Vec<f32>> = now.iter().collect();
                    let mut input = mix(&now, fb.p.vec("mix_query").unwrap());
                    if let Some(bank) = bank {
                        let bank: Vec<&Vec<f32>> = bank.iter().collect();
                        input = gate(&input, &mix(&bank, &rows[(2 * i + 1) * D..][..D]), &fb.p, "msg");
                    }
                    let f = ffn::mlp(&mlp(), &fb.p, "", &norm(&rms, &input, fb.p.opt("norm_in"), None)).unwrap();
                    partial.iter_mut().zip(&f).for_each(|(p, f)| *p += f);
                };
                layer(&mut sources, &mut partial, 0, 0, None);
                let kept = (sources.clone(), partial.clone());
                let mut bank: Option<Vec<Vec<f32>>> = None;
                for pass in 0..3 {
                    if pass > 0 {
                        // (the pass before's groups after its first, then the residual it left; the state put back)
                        bank = Some(sources[kept.0.len() + 1..].iter().chain([&partial]).cloned().collect());
                        assert_eq!(bank.as_ref().unwrap().len(), 2);
                        (sources, partial) = kept.clone();
                    }
                    for l in 1..3 {
                        layer(&mut sources, &mut partial, l, pass, bank.as_deref().filter(|_| with));
                    }
                }
                layer(&mut sources, &mut partial, 3, 0, None);
                let now: Vec<&Vec<f32>> = sources.iter().chain([&partial]).collect();
                let y = norm(&rms, &mix(&now, hand.p.vec("out_mix_query").unwrap()), Some(&hand.final_norm), None);
                out.push(matvec_w(hand.head_w(), D, &y));
            }
            out
        };
        let near = |a: &[Vec<f32>], b: &[Vec<f32>]| a.iter().flatten().zip(b.iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let mut m = looped(0.5);
        assert_eq!(m.layers.len(), 16);
        assert_eq!(m.bytes(), messages_model(0.5).bytes(), "the weights once");
        let got = m.forward(&tokens, 0).unwrap();
        let hand = by_hand(true, 0.5);
        assert!(near(&got, &hand) < 2e-5, "the model's logits against the hand's: {}", near(&got, &hand));
        let mut stepped = looped(0.5);
        for (t, &id) in tokens.iter().enumerate() {
            assert_eq!(stepped.forward(&[id], t as u32).unwrap()[0], got[t], "token {t} alone");
        }
        // (gates that hand their input on: the passes with no message, which the messages are not)
        let open = looped(0.0).forward(&tokens, 0).unwrap();
        let none = by_hand(false, 0.0);
        assert!(near(&open, &none) < 2e-5, "gates of zeros against the hand's with no message: {}", near(&open, &none));
        assert!(near(&by_hand(false, 0.5), &hand) > 1e-2, "the messages change the logits");
        let refused = |lp: Looped, words: &str| {
            let m = messages_model(0.5);
            let e = RefModel::passes(&lp, m.layers, &m.desc, &m.final_norm, &m.p).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{words}: {e}");
        };
        refused(Looped { blocks: (0, 4), ..lp }, "after a block or more");
        refused(Looped { blocks: (3, 7), ..lp }, "its first block opening a group");
        refused(Looped { between: Between::AsIs, ..lp }, "a depth mix");
        let mut short = messages_model(0.5);
        short.p.put("msg_queries", &[2, D], vec![0.0; 2 * D]);
        let e = RefModel::passes(&lp, short.layers, &short.desc, &short.final_norm, &short.p).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("msg_queries is not [4, 8]"), "{e}");
    }

    /// Lagged mHC (DeepSeek-V4.1): a block's input is the streams weighed by the previous block's own input weights, the first block's by
    /// stream 0 alone, the head's by the last block's; written out by hand for two blocks it is the model's logits to the bit, and other
    /// logits than mHC's own-weights wiring.
    #[test]
    fn lagged_mhc_hands_each_blocks_weights_to_the_next() {
        let (s, tokens) = (streams(true), [3u32, 7, 1]);
        let mut m = model(s, Collapse::LastPre);
        let got = m.forward(&tokens, 0).unwrap();
        let n = |x: &[f32], w: Option<&[f32]>| norm(&Norm::rms(1e-6), x, w, None);
        let weigh = |w: &[f32], x: &[f32]| -> Vec<f32> { (0..D).map(|i| (0..N).map(|j| w[j] * x[j * D + i]).sum()).collect() };
        for (t, &id) in tokens.iter().enumerate() {
            let mut x: Vec<f32> = (0..N).flat_map(|_| m.embed_row(id as usize)).collect();
            let mut prev = vec![1.0, 0.0, 0.0, 0.0];
            for l in &m.layers {
                let (pre, post, comb) = hc_weights(&s, &l.p, &x).unwrap();
                let o = ffn::mlp(&mlp(), &l.p, "", &n(&weigh(&prev, &x), l.p.opt("norm_in"))).unwrap();
                let old = x.clone();
                for k in 0..N {
                    for i in 0..D {
                        x[k * D + i] = post[k] * o[i] + (0..N).map(|j| comb[j][k] * old[j * D + i]).sum::<f32>();
                    }
                }
                prev = pre;
            }
            assert_eq!(got[t], matvec_w(m.head_w(), D, &n(&weigh(&prev, &x), Some(&m.final_norm))), "token {t}");
        }
        let own = model(streams(false), Collapse::Mean).forward(&tokens, 0).unwrap();
        assert!(own.iter().zip(&got).all(|(a, b)| a != b));
        // (a lagged block alone has no input weights to take)
        assert!(block(0, s).pre(&vec![0.5; N * D]).is_err());
    }

    /// Where asked, the forward pass keeps the residual after each layer's last block (its feed-forward): every token's streams, the last the head's input.
    #[test]
    fn a_recorded_pass_keeps_each_layers_residual() {
        let tokens = [3u32, 7, 1];
        let mut m = model(streams(false), Collapse::Mean);
        m.record = Some(Vec::new());
        let logits = m.forward(&tokens, 0).unwrap();
        let r = m.record.take().unwrap();
        assert_eq!((r.len(), r[0].len()), (2, tokens.len() * N * D));
        assert_ne!(r[0], r[1]);
        let mut again = model(streams(false), Collapse::Mean);
        assert_eq!(again.forward(&tokens, 0).unwrap(), logits, "recording leaves the logits as they are");
        assert!(again.record.is_none());
    }

    /// The streams' norm with its epsilon outside the root (`StreamsP::eps_outside`): the mixing weights are of the streams times 1 / (rms + eps), by hand
    /// from the definition, in a block and in the hyper-head (which norms as the model's streams do); the other form is 1 / sqrt(mean + eps), another
    /// number wherever the epsilon is not nothing beside the streams, and the same one as the epsilon goes to 0.
    #[test]
    fn the_streams_norm_has_its_epsilon_where_the_kind_says() {
        use crate::runtime::reference::{matvec, sigmoid};
        let eps = 0.25f32;
        let inside = StreamsP { norm_eps: eps, ..streams(false) };
        let outside = StreamsP { eps_outside: true, ..inside };
        let x = fill("outside.x", N * D, -2.0, 2.0);
        let mean = x.iter().map(|v| v * v).sum::<f32>() / (N * D) as f32;
        assert_eq!((inside.norm_factor(&x), outside.norm_factor(&x)), (1.0 / (mean + eps).sqrt(), 1.0 / (mean.sqrt() + eps)));
        // (a block's weights: the input's by hand, pre_j = sigmoid((hc_fn x / (rms + eps))_j scale_0 + base_j) + hc_eps)
        let l = block(0, outside);
        let (pre, post, comb) = hc_weights(&outside, &l.p, &x).unwrap();
        let r = 1.0 / (mean.sqrt() + eps);
        let w = matvec(l.p.vec("hc_fn").unwrap(), N * D, &x.iter().map(|v| v * r).collect::<Vec<_>>());
        let base = l.p.vec("hc_base").unwrap();
        for j in 0..N {
            assert_eq!(pre[j], sigmoid(w[j] * 0.7 + base[j]) + 1e-6, "pre {j}");
            assert_eq!(post[j], 2.0 * sigmoid(w[N + j] * 0.9 + base[N + j]), "post {j}");
        }
        let (pre_in, post_in, comb_in) = hc_weights(&inside, &l.p, &x).unwrap();
        assert!(pre != pre_in && post != post_in && comb != comb_in, "the two forms are two functions");
        // (the same function as the epsilon goes: at 0 the two are the same bits or a rounding apart)
        let (a, b) = (StreamsP { norm_eps: 0.0, ..inside }.norm_factor(&x), StreamsP { norm_eps: 0.0, ..outside }.norm_factor(&x));
        assert!((a - b).abs() <= a * 2.0 * f32::EPSILON, "{a} {b}");
        // (the hyper-head: the model's streams' form)
        for s in [inside, outside] {
            let mut m = model(s, Collapse::Weighted { eps: 1e-6, norm_eps: eps });
            m.p.put("out_hc_fn", &[N, N * D], fill("outside.fn", N * N * D, -0.5, 0.5));
            m.p.put("out_hc_base", &[N], fill("outside.base", N, -0.5, 0.5));
            m.p.put("out_hc_scale", &[1], vec![0.8]);
            let r = s.norm_factor(&x);
            let mixes = matvec(m.p.vec("out_hc_fn").unwrap(), N * D, &x.iter().map(|v| v * r).collect::<Vec<_>>());
            let w: Vec<f32> = (0..N).map(|j| sigmoid(mixes[j] * 0.8 + m.p.vec("out_hc_base").unwrap()[j]) + 1e-6).collect();
            let folded: Vec<f32> = (0..D).map(|i| (0..N).map(|j| w[j] * x[j * D + i]).sum::<f32>()).collect();
            assert_eq!(m.final_h(&x, None).unwrap(), norm(&m.desc.final_norm, &folded, Some(&m.final_norm), None), "{s:?}");
        }
        // (said in a description's text only where it is set)
        assert!(!format!("{inside:?}").contains("eps_outside") && format!("{outside:?}").ends_with("eps_outside: true }"));
    }

    /// Streams that do not mix (`StreamsP::apart`, Hunyuan's independent hyper-connections), by hand from the definition on bf16 streams that round
    /// once: the weights are of the product of the streams as they are times the norm's factor; the block's input is the streams weighed by pre, rounded;
    /// each stream then adds its own post times the block's output to itself and reads no other stream (changing stream 2 moves stream 0's new value
    /// only through the weights, which here are held); post is the magnitude times a sigmoid plus eps, so it is under magnitude + eps and above eps.
    /// The hyper-head over them takes its product the same way. mHC's roles are another shape and are refused.
    #[test]
    fn streams_that_do_not_mix_each_add_their_own_weight_of_the_output() {
        use crate::runtime::reference::{bf16, matvec, sigmoid};
        let (eps, norm_eps, magnitude) = (1e-3f32, 1e-5f32, 2.5f32);
        let s = StreamsP { sinkhorn_iters: 0, eps, norm_eps, rounding: Rounding::Once, apart: Some(magnitude), ..streams(false) };
        let mut p = Params::new();
        p.put("hc_fn", &[2 * N, N * D], fill("apart.fn", 2 * N * N * D, -0.5, 0.5));
        p.put("hc_base", &[2 * N], fill("apart.base", 2 * N, -0.5, 0.5));
        p.put("hc_scale", &[2], vec![0.7, 1.3]);
        let l = RefLayer::new(Block { norm_in: Norm::rms(1e-6), body: Body::Ffn(Ffn::Mlp(mlp())), norm_out: None, residual: Residual::Streams(s) }, D, p);
        let x: Vec<f32> = fill("apart.x", N * D, -2.0, 2.0).into_iter().map(bf16).collect();
        let o = fill("apart.o", D, -1.0, 1.0);
        let r = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() / (N * D) as f32 + norm_eps).sqrt();
        let w: Vec<f32> = matvec(l.p.vec("hc_fn").unwrap(), N * D, &x).into_iter().map(|v| v * r).collect();
        let base = l.p.vec("hc_base").unwrap();
        let pre: Vec<f32> = (0..N).map(|i| sigmoid(w[i] * 0.7 + base[i]) + eps).collect();
        let post: Vec<f32> = (0..N).map(|i| magnitude * sigmoid(w[N + i] * 1.3 + base[N + i]) + eps).collect();
        let (got_pre, got_post, comb) = hc_weights(&s, &l.p, &x).unwrap();
        assert_eq!((got_pre, got_post), (pre.clone(), post.clone()));
        assert!(
            post.iter().all(|&v| v > eps && v < magnitude + eps) && comb.iter().enumerate().all(|(j, row)| (0..N).all(|k| row[k] == (j == k) as u8 as f32))
        );
        let (input, hc) = l.pre(&x).unwrap();
        assert_eq!(input, (0..D).map(|i| bf16((0..N).map(|j| pre[j] * x[j * D + i]).sum::<f32>())).collect::<Vec<_>>());
        let mut got = x.clone();
        l.post(&mut got, &o, hc.clone()).unwrap();
        for k in 0..N {
            for i in 0..D {
                assert_eq!(got[k * D + i], bf16(post[k] * o[i] + x[k * D + i]), "stream {k}, column {i}");
            }
        }
        // (no stream reads another: with the same weights, another stream 2 leaves the others' new values as they were)
        let mut other = x.clone();
        other[2 * D..3 * D].iter_mut().for_each(|v| *v = bf16(*v * 0.5 + 0.25));
        l.post(&mut other, &o, hc).unwrap();
        assert!((0..N).all(|k| (other[k * D..][..D] == got[k * D..][..D]) == (k != 2)));
        // (mHC on the same streams mixes them: its roles are of another shape, and these are not its)
        assert!(hc_weights(&StreamsP { apart: None, ..s }, &l.p, &x).is_err());
        assert!(hc_weights(&s, &block(0, s).p, &x).unwrap_err().msg.contains("that do not mix"));
        // (the hyper-head over them: the product of the streams as they are, then the norm's factor)
        let mut m = model(s, Collapse::Weighted { eps, norm_eps });
        m.p.put("out_hc_fn", &[N, N * D], fill("apart.out", N * N * D, -0.5, 0.5));
        m.p.put("out_hc_base", &[N], fill("apart.out_base", N, -0.5, 0.5));
        m.p.put("out_hc_scale", &[1], vec![0.8]);
        let mixes: Vec<f32> = matvec(m.p.vec("out_hc_fn").unwrap(), N * D, &x).into_iter().map(|v| v * r).collect();
        let hw: Vec<f32> = (0..N).map(|j| sigmoid(mixes[j] * 0.8 + m.p.vec("out_hc_base").unwrap()[j]) + eps).collect();
        let folded: Vec<f32> = (0..D).map(|i| bf16((0..N).map(|j| hw[j] * x[j * D + i]).sum::<f32>())).collect();
        assert_eq!(m.final_h(&x, None).unwrap(), norm(&m.desc.final_norm, &folded, Some(&m.final_norm), None));
        // (said in a description's text only where it is set)
        assert!(!format!("{:?}", streams(false)).contains("apart") && format!("{s:?}").ends_with("rounding: Once, apart: 2.5 }"));
    }

    /// A matrix the checkpoint stores transposed loads turned, so that a product by the role is the stored matrix's by columns; three stored scalars load as
    /// the one vector of their role, in the order named; a tensor that is no matrix is refused where it is to be turned.
    #[test]
    fn a_transposed_matrix_and_scalars_apart_load_as_their_roles() {
        let stored = fill("turn.w", 5 * 3, -1.0, 1.0);
        let src = |n: &str| match n {
            "w" => Some((vec![5, 3], stored.clone())),
            "a" => Some((vec![1], vec![0.25])),
            "b" => Some((vec![1], vec![0.5])),
            "c" => Some((vec![1], vec![0.75])),
            "v" => Some((vec![7], vec![0.0; 7])),
            _ => None,
        };
        let (shape, w) = load(&src, "hc_fn", &Source::Transposed("w".into())).unwrap();
        assert_eq!(shape, [3, 5]);
        for i in 0..3 {
            for j in 0..5 {
                assert_eq!(w[i * 5 + j], stored[j * 3 + i], "row {i}, column {j}");
            }
        }
        // (the role's product of x is the stored matrix's columns weighed by x: x^T W_stored)
        let x = fill("turn.x", 5, -1.0, 1.0);
        let by_columns: Vec<f32> = (0..3).map(|i| (0..5).map(|j| stored[j * 3 + i] as f64 * x[j] as f64).sum::<f64>() as f32).collect();
        assert_eq!(crate::runtime::reference::matvec(&w, 5, &x), by_columns);
        let names = ["a", "b", "c"].map(String::from).to_vec();
        assert_eq!(load(&src, "hc_scale", &Source::Rows(names)).unwrap(), (vec![3], vec![0.25, 0.5, 0.75]));
        assert!(load(&src, "hc_fn", &Source::Transposed("v".into())).unwrap_err().msg.contains("stored transposed"));
        assert_eq!(Source::Transposed("w".into()).names(), ["w"]);
    }

    /// A stack of experts' matrices each stored transposed (Ergo's `up_proj` [experts, in, out]) loads as the role's [experts, out, in], each expert's
    /// matrix turned on its own: expert e's row i, column j is the stack's expert e at row j, column i.
    #[test]
    fn a_stack_of_transposed_matrices_loads_each_turned() {
        let stored = fill("turn.stack", 2 * 5 * 3, -1.0, 1.0);
        let src = |n: &str| (n == "s").then(|| (vec![2, 5, 3], stored.clone()));
        let (shape, w) = load(&src, "experts_up", &Source::Transposed("s".into())).unwrap();
        assert_eq!(shape, [2, 3, 5]);
        for e in 0..2 {
            for i in 0..3 {
                for j in 0..5 {
                    assert_eq!(w[e * 15 + i * 5 + j], stored[e * 15 + j * 3 + i], "expert {e}, row {i}, column {j}");
                }
            }
        }
    }

    /// Two stacks of experts' matrices that are the two parts of each expert's matrix (Step5's `moe.gate_proj.weight` and `moe.up_proj.weight` as
    /// `experts_gate_up`) load as the role's [experts, the rows' sum, cols]: expert e's rows of the first, then its rows of the second, not the one
    /// stack after the other. Matrices of no stack are joined by rows as they were, and so are three-dimensional tensors of any role that is not the
    /// routed experts' (a mixer's convolutions, [channels, 1, taps] each, one under the other). Stacks of another count of experts or another width
    /// are refused.
    #[test]
    fn two_stacks_of_experts_load_as_each_experts_rows_of_one_then_the_other() {
        let (gate, up) = (fill("stacks.gate", 3 * 2 * 4, -1.0, 1.0), fill("stacks.up", 3 * 5 * 4, -1.0, 1.0));
        let src = |n: &str| match n {
            "gate" => Some((vec![3, 2, 4], gate.clone())),
            "up" => Some((vec![3, 5, 4], up.clone())),
            "fewer" => Some((vec![2, 5, 4], up[..40].to_vec())),
            "wider" => Some((vec![3, 4, 5], up.clone())),
            "m" => Some((vec![2, 4], gate[..8].to_vec())),
            _ => None,
        };
        let rows = |names: &[&str]| load(&src, "experts_gate_up", &Source::Rows(names.iter().map(|n| n.to_string()).collect()));
        let (shape, w) = rows(&["gate", "up"]).unwrap();
        assert_eq!(shape, [3, 7, 4]);
        for e in 0..3 {
            assert_eq!(w[e * 28..][..8], gate[e * 8..][..8], "expert {e}'s gate");
            assert_eq!(w[e * 28 + 8..][..20], up[e * 20..][..20], "expert {e}'s up");
        }
        // (matrices: one under the other, as they were; a stack alone: itself)
        assert_eq!(rows(&["m", "m"]).unwrap(), (vec![4, 4], [&gate[..8], &gate[..8]].concat()));
        assert_eq!(rows(&["up"]).unwrap(), (vec![3, 5, 4], up.clone()));
        // (another role's three-dimensional tensors, a mixer's convolutions: one under the other, their unit dimension dropped as it was)
        let convs = |n: &str| (n == "a" || n == "b").then(|| (vec![3, 1, 4], gate[..12].to_vec()));
        let names = vec!["a".to_string(), "b".to_string()];
        assert_eq!(load(&convs, "conv", &Source::Rows(names)).unwrap(), (vec![6, 4], [&gate[..12], &gate[..12]].concat()));
        assert!(rows(&["gate", "fewer"]).unwrap_err().msg.contains("fewer: [2, 5, 4] is no stack of 3 experts' matrices of 4 columns"));
        assert!(rows(&["gate", "wider"]).unwrap_err().msg.contains("wider: [3, 4, 5] is no stack of 3 experts' matrices of 4 columns"));
    }

    /// The logits' four-part correction (`Head::correction`). In f32 it is the formula, region by region, by hand: nothing between the ranges, a line
    /// below the first and above the second, a square added below the third and above the fourth. Where the head rounds `Twice` every operation rounds
    /// to bf16: written out a second time step by step on values no step of which is exact, and another number than the f32 form's. A NaN stays one. A
    /// model's logits are its head's, corrected with the model's own two roles; a head that says the correction without them is refused.
    #[test]
    fn the_logits_correction_is_the_formula_and_rounds_every_operation_where_the_head_does() {
        use crate::runtime::reference::bf16;
        let h =
            |rounding| Head { tied: false, softcap: None, scale: 1.0, collapse: Collapse::Mean, rounding, correction: true, vocab_scale: None, masked: None };
        let (r, t) = ([-3.0f32, 5.0, -8.0, 10.0], [0.25f32, -0.125, 0.0625, -0.03125]);
        let f = h(Rounding::F32);
        assert_eq!(correct(&f, &r, &t, 1.0), 1.0);
        assert_eq!(correct(&f, &r, &t, -4.0), -4.0 + 0.25 * 1.0);
        assert_eq!(correct(&f, &r, &t, 7.0), 7.0 - 0.125 * 2.0);
        assert_eq!(correct(&f, &r, &t, -10.0), -10.0 + 0.25 * 7.0 + 0.0625 * 4.0);
        assert_eq!(correct(&f, &r, &t, 12.0), 12.0 - 0.125 * 7.0 - 0.03125 * 4.0);
        assert!(correct(&f, &r, &t, f32::NAN).is_nan());
        // (rounded: ranges and factors as a checkpoint holds them, bf16 values, and bf16 logits)
        let tw = h(Rounding::Twice);
        let (r, t) = ([-3.137f32, 5.291, -8.513, 10.77].map(bf16), [0.2713f32, -0.1317, 0.0619, -0.0331].map(bf16));
        let (b, relu) = (bf16, |v: f32| v.max(0.0));
        let mut differ = 0;
        for x in [-11.3371f32, 13.7719, 0.4321, -3.3001, 5.4007, -8.6113, 10.9003, -47.11, 63.02].map(bf16) {
            let (lo, hi, lo2, hi2) = (b(relu(r[0] - x)), b(relu(x - r[1])), b(relu(r[2] - x)), b(relu(x - r[3])));
            let y = b(x + b(t[0] * lo));
            let y = b(y + b(t[1] * hi));
            let y = b(y + b(t[2] * b(lo2 * lo2)));
            let y = b(y + b(t[3] * b(hi2 * hi2)));
            assert_eq!(correct(&tw, &r, &t, x), y, "{x}");
            assert_eq!(y, bf16(y), "a bf16 logit out");
            differ += (correct(&f, &r, &t, x) != y) as usize;
        }
        assert!(differ >= 4, "the rounded form is another number on {differ} of 9");
        // (a model: the head's logits, each corrected, by the model's own roles)
        let tokens = [3u32, 7, 1];
        let plain = {
            let mut m = model(streams(false), Collapse::Mean);
            m.desc.head.rounding = Rounding::Twice;
            m.forward(&tokens, 0).unwrap()
        };
        let mut m = model(streams(false), Collapse::Mean);
        m.desc.head = tw;
        assert!(m.forward(&tokens, 0).unwrap_err().msg.contains("logit_ranges"));
        m.p.put("logit_ranges", &[4], vec![-0.25, 0.25, -0.5, 0.5].into_iter().map(bf16).collect());
        m.p.put("logit_ts", &[4], t.to_vec());
        let got = m.forward(&tokens, 0).unwrap();
        let (mr, mut moved) = (m.p.vec("logit_ranges").unwrap().to_vec(), 0);
        for (g, p) in got.iter().zip(&plain) {
            for (a, &z) in g.iter().zip(p) {
                assert_eq!(*a, correct(&tw, &mr, &t, z));
                moved += (*a != z) as usize;
            }
        }
        assert!(moved > 8, "{moved} logits past a range");
        m.p.put("logit_ts", &[3], vec![0.0; 3]);
        assert!(m.forward(&tokens, 0).unwrap_err().msg.contains("where each is four"));
        // (said in a description's text only where it is set)
        assert!(
            format!("{tw:?}").ends_with("rounding: Twice, correction: true }") && !format!("{:?}", Head { correction: false, ..tw }).contains("correction")
        );
    }

    /// The head's rounding points (`Head::rounding`): none in f32; the product's output alone; or a bf16 tensor between operations, as transformers
    /// soft-caps a bf16 model's logits (`/ cap`, `tanh`, `* cap`, each rounded). By hand.
    #[test]
    fn the_head_rounds_where_it_says() {
        use crate::runtime::reference::bf16;
        let h = |rounding, scale| Head {
            tied: true,
            softcap: Some(30.0),
            scale,
            collapse: Collapse::None,
            rounding,
            correction: false,
            vocab_scale: None,
            masked: None,
        };
        let z = 23.456_79f32;
        assert_eq!(logit(&h(Rounding::F32, 1.0), z), 30.0 * (z / 30.0).ltanh());
        assert_eq!(logit(&h(Rounding::Once, 1.0), z), 30.0 * (bf16(z) / 30.0).ltanh());
        let release = bf16(bf16(bf16(bf16(z) / 30.0).ltanh()) * 30.0);
        assert_eq!(logit(&h(Rounding::Twice, 1.0), z), release);
        assert_ne!(release, 30.0 * (z / 30.0).ltanh());
        // (the scale's product rounded too, before the cap)
        assert_eq!(logit(&h(Rounding::Twice, 0.5), z), bf16(bf16(bf16(bf16(bf16(z) * 0.5) / 30.0).ltanh()) * 30.0));
        // (no cap: the product, rounded where the head rounds)
        let bare = Head { softcap: None, ..h(Rounding::Twice, 1.0) };
        assert_eq!((logit(&bare, z), logit(&Head { rounding: Rounding::F32, ..bare }, z)), (bf16(z), z));
    }
    /// The entries a head never writes (`Head::masked`) are `Head::MASKED` whatever the product, the scale and the cap make of them, and the others are
    /// as they were; the value is the one a byte fill of fe writes over a bf16 logit, and beside any logit its exp is 0.
    #[test]
    fn masked_entries_are_the_fill() {
        let h = Head {
            tied: false,
            softcap: Some(30.0),
            scale: 0.5,
            collapse: Collapse::None,
            rounding: Rounding::Once,
            correction: false,
            vocab_scale: None,
            masked: Some((3, 5)),
        };
        let l = Logits { head: h, fix: None, chan: None };
        let open = Logits { head: Head { masked: None, ..h }, fix: None, chan: None };
        for v in 0..7 {
            let z = v as f32 * 9.0 - 20.0;
            let want = if (3..5).contains(&v) { Head::MASKED } else { open.one_at(v, z) };
            assert_eq!(l.one_at(v, z).to_bits(), want.to_bits(), "entry {v}");
        }
        assert_eq!(Head::MASKED.to_bits() >> 16, 0xfefe);
        assert_eq!((Head::MASKED, super::super::bf16(Head::MASKED), (Head::MASKED - 30.0).lexp()), (-1.984375 * 2f32.powi(126), Head::MASKED, 0.0));
    }
}
