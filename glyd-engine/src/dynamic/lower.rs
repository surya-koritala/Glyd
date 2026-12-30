//! A model's description in layer kinds (`runtime::describe`: what a config.json says) lowered to the executor's operations (`ModelDesc`), so that a family runs from
//! its config alone and not from a description written for it (R2, R3a; docs/design/runtime.md section 3). The matrices' shapes come from the checkpoint (`shape`: a
//! tensor's dims by name), which the kinds do not hold. Each family's lowering is held to the executor's own description of it (the tests below) until that one goes.

use super::attn::AttnOp;
use super::{HeadMix, ModelDesc, MoeOp, NormW, Op, Ring, Rope, Slot, StreamsMix, SLOTS};
use crate::ffi::{err, Error, Result};
use crate::runtime::describe::{Described, Source};
use crate::runtime::kinds::{Body, Ffn, Mixer};
use crate::weights::Item;

/// A tensor's dims by its name in the checkpoint (None: not there).
pub type Shape<'a> = &'a dyn Fn(&str) -> Option<Vec<usize>>;

/// The refusal of M-RoPE beside a tower of stages whose rows take their places in the sequence (`kinds::ImagePositions::Sequence`) on the dense lowering
/// (`dense`): nothing would turn an image's tokens by three positions. The M-RoPE of a text model, whose tokens' three positions are one, is the plain
/// rotary over the head and lowers (Cosmos3-Edge's); so does one beside the Qwen-VL tower, whose images' tokens turn by their positions of the image's
/// rows and columns (`vision::positions`, `Dyn::rope3`: North's).
pub const MROPE_IMAGES_NOT_RUN: &str = "a tower whose rows take their places in the sequence beside a text whose rotary is M-RoPE: an image's tokens would \
                                        turn by one position where the text's rotary has three";

/// `lowered`, where it is the family's own description of the same config (`own`, which the family's loader sizes its buffers by): two readings of one config.json
/// that differ would give operations of other widths than the buffers they run on, so a model whose two readings differ is not loaded, the first difference named.
pub fn agree(lowered: ModelDesc, own: &ModelDesc, what: &str) -> Result<ModelDesc> {
    let (a, b) = (format!("{own:?}"), format!("{lowered:?}"));
    if a == b {
        return Ok(lowered);
    }
    let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
    let near = |s: &str| s.get(at.saturating_sub(60)..(at + 60).min(s.len())).unwrap_or("").to_string();
    err(format!(
        "{what}: its config's layer kinds and the family's reader of it describe different models (at {:?}, where the reader has {:?}); not loaded",
        near(&b),
        near(&a)
    ))
}

/// The names of a block's role (one tensor, or rows stacked).
pub(super) fn role<'a>(roles: &'a [(String, Source)], r: &str) -> Option<&'a Source> {
    roles.iter().find(|(n, _)| n == r).map(|(_, s)| s)
}

/// The matrix of `members` stacked by rows: its rows, its columns (every member's the same).
pub(super) fn item(members: Vec<String>, shape: Shape) -> Result<Item> {
    let mut rows = 0;
    let mut cols = None;
    for m in &members {
        let s = shape(m).ok_or_else(|| Error(format!("the checkpoint has no tensor {m}")))?;
        if s.len() != 2 || cols.is_some_and(|c| c != s[1]) {
            return err(format!("{m}: {s:?}, where the matrix it is stacked in has {:?} columns", cols));
        }
        rows += s[0];
        cols = Some(s[1]);
    }
    Ok(Item { members, rows, cols: cols.unwrap_or(0) })
}

/// `x` rounded to the nearest bf16 (ties to even).
fn bf16_round(x: f32) -> f32 {
    f32::from_bits((x.to_bits().wrapping_add(0x7fff + ((x.to_bits() >> 16) & 1))) & 0xffff_0000)
}

/// Gemma 4 (dense): pairs of blocks, sliding or global attention with sandwich norms, then the gated MLP with its sandwich norms and the per-layer scalar; the
/// embedding scaled and normed into the first layer, the soft-capped head, tied or its own. `eos` and `max_pos` are the generation config's and the config's.
///
/// Per-layer inputs of the projection alone (`PerLayerIn::own` false: EmbeddingGemma 2's text encoder) make each layer three blocks, the third the
/// per-layer branch, whose residual takes the layer scalar (the MLP's then a plain sandwich add). The embedding's scaled rows are kept (`Op::EmbedKeep`, in
/// Blk); a layer's branch makes its input from them, the layer's rows of the projection (`Mid`, [rows, dim]) normed a row at a time, the projection's
/// scale hidden^-0.5 taken into the norm's eps (rms(c s) = rms(c) at eps / s^2); then gate's product of the residual as it is, beside the input in Gu
/// (the gate's rows padded with zero rows to the input's place, the input's columns copied there), `Op::GeluMul` of the two, the projection back and its
/// sandwich add with the scalar. Per-layer inputs with a table of their own (`PerLayerIn::own`: Gemma 4's E2B and E4B) differ in the input alone: it is made in its
/// place in Gu by `Op::LayerInput` of the normed projection and the layer's columns of the tokens' rows of the table, which lie in In from the pass's beginning
/// (`Op::EmbedKeep::table`, held where the kind says: src/dynamic/tables.rs).
pub fn gemma4(d: &Described, shape: Shape, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    super::split::runs(d)?;
    let m = &d.desc;
    let ple = m.embed.per_layer;
    // (the blocks of a layer: attention and MLP, and the per-layer branch where there are per-layer inputs)
    let per = if ple.is_some() { 3 } else { 2 };
    // (the executor's head computes in floats from its product on, whatever a release rounds between: `Kern::logits_steps`)
    use crate::runtime::kinds::Collapse;
    if m.head.scale != 1.0 || m.head.collapse != Collapse::None {
        return err(format!("Gemma 4: a head of {:?}, where the executor's is unscaled", m.head));
    }
    if m.blocks.len() % per != 0 {
        return err(format!("Gemma 4: {} blocks, where each layer is an attention block and an MLP block (and a per-layer branch)", m.blocks.len()));
    }
    let layers = m.blocks.len() / per;
    if ple.is_some_and(|p| p.layers != layers || p.dim == 0) {
        return err(format!("Gemma 4: per-layer inputs of {ple:?} for {layers} layers"));
    }
    if let Some(p) = ple.filter(|p| p.own && p.vocab < m.vocab) {
        return err(format!("Gemma 4: per-layer inputs from a table of {} tokens, where the vocabulary has {}", p.vocab, m.vocab));
    }
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("Gemma 4: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let mut small: Vec<String> = Vec::new();
    let mut name = |n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    // (the input norms of every layer first, then the final norm, as the executor's description of Gemma 4 holds them)
    let in_norms: Vec<usize> = (0..layers).map(|l| one(&d.blocks[per * l], "norm_in").map(&mut name)).collect::<Result<_>>()?;
    let final_norm = name(d.final_norm.clone());
    let (mut mats, mut rings, mut ropes, mut ops) = (Vec::new(), Vec::new(), Vec::<Rope>::new(), Vec::new());
    let (mut sliding_rope, mut global_rope) = (None, None);
    let (mut proj_w, mut q_w, mut inter_w) = (0, 0, 0);
    // (each attention block's ring, for the layers that share its keys and values: `Attn::kv_from`)
    let mut ring_of = std::collections::BTreeMap::new();
    // (the per-layer inputs' projection and norm: the model's roles)
    let ple_in = match ple {
        Some(_) => Some((one(&d.extra, "ple_proj")?, name(one(&d.extra, "ple_norm")?))),
        None => None,
    };
    for l in 0..layers {
        let (ab, fb) = (&m.blocks[per * l], &m.blocks[per * l + 1]);
        let (ar, fr) = (&d.blocks[per * l], &d.blocks[per * l + 1]);
        let a = match &ab.body {
            Body::Mixer(Mixer::Attention(a)) => a,
            b => return err(format!("Gemma 4: layer {l}'s first block is {b:?}, not attention")),
        };
        if !matches!(fb.body, Body::Ffn(Ffn::Mlp(_))) {
            return err(format!("Gemma 4: layer {l}'s second block is {:?}, not an MLP", fb.body));
        }
        let rope = a.rope.as_ref().ok_or_else(|| Error(format!("Gemma 4: layer {l} has no rotary")))?;
        let sliding = a.window.is_some();
        let slot = if sliding { &mut sliding_rope } else { &mut global_rope };
        let r = *slot.get_or_insert_with(|| {
            ropes.push(Rope { theta: rope.theta, dim: rope.dim, pairs: rope.freqs, trig64: false, scaled: None, learned: None });
            ropes.len() - 1
        });
        let (dh, nk, has_v) = (a.head_dim, a.kv_heads, !a.k_eq_v);
        // (a layer that shares an earlier layer's keys and values reads that layer's ring and writes none: its product is the queries alone)
        let ring = match a.kv_from {
            None => {
                // (a two-sided window's ring holds every position: an input read both ways longer than a pass has every chunk's keys there before its rows
                // read them, `Dyn::hidden_long`)
                rings.push(Ring::kv(dh, nk, if a.two_sided { 0 } else { a.window.unwrap_or(0) }));
                ring_of.insert(per * l, rings.len() - 1);
                rings.len() - 1
            }
            Some(j) => {
                *ring_of.get(&j).ok_or_else(|| Error(format!("Gemma 4: layer {l} shares the keys and values of block {j}, which makes none before it")))?
            }
        };
        let mut qkv = vec![one(ar, "q")?];
        if a.kv_from.is_none() {
            qkv.push(one(ar, "k")?);
            if has_v {
                qkv.push(one(ar, "v")?);
            }
        }
        let w = mats.len();
        let qkv = item(qkv, shape)?;
        let stride = qkv.rows;
        mats.push(qkv);
        mats.push(item(vec![one(ar, "o")?], shape)?);
        let gate_up = item(vec![one(fr, "gate")?, one(fr, "up")?], shape)?;
        let inter = gate_up.rows / 2;
        mats.push(gate_up);
        mats.push(item(vec![one(fr, "down")?], shape)?);
        let q_norm = name(one(ar, "q_norm")?);
        let k_norm = if a.kv_from.is_none() { name(one(ar, "k_norm")?) } else { q_norm };
        let (post_attn, pre_ff) = (name(one(ar, "norm_out")?), name(one(fr, "norm_in")?));
        let post_ff = name(one(fr, "norm_out")?);
        // (the layer scalar: the MLP's residual's, or the per-layer branch's after it)
        let scalar = if ple.is_some() { None } else { Some(name(one(fr, "res_scale")?)) };
        let next = if l + 1 < layers { in_norms[l + 1] } else { final_norm };
        let mut attn = AttnOp::of(a, Slot::Proj, ring, Some(r), Some((q_norm, k_norm)))?;
        if a.kv_from.is_some() {
            (attn.stride, attn.v_off, attn.v_norm, attn.writes) = (a.heads * dh, None, false, false);
        }
        if attn.stride != stride {
            return err(format!("Gemma 4: layer {l}'s q, k and v product is {stride} wide, where its attention reads {}", attn.stride));
        }
        let mut layer = vec![
            Op::Linear { w, x: Slot::H, y: Slot::Proj, name: if sliding { "qkv (sliding)" } else { "qk (global)" } },
            Op::Attn(attn),
            Op::Linear { w: w + 1, x: Slot::Att, y: Slot::O, name: "o" },
            Op::AddNorm { y: Slot::O, post: post_attn, scalar: None, next: pre_ff },
            Op::Linear { w: w + 2, x: Slot::H, y: Slot::Gu, name: "gate_up" },
            Op::GeluMul { inter },
            Op::Linear { w: w + 3, x: Slot::M, y: Slot::D, name: "down" },
            // (with per-layer inputs the norm into H is the next layer's, made again after the branch: the branch reads the residual as it is)
            Op::AddNorm { y: Slot::D, post: post_ff, scalar, next },
        ];
        if let (Some(p), Some((proj, norm))) = (ple, &ple_in) {
            let (gb, gr) = (&m.blocks[per * l + 2], &d.blocks[per * l + 2]);
            match gb.body {
                Body::PerLayer(pl) if pl.layer == l && pl.act == crate::runtime::kinds::Act::GeluTanh => {}
                ref b => return err(format!("Gemma 4: layer {l}'s third block is {b:?}, not the per-layer branch of layer {l} with gelu(tanh)")),
            }
            if gb.norm_in.kind != crate::runtime::kinds::NormKind::Identity || gb.residual != crate::runtime::kinds::Residual::AddThenScale {
                return err(format!(
                    "Gemma 4: layer {l}'s per-layer branch reads {:?} and adds by {:?}, where it reads the residual as it is and scales after",
                    gb.norm_in, gb.residual
                ));
            }
            let (dim, h) = (p.dim, m.hidden);
            let w = mats.len();
            // (the layer's rows of the inputs' projection; the gate padded with zero rows to the input's place in Gu; the branch's projection back)
            mats.push(Item { members: vec![crate::weights::rows_member(proj, l * dim, (l + 1) * dim)], rows: dim, cols: h });
            let gate = item(vec![one(gr, "gate")?], shape)?;
            let up = item(vec![one(gr, "proj")?], shape)?;
            if gate.rows != dim || gate.cols != h || up.rows != h || up.cols != dim {
                return err(format!(
                    "Gemma 4: layer {l}'s per-layer branch of {} x {} and {} x {}, where its input is {dim} wide",
                    gate.rows, gate.cols, up.rows, up.cols
                ));
            }
            mats.push(Item { members: vec![gate.members[0].clone(), crate::weights::ZERO_ROWS.to_string()], rows: 2 * dim, cols: h });
            mats.push(up);
            let (post, scale) = (name(one(gr, "norm_out")?), name(one(gr, "res_scale")?));
            // (the projection's scale hidden^-0.5 in the norm's eps: rms(c / sqrt(h)) at eps is rms(c) at eps h)
            let input = if p.own {
                let (own, blend) = (bf16_round((dim as f32).sqrt()), std::f32::consts::FRAC_1_SQRT_2);
                Op::LayerInput { at: l * dim, dim, x: Slot::Mid, own, blend, y: Slot::Gu, y_row: 2 * dim, y_at: dim }
            } else {
                Op::Cols { from: Slot::Mid, from_row: dim, from_at: 0, to: Slot::Gu, to_row: 2 * dim, to_at: dim, width: dim }
            };
            layer.extend([
                Op::Linear { w, x: Slot::Blk, y: Slot::Mid, name: "per-layer input" },
                Op::RmsNorm { x: Slot::Mid, w: *norm, y: Slot::Mid, weight: NormW::Plain, eps: p.norm.eps * h as f32 },
                Op::Linear { w: w + 1, x: Slot::X, y: Slot::Gu, name: "per-layer gate" },
                input,
                Op::GeluMul { inter: dim },
                Op::Linear { w: w + 2, x: Slot::M, y: Slot::D, name: "per-layer projection" },
                Op::AddNorm { y: Slot::D, post, scalar: Some(scale), next },
            ]);
            inter_w = inter_w.max(dim);
        }
        ops.push(layer);
        (proj_w, q_w, inter_w) = (proj_w.max(stride), q_w.max(a.heads * dh), inter_w.max(inter));
    }
    // (the executor's description holds the sliding table first, then the global one; a model of one kind of layer has the one)
    let embed = mats.len();
    mats.push(item(vec![d.embed.clone()], shape)?);
    // (the release ties its head to the embedding; a checkpoint whose head was quantized apart from it holds a head of its own)
    let lm = match (&d.head, m.head.tied) {
        (None, true) => embed,
        (Some(h), false) => {
            mats.push(item(vec![h.clone()], shape)?);
            embed + 1
        }
        (h, tied) => return err(format!("Gemma 4: a head of {h:?} where tied is {tied}")),
    };
    // (the per-layer inputs' table by token, last: a row holds every layer's values)
    let table = match ple.filter(|p| p.own) {
        Some(p) => {
            let it = item(vec![one(&d.extra, "ple_embed")?], shape)?;
            if (it.rows, it.cols) != (p.vocab, p.layers * p.dim) {
                return err(format!("Gemma 4: a per-layer table of {} x {}, where {ple:?} is read", it.rows, it.cols));
            }
            mats.push(it);
            Some((mats.len() - 1, p))
        }
        None => None,
    };
    let host = table.filter(|(_, p)| super::tables::forced().unwrap_or(p.table) == crate::runtime::kinds::TableAt::Host).map(|t| t.0);
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, m.hidden),
        (Slot::H, m.hidden),
        (Slot::Proj, proj_w),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::O, m.hidden),
        (Slot::Gu, 2 * inter_w),
        (Slot::M, inter_w),
        (Slot::D, m.hidden),
        // (per-layer inputs: the embedding's scaled rows kept, and a layer's input)
        (Slot::Blk, if ple.is_some() { m.hidden } else { 0 }),
        (Slot::Mid, ple.map_or(0, |p| p.dim)),
        // (the tokens' rows of the per-layer table)
        (Slot::In, table.map_or(0, |(_, p)| p.layers * p.dim)),
    ] {
        widths[s as usize] = w;
    }
    let eps = m.blocks.first().map_or(1e-6, |b| b.norm_in.eps);
    pack_ends(ModelDesc {
        family: "Gemma 4",
        hidden: m.hidden,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes,
        rings,
        // (the scale in the activations' type, bf16, as transformers casts it: 62.0 for sqrt(3840), where the f32 reference keeps 61.97)
        first: {
            let (scale, norm) = (bf16_round(m.embed.scale), in_norms.first().copied().ok_or_else(|| Error("Gemma 4: no layers".into()))?);
            // (per-layer inputs read the embedding's scaled rows in every layer: kept in Blk)
            if ple.is_some() {
                Op::EmbedKeep { scale, norm, table: table.map(|t| t.0) }
            } else {
                Op::EmbedNorm { scale, norm }
            }
        },
        layers: ops,
        states: Vec::new(),
        final_norm: None,
        decoded: false,
        few_rows_as_before: true,
        embed,
        lm,
        softcap: m.head.softcap.unwrap_or(0.0),
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: host.into_iter().collect(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// The dense decoder of one attention and one gated SiLU MLP a layer (the description builder's `llama` reading, and Domyn Edge's): pairs of blocks, an
/// attention of the kind's parameters (its q and k norms where the kind has them, the queries' with no weight where the kind says: a weight of ones; a window
/// where it slides; a head width and a rotary of the layer's own, or no rotary) and the gated SiLU MLP, each `x + block(rmsnorm(x) w)`, or, where every block
/// has a norm after it as well (Domyn Edge), `x + rmsnorm(block(rmsnorm(x) w)) post` (`Op::AddNorm`, the sandwich residual); the final norm on the last rows,
/// the head the embedding's matrix where tied. Each matrix of a layer is its checkpoint tensors stacked (q, k and v; gate and up), sized by the shapes the
/// description gives. A layer's experts are the Moe kind's block as its loader takes them (`experts::block`: a softmax router, or sigmoid scores with a
/// choice bias, the best kept and renormalised, with or without a shared expert; MiMo's as released, packed 4-bit codes, are read by the scales the
/// description names). The products
/// are the library's at every row count, a long chunk's decoded and multiplied dense where its route says so: the products,
/// norms, activation, embedding and head of the dense engine this replaces, kernel for kernel. A layer's mixer may be the gated short convolution in the
/// attention's place (LFM's conv layers: its input product into Proj, `Op::ShortConv` over the sequence's state into Xc, its output product; a state a
/// layer, fp32, in `states`), and an attention's gate one value a head (LFM's: its matrix stacked after q, k and v, the rows padded to rows that pack). An
/// attention's values may be narrower than its queries and keys and times a factor, and its q, k and v one stored matrix cut in shards (MiMo's: the matrix as
/// stored is the product's, `AttnOp::sharded`; stored in FP8 it is refused by name). Every norm of a model may be times (1 + its weight) (MiniMax's: the
/// Qwen3.5 layout's norm operations), an MLP the gpt-oss SwiGLU (its two products with `Op::GatedAct` between them), and an attention sparse by the indexer
/// that keeps blocks by their best key, a choice a key-value head (MiniMax's: the index queries and a key a token one product, `Op::IdxMean` over pools of
/// one token, `Op::IdxPick` of `IdxKeys::BlockMax`, and the attention over the pick's masks, `AttnOp::kept`), or by the indexer that keeps closed regions
/// of positions by their summaries (Step5's: `Op::IdxRegions`, `Op::IdxPick` of `IdxKeys::Regions`, the same attention). An attention's window may keep the prompt
/// (Unlimited OCR's: its ring every key's, the attention over the masks of each row's prompt and window, `AttnOp::prompt_kept`). A
/// sandwich's norms may be of their own (Muse Glimmer's: every block's norm times (1 + its weight), the norms after a block at an eps of theirs, the final
/// norm times its weight): each block's output is then normed in place by its own operation (`Op::RmsNorm`) and added by the pre-norm residual's
/// (`Op::NormAdd`); the embedding normed with no weight (its rows normed in place before the first block's norm); and an attention's output gated by a value a
/// channel of its own product (its matrix stacked after q, k and v). An MLP may have no gate, relu(x)^2 between
/// its two products (Cosmos3-Edge's: its up product into Gu, `Op::GatedAct` of `moe::Act::Relu2`, the experts' kernel's mode, into M, its down product),
/// and a text model's rotary M-RoPE, which at a text token's three positions, one, is the plain rotary over the head (Cosmos3-Edge's; beside the Qwen-VL
/// vision tower an image's tokens turn on the same table by their positions of the image's rows and columns, `Dyn::rope3`, North's; beside a tower of
/// stages whose rows take their places in the sequence it is refused by name, `MROPE_IMAGES_NOT_RUN`). A layer may be a parallel block (`Residual::Parallel`, Cohere's: every layer's or none's): one
/// norm, the attention's, into H; the attention into O and the feed-forward into D, both from H; O added to the residual at once (`Op::Add`) and D by the
/// next layer's first operation (`Op::NormAdd`) or, after the last, by the head: X = bf16(bf16(X + O) + D), the release's sum of the two outputs left to
/// right, on the operations a layer of one block after another has; with LayerNorms times their weight and no bias (North's), each layer's two outputs added
/// in turn (`Op::Add`) and the next layer's norm, or the final one, of the residual into H (`Op::LayerNorm`, its bias a small tensor of zeros), which the head
/// reads. A
/// kind this lowering does not take (a bias, a rope with scaling, a norm or activation of another kind) is refused, named.
/// The positions a model is held to by a lowering that runs it only where its indexers keep every key: a latent attention's gated indexer whose key
/// norm's epsilon the family's readers differ on (`Indexer::key_eps_other`, Hy4's first release's; `Indexer::eps_whole`: within those positions it
/// keeps every key and the readers are one model). The lowering of the latent attention on streams caps the context there, and its loader refuses one
/// past it. None for a model with no such indexer. What the planner caps such a model's context at. (An indexer over closed regions,
/// `IndexForm::Regions`, Step5's, holds its model to no positions: the dense lowering runs the kind at any length.)
pub fn whole_within(d: &Described) -> Option<usize> {
    wholes(d).min()
}

/// Each indexer's positions of `whole_within`.
fn wholes(d: &Described) -> impl Iterator<Item = usize> + '_ {
    d.desc.blocks.iter().filter_map(|b| match &b.body {
        Body::Mixer(Mixer::Mla(a)) => a.indexer.as_ref().and_then(crate::runtime::kinds::Indexer::eps_whole),
        _ => None,
    })
}

/// Why a model `whole_within` holds to its positions is not run past them: its readers norm its indexer's keys at two epsilons
/// (`Indexer::KEY_EPS_APART`).
pub fn whole_why(_d: &Described) -> &'static str {
    crate::runtime::kinds::Indexer::KEY_EPS_APART
}

/// The refusal of a context past the positions `whole_within` holds a model to, in the words `fit`, `run` and the loader give: `asked` tokens where it
/// runs up to `most`, and why not further (`whole_why`).
pub fn past_whole(asked: usize, most: usize, why: &str) -> String {
    format!("{asked} tokens of context, where the model runs up to {most} in this release (its indexers keep every key that far; {why})")
}

/// Routed experts stacked a layer in FP8 with an fp32 scale a block of each expert's matrix (Step-5-Preview's layers 3 to 87:
/// `moe.gate_proj.weight` with `weight_scale_inv` [experts, rows / 128, cols / 128]). A weight is its code's E4M3 value times its block's scale, a
/// product that bf16 does not hold exactly where the scale is no power of two (the stacks with a byte's power-of-two scale, which the loader decodes
/// to bf16, are exact there); the release's own reader multiplies in FP8 with the scales in the product. The executor holds them as released at
/// penguin: the experts' FP8 holding reads an expert's rows of each stack and its scales (`dynamic::experts::F8Src::Stacks`), the bytes bit for bit
/// and the scales in the product (`glyd_gpu::f8`). The refusal of a block level of them: the bf16 nearest each weight is not the release's weight,
/// and no save of these stacks is made yet.
pub const STACKED_F8_BLOCKS_PENGUIN_ONLY: &str = "routed experts stacked a layer in FP8 with an fp32 scale a block (a weight its code times a scale \
                                                  that bf16 does not hold exactly) are held as released, at penguin alone";

/// The refusal of such stacks at penguin by a loader that gives the experts no FP8 holding (`dynamic::experts::Held::f8`: the dense loader gives
/// one): they are never decoded to bf16 there.
pub const STACKED_F8_BLOCKS_NOT_HELD: &str = "routed experts stacked a layer in FP8 with an fp32 scale a block (a weight its code times a scale that \
                                              bf16 does not hold exactly), which this loader does not hold as released";

/// Whether the description names fp32 block scales for a stack of routed experts (`STACKED_F8_BLOCKS_PENGUIN_ONLY`): a config that says its matrices
/// are FP8 in blocks (`Described::fp8_block`) and scales for a tensor of experts stacked.
pub fn stacked_f8_blocks(d: &Described) -> bool {
    let stack = |n: &String| d.scales.contains_key(n) && d.shapes.get(n).is_some_and(|s| s.len() == 3);
    d.fp8_block.is_some() && d.blocks.iter().flatten().any(|(r, s)| r.starts_with("experts_") && s.names().iter().any(stack))
}

/// The page axis of an attention's rotary (`kinds::PageAxis`) where the model reads its images as pages (`kinds::ImagePositions::Pages`): the pairs that turn
/// by the page then turn, each at its own frequency. None: a rotary with no such axis, or a model of text alone, all of page 0.
pub(super) fn page_axis(d: &Described, a: &crate::runtime::kinds::Attn) -> Option<crate::runtime::kinds::PageAxis> {
    let paged = d.tower.as_ref().is_some_and(|t| matches!(t.splice.positions, crate::runtime::kinds::ImagePositions::Pages { .. }));
    match a.indexer.as_ref().map(|ix| &ix.form) {
        Some(crate::runtime::kinds::IndexForm::Dash(x)) if paged => Some(x.pages),
        _ => None,
    }
}

pub fn dense(d: &Described, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    dense_of(d, eos, max_pos)
}

/// A model that writes in blocks (`Described::steps`) has every token mixed by an attention over those blocks and nothing beside, and its experts chosen by the same
/// blocks; and an attention over blocks is such a model's alone.
fn whole_blocks(d: &Described) -> Result<()> {
    let size = d.steps.map(|b| b.size);
    for (l, b) in d.desc.blocks.iter().enumerate() {
        let held = match &b.body {
            Body::Mixer(Mixer::Attention(a)) => {
                a.block == size && (size.is_none() || a.window.is_none() && a.indexer.is_none() && a.rel.is_none() && a.conv.is_none() && !a.two_sided)
            }
            Body::Mixer(_) | Body::Ngram(_) | Body::PerLayer(_) => size.is_none(),
            Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) => m.router.capacity.is_none_or(|(n, _)| size == Some(n)),
            Body::Ffn(_) => true,
        };
        if !held {
            return err(format!("block {l}: {:?} in a model that writes in blocks of {size:?}, where every layer is of those blocks and plain", b.body));
        }
    }
    if size.is_some() && (d.looped.is_some() || !d.desc.mtp.is_empty() || d.desc.vision.is_some()) {
        return err("a model that writes in blocks with looped layers, a draft head or a vision tower");
    }
    Ok(())
}

/// `dense`, its lowering.
fn dense_of(d: &Described, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    use super::SmallForm;
    use crate::runtime::kinds::{Act, Collapse, IndexForm, NormKind, NormWeight, Residual, RopeScaling};
    // (a model of the normalized residual: its own lowering, `dynamic::ngpt`)
    if super::ngpt::is_normalized(d) {
        return super::ngpt::lower(d, eos, max_pos);
    }
    // (a text encoder of LayerNorms, ModernBERT's: its own too, `dynamic::encoder`)
    if super::encoder::is_encoder(d) {
        return super::encoder::lower(d, eos, max_pos);
    }
    super::split::runs_with(d, super::split::DENSE_RUNS)?;
    let m = &d.desc;
    let what = super::dense::FAMILY;
    whole_blocks(d).map_err(|e| e.context(what))?;
    if m.blocks.len() % 2 != 0 || m.blocks.is_empty() {
        return err(format!("{what}: {} blocks, where each layer is an attention block and an MLP block", m.blocks.len()));
    }
    // (a parallel block a layer: the attention's block of the parallel rule, the feed-forward's on its normed input, every layer's or none's)
    let parallel = m.blocks[0].residual == Residual::Parallel;
    let eps = m.blocks[0].norm_in.eps;
    // (the blocks' norms and the final one times (1 + w), every one of a model or none: MiniMax's, the Qwen3.5 layout's norm kernels)
    let plus1 = m.final_norm.weight == NormWeight::PlusOne;
    // (a norm after each block as well as before it: the sandwich residual, every layer's or none's)
    let sandwich = m.blocks[0].norm_out.is_some();
    // (a sandwich whose norms after a block have an eps of their own, or whose blocks' norms are all times (1 + w), the final norm times its weight or
    // (1 + it) either way: Muse Glimmer's. Each block's output is normed by an operation of its own at its norm's eps (`Op::RmsNorm`), then added by the
    // pre-norm residual's (`Op::NormAdd`), where the sandwich's one operation norms both at the model's eps, times a plain weight (`Op::AddNorm`))
    let post_eps = m.blocks[0].norm_out.map_or(eps, |n| n.eps);
    let own_post = sandwich && (m.blocks[0].norm_in.weight == NormWeight::PlusOne || post_eps != eps);
    // (whether the blocks' norms are times (1 + w): the final norm's weight says, but in a sandwich of norms of their own, the blocks' own)
    let bplus1 = if own_post { m.blocks[0].norm_in.weight == NormWeight::PlusOne } else { plus1 };
    // (LayerNorms times their weight, every norm of a model's, in a model of parallel blocks (North's): `Op::LayerNorm`, a bias of zeros where it has none)
    let layer_norm = m.blocks[0].norm_in.kind == NormKind::Layer;
    if layer_norm && (!parallel || bplus1 || sandwich || m.embed.scale != 1.0 || m.embed.norm.is_some()) {
        return err(format!(
            "{what}: LayerNorms in a model of {:?} (a norm after each block {sandwich}, an embedding of {:?}), where the executor takes them in a model of \
             parallel blocks times their weight alone",
            m.blocks[0].residual, m.embed
        ));
    }
    let plain = |n: &crate::runtime::kinds::Norm, at: &str, e: f32| -> Result<()> {
        let kind = if layer_norm { NormKind::Layer } else { NormKind::Rms };
        if n.kind != kind || n.weight != if bplus1 { NormWeight::PlusOne } else { NormWeight::Plain } || n.eps != e {
            return err(format!(
                "{what}: {at}'s norm is {n:?}, where the executor's takes an RMS norm times its weight, or every norm of a model times (1 + its weight), or \
                 every norm of a model of parallel blocks a LayerNorm times its weight, eps {e}"
            ));
        }
        Ok(())
    };
    let nw = if bplus1 { NormW::PlusOne } else { NormW::Plain };
    match own_post {
        false => plain(&m.final_norm, "the final norm", eps)?,
        true if m.final_norm.kind != NormKind::Rms || !matches!(m.final_norm.weight, NormWeight::Plain | NormWeight::PlusOne) || m.final_norm.eps != eps => {
            return err(format!("{what}: the final norm is {:?}, where the executor's is an RMS norm times its weight or (1 + it), eps {eps}", m.final_norm));
        }
        true => {}
    }
    // (an embedding normed with no weight before the first block's norm, Muse Glimmer's: the first operation norms its rows in place, and the first layer's
    // own first operation is that block's norm)
    // (or normed times a weight of the model's, Inkling's: its role `embed_norm`)
    let embed_norm = m.embed.norm.filter(|n| n.kind == NormKind::Rms && matches!(n.weight, NormWeight::None | NormWeight::Plain) && m.embed.scale == 1.0);
    if m.embed.norm.is_some() != embed_norm.is_some() || m.embed.streams != 1 || m.embed.per_layer.is_some() {
        return err(format!(
            "{what}: an embedding of {:?}, where the executor's reads the rows as they are, times a scale, or normed with no weight or times its own",
            m.embed
        ));
    }
    let embed_weight = match embed_norm.map(|n| n.weight) {
        Some(NormWeight::Plain) => match role(&d.extra, "embed_norm") {
            Some(Source::Tensor(n)) => Some(n.clone()),
            other => return err(format!("{what}: the embedding's norm's weight is {other:?}, where one tensor is (the model's role embed_norm)")),
        },
        _ => None,
    };
    let embed_norm = embed_norm.map(|n| n.eps);
    if m.head.collapse != Collapse::None {
        return err(format!("{what}: a head of {:?}, where the executor's is the product, then its scale and its cap", m.head));
    }
    // (a value residual, every attention's or none's (Ricursive's): the first operation keeps the embedding's rows as the first norm reads them, the value
    // source, in Blk; each layer blends its normed input with them in place, once its queries', keys' and gate's product has read it, for the values'
    // product. In a sandwich whose one operation norms and adds: its add writes the next block's input anew)
    let v_res = m.blocks.iter().any(|b| matches!(&b.body, Body::Mixer(Mixer::Attention(a)) if a.v_res));
    if v_res && (!sandwich || own_post || parallel || embed_norm.is_some() || !matches!(m.blocks[0].residual, Residual::Add)) {
        return err(format!(
            "{what}: {}: here a residual of {:?}, a norm after each block {sandwich} (of its own eps or weight {own_post}), an embedding of {:?}",
            crate::runtime::kinds::Attn::V_RES_NOT_RUN,
            m.blocks[0].residual,
            m.embed
        ));
    }
    // (the widest product of queries, keys and gate, and of values, of a value residual's layers)
    let (mut qkg_w, mut vp_w) = (0, 0);
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{what}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let shape = |n: &str| d.shapes.get(n).cloned();
    let layers = m.blocks.len() / 2;
    let (mut mats, mut small, mut rings, mut ropes, mut ops) = (Vec::new(), Vec::<String>::new(), Vec::new(), Vec::<Rope>::new(), Vec::with_capacity(layers));
    let name = |small: &mut Vec<String>, n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    // (the widest first product's rows, queries, attention output (its heads the values' width) and MLP, and the MLP's first product's rows: its gate's and
    // its up's, or its up's alone)
    let (mut proj_w, mut q_w, mut att_w, mut inter_w, mut gu_w, mut first) = (0, 0, 0, 0, 0, None);
    // (the widest index product's rows and index queries of a sparse attention: 0 where no layer has an indexer)
    let (mut qr_w, mut iq_w) = (0, 0);
    let mut n_moe = 0usize;
    // (a short convolution's state a sequence, a layer: `Op::ShortConv`)
    let mut states: Vec<usize> = Vec::new();
    if (plus1 && !own_post && sandwich) || (bplus1 && (m.embed.scale != 1.0 || !matches!(m.blocks[0].residual, Residual::Add))) {
        return err(format!(
            "{what}: norms times (1 + their weight) with a norm after each block, a scaled add or a scaled embedding: the executor's are a plain add's alone"
        ));
    }
    // (a block's output times a scale before it is added, Granite's: the gated residual x = 1 x + scale y, its two factors made once, fp32 a column)
    // (both terms times a constant a block, Beam's depth-scaled residual: the gated residual of each block's own two factors, `Residual::Mixed`)
    let mixed = matches!(m.blocks[0].residual, Residual::Mixed { .. });
    // (a gate a channel with no floor, Ergo's: the residual times one factor of each block's parameter plus its normed output times the other,
    // `Op::GatedResidual` of the two made at load (`SmallForm::ResGate`); its norms' weights, fp32 as released, held as bf16 (`SmallForm::Rounded`), and its
    // blocks of experts' outputs each normed by its own weight (`MoeOp::out_norm`) beside a shared expert of the lowering's own operations)
    let gated = matches!(m.blocks[0].residual, Residual::Gated(crate::runtime::kinds::GateP { unfloored: true, .. }));
    // (the small tensors such a model reads fp32 whatever it stores: its experts' output norms' weights)
    let mut small_f32: Vec<usize> = Vec::new();
    // (Xc's width: a short convolution's output, or such a model's shared expert's output before its norm)
    let mut xc_w = 0;
    let scaled = match m.blocks[0].residual {
        Residual::Add | Residual::Parallel | Residual::Mixed { .. } => None,
        Residual::Gated(crate::runtime::kinds::GateP { unfloored: true, .. }) => None,
        Residual::AddScaled(s) => Some(s),
        ref r => return err(format!("{what}: a residual of {r:?}, where the executor's dense layer adds its output, or its output times a scale")),
    };
    // (each layer's first norm's weight, by layer: a looped run's later passes enter the run's first layer by it)
    let mut norm_ins: Vec<usize> = Vec::with_capacity(layers);
    // (a weightless norm's weight: a small tensor of ones a head width, made once a width)
    let mut forms: Vec<(usize, super::SmallForm)> = Vec::new();
    let mut ones: Vec<(usize, usize)> = Vec::new();
    // (the final norm's weight is named where it is first read: by the last layer where that layer's operations take it, else after every layer's, as the
    // plain add's lowering has always listed it)
    let mut final_at: Option<usize> = None;
    let gate = match scaled {
        None => None,
        Some(s) => {
            let (alpha, beta) = (name(&mut small, String::new()), name(&mut small, String::new()));
            forms.extend([(alpha, SmallForm::Const(1.0, m.hidden)), (beta, SmallForm::Const(s, m.hidden))]);
            Some((alpha, beta))
        }
    };
    // (an embedding normed with no weight: its norm's weight, a small tensor of ones the hidden width)
    let embed_ones = embed_norm.map(|e| match &embed_weight {
        // (its own weight, the small tensor as saved: Inkling's)
        Some(w) => (name(&mut small, w.clone()), e),
        None => {
            let at = name(&mut small, String::new());
            forms.push((at, SmallForm::Ones(m.hidden)));
            (at, e)
        }
    });
    // (a LayerNorm's bias where it has none: a small tensor of zeros the hidden width, made once)
    let zeros = layer_norm.then(|| {
        let at = name(&mut small, String::new());
        forms.push((at, SmallForm::Zeros(m.hidden)));
        at
    });
    // (the first operation: the embedding's rows times its scale where it has one, and the first block's norm; where the embedding is normed with no weight,
    // its rows normed in place, and the first block's norm the first layer's first operation, in `layer`)
    let begin = |norm: usize, layer: &mut Vec<Op>| match embed_ones {
        // (a value residual's model: the scaled rows kept beside the first norm, `Op::EmbedKeep`)
        _ if v_res => Op::EmbedKeep { scale: bf16_round(m.embed.scale), norm, table: None },
        Some((ones, e)) => {
            layer.push(Op::RmsNorm { x: Slot::X, w: norm, y: Slot::H, weight: nw, eps });
            Op::RmsNorm { x: Slot::X, w: ones, y: Slot::X, weight: NormW::Plain, eps: e }
        }
        None if m.embed.scale == 1.0 => Op::RmsNorm { x: Slot::X, w: norm, y: Slot::H, weight: nw, eps },
        None => Op::EmbedNorm { scale: bf16_round(m.embed.scale), norm },
    };
    // (the text layers a tower adds its sets of rows before, a set each: `kinds::TowerDesc::set_layers`; or, the Qwen-VL tower's with deepstack
    // mergers (`kinds::VisionDesc::deep`), its merger's set before the first layer and merger k's before layer k)
    let deep_sets: Vec<usize> = match (d.tower.as_ref().and_then(|t| t.set_layers()), m.vision.as_ref().filter(|v| !v.deep.is_empty())) {
        (Some(at), _) => at,
        (None, Some(v)) => (0..v.sets()).collect(),
        (None, None) => Vec::new(),
    };
    let mut lowered_sets = 0;
    for l in 0..layers {
        let (ab, fb) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        let (ar, fr) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        let a = match &ab.body {
            Body::Mixer(Mixer::Attention(a)) => Some(a),
            Body::Mixer(Mixer::ShortConv(_)) => None,
            b => return err(format!("{what}: layer {l}'s first block is {b:?}, not attention nor a short convolution")),
        };
        // (the feed-forward: the gated SiLU MLP, or a mixture of experts, the layer's block of them in `Op::Moe`'s order: `experts::of_layers`)
        // (`own_act`: a dense MLP whose activation is an operation of its own between its two products, `Op::GatedAct`: the gpt-oss SwiGLU, MiniMax's; or
        // relu(x)^2 with no gate, Cosmos3-Edge's (up, relu^2, down: `moe::Act::Relu2`, the experts' kernel's mode that reads its first product's `inter`
        // columns alone))
        let mut own_act = None;
        // (an MLP's xIELU with no gate, Apertus's: its up product into Gu, `Op::Xielu` of its four numbers into M, its down product)
        let mut xielu = None;
        let experts = match &fb.body {
            Body::Ffn(Ffn::Mlp(mlp)) if mlp.act == Act::Silu && mlp.gated && !mlp.bias && mlp.clamp.is_none() && mlp.scales.is_none() && mlp.norm.is_none() => false,
            // (an MLP of the normalized residual's model: its scales and its norm are that lowering's, `dynamic::ngpt`)
            Body::Ffn(Ffn::Mlp(mlp)) if mlp.scales.is_some() || mlp.norm.is_some() => {
                return err(format!("{what}: layer {l}'s MLP: {}", crate::runtime::kinds::Mlp::NORMED_NOT_RUN))
            }
            Body::Ffn(Ffn::Mlp(mlp)) if mlp.not_run().is_some() => return err(format!("{what}: layer {l}'s MLP: {}", mlp.not_run().unwrap_or_default())),
            Body::Ffn(Ffn::Mlp(crate::runtime::kinds::Mlp { act: Act::SwigluOai { alpha }, gated: true, bias: false, clamp, .. })) => {
                own_act = Some(crate::moe::Act::SwiGluOai { alpha: *alpha, limit: clamp.map(|c| c.limit()) });
                false
            }
            Body::Ffn(Ffn::Mlp(crate::runtime::kinds::Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, .. })) => {
                own_act = Some(crate::moe::Act::Relu2);
                false
            }
            // (the gated SiLU MLP with a limit, Ricursive's `ffn_clamp_threshold`: the gate held to it before its activation or after, the up within it;
            // the experts' kernel's modes between the MLP's two products)
            Body::Ffn(Ffn::Mlp(crate::runtime::kinds::Mlp { act: Act::Silu, gated: true, bias: false, clamp: Some(c), .. })) => {
                own_act = Some(match *c {
                    crate::runtime::kinds::Clamp::Gate(l) => crate::moe::Act::SwiGlu { limit: Some(l) },
                    crate::runtime::kinds::Clamp::Activated(l) => crate::moe::Act::SwiGluAfter { limit: l },
                });
                false
            }
            // (its four numbers one small tensor, the four as stored one after another: `SmallForm::Joined`)
            Body::Ffn(Ffn::Mlp(crate::runtime::kinds::Mlp { act: Act::Xielu, gated: false, bias: false, clamp: None, .. })) => {
                let numbers = ["act_alpha_p", "act_alpha_n", "act_beta", "act_eps"].map(|r| one(fr, r)).into_iter().collect::<Result<Vec<_>>>()?;
                let at = name(&mut small, numbers.join("|"));
                forms.push((at, SmallForm::Joined));
                xielu = Some(at);
                false
            }
            Body::Ffn(Ffn::Moe(_)) => true,
            b => {
                return err(format!(
                    "{what}: layer {l}'s second block is {b:?}, where the executor's is the gated SiLU MLP, one of the gpt-oss SwiGLU, one of relu(x)^2 with no gate, one of the xIELU with no gate, or a mixture of experts"
                ))
            }
        };
        let ungated = own_act.is_some_and(|a| !a.gated()) || xielu.is_some();
        if parallel {
            plain(&ab.norm_in, &format!("layer {l}"), eps)?;
            if ab.residual != Residual::Parallel
                || fb.residual != Residual::Add
                || fb.norm_in.kind != NormKind::Identity
                || fb.norm_in.weight != NormWeight::None
                || ab.norm_out.is_some()
                || fb.norm_out.is_some()
                || a.is_none()
            {
                return err(format!(
                    "{what}: layer {l}: a parallel block of {:?} and {:?} (the feed-forward's norm {:?}), where the executor's is an attention's block of the parallel \
                     rule and a feed-forward's of the plain add on its normed input, with no norm after either, in every layer",
                    ab.residual, fb.residual, fb.norm_in
                ));
            }
        } else {
            for b in [ab, fb] {
                plain(&b.norm_in, &format!("layer {l}"), eps)?;
                if let Some(n) = &b.norm_out {
                    plain(n, &format!("layer {l}'s norm after a block"), post_eps)?;
                }
                // (every block the first one's rule: the same residual, or with `Residual::Mixed` its own two factors)
                let same = if mixed {
                    matches!(b.residual, Residual::Mixed { .. })
                } else if gated {
                    matches!(b.residual, Residual::Gated(crate::runtime::kinds::GateP { unfloored: true, .. }))
                } else {
                    b.residual == m.blocks[0].residual
                };
                if b.norm_out.is_some() != sandwich || !same || (sandwich && scaled.is_some()) {
                    return err(format!(
                        "{what}: layer {l}'s block has a residual of {:?} or a norm after it, where every block of a model has the first one's (a plain add, a scaled add, or a norm after each block with a plain add)",
                        b.residual
                    ));
                }
            }
        }
        // (a parallel block's feed-forward has no norm of its own: it reads the attention's normed input)
        if role(ar, "norm_in_bias").is_some() {
            return err(format!("{what}: layer {l}'s norm has a bias, which the executor's dense layers do not take yet"));
        }
        let norm_in = name(&mut small, one(ar, "norm_in")?);
        norm_ins.push(norm_in);
        let post = if parallel { None } else { Some(name(&mut small, one(fr, "norm_in")?)) };
        let w = mats.len();
        // (a sparse attention's index product's rows and its index queries' room: `Slot::Qr` and `Slot::Iq`)
        let mut index_w = (0, 0);
        // (the mixer's operations, from the block's normed input in H to its output in O; the width of its first product's rows, of its queries, and of its
        // attention's output)
        let (mixer, stride, heads_w, out_w): (Vec<Op>, usize, usize, usize) = if let Some(a) = a {
            if a.q_norm.is_some_and(|n| n.eps != eps) {
                return err(format!("{what}: layer {l}'s q and k norms have eps {:?}, where the model's is {eps}", a.q_norm.map(|n| n.eps)));
            }
            let table = match &a.rope {
                None => None,
                // (M-RoPE beside a tower of stages whose rows take their places in the sequence: nothing turns an image's tokens by their three
                // positions. Beside the Qwen-VL tower (`kinds::VisionDesc`, North's) or a tower of canvas positions they are each row's of the
                // images' (`Dyn::rope3`), on the plain table below)
                Some(r) if r.mrope.is_some() && d.tower.as_ref().is_some_and(|t| t.splice.positions == crate::runtime::kinds::ImagePositions::Sequence) => {
                    return err(format!("{what}: layer {l}'s rotary is M-RoPE of sections {:?} beside a vision tower: {MROPE_IMAGES_NOT_RUN}", r.mrope));
                }
                // (DASH's rotary, below: a table of its own frequencies, the pairs that turn by position at exponents over them alone or over the head)
                Some(r)
                    if (r.freq_dim != r.dim && !a.indexer.as_ref().is_some_and(|ix| matches!(ix.form, IndexForm::Dash(_))))
                        || matches!(r.scaling, RopeScaling::DynamicNtk { .. } | RopeScaling::LongRope { .. }) =>
                {
                    return err(format!(
                    "{what}: layer {l}'s rope is {r:?}, where the executor's tables are the plain rotary's or one scaled the same at every length (linear, yarn, llama3)"
                ));
                }
                // (M-RoPE of a text model, Cosmos3-Edge's: a text token's three positions are one, at which every angle of every section turns as the plain
                // rotary's does (`reference::rope::apply_mrope`); the model reads no images, and a prompt with one is refused by name: its description has no
                // tower, `Dyn::set_images`)
                Some(r) => {
                    // (a scaled rotary: the frequencies and the factor the reference makes of the kind, a table of them)
                    // (and DASH's rotary where its exponents are over the pairs that turn alone: the frequencies the reference makes of the kind)
                    let mut scaled = (r.scaling != RopeScaling::None || r.freq_dim != r.dim).then(|| crate::runtime::reference::rope::inv_freq(r));
                    let mut pairs = r.freqs;
                    // (beside a tower whose images are pages: the page's pairs in the table too, each at its own frequency, a row a page)
                    if let Some(p) = page_axis(d, a) {
                        let (mut f, af) = crate::runtime::reference::rope::inv_freq(r);
                        for (j, f) in f.iter_mut().skip(r.freqs).enumerate() {
                            *f = (1.0 / crate::runtime::reference::Libm::lpowf(p.theta, j as f64 / p.pairs as f64)) as f32;
                        }
                        (pairs, scaled) = (r.dim / 2, Some((f, af)));
                    }
                    let t = Rope { theta: r.theta, dim: r.dim, pairs, trig64: false, scaled, learned: None };
                    Some(match ropes.iter().position(|x| (x.theta, x.dim, x.pairs) == (t.theta, t.dim, t.pairs) && x.scaled == t.scaled) {
                        Some(i) => i,
                        None => {
                            ropes.push(t);
                            ropes.len() - 1
                        }
                    })
                }
            };
            let qk = match (a.q_norm.map(|n| n.weight), a.k_norm.map(|n| n.weight)) {
                (None, _) => None,
                // (the queries' norm has no weight and the keys' has one: the queries' is ones)
                (Some(NormWeight::None), Some(NormWeight::Plain)) => {
                    let q = match ones.iter().find(|(hd, _)| *hd == a.head_dim) {
                        Some(&(_, at)) => at,
                        None => {
                            let at = name(&mut small, String::new());
                            forms.push((at, super::SmallForm::Ones(a.head_dim)));
                            ones.push((a.head_dim, at));
                            at
                        }
                    };
                    Some((q, name(&mut small, one(ar, "k_norm")?)))
                }
                (Some(NormWeight::None), _) => None,
                (Some(_), _) => Some((name(&mut small, one(ar, "q_norm")?), name(&mut small, one(ar, "k_norm")?))),
            };
            // (the ring's heads are the keys' width: a narrower value head is held in a key head's room, zeros after its values, `AttnOp::dv`)
            let ring = rings.len();
            // (a window that keeps the prompt: the ring holds every key, as one over the whole context, and the attention reads each row's mask)
            rings.push(Ring::kv(a.head_dim, a.kv_heads, if a.prompt_kept { 0 } else { a.window.unwrap_or(0) }));
            // (a sparse attention: the indexer that keeps blocks by their best key, a choice a key-value head, MiniMax's; its queries and a key a token are one
            // product of the block's input, the queries' rows then the key's; a token's raw key and its normed and turned one are rings after the attention's)
            let sparse = match &a.indexer {
                None => None,
                // (DASH's router, Unlimited OCR's second release's: its own operations, `dash` below)
                Some(crate::runtime::kinds::Indexer { form: IndexForm::Dash(_), .. }) => None,
                // (the indexer over closed regions, Step5's: its own operations, `regions` below)
                Some(crate::runtime::kinds::Indexer { form: IndexForm::Regions { .. }, .. }) => None,
                Some(ix) => {
                    let IndexForm::Max { norm: inorm, local } = ix.form else {
                        return err(format!(
                            "{what}: layer {l}'s indexer is {:?}, where the executor's on plain attention keeps blocks by their best key",
                            ix.form
                        ));
                    };
                    let (Some(table), Some(r)) = (table, a.rope.as_ref()) else {
                        return err(format!("{what}: layer {l}'s indexer with no rotary: its queries and keys turn by the attention's"));
                    };
                    if inorm.kind != NormKind::Rms
                        || inorm.weight != NormWeight::PlusOne
                        || inorm.eps != eps
                        || crate::kern::qwen4x::index_fits(ix.head_dim, ix.block).is_err()
                        || r.dim > ix.head_dim
                        || r.dim != 2 * r.freqs
                        || ix.top_k % ix.block.max(1) != 0
                    {
                        return err(format!(
                            "{what}: layer {l}'s indexer of {ix:?} under a rotary of {r:?}: the kernels take a (1 + w) RMS norm at eps {eps}, heads of a multiple of 32 up to \
                             1,024, every pair of the rotary's span turned within them, and whole blocks kept"
                        ));
                    }
                    Some((ix, local, table))
                }
            };
            // (a sparse attention whose indexer keeps closed regions of positions by their summaries, a choice a key-value head, Step5's: its queries, its key,
            // the key's gate and a weight an index head are four products of the block's input, stacked as one (rows the library packs: zero rows after
            // them); a token's key and gate and a closed region's summary are rings after the attention's. In fp32, as the reference of the kind; the
            // rotary of the attention's theta over the indexer's turned channels alone, which the kernel makes of theta)
            let regions = match &a.indexer {
                Some(ix @ crate::runtime::kinds::Indexer { form: IndexForm::Regions { query, key }, .. }) => {
                    let Some(r) = a.rope.as_ref() else {
                        return err(format!("{what}: layer {l}'s indexer with no rotary: its queries and keys turn by a rotary of the attention's theta"));
                    };
                    let ir = crate::runtime::kinds::Rope {
                        dim: ix.rope,
                        freqs: ix.rope / 2,
                        freq_dim: ix.rope,
                        style: crate::runtime::kinds::RopeStyle::Half,
                        mrope: None,
                        ..r.clone()
                    };
                    let plain = crate::runtime::kinds::Rope { scaling: RopeScaling::None, ..ir.clone() };
                    let unscaled = ix.rope >= 2
                        && ix.rope.is_multiple_of(2)
                        && !matches!(r.scaling, RopeScaling::DynamicNtk { .. } | RopeScaling::LongRope { .. })
                        && crate::runtime::reference::rope::inv_freq(&ir) == crate::runtime::reference::rope::inv_freq(&plain);
                    if !unscaled
                        || query.kind != NormKind::Rms
                        || !matches!(query.weight, NormWeight::PlusOne | NormWeight::Plain)
                        || key.kind != NormKind::Layer
                        || key.weight != NormWeight::Plain
                        || crate::kern::qwen4x::index_fits(ix.head_dim, ix.block).is_err()
                        || ix.rope > ix.head_dim
                        || ix.top_k < ix.block
                        || ix.top_k % ix.block.max(1) != 0
                        || !super::pages::BLOCK.is_multiple_of(ix.block.max(1))
                        || ix.heads % a.kv_heads.max(1) != 0
                        || ix.shared
                        || ix.rope_style.is_some()
                        || ix.q_in.is_some()
                        || ix.pos_scale
                        || ix.rope_tail
                        || a.window.is_some()
                        || a.prompt_kept
                        || a.sinks
                        || a.kv_from.is_some()
                    {
                        return err(format!(
                            "{what}: layer {l}'s indexer of {ix:?} for {} key-value heads under a rotary of {r:?} and a window of {:?}: the kernels take queries                              of an RMS norm with a weight and a key of a LayerNorm, heads of a multiple of 32 up to 1,024, pairs of their channels turned by                              frequencies no scaling changes, whole regions (of positions that divide a block of the pages) kept by whole groups of index \
                             heads, over every key of the layer's own ({})",
                            a.kv_heads,
                            a.window,
                            crate::runtime::kinds::Indexer::REGIONS_NOT_RUN
                        ));
                    }
                    Some((ix, *query, *key, r.theta))
                }
                _ => None,
            };
            // (DASH sparse attention: the router's query and a key a token are two products of the block's input, stacked as one (rows the library packs: zero
            // rows after them); a token's router key and a block's summary are rings after the attention's. In fp32, as the reference of the kind; the
            // rotary the attention's, which the kernel makes of its theta: the pairs that turn by position, and the page's pairs by the page where the model
            // reads images as pages (`Dyn::rope3`), else not turned (a prompt of text is all of page 0). A query's remote blocks are every one behind its
            // local window, or where it has any those of its page's image tokens (`image_only`), and a prompt of text has none)
            let dash = match &a.indexer {
                Some(ix @ crate::runtime::kinds::Indexer { form: IndexForm::Dash(d), .. }) => {
                    let Some(r) = a.rope.as_ref() else {
                        return err(format!("{what}: layer {l}'s DASH router with no rotary: its queries and keys turn by the attention's"));
                    };
                    let span = crate::kern::qwen4x::dash_span(ix.block);
                    if d.norm.kind != NormKind::Rms
                        || d.norm.weight != NormWeight::PlusOne
                        || span.is_none_or(|s| crate::kern::qwen4x::dash_fits(ix.head_dim, ix.block, s).is_err())
                        || ix.top_k / ix.block.max(1) == 0
                        || d.top_m > crate::kern::qwen4x::DASH_TOP_M
                        || !(d.floor > 0.0 && d.sigma > 0.0 && d.scale.is_finite())
                        || r.dim != ix.head_dim
                        || r.freqs > r.dim / 2
                        || r.freqs + d.pages.pairs != r.dim / 2
                        || r.style != crate::runtime::kinds::RopeStyle::Half
                        || r.scaling != RopeScaling::None
                        || r.mrope.is_some()
                        || m.vision.is_some()
                    {
                        return err(format!(
                            "{what}: layer {l}'s DASH router of {ix:?} under a rotary of {r:?} (a vision tower {}): the kernels take a (1 + w) RMS norm, a head of a \
                             multiple of 32 up to 1,024, blocks of up to {} positions that divide a page's 16 or are a multiple of them, up to {} blocks under \
                             the entmax, a rotary in halves with no scaling whose pairs are the positions' and the page's, and images that are pages ({})",
                            m.vision.is_some(),
                            crate::kern::qwen4x::DASH_BLOCK,
                            crate::kern::qwen4x::DASH_TOP_M,
                            crate::runtime::kinds::Dash::NOT_RUN
                        ));
                    }
                    Some((ix, *d, r.clone(), span.unwrap_or(1)))
                }
                _ => None,
            };
            let mut attn = match (a.sinks, sparse.is_some() || regions.is_some()) {
                // (DASH: the attention over the masks and the biases its router's pick writes, `AttnOp::dash`; its window, where it has one, is the local
                // one that keeps the prompt, which the pick is told)
                _ if dash.is_some() => {
                    let mut op = AttnOp::dash(a, Slot::Proj, ring, table, qk).map_err(|e| e.context(&format!("{what}: layer {l}")))?;
                    // (images that are pages: the page's pairs turn too, by the rows' second position: `Dyn::rope3`)
                    if let (Some(_), Some(r)) = (page_axis(d, a), op.rope.as_mut()) {
                        r.pairs = r.span / 2;
                    }
                    op
                }
                // (a window that keeps the prompt, Unlimited OCR's: the attention over the whole context reading the masks its own kernel writes of each
                // row's prompt and window, `AttnOp::prompt_kept`)
                _ if a.prompt_kept => AttnOp::prompt_kept(a, Slot::Proj, ring, table, qk).map_err(|e| e.context(&format!("{what}: layer {l}")))?,
                (_, true) => AttnOp::kept(a, Slot::Proj, ring, table, qk).map_err(|e| e.context(&format!("{what}: layer {l}")))?,
                (false, false) => AttnOp::of(a, Slot::Proj, ring, table, qk)?,
                (true, false) => AttnOp::of_sinks(a, Slot::Proj, ring, table, qk, name(&mut small, one(ar, "sinks")?))?,
            };
            // (a gate of one value a head, LFM's: its matrix's rows, one a query head, stacked after q, k and v, the product's rows then padded with zero rows to
            // rows the library packs; the attention reads its rows that far apart)
            if a.v_res != v_res || (a.v_res && (a.indexer.is_some() || a.sinks || a.k_eq_v || a.kv_from.is_some())) {
                return err(format!(
                    "{what}: layer {l}'s attention has a value residual {} (the model's first has {v_res}), beside an indexer, sinks, the keys as the values or \
                     another layer's values: the executor blends the input of a values' product of the layer's own, in every layer or in none",
                    a.v_res
                ));
            }
            let head_gate = a.gate.is_some_and(|g| g.from == crate::runtime::kinds::GateFrom::Head);
            // (a gate of a value a channel, its own product (Muse Glimmer's): its matrix's rows stacked after q, k and v, where the attention reads them)
            let own_gate = a.gate.is_some_and(|g| matches!(g.from, crate::runtime::kinds::GateFrom::Own | crate::runtime::kinds::GateFrom::OwnBias));
            // (the gate's bias a head, Beam's: a small tensor, a value a query head, which the gate adds to the head's values)
            if a.gate.is_some_and(|g| g.from == crate::runtime::kinds::GateFrom::OwnBias) {
                attn = attn.with_gate_bias(name(&mut small, one(ar, "g_head_bias")?)).map_err(|e| e.context(&format!("{what}: layer {l}")))?;
            }
            // (q, k and v cut from one stored matrix's rows, MiMo's fused one: the matrix as stored, which the attention reads by its shards)
            let fused = match (role(ar, "q"), role(ar, "k"), role(ar, "v")) {
                (Some(Source::RowsOf(w, q)), Some(Source::RowsOf(wk, k)), Some(Source::RowsOf(wv, v))) if w == wk && w == wv => Some((w, [q, k, v])),
                (Some(Source::RowsOf(..)), _, _) | (_, Some(Source::RowsOf(..)), _) | (_, _, Some(Source::RowsOf(..))) => {
                    return err(format!("{what}: layer {l}'s q, k and v are cut from rows of more than one matrix, where one fused matrix holds the three"));
                }
                _ => None,
            };
            let qkv = match (&fused, head_gate) {
                (Some((w, cuts)), _) => {
                    let it = item(vec![(*w).clone()], &shape)?;
                    // (shard i: its query heads' rows, then its key heads', then its value heads'; the kernels find a head so, and in no other order)
                    let shards = cuts[0].len();
                    let widths = [a.heads * a.head_dim, a.kv_heads * a.head_dim, a.kv_heads * a.v_head_dim];
                    let each = it.rows / shards.max(1);
                    let mut at = 0;
                    let in_shards = shards > 0
                        && it.rows == widths.iter().sum::<usize>()
                        && widths.iter().all(|w| w % shards == 0)
                        && cuts.iter().zip(widths).all(|(cut, w)| {
                            let ok = cut.len() == shards && cut.iter().enumerate().all(|(i, &r)| r == (i * each + at, i * each + at + w / shards));
                            at += w / shards;
                            ok
                        });
                    if !in_shards {
                        return err(format!(
                            "{what}: layer {l}'s q, k and v are rows {cuts:?} of {w} ({} rows), where the executor reads a fused matrix in shards, each its query heads' rows, then its key heads', then its value heads'",
                            it.rows
                        ));
                    }
                    // (FP8 as released, its block scales starting again at every shard: the loader decodes it a shard at a time by the description's
                    // shards, `ModelDesc::stored`, and packs the bf16 it stands for)
                    attn = attn.sharded(shards).map_err(|e| e.context(&format!("{what}: layer {l}")))?;
                    it
                }
                // (a value residual: the queries, the keys and the gate one product, of the block's input; the values another, of the blend, below)
                (None, false) if v_res && own_gate => item(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "g")?], &shape)?,
                (None, false) if v_res => item(vec![one(ar, "q")?, one(ar, "k")?], &shape)?,
                (None, true) if v_res => {
                    return err(format!(
                        "{what}: layer {l}'s value residual beside a gate of a value a head, where the executor's is a value a channel or none"
                    ))
                }
                // (relative logits, Inkling's: their product's rows after q, k, v and an own gate's, where the attention reads them)
                (None, false) if a.rel.is_some() && !v_res => {
                    let gate = if own_gate { vec![one(ar, "g")?] } else { Vec::new() };
                    item([vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?], gate, vec![one(ar, "rel")?]].concat(), &shape)?
                }
                (None, _) if a.rel.is_some() => {
                    return err(format!(
                        "{what}: layer {l}'s relative logits beside a value residual or a gate of a value a head, which the executor does not lay out"
                    ));
                }
                (None, false) if own_gate => item(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?, one(ar, "g")?], &shape)?,
                (None, false) => item(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?], &shape)?,
                (None, true) => padded(vec![one(ar, "q")?, one(ar, "k")?, one(ar, "v")?, one(ar, "g")?], &shape, 64)?,
            };
            // (the relative logits' bank of biases by distance, a small tensor as saved)
            if a.rel.is_some() {
                attn = attn.with_rel_table(name(&mut small, one(ar, "rel_table")?)).map_err(|e| e.context(&format!("{what}: layer {l}")))?;
            }
            // (a value residual's values: their own matrix, after the layer's two; their product's rows laid after the other product's)
            let values = match v_res {
                true => {
                    if fused.is_some() {
                        return err(format!("{what}: layer {l}'s value residual with q, k and v cut from one stored matrix, where the values' is its own"));
                    }
                    attn = attn.values_last().map_err(|e| e.context(&format!("{what}: layer {l}")))?;
                    Some(item(vec![one(ar, "v")?], &shape)?)
                }
                false => None,
            };
            let stride = qkv.rows + values.as_ref().map_or(0, |v| v.rows);
            if head_gate && stride >= attn.stride {
                attn.stride = stride;
            }
            if stride != attn.stride || values.as_ref().is_some_and(|v| v.rows != a.kv_heads * a.v_head_dim || v.cols != m.hidden) {
                return err(format!("{what}: layer {l}'s q, k and v product is {stride} wide, where its attention reads {}", attn.stride));
            }
            let own_rows = qkv.rows;
            mats.push(qkv);
            mats.push(item(vec![one(ar, "o")?], &shape)?);
            let mut ops = match values {
                None => vec![Op::Linear { w, x: Slot::H, y: Slot::Proj, name: "attention: qkv product" }],
                Some(v) => {
                    let vw = v.rows;
                    mats.push(v);
                    // (the blend's two factors of the layer's number, fp32 the hidden width each: s for the block's input, then 1 - s for the value source)
                    let factors = name(&mut small, one(ar, "v_res")?);
                    forms.push((factors, SmallForm::Blend(m.hidden)));
                    (qkg_w, vp_w) = (qkg_w.max(own_rows), vp_w.max(vw));
                    vec![
                        Op::Linear { w, x: Slot::H, y: Slot::Mix, name: "attention: q, k and gate product" },
                        Op::Rows { x: Slot::Mix, from: own_rows, y: Slot::Proj, to: stride, at: 0, width: own_rows },
                        // (H is this block's alone from here: the norm after the attention writes the next block's input)
                        Op::Blend { x: Slot::H, y: Slot::Blk, factors, width: m.hidden },
                        Op::Linear { w: w + 2, x: Slot::H, y: Slot::Kv, name: "attention: v product" },
                        Op::Rows { x: Slot::Kv, from: vw, y: Slot::Proj, to: stride, at: own_rows, width: vw },
                    ]
                }
            };
            if let Some((ix, local, table)) = sparse {
                let (ih, idim) = (ix.heads, ix.head_dim);
                let index = item(vec![one(ar, "index_q")?, one(ar, "index_k")?], &shape)?;
                if index.rows != (ih + 1) * idim {
                    return err(format!(
                        "{what}: layer {l}'s index queries and key are {} rows, where {ih} query heads and a key of {idim} are {}",
                        index.rows,
                        (ih + 1) * idim
                    ));
                }
                mats.push(index);
                let (iqn, ikn) = (name(&mut small, one(ar, "index_q_norm")?), name(&mut small, one(ar, "index_k_norm")?));
                rings.extend([Ring::keys(idim, 1, 0), Ring::keys(idim, 1, 0)]);
                let (raw, keys) = (ring + 1, ring + 2);
                ops.extend([
                    Op::Linear { w: mats.len() - 1, x: Slot::H, y: Slot::Qr, name: "indexer: product" },
                    // (pools of one token: each token's key normed and turned at its own position)
                    Op::IdxMean { heads: ih, dim: idim, block: 1, q_norm: iqn, k_norm: ikn, rope: table, keys: raw, pools: keys },
                    Op::IdxPick(super::IdxPick {
                        heads: ih,
                        ratio: ix.block,
                        top_k: ix.top_k / ix.block,
                        expand: true,
                        tail: false,
                        wscale: 1.0,
                        score: super::IdxScore::F32 { dim: idim, scale: 1.0 },
                        keys: super::IdxKeys::BlockMax { ring: keys, local },
                        weighted: false,
                        cand: None,
                        own: false,
                    }),
                ]);
                index_w = ((ih + 1) * idim, ih * idim);
            }
            if let Some((ix, d, r, span)) = dash {
                let idim = ix.head_dim;
                let index = padded(vec![one(ar, "index_q")?, one(ar, "index_k")?], &shape, 64)?;
                if index.rows != (2 * idim).div_ceil(64) * 64 {
                    return err(format!("{what}: layer {l}'s router's query and key are {} rows, where two of {idim} are {}", index.rows, 2 * idim));
                }
                let row = index.rows;
                mats.push(index);
                // (the norms' weights and the vector that weighs a block's keys as the kernels read them, bf16, whatever the release stores them in)
                let mut rounded = |small: &mut Vec<String>, r: &str| -> Result<usize> {
                    let i = name(small, one(ar, r)?);
                    forms.push((i, SmallForm::Rounded));
                    Ok(i)
                };
                let (q_norm, k_norm, cls) = (rounded(&mut small, "index_q_norm")?, rounded(&mut small, "index_k_norm")?, rounded(&mut small, "index_cls")?);
                // (a token's router key in fp32: 2 idim bf16 values' room; a block's summary idim fp32, held in the rows of its last `span` positions,
                // which one block of the pages holds: every ring's block is then the same positions', shared and found by name as the keys' and the
                // values' are, and a summary is in the block of the token that closes it)
                rings.extend([Ring::keys(2 * idim, 1, 0), Ring::keys(2 * idim / span, 1, 0)]);
                let (keys, sums) = (ring + 1, ring + 2);
                ops.extend([
                    Op::Linear { w: mats.len() - 1, x: Slot::H, y: Slot::Qr, name: "indexer: product" },
                    Op::IdxDash(super::picked::IdxDash {
                        dim: idim,
                        block: ix.block,
                        span,
                        row,
                        q_norm,
                        k_norm,
                        cls,
                        theta: r.theta,
                        freq_dim: r.freq_dim,
                        turned: r.freqs,
                        pages: d.pages.theta,
                        eps: d.norm.eps,
                        keys,
                        sums,
                    }),
                    Op::IdxPick(super::IdxPick {
                        heads: 1,
                        ratio: ix.block,
                        top_k: ix.top_k / ix.block,
                        expand: true,
                        tail: false,
                        wscale: 1.0,
                        score: super::IdxScore::F32 { dim: idim, scale: 1.0 },
                        keys: super::IdxKeys::Dash {
                            ring: sums,
                            keys,
                            cls,
                            route: super::picked::DashRoute {
                                nk: a.kv_heads,
                                local: d.local,
                                top_m: d.top_m,
                                by: d.scale / (idim as f32).sqrt(),
                                floor: d.floor,
                                sigma: d.sigma,
                                span,
                                windowed: a.prompt_kept,
                            },
                        },
                        weighted: false,
                        cand: None,
                        own: true,
                    }),
                ]);
                // (the query in fp32: two bf16 values' room each)
                index_w = (row, 2 * idim);
            }
            if let Some((ix, query, key, theta)) = regions {
                let (ih, idim) = (ix.heads, ix.head_dim);
                let index = padded(vec![one(ar, "index_q")?, one(ar, "index_k")?, one(ar, "index_z")?, one(ar, "index_w")?], &shape, 64)?;
                let want = (ih + 2) * idim + ih;
                if index.rows != want.div_ceil(64) * 64 {
                    return err(format!(
                        "{what}: layer {l}'s index queries, key, gate and weights are {} rows, where {ih} query heads, a key and a gate of {idim} and a weight a                          head are {want}",
                        index.rows
                    ));
                }
                let row = index.rows;
                mats.push(index);
                // (the norms' weights and the key's bias as the kernel reads them, bf16, whatever the release stores them in)
                let mut rounded = |small: &mut Vec<String>, r: &str| -> Result<usize> {
                    let i = name(small, one(ar, r)?);
                    forms.push((i, SmallForm::Rounded));
                    Ok(i)
                };
                let (q_norm, k_norm, k_bias) =
                    (rounded(&mut small, "index_q_norm")?, rounded(&mut small, "index_k_norm")?, rounded(&mut small, "index_k_norm_bias")?);
                // (a token's key in fp32 and its gate in bf16: 3 idim bf16 values' room; a region's summary idim fp32, held as a ring of a row a
                // position, a region's summary the rows of its positions: its blocks are then every ring's, a block's positions, shared and found by
                // name as the keys' and the values' are)
                rings.extend([Ring::keys(3 * idim, 1, 0), Ring::keys(2 * idim / ix.block, 1, 0)]);
                let (keys, sums) = (ring + 1, ring + 2);
                let per = ih / a.kv_heads;
                ops.extend([
                    Op::Linear { w: mats.len() - 1, x: Slot::H, y: Slot::Qr, name: "indexer: product" },
                    Op::IdxRegions(super::picked::IdxRegions {
                        heads: ih,
                        dim: idim,
                        block: ix.block,
                        row,
                        q_norm,
                        q_plus: query.weight == NormWeight::PlusOne,
                        k_norm,
                        k_bias,
                        theta,
                        turned: ix.rope,
                        eps: (query.eps, key.eps),
                        keys,
                        sums,
                    }),
                    Op::IdxPick(super::IdxPick {
                        heads: a.kv_heads,
                        ratio: ix.block,
                        top_k: ix.top_k / ix.block,
                        expand: true,
                        tail: false,
                        wscale: 1.0,
                        score: super::IdxScore::F32 { dim: idim, scale: 1.0 },
                        keys: super::IdxKeys::Regions { ring: sums, per, row },
                        weighted: true,
                        cand: None,
                        own: true,
                    }),
                ]);
                // (the queries in fp32: two bf16 values' room each)
                index_w = (row, 2 * ih * idim);
            }
            // (the short convolutions with their residual, Inkling's: the keys' and the values' in place in the product's rows before the attention prepares
            // them, one operation over their columns side by side, its taps the two tensors joined; the output's in O after its product. A state each, fp32)
            let conv = match a.conv {
                None => None,
                Some(c) => {
                    let (kw, vw) = (a.kv_heads * a.head_dim, a.kv_heads * a.v_head_dim);
                    if c.taps == 0
                        || c.taps > crate::kern::SHORT_CONV_TAPS
                        || attn.shards != 1
                        || attn.v_off != Some(attn.k_off + kw)
                        || a.kv_from.is_some()
                        || v_res
                    {
                        return err(format!(
                            "{what}: layer {l}'s short convolutions of {} taps on keys and values at {} and {:?}: the kernel takes 1 to {} taps, on the keys' and \
                             the values' own products side by side",
                            c.taps,
                            attn.k_off,
                            attn.v_off,
                            crate::kern::SHORT_CONV_TAPS
                        ));
                    }
                    let kv = name(&mut small, format!("{}|{}", one(ar, "k_conv")?, one(ar, "v_conv")?));
                    forms.push((kv, SmallForm::Joined));
                    let o = name(&mut small, one(ar, "o_conv")?);
                    states.extend([c.state(kw + vw) * 4, c.state(m.hidden) * 4]);
                    let s0 = states.len() - 2;
                    ops.push(Op::ConvRes { x: Slot::Proj, row: stride, at: attn.k_off, d: kw + vw, w: kv, state: s0, taps: c.taps, div: 0.0 });
                    Some(Op::ConvRes { x: Slot::O, row: m.hidden, at: 0, d: m.hidden, w: o, state: s0 + 1, taps: c.taps, div: 0.0 })
                }
            };
            ops.extend([Op::Attn(attn), Op::Linear { w: w + 1, x: Slot::Att, y: Slot::O, name: "attention: o product" }]);
            ops.extend(conv);
            (ops, stride, a.heads * a.head_dim, a.heads * a.v_head_dim)
        } else {
            let Body::Mixer(Mixer::ShortConv(c)) = &ab.body else { unreachable!() };
            // (the kind's biases are on its two products as well as its convolution: the executor's products have none)
            if c.bias {
                return err(format!(
                    "{what}: layer {l}'s short convolution has biases (on its products and its convolution), which the executor does not run yet"
                ));
            }
            if c.taps == 0 || c.taps > crate::kern::SHORT_CONV_TAPS {
                return err(format!("{what}: layer {l}'s short convolution has {} taps, where the kernel takes 1 to {}", c.taps, crate::kern::SHORT_CONV_TAPS));
            }
            let taps = name(&mut small, one(ar, "conv")?);
            let into = item(vec![one(ar, "in")?], &shape)?;
            if (into.rows, into.cols) != (3 * m.hidden, m.hidden) {
                return err(format!(
                    "{what}: layer {l}'s short convolution's input product is {} x {}, where B, C and x are {} rows each",
                    into.rows, into.cols, m.hidden
                ));
            }
            mats.push(into);
            mats.push(item(vec![one(ar, "o")?], &shape)?);
            // (a sequence's state: each channel's last taps - 1 values of the gated product, fp32)
            let state = states.len();
            states.push(c.state(m.hidden) * 4);
            let ops = vec![
                Op::Linear { w, x: Slot::H, y: Slot::Proj, name: "short convolution: in product" },
                Op::ShortConv { w: taps, state, d: m.hidden, taps: c.taps, row: 3 * m.hidden },
                Op::Linear { w: w + 1, x: Slot::Xc, y: Slot::O, name: "short convolution: out product" },
            ];
            (ops, 3 * m.hidden, 0, 0)
        };
        (qr_w, iq_w) = (qr_w.max(index_w.0), iq_w.max(index_w.1));
        // (the MLP's two matrices, after the mixer's: its two, and a sparse attention's index product)
        let mlp_w = mats.len();
        // (a block of experts whose outputs are each normed by its own weight, Ergo's: its shared expert the lowering's own operations, on H into Xc (its two
        // matrices stored turned, read turned: `weights::turned_member`), normed by its weight into D, then added to the experts' sum, `Op::Blend` of ones)
        let out_normed = match &fb.body {
            Body::Ffn(Ffn::Moe(moe)) if moe.out_norm.is_some() => Some(moe),
            _ => None,
        };
        let mut ergo_moe = None;
        if let Some(moe) = out_normed {
            let n = moe.out_norm.unwrap_or(crate::runtime::kinds::Norm::rms(eps));
            let relu2 = |x: &crate::runtime::kinds::Mlp| x.act == Act::Relu2 && !x.gated && !x.bias && x.clamp.is_none();
            if !gated
                || n.kind != NormKind::Rms
                || n.weight != NormWeight::Plain
                || !relu2(&moe.expert)
                || !moe.shared.as_ref().is_some_and(relu2)
                || moe.shared_gate
                || moe.latent.is_some()
                || m.hidden > crate::moe::OUT_NORM_WIDTH
            {
                return err(format!(
                    "{what}: layer {l}'s experts' outputs normed by {n:?} beside experts of {:?}, a shared expert of {:?} (gated {}), on a width of {}: the \
                     executor norms relu(x)^2 experts' outputs and their shared expert's, an RMS norm times its weight, on widths of {} at most, in a model of \
                     Ergo's residual gates",
                    moe.expert,
                    moe.shared,
                    moe.shared_gate,
                    m.hidden,
                    crate::moe::OUT_NORM_WIDTH
                ));
            }
            let turned = |r: &str| -> Result<(String, Vec<usize>)> {
                match role(fr, r) {
                    Some(Source::Transposed(t)) => Ok((t.clone(), shape(t).ok_or_else(|| Error(format!("the checkpoint has no tensor {t}")))?)),
                    other => err(format!("{what}: layer {l}'s {r} is {other:?}, where one matrix stored turned is")),
                }
            };
            let ((up, us), (down, ds)) = (turned("shared_up")?, turned("shared_down")?);
            let (si, hid) = match (&us[..], &ds[..]) {
                ([h, a], [b, h2]) if a == b && h == h2 && *h == m.hidden => (*a, *h),
                _ => {
                    return err(format!(
                        "{what}: layer {l}'s shared expert stored as {us:?} and {ds:?}, where [{}, inter] and [inter, {}] are",
                        m.hidden, m.hidden
                    ))
                }
            };
            let sh_w = mats.len();
            mats.push(Item { members: vec![crate::weights::turned_member(&up)], rows: si, cols: hid });
            mats.push(Item { members: vec![crate::weights::turned_member(&down)], rows: hid, cols: si });
            gu_w = gu_w.max(si);
            let shared_norm = name(&mut small, one(fr, "shared_out_norm")?);
            let norm_w = name(&mut small, one(fr, "expert_out_norm")?);
            small_f32.push(norm_w);
            let ones = name(&mut small, String::new());
            forms.push((ones, SmallForm::Const(1.0, 2 * m.hidden)));
            ergo_moe = Some((sh_w, si, shared_norm, norm_w, n.eps, ones));
            xc_w = m.hidden;
        }
        // (experts stored quantized in one stack a layer, the MXFP8 release's FP8 and the MXFP4 release's 4-bit codes: read by the scales the description
        // names, each expert's rows decoded to bf16 as they are read, `experts::Stacked`)
        let inter = if experts {
            // (experts stored as packed 4-bit codes with a byte's scale a run, MiMo's as released: read by the scales the description names,
            // `experts::Held::stored`, each matrix the bf16 it stands for; Ergo's shared expert's width, its activation's own columns in M)
            ergo_moe.map_or(0, |e| e.1)
        } else {
            // (the first product: the gate's rows then the up's, or the up's alone where there is no gate; one matrix of both, its rows as they are or
            // stored interleaved, Inkling's: `weights::halves_member`)
            let first = match role(fr, "gate_up") {
                _ if ungated => item(vec![one(fr, "up")?], &shape)?,
                Some(Source::Tensor(n)) => item(vec![n.clone()], &shape)?,
                Some(Source::Deinterleaved(n)) => {
                    let it = item(vec![n.clone()], &shape)?;
                    crate::weights::Item { members: vec![crate::weights::halves_member(n)], ..it }
                }
                Some(other) => return err(format!("{what}: layer {l}'s MLP's gate and up are {other:?}, where one tensor is")),
                None => item(vec![one(fr, "gate")?, one(fr, "up")?], &shape)?,
            };
            let inter = if ungated { first.rows } else { first.rows / 2 };
            gu_w = gu_w.max(first.rows);
            mats.push(first);
            mats.push(item(vec![one(fr, "down")?], &shape)?);
            inter
        };
        // (after the feed-forward, Inkling's: a dense MLP's output times its learned scalar (`Op::Blend` of the scalar and 0, fp32, `SmallForm::Scalar`),
        // then the short convolution with its residual on the block's output, a state of its own)
        let (out_scale, out_conv) = match &fb.body {
            Body::Ffn(Ffn::Mlp(mlp)) => (mlp.out_scale, mlp.conv),
            Body::Ffn(Ffn::Moe(moe)) => (false, moe.conv),
            _ => (false, None),
        };
        let out_scale = match out_scale {
            true => {
                let at = name(&mut small, one(fr, "out_scale")?);
                forms.push((at, SmallForm::Scalar(m.hidden)));
                Some(at)
            }
            false => None,
        };
        let out_conv = match out_conv {
            None => None,
            Some(c) if c.taps == 0 || c.taps > crate::kern::SHORT_CONV_TAPS => {
                return err(format!(
                    "{what}: layer {l}'s feed-forward's short convolution has {} taps, where the kernel takes 1 to {}",
                    c.taps,
                    crate::kern::SHORT_CONV_TAPS
                ));
            }
            Some(c) => {
                let w = name(&mut small, one(fr, "out_conv")?);
                states.push(c.state(m.hidden) * 4);
                Some((w, states.len() - 1, c.taps))
            }
        };
        // (the feed-forward's operations, its output into `y`: H through the MLP's two products, or through the layer's experts; then what follows it)
        let mut feed = |y: Slot| -> Vec<Op> {
            let mut ops = if experts {
                n_moe += 1;
                match ergo_moe {
                    None => vec![Op::Moe(MoeOp { y, ..MoeOp::of(n_moe - 1) })],
                    Some((sh_w, si, shared_norm, norm_w, ne, ones)) => vec![
                        Op::Linear { w: sh_w, x: Slot::H, y: Slot::Gu, name: "shared expert: up product" },
                        Op::GatedAct { inter: si, act: crate::moe::Act::Relu2 },
                        // (its output in Xc, normed into D: a norm in place would be the residual's operation, `entry::residual_op`)
                        Op::Linear { w: sh_w + 1, x: Slot::M, y: Slot::Xc, name: "shared expert: down product" },
                        Op::RmsNorm { x: Slot::Xc, w: shared_norm, y: Slot::D, weight: NormW::Plain, eps: ne },
                        Op::Moe(MoeOp { y, out_norm: Some((norm_w, ne)), ..MoeOp::of(n_moe - 1) }),
                        Op::Blend { x: y, y: Slot::D, factors: ones, width: m.hidden },
                    ],
                }
            } else if let Some(numbers) = xielu {
                vec![
                    Op::Linear { w: mlp_w, x: Slot::H, y: Slot::Gu, name: "MLP: up product" },
                    Op::Xielu { inter, numbers },
                    Op::Linear { w: mlp_w + 1, x: Slot::M, y, name: "MLP: down product" },
                ]
            } else if let Some(act) = own_act {
                let first = if ungated { "MLP: up product" } else { "MLP: gate and up product" };
                vec![
                    Op::Linear { w: mlp_w, x: Slot::H, y: Slot::Gu, name: first },
                    Op::GatedAct { inter, act },
                    Op::Linear { w: mlp_w + 1, x: Slot::M, y, name: "MLP: down product" },
                ]
            } else {
                vec![Op::GateUpSilu { w: mlp_w, inter }, Op::Linear { w: mlp_w + 1, x: Slot::M, y, name: "MLP: down product" }]
            };
            if let Some(factors) = out_scale {
                ops.push(Op::Blend { x: y, y, factors, width: m.hidden });
            }
            if let Some((w, state, taps)) = out_conv {
                ops.push(Op::ConvRes { x: y, row: m.hidden, at: 0, d: m.hidden, w, state, taps, div: 0.0 });
            }
            ops
        };
        let mut layer = Vec::with_capacity(10);
        if let (true, Some(zero)) = (parallel, zeros) {
            // (LayerNorms: as below, both outputs added here, each in turn, then the next layer's norm, or the final one, of the residual into H)
            let ln = |w: usize| Op::LayerNorm { x: Slot::X, w, b: zero, y: Slot::H, eps };
            // (deepstack, the Qwen-VL tower's (`kinds::VisionDesc::deep`, North's): set k's rows added to the residual at the image's tokens before
            // layer k's norm of it: the first layer's set after the embedding's own operation, which normed it, then normed again; a later layer's at
            // the end of the layer before, before its norm of the residual for the next)
            let deep_at = |at: usize| deep_sets.iter().position(|&x| x == at).map(|set| Op::Deep { set, last: deep_sets.iter().all(|&x| x <= at) });
            if l == 0 {
                first = Some(ln(norm_in));
                if let Some(op) = deep_at(0) {
                    layer.extend([op, ln(norm_in)]);
                    lowered_sets += 1;
                }
            }
            layer.extend(mixer);
            layer.push(Op::Add { x: Slot::O });
            layer.extend(feed(Slot::D));
            layer.push(Op::Add { x: Slot::D });
            let next = match l + 1 < layers {
                true => name(&mut small, one(&d.blocks[2 * (l + 1)], "norm_in")?),
                false => *final_at.insert(name(&mut small, d.final_norm.clone())),
            };
            if let Some(op) = deep_at(l + 1).filter(|_| l + 1 < layers) {
                layer.push(op);
                lowered_sets += 1;
            }
            layer.push(ln(next));
            ops.push(layer);
            (proj_w, q_w, att_w, inter_w) = (proj_w.max(stride), q_w.max(heads_w), att_w.max(out_w), inter_w.max(inter));
            continue;
        }
        if parallel {
            // (one norm a layer, into H, which the attention and the feed-forward both read; the attention's output added at once, the feed-forward's by the
            // next layer's first operation, or by the head after the last: the residual plus the one, then the other, as the release sums them)
            match l {
                0 => first = Some(begin(norm_in, &mut layer)),
                _ => layer.push(Op::NormAdd { y: Slot::D, w: norm_in, plus1: false }),
            }
            layer.extend(mixer);
            layer.push(Op::Add { x: Slot::O });
            layer.extend(feed(Slot::D));
            ops.push(layer);
            (proj_w, q_w, att_w, inter_w) = (proj_w.max(stride), q_w.max(heads_w), att_w.max(out_w), inter_w.max(inter));
            continue;
        }
        let Some(post) = post else { unreachable!("a layer of one block after another names its feed-forward's norm") };
        if mixed || gated {
            // (each block: its norm of the residual into H, its body into O, O normed in place where the block has a norm after it, then the residual
            // times the block's one factor plus O times its other, `Op::GatedResidual` of two constants a column, or of a gate's two factors a channel of
            // the block's parameter (Ergo's); the final norm after the last, into H)
            let mut factors = |r: &Residual, roles: &[(String, Source)]| -> Result<(usize, usize)> {
                match *r {
                    Residual::Mixed { keep, add } => {
                        let (alpha, beta) = (name(&mut small, String::new()), name(&mut small, String::new()));
                        forms.extend([(alpha, SmallForm::Const(keep, m.hidden)), (beta, SmallForm::Const(add, m.hidden))]);
                        Ok((alpha, beta))
                    }
                    Residual::Gated(crate::runtime::kinds::GateP { temperature, unfloored: true, merged }) => {
                        let g = one(roles, "res_gate")?;
                        let (alpha, beta) = (name(&mut small, g.clone()), name(&mut small, g));
                        forms.extend([
                            (alpha, SmallForm::ResGate { beta: false, temperature, merged }),
                            (beta, SmallForm::ResGate { beta: true, temperature, merged }),
                        ]);
                        Ok((alpha, beta))
                    }
                    ref r => err(format!("{what}: layer {l}'s residual is {r:?} beside blocks of two factors")),
                }
            };
            let ((ka, aa), (kf, af)) = (factors(&ab.residual, ar)?, factors(&fb.residual, fr)?);
            let outs = match sandwich {
                true => Some((name(&mut small, one(ar, "norm_out")?), name(&mut small, one(fr, "norm_out")?))),
                false => None,
            };
            match l {
                // (Ergo's: nothing first, and the first layer's own first run its norm of the residual, as every layer's: kindcheck runs a layer alone)
                0 if gated && m.embed.scale == 1.0 && embed_ones.is_none() => {
                    first = Some(Op::Nop);
                    layer.push(Op::RmsNorm { x: Slot::X, w: norm_in, y: Slot::H, weight: nw, eps });
                }
                0 => first = Some(begin(norm_in, &mut layer)),
                _ => layer.push(Op::RmsNorm { x: Slot::X, w: norm_in, y: Slot::H, weight: nw, eps }),
            }
            layer.extend(mixer);
            if let Some((post_attn, _)) = outs {
                layer.push(Op::RmsNorm { x: Slot::O, w: post_attn, y: Slot::O, weight: nw, eps: post_eps });
            }
            layer.extend([Op::GatedResidual { alpha: ka, beta: aa }, Op::RmsNorm { x: Slot::X, w: post, y: Slot::H, weight: nw, eps }]);
            layer.extend(feed(Slot::O));
            if let Some((_, post_mlp)) = outs {
                layer.push(Op::RmsNorm { x: Slot::O, w: post_mlp, y: Slot::O, weight: nw, eps: post_eps });
            }
            layer.push(Op::GatedResidual { alpha: kf, beta: af });
            if l + 1 == layers {
                let w = *final_at.insert(name(&mut small, d.final_norm.clone()));
                layer.push(Op::RmsNorm { x: Slot::X, w, y: Slot::H, weight: nw, eps });
            }
            ops.push(layer);
            (proj_w, q_w, att_w, inter_w) = (proj_w.max(stride), q_w.max(heads_w), att_w.max(out_w), inter_w.max(inter));
            continue;
        }
        if sandwich && !own_post {
            // (each block's output normed, then added; the add leaves the next block's input normed in H: the next layer's, or the final norm's on the last)
            let (post_attn, post_mlp) = (name(&mut small, one(ar, "norm_out")?), name(&mut small, one(fr, "norm_out")?));
            let next = if l + 1 < layers {
                name(&mut small, one(&d.blocks[2 * (l + 1)], "norm_in")?)
            } else {
                *final_at.insert(name(&mut small, d.final_norm.clone()))
            };
            if l == 0 {
                first = Some(begin(norm_in, &mut layer));
            }
            layer.extend(mixer);
            layer.push(Op::AddNorm { y: Slot::O, post: post_attn, scalar: None, next: post });
            layer.extend(feed(Slot::D));
            layer.push(Op::AddNorm { y: Slot::D, post: post_mlp, scalar: None, next });
            ops.push(layer);
            (proj_w, q_w, att_w, inter_w) = (proj_w.max(stride), q_w.max(heads_w), att_w.max(out_w), inter_w.max(inter));
            continue;
        }
        if let Some((alpha, beta)) = gate {
            // (each block: its norm of the residual, its body into O, the residual plus the scale times O; the final norm after the last, into H for the head)
            // (deepstack, `kinds::Windows`: an image's rows of the layer's set added to the residual at its tokens before the layer's norm; the first
            // layer's norm is the embedding's own operation, which ran, so the layer norms the residual again after its set's rows are added: the
            // norm every layer's first run makes its input with)
            let deep = deep_sets.iter().position(|&at| at == l).map(|set| Op::Deep { set, last: deep_sets.iter().all(|&at| at <= l) });
            let norm = Op::RmsNorm { x: Slot::X, w: norm_in, y: Slot::H, weight: NormW::Plain, eps };
            match l {
                0 => {
                    first = Some(begin(norm_in, &mut layer));
                    if let Some(op) = deep.clone() {
                        if !layer.is_empty() || !matches!(first, Some(Op::EmbedNorm { .. } | Op::RmsNorm { weight: NormW::Plain, .. })) {
                            return err(format!(
                                "{what}: an image's rows added before the first layer of a model whose embedding is {:?}: not lowered",
                                m.embed
                            ));
                        }
                        layer.extend([op, norm]);
                    }
                }
                _ => {
                    layer.extend(deep.clone());
                    layer.push(norm);
                }
            }
            lowered_sets += deep.is_some() as usize;
            layer.extend(mixer);
            layer.extend([Op::GatedResidual { alpha, beta }, Op::RmsNorm { x: Slot::X, w: post, y: Slot::H, weight: NormW::Plain, eps }]);
            layer.extend(feed(Slot::O));
            layer.push(Op::GatedResidual { alpha, beta });
            if l + 1 == layers {
                let w = *final_at.insert(name(&mut small, d.final_norm.clone()));
                layer.push(Op::RmsNorm { x: Slot::X, w, y: Slot::H, weight: NormW::Plain, eps });
            }
            ops.push(layer);
            (proj_w, q_w, att_w, inter_w) = (proj_w.max(stride), q_w.max(heads_w), att_w.max(out_w), inter_w.max(inter));
            continue;
        }
        // (in a sandwich of norms of their own, each block's output normed in place at its norm's eps before the add: `own_post`)
        let outs = match own_post {
            true => Some((name(&mut small, one(ar, "norm_out")?), name(&mut small, one(fr, "norm_out")?))),
            false => None,
        };
        // (deepstack, the Qwen-VL tower's (`kinds::VisionDesc::deep`): set k's rows added to the residual at the image's tokens before layer k's norm of it:
        // the first layer's set after the embedding's own operation, which normed it, then normed again; a later layer's after the add of the layer
        // before's output, which its first operation else makes with the norm)
        let deep = deep_sets.iter().position(|&at| at == l).map(|set| Op::Deep { set, last: deep_sets.iter().all(|&at| at <= l) });
        lowered_sets += deep.is_some() as usize;
        let norm = Op::RmsNorm { x: Slot::X, w: norm_in, y: Slot::H, weight: nw, eps };
        match (l, deep) {
            (0, None) => first = Some(begin(norm_in, &mut layer)),
            (0, Some(op)) => {
                first = Some(begin(norm_in, &mut layer));
                if !layer.is_empty() || v_res {
                    return err(format!("{what}: an image's rows added before the first layer of a model whose embedding is {:?}: not lowered", m.embed));
                }
                layer.extend([op, norm]);
            }
            (_, None) => layer.push(Op::NormAdd { y: Slot::D, w: norm_in, plus1: bplus1 }),
            (_, Some(op)) => layer.extend([Op::Add { x: Slot::D }, op, norm]),
        }
        layer.extend(mixer);
        if let Some((post_attn, _)) = outs {
            layer.push(Op::RmsNorm { x: Slot::O, w: post_attn, y: Slot::O, weight: nw, eps: post_eps });
        }
        layer.push(Op::NormAdd { y: Slot::O, w: post, plus1: bplus1 });
        layer.extend(feed(Slot::D));
        if let Some((_, post_mlp)) = outs {
            layer.push(Op::RmsNorm { x: Slot::D, w: post_mlp, y: Slot::D, weight: nw, eps: post_eps });
        }
        ops.push(layer);
        (proj_w, q_w, att_w, inter_w) = (proj_w.max(stride), q_w.max(heads_w), att_w.max(out_w), inter_w.max(inter));
    }
    let final_norm = match final_at {
        Some(at) => at,
        None => name(&mut small, d.final_norm.clone()),
    };
    if lowered_sets != deep_sets.len() {
        return err(format!(
            "{what}: an image's rows are added before layers {deep_sets:?} (deepstack), which this lowering takes in a model of plain pre-norm layers, of blocks whose residual is a scaled add, or of parallel blocks on LayerNorms: {lowered_sets} of {} lowered",
            deep_sets.len()
        ));
    }
    // (looped depth, `kinds::Looped`: the run's layers listed again for each later pass, after the first pass's, over the same matrices and small
    // tensors; a pass's attention with a ring of its own, so a position's keys and values are held a pass. The layers above are the first pass's and
    // the layers outside the run, as a model with no loop has them. Between passes: where the loop norms the residual (`Between::FinalNorm`), the last
    // layer of each pass but the last adds its feed-forward's output to the residual (`Op::Add`, the add a next layer's first operation does) and
    // norms the residual in place by the final norm's weight (`Op::RmsNorm` X to X), and the next pass's first layer begins with its norm of the
    // residual alone (`Op::RmsNorm` X to H: its own first run makes its input from the residual it is given, with nothing left to add); where it does
    // not (`Between::AsIs`), the next pass's first layer adds and norms as any layer after another does (`Op::NormAdd`). In a model of plain pre-norm
    // layers with a plain add, whose last add and final norm are the head's)
    if let Some(lp) = &d.looped {
        use crate::runtime::kinds::{Between, Looped};
        lp.held_by(m.blocks.len()).map_err(|e| e.context(what))?;
        if !deep_sets.is_empty() {
            return err(format!("{what}: an image's rows added between the layers of a model of looped depth: not lowered"));
        }
        if let Some(why) = lp.unbuilt() {
            return err(format!("{what}: {why}"));
        }
        // (a pass that starts from the entry's norm: the normalized residual's lowering's, `dynamic::ngpt`)
        if lp.between == Between::FinalNormPlusEntry {
            return err(format!("{what}: {}", Looped::PLUS_ENTRY_NOT_RUN));
        }
        let plain = !(parallel || sandwich || mixed || scaled.is_some() || v_res || layer_norm || embed_ones.is_some());
        if !plain || lp.blocks.0 % 2 != 0 || lp.blocks.1 % 2 != 0 {
            return err(format!(
                "{what}: {}: here blocks {}..{} of a model whose first block's residual is {:?}, a norm after each block {sandwich}, an embedding of {:?}",
                Looped::NOT_RUN,
                lp.blocks.0,
                lp.blocks.1,
                m.blocks[0].residual,
                m.embed
            ));
        }
        let (la, lb) = (lp.blocks.0 / 2, lp.blocks.1 / 2);
        let enter = norm_ins[la];
        let mut run: Vec<Vec<Op>> = Vec::with_capacity((lp.passes - 1) * (lb - la));
        for _pass in 1..lp.passes {
            for l in la..lb {
                let mut layer = Vec::with_capacity(ops[l].len() + 1);
                for op in &ops[l] {
                    layer.push(match op {
                        // (the pass's own keys and values: the first pass's ring's shape, a ring of its own)
                        Op::Attn(a) if a.writes && !a.picked && a.kept.is_none() => {
                            let ring = rings.len();
                            rings.push(rings[a.ring].clone());
                            Op::Attn(AttnOp { ring, ..a.clone() })
                        }
                        op if op.rings().is_empty() && op.states().is_empty() && !matches!(op, Op::Moe(_)) => op.clone(),
                        op => {
                            return err(format!(
                                "{what}: looped depth over layer {l}'s {op:?}: a pass of its own of an indexer's rings, a mixer's state or a block of \
                                 experts is not run yet (a pass's attention has a ring of its own)"
                            ))
                        }
                    });
                }
                if l == la {
                    // (the run's first layer in a later pass: after the layer before it in a model with no loop it adds that layer's output and norms,
                    // `Op::NormAdd`, where it is not the model's first; here it follows the run's last layer)
                    let first = match lp.between {
                        Between::FinalNorm => Op::RmsNorm { x: Slot::X, w: enter, y: Slot::H, weight: nw, eps },
                        _ => Op::NormAdd { y: Slot::D, w: enter, plus1: bplus1 },
                    };
                    match la {
                        0 => layer.insert(0, first),
                        _ => layer[0] = first,
                    }
                }
                run.push(layer);
            }
        }
        if lp.between == Between::FinalNorm {
            // (the last layer of each pass but the last: the first pass's, `ops[lb - 1]`, and every later pass's but the last pass's)
            let between = [Op::Add { x: Slot::D }, Op::RmsNorm { x: Slot::X, w: final_norm, y: Slot::X, weight: nw, eps }];
            ops[lb - 1].extend(between.clone());
            let per = lb - la;
            for pass in 1..lp.passes - 1 {
                run[pass * per - 1].extend(between.clone());
            }
        }
        // (the run's later passes after its first; then the layers after the run, the first of which adds the last pass's last output as it would the
        // first's)
        let after = ops.split_off(lb);
        ops.extend(run);
        ops.extend(after);
    }
    // (Ergo's norms' weights, fp32 as released: each small tensor of the model that has no form of its own and is not read fp32, as bf16)
    if gated {
        let bare: Vec<usize> = (0..small.len()).filter(|i| !small[*i].is_empty() && !forms.iter().any(|f| f.0 == *i) && !small_f32.contains(i)).collect();
        forms.extend(bare.into_iter().map(|i| (i, SmallForm::Rounded)));
    }
    let embed = mats.len();
    mats.push(item(vec![d.embed.clone()], &shape)?);
    let lm = match (&d.head, m.head.tied) {
        (None, true) => embed,
        (Some(h), false) => {
            mats.push(item(vec![h.clone()], &shape)?);
            embed + 1
        }
        (h, tied) => return err(format!("{what}: a head of {h:?} where tied is {tied}")),
    };
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, m.hidden),
        (Slot::H, m.hidden),
        (Slot::Proj, proj_w),
        (Slot::Qo, q_w),
        (Slot::Att, att_w),
        (Slot::O, m.hidden),
        (Slot::Gu, gu_w),
        (Slot::M, inter_w),
        (Slot::D, m.hidden),
        // (a short convolution's output, which its second product reads)
        (Slot::Xc, if states.is_empty() { xc_w } else { m.hidden }),
        // (a sparse attention's index product, and its normed and turned queries)
        (Slot::Qr, qr_w),
        (Slot::Iq, iq_w),
        (Slot::Hlast, m.hidden),
        // (a value residual's: the product of queries, keys and gate, the values' product, and the value source)
        (Slot::Mix, qkg_w),
        (Slot::Kv, vp_w),
        (Slot::Blk, if v_res { m.hidden } else { 0 }),
    ] {
        widths[s as usize] = w;
    }
    pack_ends(ModelDesc {
        family: what,
        hidden: m.hidden,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        first: first.ok_or_else(|| Error(format!("{what}: no layers")))?,
        layers: ops,
        states,
        // (the sandwich residual's last add leaves the final norm's output in H, which the head reads)
        // (and LayerNorms' last one in H too, after the last layer's adds)
        final_norm: ((!sandwich || own_post) && scaled.is_none() && !mixed && !gated && !layer_norm).then_some((final_norm, Slot::D, plus1)),
        decoded: true,
        few_rows_as_before: false,
        embed,
        lm,
        softcap: m.head.softcap.unwrap_or(0.0),
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        // (the head's scale: 0 where there is none, which the head's kernel takes as nothing to do)
        logit_mult: if m.head.scale == 1.0 { 0.0 } else { m.head.scale },
        host: Vec::new(),
        context: Vec::new(),
        // (the stored formats the description names: its loader reads a matrix held quantized by them)
        stored: d.stored(),
        correction: None,
        logit_chan: None,
        masked: m.head.masked,
        blocks: d.steps,
    })
}

/// Qwen3.8-Flash-Next (`qwen4_exp_text`, Ibis's model) on the shared operations, from its layer kinds alone: every block inside the gated residuals (`Op::StreamsPre`
/// with `StreamsMix::Gated`, `Op::StreamsPost` gated) over the four streams the embedding row becomes (`Op::Streams`), the final mixer (`HeadMix::Gated`); Gated DeltaNet
/// with the sigmoid gate (`Op::GatedNorm` `sigmoid`); the sparse attention (`Op::IdxMean`, `Op::IdxPick` of `IdxKeys::Pools` unweighted, `Op::Attn` `picked`); the experts
/// (`Op::Moe`, block k the k-th layer's); the n-gram embedding before its layer (`Op::NgramRows`, its product, `Op::NgramAdd`). The matrices are the checkpoint's by
/// name (the table of n-grams held as saved, on the GPU or on the host as its kind says, the embedding too: `tables::held`); the small tensors as saved (A_log fp32, as the delta rule reads it: `dynamic::qwen4x`). `max_pos`: the positions
/// each sequence's states hold (the indexer's keys and pools, the sparse attention's keys and values: a row a position).
pub fn qwen4x(d: &Described, eos: Vec<i64>, max_pos: usize) -> Result<ModelDesc> {
    super::split::runs(d)?;
    use crate::runtime::kinds::{Act, Collapse, IndexForm, Ngram, NormWeight, Residual, RopeScaling};
    let m = &d.desc;
    // (the family by its names: the preview's, Qwen3.8-Flash-Next, or the release's, Qwen4: `names::QWEN4X`, `names::QWEN4`)
    let what = if d.convention == crate::runtime::names::QWEN4.name { d.convention } else { "Qwen3.8-Flash-Next" };
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{what}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let rows_of = |roles: &[(String, Source)], r: &str| -> Result<Vec<String>> {
        match role(roles, r) {
            Some(Source::Rows(v)) => Ok(v.clone()),
            Some(Source::Tensor(n)) => Ok(vec![n.clone()]),
            other => err(format!("{what}: the role {r} is {other:?}, where tensors stacked by rows are")),
        }
    };
    let shape = |n: &str| d.shapes.get(n).cloned();
    let (d_, eps) = (m.hidden, m.final_norm.eps);
    let pn = |n: &crate::runtime::kinds::Norm, at: &str| -> Result<()> {
        if n.weight != NormWeight::PlusOne || n.eps != eps {
            return err(format!("{what}: {at}'s norm is {n:?}, where the kernels take a (1 + w) RMS norm, eps {eps}"));
        }
        Ok(())
    };
    pn(&m.final_norm, "the final mixer")?;
    let hc = m.embed.streams;
    if !(1..=4).contains(&hc)
        || m.embed.scale != 1.0
        || m.embed.norm.is_some()
        || m.head.collapse != Collapse::GatedMix
        || m.head.softcap.is_some()
        || m.head.scale != 1.0
    {
        return err(format!("{what}: an embedding of {:?} and a head of {:?}: the kernels take 1 to 4 gated streams and their mixer", m.embed, m.head));
    }
    let (mut mats, mut small, mut states, mut ropes, mut rings) =
        (Vec::new(), Vec::<String>::new(), Vec::<usize>::new(), Vec::<Rope>::new(), Vec::<Ring>::new());
    let mut ops: Vec<Vec<Op>> = Vec::new();
    let mut layer: Vec<Op> = Vec::new();
    let (mut mix_w, mut attn_w, mut rank_w, mut ple_w, mut n_moe) = (0, 0, 0, 0, 0);
    let (mut cd_w, mut vd_w, mut nv_w, mut ix_w, mut ixd_w) = (0, 0, 0, 0, 0);
    let name = |small: &mut Vec<String>, n: String| -> usize {
        small.push(n);
        small.len() - 1
    };
    let mat = |mats: &mut Vec<crate::weights::Item>, members: Vec<String>| -> Result<usize> {
        mats.push(item(members, &shape)?);
        Ok(mats.len() - 1)
    };
    let state = |states: &mut Vec<usize>, bytes: usize| -> usize {
        states.push(bytes);
        states.len() - 1
    };
    // (the gated residuals' ops around a block of `roles`: the norm per stream, the bottleneck, the inject product)
    let gated =
        |mats: &mut Vec<crate::weights::Item>, small: &mut Vec<String>, roles: &[(String, Source)], b: &crate::runtime::kinds::Block| -> Result<(Op, usize)> {
            let Residual::GatedStreams(g) = b.residual else {
                return err(format!("{what}: a block of residual {:?}, where every block's is the gated residuals", b.residual));
            };
            if g.streams != hc {
                return err(format!("{what}: gated residuals over {} streams, where the embedding makes {hc}", g.streams));
            }
            pn(&b.norm_in, "a gated residual")?;
            let norm = name(small, one(roles, "norm_in")?);
            let (down, up, inject) =
                (mat(mats, vec![one(roles, "mix_down")?])?, mat(mats, vec![one(roles, "mix_up")?])?, mat(mats, vec![one(roles, "inject")?])?);
            Ok((Op::StreamsPre { mix: StreamsMix::Gated { down, up, inject }, norm, round: crate::runtime::kinds::Rounding::Twice }, g.lowrank))
        };
    let post = Op::StreamsPost { round: crate::runtime::kinds::Rounding::Twice, gated: true };
    // (each n-gram block's table and where its kind holds it: `tables::held`)
    let mut tables = Vec::new();
    for (b, roles) in m.blocks.iter().zip(&d.blocks) {
        match &b.body {
            Body::Ngram(n) => {
                let Ngram { order, heads, dim, conv, dilation, streams, eos: end, .. } = *n;
                if n.form == crate::runtime::kinds::NgramForm::EngramNormed {
                    return err(format!("{what}: {}", Ngram::NORMED_ELSEWHERE));
                }
                if (order, conv, dilation, streams, hc) != (3, 4, 3, 4, 4)
                    || n.form != crate::runtime::kinds::NgramForm::Segmented
                    || n.norm.weight != NormWeight::PlusOne
                    || dim % (2 * heads) != 0
                    || b.residual != Residual::Add
                {
                    return err(format!(
                        "{what}: an n-gram embedding of {n:?}: the kernels take bigrams and trigrams, a convolution of 4 taps 3 apart, four streams"
                    ));
                }
                pn(&b.norm_in, "the n-gram embedding's query")?;
                let table = mat(&mut mats, rows_of(roles, "ngram")?)?;
                tables.push((table, n.table));
                let hash =
                    [name(&mut small, one(roles, "ngram_mult")?), name(&mut small, one(roles, "ngram_sizes")?), name(&mut small, one(roles, "ngram_offsets")?)];
                let kv = mat(&mut mats, vec![one(roles, "key")?, one(roles, "value")?])?;
                let norms = [name(&mut small, one(roles, "norm_in")?), name(&mut small, one(roles, "norm_key")?), name(&mut small, one(roles, "norm_conv")?)];
                let taps = name(&mut small, one(roles, "conv")?);
                let (hist, cv) = (state(&mut states, 8), state(&mut states, 9 * 4 * d_ * 2));
                let conv = super::ngram::NgramConv { norm: norms[2], taps, state: cv, taps_n: conv, dilation };
                layer.extend([
                    Op::NgramRows(super::ngram::NgramRows {
                        table,
                        hash,
                        hist,
                        per: heads,
                        row: dim / (2 * heads),
                        eos: end,
                        order,
                        map: None,
                        segments: true,
                        norm: None,
                        mean: None,
                    }),
                    Op::Linear { w: kv, x: Slot::In, y: Slot::Gu, name: "n-gram embedding: key and value product" },
                    Op::NgramAdd(super::ngram::NgramAdd { q: norms[0], k: norms[1], conv: Some(conv), plus_one: true, eps: n.norm.eps, normed: None }),
                ]);
                ple_w = ple_w.max(dim);
            }
            Body::Mixer(mx) => {
                let (pre, rank) = gated(&mut mats, &mut small, roles, b)?;
                rank_w = rank_w.max(rank);
                layer.push(pre);
                match mx {
                    Mixer::Linear(l) => {
                        if l.gate_act != Act::Sigmoid || l.k_dim != 128 || l.v_dim != 128 || l.conv != 4 || l.norm_eps != eps {
                            return err(format!("{what}: a linear attention of {l:?}: the kernels take heads of 128, a convolution of 4 and the sigmoid gate"));
                        }
                        delta_heads(l.k_heads, l.v_heads)?;
                        let (nv, cd) = (l.v_heads, 2 * l.k_heads * 128 + l.v_heads * 128);
                        let row = cd + nv * 128;
                        let qkvz = mat(&mut mats, vec![one(roles, "qkv")?, one(roles, "gate")?])?;
                        let ba = mat(&mut mats, vec![one(roles, "beta")?, one(roles, "decay")?])?;
                        let o = mat(&mut mats, vec![one(roles, "o")?])?;
                        let [conv, a_log, dt_bias, gn] = ["conv", "a_log", "dt_bias", "norm"].map(|r| one(roles, r).map(|t| name(&mut small, t)));
                        let (cs, ss) = (state(&mut states, 3 * cd * 2), state(&mut states, nv * 128 * 128 * 4));
                        layer.extend([
                            Op::Linear { w: qkvz, x: Slot::H, y: Slot::Mix, name: "linear attention: qkvz product" },
                            Op::Linear { w: ba, x: Slot::H, y: Slot::Ba, name: "linear attention: ba product" },
                            Op::GdnConv { w: conv?, state: cs, cd, row },
                            Op::GdnDelta { a_log: a_log?, dt_bias: dt_bias?, state: ss, cd, nk: l.k_heads, nv },
                            Op::GatedNorm { w: gn?, row, nv, z_off: cd, sigmoid: true },
                            Op::Linear { w: o, x: Slot::Core, y: Slot::O, name: "linear attention: out product" },
                        ]);
                        (mix_w, cd_w, vd_w, nv_w) = (mix_w.max(row), cd_w.max(cd), vd_w.max(nv * 128), nv_w.max(nv));
                    }
                    Mixer::Attention(a) => {
                        let ix = a.indexer.as_ref().ok_or_else(|| Error(format!("{what}: an attention with no indexer")))?;
                        let IndexForm::Mean { norm: inorm } = ix.form else {
                            return err(format!("{what}: an indexer of {:?}, where the model's pools are mean-pooled", ix.form));
                        };
                        pn(&inorm, "the indexer")?;
                        let r = a.rope.as_ref().ok_or_else(|| Error(format!("{what}: an attention with no rotary")))?;
                        let (idim, iblock) = (ix.head_dim, ix.block);
                        if r.scaling != RopeScaling::None
                            || r.freq_dim != r.dim
                            || crate::kern::qwen4x::index_fits(idim, iblock).is_err()
                            || r.dim > idim
                            || ix.top_k % iblock != 0
                        {
                            return err(format!(
                                "{what}: a rotary of {r:?} and an indexer of {ix:?}: the kernels take the plain rotary within the index heads, of a multiple of 32 up to 1,024"
                            ));
                        }
                        let rt = Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled: None, learned: None };
                        let table = match ropes.iter().position(|x| (x.theta, x.dim, x.pairs) == (rt.theta, rt.dim, rt.pairs)) {
                            Some(i) => i,
                            None => {
                                ropes.push(rt);
                                ropes.len() - 1
                            }
                        };
                        let qk = (name(&mut small, one(roles, "q_norm")?), name(&mut small, one(roles, "k_norm")?));
                        // (its keys and values, the indexer's raw keys and its pools' keys: rings of the executor's pages, as every attention kind's; the pools an entry of `iblock` tokens a row)
                        let ring = rings.len();
                        rings.extend([Ring::kv(a.head_dim, a.kv_heads, 0), Ring::keys(idim, 1, 0), Ring::entries(idim, iblock)]);
                        let att = AttnOp::picked(a, Slot::Mix, ring, Some(table), Some(qk))?;
                        let stride = att.stride;
                        let qkv = mat(&mut mats, vec![one(roles, "q")?, one(roles, "k")?, one(roles, "v")?])?;
                        if mats[qkv].rows != stride {
                            return err(format!("{what}: a q, k and v product of {} rows, where its attention reads {stride}", mats[qkv].rows));
                        }
                        let index = mat(&mut mats, vec![one(roles, "index_qk")?])?;
                        let o = mat(&mut mats, vec![one(roles, "o")?])?;
                        let (iqn, ikn) = (name(&mut small, one(roles, "index_q_norm")?), name(&mut small, one(roles, "index_k_norm")?));
                        let (keys, pools) = (ring + 1, ring + 2);
                        let pick = super::IdxPick {
                            heads: ix.heads,
                            ratio: ix.block,
                            top_k: ix.top_k / ix.block,
                            expand: true,
                            tail: true,
                            wscale: 1.0,
                            score: super::IdxScore::F32 { dim: idim, scale: (idim as f32).powf(-0.5) },
                            keys: super::IdxKeys::Pools(pools),
                            weighted: false,
                            cand: None,
                            own: false,
                        };
                        layer.extend([
                            Op::Linear { w: qkv, x: Slot::H, y: Slot::Mix, name: "attention: qkv product" },
                            Op::Linear { w: index, x: Slot::H, y: Slot::Qr, name: "indexer: product" },
                            Op::IdxMean { heads: ix.heads, dim: idim, block: iblock, q_norm: iqn, k_norm: ikn, rope: table, keys, pools },
                            Op::IdxPick(pick),
                            Op::Attn(att),
                            Op::Linear { w: o, x: Slot::Att, y: Slot::O, name: "attention: o product" },
                        ]);
                        (mix_w, attn_w, ix_w, ixd_w) = (mix_w.max(stride), attn_w.max(a.heads * a.head_dim), ix_w.max(ix.heads), ixd_w.max(idim));
                    }
                    mx => return err(format!("{what}: a mixer of {mx:?}")),
                }
                layer.push(post.clone());
            }
            Body::Ffn(Ffn::Moe(_)) => {
                let (pre, rank) = gated(&mut mats, &mut small, roles, b)?;
                rank_w = rank_w.max(rank);
                layer.extend([pre, Op::Moe(MoeOp::of(n_moe)), post.clone()]);
                n_moe += 1;
                ops.push(std::mem::take(&mut layer));
            }
            f => return err(format!("{what}: a block of {f:?}")),
        }
    }
    if !layer.is_empty() || ops.is_empty() {
        return err(format!("{what}: a layer that does not end with its experts"));
    }
    let final_norm = name(&mut small, d.final_norm.clone());
    let xm = |r: &str| d.extra.iter().find(|(n, _)| n == r).and_then(|(_, s)| if let Source::Tensor(t) = s { Some(t.clone()) } else { None });
    let (down, up) = (
        xm("out_mix_down").ok_or_else(|| Error(format!("{what}: no final mixer")))?,
        xm("out_mix_up").ok_or_else(|| Error(format!("{what}: no final mixer")))?,
    );
    let (down, up) = (mat(&mut mats, vec![down])?, mat(&mut mats, vec![up])?);
    if let Some(last) = ops.last_mut() {
        last.push(Op::StreamsHead { mix: HeadMix::Gated { down, up }, norm: final_norm, round: crate::runtime::kinds::Rounding::Twice });
    }
    let embed = mat(&mut mats, vec![d.embed.clone()])?;
    let lm = match &d.head {
        Some(h) => mat(&mut mats, vec![h.clone()])?,
        None => embed,
    };
    let w = hc * d_;
    let mut widths = [0usize; SLOTS];
    for (s, x) in [
        (Slot::X, d_),
        (Slot::H, d_),
        (Slot::S, w),
        (Slot::Hq, w),
        (Slot::Mid, rank_w),
        (Slot::Cp, w),
        (Slot::Kv, hc),
        (Slot::O, d_),
        (Slot::Mix, mix_w),
        (Slot::Ba, 2 * nv_w),
        (Slot::Xc, cd_w),
        (Slot::Core, vd_w),
        (Slot::Qo, attn_w),
        (Slot::Att, attn_w),
        (Slot::Qr, (ix_w + 1) * ixd_w),
        (Slot::Iq, ix_w * ixd_w),
        (Slot::In, ple_w),
        (Slot::Gu, if ple_w > 0 { 5 * d_ } else { 0 }),
        (Slot::D, if ple_w > 0 { w } else { 0 }),
        (Slot::M, if ple_w > 0 { w } else { 0 }),
    ] {
        widths[s as usize] = x;
    }
    pack_ends(ModelDesc {
        family: what,
        hidden: d_,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes,
        rings,
        first: Op::Streams,
        layers: ops,
        states,
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed,
        lm,
        softcap: 0.0,
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: super::tables::held(m, embed, lm, &tables),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// A model's lowering of its blocks (its family's: `qwen4x`, or `latent_moe` of the whole model): what a draft head's blocks are lowered by.
pub type Blocks = fn(&Described, Vec<i64>, usize) -> Result<ModelDesc>;

/// What a model's lowering gives a draft head's blocks back as (`draft_head`): the executor's description, and where the loader is told of the head's own
/// tensors: by name in the description's lists (`ModelDesc` itself: `mats`, `small`), or in a plan of the compressed attention's lowering (`lower_comp::Lowered`).
pub trait Lowered {
    fn desc(&mut self) -> &mut ModelDesc;
    /// The head's own matrix `name` of `rows` x `cols` (held as the checkpoint has it, bf16 and not packed, where `dense`: a table looked up by row, or a
    /// product's matrix of columns no product route of the packed layouts takes, which `Mat::Dense`'s small product multiplies): its index, and whether it
    /// is in the FP8 matrices' list (`Op::F8Lin`'s) rather than the matrices'.
    fn own_mat(&mut self, name: &str, rows: usize, cols: usize, dense: bool, shape: Shape) -> Result<(usize, bool)>;
    /// The head's own small tensor `name`: its index.
    fn own_small(&mut self, name: &str) -> usize;
    /// The model's embedding and LM head, which the head reads as the model's: not loaded with it.
    fn share_ends(&mut self) {}
}

impl Lowered for ModelDesc {
    fn desc(&mut self) -> &mut ModelDesc {
        self
    }

    fn own_mat(&mut self, name: &str, rows: usize, cols: usize, dense: bool, shape: Shape) -> Result<(usize, bool)> {
        if dense {
            return err(format!("{name}: a matrix held as it is among a description's matrices by name, which the executor packs"));
        }
        self.mats.push(item(vec![name.to_string()], shape)?);
        let it = &self.mats[self.mats.len() - 1];
        if (it.rows, it.cols) != (rows, cols) {
            return err(format!("{name} of {}x{}, where the head reads {rows}x{cols}", it.rows, it.cols));
        }
        Ok((self.mats.len() - 1, false))
    }

    fn own_small(&mut self, name: &str) -> usize {
        self.small.push(name.to_string());
        self.small.len() - 1
    }
}

/// The description's first draft head (`kinds::MtpHead`) as a draft part on the shared operations, for every family that has one: its blocks lowered as the
/// model's layers are (`blocks`, the model's lowering, on a model of the head's blocks and final norm), after `Op::MtpIn`, the head's input from the model's
/// state its row continues (Hid) and the next token's embedding (the model's X), by the head's form (`MtpFront`):
/// - `MtpInput::Streams` (Qwen3.8-Flash-Next's): the head's streams from the model's last streams, its own final mixer (the model's collapse with the head's
///   roles, `HeadMix::Gated`) into the model's LM head; its norms (1 + w).
/// - `MtpInput::Joined` (DeepSeek-V3's, GLM-5.3's; the Qwen3.5 layout's; Nemotron-H's): its residual from eh_proj of the two normed rows joined; the first
///   block's norm then reads it as the model's first layer's reads the embedding; its final norm's output the LM head's input and the next draft's state;
///   its norms as its family's: a plain weight, rounded as transformers' bf16 RMSNorm (`Rounding::Twice`) or once, or 1 + w.
/// - DSpark's (`kinds::DSpark`, every DeepSeek release's drafter): a block of tokens in one pass (`block_head`).
///
/// The model's embedding and LM head are named (the executor shares the model's, never loading them twice: `DraftSpec`); its rings are its own, from 0 (the
/// executor puts them after the model's).
pub fn draft_head<L: Lowered>(d: &Described, eos: Vec<i64>, max_pos: usize, blocks: impl Fn(&Described, Vec<i64>, usize) -> Result<L>) -> Result<L> {
    use super::MtpFront;
    use crate::runtime::kinds::{MtpInput, NormKind, NormWeight, Rounding};
    let what = "a draft head";
    let (Some(h), Some((_, own))) = (d.desc.mtp.first(), d.mtp.first()) else {
        return err(format!("{what}: the description names no draft head"));
    };
    if h.dspark.is_some() {
        return block_head(d, eos, max_pos, blocks);
    }
    let eps = d.desc.final_norm.eps;
    // (the front's norms, both of one form: a head of streams' (1 + w); a joined head's by the weight and rounding its family's norms have)
    let form = (h.norm_embed.weight, h.norm_embed.rounding);
    let front_norm = match (h.input, form) {
        (MtpInput::Streams, (NormWeight::PlusOne, _)) | (MtpInput::Joined, (NormWeight::PlusOne, Rounding::F32)) => Some(NormW::PlusOne),
        (MtpInput::Joined, (NormWeight::Plain, Rounding::F32)) => Some(NormW::Plain),
        (MtpInput::Joined, (NormWeight::Plain, Rounding::Twice)) => Some(NormW::Rounded),
        _ => None,
    };
    for (n, at) in [(&h.norm_embed, "its embedding's norm"), (&h.norm_hidden, "its state's norm")] {
        if front_norm.is_none() || n.kind != NormKind::Rms || (n.weight, n.rounding) != form || n.eps != eps {
            return err(format!("{what}: {at} is {n:?}, where the kernels take two RMS norms of one form, of a plain weight or of 1 + w, eps {eps}"));
        }
    }
    let one = |r: &str| -> Result<String> {
        match role(own, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{what}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    // (the head as a model of its blocks and its final norm; a head of streams' final mixer the model's collapse with its own roles)
    let mut hd = d.head_alone().ok_or_else(|| Error(format!("{what}: its final norm is not one tensor")))?;
    if h.input == MtpInput::Streams {
        hd.extra = vec![("out_mix_down".into(), Source::Tensor(one("out_mix_down")?)), ("out_mix_up".into(), Source::Tensor(one("out_mix_up")?))];
    }
    let mut l = blocks(&hd, eos, max_pos).map_err(|e| e.context(what))?;
    let shape = |n: &str| d.shapes.get(n).cloned();
    let (ne, nh) = (l.own_small(&one("norm_embed")?), l.own_small(&one("norm_hidden")?));
    let hidden = l.desc().hidden;
    let fronts: Vec<(&str, usize)> = match h.input {
        MtpInput::Streams => vec![("fc_embedding", hidden), ("fc_hidden", hidden)],
        MtpInput::Joined => vec![("eh_proj", 2 * hidden)],
    };
    let mut k = Vec::new();
    for &(r, cols) in &fronts {
        match l.own_mat(&one(r)?, hidden, cols, false, &shape).map_err(|e| e.context(what))? {
            (i, false) => k.push(i),
            (_, true) => return err(format!("{what}: its front's {r} held FP8, where the front's products are the matrices'")),
        }
    }
    let m = l.desc();
    let front = match h.input {
        MtpInput::Streams => {
            m.widths[Slot::Hid as usize] = m.width(Slot::S);
            MtpFront::Streams { embed: k[0], hidden: k[1] }
        }
        MtpInput::Joined => {
            // (the head's input is its residual, as the embedding is the model's: the lowered first operation, the first block's norm of it, runs after it)
            let first = std::mem::replace(&mut m.first, Op::Nop);
            if !matches!(first, Op::Nop) {
                m.layers.first_mut().ok_or_else(|| Error(format!("{what}: no blocks")))?.insert(0, first);
            }
            (m.widths[Slot::Hid as usize], m.widths[Slot::In as usize]) = (m.hidden, 2 * m.hidden);
            MtpFront::Joined { eh: k[0], norm: front_norm.unwrap_or(NormW::Rounded) }
        }
    };
    m.first = Op::MtpIn { norm_embed: ne, norm_hidden: nh, front };
    Ok(l)
}

/// DSpark's draft head (`kinds::DSpark`; vLLM models/deepseek_v4/nvidia/dspark.py, SGLang models/deepseek_v4_dspark.py): its blocks the model's decoder layers
/// of the window alone, lowered as the model's are (`blocks`) on a model of them with the head's final norm and its collapse's own roles (a hyper-head's
/// `out_hc_*`); its front `MtpFront::Block` (the block's tokens' embeddings as its streams, the Markov head's two matrices after the LM head); its context
/// (`ModelDesc::context`): the model's taps of a row (Hid, the target layers' rows side by side: `head::tap`) to FP8 where the release's products quantize their input,
/// `main_proj`, `main_norm` (the head's `norm_hidden` kind), to FP8, then each layer's own key product and key operation (normed, rotated, into its window) of
/// that main_x. A layer's attention reads its window to the block's last row (`Dyn::ahead`).
fn block_head<L: Lowered>(d: &Described, eos: Vec<i64>, max_pos: usize, blocks: impl Fn(&Described, Vec<i64>, usize) -> Result<L>) -> Result<L> {
    use super::MtpFront;
    use crate::runtime::kinds::{NormKind, NormWeight};
    let what = "a DSpark draft head";
    let (Some(h), Some((roles, own))) = (d.desc.mtp.first(), d.mtp.first()) else {
        return err(format!("{what}: the description names no draft head"));
    };
    let ds = h.dspark.as_ref().ok_or_else(|| Error(format!("{what}: no DSpark form")))?;
    // (ERNIE's: the model runs without it, and drafting with it is refused here, by name)
    if d.desc.head.correction {
        return err(format!("{what}: {}", crate::runtime::kinds::DSpark::CORRECTED_NOT_RUN));
    }
    if ds.block < 2 || ds.block > super::VERIFY_ROWS || ds.targets.is_empty() || ds.markov_rank == 0 {
        return err(format!(
            "{what}: a block of {} tokens over {} target layers, a Markov rank of {}: blocks of 2 to {} and some of each",
            ds.block,
            ds.targets.len(),
            ds.markov_rank,
            super::VERIFY_ROWS
        ));
    }
    let n = &h.norm_hidden;
    if n.kind != NormKind::Rms || n.weight != NormWeight::Plain {
        return err(format!("{what}: main_x's norm is {n:?}, where the kernels take an RMS norm of a plain weight"));
    }
    let one = |r: &str| -> Result<String> {
        match role(own, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("{what}: the role {r} is {other:?}, where one tensor is")),
        }
    };
    // (the head as a model of its blocks, its final norm, and its collapse's own roles where the model's collapse has some)
    let mut hd = d.clone();
    hd.desc.blocks = h.blocks.clone();
    hd.desc.final_norm = h.final_norm;
    hd.desc.mtp = Vec::new();
    hd.blocks = roles.clone();
    hd.final_norm = one("final_norm")?;
    hd.extra = own.iter().filter(|(r, _)| r.starts_with("out_hc_")).cloned().collect();
    hd.mtp = Vec::new();
    let mut l = blocks(&hd, eos, max_pos).map_err(|e| e.context(what))?;
    l.share_ends();
    let shape = |n: &str| d.shapes.get(n).cloned();
    let (hidden, vocab, taps) = (d.desc.hidden, d.desc.vocab, ds.targets.len());
    let main = l.own_mat(&one("main_proj")?, hidden, taps * hidden, false, &shape).map_err(|e| e.context(what))?;
    let main_norm = l.own_small(&one("main_norm")?);
    // (the Markov head's matrices held as they are: the first a table looked up by row, the second multiplied by `Mat::Dense`'s small product, its columns
    // (the rank) no product route of the packed layouts)
    let (me, mh) = (
        l.own_mat(&one("markov_embed")?, vocab, ds.markov_rank, true, &shape).map_err(|e| e.context(what))?,
        l.own_mat(&one("markov_head")?, vocab, ds.markov_rank, true, &shape).map_err(|e| e.context(what))?,
    );
    if me.1 || mh.1 {
        return err(format!("{what}: its Markov head's matrices held FP8, where its products are the matrices'"));
    }
    let m = l.desc();
    let lin = |(w, f8): (usize, bool), x: Slot, y: Slot, name: &'static str| if f8 { Op::F8Lin { w, x, y, name } } else { Op::Linear { w, x, y, name } };
    // (the products' inputs to E4M3 in the release's blocks, as the head's blocks' are: `lower_comp::lower`)
    let fb = d.fp8_block.unwrap_or(128);
    let mut context = vec![
        Op::Fp8 { x: Slot::Hid, y: Slot::In, block: fb },
        lin(main, Slot::In, Slot::X, "draft head: main projection"),
        Op::RmsNorm { x: Slot::X, w: main_norm, y: Slot::H, weight: NormW::Plain, eps: n.eps },
        Op::Fp8 { x: Slot::H, y: Slot::Hq, block: fb },
    ];
    // (each layer: its key product of Hq and its key operation, as the layer's own; its attention over the window alone)
    for (i, ops) in m.layers.iter().enumerate() {
        let key = ops.iter().position(|op| matches!(op, Op::Linear { y: Slot::Kv, .. } | Op::F8Lin { y: Slot::Kv, .. }));
        let kv = ops.iter().position(|op| matches!(op, Op::CompKv { .. }));
        let window_only = ops.iter().all(|op| !matches!(op, Op::CompAttn { cache: Some(_), .. } | Op::Compress { .. } | Op::IdxPick(_)));
        match (key, kv) {
            (Some(a), Some(b)) if a < b && window_only && matches!(ops[a], Op::Linear { x: Slot::Hq, .. } | Op::F8Lin { x: Slot::Hq, .. }) => {
                context.extend([ops[a].clone(), ops[b].clone()]);
            }
            _ => return err(format!("{what}: its layer {i} is not a compressed attention of the window alone whose key product reads Hq")),
        }
    }
    m.context = context;
    m.widths[Slot::Hid as usize] = taps * hidden;
    m.widths[Slot::In as usize] = m.widths[Slot::In as usize].max(taps * hidden);
    // (the lowering's first operation, the streams from the embedding: the block's front makes them of the model's X)
    if !matches!(m.first, Op::Streams) {
        return err(format!("{what}: its blocks begin with {:?}, where they begin with the streams of the embedding", m.first));
    }
    m.first = Op::MtpIn {
        norm_embed: main_norm,
        norm_hidden: main_norm,
        front: MtpFront::Block { block: ds.block, noise: ds.noise, markov: (me.0, mh.0), rank: ds.markov_rank },
    };
    Ok(l)
}

/// Qwen3.5's layout (dense: Qwen3.5, 3.6 and 3.8 of 256-wide heads): pairs of blocks, a Gated DeltaNet or a gated full attention, then the SiLU MLP, the (1 + w)
/// norms, the final norm on the last row. The matrices and small tensors are named in the order the loader holds them (the tests hold the result to the
/// hand-written `dynamic::qwen35::describe`); stage `st` of a model split across GPUs. A layer whose feed-forward is a mixture of experts (the layout's with experts: a softmax router, the gated shared expert)
/// runs `Op::Moe` in the MLP's place, block k the stage's k-th such layer's (`dynamic::experts`), and names no MLP matrices. A layer whose experts are a bank
/// an earlier layer holds (`Moe::experts_from`: Intern-S2-Mobius's) runs that layer's block's router and experts on its own normed input, with its own shared
/// expert (`MoeOp::bank`, the holder's number among the stage's blocks); a stage that holds a reader and not its bank is refused (`Moe::BANK_APART_NOT_RUN`).
pub fn qwen35(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs_with(d, super::split::GATED_DELTA_RUNS)?;
    use super::qwen35::per_layer;
    use crate::qwen35::Kind;
    use crate::runtime::kinds::Moe;
    let m = &d.desc;
    if m.blocks.len() % 2 != 0 {
        return err(format!("Qwen3.5: {} blocks, where each layer is a mixer block and an MLP block", m.blocks.len()));
    }
    let layers = m.blocks.len() / 2;
    let eps = m.blocks.first().map_or(1e-6, |b| b.norm_in.eps);
    let (mut lin, mut att) = (None, None);
    let mut kinds = Vec::with_capacity(layers);
    // (each layer's feed-forward: the SiLU MLP, or a mixture of experts, its block the layer kind's: `dynamic::experts`)
    let mut sparse = Vec::with_capacity(layers);
    // (the layer that holds the bank a layer's experts read, where they read one: an earlier layer's block of experts of its own, of the same kind)
    let mut bank_of = vec![None; layers];
    for l in 0..layers {
        match &m.blocks[2 * l + 1].body {
            Body::Ffn(Ffn::Mlp(_)) => sparse.push(false),
            Body::Ffn(Ffn::Moe(e)) => {
                super::experts::cfg(e, m.hidden, 0).map_err(|x| x.context(format!("Qwen3.5: layer {l}")))?;
                if let Some(j) = e.experts_from {
                    let holds = |b: &crate::runtime::kinds::Block| matches!(&b.body, Body::Ffn(Ffn::Moe(h)) if *h == Moe { experts_from: None, ..e.clone() });
                    if j % 2 != 1 || j / 2 >= l || !m.blocks.get(j).is_some_and(holds) {
                        return err(format!(
                            "Qwen3.5: layer {l}'s experts read block {j}'s, which is no earlier layer's block of experts of its own of the same kind"
                        ));
                    }
                    bank_of[l] = Some(j / 2);
                }
                sparse.push(true)
            }
            b => return err(format!("Qwen3.5: layer {l}'s second block is {b:?}, not an MLP or a mixture of experts")),
        }
        match &m.blocks[2 * l].body {
            Body::Mixer(Mixer::Linear(x)) => {
                lin.get_or_insert(x);
                kinds.push(Kind::Linear);
            }
            Body::Mixer(Mixer::Attention(a)) => {
                att.get_or_insert(a);
                kinds.push(Kind::Full);
            }
            b => return err(format!("Qwen3.5: layer {l}'s first block is {b:?}")),
        }
    }
    let att = att.ok_or_else(|| Error("Qwen3.5: no full-attention layer".into()))?;
    if att.head_dim != 256 || lin.is_some_and(|x| x.k_dim != 128 || x.v_dim != 128 || x.conv != 4) {
        return err(format!(
            "head {}, linear heads and convolution {:?}: this engine runs head 256, linear heads of 128 and a convolution of 4",
            att.head_dim,
            lin.map(|x| (x.k_dim, x.v_dim, x.conv))
        ));
    }
    // (the layout's tables are the plain rotary's: a rope that scales its frequencies is refused, with and without experts, in the words the dense reader's refusal has)
    let rope = att.rope.as_ref().ok_or_else(|| Error("Qwen3.5: attention with no rotary".into()))?;
    if let Some(ty) = rope.not_plain() {
        return err(crate::qwen35::not_run(&format!("rope of type {ty}")));
    }
    // (and its gated norm's gate is the SiLU the executor's kernel computes: the dense reader's refusal of any other, with experts too; a draft head's layers
    // are full attentions alone, and it has neither)
    if let Some(x) = lin {
        delta_heads(x.k_heads, x.v_heads)?;
        if x.gate_act != crate::runtime::kinds::Act::Silu {
            return err(crate::qwen35::not_run(&format!("a linear-attention output gate of type {}", x.gate_act.name())));
        }
    }
    let (lin_k, lin_v) = lin.map_or((0, 0), |x| (x.k_heads, x.v_heads));
    let rotary = 2 * rope.freqs;
    // (the MLP's width, the first dense layer's: 0 where every layer's feed-forward is experts)
    let inter = match sparse.iter().position(|&s| !s) {
        Some(l) => {
            let gate = match role(&d.blocks[2 * l + 1], "gate").ok_or_else(|| Error("Qwen3.5: no MLP gate".into()))? {
                Source::Tensor(n) => n,
                g => return err(format!("Qwen3.5: an MLP gate of {g:?}")),
            };
            d.shapes.get(gate).map(|s| s[0]).ok_or_else(|| Error(format!("Qwen3.5: no shape for {gate}")))?
        }
        None => 0,
    };
    let mut n_moe = 0;
    let (nq, nk, nv) = (att.heads, att.kv_heads, lin_v);
    let (vd, cd) = (nv * 128, 2 * lin_k * 128 + nv * 128);
    let full_w = 2 * nq * 256 + 2 * nk * 256;
    let row = cd + vd;
    let (mut n_mats, mut n_small, mut rings, mut states, mut ops_all) = (0, 0, Vec::new(), Vec::new(), Vec::new());
    let mut first = None;
    // (the tensors, named in the order the operations index them: a layer's matrices, its norms and its mixer's small tensors)
    let shape = |n: &str| d.shapes.get(n).cloned();
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("Qwen3.5: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let (mut mats, mut small) = (Vec::new(), Vec::<String>::new());
    for (l, &kind) in kinds.iter().enumerate() {
        if !(st.layers.0..st.layers.1).contains(&l) {
            ops_all.push(Vec::new());
            continue;
        }
        let (ar, fr) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        let mixer: (&[&[&str]], &[&str]) = match kind {
            Kind::Linear => (&[&["qkv", "gate"], &["beta", "decay"], &["o"]], &["conv", "a_log", "dt_bias", "norm"]),
            Kind::Full => (&[&["q", "k", "v"], &["o"]], &["q_norm", "k_norm"]),
        };
        for m in mixer.0 {
            mats.push(item(m.iter().map(|r| one(ar, r)).collect::<Result<_>>()?, &shape)?);
        }
        if !sparse[l] {
            mats.push(item(vec![one(fr, "gate")?, one(fr, "up")?], &shape)?);
            mats.push(item(vec![one(fr, "down")?], &shape)?);
        }
        small.extend([one(ar, "norm_in")?, one(fr, "norm_in")?]);
        for r in mixer.1 {
            small.push(one(ar, r)?);
        }
        let (b, s0) = (n_mats, n_small);
        let (mm, nn) = per_layer(kind);
        // (a layer of experts has no MLP's two matrices: its block holds its own)
        (n_mats, n_small) = (n_mats + mm - if sparse[l] { 2 } else { 0 }, n_small + nn);
        let mut ops = Vec::new();
        if l == 0 {
            first = Some(Op::RmsNorm { x: Slot::X, w: s0, y: Slot::H, weight: NormW::PlusOne, eps });
        } else {
            ops.push(Op::NormAdd { y: Slot::D, w: s0, plus1: true });
        }
        let mlp = match kind {
            Kind::Linear => {
                let (conv, ssm) = (states.len(), states.len() + 1);
                states.push(3 * cd * 2);
                states.push(nv * 128 * 128 * 4);
                ops.extend([
                    Op::Linear { w: b, x: Slot::H, y: Slot::Mix, name: "linear attention: qkvz product" },
                    Op::Linear { w: b + 1, x: Slot::H, y: Slot::Ba, name: "linear attention: ba product" },
                    Op::GdnConv { w: s0 + 2, state: conv, cd, row },
                    Op::GdnDelta { a_log: s0 + 3, dt_bias: s0 + 4, state: ssm, cd, nk: lin_k, nv },
                    Op::GatedNorm { w: s0 + 5, row, nv, z_off: cd, sigmoid: false },
                    Op::Linear { w: b + 2, x: Slot::Core, y: Slot::O, name: "linear attention: out product" },
                ]);
                b + 3
            }
            Kind::Full => {
                let ring = rings.len();
                rings.push(Ring::kv(256, nk, 0));
                let a = AttnOp::of(att, Slot::Mix, ring, Some(0), Some((s0 + 2, s0 + 3)))?;
                if a.stride != full_w {
                    return err(format!("Qwen3.5: an attention product of {full_w} where its attention reads {}", a.stride));
                }
                ops.extend([
                    Op::Linear { w: b, x: Slot::H, y: Slot::Mix, name: "attention: qkv product" },
                    Op::Attn(a),
                    Op::Linear { w: b + 1, x: Slot::Att, y: Slot::O, name: "attention: o product" },
                ]);
                b + 2
            }
        };
        ops.push(Op::NormAdd { y: Slot::O, w: s0 + 1, plus1: true });
        if sparse[l] {
            // (a bank's reader: the router and experts of the block of the layer that holds the bank, by its number among the stage's blocks)
            let bank = match bank_of[l] {
                Some(h) if h < st.layers.0 => {
                    return err(format!("Qwen3.5: layer {l} reads the bank of experts layer {h} holds, in another stage: {}", Moe::BANK_APART_NOT_RUN))
                }
                Some(h) => Some(sparse[st.layers.0..h].iter().filter(|&&s| s).count()),
                None => None,
            };
            // (the router and the experts read the normed H; their sum, the gated shared expert's with it, is the layer's update)
            ops.push(Op::Moe(MoeOp { y: Slot::D, bank, ..MoeOp::of(n_moe) }));
            n_moe += 1;
        } else {
            ops.extend([Op::GateUpSilu { w: mlp, inter }, Op::Linear { w: mlp + 1, x: Slot::M, y: Slot::D, name: "MLP: down product" }]);
        }
        ops_all.push(ops);
    }
    let e = n_mats;
    let lm = if d.head.is_none() { e } else { e + 1 };
    small.push(d.final_norm.clone());
    // (a vocabulary whose rows the library does not pack, MiniCPM-V 4.7's 248,094 and MiniCPM-OCR's 248,100: the two are padded and the entries past the
    // vocabulary masked, `pack_ends`, with experts as without)
    mats.push(item(vec![d.embed.clone()], &shape)?);
    if let Some(h) = &d.head {
        mats.push(item(vec![h.clone()], &shape)?);
    }
    let q_w = nq * 256;
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, m.hidden),
        (Slot::H, m.hidden),
        (Slot::Mix, row.max(full_w)),
        (Slot::Ba, 2 * nv),
        (Slot::Xc, cd),
        (Slot::Core, vd),
        (Slot::Qo, q_w),
        (Slot::Att, q_w),
        (Slot::O, m.hidden),
        (Slot::Gu, 2 * inter),
        (Slot::M, inter),
        (Slot::D, m.hidden),
        (Slot::Hlast, m.hidden),
    ] {
        widths[s as usize] = w;
    }
    pack_ends(ModelDesc {
        family: "Qwen3.5",
        hidden: m.hidden,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes: vec![Rope { theta: rope.theta, dim: rotary, pairs: rotary / 2, trig64: false, scaled: None, learned: None }],
        rings,
        first: first.unwrap_or(Op::RmsNorm { x: Slot::X, w: 0, y: Slot::H, weight: NormW::PlusOne, eps }),
        layers: ops_all,
        states,
        final_norm: Some((n_small, Slot::D, true)),
        decoded: true,
        few_rows_as_before: false,
        embed: e,
        lm,
        softcap: 0.0,
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// Nemotron-H (Nemotron 3 Super, Nemotron 3.5 Lightning): a block a layer, Mamba-2, attention without a positional encoding, or a mixture of experts (its block of
/// experts is the Moe kind's, `experts::block`); every layer x + mixer(norm(x)), the final norm on the last row; stage `st` of a model split across GPUs. Every matrix and small
/// tensor the operations use is named from the description's roles, in the order they index them (`dynamic::nemotron::describe`'s), sized by the kinds'
/// widths: a layer's norm, then a Mamba-2 layer's convolution's weight and bias, A_log, D, dt_bias and gated norm; the final norm. Matrices: a Mamba-2 layer's
/// in and out products, an attention layer's q, k and v as one and o; the embedding, then the head where it is not the embedding. A layer's experts are its
/// block's, read apart.
pub fn nemotron(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs(d)?;
    use super::nemotron::per_layer;
    use crate::kern::{MAMBA2_HEAD, MAMBA2_STATE};
    use crate::nemotron::NhKind;
    let m = &d.desc;
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("Nemotron-H: the role {r} is {x:?}, where one tensor is")),
    };
    let it = |members: Vec<String>, rows: usize, cols: usize| Item { members, rows, cols };
    let (mut mats, mut small) = (Vec::new(), Vec::new());
    let eps = m.blocks.first().map_or(1e-5, |b| b.norm_in.eps);
    let (mut mamba, mut att) = (None, None);
    let mut kinds = Vec::with_capacity(m.blocks.len());
    for (l, b) in m.blocks.iter().enumerate() {
        kinds.push(match &b.body {
            Body::Mixer(Mixer::Mamba2(x)) => {
                mamba.get_or_insert(x);
                NhKind::Mamba
            }
            Body::Mixer(Mixer::Attention(a)) => {
                att.get_or_insert(a);
                NhKind::Attention
            }
            Body::Ffn(Ffn::Moe(_)) => NhKind::Moe,
            other => return err(format!("Nemotron-H: layer {l} is {other:?}")),
        });
    }
    // (a draft head's layers are attentions and mixtures of experts alone: no Mamba-2 layer among them)
    if mamba.is_none() && att.is_none() {
        return err("Nemotron-H: no Mamba-2 layer and no attention");
    }
    let (nq, nk, hd) = att.map_or((0, 0, 128), |a| (a.heads, a.kv_heads, a.head_dim));
    if hd != 128 || mamba.is_some_and(|mb| mb.head_dim != MAMBA2_HEAD || mb.state != MAMBA2_STATE || mb.conv != 4) {
        return err(format!(
            "Mamba-2 heads of {:?} channels with a state and a convolution, attention heads of {hd}: this engine runs heads of {MAMBA2_HEAD}, a state of {MAMBA2_STATE}, a convolution of 4 and attention heads of 128",
            mamba.map(|mb| (mb.head_dim, mb.state, mb.conv))
        ));
    }
    let (heads, groups) = mamba.map_or((0, 0), |mb| (mb.heads, mb.groups));
    let hid = m.hidden;
    let di = heads * MAMBA2_HEAD;
    let cd = di + 2 * groups * MAMBA2_STATE;
    let row = di + cd + heads;
    let qkv_w = (nq + 2 * nk) * hd;
    let (mut n_mats, mut n_small, mut n_moe, mut rings, mut states, mut layers) = (0, 0, 0, Vec::new(), Vec::new(), Vec::new());
    let mut first = None;
    for (l, &kind) in kinds.iter().enumerate() {
        if !(st.layers.0..st.layers.1).contains(&l) {
            layers.push(Vec::new());
            continue;
        }
        let (b, s0) = (n_mats, n_small);
        let (mm, nn) = per_layer(kind);
        (n_mats, n_small) = (n_mats + mm, n_small + nn);
        let mut ops = Vec::new();
        if l == 0 {
            first = Some(Op::RmsNorm { x: Slot::X, w: s0, y: Slot::H, weight: NormW::Plain, eps });
        } else {
            ops.push(Op::NormAdd { y: Slot::O, w: s0, plus1: false });
        }
        let r = &d.blocks[l];
        small.push(one(r, "norm_in")?);
        match kind {
            NhKind::Mamba => {
                mats.extend([it(vec![one(r, "in")?], row, hid), it(vec![one(r, "o")?], hid, di)]);
                for x in ["conv", "conv_bias", "a_log", "d", "dt_bias", "norm"] {
                    small.push(one(r, x)?);
                }
                let (conv, ssm) = (states.len(), states.len() + 1);
                states.push(3 * cd * 2);
                states.push(heads * MAMBA2_HEAD * MAMBA2_STATE * 4);
                ops.extend([
                    Op::Linear { w: b, x: Slot::H, y: Slot::Mix, name: "Mamba-2: in product" },
                    Op::MambaConv { w: s0 + 1, bias: s0 + 2, state: conv, cd, row, x_off: di },
                    Op::MambaScan { dt_bias: s0 + 5, a_log: s0 + 3, d: s0 + 4, state: ssm, cd, row, dt_off: di + cd, nh: heads, ng: groups },
                    Op::MambaNorm { w: s0 + 6, row, di, ng: groups },
                    Op::Linear { w: b + 1, x: Slot::Core, y: Slot::O, name: "Mamba-2: out product" },
                ]);
            }
            NhKind::Attention => {
                mats.extend([it(["q", "k", "v"].iter().map(|x| one(r, x)).collect::<Result<_>>()?, qkv_w, hid), it(vec![one(r, "o")?], hid, nq * hd)]);
                let ring = rings.len();
                rings.push(Ring::kv(hd, nk, 0));
                let a = att.ok_or_else(|| Error("Nemotron-H: an attention layer of no kind".into()))?;
                let a = AttnOp::of(a, Slot::Mix, ring, None, None)?;
                if a.stride != qkv_w {
                    return err(format!("Nemotron-H: an attention product of {qkv_w} where its attention reads {}", a.stride));
                }
                ops.extend([
                    Op::Linear { w: b, x: Slot::H, y: Slot::Mix, name: "attention: qkv product" },
                    Op::Attn(a),
                    Op::Linear { w: b + 1, x: Slot::Att, y: Slot::O, name: "attention: o product" },
                ]);
            }
            NhKind::Moe => {
                ops.push(Op::Moe(MoeOp::of(n_moe)));
                n_moe += 1;
            }
        }
        layers.push(ops);
    }
    let e = n_mats;
    let lm = if d.head.is_none() { e } else { e + 1 };
    // (the final norm, the embedding and the head: named on every stage, a stage loading the ones it reads)
    small.push(d.final_norm.clone());
    mats.push(it(vec![d.embed.clone()], m.vocab, hid));
    if let Some(h) = &d.head {
        mats.push(it(vec![h.clone()], m.vocab, hid));
    }
    if (mats.len(), small.len()) != (lm + 1, n_small + 1) {
        return err(format!(
            "Nemotron-H: {} matrices and {} small tensors named, where its operations index {} and {}",
            mats.len(),
            small.len(),
            lm + 1,
            n_small + 1
        ));
    }
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, hid),
        (Slot::H, hid),
        (Slot::O, hid),
        (Slot::Mix, row.max(qkv_w)),
        (Slot::Xc, cd),
        (Slot::Core, di),
        (Slot::Qo, nq * hd),
        (Slot::Att, nq * hd),
        (Slot::Hlast, hid),
    ] {
        widths[s as usize] = w;
    }
    pack_ends(ModelDesc {
        family: "Nemotron-H",
        hidden: hid,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms: Vec::new(),
        ropes: Vec::new(),
        rings,
        first: first.unwrap_or(Op::RmsNorm { x: Slot::X, w: 0, y: Slot::H, weight: NormW::Plain, eps }),
        layers,
        states,
        final_norm: Some((n_small, Slot::O, false)),
        decoded: true,
        few_rows_as_before: false,
        embed: e,
        lm,
        softcap: 0.0,
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// Muse Spark: pairs of blocks, the gated attention (q, k, v and the gate in one product, heads of 64, the rotary on the window's layers alone) with its input-scaled
/// norms and residual gate, then the experts in the latent with theirs; the embedding normed without a weight, the soft-capped head times the output multiplier.
/// Every matrix and small tensor is named from the description's roles, in the order the operations index them, a small tensor made from its values where its
/// operation reads it so (`SmallForm`): the executor's loader reads them (`dynamic::muse`), each layer's experts its kind's block (`dynamic::experts`).
pub fn muse(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs(d)?;
    let m = &d.desc;
    if m.blocks.len() % 2 != 0 {
        return err(format!("Muse Spark: {} blocks, where each layer is an attention block and an experts block", m.blocks.len()));
    }
    let layers = m.blocks.len() / 2;
    let mut atts = Vec::with_capacity(layers);
    let (mut lat, mut mult, mut top_k) = (None, 1.0, 0);
    for l in 0..layers {
        match (&m.blocks[2 * l].body, &m.blocks[2 * l + 1].body) {
            (Body::Mixer(Mixer::Attention(a)), Body::Ffn(Ffn::Moe(e))) => {
                atts.push(a);
                lat = lat.or(e.latent.as_ref().map(|x| x.dim));
                (mult, top_k) = (e.router.logit_scale, top_k.max(e.router.top_k));
            }
            (a, f) => return err(format!("Muse Spark: layer {l} is {a:?} and {f:?}")),
        }
    }
    let a0 = atts.first().ok_or_else(|| Error("Muse Spark: no layers".into()))?;
    let (nq, nk, hd, lat) = (a0.heads, a0.kv_heads, a0.head_dim, lat.ok_or_else(|| Error("Muse Spark: experts without a latent".into()))?);
    let (eps, post_eps) = (m.blocks[0].norm_in.eps, m.blocks[0].norm_out.map_or(1e-6, |n| n.eps));
    if hd != 64 || m.hidden > 8192 || lat > 4096 || top_k > 32 {
        return err(format!(
            "heads of {hd}, a width of {}, a latent of {lat}, {top_k} experts a token: this engine runs heads of 64, widths up to 8192, latents up to 4096 and up to 32 experts a token",
            m.hidden
        ));
    }
    let row = (2 * nq + 2 * nk) * hd;
    let ones = 0;
    let (mut n_small, mut n_mats, mut n_moe, mut rings, mut ops_all) = (1, 0, 0, Vec::new(), Vec::new());
    // (the tensors, named in the order the operations index them; the small tensors made from their values: the ones, the centered norms' 1 + w, the gates' factors)
    use super::SmallForm::{GateAlpha, GateBeta, Ones, PlusOne};
    // (sized by the kinds' widths: the describer gives no shapes for this family's tensors)
    let it = |members: Vec<String>, rows: usize, cols: usize| Item { members, rows, cols };
    let one = |roles: &[(String, Source)], r: &str| -> Result<String> {
        match role(roles, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            other => err(format!("Muse Spark: the role {r} is {other:?}, where one tensor is")),
        }
    };
    let (mut mats, mut small, mut forms) = (Vec::new(), vec![String::new()], vec![(0, Ones(m.hidden.max(lat)))]);
    for (l, a) in atts.iter().enumerate() {
        if !(st.layers.0..st.layers.1).contains(&l) {
            ops_all.push(Vec::new());
            continue;
        }
        let (ar, fr) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        mats.push(it(["q", "k", "v", "g"].iter().map(|r| one(ar, r)).collect::<Result<_>>()?, row, m.hidden));
        mats.push(it(vec![one(ar, "o")?], m.hidden, nq * hd));
        mats.push(it(vec![one(fr, "latent_down")?], lat, m.hidden));
        mats.push(it(vec![one(fr, "latent_up")?], m.hidden, lat));
        let temp = |b: &crate::runtime::kinds::Block| match b.residual {
            crate::runtime::kinds::Residual::Gated(g) if !g.unfloored => Ok(g.temperature),
            ref r => err(format!("Muse Spark: layer {l}'s residual is {r:?}, where a gated one is")),
        };
        let (ta, tf) = (temp(&m.blocks[2 * l])?, temp(&m.blocks[2 * l + 1])?);
        for (n, f) in [
            (one(ar, "norm_in")?, PlusOne),
            (one(ar, "res_gate")?, GateAlpha(ta)),
            (one(ar, "res_gate")?, GateBeta(ta)),
            (one(fr, "norm_in")?, PlusOne),
            (one(fr, "latent_norm_in")?, PlusOne),
            (one(fr, "expert_norm")?, PlusOne),
            (one(fr, "norm_out")?, PlusOne),
            (one(fr, "res_gate")?, GateAlpha(tf)),
            (one(fr, "res_gate")?, GateBeta(tf)),
        ] {
            forms.push((small.len(), f));
            small.push(n);
        }
        if st.last && l + 1 == layers {
            small.push(d.final_norm.clone());
        }
        let s0 = n_small;
        n_small += 9;
        let m0 = n_mats;
        n_mats += 4;
        let block = n_moe;
        n_moe += 1;
        let ring = rings.len();
        rings.push(Ring::kv(hd, nk, a.window.unwrap_or(0)));
        let attn = AttnOp::of(a, Slot::Mix, ring, Some(0), None)?;
        if attn.stride != row {
            return err(format!("Muse Spark: an attention product of {row} where its attention reads {}", attn.stride));
        }
        let mut ops = vec![
            Op::RmsNorm { x: Slot::X, w: s0, y: Slot::H, weight: NormW::Plain, eps },
            Op::Linear { w: m0, x: Slot::H, y: Slot::Mix, name: "attention: q, k, v and gate product" },
            Op::Attn(attn),
            Op::Linear { w: m0 + 1, x: Slot::Att, y: Slot::O, name: "attention: o product" },
            Op::RmsNorm { x: Slot::O, w: ones, y: Slot::O, weight: NormW::Plain, eps: post_eps },
            Op::GatedResidual { alpha: s0 + 1, beta: s0 + 2 },
            Op::RmsNorm { x: Slot::X, w: s0 + 3, y: Slot::H, weight: NormW::Plain, eps },
            Op::Linear { w: m0 + 2, x: Slot::H, y: Slot::Proj, name: "experts: latent in" },
            Op::RmsNorm { x: Slot::Proj, w: s0 + 4, y: Slot::Xc, weight: NormW::Plain, eps },
            Op::Moe(super::experts::latent_normed(block, s0 + 5, post_eps, mult)),
            Op::Linear { w: m0 + 3, x: Slot::M, y: Slot::O, name: "experts: latent out" },
            Op::RmsNorm { x: Slot::O, w: s0 + 6, y: Slot::O, weight: NormW::Input, eps: post_eps },
            Op::GatedResidual { alpha: s0 + 7, beta: s0 + 8 },
        ];
        if st.last && l + 1 == layers {
            ops.push(Op::RmsNorm { x: Slot::X, w: n_small, y: Slot::H, weight: NormW::Plain, eps });
            n_small += 1;
        }
        ops_all.push(ops);
    }
    mats.push(it(vec![d.embed.clone()], m.vocab, m.hidden));
    mats.push(it(vec![d.head.clone().ok_or_else(|| Error("Muse Spark: no head of its own".into()))?], m.vocab, m.hidden));
    let d_ = m.hidden;
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, d_),
        (Slot::H, d_),
        (Slot::Mix, row),
        (Slot::Qo, nq * hd),
        (Slot::Att, nq * hd),
        (Slot::O, d_),
        (Slot::Proj, lat),
        (Slot::Xc, lat),
        (Slot::M, lat),
    ] {
        widths[s as usize] = w;
    }
    pack_ends(ModelDesc {
        family: "Muse Spark",
        hidden: d_,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes: vec![Rope {
            theta: atts.iter().find_map(|a| a.rope.as_ref()).map_or(0.0, |r| r.theta),
            dim: hd,
            pairs: hd / 2,
            trig64: true,
            scaled: None,
            learned: None,
        }],
        rings,
        first: Op::RmsNorm { x: Slot::X, w: ones, y: Slot::X, weight: NormW::Plain, eps },
        layers: ops_all,
        states: Vec::new(),
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed: n_mats,
        lm: n_mats + 1,
        softcap: m.head.softcap.unwrap_or(0.0),
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: m.head.scale,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// GLM-5.3-Flash: the four streams mixed around each layer's two blocks, Kimi delta attention (its forget gate bounded) or the latent attention (its block's),
/// a dense MLP (its SwiGLU clamped) in the first layers and a mixture of experts in the rest (its block's), the mean of the streams and the final norm. Every
/// matrix and small tensor the operations use is named from the description's roles, in the order they index them (`dynamic::glm::describe`'s), sized by the
/// kinds' widths (a dense MLP's by its gate's shape): a layer's small tensors its two norms, the mixer block's stream mix (projection, base, scale), a delta
/// layer's three convolutions as one (`SmallForm::Joined`), A_log, dt_bias and gated norm or a latent layer's two norms, kv_b as saved and its indexer's, then
/// the feed-forward block's stream mix; the last stage's final norm. Matrices: a delta layer's q, k and v as one, o, the forget gate's two, the output gate's two
/// and beta; a latent layer's q_a, q_b, kv_a and o; a dense MLP's gate and up as one, and down; then the embedding and, on the last stage, the head. A layer's
/// experts are its block's, read apart (`dynamic::experts`).
pub fn glm(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs(d)?;
    use super::glm::{dense_ops, glm_desc, kda_ops, per_layer};
    use crate::glm::GlmKind;
    use crate::kern::GM_D;
    use crate::runtime::kinds::{Decay, IndexForm, NormKind, Residual};
    let m = &d.desc;
    let h = m.hidden;
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("GLM-5.3-Flash: the role {r} is {x:?}, where one tensor is")),
    };
    let it = |members: Vec<String>, rows: usize, cols: usize| Item { members, rows, cols };
    let (mut mats, mut small, mut forms) = (Vec::new(), Vec::new(), Vec::new());
    if m.blocks.len() % 2 != 0 || m.embed.streams != 4 {
        return err(format!(
            "GLM-5.3-Flash: {} blocks over {} streams, where each layer is a mixer block and a feed-forward block over 4",
            m.blocks.len(),
            m.embed.streams
        ));
    }
    let layers = m.blocks.len() / 2;
    let (hc, round, outside) = match &m.blocks[0].residual {
        Residual::Streams(s) if s.apart.is_some() => return err(format!("GLM-5.3-Flash: {}", crate::runtime::kinds::StreamsP::APART_NOT_RUN)),
        Residual::Streams(s) if !s.lagged => ((s.eps, s.sinkhorn_iters as i32), s.rounding, s.eps_outside),
        r => return err(format!("GLM-5.3-Flash: a residual of {r:?}, not mHC's streams")),
    };
    // (a block's mix of the streams, its norm's epsilon outside the root where the streams' is)
    let hc_mix = |f: usize| if outside { StreamsMix::HcOutside { f, base: f + 1, scale: f + 2 } } else { StreamsMix::Hc { f, base: f + 1, scale: f + 2 } };
    // (the executor's head computes in floats from its product on, whatever a release rounds between: `Kern::logits_steps`)
    if m.head.scale != 1.0 || m.head.softcap.is_some() {
        return err(format!("GLM-5.3-Flash: a head of {:?}, where the executor's is unscaled and uncapped", m.head));
    }
    let lin = m.blocks.iter().find_map(|b| match &b.body {
        Body::Mixer(Mixer::Linear(x)) => Some(x),
        _ => None,
    });
    let (heads, qd, bound) = match lin {
        Some(x) if x.k_dim != GM_D => return err(format!("Kimi delta heads of {}: this engine runs heads of {GM_D}", x.k_dim)),
        Some(x) => match x.decay {
            Decay::Bounded(b) => (x.k_heads, x.k_heads * x.k_dim, b),
            dc => return err(format!("Kimi delta attention with a forget gate of {dc:?}: this engine runs the bounded gate")),
        },
        None => (0, 0, 0.0),
    };
    let (mut inter, mut limit) = (0, 0.0);
    let (mut n_small, mut n_mats, mut n_moe, mut states, mut ops_all, mut rings) = (0, 0, 0, Vec::new(), Vec::new(), Vec::new());
    for l in 0..layers {
        let (kind, mla) = match &m.blocks[2 * l].body {
            Body::Mixer(Mixer::Linear(_)) => (GlmKind::Kda, None),
            Body::Mixer(Mixer::Mla(x)) => (GlmKind::Mla, Some(x)),
            b => return err(format!("GLM-5.3-Flash: layer {l}'s mixer is {b:?}")),
        };
        let moe = match &m.blocks[2 * l + 1].body {
            Body::Ffn(Ffn::Mlp(mlp)) => {
                let gate = match role(&d.blocks[2 * l + 1], "gate") {
                    Some(Source::Tensor(n)) => n,
                    g => return err(format!("GLM-5.3-Flash: layer {l}'s MLP gate is {g:?}")),
                };
                inter = d.shapes.get(gate).map(|s| s[0]).ok_or_else(|| Error(format!("GLM-5.3-Flash: no shape for {gate}")))?;
                limit = crate::runtime::kinds::Clamp::before(mlp.clamp)
                    .map_err(|e| e.context(&format!("GLM-5.3-Flash: layer {l}'s MLP")))?
                    .ok_or_else(|| Error(format!("GLM-5.3-Flash: layer {l}'s MLP has no SwiGLU limit: this engine runs the clamped SwiGLU")))?;
                false
            }
            Body::Ffn(Ffn::Moe(_)) => true,
            b => return err(format!("GLM-5.3-Flash: layer {l}'s feed-forward is {b:?}")),
        };
        if !(st.layers.0..st.layers.1).contains(&l) {
            ops_all.push(Vec::new());
            continue;
        }
        let (a, f) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        for (roles, r) in [(a, "norm_in"), (f, "norm_in"), (a, "hc_fn"), (a, "hc_base"), (a, "hc_scale")] {
            small.push(one(roles, r)?);
        }
        let s = n_small;
        n_small += 5;
        let mut ops = vec![Op::StreamsPre { mix: hc_mix(s + 2), norm: s, round }];
        let m0 = n_mats;
        let nm = per_layer(kind, moe);
        n_mats += nm;
        if kind == GlmKind::Kda {
            // (q, k and v one product; o; the forget gate's two; the output gate's two; beta, a row a head)
            let kd = qd / heads.max(1);
            let qkv = [one(a, "q")?, one(a, "k")?, one(a, "v")?].to_vec();
            mats.extend([
                it(qkv, 3 * qd, h),
                it(vec![one(a, "o")?], h, qd),
                it(vec![one(a, "decay_a")?], kd, h),
                it(vec![one(a, "decay_b")?], qd, kd),
                it(vec![one(a, "gate_a")?], kd, h),
                it(vec![one(a, "gate_b")?], qd, kd),
                it(vec![one(a, "beta")?], heads, h),
            ]);
            let conv = match role(a, "conv") {
                Some(Source::Rows(v)) => v.join("|"),
                x => return err(format!("GLM-5.3-Flash: layer {l}'s convolutions are {x:?}, where the three are")),
            };
            forms.push((small.len(), super::SmallForm::Joined));
            small.push(conv);
            for r in ["a_log", "dt_bias", "norm"] {
                small.push(one(a, r)?);
            }
            let s0 = n_small;
            n_small += 4;
            let (conv, ssm) = (states.len(), states.len() + 1);
            states.push(3 * 3 * qd * 2);
            states.push(heads * GM_D * GM_D * 4);
            ops.extend(kda_ops(m0, s0, conv, ssm, qd, heads, bound));
        } else if let Some(x) = mla {
            // (q's and the key-value latent's products apart; the indexer's picks given as their tokens and the open pool's)
            if let Some(why) = x.plain_only() {
                return err(why);
            }
            let op = super::mla::MlaOp::of(x, super::mla::MlaIn::Apart { q_a: m0, kv_a: m0 + 2 }, m0 + 1, m0 + 3, n_small, rings.len(), true, None)?;
            let q_rank = x.q_lora.ok_or_else(|| Error(format!("GLM-5.3-Flash: layer {l}'s latent attention has no query latent")))?;
            mats.extend([
                it(vec![one(a, "q_a")?], q_rank, h),
                it(vec![one(a, "q_b")?], x.heads * (x.nope + x.rope_dim), q_rank),
                it(vec![one(a, "kv_a")?], x.kv_lora + x.rope_dim, h),
                it(vec![one(a, "o")?], h, x.heads * x.v_dim),
            ]);
            for r in ["q_a_norm", "kv_a_norm", "kv_b"] {
                small.push(one(a, r)?);
            }
            // (the indexer's, in the order the operation reads them: `MlaIndexer::at`)
            if let Some(ix) = &x.indexer {
                let layer = matches!(ix.form, IndexForm::Gated { key } if key.kind == NormKind::Layer);
                let pooled = op.indexer.as_ref().is_some_and(super::mla::MlaIndexer::pooled);
                let names = ["indexer_wq_b", "indexer_wk", "indexer_k_norm"]
                    .into_iter()
                    .chain(layer.then_some("indexer_k_norm_bias"))
                    .chain(["indexer_weights"])
                    .chain(if pooled { ["indexer_pool_ape", "indexer_pool_gate"].as_slice() } else { &[] }.iter().copied());
                for r in names {
                    small.push(one(a, r)?);
                }
            }
            n_small += op.small_count();
            rings.extend(op.rings());
            ops.push(Op::Mla(op));
        }
        for r in ["hc_fn", "hc_base", "hc_scale"] {
            small.push(one(f, r)?);
        }
        let hs = n_small;
        n_small += 3;
        ops.extend([Op::StreamsPost { round, gated: false }, Op::StreamsPre { mix: hc_mix(hs), norm: s + 1, round }]);
        if moe {
            ops.push(Op::Moe(MoeOp::of(n_moe)));
            n_moe += 1;
        } else {
            mats.extend([it(vec![one(f, "gate")?, one(f, "up")?], 2 * inter, h), it(vec![one(f, "down")?], h, inter)]);
            ops.extend(dense_ops(m0 + nm - 2, inter, limit));
        }
        ops.push(Op::StreamsPost { round, gated: false });
        ops_all.push(ops);
    }
    if st.last {
        ops_all.last_mut().ok_or_else(|| Error("a model of no layers".into()))?.push(Op::StreamsHead { mix: HeadMix::Mean, norm: n_small, round });
        small.push(d.final_norm.clone());
    }
    let e = n_mats;
    let lm = if st.last && d.head.is_some() { e + 1 } else { e };
    mats.push(it(vec![d.embed.clone()], m.vocab, h));
    if let Some(head) = d.head.as_ref().filter(|_| st.last) {
        mats.push(it(vec![head.clone()], m.vocab, h));
    }
    if (mats.len(), small.len()) != (lm + 1, n_small + usize::from(st.last)) {
        return err(format!(
            "GLM-5.3-Flash: {} matrices and {} small tensors named, where its operations index {} and {}",
            mats.len(),
            small.len(),
            lm + 1,
            n_small
        ));
    }
    let eps = m.blocks.first().map_or(1e-5, |b| b.norm_in.eps);
    let mut out = glm_desc(m.hidden, qd, heads, inter, m.vocab, eps, max_pos, eos, hc, ops_all, (states, rings), e, lm);
    (out.mats, out.small, out.forms) = (mats, small, forms);
    pack_ends(out)
}

/// A gated delta rule's value heads share its key heads evenly: its kernels find a value head's keys by the number of value heads to a key head, and size
/// their scratch by both counts, so other counts (a config's own numbers) are refused before anything runs.
fn delta_heads(k: usize, v: usize) -> Result<()> {
    if k == 0 || v == 0 || !v.is_multiple_of(k) {
        return err(format!("{v} linear-attention value heads to {k} key heads"));
    }
    Ok(())
}

/// The Kimi delta rule's forget gate as its operation takes it (`Op::KdaDelta`'s `bound`): the gate's lower bound (below 0), or 0 for the gate with none,
/// its softplus decay (`Decay::Softplus`: kernels/glm.cu `kda_gate`).
pub(crate) fn kda_bound(decay: crate::runtime::kinds::Decay) -> Result<f32> {
    match decay {
        crate::runtime::kinds::Decay::Bounded(b) if b < 0.0 => Ok(b),
        crate::runtime::kinds::Decay::Bounded(b) => err(format!("Kimi delta attention with a forget gate bounded at {b}: a bound is below 0")),
        crate::runtime::kinds::Decay::Softplus => Ok(0.0),
    }
}

/// The latent attention model's name in its refusals.
pub(crate) const LATENT: &str = "a latent attention model";

/// The slot a block's normed input is kept in where a later block of its layer reads it (`kinds::Moe::input_of`, LongCat-Flash's shortcut experts on the
/// normed input of the layer's first MLP): its norm writes it there, it and the experts read it there (`MoeOp::router_input`). No operation of the latent
/// attention, of an MLP or of plain experts writes it.
pub const SHORTCUT: Slot = Slot::Proj;

/// The blocks a layer of the latent attention on plain residuals is (`latent_moe`), and where a layer's experts read an earlier block's normed input, that
/// block's place in the layer: two (a mixer, then a feed-forward) and None; or LongCat-Flash's runs of such pairs closed by experts on the normed input of
/// one of the layer's feed-forward blocks (`Moe::input_of`), its output added after the last pair (five blocks: two pairs, then the experts on the first
/// MLP's input; Some(1)). Every layer alike, the closing experts' norm the identity and their rule the plain add; anything else is refused in words.
pub fn latent_layer(d: &Described) -> Result<(usize, Option<usize>)> {
    use crate::runtime::kinds::{NormKind, Residual};
    let m = &d.desc;
    let reads = |b: &crate::runtime::kinds::Block| match &b.body {
        Body::Ffn(Ffn::Moe(e)) => e.input_of,
        _ => None,
    };
    let Some(first) = m.blocks.iter().position(|b| reads(b).is_some()) else { return Ok((2, None)) };
    let per = first + 1;
    let src = reads(&m.blocks[first]).unwrap_or(usize::MAX);
    let bad = || {
        err(format!("{LATENT}: experts on block {src}'s normed input at block {first}, where a layer is pairs of a mixer and a feed-forward closed by them"))
    };
    if per < 3 || per % 2 == 0 || src >= first || src % 2 == 0 || m.blocks.len() % per != 0 {
        return bad();
    }
    for (b, blk) in m.blocks.iter().enumerate() {
        let (l, at) = (b / per, b % per);
        let want = (at == per - 1).then_some(l * per + src);
        let closing = at != per - 1 || (blk.norm_in.kind == NormKind::Identity && blk.residual == Residual::Add && blk.norm_out.is_none());
        if reads(blk) != want || !closing {
            return err(format!(
                "{LATENT}: block {b} reads {:?}'s normed input, where each layer of {per} blocks closes with experts on its block {src}'s, their norm the identity",
                reads(blk)
            ));
        }
    }
    Ok((per, Some(src)))
}

/// The words for a split that puts a layer in another stage than the layer whose indexer's picks it takes: the loader's refusal of it, and the plan's (a stage begins only at a
/// layer whose indexer is its own, `plan::sizing::stage_starts`).
pub(crate) fn split_apart_picks(l: usize) -> String {
    format!("{LATENT}: layer {l} takes the picks of a layer of another stage: a split must keep them together")
}

/// The words for a split that puts a layer in another stage than the layer whose latents it attends to (`kinds::Mla::kv_from`; `j` that layer's block): the
/// loader's refusal of it.
pub(crate) fn split_apart_latents(l: usize, j: usize) -> String {
    format!("{LATENT}: layer {l} attends to the latents of block {j}, no latent attention of its stage that makes its own before it: a split must keep them together")
}

/// Blocks of a latent attention and a feed-forward on the plain residual (GLM-5.3, `glm_moe_dsa`): x += mla(norm(x)), x += ffn(norm(x)) a layer, the
/// feed-forward a SwiGLU MLP or a block of experts (`dynamic::experts`), the final norm, the head; stage `st` (a model split across GPUs). The residual rounds
/// to bf16 at each add and every norm rounds as the kind says (`Rounding::Twice`, transformers' bf16 RMSNorm: `NormW::Rounded`; the reference's residual
/// stays f32). The latent attention's rotary is one table of the description's (interleaved pairs at the default frequencies: `MlaRot`); a `shared` indexer
/// takes the picks of the latent attention before it (`MlaOp::lent`), which must be of the same shape and in the stage. Every matrix and small tensor is
/// named from the description's roles in the order the operations index them: a layer's two norms, its latent attention's q latent norm, key-value latent
/// norm and kv_b, then its own indexer's (`MlaIndexer::at`'s order); the last stage's final norm. Matrices: a layer's q_a, q_b, kv_a, o, then a dense MLP's
/// gate and up as one and its down (a layer of experts holds its own); the embedding, then the head where it is not the embedding. A latent attention
/// whose queries are one product of the layer's input (no `q_lora`) has that product, kv_a and o, and no norm of a query latent; one gated by one value a
/// head (`GateFrom::Head`) has the gate's matrix as its last small tensor.
///
/// A layer's mixer may be the Kimi delta attention in the latent attention's place (Ling's groups of layers: delta layers, the last of a group a latent
/// attention), on the same residual: the delta attention's operations as GLM-5.3-Flash's layers run them (`Op::KdaConv`, `Op::KdaDelta`, `Op::KdaOut`,
/// kernels/glm.cu), its gates' products full rank. Such a layer's small tensors after its two norms: the three convolutions as one (`SmallForm::Joined`),
/// A_log, dt_bias and the gated norm; its matrices q, k and v as one, o, the decay's product, the output gate's and beta's (a row a head, held as saved);
/// its states a sequence the convolutions' last three inputs (bf16) and the rule's state (fp32 [heads, 128, 128]), in the description's `states`, which
/// the plan counts. What the kernels do not take is refused by name: heads of another size than 128, a convolution of other than 4 taps, a decay that is
/// not the bounded one, gates in a low rank.
///
/// Mistral Large's layers are this lowering's too: the rotary's table is YaRN's frequencies times the model's learned factors (`Rope::learned`, the tensor
/// named after every operation's small tensors); a layer with no positions has no shared key part beside layers with one (each operation's own widths, the
/// scratch sized for all: `MlaRun`); a layer that attends to an earlier layer's latents (`MlaIn::Borrowed`) has no kv_a and no norm of a latent, reads
/// that layer's ring and must be in its stage; an indexer on the layer's input adds, after its other small tensors, the weight and bias of the norm its
/// queries read and their scale by position; the attention's queries' scale by position is the layer's last two small tensors; the head is soft-capped
/// (`ModelDesc::softcap`, each of the cap's operations rounded).
///
/// LongCat-Flash's layers are this lowering's too (`latent_layer`): a layer is two pairs of a latent attention and a gated MLP, then experts on the first
/// MLP's normed input. That MLP's norm writes `SHORTCUT`, which the MLP and the experts read (`MoeOp::router_input`), and the experts' output is added
/// after the second MLP's, each add rounded; their router's fp32 logits choose among the routed experts and the identity ones (`moe::Router::zero`). Its
/// latents' scales after their norms are the norms' weights times them, made at load (`SmallForm::Scaled`): exact where each weight times its factor is
/// a bf16 value (a power of two: the release's query latent's 2), else that product rounded to bf16 once (the release's key-value latent's sqrt(12)).
///
/// dots3.note's layers are this lowering's too: its two sorts of latent attention each turn by a table of their own (`ModelDesc::ropes`, a table a rotary,
/// in the order the layers first take them), its sliding layers read a window of their latents of 1,024 (`MlaOp::window`), both latents' norms' weights
/// are scaled at load as LongCat-Flash's, and its shared key part's norm before its rotary is the operation's last small tensor (`MlaOp::k_rope_norm`).
///
/// Its loader reads the stored formats the description names (`ModelDesc::stored`): an FP8 matrix with fp32 scales a block of 128 under the name the
/// description gives them (Mistral Large's `X.qscale_weight` as GLM-5.3's `X.weight_scale_inv`) is held as released at penguin, a small tensor's E4M3
/// values with their scales where its operation takes them so (the indexer's query product), and dequantised to bf16 at a block level.
pub fn latent_moe(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs_with(d, super::split::PLAIN_RUNS)?;
    use super::mla::{MlaIn, MlaOp};
    use crate::kern::GM_D;
    use crate::moe::Act;
    use crate::runtime::kinds::{Clamp, Collapse, LinearKind, NormKind, NormWeight, Residual, RopeScaling, Rounding};
    let m = &d.desc;
    let h = m.hidden;
    let what = LATENT;
    // (a layer's blocks: a mixer and a feed-forward; or LongCat-Flash's pairs of them closed by experts on a feed-forward's normed input, which that
    // block's norm leaves in `SHORTCUT`)
    let (per, src) = latent_layer(d)?;
    if m.blocks.len() % per != 0 || m.embed.streams != 1 || m.embed.scale != 1.0 || m.embed.norm.is_some() {
        return err(format!(
            "{what}: {} blocks over {} streams, where each layer is a mixer block (a latent attention or the Kimi delta attention) and a feed-forward block on one",
            m.blocks.len(),
            m.embed.streams
        ));
    }
    // (the blocks of experts that close a layer on an earlier block's normed input: no norm of their own)
    let closing = |b: &crate::runtime::kinds::Block| matches!(&b.body, Body::Ffn(Ffn::Moe(e)) if e.input_of.is_some());
    // (the executor's head computes in floats from its product on, whatever a release rounds between: `Kern::logits_steps`)
    if m.head.scale != 1.0 || m.head.collapse != Collapse::None {
        return err(format!("{what}: a head of {:?}, where the executor's is unscaled", m.head));
    }
    // (a block's norm may be gated, `NormKind::GatedRms`: the RMS norm's operation, then its gate's, `Op::NormGate`; the final norm is not)
    let norms = m.blocks.iter().filter(|b| !closing(b)).map(|b| &b.norm_in).chain([&m.final_norm]);
    let rms = |n: &crate::runtime::kinds::Norm| matches!(n.kind, NormKind::Rms | NormKind::GatedRms);
    if let Some(n) = norms.clone().find(|n| !rms(n) || n.weight != NormWeight::Plain || n.rounding != Rounding::Twice) {
        return err(format!("{what}: a norm of {n:?}, where the executor's plain residual norms are RMS norms with a weight, rounded as transformers' bf16"));
    }
    if m.final_norm.kind != NormKind::Rms {
        return err(format!("{what}: a final norm of {:?}, where the executor's is the RMS norm with a weight", m.final_norm));
    }
    let eps = m.final_norm.eps;
    if norms.clone().any(|n| n.eps != eps) {
        return err(format!("{what}: norms of more than one epsilon"));
    }
    let (layers, pairs) = (m.blocks.len() / per, per / 2);
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("{what}: the role {r} is {x:?}, where one tensor is")),
    };
    let it = |members: Vec<String>, rows: usize, cols: usize| Item { members, rows, cols };
    // (the latent attentions' rotaries: a table each kind of them, in the order the layers first take them)
    let mut ropes = Vec::new();
    let (mut mats, mut small, mut rings, mut ops_all) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut n_mats, mut n_small, mut n_moe, mut inter) = (0, 0, 0, 0);
    // (the delta attention's layers: the convolutions joined, each sequence's states, the heads' channels the slots are as wide as)
    let (mut forms, mut states, mut qd, mut nh) = (Vec::new(), Vec::new(), 0, 0);
    let mut first = None;
    // (the averaged n-gram embedding's tables, the first stage's: their matrix and a table's row's width)
    let mut ngram_table: Option<(usize, usize)> = None;
    // (the pick the latent attention before a layer leaves, for a `shared` one: its shape, and whether it ran in this stage)
    let mut lender: Option<(super::IdxPick, bool)> = None;
    // (each layer of the stage whose latent attention makes its own latents: their ring, the latent's width and the shared key part's, for a layer that
    // attends to them)
    let mut made: Vec<Option<(usize, usize, usize)>> = vec![None; layers];
    // (whether a latent attention's queries are one product of the layer's input: not GLM-5.3's layout, whose name the description then does not take)
    let mut one_product = false;
    // (the gated norms' low rank, the widest: the slot their gates' first product writes)
    let mut gate_rank = 0;
    // (a block's gated norm: its two products' names and their rank, from the first one's shape [rank, hidden])
    let gate_of = |l: usize, roles: &[(String, Source)], n: &crate::runtime::kinds::Norm| -> Result<Option<(String, String, usize)>> {
        if n.kind != NormKind::GatedRms {
            return Ok(None);
        }
        let (down, up) = (one(roles, "norm_in_gate_down")?, one(roles, "norm_in_gate_up")?);
        match (d.shapes.get(&down), d.shapes.get(&up)) {
            (Some(a), Some(b)) if a.len() == 2 && a[1] == h && a[0] > 0 && b[..] == [h, a[0]] => Ok(Some((down, up, a[0]))),
            (a, b) => err(format!("{what}: layer {l}'s gated norm's products of {a:?} and {b:?}, where they are [rank, {h}] and [{h}, rank]")),
        }
    };
    // (each layer's pairs of a mixer and a feed-forward, one after another, then the experts that close it where it has them: its operations once its last
    // pair's are in)
    let mut ops = Vec::new();
    // (each layer's first norm's weight, which a looped run's later passes start the run's first layer by)
    let mut norm_at = vec![usize::MAX; layers];
    for (l, s) in (0..layers).flat_map(|l| (0..pairs).map(move |s| (l, s))) {
        let (ia, i_f) = (per * l + 2 * s, per * l + 2 * s + 1);
        let (ab, fb) = (&m.blocks[ia], &m.blocks[i_f]);
        if ab.residual != Residual::Add || fb.residual != Residual::Add || ab.norm_out.is_some() || fb.norm_out.is_some() {
            return err(format!("{what}: layer {l}'s residuals are {:?} and {:?}, where the executor's are the plain add", ab.residual, fb.residual));
        }
        let mine = (st.layers.0..st.layers.1).contains(&l);
        let (a, f) = (&d.blocks[ia], &d.blocks[i_f]);
        // (the feed-forward whose normed input the experts closing the layer read: its norm writes it into `SHORTCUT`, which it reads)
        let into = if src == Some(2 * s + 1) { SHORTCUT } else { Slot::H };
        let m0 = n_mats;
        // (the layer's mixer: the latent attention's operation, or the delta attention's heads and its decay's bound)
        let (latent, delta) = match &ab.body {
            Body::Mixer(Mixer::Mla(x)) => {
                // (the table of the layer's rotary: the default frequencies; a scaling's own, which no sequence's length changes (`MlaOp::of` refuses the
                // others); learned factors of them, the model's one tensor, read when the table is made)
                let table = match &x.rope {
                    None => None,
                    Some(r) => {
                        let scaled = (r.scaling != RopeScaling::None || x.rope_learned).then(|| crate::runtime::reference::rope::inv_freq(r));
                        let learned = if x.rope_learned { Some(one(a, "rope_alpha")?) } else { None };
                        let t = Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled, learned };
                        // (a table a rotary: an earlier layer's where it is the same, else one more, dots3.note's sliding layers' base beside its others')
                        let same = |t0: &Rope| (t0.theta, t0.dim, t0.pairs, &t0.scaled, &t0.learned) == (t.theta, t.dim, t.pairs, &t.scaled, &t.learned);
                        Some(match ropes.iter().position(same) {
                            Some(i) => i,
                            None => {
                                ropes.push(t);
                                ropes.len() - 1
                            }
                        })
                    }
                };
                // (pools of tokens give the open pool's tokens after the best pools', the release's; a key a token has none)
                let tail = x.indexer.as_ref().is_some_and(|i| i.block > 1);
                // (the queries through a latent of their own, q_a and kv_a apart; or one product of the layer's input, then kv_a; or that product and
                // the latents of an earlier layer of the stage, of the same widths: block `j`'s, a layer's first)
                let (input, q_b, o) = match (x.q_lora, x.kv_from) {
                    (Some(_), None) => (MlaIn::Apart { q_a: m0, kv_a: m0 + 2 }, m0 + 1, m0 + 3),
                    (None, None) => (MlaIn::Direct { kv_a: m0 + 1 }, m0, m0 + 2),
                    // (another layer's latents in layers of more than one pair: not taken, the latents made a layer being one pair's)
                    (_, Some(j)) if per != 2 => {
                        return err(format!("{what}: layer {l} attends to block {j}'s latents, in layers of {per} blocks: a layer of one mixer makes them"))
                    }
                    (_, Some(j)) => {
                        let from = match made.get(j / 2).copied().flatten().filter(|_| j % 2 == 0 && j / 2 < l) {
                            Some((ring, kr, rd)) if (kr, rd) == (x.kv_lora, x.rope_dim) => ring,
                            Some((_, kr, rd)) => {
                                return err(format!(
                                    "{what}: layer {l}'s latents of {} + {} attend to block {j}'s of {kr} + {rd}: one width of latent and of shared key part",
                                    x.kv_lora, x.rope_dim
                                ))
                            }
                            // (another stage's layer: its operation is not this stage's, and names no ring)
                            None if !mine => 0,
                            None => return err(split_apart_latents(l, j)),
                        };
                        (MlaIn::Borrowed { from }, m0, m0 + 1)
                    }
                };
                // (nor is a layout whose queries' product reads the raw latent or holds the gate's rows: A.X-K2's)
                one_product |= (x.q_lora.is_none() && qd == 0) || x.q_raw || x.gate.is_some_and(|g| g.from == crate::runtime::kinds::GateFrom::InQuery);
                // (beside the Qwen-VL tower the same table: an image's tokens turn on it by their three positions, `Dyn::rope3`; Ling 3's)
                let seeing = |r: crate::runtime::kinds::Rope| match m.vision.is_some() {
                    true => crate::runtime::kinds::Rope { mrope: None, alternate: false, ..r },
                    false => r,
                };
                let kind = crate::runtime::kinds::Mla { rope: x.rope.clone().map(seeing), ..x.clone() };
                // (an indexer's rotary in halves is taken: DeepSeek-V3.2's indexer, A.X-K2's)
                let mut op = MlaOp::of_halves(&kind, input, q_b, o, n_small + 2, rings.len(), tail, table)?;
                // (a shared indexer's picks are the ones the latent attention before it made, of the same pick (its keys the lender's ring), in this stage)
                if let (Some(p), Some((q, _))) = (op.lent.as_mut(), &lender) {
                    p.keys = q.keys;
                }
                match (&op.lent, &lender) {
                    (Some(p), Some((q, here))) if p == q && (*here || !mine) => {}
                    (Some(p), Some((q, _))) if p != q => return err(format!("{what}: layer {l} takes picks of {p:?} from a layer whose are {q:?}")),
                    (Some(_), Some(_)) => return err(split_apart_picks(l)),
                    (Some(_), None) => return err(format!("{what}: layer {l}'s indexer is shared, with no latent attention with an indexer before it")),
                    (None, _) => {}
                }
                if let Some(p) = op.indexer.as_ref().map(|x| x.pick.clone()).or(op.lent.clone()) {
                    lender = Some((p, mine || lender.as_ref().is_some_and(|x| x.1 && op.lent.is_some())));
                }
                (Some((x, op)), None)
            }
            Body::Mixer(Mixer::Linear(x)) => {
                // (the forms kernels/glm.cu's delta rule takes: a decay a key channel, bounded or not; heads of 128 for q, k and v alike; convolutions of 4 taps,
                // whose state is a channel's last three inputs; the gated norm at the model's epsilon under a sigmoid)
                if x.kind != LinearKind::KimiDelta || x.k_dim != GM_D || x.v_dim != GM_D || x.k_heads != x.v_heads || x.k_heads == 0 {
                    return err(format!(
                        "{what}: layer {l}'s linear attention of {:?} with {} key heads of {} and {} value heads of {}: this engine runs the Kimi delta attention on \
                         plain residuals with heads of {GM_D}, as many for the values as for the keys",
                        x.kind, x.k_heads, x.k_dim, x.v_heads, x.v_dim
                    ));
                }
                // (its forget gate with a lower bound or with none: the delta rule's kernels take both, `kda_bound`)
                let bound = kda_bound(x.decay).map_err(|e| e.context(format!("{what}: layer {l}")))?;
                if x.conv != 4 || x.gate_act != crate::runtime::kinds::Act::Sigmoid || x.norm_eps != eps {
                    return err(format!(
                        "{what}: layer {l}'s Kimi delta attention with convolutions of {} taps and an output norm at {} under {:?}: this engine runs 4 taps and \
                         the norm at the model's epsilon ({eps}) under a sigmoid",
                        x.conv, x.norm_eps, x.gate_act
                    ));
                }
                if (qd, nh) != (0, 0) && nh != x.k_heads {
                    return err(format!("{what}: layer {l}'s Kimi delta attention of {} heads, where an earlier layer's has {nh}", x.k_heads));
                }
                (qd, nh) = (x.k_heads * GM_D, x.k_heads);
                (None, Some(bound))
            }
            b => return err(format!("{what}: layer {l}'s first block is {b:?}, not a latent attention or the Kimi delta attention")),
        };
        // (the feed-forward: a dense MLP's activation with its SwiGLU limit, on the gate or on the activated gate; None: a block of experts)
        let mlp_act = match &fb.body {
            Body::Ffn(Ffn::Mlp(mlp)) => {
                // (an activation the reference computes and no kernel does, by its name; then what the executor's SwiGLU is not)
                if let Some(why) = mlp.not_run() {
                    return err(format!("{what}: layer {l}'s MLP: {why}"));
                }
                // (the gpt-oss SwiGLU: the activation's own mode, its limit on the gate before it or none, which `not_run` has left)
                let oai = match mlp.act {
                    crate::runtime::kinds::Act::SwigluOai { alpha } => Some(alpha),
                    _ => None,
                };
                if !mlp.gated || mlp.bias || (mlp.act != crate::runtime::kinds::Act::Silu && oai.is_none()) {
                    return err(format!("{what}: layer {l}'s MLP of {mlp:?}, where the executor's is SwiGLU"));
                }
                let gate = match role(f, "gate") {
                    Some(Source::Tensor(n)) => n,
                    g => return err(format!("{what}: layer {l}'s MLP gate is {g:?}")),
                };
                let rows = d.shapes.get(gate).map(|s| s[0]).ok_or_else(|| Error(format!("{what}: no shape for {gate}")))?;
                if inter != 0 && inter != rows {
                    return err(format!("{what}: layer {l}'s MLP of {rows}, where an earlier layer's is {inter}: one width"));
                }
                inter = rows;
                Some(match (oai, mlp.clamp) {
                    (Some(alpha), c) => Act::SwiGluOai { alpha, limit: c.map(|c| c.limit()) },
                    (None, None) => Act::SwiGlu { limit: None },
                    (None, Some(Clamp::Gate(x))) => Act::SwiGlu { limit: Some(x) },
                    (None, Some(Clamp::Activated(x))) => Act::SwiGluAfter { limit: x },
                })
            }
            Body::Ffn(Ffn::Moe(e)) => {
                super::experts::cfg_shared(e, h, 0).map_err(|x| x.context(format!("{what}: layer {l}")))?;
                None
            }
            b => return err(format!("{what}: layer {l}'s feed-forward is {b:?}")),
        };
        let (gate_a, gate_f) = (gate_of(l, a, &ab.norm_in)?, gate_of(l, f, &fb.norm_in)?);
        gate_rank = gate_rank.max(gate_a.as_ref().map_or(0, |g| g.2)).max(gate_f.as_ref().map_or(0, |g| g.2));
        // (a gated norm's gate is of H: the normed input kept for the experts closing the layer is a plain norm's)
        if into != Slot::H && gate_f.is_some() {
            return err(format!("{what}: layer {l}'s feed-forward whose normed input later experts read has a gated norm"));
        }
        if !mine {
            // (another stage's layer: no operation of this stage's)
            if s + 1 == pairs {
                ops_all.push(Vec::new());
            }
            continue;
        }
        small.extend([one(a, "norm_in")?, one(f, "norm_in")?]);
        let s0 = n_small;
        n_small += 2;
        if s == 0 {
            norm_at[l] = s0;
        }
        // (the mixer's operations, H into O, its tensors named in the order they index them)
        let mut mixer = Vec::new();
        if let Some((x, op)) = latent {
            let qw = x.heads * (x.nope + x.rope_dim);
            match x.q_lora {
                Some(q_rank) => {
                    // (q's product of the latent: with the gate's rows a head after its queries', and of the normed and the raw latent side by side,
                    // where the kind says so: A.X-K2's)
                    mats.extend([it(vec![one(a, "q_a")?], q_rank, h), it(vec![one(a, "q_b")?], x.heads * op.q_head(), op.q_in())]);
                    // (the normed latents scaled, LongCat-Flash's (`Mla::lora_scales`): the norm's weight times the factor, made at load
                    // (`SmallForm::Scaled`), the norm and the products after it being linear in it; not beside the raw latent, which no norm scales)
                    if let Some((fq, _)) = x.lora_scales {
                        if x.q_raw {
                            return err(format!(
                                "{what}: layer {l}'s query latent scaled by {fq} beside the raw one, which its queries' product reads unscaled"
                            ));
                        }
                        forms.push((small.len(), super::SmallForm::Scaled(fq)));
                    }
                    small.push(one(a, "q_a_norm")?);
                }
                None if x.lora_scales.is_some() => return err(format!("{what}: layer {l}'s latents scaled, with no query latent")),
                None => mats.push(it(vec![one(a, "q")?], qw, h)),
            }
            // (its own key-value latent's product and norm; none where its latents are another layer's)
            if !op.borrowed() {
                mats.push(it(vec![one(a, "kv_a")?], x.kv_lora + x.rope_dim, h));
                if let Some((_, fkv)) = x.lora_scales {
                    forms.push((small.len(), super::SmallForm::Scaled(fkv)));
                }
                small.push(one(a, "kv_a_norm")?);
                made[l] = Some((op.ring, x.kv_lora, x.rope_dim));
            } else if x.lora_scales.is_some() {
                return err(format!("{what}: layer {l}'s latents scaled, where they are another layer's"));
            }
            mats.push(it(vec![one(a, "o")?], h, x.heads * x.v_dim));
            small.push(one(a, "kv_b")?);
            // (its own indexer's, in the order the operation reads them: `MlaIndexer::at`)
            if let Some(ix) = op.indexer.as_ref() {
                let layer = matches!(ix.key, super::mla::KeyNorm::Layer(_));
                let names = ["indexer_wq_b", "indexer_wk", "indexer_k_norm"]
                    .into_iter()
                    .chain(layer.then_some("indexer_k_norm_bias"))
                    .chain(["indexer_weights"])
                    .chain(if ix.pooled() { ["indexer_pool_ape", "indexer_pool_gate"].as_slice() } else { &[] }.iter().copied())
                    .chain(if ix.q_in.is_some() { ["indexer_q_norm", "indexer_q_norm_bias"].as_slice() } else { &[] }.iter().copied())
                    .chain(if ix.pos_scale { ["indexer_scale_s", "indexer_scale_b"].as_slice() } else { &[] }.iter().copied())
                    .chain(if ix.groups.is_some() { ["indexer_pool_value", "indexer_pool_norm"].as_slice() } else { &[] }.iter().copied());
                for r in names {
                    small.push(one(a, r)?);
                }
            }
            // (a gate of one value a head: its matrix a small tensor, after the indexer's)
            if op.head_gate.is_some() {
                small.push(one(a, "g")?);
            }
            // (the queries' scale by position: a value a head each; then the sinks, the operation's last)
            if op.pos_scale.is_some() {
                small.extend([one(a, "q_scale_s")?, one(a, "q_scale_b")?]);
            }
            if op.sinks.is_some() {
                small.push(one(a, "sinks")?);
            }
            // (the shared key part's own norm before its rotary, dots3.note's: the operation's last small tensor)
            if op.k_rope_norm.is_some() {
                small.push(one(a, "k_rope_norm")?);
            }
            n_small += op.small_count();
            n_mats += op.mat_count();
            rings.extend(op.rings());
            mixer.push(Op::Mla(op));
        } else if let Some(bound) = delta {
            // (q, k and v one product; o; the decay's product a key channel; the output gate's a channel; beta's a head)
            mats.extend([
                it(vec![one(a, "q")?, one(a, "k")?, one(a, "v")?], 3 * qd, h),
                it(vec![one(a, "o")?], h, qd),
                it(vec![one(a, "decay")?], qd, h),
                it(vec![one(a, "gate")?], qd, h),
                it(vec![one(a, "beta")?], nh, h),
            ]);
            let conv = match role(a, "conv") {
                Some(Source::Rows(v)) if v.len() == 3 => v.join("|"),
                x => return err(format!("{what}: layer {l}'s convolutions are {x:?}, where the three (q's, k's and v's) are")),
            };
            forms.push((small.len(), super::SmallForm::Joined));
            small.push(conv);
            for r in ["a_log", "dt_bias", "norm"] {
                small.push(one(a, r)?);
            }
            let (sk, cv, ssm) = (n_small, states.len(), states.len() + 1);
            n_small += 4;
            n_mats += 5;
            // (a sequence's states: each of the 3 qd channels' last three inputs, bf16; the rule's [heads, 128, 128], fp32)
            states.extend([3 * 3 * qd * 2, nh * GM_D * GM_D * 4]);
            mixer.extend([
                Op::Linear { w: m0, x: Slot::H, y: Slot::Mix, name: "linear attention: qkv product" },
                Op::KdaConv { w: sk, state: cv, c: 3 * qd, row: 3 * qd, w32: false },
                Op::Linear { w: m0 + 2, x: Slot::H, y: Slot::Qo, name: "linear attention: gates" },
                Op::Linear { w: m0 + 4, x: Slot::H, y: Slot::Ba, name: "linear attention: gates" },
                Op::Linear { w: m0 + 3, x: Slot::H, y: Slot::Iq, name: "linear attention: gates" },
                Op::KdaDelta { a_log: sk + 1, dt_bias: sk + 2, state: ssm, heads: nh, bound, ba: super::View::slot(Slot::Ba) },
                Op::KdaOut { w: sk + 3, heads: nh, w32: false, iq: super::View::slot(Slot::Iq) },
                Op::Linear { w: m0 + 1, x: Slot::Att, y: Slot::O, name: "linear attention: o product" },
            ]);
        }
        let rounded_to = |w: usize, y: Slot| Op::RmsNorm { x: Slot::X, w, y, weight: NormW::Rounded, eps };
        let rounded = |w: usize| rounded_to(w, Slot::H);
        // (a gated norm's gate on H, after its norm: its two products small tensors, named after the mixer's, the attention block's then the
        // feed-forward's)
        let mut gate = |g: Option<(String, String, usize)>| -> Option<Op> {
            let (down, up, rank) = g?;
            small.extend([down, up]);
            n_small += 2;
            Some(Op::NormGate { x: Slot::H, down: n_small - 2, up: n_small - 1, rank })
        };
        let (gate_a, gate_f) = (gate(gate_a), gate(gate_f));
        if l == st.layers.0 && st.first && s == 0 {
            // (the model's first norm: the description's first operation; where it is gated, the layer's own first operation with its gate after it, so
            // that the layer's residual run makes the block's input from the residual whichever residual it is given: a run of the gate alone would
            // gate whatever H held, which a check that hands the layer a residual of its own reads as another input)
            // (LongCat-Flash-Lite's averaged n-gram embedding: its operations on the tokens' rows the layer's first, the embedding's own run
            // (`entry::Run::Embed`), then the first norm the layer's own as a gated one is)
            if let Some(g) = &m.embed.ngram {
                if d.looped.is_some() {
                    return err(format!("{what}: an averaged n-gram embedding before looped layers, whose first layer's operations run each pass"));
                }
                if mats.len() != n_mats {
                    return err(format!("{what}: {} matrices named where the n-gram embedding's are number {n_mats}", mats.len()));
                }
                let rows_of = |r: &str| match role(&d.extra, r) {
                    Some(Source::Rows(v)) if v.len() == g.tables() => Ok(v.clone()),
                    x => err(format!("{what}: the role {r} is {x:?}, where the n-gram embedding's {} tensors are", g.tables())),
                };
                let (tables, projs) = (rows_of("ngram")?, rows_of("ngram_proj")?);
                let (nt, row) = (g.tables(), h / g.tables().max(1));
                if g.order < 2 || g.splits == 0 || row * nt != h {
                    return err(format!("{what}: an n-gram embedding of {nt} tables for a width of {h}, where each table's row is the width over the tables"));
                }
                // (its tables the host's: the kernels' hash is the n-gram blocks', `ngram::MEAN_ON_GPU`)
                if super::tables::forced().unwrap_or(g.table) != crate::runtime::kinds::TableAt::Host {
                    return err(format!("{what}: {}", super::ngram::MEAN_ON_GPU));
                }
                let total: u64 = crate::runtime::reference::ngram::mean_tables(g).0.iter().sum();
                mats.push(it(tables, total as usize, row));
                mats.extend(projs.into_iter().map(|p| it(vec![p], h, row)));
                // (the mean's factor, halved: the scale is the blend of the sum with itself)
                small.push(String::new());
                forms.push((n_small, super::SmallForm::Const(0.5 / (1 + nt) as f32, 2 * h)));
                states.push(4 * (g.order - 1));
                ops.push(Op::NgramRows(super::ngram::NgramRows {
                    table: n_mats,
                    hash: [0; 3],
                    hist: states.len() - 1,
                    per: g.splits,
                    row,
                    eos: g.eos,
                    order: g.order,
                    map: None,
                    segments: false,
                    norm: None,
                    mean: Some(*g),
                }));
                for i in 0..nt {
                    ops.extend([
                        Op::Cols { from: Slot::In, from_row: h, from_at: i * row, to: Slot::Kv, to_row: row, to_at: 0, width: row },
                        Op::Linear { w: n_mats + 1 + i, x: Slot::Kv, y: Slot::O, name: "n-gram embedding: projection" },
                        Op::Add { x: Slot::O },
                    ]);
                }
                ops.push(Op::Blend { x: Slot::X, y: Slot::X, factors: n_small, width: h });
                ngram_table = Some((n_mats, row));
                n_mats += 1 + nt;
                n_small += 1;
            }
            match (&gate_a, ngram_table) {
                (None, None) => first = Some(rounded(s0)),
                _ => ops.push(rounded(s0)),
            }
        } else {
            ops.extend([Op::Add { x: Slot::D }, rounded(s0)]);
        }
        ops.extend(gate_a);
        ops.extend(mixer);
        // (the feed-forward's normed input into H, or into `SHORTCUT` where the experts closing the layer read it too: it reads it there)
        ops.extend([Op::Add { x: Slot::O }, rounded_to(s0 + 1, into)]);
        ops.extend(gate_f);
        if let Some(act) = mlp_act {
            mats.extend([it(vec![one(f, "gate")?, one(f, "up")?], 2 * inter, h), it(vec![one(f, "down")?], h, inter)]);
            ops.extend([
                Op::Linear { w: n_mats, x: into, y: Slot::Gu, name: "MLP: gate and up product" },
                Op::GatedAct { inter, act },
                Op::Linear { w: n_mats + 1, x: Slot::M, y: Slot::D, name: "MLP: down product" },
            ]);
            n_mats += 2;
        } else {
            ops.push(Op::Moe(MoeOp { x: into, y: Slot::D, ..MoeOp::of(n_moe) }));
            n_moe += 1;
        }
        if s + 1 < pairs {
            continue;
        }
        // (LongCat-Flash's: the experts closing the layer, on the normed input `SHORTCUT` holds, their output added after the last pair's (the next layer's
        // first add, or the last's): (x + mlp) + experts, each add rounded)
        if let Some(j) = src {
            let b = per * l + per - 1;
            let Body::Ffn(Ffn::Moe(e)) = &m.blocks[b].body else { return err(format!("{what}: block {b}, which closes layer {l}, is no block of experts")) };
            super::experts::cfg_shared(e, h, 0).map_err(|x| x.context(format!("{what}: layer {l}'s experts on block {}'s normed input", per * l + j)))?;
            ops.extend([Op::Add { x: Slot::D }, Op::Moe(MoeOp { x: SHORTCUT, y: Slot::D, ..MoeOp::of(n_moe) })]);
            n_moe += 1;
        }
        ops_all.push(std::mem::take(&mut ops));
    }
    // (the final norm's weight, the last stage's, after every layer's small tensors: the head's input, and a looped run's norm between passes)
    let fin = st.last.then(|| {
        small.push(d.final_norm.clone());
        n_small += 1;
        n_small - 1
    });
    // (looped depth: the run's layers again for each later pass, `looped_passes`)
    let entry = match &d.looped {
        Some(lp) => {
            if (st.layers, st.first, st.last) != ((0, layers), true, true) {
                return err(format!("{what}: {}", crate::runtime::kinds::Looped::SPLIT_NOT_RUN));
            }
            let fin = fin.ok_or_else(|| Error(format!("{what}: no final norm")))?;
            let starts = RunStarts { per, norm_at: &norm_at, final_norm: fin, eps, first_in_layer: first.is_none() };
            looped_passes(lp, &starts, &mut ops_all, &mut rings, &mut states).map_err(|e| e.context(what))?;
            if lp.blocks.0 == 0 {
                // (the run's first layer is the model's: its first norm is the layer's own operation, `looped_passes`)
                first = None;
            }
            lp.between == crate::runtime::kinds::Between::FinalNormPlusEntry
        }
        None => false,
    };
    if let Some(w) = fin {
        // (the last layer's add, then the final norm into H, which the head reads)
        let last = ops_all.last_mut().ok_or_else(|| Error(format!("{what}: no layers")))?;
        last.extend([Op::Add { x: Slot::D }, Op::RmsNorm { x: Slot::X, w, y: Slot::H, weight: NormW::Rounded, eps }]);
    }
    // (a rotary's learned frequencies: the table is made from the tensor at load; no operation reads it, and it is named after every one's so that the
    // description names every tensor a load of it reads)
    if let Some(alpha) = ropes.first().and_then(|r| r.learned.clone()) {
        small.push(alpha);
        n_small += 1;
    }
    let e = n_mats;
    let lm = if st.last && d.head.is_some() { e + 1 } else { e };
    mats.push(it(vec![d.embed.clone()], m.vocab, h));
    if let Some(head) = d.head.as_ref().filter(|_| st.last) {
        mats.push(it(vec![head.clone()], m.vocab, h));
    }
    if (mats.len(), small.len()) != (lm + 1, n_small) {
        return err(format!("{what}: {} matrices and {} small tensors named, where its operations index {} and {n_small}", mats.len(), small.len(), lm + 1));
    }
    let mut widths = [0usize; SLOTS];
    for (s, w) in [(Slot::X, h), (Slot::H, h), (Slot::O, h), (Slot::D, h), (Slot::Gu, 2 * inter), (Slot::M, inter), (Slot::Hlast, h)] {
        widths[s as usize] = w;
    }
    // (the gated norms' slots: their low rank and their gate's values)
    if gate_rank > 0 {
        (widths[Slot::Mid as usize], widths[Slot::Hq as usize]) = (gate_rank, h);
    }
    // (the normed input the experts closing a layer read: the model's width)
    if src.is_some() {
        widths[SHORTCUT as usize] = h;
    }
    // (the averaged n-gram embedding's rows, the tables' side by side, and the one a projection reads)
    if let Some((_, row)) = ngram_table {
        (widths[Slot::In as usize], widths[Slot::Kv as usize]) = (h, row);
    }
    // (a looped run's entry, which every pass starts from: the model's width)
    if entry {
        widths[Slot::Blk as usize] = h;
    }
    // (the delta attention's slots, where a layer of the stage or another has it: q, k and v and their convolution's output, the decay's and the output gate's
    // products, beta's a head, the rule's output and its gated norm)
    if qd > 0 {
        for (s, w) in [(Slot::Mix, 3 * qd), (Slot::Xc, 3 * qd), (Slot::Qo, qd), (Slot::Iq, qd), (Slot::Ba, nh.max(8)), (Slot::Core, qd), (Slot::Att, qd)] {
            widths[s as usize] = w;
        }
    }
    // (a sliding layer's latents in its window's blocks where paged, unless another layer reads them by another window: `mla::windowed_rings`)
    super::mla::windowed_rings(&ops_all, &mut rings);
    pack_ends(ModelDesc {
        // (GLM-5.3's layout: every layer a latent attention whose queries have a latent of their own, its norms plain, no loop)
        family: if qd > 0 {
            "a delta and latent attention model"
        } else if one_product || gate_rank > 0 || src.is_some() || d.looped.is_some() {
            LATENT
        } else {
            "GLM-5.3"
        },
        hidden: h,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        first: first.unwrap_or(Op::Nop),
        layers: ops_all,
        states,
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed: e,
        lm,
        softcap: m.head.softcap.unwrap_or(0.0),
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        // (the averaged n-gram embedding's tables, the host's: checked where its operations were made)
        host: ngram_table.map(|t| t.0).into_iter().collect(),
        context: Vec::new(),
        // (the stored formats the description names: its loader reads an FP8 matrix by the scales' name the description gives, as released at
        // penguin and dequantised to bf16 at a block level)
        stored: d.stored(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// What the lowering of the latent attention on plain residuals (`latent_moe`) knows of its layers' starts that a looped run's passes are made with
/// (`looped_passes`): the blocks a layer, each layer's first norm's weight (its small tensor), the final norm's, the norms' epsilon, and whether the
/// model's first layer holds its own first norm (a gated norm's; else that norm is the description's first operation).
pub(crate) struct RunStarts<'a> {
    pub per: usize,
    pub norm_at: &'a [usize],
    pub final_norm: usize,
    pub eps: f32,
    pub first_in_layer: bool,
}

/// Looped depth in the lowering of the latent attention on plain residuals (`latent_moe`; `kinds::Looped`), on `ops_all`, the model's layers as one pass
/// runs them (the whole model's, the final norm's operations not yet added), and its `rings`: the run's layers again for each later pass, after the first
/// pass's and before the layers after the run, over the same matrices and small tensors (the weights named once and held once). Of a pass's own:
///
/// - each latent attention's rings, its latents' and its indexer's keys' (`PassCache::Own`: pass p attends over what pass p wrote at the positions before);
///   a shared indexer takes the picks its lender of the same pass made (`MlaOp::lent`, its keys that pass's ring); a layer after the run whose indexer is
///   shared takes the last pass's picks;
/// - each recurrent layer's states (the Kimi delta attention's: its convolutions' last inputs and its rule's state, `Op::KdaConv`, `Op::KdaDelta`), of the
///   first pass's sizes (`Op::with_state`): pass p's state is carried from token to token by pass p alone, as its keys and values are;
/// - nothing else: a block of experts is the same block every pass (`MoeOp::block`: its router, its routed experts and its shared expert, held once),
///   chosen again by each pass's input.
///
/// Each pass's first layer makes its input from the residual it is given, and between passes the loop's rule (`Between`) runs:
///
/// - `AsIs`: a later pass's first layer adds the output the pass before left and norms, as any layer after another (`Op::Add` of D, its first norm);
/// - `FinalNorm`: the last layer of each pass but the last adds its feed-forward's output (`Op::Add` of D) and norms the residual in place by the final
///   norm (`Op::RmsNorm` X to X, rounded as the model's norms are); a later pass's first layer begins with its own norm, with nothing left to add;
/// - `FinalNormPlusEntry`: every pass's first layer, after its add, keeps the entry where it is the first pass's (the final norm of the residual into Blk),
///   then the residual becomes the final norm of itself plus the entry (`Op::RmsNorm` X to X, `Op::Add` of Blk), then its first norm. Where the run
///   starts the model, its first norm is the layer's own (`latent_moe`'s first operation none).
///
/// Refused in words: a loop that is not the model's or a form not run yet (`Looped::held_by`, `unbuilt`); a run that is not whole layers, or of layers of
/// more than one pair of blocks (LongCat-Flash's); a model with a layer that attends to another's latents (Mistral Large's, by its place); a run whose
/// first latent attention takes the picks of the layer before it (`Looped::SHARED_FIRST_NOT_RUN`); an operation of the run that keeps a sequence's past
/// other than these (rings, or more than one state), whose pass of its own is not made.
pub(crate) fn looped_passes(
    lp: &crate::runtime::kinds::Looped,
    s: &RunStarts,
    ops_all: &mut Vec<Vec<Op>>,
    rings: &mut Vec<Ring>,
    states: &mut Vec<usize>,
) -> Result<()> {
    use super::mla::IdxKeys;
    use crate::runtime::kinds::{Between, Looped};
    let layers = ops_all.len();
    lp.held_by(layers * s.per)?;
    if let Some(why) = lp.unbuilt() {
        return err(why);
    }
    if s.per != 2 {
        return err(format!(
            "looped depth over layers of {} blocks (pairs of a mixer and a feed-forward closed by experts on an earlier block's input), which is not run yet",
            s.per
        ));
    }
    if lp.blocks.0 % 2 != 0 || lp.blocks.1 % 2 != 0 {
        return err(format!("looped depth over blocks {}..{}, where a run is whole layers", lp.blocks.0, lp.blocks.1));
    }
    let (la, lb) = (lp.blocks.0 / 2, lp.blocks.1 / 2);
    // (a layer that attends to another layer's latents names it by its place, which the passes move)
    if let Some(l) = ops_all.iter().position(|ops| ops.iter().any(|op| matches!(op, Op::Mla(a) if a.borrowed()))) {
        return err(format!("looped depth beside layer {l}, which attends to another layer's latents by its place, which is not run yet"));
    }
    if ops_all[la].iter().any(|op| matches!(op, Op::Mla(a) if a.lent.is_some())) {
        return err(format!("looped depth over layer {la}: {}", Looped::SHARED_FIRST_NOT_RUN));
    }
    // (the run's first layer: its start (the add of the output the layer before left, where it is not the model's first, and its first norm), then the rest)
    let norm0 = Op::RmsNorm { x: Slot::X, w: s.norm_at[la], y: Slot::H, weight: NormW::Rounded, eps: s.eps };
    let lead: Vec<Op> = match (la, s.first_in_layer) {
        (0, false) => Vec::new(),
        (0, true) => vec![norm0.clone()],
        _ => vec![Op::Add { x: Slot::D }, norm0.clone()],
    };
    let first = &ops_all[la];
    if first.len() < lead.len() || format!("{:?}", &first[..lead.len()]) != format!("{lead:?}") {
        return err(format!("looped depth over layer {la}, whose operations begin {:?}, not with its start {lead:?}", &first[..lead.len().min(first.len())]));
    }
    let body: Vec<Op> = first[lead.len()..].to_vec();
    let fnorm = |y: Slot| Op::RmsNorm { x: Slot::X, w: s.final_norm, y, weight: NormW::Rounded, eps: s.eps };
    // (pass `pass`'s start of the run's first layer)
    let start = |pass: usize| -> Vec<Op> {
        let mut v = Vec::new();
        // (the output the layer before left: before the first pass where the run is not the model's start; before a later one where nothing between passes added it)
        if (pass == 0 && la > 0) || (pass > 0 && lp.between != Between::FinalNorm) {
            v.push(Op::Add { x: Slot::D });
        }
        if lp.between == Between::FinalNormPlusEntry {
            if pass == 0 {
                v.push(fnorm(Slot::Blk));
            }
            v.extend([fnorm(Slot::X), Op::Add { x: Slot::Blk }]);
        }
        v.push(norm0.clone());
        v
    };
    ops_all[la] = start(0).into_iter().chain(body.iter().cloned()).collect();
    // (a pass's rings for the first pass's: each latent attention's latents and indexer keys anew; a pick's keys that pass's ring)
    let keys_in = |k: IdxKeys, map: &std::collections::HashMap<usize, usize>| -> Result<IdxKeys> {
        match k {
            IdxKeys::Ring(r) => map
                .get(&r)
                .map(|&n| IdxKeys::Ring(n))
                .ok_or_else(|| Error(format!("looped depth: picks of the keys of ring {r}, which no layer of the pass has"))),
            k => err(format!("looped depth: an indexer's keys of {k:?}, where a latent attention's are a ring of its own")),
        }
    };
    let n = lb - la;
    let mut run: Vec<Vec<Op>> = Vec::with_capacity((lp.passes - 1) * n);
    let mut map = std::collections::HashMap::new();
    // (each pass's states for the first pass's: a state of each op's own, of its size, made once a pass however many of the pass's ops name it)
    let mut smap: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    for pass in 1..lp.passes {
        map.clear();
        smap.clear();
        for l in la..lb {
            let src: Vec<Op> = if l == la { start(pass).into_iter().chain(body.iter().cloned()).collect() } else { ops_all[l].clone() };
            let mut layer = Vec::with_capacity(src.len() + 2);
            for op in src {
                layer.push(match op {
                    Op::Mla(mut a) => {
                        for r in a.ring_ids() {
                            map.insert(r, rings.len());
                            rings.push(rings[r].clone());
                        }
                        a.ring = map[&a.ring];
                        if let Some(ix) = a.indexer.as_mut() {
                            ix.pick.keys = keys_in(ix.pick.keys, &map)?;
                        }
                        if let Some(p) = a.lent.as_mut() {
                            p.keys = keys_in(p.keys, &map)?;
                        }
                        Op::Mla(a)
                    }
                    op if op.rings().is_empty() && op.states().is_empty() => op,
                    op if op.rings().is_empty() && op.states().len() == 1 => {
                        let old = op.states()[0];
                        let new = *smap.entry(old).or_insert_with(|| {
                            let bytes = states[old];
                            states.push(bytes);
                            states.len() - 1
                        });
                        op.with_state(new).ok_or_else(|| {
                            Error(format!("looped depth over layer {l}: {}'s state, which no pass of its own is made for", super::rows::op_name(&op)))
                        })?
                    }
                    op => {
                        return err(format!(
                            "looped depth over layer {l}: {} keeps a sequence's past, which no pass of its own is made for",
                            super::rows::op_name(&op)
                        ))
                    }
                });
            }
            run.push(layer);
        }
    }
    if lp.between == Between::FinalNorm {
        // (the last layer of each pass but the last: the first pass's, then every later pass's but the last pass's)
        let between = [Op::Add { x: Slot::D }, fnorm(Slot::X)];
        ops_all[lb - 1].extend(between.clone());
        for pass in 1..lp.passes - 1 {
            run[pass * n - 1].extend(between.clone());
        }
    }
    // (a layer after the run whose indexer is shared: the picks of the last pass)
    for op in ops_all[lb..].iter_mut().flatten() {
        if let Op::Mla(a) = op {
            if let Some(p) = a.lent.as_mut() {
                if let IdxKeys::Ring(r) = p.keys {
                    p.keys = IdxKeys::Ring(map.get(&r).copied().unwrap_or(r));
                }
            }
        }
    }
    let after = ops_all.split_off(lb);
    ops_all.extend(run);
    ops_all.extend(after);
    Ok(())
}

/// The name of a latent attention model on streams that do not mix, in its refusals.
pub(crate) const LATENT_STREAMS: &str = "a latent attention model on streams that do not mix";

/// Blocks of a latent attention and a feed-forward on four residual streams that do not mix (Hunyuan's layout: `StreamsP::apart`), stage `st` (a model
/// split across GPUs). A block reads the streams' weighed sum normed (`StreamsMix::Apart`, the mixing projection of 8 rows, fp32) and each stream adds its
/// own weight of the block's output (`Op::StreamsPost`, on the identity's mixing), which the block's own RMS norm takes first where it has one
/// (`Block::norm_out`: `Op::RmsNorm` of O in place); the hyper-head's weighed sum and the final norm (`HeadMix::Weighted`), the head. The streams round once
/// (`Rounding::Once`) and every norm is an RMS norm with a weight at the model's one epsilon, which the kernels round once.
///
/// The latent attention is the kind's operation (`Op::Mla`) with q's latent, the gate a channel and the key-value latent one product of the block's input
/// (`MlaIn::Fused`: q_a, g and kv_a stacked, zero rows to `FUSED_ROWS`), its sinks (`MlaOp::sinks`), and its indexer of groups (`MlaIndexer::groups`) or,
/// on a sliding layer, its window with no indexer (`MlaOp::window`); a rotary table a sort of layer (the description's `ropes`: a text's positions are
/// one, so the three axes of the tower's tokens are not read). The feed-forward is a SwiGLU MLP or a block of experts (`dynamic::experts::block`: in a
/// latent of its own projections where the kind has one). Before a layer's attention its n-gram memory where it has one (`NgramForm::EngramNormed`, a
/// block of its own that adds to the streams): `Op::NgramRows` through the checkpoint's compressed vocabulary (`SmallForm::TokenMap`), the hash's numbers
/// made from it (`SmallForm::NgramHash`), each table's row normed (`NgramRows::norm`); the keys' and the value's product (`Op::Linear` of In into Gu); and
/// the gated add (`Op::NgramAdd` with `NgramNormed`), the memory's state its sequence's last ids; its table held where its kind says (`tables::held`: on
/// the host, the release's). Every matrix and small tensor is named from the description's roles in the order the operations index them. A layer's small
/// tensors: its memory's (the vocabulary, the hash's three, then fp32 as its readers take them: the rows' norms, the streams' and the keys' norms, the
/// products' biases, the value's weight, the streams' scales; several tensors of a role joined, `SmallForm::Joined`); its two norms and its attention
/// block's stream mix (projection, base, scale); the q latent's norm, the key-value latent's, kv_b, an indexer's (`MlaIndexer::at`'s order) and the
/// sinks; the attention's post-norm; the feed-forward block's stream mix; its post-norm. The last stage's: the hyper-head's projection, base and scale,
/// and the final norm. Matrices: a layer's memory's table and its keys' and value's product, its fused product, q_b and o, then a dense MLP's gate and up
/// as one and its down (a layer of experts holds its own); the embedding, then the head where it is not the embedding.
///
/// The head's logits are the product's output in floats, as every head of the executor gives them. What the executor does not run is refused by name: an indexer of groups a later layer
/// shares (`split::not_run`, before anything else is read), and a window beside an indexer's picks (`MlaOp::of`).
pub fn latent_streams(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs_with(d, super::split::STREAMS_RUNS)?;
    // (an indexer whose key norm's epsilon its readers differ on, Hy4's first release's: the model is held to the positions where it keeps every key)
    let max_pos = whole_within(d).map_or(max_pos, |n| n.min(max_pos));
    use super::mla::{MlaIn, MlaOp};
    use super::ngram::{NgramAdd, NgramNormed, NgramRows};
    use super::residual::HC_N;
    use crate::moe::Act;
    use crate::runtime::kinds::NgramForm;
    use crate::runtime::kinds::{Clamp, Collapse, Norm, NormKind, NormWeight, Residual, Rounding};
    let m = &d.desc;
    let h = m.hidden;
    let what = LATENT_STREAMS;
    // (each layer's blocks: its n-gram memory where it has one, then its latent attention block and its feed-forward block)
    let mut at: Vec<(Option<usize>, usize)> = Vec::new();
    while let Some(b) = at.last().map_or(Some(0), |&(_, a)| Some(a + 2)).filter(|&b| b < m.blocks.len()) {
        let memory = matches!(m.blocks[b].body, Body::Ngram(_)).then_some(b);
        at.push((memory, b + memory.is_some() as usize));
    }
    if at.is_empty()
        || at.last().is_some_and(|&(_, a)| a + 2 != m.blocks.len())
        || m.embed.streams != HC_N
        || m.embed.scale != 1.0
        || m.embed.norm.is_some()
        || m.embed.per_layer.is_some()
    {
        return err(format!(
            "{what}: {} blocks over {} streams, where each layer is a latent attention block and a feed-forward block over {HC_N}, an n-gram memory before \
             some",
            m.blocks.len(),
            m.embed.streams
        ));
    }
    // (the blocks on the streams: every one but the memory's, which adds to them)
    let on_streams = || m.blocks.iter().filter(|b| !matches!(b.body, Body::Ngram(_)));
    // (the head: the hyper-head's weighed sum of the streams, the final norm, the product's output, unscaled and uncapped)
    let Collapse::Weighted { eps: head_eps, norm_eps: head_norm_eps } = m.head.collapse else {
        return err(format!("{what}: a head of {:?}, where the streams are joined by the hyper-head's weights", m.head));
    };
    if m.head.scale != 1.0 || m.head.softcap.is_some() || m.head.correction {
        return err(format!("{what}: a head of {:?}, where the executor's is unscaled and uncapped", m.head));
    }
    // (the streams: one rule for every block, which the kernels take rounded once at a magnitude above 0)
    let sp = match on_streams().next().map(|b| &b.residual) {
        Some(Residual::Streams(s)) => *s,
        r => return err(format!("{what}: a residual of {r:?}, not streams")),
    };
    if sp.apart.is_none() || sp.lagged || sp.eps_outside || sp.streams != HC_N || on_streams().any(|b| b.residual != Residual::Streams(sp)) {
        return err(format!("{what}: streams of {sp:?}, where every block's are {HC_N} that do not mix, their norm's epsilon inside the root"));
    }
    super::residual::apart_rows(sp.apart, sp.rounding, h).map_err(|e| e.context(what))?;
    let magnitude = sp.apart.unwrap_or(0.0);
    // (the norms: RMS with a weight, rounded once by the kernels; one epsilon for the blocks', the streams' and the final norm, which the kernels take as one)
    let eps = m.final_norm.eps;
    let norms = m.blocks.iter().flat_map(|b| std::iter::once(&b.norm_in).chain(b.norm_out.as_ref())).chain([&m.final_norm]);
    if let Some(n) = norms.clone().find(|n| n.kind != NormKind::Rms || n.weight != NormWeight::Plain || n.rounding == Rounding::Twice) {
        return err(format!("{what}: a norm of {n:?}, where the executor's are RMS norms with a weight, rounded once"));
    }
    if on_streams().any(|b| b.norm_in.eps != eps) || sp.norm_eps != eps || head_norm_eps != eps || head_eps != sp.eps {
        return err(format!(
            "{what}: norms at {eps}, streams normed at {} with weights' epsilon {}, a hyper-head at {head_norm_eps} and {head_eps}: one epsilon for the norms and \
             one for the weights",
            sp.norm_eps, sp.eps
        ));
    }
    // (the n-gram memory: Hunyuan's form over the four streams, of orders 2 to 4 and no convolution, which the streams' norm and the keys' share, an RMS norm
    // with a weight: the gate's kernel takes one)
    for (b, blk) in m.blocks.iter().enumerate() {
        let Body::Ngram(n) = &blk.body else { continue };
        if n.form != NgramForm::EngramNormed {
            return err(format!("{what}: block {b}'s n-gram embedding of {:?}, where the streams' lowering takes Hunyuan's n-gram memory alone", n.form));
        }
        if n.streams != HC_N
            || !(2..=4).contains(&n.order)
            || n.conv != 0
            || n.heads == 0
            || n.dim % ((n.order - 1) * n.heads) != 0
            || h > 32 * 256
            || blk.residual != Residual::Add
            || blk.norm_out.is_some()
            || blk.norm_in != n.norm
        {
            return err(format!(
                "{what}: block {b}'s n-gram memory of {n:?} under a norm of {:?}: the kernels take orders 2 to 4 over {HC_N} streams of up to 8,192, no \
                 convolution, the memory's norm the streams' too, its output added",
                blk.norm_in
            ));
        }
    }
    let shape = |n: &str| d.shapes.get(n).cloned();
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("{what}: the role {r} is {x:?}, where one tensor is")),
    };
    let rows_of = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Rows(v)) => Ok(v.clone()),
        Some(Source::Tensor(n)) => Ok(vec![n.clone()]),
        x => err(format!("{what}: the role {r} is {x:?}, where tensors stacked by rows are")),
    };
    // (a role's tensors one after another: one tensor, or several stacked by rows, `SmallForm::Joined`)
    let joined = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok((n.clone(), None)),
        Some(Source::Rows(v)) => Ok((v.join("|"), Some(super::SmallForm::Joined))),
        x => err(format!("{what}: the role {r} is {x:?}, where one tensor or several joined are")),
    };
    let mut ropes: Vec<Rope> = Vec::new();
    let (mut mats, mut small, mut rings, mut ops_all) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut forms, mut states, mut tables) = (Vec::new(), Vec::new(), Vec::new());
    let (mut n_mats, mut n_small, mut n_moe, mut inter, mut latent, mut memory_w) = (0, 0, 0, 0, 0, 0);
    // (the pick the latent attention before a layer leaves, for a `shared` one: its shape, and whether it ran in this stage)
    let mut lender: Option<(super::IdxPick, bool)> = None;
    for (l, &(memory, ai)) in at.iter().enumerate() {
        let (ab, fb) = (&m.blocks[ai], &m.blocks[ai + 1]);
        let (a, f) = (&d.blocks[ai], &d.blocks[ai + 1]);
        let mine = (st.layers.0..st.layers.1).contains(&l);
        // (the n-gram memory before the layer's attention, on the stage's layers: its rows of the tables into In through the compressed vocabulary, each table's
        // row normed; its keys' and value's product into Gu; their gated add into the streams. Its small tensors before the layer's own: the vocabulary, the
        // hash's three numbers, the rows' norms, the streams' and the keys' norms, the products' biases, the value's weight, the streams' scales)
        let mut ops: Vec<Op> = Vec::new();
        if let Some(mb) = memory.filter(|_| mine) {
            let (Body::Ngram(n), r) = (&m.blocks[mb].body, &d.blocks[mb]) else { unreachable!("a memory block") };
            let map = one(r, "ngram_map")?;
            let s = n_small;
            let made = [
                (map.clone(), Some(super::SmallForm::TokenMap(n.vocab))),
                (map, Some(super::SmallForm::NgramHash(*n, 0))),
                (String::new(), Some(super::SmallForm::NgramHash(*n, 1))),
                (String::new(), Some(super::SmallForm::NgramHash(*n, 2))),
            ];
            let read = [
                joined(r, "ngram_norm")?,
                joined(r, "norm_in")?,
                joined(r, "norm_key")?,
                joined(r, "kv_bias")?,
                joined(r, "value_gamma")?,
                joined(r, "stream_scale")?,
            ];
            for (name, form) in made.into_iter().chain(read) {
                forms.extend(form.map(|f| (small.len(), f)));
                small.push(name);
            }
            n_small += 10;
            let (table, kv) = (n_mats, n_mats + 1);
            mats.extend([item(vec![one(r, "ngram")?], &shape)?, item(rows_of(r, "kv")?, &shape)?]);
            n_mats += 2;
            tables.push((table, n.table));
            states.push((n.order - 1) * 4);
            let rows = NgramRows {
                table,
                hash: [s + 1, s + 2, s + 3],
                hist: states.len() - 1,
                per: n.heads,
                row: n.dim / ((n.order - 1) * n.heads),
                eos: n.eos,
                order: n.order,
                map: Some(s),
                segments: false,
                norm: Some(s + 4),
                mean: None,
            };
            let normed = NgramNormed { bias: s + 7, gamma: s + 8, scale: s + 9, pad: n.eos };
            ops.extend([
                Op::NgramRows(rows),
                Op::Linear { w: kv, x: Slot::In, y: Slot::Gu, name: "n-gram memory: keys' and value's product" },
                Op::NgramAdd(NgramAdd { q: s + 5, k: s + 6, conv: None, plus_one: false, eps: n.norm.eps, normed: Some(normed) }),
            ]);
            memory_w = memory_w.max(n.dim);
        }
        let Body::Mixer(Mixer::Mla(x)) = &ab.body else {
            return err(format!("{what}: layer {l}'s first block is {:?}, not a latent attention", ab.body));
        };
        // (Mistral Large's forms are the plain residuals' lowering's: refused by their name)
        if let Some(why) = x.plain_only() {
            return err(format!("{what}: layer {l}: {why}"));
        }
        // (the rotary: a table a sort of layer, the kind's base, channels and angles; a text's positions are one, whatever axes the tower's tokens turn by)
        let table = x.rope.as_ref().map(|r| match ropes.iter().position(|t| (t.theta, t.dim, t.pairs) == (r.theta, r.dim, r.freqs)) {
            Some(t) => t,
            None => {
                ropes.push(Rope { theta: r.theta, dim: r.dim, pairs: r.freqs, trig64: false, scaled: None, learned: None });
                ropes.len() - 1
            }
        });
        let kind = crate::runtime::kinds::Mla { rope: x.rope.clone().map(|r| crate::runtime::kinds::Rope { mrope: None, ..r }), ..x.clone() };
        let m0 = n_mats;
        // (pools of tokens give the query's own pool's tokens after the best pools')
        let tail = x.indexer.as_ref().is_some_and(|i| i.block > 1);
        let mut op = MlaOp::of(&kind, MlaIn::Fused { w: m0 }, m0 + 1, m0 + 2, n_small + 5, rings.len(), tail, table)
            .map_err(|e| e.context(format!("{what}: layer {l}")))?;
        // (a shared indexer's picks are the ones the latent attention before it made, of the same pick (its keys the lender's ring), in this stage: Hy4's
        // first release's layers whose `indexer_types` entry is "shared")
        if let (Some(p), Some((q, _))) = (op.lent.as_mut(), &lender) {
            p.keys = q.keys;
        }
        match (&op.lent, &lender) {
            (Some(p), Some((q, here))) if p == q && (*here || !mine) => {}
            (Some(p), Some((q, _))) if p != q => return err(format!("{what}: layer {l} takes picks of {p:?} from a layer whose are {q:?}")),
            (Some(_), Some(_)) => return err(split_apart_picks(l)),
            (Some(_), None) => return err(format!("{what}: layer {l}'s indexer is shared, with no latent attention with an indexer before it")),
            (None, _) => {}
        }
        if let Some(p) = op.indexer.as_ref().map(|x| x.pick.clone()).or(op.lent.clone()) {
            lender = Some((p, mine || lender.as_ref().is_some_and(|x| x.1 && op.lent.is_some())));
        }
        // (the feed-forward: a dense MLP's activation with its SwiGLU limit; None: a block of experts, in a latent of its own projections where it has one)
        let mlp_act = match &fb.body {
            Body::Ffn(Ffn::Mlp(mlp)) => {
                if let Some(why) = mlp.not_run() {
                    return err(format!("{what}: layer {l}'s MLP: {why}"));
                }
                if !mlp.gated || mlp.bias || mlp.act != crate::runtime::kinds::Act::Silu {
                    return err(format!("{what}: layer {l}'s MLP of {mlp:?}, where the executor's is SwiGLU"));
                }
                let rows = shape(&one(f, "gate")?).map(|s| s[0]).ok_or_else(|| Error(format!("{what}: no shape for layer {l}'s MLP gate")))?;
                if inter != 0 && inter != rows {
                    return err(format!("{what}: layer {l}'s MLP of {rows}, where an earlier layer's is {inter}: one width"));
                }
                inter = rows;
                Some(match mlp.clamp {
                    None => Act::SwiGlu { limit: None },
                    Some(Clamp::Gate(x)) => Act::SwiGlu { limit: Some(x) },
                    Some(Clamp::Activated(x)) => Act::SwiGluAfter { limit: x },
                })
            }
            Body::Ffn(Ffn::Moe(e)) => {
                super::experts::cfg_shared(e, h, 0).map_err(|x| x.context(format!("{what}: layer {l}")))?;
                if let Some(lt) = &e.latent {
                    if lt.norm_in.is_some() || lt.expert_norm.is_some() || lt.norm_out.is_some() {
                        return err(format!(
                            "{what}: layer {l}'s experts in a latent of {lt:?}, where the executor's on these streams has its own projections alone"
                        ));
                    }
                    latent = latent.max(lt.dim);
                }
                None
            }
            b => return err(format!("{what}: layer {l}'s feed-forward is {b:?}")),
        };
        if !mine {
            ops_all.push(Vec::new());
            continue;
        }
        for (roles, r) in [(a, "norm_in"), (f, "norm_in"), (a, "hc_fn"), (a, "hc_base"), (a, "hc_scale")] {
            small.push(one(roles, r)?);
        }
        let s0 = n_small;
        n_small += 5;
        let pre = |f: usize, norm: usize| Op::StreamsPre { mix: StreamsMix::Apart { f, base: f + 1, scale: f + 2, magnitude }, norm, round: sp.rounding };
        let post = Op::StreamsPost { round: sp.rounding, gated: false };
        ops.push(pre(s0 + 2, s0));
        // (q_a, the gate where the kind has one, and kv_a one product; q_b; o)
        let fused: Vec<String> = ["q_a"].into_iter().chain(op.gate.then_some("g")).chain(["kv_a"]).map(|r| one(a, r)).collect::<Result<_>>()?;
        mats.extend([padded(fused, &shape, FUSED_ROWS)?, item(vec![one(a, "q_b")?], &shape)?, item(vec![one(a, "o")?], &shape)?]);
        // (the latent's three; the indexer's in the order the operation reads them, `MlaIndexer::at`'s; the sinks)
        let ix: Vec<&str> = match &op.indexer {
            Some(ix) => ["indexer_wq_b", "indexer_wk", "indexer_k_norm"]
                .into_iter()
                .chain(matches!(ix.key, super::mla::KeyNorm::Layer(_)).then_some("indexer_k_norm_bias"))
                .chain(["indexer_weights"])
                .chain(if ix.pooled() { ["indexer_pool_ape", "indexer_pool_gate"].as_slice() } else { &[] }.iter().copied())
                .chain(if ix.groups.is_some() { ["indexer_pool_value", "indexer_pool_norm"].as_slice() } else { &[] }.iter().copied())
                .collect(),
            None => Vec::new(),
        };
        for r in ["q_a_norm", "kv_a_norm", "kv_b"].into_iter().chain(ix).chain(op.sinks.map(|_| "sinks")) {
            small.push(one(a, r)?);
        }
        n_small += op.small_count();
        n_mats += op.mat_count();
        rings.extend(op.rings());
        ops.push(Op::Mla(op));
        // (a block's own norm of its output, in place, before the streams take it)
        let norm_out = |roles: &[(String, Source)], n: Option<Norm>, w: usize| -> Result<Option<(String, Op)>> {
            n.map(|n| Ok((one(roles, "norm_out")?, Op::RmsNorm { x: Slot::O, w, y: Slot::O, weight: NormW::Plain, eps: n.eps }))).transpose()
        };
        if let Some((name, op)) = norm_out(a, ab.norm_out, n_small)? {
            small.push(name);
            ops.push(op);
            n_small += 1;
        }
        for r in ["hc_fn", "hc_base", "hc_scale"] {
            small.push(one(f, r)?);
        }
        ops.extend([post.clone(), pre(n_small, s0 + 1)]);
        n_small += 3;
        if let Some(act) = mlp_act {
            mats.extend([item(vec![one(f, "gate")?, one(f, "up")?], &shape)?, item(vec![one(f, "down")?], &shape)?]);
            ops.extend([
                Op::Linear { w: n_mats, x: Slot::H, y: Slot::Gu, name: "MLP: gate and up product" },
                Op::GatedAct { inter, act },
                Op::Linear { w: n_mats + 1, x: Slot::M, y: Slot::O, name: "MLP: down product" },
            ]);
            n_mats += 2;
        } else {
            ops.push(Op::Moe(MoeOp::of(n_moe)));
            n_moe += 1;
        }
        if let Some((name, op)) = norm_out(f, fb.norm_out, n_small)? {
            small.push(name);
            ops.push(op);
            n_small += 1;
        }
        ops.push(post);
        ops_all.push(ops);
    }
    if st.last {
        // (the hyper-head's weights of the streams and the final norm, into H, which the head reads)
        let extra = |r: &str| match role(&d.extra, r) {
            Some(Source::Tensor(n)) => Ok(n.clone()),
            x => err(format!("{what}: the model's role {r} is {x:?}, where one tensor is")),
        };
        small.extend([extra("out_hc_fn")?, extra("out_hc_base")?, extra("out_hc_scale")?, d.final_norm.clone()]);
        let last = ops_all.last_mut().ok_or_else(|| Error(format!("{what}: no layers")))?;
        last.push(Op::StreamsHead { mix: HeadMix::Weighted([n_small, n_small + 1, n_small + 2]), norm: n_small + 3, round: sp.rounding });
        n_small += 4;
    }
    let e = n_mats;
    let lm = if st.last && d.head.is_some() { e + 1 } else { e };
    mats.push(item(vec![d.embed.clone()], &shape)?);
    if let Some(head) = d.head.as_ref().filter(|_| st.last) {
        mats.push(item(vec![head.clone()], &shape)?);
    }
    if (mats.len(), small.len()) != (lm + 1, n_small) {
        return err(format!("{what}: {} matrices and {} small tensors named, where its operations index {} and {n_small}", mats.len(), small.len(), lm + 1));
    }
    let mut widths = [0usize; SLOTS];
    // (the experts' latent of their own projections: its input and its sum, `Dyn::moe`'s; the n-gram memory's rows in In and its products in Gu, which the
    // dense MLP's gate and up share)
    let memory_gu = if memory_w > 0 { 5 * h } else { 0 };
    for (s, w) in [
        (Slot::X, h),
        (Slot::S, HC_N * h),
        (Slot::H, h),
        (Slot::O, h),
        (Slot::Gu, (2 * inter).max(memory_gu)),
        (Slot::M, inter),
        (Slot::Mix, latent),
        (Slot::Xc, latent),
        (Slot::In, memory_w),
    ] {
        widths[s as usize] = w;
    }
    pack_ends(ModelDesc {
        family: "Hunyuan",
        hidden: h,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        first: Op::Streams,
        layers: ops_all,
        states,
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed: e,
        lm,
        softcap: 0.0,
        eos,
        post: None,
        v4: None,
        hc: (sp.eps, 0),
        logit_mult: 0.0,
        host: super::tables::held(m, e, lm, &tables),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// `d` with no tensor named (its operations, slots, rings and states alone): what a family's own description of it says, which names none.
pub(crate) fn nameless(d: &ModelDesc) -> ModelDesc {
    ModelDesc { mats: Vec::new(), small: Vec::new(), forms: Vec::new(), ..d.clone() }
}

/// A fused product's rows (several tensors' stacked) are padded with zero rows to a multiple of this: 64 a GPU in groups of up to 8.
pub(crate) const FUSED_ROWS: usize = 512;

/// A fused product's rows (several tensors' stacked): padded with zero rows to a multiple of `FUSED_ROWS`.
pub(crate) fn fused(rows: usize) -> usize {
    rows.div_ceil(FUSED_ROWS) * FUSED_ROWS
}

/// `members` stacked by rows (`item`), then zero rows to a multiple of `to` rows (`weights::ZERO_ROWS`): a fused product whose parts' rows the library does not
/// pack as they are, and that a group of GPUs slices in 64s whatever the group. No product reads the zero rows.
fn padded(members: Vec<String>, shape: Shape, to: usize) -> Result<Item> {
    let mut it = item(members, shape)?;
    it.rows = it.rows.div_ceil(to) * to;
    it.members.push(crate::weights::ZERO_ROWS.to_string());
    Ok(it)
}

/// The logits' width and the entries the head never writes of a vocabulary of `vocab` entries, of which the description says the head writes none of
/// `masked`: the vocabulary itself where its rows pack (a multiple of 64), else the next 64 with the entries past the vocabulary masked too. Every
/// lowering's embedding and head are tables of the vocabulary's rows, and the library packs a matrix whose rows are a multiple of 64: one of other rows was
/// held as saved, and no operation reads an embedding held so ("the embedding is not packed": MiniCPM-V 4.7's 248,094 on the Qwen3.5 layout, Aion 1.0's
/// 200,029, Domyn Edge's 115,272, Granite Docling's 133,800 and Granite Speech's 100,353 on the dense lowering). A description's own masked entries that end
/// before such a vocabulary's last would be two ranges, which no release has: refused in words.
pub(crate) fn packed_vocab(vocab: usize, masked: Option<(u32, u32)>) -> Result<(usize, Option<(u32, u32)>)> {
    let to = vocab.next_multiple_of(64);
    match masked {
        _ if to == vocab => Ok((vocab, masked)),
        None => Ok((to, Some((vocab as u32, to as u32)))),
        Some((from, end)) if end as usize == vocab => Ok((to, Some((from, to as u32)))),
        Some((from, end)) => err(format!(
            "a vocabulary of {vocab} entries, which the library packs as {to}, whose head writes none of {from}..{end}: two ranges of entries never written"
        )),
    }
}

/// `d` with its ends packed (`packed_vocab`): where its vocabulary's rows do not pack, the embedding and the head it names (each one tensor of the
/// vocabulary's rows; a table on the host too, whose rows past its tensor's are zeros) are their tensors and zero rows to the next 64 (`weights::ZERO_ROWS`),
/// the logits are that wide, and the entries past the vocabulary are masked, so none is ever a token. A description that names no tensor (a family's own, which
/// its lowering is held to: `agree`; a plan's, `lower_comp`) has the width and the mask alone. A vocabulary that packs is as it was. What every lowering
/// returns.
pub(crate) fn pack_ends(mut d: ModelDesc) -> Result<ModelDesc> {
    let was = d.vocab;
    let (vocab, masked) = packed_vocab(was, d.masked).map_err(|e| e.context(d.family))?;
    if vocab == was {
        return Ok(d);
    }
    for k in [Some(d.embed), (d.lm != d.embed).then_some(d.lm)].into_iter().flatten() {
        let Some(it) = d.mats.get_mut(k) else { continue };
        if it.rows == was && it.members.len() == 1 && it.members[0] != crate::weights::ZERO_ROWS {
            it.rows = vocab;
            it.members.push(crate::weights::ZERO_ROWS.to_string());
        }
    }
    (d.vocab, d.masked) = (vocab, masked);
    Ok(d)
}

/// Kimi-K3: Kimi delta attention (its forget gate bounded) or gated NoPE latent attention (its block's), a dense MLP in the first layers and latent experts with
/// shared ones in the rest (their block's), every block's input a depth mix over the groups of layers before it; SiTU. `w32` the delta layers' dtypes as the
/// checkpoint holds them, `early` whether the cached experts are guessed ahead. Every matrix and small tensor the operations use is named from the
/// description's roles (`kimi_names`); the blocks of experts are read apart, in the layers' order.
pub fn kimi(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage, w32: &[(bool, bool)], early: bool) -> Result<ModelDesc> {
    super::split::runs(d)?;
    use super::kimi::{kimi_desc, KimiDims, KimiLayer};
    use crate::runtime::kinds::{Act, Decay, Residual};
    let m = &d.desc;
    if m.blocks.len() % 2 != 0 {
        return err(format!("Kimi-K3: {} blocks, where each layer is a mixer block and a feed-forward block", m.blocks.len()));
    }
    let layers = m.blocks.len() / 2;
    let shape0 = |n: &str| d.shapes.get(n).map(|s| s[0]).ok_or_else(|| Error(format!("Kimi-K3: no shape for {n}")));
    let tensor = |b: usize, r: &str| match role(&d.blocks[b], r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("Kimi-K3: block {b}'s {r} is {x:?}")),
    };
    let (mut qd, mut nh, mut kd, mut bound) = (0, 0, 0, 0.0);
    let (mut inter, mut situ, mut moe_rows, mut mla, mut mla_ix) = (0, (0.0, 0.0), 0, None, None);
    let (mut ls, mut starts) = (Vec::with_capacity(layers), Vec::with_capacity(layers));
    for l in 0..layers {
        let (mx, ff) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        match (&mx.residual, &ff.residual) {
            (Residual::DepthMix(a), Residual::DepthMix(b)) if !b.starts => starts.push(a.starts),
            r => return err(format!("Kimi-K3: layer {l}'s residuals are {r:?}, not the depth mix")),
        }
        let kda = match &mx.body {
            Body::Mixer(Mixer::Linear(x)) => {
                let &Decay::Bounded(b) = &x.decay else {
                    return err(format!("Kimi delta attention with a forget gate of {:?}: this engine runs the bounded gate", x.decay));
                };
                (qd, nh, kd, bound) = (x.k_heads * x.k_dim, x.k_heads, x.k_dim, b);
                let fa = shape0(&tensor(2 * l, "decay_a")?)?;
                if fa != kd {
                    return err(format!("Kimi-K3: a forget gate of rank {fa}, where the delta heads are {kd}: this engine runs the rank of a head"));
                }
                true
            }
            Body::Mixer(Mixer::Mla(x)) => {
                // (q_a, the gate and kv_a one product; with the newer config's indexer on the layers it names)
                if let Some(why) = x.plain_only() {
                    return err(why);
                }
                let op = super::mla::MlaOp::of(x, super::mla::MlaIn::Fused { w: 0 }, 0, 0, 0, 0, false, None)?;
                if x.indexer.is_some() {
                    mla_ix = Some(op);
                } else {
                    mla = Some(op);
                }
                false
            }
            b => return err(format!("Kimi-K3: layer {l}'s mixer is {b:?}")),
        };
        let moe = match &ff.body {
            Body::Ffn(Ffn::Mlp(mlp)) => {
                inter = shape0(&tensor(2 * l + 1, "gate")?)?;
                let &Act::Situ { beta, linear } = &mlp.act else { return err(format!("Kimi-K3: layer {l}'s MLP is {:?}, not SiTU", mlp.act)) };
                situ = (beta, linear);
                false
            }
            Body::Ffn(Ffn::Moe(e)) => {
                let lat = e.latent.as_ref().map(|x| x.dim).ok_or_else(|| Error("Kimi-K3: experts without a latent".into()))?;
                let shared = if e.shared.is_some() { shape0(&tensor(2 * l + 1, "shared_gate")?)? } else { 0 };
                moe_rows = lat + 2 * shared;
                true
            }
            b => return err(format!("Kimi-K3: layer {l}'s feed-forward is {b:?}")),
        };
        let ix = matches!(&mx.body, Body::Mixer(Mixer::Mla(x)) if x.indexer.is_some());
        ls.push(KimiLayer { kda, moe, w32: w32.get(l).copied().unwrap_or_default(), ix });
    }
    let eps = m.blocks.first().map_or(1e-6, |b| b.norm_in.eps);
    let mut out =
        kimi_desc(&KimiDims { h: m.hidden, qd, nh, kd, bound, inter, situ, eps, moe_rows, mla, mla_ix }, &ls, &starts, st, early, m.vocab, max_pos, eos);
    (out.mats, out.small, out.forms) = kimi_names(d, st)?;
    pack_ends(out)
}

/// Kimi-K3's tensors for stage `st`, in the order its operations index them (`dynamic::kimi::kimi_desc`), sized by the description's shapes. Small tensors: each
/// layer's input and post-attention norms, its two depth mixes' norms and projections; then a delta layer's three convolutions as one (`SmallForm::Joined`),
/// A_log, dt_bias and the gated norm, or a latent layer's two norms, kv_b as saved (the absorbed form multiplies by its rows) and its indexer's (the queries'
/// and the keys' products, the keys' norm, its bias where a LayerNorm, the heads' weights); the last stage's output mix's norm and projection and the final
/// norm. Matrices: a delta layer's one product (q, k, v, the full-rank gate, the forget gate's first product and beta, zero rows to 512s), o and the forget
/// gate's second product; a latent layer's one product (q_a, the gate, kv_a, padded alike), q_b and o; a dense MLP's gate and up (padded alike) and down;
/// then the embedding and the head. A layer's experts are its block's, not among them.
#[allow(clippy::type_complexity)]
fn kimi_names(d: &Described, st: &super::Stage) -> Result<(Vec<Item>, Vec<String>, Vec<(usize, super::SmallForm)>)> {
    use crate::runtime::kinds::{IndexForm, NormKind};
    let m = &d.desc;
    let shape = |n: &str| d.shapes.get(n).cloned();
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("Kimi-K3: the role {r} is {x:?}, where one tensor is")),
    };
    let fused =
        |roles: &[(String, Source)], rs: &[&str]| -> Result<Item> { padded(rs.iter().map(|r| one(roles, r)).collect::<Result<_>>()?, &shape, FUSED_ROWS) };
    let (mut mats, mut small, mut forms) = (Vec::new(), Vec::new(), Vec::new());
    for l in st.layers.0..st.layers.1 {
        let (a, f) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        for (roles, r) in [(a, "norm_in"), (f, "norm_in"), (a, "mix_norm"), (a, "mix_proj"), (f, "mix_norm"), (f, "mix_proj")] {
            small.push(one(roles, r)?);
        }
        match &m.blocks[2 * l].body {
            Body::Mixer(Mixer::Linear(_)) => {
                mats.extend([
                    fused(a, &["q", "k", "v", "gate", "decay_a", "beta"])?,
                    item(vec![one(a, "o")?], &shape)?,
                    item(vec![one(a, "decay_b")?], &shape)?,
                ]);
                let conv = match role(a, "conv") {
                    Some(Source::Rows(v)) => v.join("|"),
                    x => return err(format!("Kimi-K3: layer {l}'s convolutions are {x:?}, where the three are")),
                };
                forms.push((small.len(), super::SmallForm::Joined));
                small.push(conv);
                for r in ["a_log", "dt_bias", "norm"] {
                    small.push(one(a, r)?);
                }
            }
            Body::Mixer(Mixer::Mla(x)) => {
                mats.extend([fused(a, &["q_a", "g", "kv_a"])?, item(vec![one(a, "q_b")?], &shape)?, item(vec![one(a, "o")?], &shape)?]);
                for r in ["q_a_norm", "kv_a_norm", "kv_b"] {
                    small.push(one(a, r)?);
                }
                if let Some(ix) = &x.indexer {
                    let layer = matches!(ix.form, IndexForm::Gated { key } if key.kind == NormKind::Layer);
                    for r in
                        ["indexer_wq_b", "indexer_wk", "indexer_k_norm"].into_iter().chain(layer.then_some("indexer_k_norm_bias")).chain(["indexer_weights"])
                    {
                        small.push(one(a, r)?);
                    }
                }
            }
            b => return err(format!("Kimi-K3: layer {l}'s mixer is {b:?}")),
        }
        if let Body::Ffn(Ffn::Mlp(_)) = &m.blocks[2 * l + 1].body {
            mats.extend([fused(f, &["gate", "up"])?, item(vec![one(f, "down")?], &shape)?]);
        }
    }
    if st.last {
        small.extend([one(&d.extra, "out_mix_norm")?, one(&d.extra, "out_mix_proj")?, d.final_norm.clone()]);
    }
    mats.push(item(vec![d.embed.clone()], &shape)?);
    mats.push(item(vec![d.head.clone().unwrap_or_else(|| d.embed.clone())], &shape)?);
    Ok((mats, small, forms))
}

/// The name of `depth_gated`'s model in its refusals and its description.
pub(crate) const DEPTH_GATED: &str = "a delta and gated attention model on the depth mix";

/// The Kimi delta attention or a gated full attention, then a block of experts, every block's input the depth mix over the groups of layers before it
/// (AliceAI's layout: the Qwen3.5 layout's attention and experts, Kimi-K3's residual). A delta layer is the delta attention's operations with each gate two
/// products (`dynamic::glm::kda_ops`: q, k and v one product, the forget gate's and the output gate's two each, beta), its forget gate bounded or not
/// (`kda_bound`); a full layer the attention kind's (heads of 256, the gate's rows in the queries' product, the rotary's table). The depth mix is Kimi-K3's
/// operation, its norm the block's: a weight added to one where the norm's is (`DepthMixOp::plus1`). A first layer's attention with no mix of its own
/// (AliceAI's, which reads the embedding) takes its norm's weight in the mix's two places: with no group closed the mix is the embedding, whatever scores
/// it. Small tensors, in the order the operations index them: a layer's two norms, its attention's mix's norm weight and projection (where it has them),
/// its experts' mix's; a delta layer's three convolutions as one (`SmallForm::Joined`), A_log, dt_bias and gated norm, or a full layer's queries' and
/// keys' norms; the last stage's output mix's two and the final norm. Matrices: a delta layer's seven, a full layer's two; the embedding, then the head
/// where it is not the embedding. A layer's experts are its block's (`dynamic::experts`).
pub fn depth_gated(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage) -> Result<ModelDesc> {
    super::split::runs(d)?;
    use super::DepthMixOp;
    use crate::kern::GM_D;
    use crate::runtime::kinds::{Act, Collapse, LinearKind, Norm, NormKind, NormWeight, Residual, Rounding};
    let what = DEPTH_GATED;
    let m = &d.desc;
    let h = m.hidden;
    if m.blocks.len() % 2 != 0 || m.blocks.is_empty() {
        return err(format!("{what}: {} blocks, where each layer is a mixer block and a block of experts", m.blocks.len()));
    }
    let layers = m.blocks.len() / 2;
    if m.head.collapse != Collapse::DepthMix
        || m.head.softcap.is_some()
        || m.head.scale != 1.0
        || m.head.correction
        || m.embed.streams != 1
        || m.embed.scale != 1.0
        || m.embed.norm.is_some()
    {
        return err(format!(
            "{what}: a head of {:?} over {} streams, where the depth mix of every source is normed into the head's product",
            m.head, m.embed.streams
        ));
    }
    // (the blocks' norm: an RMS norm of one epsilon, its weight as it is and rounded twice (KimiRMSNorm) or added to one and rounded once)
    let n0 = m.final_norm;
    let plus1 = match (n0.kind, n0.weight, n0.rounding) {
        (NormKind::Rms, NormWeight::PlusOne, Rounding::F32 | Rounding::Once) => true,
        (NormKind::Rms, NormWeight::Plain, Rounding::Twice) => false,
        _ => return err(format!("{what}: norms of {n0:?}, where the depth mix's norm is an RMS norm times its weight, rounded twice, or times one plus it")),
    };
    let same = |n: &Norm| (n.kind, n.weight, n.eps) == (n0.kind, n0.weight, n0.eps);
    if let Some(b) = m.blocks.iter().position(|b| !same(&b.norm_in) || b.norm_out.is_some()) {
        return err(format!(
            "{what}: block {b}'s norms are {:?} and {:?}, where every block has the model's one norm before it",
            m.blocks[b].norm_in, m.blocks[b].norm_out
        ));
    }
    let eps = n0.eps;
    let shape = |n: &str| d.shapes.get(n).cloned();
    let one = |roles: &[(String, Source)], r: &str| match role(roles, r) {
        Some(Source::Tensor(n)) => Ok(n.clone()),
        x => err(format!("{what}: the role {r} is {x:?}, where one tensor is")),
    };
    let rows = |n: &str| d.shapes.get(n).map(|s| s[0]).ok_or_else(|| Error(format!("{what}: no shape for {n}")));
    let (mut lin, mut att) = (None, None);
    let mut starts = Vec::with_capacity(layers);
    for l in 0..layers {
        let (mx, ff) = (&m.blocks[2 * l], &m.blocks[2 * l + 1]);
        match (&mx.residual, &ff.residual) {
            (Residual::DepthMix(a), Residual::DepthMix(b)) if !b.starts => starts.push(a.starts),
            r => return err(format!("{what}: layer {l}'s residuals are {r:?}, not the depth mix")),
        }
        match &mx.body {
            Body::Mixer(Mixer::Linear(x)) => {
                // (the forms kernels/glm.cu's delta rule takes: a decay a key channel; heads of 128 for q, k and v alike; convolutions of 4 taps; the gated
                // norm at the model's epsilon under a sigmoid; each gate's first product of a head's rank)
                if x.kind != LinearKind::KimiDelta || x.k_dim != GM_D || x.v_dim != GM_D || x.k_heads != x.v_heads || x.k_heads == 0 {
                    return err(format!(
                        "{what}: layer {l}'s linear attention of {:?} with {} key heads of {} and {} value heads of {}: this engine runs the Kimi delta attention                          with heads of {GM_D}, as many for the values as for the keys",
                        x.kind, x.k_heads, x.k_dim, x.v_heads, x.v_dim
                    ));
                }
                if x.conv != 4 || x.gate_act != Act::Sigmoid || x.norm_eps != eps {
                    return err(format!(
                        "{what}: layer {l}'s Kimi delta attention with convolutions of {} taps and an output norm at {} under {:?}: this engine runs 4 taps and                          the norm at the model's epsilon ({eps}) under a sigmoid",
                        x.conv, x.norm_eps, x.gate_act
                    ));
                }
                for r in ["decay_a", "gate_a"] {
                    let rank = rows(&one(&d.blocks[2 * l], r)?)?;
                    if rank != GM_D {
                        return err(format!("{what}: layer {l}'s {r} of rank {rank}, where the delta heads are {GM_D}: this engine runs the rank of a head"));
                    }
                }
                if lin.is_some_and(|y: &crate::runtime::kinds::Linear| y != x) {
                    return err(format!("{what}: layer {l}'s Kimi delta attention is {x:?}, another than an earlier layer's"));
                }
                lin = Some(x);
            }
            Body::Mixer(Mixer::Attention(a)) => {
                if att.is_some_and(|y: &crate::runtime::kinds::Attn| y != a) {
                    return err(format!("{what}: layer {l}'s attention is {a:?}, another than an earlier layer's"));
                }
                att = Some(a);
            }
            b => return err(format!("{what}: layer {l}'s mixer is {b:?}, not the Kimi delta attention or an attention")),
        }
        match &ff.body {
            Body::Ffn(Ffn::Moe(e)) if e.latent.is_none() => {
                super::experts::cfg(e, h, 0).map_err(|x| x.context(format!("{what}: layer {l}")))?;
            }
            b => return err(format!("{what}: layer {l}'s feed-forward is {b:?}, not a mixture of experts on the model's width")),
        }
    }
    let groups = starts.iter().filter(|&&s| s).count();
    if !starts[0] || groups > 15 {
        return err(format!(
            "{what}: {groups} groups of layers, the first layer opening one or not ({}): the depth mix takes up to 15, from the first layer",
            starts[0]
        ));
    }
    let (nh, qd, bound) = match lin {
        Some(x) => (x.k_heads, x.k_heads * GM_D, kda_bound(x.decay)?),
        None => (0, 0, 0.0),
    };
    // (the attention's products and rotary: heads of 256 in a ring of keys and values, the plain rotary's table)
    let (mut ropes, mut q_w, mut full_w) = (Vec::new(), 0, 0);
    if let Some(a) = att {
        let rope = a.rope.as_ref().ok_or_else(|| Error(format!("{what}: attention with no rotary")))?;
        if a.head_dim != 256 || rope.not_plain().is_some() || rope.mrope.is_some() {
            return err(format!("{what}: attention heads of {} with a rotary of {rope:?}: this engine runs heads of 256 and the plain rotary", a.head_dim));
        }
        ropes.push(Rope { theta: rope.theta, dim: 2 * rope.freqs, pairs: rope.freqs, trig64: false, scaled: None, learned: None });
        (q_w, full_w) = (a.heads * 256, AttnOp::of(a, Slot::Mix, 0, Some(0), Some((0, 0)))?.stride);
    }
    let (mut mats, mut small, mut forms) = (Vec::new(), Vec::<String>::new(), Vec::new());
    let (mut n_moe, mut states, mut rings, mut ops_all) = (0, Vec::new(), Vec::new(), Vec::with_capacity(layers));
    for l in 0..layers {
        // (the depth mix's groups closed before this layer: a group closes where the next one's first layer starts)
        let before = starts[..l].iter().filter(|&&s| s).count();
        if !(st.layers.0..st.layers.1).contains(&l) {
            ops_all.push(Vec::new());
            continue;
        }
        let (a, f) = (&d.blocks[2 * l], &d.blocks[2 * l + 1]);
        let (in_n, post_n) = (small.len(), small.len() + 1);
        small.extend([one(a, "norm_in")?, one(f, "norm_in")?]);
        // (a layer whose attention has no mix: the first, which reads the embedding before any group closes)
        let (an, ap) = match (role(a, "mix_norm"), role(a, "mix_proj")) {
            (None, None) if before == 0 && starts[l] => (in_n, in_n),
            (None, None) => return err(format!("{what}: layer {l}'s attention has no mix, after a group of layers closed")),
            _ => {
                small.extend([one(a, "mix_norm")?, one(a, "mix_proj")?]);
                (small.len() - 2, small.len() - 1)
            }
        };
        let (mn, mp) = (small.len(), small.len() + 1);
        small.extend([one(f, "mix_norm")?, one(f, "mix_proj")?]);
        let nb = before + usize::from(starts[l]);
        let mix = |add: bool, nb: usize, w_n: usize, w_p: usize, push: Option<usize>, w: usize| {
            Op::DepthMix(DepthMixOp { add, nb, w_n, w_p, push, w, eps, plus1, normed: false })
        };
        let mut ops = vec![mix(l > st.layers.0, before, an, ap, starts[l].then_some(before), in_n)];
        let m0 = mats.len();
        match &m.blocks[2 * l].body {
            Body::Mixer(Mixer::Linear(_)) => {
                mats.extend([
                    item(vec![one(a, "q")?, one(a, "k")?, one(a, "v")?], &shape)?,
                    item(vec![one(a, "o")?], &shape)?,
                    item(vec![one(a, "decay_a")?], &shape)?,
                    item(vec![one(a, "decay_b")?], &shape)?,
                    item(vec![one(a, "gate_a")?], &shape)?,
                    item(vec![one(a, "gate_b")?], &shape)?,
                    item(vec![one(a, "beta")?], &shape)?,
                ]);
                let conv = match role(a, "conv") {
                    Some(Source::Rows(v)) => v.join("|"),
                    x => return err(format!("{what}: layer {l}'s convolutions are {x:?}, where the three are")),
                };
                let s0 = small.len();
                forms.push((s0, super::SmallForm::Joined));
                small.push(conv);
                for r in ["a_log", "dt_bias", "norm"] {
                    small.push(one(a, r)?);
                }
                let (conv, ssm) = (states.len(), states.len() + 1);
                states.push(3 * 3 * qd * 2);
                states.push(nh * GM_D * GM_D * 4);
                ops.extend(super::glm::kda_ops(m0, s0, conv, ssm, qd, nh, bound));
            }
            Body::Mixer(Mixer::Attention(x)) => {
                mats.extend([item(vec![one(a, "q")?, one(a, "k")?, one(a, "v")?], &shape)?, item(vec![one(a, "o")?], &shape)?]);
                let s0 = small.len();
                small.extend([one(a, "q_norm")?, one(a, "k_norm")?]);
                let ring = rings.len();
                rings.push(Ring::kv(256, x.kv_heads, 0));
                let op = AttnOp::of(x, Slot::Mix, ring, Some(0), Some((s0, s0 + 1)))?;
                if op.stride != mats[m0].rows {
                    return err(format!("{what}: layer {l}'s attention product of {} rows where its attention reads {}", mats[m0].rows, op.stride));
                }
                ops.extend([
                    Op::Linear { w: m0, x: Slot::H, y: Slot::Mix, name: "attention: qkv product" },
                    Op::Attn(op),
                    Op::Linear { w: m0 + 1, x: Slot::Att, y: Slot::O, name: "attention: o product" },
                ]);
            }
            b => return err(format!("{what}: layer {l}'s mixer is {b:?}")),
        }
        // (the experts read the mix of the groups, this layer's attention in the partial sum, normed; their sum is the layer's second add)
        ops.extend([mix(true, nb, mn, mp, None, post_n), Op::Moe(MoeOp::of(n_moe))]);
        n_moe += 1;
        if l + 1 == st.layers.1 && !st.last {
            ops.push(Op::Add { x: Slot::O });
        }
        ops_all.push(ops);
    }
    if st.last {
        let n = small.len();
        small.extend([one(&d.extra, "out_mix_norm")?, one(&d.extra, "out_mix_proj")?, d.final_norm.clone()]);
        let last = ops_all.last_mut().ok_or_else(|| Error(format!("{what}: no layers")))?;
        last.push(Op::DepthMix(DepthMixOp { add: st.layers.1 > st.layers.0, nb: groups, w_n: n, w_p: n + 1, push: None, w: n + 2, eps, plus1, normed: false }));
    }
    let e = mats.len();
    mats.push(item(vec![d.embed.clone()], &shape)?);
    let lm = match &d.head {
        Some(head) => {
            mats.push(item(vec![head.clone()], &shape)?);
            e + 1
        }
        None => e,
    };
    let mut widths = [0usize; SLOTS];
    for (s, w) in [
        (Slot::X, h),
        (Slot::H, h),
        (Slot::O, h),
        (Slot::Blk, groups * h),
        (Slot::Mix, (3 * qd).max(full_w).max(h)),
        (Slot::Xc, (3 * qd).max(h)),
        (Slot::Proj, GM_D),
        (Slot::Qo, qd.max(q_w)),
        (Slot::Iq, qd),
        (Slot::Ba, nh.max(8)),
        (Slot::Core, qd),
        (Slot::Att, qd.max(q_w)),
    ] {
        widths[s as usize] = w;
    }
    pack_ends(ModelDesc {
        family: what,
        hidden: h,
        vocab: m.vocab,
        eps,
        max_pos,
        widths,
        mats,
        small,
        forms,
        ropes,
        rings,
        first: Op::Nop,
        layers: ops_all,
        states,
        final_norm: None,
        decoded: false,
        few_rows_as_before: false,
        embed: e,
        lm,
        softcap: 0.0,
        eos,
        post: None,
        v4: None,
        hc: (0.0, 0),
        logit_mult: 0.0,
        host: Vec::new(),
        context: Vec::new(),
        stored: Default::default(),
        correction: None,
        logit_chan: None,
        masked: None,
        blocks: None,
    })
}

/// A model of compressed attention layers (DeepSeek-V4's and V4.1's forms of the kind; `lower_comp::lower`, which gives its loader's plan too). `vo` what the level and
/// the switches make of its products and caches.
pub fn deepseek_v4(d: &Described, eos: Vec<i64>, max_pos: usize, st: &super::Stage, vo: &super::deepseek_v4::V4Opts) -> Result<ModelDesc> {
    super::lower_comp::lower(d, eos, max_pos, st, vo).map(|x| x.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tensors' shapes and the config of a header fixture (tests/fixtures/headers: the Hub's safetensors headers).
    fn header(name: &str) -> (String, std::collections::HashMap<String, Vec<usize>>) {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers").join(name);
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let mut shapes = std::collections::HashMap::new();
        for g in h["groups"].as_array().unwrap() {
            let mask = g["mask"].as_str().unwrap();
            let dims: Vec<usize> = g["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let layers: Vec<String> = g["layers"].as_array().unwrap().iter().map(|l| l.as_u64().unwrap().to_string()).collect();
            let ls = if mask.contains("{L}") { layers } else { vec![String::new()] };
            for l in &ls {
                shapes.insert(mask.replace("{L}", l), dims.clone());
            }
        }
        (h["config"].as_str().unwrap().to_string(), shapes)
    }

    /// Qwen3.5's layout lowered from each dense release's config (Qwen3.5 2B to 27B, Qwen3.6-27B, Qwen3.8-27B: those of 256-wide heads the executor runs), whole and
    /// as a split's stages, is the executor's own description of it.
    #[test]
    fn qwen35_lowered_is_the_executors_own_description() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35_configs.json");
        let all: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let mut seen = 0;
        for (repo, cfg) in all.as_object().unwrap() {
            // (the mixtures of experts are refused by the family's reader: lowered from their kinds alone, with no description of the reader's to hold them to)
            let Ok(c) = crate::qwen35::Config35::parse(&cfg.to_string(), repo, None) else { continue };
            if c.head_dim != 256 {
                continue;
            }
            let kinds = crate::runtime::describe::describe(cfg).unwrap();
            for st in [
                super::super::Stage::whole(c.layers),
                super::super::Stage { layers: (0, c.layers / 2), first: true, last: false },
                super::super::Stage { layers: (c.layers / 2, c.layers), first: false, last: true },
            ] {
                let own = super::super::qwen35::describe(&c, &st).unwrap();
                let lowered = qwen35(&kinds, c.eos.clone(), c.max_pos, &st).unwrap_or_else(|e| panic!("{repo}: {}", e.msg));
                let (a, b) = (format!("{own:#?}"), format!("{lowered:#?}"));
                if a != b {
                    let first = a.lines().zip(b.lines()).enumerate().find(|(_, (x, y))| x != y);
                    panic!("{repo}: the lowered description differs at line {first:?}");
                }
            }
            seen += 1;
        }
        assert!(seen >= 4, "{seen} releases lowered");
    }

    /// A config whose linear attention has value heads that do not share its key heads evenly, or none, is refused by name with nothing run.
    #[test]
    fn value_heads_that_do_not_share_the_key_heads_are_refused() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35_configs.json");
        let all: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let (repo, c, cfg) = all
            .as_object()
            .unwrap()
            .iter()
            .find_map(|(repo, cfg)| Some((repo, crate::qwen35::Config35::parse(&cfg.to_string(), repo, None).ok().filter(|c| c.head_dim == 256)?, cfg)))
            .expect("a release of the layout");
        let mut kinds = crate::runtime::describe::describe(cfg).unwrap();
        let whole = super::super::Stage::whole(c.layers);
        assert!(qwen35(&kinds, c.eos.clone(), c.max_pos, &whole).is_ok(), "{repo}");
        for (k, v) in [(16, 24), (16, 0), (0, 32), (32, 16)] {
            for b in kinds.desc.blocks.iter_mut() {
                if let Body::Mixer(Mixer::Linear(l)) = &mut b.body {
                    (l.k_heads, l.v_heads) = (k, v);
                }
            }
            let e = qwen35(&kinds, c.eos.clone(), c.max_pos, &whole).unwrap_err().msg;
            assert!(e.contains(&format!("{v} linear-attention value heads to {k} key heads")), "{e}");
        }
    }

    /// The random Qwen3.5 the logits checks run lowers to the executor's own description of it too.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_qwen35_lowers_as_its_own_description() {
        let dir = std::env::temp_dir().join(format!("glyd-lower-q35-{}", std::process::id()));
        crate::logits::qwen35_random(&dir).unwrap();
        let c = crate::qwen35::Config35::load(&dir).unwrap();
        let st = super::super::Stage::whole(c.layers);
        let (own, lowered) =
            (super::super::qwen35::describe(&c, &st).unwrap(), super::super::qwen35::lowered(&dir, &c, &st).unwrap_or_else(|e| panic!("{}", e.msg)));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(format!("{own:#?}"), format!("{lowered:#?}"));
    }

    /// MiniCPM-V's small model (the logits checks' random one, MiniCPM-OCR's wrapper over the Qwen3.5 layout): the dense layout's reader takes its wrapper,
    /// its text model under `model.language_model.`, and its lowering is the executor's own description of it, as the Qwen3.5 layout's is. The description
    /// reads every tensor of the checkpoint but the tower's and the merger's, which it leaves by name, and the lowering names exactly what it reads.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_minicpm_lowers_as_its_text_model() {
        let dir = std::env::temp_dir().join(format!("glyd-lower-minicpm-{}", std::process::id()));
        crate::logits::minicpm_random(&dir).unwrap();
        let c = crate::qwen35::Config35::load(&dir).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((c.prefix, c.layers, c.tie), ("model.language_model.", 4, true));
        let st = super::super::Stage::whole(c.layers);
        let (own, lowered) =
            (super::super::qwen35::describe(&c, &st).unwrap(), super::super::qwen35::lowered(&dir, &c, &st).unwrap_or_else(|e| panic!("{}", e.msg)));
        assert_eq!(format!("{own:#?}"), format!("{lowered:#?}"));
        let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let have: std::collections::BTreeSet<String> = ck.names().map(str::to_string).collect();
        drop(ck);
        let _ = std::fs::remove_dir_all(&dir);
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        let left: Vec<&String> = have.iter().filter(|n| !kinds.names().contains(*n)).collect();
        assert_eq!(left, ["model.merger.mlp.0.linear_2.weight", "model.vision_tower.post_layernorm.weight"]);
        let named: std::collections::BTreeSet<String> =
            lowered.mats.iter().flat_map(|it| it.members.iter()).chain(&lowered.small).filter(|n| !n.is_empty()).cloned().collect();
        assert_eq!(named, kinds.names());
    }

    /// Nemotron-H lowered from Nemotron 3 Super's released config and from the mixture-of-experts toy's, whole and as a split's stages, is the executor's own
    /// description of it with its names left out, and names only the description's tensors.
    #[test]
    fn nemotron_lowered_is_the_executors_own_description() {
        for f in ["nemotron_h_config.json", "nemotron_h_moetoy_config.json"] {
            let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f);
            let text = std::fs::read_to_string(p).unwrap();
            let c = crate::nemotron::ConfigNemotronH::parse(&text, f, None).unwrap();
            let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
            let half = c.layers / 2;
            for st in [
                super::super::Stage::whole(c.layers),
                super::super::Stage { layers: (0, half), first: true, last: false },
                super::super::Stage { layers: (half, c.layers), first: false, last: true },
            ] {
                let (own, lowered) = match super::super::nemotron::describe(&c, &st) {
                    // (a shape the executor does not run is refused alike)
                    Err(e) => {
                        assert!(
                            nemotron(&kinds, c.eos.clone(), c.max_pos, &st).is_err(),
                            "{f}: refused by the executor's own ({}), not by the lowering",
                            e.msg
                        );
                        continue;
                    }
                    Ok(own) => (own, nemotron(&kinds, c.eos.clone(), c.max_pos, &st).unwrap_or_else(|e| panic!("{f}: {}", e.msg))),
                };
                // (every tensor it names is the description's)
                let names = kinds.names();
                assert_eq!(super::super::unnamed(&lowered), None, "{f}");
                assert!(lowered.mats.iter().flat_map(|it| &it.members).chain(&lowered.small).all(|m| names.contains(m)), "{f}");
                let (a, b) = (format!("{own:#?}"), format!("{:#?}", nameless(&lowered)));
                if a != b {
                    let first = a.lines().zip(b.lines()).enumerate().find(|(_, (x, y))| x != y);
                    panic!("{f}: the lowered description differs at line {first:?}");
                }
            }
        }
    }

    /// A config.json whose layer kinds and family reader would describe different models is not loaded: here the builder made to see another MLP width than the
    /// reader (as a config the two read differently would), and the difference is named.
    #[test]
    fn two_readings_that_differ_are_not_loaded() {
        let (text, _) = header("gemma-4-12B-it.json");
        let c = crate::gemma4::ConfigG4::parse(&text, None, false).unwrap();
        let own = super::super::gemma4::describe(&c);
        let mut kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        for s in kinds.shapes.values_mut().filter(|s| s.len() == 2 && s[0] == 15360) {
            s[0] = 15360 * 2;
        }
        let lowered = gemma4(&kinds, &|n: &str| kinds.shapes.get(n).cloned(), c.eos.clone(), c.max_pos).unwrap();
        let e = agree(lowered, &own, "the test's config.json").unwrap_err().msg;
        assert!(e.contains("describe different models") && e.contains("not loaded"), "{e}");
    }

    /// GLM-5.3-Flash lowered from its released config and the tiny and toy ones, whole and as a split's stages, is the executor's own description of it with its
    /// names left out; every tensor it names is the description's, and the released config's first layer (delta attention, a dense MLP) names its seven and two
    /// matrices at the release's shapes.
    #[test]
    fn glm_lowered_is_the_executors_own_description() {
        // (and the released one with every layer's feed-forward its experts, as glmrandom --real makes it: no dense MLP, so neither description sizes its slots)
        let fixture = |f: &str| std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
        let all_experts = {
            let mut v: serde_json::Value = serde_json::from_str(&fixture("glm5_next_config.json")).unwrap();
            let t = if v.get("text_config").is_some() { &mut v["text_config"] } else { &mut v };
            let n = t["num_hidden_layers"].as_u64().unwrap() as usize;
            t["first_k_dense_replace"] = 0.into();
            t["mlp_layer_types"] = serde_json::Value::Array(vec!["sparse".into(); n]);
            v.to_string()
        };
        for f in ["glm5_next_config.json", "glm5_next_tiny_config.json", "glm5_next_toy_config.json", "all experts"] {
            let text = if f == "all experts" { all_experts.clone() } else { fixture(f) };
            let c = crate::glm::ConfigGlm::parse(&text, f, None).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
            let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
            if f == "glm5_next_config.json" {
                let d = glm(&kinds, c.eos.clone(), c.max_pos, &super::super::Stage::whole(c.layers)).unwrap();
                let shapes: Vec<(usize, usize)> = d.mats[..9].iter().map(|it| (it.rows, it.cols)).collect();
                assert_eq!(shapes, [(24576, 4096), (4096, 8192), (128, 4096), (8192, 128), (128, 4096), (8192, 128), (64, 4096), (24576, 4096), (4096, 12288)]);
                assert!(d.mats[0].members.iter().zip(["q_proj", "k_proj", "v_proj"]).all(|(m, x)| m.ends_with(&format!("layers.0.self_attn.{x}.weight"))));
            }
            let half = c.layers / 2;
            for st in [
                super::super::Stage::whole(c.layers),
                super::super::Stage { layers: (0, half), first: true, last: false },
                super::super::Stage { layers: (half, c.layers), first: false, last: true },
            ] {
                let own = match super::super::glm::describe(&c, &st) {
                    Ok(x) => x,
                    // (a config the executor does not run: the lowering refuses it too)
                    Err(e) => {
                        assert!(glm(&kinds, c.eos.clone(), c.max_pos, &st).is_err(), "{f}: refused by the executor's own reading ({}) alone", e.msg);
                        continue;
                    }
                };
                let lowered = glm(&kinds, c.eos.clone(), c.max_pos, &st).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
                assert_eq!(super::super::unnamed(&lowered), None, "{f}");
                let names = kinds.names();
                assert!(lowered.mats.iter().flat_map(|it| &it.members).all(|m| names.contains(m)), "{f}");
                assert!(lowered.small.iter().flat_map(|s| s.split('|')).all(|s| names.contains(s)), "{f}");
                let (a, b) = (format!("{own:#?}"), format!("{:#?}", nameless(&lowered)));
                if a != b {
                    let first = a.lines().zip(b.lines()).enumerate().find(|(_, (x, y))| x != y);
                    panic!("{f}: the lowered description differs at line {first:?}");
                }
            }
        }
    }

    /// GLM-5.3's layout lowered by its kinds alone (`latent_moe`), from its released config and the random case's, whole and as a split's stages: every tensor it
    /// names is the description's; each latent attention turns its shared key part and its indexer's first 64 channels by the one rotary table; a layer whose
    /// indexer is shared takes the picks of the one before it (`MlaOp::lent`, the same pick); a split between a layer that picks and one that takes its picks is
    /// refused, in words.
    #[test]
    fn glm53_lowers_by_its_kinds() {
        use super::super::mla::MlaOp;
        use super::super::Stage;
        let fixture = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap()).unwrap()
        };
        for f in ["glm_moe_dsa_config.json", "glm_moe_dsa_toy_config.json"] {
            let kinds = crate::runtime::describe::describe(&fixture(f)).unwrap();
            let layers = kinds.desc.blocks.len() / 2;
            let whole = latent_moe(&kinds, vec![1], 4096, &Stage::whole(layers)).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
            let names = kinds.names();
            assert!(whole.mats.iter().flat_map(|it| &it.members).all(|m| names.contains(m)), "{f}");
            assert!(whole.small.iter().all(|s| names.contains(s)), "{f}");
            assert_eq!((whole.ropes.len(), whole.ropes[0].pairs), (1, 32), "{f}");
            let mla: Vec<&MlaOp> = whole.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
            assert_eq!(mla.len(), layers, "{f}");
            for (l, a) in mla.iter().enumerate() {
                // (a layer that takes another's picks turns no indexer channel: it has no indexer)
                assert_eq!(a.rot.map(|r| (r.table, r.index)), Some((0, if a.lent.is_some() { 0 } else { 64 })), "{f} layer {l}");
                assert_eq!(a.lent.is_some(), a.indexer.is_none(), "{f} layer {l}");
                if let (Some(p), Some(before)) = (&a.lent, l.checked_sub(1).map(|b| mla[b])) {
                    assert_eq!(Some(p), before.indexer.as_ref().map(|x| &x.pick).or(before.lent.as_ref()), "{f} layer {l}");
                }
            }
            // (each layer's rings: the latents', and its indexer's keys where it picks)
            assert_eq!(whole.rings.len(), layers + mla.iter().filter(|a| a.indexer.is_some()).count(), "{f}");
        }
        // (the random case: full, full, shared, shared; a stage of the last two takes picks the first stage made)
        let kinds = crate::runtime::describe::describe(&fixture("glm_moe_dsa_toy_config.json")).unwrap();
        assert!(latent_moe(&kinds, vec![1], 4096, &Stage { layers: (0, 2), first: true, last: false }).is_ok());
        let e = latent_moe(&kinds, vec![1], 4096, &Stage { layers: (2, 4), first: false, last: true }).unwrap_err().msg;
        assert_eq!(e, split_apart_picks(2));
    }

    /// Looped depth in the GLM layout's lowering (`latent_moe`, `looped_passes`): GLM-5.3's random case (a dense layer, then three of experts; indexers
    /// full, full, shared, shared) with its layers 1 and 2 run three times. The run's layers are listed again for each later pass, after the first
    /// pass's and before layer 3, over the same matrices and small tensors as the model with no loop (named once); each pass's latent attention has rings
    /// of its own (its latents', its indexer's keys'), and the shared indexer of layer 2 takes the picks of that pass's layer 1, layer 3's those of the last
    /// pass; the experts are the same block every pass. Between passes, as the loop says: the final norm in place after the pass's last layer's add, and
    /// the next pass's first norm with nothing to add (`FinalNorm`); the add and the norm of any layer (`AsIs`); the entry kept in Blk by the first pass,
    /// and the residual the final norm of itself plus it before every pass (`FinalNormPlusEntry`). A run from the model's first layer starts with the
    /// layer's own norm. Every layer that runs is a piece of the executor's. The other lowerings refuse a loop by name, and this one a run that is not
    /// whole layers, a run whose first layer takes another's picks, a split and a form not run yet.
    #[test]
    fn the_glm_layout_lowers_a_looped_run_again_over_the_same_weights() {
        use super::super::mla::{IdxKeys, MlaOp};
        use super::super::Stage;
        use crate::runtime::kinds::{Between, Looped, PassCache};
        let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm_moe_dsa_toy_config.json")).unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let plain = latent_moe(&kinds, vec![1], 4096, &Stage::whole(4)).unwrap();
        let looped = |lp: Looped| Described { looped: Some(lp), ..kinds.clone() };
        let lower = |lp: Looped| latent_moe(&looped(lp), vec![1], 4096, &Stage::whole(4));
        let mla = |ops: &[Op]| ops.iter().find_map(|o| if let Op::Mla(a) = o { Some(a.clone()) } else { None }).unwrap();
        let moe = |ops: &[Op]| ops.iter().find_map(|o| if let Op::Moe(m) = o { Some(m.block) } else { None });
        let keys = |k: IdxKeys| if let IdxKeys::Ring(r) = k { r } else { panic!("{k:?}") };
        let names = |ops: &[Op]| ops.iter().map(super::super::rows::op_name).collect::<Vec<_>>();
        let (eps, fin) = (kinds.desc.final_norm.eps, plain.small.iter().position(|s| *s == kinds.final_norm).unwrap());
        let norm = |x: Slot, w: usize, y: Slot| format!("{:?}", Op::RmsNorm { x, w, y, weight: NormW::Rounded, eps });
        for between in [Between::FinalNorm, Between::AsIs, Between::FinalNormPlusEntry] {
            let lp = Looped { blocks: (2, 6), passes: 3, between, cache: PassCache::Own };
            let d = lower(lp).unwrap_or_else(|e| panic!("{between:?}: {}", e.msg));
            // (the layers that run: 0, then 1 and 2 three times, then 3; the weights the model's with no loop, named once)
            assert_eq!(d.layers.len(), 8, "{between:?}");
            assert_eq!(super::super::entry::pieces(&d.layers).unwrap().body.len(), lp.run(8), "{between:?}: a piece a block that runs");
            assert_eq!(format!("{:?}", (&d.mats, &d.small, &d.forms, &d.ropes)), format!("{:?}", (&plain.mats, &plain.small, &plain.forms, &plain.ropes)));
            assert_eq!(
                (d.embed, d.lm, d.family, d.widths[Slot::Blk as usize]),
                (plain.embed, plain.lm, LATENT, if between == Between::FinalNormPlusEntry { 256 } else { 0 })
            );
            // (the order: the run's layer l of pass p is layer 1 + 2 p + (l - 1))
            let at = |l: usize, p: usize| {
                if (1..3).contains(&l) {
                    l + 2 * p
                } else if l == 3 {
                    7
                } else {
                    0
                }
            };
            // (each pass's rings its own: the latents' of layers 1 and 2, layer 1's indexer's; six of the model's and three a later pass)
            assert_eq!(d.rings.len(), plain.rings.len() + 2 * 3, "{between:?}");
            let ops: Vec<MlaOp> = d.layers.iter().map(|ops| mla(ops)).collect();
            let mut owned: Vec<usize> = ops.iter().flat_map(|a| std::iter::once(a.ring).chain(a.indexer.as_ref().map(|x| x.ring()))).collect();
            (owned.sort_unstable(), owned.dedup());
            assert_eq!(owned.len(), d.rings.len(), "{between:?}: no two latent attentions keep one ring");
            for p in 0..3 {
                let (one, two) = (&ops[at(1, p)], &ops[at(2, p)]);
                assert!(one.indexer.is_some() && two.lent.is_some(), "{between:?} pass {p}");
                assert_eq!(keys(two.lent.as_ref().unwrap().keys), one.indexer.as_ref().unwrap().ring(), "{between:?} pass {p}: layer 2 takes the pass's picks");
                // (the experts: the model's blocks of layers 1 and 2 every pass)
                assert_eq!((moe(&d.layers[at(1, p)]), moe(&d.layers[at(2, p)])), (moe(&plain.layers[1]), moe(&plain.layers[2])), "{between:?} pass {p}");
                // (the run's second layer but its rings and what is between passes: the model's own)
                let strip = |ops: &[Op]| ops.iter().filter(|o| !matches!(o, Op::Mla(_))).map(|o| format!("{o:?}")).collect::<Vec<_>>();
                let (got, want) = (strip(&d.layers[at(2, p)]), strip(&plain.layers[2]));
                assert_eq!(got[..want.len()], want[..], "{between:?} pass {p}: layer 2");
                let (a, b) = (mla(&d.layers[at(2, p)]), mla(&plain.layers[2]));
                assert_eq!(format!("{:?}", MlaOp { ring: 0, lent: None, ..a }), format!("{:?}", MlaOp { ring: 0, lent: None, ..b }), "{between:?} pass {p}");
            }
            assert_eq!(
                keys(ops[7].lent.as_ref().unwrap().keys),
                ops[at(1, 2)].indexer.as_ref().unwrap().ring(),
                "{between:?}: layer 3 takes the last pass's picks"
            );
            assert_eq!(
                ops[1].ring,
                plain.layers[1].iter().find_map(|o| if let Op::Mla(a) = o { Some(a.ring) } else { None }).unwrap(),
                "{between:?}: the first pass's rings"
            );
            // (the starts of the run's first layer and the ends of a pass's last)
            let first = |p: usize| d.layers[at(1, p)].iter().take(5).map(|o| format!("{o:?}")).collect::<Vec<_>>();
            let w1 = match &plain.layers[1][1] {
                Op::RmsNorm { w, .. } => *w,
                o => panic!("{o:?}"),
            };
            let (add, add_blk) = (format!("{:?}", Op::Add { x: Slot::D }), format!("{:?}", Op::Add { x: Slot::Blk }));
            let tail = |l: usize| names(&d.layers[l])[names(&d.layers[l]).len() - 2..].to_vec();
            match between {
                Between::Messages { .. } => unreachable!("not one of the three"),
                Between::FinalNorm => {
                    assert_eq!(first(0)[..2], [add.clone(), norm(Slot::X, w1, Slot::H)]);
                    for p in [1, 2] {
                        assert_eq!(first(p)[..1], [norm(Slot::X, w1, Slot::H)], "pass {p}: nothing to add");
                    }
                    for p in [0, 1] {
                        let last = &d.layers[at(2, p)];
                        assert_eq!(
                            last[last.len() - 2..].iter().map(|o| format!("{o:?}")).collect::<Vec<_>>(),
                            [add.clone(), norm(Slot::X, fin, Slot::X)],
                            "pass {p}"
                        );
                    }
                    assert_ne!(tail(at(2, 2)), ["Add", "RmsNorm"], "the last pass: no norm between");
                }
                Between::AsIs => {
                    for p in 0..3 {
                        assert_eq!(first(p)[..2], [add.clone(), norm(Slot::X, w1, Slot::H)], "pass {p}");
                    }
                }
                Between::FinalNormPlusEntry => {
                    assert_eq!(
                        first(0),
                        [add.clone(), norm(Slot::X, fin, Slot::Blk), norm(Slot::X, fin, Slot::X), add_blk.clone(), norm(Slot::X, w1, Slot::H)]
                    );
                    for p in [1, 2] {
                        assert_eq!(first(p)[..4], [add.clone(), norm(Slot::X, fin, Slot::X), add_blk.clone(), norm(Slot::X, w1, Slot::H)], "pass {p}");
                    }
                    // (the entry kept in Blk, which a cut hands over with the residual)
                    assert!(super::super::handed_over(&d).iter().any(|&(s, w)| s == Slot::Blk && w == 256));
                }
            }
            // (the last layer's add and the final norm into H, which the head reads; the model's first layer and its first operation as with no loop)
            assert_eq!(d.layers[7][d.layers[7].len() - 1..].iter().map(|o| format!("{o:?}")).collect::<Vec<_>>(), [norm(Slot::X, fin, Slot::H)]);
            assert_eq!((format!("{:?}", d.first), format!("{:?}", d.layers[0])), (format!("{:?}", plain.first), format!("{:?}", plain.layers[0])));
            // (as the planner lowers it: `split::lowered_described`)
            let planned = crate::dynamic::split::lowered_described(&looped(lp), 4, 4096).unwrap();
            assert_eq!(format!("{:?}", planned.rings), format!("{:?}", d.rings), "{between:?}");
        }
        // (a run from the model's first layer: its first norm the layer's own operation, the description's first none)
        let d = lower(Looped { blocks: (0, 4), passes: 2, between: Between::FinalNorm, cache: PassCache::Own }).unwrap();
        let w0 = match plain.first {
            Op::RmsNorm { w, .. } => w,
            ref o => panic!("{o:?}"),
        };
        assert!(matches!(d.first, Op::Nop) && d.layers.len() == 6);
        for p in [0, 2] {
            assert_eq!(format!("{:?}", d.layers[p][0]), norm(Slot::X, w0, Slot::H), "pass {}", p / 2);
        }
        // (the other lowerings refuse a loop; this one's refusals, in words)
        let lp = Looped { blocks: (2, 6), passes: 2, between: Between::FinalNorm, cache: PassCache::Own };
        assert!(super::super::split::runs(&looped(lp)).unwrap_err().msg.contains(Looped::NOT_RUN));
        assert!(super::super::split::runs_with(&looped(lp), super::super::split::PLAIN_RUNS).is_ok());
        assert!(super::super::split::loader(&looped(lp)).is_ok());
        let refused = |lp: Looped, st: Stage, words: &str| {
            let e = latent_moe(&looped(lp), vec![1], 4096, &st).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{lp:?}: {e}");
        };
        refused(Looped { blocks: (2, 5), ..lp }, Stage::whole(4), "whole layers");
        refused(Looped { blocks: (4, 8), ..lp }, Stage::whole(4), Looped::SHARED_FIRST_NOT_RUN);
        refused(Looped { cache: PassCache::Last, ..lp }, Stage::whole(4), Looped::LAST_CACHE_NOT_RUN);
        refused(Looped { passes: 1, ..lp }, Stage::whole(4), "two or more");
        refused(lp, Stage { layers: (0, 2), first: true, last: false }, Looped::SPLIT_NOT_RUN);
    }

    /// Looped depth over the Kimi delta attention (`looped_passes`): the ling-looped case's config (Ling's small layout, its layers 1 to 3 run twice: a
    /// delta attention, the latent attention that closes the first group, the next group's first delta attention). The later pass's delta attentions carry
    /// states of their own, two a layer (the convolutions' last inputs and the rule's), of the first pass's sizes, and its latent attention a ring of its
    /// own; the first pass's and the other layers' states are the model's with no loop, and the weights are the same, named once. (A development build's:
    /// its loop is said by the key of Glyd's own that a release build refuses.)
    #[cfg(feature = "dev")]
    #[test]
    fn a_looped_run_gives_each_pass_its_own_delta_states() {
        use super::super::Stage;
        let manifest: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ling_looped_tiny_manifest.json")).unwrap(),
        )
        .unwrap();
        let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap();
        assert_eq!(kinds.looped.map(|l| (l.blocks, l.passes)), Some(((2, 8), 2)));
        let plain = latent_moe(&Described { looped: None, ..kinds.clone() }, vec![2], 4096, &Stage::whole(6)).unwrap();
        let d = latent_moe(&kinds, vec![2], 4096, &Stage::whole(6)).unwrap();
        // (layers 0, 1 to 3, 1 to 3 again, 4 and 5; the weights the model's with no loop)
        assert_eq!(d.layers.len(), 9);
        assert_eq!(format!("{:?}", (&d.mats, &d.small, &d.forms)), format!("{:?}", (&plain.mats, &plain.small, &plain.forms)));
        let states = |ops: &[Op]| ops.iter().flat_map(Op::states).collect::<Vec<_>>();
        for l in [0, 1, 2, 3] {
            assert_eq!(states(&d.layers[l]), states(&plain.layers[l]), "layer {l}: the first pass's states");
        }
        for (l, again) in [(7, 4), (8, 5)] {
            assert_eq!(states(&d.layers[l]), states(&plain.layers[again]), "layer {again}, after the run");
        }
        for (first, again) in [(1, 4), (3, 6)] {
            let (a, b) = (states(&d.layers[first]), states(&d.layers[again]));
            assert_eq!(a.len(), 2, "layer {first}: a delta attention's two states");
            assert!(b.iter().all(|&s| s >= plain.states.len()), "layer {first}'s second pass: {b:?}, states of its own");
            assert_eq!(b.iter().map(|&s| d.states[s]).collect::<Vec<_>>(), a.iter().map(|&s| d.states[s]).collect::<Vec<_>>());
        }
        assert!(states(&d.layers[2]).is_empty() && states(&d.layers[5]).is_empty(), "the latent attention keeps a ring and no state");
        assert_eq!((d.states.len(), &d.states[..plain.states.len()]), (plain.states.len() + 4, &plain.states[..]));
        let mut named: Vec<usize> = d.layers.iter().flat_map(|ops| states(ops)).collect();
        (named.sort_unstable(), named.dedup());
        assert_eq!(named, (0..d.states.len()).collect::<Vec<_>>(), "every state named by an operation");
        assert_eq!(d.rings.len(), plain.rings.len() + 1, "the second pass's latent attention: a ring of its own");
    }

    /// GLM-5.3's draft head (its MTP layer, DeepSeek-V3's joined form) lowers by the model's own lowering (`latent_moe`) to a draft part: `Op::MtpIn`'s joined
    /// front (the two norms and eh_proj [hidden, 2 hidden] of the layer after the model's), then the head's layer as the model's (its first norm, the latent
    /// attention with an indexer of its own, the experts, the head's final norm), two rings of its own (its latents', its indexer's keys) that move after the
    /// model's, the model's embedding and LM head named; beside the model it fits. The release's head is the same operations at its shapes.
    #[cfg(feature = "dev")]
    #[test]
    fn the_glm_draft_head_lowers_to_a_draft_part() {
        use super::super::{head, MtpFront, Stage};
        let fixture = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap()).unwrap()
        };
        let mut toy = fixture("glm_moe_dsa_toy_config.json");
        toy["num_nextn_predict_layers"] = 1.into();
        for (f, c, at) in [("toy", toy, 4), ("release", fixture("glm_moe_dsa_config.json"), 78)] {
            let d = crate::runtime::describe::describe(&c).unwrap();
            let layers = d.desc.blocks.len() / 2;
            let big = latent_moe(&d, vec![1], 4096, &Stage::whole(layers)).unwrap();
            let whole = |d: &Described, eos: Vec<i64>, mp: usize| latent_moe(d, eos, mp, &Stage::whole(d.desc.blocks.len() / 2));
            let mut h = draft_head(&d, vec![1], 4096, whole).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
            let Op::MtpIn { norm_embed, norm_hidden, front: MtpFront::Joined { eh, norm: NormW::Rounded } } = h.first else { panic!("{f}: {:?}", h.first) };
            let p = format!("model.layers.{at}");
            assert_eq!(
                (h.small[norm_embed].as_str(), h.small[norm_hidden].as_str(), h.mats[eh].members[0].as_str()),
                (format!("{p}.enorm.weight").as_str(), format!("{p}.hnorm.weight").as_str(), format!("{p}.eh_proj.weight").as_str())
            );
            assert_eq!((h.mats[eh].rows, h.mats[eh].cols, h.width(Slot::Hid), h.width(Slot::In)), (h.hidden, 2 * h.hidden, h.hidden, 2 * h.hidden), "{f}");
            let names: Vec<String> = h.layers[0].iter().map(super::super::rows::op_name).collect();
            assert_eq!(names, ["RmsNorm", "Mla", "Add", "RmsNorm", "Moe", "Add", "RmsNorm"], "{f}");
            let Some(Op::RmsNorm { w, .. }) = h.layers[0].last() else { panic!() };
            assert_eq!(h.small[*w], format!("{p}.shared_head.norm.weight"), "{f}");
            assert!(matches!(&h.layers[0][1], Op::Mla(a) if a.indexer.is_some() && a.lent.is_none()), "{f}");
            assert!(h
                .mats
                .iter()
                .flat_map(|it| &it.members)
                .all(|n| n.starts_with(&p) || n == &big.mats[big.embed].members[0] || n == &big.mats[big.lm].members[0]));
            assert_eq!(
                (h.mats[h.embed].members.clone(), h.mats[h.lm].members.clone()),
                (big.mats[big.embed].members.clone(), big.mats[big.lm].members.clone())
            );
            head::fits(&big, &h).unwrap();
            head::shift_rings(&mut h, big.rings.len()).unwrap();
            let rings: Vec<usize> = h.layers[0].iter().flat_map(|op| op.rings()).collect();
            assert_eq!(rings, [big.rings.len(), big.rings.len() + 1], "{f}");
            let Op::Mla(a) = &h.layers[0][1] else { unreachable!() };
            assert_eq!(a.indexer.as_ref().map(|x| x.pick.keys), Some(super::super::IdxKeys::Ring(big.rings.len() + 1)), "{f}");
        }
    }

    /// The joined heads whose norms round once, of the two forms: the Qwen3.5 layout's (1 + w; a full-attention layer and its MLP or its experts, in a model whose
    /// layers are mostly linear attentions) and Nemotron-H's (a plain weight; an attention, then a mixture of experts, each a layer, in a model of Mamba-2 layers).
    /// Each a draft part of its own blocks with the front's tensors by their own names, no state of a sequence and one ring, which moves after the model's; its final
    /// norm the last operation of every row once it is moved there (`head::norm_rows`). Beside the model it fits.
    #[cfg(feature = "dev")]
    #[test]
    fn the_joined_heads_of_the_recurrent_models_lower_to_draft_parts() {
        use super::super::{head, MtpFront, Stage};
        let fixture = |f: &str| -> serde_json::Value {
            serde_json::from_str(&std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap()).unwrap()
        };
        let qwen = fixture("qwen35_configs.json");
        type Lower = fn(&Described, Vec<i64>, usize) -> Result<ModelDesc>;
        let layered: Lower = |d, eos, mp| qwen35(d, eos, mp, &Stage::whole(d.desc.blocks.len() / 2));
        let blocks: Lower = |d, eos, mp| nemotron(d, eos, mp, &Stage::whole(d.desc.blocks.len()));
        let dense: &[&[&str]] = &[&["RmsNorm", "Linear", "Attn", "Linear", "NormAdd", "GateUpSilu", "Linear", "NormAdd"]];
        let experts: &[&[&str]] = &[&["RmsNorm", "Linear", "Attn", "Linear", "NormAdd", "Moe", "NormAdd"]];
        let split: &[&[&str]] = &[&["RmsNorm", "Linear", "Attn", "Linear"], &["NormAdd", "Moe", "NormAdd"]];
        let q = ["mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.fc.weight", "mtp.norm.weight"];
        let n = ["mtp.layers.0.enorm.weight", "mtp.layers.0.hnorm.weight", "mtp.layers.0.eh_proj.weight", "mtp.layers.1.final_layernorm.weight"];
        for (f, c, lower, form, own, ops) in [
            ("dense", qwen["Qwen/Qwen3.8-27B"].clone(), layered, NormW::PlusOne, q, dense),
            ("experts", qwen["Qwen/Qwen3.5-35B-A3B"].clone(), layered, NormW::PlusOne, q, experts),
            ("Nemotron-H", fixture("nemotron_h_config.json"), blocks, NormW::Plain, n, split),
        ] {
            let d = crate::runtime::describe::describe(&c).unwrap();
            let big = lower(&d, vec![1], 4096).unwrap();
            let mut h = draft_head(&d, vec![1], 4096, lower).unwrap_or_else(|e| panic!("{f}: {}", e.msg));
            let Op::MtpIn { norm_embed, norm_hidden, front: MtpFront::Joined { eh, norm } } = h.first else { panic!("{f}: {:?}", h.first) };
            assert_eq!(norm, form, "{f}");
            assert_eq!([h.small[norm_embed].as_str(), h.small[norm_hidden].as_str(), h.mats[eh].members[0].as_str()], own[..3], "{f}");
            assert_eq!((h.mats[eh].rows, h.mats[eh].cols, h.width(Slot::Hid), h.width(Slot::In)), (h.hidden, 2 * h.hidden, h.hidden, 2 * h.hidden), "{f}");
            head::fits(&big, &h).unwrap();
            head::norm_rows(&mut h);
            let names: Vec<Vec<String>> = h.layers.iter().map(|l| l.iter().map(super::super::rows::op_name).collect()).collect();
            assert_eq!(names, ops, "{f}");
            let Some(Op::NormAdd { w, plus1, .. }) = h.layers.last().unwrap().last() else { panic!("{f}") };
            assert_eq!((h.small[*w].as_str(), *plus1, h.final_norm.is_none()), (own[3], form == NormW::PlusOne, true), "{f}");
            assert_eq!((h.states.len(), h.rings.len()), (0, 1), "{f}");
            // (its one attention is the last a row reads another by: up to its keys every row has the front's slots, the norm's and the products'; the rest is of the rows asked for a guess)
            use super::super::follow::{every_rows_slots, last_keys};
            assert_eq!(last_keys(&h), Some((0, 2)), "{f}");
            let every: Vec<usize> = every_rows_slots(&h, (0, 2)).iter().enumerate().filter(|x| *x.1).map(|x| x.0).collect();
            let mut want = [Slot::X, Slot::H, Slot::Mix, Slot::Hid, Slot::In].map(|s| s as usize);
            want.sort_unstable();
            assert_eq!(every, want, "{f}");
            // (a head of two attentions: what the first gives out of every row is read by the second's keys, so every row runs whole up to there)
            let mut two = h.clone();
            two.layers.push(two.layers[0].clone());
            let at = (two.layers.len() - 1, 2);
            assert_eq!(last_keys(&two), Some(at), "{f}");
            let every = every_rows_slots(&two, at);
            assert!([Slot::Qo, Slot::Att].iter().all(|&s| every[s as usize]) && every.iter().filter(|x| **x).count() > want.len(), "{f}");
            // (one with a recurrent state takes a sequence's rows in their order: no row ends early)
            two.layers.push(big.layers.iter().flatten().filter(|op| !op.states().is_empty()).take(1).cloned().collect());
            assert_eq!(last_keys(&two), None, "{f}");
            head::shift_rings(&mut h, big.rings.len()).unwrap();
            assert_eq!(h.layers.iter().flatten().flat_map(|op| op.rings()).collect::<Vec<_>>(), [big.rings.len()], "{f}");
            // (the embedding and the LM head it names are the model's; every other tensor is the head's)
            let model = [&big.mats[big.embed].members[0], &big.mats[big.lm].members[0]];
            assert!(h.mats.iter().flat_map(|it| &it.members).all(|m| m.starts_with("mtp.") || model.contains(&m)), "{f}");
        }
    }

    /// The executor's GLM head is the product's output, unscaled and uncapped: a description whose head has a cap is refused, named; one that rounds
    /// otherwise than the release is not, the executor's logits being floats throughout.
    #[test]
    fn a_glm_head_with_a_cap_is_refused_and_one_that_rounds_otherwise_is_not() {
        let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/glm5_next_toy_config.json")).unwrap();
        let c = crate::glm::ConfigGlm::parse(&text, "toy", None).unwrap();
        let mut kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        let whole = super::super::Stage::whole(c.layers);
        assert!(glm(&kinds, c.eos.clone(), c.max_pos, &whole).is_ok());
        kinds.desc.head.rounding = crate::runtime::kinds::Rounding::F32;
        assert!(glm(&kinds, c.eos.clone(), c.max_pos, &whole).is_ok());
        kinds.desc.head.softcap = Some(30.0);
        let e = glm(&kinds, c.eos.clone(), c.max_pos, &whole).unwrap_err().msg;
        assert!(e.contains("a head of") && e.contains("uncapped"), "{e}");
    }

    /// The tensors the GLM family's lowering names are the ones its own loader read before the executor's loader took them over (src/glm.rs's `layer_packs`
    /// and `layer_kept`, in that loader's order), at the checkpoint's shapes, on the random models (bf16, and FP8 experts) whole and as a split's stages: each
    /// layer's two norms and its attention block's stream mix, then a delta layer's convolutions (the three as one), A_log, dt_bias and gated norm, or a latent
    /// layer's two norms, kv_b and its indexer's seven; then the feed-forward block's stream mix; the last stage's final norm. Matrices: a delta layer's q, k and
    /// v as one, o, f_a, f_b, g_a, g_b, b; a latent layer's q_a, q_b, kv_a, o; a dense MLP's gate and up as one, down; the embedding and the head.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_glms_tensors_are_named_as_the_loader_reads_them() {
        use crate::glm::GlmKind;
        for fp8 in [false, true] {
            let dir = std::env::temp_dir().join(format!("glyd-lower-glm-names-{}-{fp8}", std::process::id()));
            crate::glm::random(&dir, fp8, None).unwrap();
            let c = crate::glm::ConfigGlm::load(&dir).unwrap();
            let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
            let half = c.layers / 2;
            for st in [
                super::super::Stage::whole(c.layers),
                super::super::Stage { layers: (0, half), first: true, last: false },
                super::super::Stage { layers: (half, c.layers), first: false, last: true },
            ] {
                let d = super::super::glm::lowered(&dir, &c, &st).unwrap_or_else(|e| panic!("fp8 {fp8}: {}", e.msg));
                let (mut mats, mut small): (Vec<(Vec<String>, usize, usize)>, Vec<String>) = (Vec::new(), Vec::new());
                for l in st.layers.0..st.layers.1 {
                    let (packs, kept) = (c.layer_packs(l), c.layer_kept(l));
                    let name = |t: &str| kept.iter().find(|x| x.name.ends_with(t)).unwrap_or_else(|| panic!("layer {l}: {t}")).name.clone();
                    small.extend(kept[..5].iter().map(|t| t.name.clone()));
                    let (attn, mlp) = packs.split_at(packs.len() - 2);
                    let kda = c.kinds[l] == GlmKind::Kda;
                    for p in attn.iter().filter(|p| kda || !p.key.ends_with(".kv_b_proj")) {
                        mats.push((p.parts.iter().map(|x| x.0.clone()).collect(), p.rows(), p.cols));
                    }
                    if kda {
                        small.push(["q", "k", "v"].map(|x| name(&format!("self_attn.{x}_conv1d.weight"))).join("|"));
                        small.extend(["self_attn.A_log", "self_attn.dt_bias", "self_attn.o_norm.weight"].map(name));
                    } else {
                        small.extend(["q_a_layernorm.weight", "kv_a_layernorm.weight"].map(|x| name(&format!("self_attn.{x}"))));
                        small.push(format!("{}layers.{l}.self_attn.kv_b_proj.weight", c.prefix));
                        let ix = [
                            "wq_b.weight",
                            "wk.weight",
                            "k_norm.weight",
                            "k_norm.bias",
                            "weights_proj.weight",
                            "index_kpool_compress_ape",
                            "index_kpool_compress_gate",
                        ];
                        small.extend(ix.map(|x| name(&format!("self_attn.indexer.{x}"))));
                    }
                    small.extend(kept[5..8].iter().map(|t| t.name.clone()));
                    if !c.moe[l] {
                        for p in mlp {
                            mats.push((p.parts.iter().map(|x| x.0.clone()).collect(), p.rows(), p.cols));
                        }
                    }
                }
                if st.last {
                    small.push(format!("{}norm.weight", c.prefix));
                }
                mats.push((vec![format!("{}embed_tokens.weight", c.prefix)], c.vocab, c.hidden));
                if st.last && !c.tie {
                    mats.push((vec!["lm_head.weight".into()], c.vocab, c.hidden));
                }
                let got: Vec<(Vec<String>, usize, usize)> = d.mats.iter().map(|it| (it.members.clone(), it.rows, it.cols)).collect();
                assert_eq!(got, mats, "fp8 {fp8}, {st:?}");
                assert_eq!(d.small, small, "fp8 {fp8}, {st:?}");
                // (each named at the checkpoint's shape: a matrix's members' rows add up, their columns its own)
                for (members, rows, cols) in &got {
                    let shapes: Vec<Vec<u64>> = members.iter().map(|m| ck.get(m).unwrap_or_else(|| panic!("no tensor {m}")).1.shape.clone()).collect();
                    assert!(
                        shapes.iter().all(|s| s.len() == 2 && s[1] as usize == *cols) && shapes.iter().map(|s| s[0] as usize).sum::<usize>() == *rows,
                        "{members:?}"
                    );
                }
                assert!(d.small.iter().flat_map(|s| s.split('|')).all(|s| ck.get(s).is_some()));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The random GLM-5.3-Flash the logits and GPU checks run (bf16, and its experts in FP8), lowered whole and as a split's stages, is the executor's own description of it.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_glm_lowers_as_its_own_description() {
        for fp8 in [false, true] {
            let dir = std::env::temp_dir().join(format!("glyd-lower-glm-{}-{fp8}", std::process::id()));
            crate::glm::random(&dir, fp8, None).unwrap();
            let c = crate::glm::ConfigGlm::load(&dir).unwrap();
            let half = c.layers / 2;
            for st in [
                super::super::Stage::whole(c.layers),
                super::super::Stage { layers: (0, half), first: true, last: false },
                super::super::Stage { layers: (half, c.layers), first: false, last: true },
            ] {
                let (own, lowered) = (
                    super::super::glm::describe(&c, &st).unwrap(),
                    super::super::glm::lowered(&dir, &c, &st).unwrap_or_else(|e| panic!("fp8 {fp8}: {}", e.msg)),
                );
                assert_eq!(format!("{own:#?}"), format!("{:#?}", nameless(&lowered)));
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// Kimi-K3 lowered from its released config (the header fixture's), whole and as a split's stages, with the experts guessed ahead and not, is the executor's own
    /// description of it.
    #[test]
    fn kimi_lowered_is_the_executors_own_description() {
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Kimi-K3.json");
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let text = h["config"].as_str().unwrap();
        let c = crate::kimi::ConfigKimi::parse(text, "Kimi-K3", None).unwrap_or_else(|e| panic!("{}", e.msg));
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap();
        // (the release's delta layers: convolutions and the gated norm fp32)
        let w32: Vec<(bool, bool)> = c.kinds.iter().map(|&k| if k == crate::glm::GlmKind::Kda { (true, true) } else { (false, false) }).collect();
        let half = c.layers / 2;
        for early in [false, true] {
            for st in [
                super::super::Stage::whole(c.layers),
                super::super::Stage { layers: (0, half), first: true, last: false },
                super::super::Stage { layers: (half, c.layers), first: false, last: true },
            ] {
                let own = super::super::kimi::describe(&c, &st, &w32, early).unwrap();
                let lowered = kimi(&kinds, c.eos.clone(), c.max_pos, &st, &w32, early).unwrap_or_else(|e| panic!("{}", e.msg));
                // (every tensor it names is the release's, at the shape the release has it)
                assert_eq!(super::super::unnamed(&lowered), None);
                let names = kinds.names();
                assert!(lowered.mats.iter().flat_map(|it| &it.members).all(|m| m.is_empty() || names.contains(m)));
                assert!(lowered.small.iter().flat_map(|s| s.split('|')).all(|s| names.contains(s)));
                let (a, b) = (format!("{own:#?}"), format!("{:#?}", super::super::kimi::nameless(&lowered)));
                if a != b {
                    let first = a.lines().zip(b.lines()).enumerate().find(|(_, (x, y))| x != y);
                    panic!("the lowered description differs at line {first:?}");
                }
            }
        }
    }

    /// The Kimi family's second random shape (the newer config's sparse attention) lowers as the loader's own description of it: its two latent attention layers
    /// with the indexer of a key a token (RMS-normed keys at the model's epsilon, no pooling tensors, the best 16 tokens kept), a ring of its keys beside each
    /// layer's latents, the shared key part kept.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_kimi_with_sparse_attention_lowers_as_its_own_description() {
        let dir = std::env::temp_dir().join(format!("glyd-lower-kimi-dsa-{}", std::process::id()));
        crate::kimi_ref::random_dsa(&dir).unwrap();
        let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
        assert_eq!(c.dsa, Some(crate::kimi::KimiDsa { layers: vec![3, 7], heads: 4, dim: 64, top_k: 16, layer_norm: false }));
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let w32 = super::super::kimi::dtypes(&ck, &c).unwrap();
        for st in [super::super::Stage::whole(c.layers), super::super::Stage { layers: (4, 8), first: false, last: true }] {
            let d = super::super::kimi::lowered(&dir, &c, &st, &w32, false).unwrap_or_else(|e| panic!("{}", e.msg));
            let ops: Vec<&super::super::MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
            assert_eq!((ops.len(), d.rings.len()), if st.first { (2, 4) } else { (1, 2) });
            for a in ops {
                let x = a.indexer.as_ref().expect("the indexer");
                assert_eq!((x.key, x.pooled(), x.pick.ratio, x.pick.top_k, x.pick.heads, x.dim), (super::super::KeyNorm::Rms(1e-5), false, 1, 16, 4, 64));
                assert_eq!(
                    (a.small_count(), a.rope, d.rings[a.ring].d, d.rings[a.ring + 1].d, x.pick.keys),
                    (7, 64, 128 + 64, 128, super::super::IdxKeys::Ring(a.ring + 1))
                );
            }
        }
        // (the first shape has no indexer)
        crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
        let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
        let d = super::super::kimi::describe(&c, &super::super::Stage::whole(c.layers), &vec![(true, true); c.layers], false).unwrap();
        assert!(c.dsa.is_none() && d.layers.iter().flatten().all(|o| !matches!(o, Op::Mla(a) if a.indexer.is_some())));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The random Kimi-K3 the logits and GPU checks run, lowered whole and as a split's stages, is the executor's own description of it; its dtypes as written.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_kimi_lowers_as_its_own_description() {
        let dir = std::env::temp_dir().join(format!("glyd-lower-kimi-{}", std::process::id()));
        crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
        let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let w32 = super::super::kimi::dtypes(&ck, &c).unwrap();
        assert!(w32.iter().zip(&c.kinds).all(|(&w, &k)| (k == crate::glm::GlmKind::Kda) == (w == (true, true))), "{w32:?}");
        // (a type other than F32 or BF16 for a delta layer's convolutions or gated norm is refused: the kernels read them by width)
        let kl = c.kinds.iter().position(|&k| k == crate::glm::GlmKind::Kda).unwrap();
        let hdr = dir.join("model.safetensors");
        assert!(hdr.exists(), "the random model's checkpoint is one model.safetensors");
        {
            let bytes = std::fs::read(&hdr).unwrap();
            let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let head = std::str::from_utf8(&bytes[8..8 + n]).unwrap();
            let name = format!("{}layers.{kl}.self_attn.o_norm.weight", c.prefix);
            let at = head.find(&format!("\"{name}\"")).unwrap();
            let tail = &head[at..];
            let f32_at = at + tail.find("\"F32\"").unwrap();
            // ("F32" becomes "I32": the same length and width, so the file still parses and only the loader's own check can refuse it)
            let mut edited = bytes.clone();
            edited[8 + f32_at + 1..8 + f32_at + 4].copy_from_slice(b"I32");
            let bad = std::env::temp_dir().join(format!("glyd-lower-kimi-i8-{}", std::process::id()));
            std::fs::create_dir_all(&bad).unwrap();
            for f in std::fs::read_dir(&dir).unwrap() {
                let f = f.unwrap().path();
                if f.file_name().is_some_and(|x| x != "model.safetensors") && f.is_file() {
                    std::fs::copy(&f, bad.join(f.file_name().unwrap())).unwrap();
                }
            }
            std::fs::write(bad.join("model.safetensors"), &edited).unwrap();
            let r =
                glyd_gpu::safetensors::Checkpoint::open(&bad).map_err(|e| e.to_string()).and_then(|ck| super::super::kimi::dtypes(&ck, &c).map_err(|e| e.msg));
            let _ = std::fs::remove_dir_all(&bad);
            assert!(r.as_ref().is_err_and(|e| e.contains("where F32 or BF16 is read")), "a gated norm of I32 read as {r:?}");
        }
        // (the fused products' widths as the loader stacks them from the checkpoint's own tensors: a delta layer's six, an experts layer's three, padded)
        let rows = |names: &[String]| -> usize { super::fused(names.iter().map(|n| ck.get(&format!("{n}.weight")).unwrap().1.shape[0] as usize).sum()) };
        let (kl, ml) = (c.kinds.iter().position(|&k| k == crate::glm::GlmKind::Kda).unwrap(), c.moe.iter().position(|&m| m).unwrap());
        let a = format!("{}layers.{kl}.self_attn", c.prefix);
        let f = format!("{}layers.{ml}.block_sparse_moe", c.prefix);
        let kda = rows(&["q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"].map(|x| format!("{a}.{x}")));
        let moe = rows(&["routed_expert_down_proj", "shared_experts.gate_proj", "shared_experts.up_proj"].map(|x| format!("{f}.{x}")));
        let own = super::super::kimi::describe(&c, &super::super::Stage::whole(c.layers), &w32, false).unwrap();
        assert_eq!(own.widths[Slot::Mix as usize], kda.max(moe).max(3 * c.kda.heads * c.kda.dim).max(c.hidden), "the fused products' widths");
        let half = c.layers / 2;
        for st in [
            super::super::Stage::whole(c.layers),
            super::super::Stage { layers: (0, half), first: true, last: false },
            super::super::Stage { layers: (half, c.layers), first: false, last: true },
        ] {
            let (own, lowered) = (
                super::super::kimi::describe(&c, &st, &w32, false).unwrap(),
                super::super::kimi::lowered(&dir, &c, &st, &w32, false).unwrap_or_else(|e| panic!("{}", e.msg)),
            );
            assert_eq!(format!("{own:#?}"), format!("{:#?}", super::super::kimi::nameless(&lowered)));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The tensors the Kimi family's lowering names are the ones its own loader read before the executor's loader took them over, in that loader's order and at
    /// the checkpoint's shapes (the random models of both shapes, whole and as a split's stages): each layer's six depth-mix and norm tensors, then a delta
    /// layer's convolutions (the three as one), A_log,
    /// dt_bias and gated norm, or a latent layer's two norms, kv_b and its indexer's five; the last stage's output mix and final norm. Matrices: a delta
    /// layer's six as one (zero rows to 512s), o, the forget gate's second; a latent layer's q_a, the gate and kv_a as one, q_b, o; a dense MLP's gate and up as
    /// one, down; the embedding and the head. Each operation's index names the tensor it reads.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_kimis_tensors_are_named_as_the_loader_reads_them() {
        use super::super::{DepthMixOp, Stage};
        let dir = std::env::temp_dir().join(format!("glyd-lower-kimi-names-{}", std::process::id()));
        for dsa in [false, true] {
            if dsa {
                crate::kimi_ref::random_dsa(&dir).unwrap();
            } else {
                crate::kimi_ref::random(&dir, 1, true, 8).unwrap();
            }
            let c = crate::kimi::ConfigKimi::load(&dir).unwrap();
            let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
            let w32 = super::super::kimi::dtypes(&ck, &c).unwrap();
            let p = c.prefix;
            for st in [Stage::whole(c.layers), Stage { layers: (0, 4), first: true, last: false }, Stage { layers: (4, 8), first: false, last: true }] {
                let d = super::super::kimi::lowered(&dir, &c, &st, &w32, false).unwrap_or_else(|e| panic!("{}", e.msg));
                // (the loader's reads, in its order)
                let (mut mats, mut small): (Vec<Vec<String>>, Vec<String>) = (Vec::new(), Vec::new());
                for l in st.layers.0..st.layers.1 {
                    let (q, a) = (format!("{p}layers.{l}"), format!("{p}layers.{l}.self_attn"));
                    small.extend(
                        ["input_layernorm", "post_attention_layernorm", "self_attention_res_norm", "self_attention_res_proj", "mlp_res_norm", "mlp_res_proj"]
                            .map(|n| format!("{q}.{n}.weight")),
                    );
                    if c.kinds[l] == crate::glm::GlmKind::Kda {
                        mats.push(["q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"].map(|x| format!("{a}.{x}.weight")).to_vec());
                        mats.extend([vec![format!("{a}.o_proj.weight")], vec![format!("{a}.f_b_proj.weight")]]);
                        small.push(["q", "k", "v"].map(|x| format!("{a}.{x}_conv1d.weight")).join("|"));
                        small.extend(["A_log", "dt_bias", "o_norm.weight"].map(|x| format!("{a}.{x}")));
                    } else {
                        mats.push(["q_a_proj", "g_proj", "kv_a_proj_with_mqa"].map(|x| format!("{a}.{x}.weight")).to_vec());
                        mats.extend([vec![format!("{a}.q_b_proj.weight")], vec![format!("{a}.o_proj.weight")]]);
                        small.extend(["q_a_layernorm", "kv_a_layernorm", "kv_b_proj"].map(|x| format!("{a}.{x}.weight")));
                        if c.dsa.as_ref().is_some_and(|x| x.layers.contains(&l)) {
                            small.extend(["wq_b", "wk", "k_norm", "weights_proj"].map(|x| format!("{a}.indexer.{x}.weight")));
                        }
                    }
                    if !c.moe[l] {
                        mats.extend([vec![format!("{q}.mlp.gate_proj.weight"), format!("{q}.mlp.up_proj.weight")], vec![format!("{q}.mlp.down_proj.weight")]]);
                    }
                }
                if st.last {
                    small.extend(["output_attn_res_norm", "output_attn_res_proj", "norm"].map(|x| format!("{p}{x}.weight")));
                }
                mats.extend([vec![format!("{p}embed_tokens.weight")], vec!["language_model.lm_head.weight".to_string()]]);
                let members: Vec<Vec<String>> = d.mats.iter().map(|it| it.members.iter().filter(|m| !m.is_empty()).cloned().collect()).collect();
                assert_eq!((members, &d.small), (mats, &small), "dsa {dsa}, {st:?}");
                // (each matrix at the checkpoint's shape: its members' columns, their rows, zero rows to 512s after several)
                for it in &d.mats {
                    let shapes: Vec<Vec<u64>> = it.members.iter().filter(|m| !m.is_empty()).map(|m| ck.get(m).unwrap().1.shape.clone()).collect();
                    let rows: usize = shapes.iter().map(|s| s[0] as usize).sum();
                    assert!(shapes.iter().all(|s| s.len() == 2 && s[1] as usize == it.cols), "{:?}", it.members);
                    let padded = it.members.last().is_some_and(String::is_empty);
                    assert_eq!(it.rows, if padded { super::fused(rows) } else { rows }, "{:?}", it.members);
                    assert_eq!(padded, shapes.len() > 1, "{:?}", it.members);
                }
                assert_eq!(d.forms.iter().map(|f| &d.small[f.0]).collect::<Vec<_>>(), small.iter().filter(|s| s.contains('|')).collect::<Vec<_>>());
                // (each operation's indices name what it reads)
                let ends = |pairs: &[(usize, &str)]| {
                    for &(i, s) in pairs {
                        assert!(d.small[i].ends_with(s), "{} where {s} is read", d.small[i]);
                    }
                };
                for op in d.layers.iter().flatten() {
                    match op {
                        Op::DepthMix(DepthMixOp { w_n, w_p, w, .. }) => ends(&[(*w_n, "_res_norm.weight"), (*w_p, "_res_proj.weight"), (*w, "norm.weight")]),
                        Op::KdaConv { w, .. } => ends(&[(*w, "v_conv1d.weight")]),
                        Op::KdaDelta { a_log, dt_bias, .. } => ends(&[(*a_log, "A_log"), (*dt_bias, "dt_bias")]),
                        Op::KdaOut { w, .. } => ends(&[(*w, "o_norm.weight")]),
                        Op::Mla(x) => {
                            ends(&[(x.q_norm, "q_a_layernorm.weight"), (x.kv_norm, "kv_a_layernorm.weight"), (x.kv_b, "kv_b_proj.weight")]);
                            if let Some(ix) = &x.indexer {
                                ends(&[(ix.q_b, "wq_b.weight"), (ix.k, "wk.weight"), (ix.k_norm, "k_norm.weight"), (ix.weights, "weights_proj.weight")]);
                            }
                        }
                        _ => {}
                    }
                }
                assert!(d.layers.iter().flatten().flat_map(|op| op.mats()).all(|k| !d.mats[k].members[0].is_empty()));
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The streams' operations round as the kind says (`StreamsP::rounding`): DeepSeek-V4-Flash's release (`Once`) on every stream operation, and the same
    /// description with transformers' bf16 rounding (`Twice`) on every one.
    #[test]
    fn the_streams_round_as_their_kind() {
        use super::super::deepseek_v4::V4Opts;
        use crate::runtime::kinds::{Residual, Rounding};
        let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/DeepSeek-V4-Flash-0731.json");
        let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
        let mut kinds = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let (vo, st) = (V4Opts { exact8: true, f8_min: 16 << 20, ostack: true, sim: true, ctx: 4096 }, super::super::Stage::whole(43));
        let rounds = |m: &ModelDesc| -> Vec<Rounding> {
            m.layers
                .iter()
                .flatten()
                .filter_map(|op| match *op {
                    Op::StreamsPre { round, .. } | Op::StreamsPost { round, .. } | Op::StreamsHead { round, .. } => Some(round),
                    _ => None,
                })
                .collect()
        };
        let once = rounds(&deepseek_v4(&kinds, vec![1], 1 << 20, &st, &vo).unwrap());
        assert!(once.len() == 4 * 43 + 1 && once.iter().all(|&r| r == Rounding::Once));
        for b in &mut kinds.desc.blocks {
            if let Residual::Streams(s) = &mut b.residual {
                s.rounding = Rounding::Twice;
            }
        }
        let twice = rounds(&deepseek_v4(&kinds, vec![1], 1 << 20, &st, &vo).unwrap());
        assert!(twice.len() == 4 * 43 + 1 && twice.iter().all(|&r| r == Rounding::Twice));
    }

    /// Inkling's layers lower by the dense lowering (its small model's config, tests/fixtures/inkling_tiny_manifest.json): the embedding normed by its own
    /// weight in place, then each layer's attention: q, k, v and the relative logits' product one matrix, the keys' and values' short convolution in place in
    /// its rows (their two tensors' taps joined, a state), the attention reading the relative bank and the temperature on the full layers, its output's
    /// convolution in O after the product (a state); the feed-forward: the first layer's MLP of its gate and up stored interleaved (read put back, `[~]`), its
    /// output times its learned scalar (`Op::Blend` of a scalar and 0), the others' experts into D; each feed-forward's output's convolution (a state).
    #[test]
    fn inklings_layers_lower() {
        use super::super::attn::RelAt;
        let m: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/inkling_tiny_manifest.json")).unwrap();
        let c: serde_json::Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
        let k = crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = dense(&k, Vec::new(), 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{d:?}"), format!("{:?}", super::super::split::lowered_described(&k, 4, 4096).unwrap()), "the planner's lowering is the dense one");
        let Op::RmsNorm { x: Slot::X, w, y: Slot::X, weight: NormW::Plain, .. } = d.first else { panic!("{:?}", d.first) };
        assert_eq!(d.small[w], "model.llm.embed_norm.weight");
        // (the head's rows past the unpadded vocabulary are filled, `ModelDesc::masked`; a lowering that masks none refuses the description by the part's name)
        assert_eq!(d.masked, Some((4000, 4096)));
        let refusal = super::super::split::runs_with(&k, super::super::split::PLAIN_RUNS).unwrap_err().msg;
        assert_eq!(refusal, crate::runtime::kinds::Head::MASK_NOT_RUN);
        // (a state a convolution: the keys' and values' channels, the output's and the feed-forward's 256, each its last 3 inputs, fp32)
        let kv = |l: usize| if l % 2 == 0 { 256 } else { 128 };
        let want: Vec<usize> = (0..4).flat_map(|l| [kv(l) * 3 * 4, 256 * 3 * 4, 256 * 3 * 4]).collect();
        assert_eq!(d.states, want);
        for (l, ops) in d.layers.iter().enumerate() {
            let s0 = 3 * l;
            let (stride, k_off) = if l % 2 == 0 { (576, 256) } else { (448, 256) };
            // (every layer's first operation its norm of the residual: the embedding's own norm is the description's first, layer 0's its block's)
            let mixer = &ops[1..6];
            let [Op::Linear { w: qkv, x: Slot::H, y: Slot::Proj, .. }, Op::ConvRes { x: Slot::Proj, row, at, d: ch, w: kvw, state, taps: 4, .. }, Op::Attn(a), Op::Linear { x: Slot::Att, y: Slot::O, .. }, Op::ConvRes { x: Slot::O, row: 256, at: 0, d: 256, w: ow, state: so, taps: 4, .. }] =
                mixer
            else {
                panic!("layer {l}: {ops:?}")
            };
            assert_eq!((*row, *at, *ch, *state, *so), (stride, k_off, kv(l), s0, s0 + 1), "layer {l}");
            assert_eq!(d.mats[*qkv].rows, stride, "layer {l}");
            assert!(d.mats[*qkv].members[3].ends_with(&format!("layers.{l}.attn.wr_du.weight")), "{:?}", d.mats[*qkv].members);
            assert_eq!(d.small[*kvw], format!("model.llm.layers.{l}.attn.k_sconv.weight|model.llm.layers.{l}.attn.v_sconv.weight"));
            assert!(d.forms.contains(&(*kvw, super::super::SmallForm::Joined)) && d.small[*ow].ends_with("attn_sconv.weight"));
            assert!(super::super::read_at_least(&d).contains(&(*kvw, kv(l) * 4)));
            let ext = if l % 2 == 0 { 16 } else { 32 };
            let rel = a.rel.unwrap_or_else(|| panic!("layer {l}: no relative logits"));
            assert_eq!((rel.off, rel.dim, rel.extent, a.window), (stride - 64, 16, ext, if l % 2 == 0 { 16 } else { 0 }), "layer {l}");
            assert_eq!((rel, a.log_scale), (RelAt { table: rel.table, ..rel }, (l % 2 == 1).then_some((0.5, 8.0))), "layer {l}");
            assert!(d.small[rel.table].ends_with(&format!("layers.{l}.attn.rel_logits_proj.proj")) && a.warp_only());
            let feed = &ops[7..];
            let conv = match (l, feed) {
                (0, [Op::GateUpSilu { w: gu, inter: 512 }, Op::Linear { y: Slot::D, .. }, Op::Blend { x: Slot::D, y: Slot::D, factors, width: 256 }, conv]) => {
                    assert_eq!(d.mats[*gu].members, ["model.llm.layers.0.mlp.w13_dn.weight[~]"]);
                    assert!(d.forms.contains(&(*factors, super::super::SmallForm::Scalar(256))) && d.small[*factors].ends_with("mlp.global_scale"));
                    conv
                }
                (_, [Op::Moe(MoeOp { y: Slot::D, .. }), conv]) => conv,
                _ => panic!("layer {l}: {feed:?}"),
            };
            assert!(matches!(conv, Op::ConvRes { x: Slot::D, row: 256, at: 0, d: 256, state, taps: 4, .. } if *state == s0 + 2), "layer {l}: {conv:?}");
        }
        assert_eq!((d.final_norm.map(|f| f.1), d.logit_mult, d.vocab), (Some(Slot::D), 0.25, 4096));
    }

    /// LFM's layers lower by the dense lowering, which the planner's lowering sends them to: a conv layer's input product, `Op::ShortConv` and output product
    /// in the attention's place, a state a conv layer (each channel's last taps - 1 values of the gated product, fp32); an attention layer's gate one value a
    /// head, its matrix stacked after q, k and v and the rows padded to rows that pack; every block the sandwich residual. What the executor's short
    /// convolution does not run is refused by its name: the kind's biases, and more taps than the kernel takes.
    #[test]
    fn a_short_convolution_and_a_gate_a_head_lower() {
        use super::super::attn::GateAt;
        let config = |sorts: &[&str], extra: serde_json::Value| {
            let mut c = serde_json::json!({"model_type": "lfm3", "hidden_size": 256, "num_hidden_layers": sorts.len(), "vocab_size": 1024, "intermediate_size": 512,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "layer_types": sorts, "sliding_window": 16, "max_position_embeddings": 4096});
            c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg))
        };
        let lfm = |sorts: &[&str]| config(sorts, serde_json::json!({}));
        let conv = lfm(&["conv", "full_attention", "sliding_attention"]);
        let d = super::super::split::lowered_described(&conv, 3, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{d:?}"), format!("{:?}", dense(&conv, Vec::new(), 4096).unwrap()), "the planner's lowering is the dense one");
        // (one state: 256 channels' last 6 values, fp32; the convolution's output in Xc, the input product's rows in Proj beside the attention's)
        assert_eq!((d.states.clone(), d.rings.len(), d.ropes.len(), d.final_norm.is_none()), (vec![256 * 6 * 4], 2, 2, true));
        assert_eq!((d.width(Slot::Xc), d.width(Slot::Proj)), (256, 3 * 256));
        let [Op::Linear { w: into, x: Slot::H, y: Slot::Proj, .. }, Op::ShortConv { w, state: 0, d: 256, taps: 7, row: 768 }, product, add, ..] =
            &d.layers[0][..]
        else {
            panic!("{:?}", d.layers[0])
        };
        let (Op::Linear { w: out, x: Slot::Xc, y: Slot::O, .. }, Op::AddNorm { y: Slot::O, .. }) = (product, add) else { panic!("{:?}", d.layers[0]) };
        assert!(d.small[*w].ends_with("layers.0.conv.conv.weight"), "{}", d.small[*w]);
        assert_eq!((d.mats[*into].members.clone(), d.mats[*into].rows), (vec!["model.layers.0.conv.in_proj.weight".to_string()], 768));
        assert_eq!((d.mats[*out].members.clone(), d.mats[*out].rows), (vec!["model.layers.0.conv.out_proj.weight".to_string()], 256));
        assert!(super::super::read_at_least(&d).contains(&(*w, 256 * 7)));
        // (an attention layer: q, k, v and the gate's four rows, 516, padded to 576; the gate a head's one value at its row after the values')
        for (l, window) in [(1, 0), (2, 16)] {
            let [Op::Linear { w: qkv, .. }, Op::Attn(a), Op::Linear { x: Slot::Att, y: Slot::O, .. }, ..] = &d.layers[l][..] else {
                panic!("{:?}", d.layers[l])
            };
            assert_eq!((a.stride, a.window, a.gate), (576, window, Some(GateAt { off: 512, step: 1, norm: false, head: true })), "layer {l}");
            let it = &d.mats[*qkv];
            assert_eq!((it.rows, it.members.len(), it.members.last().map(String::as_str)), (576, 5, Some(crate::weights::ZERO_ROWS)), "layer {l}");
            assert!(it.members[3].ends_with(&format!("layers.{l}.self_attn.gate_proj.weight")), "{:?}", it.members);
        }
        // (the full layers' rotary turns half the head's pairs at exponents over the whole head, the sliding layers' every pair: a table each)
        let rope = |l: usize| d.layers[l].iter().find_map(|o| if let Op::Attn(a) = o { a.rope } else { None }).unwrap();
        let (full, sliding) = (rope(1), rope(2));
        assert_eq!(((full.span, full.pairs), (sliding.span, sliding.pairs)), ((64, 16), (64, 32)));
        assert_eq!((d.ropes[full.table].theta, d.ropes[full.table].dim, d.ropes[full.table].pairs), (1e6, 64, 16));
        assert_eq!((d.ropes[sliding.table].theta, d.ropes[sliding.table].dim, d.ropes[sliding.table].pairs), (1e4, 64, 32));
        // (the description has no loader of the dynamic route: it is the one-GPU route's, as every family the dense lowering takes)
        assert!(super::super::split::loader(&conv).is_err());
        // (a model of attention layers alone holds no state)
        let gated = lfm(&["full_attention", "sliding_attention"]);
        let g = super::super::split::lowered_described(&gated, 2, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(g.states.is_empty() && g.width(Slot::Xc) == 0 && g.layers.iter().flatten().any(|o| matches!(o, Op::Attn(a) if a.gate.is_some_and(|x| x.head))));
        // (without the norm after each block: the plain add, the same mixers)
        let bare = config(&["conv", "full_attention"], serde_json::json!({"use_sandwich_norm": false}));
        let b = dense(&bare, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(b.final_norm.is_some() && matches!(b.layers[0][1], Op::ShortConv { .. }) && matches!(b.layers[0][3], Op::NormAdd { .. }), "{:?}", b.layers[0]);
        // (refused by name: the kind's biases; more taps than the kernel takes)
        let e = dense(&config(&["conv"], serde_json::json!({"conv_bias": true})), vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("layer 0's short convolution has biases") && e.contains("does not run yet"), "{e}");
        let e = dense(&config(&["conv"], serde_json::json!({"conv_L_cache": 17})), vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("17 taps, where the kernel takes 1 to 16"), "{e}");
        assert!(dense(&config(&["conv"], serde_json::json!({"conv_L_cache": 16})), vec![2], 4096).is_ok());
    }

    /// Mistral Large's small model's config (tests/fixtures/mistral_tiny_manifest.json) with `keys` over it, described.
    fn mistral_tiny(keys: serde_json::Value) -> Described {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/mistral_tiny_manifest.json")).unwrap()).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// Mistral Large's small model (the logits checks' random one) lowers whole by the planner's choice of a lowering: the description reads every tensor
    /// of its manifest at the manifest's shape and the lowering names every one that is not a block of experts' own, the rotary's learned factors among
    /// them. Every layer's queries are one product and scaled by position; layers 3 and 7 have no positions (no shared key part, heads of 128 from the
    /// latent alone) beside layers with 64 rotated channels, turned by the one table of YaRN's frequencies times the learned factors; layer 7 attends to
    /// layer 3's latents (its ring; no kv_a, no norm, no ring of latents of its own) and keeps its own indexer's keys; layers 2, 5 and 6 take the picks of
    /// the layer before; an indexer of a layer's own reads the layer's input through a LayerNorm and scales its queries by position. The first layer's
    /// feed-forward is the dense MLP, the others' softmax-routed experts beside a shared MLP; the head is its own matrix, soft-capped at 30. A stage that
    /// would part a layer from the latents it attends to is refused in words.
    #[test]
    fn the_random_mistral_large_lowers_with_every_tensor_named() {
        use super::super::mla::{MlaIn, MlaOp};
        use super::super::Stage;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/mistral_tiny_manifest.json")).unwrap()).unwrap();
        let kinds = mistral_tiny(serde_json::json!({}));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = super::super::split::lowered_described(&kinds, 8, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(super::super::unnamed(&d), None);
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).cloned().chain(d.small.iter().flat_map(|s| s.split('|').map(String::from))).collect();
        // (a block of experts reads its own tensors: the router, the experts' and the shared MLP's matrices)
        let own: std::collections::BTreeSet<String> = have.iter().filter(|n| n.contains(".gate.weight") || n.contains("experts.")).cloned().collect();
        assert!(named.is_disjoint(&own) && named.union(&own).cloned().collect::<std::collections::BTreeSet<_>>() == have);
        assert_eq!(d.small.last().map(String::as_str), Some("lerope.alpha"));
        // (one table: YaRN's frequencies, the learned factors' tensor named; the head capped)
        assert_eq!((d.ropes.len(), d.ropes[0].pairs, d.ropes[0].learned.as_deref(), d.ropes[0].scaled.is_some()), (1, 32, Some("lerope.alpha"), true));
        assert_eq!((d.softcap, d.lm, d.final_norm.is_none(), d.states.len()), (30.0, d.embed + 1, true, 0));
        let ops: Vec<&MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
        assert_eq!(ops.len(), 8);
        // (seven layers' latents and five indexers' keys: layer 7 has no ring of latents)
        assert_eq!(d.rings.len(), 7 + 5);
        for (l, a) in ops.iter().enumerate() {
            let (turns, full) = (l % 4 != 3, ![2, 5, 6].contains(&l));
            assert_eq!(
                (a.heads, a.kv_rank, a.v, a.q_rank, a.nope, a.rope),
                (2, 64, 64, 0, if turns { 64 } else { 128 }, if turns { 64 } else { 0 }),
                "layer {l}"
            );
            assert_eq!(a.rot.map(|r| (r.table, r.index)), turns.then_some((0, if full { 64 } else { 0 })), "layer {l}");
            assert_eq!((a.indexer.is_some(), a.lent.is_some(), a.pos_scale.is_some()), (full, !full, true), "layer {l}");
            assert_eq!(matches!(a.input, MlaIn::Borrowed { .. }), l == 7, "layer {l}");
            let r = &d.rings[a.ring];
            assert_eq!((r.d, r.values), (64 + a.rope, false), "layer {l}");
            if let Some(x) = &a.indexer {
                assert_eq!(
                    (x.pick.heads, x.dim, x.pick.ratio, x.pick.top_k, x.pick.tail, x.q_in, x.pos_scale),
                    (4, 128, 1, 8, false, Some(1e-6), true),
                    "layer {l}"
                );
                assert_eq!(
                    (d.rings[x.ring()].d, d.small[x.scale_b].as_str()),
                    (256, format!("layers.{l}.attention.indexer.ssmax_scaling.b").as_str()),
                    "layer {l}"
                );
                assert_eq!(d.small[x.q_bias], format!("layers.{l}.attention.indexer.q_input_norm.bias"), "layer {l}");
            }
            let (ss, sb) = a.pos_scale.unwrap();
            assert_eq!(
                (d.small[ss].as_str(), d.small[sb].as_str(), d.small[a.kv_b].as_str()),
                (
                    format!("layers.{l}.attention.ssmax_scaling.s").as_str(),
                    format!("layers.{l}.attention.ssmax_scaling.b").as_str(),
                    format!("layers.{l}.attention.wkv_b.weight").as_str()
                )
            );
            assert_eq!(d.mats[a.q_b].members, [format!("layers.{l}.attention.wq.weight")], "layer {l}");
            assert_eq!(d.mats[a.o].members, [format!("layers.{l}.attention.wo.weight")], "layer {l}");
        }
        // (layer 7 reads layer 3's ring, of the same width; a shared layer's picks are over the keys of the layer that made them)
        assert_eq!((ops[7].ring, ops[7].input), (ops[3].ring, MlaIn::Borrowed { from: ops[3].ring }));
        assert_ne!(ops[7].indexer.as_ref().unwrap().ring(), ops[3].indexer.as_ref().unwrap().ring());
        assert_eq!(ops[2].lent.as_ref().map(|p| p.keys), ops[1].indexer.as_ref().map(|x| x.pick.keys));
        assert_eq!(ops[6].lent.as_ref().map(|p| p.keys), ops[4].indexer.as_ref().map(|x| x.pick.keys));
        // (the scratch is made for every layer's shape: `MlaRun::new` takes the most of each over the operations)
        assert!(ops.iter().all(|a| a.check().is_ok()));
        // (the feed-forwards: the dense MLP, then seven blocks of softmax-routed experts with a shared MLP)
        assert!(d.layers[0].iter().any(|o| matches!(o, Op::GatedAct { inter: 512, .. })));
        assert_eq!(d.layers.iter().flatten().filter(|o| matches!(o, Op::Moe(_))).count(), 7);
        for (_, m, _) in super::super::experts::of_layers(&kinds, (0, 8), 2) {
            let (c, shared) = super::super::experts::cfg_shared(m, 256, 128).unwrap_or_else(|e| panic!("{}", e.msg));
            c.check().unwrap_or_else(|e| panic!("{}", e.msg));
            assert_eq!((c.experts, c.router.top_k, c.router.groups, c.router.scale, c.router.renorm, shared.is_some()), (16, 4, None, 1.0, true, false));
        }
        // (a stage that begins after layer 3 holds layer 7 without the latents it attends to)
        let e = latent_moe(&kinds, vec![2], 4096, &Stage { layers: (4, 8), first: false, last: true }).unwrap_err().msg;
        assert_eq!(e, split_apart_latents(7, 6));
        // (stages that keep them together lower: every operation's tensors named in each)
        for st in [Stage { layers: (0, 3), first: true, last: false }, Stage { layers: (3, 8), first: false, last: true }] {
            let part = latent_moe(&kinds, vec![2], 4096, &st).unwrap_or_else(|e| panic!("{st:?}: {}", e.msg));
            assert_eq!(part.small.last().map(String::as_str), Some("lerope.alpha"), "{st:?}");
        }
        // (where the release rounds its logits is not asked: the executor's are floats; a scaled head is not one it computes here)
        let mut once = kinds.clone();
        once.desc.head.rounding = crate::runtime::kinds::Rounding::Once;
        assert!(latent_moe(&once, vec![2], 4096, &Stage::whole(8)).is_ok());
        once.desc.head.scale = 0.5;
        assert!(latent_moe(&once, vec![2], 4096, &Stage::whole(8)).unwrap_err().msg.contains("the executor's is unscaled"));
    }

    /// AliceAI as released (its recorded header) lowers whole by the planner's choice of a lowering (`split::lowered_described`: the depth mix around
    /// a gated full attention and no latent one is `depth_gated`'s): its 48 layers, 36 of the Kimi delta attention (the seven matrices and four small
    /// tensors of the operations whose gates are two products each, the forget gate with no bound: a bound of 0) and 12 of the gated attention of
    /// heads of 256 in rings of two key-value heads, each before its block of experts; every depth mix's norm one plus its weight; 12 groups of 4
    /// layers, the first layer's attention with no mix of its own (its norm's weight in the mix's two places, the mix of no closed group being the
    /// embedding); two states a delta layer. Every tensor of the description is named at the checkpoint's shape, and a split's stages hold their own
    /// layers. The small model of the logits checks lowers the same way; what the kernels do not take is refused by name.
    #[test]
    fn alice_ai_lowers_on_the_depth_mix() {
        use super::super::{DepthMixOp, Stage};
        let (text, shapes) = header("AliceAI-Foundation-80B-A3B-Base.json");
        assert_eq!(crate::runtime::config::ModelConfig::parse(&text).unwrap().family(), Some(crate::support::Family::Ling));
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        for (name, s) in &kinds.shapes {
            assert_eq!(Some(s), shapes.get(name), "{name}");
        }
        let d = super::super::split::lowered_described(&kinds, 48, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.family, super::super::unnamed(&d), d.layers.len()), (DEPTH_GATED, None, 48));
        assert_eq!((d.mats.len(), d.small.len(), d.states.len(), d.rings.len(), d.ropes.len()), (36 * 7 + 12 * 2 + 2, 8 + 35 * 10 + 12 * 8 + 3, 72, 12, 1));
        assert_eq!((d.embed, d.lm, d.final_norm, d.width(Slot::Blk), d.width(Slot::Mix)), (276, 277, None, 12 * 2048, 3 * 4096));
        assert_eq!((d.ropes[0].dim, d.ropes[0].pairs, d.ropes[0].theta), (64, 32, 1e6));
        for (l, ops) in d.layers.iter().enumerate() {
            let mixes: Vec<&DepthMixOp> = ops.iter().filter_map(|o| if let Op::DepthMix(m) = o { Some(m) } else { None }).collect();
            assert_eq!(mixes.len(), if l == 47 { 3 } else { 2 }, "layer {l}");
            assert!(mixes.iter().all(|m| m.plus1 && m.eps == 1e-6), "layer {l}");
            // (the groups closed before the layer; a layer that opens one closes the partial sum into the next source)
            let (before, starts) = (l.div_ceil(4), l % 4 == 0);
            assert_eq!((mixes[0].add, mixes[0].nb, mixes[0].push), (l > 0, before, starts.then_some(before)), "layer {l}");
            assert_eq!((mixes[1].add, mixes[1].nb, mixes[1].push), (true, l / 4 + 1, None), "layer {l}");
            let p = format!("model.layers.{l}.");
            assert_eq!(d.small[mixes[0].w], format!("{p}input_layernorm.weight"), "layer {l}");
            assert_eq!(d.small[mixes[1].w], format!("{p}post_attention_layernorm.weight"), "layer {l}");
            assert_eq!(
                (d.small[mixes[1].w_n].as_str(), d.small[mixes[1].w_p].as_str()),
                (format!("{p}mlp_res_norm_weight").as_str(), format!("{p}mlp_res_proj.weight").as_str())
            );
            if l == 0 {
                assert_eq!((mixes[0].w_n, mixes[0].w_p), (mixes[0].w, mixes[0].w), "the first attention reads the embedding");
            } else {
                assert_eq!(
                    (d.small[mixes[0].w_n].as_str(), d.small[mixes[0].w_p].as_str()),
                    (format!("{p}attn_res_norm_weight").as_str(), format!("{p}attn_res_proj.weight").as_str())
                );
            }
            assert!(matches!(ops[ops.len() - if l == 47 { 2 } else { 1 }], Op::Moe(m) if m.block == l && m.x == Slot::H && m.y == Slot::O), "layer {l}");
            if l % 4 == 3 {
                assert_eq!(ops.len() - usize::from(l == 47), 6, "layer {l}");
                let Some(Op::Attn(a)) = ops.get(2) else { panic!("layer {l}: {:?}", ops.get(2)) };
                assert_eq!((a.d, a.nq, a.nk, a.stride, a.q_step, a.ring), (256, 16, 2, 2 * 16 * 256 + 2 * 2 * 256, 512, l / 4), "layer {l}");
                let Op::Linear { w, .. } = ops[1] else { panic!("layer {l}") };
                assert_eq!(d.mats[w].members, ["q", "k", "v"].map(|x| format!("{p}self_attn.{x}_proj.weight")), "layer {l}");
                assert_eq!((d.mats[w].rows, d.mats[w + 1].members.as_slice()), (9216, [format!("{p}self_attn.o_proj.weight")].as_slice()), "layer {l}");
            } else {
                assert_eq!(ops.len(), 13, "layer {l}");
                let Some(&Op::KdaDelta { a_log, dt_bias, heads, bound, .. }) = ops.iter().find(|o| matches!(o, Op::KdaDelta { .. })) else {
                    panic!("layer {l}")
                };
                assert_eq!((heads, bound), (32, 0.0), "layer {l}: the forget gate with no bound");
                assert_eq!(
                    (d.small[a_log].as_str(), d.small[dt_bias].as_str()),
                    (format!("{p}linear_attn.a_log_bias").as_str(), format!("{p}linear_attn.dt_bias").as_str())
                );
                let Op::Linear { w, .. } = ops[1] else { panic!("layer {l}") };
                let at = |x: &str| format!("{p}linear_attn.{x}.weight");
                let named: Vec<Vec<String>> = d.mats[w..w + 7].iter().map(|m| m.members.clone()).collect();
                assert_eq!(
                    named,
                    [
                        vec![at("q_proj"), at("k_proj"), at("v_proj")],
                        vec![at("o_proj")],
                        vec![at("f_a_proj")],
                        vec![at("f_b_proj")],
                        vec![at("g_a_proj")],
                        vec![at("g_b_proj")],
                        vec![at("b_proj")]
                    ],
                    "layer {l}"
                );
                assert_eq!(
                    d.mats[w..w + 7].iter().map(|m| (m.rows, m.cols)).collect::<Vec<_>>(),
                    [(12288, 2048), (2048, 4096), (128, 2048), (4096, 128), (128, 2048), (4096, 128), (32, 2048)]
                );
                let Some(&Op::KdaConv { w: conv, c, row, w32, .. }) = ops.iter().find(|o| matches!(o, Op::KdaConv { .. })) else { panic!("layer {l}") };
                assert_eq!((c, row, w32, d.forms.contains(&(conv, super::super::SmallForm::Joined))), (12288, 12288, false, true), "layer {l}");
                assert_eq!(d.small[conv], ["q", "k", "v"].map(|x| format!("{p}linear_attn.{x}_conv1d.weight")).join("|"), "layer {l}");
            }
        }
        let Some(Op::DepthMix(last)) = d.layers[47].last() else { panic!("no final mix") };
        assert_eq!((last.add, last.nb, last.push, d.small[last.w].as_str()), (true, 12, None, "model.norm.weight"));
        assert_eq!((d.small[last.w_n].as_str(), d.small[last.w_p].as_str()), ("model.attnres_final.res_norm_weight", "model.attnres_final.res_proj.weight"));
        assert_eq!(d.states.iter().step_by(2).copied().collect::<Vec<_>>(), vec![3 * 3 * 4096 * 2; 36]);
        assert_eq!(d.states.iter().skip(1).step_by(2).copied().collect::<Vec<_>>(), vec![32 * 128 * 128 * 4; 36]);
        // (a split's second stage: its layers' tensors and states alone, the first of them not adding a layer's output it does not have, and no head before it)
        let tail = depth_gated(&kinds, vec![2], 4096, &Stage { layers: (24, 48), first: false, last: true }).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((tail.states.len(), tail.rings.len(), tail.layers[..24].iter().all(Vec::is_empty), super::super::unnamed(&tail)), (36, 6, true, None));
        assert!(matches!(tail.layers[24][0], Op::DepthMix(m) if !m.add && m.nb == 6 && m.push == Some(6)));
        let head = depth_gated(&kinds, vec![2], 4096, &Stage { layers: (0, 24), first: true, last: false }).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(matches!(head.layers[23].last(), Some(Op::Add { x: Slot::O })) && head.small.iter().all(|n| !n.contains("attnres_final")));
        // (the small model of the logits checks: four layers, the third the attention, groups of two)
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/alice_tiny_manifest.json")).unwrap()).unwrap();
        let tiny = |keys: serde_json::Value| {
            let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
            cfg.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
            crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg))
        };
        let small = tiny(serde_json::json!({}));
        let named: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        assert_eq!(small.names().into_iter().collect::<std::collections::BTreeSet<_>>(), named);
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(small.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let s = super::super::split::lowered_described(&small, 4, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((s.family, super::super::unnamed(&s), s.states.len(), s.rings.len(), s.width(Slot::Blk)), (DEPTH_GATED, None, 6, 1, 2 * 256));
        // (what the kernels do not take, by name)
        let refused = |keys: serde_json::Value, what: &str| {
            let e = depth_gated(&tiny(keys), vec![2], 4096, &Stage::whole(4)).unwrap_err().msg;
            assert!(e.contains(what), "{e}");
        };
        refused(serde_json::json!({"linear_key_head_dim": 64, "linear_value_head_dim": 64}), "heads of 128");
        refused(serde_json::json!({"linear_conv_kernel_dim": 3}), "convolutions of 3 taps");
        refused(serde_json::json!({"head_dim": 128}), "heads of 256");
    }

    /// Ling's small model's config (tests/fixtures/ling_tiny_manifest.json) with `keys` over it, described.
    fn ling_tiny(keys: serde_json::Value) -> Described {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/ling_tiny_manifest.json")).unwrap()).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// dots3.note's small model (the logits checks' random one) lowers by the lowering of the latent attention on plain residuals, every tensor of its
    /// description named: its indexed layers' operations an indexer of their own and no window, turning by the first table (base 8e7); its sliding layers'
    /// a window of 9 and no indexer over latents of 1,024 + 64, turning by a second table (base 5e4); each a gate a head, both latents' norms' weights
    /// scaled at load, and its shared key part's norm the operation's last small tensor.
    #[test]
    fn dots3s_two_sorts_of_latent_attention_lower_with_their_own_rotaries() {
        use super::super::mla::MlaOp;
        use super::super::Stage;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/dots3_tiny_manifest.json")).unwrap()).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = latent_moe(&kinds, vec![2], 4096, &Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(super::super::unnamed(&d), None);
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).cloned().chain(d.small.iter().flat_map(|s| s.split('|').map(String::from))).collect();
        // (a layer of experts holds its own: every tensor of its block's roles but its norm)
        let held: std::collections::BTreeSet<String> = kinds
            .desc
            .blocks
            .iter()
            .zip(&kinds.blocks)
            .filter(|(b, _)| matches!(b.body, Body::Ffn(crate::runtime::kinds::Ffn::Moe(_))))
            .flat_map(|(_, roles)| roles.iter().filter(|(r, _)| r != "norm_in").flat_map(|(_, s)| s.names()))
            .collect();
        assert_eq!(named, kinds.names().difference(&held).cloned().collect());
        let mla: Vec<&MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
        let shape = |a: &MlaOp| (a.heads, a.kv_rank, a.indexer.is_some(), a.window, a.rot.map(|r| r.table), a.head_gate.is_some());
        assert_eq!(
            mla.iter().map(|a| shape(a)).collect::<Vec<_>>(),
            [
                (4, 128, true, None, Some(0), true),
                (2, 1024, false, Some(9), Some(1), true),
                (2, 1024, false, Some(9), Some(1), true),
                (4, 128, true, None, Some(0), true)
            ]
        );
        assert_eq!((d.ropes.len(), d.ropes[0].theta, d.ropes[1].theta), (2, 80_000_000.0, 50_000.0));
        // (the latents' rings: the sliding layers' their window's (9), paged in a group of their own that keeps the window and a chunk of blocks, and
        // every position's where not paged; the indexed layers' every position's, beside their indexers' keys, and their pages 12-bit where asked for, the
        // sliding layers' bf16)
        let lat = |a: &MlaOp| (d.rings[a.ring].d, d.rings[a.ring].window, d.rings[a.ring].by_position, d.rings[a.ring].rows(4096, 256));
        assert_eq!(mla.iter().map(|a| lat(a)).collect::<Vec<_>>(), [(192, 0, true, 4096), (1088, 9, true, 4096), (1088, 9, true, 4096), (192, 0, true, 4096)]);
        let seq = super::super::SeqRoom::of(&d, 4096, 256);
        let (group, windows) = super::super::rows::ring_groups(&d.rings, &vec![true; d.rings.len()]);
        let sliding = group[mla[1].ring];
        assert_eq!((windows[sliding], seq.least[sliding], seq.least[group[mla[0].ring]]), ((9, 1), (9 + 256usize).div_ceil(16) + 1, 4096 / 16 + 1));
        let twelve = super::super::rows::twelve_bit_rings(&d);
        assert!(twelve[mla[0].ring].is_some() && twelve[mla[1].ring].is_none() && twelve[mla[2].ring].is_none());
        for (l, a) in mla.iter().enumerate() {
            let (w, eps) = a.k_rope_norm.unwrap_or_else(|| panic!("layer {l}: no norm of the shared key part"));
            assert!(d.small[w].ends_with(&format!("layers.{l}.self_attn.k_rope_only_layernorm.weight")) && eps == 1e-5, "layer {l}: {}", d.small[w]);
            let scaled: Vec<usize> = d.forms.iter().filter(|f| matches!(f.1, super::super::SmallForm::Scaled(_))).map(|f| f.0).collect();
            assert!(scaled.contains(&a.q_norm) && scaled.contains(&a.kv_norm), "layer {l}");
        }
    }

    /// The Kimi delta attention on plain residuals (Ling's layout with every feed-forward a dense MLP): groups of three layers, two of the delta attention
    /// and a latent attention closing each. A delta layer is GLM-5.3-Flash's operations with its gates' products full rank: q, k and v one product, the
    /// three convolutions one small tensor, the decay's, beta's and the output gate's products of the layer's input, the rule, the gated norm, o; its two
    /// states a sequence are the description's (the convolutions' last three inputs in bf16, the rule's [heads, 128, 128] in fp32), so the plan counts
    /// them. A latent layer's queries are one product of the layer's input and its gate one value a head, a small tensor after kv_b. Every tensor of the
    /// description is named, and a stage of a split holds its own layers' states alone. Heads of another size and convolutions of other taps are refused
    /// by name; a forget gate with no lower bound (the softplus decay) is the rule's own option, a bound of 0 to its operation.
    #[test]
    fn the_delta_attention_lowers_on_plain_residuals() {
        use super::super::mla::{MlaIn, MlaOp};
        use super::super::Stage;
        let kinds = ling_tiny(serde_json::json!({"first_k_dense_replace": 6}));
        let d = latent_moe(&kinds, vec![2], 4096, &Stage::whole(6)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(super::super::unnamed(&d), None);
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).cloned().chain(d.small.iter().flat_map(|s| s.split('|').map(String::from))).collect();
        assert_eq!(named, kinds.names());
        let delta: Vec<bool> = d.layers.iter().map(|ops| ops.iter().any(|o| matches!(o, Op::KdaDelta { .. }))).collect();
        assert_eq!(delta, [true, true, false, true, true, false]);
        // (two heads of 128: 768 channels of q, k and v, each its last three inputs in bf16; the rule's two heads of 128 x 128 in fp32)
        assert_eq!(d.states, [3 * 3 * 256 * 2, 2 * 128 * 128 * 4].repeat(4));
        assert_eq!(
            (d.width(Slot::Mix), d.width(Slot::Xc), d.width(Slot::Qo), d.width(Slot::Iq), d.width(Slot::Ba), d.width(Slot::Att)),
            (768, 768, 256, 256, 8, 256)
        );
        let Op::KdaDelta { a_log, dt_bias, state, heads, bound, .. } = d.layers[1].iter().find(|o| matches!(o, Op::KdaDelta { .. })).unwrap().clone() else {
            panic!()
        };
        assert_eq!(
            (d.small[a_log].as_str(), d.small[dt_bias].as_str(), state, heads, bound),
            ("model.layers.1.attention.A_log", "model.layers.1.attention.dt_bias", 3, 2, -5.0)
        );
        let conv = d.layers[1].iter().find_map(|o| if let Op::KdaConv { w, state, c, row, w32 } = *o { Some((w, state, c, row, w32)) } else { None }).unwrap();
        assert_eq!((d.small[conv.0].split('|').count(), conv.1, conv.2, conv.3, conv.4), (3, 2, 768, 768, false));
        assert!(d.forms.iter().any(|f| f.0 == conv.0));
        let lins: Vec<(Vec<String>, Slot)> =
            d.layers[1].iter().filter_map(|o| if let Op::Linear { w, y, .. } = *o { Some((d.mats[w].members.clone(), y)) } else { None }).collect();
        let at = |n: &str| lins.iter().find(|(m, _)| m.iter().any(|x| x.ends_with(n))).map(|x| (x.0.len(), x.1));
        assert_eq!(
            (
                at("attention.q_proj.weight"),
                at("attention.f_proj.weight"),
                at("attention.g_proj.weight"),
                at("attention.b_proj.weight"),
                at("attention.o_proj.weight")
            ),
            (Some((3, Slot::Mix)), Some((1, Slot::Qo)), Some((1, Slot::Iq)), Some((1, Slot::Ba)), Some((1, Slot::O)))
        );
        // (the latent layers: the queries one product, the key-value latent's own, no query latent to norm; the gate a head a small tensor)
        let mla: Vec<&MlaOp> = d.layers.iter().flatten().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }).collect();
        assert_eq!(mla.len(), 2);
        for (a, l) in mla.iter().zip([2, 5]) {
            let p = format!("model.layers.{l}.attention");
            let MlaIn::Direct { kv_a } = a.input else { panic!("{:?}", a.input) };
            assert_eq!((a.q_rank, a.gate, a.small_count(), a.mat_count(), a.rot.map(|r| r.index)), (0, false, 3, 3, Some(0)));
            assert_eq!(
                (d.mats[a.q_b].members[0].as_str(), d.mats[kv_a].members[0].as_str(), d.mats[a.o].members[0].as_str()),
                (format!("{p}.q_proj.weight").as_str(), format!("{p}.kv_a_proj_with_mqa.weight").as_str(), format!("{p}.dense.weight").as_str())
            );
            assert_eq!(
                (d.small[a.kv_norm].as_str(), d.small[a.kv_b].as_str(), d.small[a.head_gate.unwrap()].as_str()),
                (format!("{p}.kv_a_layernorm.weight").as_str(), format!("{p}.kv_b_proj.weight").as_str(), format!("{p}.g_proj.weight").as_str())
            );
            assert!(a.f8_small().contains(&a.head_gate.unwrap()));
        }
        assert_eq!((d.rings.len(), d.ropes.len(), d.lm, d.embed + 1), (2, 1, d.mats.len() - 1, d.mats.len() - 1));
        // (a split's second stage: its three layers' states, numbered from its own first)
        let tail = latent_moe(&kinds, vec![2], 4096, &Stage { layers: (3, 6), first: false, last: true }).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((tail.states.len(), tail.rings.len(), tail.layers[..3].iter().all(Vec::is_empty)), (4, 1, true));
        // (what the kernels do not take, by name)
        let refused = |keys: serde_json::Value, what: &str| {
            let e = latent_moe(&ling_tiny(keys), vec![2], 4096, &Stage::whole(6)).unwrap_err().msg;
            assert!(e.contains(what), "{e}");
        };
        refused(serde_json::json!({"first_k_dense_replace": 6, "head_dim": 64}), "heads of 128");
        refused(serde_json::json!({"first_k_dense_replace": 6, "short_conv_kernel_size": 3}), "convolutions of 3 taps");
        // (a forget gate with no lower bound, its softplus decay, is the delta rule's own option: the bound its operation takes is 0)
        let free = latent_moe(&ling_tiny(serde_json::json!({"first_k_dense_replace": 6, "kda_safe_gate": false})), vec![2], 4096, &Stage::whole(6)).unwrap();
        assert!(free.layers.iter().flatten().any(|op| matches!(op, Op::KdaDelta { bound, .. } if *bound == 0.0)));
        assert!(d.layers.iter().flatten().any(|op| matches!(op, Op::KdaDelta { bound, .. } if *bound == -5.0)));
        // (a gate a channel on the latent attention is its own product, which no fused input product of this lowering holds)
        refused(serde_json::json!({"first_k_dense_replace": 6, "gated_attention_proj_granularity_type": "element_wise"}), "a latent attention's gate of");
    }

    /// Ling's small model (the logits checks' random one) lowers whole by the planner's choice of a lowering: the description reads every tensor of its
    /// manifest at the manifest's shape and the lowering names every one that is not a block of experts' own; four delta layers' states a sequence and two
    /// latent layers' rings; the first layer's feed-forward the dense MLP, the others' blocks of experts whose choice is made inside the best 2 of 4 groups,
    /// with the limits on the activated gate the config's lists give a layer: the experts' on the last three layers, the shared MLP's, another, on the last
    /// two. The family has no row in the table of what the engine runs: its random model is a case of the checks.
    #[test]
    fn the_random_ling_lowers_with_every_tensor_named() {
        use crate::moe::Act;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/ling_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = ling_tiny(serde_json::json!({}));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = super::super::split::lowered_described(&kinds, 6, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(super::super::unnamed(&d), None);
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).cloned().chain(d.small.iter().flat_map(|s| s.split('|').map(String::from))).collect();
        // (a block of experts reads its own tensors: the router, its choice bias, the experts' and the shared MLP's matrices)
        let own: std::collections::BTreeSet<String> = have.iter().filter(|n| n.contains(".mlp.gate.") || n.contains("experts.")).cloned().collect();
        assert!(named.is_disjoint(&own) && named.union(&own).cloned().collect::<std::collections::BTreeSet<_>>() == have);
        assert_eq!((d.states.len(), d.rings.len(), d.lm, d.final_norm.is_none()), (8, 2, d.embed + 1, true));
        let ffn: Vec<Option<Act>> =
            d.layers.iter().map(|ops| ops.iter().find_map(|o| if let Op::GatedAct { act, .. } = o { Some(*act) } else { None })).collect();
        assert_eq!(ffn, [Some(Act::SwiGlu { limit: None }), None, None, None, None, None]);
        assert_eq!(d.layers.iter().flatten().filter(|o| matches!(o, Op::Moe(_))).count(), 5);
        let after = |l: f32| Act::SwiGluAfter { limit: l };
        let plain = Act::SwiGlu { limit: None };
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 6), 2)
            .map(|(ix, m, _)| {
                let (c, shared) = super::super::experts::cfg_shared(m, 256, 128).unwrap_or_else(|e| panic!("{}", e.msg));
                c.check().unwrap_or_else(|e| panic!("{}", e.msg));
                assert_eq!((c.experts, c.router.top_k, c.router.groups, c.router.scale, c.router.renorm), (16, 4, Some((4, 2)), 2.5, true));
                (ix.layer, c.act, shared)
            })
            .collect();
        assert_eq!(
            blocks,
            [(1, plain, None), (2, plain, None), (3, after(1.0), Some(plain)), (4, after(1.0), Some(after(0.75))), (5, after(0.5), Some(after(1.5)))]
        );
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Ling));
        // (the blocks are not alike: one of each activation is what the engine's one scratch is made for, `Dyn::new`. Made for the first alone it held
        // no rows for the limited layers' activation: their kernels wrote past it on a GPU)
        let acts: Vec<Act> = blocks.iter().map(|b| b.1).collect();
        assert_eq!(crate::moe::first_of_each(&acts), [0, 2, 4]);
    }

    /// Hunyuan's small model's config (tests/fixtures/hunyuan_tiny_manifest.json) with `keys` over it, described.
    fn hunyuan_tiny(keys: serde_json::Value) -> Described {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let text = std::fs::read_to_string(root.join("tests/fixtures/hunyuan_tiny_manifest.json")).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        cfg.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// Hunyuan's small model is in the release's form (Hy4 Flash's: bf16, its streams' and hyper-head's mixing tensors, sinks, choice bias and indexer's
    /// small products fp32, the n-gram memory's compressed vocabulary int32): each of its tensors is in the type the recorded header's tensor of its name
    /// stores (the layer and expert numbers aside), so the logits case of the release is this one, no case of its own.
    #[test]
    fn the_small_hunyuan_is_stored_as_the_release_is() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |p: &str| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(root.join(p)).unwrap()).unwrap() };
        let (h, manifest) = (read("tests/fixtures/headers/Hy4-flash.json"), read("tests/fixtures/hunyuan_tiny_manifest.json"));
        let released: std::collections::HashMap<&str, &str> =
            h["groups"].as_array().unwrap().iter().map(|g| (g["mask"].as_str().unwrap(), g["dtype"].as_str().unwrap())).collect();
        let tensors = manifest["tensors"].as_array().unwrap();
        assert_eq!(tensors.len(), 186);
        for t in tensors {
            let (name, dtype) = (t[0].as_str().unwrap(), t[1].as_str().unwrap());
            assert_eq!(released.get(crate::sizes::masked(name).as_str()), Some(&dtype), "{name}");
        }
    }

    /// Hunyuan's small model (the logits checks' random one) lowers whole by the planner's choice of a lowering (`latent_streams`): the description reads
    /// every tensor of its manifest at the manifest's shape and the lowering names every one that is not a block of experts' own. A layer is the streams'
    /// weighed sum into the latent attention (its q latent, gate and key-value latent one product, its sinks), the attention's post-norm in place, each
    /// stream's own add of it, the same around the feed-forward; the last layer's hyper-head and final norm. The first and third layers' latent attention
    /// picks by its indexer of groups (groups of 4, the best 2 closed before the query's own, then its own up to it; its products of each normed key, its
    /// position term and its norm after the latent's small tensors, its keys a ring of their own, its queries' and groups' trailing 64 channels turned by
    /// the layer's rotary, of 10,000,000); the second and fourth read a window of 16, no indexer. The second and third layers' n-gram memory before their
    /// attention: its rows through the checkpoint's compressed vocabulary (made the vocabulary's length, its hash's numbers made from it), each table's row
    /// normed, its keys' and value's product into Gu and its normed add, the pad token's rows adding nothing; a state of its last two ids, its table on the
    /// host. The streams' projections, the hyper-head's, the sinks, the groups' four and the memory's six are read in fp32, as the kernels read them; the
    /// experts' latent and the memory's products are the slots' widths. Refused by name: a window beside an indexer's picks, an indexer of groups a later
    /// layer shares, streams rounded as transformers' bf16, an n-gram embedding of another form.
    #[test]
    fn the_random_hunyuan_lowers_with_every_tensor_named() {
        use super::super::mla::{IdxKeys, KeyNorm, MlaIn};
        use super::super::Stage;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/hunyuan_tiny_manifest.json")).unwrap()).unwrap();
        let kinds = hunyuan_tiny(serde_json::json!({}));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        // (the compressed vocabulary's length is the checkpoint's own: the description gives it no shape)
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let want = (!t[0].as_str().unwrap().ends_with("lookup_table")).then_some(&shape);
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), want, "{}", t[0]);
        }
        let d = super::super::split::lowered_described(&kinds, 4, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.family, super::super::unnamed(&d)), ("Hunyuan", None));
        // (a small tensor's name: its tensors joined, or none for one made of no tensor's values)
        let named: std::collections::BTreeSet<String> = d
            .mats
            .iter()
            .flat_map(|it| it.members.iter())
            .filter(|m| *m != crate::weights::ZERO_ROWS)
            .cloned()
            .chain(d.small.iter().flat_map(|s| s.split('|')).filter(|s| !s.is_empty()).map(String::from))
            .collect();
        // (a block of experts reads its own tensors: the router, its choice bias, the latent's projections, the experts' and the shared MLP's matrices)
        let own: std::collections::BTreeSet<String> =
            have.iter().filter(|n| n.contains(".mlp.") && !n.ends_with("norm.weight") && !n.contains(".layers.0.")).cloned().collect();
        assert!(named.is_disjoint(&own) && named.union(&own).cloned().collect::<std::collections::BTreeSet<_>>() == have);
        assert_eq!((d.states.clone(), d.rings.len(), d.ropes.len(), d.lm, matches!(d.first, Op::Streams)), (vec![8, 8], 6, 2, d.embed + 1, true));
        assert!(d.host.len() == 2 && d.host.iter().all(|&k| d.mats[k].members[0].ends_with("engram_layer.multi_head_embedding.embedding.weight")));
        // (a layer's operations: the streams around each block, the attention's and the feed-forward's post-norms in place)
        let kind = |o: &Op| match o {
            Op::StreamsPre { mix: StreamsMix::Apart { magnitude, .. }, .. } => format!("pre {magnitude}"),
            Op::StreamsPost { gated: false, .. } => "post".into(),
            Op::StreamsHead { mix: HeadMix::Weighted(_), .. } => "head".into(),
            Op::Mla(_) => "mla".into(),
            Op::RmsNorm { x: Slot::O, y: Slot::O, .. } => "norm".into(),
            Op::Linear { .. } => "linear".into(),
            Op::GatedAct { .. } => "act".into(),
            Op::Moe(_) => "moe".into(),
            Op::NgramRows(_) => "rows".into(),
            Op::NgramAdd(_) => "add".into(),
            o => format!("{o:?}"),
        };
        let ops = |l: usize| d.layers[l].iter().map(kind).collect::<Vec<_>>().join(", ");
        assert_eq!(ops(0), "pre 2, mla, norm, post, pre 2, linear, act, linear, norm, post");
        assert_eq!(ops(1), "rows, linear, add, pre 2, mla, norm, post, pre 2, moe, norm, post");
        assert_eq!(ops(2), ops(1));
        assert_eq!(ops(3), "pre 2, mla, norm, post, pre 2, moe, norm, post, head");
        // (the memory: its small tensors first in its layer, the compressed vocabulary made the model's vocabulary's length and the hash's numbers from it,
        // its table and its keys' and value's product the layer's first matrices; its order, tables and pad the config's)
        for l in [1, 2] {
            let p = format!("model.layers.{l}.engram_layer");
            let (Op::NgramRows(r), Op::Linear { w: kv, .. }, Op::NgramAdd(a)) = (&d.layers[l][0], &d.layers[l][1], &d.layers[l][2]) else {
                panic!("layer {l}")
            };
            let form = |i: usize| d.forms.iter().find(|f| f.0 == i).map(|f| f.1);
            let (m, nm) = (r.map.unwrap(), a.normed.unwrap());
            assert_eq!((r.order, r.per, r.row, r.eos, r.segments, r.hash, r.norm), (3, 2, 32, 418, false, [m + 1, m + 2, m + 3], Some(m + 4)), "layer {l}");
            assert_eq!(
                (form(m), d.small[m].clone(), d.small[m + 1].clone()),
                (Some(super::super::SmallForm::TokenMap(4096)), format!("{p}.lookup_table"), format!("{p}.lookup_table"))
            );
            assert!((1..4).all(|k| matches!(form(m + k), Some(super::super::SmallForm::NgramHash(_, part)) if part == k - 1)), "layer {l}");
            assert_eq!(
                (a.q, a.k, nm.bias, nm.gamma, nm.scale, nm.pad, a.eps, a.plus_one, a.conv),
                (m + 5, m + 6, m + 7, m + 8, m + 9, 418, 0.0078125, false, None)
            );
            let joined = |i: usize| (d.small[i].split('|').count(), form(i));
            let j = Some(super::super::SmallForm::Joined);
            assert_eq!(
                [joined(m + 4), joined(m + 5), joined(m + 6), joined(m + 7), joined(m + 8), joined(m + 9)],
                [(4, j), (4, j), (4, j), (5, j), (1, None), (4, j)]
            );
            assert_eq!(
                (d.mats[r.table].rows, d.mats[r.table].cols, d.mats[*kv].rows, d.mats[*kv].cols, *kv),
                (if l == 1 { 4062 } else { 4152 }, 32, 5 * 256, 128, r.table + 1)
            );
        }
        // (the latent attention: its sinks fp32 after the latent's and the indexer's small tensors, its gate a channel in the fused product padded to 512
        // rows; the layers with the indexer of groups, and the sliding ones with their window, each sort its rotary's table)
        let mut f32s = Vec::new();
        for (l, ops) in d.layers.iter().enumerate() {
            let p = format!("model.layers.{l}.self_attn");
            for op in ops {
                match op {
                    Op::Mla(a) => {
                        let MlaIn::Fused { w } = a.input else { panic!("{:?}", a.input) };
                        let k = a.sinks.unwrap();
                        assert_eq!((d.mats[w].rows, d.mats[w].members.len(), a.gate, a.q_rank, a.kv_rank, a.rope), (512, 4, true, 128, 64, 64));
                        assert_eq!((k, d.small[k].as_str()), (a.small_count() + a.q_norm - 1, format!("{p}.learnable_sink_param").as_str()));
                        f32s.push(k);
                        let Some(ix) = &a.indexer else {
                            assert_eq!((l % 2, a.window, a.heads, a.small_count(), a.rot.map(|r| (r.table, r.index))), (1, Some(16), 4, 4, Some((1, 0))));
                            continue;
                        };
                        let g = ix.groups.unwrap();
                        assert_eq!((l % 2, a.window, a.heads, a.small_count(), a.rot.map(|r| (r.table, r.index))), (0, None, 2, 12, Some((0, 64))));
                        assert_eq!((ix.pick.ratio, ix.pick.top_k, ix.pick.tail, ix.pick.own, ix.pick.keys), (4, 2, true, true, IdxKeys::Ring(a.ring + 1)));
                        assert_eq!((ix.key, ix.dim, ix.pick.heads, a.tmax(1024), a.rings()[1].d), (KeyNorm::Rms(1e-5), 128, 2, 12, 256));
                        let names: Vec<&str> =
                            [ix.q_b, ix.k, ix.k_norm, ix.weights, ix.ape, ix.gate, g.value, g.norm].iter().map(|&i| d.small[i].as_str()).collect();
                        let want: Vec<String> = [
                            "query_projection.weight",
                            "token_key_projection.weight",
                            "token_key_norm.weight",
                            "head_weight_projection.weight",
                            "intra_group_ape",
                            "key_gate_projection.weight",
                            "key_value_projection.weight",
                            "key_norm.weight",
                        ]
                        .iter()
                        .map(|n| format!("{p}.compressed_indexer.{n}"))
                        .collect();
                        assert_eq!(names, want);
                        f32s.extend([g.value, ix.gate, ix.ape, g.norm]);
                    }
                    Op::StreamsPre { mix: StreamsMix::Apart { f, base, scale, .. }, .. } => f32s.extend([*f, *base, *scale]),
                    Op::StreamsHead { mix: HeadMix::Weighted(w), .. } => f32s.extend(w),
                    Op::NgramRows(r) => f32s.extend(r.norm),
                    Op::NgramAdd(a) => f32s.extend(a.normed.map(|nm| [a.q, a.k, nm.bias, nm.gamma, nm.scale]).into_iter().flatten()),
                    _ => {}
                }
            }
        }
        assert_eq!(f32s.len(), 4 * 7 + 2 * 4 + 3 + 2 * 6);
        assert!(f32s.iter().all(|&i| super::super::small_f32(&d, i)), "{f32s:?}");
        assert!(d.small.iter().enumerate().filter(|(i, _)| super::super::small_f32(&d, *i)).all(|(i, _)| f32s.contains(&i)));
        assert_eq!(
            (d.width(Slot::S), d.width(Slot::Mix), d.width(Slot::Xc), d.width(Slot::Gu), d.width(Slot::In), d.hc),
            (4 * 256, 128, 128, 5 * 256, 128, (1e-6, 0))
        );
        // (the blocks of experts: 2 of 8 by a sigmoid router, on a latent of 128, the experts' SwiGLU held to 1 on the gate, the shared MLP's not)
        let blocks: Vec<_> = super::super::experts::of_ffn_layers(&kinds, (0, 4))
            .map(|(ix, m, _)| {
                let (c, shared) = super::super::experts::cfg_shared(m, 256, 128).unwrap_or_else(|e| panic!("{}", e.msg));
                c.check().unwrap_or_else(|e| panic!("{}", e.msg));
                assert_eq!((c.experts, c.router.top_k, c.hidden, c.router_hidden, c.router.scale), (8, 2, 128, 256, 2.5));
                (ix.layer, c.act, shared)
            })
            .collect();
        let (held, plain) = (crate::moe::Act::SwiGlu { limit: Some(1.0) }, crate::moe::Act::SwiGlu { limit: None });
        assert_eq!(blocks, [(1, held, Some(plain)), (2, held, Some(plain)), (3, held, Some(plain))]);
        // (a family of what the engine runs: Hunyuan's, the dynamic route's)
        assert_eq!(crate::runtime::config::ModelConfig::parse(manifest["config"].as_str().unwrap()).unwrap().family(), Some(crate::support::Family::Hunyuan));
        // (a split's second stage: its layers' rings alone, the hyper-head with the last)
        let tail = latent_streams(&kinds, vec![2], 4096, &Stage { layers: (2, 4), first: false, last: true }).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(
            (tail.rings.len(), tail.layers[..2].iter().all(Vec::is_empty), tail.lm, tail.embed + 1, tail.states.len(), tail.host.len()),
            (3, true, tail.mats.len() - 1, tail.mats.len() - 1, 1, 1)
        );
        // (what the executor does not run, by name)
        let refused = |edit: &dyn Fn(&mut crate::runtime::kinds::Mla), what: &str| {
            let mut k = kinds.clone();
            for b in k.desc.blocks.iter_mut() {
                if let Body::Mixer(Mixer::Mla(x)) = &mut b.body {
                    edit(x);
                }
            }
            let e = latent_streams(&k, vec![2], 4096, &Stage::whole(4)).unwrap_err().msg;
            assert!(e.contains(what), "{what}: {e}");
        };
        let ix = kinds.desc.blocks.iter().find_map(|b| if let Body::Mixer(Mixer::Mla(x)) = &b.body { x.indexer.clone() } else { None }).unwrap();
        refused(&|x| (x.window, x.indexer) = (Some(16), Some(ix.clone())), crate::runtime::kinds::Mla::WINDOW_NOT_RUN);
        refused(
            &|x| x.indexer = x.indexer.clone().map(|i| crate::runtime::kinds::Indexer { shared: true, ..i }),
            crate::runtime::kinds::Indexer::GROUPED_NOT_RUN,
        );
        let mut twice = kinds.clone();
        for b in twice.desc.blocks.iter_mut() {
            if let crate::runtime::kinds::Residual::Streams(s) = &mut b.residual {
                s.rounding = crate::runtime::kinds::Rounding::Twice;
            }
        }
        let e = latent_streams(&twice, vec![2], 4096, &Stage::whole(4)).unwrap_err().msg;
        assert!(e.contains("the kernels take them rounded once"), "{e}");
        // (an n-gram embedding of another form, or Hunyuan's with a convolution: refused in words)
        for (form, conv, what) in [
            (crate::runtime::kinds::NgramForm::Engram, 0, "takes Hunyuan's n-gram memory alone"),
            (crate::runtime::kinds::NgramForm::EngramNormed, 4, "no convolution"),
        ] {
            let mut k = kinds.clone();
            for b in k.desc.blocks.iter_mut() {
                if let Body::Ngram(n) = &mut b.body {
                    (n.form, n.conv) = (form, conv);
                }
            }
            let e = latent_streams(&k, vec![2], 4096, &Stage::whole(4)).unwrap_err().msg;
            assert!(e.contains(what), "{what}: {e}");
        }
    }

    /// LFM's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense lowering
    /// names every one of them, a matrix's member or a small tensor (the head is the embedding); four conv layers' states, 512 channels' last 6 values in fp32
    /// each; a ring for each of the two attention layers, the second's a window of 9; and it is a family the description is the whole of.
    #[test]
    fn the_random_lfm_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/lfm3_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.clone(), d.lm == d.embed, d.final_norm.is_none()), (6, vec![512 * 6 * 4; 4], true, true));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 0), (128, 2, 9)]);
        // (q, k, v and the gate's four rows, padded to rows that pack: 1,028 to 1,088; a conv layer's input product is wider)
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Xc), d.width(Slot::Att)), (3 * 512, 512, 4 * 128));
        let kinds_of: Vec<bool> = d.layers.iter().map(|ops| ops.iter().any(|o| matches!(o, Op::ShortConv { .. }))).collect();
        assert_eq!(kinds_of, [true, true, false, true, false, true]);
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Cosmos3-Edge's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense
    /// lowering names every one of them, a matrix's member or a small tensor. A layer is the attention's norm, its q-k-v product, the attention and its
    /// output product, the MLP's norm, the up product into Gu, relu(x)^2 (`Op::GatedAct` of `moe::Act::Relu2`, which reads Gu at the up's width) into M and
    /// the down product: Gu is 1,536 wide, the up's rows, not a gate's and an up's. The M-RoPE of a text model lowers as the plain rotary over the head, one
    /// table at the release's base.
    #[test]
    fn the_random_cosmos_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/cosmos3_edge_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        // (the small checkpoint is the text model alone: it holds no tower, whatever its config says of one)
        let kinds = crate::runtime::describe::describe_held(&serde_json::from_str(text).unwrap(), &have).unwrap_or_else(|e| panic!("{}", e.msg));
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![11], 8192).unwrap_or_else(|e| panic!("{}", e.msg));
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed, d.final_norm.is_some()), (4, true, false, true));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 0); 4]);
        assert_eq!(d.ropes.iter().map(|r| (r.theta, r.dim, r.pairs, r.scaled.is_none())).collect::<Vec<_>>(), [(1e8, 128, 64, true)]);
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Gu), d.width(Slot::M)), ((4 + 2 + 2) * 128, 1536, 1536));
        let names = |ops: &[Op]| ops.iter().map(crate::dynamic::rows::op_name).collect::<Vec<_>>();
        for (l, ops) in d.layers.iter().enumerate() {
            let act = ops.iter().find_map(|o| if let Op::GatedAct { inter, act } = o { Some((*inter, *act)) } else { None });
            assert_eq!(act, Some((1536, crate::moe::Act::Relu2)), "layer {l}");
            let mlp: Vec<&Item> = ops
                .iter()
                .filter_map(|o| if let Op::Linear { w, x: Slot::H | Slot::M, y: Slot::Gu | Slot::D, .. } = o { Some(&d.mats[*w]) } else { None })
                .collect();
            assert_eq!(mlp.iter().map(|it| (it.members.len(), it.rows)).collect::<Vec<_>>(), [(1, 1536), (1, 512)], "layer {l}: {:?}", names(ops));
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Alpamayo 2's small models (the logits checks' random ones, Edge's and Super's, their configs the releases' with a small tower's and action expert's
    /// keys): the description reads every tensor of the checkpoint, each at the shape the manifest gives it, and the dense lowering names exactly what it
    /// reads: four layers of an attention over the whole context of heads of 128 (Edge's with no q or k norm and the MLP of relu(x)^2 with no
    /// gate, 1,536 wide; Super's with its q and k norms and a gated SiLU MLP of 1,536), one rotary table over the whole head at the release's base, the head
    /// its own.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_alpamayos_lower_with_every_tensor_they_read_named() {
        // (Edge's MLP: the up product into Gu, relu(x)^2 into M; Super's: the gate and up product with SiLU in one operation)
        let relu2 = |o: &Op| matches!(o, Op::GatedAct { inter: 1536, act: crate::moe::Act::Relu2 });
        let silu = |o: &Op| matches!(o, Op::GateUpSilu { inter: 1536, .. });
        for (case, theta, mlp) in [("alpamayo-edge", 1e8, &relu2 as &dyn Fn(&Op) -> bool), ("alpamayo-super", 5e6, &silu)] {
            let dir = std::env::temp_dir().join(format!("glyd-lower-{case}-{}", std::process::id()));
            crate::logits::random_model(case, &dir).unwrap();
            let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
            let have: std::collections::BTreeSet<String> = ck.names().map(str::to_string).collect();
            for n in kinds.names() {
                let shape: Vec<usize> = ck.get(&n).unwrap_or_else(|| panic!("{case}: {n}")).1.shape.iter().map(|&x| x as usize).collect();
                assert_eq!(kinds.shapes.get(&n), Some(&shape), "{case}: {n}");
            }
            drop(ck);
            let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            kinds.check(&have, true).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            assert_eq!(kinds.names(), have, "{case}");
            let d = dense(&kinds, vec![2], 8192).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let named: std::collections::BTreeSet<String> =
                d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().collect();
            assert_eq!(named, kinds.names(), "{case}");
            assert_eq!((d.layers.len(), d.lm == d.embed, d.final_norm.is_some()), (4, false, true), "{case}");
            assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 0); 4], "{case}");
            assert_eq!(d.ropes.iter().map(|r| (r.theta, r.dim, r.pairs)).collect::<Vec<_>>(), [(theta, 128, 64)], "{case}");
            assert!(d.layers.iter().all(|ops| ops.iter().any(mlp)), "{case}");
            assert_eq!(crate::runtime::config::ModelConfig::parse(&text).unwrap().family(), Some(crate::support::Family::Layers), "{case}");
            // (Super's trajectory tokens are never written; Edge's head is as the model makes it)
            assert_eq!(d.masked, (case == "alpamayo-super").then_some((2048, 4048)), "{case}");
        }
    }

    /// The dense Granite layout's small models (the logits checks' random ones: Granite's, and Granite Speech's, Granite Docling's and Granite Vision's text
    /// models under their releases' names, their configs the releases' with a small encoder's keys): the description reads every tensor of the checkpoint at
    /// the shape the manifest gives it, and the dense lowering names exactly what it reads: four layers of an attention over the whole context of 2 key heads
    /// of 128 and a gated SiLU MLP 1,024 wide, the embedding times 12, each part's output added by the gated residual (1 and the residual multiplier), the
    /// logits over `logits_scaling`; one rotary table over the whole head, Granite Speech's the yarn rotary's (its frequencies and factor scaled); the head its
    /// own but Docling's and Vision's. Granite Vision's tower's tensors are the tower's to name, and its four window projectors' rows are added
    /// before the layers their taps say (`Op::Deep`): each layer's first operation, the layer's norm of the residual after it (the first layer's
    /// too, again after the embedding's own), the last layer's the one that clears the rows' marks; no other Granite has one.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_granites_lower_with_their_multipliers() {
        for (case, logits, theta, yarn, tied) in [
            ("granite", 1.0f32 / 16.0, 1e7, false, false),
            ("granite-speech", 1.0 / 8.0, 1e4, true, false),
            ("granite-docling", 1.0 / 4.0, 1e7, false, true),
            ("granite-vision", 1.0 / 10.0, 1e7, false, true),
        ] {
            let dir = std::env::temp_dir().join(format!("glyd-lower-{case}-{}", std::process::id()));
            crate::logits::random_model(case, &dir).unwrap();
            let (kinds, _) = crate::runtime::describe::describe_dir(&dir).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
            let have: std::collections::BTreeSet<String> = ck.names().map(str::to_string).collect();
            for n in kinds.names() {
                let shape: Vec<usize> = ck.get(&n).unwrap_or_else(|| panic!("{case}: {n}")).1.shape.iter().map(|&x| x as usize).collect();
                assert_eq!(kinds.shapes.get(&n), Some(&shape), "{case}: {n}");
            }
            drop(ck);
            let text = std::fs::read_to_string(dir.join("config.json")).unwrap();
            let _ = std::fs::remove_dir_all(&dir);
            kinds.check(&have, true).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            assert_eq!(kinds.names(), have, "{case}");
            let d = dense(&kinds, vec![2], 8192).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let named: std::collections::BTreeSet<String> =
                d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().collect();
            let tower: std::collections::BTreeSet<String> =
                kinds.vision.iter().flat_map(|v| v.own.iter().chain(v.blocks.iter().flatten())).flat_map(|(_, s)| s.names()).collect();
            assert_eq!(tower.len(), if case == "granite-vision" { 3 + 4 * 16 + 1 + 4 * 34 } else { 0 }, "{case}");
            assert_eq!(named, kinds.names().difference(&tower).cloned().collect(), "{case}");
            let deep: Vec<(usize, usize, &Op)> = d
                .layers
                .iter()
                .enumerate()
                .flat_map(|(l, ops)| ops.iter().enumerate().map(move |(i, o)| (l, i, o)))
                .filter(|x| matches!(x.2, Op::Deep { .. }))
                .collect();
            match case {
                "granite-vision" => {
                    // (the small model's taps: the mean after layers 2 and 4 for the text's layers 0 and 1, two corners for layers 2 and 3)
                    assert_eq!(deep.iter().map(|x| (x.0, x.1)).collect::<Vec<_>>(), [(0, 0), (1, 0), (2, 0), (3, 0)], "{:?}", d.layers[0]);
                    assert!(matches!(deep[0].2, Op::Deep { set: 0, last: false }) && matches!(deep[1].2, Op::Deep { set: 1, last: false }));
                    assert!(matches!(deep[3].2, Op::Deep { set: 3, last: true }));
                    // (after it, the layer's own norm of the residual: the rows added are normed with the rest, the first layer's by the weight the
                    // embedding's operation normed with)
                    let Op::EmbedNorm { norm, .. } = d.first else { panic!("{:?}", d.first) };
                    assert!((0..4).all(|l| matches!(d.layers[l][1], Op::RmsNorm { x: Slot::X, y: Slot::H, .. })));
                    assert!(matches!(d.layers[0][1], Op::RmsNorm { w, .. } if w == norm), "{:?}", d.layers[0][1]);
                }
                _ => assert!(deep.is_empty(), "{case}"),
            }
            assert!(matches!(d.first, Op::EmbedNorm { scale, .. } if scale == 12.0), "{case}: {:?}", d.first);
            assert_eq!((d.logit_mult, d.layers.len(), d.lm == d.embed), (logits, 4, tied), "{case}");
            assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 0); 4], "{case}");
            assert_eq!(d.ropes.iter().map(|r| (r.theta, r.dim, r.pairs, r.scaled.is_some())).collect::<Vec<_>>(), [(theta, 128, 64, yarn)], "{case}");
            // (each part's output added times the residual multiplier: the gated residual of 1 and the multiplier, after the attention and after the MLP)
            for (l, ops) in d.layers.iter().enumerate() {
                assert!(ops.iter().any(|o| matches!(o, Op::GateUpSilu { inter: 1024, .. })), "{case}: layer {l}");
                assert_eq!(ops.iter().filter(|o| matches!(o, Op::GatedResidual { .. })).count(), 2, "{case}: layer {l}: {ops:?}");
            }
            assert_eq!(crate::runtime::config::ModelConfig::parse(&text).unwrap().family(), Some(crate::support::Family::Layers), "{case}");
        }
    }

    /// The release's config (Cosmos3-Edge's recorded header) lowers on the dense lowering: 28 layers of the attention over the whole context of 16 query heads
    /// over 8 of 128 and the MLP of relu(x)^2 with no gate, 9,216 wide; one rotary table, base 1e8 over the whole head; the head its own matrix.
    #[test]
    fn the_released_cosmos_lowers() {
        let h: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Cosmos3-Edge.json")).unwrap(),
        )
        .unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let d = dense(&kinds, vec![11], 131_072).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.layers.len(), d.hidden, d.vocab, d.lm != d.embed), (28, 2048, 131_072, true));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 8, 0); 28]);
        assert_eq!(d.ropes.iter().map(|r| (r.theta, r.dim, r.pairs)).collect::<Vec<_>>(), [(1e8, 128, 64)]);
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Gu), d.width(Slot::M)), ((16 + 8 + 8) * 128, 9216, 9216));
        assert!(d.layers.iter().all(|ops| ops.iter().any(|o| matches!(o, Op::GatedAct { inter: 9216, act: crate::moe::Act::Relu2 }))));
    }

    /// MiMo's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense lowering
    /// names every one of them, a matrix's member (a layer's fused q-k-v matrix one member, as stored) or a small tensor; a ring a layer, of heads of 192, the
    /// middle two a window of 9; three layers of experts; and it is a family the description is the whole of.
    #[test]
    fn the_random_mimo_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/mimo_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        // (the experts' tensors are their blocks', read apart: `experts::of_layers`)
        let experts: std::collections::BTreeSet<String> =
            super::super::experts::of_layers(&kinds, (0, 4), 2).flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1, d.final_norm.is_some()), (4, true, true, true));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(192, 2, 0), (192, 4, 9), (192, 4, 9), (192, 2, 0)]);
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Qo), d.width(Slot::Att)), (2816, 8 * 192, 8 * 128));
        let attn: Vec<(usize, usize, usize, bool)> = d
            .layers
            .iter()
            .map(|ops| ops.iter().find_map(|o| if let Op::Attn(a) = o { Some((a.dv, a.shards, a.stride, a.sinks.is_some())) } else { None }).unwrap())
            .collect();
        assert_eq!(attn, [(128, 2, 2176, false), (128, 2, 2816, true), (128, 2, 2816, true), (128, 2, 2176, false)]);
        let moe: Vec<bool> = d.layers.iter().map(|ops| ops.iter().any(|o| matches!(o, Op::Moe(_)))).collect();
        assert_eq!(moe, [false, true, true, true]);
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// A parallel block a layer (`Residual::Parallel`): a Llama-style description made parallel (the attention's block of the rule, the MLP's of no norm and no
    /// norm role of its own) lowers to one norm a layer into H, the attention into O and the MLP into D both from H, O added at once (`Op::Add`) and D by the
    /// next layer's first operation (`Op::NormAdd`) or, after the last, by the head (`ModelDesc::final_norm`); a layer's norm named once. A model whose layers
    /// are not all parallel blocks, and a parallel block on another lowering, are refused by name.
    #[test]
    fn a_parallel_block_lowers_to_one_norm_and_two_adds() {
        use crate::runtime::kinds::{Norm, Residual};
        let cfg = serde_json::json!({
            "model_type": "llama", "hidden_size": 256, "num_hidden_layers": 3, "vocab_size": 512, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 128, "intermediate_size": 512, "rms_norm_eps": 1e-5, "tie_word_embeddings": true
        });
        let mut d = crate::runtime::describe::describe(&cfg).unwrap();
        for l in 0..3 {
            d.desc.blocks[2 * l].residual = Residual::Parallel;
            d.desc.blocks[2 * l + 1].norm_in = Norm::identity();
            d.blocks[2 * l + 1].retain(|(r, _)| r != "norm_in");
        }
        let low = dense(&d, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(matches!(low.first, Op::RmsNorm { x: Slot::X, y: Slot::H, .. }));
        for (l, ops) in low.layers.iter().enumerate() {
            let got: Vec<String> = ops
                .iter()
                .map(|o| match o {
                    Op::NormAdd { y, plus1: false, .. } => format!("add {y:?}, norm"),
                    Op::Linear { x, y, .. } => format!("{x:?} to {y:?}"),
                    Op::Attn(_) => "attention".into(),
                    Op::Add { x } => format!("add {x:?}"),
                    Op::GateUpSilu { .. } => "gate and up".into(),
                    o => format!("{o:?}"),
                })
                .collect();
            let mut want = vec!["H to Proj", "attention", "Att to O", "add O", "gate and up", "M to D"];
            if l > 0 {
                want.insert(0, "add D, norm");
            }
            assert_eq!(got, want, "layer {l}");
        }
        assert_eq!(low.final_norm.map(|f| (f.1, f.2)), Some((Slot::D, false)));
        let norms: Vec<&String> = low.small.iter().filter(|n| n.contains("layernorm")).collect();
        assert_eq!(norms, (0..3).map(|l| format!("model.layers.{l}.input_layernorm.weight")).collect::<Vec<_>>().iter().collect::<Vec<_>>());
        let mut mixed = d.clone();
        mixed.desc.blocks[2].residual = Residual::Add;
        assert!(dense(&mixed, vec![2], 4096).unwrap_err().msg.contains("a parallel block of Add"));
        assert!(super::super::split::runs(&d).unwrap_err().msg.contains(Residual::PARALLEL_NOT_RUN));
    }

    /// Command A+'s small model (the logits checks' random one, Cohere2 MoE's layout): the description reads every tensor of its manifest at the manifest's shape,
    /// and the dense lowering names every one of them, a matrix's member, a small tensor or its blocks of experts'; each layer one norm into H, the attention into
    /// O and the feed-forward into D from it, O added at once and D by the next layer's first operation (the head's after the last); a ring a layer, the middle two
    /// a window of 9 positions; the first three turned by the interleaved rotary, the last with no positions; the first feed-forward the gated MLP, the others'
    /// experts by the softmax of the chosen logits beside a shared expert averaged with them (the routed weights halved by the router's scale); a family the
    /// description is the whole of.
    #[test]
    fn the_random_cohere2_moe_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/cohere2_moe_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![3], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 4), 2).collect();
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed, d.final_norm.map(|f| f.1), d.logit_mult), (4, true, true, Some(Slot::D), 0.5));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 0), (128, 2, 9), (128, 2, 9), (128, 2, 0)]);
        for (l, ops) in d.layers.iter().enumerate() {
            let at = |i: usize| &ops[i + (l > 0) as usize];
            assert_eq!(l > 0, matches!(ops[0], Op::NormAdd { y: Slot::D, plus1: false, .. }), "layer {l}");
            let Op::Attn(a) = at(1) else { panic!("layer {l}: {:?}", at(1)) };
            assert_eq!(a.rope.map(|r| (r.span, r.pairs, r.inter)), (l < 3).then_some((128, 64, true)), "layer {l}");
            assert!(matches!(at(3), Op::Add { x: Slot::O }), "layer {l}: {:?}", at(3));
            assert_eq!(matches!(at(4), Op::Moe(m) if m.y == Slot::D), l > 0, "layer {l}");
        }
        for (ix, m, _) in &blocks {
            let (c, own) = super::super::experts::cfg_shared(m, 512, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            assert!(own.is_none() && m.shared.is_some() && m.shared_average && !m.shared_gate, "{ix:?}");
            assert_eq!((c.experts, c.router.top_k, c.router.scale, c.router.scoring), (8, 2, 0.5, crate::moe::Scoring::SoftmaxChosen), "{ix:?}");
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// A plain pre-norm model with Qwen3-VL's tower (Cosmos3-Nano's and Alpamayo 2 Super's text models, by their releases' headers): an image's four sets of
    /// rows are added before layers 0 to 3 (`Op::Deep`). The first layer norms the residual again after its set; each of the next three adds the layer
    /// before's output by itself, then its set, then its norm, where every other layer's one operation makes the add and the norm. The text model alone
    /// lowers with none of them.
    #[test]
    fn an_images_sets_are_added_between_plain_layers() {
        for name in ["Cosmos3-Nano", "Alpamayo2-Super"] {
            let at = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/headers/{name}.json"));
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(at).unwrap()).unwrap();
            let kinds = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap())
                .unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            let d = dense(&kinds, vec![1], 4096).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            let norm = |op: &Op| matches!(op, Op::RmsNorm { x: Slot::X, y: Slot::H, weight: NormW::Plain, .. });
            assert!(norm(&d.first), "{name}: {:?}", d.first);
            assert!(matches!(d.layers[0][0], Op::Deep { set: 0, last: false }) && norm(&d.layers[0][1]), "{name}: {:?}", d.layers[0]);
            for (l, ops) in d.layers.iter().enumerate().skip(1) {
                match l {
                    1..=3 => assert!(
                        matches!(ops[..2], [Op::Add { x: Slot::D }, Op::Deep { set, last }] if set == l && last == (l == 3)) && norm(&ops[2]),
                        "{name}: layer {l}: {ops:?}"
                    ),
                    _ => assert!(matches!(ops[0], Op::NormAdd { y: Slot::D, .. }), "{name}: layer {l}: {ops:?}"),
                }
            }
            // (a cut between two layers hands on the residual and the output the next adds, whichever operation adds it)
            assert!(crate::dynamic::residual_alone(&d).is_some_and(|a| a.sum), "{name}");
            let mut text = kinds.clone();
            (text.vision, text.desc.vision) = (None, None);
            let d = dense(&text, vec![1], 4096).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
            assert!(!d.layers.iter().flatten().any(|op| matches!(op, Op::Deep { .. })), "{name}");
        }
    }

    /// North's small model (the logits checks' random one, with its small tower): the description reads every tensor of its manifest at the manifest's
    /// shape, and the dense lowering names every one of them but the tower's, a matrix's member or a small tensor; the first operation the first layer's
    /// LayerNorm into H, each layer the attention into O and the gated MLP into D from it, both added in turn, then the next layer's LayerNorm, or the final
    /// one, of the residual into H (the head reads it: no final norm of the head's), every LayerNorm's bias the one small tensor of zeros; a ring a layer,
    /// the first three a window of 8 turned by the plain rotary over the head (an image's tokens by their three M-RoPE positions on it), the last with no
    /// positions; the logits times 0.25; a family the description is the whole of. Its tower's three sets of rows (the merger's and two deepstack
    /// mergers') are added at the image's tokens: the first before the first layer, which norms the residual again after it, the others at the ends of
    /// layers 0 and 1, before the next layer's norm (`Op::Deep`, the last set's clearing the marks).
    #[test]
    fn the_random_north_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/north_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![3], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let tower: std::collections::BTreeSet<String> =
            kinds.vision.iter().flat_map(|v| v.own.iter().chain(v.blocks.iter().flatten())).flat_map(|(_, s)| s.names()).collect();
        assert_eq!(tower.len(), 57);
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(tower).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed, d.final_norm.is_none(), d.logit_mult), (4, true, true, true, 0.25));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 8), (128, 2, 8), (128, 2, 8), (128, 2, 0)]);
        let zeros: Vec<usize> = d.forms.iter().filter(|f| f.1 == super::super::SmallForm::Zeros(512)).map(|f| f.0).collect();
        assert_eq!(zeros.len(), 1);
        let ln = |o: &Op, w: &str| matches!(o, Op::LayerNorm { x: Slot::X, y: Slot::H, w: at, b, eps } if d.small[*at] == w && *b == zeros[0] && *eps == 1e-5);
        assert!(ln(&d.first, "model.language_model.layers.0.input_layernorm.weight"));
        for (l, ops) in d.layers.iter().enumerate() {
            // (the first layer: the merger's set, then its norm again)
            let s = if l == 0 { 2 } else { 0 };
            if l == 0 {
                assert!(matches!(ops[0], Op::Deep { set: 0, last: false }) && ln(&ops[1], "model.language_model.layers.0.input_layernorm.weight"), "{ops:?}");
            }
            let Op::Attn(a) = &ops[s + 1] else { panic!("layer {l}: {:?}", ops[s + 1]) };
            assert_eq!(a.rope.map(|r| (r.span, r.pairs, r.inter)), (l < 3).then_some((128, 64, false)), "layer {l}");
            assert!(matches!(ops[s + 3], Op::Add { x: Slot::O }) && matches!(ops[s + 4], Op::GateUpSilu { .. }), "layer {l}: {ops:?}");
            assert!(matches!(ops[s + 6], Op::Add { x: Slot::D }), "layer {l}: {ops:?}");
            // (a deepstack merger's set at the ends of layers 0 and 1)
            let e = s + 7 + (l < 2) as usize;
            if l < 2 {
                assert!(matches!(ops[s + 7], Op::Deep { set, last } if set == l + 1 && last == (l == 1)), "layer {l}: {ops:?}");
            }
            let next = if l < 3 { format!("model.language_model.layers.{}.input_layernorm.weight", l + 1) } else { "model.language_model.norm.weight".into() };
            assert!(ln(&ops[e], &next) && ops.len() == e + 1, "layer {l}: {:?}", ops[e]);
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Flint's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense lowering
    /// names every one of them, a matrix's member, a small tensor or its blocks of experts'; a ring a layer, the middle two a window of 8 with the rotary and the
    /// others with no positions; a sink a head on every layer; the first layer's feed-forward the gated MLP, the others' the experts by sigmoid scores with no
    /// choice bias beside an ungated shared expert twice their width; and it is a family the description is the whole of.
    #[test]
    fn the_random_flint_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/flint_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        // (the experts' tensors are their blocks', read apart: `experts::of_layers`)
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 4), 2).collect();
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1, d.final_norm.is_some()), (4, true, true, true));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 0), (128, 2, 8), (128, 2, 8), (128, 2, 0)]);
        let attn: Vec<(bool, bool)> = d
            .layers
            .iter()
            .map(|ops| ops.iter().find_map(|o| if let Op::Attn(a) = o { Some((a.rope.is_some(), a.sinks.is_some())) } else { None }).unwrap())
            .collect();
        assert_eq!(attn, [(false, true), (true, true), (true, true), (false, true)]);
        let moe: Vec<bool> = d.layers.iter().map(|ops| ops.iter().any(|o| matches!(o, Op::Moe(_)))).collect();
        assert_eq!(moe, [false, true, true, true]);
        // (each block of experts as the kernels take it: the router's sigmoid scores, no choice bias, the best 2 of 8 renormalised, a shared expert of 256)
        for (ix, m, _) in &blocks {
            let (c, own) = super::super::experts::cfg_shared(m, 512, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            assert!(own.is_none() && !m.router.bias && !m.shared_gate && m.shared.is_some(), "{ix:?}");
            assert_eq!((c.experts, c.router.top_k, c.router.renorm, c.router.scoring), (8, 2, true, crate::moe::Scoring::Sigmoid), "{ix:?}");
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Ricursive's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense
    /// lowering names every one of them, a matrix's member or a small tensor. The first operation keeps the scaled embedding beside the first norm
    /// (`Op::EmbedKeep`, the scale the bf16 of the config's). Each layer: its queries', keys' and gate's product of the block's input into Mix, laid at the
    /// front of the attention's rows; the block's input blended in place with the value source by the layer's number's two factors (one small tensor,
    /// `SmallForm::Blend`); the values' product, its own matrix, of the blend, laid after the gate's rows, where the attention reads them (`values_last`);
    /// the attention, windowed with the rotary or whole with none; the output product; the norm after it and the add; the MLP's two products with its
    /// limit's activation between them. A cut between two layers hands the value source on with the residual. Without the value residual the lowering
    /// is the one a sandwich always had: q, k, v and the gate one product. A value residual outside such a model is refused by its name.
    #[test]
    fn the_random_ricursive_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/ricursive_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let named: Vec<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).flat_map(|n| n.split('|')).filter(|n| !n.is_empty()).map(str::to_string).collect();
        assert_eq!(named.iter().cloned().collect::<std::collections::BTreeSet<_>>(), have);
        // (a layer's number is named once: its two factors are one small tensor)
        assert_eq!(named.iter().filter(|n| n.ends_with("value_res_lambda")).count(), 4);
        assert!(matches!(d.first, Op::EmbedKeep { scale: 5.65625, .. }), "{:?}", d.first);
        let (q, k, v, g) = (8 * 128, 2 * 128, 2 * 128, 8 * 128);
        let w = |s: Slot| d.widths[s as usize];
        assert_eq!((w(Slot::Mix), w(Slot::Kv), w(Slot::Proj), w(Slot::Blk), w(Slot::Qo), w(Slot::Att)), (q + k + g, v, q + k + g + v, 512, q, q));
        assert_eq!((d.layers.len(), d.rings.len(), d.ropes.len(), d.final_norm), (4, 4, 1, None));
        for (l, ops) in d.layers.iter().enumerate() {
            let kind = |o: &Op| match o {
                Op::Linear { name, .. } => name.to_string(),
                o => format!("{o:?}").split([' ', '(', '{']).next().unwrap_or("").to_string(),
            };
            assert_eq!(
                ops.iter().map(kind).collect::<Vec<_>>(),
                [
                    "attention: q, k and gate product",
                    "Rows",
                    "Blend",
                    "attention: v product",
                    "Rows",
                    "Attn",
                    "attention: o product",
                    "AddNorm",
                    "MLP: gate and up product",
                    "GatedAct",
                    "MLP: down product",
                    "AddNorm"
                ],
                "layer {l}"
            );
            let p = format!("model.layers.{l}.self_attn.");
            let (Op::Linear { w: own, x: Slot::H, y: Slot::Mix, .. }, Op::Linear { w: values, x: Slot::H, y: Slot::Kv, .. }) = (&ops[0], &ops[3]) else {
                panic!("layer {l}: {:?} {:?}", ops[0], ops[3])
            };
            assert_eq!(d.mats[*own].members, ["q_proj", "k_proj", "g_proj"].map(|x| format!("{p}{x}.weight")));
            assert_eq!((d.mats[*values].members.clone(), d.mats[*values].rows), (vec![format!("{p}v_proj.weight")], v));
            assert!(matches!(ops[1], Op::Rows { x: Slot::Mix, from: 2304, y: Slot::Proj, to: 2560, at: 0, width: 2304 }), "layer {l}: {:?}", ops[1]);
            assert!(matches!(ops[4], Op::Rows { x: Slot::Kv, from: 256, y: Slot::Proj, to: 2560, at: 2304, width: 256 }), "layer {l}: {:?}", ops[4]);
            let Op::Blend { x: Slot::H, y: Slot::Blk, factors, width: 512 } = ops[2] else { panic!("layer {l}: {:?}", ops[2]) };
            assert_eq!(d.small[factors], format!("{p}value_res_lambda"));
            assert!(d.forms.contains(&(factors, super::super::SmallForm::Blend(512))), "layer {l}");
            let Op::Attn(a) = &ops[5] else { panic!("layer {l}") };
            let gate = a.gate.unwrap();
            assert_eq!(
                (a.src, a.stride, a.q_step, a.k_off, gate.off, gate.step, a.v_off),
                (Slot::Proj, 2560, 128, q, q + k, 128, Some(q + k + g)),
                "layer {l}"
            );
            assert_eq!((a.window, a.rope.is_some(), a.nq, a.nk, a.d, a.dv), (if l % 2 == 0 { 8 } else { 0 }, l % 2 == 0, 8, 2, 128, 128), "layer {l}");
            assert!(ops.iter().any(|o| matches!(o, Op::GatedAct { inter: 1024, act: crate::moe::Act::SwiGlu { limit: Some(1.5) } })), "layer {l}");
        }
        assert!(super::super::handed_over(&d).contains(&(Slot::Blk, 512)));
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (without the value residual: the sandwich's one product of q, k, v and the gate, no value source, nothing more handed on)
        let mut plain: serde_json::Value = serde_json::from_str(text).unwrap();
        plain["use_valres"] = false.into();
        let pk = crate::runtime::describe::describe(&plain).unwrap();
        let pd = dense(&pk, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(matches!(pd.first, Op::EmbedNorm { scale: 5.65625, .. }) && pd.widths[Slot::Blk as usize] == 0 && pd.widths[Slot::Mix as usize] == 0);
        assert!(pd.layers[0].iter().all(|o| !matches!(o, Op::Rows { .. } | Op::Blend { .. })) && pd.mats[0].members.len() == 4);
        assert!(!super::super::handed_over(&pd).iter().any(|(s, _)| *s == Slot::Blk));
        // (a value residual in a model with no norm after each block, or in some layers alone, is refused by its name)
        let mut bare = kinds.clone();
        bare.desc.blocks.iter_mut().for_each(|b| b.norm_out = None);
        let e = dense(&bare, vec![2], 4096).map(|_| ()).unwrap_err().msg;
        assert!(e.contains(crate::runtime::kinds::Attn::V_RES_NOT_RUN), "{e}");
        let mut some = kinds.clone();
        if let Body::Mixer(Mixer::Attention(a)) = &mut some.desc.blocks[2].body {
            a.v_res = false;
        }
        let e = dense(&some, vec![2], 4096).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("in every layer or in none"), "{e}");
    }

    /// Apertus 1.5's small model (the logits checks' random one), in its wrapper: the description reads every tensor of its manifest at the manifest's
    /// shape, its embedding of more rows than its head, and the dense lowering names every one of them, a matrix's member or a small tensor: each layer's
    /// MLP the up product into Gu, `Op::Xielu` of its four numbers (one small tensor, the four joined as stored) into M, the down product; the logits the
    /// head's 4096; and it is a family the description is the whole of.
    #[test]
    fn the_random_apertus_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/apertus_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).flat_map(|n| n.split('|')).filter(|n| !n.is_empty()).map(str::to_string).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.vocab, d.mats[d.embed].rows, d.mats[d.lm].rows), (4, 4096, 4608, 4096));
        for (l, ops) in d.layers.iter().enumerate() {
            let numbers =
                ops.iter().find_map(|o| if let Op::Xielu { inter: 1024, numbers } = o { Some(*numbers) } else { None }).unwrap_or_else(|| panic!("{l}"));
            let p = format!("model.language_model.layers.{l}.mlp.act_fn.");
            assert_eq!(d.small[numbers], ["alpha_p", "alpha_n", "beta", "eps"].map(|x| format!("{p}{x}")).join("|"));
            assert!(d.forms.contains(&(numbers, super::super::SmallForm::Joined)), "{l}");
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Step5, its small model (the logits checks' random one) and the release (the recorded header). The description reads every tensor of the
    /// manifest at the manifest's shape, the indexer's seven a full layer among them. The dense lowering takes the small model with its sparse
    /// attention, at the model's own longest context: a full layer is its q, k, v and gate product, the index product (the queries' rows, the key's,
    /// its gate's, a weight a head, then zero rows to rows that pack), the indexer's queries, keys and regions (`Op::IdxRegions`), the pick that
    /// keeps regions by their summaries' weighted scores, a mask a key-value head (`IdxKeys::Regions`), and the attention over the masks
    /// (`AttnOp::kept`), with a ring of the tokens' keys and gates and one of the regions' summaries after its keys and values; a sliding layer is the
    /// plain attention under its window. Every other lowering refuses the model by the regions indexer's name, and so does the attention's own
    /// operation given the kind as it is. The release lowers the same way, whatever form its experts are stored in. A full layer under a window is no
    /// such layer and is refused by the indexer's name.
    #[test]
    fn step5_lowers_with_its_indexer_over_closed_regions() {
        use crate::runtime::kinds::Indexer;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/step5_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        // (the small checkpoint is the text model alone: it holds no tower, whatever its config says of one)
        let kinds = crate::runtime::describe::describe_held(&serde_json::from_str(text).unwrap(), &have).unwrap_or_else(|e| panic!("{}", e.msg));
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(kinds.names(), have);
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        assert_eq!(have.iter().filter(|n| n.contains(".self_attn.sparse_indexer_")).count(), 2 * 7);
        let without = |d: &Described| {
            let mut whole = d.clone();
            for (b, roles) in whole.desc.blocks.iter_mut().zip(whole.blocks.iter_mut()) {
                if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                    a.indexer = None;
                    roles.retain(|(r, _)| !r.starts_with("index_"));
                }
            }
            whole
        };
        assert_eq!((whole_within(&kinds), whole_within(&without(&kinds))), (None, None));
        let m = dense(&kinds, vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((m.max_pos, m.layers.len()), (4096, 4));
        let names = |ops: &[Op]| ops.iter().map(super::super::rows::op_name).collect::<Vec<_>>();
        let full = ["Linear", "Linear", "IdxRegions", "IdxPick", "Attn", "Linear"];
        assert_eq!(names(&m.layers[1])[1..7], full);
        assert_eq!(names(&m.layers[3])[1..7], full);
        assert!(!names(&m.layers[0]).iter().chain(&names(&m.layers[2])).any(|n| n.starts_with("Idx")));
        // (8 index heads of 64, a key and a gate of 64 and 8 weights: 648 rows, 704 as packed; the queries in fp32)
        assert_eq!((m.width(Slot::Qr), m.width(Slot::Iq)), (704, 2 * 8 * 64));
        // (a full layer's three rings after a sliding layer's one: keys and values, a token's key (fp32) and gate (bf16), a region's summary (fp32))
        assert_eq!(m.rings.len(), 2 + 2 * 3);
        for l in [1, 3] {
            let ops = &m.layers[l];
            let Some(Op::Attn(a)) = ops.iter().find(|o| matches!(o, Op::Attn(_))) else { panic!("layer {l}") };
            assert_eq!((a.kept, a.window, a.nk, a.warp_only(), a.lib_decode()), (Some(4), 0, 4, true, false), "layer {l}");
            let Some(Op::IdxRegions(x)) = ops.iter().find(|o| matches!(o, Op::IdxRegions(_))) else { panic!("layer {l}") };
            assert_eq!((x.heads, x.dim, x.block, x.row, x.turned, x.theta, x.eps, x.q_plus), (8, 64, 4, 704, 16, 1e7, (1e-5, 1e-5), true), "layer {l}");
            assert_eq!((x.keys, x.sums), (a.ring + 1, a.ring + 2), "layer {l}");
            let shape = |r: &Ring| (r.d, r.nk, r.window, r.values, r.ratio);
            assert_eq!((shape(&m.rings[x.keys]), shape(&m.rings[x.sums])), ((3 * 64, 1, 0, false, 1), (2 * 64 / 4, 1, 0, false, 1)), "layer {l}");
            let Some(Op::IdxPick(p)) = ops.iter().find(|o| matches!(o, Op::IdxPick(_))) else { panic!("layer {l}") };
            assert_eq!((p.heads, p.ratio, p.top_k, p.dim()), (4, 4, 255, 64), "layer {l}");
            assert_eq!(p.keys, super::super::IdxKeys::Regions { ring: x.sums, per: 2, row: 704 }, "layer {l}");
            // (the norms' weights and the key's bias as the kernel reads them, bf16)
            for i in [x.q_norm, x.k_norm, x.k_bias] {
                assert!(
                    m.small[i].contains(".self_attn.sparse_indexer_") && m.forms.contains(&(i, super::super::SmallForm::Rounded)),
                    "layer {l}: {}",
                    m.small[i]
                );
            }
        }
        assert_eq!(dense(&kinds, vec![1], 512).unwrap().max_pos, 512);
        use super::super::split::{runs_with, DENSE_RUNS, ERNIE_RUNS, GATED_DELTA_RUNS, PLAIN_RUNS};
        assert!(runs_with(&kinds, DENSE_RUNS).is_ok());
        for own in [&[][..], GATED_DELTA_RUNS, PLAIN_RUNS, ERNIE_RUNS] {
            assert_eq!(runs_with(&kinds, own).unwrap_err().msg, Indexer::REGIONS_NOT_RUN);
        }
        let Body::Mixer(Mixer::Attention(a)) = &kinds.desc.blocks[2].body else { panic!() };
        assert_eq!(AttnOp::of(a, Slot::Proj, 0, Some(0), None).unwrap_err().msg, format!("attention: {}", Indexer::REGIONS_NOT_RUN));
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (a full layer under a window: its keys are not every key)
        let mut windowed = kinds.clone();
        if let Body::Mixer(Mixer::Attention(a)) = &mut windowed.desc.blocks[2].body {
            a.window = Some(8);
        }
        let e = dense(&windowed, vec![1], 4096).unwrap_err().msg;
        assert!(e.contains("layer 1's indexer") && e.contains("a window of Some(8)") && e.contains(Indexer::REGIONS_NOT_RUN), "{e}");
        // (the release: its experts' stored form is the loader's to hold, the lowering the bf16 model's, at its own longest context; 23 full layers,
        // each 16 index heads of 256 in 4 groups keeping the 512 best closed regions of 8 positions)
        let (released, _) = header("Step-5-Preview.json");
        let rk = crate::runtime::describe::describe(&serde_json::from_str(&released).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(stacked_f8_blocks(&rk) && !stacked_f8_blocks(&kinds));
        let as_released = dense(&rk, vec![1], 1 << 20).unwrap_or_else(|e| panic!("{}", e.msg));
        let mut bf16 = rk.clone();
        (bf16.scales.clear(), bf16.fp8_block = None);
        let m = dense(&bf16, vec![1], 1 << 20).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{as_released:?}"), format!("{m:?}"));
        assert_eq!((whole_within(&bf16), m.max_pos, m.layers.len()), (None, 1 << 20, 92));
        let picks: Vec<&super::super::IdxPick> = m.layers.iter().flatten().filter_map(|o| if let Op::IdxPick(p) = o { Some(p) } else { None }).collect();
        assert_eq!(picks.len(), 23);
        assert!(picks
            .iter()
            .all(|p| (p.heads, p.ratio, p.top_k, p.dim()) == (4, 8, 512, 256) && matches!(p.keys, super::super::IdxKeys::Regions { per: 4, .. })));
    }

    /// Unlimited OCR's second release, its small model (the logits checks' random one) and the release (the recorded header): the description reads
    /// every tensor of the manifest at the manifest's shape, the router's five a layer among them. The dense lowering takes it with DASH sparse
    /// attention: a layer is its q, k and v product, the router's product (the query's rows, the key's, then zero rows to rows that pack), the
    /// router's queries, keys and blocks (`Op::IdxDash`), the pick that reads the best remote blocks with their biases (`IdxKeys::Dash`), and the
    /// attention over the pick's masks and biases (`AttnOp::dash`), with a ring of the tokens' router keys and one of the blocks' summaries after its
    /// keys and values, and one table of DASH's rotary (the pairs that turn by position, at the frequencies the kind's reference makes). The pick is
    /// told a sequence's prompt (`keeps_prompt`: no graph is captured, no 12-bit pages). Every other lowering refuses the model by DASH's name, and
    /// so does the attention's own operation given the kind as it is. With the routers taken out the lowering names DASH's rotary, which is the
    /// router's layers' alone; with the plain rotary too the description is the first release's, which lowers.
    #[test]
    fn unlimited_ocr_2_lowers_with_its_dash_router() {
        use crate::runtime::kinds::Dash;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/unlimited_ocr_2_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        // (the small model's tensors are its text model's: no tower is read)
        let config: serde_json::Value = serde_json::from_str(text).unwrap();
        let kinds = crate::runtime::describe::describe_held(&config, &have).unwrap_or_else(|e| panic!("{}", e.msg));
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(kinds.names(), have);
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        assert_eq!(have.iter().filter(|n| n.contains(".self_attn.dash_router.")).count(), 4 * 5);
        let (released, _) = header("Unlimited-OCR-2.json");
        let rk = crate::runtime::describe::describe(&serde_json::from_str(&released).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let names = |ops: &[Op]| ops.iter().map(super::super::rows::op_name).collect::<Vec<_>>();
        // (the release reads images as pages: the attention's rotary turns the page's pair too, by the row's page; the text model alone leaves it)
        assert!(kinds.tower.is_none() && rk.tower.is_some());
        // (head, key-value heads, block, the rows of a summary, remote blocks read, the local window in blocks, the pairs that turn by position, their
        // exponents' span, the pairs of the attention's rotary)
        for (d, max_pos, layers, (hd, nk, block, span, keep, local, turned, freq_dim, pairs)) in
            [(&kinds, 4096, 4, (128, 4, 4, 4, 3, 2, 63, 126, 63)), (&rk, 131_072, 12, (128, 10, 32, 16, 12, 4, 63, 126, 64))]
        {
            use super::super::split::{runs, runs_with, DENSE_RUNS, ERNIE_RUNS, GATED_DELTA_RUNS, PLAIN_RUNS};
            assert!(runs_with(d, DENSE_RUNS).is_ok());
            for own in [&[][..], GATED_DELTA_RUNS, PLAIN_RUNS, ERNIE_RUNS] {
                assert_eq!(runs_with(d, own).unwrap_err().msg, Dash::NOT_RUN);
            }
            assert_eq!(runs(d).unwrap_err().msg, Dash::NOT_RUN);
            let m = dense(d, vec![1], max_pos).unwrap_or_else(|e| panic!("{}", e.msg));
            assert_eq!((m.max_pos, m.layers.len(), m.rings.len()), (max_pos, layers, 3 * layers));
            assert_eq!(m.ropes.iter().map(|r| (r.theta, r.dim, r.pairs)).collect::<Vec<_>>(), [(1e4, hd, pairs)]);
            assert_eq!(m.ropes[0].scaled.is_some(), freq_dim != hd);
            // (the page's one pair turns by the page itself, its theta to the power of 0)
            assert_eq!(m.ropes[0].scaled.as_ref().map(|(f, by)| (f[turned], *by)), Some((if pairs > turned { 1.0 } else { 0.0 }, 1.0)));
            assert!(super::super::keeps_prompt(&m) && super::super::kv12::shapes(&m).iter().all(Option::is_none));
            assert_eq!((m.width(Slot::Qr), m.width(Slot::Iq)), ((2 * hd).div_ceil(64) * 64, 2 * hd));
            for (l, ops) in m.layers.iter().enumerate() {
                let at = names(ops).iter().position(|n| *n == "IdxDash").unwrap_or_else(|| panic!("layer {l}: {:?}", names(ops)));
                assert_eq!(names(ops)[at - 2..at + 4], ["Linear", "Linear", "IdxDash", "IdxPick", "Attn", "Linear"], "layer {l}");
                let (Op::IdxDash(x), Op::IdxPick(p), Op::Attn(a)) = (&ops[at], &ops[at + 1], &ops[at + 2]) else { panic!("layer {l}") };
                assert_eq!((a.dash, a.window, a.kept, a.prompt_kept, a.nk, a.d), (Some((block, local * block)), 0, None, None, nk, hd), "layer {l}");
                assert_eq!((a.warp_only(), a.lib_decode(), a.rope.map(|r| (r.span, r.pairs))), (true, false, Some((hd, pairs))), "layer {l}");
                assert_eq!(
                    (x.dim, x.block, x.span, x.row, x.theta, x.freq_dim, x.turned, x.pages, x.eps),
                    (hd, block, span, (2 * hd).div_ceil(64) * 64, 1e4, freq_dim, turned, 256.0, 1e-6),
                    "layer {l}"
                );
                assert_eq!((x.keys, x.sums), (a.ring + 1, a.ring + 2), "layer {l}");
                let shape = |r: &Ring| (r.d, r.nk, r.window, r.values, r.ratio);
                assert_eq!(
                    (shape(&m.rings[a.ring]), shape(&m.rings[x.keys]), shape(&m.rings[x.sums])),
                    ((hd, nk, 0, true, 1), (2 * hd, 1, 0, false, 1), (2 * hd / span, 1, 0, false, 1)),
                    "layer {l}"
                );
                assert_eq!((p.heads, p.ratio, p.top_k, p.dim(), p.weighted), (1, block, keep, hd, false), "layer {l}");
                let super::super::IdxKeys::Dash { ring, keys, cls, route } = p.keys else { panic!("layer {l}: {:?}", p.keys) };
                assert_eq!((ring, keys, cls), (x.sums, x.keys, x.cls), "layer {l}");
                assert_eq!((route.nk, route.local, route.top_m, route.sigma, route.span, route.windowed), (nk, local, 16, 1.0, span, true), "layer {l}");
                let Body::Mixer(Mixer::Attention(kind)) = &d.desc.blocks[2 * l].body else { panic!("layer {l}") };
                let Some(crate::runtime::kinds::IndexForm::Dash(dk)) = kind.indexer.as_ref().map(|ix| ix.form) else { panic!("layer {l}") };
                assert_eq!((route.by, route.floor), (dk.scale / (hd as f32).sqrt(), dk.floor), "layer {l}");
                // (the norms' weights and the vector that weighs a block's keys as the kernels read them, bf16)
                for i in [x.q_norm, x.k_norm, x.cls] {
                    assert!(
                        m.small[i].contains(".self_attn.dash_router.") && m.forms.contains(&(i, super::super::SmallForm::Rounded)),
                        "layer {l}: {}",
                        m.small[i]
                    );
                }
            }
        }
        let Body::Mixer(Mixer::Attention(a)) = &kinds.desc.blocks[0].body else { panic!() };
        assert_eq!(AttnOp::of(a, Slot::Proj, 0, Some(0), None).unwrap_err().msg, format!("attention: {}", Dash::NOT_RUN));
        // (the operations of a window that keeps the prompt and of the block-max indexer's masks are not its either)
        assert!(AttnOp::prompt_kept(a, Slot::Proj, 0, Some(0), None).unwrap_err().msg.contains("an indexer (true)"));
        assert!(AttnOp::kept(a, Slot::Proj, 0, Some(0), None).unwrap_err().msg.contains("no block-max indexer"));
        // (nor is DASH's a window of another length, or one that does not keep the prompt)
        for edit in [|a: &mut crate::runtime::kinds::Attn| a.window = Some(12), |a: &mut crate::runtime::kinds::Attn| a.prompt_kept = false] {
            let mut other = a.clone();
            edit(&mut other);
            let e = AttnOp::dash(&other, Slot::Proj, 0, Some(0), None).unwrap_err().msg;
            assert!(e.contains("no window or the local one as the window that keeps the prompt"), "{e}");
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (the routers taken out, the lowering names DASH's rotary, its exponents over the pairs that turn by position: a table the router's layers
        // alone are given; with the plain rotary too, the layers are the first release's, which the dense lowering takes)
        let mut first = kinds.clone();
        for (b, roles) in first.desc.blocks.iter_mut().zip(first.blocks.iter_mut()) {
            if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                a.indexer = None;
                roles.retain(|(r, _)| !r.starts_with("index_"));
            }
        }
        let e = dense(&first, vec![1], 4096).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("layer 0's rope is Rope { theta: 10000.0, dim: 128, freqs: 63, freq_dim: 126"), "{e}");
        let plain = crate::runtime::kinds::Rope::plain(1e4, 128);
        first.desc.rope = Some(plain.clone());
        for b in first.desc.blocks.iter_mut() {
            if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                a.rope = Some(plain.clone());
            }
        }
        let d = dense(&first, vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 4, 0); 4]);
    }

    /// Unlimited OCR's small model (the logits checks' random one) and its release (the recorded header): the description reads every tensor of the
    /// manifest at the manifest's shape, and the dense lowering names every one of them, a matrix's member, a small tensor or its blocks of experts'. Every
    /// layer's attention is the operation of a window that keeps the prompt (`AttnOp::prompt_kept`: the window the config's, the kernels' own window 0)
    /// over a ring that holds every key, with the rotary; the first layer's feed-forward the gated MLP's two products, the others' a block of experts the
    /// kernels take (the softmax of the router's bf16 logits, no choice bias, the best not divided by their sum, a shared expert). Such a description
    /// keeps the prompt (`keeps_prompt`: no graph is captured of it) and is not verified row after row. The same kind with its option off is the plain
    /// window's ring and operation; and the lowerings that make their attention by `AttnOp::of` refuse the option by name.
    #[test]
    fn unlimited_ocr_lowers_with_its_windows_that_keep_the_prompt() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/unlimited_ocr_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 4), 2).collect();
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.hidden, d.ropes.len()), (4, true, 512, 1));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 4, 0); 4]);
        for (l, ops) in d.layers.iter().enumerate() {
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
            assert_eq!(
                (a.prompt_kept, a.window, a.kept, a.nq, a.nk, a.d, a.dv, a.ring, a.rope.is_some()),
                (Some(2), 0, None, 4, 4, 128, 128, l, true),
                "layer {l}"
            );
            assert!(a.warp_only() && !a.lib_decode() && a.writes && a.gate.is_none() && a.sinks.is_none(), "layer {l}");
            assert_eq!(ops.iter().any(|o| matches!(o, Op::Moe(_))), l >= 1, "layer {l}: {ops:?}");
        }
        assert!(super::super::keeps_prompt(&d) && super::super::kv12::shapes(&d).iter().all(Option::is_none));
        // (each block of experts as the kernels take it)
        assert_eq!(blocks.len(), 3);
        for (ix, m, _) in &blocks {
            let (c, own) = super::super::experts::cfg_shared(m, 512, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            assert!(own.is_none() && !m.router.bias && !m.shared_gate && m.shared.is_some(), "{ix:?}");
            assert_eq!(
                (c.experts, c.router.top_k, c.router.renorm, c.router.scoring, c.router.scale),
                (16, 4, false, crate::moe::Scoring::Softmax, 1.0),
                "{ix:?}"
            );
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (the release: 12 layers of the same operation over a window of 128, heads of 128 a key head each; 11 blocks of 64 experts)
        let (released, _) = header("Unlimited-OCR.json");
        let rk = crate::runtime::describe::describe(&serde_json::from_str(&released).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let rd = dense(&rk, vec![1], 32768).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((rd.layers.len(), rd.rings.len(), rd.hidden, rd.width(Slot::Qo), rd.width(Slot::Att)), (12, 12, 1280, 1280, 1280));
        for (l, ops) in rd.layers.iter().enumerate() {
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
            assert_eq!((a.prompt_kept, a.window, a.nq, a.nk, a.d, a.ring), (Some(128), 0, 10, 10, 128, l), "layer {l}");
            assert_eq!(ops.iter().any(|o| matches!(o, Op::Moe(_))), l >= 1, "layer {l}");
        }
        assert!(rd.rings.iter().all(|r| r.window == 0 && r.token_bytes() == 2 * 10 * 128 * 2));
        assert_eq!(super::super::experts::of_layers(&rk, (0, 12), 2).count(), 11);
        // (the option off: the plain window, a ring of the window's keys and the attention every such model has, which takes graphs)
        let mut plain = kinds.clone();
        for b in plain.desc.blocks.iter_mut() {
            if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                a.prompt_kept = false;
            }
        }
        let pd = dense(&plain, vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(pd.rings.iter().all(|r| r.window == 2) && !super::super::keeps_prompt(&pd));
        let pa = pd.layers[0].iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
        assert_eq!((pa.prompt_kept, pa.window, pa.warp_only()), (None, 2, false));
        // (every other lowering refuses the option by name: the table of what each runs, and the attention's operation as they make it)
        use crate::runtime::kinds::Attn;
        assert!(super::super::split::runs_with(&kinds, super::super::split::DENSE_RUNS).is_ok());
        for own in [&[][..], super::super::split::GATED_DELTA_RUNS, super::super::split::PLAIN_RUNS] {
            assert_eq!(super::super::split::runs_with(&kinds, own).unwrap_err().msg, Attn::PROMPT_KEPT_NOT_RUN);
        }
        assert_eq!(super::super::split::runs(&kinds).unwrap_err().msg, Attn::PROMPT_KEPT_NOT_RUN);
        // (beside sinks the operation is refused, in the layer's name)
        let mut sinks = kinds.clone();
        if let Body::Mixer(Mixer::Attention(a)) = &mut sinks.desc.blocks[2].body {
            a.sinks = true;
        }
        let e = dense(&sinks, vec![1], 4096).unwrap_err().msg;
        assert!(e.contains("layer 1") && e.contains("a window that keeps the prompt on an attention with sinks"), "{e}");
    }

    /// Kolibri-1's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense
    /// lowering names every one of them, a matrix's member, a small tensor or its blocks of experts'; a ring a layer, the first and third a window of 8 with
    /// the rotary and the others over the whole context with no positions; each part between two norms (`Op::AddNorm` after each, the last one's next norm
    /// the final norm); every layer's feed-forward the experts chosen by their logits plus the choice bias (the selection's MOE_LBIAS) beside a shared
    /// expert; and it is a family the description is the whole of.
    #[test]
    fn the_random_kolibri_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/kolibri_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 4), 2).collect();
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1, d.final_norm.is_none()), (4, true, true, true));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(128, 2, 8), (128, 2, 0), (128, 2, 8), (128, 2, 0)]);
        let attn: Vec<(bool, bool)> = d
            .layers
            .iter()
            .map(|ops| ops.iter().find_map(|o| if let Op::Attn(a) = o { Some((a.rope.is_some(), a.sinks.is_some())) } else { None }).unwrap())
            .collect();
        assert_eq!(attn, [(true, false), (false, false), (true, false), (false, false)]);
        for ops in &d.layers {
            assert!(ops.iter().any(|o| matches!(o, Op::Moe(_))) && ops.iter().filter(|o| matches!(o, Op::AddNorm { .. })).count() == 2, "{ops:?}");
        }
        // (each block of experts as the kernels take it: the router's sigmoid scores, the bias on the logits, the best 2 of 8 not renormalised, a shared expert)
        for (ix, m, _) in &blocks {
            let (c, own) = super::super::experts::cfg_shared(m, 512, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            assert!(own.is_none() && m.router.bias && !m.shared_gate && m.shared.is_some(), "{ix:?}");
            assert_eq!(
                (c.experts, c.router.top_k, c.router.renorm, c.router.scoring, c.router.bias_on_logits, c.router.flags()),
                (8, 2, false, crate::moe::Scoring::Sigmoid, true, 64 | 1),
                "{ix:?}"
            );
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Nanbeige's small model (the logits checks' random one): looped depth on the executor (`kinds::Looped`, K4). The description names its three
    /// layers' blocks and tensors once, with the loop over them all, two passes and the final norm between; the dense lowering lists six layers: the three,
    /// then the three again over the same matrices and small tensors (the lowering's matrices and small tensors are the model with no loop's, each
    /// tensor named once), each of the six attentions with a ring of its own, the first pass's ring's shape. The third layer, the first pass's last,
    /// ends by adding its MLP's output and norming the residual in place by the final norm's weight; the fourth, the second pass's first, begins with
    /// its norm of the residual alone, by the first layer's weight; the sixth's last add and the final norm are the head's, as the last layer's of a
    /// model with no loop. Every block that runs is a piece of the executor's (`entry::pieces`): twelve. With `skip_loop_final_norm` the fourth layer
    /// adds and norms as a layer after another does and the third ends as it did; `num_loops` 1 is the model with no loop. A run of the middle layer
    /// alone, three times, is that layer thrice between the other two. Refused by name: the forms not run yet, a run that is not whole layers, a loop
    /// in a model whose add is scaled, and every other lowering.
    #[test]
    fn the_random_nanbeige_lowers_its_layers_again_over_the_same_matrices() {
        use crate::runtime::kinds::{Between, Looped, PassCache};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/nanbeige_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        assert_eq!((kinds.desc.blocks.len(), kinds.looped), (6, Some(Looped::whole(6, 2, Between::FinalNorm))));
        assert_eq!(kinds.order().len(), 12);
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let once = Described { looped: None, ..kinds.clone() };
        let plain = dense(&once, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let text_of = |ops: &[Op]| ops.iter().map(|o| format!("{o:?}")).collect::<Vec<_>>();
        // (the weights once: the matrices and the small tensors of the model with no loop, every tensor of the checkpoint among them once)
        let members = |x: &ModelDesc| x.mats.iter().map(|it| (it.members.clone(), it.rows, it.cols)).collect::<Vec<_>>();
        assert!(members(&d) == members(&plain) && d.small == plain.small && format!("{:?}", d.forms) == format!("{:?}", plain.forms));
        let named: Vec<String> = d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().collect();
        assert_eq!(named.len(), have.len());
        assert_eq!(named.into_iter().collect::<std::collections::BTreeSet<_>>(), have);
        assert_eq!((d.layers.len(), plain.layers.len(), d.rings.len(), plain.rings.len(), d.states.len()), (6, 3, 6, 3, 0));
        assert!(format!("{:?}", d.first) == format!("{:?}", plain.first) && d.widths == plain.widths && d.ropes.len() == 1);
        assert!(d.rings.iter().all(|r| (r.d, r.nk, r.window, r.token_bytes()) == (128, 2, 0, 2 * 2 * 128 * 2)));
        // (a ring a layer that runs, in the order they run)
        let ring = |ops: &[Op]| ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a.ring) } else { None });
        assert_eq!(d.layers.iter().map(|l| ring(l)).collect::<Vec<_>>(), (0..6).map(Some).collect::<Vec<_>>());
        // (a later pass's layer: the first pass's operations, its attention on the pass's ring)
        let on_ring = |ops: &[Op], r: usize| -> Vec<Op> {
            ops.iter()
                .map(|o| match o {
                    Op::Attn(a) => Op::Attn(AttnOp { ring: r, ..a.clone() }),
                    o => o.clone(),
                })
                .collect()
        };
        let final_w = d.final_norm.map(|f| f.0).unwrap();
        assert_eq!((d.small[final_w].as_str(), d.final_norm.map(|f| (f.1, f.2))), ("model.norm.weight", Some((Slot::D, false))));
        let between = [Op::Add { x: Slot::D }, Op::RmsNorm { x: Slot::X, w: final_w, y: Slot::X, weight: NormW::Plain, eps: 1e-5 }];
        assert_eq!(text_of(&d.layers[0]), text_of(&plain.layers[0]));
        assert_eq!(text_of(&d.layers[1]), text_of(&plain.layers[1]));
        assert_eq!(text_of(&d.layers[2]), [text_of(&plain.layers[2]), text_of(&between)].concat());
        let Op::RmsNorm { x: Slot::X, w: enter, y: Slot::H, weight: NormW::Plain, .. } = d.layers[3][0] else { panic!("{:?}", d.layers[3][0]) };
        assert_eq!(d.small[enter], "model.layers.0.input_layernorm.weight");
        assert!(matches!(plain.first, Op::RmsNorm { x: Slot::X, w, y: Slot::H, .. } if w == enter), "{:?}", plain.first);
        assert_eq!(text_of(&d.layers[3][1..]), text_of(&on_ring(&plain.layers[0], 3)));
        assert_eq!(text_of(&d.layers[4]), text_of(&on_ring(&plain.layers[1], 4)));
        assert_eq!(text_of(&d.layers[5]), text_of(&on_ring(&plain.layers[2], 5)));
        assert!(matches!(d.layers[4][0], Op::NormAdd { y: Slot::D, plus1: false, .. }));
        // (a layer's first run makes its input from the residual: every layer but the model's first begins with a norm of X into H, and no layer's first
        // run norms the residual in place)
        for (l, ops) in d.layers.iter().enumerate().skip(1) {
            let (run, r) = super::super::entry::runs(ops).into_iter().next().unwrap();
            assert_eq!(run, super::super::entry::Run::Residual, "layer {l}");
            assert!(ops[r.clone()].iter().any(|o| matches!(o, Op::RmsNorm { x: Slot::X, y: Slot::H, .. } | Op::NormAdd { .. })), "layer {l}");
            assert!(!ops[r].iter().any(|o| matches!(o, Op::RmsNorm { x: Slot::X, y: Slot::X, .. })), "layer {l}");
        }
        // (the blocks that run are the executor's pieces, a body each; the cut between two layers hands the residual and the output to add)
        assert_eq!(super::super::entry::pieces(&d.layers).unwrap().body.len(), 12);
        assert_eq!(super::super::handed_over(&d), [(Slot::X, 512), (Slot::D, 512)]);
        assert_eq!(kinds.named_layers(d.layers.len()), 3);
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (with nothing between the passes: the second pass's first layer adds the first pass's last output and norms, as a layer after another)
        let as_is = Described { looped: Some(Looped::whole(6, 2, Between::AsIs)), ..kinds.clone() };
        let a = dense(&as_is, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(text_of(&a.layers[2]), text_of(&plain.layers[2]));
        assert!(matches!(a.layers[3][0], Op::NormAdd { y: Slot::D, w, plus1: false } if w == enter), "{:?}", a.layers[3][0]);
        assert_eq!(text_of(&a.layers[3][1..]), text_of(&on_ring(&plain.layers[0], 3)));
        let mut skip: serde_json::Value = serde_json::from_str(text).unwrap();
        skip["skip_loop_final_norm"] = true.into();
        assert_eq!(crate::runtime::describe::describe(&skip).unwrap().looped, as_is.looped);
        // (one pass: the model with no loop)
        let mut one: serde_json::Value = serde_json::from_str(text).unwrap();
        one["num_loops"] = 1.into();
        let one = crate::runtime::describe::describe(&one).unwrap();
        assert!(one.looped.is_none() && format!("{:?}", dense(&one, vec![2], 4096).unwrap()) == format!("{plain:?}"));
        // (a run of the middle layer alone, three times: that layer thrice between the other two, the norm between its passes and none after the last)
        let middle = Described { looped: Some(Looped { blocks: (2, 4), passes: 3, between: Between::FinalNorm, cache: PassCache::Own }), ..kinds.clone() };
        let s = dense(&middle, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((s.layers.len(), s.rings.len(), members(&s) == members(&plain)), (5, 5, true));
        assert_eq!(s.layers.iter().map(|l| ring(l)).collect::<Vec<_>>(), [Some(0), Some(1), Some(3), Some(4), Some(2)]);
        assert_eq!(text_of(&s.layers[1]), [text_of(&plain.layers[1]), text_of(&between)].concat());
        let again = |r: usize| {
            let mut ops = on_ring(&plain.layers[1], r);
            let Op::NormAdd { w, .. } = ops[0] else { panic!("{:?}", ops[0]) };
            ops[0] = Op::RmsNorm { x: Slot::X, w, y: Slot::H, weight: NormW::Plain, eps: 1e-5 };
            ops
        };
        assert_eq!(text_of(&s.layers[2]), [text_of(&again(3)), text_of(&between)].concat());
        assert_eq!(text_of(&s.layers[3]), text_of(&again(4)));
        assert_eq!(text_of(&s.layers[4]), text_of(&plain.layers[2]));
        // (refused by name)
        let refused = |d: &Described, words: &str| {
            let e = dense(d, vec![2], 4096).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{words}: {e}");
        };
        refused(&Described { looped: Some(Looped::whole(6, 2, Between::FinalNormPlusEntry)), ..kinds.clone() }, Looped::PLUS_ENTRY_NOT_RUN);
        refused(
            &Described { looped: Some(Looped { cache: PassCache::Last, ..Looped::whole(6, 2, Between::FinalNorm) }), ..kinds.clone() },
            Looped::LAST_CACHE_NOT_RUN,
        );
        refused(&Described { looped: Some(Looped { blocks: (1, 3), ..Looped::whole(6, 2, Between::AsIs) }), ..kinds.clone() }, Looped::NOT_RUN);
        refused(&Described { looped: Some(Looped { blocks: (0, 8), ..Looped::whole(6, 2, Between::AsIs) }), ..kinds.clone() }, "blocks 0..8 of a model of 6");
        let mut scaled = kinds.clone();
        scaled.desc.blocks.iter_mut().for_each(|b| b.residual = crate::runtime::kinds::Residual::AddScaled(0.5));
        refused(&scaled, Looped::NOT_RUN);
        assert!(super::super::split::runs(&kinds).unwrap_err().msg.contains(Looped::NOT_RUN));
        assert!(super::super::split::runs(&once).is_ok());
    }

    /// Beam's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense
    /// lowering names every one of them, a matrix's member, a small tensor or its blocks of experts'; a ring a layer, layers 0, 1, 3 and 4 a window of 8
    /// with the rotary and layers 2 and 5 over the whole context with no positions, their queries scaled by position (2048 and 0.1); every attention's
    /// gate a value a channel, its rows stacked after q, k and v, with its bias a head a small tensor; each block's output normed in place and added by
    /// the gated residual of its own two factors; the head capped at 30; the last three layers' experts chosen inside the best of two groups, with no
    /// shared expert; and it is a family the description is the whole of.
    #[test]
    fn the_random_beam_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/beam_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 6), 2).collect();
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1, d.final_norm.is_none(), d.softcap), (6, true, true, true, 30.0));
        let windows = [8, 8, 0, 8, 8, 0];
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), windows.map(|w| (128, 2, w)).to_vec());
        for (l, ops) in d.layers.iter().enumerate() {
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
            let full = windows[l] == 0;
            assert_eq!((a.rope.is_some(), a.q_pos_scale, a.stride), (!full, full.then_some((2048.0, 0.1)), 512 + 256 + 256 + 512), "layer {l}");
            let g = a.gate.unwrap();
            assert_eq!((g.off, g.step, g.head, g.norm), (1024, 128, false, false), "layer {l}");
            assert_eq!(a.gate_bias.map(|i| d.small[i].clone()), Some(format!("model.layers.{l}.self_attn.gate_bias")), "layer {l}");
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::GatedResidual { .. })).count(), 2, "layer {l}");
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::RmsNorm { x: Slot::O, y: Slot::O, .. })).count(), 2, "layer {l}");
            assert_eq!(ops.iter().any(|o| matches!(o, Op::Moe(_))), l >= 3, "layer {l}");
        }
        for (ix, m, _) in &blocks {
            let (c, own) = super::super::experts::cfg_shared(m, 256, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            assert!(own.is_none() && m.router.bias && m.shared.is_none(), "{ix:?}");
            assert_eq!(
                (c.experts, c.router.top_k, c.router.renorm, c.router.scoring, c.router.groups, c.router.groups_zero, c.router.scale),
                (8, 2, true, crate::moe::Scoring::Sigmoid, Some((2, 1)), false, 2.5),
                "{ix:?}"
            );
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Ergo's small model (the logits checks' random one, `ergo_tiny_manifest.json`, the release's names and types): the description reads every tensor of
    /// its manifest at the manifest's shape, and the dense lowering names every one of them, a matrix's member (the shared expert's two read turned), a small
    /// tensor or its blocks of experts'. Each layer: its attention's norm, q, k and v as the one stored matrix, a ring windowed at 8 on the sliding layers
    /// (0 and 2) with the rotary in interleaved pairs and none on the others; each block's output normed, then the gate a channel of its parameter
    /// (`SmallForm::ResGate`, alpha and beta of the one tensor); the first layer's MLP up, relu(x)^2, down; the others' shared expert (up, relu(x)^2, down,
    /// its norm) into D, the experts normed by their own weights (`MoeOp::out_norm`, fp32) into O, then O plus D (`Op::Blend` of ones). Every norm's
    /// weight, fp32 as released, is held as bf16 (`SmallForm::Rounded`); the final norm the last layer's last operation. The release lowers whole by
    /// its header, its MXFP8 and MXFP4 releases to the same operations (their stacks read by their scales). It is a family of described layers.
    #[test]
    fn the_random_ergo_lowers_with_its_gates_and_normed_experts() {
        use super::super::SmallForm::{Const, ResGate, Rounded};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/ergo_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 4), 2).collect();
        assert_eq!(blocks.len(), 3);
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let member = |n: &String| crate::weights::member_turned(n).unwrap_or(n).to_string();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter().map(member)).chain(d.small.iter().cloned()).filter(|n| !n.is_empty()).chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.lm == d.embed + 1, d.final_norm.is_none(), d.softcap), (4, true, true, 0.0));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), [(64, 2, 8), (64, 2, 0), (64, 2, 8), (64, 2, 0)]);
        let form = |i: usize| d.forms.iter().find(|f| f.0 == i).map(|f| f.1);
        let f32s = super::super::read_f32(&d);
        for (l, ops) in d.layers.iter().enumerate() {
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
            assert_eq!((a.rope.map(|r| r.inter), a.stride), (if l % 2 == 0 { Some(true) } else { None }, (4 + 2 * 2) * 64), "layer {l}");
            let gates: Vec<(usize, usize)> =
                ops.iter().filter_map(|o| if let Op::GatedResidual { alpha, beta } = o { Some((*alpha, *beta)) } else { None }).collect();
            assert_eq!(gates.len(), 2, "layer {l}");
            for (b, &(alpha, beta)) in gates.iter().enumerate() {
                let p = if b == 0 { "post_attention_residual" } else { "post_ffn_residual" };
                assert_eq!(
                    (d.small[alpha].as_str(), d.small[beta].as_str()),
                    (format!("layers.{l}.{p}.scale").as_str(), format!("layers.{l}.{p}.scale").as_str())
                );
                assert!(matches!(
                    (form(alpha), form(beta)),
                    (Some(ResGate { beta: false, temperature: 1.0, merged: false }), Some(ResGate { beta: true, temperature: 1.0, merged: false }))
                ));
            }
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::RmsNorm { x: Slot::O, y: Slot::O, .. })).count(), 2, "layer {l}");
            let bodies = super::super::entry::runs(ops).iter().filter(|(k, _)| *k == super::super::entry::Run::Body).count();
            assert_eq!(bodies, 2, "layer {l}: an attention's body and a feed-forward's");
            let moe = ops.iter().position(|o| matches!(o, Op::Moe(_)));
            assert_eq!(moe.is_some(), l > 0, "layer {l}");
            if let Some(i) = moe {
                let Op::Moe(m) = ops[i] else { unreachable!() };
                let (w, eps) = m.out_norm.unwrap();
                assert_eq!(
                    (d.small[w].as_str(), eps, m.y, f32s.contains(&w)),
                    (format!("layers.{l}.feed_forward.expert_output_norm.scale").as_str(), 1e-12, Slot::O, true)
                );
                assert!(
                    matches!(ops[i - 1], Op::RmsNorm { x: Slot::Xc, y: Slot::D, .. }) && matches!(ops[i - 4], Op::Linear { x: Slot::H, y: Slot::Gu, .. }),
                    "layer {l}"
                );
                // (the shared expert's operations and the sum are the body's, between the residual's: one body a block)
                assert!(ops[i - 4..i + 2].iter().all(|o| !super::super::entry::residual_op(o)), "layer {l}");
                assert!(matches!(ops[i - 3], Op::GatedAct { inter: 256, act: crate::moe::Act::Relu2 }), "layer {l}");
                let Op::Blend { x: Slot::O, y: Slot::D, factors, width: 256 } = ops[i + 1] else { panic!("layer {l}: {:?}", ops[i + 1]) };
                assert_eq!(form(factors), Some(Const(1.0, 512)));
                let Op::Linear { w: up, .. } = ops[i - 4] else { unreachable!() };
                assert_eq!(d.mats[up].members, [crate::weights::turned_member(&format!("layers.{l}.feed_forward.shared_up_proj"))]);
                assert_eq!((d.mats[up].rows, d.mats[up].cols, d.mats[up + 1].rows, d.mats[up + 1].cols), (256, 256, 256, 256));
            } else {
                assert!(ops.iter().any(|o| matches!(o, Op::GatedAct { inter: 512, act: crate::moe::Act::Relu2 })), "layer 0's MLP");
            }
        }
        // (every norm's weight held as bf16: the blocks', the queries' and keys', the shared experts', the final one; none of them fp32)
        for (i, n) in d.small.iter().enumerate().filter(|(_, n)| n.ends_with("norm.weight") || n.ends_with("shared_expert_output_norm.scale")) {
            assert_eq!(form(i), Some(Rounded), "{n}");
        }
        assert!(matches!(d.layers[3].last(), Some(Op::RmsNorm { x: Slot::X, y: Slot::H, .. })));
        // (nothing first: every layer's first run, the first's too, its norm of the residual into H)
        assert!(matches!(d.first, Op::Nop));
        for ops in &d.layers {
            assert!(matches!(ops[0], Op::RmsNorm { x: Slot::X, y: Slot::H, .. }) && super::super::entry::runs(ops)[0].0 == super::super::entry::Run::Residual);
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (the releases: the bf16 one lowers whole, and the MXFP8 one to the same operations, its experts' stacks read by their scales; the planner's
        // lowering of it too: `split::lowered_described`)
        let release = |f: &str| {
            let h: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/headers").join(f)).unwrap()).unwrap();
            crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap()
        };
        let low = dense(&release("Ergo-bf16.json"), vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((low.layers.len(), low.rings.iter().filter(|r| r.window == 512).count()), (64, 48));
        let fp8 = dense(&release("Ergo-mxfp8.json"), vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{:?}", fp8.layers), format!("{:?}", low.layers), "the MXFP8 release's operations the bf16 one's");
        super::super::split::lowered_described(&release("Ergo-mxfp8.json"), 64, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        // (and the MXFP4 one, its stacks' codes two a byte: the matrices' own shapes in its description)
        let h = crate::runtime::describe_tests::ergo_mxfp4_header();
        let fp4 = crate::runtime::describe::describe(&serde_json::from_str(h["config"].as_str().unwrap()).unwrap()).unwrap();
        let low4 = dense(&fp4, vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{:?}", low4.layers), format!("{:?}", low.layers), "the MXFP4 release's operations the bf16 one's");
        super::super::split::lowered_described(&fp4, 64, 4096).unwrap_or_else(|e| panic!("{}", e.msg));
    }

    /// A residual of two factors a block (`Residual::Mixed`, Beam's) on the dense lowering, in a model whose parts are each between two norms (Kolibri-1's
    /// small one, its rule changed): each block's output normed in place, then the gated residual of the block's own two constants (`SmallForm::Const`,
    /// a column each, read from no tensor), then the next block's norm of the residual into H; the final norm the last layer's last operation, so the
    /// head adds nothing. One block of another rule is refused.
    #[test]
    fn a_residual_of_two_factors_a_block_lowers_to_the_gated_residual() {
        use super::super::SmallForm::Const;
        use crate::runtime::kinds::Residual;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/kolibri_tiny_manifest.json")).unwrap()).unwrap();
        let mut kinds = crate::runtime::describe::describe(&serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap()).unwrap();
        let factors = |i: usize| (((i as f32 - 1.0) / i as f32).sqrt(), (1.0 / i as f32).sqrt());
        for (b, block) in kinds.desc.blocks.iter_mut().enumerate() {
            let (keep, add) = factors(b + 2);
            block.residual = Residual::Mixed { keep, add };
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(d.final_norm.is_none() && matches!(d.first, Op::RmsNorm { x: Slot::X, y: Slot::H, .. }));
        let form = |i: usize| d.forms.iter().find(|f| f.0 == i).map(|f| f.1);
        for (l, ops) in d.layers.iter().enumerate() {
            let gated: Vec<(usize, usize, usize)> =
                ops.iter().enumerate().filter_map(|(i, o)| if let Op::GatedResidual { alpha, beta } = o { Some((i, *alpha, *beta)) } else { None }).collect();
            assert_eq!(gated.len(), 2, "layer {l}: {ops:?}");
            for (j, &(i, alpha, beta)) in gated.iter().enumerate() {
                let (keep, add) = factors(2 * l + j + 2);
                assert!(matches!((form(alpha), form(beta)), (Some(Const(a, 512)), Some(Const(b, 512))) if a == keep && b == add), "layer {l} block {j}");
                assert!((d.small[alpha].as_str(), d.small[beta].as_str()) == ("", ""), "layer {l}: the factors read no tensor");
                assert!(matches!(ops[i - 1], Op::RmsNorm { x: Slot::O, y: Slot::O, .. }), "layer {l} block {j}: its output normed before the add");
                // (then the next norm of the residual into H: the feed-forward's, the final one after the last layer, or the next layer's first operation)
                let next = matches!(ops.get(i + 1), Some(Op::RmsNorm { x: Slot::X, y: Slot::H, .. }));
                assert_eq!(next, j == 0 || l + 1 == d.layers.len(), "layer {l} block {j}");
                assert!(l == 0 || matches!(ops[0], Op::RmsNorm { x: Slot::X, y: Slot::H, .. }), "layer {l}");
            }
            assert!(!ops.iter().any(|o| matches!(o, Op::AddNorm { .. } | Op::NormAdd { .. } | Op::Add { .. })), "layer {l}");
            assert_eq!(matches!(ops.last(), Some(Op::RmsNorm { x: Slot::X, y: Slot::H, .. })), l + 1 == d.layers.len(), "layer {l}");
        }
        kinds.desc.blocks[3].residual = Residual::Add;
        assert!(dense(&kinds, vec![2], 4096).is_err());
    }

    /// A.X-K2's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the lowering
    /// of the latent attention on plain residuals names every one of them, a matrix's member, a small tensor or its blocks of experts'. Each layer: its
    /// first norm and its gate (the model's first layer's too: its operations, not the description's first), the latent attention with its gate in the queries' product
    /// of the normed and the raw latent (q_b [2 (128 + 64), 2 x 64]) and its indexer turning in halves, a ring of latents and one of the indexer's keys;
    /// then the first layer's MLP after a plain norm, the others' experts after a gated one, chosen in the best group of two with the other at a rank of 0
    /// (the selection's MOE_GZERO). It is a family of the GLM-5.3 row.
    #[test]
    fn the_random_axk2_lowers_with_every_tensor_named() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/axk2_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = latent_moe(&kinds, vec![2], 4096, &super::super::Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 4), 2).collect();
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1, d.family, d.softcap), (4, true, true, LATENT, 0.0));
        assert_eq!((d.width(Slot::Mid), d.width(Slot::Hq), d.ropes.len(), d.rings.len()), (16, 256, 1, 8));
        // (the first layer's norm is gated: the layer's own first operation, not the description's, so that its run makes H from the residual)
        assert!(matches!(d.first, Op::Nop) && matches!(d.layers[0][0], Op::RmsNorm { x: Slot::X, y: Slot::H, weight: NormW::Rounded, .. }));
        for (l, ops) in d.layers.iter().enumerate() {
            let gates: Vec<usize> = ops.iter().enumerate().filter_map(|(i, o)| matches!(o, Op::NormGate { x: Slot::H, rank: 16, .. }).then_some(i)).collect();
            let at = ops.iter().position(|o| matches!(o, Op::Mla(_))).unwrap();
            // (the attention's norm's gate just before the attention; the experts' norm's just before them; the first layer's MLP has none)
            assert_eq!(gates.first(), Some(&(at - 1)), "layer {l}: {ops:?}");
            match ops.iter().position(|o| matches!(o, Op::Moe(_))) {
                Some(moe) => assert_eq!((l > 0, gates.len(), gates[1]), (true, 2, moe - 1), "layer {l}"),
                None => assert_eq!((l, gates.len()), (0, 1)),
            }
            let Op::Mla(a) = &ops[at] else { unreachable!() };
            assert!(a.q_raw && a.q_gate && a.parts.index_half && !a.gate && a.head_gate.is_none(), "layer {l}");
            assert_eq!((a.q_head(), a.q_in(), d.mats[a.q_b].rows, d.mats[a.q_b].cols), (192, 128, 384, 128), "layer {l}");
            let x = a.indexer.as_ref().unwrap();
            assert_eq!((x.pick.top_k, x.pick.ratio, x.dim, a.rot.map(|r| r.index)), (48, 1, 128, Some(64)), "layer {l}");
            for op in ops {
                if let Op::NormGate { down, up, .. } = op {
                    assert!(d.small[*down].ends_with("W_down.weight") && d.small[*up].ends_with("W_up.weight"), "layer {l}");
                }
            }
        }
        for (ix, m, _) in &blocks {
            let (c, own) = super::super::experts::cfg_shared(m, 256, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            assert!(own.is_none() && m.router.bias && !m.shared_gate && m.shared.is_some(), "{ix:?}");
            assert_eq!(
                (c.experts, c.router.top_k, c.router.renorm, c.router.scoring, c.router.groups, c.router.groups_zero, c.router.scale),
                (8, 2, true, crate::moe::Scoring::Sigmoid, Some((2, 1)), true, 2.5),
                "{ix:?}"
            );
            assert_eq!(c.router.flags(), 128 | 1 | 2 | (2 << 8) | (1 << 16), "{ix:?}");
        }
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::GlmDsa));
    }

    /// Hy4's first release's small model: the lowering of the latent attention on streams that do not mix takes its indexer of a key a token, whose
    /// rotary turns the trailing channels of its queries and keys (`MlaRot::tail`: the attention's 64 channels of the indexer's 128), on the layers whose
    /// indexer is their own; the layers whose indexer is shared hold none and take the picks of the last such layer before them (`MlaOp::lent`, its keys'
    /// ring), and a stage that begins at one of them is refused in words. Its epsilon is 1e-6, the readers' one: no bound of its positions. The release
    /// (its recorded header, 1e-5) is held to the positions where its indexer keeps every key, 2,048, by the lowering, in the words of the readers' two
    /// epsilons.
    #[test]
    fn the_random_hy4_lowers_its_trailing_rotary_and_lent_picks() {
        use super::super::Stage;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |f: &str| -> serde_json::Value { serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures").join(f)).unwrap()).unwrap() };
        let config = |f: &str| -> serde_json::Value { serde_json::from_str(read(f)["config"].as_str().unwrap()).unwrap() };
        let kinds = crate::runtime::describe::describe(&config("hy4_tiny_manifest.json")).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = latent_streams(&kinds, vec![2], 4096, &Stage::whole(4)).unwrap_or_else(|e| panic!("{}", e.msg));
        let mla: Vec<&super::super::mla::MlaOp> = d.layers.iter().flatten().filter_map(|op| if let Op::Mla(a) = op { Some(a) } else { None }).collect();
        assert_eq!(mla.len(), 4);
        for (l, a) in mla.iter().enumerate() {
            let own = l < 2;
            assert_eq!((a.indexer.is_some(), a.lent.is_some()), (own, !own), "layer {l}");
            assert_eq!(a.rot.map(|r| (r.index, r.tail)), Some(if own { (64, true) } else { (0, false) }), "layer {l}");
        }
        let pick = &mla[1].indexer.as_ref().unwrap().pick;
        assert_eq!((pick.top_k, pick.ratio, mla[1].indexer.as_ref().unwrap().dim), (12, 1, 128));
        assert_eq!((mla[2].lent.as_ref(), mla[3].lent.as_ref()), (Some(pick), Some(pick)));
        assert_eq!((whole_within(&kinds), d.max_pos), (None, 4096));
        let apart = latent_streams(&kinds, vec![2], 4096, &Stage { layers: (2, 4), first: false, last: true }).unwrap_err().msg;
        assert_eq!(apart, split_apart_picks(2));
        latent_streams(&kinds, vec![2], 4096, &Stage { layers: (1, 4), first: false, last: true }).unwrap_or_else(|e| panic!("{}", e.msg));
        // (the release: its epsilon is not the other reader's)
        let release = crate::runtime::describe::describe(&config("headers/Hy4-preview.json")).unwrap_or_else(|e| panic!("{}", e.msg));
        let why = crate::runtime::kinds::Indexer::KEY_EPS_APART;
        assert_eq!((whole_within(&release), whole_why(&release)), (Some(2048), why));
        let low = latent_streams(&release, vec![2], 131072, &Stage::whole(release.desc.blocks.len() / 2)).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(low.max_pos, 2048);
        assert!(
            past_whole(4096, 2048, why).starts_with("4096 tokens of context, where the model runs up to 2048 in this release")
                && past_whole(1, 1, why).contains(why)
        );
    }

    /// LongCat-Flash-Lite's small model: the first layer begins with the averaged n-gram embedding's operations, the embedding's own run
    /// (`entry::Run::Embed`, no block's): the tables' rows by the host (`NgramRows::mean`, the tables one matrix held there, a state of the sequence's
    /// last 4 tokens), each table's row through its projection added to the tokens' rows, and the mean's scale, the blend of X with itself by half of
    /// 1/9 each; then the layer's own first norm, and LongCat-Flash's layers as they are. The description's first operation is none. A stage of the second
    /// layer holds none of it; tables on the GPU are refused in words.
    #[test]
    fn the_random_longcat_lite_lowers_its_averaged_embedding_first() {
        use super::super::entry::{pieces, runs, Run};
        use super::super::{SmallForm, Stage};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/longcat_lite_tiny_manifest.json")).unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap()).unwrap();
        let g = kinds.desc.embed.ngram.unwrap();
        let (h, nt) = (kinds.desc.hidden, g.tables());
        assert_eq!((h, nt, g.order), (256, 8, 5));
        let d = latent_moe(&kinds, vec![2], 4096, &Stage::whole(2)).unwrap_or_else(|e| panic!("{}", e.msg));
        let plain: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/longcat_tiny_manifest.json")).unwrap()).unwrap();
        let base = latent_moe(
            &crate::runtime::describe::describe(&serde_json::from_str(plain["config"].as_str().unwrap()).unwrap()).unwrap(),
            vec![2],
            4096,
            &Stage::whole(2),
        )
        .unwrap();
        let ops = &d.layers[0];
        let Op::NgramRows(x) = &ops[0] else { panic!("{:?}", ops[0]) };
        assert_eq!((x.mean, x.per, x.row, x.order, x.eos, x.map, x.segments, x.norm), (Some(g), 2, 32, 5, 2, None, false, None));
        assert_eq!(
            (d.host.clone(), d.states[x.hist], d.mats[x.table].rows, d.mats[x.table].cols),
            (vec![x.table], 16, (0..8).map(|i| 8192 + 2 * i + 1).sum(), 32)
        );
        assert_eq!(d.mats[x.table].members, (0..8).map(|i| format!("model.ngram_embeddings.embedders.{i}.weight")).collect::<Vec<_>>());
        for i in 0..nt {
            let (Op::Cols { from: Slot::In, from_row, from_at, to: Slot::Kv, to_row: 32, to_at: 0, width: 32 }, Op::Linear { w, x: Slot::Kv, y: Slot::O, .. }) =
                (&ops[1 + 3 * i], &ops[2 + 3 * i])
            else {
                panic!("table {i}: {:?}", &ops[1 + 3 * i..3 + 3 * i])
            };
            assert_eq!((*from_row, *from_at, *w), (h, 32 * i, x.table + 1 + i), "table {i}");
            assert_eq!((d.mats[*w].members.clone(), d.mats[*w].rows, d.mats[*w].cols), (vec![format!("model.ngram_embeddings.post_projs.{i}.weight")], h, 32));
            assert!(matches!(ops[3 + 3 * i], Op::Add { x: Slot::O }), "table {i}");
        }
        let Op::Blend { x: Slot::X, y: Slot::X, factors, width } = ops[1 + 3 * nt] else { panic!("{:?}", ops[1 + 3 * nt]) };
        assert_eq!(width, h);
        assert!(d.forms.iter().any(|(k, f)| *k == factors && *f == SmallForm::Const(0.5 / 9.0, 2 * h)) && d.small[factors].is_empty());
        assert!(matches!(ops[2 + 3 * nt], Op::RmsNorm { x: Slot::X, y: Slot::H, .. }) && matches!(d.first, Op::Nop));
        // (the rest of the layer is LongCat-Flash's, whose first norm is the description's first operation)
        assert_eq!(ops.len() - (3 + 3 * nt), base.layers[0].len());
        assert_eq!((d.layers[1].len(), d.widths[Slot::In as usize], d.widths[Slot::Kv as usize]), (base.layers[1].len(), h, 32));
        let r = runs(ops);
        assert_eq!((r[0].clone(), r[1].0), ((Run::Embed, 0..2 + 3 * nt), Run::Residual));
        let p = pieces(&d.layers).unwrap();
        assert_eq!((p.embed.clone(), p.body.len(), p.before[0].clone()), (Some(0..2 + 3 * nt), 10, (0, 2 + 3 * nt..3 + 3 * nt)));
        assert_eq!(pieces(&base.layers).unwrap().embed, None);
        let later = latent_moe(&kinds, vec![2], 4096, &Stage { layers: (1, 2), first: false, last: true }).unwrap();
        assert!(later.host.is_empty() && !later.layers.iter().flatten().any(|op| matches!(op, Op::NgramRows(_))));
        let mut gpu = kinds.clone();
        gpu.desc.embed.ngram = Some(crate::runtime::kinds::NgramMean { table: crate::runtime::kinds::TableAt::Gpu, ..g });
        assert!(latent_moe(&gpu, vec![2], 4096, &Stage::whole(2)).unwrap_err().msg.contains(super::super::ngram::MEAN_ON_GPU));
    }

    /// LongCat-Flash's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the
    /// lowering of the latent attention on plain residuals names every one of them, a layer its five blocks (`latent_layer`). Each layer: the first
    /// attention; its MLP's norm into `SHORTCUT`, which the MLP reads; the second attention and MLP on H; the second MLP's add, then the experts on
    /// `SHORTCUT`, their output the next layer's first add (the last's before the final norm). The latents' norms' weights are scaled at load by 2 (the
    /// query latent's) and sqrt(2) (the key-value one's), each its own form. The experts' router scores the 8 routed experts and the 4 identity ones by its
    /// fp32 logits' softmax, a choice bias, no renorm, times 6. A stage of the second layer begins with the first layer's experts' add. Layers whose
    /// experts read another block's normed input, or a block's that is no feed-forward, are refused.
    #[test]
    fn the_random_longcat_lowers_with_its_shortcut_and_identity_experts() {
        use crate::runtime::kinds::{Body, Ffn};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/longcat_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        assert_eq!(latent_layer(&kinds).unwrap(), (5, Some(1)));
        let d = latent_moe(&kinds, vec![2], 4096, &super::super::Stage::whole(2)).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 2), 5).collect();
        assert_eq!(blocks.iter().map(|b| (b.0.layer, b.0.moe)).collect::<Vec<_>>(), [(0, 0), (1, 1)]);
        let experts: std::collections::BTreeSet<String> = blocks.iter().flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1, d.family, d.softcap), (2, true, true, LATENT, 0.0));
        assert_eq!((d.width(SHORTCUT), d.width(Slot::H), d.width(Slot::Gu), d.ropes.len(), d.rings.len()), (256, 256, 1024, 1, 4));
        assert!(matches!(d.first, Op::RmsNorm { x: Slot::X, y: Slot::H, .. }));
        // (the operations of a layer, by kind and the slots they read and write)
        let shape = |o: &Op| -> String {
            match o {
                Op::Add { x } => format!("add {x:?}"),
                Op::RmsNorm { x, y, .. } => format!("norm {x:?} {y:?}"),
                Op::Mla(_) => "mla".into(),
                Op::Linear { x, y, .. } => format!("linear {x:?} {y:?}"),
                Op::GatedAct { .. } => "act".into(),
                Op::Moe(m) => format!("moe {} {:?} {:?} {:?}", m.block, m.x, m.y, m.router_input()),
                o => format!("{o:?}"),
            }
        };
        for (l, ops) in d.layers.iter().enumerate() {
            let mut want: Vec<String> = if l == 0 { Vec::new() } else { vec!["add D".into(), "norm X H".into()] };
            want.extend(["mla", "add O", "norm X Proj", "linear Proj Gu", "act", "linear M D"].map(String::from));
            want.extend(["add D", "norm X H", "mla", "add O", "norm X H", "linear H Gu", "act", "linear M D"].map(String::from));
            want.extend(["add D".to_string(), format!("moe {l} Proj D Proj")]);
            if l == 1 {
                want.extend(["add D", "norm X H"].map(String::from));
            }
            assert_eq!(ops.iter().map(shape).collect::<Vec<_>>(), want, "layer {l}");
        }
        // (each latent's norm scaled by its factor at load: the query latent's by 2, the key-value latent's by sqrt(2))
        for (l, ops) in d.layers.iter().enumerate() {
            for a in ops.iter().filter_map(|o| if let Op::Mla(a) = o { Some(a) } else { None }) {
                let form = |i: usize| d.forms.iter().find(|f| f.0 == i).map(|f| f.1);
                assert!(d.small[a.q_norm].ends_with("q_a_layernorm.weight") && d.small[a.kv_norm].ends_with("kv_a_layernorm.weight"), "layer {l}");
                assert_eq!((form(a.q_norm), form(a.kv_norm)), (Some(super::super::SmallForm::Scaled(2.0)), Some(super::super::SmallForm::Scaled(2f32.sqrt()))));
                assert_eq!(form(a.kv_b), None, "layer {l}");
            }
        }
        assert_eq!(d.forms.len(), 8);
        for (ix, m, _) in &blocks {
            let c = super::super::experts::cfg(m, 256, 128).unwrap_or_else(|e| panic!("{ix:?}: {}", e.msg));
            let r = c.router;
            assert_eq!(
                (c.experts, r.zero, r.top_k, r.renorm, r.scoring, r.bf16_logits, r.scale, r.groups, m.router.bias),
                (8, 4, 3, false, crate::moe::Scoring::Softmax, false, 6.0, None, true),
                "{ix:?}"
            );
            assert_eq!((r.scored(c.experts), r.flags()), (12, 0), "{ix:?}");
        }
        // (a stage of the second layer: its first operation the first layer's experts' add)
        let tail = latent_moe(&kinds, vec![2], 4096, &super::super::Stage { layers: (1, 2), first: false, last: true }).unwrap();
        assert!(tail.layers[0].is_empty() && matches!(tail.layers[1][..2], [Op::Add { x: Slot::D }, Op::RmsNorm { x: Slot::X, y: Slot::H, .. }]));
        assert!(matches!(tail.layers[1].iter().find(|o| matches!(o, Op::Moe(_))), Some(Op::Moe(m)) if m.block == 0 && m.x == SHORTCUT));
        // (experts on the second MLP's normed input lower too; on an attention's, refused)
        let read = |b: usize, j: usize| {
            let mut k = kinds.clone();
            for l in 0..2 {
                if let Body::Ffn(Ffn::Moe(m)) = &mut k.desc.blocks[5 * l + b].body {
                    m.input_of = Some(5 * l + j);
                }
            }
            latent_moe(&k, vec![2], 4096, &super::super::Stage::whole(2)).map(|_| ())
        };
        assert!(read(4, 1).is_ok() && read(4, 3).is_ok());
        assert!(read(4, 0).unwrap_err().msg.contains("closed by them"));
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::LongCat));
    }

    /// MiniMax's small model (the logits checks' random one): the description reads every tensor of its manifest at the manifest's shape, and the dense lowering
    /// names every one of them, a matrix's member or a small tensor. Every norm is times (1 + its weight): the first operation's, each layer's two, the q and k
    /// norms', the final one's. A sparse layer is the index product (its queries' rows, then the key's), the indexer's queries and a key a token (`Op::IdxMean`
    /// over pools of one token), the pick that keeps blocks by their best key, a mask a key-value head (`IdxKeys::BlockMax`), and the attention over the masks
    /// (`AttnOp::kept`), with a ring of raw keys and one of the tokens' keys after its keys and values; the layer that is not sparse is the plain attention. The
    /// first layer's MLP is its two products with the gpt-oss SwiGLU's operation between them, the others' blocks of experts.
    #[test]
    fn the_random_minimax_lowers_with_every_tensor_named() {
        use super::super::{IdxKeys, IdxPick};
        use crate::moe::Act;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/minimax_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let experts: std::collections::BTreeSet<String> =
            super::super::experts::of_layers(&kinds, (0, 4), 2).flat_map(|(_, _, roles)| roles.iter().flat_map(|(_, s)| s.names())).collect();
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().chain(experts).collect();
        assert_eq!(named, have);
        assert_eq!((d.layers.len(), d.states.is_empty(), d.lm == d.embed + 1), (4, true, true));
        // (the norms times (1 + w): the first, each layer's, the final one on the last rows)
        assert!(matches!(d.first, Op::RmsNorm { weight: NormW::PlusOne, .. }));
        assert!(d.layers.iter().flatten().all(|o| !matches!(o, Op::NormAdd { plus1: false, .. })));
        assert_eq!(d.layers.iter().flatten().filter(|o| matches!(o, Op::NormAdd { plus1: true, .. })).count(), 7);
        assert!(matches!(d.final_norm, Some((_, Slot::D, true))));
        // (a sparse layer's three rings, the other's one; the index product's rows and the index queries' in their slots)
        let kv = (128, 2, 0, true);
        let key = (64, 1, 0, false);
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window, r.values)).collect::<Vec<_>>(), vec![kv, key, key, kv, key, key, kv, kv, key, key]);
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Qo), d.width(Slot::Att), d.width(Slot::Qr), d.width(Slot::Iq)), (4608, 4096, 4096, 192, 128));
        let names = |ops: &[Op]| ops.iter().map(crate::dynamic::rows::op_name).collect::<Vec<_>>();
        let sparse = ["Linear", "Linear", "IdxMean", "IdxPick", "Attn", "Linear", "NormAdd"];
        assert_eq!(names(&d.layers[0]), [&sparse[..], &["Linear", "GatedAct", "Linear"]].concat());
        assert_eq!(names(&d.layers[1]), [&["NormAdd"], &sparse[..], &["Moe"]].concat());
        assert_eq!(names(&d.layers[2]), ["NormAdd", "Linear", "Attn", "Linear", "NormAdd", "Moe"]);
        assert_eq!(names(&d.layers[3]), [&["NormAdd"], &sparse[..], &["Moe"]].concat());
        for (l, ring) in [(0usize, 0usize), (1, 3), (3, 7)] {
            let ops = &d.layers[l];
            let Some(Op::Attn(a)) = ops.iter().find(|o| matches!(o, Op::Attn(_))) else { panic!("layer {l}: no attention") };
            assert_eq!(
                (a.kept, a.ring, a.nq, a.nk, a.d, a.picked, a.warp_only(), a.lib_decode()),
                (Some(8), ring, 32, 2, 128, false, true, false),
                "layer {l}"
            );
            assert!(matches!(a.norm, super::super::attn::QkNorm::Plus1 { .. }) && a.rope.is_some_and(|r| (r.span, r.pairs) == (64, 32)), "layer {l}");
            let Some(Op::IdxMean { heads: 2, dim: 64, block: 1, keys, pools, .. }) = ops.iter().find(|o| matches!(o, Op::IdxMean { .. })) else {
                panic!("layer {l}: no index operation of pools of one token")
            };
            assert_eq!((*keys, *pools), (ring + 1, ring + 2), "layer {l}");
            let Some(Op::IdxPick(x)) = ops.iter().find(|o| matches!(o, Op::IdxPick(_))) else { panic!("layer {l}: no pick") };
            let want = IdxPick {
                heads: 2,
                ratio: 8,
                top_k: 3,
                expand: true,
                tail: false,
                wscale: 1.0,
                score: super::super::IdxScore::F32 { dim: 64, scale: 1.0 },
                keys: IdxKeys::BlockMax { ring: ring + 2, local: 1 },
                weighted: false,
                cand: None,
                own: false,
            };
            assert_eq!(*x, want, "layer {l}");
            // (the index product: the queries' rows, then the key's; its matrix after the attention's two and before the MLP's)
            let index = ops.iter().filter_map(|o| if let Op::Linear { w, y: Slot::Qr, .. } = o { Some(*w) } else { None }).next().unwrap();
            assert_eq!((d.mats[index].rows, d.mats[index].cols, d.mats[index].members.len()), (192, 256, 2), "layer {l}");
            assert!(d.mats[index].members[0].ends_with("index_q_proj.weight") && d.mats[index].members[1].ends_with("index_k_proj.weight"));
        }
        // (the layer that is not sparse: the plain attention, on the tensor cores and the library's decode)
        let Some(Op::Attn(plain)) = d.layers[2].iter().find(|o| matches!(o, Op::Attn(_))) else { panic!("no attention") };
        assert_eq!((plain.kept, plain.ring, plain.warp_only()), (None, 6, false));
        // (the dense MLP: the gpt-oss SwiGLU between its two products)
        let act = d.layers[0].iter().find_map(|o| if let Op::GatedAct { inter, act } = o { Some((*inter, *act)) } else { None });
        assert_eq!(act, Some((512, Act::SwiGluOai { alpha: 1.702, limit: Some(7.0) })));
        // (the experts: sigmoid scores with a choice bias, the best one divided by itself, times 2, a shared expert of their activation)
        for (_, moe, _) in super::super::experts::of_layers(&kinds, (0, 4), 2) {
            let (c, own) = super::super::experts::cfg_shared(moe, 256, 128).unwrap();
            assert_eq!((c.act, own, c.router.scale, c.router.top_k, c.router.renorm), (Act::SwiGluOai { alpha: 1.702, limit: Some(7.0) }, None, 2.0, 1, true));
            assert!(moe.shared.is_some() && moe.router.bias);
        }
    }

    /// MiniMax as released lowers whole from its recorded header's config (its stored formats named by the description and handed to the loader with it):
    /// 60 layers, each sparse by the block-max indexer (64 query heads over 4 of 128, 16 a key-value head: the most the warp kernels take; 4 index heads of
    /// 128 and a key a token, blocks of 128 positions of which 16 are kept), three rings a layer; the first three layers' feed-forward a dense MLP of 12,288
    /// with the gpt-oss SwiGLU's operation, the other 57 blocks of 128 experts. The masks' room is made for every layer's shape, which is one here. Its
    /// release's fp32 routers the block of experts reads rounded to bf16 (`experts::router_bf16`): the family is one of described layers'
    /// (`support::Family::Layers`).
    #[test]
    fn minimax_as_released_lowers_whole() {
        let (text, _) = header("MiniMax-M3.1-Flash.json");
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = dense(&kinds, vec![2], 1 << 20).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.layers.len(), d.rings.len(), d.states.len(), d.hidden), (60, 180, 0, 6144));
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Qo), d.width(Slot::Att), d.width(Slot::Qr), d.width(Slot::Iq)), (9216, 8192, 8192, 640, 512));
        assert_eq!((d.width(Slot::Gu), d.width(Slot::M)), (2 * 12288, 12288));
        for (l, ops) in d.layers.iter().enumerate() {
            let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
            assert_eq!((a.kept, a.nq, a.nk, a.d, a.dv, a.ring, a.window), (Some(128), 64, 4, 128, 128, 3 * l, 0), "layer {l}");
            assert!(a.nq / a.nk <= super::super::attn::MAX_G && a.warp_only(), "layer {l}");
            let pick = ops.iter().find_map(|o| if let Op::IdxPick(x) = o { Some(x) } else { None }).unwrap();
            assert_eq!(
                (pick.heads, pick.ratio, pick.top_k, pick.keys),
                (4, 128, 16, super::super::IdxKeys::BlockMax { ring: 3 * l + 2, local: 1 }),
                "layer {l}"
            );
            assert!(ops.iter().any(|o| matches!(o, Op::IdxMean { heads: 4, dim: 128, block: 1, .. })), "layer {l}");
            assert_eq!(ops.iter().any(|o| matches!(o, Op::GatedAct { inter: 12288, .. })), l < 3, "layer {l}");
            assert_eq!(ops.iter().any(|o| matches!(o, Op::Moe(_))), l >= 3, "layer {l}");
        }
        assert_eq!(d.rings.iter().map(|r| r.token_bytes()).sum::<usize>(), 60 * (2 * 4 * 128 * 2 + 2 * 128 * 2));
        // (the stored formats ride with the lowering: every FP8 product's scales, every expert's codes' scales and the scales' own)
        assert!(d.stored.scales.len() > 60 * 6 && d.stored.scales.keys().any(|k| k.ends_with(".weight_packed")));
        assert_eq!(super::super::experts::of_layers(&kinds, (0, 60), 2).count(), 57);
        // (a family of the described layers, by its wrapper's model type)
        assert_eq!(crate::runtime::config::ModelConfig::parse(&text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// A small config of MiMo's layout: three layers 256 wide, each a dense MLP; the first over the whole context (8 query heads over 2), the others sliding over
    /// 8 positions and the query's own (8 over 4, a sink a head); queries and keys of 192 with their first 64 channels turned, values of 128 times 0.707; the
    /// three products one matrix in 2 shards, or with `keys` over it.
    fn mimo_config(keys: serde_json::Value) -> Described {
        let mut c = serde_json::json!({
            "architectures": ["MiMoV2ForCausalLM"], "model_type": "mimo_v2", "hidden_size": 256, "num_hidden_layers": 3, "vocab_size": 1024,
            "layernorm_epsilon": 1e-6, "hidden_act": "silu", "max_position_embeddings": 4096, "attention_projection_layout": "fused_qkv",
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 192, "v_head_dim": 128, "rope_theta": 10000000.0,
            "swa_num_attention_heads": 8, "swa_num_key_value_heads": 4, "swa_head_dim": 192, "swa_v_head_dim": 128, "swa_rope_theta": 10000.0,
            "partial_rotary_factor": 0.334, "hybrid_layer_pattern": [0, 1, 1], "sliding_window_size": 8, "add_swa_attention_sink_bias": true,
            "attention_value_scale": 0.707, "moe_layer_freq": [0, 0, 0], "intermediate_size": 512, "scoring_func": "sigmoid", "topk_method": "noaux_tc",
        });
        c.as_object_mut().unwrap().extend(keys.as_object().unwrap().clone());
        crate::runtime::describe::describe(&c).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// MiMo's attention on the dense lowering: the fused matrix as stored is the product's one member, and the attention reads its heads by the shards (2: on
    /// the first layer each 4 query heads, a key head and a value head; on a sliding one 4, 2 and 2); values of 128 under heads of 192, so the output is 8 x 128
    /// wide where the queries are 8 x 192 and the ring's heads 192; the values' factor; a sliding layer's window and sinks. With a matrix a product the same
    /// operation with no shards, its three matrices stacked. The fused matrix stored in FP8, whose block scales start again at every shard, lowers as the
    /// bf16 one does: the description's scales, block and shards go to the loader with it (`ModelDesc::stored`).
    #[test]
    fn a_fused_product_in_shards_and_narrower_values_lower() {
        let d = dense(&mimo_config(serde_json::json!({})), vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let attn = |d: &ModelDesc, l: usize| d.layers[l].iter().find_map(|o| if let Op::Attn(a) = o { Some(a.clone()) } else { None }).unwrap();
        let (full, swa) = (attn(&d, 0), attn(&d, 1));
        assert_eq!((full.d, full.dv, full.nq, full.nk, full.v_scale, full.window, full.sinks), (192, 128, 8, 2, 0.707, 0, None));
        assert_eq!((full.shards, full.stride, full.k_off, full.v_off), (2, 10 * 192 + 2 * 128, 4 * 192, Some(5 * 192)));
        assert_eq!((swa.shards, swa.stride, swa.k_off, swa.v_off, swa.nk, swa.window), (2, 12 * 192 + 4 * 128, 4 * 192, Some(6 * 192), 4, 9));
        assert!(swa.sinks.is_some() && full.warp_only() && !full.lib_decode());
        assert_eq!((full.rope.map(|r| (r.span, r.pairs)), d.ropes.len()), (Some((64, 32)), 2));
        let qkv = &d.mats[d.layers[0].iter().find_map(|o| if let Op::Linear { w, y: Slot::Proj, .. } = o { Some(*w) } else { None }).unwrap()];
        assert_eq!((qkv.members.clone(), qkv.rows, qkv.cols), (vec!["model.layers.0.self_attn.qkv_proj.weight".to_string()], 2176, 256));
        assert_eq!((d.width(Slot::Proj), d.width(Slot::Qo), d.width(Slot::Att)), (12 * 192 + 4 * 128, 8 * 192, 8 * 128));
        assert_eq!(d.rings.iter().map(|r| (r.d, r.nk, r.window)).collect::<Vec<_>>(), vec![(192, 2, 0), (192, 4, 9), (192, 4, 9)]);
        // (a matrix a product: q, k and v stacked, no shards)
        let split = dense(&mimo_config(serde_json::json!({"attention_projection_layout": "split"})), vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let s = attn(&split, 1);
        assert_eq!((s.shards, s.stride, s.k_off, s.v_off, s.dv), (1, 12 * 192 + 4 * 128, 8 * 192, Some(12 * 192), 128));
        assert_eq!(split.mats[0].members.len(), 3);
        // (FP8 as released)
        let quant = serde_json::json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "store_dtype": "mxfp4", "mxfp4_block_size": 32,
            "activation_scheme": "dynamic", "ignored_layers": ["model.layers.0.self_attn.o_proj"]});
        let q = dense(&mimo_config(serde_json::json!({"quantization_config": quant})), vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(
            (format!("{:?}", q.layers), format!("{:?}", q.mats)),
            (format!("{:?}", d.layers), format!("{:?}", d.mats)),
            "the operations of the bf16 model"
        );
        let fused = "model.layers.0.self_attn.qkv_proj.weight";
        assert_eq!(
            (q.stored.shards.get(fused), q.stored.block, q.stored.scales.get(fused).map(String::as_str)),
            (Some(&2), Some(128), Some("model.layers.0.self_attn.qkv_proj.weight_scale_inv"))
        );
        assert!(d.stored.scales.is_empty() && d.stored.shards.len() == 3, "{:?}", d.stored);
    }

    /// Where the preparation's kernel finds each head of a fused matrix is where the description cuts it: for every attention layer of MiMo's released config
    /// (its recorded header's, the stored formats left out: 64 query heads over 4 key heads on the whole-context layers and over 8 on the sliding ones, 4
    /// shards) and of the small model's, head j of q, of k and of v, as the kernel's arithmetic places it (`AttnOp::head_at`), starts at the row the
    /// description's cuts give the role's j-th head.
    #[test]
    fn the_kernels_place_of_a_head_is_the_descriptions_cut() {
        let (text, _) = header("MiMo-V2.6-Flash-RL.json");
        let mut released: serde_json::Value = serde_json::from_str(&text).unwrap();
        released.as_object_mut().unwrap().remove("quantization_config");
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/mimo_tiny_manifest.json")).unwrap()).unwrap();
        let small: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        for (cfg, layers, shards) in [(released, 48, 4), (small, 4, 2)] {
            let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
            let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
            assert_eq!(d.layers.len(), layers);
            for (l, ops) in d.layers.iter().enumerate() {
                let a = ops.iter().find_map(|o| if let Op::Attn(a) = o { Some(a) } else { None }).unwrap();
                assert_eq!(a.shards, shards, "layer {l}");
                // (the stored row of the role's row r: the cuts in order)
                let stored = |r: &str, row: usize| -> usize {
                    let Some(Source::RowsOf(_, cuts)) = role(&kinds.blocks[2 * l], r) else { panic!("layer {l}: {r} is not cut from rows") };
                    let mut left = row;
                    for &(from, to) in cuts {
                        if left < to - from {
                            return from + left;
                        }
                        left -= to - from;
                    }
                    panic!("layer {l}: {r} has no row {row}")
                };
                for h in 0..a.nq {
                    assert_eq!(a.head_at(h, a.nq, 0, a.q_step), stored("q", h * a.d), "layer {l}: query head {h}");
                }
                for j in 0..a.nk {
                    assert_eq!(a.head_at(j, a.nk, a.k_off, a.d), stored("k", j * a.d), "layer {l}: key head {j}");
                    assert_eq!(a.head_at(j, a.nk, a.v_off.unwrap(), a.dv), stored("v", j * a.dv), "layer {l}: value head {j}");
                    // (a head's rows are one run of its cut: the kernel reads them in a row)
                    assert_eq!(stored("k", (j + 1) * a.d - 1), stored("k", j * a.d) + a.d - 1, "layer {l}: key head {j}");
                    assert_eq!(stored("v", (j + 1) * a.dv - 1), stored("v", j * a.dv) + a.dv - 1, "layer {l}: value head {j}");
                }
            }
        }
    }

    /// MiMo's experts on the dense lowering: a layer's feed-forward the Moe kind's block where the config says experts, whose shape and arithmetic the block's
    /// loader takes from the kind (sigmoid scores, a choice bias, the best 2 of 8 renormalised, no shared expert, SwiGLU experts; no group of choices); the
    /// first layer keeps its dense MLP. As released the experts are packed 4-bit codes: the lowering is the bf16 model's, and each expert's matrix goes to the
    /// loader with the scales the description names for it.
    #[test]
    fn sigmoid_routed_experts_with_a_choice_bias_lower() {
        use crate::moe::{Act, Scoring};
        let sparse = serde_json::json!({"moe_layer_freq": [0, 1, 1], "moe_intermediate_size": 128, "n_routed_experts": 8, "num_experts_per_tok": 2,
            "norm_topk_prob": true, "n_group": 1, "topk_group": 1, "attention_projection_layout": "split"});
        let kinds = mimo_config(sparse.clone());
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let moe: Vec<usize> = d.layers.iter().map(|ops| ops.iter().filter(|o| matches!(o, Op::Moe(_))).count()).collect();
        assert_eq!(moe, [0, 1, 1]);
        assert!(d.layers[0].iter().any(|o| matches!(o, Op::GateUpSilu { .. })) && !d.layers[1].iter().any(|o| matches!(o, Op::GateUpSilu { .. })));
        let blocks: Vec<_> = super::super::experts::of_layers(&kinds, (0, 3), 2).collect();
        assert_eq!(blocks.iter().map(|(ix, _, _)| (ix.layer, ix.moe)).collect::<Vec<_>>(), vec![(1, 0), (2, 1)]);
        let (_, m, roles) = &blocks[0];
        let c = super::super::experts::cfg(m, 256, 128).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(
            (c.experts, c.router.scoring, c.router.top_k, c.router.renorm, c.router.scale, c.router.bf16_logits),
            (8, Scoring::Sigmoid, 2, true, 1.0, false)
        );
        assert!(matches!(c.act, Act::SwiGlu { limit: None }) && m.router.bias && m.shared.is_none());
        assert!(matches!(role(roles, "choice_bias"), Some(Source::Tensor(n)) if n == "model.layers.1.mlp.gate.e_score_correction_bias"));
        assert!(matches!(role(roles, "experts_gate_up"), Some(Source::Experts(e)) if e.len() == 8 && e[0].len() == 2));
        let mut quant = sparse;
        quant["quantization_config"] = serde_json::json!({"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128], "store_dtype": "mxfp4",
            "mxfp4_block_size": 32, "activation_scheme": "dynamic", "ignored_layers": ["model.layers.0.self_attn.o_proj"]});
        let q = dense(&mimo_config(quant), vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{:?}", q.layers), format!("{:?}", d.layers), "the operations of the bf16 model");
        let gate = "model.layers.1.mlp.experts.0.gate_proj.weight";
        assert_eq!(q.stored.scales.get(gate).map(String::as_str), Some("model.layers.1.mlp.experts.0.gate_proj.weight_scale"));
    }

    /// A plain dense decoder's config (the model type the description builder reads it by, the attention's settings) of three layers of hidden 256, 4 query heads over 2
    /// of 64, an MLP of 512, a vocabulary of 1,024: test shapes, no release's.
    fn dense_config(model_type: &str, extra: serde_json::Value) -> serde_json::Value {
        let mut c = serde_json::json!({"architectures": ["X"], "model_type": model_type, "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 3,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": 1024, "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
            "max_position_embeddings": 4096, "hidden_act": "silu", "tie_word_embeddings": false});
        c.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        c
    }

    /// The dense lowering's MLP of two products and no gate, relu(x)^2 between them: the up product into Gu, `Op::GatedAct` of `moe::Act::Relu2` (the
    /// experts' kernel's mode, which reads its `inter` columns of Gu alone) into M, the down product; Gu is the up's width, not twice it. A text model's
    /// M-RoPE (sections 12, 10 and 10 of a head of 64) lowers as the plain rotary over the head, its table the same as with no sections, beside the
    /// Qwen-VL tower too; beside a tower of stages whose rows take their places in the sequence it is refused by name (`MROPE_IMAGES_NOT_RUN`), and an
    /// MLP of no gate and another activation is refused by name too. Every model's own gated
    /// MLP keeps its operations and its widths.
    #[test]
    fn an_mlp_of_relu_squared_with_no_gate_and_a_text_s_mrope_lower() {
        use crate::runtime::kinds::{Act, Body, Ffn, Mixer, Mlp};
        let plain = crate::runtime::describe::describe(&dense_config("qwen3", serde_json::json!({}))).unwrap();
        let mut d = plain.clone();
        for b in 0..d.desc.blocks.len() {
            match &mut d.desc.blocks[b].body {
                Body::Mixer(Mixer::Attention(a)) => a.rope.as_mut().unwrap().mrope = Some([12, 10, 10]),
                Body::Ffn(Ffn::Mlp(m)) => {
                    *m = Mlp { act: Act::Relu2, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None }
                }
                _ => {}
            }
            d.blocks[b].retain(|(r, _)| r != "gate");
        }
        let (low, before) = (dense(&d, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg)), dense(&plain, vec![2], 4096).unwrap());
        assert_eq!((low.width(Slot::Gu), low.width(Slot::M), before.width(Slot::Gu), before.width(Slot::M)), (512, 512, 1024, 512));
        assert_eq!(format!("{:?}", low.ropes), format!("{:?}", before.ropes));
        for (l, ops) in low.layers.iter().enumerate() {
            assert!(ops.iter().any(|o| matches!(o, Op::GatedAct { inter: 512, act: crate::moe::Act::Relu2 })), "layer {l}");
            let up = ops.iter().find_map(|o| if let Op::Linear { w, y: Slot::Gu, name, .. } = o { Some((&low.mats[*w], *name)) } else { None }).unwrap();
            assert_eq!((up.0.members.len(), up.0.rows, up.1), (1, 512, "MLP: up product"), "layer {l}");
        }
        assert!(before.layers.iter().all(|ops| ops.iter().any(|o| matches!(o, Op::GateUpSilu { inter: 512, .. }))));
        // (beside a vision tower the text's M-RoPE is refused, by name; an MLP of no gate and another activation too)
        let mut seen = d.clone();
        seen.desc.vision = Some(crate::runtime::kinds::VisionDesc {
            blocks: 1,
            hidden: 64,
            heads: 2,
            inter: 128,
            act: Act::GeluTanh,
            channels: 3,
            patch: 16,
            frames: 1,
            merge: 2,
            out: 256,
            table: 256,
            theta: 1e4,
            eps: 1e-6,
            image_token: 19,
            deep: Vec::new(),
            place: crate::runtime::kinds::QWEN_IMAGE_PLACE,
            mid: 256,
            centred: false,
        });
        // (beside the Qwen-VL tower the same table: an image's tokens turn on it by their three positions, `Dyn::rope3`)
        let low_seen = dense(&seen, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(format!("{:?}", low_seen.ropes), format!("{:?}", before.ropes));
        // (beside a tower of stages whose rows take their places in the sequence it is refused, by name)
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let lfm: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/lfm3_vl_tiny_manifest.json")).unwrap()).unwrap();
        let lfm = crate::runtime::describe::describe(&serde_json::from_str(lfm["config"].as_str().unwrap()).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(lfm.tower.as_ref().map(|t| t.splice.positions), Some(crate::runtime::kinds::ImagePositions::Sequence));
        let mut staged = d.clone();
        staged.tower = lfm.tower.clone();
        let e = dense(&staged, vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("layer 0's rotary is M-RoPE of sections Some([12, 10, 10]) beside a vision tower") && e.contains(MROPE_IMAGES_NOT_RUN), "{e}");
        d.desc.blocks[1].body =
            Body::Ffn(Ffn::Mlp(Mlp { act: Act::Silu, gated: false, bias: false, clamp: None, scales: None, norm: None, out_scale: false, conv: None }));
        let e = dense(&d, vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("layer 0's second block is") && e.contains("one of relu(x)^2 with no gate"), "{e}");
    }

    /// Domyn Edge's small model (the logits checks' random one) lowers by the plain dense lowering: every layer the sandwich residual (`Op::AddNorm` after the
    /// attention and after the MLP, no `Op::NormAdd`; the last one's next norm the final norm, which the head then reads from H: no final norm of its own on the
    /// last rows); each layer's ring and attention at its own head width, with a rotary on the windowed layers alone; the queries' norm a weight of ones, one
    /// small tensor a head width (`SmallForm::Ones`), the keys' the checkpoint's; a matrix for each tensor of the checkpoint, at its shape. (The planner does
    /// not size a model whose layers differ in head width yet, so `fit`, `run` and `serve` do not take the family: `support::family` still refuses it.)
    #[test]
    fn domyn_edge_lowers_as_the_sandwich_dense_kind() {
        use super::super::attn::QkNorm;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/domynedge_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let cfg: serde_json::Value = serde_json::from_str(text).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.layers.len(), d.final_norm.is_none(), d.rings.len(), d.ropes.len()), (4, true, 4, 1));
        assert_eq!(d.forms, vec![(d.forms[0].0, super::super::SmallForm::Ones(256)), (d.forms[1].0, super::super::SmallForm::Ones(64))]);
        for (l, ops) in d.layers.iter().enumerate() {
            let whole = l == 0 || l == 3;
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::AddNorm { scalar: None, .. })).count(), 2, "layer {l}");
            assert!(!ops.iter().any(|o| matches!(o, Op::NormAdd { .. })), "layer {l}");
            let Some(Op::Attn(a)) = ops.iter().find(|o| matches!(o, Op::Attn(_))) else { panic!("layer {l}: no attention") };
            assert_eq!((a.d, a.nq, a.nk, a.rope.is_some()), (if whole { 256 } else { 64 }, 8, 4, !whole), "layer {l}");
            let QkNorm::Weight { q, k } = a.norm else { panic!("layer {l}: {:?}", a.norm) };
            assert!(d.small[q].is_empty() && d.small[k].ends_with(&format!("layers.{l}.attention.k_norm.weight")), "layer {l}");
            assert_eq!(d.forms.iter().find(|f| f.0 == q).map(|f| f.1), Some(super::super::SmallForm::Ones(a.d)), "layer {l}");
        }
        // (the last add's next norm is the final norm)
        let Some(Op::AddNorm { next, .. }) = d.layers[3].last() else { panic!() };
        assert!(d.small[*next].ends_with("model.norm.weight"));
        assert_eq!(d.widths[Slot::Proj as usize], 8 * 256 + 2 * 4 * 256);
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
        // (a model with a norm after some blocks and not others is refused, named)
        let mut odd = kinds.clone();
        odd.desc.blocks[3].norm_out = None;
        let e = dense(&odd, vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("layer 1") && e.contains("norm after it"), "{e}");
    }

    /// Muse Glimmer's small model (the logits checks' random one) lowers by the plain dense lowering with norms of their own: the embedding's rows normed in
    /// place with no weight (the first operation, a weight of ones the hidden width), the first layer's own first operation its first norm; each block's output
    /// normed in place at the norms' after a block eps (1e-8) times (1 + w), then added by the pre-norm residual's (1 + w) norm (`Op::NormAdd`), no
    /// `Op::AddNorm`; the final norm times its plain weight on the last rows, after the last block's output; the attention's gate stacked after q, k and v, and
    /// its queries and keys normed with no weight; a rotary on the windowed layers alone; the logits times 0.707, capped at 2. Every tensor of the text
    /// model is named (its vision tower's are the tower's).
    #[test]
    fn muse_glimmer_lowers_with_its_norms_of_their_own() {
        use super::super::attn::QkNorm;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/glimmer_tiny_manifest.json")).unwrap()).unwrap();
        let text = manifest["config"].as_str().unwrap();
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(text).unwrap()).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        for t in manifest["tensors"].as_array().unwrap() {
            let shape: Vec<usize> = t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            assert_eq!(kinds.shapes.get(t[0].as_str().unwrap()), Some(&shape), "{}", t[0]);
        }
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let named: std::collections::BTreeSet<String> =
            d.mats.iter().flat_map(|it| it.members.iter()).chain(&d.small).filter(|n| !n.is_empty()).cloned().collect();
        // (the small model's vision tower, its adapter and its projection are the tower's (src/tower.rs), not the text model's lowering)
        let tower = |n: &String| ["model.vision_tower.", "model.vision_adapter.", "model.vision_projection."].iter().any(|p| n.starts_with(p));
        assert_eq!(named, have.iter().filter(|n| !tower(n)).cloned().collect());
        assert!(kinds.tower.is_some() && have.iter().filter(|n| tower(n)).count() == 57);
        let Op::RmsNorm { x: Slot::X, w, y: Slot::X, weight: NormW::Plain, eps } = d.first else { panic!("{:?}", d.first) };
        assert_eq!((d.forms.iter().find(|f| f.0 == w).map(|f| f.1), eps), (Some(super::super::SmallForm::Ones(512)), 1e-5));
        assert!(matches!(d.layers[0][0], Op::RmsNorm { x: Slot::X, y: Slot::H, weight: NormW::PlusOne, .. }), "{:?}", d.layers[0][0]);
        for (l, ops) in d.layers.iter().enumerate() {
            assert!(!ops.iter().any(|o| matches!(o, Op::AddNorm { .. })), "layer {l}");
            let posts: Vec<(Slot, f32)> = ops
                .iter()
                .filter_map(|o| match o {
                    Op::RmsNorm { x, y, weight: NormW::PlusOne, eps, .. } if x == y => Some((*x, *eps)),
                    _ => None,
                })
                .collect();
            assert_eq!(posts, [(Slot::O, 1e-8), (Slot::D, 1e-8)], "layer {l}");
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::NormAdd { plus1: true, .. })).count(), if l == 0 { 1 } else { 2 }, "layer {l}");
            let Some(Op::Attn(a)) = ops.iter().find(|o| matches!(o, Op::Attn(_))) else { panic!("layer {l}: no attention") };
            assert_eq!(
                (a.norm, a.rope.is_some(), a.window, a.gate.map(|g| (g.off, g.step, g.head))),
                (QkNorm::Plain, l < 3, if l < 3 { 8 } else { 0 }, Some((1024, 128, false))),
                "layer {l}"
            );
            assert!((a.scale - 3.87 / 128f32.sqrt()).abs() < 1e-6 && a.q_scale == 1.0, "layer {l}: {} {}", a.scale, a.q_scale);
        }
        assert_eq!(d.mats[0].members.iter().map(|m| m.rsplit('.').nth(1).unwrap()).collect::<Vec<_>>(), ["q_proj", "k_proj", "v_proj", "gate_proj"]);
        assert_eq!((d.mats[0].rows, d.widths[Slot::Proj as usize]), (4 * 128 + 2 * 2 * 128 + 4 * 128, 1536));
        let (fw, slot, plus1) = d.final_norm.unwrap();
        assert!(d.small[fw].ends_with("language_model.norm.weight") && slot == Slot::D && !plus1);
        assert_eq!((d.logit_mult, d.softcap, d.lm == d.embed), (0.70710677, 2.0, false));
        assert_eq!(crate::runtime::config::ModelConfig::parse(text).unwrap().family(), Some(crate::support::Family::Layers));
    }

    /// Granite Swash's small dense model (the logits checks' random one) lowers by the plain dense lowering: the embedding's rows times 12 with the first norm
    /// (`Op::EmbedNorm`); each block's output added times 0.28 by the gated residual of two constant factors, 1 and the scale, fp32 a column
    /// (`Op::GatedResidual`, `SmallForm::Const`); every attention with its sinks (the layer's small tensor) and the scores' factor 1/128; a window on the layers
    /// the config names; the final norm after the last block, into H; the logits times a tenth.
    #[test]
    fn granite_swash_lowers_with_its_scales_and_sinks() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/granite_swa_tiny_manifest.json")).unwrap()).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(matches!(d.first, Op::EmbedNorm { scale, .. } if scale == 12.0), "{:?}", d.first);
        assert_eq!((d.final_norm.is_none(), d.logit_mult, d.softcap, d.layers.len()), (true, 0.1, 0.0, 4));
        use super::super::SmallForm::Const;
        let [(alpha, Const(one, n1)), (beta, Const(scale, n2))] = d.forms[..] else { panic!("{:?}", d.forms) };
        assert_eq!((one, n1, scale, n2), (1.0, 512, 0.28, 512));
        for (l, ops) in d.layers.iter().enumerate() {
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::GatedResidual { alpha: a, beta: b } if (*a, *b) == (alpha, beta))).count(), 2, "layer {l}");
            assert!(!ops.iter().any(|o| matches!(o, Op::NormAdd { .. } | Op::AddNorm { .. })), "layer {l}");
            let Some(Op::Attn(a)) = ops.iter().find(|o| matches!(o, Op::Attn(_))) else { panic!("layer {l}: no attention") };
            let sinks = a.sinks.unwrap_or_else(|| panic!("layer {l}: no sinks"));
            assert!(d.small[sinks].ends_with(&format!("layers.{l}.self_attn.sinks")), "layer {l}: {}", d.small[sinks]);
            assert_eq!((a.d, a.scale, a.window, a.lib_decode()), (128, 0.0078125, if l == 1 || l == 2 { 8 } else { 0 }, false), "layer {l}");
            // (the MLP's down product lands in O, which the gated residual reads)
            assert!(ops.iter().any(|o| matches!(o, Op::Linear { y: Slot::O, name: "MLP: down product", .. })), "layer {l}");
        }
        assert!(matches!(d.layers[3].last(), Some(Op::RmsNorm { x: Slot::X, y: Slot::H, w, .. }) if d.small[*w].ends_with("model.norm.weight")));
        // (a model whose blocks differ in their residual is refused, named)
        let mut odd = kinds.clone();
        odd.desc.blocks[2].residual = crate::runtime::kinds::Residual::Add;
        assert!(dense(&odd, vec![2], 4096).unwrap_err().msg.contains("layer 1"));
    }

    /// Granite Swash's small model with experts (the logits checks' random one) lowers by the plain dense lowering as the dense one does, every layer's
    /// feed-forward `Op::Moe` of H into O, which the scaled residual reads, the model's k-th block of experts its k-th, and no MLP matrices: its experts and
    /// its shared MLP are the block's (`experts::block`, the shared MLP's gate and up the one matrix they are cut from).
    #[test]
    fn granite_swash_with_experts_lowers_its_blocks_of_experts() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/granite_moe_tiny_manifest.json")).unwrap()).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        assert!(matches!(d.first, Op::EmbedNorm { scale, .. } if scale == 12.0), "{:?}", d.first);
        assert_eq!((d.logit_mult, d.layers.len()), (0.2, 4));
        for (l, ops) in d.layers.iter().enumerate() {
            let moe: Vec<_> = ops.iter().filter_map(|o| if let Op::Moe(m) = o { Some(m) } else { None }).collect();
            assert!(moe.len() == 1 && moe[0].y == Slot::O && moe[0].block == l, "layer {l}: {ops:?}");
            assert_eq!(ops.iter().filter(|o| matches!(o, Op::GatedResidual { .. })).count(), 2, "layer {l}");
        }
        assert!(d.mats.iter().all(|m| !m.members.iter().any(|n| n.contains("shared_mlp") || n.contains("block_sparse_moe"))), "{:?}", d.mats);
    }

    /// Mellum 2's small model (the logits checks' random one) lowers by the plain dense lowering: a layer whose feed-forward is a mixture of experts runs
    /// `Op::Moe` of H into D in the MLP's place, the model's k-th such layer block k, and names no MLP matrices (the one dense layer keeps its two); the
    /// full-attention layers' yarn rotary is a table of its own, its frequencies and factor the reference's, beside the windowed layers' plain one; a head of
    /// its own. A rotary that changes with the sequence's length is still refused, named.
    #[test]
    fn mellum_lowers_with_its_experts_and_a_scaled_rotary() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/mellum_tiny_manifest.json")).unwrap()).unwrap();
        let cfg: serde_json::Value = serde_json::from_str(manifest["config"].as_str().unwrap()).unwrap();
        let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let have: std::collections::BTreeSet<String> = manifest["tensors"].as_array().unwrap().iter().map(|t| t[0].as_str().unwrap().to_string()).collect();
        kinds.check(&have, true).unwrap_or_else(|e| panic!("{}", e.msg));
        let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let blocks: Vec<Option<usize>> = d.layers.iter().map(|ops| ops.iter().find_map(|o| if let Op::Moe(m) = o { Some(m.block) } else { None })).collect();
        assert_eq!(blocks, [Some(0), Some(1), None, Some(2)]);
        for (l, ops) in d.layers.iter().enumerate() {
            let mlp = ops.iter().any(|o| matches!(o, Op::GateUpSilu { .. }));
            assert_eq!(mlp, l == 2, "layer {l}");
            assert!(ops.iter().all(|o| !matches!(o, Op::Moe(m) if m.y != Slot::D || m.x != Slot::H)), "layer {l}");
        }
        // (q, k, v and o a layer, the dense layer's two more, the embedding and the head)
        assert_eq!((d.mats.len(), d.lm, d.embed), (4 * 2 + 2 + 2, 4 * 2 + 2 + 1, 4 * 2 + 2));
        assert_eq!(d.ropes.len(), 2);
        let (plain, yarn) = (&d.ropes[0], &d.ropes[1]);
        assert!(plain.scaled.is_none() && plain.theta == 500000.0);
        let (inv, af) = yarn.scaled.as_ref().expect("the full layers' yarn table");
        assert_eq!((inv.len(), *af), (64, 1.277_258_9));
        assert!(inv[0] == 1.0 && inv[63] < 1.0 / 500000f32.powf(126.0 / 128.0), "yarn leaves the fastest pair and slows the slowest: {} {}", inv[0], inv[63]);
        let table = |l: usize| d.layers[l].iter().find_map(|o| if let Op::Attn(a) = o { a.rope.map(|r| r.table) } else { None });
        assert_eq!([table(0), table(1), table(2), table(3)], [Some(0), Some(1), Some(0), Some(1)]);
        let mut ntk = kinds.clone();
        for b in ntk.desc.blocks.iter_mut() {
            if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                a.rope.as_mut().unwrap().scaling = crate::runtime::kinds::RopeScaling::DynamicNtk { factor: 2.0, max_positions: 4096 };
            }
        }
        assert!(dense(&ntk, vec![2], 4096).unwrap_err().msg.contains("scaled the same at every length"));
    }

    /// Each form of the plain dense decoder the description builder reads (the random dense model of the logits checks; no q and k norms, a window on every
    /// layer; q and k norms with a tied head; neither) lowers to these operations, written out here by hand: the input norm (then its add of the residual),
    /// the q, k and v product, the attention kind, o, the norm with the residual, gate and up with SiLU, down, the final norm on the last rows; its matrices
    /// the checkpoint's tensors stacked in that order and sized by the description's shapes, which are the checkpoint's; its widths, heads, rotary and norms
    /// the config's as the planner's sizes read it (`weights::Config`). Biases in the attention are refused, named; a rope scaled the same at every length
    /// (Llama 3's) is a table of its own.
    #[test]
    fn dense_lowered_from_each_form_of_its_config() {
        use super::super::attn::{QkNorm, RopeAt};
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join("tests/fixtures/dense_tiny_manifest.json")).unwrap()).unwrap();
        let tiny_text = manifest["config"].as_str().unwrap().to_string();
        let tiny_shapes: std::collections::HashMap<String, Vec<usize>> = manifest["tensors"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t[0].as_str().unwrap().to_string(), t[2].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect()))
            .collect();
        let cases = [
            ("the random dense model of the logits checks", serde_json::from_str(&tiny_text).unwrap()),
            ("no q and k norms, a window on every layer", dense_config("mistral", serde_json::json!({"sliding_window": 128}))),
            ("q and k norms, a tied head", dense_config("qwen3", serde_json::json!({"tie_word_embeddings": true, "rms_norm_eps": 1e-6}))),
            ("no q and k norms, no window", dense_config("llama", serde_json::json!({}))),
        ];
        for (what, cfg) in cases {
            let kinds = crate::runtime::describe::describe(&cfg).unwrap_or_else(|e| panic!("{what}: {}", e.msg));
            assert_eq!(kinds.shapes.keys().cloned().collect::<std::collections::BTreeSet<_>>(), kinds.names(), "{what}: a shape for every tensor");
            let d = dense(&kinds, vec![2], 4096).unwrap_or_else(|e| panic!("{what}: {}", e.msg));
            let n = |k: &str| cfg[k].as_u64().unwrap() as usize;
            let (hid, heads, kv, hd, inter, layers) =
                (n("hidden_size"), n("num_attention_heads"), n("num_key_value_heads"), n("head_dim"), n("intermediate_size"), n("num_hidden_layers"));
            let (qk, tied, window) = (cfg["model_type"] == "qwen3", cfg["tie_word_embeddings"] == true, cfg["sliding_window"].as_u64().unwrap_or(0) as usize);
            let eps = cfg["rms_norm_eps"].as_f64().unwrap() as f32;
            assert_eq!((d.family, d.hidden, d.vocab, d.eps, d.layers.len()), (super::super::dense::FAMILY, hid, n("vocab_size"), eps, layers), "{what}");
            let theta = cfg["rope_theta"].as_f64().unwrap();
            assert_eq!(
                format!("{:?}", d.ropes),
                format!("{:?}", [Rope { theta, dim: hd, pairs: hd / 2, trig64: false, scaled: None, learned: None }]),
                "{what}"
            );
            // (the small tensors: each layer's two norms, its q and k norms where it has them; then the final norm)
            let per = if qk { 4 } else { 2 };
            assert_eq!(d.small.len(), per * layers + 1, "{what}");
            assert_eq!(d.small.last().unwrap(), "model.norm.weight");
            assert!(matches!(d.first, Op::RmsNorm { x: Slot::X, w: 0, y: Slot::H, weight: NormW::Plain, .. }), "{what}: {:?}", d.first);
            for (l, ops) in d.layers.iter().enumerate() {
                let (p, s0, w) = (format!("model.layers.{l}."), per * l, 4 * l);
                assert_eq!(d.small[s0], format!("{p}input_layernorm.weight"));
                assert_eq!(d.small[s0 + 1], format!("{p}post_attention_layernorm.weight"));
                let ops: Vec<&Op> = ops.iter().collect();
                let ops = if l > 0 {
                    assert!(matches!(ops[0], Op::NormAdd { y: Slot::D, w, plus1: false } if *w == s0), "{what}: layer {l}: {:?}", ops[0]);
                    &ops[1..]
                } else {
                    &ops[..]
                };
                assert_eq!(ops.len(), 6, "{what}: layer {l}");
                assert!(matches!(ops[0], Op::Linear { w: x, x: Slot::H, y: Slot::Proj, .. } if *x == w));
                assert!(matches!(ops[2], Op::Linear { w: x, x: Slot::Att, y: Slot::O, .. } if *x == w + 1));
                assert!(matches!(ops[3], Op::NormAdd { y: Slot::O, w: x, plus1: false } if *x == s0 + 1));
                assert!(matches!(ops[4], Op::GateUpSilu { w: x, inter: i } if *x == w + 2 && *i == inter));
                assert!(matches!(ops[5], Op::Linear { w: x, x: Slot::M, y: Slot::D, .. } if *x == w + 3));
                let Op::Attn(a) = ops[1] else { panic!("{what}: layer {l}: {:?}", ops[1]) };
                let norm = if qk { QkNorm::Weight { q: s0 + 2, k: s0 + 3 } } else { QkNorm::None };
                assert_eq!(
                    (a.d, a.nq, a.nk, a.stride, a.q_step, a.k_off, a.v_off, a.norm, a.ring, a.window, a.writes),
                    (hd, heads, kv, (heads + 2 * kv) * hd, hd, heads * hd, Some((heads + kv) * hd), norm, l, window, true),
                    "{what}: layer {l}"
                );
                assert_eq!(
                    (a.rope, a.scale, a.q_scale, a.softcap, a.gate, a.round, a.sbf16),
                    (Some(RopeAt { table: 0, span: hd, pairs: hd / 2, inter: false }), (hd as f32).powf(-0.5), 1.0, 0.0, None, false, false)
                );
                assert_eq!((d.rings[l].d, d.rings[l].nk, d.rings[l].window), (hd, kv, window));
                let at = format!("{p}self_attn.");
                assert_eq!(d.mats[w].members, [format!("{at}q_proj.weight"), format!("{at}k_proj.weight"), format!("{at}v_proj.weight")]);
                assert_eq!((d.mats[w].rows, d.mats[w].cols), ((heads + 2 * kv) * hd, hid));
                assert_eq!((d.mats[w + 1].rows, d.mats[w + 1].cols), (hid, heads * hd));
                assert_eq!(d.mats[w + 2].members, [format!("{p}mlp.gate_proj.weight"), format!("{p}mlp.up_proj.weight")]);
                assert_eq!((d.mats[w + 2].rows, d.mats[w + 2].cols, d.mats[w + 3].rows, d.mats[w + 3].cols), (2 * inter, hid, hid, inter));
            }
            assert_eq!((d.embed, d.lm), (4 * layers, if tied { 4 * layers } else { 4 * layers + 1 }), "{what}");
            assert_eq!(d.mats.len(), d.lm + 1);
            assert_eq!(d.final_norm, Some((d.small.len() - 1, Slot::D, false)));
            assert!(d.decoded && !d.few_rows_as_before && d.states.is_empty());
            for (s, w) in [(Slot::Proj, (heads + 2 * kv) * hd), (Slot::Att, heads * hd), (Slot::Gu, 2 * inter), (Slot::M, inter), (Slot::Hlast, hid)] {
                assert_eq!(d.width(s), w, "{what}: {s:?}");
            }
            // (and the config as the planner's sizes read it: every form of the kind, by its model type)
            let c = crate::weights::Config::parse(&cfg.to_string(), what, None).unwrap();
            assert_eq!(
                (c.hidden, c.heads, c.kv_heads, c.head_dim, c.inter, c.layers, c.eps, c.rope_theta, c.tie),
                (hid, heads, kv, hd, inter, layers, eps, theta, tied)
            );
        }
        // (the random dense model's shapes are its checkpoint's, every one)
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(&tiny_text).unwrap()).unwrap();
        for (name, s) in &kinds.shapes {
            assert_eq!(Some(s), tiny_shapes.get(name), "{name}");
        }
        assert_eq!(kinds.shapes.len(), tiny_shapes.len());
        // (a rope scaled the same at every length is a table of its own frequencies: Llama 3's)
        let scaled = crate::runtime::reference::testing::Fixture::load("llama_model").j["config"].clone();
        // (that fixture's model is refused for its heads of 16 now, not for its rope: `mellum_lowers_with_its_experts_and_a_scaled_rotary` holds a scaled table)
        let e = dense(&crate::runtime::describe::describe(&scaled).unwrap(), vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("attention heads of 16") && !e.contains("rope"), "{e}");
        // (a kind the executor does not take: biases in the attention)
        let e = dense(&crate::runtime::describe::describe(&dense_config("qwen2", serde_json::json!({}))).unwrap(), vec![2], 4096).unwrap_err().msg;
        assert!(e.contains("a bias"), "{e}");
    }

    /// The random Gemma 4 the logits checks run (src/logits.rs, a window of 32, a global layer that shares its keys and values) lowers to the executor's own
    /// description of it as well: the path the GPU job's checks take.
    #[cfg(feature = "dev")]
    #[test]
    fn the_random_gemma4_lowers_as_its_own_description() {
        let dir = std::env::temp_dir().join(format!("glyd-lower-g4-{}", std::process::id()));
        crate::logits::gemma4_random(&dir).unwrap();
        let c = crate::gemma4::ConfigG4::load(&dir).unwrap();
        let (own, lowered) = (super::super::gemma4::describe(&c), super::super::gemma4::lowered(&dir, &c).unwrap_or_else(|e| panic!("{}", e.msg)));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(format!("{own:#?}"), format!("{lowered:#?}"));
    }

    /// The executor's Gemma 4 head is the product's output through its soft cap, unscaled: a description whose head is scaled is refused, named; one that
    /// rounds elsewhere than the release is not, the executor's logits being floats throughout.
    /// A Gemma 4 checkpoint whose head was quantized apart from the embedding says it is not tied: its head is the matrix after the embedding's, and
    /// everything else is the tied model's.
    #[cfg(feature = "dev")]
    #[test]
    fn a_gemma4_with_a_head_of_its_own_reads_it() {
        let mut c: serde_json::Value = serde_json::from_str(crate::logits::GEMMA4_RANDOM_CONFIG).unwrap();
        let low = |c: &serde_json::Value| {
            let d = crate::runtime::describe::describe(c).unwrap_or_else(|e| panic!("{}", e.msg));
            gemma4(&d, &|n: &str| d.shapes.get(n).cloned(), vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg))
        };
        let tied = low(&c);
        c["tie_word_embeddings"] = serde_json::json!(false);
        if let Some(t) = c.get_mut("text_config").and_then(|t| t.as_object_mut()) {
            t.insert("tie_word_embeddings".into(), serde_json::json!(false));
        }
        let own = low(&c);
        assert_eq!((tied.lm, own.embed, own.lm, own.mats.len()), (tied.embed, tied.embed, tied.embed + 1, tied.mats.len() + 1));
        assert_eq!((own.mats[own.lm].members[0].as_str(), own.mats[own.lm].rows, own.softcap), ("lm_head.weight", own.vocab, tied.softcap));
    }

    #[cfg(feature = "dev")]
    #[test]
    fn a_scaled_gemma4_head_is_refused_and_one_that_rounds_otherwise_is_not() {
        let mut d = crate::runtime::describe::describe(&serde_json::from_str(crate::logits::GEMMA4_RANDOM_CONFIG).unwrap()).unwrap();
        let shapes = d.shapes.clone();
        let shape = |n: &str| shapes.get(n).cloned();
        assert!(gemma4(&d, &shape, vec![1], 4096).is_ok());
        d.desc.head.rounding = crate::runtime::kinds::Rounding::F32;
        assert!(gemma4(&d, &shape, vec![1], 4096).is_ok());
        d.desc.head.scale = 0.5;
        let e = gemma4(&d, &shape, vec![1], 4096).unwrap_err().msg;
        assert!(e.contains("a head of") && e.contains("unscaled"), "{e}");
    }

    /// KV sharing lowered (the gemma4-kv case's random model): a shared layer's attention reads its store layer's ring and writes none, its product the
    /// queries alone; only the eight layers' first four make rings; the shared layers' MLPs are twice as wide. The model is its lowering (`gemma4::lowered`),
    /// and the CPU reference runs it whole (every row of its logits finite).
    #[cfg(feature = "dev")]
    #[test]
    fn a_kv_sharing_gemma4_reads_its_store_layers_rings() {
        let dir = std::env::temp_dir().join(format!("glyd-lower-g4kv-{}", std::process::id()));
        crate::logits::gemma4_kv_random(&dir).unwrap();
        let c = crate::gemma4::ConfigG4::load(&dir).unwrap();
        let d = super::super::gemma4::lowered(&dir, &c).unwrap_or_else(|e| panic!("{}", e.msg));
        let kinds = crate::runtime::describe::describe_dir(&dir).unwrap().0;
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let mut m = crate::runtime::reference::model::RefModel::load(&kinds, &|n: &str| crate::runtime::reference::model::checkpoint_tensor(&ck, n)).unwrap();
        let logits = m.forward(&[2, 48, 85, 122, 159], 0).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(logits.iter().flatten().all(|v| v.is_finite()) && logits.len() == 5);
        assert_eq!(d.rings.len(), 4);
        let attn: Vec<(bool, usize, usize)> =
            d.layers.iter().map(|ops| ops.iter().find_map(|o| if let Op::Attn(a) = o { Some((a.writes, a.ring, a.stride)) } else { None }).unwrap()).collect();
        // (layers 4-6 sliding read layer 2's ring, layer 7 global layer 3's; a shared layer's product is its 4 query heads)
        assert_eq!(attn[4..], [(false, 2, 4 * 256), (false, 2, 4 * 256), (false, 2, 4 * 256), (false, 3, 4 * 512)]);
        assert!(attn[..4].iter().all(|a| a.0));
        assert_eq!((d.mats[2].rows, d.mats[4 * 4 + 2].rows), (2 * 512, 4 * 512));
    }

    /// Per-layer inputs (E2B, E4B) on the CPU reference: a random Gemma 4 with them describes as three blocks a layer (the branch's after the MLP, the layer
    /// scalar moved onto it), its inputs are the formula by hand for a token, the whole model runs, and the executor's lowering reads the table by rows.
    #[cfg(feature = "dev")]
    #[test]
    fn gemma4_per_layer_inputs_on_the_reference() {
        use crate::runtime::kinds::{Body, Residual};
        use crate::runtime::reference::{matvec, model::RefModel, norm::norm};
        let text = r#"{"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4", "eos_token_id": [1, 106],
            "text_config": {"model_type": "gemma4_text", "hidden_size": 128, "num_hidden_layers": 3, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 256, "global_head_dim": 512, "intermediate_size": 128, "vocab_size": 512, "rms_norm_eps": 1e-6, "sliding_window": 16,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"], "hidden_size_per_layer_input": 32, "vocab_size_per_layer_input": 512,
            "final_logit_softcapping": 30.0, "max_position_embeddings": 4096, "hidden_activation": "gelu_pytorch_tanh",
            "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}, "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}}}}"#;
        let dir = std::env::temp_dir().join(format!("glyd-lower-g4ple-{}", std::process::id()));
        crate::logits::gemma4_shaped_random(&dir, text, 7).unwrap();
        let d = crate::runtime::describe::describe_dir(&dir).unwrap().0;
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let src = |n: &str| crate::runtime::reference::model::checkpoint_tensor(&ck, n);
        let mut m = RefModel::load(&d, &src).unwrap();
        assert_eq!(d.desc.blocks.len(), 9);
        for l in 0..3 {
            let (f, g) = (&d.desc.blocks[3 * l + 1], &d.desc.blocks[3 * l + 2]);
            assert!(matches!(f.residual, Residual::Add) && matches!(g.residual, Residual::AddThenScale));
            assert!(matches!(g.body, Body::PerLayer(p) if p.layer == l));
        }
        // (token 9's inputs by hand: its row of the table times sqrt(32), plus the normed context, times 2^-0.5)
        let (e, pl) = (src(&d.embed).unwrap().1, d.desc.embed.per_layer.unwrap());
        let row: Vec<f32> = e[9 * 128..][..128].iter().map(|&x| x * d.desc.embed.scale).collect();
        let get = |r: &str| {
            src(match &d.extra.iter().find(|(n, _)| n == r).unwrap().1 {
                crate::runtime::describe::Source::Tensor(n) => n,
                s => panic!("{s:?}"),
            })
            .unwrap()
            .1
        };
        let ctx: Vec<f32> = matvec(&get("ple_proj"), 128, &row).iter().map(|v| v / 128f32.sqrt()).collect();
        let (t, w) = (get("ple_embed"), get("ple_norm"));
        let mut want = Vec::new();
        for l in 0..3 {
            let c = norm(&pl.norm, &ctx[l * 32..][..32], Some(&w), None);
            want.extend((0..32).map(|i| (c[i] + t[9 * 96 + l * 32 + i] * 32f32.sqrt()) * std::f32::consts::FRAC_1_SQRT_2));
        }
        let got = m.per_layer_input(9).unwrap();
        assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1.0)), "{:?} {:?}", &got[..4], &want[..4]);
        let logits = m.forward(&[2, 9, 40, 77], 0).unwrap();
        assert!(logits.len() == 4 && logits.iter().flatten().all(|v| v.is_finite()));
        let _ = std::fs::remove_dir_all(&dir);
        // (lowered: the table a matrix of its own, held on the host, a token's row in In; each layer's columns of it blended with its normed projection in Gu)
        let low = gemma4(&d, &|n: &str| d.shapes.get(n).cloned(), vec![1], 4096).unwrap_or_else(|e| panic!("{}", e.msg));
        let k = low.layer_table().unwrap();
        assert_eq!((low.mats[k].rows, low.mats[k].cols, low.width(Slot::In), low.host.clone()), (512, 96, 96, vec![k]));
        for (l, ops) in low.layers.iter().enumerate() {
            let input = ops.iter().find(|o| matches!(o, Op::LayerInput { .. })).unwrap();
            let own = 32f32.sqrt();
            assert!(
                matches!(*input, Op::LayerInput { at, dim: 32, x: Slot::Mid, own: o, y: Slot::Gu, y_row: 64, y_at: 32, .. } if at == 32 * l && (o - own).abs() < 0.03),
                "{input:?}"
            );
        }
        assert_eq!(low.narrow_slot(), None);
        // (a pass that ends for the rows that are read ends at its last attention, and moves those rows of the table with them)
        let end = super::super::read_rows::End::of(&low, &|op| super::super::read_rows::described(&low, op), None).unwrap();
        assert!(matches!(low.layers[end.at.0][end.at.1], Op::Attn(_)) && end.at.0 == 2, "{:?}", end.at);
        assert!(end.slots.contains(&(Slot::In, 96)) && end.slots.contains(&(Slot::Blk, 128)), "{end:?}");
        // (a table of fewer tokens than the vocabulary: refused in words)
        let mut short = d.clone();
        short.desc.embed.per_layer.as_mut().unwrap().vocab = 256;
        let e = gemma4(&short, &|n: &str| short.shapes.get(n).cloned(), vec![1], 4096).unwrap_err().msg;
        assert!(e.contains("a table of 256 tokens"), "{e}");
    }

    /// EmbeddingGemma 2's released text encoder lowered (its config as the release has it, its shapes the description's): each layer the attention and the
    /// MLP of Gemma 4's lowering and the per-layer branch, its input the layer's rows of the projection of the kept embedding normed at the projection's
    /// scale; the sliding layers' attention two-sided over a window of 513, the global ones' heads of 512 over one key-value head with values of their own.
    #[test]
    fn embeddinggemma_2_lowers_with_its_per_layer_inputs() {
        let sw = |i: usize| if i % 6 == 5 { "full_attention" } else { "sliding_attention" };
        let types: Vec<&str> = (0..24).map(sw).collect();
        let full = serde_json::json!({"head_dim": 512, "num_key_value_heads": 1});
        let config = serde_json::json!({
            "architectures": ["EmbeddingGemma2Model"], "model_type": "embedding_gemma2",
            "text_config": {"attention_bias": false, "bos_token_id": 2, "embedding_dim": 768, "eos_token_id": 1, "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 512, "hidden_size_per_layer_input": 512, "intermediate_size": 2048,
                "layer_types": types, "max_position_embeddings": 262144, "model_type": "embedding_gemma2_text", "num_attention_heads": 4,
                "num_hidden_layers": 24, "num_key_value_heads": 2, "pad_token_id": 0, "per_layer_config": {"05": full, "11": full, "17": full, "23": full},
                "rms_norm_eps": 1e-06, "sliding_window": 512, "vocab_size": 262144,
                "rope_parameters": {"full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}, "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}}
        });
        let d = crate::runtime::describe::describe(&config).unwrap();
        let m = gemma4(&d, &|n: &str| d.shapes.get(n).cloned(), vec![1], 8192).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!(m.layers.len(), 24);
        assert!(matches!(m.first, Op::EmbedKeep { .. }), "{:?}", m.first);
        assert_eq!((m.widths[Slot::Blk as usize], m.widths[Slot::Mid as usize]), (512, 512));
        for (l, ops) in m.layers.iter().enumerate() {
            assert_eq!(ops.len(), 15, "layer {l}");
            let Op::Attn(a) = &ops[1] else { panic!("{:?}", ops[1]) };
            match sw(l) {
                "sliding_attention" => assert_eq!((a.window, a.two_sided, a.d, a.nk), (513, true, 256, 2)),
                _ => assert_eq!((a.window, a.two_sided, a.d, a.nk, a.v_off.is_some()), (0, false, 512, 1, true)),
            }
            // (the MLP's add takes no scalar; the branch's does)
            assert!(matches!(ops[7], Op::AddNorm { scalar: None, .. }) && matches!(ops[14], Op::AddNorm { scalar: Some(_), .. }));
            let Op::Linear { w, x: Slot::Blk, y: Slot::Mid, .. } = ops[8] else { panic!("{:?}", ops[8]) };
            let it = &m.mats[w];
            assert_eq!(
                (it.members.clone(), it.rows, it.cols),
                (vec![crate::weights::rows_member("language_model.ple.per_layer_model_projection.weight", l * 512, (l + 1) * 512)], 512, 512)
            );
            assert!(matches!(ops[9], Op::RmsNorm { x: Slot::Mid, y: Slot::Mid, eps, .. } if eps == 1e-6 * 512.0));
            let Op::Linear { w, x: Slot::X, y: Slot::Gu, .. } = ops[10] else { panic!("{:?}", ops[10]) };
            assert_eq!((m.mats[w].rows, m.mats[w].members.last().map(String::as_str)), (1024, Some(crate::weights::ZERO_ROWS)));
            assert!(matches!(ops[11], Op::Cols { from: Slot::Mid, to: Slot::Gu, to_row: 1024, to_at: 512, width: 512, .. }));
            assert!(matches!(ops[12], Op::GeluMul { inter: 512 }));
        }
        // (a pass that ends for the rows that are read moves the branch's as they lie, which is closer than the slot is wide: the MLP's rows are)
        let end = super::super::read_rows::End::of(&m, &|op| super::super::read_rows::described(&m, op), None).unwrap();
        assert_eq!((end.at, m.widths[Slot::Gu as usize]), ((23, 11), 4096));
        assert!(end.slots.contains(&(Slot::X, 512)) && end.slots.contains(&(Slot::Gu, 1024)), "{end:?}");
        // (Gemma 4's per-layer inputs are from a table of their own, which this encoder has not)
        assert!(m.layer_table().is_none() && m.host.is_empty() && m.widths[Slot::In as usize] == 0);
        let mut c = config.clone();
        c["text_config"]["model_type"] = "gemma4_text".into();
        c["model_type"] = "gemma4".into();
        c["architectures"] = serde_json::json!(["Gemma4ForConditionalGeneration"]);
        c["text_config"]["vocab_size_per_layer_input"] = 262144.into();
        c["text_config"]["global_head_dim"] = 512.into();
        c["text_config"]["enable_moe_block"] = false.into();
        if let Ok(g) = crate::runtime::describe::describe(&c) {
            let g = gemma4(&g, &|n: &str| g.shapes.get(n).cloned(), vec![1], 8192).unwrap_or_else(|e| panic!("{}", e.msg));
            assert_eq!((g.widths[Slot::In as usize], g.host.len()), (24 * 512, 1));
        }
    }

    /// Gemma 4 lowered from its released config's kinds, sized by the shapes the description gives, is to the last field the executor's own description of it
    /// (src/dynamic/gemma4.rs); and those shapes are the checkpoint's (the Hub's safetensors header), every one.
    #[test]
    fn gemma4_lowered_is_the_executors_own_description() {
        let (text, shapes) = header("gemma-4-12B-it.json");
        let c = crate::gemma4::ConfigG4::parse(&text, None, false).unwrap();
        let own = super::super::gemma4::describe(&c);
        let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(kinds.shapes.len(), kinds.names().len(), "a shape for every tensor described");
        for (n, s) in &kinds.shapes {
            assert_eq!(Some(s), shapes.get(n), "{n}");
        }
        let lowered = gemma4(&kinds, &|n: &str| kinds.shapes.get(n).cloned(), c.eos.clone(), c.max_pos).unwrap_or_else(|e| panic!("{}", e.msg));
        let (a, b) = (format!("{own:#?}"), format!("{lowered:#?}"));
        if a != b {
            let first = a.lines().zip(b.lines()).enumerate().find(|(_, (x, y))| x != y);
            panic!("the lowered description differs from the executor's at line {first:?}");
        }
    }

    /// Each family's executor description: the random models' of the logits checks, the fixtures' configs (the Mamba-2 layout's, with and without experts: the
    /// kind's only description in the tree), a plain dense config, Gemma 4's draft.
    #[cfg(feature = "dev")]
    fn every_family(tag: &str) -> Vec<ModelDesc> {
        use super::super::{deepseek_v4, gemma4, glm, kimi, muse, qwen35, qwen4x, Stage};
        // (a directory of each caller's own: the tests run at once)
        let dir = |x: &str| std::env::temp_dir().join(format!("glyd-by-op-{tag}-{x}-{}", std::process::id()));
        let mut v = Vec::new();
        let d = dir("q35");
        crate::logits::qwen35_random(&d).unwrap();
        let c = crate::qwen35::Config35::load(&d).unwrap();
        v.push(qwen35::describe(&c, &Stage::whole(c.layers)).unwrap());
        let d = dir("g4");
        crate::logits::gemma4_random(&d).unwrap();
        let c = crate::gemma4::ConfigG4::load(&d).unwrap();
        v.extend([gemma4::describe(&c), gemma4::describe_draft(&c, &c)]);
        let d = dir("muse");
        crate::muse_ref::random(&d).unwrap();
        let c = crate::muse::ConfigMuse::load(&d).unwrap();
        v.push(muse::lowered(&d, &crate::runtime::describe::describe_dir(&d).unwrap().0, &Stage::whole(c.layers)).unwrap());
        let d = dir("kimi");
        crate::kimi_ref::random(&d, 1, true, 8).unwrap();
        let c = crate::kimi::ConfigKimi::load(&d).unwrap();
        let w32 = kimi::dtypes(&glyd_gpu::safetensors::Checkpoint::open(&d).unwrap(), &c).unwrap();
        v.push(kimi::lowered(&d, &c, &Stage::whole(c.layers), &w32, false).unwrap());
        let d = dir("glm");
        crate::glm::random(&d, false, None).unwrap();
        let c = crate::glm::ConfigGlm::load(&d).unwrap();
        v.push(glm::lowered(&d, &c, &Stage::whole(c.layers)).unwrap());
        let d = dir("v4");
        crate::dsv4_ref::random(&d, None).unwrap();
        let (layers, eos, max_pos) = deepseek_v4::ends(&d).unwrap();
        let vo = deepseek_v4::V4Opts { exact8: true, f8_min: 16 << 20, ostack: true, sim: true, ctx: 512 };
        let (kinds, _) = crate::runtime::describe::describe_dir(&d).unwrap();
        v.push(super::super::lower_comp::lower(&kinds, eos, max_pos, &Stage::whole(layers), &vo).unwrap().0);
        let d = dir("qx");
        crate::logits::qwen4x_random(&d).unwrap();
        v.push(qwen4x::lowered(&d, 1024).unwrap_or_else(|e| panic!("{}", e.msg)));
        for f in ["nemotron_h_config.json", "nemotron_h_moetoy_config.json"] {
            let text = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(f)).unwrap();
            let c = crate::nemotron::ConfigNemotronH::parse(&text, f, None).unwrap();
            let kinds = crate::runtime::describe::describe(&serde_json::from_str(&text).unwrap()).unwrap();
            v.extend(nemotron(&kinds, c.eos.clone(), c.max_pos, &Stage::whole(c.layers)));
        }
        v.push(dense(&crate::runtime::describe::describe(&dense_config("llama", serde_json::json!({}))).unwrap(), vec![2], 4096).unwrap());
        for x in ["q35", "g4", "muse", "kimi", "glm", "v4", "qx"] {
            let _ = std::fs::remove_dir_all(dir(x));
        }
        v
    }

    /// The decisions the executor made by a family's name, made by its description's operations now, give every family the answer the name lists gave, but
    /// where named: a second sequence for Qwen3.8-Flash-Next (`add_seqs`: every one of its operations keeps a sequence's data in its rings and states, as
    /// `batchable` said already); a verify pass for Gemma 4 and the plain dense models (attention rings and row-wise operations alone; the range worker,
    /// verify's caller with Qwen3.5), for Qwen3.8-Flash-Next (its draft head's rounds, src/dynamic/head.rs: its sparse attention, its plain experts held on
    /// the GPU, its n-gram embedding's states, which `rewind` goes back in) and for DeepSeek-V4 (its DSpark drafter's rounds: the compressed attention, whose
    /// compressors' open windows `rewind` pools again over the kept rows, its weighed experts held on the GPU), and for Kimi-K3 and GLM-5.3-Flash (#145: their
    /// Kimi delta attention run row after row in the pass and again over the kept rows by `rewind`; Kimi-K3's experts not all on the GPU are refused apart,
    /// `Dyn::lookup_refusal`).
    #[cfg(feature = "dev")]
    #[test]
    fn decisions_by_operation_give_the_family_lists_answers() {
        use super::super::{dense::FAMILY as DENSE, qwen4x::FAMILY as QX, rows, state_type, unverifiable_op};
        let all = every_family("decide");
        let families: std::collections::BTreeSet<&str> = all.iter().map(|d| d.family).collect();
        assert_eq!(families.len(), 10, "{families:?}");
        for d in &all {
            let f = d.family;
            let listed = matches!(f, "Qwen3.5" | "Gemma 4" | "Muse Spark" | "Kimi-K3" | "GLM-5.3-Flash" | "Nemotron-H" | "DeepSeek-V4" | DENSE);
            assert_eq!(rows::one_sequence_op(d).is_none(), listed || f == QX, "{f}: more sequences than one");
            assert_eq!(
                unverifiable_op(d).is_none(),
                matches!(f, "Qwen3.5" | "Gemma 4" | DENSE | QX | "DeepSeek-V4" | "Kimi-K3" | "GLM-5.3-Flash"),
                "{f}: a verify pass ({:?})",
                unverifiable_op(d).map(rows::op_name)
            );
            if !d.states.is_empty() {
                let gdn = "fp32 (the delta rule's), bf16 (the convolution's)";
                assert_eq!(state_type(d), if f == "Qwen3.5" { gdn } else { "not reported" }, "{f}: the states' types");
            }
        }
        assert_eq!(all.iter().find(|d| d.family == "Gemma 4 draft").and_then(rows::one_sequence_op).map(rows::op_name).as_deref(), Some("DraftIn"));
    }

    /// A cut between layers hands over what each family's stages handed by name (Qwen3.5 X and D, Kimi-K3 X and Blk, the rest X, H, D, O and S where they are),
    /// but where named: Nemotron-H and the plain dense models, whose layers begin by adding the last one's output (O, D) to X, now hand X and that alone
    /// (H, which that add writes, no more). Every layer after the first begins with an operation that reads those slots.
    #[cfg(feature = "dev")]
    #[test]
    fn a_cut_hands_over_what_the_next_layer_reads_first() {
        use super::super::{dense::FAMILY as DENSE, handed_over, Slot::*};
        for d in every_family("cut") {
            let named: &[Slot] = match d.family {
                "Qwen3.5" => &[X, D],
                "Kimi-K3" => &[X, Blk],
                _ => &[X, H, D, O, S],
            };
            let want: Vec<Slot> = match d.family {
                "Nemotron-H" => vec![X, O],
                DENSE => vec![X, D],
                _ => named.iter().copied().filter(|&s| d.widths[s as usize] > 0).collect(),
            };
            let got: Vec<Slot> = handed_over(&d).into_iter().map(|x| x.0).collect();
            assert_eq!(got, want, "{}", d.family);
            // (the residual alone, a Mac's stages' form: the sum where the next layer adds one slot to it, the residual where every add is made; #200)
            let alone = super::super::residual_alone(&d);
            let (adds, others) = (matches!(d.layers[1].first(), Some(Op::NormAdd { .. })), handed_over(&d)[1..].iter().map(|x| x.1).sum::<usize>());
            match alone {
                Some(a) => assert_eq!((a.sum, a.hidden, a.rest), (adds, d.hidden, others), "{}", d.family),
                None => assert!(!adds || super::super::reads_tokens(&d, (0, d.layers.len())), "{}: {:?}", d.family, d.layers[1].first()),
            }
            for (l, ops) in d.layers.iter().enumerate().skip(1).filter(|(_, o)| !o.is_empty()) {
                match ops[0] {
                    Op::NormAdd { y, .. } => assert_eq!(got, [X, y], "{} layer {l}", d.family),
                    Op::DepthMix(_) => assert_eq!(got, [X, Blk], "{} layer {l}", d.family),
                    ref op => assert_eq!(got.len(), named.iter().filter(|&&s| d.widths[s as usize] > 0).count(), "{} layer {l} begins with {op:?}", d.family),
                }
            }
        }
    }

    /// The executor's loader's rules, on the random Qwen3.5's tensors named in its own loader's order (src/kern35.rs), make that loader's choices: the same
    /// matrices dense (the b and a gates' parts under 64 rows), the same small tensors in fp32 (A_log; the gated norm's weight, its values bf16's), the same rotary
    /// tables; and its description names the tensors that loader read, in its order (what the executor's loader reads).
    #[cfg(feature = "dev")]
    #[test]
    fn the_executors_rules_on_qwen35_make_its_own_loaders_choices() {
        use super::super::{held_as_saved, read_f32, read_f32_as_bf16};
        let dir = std::env::temp_dir().join(format!("glyd-q35-loader-{}", std::process::id()));
        crate::logits::qwen35_random(&dir).unwrap();
        let c = crate::qwen35::Config35::load(&dir).unwrap();
        let d = super::super::qwen35::lowered(&dir, &c, &super::super::Stage::whole(c.layers)).unwrap();
        // (its tensors in the order the description names them)
        let packs: std::collections::HashMap<String, crate::qwen35::Pack35> = c.packs().into_iter().map(|p| (p.key.clone(), p)).collect();
        let item = |src: &crate::kern35::Src| match src {
            crate::kern35::Src::Pack(k) => Item { members: packs[k].parts.iter().map(|x| x.0.clone()).collect(), rows: packs[k].rows(), cols: packs[k].cols },
            crate::kern35::Src::Dense(p, r, cl) => Item { members: p.clone(), rows: *r, cols: *cl },
        };
        let mut mats: Vec<Item> = crate::kern35::layer_mats(&c).iter().flatten().map(item).collect();
        mats.push(item(&crate::kern35::Src::Pack("embed".into())));
        if !c.tie {
            mats.push(item(&crate::kern35::Src::Pack("lm_head".into())));
        }
        let mut small = Vec::new();
        for (l, k) in c.kinds.iter().enumerate() {
            let p = format!("{}layers.{l}", c.prefix);
            small.extend([format!("{p}.input_layernorm.weight"), format!("{p}.post_attention_layernorm.weight")]);
            small.extend(match k {
                crate::qwen35::Kind::Full => ["q_norm", "k_norm"].map(|x| format!("{p}.self_attn.{x}.weight")).to_vec(),
                crate::qwen35::Kind::Linear => ["conv1d.weight", "A_log", "dt_bias", "norm.weight"].map(|x| format!("{p}.linear_attn.{x}")).to_vec(),
            });
        }
        small.push(format!("{}norm.weight", c.prefix));
        assert_eq!(format!("{:?}", d.mats), format!("{mats:?}"));
        assert_eq!(d.small, small);
        // (and each stage of a split names its own, its reading and the family's alike)
        for st in [super::super::Stage { layers: (0, 2), first: true, last: false }, super::super::Stage { layers: (2, c.layers), first: false, last: true }] {
            let (own, low) = (super::super::qwen35::describe(&c, &st).unwrap(), super::super::qwen35::lowered(&dir, &c, &st).unwrap());
            assert_eq!(format!("{own:#?}"), format!("{low:#?}"));
            assert_eq!((super::super::unnamed(&low), low.small.len()), (None, low.final_norm.unwrap().0 + 1), "{st:?}");
            assert!(low.wanted(&st).iter().enumerate().all(|(k, &w)| !w || low.mats[k].rows > 0));
        }
        assert_eq!((super::super::unnamed(&d), d.small.len()), (None, d.final_norm.unwrap().0 + 1));
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let rows_of = |n: &str| ck.get(n).map(|(_, t)| t.shape[0] as usize);
        let dense: std::collections::HashSet<String> = crate::kern35::layer_mats(&c)
            .into_iter()
            .flatten()
            .filter_map(|s| if let crate::kern35::Src::Dense(p, ..) = s { Some(p) } else { None })
            .flatten()
            .collect();
        assert!(!dense.is_empty());
        for (k, it) in d.mats.iter().enumerate() {
            assert_eq!(held_as_saved(&d, k, &rows_of), it.members.iter().all(|m| dense.contains(m)), "{:?}", it.members);
        }
        let kept: std::collections::HashMap<String, &str> = c.kept().into_iter().map(|t| (t.name, t.dtype)).collect();
        let (f32s, as_bf16) = (read_f32(&d), read_f32_as_bf16(&d));
        for (i, n) in d.small.iter().enumerate() {
            assert_eq!(f32s.contains(&i) || as_bf16.contains(&i), kept[n] == "F32", "{n}");
            assert_eq!(as_bf16.contains(&i), n.ends_with("linear_attn.norm.weight"), "{n}");
        }
        for r in &d.ropes {
            assert_eq!(crate::gemma4::rotary(r.theta, r.dim, r.pairs, 64), crate::weights::rope_tables(c.rope_theta, c.rotary_dim, 64));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The Nemotron-H lowering names its tensors as its own loader reads them (src/kern_nh.rs: `layer_packs` and `layer_kept` in that loader's order), on the
    /// random model whole and as a split's stages, and the executor's loader's rules on them make that loader's choices: the same matrices dense (the parts
    /// the packer does not take), every small tensor as saved in bf16 (none read wider).
    #[cfg(feature = "dev")]
    #[test]
    fn the_executors_rules_on_nemotron_make_its_own_loaders_choices() {
        use super::super::{held_as_saved, read_f32, read_f32_as_bf16};
        let dir = std::env::temp_dir().join(format!("glyd-nh-loader-{}", std::process::id()));
        crate::kcheck_nh::random(&dir, 0, 16).unwrap();
        let c = crate::nemotron::ConfigNemotronH::load(&dir).unwrap();
        // (the loader's matrices and small tensors in its order, of the stage's layers; the final norm, the embedding and the head named on every stage)
        let half = c.layers / 2;
        for st in [
            super::super::Stage::whole(c.layers),
            super::super::Stage { layers: (0, half), first: true, last: false },
            super::super::Stage { layers: (half, c.layers), first: false, last: true },
        ] {
            let d = super::super::nemotron::lowered(&dir, &c, &st).unwrap();
            let it = |p: &crate::qwen35::Pack35| (p.parts.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), p.rows(), p.cols);
            let mut mats: Vec<_> =
                (st.layers.0..st.layers.1).filter(|&l| c.kinds[l] != crate::nemotron::NhKind::Moe).flat_map(|l| c.layer_packs(l)).map(|p| it(&p)).collect();
            mats.push((vec![format!("{}embeddings.weight", c.prefix)], c.vocab, c.hidden));
            if !c.tie {
                mats.push((vec!["lm_head.weight".into()], c.vocab, c.hidden));
            }
            let mut small = Vec::new();
            for l in st.layers.0..st.layers.1 {
                let kept = c.layer_kept(l);
                let n = if c.kinds[l] == crate::nemotron::NhKind::Mamba { kept.len() } else { 1 };
                small.extend(kept.into_iter().take(n).map(|t| t.name));
            }
            small.push(format!("{}norm_f.weight", c.prefix));
            let got: Vec<_> = d.mats.iter().map(|x| (x.members.clone(), x.rows, x.cols)).collect();
            assert_eq!((got, &d.small), (mats, &small), "{st:?}");
            assert_eq!((super::super::unnamed(&d), d.small.len()), (None, d.final_norm.unwrap().0 + 1), "{st:?}");
        }
        let d = super::super::nemotron::lowered(&dir, &c, &super::super::Stage::whole(c.layers)).unwrap();
        let packs: Vec<crate::qwen35::Pack35> = (0..c.layers).filter(|&l| c.kinds[l] != crate::nemotron::NhKind::Moe).flat_map(|l| c.layer_packs(l)).collect();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let rows_of = |n: &str| ck.get(n).map(|(_, t)| t.shape[0] as usize);
        let dense: std::collections::HashSet<String> = packs.iter().filter(|p| !p.packable()).flat_map(|p| p.parts.iter().map(|x| x.0.clone())).collect();
        for (k, it) in d.mats.iter().enumerate() {
            assert_eq!(held_as_saved(&d, k, &rows_of), it.members.iter().all(|m| dense.contains(m)), "{:?}", it.members);
        }
        let kept: std::collections::HashMap<String, &str> = (0..c.layers).flat_map(|l| c.layer_kept(l)).map(|t| (t.name, t.dtype)).collect();
        assert!(d.small.iter().filter(|n| kept.contains_key(*n)).count() + 1 == d.small.len());
        let (f32s, as_bf16) = (read_f32(&d), read_f32_as_bf16(&d));
        for (i, n) in d.small.iter().enumerate() {
            assert!(!f32s.contains(&i) && !as_bf16.contains(&i), "{n}");
            assert!(kept.get(n).is_none_or(|&t| t == "BF16"), "{n}");
        }
        assert!(d.layers.iter().flatten().any(|op| matches!(op, Op::MambaScan { .. })));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The descriptions the executor's loader reads (`Dyn::new_placed`: Gemma 4, its draft, the plain dense models, Qwen3.5, Muse Spark, Kimi-K3, GLM-5.3-Flash,
    /// Nemotron-H, Qwen3.8-Flash-Next) name every matrix their operations use. DeepSeek-V4's, which its own loader fills by its lowering's plan
    /// (src/dynamic/deepseek_v4.rs), names none, and the executor's loader refuses it in words.
    #[cfg(feature = "dev")]
    #[test]
    fn the_executors_loader_reads_only_descriptions_that_name_their_tensors() {
        use super::super::unnamed;
        let all = every_family("named");
        assert!(all.iter().any(|d| d.family == "DeepSeek-V4") && all.iter().filter(|d| d.family == "Nemotron-H").count() == 2);
        for d in all {
            let named = d.family != "DeepSeek-V4";
            assert_eq!(unnamed(&d).is_none(), named, "{}: {:?} of {} matrices named", d.family, unnamed(&d), d.mats.len());
        }
    }
    /// `packed_vocab` and `pack_ends` by hand: a vocabulary that packs is as it was, with the mask its description gave; one that does not is the next 64
    /// wide with the entries past it masked, after a description's own where those end at its last, and a mask that ends before it is refused. The
    /// embedding and a head of its own are padded with zero rows, a tied head once, a matrix of other rows or one already padded left alone, and a
    /// description that names no tensor has the width and the mask.
    #[test]
    fn the_ends_of_a_vocabulary_that_does_not_pack_are_padded_and_masked() {
        assert_eq!(packed_vocab(4096, None).unwrap(), (4096, None));
        assert_eq!(packed_vocab(4096, Some((4000, 4096))).unwrap(), (4096, Some((4000, 4096))));
        assert_eq!(packed_vocab(200_029, None).unwrap(), (200_064, Some((200_029, 200_064))));
        assert_eq!(packed_vocab(4097, None).unwrap(), (4160, Some((4097, 4160))));
        assert_eq!(packed_vocab(4126, Some((4000, 4126))).unwrap(), (4160, Some((4000, 4160))));
        assert!(packed_vocab(4126, Some((4000, 4100))).unwrap_err().msg.contains("two ranges of entries never written"));
        let man: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/qwen35_tiny_manifest.json")).unwrap();
        let mut c: serde_json::Value = serde_json::from_str(man["config"].as_str().unwrap()).unwrap();
        let t = if c.get("text_config").is_some() { &mut c["text_config"] } else { &mut c };
        (t["vocab_size"], t["tie_word_embeddings"]) = (4096.into(), false.into());
        c["tie_word_embeddings"] = false.into();
        let base = qwen35(&crate::runtime::describe::describe(&c).unwrap(), vec![2], 1100, &super::super::Stage::whole(4)).unwrap();
        assert_eq!((base.vocab, base.masked, base.lm != base.embed), (4096, None, true));
        assert_eq!(format!("{:?}", pack_ends(base.clone()).unwrap()), format!("{base:?}"));
        let odd = |d: &ModelDesc| {
            let mut d = d.clone();
            d.vocab = 4126;
            for k in [d.embed, d.lm] {
                d.mats[k].rows = 4126;
            }
            d
        };
        let p = pack_ends(odd(&base)).unwrap();
        assert_eq!((p.vocab, p.masked), (4160, Some((4126, 4160))));
        for k in [p.embed, p.lm] {
            assert_eq!((p.mats[k].rows, &p.mats[k].members[..]), (4160, &[base.mats[k].members[0].clone(), crate::weights::ZERO_ROWS.to_string()][..]));
        }
        // (every other matrix as it was; packed twice is packed once)
        assert!(p.mats.iter().zip(&base.mats).enumerate().all(|(k, (a, b))| k == p.embed || k == p.lm || (a.rows, &a.members) == (b.rows, &b.members)));
        assert_eq!(format!("{:?}", pack_ends(p.clone()).unwrap()), format!("{p:?}"));
        // (a tied head: one table, padded once)
        let mut tied = odd(&base);
        tied.lm = tied.embed;
        let t = pack_ends(tied).unwrap();
        assert_eq!((t.mats[t.embed].rows, t.mats[t.embed].members.len(), t.mats[base.lm].members.len()), (4160, 2, 1));
        // (a description that names no tensor, a family's own: the width and the mask)
        let n = pack_ends(nameless(&odd(&base))).unwrap();
        assert_eq!((n.vocab, n.masked, n.mats.len()), (4160, Some((4126, 4160)), 0));
    }
}
