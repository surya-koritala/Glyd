//! `glyd-engine pack MODEL OUT`: the checkpoint packed by `glyd-gpu`'s save: a glyd-v7 directory for a lossy level and for penguin of Gemma 4 and the plain dense kind, each
//! matrix packed, the embedding too; otherwise glyd-v3 (the 12-bit layout) or glyd-v4 (each matrix in the smaller of the two layouts) with the embedding packed beside it in
//! `engine.safetensors`, so that every matrix the engine holds is compressed. Every save's plan is made from the model's description, for every family whose
//! row of the support table says the packer saves it (`support::Saves`): a glyd-v7 save's (`plan`: each block's products by its kind, the tensors it keeps by
//! their roles), and the other lossless layouts' in the order those saves have had (`plain_plan`). No table of architectures is read.

use crate::dynamic::ModelDesc;
use crate::ffi::{err, Error, Result};
use crate::parts::{Part, Parts};
use crate::qwen35::{Pack35, Tensor35};
use crate::runtime::config::ModelConfig;
use crate::runtime::describe::{Described, Source as Of};
use crate::support::{Family, Saves};
use glyd_gpu::pack::{pack_smallest_checked, pack_twelve_checked, Packed};
use glyd_gpu::safetensors::Checkpoint;
use glyd_gpu::save::{self, Layout, Source};
use std::path::Path;
use std::time::Instant;

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// A safetensors file of the named U8 / I32 tensors (bytes as given), with `metadata` pairs.
pub fn write_safetensors(path: &Path, metadata: &[(&str, String)], tensors: &[(&str, &str, Vec<u64>, &[u8])]) -> Result<()> {
    use std::io::Write;
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let mut h = String::from("{");
    if !metadata.is_empty() {
        h.push_str("\"__metadata__\":{");
        h.push_str(&metadata.iter().map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), esc(v))).collect::<Vec<_>>().join(","));
        h.push_str("},");
    }
    let mut at = 0u64;
    let mut parts = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let end = at + bytes.len() as u64;
        parts.push(format!(
            "\"{}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{at},{end}]}}",
            esc(name),
            shape.iter().map(u64::to_string).collect::<Vec<_>>().join(",")
        ));
        at = end;
    }
    h.push_str(&parts.join(","));
    h.push('}');
    while (8 + h.len()) % 8 != 0 {
        h.push(' ');
    }
    let tmp = path.with_extension("tmp");
    let mut f = io(std::fs::File::create(&tmp))?;
    io(f.write_all(&(h.len() as u64).to_le_bytes()))?;
    io(f.write_all(h.as_bytes()))?;
    for (_, _, _, bytes) in tensors {
        io(f.write_all(bytes))?;
    }
    io(f.sync_all())?;
    io(std::fs::rename(&tmp, path))
}

/// Each matrix a checkpoint holds as rows of a tensor of experts stacked: its name, that tensor's and its rows there (`describe::stacked_rows`).
type Rows = std::collections::BTreeMap<String, (String, usize, usize)>;

/// What a level's save holds of a model the executor loads by its layer kinds, in the order the save puts it (`walk`'s, every pack before every tensor):
/// the lossy route's sizer's (`plan::sizing::lossy_plan_inner`, through `dynamic::qwen35::saved`), as the plan `plan` makes of the same description. A
/// tensor kept is F32 where the loader holds it in fp32 (`lowered`'s small tensors that `dynamic::small_f32` says, and a choice bias).
pub(crate) fn described(d: &Described, lowered: &ModelDesc) -> Result<(Vec<Pack35>, Vec<Tensor35>)> {
    let groups = described_groups(d, lowered)?;
    let packs = groups.iter().flat_map(|g| g.packs.iter().map(|(p, _)| p.clone())).collect();
    Ok((packs, groups.into_iter().flat_map(|g| g.kept).collect()))
}

/// `described` layer by layer (`walk`'s groups: each of the layers whose weights the description names, then the model's own tensors), each pack with what
/// its layout is chosen by (`Own`): what a cost profile counts a layer's bytes by (src/costs.rs).
pub(crate) fn described_groups(d: &Described, lowered: &ModelDesc) -> Result<Vec<Group>> {
    let small: std::collections::HashMap<&str, usize> = lowered.small.iter().enumerate().flat_map(|(i, s)| s.split('|').map(move |n| (n, i))).collect();
    let f32 = |n: &str, role: &str| small.get(n).map_or(kept_wide(role), |&i| crate::dynamic::small_f32(lowered, i));
    // (the layers whose weights the description names: a looped run's once, however many passes the executor's layers run them in)
    walk(d, d.named_layers(lowered.layers.len()), &|n: &str| d.shapes.get(n).cloned(), false, &f32)
}

/// Whether a tensor of the role `role` that the release holds in fp32 is saved in fp32 by every family's save. A router's choice bias: one value an expert, added to the experts' scores
/// before the largest are taken, so what counts is the differences between the values and not the values. Releases hold values of up to 50 that differ by hundredths (Nemotron 3.5's
/// 34 to 47, MiniMax M3.1's 10 to 37), where bf16's step is a quarter: cast, a layer's 128 values became one or two, and the router chose as if it had no bias. Every other small tensor is
/// read by its values, which bf16 keeps to 0.4%, as it does the weights'.
fn kept_wide(role: &str) -> bool {
    role == "choice_bias"
}

/// What a save holds of one layer of the model (or, the last, of the model's own tensors: the embedding, the head, the final norm): its packs, each with
/// what its layout is chosen by (`Own`), and its tensors kept as saved, in the order the save puts them.
pub(crate) struct Group {
    pub packs: Vec<(Pack35, Own)>,
    pub kept: Vec<Tensor35>,
}

/// What a pack's layout at a level is chosen by (`Own::layout`): a routed expert's matrix (`moe`: its block's number among the model's blocks of experts;
/// `expert`: its number there; `down`: its second matrix; `rows`: the experts' activation is relu squared and their outputs are summed as they are, so
/// that their second matrices are read by rows), or any other matrix, by what it is a part of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Own {
    Expert { moe: usize, expert: usize, down: bool, rows: bool },
    Rest(Part),
}

impl Own {
    /// The pack's layout at `level` where it is not the level's own: a routed expert's second matrix whose activation is relu squared in the level's row
    /// layout (92% of its inputs are zero after relu squared: src/moe_rows.rs reads its rows for the ones that are not; as `dynamic::experts` packs it; a
    /// development build's GLYD_ENGINE_DENSE_DOWN keeps the block layout), but where each expert's output is normed by a weight of its own (`rows` false);
    /// every other matrix in its part's (`parts`: `Parts::of` at this level).
    fn layout(self, level: Layout, parts: &Parts) -> Option<Layout> {
        let own = match self {
            Own::Expert { down: true, rows: true, .. } if crate::tune!("GLYD_ENGINE_DENSE_DOWN").is_none() => level.row_of().unwrap_or(level),
            Own::Expert { .. } => level,
            Own::Rest(part) => parts.at(part),
        };
        (own != level).then_some(own)
    }
}

/// What a save of the model `d` (of `layers` layers, its blocks as many a layer) holds, layer by layer and then the model's own tensors (`Group`), from its
/// description alone. The matrices: each block's products (`kinds::Body::products`: q, k and v one pack; gate and up), at the place its weight map names
/// the first of them (a product whose roles are cut from one stored matrix's rows is that matrix), and a block of experts' routed experts, expert by expert, each expert's matrices as its roles name them (its gate and up one pack
/// where its roles stack them); after the last layer the embedding and the head. Every other tensor a block's roles name is kept as saved: a layer's
/// blocks' norms (`norm_in`, `norm_out`), then the residual streams' mixing tensors (`hc_*`), then each block's other tensors in its roles' order and the
/// parts of its matrices the library does not pack (`Pack35::packable`), each after its own block's tensors or, `parts_last`, after all of them; the
/// model's own: the final norm, its other roles, then the parts of the embedding and the head the library does not pack (and an embedding read by rows from
/// the files), then the tensors of a vision tower of stages (`Described::tower`), as saved. Refused in words: a block of a
/// kind with no products of this form, a product's bias, a routed expert's matrix the library does not pack (a block level's experts are read packed), a
/// block of experts the kernels do not run (`dynamic::experts::cfg`). `shape`: each tensor's [rows, cols, ...]; `f32`: whether the loader holds a
/// tensor (of a role) in fp32, the dtype a tensor kept is given (the sizer's).
pub(crate) fn walk(
    d: &Described,
    layers: usize,
    shape: &dyn Fn(&str) -> Option<Vec<usize>>,
    parts_last: bool,
    f32: &dyn Fn(&str, &str) -> bool,
) -> Result<Vec<Group>> {
    use crate::runtime::kinds::{Act, Body, Ffn};
    let spans = layer_blocks(d, layers)?;
    let dims = |n: &str| shape(n).ok_or_else(|| Error(format!("the description has no shape for {n}")));
    // (a matrix's rows and columns; one stored transposed (`weights::turned_member`, Ergo's shared expert) the stored matrix's turned; an expert's rows of
    // a stack of them all, as stored, turned or interleaved, those rows: `weights::member_shape`)
    let matrix = |m: &str| -> Result<(usize, usize)> {
        crate::weights::member_shape(m, shape).ok_or_else(|| {
            let n = crate::weights::member_turned(m).or(crate::weights::member_halves(m)).unwrap_or(m);
            let n = crate::weights::member_rows(n).map_or(n, |x| x.0);
            Error(format!("{m}: {:?}, not a matrix the description has a shape for", shape(n)))
        })
    };
    let pack = |members: &[String]| -> Result<Pack35> {
        let cols = matrix(&members[0])?.1;
        let parts = members.iter().map(|m| Ok((m.clone(), matrix(m)?.0))).collect::<Result<Vec<_>>>()?;
        Ok(Pack35 { key: Pack35::saved(&members[0]).to_string(), parts, cols })
    };
    let parts_of =
        |p: &Pack35| p.parts.iter().map(|(n, r)| Tensor35 { name: n.clone(), dtype: "BF16", shape: vec![*r as u64, p.cols as u64] }).collect::<Vec<_>>();
    let kept_of = |n: &str, role: &str| -> Result<Tensor35> {
        Ok(Tensor35 { name: n.to_string(), dtype: if f32(n, role) { "F32" } else { "BF16" }, shape: dims(n)?.iter().map(|&x| x as u64).collect() })
    };
    let by_token = d.desc.embed.per_layer.is_some_and(|p| p.own);
    let (mut groups, mut moes) = (Vec::with_capacity(layers + 1), 0);
    for span in spans {
        let (mut packs, mut norms, mut streams, mut own, mut parts) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for b in span {
            let (blk, roles) = (&d.desc.blocks[b], &d.blocks[b]);
            let products = blk.body.products().ok_or_else(|| Error(format!("block {b}: {:?}, a kind no save of this packer holds", blk.body)))?;
            let moe = match &blk.body {
                Body::Ffn(Ffn::Moe(m)) => {
                    crate::dynamic::experts::cfg(m, d.desc.hidden, 0).map_err(|e| e.context(&format!("block {b}")))?;
                    Some(m)
                }
                _ => None,
            };
            // (a product's members: a role stored transposed, its matrix turned; one whose rows are two halves interleaved, its rows put back (Inkling's
            // gate and up), as the lowering reads them)
            let names = |r: &str| {
                roles.iter().find(|(x, _)| x == r).map(|(_, s)| match s {
                    Of::Transposed(n) => vec![crate::weights::turned_member(n)],
                    Of::Deinterleaved(n) => vec![crate::weights::halves_member(n)],
                    s => s.names(),
                })
            };
            let product = |r: &str| products.iter().position(|p| p.contains(&r));
            let (mut bk, mut bp, mut made, mut experts_done) = (Vec::new(), Vec::new(), vec![false; products.len()], false);
            for (r, src) in roles {
                if let (Some(m), true) = (moe, r.starts_with("experts_")) {
                    if std::mem::replace(&mut experts_done, true) {
                        continue;
                    }
                    // (every routed expert's matrices, expert by expert, each role's in its order; where the block's experts are one stack of them all (a
                    // tensor [experts, rows, cols] as stored, Granite Swash's; one whose every matrix is stored transposed, Ergo's; one whose gate and up rows
                    // are interleaved, Inkling's), each expert's rows of its stack, named by where they are there (`describe::stack_members`), a pack an
                    // expert as the experts of a tensor an expert's are, and as the loader reads a save of them (`Described::as_saved`))
                    let each = roles
                        .iter()
                        .filter(|(r, _)| r.starts_with("experts_"))
                        .map(|(r, s)| match (s, crate::runtime::describe::stack_members(s, shape, m.experts).map_err(|e| e.context(&format!("block {b}")))?) {
                            (_, Some(v)) => Ok((r.as_str(), v)),
                            (Of::Experts(v), None) if v.len() == m.experts => Ok((r.as_str(), v.clone())),
                            (other, None) => err(format!(
                                "block {b}: the experts' role {r} is {other:?}, where {} experts' tensors are, a tensor (or its rows) an expert",
                                m.experts
                            )),
                        })
                        .collect::<Result<Vec<_>>>()?;
                    // (relu squared experts' second matrices in the level's row layout, but where each expert's output is normed by a weight of its own
                    // (Ergo's): that sum reads them in a block layout, `moe::MoeLayer::forward_out_normed`)
                    let rows = m.expert.act == Act::Relu2 && m.out_norm.is_none();
                    for e in 0..m.experts {
                        for (r, v) in &each {
                            let p = pack(&v[e])?;
                            if !p.packable() {
                                return err(format!("{}: {} rows of {} columns, which the library does not pack", p.key, p.rows(), p.cols));
                            }
                            packs.push((p, Own::Expert { moe: moes, expert: e, down: *r == "experts_down", rows }));
                        }
                    }
                    moes += 1;
                    continue;
                }
                match product(r) {
                    // (a product at its first role's place: every role of it the block has, stacked)
                    Some(k) if !std::mem::replace(&mut made[k], true) => {
                        // (roles cut from one stored matrix's rows, MiMo's fused q, k and v: that matrix once, as the lowering's product is)
                        let mut members: Vec<String> = products[k].iter().filter_map(|x| names(x)).flatten().collect();
                        members.dedup();
                        match pack(&members)? {
                            // (the branch of a layer's input from a table by token is lossless at every level, as the loader packs it from here: `ModelDesc::lossless`)
                            p if p.packable() && !(by_token && matches!(blk.body, Body::PerLayer(_))) => packs.push((p, Own::Rest(Part::of(blk, r)))),
                            p => bp.extend(parts_of(&p)),
                        }
                    }
                    Some(_) => {}
                    None if r.strip_suffix("_bias").is_some_and(|x| product(x).is_some()) => {
                        return err(format!("block {b}: {r}, a product's bias, which no save of this packer holds"));
                    }
                    None => {
                        for n in src.names() {
                            let t = kept_of(&n, r)?;
                            match r.as_str() {
                                "norm_in" | "norm_out" => norms.push(t),
                                x if x.starts_with("hc_") => streams.push(t),
                                _ => bk.push(t),
                            }
                        }
                    }
                }
            }
            own.push(bk);
            parts.push(bp);
        }
        let mut kept = norms;
        kept.append(&mut streams);
        if parts_last {
            kept.extend(own.into_iter().flatten().chain(parts.into_iter().flatten()));
        } else {
            kept.extend(own.into_iter().zip(parts).flat_map(|(o, p)| o.into_iter().chain(p)));
        }
        groups.push(Group { packs, kept });
    }
    // (the model's own: the embedding and the head where it is not the embedding, the final norm, its other roles)
    // (a final norm with no weight names no tensor: Dory's)
    let finals = if d.final_norm.is_empty() { Vec::new() } else { vec![kept_of(&d.final_norm, "final_norm")?] };
    let (mut packs, mut kept, mut parts) = (Vec::new(), finals, Vec::new());
    for (key, n, part) in std::iter::once(("embed", &d.embed, Part::Embedding)).chain(d.head.as_ref().map(|h| ("lm_head", h, Part::Head))) {
        // (an embedding whose rows the host reads from the files, `tables::held`, stays the table it is: Qwen4's)
        let by_rows = part == Part::Embedding && d.head.is_some() && d.desc.embed.table == crate::runtime::kinds::TableAt::Host;
        match pack(std::slice::from_ref(n))? {
            p if p.packable() && !by_rows => packs.push((Pack35 { key: key.into(), ..p }, Own::Rest(part))),
            p => parts.extend(parts_of(&p)),
        }
    }
    for (r, src) in &d.extra {
        kept.extend(src.names().iter().map(|n| kept_of(n, r)).collect::<Result<Vec<_>>>()?);
    }
    kept.append(&mut parts);
    // (a vision tower of stages, `Described::tower`, or the Qwen-VL tower (`kinds::VisionDesc`, North's): its tensors kept as saved, after the model's own.
    // The tower reads them from the save for each image)
    if let (true, Some(v)) = (d.tower.is_some() || d.desc.vision.is_some(), &d.vision) {
        for (r, src) in v.own.iter().chain(v.blocks.iter().flatten()) {
            kept.extend(src.names().iter().map(|n| kept_of(n, r)).collect::<Result<Vec<_>>>()?);
        }
    }
    groups.push(Group { packs, kept });
    Ok(groups)
}

/// What a save holds of the model `d`'s own draft head (none where the description names none), and what a plan counts of one no save holds (a head of the model's streams, whose matrices are packed
/// from the release as it loads): a group for each of its blocks, as the model's are (`walk`), then its front's products of the normed rows, their norms and the head's final norm and mixer. The embedding and the LM head it reads
/// are the model's, saved once.
fn head_groups(d: &Described, shape: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<Vec<Group>> {
    let (true, Some(mut h), Some((_, own))) = (d.own_head(), d.head_alone(), d.mtp.first()) else { return Ok(Vec::new()) };
    h.extra.clear();
    (h.vision, h.tower, h.desc.vision) = (None, None, None);
    let mut groups = walk(&h, h.desc.blocks.len(), shape, false, &|_, role| kept_wide(role)).map_err(|e| e.context("the draft head"))?;
    let Some(last) = groups.last_mut() else { return Ok(groups) };
    last.packs.clear();
    last.kept.clear();
    for (r, src) in own {
        for n in src.names() {
            let s = shape(&n).ok_or_else(|| Error(format!("the description has no shape for {n}")))?;
            match s[..] {
                [rows, cols] if matches!(r.as_str(), "eh_proj" | "fc_embedding" | "fc_hidden") => {
                    let p = Pack35 { key: Pack35::saved(&n).to_string(), parts: vec![(n.clone(), rows)], cols };
                    if p.packable() {
                        last.packs.push((p, Own::Rest(Part::Other)));
                        continue;
                    }
                }
                _ => {}
            }
            last.kept.push(Tensor35 { name: n, dtype: "BF16", shape: s.iter().map(|&x| x as u64).collect() });
        }
    }
    Ok(groups)
}

/// The matrices a level's save packs of the model `d`'s own draft head and the tensors it keeps (`head_groups`), as `described` gives the model's: what a plan that loads the head
/// counts. Empty where the description names no such head.
pub(crate) fn described_head(d: &Described) -> Result<(Vec<Pack35>, Vec<Tensor35>)> {
    let groups = head_groups(d, &|n: &str| d.shapes.get(n).cloned())?;
    let packs = groups.iter().flat_map(|g| g.packs.iter().map(|(p, _)| p.clone())).collect();
    Ok((packs, groups.into_iter().flat_map(|g| g.kept).collect()))
}

/// The blocks of each of the `layers` layers of the model `d`, in order: as many a layer where they divide evenly; else each layer its mixer, the blocks of
/// no mixer before it that read the layer's input (an n-gram embedding before its layer, Qwen4's: `Body::Ngram`, `Body::PerLayer`), and the feed-forwards
/// after it. Refused in words where the blocks are not so many layers.
pub(crate) fn layer_blocks(d: &Described, layers: usize) -> Result<Vec<std::ops::Range<usize>>> {
    use crate::runtime::kinds::Body;
    let nb = d.desc.blocks.len();
    let refused = || err(format!("{nb} blocks ({} with roles) over {layers} layers", d.blocks.len()));
    if layers == 0 || d.blocks.len() != nb {
        return refused();
    }
    if nb.is_multiple_of(layers) {
        let per = nb / layers;
        return Ok((0..layers).map(|l| l * per..(l + 1) * per).collect());
    }
    // (a layer begins at a block before its mixer (an n-gram embedding's), or at its mixer where none is before it)
    let before = |b: usize| matches!(d.desc.blocks[b].body, Body::Ngram(_) | Body::PerLayer(_));
    let starts: Vec<usize> = (0..nb)
        .filter(|&b| match d.desc.blocks[b].body {
            Body::Mixer(_) => b == 0 || !before(b - 1),
            Body::Ngram(_) | Body::PerLayer(_) => true,
            Body::Ffn(_) => false,
        })
        .collect();
    if starts.len() != layers || starts.first() != Some(&0) {
        return refused();
    }
    Ok(starts.iter().zip(starts.iter().skip(1).copied().chain([nb])).map(|(&a, b)| a..b).collect())
}

/// The refusal of a lossless save in a layout no level's plan covers (`plain_plan`) of a model whose experts the checkpoint stacks in one tensor a layer
/// (`Described::experts_stacked`, Granite Swash's): a level's save holds them a pack an expert (`walk`, `Described::as_saved`), these saves do not yet.
pub(crate) const STACKED_NOT_SAVED: &str = "a save of experts stacked in one tensor a layer, which the packer does not write yet";

/// Why penguin of a release of the described layers' row with routed experts is its own files and no save (`tiered_unsaved`).
pub(crate) const EXPERTS_READ_AS_STORED: &str =
    "routed experts, which this row's loader reads at the lossless level from the release as stored and from no save";

/// Where the member `m` of a pack is read from in the checkpoint, where it is not a module's weight under its own name (`Pack35::saved`): a member named by
/// where its rows are (`weights::rows_member`: an expert's rows of a stack of them all), stored turned (`weights::turned_member`) or with its rows two
/// halves interleaved (`weights::halves_member`), or a tensor the checkpoint holds as fp32 (`f32`, rounded to bf16 once as it is read): glyd-gpu's
/// `{"tensor": NAME, "rows": [a, b], "turned": true, "halves": true, "scales": SCALES}`, each but the tensor's name where it applies, the scales those
/// the description names for a stack of experts the checkpoint holds quantized (`quantized`; the MXFP8 release's: FP8 with a byte's power of two a run of
/// 32 of a row; the MXFP4 release's: 4-bit codes two a byte with such a scale a run of 32). Rows of a bf16 stack and no more are the form a plan has said them in since experts were stacked (`describe::stacked_rows`). None for a
/// module's weight.
fn read_from(
    m: &str,
    d: &Described,
    dims: &dyn Fn(&str) -> Option<Vec<usize>>,
    f32: &dyn Fn(&str) -> bool,
    quantized: &dyn Fn(&str) -> bool,
) -> Option<String> {
    let (m, halves) = crate::weights::member_halves(m).map_or((m, false), |x| (x, true));
    let (m, turned) = crate::weights::member_turned(m).map_or((m, false), |x| (x, true));
    let (t, rows) = crate::weights::member_rows(m).map_or((m, None), |(t, a, b)| (t, Some((a, b))));
    let scales = d.scales.get(t).filter(|_| dims(t).is_some_and(|s| s.len() == 3) && quantized(t));
    if !halves && !turned && rows.is_none() && !f32(t) {
        return None;
    }
    let mut o = format!("{{\"tensor\": \"{t}\"");
    if let Some((a, b)) = rows {
        o.push_str(&format!(", \"rows\": [{a}, {b}]"));
    }
    if turned {
        o.push_str(", \"turned\": true");
    }
    if halves {
        o.push_str(", \"halves\": true");
    }
    if let Some(s) = scales {
        o.push_str(&format!(", \"scales\": \"{s}\""));
    }
    o.push('}');
    Some(o)
}

/// The save plan (glyd-gpu's `--plan` JSON) of the model of config `c` at `level`, saved as the family's row says (`form`), from its description alone
/// (`walk`): one linear for each pack, its members under their own names and read from the checkpoint's (or, where `held` holds a layer's experts stacked
/// in one tensor, from their rows there: `describe::stacked_rows`; the save is then the one of the same weights held a tensor an expert's matrix), each in
/// its layout where that is not the level's (`Own::layout`); one copy for each tensor kept, cast to bf16 where the checkpoint holds it as F32 (`f32`) but
/// where `form` keeps F32, or every save does (`kept_wide`); every pack before every tensor, or each layer's then the next's (`form.by_layer`). `shape`: each tensor's as the checkpoint
/// holds it, where the description gives none. (The packer's own saves take `level_plan`'s, which reads a stack the checkpoint holds quantized by its
/// scales; this one, the tests', reads every matrix the description names scales for so.)
#[cfg(test)]
pub(crate) fn plan(
    c: &ModelConfig,
    level: Layout,
    form: &Saves,
    held: Option<&Described>,
    f32: &dyn Fn(&str) -> bool,
    shape: &dyn Fn(&str) -> Option<Vec<usize>>,
) -> Result<String> {
    planned(c, level, form, held, f32, shape, &|_| true, false, None)
}

/// The save plan at the hummingbird level from a calibration export of the routed experts (glyd-gpu's `save_hummingbird`, src/hbpack.rs): `plan`'s at
/// hummingbird of every matrix but the routed experts' (each in its own layout, the row's: `Own::layout`) and of the tensors kept, then each block of
/// experts' matrices from the export, expert by expert (`{"codebook": PACK, "layer": K, "expert": E, "matrix": "up" | "downT"}`, K the block's number
/// among the model's blocks of experts, `downT` the export's of the second matrix), and the signs of its rotation (`MODULE.glyd_rot_signs`, MODULE the
/// experts' module path).
#[cfg(feature = "dev")]
pub(crate) fn hb_plan(c: &ModelConfig, form: &Saves, f32: &dyn Fn(&str) -> bool, shape: &dyn Fn(&str) -> Option<Vec<usize>>) -> Result<String> {
    planned(c, Layout::Hummingbird, form, None, f32, shape, &|_| true, true, None)
}

/// What each matrix a level's save of the model in `dir` packs is chosen by (`Own`) and the layer it is of, by its name in the plan (its first member's): the model's own, not its draft
/// head's. What a calibration tells the products and the experts apart by (src/calibrate.rs).
pub(crate) fn kinds_of(dir: &Path, c: &ModelConfig) -> Result<std::collections::BTreeMap<String, (usize, Own)>> {
    let d = crate::runtime::describe::describe_config(c)?;
    let layers = c.layers().ok_or_else(|| Error("config.json: no num_hidden_layers, and no list of its layers to count".into()))?;
    let ck = io(Checkpoint::open(dir))?;
    let dims = |n: &str| d.shapes.get(n).cloned().or_else(|| ck.get(n).map(|(_, t)| t.shape.iter().map(|&x| x as usize).collect()));
    let groups = walk(&d, layers, &dims, false, &|_, role| kept_wide(role))?;
    let of = |(l, g): (usize, &Group)| g.packs.iter().map(|(p, own)| (Pack35::saved(&p.parts[0].0).to_string(), (l, *own))).collect::<Vec<_>>();
    Ok(groups.iter().enumerate().flat_map(of).collect())
}

/// `plan`, or (`export`) `hb_plan`. `quantized`: whether the checkpoint holds a matrix the description names scales for in its stored form (`formats::Stored::
/// quantized`; a random model of a release's config may hold it in bf16): a stack of experts so held is read by its scales (`read_from`). `table`: the levels
/// of the model's parts, None the family's (`Parts::of`); the plan says them where they are not the family's own (`Parts::to_say`), and so does the save.
#[allow(clippy::too_many_arguments)]
fn planned(
    c: &ModelConfig,
    level: Layout,
    form: &Saves,
    held: Option<&Described>,
    f32: &dyn Fn(&str) -> bool,
    shape: &dyn Fn(&str) -> Option<Vec<usize>>,
    quantized: &dyn Fn(&str) -> bool,
    export: bool,
    table: Option<Parts>,
) -> Result<String> {
    let mut d = crate::runtime::describe::describe_config(c)?;
    // (a copy of the text model alone, whose config says a vision tower all the same: the checkpoint holds none, and its save copies none)
    if held.is_some_and(|h| h.vision.is_none()) {
        (d.vision, d.tower, d.desc.vision) = (None, None, None);
    }
    let rows = match held {
        Some(h) => crate::runtime::describe::stacked_rows(&d, h)?,
        None => Rows::new(),
    };
    let layers = c.layers().ok_or_else(|| Error("config.json: no num_hidden_layers, and no list of its layers to count".into()))?;
    let dims = |n: &str| d.shapes.get(n).cloned().or_else(|| shape(n));
    let mut groups = walk(&d, layers, &dims, form.parts_last, &|_, role| kept_wide(role))?;
    // (the draft head where the checkpoint holds one: `held` left it out where it does not. An export of calibrated experts has none of the head's)
    if form.heads && !export && d.own_head() && held.is_none_or(Described::own_head) {
        groups.extend(head_groups(&d, &dims)?);
    }
    // (the layout of each part of the model at the level, by the table given or the family's)
    let experts = groups.iter().flat_map(|g| &g.packs).any(|(_, own)| matches!(own, Own::Expert { .. }));
    let parts = table.unwrap_or_else(|| c.family().map_or(Parts::all(level), |f| Parts::of(f, experts, level)));
    let said = c.family().and_then(|f| parts.to_say(f, experts, level));
    let q = |n: &str| format!("\"{n}\"");
    let from = |n: &str| match rows.get(n) {
        Some((t, a, b)) => format!("{{\"tensor\": {}, \"rows\": [{a}, {b}]}}", q(t)),
        None => read_from(n, &d, &dims, f32, quantized).unwrap_or_else(|| q(Pack35::saved(n))),
    };
    let linear = |(p, own): &(Pack35, Own)| {
        let names = p.parts.iter().map(|x| q(Pack35::saved(&x.0))).collect::<Vec<_>>().join(", ");
        let froms = p.parts.iter().map(|x| from(&x.0)).collect::<Vec<_>>().join(", ");
        let layout = own.layout(level, &parts).map_or(String::new(), |l| format!(", \"layout\": {}", q(l.name())));
        format!("{{\"linear\": [{names}], \"from\": [{froms}]{layout}}}")
    };
    // (`walk` gives a tensor F32 where every save keeps it so: `kept_wide`)
    let cast = |t: &Tensor35| f32(&t.name) && !form.f32_kept && t.dtype != "F32";
    let copy = |t: &Tensor35| format!("{{\"copy\": {}{}}}", q(&t.name), if cast(t) { ", \"cast\": \"BF16\"" } else { "" });
    // (a matrix of a part at penguin at a lossy level: the release's tensors it is read from, as they are, each once, which the loader packs lossless: `dynamic::host_pack`)
    let whole = |own: &Own| own.layout(level, &parts) == Some(Layout::Tiered);
    let kept_whole = |g: &Group| {
        let mut names: Vec<&str> = Vec::new();
        for (n, _) in g.packs.iter().filter(|x| whole(&x.1)).flat_map(|(p, _)| &p.parts).filter(|x| x.0 != crate::weights::ZERO_ROWS) {
            let n = crate::parts::tensor_of(n);
            if !names.contains(&n) {
                names.push(n);
            }
        }
        let cast = |n: &str| if f32(n) && !form.f32_kept { ", \"cast\": \"BF16\"" } else { "" };
        names.iter().map(|n| format!("{{\"copy\": {}{}}}", q(n), cast(n))).collect::<Vec<_>>()
    };
    // (from an export, the routed experts are its: after everything else, each block's experts then its rotation's signs)
    let packs = |g: &Group| g.packs.iter().filter(|(_, own)| !whole(own) && (!export || matches!(own, Own::Rest(_)))).map(linear).collect::<Vec<_>>();
    let copies = |g: &Group| kept_whole(g).into_iter().chain(g.kept.iter().map(copy)).collect::<Vec<_>>();
    let mut puts: Vec<String> = if form.by_layer {
        groups.iter().flat_map(|g| packs(g).into_iter().chain(copies(g))).collect()
    } else {
        groups.iter().flat_map(packs).chain(groups.iter().flat_map(copies)).collect()
    };
    if export {
        let experts: Vec<(&Pack35, usize, usize, bool)> = groups
            .iter()
            .flat_map(|g| g.packs.iter())
            .filter_map(|(p, own)| match *own {
                Own::Expert { moe, expert, down, .. } => Some((p, moe, expert, down)),
                Own::Rest(_) => None,
            })
            .collect();
        for (i, &(p, k, e, down)) in experts.iter().enumerate() {
            let matrix = if down { "downT" } else { "up" };
            puts.push(format!("{{\"codebook\": {}, \"layer\": {k}, \"expert\": {e}, \"matrix\": \"{matrix}\"}}", q(&p.key)));
            if experts.get(i + 1).is_none_or(|x| x.1 != k) {
                let module = p.key.split(".experts.").next().unwrap_or(&p.key);
                puts.push(format!("{{\"signs\": {}, \"layer\": {k}}}", q(&format!("{module}.glyd_rot_signs"))));
            }
        }
    }
    let said = said.map_or(String::new(), |s| format!(", {}: {}", q(crate::parts::SAID), q(&s)));
    Ok(format!("{{\"puts\": [{}]{said}}}", puts.join(", ")))
}

/// The save plan of the level `level` for the model in `dir` (`plan`, from its description), where the support table's row of its family says how the packer
/// saves it (`support::Saves`); else none (the GPU library's own plan, which knows no such model: its refusal says so). A config the description builder
/// refuses, or a kind the plan does not save, is an error that says why. `config`: the directory's config.json parsed once. Where there is none, or its keys do
/// not parse, there is no plan, but for a GLM-5.3-Flash release's (its names tell it): `glm`, its error, which names the key.
pub(crate) fn level_plan(dir: &Path, level: Layout, config: Option<&ModelConfig>, glm: Option<Error>) -> Result<Option<String>> {
    level_plan_by(dir, level, config, glm, None)
}

/// `level_plan` with the model's parts at the levels `table` gives them (None: the family's, `Parts::of`).
pub(crate) fn level_plan_by(dir: &Path, level: Layout, config: Option<&ModelConfig>, glm: Option<Error>, table: Option<Parts>) -> Result<Option<String>> {
    let Some(c) = config else { return glm.map_or(Ok(None), Err) };
    let Some(form) = saves_of(c) else { return Ok(None) };
    let label = dir.join("config.json").display().to_string();
    // (the checkpoint's own form of its experts, by its index: a tensor an expert's matrix, or each layer's experts stacked)
    let (held, _) = crate::runtime::describe::describe_dir_of(dir, c)?;
    let ck = io(Checkpoint::open(dir))?;
    // (a release stored in a form the packer's reader does not take, which reads bf16 and FP8 with one grid of scales under `X.weight_scale_inv`: a
    // matrix of 4-bit codes, or FP8 scales that start again at each shard of a matrix. The executor's loader dequantises both as it reads them, so the
    // release runs as it is; a save of it is refused here, by name, before anything is written. A stack of experts in 4-bit codes with a byte's scale
    // a run of 32, Ergo's MXFP4 release's, the reader does take, an expert's rows at a time: `read_from`)
    let stored = held.stored();
    let unsaved = stored.scales.keys().filter(|n| stored.quantized(&ck, n)).find_map(|n| match ck.get(n).map(|(_, t)| (t.dtype.as_str(), t.shape.len())) {
        Some(("U8", 3)) => None,
        Some(("U8", _)) => Some(format!("{n} is stored as packed 4-bit codes with its scales {}", stored.scales[n])),
        _ if stored.restarts(&ck, n) => Some(format!("{n} is stored in FP8 with block scales that start again at each of its {} shards", stored.shards[n])),
        _ => None,
    });
    if let Some(what) = unsaved {
        return err(format!(
            "{label}: {what}, a stored form the packer does not save from yet (the release runs as it is: its weights are read and packed at the level as it loads)"
        ));
    }
    let f32 = |n: &str| ck.get(n).is_some_and(|(_, t)| t.dtype == "F32");
    let shape = |n: &str| ck.get(n).map(|(_, t)| t.shape.iter().map(|&x| x as usize).collect());
    let quantized = |n: &str| stored.quantized(&ck, n);
    planned(c, level, &form, Some(&held), &f32, &shape, &quantized, false, table).map(Some).map_err(|e| e.context(&label))
}

/// Each matrix a save of the release in `dir` at `level` packs, by its tensor's name, with the layout it is packed in, which the loader holds it in too: what a
/// reference of the packed model reads in the place of the release's values (`logits::ref_head_at`). None where no plan of the level packs the family.
#[cfg(feature = "dev")]
pub(crate) fn packed_layouts(dir: &Path, level: Layout) -> Result<std::collections::BTreeMap<String, Layout>> {
    let Some(text) = level_plan(dir, level, Some(&ModelConfig::load(dir)?), None)? else { return Ok(Default::default()) };
    let plan = glyd_gpu::json::parse(&text).map_err(|e| Error(format!("the save plan: {e}")))?;
    let mut out = std::collections::BTreeMap::new();
    for put in plan.get("puts").and_then(|p| p.as_array()).unwrap_or_default() {
        let own = match put.get("layout").and_then(|x| x.as_str()) {
            Some(name) => Layout::by_name(name).ok_or_else(|| Error(format!("the save plan: a layout {name:?}")))?,
            None => level,
        };
        for m in put.get("linear").and_then(|x| x.as_array()).unwrap_or_default() {
            out.extend(m.as_str().map(|m| (format!("{m}.weight"), own)));
        }
    }
    Ok(out)
}

/// The plan `run_of` saves the release in `dir` by at `layout`: the level's plan where the family's row makes one, else the plain layouts' (the same choice).
fn plan_of(dir: &Path, layout: Layout, config: Option<&ModelConfig>) -> Result<String> {
    let level = matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4 | Layout::Int4H | Layout::Int3)
        || (layout == Layout::Tiered && config.and_then(saves_of).is_some_and(|s| s.penguin));
    match if level { level_plan(dir, layout, config, None)? } else { None } {
        Some(plan) => Ok(plan),
        None => plain_level_plan(dir, layout, config, None),
    }
}

/// What a save an earlier glyd made holds otherwise than one made now would (`lacks`), by the tensors' names in the plan's order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Behind {
    /// Kept by a save made now, and not in this one.
    pub gone: Vec<String>,
    /// Kept by a save made now in fp32 as the release holds them, and in this one rounded to bf16 (`kept_wide`: a router's choice bias).
    pub rounded: Vec<String>,
}

impl Behind {
    pub fn is_empty(&self) -> bool {
        self.gone.is_empty() && self.rounded.is_empty()
    }
}

/// The tensors a save of the release `source` made now at `layout` would keep as they are (its plan's copies) that the save in `kept` does not hold, or
/// holds rounded: a save an earlier glyd made of a model whose vision tower it did not yet read holds the text model alone, and the model then answers
/// text alone from it for ever; one of a model whose routers have a choice bias in fp32 holds it in bf16, and chooses other experts for ever. None for a
/// save this glyd made. An error where the plan cannot be made (the release's files are not all here) or the save cannot be read: then it cannot be told.
pub fn lacks(source: &Source, config: Option<&ModelConfig>, kept: &Path, layout: Layout) -> Result<Behind> {
    let plan = glyd_gpu::json::parse(&plan_of(&source.dir, layout, config)?).map_err(|e| Error(format!("the save plan: {e}")))?;
    let have = io(Checkpoint::open(kept))?;
    let puts = plan.get("puts").and_then(glyd_gpu::json::Value::as_array).ok_or_else(|| Error("the save plan has no puts".into()))?;
    // (a draft head's: a copy made before its head was kept runs as it did, without one, and is not made again for it)
    let head: std::collections::BTreeSet<String> = match config {
        Some(c) => crate::runtime::describe::describe_dir_of(&source.dir, c)?
            .0
            .mtp
            .iter()
            .flat_map(|(blocks, own)| blocks.iter().flatten().chain(own))
            .flat_map(|(_, s)| s.names())
            .collect(),
        None => Default::default(),
    };
    let release = io(Checkpoint::open(&source.dir))?;
    let is = |c: &Checkpoint, n: &str, dtype: &str| c.get(n).is_some_and(|(_, t)| t.dtype == dtype);
    let mut behind = Behind::default();
    for p in puts {
        let Some(n) = p.get("copy").and_then(glyd_gpu::json::Value::as_str) else { continue };
        if have.get(n).is_none() {
            if !head.contains(n) {
                behind.gone.push(n.to_string());
            }
        } else if p.get("cast").is_none() && is(&release, n, "F32") && is(&have, n, "BF16") {
            behind.rounded.push(n.to_string());
        }
    }
    Ok(behind)
}

/// What the routers' choice biases of a save are left with (`rounded_biases`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rounded {
    /// The layers whose bias lost its differences, of the layers with one.
    pub layers: usize,
    pub of: usize,
    /// The most values any of those layers has left, for its experts.
    pub values: usize,
    pub experts: usize,
}

/// The most values a bias in bf16 has left of its experts' for it to have lost its differences (`lost`): one to this many experts.
const LEFT_OF: usize = 8;

/// Whether a router's choice bias held in bf16 (`words`) lost its experts' differences when it was rounded: an eighth as many values as experts or fewer, where
/// the values are so large that bf16's step at the largest is a 64th or more (from 2 on). A bias of small values keeps the differences that count in bf16, and
/// one that a release holds in bf16 with a value all its experts share (0.03125) lost none here.
fn lost(words: &[u16]) -> bool {
    let largest = words.iter().map(|w| f32::from_bits(((w & 0x7fff) as u32) << 16)).fold(0f32, f32::max);
    let values: std::collections::BTreeSet<u16> = words.iter().copied().collect();
    largest >= 2.0 && values.len() * LEFT_OF <= words.len()
}

/// The routers whose choice bias the save in `dir` (its config.json parsed: `c`) holds rounded so far that its differences are lost, where there is one: packs
/// made up to v0.43.0 of a release that holds the bias in fp32 (`kept_wide`). None for any other directory, a release's own too.
pub fn rounded_biases(dir: &Path, c: &ModelConfig) -> Option<Rounded> {
    if !dir.join("glyd.json").exists() {
        return None;
    }
    let (d, _) = crate::runtime::describe::describe_dir_of(dir, c).ok()?;
    let ck = Checkpoint::open(dir).ok()?;
    let mut r = Rounded { layers: 0, of: 0, values: 0, experts: 0 };
    for n in d.blocks.iter().flatten().filter(|(role, _)| kept_wide(role)).flat_map(|(_, s)| s.names()) {
        r.of += 1;
        if ck.get(&n).is_none_or(|(_, t)| t.dtype != "BF16") {
            continue;
        }
        let words: Vec<u16> = ck.read(&n).ok()?.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect();
        if lost(&words) {
            r.layers += 1;
            r.values = r.values.max(words.iter().collect::<std::collections::BTreeSet<_>>().len());
            r.experts = r.experts.max(words.len());
        }
    }
    (r.layers > 0).then_some(r)
}

/// How the packer saves the model of config `c`: its family's row's `saves` (src/support.rs), where it has one.
fn saves_of(c: &ModelConfig) -> Option<Saves> {
    c.family().and_then(|f| crate::support::row(f).saves)
}

/// The layouts of the lossless saves no level's plan covers (`plain_plan`): the tiered one where the family's row does not save penguin as a glyd-v7
/// directory (glyd-v4), the 12-bit one (glyd-v3) and the compact one (glyd-v6).
fn plain(layout: Layout) -> bool {
    matches!(layout, Layout::Tiered | Layout::Twelve | Layout::Compact)
}

/// Why the packer makes no lossless save in the tiered layout of the release in `dir` (its config.json parsed once: `c`), of a family whose penguin is
/// such a save packed once into the cache (`Saves::plain` and not `Saves::penguin`: the described layers' row): `plain_level_plan`'s refusal, in its
/// words (experts stacked in one tensor a layer, a matrix stored turned or interleaved, a tensor of another type than bf16 where the save holds the
/// release's bf16), or that the save would not be read: a release with routed experts, a tensor an expert, which the packer saves and the row's loader
/// does not read (`EXPERTS_READ_AS_STORED`; Unlimited OCR's). Such a release's penguin is its own files, read as stored by its loader, which packs each
/// matrix as it loads (`cli::level_dir`). None where the run reads the packer's save, or the family's penguin is no such save.
pub(crate) fn tiered_unsaved(dir: &Path, c: &ModelConfig) -> Option<String> {
    let form = saves_of(c)?;
    if !form.plain || form.penguin {
        return None;
    }
    if let Err(e) = plain_level_plan(dir, Layout::Tiered, Some(c), None) {
        return Some(e.msg);
    }
    // (routed experts a tensor each, which the packer does save: the loader of this row reads a release's experts at the lossless level from its own
    // tensors and from no save, `dynamic::experts`, so a run from the save ended at the first expert it asked for)
    let (d, _) = crate::runtime::describe::describe_dir_of(dir, c).ok()?;
    d.desc
        .blocks
        .iter()
        .any(|b| matches!(&b.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(_))))
        .then(|| EXPERTS_READ_AS_STORED.to_string())
}

/// The save plan of the model in `dir` in a layout no level's plan covers (`plain`), where the support table's row of its family says the packer makes these
/// saves (`support::Saves::plain`: its loader reads them as its source); refused in words where it makes none, or the layout is another. `config`: the directory's config.json parsed once (`glm`:
/// where it does not parse, a GLM-5.3-Flash release's error, which names the key: `level_plan`).
fn plain_level_plan(dir: &Path, layout: Layout, config: Option<&ModelConfig>, glm: Option<Error>) -> Result<String> {
    let label = dir.join("config.json").display().to_string();
    let Some(c) = config else {
        return Err(glm.unwrap_or_else(|| Error(format!("{label}: a config.json the engine does not read, which no save is made from"))));
    };
    let row = c.family().map(crate::support::row).ok_or_else(|| Error(format!("{label}: a {} model, which no row of the support table runs", c.arch)))?;
    let Some(form) = row.saves else {
        return err(format!("{label}: the packer saves no level of {} (its penguin is the release's own files, read as stored)", row.name));
    };
    if !form.plain {
        let penguin = if form.penguin { "a glyd-v7 save in the tiered layout" } else { "the release's own files, read as stored" };
        return err(format!("{label}: the packer saves {} in the {} layout at no level (its penguin is {penguin})", row.name, layout.name()));
    }
    if !plain(layout) {
        return err(format!("{label}: a save in the {} layout is made from a plan of its level's (glyd-engine pack MODEL OUT --layout LEVEL)", layout.name()));
    }
    let (d, _) = crate::runtime::describe::describe_dir_of(dir, c)?;
    let ck = io(Checkpoint::open(dir))?;
    let info = |n: &str| ck.get(n).map(|(_, t)| (t.dtype.clone(), t.shape.iter().map(|&x| x as usize).collect::<Vec<_>>()));
    // (the embedding the engine packs beside a save of a row whose penguin is not a glyd-v7 one (`run_of`): of a shape the layout takes, before anything
    // is written)
    if !form.penguin {
        if let Some((_, [rows, cols])) = info(&d.embed).as_ref().map(|(t, s)| (t, &s[..])) {
            if !rows.is_multiple_of(64) || !cols.is_multiple_of(16) {
                return err(format!("{label}: the embedding is {rows} x {cols}: this layout does not take that shape"));
            }
        }
    }
    plain_plan(c, &d, &info).map_err(|e| e.context(&label))
}

/// The plan of a lossless save in a layout no level's plan covers (`plain`) of the model `d` of config `c`, from its description: its blocks' roles, in the
/// order and form these saves have had, the order of the modules of transformers' model. The embedding first (saved as it is; after every pack where its
/// width is not a multiple of 128): the engine packs it beside the save (`engine.safetensors`). Then each layer's blocks in turn: a block's products of one
/// matrix where its roles name them, each packed, and its products of several (q, k and v; gate and up) after them, each one pack where every member is
/// packed and all or none have a bias, else each member on its own; a block of routed experts' matrices expert by expert. The head after the layers where
/// it is a matrix of its own the library packs. Then every tensor kept as it is: each block's own tensors and the matrices the library does not pack (each
/// with its bias), in its roles' order, then the layer's norms; the final norm; the model's other roles; the tensors of a vision tower of stages
/// (`Described::tower`); the head where the library does not pack it (the embedding's where it is tied). A product's bias is saved with its pack. Every tensor it reads is bf16 as the checkpoint holds it: these saves are the
/// release's weights exactly. Refused in words: a block of a kind with no products of this form, a matrix stored transposed or interleaved, experts stacked
/// in one tensor, a routed expert's matrix the library does not pack. `info`: each tensor's dtype and shape as the checkpoint holds it.
fn plain_plan(c: &ModelConfig, d: &Described, info: &dyn Fn(&str) -> Option<(String, Vec<usize>)>) -> Result<String> {
    if d.experts_stacked() {
        return err(STACKED_NOT_SAVED);
    }
    let layers = c.layers().ok_or_else(|| Error("config.json: no num_hidden_layers, and no list of its layers to count".into()))?;
    let nb = d.desc.blocks.len();
    if layers == 0 || !nb.is_multiple_of(layers) || d.blocks.len() != nb {
        return err(format!("{nb} blocks ({} with roles) over {layers} layers", d.blocks.len()));
    }
    let per = nb / layers;
    let q = |n: &str| format!("\"{n}\"");
    let held = |n: &str| -> Result<Vec<usize>> {
        match info(n) {
            Some((t, s)) if t == "BF16" => Ok(s),
            Some((t, _)) => err(format!("{n}: {t}, where glyd packs a bf16 checkpoint")),
            None => err(format!("no {n} in the checkpoint")),
        }
    };
    // (glyd-gpu's `packable`: a bf16 matrix of rows a multiple of 64 and columns of 16)
    let packable = |n: &str| -> Result<bool> { Ok(matches!(held(n)?[..], [r, k] if r > 0 && r.is_multiple_of(64) && k.is_multiple_of(16))) };
    let module = |n: &str| Pack35::saved(n).to_string();
    let linear = |members: &[String]| {
        let names = members.iter().map(|m| q(&module(m))).collect::<Vec<_>>().join(", ");
        format!("{{\"linear\": [{names}], \"from\": [{names}]}}")
    };
    let copy = |n: &str| -> Result<String> {
        held(n)?;
        Ok(format!("{{\"copy\": {}}}", q(n)))
    };
    let tensors = |r: &str, s: &Of| -> Result<Vec<String>> {
        match s {
            Of::Tensor(n) | Of::RowsOf(n, _) => Ok(vec![n.clone()]),
            Of::Rows(v) => Ok(v.clone()),
            Of::Experts(v) => Ok(v.iter().flatten().cloned().collect()),
            Of::Transposed(n) | Of::Deinterleaved(n) => {
                err(format!("{r}: {n} is stored transposed or interleaved, which a save of the release's weights in this layout does not hold"))
            }
        }
    };
    let (mut puts, mut rest) = (Vec::new(), Vec::new());
    // (the embedding as it is, first where its width is a multiple of 128 (transformers' GEmbedding), else first of the tensors kept)
    let embed = held(&d.embed)?;
    if embed.len() == 2 && embed[1].is_multiple_of(128) {
        puts.push(copy(&d.embed)?);
    } else {
        rest.push(copy(&d.embed)?);
    }
    for l in 0..layers {
        let mut norms = Vec::new();
        for b in l * per..(l + 1) * per {
            let (blk, roles) = (&d.desc.blocks[b], &d.blocks[b]);
            let products = blk.body.products().ok_or_else(|| Error(format!("block {b}: {:?}, a kind no save of this packer holds", blk.body)))?;
            let role = |r: &str| roles.iter().find(|(x, _)| x == r).map(|(_, s)| s);
            let product = |r: &str| products.iter().position(|p| p.contains(&r));
            let bias = |r: &str| role(&format!("{r}_bias"));
            // (each product's members the block has, a tensor once: roles cut from one stored matrix's rows are that matrix)
            let members = |k: usize| -> Result<Vec<String>> {
                let mut v = Vec::new();
                for r in products[k] {
                    if let Some(s) = role(r) {
                        v.extend(tensors(r, s)?);
                    }
                }
                v.dedup();
                Ok(v)
            };
            // (a product of several members runs as one where each is packed and all or none have a bias)
            let mut merged = vec![false; products.len()];
            for (k, p) in products.iter().enumerate() {
                let m = members(k)?;
                let with = p.iter().filter(|r| role(r).is_some()).map(|r| bias(r).is_some()).collect::<Vec<_>>();
                merged[k] =
                    m.len() > 1 && m.iter().map(|n| packable(n)).collect::<Result<Vec<_>>>()?.iter().all(|&x| x) && with.windows(2).all(|w| w[0] == w[1]);
            }
            let (mut experts_done, mut done) = (false, std::collections::HashSet::new());
            for (r, src) in roles {
                if matches!(r.as_str(), "norm_in" | "norm_out") {
                    for n in tensors(r, src)? {
                        norms.push(copy(&n)?);
                    }
                    continue;
                }
                // (a product's bias: with its pack, or after its matrix where that is kept)
                if r.strip_suffix("_bias").is_some_and(|x| product(x).is_some()) {
                    continue;
                }
                if r.starts_with("experts_") && matches!(blk.body, crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(_))) {
                    if std::mem::replace(&mut experts_done, true) {
                        continue;
                    }
                    // (every routed expert's matrices, expert by expert, each role's in its order)
                    let each: Vec<&Vec<Vec<String>>> = roles
                        .iter()
                        .filter(|(x, _)| x.starts_with("experts_"))
                        .map(|(x, s)| match s {
                            Of::Experts(v) => Ok(v),
                            other => err(format!("block {b}: the experts' role {x} is {other:?}, where a tensor an expert is")),
                        })
                        .collect::<Result<_>>()?;
                    for e in 0..each.first().map_or(0, |v| v.len()) {
                        for v in &each {
                            let m = v.get(e).ok_or_else(|| Error(format!("block {b}: an expert role of fewer experts than another")))?;
                            for n in m {
                                if !packable(n)? {
                                    return err(format!("{n}: a routed expert's matrix the library does not pack"));
                                }
                            }
                            puts.push(linear(m));
                        }
                    }
                    continue;
                }
                match product(r) {
                    Some(k) if merged[k] => {}
                    Some(_) => {
                        // (each member on its own; a matrix several roles are cut from once)
                        for n in tensors(r, src)?.into_iter().filter(|n| done.insert(n.clone())) {
                            if packable(&n)? {
                                puts.push(linear(std::slice::from_ref(&n)));
                            } else {
                                rest.push(copy(&n)?);
                                if let Some(s) = bias(r) {
                                    for x in tensors(r, s)? {
                                        rest.push(copy(&x)?);
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        for n in tensors(r, src)? {
                            rest.push(copy(&n)?);
                        }
                    }
                }
            }
            for k in (0..products.len()).filter(|&k| merged[k]) {
                puts.push(linear(&members(k)?));
            }
        }
        rest.append(&mut norms);
    }
    if !d.final_norm.is_empty() {
        rest.push(copy(&d.final_norm)?);
    }
    for (r, src) in &d.extra {
        for n in tensors(r, src)? {
            rest.push(copy(&n)?);
        }
    }
    // (a vision tower of stages, or the Qwen-VL tower: its tensors as they are, which the tower reads from the save for each image)
    if let (true, Some(v)) = (d.tower.is_some() || d.desc.vision.is_some(), &d.vision) {
        for (r, src) in v.own.iter().chain(v.blocks.iter().flatten()) {
            for n in tensors(r, src)? {
                rest.push(copy(&n)?);
            }
        }
    }
    match &d.head {
        Some(h) if packable(h)? => puts.push(linear(std::slice::from_ref(h))),
        Some(h) => rest.push(copy(h)?),
        // (tied: the head is the embedding, saved under the head's name where the library does not pack it)
        None if !packable(&d.embed)? => rest.push(format!("{{\"copy\": \"lm_head.weight\", \"from\": {}}}", q(&d.embed))),
        None => {}
    }
    puts.append(&mut rest);
    Ok(format!("{{\"puts\": [{}]}}", puts.join(", ")))
}

pub fn run(model: &str, out: &Path, threads: usize, layout: Layout) -> Result<()> {
    run_with(model, out, threads, layout, false)
}

/// `run`, saying nothing where `quiet` (a caller with a bar of its own).
pub fn run_with(model: &str, out: &Path, threads: usize, layout: Layout, quiet: bool) -> Result<()> {
    let source = io(Source::find(model))?;
    let (config, glm) = match ModelConfig::load_or_name(&source.dir) {
        Ok(c) => (Some(c), None),
        Err((e, family)) => (None, (family == Some(Family::Glm)).then_some(e)),
    };
    run_of(&source, config.as_ref(), glm, out, threads, layout, quiet)
}

/// `run_with` of the model `source`, its config.json parsed once (`config`; `glm`: where its keys do not parse, a GLM-5.3-Flash release's error: `level_plan`).
pub fn run_of(source: &Source, config: Option<&ModelConfig>, glm: Option<Error>, out: &Path, threads: usize, layout: Layout, quiet: bool) -> Result<()> {
    run_by(source, config, glm, out, threads, layout, quiet, &|plan| plan, None, None)
}

/// `run_of` with the model's parts at the levels `table` gives them, where the plan has them at others than the family's (`LoadPlan::rest`).
pub fn run_by_table(source: &Source, config: &ModelConfig, out: &Path, threads: usize, layout: Layout, table: Option<Parts>) -> Result<()> {
    run_by(source, Some(config), None, out, threads, layout, true, &|plan| plan, None, table)
}

/// The bytes a save of the release in `dir` at the block level `level` by its plan `plan` writes for its packs and the tensors it keeps, and the release's files it takes over whole with their bytes.
fn disk_of(dir: &Path, plan: &str, level: Layout) -> Result<(f64, Vec<std::path::PathBuf>, u64)> {
    let ck = io(Checkpoint::open(dir))?;
    let bytes = |p: &save::PackOf| (p.rows * p.cols) as f64 * crate::plan::sizing::bits(p.layout.unwrap_or(level)) / 8.0;
    let packs: f64 = io(save::Packs::of(plan, &ck))?.all().iter().map(bytes).sum();
    let (files, whole, copies) = io(save::kept_bytes(plan, &ck))?;
    Ok((packs + copies as f64, files, whole))
}

/// What a save of the release in `dir` (config.json `c`) at the block level `level` takes on a disk, before one is asked for (`fit`'s note): the bytes it writes, and those of the release's
/// files that a save on the release's own disk shares with it and one on another disk copies. None where the packer makes no such save.
pub fn disk_bytes(dir: &Path, c: &ModelConfig, level: Layout, table: Option<Parts>) -> Option<(u64, u64)> {
    if !matches!(level, Layout::Int6 | Layout::Int5 | Layout::Int4) {
        return None;
    }
    let plan = level_plan_by(dir, level, Some(c), None, table).ok()??;
    let (own, files, whole) = disk_of(dir, &plan, level).ok()?;
    // (only a row that is packed where it is asked takes files over: any other save writes all it keeps)
    let link = saves_of(c).is_some_and(|s| s.asked) && !files.is_empty();
    Some(if link { (own as u64, whole) } else { (own as u64 + whole, 0) })
}

/// What the save of `source` at the block level `level` by its plan `plan` takes on the disk of `out`, in words, or refused where the disk has no room for it: its packs and the tensors it
/// keeps, and the release's files it takes over whole (`support::Saves::asked`), which take none where the two directories are on one file system. Makes `out`.
pub(crate) fn disk_words(source: &Source, plan: &str, level: Layout, link: bool, out: &Path) -> Result<String> {
    let (own, files, whole) = disk_of(&source.dir, plan, level)?;
    io(std::fs::create_dir_all(out))?;
    // (asked of the file system itself: a second name for one of the files, taken away again)
    let probe = out.join("glyd-shares-a-file");
    let shares = link && files.first().is_some_and(|f| std::fs::canonicalize(f).and_then(|f| std::fs::hard_link(f, &probe)).is_ok());
    if shares {
        io(std::fs::remove_file(&probe))?;
    }
    let gb = |b: f64| format!("{:.1} GB", b / 1e9);
    let written = own + if shares { 0.0 } else { whole as f64 };
    let label = out.display();
    // (what the shards' headers and the few tensors a save adds take is under a hundredth)
    if let Some(free) = crate::hub::disk_free(out).filter(|&f| (f as f64) < 1.01 * written) {
        return err(format!("{label}: the save writes {}, and its disk has {} free", gb(written), gb(free as f64)));
    }
    // (a save that takes no file over writes all it keeps, whichever files that is of)
    Ok(match (if link { files.len() } else { 0 }, shares) {
        (0, _) => format!("{label}: the save writes {}", gb(written)),
        (n, true) => format!("{label}: the save writes {}; {n} files of the release, {}, are shared with it, not copied", gb(written), gb(whole as f64)),
        (n, false) => format!("{label}: the save writes {}, {} of it {n} files of the release copied (it is on another disk)", gb(written), gb(whole as f64)),
    })
}

/// `run_of` at a block level with the codes `codes` makes as it goes (src/calibrate.rs).
pub(crate) fn run_with_codes(
    source: &Source,
    config: &ModelConfig,
    out: &Path,
    threads: usize,
    layout: Layout,
    codes: &dyn save::Codes,
    table: Option<Parts>,
) -> Result<()> {
    run_by(source, Some(config), None, out, threads, layout, true, &|plan| plan, Some(codes), table)
}

/// `run` with the model's parts at the levels `table` gives them (`glyd pack --parts`).
pub(crate) fn run_in_parts(model: &str, out: &Path, threads: usize, layout: Layout, table: Parts) -> Result<()> {
    let source = io(Source::find(model))?;
    let config = ModelConfig::load(&source.dir)?;
    same_parts(out, &config, layout, table)?;
    run_by(&source, Some(&config), None, out, threads, layout, false, &|plan| plan, None, Some(table))
}

/// Refuses the directory `out` where it holds a save whose parts are at other levels than `table`'s: a pack that is there is kept as it is, and this one would not be what was asked for.
pub(crate) fn same_parts(out: &Path, c: &ModelConfig, level: Layout, table: Parts) -> Result<()> {
    let Some((have, manifest)) = crate::weights::v7_manifest(out)? else { return Ok(()) };
    let held = Parts::of_save(&manifest, have)?.unwrap_or_else(|| Parts::silent_config(c, have));
    if have != level || !held.same_as(&table) {
        return err(format!("{}: a pack whose parts are at other levels ({held}); name another directory", out.display()));
    }
    Ok(())
}

/// A save as an earlier glyd made it of a model whose vision tower it did not read: `run_of` by the plan without the tower's and the projector's tensors.
/// How many it left out.
#[cfg(all(test, feature = "dev"))]
pub(crate) fn run_as_an_earlier(source: &Source, config: &ModelConfig, out: &Path, layout: Layout) -> Result<usize> {
    let left = std::cell::Cell::new(0);
    let text_alone = |plan: String| {
        let puts = glyd_gpu::json::parse(&plan).unwrap();
        let names =
            puts.get("puts").and_then(glyd_gpu::json::Value::as_array).unwrap().iter().filter_map(|p| p.get("copy").and_then(glyd_gpu::json::Value::as_str));
        names.filter(|n| n.contains("vision_tower.") || n.contains("multi_modal_projector.")).fold(plan.clone(), |plan, n| {
            let put = format!(", {{\"copy\": \"{n}\"}}");
            left.set(left.get() + plan.matches(&put).count());
            plan.replace(&put, "")
        })
    };
    run_by(source, Some(config), None, out, 2, layout, true, &text_alone, None, None)?;
    Ok(left.get())
}

/// A save as glyd made it up to v0.43.0 of a model whose routers have a choice bias in fp32: `run_of` by the plan with each of them cast to bf16. How many.
#[cfg(all(test, feature = "dev"))]
pub(crate) fn run_as_rounding(source: &Source, config: &ModelConfig, out: &Path, layout: Layout) -> Result<usize> {
    let cast = std::cell::Cell::new(0);
    let rounding = |plan: String| {
        let end = "e_score_correction_bias\"}";
        cast.set(plan.matches(end).count());
        plan.replace(end, "e_score_correction_bias\", \"cast\": \"BF16\"}")
    };
    run_by(source, Some(config), None, out, 2, layout, true, &rounding, None, None)?;
    Ok(cast.get())
}

/// `run_of`, the save made by its plan as `plan_as` gives it back (the plan itself; a test's, with tensors left out).
#[allow(clippy::too_many_arguments)]
fn run_by(
    source: &Source,
    config: Option<&ModelConfig>,
    glm: Option<Error>,
    out: &Path,
    threads: usize,
    layout: Layout,
    quiet: bool,
    plan_as: &dyn Fn(String) -> String,
    codes: Option<&dyn save::Codes>,
    table: Option<Parts>,
) -> Result<()> {
    // (a level the family's row does not run is refused in `run`'s words: a save of it no level reads)
    let row = config.and_then(ModelConfig::family).map(crate::support::row);
    if let Some(r) = row.and_then(|s| s.pack_refusal(layout, &source.repo, &crate::levels::short_name(&source.repo))) {
        return err(r.to_string());
    }
    // (penguin of a family whose row says so, a Gemma 4 model's and a plain dense one's, is a glyd-v7 save too: the executor reads its packs as saved)
    let saved_penguin = config.and_then(saves_of).is_some_and(|s| s.penguin);
    let t0 = Instant::now();
    let mut have = out.join("glyd.json").exists();
    if have && crate::weights::earlier_format(out).is_some() {
        // (a directory of the tiered layout of glyd 0.27 and before, which the library no longer reads: the packs of this tool are made again; its KV tables and any other file stay)
        if !quiet {
            eprintln!("{}: {}: packing it again", out.display(), crate::weights::EARLIER_FORMAT);
        }
        for e in io(std::fs::read_dir(out))? {
            let name = io(e)?.file_name().to_string_lossy().into_owned();
            if name == "glyd.json"
                || name == "engine.safetensors"
                || name == "model.safetensors.index.json"
                || (name.starts_with("model") && name.ends_with(".safetensors"))
            {
                io(std::fs::remove_file(out.join(&name)))?;
            }
        }
        have = false;
    }
    if have {
        if !quiet {
            eprintln!("{}: already packed, keeping its files", out.display());
        }
    } else {
        // (a lossy level of a Qwen3.5 layout's model (dense or with experts), a NemotronH or a GLM-5.3-Flash one: the loader's own packs and tensors, in the
        // checkpoint's names)
        // (and penguin of a Gemma 4 model or a plain dense one: the executor reads the packs as saved, a glyd-v7 directory of level penguin)
        // (`glm` is level_plan's where it makes one: where it makes none, the config parsed or there was no error to say)
        let (planned, glm) =
            if matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4 | Layout::Int4H | Layout::Int3) || (layout == Layout::Tiered && saved_penguin) {
                (level_plan_by(&source.dir, layout, config, glm, table)?, None)
            } else {
                (None, glm)
            };
        // (the other lossless layouts' saves, from the description too, in their own order: `plain_plan`)
        let s = match planned {
            Some(plan) if layout == Layout::Tiered => io(save::save_penguin(source, out, threads, 5 << 30, &plan_as(plan)))?,
            // (a row packed only where it is asked holds tables many times its matrices' size, in files of their own: the save takes those over, not written again)
            Some(plan) => match (codes, config.and_then(saves_of).is_some_and(|s| s.asked)) {
                (None, false) => {
                    let plan = plan_as(plan);
                    if !quiet && matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4) {
                        eprintln!("{}", disk_words(source, &plan, layout, false, out)?);
                    }
                    io(save::save_planned(source, out, threads, 5 << 30, layout, &plan))?
                }
                (codes, link) => {
                    let plan = plan_as(plan);
                    // (a calibration has said it before it loaded the model)
                    if codes.is_none() {
                        let words = disk_words(source, &plan, layout, link, out)?;
                        if !quiet {
                            eprintln!("{words}");
                        }
                    }
                    io(save::save_with(source, out, threads, 5 << 30, layout, &plan, codes, link))?
                }
            },
            None => io(save::save_planned(source, out, threads, 5 << 30, layout, &plan_as(plain_level_plan(&source.dir, layout, config, glm)?)))?,
        };
        if !quiet {
            eprintln!(
                "{}: {} packs checked, {} tensors hashed, {:.2} GB of bf16 read, {} shards ({:.1} s)",
                match layout {
                    Layout::Twelve => "glyd-v3",
                    Layout::Int6 | Layout::Int5 | Layout::Int4 | Layout::Int4H | Layout::Int3 => "glyd-v7",
                    Layout::Tiered if saved_penguin => "glyd-v7",
                    _ => "glyd-v4",
                },
                s.checked,
                s.hashed,
                s.bytes as f64 / 1e9,
                s.shards,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    // (a model recognised from its files, `runtime::generic`: its release's tensors beside the save, which its description is read from again where the save is
    // loaded; the save's own are its packs')
    if config.is_some_and(ModelConfig::recognised) {
        crate::sizes::Table::from_dir(&source.dir).map_err(Error)?.write(&out.join(crate::runtime::generic::SOURCE_TENSORS));
    }
    if matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4 | Layout::Int4H | Layout::Int3) || saved_penguin {
        return Ok(()); // (a glyd-v7 save holds the embedding packed: nothing of the engine's sidecar)
    }
    // the embedding
    let t1 = Instant::now();
    let ck = io(Checkpoint::open(&source.dir))?;
    // (the description's embedding, under the checkpoint's name for it)
    let embed = config.and_then(|c| crate::runtime::describe::describe_config(c).ok()).map_or_else(|| "model.embed_tokens.weight".to_string(), |d| d.embed);
    let (f, t) = ck.get(&embed).ok_or_else(|| Error(format!("no {embed}")))?;
    if t.dtype != "BF16" || t.shape.len() != 2 {
        return err(format!("{embed}: {} {:?}, where a bf16 matrix is wanted", t.dtype, t.shape));
    }
    let (rows, cols) = (t.shape[0] as usize, t.shape[1] as usize);
    if rows % 64 != 0 || cols % 16 != 0 {
        return err(format!("the embedding is {rows} x {cols}: this layout does not take that shape"));
    }
    let mut w = vec![0u16; rows * cols];
    {
        // SAFETY: u16's bytes, as many as its elements take; the file's are little-endian, as the host's.
        let bytes = unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut u8, w.len() * 2) };
        io(f.read_into(t, bytes))?;
    }
    let what = || Error("the embedding decoded to other bits than its weights".into());
    let le = |v: &[i32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    type Bufs<'a> = Vec<(&'a str, &'a str, Vec<u8>)>;
    // (the smallest layout packs the embedding in the smaller of the two, as it does each matrix of the save; the sidecar's metadata says which)
    let packed = match layout {
        Layout::Tiered | Layout::Compact => pack_smallest_checked(&w, rows, cols).ok_or_else(what)?,
        Layout::Int6
        | Layout::Int5
        | Layout::Int4
        | Layout::Int4H
        | Layout::Int3
        | Layout::Int6Row
        | Layout::Int5Row
        | Layout::Int4Row
        | Layout::Cb3Row
        | Layout::Cb2Row
        | Layout::Hummingbird => unreachable!("returned above"),
        Layout::Twelve => Packed::Twelve(pack_twelve_checked(&w, rows, cols).ok_or_else(what)?),
    };
    let (meta, mut bufs, used): (String, Bufs, Layout) = match packed {
        Packed::Tiered(p) => {
            let base = le(&p.block_base);
            (
                format!("{{\"layout\":\"mma\",\"shape\":[{rows},{cols}],\"{}\":[{},{},{}]}}", crate::weights::WORDS_KEY, p.tiers[0], p.tiers[1], p.tiers[2]),
                vec![("embed.glyd_data", "U8", p.data), ("embed.glyd_blocks", "U8", p.blocks), ("embed.glyd_block_base", "I32", base)],
                Layout::Tiered,
            )
        }
        Packed::Twelve(p) => {
            let (exc, base) = (le(&p.exc), le(&p.exc_base));
            (
                format!("{{\"layout\":\"mma12\",\"shape\":[{rows},{cols}],\"hb\":{}}}", p.hb()),
                vec![("embed.glyd_data", "U8", p.data), ("embed.glyd_exc", "I32", exc), ("embed.glyd_exc_base", "I32", base)],
                Layout::Twelve,
            )
        }
    };
    drop(w);
    let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> =
        bufs.iter_mut().map(|(n, d, b)| (*n, *d, vec![b.len() as u64 / if *d == "I32" { 4 } else { 1 }], &b[..])).collect();
    write_safetensors(&out.join("engine.safetensors"), &[("format", "glyd-engine-v1".to_string()), ("embed", meta)], &tensors)?;
    if !quiet {
        eprintln!(
            "embedding {rows} x {cols} packed ({}) and checked ({:.1} s); wrote {}",
            used.name(),
            t1.elapsed().as_secs_f64(),
            out.join("engine.safetensors").display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::glm::ConfigGlm;
    use crate::nemotron::{pack_layout, ConfigNemotronH};
    use crate::qwen35::Config35;
    use glyd_gpu::safetensors::File;

    /// The family's row's form of its saves.
    fn form(f: Family) -> Saves {
        crate::support::row(f).saves.unwrap()
    }

    /// The plan of a family's own lists of its packs and tensors (its reader's, `Config35::packs` and `kept`), to hold the description's to: one linear for
    /// each pack, its parts fused under the first one's name, one copy for each tensor (an F32 one cast).
    fn listed(packs: &[Pack35], kept: &[Tensor35], f32: &dyn Fn(&str) -> bool) -> String {
        let q = |n: &str| format!("\"{n}\"");
        let linear = |p: &Pack35| {
            let names = p.parts.iter().map(|x| q(Pack35::saved(&x.0))).collect::<Vec<_>>().join(", ");
            format!("{{\"linear\": [{names}], \"from\": [{names}]}}")
        };
        let copy = |t: &Tensor35| format!("{{\"copy\": {}{}}}", q(&t.name), if f32(&t.name) { ", \"cast\": \"BF16\"" } else { "" });
        format!("{{\"puts\": [{}]}}", packs.iter().map(linear).chain(kept.iter().map(copy)).collect::<Vec<_>>().join(", "))
    }

    /// The plan of a real config whose checkpoint's tensors (name, dtype, shape) a fixture lists: their dtypes cast as the row says, their shapes where the
    /// description gives none. The model's own puts: a draft head's are `a_draft_head_is_saved_after_the_models_own`'s.
    fn plan_of(text: &str, level: Layout, family: Family, tensors: &[(String, String, Vec<u64>)]) -> String {
        let t: std::collections::HashMap<&str, (&str, Vec<usize>)> =
            tensors.iter().map(|(n, d, s)| (n.as_str(), (d.as_str(), s.iter().map(|&x| x as usize).collect()))).collect();
        let (f32, shape) = (|n: &str| t.get(n).is_some_and(|x| x.0 == "F32"), |n: &str| t.get(n).map(|x| x.1.clone()));
        plan(&ModelConfig::parse(text).unwrap(), level, &Saves { heads: false, ..form(family) }, None, &f32, &shape).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// Nemotron 3's plan with its draft head (an attention and a mixture of 512 experts in a latent, the front in the first, the final norm in the last): the model's own
    /// puts as they are without it, in their order, and every tensor of the head the pinned checkpoint holds once, its matrices in the layouts the model's are in
    /// at the level (at wren its experts four-bit codes, the rest six-bit). A checkpoint without the head: the model's own puts alone.
    #[test]
    fn a_draft_head_is_saved_after_the_models_own() {
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let have = crate::nemotron::tests::tensors();
        let mc = ModelConfig::parse(text).unwrap();
        let shapes: std::collections::HashMap<&str, Vec<usize>> = have.iter().map(|(n, _, s)| (n.as_str(), s.iter().map(|&x| x as usize).collect())).collect();
        let bias = |n: &str| n.ends_with("e_score_correction_bias");
        let puts = |form: &Saves, held: Option<&Described>| -> Vec<String> {
            let p = plan(&mc, Layout::Int4, form, held, &bias, &|n| shapes.get(n).cloned()).unwrap_or_else(|e| panic!("{}", e.msg));
            glyd_gpu::json::parse(&p).unwrap().get("puts").unwrap().as_array().unwrap().iter().map(glyd_gpu::json::to_compact).collect()
        };
        let row = form(Family::NemotronH);
        let (alone, whole) = (puts(&Saves { heads: false, ..row }, None), puts(&row, None));
        let (head, model): (Vec<String>, Vec<String>) = whole.into_iter().partition(|p| p.contains("\"mtp."));
        assert_eq!(model, alone);
        let (packed, kept): (Vec<&String>, Vec<&String>) = head.iter().partition(|p| p.contains("\"linear\""));
        // (q, k and v one pack and o; the two latent projections, the shared expert's two and each expert's two; the front's product. The router and its bias, the
        // blocks' two norms, the front's two and the head's own)
        assert_eq!((packed.len(), kept.len()), (2 + 4 + 2 * 512 + 1, 2 + 2 + 2 + 1), "{kept:?}");
        for p in &packed {
            let own = match (p.contains(".mixer.experts."), p.contains(".down_proj")) {
                (true, true) => Some("i4r"),
                (true, false) => None,
                _ => Some("i6"),
            };
            assert_eq!(p.split_once("\"layout\":").map(|x| x.1.trim_matches([' ', '"', '}'])), own, "{p}");
        }
        let d = crate::runtime::describe::describe_config(&mc).unwrap();
        let names: usize = d.mtp.iter().flat_map(|(b, own)| b.iter().flatten().chain(own)).map(|(_, s)| s.names().len()).sum();
        assert_eq!(names, packed.len() + 2 + kept.len(), "q, k and v are one pack of three");
        let without: std::collections::BTreeSet<String> = d.names().into_iter().filter(|n| !n.starts_with("mtp.")).collect();
        let held = crate::runtime::describe::describe_config_in(&mc, Some(&without)).unwrap();
        assert_eq!((held.mtp_layers, held.desc.mtp.len(), puts(&row, Some(&held))), (1, 0, alone));
    }

    /// A save of a release with its draft head, and one made before the head was kept (the same release, its head's tensors not there): the later one holds every tensor of
    /// the earlier, byte for byte, and the head's beside them; it is described with the head, the earlier one without, and the earlier is not made again for it.
    #[cfg(feature = "dev")]
    #[test]
    fn a_save_made_before_its_draft_head_was_kept_loads_without_one() {
        let root = std::env::temp_dir().join(format!("glyd-pack-head-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (now, before) = (root.join("now"), root.join("before"));
        crate::logits::qwen35_mtp_random(&now).unwrap();
        crate::logits::qwen35_random(&before).unwrap();
        std::fs::copy(now.join("config.json"), before.join("config.json")).unwrap();
        for layout in [Layout::Int6, Layout::Int4] {
            let saved = |src: &Path| {
                let out = src.with_extension(layout.name());
                run_with(src.to_str().unwrap(), &out, 4, layout, true).unwrap();
                (Checkpoint::open(&out).unwrap(), crate::runtime::describe::describe_dir_of(&out, &ModelConfig::load(&out).unwrap()).unwrap().0, out)
            };
            let ((new, with, _), (old, without, kept)) = (saved(&now), saved(&before));
            assert_eq!([(with.mtp_layers, with.desc.mtp.len()), (without.mtp_layers, without.desc.mtp.len())], [(1, 1), (1, 0)], "{layout:?}");
            for n in old.names() {
                assert!(old.read(n).unwrap() == new.read(n).unwrap(), "{layout:?} {n}");
            }
            let more: Vec<&str> = new.names().filter(|n| old.get(n).is_none()).collect();
            assert!(!more.is_empty() && more.iter().all(|n| n.starts_with("mtp.")), "{layout:?} {more:?}");
            let source = Source::find(now.to_str().unwrap()).unwrap();
            assert_eq!(lacks(&source, Some(&ModelConfig::load(&now).unwrap()), &kept, layout).unwrap(), Behind::default(), "{layout:?}");
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// What the engine writes, the crate's reader reads back: names, dtypes, shapes, bytes and the metadata.
    #[test]
    fn safetensors_round_trip() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("t.safetensors");
        let a = vec![1u8, 2, 3, 4, 5];
        let b: Vec<u8> = [7i32, -8, 9].iter().flat_map(|x| x.to_le_bytes()).collect();
        write_safetensors(
            &p,
            &[("format", "x".to_string()), ("meta", "{\"a\":1}".to_string())],
            &[("a", "U8", vec![5], &a[..]), ("b", "I32", vec![3], &b[..])],
        )
        .unwrap();
        let f = File::open(&p).unwrap();
        assert_eq!(f.tensors.len(), 2);
        assert_eq!(f.read(f.get("a").unwrap()).unwrap(), a);
        assert_eq!(f.get("b").unwrap().shape, vec![3]);
        assert_eq!(f.read(f.get("b").unwrap()).unwrap(), b);
        assert!(f.metadata.iter().any(|(k, v)| k == "meta" && v == "{\"a\":1}"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A router's choice bias goes into a lossy save as the release holds it, in fp32, and the model saved chooses the release's experts. The check: the same
    /// value added to every expert's bias changes no choice, so the save of a model whose biases are 47 and a few thousandths gives the logits of the save of
    /// the one whose biases are those thousandths alone, every one to the bit, on the CPU backend, at every lossy level. By the packer's rule up to v0.43.0, the
    /// biases cast to bf16 (planted: `run_as_rounding`), the first is left with one value for its 16 experts and its logits part from the second's, and the
    /// save is told as such (`rounded_biases`, `lacks`); biases of thousandths alone lose nothing that counts and are not.
    #[cfg(feature = "dev")]
    #[test]
    fn a_choice_bias_is_saved_as_the_release_holds_it() {
        use crate::logits::{CpuBackend, Run};
        let dir = std::env::temp_dir().join(format!("glyd-engine-bias-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (far, near) = (dir.join("far"), dir.join("near"));
        crate::nemotron::tests::biased(&far, 47.0);
        crate::nemotron::tests::biased(&near, 0.0);
        let c = ModelConfig::load(&far).unwrap();
        let source = |d: &Path| Source::find(d.to_str().unwrap()).unwrap();
        let logits = |save: &Path| -> Vec<Vec<u32>> {
            let mut run = CpuBackend::saved(save, 16);
            (1..=24u32)
                .map(|t| {
                    run.prefill(&[(t * 37) % c.num("vocab_size").unwrap() as u32]).unwrap();
                    run.logits().unwrap().iter().map(|x| x.to_bits()).collect()
                })
                .collect()
        };
        for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let (now, small, old, old_small) = (dir.join("now"), dir.join("small"), dir.join("old"), dir.join("old-small"));
            run_with(far.to_str().unwrap(), &now, 2, level, true).unwrap();
            run_with(near.to_str().unwrap(), &small, 2, level, true).unwrap();
            assert_eq!(run_as_rounding(&source(&far), &c, &old, level).unwrap(), 3);
            run_as_rounding(&source(&near), &c, &old_small, level).unwrap();
            let (release, saved) = (Checkpoint::open(&far).unwrap(), Checkpoint::open(&now).unwrap());
            for l in [1, 3, 5] {
                let n = format!("backbone.layers.{l}.mixer.gate.e_score_correction_bias");
                assert_eq!((saved.get(&n).unwrap().1.dtype.as_str(), saved.read(&n).unwrap()), ("F32", release.read(&n).unwrap()), "{n}");
            }
            let want = logits(&small);
            assert!(logits(&now) == want, "{}: the save chooses other experts than the release's biases say", level.name());
            let planted = logits(&old);
            assert!(planted != want, "{}: the old rule's save gives the same logits: this check would not have found it", level.name());
            // the save by the old rule is told by what its biases are left with, and as behind the release's; the others are not
            assert_eq!(rounded_biases(&old, &c), Some(Rounded { layers: 3, of: 3, values: 1, experts: 16 }));
            assert_eq!([&now, &small, &old_small, &far].map(|d| rounded_biases(d, &c)), [None; 4]);
            let behind = lacks(&source(&far), Some(&c), &old, level).unwrap();
            assert!(behind.gone.is_empty() && behind.rounded.len() == 3, "{behind:?}");
            assert!(lacks(&source(&far), Some(&c), &now, level).unwrap().is_empty());
            for d in [now, small, old, old_small] {
                std::fs::remove_dir_all(d).unwrap();
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// What is told as a bias that lost its differences: few values for many experts, and large ones. Values that releases hold, in bf16: one that a release
    /// itself holds for every expert (0.03125), and many values, are not.
    #[test]
    fn a_bias_that_lost_its_differences_is_told_by_its_values() {
        let bf = |v: f32| (v.to_bits() >> 16) as u16;
        let of = |n: usize, values: &[f32]| (0..n).map(|e| bf(values[e % values.len()])).collect::<Vec<u16>>();
        for (n, values) in [(128, &[47.0f32][..]), (128, &[42.75, 43.0]), (256, &[-2.5, -2.0, 4.0, 13.0]), (16, &[47.0, 47.25])] {
            assert!(lost(&of(n, values)), "{n} experts, {values:?}");
        }
        let many: Vec<f32> = (0..64).map(|i| 1.0 + i as f32 / 32.0).collect();
        for (n, values) in [(512, &[0.03125f32][..]), (128, &[0.0]), (16, &[47.0, 47.25, 47.5]), (256, &many[..])] {
            assert!(!lost(&of(n, values)), "{n} experts, {values:?}");
        }
        assert!(!lost(&[]));
    }

    /// The Qwen3.5 plan, made from the description, names every pack part and every kept tensor of the dense configs once, in the checkpoint's names, and
    /// nothing of the vision tower or the MTP head: byte for byte the plan of the dense layout's own lists (`Config35::packs` and `kept`, which the packer read
    /// before it read the description), so a dense model's save is the same files it was.
    #[test]
    fn qwen35_plan_lists_what_the_loader_reads() {
        let all = glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_configs.json")).unwrap();
        let have = glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_tensors.json")).unwrap();
        for name in ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.6-27B", "Qwen/Qwen3.8-27B"] {
            let text = glyd_gpu::json::to_compact(all.get(name).unwrap());
            let c = Config35::parse(&text, name, None).unwrap();
            let tensors = have.get(name).and_then(|t| t.as_object());
            let f32 = |n: &str| tensors.is_some_and(|t| t.iter().any(|(k, v)| k == n && v.as_array().unwrap()[0].as_str() == Some("F32")));
            let row = form(Family::Qwen35);
            let mc = ModelConfig::parse(&text).unwrap();
            let made = plan(&mc, Layout::Int6, &Saves { heads: false, ..row }, None, &f32, &|_| None).unwrap();
            assert_eq!(made, listed(&c.packs(), &c.kept(), &f32), "{name}");
            // (the row's own plan: the same puts in the same order, and the draft head's 15 tensors, its matrices at the level: q, k and v one pack, gate and up)
            let whole = glyd_gpu::json::parse(&plan(&mc, Layout::Int6, &row, None, &f32, &|_| None).unwrap()).unwrap();
            let (model, head): (Vec<_>, Vec<_>) =
                whole.get("puts").unwrap().as_array().unwrap().iter().map(glyd_gpu::json::to_compact).partition(|p| !p.contains("\"mtp."));
            let alone = glyd_gpu::json::parse(&made).unwrap();
            assert_eq!(model, alone.get("puts").unwrap().as_array().unwrap().iter().map(glyd_gpu::json::to_compact).collect::<Vec<_>>(), "{name}");
            let packed: Vec<&String> = head.iter().filter(|p| p.contains("\"linear\"")).collect();
            assert_eq!((packed.len(), head.len() - packed.len()), (5, 7), "{name}: {head:?}");
            assert!(packed[4].contains("[\"mtp.fc\"]") && packed[0].contains("mtp.layers.0.self_attn.k_proj"), "{name}: {head:?}");
            let plan = glyd_gpu::json::parse(&made).unwrap();
            let (mut linear, mut copy) = (Vec::new(), Vec::new());
            for it in plan.get("puts").unwrap().as_array().unwrap() {
                match it.get("linear") {
                    Some(l) => {
                        let m: Vec<&str> = l.as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
                        assert_eq!(it.get("from").unwrap(), l, "{name}");
                        linear.extend(m.into_iter().map(String::from));
                    }
                    None => copy.push((it.get("copy").unwrap().as_str().unwrap().to_string(), it.get("cast").is_some())),
                }
            }
            let parts: Vec<String> = c.packs().iter().flat_map(|p| p.parts.iter().map(|x| Pack35::saved(&x.0).to_string())).collect();
            assert_eq!(linear, parts, "{name}");
            let kept: Vec<String> = c.kept().into_iter().map(|t| t.name).collect();
            assert_eq!(copy.iter().map(|c| c.0.clone()).collect::<Vec<_>>(), kept, "{name}");
            let all: std::collections::HashSet<_> = linear.iter().map(|l| format!("{l}.weight")).chain(kept.iter().cloned()).collect();
            assert_eq!(all.len(), linear.len() + kept.len(), "{name}: a tensor twice");
            assert!(all.iter().all(|n| n.starts_with(c.prefix) || n == "lm_head.weight") && !all.iter().any(|n| skipped_name(n)), "{name}");
            if let Some(t) = tensors {
                assert!(all.iter().all(|n| t.iter().any(|(k, _)| k == n)), "{name}: a tensor the checkpoint lacks");
                assert!(copy.iter().filter(|c| c.1).count() > 0, "{name}: no F32 tensor cast");
            }
        }
    }

    /// The Qwen3.5 layout with experts packs by its description (the random case's config and the two releases' of the fixtures): every tensor the description
    /// reads once (its draft head's too, none of the vision tower's), each expert's gate and up as one pack and its down as another, the shared expert's two packs,
    /// the routers and the shared expert's gate copied as saved, and every other matrix and small tensor as the dense layout names them (no MLP's).
    #[test]
    fn the_qwen35_layout_with_experts_packs_by_its_description() {
        let all = glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_configs.json")).unwrap();
        let cases = [
            ("the random case", include_str!("../tests/fixtures/qwen35moe_tiny_config.json").to_string()),
            ("Qwen3.5-35B-A3B", glyd_gpu::json::to_compact(all.get("Qwen/Qwen3.5-35B-A3B").unwrap())),
            ("Qwen3.8-2.4T-A95B", glyd_gpu::json::to_compact(all.get("Qwen/Qwen3.8-2.4T-A95B").unwrap())),
        ];
        for (what, text) in &cases {
            let mc = ModelConfig::parse(text).unwrap();
            let d = crate::runtime::describe::describe_config(&mc).unwrap();
            let plan = glyd_gpu::json::parse(&plan(&mc, Layout::Int6, &form(Family::Qwen35), None, &|_| false, &|_| None).unwrap()).unwrap();
            let (mut linear, mut copy) = (Vec::new(), Vec::new());
            for it in plan.get("puts").unwrap().as_array().unwrap() {
                match it.get("linear") {
                    Some(l) => linear.push(l.as_array().unwrap().iter().map(|x| format!("{}.weight", x.as_str().unwrap())).collect::<Vec<_>>()),
                    None => copy.push(it.get("copy").unwrap().as_str().unwrap().to_string()),
                }
            }
            let named: std::collections::BTreeSet<String> = linear.iter().flatten().chain(&copy).cloned().collect();
            assert_eq!(named.len(), linear.iter().map(Vec::len).sum::<usize>() + copy.len(), "{what}: a tensor twice");
            assert_eq!(named, d.names(), "{what}");
            assert!(!named.iter().any(|n| n.contains(".visual.") || n.contains(".mlp.gate_proj.")), "{what}");
            // (the draft head's layer is one more of them)
            let (e, layers) = (mc.shared.experts(), d.desc.blocks.len() / 2 + d.desc.mtp.len());
            let expert =
                |l: &Vec<String>, tail: &[&str]| l.len() == tail.len() && l.iter().zip(tail).all(|(n, t)| n.contains(".mlp.experts.") && n.ends_with(t));
            let gate_up = linear.iter().filter(|l| expert(l, &[".gate_proj.weight", ".up_proj.weight"])).count();
            let down = linear.iter().filter(|l| expert(l, &[".down_proj.weight"])).count();
            assert_eq!((gate_up, down, e > 0), (layers * e, layers * e, true), "{what}");
            let shared = linear.iter().filter(|l| l[0].contains(".mlp.shared_expert.")).count();
            assert_eq!(shared, 2 * layers, "{what}");
            for tail in [".mlp.gate.weight", ".mlp.shared_expert_gate.weight"] {
                assert_eq!(copy.iter().filter(|n| n.ends_with(tail)).count(), layers, "{what}: {tail}");
            }
        }
    }

    /// The NemotronH plan, made from the description, names every pack part (every expert's two matrices) and every kept tensor of the pinned checkpoint once, in
    /// its names, in the order of the family's own lists (`ConfigNemotronH::packs` and `kept`, which the packer read before), and nothing of the MTP head; none is
    /// cast, its one fp32 class, the routers' choice biases, saved as the release holds it (`kept_wide`).
    #[test]
    fn nemotron_plan_lists_what_the_loader_reads() {
        let c = crate::nemotron::tests::parse();
        let have = crate::nemotron::tests::tensors();
        let text = include_str!("../tests/fixtures/nemotron_h_config.json");
        let plan = glyd_gpu::json::parse(&plan_of(text, Layout::Int5, Family::NemotronH, &have)).unwrap();
        let (mut linear, mut copy) = (Vec::new(), Vec::new());
        for it in plan.get("puts").unwrap().as_array().unwrap() {
            match it.get("linear") {
                Some(l) => {
                    assert_eq!(it.get("from").unwrap(), l);
                    linear.extend(l.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()));
                }
                None => copy.push((it.get("copy").unwrap().as_str().unwrap().to_string(), it.get("cast").is_some())),
            }
        }
        let parts: Vec<String> = c.packs().iter().flat_map(|p| p.parts.iter().map(|x| Pack35::saved(&x.0).to_string())).collect();
        assert_eq!(linear, parts);
        assert_eq!(linear.len(), 40 * 2 + 8 * 4 + 40 * (4 + 1024) + 2);
        assert_eq!(copy.iter().map(|c| c.0.clone()).collect::<Vec<_>>(), c.kept().into_iter().map(|t| t.name).collect::<Vec<_>>());
        assert_eq!(copy.iter().filter(|c| c.0.ends_with("e_score_correction_bias")).count(), 40);
        assert!(copy.iter().all(|c| !c.1), "a tensor of the release's cast");
        // the split by kind of tensor: packed, the matrices (Mamba-2's two a layer, attention's four, a mixture of experts' four and its 512 experts' two, the embedding and the head); kept, the routers
        // (bf16, used in fp32) and everything small: the norms, Mamba-2's convolution, A_log, D, dt_bias and gated norm
        let (packed, kept): (Vec<&str>, Vec<&str>) = (linear.iter().map(String::as_str).collect(), copy.iter().map(|c| c.0.as_str()).collect());
        let count = |names: &[&str], suffix: &str| names.iter().filter(|n| n.ends_with(suffix)).count();
        for (suffix, n) in [
            ("mixer.in_proj", 40),
            ("mixer.out_proj", 40),
            ("mixer.q_proj", 8),
            ("mixer.k_proj", 8),
            ("mixer.v_proj", 8),
            ("mixer.o_proj", 8),
            ("mixer.fc1_latent_proj", 40),
            ("mixer.fc2_latent_proj", 40),
            ("shared_experts.up_proj", 40),
            ("shared_experts.down_proj", 40),
            ("embeddings", 1),
            ("lm_head", 1),
        ] {
            assert_eq!((count(&packed, suffix), count(&kept, &format!("{suffix}.weight"))), (n, 0), "{suffix} packed");
        }
        assert_eq!((count(&packed, ".up_proj") - 40, count(&packed, ".down_proj") - 40), (20_480, 20_480));
        for (suffix, n) in [
            ("mixer.gate.weight", 40),
            ("mixer.gate.e_score_correction_bias", 40),
            ("mixer.A_log", 40),
            ("mixer.D", 40),
            ("mixer.dt_bias", 40),
            ("mixer.conv1d.weight", 40),
            ("mixer.conv1d.bias", 40),
            ("mixer.norm.weight", 40),
            ("norm_f.weight", 1),
        ] {
            assert_eq!((count(&kept, suffix), count(&packed, suffix.trim_end_matches(".weight"))), (n, 0), "{suffix} kept");
        }
        assert_eq!(count(&kept, ".norm.weight") - 40, 88);
        let all: std::collections::HashSet<String> = linear.iter().map(|l| format!("{l}.weight")).chain(copy.iter().map(|c| c.0.clone())).collect();
        assert_eq!(all.len(), linear.len() + copy.len(), "a tensor twice");
        let names: std::collections::HashSet<&str> = have.iter().map(|t| t.0.as_str()).collect();
        assert!(all.iter().all(|n| names.contains(n.as_str()) && !crate::nemotron::skipped(n)), "a tensor the checkpoint lacks, or the MTP head's");
    }

    /// The plan at each level on the pinned checkpoint's config: at kestrel and linnet no linear names a layout (the save's holds every pack, the plan as it was); at wren the 40,960 experts' matrices (112.7 billion
    /// weights) are the save's, four-bit codes, and the other 258 packs (7.84 billion) say \"i6\": six-bit codes. Qwen3.5's plan names no layout at any level.
    #[test]
    fn nemotron_plan_puts_the_experts_in_four_bit_codes_and_the_rest_in_six_at_wren() {
        let c = crate::nemotron::tests::parse();
        let have = crate::nemotron::tests::tensors();
        for level in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let text = plan_of(include_str!("../tests/fixtures/nemotron_h_config.json"), level, Family::NemotronH, &have);
            let plan = glyd_gpu::json::parse(&text).unwrap();
            let linears: Vec<(&str, Option<&str>)> = plan
                .get("puts")
                .and_then(|p| p.as_array())
                .unwrap()
                .iter()
                .filter_map(|it| it.get("linear").map(|l| (l.as_array().unwrap()[0].as_str().unwrap(), it.get("layout").map(|x| x.as_str().unwrap()))))
                .collect();
            assert_eq!(linears.len(), c.packs().len());
            let named = linears.iter().filter(|l| l.1.is_some()).count();
            let down = |name: &str| name.contains(".mixer.experts.") && name.ends_with(".down_proj");
            if level != Layout::Int4 {
                // (kestrel and linnet: the level's layout for every pack but the experts' down matrices, whose plan names the row layout of the level's bits)
                let rows = level.row_of().unwrap().name();
                assert_eq!(named, 20_480, "{level:?}");
                assert!(linears.iter().all(|(name, own)| *own == if down(name) { Some(rows) } else { None }), "{level:?}");
                continue;
            }
            assert_eq!((linears.iter().filter(|l| l.0.contains(".mixer.experts.")).count(), named), (40_960, 258 + 20_480));
            for (name, own) in &linears {
                assert_eq!(
                    *own,
                    if down(name) {
                        Some("i4r")
                    } else if name.contains(".mixer.experts.") {
                        None
                    } else {
                        Some("i6")
                    },
                    "{name}"
                );
            }
            let own = |name: &str| linears.iter().find(|l| l.0 == name).unwrap().1;
            assert_eq!(
                (own("backbone.embeddings"), own("lm_head"), own("backbone.layers.1.mixer.shared_experts.up_proj")),
                (Some("i6"), Some("i6"), Some("i6"))
            );
        }
        // (a dense Qwen3.5's plan: byte for byte what it was, no layout in it)
        let (all, tensors) = (glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_configs.json")).unwrap(), "Qwen/Qwen3.5-9B");
        let q = ModelConfig::parse(&glyd_gpu::json::to_compact(all.get(tensors).unwrap())).unwrap();
        assert!(!plan(&q, Layout::Int4, &form(Family::Qwen35), None, &|_| false, &|_| None).unwrap().contains("layout"));
    }

    /// A tiny NemotronH checkpoint (the random tiny model's config: Mamba-2, attention and mixture-of-experts layers, every matrix in whole blocks; with a tensor of the MTP head) packed by `run_with` at each of
    /// the three levels the engine runs: a glyd-v7 directory under the source's names, whose packs the loader's checks accept and `read_pack` reads as the packer makes them of the bf16 tensors (the fused q, k, v too),
    /// each in the layout `pack_layout` gives it (the level's layout at kestrel and linnet but for the experts' down matrices, in the row layout of its bits; at wren the experts four-bit, their down matrices in the
    /// four-bit row layout, and the rest six-bit, the entries naming them), and which glyd-gpu's verify decodes to the sha256 of its glyd.json. A reader that takes the level's layout for every pack refuses the packs of
    /// another layout by their tag.
    #[test]
    fn nemotron_saves_a_v7_directory_the_loader_reads() {
        use crate::ffi::Words;
        use crate::weights::{check_v7, read_pack, saved_parts, v7_manifest, WORDS_KEY};
        let dir = std::env::temp_dir().join(format!("glyd-engine-nh-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (src, text) = (dir.join("src"), include_str!("../tests/fixtures/nemotron_h_moetoy_config.json"));
        let c = ConfigNemotronH::parse(text, "moetoy", None).unwrap();
        crate::nemotron::tests::checkpoint(&src, text, &c);
        let bf16 = Checkpoint::open(&src).unwrap();
        for asked in [Layout::Int6, Layout::Int5, Layout::Int4] {
            let out = dir.join(asked.name());
            run_with(src.to_str().unwrap(), &out, 2, asked, true).unwrap();
            // the saved directory: a glyd-v7 one of the layout asked, of the same model under the same names, with every pack the loader reads and every tensor it keeps (and nothing of the MTP head)
            let (layout, m) = v7_manifest(&out).unwrap().unwrap();
            assert_eq!(layout, asked);
            let saved_config = ConfigNemotronH::load(&out).unwrap();
            assert_eq!((saved_config.prefix, saved_config.kinds.clone()), (c.prefix, c.kinds.clone()));
            let saved = Checkpoint::open(&out).unwrap();
            assert!(saved.get("mtp.layers.0.norm.weight").is_none());
            let mut layouts = std::collections::BTreeSet::new();
            for p in c.packs() {
                let key = Pack35::saved(&p.parts[0].0);
                let e = m.get("packs").and_then(|x| x.get(key)).unwrap_or_else(|| panic!("no pack {key}"));
                let lens = ["data", "blocks", "block_base"].map(|s| saved.get(&format!("{key}.glyd_{s}")).unwrap().1.bytes);
                let (shape, words) = (e.get("shape").and_then(|s| s.as_u64s()).unwrap(), e.get(WORDS_KEY).and_then(|s| s.as_u64s()).unwrap());
                // the pack's own layout: its entry names it, and its words, shape and buffers are that layout's
                let own = pack_layout(asked, &p.key);
                assert_eq!(e.get("layout").and_then(|l| l.as_str()), Some(own.name()), "{key}");
                layouts.insert(own.name());
                check_v7(key, own, p.rows(), p.cols, &shape, &words, lens).unwrap();
                // (a reader that holds the level's layout for every pack: right for a pack in it, a refusal by the tag for another)
                assert_eq!(check_v7(key, layout, p.rows(), p.cols, &shape, &words, lens).is_ok(), own == layout, "{key}");
                // (q, k and v are one pack, under q's name; the pack is the packer's of the bf16 tensors, buffer for buffer)
                assert_eq!(saved_parts(&saved, &p), vec![(key, p.rows())], "{key}");
                let (got, want) = (read_pack(&saved, Some(&(layout, m.clone())), &p, own).unwrap(), read_pack(&bf16, None, &p, own).unwrap());
                assert!(got.data == want.data && got.b1 == want.b1 && got.b2 == want.b2 && (got.rows, got.cols) == (want.rows, want.cols), "{}", p.key);
                assert!(matches!((got.words, want.words), (Words::Tiered { tiers: a, .. }, Words::Tiered { tiers: b, .. }) if a == b), "{}", p.key);
            }
            // (the level's layout and the row layout of its bits at kestrel and linnet, the experts' four-bit layout, its row layout and the six-bit one at wren)
            assert_eq!(layouts.len(), if asked == Layout::Int4 { 3 } else { 2 }, "{layouts:?}");
            for t in c.kept() {
                assert_eq!(saved.get(&t.name).unwrap().1.dtype, t.dtype, "{}", t.name);
            }
            // the loader's check of the directory: every matrix held saved, every small tensor there (the bias, fp32 in the source and here)
            let held = c.saved(&saved);
            assert_eq!(held.len(), c.packs().iter().map(|p| p.parts.len()).sum::<usize>());
            let have: Vec<(String, String, Vec<u64>)> =
                saved.files.iter().flat_map(|f| f.tensors.iter().map(|(n, t)| (n.clone(), t.dtype.clone(), t.shape.clone()))).collect();
            assert_eq!(c.check(&have, &held).unwrap(), 0);
            assert!(c.check(&have, &Default::default()).is_err(), "the matrices are not bf16 tensors there");
            c.check_layers(&have, &[0, 1, 2], &held).unwrap();
            let v = save::verify(&out, 2, &save::Decoder::Cpu).unwrap();
            assert_eq!((v.packed, v.hashed), (c.packs().iter().map(|p| p.parts.len()).sum::<usize>(), c.kept().len()));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A model of the Qwen3.5 layout (the logits checks' random one) packed at kestrel by `run_with`, as `glyd prepare MODEL:kestrel` and a run pack it: a glyd-v7
    /// directory whose merged packs (q, k and v; the gated delta rule's qkv with z; gate and up) glyd-gpu's verify takes as the save's own, every pack decoded to
    /// the sha256 of its glyd.json (`glyd verify` refused it: its qkv and z were not taken for one group).
    #[cfg(feature = "dev")]
    #[test]
    fn the_qwen35_layout_at_kestrel_verifies() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-q35-i6-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (src, out) = (dir.join("src"), dir.join("i6"));
        crate::logits::qwen35_random(&src).unwrap();
        run_with(src.to_str().unwrap(), &out, 4, Layout::Int6, true).unwrap();
        let c = Config35::load(&src).unwrap();
        assert!(c.packs().iter().any(|p| p.parts.len() == 2 && p.parts[1].0.ends_with("linear_attn.in_proj_z.weight")));
        let v = save::verify(&out, 4, &save::Decoder::Cpu).unwrap();
        assert_eq!(v.packed, c.packs().iter().map(|p| p.parts.len()).sum::<usize>());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The GLM-5.3-Flash plan names every pack part and every kept tensor of the pinned checkpoint once, in its names, nothing of the MTP layer, and the vision tower's tensors kept as saved after
    /// the model's own; no tensor is cast (the fp32 ones are saved fp32), and
    /// the split by kind of tensor is the checkpoint's: the FP8 matrices and the bf16 ones are all packs, the small tensors and the indexer copies.
    #[test]
    fn glm_plan_lists_what_the_loader_reads() {
        let c = crate::glm::tests::parse();
        let have = crate::glm::tests::tensors();
        let plan = glyd_gpu::json::parse(&plan_of(include_str!("../tests/fixtures/glm5_next_config.json"), Layout::Int6, Family::Glm, &have)).unwrap();
        let (mut linear, mut copy, mut fused) = (Vec::new(), Vec::new(), 0);
        for it in plan.get("puts").unwrap().as_array().unwrap() {
            match it.get("linear") {
                Some(l) => {
                    assert_eq!(it.get("from").unwrap(), l);
                    let m: Vec<String> = l.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect();
                    fused += (m.len() > 1) as usize;
                    linear.extend(m);
                }
                None => {
                    assert!(it.get("cast").is_none() && it.get("from").is_none());
                    copy.push(it.get("copy").unwrap().as_str().unwrap().to_string());
                }
            }
        }
        let parts: Vec<String> = c.packs().iter().flat_map(|p| p.parts.iter().map(|x| Pack35::saved(&x.0).to_string())).collect();
        assert_eq!(linear, parts);
        assert_eq!(linear.len(), 36_786);
        // (the vision tower's 347 tensors kept as saved after the model's own, which the tower reads from the save for each image)
        let tower = copy.split_off(copy.len() - 347);
        assert!(tower.iter().all(|n| n.starts_with("model.visual.")) && !copy.iter().any(|n| n.starts_with("model.visual.")), "{tower:?}");
        // (a gate and an up as one: 3 dense MLPs, 42 shared experts and 12,096 experts; q, k and v as one in the 34 Kimi delta layers)
        assert_eq!(fused, 3 + 42 + 12_096 + 34);
        assert_eq!(copy, c.kept().into_iter().map(|t| t.name).collect::<Vec<_>>());
        assert_eq!(copy.len(), 748);
        let count = |names: &[String], suffix: &str| names.iter().filter(|n| n.ends_with(suffix)).count();
        for (suffix, n) in [
            ("self_attn.q_proj", 34),
            ("self_attn.k_proj", 34),
            ("self_attn.b_proj", 34),
            ("self_attn.f_b_proj", 34),
            ("self_attn.kv_b_proj", 11),
            ("self_attn.kv_a_proj_with_mqa", 11),
            ("embed_tokens", 1),
            ("lm_head", 1),
        ] {
            assert_eq!((count(&linear, suffix), count(&copy, &format!("{suffix}.weight"))), (n, 0), "{suffix} packed");
        }
        // (the first expert's gate and up in each of the 42 layers; every down: the dense MLPs', the shared experts' and the experts')
        assert_eq!(
            (count(&linear, "mlp.experts.0.gate_proj") + count(&linear, "mlp.experts.0.up_proj"), count(&linear, ".down_proj")),
            (2 * 42, 3 + 42 + 42 * 288)
        );
        for (suffix, n) in [
            ("mlp.gate.weight", 42),
            ("mlp.gate.e_score_correction_bias", 42),
            ("self_attn.A_log", 34),
            ("self_attn.dt_bias", 34),
            ("self_attn.q_conv1d.weight", 34),
            ("hc_attn_fn", 45),
            ("hc_ffn_base", 45),
            ("indexer.wq_b.weight", 11),
            ("indexer.weights_proj.weight", 11),
            ("indexer.index_kpool_compress_gate", 11),
            ("norm.weight", 45 * 2 + 11 * 2 + 34 + 11 + 1),
        ] {
            assert_eq!((count(&copy, suffix), count(&linear, suffix.trim_end_matches(".weight"))), (n, 0), "{suffix} kept");
        }
        let all: std::collections::HashSet<String> = linear.iter().map(|l| format!("{l}.weight")).chain(copy.iter().cloned()).collect();
        assert_eq!(all.len(), linear.len() + copy.len(), "a tensor twice");
        let names: std::collections::HashSet<&str> = have.iter().map(|t| t.0.as_str()).collect();
        assert!(all.iter().all(|n| names.contains(n.as_str()) && !c.skipped(n)), "a tensor the checkpoint lacks, or the MTP layer's or the vision tower's");
        assert!(tower.iter().all(|n| names.contains(n.as_str())), "a tensor of the tower the checkpoint lacks");
    }

    /// A tiny GLM-5.3-Flash checkpoint laid out as the real one is (Kimi delta attention and latent attention layers, a dense MLP and mixture-of-experts layers, the experts, the MLPs and the latent attention's projections as
    /// E4M3 bytes with block scales that do not divide into whole blocks, the rest bf16, fp32 parameters, the hyper-connections, an indexer; with a tensor of the MTP layer and one of the vision tower) saved by its row's
    /// plan (`level_plan`; `run_with` refuses those levels, which the row does not run) in each of two block layouts: a glyd-v7 directory under the source's names, whose packs the loader's checks accept and which are, buffer for buffer, the packer's of the bf16 the matrices dequantise to
    /// (the same checkpoint with them dequantised first, and the FP8 one packed as the loader packs a bf16 directory), whose small tensors are the source's bytes (the fp32 ones fp32), and which glyd-gpu's verify decodes
    /// to the sha256 of its glyd.json. A config whose experts the kernels do not run (another activation) is refused in words.
    #[test]
    fn glm_saves_a_v7_directory_the_loader_reads() {
        use crate::weights::{check_v7, read_pack, saved_parts, v7_manifest, WORDS_KEY};
        let dir = std::env::temp_dir().join(format!("glyd-engine-glm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let text = crate::glm::tests::tiny_text();
        let c = ConfigGlm::parse(text, "tiny", None).unwrap();
        let words = crate::glm::tests::checkpoint(&dir, text, &c);
        let (fp8, bf16) = (Checkpoint::open(&dir.join("fp8")).unwrap(), Checkpoint::open(&dir.join("bf16")).unwrap());
        let n_parts = c.packs().iter().map(|p| p.parts.len()).sum::<usize>();
        // (the source: FP8 matrices, their scales, and what the engine leaves out)
        assert!(fp8.names().filter(|n| n.ends_with("_scale_inv")).count() > 20 && bf16.names().all(|n| !n.ends_with("_scale_inv")));
        let src: Vec<(String, String, Vec<u64>)> =
            fp8.files.iter().flat_map(|f| f.tensors.iter().map(|(n, t)| (n.clone(), t.dtype.clone(), t.shape.clone()))).collect();
        assert_eq!(c.check(&src, &Default::default()).unwrap(), 3);
        let source = Source::find(dir.join("fp8").to_str().unwrap()).unwrap();
        let config = ModelConfig::load(&source.dir).unwrap();
        for asked in [Layout::Int6, Layout::Int5] {
            let out = dir.join(asked.name());
            let plan = level_plan(&source.dir, asked, Some(&config), None).unwrap().unwrap();
            save::save_planned(&source, &out, 2, 5 << 30, asked, &plan).unwrap();
            // the saved directory: a glyd-v7 one of the layout asked, of the same model under the same names, with every pack the loader reads and every tensor it keeps, and nothing of the MTP layer, the vision tower or the scales
            let (layout, m) = v7_manifest(&out).unwrap().unwrap();
            assert_eq!(layout, asked);
            let saved_config = ConfigGlm::load(&out).unwrap();
            assert_eq!((saved_config.prefix, saved_config.kinds.clone(), saved_config.fp8_block), (c.prefix, c.kinds.clone(), c.fp8_block));
            let saved = Checkpoint::open(&out).unwrap();
            assert!(saved.names().all(|n| !c.skipped(n) && !n.ends_with("_scale_inv")));
            for p in c.packs() {
                let key = Pack35::saved(&p.parts[0].0);
                let e = m.get("packs").and_then(|x| x.get(key)).unwrap_or_else(|| panic!("no pack {key}"));
                let lens = ["data", "blocks", "block_base"].map(|s| saved.get(&format!("{key}.glyd_{s}")).unwrap().1.bytes);
                check_v7(
                    key,
                    layout,
                    p.rows(),
                    p.cols,
                    &e.get("shape").and_then(|s| s.as_u64s()).unwrap(),
                    &e.get(WORDS_KEY).and_then(|s| s.as_u64s()).unwrap(),
                    lens,
                )
                .unwrap();
                // (a gate and an up, or q, k and v, are one pack under the first's name)
                assert_eq!(saved_parts(&saved, &p), vec![(key, p.rows())], "{key}");
                let got = read_pack(&saved, Some(&(layout, m.clone())), &p, asked).unwrap();
                for want in [read_pack(&bf16, None, &p, asked).unwrap(), read_pack(&fp8, None, &p, asked).unwrap()] {
                    assert!(got.data == want.data && got.b1 == want.b1 && got.b2 == want.b2 && (got.rows, got.cols) == (want.rows, want.cols), "{}", p.key);
                }
                // and the FP8 source is read as the bf16 the test worked out apart
                for (name, rows) in &p.parts {
                    let mut w = vec![0u16; rows * p.cols];
                    fp8.read_bf16(name, &mut w).unwrap();
                    assert!(w == words[name], "{name}");
                }
            }
            // the tensors kept are the source's bytes: bf16 ones bf16, fp32 ones fp32 (not cast)
            for t in c.kept() {
                assert_eq!(saved.get(&t.name).unwrap().1.dtype, t.dtype, "{}", t.name);
                assert!(saved.read(&t.name).unwrap() == fp8.read(&t.name).unwrap(), "{}", t.name);
            }
            assert!(c.kept().iter().filter(|t| t.dtype == "F32").count() >= 20);
            // the loader's check of the directory: every matrix held saved, every small tensor there
            let held = c.saved(&saved);
            assert_eq!(held.len(), n_parts);
            let have: Vec<(String, String, Vec<u64>)> =
                saved.files.iter().flat_map(|f| f.tensors.iter().map(|(n, t)| (n.clone(), t.dtype.clone(), t.shape.clone()))).collect();
            assert_eq!(c.check(&have, &held).unwrap(), 0);
            assert!(c.check(&have, &Default::default()).is_err(), "the matrices are not tensors there");
            let v = save::verify(&out, 2, &save::Decoder::Cpu).unwrap();
            assert_eq!((v.packed, v.hashed), (n_parts, c.kept().len()));
        }
        // a lossless save in the tiered layout is not one its row makes (its penguin is the release's files): refused in the row's words
        let e = run_with(dir.join("fp8").to_str().unwrap(), &dir.join("lossless"), 2, Layout::Tiered, true).unwrap_err().msg;
        assert!(e.ends_with("the packer saves GLM-5.3-Flash in the mma layout at no level (its penguin is the release's own files, read as stored)"), "{e:?}");
        // a config of GLM-5.3-Flash that the engine does not run says why, and is not taken for another model
        let bad = dir.join("refused");
        std::fs::create_dir_all(&bad).unwrap();
        std::fs::write(bad.join("config.json"), text.replace("\"silu\"", "\"gelu\"")).unwrap();
        std::fs::copy(dir.join("fp8").join("model.safetensors"), bad.join("model.safetensors")).unwrap();
        let e = level_plan(&bad, Layout::Int6, ModelConfig::load(&bad).ok().as_ref(), None).unwrap_err().msg;
        assert!(e.contains("the kernels take SwiGLU (the gpt-oss form too), GeGLU, relu squared and SiTU"), "{e:?}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn skipped_name(n: &str) -> bool {
        crate::qwen35::skipped(n)
    }

    /// A tiny Qwen3.5 checkpoint (with a vision tensor and an MTP one) written to `dir/src`: its source, its config and its save plan.
    fn tiny_qwen35(dir: &Path) -> (Source, Config35, String) {
        let _ = std::fs::remove_dir_all(dir);
        let src = dir.join("src");
        std::fs::create_dir_all(&src).unwrap();
        // (the heads the loader runs, whose description the packer reads: attention heads of 256, linear heads of 128, a convolution of 4)
        let config = r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "tie_word_embeddings": false, "text_config": {"model_type": "qwen3_5_text", "hidden_size": 64, "intermediate_size": 64, "num_hidden_layers": 2, "layer_types": ["linear_attention", "full_attention"], "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 256, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 1, "linear_num_value_heads": 2, "linear_value_head_dim": 128, "max_position_embeddings": 128, "vocab_size": 64, "rms_norm_eps": 1e-6, "eos_token_id": 1, "rope_parameters": {"rope_type": "default", "rope_theta": 10000, "partial_rotary_factor": 0.25, "mrope_section": [16, 8, 8]}}}"#;
        std::fs::write(src.join("config.json"), config).unwrap();
        let c = Config35::parse(config, "tiny", None).unwrap();
        let mut want = c.kept();
        want.extend(
            c.packs().iter().flat_map(|p| p.parts.iter().map(|x| Tensor35 { name: x.0.clone(), dtype: "BF16", shape: vec![x.1 as u64, p.cols as u64] })),
        );
        want.push(Tensor35 { name: "model.visual.patch_embed.weight".into(), dtype: "BF16", shape: vec![64, 64] });
        want.push(Tensor35 { name: "mtp.fc.weight".into(), dtype: "BF16", shape: vec![64, 64] });
        let data: Vec<(String, &str, Vec<u64>, Vec<u8>)> = want
            .iter()
            .map(|t| {
                let n: u64 = t.shape.iter().product();
                // (bf16 values in a small range; the two F32 parameters as the checkpoint holds them)
                let f = |i: u64| ((((i * 2654435761) >> 7) % 400) as f32 / 100.0 - 2.0).to_bits();
                let bytes = if t.dtype == "F32" {
                    (0..n).flat_map(|i| f(i).to_le_bytes()).collect()
                } else {
                    (0..n).flat_map(|i| ((f(i) >> 16) as u16).to_le_bytes()).collect()
                };
                (t.name.clone(), t.dtype, t.shape.clone(), bytes)
            })
            .collect();
        let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = data.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
        write_safetensors(&src.join("model.safetensors"), &[("format", "pt".to_string())], &tensors).unwrap();
        let source = Source::find(src.to_str().unwrap()).unwrap();
        let ck = Checkpoint::open(&src).unwrap();
        let f32 = |n: &str| ck.get(n).is_some_and(|(_, t)| t.dtype == "F32");
        let plan = plan(&ModelConfig::parse(config).unwrap(), Layout::Int6, &form(Family::Qwen35), None, &f32, &|_| None).unwrap();
        (source, c, plan)
    }

    /// A tiny Qwen3.5 checkpoint saved through the plan in each block layout: a glyd-v7 directory the loader's checks accept, under the source's names.
    #[test]
    fn qwen35_saves_a_v7_directory_the_loader_reads() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-q35-{}", std::process::id()));
        let (source, _, plan) = tiny_qwen35(&dir);
        for asked in [Layout::Int6, Layout::Int4, Layout::Int3] {
            let out = dir.join(asked.name());
            save::save_planned(&source, &out, 2, 5 << 30, asked, &plan).unwrap();
            // the saved directory: a glyd-v7 one of the layout asked that keeps the source's names, with every pack the loader reads and every tensor it keeps
            let (layout, m) = crate::weights::v7_manifest(&out).unwrap().unwrap();
            assert_eq!(layout, asked);
            let c = Config35::load(&out).unwrap();
            assert_eq!(c.prefix, "model.language_model.");
            let saved = Checkpoint::open(&out).unwrap();
            for p in c.packs() {
                let key = Pack35::saved(&p.parts[0].0);
                let e = m.get("packs").and_then(|x| x.get(key)).unwrap_or_else(|| panic!("no pack {key}"));
                let lens = ["data", "blocks", "block_base"].map(|s| saved.get(&format!("{key}.glyd_{s}")).unwrap().1.bytes);
                crate::weights::check_v7(
                    key,
                    layout,
                    p.rows(),
                    p.cols,
                    &e.get("shape").and_then(|s| s.as_u64s()).unwrap(),
                    &e.get(crate::weights::WORDS_KEY).and_then(|s| s.as_u64s()).unwrap(),
                    lens,
                )
                .unwrap();
            }
            for t in c.kept() {
                assert_eq!(saved.get(&t.name).unwrap().1.dtype, "BF16", "{}", t.name);
            }
            assert!(saved.get("model.visual.patch_embed.weight").is_none() && saved.get("mtp.fc.weight").is_none());
            let held: std::collections::HashSet<String> = c.packs().iter().flat_map(|p| p.parts.iter().map(|x| Pack35::saved(&x.0).to_string())).collect(); // (a fused pack holds its parts)
            let have: Vec<(String, String, Vec<u64>)> =
                saved.files.iter().flat_map(|f| f.tensors.iter().map(|(n, t)| (n.clone(), t.dtype.clone(), t.shape.clone()))).collect();
            c.check(&have, &held).unwrap();
        }
        // `run_with` (what `glyd run` and `glyd-engine pack` call) takes the same plan from the config
        let out = dir.join("run");
        run_with(dir.join("src").to_str().unwrap(), &out, 2, Layout::Int5, true).unwrap();
        assert_eq!(crate::weights::v7_manifest(&out).unwrap().unwrap().0, Layout::Int5);
        assert_eq!(Config35::load(&out).unwrap().prefix, "model.language_model.");
        assert!(Checkpoint::open(&out).unwrap().get("model.visual.patch_embed.weight").is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A text model saved from its wrapper: a config of the text model alone over tensors the wrapper names (`model.language_model.*`). Every reader takes the
    /// prefix from the tensors: the loader's config and description, the packer's plan and the save it makes, and the command's one parse, which another
    /// checkpoint of the same config.json under `model.` does not share.
    #[test]
    fn a_text_config_over_a_wrappers_names_is_read_and_saved() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-q35-text-{}", std::process::id()));
        let _ = tiny_qwen35(&dir);
        let (src, plain) = (dir.join("src"), dir.join("plain"));
        let whole: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
        let mut text = whole["text_config"].clone();
        text["architectures"] = serde_json::json!(["Qwen3_5ForCausalLM"]);
        text["tie_word_embeddings"] = false.into();
        std::fs::write(src.join("config.json"), text.to_string()).unwrap();
        let of = |d: &Path| crate::cli::model_config(d.to_str().unwrap()).unwrap_or_else(|e| panic!("{}", e.what));
        let c = ModelConfig::load(&src).unwrap();
        assert_eq!((c.nested, c.prefix(), of(&src).prefix()), (false, "model.language_model.", "model.language_model."));
        assert_eq!(Config35::load(&src).unwrap().prefix, "model.language_model.");
        let d = crate::runtime::describe::describe_dir(&src).unwrap_or_else(|e| panic!("{}", e.msg)).0;
        assert_eq!((d.embed.as_str(), d.head.as_deref()), ("model.language_model.embed_tokens.weight", Some("lm_head.weight")));
        for level in [Layout::Int6, Layout::Int5] {
            let out = dir.join(level.name());
            run_with(src.to_str().unwrap(), &out, 2, level, true).unwrap_or_else(|e| panic!("{}", e.msg));
            assert_eq!(crate::weights::v7_manifest(&out).unwrap().unwrap().0, level);
            assert_eq!((Config35::load(&out).unwrap().prefix, of(&out).prefix()), ("model.language_model.", "model.language_model."));
            assert_eq!(crate::runtime::describe::describe_dir(&out).unwrap_or_else(|e| panic!("{}", e.msg)).0.embed, d.embed);
        }
        // (the same config.json over the text model's own names)
        std::fs::create_dir_all(&plain).unwrap();
        std::fs::copy(src.join("config.json"), plain.join("config.json")).unwrap();
        let map: serde_json::Map<String, serde_json::Value> =
            d.renamed("model.language_model.", "model.").names().into_iter().map(|n| (n, "model-00001.safetensors".into())).collect();
        std::fs::write(plain.join("model.safetensors.index.json"), serde_json::json!({ "weight_map": map }).to_string()).unwrap();
        assert_eq!((of(&plain).prefix(), of(&src).prefix()), ("model.", "model.language_model."));
        assert!(crate::runtime::describe::describe_dir(&plain).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The same tiny checkpoint saved, in each block layout, from calibrated codes and scales (spreads no fit makes) for every pack but the embedding's: glyd.json records the calibration, the loader's checks accept
    /// every pack and `read_v7` reads each coded pack, whose saved bytes are exactly what glyd-gpu's packer makes of its codes and scales.
    #[test]
    fn qwen35_saves_calibrated_codes_the_loader_reads() {
        let dir = std::env::temp_dir().join(format!("glyd-engine-q35-codes-{}", std::process::id()));
        let (source, c, plan) = tiny_qwen35(&dir);
        let calibration = r#"{"method": "gptq-act", "data": [], "seqs": 512, "tokens": 2048}"#;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for (layout, q) in [(Layout::Int6, 31i8), (Layout::Int5, 15)] {
            let (codes, out) = (dir.join(format!("codes-{q}")), dir.join(format!("out-{q}")));
            std::fs::create_dir_all(&codes).unwrap();
            std::fs::write(codes.join("calibration.json"), calibration).unwrap();
            // a pack's codes and scales, its parts' stacked (the embedding's pack has none: it is packed from its weights)
            let coded: Vec<(Pack35, Vec<i8>, Vec<u16>)> = c
                .packs()
                .into_iter()
                .filter(|p| p.key != "embed")
                .map(|p| {
                    let code = (0..p.rows() * p.cols).map(|_| (next() % (2 * q as u64 + 1)) as i8 - q).collect();
                    let scale = (0..p.rows() * p.cols / 32).map(|_| next() as u16 & 0xBF7F | 0x3000).collect();
                    (p, code, scale)
                })
                .collect();
            assert!(coded.len() + 1 <= c.packs().len() && !coded.is_empty());
            let mut held = Vec::new();
            for (p, code, scale) in &coded {
                let (mut at_c, mut at_s) = (0, 0);
                for (name, r) in &p.parts {
                    let m = Pack35::saved(name);
                    held.push((
                        format!("{m}.codes"),
                        "I8",
                        vec![*r as u64, p.cols as u64],
                        code[at_c..at_c + r * p.cols].iter().map(|&c| c as u8).collect::<Vec<u8>>(),
                    ));
                    held.push((
                        format!("{m}.scales"),
                        "BF16",
                        vec![*r as u64, p.cols as u64 / 32],
                        scale[at_s..at_s + r * p.cols / 32].iter().flat_map(|s| s.to_le_bytes()).collect(),
                    ));
                    (at_c, at_s) = (at_c + r * p.cols, at_s + r * p.cols / 32);
                }
            }
            let tensors: Vec<(&str, &str, Vec<u64>, &[u8])> = held.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), &b[..])).collect();
            write_safetensors(&codes.join("model.safetensors"), &[("format", "pt".to_string())], &tensors).unwrap();
            let s = save::save_calibrated(&source, &out, 2, 5 << 30, layout, &plan, &codes).unwrap();
            assert_eq!(s.calibrated, coded.iter().map(|c| c.0.parts.len()).sum::<usize>());
            let (found, m) = crate::weights::v7_manifest(&out).unwrap().unwrap();
            assert_eq!(found, if q == 31 { crate::weights::Layout::Int6 } else { crate::weights::Layout::Int5 });
            assert_eq!(m.get("calibration"), Some(&glyd_gpu::json::parse(calibration).unwrap()));
            let saved = Checkpoint::open(&out).unwrap();
            for p in Config35::load(&out).unwrap().packs() {
                let key = Pack35::saved(&p.parts[0].0);
                let e = m.get("packs").and_then(|x| x.get(key)).unwrap_or_else(|| panic!("no pack {key}"));
                let lens = ["data", "blocks", "block_base"].map(|s| saved.get(&format!("{key}.glyd_{s}")).unwrap().1.bytes);
                crate::weights::check_v7(
                    key,
                    found,
                    p.rows(),
                    p.cols,
                    &e.get("shape").and_then(|s| s.as_u64s()).unwrap(),
                    &e.get(crate::weights::WORDS_KEY).and_then(|s| s.as_u64s()).unwrap(),
                    lens,
                )
                .unwrap();
            }
            for (p, code, scale) in &coded {
                let want = if q == 31 {
                    glyd_gpu::pack::pack_int6_runs_checked(code, scale, p.rows(), p.cols)
                } else {
                    glyd_gpu::pack::pack_int5_runs_checked(code, scale, p.rows(), p.cols)
                }
                .unwrap();
                let key = Pack35::saved(&p.parts[0].0);
                crate::weights::read_v7(&saved, &m, found, &[(key, p.rows())], p.cols).unwrap();
                assert!(
                    saved.read(&format!("{key}.glyd_data")).unwrap() == want.data && saved.read(&format!("{key}.glyd_blocks")).unwrap() == want.blocks,
                    "{key}"
                );
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// sha256 in hex.
    #[cfg(feature = "dev")]
    fn sha(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
    }

    /// Each file of the save in `out` by name, its sha256: glyd.json with the glyd that saved it and its source (a path of this run) written alike, so that a save
    /// is its packs' and tensors' bytes, their order and their entries.
    #[cfg(feature = "dev")]
    fn save_digests(out: &Path) -> std::collections::BTreeMap<String, String> {
        use glyd_gpu::json::Value;
        let mut files = std::collections::BTreeMap::new();
        for e in std::fs::read_dir(out).unwrap() {
            let p = e.unwrap().path();
            let name = p.file_name().unwrap().to_string_lossy().to_string();
            let mut bytes = std::fs::read(&p).unwrap();
            if name == "glyd.json" {
                let mut m = glyd_gpu::json::parse(std::str::from_utf8(&bytes).unwrap()).unwrap();
                if let Value::Object(o) = &mut m {
                    for (k, v) in o.iter_mut() {
                        match k.as_str() {
                            "glyd" => *v = Value::String("VERSION".into()),
                            "source" => *v = Value::Object(vec![("repo".into(), Value::String("MODEL".into())), ("revision".into(), Value::Null)]),
                            _ => {}
                        }
                    }
                }
                bytes = glyd_gpu::json::to_python(&m, 1).into_bytes();
            }
            files.insert(name, sha(&bytes));
        }
        files
    }

    /// The models of the saves the packer writes: each family's random model of the logits checks (`logits::random_model`'s case, or its maker's form) and the
    /// layouts each is packed at, those it is refused at among them (the levels a family is not saved at, a level its row does not run, and Int4H where no codes
    /// times a scale give the weights). GLM-5.3-Flash's row runs no block level: its lossy saves are refused (`a_level_its_row_does_not_run_is_not_packed`).
    #[cfg(feature = "dev")]
    fn saved_models() -> Vec<(&'static str, Vec<Layout>)> {
        use Layout::*;
        let lossy = || vec![Tiered, Int6, Int5, Int4, Int4H, Int3];
        let mut v = vec![("dense", vec![Tiered, Twelve, Compact, Int6, Int5, Int4, Int4H, Int3])];
        for c in ["qwen35", "qwen35-wide", "qwen35moe", "qwen35moe-st", "gemma4", "gemma4-kv", "nemotron", "nemotron-latent"] {
            v.push((c, lossy()));
        }
        for c in ["glm", "glm-fp8"] {
            v.push((c, vec![Tiered]));
        }
        for c in ["glm-dsa", "kimi", "muse", "deepseek-v4", "qwen4x"] {
            v.push((c, vec![Tiered, Int6]));
        }
        // (the families whose releases stack their experts a layer: as stored, turned, interleaved, in banks)
        for c in ["granite-moe", "ergo", "inkling", "intern"] {
            v.push((c, lossy()));
        }
        v
    }

    /// `pack` saves a family at the levels its row runs alone (src/support.rs `levels`): at another it refuses in the words `run` gives, before anything is
    /// read or written, whatever the family. GLM-5.3-Flash's row runs penguin and hummingbird: its block levels' saves (whose kv_b was the earlier engine's
    /// form, which nothing loads) are refused; the three-bit layout, no level, is packed where the row runs a block level (the plain dense kind's) and refused
    /// where it runs none.
    #[cfg(feature = "dev")]
    #[test]
    fn a_level_its_row_does_not_run_is_not_packed() {
        let root = std::env::temp_dir().join(format!("glyd-pack-levels-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (glm, dense) = (root.join("glm"), root.join("dense"));
        crate::logits::random_model("glm", &glm).unwrap();
        crate::logits::random_model("dense", &dense).unwrap();
        let row = crate::support::row(Family::Glm);
        for (layout, level) in [(Layout::Int6, "kestrel"), (Layout::Int5, "linnet"), (Layout::Int4, "wren"), (Layout::Int4H, "wren"), (Layout::Int3, "i3")] {
            let out = root.join(format!("glm-{}", layout.name()));
            let e = run_with(glm.to_str().unwrap(), &out, 2, layout, true).unwrap_err().msg;
            let want = format!(
                "glm (GLM-5.3-Flash) runs at the penguin and hummingbird levels in this engine, not {level}: Run it lossless: glyd run {}",
                glm.display()
            );
            assert_eq!(e, want, "{level}");
            assert_eq!(row.pack_refusal(layout, &glm.display().to_string(), "glm").unwrap().to_string(), want);
            assert!(!out.exists(), "nothing written at {level}");
        }
        let dense_row = crate::support::row(Family::Qwen3);
        assert!(dense_row.pack_refusal(Layout::Int3, "d", "d").is_none() && dense_row.pack_refusal(Layout::Hummingbird, "d", "d").is_some());
        run_with(dense.to_str().unwrap(), &root.join("dense-i3"), 2, Layout::Int3, true).unwrap();
        // (every row: a level it does not run refused in run's words, one it runs not refused for its level)
        for r in &crate::support::TABLE {
            for layout in [Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4, Layout::Hummingbird] {
                let level = crate::levels::name_of(layout);
                assert_eq!(r.pack_refusal(layout, "m", "m").map(|x| x.what), r.refusal("m", "m", level).map(|x| x.what), "{} {level}", r.name);
                assert_eq!(r.pack_refusal(layout, "m", "m").is_none(), r.allows(level), "{} {level}", r.name);
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// `text` with each path of `places` (as `display()` says it) said as its placeholder, and the rest of that path after it with `/`: a refusal says a
    /// path as the platform does (`C:\...\qwen35\config.json` on Windows), which a recorded text holds the same on every platform.
    fn placeheld(text: &str, places: &[(&str, &str)]) -> String {
        let mut out = text.to_string();
        for (path, name) in places {
            let (mut said, mut rest) = (String::new(), out.as_str());
            while let Some(i) = rest.find(path) {
                said.push_str(&rest[..i]);
                said.push_str(name);
                rest = &rest[i + path.len()..];
                let end = rest.find(|c: char| c.is_whitespace() || matches!(c, ':' | '"' | ',' | ')')).unwrap_or(rest.len());
                said.push_str(&rest[..end].replace('\\', "/"));
                rest = &rest[end..];
            }
            said.push_str(rest);
            out = said;
        }
        out
    }

    /// A refusal that names the model's config.json is recorded in the same words whichever separator the platform puts in its path: the row's refusal of a
    /// save in the tiered layout, as `plain_level_plan` says it of a Qwen3.5 model here and as it says it on Windows (`MODEL\config.json`), is the text
    /// tests/fixtures/pack_saves.json holds; a path under the root is said with `/` after ROOT too.
    #[test]
    fn a_recorded_refusal_reads_the_same_on_every_platform() {
        let dir = std::env::temp_dir().join(format!("glyd-pack-placeheld-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let all = glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_configs.json")).unwrap();
        std::fs::write(dir.join("config.json"), glyd_gpu::json::to_compact(all.get("Qwen/Qwen3.5-0.8B").unwrap())).unwrap();
        let said = plain_level_plan(&dir, Layout::Tiered, ModelConfig::load(&dir).ok().as_ref(), None).unwrap_err().msg;
        let recorded: serde_json::Value = serde_json::from_str(include_str!("../tests/fixtures/pack_saves.json")).unwrap();
        let want = recorded["saves"]["qwen35 mma"]["refused"].as_str().unwrap();
        let here = dir.display().to_string();
        assert_eq!(placeheld(&said, &[(&here, "MODEL")]), want);
        // (Windows: the model's directory and the joined file's name with its separator)
        let windows = r"C:\Users\u\AppData\Local\Temp\glyd-pack-saves-12\qwen35";
        let on_windows = said.replacen(&dir.join("config.json").display().to_string(), &format!("{windows}\\config.json"), 1);
        assert!(on_windows.starts_with(windows) && on_windows.contains("qwen35\\config.json"), "{on_windows}");
        assert_eq!(placeheld(&on_windows, &[(windows, "MODEL"), (r"C:\Users\u\AppData\Local\Temp\glyd-pack-saves-12", "ROOT")]), want);
        assert_eq!(placeheld(r"C:\t\r\other\x.json: y", &[(r"C:\t\r\m", "MODEL"), (r"C:\t\r", "ROOT")]), "ROOT/other/x.json: y");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A save keeps a vision tower of stages: the lossless plan of LFM3-VL's small model copies each of the tower's and the projector's tensors as it
    /// is, and a level's walk holds them among the model's own tensors kept, in bf16, each once; LFM3's, which has no tower, names none.
    #[cfg(feature = "dev")]
    #[test]
    fn a_save_keeps_a_tower_of_stages() {
        let root = std::env::temp_dir().join(format!("glyd-pack-tower-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (case, tower) in [("lfm3-vl", 43), ("lfm3", 0)] {
            let src = root.join(case);
            crate::logits::random_model(case, &src).unwrap();
            let c = ModelConfig::load(&src).unwrap();
            let plan = plain_level_plan(&src, Layout::Tiered, Some(&c), None).unwrap_or_else(|e| panic!("{case}: {}", e.msg));
            let copies = |p: &str| plan.matches(&format!("{{\"copy\": \"{p}")).count();
            assert_eq!(copies("model.vision_tower.") + copies("model.multi_modal_projector."), tower, "{case}");
            let (d, _) = crate::runtime::describe::describe_dir_of(&src, &c).unwrap();
            let groups = walk(&d, c.layers().unwrap(), &|n: &str| d.shapes.get(n).cloned(), false, &|_, _| false).unwrap();
            let kept: Vec<&Tensor35> =
                groups.last().unwrap().kept.iter().filter(|t| t.name.contains("vision_tower.") || t.name.contains("multi_modal_projector.")).collect();
            assert_eq!(kept.len(), tower, "{case}");
            assert!(kept.iter().all(|t| t.dtype == "BF16"), "{case}");
            assert!(groups[..groups.len() - 1].iter().all(|g| g.kept.iter().all(|t| !t.name.contains("vision_tower."))), "{case}");
            if tower > 0 {
                assert!(
                    plan.contains("{\"copy\": \"model.vision_tower.patchifier.weight\"}")
                        && plan.contains("{\"copy\": \"model.multi_modal_projector.linear_2.bias\"}")
                );
                assert_eq!(d.vision.as_ref().map(|v| v.own.len() + v.blocks.iter().map(Vec::len).sum::<usize>()), Some(tower));
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// The lossless saves no level's plan covers (`plain_plan`, from the description) are the files the frozen writer made of the architectures it lists
    /// (glyd-gpu's `save::save`, the Python package's saves), byte for byte: the plain dense kind's random model in the 12-bit and the compact layouts, and
    /// Granite's (a family of the described layers' row, whose penguin is not a glyd-v7 save) in those and the tiered one.
    #[cfg(feature = "dev")]
    #[test]
    fn the_plain_saves_are_the_frozen_writers() {
        let root = std::env::temp_dir().join(format!("glyd-pack-plain-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        for (case, layouts) in [("dense", &[Layout::Twelve, Layout::Compact][..]), ("granite", &[Layout::Tiered, Layout::Twelve, Layout::Compact][..])] {
            let src = root.join(case);
            crate::logits::random_model(case, &src).unwrap();
            for &layout in layouts {
                // (by `--layout`'s word: the compact layout's name is the tiered one's)
                let word = if layout == Layout::Compact { "a" } else { layout.name() };
                let (made, frozen) = (root.join(format!("{case}-{word}")), root.join(format!("{case}-{word}-frozen")));
                run_with(src.to_str().unwrap(), &made, 2, layout, true).unwrap();
                save::save(&Source::find(src.to_str().unwrap()).unwrap(), &frozen, 2, 5 << 30, true, layout).unwrap();
                let mut got = save_digests(&made);
                // (the engine's packed embedding beside the save of a row whose penguin is not a glyd-v7 save, which the writer does not make)
                assert_eq!(got.remove("engine.safetensors").is_some(), case == "granite", "{case} {word}");
                assert_eq!(got, save_digests(&frozen), "{case} {word}");
            }
        }
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// Every save the packer writes is the one recorded (tests/fixtures/pack_saves.json): each of `saved_models` packed by `run_with` at each of its layouts, every
    /// file of the save byte for byte (its sha256: `save_digests`) and the plan text it saves by (`level_plan`'s, at the levels a plan makes); a model refused is
    /// refused in the words recorded. And the plan text of each real config the packer's own tests read (the Qwen3.5 releases', Nemotron 3 Super's at each of its
    /// levels, GLM-5.3-Flash's, Gemma 4 12B's), by its sha256. A change that alters any of them fails here, by case and layout. A save meant to change (a new
    /// format version; a save made right) is recorded anew by running this test alone with GLYD_BLESS_PACKS=1, and its commit says which lines changed and why.
    /// GLYD_PACK_PLANS=DIR writes each plan text to DIR, to compare two trees' plans line by line.
    #[cfg(feature = "dev")]
    #[test]
    fn every_save_is_the_one_recorded() {
        use serde_json::{json, Map, Value};
        let root = std::env::temp_dir().join(format!("glyd-pack-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let dump = std::env::var_os("GLYD_PACK_PLANS").map(std::path::PathBuf::from);
        if let Some(d) = &dump {
            std::fs::create_dir_all(d).unwrap();
        }
        let plan_digest = |name: &str, text: &str| {
            if let Some(d) = &dump {
                std::fs::write(d.join(format!("{name}.json")), text).unwrap();
            }
            sha(text.as_bytes())
        };
        let (mut saves, mut plans) = (Map::new(), Map::new());
        for (case, layouts) in saved_models() {
            let model = root.join(case);
            match case {
                "nemotron-latent" => crate::kcheck_nh::random(&model, 1024, 16).unwrap(),
                "glm-fp8" => crate::glm::random(&model, true, None).unwrap(),
                c => crate::logits::random_model(c, &model).unwrap(),
            }
            let config = ModelConfig::load(&model).ok();
            let (m, r) = (model.display().to_string(), root.display().to_string());
            let words = |e: String| placeheld(&e, &[(&m, "MODEL"), (&r, "ROOT")]);
            for layout in layouts {
                // (by `--layout`'s word: the compact layout's name in glyd.json is the tiered one's)
                let word = if layout == Layout::Compact { "a" } else { layout.name() };
                let name = format!("{case} {word}");
                let out = root.join(format!("{case}-{word}"));
                let entry = match run_with(model.to_str().unwrap(), &out, 4, layout, true) {
                    Ok(()) => {
                        // (a save made now lacks nothing a save made now keeps: none is ever made again for it, `store::pack`)
                        let lacking = lacks(&Source::find(model.to_str().unwrap()).unwrap(), config.as_ref(), &out, layout).unwrap_or_default();
                        assert!(lacking.is_empty(), "{name}: {lacking:?}");
                        let mut e = json!({ "files": save_digests(&out) });
                        // (the plan text, where the save is a planned one: a lossy level's, or penguin's glyd-v7)
                        let planned = matches!(layout, Layout::Int6 | Layout::Int5 | Layout::Int4 | Layout::Int4H | Layout::Int3)
                            || crate::weights::v7_manifest(&out).ok().flatten().is_some();
                        if planned {
                            let text = level_plan(&model, layout, config.as_ref(), None).unwrap().expect("a planned save's plan");
                            e["plan"] = Value::String(plan_digest(&format!("{case}-{word}"), &text));
                        }
                        // (what `fit` says beforehand that the save takes: its tensors' bytes)
                        if let Some((own, _)) = config.as_ref().and_then(|c| disk_bytes(&model, c, layout, None)) {
                            let held: u64 = Checkpoint::open(&out).unwrap().files.iter().flat_map(|f| &f.tensors).map(|(_, t)| t.bytes).sum();
                            assert!(own.abs_diff(held) * 50 <= held, "{name}: {own} bytes said, {held} saved");
                        }
                        e
                    }
                    Err(e) => json!({ "refused": words(e.msg) }),
                };
                let _ = std::fs::remove_dir_all(&out);
                saves.insert(name, entry);
            }
            if case == "nemotron-latent" {
                // (and at the hummingbird level from a random export of its experts, as packcheck's hummingbird line packs it: src/hbpack.rs)
                let (export, out) = (root.join("export"), root.join("nemotron-latent-hb"));
                let c = ConfigNemotronH::load(&model).unwrap();
                crate::hbpack::toy_export(&c, &export, 1, 40).unwrap();
                crate::hbpack::run(model.to_str().unwrap(), &out, 4, &export).unwrap();
                let text = crate::hbpack::plan(&model).unwrap();
                saves.insert("nemotron-latent hb".into(), json!({ "files": save_digests(&out), "plan": plan_digest("nemotron-latent-hb", &text) }));
                let _ = std::fs::remove_dir_all(&out);
            }
            let _ = std::fs::remove_dir_all(&model);
        }
        // (the real configs' plans, from their configs, the tensors' dtypes the fixtures hold, and their shapes where the description gives none)
        let all = glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_configs.json")).unwrap();
        let have = glyd_gpu::json::parse(include_str!("../tests/fixtures/qwen35_tensors.json")).unwrap();
        for (name, v) in all.as_object().unwrap() {
            let text = glyd_gpu::json::to_compact(v);
            let tensors = have.get(name).and_then(|t| t.as_object());
            let f32 = |n: &str| tensors.is_some_and(|t| t.iter().any(|(k, v)| k == n && v.as_array().unwrap()[0].as_str() == Some("F32")));
            let made = plan(&ModelConfig::parse(&text).unwrap(), Layout::Int6, &form(Family::Qwen35), None, &f32, &|_| None).map_err(|e| e.msg);
            plans.insert(name.clone(), Value::String(made.map_or_else(|e| format!("refused: {e}"), |t| plan_digest(&name.replace('/', "_"), &t))));
        }
        let index = |t: &[(String, String, Vec<u64>)]| -> std::collections::HashMap<String, (String, Vec<usize>)> {
            t.iter().map(|(n, d, s)| (n.clone(), (d.clone(), s.iter().map(|&x| x as usize).collect()))).collect()
        };
        for (fixture, text, tensors, family, levels) in [
            (
                "nemotron_h_config.json",
                include_str!("../tests/fixtures/nemotron_h_config.json"),
                crate::nemotron::tests::tensors(),
                Family::NemotronH,
                &[Layout::Int6, Layout::Int5, Layout::Int4, Layout::Int3][..],
            ),
            ("glm5_next_config.json", include_str!("../tests/fixtures/glm5_next_config.json"), crate::glm::tests::tensors(), Family::Glm, &[Layout::Int6][..]),
            ("gemma4_12b_config.json", include_str!("../tests/fixtures/gemma4_12b_config.json"), Vec::new(), Family::Gemma4, &[Layout::Tiered][..]),
        ] {
            let t = index(&tensors);
            let (f32, shape) = (|n: &str| t.get(n).is_some_and(|x| x.0 == "F32"), |n: &str| t.get(n).map(|x| x.1.clone()));
            for &level in levels {
                let text =
                    plan(&ModelConfig::parse(text).unwrap(), level, &form(family), None, &f32, &shape).unwrap_or_else(|e| panic!("{fixture}: {}", e.msg));
                let name = if family == Family::NemotronH { format!("{fixture} {}", level.name()) } else { fixture.to_string() };
                let dumped = match family {
                    Family::NemotronH => format!("nemotron-real-{}", level.name()),
                    Family::Glm => "glm-real".into(),
                    _ => "gemma4-real".into(),
                };
                plans.insert(name, Value::String(plan_digest(&dumped, &text)));
            }
        }
        let _ = std::fs::remove_dir_all(&root);
        let now = json!({ "saves": saves, "plans": plans });
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pack_saves.json");
        if std::env::var_os("GLYD_BLESS_PACKS").is_some() {
            std::fs::write(&path, serde_json::to_string_pretty(&now).unwrap() + "\n").unwrap();
            return;
        }
        let was: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut differ = Vec::new();
        for part in ["saves", "plans"] {
            let (a, b) = (was[part].as_object().unwrap(), now[part].as_object().unwrap());
            differ.extend(
                b.iter()
                    .filter(|(k, v)| a.get(*k) != Some(*v))
                    .map(|(k, v)| format!("{part}: {k}: {v} where {} is recorded", a.get(k).unwrap_or(&Value::Null))),
            );
            differ.extend(a.keys().filter(|k| !b.contains_key(*k)).map(|k| format!("{part}: {k}: recorded, and not made now")));
        }
        assert!(differ.is_empty(), "the saves are not the ones recorded (tests/fixtures/pack_saves.json):\n{}", differ.join("\n"));
    }

    /// A plain dense model (the logits checks' random one) packed at penguin is a glyd-v7 save the executor reads as saved: each matrix of its lowered description (q, k
    /// and v under q's name; gate and up under gate's; the embedding, the head) a lossless pack under its first member's name at the description's rows and columns, each small
    /// tensor copied as bf16, and no sidecar of the earlier dense engine's.
    #[cfg(feature = "dev")]
    #[test]
    fn a_dense_model_at_penguin_is_a_glyd_v7_save_of_its_description() {
        let dir = std::env::temp_dir().join(format!("glyd-pack-dense-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (src, out) = (dir.join("src"), dir.join("out"));
        crate::logits::dense_random(&src).unwrap();
        run_with(src.to_str().unwrap(), &out, 2, Layout::Tiered, true).unwrap();
        let (layout, m) = crate::weights::v7_manifest(&out).unwrap().expect("a glyd-v7 save");
        assert_eq!(layout, Layout::Tiered);
        assert!(!out.join("engine.safetensors").exists());
        let d = crate::dynamic::dense::lowered(&out).unwrap();
        assert_eq!(d.mats.len(), 4 * 4 + 2, "four matrices a layer, the embedding and the head");
        let ck = Checkpoint::open(&out).unwrap();
        for it in &d.mats {
            let key = it.members[0].trim_end_matches(".weight");
            crate::weights::read_lossless(&ck, &m, key, it.rows, it.cols).unwrap_or_else(|e| panic!("{key}: {}", e.msg));
        }
        for n in &d.small {
            assert_eq!(ck.get(n).unwrap_or_else(|| panic!("no {n}")).1.dtype, "BF16", "{n}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// MiMo's small model (the logits checks' random one) packed at kestrel is a glyd-v7 save the executor's lowering reads as saved: each layer's fused q-k-v
    /// matrix, which the description cuts into the three roles, is one pack under its own name at its stored rows (once, not a time a role), and every
    /// other matrix of the lowered description a pack under its first member's name; each routed expert's two packs are there too.
    #[cfg(feature = "dev")]
    #[test]
    fn a_fused_matrix_cut_in_shards_is_saved_once_as_stored() {
        let dir = std::env::temp_dir().join(format!("glyd-pack-mimo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (src, out) = (dir.join("src"), dir.join("out"));
        crate::logits::mimo_random(&src).unwrap();
        run_with(src.to_str().unwrap(), &out, 2, Layout::Int6, true).unwrap();
        let (layout, m) = crate::weights::v7_manifest(&out).unwrap().expect("a glyd-v7 save");
        assert_eq!(layout, Layout::Int6);
        let d = crate::dynamic::dense::lowered(&out).unwrap();
        let ck = Checkpoint::open(&out).unwrap();
        let mut fused = Vec::new();
        for it in &d.mats {
            let key = it.members[0].trim_end_matches(".weight");
            // (a merge of two tensors, the dense MLP's gate and up, is one pack under the first's name)
            let p = crate::weights::read_v7(&ck, &m, Layout::Int6, &[(key, it.rows)], it.cols).unwrap_or_else(|e| panic!("{key}: {}", e.msg));
            assert_eq!((p.rows, p.cols), (it.rows, it.cols), "{key}");
            if key.ends_with("qkv_proj") {
                fused.push(it.rows);
            }
        }
        assert_eq!(fused, [2176, 2816, 2816, 2176]);
        let packs = m.get("packs").and_then(|p| p.as_object()).unwrap();
        assert_eq!(packs.iter().filter(|(k, _)| k.contains("qkv_proj")).count(), 4);
        assert_eq!(packs.iter().filter(|(k, _)| k.contains(".mlp.experts.")).count(), 3 * 8 * 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The random model of the logits checks' `case` (in `root`), saved by `pack` at each of `layouts`, loads as its source does at that level by the
    /// lowering of its loader (`lowered`: the dense loader's, the Qwen3.5 layout's), or is refused before anything is written (said in `refused`): the
    /// save's lowered description the source's, every matrix of it as the loader reads it on the host (`dynamic::host_pack`: the save's packs as saved, a
    /// matrix the save keeps in bf16 packed there; one held in bf16 as it is) the bytes the source's gives, each block of experts' too at a block level
    /// (`experts::host_mats`: a save of experts the release stacks a layer read a pack an expert, `Described::as_saved`), every tensor of the source in
    /// the save (as it is, an F32 one rounded to bf16 where the plan casts it) or in one of its packs; what differs said in `differ`, the matrices read as
    /// a pack and the rows after it counted in `joined`. The model's type.
    #[cfg(feature = "dev")]
    fn save_loads_as_source(
        root: &Path,
        case: &str,
        layouts: &[Layout],
        lowered: &dyn Fn(&Path) -> crate::ffi::Result<crate::dynamic::ModelDesc>,
        said: (&mut Vec<String>, &mut Vec<String>, &mut usize),
    ) -> String {
        use crate::runtime::kinds::{Body, Ffn};
        let (differ, refused, joined) = said;
        let src = root.join(case);
        crate::logits::random_model(case, &src).unwrap();
        let config = ModelConfig::load(&src).unwrap();
        let (row, a) = (crate::support::row(config.family().unwrap()), lowered(&src).unwrap());
        let cka = Checkpoint::open(&src).unwrap();
        let (da, _) = crate::runtime::describe::describe_dir(&src).unwrap();
        for &layout in layouts {
            let at = format!("{case} {}", crate::levels::name_of(layout));
            assert!(row.allows(crate::levels::name_of(layout)), "{at}: a level its row runs");
            let out = root.join(format!("{case}-{}", layout.name()));
            if let Err(e) = run_with(src.to_str().unwrap(), &out, 4, layout, true) {
                assert!(!out.join("glyd.json").exists(), "{at}: refused ({}), and a save written", e.msg);
                refused.push(format!("{at}: {}", e.msg));
                continue;
            }
            let b = lowered(&out).unwrap_or_else(|e| panic!("{at}: {}", e.msg));
            let ckb = Checkpoint::open(&out).unwrap();
            let shape = |d: &crate::dynamic::ModelDesc| d.mats.iter().map(|it| (it.members.clone(), it.rows, it.cols)).collect::<Vec<_>>();
            assert!(shape(&a) == shape(&b) && a.small == b.small, "{at}: the save's lowered description is not the source's");
            let v7 = crate::dynamic::stored(&out).unwrap();
            let (ra, rb) = (|n: &str| cka.get(n).map(|(_, t)| t.shape[0] as usize), |n: &str| ckb.get(n).map(|(_, t)| t.shape[0] as usize));
            for (k, it) in a.mats.iter().enumerate() {
                let what = format!("{at}: {}", it.members.join(" + "));
                let saved = crate::dynamic::held_as_saved(&a, k, &ra);
                assert_eq!(saved, crate::dynamic::held_as_saved(&b, k, &rb), "{what}: held as saved in one and packed in the other");
                if saved {
                    let words = |ck: &Checkpoint, d: &crate::dynamic::ModelDesc| crate::weights::item_words_as(ck, &d.mats[k], &d.stored).map_err(|e| e.msg);
                    if words(&cka, &a) != words(&ckb, &b) {
                        differ.push(format!("{what}: its bf16 words"));
                    }
                    continue;
                }
                let x = crate::dynamic::host_pack(&cka, None, &a, k, layout).unwrap_or_else(|e| panic!("{what}: the source's: {}", e.msg));
                match crate::dynamic::host_pack(&ckb, v7.as_ref(), &b, k, layout) {
                    Ok(y) => {
                        let bytes = |p: &crate::weights::Packed| (p.rows, p.cols, format!("{:?}", p.words), [&p.data[..], &p.b1, &p.b2].concat());
                        let (bx, by) = (bytes(&x), bytes(&y));
                        if bx != by {
                            let n = bx.3.iter().zip(&by.3).filter(|(p, q)| p != q).count() + bx.3.len().abs_diff(by.3.len());
                            differ.push(format!("{what}: {} x {} where the source's is {} x {}, {n} of its bytes differ", by.0, by.1, bx.0, bx.1));
                        }
                        let first = it.members[0].trim_end_matches(".weight");
                        let head = v7.as_ref().and_then(|(_, m)| m.get("packs")?.get(first)?.get("shape")?.as_u64s()?.first().copied());
                        *joined += head.is_some_and(|r| (r as usize) < it.rows) as usize;
                    }
                    Err(e) => differ.push(format!("{what}: not loaded: {}", e.msg)),
                }
            }
            // (the blocks of experts, each matrix as the loader packs it at a block level)
            if layout != Layout::Tiered {
                let (db, _) = crate::runtime::describe::describe_dir(&out).unwrap();
                let held = (layout, Parts::of(config.family().unwrap(), true, layout).at(crate::parts::Part::Shared));
                for (b, blk) in da.desc.blocks.iter().enumerate() {
                    // (a bank's reader holds none of its experts: its holder's block does)
                    let Body::Ffn(Ffn::Moe(m)) = &blk.body else { continue };
                    if m.experts_from.is_some() {
                        continue;
                    }
                    let (x, y) = (
                        crate::dynamic::experts::host_mats(m, &da.blocks[b], &cka, held, &da.stored()).unwrap_or_else(|e| panic!("{at}: block {b}: {}", e.msg)),
                        crate::dynamic::experts::host_mats(m, &db.blocks[b], &ckb, held, &db.stored()),
                    );
                    match y {
                        Ok(y) if x == y => {}
                        Ok(y) => differ.extend(x.iter().zip(&y).filter(|(p, q)| p != q).map(|(p, _)| format!("{at}: block {b}: {}", p.0))),
                        Err(e) => differ.push(format!("{at}: block {b}'s experts not loaded: {}", e.msg)),
                    }
                }
            }
            // (every tensor of the source: in the save as it is, an F32 one cast to bf16 where the plan says, or in one of its packs: a pack's matrix
            // named as an item's member (an expert's rows of a stack, a matrix stored turned or interleaved) is of the tensor it reads)
            let m = crate::weights::v7_manifest(&out).unwrap().map(|x| x.1).or_else(|| crate::weights::lossless_manifest(&out).unwrap());
            let read = |n: &str| -> String {
                let m = n.strip_suffix(".weight").unwrap_or(n);
                let m = crate::weights::member_halves(m).or(crate::weights::member_turned(m)).unwrap_or(m);
                crate::weights::member_rows(m).map_or(m, |x| x.0).to_string()
            };
            let packed: std::collections::HashSet<String> = m
                .iter()
                .flat_map(|m| m.get("packs").and_then(|p| p.as_object()).into_iter().flatten())
                .flat_map(|(_, e)| e.get("tensors").and_then(|t| t.as_array()).into_iter().flatten())
                .filter_map(|t| t.get("name").and_then(|n| n.as_str()))
                .flat_map(|n| [n.to_string(), read(n)])
                .collect();
            for n in cka.names() {
                let (ta, tb) = (&cka.get(n).unwrap().1, ckb.get(n).map(|x| x.1.clone()));
                match tb {
                    None if packed.contains(n) => {}
                    None => differ.push(format!("{at}: {n}: in no tensor and no pack of the save")),
                    Some(tb) => {
                        let (xa, xb) = (cka.read(n).unwrap(), ckb.read(n).unwrap());
                        let want = match (ta.dtype.as_str(), tb.dtype.as_str()) {
                            ("F32", "BF16") => {
                                xa.as_chunks::<4>().0.iter().flat_map(|x| crate::weights::bf16_bits(f32::from_le_bytes(*x)).to_le_bytes()).collect()
                            }
                            _ => xa,
                        };
                        if ta.shape != tb.shape || xb != want {
                            differ.push(format!("{at}: {n}: {} {:?} where the source's is {} {:?}, or other values", tb.dtype, tb.shape, ta.dtype, ta.shape));
                        }
                    }
                }
            }
            let _ = std::fs::remove_dir_all(&out);
        }
        let _ = std::fs::remove_dir_all(&src);
        config.model_type
    }

    /// The dense loader's cases (`a_dense_loaders_save_loads_as_its_source`): the logits checks' random model of each, and its config's model type.
    #[cfg(feature = "dev")]
    const DENSE_CASES: &[(&str, &str)] = &[
        ("dense", "qwen3"),
        ("domynedge", "domynedge"),
        ("granite-swa", "granite_swa"),
        ("granite-moe", "granitemoe_swa"),
        ("granite", "granite"),
        ("granite-speech", "granite_speech"),
        ("granite-docling", "granite_docling"),
        ("granite-vision", "granite4_vision"),
        ("mellum", "mellum"),
        ("lfm3", "lfm3"),
        ("lfm3-vl", "lfm3_vl"),
        ("muse-glimmer", "muse_glimmer"),
        ("flint", "flint"),
        ("mimo", "mimo_v2"),
        ("minimax", "minimax_m3_vl"),
        ("cosmos", "cosmos3_edge"),
        ("cosmos-nano", "cosmos3_omni"),
        ("alpamayo-edge", "alpamayo2_edge"),
        ("alpamayo-super", "alpamayo2_super"),
        ("cohere2-moe", "cohere2_moe"),
        ("north", "cohere_compass"),
        ("kolibri", "kolibri1"),
        ("apertus", "apertus1p5"),
        ("ricursive", "ricursive"),
        ("beam", "beam"),
        ("nanbeige", "nanbeige"),
        ("dory", "dory"),
        ("modernbert", "modernbert"),
        ("inkling", "inkling_mm_model"),
        ("ergo", "ergo"),
        ("unlimited-ocr", "unlimited_ocr"),
        ("step5", "step5_vl"),
    ];

    /// The model types of the described layers' row with no case of their own in `DENSE_CASES`, and why.
    #[cfg(feature = "dev")]
    const NO_DENSE_CASE: &[(&str, &str)] = &[
        ("embedding_gemma2", "an encoder no lowering of the dense loader takes: there is no loader's save of it to hold"),
        ("embedding_gemma2_text", "EmbeddingGemma 2's text model alone, as its GGUF gives it"),
        ("aion_instruct", "no random model of it, and its builder is Mellum's without experts"),
        ("bienenelfe1", "Kolibri-1 under its maker's newer name: the same builder, whose case is `kolibri`"),
        ("apertus1p5_text", "Apertus 1.5's text model alone, as its GGUF gives it: the case is its wrapper's"),
        ("alpamayo2_edge_robotics", "its text model is Alpamayo 2 Edge's, whose case it is"),
        ("unlimited-ocr", "Unlimited OCR's second release's type"),
        ("step5", "Step 5's text model alone: the case is its wrapper's"),
    ];

    /// Every model type of the described layers' row (`runtime::describe::LAYERS`) has a case in `DENSE_CASES` or a reason in `NO_DENSE_CASE`, one of the
    /// two, and neither names another. (The cases themselves take minutes and run after a merge: a type added with neither was found only then.)
    #[cfg(feature = "dev")]
    #[test]
    fn every_type_of_the_described_row_has_a_save_case_or_a_reason() {
        let layers = crate::runtime::describe::LAYERS;
        let (with, without) = (|t: &str| DENSE_CASES.iter().any(|(_, m)| *m == t), |t: &str| NO_DENSE_CASE.iter().any(|(m, _)| *m == t));
        let bad: Vec<&str> = layers.iter().copied().filter(|t| with(t) == without(t)).collect();
        assert!(bad.is_empty(), "model types with neither a case in DENSE_CASES nor a reason in NO_DENSE_CASE, or with both: {bad:?}");
        let stray: Vec<&str> = NO_DENSE_CASE.iter().map(|x| x.0).filter(|t| !layers.contains(t)).collect();
        assert!(stray.is_empty(), "NO_DENSE_CASE names types the row has not: {stray:?}");
    }

    /// Every family the dense loader runs (the plain dense kind and the described layers' row, `runtime::describe::LAYERS`: each by its random model of the
    /// logits checks: `DENSE_CASES`), saved by `pack` at each level its row runs, loads as its source does at
    /// that level, or is refused before anything is written: the save's lowered description the source's, every matrix of it as the loader reads it on the
    /// host (`dynamic::host_pack`: the save's packs as saved, a matrix the save keeps in bf16 packed there; one held in bf16 as it is) the bytes the source's
    /// gives, each block of experts' too (`experts::host_mats`), every tensor of the source in the save (as it is, an F32 one rounded to bf16 where the plan
    /// casts it) or in one of its packs. LFM's attention has a gate matrix of its own (a value a head, `kinds::GateFrom::Head`), which the lowering stacks
    /// after q, k and v with zero rows to 64: the save packs q, k and v and keeps the gate in bf16 (rows the library does not pack alone), and the loader
    /// joins the two (`weights::read_v7_joined`). Before it did, such a save was refused at its load (q's pack, q, k and v's 1,024 rows, read as the
    /// lowering's 1,088). Muse Glimmer's attention has one too (a value a channel), stacked the same way, and Beam's (a value
    /// a channel, its bias a head a tensor the save keeps).
    #[cfg(feature = "dev")]
    #[test]
    fn a_dense_loaders_save_loads_as_its_source() {
        let root = std::env::temp_dir().join(format!("glyd-pack-loads-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let (mut differ, mut types, mut refused, mut joined) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for (case, of) in DENSE_CASES {
            let model_type = save_loads_as_source(
                &root,
                case,
                &[Layout::Tiered, Layout::Int6, Layout::Int5, Layout::Int4],
                &crate::dynamic::dense::lowered,
                (&mut differ, &mut refused, &mut joined),
            );
            if model_type != *of {
                types.push(format!("{case}: {model_type}, not {of}"));
            }
        }
        let _ = std::fs::remove_dir_all(&root);
        let refused = refused.iter().map(|r| r.replace(&root.display().to_string(), "ROOT")).collect::<Vec<_>>();
        println!("refused:\n{}", refused.join("\n"));
        assert!(types.is_empty(), "DENSE_CASES says another model type than the case's config: {types:?}");
        assert!(differ.is_empty(), "saves that do not load as their sources:\n{}", differ.join("\n"));
        // (LFM's two attention layers at each block level, and LFM3-VL's, the same layers under the wrapper's names: q, k and v as saved, the gate and the
        // zero rows joined to them; and at penguin, whose save in the tiered layout is made from the description too (`plain_plan`), LFM's, LFM3-VL's and
        // Muse Glimmer's: Beam's is refused there, its routers fp32 as released,
        // and Step5's, its experts stacked; Step5's four attention layers have LFM's gate of a value a head)
        assert_eq!(
            joined,
            (2 + 2 + 4 + 6 + 4) * 3 + 2 + 2 + 4,
            "the matrices read as a pack and the rows after it: LFM's two attention layers, LFM3-VL's two, Muse Glimmer's four, Beam's six and Step5's \
             four, at three levels, and LFM's, LFM3-VL's and Muse Glimmer's at penguin"
        );
        // (every lossy level of the row saves, the experts a release stacks a layer too (Granite Swash's as stored, Ergo's turned, Inkling's interleaved):
        // what is refused is penguin's save in the tiered layout, of a release with fp32 tensors or experts stacked)
        let lossy: Vec<&String> = refused.iter().filter(|r| !r.split(':').next().is_some_and(|at| at.ends_with(" penguin"))).collect();
        assert!(lossy.is_empty(), "lossy levels refused:\n{lossy:?}");
    }

    /// Intern-S2's small model (the logits checks' random one: the Qwen3.5 layout with experts, its routers and routed experts in banks beside the layers,
    /// each bank's experts stacked in one tensor a matrix, read by several layers), saved by `pack` at each lossy level of its row, loads as its source does
    /// at that level by the Qwen3.5 layout's loader (`save_loads_as_source` by its lowering, `lower::qwen35`): each bank's experts a pack an expert, read
    /// as the source's are packed; nothing refused.
    #[cfg(feature = "dev")]
    #[test]
    fn a_save_of_experts_in_banks_loads_as_its_source() {
        let root = std::env::temp_dir().join(format!("glyd-pack-banks-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let lowered = |dir: &Path| -> crate::ffi::Result<crate::dynamic::ModelDesc> {
            let (kinds, _) = crate::runtime::describe::describe_dir(dir)?;
            let max_pos = ModelConfig::load(dir)?.shared.max_position_embeddings.unwrap_or(crate::support::DEFAULT_CTX);
            crate::dynamic::lower::qwen35(&kinds, Vec::new(), max_pos, &crate::dynamic::Stage::whole(kinds.desc.blocks.len() / 2))
        };
        let (mut differ, mut refused, mut joined) = (Vec::new(), Vec::new(), 0);
        let t = save_loads_as_source(&root, "intern", &[Layout::Int6, Layout::Int5, Layout::Int4], &lowered, (&mut differ, &mut refused, &mut joined));
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(t, "interns2_mobius");
        assert!(refused.is_empty(), "refused:\n{}", refused.join("\n"));
        assert!(differ.is_empty(), "saves that do not load as their sources:\n{}", differ.join("\n"));
    }
}
