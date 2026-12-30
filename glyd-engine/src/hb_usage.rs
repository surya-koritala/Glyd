//! `glyd-engine calibrate-experts MODEL OUT [--tokens N] [--devices 0,1 --split CUTS] [--context N]`: hummingbird's corpus pass
//! (docs/design/hummingbird.md, #429). The model runs on the engine over the built-in calibration corpus (`calib::corpus_docs`, the chat
//! sections through the model's template), prompt passes only, and each mixture-of-experts layer's router choices are read back and counted
//! per expert; OUT is the usage file (`hb_codec::Usage`) that `pack MODEL OUT --layout hummingbird --usage FILE` gives each expert its bits by.
//! A model of the dynamic route's rows, or of the dense lowering's layers with experts (the described layers' row: Flint's), by its loader.
//!
//! The counts are kept by the model's decoder layer while the pass runs (`record`, from the executor's MoE operations: src/dynamic) and
//! written by the description's block (`usage_of`: a decoder layer's experts are its feed-forward block, the layer the feed-forward blocks
//! before it, `hb_pack::MoeLayer::layer`). A layer whose experts are not all on the GPU routes in a block of its own and is not counted
//! (`missed`): the pass then says which, and the packer refuses the file for them.

use crate::ffi::{err, Error, Result};
use crate::hb_codec::{LayerUse, Usage};
use crate::hb_pack::moe_layers;
use crate::runtime::describe::Described;
use crate::weights::Layout;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// The tokens the pass runs where none is asked.
pub const TOKENS: u64 = 32768;

/// Each decoder layer's count of choices per expert, the tokens counted, and the layers that routed where the pass could not read.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    pub layers: BTreeMap<usize, Vec<u64>>,
    pub missed: BTreeSet<usize>,
}

impl Counts {
    /// A call's choices (`ids`, the router's [tokens, k], int64) of layer `layer`, of `experts` experts.
    pub fn add(&mut self, layer: usize, experts: usize, ids: &[i64]) -> Result<()> {
        let c = self.layers.entry(layer).or_insert_with(|| vec![0; experts]);
        if c.len() != experts {
            return err(format!("layer {layer}: {experts} experts, where its earlier calls had {}", c.len()));
        }
        for &e in ids {
            match usize::try_from(e) {
                Ok(e) if e < experts => c[e] += 1,
                _ => return err(format!("layer {layer}: a choice of expert {e}, of {experts}")),
            }
        }
        Ok(())
    }
}

static ON: AtomicBool = AtomicBool::new(false);
static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

/// Whether a pass is counting (the executor reads the router's choices back only then).
pub fn recording() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Starts counting, from nothing.
pub fn start() {
    *COUNTS.lock().expect("the counts") = Some(Counts::default());
    ON.store(true, Ordering::Relaxed);
}

/// Stops counting and returns the counts.
pub fn stop() -> Counts {
    ON.store(false, Ordering::Relaxed);
    COUNTS.lock().expect("the counts").take().unwrap_or_default()
}

/// The executor's call: layer `layer` chose `ids` among `experts`.
pub fn record(layer: usize, experts: usize, ids: &[i64]) -> Result<()> {
    match COUNTS.lock().expect("the counts").as_mut() {
        Some(c) => c.add(layer, experts, ids),
        None => Ok(()),
    }
}

/// The executor's call for a layer whose choices it cannot read (its experts in a cache that routes on its own).
pub fn missed(layer: usize) {
    if let Some(c) = COUNTS.lock().expect("the counts").as_mut() {
        c.missed.insert(layer);
    }
}

/// The usage file of `counts` for the model described by `d`: each MoE layer's counts by its block. An error where a MoE layer was not
/// counted, or a layer counted is not a MoE layer of the description.
pub fn usage_of(d: &Described, counts: &Counts, model: &str, tokens: u64) -> Result<Usage> {
    let moe = moe_layers(d)?;
    let mut layers = Vec::new();
    let mut missing = Vec::new();
    for m in &moe {
        match counts.layers.get(&m.layer) {
            Some(c) if c.len() == m.experts => layers.push(LayerUse { block: m.block, counts: c.clone() }),
            Some(c) => return err(format!("decoder layer {}: {} experts counted, where the description has {}", m.layer, c.len(), m.experts)),
            None => missing.push(m.layer),
        }
    }
    if let Some(l) = counts.layers.keys().find(|&&l| !moe.iter().any(|m| m.layer == l)) {
        return err(format!("decoder layer {l} was counted, and it is not a MoE layer of the description"));
    }
    if !missing.is_empty() {
        let why = if counts.missed.is_empty() {
            ""
        } else {
            " (their experts were in a cache that routes on its own: run the pass with every layer's experts on the GPUs)"
        };
        return err(format!("decoder layers {missing:?} were not counted{why}"));
    }
    Ok(Usage { model: model.to_string(), tokens, layers })
}

// ---- the experts' inputs kept for the packer's error feedback (`calibrate-experts --inputs DIR`, src/hb_codec.rs `hessians_of`) ----------------------------

/// A decoder layer's kept inputs in a directory: `xLLLL.bf16` (each token's input to the layer's experts, [tokens, width] bf16, in the pass's order),
/// `idsLLLL.u16` (its router's choices, [tokens, k]) and `wtsLLLL.f32` (their weights as the experts' sum takes them, [tokens, k]), and `inputs.json`
/// (each layer's width, k and tokens).
pub const INPUTS_FORMAT: &str = "glyd-hb-inputs/1";

/// Where a corpus pass keeps the experts' inputs beside its usage file `usage` (`usage.inputs`), and where the packer looks for them.
pub fn inputs_dir(usage: &std::path::Path) -> std::path::PathBuf {
    usage.with_extension("inputs")
}

/// The bytes a corpus pass of `tokens` keeps of the experts' inputs of the model described by `d` (`keep`): each MoE layer's inputs (bf16), choices and
/// weights a token.
pub fn inputs_bytes(d: &Described, tokens: u64) -> u64 {
    d.desc
        .blocks
        .iter()
        .filter_map(|b| match &b.body {
            // (a latent's experts are not kept: `Dyn::kept_input`)
            crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(m)) if m.latent.is_none() => {
                Some(tokens * (2 * d.desc.hidden as u64 + 6 * m.router.top_k as u64))
            }
            _ => None,
        })
        .sum()
}

struct Kept {
    dir: std::path::PathBuf,
    layers: BTreeMap<usize, (usize, usize, u64, [std::io::BufWriter<std::fs::File>; 3])>,
}

static KEPT: Mutex<Option<Kept>> = Mutex::new(None);
static KEEPING: AtomicBool = AtomicBool::new(false);

/// Whether a pass keeps the experts' inputs (the executor reads a MoE operation's input before it runs only then).
pub fn keeping() -> bool {
    KEEPING.load(Ordering::Relaxed)
}

/// Starts keeping the experts' inputs into `dir` (made, emptied of earlier kept files).
pub fn keep_start(dir: &std::path::Path) -> Result<()> {
    io(std::fs::create_dir_all(dir))?;
    *KEPT.lock().expect("the kept inputs") = Some(Kept { dir: dir.to_path_buf(), layers: BTreeMap::new() });
    KEEPING.store(true, Ordering::Relaxed);
    Ok(())
}

/// Stops keeping: the files flushed and `inputs.json` written. Returns each layer's (width, k, tokens).
pub fn keep_stop() -> Result<BTreeMap<usize, (usize, usize, u64)>> {
    use std::io::Write;
    KEEPING.store(false, Ordering::Relaxed);
    let Some(mut k) = KEPT.lock().expect("the kept inputs").take() else { return Ok(BTreeMap::new()) };
    let mut out = BTreeMap::new();
    for (l, (w, kk, t, files)) in k.layers.iter_mut() {
        for f in files.iter_mut() {
            io(f.flush())?;
        }
        out.insert(*l, (*w, *kk, *t));
    }
    let layers: Vec<String> = out.iter().map(|(l, (w, kk, t))| format!("{{\"layer\":{l},\"width\":{w},\"k\":{kk},\"tokens\":{t}}}")).collect();
    io(std::fs::write(k.dir.join("inputs.json"), format!("{{\"format\":\"{INPUTS_FORMAT}\",\"layers\":[{}]}}\n", layers.join(","))))?;
    Ok(out)
}

/// The executor's call: decoder layer `layer`'s experts took `x` ([n, width] bf16) with the choices `ids` and weights `wts` ([n, k]).
pub fn keep(layer: usize, width: usize, x: &[u16], ids: &[i64], wts: &[f32]) -> Result<()> {
    use std::io::Write;
    let mut g = KEPT.lock().expect("the kept inputs");
    let Some(k) = g.as_mut() else { return Ok(()) };
    let n = x.len() / width.max(1);
    if n == 0 || x.len() != n * width || ids.len() != wts.len() || !ids.len().is_multiple_of(n) {
        return err(format!("layer {layer}: kept inputs of {} values of {width} with {} choices and {} weights", x.len(), ids.len(), wts.len()));
    }
    let kk = ids.len() / n;
    if !k.layers.contains_key(&layer) {
        let open = |s: &str| -> Result<std::io::BufWriter<std::fs::File>> {
            Ok(std::io::BufWriter::with_capacity(1 << 20, io(std::fs::File::create(k.dir.join(format!("{s}{layer:04}.{}", ext(s)))))?))
        };
        let files = [open("x")?, open("ids")?, open("wts")?];
        k.layers.insert(layer, (width, kk, 0, files));
    }
    let e = k.layers.get_mut(&layer).expect("made");
    if e.0 != width || e.1 != kk {
        return err(format!("layer {layer}: inputs of {width} and {kk} choices, where its earlier calls had {} and {}", e.0, e.1));
    }
    let xb: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let ib: Vec<u8> = ids.iter().flat_map(|&v| (u16::try_from(v).unwrap_or(u16::MAX)).to_le_bytes()).collect();
    let wb: Vec<u8> = wts.iter().flat_map(|v| v.to_le_bytes()).collect();
    io(e.3[0].write_all(&xb))?;
    io(e.3[1].write_all(&ib))?;
    io(e.3[2].write_all(&wb))?;
    e.2 += n as u64;
    Ok(())
}

fn ext(s: &str) -> &'static str {
    match s {
        "x" => "bf16",
        "ids" => "u16",
        _ => "f32",
    }
}

/// A decoder layer's kept inputs, read back: the width, k, the tokens' inputs [tokens, width] (f32), choices and weights [tokens, k].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerInputs {
    pub width: usize,
    pub k: usize,
    pub x: Vec<f32>,
    pub ids: Vec<u16>,
    pub wts: Vec<f32>,
}

impl LayerInputs {
    pub fn tokens(&self) -> usize {
        self.x.len() / self.width.max(1)
    }
}

/// Decoder layer `layer`'s kept inputs in `dir` (`keep`), at most `most` tokens of them (the first ones); None where the directory has none of the layer.
pub fn read_kept(dir: &std::path::Path, layer: usize, most: usize) -> Result<Option<LayerInputs>> {
    let meta = io(std::fs::read_to_string(dir.join("inputs.json")))?;
    let v = glyd_gpu::json::parse(&meta).map_err(|e| Error(format!("{}: {e}", dir.join("inputs.json").display())))?;
    if v.get("format").and_then(glyd_gpu::json::Value::as_str) != Some(INPUTS_FORMAT) {
        return err(format!("{}: not {INPUTS_FORMAT}", dir.display()));
    }
    let Some(rec) = v
        .get("layers")
        .and_then(glyd_gpu::json::Value::as_array)
        .and_then(|a| a.iter().find(|r| r.get("layer").and_then(glyd_gpu::json::Value::as_u64) == Some(layer as u64)))
    else {
        return Ok(None);
    };
    let field = |k: &str| rec.get(k).and_then(glyd_gpu::json::Value::as_u64).unwrap_or(0) as usize;
    let (width, k, tokens) = (field("width"), field("k"), field("tokens").min(most));
    let read = |s: &str, bytes: usize| -> Result<Vec<u8>> {
        use std::io::Read;
        let mut f = io(std::fs::File::open(dir.join(format!("{s}{layer:04}.{}", ext(s)))))?;
        let mut b = vec![0u8; bytes];
        io(f.read_exact(&mut b))?;
        Ok(b)
    };
    let x = read("x", tokens * width * 2)?.chunks_exact(2).map(|b| crate::hb_codec::f32_of(u16::from_le_bytes([b[0], b[1]]))).collect();
    let ids = read("ids", tokens * k * 2)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
    let wts = read("wts", tokens * k * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok(Some(LayerInputs { width, k, x, ids, wts }))
}

/// The corpus pass on the reference backend (tiny models, the host tests): each document's tokens as one sequence, the MoE layers' choices
/// counted by decoder layer (the feed-forward blocks before the layer's: `hb_pack::MoeLayer::layer`).
pub fn count_on_ref(m: &mut crate::runtime::reference::model::RefModel, docs: &[Vec<u32>]) -> Result<Counts> {
    for l in &mut m.layers {
        l.routes = Some(Vec::new());
    }
    for d in docs {
        for l in &mut m.layers {
            l.seqs.clear();
        }
        m.forward(d, 0)?;
    }
    let mut c = Counts::default();
    let mut ffns = 0;
    for l in m.layers.iter_mut() {
        let layer = ffns;
        ffns += matches!(l.block.body, crate::runtime::kinds::Body::Ffn(_)) as usize;
        let Some(r) = l.routes.take() else { continue };
        if let crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(moe)) = &l.block.body {
            let ids: Vec<i64> = r.into_iter().map(|e| e as i64).collect();
            c.add(layer, moe.experts, &ids)?;
        }
    }
    Ok(c)
}

/// The pass's documents of the model in `dir` (config `cfg`): the built-in calibration corpus (`calib::corpus_docs`) through the model's chat template (`own`:
/// the family's where the release has none), or, `synthetic`, 16 documents of `ctx` token ids drawn over the vocabulary (a random test model, which has no
/// tokenizer). Each is (its section, its name, its tokens).
pub(crate) fn corpus(
    dir: &std::path::Path,
    cfg: &crate::runtime::config::ModelConfig,
    own: Option<&str>,
    synthetic: bool,
    ctx: usize,
) -> Result<Vec<(String, String, Vec<u32>)>> {
    if synthetic {
        let vocab = cfg.num("vocab_size").unwrap_or(1000).max(16) as u64;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        return Ok((0..16)
            .map(|d| {
                let ids = (0..ctx.max(16))
                    .map(|_| {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        (x % (vocab - 2) + 1) as u32
                    })
                    .collect();
                (String::new(), format!("synthetic {d}"), ids)
            })
            .collect());
    }
    let tok = crate::tok::Tok::load(dir)?;
    let chat = crate::chat::Chat::load_or(dir, own)?;
    crate::calib::corpus_docs(&tok, chat.as_ref())
}

fn io<T>(r: std::io::Result<T>) -> Result<T> {
    r.map_err(|e| Error(e.to_string()))
}

/// The pass on the GPU: `model` (a directory, or a Hub name in the cache) on `devices` (layers cut at `cuts` across them), `tokens` of the
/// corpus at most `ctx` a document; the usage file written to `out`.
pub fn run(model: &str, out: &std::path::Path, tokens: u64, devices: &[i32], cuts: &[usize], ctx: usize) -> Result<()> {
    run_with(model, out, tokens, devices, cuts, ctx, false, At::default())
}

/// The level the pass runs a model at, where its lossless weights do not fit the GPUs: `layout` a block level (kestrel, linnet or wren) on the dynamic route,
/// every expert on the GPUs (None: penguin's lossless); with `places`, on one GPU by the one-GPU route's loader of the lossy levels (`split::one_gpu`), each
/// layer's experts in the expert cache of that many places a layer, every expert in the computer's memory at the level and each miss copied into a place
/// (Qwen4's release on a 16 GB card at wren). The router's choices are read from the layer's scratch either way.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct At {
    pub layout: Option<crate::weights::Layout>,
    pub places: Option<usize>,
    /// A dense model's pass (src/hb_dense.rs `pass_watched`): its last layers whose matrices the pass keeps in the computer's memory, as the ladder's step
    /// does where the GPU does not hold the model at the level (src/dense_ram.rs): 0, none.
    pub dense: usize,
}

/// How a run makes the corpus pass of a release before it packs the release's hummingbird directory (`store::hummingbird`, planned by
/// `plan::sizing::corpus_plan`): the level and places the pass runs it at (`At`), the GPUs and the cuts between them, the tokens, and the words that say it
/// ("at kestrel, 146 of its 256 experts a layer on the GPU").
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub at: At,
    pub devices: Vec<i32>,
    pub cuts: Vec<usize>,
    pub tokens: u64,
    pub words: String,
}

/// `run`; `synthetic`: documents of token ids drawn over the vocabulary in place of the corpus (a random test model, which has no tokenizer: its counts are a
/// test's, not a recipe's); `at`: the level and the experts' places the pass runs the model at (`At`).
#[allow(clippy::too_many_arguments)]
pub fn run_with(model: &str, out: &std::path::Path, tokens: u64, devices: &[i32], cuts: &[usize], ctx: usize, synthetic: bool, at: At) -> Result<()> {
    let say = |p: Pass| {
        if let Pass::Counted { ran, secs, .. } = p {
            eprintln!("{}: {ran} tokens counted ({secs:.0} s)", out.display());
        }
    };
    let t0 = std::time::Instant::now();
    // (a dense model: each product's input summed by column, on one GPU: src/hb_dense.rs)
    if crate::hb_dense::is_dense(model)? {
        if !cuts.is_empty() || devices.len() > 1 {
            return err("a dense model's corpus pass runs on one GPU: no --split");
        }
        let st = crate::hb_dense::pass_watched(model, out, tokens, devices.first().copied().unwrap_or(0), ctx, synthetic, at, &mut { say })?;
        eprintln!("{}: {} products summed over {} tokens of the corpus ({:.0} s)", out.display(), st.mats.len(), st.tokens, t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let usage = run_watched(model, out, tokens, devices, cuts, ctx, synthetic, at, &mut { say })?;
    eprintln!("{}: {} MoE layers counted over {} tokens of the corpus ({:.0} s)", out.display(), usage.layers.len(), usage.tokens, t0.elapsed().as_secs_f64());
    Ok(())
}

/// Where a pass is, for a watcher (`run_watched`): the model loaded (in `secs` from the start), then each document's tokens counted (`ran` of `tokens`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pass {
    Loaded { secs: f64 },
    Counted { ran: u64, tokens: u64, secs: f64 },
}

/// `run_with`, `watch` told where the pass is as it goes (`Pass`): `glyd run MODEL:hummingbird` says it in lines as it makes the directory. The counts
/// written to `out`.
#[allow(clippy::too_many_arguments)]
pub fn run_watched(
    model: &str,
    out: &std::path::Path,
    tokens: u64,
    devices: &[i32],
    cuts: &[usize],
    ctx: usize,
    synthetic: bool,
    at: At,
    watch: &mut dyn FnMut(Pass),
) -> Result<Usage> {
    let t0 = std::time::Instant::now();
    let dir = io(glyd_gpu::save::Source::find(model))?.dir;
    let cfg = crate::runtime::config::ModelConfig::load(&dir)?;
    let d = crate::runtime::describe::describe_config(&cfg)?;
    if moe_layers(&d)?.is_empty() {
        return err(format!("{model}: no mixture of experts to count"));
    }
    // (a model of the dynamic route's rows, or of the dense lowering's layers with experts (the described layers' row: Flint's), which its one-GPU loader
    // loads whole, every expert on the GPU or in its expert cache, and in stages as the route's loaders do: `split::open`)
    let family = crate::dynamic::split::family_in(&cfg)
        .or_else(|| crate::dynamic::split::dense_layers(&cfg).then_some(crate::support::row(crate::support::Family::Layers).name))
        .ok_or_else(|| {
            Error(format!("{model}: not a model of the dynamic route (Kimi-K3, GLM-5.3-Flash, DeepSeek-V4, Muse Spark, Qwen4) or of the described layers"))
        })?;
    let own = match family {
        "DeepSeek-V4" => Some(crate::chat::DSV4_CHAT),
        "Kimi-K3" => Some(crate::chat::KIMI_CHAT),
        _ => None,
    };
    let docs = corpus(&dir, &cfg, own, synthetic, ctx)?;
    // (one sequence a document, prompt passes only; no graph, for the choices are read back after each layer)
    let o = crate::dynamic::Opts { ctx: ctx + 1, chunk: 256, part: 0, graph: false, device: devices.first().copied().unwrap_or(0), layout: at.layout };
    let mut e = match at.places {
        None => crate::dynamic::split::open(&dir, &o, cuts, devices)?,
        Some(places) => {
            use crate::dynamic::split::{one_gpu, Kept, KeptIn, OneGpuLoad};
            let level = at.layout.filter(|l| matches!(l, Layout::Int6 | Layout::Int5 | Layout::Int4)).ok_or_else(|| {
                Error("the experts' places of the corpus pass are those of a block level's expert cache: name kestrel, linnet or wren".into())
            })?;
            if !cuts.is_empty() || devices.len() > 1 {
                return err("the experts' places of the corpus pass are one GPU's: no --split");
            }
            let one = one_gpu(&d)?;
            if one.kept != KeptIn::Cache {
                return err(format!("{model}: its loader of the lossy levels keeps no expert cache the pass can be given places in"));
            }
            let offload = crate::offload::Offload { mode: crate::offload::Mode::Copy, ..crate::offload::Offload::default() };
            let caching = crate::hbg_store::HbCaching { places, ram: None, offload, dense: 0 };
            let l =
                OneGpuLoad { o, level, draft: None, head: None, experts: Some(Kept::Cache(caching)), saved: None, embed: false, layered: false, rest: None };
            crate::dynamic::split::Run::One((one.load)(&dir, &cfg, &l)?)
        }
    };
    watch(Pass::Loaded { secs: t0.elapsed().as_secs_f64() });
    start();
    let mut ran = 0u64;
    let pass = (|| -> Result<()> {
        for (_, name, ids) in docs.iter().cycle().take(docs.len().max(1) * 64) {
            if ran >= tokens {
                break;
            }
            let take = ids.len().min(ctx).min((tokens - ran) as usize);
            if take < 2 {
                continue;
            }
            e.reset()?;
            e.prefill(&ids[..take]).map_err(|x| Error(format!("{name}: {}", x.msg)))?;
            ran += take as u64;
            watch(Pass::Counted { ran, tokens, secs: t0.elapsed().as_secs_f64() });
        }
        Ok(())
    })();
    let counts = stop();
    pass?;
    // (every token of the pass chose a layer's top-k once: a count short of that is a layer whose choices were not read as made)
    for m in moe_layers(&d)? {
        let k = match &d.desc.blocks[m.block].body {
            crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(x)) => x.router.top_k as u64,
            _ => 0,
        };
        if let Some(c) = counts.layers.get(&m.layer) {
            let sum: u64 = c.iter().sum();
            if sum != ran * k {
                return err(format!("decoder layer {}: {sum} choices counted over {ran} tokens of {k} a token", m.layer));
            }
        }
    }
    let usage = usage_of(&d, &counts, model, ran)?;
    io(std::fs::write(out, usage.to_json()))?;
    Ok(usage)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::reference::model::RefModel;
    use crate::runtime::reference::testing::Fixture;

    #[test]
    fn choices_are_counted_by_layer_and_refused_past_the_experts() {
        let mut c = Counts::default();
        c.add(3, 4, &[0, 1, 1, 3]).unwrap();
        c.add(3, 4, &[1, 2]).unwrap();
        assert_eq!(c.layers[&3], vec![1, 3, 1, 1]);
        assert!(c.add(3, 4, &[4]).is_err() && c.add(3, 4, &[-1]).is_err() && c.add(3, 5, &[0]).is_err());
    }

    /// A tiny GLM-5.3-Flash, DeepSeek-V4 and Qwen3.8 MoE (transformers' fixtures) run on the reference backend over a few documents: every
    /// MoE layer counted, each token's top-k choices once a layer, written by block; then packed from those counts. A layer missing from
    /// the counts, or a layer counted that has no experts, is refused.
    #[test]
    fn the_reference_pass_counts_every_moe_layer_and_feeds_the_packer() {
        for fixture in ["glm53flash_model", "dsv4_model", "qwen38_moe_model"] {
            let dir = std::env::temp_dir().join(format!("glyd-hbusage-{fixture}-{}", std::process::id()));
            let src = dir.join("src");
            let d = crate::hb_pack::tests::release(&src, fixture);
            let f = Fixture::load(fixture);
            let tensors = |n: &str| -> Option<(Vec<usize>, Vec<f32>)> { f.j["tensors"].get(n).map(|_| f.tensor(n)) };
            let mut m = RefModel::load(&d, &tensors).unwrap();
            let vocab = d.desc.vocab as u32;
            let docs: Vec<Vec<u32>> = (0..3u32).map(|k| (0..12u32).map(|i| (i * 7 + k * 13 + 1) % vocab).collect()).collect();
            let c = count_on_ref(&mut m, &docs).unwrap();
            let moe = moe_layers(&d).unwrap();
            assert_eq!(c.layers.len(), moe.len(), "{fixture}");
            for l in &moe {
                let Some(crate::runtime::kinds::Body::Ffn(crate::runtime::kinds::Ffn::Moe(k))) = d.desc.blocks.get(l.block).map(|b| &b.body) else { panic!() };
                assert_eq!(c.layers[&l.layer].iter().sum::<u64>(), 36 * k.router.top_k as u64, "{fixture} block {}", l.block);
            }
            let u = usage_of(&d, &c, "tiny", 36).unwrap();
            assert_eq!(u.layers.len(), moe.len());
            let up = dir.join("usage.json");
            std::fs::write(&up, u.to_json()).unwrap();
            crate::hb_pack::run(src.to_str().unwrap(), &dir.join("out"), 2, &up).unwrap();
            assert!(crate::hb_pack::HbDir::open(&dir.join("out")).unwrap().is_some());
            // refused: a layer not counted, a layer counted that has no experts
            let mut less = c.clone();
            less.layers.remove(&moe[0].layer);
            less.missed.insert(moe[0].layer);
            let e = usage_of(&d, &less, "tiny", 36).unwrap_err().msg;
            assert!(e.contains("were not counted") && e.contains("on the GPUs"), "{e}");
            let mut more = c.clone();
            more.layers.insert(9999, vec![0; 4]);
            assert!(usage_of(&d, &more, "tiny", 36).unwrap_err().msg.contains("not a MoE layer"));
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }
}
