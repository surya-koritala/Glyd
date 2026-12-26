//! A block draft model released as a checkpoint of its own (DFlash and DFlash2: vLLM's `models/qwen3_dflash.py` and `qwen3_dflash2.py`, SGLang's
//! `models/dflash.py`; DSpark of the same plain layers: `qwen3_dspark.py` and `dspark.py`), described for the model it drafts for.
//!
//! It is a draft head like DeepSeek's DSpark (`kinds::DSpark`), with DFlash's parts (`kinds::DFlash`): it reads the hidden states that model leaves after some of its
//! layers, drafts a block of tokens in one pass, and takes that model's embedding and head. So its description is an `MtpHead`
//! and the names of its tensors, and it is only made beside the model's own: alone, such a checkpoint is refused (`describe::block_drafter_alone`).
//!
//! A DSpark drafter differs in the choice of its tokens alone: its Markov head, a table of the token before times one of the token after, added to the logits (`MARKOV_CANDIDATES`).
//! What it estimates of each guess's fate (`confidence_head`) is not read: how many guesses are checked is chosen by what they were worth (`draft::HeadPace`).
//!
//! The model's embedding and head are read, but not on the word of the config: a release may hold tables of its own (`Tables`), and one that says it did not train its embedding may have trained the row
//! of its mask token, which all of a block's open places begin from. So a release's own tables are held to the model's row by row (`rows_apart`, `Dyn::own_rows`), as vLLM shares the model's table
//! with a drafter only where the two are the same.
//!
//! Its layers are Qwen3's (an attention with normed queries and keys, a gated MLP), read by the builder of that kind. Which layers have a window and in
//! which a row of the block reads the rows after it is said by several keys in the releases, in the order `layer_attentions` gives.

use super::config::ModelConfig;
use super::describe::{llama, Described, Keys, Source};
use super::kinds::{BlockConv, Body, DFlash, DSpark, Mixer, MtpHead, MtpInput, Norm, PairPick};
use super::names::{self, all, part};
use crate::ffi::{err, Error, Result};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

/// The classes of the releases read here.
pub const CLASSES: [&str; 5] = ["DFlashDraftModel", "DFlash2DraftModel", "MuseGlimmerAssistantModel", "DSparkDraftModel", "Qwen3DSparkModel"];

/// Those of them whose layers are followed by a Markov head, vLLM's name of the class and SGLang's.
const MARKOVS: [&str; 2] = ["DSparkDraftModel", "Qwen3DSparkModel"];

/// The tokens of a row that a Markov head is asked of: those of the largest logits before it (vLLM's `dspark_draft_topk`), whose rows of its second table are read, where its product with the whole
/// vocabulary would be made for one guess after another. As many as the engine's choice of a row's best tokens gives (`kern::TOPK`).
const MARKOV_CANDIDATES: usize = 64;

/// The rows of a block where the config does not say them. The one release that does not (NVIDIA's DFlash drafter of a Nemotron model) is measured by its maker at seven guesses.
const BLOCK_UNSAID: usize = 8;

/// The type of a DFlash drafter whose config says neither its vocabulary (it holds no table of one: the model's, as its readers take it) nor that a row of the
/// block reads the rows after it, which every layer's does. Transformers has its class (`modeling_muse_glimmer_assistant.py`).
const ASSISTANT: &str = "muse_glimmer_assistant";

/// The model a drafter drafts for, as far as its description turns on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Target {
    pub hidden: usize,
    pub vocab: usize,
    /// Its layers as they run, one that runs again counted again.
    pub layers: usize,
}

/// Whether the model described by `d` runs a layer more than once: a run of its blocks has several passes, or two of its blocks are made of the same tensors.
pub(crate) fn runs_again(d: &Described) -> bool {
    if d.looped.is_some_and(|l| l.passes > 1) {
        return true;
    }
    let blocks: Vec<_> = d.blocks.iter().filter(|b| !b.is_empty()).collect();
    (1..blocks.len()).any(|i| blocks[..i].contains(&blocks[i]))
}

/// The drafter in `dir` for the model described by `d`, whose layers run as `target` counts them. Its target layers are numbers of layers, and of a model that runs some again (`runs_again`) only the
/// drafter can say whether it counts those again: by the number of the model's layers.
pub(crate) fn drafter_for(dir: &std::path::Path, d: &Described, target: Target) -> Result<Drafter> {
    let c = ModelConfig::load(dir)?;
    let says = |m: &Map<String, Value>| m.get("num_target_layers").is_some_and(|v| !v.is_null());
    if runs_again(d) && !says(&c.text) && !c.text.get("dflash_config").and_then(Value::as_object).is_some_and(says) {
        return err(format!(
            "{}: the model it drafts for runs its layers more than once, and its config does not say how many it counts (num_target_layers)",
            dir.display()
        ));
    }
    drafter_in(dir, target)
}

/// A drafter's description and its weight map.
#[derive(Clone, Debug)]
pub struct Drafter {
    /// Its blocks, its context's norm (`norm_hidden`) and its final norm; `dspark` holds its form.
    pub head: MtpHead,
    pub hidden: usize,
    /// Its vocabulary, whose tokens its candidates are: the model's or its first entries.
    pub vocab: usize,
    /// Each block's roles, then the drafter's own (`names::part::DFLASH`, `DFLASH_PAIRS`).
    pub blocks: Vec<Vec<(String, Source)>>,
    pub own: Vec<(String, Source)>,
    /// Each tensor's shape as the config makes it.
    pub shapes: BTreeMap<String, Vec<usize>>,
    /// What its files hold beside those tensors (`drafter_in`; nothing where the config alone was read).
    pub tables: Tables,
}

/// What the files of a drafter hold of the two tables that the model it drafts for has too, and what of them nothing here reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tables {
    /// Its embedding and its head, by their tensors' names, and the rows of each.
    pub embed: Option<(String, usize)>,
    pub head: Option<(String, usize)>,
    /// The row of its mask token where it is kept apart from the embedding, in 16 bits, and what holds it.
    pub mask: Option<(String, Vec<u16>)>,
    /// The other tensors, by name.
    pub unread: Vec<String>,
}

/// The names of a drafter's own embedding and head.
const OWN_EMBED: &str = "embed_tokens.weight";
const OWN_HEAD: &str = "lm_head.weight";

/// The file some releases keep the embedding of a block's open places in, trained apart from their checkpoint, which is not read.
const MASK_FILE: &str = "mask_embedding.pt";

/// Refuses the drafter in `dir` where it keeps such a file: read without it, it would guess from another block than it was trained on. The folder asked is the one it was given by, for a 16-bit copy of a
/// quantized one holds its tensors alone.
pub(crate) fn mask_in_the_model(dir: &std::path::Path) -> Result<()> {
    match dir.join(MASK_FILE).exists() {
        true => err(format!(
            "the draft model in {}: the embedding of its block's open places in a file of its own ({MASK_FILE}), where it is read from the checkpoint",
            dir.display()
        )),
        false => Ok(()),
    }
}

/// The tensor a checkpoint may keep that row in, apart from the embedding.
const MASK_TENSORS: [&str; 2] = ["mask_embedding", "mask_embedding.weight"];

/// The `Tables` of the drafter in `dir`, `hidden` wide, whose open places hold the token `noise`, where the tensors `read` are read of it.
pub fn tables_in(dir: &std::path::Path, read: &BTreeSet<String>, noise: u32, hidden: usize) -> Result<Tables> {
    let what = |why: String| Error(format!("the draft model in {}: {why}", dir.display()));
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| what(e.to_string()))?;
    let table = |name: &str| -> Result<Option<(String, usize)>> {
        match ck.get(name).map(|(_, t)| &t.shape[..]) {
            None => Ok(None),
            Some(&[rows, cols]) if cols as usize == hidden && rows > noise as u64 => Ok(Some((name.to_string(), rows as usize))),
            Some(shape) => Err(what(format!("its {name} is {shape:?}, where a row {hidden} wide a token is"))),
        }
    };
    let mask = match MASK_TENSORS.iter().find_map(|&n| Some((n, ck.get(n)?.1))) {
        // (its size held first: a row is small, whatever a file's header says)
        Some((name, t)) if t.shape.iter().filter(|&&n| n != 1).eq([&(hidden as u64)]) => {
            let mut v = vec![0u16; hidden];
            ck.read_bf16(name, &mut v).map_err(|e| what(e.to_string()))?;
            Some((name.to_string(), v))
        }
        Some((name, t)) => return Err(what(format!("its {name} is {:?}, where a row of its embedding is {hidden}", t.shape))),
        None => None,
    };
    let known = |n: &str| read.contains(n) || n == OWN_EMBED || n == OWN_HEAD || mask.as_ref().is_some_and(|m| m.0 == n);
    let mut unread: Vec<String> = ck.names().filter(|&n| !known(n)).map(str::to_string).collect();
    unread.sort();
    Ok(Tables { embed: table(OWN_EMBED)?, head: table(OWN_HEAD)?, mask, unread })
}

/// How far a row of the model's table may be from a drafter's, relative to its size, and still be the same row, where the model's is held in codes: two tokens' rows are about as far apart as they are
/// large, or farther, and the codes leave a row within a small part of its size. The start says how far the furthest row was that was taken for the same.
const CODES_OFF: f64 = 0.25;

/// The rows of `own` that are not those of `of` at the same places, both [rows, `hidden`] bf16, and how far the furthest of the others is from it, relative to its size. `exact`: a row is the same where
/// each of its bits is; else `of` is decoded from codes, and a row is the same within `CODES_OFF`.
pub fn rows_apart(own: &[u16], of: &[u16], hidden: usize, exact: bool) -> (Vec<usize>, f64) {
    let (mut out, mut far) = (Vec::new(), 0f64);
    for (i, (a, b)) in own.chunks_exact(hidden).zip(of.chunks_exact(hidden)).enumerate() {
        if a == b {
            continue;
        }
        let value = |x: u16| f32::from_bits((x as u32) << 16) as f64;
        let (d, n) = a.iter().zip(b).fold((0f64, 0f64), |(d, n), (&x, &y)| (d + (value(x) - value(y)).powi(2), n + value(x).powi(2)));
        let off = (d / n).sqrt();
        // (a row that is no number, or of nothing beside one that is not, is not the same)
        if exact || off.is_nan() || off > CODES_OFF {
            out.push(i);
        } else {
            far = far.max(off);
        }
    }
    (out, far)
}

impl Drafter {
    /// The drafter's form (`kinds::DSpark`, with DFlash's parts).
    pub fn form(&self) -> &DSpark {
        self.head.dspark.as_ref().expect("a block drafter's head has its form")
    }

    /// Every tensor of the checkpoint the description reads.
    pub fn names(&self) -> BTreeSet<String> {
        self.blocks.iter().flatten().chain(&self.own).flat_map(|(_, s)| s.names()).collect()
    }
}

/// Whether the config is a block draft model's released apart from the model it drafts for, of a class read here.
pub fn is_block_drafter(c: &ModelConfig) -> bool {
    CLASSES.contains(&c.arch.as_str())
}

/// The guesses a block of the drafter whose config is `c` makes: every row's, or every row's after the first, which holds the last token chosen
/// (`sample_from_anchor`). What a run asks a round for where none is asked.
pub fn guesses_of(c: &ModelConfig) -> Option<usize> {
    let said = |n: &str| c.text.get("dflash_config").and_then(|f| f.get(n)).filter(|v| !v.is_null()).or(c.text.get(n)).filter(|v| !v.is_null());
    let block = said("block_size").map_or(Some(BLOCK_UNSAID), |v| v.as_u64().map(|n| n as usize))?;
    Some(block - (block > 0 && !said("sample_from_anchor").and_then(Value::as_bool).unwrap_or(MARKOVS.contains(&c.arch.as_str()))) as usize)
}

/// The description of the drafter in `dir`, for the model `target`, from its config and its checkpoint's headers: every tensor it reads is there, at the
/// shape the config makes, and what else is there is said (`Tables`).
pub fn drafter_in(dir: &std::path::Path, target: Target) -> Result<Drafter> {
    let label = dir.join("config.json").display().to_string();
    mask_in_the_model(dir)?;
    let have = names::index_names(dir)?;
    let mut d = describe_drafter(&ModelConfig::load(dir)?, target, Some(&have)).map_err(|e| e.context(&label))?;
    let ck = glyd_gpu::safetensors::Checkpoint::open(dir).map_err(|e| Error(format!("{}: {e}", dir.display())))?;
    for (name, shape) in &d.shapes {
        let held = ck.get(name).map(|(_, t)| t.shape.iter().map(|&n| n as usize).collect::<Vec<_>>());
        if held.as_ref() != Some(shape) {
            return err(format!("{label}: the draft model's tensor {name} is {held:?} in its files, where its config makes it {shape:?}"));
        }
    }
    d.tables = tables_in(dir, &d.names(), d.form().noise, d.hidden)?;
    Ok(d)
}

/// The description of the drafter whose config is `c`, for the model `target`. `have`: the checkpoint's tensor names, where they are known: a release may
/// name the context's product and norm as an encoder's (`encoder.fc`, `encoder.output_norm_enc`) and its first layer `midlayer`.
pub fn describe_drafter(c: &ModelConfig, target: Target, have: Option<&BTreeSet<String>>) -> Result<Drafter> {
    let what = format!("the draft model ({})", c.arch);
    if !is_block_drafter(c) {
        return err(format!("{what}: a block draft model's class is one of {}", CLASSES.join(", ")));
    }
    let assistant = c.model_type == ASSISTANT;
    if c.model_type != "qwen3" && !assistant {
        return err(format!("{what}: its layers are of the type {}, where Qwen3's (qwen3) are read", c.model_type));
    }
    let empty = Map::new();
    let nested = match c.text.get("dflash_config") {
        Some(Value::Object(o)) => o,
        Some(Value::Null) | None => &empty,
        Some(v) => return err(format!("{what}: dflash_config {v}: its settings")),
    };
    let (k, f) = (Keys::new(&c.text, &what), Keys::new(nested, &format!("{what}: dflash_config")));
    // (a setting some releases write beside the block's others and some at the top)
    let count = |name: &str| -> Result<Option<usize>> { Ok(f.opt_usize(name)?.or(k.opt_usize(name)?)) };
    if let Some(q) = k.raw("quantization_config") {
        let said = |n: &str| q.get(n).and_then(Value::as_str).unwrap_or("");
        return err(format!(
            "{what}: its weights are stored quantized ({} {}), a form the engine does not read a draft model in: take the release in 16 bits",
            said("quant_method"),
            said("quant_algo")
        ));
    }
    let block = count("block_size")?.unwrap_or(BLOCK_UNSAID);
    let noise = count("mask_token_id")?.ok_or_else(|| Error(format!("{what}: no mask_token_id, the token the block's open places are filled with")))?;
    // (the same token as a word, which the number says)
    f.raw("mask_token");
    k.raw("mask_token");
    // (who made the file)
    k.raw("specforge_artifact");
    if noise >= target.vocab {
        return err(format!("{what}: mask_token_id {noise} past the vocabulary of the model it drafts for ({})", target.vocab));
    }
    let targets = match f.raw("target_layer_ids").or(k.raw("target_layer_ids")) {
        Some(Value::Array(a)) if !a.is_empty() => a
            .iter()
            .map(|x| {
                x.as_u64().map(|n| n as usize).filter(|&n| n < target.layers).ok_or_else(|| Error(format!("{what}: target layer {x} of {}", target.layers)))
            })
            .collect::<Result<Vec<usize>>>()?,
        other => return err(format!("{what}: target_layer_ids {other:?}: the layers whose outputs it reads")),
    };
    if let Some(n) = count("num_target_layers")?.filter(|&n| n != target.layers) {
        return err(format!("{what}: it drafts for a model of {n} layers (num_target_layers), and this one has {}", target.layers));
    }
    // (a logit a head that joins the softmax of its rows: said beside the block's settings, at the top, or both)
    let (nested_sinks, sinks) = (f.bool("attention_sink_bias", false)?, k.bool("attention_sink_bias", false)?);
    let sinks = nested_sinks | sinks | k.bool("add_swa_attention_sink_bias", false)?;
    // (tables of its own: which of their rows are the model's the rows say, and `train_embed_tokens` does not: `Tables`)
    for (says, name) in [("has_embed_tokens", OWN_EMBED), ("has_lm_head", OWN_HEAD)] {
        if k.bool(says, false)? && have.is_some_and(|h| !h.contains(name)) {
            return err(format!("{what}: {says} is set, and its files hold no {name}"));
        }
    }
    // (parts of other releases that no layer here has, each refused by its key where it is on)
    f.expect("attention_mode", &Value::from("gqa"))?;
    f.expect("is_mla", &Value::Bool(false))?;
    k.expect("is_neox_style", &Value::Bool(true))?;
    k.expect("rope_is_neox_style", &Value::Bool(true))?;
    k.expect("use_gemma_norm", &Value::Bool(false))?;
    k.expect("has_own_lm_head", &Value::Bool(false))?;
    k.expect("use_aux_hidden_state", &Value::Bool(true))?;
    k.expect("logit_scale", &Value::from(1.0))?;
    let markov = MARKOVS.contains(&c.arch.as_str());
    if let Some(p) = f.str("projector_type")?.filter(|&p| !matches!((p, markov), ("dflash" | "dflash2", false) | ("dspark", true))) {
        return err(format!("{what}: a projector_type of {p}, where a {} drafter's is read", if markov { "DSpark" } else { "DFlash" }));
    }
    // (its rank said beside the block's settings or at the top)
    let rank = count("markov_rank")?.unwrap_or(0);
    if (rank > 0) != markov {
        return err(format!("{what}: a Markov head of rank {rank} (markov_rank), which a DSpark drafter has and no other"));
    }
    if let Some(form) = f.str("markov_head_type")?.or(k.str("markov_head_type")?).filter(|&t| t != "vanilla") {
        return err(format!("{what}: a Markov head of the type {form}, where the plain one (vanilla) is read"));
    }
    // (the draft layout: said twice in some releases, and then alike)
    let layout = (f.raw("sample_from_anchor").and_then(Value::as_bool), k.raw("sample_from_anchor").and_then(Value::as_bool));
    if matches!(layout, (Some(a), Some(b)) if a != b) {
        return err(format!("{what}: sample_from_anchor is {layout:?} in dflash_config and beside it"));
    }
    let fill = !layout.0.or(layout.1).unwrap_or(markov);
    if block < 2 {
        return err(format!("{what}: a block of {block} tokens, where the last token chosen and one open place at least are"));
    }
    let part_of = |a: Option<usize>, b: Option<usize>, names: &str| match (a.unwrap_or(0), b.unwrap_or(0)) {
        (0, 0) => Ok(None),
        (a, b) if a > 0 && b > 0 => Ok(Some((a, b))),
        (a, b) => err(format!("{what}: {names} of {a} and {b}: both or neither")),
    };
    let conv = part_of(f.opt_usize("conv_kernel_size")?, f.opt_usize("conv_group_size")?, "conv_kernel_size and conv_group_size")?;
    let pairs = part_of(f.opt_usize("selector_rank")?, f.opt_usize("selector_top_k")?, "selector_rank and selector_top_k")?;
    if c.arch == "DFlash2DraftModel" && (conv.is_none() || pairs.is_none()) {
        return err(format!("{what}: a DFlash2 drafter without its convolutions (conv_kernel_size) or its choice among pairs (selector_rank)"));
    }
    if markov && pairs.is_some() {
        return err(format!("{what}: a Markov head beside a choice among pairs (selector_rank)"));
    }
    let hidden = k.usize("hidden_size")?;
    if hidden != target.hidden {
        return err(format!("{what}: {hidden} wide, where the model it drafts for, whose embedding and head it reads, is {}", target.hidden));
    }
    let vocab = if assistant { k.opt_usize("vocab_size")?.unwrap_or(target.vocab) } else { k.usize("vocab_size")? };
    if let Some(n) = k.opt_usize("draft_vocab_size")?.filter(|&n| n != vocab) {
        return err(format!("{what}: a vocabulary of its own of {n} tokens (draft_vocab_size), mapped to the model's {vocab}"));
    }
    if vocab > target.vocab {
        return err(format!("{what}: a vocabulary of {vocab} tokens, where the model it drafts for has {}", target.vocab));
    }
    if let Some((taps, group)) = conv.filter(|&(taps, group)| hidden % group != 0 || taps > block) {
        return err(format!("{what}: convolutions of {taps} taps in groups of {group}, over a block of {block} rows {hidden} wide"));
    }
    if let Some((_, top)) = pairs.filter(|&(_, top)| top > vocab) {
        return err(format!("{what}: {top} candidates of a vocabulary of {vocab}"));
    }
    let pick = match (markov, pairs) {
        (true, _) => Some(PairPick { rank, top: MARKOV_CANDIDATES.min(vocab), state: false }),
        (false, p) => p.map(|(rank, top)| PairPick { rank, top, state: true }),
    };

    let layers = k.usize("num_hidden_layers")?;
    let (windows, causal) = layer_attentions(&k, &f, layers, block, assistant.then_some(false), &what)?;
    // (vLLM's key, and the reading of SGLang, which knows the one alone, where a config does not say)
    let mixed = match k.str("aux_hidden_state")?.or(f.str("aux_hidden_state")?) {
        None | Some("" | "hc_mix") => true,
        Some("hc_mean") => false,
        Some(x) => return err(format!("{what}: aux_hidden_state {x}, where what it reads of several residual streams is hc_mix or hc_mean")),
    };
    let v_scale = f.opt_f64("attention_value_scale")?.unwrap_or(1.0) as f32;
    let (embed_scale, logit_scale) = (f.opt_f64("input_embedding_scale")?.unwrap_or(1.0) as f32, f.opt_f64("output_multiplier")?.unwrap_or(1.0) as f32);
    let logit_cap = f.opt_f64("final_logit_softcapping")?.filter(|&c| c > 0.0).map(|c| c as f32);
    if markov && (logit_scale != 1.0 || logit_cap.is_some()) {
        return err(format!(
            "{what}: a scale or a cap of its logits (output_multiplier, final_logit_softcapping), which none was seen to have beside a Markov head"
        ));
    }
    f.finish()?;

    // the layers, by the builder of their kind: the config with what is said above taken out and the windows as they were read
    let mut own = c.text.clone();
    own.retain(|name, _| !DRAFTERS.contains(&name.as_str()));
    let window = windows.iter().flatten().max().copied();
    let types: Vec<&str> = windows.iter().map(|w| if w.is_some() { "sliding_attention" } else { "full_attention" }).collect();
    own.insert("layer_types".into(), Value::from(types));
    own.insert("sliding_window".into(), window.map_or(Value::Null, Value::from));
    own.insert("use_sliding_window".into(), Value::from(window.is_some()));
    own.insert("tie_word_embeddings".into(), Value::from(true));
    own.insert("vocab_size".into(), Value::from(vocab));
    // (the rotary's settings said once more, at the top or under the older name: taken out where they say the same; and a kind of rotary none has on)
    for name in ["rope_parameters", "rope_scaling"] {
        let Some(r) = own.get_mut(name).and_then(Value::as_object_mut) else { continue };
        if r.get("use_fope").is_some_and(|v| *v == Value::Bool(false) || v.is_null()) {
            r.remove("use_fope");
        }
    }
    if let Some(Value::Object(r)) = own.get("rope_parameters").cloned() {
        if own.get("rope_scaling").and_then(Value::as_object) == Some(&r) {
            own.remove("rope_scaling");
        }
        for name in ["rope_theta", "partial_rotary_factor"] {
            if own.get(name).and_then(Value::as_f64).is_some_and(|v| r.get(name).and_then(Value::as_f64) == Some(v)) {
                own.remove(name);
            }
        }
    }
    if !["rope_parameters", "rope_theta"].iter().any(|n| own.get(*n).is_some_and(|v| !v.is_null())) {
        return err(format!("{what}: no rope_parameters and no rope_theta, whose default its readers differ on"));
    }
    let mut d = llama(&own, "", "qwen3", None).map_err(|e| e.context(&what))?;
    for (l, b) in d.desc.blocks.iter_mut().step_by(2).enumerate() {
        let Body::Mixer(Mixer::Attention(a)) = &mut b.body else { return err(format!("{what}: its layer {l} has no attention")) };
        a.v_scale = v_scale;
        a.sinks = sinks;
        a.two_sided = a.window.is_some() && !causal.contains(&l);
        if assistant && a.two_sided {
            // (its class counts a key as far back as the window is wide as within it: transformers' `sliding_window_bidirectional_overlay`)
            a.window = a.window.map(|w| w + 1);
        }
    }
    let eps = d.desc.final_norm.eps;
    let mut shapes = std::mem::take(&mut d.shapes);
    shapes.retain(|n, _| n.starts_with("layers."));
    let mut blocks = std::mem::take(&mut d.blocks);
    let mut mine = names::roles(part::DFLASH, "", 0, all);
    let mut shape_of = |roles: &[(String, Source)], want: &[(&str, Vec<usize>)]| {
        for (role, shape) in want {
            if let Some((_, Source::Tensor(n))) = roles.iter().find(|(r, _)| r == role) {
                shapes.insert(n.clone(), shape.clone());
            }
        }
    };
    shape_of(&mine, &[("main_proj", vec![hidden, targets.len() * hidden]), ("main_norm", vec![hidden]), ("final_norm", vec![hidden])]);
    if let Some((taps, group)) = conv {
        for (i, roles) in blocks.iter_mut().enumerate() {
            let table = if i % 2 == 0 { part::DFLASH_ATTN_CONV } else { part::DFLASH_MLP_CONV };
            let r = names::roles(table, &names::HF.layer("", i / 2), 0, all);
            shape_of(&r, &[("conv_base", vec![2, taps, hidden]), ("conv_proj", vec![2 * taps * hidden / group, hidden])]);
            roles.extend(r);
        }
    }
    if sinks {
        let heads = k.usize("num_attention_heads")?;
        for (i, roles) in blocks.iter_mut().enumerate().step_by(2) {
            let r = names::roles(part::DFLASH_SINKS, &names::HF.layer("", i / 2), 0, all);
            shape_of(&r, &[("sinks", vec![heads])]);
            roles.extend(r);
        }
    }
    if let Some(PairPick { rank, state, .. }) = pick {
        let r = names::roles(if state { part::DFLASH_PAIRS } else { part::DSPARK_MARKOV }, "", 0, all);
        shape_of(&r, &[("pair_hidden", vec![rank, hidden]), ("pair_before", vec![vocab, rank]), ("pair_after", vec![vocab, rank])]);
        mine.extend(r);
    }
    if let Some(have) = have {
        for (_, s) in blocks.iter_mut().flatten().chain(&mut mine) {
            let Source::Tensor(n) = s else { continue };
            let other = other_name(n);
            if let Some(o) = other.filter(|o| !have.contains(n.as_str()) && have.contains(o)) {
                if let Some(shape) = shapes.remove(n.as_str()) {
                    shapes.insert(o.clone(), shape);
                }
                *n = o;
            }
        }
    }
    let flash = DFlash { fill, causal, conv: conv.map(|(taps, group)| BlockConv { taps, group }), pairs: pick, embed_scale, logit_scale, logit_cap, mixed };
    let dspark = DSpark { block, noise: noise as u32, targets, markov_rank: 0, confidence: false, after: true, flash: Some(flash) };
    let norm = Norm::rms(eps);
    let head = MtpHead { blocks: d.desc.blocks, norm_embed: norm, norm_hidden: norm, final_norm: norm, dspark: Some(dspark), input: MtpInput::Joined };
    Ok(Drafter { head, hidden, vocab, blocks, own: mine, shapes, tables: Tables::default() })
}

/// The top's keys `describe_drafter` reads, which the layers' builder is not shown.
const DRAFTERS: &[&str] = &[
    "add_swa_attention_sink_bias",
    "architectures",
    "attention_sink_bias",
    "auto_map",
    "aux_hidden_state",
    "block_size",
    "dflash_config",
    "draft_vocab_size",
    "has_embed_tokens",
    "has_lm_head",
    "has_own_lm_head",
    "is_causal",
    "is_neox_style",
    "logit_scale",
    "markov_head_type",
    "markov_rank",
    "mask_token",
    "mask_token_id",
    "max_window_layers",
    "num_target_layers",
    "quantization_config",
    "rope_is_neox_style",
    "sample_from_anchor",
    "specforge_artifact",
    "target_layer_ids",
    "train_embed_tokens",
    "use_aux_hidden_state",
    "use_gemma_norm",
    // (said again under other names, or of the training alone)
    "confidence_head_with_markov",
    "dflash_query_causal",
    "dspark_bonus_anchor",
    "dspark_fixup_head_type",
    "dspark_markov_rank",
    "eagle_aux_hidden_state_layer_ids",
    "enable_confidence_head",
    "num_aux_layers",
    "pard_token",
];

/// Each layer's window, and the layers in which a row of the block reads no row after it, as vLLM's `_resolve_layer_attention` and `_dflash_layer_causal`
/// take them from a config:
///  - a layer has a window where `layer_types` says so; with no `layer_types`, from layer `max_window_layers` on where `use_sliding_window` is set, which is
///    how the layers' config class fills the list in; and every layer has one where `dflash_config.use_swa` is set and no layer was given one;
///  - the window is `dflash_config.swa_window_size`, else `sliding_window`;
///  - a layer is causal as `is_causal` says, else as `dflash_config.causal` says, else as the config's type does (`unsaid`), else where its type
///    gives it a window (not where `use_swa` alone does).
fn layer_attentions(k: &Keys, f: &Keys, layers: usize, block: usize, unsaid: Option<bool>, what: &str) -> Result<(Vec<Option<usize>>, Vec<usize>)> {
    let (top, sliding_on, from) = (k.opt_usize("sliding_window")?, k.bool("use_sliding_window", false)?, k.opt_usize("max_window_layers")?);
    let mut sliding: Vec<bool> = match k.raw("layer_types") {
        Some(Value::Array(a)) if a.len() == layers => a
            .iter()
            .map(|t| match t.as_str() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                _ => err(format!("{what}: a layer of type {t}, where its layers' attention is full_attention or sliding_attention")),
            })
            .collect::<Result<_>>()?,
        Some(v) => return err(format!("{what}: layer_types {v}, where it has {layers} layers")),
        None if sliding_on && top.is_some() => {
            let from = from.ok_or_else(|| Error(format!("{what}: use_sliding_window with no max_window_layers and no layer_types")))?;
            (0..layers).map(|l| l >= from).collect()
        }
        None => vec![false; layers],
    };
    // (causal where nothing is said: a layer its type gives a window, not one `use_swa` alone does)
    let typed = sliding.clone();
    if f.bool("use_swa", false)? && !sliding.contains(&true) {
        sliding.fill(true);
    }
    let window = f.opt_usize("swa_window_size")?.or(top);
    let said = match (k.raw("is_causal"), f.raw("causal")) {
        (Some(v), _) | (None, Some(v)) => Some(v.as_bool().ok_or_else(|| Error(format!("{what}: is_causal or causal {v}: true or false")))?),
        (None, None) => unsaid,
    };
    let causal: Vec<usize> = (0..layers).filter(|&l| said.unwrap_or(typed[l])).collect();
    if !sliding.contains(&true) {
        return Ok((vec![None; layers], causal));
    }
    let w = window.ok_or_else(|| Error(format!("{what}: a layer with a window, and no swa_window_size and no sliding_window")))?;
    // (every row of a block lies in every other's window: a block wider than the window is no release's)
    if w < block {
        return err(format!("{what}: a window of {w} positions over a block of {block} tokens"));
    }
    Ok((sliding.iter().map(|&s| s.then_some(w)).collect(), causal))
}

/// The other name some releases give the tensor `n`, where they do.
fn other_name(n: &str) -> Option<String> {
    n.strip_prefix("fc.")
        .map(|r| format!("encoder.fc.{r}"))
        .or_else(|| n.strip_prefix("hidden_norm.").map(|r| format!("encoder.output_norm_enc.{r}")))
        .or_else(|| n.strip_prefix("layers.0.").map(|r| format!("midlayer.{r}")))
}

/// The config of a released DFlash drafter of a type of its own.
#[cfg(test)]
pub(crate) fn assistant_config() -> Value {
    let sliding = vec!["sliding_attention"; 5];
    serde_json::json!({
        "architectures": ["MuseGlimmerAssistantModel"], "attention_dropout": 0, "block_size": 16, "bos_token_id": 200000, "dtype": "bfloat16",
        "eos_token_id": 200001, "head_dim": 128, "hidden_act": "silu", "hidden_size": 6656, "intermediate_size": 19968, "layer_types": sliding,
        "mask_token_id": 201818, "max_position_embeddings": 131072, "model_type": "muse_glimmer_assistant", "num_attention_heads": 32,
        "num_hidden_layers": 5, "num_key_value_heads": 8, "pad_token_id": 200018, "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "sliding_window": 2048, "target_layer_ids": [1, 13, 25, 37, 49],
        "transformers_version": "5.15.0.dev0",
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::kinds::AttnRounding;
    use crate::runtime::reference::mtp::RefDSpark;
    use crate::runtime::reference::testing::{assert_close, fill, Fixture};
    use crate::runtime::reference::HF_TOL;
    use serde_json::json;

    fn target(hidden: usize, vocab: usize, layers: usize) -> Target {
        Target { hidden, vocab, layers }
    }

    fn described(cfg: &Value, t: Target) -> Result<Drafter> {
        describe_drafter(&ModelConfig::from_value(cfg)?, t, None)
    }

    /// The config `of` with the keys of `with` set, those of `dflash_config` within it.
    fn edited(of: &Value, with: Value) -> Value {
        let mut c = of.clone();
        for (k, v) in with.as_object().unwrap() {
            match (k.as_str(), v.as_object()) {
                ("dflash_config", Some(o)) => {
                    c.as_object_mut().unwrap().entry("dflash_config").or_insert_with(|| json!({})).as_object_mut().unwrap().extend(o.clone())
                }
                _ => c[k] = v.clone(),
            }
        }
        c
    }

    /// The recorded drafter `case` in fp32 with its drawn weights, the context it was recorded on, and its embedding and head.
    fn recorded(case: &str) -> (Fixture, RefDSpark, Vec<Vec<f32>>, Vec<f32>, Vec<f32>) {
        let f = Fixture::load(case);
        let drawn: BTreeSet<String> = f.j["tensors"].as_object().unwrap().keys().filter(|n| *n != "embed" && *n != "head").cloned().collect();
        let c = ModelConfig::from_value(&f.j["config"]).unwrap();
        let mut d = describe_drafter(&c, target(32, 61, 6), Some(&drawn)).unwrap_or_else(|e| panic!("{}", e.msg));
        for b in &mut d.head.blocks {
            if let Body::Mixer(Mixer::Attention(a)) = &mut b.body {
                a.rounding = AttnRounding::F32;
            }
        }
        // (every tensor the description names is one of the recorded drafter's at its shape, and the other way about, the model's two aside)
        assert_eq!(d.names(), drawn, "{case}");
        assert_eq!(d.shapes, drawn.iter().map(|n| (n.clone(), f.tensor(n).0)).collect(), "{case}");
        let (n, width) = (f.usize("context"), d.form().targets.len() * 32);
        let context = fill("context", n * width, -1.0, 1.0).chunks(width).map(<[f32]>::to_vec).collect();
        let r = RefDSpark::apart(&d, &|n: &str| Some(f.tensor(n))).unwrap_or_else(|e| panic!("{}", e.msg));
        let (embed, head) = (f.tensor("embed").1, f.tensor("head").1);
        (f, r, context, embed, head)
    }

    fn tokens(f: &Fixture) -> Vec<u32> {
        f.j["tokens_drafted"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect()
    }

    /// A DFlash2 drafter's block on the reference is vLLM's, on the same drawn weights and context: every guess's logits, the scores its candidates have
    /// after the token chosen before it, and the tokens; and not the largest logits', so that the choice among pairs is what the test holds.
    #[test]
    fn a_dflash2_block_is_the_recorded_one() {
        let (f, mut r, context, embed, head) = recorded("dflash2");
        let got = r.draft(&context, f.usize("anchor") as u32, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((got.tokens.clone(), got.tokens.len()), (tokens(&f), 5));
        assert_close(&got.base.concat(), &f.f32s("output"), HF_TOL, "the logits");
        let (scores, top) = (f.f32s("scores"), 5);
        let cand: Vec<Vec<usize>> =
            f.j["candidates"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|c| c.as_u64().unwrap() as usize).collect()).collect();
        let mut before = 0;
        for (j, row) in cand.iter().enumerate() {
            let want = &scores[(j * top + before) * top..][..top];
            assert_close(&row.iter().map(|&c| got.logits[j][c]).collect::<Vec<_>>(), want, 2.0 * HF_TOL, &format!("guess {j}'s scores"));
            assert_eq!(got.logits[j].iter().filter(|z| z.is_finite()).count(), top);
            before = row.iter().position(|&c| c == got.tokens[j] as usize).unwrap();
        }
        let plain: Vec<u32> = cand.iter().map(|r| r[0] as u32).collect();
        assert_ne!(got.tokens, plain);
    }

    /// A DFlash drafter's block whose every row guesses the token after its own: one layer causal inside the block and windowed, one not; the embedding
    /// and the logits scaled and the logits capped, by the drafter's own config.
    #[test]
    fn a_dflash_block_is_the_recorded_one() {
        let (f, mut r, context, embed, head) = recorded("dflash");
        let got = r.draft(&context, f.usize("anchor") as u32, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((got.tokens.clone(), got.tokens.len()), (tokens(&f), 4));
        assert_close(&got.base.concat(), &f.f32s("output"), HF_TOL, "the logits");
    }

    /// A DSpark drafter's block, every layer causal in a window with a sink a head: every guess's logits, their scores with the Markov head's part after the token chosen before
    /// it, and the tokens, some of which are not their row's largest logit; and the sinks are read.
    #[test]
    fn a_dspark_block_is_the_recorded_one() {
        let (f, mut r, context, embed, head) = recorded("dspark");
        let anchor = f.usize("anchor") as u32;
        let got = r.draft(&context, anchor, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((got.tokens.clone(), got.tokens.len()), (tokens(&f), 5));
        assert_close(&got.base.concat(), &f.f32s("output"), HF_TOL, "the logits");
        assert_close(&got.logits.concat(), &f.f32s("scores"), 2.0 * HF_TOL, "the scores");
        let largest = |z: &Vec<f32>| (0..z.len()).fold(0, |b, t| if z[t] > z[b] { t } else { b }) as u32;
        assert_ne!(got.tokens, got.base.iter().map(largest).collect::<Vec<_>>());
        let mut bare = recorded("dspark").1;
        for b in bare.blocks.iter_mut().step_by(2) {
            let Body::Mixer(Mixer::Attention(a)) = &mut b.block.body else { panic!("{:?}", b.block.body) };
            a.sinks = false;
        }
        assert_ne!(bare.draft(&context, anchor, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg)).base, got.base);
    }

    /// A drafter of a type of its own is what its release's class makes of the same weights, context and tokens, as its generator drives it: a block after 12
    /// positions, then one after 15, both past the window of 8, whose edge the test then finds.
    #[test]
    fn a_block_of_its_own_type_is_its_classes() {
        let (f, mut r, context, embed, head) = recorded("muse_glimmer_assistant");
        let mut run = |c: &[Vec<f32>], last: u32| r.draft(c, last, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg));
        let first = run(&context[..f.usize("first_context")], f.usize("first_anchor") as u32);
        assert_close(&first.base.concat(), &f.f32s("first_output"), HF_TOL, "the first block's logits");
        let got = run(&context, f.usize("anchor") as u32);
        assert_eq!((got.tokens.clone(), got.tokens.len()), (tokens(&f), 5));
        assert_close(&got.base.concat(), &f.f32s("output"), HF_TOL, "the second block's logits");
        // (the block's first row, at position 15, reads the context from position 7 on, and no row from position 6)
        let mut moved = |at: usize| {
            let mut c = context.clone();
            c[at] = vec![0.5; 96];
            run(&c, f.usize("anchor") as u32).base != got.base
        };
        assert_eq!((moved(6), moved(7)), (false, true));
    }

    /// What the recorded blocks turn on, each taken away: the test above would see it.
    #[test]
    fn each_part_of_a_block_moves_its_logits() {
        let (f, _, context, embed, head) = recorded("dflash2");
        let run = |edit: &dyn Fn(&mut RefDSpark)| {
            let (_, mut r, ..) = recorded("dflash2");
            edit(&mut r);
            r.draft(&context, 7, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg)).base
        };
        let as_is = run(&|_| {});
        let flash = |r: &mut RefDSpark, g: &dyn Fn(&mut DFlash)| g(r.head.dspark.as_mut().unwrap().flash.as_mut().unwrap());
        assert_ne!(run(&|r| flash(r, &|f| f.causal = vec![0, 1])), as_is, "the rows after a row");
        assert_ne!(run(&|r| flash(r, &|f| f.conv = None)), as_is, "the convolutions");
        assert_ne!(run(&|r| flash(r, &|f| f.embed_scale = 2.0)), as_is, "the embedding's factor");
        // (the window of 8: the last row, at position 14, reads the context from position 7 on, and the first, at 9, from position 2)
        let (from, mut far, mut near) = (f.usize("context"), context.clone(), context.clone());
        far[1] = vec![0.5; 96];
        near[from - 1] = vec![0.5; 96];
        let with = |c: &[Vec<f32>]| recorded("dflash2").1.draft(c, 7, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg)).base;
        assert_eq!(with(&far), as_is);
        assert_ne!(with(&near), as_is);
    }

    /// Each layer's window and causality, from every form a release's config says them in, as vLLM's rule reads them.
    #[test]
    fn a_drafters_layers_are_read_as_the_reference_reads_them() {
        let base = &Fixture::load("dflash").j["config"];
        for form in Fixture::load("dflash_layers").j["forms"].as_array().unwrap() {
            let mut c = base.clone();
            for k in ["layer_types", "sliding_window", "use_sliding_window", "max_window_layers"] {
                c.as_object_mut().unwrap().remove(k);
            }
            c["num_hidden_layers"] = json!(3);
            c = edited(&edited(&c, form["config"].clone()), json!({"dflash_config": form["dflash_config"]}));
            let d = described(&c, target(32, 61, 6)).unwrap_or_else(|e| panic!("{form}: {}", e.msg));
            let causal = &d.form().flash.as_ref().unwrap().causal;
            for (l, want) in form["layers"].as_array().unwrap().iter().enumerate() {
                let Body::Mixer(Mixer::Attention(a)) = &d.head.blocks[2 * l].body else { panic!("layer {l}") };
                assert_eq!(json!([a.window, causal.contains(&l)]), *want, "{form}: layer {l}");
                assert_eq!(a.two_sided, a.window.is_some() && !causal.contains(&l), "{form}: layer {l}");
            }
        }
    }

    /// A released DFlash2 drafter's config: its form, and its tensors, which take the bytes of the release's file but its header's.
    #[test]
    fn a_released_drafter_describes() {
        let c = json!({
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5,
            "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-05,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "vocab_size": 202048, "max_position_embeddings": 1048576,
            "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": false, "is_causal": false, "num_target_layers": 52,
            "bos_token_id": 200000, "eos_token_id": [200001, 200008], "pad_token_id": 200018,
            "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2,
                "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16},
            "dtype": "bfloat16", "sliding_window": 2048, "use_sliding_window": true, "max_window_layers": 5, "layer_types": ["sliding_attention",
                "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"], "use_cache": false,
        });
        let t = target(6656, 202048, 52);
        let d = described(&c, t).unwrap_or_else(|e| panic!("{}", e.msg));
        let s = d.form();
        assert_eq!((s.block, s.guesses(), s.noise, s.targets.clone(), s.after), (16, 15, 201818, vec![1, 13, 25, 37, 49], true));
        let f = s.flash.as_ref().unwrap();
        assert_eq!((f.conv, f.pairs), (Some(BlockConv { taps: 2, group: 16 }), Some(PairPick { rank: 256, top: 16, state: true })));
        assert_eq!((f.causal.len(), f.embed_scale, f.logit_scale, f.logit_cap), (0, 1.0, 1.0, None));
        assert_eq!((d.head.blocks.len(), d.names().len(), d.shapes.len()), (10, 81, 81));
        assert_eq!(d.names(), d.shapes.keys().cloned().collect());
        // (the release's file in bf16: 5,544,328,424 bytes, 8,936 of them its header)
        assert_eq!(2 * d.shapes.values().map(|s| s.iter().product::<usize>()).sum::<usize>(), 5_544_328_424 - 8_936);
        // (a quantized release of it, in its own words; and the same drafter beside a model it was not made for)
        let nvfp4 = json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16}});
        let refused = |c: &Value, t: Target, words: &str| {
            let e = described(c, t).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{e}");
        };
        refused(&edited(&c, nvfp4), t, "its weights are stored quantized (modelopt W4A16_NVFP4)");
        refused(&c, target(6656, 202048, 48), "target layer 49 of 48");
        refused(&c, target(6656, 202048, 60), "a model of 52 layers (num_target_layers), and this one has 60");
        refused(&c, target(4096, 202048, 52), "6656 wide, where the model it drafts for");
        refused(&c, target(6656, 200000, 52), "mask_token_id 201818 past the vocabulary");
        // (keys no reader of it takes, and parts that are not run)
        refused(&edited(&c, json!({"dflash_config": {"new_part": 1}})), t, "dflash_config: config key new_part is not understood");
        refused(&edited(&c, json!({"new_part": 1})), t, "config key new_part is not understood");
        refused(&edited(&c, json!({"markov_rank": 8})), t, "a Markov head of rank 8 (markov_rank), which a DSpark drafter has and no other");
        refused(&edited(&c, json!({"dflash_config": {"selector_rank": 0}})), t, "selector_rank and selector_top_k of 0 and 16");
        refused(&edited(&c, json!({"dflash_config": {"conv_kernel_size": 0, "conv_group_size": 0}})), t, "a DFlash2 drafter without its convolutions");
        refused(&edited(&c, json!({"sliding_window": 8})), t, "a window of 8 positions over a block of 16 tokens");
        refused(&edited(&c, json!({"model_type": "llama"})), t, "layers are of the type llama");
        refused(&edited(&c, json!({"sample_from_anchor": true, "dflash_config": {"sample_from_anchor": false}})), t, "sample_from_anchor is");
    }

    /// A released DFlash drafter of a type of its own, whose config says neither its vocabulary nor that its rows read each other both ways: the same layers as the
    /// DFlash2 drafter's above, without the convolutions and the choice among pairs.
    #[test]
    fn a_released_drafter_of_its_own_type_describes() {
        let c = super::assistant_config();
        let d = described(&c, target(6656, 202048, 52)).unwrap_or_else(|e| panic!("{}", e.msg));
        let (s, f) = (d.form(), d.form().flash.as_ref().unwrap());
        assert_eq!((s.block, s.guesses(), s.noise, s.targets.clone(), s.after, d.vocab), (16, 15, 201818, vec![1, 13, 25, 37, 49], true, 202048));
        // (what a run asks a round for: the block's guesses, one more where its first row guesses too)
        let guesses = |c: &Value| guesses_of(&ModelConfig::from_value(c).unwrap());
        assert_eq!((guesses(&c), guesses(&edited(&c, json!({"sample_from_anchor": true})))), (Some(15), Some(16)));
        assert_eq!(guesses(&edited(&c, json!({"block_size": null, "dflash_config": {"block_size": 8}}))), Some(7));
        assert_eq!((f.conv, f.pairs, f.causal.len(), f.fill), (None, None, 0, true));
        for b in d.head.blocks.iter().step_by(2) {
            let Body::Mixer(Mixer::Attention(a)) = &b.body else { panic!("{:?}", b.body) };
            assert_eq!((a.window, a.two_sided), (Some(2049), true));
        }
        // (the release's file in bf16, but its header)
        assert_eq!(2 * d.shapes.values().map(|s| s.iter().product::<usize>()).sum::<usize>(), 5_111_976_608 - 6_304);
        // (one of the plain type says its vocabulary)
        let e = described(&edited(&c, json!({"model_type": "qwen3"})), target(6656, 202048, 52)).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("vocab_size"), "{e}");
    }

    /// A released DSpark drafter's config, NVIDIA's of a Nemotron model (its weights read into 16 bits: `quantized`), and the same maker's DFlash drafter's, which does not say its block: their forms, and
    /// their tensors at the shapes of the releases' files.
    #[test]
    fn a_released_dspark_drafter_describes() {
        let layers = ["sliding_attention"; 6];
        let c = json!({
            "architectures": ["Qwen3DSparkModel"], "attention_bias": false, "attention_sink_bias": true, "block_size": 8,
            "dflash_config": {"attention_sink_bias": true, "causal": true, "mask_token_id": 990, "swa_window_size": 1024,
                "target_layer_ids": [1, 5, 19, 29, 41, 51], "use_swa": true, "sample_from_anchor": false},
            "dflash_query_causal": true, "draft_vocab_size": null, "dspark_bonus_anchor": true, "dspark_fixup_head_type": "markov", "dspark_markov_rank": 512,
            "dtype": "bfloat16", "eagle_aux_hidden_state_layer_ids": [2, 6, 20, 30, 42, 52], "has_embed_tokens": true, "has_lm_head": false, "head_dim": 128,
            "hidden_act": "silu", "hidden_size": 2688, "intermediate_size": 6144, "layer_types": layers, "markov_head_type": "vanilla", "markov_rank": 512,
            "mask_token_id": 990, "max_position_embeddings": 1048576, "model_type": "qwen3", "num_attention_heads": 32, "num_aux_layers": 6,
            "num_hidden_layers": 6, "num_key_value_heads": 2, "pard_token": 990, "rms_norm_eps": 1e-06, "rope_parameters": null, "rope_theta": 10000,
            "sliding_window": 1024, "target_layer_ids": [1, 5, 19, 29, 41, 51], "train_embed_tokens": false, "transformers_version": "5.5.3",
            "use_cache": false, "vocab_size": 131072, "sample_from_anchor": false,
        });
        let t = target(2688, 131_072, 52);
        let d = described(&c, t).unwrap_or_else(|e| panic!("{}", e.msg));
        let (s, f) = (d.form(), d.form().flash.as_ref().unwrap());
        assert_eq!((s.block, s.guesses(), s.noise, s.targets.clone(), s.markov_rank, f.fill), (8, 7, 990, vec![1, 5, 19, 29, 41, 51], 0, true));
        assert_eq!((f.pairs, f.causal.clone(), f.conv, f.mixed), (Some(PairPick { rank: 512, top: 64, state: false }), (0..6).collect(), None, true));
        for b in d.head.blocks.iter().step_by(2) {
            let Body::Mixer(Mixer::Attention(a)) = &b.body else { panic!("{:?}", b.body) };
            assert_eq!((a.window, a.two_sided, a.sinks, a.heads, a.kv_heads), (Some(1024), false, true, 32, 2));
        }
        assert_eq!(d.shapes["layers.5.self_attn.attention_sink_bias"], [32]);
        assert_eq!(
            (d.shapes["markov_head.markov_w1.weight"].clone(), d.shapes["markov_head.markov_w2.weight"].clone()),
            (vec![131_072, 512], vec![131_072, 512])
        );
        // (the context's product and two norms, twelve tensors a layer, and the Markov head's two)
        assert_eq!((d.names().len(), d.shapes["fc.weight"].clone()), (3 + 6 * 12 + 2, vec![2688, 16128]));
        assert_eq!(d.names(), d.shapes.keys().cloned().collect());
        // (DSpark's own layout where the config does not say one: the first row guesses too)
        let guesses = |c: &Value| guesses_of(&ModelConfig::from_value(c).unwrap());
        let unsaid = edited(&c, json!({"sample_from_anchor": null, "dflash_config": {"sample_from_anchor": null}}));
        assert_eq!((guesses(&c), guesses(&unsaid), described(&unsaid, t).unwrap().form().guesses()), (Some(7), Some(8), 8));
        let refused = |c: &Value, words: &str| {
            let e = described(c, t).map(|_| ()).unwrap_err().msg;
            assert!(e.contains(words), "{e}");
        };
        // (it holds a table of the model's: its files have to have what its config says, and what the rows are they say themselves, whatever `train_embed_tokens` is)
        let have = |more: &[&str]| -> BTreeSet<String> { d.names().into_iter().chain(more.iter().map(|n| n.to_string())).collect() };
        let held = |c: &Value, more: &[&str]| describe_drafter(&ModelConfig::from_value(c).unwrap(), t, Some(&have(more))).map(|_| ()).map_err(|e| e.msg);
        assert_eq!(held(&c, &[OWN_EMBED]), Ok(()));
        assert_eq!(held(&edited(&c, json!({"train_embed_tokens": true})), &[OWN_EMBED]), Ok(()));
        assert!(held(&c, &[]).unwrap_err().contains("has_embed_tokens is set, and its files hold no embed_tokens.weight"));
        assert!(held(&edited(&c, json!({"has_lm_head": true})), &[OWN_EMBED]).unwrap_err().contains("its files hold no lm_head.weight"));
        refused(&edited(&c, json!({"markov_head_type": "gated"})), "a Markov head of the type gated");
        refused(&edited(&c, json!({"markov_rank": 0})), "a Markov head of rank 0");
        refused(&edited(&c, json!({"dflash_config": {"output_multiplier": 0.5}})), "a scale or a cap of its logits");
        refused(&edited(&c, json!({"quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4"}})), "its weights are stored quantized");

        let full = ["full_attention"; 6];
        let plain = edited(
            &c,
            json!({
                "architectures": ["DFlashDraftModel"], "attention_sink_bias": false, "block_size": null, "dspark_fixup_head_type": null, "dspark_markov_rank": null,
                "layer_types": full, "markov_rank": null, "markov_head_type": null, "sliding_window": null, "dflash_query_causal": false,
                "rope_parameters": {"factor": 128.0, "original_max_position_embeddings": 8192, "rope_theta": 10000, "rope_type": "yarn"},
                "dflash_config": {"attention_sink_bias": false, "causal": false, "swa_window_size": null, "use_swa": false},
            }),
        );
        let d = described(&plain, t).unwrap_or_else(|e| panic!("{}", e.msg));
        let (s, f) = (d.form(), d.form().flash.as_ref().unwrap());
        assert_eq!((s.block, s.guesses(), guesses(&plain), f.pairs, f.causal.len()), (8, 7, Some(7), None, 0));
        assert_eq!(d.names().len(), 3 + 6 * 11);
        let Body::Mixer(Mixer::Attention(a)) = &d.head.blocks[0].body else { panic!("{:?}", d.head.blocks[0].body) };
        assert!((a.window, a.sinks) == (None, false) && matches!(a.rope.as_ref().unwrap().scaling, crate::runtime::kinds::RopeScaling::Yarn { .. }), "{a:?}");
    }

    /// The whole configs of three releases (tests/runtime/drafters.json, without what says how their weights are stored) are described, each with every key it has.
    #[test]
    fn whole_configs_of_releases_describe() {
        let all = Fixture::load("drafters").j;
        let of = |name: &str, t: Target| described(&all[name], t).unwrap_or_else(|e| panic!("{name}: {}", e.msg));
        let shape = |d: &Drafter| (d.form().block, d.form().guesses(), d.form().targets.clone(), d.form().flash.as_ref().unwrap().pairs);
        let nemo = target(2688, 131_072, 52);
        let taps = vec![1, 5, 19, 29, 41, 51];
        assert_eq!(shape(&of("a DSpark release", nemo)), (8, 7, taps.clone(), Some(PairPick { rank: 512, top: 64, state: false })));
        assert_eq!(shape(&of("a DFlash release", nemo)), (8, 7, taps, None));
        let two = of("a DFlash2 release", target(2048, 248_320, 40));
        assert_eq!(shape(&two), (8, 7, vec![19, 23, 27, 31, 35], Some(PairPick { rank: 256, top: 16, state: true })));
        assert_eq!((two.form().flash.as_ref().unwrap().causal.len(), two.form().flash.as_ref().unwrap().conv.is_some()), (5, true));
        // (its layers are counted as they run)
        let twice = "a DFlash2 release of a model that runs its layers twice";
        assert_eq!(of(twice, target(3072, 166_144, 44)).form().targets, [1, 10, 22, 32, 40]);
        let e = described(&all[twice], target(3072, 166_144, 22)).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("target layer 22 of 22"), "{e}");
        let mut fope = all["a DFlash2 release"].clone();
        fope["rope_parameters"]["use_fope"] = json!(true);
        assert!(described(&fope, target(2048, 248_320, 40)).is_err());
    }

    /// The other names some releases give the context's product and norm and the first layer: read where the checkpoint has them, at the same shapes.
    #[test]
    fn the_context_under_an_encoders_names() {
        let c = ModelConfig::from_value(&Fixture::load("dflash2").j["config"]).unwrap();
        let plain = describe_drafter(&c, target(32, 61, 6), None).unwrap();
        let have: BTreeSet<String> = plain
            .names()
            .iter()
            .map(|n| n.replace("hidden_norm.", "encoder.output_norm_enc.").replace("layers.0.", "midlayer."))
            .map(|n| if n == "fc.weight" { "encoder.fc.weight".to_string() } else { n })
            .collect();
        let d = describe_drafter(&c, target(32, 61, 6), Some(&have)).unwrap();
        assert_eq!((d.names(), d.shapes["encoder.fc.weight"].clone()), (have.clone(), vec![32, 96]));
        assert_eq!(d.shapes.keys().cloned().collect::<BTreeSet<_>>(), have);
        assert_eq!(describe_drafter(&c, target(32, 61, 6), Some(&plain.names())).unwrap().names(), plain.names());
    }

    /// A release whose mask token's row alone is not the model's, whatever its config says of who trained it: that row is found, by its bits and beside a model held in codes; a row kept in
    /// a tensor of its own is that token's; and a tensor that nothing reads is named.
    #[test]
    fn the_rows_that_are_a_drafters_own_are_found() {
        const D: usize = 16;
        let bits = |v: &[f32]| -> Vec<u16> { v.iter().map(|x| (x.to_bits() >> 16) as u16).collect() };
        let model = bits(&fill("the model's embedding", 12 * D, -1.0, 1.0));
        let mut own = model.clone();
        own[9 * D..10 * D].copy_from_slice(&bits(&fill("a mask token's row", D, -1.5, 1.5)));
        assert_eq!(rows_apart(&own, &model, D, true), (vec![9], 0.0));
        assert_eq!(rows_apart(&model, &model, D, true), (vec![], 0.0));
        // (codes: each value a little off, which bits would take for a table of its own)
        let codes: Vec<u16> = model.iter().map(|&x| bits(&[f32::from_bits((x as u32) << 16) * 1.05])[0]).collect();
        let (apart, far) = rows_apart(&own, &codes, D, false);
        assert!(apart == [9] && far > 0.03 && far < 0.07, "{apart:?} {far}");
        assert_eq!(rows_apart(&own, &codes, D, true).0.len(), 12);
        // (a row that is no number, and one of nothing beside one that is not)
        let mut odd = model.clone();
        odd[0] = 0x7fc0;
        odd[2 * D..3 * D].fill(0);
        assert_eq!(rows_apart(&odd, &codes, D, false).0, [0, 2]);

        let dir = std::env::temp_dir().join(format!("glyd-own-rows-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let row = &own[9 * D..10 * D];
        let write = |mask: &str| {
            let (table, row, other) = (bytes(&own), bytes(row), bytes(&model[..D]));
            let tensors = [
                (OWN_EMBED, "BF16", vec![12u64, D as u64], &table[..]),
                ("norm.weight", "BF16", vec![D as u64], &other[..]),
                ("confidence_head.weight", "BF16", vec![1, D as u64], &other[..]),
                (mask, "BF16", vec![D as u64], &row[..]),
            ];
            crate::pack::write_safetensors(&dir.join("model.safetensors"), &[], &tensors[..if mask.is_empty() { 3 } else { 4 }])
                .unwrap_or_else(|e| panic!("{}", e.msg));
        };
        let read: BTreeSet<String> = ["norm.weight".to_string()].into();
        let tables = |noise: u32, hidden: usize| tables_in(&dir, &read, noise, hidden).map_err(|e| e.msg);
        let known = Tables { embed: Some((OWN_EMBED.into(), 12)), head: None, mask: None, unread: vec!["confidence_head.weight".into()] };
        write("");
        assert_eq!(tables(9, D), Ok(known.clone()));
        assert!(tables(12, D).unwrap_err().contains("embed_tokens.weight is [12, 16]"));
        write("mask_embedding");
        assert_eq!(tables(9, D), Ok(Tables { mask: Some(("mask_embedding".into(), row.to_vec())), ..known }));
        assert!(tables(9, D / 2).unwrap_err().contains("its mask_embedding is [16], where a row of its embedding is 8"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The checks' small random drafter opens from its files beside the model it was drawn for, and drafts on the reference: not one token over and over, and
    /// other ones after another context. Files of another shape than its config makes are refused by the tensor's name, and an
    /// embedding of the block's open places in a file of its own by the file's.
    #[cfg(feature = "dev")]
    #[test]
    fn a_small_random_drafter_opens_and_drafts() {
        let dir = std::env::temp_dir().join(format!("glyd-block-drafter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (model, own) = (dir.join("model"), dir.join("drafter"));
        crate::logits::dense_random(&model).unwrap_or_else(|e| panic!("{}", e.msg));
        crate::logits::block_drafter_random(&model, &own).unwrap_or_else(|e| panic!("{}", e.msg));
        let t = target(1024, 4096, 4);
        let d = drafter_in(&own, t).unwrap_or_else(|e| panic!("{}", e.msg));
        assert_eq!((d.form().block, d.form().guesses(), d.form().targets.clone()), (16, 15, vec![0, 2, 3]));
        let (of, ck) = (glyd_gpu::safetensors::Checkpoint::open(&model).unwrap(), glyd_gpu::safetensors::Checkpoint::open(&own).unwrap());
        let read = |ck: &glyd_gpu::safetensors::Checkpoint, n: &str| {
            let shape: Vec<usize> = ck.get(n)?.1.shape.iter().map(|&x| x as usize).collect();
            let mut v = vec![0u16; shape.iter().product()];
            ck.read_bf16(n, &mut v).ok()?;
            Some((shape, v.iter().map(|&x| f32::from_bits((x as u32) << 16)).collect::<Vec<f32>>()))
        };
        let table = |n: &str| read(&of, n).unwrap_or_else(|| panic!("no {n}")).1;
        let (embed, head) = (table("model.embed_tokens.weight"), table("lm_head.weight"));
        let draft = |seed: &str| {
            let context: Vec<Vec<f32>> = fill(seed, 5 * 3 * 1024, -1.0, 1.0).chunks(3 * 1024).map(<[f32]>::to_vec).collect();
            let mut r = RefDSpark::apart(&d, &|n: &str| read(&ck, n)).unwrap_or_else(|e| panic!("{}", e.msg));
            r.draft(&context, 17, &embed, &head).unwrap_or_else(|e| panic!("{}", e.msg)).tokens
        };
        let (a, b) = (draft("one"), draft("another"));
        assert_eq!((a.len(), b.len()), (15, 15));
        assert!(a.iter().collect::<BTreeSet<_>>().len() > 4, "{a:?}");
        assert_ne!(a, b);
        assert_eq!(d.tables, Tables::default());
        std::fs::write(own.join(MASK_FILE), b"").unwrap();
        let e = drafter_in(&own, t).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("open places in a file of its own (mask_embedding.pt)"), "{e}");
        std::fs::remove_file(own.join(MASK_FILE)).unwrap();
        let config = std::fs::read_to_string(own.join("config.json")).unwrap();
        std::fs::write(own.join("config.json"), config.replace("\"selector_rank\": 64", "\"selector_rank\": 32")).unwrap();
        let e = drafter_in(&own, t).map(|_| ()).unwrap_err().msg;
        assert!(e.contains("candidate_selector.") && e.contains("where its config makes it"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
