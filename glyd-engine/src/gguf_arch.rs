//! A GGUF file's architecture in the engine's terms (#557): for each family the engine runs from safetensors whose GGUF form llama.cpp's converter defines, a
//! row of one table that turns the file's metadata into the config.json the family's release has, and the file's tensors into the release's tensors under
//! their Hugging Face names, so that the one description builder (src/runtime/describe.rs) makes of the file the description it makes of the release. A row is
//! data, not code: the config keys and the metadata each is read from (`Get`), the stored tensors one tensor of the converter's holds (`ROWS[..].splits`), and
//! each stored name with the release's name it is and what the converter did to its rows or values (`Op`), which is undone (a release's tensor the
//! converter stores as two is joined back: `Op::Join`). A family the converter changes past undoing, or whose GGUF form the table does not map, is
//! refused by name with the reason (`REFUSED`).
//!
//! What every architecture shares is not in a row: llama.cpp's standard metadata keys and tensor names (`gguf_base`) are read for every file and
//! aligned to the family's description, and a row holds only its family's exceptions (a key its release names otherwise or the file does not
//! hold, a name no shared table has, a value the converter changed). An architecture no row names is read from the shared keys and names alone
//! (`GENERIC`), and refused, naming what did not align, where they do not suffice.
//!
//! Every count and size taken from the file is checked before it is used: a tensor's rows are computed one at a time when its bytes are written (`Out::row`),
//! never listed from a number the file gives, and a key whose value does not fit is refused in words.

use crate::gguf::{Gguf, Tensor, Value as M};
use crate::ui::{Done, Refusal};
use serde_json::{Map, Value};

/// The reading's version: a directory made of a GGUF by an earlier one is made again (`gguf::materialize`'s key).
pub const VERSION: &str = "gguf-arch 3";

/// A config key's value, read from the file (`{arch}.KEY`: the file's architecture's own keys).
#[derive(Clone, Copy, Debug)]
pub enum Get {
    /// A count the file must give.
    U(&'static str),
    /// A count where the file gives one.
    Uo(&'static str),
    /// A number the file must give (llama.cpp writes them as f32: read back as the shortest decimal that is that f32).
    F(&'static str),
    /// A number where the file gives one.
    Fo(&'static str),
    /// The value every release of the family has, which the file does not say (JSON text).
    Lit(&'static str),
    /// `a` less `b` (where the file gives `b`): the layers, less the draft layers the converter counts with them.
    Less(&'static str, &'static str),
    /// `a` over `b`, two counts (a value head's width from the heads' total).
    Div(&'static str, &'static str),
    /// Half of a count (a window the release says as its reach on either side of a token and the converter writes whole); an odd one is refused.
    Half(&'static str),
    /// `a` over `b` as a fraction (the rotated share of a head: `rope.dimension_count` over `attention.key_length`).
    Ratio(&'static str, &'static str),
    /// A count, or a list of one a layer: its first (the feed-forward width of a family that writes a list where some layers are wider).
    First(&'static str),
    /// Whether a list of one a layer holds more than one value.
    Varies(&'static str),
    /// A list of booleans, one a layer: `yes` where true, `no` where false (`layer_types` from the sliding window's pattern), as many as the config's
    /// `num_hidden_layers` (the converter adds the draft layers to some).
    Kinds(&'static str, &'static str, &'static str),
    /// A count, or a list of one a layer (`a`), at the layers where the list of booleans `b` is `want` (a family's KV heads of its sliding layers, and of its
    /// global ones). Nothing where no layer is.
    At(&'static str, &'static str, bool),
    /// The first three of a list of counts (the M-RoPE sections, which the converter pads to four).
    Three(&'static str),
    /// The head's width: `attention.key_length`, else the width over the heads.
    HeadDim,
    /// The rows of the embedding.
    Vocab,
    /// Whether the head is the embedding: the file has no `output.weight`.
    Tied,
    /// Whether some layer has the tensor `blk.N.<suffix>` (a feature the converter writes no key for).
    Has(&'static str),
    /// Whether some layer has `blk.N.<a>` and not `blk.N.<b>` (Gemma 4's global layers, whose keys are their values: no value product).
    Lacks(&'static str, &'static str),
    /// The rotated share of a head whose frequencies the converter writes as a table (`rope_freqs.weight`: a 1 for each rotated pair, 1e30 for the others),
    /// the head's width `key`'s: needs the table's values.
    Rotated(&'static str, &'static str),
    /// true or false where the file gives it.
    Bo(&'static str),
    /// A number, or a list of one a layer: its first.
    FirstF(&'static str),
    /// Per layer, `yes` where the layer has the tensor `blk.N.<suffix>`, else `no` (the converter writes no key for it).
    KindsOf(&'static str, &'static str, &'static str),
    /// Per layer, the count `a` where the list of booleans `p` is true, else `b` (a family's head widths of its two sorts of layer).
    Pick(&'static str, &'static str, &'static str),
    /// Per layer, the window [w - 1, 0] where the list of booleans `p` is true (`w` the key's window, which counts the query's own position), else the
    /// whole context [-1, 0].
    Windows(&'static str, &'static str),
    /// The layers `0..n`, `n` the count (the leading dense layers as a list of them).
    Range(&'static str),
    /// The layers where a list of booleans is `want` (the layers with no rotary as a list of them).
    Where(&'static str, bool),
    /// The largest of a count or a list of one a layer (a family's KV heads, 0 at its layers with no attention).
    Max(&'static str),
    /// Per layer, `none` where the list of counts `kv` is 0 (a layer with no attention), else `yes` where the list of booleans `p` is true, else `no`.
    Mixers(&'static str, &'static str, &'static str, &'static str, &'static str),
    /// The rope scaling the file's `rope.scaling.*` keys say, as the keys of `rope_parameters` (merged into the object at the path): linear and YaRN;
    /// another kind is refused by name.
    Scaling,
    /// `Scaling`'s, of a file whose converter writes YaRN's `mscale_all_dim` as DeepSeek's latent attention's does: `rope.scaling.yarn_log_multiplier`,
    /// 0.1 times it (another converter writes it as it is, so this is a row's reading, not the base's). The file holds no key of `mscale`: llama.cpp's
    /// graph for these files turns the rotary at the magnitude `rope.scaling.yarn_attn_factor` says (1 where it says none), which is the release's
    /// `mscale` over its `mscale_all_dim` where the two are equal: `mscale` is written as `mscale_all_dim`.
    ScalingMla,
    /// `Scaling`'s, of a file whose converter writes YaRN's `mscale_all_dim` as it is (Ministral 3's), and whose `mscale`, which it does not write, is 1:
    /// every release of the family has it so, and llama.cpp's graph takes it so.
    ScalingAll,
    /// `Scaling`'s, of a file whose converter writes YaRN's `mscale_all_dim` as 1 where the release scales no magnitude (Mistral's own layout's
    /// `apply_scale` false, the only form the converter takes), and whose attention llama.cpp's graph then scales by nothing: 1 is read as no key of it,
    /// with the `attention_factor` of 1 the release says; another number is refused.
    ScalingOne,
    /// `Scaling`'s, of a file that may hold Llama 3's instead, which the converter writes as no key but as a table of what each frequency is divided by
    /// (this stored tensor): the parameters that make the table (`llama3_of`), else refused. Needs the table's values.
    ScalingOf(&'static str),
    /// A name for a number where the file gives it (the experts' gating function, which llama.cpp writes as a number); a number with no name here is
    /// refused.
    Named(&'static str, &'static [(u64, &'static str)]),
    /// Per layer, 0 before the count (the leading dense layers), 1 from it.
    From(&'static str),
    /// A list of booleans, one a layer, as 1 and 0.
    Ones(&'static str),
    /// Per layer, the value every release of the family has (JSON text).
    Each(&'static str),
    /// The one value a stored tensor the converter makes is filled with (a scale it writes as a norm's weight): needs the tensor's values.
    Fill(&'static str),
    /// Per layer, the number `b` where the list of booleans `a` is true, else 0 (the rotary's base at the layers that turn positions).
    Bases(&'static str, &'static str),
    /// true where the file says true; false where it says false or nothing (a flag the converter writes only where it is set: DeepSeek's
    /// `expert_weights_norm`).
    Flag(&'static str),
    /// The period of the layers with attention, from a list of one count a layer (`k`, 0 at a layer with none): the first such layer's number + 1, where
    /// a layer has attention if its number + 1 is a multiple of it or it is past the last whole period, and no other has (Ling's `layer_group_size`,
    /// which llama.cpp writes as each layer's KV heads). A list of another pattern is refused.
    Period(&'static str),
    /// A list of numbers, one a layer, as the file gives it (a limit a layer).
    Floats(&'static str),
    /// A list of signed counts, one a layer, each the release's value for the file's where the pairs (the file's, the release's) name it, else as the
    /// file gives it (ERNIE 5.5's `compress_ratios`: 128 for a compressed layer, and the converter's 0 for a latent layer the release's -2).
    Ints(&'static str, &'static [(i64, i64)]),
    /// A letter a layer, as many as the layers: the first of `letters` where the list of counts `a` is not 0, else the second where the list of counts
    /// `b` is not 0, else the third (Nemotron-H's `hybrid_override_pattern` from each layer's KV heads and feed-forward width: attention, experts, Mamba-2).
    Letters(&'static str, &'static str, &'static str),
    /// A text where the file gives it (a mode the family names in words: Dory's `recurrent_kv_cache_mode`).
    S(&'static str),
    /// A list of texts where the file gives it, as an object of each by its number (a classifier's `id2label`).
    Labels(&'static str),
    /// Per layer, the name of the layer's character in a text of one character a layer, as many as the layers (Dory's `layer_pattern`: `S` a sliding
    /// attention, `*` a full one, `-` an MLP). A character with no name here is refused.
    Chars(&'static str, &'static [(char, &'static str)]),
    /// A list of counts, each one more (layers the converter writes from 0, where the release counts them from 1).
    OneBased(&'static str),
    /// The count `a` times the length of the list `b` (Qwen4's n-gram embedding's width: a table's row times the tables).
    TimesLen(&'static str, &'static str),
    /// A value by a text of the file's metadata (a whole key, not the architecture's): the JSON text of the first value it is, else of `or` (the class of a
    /// family two releases of which the converter writes under one architecture, told apart by their tokenizer's name).
    Text(&'static str, &'static [(&'static str, &'static str)], &'static str),
    /// Qwen 4's hashed n-gram embedding, as config keys merged into the object at the path: `ngram_vocab_size_base` and
    /// `make_ngram_vocab_size_divisible_by`, which the file does not hold, from what it does: its tables' sizes `sizes` (the primes from the base on),
    /// their offsets `offsets`, the hash's multipliers `mults` and the stored table `table`'s rows. Any base past the prime before the first table's size
    /// makes the same tables: the roundest is taken (the releases' 10,000,000 and 20,000,000), and the largest power of two the rows are a multiple of
    /// as the padding, which makes the same rows (Qwen4's 512; Qwen3.8-Flash-Next's 128, whose rows are a multiple of 512 too); one n-gram layer, tables
    /// of consecutive primes, offsets their running sums and the multipliers of the class's seed (1234, which no file holds) are checked, and refused
    /// otherwise.
    Ngram { sizes: &'static str, offsets: &'static str, mults: &'static str, table: &'static str },
}

/// What the converter did to a stored tensor's rows or values, undone.
#[derive(Clone, Copy, Debug)]
pub enum Op {
    /// The rows of a query or key product, and of its bias, as llama.cpp's converter turns them for its rotary (each head's two halves interleaved, row
    /// `h·D + 2i + t` the release's `h·D + t·D/2 + i`): turned back. The heads are the config key's.
    Rope(&'static str),
    /// A norm's weight stored as 1 + w (in f32): w again, exactly for a bf16 w of magnitude 2^-16 or more and for 0. A value that is then no bf16 value is
    /// kept in f32 (a vector) or refused (a matrix).
    LessOne,
    /// A decay stored as -exp(A_log) (in f32): its logarithm, which is the release's within an ulp and not bit for bit (the description is the same; the
    /// decay exp(A_log) the engine computes from it is the file's within an ulp).
    LogNeg,
    /// The experts of a layer stacked [experts, rows, cols]: a tensor an expert (`{E}` in the release's name).
    Experts,
    /// The value heads of the linear attention, which the converter reorders from grouped by key head (the release's: key head k's value heads together)
    /// to tiled (value head r of every key head together) where there are more value heads than key heads: back to grouped. `qk`: the rows after the query's
    /// and key's (`2 · linear_num_key_heads · linear_key_head_dim`); `head`: a value head's width (`linear_value_head_dim`), else 1; `cols`: the columns, not
    /// the rows (the output product).
    VHeads { qk: bool, head: bool, cols: bool },
    /// One of the stored tensors a release's tensor of heads is cut into (the latent attention's kv_b product, which the converter stores as k_b and v_b):
    /// stored [heads, rows, cols], or `turned` [heads, cols, rows] (each head's turned), its rows a head the product of the config keys `rows` (as a
    /// split's part's: numbers and keys, and `!key` for a config's list of one a layer: 1 at the layers where it is 0, 0 at the others). The release's tensor is each head's rows of every part in turn, the parts in the order the row lists them, each
    /// under the one release name. A part stored [rows, cols] is one head (Qwen 4's indexer's one product of queries and keys, which the converter stores
    /// as two).
    Join { rows: &'static [&'static str], turned: bool },
    /// One of the stored tensors a release's tensor of heads is cut into where each part fills only its own columns of the release's rows and the
    /// rest of them are zeros (a product the release holds by blocks, whose zero blocks the converter drops): stored [heads · rows, cols], its rows a
    /// head the product of the config keys `rows` (as `Join`'s), its columns the release's from the one the product of the config keys `at` says (none
    /// given: the first). The release's tensor is each head's rows of every part in turn, in the order the row lists them (a `Join` part among them
    /// fills every column), each part's values in its own columns and zeros in the others; its columns as many as the parts reach.
    Block { rows: &'static [&'static str], at: &'static [&'static str] },
    /// The stored table is the release's shards (`{S}` in the release's name), as many as the config key `parts` says, each an equal run of its rows, in
    /// order; `{L}` in the name is the one layer of the config's one-based list `layer` (Qwen 4's n-gram table, which the converter joins into one).
    Shards { parts: &'static str, layer: &'static str },
    /// The name applies at the layers that have the stored tensor `blk.N.<suffix>`, and a later entry of the stored name at the others (one stored name
    /// that is two of the release's by the layer's kind: Ling's attention output, `dense` at its latent attention's layers and `o_proj` at the others).
    With(&'static str),
    /// Values stored as exp(x) (in f32): their logarithm, the release's within an ulp (as `LogNeg`'s).
    Log,
    /// Values stored as exp(-x) (in f32: what a rotary's frequencies are divided by, where the release holds the logarithm of what they are multiplied by):
    /// x again, the release's own where a bf16 x makes the stored value (within an ulp of its exponential), else the logarithm in f32.
    LogInv,
    /// One of `of` equal runs of the stored matrix's columns, the `at`th from 0: the converter wrote several matrices of the release that read inputs side by side as one, and every name of the row that
    /// takes its columns takes its run (the front of Qwen 4's draft layer, whose two products read the token's embedding and the model's last state).
    Columns { at: u64, of: u64 },
    /// A causal convolution the converter stores [1, C, 1, K]: the release's [C, 1, K].
    Conv,
    /// Experts stacked [experts, 2·rows, cols] whose gate and up rows the release interleaves (gate row i at 2i, up row i at 2i + 1) and the converter
    /// stores in two halves (every gate row, then every up row): interleaved again. `rows`: the config key of an expert's rows of each (Inkling 2's
    /// `w13_weight`).
    Interleave(&'static str),
    /// A matrix the converter stores turned: the release's [R, C] stored [C, R], and with `flip` its rows in the reverse order (Inkling 2's static taps
    /// of a short convolution, stored as the convolution's weight with its taps reversed; its relative-position table).
    Turn { flip: bool },
    /// A tensor of the release (no layer in its name) the converter spreads over the layers from the config key `from` on: release row `j` is row
    /// `rows[j % rows.len()]` of the stored tensor of layer `from + j / rows.len()`, the layers one after another (Inkling 2 Loop's cross-pass queries,
    /// stored four rows a looped layer: a row of the queries', two of the keys' and values', the queries' second).
    Spread { from: &'static str, rows: &'static [u64] },
}

/// A family's GGUF form.
pub struct Row {
    /// The `general.architecture` names llama.cpp writes for it.
    pub archs: &'static [&'static str],
    /// A stored name (`blk.{L}.` a layer's) the file must have for the row to be its: two families llama.cpp writes under one architecture told apart
    /// (a family's form with experts, before its dense form's row).
    pub when: Option<&'static str>,
    pub family: &'static str,
    /// The release's `architectures` and `model_type` (a text model's alone: the file holds no tower).
    pub architecture: &'static str,
    pub model_type: &'static str,
    /// Each config key (a path, `rope_parameters.rope_theta`) and where it is read from, in groups (the ones the family shares with others, then its own); in
    /// order (`Kinds` reads `num_hidden_layers` before it). Only what the base's (`gguf_base::KEYS`) does not give: a config key set here, or one whose
    /// reading reads the base's metadata key, takes the base's place.
    pub keys: &'static [Keys],
    /// A stored tensor that holds several of the converter's along its rows (its second-to-last dimension), in order: each part's name and rows (a product of
    /// config keys and numbers; the last part's empty: the rows left).
    pub splits: &'static [(&'static str, &'static [(&'static str, &'static [&'static str])])],
    /// Each stored name (`blk.{L}.` a layer's), the release's name (`{L}` the layer, `{E}` an expert; empty: a tensor the converter makes, which the release
    /// does not have), and what is undone, in groups (as `keys`). Only what the shared names (`gguf_base::LAYER`, `TOP`) do not give: a stored name here
    /// is read by its entry here first.
    pub tensors: &'static [Names],
    /// Stored names that mean a form of the family the engine does not run, and why.
    pub refuse: &'static [(&'static str, &'static str)],
    /// The release's int64 tensors the converter writes as lists of the metadata (Qwen 4's hash constants, which a tensor of the file could not hold
    /// exactly): the metadata key (the architecture's), the release's name, and the config's one-based list of layers whose one layer is `{L}` in it.
    pub ints: &'static [(&'static str, &'static str, &'static str)],
    /// The release's float tensors the converter writes as a list of the metadata (ERNIE 5.5's logits correction, two tensors of four in one list of
    /// eight; the numbers of Apertus's activation, a list of one a layer for each): the metadata key (the architecture's, or a whole key where the file has
    /// no such), the release's name, and the run of the list it is (the first value's place and the count); with `{L}` in the name, a run a layer, one
    /// after another.
    pub floats: &'static [(&'static str, &'static str, usize, usize)],
    /// Where the converter merged some of the release's tensors past undoing, what it merged, in words (empty: the file holds the release's tensors). The
    /// row then reads the file as the converter wrote it: its description is of that form, not the release's, and every command that reads the file says
    /// so (`gguf::merged_of`).
    pub merged: &'static str,
}

/// Config keys and where they are read from.
pub type Keys = &'static [(&'static str, Get)];
/// Stored names, the release's, and what is undone.
pub type Names = &'static [(&'static str, &'static str, &'static [Op])];

/// The keys of the Qwen3.5 layout (Qwen3.8's dense and mixture-of-experts releases).
const QWEN35_KEYS: Keys = &[
    ("mtp_num_hidden_layers", Get::Uo("nextn_predict_layers")),
    ("head_dim", Get::U("attention.key_length")),
    ("full_attention_interval", Get::Uo("full_attention_interval")),
    ("layer_types", Get::Kinds("attention.recurrent_layers", "linear_attention", "full_attention")),
    ("linear_conv_kernel_dim", Get::U("ssm.conv_kernel")),
    ("linear_key_head_dim", Get::U("ssm.state_size")),
    ("linear_num_key_heads", Get::U("ssm.group_count")),
    ("linear_num_value_heads", Get::U("ssm.time_step_rank")),
    ("linear_value_head_dim", Get::Div("ssm.inner_size", "ssm.time_step_rank")),
    ("rope_parameters.rope_type", Get::Lit("\"default\"")),
    ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
    ("rope_parameters.partial_rotary_factor", Get::Ratio("rope.dimension_count", "attention.key_length")),
    ("rope_parameters.mrope_section", Get::Three("rope.dimension_sections")),
    ("rope_parameters.mrope_interleaved", Get::Lit("true")),
    ("rope_parameters", Get::Scaling),
    ("attention_bias", Get::Lit("false")),
    ("attn_output_gate", Get::Lit("true")),
    ("hidden_act", Get::Lit("\"silu\"")),
    ("mamba_ssm_dtype", Get::Lit("\"float32\"")),
];

/// The Qwen3.5 layout's tensors: its norms stored as 1 + w, its linear attention's value heads tiled and A_log as -exp(A_log), its gated query product
/// as released.
const QWEN35_TENSORS: Names = &[
    ("output_norm.weight", "model.norm.weight", &[Op::LessOne]),
    ("blk.{L}.attn_norm.weight", "model.layers.{L}.input_layernorm.weight", &[Op::LessOne]),
    ("blk.{L}.post_attention_norm.weight", "model.layers.{L}.post_attention_layernorm.weight", &[Op::LessOne]),
    ("blk.{L}.attn_q_norm.weight", "model.layers.{L}.self_attn.q_norm.weight", &[Op::LessOne]),
    ("blk.{L}.attn_k_norm.weight", "model.layers.{L}.self_attn.k_norm.weight", &[Op::LessOne]),
    ("blk.{L}.attn_qkv.weight", "model.layers.{L}.linear_attn.in_proj_qkv.weight", &[Op::VHeads { qk: true, head: true, cols: false }]),
    ("blk.{L}.attn_gate.weight", "model.layers.{L}.linear_attn.in_proj_z.weight", &[Op::VHeads { qk: false, head: true, cols: false }]),
    ("blk.{L}.ssm_beta.weight", "model.layers.{L}.linear_attn.in_proj_b.weight", &[Op::VHeads { qk: false, head: false, cols: false }]),
    ("blk.{L}.ssm_alpha.weight", "model.layers.{L}.linear_attn.in_proj_a.weight", &[Op::VHeads { qk: false, head: false, cols: false }]),
    ("blk.{L}.ssm_conv1d.weight", "model.layers.{L}.linear_attn.conv1d.weight", &[Op::VHeads { qk: true, head: true, cols: false }]),
    ("blk.{L}.ssm_a", "model.layers.{L}.linear_attn.A_log", &[Op::VHeads { qk: false, head: false, cols: false }, Op::LogNeg]),
    ("blk.{L}.ssm_dt.bias", "model.layers.{L}.linear_attn.dt_bias", &[Op::VHeads { qk: false, head: false, cols: false }]),
    ("blk.{L}.ssm_norm.weight", "model.layers.{L}.linear_attn.norm.weight", &[]),
    ("blk.{L}.ssm_out.weight", "model.layers.{L}.linear_attn.out_proj.weight", &[Op::VHeads { qk: false, head: true, cols: true }]),
];

/// The linear attention's merged products (the converter's for an unquantized checkpoint): the query, key and value product with the output gate's, the
/// beta product with the decay's.
const QWEN35_SPLITS: &[(&str, &[(&str, &[&str])])] = &[
    (
        "blk.{L}.attn_qkv_gate.weight",
        &[
            ("blk.{L}.attn_qkv.weight", &["2", "linear_num_key_heads", "linear_key_head_dim", "+", "linear_num_value_heads", "linear_value_head_dim"]),
            ("blk.{L}.attn_gate.weight", &[]),
        ],
    ),
    ("blk.{L}.ssm_beta_alpha.weight", &[("blk.{L}.ssm_beta.weight", &["linear_num_value_heads"]), ("blk.{L}.ssm_alpha.weight", &[])]),
    // (the experts' gate and up products as one, where the converter is asked to fuse them)
    ("blk.{L}.ffn_gate_up_exps.weight", &[("blk.{L}.ffn_gate_exps.weight", &["moe_intermediate_size"]), ("blk.{L}.ffn_up_exps.weight", &[])]),
];

/// The keys of the plain dense decoders llama.cpp writes in the base converter's keys (Qwen3, Llama): one attention and one gated MLP a layer.
const DENSE_KEYS: Keys = &[("hidden_act", Get::Lit("\"silu\""))];

/// A rotary over the whole head, scaled as the file says, Llama 3's scaling among the kinds (which is in the file as the table it makes).
const LLAMA3_ROPE: Keys = &[
    ("rope_parameters.rope_type", Get::Lit("\"default\"")),
    ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
    ("rope_parameters", Get::ScalingOf("rope_freqs.weight")),
];

/// The queries' and keys' products (and biases) of a Llama-style layer, their rows turned for llama.cpp's rotary.
const LLAMA_QK: Names = &[
    ("blk.{L}.attn_q.weight", "model.layers.{L}.self_attn.q_proj.weight", &[Op::Rope("num_attention_heads")]),
    ("blk.{L}.attn_q.bias", "model.layers.{L}.self_attn.q_proj.bias", &[Op::Rope("num_attention_heads")]),
    ("blk.{L}.attn_k.weight", "model.layers.{L}.self_attn.k_proj.weight", &[Op::Rope("num_key_value_heads")]),
    ("blk.{L}.attn_k.bias", "model.layers.{L}.self_attn.k_proj.bias", &[Op::Rope("num_key_value_heads")]),
];

/// ModernBERT's keys: its window whole, as the config says it; every nth layer full (`global_attn_every_n_layers`); a rotary's base for each sort of layer.
const MODERNBERT_KEYS: Keys = &[
    ("norm_eps", Get::F("attention.layer_norm_epsilon")),
    ("local_attention", Get::U("attention.sliding_window")),
    ("global_attn_every_n_layers", Get::U("attention.sliding_window_pattern")),
    ("global_rope_theta", Get::F("rope.freq_base")),
    ("local_rope_theta", Get::Fo("rope.freq_base_swa")),
    ("hidden_activation", Get::S("hidden_activation")),
];

/// Granite Swash's keys, dense or with experts: Llama's and its window (the family's four scales are `GRANITE_SCALES`).
const GRANITE_KEYS: Keys = &[
    ("hidden_act", Get::Lit("\"silu\"")),
    ("attention_bias", Get::Lit("false")),
    ("mlp_bias", Get::Lit("false")),
    ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
];

/// Granite's four scales, each where the file gives it (llama.cpp writes each where it is not 0).
const GRANITE_SCALES: Keys = &[
    ("attention_multiplier", Get::Fo("attention.scale")),
    ("embedding_multiplier", Get::Fo("embedding_scale")),
    ("residual_multiplier", Get::Fo("residual_scale")),
    ("logits_scaling", Get::Fo("logit_scale")),
];

/// Granite Swash's attention sinks, one a head.
const GRANITE_SINKS: Names = &[("blk.{L}.attn_sinks.weight", "model.layers.{L}.self_attn.sinks", &[])];

/// The poolings of an embedding model by llama.cpp's numbers of them (0, no pooling, and 4, a reranker's head, have no name here: refused).
pub(crate) const POOLING: &[(u64, &str)] = &[(1, "mean"), (2, "cls"), (3, "lasttoken")];

/// The experts' gating functions by llama.cpp's numbers of them.
pub(crate) const GATING: &[(u64, &str)] = &[(1, "softmax"), (2, "sigmoid")];

/// Hy4's keys: DeepSeek's latent attention's (as GLM-5.3's row reads them), the routed experts' clamp and the residual streams'.
const HY4_KEYS: Keys = &[
    ("num_attention_heads", Get::U("attention.head_count")),
    ("num_key_value_heads", Get::U("attention.head_count")),
    ("qk_rope_head_dim", Get::U("rope.dimension_count")),
    ("qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
    ("qk_head_dim", Get::U("attention.key_length_mla")),
    ("v_head_dim", Get::U("attention.value_length_mla")),
    ("rope_parameters.rope_type", Get::Lit("\"default\"")),
    ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
    // (the vision-language release's files say the sections of its images' positions; a text token's rotary is the plain one)
    ("rope_parameters.mrope_section", Get::Three("rope.dimension_sections")),
    ("index_n_heads", Get::U("attention.indexer.head_count")),
    ("index_head_dim", Get::U("attention.indexer.key_length")),
    ("index_topk", Get::U("attention.indexer.top_k")),
    ("layer_types", Get::Each("\"deepseek_sparse_attention\"")),
    ("n_routed_experts", Get::U("expert_count")),
    ("norm_topk_prob", Get::Flag("expert_weights_norm")),
    ("swiglu_limit", Get::FirstF("swiglu_clamp_exp")),
    ("hc_mult", Get::U("hyper_connection.count")),
    ("hc_eps", Get::F("hyper_connection.epsilon")),
    ("hc_magnitude", Get::F("hyper_connection.magnitude")),
    ("enable_ihc", Get::Lit("true")),
    ("learnable_sink", Get::Lit("true")),
    ("gated_mla", Get::Lit("true")),
    ("use_mla", Get::Lit("true")),
    ("use_dsa", Get::Lit("true")),
    ("hidden_act", Get::Lit("\"silu\"")),
];

/// Hy4's tensors: kv_b in its two parts, the experts' one stack of gate and up in its two, and the names of its sinks, output gate and residual
/// streams' mixes.
const HY4_TENSORS: Names = &[
    ("blk.{L}.attn_k_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["qk_nope_head_dim"], turned: true }]),
    ("blk.{L}.attn_v_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["v_head_dim"], turned: false }]),
    ("blk.{L}.attn_sinks.weight", "model.layers.{L}.self_attn.learnable_sink_param", &[]),
    ("blk.{L}.attn_gate.weight", "model.layers.{L}.self_attn.linear_gate.weight", &[]),
    ("blk.{L}.hc_attn_fn.weight", "model.layers.{L}.hc_attn_layer.hc_pre.hc_fn", &[]),
    ("blk.{L}.hc_attn_base.weight", "model.layers.{L}.hc_attn_layer.hc_pre.hc_base", &[]),
    ("blk.{L}.hc_attn_scale.weight", "model.layers.{L}.hc_attn_layer.hc_pre.hc_scale", &[]),
    ("blk.{L}.hc_ffn_fn.weight", "model.layers.{L}.hc_mlp_layer.hc_pre.hc_fn", &[]),
    ("blk.{L}.hc_ffn_base.weight", "model.layers.{L}.hc_mlp_layer.hc_pre.hc_base", &[]),
    ("blk.{L}.hc_ffn_scale.weight", "model.layers.{L}.hc_mlp_layer.hc_pre.hc_scale", &[]),
    ("output_hc_fn.weight", "model.hc_head.hc_head_fn", &[]),
    ("output_hc_base.weight", "model.hc_head.hc_head_base", &[]),
    ("output_hc_scale.weight", "model.hc_head.hc_head_scale", &[]),
    ("blk.{L}.ffn_gate_exps.weight", "model.layers.{L}.mlp.experts.gate_up_proj", &[Op::Join { rows: &["moe_intermediate_size"], turned: false }]),
    ("blk.{L}.ffn_up_exps.weight", "model.layers.{L}.mlp.experts.gate_up_proj", &[Op::Join { rows: &["moe_intermediate_size"], turned: false }]),
    ("blk.{L}.ffn_down_exps.weight", "model.layers.{L}.mlp.experts.down_proj", &[]),
];

/// The families whose GGUF form the engine reads.
/// AliceAI's keys: the Kimi delta attention's heads (`ssm.*`, `kda.head_dim`), the gated attention's, the experts', the depth mix's groups
/// (`attn_res.block_size`); its draft layer, which the converter counts with the layers, counted apart.
const ALICE_KEYS: Keys = &[
    ("head_dim", Get::U("attention.key_length")),
    ("partial_rotary_factor", Get::Ratio("rope.dimension_count", "attention.key_length")),
    ("hidden_act", Get::Lit("\"silu\"")),
    ("layer_types", Get::Kinds("attention.recurrent_layers", "linear_attention", "full_attention")),
    ("block_attn_res_block_size", Get::U("attn_res.block_size")),
    ("linear_conv_kernel_dim", Get::U("ssm.conv_kernel")),
    ("linear_key_head_dim", Get::U("ssm.state_size")),
    ("linear_num_key_heads", Get::U("ssm.group_count")),
    ("linear_value_head_dim", Get::U("kda.head_dim")),
    ("linear_num_value_heads", Get::Div("ssm.inner_size", "kda.head_dim")),
    ("kda_allow_negative_eigenvalues", Get::Lit("false")),
    ("number_of_conv_states", Get::Lit("3")),
    ("shared_expert_intermediate_size", Get::U("expert_shared_feed_forward_length")),
    ("router_score_function", Get::Named("expert_gating_func", GATING)),
    ("router_bias_correction", Get::Has("exp_probs_b")),
    ("mtp_num_hidden_layers", Get::Uo("nextn_predict_layers")),
];

/// AliceAI's tensors: the release's names, the norms before each part, the attention's queries' and keys' and the final norm stored as 1 + w; the depth
/// mix's scores and the shared expert's gate as vectors (the release's [1, hidden]: the description's shape), the delta attention's convolutions squeezed,
/// the router and its choice bias under names with no suffix.
const ALICE_TENSORS: Names = &[
    ("output_norm.weight", "model.norm.weight", &[Op::LessOne]),
    ("output_res_norm.weight", "model.attnres_final.res_norm_weight", &[]),
    ("output_res_score.weight", "model.attnres_final.res_proj.weight", &[]),
    ("blk.{L}.attn_norm.weight", "model.layers.{L}.input_layernorm.weight", &[Op::LessOne]),
    ("blk.{L}.ffn_norm.weight", "model.layers.{L}.post_attention_layernorm.weight", &[Op::LessOne]),
    ("blk.{L}.attn_res_norm.weight", "model.layers.{L}.attn_res_norm_weight", &[]),
    ("blk.{L}.attn_res_score.weight", "model.layers.{L}.attn_res_proj.weight", &[]),
    ("blk.{L}.ffn_res_norm.weight", "model.layers.{L}.mlp_res_norm_weight", &[]),
    ("blk.{L}.ffn_res_score.weight", "model.layers.{L}.mlp_res_proj.weight", &[]),
    ("blk.{L}.ssm_conv1d_q.weight", "model.layers.{L}.linear_attn.q_conv1d.weight", &[Op::Conv]),
    ("blk.{L}.ssm_conv1d_k.weight", "model.layers.{L}.linear_attn.k_conv1d.weight", &[Op::Conv]),
    ("blk.{L}.ssm_conv1d_v.weight", "model.layers.{L}.linear_attn.v_conv1d.weight", &[Op::Conv]),
    ("blk.{L}.attn_q_norm.weight", "model.layers.{L}.self_attn.q_norm.weight", &[Op::LessOne]),
    ("blk.{L}.attn_k_norm.weight", "model.layers.{L}.self_attn.k_norm.weight", &[Op::LessOne]),
    ("blk.{L}.ffn_gate_inp", "model.layers.{L}.mlp.gate.weight", &[]),
    ("blk.{L}.exp_probs_b", "model.layers.{L}.mlp.gate.e_score_correction_bias", &[]),
];

/// Inkling 2's keys, both sizes' (nested under the release's `text_config`): its heads, KV heads and head widths of its full layers and of its sliding
/// ones (each layer's in a list, by the sliding pattern), its sliding layers as a list of them, its relative-position logits, clips and log scaling,
/// its short convolutions' taps, the depth mix's groups, its experts' width, route scale and soft-caps. The keys every release has that the file does
/// not hold: no biases, the values' unweighted norm, the depth mix's normed values, no shared expert; the choice bias where the file has it.
const INKLING2_KEYS: Keys = &[
    ("tie_word_embeddings", Get::Tied),
    ("text_config.torch_dtype", Get::Lit("\"bfloat16\"")),
    ("text_config.model_max_length", Get::U("context_length")),
    ("text_config.unpadded_vocab_size", Get::U("vocab_size_unpadded")),
    ("text_config.num_attention_heads", Get::At("attention.head_count", "attention.sliding_window_pattern", false)),
    ("text_config.num_key_value_heads", Get::At("attention.head_count_kv", "attention.sliding_window_pattern", false)),
    ("text_config.head_dim", Get::U("attention.key_length")),
    ("text_config.swa_num_attention_heads", Get::At("attention.head_count", "attention.sliding_window_pattern", true)),
    ("text_config.swa_num_key_value_heads", Get::At("attention.head_count_kv", "attention.sliding_window_pattern", true)),
    ("text_config.swa_head_dim", Get::U("attention.key_length_swa")),
    ("text_config.local_layer_ids", Get::Where("attention.sliding_window_pattern", true)),
    ("text_config.sliding_window_size", Get::U("attention.sliding_window")),
    ("text_config.d_rel", Get::U("attention.relative_length")),
    ("text_config.rel_extent", Get::U("attention.relative_extent")),
    ("text_config.qk_l2_clip_threshold", Get::F("attention.qk_clip")),
    ("text_config.rel_l2_clip_threshold", Get::F("attention.relative_clip")),
    ("text_config.log_scaling_n_floor", Get::U("attention.log_scale_floor")),
    ("text_config.log_scaling_alpha", Get::F("attention.log_scale_alpha")),
    ("text_config.sconv_kernel_size", Get::U("shortconv.l_cache")),
    ("text_config.final_logit_softcapping", Get::F("final_logit_softcapping")),
    ("text_config.n_layers_per_attn_res_block", Get::U("attn_res.block_size")),
    ("text_config.n_routed_experts", Get::U("expert_count")),
    ("text_config.intermediate_size", Get::U("expert_feed_forward_length")),
    ("text_config.route_scale", Get::F("expert_weights_scale")),
    ("text_config.mlp_gate_softcap", Get::F("activation.situ_beta")),
    ("text_config.mlp_up_softcap", Get::F("activation.situ_linear_beta")),
    ("text_config.use_gate_bias", Get::Has("exp_probs_b.bias")),
    ("text_config.q_bias", Get::Lit("false")),
    ("text_config.o_bias", Get::Lit("false")),
    ("text_config.use_value_norm_no_gamma", Get::Lit("true")),
    ("text_config.attn_res_normalize_values", Get::Lit("true")),
    ("text_config.n_shared_experts", Get::Lit("0")),
];

/// Inkling 2 Loop's looped layers (`loop_config`).
const INKLING2_LOOP_KEYS: Keys = &[
    ("text_config.model_type", Get::Lit("\"inkling2_loop_text\"")),
    ("text_config.loop_config.core_start", Get::U("loop.start")),
    ("text_config.loop_config.core_end", Get::U("loop.end")),
    ("text_config.loop_config.num_passes", Get::U("loop.count")),
    ("text_config.loop_config.gate_rank", Get::U("loop.gate_rank")),
    ("text_config.loop_config.is_varloop", Get::Bo("loop.varying")),
];

/// Inkling 2's tensors, both sizes': the release's names under `model.llm.`, what llama.cpp's converter changed undone. Each attention-residual query
/// is stored with the block after its own (the converter's name shifts its index by one: `{P}`); the full layers' short convolutions of the keys and
/// values are their static taps, stored turned with the taps reversed, and the sliding layers' their weights, squeezed; the relative-position table is
/// stored turned; the experts, which the converter decodes from the release's FP8 or FP4 to floats, are stacked with each expert's gate and up rows in
/// two halves where the release interleaves them; the router's choice bias is stored as its score correction.
const INKLING2_TENSORS: Names = &[
    ("token_embd_norm.weight", "model.llm.embed_norm.weight", &[]),
    ("output_res_query.weight", "model.llm.attn_res.output_query", &[]),
    ("blk.{L}.attn_res_query.weight", "model.llm.attn_res.attn_queries.{P}", &[]),
    ("blk.{L}.ffn_res_query.weight", "model.llm.attn_res.mlp_queries.{L}", &[]),
    ("blk.{L}.attn_q.weight", "model.llm.layers.{L}.attn.wq_du.weight", &[]),
    ("blk.{L}.attn_k.weight", "model.llm.layers.{L}.attn.wk_dv.weight", &[]),
    ("blk.{L}.attn_v.weight", "model.llm.layers.{L}.attn.wv_dv.weight", &[]),
    ("blk.{L}.attn_rel.weight", "model.llm.layers.{L}.attn.wr_du.weight", &[]),
    ("blk.{L}.attn_output.weight", "model.llm.layers.{L}.attn.wo_ud.weight", &[]),
    ("blk.{L}.attn_q_clip.weight", "model.llm.layers.{L}.attn.q_l2_clip.scale", &[]),
    ("blk.{L}.attn_rel_clip.weight", "model.llm.layers.{L}.attn.rel_l2_clip.scale", &[]),
    ("blk.{L}.attn_rel_bias.weight", "model.llm.layers.{L}.attn.rel_logits_proj.proj", &[Op::Turn { flip: false }]),
    ("blk.{L}.attn_k_conv.weight", "model.llm.layers.{L}.attn.k_sconv.static_w", &[Op::With("attn_k_conv_proj.weight"), Op::Turn { flip: true }]),
    ("blk.{L}.attn_k_conv.weight", "model.llm.layers.{L}.attn.k_sconv.weight", &[Op::Conv]),
    ("blk.{L}.attn_v_conv.weight", "model.llm.layers.{L}.attn.v_sconv.static_w", &[Op::With("attn_v_conv_proj.weight"), Op::Turn { flip: true }]),
    ("blk.{L}.attn_v_conv.weight", "model.llm.layers.{L}.attn.v_sconv.weight", &[Op::Conv]),
    ("blk.{L}.attn_k_conv_proj.weight", "model.llm.layers.{L}.attn.k_sconv.weight_proj", &[]),
    ("blk.{L}.attn_v_conv_proj.weight", "model.llm.layers.{L}.attn.v_sconv.weight_proj", &[]),
    ("blk.{L}.attn_post_conv.weight", "model.llm.layers.{L}.attn_sconv.weight", &[Op::Conv]),
    ("blk.{L}.exp_probs_b.bias", "model.llm.layers.{L}.mlp.gate.bias", &[]),
    ("blk.{L}.ffn_gate_up_exps.weight", "model.llm.layers.{L}.mlp.experts.w13_weight", &[Op::Interleave("intermediate_size")]),
    ("blk.{L}.ffn_down_exps.weight", "model.llm.layers.{L}.mlp.experts.w2_weight", &[]),
    ("blk.{L}.ffn_post_conv.weight", "model.llm.layers.{L}.mlp_sconv.weight", &[Op::Conv]),
];

/// Inkling 2 Loop's tensors besides: a looped layer's gates (its attention's, keys', values' and feed-forward's, the release's `controllers`), and the
/// cross-pass queries, which the converter stores four rows a looped layer (the queries' row, the keys' and values' two, the queries' second).
const INKLING2_LOOP_TENSORS: Names = &[
    ("blk.{L}.loop_q_ctrl_down.weight", "model.llm.layers.{L}.controllers.attn.down_weight", &[]),
    ("blk.{L}.loop_q_ctrl_gain.weight", "model.llm.layers.{L}.controllers.attn.gain_weight", &[]),
    ("blk.{L}.loop_q_ctrl_forget.weight", "model.llm.layers.{L}.controllers.attn.forget_weight", &[]),
    ("blk.{L}.loop_k_ctrl_down.weight", "model.llm.layers.{L}.controllers.k.down_weight", &[]),
    ("blk.{L}.loop_k_ctrl_gain.weight", "model.llm.layers.{L}.controllers.k.gain_weight", &[]),
    ("blk.{L}.loop_k_ctrl_forget.weight", "model.llm.layers.{L}.controllers.k.forget_weight", &[]),
    ("blk.{L}.loop_v_ctrl_down.weight", "model.llm.layers.{L}.controllers.v.down_weight", &[]),
    ("blk.{L}.loop_v_ctrl_gain.weight", "model.llm.layers.{L}.controllers.v.gain_weight", &[]),
    ("blk.{L}.loop_v_ctrl_forget.weight", "model.llm.layers.{L}.controllers.v.forget_weight", &[]),
    ("blk.{L}.loop_ffn_ctrl_down.weight", "model.llm.layers.{L}.controllers.mlp.down_weight", &[]),
    ("blk.{L}.loop_ffn_ctrl_gain.weight", "model.llm.layers.{L}.controllers.mlp.gain_weight", &[]),
    ("blk.{L}.loop_ffn_ctrl_forget.weight", "model.llm.layers.{L}.controllers.mlp.forget_weight", &[]),
    ("blk.{L}.loop_msg_query.weight", "model.llm.middle_cycle_cross_pass_queries", &[Op::Spread { from: "loop_config.core_start", rows: &[0, 3] }]),
    ("blk.{L}.loop_msg_query.weight", "model.llm.middle_cycle_cross_pass_kv_queries", &[Op::Spread { from: "loop_config.core_start", rows: &[1, 2] }]),
];

pub const ROWS: &[Row] = &[
    // Qwen3 (dense): the release's tensors under GGUF names, nothing changed.
    Row {
        archs: &["qwen3"],
        when: None,
        family: "Qwen3",
        architecture: "Qwen3ForCausalLM",
        model_type: "qwen3",
        keys: &[DENSE_KEYS, &[("attention_bias", Get::Lit("false"))]],
        splits: &[],
        tensors: &[],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Llama and Mistral's dense decoders (`llama`: llama.cpp writes both so): the queries' and keys' rows turned for its rotary, the rest as released. A
    // Mistral release's sliding window is not in the file (the converter does not write it); Llama 3's rope scaling is, as the table it makes.
    Row {
        archs: &["llama"],
        when: None,
        family: "Llama",
        architecture: "LlamaForCausalLM",
        model_type: "llama",
        keys: &[DENSE_KEYS, LLAMA3_ROPE, &[("attention_bias", Get::Has("attn_q.bias")), ("mlp_bias", Get::Lit("false"))]],
        splits: &[(
            "blk.{L}.attn_qkv.weight",
            &[
                ("blk.{L}.attn_q.weight", &["num_attention_heads", "head_dim"]),
                ("blk.{L}.attn_k.weight", &["num_key_value_heads", "head_dim"]),
                ("blk.{L}.attn_v.weight", &[]),
            ],
        )],
        tensors: &[LLAMA_QK, &[("rope_freqs.weight", "", &[])]],
        refuse: &[("blk.{L}.ffn_gate_exps.weight", "a mixture of experts of the Mixtral kind, which is not a family of the engine")],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Ministral 3's retrieval models (Nemotron 3.5 Embed's): Llama's layer with the queries' and keys' rows turned, every token reading every other
    // (`attention.causal` false), the pooling in the file. The queries' scale by position (`attention.temperature_scale`) is 1 below YaRN's original
    // context, past which the embedding path takes no input. A file of the family's text model says no `attention.causal` and is refused by its
    // description. The tower is a file of its own, and the release's prompts are in neither.
    Row {
        archs: &["mistral3"],
        when: None,
        family: "Ministral 3 (retrieval)",
        architecture: "Ministral3Model",
        model_type: "ministral3",
        keys: &[
            DENSE_KEYS,
            &[
                ("is_causal", Get::Bo("attention.causal")),
                ("pooling", Get::Named("pooling_type", POOLING)),
                ("attention_bias", Get::Lit("false")),
                ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
                ("rope_parameters", Get::ScalingAll),
                ("rope_parameters.llama_4_scaling_beta", Get::F("attention.temperature_scale")),
                ("llama_4_scaling.beta", Get::F("attention.temperature_scale")),
                ("llama_4_scaling.original_max_position_embeddings", Get::U("rope.scaling.original_context_length")),
            ],
        ],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.attn_q.weight", "layers.{L}.self_attn.q_proj.weight", &[Op::Rope("num_attention_heads")]),
            ("blk.{L}.attn_k.weight", "layers.{L}.self_attn.k_proj.weight", &[Op::Rope("num_key_value_heads")]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // ModernBERT with a classifier (its rerankers): the encoder and the score head, the release's tensors, nothing changed.
    Row {
        archs: &["modern-bert"],
        when: Some("cls.output.weight"),
        family: "ModernBERT (a classifier)",
        architecture: "ModernBertForSequenceClassification",
        model_type: "modernbert",
        keys: &[
            MODERNBERT_KEYS,
            &[
                ("classifier_pooling", Get::Named("classifier.pooling_type", POOLING)),
                ("classifier_activation", Get::S("classifier.activation")),
                ("id2label", Get::Labels("classifier.output_labels")),
            ],
        ],
        splits: &[],
        tensors: &[&[
            ("token_embd.weight", "model.embeddings.tok_embeddings.weight", &[]),
            ("token_embd_norm.weight", "model.embeddings.norm.weight", &[]),
            ("output_norm.weight", "model.final_norm.weight", &[]),
            ("blk.{L}.attn_norm.weight", "model.layers.{L}.attn_norm.weight", &[]),
            ("blk.{L}.attn_qkv.weight", "model.layers.{L}.attn.Wqkv.weight", &[]),
            ("blk.{L}.attn_output.weight", "model.layers.{L}.attn.Wo.weight", &[]),
            ("blk.{L}.ffn_norm.weight", "model.layers.{L}.mlp_norm.weight", &[]),
            ("blk.{L}.ffn_up.weight", "model.layers.{L}.mlp.Wi.weight", &[]),
            ("blk.{L}.ffn_down.weight", "model.layers.{L}.mlp.Wo.weight", &[]),
            ("cls.weight", "head.dense.weight", &[]),
            ("cls.bias", "head.dense.bias", &[]),
            ("cls.norm.weight", "head.norm.weight", &[]),
            ("cls.output.weight", "classifier.weight", &[]),
            ("cls.output.bias", "classifier.bias", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // ModernBERT's encoder alone (an embedding model's): the same tensors with no prefix, its pooling in the file; a masked token's head, which a
    // converter keeps where the release has one, under the release's names (no pass of the engine reads it).
    Row {
        archs: &["modern-bert"],
        when: None,
        family: "ModernBERT",
        architecture: "ModernBertModel",
        model_type: "modernbert",
        keys: &[MODERNBERT_KEYS, &[("pooling", Get::Named("pooling_type", POOLING))]],
        splits: &[],
        tensors: &[&[
            ("token_embd.weight", "embeddings.tok_embeddings.weight", &[]),
            ("token_embd_norm.weight", "embeddings.norm.weight", &[]),
            ("output_norm.weight", "final_norm.weight", &[]),
            ("blk.{L}.attn_norm.weight", "layers.{L}.attn_norm.weight", &[]),
            ("blk.{L}.attn_qkv.weight", "layers.{L}.attn.Wqkv.weight", &[]),
            ("blk.{L}.attn_output.weight", "layers.{L}.attn.Wo.weight", &[]),
            ("blk.{L}.ffn_norm.weight", "layers.{L}.mlp_norm.weight", &[]),
            ("blk.{L}.ffn_up.weight", "layers.{L}.mlp.Wi.weight", &[]),
            ("blk.{L}.ffn_down.weight", "layers.{L}.mlp.Wo.weight", &[]),
            ("cls.weight", "head.dense.weight", &[]),
            ("cls.norm.weight", "head.norm.weight", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Apertus 1.5's text model: the release's tensors, nothing changed (its queries and keys not turned), the four numbers of each layer's activation as
    // lists of the metadata, a value a layer; its head the text's rows of the vocabulary. The image and audio tokenizers are not in the file.
    Row {
        archs: &["apertus"],
        when: None,
        family: "Apertus 1.5",
        architecture: "Apertus1p5TextForCausalLM",
        model_type: "apertus1p5_text",
        keys: &[
            LLAMA3_ROPE,
            &[
                ("output_vocab_size", Get::U("vocab_size_out")),
                ("hidden_act", Get::Lit("\"xielu\"")),
                ("attention_bias", Get::Lit("false")),
                ("mlp_bias", Get::Lit("false")),
                ("qk_norm", Get::Lit("true")),
                ("post_norm", Get::Lit("false")),
            ],
        ],
        splits: &[],
        tensors: &[&[
            ("rope_freqs.weight", "", &[]),
            ("blk.{L}.attn_norm.weight", "model.layers.{L}.attention_layernorm.weight", &[]),
            ("blk.{L}.ffn_norm.weight", "model.layers.{L}.feedforward_layernorm.weight", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[
            ("xielu.alpha_p", "model.layers.{L}.mlp.act_fn.alpha_p", 0, 1),
            ("xielu.alpha_n", "model.layers.{L}.mlp.act_fn.alpha_n", 0, 1),
            ("xielu.beta", "model.layers.{L}.mlp.act_fn.beta", 0, 1),
            ("xielu.eps", "model.layers.{L}.mlp.act_fn.eps", 0, 1),
        ],
        merged: "",
    },
    // Gemma 4 (dense): the release's tensors, nothing changed (Gemma 4's norms are not stored as 1 + w); the converter makes the full layers' table of
    // rotary frequencies, which gives their rotated share.
    Row {
        archs: &["gemma4"],
        when: None,
        family: "Gemma 4",
        architecture: "Gemma4ForCausalLM",
        model_type: "gemma4_text",
        keys: &[&[
            ("num_key_value_heads", Get::At("attention.head_count_kv", "attention.sliding_window_pattern", true)),
            ("num_global_key_value_heads", Get::At("attention.head_count_kv", "attention.sliding_window_pattern", false)),
            ("head_dim", Get::U("attention.key_length_swa")),
            ("global_head_dim", Get::U("attention.key_length")),
            ("attention_k_eq_v", Get::Lacks("attn_k.weight", "attn_v.weight")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("intermediate_size", Get::First("feed_forward_length")),
            ("use_double_wide_mlp", Get::Varies("feed_forward_length")),
            ("num_kv_shared_layers", Get::Uo("attention.shared_kv_layers")),
            ("hidden_size_per_layer_input", Get::Uo("embedding_length_per_layer_input")),
            ("final_logit_softcapping", Get::Fo("final_logit_softcapping")),
            ("hidden_activation", Get::Lit("\"gelu_pytorch_tanh\"")),
            ("attention_bias", Get::Lit("false")),
            ("enable_moe_block", Get::Lit("false")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_swa")),
            ("rope_parameters.sliding_attention.partial_rotary_factor", Get::Ratio("rope.dimension_count_swa", "attention.key_length_swa")),
            ("rope_parameters.full_attention.rope_type", Get::Lit("\"proportional\"")),
            ("rope_parameters.full_attention.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters.full_attention.partial_rotary_factor", Get::Rotated("rope_freqs.weight", "attention.key_length")),
        ]],
        splits: &[],
        tensors: &[&[("rope_freqs.weight", "", &[])]],
        refuse: &[("blk.{L}.ffn_gate_inp.weight", "Gemma 4's mixture of experts (26B-A4B), which the engine does not run")],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // EmbeddingGemma 2's text encoder: the release's tensors, nothing changed, its projection after the final norm under the name of a head; its sliding
    // window written whole, where the release says its reach on either side. The file says the pooling and holds no prompts of the release's.
    Row {
        archs: &["gemma-embedding2"],
        when: None,
        family: "EmbeddingGemma 2",
        architecture: "EmbeddingGemma2Model",
        model_type: "embedding_gemma2_text",
        keys: &[&[
            ("num_key_value_heads", Get::At("attention.head_count_kv", "attention.sliding_window_pattern", true)),
            ("num_global_key_value_heads", Get::At("attention.head_count_kv", "attention.sliding_window_pattern", false)),
            ("head_dim", Get::U("attention.key_length_swa")),
            ("global_head_dim", Get::U("attention.key_length")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("sliding_window", Get::Half("attention.sliding_window")),
            ("num_kv_shared_layers", Get::Uo("attention.shared_kv_layers")),
            ("hidden_size_per_layer_input", Get::U("embedding_length_per_layer_input")),
            ("embedding_dim", Get::U("embedding_length_out")),
            ("pooling", Get::Named("pooling_type", POOLING)),
            ("tie_word_embeddings", Get::Lit("true")),
            ("hidden_activation", Get::Lit("\"gelu_pytorch_tanh\"")),
            ("attention_bias", Get::Lit("false")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_swa")),
            ("rope_parameters.full_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.full_attention.rope_theta", Get::F("rope.freq_base")),
        ]],
        splits: &[],
        tensors: &[&[
            ("output.weight", "language_model.embedding_projection.weight", &[]),
            ("per_layer_model_proj.weight", "language_model.ple.per_layer_model_projection.weight", &[]),
            ("per_layer_proj_norm.weight", "language_model.ple.per_layer_projection_norm.weight", &[]),
            ("blk.{L}.inp_gate.weight", "language_model.layers.{L}.ple_block.per_layer_input_gate.weight", &[]),
            ("blk.{L}.proj.weight", "language_model.layers.{L}.ple_block.per_layer_projection.weight", &[]),
            ("blk.{L}.post_norm.weight", "language_model.layers.{L}.ple_block.post_per_layer_input_norm.weight", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // The Qwen3.5 layout, dense (Qwen3.8's dense releases): the draft layer the converter counts with the layers is left, as the description leaves it.
    Row {
        archs: &["qwen35"],
        when: None,
        family: "Qwen3.5 layout (dense)",
        architecture: "Qwen3_5ForCausalLM",
        model_type: "qwen3_5_text",
        keys: &[QWEN35_KEYS, &[("intermediate_size", Get::U("feed_forward_length"))]],
        splits: QWEN35_SPLITS,
        tensors: &[QWEN35_TENSORS, &[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // The Qwen3.5 layout with experts (Qwen3.8's releases with experts): the experts stacked a layer, a tensor an expert again.
    Row {
        archs: &["qwen35moe"],
        when: None,
        family: "Qwen3.5 layout (experts)",
        architecture: "Qwen3_5MoeForCausalLM",
        model_type: "qwen3_5_moe_text",
        keys: &[QWEN35_KEYS, &[("shared_expert_intermediate_size", Get::Uo("expert_shared_feed_forward_length"))]],
        splits: QWEN35_SPLITS,
        tensors: &[QWEN35_TENSORS, &[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Granite, dense (`granite`: Granite 4.1 and 4.2): Llama's layer, the queries' and keys' rows turned as Llama's, and the family's four scales, each read
    // from the file where it holds one (the converter writes a scale that is not 0; one the file does not say is the configuration class's, 1). The
    // converter drops a config's `head_dim`: the head's width is the width over the heads.
    Row {
        archs: &["granite"],
        when: None,
        family: "Granite",
        architecture: "GraniteForCausalLM",
        model_type: "granite",
        keys: &[DENSE_KEYS, &[("attention_bias", Get::Lit("false")), ("mlp_bias", Get::Lit("false"))], GRANITE_SCALES],
        splits: &[],
        tensors: &[LLAMA_QK],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Granite Swash with experts (`granite_swa` with routers): the queries' and keys' rows turned as Llama's, the experts and the shared MLP as released
    // (stacked, the shared MLP's gate and up products one tensor under the converter's "up" name). Before the dense row, which has the same architecture.
    Row {
        archs: &["granite_swa"],
        when: Some("blk.{L}.ffn_gate_inp.weight"),
        family: "Granite Swash (experts)",
        architecture: "GraniteMoeSWAForCausalLM",
        model_type: "granitemoe_swa",
        keys: &[
            GRANITE_KEYS,
            GRANITE_SCALES,
            &[("num_local_experts", Get::U("expert_count")), ("shared_intermediate_size", Get::Uo("expert_shared_feed_forward_length"))],
        ],
        splits: &[],
        tensors: &[
            LLAMA_QK,
            GRANITE_SINKS,
            &[
                ("blk.{L}.ffn_up_shexp.weight", "model.layers.{L}.shared_mlp.input_linear.weight", &[]),
                ("blk.{L}.ffn_down_shexp.weight", "model.layers.{L}.shared_mlp.output_linear.weight", &[]),
            ],
        ],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Granite Swash (dense): Llama's layer with attention sinks and the family's scales.
    Row {
        archs: &["granite_swa"],
        when: None,
        family: "Granite Swash",
        architecture: "GraniteSWAForCausalLM",
        model_type: "granite_swa",
        keys: &[GRANITE_KEYS, GRANITE_SCALES],
        splits: &[],
        tensors: &[LLAMA_QK, GRANITE_SINKS],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Domyn Edge: a norm before and after each part, its layers of two sorts (rotary and windowed, or neither and whole), their head widths, as released.
    Row {
        archs: &["domynedge"],
        when: None,
        family: "Domyn Edge",
        architecture: "DomynEdgeForCausalLM",
        model_type: "domynedge",
        keys: &[&[
            ("hidden_act", Get::Lit("\"silu\"")),
            ("sliding_window", Get::Uo("attention.sliding_window")),
            ("rope_parameters.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
            ("position_layers", Get::Kinds("attention.rope_pattern", "rope", "nope")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("head_sizes", Get::Pick("attention.sliding_window_pattern", "attention.key_length_swa", "attention.key_length")),
            ("window_sizes", Get::Windows("attention.sliding_window_pattern", "attention.sliding_window")),
        ]],
        splits: &[],
        tensors: &[&[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Mellum: sliding and full layers with a mixture of experts each (the converter cannot write a dense layer), the experts stacked; its draft layers,
    // which the converter counts with the layers, left as the description leaves them.
    Row {
        archs: &["mellum"],
        when: None,
        family: "Mellum",
        architecture: "MellumForCausalLM",
        model_type: "mellum",
        keys: &[&[
            ("num_nextn_predict_layers", Get::Uo("nextn_predict_layers")),
            ("head_dim", Get::U("attention.key_length")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("mlp_layer_types", Get::KindsOf("ffn_gate_inp.weight", "sparse", "dense")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_swa")),
            ("rope_parameters.full_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.full_attention.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters.full_attention", Get::Scaling),
        ]],
        splits: &[],
        tensors: &[&[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Aion: Qwen3's attention (the rows as released, q and k normed a head) and a gated MLP in every layer; sliding and full layers, YaRN on the full ones
    // and the plain rotary on the sliding ones, each at its own base.
    Row {
        archs: &["aion"],
        when: None,
        family: "Aion",
        architecture: "AionInstructForCausalLM",
        model_type: "aion_instruct",
        keys: &[&[
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_swa")),
            ("rope_parameters.full_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.full_attention.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters.full_attention", Get::Scaling),
        ]],
        splits: &[],
        tensors: &[],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Dory: the release's tensors under GGUF names, nothing changed; a block is an attention or an MLP, numbered as the release numbers them, and the
    // residual's rate a block, one stored name, is the attention's or the MLP's by the block's kind. The recurrent loops are the file's count, which the
    // converter writes as its own default (the release's config says 2, its GGUF 4; llama.cpp runs a file's count unless told another).
    Row {
        archs: &["dory"],
        when: None,
        family: "Dory",
        architecture: "DoryForCausalLM",
        model_type: "dory",
        keys: &[&[
            ("head_dim", Get::U("attention.key_length")),
            ("n_input_layers", Get::U("input_layer_count")),
            ("n_recurrent_layers", Get::U("recurrent_layer_count")),
            ("n_output_layers", Get::U("output_layer_count")),
            ("n_recurrent_loops", Get::U("num_loops")),
            ("recurrent_kv_cache_mode", Get::S("recurrent_kv_cache_mode")),
            ("initializer_range", Get::F("init_std")),
            ("ngpt_alpha_init", Get::Fo("alpha_init")),
            ("layer_types", Get::Chars("layer_pattern", &[('S', "sliding_attention"), ('*', "full_attention"), ('-', "mlp")])),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("mlp_bias", Get::Lit("false")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_2")),
            ("rope_parameters.sliding_attention.partial_rotary_factor", Get::Ratio("rope.dimension_count", "attention.key_length")),
            ("rope_parameters.full_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.full_attention.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters.full_attention.partial_rotary_factor", Get::Ratio("rope.dimension_count", "attention.key_length")),
        ]],
        splits: &[],
        tensors: &[&[
            ("output_scale.weight", "lm_head.logit_scale", &[]),
            ("blk.{L}.attn_gate_scale.weight", "backbone.layers.{L}.mixer.s_gate", &[]),
            ("blk.{L}.attn_qk_scale.weight", "backbone.layers.{L}.mixer.sqk", &[]),
            ("blk.{L}.residual_alpha.weight", "backbone.layers.{L}.attn_alpha", &[Op::With("attn_q.weight")]),
            ("blk.{L}.residual_alpha.weight", "backbone.layers.{L}.mlp_alpha", &[]),
            ("blk.{L}.ffn_gate_scale.weight", "backbone.layers.{L}.mixer.suv_gate", &[]),
            ("blk.{L}.ffn_up_scale.weight", "backbone.layers.{L}.mixer.suv_up", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Nanbeige: Llama's layer (its queries' and keys' rows turned) and the passes over the layers.
    Row {
        archs: &["nanbeige"],
        when: None,
        family: "Nanbeige",
        architecture: "NanbeigeForCausalLM",
        model_type: "nanbeige",
        keys: &[
            DENSE_KEYS,
            &[("attention_bias", Get::Lit("false")), ("num_loops", Get::Uo("num_loops")), ("skip_loop_final_norm", Get::Bo("skip_loop_final_norm"))],
        ],
        splits: &[],
        tensors: &[LLAMA_QK],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Ricursive: a norm before and after each part, sliding layers with the rotary and full ones without, the output gate and the value residual where the
    // file has their tensors (the converter writes no key for them).
    Row {
        archs: &["ricursive"],
        when: None,
        family: "Ricursive",
        architecture: "RicursiveForCausalLM",
        model_type: "ricursive",
        keys: &[&[
            ("head_dim", Get::U("attention.key_length")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("use_gated_attention", Get::Has("attn_gate.weight")),
            ("use_valres", Get::Has("attn_vres_lambda.weight")),
            ("ffn_clamp_threshold", Get::FirstF("swiglu_clamp")),
            ("embed_scale", Get::Fo("embedding_scale")),
        ]],
        splits: &[],
        tensors: &[&[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Beam: a norm before and after each part, sliding layers with the rotary and full ones with none (llama.cpp writes the sliding layers' rotary for both),
    // the output gate with its bias, its leading dense layers and its experts (stacked, chosen in groups, their routers f32 as released).
    Row {
        archs: &["beam"],
        when: None,
        family: "Beam",
        architecture: "BeamForCausalLM",
        model_type: "beam",
        keys: &[&[
            ("head_dim", Get::U("attention.key_length")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("mlp_layer_types", Get::KindsOf("ffn_gate_inp.weight", "sparse", "dense")),
            ("final_logit_softcapping", Get::Fo("final_logit_softcapping")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_swa")),
            ("rope_parameters.full_attention", Get::Lit("null")),
        ]],
        splits: &[],
        tensors: &[&[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Flint: Qwen's layer with attention sinks, sliding layers, layers with no rotary, its leading dense layers and its experts (stacked) with a shared
    // expert, sigmoid-routed.
    Row {
        archs: &["flint"],
        when: None,
        family: "Flint",
        architecture: "FlintForCausalLM",
        model_type: "flint",
        keys: &[&[
            ("head_dim", Get::U("attention.key_length")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("use_sliding_window", Get::Lit("true")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("no_rope_layer_indices", Get::Where("attention.rope_pattern", false)),
            ("mlp_only_layers", Get::Range("leading_dense_block_count")),
            ("shared_expert_intermediate_size", Get::Uo("expert_shared_feed_forward_length")),
            ("router_score_function", Get::Lit("\"sigmoid\"")),
            ("softmax_type", Get::Lit("\"learnable\"")),
            ("decoder_sparse_step", Get::Lit("1")),
        ]],
        splits: &[(
            "blk.{L}.attn_qkv.weight",
            &[
                ("blk.{L}.attn_q.weight", &["num_attention_heads", "head_dim"]),
                ("blk.{L}.attn_k.weight", &["num_key_value_heads", "head_dim"]),
                ("blk.{L}.attn_v.weight", &[]),
            ],
        )],
        tensors: &[&[("blk.{L}.attn_sinks.weight", "model.layers.{L}.self_attn.softmax_offset", &[])]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Bienenelfe (its maker's name since December 2026; the converter writes `kolibri1` or, since the rename, `bienenelfe1`, the same form): a norm after each part besides the one before it,
    // sliding layers, its experts (stacked) with a shared expert, sigmoid-routed with a choice bias.
    Row {
        archs: &["kolibri1", "bienenelfe1"],
        when: None,
        family: "Bienenelfe",
        architecture: "Kolibri1ForCausalLM",
        model_type: "kolibri1",
        keys: &[&[
            ("head_dim", Get::U("attention.key_length")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("head_dtype", Get::Lit("\"float32\"")),
            ("use_sliding_window", Get::Lit("true")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("shared_expert_intermediate_size", Get::Uo("expert_shared_feed_forward_length")),
        ]],
        splits: &[],
        tensors: &[&[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // LFM3: layers of short convolutions and of attention (sliding or full, gated), a norm after each part besides the one before it, the final norm under
    // the release's name of it; the converter makes the full layers' table of rotary frequencies, which gives their rotated share.
    Row {
        archs: &["lfm3"],
        when: None,
        family: "LFM",
        architecture: "Lfm3ForCausalLM",
        model_type: "lfm3",
        keys: &[&[
            ("norm_eps", Get::F("attention.layer_norm_rms_epsilon")),
            ("num_key_value_heads", Get::Max("attention.head_count_kv")),
            ("head_dim", Get::U("attention.key_length")),
            ("attention_bias", Get::Lit("false")),
            ("layer_types", Get::Mixers("attention.head_count_kv", "attention.sliding_window_pattern", "conv", "sliding_attention", "full_attention")),
            ("conv_L_cache", Get::U("shortconv.l_cache")),
            ("conv_bias", Get::Has("shortconv.in_proj.bias")),
            ("use_attention_gate", Get::Has("attn_gate.weight")),
            ("use_sandwich_norm", Get::Has("post_ffw_norm.weight")),
            ("rope_parameters.sliding_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.sliding_attention.rope_theta", Get::F("rope.freq_base_swa")),
            ("rope_parameters.full_attention.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.full_attention.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters.full_attention.partial_rotary_factor", Get::Rotated("rope_freqs.weight", "attention.key_length")),
        ]],
        splits: &[],
        tensors: &[&[("rope_freqs.weight", "", &[]), ("output_norm.weight", "model.embedding_norm.weight", &[])]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Cohere's mixture of experts (`cohere2moe`: North Mini Code): a parallel block, sliding and full layers, a dense prefix of its own width, then the
    // experts (stacked) with the shared ones where the file has them. The converter writes the prefix's width as the feed-forward's and the experts' as
    // the experts'; it refuses shared experts that are not averaged, and llama.cpp turns the positions of every layer of the dense prefix (the class's
    // prefix pattern of 1). Its draft layers, which the converter counts with the layers, are left.
    Row {
        archs: &["cohere2moe"],
        when: None,
        family: "Cohere",
        architecture: "Cohere2MoeForCausalLM",
        model_type: "cohere2_moe",
        keys: &[&[
            ("layer_norm_eps", Get::Fo("attention.layer_norm_epsilon")),
            ("head_dim", Get::U("attention.key_length")),
            ("logit_scale", Get::F("logit_scale")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("prefix_dense_sliding_window_pattern", Get::Lit("1")),
            ("prefix_dense_intermediate_size", Get::U("feed_forward_length")),
            ("intermediate_size", Get::U("expert_feed_forward_length")),
            ("expert_selection_fn", Get::Named("expert_gating_func", GATING)),
            ("num_shared_experts", Get::Uo("expert_shared_count")),
            ("shared_expert_combination_strategy", Get::Lit("\"average\"")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
            ("use_parallel_block", Get::Lit("true")),
            ("use_gated_activation", Get::Lit("true")),
            ("use_qk_norm", Get::Lit("false")),
        ]],
        splits: &[("blk.{L}.ffn_gate_up_exps.weight", &[("blk.{L}.ffn_gate_exps.weight", &["intermediate_size"]), ("blk.{L}.ffn_up_exps.weight", &[])])],
        tensors: &[&[]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // MiniMax M3 (`minimax-m3`): the text model of the release's wrapper, its norms stored as 1 + w, per-head norms of the queries and keys, its leading
    // dense layers and its experts (stacked, with a choice bias and a shared expert), and the indexer of its sparse layers, which chooses blocks and adds
    // no values of its own. The file does not say the activation's gain and limit (llama.cpp computes with the releases' 1.702 and 7).
    Row {
        archs: &["minimax-m3"],
        when: None,
        family: "MiniMax",
        architecture: "MiniMaxM3SparseForConditionalGeneration",
        model_type: "minimax_m3_vl",
        keys: &[&[
            ("tie_word_embeddings", Get::Tied),
            ("text_config.use_gemma_norm", Get::Lit("true")),
            ("text_config.head_dim", Get::U("attention.key_length")),
            ("text_config.use_qk_norm", Get::Lit("true")),
            ("text_config.qk_norm_type", Get::Lit("\"per_head\"")),
            ("text_config.attention_output_gate", Get::Lit("false")),
            ("text_config.rotary_dim", Get::U("rope.dimension_count")),
            ("text_config.hidden_act", Get::Lit("\"swigluoai\"")),
            ("text_config.swiglu_alpha", Get::Lit("1.702")),
            ("text_config.swiglu_limit", Get::Lit("7.0")),
            ("text_config.dense_intermediate_size", Get::U("feed_forward_length")),
            ("text_config.intermediate_size", Get::U("expert_feed_forward_length")),
            ("text_config.num_local_experts", Get::U("expert_count")),
            ("text_config.use_routing_bias", Get::Has("exp_probs_b.bias")),
            ("text_config.moe_layer_freq", Get::From("leading_dense_block_count")),
            ("text_config.sparse_attention_config.use_sparse_attention", Get::Lit("true")),
            ("text_config.sparse_attention_config.sparse_num_index_heads", Get::U("attention.indexer.head_count")),
            ("text_config.sparse_attention_config.sparse_index_dim", Get::U("attention.indexer.key_length")),
            ("text_config.sparse_attention_config.sparse_topk_blocks", Get::U("attention.indexer.top_k")),
            ("text_config.sparse_attention_config.sparse_block_size", Get::U("attention.indexer.block_size")),
            ("text_config.sparse_attention_config.sparse_local_block", Get::U("attention.indexer.local_blocks")),
            ("text_config.sparse_attention_config.sparse_attention_freq", Get::Ones("attention.indexer.types")),
            ("text_config.sparse_attention_config.sparse_disable_index_value", Get::Each("1")),
        ]],
        splits: &[("blk.{L}.ffn_gate_up_exps.weight", &[("blk.{L}.ffn_gate_exps.weight", &["intermediate_size"]), ("blk.{L}.ffn_up_exps.weight", &[])])],
        tensors: &[&[
            ("output_norm.weight", "language_model.model.norm.weight", &[Op::LessOne]),
            ("blk.{L}.attn_norm.weight", "language_model.model.layers.{L}.input_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.ffn_norm.weight", "language_model.model.layers.{L}.post_attention_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.attn_q_norm.weight", "language_model.model.layers.{L}.self_attn.q_norm.weight", &[Op::LessOne]),
            ("blk.{L}.attn_k_norm.weight", "language_model.model.layers.{L}.self_attn.k_norm.weight", &[Op::LessOne]),
            ("blk.{L}.indexer.q_proj.weight", "language_model.model.layers.{L}.self_attn.index_q_proj.weight", &[]),
            ("blk.{L}.indexer.k_proj.weight", "language_model.model.layers.{L}.self_attn.index_k_proj.weight", &[]),
            ("blk.{L}.indexer.q_norm.weight", "language_model.model.layers.{L}.self_attn.index_q_norm.weight", &[Op::LessOne]),
            ("blk.{L}.indexer.k_norm.weight", "language_model.model.layers.{L}.self_attn.index_k_norm.weight", &[Op::LessOne]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Muse Glimmer (`muse-glimmer`): the text model of the release's wrapper. A norm before and after each part, the four stored as 1 + w; sliding layers,
    // which turn positions, and full ones, which have none (llama.cpp turns the sliding layers and no others, by the one base the file gives); the
    // queries' and keys' rows turned as Llama's; the attention's output gate. The converter writes the scale of the normed queries and keys as a weight
    // of the queries' norm, one value throughout, which is read back from the first layer's (the tensor's values must be at hand: a plan of a file not
    // downloaded says so). The file does not say the epsilon of the norms after each part (llama.cpp computes with the release's 1e-8).
    Row {
        archs: &["muse-glimmer"],
        when: None,
        family: "Muse Glimmer",
        architecture: "MuseGlimmerForConditionalGeneration",
        model_type: "muse_glimmer",
        keys: &[&[
            ("text_config.model_type", Get::Lit("\"muse_glimmer_text\"")),
            ("text_config.post_norm_eps", Get::Lit("1e-08")),
            ("text_config.head_dim", Get::U("attention.key_length")),
            ("text_config.attention_bias", Get::Lit("false")),
            ("text_config.hidden_activation", Get::Lit("\"silu\"")),
            ("text_config.layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("text_config.rope_parameters.rope_type", Get::Lit("\"default\"")),
            ("text_config.rope_parameters.rope_theta", Get::F("rope.freq_base")),
            ("text_config.layer_rope_theta", Get::Bases("attention.sliding_window_pattern", "rope.freq_base")),
            ("text_config.qk_scale_factor", Get::Fill("blk.0.attn_q_norm.weight")),
            ("text_config.output_multiplier", Get::F("logit_scale")),
            ("text_config.final_logit_softcapping", Get::F("final_logit_softcapping")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.attn_norm.weight", "model.language_model.layers.{L}.input_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.post_attention_norm.weight", "model.language_model.layers.{L}.post_attention_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.ffn_norm.weight", "model.language_model.layers.{L}.pre_feedforward_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.post_ffw_norm.weight", "model.language_model.layers.{L}.post_feedforward_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.attn_q.weight", "model.language_model.layers.{L}.self_attn.q_proj.weight", &[Op::Rope("num_attention_heads")]),
            ("blk.{L}.attn_k.weight", "model.language_model.layers.{L}.self_attn.k_proj.weight", &[Op::Rope("num_key_value_heads")]),
            ("blk.{L}.attn_q_norm.weight", "", &[]),
            ("blk.{L}.attn_k_norm.weight", "", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // GLM-5.3 (`glm-dsa`): DeepSeek's latent attention with an indexer (its own a layer, or the picks of the layer before), the leading dense layers, the
    // experts (stacked; sigmoid-routed with a choice bias; a shared expert), and the draft layer, which the description reads as a draft head of the
    // model's own. The converter stores the latent attention's kv_b product as two tensors, each head's key rows turned (k_b) and its value rows (v_b),
    // joined back here; it writes a KV head count of 1 (the latent's: the release's are the heads), the rotary's channels as the key's less the latent's,
    // and the experts' renormalization only where it is set.
    Row {
        archs: &["glm-dsa"],
        when: None,
        family: "GLM-5.3",
        architecture: "GlmMoeDsaForCausalLM",
        model_type: "glm_moe_dsa",
        keys: &[&[
            ("num_nextn_predict_layers", Get::Uo("nextn_predict_layers")),
            ("num_attention_heads", Get::U("attention.head_count")),
            ("num_key_value_heads", Get::U("attention.head_count")),
            ("qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
            ("v_head_dim", Get::U("attention.value_length_mla")),
            ("rope_parameters.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters", Get::Scaling),
            ("index_n_heads", Get::U("attention.indexer.head_count")),
            ("index_head_dim", Get::U("attention.indexer.key_length")),
            ("index_topk", Get::U("attention.indexer.top_k")),
            ("indexer_types", Get::Kinds("attention.indexer.types", "full", "shared")),
            ("n_routed_experts", Get::U("expert_count")),
            ("norm_topk_prob", Get::Flag("expert_weights_norm")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.attn_k_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["qk_nope_head_dim"], turned: true }]),
            ("blk.{L}.attn_v_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["v_head_dim"], turned: false }]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Mistral Large 4 (`mistral-large4`): the text model alone, read from Mistral's own checkpoint layout, whose names the release's files have too (the
    // engine's description reads them): the latent attention with its queries scaled by position, its latents lent across layers, an indexer of its own
    // names, the softmax-routed experts. The converter stores kv_b as GLM-5.3's, each head's key rows turned (as many as its width with no rotary, and
    // at a layer that turns no positions the rotary's too), the learned factors of the rotary's frequencies as what the frequencies are divided by, a KV
    // head count of 1 (the latent's) and YaRN's log multiplier as 1 where no magnitude is scaled. The release's FP8 matrices are the file's in bf16.
    Row {
        archs: &["mistral-large4"],
        when: None,
        family: "Mistral Large 4",
        architecture: "MistralLarge4ForCausalLM",
        model_type: "mistral_large4_text",
        keys: &[&[
            ("num_attention_heads", Get::U("attention.head_count")),
            ("num_key_value_heads", Get::U("attention.head_count")),
            ("head_dim", Get::U("rope.dimension_count")),
            ("qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
            ("qk_head_dim", Get::U("attention.key_length_mla")),
            ("v_head_dim", Get::U("attention.value_length_mla")),
            ("rope_parameters.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters", Get::ScalingOne),
            ("no_rope_layers", Get::Ones("attention.rope_pattern")),
            ("kv_source_layers", Get::Ints("attention.kv_source_map", &[])),
            ("layer_types", Get::Each("\"indexed_attention\"")),
            ("index_n_heads", Get::U("attention.indexer.head_count")),
            ("index_head_dim", Get::U("attention.indexer.key_length")),
            ("index_topk", Get::U("attention.indexer.top_k")),
            // (the eps of the indexer's LayerNorms alone: every other norm of the model is an RMS norm, whose eps is a key of its own)
            ("indexer_norm_eps", Get::Fo("attention.layer_norm_epsilon")),
            ("indexer_types", Get::Kinds("attention.indexer.types", "full", "shared")),
            ("n_routed_experts", Get::U("expert_count")),
            ("final_logit_softcapping", Get::F("final_logit_softcapping")),
            ("hidden_act", Get::Lit("\"silu\"")),
            ("attention_bias", Get::Lit("false")),
        ]],
        splits: &[],
        tensors: &[&[
            ("rope_freqs.weight", "lerope.alpha", &[Op::LogInv]),
            ("blk.{L}.attn_kv_a_mqa.weight", "layers.{L}.attention.wkv_a_with_mqa.weight", &[]),
            ("blk.{L}.attn_kv_a_norm.weight", "layers.{L}.attention.kv_a_norm.weight", &[]),
            (
                "blk.{L}.attn_k_b.weight",
                "layers.{L}.attention.wkv_b.weight",
                &[Op::Join { rows: &["qk_nope_head_dim", "+", "qk_rope_head_dim", "!no_rope_layers"], turned: true }],
            ),
            ("blk.{L}.attn_v_b.weight", "layers.{L}.attention.wkv_b.weight", &[Op::Join { rows: &["v_head_dim"], turned: false }]),
            ("blk.{L}.attn_ssmax.weight", "layers.{L}.attention.ssmax_scaling.s", &[]),
            ("blk.{L}.attn_ssmax.bias", "layers.{L}.attention.ssmax_scaling.b", &[]),
            ("blk.{L}.indexer.q_norm.weight", "layers.{L}.attention.indexer.q_input_norm.weight", &[]),
            ("blk.{L}.indexer.q_norm.bias", "layers.{L}.attention.indexer.q_input_norm.bias", &[]),
            ("blk.{L}.indexer.attn_q_b.weight", "layers.{L}.attention.indexer.wq_b.weight", &[]),
            ("blk.{L}.indexer.ssmax.weight", "layers.{L}.attention.indexer.ssmax_scaling.s", &[]),
            ("blk.{L}.indexer.ssmax.bias", "layers.{L}.attention.indexer.ssmax_scaling.b", &[]),
            ("blk.{L}.indexer.attn_k.weight", "layers.{L}.attention.indexer.wk.weight", &[]),
            ("blk.{L}.indexer.k_norm.weight", "layers.{L}.attention.indexer.k_norm.weight", &[]),
            ("blk.{L}.indexer.k_norm.bias", "layers.{L}.attention.indexer.k_norm.bias", &[]),
            ("blk.{L}.indexer.proj.weight", "layers.{L}.attention.indexer.weights_proj.weight", &[]),
            ("blk.{L}.ffn_gate_inp.weight", "layers.{L}.gate.weight", &[]),
            ("blk.{L}.ffn_gate_exps.weight", "layers.{L}.experts.{E}.w1.weight", &[Op::Experts]),
            ("blk.{L}.ffn_down_exps.weight", "layers.{L}.experts.{E}.w2.weight", &[Op::Experts]),
            ("blk.{L}.ffn_up_exps.weight", "layers.{L}.experts.{E}.w3.weight", &[Op::Experts]),
            ("blk.{L}.ffn_gate_shexp.weight", "layers.{L}.shared_experts.w1.weight", &[]),
            ("blk.{L}.ffn_down_shexp.weight", "layers.{L}.shared_experts.w2.weight", &[]),
            ("blk.{L}.ffn_up_shexp.weight", "layers.{L}.shared_experts.w3.weight", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Hy4 (`hy_v4`, llama.cpp's converter; `hyv4`, the name the maker's own converter gives the same form: the Hy4 preview's files hold the same tensors
    // and keys but the list of the layers with an indexer of their own, `attention.indexer.is_full` there): DeepSeek's latent attention with a sink a head
    // and an output gate, on hyper-connected streams, an indexer at the layers the file lists. The converter stores kv_b as GLM-5.3's row reads it, the
    // experts' gate and up products apart (the release's one stack, the gate's rows first), and writes nothing of the draft layers, which it drops.
    Row {
        archs: &["hy_v4"],
        when: None,
        family: "Hy4",
        architecture: "HYV4ForCausalLM",
        model_type: "hy_v4",
        keys: &[HY4_KEYS, &[("indexer_types", Get::Kinds("attention.indexer.types", "full", "shared"))]],
        splits: &[],
        tensors: &[HY4_TENSORS],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    Row {
        archs: &["hyv4"],
        when: None,
        family: "Hy4",
        architecture: "HYV4ForCausalLM",
        model_type: "hy_v4",
        keys: &[HY4_KEYS, &[("indexer_types", Get::Kinds("attention.indexer.is_full", "full", "shared"))]],
        splits: &[],
        tensors: &[HY4_TENSORS],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Ergo (`ergo`, llama.cpp's converter; the Hub's files of the family are of this form): the release's names but for the parts the converter folds.
    // It folds each residual gate into its block: the norm after the block stored as its weight times sigmoid(s), and the residual's factor
    // sqrt(1 - sigmoid(s)^2) stored beside it (`attn_resid_scale`, `ffn_resid_scale`), from which the release's gate s and norm cannot be had back
    // apart; the file is read as that form (`residual_gates_folded`: `GateP::merged`, the tensors named for it). The queries, keys and values are one
    // product, as released; the router and the shared expert's products are stored turned from the release's, and each routed expert of a stack
    // (`Op::Turn` of a stack); the release's f32 embedding is stored in bf16, as the description reads it. The Hub's files hold the routed experts as
    // MXFP4 (ggml-org's, from the MXFP4 release) or Q2_K and Q3_K (DevQuasar's, from the bf16 release).
    Row {
        archs: &["ergo"],
        when: None,
        family: "Ergo",
        architecture: "ErgoForCausalLM",
        model_type: "ergo",
        keys: &[&[
            ("first_dense_intermediate_size", Get::U("feed_forward_length")),
            ("intermediate_size", Get::U("expert_feed_forward_length")),
            ("moe_intermediate_size", Get::U("expert_feed_forward_length")),
            ("shared_intermediate_size", Get::U("expert_shared_feed_forward_length")),
            ("num_dense_blocks", Get::U("leading_dense_block_count")),
            ("moe_routed_scaling_factor", Get::F("expert_weights_scale")),
            ("moe_routing_method", Get::Named("expert_gating_func", &[(2, "sigmoid_topk")])),
            ("local_attention_window", Get::U("attention.sliding_window")),
            ("layer_types", Get::Kinds("attention.sliding_window_pattern", "sliding_attention", "full_attention")),
            ("residual_gates_folded", Get::Lit("true")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.post_attention_norm.weight", "layers.{L}.post_attention_norm.folded_weight", &[]),
            ("blk.{L}.post_ffw_norm.weight", "layers.{L}.post_ffn_norm.folded_weight", &[]),
            ("blk.{L}.attn_resid_scale.weight", "layers.{L}.post_attention_residual.factor", &[]),
            ("blk.{L}.ffn_resid_scale.weight", "layers.{L}.post_ffn_residual.factor", &[]),
            ("blk.{L}.ffn_up.weight", "layers.{L}.feed_forward.up.weight", &[]),
            ("blk.{L}.ffn_down.weight", "layers.{L}.feed_forward.down.weight", &[]),
            ("blk.{L}.ffn_gate_inp.weight", "layers.{L}.feed_forward.gate_kernel", &[Op::Turn { flip: false }]),
            ("blk.{L}.exp_probs_b.bias", "layers.{L}.feed_forward.router_bias", &[]),
            ("blk.{L}.ffn_up_exps.weight", "layers.{L}.feed_forward.up_proj", &[Op::Turn { flip: false }]),
            ("blk.{L}.ffn_down_exps.weight", "layers.{L}.feed_forward.down_proj", &[Op::Turn { flip: false }]),
            ("blk.{L}.ffn_post_exp_norm.weight", "layers.{L}.feed_forward.expert_output_norm.scale", &[]),
            ("blk.{L}.ffn_up_shexp.weight", "layers.{L}.feed_forward.shared_up_proj", &[Op::Turn { flip: false }]),
            ("blk.{L}.ffn_down_shexp.weight", "layers.{L}.feed_forward.shared_down_proj", &[Op::Turn { flip: false }]),
            ("blk.{L}.ffn_post_shexp_norm.weight", "layers.{L}.feed_forward.shared_expert_output_norm.scale", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "llama.cpp's converter folds each residual gate into the norm after its block (that norm's weight times sigmoid(s), the residual's factor \
                 sqrt(1 - sigmoid(s)^2) stored beside it), which cannot be split back into the release's gate and norm; the release's own weights are \
                 Amazon-FMR/Ergo-bf16 (and its MXFP8 and MXFP4 forms) on the Hugging Face Hub",
    },
    // ERNIE 5.5 (`ernie5_5`, llama.cpp's converter as the Hub's files of the family were made): DeepSeek-V4's names for its compressed layers and its
    // residual streams, DeepSeek-V3.2's for its latent layers (kv_b stored as two, joined back as GLM-5.3's), and a few of its own. The converter stores
    // each layer's heads' mix as the one matrix I + V U^T (`attn_vha`), from which the release's U and V cannot be had back: the file is read as that
    // form (`head_mix_whole`: `Comp::mix_whole`, `Mla::mix_whole`). It joins each stream mix's three scales into one tensor (split back), stacks the two
    // routers into one (split back), writes the logits' correction's eight numbers as metadata (`Row::floats`), and holds the release's experts stacked.
    // No drafter is written, and none is read.
    Row {
        archs: &["ernie5_5"],
        when: None,
        family: "ERNIE 5.5",
        architecture: "Ernie5_5_MoeForCausalLM",
        model_type: "ernie5_5_moe",
        keys: &[&[
            ("activation_situ_beta", Get::F("activation.situ_beta")),
            ("activation_situ_linear_beta", Get::F("activation.situ_linear_beta")),
            ("num_attention_heads", Get::U("attention.head_count")),
            ("head_dim", Get::U("attention.value_length")),
            ("kv_lora_rank", Get::U("attention.value_length")),
            ("q_lora_rank", Get::U("attention.q_lora_rank")),
            ("qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("o_lora_rank", Get::U("attention.output_lora_rank")),
            ("o_groups", Get::U("attention.output_group_count")),
            ("compress_rope_theta", Get::F("attention.compress_rope_freq_base")),
            ("compress_ratios", Get::Ints("attention.compress_ratios", &[(0, -2)])),
            ("hybrid_mla_num_attention_heads", Get::U("attention.head_count")),
            ("hybrid_mla_qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
            ("hybrid_mla_qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("hybrid_mla_v_head_dim", Get::U("attention.value_length_mla")),
            ("hybrid_mla_q_lora_rank", Get::U("attention.q_lora_rank")),
            ("hybrid_mla_kv_lora_rank", Get::U("attention.kv_lora_rank")),
            ("index_n_heads", Get::U("attention.indexer.head_count")),
            ("index_head_dim", Get::U("attention.indexer.key_length")),
            ("index_topk", Get::U("attention.indexer.top_k")),
            ("hc_mult", Get::U("hyper_connection.count")),
            ("hc_sinkhorn_iters", Get::U("hyper_connection.sinkhorn_iterations")),
            ("hc_eps", Get::F("hyper_connection.epsilon")),
            ("moe_latent_size", Get::U("expert_latent_length")),
            ("n_routed_experts", Get::U("expert_count")),
            ("num_nextn_predict_layers", Get::Lit("0")),
            ("head_mix_whole", Get::Lit("true")),
        ]],
        splits: &[
            ("blk.{L}.ffn_gate_inp.weight", &[("blk.{L}.ffn_gate_inp_a.weight", &["n_routed_experts"]), ("blk.{L}.ffn_gate_inp_b.weight", &[])]),
            (
                "blk.{L}.hc_attn_scale.weight",
                &[("blk.{L}.hc_attn_pre.weight", &["1"]), ("blk.{L}.hc_attn_post.weight", &["1"]), ("blk.{L}.hc_attn_res.weight", &[])],
            ),
            (
                "blk.{L}.hc_ffn_scale.weight",
                &[("blk.{L}.hc_ffn_pre.weight", &["1"]), ("blk.{L}.hc_ffn_post.weight", &["1"]), ("blk.{L}.hc_ffn_res.weight", &[])],
            ),
        ],
        tensors: &[&[
            // (the compressed layers', each of which has a compressor: named apart from the latent layers' by it)
            ("blk.{L}.attn_q_a.weight", "model.layers.{L}.self_attn.linear_q_down_proj.weight", &[Op::With("attn_compressor_kv.weight")]),
            ("blk.{L}.attn_q_a_norm.weight", "model.layers.{L}.self_attn.q_layernorm.weight", &[Op::With("attn_compressor_kv.weight")]),
            ("blk.{L}.attn_q_b.weight", "model.layers.{L}.self_attn.linear_q_up_proj.weight", &[Op::With("attn_compressor_kv.weight")]),
            ("blk.{L}.attn_kv_a_norm.weight", "model.layers.{L}.self_attn.kv_layernorm.weight", &[Op::With("attn_compressor_kv.weight")]),
            ("blk.{L}.attn_sinks.weight", "model.layers.{L}.self_attn.core_attention.attn_sink", &[Op::With("attn_compressor_kv.weight")]),
            ("blk.{L}.attn_sinks.weight", "model.layers.{L}.self_attn.core_attention.softmax_offset", &[]),
            ("blk.{L}.attn_kv.weight", "model.layers.{L}.self_attn.linear_kv_proj.weight", &[]),
            ("blk.{L}.attn_output_a.weight", "model.layers.{L}.self_attn.linear_o_group_proj", &[]),
            ("blk.{L}.attn_output_b.weight", "model.layers.{L}.self_attn.o_proj.weight", &[]),
            ("blk.{L}.attn_compressor_ape.weight", "model.layers.{L}.self_attn.core_attention.compressor.ape", &[]),
            ("blk.{L}.attn_compressor_gate.weight", "model.layers.{L}.self_attn.core_attention.compressor.linear_wgate.weight", &[]),
            ("blk.{L}.attn_compressor_kv.weight", "model.layers.{L}.self_attn.core_attention.compressor.linear_wkv.weight", &[]),
            ("blk.{L}.attn_compressor_norm.weight", "model.layers.{L}.self_attn.core_attention.compressor.norm.weight", &[]),
            ("blk.{L}.attn_vha.weight", "model.layers.{L}.self_attn.vha_mix", &[]),
            // (the latent layers': kv_b stored as two, its indexer under the core attention)
            ("blk.{L}.attn_k_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["hybrid_mla_qk_nope_head_dim"], turned: true }]),
            ("blk.{L}.attn_v_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["hybrid_mla_v_head_dim"], turned: false }]),
            ("blk.{L}.indexer.attn_q_b.weight", "model.layers.{L}.self_attn.core_attention.indexer.wq_b.weight", &[]),
            ("blk.{L}.indexer.attn_k.weight", "model.layers.{L}.self_attn.core_attention.indexer.wk.weight", &[]),
            ("blk.{L}.indexer.k_norm.weight", "model.layers.{L}.self_attn.core_attention.indexer.k_norm.weight", &[]),
            ("blk.{L}.indexer.k_norm.bias", "model.layers.{L}.self_attn.core_attention.indexer.k_norm.bias", &[]),
            ("blk.{L}.indexer.proj.weight", "model.layers.{L}.self_attn.core_attention.indexer.weights_proj.weight", &[]),
            // (the residual streams' mixes, their products stored turned and their three scales one tensor)
            ("blk.{L}.hc_attn_fn.weight", "model.layers.{L}.self_attention_hyper_connection.mapping_proj.weight", &[Op::Turn { flip: false }]),
            ("blk.{L}.hc_attn_base.weight", "model.layers.{L}.self_attention_hyper_connection.bias", &[]),
            ("blk.{L}.hc_attn_pre.weight", "model.layers.{L}.self_attention_hyper_connection.alpha_pre", &[]),
            ("blk.{L}.hc_attn_post.weight", "model.layers.{L}.self_attention_hyper_connection.alpha_post", &[]),
            ("blk.{L}.hc_attn_res.weight", "model.layers.{L}.self_attention_hyper_connection.alpha_res", &[]),
            ("blk.{L}.hc_ffn_fn.weight", "model.layers.{L}.mlp_hyper_connection.mapping_proj.weight", &[Op::Turn { flip: false }]),
            ("blk.{L}.hc_ffn_base.weight", "model.layers.{L}.mlp_hyper_connection.bias", &[]),
            ("blk.{L}.hc_ffn_pre.weight", "model.layers.{L}.mlp_hyper_connection.alpha_pre", &[]),
            ("blk.{L}.hc_ffn_post.weight", "model.layers.{L}.mlp_hyper_connection.alpha_post", &[]),
            ("blk.{L}.hc_ffn_res.weight", "model.layers.{L}.mlp_hyper_connection.alpha_res", &[]),
            ("output_hc_fn.weight", "model.mhc_contract.hc_head_fn", &[Op::Turn { flip: false }]),
            ("output_hc_base.weight", "model.mhc_contract.hc_head_base", &[]),
            ("output_hc_scale.weight", "model.mhc_contract.hc_head_scale", &[]),
            // (the experts in a latent: two routers, a learned scale an expert, the projections down and up and the latent's norm, the shared expert)
            ("blk.{L}.ffn_gate_inp_a.weight", "model.layers.{L}.block_sparse_moe.gate.weight", &[]),
            ("blk.{L}.ffn_gate_inp_b.weight", "model.layers.{L}.block_sparse_moe.gate.weight_1", &[]),
            ("blk.{L}.exp_probs_b.bias", "model.layers.{L}.block_sparse_moe.e_score_correction_bias", &[]),
            ("blk.{L}.exp_scale.weight", "model.layers.{L}.block_sparse_moe.gate.routed_scaling_factor_param", &[]),
            ("blk.{L}.ffn_routed_down.weight", "model.layers.{L}.block_sparse_moe.fc1_latent_proj.weight", &[]),
            ("blk.{L}.ffn_routed_up.weight", "model.layers.{L}.block_sparse_moe.fc2_latent_proj.weight", &[]),
            ("blk.{L}.ffn_routed_norm.weight", "model.layers.{L}.block_sparse_moe.latent_norm.weight", &[]),
            ("blk.{L}.ffn_gate_shexp.weight", "model.layers.{L}.block_sparse_moe.shared_experts.w1.weight", &[]),
            ("blk.{L}.ffn_up_shexp.weight", "model.layers.{L}.block_sparse_moe.shared_experts.w3.weight", &[]),
            ("blk.{L}.ffn_down_shexp.weight", "model.layers.{L}.block_sparse_moe.shared_experts.w2.weight", &[]),
            ("blk.{L}.ffn_gate_exps.weight", "model.layers.{L}.block_sparse_moe.experts.{E}.w1.weight", &[Op::Experts]),
            ("blk.{L}.ffn_up_exps.weight", "model.layers.{L}.block_sparse_moe.experts.{E}.w3.weight", &[Op::Experts]),
            ("blk.{L}.ffn_down_exps.weight", "model.layers.{L}.block_sparse_moe.experts.{E}.w2.weight", &[Op::Experts]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[("logit_multimax", "model.lm_head.multimax_ranges", 0, 4), ("logit_multimax", "model.lm_head.multimax_ts", 4, 4)],
        merged: "llama.cpp's converter stores each layer's mix of the attention heads' outputs as the one matrix I + V U^T, which cannot be split back \
                 into the release's U and V; the release's own weights are baidu/ERNIE-5.5-Flash-Preview-BF16 and baidu/ERNIE-5.5-Flash-Base-BF16 on the \
                 Hugging Face Hub",
    },
    // A.X-K2 (`axk2`, its maker's own llama.cpp converter): DeepSeek-V3.2's latent attention with an indexer, the leading dense layer and the experts
    // (stacked; sigmoid-routed in groups with a choice bias; a shared expert), with a gated RMS norm (the norm and its two low-rank products) before the
    // attention and before the experts, and the queries' product one with their output gate's. The release holds that product by blocks (a head's query
    // rows read the normed query latent, its gate rows the raw one beside it, zeros elsewhere); the converter stores its two blocks that are not zeros
    // (`attn_q_b`, `attn_gate`) and kv_b as GLM-5.3's: each joined back. It writes a KV head count of 1 (the latent's), the query's key width (its part
    // with no rotary and its rotary's) as `key_length_mla`, and YaRN's mscale_all_dim as 0.1 times it.
    Row {
        archs: &["axk2"],
        when: None,
        family: "A.X-K2",
        architecture: "AXK2ForCausalLM",
        model_type: "axk2",
        keys: &[&[
            ("num_attention_heads", Get::U("attention.head_count")),
            ("num_key_value_heads", Get::U("attention.head_count")),
            ("qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
            ("v_head_dim", Get::U("attention.value_length_mla")),
            ("rope_parameters.rope_type", Get::Lit("\"default\"")),
            ("rope_parameters.rope_theta", Get::F("rope.freq_base")),
            ("rope_parameters", Get::ScalingMla),
            ("index_n_heads", Get::U("attention.indexer.head_count")),
            ("index_head_dim", Get::U("attention.indexer.key_length")),
            ("index_topk", Get::U("attention.indexer.top_k")),
            ("gated_norm_rank", Get::U("gated_norm_rank")),
            ("n_routed_experts", Get::U("expert_count")),
            ("norm_topk_prob", Get::Flag("expert_weights_norm")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.attn_norm.weight", "model.layers.{L}.input_layernorm.norm.weight", &[]),
            ("blk.{L}.attn_norm_gate_a.weight", "model.layers.{L}.input_layernorm.W_down.weight", &[]),
            ("blk.{L}.attn_norm_gate_b.weight", "model.layers.{L}.input_layernorm.W_up.weight", &[]),
            ("blk.{L}.ffn_norm.weight", "model.layers.{L}.post_attention_layernorm.norm.weight", &[Op::With("ffn_norm_gate_a.weight")]),
            ("blk.{L}.ffn_norm_gate_a.weight", "model.layers.{L}.post_attention_layernorm.W_down.weight", &[]),
            ("blk.{L}.ffn_norm_gate_b.weight", "model.layers.{L}.post_attention_layernorm.W_up.weight", &[]),
            (
                "blk.{L}.attn_q_b.weight",
                "model.layers.{L}.self_attn.q_b_proj.weight",
                &[Op::Block { rows: &["qk_nope_head_dim", "+", "qk_rope_head_dim"], at: &[] }],
            ),
            ("blk.{L}.attn_gate.weight", "model.layers.{L}.self_attn.q_b_proj.weight", &[Op::Block { rows: &["v_head_dim"], at: &["q_lora_rank"] }]),
            ("blk.{L}.attn_k_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["qk_nope_head_dim"], turned: true }]),
            ("blk.{L}.attn_v_b.weight", "model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["v_head_dim"], turned: false }]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // GLM-5.3-Flash (`glm5-next`): the text model of the release's wrapper on residual streams (hyper-connections, their mixes a block), its
    // layers the Kimi delta attention or a latent attention with no rotary and an indexer over pools of keys, the leading dense layers and the experts
    // (stacked, as GLM-5.3's). The converter writes the layers' kinds as their KV heads (0 at the delta attention's), stores the latent attention's kv_b
    // as GLM-5.3's (joined back), the convolutions [1, C, 1, K] and A_log as -exp(A_log); its draft layer, which the description leaves, is left.
    Row {
        archs: &["glm5-next"],
        when: None,
        family: "GLM-5.3-Flash",
        architecture: "Glm5NextForConditionalGeneration",
        model_type: "glm5_next",
        keys: &[&[
            ("tie_word_embeddings", Get::Tied),
            ("text_config.model_type", Get::Lit("\"glm5_next_text\"")),
            ("text_config.num_nextn_predict_layers", Get::Uo("nextn_predict_layers")),
            ("text_config.num_attention_heads", Get::U("attention.head_count")),
            ("text_config.num_key_value_heads", Get::U("attention.head_count")),
            ("text_config.layer_types", Get::Kinds("attention.head_count_kv", "deepseek_sparse_attention", "linear_attention")),
            ("text_config.linear_attn_config.num_heads", Get::U("attention.head_count")),
            ("text_config.linear_attn_config.head_dim", Get::U("kda.head_dim")),
            ("text_config.linear_attn_config.short_conv_kernel_size", Get::U("ssm.conv_kernel")),
            ("text_config.linear_attn_config.gate_lower_bound", Get::Fo("kda.gate_lower_bound")),
            ("text_config.mla_use_nope", Get::Lit("true")),
            ("text_config.qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("text_config.qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
            ("text_config.v_head_dim", Get::U("attention.value_length_mla")),
            ("text_config.index_n_heads", Get::U("attention.indexer.head_count")),
            ("text_config.index_head_dim", Get::U("attention.indexer.key_length")),
            ("text_config.index_topk", Get::U("attention.indexer.top_k")),
            ("text_config.index_kpool", Get::U("attention.indexer.kpool")),
            ("text_config.index_kpool_always_select_tail", Get::Bo("attention.indexer.kpool_select_tail")),
            ("text_config.indexer_types", Get::Kinds("attention.indexer.types", "full", "shared")),
            ("text_config.mhc", Get::Lit("true")),
            ("text_config.hc_mult", Get::U("hyper_connection.count")),
            ("text_config.hc_sinkhorn_iters", Get::U("hyper_connection.sinkhorn_iterations")),
            ("text_config.hc_eps", Get::F("hyper_connection.epsilon")),
            ("text_config.n_routed_experts", Get::U("expert_count")),
            ("text_config.swiglu_limit", Get::FirstF("swiglu_clamp_exp")),
            ("text_config.hidden_act", Get::Lit("\"silu\"")),
            ("text_config.attention_bias", Get::Lit("false")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.ssm_conv1d_q.weight", "model.language_model.layers.{L}.self_attn.q_conv1d.weight", &[Op::Conv]),
            ("blk.{L}.ssm_conv1d_k.weight", "model.language_model.layers.{L}.self_attn.k_conv1d.weight", &[Op::Conv]),
            ("blk.{L}.ssm_conv1d_v.weight", "model.language_model.layers.{L}.self_attn.v_conv1d.weight", &[Op::Conv]),
            ("blk.{L}.ssm_a", "model.language_model.layers.{L}.self_attn.A_log", &[Op::LogNeg]),
            (
                "blk.{L}.attn_k_b.weight",
                "model.language_model.layers.{L}.self_attn.kv_b_proj.weight",
                &[Op::Join { rows: &["qk_nope_head_dim"], turned: true }],
            ),
            ("blk.{L}.attn_v_b.weight", "model.language_model.layers.{L}.self_attn.kv_b_proj.weight", &[Op::Join { rows: &["v_head_dim"], turned: false }]),
            ("blk.{L}.indexer_compressor_gate.weight", "model.language_model.layers.{L}.self_attn.indexer.index_kpool_compress_gate", &[]),
            ("blk.{L}.indexer_compressor_ape.weight", "model.language_model.layers.{L}.self_attn.indexer.index_kpool_compress_ape", &[]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Ling (`bailingmoe3`): the text model alone (`bailing_hybrid`), groups of layers of the Kimi delta attention each closed by a latent attention with
    // a head-wise output gate, the leading dense layers and the experts (stacked; sigmoid-routed in groups with a choice bias; a shared MLP; a limit a
    // layer), and the draft layer, which the description reads as a draft head of the model's own. The converter writes the group's size as each layer's
    // KV heads (1 at a latent attention's), stores kv_b as GLM-5.3's (joined back), A_log as exp(A_log), the convolutions [1, C, 1, K], and the
    // attention output under one name, `dense` at the latent attention's layers and `o_proj` at the others. It refuses low-rank gates, the unbounded
    // decay and element-wise output gates, so those keys have the one value every file it writes has.
    Row {
        archs: &["bailingmoe3"],
        when: None,
        family: "Ling",
        architecture: "BailingHybridForCausalLM",
        model_type: "bailing_hybrid",
        keys: &[&[
            ("num_nextn_predict_layers", Get::Uo("nextn_predict_layers")),
            ("num_attention_heads", Get::U("attention.head_count")),
            ("num_key_value_heads", Get::U("attention.head_count")),
            ("layer_group_size", Get::Period("attention.head_count_kv")),
            ("head_dim", Get::U("kda.head_dim")),
            ("short_conv_kernel_size", Get::U("ssm.conv_kernel")),
            ("no_kda_lora", Get::Lit("true")),
            ("kda_safe_gate", Get::Bo("kda.safe_gate")),
            ("kda_lower_bound", Get::Fo("kda.gate_lower_bound")),
            ("qk_rope_head_dim", Get::U("rope.dimension_count")),
            ("qk_nope_head_dim", Get::Less("attention.key_length_mla", "rope.dimension_count")),
            ("v_head_dim", Get::U("attention.value_length_mla")),
            ("mrope_section", Get::Three("rope.dimension_sections")),
            ("use_mla_nope", Get::Lit("false")),
            ("gated_attention_proj_granularity_type", Get::Lit("\"head_wise\"")),
            ("moe_shared_expert_intermediate_size", Get::U("expert_shared_feed_forward_length")),
            ("num_shared_experts", Get::Uo("expert_shared_count")),
            ("score_function", Get::Named("expert_gating_func", GATING)),
            ("expert_swiglu_limit_list", Get::Floats("swiglu_clamp_exp")),
            ("share_expert_swiglu_limit_list", Get::Floats("swiglu_clamp_shexp")),
            ("hidden_act", Get::Lit("\"silu\"")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.attn_output.weight", "model.layers.{L}.attention.dense.weight", &[Op::With("attn_kv_a_mqa.weight")]),
            ("blk.{L}.ssm_conv1d_q.weight", "model.layers.{L}.attention.q_conv1d.weight", &[Op::Conv]),
            ("blk.{L}.ssm_conv1d_k.weight", "model.layers.{L}.attention.k_conv1d.weight", &[Op::Conv]),
            ("blk.{L}.ssm_conv1d_v.weight", "model.layers.{L}.attention.v_conv1d.weight", &[Op::Conv]),
            ("blk.{L}.attn_gate.weight", "model.layers.{L}.attention.g_proj.weight", &[Op::With("attn_kv_a_mqa.weight")]),
            ("blk.{L}.ssm_a", "model.layers.{L}.attention.A_log", &[Op::Log]),
            ("blk.{L}.attn_k_b.weight", "model.layers.{L}.attention.kv_b_proj.weight", &[Op::Join { rows: &["qk_nope_head_dim"], turned: true }]),
            ("blk.{L}.attn_v_b.weight", "model.layers.{L}.attention.kv_b_proj.weight", &[Op::Join { rows: &["v_head_dim"], turned: false }]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Nemotron 3 (`nemotron_h_moe`): layers of Mamba-2, of attention with no positions, and of experts (relu2, not gated; sigmoid-routed with a choice
    // bias; a shared expert; a latent projection around them where the release has one). The converter writes the layers' kinds as their KV heads and
    // feed-forward widths, the Mamba-2 heads as the time step's rank, A as -exp(A_log) [heads, 1], D [heads, 1], the gated norm [groups, inner / groups]
    // and the convolution squeezed [C, K], and turns the attention's queries' and keys' rows as Llama's (though it has no rotary). Its draft layer, which
    // the description leaves, is left.
    Row {
        archs: &["nemotron_h_moe"],
        when: None,
        family: "Nemotron 3",
        architecture: "NemotronHForCausalLM",
        model_type: "nemotron_h",
        keys: &[&[
            ("num_nextn_predict_layers", Get::Uo("nextn_predict_layers")),
            ("layer_norm_epsilon", Get::Fo("attention.layer_norm_epsilon")),
            ("norm_eps", Get::Fo("attention.layer_norm_rms_epsilon")),
            ("hybrid_override_pattern", Get::Letters("attention.head_count_kv", "feed_forward_length", "*EM")),
            ("mamba_num_heads", Get::U("ssm.time_step_rank")),
            ("mamba_head_dim", Get::Div("ssm.inner_size", "ssm.time_step_rank")),
            ("n_groups", Get::U("ssm.group_count")),
            ("ssm_state_size", Get::U("ssm.state_size")),
            ("conv_kernel", Get::U("ssm.conv_kernel")),
            ("use_conv_bias", Get::Has("ssm_conv1d.bias")),
            ("num_key_value_heads", Get::Max("attention.head_count_kv")),
            ("head_dim", Get::U("attention.key_length")),
            ("n_routed_experts", Get::U("expert_count")),
            ("moe_shared_expert_intermediate_size", Get::U("expert_shared_feed_forward_length")),
            ("moe_latent_size", Get::Uo("moe_latent_size")),
            ("mlp_hidden_act", Get::Lit("\"relu2\"")),
        ]],
        splits: &[],
        tensors: &[&[
            ("blk.{L}.ssm_a", "backbone.layers.{L}.mixer.A_log", &[Op::LogNeg]),
            ("blk.{L}.attn_q.weight", "backbone.layers.{L}.mixer.q_proj.weight", &[Op::Rope("num_attention_heads")]),
            ("blk.{L}.attn_k.weight", "backbone.layers.{L}.mixer.k_proj.weight", &[Op::Rope("num_key_value_heads")]),
        ]],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    // Qwen 4 (`qwen4exp`: Qwen3.8-Flash-Next, the preview, and Qwen4, the release, under one architecture, told apart by the name of their tokenizer the
    // converter writes, `qwen4` for Qwen4's): the Qwen3.5 layout's Gated DeltaNet and gated attention with an indexer, every block in gated residuals over
    // streams in place of its norm, the experts stacked, and the hashed n-gram embedding before one layer. Undone: the norms stored as 1 + w, the value
    // heads tiled and A_log as -exp(A_log) (Qwen3.5's), the indexer's one product of queries and keys stored as two (joined back), the experts' gate and up
    // products stored as two (joined back, each expert's gate rows then its up rows), each residual's mixing product merged with its injection
    // ([down | inject], split back), and the n-gram table's shards joined into one (split back into the release's 128, a number the file does not hold
    // but both releases have) with its hash constants, int64 tensors of the release, as lists of the metadata. The base and padding of the n-gram tables
    // are not in the file: `Get::Ngram` takes them from the tables' sizes and checks them. The draft layer the converter counts with the layers, the block
    // after the last, is the release's `mtp.`: a layer of its names, and a front whose two products are stored as one, side by side (`Op::Columns`).
    Row {
        archs: &["qwen4exp"],
        when: None,
        family: "Qwen 4",
        architecture: "Qwen4ExpForConditionalGeneration",
        model_type: "qwen4_exp",
        keys: &[&[
            (
                "architectures",
                Get::Text("tokenizer.ggml.pre", &[("qwen4", "[\"Qwen4MoeForConditionalGeneration\"]")], "[\"Qwen4ExpForConditionalGeneration\"]"),
            ),
            ("model_type", Get::Text("tokenizer.ggml.pre", &[("qwen4", "\"qwen4_moe\"")], "\"qwen4_exp\"")),
            ("tie_word_embeddings", Get::Tied),
            ("text_config.model_type", Get::Text("tokenizer.ggml.pre", &[("qwen4", "\"qwen4_moe_text\"")], "\"qwen4_exp_text\"")),
            ("text_config.tie_word_embeddings", Get::Tied),
            ("text_config.head_dim", Get::U("attention.key_length")),
            ("text_config.full_attention_interval", Get::Uo("full_attention_interval")),
            ("text_config.layer_types", Get::Kinds("attention.recurrent_layers", "linear_attention", "full_attention")),
            ("text_config.linear_conv_kernel_dim", Get::U("ssm.conv_kernel")),
            ("text_config.linear_key_head_dim", Get::U("ssm.state_size")),
            ("text_config.linear_num_key_heads", Get::U("ssm.group_count")),
            ("text_config.linear_num_value_heads", Get::U("ssm.time_step_rank")),
            ("text_config.linear_value_head_dim", Get::Div("ssm.inner_size", "ssm.time_step_rank")),
            ("text_config.rope_parameters.rope_type", Get::Lit("\"default\"")),
            ("text_config.rope_parameters.rope_theta", Get::F("rope.freq_base")),
            ("text_config.rope_parameters.partial_rotary_factor", Get::Ratio("rope.dimension_count", "attention.key_length")),
            ("text_config.rope_parameters.mrope_section", Get::Three("rope.dimension_sections")),
            ("text_config.rope_parameters.mrope_interleaved", Get::Lit("true")),
            ("text_config.rope_parameters", Get::Scaling),
            ("text_config.attention_bias", Get::Lit("false")),
            ("text_config.hidden_act", Get::Lit("\"silu\"")),
            ("text_config.output_gate_type", Get::Lit("\"sigmoid\"")),
            ("text_config.mamba_ssm_dtype", Get::Lit("\"float32\"")),
            ("text_config.shared_expert_intermediate_size", Get::Uo("expert_shared_feed_forward_length")),
            ("text_config.mtp_num_hidden_layers", Get::Uo("nextn_predict_layers")),
            ("text_config.hc_count", Get::U("hyper_connection.count")),
            ("text_config.hc_lowrank", Get::U("hyper_connection.low_rank")),
            ("text_config.indexer_n_heads", Get::U("attention.indexer.head_count")),
            ("text_config.indexer_kv_heads", Get::Lit("1")),
            ("text_config.indexer_head_dim", Get::U("attention.indexer.key_length")),
            ("text_config.indexer_budget", Get::U("attention.indexer.top_k")),
            ("text_config.indexer_compress_ratio", Get::Max("attention.compress_ratios")),
            ("text_config.ple_layer_ids", Get::OneBased("ple.layers")),
            ("text_config.ngram_size", Get::U("ple.ngram_size")),
            ("text_config.heads_per_ngram", Get::U("ple.heads_per_ngram")),
            ("text_config.ple_conv_kernel_size", Get::U("ple.conv_kernel")),
            ("text_config.ple_embed_dim", Get::TimesLen("embedding_length_per_layer_input", "ple.head_vocab_sizes")),
            ("text_config.eos_token_id", Get::U("ple.eos_token_id")),
            ("text_config.split_ngram_parts", Get::Lit("128")),
            (
                "text_config",
                Get::Ngram { sizes: "ple.head_vocab_sizes", offsets: "ple.head_offsets", mults: "ple.layer_multipliers", table: "per_layer_token_embd.weight" },
            ),
        ]],
        splits: &[
            (
                "blk.{L}.attn_qkv_gate.weight",
                &[
                    ("blk.{L}.attn_qkv.weight", &["2", "linear_num_key_heads", "linear_key_head_dim", "+", "linear_num_value_heads", "linear_value_head_dim"]),
                    ("blk.{L}.attn_gate.weight", &[]),
                ],
            ),
            ("blk.{L}.ssm_beta_alpha.weight", &[("blk.{L}.ssm_beta.weight", &["linear_num_value_heads"]), ("blk.{L}.ssm_alpha.weight", &[])]),
            ("blk.{L}.hc_attn_down_inject.weight", &[("blk.{L}.hc_attn_down.weight", &["hc_lowrank"]), ("blk.{L}.hc_attn_inject.weight", &[])]),
            ("blk.{L}.hc_ffn_down_inject.weight", &[("blk.{L}.hc_ffn_down.weight", &["hc_lowrank"]), ("blk.{L}.hc_ffn_inject.weight", &[])]),
        ],
        tensors: &[&[
            ("blk.{L}.nextn.eh_proj.weight", "mtp.fc_embedding.weight", &[Op::Columns { at: 0, of: 2 }]),
            ("blk.{L}.nextn.eh_proj.weight", "mtp.fc_hidden.weight", &[Op::Columns { at: 1, of: 2 }]),
            ("blk.{L}.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", &[Op::LessOne]),
            ("blk.{L}.nextn.hnorm.weight", "mtp.pre_fc_norm_hidden.weight", &[Op::LessOne]),
            ("blk.{L}.nextn.hc_head_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight", &[Op::LessOne]),
            ("blk.{L}.nextn.hc_head_down.weight", "mtp.hyper_connection_mixer.input_mix_weight_down.weight", &[]),
            ("blk.{L}.nextn.hc_head_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight", &[]),
            ("output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", &[Op::LessOne]),
            ("output_hc_down.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &[]),
            ("output_hc_up.weight", "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &[]),
            ("blk.{L}.hc_attn_norm.weight", "model.language_model.layers.{L}.attn_hyper_connection.hc_norm.weight", &[Op::LessOne]),
            ("blk.{L}.hc_attn_down.weight", "model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_down.weight", &[]),
            ("blk.{L}.hc_attn_up.weight", "model.language_model.layers.{L}.attn_hyper_connection.input_mix_weight_up.weight", &[]),
            ("blk.{L}.hc_attn_inject.weight", "model.language_model.layers.{L}.attn_hyper_connection.block_inject_weight.weight", &[]),
            ("blk.{L}.hc_ffn_norm.weight", "model.language_model.layers.{L}.mlp_hyper_connection.hc_norm.weight", &[Op::LessOne]),
            ("blk.{L}.hc_ffn_down.weight", "model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_down.weight", &[]),
            ("blk.{L}.hc_ffn_up.weight", "model.language_model.layers.{L}.mlp_hyper_connection.input_mix_weight_up.weight", &[]),
            ("blk.{L}.hc_ffn_inject.weight", "model.language_model.layers.{L}.mlp_hyper_connection.block_inject_weight.weight", &[]),
            ("blk.{L}.attn_q_norm.weight", "model.language_model.layers.{L}.self_attn.q_norm.weight", &[Op::LessOne]),
            ("blk.{L}.attn_k_norm.weight", "model.language_model.layers.{L}.self_attn.k_norm.weight", &[Op::LessOne]),
            (
                "blk.{L}.indexer.q_proj.weight",
                "model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight",
                &[Op::Join { rows: &["indexer_n_heads", "indexer_head_dim"], turned: false }],
            ),
            (
                "blk.{L}.indexer.k_proj.weight",
                "model.language_model.layers.{L}.self_attn.indexer.index_qk_proj.weight",
                &[Op::Join { rows: &["indexer_kv_heads", "indexer_head_dim"], turned: false }],
            ),
            ("blk.{L}.indexer.q_norm.weight", "model.language_model.layers.{L}.self_attn.indexer.q_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.indexer.k_norm.weight", "model.language_model.layers.{L}.self_attn.indexer.k_layernorm.weight", &[Op::LessOne]),
            ("blk.{L}.attn_qkv.weight", "model.language_model.layers.{L}.linear_attn.in_proj_qkv.weight", &[Op::VHeads { qk: true, head: true, cols: false }]),
            ("blk.{L}.attn_gate.weight", "model.language_model.layers.{L}.linear_attn.in_proj_z.weight", &[Op::VHeads { qk: false, head: true, cols: false }]),
            ("blk.{L}.ssm_beta.weight", "model.language_model.layers.{L}.linear_attn.in_proj_b.weight", &[Op::VHeads { qk: false, head: false, cols: false }]),
            ("blk.{L}.ssm_alpha.weight", "model.language_model.layers.{L}.linear_attn.in_proj_a.weight", &[Op::VHeads { qk: false, head: false, cols: false }]),
            ("blk.{L}.ssm_conv1d.weight", "model.language_model.layers.{L}.linear_attn.conv1d.weight", &[Op::VHeads { qk: true, head: true, cols: false }]),
            ("blk.{L}.ssm_a", "model.language_model.layers.{L}.linear_attn.A_log", &[Op::VHeads { qk: false, head: false, cols: false }, Op::LogNeg]),
            ("blk.{L}.ssm_dt.bias", "model.language_model.layers.{L}.linear_attn.dt_bias", &[Op::VHeads { qk: false, head: false, cols: false }]),
            ("blk.{L}.ssm_norm.weight", "model.language_model.layers.{L}.linear_attn.norm.weight", &[]),
            ("blk.{L}.ssm_out.weight", "model.language_model.layers.{L}.linear_attn.out_proj.weight", &[Op::VHeads { qk: false, head: true, cols: true }]),
            (
                "blk.{L}.ffn_gate_exps.weight",
                "model.language_model.layers.{L}.mlp.experts.gate_up_proj",
                &[Op::Join { rows: &["moe_intermediate_size"], turned: false }],
            ),
            (
                "blk.{L}.ffn_up_exps.weight",
                "model.language_model.layers.{L}.mlp.experts.gate_up_proj",
                &[Op::Join { rows: &["moe_intermediate_size"], turned: false }],
            ),
            ("blk.{L}.ple_norm_query.weight", "model.language_model.layers.{L}.ple.norm_query.weight", &[Op::LessOne]),
            ("blk.{L}.ple_key.weight", "model.language_model.layers.{L}.ple.key_proj.weight", &[]),
            ("blk.{L}.ple_value.weight", "model.language_model.layers.{L}.ple.value_proj.weight", &[]),
            ("blk.{L}.ple_norm_key.weight", "model.language_model.layers.{L}.ple.norm_key.weight", &[Op::LessOne]),
            ("blk.{L}.ple_norm_conv.weight", "model.language_model.layers.{L}.ple.norm_conv.weight", &[Op::LessOne]),
            ("blk.{L}.ple_conv1d.weight", "model.language_model.layers.{L}.ple.conv1d.weight", &[]),
            (
                "per_layer_token_embd.weight",
                "model.language_model.layers.{L}.ple.ple_embedding.ngram_embedding.shard_{S}.weight",
                &[Op::Shards { parts: "split_ngram_parts", layer: "ple_layer_ids" }],
            ),
        ]],
        refuse: &[
            ("per_layer_token_embd.scale", "an FP8 n-gram table with one scale for the whole table, which no reader of a table read by rows takes"),
            ("blk.{L}.ffn_gate_up_exps.weight", "the experts' gate and up products as one, which this reading does not take yet"),
        ],
        ints: &[
            ("ple.layer_multipliers", "model.language_model.layers.{L}.ple.ple_embedding.layer_multipliers", "ple_layer_ids"),
            ("ple.head_vocab_sizes", "model.language_model.layers.{L}.ple.ple_embedding.ngram_heads_vocab_sizes", "ple_layer_ids"),
            ("ple.head_offsets", "model.language_model.layers.{L}.ple.ple_embedding.ngram_heads_offsets", "ple_layer_ids"),
        ],
        floats: &[],
        merged: "",
    },
    Row {
        archs: &["alice_ai"],
        when: None,
        family: "AliceAI",
        architecture: "AliceAIForCausalLM",
        model_type: "alice_ai",
        keys: &[ALICE_KEYS],
        splits: &[],
        tensors: &[ALICE_TENSORS],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    Row {
        archs: &["inkling2"],
        when: None,
        family: "Inkling 2",
        architecture: "Inkling2ForConditionalGeneration",
        model_type: "inkling2",
        keys: &[INKLING2_KEYS],
        splits: &[],
        tensors: &[INKLING2_TENSORS],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
    Row {
        archs: &["inkling2_loop"],
        when: None,
        family: "Inkling 2",
        architecture: "Inkling2LoopForConditionalGeneration",
        model_type: "inkling2_loop",
        keys: &[INKLING2_KEYS, INKLING2_LOOP_KEYS],
        splits: &[],
        tensors: &[INKLING2_TENSORS, INKLING2_LOOP_TENSORS],
        refuse: &[],
        ints: &[],
        floats: &[],
        merged: "",
    },
];

/// The families of the engine whose GGUF form the engine does not read, by the architecture names llama.cpp writes: the family and why.
pub const REFUSED: &[(&[&str], &str, &str)] = &[
    (
        &["kimi-k3", "kimi-k31"],
        "Kimi-K3",
        "the converter stores each attention residual's norm and projection as their product, one tensor for two, which cannot be split back",
    ),
    (&["deepseek4"], "DeepSeek-V4", "the converter stores the release's FP8 matrices as Q8_0, a quantized type, and drops the hash layers' gate bias"),
    (&["deepseek41"], "DeepSeek-V4.1", "the converter stores the engram's query and key weights as their product, which cannot be split back"),
    (
        &["muse-spark"],
        "Muse Spark",
        "the converter stores the residual gates as clamped sigmoids of the release's and the router times the output multiplier, which cannot be undone exactly",
    ),
    (
        &["nemotron_h"],
        "Nemotron-H",
        "the converter writes this architecture for Nemotron-H's dense form, whose MLP layers are not a layer the engine runs (it runs Nemotron 3's \
         mixture of experts, `nemotron_h_moe`)",
    ),
    (
        &["dots3note"],
        "dots",
        "the converter scales the latent attention's norms where the release's config asks it and does not record that it did, so the file does not say \
         which norms are the release's",
    ),
    (
        &["mimo2"],
        "MiMo",
        "the converter writes neither the routed experts' scaling factor nor whether their weights are renormalized, which its description reads",
    ),
    (
        &["hy_v4_flash"],
        "Hy4 Flash",
        "the converter stores each n-gram layer's query and key norms as their product, one tensor for two, which cannot be split back",
    ),
    // (a recent family the engine does not run, whose GGUF form is on the Hub: said by name)
    (
        &["minicpm5_moe"],
        "MiniCPM5's mixture of experts",
        "the engine does not run this family from its release either: no description builder takes its gated attention, its leading dense layer and its \
         experts routed by a sigmoid beside a shared one",
    ),
    // (forms written by converters outside the llama.cpp this reading follows: what their files on the Hub hold, read from their headers)
    (
        &["aliceai"],
        "AliceAI",
        "this converter's form (not the `alice_ai` one, which is read) holds no weights of the depth mix's norms (`attn_res_norm`, `ffn_res_norm`, \
         `output_res_norm`), which the release has, and joins the delta attention's three convolutions into one: it does not hold the release's \
         tensors",
    ),
];

/// Ergo's residual gate folded as llama.cpp's converter folds it (the `ergo` row's merged form), in f32 as the Hub's files hold it: of the gate's
/// parameter `s` and the weight `w` of the norm after the block, b = sigmoid(s), the norm's weight w b and the residual's factor sqrt(1 - b^2). For the
/// tests' and the logits checks' models of that form, made of a release.
pub fn fold_ergo_gate(s: &[f32], w: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let b: Vec<f32> = s.iter().map(|&s| 1.0 / (1.0 + (-s).exp())).collect();
    (w.iter().zip(&b).map(|(w, b)| w * b).collect(), b.iter().map(|b| (1.0 - b * b).sqrt()).collect())
}

/// ERNIE 5.5's heads' mix held whole as llama.cpp's converter holds it (the `ernie5_5` row's merged form): I + V U^T of U and V [heads, rank], computed
/// in f64 and stored in f32, row-major [heads, heads]. For the tests' and the logits checks' models of that form, made of a release.
pub fn whole_head_mix(u: &[f32], v: &[f32], heads: usize, rank: usize) -> Vec<f32> {
    (0..heads * heads)
        .map(|i| {
            let (h, g) = (i / heads, i % heads);
            ((h == g) as u32 as f64 + (0..rank).map(|k| v[h * rank + k] as f64 * u[g * rank + k] as f64).sum::<f64>()) as f32
        })
        .collect()
}

/// The row of the file `g`: its architecture's, the first whose stored name it has where a row asks one; else the refusal (`row`).
pub fn row_for(g: &Gguf) -> Done<&'static Row> {
    let arch = g.str("general.architecture").ok_or_else(|| Refusal::new("the GGUF's metadata has no general.architecture", ""))?;
    let has = |p: &str| g.tensors.iter().any(|t| matches(p, &t.name).is_some());
    match ROWS.iter().find(|r| r.archs.contains(&arch) && r.when.is_none_or(has)) {
        Some(r) => Ok(r),
        // (an architecture no row names and none refuses: read from the shared keys and names alone, `GENERIC`)
        None if !ROWS.iter().any(|r| r.archs.contains(&arch)) && !REFUSED.iter().any(|(a, _, _)| a.contains(&arch)) => Ok(&GENERIC),
        None => row(arch),
    }
}

/// The row of an architecture no row names: no exceptions, the release's model type its name (`config`), its family its name in words. What it reads is
/// the base's (`gguf_base`) aligned to the description of that model type; where that does not align, the refusal names what did not.
pub const GENERIC: Row = Row {
    archs: &[],
    when: None,
    family: "",
    architecture: "",
    model_type: "",
    keys: &[],
    splits: &[],
    tensors: &[],
    refuse: &[],
    ints: &[],
    floats: &[],
    merged: "",
};

/// Whether `row` is `GENERIC` (an architecture no row names).
pub fn is_generic(row: &Row) -> bool {
    row.archs.is_empty()
}

/// The family a row reads, in words: its own, or for `GENERIC` the file's architecture.
pub fn family_of<'a>(row: &'a Row, arch: &'a str) -> &'a str {
    if row.family.is_empty() {
        arch
    } else {
        row.family
    }
}

/// The row of `arch`, or its refusal: a family the engine does not read from GGUF said with the reason, another architecture said as none the engine has.
pub fn row(arch: &str) -> Done<&'static Row> {
    if let Some(r) = ROWS.iter().find(|r| r.archs.contains(&arch)) {
        return Ok(r);
    }
    let fix = "Run the model's Hugging Face checkpoint (safetensors) instead";
    if let Some((_, family, why)) = REFUSED.iter().find(|(a, _, _)| a.contains(&arch)) {
        return Err(Refusal::unsupported(format!("GGUF architecture {arch} ({family}): the engine does not read it from GGUF: {why}"), fix));
    }
    Err(Refusal::unsupported(format!("GGUF architecture {arch}: no family the engine runs has this GGUF form"), fix))
}

/// The stored tensors whose values a row's config is read from (`Get::Rotated`'s tables): what a recorded header keeps of the data.
pub fn values_read(row: &Row) -> Vec<&'static str> {
    crate::gguf_base::keys_with(row.keys)
        .into_iter()
        .filter_map(|(_, get, _)| match get {
            Get::Rotated(t, _) | Get::Fill(t) | Get::ScalingOf(t) => Some(t),
            _ => None,
        })
        .collect()
}

/// A row's config keys with the base's (`gguf_base::keys_with`): what `config` reads.
pub fn keys_of(row: &Row) -> Vec<(String, Get, bool)> {
    crate::gguf_base::keys_with(row.keys)
}

// ---- the config ----------------------------------------------------------------------------------------------------------------------------------

impl Get {
    /// Whether it reads a rope's scaling (`rope.scaling.*`).
    pub fn scales(&self) -> bool {
        matches!(self, Get::Scaling | Get::ScalingMla | Get::ScalingAll | Get::ScalingOne | Get::ScalingOf(_))
    }
}

/// Llama 3's rope scaling's low and high cuts, as every release that has it writes them. (The table fixes them and the original context only up to one
/// factor, which changes no frequency: the context is what is looked for.)
const LLAMA3_CUTS: (f64, f64) = (1.0, 4.0);

/// What Llama 3's rope scaling divides each frequency of a rotary by, at the base `base`: 1 where the wavelength is under the high cut, `factor` over the
/// low one, a blend between them. As the converter computes the table it writes (in f32).
fn llama3_table(base: f64, pairs: usize, factor: f64, old: u64) -> Vec<f32> {
    let ((low, high), old) = (LLAMA3_CUTS, old as f64);
    (0..pairs)
        .map(|i| {
            let wave = 2.0 * std::f64::consts::PI * base.powf(i as f64 / pairs as f64);
            if wave < old / high {
                1.0
            } else if wave > old / low {
                factor as f32
            } else {
                let smooth = (old / wave - low) / (high - low);
                (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
            }
        })
        .collect()
}

/// The factor and the original context of the Llama 3 rope scaling a file's table of divisors was made with, which the file says nowhere else: the factor
/// is the last divisor (the slowest pair's), the context the power of two from 1,024 to 2^20 whose table is the file's (8,192, the releases', first).
/// None where no context makes the table. Two contexts that make one table give one rotary, so whichever is taken is the file's.
fn llama3_of(base: f64, table: &[f32]) -> Option<(f64, u64)> {
    let factor = *table.last()? as f64;
    if !(base > 1.0 && base.is_finite() && (1.0..=1e6).contains(&factor)) || table.len() > 1 << 12 {
        return None;
    }
    // (the converter's f32 arithmetic is a few units off the last place of this)
    let same = |old: u64| llama3_table(base, table.len(), factor, old).iter().zip(table).all(|(a, b)| (a - b).abs() <= 1e-5 * a.abs());
    std::iter::once(8192).chain((10..=20).map(|p| 1u64 << p)).find(|&old| same(old)).map(|old| (factor, old))
}

/// A tensor's values as f32, where they can be had (the file's data; a header alone has none).
pub type Data<'a> = &'a dyn Fn(&Tensor) -> Option<Vec<f32>>;

fn no(arch: &str, k: &str) -> Refusal {
    Refusal::new(format!("the GGUF's metadata has no {arch}.{k}"), "")
}

/// YaRN's `mscale_all_dim` of the f32 `x` DeepSeek's converter writes for it (the release's decimal times 0.1, in f64, stored as f32): of the f32
/// values about x / 0.1 whose shortest decimal times 0.1 is stored as `x` (several are: an f32 of a tenth is coarser), the one of the shortest decimal,
/// the release's; None where none is.
fn mscale_all_dim(x: f64) -> Option<f64> {
    let stored = x as f32;
    let d = (x / 0.1) as f32;
    (-4i32..=4)
        .map(|k| f32::from_bits(d.to_bits().wrapping_add_signed(k)))
        .filter(|m| m.is_finite() && m.is_sign_positive() == d.is_sign_positive())
        .filter(|m| format!("{m}").parse::<f64>().is_ok_and(|dec| ((0.1 * dec) as f32).to_bits() == stored.to_bits()))
        .min_by_key(|m| (format!("{m}").len(), (m.to_bits() as i64 - d.to_bits() as i64).abs()))
        .map(f64::from)
}

/// A number as JSON: an f32's shortest decimal (what llama.cpp wrote from the release's decimal), else the f64's.
fn number(x: f64) -> Done<Value> {
    let n = if (x as f32) as f64 == x { format!("{}", x as f32).parse::<f64>().unwrap_or(x) } else { x };
    serde_json::Number::from_f64(n).map(Value::Number).ok_or_else(|| Refusal::new(format!("a value of {x} in the GGUF's metadata"), ""))
}

/// A list of counts, or one count, as numbers.
fn counts(v: &M) -> Option<Vec<u64>> {
    match v {
        M::Array(a) => a.iter().map(M::as_u64).collect(),
        x => x.as_u64().map(|n| vec![n]),
    }
}

fn bools(v: &M) -> Option<Vec<bool>> {
    v.as_array()?.iter().map(|x| x.as_bool().or_else(|| x.as_u64().map(|n| n != 0))).collect()
}

/// The layer of a stored name `blk.N.<suffix>`.
fn layer_of(name: &str) -> Option<(u64, &str)> {
    let (n, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    (!n.is_empty() && n.bytes().all(|c| c.is_ascii_digit())).then(|| n.parse().ok()).flatten().map(|n| (n, rest))
}

/// The config.json of `g` as its row says it: the release's keys, the inert ones the engine's readers ask (`architectures`, `model_type`, the special
/// tokens), read from the file's metadata, with the values of a tensor that `data` gives where a key needs them.
pub fn config(g: &Gguf, row: &Row, data: Data) -> Done<Value> {
    let arch = g.str("general.architecture").unwrap_or_default();
    let key = |k: &str| g.get(&format!("{arch}.{k}"));
    let u = |k: &str| -> Done<Option<u64>> {
        match key(k) {
            None => Ok(None),
            Some(v) => v.as_u64().map(Some).ok_or_else(|| Refusal::new(format!("{arch}.{k}: not a count"), "")),
        }
    };
    let need = |k: &str| u(k)?.ok_or_else(|| no(arch, k));
    let mut cfg = Map::new();
    // (an architecture with no row: its release's model type is taken to be its name, and its class is not said)
    if !row.architecture.is_empty() {
        cfg.insert("architectures".into(), Value::Array(vec![Value::from(row.architecture)]));
    }
    cfg.insert("model_type".into(), Value::from(if row.model_type.is_empty() { arch } else { row.model_type }));
    cfg.insert("torch_dtype".into(), Value::from("bfloat16"));
    let mut from_base: Vec<String> = Vec::new();
    for (path, get, base) in crate::gguf_base::keys_with(row.keys) {
        let (path, get) = (path.as_str(), &get);
        let layers = cfg.get("num_hidden_layers").or_else(|| cfg.get("text_config")?.get("num_hidden_layers")).and_then(Value::as_u64);
        // (no more layers than the file has tensors: a list is not made as long as a number the file gives)
        let listed = || match layers {
            Some(n) if n <= g.tensors.len() as u64 => Ok(n),
            Some(n) => Err(Refusal::new(format!("{path}: {n} layers, more than the file's tensors"), "")),
            None => Err(Refusal::new(format!("{path}: no layers"), "")),
        };
        let got = || -> Done<Option<Value>> {
            Ok(match *get {
                Get::U(k) => Some(Value::from(need(k)?)),
                Get::Uo(k) => u(k)?.map(Value::from),
                Get::F(k) => Some(number(key(k).and_then(M::as_f64).ok_or_else(|| no(arch, k))?)?),
                Get::Fo(k) => key(k).and_then(M::as_f64).map(number).transpose()?,
                Get::Lit(text) => Some(serde_json::from_str(text).map_err(|e| Refusal::new(format!("{path}: {e}"), ""))?),
                Get::Less(a, b) => {
                    let (x, y) = (need(a)?, u(b)?.unwrap_or(0));
                    Some(Value::from(x.checked_sub(y).ok_or_else(|| Refusal::new(format!("{arch}.{a} {x} is less than {arch}.{b} {y}"), ""))?))
                }
                Get::Div(a, b) => {
                    let (x, y) = (need(a)?, need(b)?);
                    if y == 0 || x % y != 0 {
                        return Err(Refusal::new(format!("{arch}.{a} {x} is not a whole number of {arch}.{b} {y}"), ""));
                    }
                    Some(Value::from(x / y))
                }
                Get::Half(k) => match need(k)? {
                    x if x % 2 == 0 => Some(Value::from(x / 2)),
                    x => return Err(Refusal::new(format!("{arch}.{k} {x} is not twice a whole number"), "")),
                },
                Get::Ratio(a, b) => match (u(a)?, u(b)?) {
                    (Some(x), Some(y)) if y > 0 => Some(number(x as f64 / y as f64)?),
                    _ => None,
                },
                Get::First(k) => key(k).and_then(counts).and_then(|v| v.first().copied()).map(Value::from),
                Get::Varies(k) => key(k).and_then(counts).map(|v| Value::Bool(v.windows(2).any(|w| w[0] != w[1]))),
                Get::Kinds(k, yes, no_) => match key(k).and_then(bools) {
                    None => None,
                    Some(mut v) => {
                        if let Some(n) = layers {
                            if (v.len() as u64) < n {
                                return Err(Refusal::new(format!("{arch}.{k}: {} layers' kinds, for {n} layers", v.len()), ""));
                            }
                            v.truncate(n as usize);
                        }
                        Some(Value::Array(v.into_iter().map(|b| Value::from(if b { yes } else { no_ })).collect()))
                    }
                },
                Get::At(a, b, want) => match (key(a), key(b).and_then(bools)) {
                    (Some(M::Array(list)), Some(pattern)) => pattern.iter().zip(list).find(|(p, _)| **p == want).and_then(|(_, x)| x.as_u64()).map(Value::from),
                    (Some(x), Some(pattern)) if pattern.contains(&want) => x.as_u64().map(Value::from),
                    (Some(x), None) if want => x.as_u64().map(Value::from),
                    _ => None,
                },
                Get::Three(k) => match key(k).and_then(counts) {
                    Some(v) if v.len() >= 3 => Some(Value::Array(v[..3].iter().map(|&x| Value::from(x)).collect())),
                    Some(v) => return Err(Refusal::new(format!("{arch}.{k}: {} sections, where there are three", v.len()), "")),
                    None => None,
                },
                Get::HeadDim => match u("attention.key_length")? {
                    Some(h) => Some(Value::from(h)),
                    None => match (need("embedding_length")?, need("attention.head_count")?) {
                        (_, 0) => return Err(Refusal::new(format!("{arch}.attention.head_count is 0"), "")),
                        (d, h) => Some(Value::from(d / h)),
                    },
                },
                Get::Vocab => {
                    let e = g.tensor("token_embd.weight").ok_or_else(|| Refusal::new("the GGUF has no token_embd.weight", ""))?;
                    Some(Value::from(e.dims.get(1).copied().unwrap_or(1)))
                }
                Get::Tied => Some(Value::Bool(g.tensor("output.weight").is_none())),
                Get::Has(s) => Some(Value::Bool(g.tensors.iter().any(|t| layer_of(&t.name).is_some_and(|(_, r)| r == s)))),
                Get::Lacks(a, b) => {
                    Some(Value::Bool(g.tensors.iter().any(|t| layer_of(&t.name).is_some_and(|(l, r)| r == a && g.tensor(&format!("blk.{l}.{b}")).is_none()))))
                }
                Get::Rotated(t, k) => match g.tensor(t) {
                    None => None,
                    Some(table) => {
                        let head = need(k)?;
                        let values = data(table).ok_or_else(|| {
                            Refusal::new(format!("{t}: its values are not at hand (the rotated share of a head is read from them)"), "Download the GGUF file")
                        })?;
                        let ones = values.iter().take_while(|x| **x == 1.0).count() as u64;
                        if head == 0 || values.len() as u64 * 2 != head || values[ones as usize..].iter().any(|x| *x < 1e29) {
                            return Err(Refusal::new(format!("{t}: not a table of a proportional rope over a head of {head}"), ""));
                        }
                        Some(number(2.0 * ones as f64 / head as f64)?)
                    }
                },
                Get::Bo(k) => key(k).and_then(|v| v.as_bool().or_else(|| v.as_u64().map(|n| n != 0))).map(Value::Bool),
                Get::FirstF(k) => match key(k) {
                    Some(M::Array(a)) => a.first().and_then(M::as_f64).map(number).transpose()?,
                    Some(x) => x.as_f64().map(number).transpose()?,
                    None => None,
                },
                Get::KindsOf(suffix, yes, no_) => {
                    let n = layers.ok_or_else(|| Refusal::new(format!("{path}: no layers"), ""))?;
                    // (no more layers than the file has tensors: a list is not made as long as a number the file gives)
                    if n > g.tensors.len() as u64 {
                        return Err(Refusal::new(format!("{arch}: {n} layers, more than the file's {} tensors", g.tensors.len()), ""));
                    }
                    let with: std::collections::BTreeSet<u64> =
                        g.tensors.iter().filter_map(|t| layer_of(&t.name).filter(|(_, r)| *r == suffix).map(|(l, _)| l)).collect();
                    Some(Value::Array((0..n).map(|l| Value::from(if with.contains(&l) { yes } else { no_ })).collect()))
                }
                Get::Pick(p, a, b) => match key(p).and_then(bools) {
                    None => None,
                    Some(mut pattern) => {
                        if let Some(n) = layers {
                            pattern.truncate(n as usize);
                        }
                        let (x, y) = (u(a)?, u(b)?);
                        let list: Option<Vec<Value>> = pattern.iter().map(|&s| if s { x } else { y }.map(Value::from)).collect();
                        Some(Value::Array(list.ok_or_else(|| Refusal::new(format!("{path}: the GGUF's metadata has no {arch}.{a} or no {arch}.{b}"), ""))?))
                    }
                },
                Get::Windows(p, k) => match key(p).and_then(bools) {
                    None => None,
                    Some(mut pattern) => {
                        if let Some(n) = layers {
                            pattern.truncate(n as usize);
                        }
                        let w = need(k)?;
                        if w == 0 {
                            return Err(Refusal::new(format!("{arch}.{k} is 0"), ""));
                        }
                        let left = |s: bool| if s { Value::from(w - 1) } else { Value::from(-1) };
                        Some(Value::Array(pattern.iter().map(|&s| Value::Array(vec![left(s), Value::from(0)])).collect()))
                    }
                },
                Get::Range(k) => match u(k)? {
                    None => None,
                    Some(n) if n > g.tensors.len() as u64 => return Err(Refusal::new(format!("{arch}.{k}: {n} layers, more than the file's tensors"), "")),
                    Some(n) => Some(Value::Array((0..n).map(Value::from).collect())),
                },
                Get::Where(k, want) => key(k).and_then(bools).map(|b| {
                    let n = layers.map_or(b.len(), |n| (n as usize).min(b.len()));
                    Value::Array(b[..n].iter().enumerate().filter(|(_, x)| **x == want).map(|(i, _)| Value::from(i)).collect())
                }),
                Get::Max(k) => key(k).and_then(counts).and_then(|v| v.into_iter().max()).map(Value::from),
                Get::Mixers(kv, p, none, yes, no_) => match (key(kv).and_then(counts), key(p).and_then(bools)) {
                    (Some(heads), Some(pattern)) => {
                        let n = layers.map_or(pattern.len(), |n| n as usize);
                        if heads.len() < n || pattern.len() < n {
                            return Err(Refusal::new(format!("{arch}.{kv} and {arch}.{p}: fewer than the {n} layers"), ""));
                        }
                        Some(Value::Array(
                            (0..n)
                                .map(|l| {
                                    Value::from(if heads[l] == 0 {
                                        none
                                    } else if pattern[l] {
                                        yes
                                    } else {
                                        no_
                                    })
                                })
                                .collect(),
                        ))
                    }
                    _ => None,
                },
                Get::Fill(t) => match g.tensor(t) {
                    None => return Err(Refusal::new(format!("{path}: the GGUF has no {t}, which holds it"), "")),
                    Some(made) => {
                        let values = data(made)
                            .ok_or_else(|| Refusal::new(format!("{t}: its values are not at hand ({path} is read from them)"), "Download the GGUF file"))?;
                        match values.first() {
                            Some(x) if values.iter().all(|y| y == x) => Some(number(f64::from(*x))?),
                            _ => return Err(Refusal::new(format!("{t}: not one value throughout, where the converter writes {path} so"), "")),
                        }
                    }
                },
                Get::Bases(a, b) => match key(a).and_then(bools) {
                    None => None,
                    Some(mut pattern) => {
                        if let Some(n) = layers {
                            pattern.truncate(n as usize);
                        }
                        let base = number(key(b).and_then(M::as_f64).ok_or_else(|| no(arch, b))?)?;
                        Some(Value::Array(pattern.iter().map(|&turns| if turns { base.clone() } else { Value::from(0) }).collect()))
                    }
                },
                Get::From(k) => {
                    let (n, lead) = (listed()?, u(k)?.unwrap_or(0));
                    Some(Value::Array((0..n).map(|l| Value::from(u64::from(l >= lead))).collect()))
                }
                Get::Ones(k) => key(k).and_then(bools).map(|b| {
                    let n = layers.map_or(b.len(), |n| (n as usize).min(b.len()));
                    Value::Array(b[..n].iter().map(|x| Value::from(u64::from(*x))).collect())
                }),
                Get::Each(text) => {
                    let x: Value = serde_json::from_str(text).map_err(|e| Refusal::new(format!("{path}: {e}"), ""))?;
                    Some(Value::Array(vec![x; listed()? as usize]))
                }
                Get::Named(k, names) => match u(k)? {
                    None => None,
                    Some(n) => Some(Value::from(
                        names.iter().find(|(x, _)| *x == n).ok_or_else(|| Refusal::unsupported(format!("{arch}.{k} {n}: not a value the engine reads"), ""))?.1,
                    )),
                },
                Get::Flag(k) => Some(Value::Bool(key(k).and_then(|v| v.as_bool().or_else(|| v.as_u64().map(|n| n != 0))).unwrap_or(false))),
                Get::Period(k) => match key(k).and_then(counts) {
                    None => None,
                    Some(list) => {
                        let n = listed()? as usize;
                        if list.len() < n {
                            return Err(Refusal::new(format!("{arch}.{k}: {} layers' values, for {n} layers", list.len()), ""));
                        }
                        let with: Vec<bool> = list[..n].iter().map(|&x| x != 0).collect();
                        let first = with.iter().position(|&x| x).ok_or_else(|| Refusal::unsupported(format!("{arch}.{k}: no layer with attention"), ""))?;
                        let g = first + 1;
                        if (0..n).any(|l| with[l] != ((l + 1) % g == 0 || l >= n / g * g)) {
                            return Err(Refusal::unsupported(
                                format!("{arch}.{k}: the layers with attention are not every {g}th, and each past the last {g}"),
                                "",
                            ));
                        }
                        Some(Value::from(g))
                    }
                },
                Get::Letters(a, b, letters) => match (key(a).and_then(counts), key(b).and_then(counts)) {
                    (Some(x), Some(y)) => {
                        let n = listed()? as usize;
                        let c: Vec<char> = letters.chars().collect();
                        if x.len() < n || y.len() < n || c.len() != 3 {
                            return Err(Refusal::new(format!("{arch}.{a} and {arch}.{b}: fewer than the {n} layers"), ""));
                        }
                        Some(Value::from(
                            (0..n)
                                .map(|l| {
                                    if x[l] != 0 {
                                        c[0]
                                    } else if y[l] != 0 {
                                        c[1]
                                    } else {
                                        c[2]
                                    }
                                })
                                .collect::<String>(),
                        ))
                    }
                    _ => None,
                },
                Get::S(k) => match key(k) {
                    None => None,
                    Some(v) => Some(Value::from(v.as_str().ok_or_else(|| Refusal::new(format!("{arch}.{k}: not a text"), ""))?)),
                },
                Get::Labels(k) => match key(k) {
                    None => None,
                    Some(M::Array(a)) => {
                        let label = |x: &M| x.as_str().map(Value::from).ok_or_else(|| Refusal::new(format!("{arch}.{k}: not a list of texts"), ""));
                        Some(Value::Object(a.iter().enumerate().map(|(i, x)| Ok((i.to_string(), label(x)?))).collect::<Done<_>>()?))
                    }
                    Some(_) => return Err(Refusal::new(format!("{arch}.{k}: not a list"), "")),
                },
                Get::Chars(k, names) => match key(k) {
                    None => None,
                    Some(v) => {
                        let s = v.as_str().ok_or_else(|| Refusal::new(format!("{arch}.{k}: not a text"), ""))?;
                        let n = listed()? as usize;
                        // (counted before a list is made of it: no more names than the layers)
                        if s.chars().take(n + 1).count() != n {
                            return Err(Refusal::new(format!("{arch}.{k}: not one character for each of the {n} layers"), ""));
                        }
                        let list: Done<Vec<Value>> = s
                            .chars()
                            .map(|c| {
                                names.iter().find(|(x, _)| *x == c).map(|(_, name)| Value::from(*name)).ok_or_else(|| {
                                    Refusal::unsupported(format!("{arch}.{k}: a layer '{c}', not a kind of layer the engine reads of {}", row.family), "")
                                })
                            })
                            .collect();
                        Some(Value::Array(list?))
                    }
                },
                Get::OneBased(k) => match key(k) {
                    None => None,
                    Some(v) => {
                        let list = counts(v).ok_or_else(|| Refusal::new(format!("{arch}.{k}: not a list of counts"), ""))?;
                        let one = |x: u64| x.checked_add(1).map(Value::from).ok_or_else(|| Refusal::new(format!("{arch}.{k}: a layer of {x}"), ""));
                        Some(Value::Array(list.into_iter().map(one).collect::<Done<_>>()?))
                    }
                },
                Get::TimesLen(a, b) => match (u(a)?, key(b).and_then(M::as_array)) {
                    (Some(x), Some(list)) => {
                        Some(Value::from(x.checked_mul(list.len() as u64).ok_or_else(|| Refusal::new(format!("{arch}.{a} {x} overflows"), ""))?))
                    }
                    _ => None,
                },
                Get::Text(k, values, or) => {
                    let t = g.str(k);
                    let text = values.iter().find(|(v, _)| Some(*v) == t).map_or(or, |(_, j)| *j);
                    Some(serde_json::from_str(text).map_err(|e| Refusal::new(format!("{path}: {e}"), ""))?)
                }
                Get::Ngram { sizes, offsets, mults, table } => Some(ngram_keys(g, arch, &Value::Object(cfg.clone()), [sizes, offsets, mults, table])?),
                Get::Ints(k, pairs) => match key(k) {
                    Some(M::Array(a)) if a.len() as u64 <= listed()? => Some(Value::Array(
                        a.iter()
                            .map(|x| match x {
                                M::I(i) => Ok(*i),
                                M::U(u) => i64::try_from(*u).map_err(|_| Refusal::new(format!("{arch}.{k}: {u} is past a count"), "")),
                                _ => Err(Refusal::new(format!("{arch}.{k}: not a list of counts"), "")),
                            })
                            .map(|i| i.map(|i| Value::from(pairs.iter().find(|p| p.0 == i).map_or(i, |p| p.1))))
                            .collect::<Done<_>>()?,
                    )),
                    Some(_) => return Err(Refusal::new(format!("{arch}.{k}: not a list of counts, one a layer"), "")),
                    None => None,
                },
                Get::Floats(k) => match key(k) {
                    Some(M::Array(a)) => Some(Value::Array(
                        a.iter()
                            .map(|x| x.as_f64().ok_or_else(|| Refusal::new(format!("{arch}.{k}: not a list of numbers"), "")).and_then(number))
                            .collect::<Done<_>>()?,
                    )),
                    Some(_) => return Err(Refusal::new(format!("{arch}.{k}: not a list"), "")),
                    None => None,
                },
                Get::Scaling | Get::ScalingMla | Get::ScalingAll | Get::ScalingOne | Get::ScalingOf(_) => {
                    let ty = key("rope.scaling.type").and_then(M::as_str);
                    let table = if let Get::ScalingOf(t) = *get { g.tensor(t) } else { None };
                    match ty {
                        None | Some("none") => match table {
                            None => None,
                            Some(table) => {
                                let values = data(table).ok_or_else(|| {
                                    let what = format!("{}: its values are not at hand (the rope's scaling is read from them)", table.name);
                                    Refusal::new(what, "Download the GGUF file")
                                })?;
                                let base = key("rope.freq_base").and_then(M::as_f64).ok_or_else(|| no(arch, "rope.freq_base"))?;
                                let (factor, old) = llama3_of(base, &values).ok_or_else(|| {
                                    let what = format!("{}: not a table Llama 3's rope scaling makes at a base of {base}", table.name);
                                    Refusal::unsupported(what, "Run the model's Hugging Face checkpoint (safetensors) instead")
                                })?;
                                let mut m = Map::new();
                                m.insert("rope_type".into(), Value::from("llama3"));
                                m.insert("factor".into(), number(factor)?);
                                m.insert("original_max_position_embeddings".into(), Value::from(old));
                                m.insert("low_freq_factor".into(), number(LLAMA3_CUTS.0)?);
                                m.insert("high_freq_factor".into(), number(LLAMA3_CUTS.1)?);
                                Some(Value::Object(m))
                            }
                        },
                        Some("linear") => {
                            let mut m = Map::new();
                            m.insert("rope_type".into(), Value::from("linear"));
                            m.insert("factor".into(), number(key("rope.scaling.factor").and_then(M::as_f64).ok_or_else(|| no(arch, "rope.scaling.factor"))?)?);
                            Some(Value::Object(m))
                        }
                        Some("yarn") => {
                            let mut m = Map::new();
                            m.insert("rope_type".into(), Value::from("yarn"));
                            m.insert("factor".into(), number(key("rope.scaling.factor").and_then(M::as_f64).ok_or_else(|| no(arch, "rope.scaling.factor"))?)?);
                            m.insert("original_max_position_embeddings".into(), Value::from(need("rope.scaling.original_context_length")?));
                            for (gk, ck) in [
                                ("rope.scaling.yarn_beta_fast", "beta_fast"),
                                ("rope.scaling.yarn_beta_slow", "beta_slow"),
                                ("rope.scaling.yarn_attn_factor", "attention_factor"),
                            ] {
                                if let Some(x) = key(gk).and_then(M::as_f64) {
                                    m.insert(ck.into(), number(x)?);
                                }
                            }
                            if let Some(t) = key("rope.scaling.yarn_truncate").and_then(M::as_bool) {
                                m.insert("truncate".into(), Value::Bool(t));
                            }
                            if key("rope.scaling.yarn_ext_factor").and_then(M::as_f64).is_some_and(|x| x != 1.0) {
                                return Err(Refusal::unsupported("YaRN with an extrapolation factor (rope.scaling.yarn_ext_factor): not supported", ""));
                            }
                            // (DeepSeek's converter writes mscale_all_dim as 0.1 times it, and another as it is: read where the row says whose it is)
                            match (key("rope.scaling.yarn_log_multiplier"), get) {
                                (None, _) => {}
                                (Some(x), Get::ScalingAll) => {
                                    let all = x.as_f64().ok_or_else(|| Refusal::new(format!("{arch}.rope.scaling.yarn_log_multiplier: not a number"), ""))?;
                                    m.insert("mscale".into(), number(1.0)?);
                                    m.insert("mscale_all_dim".into(), number(all)?);
                                }
                                (Some(x), Get::ScalingOne) => {
                                    if x.as_f64() != Some(1.0) {
                                        return Err(Refusal::unsupported(
                                            format!("{arch}.rope.scaling.yarn_log_multiplier: {x:?}, where the converter writes 1 (no magnitude scaled)"),
                                            "Run the model's Hugging Face checkpoint (safetensors) instead",
                                        ));
                                    }
                                    m.entry("attention_factor").or_insert(number(1.0)?);
                                }
                                (Some(x), Get::ScalingMla) => {
                                    let all = x.as_f64().ok_or_else(|| Refusal::new(format!("{arch}.rope.scaling.yarn_log_multiplier: not a number"), ""))?;
                                    let m_all = mscale_all_dim(all).ok_or_else(|| {
                                        Refusal::new(format!("{arch}.rope.scaling.yarn_log_multiplier: {all:e}, not 0.1 times a number of f32 the file could have made it of"), "")
                                    })?;
                                    m.insert("mscale".into(), number(m_all)?);
                                    m.insert("mscale_all_dim".into(), number(m_all)?);
                                }
                                (Some(_), _) => {
                                    return Err(Refusal::unsupported(
                                        "YaRN with mscale_all_dim (rope.scaling.yarn_log_multiplier): not read from GGUF yet",
                                        "Run the model's Hugging Face checkpoint (safetensors) instead",
                                    ))
                                }
                            }
                            Some(Value::Object(m))
                        }
                        Some(t) => return Err(Refusal::unsupported(format!("rope scaling {t}: its parameters are not in the GGUF's metadata"), "")),
                    }
                }
            })
        };
        // (a standard key the base reads where the file gives it, of another type than the key's (a list of one a layer): left, said where nothing aligns)
        let v = match got() {
            Err(_) if base && matches!(get, Get::Uo(_) | Get::Fo(_) | Get::Bo(_) | Get::HeadDim) => None,
            v => v?,
        };
        if let Some(v) = v {
            put(&mut cfg, path, v);
            // (a rope's scaling is never taken out: a family that does not understand it refuses the file, not reads it unscaled)
            if base && !get.scales() {
                from_base.push(path.to_string());
            }
        }
    }
    for (k, gk) in [("bos_token_id", "tokenizer.ggml.bos_token_id"), ("eos_token_id", "tokenizer.ggml.eos_token_id")] {
        if let Some(id) = g.u64(gk) {
            cfg.insert(k.into(), Value::from(id));
        }
    }
    // the base's keys aligned to the family's description: a key it says it does not understand is taken out (each once)
    let mut cfg = Value::Object(cfg);
    held_to_the_file(g, &cfg)?;
    while !from_base.is_empty() {
        let Err(e) = crate::runtime::describe::describe(&cfg) else { break };
        let named = crate::runtime::describe::keys_named(&e.msg);
        let out: Vec<String> = from_base.iter().filter(|p| named.iter().any(|k| p.rsplit('.').next() == Some(k.as_str()))).cloned().collect();
        if out.is_empty() {
            break;
        }
        for p in &out {
            take(&mut cfg, p);
        }
        from_base.retain(|p| !out.contains(p));
    }
    Ok(cfg)
}

/// The counts of the config made of `g` that the description builds a list of (its layers, each layer's experts), held to what the file could hold,
/// before anything is built over them: a layer has a tensor of its own, so no count of layers is more than the file's tensors; every expert of every
/// layer has at least one element of its own, so layers times experts is no more than the elements of the file's tensors of the types it knows (whose
/// bytes together the parser holds to the data). (A header of a few kilobytes that said 4 billion layers made the description build that many layers'
/// names: minutes and gigabytes.)
fn held_to_the_file(g: &Gguf, cfg: &Value) -> Done<()> {
    let tensors = g.tensors.len() as u64;
    let elements = g.tensors.iter().filter(|t| t.bytes.is_some()).fold(0u64, |a, t| a.saturating_add(t.elements()));
    let counts = |word: &str| -> Vec<(String, u64)> {
        let at = |o: Option<&Map<String, Value>>, pre: &str| -> Vec<(String, u64)> {
            o.into_iter().flatten().filter(|(k, _)| k.contains(word)).filter_map(|(k, v)| Some((format!("{pre}{k}"), v.as_u64()?))).collect()
        };
        let mut v = at(cfg.as_object(), "");
        v.extend(at(cfg.get("text_config").and_then(Value::as_object), "text_config."));
        v
    };
    let layers = counts("layers");
    if let Some((k, n)) = layers.iter().find(|(_, n)| *n > tensors) {
        return Err(Refusal::new(format!("{k} {n} (from the GGUF's metadata): more layers than the file's {tensors} tensors"), ""));
    }
    let most = layers.iter().map(|(_, n)| *n).max().unwrap_or(1).max(1);
    if let Some((k, n)) = counts("experts").into_iter().find(|(_, n)| n.saturating_mul(most) > elements) {
        return Err(Refusal::new(
            format!("{k} {n} (from the GGUF's metadata) in each of {most} layers: more experts than the file's tensors' {elements} elements"),
            "",
        ));
    }
    Ok(())
}

/// Takes the key at `path` (keys joined by dots) out of `cfg`.
fn take(cfg: &mut Value, path: &str) {
    let (parent, last) = match path.rsplit_once('.') {
        Some((p, l)) => (p.split('.').try_fold(&mut *cfg, |v, k| v.get_mut(k)), l),
        None => (Some(cfg), path),
    };
    // (the others kept in their order: a map's own removal moves its last key into the place)
    if let Some(Value::Object(m)) = parent {
        *m = std::mem::take(m).into_iter().filter(|(k, _)| k != last).collect();
    }
}

/// `v` at `path` (keys joined by dots) in `cfg`, the objects on the way made; an object merged into one there.
/// Qwen 4's n-gram embedding's two keys the file does not hold (`Get::Ngram`): the base its tables' sizes are the primes past, and the padding of its
/// rows, from the sizes, offsets and multipliers the file holds as lists (`keys`: theirs, then the stored table's name), checked against them.
fn ngram_keys(g: &Gguf, arch: &str, cfg: &Value, keys: [&str; 4]) -> Done<Value> {
    use crate::runtime::reference::ngram;
    let [sizes, offsets, mults, table] = keys;
    let bad =
        |what: String| Refusal::unsupported(format!("the GGUF's n-gram embedding: {what}"), "Run the model's Hugging Face checkpoint (safetensors) instead");
    let list = |k: &str| g.get(&format!("{arch}.{k}")).and_then(counts).ok_or_else(|| no(arch, k));
    let (sizes, offsets, mults) = (list(sizes)?, list(offsets)?, list(mults)?);
    let tc = cfg.get("text_config").unwrap_or(cfg);
    let layers = tc.get("ple_layer_ids").and_then(Value::as_array).map_or(0, Vec::len);
    if layers != 1 {
        return Err(bad(format!("{layers} layers of it, where the converter writes one table")));
    }
    let (order, per, vocab) = (cfg_u(cfg, "ngram_size")? as usize, cfg_u(cfg, "heads_per_ngram")? as usize, cfg_u(cfg, "vocab_size")? as usize);
    let tables = order.checked_sub(1).and_then(|o| o.checked_mul(per)).filter(|&t| t > 0 && t <= 4096 && order <= 64);
    if tables.is_none_or(|t| sizes.len() != t || offsets.len() != t) || mults.len() != order {
        return Err(bad(format!(
            "{} tables, {} offsets and {} multipliers, for n-grams up to {order} of {per} tables each",
            sizes.len(),
            offsets.len(),
            mults.len()
        )));
    }
    // (any base past the prime before the first table's size makes the same tables; the roundest is the release's)
    let first = sizes[0];
    if !(3..=1 << 40).contains(&first) || !ngram::is_prime(first) {
        return Err(bad(format!("a first table of {first} rows, not a prime of the tables' kind")));
    }
    let prev = (2..first).rev().find(|&p| ngram::is_prime(p)).unwrap_or(1);
    let base = (0..=12u32).rev().map(|k| 10u64.pow(k)).find_map(|m| Some((prev + 1).div_ceil(m) * m).filter(|&b| b <= first)).unwrap_or(first);
    let n = crate::runtime::kinds::Ngram {
        order,
        heads: per,
        dim: 0,
        base,
        vocab,
        seed: 1234,
        index: 0,
        eos: 0,
        streams: 0,
        conv: 0,
        dilation: order,
        norm: crate::runtime::kinds::Norm::rms_plus_one(1e-6),
        form: crate::runtime::kinds::NgramForm::Segmented,
        table: crate::runtime::kinds::TableAt::Host,
    };
    let (want_sizes, want_offsets) = ngram::tables(&n);
    if want_sizes != sizes || want_offsets != offsets {
        return Err(bad(format!("tables of {sizes:?} rows at {offsets:?}, not the consecutive primes from {first} and their running sums")));
    }
    if ngram::multipliers(&n).map_err(|e| bad(e.msg))? != mults {
        return Err(bad("hash multipliers that are not those of the class's seed (1234), and the file does not hold the seed it was made with".to_string()));
    }
    // (the rows: the sizes summed, padded to a multiple of the largest power of two that the stored table's rows are a multiple of)
    let rows = g.tensor(table).and_then(|t| t.shape().first().copied()).ok_or_else(|| bad(format!("no {table}")))?;
    let sum: u64 = sizes.iter().sum();
    let pad = 1u64 << rows.trailing_zeros().min(40);
    if rows < sum || rows - sum >= pad {
        return Err(bad(format!("{table} has {rows} rows, where its tables have {sum}: not those rows padded to a power of two")));
    }
    Ok(serde_json::json!({ "ngram_vocab_size_base": base, "make_ngram_vocab_size_divisible_by": pad }))
}

fn put(cfg: &mut Map<String, Value>, path: &str, v: Value) {
    let mut at = cfg;
    let mut parts = path.split('.').peekable();
    while let Some(k) = parts.next() {
        if parts.peek().is_none() {
            match (at.get_mut(k), v) {
                (Some(Value::Object(old)), Value::Object(new)) => old.extend(new),
                (_, v) => {
                    at.insert(k.into(), v);
                }
            }
            return;
        }
        let next = at.entry(k).or_insert_with(|| Value::Object(Map::new()));
        if !next.is_object() {
            *next = Value::Object(Map::new());
        }
        at = next.as_object_mut().expect("an object");
    }
}

// ---- the tensors ---------------------------------------------------------------------------------------------------------------------------------

/// A step from a release's tensor's rows back to its stored tensor's: each maps a row of what it makes to a row of what it is made from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// Rows `from..to` of every run of `rows` (a part of a tensor merged along its second-to-last dimension).
    Part { rows: u64, from: u64, to: u64 },
    /// Expert `e`'s rows, `rows` of them, of experts stacked.
    Expert { rows: u64, e: u64 },
    /// Heads of `dim` rows, each turned back from the converter's rotary order.
    Rope { dim: u64 },
    /// Value heads from row `from`: `k` key heads of `per` value heads of `head` rows each, tiled back to grouped.
    Tile { from: u64, k: u64, per: u64, head: u64 },
    /// An expert's `2·half` rows interleaved from its two halves: row 2i + t of an expert is row t·half + i of its stored rows.
    Interleave { half: u64 },
}

impl Step {
    fn map(&self, i: u64) -> u64 {
        match *self {
            Step::Interleave { half } => {
                let (e, r) = (i / (2 * half), i % (2 * half));
                e * 2 * half + (r % 2) * half + r / 2
            }
            Step::Part { rows, from, to } => (i / (to - from)) * rows + from + i % (to - from),
            Step::Expert { rows, e } => e * rows + i,
            Step::Rope { dim } => {
                let (h, x) = (i / dim, i % dim);
                let (t, j) = (x / (dim / 2), x % (dim / 2));
                h * dim + 2 * j + t
            }
            Step::Tile { from, k, per, head } => {
                if i < from {
                    return i;
                }
                let x = i - from;
                let (d, kr) = (x % head, x / head);
                let (ki, ri) = (kr / per, kr % per);
                from + (ri * k + ki) * head + d
            }
        }
    }
}

/// What a value is: as stored, or a stored value undone (`Op::LessOne`, `Op::LogNeg`, `Op::Log`, `Op::LogInv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Values {
    Stored,
    LessOne,
    LogNeg,
    Log,
    LogInv,
}

/// A stored tensor that is a part of a release's tensor of heads (`Op::Join`, `Op::Block`): its index in the file's table, its rows a head, whether each
/// head of it is stored turned ([cols, rows]), and the release's columns it fills (`cols` of them from `col`; the others of its rows are zeros).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub src: usize,
    pub rows: u64,
    pub turned: bool,
    pub col: u64,
    pub cols: u64,
}

/// One tensor of the release, as the file holds it: rows of a stored tensor (seen as rows of its first dimension's elements, a vector's elements each a
/// row of one), in an order, their columns in an order, their values undone where the converter changed them.
#[derive(Clone, Debug)]
pub struct Out {
    /// The release's name and shape.
    pub name: String,
    pub shape: Vec<u64>,
    /// The stored tensor (an index of the file's table).
    pub src: usize,
    /// Its rows: as many as the release's elements over `cols`.
    pub rows: u64,
    pub cols: u64,
    steps: Vec<Step>,
    /// The columns' order where they are tiled (`Step::Tile` on the columns), or which of the stored ones they are (`Step::Part`, `Op::Columns`).
    col_step: Option<Step>,
    /// The columns of a stored row: more than `cols` where it takes a run of them (`Op::Columns`).
    pub wide: u64,
    pub values: Values,
    /// Where the file stores it as parts of its heads (`Op::Join`): the parts, in order (`src` is the first's); empty for one stored tensor's rows.
    pub join: Vec<Piece>,
    /// Where it is a list of the file's metadata (`Row::ints`): its int64 values, written as they are (`src` names no tensor of it).
    pub ints: Option<Vec<i64>>,
    /// Where it is a run of a list of the file's metadata (`Row::floats`): its values, written as they are (in bf16 where every one is a bf16 value).
    pub floats: Option<Vec<f32>>,
    /// Where the file stores it turned (`Op::Turn`): its row `i` is the stored tensor's column `i` (`rows - 1 - i` where true), read whole; a stack of
    /// `batch` matrices each turned, read a matrix at a time.
    pub turn: Option<bool>,
    /// The matrices it is a stack of, each turned (`turn`): 1 for one matrix.
    pub batch: u64,
    /// Where the file spreads its rows over several tensors (`Op::Spread`): each row's stored tensor (an index of the file's table) and its row there.
    pub gather: Vec<(usize, u64)>,
}

impl Out {
    /// A release's tensor of `rows` rows of `cols` of the stored tensor `src`, read in order (no step yet).
    fn of(name: String, shape: Vec<u64>, src: usize, rows: u64, cols: u64) -> Out {
        Out {
            name,
            shape,
            src,
            rows,
            cols,
            steps: Vec::new(),
            col_step: None,
            wide: cols,
            values: Values::Stored,
            join: Vec::new(),
            ints: None,
            floats: None,
            turn: None,
            batch: 1,
            gather: Vec::new(),
        }
    }

    /// A release's tensor of `rows` rows of `cols` the file stores as the parts `join` of its heads (`Op::Join`, `Op::Block`).
    pub(crate) fn of_parts(name: String, join: Vec<Piece>, rows: u64, cols: u64) -> Out {
        let src = join.first().map_or(0, |p| p.src);
        Out { join, ..Out::of(name, vec![rows, cols], src, rows, cols) }
    }

    /// The stored row of row `i`.
    pub fn row(&self, i: u64) -> u64 {
        self.steps.iter().rev().fold(i, |i, s| s.map(i))
    }

    /// The stored column of column `j`.
    pub fn col(&self, j: u64) -> u64 {
        self.col_step.map_or(j, |s| s.map(j))
    }

    /// Whether its columns are in the stored order.
    pub fn contiguous_cols(&self) -> bool {
        self.col_step.is_none()
    }

    /// Where its rows are the stored tensor's rows `a..a + rows` in order, and its columns as stored: `a` (its bytes are a run of the stored tensor's).
    pub fn contiguous(&self) -> Option<u64> {
        let a = self.row(0);
        (self.join.is_empty() && self.turn.is_none() && self.gather.is_empty() && self.col_step.is_none() && (0..self.rows).all(|i| self.row(i) == a + i))
            .then_some(a)
    }

    /// The stored tensors it is read from (an index of the file's table each): its own, its parts' and its rows'.
    pub fn sources(&self) -> Vec<usize> {
        let mut s: Vec<usize> = std::iter::once(self.src).chain(self.join.iter().map(|p| p.src)).chain(self.gather.iter().map(|g| g.0)).collect();
        s.sort_unstable();
        s.dedup();
        s
    }

    /// Of a tensor joined from parts (`join`): row `i`'s part, and where its values are in the part's values (as stored, row by row): the first value's
    /// index and the step from a value to the next of the row (1, or the part's rows a head where the part is stored turned). The part's values are its
    /// own columns of the row (`Piece::col`, `Piece::cols`).
    pub fn joined(&self, i: u64) -> Option<(usize, u64, u64)> {
        let per: u64 = self.join.iter().map(|p| p.rows).sum();
        if per == 0 || i >= self.rows {
            return None;
        }
        let (h, mut x) = (i / per, i % per);
        for (k, p) in self.join.iter().enumerate() {
            if x < p.rows {
                // (a head of a part is [rows, cols] as stored, or [cols, rows] turned: row x of head h)
                return Some(if p.turned { (k, h * p.rows * p.cols + x, p.rows) } else { (k, (h * p.rows + x) * p.cols, 1) });
            }
            x -= p.rows;
        }
        None
    }
}

/// A part of a stored tensor on its way to a release's: its name as the converter has it, and the rows taken so far.
struct View {
    name: String,
    layer: Option<u64>,
    src: usize,
    /// Its shape, the slowest dimension first.
    shape: Vec<u64>,
    steps: Vec<Step>,
}

/// Whether `name` is `pattern` (`{L}` a layer): the layer.
fn matches(pattern: &str, name: &str) -> Option<Option<u64>> {
    match pattern.split_once("{L}") {
        None => (pattern == name).then_some(None),
        Some((pre, post)) => {
            let n = name.strip_prefix(pre)?.strip_suffix(post)?;
            (!n.is_empty() && n.len() <= 6 && n.bytes().all(|c| c.is_ascii_digit())).then(|| n.parse().ok().map(Some)).flatten()
        }
    }
}

/// A count of the config made of the file: its own, or its text model's (a family whose release nests one).
pub fn cfg_u(cfg: &Value, k: &str) -> Done<u64> {
    cfg.get(k)
        .or_else(|| cfg.get("text_config")?.get(k))
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal::new(format!("the config made of the GGUF has no {k}"), ""))
}

/// A count of the config made of the file at a path of keys (`loop_config.core_start`): its own, or its text model's.
fn cfg_path_u(cfg: &Value, path: &str) -> Done<u64> {
    fn at<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
        path.split('.').try_fold(root, |v, k| v.get(k))
    }
    at(cfg, path)
        .or_else(|| at(cfg.get("text_config")?, path))
        .and_then(Value::as_u64)
        .ok_or_else(|| Refusal::new(format!("the config made of the GGUF has no {path}"), ""))
}

/// Rows as a part's: a product of config keys and numbers, sums of products by `+`.
fn rows_of(cfg: &Value, dim: &[&str], layer: Option<u64>) -> Done<u64> {
    let (mut sum, mut prod) = (0u64, 1u64);
    let too = || Refusal::new(format!("the rows {} overflow", dim.join(" ")), "");
    for t in dim {
        if *t == "+" {
            sum = sum.checked_add(prod).ok_or_else(too)?;
            prod = 1;
            continue;
        }
        let x = match (t.parse::<u64>(), t.strip_prefix('!')) {
            (Ok(n), _) => n,
            (_, Some(list)) => {
                let list_of = cfg.get(list).or_else(|| cfg.get("text_config")?.get(list)).and_then(Value::as_array);
                let at = list_of.zip(layer).and_then(|(a, l)| a.get(usize::try_from(l).ok()?)?.as_u64());
                u64::from(at.ok_or_else(|| Refusal::new(format!("the config's {list} says nothing of layer {layer:?}"), ""))? == 0)
            }
            _ => cfg_u(cfg, t)?,
        };
        prod = prod.checked_mul(x).ok_or_else(too)?;
    }
    sum.checked_add(prod).ok_or_else(too)
}

/// The rows of a view: all but its last dimension's (a vector's elements).
fn view_rows(shape: &[u64]) -> u64 {
    match shape {
        [] => 1,
        [n] => *n,
        s => s[..s.len() - 1].iter().product(),
    }
}

/// A layer's tensors that only its own keys and values are made with.
const KV_OF_ITS_OWN: [&str; 3] = [".attn_k.weight", ".attn_k_norm.weight", ".attn_v.weight"];

/// The release's tensors that the file's tensors are, by `row`'s names, for the config made of the file (`config`); of the draft layers (past the
/// config's `num_hidden_layers`), those the description reads (`read`: a draft head of the model's own), the others left as the description leaves them.
/// A stored tensor the row has no name for, or one that means a form the engine does not run, is refused by name.
pub fn plan(g: &Gguf, row: &Row, cfg: &Value, d: &crate::runtime::describe::Described) -> Done<Vec<Out>> {
    let read: std::collections::BTreeSet<String> = d.names().into_iter().collect();
    let read = &read;
    // (the description's names by layer: what a stored name no row names is aligned to, by the shared names (`gguf_base`), else by its shape)
    let index = crate::gguf_base::Index::of(read.iter());
    // (stored tensors no name aligns, aligned by shape after the rest: each's name, layer, index in the file's table and shape)
    let mut unaligned: Vec<(String, Option<u64>, usize, Vec<u64>)> = Vec::new();
    let layers = cfg_u(cfg, "num_hidden_layers")?;
    // (the draft layers the converter counts after the layers: their tensors are left; a tensor of a layer past those is refused)
    let arch = g.str("general.architecture").unwrap_or_default();
    let draft = g.u64(&format!("{arch}.nextn_predict_layers")).unwrap_or(0);
    // (the layers from here on read the keys and values of an earlier one)
    let own_kv = layers.saturating_sub(g.u64(&format!("{arch}.attention.shared_kv_layers")).unwrap_or(0));
    let names: Vec<(&str, &str, &[Op])> = row.tensors.iter().flat_map(|g| g.iter().copied()).collect();
    // (a name with a condition applies where it holds: `Op::With`)
    let applies = |ops: &[Op], layer: Option<u64>| {
        ops.iter().all(|op| match *op {
            Op::With(suffix) => layer.is_some_and(|l| g.tensor(&format!("blk.{l}.{suffix}")).is_some()),
            _ => true,
        })
    };
    // (the parts of a release's tensor of heads, by its name: each part's place in the row's table, the part, its heads, and whether it fills only its
    // own columns)
    let mut joins: std::collections::BTreeMap<String, (&str, Vec<(usize, Piece, u64, bool)>)> = std::collections::BTreeMap::new();
    // (a release's tensor spread over layers, by its place in the row's table: each layer's stored tensor and its shape)
    let mut spreads: std::collections::BTreeMap<usize, Vec<(u64, usize, Vec<u64>)>> = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for (src, t) in g.tensors.iter().enumerate() {
        if let Some((_, why)) = row.refuse.iter().find(|(p, _)| matches(p, &t.name).is_some()) {
            return Err(Refusal::unsupported(format!("{}: the GGUF holds {why}", t.name), "Run the model's Hugging Face checkpoint (safetensors) instead"));
        }
        let shape = t.shape();
        // (a dimension of 0 holds nothing, and would make rows of no columns to count over)
        if shape.contains(&0) {
            return Err(Refusal::new(format!("{}: {shape:?}, a tensor of no elements", t.name), ""));
        }
        // (a stored tensor that holds rows of release tensors spread over layers: every name of the row that spreads it takes its rows)
        let spread: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, (p, _, ops))| ops.iter().any(|op| matches!(op, Op::Spread { .. })) && matches(p, &t.name).is_some_and(|l| l.is_some()))
            .map(|(at, _)| at)
            .collect();
        if !spread.is_empty() {
            let l = layer_of(&t.name).map(|(l, _)| l).unwrap_or(0);
            for at in spread {
                spreads.entry(at).or_default().push((l, src, shape.clone()));
            }
            continue;
        }
        // (a merged tensor as its parts, else itself)
        let mut views: Vec<View> = Vec::new();
        match row.splits.iter().find_map(|(p, parts)| matches(p, &t.name).map(|l| (l, parts))) {
            Some((layer, parts)) => {
                // (a merged matrix along its rows; a vector of scalars joined end to end along its one dimension)
                let n = shape.len();
                if n == 0 {
                    return Err(Refusal::new(format!("{}: {shape:?}, where a merged matrix or vector is", t.name), ""));
                }
                let axis = n.saturating_sub(2);
                let rows = shape[axis];
                let mut at = 0u64;
                for (i, (name, dim)) in parts.iter().enumerate() {
                    let r = if i + 1 == parts.len() {
                        rows.checked_sub(at)
                    } else {
                        rows_of(cfg, dim, layer).ok().filter(|r| at.checked_add(*r).is_some_and(|e| e < rows))
                    };
                    let r = r.filter(|r| *r > 0);
                    let Some(r) = r else {
                        return Err(Refusal::new(format!("{}: its {rows} rows are not its parts' as the config makes them", t.name), ""));
                    };
                    let mut s = shape.clone();
                    s[axis] = r;
                    let name = layer.map_or(name.to_string(), |l| name.replace("{L}", &l.to_string()));
                    views.push(View { name, layer, src, shape: s, steps: vec![Step::Part { rows, from: at, to: at + r }] });
                    at += r;
                }
            }
            None => views.push(View { name: t.name.clone(), layer: layer_of(&t.name).map(|(l, _)| l), src, shape, steps: Vec::new() }),
        }
        for v in views {
            let in_draft = v.layer.is_some_and(|l| l >= layers);
            if let Some(l) = v.layer.filter(|&l| l >= layers && l - layers >= draft) {
                return Err(Refusal::new(format!("{}: a tensor of layer {l}, where the GGUF has {layers} layers and {draft} draft layers", v.name), ""));
            }
            // (the columns of a stored matrix that several of the release's take: one each)
            let runs = names.iter().filter(|(p, _, ops)| matches(p, &v.name).is_some() && ops.iter().any(|op| matches!(op, Op::Columns { .. })));
            let runs: Vec<(&str, &[Op])> = runs.map(|(_, hf, ops)| (*hf, *ops)).collect();
            if !runs.is_empty() {
                for (hf, ops) in runs {
                    let Some(&Op::Columns { at, of }) = ops.iter().find(|op| matches!(op, Op::Columns { .. })) else { continue };
                    if in_draft && !read.contains(hf) {
                        continue;
                    }
                    let &[rows, wide] = &v.shape[..] else {
                        return Err(Refusal::new(format!("{}: {:?}, where matrices side by side are one of two dimensions", v.name, v.shape), ""));
                    };
                    if ops.len() != 1 || at >= of || wide % of != 0 || !v.steps.is_empty() {
                        return Err(Refusal::new(format!("{}: its {wide} columns are not {of} matrices side by side", v.name), ""));
                    }
                    let cols = wide / of;
                    let part = Step::Part { rows: wide, from: at * cols, to: (at + 1) * cols };
                    out.push(Out { col_step: Some(part), wide, ..Out::of(hf.to_string(), vec![rows, cols], v.src, rows, cols) });
                }
                continue;
            }
            let found = names
                .iter()
                .enumerate()
                .find_map(|(at, (p, hf, ops))| matches(p, &v.name).filter(|_| applies(ops, v.layer)).map(|_| (at, hf.to_string(), *ops)))
                .or_else(|| {
                    // (a name the row does not have: the shared names', the one the description has at the layer)
                    let rest = match v.layer {
                        Some(l) => v.name.strip_prefix(&format!("blk.{l}."))?,
                        None => v.name.as_str(),
                    };
                    // (of a draft layer that the release keeps apart from the model's: the name a layer of the model has it by, the last one that has)
                    let of_a_layer = || {
                        (0..layers).rev().filter(|_| in_draft).find_map(|l| {
                            let (hf, ops) = index.align(Some(l), rest)?;
                            Some((hf.replacen(&format!("layers.{l}."), "layers.{L}.", 1), ops))
                        })
                    };
                    index.align(v.layer, rest).or_else(of_a_layer).map(|(hf, ops)| (usize::MAX, hf, ops))
                });
            // (the keys and values of a layer that reads another's cache: a release may hold them still, and nothing computes with them)
            if v.layer.is_some_and(|l| l >= own_kv && l < layers) && KV_OF_ITS_OWN.iter().any(|n| v.name.ends_with(n)) {
                continue;
            }
            let Some((at, hf, ops)) = found else {
                if !in_draft {
                    unaligned.push((v.name.clone(), v.layer, v.src, v.shape.clone()));
                }
                continue;
            };
            let hf = hf.as_str();
            if hf.is_empty() {
                continue;
            }
            // (`{P}`: the layer before, a release's tensor that the converter moves to the layer after its own)
            let name = match v.layer {
                Some(0) if hf.contains("{P}") => {
                    return Err(Refusal::new(format!("{}: a tensor of layer 0, which the release holds for the layer before", v.name), ""))
                }
                Some(l) if hf.contains("{P}") => hf.replace("{L}", &l.to_string()).replace("{P}", &(l - 1).to_string()),
                Some(l) => hf.replace("{L}", &l.to_string()),
                None => hf.to_string(),
            };
            // (a draft layer after the model's that the release keeps under `mtp.`, by the names of a layer of the model)
            let name = match v.layer.filter(|_| in_draft && !read.contains(&name.replace("{E}", "0"))) {
                Some(l) => match name.split_once(&format!("layers.{l}.")) {
                    Some((_, rest)) => format!("mtp.layers.{}.{rest}", l - layers),
                    None => name,
                },
                None => name,
            };
            // (a draft layer's tensor that the description does not read is left)
            if in_draft && !read.contains(&name.replace("{E}", "0")) {
                continue;
            }
            let cols = if v.shape.len() >= 2 { *v.shape.last().unwrap_or(&1) } else { 1 };
            let mut values = Values::Stored;
            let mut col_step = None;
            let mut steps = v.steps;
            let mut experts: Option<u64> = None;
            let mut shards: Option<(u64, u64)> = None;
            let mut conv = false;
            let mut turn: Option<bool> = None;
            for op in ops {
                let rows = view_rows(&v.shape);
                match *op {
                    Op::Shards { parts, layer } => {
                        let n = cfg_u(cfg, parts)?;
                        let at: Vec<u64> = cfg
                            .get(layer)
                            .or_else(|| cfg.get("text_config")?.get(layer))
                            .and_then(Value::as_array)
                            .map(|a| a.iter().filter_map(Value::as_u64).collect())
                            .unwrap_or_default();
                        let (&[l], 2) = (&at[..], v.shape.len()) else {
                            return Err(Refusal::new(format!("{}: {:?}, the table of one layer, where the config's {layer} is {at:?}", v.name, v.shape), ""));
                        };
                        if n == 0 || n > 1 << 16 || rows % n != 0 || l == 0 {
                            return Err(Refusal::new(format!("{}: its {rows} rows are not {n} shards of the layer {l} (one-based)", v.name), ""));
                        }
                        shards = Some((n, l - 1));
                    }
                    Op::LessOne => values = Values::LessOne,
                    Op::LogNeg => values = Values::LogNeg,
                    Op::Log => values = Values::Log,
                    Op::LogInv => values = Values::LogInv,
                    Op::With(_) | Op::Spread { .. } | Op::Columns { .. } => {}
                    Op::Conv => conv = true,
                    Op::Turn { flip } => {
                        // (a matrix, or matrices stacked (an expert a matrix): each turned)
                        if !matches!(v.shape.len(), 2 | 3) || !steps.is_empty() || (v.shape.len() == 3 && flip) {
                            return Err(Refusal::new(
                                format!("{}: {:?}, where a matrix stored turned is [columns, rows] (or a stack of them, not flipped)", v.name, v.shape),
                                "",
                            ));
                        }
                        turn = Some(flip);
                    }
                    Op::Interleave(key) => {
                        let half = cfg_u(cfg, key)?;
                        let (&[_, r, _], true) = (&v.shape[..], half > 0) else {
                            return Err(Refusal::new(format!("{}: {:?}, where experts stacked are three-dimensional", v.name, v.shape), ""));
                        };
                        if r != 2 * half {
                            return Err(Refusal::new(format!("{}: {:?}, an expert's rows not twice {key} {half}", v.name, v.shape), ""));
                        }
                        steps.push(Step::Interleave { half });
                    }
                    Op::Join { rows: key, .. } | Op::Block { rows: key, .. } => {
                        // (a part of a split is not joined: the join reads its stored tensor whole)
                        let (turned, place) = match *op {
                            Op::Join { turned, .. } => (turned, None),
                            Op::Block { at: col, .. } => (false, Some(if col.is_empty() { 0 } else { rows_of(cfg, col, v.layer)? })),
                            _ => (false, None),
                        };
                        let want = rows_of(cfg, key, v.layer)?;
                        // (a part that fills its own columns is stored [heads · rows, columns], its heads the rows over the config's)
                        let (h, a, b) = match v.shape[..] {
                            [h, a, b] if steps.is_empty() => (h, a, b),
                            [n, b] if steps.is_empty() && place.is_some() && want > 0 && n % want == 0 => (n / want, want, b),
                            [a, b] if steps.is_empty() && !turned && place.is_none() => (1, a, b),
                            _ => {
                                return Err(Refusal::new(format!("{}: {:?}, where a part of a tensor of heads is [heads, rows, columns]", v.name, v.shape), ""))
                            }
                        };
                        let (r, c) = if turned { (b, a) } else { (a, b) };
                        if r != want {
                            return Err(Refusal::new(format!("{}: {:?}, a head's rows not {} {want}", v.name, v.shape, key.join(" ")), ""));
                        }
                        let e = joins.entry(name.clone()).or_insert((names[at].1, Vec::new()));
                        e.1.push((at, Piece { src: v.src, rows: r, turned, col: place.unwrap_or(0), cols: c }, h, place.is_some()));
                    }
                    Op::Experts => {
                        experts = Some(
                            *v.shape
                                .first()
                                .filter(|_| v.shape.len() == 3)
                                .ok_or_else(|| Refusal::new(format!("{}: {:?}, where experts stacked are three-dimensional", v.name, v.shape), ""))?,
                        )
                    }
                    Op::Rope(k) => {
                        let heads = cfg_u(cfg, k)?;
                        if heads == 0 || rows % heads != 0 || (rows / heads) % 2 != 0 {
                            return Err(Refusal::new(format!("{}: {rows} rows are not {heads} heads of an even width", v.name), ""));
                        }
                        steps.push(Step::Rope { dim: rows / heads });
                    }
                    Op::VHeads { qk, head, cols: on_cols } => {
                        let (k, nv) = (cfg_u(cfg, "linear_num_key_heads")?, cfg_u(cfg, "linear_num_value_heads")?);
                        let hd = if head { cfg_u(cfg, "linear_value_head_dim")? } else { 1 };
                        let from =
                            if qk { 2u64.checked_mul(k).and_then(|x| x.checked_mul(cfg_u(cfg, "linear_key_head_dim").ok()?)).unwrap_or(u64::MAX) } else { 0 };
                        let n = if on_cols { cols } else { rows };
                        if k == 0 || hd == 0 || nv < k || nv % k != 0 || nv.checked_mul(hd).and_then(|x| x.checked_add(from)) != Some(n) {
                            return Err(Refusal::new(format!("{}: {n} rows or columns are not {nv} value heads of {hd} over {k} key heads", v.name), ""));
                        }
                        let s = Step::Tile { from, k, per: nv / k, head: hd };
                        if on_cols {
                            col_step = Some(s);
                        } else {
                            steps.push(s);
                        }
                    }
                }
            }
            if ops.iter().any(|op| matches!(op, Op::Join { .. } | Op::Block { .. })) {
                continue;
            }
            if let Some((n, l)) = shards {
                let per = view_rows(&v.shape) / n;
                for x in 0..n {
                    let mut s = steps.clone();
                    s.push(Step::Expert { rows: per, e: x });
                    let name = name.replace("{L}", &l.to_string()).replace("{S}", &x.to_string());
                    out.push(Out { steps: s, col_step, values, ..Out::of(name, vec![per, cols], v.src, per, cols) });
                }
                continue;
            }
            if let Some(flip) = turn {
                // (the release's [R, C], its rows the stored columns; a stack's [E, R, C], each matrix's rows its stored columns)
                if let [e, c, r] = v.shape[..] {
                    out.push(Out { values, turn: Some(false), batch: e, ..Out::of(name, vec![e, r, c], v.src, e * r, c) });
                    continue;
                }
                let (r, c) = (v.shape[1], v.shape[0]);
                out.push(Out { values, turn: Some(flip), ..Out::of(name, vec![r, c], v.src, r, c) });
                continue;
            }
            match experts {
                None => {
                    let rows = view_rows(&v.shape);
                    let shape = if conv { vec![rows, 1, cols] } else { v.shape.clone() };
                    out.push(Out { steps, col_step, values, ..Out::of(name, shape, v.src, rows, cols) });
                }
                Some(e) => {
                    if !name.contains("{E}") {
                        return Err(Refusal::new(format!("{}: experts stacked, where the release names one tensor", v.name), ""));
                    }
                    let shape = v.shape[1..].to_vec();
                    let rows = view_rows(&shape);
                    for x in 0..e {
                        let mut s = steps.clone();
                        s.push(Step::Expert { rows, e: x });
                        let name = name.replace("{E}", &x.to_string());
                        out.push(Out { steps: s, col_step, values, ..Out::of(name, shape.clone(), v.src, rows, cols) });
                    }
                }
            }
        }
    }
    // the release's tensors of heads the file stores in parts: every part there, of the same heads, in the row's order; its columns as many as the parts
    // reach, every one of them a part's that fills every column (`Op::Join`'s)
    for (name, (hf, mut parts)) in joins {
        let want = names.iter().filter(|(_, x, ops)| *x == hf && ops.iter().any(|op| matches!(op, Op::Join { .. } | Op::Block { .. }))).count();
        parts.sort_by_key(|p| p.0);
        let heads = parts[0].2;
        if parts.len() != want || parts.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(Refusal::new(format!("{name}: {} of its {want} parts in the GGUF", parts.len()), ""));
        }
        let reach: Option<Vec<u64>> = parts.iter().map(|p| p.1.col.checked_add(p.1.cols)).collect();
        let cols = reach.and_then(|r| r.into_iter().max()).ok_or_else(|| Refusal::new(format!("{name}: its columns overflow"), ""))?;
        if let Some(p) = parts.iter().find(|p| p.2 != heads || (!p.3 && p.1.cols != cols)) {
            let t = &g.tensors[p.1.src].name;
            return Err(Refusal::new(format!("{t}: {} heads of {} columns, where the other parts of {name} have {heads} of {cols}", p.2, p.1.cols), ""));
        }
        let per = parts.iter().try_fold(0u64, |a, p| a.checked_add(p.1.rows));
        let rows = per.and_then(|p| p.checked_mul(heads)).ok_or_else(|| Refusal::new(format!("{name}: its rows overflow"), ""))?;
        out.push(Out::of_parts(name, parts.iter().map(|p| p.1).collect(), rows, cols));
    }
    // the release's tensors the file spreads over layers: the stored tensors of the layers from the config's first one on, one after another, each of
    // the same columns and holding the rows the row names
    for (at, mut stored) in spreads {
        let (_, hf, ops) = names[at];
        let Some(&Op::Spread { from, rows }) = ops.iter().find(|op| matches!(op, Op::Spread { .. })) else { continue };
        let first = cfg_path_u(cfg, from)?;
        stored.sort_by_key(|s| s.0);
        let cols = stored[0].2.last().copied().unwrap_or(1);
        for (i, (l, src, shape)) in stored.iter().enumerate() {
            let t = &g.tensors[*src].name;
            if *l != first + i as u64 {
                return Err(Refusal::new(
                    format!("{t}: layer {l}, where {hf}'s rows are spread over the layers from {from} {first} on, one after another"),
                    "",
                ));
            }
            if shape.len() != 2 || shape[1] != cols || rows.iter().any(|r| *r >= shape[0]) {
                return Err(Refusal::new(format!("{t}: {shape:?}, where {hf}'s rows {rows:?} of {cols} columns are"), ""));
            }
        }
        let gather: Vec<(usize, u64)> = stored.iter().flat_map(|(_, src, _)| rows.iter().map(move |r| (*src, *r))).collect();
        let n = gather.len() as u64;
        out.push(Out { gather, ..Out::of(hf.to_string(), vec![n, cols], stored[0].1, n, cols) });
    }
    // the release's int64 tensors the file holds as lists of its metadata, each in its one layer of the config's list
    for (key, hf, layer) in row.ints {
        let list = g.get(&format!("{arch}.{key}")).ok_or_else(|| no(arch, key))?;
        let ints: Vec<i64> = list
            .as_array()
            .filter(|a| a.len() <= 1 << 16)
            .and_then(|a| a.iter().map(|x| x.as_u64().and_then(|u| i64::try_from(u).ok()).or(if let M::I(i) = x { Some(*i) } else { None })).collect())
            .ok_or_else(|| Refusal::new(format!("{arch}.{key}: not a list of int64 values"), ""))?;
        let at: Vec<u64> = cfg
            .get(layer)
            .or_else(|| cfg.get("text_config")?.get(layer))
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
            .unwrap_or_default();
        let &[l] = &at[..] else {
            return Err(Refusal::new(format!("{arch}.{key}: one layer's, where the config's {layer} is {at:?}"), ""));
        };
        if l == 0 {
            return Err(Refusal::new(format!("{arch}.{key}: the layer 0 of a one-based list ({layer})"), ""));
        }
        let n = ints.len() as u64;
        out.push(Out { ints: Some(ints), ..Out::of(hf.replace("{L}", &(l - 1).to_string()), vec![n], 0, n, 1) });
    }
    // the release's float tensors the file holds as runs of a list of its metadata
    for &(key, hf, from, len) in row.floats {
        let own = format!("{arch}.{key}");
        let list = g.get(&own).or_else(|| g.get(key)).ok_or_else(|| no(arch, key))?;
        let vals: Vec<f32> = list
            .as_array()
            .filter(|a| a.len() <= 1 << 16)
            .and_then(|a| a.iter().map(|x| x.as_f64().map(|f| f as f32)).collect())
            .ok_or_else(|| Refusal::new(format!("{key}: not a list of numbers"), ""))?;
        // (a run a layer: as many as the layers, no more)
        let runs = if hf.contains("{L}") { cfg_u(cfg, "num_hidden_layers")? } else { 1 };
        if hf.contains("{L}") && len as u64 * runs + from as u64 != vals.len() as u64 {
            return Err(Refusal::new(format!("{key}: {} values, where each of the {runs} layers has {len}", vals.len()), ""));
        }
        for l in 0..runs as usize {
            let (name, at) = (hf.replace("{L}", &l.to_string()), from + l * len);
            let run = at.checked_add(len).and_then(|end| vals.get(at..end)).filter(|r| !r.is_empty());
            let Some(run) = run else {
                return Err(Refusal::new(format!("{key}: {} values, where {name} is its {len} from the {at}th", vals.len()), ""));
            };
            // (one number as the release holds it: a tensor of one value, or a scalar)
            let shape = d.shapes.get(&name).map(|s| s.iter().map(|&x| x as u64).collect::<Vec<u64>>()).filter(|s| s.iter().product::<u64>() == len as u64);
            out.push(Out { floats: Some(run.to_vec()), ..Out::of(name, shape.unwrap_or(vec![len as u64]), 0, len as u64, 1) });
        }
    }
    // the stored tensors no name aligned: each to the one tensor of the description at its layer (of no layer: of none) that nothing gave and that has its
    // shape, where there is one
    let mut given: std::collections::BTreeSet<String> = out.iter().map(|o| o.name.clone()).collect();
    let mut left = Vec::new();
    for (name, layer, src, shape) in unaligned {
        let at_layer = |n: &&String| match (layer, crate::gguf_base::layered(n)) {
            (Some(l), Some((p, m, _))) => m == l && p == index.main,
            (None, None) => true,
            _ => false,
        };
        let fits: Vec<&String> = read
            .iter()
            .filter(at_layer)
            .filter(|n| !given.contains(*n) && d.shapes.get(*n).is_some_and(|s| s.iter().map(|&x| x as u64).eq(shape.iter().copied())))
            .collect();
        match fits[..] {
            [n] => {
                let cols = if shape.len() >= 2 { *shape.last().unwrap_or(&1) } else { 1 };
                let rows = view_rows(&shape);
                given.insert(n.clone());
                out.push(Out::of(n.clone(), shape, src, rows, cols));
            }
            _ => left.push(name),
        }
    }
    if let Some(first) = left.first() {
        let arch = g.str("general.architecture").unwrap_or_default();
        let family = family_of(row, arch);
        let mut what = format!("{first}: a tensor of the GGUF that the engine's reading of {family} has no name for");
        if left.len() > 1 {
            what += &format!(", nor for {} ({} in all)", left[1..].join(", "), left.len());
        }
        let missing: Vec<&String> = read.iter().filter(|n| !given.contains(*n)).collect();
        if !missing.is_empty() {
            let shown: Vec<&str> = missing.iter().take(12).map(|n| n.as_str()).collect();
            what += &format!(
                "; the description's tensors no stored tensor gave: {}{}",
                shown.join(", "),
                if missing.len() > 12 { format!(" ({} in all)", missing.len()) } else { String::new() }
            );
        }
        let keys = unread_keys(g, row);
        if !keys.is_empty() {
            what += &format!("; the metadata keys nothing reads: {}", keys.join(", "));
        }
        return Err(Refusal::unsupported(what, "Run the model's Hugging Face checkpoint (safetensors) instead"));
    }
    Ok(out)
}

/// The file's metadata keys of its architecture (`{arch}.KEY`) that no config key of `row` or of the base reads: what an architecture the reading does not
/// align leaves.
pub fn unread_keys(g: &Gguf, row: &Row) -> Vec<String> {
    let arch = g.str("general.architecture").unwrap_or_default();
    let keys = keys_of(row);
    let read: std::collections::BTreeSet<&str> = keys.iter().flat_map(|(_, get, _)| crate::gguf_base::reads(get)).collect();
    let scaled = read.contains("#scaling");
    g.meta
        .iter()
        .filter_map(|(k, _)| k.strip_prefix(&format!("{arch}.")))
        .filter(|k| !read.contains(k) && !(scaled && k.starts_with("rope.scaling.")))
        .map(str::to_string)
        .collect()
}

/// The release's tensors of a GGUF held to its description: the same names (every tensor the description reads, nothing more), and each at the shape the
/// description gives it where it gives one (a convolution the converter squeezed, [C, K], is the release's [C, 1, K]).
pub fn hold(outs: &mut [Out], d: &crate::runtime::describe::Described) -> Done<()> {
    let have: std::collections::BTreeSet<String> = outs.iter().map(|o| o.name.clone()).collect();
    if have.len() != outs.len() {
        return Err(Refusal::new("the GGUF holds a tensor of the release twice", ""));
    }
    d.check(&have, true).map_err(|e| Refusal::unsupported(format!("the GGUF against its description: {}", e.msg), ""))?;
    for o in outs.iter_mut() {
        if let Some(s) = d.shapes.get(&o.name) {
            let s: Vec<u64> = s.iter().map(|&x| x as u64).collect();
            if s.iter().product::<u64>() != o.shape.iter().product::<u64>() {
                return Err(Refusal::new(format!("{}: {:?} in the GGUF, where the description has {s:?}", o.name, o.shape), ""));
            }
            o.shape = s;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{BF16, F32};
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};

    // ---- a GGUF file, written as llama.cpp's converter writes one ------------------------------------------------------------------------------------

    /// A metadata value of the file.
    #[derive(Clone, Debug)]
    enum Meta {
        U32(u32),
        F32(f32),
        Bool(bool),
        Str(String),
        F32s(Vec<f32>),
        Bools(Vec<bool>),
        Ints(Vec<i32>),
        U64s(Vec<u64>),
        Strs(Vec<String>),
    }

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// A GGUF file of `meta` and `tensors` (name, shape slowest first, type, values), each tensor's bytes of its type.
    fn gguf_bytes(meta: &[(String, Meta)], tensors: &[(String, Vec<u64>, u32, Vec<f32>)]) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend((meta.len() as u64).to_le_bytes());
        for (k, v) in meta {
            string(&mut b, k);
            match v {
                Meta::U32(x) => b.extend(4u32.to_le_bytes().into_iter().chain(x.to_le_bytes())),
                Meta::F32(x) => b.extend(6u32.to_le_bytes().into_iter().chain(x.to_le_bytes())),
                Meta::Bool(x) => b.extend(7u32.to_le_bytes().into_iter().chain([*x as u8])),
                Meta::Str(s) => {
                    b.extend(8u32.to_le_bytes());
                    string(&mut b, s);
                }
                Meta::F32s(v) => {
                    b.extend(9u32.to_le_bytes().into_iter().chain(6u32.to_le_bytes()).chain((v.len() as u64).to_le_bytes()));
                    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
                Meta::Bools(v) => {
                    b.extend(9u32.to_le_bytes().into_iter().chain(7u32.to_le_bytes()).chain((v.len() as u64).to_le_bytes()));
                    b.extend(v.iter().map(|x| *x as u8));
                }
                Meta::Ints(v) => {
                    b.extend(9u32.to_le_bytes().into_iter().chain(5u32.to_le_bytes()).chain((v.len() as u64).to_le_bytes()));
                    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
                Meta::U64s(v) => {
                    b.extend(9u32.to_le_bytes().into_iter().chain(10u32.to_le_bytes()).chain((v.len() as u64).to_le_bytes()));
                    b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
                }
                Meta::Strs(v) => {
                    b.extend(9u32.to_le_bytes().into_iter().chain(8u32.to_le_bytes()).chain((v.len() as u64).to_le_bytes()));
                    for s in v {
                        string(&mut b, s);
                    }
                }
            }
        }
        let mut data: Vec<u8> = Vec::new();
        for (name, shape, ty, v) in tensors {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            string(&mut b, name);
            b.extend((shape.len() as u32).to_le_bytes());
            for d in shape.iter().rev() {
                b.extend(d.to_le_bytes());
            }
            b.extend(ty.to_le_bytes());
            b.extend((data.len() as u64).to_le_bytes());
            match *ty {
                F32 => data.extend(v.iter().flat_map(|x| x.to_le_bytes())),
                // (blocks of a half-float scale, here 1/256, and 32 signed bytes)
                crate::gguf_quant::Q8_0 => {
                    assert!(v.len() % 32 == 0, "{name}: {} values are not blocks of 32", v.len());
                    for block in v.chunks(32) {
                        data.extend(0x1c00u16.to_le_bytes());
                        data.extend(block.iter().map(|x| q8(*x) as u8));
                    }
                }
                _ => data.extend(v.iter().flat_map(|x| bf16(*x).to_le_bytes())),
            }
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend(data);
        b
    }

    /// A value as a Q8_0 block of scale 1/256 holds it.
    fn q8(x: f32) -> i8 {
        (x * 256.0).round().clamp(-128.0, 127.0) as i8
    }

    /// An f32 rounded to bf16, to nearest, ties to even (the converter's rounding).
    fn bf16(x: f32) -> u16 {
        let b = x.to_bits();
        ((b.wrapping_add(0x7fff + ((b >> 16) & 1))) >> 16) as u16
    }

    // ---- the converter's changes, written from its source's description of them (not from `Step`) -----------------------------------------------

    /// The rows of a [rows, cols] tensor as the converter turns a query or key for its rotary: viewed [heads, 2, D/2, cols], its two middle axes swapped.
    fn rope_forward(v: &[f32], rows: usize, cols: usize, heads: usize) -> Vec<f32> {
        let d = rows / heads;
        let mut out = vec![0.0; v.len()];
        for h in 0..heads {
            for t in 0..2 {
                for i in 0..d / 2 {
                    // (in: [h][t][i]; out: [h][i][t])
                    let (src, dst) = (h * d + t * (d / 2) + i, h * d + i * 2 + t);
                    out[dst * cols..(dst + 1) * cols].copy_from_slice(&v[src * cols..(src + 1) * cols]);
                }
            }
        }
        out
    }

    /// The value heads as the converter tiles them: rows from `from` viewed [k, per, head, cols], the first two axes swapped (`cols`: the same on the columns).
    fn tile_forward(v: &[f32], rows: usize, cols: usize, from: usize, k: usize, per: usize, head: usize, on_cols: bool) -> Vec<f32> {
        let map = |x: usize| -> usize {
            if x < from {
                return x;
            }
            let (ki, rest) = ((x - from) / (per * head), (x - from) % (per * head));
            let (ri, di) = (rest / head, rest % head);
            from + (ri * k + ki) * head + di
        };
        let mut out = vec![0.0; v.len()];
        for r in 0..rows {
            for c in 0..cols {
                let (dr, dc) = if on_cols { (r, map(c)) } else { (map(r), c) };
                out[dr * cols + dc] = v[r * cols + c];
            }
        }
        out
    }

    /// A release's tensor: its shape, whether the release keeps it in f32, its values.
    #[derive(Clone, Debug)]
    struct T {
        shape: Vec<u64>,
        wide: bool,
        v: Vec<f32>,
        /// An int64 tensor's values (`v` empty).
        ints: Option<Vec<i64>>,
    }

    /// The value at `path`; the older keys of a rope (`rope_theta`, `rope_scaling`) where the config has them in `rope_parameters`, as the converter reads
    /// them.
    fn at<'a>(cfg: &'a Value, path: &str) -> Option<&'a Value> {
        let get = |p: &str| p.split('.').try_fold(cfg, |v, k| v.get(k)).filter(|v| !v.is_null());
        get(path).or_else(|| match path {
            "rope_theta" => get("rope_parameters.rope_theta"),
            "rope_scaling" => get("rope_parameters"),
            _ => None,
        })
    }

    fn cu(cfg: &Value, k: &str) -> usize {
        cfg_u(cfg, k).unwrap_or_else(|_| panic!("no {k}")) as usize
    }

    /// The type the converter stores a tensor in at `--outtype bf16`: f32 for a vector, a norm, a name not ending in `.weight`, a router, a convolution, an
    /// indexer's and the hyper-connections' (which some converters keep exact).
    fn stored_type(name: &str, shape: &[u64]) -> u32 {
        let wide = shape.len() <= 1
            || name.ends_with("_norm.weight")
            || !name.ends_with(".weight")
            || name.contains("ffn_gate_inp")
            || name.contains("ssm_conv1d")
            || name.contains(".indexer.")
            || name.contains("hc_")
            || name.contains(".attn_vha")
            // (Inkling 2's: the converter keeps its convolutions, clips, depth mix's and loop's tensors in f32)
            || name.ends_with("_conv.weight")
            || name.ends_with("_clip.weight")
            || name.ends_with("_res_query.weight")
            || name.ends_with("attn_rel_bias.weight")
            || name.contains(".loop_");
        if wide {
            F32
        } else {
            BF16
        }
    }

    /// Of a stored name's changes: the part of a release's tensor of heads it is (`Op::Join`, `Op::Block`), its rows a head, whether turned, and where a
    /// part fills its own columns, the first of them.
    fn part_of(ops: &[Op]) -> Option<(&'static [&'static str], bool, Option<&'static [&'static str]>)> {
        ops.iter().find_map(|op| match *op {
            Op::Join { rows, turned } => Some((rows, turned, None)),
            Op::Block { rows, at } => Some((rows, false, Some(at))),
            _ => None,
        })
    }

    /// The columns a part of a release's tensor of heads fills, of `width`: every one for a `Join` part; for a `Block` part, from its first to the first
    /// of the next part's that starts after it (`parts`: every part's name, rows and first column), else to the end.
    fn block_cols(cfg: &Value, parts: &[(&str, &[&str], Option<&[&str]>)], place: Option<&[&str]>, width: usize) -> (usize, usize) {
        let col = |a: &[&str]| if a.is_empty() { 0 } else { rows_of(cfg, a, None).unwrap() as usize };
        match place {
            None => (0, width),
            Some(a) => {
                let c0 = col(a);
                (c0, parts.iter().filter_map(|(_, _, x)| x.map(col)).filter(|&c| c > c0).min().unwrap_or(width))
            }
        }
    }

    /// A release's tensors the row reads by blocks (`Op::Block`) as such a release holds them: zeros in each part's rows outside its columns.
    fn held_by_blocks(row: &Row, cfg: &Value, ts: &mut BTreeMap<String, T>) {
        let names: Vec<(&str, &str, &[Op])> = row.tensors.iter().flat_map(|g| g.iter().copied()).collect();
        let blocked: std::collections::BTreeSet<&str> =
            names.iter().filter(|(_, _, o)| o.iter().any(|op| matches!(op, Op::Block { .. }))).map(|(_, hf, _)| *hf).collect();
        for hf in blocked {
            let parts: Vec<(&str, &[&str], Option<&[&str]>)> =
                names.iter().filter(|(_, x, _)| *x == hf).filter_map(|(p, _, o)| part_of(o).map(|(r, _, a)| (*p, r, a))).collect();
            let rows: Vec<usize> = parts.iter().map(|(_, k, _)| rows_of(cfg, k, None).unwrap() as usize).collect();
            let per: usize = rows.iter().sum();
            for (n, t) in ts.iter_mut().filter(|(n, _)| crate::gguf_base::layered(n).is_some_and(|(_, l, _)| hf.replace("{L}", &l.to_string()) == **n)) {
                let width = *t.shape.last().unwrap() as usize;
                let heads = t.v.len() / width / per;
                for h in 0..heads {
                    let mut off = 0;
                    for (k, (_, _, place)) in parts.iter().enumerate() {
                        let (c0, c1) = block_cols(cfg, &parts, *place, width);
                        for x in 0..rows[k] {
                            let (before, after) = t.v[(h * per + off + x) * width..(h * per + off + x + 1) * width].split_at_mut(c1);
                            before[..c0].fill(0.0);
                            after.fill(0.0);
                        }
                        off += rows[k];
                    }
                }
                assert!(heads > 0, "{n}");
            }
        }
    }

    /// What llama.cpp's converter writes of the release `cfg`, `ts` for `row` (its GGUF form, from its keys and names): the metadata, then the tensors.
    /// `fuse`: the merged tensors the converter makes. `draft`: a draft layer the converter counts with the layers.
    fn convert(row: &Row, cfg: &Value, ts: &BTreeMap<String, T>, fuse: &[&str], draft: bool) -> (Vec<(String, Meta)>, Vec<(String, Vec<u64>, u32, Vec<f32>)>) {
        // (a draft head under `mtp.`: its layers after the model's, by the names of those)
        let count = cu(cfg, "num_hidden_layers");
        let after = |n: &str| -> Option<String> {
            let (j, rest) = n.strip_prefix("mtp.layers.")?.split_once('.')?;
            Some(format!("model.language_model.layers.{}.{rest}", count + j.parse::<usize>().ok()?))
        };
        let ts: &BTreeMap<String, T> = &ts.iter().map(|(n, t)| (after(n).unwrap_or(n.clone()), t.clone())).collect();
        let arch = row.archs[0];
        let mut meta: Vec<(String, Meta)> = vec![("general.architecture".into(), Meta::Str(arch.into())), ("general.file_type".into(), Meta::U32(32))];
        let mut m: BTreeMap<String, Meta> = BTreeMap::new();
        // (the row's keys with the base's: what the reading reads, so what the converter writes)
        let merged = keys_of(row);
        let keys: Vec<(&str, Get)> = merged.iter().map(|(p, g, _)| (p.as_str(), *g)).collect();
        let layers = cu(cfg, "num_hidden_layers");
        if draft {
            m.insert("nextn_predict_layers".into(), Meta::U32(1));
        }
        let mu = |m: &BTreeMap<String, Meta>, k: &str| match m.get(k) {
            Some(Meta::U32(x)) => *x as u64,
            _ => 0,
        };
        let kinds = |m: &BTreeMap<String, Meta>, k: &str| match m.get(k) {
            Some(Meta::Bools(v)) => v.clone(),
            _ => Vec::new(),
        };
        // (the texts outside the architecture's keys a value is told by: `Get::Text`)
        let mut text: BTreeMap<String, String> = BTreeMap::new();
        // (the release's int64 tensors the converter writes as lists of the metadata: `Row::ints`)
        for (key, hf, layer) in row.ints {
            let l = at(cfg, &format!("text_config.{layer}")).or(at(cfg, layer)).and_then(Value::as_array).map(|a| a[0].as_u64().unwrap() - 1);
            if let Some(t) = l.and_then(|l| ts.get(&hf.replace("{L}", &l.to_string()))) {
                m.insert(key.to_string(), Meta::U64s(t.ints.as_ref().unwrap().iter().map(|&x| x as u64).collect()));
            }
        }
        // (the release's float tensors the converter writes as runs of one list of the metadata: `Row::floats`)
        for &(key, hf, from, len) in row.floats {
            for l in 0..if hf.contains("{L}") { cu(cfg, "num_hidden_layers") } else { 1 } {
                let Some(t) = ts.get(&hf.replace("{L}", &l.to_string())) else { continue };
                let (list, at) = (m.entry(key.to_string()).or_insert_with(|| Meta::F32s(Vec::new())), from + l * len);
                let Meta::F32s(list) = list else { unreachable!() };
                list.resize(list.len().max(at + len), 0.0);
                list[at..at + len].copy_from_slice(&t.v);
            }
        }
        // (two passes: a value at the layers of a kind needs the kinds)
        for pass in 0..2 {
            for (path, get) in &keys {
                let v = at(cfg, path);
                match (*get, pass) {
                    (Get::U(k) | Get::Uo(k) | Get::First(k), 0) => {
                        if let Some(x) = v.and_then(Value::as_u64) {
                            m.insert(k.into(), Meta::U32(x as u32));
                        } else {
                            assert!(!matches!(get, Get::U(_)), "{path}: the config has none");
                        }
                    }
                    (Get::F(k) | Get::Fo(k), 0) => {
                        if let Some(x) = v.and_then(Value::as_f64) {
                            m.insert(k.into(), Meta::F32(x as f32));
                        }
                    }
                    (Get::Bo(k), 0) => {
                        if let Some(x) = v.and_then(Value::as_bool) {
                            m.insert(k.into(), Meta::Bool(x));
                        }
                    }
                    (Get::Bases(a, b), 1) => {
                        if let Some(list) = v.and_then(Value::as_array) {
                            let base = match m.get(b) {
                                Some(Meta::F32(x)) => *x as f64,
                                _ => panic!("{path}: no {b}"),
                            };
                            for (l, turns) in kinds(&m, a).iter().enumerate() {
                                assert_eq!(list[l].as_f64().map(|x| x as f32 as f64), Some(if *turns { base } else { 0.0 }), "{path}: layer {l}");
                            }
                        }
                    }
                    (Get::From(k), 0) => {
                        let a: Vec<bool> = v.and_then(Value::as_array).unwrap().iter().map(|x| x.as_u64() != Some(0)).collect();
                        let lead = a.iter().position(|x| *x).unwrap_or(a.len());
                        assert!(a[lead..].iter().all(|x| *x), "{path}: a dense layer after one with experts");
                        m.insert(k.into(), Meta::U32(lead as u32));
                    }
                    (Get::Ones(k), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            m.insert(k.into(), Meta::Bools(a.iter().map(|x| x.as_u64() != Some(0)).collect()));
                        }
                    }
                    (Get::Each(text), 0) => {
                        let want: Value = serde_json::from_str(text).unwrap();
                        assert!(v.and_then(Value::as_array).is_none_or(|a| a.iter().all(|x| *x == want)), "{path}: not {want} at every layer");
                    }
                    (Get::Flag(k), 0) => {
                        // (the converter writes the flag where it is set, and nothing where it is not)
                        if v.and_then(Value::as_bool) == Some(true) {
                            m.insert(k.into(), Meta::Bool(true));
                        }
                    }
                    (Get::Floats(k), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            m.insert(k.into(), Meta::F32s(a.iter().map(|x| x.as_f64().unwrap() as f32).collect()));
                        }
                    }
                    (Get::Ints(k, pairs), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            let file = |i: i64| pairs.iter().find(|p| p.1 == i).map_or(i, |p| p.0) as i32;
                            m.insert(k.into(), Meta::Ints(a.iter().map(|x| file(x.as_i64().unwrap())).collect()));
                        }
                    }
                    (Get::Period(k), 0) => {
                        // (a KV head at each layer with attention, the draft layers' too: they have it)
                        if let Some(g) = v.and_then(Value::as_u64) {
                            let (g, drafts) = (g as usize, cfg_u(cfg, "num_nextn_predict_layers").unwrap_or(0) as usize);
                            let with = |l: usize| l >= layers || (l + 1) % g == 0 || l >= layers / g * g;
                            m.insert(k.into(), Meta::Ints((0..layers + drafts).map(|l| i32::from(with(l))).collect()));
                        }
                    }
                    (Get::Letters(a, b, letters), 0) => {
                        // (the KV heads at the attention's layers, the experts' width at theirs)
                        if let Some(p) = v.and_then(Value::as_str) {
                            let c: Vec<char> = letters.chars().collect();
                            let (kv, ff) = (cu(cfg, "num_key_value_heads") as i32, cu(cfg, "moe_intermediate_size") as i32);
                            m.insert(a.into(), Meta::Ints(p.chars().map(|x| if x == c[0] { kv } else { 0 }).collect()));
                            m.insert(b.into(), Meta::Ints(p.chars().map(|x| if x == c[1] { ff } else { 0 }).collect()));
                        }
                    }
                    (Get::S(k), 0) => {
                        if let Some(x) = v.and_then(Value::as_str) {
                            m.insert(k.into(), Meta::Str(x.into()));
                        }
                    }
                    (Get::Labels(k), 0) => {
                        if let Some(o) = v.and_then(Value::as_object) {
                            m.insert(k.into(), Meta::Strs((0..o.len()).map(|i| o[&i.to_string()].as_str().unwrap().to_string()).collect()));
                        }
                    }
                    (Get::Chars(k, names), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            let of = |x: &Value| names.iter().find(|(_, n)| x.as_str() == Some(n)).unwrap_or_else(|| panic!("{path}: {x}")).0;
                            m.insert(k.into(), Meta::Str(a.iter().map(of).collect()));
                        }
                    }
                    (Get::Half(k), 0) => {
                        m.insert(k.into(), Meta::U32(v.and_then(Value::as_u64).unwrap() as u32 * 2));
                    }
                    (Get::OneBased(k), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            m.insert(k.into(), Meta::Ints(a.iter().map(|x| x.as_i64().unwrap() as i32 - 1).collect()));
                        }
                    }
                    (Get::TimesLen(a, b), 1) => {
                        if let (Some(x), Some(Meta::U64s(list))) = (v.and_then(Value::as_u64), m.get(b)) {
                            let n = list.len() as u64;
                            assert_eq!(x % n, 0, "{path}: {x} is not a whole number of {n}");
                            m.insert(a.into(), Meta::U32((x / n) as u32));
                        }
                    }
                    (Get::Text(k, values, _), 0) => {
                        // (the text the converter writes that the value is told by: the tokenizer's name)
                        if let Some((t, _)) = values.iter().find(|(_, j)| v == Some(&serde_json::from_str::<Value>(j).unwrap())) {
                            text.insert(k.to_string(), t.to_string());
                        }
                    }
                    (Get::Max(k), 0) => {
                        if let Some(x) = v.and_then(Value::as_u64) {
                            m.entry(k.into()).or_insert(Meta::U32(x as u32));
                        }
                    }
                    (Get::Named(k, names), 0) => {
                        if let Some(x) = v.and_then(Value::as_str) {
                            m.insert(k.into(), Meta::U32(names.iter().find(|(_, n)| *n == x).unwrap_or_else(|| panic!("{path}: {x}")).0 as u32));
                        }
                    }
                    (Get::FirstF(k), 0) => {
                        if let Some(x) = v.and_then(Value::as_f64) {
                            m.insert(k.into(), Meta::F32s(vec![x as f32; layers]));
                        }
                    }
                    (Get::Pick(p, a, b), 1) => {
                        if let Some(list) = v.and_then(Value::as_array) {
                            for (l, s) in kinds(&m, p).iter().enumerate() {
                                let x = list[l].as_u64().unwrap() as u32;
                                let k = if *s { a } else { b };
                                assert!(!matches!(m.get(k), Some(Meta::U32(y)) if *y != x), "{path}: two widths of one sort");
                                m.insert(k.into(), Meta::U32(x));
                            }
                        }
                    }
                    (Get::Range(k), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            assert!(a.iter().enumerate().all(|(i, x)| x.as_u64() == Some(i as u64)), "{path}: not the layers 0..n");
                            m.insert(k.into(), Meta::U32(a.len() as u32));
                        }
                    }
                    (Get::Where(k, want), 0) => {
                        let a: Vec<u64> = v.and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_default();
                        m.insert(k.into(), Meta::Bools((0..layers as u64).map(|l| a.contains(&l) == want).collect()));
                    }
                    (Get::Mixers(kv, p, none, yes, _), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            let heads = cu(cfg, "num_key_value_heads") as i32;
                            m.insert(kv.into(), Meta::Ints(a.iter().map(|x| if x.as_str() == Some(none) { 0 } else { heads }).collect()));
                            m.insert(p.into(), Meta::Bools(a.iter().map(|x| x.as_str() == Some(yes)).collect()));
                        }
                    }
                    (Get::Windows(p, k), 1) => {
                        if let Some(list) = v.and_then(Value::as_array) {
                            for (l, s) in kinds(&m, p).iter().enumerate() {
                                let left = list[l][0].as_i64().unwrap();
                                assert!(if *s { left + 1 == mu(&m, k) as i64 } else { left == -1 }, "{path}: layer {l}");
                            }
                        }
                    }
                    (Get::Lit(text), 0) => {
                        let want: Value = serde_json::from_str(text).unwrap();
                        // (a rope's kind where the file's scaling says another)
                        let scaled = keys.iter().any(|(p, g)| g.scales() && path.starts_with(&format!("{p}.")));
                        assert!(scaled || v.is_none_or(|v| *v == want), "{path}: {v:?}, where the row says every release has {want}");
                    }
                    // (after every count: the one taken off, a draft layer's count, may be any key's)
                    (Get::Less(a, b), 1) => {
                        let x = v.and_then(Value::as_u64).unwrap() + mu(&m, b);
                        m.insert(a.into(), Meta::U32(x as u32));
                    }
                    (Get::Div(a, b), 0) => {
                        let x = v.and_then(Value::as_u64).unwrap() * mu(&m, b);
                        m.insert(a.into(), Meta::U32(x as u32));
                    }
                    (Get::Ratio(a, b), 0) => {
                        if let Some(x) = v.and_then(Value::as_f64) {
                            m.insert(a.into(), Meta::U32((x * mu(&m, b) as f64) as u32));
                        }
                    }
                    // (twice the width in the layers that share keys and values: the converter's list of a width a layer)
                    (Get::Varies(k), 1) if v == Some(&Value::Bool(true)) => {
                        let (n, shared, w) = (cu(cfg, "num_hidden_layers"), cu(cfg, "num_kv_shared_layers"), mu(&m, k) as i32);
                        m.insert(k.into(), Meta::Ints((0..n).map(|l| if l < n - shared { w } else { 2 * w }).collect()));
                    }
                    (Get::Kinds(k, yes, no_), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            let mut b: Vec<bool> = a.iter().map(|x| x.as_str() == Some(yes) || (x.as_str() != Some(no_) && panic!("{path}: {x}"))).collect();
                            // (the converter's list of recurrent layers counts the draft layers, as not recurrent)
                            if draft && k == "attention.recurrent_layers" {
                                b.push(false);
                            }
                            m.insert(k.into(), Meta::Bools(b));
                        }
                    }
                    (Get::At(a, b, want), 1) => {
                        if let Some(x) = v.and_then(Value::as_u64) {
                            let pattern = kinds(&m, b);
                            let mut list = match m.get(a) {
                                Some(Meta::Ints(l)) => l.clone(),
                                _ => vec![0; pattern.len()],
                            };
                            for (l, p) in pattern.iter().enumerate() {
                                if *p == want {
                                    list[l] = x as i32;
                                }
                            }
                            m.insert(a.into(), Meta::Ints(list));
                        }
                    }
                    (Get::Three(k), 0) => {
                        if let Some(a) = v.and_then(Value::as_array) {
                            let mut s: Vec<i32> = a.iter().map(|x| x.as_i64().unwrap() as i32).collect();
                            s.resize(4, 0);
                            m.insert(k.into(), Meta::Ints(s));
                        }
                    }
                    (Get::HeadDim, 0) => {
                        let h = v.and_then(Value::as_u64).unwrap_or((cu(cfg, "hidden_size") / cu(cfg, "num_attention_heads")) as u64);
                        m.insert("attention.key_length".into(), Meta::U32(h as u32));
                        m.insert("attention.value_length".into(), Meta::U32(h as u32));
                    }
                    (Get::Scaling | Get::ScalingMla | Get::ScalingAll | Get::ScalingOne | Get::ScalingOf(_), 0) => {
                        let o = v.and_then(Value::as_object);
                        // (DeepSeek's converter: YaRN's mscale_all_dim as 0.1 times it, mscale not written)
                        if let (Get::ScalingMla, Some(x)) = (*get, o.and_then(|o| o.get("mscale_all_dim")).and_then(Value::as_f64)) {
                            m.insert("rope.scaling.yarn_log_multiplier".into(), Meta::F32((0.1 * x) as f32));
                        }
                        if let (Get::ScalingAll, Some(x)) = (*get, o.and_then(|o| o.get("mscale_all_dim")).and_then(Value::as_f64)) {
                            m.insert("rope.scaling.yarn_log_multiplier".into(), Meta::F32(x as f32));
                        }
                        let ty = o.and_then(|o| o.get("rope_type").or(o.get("type"))).and_then(Value::as_str).unwrap_or("default");
                        // (Mistral's own layout's: the log multiplier 1 where no magnitude is scaled, and no attention factor)
                        if matches!(get, Get::ScalingOne) && ty == "yarn" {
                            assert_eq!(o.unwrap()["attention_factor"].as_f64(), Some(1.0), "{path}: a magnitude scaled, which the converter refuses");
                            m.insert("rope.scaling.yarn_log_multiplier".into(), Meta::F32(1.0));
                        }
                        if ty == "linear" || ty == "yarn" {
                            let o = o.unwrap();
                            m.insert("rope.scaling.type".into(), Meta::Str(ty.into()));
                            m.insert("rope.scaling.factor".into(), Meta::F32(o["factor"].as_f64().unwrap() as f32));
                            if ty == "yarn" {
                                m.insert(
                                    "rope.scaling.original_context_length".into(),
                                    Meta::U32(o["original_max_position_embeddings"].as_u64().unwrap() as u32),
                                );
                                for (ck, gk) in [
                                    ("beta_fast", "rope.scaling.yarn_beta_fast"),
                                    ("beta_slow", "rope.scaling.yarn_beta_slow"),
                                    ("attention_factor", "rope.scaling.yarn_attn_factor"),
                                ] {
                                    if let Some(x) = o.get(ck).and_then(Value::as_f64).filter(|_| ck != "attention_factor" || !matches!(get, Get::ScalingOne)) {
                                        m.insert(gk.into(), Meta::F32(x as f32));
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if draft {
            let n = mu(&m, "block_count");
            if !keys.iter().any(|(_, g)| matches!(g, Get::Less(..))) {
                m.insert("block_count".into(), Meta::U32(n as u32 + 1));
            }
        }
        meta.extend(m.into_iter().map(|(k, v)| (format!("{arch}.{k}"), v)));
        // a vocabulary of the config's size, byte-level BPE (what is read of it is the tokenizer's own business: src/gguf_tok.rs)
        let vocab = cu(cfg, "vocab_size");
        let tokens: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        meta.extend([
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Meta::Str(text.get("tokenizer.ggml.pre").cloned().unwrap_or("qwen2".into()))),
            ("tokenizer.ggml.tokens".into(), Meta::Strs(tokens)),
            ("tokenizer.ggml.merges".into(), Meta::Strs(Vec::new())),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
            ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        ]);
        // the tensors: each release tensor under its stored name, the converter's changes made
        let names: Vec<(&str, &str, &[Op])> = row.tensors.iter().flat_map(|g| g.iter().copied()).collect();
        let mut out: BTreeMap<String, (Vec<u64>, Vec<f32>)> = BTreeMap::new();
        // (`{P}`: the layer before, which layer 0 has none of)
        let hf_of = |hf: &str, l: usize, e: Option<usize>| {
            hf.replace("{L}", &l.to_string())
                .replace("{P}", &l.checked_sub(1).map_or("none".to_string(), |p| p.to_string()))
                .replace("{E}", &e.map_or(String::new(), |e| e.to_string()))
        };
        // (the layers the release has tensors of: its layers, and the draft layers its description reads)
        let span = ts.keys().filter_map(|n| n.split_once("layers.")?.1.split('.').next()?.parse::<usize>().ok()).max().map_or(layers, |l| layers.max(l + 1));
        // (a name with a condition (`Op::With`) is written at the layers where the release has the tensor the condition's stored name is; a release tensor
        // written under one stored name is not written under a later one: the converter names it by the layer's kind)
        // (the release's names by layer: what a stored name the row does not have is, by the shared names)
        let release_names: std::collections::BTreeSet<String> = ts.keys().cloned().collect();
        let index = crate::gguf_base::Index::of(release_names.iter());
        let holds = |ops: &[Op], l: usize| {
            ops.iter().all(|op| match *op {
                Op::With(suffix) => {
                    names.iter().any(|(p, x, _)| *p == format!("blk.{{L}}.{suffix}") && ts.contains_key(&hf_of(x, l, None)))
                        || index.align(Some(l as u64), suffix).is_some_and(|(hf, _)| ts.contains_key(&hf.replace("{E}", "0")))
                }
                _ => true,
            })
        };
        let mut taken: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        // (a release's tensor spread over layers: the stored tensors' rows, filled by every name that spreads into them)
        let mut spread: BTreeMap<String, Vec<Option<Vec<f32>>>> = BTreeMap::new();
        for (gp, hf, ops) in &names {
            if hf.is_empty() {
                continue;
            }
            if let Some(&Op::Spread { from, rows }) = ops.iter().find(|o| matches!(o, Op::Spread { .. })) {
                let Some(t) = ts.get(*hf) else { continue };
                let first = cfg_path_u(cfg, from).unwrap() as usize;
                let cols = *t.shape.last().unwrap() as usize;
                for (j, row) in t.v.chunks_exact(cols).enumerate() {
                    let (layer, k) = (first + j / rows.len(), rows[j % rows.len()] as usize);
                    let slot = spread.entry(gp.replace("{L}", &layer.to_string())).or_default();
                    if slot.len() <= k {
                        slot.resize(k + 1, None);
                    }
                    slot[k] = Some(row.to_vec());
                }
                continue;
            }
            // a draft head's own tensor, in the block after the model's: matrices of the release side by side as one (`Op::Columns`), or one as it is below
            let own = gp.contains("{L}") && !hf.contains("{L}") && !hf.contains("{P}");
            if ops.iter().any(|o| matches!(o, Op::Columns { .. })) {
                let parts: Vec<&T> = names.iter().filter(|(p, _, _)| p == gp).filter_map(|(_, x, _)| ts.get(*x)).collect();
                if let Some(first) = parts.first() {
                    let (rows, cols) = (first.shape[0] as usize, first.shape[1] as usize);
                    let v: Vec<f32> = (0..rows).flat_map(|r| parts.iter().flat_map(move |t| t.v[r * cols..(r + 1) * cols].iter().copied())).collect();
                    out.insert(gp.replace("{L}", &layers.to_string()), (vec![rows as u64, (cols * parts.len()) as u64], v));
                }
                continue;
            }
            let per_layer = gp.contains("{L}");
            // a part of a tensor of heads: its rows of each head, after the parts the row lists before it ([heads, rows, cols], or each head turned; a part
            // that fills its own columns, [heads · rows, its columns], the release's other columns of its rows zeros, which the converter drops)
            if let Some((key, turned, place)) = part_of(ops) {
                let joined: Vec<(&str, &[&str], Option<&[&str]>)> =
                    names.iter().filter(|(_, x, _)| x == hf).filter_map(|(p, _, o)| part_of(o).map(|(r, _, a)| (*p, r, a))).collect();
                let mine = joined.iter().position(|(p, _, _)| p == gp).unwrap();
                for l in 0..if per_layer { span } else { 1 } {
                    let rows = |k: &[&str]| rows_of(cfg, k, per_layer.then_some(l as u64)).unwrap() as usize;
                    let parts: Vec<usize> = joined.iter().map(|(_, k, _)| rows(k)).collect();
                    let (off, r, per) = (parts[..mine].iter().sum::<usize>(), rows(key), parts.iter().sum::<usize>());
                    let Some(t) = ts.get(&hf_of(hf, l, None)) else { continue };
                    let width = *t.shape.last().unwrap() as usize;
                    let heads = t.v.len() / width / per;
                    let (c0, c1) = block_cols(cfg, &joined, place, width);
                    let cols = c1 - c0;
                    let mut v = vec![0.0; heads * r * cols];
                    for h in 0..heads {
                        for x in 0..r {
                            let row = &t.v[(h * per + off + x) * width..(h * per + off + x + 1) * width];
                            // (the converter takes only a product held by blocks: what it drops must be zeros)
                            assert!(row[..c0].iter().chain(&row[c1..]).all(|y| *y == 0.0), "{gp}: the release's product is not held by blocks");
                            for c in 0..cols {
                                let at = if turned { (h * cols + c) * r + x } else { (h * r + x) * cols + c };
                                v[at] = row[c0 + c];
                            }
                        }
                    }
                    // (a part of one head of a matrix the release holds as one: [rows, cols], as the converter writes it)
                    let shape = match (turned, place, heads, t.shape.len()) {
                        (false, Some(_), ..) => vec![(heads * r) as u64, cols as u64],
                        (false, None, 1, 2) => vec![r as u64, cols as u64],
                        (true, ..) => vec![heads as u64, cols as u64, r as u64],
                        _ => vec![heads as u64, r as u64, cols as u64],
                    };
                    out.insert(gp.replace("{L}", &l.to_string()), (shape, v));
                }
                continue;
            }
            // a table the release holds in shards, one layer's: its shards' rows in turn
            if let Some(&Op::Shards { layer, .. }) = ops.iter().find(|o| matches!(o, Op::Shards { .. })) {
                let at = at(cfg, &format!("text_config.{layer}")).or(at(cfg, layer)).and_then(Value::as_array).map(|a| a[0].as_u64().unwrap() as usize - 1);
                let Some(l) = at else { continue };
                let shard = |x: usize| ts.get(&hf.replace("{L}", &l.to_string()).replace("{S}", &x.to_string()));
                let stack: Vec<&T> = (0..).map_while(shard).collect();
                if stack.is_empty() {
                    continue;
                }
                let rows: u64 = stack.iter().map(|t| t.shape[0]).sum();
                out.insert(gp.to_string(), (vec![rows, stack[0].shape[1]], stack.iter().flat_map(|t| t.v.iter().copied()).collect()));
                continue;
            }
            for l in if own { layers..layers + 1 } else { 0..if per_layer { span } else { 1 } } {
                let gname = gp.replace("{L}", &l.to_string());
                if !holds(ops, l) || !taken.insert(hf_of(hf, l, None)) {
                    continue;
                }
                let (mut shape, mut v) = if ops.iter().any(|o| matches!(o, Op::Experts)) {
                    let mut stack: Vec<&T> = Vec::new();
                    while let Some(t) = ts.get(&hf_of(hf, l, Some(stack.len()))) {
                        stack.push(t);
                    }
                    if stack.is_empty() {
                        continue;
                    }
                    let mut shape = vec![stack.len() as u64];
                    shape.extend(&stack[0].shape);
                    (shape, stack.iter().flat_map(|t| t.v.iter().copied()).collect::<Vec<f32>>())
                } else {
                    let Some(t) = ts.get(&hf_of(hf, l, None)) else { continue };
                    (t.shape.clone(), t.v.clone())
                };
                let cols = if shape.len() >= 2 { *shape.last().unwrap() as usize } else { 1 };
                let rows = v.len() / cols;
                for op in *ops {
                    match *op {
                        Op::LessOne => v.iter_mut().for_each(|x| *x += 1.0),
                        Op::LogNeg => v.iter_mut().for_each(|x| *x = -(x.exp())),
                        Op::Log => v.iter_mut().for_each(|x| *x = x.exp()),
                        Op::LogInv => v.iter_mut().for_each(|x| *x = (-*x).exp()),
                        Op::Conv => shape = vec![1, shape[0], 1, *shape.last().unwrap()],
                        Op::Experts | Op::With(_) | Op::Join { .. } | Op::Block { .. } | Op::Shards { .. } | Op::Spread { .. } | Op::Columns { .. } => {}
                        Op::Rope(k) => v = rope_forward(&v, rows, cols, cu(cfg, k)),
                        Op::Interleave(k) => {
                            // (each expert's rows put in two halves: its gate rows, then its up rows)
                            let half = cu(cfg, k);
                            let mut w = vec![0.0; v.len()];
                            for (a, b) in v.chunks_exact(2 * half * cols).zip(w.chunks_exact_mut(2 * half * cols)) {
                                for r in 0..2 * half {
                                    let to = (r % 2) * half + r / 2;
                                    b[to * cols..(to + 1) * cols].copy_from_slice(&a[r * cols..(r + 1) * cols]);
                                }
                            }
                            v = w;
                        }
                        Op::Turn { .. } if shape.len() == 3 => {
                            // (a stack's matrices each turned: the release's [E, R, C] stored [E, C, R])
                            let (e, r, c) = (shape[0] as usize, shape[1] as usize, shape[2] as usize);
                            let mut w = vec![0.0; v.len()];
                            for x in 0..e {
                                for i in 0..r {
                                    for j in 0..c {
                                        w[x * r * c + j * r + i] = v[x * r * c + i * c + j];
                                    }
                                }
                            }
                            v = w;
                            shape = vec![e as u64, c as u64, r as u64];
                        }
                        Op::Turn { flip } => {
                            // (the release's [R, C] stored [C, R], its rows reversed where flipped)
                            let (r, c) = (rows, cols);
                            let mut w = vec![0.0; v.len()];
                            for i in 0..r {
                                let at = if flip { r - 1 - i } else { i };
                                for j in 0..c {
                                    w[j * r + at] = v[i * c + j];
                                }
                            }
                            v = w;
                            shape = vec![c as u64, r as u64];
                        }
                        Op::VHeads { qk, head, cols: on_cols } => {
                            let (k, nv) = (cu(cfg, "linear_num_key_heads"), cu(cfg, "linear_num_value_heads"));
                            let hd = if head { cu(cfg, "linear_value_head_dim") } else { 1 };
                            let from = if qk { 2 * k * cu(cfg, "linear_key_head_dim") } else { 0 };
                            v = tile_forward(&v, rows, cols, from, k, nv / k, hd, on_cols);
                        }
                    }
                }
                // (the converter squeezes a convolution's [C, 1, K])
                let shape: Vec<u64> = if shape.len() == 3 && shape[1] == 1 && gname.contains("conv") { vec![shape[0], shape[2]] } else { shape };
                out.insert(gname, (shape, v));
            }
        }
        // the release's tensors no name of the row writes: under the shared name the reading aligns to them (`gguf_base`: the first of a stored
        // name's candidates the release has at the layer is the one), the experts stacked
        let mut covered: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for (_, hf, ops) in &names {
            if hf.is_empty() {
                continue;
            }
            // (a stack's experts or a table's shards: each, from 0 until the release has no more)
            let many = hf.contains("{E}") || ops.iter().any(|o| matches!(o, Op::Shards { .. }));
            let per_layer = hf.contains("{L}") || hf.contains("{P}");
            for l in 0..if per_layer { span } else { 1 } {
                // (a name of a condition covers the layers where it holds)
                if !holds(ops, l) {
                    continue;
                }
                let one = |e: usize| hf_of(hf, l, hf.contains("{E}").then_some(e)).replace("{S}", &e.to_string());
                for e in 0..if many { usize::MAX } else { 1 } {
                    let n = one(e);
                    if !ts.contains_key(&n) {
                        break;
                    }
                    covered.insert(n);
                }
            }
            // (a tensor of no layer the converter spreads over the layers: its release name as it is)
            if ts.contains_key(*hf) {
                covered.insert(hf.to_string());
            }
        }
        for (n, t) in ts.iter().filter(|(n, t)| !covered.contains(*n) && t.ints.is_none()) {
            let stored = match crate::gguf_base::layered(n) {
                Some((p, l, _)) if p == index.main => crate::gguf_base::LAYER.iter().find_map(|(gguf, _)| {
                    let (hf, ops) = index.align(Some(l), gguf)?;
                    // (an expert of a stack: its pattern with {E}, which this name is with a number in its place)
                    let fits = if hf.contains("{E}") {
                        let (a, b) = hf.split_once("{E}").unwrap();
                        n.strip_prefix(a).and_then(|x| x.strip_suffix(b)).is_some_and(|x| x.parse::<usize>().is_ok())
                    } else {
                        hf == *n
                    };
                    fits.then(|| (format!("blk.{l}.{gguf}"), hf, ops))
                }),
                Some(_) => None,
                None => crate::gguf_base::TOP.iter().find_map(|(gguf, _)| {
                    let (hf, ops) = index.align(None, gguf)?;
                    (hf == *n).then(|| (gguf.to_string(), hf, ops))
                }),
            };
            let Some((gname, hf, ops)) = stored else { continue };
            if out.contains_key(&gname) {
                continue;
            }
            if ops.iter().any(|o| matches!(o, Op::Experts)) {
                let stack: Vec<&T> = (0..).map_while(|e| ts.get(&hf.replace("{E}", &e.to_string()))).collect();
                let mut shape = vec![stack.len() as u64];
                shape.extend(&stack[0].shape);
                out.insert(gname, (shape, stack.iter().flat_map(|t| t.v.iter().copied()).collect()));
            } else {
                out.insert(gname, (t.shape.clone(), t.v.clone()));
            }
        }
        for (name, rows) in spread {
            let cols = rows.iter().flatten().next().map_or(0, Vec::len);
            let v: Vec<f32> = rows.into_iter().flat_map(|r| r.unwrap_or_else(|| vec![0.0; cols])).collect();
            out.insert(name, (vec![(v.len() / cols) as u64, cols as u64], v));
        }
        // the tensors the converter makes: a proportional rope's table of frequencies
        for (path, get) in &keys {
            if let Get::Rotated(t, k) = get {
                let head = keys.iter().find(|(_, g)| matches!(g, Get::U(x) | Get::Uo(x) if x == k)).map(|(p, _)| cu(cfg, p)).unwrap();
                let rot = (head as f64 * at(cfg, path).and_then(Value::as_f64).unwrap() / 2.0) as usize;
                out.insert(t.to_string(), (vec![head as u64 / 2], (0..head / 2).map(|i| if i < rot { 1.0 } else { 1e30 }).collect()));
            }
        }
        // the tensors the converter makes: Llama 3's rope scaling as what it divides each frequency by
        for (path, get) in &keys {
            if let (Get::ScalingOf(t), Some(o)) = (get, at(cfg, path)) {
                if o["rope_type"] == "llama3" {
                    let head =
                        at(cfg, "head_dim").and_then(Value::as_u64).map_or_else(|| cu(cfg, "hidden_size") / cu(cfg, "num_attention_heads"), |h| h as usize);
                    let base = at(cfg, "rope_parameters.rope_theta").and_then(Value::as_f64).unwrap();
                    let (factor, old) = (o["factor"].as_f64().unwrap(), o["original_max_position_embeddings"].as_u64().unwrap());
                    out.insert(t.to_string(), (vec![head as u64 / 2], llama3_table(base, head / 2, factor, old)));
                }
            }
        }
        // the tensors the converter makes: a scale as a norm's weight, a layer (the queries' filled with it, the keys' with ones)
        for (path, get) in &keys {
            if let Get::Fill(t) = get {
                let (scale, head) = (at(cfg, path).and_then(Value::as_f64).unwrap() as f32, cu(cfg, "head_dim"));
                for l in 0..layers {
                    let q = t.replace("blk.0.", &format!("blk.{l}."));
                    out.insert(q.replace("attn_q_norm", "attn_k_norm"), (vec![head as u64], vec![1.0; head]));
                    out.insert(q, (vec![head as u64], vec![scale; head]));
                }
            }
        }
        // the merges asked for, of the parts there
        for (merged, parts) in row.splits {
            if !fuse.contains(merged) {
                continue;
            }
            for l in 0..layers {
                let names: Vec<String> = parts.iter().map(|(p, _)| p.replace("{L}", &l.to_string())).collect();
                if !names.iter().all(|n| out.contains_key(n)) {
                    continue;
                }
                let got: Vec<(Vec<u64>, Vec<f32>)> = names.iter().map(|n| out.remove(n).unwrap()).collect();
                let mut shape = got[0].0.clone();
                let n = shape.len();
                shape[n - 2] = got.iter().map(|(s, _)| s[n - 2]).sum();
                // (along the second-to-last axis: each run of the leading axes' parts in turn)
                let outer: usize = got[0].0[..n - 2].iter().product::<u64>() as usize;
                let mut v = Vec::new();
                for o in 0..outer {
                    for (s, x) in &got {
                        let run = (s[n - 2] * s[n - 1]) as usize;
                        v.extend_from_slice(&x[o * run..(o + 1) * run]);
                    }
                }
                out.insert(merged.replace("{L}", &l.to_string()), (shape, v));
            }
        }
        // a draft layer's tensor, which the reading leaves
        if draft {
            out.insert(format!("blk.{layers}.nextn.eh_proj.weight"), (vec![4, 8], vec![0.5; 32]));
        }
        let tensors = out.into_iter().map(|(n, (s, v))| (n.clone(), s.clone(), stored_type(&n, &s), v)).collect();
        (meta, tensors)
    }

    // ---- a release and its GGUF, read back -------------------------------------------------------------------------------------------------------

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("glyd-gguf-arch-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A random release of `cfg`: every tensor its description reads, at the description's shape, bf16 values (the names in `wide` f32 values that are no
    /// bf16 values, as a release keeps some vectors).
    /// The int64 values of a release's n-gram hash constant `name` (Qwen 4's: `ple_embedding.layer_multipliers`, `ngram_heads_vocab_sizes`,
    /// `ngram_heads_offsets`), from the first n-gram block of the description `d`.
    fn ngram_ints(d: &crate::runtime::describe::Described, name: &str) -> Option<Vec<i64>> {
        use crate::runtime::reference::ngram;
        let n = d.desc.blocks.iter().find_map(|b| if let crate::runtime::kinds::Body::Ngram(n) = &b.body { Some(n) } else { None })?;
        let (sizes, offsets) = ngram::tables(n);
        let v: Vec<u64> = if name.ends_with(".layer_multipliers") {
            ngram::multipliers(n).ok()?
        } else if name.ends_with(".ngram_heads_vocab_sizes") {
            sizes
        } else if name.ends_with(".ngram_heads_offsets") {
            offsets
        } else {
            return None;
        };
        Some(v.into_iter().map(|x| x as i64).collect())
    }

    fn release(cfg: &Value, wide: &[&str], seed: u64) -> BTreeMap<String, T> {
        release_with(cfg, wide, seed, &|_| None)
    }

    /// `release`, with the shapes `more` gives of the tensors whose shape the description does not give.
    fn release_with(cfg: &Value, wide: &[&str], seed: u64, more: &dyn Fn(&str) -> Option<Vec<u64>>) -> BTreeMap<String, T> {
        let d = crate::runtime::describe::describe(cfg).unwrap_or_else(|e| panic!("{}", e.msg));
        let mut r = seed;
        let mut next = move || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut out = BTreeMap::new();
        for n in d.names() {
            let shape: Vec<u64> = d
                .shapes
                .get(&n)
                .map(|s| s.iter().map(|&x| x as u64).collect())
                .or_else(|| more(&n))
                .unwrap_or_else(|| panic!("{n}: the description gives no shape"));
            let count = shape.iter().product::<u64>() as usize;
            let is_wide = wide.iter().any(|w| n.ends_with(w));
            let v: Vec<f32> = (0..count)
                .map(|_| {
                    let x = (next() - 0.5) as f32;
                    if is_wide {
                        x + 1e-4 * next() as f32
                    } else {
                        f32::from_bits((bf16(x) as u32) << 16)
                    }
                })
                .collect();
            // (the n-gram embedding's hash constants, int64 tensors of the release: what its description's kind makes of its parameters)
            if let Some(ints) = ngram_ints(&d, &n) {
                assert_eq!(ints.len() as u64, count as u64, "{n}");
                out.insert(n, T { shape, wide: false, v: Vec::new(), ints: Some(ints) });
                continue;
            }
            out.insert(n, T { shape, wide: is_wide, v, ints: None });
        }
        out
    }

    /// The release written as a Hugging Face directory.
    fn write_release(dir: &Path, cfg: &Value, ts: &BTreeMap<String, T>) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(cfg).unwrap()).unwrap();
        let bytes: Vec<(String, &str, Vec<u64>, Vec<u8>)> = ts
            .iter()
            .map(|(n, t)| {
                if let Some(ints) = &t.ints {
                    return (n.clone(), "I64", t.shape.clone(), ints.iter().flat_map(|x| x.to_le_bytes()).collect());
                }
                let b: Vec<u8> =
                    if t.wide { t.v.iter().flat_map(|x| x.to_le_bytes()).collect() } else { t.v.iter().flat_map(|x| bf16(*x).to_le_bytes()).collect() };
                (n.clone(), if t.wide { "F32" } else { "BF16" }, t.shape.clone(), b)
            })
            .collect();
        let refs: Vec<(&str, &str, Vec<u64>, &[u8])> = bytes.iter().map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.as_slice())).collect();
        crate::pack::write_safetensors(&dir.join("model.safetensors"), &[("format", "pt".into())], &refs).unwrap();
    }

    /// The row of the support table a config runs under: a family the engine refuses fails here (two configs refused alike are not a file that runs).
    fn runs_as(cfg: &Value) -> crate::support::Family {
        crate::support::family(&cfg.to_string(), "m").unwrap_or_else(|r| panic!("not a model the engine runs: {}", r.what))
    }

    /// A description as text: its kinds, its draft layers and its weight map with the shapes; each number in it with a fraction as the f32 it is (the
    /// converter writes a config's numbers as f32: a release's YaRN attention factor of seventeen digits is read back as its f32, the value the engine
    /// computes with).
    fn text(d: &crate::runtime::describe::Described) -> String {
        let t = format!("{:?} {} {:?}", d.desc, d.mtp_layers, (&d.embed, &d.final_norm, &d.head, &d.blocks, &d.extra, &d.scales, &d.shapes));
        let mut out = String::with_capacity(t.len());
        let mut num = String::new();
        let flush = |num: &mut String, out: &mut String| {
            match num.parse::<f64>() {
                Ok(x) if num.contains('.') || num.contains('e') => out.push_str(&format!("{}", x as f32)),
                _ => out.push_str(num),
            }
            num.clear();
        };
        for c in t.chars() {
            // (a number starts after a space or a bracket, not inside a name: `layers.0.`)
            let starts = num.is_empty() && (out.is_empty() || out.ends_with([' ', '(', '[', ':', ',']));
            let part = if num.is_empty() {
                starts && (c.is_ascii_digit() || c == '-')
            } else {
                c.is_ascii_digit() || c == '.' || c == 'e' || c == '-' && num.ends_with('e')
            };
            if part {
                num.push(c);
            } else {
                if !num.is_empty() {
                    flush(&mut num, &mut out);
                }
                out.push(c);
            }
        }
        flush(&mut num, &mut out);
        out
    }

    /// The logits of the reference backend for a few tokens of the model in `dir`.
    fn logits(dir: &Path) -> Vec<Vec<f32>> {
        use crate::runtime::reference::model::{checkpoint_tensor, RefModel};
        let (d, _) = crate::runtime::describe::describe_dir(dir).unwrap_or_else(|e| panic!("{}", e.msg));
        let ck = glyd_gpu::safetensors::Checkpoint::open(dir).unwrap();
        let src = |n: &str| checkpoint_tensor(&ck, n);
        let mut m = RefModel::load(&d, &src).unwrap_or_else(|e| panic!("{}", e.msg));
        m.forward(&[1, 5, 9, 2], 0).unwrap_or_else(|e| panic!("{}", e.msg))
    }

    /// A family's case: its release's config (`cfg`, the GGUF's architecture `arch`) round the converter and back. The GGUF's config describes as the
    /// release's does (the same layer kinds, draft layers, weight map and shapes); every tensor is the release's, its dtype and its bytes (a decay stored
    /// as -exp(A_log) within an ulp); and the reference backend's logits of the two are the same (bit for bit where every tensor is).
    fn round_trip(arch: &str, cfg: Value, wide: &[&str], fuse: &[&str], draft: bool) {
        round_trip_with(arch, cfg, wide, fuse, draft, &|_| None)
    }

    /// `round_trip`, its release's tensors whose shape the description does not give at the shapes `more` gives.
    fn round_trip_with(arch: &str, cfg: Value, wide: &[&str], fuse: &[&str], draft: bool, more: &dyn Fn(&str) -> Option<Vec<u64>>) {
        round_trip_at(arch, cfg, wide, fuse, draft, more, false)
    }

    /// `round_trip_with`; `exact_logs`: the release's decays (A_log) each a value the converter's -exp and the reading's logarithm give back as it is, so
    /// that the two models' tensors are the same bit for bit and their logits must be too (a model whose logits move past the bound for a decay within an
    /// ulp: a router's near tie).
    fn round_trip_at(arch: &str, cfg: Value, wide: &[&str], fuse: &[&str], draft: bool, more: &dyn Fn(&str) -> Option<Vec<u64>>, exact_logs: bool) {
        let mt = cfg["model_type"].as_str().unwrap_or_default().to_string();
        // (the row of the architecture, of the release's model type where several rows share it)
        let of = |r: &&Row| r.archs.contains(&arch);
        // (and of its class, where two rows share the type too: a model with a head and without)
        let class = cfg["architectures"][0].as_str().unwrap_or_default();
        let row = ROWS
            .iter()
            .find(|r| of(r) && r.model_type == mt && r.architecture == class)
            .or_else(|| ROWS.iter().find(|r| of(r) && (r.model_type == mt || ROWS.iter().filter(of).count() == 1)))
            .unwrap_or_else(|| panic!("no row of {arch} for {mt}"));
        let dir = temp(arch);
        let mut ts = release_with(&cfg, wide, 0x5eed_0000 + arch.len() as u64, more);
        // (a draft layer the reading leaves: the release's other tensors, and the model runs without its head)
        if draft {
            let mut d = crate::runtime::describe::describe(&cfg).unwrap();
            let with = d.names();
            d.leave_heads();
            let without = d.names();
            ts.retain(|n, _| without.contains(n) || !with.contains(n));
        }
        held_by_blocks(row, &cfg, &mut ts);
        // (a classifier's score head, which the description leaves to the embedding path)
        if class == "ModernBertForSequenceClassification" {
            let h = cu(&cfg, "hidden_size") as u64;
            for (name, shape) in
                [("head.dense.weight", vec![h, h]), ("head.norm.weight", vec![h]), ("classifier.weight", vec![1, h]), ("classifier.bias", vec![1])]
            {
                let v = (0..shape.iter().product::<u64>()).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
                ts.insert(name.into(), T { shape, wide: false, v, ints: None });
            }
        }
        if exact_logs {
            for (_, t) in ts.iter_mut().filter(|(n, t)| n.ends_with("A_log") && t.wide) {
                for x in t.v.iter_mut() {
                    for _ in 0..4 {
                        *x = ((-(-(x.exp()))) as f64).ln() as f32;
                    }
                }
            }
        }
        write_release(&dir.join("release"), &cfg, &ts);
        let (meta, tensors) = convert(row, &cfg, &ts, fuse, draft);
        let file = dir.join(format!("{arch}-BF16.gguf"));
        std::fs::write(&file, gguf_bytes(&meta, &tensors)).unwrap();
        let out = crate::gguf::materialize(&file, &dir.join("cache"), &|_| {}).unwrap_or_else(|e| panic!("{arch}: {e}"));
        crate::gguf_served::tests::held_to_the_whole(&out);
        // a planning command's directory of the header alone (its first bytes: the data of the tensors the converter writes first, a rotary's table of
        // frequencies, as a Hub's prefix of the file has them): the run's config, and the planner's table of the release's tensors at their shapes
        let bytes = std::fs::read(&file).unwrap();
        let g = Gguf::parse(&bytes).unwrap();
        let head = |t: &Tensor| -> Option<Vec<f32>> {
            let (start, n) = ((g.data_offset + t.offset) as usize, t.bytes? as usize);
            values_read(row)
                .contains(&t.name.as_str())
                .then(|| bytes[start..start + n].chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect())
        };
        let plan = crate::gguf::plan_dir(&g, &format!("{arch}.gguf"), &dir.join("plan"), &head).unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert_eq!(std::fs::read(plan.join("config.json")).unwrap(), std::fs::read(out.join("config.json")).unwrap(), "{arch}: the plan's config");
        let sizes = crate::sizes::Table::from_dir(&plan).unwrap();
        let planned: BTreeMap<&str, &Vec<u64>> = sizes.rows.iter().map(|r| (r.name.as_str(), &r.shape)).collect();
        assert_eq!(planned, ts.iter().map(|(n, t)| (n.as_str(), &t.shape)).collect(), "{arch}: the plan's tensors");
        // the description
        let mine: Value = serde_json::from_str(&std::fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
        let (a, b) =
            (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{arch}: {}", e.msg)));
        let (tb, ta) = (text(&b), text(&a));
        if tb != ta {
            let at = tb.bytes().zip(ta.bytes()).position(|(x, y)| x != y).unwrap_or(0);
            panic!(
                "{arch}: the GGUF's description is not the release's at {at}:\n  gguf    ..{}\n  release ..{}\n{mine:#}",
                &tb[at.saturating_sub(200)..(at + 200).min(tb.len())],
                &ta[at.saturating_sub(200)..(at + 200).min(ta.len())]
            );
        }
        assert_eq!(runs_as(&mine), runs_as(&cfg), "{arch}");
        // the tensors
        let ck = glyd_gpu::safetensors::Checkpoint::open(&out).unwrap();
        let names: std::collections::BTreeSet<&str> = ck.names().collect();
        assert_eq!(names, ts.keys().map(String::as_str).collect(), "{arch}: the tensors");
        let mut near = 0;
        for (n, t) in &ts {
            let (_, info) = ck.get(n).unwrap();
            assert_eq!(info.shape, t.shape, "{arch}: {n}");
            if let Some(ints) = &t.ints {
                assert_eq!(info.dtype, "I64", "{arch}: {n}");
                let got: Vec<i64> = ck.read(n).unwrap().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
                assert_eq!(&got, ints, "{arch}: {n}");
                continue;
            }
            assert_eq!(info.dtype, if t.wide { "F32" } else { "BF16" }, "{arch}: {n}");
            let (_, got) = crate::formats::tensor(&ck, n).unwrap();
            if n.ends_with("A_log") {
                near += 1;
                for (x, y) in got.iter().zip(&t.v) {
                    assert!((x - y).abs() <= 2.0 * f32::EPSILON * y.abs().max(1.0), "{arch}: {n}: {x} for {y}");
                }
            } else {
                assert!(got == t.v, "{arch}: {n}: its values are not the release's");
            }
        }
        // the logits
        let (x, y) = (logits(&dir.join("release")), logits(&out));
        if near == 0 || exact_logs {
            assert!(x == y, "{arch}: the logits differ");
        } else {
            let worst = x.iter().flatten().zip(y.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let top = x.iter().flatten().map(|a| a.abs()).fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "{arch}: the logits differ by {worst} (the largest {top})");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A family whose GGUF form is the converter's merged one (`Row::merged`): its release (`cfg`, random weights) and the file the converter makes of
    /// it, which `merge` makes of the release as the converter does (the merged config, with the key the reading writes, and the merged tensors under
    /// the names the description of that form reads, the others as released). The file reads to that form: the config it makes describes as the merged
    /// config does, its tensors are the merged ones bit for bit, and its row of the support table is the release's; and the reference backend's logits
    /// of the file are the release's within `bound`, a model's whole difference coming from the merge alone. The largest difference, and the largest
    /// logit, are returned.
    #[allow(clippy::type_complexity)]
    fn merged_round_trip(arch: &str, cfg: Value, merge: &dyn Fn(&Value, &BTreeMap<String, T>) -> (Value, BTreeMap<String, T>), bound: f32) -> (f32, f32) {
        let row = row(arch).unwrap();
        assert!(!row.merged.is_empty(), "{arch}: a row of a merged form");
        let dir = temp(&format!("merged-{arch}"));
        let ts = release(&cfg, &[], 0x5eed_0000 + arch.len() as u64);
        write_release(&dir.join("release"), &cfg, &ts);
        let (mcfg, mts) = merge(&cfg, &ts);
        let (meta, tensors) = convert(row, &mcfg, &mts, &[], false);
        let file = dir.join(format!("{arch}-BF16.gguf"));
        std::fs::write(&file, gguf_bytes(&meta, &tensors)).unwrap();
        let said = std::cell::RefCell::new(Vec::new());
        let out = crate::gguf::materialize(&file, &dir.join("cache"), &|l| said.borrow_mut().push(l.to_string())).unwrap_or_else(|e| panic!("{arch}: {e}"));
        // (said when it is read, and kept for every command that names the weights)
        assert!(said.borrow().iter().any(|l| l.contains("the converter's merged form, not the release's weights")), "{arch}: {:?}", said.borrow());
        assert_eq!(crate::gguf::merged_of(&out.to_string_lossy()).as_deref(), Some(row.merged), "{arch}");
        // the description: the merged form's
        let mine: Value = serde_json::from_str(&std::fs::read_to_string(out.join("config.json")).unwrap()).unwrap();
        let (a, b) =
            (crate::runtime::describe::describe(&mcfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{arch}: {}", e.msg)));
        assert_eq!(text(&b), text(&a), "{arch}: the GGUF's description is not the merged form's");
        assert_ne!(text(&b), text(&crate::runtime::describe::describe(&cfg).unwrap()), "{arch}: the merged form is described as the release");
        assert_eq!(runs_as(&mine), runs_as(&cfg), "{arch}");
        // the tensors: the merged ones, bit for bit
        let ck = glyd_gpu::safetensors::Checkpoint::open(&out).unwrap();
        let names: std::collections::BTreeSet<&str> = ck.names().collect();
        assert_eq!(names, mts.keys().map(String::as_str).collect(), "{arch}: the tensors");
        for (n, t) in &mts {
            let (_, info) = ck.get(n).unwrap();
            assert_eq!((&info.shape, info.dtype.as_str()), (&t.shape, if t.wide { "F32" } else { "BF16" }), "{arch}: {n}");
            assert!(crate::formats::tensor(&ck, n).unwrap().1 == t.v, "{arch}: {n}: its values are not the merged form's");
        }
        // the logits: the release's within the bound
        let (x, y) = (logits(&dir.join("release")), logits(&out));
        let worst = x.iter().flatten().zip(y.iter().flatten()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let top = x.iter().flatten().map(|a| a.abs()).fold(0.0f32, f32::max);
        assert!(worst <= bound, "{arch}: the logits differ by {worst} (the largest {top}), past {bound}");
        assert!(x.iter().zip(&y).all(|(a, b)| argmax(a) == argmax(b)), "{arch}: a likeliest token differs");
        let _ = std::fs::remove_dir_all(&dir);
        eprintln!("{arch}: the merged form's logits within {worst:e} of the release's (the largest {top})");
        (worst, top)
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter().enumerate().fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b }).0
    }

    /// An f32 tensor of the merged form.
    fn wide(shape: Vec<u64>, v: Vec<f32>) -> T {
        T { shape, wide: true, v, ints: None }
    }

    /// Ergo's GGUF (`ergo`), as llama.cpp's converter writes it: each residual gate folded into the norm after its block. The converter's arithmetic in
    /// f32 (b = sigmoid(s); the norm's weight w b; the residual's factor sqrt(1 - b^2)), as the Hub's file holds it (its values are these, to 1.3e-7
    /// relative, read by range reads against the release's). The file's model is the release's within f32 rounding of those two factors: the bound,
    /// 1e-4 on logits of about 1 (a few ulps of each factor through four layers; the measured difference is printed), and the likeliest token of each
    /// position the same.
    #[test]
    fn an_ergo_gguf_is_the_release_folded() {
        let mut cfg = manifest("ergo");
        // (the layers' sorts as a list, as the file's sliding window's pattern says them: the same as the release's every second layer)
        let layers = cu(&cfg, "num_hidden_layers");
        let every = cu(&cfg, "global_attention_every_n_layers");
        cfg["layer_types"] = (0..layers).map(|l| if (l + 1) % every != 0 { "sliding_attention" } else { "full_attention" }).collect();
        let fold = |cfg: &Value, ts: &BTreeMap<String, T>| {
            let mut c = cfg.clone();
            c["residual_gates_folded"] = true.into();
            let mut out = BTreeMap::new();
            for (n, t) in ts {
                let Some(p) = n.strip_suffix("_residual.scale") else {
                    if !(n.ends_with("post_attention_norm.weight") || n.ends_with("post_ffn_norm.weight")) {
                        out.insert(n.clone(), T { shape: t.shape.clone(), wide: t.wide, v: t.v.clone(), ints: None });
                    }
                    continue;
                };
                let w = &ts[&format!("{p}_norm.weight")];
                let (folded, factor) = fold_ergo_gate(&t.v, &w.v);
                out.insert(format!("{p}_residual.factor"), wide(t.shape.clone(), factor));
                out.insert(format!("{p}_norm.folded_weight"), wide(w.shape.clone(), folded));
            }
            (c, out)
        };
        merged_round_trip("ergo", cfg, &fold, 1e-4);
    }

    /// ERNIE 5.5's GGUF (`ernie5_5`), as llama.cpp's converter writes it: each layer's heads' mix held as the one matrix I + V U^T, computed and stored
    /// in f32 (the Hub's file holds these values, to 6e-8, read by range reads against the release's U and V). The file's model is the release's within
    /// f32 rounding of that matrix: the bound, 1e-4 on logits of about 1 (the measured difference is printed), the likeliest token the same. The
    /// release's drafter is not written by the converter and not read.
    #[test]
    fn an_ernie_gguf_is_the_release_with_its_heads_mix_whole() {
        let mut cfg = manifest("ernie");
        for k in ["dspark_block_size", "dspark_markov_rank", "dspark_noise_token_id", "dspark_target_layer_ids"] {
            cfg.as_object_mut().unwrap().remove(k);
        }
        // (one kv_lora_rank in the file for both sorts of layer, as the release's are)
        cfg["hybrid_mla_kv_lora_rank"] = cfg["kv_lora_rank"].clone();
        let whole = |cfg: &Value, ts: &BTreeMap<String, T>| {
            let mut c = cfg.clone();
            c["head_mix_whole"] = true.into();
            let mut out = BTreeMap::new();
            for (n, t) in ts {
                if n.ends_with("vha_postmix_V") {
                    continue;
                }
                let Some(p) = n.strip_suffix("vha_postmix_U") else {
                    out.insert(n.clone(), T { shape: t.shape.clone(), wide: t.wide, v: t.v.clone(), ints: None });
                    continue;
                };
                let (h, r) = (t.shape[0] as usize, t.shape[1] as usize);
                let m = whole_head_mix(&t.v, &ts[&format!("{p}vha_postmix_V")].v, h, r);
                out.insert(format!("{p}vha_mix"), wide(vec![h as u64, h as u64], m));
            }
            (c, out)
        };
        merged_round_trip("ernie5_5", cfg, &whole, 1e-4);
    }

    fn runtime_config(name: &str) -> Value {
        crate::runtime::reference::testing::Fixture::load(name).j["config"].clone()
    }

    #[test]
    fn a_qwen3_gguf_is_its_release() {
        let mut cfg = runtime_config("llama_model");
        cfg["model_type"] = "qwen3".into();
        cfg["architectures"] = serde_json::json!(["Qwen3ForCausalLM"]);
        cfg.as_object_mut().unwrap().remove("mlp_bias");
        cfg["rope_parameters"] = serde_json::json!({"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 4.0, "original_max_position_embeddings": 32768});
        round_trip("qwen3", cfg, &[], &[], false);
    }

    /// Qwen3's release (`a_qwen3_gguf_is_its_release`'s) and its GGUF as the converter writes it.
    fn qwen3_file(seed: u64) -> (Value, BTreeMap<String, T>, Vec<(String, Meta)>, Vec<(String, Vec<u64>, u32, Vec<f32>)>) {
        let mut cfg = runtime_config("llama_model");
        cfg["model_type"] = "qwen3".into();
        cfg["architectures"] = serde_json::json!(["Qwen3ForCausalLM"]);
        cfg.as_object_mut().unwrap().remove("mlp_bias");
        cfg["rope_parameters"] = serde_json::json!({"rope_type": "default", "rope_theta": 1000000.0});
        let ts = release(&cfg, &[], seed);
        let (meta, tensors) = convert(row("qwen3").unwrap(), &cfg, &ts, &[], false);
        (cfg, ts, meta, tensors)
    }

    /// What `GENERIC` (the row of an architecture no row names) reads of a file: its config, description and the release's tensors, or the refusal.
    fn read_generic(g: &Gguf) -> Done<(Value, Vec<Out>)> {
        let cfg = config(g, &GENERIC, &|_| None)?;
        let d = crate::runtime::describe::describe(&cfg).map_err(|e| Refusal::new(e.msg, ""))?;
        let mut outs = plan(g, &GENERIC, &cfg, &d)?;
        hold(&mut outs, &d)?;
        Ok((cfg, outs))
    }

    /// An architecture no row names is read from the shared keys and names alone: Qwen3's file read with no row (its release's model type is the
    /// architecture's name) describes as the release does, and its tensors are the release's, name for name at their shapes.
    #[test]
    fn an_architecture_with_no_row_is_read_from_the_shared_keys_and_names() {
        let (cfg, ts, meta, tensors) = qwen3_file(21);
        let g = Gguf::parse(&gguf_bytes(&meta, &tensors)).unwrap();
        let (mine, outs) = read_generic(&g).unwrap_or_else(|e| panic!("{}", e.what));
        let (a, b) = (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap());
        assert!(text(&b) == text(&a), "the description read with no row is not the release's:\n{mine:#}");
        let got: BTreeMap<&str, &Vec<u64>> = outs.iter().map(|o| (o.name.as_str(), &o.shape)).collect();
        assert_eq!(got, ts.iter().map(|(n, t)| (n.as_str(), &t.shape)).collect(), "the tensors");
        assert!(outs.iter().all(|o| o.contiguous().is_some()), "every tensor as stored");
    }

    /// An architecture no row names whose file does not align is refused naming what did not: the stored tensors no name or shape aligns, the
    /// description's tensors nothing gave and the metadata keys nothing reads. One of no family is said as such, with the keys left.
    #[test]
    fn what_does_not_align_is_named() {
        let (_, _, mut meta, mut tensors) = qwen3_file(22);
        meta.push(("qwen3.mystery_count".into(), Meta::U32(3)));
        // (a tensor the description reads, missing, and one of no shared name of a shape none of the description's has)
        tensors.retain(|t| t.0 != "blk.1.attn_k_norm.weight");
        tensors.push(("blk.0.attn_mystery.weight".into(), vec![2, 2], BF16, vec![0.0; 4]));
        let g = Gguf::parse(&gguf_bytes(&meta, &tensors)).unwrap();
        let e = read_generic(&g).err().unwrap();
        for part in [
            "blk.0.attn_mystery.weight: a tensor of the GGUF that the engine's reading of qwen3 has no name for",
            "the description's tensors no stored tensor gave: model.layers.1.self_attn.k_norm.weight",
            "the metadata keys nothing reads: ",
            "mystery_count",
        ] {
            assert!(e.what.contains(part), "{part} in: {}", e.what);
        }
        meta[0].1 = Meta::Str("olmo9".into());
        let m: Vec<(String, Meta)> = meta.iter().map(|(k, v)| (k.replace("qwen3.", "olmo9."), v.clone())).collect();
        let e = crate::gguf::read(&Gguf::parse(&gguf_bytes(&m, &tensors)).unwrap(), &|_| None).err().unwrap();
        assert!(
            e.code == crate::ui::CANNOT
                && e.what.contains("GGUF architecture olmo9: no family the engine runs has this GGUF form")
                && e.what.contains("mystery_count"),
            "{}",
            e.what
        );
    }

    /// A stored tensor whose name no table has is the description's tensor at its layer that nothing else gave and that has its shape, where one has it:
    /// a query product under a name of its own is read as the release's, a norm under one (a shape two norms of the layer have) is refused by name.
    #[test]
    fn a_stored_name_no_table_has_is_aligned_by_its_shape() {
        let (_, ts, meta, mut tensors) = qwen3_file(23);
        let at = tensors.iter().position(|t| t.0 == "blk.1.attn_q.weight").unwrap();
        tensors[at].0 = "blk.1.attn_query_in.weight".into();
        let g = Gguf::parse(&gguf_bytes(&meta, &tensors)).unwrap();
        let (_, _, outs) = crate::gguf::read(&g, &|_| None).unwrap_or_else(|e| panic!("{}", e.what));
        let q = outs.iter().find(|o| o.name == "model.layers.1.self_attn.q_proj.weight").unwrap();
        assert_eq!((g.tensors[q.src].name.as_str(), &q.shape), ("blk.1.attn_query_in.weight", &ts["model.layers.1.self_attn.q_proj.weight"].shape));
        let at = tensors.iter().position(|t| t.0 == "blk.1.attn_q_norm.weight").unwrap();
        tensors[at].0 = "blk.1.attn_q_mystery.weight".into();
        let at = tensors.iter().position(|t| t.0 == "blk.1.attn_k_norm.weight").unwrap();
        tensors[at].0 = "blk.1.attn_k_mystery.weight".into();
        let e = crate::gguf::read(&Gguf::parse(&gguf_bytes(&meta, &tensors)).unwrap(), &|_| None).err().unwrap();
        assert!(e.what.contains("attn_k_mystery.weight") && e.what.contains("attn_q_mystery.weight"), "{}", e.what);
    }

    #[test]
    fn a_llama_gguf_is_its_release() {
        let mut cfg = runtime_config("llama_model");
        cfg["rope_parameters"] = serde_json::json!({"rope_type": "default", "rope_theta": 500000.0});
        cfg["architectures"] = serde_json::json!(["LlamaForCausalLM"]);
        round_trip("llama", cfg.clone(), &[], &[], false);
        // with the queries, keys and values as one product, as the converter makes them when asked
        round_trip("llama", cfg.clone(), &[], &["blk.{L}.attn_qkv.weight"], false);
        // with a rope scaled as Llama 3's is, whose parameters the file holds only as the table they make, and linearly, which it says in words
        for scaling in [
            serde_json::json!({"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, "original_max_position_embeddings": 8192, "low_freq_factor": 1.0,
                "high_freq_factor": 4.0}),
            serde_json::json!({"rope_type": "linear", "rope_theta": 500000.0, "factor": 4.0}),
        ] {
            cfg["rope_parameters"] = scaling;
            round_trip("llama", cfg.clone(), &[], &[], false);
        }
    }

    /// Llama 3's rope scaling comes back from the table of divisors a file holds, and only from one: the releases' parameters at a head of 128 (the table
    /// of `faruk-zahiragic/Apertus-v1.5-8B-GGUF` recorded, and Llama 3.1's by the same formula), another original context, a head too short for a pair
    /// between the cuts (any context that makes its table is its rotary); a table no context makes, or of numbers that are not divisors, is refused.
    #[test]
    fn llama_3s_rope_comes_back_from_its_table() {
        for (base, pairs, factor, old) in [(500_000.0, 64, 8.0, 8192), (4e6, 64, 32.0, 8192), (1e6, 48, 4.0, 32_768), (10_000.0, 32, 2.0, 2048)] {
            assert_eq!(llama3_of(base, &llama3_table(base, pairs, factor, old)), Some((factor, old)), "{base} {pairs}");
        }
        let short = llama3_table(4e6, 4, 32.0, 65_536);
        let (factor, old) = llama3_of(4e6, &short).unwrap();
        assert_eq!(llama3_table(4e6, 4, factor, old), short);
        let mut off = llama3_table(500_000.0, 64, 8.0, 8192);
        let at = off.iter().position(|x| *x > 1.0 && *x < 8.0).unwrap();
        off[at] *= 1.001;
        for bad in [off, vec![], vec![0.5; 8], vec![1.0, 1.0, 1e30, 1e30], vec![f32::NAN; 4], vec![f32::INFINITY; 4]] {
            assert_eq!(llama3_of(500_000.0, &bad), None, "{bad:?}");
        }
        assert_eq!((llama3_of(0.0, &[1.0]), llama3_of(f64::NAN, &[1.0])), (None, None));
    }

    #[test]
    fn an_apertus_gguf_is_its_release() {
        // (the text model's config alone, as the file holds that model alone)
        let mut cfg = manifest("apertus")["text_config"].clone();
        cfg["architectures"] = serde_json::json!(["Apertus1p5TextForCausalLM"]);
        round_trip("apertus", cfg, &[], &[], false);
    }

    /// Ministral 3's retrieval text model (Nemotron 3.5 Embed's), a small random one: YaRN with its `mscale_all_dim`, the queries' scale by position and the
    /// pooling from the file. A file of the family's text model (one that says no `attention.causal`) is refused as its description is.
    #[test]
    fn a_ministral3_retrieval_gguf_is_its_release() {
        let cfg = serde_json::json!({"architectures": ["Ministral3Model"], "model_type": "ministral3", "is_causal": false, "pooling": "mean", "hidden_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 96, "vocab_size": 256,
            "hidden_act": "silu", "rms_norm_eps": 1e-5, "tie_word_embeddings": true, "max_position_embeddings": 4096, "attention_bias": false,
            "llama_4_scaling": {"beta": 0.1, "original_max_position_embeddings": 256}, "rope_parameters": {"rope_type": "yarn", "rope_theta": 1000000.0,
            "factor": 16.0, "original_max_position_embeddings": 256, "beta_fast": 32.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 1.0,
            "llama_4_scaling_beta": 0.1}});
        round_trip("mistral3", cfg, &[], &[], false);
    }

    /// Two released files' recorded headers, each held to its release's config as its own repo has it: Nemotron 3.5 Embed 1B's BF16 file (its text model
    /// alone, which the release holds in Mistral 3's wrapper) and a ModernBERT reranker's Q8_0 file. Every tensor the description reads is in the file at
    /// its shape, and past them only the reranker's score head is. Nemotron's file without its `attention.causal` is refused as a model that writes text.
    #[test]
    fn the_released_retrieval_ggufs_are_their_releases() {
        let of = |c: &Value| text(&crate::runtime::describe::describe(c).unwrap_or_else(|e| panic!("{}", e.msg)));
        let nemotron = serde_json::json!({"architectures": ["Ministral3Model"], "attention_dropout": 0.0, "bos_token_id": 1, "eos_token_id": 2,
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 2048, "initializer_range": 0.02, "intermediate_size": 6144, "is_causal": false,
            "llama_4_scaling": {"beta": 0.1, "original_max_position_embeddings": 16384}, "max_position_embeddings": 262144, "model_type": "ministral3",
            "nemo_version": "0.3.0rc0", "num_attention_heads": 24, "num_hidden_layers": 16, "num_key_value_heads": 8, "pad_token_id": 11, "pooling": "avg",
            "rms_norm_eps": 1e-05, "rope_parameters": {"apply_yarn_scaling": false, "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0,
            "llama_4_scaling_beta": 0.1, "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384, "rope_theta": 1000000.0,
            "rope_type": "yarn", "type": "yarn"}, "sliding_window": null, "tie_word_embeddings": true, "vocab_size": 131072});
        let reranker = serde_json::json!({"architectures": ["ModernBertForSequenceClassification"], "attention_bias": false, "classifier_activation": "gelu",
            "classifier_bias": false, "classifier_pooling": "mean", "global_attn_every_n_layers": 3, "hidden_activation": "gelu", "hidden_size": 384,
            "id2label": {"0": "LABEL_0"}, "intermediate_size": 1152, "layer_norm_eps": 1e-05, "local_attention": 128, "max_position_embeddings": 8192,
            "mlp_bias": false, "model_type": "modernbert", "norm_bias": false, "norm_eps": 1e-05, "num_attention_heads": 6, "num_hidden_layers": 22,
            "rope_parameters": {"full_attention": {"rope_theta": 160000, "rope_type": "default"}, "sliding_attention": {"rope_theta": 160000,
            "rope_type": "default"}}, "tie_word_embeddings": true, "vocab_size": 256000});
        for (file, family, release, head) in [
            ("nemotron-3.5-embed-1B-bf16", "Ministral 3 (retrieval)", &nemotron, &[][..]),
            (
                "multilingual-reranker-small-v1.2-Q8_0",
                "ModernBERT (a classifier)",
                &reranker,
                &["classifier.bias", "classifier.weight", "head.dense.weight", "head.norm.weight"][..],
            ),
        ] {
            let mut g = recorded_gguf(file);
            let (row, mine, outs) = crate::gguf::read(&g, &|_| None).unwrap_or_else(|e| panic!("{file}: {}", e.what));
            assert_eq!((row.family, row.merged), (family, ""), "{file}");
            assert_eq!(of(&mine), of(release), "{file}");
            assert_eq!(runs_as(&mine), runs_as(release), "{file}");
            let d = crate::runtime::describe::describe(&mine).unwrap();
            let table = crate::sizes::Table::from_gguf(&outs);
            let mut have: BTreeMap<&str, Vec<u64>> = table.rows.iter().map(|r| (r.name.as_str(), r.shape.clone())).collect();
            for n in d.names() {
                let want: Vec<u64> = d.shapes[&n].iter().map(|&x| x as u64).collect();
                assert_eq!(have.remove(n.as_str()), Some(want), "{file}: {n}");
            }
            assert_eq!(have.keys().copied().collect::<Vec<_>>(), head, "{file}");
            if head.is_empty() {
                assert_eq!((&mine["pooling"], &mine["llama_4_scaling"]), (&Value::from("mean"), &release["llama_4_scaling"]));
                g.meta.retain(|(k, _)| k != "mistral3.attention.causal");
                let e = crate::gguf::read(&g, &|_| None).err().map(|e| e.what).unwrap_or_default();
                assert!(e.contains(crate::runtime::describe::MINISTRAL3_TEXT_NOT_READ), "{e}");
            } else {
                assert_eq!((&mine["classifier_pooling"], &mine["classifier_activation"]), (&Value::from("mean"), &Value::from("gelu")));
                assert_eq!(mine["id2label"], release["id2label"]);
            }
        }
    }

    /// ModernBERT, a small random one of each class: with a classifier, whose head's tensors and settings are in the file, and its encoder alone.
    #[test]
    fn a_modernbert_gguf_is_its_release() {
        let mut cfg = serde_json::json!({"architectures": ["ModernBertForSequenceClassification"], "model_type": "modernbert", "hidden_size": 64,
            "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 96, "vocab_size": 256, "norm_eps": 1e-5, "tie_word_embeddings": true,
            "max_position_embeddings": 4096, "local_attention": 16, "global_attn_every_n_layers": 3, "global_rope_theta": 160000.0,
            "local_rope_theta": 10000.0, "hidden_activation": "gelu", "classifier_pooling": "mean", "classifier_activation": "gelu",
            "id2label": {"0": "LABEL_0"}});
        round_trip("modern-bert", cfg.clone(), &[], &[], false);
        cfg["architectures"] = serde_json::json!(["ModernBertModel"]);
        cfg["pooling"] = "cls".into();
        round_trip("modern-bert", cfg, &[], &[], false);
    }

    /// Apertus 1.5 8B's GGUF (`faruk-zahiragic/Apertus-v1.5-8B-GGUF`), its header recorded: the release's text model as its 8B config describes it, the
    /// rope's scaling from the table and the head's rows from the file, every tensor the description reads there at its shape. A list of the activation's
    /// numbers that is not one a layer is refused.
    #[test]
    fn the_released_apertus_gguf_is_its_release() {
        let (g, record) = recorded_gguf_with("apertus-v1.5-8b-Q4_K_M");
        let read = |g: &Gguf| crate::gguf::read(g, &|t| Gguf::recorded_values(&record, &t.name));
        let (row, mine, outs) = read(&g).unwrap_or_else(|e| panic!("{}", e.what));
        assert_eq!((row.family, row.merged), ("Apertus 1.5", ""));
        // (the release's three ends: the text's, a turn's and a message's that calls a tool)
        let ends: Value = serde_json::from_str(&crate::gguf::generation_json(&g)).unwrap();
        assert_eq!(ends["eos_token_id"], serde_json::json!([2, 68, 72]));
        let release: Value = serde_json::from_str(include_str!("../tests/fixtures/apertus1p5_config.json")).unwrap();
        let of = |c: &Value| text(&crate::runtime::describe::describe(c).unwrap_or_else(|e| panic!("{}", e.msg)));
        assert_eq!(of(&mine), of(&release["text_config"]));
        let d = crate::runtime::describe::describe(&mine).unwrap();
        let table = crate::sizes::Table::from_gguf(&outs);
        let have: BTreeMap<&str, Vec<u64>> = table.rows.iter().map(|r| (r.name.as_str(), r.shape.clone())).collect();
        let names = d.names();
        let want: BTreeMap<&str, Vec<u64>> = names.iter().map(|n| (n.as_str(), d.shapes[n].iter().map(|&x| x as u64).collect())).collect();
        assert_eq!(have, want);
        let mut short = g;
        for (_, v) in short.meta.iter_mut().filter(|(k, _)| k == "xielu.beta") {
            if let M::Array(a) = v {
                a.pop();
            }
        }
        let e = read(&short).err().unwrap();
        assert!(e.what.contains("xielu.beta: 31 values"), "{}", e.what);
    }

    #[test]
    fn a_gemma4_gguf_is_its_release() {
        // (the release's keys for the global layers' head and KV heads, where transformers writes `per_layer_config`: the same description)
        let mut cfg = runtime_config("gemma4_model");
        let per = cfg.as_object_mut().unwrap().remove("per_layer_config").unwrap();
        cfg["global_head_dim"] = per["1"]["head_dim"].clone();
        cfg["num_global_key_value_heads"] = per["1"]["num_key_value_heads"].clone();
        cfg["architectures"] = serde_json::json!(["Gemma4ForCausalLM"]);
        let was = runtime_config("gemma4_model");
        assert_eq!(text(&crate::runtime::describe::describe(&cfg).unwrap()), text(&crate::runtime::describe::describe(&was).unwrap()));
        round_trip("gemma4", cfg, &[], &[], false);
    }

    /// Gemma 4's two smallest sizes, a small random one of each shape: the inputs a layer reads by token from a table of its own, the last layers on earlier ones' keys and values, and
    /// (E2B's) their MLPs twice as wide with one key-value head, or (E4B's) one width with two.
    #[test]
    fn a_small_gemma4_gguf_with_per_layer_inputs_is_its_release() {
        for wide in [true, false] {
            let kinds: Vec<&str> = (0..6).map(|l| if l % 3 == 2 { "full_attention" } else { "sliding_attention" }).collect();
            let cfg = serde_json::json!({"architectures": ["Gemma4ForCausalLM"], "model_type": "gemma4_text", "hidden_size": 64, "num_hidden_layers": 6,
                "num_attention_heads": 2, "num_key_value_heads": if wide { 1 } else { 2 }, "head_dim": 32, "global_head_dim": 64, "intermediate_size": 64, "vocab_size": 256,
                "rms_norm_eps": 1e-6, "sliding_window": 512, "layer_types": kinds, "num_kv_shared_layers": 3, "use_double_wide_mlp": wide, "attention_k_eq_v": false,
                "hidden_size_per_layer_input": 16, "vocab_size_per_layer_input": 256, "max_position_embeddings": 4096, "hidden_activation": "gelu_pytorch_tanh",
                "attention_bias": false, "enable_moe_block": false, "final_logit_softcapping": 30.0, "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "partial_rotary_factor": 0.25, "rope_type": "proportional"}}});
            let d = crate::runtime::describe::describe(&cfg).unwrap();
            assert!(d.desc.embed.per_layer.is_some_and(|p| p.own) && d.desc.blocks.len() == 18);
            round_trip("gemma4", cfg, &[], &[], false);
        }
    }

    /// ggml-org's GGUF of Gemma 4 E4B, its header recorded: it describes as the release's recorded config does, and every tensor the description reads is in it at the release's shape, the per-layer table
    /// quantized as stored; the keys, values and key norms the file holds for the layers on another's keys are left out.
    #[test]
    fn the_released_gemma4_e4b_gguf_is_its_release() {
        let (g, record) = recorded_gguf_with("gemma-4-E4B-it-Q4_0");
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{}", e.what));
        assert_eq!(row.family, "Gemma 4");
        let d = crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{}", e.msg));
        let release: Value = serde_json::from_str(include_str!("../tests/fixtures/headers/gemma-4-E4B-it.json")).unwrap();
        let r = crate::runtime::describe::describe(&serde_json::from_str(release["config"].as_str().unwrap()).unwrap()).unwrap();
        assert_eq!(format!("{:?}", d.desc), format!("{:?}", r.desc));
        let table = crate::sizes::Table::from_gguf(&outs);
        let shapes: BTreeMap<&str, &Vec<u64>> = table.rows.iter().map(|r| (r.name.as_str(), &r.shape)).collect();
        for n in d.names() {
            let want: Vec<u64> = d.shapes[&n].iter().map(|&x| x as u64).collect();
            assert_eq!(shapes.get(n.as_str()), Some(&&want), "{n}");
        }
        assert_eq!(shapes.len(), d.names().len());
        let t = g.tensor("per_layer_token_embd.weight").expect("the table");
        assert!(crate::gguf_quant::block(t.ty).is_some(), "{}", t.type_name());
    }

    /// EmbeddingGemma 2's text encoder, a small random one: the config the file's metadata makes describes as the release's wrapper does, and its tensors
    /// are the release's, the projection after the final norm among them (which the description leaves to the embedding path).
    #[test]
    fn an_embeddinggemma2_gguf_is_its_release() {
        let text_config = serde_json::json!({"model_type": "embedding_gemma2_text", "hidden_size": 64, "num_hidden_layers": 3, "num_attention_heads": 2,
            "num_key_value_heads": 2, "head_dim": 32, "per_layer_config": {"2": {"head_dim": 64, "num_key_value_heads": 1}}, "intermediate_size": 64,
            "vocab_size": 256, "rms_norm_eps": 1e-6, "sliding_window": 512, "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "hidden_size_per_layer_input": 16, "embedding_dim": 48, "max_position_embeddings": 4096, "hidden_activation": "gelu_pytorch_tanh",
            "attention_bias": false, "rope_parameters": {"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
            "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"}}});
        let release = serde_json::json!({"architectures": ["EmbeddingGemma2Model"], "model_type": "embedding_gemma2", "text_config": text_config});
        // (the text model's config alone, with the global layers' heads under the keys the file gives and the pooling, which the release says in a file of its own)
        let mut cfg = text_config.clone();
        let per = cfg.as_object_mut().unwrap().remove("per_layer_config").unwrap();
        cfg["global_head_dim"] = per["2"]["head_dim"].clone();
        cfg["num_global_key_value_heads"] = per["2"]["num_key_value_heads"].clone();
        cfg["architectures"] = serde_json::json!(["EmbeddingGemma2Model"]);
        cfg["pooling"] = "mean".into();
        assert_eq!(text(&crate::runtime::describe::describe(&cfg).unwrap()), text(&crate::runtime::describe::describe(&release).unwrap()));
        round_trip("gemma-embedding2", cfg, &[], &[], false);
    }

    /// ggml-org's EmbeddingGemma 2 GGUF, its header recorded: the release's text encoder as `google/embeddinggemma-2`'s config describes it, its pooling
    /// and its projection's width from the file, and its projection under the release's name at the release's shape.
    #[test]
    fn the_released_embeddinggemma2_gguf_is_its_release() {
        let (g, record) = recorded_gguf_with("embeddinggemma-2-BF16");
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{}", e.what));
        assert_eq!((row.family, row.merged), ("EmbeddingGemma 2", ""));
        for (k, v) in [("sliding_window", 512), ("embedding_dim", 768), ("hidden_size_per_layer_input", 512), ("num_kv_shared_layers", 0)] {
            assert_eq!(mine[k], v, "{k}");
        }
        assert_eq!((&mine["pooling"], &mine["model_type"]), (&Value::from("mean"), &Value::from("embedding_gemma2_text")));
        let d = crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{}", e.msg));
        let table = crate::sizes::Table::from_gguf(&outs);
        let shapes: BTreeMap<&str, &Vec<u64>> = table.rows.iter().map(|r| (r.name.as_str(), &r.shape)).collect();
        assert_eq!(shapes.get("language_model.embedding_projection.weight"), Some(&&vec![768, 512]));
        // (every tensor the description reads is in the file at its shape, and nothing else but the projection)
        let read: std::collections::BTreeSet<String> = d.names().into_iter().collect();
        for n in &read {
            let want: Vec<u64> = d.shapes[n].iter().map(|&x| x as u64).collect();
            assert_eq!(shapes.get(n.as_str()), Some(&&want), "{n}");
        }
        assert_eq!(shapes.len(), read.len() + 1);
    }

    /// The Qwen3.5 layout's configs as the release's text models have them: the M-RoPE sections, which the converter writes whether a config gives them or
    /// not (llama.cpp's default, the releases' [11, 11, 10]).
    fn qwen35(name: &str) -> Value {
        let mut cfg = runtime_config(name);
        cfg["rope_parameters"]["mrope_section"] = serde_json::json!([11, 11, 10]);
        cfg["rope_parameters"]["mrope_interleaved"] = true.into();
        cfg.as_object_mut().unwrap().remove("partial_rotary_factor");
        cfg
    }

    #[test]
    fn a_qwen35_gguf_is_its_release_its_decay_within_an_ulp() {
        let mut cfg = qwen35("qwen38_model");
        cfg["architectures"] = serde_json::json!(["Qwen3_5ForCausalLM"]);
        let wide = ["A_log", "linear_attn.norm.weight"];
        let merged = ["blk.{L}.attn_qkv_gate.weight", "blk.{L}.ssm_beta_alpha.weight"];
        // (unmerged, as the converter leaves a quantized checkpoint's)
        round_trip("qwen35", cfg.clone(), &wide, &[], false);
        // (with a draft layer, which the converter counts with the layers)
        cfg["mtp_num_hidden_layers"] = 1.into();
        round_trip("qwen35", cfg, &wide, &merged, true);
    }

    #[test]
    fn a_qwen35moe_gguf_is_its_release() {
        let mut cfg = qwen35("qwen38_moe_model");
        cfg["architectures"] = serde_json::json!(["Qwen3_5MoeForCausalLM"]);
        let wide = ["A_log", "linear_attn.norm.weight"];
        // (the experts' gate and up products as one, as the converter makes them when asked)
        round_trip("qwen35moe", cfg.clone(), &wide, &["blk.{L}.ffn_gate_up_exps.weight"], false);
        cfg["mtp_num_hidden_layers"] = 1.into();
        round_trip("qwen35moe", cfg, &wide, &["blk.{L}.attn_qkv_gate.weight", "blk.{L}.ssm_beta_alpha.weight"], true);
    }

    /// Qwen 4's GGUF (`qwen4exp`) of a small random model of Qwen3.8-Flash-Next's tiny shape, under the preview's class and the release's (Qwen4's, told by
    /// the tokenizer's name the converter writes): its n-gram table one tensor of the shards' rows and its hash constants lists of the metadata, the
    /// indexer's product and the experts' gate and up products stored as two each, the norms as 1 + w; then with the residuals' mixing and injection
    /// merged and the linear attention's products merged, as the converter merges them for a 16-bit checkpoint. The base and padding of the n-gram tables
    /// are read back from the tables (the release's base, 1,000; a padding of 512 where the release says 128, the same rows). The decays are values the
    /// converter's -exp and the reading's logarithm give back as they are (`round_trip_at`'s `exact_logs`), and the logits are then the same bit for bit:
    /// with a decay read back within an ulp, this tiny model's logits move by up to 7e-3 at a largest logit of 9.3, past the other rows' bound of 1e-4.
    #[test]
    fn a_qwen4_gguf_is_its_release() {
        let mut cfg = manifest("qwen4x");
        // (the indexed layers as the converter reads them, and as the releases' configs spell them: `full_attention`)
        for t in cfg["text_config"]["layer_types"].as_array_mut().unwrap() {
            if t == "indexed_attention" {
                *t = "full_attention".into();
            }
        }
        let wide = ["A_log"];
        round_trip_at("qwen4exp", cfg.clone(), &wide, &[], false, &|_| None, true);
        cfg["architectures"] = serde_json::json!(["Qwen4MoeForConditionalGeneration"]);
        cfg["model_type"] = "qwen4_moe".into();
        cfg["text_config"]["model_type"] = "qwen4_moe_text".into();
        let merged =
            ["blk.{L}.attn_qkv_gate.weight", "blk.{L}.ssm_beta_alpha.weight", "blk.{L}.hc_attn_down_inject.weight", "blk.{L}.hc_ffn_down_inject.weight"];
        round_trip_at("qwen4exp", cfg.clone(), &wide, &merged, false, &|_| None, true);
        // (with its draft head, the block after the last: read as the release's `mtp.`)
        cfg["text_config"]["mtp_num_hidden_layers"] = 1.into();
        assert!(crate::runtime::describe::describe(&cfg).unwrap().names().iter().any(|n| n == "mtp.fc_hidden.weight"));
        round_trip_at("qwen4exp", cfg, &wide, &merged, false, &|_| None, true);
    }

    /// The front of Qwen 4's draft layer as the published files hold it: its two products side by side in one matrix of blocks. Each is read from its own half of every row, the first from the first; and a file that
    /// counts no draft layer has a model without a draft head.
    #[test]
    fn a_qwen4_ggufs_draft_front_is_read_from_its_blocks() {
        let mut cfg = manifest("qwen4x");
        for t in cfg["text_config"]["layer_types"].as_array_mut().unwrap() {
            if t == "indexed_attention" {
                *t = "full_attention".into();
            }
        }
        cfg["text_config"]["mtp_num_hidden_layers"] = 1.into();
        let row = row("qwen4exp").unwrap();
        let ts = release(&cfg, &["A_log"], 0x5eed_0031);
        let (meta, mut tensors) = convert(row, &cfg, &ts, &[], false);
        let front = tensors.iter_mut().find(|t| t.0.ends_with(".nextn.eh_proj.weight")).unwrap();
        assert_eq!(front.1[1], 2 * front.1[0]);
        front.2 = crate::gguf_quant::Q8_0;
        let dir = temp("qwen4exp-front");
        let file = dir.join("front.gguf");
        std::fs::write(&file, gguf_bytes(&meta, &tensors)).unwrap();
        let out = crate::gguf::materialize(&file, &dir.join("cache"), &|_| {}).unwrap_or_else(|e| panic!("{e}"));
        crate::gguf_served::tests::held_to_the_whole(&out);
        let ck = glyd_gpu::safetensors::Checkpoint::open(&out).unwrap();
        let read = ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"].map(|n| crate::formats::tensor(&ck, n).unwrap().1);
        for (n, got) in ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"].iter().zip(&read) {
            assert!(got.len() == ts[*n].v.len() && got.iter().zip(&ts[*n].v).all(|(g, x)| *g == f32::from(q8(*x)) / 256.0), "{n}");
        }
        assert!(read[0] != read[1], "the two halves are told apart");
        // (no draft layer counted, and none there)
        let bare: Vec<_> = tensors.into_iter().filter(|t| !t.0.starts_with(&format!("blk.{}.", cu(&cfg, "num_hidden_layers")))).collect();
        let meta: Vec<_> = meta
            .into_iter()
            .filter(|m| !m.0.ends_with("nextn_predict_layers"))
            .map(|(k, v)| match v {
                Meta::U32(n) if k.ends_with(".block_count") => (k, Meta::U32(n - 1)),
                v => (k, v),
            })
            .collect();
        let (_, mine, outs) =
            crate::gguf::read(&Gguf::parse(&gguf_bytes(&meta, &bare)).unwrap(), &|t| bare.iter().find(|x| x.0 == t.name).map(|x| x.3.clone()))
                .unwrap_or_else(|e| panic!("{}", e.what));
        assert!(crate::runtime::describe::describe(&mine).unwrap().desc.mtp.is_empty() && !outs.iter().any(|o| o.name.starts_with("mtp.")));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A positive number as a half-precision one, cut toward nought; below the smallest normal one in steps of 2^-24.
    fn half_of(x: f32) -> u16 {
        let (b, e) = (x.to_bits(), (x.to_bits() >> 23) as i32 - 112);
        if e <= 0 {
            (x * 16_777_216.0) as u16
        } else {
            ((e.min(30) as u32) << 10 | (b >> 13) & 0x3ff) as u16
        }
    }

    /// The GGUF that llama.cpp's converter makes of the Qwen 4 model in GLYD_TEST_GGUF_MODEL (a small random one, in 16 bits), written to GLYD_TEST_GGUF_OUT for a run by hand; with GLYD_TEST_GGUF_Q8=1
    /// its matrices whose rows are whole blocks as Q8_0.
    #[test]
    #[ignore = "needs GLYD_TEST_GGUF_MODEL and GLYD_TEST_GGUF_OUT"]
    fn a_qwen4_gguf_written_for_a_run() {
        let var = |n: &str| std::env::var(n).unwrap_or_else(|_| panic!("{n}"));
        let dir = PathBuf::from(var("GLYD_TEST_GGUF_MODEL"));
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).unwrap()).unwrap();
        let ck = glyd_gpu::safetensors::Checkpoint::open(&dir).unwrap();
        let mut ts: BTreeMap<String, T> = BTreeMap::new();
        for n in ck.names().filter(|n| !n.starts_with("model.visual.")) {
            let info = ck.get(n).unwrap().1.clone();
            let ints = (info.dtype == "I64").then(|| ck.read(n).unwrap().chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect());
            let v = if ints.is_some() { Vec::new() } else { crate::formats::tensor(&ck, n).unwrap().1 };
            ts.insert(n.to_string(), T { shape: info.shape.clone(), wide: info.dtype == "F32", v, ints });
        }
        // (a fault to compare with: the front's two products in each other's place)
        if std::env::var("GLYD_TEST_GGUF_TURNED").is_ok_and(|v| v == "1") {
            let [a, b] = ["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"].map(|n| ts.remove(n).unwrap());
            ts.extend([("mtp.fc_embedding.weight".to_string(), b), ("mtp.fc_hidden.weight".to_string(), a)]);
        }
        let (meta, mut tensors) = convert(row("qwen4exp").unwrap(), &cfg, &ts, &[], false);
        if std::env::var("GLYD_TEST_GGUF_Q8").is_ok_and(|v| v == "1") {
            tensors.iter_mut().filter(|t| t.2 == BF16 && t.1.len() >= 2 && t.1.last().is_some_and(|c| c % 32 == 0)).for_each(|t| t.2 = crate::gguf_quant::Q8_0);
        }
        let mut bytes = gguf_bytes(&meta, &tensors);
        // (a block's own scale, as llama.cpp's quantizer has it: its largest value 127; the other tests' one scale for all would leave little of a small matrix)
        let g = Gguf::parse(&bytes).unwrap();
        for (t, (_, _, _, v)) in g.tensors.iter().zip(&tensors).filter(|(t, _)| t.ty == crate::gguf_quant::Q8_0) {
            let mut at = (g.data_offset + t.offset) as usize;
            for block in v.chunks_exact(32) {
                let scale = block.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0;
                let half = half_of(scale);
                let used = crate::gguf::f16_to_f32(half);
                bytes[at..at + 2].copy_from_slice(&half.to_le_bytes());
                for (i, x) in block.iter().enumerate() {
                    bytes[at + 2 + i] = if used > 0.0 { (x / used).round().clamp(-127.0, 127.0) as i8 as u8 } else { 0 };
                }
                at += 34;
            }
        }
        std::fs::write(var("GLYD_TEST_GGUF_OUT"), bytes).unwrap();
    }

    /// A tiny random model's config (tests/fixtures/NAME_tiny_manifest.json: a release's config cut down).
    fn manifest(name: &str) -> Value {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}_tiny_manifest.json"));
        let m: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        match &m["config"] {
            Value::String(t) => serde_json::from_str(t).unwrap(),
            c => c.clone(),
        }
    }

    /// A real file's header on record (tests/fixtures/gguf/NAME.json: `Gguf::record`, its metadata and tensor table as the file holds them, no weights).
    fn recorded_gguf(name: &str) -> Gguf {
        recorded_gguf_with(name).0
    }

    /// The header and the record itself (the values it keeps of the tensors a config is read from: `Gguf::recorded_values`).
    fn recorded_gguf_with(name: &str) -> (Gguf, Value) {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/gguf/{name}.json"));
        let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        (Gguf::from_record(&v).unwrap_or_else(|e| panic!("{name}: {e}")), v)
    }

    /// A released GGUF's recorded header read by its family's row, against the recorded header of the release it was converted from
    /// (tests/fixtures/headers/RELEASE.json): the config its metadata makes describes as the release's config does, runs under the same row of the
    /// support table, and its tensors are the release's, name for name at their shapes. The round trips above write a file by this table's own idea of
    /// the converter; this is the converter's own file.
    fn a_recorded_gguf_is_its_release(gguf: &str, release: &str, family: &str) {
        a_recorded_gguf_is_its_release_but(gguf, release, family, &|_| {});
    }

    /// `a_recorded_gguf_is_its_release`, the release's config first changed by `change` where the file says another value of a key (and the run follows
    /// the file).
    fn a_recorded_gguf_is_its_release_but(gguf: &str, release: &str, family: &str, change: &dyn Fn(&mut Value)) {
        a_recorded_gguf_is_its_release_less(gguf, release, family, change, &|_| false);
    }

    /// `a_recorded_gguf_is_its_release_but`, the release's tensors that `left` names not in the file (its draft layers, its vision tower), as the
    /// converter leaves them.
    fn a_recorded_gguf_is_its_release_less(gguf: &str, release: &str, family: &str, change: &dyn Fn(&mut Value), left: &dyn Fn(&str) -> bool) {
        let (g, record) = recorded_gguf_with(gguf);
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{gguf}: {}", e.what));
        assert_eq!(row.family, family, "{gguf}");
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/headers/{release}.json"));
        let h: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let mut cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        change(&mut cfg);
        let (a, b) =
            (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{gguf}: {}", e.msg)));
        assert!(text(&b) == text(&a), "{gguf}: the GGUF's description is not the release's:\n{mine:#}");
        assert_eq!(runs_as(&mine), runs_as(&cfg), "{gguf}");
        let release = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let of = |t: &crate::sizes::Table| t.rows.iter().map(|r| (r.name.clone(), r.shape.clone())).collect::<BTreeMap<_, _>>();
        let mut want = of(&release);
        want.retain(|n, _| !left(n));
        assert_eq!(of(&crate::sizes::Table::from_gguf(&outs)), want, "{gguf}: the tensors");
    }

    /// A released GGUF in a converter's merged form (`Row::merged`), its recorded header read by its family's row, against the recorded header of the
    /// release: the config its metadata makes describes as the release's config in that form does (`change`: the key the reading writes, and what the
    /// file does not hold), it runs under the same row of the support table, and its tensors are the release's as `rename` makes them of that form,
    /// name for name at their shapes.
    #[allow(clippy::type_complexity)]
    fn a_recorded_gguf_is_its_merged_release(
        gguf: &str,
        release: &str,
        family: &str,
        change: &dyn Fn(&mut Value),
        rename: &dyn Fn(BTreeMap<String, Vec<u64>>) -> BTreeMap<String, Vec<u64>>,
    ) {
        let (g, record) = recorded_gguf_with(gguf);
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{gguf}: {}", e.what));
        assert_eq!(row.family, family, "{gguf}");
        assert!(!row.merged.is_empty(), "{gguf}");
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/headers/{release}.json"));
        let h: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let mut cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        change(&mut cfg);
        let (a, b) =
            (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{gguf}: {}", e.msg)));
        assert!(text(&b) == text(&a), "{gguf}: the GGUF's description is not the release's merged form's:\n{mine:#}");
        assert_eq!(runs_as(&mine), runs_as(&cfg), "{gguf}");
        let table = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let of = |t: &crate::sizes::Table| t.rows.iter().map(|r| (r.name.clone(), r.shape.clone())).collect::<BTreeMap<_, _>>();
        assert_eq!(of(&crate::sizes::Table::from_gguf(&outs)), rename(of(&table)), "{gguf}: the tensors");
    }

    /// ggml-org's Ergo GGUF (MXFP4, seven parts, made by llama.cpp's converter from the MXFP4 release), its header recorded: read as the bf16 release
    /// in the converter's merged form (each residual gate folded into the norm after its block: `residual_gates_folded`), every tensor the release's at
    /// its shape but the two a block the fold replaces (the folded weight of the norm after it and the residual's factor, at the release's shapes), its
    /// routed experts' MXFP4 stacks each turned back to the release's [in, out].
    #[test]
    fn the_released_ergo_gguf_is_its_release_folded() {
        let fold = |c: &mut Value| c["residual_gates_folded"] = true.into();
        let rename = |t: BTreeMap<String, Vec<u64>>| -> BTreeMap<String, Vec<u64>> {
            t.into_iter()
                .map(|(n, s)| match (n.strip_suffix("_residual.scale"), n.strip_suffix("_norm.weight")) {
                    (Some(p), _) => (format!("{p}_residual.factor"), s),
                    (_, Some(p)) if p.ends_with(".post_attention") || p.ends_with(".post_ffn") => (format!("{p}_norm.folded_weight"), s),
                    _ => (n, s),
                })
                .collect()
        };
        a_recorded_gguf_is_its_merged_release("Ergo-MXFP4", "Ergo-bf16", "Ergo", &fold, &rename);
        // (DevQuasar's Q2_K file, made by the same converter from the bf16 release: its experts Q2_K and Q3_K, read the same)
        a_recorded_gguf_is_its_merged_release("Ergo-bf16-Q2_K", "Ergo-bf16", "Ergo", &fold, &rename);
    }

    /// Xylolabs' ERNIE 5.5 GGUF (Q2_K, five parts), its header recorded: read as the release in the converter's merged form (each layer's heads' mix
    /// held whole, I + V U^T: `head_mix_whole`), every tensor of the release's text model at its shape but each layer's U and V, which are one matrix of
    /// the heads by the heads; the release's drafter, which the file does not hold, is not read.
    #[test]
    fn the_released_ernie_gguf_is_its_release_with_its_heads_mix_whole() {
        let whole = |c: &mut Value| {
            for k in ["dspark_block_size", "dspark_markov_rank", "dspark_noise_token_id", "dspark_target_layer_ids"] {
                c.as_object_mut().unwrap().remove(k);
            }
            c["head_mix_whole"] = true.into();
        };
        let rename = |t: BTreeMap<String, Vec<u64>>| -> BTreeMap<String, Vec<u64>> {
            let heads = |s: &[u64]| vec![s[0], s[0]];
            t.into_iter()
                .filter(|(n, _)| !n.starts_with("model.mtp.") && !n.ends_with("vha_postmix_V"))
                .map(|(n, s)| match n.strip_suffix("vha_postmix_U") {
                    Some(p) => (format!("{p}vha_mix"), heads(&s)),
                    None => (n, s),
                })
                .collect()
        };
        a_recorded_gguf_is_its_merged_release("ERNIE-5.5-Flash-Preview-Q2_K", "ERNIE-5.5-Flash-Preview-BF16", "ERNIE 5.5", &whole, &rename);
    }

    #[test]
    fn the_released_granite_gguf_is_its_release() {
        a_recorded_gguf_is_its_release("granite-4.2-3b-bf16", "granite-4.2-3b", "Granite");
    }

    #[test]
    fn the_released_lfm3_gguf_is_its_release() {
        a_recorded_gguf_is_its_release("LFM3-1.7B-BF16", "LFM3-1.7B", "LFM");
    }

    /// Aion 1.0 Instruct's GGUF in BF16, against the release's header.
    #[test]
    fn the_released_aion_gguf_is_its_release() {
        a_recorded_gguf_is_its_release("Aion-1.0-Instruct-2.3B-BF16", "Aion-1.0-Instruct-2.3B", "Aion");
    }

    /// Dory 1.0's GGUF (its maker's Q5_K_M file), against the release's header: the same description and tensors but for the recurrent loops, which the
    /// file counts 4 (its converter's own default; its card runs it with the release's 2 by overriding the key in llama.cpp).
    #[test]
    fn the_released_dory_gguf_is_its_release_with_its_own_loops() {
        a_recorded_gguf_is_its_release_but("NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M", "NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", "Dory", &|c| {
            assert_eq!(c["n_recurrent_loops"], 2);
            c["n_recurrent_loops"] = 4.into();
        });
    }

    /// A released Qwen 4 GGUF's recorded header against its release's config (`cfg`) and tensors (`release`, name and shape): the file's description is
    /// the release's text model's, with its draft head where the file holds one (it holds no tower, which is a file of its own), it runs under the release's
    /// row of the support table, and its tensors are the release's text model's and its draft head's, name for name at their shapes.
    fn a_recorded_qwen4_gguf_is_its_release(gguf: &str, mut cfg: Value, release: BTreeMap<String, Vec<u64>>) {
        let (g, record) = recorded_gguf_with(gguf);
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{gguf}: {}", e.what));
        assert_eq!(row.family, "Qwen 4", "{gguf}");
        let o = cfg.as_object_mut().unwrap();
        o.remove("vision_config");
        let head = g.u64("qwen4exp.nextn_predict_layers").unwrap_or(0) > 0;
        let tc = o["text_config"].as_object_mut().unwrap();
        for k in ["mtp", "mtp_num_hidden_layers"].iter().filter(|_| !head) {
            tc.remove(*k);
        }
        let (a, b) =
            (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{gguf}: {}", e.msg)));
        assert!(text(&b) == text(&a), "{gguf}: the GGUF's description is not the release's:\n{mine:#}");
        assert_eq!(runs_as(&mine), runs_as(&cfg), "{gguf}");
        let want: BTreeMap<String, Vec<u64>> =
            release.into_iter().filter(|(n, _)| (head || !n.starts_with("mtp.")) && !n.starts_with("model.visual.")).collect();
        assert_eq!(want.keys().filter(|n| n.starts_with("mtp.")).count(), if head { 31 } else { 0 }, "{gguf}: the draft head");
        let got: BTreeMap<String, Vec<u64>> = outs.iter().map(|o| (o.name.clone(), o.shape.clone())).collect();
        assert_eq!(got.len(), want.len(), "{gguf}: the tensors");
        assert_eq!(got, want, "{gguf}: the tensors");
    }

    /// Qwen4's GGUF in BF16 (its three parts recorded as one table), against the release's header: 912 tensors of the file, 539 groups of the release.
    #[test]
    fn the_released_qwen4_gguf_is_its_release() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/Qwen4-35B-A3B.json");
        let h: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let release = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap()).rows.into_iter().map(|r| (r.name, r.shape)).collect();
        a_recorded_qwen4_gguf_is_its_release("Qwen4-35B-A3B-BF16", cfg, release);
    }

    /// Qwen3.8-Flash-Next's GGUF in BF16 (its eight parts recorded as one table; the file holds no draft layer, which is a file of its own), against the
    /// release's config and tensor list.
    #[test]
    fn the_released_qwen38_flash_next_gguf_is_its_release() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let cfg: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("qwen4x_config.json")).unwrap()).unwrap();
        let t: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("qwen4x_tensors.json")).unwrap()).unwrap();
        let release = t["tensors"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(n, v)| (n.clone(), v[1].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect()))
            .collect();
        a_recorded_qwen4_gguf_is_its_release("Qwen3.8-Flash-Next-BF16", cfg, release);
    }

    /// AliceAI (`alice_ai`), round the converter and back: the norms before each part, the attention's queries' and keys' and the final norm stored as
    /// 1 + w, the depth mix's scores and the shared expert's gate as vectors, the delta attention's convolutions squeezed.
    #[test]
    fn an_aliceai_gguf_is_its_release() {
        round_trip("alice_ai", manifest("alice"), &[], &[], false);
    }

    /// robolamp's AliceAI Foundation 80B-A3B Base GGUF in BF16 (its four parts recorded as one table), against the release's header: the config the
    /// file makes describes as the release's (its draft layer counted, as the file counts it), it runs under the same support row, and its tensors are
    /// the release's but for the draft layer's (`mtp.`), which the description leaves by name and the reading does not write.
    #[test]
    fn the_released_aliceai_gguf_is_its_release() {
        let (g, record) = recorded_gguf_with("AliceAI-Foundation-80B-A3B-Base-BF16");
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{}", e.what));
        assert_eq!(row.family, "AliceAI");
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/AliceAI-Foundation-80B-A3B-Base.json");
        let h: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        let (a, b) = (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{}", e.msg)));
        assert!(text(&b) == text(&a), "the GGUF's description is not the release's:\n{mine:#}");
        assert_eq!(runs_as(&mine), runs_as(&cfg));
        let release = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let want: BTreeMap<String, Vec<u64>> = release.rows.iter().filter(|r| !r.name.starts_with("mtp.")).map(|r| (r.name.clone(), r.shape.clone())).collect();
        let got: BTreeMap<String, Vec<u64>> = outs.iter().map(|o| (o.name.clone(), o.shape.clone())).collect();
        assert_eq!(got.len(), 1287, "the file's 1,307 tensors, the draft layer's 20 left");
        assert_eq!(got, want, "the tensors");
    }

    /// The tensors Inkling 2's release keeps in f32 (a model of `cfg`): its depth mix's queries, the loop's cross-pass queries and the choice biases.
    fn inkling2_wide(cfg: &Value) -> Vec<String> {
        let n = cfg["text_config"]["num_hidden_layers"].as_u64().unwrap();
        let mut w: Vec<String> = (0..n).flat_map(|l| [format!("attn_queries.{l}"), format!("mlp_queries.{l}")]).collect();
        w.extend(["output_query", "cross_pass_queries", "cross_pass_kv_queries", "mlp.gate.bias"].map(String::from));
        w
    }

    /// Inkling 2 (`inkling2`) and Inkling 2 Loop (`inkling2_loop`), each round the converter and back: each depth mix's query moved to the block after
    /// its own, the full layers' static taps turned with the taps reversed, the relative-position table turned, the experts' gate and up rows in two
    /// halves, the loop's cross-pass queries spread four rows a looped layer; the release's f32 queries and choice biases kept in f32.
    #[test]
    fn an_inkling2_gguf_is_its_release() {
        for (arch, name) in [("inkling2", "inkling2"), ("inkling2_loop", "inkling2_mini")] {
            let cfg = manifest(name);
            let w = inkling2_wide(&cfg);
            round_trip(arch, cfg, &w.iter().map(String::as_str).collect::<Vec<_>>(), &[], false);
        }
    }

    /// Inkling 2 Mini's GGUF in BF16 (ggml-org's, `inkling2_loop`), against the release's header (tests/fixtures/quantized: its experts stored by modelopt,
    /// NVFP4 on 20 layers and MXFP8 on 4): the config the file's metadata makes describes as a bf16 copy of the release does (the release's config
    /// without its quantization_config, its draft layers and its tower, which the file does not hold), it runs under the same row of the support table,
    /// and its tensors are the release's text model's, name for name, each stack of experts at its decoded shape (an FP4 stack's bytes hold two codes).
    #[test]
    fn the_released_inkling2_mini_gguf_is_its_release() {
        let (g, record) = recorded_gguf_with("Inkling-2-Mini-BF16");
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{}", e.what));
        assert_eq!(row.family, "Inkling 2");
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/quantized/Inkling-2-Mini.json");
        let h: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let mut cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        for k in ["quantization_config", "mtp_config", "vision_config"] {
            cfg.as_object_mut().unwrap().remove(k);
        }
        let (a, b) = (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{}", e.msg)));
        assert!(text(&b) == text(&a), "the GGUF's description is not the release's:\n{mine:#}");
        assert_eq!(runs_as(&mine), runs_as(&cfg));
        let release = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let stored = ["_scale", "_amax", "_outer_scale_denominator"];
        let want: BTreeMap<String, Vec<u64>> = release
            .rows
            .iter()
            .filter(|r| r.name.starts_with("model.llm.") && !stored.iter().any(|s| r.name.ends_with(s)))
            .map(|r| {
                let mut s = r.shape.clone();
                if r.dtype == "U8" {
                    *s.last_mut().unwrap() *= 2;
                }
                (r.name.clone(), s)
            })
            .collect();
        let got: BTreeMap<String, Vec<u64>> = outs.iter().map(|o| (o.name.clone(), o.shape.clone())).collect();
        assert_eq!(got.len(), 704 - 12 + 2, "the file's 704 tensors, its 12 looped layers' cross-pass rows the release's two tensors");
        assert_eq!(got, want, "the tensors");
    }

    /// The real GGUF headers of recent families the engine does not read from GGUF (tests/fixtures/gguf/refused: Hy4 Flash's, MiniCPM5's
    /// mixture of experts'): each parses and is described, and is refused with its family named and what is missing.
    #[test]
    fn released_ggufs_of_families_not_read_are_refused_by_name() {
        for (name, arch, family, what) in [
            ("Hy4-flash-Q4_K_M", "hy_v4_flash", "Hy4 Flash", "query and key norms as their product"),
            ("MiniCPM5-15B-A2.5B-Q4_K_M", "minicpm5_moe", "MiniCPM5's mixture of experts", "does not run this family"),
        ] {
            let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/gguf/refused/{name}.json"));
            let g = Gguf::from_record(&serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()).unwrap_or_else(|e| panic!("{name}: {e}"));
            let d = g.description().unwrap();
            assert!(d.arch == arch && d.layers.is_some() && d.hidden.is_some(), "{name}: {d:?}");
            let e = crate::gguf::read(&g, &|_| None).err().unwrap_or_else(|| panic!("{name}: read"));
            assert!(
                e.code == crate::ui::CANNOT && e.what.contains(&format!("GGUF architecture {arch} ({family})")) && e.what.contains(what),
                "{name}: {}",
                e.what
            );
        }
    }

    /// A released file's sampling defaults are the model's, as a release's generation_config.json's are: LFM3's recorded header gives a temperature of
    /// 0.1, a top-k of 50 and a repetition penalty of 1.1 (llama.cpp samples with them; Glyd read none, and sampled a request that named none at
    /// temperature 1), written as their own digits and read by the reader of a release's file. The group's other keys are taken under the request's
    /// names; one the engine has no sampler for, a value of another type and an order with a name that is no sampler are said in words, not passed over.
    #[test]
    fn a_released_ggufs_sampling_defaults_are_the_models() {
        use crate::sampler::{generation_defaults_of, order_of, Params};
        let g = recorded_gguf("LFM3-1.7B-BF16");
        let json = crate::gguf::generation_json(&g);
        for line in ["\"temperature\": 0.1", "\"top_k\": 50", "\"repetition_penalty\": 1.1", "\"eos_token_id\": ["] {
            assert!(json.contains(line), "{line} in\n{json}");
        }
        let api = || Params { temperature: 1.0, ..Params::default() };
        let d = generation_defaults_of(&json, api());
        assert_eq!((d.temperature, d.top_k, d.repetition_penalty), (0.1, 50, 1.1));
        assert_eq!((d.top_p, d.min_p, d.repeat_last_n, d.mirostat, &d.order), (api().top_p, api().min_p, None, 0, &api().order));
        let said = crate::gguf::sampling_said(&g);
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(said[0].contains("temperature 0.1, repetition_penalty 1.1") || said[0].contains("top_k 50"), "{said:?}");
        // a file with none says nothing and is the API's defaults, as a release with no generation_config.json
        let mut bare = g.clone();
        bare.meta.retain(|(k, _)| !k.starts_with("general.sampling."));
        assert!(crate::gguf::sampling_said(&bare).is_empty());
        assert_eq!(generation_defaults_of(&crate::gguf::generation_json(&bare), api()).temperature, 1.0);
        // the group's other keys
        let mut more = g.clone();
        for (k, v) in [
            ("top_p", M::F(f64::from(0.95f32))),
            ("min_p", M::F(f64::from(0.05f32))),
            ("penalty_last_n", M::I(64)),
            ("xtc_probability", M::F(0.5)),
            ("xtc_threshold", M::F(f64::from(0.1f32))),
            ("mirostat", M::I(2)),
            ("mirostat_tau", M::F(4.0)),
            ("mirostat_eta", M::F(f64::from(0.2f32))),
            ("sequence", M::Str("penalties;top_k;top_p;temperature".into())),
        ] {
            more.meta.push((format!("general.sampling.{k}"), v));
        }
        assert_eq!(crate::gguf::sampling_said(&more).len(), 1);
        let d = generation_defaults_of(&crate::gguf::generation_json(&more), api());
        assert_eq!((d.top_p, d.min_p, d.repeat_last_n), (0.95, 0.05, Some(64)));
        assert_eq!((d.xtc_probability, d.xtc_threshold, d.mirostat, d.mirostat_tau, d.mirostat_eta), (0.5, 0.1, 2, 4.0, 0.2));
        assert_eq!(d.order, order_of("penalties;top_k;top_p;temperature").unwrap());
        // (llama.cpp's -1: the whole context)
        more.meta.iter_mut().find(|(k, _)| k == "general.sampling.penalty_last_n").unwrap().1 = M::I(-1);
        assert_eq!(generation_defaults_of(&crate::gguf::generation_json(&more), api()).repeat_last_n, None);
        // what is not taken is said, and the rest is still taken
        let mut odd = g.clone();
        odd.meta.push(("general.sampling.typical_mass".into(), M::F(0.9)));
        odd.meta.push(("general.sampling.sequence".into(), M::Str("top_k;nucleus_of_doom".into())));
        odd.meta.iter_mut().find(|(k, _)| k == "general.sampling.top_k").unwrap().1 = M::Str("fifty".into());
        let said = crate::gguf::sampling_said(&odd);
        assert_eq!(said.len(), 4, "{said:?}");
        let has = |a: &str, b: &str| said.iter().any(|l| l.contains(a) && l.contains(b));
        assert!(has("general.sampling.typical_mass", "no sampler for"), "{said:?}");
        assert!(has("general.sampling.sequence", "nucleus_of_doom"), "{said:?}");
        assert!(has("general.sampling.top_k", "not a whole number"), "{said:?}");
        let d = generation_defaults_of(&crate::gguf::generation_json(&odd), api());
        assert_eq!((d.temperature, d.top_k, d.repetition_penalty, &d.order), (0.1, api().top_k, 1.1, &api().order));
    }

    /// Granite's four scales are the file's: each one the metadata gives is the config's, whatever it is, and one it does not give is left to the
    /// configuration class (no key). On the released file's header with each scale changed, then taken out.
    #[test]
    fn granites_scales_are_read_from_the_file() {
        let g = recorded_gguf("granite-4.2-3b-bf16");
        let row = row_for(&g).unwrap();
        let scales = [
            ("granite.attention.scale", "attention_multiplier", 0.0078125),
            ("granite.embedding_scale", "embedding_multiplier", 12.0),
            ("granite.residual_scale", "residual_multiplier", 0.25),
            ("granite.logit_scale", "logits_scaling", 16.0),
        ];
        let as_released = config(&g, row, &|_| None).unwrap();
        for ((_, k, _), want) in scales.iter().zip([0.015625, 1.0, 1.0, 1.0]) {
            assert_eq!(as_released[*k].as_f64(), Some(want), "{k}");
        }
        for (key, k, x) in scales {
            let mut changed = g.clone();
            changed.meta.iter_mut().find(|(n, _)| n == key).unwrap().1 = M::F(x);
            let cfg = config(&changed, row, &|_| None).unwrap();
            assert_eq!(cfg[k].as_f64(), Some(x), "{k}");
            for (_, other, _) in scales.iter().filter(|s| s.1 != k) {
                assert_eq!(cfg[*other], as_released[*other], "{other} with {k} changed");
            }
            changed.meta.retain(|(n, _)| n != key);
            assert!(config(&changed, row, &|_| None).unwrap().get(k).is_none(), "{k} with no {key}");
        }
    }

    #[test]
    fn a_granite_gguf_is_its_release() {
        round_trip("granite", manifest("granite"), &[], &[], false);
    }

    #[test]
    fn a_granite_swash_gguf_is_its_release() {
        round_trip("granite_swa", manifest("granite_swa"), &[], &[], false);
        // (with experts: the same architecture, told apart by its routers)
        round_trip("granite_swa", manifest("granite_moe"), &[], &[], false);
    }

    #[test]
    fn a_domyn_edge_gguf_is_its_release() {
        round_trip("domynedge", manifest("domynedge"), &[], &[], false);
    }

    #[test]
    fn a_mellum_gguf_is_its_release() {
        // (every layer with experts: the converter cannot write a dense layer of Mellum's)
        let mut cfg = manifest("mellum");
        cfg["mlp_layer_types"] = serde_json::json!(["sparse", "sparse", "sparse", "sparse"]);
        round_trip("mellum", cfg, &[], &[], false);
    }

    #[test]
    fn a_nanbeige_gguf_is_its_release() {
        round_trip("nanbeige", manifest("nanbeige"), &[], &[], false);
    }

    #[test]
    fn a_beam_gguf_is_its_release() {
        // (its routers and their choice biases f32 as released)
        round_trip("beam", manifest("beam"), &["mlp.gate.weight", "e_score_correction_bias"], &[], false);
    }

    #[test]
    fn a_flint_gguf_is_its_release() {
        round_trip("flint", manifest("flint"), &[], &[], false);
        round_trip("flint", manifest("flint"), &[], &["blk.{L}.attn_qkv.weight"], false);
    }

    #[test]
    fn a_kolibri_gguf_is_its_release() {
        round_trip("kolibri1", manifest("kolibri"), &[], &[], false);
        round_trip("bienenelfe1", manifest("kolibri"), &[], &[], false);
    }

    /// The family's maker renamed it Bienenelfe (#944): the words a user reads name it so, and the converter's two names of its architecture are one row,
    /// whose config is written under the first release's model type and class.
    #[test]
    fn the_kolibri1_row_is_said_as_bienenelfe() {
        let r = row("kolibri1").unwrap();
        assert_eq!((family_of(r, "kolibri1"), r.architecture, r.model_type), ("Bienenelfe", "Kolibri1ForCausalLM", "kolibri1"));
        assert_eq!(row("bienenelfe1").unwrap().archs, r.archs);
    }

    #[test]
    fn an_lfm3_gguf_is_its_release() {
        round_trip("lfm3", manifest("lfm3"), &[], &[], false);
    }

    /// Aion's GGUF (`aion`): its layers as released, the sliding layers' plain rotary and the full layers' YaRN each at its own base.
    #[test]
    fn an_aion_gguf_is_its_release() {
        let cfg = serde_json::json!({
            "architectures": ["AionInstructForCausalLM"], "model_type": "aion_instruct", "vocab_size": 256, "hidden_size": 64, "intermediate_size": 128,
            "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "hidden_act": "silu",
            "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "tie_word_embeddings": true, "attention_bias": false,
            "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"], "sliding_window": 8,
            "rope_parameters": {
                "full_attention": {
                    "beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "original_max_position_embeddings": 256, "rope_theta": 32000, "rope_type": "yarn"
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000}
            }
        });
        round_trip("aion", cfg, &[], &[], false);
    }

    /// Dory's GGUF (`dory`): a block an attention or an MLP, the residual's rate a block under one stored name, the blocks' kinds from the file's text of
    /// one character a block, the loops from its count.
    #[test]
    fn a_dory_gguf_is_its_release() {
        round_trip("dory", manifest("dory"), &[], &[], false);
        let mut cfg = manifest("dory");
        cfg["n_recurrent_loops"] = 3.into();
        round_trip("dory", cfg, &[], &[], false);
    }

    #[test]
    fn a_cohere_gguf_is_its_release() {
        round_trip("cohere2moe", manifest("cohere2_moe"), &[], &[], false);
        // (sigmoid-routed with no shared experts, as the release is; the experts' gate and up products as one; a draft layer)
        let mut cfg = manifest("cohere2_moe");
        cfg["expert_selection_fn"] = "sigmoid".into();
        cfg["norm_topk_prob"] = false.into();
        cfg["num_shared_experts"] = 0.into();
        round_trip("cohere2moe", cfg, &[], &["blk.{L}.ffn_gate_up_exps.weight"], true);
    }

    /// A row gives its family the quantized files as well (#177): Cohere's tiny model with its matrices stored as Q8_0 is read by the row to the
    /// release's tensors at their shapes, each matrix the values its blocks decode to, the vectors the file's own, and the directory says what the file
    /// holds.
    #[test]
    fn a_quantized_gguf_of_a_new_row_is_read() {
        let cfg = manifest("cohere2_moe");
        assert!(quantized_round_trip("cohere2moe", &cfg) > 3 * cu(&cfg, "num_experts"));
    }

    /// The release `cfg` of `arch` with its matrices stored as Q8_0, read back (`a_quantized_gguf_of_a_new_row_is_read`): how many matrices were decoded.
    fn quantized_round_trip(arch: &str, cfg: &Value) -> usize {
        let dir = temp(&format!("{arch}-q8"));
        let mut ts = release(cfg, &[], 0x5eed_0008);
        held_by_blocks(row(arch).unwrap(), cfg, &mut ts);
        let (meta, mut tensors) = convert(row(arch).unwrap(), cfg, &ts, &[], false);
        // (a matrix whose rows are not whole blocks stays BF16, as llama.cpp's quantizer keeps it in a type that holds it: A.X-K2's gated norms' products
        // of rank 16)
        for t in tensors.iter_mut().filter(|t| t.2 == BF16 && t.1.last().is_some_and(|c| c % 32 == 0)) {
            t.2 = crate::gguf_quant::Q8_0;
        }
        let file = dir.join(format!("{arch}-Q8_0.gguf"));
        std::fs::write(&file, gguf_bytes(&meta, &tensors)).unwrap();
        let out = crate::gguf::materialize(&file, &dir.join("cache"), &|_| {}).unwrap_or_else(|e| panic!("{e}"));
        crate::gguf_served::tests::held_to_the_whole(&out);
        assert!(crate::gguf::quantized_of(&out.to_string_lossy()).is_some_and(|q| q.starts_with("Q8_0 (")));
        let ck = glyd_gpu::safetensors::Checkpoint::open(&out).unwrap();
        assert_eq!(ck.names().collect::<std::collections::BTreeSet<_>>(), ts.keys().map(String::as_str).collect());
        let mut decoded = 0;
        for (n, t) in &ts {
            let (_, info) = ck.get(n).unwrap();
            assert_eq!(info.shape, t.shape, "{n}");
            let (_, got) = crate::formats::tensor(&ck, n).unwrap();
            // (the router, an indexer and the residual streams' mixes stay in f32: `stored_type`)
            let router = n.ends_with("mlp.gate.weight") || (n.starts_with("layers.") && n.ends_with(".gate.weight"));
            let kept = router || n.contains(".indexer.") || n.contains("hc_");
            if t.shape.len() >= 2 && !kept && t.shape.last().is_some_and(|c| c % 32 == 0) {
                decoded += 1;
                assert!(got.iter().zip(&t.v).all(|(g, x)| *g == f32::from(q8(*x)) / 256.0), "{n}: not the values its blocks decode to");
            } else {
                assert!(got == t.v, "{n}: not the file's values");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
        decoded
    }

    #[test]
    fn a_minimax_gguf_is_its_release() {
        // (its choice biases f32 as released; then the experts' gate and up products as one)
        round_trip("minimax-m3", manifest("minimax"), &["e_score_correction_bias"], &[], false);
        round_trip("minimax-m3", manifest("minimax"), &["e_score_correction_bias"], &["blk.{L}.ffn_gate_up_exps.weight"], false);
    }

    #[test]
    fn a_muse_glimmer_gguf_is_its_release() {
        // (the text model's file: a GGUF of the release holds no vision tower, which llama.cpp writes to a file of its own; the small model's tower
        // and its keys left out)
        let mut cfg = manifest("glimmer");
        for k in ["vision_config", "image_token_id", "video_token_id", "out_hidden_size", "projector_hidden_size", "projector_hidden_act"] {
            cfg.as_object_mut().unwrap().remove(k);
        }
        round_trip("muse-glimmer", cfg, &[], &[], false);
    }

    /// A config of tests/fixtures.
    fn fixture(name: &str) -> Value {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
        serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap()
    }

    /// GLM-5.3's GGUF: its latent attention's kv_b, which the file holds as each head's key rows turned and its value rows, joined back into the release's
    /// one product, to the bit; with its draft layer, which the description reads; and quantized (the parts decoded, then joined).
    #[test]
    fn a_glm53_gguf_is_its_release() {
        let cfg = fixture("glm_moe_dsa_toy_config.json");
        // (its choice biases f32 as released)
        round_trip("glm-dsa", cfg.clone(), &["e_score_correction_bias"], &[], false);
        // (a draft layer; the experts' scores not renormalized, which the converter says by writing nothing)
        let mut drafted = cfg.clone();
        drafted["num_nextn_predict_layers"] = 1.into();
        drafted["norm_topk_prob"] = false.into();
        round_trip("glm-dsa", drafted, &["e_score_correction_bias"], &[], false);
        assert!(quantized_round_trip("glm-dsa", &cfg) > 0);
    }

    /// Mistral Large 4's GGUF (`mistral-large4`), in the names of Mistral's own layout: kv_b joined back, its key rows the wider at the layers that turn no
    /// positions; the rotary's learned factors, which the file holds as what the frequencies are divided by, the release's to the bit; the layers' lists
    /// (which turn positions, whose latents each reads, which have an indexer of their own); and quantized (the parts decoded, then joined). The eps of its
    /// indexer's LayerNorms is the file's.
    #[test]
    fn a_mistral_large_4_gguf_is_its_release() {
        use crate::runtime::kinds::{Body, IndexForm, Mixer};
        let cfg = manifest("mistral");
        round_trip("mistral-large4", cfg.clone(), &[], &[], false);
        assert!(quantized_round_trip("mistral-large4", &cfg) > 0);
        // (a log multiplier that says a magnitude is scaled, which the converter never writes: refused, not dropped)
        let ts = release(&cfg, &[], 11);
        let (mut meta, tensors) = convert(row("mistral-large4").unwrap(), &cfg, &ts, &[], false);
        let k = meta.iter_mut().find(|m| m.0.ends_with("rope.scaling.yarn_log_multiplier")).unwrap();
        k.1 = Meta::F32(0.1);
        let g = Gguf::parse(&gguf_bytes(&meta, &tensors)).unwrap();
        let why = crate::gguf::read(&g, &|_| None).map(|_| ()).unwrap_err().what;
        assert!(why.contains("yarn_log_multiplier"), "{why}");
        // (the eps of the indexer's LayerNorms, its queries' and its keys': the file's, whatever it says; 1e-6 where it says none)
        for (said, want) in [(Some(1e-5f32), 1e-5f32), (Some(1e-6), 1e-6), (None, 1e-6)] {
            let (mut meta, tensors) = convert(row("mistral-large4").unwrap(), &cfg, &ts, &[], false);
            meta.retain(|m| !m.0.ends_with("attention.layer_norm_epsilon"));
            meta.extend(said.map(|e| ("mistral-large4.attention.layer_norm_epsilon".to_string(), Meta::F32(e))));
            let g = Gguf::parse(&gguf_bytes(&meta, &tensors)).unwrap();
            let (_, made, _) = crate::gguf::read(&g, &|_| None).unwrap_or_else(|e| panic!("{said:?}: {}", e.what));
            let d = crate::runtime::describe::describe(&made).unwrap();
            let eps: Vec<(f32, f32)> = d
                .desc
                .blocks
                .iter()
                .filter_map(|b| if let Body::Mixer(Mixer::Mla(m)) = &b.body { m.indexer.as_ref() } else { None })
                .map(|ix| match ix.form {
                    IndexForm::Gated { key } => (ix.q_in.unwrap().eps, key.eps),
                    other => panic!("{other:?}"),
                })
                .collect();
            assert!(!eps.is_empty() && eps.iter().all(|&e| e == (want, want)), "{said:?}: {eps:?}");
        }
    }

    /// Mistral Large 4's released GGUF (ggml-org's, BF16, its 43 parts recorded as one table), against the release's header: the release's text model, the
    /// FP8 matrices in bf16 without their scales; the vision tower and the draft model are files of their own.
    #[test]
    fn the_released_mistral_large_4_gguf_is_its_release() {
        let text = |cfg: &mut Value| {
            *cfg = cfg["text_config"].clone();
            cfg["architectures"] = serde_json::json!(["MistralLarge4ForCausalLM"]);
        };
        let left = |n: &str| {
            n.ends_with(".qscale_weight")
                || ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.", "mtp_dspark."].iter().any(|p| n.starts_with(p))
        };
        a_recorded_gguf_is_its_release_less("Mistral-Large-4-1T-A52B-BF16", "Mistral-Large-4-1T-A52B", "Mistral Large 4", &text, &left);
    }

    /// Hy4's GGUF, in llama.cpp's converter's name (`hy_v4`) and in the maker's own (`hyv4`, whose list of the layers with an indexer has another key):
    /// kv_b and the experts' stack of gate and up joined back, the sinks, the output gate and the residual streams' mixes under the release's names, to
    /// the bit; and quantized (the parts decoded, then joined).
    #[test]
    fn a_hy4_gguf_is_its_release() {
        let m: Value = serde_json::from_str(include_str!("../tests/fixtures/hy4_tiny_manifest.json")).unwrap();
        let mut cfg: Value = serde_json::from_str(m["config"].as_str().unwrap()).unwrap();
        // (the converter drops the draft layers and says none)
        cfg["num_nextn_predict_layers"] = 0.into();
        let wide = ["e_score_correction_bias", "learnable_sink_param", "hc_fn", "hc_base", "hc_scale", "hc_head_fn", "hc_head_base", "hc_head_scale"];
        for arch in ["hy_v4", "hyv4"] {
            round_trip(arch, cfg.clone(), &wide, &[], false);
            assert!(quantized_round_trip(arch, &cfg) > 0);
        }
    }

    /// Hy4's released GGUFs (the maker's: AngelSlim/Hy4-preview-GGUF, Q4_K_M, `hyv4`, and AngelSlim/Hy4-GGUF, STQ1_0, `hy_v4`), against their releases'
    /// headers: each the release's text model without its draft layers, which neither file holds; the second release's vision tower is a file of its own,
    /// and its text model's config the one its wrapper holds.
    #[test]
    fn the_released_hy4_ggufs_are_their_releases() {
        let left = |n: &str| ["model.mtp_layers.", "model.dfly_layers.", "vit."].iter().any(|p| n.starts_with(p));
        a_recorded_gguf_is_its_release_less("Hy4-preview-Q4_K_M", "Hy4-preview", "Hy4", &|_| {}, &left);
        let text = |cfg: &mut Value| {
            *cfg = cfg["text_config"].clone();
            cfg["architectures"] = serde_json::json!(["HYV4ForCausalLM"]);
            cfg["model_type"] = "hy_v4".into();
        };
        a_recorded_gguf_is_its_release_less("Hy4-STQ1_0", "Hy4", "Hy4", &text, &left);
    }

    /// A.X-K2's GGUF (`axk2`): the one product of the queries and their output gate, which the release holds by blocks (a head's query rows read the
    /// normed query latent, its gate rows the raw one) and the file as its two blocks that are not zeros, put back in their columns with the zeros between,
    /// to the bit; kv_b joined back as GLM-5.3's; the gated norms' products; YaRN's mscale_all_dim read from 0.1 times it; and quantized (the parts
    /// decoded, then joined). Then a release whose two keys the file's values alone would not tell apart are apart: the query's part with no rotary
    /// wider than a value head (`key_length_mla` less the rotary's, not `value_length_mla`), and an mscale_all_dim of 0.707.
    #[test]
    fn an_axk2_gguf_is_its_release() {
        let cfg = manifest("axk2");
        round_trip("axk2", cfg.clone(), &["e_score_correction_bias"], &[], false);
        assert!(quantized_round_trip("axk2", &cfg) > 0);
        let mut apart = cfg;
        apart["qk_nope_head_dim"] = 128.into();
        apart["rope_parameters"]["mscale"] = 0.707.into();
        apart["rope_parameters"]["mscale_all_dim"] = 0.707.into();
        round_trip("axk2", apart, &["e_score_correction_bias"], &[], false);
    }

    /// The file's 0.1 times YaRN's mscale_all_dim (an f32 of the converter's f64 product) read back as the release's decimal; a value no f32 makes is
    /// refused.
    #[test]
    fn mscale_all_dim_is_read_from_its_tenth() {
        for m in [1.0f64, 0.707, 0.5, 1.25, 0.1, 3.0, 0.0] {
            let stored = (0.1 * m) as f32 as f64;
            let back = mscale_all_dim(stored).unwrap_or_else(|| panic!("{m}"));
            assert_eq!(format!("{}", back as f32), format!("{}", m as f32), "{m}");
        }
        assert_eq!(mscale_all_dim(f64::NAN), None);
    }

    /// A.X-K2's GGUF (its maker's IQ4_XS file, skt/A.X-K2-GGUF), against the release's header: the config the file's metadata makes describes as the
    /// release's does (the release's FP8 as the floats the file was made of: its config without its quantization_config), it runs under the same row of
    /// the support table, and its tensors are the release's, name for name at their shapes, but for the FP8 matrices' block scales.
    #[test]
    fn the_released_axk2_gguf_is_its_release() {
        let (g, record) = recorded_gguf_with("A.X-K2-IQ4_XS");
        let (row, mine, outs) = crate::gguf::read(&g, &|t| Gguf::recorded_values(&record, &t.name)).unwrap_or_else(|e| panic!("{}", e.what));
        assert_eq!(row.family, "A.X-K2");
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/headers/A.X-K2.json");
        let h: Value = serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap();
        let mut cfg: Value = serde_json::from_str(h["config"].as_str().unwrap()).unwrap();
        cfg.as_object_mut().unwrap().remove("quantization_config");
        let (a, b) = (crate::runtime::describe::describe(&cfg).unwrap(), crate::runtime::describe::describe(&mine).unwrap_or_else(|e| panic!("{}", e.msg)));
        assert!(text(&b) == text(&a), "the GGUF's description is not the release's:\n{mine:#}");
        assert_eq!(runs_as(&mine), runs_as(&cfg));
        let release = crate::sizes::Table::expand(&crate::sizes::groups_of(&h).unwrap());
        let want: BTreeMap<String, Vec<u64>> =
            release.rows.iter().filter(|r| !r.name.ends_with("_scale_inv")).map(|r| (r.name.clone(), r.shape.clone())).collect();
        let got: BTreeMap<String, Vec<u64>> = outs.iter().map(|o| (o.name.clone(), o.shape.clone())).collect();
        assert_eq!(got, want, "the tensors");
        // (the product of the queries and their gate from its two blocks, a head's 192 query rows then its 128 gate rows, the gate's from column 1536)
        let q = outs.iter().find(|o| o.name == "model.layers.7.self_attn.q_b_proj.weight").unwrap();
        let parts: Vec<(&str, u64, u64, u64)> = q.join.iter().map(|p| (g.tensors[p.src].name.as_str(), p.rows, p.col, p.cols)).collect();
        assert_eq!(parts, [("blk.7.attn_q_b.weight", 192, 0, 1536), ("blk.7.attn_gate.weight", 128, 1536, 1536)]);
    }

    /// A tensor of heads the file stores in parts is read only whole: a part missing, a part whose heads' rows are not the config's, and parts of
    /// different heads are refused by name, not read as some of the release's tensor.
    #[test]
    fn a_joined_tensor_is_read_whole_or_refused() {
        let cfg = fixture("glm_moe_dsa_toy_config.json");
        let r = row("glm-dsa").unwrap();
        let ts = release(&cfg, &[], 11);
        let (meta, tensors) = convert(r, &cfg, &ts, &[], false);
        let read = |t: &[(String, Vec<u64>, u32, Vec<f32>)]| {
            let g = Gguf::parse(&gguf_bytes(&meta, t)).unwrap();
            crate::gguf::read(&g, &|t| Some(vec![0.0; t.elements() as usize])).map(|_| ()).err().map(|e| e.what)
        };
        assert_eq!(read(&tensors), None);
        let mut v = tensors.clone();
        v.retain(|t| t.0 != "blk.1.attn_v_b.weight");
        assert!(read(&v).unwrap().contains("model.layers.1.self_attn.kv_b_proj.weight: 1 of its 2 parts in the GGUF"), "{:?}", read(&v));
        // (a head's key rows of another width than qk_nope_head_dim)
        let mut v = tensors.clone();
        let k = v.iter_mut().find(|t| t.0 == "blk.0.attn_k_b.weight").unwrap();
        k.1 = vec![k.1[0] * 2, k.1[1], k.1[2] / 2];
        assert!(read(&v).unwrap().contains("blk.0.attn_k_b.weight"), "{:?}", read(&v));
        // (the value part of half the heads)
        let mut v = tensors;
        let p = v.iter_mut().find(|t| t.0 == "blk.0.attn_v_b.weight").unwrap();
        let (h, rows, cols) = (p.1[0], p.1[1], p.1[2]);
        p.1 = vec![h / 2, rows, cols];
        p.3.truncate((h / 2 * rows * cols) as usize);
        assert!(read(&v).unwrap().contains("heads of"), "{:?}", read(&v));
    }

    /// The shapes of GLM-5.3-Flash's delta attention, which its description does not give: the release's (tests/fixtures/glm5_next_tensors.json).
    fn flash_kda_shapes(cfg: &Value) -> impl Fn(&str) -> Option<Vec<u64>> {
        let t = &cfg["text_config"];
        let n = |v: &Value| v.as_u64().unwrap();
        let (d, h, hd, k) = (
            n(&t["hidden_size"]),
            n(&t["linear_attn_config"]["num_heads"]),
            n(&t["linear_attn_config"]["head_dim"]),
            n(&t["linear_attn_config"]["short_conv_kernel_size"]),
        );
        move |name: &str| {
            Some(match name.rsplit_once("self_attn.")?.1 {
                "q_proj.weight" | "k_proj.weight" | "v_proj.weight" => vec![h * hd, d],
                "o_proj.weight" => vec![d, h * hd],
                "f_a_proj.weight" | "g_a_proj.weight" => vec![hd, d],
                "f_b_proj.weight" | "g_b_proj.weight" => vec![h * hd, hd],
                "b_proj.weight" => vec![h, d],
                "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => vec![h * hd, 1, k],
                "A_log" => vec![h],
                "dt_bias" => vec![h * hd],
                "o_norm.weight" => vec![hd],
                _ => return None,
            })
        }
    }

    /// GLM-5.3-Flash's GGUF, its 16-bit form (the release's FP8 matrices dequantized, as the converter writes them): the latent attention's kv_b joined,
    /// the layers' kinds from their KV heads, the convolutions at the release's shape, A_log within an ulp; its draft layer, which the description
    /// leaves, left.
    #[test]
    fn a_glm53_flash_gguf_is_its_release() {
        let mut cfg = fixture("glm5_next_tiny_config.json");
        cfg.as_object_mut().unwrap().remove("quantization_config");
        let wide = ["A_log", "dt_bias", "e_score_correction_bias", "hc_attn_base", "hc_attn_scale", "hc_ffn_base", "hc_ffn_scale"];
        round_trip_with("glm5-next", cfg.clone(), &wide, &[], true, &flash_kda_shapes(&cfg));
    }

    /// Ling's GGUF: the group of its layers from their KV heads, the attention output under one stored name read as `dense` or `o_proj` by the layer's kind,
    /// kv_b joined, A_log (stored as exp(A_log)) within an ulp; with its draft layer, which the description reads.
    #[test]
    fn a_ling_gguf_is_its_release() {
        round_trip("bailingmoe3", manifest("ling"), &["A_log"], &[], false);
        let mut cfg = manifest("ling");
        cfg["num_nextn_predict_layers"] = 1.into();
        round_trip("bailingmoe3", cfg, &["A_log"], &[], false);
    }

    /// Nemotron 3's GGUF: its layers' kinds from their KV heads and feed-forward widths, the Mamba-2 heads from the time step's rank, A_log (stored as
    /// -exp(A_log)) within an ulp, the convolution, D and the gated norm at the release's shapes, the attention's queries and keys turned back, the
    /// experts' latent projections; with a draft layer, which the reading leaves.
    #[test]
    fn a_nemotron3_gguf_is_its_release() {
        let cfg = fixture("nemotron_h_moetoy_config.json");
        round_trip("nemotron_h_moe", cfg.clone(), &["A_log"], &[], false);
        let mut drafted = cfg;
        drafted["num_nextn_predict_layers"] = 1.into();
        drafted.as_object_mut().unwrap().remove("moe_latent_size");
        round_trip("nemotron_h_moe", drafted, &["A_log"], &[], true);
    }

    #[test]
    fn a_ricursive_gguf_is_its_release() {
        round_trip("ricursive", manifest("ricursive"), &[], &[], false);
    }

    /// Each step turns back what the converter did: a row through the converter's change and back is where it was.
    #[test]
    fn the_steps_undo_the_converters_changes() {
        let (rows, cols) = (24usize, 3usize);
        let v: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
        for heads in [1, 2, 3, 6] {
            let f = rope_forward(&v, rows, cols, heads);
            let s = Step::Rope { dim: (rows / heads) as u64 };
            for i in 0..rows {
                let r = s.map(i as u64) as usize;
                assert_eq!(&f[r * cols..(r + 1) * cols], &v[i * cols..(i + 1) * cols], "{heads} heads, row {i}");
            }
        }
        for (from, k, per, head) in [(0, 2, 3, 4), (6, 3, 2, 3), (4, 5, 4, 1)] {
            let rows = from + k * per * head;
            let v: Vec<f32> = (0..rows * cols).map(|i| i as f32).collect();
            let f = tile_forward(&v, rows, cols, from, k, per, head, false);
            let s = Step::Tile { from: from as u64, k: k as u64, per: per as u64, head: head as u64 };
            for i in 0..rows {
                let r = s.map(i as u64) as usize;
                assert_eq!(&f[r * cols..(r + 1) * cols], &v[i * cols..(i + 1) * cols], "tiled from {from}, row {i}");
            }
        }
        // a part of rows of each of three experts, then one expert of the part
        let s = [Step::Part { rows: 10, from: 4, to: 10 }, Step::Expert { rows: 6, e: 2 }];
        let o = Out { steps: s.to_vec(), ..Out::of(String::new(), vec![6, 1], 0, 6, 1) };
        assert_eq!((0..6).map(|i| o.row(i)).collect::<Vec<_>>(), vec![24, 25, 26, 27, 28, 29]);
        assert_eq!(o.contiguous(), Some(24));
    }

    /// A family the engine does not read from GGUF is refused with the reason; an architecture of no family, a stored name no row has, and a form a row
    /// does not run, by name.
    #[test]
    fn what_is_not_read_is_refused_in_words() {
        for (arch, family, what) in [("kimi-k3", "Kimi-K3", "their product"), ("deepseek4", "DeepSeek-V4", "Q8_0"), ("muse-spark", "Muse Spark", "sigmoid")] {
            let e = row(arch).err().unwrap();
            assert!(e.code == crate::ui::CANNOT && e.what.contains(&format!("GGUF architecture {arch} ({family})")) && e.what.contains(what), "{}", e.what);
        }
        assert!(row("bert").err().unwrap().what.contains("no family the engine runs"));
        let mut cfg = runtime_config("llama_model");
        cfg["rope_parameters"] = serde_json::json!({"rope_type": "default", "rope_theta": 500000.0});
        let r = row("llama").unwrap();
        let ts = release(&cfg, &[], 7);
        let (meta, mut tensors) = convert(r, &cfg, &ts, &[], false);
        let read = |t: &[(String, Vec<u64>, u32, Vec<f32>)]| {
            let g = Gguf::parse(&gguf_bytes(&meta, t)).unwrap();
            crate::gguf::read(&g, &|t| Some(vec![0.0; t.elements() as usize])).map(|_| ()).err().map(|e| e.what)
        };
        assert_eq!(read(&tensors), None);
        tensors.push(("blk.0.attn_mystery.weight".into(), vec![2, 2], BF16, vec![0.0; 4]));
        assert!(read(&tensors).unwrap().contains("blk.0.attn_mystery.weight: a tensor of the GGUF that the engine's reading of Llama has no name for"));
        tensors.pop();
        tensors.push(("rope_freqs.weight".into(), vec![8], F32, vec![1.0; 8]));
        assert!(read(&tensors).unwrap().contains("rope_freqs.weight: not a table Llama 3's rope scaling makes"));
        tensors.pop();
        // (a tensor the description reads, missing)
        tensors.retain(|t| t.0 != "blk.1.ffn_up.weight");
        assert!(read(&tensors).unwrap().contains("model.layers.1.mlp.up_proj.weight"), "{:?}", read(&tensors));
    }

    /// A header whose numbers say anything is read or refused in words: never a panic, never an allocation its numbers ask for.
    #[test]
    fn hostile_numbers_are_refused_not_followed() {
        let mut cfg = qwen35("qwen38_model");
        cfg["architectures"] = serde_json::json!(["Qwen3_5ForCausalLM"]);
        let r = row("qwen35").unwrap();
        let ts = release(&cfg, &["A_log", "linear_attn.norm.weight"], 3);
        let (meta, tensors) = convert(r, &cfg, &ts, &["blk.{L}.attn_qkv_gate.weight"], false);
        let good = gguf_bytes(&meta, &tensors);
        let g = Gguf::parse(&good).unwrap();
        let header = g.data_offset as usize;
        let mut x = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for _ in 0..3000 {
            let mut v = good.clone();
            for _ in 0..1 + next() % 3 {
                let at = (next() % header as u64) as usize;
                v[at] = next() as u8;
            }
            if let Ok(g) = Gguf::parse(&v) {
                let _ = crate::gguf::read(&g, &|_| None);
            }
        }
        // counts that do not fit what they count
        for (k, val) in [
            ("qwen35.ssm.time_step_rank", 0u32),
            ("qwen35.ssm.group_count", 3),
            ("qwen35.ssm.inner_size", 0),
            ("qwen35.ssm.state_size", 0),
            ("qwen35.attention.head_count", u32::MAX),
            ("qwen35.block_count", 0),
            ("qwen35.block_count", u32::MAX),
        ] {
            let m: Vec<(String, Meta)> = meta.iter().map(|(n, v)| (n.clone(), if n == k { Meta::U32(val) } else { v.clone() })).collect();
            let g = Gguf::parse(&gguf_bytes(&m, &tensors)).unwrap();
            assert!(crate::gguf::read(&g, &|_| None).is_err(), "{k} {val}");
        }
    }
}
